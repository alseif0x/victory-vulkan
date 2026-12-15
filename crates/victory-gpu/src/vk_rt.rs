//! Native Vulkan hardware ray tracing bridge (`VK_KHR_acceleration_structure`
//! + `VK_KHR_ray_query` + `VulkanRtHelpers`).
//!
//! Mirrors `rt.rs`'s DXR pipeline directly onto `victory-vulkan` under
//! `VICTORY_VK_BYPASS_D3D12=1` while reusing all pure-Rust planning and state
//! structures (`StructureMap`, `TopSlots`, `Suballocator`, `StaticRetry`,
//! `decode::Part`, `records::LookupTable`, `records::runs`, `leaves::planned_with`,
//! `seal::plan`) and strictly enforcing the 8 GiB RTX 3070 Ti VRAM budget:
//!
//! - BLAS pools: `256 MiB` start -> `1024 MiB` hard cap (`VICTORY_VK_RT_POOL_MB`),
//!   sub-allocated in `64 MiB` `RtBuffer::new_as_pool` chunks via
//!   `create_as_in_buffer` + async `RtCompactionQueryPool` compaction for static
//!   / non-`ALLOW_UPDATE` BLASes + two-stage `(HOLD frames, timeline seq)` retirement.
//! - Scratch ring: `2 × 32 MiB = 64 MiB` (intra-batch `AS_BUILD -> AS_BUILD` reset).
//! - Decode ring: `2 × 8 MiB = 16 MiB` (intra-batch sub-wave splitting).
//! - Instance rings: `2 × 2 MiB` host-visible upload + `2 × 2 MiB` device-local card.
//! - 16 TLAS slots + veto BLAS/TLAS + empty TLAS in one shared `RtBuffer` (~56 MiB).
//! - Leaves + Seal (+ optional Places): `64 / 65 / 67 MiB` device-local `RtBuffer`.
//! - `SLOT_MEMORY` backing: **0 MiB extra** (zero-copy via `aux_memory_dir`).

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, OnceLock};

use victory_vulkan::rt::TlasBatchItem;
use victory_vulkan::rt_helpers::{
    DECODE_ITEM_WORDS, LEAVES_ITEM_WORDS, RECORDS_CELL_WORDS,
};
use victory_vulkan::{
    AS_STORAGE_ALIGN, AabbGeometryDesc, BlasBatchItem, BlasGeometryInput, CommandRecorder,
    DecodeParams, LeavesParams, PooledAccelerationStructure, RecordsParams, RtBuffer,
    RtCompactionQueryPool, SealParams, TriangleGeometryDesc, VulkanDevice, VulkanRtEngine,
    VulkanRtHelpers, vk,
};

use crate::rt::decode::{self, ITEM_WORDS, Part};
use crate::rt::leaves::{self, Fill, LEAF_TABLE_BYTES, NOT_TRIANGLES, ONCE, PLACES_BYTES, Places};
use crate::rt::missing_trace::{self, Kind};
use crate::rt::records::{self, LookupTable, RECORD_PAGES_MOST, UNREAD_NO_COPY, UNREAD_UNRECORDED, UNREAD_WORD};
use crate::rt::seal::{self, SEAL_BYTES};
use crate::rt::{
    ALLOW_UPDATE, Alloc, BottomBuild, DECODE_ALIGN, Entry, Geometry, GeometryDesc, HOLD,
    INSTANCE_ALIGN, INSTANCE_BYTES, KeptIndices, MINIMIZE_MEMORY, MIRRORED, Mirror, Over,
    PERFORM_UPDATE, POOL_BYTES, PREFER_FAST_BUILD, PREFER_FAST_TRACE, Plan, RETRIES_A_CALL,
    Refused, Reuse, Signature, Sizes, StaticBuild, Suballocator, TOP_CAPACITY, TOP_FLAGS,
    TOP_SLOTS, Tally, TopAs, TopBuild, TopTally, VETO_BOX, aligned, bottom_how, bottom_item,
    card_verdict, carried_seal, guides, kept_after, kept_checks, kept_title_len, mirror, mode,
    moved_item, named_from_after, native, on, patch_instances, planned,
    range_unwritten, records_in_upload, reusable, sizes_kept, top_as, top_asked,
};
use crate::vulkan_bridge::{self, VkCopyRef};

// ---------------------------------------------------------------------------
// Budget constants (8 GiB RTX 3070 Ti)
// ---------------------------------------------------------------------------

const INITIAL_POOL_CHUNKS: usize = 4; // 4 × 64 MiB = 256 MiB startup
const DEFAULT_POOL_CAP_MB: u64 = 1024; // 1024 MiB hard cap (> 8 GiB GPUs)
const DEFAULT_POOL_CAP_MB_8GB: u64 = 512; // 512 MiB hard cap (<= 8 GiB GPUs)

/// Live device-local VRAM bytes owned by the Vulkan RT bridge (BLAS pools + TLAS pool +
/// scratch/decode/card-instance rings + leaves/seal buffer), updated lock-free for
/// `vram_res_external_vram_bytes`.
static RT_TOTAL_VRAM_BYTES: AtomicU64 = AtomicU64::new(0);

/// Returns live RT device-local VRAM bytes (lock-free).
#[allow(dead_code)]
pub(crate) fn total_vram_bytes() -> u64 {
    RT_TOTAL_VRAM_BYTES.load(Relaxed)
}

fn device_local_vram_total_bytes(dev: &VulkanDevice) -> u64 {
    let props = &dev.memory_properties;
    let count = (props.memory_heap_count as usize).min(props.memory_heaps.len());
    props.memory_heaps[..count]
        .iter()
        .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|h| h.size)
        .fold(0u64, u64::saturating_add)
}

fn default_pool_cap_mb_for_vram(vram_bytes: u64) -> u64 {
    const EIGHT_GIB_PLUS_SLACK: u64 = (8u64 << 30) + (512u64 << 20);
    if vram_bytes == 0 || vram_bytes <= EIGHT_GIB_PLUS_SLACK {
        DEFAULT_POOL_CAP_MB_8GB
    } else {
        DEFAULT_POOL_CAP_MB
    }
}
const SCRATCH_HALF_BYTES: u64 = 32 << 20; // 2 × 32 MiB = 64 MiB VRAM
const DECODE_HALF_BYTES: u64 = 8 << 20; // 2 × 8 MiB = 16 MiB VRAM
const UPLOAD_INST_HALF_BYTES: u64 = 2 << 20; // 2 × 2 MiB = 4 MiB host RAM
const CARD_INST_HALF_BYTES: u64 = 2 << 20; // 2 × 2 MiB = 4 MiB VRAM
const JOB_STAGING_HALF_BYTES: u64 = 4 << 20; // 2 × 4 MiB = 8 MiB host RAM (0 VRAM)
const DECODE_CELLS_PER_SLOT: usize = 4096;
const DECODE_VERDICT_SLOTS: usize = HOLD as usize; // 8 × 4096 × 4 B = 128 KiB host RAM
const RECORDS_VERDICT_CELLS: usize = 256; // 256 × 544 × 4 B ≈ 557 KiB host RAM
const COMPACTION_MAX_PER_BATCH: usize = 64;
const COMPACTION_MIN_SIZE: u64 = 4096;
const COMPACTION_MIN_SAVINGS: u64 = 4096;

const COPY_CLONE: i32 = 0;
const COPY_COMPACT: i32 = 1;

// ---------------------------------------------------------------------------
// Command payloads queued onto `VkCmdList`
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) struct VkDecodePart {
    pub geom_index: usize,
    pub is_positions: bool,
    pub copy_id: u64,
    pub title_bda: u64,
    pub src_off: u32,
    pub part: Part,
}

pub(crate) struct VkBottomJob {
    pub dest_addr: u64,
    pub title_len: u64,
    pub dst_as: Arc<PooledAccelerationStructure>,
    pub src_update_as: Option<Arc<PooledAccelerationStructure>>,
    pub alloc: Alloc,
    pub geoms: Vec<TriangleGeometryDesc>,
    pub vk_flags: vk::BuildAccelerationStructureFlagsKHR,
    pub allow_compaction: bool,
    pub scratch_size: u64,
    /// The scratch a build takes where the job is an update: at replay an update whose
    /// source turns out to hold no built structure is made a build
    /// ([`CompactionState::built_as`]).
    pub build_scratch_size: u64,
    /// This job's number ([`next_job`]), and for an update the number of the job the
    /// mirror had as the last on the structure when it chose to update: the build (or
    /// update, or copy) whose result the update reads.
    pub job: u64,
    pub expects: Option<u64>,
    pub reads: Vec<(u64, u64)>,
    pub decode_parts: Vec<VkDecodePart>,
    pub decode_cell: Option<u32>,
    pub leaves: Option<Fill>,
    pub seal: Option<seal::Item>,
}

pub(crate) enum VkTopJobKind {
    Upload {
        records: Vec<crate::rt::InstanceRecord>,
    },
    Card {
        at: u64,
        count: u32,
        table: Arc<LookupTable>,
        table_frame: u64,
        table_gen: u64,
        verdict_cell: usize,
        slot: u32,
        start: u64,
        frame: u32,
        len: u64,
    },
    VetoClone,
}

pub(crate) struct VkTopJob {
    pub slot: usize,
    pub dst_as: Arc<PooledAccelerationStructure>,
    pub scratch_size: u64,
    pub kind: VkTopJobKind,
    pub seal: Option<seal::Item>,
}

pub(crate) struct VkRtBatchCmd {
    pub native_mode: bool,
    pub places_mode: bool,
    pub queued_seals: Vec<seal::Item>,
    pub bottoms: Vec<VkBottomJob>,
    pub tops: Vec<VkTopJob>,
}

pub(crate) struct VkRtLeavesCmd {
    pub fills: Vec<Fill>,
    pub places: Vec<Places>,
}

pub(crate) struct VkRtSealCmd {
    pub items: Vec<seal::Item>,
}

/// Tags accumulated while recording a single submitted Vulkan command buffer so
/// `on_batch_submitted` can stamp the exact GPU timeline sequence value onto
/// compaction queries, decode/records verdict cells, and overflow staging.
#[derive(Default)]
pub(crate) struct VkRtBatchSubmitTags {
    pub compaction_slots: Vec<u32>,
    pub decode_slots: Vec<usize>,
    pub records_cells: Vec<usize>,
    pub overflow_staging: Vec<RtBuffer>,
}

impl VkRtBatchSubmitTags {
    pub(crate) fn is_empty(&self) -> bool {
        self.compaction_slots.is_empty()
            && self.decode_slots.is_empty()
            && self.records_cells.is_empty()
            && self.overflow_staging.is_empty()
    }
}

/// Telemetry snapshot surfaced in `[victory-vulkan] live telemetry`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct VkRtTelemetry {
    pub mode: &'static str,
    pub active: bool,
    pub blas_live: usize,
    pub tlas_tied: usize,
    pub compacted: u64,
    pub saved_mb: u64,
    pub pool_mb: u64,
    pub blas_builds: u64,
    pub tlas_builds: u64,
    pub helper_dispatches: u64,
    pub leaves_unread: u64,
    pub records_veto: u64,
    pub rt_views_bound: u64,
    pub rt_heap_slots: usize,
    pub rt_positions_copies: u64,
}

/// Default host-visible triangle positions pool size (0 MiB device-local VRAM) for
/// replacement shaders declaring `positions` in `<hash>.<stage>.views`.
const DEFAULT_POSITIONS_POOL_MB: u64 = 64;
const SENTINEL_INSTANCES_DWORDS: usize = 1024;
const POS_NONE: u32 = u32::MAX;

/// Host-visible BDA buffers backing `shader_replace` `.views` `positions` bindings:
/// - `tlas_instance_arrays`: `TOP_SLOTS × TOP_CAPACITY × 4` (2 MiB, 0 MiB VRAM),
///   slice `s` bound at `u<SLOT_INSTANCES + k> space1` holding per-instance byte offsets
///   into `positions_pool` (or `0xFFFF_FFFF` when absent).
/// - `sentinel_instances`: 4 KiB filled with `0xFFFF_FFFF` for untied/empty TLASes.
/// - `sentinel_pool`: 4 KiB zeroed (`G = 0`) when the pool is disabled or empty.
/// - `positions_pool`: lazily allocated ring/bump pool holding `[G, first[0..=G], float3*3*tris]`
///   copies in BLAS object space (matching `shaders/replace/README.md` "The hit triangle's positions").
struct PositionsPoolState {
    tlas_instance_arrays: RtBuffer,
    sentinel_instances: RtBuffer,
    sentinel_pool: RtBuffer,
    pool: Option<RtBuffer>,
    pool_cap: u64,
    next_off: u64,
    /// Map from BLAS title address -> byte offset in `pool`.
    blas_offsets: HashMap<u64, u32>,
    copies_written: u64,
}

impl PositionsPoolState {
    fn new(dev: &Arc<VulkanDevice>) -> Option<Self> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let inst_bytes = (TOP_SLOTS as u64) * (TOP_CAPACITY as u64) * 4;
        let tlas_instance_arrays = RtBuffer::new_host_visible(dev.clone(), inst_bytes, usage).ok()?;
        let sentinel_instances =
            RtBuffer::new_host_visible(dev.clone(), (SENTINEL_INSTANCES_DWORDS * 4) as u64, usage)
                .ok()?;
        let sentinel_pool = RtBuffer::new_host_visible(dev.clone(), 4096, usage).ok()?;
        if !tlas_instance_arrays.mapped.is_null() {
            // Initialize every instance slot to `POS_NONE` (`0xFFFF_FFFF`).
            unsafe {
                std::ptr::write_bytes(tlas_instance_arrays.mapped, 0xFF, inst_bytes as usize);
            }
        }
        if !sentinel_instances.mapped.is_null() {
            unsafe {
                std::ptr::write_bytes(
                    sentinel_instances.mapped,
                    0xFF,
                    SENTINEL_INSTANCES_DWORDS * 4,
                );
            }
        }
        if !sentinel_pool.mapped.is_null() {
            unsafe {
                std::ptr::write_bytes(sentinel_pool.mapped, 0, 4096);
            }
        }
        let mb = std::env::var("VICTORY_VK_RT_POSITIONS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_POSITIONS_POOL_MB);
        Some(Self {
            tlas_instance_arrays,
            sentinel_instances,
            sentinel_pool,
            pool: None,
            pool_cap: mb << 20,
            next_off: 0,
            blas_offsets: HashMap::with_capacity(2048),
            copies_written: 0,
        })
    }

    fn ensure_pool(&mut self, dev: &Arc<VulkanDevice>) -> bool {
        if self.pool.is_some() {
            return true;
        }
        if self.pool_cap < 4096 {
            return false;
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        match RtBuffer::new_host_visible(dev.clone(), self.pool_cap, usage) {
            Ok(buf) => {
                if !buf.mapped.is_null() {
                    unsafe {
                        std::ptr::write_bytes(buf.mapped, 0, 4096);
                    }
                }
                self.pool = Some(buf);
                self.next_off = 64; // reserve offset 0..64 as zero header
                true
            }
            Err(e) => {
                tracing::warn!(
                    mb = self.pool_cap >> 20,
                    error = %format!("{e:#}"),
                    "[victory-vulkan][rt] failed to allocate host-visible positions pool; falling back to sentinel"
                );
                self.pool_cap = 0;
                false
            }
        }
    }

    fn pool_bda(&self) -> u64 {
        self.pool
            .as_ref()
            .map_or(self.sentinel_pool.device_address, |b| b.device_address)
    }

    fn slot_instances_bda(&self, slot: usize) -> u64 {
        if slot >= TOP_SLOTS {
            return self.sentinel_instances.device_address;
        }
        self.tlas_instance_arrays.device_address + (slot as u64) * (TOP_CAPACITY as u64) * 4
    }

    fn clear_slot_instances(&self, slot: usize, count: usize) {
        if slot >= TOP_SLOTS || self.tlas_instance_arrays.mapped.is_null() {
            return;
        }
        let n = count.min(TOP_CAPACITY as usize);
        let base_off = slot * (TOP_CAPACITY as usize) * 4;
        unsafe {
            std::ptr::write_bytes(self.tlas_instance_arrays.mapped.add(base_off), 0xFF, n * 4);
        }
    }

    fn write_slot_instances(&self, slot: usize, title_blases: &[u64]) {
        if slot >= TOP_SLOTS || self.tlas_instance_arrays.mapped.is_null() {
            return;
        }
        let n = title_blases.len().min(TOP_CAPACITY as usize);
        let base_off = slot * (TOP_CAPACITY as usize) * 4;
        let dst = unsafe { self.tlas_instance_arrays.mapped.add(base_off).cast::<u32>() };
        for (i, &blas_addr) in title_blases.iter().take(n).enumerate() {
            let off = self.blas_offsets.get(&blas_addr).copied().unwrap_or(POS_NONE);
            unsafe { dst.add(i).write(off) };
        }
    }
}

/// Decodes IEEE-754 half-precision (`f16`) bits into `f32`.
#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x3FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn read_vertex_pos(vtx_base: u64, stride: u64, format: u32, idx: u32) -> Option<[f32; 3]> {
    let addr = vtx_base.checked_add(u64::from(idx).checked_mul(stride)?)?;
    match format {
        // R32G32B32_SFLOAT
        6 => {
            let mut buf = [0u8; 12];
            if !crate::memory::read_title_memory(addr, &mut buf) {
                return None;
            }
            Some([
                f32::from_le_bytes(buf[0..4].try_into().ok()?),
                f32::from_le_bytes(buf[4..8].try_into().ok()?),
                f32::from_le_bytes(buf[8..12].try_into().ok()?),
            ])
        }
        // R16G16B16A16_SFLOAT
        10 => {
            let mut buf = [0u8; 6];
            if !crate::memory::read_title_memory(addr, &mut buf) {
                return None;
            }
            Some([
                f16_to_f32(u16::from_le_bytes([buf[0], buf[1]])),
                f16_to_f32(u16::from_le_bytes([buf[2], buf[3]])),
                f16_to_f32(u16::from_le_bytes([buf[4], buf[5]])),
            ])
        }
        // R16G16B16A16_SNORM
        13 => {
            let mut buf = [0u8; 6];
            if !crate::memory::read_title_memory(addr, &mut buf) {
                return None;
            }
            let s = |b0, b1| (f32::from(i16::from_le_bytes([b0, b1])) / 32767.0).clamp(-1.0, 1.0);
            Some([s(buf[0], buf[1]), s(buf[2], buf[3]), s(buf[4], buf[5])])
        }
        // R16G16_SFLOAT (z = 0)
        34 => {
            let mut buf = [0u8; 4];
            if !crate::memory::read_title_memory(addr, &mut buf) {
                return None;
            }
            Some([
                f16_to_f32(u16::from_le_bytes([buf[0], buf[1]])),
                f16_to_f32(u16::from_le_bytes([buf[2], buf[3]])),
                0.0,
            ])
        }
        // R16G16_SNORM (z = 0)
        37 => {
            let mut buf = [0u8; 4];
            if !crate::memory::read_title_memory(addr, &mut buf) {
                return None;
            }
            let s = |b0, b1| (f32::from(i16::from_le_bytes([b0, b1])) / 32767.0).clamp(-1.0, 1.0);
            Some([s(buf[0], buf[1]), s(buf[2], buf[3]), 0.0])
        }
        _ => None,
    }
}

/// Copies CPU-accessible triangle positions of `geometries` into the host-visible positions
/// pool for BLAS `dest` in the exact `larp` header+triangles layout:
/// `[G, first[0..=G], float3(v0,v1,v2) * total_tris]`.
/// Only runs when RT replacements are loaded (zero overhead otherwise).
fn populate_blas_positions(rt: &VkRtState, dest: u64, geometries: &[GeometryDesc]) {
    if !crate::shader_replace::has_rt_replacements() || geometries.is_empty() {
        return;
    }
    // Check all geometries are plain triangle lists with CPU-decodable formats.
    let mut first = Vec::with_capacity(geometries.len() + 1);
    let mut total_tris: u32 = 0;
    for g in geometries {
        if g.kind != 0 || vk_vertex_format(g.vertex_format).is_none() || g.vertices == 0 {
            return;
        }
        let tris = if g.index_count != 0 {
            if !matches!(g.index_format, 42 | 57) || g.indices == 0 {
                return;
            }
            g.index_count / 3
        } else {
            g.vertex_count / 3
        };
        first.push(total_tris);
        let Some(next) = total_tris.checked_add(tris) else {
            return;
        };
        total_tris = next;
    }
    first.push(total_tris);
    if total_tris == 0 || total_tris > 250_000 {
        return;
    }
    let header_bytes = 4 * (geometries.len() + 2);
    let total_bytes = (header_bytes + (total_tris as usize) * 36).next_multiple_of(16);

    let mut scratch = vec![0u8; total_bytes];
    scratch[0..4].copy_from_slice(&(geometries.len() as u32).to_le_bytes());
    for (i, &f) in first.iter().enumerate() {
        let at = 4 + i * 4;
        scratch[at..at + 4].copy_from_slice(&f.to_le_bytes());
    }

    let mut out_off = header_bytes;
    for g in geometries {
        let xf: Option<[f32; 12]> = if g.transform != 0 {
            let mut tb = [0u8; 48];
            if !crate::memory::read_title_memory(g.transform, &mut tb) {
                return;
            }
            let mut m = [0.0f32; 12];
            for (k, chunk) in tb.chunks_exact(4).enumerate() {
                m[k] = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            Some(m)
        } else {
            None
        };
        let apply_xf = |p: [f32; 3]| -> [f32; 3] {
            if let Some(m) = xf {
                [
                    m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
                    m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
                    m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
                ]
            } else {
                p
            }
        };
        let tris = if g.index_count != 0 {
            g.index_count / 3
        } else {
            g.vertex_count / 3
        };
        for t in 0..tris {
            let tri_indices = if g.index_count != 0 {
                match g.index_format {
                    57 => {
                        let mut ib = [0u8; 6];
                        if !crate::memory::read_title_memory(g.indices + u64::from(t) * 6, &mut ib)
                        {
                            return;
                        }
                        [
                            u32::from(u16::from_le_bytes([ib[0], ib[1]])),
                            u32::from(u16::from_le_bytes([ib[2], ib[3]])),
                            u32::from(u16::from_le_bytes([ib[4], ib[5]])),
                        ]
                    }
                    42 => {
                        let mut ib = [0u8; 12];
                        if !crate::memory::read_title_memory(g.indices + u64::from(t) * 12, &mut ib)
                        {
                            return;
                        }
                        [
                            u32::from_le_bytes([ib[0], ib[1], ib[2], ib[3]]),
                            u32::from_le_bytes([ib[4], ib[5], ib[6], ib[7]]),
                            u32::from_le_bytes([ib[8], ib[9], ib[10], ib[11]]),
                        ]
                    }
                    _ => return,
                }
            } else {
                [t * 3, t * 3 + 1, t * 3 + 2]
            };
            for idx in tri_indices {
                let Some(pos) = read_vertex_pos(g.vertices, g.vertex_stride, g.vertex_format, idx)
                else {
                    return;
                };
                let p = apply_xf(pos);
                for c in p {
                    scratch[out_off..out_off + 4].copy_from_slice(&c.to_le_bytes());
                    out_off += 4;
                }
            }
        }
    }

    let mut guard = rt.positions.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ps) = guard.as_mut() else {
        return;
    };
    if !ps.ensure_pool(&rt.dev) {
        return;
    }
    let need = total_bytes as u64;
    if ps.next_off.saturating_add(need) > ps.pool_cap {
        // Simple ring wrap when full (old offsets invalidated).
        ps.next_off = 64;
        ps.blas_offsets.clear();
        if ps.next_off.saturating_add(need) > ps.pool_cap {
            return;
        }
    }
    let off = ps.next_off;
    if let Some(pool) = ps.pool.as_ref()
        && pool.write_bytes(off as usize, &scratch).is_ok()
    {
        ps.next_off = off + need;
        ps.blas_offsets.insert(dest, off as u32);
        ps.copies_written += 1;
    }
}

// ---------------------------------------------------------------------------
// Pool, Ring, Verdict & Compaction Internal State
// ---------------------------------------------------------------------------

struct RetiredBlas {
    ready_frame: u64,
    ready_seq: u64,
    alloc: Alloc,
    _as: Option<Arc<PooledAccelerationStructure>>,
}

struct BlasPoolState {
    sub: Suballocator,
    pools: Vec<RtBuffer>,
    as_by_slot: HashMap<(u32, u64), Arc<PooledAccelerationStructure>>,
    made_bytes: u64,
    cap_bytes: u64,
    retired: Vec<RetiredBlas>,
}

impl BlasPoolState {
    #[inline]
    fn soft_cap_bytes(&self) -> u64 {
        (self.cap_bytes / 2)
            .clamp(256 << 20, 384 << 20)
            .min(self.cap_bytes)
    }

    #[inline]
    fn chunk_bytes_for_short(short: crate::rt::Short) -> u64 {
        match short {
            crate::rt::Short::Pool => POOL_BYTES,
            crate::rt::Short::Dedicated(b) => b.next_multiple_of(AS_STORAGE_ALIGN),
        }
    }

    fn finalize_blas_alloc(
        &mut self,
        engine: &VulkanRtEngine,
        mut alloc: Alloc,
    ) -> Result<(Alloc, Arc<PooledAccelerationStructure>), Refused> {
        let Some(pool_buf) = self.pools.get(alloc.pool as usize) else {
            self.sub.free(alloc, 0);
            return Err(Refused::NoRoom);
        };
        let pooled = match engine.create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            pool_buf.buffer,
            alloc.offset,
            alloc.size,
        ) {
            Ok(p) => Arc::new(p),
            Err(e) => {
                static ERR_LOG: AtomicU64 = AtomicU64::new(0);
                if ERR_LOG.fetch_add(1, Relaxed) < 8 {
                    tracing::warn!(
                        error = %format!("{e:#}"),
                        offset = alloc.offset,
                        size = alloc.size,
                        "[victory-vulkan][rt] create_as_in_buffer(BLAS) failed"
                    );
                }
                self.sub.free(alloc, 0);
                return Err(Refused::NoRoom);
            }
        };
        alloc.va = pooled.device_address;
        self.as_by_slot
            .insert((alloc.pool, alloc.offset), Arc::clone(&pooled));
        Ok((alloc, pooled))
    }

    fn grow_and_alloc_blas(
        &mut self,
        engine: &VulkanRtEngine,
        dev: &Arc<VulkanDevice>,
        size: u64,
        chunk_bytes: u64,
        frame: u64,
    ) -> Result<(Alloc, Arc<PooledAccelerationStructure>), Refused> {
        if self.made_bytes.saturating_add(chunk_bytes) > self.cap_bytes {
            return Err(Refused::NoRoom);
        }
        let buf = RtBuffer::new_as_pool(dev.clone(), chunk_bytes)
            .map_err(|_| Refused::NoRoom)?;
        let bda = buf.device_address;
        let cap = buf.size;
        let Some(idx) = self.sub.add_pool(bda, cap) else {
            return Err(Refused::NoRoom);
        };
        debug_assert_eq!(idx as usize, self.pools.len());
        self.pools.push(buf);
        self.made_bytes = self.made_bytes.saturating_add(cap);
        RT_TOTAL_VRAM_BYTES.fetch_add(cap, Relaxed);
        tracing::info!(
            pool_idx = idx,
            chunk_mb = cap >> 20,
            total_mb = self.made_bytes >> 20,
            soft_cap_mb = self.soft_cap_bytes() >> 20,
            cap_mb = self.cap_bytes >> 20,
            "[victory-vulkan][rt] grew BLAS pool"
        );
        let alloc = self.sub.alloc(size, frame).map_err(|_| Refused::NoRoom)?;
        self.finalize_blas_alloc(engine, alloc)
    }

    /// Tries to satisfy `size` from existing BLAS pools, or grows immediately while staying
    /// within `soft_cap_bytes`. Returns `Err(Some(chunk_bytes))` when growth would cross
    /// `soft_cap_bytes` so the caller can release `blas_pool`, evict stale BLASes via
    /// `make_room()`, and retry before allocating a new VRAM chunk.
    fn try_alloc_blas_below_soft_cap(
        &mut self,
        engine: &VulkanRtEngine,
        dev: &Arc<VulkanDevice>,
        size: u64,
        frame: u64,
    ) -> Result<(Alloc, Arc<PooledAccelerationStructure>), Option<u64>> {
        match self.sub.alloc(size, frame) {
            Ok(alloc) => self.finalize_blas_alloc(engine, alloc).map_err(|_| None),
            Err(short) => {
                let chunk_bytes = Self::chunk_bytes_for_short(short);
                if self.made_bytes.saturating_add(chunk_bytes) > self.soft_cap_bytes() {
                    return Err(Some(chunk_bytes));
                }
                self.grow_and_alloc_blas(engine, dev, size, chunk_bytes, frame)
                    .map_err(|_| None)
            }
        }
    }

    fn alloc_blas(
        &mut self,
        engine: &VulkanRtEngine,
        dev: &Arc<VulkanDevice>,
        size: u64,
        frame: u64,
    ) -> Result<(Alloc, Arc<PooledAccelerationStructure>), Refused> {
        match self.sub.alloc(size, frame) {
            Ok(alloc) => self.finalize_blas_alloc(engine, alloc),
            Err(short) => {
                let chunk_bytes = Self::chunk_bytes_for_short(short);
                self.grow_and_alloc_blas(engine, dev, size, chunk_bytes, frame)
            }
        }
    }

    fn alloc_blas_existing_only(
        &mut self,
        engine: &VulkanRtEngine,
        size: u64,
        frame: u64,
    ) -> Option<(Alloc, Arc<PooledAccelerationStructure>)> {
        let mut alloc = self.sub.alloc(size, frame).ok()?;
        let pool_buf = self.pools.get(alloc.pool as usize)?;
        let pooled = match engine.create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            pool_buf.buffer,
            alloc.offset,
            alloc.size,
        ) {
            Ok(p) => Arc::new(p),
            Err(_) => {
                self.sub.free(alloc, 0);
                return None;
            }
        };
        alloc.va = pooled.device_address;
        self.as_by_slot
            .insert((alloc.pool, alloc.offset), Arc::clone(&pooled));
        Some((alloc, pooled))
    }

    fn get_as(&self, alloc: Alloc) -> Option<Arc<PooledAccelerationStructure>> {
        self.as_by_slot.get(&(alloc.pool, alloc.offset)).cloned()
    }

    fn retire_blas(&mut self, alloc: Alloc, frame: u64) {
        let handle = self.as_by_slot.remove(&(alloc.pool, alloc.offset));
        self.retired.push(RetiredBlas {
            ready_frame: frame.saturating_add(HOLD),
            ready_seq: 0,
            alloc,
            _as: handle,
        });
    }

    fn retire_blas_with_as(
        &mut self,
        alloc: Alloc,
        handle: Arc<PooledAccelerationStructure>,
        frame: u64,
    ) {
        self.as_by_slot.remove(&(alloc.pool, alloc.offset));
        self.retired.push(RetiredBlas {
            ready_frame: frame.saturating_add(HOLD),
            ready_seq: 0,
            alloc,
            _as: Some(handle),
        });
    }

    fn drain_retired(&mut self, cur_frame: u64, done_seq: u64, cur_submit_seq: u64) {
        let sub = &mut self.sub;
        self.retired.retain_mut(|item| {
            if cur_frame < item.ready_frame {
                return true;
            }
            if item.ready_seq == 0 {
                if cur_submit_seq > done_seq {
                    item.ready_seq = cur_submit_seq;
                    return true;
                }
            } else if done_seq < item.ready_seq {
                return true;
            }
            // Both `HOLD` frames and GPU timeline fence have passed: safe to destroy handle
            // and return pool slice immediately (reclaimed on next `alloc`).
            item._as = None;
            sub.free(item.alloc, 0);
            false
        });
    }

    /// Reclaims only retired entries that already received their GPU submission sequence
    /// from `on_frame_advance` and whose `HOLD` frame window + timeline fence have completed.
    fn drain_retired_completed_only(&mut self, cur_frame: u64, done_seq: u64) {
        let sub = &mut self.sub;
        self.retired.retain_mut(|item| {
            if cur_frame < item.ready_frame || item.ready_seq == 0 || done_seq < item.ready_seq {
                return true;
            }
            item._as = None;
            sub.free(item.alloc, 0);
            false
        });
    }
}

/// Whether bottom levels that are not updated are compacted (`VICTORY_VK_RT_COMPACTION=0`:
/// none is).
fn compaction_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VK_RT_COMPACTION").is_none_or(|v| v != "0"))
}

/// The next number for a job that writes a bottom level (a build, an update, a clone): what
/// an update is recorded as relying on, and what the replay keeps as the last run there.
fn next_job() -> u64 {
    static JOB: AtomicU64 = AtomicU64::new(0);
    JOB.fetch_add(1, Relaxed) + 1
}

struct LeavesPoolState {
    sub: Suballocator,
    retired: Vec<(u64, u64, Alloc)>,
}

impl LeavesPoolState {
    fn alloc(&mut self, bytes: u64, frame: u64) -> Option<Alloc> {
        self.sub.alloc(bytes, frame).ok()
    }

    fn retire(&mut self, alloc: Alloc, frame: u64) {
        self.retired.push((frame.saturating_add(HOLD), 0, alloc));
    }

    fn drain_retired(&mut self, cur_frame: u64, done_seq: u64, cur_submit_seq: u64) {
        let sub = &mut self.sub;
        self.retired.retain_mut(|(ready_frame, ready_seq, alloc)| {
            if cur_frame < *ready_frame {
                return true;
            }
            if *ready_seq == 0 {
                if cur_submit_seq > done_seq {
                    *ready_seq = cur_submit_seq;
                    return true;
                }
            } else if done_seq < *ready_seq {
                return true;
            }
            sub.free(*alloc, 0);
            false
        });
    }
}

#[derive(Default)]
struct DecodeVerdictSlot {
    frame: u64,
    submit_seq: u64,
    entries: Vec<(u64, u64)>, // (dest_addr, built_frame)
}

#[derive(Clone, Copy)]
struct FlaggedDecode {
    dest: u64,
    frame: u64,
    bits: u32,
}

struct DecodeVerdictRing {
    buf: RtBuffer,
    slots: [DecodeVerdictSlot; DECODE_VERDICT_SLOTS],
    marks: decode::Marks,
    pending_flagged: Vec<FlaggedDecode>,
}

impl DecodeVerdictRing {
    fn new(dev: Arc<VulkanDevice>) -> anyhow::Result<Self> {
        let bytes = (DECODE_VERDICT_SLOTS * DECODE_CELLS_PER_SLOT * 4) as u64;
        let buf = RtBuffer::new_host_visible(dev, bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        // SAFETY: persistently mapped host-coherent buffer of `bytes`.
        unsafe { std::ptr::write_bytes(buf.mapped, 0, bytes as usize) };
        Ok(Self {
            buf,
            slots: std::array::from_fn(|_| DecodeVerdictSlot::default()),
            marks: decode::Marks::default(),
            pending_flagged: Vec::new(),
        })
    }

    fn bda(&self) -> u64 {
        self.buf.device_address
    }

    fn harvest_slot(&mut self, slot_idx: usize) {
        let slot = &mut self.slots[slot_idx];
        if slot.entries.is_empty() {
            return;
        }
        let base_word = slot_idx * DECODE_CELLS_PER_SLOT;
        let words_ptr = self.buf.mapped.cast::<u32>();
        for (i, &(dest, built_frame)) in slot.entries.iter().enumerate() {
            // SAFETY: within `DECODE_VERDICT_SLOTS * DECODE_CELLS_PER_SLOT` dwords, GPU finished.
            let bits = unsafe { words_ptr.add(base_word + i).read_volatile() };
            self.marks.told(dest, built_frame, bits != 0);
            if bits != 0 {
                self.pending_flagged.push(FlaggedDecode {
                    dest,
                    frame: built_frame,
                    bits,
                });
            }
            unsafe { words_ptr.add(base_word + i).write_volatile(0) };
        }
        slot.entries.clear();
        slot.submit_seq = 0;
    }

    fn alloc_cell(&mut self, dest: u64, frame: u64, done_seq: u64) -> Option<decode::Cell> {
        let slot_idx = (frame as usize) % DECODE_VERDICT_SLOTS;
        if self.slots[slot_idx].frame != frame {
            let old_frame = self.slots[slot_idx].frame;
            let old_seq = self.slots[slot_idx].submit_seq;
            if !self.slots[slot_idx].entries.is_empty() {
                if frame < old_frame.saturating_add(HOLD) || done_seq < old_seq {
                    return None;
                }
                self.harvest_slot(slot_idx);
            }
            self.slots[slot_idx].frame = frame;
            self.slots[slot_idx].submit_seq = 0;
        }
        let slot = &mut self.slots[slot_idx];
        if slot.entries.len() >= DECODE_CELLS_PER_SLOT {
            return None;
        }
        let local = slot.entries.len();
        slot.entries.push((dest, frame));
        let global_idx = (slot_idx * DECODE_CELLS_PER_SLOT + local) as u32;
        // Zero explicitly before GPU writes.
        // SAFETY: within mapped buffer bounds.
        unsafe { self.buf.mapped.cast::<u32>().add(global_idx as usize).write_volatile(0) };
        Some(decode::Cell {
            index: global_idx,
            held: self.marks.held(dest),
        })
    }

    fn note_submitted(&mut self, slot_idx: usize, seq: u64) {
        if let Some(s) = self.slots.get_mut(slot_idx) {
            s.submit_seq = s.submit_seq.max(seq);
        }
    }

    fn drain_flagged(&mut self, cur_frame: u64, done_seq: u64) -> Vec<FlaggedDecode> {
        for slot_idx in 0..DECODE_VERDICT_SLOTS {
            let ready = !self.slots[slot_idx].entries.is_empty()
                && cur_frame >= self.slots[slot_idx].frame.saturating_add(HOLD)
                && done_seq >= self.slots[slot_idx].submit_seq;
            if ready {
                self.harvest_slot(slot_idx);
            }
        }
        std::mem::take(&mut self.pending_flagged)
    }

    fn marked(&self, dest: u64) -> bool {
        self.marks.held(dest)
    }
}

struct RecordsVerdictMeta {
    count: u32,
    slot: usize,
    start: u64,
    frame: u64,
    submit_seq: u64,
    starts: Option<Arc<[u64]>>,
}

struct RecordsVerdictResult {
    slot: usize,
    start: u64,
    whole: Option<bool>,
    frame: Option<u64>,
    rows: Option<Arc<[u64]>>,
    named: Option<Vec<u32>>,
}

struct RecordsVerdictRing {
    buf: RtBuffer,
    cells: Vec<Option<RecordsVerdictMeta>>,
    cursor: usize,
}

impl RecordsVerdictRing {
    fn new(dev: Arc<VulkanDevice>) -> anyhow::Result<Self> {
        let bytes = (RECORDS_VERDICT_CELLS * RECORDS_CELL_WORDS * 4) as u64;
        let buf = RtBuffer::new_host_visible(dev, bytes, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        // SAFETY: persistently mapped host-coherent buffer of `bytes`.
        unsafe { std::ptr::write_bytes(buf.mapped, 0, bytes as usize) };
        Ok(Self {
            buf,
            cells: (0..RECORDS_VERDICT_CELLS).map(|_| None).collect(),
            cursor: 0,
        })
    }

    fn cell_bda(&self, idx: usize) -> u64 {
        self.buf.device_address + (idx * RECORDS_CELL_WORDS * 4) as u64
    }

    fn mark_unread(&self, idx: usize, code: u32) {
        if idx >= RECORDS_VERDICT_CELLS {
            return;
        }
        let off = idx * RECORDS_CELL_WORDS + UNREAD_WORD;
        // SAFETY: within mapped buffer bounds.
        unsafe { self.buf.mapped.cast::<u32>().add(off).write_volatile(code) };
    }

    fn read_and_clear(&self, idx: usize, meta: RecordsVerdictMeta) -> RecordsVerdictResult {
        let base = idx * RECORDS_CELL_WORDS;
        let words_ptr = self.buf.mapped.cast::<u32>();
        let mut cell = [0u32; RECORDS_CELL_WORDS];
        for (i, dst) in cell.iter_mut().enumerate() {
            // SAFETY: within mapped buffer bounds; GPU work completed.
            *dst = unsafe { words_ptr.add(base + i).read_volatile() };
            unsafe { words_ptr.add(base + i).write_volatile(0) };
        }
        let v = records::verdict(meta.count, &cell);
        card_verdict(v, meta.count);
        let whole = match v {
            records::Verdict::Unrecorded => None,
            records::Verdict::As(TopAs::Whole(_)) => Some(true),
            _ => Some(false),
        };
        let ran = matches!(v, records::Verdict::As(_));
        let named = if ran {
            let n_words = meta
                .starts
                .as_ref()
                .map_or(0, |s| records::named_words(s.len()));
            Some(cell[records::NAMED_AT..records::NAMED_AT + n_words].to_vec())
        } else {
            None
        };
        RecordsVerdictResult {
            slot: meta.slot,
            start: meta.start,
            whole,
            frame: Some(meta.frame),
            rows: meta.starts,
            named,
        }
    }

    fn drain_ready(&mut self, cur_frame: u64, done_seq: u64) -> Vec<RecordsVerdictResult> {
        let mut out = Vec::new();
        for idx in 0..RECORDS_VERDICT_CELLS {
            let ready = self.cells[idx].as_ref().is_some_and(|m| {
                cur_frame >= m.frame.saturating_add(HOLD)
                    && (m.submit_seq == 0 || done_seq >= m.submit_seq)
            });
            if ready && let Some(meta) = self.cells[idx].take() {
                out.push(self.read_and_clear(idx, meta));
            }
        }
        out
    }

    fn alloc_cell(
        &mut self,
        count: u32,
        slot: usize,
        start: u64,
        frame: u64,
        starts: Option<Arc<[u64]>>,
        done_seq: u64,
    ) -> (Option<usize>, Vec<RecordsVerdictResult>) {
        let mut ready = self.drain_ready(frame, done_seq);
        for step in 0..RECORDS_VERDICT_CELLS {
            let idx = (self.cursor + step) % RECORDS_VERDICT_CELLS;
            if self.cells[idx].is_none() {
                // Zero freshly handed out cell.
                let base = idx * RECORDS_CELL_WORDS * 4;
                // SAFETY: within mapped buffer bounds.
                unsafe {
                    std::ptr::write_bytes(self.buf.mapped.add(base), 0, RECORDS_CELL_WORDS * 4);
                }
                self.cells[idx] = Some(RecordsVerdictMeta {
                    count,
                    slot,
                    start,
                    frame,
                    submit_seq: 0,
                    starts,
                });
                self.cursor = (idx + 1) % RECORDS_VERDICT_CELLS;
                return (Some(idx), ready);
            }
        }
        // Fallback: check if any unread cell can be reclaimed immediately.
        for idx in 0..RECORDS_VERDICT_CELLS {
            let base = idx * RECORDS_CELL_WORDS + UNREAD_WORD;
            let unread = unsafe { self.buf.mapped.cast::<u32>().add(base).read_volatile() };
            if unread != 0
                && let Some(meta) = self.cells[idx].take()
            {
                ready.push(self.read_and_clear(idx, meta));
                self.cells[idx] = Some(RecordsVerdictMeta {
                    count,
                    slot,
                    start,
                    frame,
                    submit_seq: 0,
                    starts,
                });
                self.cursor = (idx + 1) % RECORDS_VERDICT_CELLS;
                return (Some(idx), ready);
            }
        }
        (None, ready)
    }

    fn note_submitted(&mut self, idx: usize, seq: u64) {
        if let Some(Some(meta)) = self.cells.get_mut(idx) {
            meta.submit_seq = meta.submit_seq.max(seq);
        }
    }
}

enum CompactionSlot {
    Free,
    Pending {
        guest_addr: u64,
        src_alloc: Alloc,
        src_as: Arc<PooledAccelerationStructure>,
        /// The build its size is asked of ([`CompactionState::built_now`]).
        serial: u64,
        /// That build's job ([`next_job`]): what the mirror's entry must still name for the
        /// compacted copy to take its place.
        job: u64,
        submit_seq: u64,
    },
}

struct PendingCompact {
    guest_addr: u64,
    src_alloc: Alloc,
    src_as: Arc<PooledAccelerationStructure>,
    /// The build of the source the destination was sized for.
    serial: u64,
    /// That build's job: the mirror's entry is given the copy only while it names it.
    job: u64,
    dst_alloc: Alloc,
    dst_as: Arc<PooledAccelerationStructure>,
}

/// The last build recorded into a piece of pool memory.
#[derive(Clone, Copy)]
struct LastBuild {
    /// Its number among all builds recorded, in the order the card runs them.
    serial: u64,
    /// Where the structure's memory ends.
    end: u64,
    /// What wrote it (a build, an update, a compacted copy, a clone) and in which frame.
    kind: &'static str,
    frame: u64,
    /// The job that wrote it ([`next_job`]; 0 for a compacted copy, which has none).
    job: u64,
    /// The structure object it was built as (a new one for memory taken anew).
    object: usize,
    /// How many builds that object has had: more than one is a bottom level the title
    /// builds again in place.
    builds: u32,
}

struct CompactionState {
    pool: RtCompactionQueryPool,
    slots: Vec<CompactionSlot>,
    next_hint: usize,
    ready_copies: VecDeque<PendingCompact>,
    /// By card address: the last build recorded into that memory. A compacted copy is
    /// made only of the build whose size was asked: the title builds many bottom levels
    /// again in the same memory every frame ([`crate::rt::reusable`]), the size comes back
    /// a frame or two after it was asked, and a copy of a later build into a destination
    /// sized for an earlier one writes past its end when the later one compacts larger,
    /// over whatever bottom level lies next in the pool.
    ///
    /// It is also what an update is checked against ([`CompactionState::built_as`]): no two
    /// entries overlap, a write over part of another's memory takes that one out.
    built: std::collections::BTreeMap<u64, LastBuild>,
    serial: u64,
}

impl CompactionState {
    fn new(dev: Arc<VulkanDevice>) -> anyhow::Result<Self> {
        let cap = RtCompactionQueryPool::DEFAULT_CAPACITY;
        let pool = RtCompactionQueryPool::new(dev, cap)?;
        let slots = (0..cap).map(|_| CompactionSlot::Free).collect();
        Ok(Self {
            pool,
            slots,
            next_hint: 0,
            ready_copies: VecDeque::new(),
            built: std::collections::BTreeMap::new(),
            serial: 0,
        })
    }

    /// A build (or an update, or a copy) into the memory of `object` is being recorded: its
    /// number, and how many builds that object has had with it.
    fn built_now(&mut self, object: &PooledAccelerationStructure, kind: &'static str, frame: u64, job: u64) -> LastBuild {
        self.serial += 1;
        let (at, end) = (object.device_address, object.device_address.saturating_add(object.size));
        let object = std::ptr::from_ref(object) as usize;
        let builds = match self.built.get(&at) {
            Some(last) if last.object == object => last.builds.saturating_add(1),
            _ => 1,
        };
        // What this write lies over, in whole or in part, is a built structure no longer.
        let over: Vec<u64> = self
            .built
            .range(..end)
            .rev()
            .take_while(|(_, last)| last.end > at)
            .map(|(&start, _)| start)
            .collect();
        for start in over {
            self.built.remove(&start);
        }
        let now = LastBuild { serial: self.serial, end, kind, frame, job, object, builds };
        self.built.insert(at, now);
        now
    }

    /// For a breadcrumb: what was last written where `object` lies, and what lies next to
    /// it in the pool on either side, as the replay recorded them.
    fn said_around(&self, object: &PooledAccelerationStructure) -> String {
        let (at, end) = (object.device_address, object.device_address.saturating_add(object.size));
        let said = |start: u64, last: &LastBuild| {
            format!("{} {start:#x}..{:#x} serial {} frame {} job {} builds {}", last.kind, last.end, last.serial, last.frame, last.job, last.builds)
        };
        let own = match self.built.get(&at) {
            Some(last) if last.object == std::ptr::from_ref(object) as usize => format!("here last: {}", said(at, last)),
            Some(last) => format!("here last ANOTHER OBJECT: {}", said(at, last)),
            None => "here last: nothing".to_string(),
        };
        let before = self.built.range(..at).next_back().map_or("before: nothing".to_string(), |(&start, last)| {
            format!("before: {} (gap {})", said(start, last), at as i128 - last.end as i128)
        });
        let after = self.built.range(at + 1..).next().map_or("after: nothing".to_string(), |(&start, last)| {
            format!("after: {} (gap {})", said(start, last), start as i128 - end as i128)
        });
        format!("{own} | {before} | {after} | serial now {}", self.serial)
    }

    /// Whether the memory of `object` holds a structure built as that very object, by a
    /// build, update or copy recorded before now in the order the card runs them, and not
    /// written over since. An update reads its source as a structure: of memory that holds
    /// none, the driver's update follows whatever lies there and reads outside every buffer
    /// (the device is lost; what it reports is the place of the update's own code).
    ///
    /// `Some(true)` when it does and the job that wrote it is `expects` (the one the mirror
    /// chose the update over); `Some(false)` when another job's result lies there: the
    /// build the update relies on was recorded in a list the card has not run (dropped, or
    /// still to come), and what lies there may be of another shape, which an update follows
    /// just as blindly. `None` when no structure of that object lies there at all.
    fn built_as(&self, object: &PooledAccelerationStructure, expects: Option<u64>) -> Option<bool> {
        let last = self.built.get(&object.device_address).filter(|last| {
            last.object == std::ptr::from_ref(object) as usize
                && last.end == object.device_address.saturating_add(object.size)
        })?;
        Some(expects.is_none_or(|job| last.job == job))
    }

    /// Whether the memory of `object` still holds the build numbered `serial`.
    fn holds(&self, object: &PooledAccelerationStructure, serial: u64) -> bool {
        self.built.get(&object.device_address).is_some_and(|last| last.serial == serial)
    }

    fn alloc_slot(
        &mut self,
        guest_addr: u64,
        src_alloc: Alloc,
        src_as: Arc<PooledAccelerationStructure>,
        serial: u64,
        job: u64,
    ) -> Option<u32> {
        let cap = self.slots.len();
        for step in 0..cap {
            let idx = (self.next_hint + step) % cap;
            if matches!(self.slots[idx], CompactionSlot::Free) {
                self.slots[idx] = CompactionSlot::Pending {
                    guest_addr,
                    src_alloc,
                    src_as,
                    serial,
                    job,
                    submit_seq: 0,
                };
                self.next_hint = (idx + 1) % cap;
                return Some(idx as u32);
            }
        }
        None
    }

    fn note_submitted(&mut self, q_idx: u32, seq: u64) {
        if let Some(CompactionSlot::Pending { submit_seq, .. }) = self.slots.get_mut(q_idx as usize)
        {
            *submit_seq = seq;
        }
    }
}

struct PendingBlas {
    wave_idx: usize,
    dst: vk::AccelerationStructureKHR,
    src: Option<vk::AccelerationStructureKHR>,
    scratch_bda: u64,
    flags: vk::BuildAccelerationStructureFlagsKHR,
}

#[derive(Default)]
struct ExecScratch {
    decode_items: Vec<(u64, u64, [u32; ITEM_WORDS])>,
    raw_words: Vec<u32>,
    runs: Vec<(u64, u32, u32)>,
    touched_decode_slots: Vec<usize>,
    undecoded: Vec<bool>,
    compact_queries: Vec<(vk::AccelerationStructureKHR, u32)>,
    compact_handles: Vec<vk::AccelerationStructureKHR>,
    written: Vec<u64>,
    pending_batch: Vec<PendingBlas>,
    batch_geoms: Vec<BlasGeometryInput>,
    spans: Vec<(usize, usize)>,
    vetoed: Vec<bool>,
    table_words: Vec<u32>,
    job_words: Vec<u32>,
    tlas_batch: Vec<TlasBatchItem>,
    tlas_written: Vec<u64>,
}

struct ExecRingBufs {
    half: usize,
    scratch: [RtBuffer; 2],
    scratch_cursor: u64,
    scratch_align: u64,
    decode: [RtBuffer; 2],
    decode_cursor: u64,
    upload_inst: [RtBuffer; 2],
    upload_inst_cursor: u64,
    card_inst: [RtBuffer; 2],
    card_inst_cursor: u64,
    job_staging: [RtBuffer; 2],
    job_staging_cursor: u64,
    in_flight_overflow: Vec<(u64, RtBuffer)>,
    cached_table: Option<(usize, u64, u64, u64, u32, u32)>, // (half, frame, gen, bda, rows, refused)
}

struct ExecRings {
    rings: ExecRingBufs,
    tmp: ExecScratch,
}

impl ExecRings {
    fn new(dev: Arc<VulkanDevice>) -> anyhow::Result<Self> {
        Ok(Self {
            rings: ExecRingBufs::new(dev)?,
            tmp: ExecScratch::default(),
        })
    }
}

impl ExecRingBufs {
    fn new(dev: Arc<VulkanDevice>) -> anyhow::Result<Self> {
        let scratch_align =
            u64::from(dev.caps.min_acceleration_structure_scratch_offset_alignment).max(256);
        let scratch = [
            RtBuffer::new_device_local(
                dev.clone(),
                SCRATCH_HALF_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            )?,
            RtBuffer::new_device_local(
                dev.clone(),
                SCRATCH_HALF_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            )?,
        ];
        let decode_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::TRANSFER_DST;
        let decode = [
            RtBuffer::new_device_local(dev.clone(), DECODE_HALF_BYTES, decode_usage)?,
            RtBuffer::new_device_local(dev.clone(), DECODE_HALF_BYTES, decode_usage)?,
        ];
        let inst_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let upload_inst = [
            RtBuffer::new_host_visible(dev.clone(), UPLOAD_INST_HALF_BYTES, inst_usage)?,
            RtBuffer::new_host_visible(dev.clone(), UPLOAD_INST_HALF_BYTES, inst_usage)?,
        ];
        let card_inst = [
            RtBuffer::new_device_local(dev.clone(), CARD_INST_HALF_BYTES, inst_usage)?,
            RtBuffer::new_device_local(dev.clone(), CARD_INST_HALF_BYTES, inst_usage)?,
        ];
        let job_staging = [
            RtBuffer::new_host_visible(
                dev.clone(),
                JOB_STAGING_HALF_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?,
            RtBuffer::new_host_visible(
                dev,
                JOB_STAGING_HALF_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?,
        ];
        Ok(Self {
            half: 0,
            scratch,
            scratch_cursor: 0,
            scratch_align,
            decode,
            decode_cursor: 0,
            upload_inst,
            upload_inst_cursor: 0,
            card_inst,
            card_inst_cursor: 0,
            job_staging,
            job_staging_cursor: 0,
            in_flight_overflow: Vec::new(),
            cached_table: None,
        })
    }

    fn flip(&mut self) {
        self.half ^= 1;
        self.scratch_cursor = 0;
        self.decode_cursor = 0;
        self.upload_inst_cursor = 0;
        self.card_inst_cursor = 0;
        self.job_staging_cursor = 0;
        self.cached_table = None;
    }

    fn alloc_scratch(&mut self, size: u64) -> Option<u64> {
        let req = size.max(self.scratch_align);
        let at = self.scratch_cursor.checked_next_multiple_of(self.scratch_align)?;
        let buf = &self.scratch[self.half];
        if at.checked_add(req)? > buf.size {
            return None;
        }
        self.scratch_cursor = at + req;
        Some(buf.device_address + at)
    }

    fn reset_scratch(&mut self) {
        self.scratch_cursor = 0;
    }

    fn alloc_decode(&mut self, size: u64) -> Option<(u64, u32)> {
        let req = size.max(DECODE_ALIGN);
        let at = self.decode_cursor.checked_next_multiple_of(DECODE_ALIGN)?;
        let buf = &self.decode[self.half];
        if at.checked_add(req)? > buf.size {
            return None;
        }
        let off = u32::try_from(at).ok()?;
        self.decode_cursor = at + req;
        Some((buf.device_address + at, off))
    }

    fn reset_decode(&mut self) {
        self.decode_cursor = 0;
    }

    fn decode_base_bda(&self) -> u64 {
        self.decode[self.half].device_address
    }

    fn alloc_card_inst(&mut self, bytes: u64) -> Option<u64> {
        let req = bytes.max(INSTANCE_ALIGN);
        let at = self.card_inst_cursor.checked_next_multiple_of(INSTANCE_ALIGN)?;
        let buf = &self.card_inst[self.half];
        if at.checked_add(req)? > buf.size {
            return None;
        }
        self.card_inst_cursor = at + req;
        Some(buf.device_address + at)
    }

    fn reset_card_inst(&mut self) {
        self.card_inst_cursor = 0;
    }

    /// Allocates `bytes` (aligned to `align`) in host-visible `job_staging` (or
    /// spills to an overflow host-visible `RtBuffer` retired on batch completion).
    fn write_host_staging(
        &mut self,
        dev: &Arc<VulkanDevice>,
        bytes: &[u8],
        align: u64,
        as_build_input: bool,
        tags: &mut VkRtBatchSubmitTags,
    ) -> Option<u64> {
        let len = bytes.len() as u64;
        if len == 0 {
            return Some(self.job_staging[self.half].device_address);
        }
        let (ring_buf, cursor) = if as_build_input {
            (&self.upload_inst[self.half], &mut self.upload_inst_cursor)
        } else {
            (&self.job_staging[self.half], &mut self.job_staging_cursor)
        };
        let at = cursor.checked_next_multiple_of(align.max(4))?;
        if at.saturating_add(len) <= ring_buf.size {
            if ring_buf.write_bytes(at as usize, bytes).is_ok() {
                *cursor = at + len;
                return Some(ring_buf.device_address + at);
            }
        }
        // Host-visible overflow buffer (0 VRAM, retired when batch completes).
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | if as_build_input {
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            } else {
                vk::BufferUsageFlags::empty()
            };
        let ov = RtBuffer::new_host_visible(dev.clone(), len.max(AS_STORAGE_ALIGN), usage).ok()?;
        ov.write_bytes(0, bytes).ok()?;
        let bda = ov.device_address;
        tags.overflow_staging.push(ov);
        Some(bda)
    }
}

struct VkRtState {
    dev: Arc<VulkanDevice>,
    engine: VulkanRtEngine,
    helpers: VulkanRtHelpers,
    mode: crate::rt::Mode,
    places: bool,
    working: AtomicBool,
    blas_pool: Mutex<BlasPoolState>,
    // Shared TLAS + veto + empty pool buffer (held alive for the run).
    _tlas_pool: RtBuffer,
    tlas_stride: u64,
    tlas_slots: [Arc<PooledAccelerationStructure>; TOP_SLOTS],
    veto_blas: Arc<PooledAccelerationStructure>,
    veto_tlas: Arc<PooledAccelerationStructure>,
    empty_tlas: Arc<PooledAccelerationStructure>,
    positions: Mutex<Option<PositionsPoolState>>,
    /// Map from Set 0 view-heap descriptor slot -> title TLAS address for `heap` RT replacements.
    heap_tlas_slots: Mutex<HashMap<u32, u64>>,
    leaves_seal_buf: Option<RtBuffer>,
    leaves_pool: Mutex<Option<LeavesPoolState>>,
    decode_verdicts: Mutex<DecodeVerdictRing>,
    records_verdicts: Mutex<RecordsVerdictRing>,
    compaction: Mutex<CompactionState>,
    exec: Mutex<ExecRings>,
    // Telemetry counters
    blas_builds: AtomicU64,
    blas_updates: AtomicU64,
    blas_clones: AtomicU64,
    tlas_builds: AtomicU64,
    compacted_count: AtomicU64,
    compacted_saved_bytes: AtomicU64,
    /// Compactions given up because the source was built again after its size was asked:
    /// by the replay's count of builds there, or by the mirror's entry naming another job.
    compaction_stale: AtomicU64,
    /// Builds again in place of a bottom level that may be compacted: no size asked.
    compaction_not_asked: AtomicU64,
    /// Compacted copies ready for a bottom level whose entry had meanwhile become another
    /// build in the same memory: not given to it.
    compaction_rebuilt: AtomicU64,
    /// At replay: updates downgraded to full builds (0: source not built there; 1: job mismatch).
    replay_update_built: [AtomicU64; 2],
    helper_dispatches: AtomicU64,
    leaves_unread_count: AtomicU64,
    records_veto_count: AtomicU64,
    rt_views_bound: AtomicU64,
}

static VK_RT: OnceLock<VkRtState> = OnceLock::new();
static HAS_PENDING_COMPACTIONS: AtomicBool = AtomicBool::new(false);

#[inline]
fn rt_state() -> Option<&'static VkRtState> {
    VK_RT.get().filter(|s| s.working.load(Relaxed))
}

pub(crate) fn is_working() -> bool {
    rt_state().is_some()
}

/// Lock-free conservative check whether any compacted BLAS copies are queued in
/// `CompactionState::ready_copies`. Never returns `false` while work is pending.
#[inline]
pub fn has_pending_compactions() -> bool {
    HAS_PENDING_COMPACTIONS.load(Acquire)
}

/// Returns the 64-bit `VkAccelerationStructureKHR` device address of the empty TLAS
/// (clean miss when a title structure view has no built host TLAS yet).
pub(crate) fn empty_tlas_bda() -> u64 {
    rt_state().map_or(0, |rt| rt.empty_tlas.device_address)
}

/// Resolves a title TLAS address (from `<hash>.<stage>.views` root table descriptor) to
/// its live Vulkan `VkAccelerationStructureKHR` BDA, falling back to `empty_tlas` so
/// `TraceRayInline` cleanly misses instead of faulting.
pub(crate) fn tlas_bda_for_title(title_addr: u64) -> u64 {
    let Some(rt) = rt_state() else {
        return 0;
    };
    rt.rt_views_bound.fetch_add(1, Relaxed);
    if title_addr != 0
        && let Some(slot) = mirror().slots.slot_for(title_addr)
    {
        return rt.tlas_slots[slot].device_address;
    }
    rt.empty_tlas.device_address
}

/// Returns the BDA of the triangle positions pool (`u<SLOT_POOL> space1`) or its
/// zeroed sentinel buffer when disabled/unpopulated.
pub(crate) fn positions_pool_bda() -> u64 {
    let Some(rt) = rt_state() else {
        return 0;
    };
    rt.positions
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, PositionsPoolState::pool_bda)
}

/// Returns the BDA of the per-TLAS instance positions-offset array (`u<SLOT_INSTANCES + k> space1`)
/// for `title_addr`, or the `0xFFFF_FFFF` sentinel array when no host TLAS is bound.
pub(crate) fn instances_bda_for_title(title_addr: u64) -> u64 {
    let Some(rt) = rt_state() else {
        return 0;
    };
    let slot = (title_addr != 0).then(|| mirror().slots.slot_for(title_addr)).flatten();
    let guard = rt.positions.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ps) = guard.as_ref() else {
        return 0;
    };
    match slot {
        Some(s) => ps.slot_instances_bda(s),
        None => ps.sentinel_instances.device_address,
    }
}

/// Registers view-heap slot `slot` as holding a `RaytracingAccelerationStructure` view
/// targeting `title_addr`, returning the real Vulkan TLAS BDA to write into Set 0
/// (`tlas_slots[s]` if tied, else `empty_tlas`).
pub(crate) fn bind_heap_tlas_slot(slot: u32, title_addr: u64) -> u64 {
    let Some(rt) = rt_state() else {
        return 0;
    };
    rt.heap_tlas_slots
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(slot, title_addr);
    if title_addr != 0
        && let Some(tlas_slot) = mirror().slots.slot_for(title_addr)
    {
        return rt.tlas_slots[tlas_slot].device_address;
    }
    rt.empty_tlas.device_address
}

/// Unregisters view-heap slot `slot` when overwritten by a non-RTAS view or cleared.
pub(crate) fn unbind_heap_tlas_slot(slot: u32) {
    let Some(rt) = rt_state() else {
        return;
    };
    if let Ok(mut map) = rt.heap_tlas_slots.lock() {
        map.remove(&slot);
    }
}

/// Refreshes any registered view-heap RTAS slots targeting `title_addr` with the live
/// Vulkan TLAS BDA whenever a TLAS is tied or rebuilt.
fn refresh_heap_tlas_slots_for(rt: &VkRtState, title_addr: u64, tlas_bda: u64) {
    if title_addr == 0 || tlas_bda == 0 {
        return;
    }
    let slots: Vec<u32> = rt
        .heap_tlas_slots
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|(&slot, &target)| (target == title_addr).then_some(slot))
        .collect();
    for slot in slots {
        let _ = vulkan_bridge::write_acceleration_structure_slot(slot, tlas_bda);
    }
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------

/// Initializes native Vulkan hardware RT (`VkRtState`) inside the 8 GiB VRAM budget.
/// Returns `true` if Vulkan RT is active and ready to build/trace acceleration structures.
pub(crate) fn init(rt_mode: crate::rt::Mode, places: bool) -> bool {
    if let Some(existing) = VK_RT.get() {
        return existing.working.load(Relaxed);
    }
    if rt_mode == crate::rt::Mode::Off {
        return false;
    }
    let Some(dev) = vulkan_bridge::vk_device() else {
        return false;
    };
    if !dev.caps.has_acceleration_structure
        || !dev.caps.has_ray_query
        || !dev.caps.has_ray_traversal_primitive_culling
    {
        return false;
    }

    let started = std::time::Instant::now();
    let engine = match VulkanRtEngine::new(dev.clone()) {
        Ok(e) => e,
        Err(e) => {
            tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan][rt] VulkanRtEngine::new failed");
            return false;
        }
    };
    let vk_cache = vulkan_bridge::vk_pipeline_cache();
    let helpers = match VulkanRtHelpers::with_vk_cache(dev.clone(), vk_cache) {
        Ok(h) => h,
        Err(e) => {
            tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan][rt] VulkanRtHelpers init failed");
            return false;
        }
    };

    let default_pool_cap_mb = default_pool_cap_mb_for_vram(device_local_vram_total_bytes(&dev));
    let pool_cap_mb: u64 = std::env::var("VICTORY_VK_RT_POOL_MB")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default_pool_cap_mb)
        .clamp(64, 4096);
    let pool_cap_bytes = pool_cap_mb << 20;
    let init_chunks = INITIAL_POOL_CHUNKS.min((pool_cap_bytes / POOL_BYTES).max(1) as usize);

    let mut blas_sub = Suballocator::default();
    let mut blas_pools = Vec::with_capacity(init_chunks);
    let mut made_bytes = 0u64;
    for _ in 0..init_chunks {
        let chunk_sz = POOL_BYTES.min(pool_cap_bytes.saturating_sub(made_bytes));
        if chunk_sz < AS_STORAGE_ALIGN {
            break;
        }
        match RtBuffer::new_as_pool(dev.clone(), chunk_sz) {
            Ok(buf) => {
                let bda = buf.device_address;
                let sz = buf.size;
                if blas_sub.add_pool(bda, sz).is_some() {
                    blas_pools.push(buf);
                    made_bytes = made_bytes.saturating_add(sz);
                }
            }
            Err(e) => {
                tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan][rt] initial BLAS pool alloc failed");
                return false;
            }
        }
    }

    // Query TLAS + veto + empty sizes and pack ALL 16 TLAS slots + veto/empty into ONE RtBuffer!
    let tlas_flags = vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
    let Ok(tlas_sizes) = engine.query_tlas_sizes(TOP_CAPACITY, tlas_flags) else {
        tracing::warn!("[victory-vulkan][rt] query_tlas_sizes(TOP_CAPACITY) failed");
        return false;
    };
    let tlas_stride = tlas_sizes
        .acceleration_structure_size
        .max(AS_STORAGE_ALIGN)
        .next_multiple_of(AS_STORAGE_ALIGN);

    let veto_aabb_desc = [AabbGeometryDesc {
        aabb_bda: 0,
        stride: 24,
        primitive_count: 1,
        opaque: false,
        no_duplicate_any_hit: false,
    }];
    let Ok(veto_blas_sizes) = engine.query_blas_aabb_sizes(&veto_aabb_desc, tlas_flags) else {
        return false;
    };
    let veto_blas_sz = veto_blas_sizes
        .acceleration_structure_size
        .max(AS_STORAGE_ALIGN)
        .next_multiple_of(AS_STORAGE_ALIGN);
    let Ok(veto_tlas_sizes) = engine.query_tlas_sizes(1, tlas_flags) else {
        return false;
    };
    let veto_tlas_sz = veto_tlas_sizes
        .acceleration_structure_size
        .max(AS_STORAGE_ALIGN)
        .next_multiple_of(AS_STORAGE_ALIGN);
    let Ok(empty_tlas_sizes) = engine.query_tlas_sizes(0, tlas_flags) else {
        return false;
    };
    let empty_tlas_sz = empty_tlas_sizes
        .acceleration_structure_size
        .max(AS_STORAGE_ALIGN)
        .next_multiple_of(AS_STORAGE_ALIGN);

    let tlas_pool_total = tlas_stride * (TOP_SLOTS as u64) + veto_blas_sz + veto_tlas_sz + empty_tlas_sz;
    let tlas_pool = match RtBuffer::new_as_pool(dev.clone(), tlas_pool_total) {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(error = %format!("{e:#}"), total_mb = tlas_pool_total >> 20, "[victory-vulkan][rt] TLAS pool alloc failed");
            return false;
        }
    };

    let mut tlas_vec = Vec::with_capacity(TOP_SLOTS);
    for i in 0..TOP_SLOTS {
        match engine.create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            tlas_pool.buffer,
            (i as u64) * tlas_stride,
            tlas_stride,
        ) {
            Ok(a) => tlas_vec.push(Arc::new(a)),
            Err(e) => {
                tracing::warn!(error = %format!("{e:#}"), slot = i, "[victory-vulkan][rt] create TLAS slot failed");
                return false;
            }
        }
    }
    let tlas_slots: [Arc<PooledAccelerationStructure>; TOP_SLOTS] = match tlas_vec.try_into() {
        Ok(arr) => arr,
        Err(_) => return false,
    };

    let veto_blas_off = (TOP_SLOTS as u64) * tlas_stride;
    let veto_tlas_off = veto_blas_off + veto_blas_sz;
    let empty_tlas_off = veto_tlas_off + veto_tlas_sz;
    let Ok(veto_blas) = engine
        .create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
            tlas_pool.buffer,
            veto_blas_off,
            veto_blas_sz,
        )
        .map(Arc::new)
    else {
        return false;
    };
    let Ok(veto_tlas) = engine
        .create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            tlas_pool.buffer,
            veto_tlas_off,
            veto_tlas_sz,
        )
        .map(Arc::new)
    else {
        return false;
    };
    let Ok(empty_tlas) = engine
        .create_as_in_buffer(
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            tlas_pool.buffer,
            empty_tlas_off,
            empty_tlas_sz,
        )
        .map(Arc::new)
    else {
        return false;
    };

    // Leaves + Seal (+ optional Places) buffer (64 / 65 / 67 MiB when `guides(mode)`).
    let is_native = native(rt_mode);
    let is_guided = guides(rt_mode);
    let (leaves_seal_buf, leaves_pool) = if is_guided {
        let extra = if is_native {
            SEAL_BYTES + if places { PLACES_BYTES } else { 0 }
        } else {
            0
        };
        let total = LEAF_TABLE_BYTES + extra;
        match RtBuffer::new_device_local(
            dev.clone(),
            total,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        ) {
            Ok(buf) => {
                let mut sub = Suballocator::default();
                sub.add_pool(buf.device_address, LEAF_TABLE_BYTES);
                (
                    Some(buf),
                    Some(LeavesPoolState {
                        sub,
                        retired: Vec::new(),
                    }),
                )
            }
            Err(e) => {
                tracing::warn!(error = %format!("{e:#}"), mb = total >> 20, "[victory-vulkan][rt] leaves+seal buffer alloc failed");
                (None, None)
            }
        }
    } else {
        (None, None)
    };

    let Ok(decode_verdicts) = DecodeVerdictRing::new(dev.clone()) else {
        tracing::warn!("[victory-vulkan][rt] decode verdict ring alloc failed");
        return false;
    };
    let Ok(records_verdicts) = RecordsVerdictRing::new(dev.clone()) else {
        tracing::warn!("[victory-vulkan][rt] records verdict ring alloc failed");
        return false;
    };
    let Ok(compaction) = CompactionState::new(dev.clone()) else {
        tracing::warn!("[victory-vulkan][rt] compaction query pool init failed");
        return false;
    };
    let Ok(exec_rings) = ExecRings::new(dev.clone()) else {
        tracing::warn!("[victory-vulkan][rt] execution rings alloc failed");
        return false;
    };

    // Build veto BLAS + veto TLAS + empty TLAS + clone veto into all 16 TLAS slots + zero leaves/seal.
    let init_stage = match RtBuffer::new_host_visible(
        dev.clone(),
        4096,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
    ) {
        Ok(b) => b,
        Err(_) => return false,
    };
    // Write VETO_BOX (6 floats = 24 B) at offset 0, and 1 InstanceRecord (64 B) at offset 64.
    let mut aabb_bytes = [0u8; 24];
    for (i, &f) in VETO_BOX.iter().enumerate() {
        aabb_bytes[i * 4..(i + 1) * 4].copy_from_slice(&f.to_le_bytes());
    }
    let veto_inst = victory_vulkan::pack_instance_desc(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        0,
        0xFF,
        0,
        vk::GeometryInstanceFlagsKHR::empty(),
        veto_blas.device_address,
    );
    let inst_bytes: [u8; 64] = unsafe { std::mem::transmute(veto_inst) };
    if init_stage.write_bytes(0, &aabb_bytes).is_err()
        || init_stage.write_bytes(64, &inst_bytes).is_err()
    {
        return false;
    }

    let init_scratch_bda = exec_rings.rings.scratch[0].device_address;
    let init_aabb_geom = [AabbGeometryDesc {
        aabb_bda: init_stage.device_address,
        stride: 24,
        primitive_count: 1,
        opaque: false,
        no_duplicate_any_hit: false,
    }];
    let leaves_vk_buf = leaves_seal_buf.as_ref().map(|b| (b.buffer, b.size));

    if let Err(e) = vulkan_bridge::vk_submit_init_cmd(|rec| {
        if let Some((buf, size)) = leaves_vk_buf {
            unsafe {
                dev.device.cmd_fill_buffer(rec.raw(), buf, 0, size, 0);
            }
            rec.memory_barrier(
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
        }
        engine.cmd_build_blas_aabbs_handle(
            rec,
            veto_blas.handle,
            &init_aabb_geom,
            init_scratch_bda,
            tlas_flags,
        );
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
        engine.cmd_build_tlas_handle(
            rec,
            veto_tlas.handle,
            None,
            init_stage.device_address + 64,
            1,
            init_scratch_bda,
            tlas_flags,
        );
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
        engine.cmd_build_tlas_handle(
            rec,
            empty_tlas.handle,
            None,
            init_stage.device_address + 64,
            0,
            init_scratch_bda,
            tlas_flags,
        );
        VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
        for slot_as in &tlas_slots {
            engine.cmd_copy_handle(
                rec,
                veto_tlas.handle,
                slot_as.handle,
                vk::CopyAccelerationStructureModeKHR::CLONE,
            );
        }
        VulkanRtEngine::cmd_barrier_build_to_trace(rec);
    }) {
        tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan][rt] initial veto/TLAS build failed");
        return false;
    }
    drop(init_stage);

    // Publish all 16 TLAS BDAs to Set 0 `VK_RT_VIEWS_BASE + 0..16` (NO twin rewrite!)
    // and `leaves_seal_buf` to `VK_RT_VIEWS_BASE + 16` (WITH twin rewrite!).
    for (slot, tlas) in tlas_slots.iter().enumerate() {
        let _ = vulkan_bridge::vk_desc_heap_write_tlas(slot as u32, tlas.device_address);
    }
    if let Some(ref lb) = leaves_seal_buf {
        let _ = vulkan_bridge::vk_desc_heap_write_leaf_view(lb.device_address, lb.size);
    }
    // Zero-publish slot table (all 16 slots inactive until first top-level build).
    let _ = vulkan_bridge::vk_write_rt_table(&[[0u32; 4]; TOP_SLOTS]);

    let leaves_bytes = leaves_seal_buf.as_ref().map_or(0, |b| b.size);
    let initial_vram_bytes = made_bytes
        .saturating_add(exec_rings.rings.scratch[0].size)
        .saturating_add(exec_rings.rings.scratch[1].size)
        .saturating_add(exec_rings.rings.decode[0].size)
        .saturating_add(exec_rings.rings.decode[1].size)
        .saturating_add(exec_rings.rings.card_inst[0].size)
        .saturating_add(exec_rings.rings.card_inst[1].size)
        .saturating_add(tlas_pool.size)
        .saturating_add(leaves_bytes);
    let leaves_mb = leaves_bytes >> 20;
    let total_vram_mb = initial_vram_bytes >> 20;

    tracing::info!(
        mode = ?rt_mode,
        places,
        blas_init_mb = made_bytes >> 20,
        blas_cap_mb = pool_cap_mb,
        scratch_mb = (SCRATCH_HALF_BYTES * 2) >> 20,
        decode_mb = (DECODE_HALF_BYTES * 2) >> 20,
        card_inst_mb = (CARD_INST_HALF_BYTES * 2) >> 20,
        tlas_pool_mb = tlas_pool.size >> 20,
        tlas_stride_kb = tlas_stride >> 10,
        leaves_seal_mb = leaves_mb,
        total_vram_mb,
        ms = format_args!("{:.1}", started.elapsed().as_secs_f64() * 1e3),
        "[victory-vulkan][rt] initialized native Vulkan hardware RT bridge"
    );

    let positions_state = PositionsPoolState::new(&dev);

    let state = VkRtState {
        dev,
        engine,
        helpers,
        mode: rt_mode,
        places,
        working: AtomicBool::new(true),
        blas_pool: Mutex::new(BlasPoolState {
            sub: blas_sub,
            pools: blas_pools,
            as_by_slot: HashMap::with_capacity(2048),
            made_bytes,
            cap_bytes: pool_cap_bytes,
            retired: Vec::new(),
        }),
        _tlas_pool: tlas_pool,
        tlas_stride,
        tlas_slots,
        veto_blas,
        veto_tlas,
        empty_tlas,
        positions: Mutex::new(positions_state),
        heap_tlas_slots: Mutex::new(HashMap::new()),
        leaves_seal_buf,
        leaves_pool: Mutex::new(leaves_pool),
        decode_verdicts: Mutex::new(decode_verdicts),
        records_verdicts: Mutex::new(records_verdicts),
        compaction: Mutex::new(compaction),
        exec: Mutex::new(exec_rings),
        blas_builds: AtomicU64::new(0),
        blas_updates: AtomicU64::new(0),
        blas_clones: AtomicU64::new(0),
        tlas_builds: AtomicU64::new(0),
        compacted_count: AtomicU64::new(0),
        compacted_saved_bytes: AtomicU64::new(0),
        compaction_stale: AtomicU64::new(0),
        compaction_not_asked: AtomicU64::new(0),
        compaction_rebuilt: AtomicU64::new(0),
        replay_update_built: [const { AtomicU64::new(0) }; 2],
        helper_dispatches: AtomicU64::new(0),
        leaves_unread_count: AtomicU64::new(0),
        records_veto_count: AtomicU64::new(0),
        rt_views_bound: AtomicU64::new(0),
    };
    if VK_RT.set(state).is_ok() {
        RT_TOTAL_VRAM_BYTES.store(initial_vram_bytes, Relaxed);
    }
    is_working()
}

// ---------------------------------------------------------------------------
// Format & flag translation helpers
// ---------------------------------------------------------------------------

fn vk_vertex_format(dxgi: u32) -> Option<vk::Format> {
    match dxgi {
        6 => Some(vk::Format::R32G32B32_SFLOAT),
        10 => Some(vk::Format::R16G16B16A16_SFLOAT),
        13 => Some(vk::Format::R16G16B16A16_SNORM),
        34 => Some(vk::Format::R16G16_SFLOAT),
        37 => Some(vk::Format::R16G16_SNORM),
        _ => None,
    }
}

fn vk_index_type(dxgi: u32) -> Option<vk::IndexType> {
    match dxgi {
        0 => Some(vk::IndexType::NONE_KHR),
        42 => Some(vk::IndexType::UINT32),
        57 => Some(vk::IndexType::UINT16),
        _ => None,
    }
}

fn vk_build_flags(dxr_flags: u32, allow_compaction: bool) -> vk::BuildAccelerationStructureFlagsKHR {
    let mut f = vk::BuildAccelerationStructureFlagsKHR::empty();
    if dxr_flags & ALLOW_UPDATE != 0 {
        f |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
    }
    if dxr_flags & PREFER_FAST_TRACE != 0 {
        f |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
    } else if dxr_flags & PREFER_FAST_BUILD != 0 {
        f |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD;
    } else if dxr_flags & MINIMIZE_MEMORY != 0 {
        f |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
    }
    if allow_compaction && (dxr_flags & ALLOW_UPDATE == 0) {
        f |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
        if !f.contains(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_BUILD) {
            f |= vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE;
        }
    }
    f
}

fn plan_to_vk_geom(
    plan: &Plan,
    indices_bda: u64,
    vertices_bda: u64,
    transform_bda: u64,
) -> Result<TriangleGeometryDesc, Refused> {
    if !aligned(plan, indices_bda, vertices_bda, transform_bda) {
        return Err(Refused::Align);
    }
    let vertex_format = vk_vertex_format(plan.vertex_format).ok_or(Refused::VertexFormat)?;
    let index_type = vk_index_type(plan.index_format).ok_or(Refused::IndexFormat)?;
    let primitive_count = if index_type != vk::IndexType::NONE_KHR {
        plan.index_count / 3
    } else {
        plan.vertex_count / 3
    };
    Ok(TriangleGeometryDesc {
        vertex_format,
        vertex_bda: vertices_bda,
        vertex_stride: plan.vertex_stride,
        max_vertex: plan.vertex_count.saturating_sub(1),
        index_type,
        index_bda: if index_type != vk::IndexType::NONE_KHR {
            indices_bda
        } else {
            0
        },
        transform_bda: if plan.transform.is_some() {
            transform_bda
        } else {
            0
        },
        primitive_count,
        opaque: (plan.flags & 0x1) != 0,
        no_duplicate_any_hit: (plan.flags & 0x2) != 0,
    })
}

// ---------------------------------------------------------------------------
// Mirror helpers (pure-Rust state reused from `crate::rt`)
// ---------------------------------------------------------------------------

/// For the report of a lost device: the frame the table was last looked at for the card
/// (`publish`), the last one it changed in, the last one the title built structures in, and
/// the last one a compacted copy was recorded in with how many there have been.
static SAID_FRAMES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// What the walks are told to trace and how old it is, for the report of a lost device: a
/// row the table still gives the card for a slot that would get none now is a top level
/// that may be traced after the bottom levels it names were let go.
pub(crate) fn fault_said() -> Option<String> {
    let rt = rt_state()?;
    let frame = crate::frame::current();
    let [looked, changed, built, compacted, compactions] = SAID_FRAMES.each_ref().map(|f| f.load(Relaxed));
    let mut out = format!(
        "frame {frame}; the table last looked at in frame {looked}, last changed in {changed}; structures last built in {built}; a compacted copy last recorded in the present {compacted} ({compactions} so far, {} given up for a source built again, {} builds again in place asked no size)",
        rt.compaction_stale.load(Relaxed),
        rt.compaction_not_asked.load(Relaxed)
    );
    match crate::rt::mirror_if_free() {
        Some(m) => {
            let rows: Vec<String> = m
                .table
                .iter()
                .enumerate()
                .filter(|(_, row)| row[3] != 0)
                .map(|(i, row)| format!("{i}: {:#x}+{:#x}", u64::from(row[0]) | u64::from(row[1]) << 32, row[2]))
                .collect();
            out.push_str(&format!("; rows the card has: [{}]; slots: {}", rows.join(", "), m.slots.said(frame)));
        }
        None => out.push_str("; (the mirror is held)"),
    }
    if let Ok(bp) = rt.blas_pool.try_lock() {
        let soonest = bp.retired.iter().map(|r| r.ready_frame).min();
        out.push_str(&format!("; bottom levels let go and waiting: {} (the soonest free from frame {soonest:?})", bp.retired.len()));
    }
    Some(out)
}

fn publish(m: &mut Mirror, frame: u64) {
    let sealed = native(mode());
    let now = if sealed {
        m.slots.table_native(frame)
    } else {
        m.slots.table(frame)
    };
    SAID_FRAMES[0].store(frame, Relaxed);
    if now != m.table {
        SAID_FRAMES[1].store(frame, Relaxed);
    }
    if now != m.table && vulkan_bridge::vk_write_rt_table(&now) {
        m.table = now;
    }
    let assisting = m.table == now
        && if sealed {
            m.slots.assisting_native(frame)
        } else {
            m.slots.assisting(frame)
        };
    crate::rt::ASSISTING.store(assisting, Relaxed);
    let left_out = !sealed && m.table == now && m.slots.rows_left_out(frame) != 0;
    crate::rt::ROWS_LEFT_OUT.store(left_out, Relaxed);
}

fn let_go(rt: &VkRtState, gone: impl IntoIterator<Item = Entry>) {
    let frame = crate::frame::current();
    let sealing = native(rt.mode);
    let gone: Vec<Entry> = gone.into_iter().collect();
    if gone.is_empty() {
        return;
    }
    if sealing {
        mirror().gone_items(&gone, sealing, frame);
    }
    let mut bp = rt.blas_pool.lock().unwrap_or_else(|e| e.into_inner());
    let mut lp = rt.leaves_pool.lock().unwrap_or_else(|e| e.into_inner());
    for entry in gone {
        bp.retire_blas(entry.alloc, frame);
        if let (Some(table), Some(lpool)) = (entry.leaves, lp.as_mut()) {
            lpool.retire(table, frame);
        }
    }
}

fn drop_at(rt: &VkRtState, start: u64) -> bool {
    let gone = mirror().map.remove(start);
    let was = gone.is_some();
    if let Some(entry) = gone.as_ref() {
        missing_trace::note(
            Kind::Gone,
            missing_trace::Gone::Dropped as u32,
            start,
            entry.title_len,
            0,
            0,
        );
    }
    let_go(rt, gone);
    was
}

fn make_room(rt: &VkRtState, frame: u64, need: u64) {
    let gone = {
        let mut m = mirror();
        let gone = m.map.evict(frame, need);
        let named_by = gone.iter().fold(0u16, |bits, e| bits | e.named_by);
        if m.slots.stale(named_by) != 0 {
            publish(&mut m, frame);
        }
        gone
    };
    if gone.is_empty() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                need,
                "[victory-vulkan][rt] BLAS pool at cap and all structures named within last {} frames",
                HOLD
            );
        });
    }
    MIRRORED.evicted.fetch_add(gone.len() as u64, Relaxed);
    let_go(rt, gone);
}

/// Allocates a BLAS slot, reclaiming completed retired entries first and triggering
/// `make_room()` LRU eviction BEFORE growing `BlasPoolState` past `soft_cap_bytes`
/// (`256–384 MiB`), only allocating a new 64 MiB VRAM chunk if eviction still couldn't fit
/// the allocation (and never exceeding `cap_bytes`).
fn alloc_blas_with_soft_eviction(
    rt: &VkRtState,
    size: u64,
    frame: u64,
) -> Result<(Alloc, Arc<PooledAccelerationStructure>), Refused> {
    let done_seq = vulkan_bridge::vk_completed_seq();
    let need_evict = {
        let mut bp = rt.blas_pool.lock().unwrap_or_else(|e| e.into_inner());
        bp.drain_retired_completed_only(frame, done_seq);
        match bp.try_alloc_blas_below_soft_cap(&rt.engine, &rt.dev, size, frame) {
            Ok(got) => return Ok(got),
            Err(Some(_chunk_bytes)) => true,
            Err(None) => false,
        }
    };
    if !need_evict {
        return Err(Refused::NoRoom);
    }
    // Soft cap reached: evict stale BLAS entries outside `blas_pool` lock first.
    make_room(rt, frame, size.max(POOL_BYTES / 4));
    let mut bp = rt.blas_pool.lock().unwrap_or_else(|e| e.into_inner());
    let done_seq = vulkan_bridge::vk_completed_seq();
    bp.drain_retired_completed_only(frame, done_seq);
    if let Some(got) = bp.alloc_blas_existing_only(&rt.engine, size, frame) {
        return Ok(got);
    }
    bp.alloc_blas(&rt.engine, &rt.dev, size, frame)
}

fn slots_now(rt: &VkRtState) {
    let frame = crate::frame::current();
    SAID_FRAMES[2].store(frame, Relaxed);
    let done_seq = vulkan_bridge::vk_completed_seq();
    let flagged = rt
        .decode_verdicts
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .drain_flagged(frame, done_seq);
    let mut said = Vec::new();
    let gone: Vec<Entry> = {
        let mut m = mirror();
        let mut gone = Vec::new();
        for f in &flagged {
            let taken = m.map.take_decoded(f.dest, f.frame);
            if taken.is_empty() {
                continue;
            }
            for (start, entry) in taken {
                m.map.refused(start, Refused::Stream);
                gone.push(entry);
            }
            said.push(*f);
        }
        let named_by = gone.iter().fold(0u16, |bits, e| bits | e.named_by);
        m.slots.stale(named_by);
        publish(&mut m, frame);
        gone
    };
    for f in &said {
        tracing::debug!(
            dest = format_args!("{:#x}", f.dest),
            built_frame = f.frame,
            bits = format_args!("{:#x}", f.bits),
            "[victory-vulkan][rt] decode pass flagged BLAS; evicted"
        );
    }
    decode::count(decode::FLAGGED, gone.len() as u64);
    MIRRORED.refused[Refused::Stream.index()].fetch_add(gone.len() as u64, Relaxed);
    let_go(rt, gone);
}

fn apply_records_verdicts(verdicts: Vec<RecordsVerdictResult>, frame: u64) {
    if verdicts.is_empty() {
        return;
    }
    let mut m = mirror();
    let mut changed = false;
    for s in verdicts {
        if let Some(whole) = s.whole {
            changed |= m.slots.card_verdict(s.slot, s.start, whole);
        }
        if let Some(v_frame) = s.frame {
            if let (Some(rows), Some(bits)) = (s.rows.as_deref(), s.named.as_deref()) {
                m.map.card_named(v_frame, s.slot, rows, bits);
            }
            m.map.card_resolved(v_frame);
        }
    }
    if changed {
        publish(&mut m, frame);
    }
}

fn requeue_seals(kept: Vec<seal::Item>) {
    if kept.is_empty() {
        return;
    }
    let mut m = mirror();
    let later = std::mem::replace(&mut m.sealing, kept);
    m.sealing.extend(later);
}

// ---------------------------------------------------------------------------
// Planning bottom levels & top levels on the title's recording thread
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Want<'a> {
    dest: u64,
    source: u64,
    title_len: u64,
    flags: u32,
    geometries: Result<&'a [GeometryDesc], Refused>,
    static_: bool,
    retried: bool,
}

fn vk_source_offset(copy: &VkCopyRef, at: u64, len: u64) -> Result<(u32, u64), Refused> {
    let offset = copy.offset_of(at).ok_or(Refused::NoCopy)?;
    if offset % 4 != at % 4 {
        return Err(Refused::Align);
    }
    if offset
        .checked_add(len)
        .is_none_or(|end| end > u64::from(u32::MAX) || end > copy.buf_len)
    {
        return Err(Refused::NoCopy);
    }
    Ok((offset as u32, copy.base_bda))
}

fn place_vk_geometries(
    rt: &VkRtState,
    geometries: Vec<Geometry<VkCopyRef>>,
    dest: u64,
    frame: u64,
) -> Result<(Vec<TriangleGeometryDesc>, Vec<(u64, u64)>, Vec<VkDecodePart>, Option<decode::Cell>), Refused> {
    let mut vk_geoms = Vec::with_capacity(geometries.len());
    let mut reads = Vec::with_capacity(2 * geometries.len());
    let mut decode_parts = Vec::new();

    let needs_decode = geometries
        .iter()
        .any(|g| g.plan.decode_indices.is_some() || g.plan.decode_positions.is_some());
    let cell = if needs_decode {
        let done_seq = vulkan_bridge::vk_completed_seq();
        let c = rt
            .decode_verdicts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc_cell(dest, frame, done_seq)
            .ok_or(Refused::NoRoom)?;
        Some(c)
    } else {
        None
    };

    let mut counted = [0u64; 4];
    for (gi, g) in geometries.into_iter().enumerate() {
        let idx_bda = match (g.plan.indices, g.indices.as_ref()) {
            (None, _) => 0,
            (Some((at, len)), Some(copy)) => {
                if copy.left(at) < len {
                    return Err(Refused::NoCopy);
                }
                reads.push((at, len));
                copy.bda_of(at).ok_or(Refused::NoCopy)?
            }
            (Some(_), None) => return Err(Refused::NoCopy),
        };
        let (v_at, v_len) = g.plan.vertices;
        if g.vertices.left(v_at) < v_len {
            return Err(Refused::NoCopy);
        }
        reads.push((v_at, v_len));
        let vtx_bda = g.vertices.bda_of(v_at).ok_or(Refused::NoCopy)?;

        let xf_bda = match (g.plan.transform, g.transform.as_ref()) {
            (None, _) => 0,
            (Some((at, len)), Some(copy)) => {
                if copy.left(at) < len {
                    return Err(Refused::NoCopy);
                }
                reads.push((at, len));
                copy.bda_of(at).ok_or(Refused::NoCopy)?
            }
            (Some(_), None) => return Err(Refused::NoCopy),
        };

        // For decoded parts, placeholder aligned BDAs are validated here and patched to
        // `decode_ring_bda + dst` inside `execute_rt_batch` when recording GPU commands.
        let mut eff_idx_bda = idx_bda;
        let mut eff_vtx_bda = vtx_bda;

        if let Some((from, part)) = g.plan.decode_indices {
            let copy = g.indices.as_ref().ok_or(Refused::NoCopy)?;
            let (start, len) = g.plan.indices.ok_or(Refused::NoCopy)?;
            let (src_off, title_bda) = vk_source_offset(copy, from, len - (from - start))?;
            eff_idx_bda = DECODE_ALIGN; // aligned non-zero placeholder for size query
            let kind = match part {
                Part::Clusters { .. } => decode::CLUSTERS,
                Part::Plain { .. } => decode::PLAIN,
                Part::Positions { .. } => decode::POSITIONS,
            };
            counted[kind] += 1;
            counted[decode::BYTES] += part.out_bytes();
            decode_parts.push(VkDecodePart {
                geom_index: gi,
                is_positions: false,
                copy_id: copy.id,
                title_bda,
                src_off,
                part,
            });
        }
        if let Some((from, part)) = g.plan.decode_positions {
            let (start, len) = g.plan.vertices;
            let (src_off, title_bda) = vk_source_offset(&g.vertices, from, len - (from - start))?;
            eff_vtx_bda = DECODE_ALIGN; // aligned non-zero placeholder for size query
            counted[decode::POSITIONS] += 1;
            counted[decode::BYTES] += part.out_bytes();
            decode_parts.push(VkDecodePart {
                geom_index: gi,
                is_positions: true,
                copy_id: g.vertices.id,
                title_bda,
                src_off,
                part,
            });
        }

        vk_geoms.push(plan_to_vk_geom(&g.plan, eff_idx_bda, eff_vtx_bda, xf_bda)?);
    }

    for (k, &n) in counted.iter().enumerate() {
        decode::count(k, n);
    }

    Ok((vk_geoms, reads, decode_parts, cell))
}

fn built_vk_bottom(
    rt: &VkRtState,
    want: &Want<'_>,
    held: Option<Entry>,
    frame: u64,
) -> Result<(VkBottomJob, Entry, Over), Refused> {
    let refuse = |held: Option<Entry>, why: Refused| -> Result<(VkBottomJob, Entry, Over), Refused> {
        let_go(rt, held);
        Err(why)
    };
    let geometries = match want.geometries {
        Ok(g) => g,
        Err(why) => return refuse(held, why),
    };
    missing_trace::compressed(want.dest, want.title_len, geometries);

    let signature = Signature::of(geometries);
    let (mut over, mut flags) = bottom_how(held.as_ref(), &signature, want.flags, want.dest, want.source);
    let keeping = crate::asked_for!("VICTORY_RT_UNCHANGED_UPDATES");
    let marked = keeping
        && rt
            .decode_verdicts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .marked(want.dest);
    let before = kept_checks(over, held.as_ref(), marked, keeping);

    let mut unwritten = |k: &KeptIndices, _copy: &VkCopyRef| -> bool {
        let (from, to) = (k.range.0 as usize, k.range.0.saturating_add(k.range.1) as usize);
        if from >= to {
            return false;
        }
        range_unwritten(
            k.asked,
            false,
            crate::watch::landed_lately(from, to - from, frame.saturating_sub(k.frame).saturating_add(1)),
            || crate::watch::writes(from, to, true),
        )
    };
    let askings: Vec<u64> = if keeping && flags & ALLOW_UPDATE != 0 {
        geometries
            .iter()
            .map(|g| match g.indices {
                0 => 0,
                at => crate::watch::writes(at as usize, (at as usize).saturating_add(1), true)
                    .map_or(0, |(now, _)| now),
            })
            .collect()
    } else {
        Vec::new()
    };
    let reuse = before.map(|kept| Reuse {
        kept,
        unwritten: &mut unwritten,
    });
    let geoms = match planned(
        geometries,
        vulkan_bridge::vk_find_copy,
        crate::memory::read_title_memory,
        reuse,
    ) {
        Ok(g) => g,
        Err(why) => return refuse(held, why),
    };
    let kept_now = if keeping && flags & ALLOW_UPDATE != 0 {
        let kept = kept_after(&geoms, before, frame, &askings);
        decode::count(decode::KEPT, geoms.iter().filter(|g| g.reused).count() as u64);
        kept
    } else {
        crate::rt::Kept::default()
    };

    let (vk_geoms, reads, decode_parts, cell) =
        match place_vk_geometries(rt, geoms, want.dest, frame) {
            Ok(p) => p,
            Err(why) => return refuse(held, why),
        };
    if decode_parts.is_empty() {
        populate_blas_positions(rt, want.dest, geometries);
    }
    if want.title_len == 0 {
        return refuse(held, Refused::Unread);
    }

    // Static / non-ALLOW_UPDATE BLASes opt into async compaction on Vulkan.
    let allow_compaction = (flags & ALLOW_UPDATE == 0) && (flags & PERFORM_UPDATE == 0) && compaction_on();
    let query_vk_flags = vk_build_flags(flags & !PERFORM_UPDATE, allow_compaction);

    let sizes = match sizes_kept(over, held.as_ref(), keeping) {
        Some(s) => {
            decode::count(decode::KEPT_SIZES, 1);
            s
        }
        None => match rt.engine.query_blas_triangle_sizes(&vk_geoms, query_vk_flags) {
            Ok(bs) => Sizes {
                result: bs.acceleration_structure_size,
                scratch: bs.build_scratch_size,
                update_scratch: bs.update_scratch_size,
            },
            Err(_) => return refuse(held, Refused::NoRoom),
        },
    };
    // One too small to be worth compacting is built without the flags compaction adds
    // (`final_compact`): its sizes are asked again with the flags it is built with, as the
    // driver's answer holds for those flags alone, and the larger of the two is taken.
    let compact = allow_compaction && sizes.result >= COMPACTION_MIN_SIZE;
    let sizes = if allow_compaction && !compact {
        match rt.engine.query_blas_triangle_sizes(&vk_geoms, vk_build_flags(flags & !PERFORM_UPDATE, false)) {
            Ok(bs) => Sizes {
                result: sizes.result.max(bs.acceleration_structure_size),
                scratch: sizes.scratch.max(bs.build_scratch_size),
                update_scratch: sizes.update_scratch.max(bs.update_scratch_size),
            },
            Err(_) => return refuse(held, Refused::NoRoom),
        }
    } else {
        sizes
    };

    let reused = reusable(held.as_ref(), want.retried, frame, sizes.result);
    if over == Over::Update && reused.is_none() {
        over = Over::Rebuild;
        flags &= !PERFORM_UPDATE;
    }

    let moved = held.is_some() && reused.is_none();
    let kept_from = reused.and(held.as_ref().map(|e| e.named_from));
    let mut named_from = named_from_after(want.retried, moved, kept_from, frame);
    if cell.is_some_and(|c| c.held) {
        named_from = named_from.max(frame.saturating_add(HOLD + 1));
        decode::count(decode::HELD, 1);
    }
    let retried = want.retried
        || (reused.is_some() && held.as_ref().is_some_and(|e| e.retried && frame < e.named_from));
    let held_table = reused.and(held.as_ref().and_then(|e| e.leaves));

    // Check single-BLAS scratch fits inside one 32 MiB scratch ring half.
    let scratch_need = if over == Over::Update {
        sizes.update_scratch
    } else {
        sizes.scratch
    };
    if scratch_need > SCRATCH_HALF_BYTES {
        MIRRORED.short_scratch.fetch_add(1, Relaxed);
        return refuse(held, Refused::NoRoom);
    }
    // Check single-BLAS total decode output fits inside one 8 MiB decode ring half.
    let decode_need: u64 = decode_parts
        .iter()
        .map(|p| p.part.out_bytes().next_multiple_of(DECODE_ALIGN))
        .sum();
    if decode_need > DECODE_HALF_BYTES {
        decode::count(decode::NO_ROOM, 1);
        return refuse(held, Refused::NoRoom);
    }

    // (The job an update reads the result of: the last on what it updates.)
    let expects = (over == Over::Update).then(|| held.as_ref().map_or(0, |e| e.job));
    let job_number = next_job();

    // Allocate or reuse pooled BLAS storage + VkAccelerationStructureKHR handle.
    let (alloc, dst_as, src_update_as) = match reused {
        Some(alloc) => {
            let existing = rt
                .blas_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_as(alloc);
            let Some(as_obj) = existing else {
                return refuse(held, Refused::NoRoom);
            };
            let src_upd = (over == Over::Update).then(|| Arc::clone(&as_obj));
            (alloc, as_obj, src_upd)
        }
        None => {
            let_go(rt, held);
            match alloc_blas_with_soft_eviction(rt, sizes.result, frame) {
                Ok((alloc, as_obj)) => (alloc, as_obj, None),
                Err(why) => {
                    make_room(rt, frame, sizes.result);
                    MIRRORED.short_pool.fetch_add(1, Relaxed);
                    return Err(why);
                }
            }
        }
    };

    // Leaf table suballocation in `leaves_seal_buf` (for guided / native modes).
    let guided = guides(rt.mode);
    let once = guided && leaves::once(geometries);
    let layout = leaves::layout(geometries).filter(|_| guided && !once);
    if once {
        leaves::count(ONCE, 1);
    } else if guided && layout.is_none() {
        leaves::count(NOT_TRIANGLES, 1);
    }
    let kept_leaf = leaves::reuse(
        held_table,
        over == Over::Update,
        layout.as_ref().map(leaves::Layout::bytes),
    );
    if let Some(gone_tbl) = kept_leaf.free
        && let Some(lpool) = rt.leaves_pool.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        lpool.retire(gone_tbl, frame);
    }
    let table = match (kept_leaf.fill, &layout) {
        (true, Some(layout)) => kept_leaf.keep.or_else(|| {
            rt.leaves_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .and_then(|lp| lp.alloc(layout.bytes(), frame))
        }),
        _ => kept_leaf.keep,
    };
    let fill = match (kept_leaf.fill, table, layout) {
        (true, Some(table), Some(layout)) => Some(Fill {
            table,
            dest: want.dest,
            title_len: want.title_len,
            layout,
        }),
        _ => None,
    };

    // (By the size asked, not the memory's: a small one in larger memory it reuses is
    // built with the flags its sizes were asked with.)
    let final_compact = compact && over != Over::Update;
    let final_vk_flags = vk_build_flags(flags & !PERFORM_UPDATE, final_compact);

    let expects = src_update_as.as_ref().and(expects);
    let job = VkBottomJob {
        dest_addr: want.dest,
        title_len: want.title_len,
        dst_as,
        src_update_as,
        alloc,
        geoms: vk_geoms,
        vk_flags: final_vk_flags,
        allow_compaction: final_compact,
        scratch_size: scratch_need,
        build_scratch_size: sizes.scratch,
        job: job_number,
        expects,
        reads,
        decode_parts,
        decode_cell: cell.map(|c| c.index),
        leaves: fill,
        seal: None,
    };
    let mut entry = Entry::new(want.title_len, alloc, signature, flags, frame, want.static_);
    entry.named_from = named_from;
    entry.retried = retried;
    entry.leaves = table;
    entry.sizes = Some(sizes);
    entry.checked = kept_now;
    entry.decoded_in = cell.map(|_| (want.dest, frame));
    entry.job = job_number;
    Ok((job, entry, over))
}

fn made_vk_bottom(
    rt: &VkRtState,
    want: &Want<'_>,
    mut held: Option<Entry>,
    frame: u64,
) -> Result<(VkBottomJob, Entry, Over), Refused> {
    let sealing = native(rt.mode);
    let carried = carried_seal(&mut held, sealing);
    match built_vk_bottom(rt, want, held, frame) {
        Ok((mut job, mut entry, over)) if sealing => {
            let (id, generation) = mirror().seal_built(carried, over == Over::Update, frame);
            entry.seal = id;
            entry.generation = generation;
            let cell = job
                .decode_cell
                .map(|index| decode::Cell { index, held: false });
            job.seal = bottom_item(id, generation, cell);
            Ok((job, entry, over))
        }
        Ok(got) => Ok(got),
        Err(why) => {
            if let Some((id, _)) = carried {
                mirror().seal_gone(id, frame);
            }
            Err(why)
        }
    }
}

fn bottom_job(rt: &VkRtState, want: &Want<'_>) -> Result<(VkBottomJob, Over), Refused> {
    if want.dest == 0 {
        return Err(Refused::Unread);
    }
    let frame = crate::frame::current();
    let (held, carried, len) = {
        let mut m = mirror();
        let held = m.map.remove(want.dest);
        let len = kept_title_len(held.as_ref(), want.flags, want.dest, want.source, want.title_len);
        if want.flags & PERFORM_UPDATE != 0 && held.is_none() {
            MIRRORED.over_nothing.fetch_add(1, Relaxed);
        }
        if !want.retried {
            m.retry.forget_overlapping(want.dest, len);
        }
        let spoiled = m.slots.spoil(want.dest, len);
        let marked = held.as_ref().map_or(0, |e| m.slots.stale(e.named_by));
        if spoiled + marked != 0 {
            publish(&mut m, frame);
        }
        let card = m.slots.card_mask();
        let carried = held.as_ref().map_or(card, |e| e.named_by & card);
        (held, carried, len)
    };
    let want = &Want {
        title_len: len,
        ..*want
    };
    let (job, mut entry, over) = match made_vk_bottom(rt, want, held, frame) {
        Ok(got) => got,
        Err(why) => {
            mirror().map.refused(want.dest, why);
            return Err(why);
        }
    };
    let kept = {
        let mut m = mirror();
        entry.named_by |= carried;
        let kept = m.map.insert(want.dest, entry);
        if kept.is_err() {
            m.map.refused(want.dest, Refused::NoRoom);
        }
        let named_by = kept
            .as_ref()
            .map_or(0, |dropped| dropped.iter().fold(0u16, |bits, e| bits | e.named_by));
        if m.slots.stale(named_by) != 0 {
            publish(&mut m, frame);
        }
        kept
    };
    match kept {
        Ok(dropped) => {
            let_go(rt, dropped);
            Ok((job, over))
        }
        Err(entry) => {
            let_go(rt, [entry]);
            Err(Refused::NoRoom)
        }
    }
}

fn retries(
    rt: &VkRtState,
    tally: &mut Tally,
    bottoms: &mut Vec<VkBottomJob>,
    noted: &mut Vec<(u64, Option<StaticBuild>)>,
) {
    let taken = mirror().retry.take(RETRIES_A_CALL);
    if taken.is_empty() {
        return;
    }
    let mut back = Vec::new();
    for build in taken {
        let want = Want {
            dest: build.dest,
            source: 0,
            title_len: build.title_len,
            flags: build.flags,
            geometries: Ok(&build.geometries),
            static_: true,
            retried: true,
        };
        let made = bottom_job(rt, &want);
        missing_trace::note(
            Kind::Retry,
            missing_trace::ours_detail(made.as_ref().err().copied()),
            build.dest,
            build.title_len,
            0,
            0,
        );
        match made {
            Ok((job, _)) => {
                tally.retried += 1;
                bottoms.push(job);
                noted.push((build.dest, Some(build)));
            }
            Err(Refused::NoRoom) => back.push(build),
            Err(why) => {
                tally.refused(why);
                tally.lost += 1;
            }
        }
    }
    if !back.is_empty() {
        let mut m = mirror();
        let before = m.retry.lost();
        m.retry.give_back(back);
        tally.lost += m.retry.lost() - before;
    }
}

fn wait_statics(tally: &mut Tally, builds: impl IntoIterator<Item = StaticBuild>) {
    let mut m = mirror();
    for build in builds {
        if !m.retry.push(build) {
            tally.lost += 1;
        }
    }
}

fn top_job_whole(
    rt: &VkRtState,
    at: u64,
    count: u32,
    frame: u64,
    slot: usize,
    dst_as: Arc<PooledAccelerationStructure>,
) -> Result<(VkTopJob, crate::rt::Patched), Refused> {
    let bytes = count as usize * INSTANCE_BYTES;
    records_in_upload(at, bytes as u64, crate::upload::block(at as usize))?;
    let sizes = rt
        .engine
        .query_tlas_sizes(count, vk_build_flags(TOP_FLAGS, false))
        .map_err(|_| Refused::NoRoom)?;
    if sizes.acceleration_structure_size > rt.tlas_stride
        || sizes.build_scratch_size > SCRATCH_HALF_BYTES
    {
        return Err(Refused::NoRoom);
    }
    let mut dst = vec![
        crate::rt::InstanceRecord {
            transform: [0.0; 12],
            id_mask: 0,
            contribution_flags: 0,
            structure: 0,
        };
        count as usize
    ];
    let mut title_blases: Vec<u64> = if crate::shader_replace::has_rt_replacements() {
        Vec::with_capacity(count as usize)
    } else {
        Vec::new()
    };
    let (patched, found) = {
        let mut m = mirror();
        // SAFETY: `records_in_upload` proved `[at, at + bytes)` lies inside the title's upload block.
        let src: &[u8] = unsafe { std::slice::from_raw_parts(at as *const u8, bytes) };
        if crate::shader_replace::has_rt_replacements() {
            for chunk in src.chunks_exact(INSTANCE_BYTES) {
                let blas_va = u64::from_le_bytes(chunk[56..64].try_into().unwrap());
                title_blases.push(blas_va);
            }
        }
        let patched = patch_instances(src, &mut dst, |structure| m.map.named(structure, frame, slot));
        let found = if patched.missing_active != 0 && missing_trace::wanted() {
            missing_trace::targets(&m, src, at, frame)
        } else {
            Vec::new()
        };
        (patched, found)
    };
    if !title_blases.is_empty()
        && let Ok(guard) = rt.positions.lock()
        && let Some(ps) = guard.as_ref()
    {
        ps.write_slot_instances(slot, &title_blases);
    }
    if !found.is_empty() {
        missing_trace::said(found, "in upload memory, as patched (Vulkan)");
    }
    let job = VkTopJob {
        slot,
        dst_as,
        scratch_size: sizes.build_scratch_size,
        kind: VkTopJobKind::Upload { records: dst },
        seal: None,
    };
    Ok((job, patched))
}

#[allow(clippy::too_many_arguments)]
fn top_job_on_card(
    rt: &VkRtState,
    at: u64,
    count: u32,
    frame: u64,
    slot: usize,
    start: u64,
    len: u64,
    dst_as: Arc<PooledAccelerationStructure>,
) -> Result<VkTopJob, Refused> {
    if !at.is_multiple_of(4) {
        return Err(Refused::Align);
    }
    let sizes = rt
        .engine
        .query_tlas_sizes(count, vk_build_flags(TOP_FLAGS, false))
        .map_err(|_| Refused::NoRoom)?;
    if sizes.acceleration_structure_size > rt.tlas_stride
        || sizes.build_scratch_size > SCRATCH_HALF_BYTES
        || u64::from(count) * (INSTANCE_BYTES as u64) > CARD_INST_HALF_BYTES
    {
        return Err(Refused::NoRoom);
    }

    let done_seq = vulkan_bridge::vk_completed_seq();
    let (table, table_gen, starts) = {
        let mut m = mirror();
        m.map.card_marks(frame);
        let map_gen = m.map.generation();
        let table = m.map.card_table(frame, native(rt.mode));
        let starts: Arc<[u64]> = table
            .rows
            .iter()
            .map(|row| u64::from(row[0]) | (u64::from(row[1]) << 32))
            .collect();
        (Arc::new(table), map_gen, starts)
    };

    let (cell_opt, verdicts) = rt
        .records_verdicts
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .alloc_cell(count, slot, start, frame, Some(starts), done_seq);
    apply_records_verdicts(verdicts, frame);
    let Some(verdict_cell) = cell_opt else {
        mirror().map.card_resolved(frame);
        return Err(Refused::NoRoom);
    };

    Ok(VkTopJob {
        slot,
        dst_as,
        scratch_size: sizes.build_scratch_size,
        kind: VkTopJobKind::Card {
            at,
            count,
            table,
            table_frame: frame,
            table_gen,
            verdict_cell,
            slot: slot as u32,
            start,
            frame: frame as u32,
            len,
        },
        seal: None,
    })
}

fn top_job(rt: &VkRtState, top: &TopBuild, frame: u64) -> Result<(usize, VkTopJob, TopAs), Option<usize>> {
    let len = top.title_len.max(1);
    let (tie, gone) = {
        let mut m = mirror();
        let gone = m.map.take_overlapping(top.dest, top.dest.saturating_add(len));
        m.retry.forget_overlapping(top.dest, len);
        let named_by = gone.iter().fold(0u16, |bits, e| bits | e.named_by);
        let changed = m.slots.spoil_others(top.dest, len) + m.slots.stale(named_by);
        let tie = m.slots.tie(top.dest, top.title_len, frame);
        if changed != 0 {
            publish(&mut m, frame);
        }
        (tie, gone)
    };
    let_go(rt, gone);
    let tie = tie.ok_or(None)?;
    let dst_as = Arc::clone(&rt.tlas_slots[tie.slot]);

    let (as_, job) = match top_asked(top) {
        Err(why) => (TopAs::Veto(why), None),
        Ok((at, count)) => match top_job_whole(rt, at, count, frame, tie.slot, Arc::clone(&dst_as)) {
            Ok((job, patched)) => (top_as(Ok(count), Some(patched)), Some(job)),
            Err(Refused::NotInUpload) => {
                match top_job_on_card(rt, at, count, frame, tie.slot, top.dest, top.title_len, Arc::clone(&dst_as)) {
                    Ok(job) => (TopAs::Card(count), Some(job)),
                    Err(why) => (TopAs::Veto(why), None),
                }
            }
            Err(why) => (TopAs::Veto(why), None),
        },
    };
    let mut job = match (as_, job) {
        (TopAs::Whole(_) | TopAs::Card(_), Some(job)) => {
            if matches!(job.kind, VkTopJobKind::Card { .. })
                && let Ok(guard) = rt.positions.lock()
                && let Some(ps) = guard.as_ref()
            {
                ps.clear_slot_instances(tie.slot, TOP_CAPACITY as usize);
            }
            job
        }
        _ => {
            if let Ok(guard) = rt.positions.lock()
                && let Some(ps) = guard.as_ref()
            {
                ps.clear_slot_instances(tie.slot, TOP_CAPACITY as usize);
            }
            VkTopJob {
                slot: tie.slot,
                dst_as,
                scratch_size: 0,
                kind: VkTopJobKind::VetoClone,
                seal: None,
            }
        }
    };
    // Refresh any view-heap RTAS slots targeting `top.dest` so `heap` replacement shaders
    // immediately observe the tied Vulkan TLAS BDA.
    refresh_heap_tlas_slots_for(rt, top.dest, rt.tlas_slots[tie.slot].device_address);
    if native(rt.mode) && !matches!(job.kind, VkTopJobKind::Card { .. }) {
        job.seal = Some(seal::Item::Row {
            slot: tie.slot as u32,
            whole: false,
            start: top.dest,
            frame: frame as u32,
        });
    }
    Ok((tie.slot, job, as_))
}

fn enqueue_seal(rt: &VkRtState, list: *const c_void, items: Vec<seal::Item>) -> bool {
    if list.is_null() || items.is_empty() || !native(rt.mode) || rt.leaves_seal_buf.is_none() {
        return false;
    }
    let mut all = std::mem::take(&mut mirror().sealing);
    let queued = all.len();
    all.extend(items.iter().copied());
    let kept = all[..queued].to_vec();
    let done = crate::list::external(
        list.cast(),
        Box::new(move |host| {
            vulkan_bridge::record_rt_seal(host.vk_id(), VkRtSealCmd { items: all });
            false
        }),
    );
    if !done {
        requeue_seals(kept);
    }
    done
}

fn enqueue_refill(rt: &VkRtState, list: *const c_void, dest: u64) {
    if !guides(rt.mode) || rt.leaves_seal_buf.is_none() {
        return;
    }
    let frame = crate::frame::current();
    let fill = {
        let mut m = mirror();
        let Some(entry) = m.map.get_mut(dest) else {
            return;
        };
        if leaves::once_signed(&entry.signature) {
            leaves::count(ONCE, 1);
            return;
        }
        let Some(layout) = leaves::layout_signed(&entry.signature) else {
            leaves::count(NOT_TRIANGLES, 1);
            return;
        };
        let kept = leaves::reuse(entry.leaves, false, Some(layout.bytes()));
        let mut lp = rt.leaves_pool.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(gone), Some(pool)) = (kept.free, lp.as_mut()) {
            pool.retire(gone, frame);
        }
        entry.leaves = kept
            .keep
            .or_else(|| lp.as_mut().and_then(|p| p.alloc(layout.bytes(), frame)));
        entry.leaves.map(|table| Fill {
            table,
            dest,
            title_len: entry.title_len,
            layout,
        })
    };
    if let Some(fill) = fill {
        let _ = crate::list::external(
            list.cast(),
            Box::new(move |host| {
                vulkan_bridge::record_rt_leaves(
                    host.vk_id(),
                    VkRtLeavesCmd {
                        fills: vec![fill],
                        places: Vec::new(),
                    },
                );
                false
            }),
        );
    }
}

fn record_batch(
    rt: &VkRtState,
    list: *const c_void,
    bottoms: Vec<VkBottomJob>,
    tops: Vec<VkTopJob>,
    noted: Vec<(u64, Option<StaticBuild>)>,
    mut tally: Tally,
    slots: Vec<(usize, bool, bool)>,
    topped: TopTally,
) {
    let bottom_count = bottoms.len() as u64;
    let cards: Vec<usize> = tops
        .iter()
        .filter_map(|t| match &t.kind {
            VkTopJobKind::Card { verdict_cell, .. } => Some(*verdict_cell),
            _ => None,
        })
        .collect();

    let is_native = native(rt.mode);
    let queued_seals = if is_native {
        std::mem::take(&mut mirror().sealing)
    } else {
        Vec::new()
    };
    let kept_seals = queued_seals.clone();

    let recorded = if bottoms.is_empty() && tops.is_empty() && queued_seals.is_empty() {
        true
    } else if list.is_null() {
        false
    } else {
        let batch = VkRtBatchCmd {
            native_mode: is_native && rt.leaves_seal_buf.is_some(),
            places_mode: rt.places,
            queued_seals,
            bottoms,
            tops,
        };
        crate::list::external(
            list.cast(),
            Box::new(move |host| {
                vulkan_bridge::record_rt_batch(host.vk_id(), batch);
                false
            }),
        )
    };

    if !recorded {
        requeue_seals(kept_seals);
        let rv = rt.records_verdicts.lock().unwrap_or_else(|e| e.into_inner());
        for cell_idx in cards {
            rv.mark_unread(cell_idx, UNREAD_UNRECORDED);
        }
        drop(rv);
        let mut statics = Vec::new();
        for (dest, build) in noted {
            drop_at(rt, dest);
            mirror().map.refused(dest, Refused::NoRoom);
            statics.extend(build);
        }
        tally.unrecorded(bottom_count);
        wait_statics(&mut tally, statics);
    }
    tally.add();
    topped.add(recorded);
    if slots.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut m = mirror();
    for (slot, whole, card) in slots {
        if recorded {
            m.slots.recorded(slot, frame, whole, card);
        } else {
            m.slots.unrecorded(slot);
        }
    }
    publish(&mut m, frame);
}

// ---------------------------------------------------------------------------
// Public entry points hooked from `crate::rt` under `bypass_d3d12()`
// ---------------------------------------------------------------------------

pub(crate) fn structures_built_hw(
    list: *const c_void,
    builds: Vec<BottomBuild>,
    tops: Vec<TopBuild>,
) {
    if !on() {
        return;
    }
    let Some(rt) = rt_state() else {
        return;
    };
    slots_now(rt);

    // Mark GPU-written destination ranges so `wsync` never clobbers GPU-built AMD BVHs.
    for b in &builds {
        if b.dest != 0 && b.title_len > 0 {
            vulkan_bridge::vk_mark_gpu_written(b.dest, b.title_len);
        }
    }
    for t in &tops {
        if t.dest != 0 && t.title_len > 0 {
            vulkan_bridge::vk_mark_gpu_written(t.dest, t.title_len);
        }
    }

    let mut tally = Tally::default();
    let mut bottom_jobs = Vec::with_capacity(builds.len());
    let mut noted = Vec::with_capacity(builds.len());
    {
        let mut m = mirror();
        for build in &builds {
            m.retry.forget_overlapping(build.dest, build.title_len);
        }
        for top in &tops {
            m.retry.forget_overlapping(top.dest, top.title_len.max(1));
        }
    }

    let waits_ok = !matches!(
        rt.mode,
        crate::rt::Mode::On | crate::rt::Mode::Native | crate::rt::Mode::NativeCard
    );
    let owned = |b: BottomBuild| {
        (waits_ok && b.flags & PERFORM_UPDATE == 0)
            .then_some(b)
            .and_then(|b| {
                b.geometries.ok().map(|geometries| StaticBuild {
                    dest: b.dest,
                    title_len: b.title_len,
                    flags: b.flags,
                    geometries,
                })
            })
    };

    let mut later = Vec::new();
    for build in builds {
        let want = Want {
            dest: build.dest,
            source: build.source,
            title_len: build.title_len,
            flags: build.flags,
            geometries: build.geometries.as_deref().map_err(|why| *why),
            static_: false,
            retried: false,
        };
        let made = bottom_job(rt, &want);
        if missing_trace::on() {
            let kind = if build.flags & PERFORM_UPDATE != 0 {
                Kind::Update
            } else {
                Kind::Build
            };
            let source = if build.source != build.dest {
                build.source
            } else {
                0
            };
            missing_trace::note(
                kind,
                missing_trace::ours_detail(made.as_ref().err().copied()),
                build.dest,
                build.title_len,
                source,
                0,
            );
        }
        match made {
            Ok((job, over)) => {
                tally.made(over, false);
                bottom_jobs.push(job);
                noted.push((build.dest, owned(build)));
            }
            Err(why) => {
                tally.refused(why);
                if why == Refused::NoRoom {
                    let waits = owned(build);
                    MIRRORED
                        .built_waited
                        .fetch_add(u64::from(waits.is_some()), Relaxed);
                    later.extend(waits);
                }
            }
        }
    }

    retries(rt, &mut tally, &mut bottom_jobs, &mut noted);

    let mut topped = TopTally::default();
    let mut top_jobs = Vec::with_capacity(tops.len());
    let mut slots = Vec::with_capacity(tops.len());
    let frame = crate::frame::current();
    for top in &tops {
        let made = top_job(rt, top, frame);
        if missing_trace::on() {
            let (at, count) = top.instances.unwrap_or((0, 0));
            let as_ = made.as_ref().ok().map(|&(_, _, as_)| as_);
            missing_trace::note(
                Kind::Top,
                missing_trace::top_detail(as_),
                top.dest,
                top.title_len,
                at,
                u64::from(count) * INSTANCE_BYTES as u64,
            );
        }
        match made {
            Ok((slot, job, as_)) => {
                topped.made(as_);
                top_jobs.push(job);
                slots.push((slot, matches!(as_, TopAs::Whole(_)), matches!(as_, TopAs::Card(_))));
            }
            Err(None) => topped.unslotted += 1,
            Err(Some(slot)) => {
                {
                    let mut m = mirror();
                    m.slots.unrecorded(slot);
                    publish(&mut m, frame);
                }
                if native(rt.mode) {
                    enqueue_seal(
                        rt,
                        list,
                        vec![seal::Item::Row {
                            slot: slot as u32,
                            whole: false,
                            start: top.dest,
                            frame: frame as u32,
                        }],
                    );
                }
            }
        }
    }

    wait_statics(&mut tally, later);
    record_batch(rt, list, bottom_jobs, top_jobs, noted, tally, slots, topped);
}

pub(crate) fn structures_static_hw(list: *const c_void, builds: Vec<BottomBuild>) {
    if !on() {
        return;
    }
    let Some(rt) = rt_state() else {
        return;
    };
    slots_now(rt);

    for b in &builds {
        if b.dest != 0 && b.title_len > 0 {
            vulkan_bridge::vk_mark_gpu_written(b.dest, b.title_len);
        }
    }

    let mut tally = Tally::default();
    let mut bottom_jobs = Vec::with_capacity(builds.len());
    let mut noted = Vec::with_capacity(builds.len());
    let mut later = Vec::new();
    let owned = |b: BottomBuild| {
        b.geometries.ok().map(|geometries| StaticBuild {
            dest: b.dest,
            title_len: b.title_len,
            flags: b.flags & !PERFORM_UPDATE,
            geometries,
        })
    };

    for build in builds {
        let want = Want {
            dest: build.dest,
            source: 0,
            title_len: build.title_len,
            flags: build.flags & !PERFORM_UPDATE,
            geometries: build.geometries.as_deref().map_err(|why| *why),
            static_: true,
            retried: false,
        };
        let made = bottom_job(rt, &want);
        missing_trace::note(
            Kind::Unpack,
            missing_trace::ours_detail(made.as_ref().err().copied()),
            build.dest,
            build.title_len,
            0,
            0,
        );
        match made {
            Ok((job, over)) => {
                tally.made(over, true);
                bottom_jobs.push(job);
                noted.push((build.dest, owned(build)));
            }
            Err(Refused::NoRoom) => {
                tally.refused(Refused::NoRoom);
                later.extend(owned(build));
            }
            Err(why) => tally.refused(why),
        }
    }
    wait_statics(&mut tally, later);
    record_batch(
        rt,
        list,
        bottom_jobs,
        Vec::new(),
        noted,
        tally,
        Vec::new(),
        TopTally::default(),
    );
}

pub(crate) fn structure_copied_hw(
    list: *const c_void,
    dest: u64,
    dest_len: Option<u64>,
    source: u64,
    copy_mode: i32,
) {
    if !on() {
        return;
    }
    let Some(rt) = rt_state() else {
        return;
    };
    let dest_len = dest_len.filter(|&len| len != 0);
    if dest != 0
        && let Some(len) = dest_len
    {
        vulkan_bridge::vk_mark_gpu_written(dest, len);
    }

    let frame = crate::frame::current();
    {
        let mut m = mirror();
        let written = if copy_mode == COPY_COMPACT {
            let keyed = dest_len.or_else(|| {
                m.map
                    .get(source)
                    .map(|e| e.title_len)
                    .filter(|&len| len != 0)
            });
            keyed.map(|len| {
                m.map
                    .compacted_len(dest, len, source)
                    .map_or(len, |(len, _, _)| len)
            })
        } else {
            dest_len
        };
        m.slots.spoil(dest, written.unwrap_or(1));
        m.retry.forget_overlapping(dest, written.unwrap_or(1));
        let mut named_by = m.map.get(dest).map_or(0, |e| e.named_by);
        if copy_mode == COPY_COMPACT {
            named_by |= m.map.get(source).map_or(0, |e| e.named_by);
        }
        m.slots.stale(named_by);
        publish(&mut m, frame);
    }

    let noted = |outcome: u32| {
        missing_trace::note(
            Kind::Copy,
            missing_trace::copy_detail(copy_mode, outcome),
            dest,
            dest_len.unwrap_or(0),
            source,
            0,
        );
    };
    let dropped_any = |starts: &[u64]| {
        let any = starts.iter().fold(false, |any, &s| drop_at(rt, s) | any);
        if any {
            MIRRORED.dropped.fetch_add(1, Relaxed);
        }
    };
    let sealed_moved = |dest: u64| {
        if !native(rt.mode) {
            return;
        }
        let item = mirror().map.get(dest).and_then(moved_item);
        if let Some(item) = item {
            enqueue_seal(rt, list, vec![item]);
        }
    };

    match (copy_mode, dest_len) {
        (COPY_COMPACT, Some(len)) => {
            let moved = mirror().map.alias(dest, len, source);
            match moved {
                Some(dropped) => {
                    noted(missing_trace::COPY_ALIASED);
                    let_go(rt, dropped);
                    MIRRORED.aliased.fetch_add(1, Relaxed);
                    enqueue_refill(rt, list, dest);
                    sealed_moved(dest);
                }
                None => {
                    let (from, outcome) = {
                        let mut m = mirror();
                        if m.retry.moved(source, dest, len) {
                            m.map.refused(dest, Refused::NoRoom);
                            (&MIRRORED.from_waiting, missing_trace::COPY_FROM_WAITING)
                        } else if let Some(why) = m.map.refused_cause(source) {
                            m.map.refused(dest, why);
                            (&MIRRORED.from_refused, missing_trace::COPY_FROM_REFUSED)
                        } else {
                            (&MIRRORED.from_none, missing_trace::COPY_FROM_NONE)
                        }
                    };
                    noted(outcome);
                    from.fetch_add(1, Relaxed);
                    dropped_any(&[dest]);
                }
            }
        }
        (COPY_CLONE, _) => {
            noted(missing_trace::COPY_CLONED);
            let from = mirror()
                .map
                .get(source)
                .filter(|f| frame >= f.named_from)
                .cloned();
            let Some((from, from_as)) = from.and_then(|f| {
                let handle = rt
                    .blas_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_as(f.alloc)?;
                Some((f, handle))
            }) else {
                dropped_any(&[dest]);
                return;
            };
            let (alloc, dst_as) = match alloc_blas_with_soft_eviction(rt, from.alloc.size, frame) {
                Ok(got) => got,
                Err(why) => {
                    make_room(rt, frame, from.alloc.size);
                    MIRRORED.refused[why.index()].fetch_add(1, Relaxed);
                    dropped_any(&[dest]);
                    return;
                }
            };
            let mut entry = Entry::new(
                dest_len.unwrap_or(from.title_len),
                alloc,
                from.signature.clone(),
                from.flags,
                frame,
                from.static_,
            );
            entry.decoded_in = from.decoded_in;
            let clone_job = next_job();
            entry.job = clone_job;
            let (kept, sealed_as) = {
                let mut m = mirror();
                entry.named_by = m.slots.card_mask();
                if native(rt.mode) {
                    (entry.seal, entry.generation) = m.seal_built(None, false, frame);
                }
                let sa = (entry.seal, entry.generation);
                (m.map.insert(dest, entry), sa)
            };
            match kept {
                Ok(gone) => let_go(rt, gone),
                Err(entry) => {
                    let_go(rt, [entry]);
                    MIRRORED.refused[Refused::NoRoom.index()].fetch_add(1, Relaxed);
                    return;
                }
            }
            let cloned = crate::list::external(
                list.cast(),
                Box::new(move |host| {
                    vulkan_bridge::record_rt_copy_as(
                        host.vk_id(),
                        from_as,
                        dst_as,
                        vk::CopyAccelerationStructureModeKHR::CLONE,
                        clone_job,
                    );
                    false
                }),
            );
            if cloned {
                MIRRORED.cloned.fetch_add(1, Relaxed);
                enqueue_refill(rt, list, dest);
                if sealed_as.0 != 0 {
                    enqueue_seal(
                        rt,
                        list,
                        vec![seal::Item::Copy {
                            id: sealed_as.0,
                            generation: sealed_as.1,
                            from: from.seal,
                            from_generation: from.generation,
                        }],
                    );
                }
            } else {
                drop_at(rt, dest);
                MIRRORED.refused[Refused::NoRoom.index()].fetch_add(1, Relaxed);
            }
        }
        (COPY_COMPACT, None) => {
            let moved = {
                let mut m = mirror();
                let len = m.map.get(source).map(|e| e.title_len);
                len.and_then(|len| m.map.alias(dest, len, source))
            };
            match moved {
                Some(dropped) => {
                    noted(missing_trace::COPY_UNSIZED_MOVED);
                    let_go(rt, dropped);
                    MIRRORED.aliased.fetch_add(1, Relaxed);
                    MIRRORED.unsized_moved.fetch_add(1, Relaxed);
                    enqueue_refill(rt, list, dest);
                    sealed_moved(dest);
                }
                None => {
                    noted(missing_trace::COPY_UNSIZED);
                    MIRRORED.unsized_.fetch_add(1, Relaxed);
                    dropped_any(&[dest, source]);
                }
            }
        }
        _ => {
            noted(missing_trace::COPY_OTHER);
            dropped_any(&[dest]);
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-import collection (runs BEFORE `cmd_ring.lock()` in `on_lists_submitted`)
// ---------------------------------------------------------------------------

pub(crate) fn collect_preimport_ranges_batch(batch: &VkRtBatchCmd, out: &mut Vec<(u64, u64, bool)>) {
    for b in &batch.bottoms {
        // `b.dest_addr` and `fill.dest` are GPU-written BVH destinations (`XboxBvhBuilder`),
        // never CPU-written — mark `is_write = true` so `wsync` never watches/CPU-copies them.
        if b.dest_addr != 0 && b.title_len > 0 {
            out.push((b.dest_addr, b.title_len, true));
        }
        for &(at, len) in &b.reads {
            out.push((at, len, false));
        }
        if let Some(fill) = &b.leaves {
            out.push((fill.dest, fill.title_len, true));
        }
    }
    for t in &batch.tops {
        if let VkTopJobKind::Card {
            at,
            count,
            start,
            len,
            ..
        } = &t.kind
        {
            out.push((*at, u64::from(*count) * (INSTANCE_BYTES as u64), false));
            if batch.places_mode && *len > 0 {
                out.push((*start, *len, true));
            }
        }
    }
}

pub(crate) fn collect_preimport_ranges_leaves(cmd: &VkRtLeavesCmd, out: &mut Vec<(u64, u64, bool)>) {
    if crate::pipeline::vk_skip_sw_bvh() {
        return;
    }
    for f in &cmd.fills {
        out.push((f.dest, f.title_len, true));
    }
    for p in &cmd.places {
        out.push((p.dest, p.title_len, true));
    }
}

// ---------------------------------------------------------------------------
// Vulkan Command Recording (runs under `cmd_ring.lock()` in `execute_batch_chunk`)
// ---------------------------------------------------------------------------

fn log_skip_sw_bvh_once() {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        if crate::shader_replace::has_rt_replacements() {
            tracing::info!(
                "[victory-vulkan][rt] VICTORY_VK_SKIP_SW_BVH=1: skipping SW BVH rt_leaves scatter pass; native TraceRayInline replacement shaders active (SLOT_MEM=0)"
            );
        } else {
            tracing::warn!(
                "[victory-vulkan][rt] VICTORY_VK_SKIP_SW_BVH=1: skipping rt_leaves scatter pass (console BLAS memory is not populated by XboxBvhBuilder; pure-RayQuery replacement shaders with SLOT_MEM=0 are required for RT hits)"
            );
        }
    });
}

fn record_leaves_pass(
    rt: &VkRtState,
    exec: &mut ExecRings,
    rec: &mut CommandRecorder<'_>,
    fills: &[&Fill],
    places: &[Places],
    tags: &mut VkRtBatchSubmitTags,
    recorded_gpu_work: &mut bool,
) -> bool {
    if crate::pipeline::vk_skip_sw_bvh() {
        log_skip_sw_bvh_once();
        return false;
    }
    let Some(tables_buf) = rt.leaves_seal_buf.as_ref() else {
        return false;
    };
    if fills.is_empty() && places.is_empty() {
        return false;
    }
    let planned = leaves::planned_with(
        fills,
        places,
        crate::memory::PAGE,
        |at, len| vulkan_bridge::vk_card_pages_readonly(at, len, 4096),
        |c| c.id,
    );
    leaves::count(leaves::UNREAD, planned.unread);
    leaves::count(leaves::PLACES_UNREAD, planned.places_unread);
    if planned.unread != 0 || planned.places_unread != 0 {
        rt.leaves_unread_count
            .fetch_add(planned.unread + planned.places_unread, Relaxed);
    }
    if planned.fills.is_empty() && planned.scatters.is_empty() {
        return false;
    }

    let ExecRings { rings, tmp } = exec;
    let total_words =
        (planned.fills.len() + planned.scatters.len()) * LEAVES_ITEM_WORDS + planned.prefixes.len();
    tmp.job_words.clear();
    tmp.job_words.reserve(total_words);
    for item in &planned.fills {
        tmp.job_words.extend_from_slice(item);
    }
    tmp.job_words.extend_from_slice(&planned.prefixes);
    let scatter_word_off = tmp.job_words.len();
    for (_, _, item) in &planned.scatters {
        tmp.job_words.extend_from_slice(item);
    }
    // SAFETY: slice of `u32` cast to little-endian byte slice.
    let job_bytes = unsafe {
        std::slice::from_raw_parts(
            tmp.job_words.as_ptr().cast::<u8>(),
            tmp.job_words.len() * 4,
        )
    };
    let Some(jobs_bda) = rings.write_host_staging(&rt.dev, job_bytes, 16, false, tags) else {
        return false;
    };

    let mut ran = false;
    if !planned.fills.is_empty() {
        if rt.helpers.cmd_leaves(
            rec,
            &LeavesParams::fill(
                jobs_bda,
                tables_buf.device_address,
                0,
                planned.fills.len() as u32,
            ),
        ) {
            ran = true;
            rt.helper_dispatches.fetch_add(1, Relaxed);
        }
        VulkanRtHelpers::cmd_barrier_compute_to_compute(rec);
    }

    if !planned.scatters.is_empty() {
        let scatter_jobs_bda = jobs_bda + (scatter_word_off * 4) as u64;
        let mut first = 0usize;
        while first < planned.scatters.len() {
            let head_bda = planned.scatters[first].0.base_bda;
            let page_bda = planned.scatters[first].1.base_bda;
            let mut end = first + 1;
            while end < planned.scatters.len()
                && planned.scatters[end].0.base_bda == head_bda
                && planned.scatters[end].1.base_bda == page_bda
            {
                end += 1;
            }
            if rt.helpers.cmd_leaves(
                rec,
                &LeavesParams::scatter(
                    scatter_jobs_bda,
                    tables_buf.device_address,
                    head_bda,
                    page_bda,
                    first as u32,
                    end as u32,
                ),
            ) {
                ran = true;
                rt.helper_dispatches.fetch_add(1, Relaxed);
            }
            first = end;
        }
    }
    if ran {
        leaves::count(leaves::BUILT, fills.len() as u64);
        *recorded_gpu_work = true;
    }
    ran
}

fn record_seal_pass(
    rt: &VkRtState,
    exec: &mut ExecRings,
    rec: &mut CommandRecorder<'_>,
    items: &[seal::Item],
    verdicts_bda: u64,
    tags: &mut VkRtBatchSubmitTags,
    recorded_gpu_work: &mut bool,
) -> bool {
    let Some(tables_buf) = rt.leaves_seal_buf.as_ref() else {
        return false;
    };
    if items.is_empty() || tables_buf.size < LEAF_TABLE_BYTES + SEAL_BYTES {
        return false;
    }
    let seals_bda = tables_buf.device_address + LEAF_TABLE_BYTES;
    let (ordered, ranges) = seal::plan(items);
    if ordered.is_empty() {
        return false;
    }
    let ExecRings { rings, tmp } = exec;
    tmp.job_words.clear();
    tmp.job_words.reserve(ordered.len() * 4);
    for item in &ordered {
        tmp.job_words.extend_from_slice(&item.words());
        match *item {
            seal::Item::Bottom { generation: 0, .. } => seal::count(seal::LET_GO, 1),
            seal::Item::Bottom { .. } | seal::Item::Copy { .. } => seal::count(seal::SEALED, 1),
            seal::Item::Row { whole: true, .. } => seal::count(seal::ROWS_WHOLE, 1),
            seal::Item::Row { whole: false, .. } => seal::count(seal::ROWS_OPEN, 1),
        }
    }
    // SAFETY: `tmp.job_words` is a contiguous `[u32]` slice.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            tmp.job_words.as_ptr().cast::<u8>(),
            tmp.job_words.len() * 4,
        )
    };
    let Some(items_bda) = rings.write_host_staging(&rt.dev, bytes, 16, false, tags) else {
        return false;
    };

    let mut ran = false;
    for (i, range) in ranges.iter().enumerate() {
        let count = (range.end - range.start) as u32;
        if count == 0 {
            continue;
        }
        let params = SealParams {
            seals_bda,
            verdicts_bda,
            items_bda,
            count,
            first: range.start as u32,
        };
        if rt.helpers.cmd_seal(rec, &params) {
            ran = true;
            rt.helper_dispatches.fetch_add(1, Relaxed);
        }
        if i + 1 < ranges.len() {
            VulkanRtHelpers::cmd_barrier_compute_to_compute(rec);
        }
    }
    if ran {
        *recorded_gpu_work = true;
    }
    ran
}

/// Drains up to `COMPACTION_MAX_PER_BATCH` ready BLAS compactions at the start of a batch,
/// records `vkCmdCopyAccelerationStructureKHR(COMPACT)`, emits an AS-to-AS barrier,
/// swaps compacted BLAS BDAs into `StructureMap`, and retires old uncompacted BLASes
/// with strict `(HOLD frames + GPU timeline seq)` safety!
pub(crate) fn execute_pending_compactions(
    rec: &mut CommandRecorder<'_>,
    frame: u64,
    recorded_gpu_work: &mut bool,
) {
    let Some(rt) = rt_state() else {
        return;
    };
    // Those whose source still holds the build the destination was sized for, and the
    // destinations of the rest (a build recorded since is another structure, of another
    // compacted size: copied, it could write past the destination's end).
    // (Each lock by itself: the mirror is never taken under the compaction's.)
    let drained: Vec<(PendingCompact, bool)> = {
        let Ok(mut comp) = rt.compaction.lock() else {
            return;
        };
        if comp.ready_copies.is_empty() {
            HAS_PENDING_COMPACTIONS.store(false, Release);
            return;
        }
        let n = comp.ready_copies.len().min(COMPACTION_MAX_PER_BATCH);
        let drained: Vec<PendingCompact> = comp.ready_copies.drain(..n).collect();
        if comp.ready_copies.is_empty() {
            HAS_PENDING_COMPACTIONS.store(false, Release);
        }
        drained
            .into_iter()
            .map(|c| {
                let holds = comp.holds(&c.src_as, c.serial);
                (c, holds)
            })
            .collect()
    };
    // (And the mirror's entry still that build: one the title has built again in the same
    // memory names a job whose list the card has yet to run.)
    let (batch, built_again): (Vec<PendingCompact>, Vec<PendingCompact>) = {
        let m = mirror();
        let (fresh, stale): (Vec<_>, Vec<_>) = drained.into_iter().partition(|(c, holds)| {
            let entry = m.map.get(c.guest_addr).filter(|e| e.alloc == c.src_alloc);
            if let Some(e) = entry.filter(|e| e.job != c.job) {
                // The case that lost the device: said, as it is rare and tells of itself.
                let n = rt.compaction_rebuilt.fetch_add(1, Relaxed) + 1;
                if n <= 16 || n.is_power_of_two() {
                    tracing::warn!(
                        dest = format_args!("{:#x}", c.guest_addr),
                        at = format_args!("{:#x}", c.src_as.device_address),
                        copied_job = c.job,
                        job_now = e.job,
                        updates_now = e.allows_update,
                        frame,
                        "[victory-vulkan][rt] a compacted copy is not given to a bottom level the title has built again in the same memory since its size was asked ({n} so far)"
                    );
                }
            }
            *holds && entry.is_some_and(|e| e.job == c.job)
        });
        (fresh.into_iter().map(|(c, _)| c).collect(), stale.into_iter().map(|(c, _)| c).collect())
    };
    if !batch.is_empty()
        && let Ok(mut comp) = rt.compaction.lock()
    {
        for c in &batch {
            comp.built_now(&c.dst_as, "compact", frame, 0);
        }
    }
    if !built_again.is_empty() {
        rt.compaction_stale.fetch_add(built_again.len() as u64, Relaxed);
        let mut bp = rt.blas_pool.lock().unwrap_or_else(|e| e.into_inner());
        for c in built_again {
            bp.retire_blas_with_as(c.dst_alloc, c.dst_as, frame);
        }
    }
    if batch.is_empty() {
        return;
    }
    SAID_FRAMES[3].store(frame, Relaxed);
    SAID_FRAMES[4].fetch_add(batch.len() as u64, Relaxed);
    for c in &batch {
        rt.engine.cmd_copy_handle(
            rec,
            c.src_as.handle,
            c.dst_as.handle,
            vk::CopyAccelerationStructureModeKHR::COMPACT,
        );
    }
    VulkanRtEngine::cmd_barrier_build_to_build(rec);
    *recorded_gpu_work = true;

    // Atomically swap BLAS BDAs in `StructureMap` and retire old uncompacted allocations.
    let mut to_retire_old = Vec::new();
    let mut to_retire_unused = Vec::new();
    {
        let mut m = mirror();
        for c in batch {
            // Only while the entry is the very build that was copied. The title may have
            // built the structure again in the same memory since its size was asked (with
            // leave to update it, say): the mirror's entry is then that newer build, still
            // in the same memory, and its job runs after this copy. Given the copy, the
            // entry would name the old build's compacted copy while the new one is built
            // into the memory let go here, and the title's next update would be an update
            // of that copy: of a structure of another shape, built without leave to update.
            // The driver's update follows it blindly and reads outside every buffer (the
            // device lost a few seconds into the world, about one run in thirty).
            if let Some(entry) = m.map.get_mut(c.guest_addr)
                && entry.alloc == c.src_alloc
                && entry.job == c.job
            {
                let saved = c.src_alloc.size.saturating_sub(c.dst_alloc.size);
                entry.alloc = c.dst_alloc;
                rt.compacted_count.fetch_add(1, Relaxed);
                rt.compacted_saved_bytes.fetch_add(saved, Relaxed);
                to_retire_old.push((c.src_alloc, c.src_as));
            } else {
                // Entry was overwritten or dropped while queued: retire unused compacted copy.
                rt.compaction_stale.fetch_add(1, Relaxed);
                to_retire_unused.push((c.dst_alloc, c.dst_as));
            }
        }
    }
    if !to_retire_old.is_empty() || !to_retire_unused.is_empty() {
        let mut bp = rt.blas_pool.lock().unwrap_or_else(|e| e.into_inner());
        for (alloc, as_obj) in to_retire_old.into_iter().chain(to_retire_unused) {
            bp.retire_blas_with_as(alloc, as_obj, frame);
        }
    }
}

#[inline]
fn flush_extra_barriers(
    rec: &mut CommandRecorder<'_>,
    extra_mem_bars: &[vk::MemoryBarrier2<'_>],
    extra_img_bars: &[vk::ImageMemoryBarrier2<'_>],
) {
    if !extra_mem_bars.is_empty() || !extra_img_bars.is_empty() {
        rec.pipeline_barriers(extra_mem_bars, extra_img_bars);
    }
}

#[inline]
fn emit_folded_entry_barrier(
    rec: &mut CommandRecorder<'_>,
    extra_mem_bars: &[vk::MemoryBarrier2<'_>],
    extra_img_bars: &[vk::ImageMemoryBarrier2<'_>],
    entry: vk::MemoryBarrier2<'static>,
) {
    if extra_mem_bars.is_empty() && extra_img_bars.is_empty() {
        rec.pipeline_barriers(std::slice::from_ref(&entry), &[]);
        return;
    }
    if extra_mem_bars.len() < 8 {
        let mut buf: [vk::MemoryBarrier2<'_>; 8] = [vk::MemoryBarrier2::default(); 8];
        let n = extra_mem_bars.len();
        buf[..n].copy_from_slice(extra_mem_bars);
        buf[n] = entry;
        rec.pipeline_barriers(&buf[..=n], extra_img_bars);
    } else {
        let mut combined = Vec::with_capacity(extra_mem_bars.len() + 1);
        combined.extend_from_slice(extra_mem_bars);
        combined.push(entry);
        rec.pipeline_barriers(&combined, extra_img_bars);
    }
}

#[allow(dead_code)]
pub(crate) fn execute_rt_batch(
    rec: &mut CommandRecorder<'_>,
    batch: &mut VkRtBatchCmd,
    frame: u64,
    tags: &mut VkRtBatchSubmitTags,
    recorded_gpu_work: &mut bool,
    // Leaves a breadcrumb at a step of the batch (`VICTORY_VK_BREADCRUMBS=3`), with what
    // the step says of itself (asked only when the breadcrumb is left).
    mark: &mut dyn FnMut(&mut CommandRecorder<'_>, &'static str, &dyn Fn() -> String),
) {
    execute_rt_batch_with_barriers(rec, &[], &[], batch, frame, tags, recorded_gpu_work, mark);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_rt_batch_with_barriers(
    rec: &mut CommandRecorder<'_>,
    extra_mem_bars: &[vk::MemoryBarrier2<'_>],
    extra_img_bars: &[vk::ImageMemoryBarrier2<'_>],
    batch: &mut VkRtBatchCmd,
    frame: u64,
    tags: &mut VkRtBatchSubmitTags,
    recorded_gpu_work: &mut bool,
    // Leaves a breadcrumb at a step of the batch (`VICTORY_VK_BREADCRUMBS=3`), with what
    // the step says of itself (asked only when the breadcrumb is left).
    mark: &mut dyn FnMut(&mut CommandRecorder<'_>, &'static str, &dyn Fn() -> String),
) {
    let Some(rt) = rt_state() else {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    };
    let Ok(mut exec) = rt.exec.lock() else {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    };
    let verdicts_bda = rt
        .decode_verdicts
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .bda();

    // WAR + WAW + RAW entry barrier: ensure prior ray-query/shader reads & writes,
    // prior AS builds/copies, and prior transfers complete before this batch accesses
    // TLAS slots, BLAS storage, `leaves_seal_buf`, or resets device-local scratch/decode rings.
    let mut entry_src_stage = vk::PipelineStageFlags2::COMPUTE_SHADER
        | vk::PipelineStageFlags2::VERTEX_SHADER
        | vk::PipelineStageFlags2::FRAGMENT_SHADER
        | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR
        | vk::PipelineStageFlags2::TRANSFER;
    if rec.device().caps.has_mesh_shader {
        entry_src_stage |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
    }
    let entry_barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(entry_src_stage)
        .src_access_mask(
            vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                | vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR
                | vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
        .dst_access_mask(
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                | vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE,
        );
    emit_folded_entry_barrier(rec, extra_mem_bars, extra_img_bars, entry_barrier);
    // Entry barrier guarantees all prior GPU AS builds and decode reads have completed,
    // so this batch gets the full 32 MiB device-local scratch + 8 MiB device-local decode
    // rings (host-visible `job_staging` and `upload_inst` stay double-buffered until `flip()`).
    exec.rings.reset_scratch();
    exec.rings.reset_decode();

    // -----------------------------------------------------------------------
    // 1. Bottom-level builds in sub-waves that fit 8 MiB decode + 32 MiB scratch
    // -----------------------------------------------------------------------
    let mut ran_decode = false;
    let mut blas_needs_as_barrier = false;
    if !batch.bottoms.is_empty() {
        let ExecRings { rings, tmp } = &mut *exec;
        let mut idx = 0usize;
        while idx < batch.bottoms.len() {
            // Collect a sub-wave whose total decode output fits remaining decode ring space
            // and whose total scratch fits remaining scratch ring space (resetting with barrier if needed).
            let mut wave_end = idx;
            let mut wave_decode_bytes = 0u64;
            let mut wave_scratch_bytes = 0u64;
            let mut need_decode_reset = false;
            let mut need_scratch_reset = false;

            while wave_end < batch.bottoms.len() {
                let b = &batch.bottoms[wave_end];
                let d_need: u64 = b
                    .decode_parts
                    .iter()
                    .map(|p| p.part.out_bytes().next_multiple_of(DECODE_ALIGN))
                    .sum();
                let s_need = b
                    .scratch_size
                    .max(rings.scratch_align)
                    .next_multiple_of(rings.scratch_align);

                // (From the cursor as the next part will be placed: aligned. Counted from the
                // cursor itself, a wave could be let in that ended up to 12 bytes past the
                // ring, and its last part was built from no decoded data at all.)
                let avail_d = DECODE_HALF_BYTES
                    .saturating_sub(rings.decode_cursor.next_multiple_of(DECODE_ALIGN));
                let avail_s = SCRATCH_HALF_BYTES
                    .saturating_sub(rings.scratch_cursor.next_multiple_of(rings.scratch_align));

                if wave_end == idx {
                    if d_need > avail_d {
                        need_decode_reset = true;
                    }
                    if s_need > avail_s {
                        need_scratch_reset = true;
                    }
                    wave_decode_bytes = d_need;
                    wave_scratch_bytes = s_need;
                    wave_end += 1;
                } else {
                    let cap_d = if need_decode_reset { DECODE_HALF_BYTES } else { avail_d };
                    let cap_s = if need_scratch_reset { SCRATCH_HALF_BYTES } else { avail_s };
                    if wave_decode_bytes + d_need > cap_d || wave_scratch_bytes + s_need > cap_s {
                        break;
                    }
                    wave_decode_bytes += d_need;
                    wave_scratch_bytes += s_need;
                    wave_end += 1;
                }
            }

            if need_decode_reset {
                // Previous AS builds finished reading decode ring before decode overwrites it.
                rec.memory_barrier(
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                    vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                        | vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                );
                rings.reset_decode();
                mark(rec, "rt: decode ring from its start", &String::new);
            }
            if need_scratch_reset {
                VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
                rings.reset_scratch();
                mark(rec, "rt: scratch from its start", &String::new);
            }

            // Patch decoded geometry BDAs in place & collect decode items for this sub-wave.
            tmp.decode_items.clear();
            tmp.touched_decode_slots.clear();
            tmp.undecoded.clear();
            {
                let wave_mut = &mut batch.bottoms[idx..wave_end];
                tmp.undecoded.reserve(wave_mut.len());
                for b in wave_mut.iter_mut() {
                    let mut short = false;
                    if !b.decode_parts.is_empty() {
                        let cell_idx = b.decode_cell.unwrap_or(0);
                        let slot_idx = (cell_idx as usize) / DECODE_CELLS_PER_SLOT;
                        if !tmp.touched_decode_slots.contains(&slot_idx) {
                            tmp.touched_decode_slots.push(slot_idx);
                        }
                        for dp in &b.decode_parts {
                            let out_bytes = dp.part.out_bytes();
                            if let Some((out_bda, dst_off)) = rings.alloc_decode(out_bytes) {
                                if dp.is_positions {
                                    b.geoms[dp.geom_index].vertex_bda = out_bda;
                                } else {
                                    b.geoms[dp.geom_index].index_bda = out_bda;
                                }
                                for item in dp.part.items(dp.src_off, dst_off, cell_idx) {
                                    tmp.decode_items.push((dp.copy_id, dp.title_bda, item));
                                }
                            } else {
                                // (The geometry still holds the placeholder address the sizes
                                // were asked with: a build would read from it.)
                                short = true;
                            }
                        }
                    }
                    tmp.undecoded.push(short);
                }
            }
            for &s in &tmp.touched_decode_slots {
                if !tags.decode_slots.contains(&s) {
                    tags.decode_slots.push(s);
                }
            }

            // Dispatch `rt_decode` for this sub-wave.
            if !tmp.decode_items.is_empty() {
                tmp.decode_items.sort_unstable_by_key(|(copy_id, _, _)| *copy_id);
                tmp.raw_words.clear();
                tmp.raw_words
                    .reserve(tmp.decode_items.len() * DECODE_ITEM_WORDS);
                tmp.runs.clear();
                for (n, &(copy_id, title_bda, item)) in tmp.decode_items.iter().enumerate() {
                    tmp.raw_words.extend_from_slice(&item);
                    match tmp.runs.last_mut() {
                        Some(r) if r.0 == title_bda && copy_id == tmp.decode_items[n - 1].0 => {
                            r.2 = (n + 1) as u32;
                        }
                        _ => tmp.runs.push((title_bda, n as u32, (n + 1) as u32)),
                    }
                }
                let raw_bytes = unsafe {
                    std::slice::from_raw_parts(
                        tmp.raw_words.as_ptr().cast::<u8>(),
                        tmp.raw_words.len() * 4,
                    )
                };
                if let Some(jobs_bda) =
                    rings.write_host_staging(&rt.dev, raw_bytes, 16, false, tags)
                {
                    let decoded_bda = rings.decode_base_bda();
                    mark(rec, "rt: decode", &String::new);
                    let mut wave_ran_decode = false;
                    for &(title_bda, first, end) in &tmp.runs {
                        if rt.helpers.cmd_decode(
                            rec,
                            &DecodeParams {
                                jobs_bda,
                                decoded_bda,
                                title_bda,
                                verdicts_bda,
                                first,
                                end,
                            },
                        ) {
                            wave_ran_decode = true;
                            ran_decode = true;
                            rt.helper_dispatches.fetch_add(1, Relaxed);
                            *recorded_gpu_work = true;
                        }
                    }
                    if wave_ran_decode {
                        VulkanRtHelpers::cmd_barrier_compute_to_as_build(rec);
                    }
                }
            }

            // Build all BLASes in this sub-wave, batching independent triangle BLAS builds
            // into single `vkCmdBuildAccelerationStructuresKHR` calls (`cmd_build_blas_batch`)
            // and holding `rt.compaction` once for the entire wave instead of 2x per BLAS.
            let wave = &batch.bottoms[idx..wave_end];
            tmp.compact_queries.clear();
            // The structures this sub-batch has written so far, by card address. The builds of
            // a batch have no barrier between them and the card may run them side by side: a
            // second build or update of a structure the batch already wrote (or an update that
            // reads one) flushes the batch first and waits behind an AS_BUILD -> AS_BUILD barrier.
            tmp.written.clear();
            tmp.pending_batch.clear();
            let flush_blas_batch = |rec: &mut CommandRecorder<'_>,
                                    wave: &[VkBottomJob],
                                    pending: &mut Vec<PendingBlas>,
                                    flat_geoms: &mut Vec<BlasGeometryInput>,
                                    spans: &mut Vec<(usize, usize)>| {
                if pending.is_empty() {
                    return;
                }
                if pending.len() == 1 {
                    let p = &pending[0];
                    rt.engine.cmd_build_blas_triangles_handle(
                        rec,
                        p.dst,
                        p.src,
                        wave[p.wave_idx].geoms.as_slice(),
                        p.scratch_bda,
                        p.flags,
                    );
                } else {
                    flat_geoms.clear();
                    spans.clear();
                    for p in pending.iter() {
                        let s = flat_geoms.len();
                        flat_geoms.extend(
                            wave[p.wave_idx]
                                .geoms
                                .iter()
                                .copied()
                                .map(BlasGeometryInput::Triangles),
                        );
                        spans.push((s, flat_geoms.len()));
                    }
                    if pending.len() <= 64 {
                        let mut stack_items = [BlasBatchItem {
                            geometries: &[],
                            flags: vk::BuildAccelerationStructureFlagsKHR::empty(),
                            dst: vk::AccelerationStructureKHR::null(),
                            src: None,
                            scratch_bda: 0,
                        }; 64];
                        for (dst_item, (p, &(s, e))) in stack_items
                            .iter_mut()
                            .zip(pending.iter().zip(spans.iter()))
                        {
                            *dst_item = BlasBatchItem {
                                geometries: &flat_geoms[s..e],
                                flags: p.flags,
                                dst: p.dst,
                                src: p.src,
                                scratch_bda: p.scratch_bda,
                            };
                        }
                        rt.engine
                            .cmd_build_blas_batch(rec, &stack_items[..pending.len()]);
                    } else {
                        let items: Vec<BlasBatchItem<'_>> = pending
                            .iter()
                            .zip(spans.iter())
                            .map(|(p, &(s, e))| BlasBatchItem {
                                geometries: &flat_geoms[s..e],
                                flags: p.flags,
                                dst: p.dst,
                                src: p.src,
                                scratch_bda: p.scratch_bda,
                            })
                            .collect();
                        rt.engine.cmd_build_blas_batch(rec, &items);
                    }
                }
                pending.clear();
            };

            let mut comp_guard = rt.compaction.lock().ok();
            let mut wave_builds = 0u64;
            let mut wave_updates = 0u64;
            for (wave_idx, b) in wave.iter().enumerate() {
                if tmp.undecoded[wave_idx] {
                    continue;
                }
                // An update only of the very result the mirror chose to update, as the replay
                // has built it there: else a build.
                let source = b.src_update_as.as_ref().map(|src| {
                    comp_guard.as_ref().map_or(Some(true), |comp| comp.built_as(src, b.expects))
                });
                let (src_update_as, scratch_size) = match source {
                    None | Some(Some(true)) => (b.src_update_as.as_ref(), b.scratch_size),
                    Some(found) => {
                        let (count, why) = match found {
                            None => (0, "that the replay has not built there (or that was written over since)"),
                            Some(_) => (1, "whose last build the card has not run: another job's result lies there"),
                        };
                        let n = rt.replay_update_built[count].fetch_add(1, Relaxed) + 1;
                        if n <= 16 || n.is_power_of_two() {
                            let around = comp_guard
                                .as_ref()
                                .map_or(String::new(), |comp| comp.said_around(&b.dst_as));
                            tracing::warn!(
                                dest = format_args!("{:#x}", b.dest_addr),
                                at = format_args!("{:#x}", b.dst_as.device_address),
                                job = b.job,
                                expects = ?b.expects,
                                frame,
                                "[victory-vulkan][rt] an update of a bottom level {why}: built instead ({n} so far); {around}"
                            );
                        }
                        (None, b.build_scratch_size.max(b.scratch_size))
                    }
                };
                let touched = [Some(b.dst_as.device_address), src_update_as.map(|a| a.device_address)];
                if touched.iter().flatten().any(|at| tmp.written.contains(at)) {
                    flush_blas_batch(
                        rec,
                        wave,
                        &mut tmp.pending_batch,
                        &mut tmp.batch_geoms,
                        &mut tmp.spans,
                    );
                    VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
                    tmp.written.clear();
                }
                tmp.written.push(b.dst_as.device_address);
                let scratch_bda = match rings.alloc_scratch(scratch_size) {
                    Some(bda) => bda,
                    None => {
                        flush_blas_batch(
                            rec,
                            wave,
                            &mut tmp.pending_batch,
                            &mut tmp.batch_geoms,
                            &mut tmp.spans,
                        );
                        VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
                        rings.reset_scratch();
                        tmp.written.clear();
                        tmp.written.push(b.dst_as.device_address);
                        match rings.alloc_scratch(scratch_size) {
                            Some(bda) => bda,
                            None => continue,
                        }
                    }
                };
                mark(rec, "rt: bottom build", &|| {
                    let around = comp_guard
                        .as_ref()
                        .map_or(String::new(), |comp| comp.said_around(&b.dst_as));
                    let first = b.geoms.first();
                    format!(
                        "{} job={} expects={:?} dest={:#x} as={:#x}+{:#x} geoms={} prims={} v0={:#x} i0={:#x} scratch={scratch_bda:#x}+{scratch_size:#x} decoded_parts={} flags={:?} | {around}",
                        if src_update_as.is_some() { "update" } else { "build" },
                        b.job,
                        b.expects,
                        b.dest_addr,
                        b.dst_as.device_address,
                        b.dst_as.size,
                        b.geoms.len(),
                        b.geoms.iter().map(|g| u64::from(g.primitive_count)).sum::<u64>(),
                        first.map_or(0, |g| g.vertex_bda),
                        first.map_or(0, |g| g.index_bda),
                        b.decode_parts.len(),
                        b.vk_flags,
                    )
                });
                tmp.pending_batch.push(PendingBlas {
                    wave_idx,
                    dst: b.dst_as.handle,
                    src: src_update_as.map(|a| a.handle),
                    scratch_bda,
                    flags: b.vk_flags,
                });
                if src_update_as.is_some() {
                    wave_updates += 1;
                } else {
                    wave_builds += 1;
                }
                *recorded_gpu_work = true;

                if let Some(comp) = comp_guard.as_deref_mut() {
                    let last = comp.built_now(&b.dst_as, if src_update_as.is_some() { "update" } else { "build" }, frame, b.job);
                    if b.allow_compaction && last.builds > 1 {
                        rt.compaction_not_asked.fetch_add(1, Relaxed);
                    }
                    // (One the title has built again in place is built again before a
                    // size comes back: no size is asked of it.)
                    if b.allow_compaction
                        && last.builds == 1
                        && let Some(q_idx) =
                            comp.alloc_slot(b.dest_addr, b.alloc, Arc::clone(&b.dst_as), last.serial, b.job)
                    {
                        tmp.compact_queries.push((b.dst_as.handle, q_idx));
                        tags.compaction_slots.push(q_idx);
                    }
                }
            }
            flush_blas_batch(
                rec,
                wave,
                &mut tmp.pending_batch,
                &mut tmp.batch_geoms,
                &mut tmp.spans,
            );
            if wave_builds > 0 {
                rt.blas_builds.fetch_add(wave_builds, Relaxed);
            }
            if wave_updates > 0 {
                rt.blas_updates.fetch_add(wave_updates, Relaxed);
            }

            let wave_ran_blas = wave_builds > 0 || wave_updates > 0;
            let is_last_wave = wave_end == batch.bottoms.len();
            if wave_ran_blas {
                if !tmp.compact_queries.is_empty() || !is_last_wave {
                    // Barrier after BLAS builds before compaction queries or next wave.
                    VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
                    rings.reset_scratch();
                    blas_needs_as_barrier = false;
                } else {
                    // Last wave without compaction queries: omit standalone barrier so BLAS
                    // builds overlap with `rt_leaves`/`rt_seal`/`rt_records` and either merge
                    // into the pre-TLAS barrier or (for BLAS-only batches) rely on Step 6.
                    blas_needs_as_barrier = true;
                }
            }
            mark(rec, "rt: wave done", &String::new);

            if !tmp.compact_queries.is_empty()
                && let Some(comp) = comp_guard.as_deref()
            {
                let queries = &tmp.compact_queries;
                let mut run_start = 0usize;
                while run_start < queries.len() {
                    let first_q = queries[run_start].1;
                    let mut run_end = run_start + 1;
                    while run_end < queries.len()
                        && first_q.checked_add((run_end - run_start) as u32)
                            == Some(queries[run_end].1)
                    {
                        run_end += 1;
                    }
                    let run_len = (run_end - run_start) as u32;
                    comp.pool.cmd_reset_range(rec, first_q, run_len);
                    tmp.compact_handles.clear();
                    tmp.compact_handles
                        .extend(queries[run_start..run_end].iter().map(|&(h, _)| h));
                    comp.pool
                        .cmd_write_compacted_sizes(rec, &tmp.compact_handles, first_q);
                    run_start = run_end;
                }
            }
            drop(comp_guard);

            idx = wave_end;
        }
    }

    // -----------------------------------------------------------------------
    // 2. Leaves + Places Pass
    // -----------------------------------------------------------------------
    if crate::pipeline::vk_skip_sw_bvh() {
        log_skip_sw_bvh_once();
    } else {
        mark(rec, "rt: leaves", &String::new);
        let fills: Vec<&Fill> = batch
            .bottoms
            .iter()
            .filter_map(|b| b.leaves.as_ref())
            .collect();
        let places: Vec<Places> = if batch.places_mode {
            batch
                .tops
                .iter()
                .filter_map(|t| match &t.kind {
                    VkTopJobKind::Card {
                        slot, start, len, ..
                    } => Some(Places {
                        slot: *slot,
                        dest: *start,
                        title_len: *len,
                    }),
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        if !fills.is_empty() || !places.is_empty() {
            record_leaves_pass(rt, &mut exec, rec, &fills, &places, tags, recorded_gpu_work);
        }
    }

    // -----------------------------------------------------------------------
    // 3. Resolve card runs AND finalize card instance / lookup-table staging
    //    BEFORE `record_seal_pass` so `vetoed[n]` is 100% final when sealing!
    // -----------------------------------------------------------------------
    struct PreparedCardTop {
        runs: Vec<records::Run<VkCopyRef>>,
        dst_inst_bda: u64,
        lookup_bda: u64,
        rows: u32,
        refused: u32,
    }
    let mut card_prep: Vec<Option<PreparedCardTop>> = Vec::with_capacity(batch.tops.len());
    let mut allocated_card_inst = false;
    let mut any_card_top_needs_records = false;
    {
        let ExecRings { rings, tmp } = &mut *exec;
        tmp.vetoed.clear();
        tmp.vetoed.resize(batch.tops.len(), false);
        for (n, top) in batch.tops.iter().enumerate() {
            let VkTopJobKind::Card {
                at,
                count,
                table,
                table_frame,
                table_gen,
                verdict_cell,
                slot,
                ..
            } = &top.kind
            else {
                if matches!(top.kind, VkTopJobKind::VetoClone) {
                    rt.records_veto_count.fetch_add(1, Relaxed);
                }
                card_prep.push(None);
                continue;
            };
            let pages = vulkan_bridge::vk_card_pages_readonly(
                *at,
                u64::from(*count) * (INSTANCE_BYTES as u64),
                RECORD_PAGES_MOST,
            );
            let Some(runs) = records::runs(*at, *count, crate::memory::PAGE, pages, |c| c.id)
                .filter(|r| !r.is_empty() && (!batch.native_mode || *slot < seal::SLOTS))
            else {
                rt.records_verdicts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .mark_unread(*verdict_cell, UNREAD_NO_COPY);
                rt.leaves_unread_count.fetch_add(1, Relaxed);
                rt.records_veto_count.fetch_add(1, Relaxed);
                tmp.vetoed[n] = true;
                card_prep.push(None);
                continue;
            };
            let inst_bytes = u64::from(*count) * (INSTANCE_BYTES as u64);
            let Some(dst_inst_bda) = rings.alloc_card_inst(inst_bytes) else {
                rt.records_verdicts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .mark_unread(*verdict_cell, UNREAD_NO_COPY);
                rt.records_veto_count.fetch_add(1, Relaxed);
                tmp.vetoed[n] = true;
                card_prep.push(None);
                continue;
            };
            allocated_card_inst = true;
            // Upload or reuse cached `LookupTable` in host-visible staging ring.
            let (lookup_bda, rows, refused) = match rings.cached_table {
                Some((h, f, g, bda, r, rf))
                    if h == rings.half && f == *table_frame && g == *table_gen =>
                {
                    (bda, r, rf)
                }
                _ => {
                    let bytes_len = table.bytes().max(INSTANCE_BYTES as u64) as usize;
                    let word_len = bytes_len.div_ceil(4);
                    tmp.table_words.clear();
                    tmp.table_words.resize(word_len, 0);
                    // SAFETY: `tmp.table_words` has at least `table.bytes()` bytes.
                    unsafe { table.written(tmp.table_words.as_mut_ptr()) };
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            tmp.table_words.as_ptr().cast::<u8>(),
                            tmp.table_words.len() * 4,
                        )
                    };
                    let Some(bda) = rings.write_host_staging(&rt.dev, raw, 16, false, tags) else {
                        rt.records_verdicts
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .mark_unread(*verdict_cell, UNREAD_NO_COPY);
                        rt.records_veto_count.fetch_add(1, Relaxed);
                        tmp.vetoed[n] = true;
                        card_prep.push(None);
                        continue;
                    };
                    let rows = table.rows.len() as u32;
                    let refused = table.refused.len() as u32;
                    rings.cached_table =
                        Some((rings.half, *table_frame, *table_gen, bda, rows, refused));
                    (bda, rows, refused)
                }
            };
            any_card_top_needs_records = true;
            card_prep.push(Some(PreparedCardTop {
                runs,
                dst_inst_bda,
                lookup_bda,
                rows,
                refused,
            }));
        }
    }

    // -----------------------------------------------------------------------
    // 4. Seal Pass (native modes only — runs with final `vetoed[n]` BEFORE
    //    `rt_records`, because `rt_records(NATIVE=1)` reads bottom seals and
    //    clears `seals[slot]` on missing active instances!)
    // -----------------------------------------------------------------------
    let mut ran_seal = false;
    if batch.native_mode {
        let mut seal_items: Vec<seal::Item> = std::mem::take(&mut batch.queued_seals);
        seal_items.extend(batch.bottoms.iter().filter_map(|b| b.seal));
        for (n, top) in batch.tops.iter().enumerate() {
            match (&top.kind, top.seal) {
                (
                    VkTopJobKind::Card {
                        slot, start, frame, ..
                    },
                    _,
                ) => {
                    seal_items.push(seal::Item::Row {
                        slot: *slot,
                        whole: !exec.tmp.vetoed[n],
                        start: *start,
                        frame: *frame,
                    });
                }
                (_, Some(item)) => seal_items.push(item),
                (_, None) => {}
            }
        }
        if !seal_items.is_empty() {
            mark(rec, "rt: seal", &String::new);
            if ran_decode {
                // Ensure `rt_decode` verdict writes are visible before `rt_seal` checks decode cells.
                VulkanRtHelpers::cmd_barrier_compute_to_compute(rec);
            }
            ran_seal = record_seal_pass(
                rt,
                &mut exec,
                rec,
                &seal_items,
                verdicts_bda,
                tags,
                recorded_gpu_work,
            );
        }
    }

    // -----------------------------------------------------------------------
    // 5. Records Pass (for non-vetoed `Card` top levels) + Batched Top-level builds
    // -----------------------------------------------------------------------
    let mut ran_records = false;
    if !batch.tops.is_empty() {
        mark(rec, "rt: records", &String::new);
        if ran_seal && any_card_top_needs_records {
            // Ensure `rt_seal` updates to `seals_bda` are visible before `rt_records(NATIVE=1)` reads them.
            VulkanRtHelpers::cmd_barrier_compute_to_compute(rec);
        }
        let seals_bda = rt
            .leaves_seal_buf
            .as_ref()
            .map_or(0, |b| b.device_address + LEAF_TABLE_BYTES);
        let veto_bottom_bda = rt.veto_blas.device_address;

        for (n, top) in batch.tops.iter().enumerate() {
            let (
                VkTopJobKind::Card {
                    verdict_cell,
                    slot,
                    ..
                },
                Some(prep),
            ) = (&top.kind, &card_prep[n])
            else {
                continue;
            };

            let verdict_bda = rt
                .records_verdicts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cell_bda(*verdict_cell);
            tags.records_cells.push(*verdict_cell);

            for (ri, run) in prep.runs.iter().enumerate() {
                let run_a_bda = run.copy.base_bda + run.at;
                let run_b_bda = prep
                    .runs
                    .get(ri + 1)
                    .map_or(run_a_bda, |next| next.copy.base_bda + next.at);
                let params = if batch.native_mode {
                    RecordsParams::native(
                        prep.lookup_bda,
                        prep.dst_inst_bda,
                        run_a_bda,
                        run_b_bda,
                        verdict_bda,
                        seals_bda,
                        run.first,
                        run.end,
                        run.from as u32,
                        run.to as u32,
                        prep.rows,
                        prep.refused,
                        *slot,
                    )
                } else {
                    RecordsParams::veto(
                        prep.lookup_bda,
                        prep.dst_inst_bda,
                        run_a_bda,
                        run_b_bda,
                        verdict_bda,
                        veto_bottom_bda,
                        run.first,
                        run.end,
                        run.from as u32,
                        run.to as u32,
                        prep.rows,
                        prep.refused,
                    )
                };
                if rt.helpers.cmd_records(rec, &params) {
                    ran_records = true;
                    rt.helper_dispatches.fetch_add(1, Relaxed);
                    *recorded_gpu_work = true;
                }
            }
        }

        let ExecRings { rings, tmp } = &mut *exec;
        let any_tlas_build = batch.tops.iter().enumerate().any(|(n, top)| {
            !tmp.vetoed[n] && !matches!(top.kind, VkTopJobKind::VetoClone)
        });
        if ran_records && blas_needs_as_barrier {
            // Single merged barrier covering both deferred last-wave BLAS builds and `rt_records`.
            rec.memory_barrier(
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                    | vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR
                    | vk::AccessFlags2::SHADER_READ,
            );
            rings.reset_scratch();
            blas_needs_as_barrier = false;
        } else if ran_records {
            VulkanRtHelpers::cmd_barrier_compute_to_as_build(rec);
        } else if blas_needs_as_barrier && any_tlas_build {
            VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
            rings.reset_scratch();
            blas_needs_as_barrier = false;
        }

        let tlas_flags = vk_build_flags(TOP_FLAGS, false);
        tmp.tlas_batch.clear();
        tmp.tlas_written.clear();
        let mut had_tlas_clone = false;

        let flush_tlas_batch =
            |rec: &mut CommandRecorder<'_>,
             batch_items: &mut Vec<TlasBatchItem>,
             mark: &mut dyn FnMut(&mut CommandRecorder<'_>, &'static str, &dyn Fn() -> String)| {
                if batch_items.is_empty() {
                    return;
                }
                mark(rec, "rt: top build", &String::new);
                rt.engine.cmd_build_tlas_batch(rec, batch_items);
                rt.tlas_builds.fetch_add(batch_items.len() as u64, Relaxed);
                batch_items.clear();
            };

        for (n, top) in batch.tops.iter().enumerate() {
            let dst_addr = top.dst_as.device_address;
            if tmp.vetoed[n] || matches!(top.kind, VkTopJobKind::VetoClone) {
                if tmp.tlas_written.contains(&dst_addr) {
                    flush_tlas_batch(rec, &mut tmp.tlas_batch, mark);
                    VulkanRtEngine::cmd_barrier_build_to_build(rec);
                    tmp.tlas_written.clear();
                }
                rt.engine.cmd_copy_handle(
                    rec,
                    rt.veto_tlas.handle,
                    top.dst_as.handle,
                    vk::CopyAccelerationStructureModeKHR::CLONE,
                );
                tmp.tlas_written.push(dst_addr);
                had_tlas_clone = true;
                rt.tlas_builds.fetch_add(1, Relaxed);
                *recorded_gpu_work = true;
                continue;
            }
            let (instances_bda, count) = match &top.kind {
                VkTopJobKind::Upload { records } => {
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            records.as_ptr().cast::<u8>(),
                            records.len() * INSTANCE_BYTES,
                        )
                    };
                    let Some(bda) =
                        rings.write_host_staging(&rt.dev, raw, INSTANCE_ALIGN, true, tags)
                    else {
                        rt.records_veto_count.fetch_add(1, Relaxed);
                        if tmp.tlas_written.contains(&dst_addr) {
                            flush_tlas_batch(rec, &mut tmp.tlas_batch, mark);
                            VulkanRtEngine::cmd_barrier_build_to_build(rec);
                            tmp.tlas_written.clear();
                        }
                        rt.engine.cmd_copy_handle(
                            rec,
                            rt.veto_tlas.handle,
                            top.dst_as.handle,
                            vk::CopyAccelerationStructureModeKHR::CLONE,
                        );
                        tmp.tlas_written.push(dst_addr);
                        had_tlas_clone = true;
                        *recorded_gpu_work = true;
                        continue;
                    };
                    (bda, records.len() as u32)
                }
                VkTopJobKind::Card { count, .. } => (
                    card_prep[n].as_ref().map_or(0, |p| p.dst_inst_bda),
                    *count,
                ),
                VkTopJobKind::VetoClone => unreachable!(),
            };
            if tmp.tlas_written.contains(&dst_addr) {
                flush_tlas_batch(rec, &mut tmp.tlas_batch, mark);
                if had_tlas_clone {
                    VulkanRtEngine::cmd_barrier_build_to_build(rec);
                    had_tlas_clone = false;
                } else {
                    VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
                }
                tmp.tlas_written.clear();
            }
            let scratch_bda = match rings.alloc_scratch(top.scratch_size) {
                Some(bda) => bda,
                None => {
                    flush_tlas_batch(rec, &mut tmp.tlas_batch, mark);
                    if had_tlas_clone {
                        VulkanRtEngine::cmd_barrier_build_to_build(rec);
                        had_tlas_clone = false;
                    } else {
                        VulkanRtEngine::cmd_barrier_as_build_to_as_build(rec);
                    }
                    rings.reset_scratch();
                    tmp.tlas_written.clear();
                    match rings.alloc_scratch(top.scratch_size) {
                        Some(bda) => bda,
                        None => continue,
                    }
                }
            };
            tmp.tlas_batch.push(TlasBatchItem {
                dst: top.dst_as.handle,
                src: None,
                instances_bda,
                instance_count: count,
                scratch_bda,
                flags: tlas_flags,
            });
            tmp.tlas_written.push(dst_addr);
            *recorded_gpu_work = true;
            let _ = top.slot;
        }
        flush_tlas_batch(rec, &mut tmp.tlas_batch, mark);

        // Reset card instance ring after TLAS builds in this batch consumed it.
        // WAR synchronization (`AS_BUILD -> COMPUTE(SHADER_WRITE)`) is covered by Step 6 below.
        if ran_records || allocated_card_inst {
            rings.reset_card_inst();
        }
    }

    // -----------------------------------------------------------------------
    // 6. Post-RT trace visibility barrier (single merged union of AS + leaves/seal + host verdicts)
    // -----------------------------------------------------------------------
    mark(rec, "rt: end", &String::new);
    if *recorded_gpu_work {
        let mut dst_stage = vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::FRAGMENT_SHADER
            | vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::HOST;
        if rec.device().caps.has_mesh_shader {
            dst_stage |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
        let mut dst_access = vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
            | vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::HOST_READ;
        if ran_records {
            dst_access |= vk::AccessFlags2::SHADER_WRITE;
        }
        rec.memory_barrier(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR
                | vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR | vk::AccessFlags2::SHADER_WRITE,
            dst_stage,
            dst_access,
        );
    }
    let _ = (frame, blas_needs_as_barrier);
}

#[allow(dead_code)]
pub(crate) fn execute_rt_copy_as(
    rec: &mut CommandRecorder<'_>,
    src: &PooledAccelerationStructure,
    dst: &PooledAccelerationStructure,
    mode: vk::CopyAccelerationStructureModeKHR,
    job: u64,
    recorded_gpu_work: &mut bool,
) {
    execute_rt_copy_as_with_barriers(rec, &[], &[], src, dst, mode, job, recorded_gpu_work);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_rt_copy_as_with_barriers(
    rec: &mut CommandRecorder<'_>,
    extra_mem_bars: &[vk::MemoryBarrier2<'_>],
    extra_img_bars: &[vk::ImageMemoryBarrier2<'_>],
    src: &PooledAccelerationStructure,
    dst: &PooledAccelerationStructure,
    mode: vk::CopyAccelerationStructureModeKHR,
    job: u64,
    recorded_gpu_work: &mut bool,
) {
    let Some(rt) = rt_state() else {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    };
    let entry_barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
        )
        .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
        .dst_stage_mask(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR,
        )
        .dst_access_mask(
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
        );
    emit_folded_entry_barrier(rec, extra_mem_bars, extra_img_bars, entry_barrier);
    rt.engine.cmd_copy_handle(rec, src.handle, dst.handle, mode);
    VulkanRtEngine::cmd_barrier_build_to_trace(rec);
    if let Ok(mut comp) = rt.compaction.lock() {
        comp.built_now(dst, "clone", crate::frame::current(), job);
    }
    rt.blas_clones.fetch_add(1, Relaxed);
    *recorded_gpu_work = true;
}

#[allow(dead_code)]
pub(crate) fn execute_rt_leaves(
    rec: &mut CommandRecorder<'_>,
    cmd: &VkRtLeavesCmd,
    tags: &mut VkRtBatchSubmitTags,
    recorded_gpu_work: &mut bool,
) {
    execute_rt_leaves_with_barriers(rec, &[], &[], cmd, tags, recorded_gpu_work);
}

pub(crate) fn execute_rt_leaves_with_barriers(
    rec: &mut CommandRecorder<'_>,
    extra_mem_bars: &[vk::MemoryBarrier2<'_>],
    extra_img_bars: &[vk::ImageMemoryBarrier2<'_>],
    cmd: &VkRtLeavesCmd,
    tags: &mut VkRtBatchSubmitTags,
    recorded_gpu_work: &mut bool,
) {
    let Some(rt) = rt_state() else {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    };
    if cmd.fills.is_empty() && cmd.places.is_empty() {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    }
    let Ok(mut exec) = rt.exec.lock() else {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    };
    // WAR + RAW barrier: wait for any prior ray-query reads of `leaves_seal_buf`
    // and any preceding `XboxBvhBuilder` writes before overwriting leaf entries.
    let entry_barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
    emit_folded_entry_barrier(rec, extra_mem_bars, extra_img_bars, entry_barrier);
    let fills: Vec<&Fill> = cmd.fills.iter().collect();
    if record_leaves_pass(
        rt,
        &mut exec,
        rec,
        &fills,
        &cmd.places,
        tags,
        recorded_gpu_work,
    ) {
        VulkanRtHelpers::cmd_barrier_compute_to_trace(rec);
    }
}

#[allow(dead_code)]
pub(crate) fn execute_rt_seal(
    rec: &mut CommandRecorder<'_>,
    cmd: &VkRtSealCmd,
    tags: &mut VkRtBatchSubmitTags,
    recorded_gpu_work: &mut bool,
) {
    execute_rt_seal_with_barriers(rec, &[], &[], cmd, tags, recorded_gpu_work);
}

pub(crate) fn execute_rt_seal_with_barriers(
    rec: &mut CommandRecorder<'_>,
    extra_mem_bars: &[vk::MemoryBarrier2<'_>],
    extra_img_bars: &[vk::ImageMemoryBarrier2<'_>],
    cmd: &VkRtSealCmd,
    tags: &mut VkRtBatchSubmitTags,
    recorded_gpu_work: &mut bool,
) {
    let Some(rt) = rt_state() else {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    };
    if cmd.items.is_empty() {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    }
    let Ok(mut exec) = rt.exec.lock() else {
        flush_extra_barriers(rec, extra_mem_bars, extra_img_bars);
        return;
    };
    let verdicts_bda = rt
        .decode_verdicts
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .bda();
    // WAR + RAW barrier: wait for any prior ray-query reads of `leaves_seal_buf`
    // and any preceding `rt_decode` writes before overwriting seal entries.
    let entry_barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
    emit_folded_entry_barrier(rec, extra_mem_bars, extra_img_bars, entry_barrier);
    if record_seal_pass(
        rt,
        &mut exec,
        rec,
        &cmd.items,
        verdicts_bda,
        tags,
        recorded_gpu_work,
    ) {
        VulkanRtHelpers::cmd_barrier_compute_to_trace(rec);
    }
}

// ---------------------------------------------------------------------------
// Submission & Frame Advance Lifecycle
// ---------------------------------------------------------------------------

pub(crate) fn on_batch_submitted(tags: VkRtBatchSubmitTags, submit_seq: u64) {
    let Some(rt) = rt_state() else {
        return;
    };
    if !tags.compaction_slots.is_empty()
        && let Ok(mut comp) = rt.compaction.lock()
    {
        for q_idx in tags.compaction_slots {
            comp.note_submitted(q_idx, submit_seq);
        }
    }
    if !tags.decode_slots.is_empty()
        && let Ok(mut dv) = rt.decode_verdicts.lock()
    {
        for slot_idx in tags.decode_slots {
            dv.note_submitted(slot_idx, submit_seq);
        }
    }
    if !tags.records_cells.is_empty()
        && let Ok(mut rv) = rt.records_verdicts.lock()
    {
        for cell_idx in tags.records_cells {
            rv.note_submitted(cell_idx, submit_seq);
        }
    }
    if !tags.overflow_staging.is_empty()
        && let Ok(mut exec) = rt.exec.lock()
    {
        for buf in tags.overflow_staging {
            exec.rings.in_flight_overflow.push((submit_seq, buf));
        }
    }
}

/// Called on frame advance (inside `present_native_frame`) after GPU timeline `done_seq`
/// advances: recycles double-buffered rings when `flip_rings == true`, drains two-stage
/// retired BLAS/leaves slabs, harvests async `RtCompactionQueryPool` results (zero stalls!),
/// and drains completed `rt_records` verdicts.
pub(crate) fn on_frame_advance(frame: u64, done_seq: u64, cur_submit_seq: u64, flip_rings: bool) {
    let Some(rt) = rt_state() else {
        return;
    };
    if let Ok(mut exec) = rt.exec.lock() {
        exec.rings
            .in_flight_overflow
            .retain(|(seq, _)| *seq > done_seq);
        if flip_rings {
            exec.rings.flip();
        }
    }
    if let Ok(mut bp) = rt.blas_pool.lock() {
        bp.drain_retired(frame, done_seq, cur_submit_seq);
    }
    if let Ok(mut lp) = rt.leaves_pool.lock()
        && let Some(pool) = lp.as_mut()
    {
        pool.drain_retired(frame, done_seq, cur_submit_seq);
    }
    // Harvest completed `rt_records` verdicts promptly so `TopSlots` stays up to date.
    let verdicts = rt
        .records_verdicts
        .lock()
        .ok()
        .map(|mut rv| rv.drain_ready(frame, done_seq))
        .unwrap_or_default();
    apply_records_verdicts(verdicts, frame);

    // Harvest completed async `RtCompactionQueryPool` results (non-blocking!).
    let mut ready_candidates: Vec<(u64, Alloc, Arc<PooledAccelerationStructure>, u64, u64, u64)> = Vec::new();
    if let Ok(mut comp) = rt.compaction.lock() {
        let cap = comp.slots.len();
        for q_idx in 0..cap {
            let ready_seq = match &comp.slots[q_idx] {
                CompactionSlot::Pending { submit_seq, .. }
                    if *submit_seq > 0 && *submit_seq <= done_seq =>
                {
                    true
                }
                _ => false,
            };
            if !ready_seq {
                continue;
            }
            match comp.pool.read_compacted_sizes(q_idx as u32, 1) {
                Ok(sizes) => {
                    let prev = std::mem::replace(&mut comp.slots[q_idx], CompactionSlot::Free);
                    if let CompactionSlot::Pending {
                        guest_addr,
                        src_alloc,
                        src_as,
                        serial,
                        job,
                        ..
                    } = prev
                    {
                        let compacted = sizes[0]
                            .max(AS_STORAGE_ALIGN)
                            .next_multiple_of(AS_STORAGE_ALIGN);
                        if !comp.holds(&src_as, serial) {
                            // Built again since: the size is another build's.
                            rt.compaction_stale.fetch_add(1, Relaxed);
                        } else if compacted + COMPACTION_MIN_SAVINGS < src_alloc.size
                            && compacted <= (src_alloc.size * 85) / 100
                        {
                            ready_candidates.push((guest_addr, src_alloc, src_as, compacted, serial, job));
                        }
                    }
                }
                Err(_) => {
                    // Still NOT_READY on driver side — retry next frame without stalling.
                }
            }
        }
    }
    if !ready_candidates.is_empty() {
        // Filter to entries still alive in `StructureMap` before allocating compacted storage.
        let live_candidates: Vec<_> = {
            let m = mirror();
            ready_candidates
                .into_iter()
                .filter(|(addr, src_alloc, _, _, _, job)| {
                    let still = m.map.get(*addr).is_some_and(|e| e.alloc == *src_alloc && e.job == *job);
                    if !still {
                        rt.compaction_stale.fetch_add(1, Relaxed);
                    }
                    still
                })
                .collect()
        };
        let mut prepared = Vec::new();
        if !live_candidates.is_empty()
            && let Ok(mut bp) = rt.blas_pool.lock()
        {
            for (guest_addr, src_alloc, src_as, compacted, serial, job) in live_candidates {
                if let Some((dst_alloc, dst_as)) =
                    bp.alloc_blas_existing_only(&rt.engine, compacted, frame)
                {
                    prepared.push(PendingCompact {
                        guest_addr,
                        src_alloc,
                        src_as,
                        serial,
                        job,
                        dst_alloc,
                        dst_as,
                    });
                }
            }
        }
        if !prepared.is_empty()
            && let Ok(mut comp) = rt.compaction.lock()
        {
            comp.ready_copies.extend(prepared);
            HAS_PENDING_COMPACTIONS.store(true, Release);
        }
    }
}

// ---------------------------------------------------------------------------
// Telemetry
// ---------------------------------------------------------------------------

pub(crate) fn telemetry_snapshot() -> VkRtTelemetry {
    let mode_str = match mode() {
        crate::rt::Mode::Off => "off",
        crate::rt::Mode::On => "on",
        crate::rt::Mode::Check => "check",
        crate::rt::Mode::Bound => "bound",
        crate::rt::Mode::CheckGuided => "check-guided",
        crate::rt::Mode::Native => "native",
        crate::rt::Mode::NativeCard => "native-card",
        crate::rt::Mode::CheckNative => "check-native",
    };
    let Some(rt) = rt_state() else {
        return VkRtTelemetry {
            mode: mode_str,
            active: false,
            ..VkRtTelemetry::default()
        };
    };
    let (blas_live, tlas_tied) = {
        let m = mirror();
        (m.map.len(), m.slots.tied())
    };
    let pool_mb = rt
        .blas_pool
        .try_lock()
        .map_or(0, |bp| bp.made_bytes >> 20);
    let rt_heap_slots = rt
        .heap_tlas_slots
        .try_lock()
        .map_or(0, |m| m.len());
    let rt_positions_copies = rt
        .positions
        .try_lock()
        .map_or(0, |p| p.as_ref().map_or(0, |ps| ps.copies_written));
    VkRtTelemetry {
        mode: mode_str,
        active: true,
        blas_live,
        tlas_tied,
        compacted: rt.compacted_count.load(Relaxed),
        saved_mb: rt.compacted_saved_bytes.load(Relaxed) >> 20,
        pool_mb,
        blas_builds: rt.blas_builds.load(Relaxed) + rt.blas_updates.load(Relaxed),
        tlas_builds: rt.tlas_builds.load(Relaxed),
        helper_dispatches: rt.helper_dispatches.load(Relaxed),
        leaves_unread: rt.leaves_unread_count.load(Relaxed),
        records_veto: rt.records_veto_count.load(Relaxed),
        rt_views_bound: rt.rt_views_bound.load(Relaxed),
        rt_heap_slots,
        rt_positions_copies,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_pool_cap_scales_for_8gb_and_larger_gpus() {
        assert_eq!(default_pool_cap_mb_for_vram(0), 512);
        assert_eq!(default_pool_cap_mb_for_vram(6 << 30), 512);
        assert_eq!(default_pool_cap_mb_for_vram(8 << 30), 512);
        assert_eq!(default_pool_cap_mb_for_vram(12 << 30), 1024);
        assert_eq!(default_pool_cap_mb_for_vram(16 << 30), 1024);
    }

    #[test]
    fn blas_soft_cap_clamps_to_256_384_mib_and_respects_small_caps() {
        let mk = |cap_mb: u64| BlasPoolState {
            sub: Suballocator::default(),
            pools: Vec::new(),
            as_by_slot: HashMap::new(),
            made_bytes: 0,
            cap_bytes: cap_mb << 20,
            retired: Vec::new(),
        };
        assert_eq!(mk(128).soft_cap_bytes(), 128 << 20);
        assert_eq!(mk(512).soft_cap_bytes(), 256 << 20);
        assert_eq!(mk(640).soft_cap_bytes(), 320 << 20);
        assert_eq!(mk(768).soft_cap_bytes(), 384 << 20);
        assert_eq!(mk(1024).soft_cap_bytes(), 384 << 20);
    }
}
