//! Phase I3 / Batch 3B: Race-Free Vulkan 1.3 GPU Texture Detiling (Bounded 64 MiB
//! Lazy Snapshot-Staging Pool -> Compute SPIR-V -> `DEVICE_LOCAL` linear scratch buffer ->
//! `vkCmdCopyBufferToImage`).
//!
//! Eliminates CPU LUT detiling for eligible large (>= 64x64) 2D textures while
//! synchronously snapshotting tiled guest slices into a lazily allocated, bounded
//! 8 x 8 MiB `HOST_COHERENT` BDA staging pool (`DetileStagingPool`) so the game's
//! streaming workers can never race against deferred Vulkan compute dispatches.
//!
//! Toggle: `VICTORY_VK_GPU_DETILE` (opt-in `"1"` / `"true"`; default `false` for A/B
//! testing). Small (< 64x64), 3D, MSAA, oversized (> 8 MiB/subresource or > 64 MiB total),
//! or staging-overflow textures automatically fall back to the 4-thread MT CPU LUT detiler.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_formats::texture::{Dimension, Layout, Swizzle};

/// Embedded Vulkan 1.3 compute SPIR-V compiled from `detile/vk_gpu_detile.comp`
/// and validated with `spirv-val --target-env vulkan1.3`.
pub const VK_GPU_DETILE_SPV: &[u8] = include_bytes!("detile/vk_gpu_detile.spv");

/// Minimum width & height in texels for GPU detiling (small textures stay
/// fast on CPU LUT without compute dispatch overhead).
pub const MIN_GPU_DETILE_DIM: u32 = 64;

/// Size of each bounded snapshot-staging arena (8 MiB, matching VODKA `SCRATCH_BYTES`).
pub const STAGING_ARENA_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum number of lazily created snapshot-staging arenas (12 x 8 MiB = 96 MiB hard cap:
/// zero unbounded allocation, zero idle memory footprint, headroom for Open-World streaming
/// bursts and `VICTORY_VK_REC_ASYNC=1` queued batches; overflow cleanly falls back to the MT CPU detiler).
pub const STAGING_ARENAS: usize = 12;

/// Bounded wait when another thread is allocating a staging arena or scratch chunk.
const CREATING_WAIT_BUDGET: Duration = Duration::from_millis(5);

/// Alignment of every sub-allocation inside a [`StagingArena`] (256 bytes, satisfying
/// Vulkan BDA / storage buffer alignment and cache-line boundaries).
pub const STAGING_ALIGN: u64 = 256;

/// Returns whether `VICTORY_VK_GPU_DETILE` is enabled (opt-in `"1"`; default `false`
/// while live `HostImportRegion` streaming snapshot isolation is hardened).
#[inline]
pub fn is_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_VK_GPU_DETILE")
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Converts little-endian SPIR-V bytes into aligned `u32` words.
pub fn spv_bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    assert!(
        bytes.len() >= 20 && bytes.len().is_multiple_of(4),
        "invalid SPIR-V byte length: {}",
        bytes.len()
    );
    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    words
}

/// Packed 16-entry pattern table layout matching `PatternTable` in `vk_gpu_detile.comp`:
/// `entry[i] = [px | (py << 16), pz]`.
pub type PackedPattern = [[u32; 2]; 16];

/// Packs a `victory_formats::texture::Layout::gpu_detile_pattern` row into the GPU
/// `uvec2[16]` format read by `vk_gpu_detile.comp`.
#[inline]
pub fn pack_pattern(pat: &[[u16; 3]; 16]) -> PackedPattern {
    let mut out = [[0u32; 2]; 16];
    for i in 0..16 {
        let [px, py, pz] = pat[i];
        out[i] = [u32::from(px) | (u32::from(py) << 16), u32::from(pz)];
    }
    out
}

/// 96-byte push constant block matching `PushConstants` in `detile/vk_gpu_detile.comp`
/// byte-for-byte (`std430`, strictly <= 128-byte Vulkan 1.3 guaranteed minimum).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDetilePushConstants {
    pub src_bda: u64,
    pub dst_bda: u64,
    pub pat_bda: u64,
    pub slice_mip_offset: u64,
    pub src_limit: u32,
    pub width: u32,
    pub height: u32,
    pub dst_row_pitch: u32,
    pub elem_bytes: u32,
    pub elem_log2: u32,
    pub pitch_blocks: u32,
    pub bw_log2: u32,
    pub bh_log2: u32,
    pub block_log2: u32,
    pub tail_x: u32,
    pub tail_y: u32,
    pub slice_z: u32,
    pub words_per_row: u32,
    pub flags: u32,
    pub _pad0: u32,
}

const _: () = assert!(std::mem::size_of::<GpuDetilePushConstants>() == 96);

impl GpuDetilePushConstants {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `GpuDetilePushConstants` is `#[repr(C)]` plain old data with no padding.
        unsafe {
            std::slice::from_raw_parts(
                (self as *const Self).cast::<u8>(),
                std::mem::size_of::<Self>(),
            )
        }
    }
}

/// Returns `true` if `layout` is eligible for zero-copy GPU compute detiling:
/// large (>= 64x64) single-sampled 2D addressable texture with 1/2/4/8/16-byte elements.
#[inline]
pub fn is_eligible_layout(layout: &Layout) -> bool {
    let d = &layout.desc;
    if d.dimension != Dimension::Tex2d
        || d.samples != 1
        || d.width < MIN_GPU_DETILE_DIM
        || d.height < MIN_GPU_DETILE_DIM
        || !layout.addressable()
        || !matches!(d.element_bytes, 1 | 2 | 4 | 8 | 16)
        || layout.size == 0
        || layout.size > u64::from(u32::MAX)
    {
        return false;
    }
    if d.swizzle != Swizzle::LINEAR && layout.gpu_detile_pattern().is_none() {
        return false;
    }
    true
}

/// Computes the 256-byte-aligned linear destination row pitch (guaranteed multiple of 4
/// and multiple of `elem_bytes`) for one mip level.
#[inline]
pub fn linear_row_pitch(width_elements: u32, elem_bytes: u32) -> Option<u32> {
    let raw = width_elements.checked_mul(elem_bytes)?;
    if raw == 0 {
        return None;
    }
    raw.checked_next_multiple_of(256)
}

/// Builds the 96-byte push constants and `(groups_x, groups_y, 1)` dispatch counts for
/// one 2D subresource (`mip`, `slice`). Returns `None` if parameters are invalid or
/// out of range for the compute shader.
#[allow(clippy::too_many_arguments)]
pub fn build_subresource_dispatch(
    layout: &Layout,
    mip: u32,
    slice: u32,
    src_bda: u64,
    src_limit: u32,
    dst_bda: u64,
    pat_bda: u64,
    dst_row_pitch: u32,
) -> Option<(GpuDetilePushConstants, [u32; 3])> {
    if !is_eligible_layout(layout) || slice >= layout.slices {
        return None;
    }
    if (src_bda & 3) != 0 || (dst_bda & 3) != 0 || (dst_row_pitch & 3) != 0 {
        return None;
    }
    let m = layout.mips.get(mip as usize)?;
    if m.width == 0 || m.height == 0 {
        return None;
    }
    let elem_bytes = layout.desc.element_bytes;
    let row_bytes = m.width.checked_mul(elem_bytes)?;
    if dst_row_pitch < row_bytes {
        return None;
    }
    let linear = layout.desc.swizzle == Swizzle::LINEAR;
    if !linear && pat_bda == 0 {
        return None;
    }
    let slice_mip_offset = u64::from(slice)
        .checked_mul(layout.slice_size)?
        .checked_add(m.offset)?;
    let words_per_row = row_bytes.div_ceil(4);
    let pitch_blocks = if linear {
        m.pitch
    } else {
        m.pitch / layout.block[0]
    };
    let (tail_x, tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
    let pc = GpuDetilePushConstants {
        src_bda,
        dst_bda,
        pat_bda,
        slice_mip_offset,
        src_limit,
        width: m.width,
        height: m.height,
        dst_row_pitch,
        elem_bytes,
        elem_log2: elem_bytes.trailing_zeros(),
        pitch_blocks,
        bw_log2: layout.block[0].trailing_zeros(),
        bh_log2: layout.block[1].trailing_zeros(),
        block_log2: layout.alignment.trailing_zeros(),
        tail_x,
        tail_y,
        slice_z: slice,
        words_per_row,
        flags: u32::from(linear),
        _pad0: 0,
    };
    let groups = [words_per_row.div_ceil(16), m.height.div_ceil(16), 1];
    Some((pc, groups))
}

/// Returns `(slice_mip_offset, byte_len)` for one 2D subresource (`mip`, `slice`) inside
/// `layout`'s tiled guest memory.
///
/// - Standard tiled mips and `LINEAR` mips occupy
///   `[slice * slice_size + m.offset .. + m.pitch * m.rows * element_bytes)`.
/// - Tail mips (`m.tail.is_some()`) share the slice's single tail macro-tile block
///   `[slice * slice_size .. + layout.alignment)` (`m.offset == 0`).
#[inline]
pub fn subresource_tiled_range(layout: &Layout, mip: u32, slice: u32) -> Option<(u64, u64)> {
    if !is_eligible_layout(layout) || slice >= layout.slices {
        return None;
    }
    let m = layout.mips.get(mip as usize)?;
    if m.width == 0 || m.height == 0 {
        return None;
    }
    let slice_mip_offset = u64::from(slice)
        .checked_mul(layout.slice_size)?
        .checked_add(m.offset)?;
    let byte_len = if m.tail.is_some() {
        layout.alignment
    } else {
        u64::from(m.pitch)
            .checked_mul(u64::from(m.rows))?
            .checked_mul(u64::from(layout.desc.element_bytes))?
    };
    if byte_len == 0 || slice_mip_offset.checked_add(byte_len)? > layout.size {
        return None;
    }
    Some((slice_mip_offset, byte_len))
}

/// Returns `true` if `layout`'s subresources can fit inside [`StagingPool`] (each
/// subresource `<= STAGING_ARENA_BYTES` and total unique tiled bytes across slices
/// `<= STAGING_ARENA_BYTES * STAGING_ARENAS`).
pub fn can_fit_in_staging_pool(layout: &Layout) -> bool {
    if !is_eligible_layout(layout) {
        return false;
    }
    let total_cap = STAGING_ARENA_BYTES.saturating_mul(STAGING_ARENAS as u64);
    let mut unique_slice_bytes = 0u64;
    let mut counted_tail = false;
    for mip in 0..layout.mips.len() as u32 {
        let Some((_, bytes)) = subresource_tiled_range(layout, mip, 0) else {
            return false;
        };
        let Some(aligned) = bytes.checked_next_multiple_of(STAGING_ALIGN) else {
            return false;
        };
        if aligned > STAGING_ARENA_BYTES {
            return false;
        }
        if layout.mips[mip as usize].tail.is_some() {
            if !counted_tail {
                counted_tail = true;
                unique_slice_bytes = unique_slice_bytes.saturating_add(aligned);
            }
        } else {
            unique_slice_bytes = unique_slice_bytes.saturating_add(aligned);
        }
    }
    let total_bytes = unique_slice_bytes.saturating_mul(u64::from(layout.slices));
    total_bytes > 0 && total_bytes <= total_cap
}

/// Builds the 96-byte push constants and dispatch counts for one 2D subresource (`mip`,
/// `slice`) whose tiled source bytes `[slice_mip_offset .. + byte_len)` were snapshotted
/// into a staging arena at `staged_src_bda`:
/// - `pc.src_bda = staged_src_bda`
/// - `pc.slice_mip_offset = 0` (the snapshot begins at `slice_mip_offset`)
/// - `pc.src_limit = staged_bytes`
/// - `pc.slice_z = slice` (preserved for XOR pipe/bank slice parity!)
#[allow(clippy::too_many_arguments)]
pub fn build_staged_subresource_dispatch(
    layout: &Layout,
    mip: u32,
    slice: u32,
    staged_src_bda: u64,
    staged_bytes: u32,
    dst_bda: u64,
    pat_bda: u64,
    dst_row_pitch: u32,
) -> Option<(GpuDetilePushConstants, [u32; 3])> {
    let (_, expected_bytes) = subresource_tiled_range(layout, mip, slice)?;
    if u64::from(staged_bytes) < expected_bytes {
        return None;
    }
    let (mut pc, groups) = build_subresource_dispatch(
        layout,
        mip,
        slice,
        staged_src_bda,
        staged_bytes,
        dst_bda,
        pat_bda,
        dst_row_pitch,
    )?;
    pc.slice_mip_offset = 0;
    Some((pc, groups))
}

// ---------------------------------------------------------------------------
// Bounded 64 MiB Lazy Snapshot-Staging Pool (VODKA `ScratchPool` Pattern)
// ---------------------------------------------------------------------------

/// Backing buffer for one [`StagingArena`]: a persistently mapped `HOST_VISIBLE |
/// HOST_COHERENT` allocation with a GPU Buffer Device Address (`bda`).
pub trait StagingBacking: Send + Sync {
    fn bda(&self) -> u64;
    fn mapped_ptr(&self) -> *mut u8;
    fn capacity(&self) -> u64;
}

/// One 8 MiB snapshot-staging arena reused only after every command buffer holding an
/// `Arc<StagingArena<B>>` finishes (`Arc::strong_count == 1`).
pub struct StagingArena<B: StagingBacking> {
    backing: B,
    used: AtomicU64,
}

// SAFETY: `backing` is `Send + Sync`; disjoint subranges are handed out under
// `StagingPool`'s `Mutex`, and `used` resets to `0` strictly when `Arc::strong_count == 1`.
unsafe impl<B: StagingBacking> Send for StagingArena<B> {}
unsafe impl<B: StagingBacking> Sync for StagingArena<B> {}

impl<B: StagingBacking> StagingArena<B> {
    #[inline]
    pub fn bda(&self) -> u64 {
        self.backing.bda()
    }

    #[inline]
    pub fn capacity(&self) -> u64 {
        self.backing.capacity()
    }

    #[inline]
    pub fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }
}

struct StagingPoolState<B: StagingBacking> {
    arenas: Vec<Arc<StagingArena<B>>>,
    in_flight: Vec<(u64, Arc<StagingArena<B>>)>,
    creating: bool,
}

/// Bounded 12 x 8 MiB (96 MiB max, lazily created) snapshot-staging pool safe across
/// concurrent texture upload threads. Drops its `Mutex` before Vulkan buffer allocation
/// (`creating` guard + bounded `Condvar` wait) and before returning the mapped slice for `safecopy`.
pub struct StagingPool<B: StagingBacking> {
    state: Mutex<StagingPoolState<B>>,
    creating_cv: Condvar,
    has_in_flight: AtomicBool,
}

impl<B: StagingBacking> Default for StagingPool<B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: StagingBacking> StagingPool<B> {
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(StagingPoolState {
                arenas: Vec::new(),
                in_flight: Vec::new(),
                creating: false,
            }),
            creating_cv: Condvar::new(),
            has_in_flight: AtomicBool::new(false),
        }
    }

    fn recycle_locked(&self, state: &mut StagingPoolState<B>, done_seq: u64) {
        if done_seq == 0 || state.in_flight.is_empty() {
            return;
        }
        state.in_flight.retain(|(seq, _)| *seq > done_seq);
        if state.in_flight.is_empty() {
            self.has_in_flight.store(false, Ordering::Release);
        }
    }

    /// Drops retired GPU in-flight arena holds whose timeline sequence `<= done_seq`.
    /// Fast-paths without locking when nothing is in flight.
    pub fn recycle(&self, done_seq: u64) {
        if done_seq == 0 || !self.has_in_flight.load(Ordering::Acquire) {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.recycle_locked(&mut state, done_seq);
    }

    /// Pins `arenas` until GPU timeline sequence `seq` completes (dropping them right
    /// away if `seq <= done_seq`, e.g. after a synchronous `submit_and_wait`).
    pub fn track_submitted(&self, seq: u64, arenas: Vec<Arc<StagingArena<B>>>, done_seq: u64) {
        if arenas.is_empty() && !self.has_in_flight.load(Ordering::Acquire) {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.recycle_locked(&mut state, done_seq);
        if seq <= done_seq {
            // Submission already finished on the GPU: dropping `arenas` here restores
            // `Arc::strong_count == 1` immediately when no other batch still holds them.
            return;
        }
        if !arenas.is_empty() {
            for arena in arenas {
                state.in_flight.push((seq, arena));
            }
            self.has_in_flight.store(true, Ordering::Release);
        }
    }

    /// Reserves `bytes` (256-byte aligned) inside one of the bounded `STAGING_ARENAS`
    /// (`STAGING_ARENA_BYTES` each).
    ///
    /// - Resets `used` to `0` when `Arc::strong_count(arena) == 1`.
    /// - Releases the mutex before calling `make(STAGING_ARENA_BYTES)`.
    /// - Returns `None` cleanly if `bytes == 0`, `bytes > STAGING_ARENA_BYTES`, both
    ///   arenas are full, or another thread is currently creating a new arena.
    pub fn reserve_with(
        &self,
        bytes: u64,
        done_seq: u64,
        make: impl FnOnce(u64) -> Option<B>,
    ) -> Option<(u64, *mut u8, Arc<StagingArena<B>>)> {
        if bytes == 0 || bytes > STAGING_ARENA_BYTES {
            return None;
        }
        let len = bytes.checked_next_multiple_of(STAGING_ALIGN)?;
        if len == 0 || len > STAGING_ARENA_BYTES {
            return None;
        }
        let deadline = Instant::now() + CREATING_WAIT_BUDGET;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            self.recycle_locked(&mut state, done_seq);
            for arena in &state.arenas {
                // The pool is the sole owner once every worker/submission holding it has
                // retired. Only this lock can hand out a new reservation from an idle arena.
                let at = if Arc::strong_count(arena) == 1 {
                    std::sync::atomic::fence(Ordering::Acquire);
                    0
                } else {
                    arena.used.load(Ordering::Relaxed)
                };
                let cap = arena.backing.capacity().min(STAGING_ARENA_BYTES);
                if at.checked_add(len).is_some_and(|end| end <= cap) {
                    arena.used.store(at + len, Ordering::Relaxed);
                    let bda = arena.backing.bda() + at;
                    // SAFETY: `at + len <= cap <= backing.capacity()` and this subrange is
                    // disjoint from every other live reservation in `arena`.
                    let dst_ptr = unsafe { arena.backing.mapped_ptr().add(at as usize) };
                    return Some((bda, dst_ptr, Arc::clone(arena)));
                }
            }
            if state.arenas.len() >= STAGING_ARENAS {
                return None;
            }
            if state.creating {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    return None;
                };
                if rem.is_zero() {
                    return None;
                }
                let (next_state, wait_res) = self
                    .creating_cv
                    .wait_timeout(state, rem)
                    .unwrap_or_else(|e| e.into_inner());
                state = next_state;
                if wait_res.timed_out() && state.creating {
                    return None;
                }
                continue;
            }
            state.creating = true;
            break;
        }
        drop(state);

        // Panic-safe RAII guard so `creating` is always cleared and waiters notified
        // even if `make` returns `None`, returns undersized memory, or unwinds.
        struct CreatingReset<'a, B: StagingBacking>(&'a Mutex<StagingPoolState<B>>, &'a Condvar);
        impl<B: StagingBacking> Drop for CreatingReset<'_, B> {
            fn drop(&mut self) {
                let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
                st.creating = false;
                self.1.notify_all();
            }
        }
        let reset_guard = CreatingReset(&self.state, &self.creating_cv);
        let backing = make(STAGING_ARENA_BYTES)?;
        if backing.capacity() < len {
            return None;
        }
        let bda = backing.bda();
        let dst_ptr = backing.mapped_ptr();
        let arena = Arc::new(StagingArena {
            backing,
            used: AtomicU64::new(len),
        });
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let out = Arc::clone(&arena);
        state.arenas.push(arena);
        state.creating = false;
        self.creating_cv.notify_all();
        std::mem::forget(reset_guard);
        Some((bda, dst_ptr, out))
    }

    #[cfg(test)]
    pub(crate) fn arena_count(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).arenas.len()
    }

    #[cfg(test)]
    pub(crate) fn in_flight_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .in_flight
            .len()
    }
}

/// Exact CPU mirror of `tiled_byte_offset(x, y)` in `detile/vk_gpu_detile.comp`,
/// used by unit tests to verify 100% bit-exact address equivalence against
/// `victory_formats::texture::Layout::offset`.
pub fn sim_shader_byte_offset(pc: &GpuDetilePushConstants, pat: &PackedPattern, x: u32, y: u32) -> u64 {
    if (pc.flags & 1) != 0 {
        return pc.slice_mip_offset
            + (u64::from(y) * u64::from(pc.pitch_blocks) + u64::from(x)) * u64::from(pc.elem_bytes);
    }
    let tx = x + pc.tail_x;
    let ty = y + pc.tail_y;
    let bx = tx >> pc.bw_log2;
    let by = ty >> pc.bh_log2;
    let block_idx = u64::from(by) * u64::from(pc.pitch_blocks) + u64::from(bx);
    let mut intra = 0u32;
    for i in pc.elem_log2..pc.block_log2 {
        let [pxy, pz] = pat[i as usize];
        let px = pxy & 0xFFFF;
        let py = pxy >> 16;
        let parity = (tx & px) ^ (ty & py) ^ (pc.slice_z & pz);
        intra |= (parity.count_ones() & 1) << i;
    }
    pc.slice_mip_offset + (block_idx << pc.block_log2) + u64::from(intra)
}

/// Exact CPU simulation of `vk_gpu_detile.comp::main()` across every dispatch thread,
/// verifying both word-packing (1/2/4/8/16 BPP) and address arithmetic end-to-end.
pub fn sim_shader_detile(
    pc: &GpuDetilePushConstants,
    pat: &PackedPattern,
    src_tiled: &[u8],
    dst_linear: &mut [u8],
) {
    let read_u32 = |byte_off: u64| -> u32 {
        let idx = (byte_off & !3) as usize;
        if idx + 4 <= src_tiled.len() {
            u32::from_le_bytes([
                src_tiled[idx],
                src_tiled[idx + 1],
                src_tiled[idx + 2],
                src_tiled[idx + 3],
            ])
        } else {
            0
        }
    };
    let limit64 = u64::from(pc.src_limit).min(src_tiled.len() as u64);
    for gy in 0..pc.height {
        for gx in 0..pc.words_per_row {
            let mut val = 0u32;
            if pc.elem_bytes >= 4 {
                let words_per_elem = pc.elem_bytes >> 2;
                let elem_x = gx / words_per_elem;
                let word_in_elem = gx - elem_x * words_per_elem;
                if elem_x < pc.width {
                    let a = sim_shader_byte_offset(pc, pat, elem_x, gy)
                        + u64::from(word_in_elem << 2);
                    if a + 4 <= limit64 {
                        val = read_u32(a);
                    }
                }
            } else {
                let elems_per_word = 4u32 >> pc.elem_log2;
                let mask = if pc.elem_bytes == 1 { 0xFFu32 } else { 0xFFFFu32 };
                let bits_per_elem = pc.elem_bytes * 8;
                for k in 0..elems_per_word {
                    let elem_x = gx * elems_per_word + k;
                    if elem_x < pc.width {
                        let a = sim_shader_byte_offset(pc, pat, elem_x, gy);
                        if a + u64::from(pc.elem_bytes) <= limit64 {
                            let w = read_u32(a);
                            let byte_shift = ((a & 3) as u32) * 8;
                            val |= ((w >> byte_shift) & mask) << (k * bits_per_elem);
                        }
                    }
                }
            }
            let dst_off = (gy * pc.dst_row_pitch + gx * 4) as usize;
            if dst_off + 4 <= dst_linear.len() {
                dst_linear[dst_off..dst_off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Global Telemetry Counters
// ---------------------------------------------------------------------------

static DETILE_TEX_COUNT: AtomicU64 = AtomicU64::new(0);
static DETILE_DISPATCH_COUNT: AtomicU64 = AtomicU64::new(0);
static DETILE_BYTES: AtomicU64 = AtomicU64::new(0);
static DETILE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Default)]
pub struct GpuDetileTelemetry {
    pub textures: u64,
    pub dispatches: u64,
    pub bytes_kb: u64,
    pub fallbacks: u64,
}

pub fn telemetry_snapshot() -> GpuDetileTelemetry {
    GpuDetileTelemetry {
        textures: DETILE_TEX_COUNT.load(Ordering::Relaxed),
        dispatches: DETILE_DISPATCH_COUNT.load(Ordering::Relaxed),
        bytes_kb: DETILE_BYTES.load(Ordering::Relaxed) >> 10,
        fallbacks: DETILE_FALLBACKS.load(Ordering::Relaxed),
    }
}

#[inline]
pub fn note_fallback() {
    DETILE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// Vulkan 1.3 Runtime (`#[cfg(all(windows, feature = "vulkan"))]`)
// ---------------------------------------------------------------------------

#[cfg(all(windows, feature = "vulkan"))]
mod vk_impl {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use victory_vulkan::{VulkanDevice, vk};

    use super::*;

    /// Persistently-mapped `HOST_VISIBLE | HOST_COHERENT | SHADER_DEVICE_ADDRESS` buffer
    /// backing one 8 MiB [`DetileStagingArena`].
    pub struct MappedBdaBuffer {
        dev: Arc<VulkanDevice>,
        pub buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        pub mapped: *mut u8,
        pub bda: u64,
        pub capacity: u64,
    }

    // SAFETY: persistently mapped HOST_COHERENT buffer whose disjoint sub-allocations
    // are synchronized by `StagingPool`'s `Mutex` and GPU timeline semaphore retirement.
    unsafe impl Send for MappedBdaBuffer {}
    unsafe impl Sync for MappedBdaBuffer {}

    impl Drop for MappedBdaBuffer {
        fn drop(&mut self) {
            victory_vulkan::addresses::gone(self.bda);
            unsafe {
                if !self.mapped.is_null() {
                    self.dev.device.unmap_memory(self.memory);
                }
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    impl StagingBacking for MappedBdaBuffer {
        #[inline]
        fn bda(&self) -> u64 {
            self.bda
        }

        #[inline]
        fn mapped_ptr(&self) -> *mut u8 {
            self.mapped
        }

        #[inline]
        fn capacity(&self) -> u64 {
            self.capacity
        }
    }

    impl MappedBdaBuffer {
        fn alloc(dev: Arc<VulkanDevice>, capacity: u64) -> Option<Self> {
            let buf_info = vk::BufferCreateInfo::default()
                .size(capacity)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
            let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
            let Some(mem_type) = dev
                .find_host_visible_cached_coherent_memory_type(req.memory_type_bits)
                .or_else(|| {
                    (0..dev.memory_properties.memory_type_count).find(|&i| {
                        let f = dev.memory_properties.memory_types[i as usize].property_flags;
                        (req.memory_type_bits & (1u32 << i)) != 0
                            && f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                            && f.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
                    })
                })
            else {
                unsafe { dev.device.destroy_buffer(buffer, None) };
                return None;
            };
            let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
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
            let mapped = match unsafe {
                dev.device
                    .map_memory(memory, 0, capacity, vk::MemoryMapFlags::empty())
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
            let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            let bda = unsafe { dev.device.get_buffer_device_address(&bda_info) };
            if bda == 0 || (bda & 3) != 0 {
                unsafe {
                    dev.device.unmap_memory(memory);
                    dev.device.destroy_buffer(buffer, None);
                    dev.device.free_memory(memory, None);
                }
                return None;
            }
            victory_vulkan::addresses::note(bda, capacity, "detile staging");
            Some(Self {
                dev,
                buffer,
                memory,
                mapped,
                bda,
                capacity,
            })
        }
    }

    /// One 8 MiB persistently mapped `HOST_VISIBLE | HOST_COHERENT | BDA` staging arena
    /// pinned until every command buffer referencing it completes on the GPU.
    pub type DetileStagingArena = StagingArena<MappedBdaBuffer>;

    /// Bounded 8 x 8 MiB (64 MiB cap, lazily allocated) Vulkan snapshot-staging pool for
    /// race-free GPU detiling.
    pub struct DetileStagingPool {
        dev: Arc<VulkanDevice>,
        pool: StagingPool<MappedBdaBuffer>,
    }

    impl DetileStagingPool {
        pub fn new(dev: Arc<VulkanDevice>) -> Self {
            Self {
                dev,
                pool: StagingPool::new(),
            }
        }

        /// Reserves `bytes` (256-byte aligned) inside a bounded 8 MiB staging arena without
        /// holding the pool mutex during Vulkan buffer allocation or host `safecopy`.
        #[allow(dead_code)]
        pub fn reserve(&self, bytes: u64) -> Option<(u64, *mut u8, Arc<DetileStagingArena>)> {
            self.reserve_at(bytes, 0)
        }

        /// Like [`Self::reserve`], first retiring any in-flight arena holds with `seq <= done_seq`.
        pub fn reserve_at(
            &self,
            bytes: u64,
            done_seq: u64,
        ) -> Option<(u64, *mut u8, Arc<DetileStagingArena>)> {
            self.pool.reserve_with(bytes, done_seq, |cap| {
                MappedBdaBuffer::alloc(Arc::clone(&self.dev), cap)
            })
        }

        pub fn track_submitted(
            &self,
            seq: u64,
            arenas: Vec<Arc<DetileStagingArena>>,
            done_seq: u64,
        ) {
            self.pool.track_submitted(seq, arenas, done_seq);
        }

        pub fn recycle(&self, done_seq: u64) {
            self.pool.recycle(done_seq);
        }
    }

    /// `DEVICE_LOCAL` linear scratch buffer chunk (`STORAGE_BUFFER | TRANSFER_SRC | BDA`)
    /// recycled strictly after GPU timeline semaphore completion.
    pub struct DetileScratchChunk {
        dev: Arc<VulkanDevice>,
        pub buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        pub bda: u64,
        pub capacity: usize,
        alloc_bytes: u64,
        live_vram_bytes: Arc<AtomicU64>,
    }

    impl Drop for DetileScratchChunk {
        fn drop(&mut self) {
            self.live_vram_bytes
                .fetch_sub(self.alloc_bytes, Ordering::Relaxed);
            unsafe {
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    fn alloc_device_local_scratch(
        dev: Arc<VulkanDevice>,
        capacity: usize,
        live_vram_bytes: Arc<AtomicU64>,
    ) -> Option<Arc<DetileScratchChunk>> {
        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity as u64)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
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
        live_vram_bytes.fetch_add(req.size, Ordering::Relaxed);
        Some(Arc::new(DetileScratchChunk {
            dev,
            buffer,
            memory,
            bda,
            capacity,
            alloc_bytes: req.size,
            live_vram_bytes,
        }))
    }

    struct DetileScratchPool {
        active: Option<Arc<DetileScratchChunk>>,
        cursor: usize,
        free: Vec<Arc<DetileScratchChunk>>,
        in_flight: Vec<(u64, Arc<DetileScratchChunk>)>,
        creating: bool,
    }

    impl DetileScratchPool {
        const CHUNK_BYTES: usize = 32 << 20;
        const MAX_SINGLE_BYTES: usize = 64 << 20;
        const MAX_FREE_CHUNKS: usize = 2;

        fn new() -> Self {
            Self {
                active: None,
                cursor: 0,
                free: Vec::new(),
                in_flight: Vec::new(),
                creating: false,
            }
        }

        fn recycle(&mut self, done_seq: u64) {
            if done_seq == 0 || self.in_flight.is_empty() {
                return;
            }
            let mut idx = 0usize;
            while idx < self.in_flight.len() {
                if self.in_flight[idx].0 <= done_seq {
                    let (_, chunk) = self.in_flight.swap_remove(idx);
                    if Arc::strong_count(&chunk) == 1
                        && chunk.capacity <= Self::CHUNK_BYTES
                        && self.free.len() < Self::MAX_FREE_CHUNKS
                    {
                        self.free.push(chunk);
                    }
                } else {
                    idx += 1;
                }
            }
        }

        /// Attempts to satisfy `bytes` from the current active chunk (resetting to offset 0
        /// if sole owner) or a recycled free chunk, without performing any Vulkan allocation.
        /// Leaves `self.active` intact on miss so smaller concurrent allocations can still
        /// succeed while another thread runs `vkAllocateMemory` outside the lock.
        fn try_reserve_existing(
            &mut self,
            bytes: usize,
            done_seq: u64,
        ) -> Option<(Arc<DetileScratchChunk>, u64, u64)> {
            self.recycle(done_seq);
            if let Some(a) = self.active.as_ref() {
                let aligned = if Arc::strong_count(a) == 1 {
                    std::sync::atomic::fence(Ordering::Acquire);
                    0
                } else {
                    self.cursor.next_multiple_of(256)
                };
                if aligned.saturating_add(bytes) <= a.capacity {
                    self.cursor = aligned + bytes;
                    let off = aligned as u64;
                    return Some((Arc::clone(a), off, a.bda + off));
                }
            }
            if let Some(pos) = self.free.iter().rposition(|c| c.capacity >= bytes) {
                let chunk = self.free.swap_remove(pos);
                let out = Arc::clone(&chunk);
                let bda = out.bda;
                if let Some(old) = self.active.replace(chunk)
                    && Arc::strong_count(&old) == 1
                    && old.capacity <= Self::CHUNK_BYTES
                    && self.free.len() < Self::MAX_FREE_CHUNKS
                {
                    self.free.push(old);
                }
                self.cursor = bytes;
                return Some((out, 0, bda));
            }
            None
        }

        fn track_submitted(
            &mut self,
            seq: u64,
            chunks: Vec<Arc<DetileScratchChunk>>,
            done_seq: u64,
        ) {
            self.recycle(done_seq);
            for chunk in chunks {
                if seq <= done_seq {
                    if Arc::strong_count(&chunk) == 1
                        && chunk.capacity <= Self::CHUNK_BYTES
                        && self.free.len() < Self::MAX_FREE_CHUNKS
                    {
                        self.free.push(chunk);
                    }
                } else {
                    self.in_flight.push((seq, chunk));
                }
            }
        }
    }

    /// Tiny persistently mapped `HOST_COHERENT | SHADER_DEVICE_ADDRESS` buffer (32 KiB =
    /// 256 unique 128-byte swizzle patterns) written once per distinct swizzle pattern.
    struct PatternTablePool {
        dev: Arc<VulkanDevice>,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        mapped: *mut u8,
        bda: u64,
        next_slot: usize,
        max_slots: usize,
        cache: HashMap<PackedPattern, u64>,
    }

    // SAFETY: `mapped` is persistently mapped HOST_COHERENT memory synchronized under Mutex.
    unsafe impl Send for PatternTablePool {}

    impl Drop for PatternTablePool {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.unmap_memory(self.memory);
                self.dev.device.destroy_buffer(self.buffer, None);
                self.dev.device.free_memory(self.memory, None);
            }
        }
    }

    impl PatternTablePool {
        const SLOT_BYTES: usize = 128; // 16 * sizeof(uvec2)
        const MAX_SLOTS: usize = 256; // 32 KiB total (covers all 165 console patterns + headroom)

        fn new(dev: Arc<VulkanDevice>) -> Option<Self> {
            let cap = Self::SLOT_BYTES * Self::MAX_SLOTS;
            let buf_info = vk::BufferCreateInfo::default()
                .size(cap as u64)
                .usage(
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
            let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
            let mem_type = dev.find_host_visible_cached_coherent_memory_type(req.memory_type_bits)
                .or_else(|| {
                    (0..dev.memory_properties.memory_type_count).find(|&i| {
                        let f = dev.memory_properties.memory_types[i as usize].property_flags;
                        (req.memory_type_bits & (1u32 << i)) != 0
                            && f.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                            && f.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
                    })
                })?;
            let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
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
            let mapped = match unsafe {
                dev.device
                    .map_memory(memory, 0, cap as u64, vk::MemoryMapFlags::empty())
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
            let bda_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
            let bda = unsafe { dev.device.get_buffer_device_address(&bda_info) };
            Some(Self {
                dev,
                buffer,
                memory,
                mapped,
                bda,
                next_slot: 0,
                max_slots: Self::MAX_SLOTS,
                cache: HashMap::with_capacity(64),
            })
        }

        fn intern(&mut self, pat: PackedPattern) -> Option<u64> {
            if let Some(&bda) = self.cache.get(&pat) {
                return Some(bda);
            }
            if self.next_slot >= self.max_slots {
                return None;
            }
            let off = self.next_slot * Self::SLOT_BYTES;
            self.next_slot += 1;
            // SAFETY: `off + SLOT_BYTES <= cap`, `mapped` is persistently mapped HOST_COHERENT.
            unsafe {
                let dst = self.mapped.add(off).cast::<u32>();
                for i in 0..16 {
                    dst.add(i * 2).write(pat[i][0]);
                    dst.add(i * 2 + 1).write(pat[i][1]);
                }
            }
            let bda = self.bda + off as u64;
            self.cache.insert(pat, bda);
            Some(bda)
        }
    }

    /// One prepared GPU detile dispatch targeting a single mip/layer of a `VkImage`.
    /// Holds both the source snapshot [`DetileStagingArena`] and destination
    /// `DEVICE_LOCAL` [`DetileScratchChunk`] alive until the GPU fence completes.
    pub struct PreparedDetileSubresource {
        pub pc: GpuDetilePushConstants,
        pub groups: [u32; 3],
        pub staging: Arc<DetileStagingArena>,
        pub scratch: Arc<DetileScratchChunk>,
        pub scratch_offset: u64,
        pub row_texels: u32,
        pub mip_level: u32,
        pub array_layer: u32,
        pub copy_w: u32,
        pub copy_h: u32,
        pub dst_bytes: usize,
    }

    /// Buffers referenced by recorded GPU detile dispatches in one command buffer
    /// submission, retained until that submission's exact timeline semaphore value signals.
    #[derive(Default)]
    pub struct DetileBatchRetain {
        pub scratch_chunks: Vec<Arc<DetileScratchChunk>>,
        pub staging_arenas: Vec<Arc<DetileStagingArena>>,
    }

    impl DetileBatchRetain {
        #[inline]
        pub fn is_empty(&self) -> bool {
            self.scratch_chunks.is_empty() && self.staging_arenas.is_empty()
        }
    }

    /// Vulkan 1.3 snapshot-staged compute detiler (0 descriptor sets, 96-byte push
    /// constants, bounded lazy 12 x 8 MiB `HOST_COHERENT` snapshot staging pool + `DEVICE_LOCAL`
    /// linear scratch ring).
    pub struct VkGpuDetiler {
        dev: Arc<VulkanDevice>,
        pipeline_layout: vk::PipelineLayout,
        pipeline: vk::Pipeline,
        patterns: Mutex<PatternTablePool>,
        staging: DetileStagingPool,
        scratch: Mutex<DetileScratchPool>,
        scratch_creating_cv: Condvar,
        scratch_has_in_flight: AtomicBool,
        live_vram_bytes: Arc<AtomicU64>,
    }

    // SAFETY: Vulkan pipeline/layout handles are immutable; mutable pools are Mutex-guarded.
    unsafe impl Send for VkGpuDetiler {}
    unsafe impl Sync for VkGpuDetiler {}

    impl Drop for VkGpuDetiler {
        fn drop(&mut self) {
            unsafe {
                self.dev.device.destroy_pipeline(self.pipeline, None);
                self.dev
                    .device
                    .destroy_pipeline_layout(self.pipeline_layout, None);
            }
        }
    }

    impl VkGpuDetiler {
        pub fn new(dev: Arc<VulkanDevice>) -> Option<Self> {
            let patterns = PatternTablePool::new(Arc::clone(&dev))?;
            let words = spv_bytes_to_words(VK_GPU_DETILE_SPV);
            let shader_info = vk::ShaderModuleCreateInfo::default().code(&words);
            let module = unsafe { dev.device.create_shader_module(&shader_info, None) }.ok()?;
            let pc_range = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: std::mem::size_of::<GpuDetilePushConstants>() as u32,
            }];
            let layout_info =
                vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range);
            let pipeline_layout =
                match unsafe { dev.device.create_pipeline_layout(&layout_info, None) } {
                    Ok(l) => l,
                    Err(_) => {
                        unsafe { dev.device.destroy_shader_module(module, None) };
                        return None;
                    }
                };
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let cp_info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(pipeline_layout);
            let pipeline = match unsafe {
                dev.device
                    .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
            } {
                Ok(mut list) => list.pop(),
                Err(_) => None,
            };
            unsafe { dev.device.destroy_shader_module(module, None) };
            let Some(pipeline) = pipeline else {
                unsafe { dev.device.destroy_pipeline_layout(pipeline_layout, None) };
                return None;
            };
            let staging = DetileStagingPool::new(Arc::clone(&dev));
            tracing::info!(
                spv_bytes = VK_GPU_DETILE_SPV.len(),
                min_dim = MIN_GPU_DETILE_DIM,
                staging_arenas = STAGING_ARENAS,
                staging_arena_mb = STAGING_ARENA_BYTES >> 20,
                "[victory-vulkan] initialized snapshot-staged GPU texture detiler (VICTORY_VK_GPU_DETILE=1)"
            );
            Some(Self {
                dev,
                pipeline_layout,
                pipeline,
                patterns: Mutex::new(patterns),
                staging,
                scratch: Mutex::new(DetileScratchPool::new()),
                scratch_creating_cv: Condvar::new(),
                scratch_has_in_flight: AtomicBool::new(false),
                live_vram_bytes: Arc::new(AtomicU64::new(0)),
            })
        }

        /// Returns live device-local VRAM bytes currently held by [`DetileScratchChunk`]s.
        #[inline]
        #[allow(dead_code)]
        pub(crate) fn total_vram_bytes(&self) -> u64 {
            self.live_vram_bytes.load(Ordering::Relaxed)
        }

        pub fn intern_pattern(&self, pat: &[[u16; 3]; 16]) -> Option<u64> {
            let packed = pack_pattern(pat);
            self.patterns.lock().ok()?.intern(packed)
        }

        /// Reserves `bytes` (256-byte aligned) in the bounded 64 MiB snapshot-staging pool,
        /// retiring completed submissions `<= done_seq` first.
        pub fn reserve_staging(
            &self,
            bytes: u64,
            done_seq: u64,
        ) -> Option<(u64, *mut u8, Arc<DetileStagingArena>)> {
            self.staging.reserve_at(bytes, done_seq)
        }

        /// Reserves `bytes` in the `DEVICE_LOCAL` linear detile scratch ring, releasing
        /// `self.scratch` BEFORE calling `device.allocate_memory` so slow `nvidia.ko`
        /// allocations never block `victory-submit` (`recycle`/`track_submitted`) or other
        /// `ahead` workers whose requests fit in existing chunks.
        pub fn alloc_scratch(
            &self,
            bytes: usize,
            done_seq: u64,
        ) -> Option<(Arc<DetileScratchChunk>, u64, u64)> {
            if bytes == 0 || bytes > DetileScratchPool::MAX_SINGLE_BYTES {
                return None;
            }
            let deadline = Instant::now() + CREATING_WAIT_BUDGET;
            let cap = {
                let mut pool = self.scratch.lock().ok()?;
                loop {
                    let hit = pool.try_reserve_existing(bytes, done_seq);
                    if pool.in_flight.is_empty() {
                        self.scratch_has_in_flight.store(false, Ordering::Release);
                    }
                    if let Some(res) = hit {
                        return Some(res);
                    }
                    if pool.creating {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                            return None;
                        };
                        if rem.is_zero() {
                            return None;
                        }
                        let (next_pool, wait_res) = self
                            .scratch_creating_cv
                            .wait_timeout(pool, rem)
                            .unwrap_or_else(|e| e.into_inner());
                        pool = next_pool;
                        if wait_res.timed_out() && pool.creating {
                            return None;
                        }
                        continue;
                    }
                    pool.creating = true;
                    break bytes
                        .next_multiple_of(65_536)
                        .max(DetileScratchPool::CHUNK_BYTES);
                }
            };

            // Panic-safe RAII guard so `creating` is always cleared and waiters notified
            // even if `alloc_device_local_scratch` returns `None` or unwinds.
            struct ScratchCreatingReset<'a>(&'a Mutex<DetileScratchPool>, &'a Condvar);
            impl Drop for ScratchCreatingReset<'_> {
                fn drop(&mut self) {
                    let mut pool = self.0.lock().unwrap_or_else(|e| e.into_inner());
                    pool.creating = false;
                    self.1.notify_all();
                }
            }
            let reset_guard = ScratchCreatingReset(&self.scratch, &self.scratch_creating_cv);

            // ZERO locks held across `vkCreateBuffer` / `vkAllocateMemory`!
            let chunk = alloc_device_local_scratch(
                Arc::clone(&self.dev),
                cap,
                Arc::clone(&self.live_vram_bytes),
            )?;
            let out = Arc::clone(&chunk);
            let bda = out.bda;

            {
                let mut pool = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                if cap <= DetileScratchPool::CHUNK_BYTES {
                    if let Some(old) = pool.active.replace(chunk)
                        && Arc::strong_count(&old) == 1
                        && old.capacity <= DetileScratchPool::CHUNK_BYTES
                        && pool.free.len() < DetileScratchPool::MAX_FREE_CHUNKS
                    {
                        pool.free.push(old);
                    }
                    pool.cursor = bytes;
                }
                pool.creating = false;
                self.scratch_creating_cv.notify_all();
                std::mem::forget(reset_guard);
            }
            Some((out, 0, bda))
        }

        /// Retains all scratch chunks and staging arenas recorded in submission `seq`
        /// until the GPU timeline semaphore reaches `seq` (retiring completed entries
        /// `<= done_seq` immediately).
        pub fn track_submitted(&self, seq: u64, retain: DetileBatchRetain, done_seq: u64) {
            self.staging
                .track_submitted(seq, retain.staging_arenas, done_seq);
            if !retain.scratch_chunks.is_empty()
                || self.scratch_has_in_flight.load(Ordering::Acquire)
            {
                if let Ok(mut pool) = self.scratch.lock() {
                    pool.track_submitted(seq, retain.scratch_chunks, done_seq);
                    self.scratch_has_in_flight
                        .store(!pool.in_flight.is_empty(), Ordering::Release);
                }
            }
        }

        /// Retires completed in-flight staging arenas and scratch chunks `<= done_seq`.
        /// Lock-free when no GPU detile submissions are in flight.
        pub fn recycle(&self, done_seq: u64) {
            if done_seq == 0 {
                return;
            }
            self.staging.recycle(done_seq);
            if self.scratch_has_in_flight.load(Ordering::Acquire)
                && let Ok(mut pool) = self.scratch.lock()
            {
                pool.recycle(done_seq);
                if pool.in_flight.is_empty() {
                    self.scratch_has_in_flight.store(false, Ordering::Release);
                }
            }
        }

        /// Records compute detile dispatches for all `subs` into `cmd` and emits a single
        /// `COMPUTE_SHADER (SHADER_WRITE) -> TRANSFER (TRANSFER_READ)` barrier afterwards.
        pub fn record_dispatches(
            &self,
            cmd: vk::CommandBuffer,
            subs: &[&PreparedDetileSubresource],
            retain: &mut DetileBatchRetain,
            tex_count: u64,
        ) {
            if subs.is_empty() {
                return;
            }
            unsafe {
                self.dev.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline,
                );
            }
            let mut total_bytes = 0u64;
            for sub in subs {
                unsafe {
                    self.dev.device.cmd_push_constants(
                        cmd,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        sub.pc.as_bytes(),
                    );
                    self.dev.device.cmd_dispatch(
                        cmd,
                        sub.groups[0],
                        sub.groups[1],
                        sub.groups[2],
                    );
                }
                if !retain
                    .scratch_chunks
                    .iter()
                    .any(|c| c.buffer == sub.scratch.buffer)
                {
                    retain.scratch_chunks.push(Arc::clone(&sub.scratch));
                }
                if !retain
                    .staging_arenas
                    .iter()
                    .any(|a| Arc::ptr_eq(a, &sub.staging))
                {
                    retain.staging_arenas.push(Arc::clone(&sub.staging));
                }
                total_bytes += sub.dst_bytes as u64;
            }
            let bar = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            let dep = vk::DependencyInfo::default().memory_barriers(&bar);
            unsafe { self.dev.device.cmd_pipeline_barrier2(cmd, &dep) };

            DETILE_TEX_COUNT.fetch_add(tex_count, Ordering::Relaxed);
            DETILE_DISPATCH_COUNT.fetch_add(subs.len() as u64, Ordering::Relaxed);
            DETILE_BYTES.fetch_add(total_bytes, Ordering::Relaxed);
        }
    }
}

#[cfg(all(windows, feature = "vulkan"))]
pub use vk_impl::{
    DetileBatchRetain, DetileScratchChunk, DetileStagingArena, DetileStagingPool,
    PreparedDetileSubresource, VkGpuDetiler,
};

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (Bit-Exact Address & Detile Equivalence vs victory-formats)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use victory_formats::texture::{Desc, Dimension, Layout, PipeConfig, Swizzle};

    use super::*;

    fn desc_2d(
        width: u32,
        height: u32,
        depth: u32,
        mips: u32,
        element_bytes: u32,
        block: u32,
        swizzle: Swizzle,
    ) -> Desc {
        Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth,
            mips,
            element_bytes,
            block,
            samples: 1,
            swizzle,
        }
    }

    #[test]
    fn embedded_spirv_has_valid_magic_and_word_alignment() {
        let words = spv_bytes_to_words(VK_GPU_DETILE_SPV);
        assert!(words.len() >= 16);
        assert_eq!(words[0], 0x0723_0203, "SPIR-V magic number mismatch");
        assert_eq!(std::mem::size_of::<GpuDetilePushConstants>(), 96);
    }

    #[test]
    fn eligibility_gates_large_2d_and_rejects_small_3d_msaa() {
        let mut ok = Layout::new(&desc_2d(256, 256, 1, 9, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        ok.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(is_eligible_layout(&ok));

        // Too small (< 64x64) -> falls back to CPU LUT
        let mut small = Layout::new(&desc_2d(32, 64, 1, 1, 4, 1, Swizzle::SW_64KB_R_X)).unwrap();
        small.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(!is_eligible_layout(&small));

        // 3D texture -> falls back to CPU LUT
        let tex3d = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            width: 64,
            height: 64,
            depth: 16,
            mips: 1,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap();
        assert!(!is_eligible_layout(&tex3d));

        // Unconfigured XOR mode -> not addressable -> falls back to CPU LUT
        let unconf = Layout::new(&desc_2d(128, 128, 1, 1, 8, 4, Swizzle::SW_64KB_R_X)).unwrap();
        assert!(!is_eligible_layout(&unconf));
    }

    #[test]
    fn bit_exact_address_equivalence_all_swizzles_and_bpps_including_sw_64kb_r_x() {
        // Exhaustively verify EVERY element across ALL 5 BPP sizes (1, 2, 4, 8, 16),
        // BOTH consoles (Series S 8p/4pkr and Series X 32p/8pkr), ALL Xbox Scarlett 2D
        // swizzle modes including `SW_64KB_R_X`, standard mips, mip tails, non-POT sizes,
        // and 2D array slices against `victory_formats::texture::Layout::offset`!
        let swizzles = [
            Swizzle::SW_64KB_R_X,
            Swizzle::SW_64KB_S_X,
            Swizzle::SW_64KB_D_X,
            Swizzle::SW_64KB_Z_X,
            Swizzle::SW_64KB_S_T,
            Swizzle::SW_64KB_D_T,
            Swizzle::SW_64KB_S,
            Swizzle::SW_64KB_D,
            Swizzle::SW_4KB_S,
            Swizzle::SW_4KB_D,
            Swizzle::SW_4KB_S_X,
            Swizzle::SW_4KB_D_X,
            Swizzle::SW_256B_S,
            Swizzle::SW_256B_D,
            Swizzle::LINEAR,
        ];
        let formats = [
            (1u32, 1u32),  // R8_UNORM (1 BPP)
            (2, 1),        // R16_FLOAT / R8G8_UNORM (2 BPP)
            (4, 1),        // RGBA8_UNORM / R32_FLOAT (4 BPP)
            (8, 4),        // BC1 / BC4 (8 B/block)
            (8, 1),        // RGBA16F (8 BPP)
            (16, 4),       // BC2 / BC3 / BC5 / BC6H / BC7 (16 B/block)
            (16, 1),       // RGBA32F (16 BPP)
        ];
        let pipes = [PipeConfig::Pipes8Packers4, PipeConfig::Pipes32Packers8];

        for &sw in &swizzles {
            for &(elem_bytes, block) in &formats {
                for &pipe in &pipes {
                    if !sw.xor() && pipe != PipeConfig::Pipes32Packers8 {
                        continue;
                    }
                    // Non-power-of-two + full mip chain (covers macro-tiles + mip tail) + 2 array slices
                    let d = desc_2d(192, 132, 2, 7, elem_bytes, block, sw);
                    let mut layout = Layout::new(&d).unwrap();
                    layout.configure_xor(pipe);
                    assert!(is_eligible_layout(&layout), "expected eligible: {sw:?} {elem_bytes}B");

                    let packed = layout
                        .gpu_detile_pattern()
                        .map(|p| pack_pattern(&p))
                        .unwrap_or([[0; 2]; 16]);
                    let pat_bda = if sw == Swizzle::LINEAR { 0 } else { 0x2000_0000 };

                    for slice in 0..layout.slices {
                        for mip in 0..layout.mips.len() as u32 {
                            let m = &layout.mips[mip as usize];
                            let pitch = linear_row_pitch(m.width, elem_bytes).unwrap();
                            let (pc, _groups) = build_subresource_dispatch(
                                &layout,
                                mip,
                                slice,
                                0x1000_0000,
                                layout.size as u32,
                                0x3000_0000,
                                pat_bda,
                                pitch,
                            )
                            .expect("dispatch params");

                            for y in 0..m.height {
                                for x in 0..m.width {
                                    let expected = layout.offset(mip, x, y, slice).unwrap();
                                    let got = sim_shader_byte_offset(&pc, &packed, x, y);
                                    assert_eq!(
                                        got, expected,
                                        "address mismatch for {sw:?} pipe={pipe:?} bpp={elem_bytes} block={block} slice={slice} mip={mip} ({x},{y})"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn full_buffer_detile_matches_victory_formats_byte_for_byte() {
        // Verify full shader execution (including sub-32-bit 1B/2B packing and multi-word
        // 8B/16B reads) matches `Layout::detile` byte-for-byte on BC1, BC7, RGBA8, R16, R8
        // in `SW_64KB_R_X` (both Series S and Series X) and `SW_64KB_S`!
        let cases = [
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes32Packers8, 128, 128, 2, 5, 16, 4), // BC7
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes8Packers4, 128, 96, 1, 4, 8, 4),   // BC1
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes32Packers8, 96, 80, 2, 5, 4, 1),   // RGBA8
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes32Packers8, 70, 66, 1, 4, 2, 1),   // R16 (odd row!)
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes8Packers4, 73, 65, 1, 4, 1, 1),    // R8 (odd row!)
            (Swizzle::SW_64KB_S, PipeConfig::Pipes32Packers8, 128, 128, 1, 6, 16, 4),  // BC7 _S
            (Swizzle::SW_64KB_D, PipeConfig::Pipes32Packers8, 96, 64, 1, 4, 8, 1),     // RGBA16F _D
            (Swizzle::LINEAR, PipeConfig::Pipes32Packers8, 77, 65, 1, 3, 1, 1),        // LINEAR R8
        ];
        for (sw, pipe, w, h, layers, mips, elem_bytes, block) in cases {
            let mut layout = Layout::new(&desc_2d(w, h, layers, mips, elem_bytes, block, sw)).unwrap();
            layout.configure_xor(pipe);
            let packed = layout
                .gpu_detile_pattern()
                .map(|p| pack_pattern(&p))
                .unwrap_or([[0; 2]; 16]);
            let pat_bda = if sw == Swizzle::LINEAR { 0 } else { 0x2000_0000 };

            // Deterministic pseudo-random tiled memory buffer
            let mut tiled = vec![0u8; layout.size as usize];
            for (i, b) in tiled.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(2654435761) >> 16) ^ i) as u8;
            }

            for slice in 0..layout.slices {
                for mip in 0..layout.mips.len() as u32 {
                    let m = &layout.mips[mip as usize];
                    let pitch = linear_row_pitch(m.width, elem_bytes).unwrap() as usize;
                    let total = pitch * m.height as usize;

                    let mut ref_lin = vec![0u8; total];
                    layout
                        .detile(&tiled, mip, slice, &mut ref_lin, pitch, total)
                        .unwrap();

                    let (pc, _) = build_subresource_dispatch(
                        &layout,
                        mip,
                        slice,
                        0x1000_0000,
                        tiled.len() as u32,
                        0x3000_0000,
                        pat_bda,
                        pitch as u32,
                    )
                    .unwrap();
                    let mut gpu_lin = vec![0u8; total];
                    sim_shader_detile(&pc, &packed, &tiled, &mut gpu_lin);

                    // Compare every active byte of every row
                    let row_bytes = (m.width * elem_bytes) as usize;
                    for y in 0..m.height as usize {
                        let lo = y * pitch;
                        let hi = lo + row_bytes;
                        assert_eq!(
                            &gpu_lin[lo..hi],
                            &ref_lin[lo..hi],
                            "detile byte mismatch for {sw:?} pipe={pipe:?} {w}x{h} bpp={elem_bytes} slice={slice} mip={mip} row={y}"
                        );
                    }
                }
            }
        }
    }

    struct MockBacking {
        bda: u64,
        ptr: *mut u8,
        cap: usize,
    }

    // SAFETY: MockBacking owns its heap allocation exclusively; disjoint slices are written
    // via `StagingPool::reserve_with`.
    unsafe impl Send for MockBacking {}
    unsafe impl Sync for MockBacking {}

    impl Drop for MockBacking {
        fn drop(&mut self) {
            // SAFETY: allocated by `Vec::with_capacity(cap)` -> `into_boxed_slice` -> `Box::into_raw`.
            unsafe {
                let slice = std::ptr::slice_from_raw_parts_mut(self.ptr, self.cap);
                drop(Box::from_raw(slice));
            }
        }
    }

    impl StagingBacking for MockBacking {
        fn bda(&self) -> u64 {
            self.bda
        }

        fn mapped_ptr(&self) -> *mut u8 {
            self.ptr
        }

        fn capacity(&self) -> u64 {
            self.cap as u64
        }
    }

    fn make_mock_arena(next_id: &AtomicU64, cap: u64) -> Option<MockBacking> {
        let id = next_id.fetch_add(1, Ordering::Relaxed);
        let boxed = vec![0u8; cap as usize].into_boxed_slice();
        let ptr = Box::into_raw(boxed).cast::<u8>();
        Some(MockBacking {
            bda: 0x1000_0000_0000 + id * 0x0100_0000,
            ptr,
            cap: cap as usize,
        })
    }

    #[test]
    fn staging_pool_reservation_and_256b_alignment() {
        let pool = StagingPool::<MockBacking>::new();
        let next_id = AtomicU64::new(0);
        let mk = |cap| make_mock_arena(&next_id, cap);

        // Zero and > 8 MiB requests cleanly return `None` without allocating an arena.
        assert!(pool.reserve_with(0, 0, mk).is_none());
        assert!(pool.reserve_with(STAGING_ARENA_BYTES + 1, 0, mk).is_none());
        assert!(pool.reserve_with(u64::MAX, 0, mk).is_none());
        assert_eq!(pool.arena_count(), 0);

        // Unaligned sizes are rounded up to 256-byte boundaries and yield disjoint ranges.
        let (bda0, ptr0, a0) = pool.reserve_with(1, 0, mk).expect("1B");
        assert_eq!(bda0 % STAGING_ALIGN, 0);
        assert_eq!(a0.used(), 256);

        let (bda1, ptr1, a1) = pool.reserve_with(255, 0, mk).expect("255B");
        assert!(Arc::ptr_eq(&a0, &a1));
        assert_eq!(bda1 - bda0, 256);
        assert_eq!(unsafe { ptr1.offset_from(ptr0) }, 256);
        assert_eq!(a0.used(), 512);

        let (bda2, ptr2, a2) = pool.reserve_with(257, 0, mk).expect("257B");
        assert!(Arc::ptr_eq(&a0, &a2));
        assert_eq!(bda2 - bda1, 256);
        assert_eq!(unsafe { ptr2.offset_from(ptr1) }, 256);
        assert_eq!(a0.used(), 1024);

        let (bda3, _ptr3, a3) = pool.reserve_with(4096, 0, mk).expect("4096B");
        assert!(Arc::ptr_eq(&a0, &a3));
        assert_eq!(bda3 - bda2, 512);
        assert_eq!(a0.used(), 5120);
        assert_eq!(pool.arena_count(), 1);

        // Exact 8 MiB reservation fits cleanly in a fresh arena (Arena 1).
        let (bda_full, _ptr_full, a_full) =
            pool.reserve_with(STAGING_ARENA_BYTES, 0, mk).expect("8 MiB exact");
        assert!(!Arc::ptr_eq(&a0, &a_full));
        assert_eq!(bda_full, a_full.bda());
        assert_eq!(a_full.used(), STAGING_ARENA_BYTES);
        assert_eq!(pool.arena_count(), 2);

        drop((a0, a1, a2, a3, a_full));
    }

    #[test]
    fn staging_pool_twelve_arena_overflow_and_strong_count_reuse() {
        assert_eq!(STAGING_ARENAS, 12);
        let pool = StagingPool::<MockBacking>::new();
        let next_id = AtomicU64::new(0);
        let mk = |cap| make_mock_arena(&next_id, cap);
        let half = STAGING_ARENA_BYTES / 2; // 4 MiB

        // Lazy creation: starts at 0 arenas, grows 1 arena at a time on demand.
        assert_eq!(pool.arena_count(), 0);

        // Fill Arena 0 with two 4 MiB reservations.
        let (b0, _, hold0_a) = pool.reserve_with(half, 0, mk).unwrap();
        let (b1, _, hold0_b) = pool.reserve_with(half, 0, mk).unwrap();
        assert!(Arc::ptr_eq(&hold0_a, &hold0_b));
        assert_eq!(b0, hold0_a.bda());
        assert_eq!(b1, hold0_a.bda() + half);
        assert_eq!(pool.arena_count(), 1);

        // Fill Arenas 1..=6 (each 8 MiB) plus first 4 MiB of Arena 7 (total 8 arenas).
        let mut full_holds = Vec::new();
        for idx in 1..(STAGING_ARENAS - 1) {
            let (_, _, hold_full) = pool.reserve_with(STAGING_ARENA_BYTES, 0, mk).unwrap();
            full_holds.push(hold_full);
            assert_eq!(pool.arena_count(), idx + 1);
        }
        let (b_last_a, _, hold_last_a) = pool.reserve_with(half, 0, mk).unwrap();
        assert!(!Arc::ptr_eq(&hold0_a, &hold_last_a));
        assert_eq!(b_last_a, hold_last_a.bda());
        assert_eq!(pool.arena_count(), STAGING_ARENAS);

        // 5 MiB cannot fit in remaining 4 MiB of Arena 7 and cap is 8 arenas -> None (CPU fallback).
        assert!(pool.reserve_with(half + 256, 0, mk).is_none());
        assert_eq!(pool.arena_count(), STAGING_ARENAS);

        // Fill the remaining 4 MiB of Arena 7 -> all 8 arenas (64 MiB) now 100% full.
        let (b_last_b, _, hold_last_b) = pool.reserve_with(half, 0, mk).unwrap();
        assert!(Arc::ptr_eq(&hold_last_a, &hold_last_b));
        assert_eq!(b_last_b, hold_last_a.bda() + half);

        // Any further request cleanly returns `None` without allocating a 9th arena.
        assert!(pool.reserve_with(256, 0, mk).is_none());
        assert_eq!(pool.arena_count(), STAGING_ARENAS);

        // Dropping only one of two holds on Arena 0 leaves strong_count == 2 -> still full!
        drop(hold0_a);
        assert!(pool.reserve_with(256, 0, mk).is_none());

        // Dropping the last external hold on Arena 0 restores strong_count == 1 -> resets offset to 0!
        let arena0_bda = hold0_b.bda();
        drop(hold0_b);
        let (reused_bda, _, hold0_reused) = pool.reserve_with(STAGING_ARENA_BYTES, 0, mk).unwrap();
        assert_eq!(reused_bda, arena0_bda, "idle arena must reset to offset 0");
        assert_eq!(hold0_reused.used(), STAGING_ARENA_BYTES);
        assert_eq!(pool.arena_count(), STAGING_ARENAS);
        assert_eq!(
            next_id.load(Ordering::Relaxed),
            STAGING_ARENAS as u64,
            "must never allocate > STAGING_ARENAS arenas"
        );

        drop((full_holds, hold_last_a, hold_last_b, hold0_reused));
    }

    #[test]
    fn staging_pool_in_flight_seq_retirement_and_sync_reuse() {
        let pool = StagingPool::<MockBacking>::new();
        let next_id = AtomicU64::new(0);
        let mk = |cap| make_mock_arena(&next_id, cap);

        // Reserve all `STAGING_ARENAS` full 8 MiB arenas and submit them at seq 10, 20, ..., 10*N.
        let mut bdas = Vec::with_capacity(STAGING_ARENAS);
        for i in 0..STAGING_ARENAS {
            let (bda, _, arena) = pool.reserve_with(STAGING_ARENA_BYTES, 0, mk).unwrap();
            bdas.push(bda);
            pool.track_submitted(((i + 1) * 10) as u64, vec![arena], 0);
        }
        assert_eq!(pool.arena_count(), STAGING_ARENAS);
        assert_eq!(pool.in_flight_count(), STAGING_ARENAS);

        // While done_seq < 10, all arenas stay pinned -> overflow returns None.
        assert!(pool.reserve_with(256, 9, mk).is_none());

        // Once GPU reaches seq 10, Arena 0 retires automatically inside `reserve_with`!
        let (reused_bda0, _, a0_again) = pool.reserve_with(4096, 10, mk).unwrap();
        assert_eq!(reused_bda0, bdas[0]);
        assert_eq!(pool.in_flight_count(), STAGING_ARENAS - 1);

        // Synchronous submit (`seq <= done_seq`) releases immediately without pinning.
        pool.track_submitted(15, vec![a0_again], 15);
        assert_eq!(pool.in_flight_count(), STAGING_ARENAS - 1);
        let (sync_reused, _, a0_sync) = pool.reserve_with(STAGING_ARENA_BYTES, 15, mk).unwrap();
        assert_eq!(sync_reused, bdas[0]);

        // Partial `recycle(completed_seq)` retires only arenas with `seq <= 40` (seqs 20, 30, 40).
        pool.recycle(40);
        assert_eq!(pool.in_flight_count(), STAGING_ARENAS - 4);
        let (reused_bda1, _, a1_again) = pool.reserve_with(STAGING_ARENA_BYTES, 40, mk).unwrap();
        assert_eq!(reused_bda1, bdas[1]);

        // Full `recycle(STAGING_ARENAS * 10)` retires all remaining arenas.
        pool.recycle((STAGING_ARENAS * 10) as u64);
        assert_eq!(pool.in_flight_count(), 0);
        assert_eq!(
            next_id.load(Ordering::Relaxed),
            STAGING_ARENAS as u64,
            "recycling must reuse existing arenas without allocating past STAGING_ARENAS"
        );

        drop((a0_sync, a1_again));
    }

    #[test]
    fn staging_pool_concurrent_threads_disjoint_and_nonblocking_create() {
        use std::sync::Barrier;

        let pool = Arc::new(StagingPool::<MockBacking>::new());
        let next_id = Arc::new(AtomicU64::new(0));

        // 1a. Bounded `creating` Condvar wait: when thread A finishes creating quickly,
        //     thread B wakes and reuses the newly created arena (no spurious None fallback).
        let fast_pool = Arc::new(StagingPool::<MockBacking>::new());
        let fast_id = Arc::new(AtomicU64::new(0));
        let fast_enter = Arc::new(Barrier::new(2));
        let fp_a = Arc::clone(&fast_pool);
        let fid_a = Arc::clone(&fast_id);
        let fe_a = Arc::clone(&fast_enter);
        let t_fast = std::thread::spawn(move || {
            fp_a.reserve_with(4096, 0, |cap| {
                fe_a.wait();
                std::thread::sleep(Duration::from_millis(1));
                make_mock_arena(&fid_a, cap)
            })
            .map(|(bda, _ptr, arena)| (bda, arena))
        });
        fast_enter.wait();
        let (bda_b, _ptr_b, hold_b) = fast_pool
            .reserve_with(4096, 0, |cap| make_mock_arena(&fast_id, cap))
            .expect("waiter must wake and reuse newly created arena");
        let (bda_a, hold_a) = t_fast.join().unwrap().expect("creator must succeed");
        assert!(Arc::ptr_eq(&hold_a, &hold_b), "waiter must share creator's arena");
        assert_eq!(bda_b, bda_a + 4096);
        assert_eq!(fast_pool.arena_count(), 1);
        drop((hold_a, hold_b));

        // 1b. Bounded timeout: if creator stalls longer than CREATING_WAIT_BUDGET, thread B
        //     returns `None` cleanly instead of blocking indefinitely.
        let enter_make = Arc::new(Barrier::new(2));
        let release_make = Arc::new(Barrier::new(2));
        let p_a = Arc::clone(&pool);
        let id_a = Arc::clone(&next_id);
        let enter_a = Arc::clone(&enter_make);
        let release_a = Arc::clone(&release_make);
        let t_a = std::thread::spawn(move || {
            p_a.reserve_with(4096, 0, |cap| {
                enter_a.wait();
                release_a.wait();
                make_mock_arena(&id_a, cap)
            })
            .map(|(bda, _ptr, arena)| (bda, arena))
        });
        enter_make.wait();
        assert!(
            pool.reserve_with(4096, 0, |cap| make_mock_arena(&next_id, cap))
                .is_none(),
            "concurrent reservation must time out cleanly if creator exceeds 5 ms budget"
        );
        release_make.wait();
        let (_, first_hold) = t_a.join().unwrap().expect("creator must succeed");
        drop(first_hold);

        // 1c. RAII drop guard on creator failure: `make` returning `None` resets `creating`
        //     and notifies waiters so the next reservation succeeds cleanly.
        let err_pool = Arc::new(StagingPool::<MockBacking>::new());
        let err_id = Arc::new(AtomicU64::new(0));
        let err_enter = Arc::new(Barrier::new(2));
        let ep_a = Arc::clone(&err_pool);
        let ee_a = Arc::clone(&err_enter);
        let t_err = std::thread::spawn(move || {
            ep_a.reserve_with(4096, 0, |_| {
                ee_a.wait();
                std::thread::sleep(Duration::from_millis(1));
                None
            })
            .is_some()
        });
        err_enter.wait();
        let (_, _, ok_after_err) = err_pool
            .reserve_with(4096, 0, |cap| make_mock_arena(&err_id, cap))
            .expect("waiter must wake and allocate after failed creator clears creating");
        assert!(!t_err.join().unwrap());
        drop(ok_after_err);

        // 2. Concurrent multi-thread reservation stress test: 8 threads hammer the pool,
        //    write unique thread patterns into their reserved slices, verify no corruption,
        //    and assert total arenas never exceed `STAGING_ARENAS` (8).
        std::thread::scope(|s| {
            for tid in 0..8u8 {
                let pool = Arc::clone(&pool);
                let next_id = Arc::clone(&next_id);
                s.spawn(move || {
                    for iter in 0..128u32 {
                        let req = 256 + ((iter as u64 * 173 + u64::from(tid) * 53) % 65_536);
                        if let Some((bda, ptr, arena)) =
                            pool.reserve_with(req, 0, |cap| make_mock_arena(&next_id, cap))
                        {
                            assert_eq!(bda % STAGING_ALIGN, 0);
                            let pat = tid.wrapping_mul(31).wrapping_add(iter as u8);
                            // SAFETY: `ptr` owns `req` exclusive bytes while `arena` is held.
                            unsafe {
                                std::ptr::write_bytes(ptr, pat, req as usize);
                                let slice = std::slice::from_raw_parts(ptr, req as usize);
                                assert!(
                                    slice.iter().all(|&b| b == pat),
                                    "overlapping reservation detected on thread {tid} iter {iter}"
                                );
                            }
                            drop(arena);
                        }
                    }
                });
            }
        });
        assert!(pool.arena_count() <= STAGING_ARENAS);
        assert!(next_id.load(Ordering::Relaxed) <= STAGING_ARENAS as u64);
    }

    #[test]
    fn staged_subresource_offset_math_bit_exact_all_swizzles_mips_tails_and_arrays() {
        // Verify that copying ONLY `[slice_mip_offset .. slice_mip_offset + byte_len)`
        // from `subresource_tiled_range` into an isolated staging buffer and dispatching
        // `build_staged_subresource_dispatch` (`slice_mip_offset = 0`, `src_limit = byte_len`,
        // `slice_z = slice`) produces bit-exact matches vs `Layout::detile` across ALL
        // swizzles, BPP sizes, pipe configs, standard mips, mip tails, and 2D arrays/cubemaps!
        let cases = [
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes32Packers8, 192, 132, 2, 7, 16, 4), // BC7 array + tail
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes8Packers4, 128, 128, 6, 7, 16, 4),  // BC7 cubemap + tail
            (Swizzle::SW_64KB_R_X, PipeConfig::Pipes8Packers4, 128, 96, 2, 6, 8, 4),    // BC1 array + tail
            (Swizzle::SW_64KB_S_X, PipeConfig::Pipes32Packers8, 96, 80, 2, 6, 4, 1),    // RGBA8 _S_X + tail
            (Swizzle::SW_64KB_D_X, PipeConfig::Pipes32Packers8, 70, 66, 2, 6, 2, 1),    // R16 odd + tail
            (Swizzle::SW_64KB_Z_X, PipeConfig::Pipes8Packers4, 73, 65, 2, 6, 1, 1),     // R8 odd + tail
            (Swizzle::SW_4KB_S_X, PipeConfig::Pipes32Packers8, 96, 72, 2, 5, 8, 1),     // 4KB XOR + tail
            (Swizzle::SW_64KB_S, PipeConfig::Pipes32Packers8, 128, 128, 2, 7, 16, 4),   // BC7 _S + tail
            (Swizzle::SW_256B_D, PipeConfig::Pipes32Packers8, 80, 64, 2, 4, 4, 1),      // 256B no tail
            (Swizzle::LINEAR, PipeConfig::Pipes32Packers8, 77, 65, 2, 4, 1, 1),         // LINEAR array
        ];
        for (sw, pipe, w, h, layers, mips, elem_bytes, block) in cases {
            let mut layout =
                Layout::new(&desc_2d(w, h, layers, mips, elem_bytes, block, sw)).unwrap();
            layout.configure_xor(pipe);
            let packed = layout
                .gpu_detile_pattern()
                .map(|p| pack_pattern(&p))
                .unwrap_or([[0; 2]; 16]);
            let pat_bda = if sw == Swizzle::LINEAR { 0 } else { 0x2000_0000 };

            let mut tiled = vec![0u8; layout.size as usize];
            for (i, b) in tiled.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(2654435761) >> 16) ^ i) as u8;
            }

            for slice in 0..layout.slices {
                for mip in 0..layout.mips.len() as u32 {
                    let (src_off, src_len) = subresource_tiled_range(&layout, mip, slice)
                        .expect("subresource_tiled_range");
                    assert!(
                        src_off + src_len <= layout.size,
                        "range exceeds layout.size for {sw:?} slice={slice} mip={mip}"
                    );
                    // Copy ONLY the isolated subresource slice (simulating `safecopy` into
                    // `DetileStagingArena` — zero bytes from before `src_off` or after!).
                    let staged = &tiled[src_off as usize..(src_off + src_len) as usize];

                    let m = &layout.mips[mip as usize];
                    let pitch = linear_row_pitch(m.width, elem_bytes).unwrap() as usize;
                    let total = pitch * m.height as usize;

                    let mut ref_lin = vec![0u8; total];
                    layout
                        .detile(&tiled, mip, slice, &mut ref_lin, pitch, total)
                        .unwrap();

                    let (pc, _) = build_staged_subresource_dispatch(
                        &layout,
                        mip,
                        slice,
                        0x5000_0000,
                        src_len as u32,
                        0x3000_0000,
                        pat_bda,
                        pitch as u32,
                    )
                    .expect("staged dispatch");
                    assert_eq!(pc.slice_mip_offset, 0);
                    assert_eq!(pc.src_limit, src_len as u32);
                    assert_eq!(pc.slice_z, slice);

                    let mut gpu_lin = vec![0u8; total];
                    sim_shader_detile(&pc, &packed, staged, &mut gpu_lin);

                    let row_bytes = (m.width * elem_bytes) as usize;
                    for y in 0..m.height as usize {
                        let lo = y * pitch;
                        let hi = lo + row_bytes;
                        assert_eq!(
                            &gpu_lin[lo..hi],
                            &ref_lin[lo..hi],
                            "staged detile mismatch for {sw:?} pipe={pipe:?} {w}x{h} bpp={elem_bytes} slice={slice} mip={mip} tail={:?} row={y}",
                            m.tail
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn can_fit_in_staging_pool_caps_oversized_textures() {
        // 2048x2048 BC7 full mip chain: mip 0 = 4 MiB <= 8 MiB, total ~5.33 MiB <= 32 MiB -> fits.
        let mut ok_2k =
            Layout::new(&desc_2d(2048, 2048, 1, 12, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        ok_2k.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(can_fit_in_staging_pool(&ok_2k));

        // 1024x1024 BC7 6-slice cubemap: mip 0 = 1 MiB, total ~8 MiB <= 32 MiB -> fits.
        let mut ok_cube =
            Layout::new(&desc_2d(1024, 1024, 6, 11, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        ok_cube.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(can_fit_in_staging_pool(&ok_cube));

        // 2048x2048 BC7 4-slice array: ~21.3 MiB <= 32 MiB total cap (4 x 8 MiB) -> fits!
        let mut ok_array4 =
            Layout::new(&desc_2d(2048, 2048, 4, 12, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        ok_array4.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(can_fit_in_staging_pool(&ok_array4));

        // 2048x2048 BC7 8-slice array: ~42.7 MiB <= 64 MiB total cap (8 x 8 MiB) -> fits!
        let mut ok_array8 =
            Layout::new(&desc_2d(2048, 2048, 8, 12, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        ok_array8.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(can_fit_in_staging_pool(&ok_array8));

        // 4096x4096 BC7: mip 0 = 16 MiB > 8 MiB arena -> rejects cleanly for CPU fallback.
        let mut too_big_mip =
            Layout::new(&desc_2d(4096, 4096, 1, 13, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        too_big_mip.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(!can_fit_in_staging_pool(&too_big_mip));

        // 2048x2048 BC7 13-slice array: ~69.3 MiB <= 96 MiB total cap (12 x 8 MiB) -> fits!
        let mut ok_array13 =
            Layout::new(&desc_2d(2048, 2048, 13, 12, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        ok_array13.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(can_fit_in_staging_pool(&ok_array13));

        // 2048x2048 BC7 19-slice array: ~101.3 MiB > 96 MiB total cap -> rejects cleanly.
        let mut too_big_array =
            Layout::new(&desc_2d(2048, 2048, 19, 12, 16, 4, Swizzle::SW_64KB_R_X)).unwrap();
        too_big_array.configure_xor(PipeConfig::Pipes32Packers8);
        assert!(!can_fit_in_staging_pool(&too_big_array));
    }
}
