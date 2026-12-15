//! Zero-shader, zero-VRAM native Vulkan HUD compositor (`F1` Settings Menu,
//! Top `FPS` Line, `F3` Stats Panel, `F2` Performance Advisor, Startup `Notice`,
//! and `StageTimes`).
//!
//! All 5 overlay subsystems render opaque white-on-black pixel boxes on the CPU
//! into lazily-allocated 4-slot rings of persistently mapped `HOST_VISIBLE |
//! HOST_COHERENT` staging buffers (`TRANSFER_SRC`, 0 bytes VRAM) and blit onto
//! the swapchain image via `vkCmdCopyBufferToImage` right before `PRESENT_SRC_KHR`
//! (and before `VICTORY_VK_SNAPSHOT` readback so screenshots capture the HUD).
//!
//! - 0 shaders, 0 pipelines, 0 descriptor sets, 0 `vk-spv-cache/` entries.
//! - Non-dirty frames do 0 CPU painting and 0 memcpy (reuse frozen active slot).
//! - When all layers are hidden (`VICTORY_FPS_LINE=0` and `F1`/`F2`/`F3` closed),
//!   emits 0 extra barriers and 0 copy commands (`0.000 ms` overhead).
//! - All 4 swapchain finish sites (`gen[0]`, `gen[1]` 3x, `real[N]`, fallback clear)
//!   blit from the same frozen slot, guaranteeing 0 flicker under MVFG 2x/3x.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use victory_vulkan::{CommandRecorder, VulkanDevice, vk};

use crate::host::stage_times::{
    Advisor, HudPaint, Menu, Notice, Panel, Readout, colours_vk, line_passed, process_memory,
    publish_vk_hud_metrics, set_vk_hud_last_record_us,
};

/// 4-slot staging ring per layer covers 2 pipelined frames + MVFG 2x/3x overlap
/// with zero WAR/RAW hazards and zero CPU stalls.
const HUD_RING_SLOTS: usize = 4;

/// Rolling window for live FPS / MVFG output FPS / timing metrics (2 Hz).
const METER_WINDOW: Duration = Duration::from_millis(500);
/// Rolling window for DirectStorage loading lines and `METER_DRAWS` (1 Hz).
const LOADING_WINDOW: Duration = Duration::from_secs(1);

const MVFG_STATE_OFF: u8 = 0;
const MVFG_STATE_OFA: u8 = 1;
const MVFG_STATE_CMP: u8 = 2;
const MVFG_STATE_BYPASS: u8 = 3;

/// Rolling native + MVFG output frame-rate meter for native Vulkan presents.
pub(crate) struct VkFrameMeter {
    since: Instant,
    loading_since: Instant,
    last: Instant,
    seen_present: bool,
    frames: u32,
    loading_frames: u32,
    worst_ms: f64,
    prev_snap: Option<crate::vulkan_bridge::VkHudTelemetrySnapshot>,
    prev_draws_loading: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MeterWindowMetrics {
    native_fps_tenths: u32,
    out_fps_tenths: u32,
    mvfg_state: u8,
    rec_ms_tenths: u32,
    wsync_ms_tenths: u32,
    wait_ms_tenths: u32,
}

impl VkFrameMeter {
    pub(crate) fn new() -> Self {
        let now = Instant::now();
        Self {
            since: now,
            loading_since: now,
            last: now,
            seen_present: false,
            frames: 0,
            loading_frames: 0,
            worst_ms: 0.0,
            prev_snap: None,
            prev_draws_loading: 0,
        }
    }

    /// Computes window FPS, MVFG output FPS, MVFG backend kind, and per-frame timings
    /// from monotonic telemetry deltas. Pure function for deterministic unit testing.
    fn compute_window_metrics(
        frames: u32,
        secs: f64,
        before: Option<&crate::vulkan_bridge::VkHudTelemetrySnapshot>,
        now: Option<&crate::vulkan_bridge::VkHudTelemetrySnapshot>,
    ) -> MeterWindowMetrics {
        let secs = secs.max(1e-6);
        let f = f64::from(frames.max(1));
        let native_fps = f / secs;
        let native_fps_tenths = (native_fps * 10.0).round().clamp(0.0, 99_999.0) as u32;
        let Some(curr) = now else {
            return MeterWindowMetrics {
                native_fps_tenths,
                out_fps_tenths: native_fps_tenths,
                mvfg_state: MVFG_STATE_OFF,
                rec_ms_tenths: 0,
                wsync_ms_tenths: 0,
                wait_ms_tenths: 0,
            };
        };
        let prev = before.unwrap_or(curr);
        let d_gen = curr.mvfg.generated_frames.saturating_sub(prev.mvfg.generated_frames);
        let d_ofa = curr.mvfg.ofa_frames.saturating_sub(prev.mvfg.ofa_frames);
        let d_bypass = curr.mvfg.bypass_frames.saturating_sub(prev.mvfg.bypass_frames);
        let out_fps = (f + d_gen as f64) / secs;
        let out_fps_tenths = (out_fps * 10.0).round().clamp(0.0, 99_999.0) as u32;
        let mvfg_state = match curr.mvfg.mode {
            crate::vk_mvfg::MvfgMode::Off => MVFG_STATE_OFF,
            _ => {
                if curr.mvfg.gate_active || (d_gen == 0 && d_bypass > 0) {
                    MVFG_STATE_BYPASS
                } else if d_ofa > 0 || (d_gen == 0 && curr.mvfg.ofa_frames > 0) {
                    MVFG_STATE_OFA
                } else {
                    MVFG_STATE_CMP
                }
            }
        };
        let tenths_ms = |a: u64, b: u64| {
            let ms = a.saturating_sub(b) as f64 / 1e3 / f;
            (ms * 10.0).round().clamp(0.0, 99_999.0) as u32
        };
        MeterWindowMetrics {
            native_fps_tenths,
            out_fps_tenths,
            mvfg_state,
            rec_ms_tenths: tenths_ms(curr.rec_us, prev.rec_us),
            wsync_ms_tenths: tenths_ms(curr.watch_sync_us, prev.watch_sync_us),
            wait_ms_tenths: tenths_ms(curr.wait_us, prev.wait_us),
        }
    }

    /// Ticks once per real native Vulkan frame. Returns `true` when the 1 s loading/meter
    /// boundary crossed (matching D3D12's `Meter::frame` boundary for `Panel::frame`).
    pub(crate) fn tick(&mut self) -> bool {
        let now = Instant::now();
        if self.seen_present {
            let dt_ms = now.saturating_duration_since(self.last).as_secs_f64() * 1e3;
            self.worst_ms = self.worst_ms.max(dt_ms);
        }
        self.seen_present = true;
        self.last = now;
        self.frames = self.frames.saturating_add(1);
        self.loading_frames = self.loading_frames.saturating_add(1);

        let snap = crate::vulkan_bridge::hud_telemetry_snapshot();
        if self.prev_snap.is_none() {
            self.prev_snap = snap;
            if let Some(s) = snap {
                self.prev_draws_loading = s.draws;
            }
        }

        let elapsed = now.saturating_duration_since(self.since);
        if elapsed >= METER_WINDOW && self.frames > 0 {
            let metrics = Self::compute_window_metrics(
                self.frames,
                elapsed.as_secs_f64(),
                self.prev_snap.as_ref(),
                snap.as_ref(),
            );
            crate::host::METER_FPS_TENTHS.store(metrics.native_fps_tenths, Ordering::Relaxed);
            let (_, private_ram) = process_memory();
            let ram_tenths_gb = ((private_ram as f64 / (1u64 << 30) as f64) * 10.0)
                .round()
                .clamp(0.0, 99_999.0) as u32;
            publish_vk_hud_metrics(
                metrics.out_fps_tenths,
                metrics.mvfg_state,
                metrics.rec_ms_tenths,
                metrics.wsync_ms_tenths,
                metrics.wait_ms_tenths,
                ram_tenths_gb,
            );
            self.prev_snap = snap;
            self.since = now;
            self.frames = 0;
            self.worst_ms = 0.0;
        }

        let l_elapsed = now.saturating_duration_since(self.loading_since);
        if l_elapsed >= LOADING_WINDOW && self.loading_frames > 0 {
            crate::loading::sample(l_elapsed.as_secs_f64());
            let draws_now = snap.map_or_else(crate::draw::drawn, |s| s.draws.max(crate::draw::drawn()));
            let d_draws = draws_now.saturating_sub(self.prev_draws_loading);
            let per_frame = (d_draws as f64 / f64::from(self.loading_frames)).round() as u32;
            crate::METER_DRAWS.store(per_frame, Ordering::Relaxed);
            // Only latch `WORLD_SINCE` once actual per-frame draws reach the 500-draw world
            // threshold (avoids tripping on cumulative boot draws while on the title screen).
            if per_frame >= 500 {
                crate::world_frame(0);
                crate::world_frame(u64::from(per_frame));
            }
            self.prev_draws_loading = draws_now;
            line_passed();
            self.loading_since = now;
            self.loading_frames = 0;
            return true;
        }
        false
    }
}

/// Persistently mapped `HOST_VISIBLE | HOST_COHERENT` `TRANSFER_SRC` buffer (0 bytes VRAM).
struct HudStagingBuffer {
    dev: Arc<VulkanDevice>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    capacity: usize,
}

// SAFETY: Owned exclusively by `VkHud` inside `RingState` (single-threaded access on
// `victory-vk-rec` or under `st.cmd_ring` mutex); GPU reads are ordered by timeline seq.
unsafe impl Send for HudStagingBuffer {}

impl HudStagingBuffer {
    fn new(dev: Arc<VulkanDevice>, capacity: usize) -> Option<Self> {
        let capacity = capacity.max(4096).next_multiple_of(4096);
        let buf_info = vk::BufferCreateInfo::default()
            .size(capacity as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid device and create info.
        let buffer = unsafe { dev.device.create_buffer(&buf_info, None) }.ok()?;
        // SAFETY: `buffer` is valid and owned by `dev`.
        let req = unsafe { dev.device.get_buffer_memory_requirements(buffer) };
        let Some(mem_type) = dev
            .find_host_visible_cached_coherent_memory_type(req.memory_type_bits)
            .or_else(|| dev.find_host_visible_coherent_memory_type(req.memory_type_bits))
        else {
            // SAFETY: clean up orphaned buffer on memory-type lookup failure.
            unsafe { dev.device.destroy_buffer(buffer, None) };
            return None;
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: valid allocation info on host-visible coherent memory type.
        let memory = match unsafe { dev.device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(_) => {
                // SAFETY: destroy buffer on allocation failure.
                unsafe { dev.device.destroy_buffer(buffer, None) };
                return None;
            }
        };
        // SAFETY: `buffer` and `memory` were just created with matching requirements.
        if unsafe { dev.device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            unsafe {
                dev.device.destroy_buffer(buffer, None);
                dev.device.free_memory(memory, None);
            }
            return None;
        }
        // SAFETY: `memory` is `HOST_VISIBLE | HOST_COHERENT` with size >= `capacity`.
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
        Some(Self {
            dev,
            buffer,
            memory,
            mapped,
            capacity,
        })
    }
}

impl Drop for HudStagingBuffer {
    fn drop(&mut self) {
        // SAFETY: retired buffers wait for `completed_seq >= seq`; live ring slots drop
        // inside `RingState` strictly after `CommandRing::drop` runs `device_wait_idle()`.
        unsafe {
            self.dev.device.unmap_memory(self.memory);
            self.dev.device.destroy_buffer(self.buffer, None);
            self.dev.device.free_memory(self.memory, None);
        }
    }
}

struct HudSlot {
    buf: Option<HudStagingBuffer>,
    last_seq: u64,
    src_w: u32,
    src_h: u32,
}

impl HudSlot {
    fn empty() -> Self {
        Self {
            buf: None,
            last_seq: 0,
            src_w: 0,
            src_h: 0,
        }
    }
}

/// 4-slot lazy staging ring for one HUD layer.
struct VkHudLayerRing {
    slots: [HudSlot; HUD_RING_SLOTS],
    active: usize,
    has_active: bool,
    visible: bool,
    dst_x: u32,
    dst_y: u32,
    last_fmt: vk::Format,
    last_scale: u32,
    last_tag: u64,
    retired: Vec<(u64, HudStagingBuffer)>,
}

/// Pure slot-selection helper for a 4-slot ring (unit-tested independently of Vulkan).
fn pick_next_idle_slot(
    active: usize,
    has_active: bool,
    slot_seqs: &[u64; HUD_RING_SLOTS],
    completed_seq: u64,
) -> Option<usize> {
    let candidate = if has_active {
        (active + 1) % HUD_RING_SLOTS
    } else {
        0
    };
    (slot_seqs[candidate] <= completed_seq).then_some(candidate)
}

impl VkHudLayerRing {
    fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| HudSlot::empty()),
            active: 0,
            has_active: false,
            visible: false,
            dst_x: 0,
            dst_y: 0,
            last_fmt: vk::Format::UNDEFINED,
            last_scale: 0,
            last_tag: 0,
            retired: Vec::new(),
        }
    }

    fn drain_retired(&mut self, completed_seq: u64) {
        self.retired.retain(|(seq, _)| *seq > completed_seq);
    }

    fn hide(&mut self) {
        self.visible = false;
    }

    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        dev: &Arc<VulkanDevice>,
        completed_seq: u64,
        format: vk::Format,
        scale: u32,
        paint: HudPaint,
        scratch: &mut Vec<u8>,
        paint_fn: impl FnOnce(&mut Vec<u8>),
    ) {
        let same_surface = self.has_active
            && self.last_fmt == format
            && self.last_scale == scale
            && self.last_tag == paint.tag
            && self.slots[self.active].src_w == paint.w
            && self.slots[self.active].src_h == paint.h;
        if !paint.dirty && same_surface {
            self.dst_x = paint.x;
            self.dst_y = paint.y;
            self.visible = true;
            return;
        }
        let seqs = std::array::from_fn(|i| self.slots[i].last_seq);
        let Some(next) = pick_next_idle_slot(self.active, self.has_active, &seqs, completed_seq)
        else {
            // All candidate slots are still in flight: skip repainting for 1 frame instead
            // of stalling; keep showing the previous slot at its previous position if its
            // format still matches.
            self.visible = self.has_active && self.last_fmt == format;
            return;
        };
        let Some(bytes) = (paint.w as usize)
            .checked_mul(paint.h as usize)
            .and_then(|n| n.checked_mul(paint.bpp))
        else {
            self.visible = false;
            return;
        };
        if bytes == 0 {
            self.visible = false;
            return;
        }
        let need_alloc = self.slots[next]
            .buf
            .as_ref()
            .is_none_or(|b| b.capacity < bytes);
        if need_alloc {
            let old_seq = self.slots[next].last_seq;
            if let Some(old) = self.slots[next].buf.take()
                && old_seq > completed_seq
            {
                self.retired.push((old_seq, old));
            }
            let Some(new_buf) = HudStagingBuffer::new(Arc::clone(dev), bytes) else {
                self.visible = self.has_active && self.last_fmt == format;
                return;
            };
            self.slots[next].buf = Some(new_buf);
        }
        paint_fn(scratch);
        if scratch.len() < bytes {
            self.visible = self.has_active && self.last_fmt == format;
            return;
        }
        let Some(slot_buf) = self.slots[next].buf.as_ref() else {
            self.visible = false;
            return;
        };
        // SAFETY: `slot_buf.last_seq <= completed_seq` (not read by GPU), `slot_buf.capacity >= bytes`,
        // `scratch.len() >= bytes`, and `slot_buf.mapped` is persistently mapped HOST_COHERENT memory.
        unsafe {
            std::ptr::copy_nonoverlapping(scratch.as_ptr(), slot_buf.mapped, bytes);
        }
        self.slots[next].src_w = paint.w;
        self.slots[next].src_h = paint.h;
        self.dst_x = paint.x;
        self.dst_y = paint.y;
        self.active = next;
        self.has_active = true;
        self.visible = true;
        self.last_fmt = format;
        self.last_scale = scale;
        self.last_tag = paint.tag;
    }

    fn active_blit(&self) -> Option<(vk::Buffer, u32, u32, u32, u32)> {
        if !self.visible || !self.has_active {
            return None;
        }
        let slot = &self.slots[self.active];
        let buf = slot.buf.as_ref()?.buffer;
        Some((buf, self.dst_x, self.dst_y, slot.src_w, slot.src_h))
    }

    fn mark_submitted(&mut self, seq: u64) {
        if self.visible && self.has_active {
            self.slots[self.active].last_seq = self.slots[self.active].last_seq.max(seq);
        }
    }
}

/// Builds a VUID-compliant clipped `vk::BufferImageCopy` from a tightly packed HUD staging buffer
/// (`buffer_row_length = src_w`) onto `extent`, returning `None` if clipped completely empty.
fn clip_copy_region(
    dst_x: u32,
    dst_y: u32,
    src_w: u32,
    src_h: u32,
    extent: vk::Extent2D,
) -> Option<vk::BufferImageCopy> {
    if dst_x >= extent.width || dst_y >= extent.height || src_w == 0 || src_h == 0 {
        return None;
    }
    let copy_w = src_w.min(extent.width - dst_x);
    let copy_h = src_h.min(extent.height - dst_y);
    if copy_w == 0 || copy_h == 0 {
        return None;
    }
    Some(
        vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(src_w)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D {
                x: dst_x as i32,
                y: dst_y as i32,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: copy_w,
                height: copy_h,
                depth: 1,
            }),
    )
}

/// True if two `BufferImageCopy` destination rectangles overlap on any swapchain pixel.
fn copy_regions_overlap(a: &vk::BufferImageCopy, b: &vk::BufferImageCopy) -> bool {
    let ax0 = a.image_offset.x as i64;
    let ay0 = a.image_offset.y as i64;
    let ax1 = ax0 + i64::from(a.image_extent.width);
    let ay1 = ay0 + i64::from(a.image_extent.height);
    let bx0 = b.image_offset.x as i64;
    let by0 = b.image_offset.y as i64;
    let bx1 = bx0 + i64::from(b.image_extent.width);
    let by1 = by0 + i64::from(b.image_extent.height);
    ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1
}

/// Native Vulkan HUD state owned directly inside `vulkan_bridge::RingState` (zero extra mutexes).
pub(crate) struct VkHud {
    meter: VkFrameMeter,
    panel: Panel,
    notice: Notice,
    advisor: Advisor,
    menu: Menu,
    stages: Readout,
    panel_ring: VkHudLayerRing,
    notice_ring: VkHudLayerRing,
    advisor_ring: VkHudLayerRing,
    menu_ring: VkHudLayerRing,
    stages_ring: VkHudLayerRing,
    scratch: Vec<u8>,
}

impl VkHud {
    pub(crate) fn new() -> Self {
        Self {
            meter: VkFrameMeter::new(),
            panel: Panel::new(),
            notice: Notice::new(),
            advisor: Advisor::new(),
            menu: Menu::new(),
            stages: Readout::new(),
            panel_ring: VkHudLayerRing::new(),
            notice_ring: VkHudLayerRing::new(),
            advisor_ring: VkHudLayerRing::new(),
            menu_ring: VkHudLayerRing::new(),
            stages_ring: VkHudLayerRing::new(),
            scratch: Vec::new(),
        }
    }

    /// Runs once per real frame BEFORE `prepare_ofa_copy` / `begin_frame_gen`:
    /// drains retired staging buffers, ticks `VkFrameMeter`, runs `.frame()` on all layers
    /// (0-frame input lag), and repaints only visible dirty layers into idle staging slots.
    pub(crate) fn begin_frame(
        &mut self,
        dev: &Arc<VulkanDevice>,
        extent: vk::Extent2D,
        format: vk::Format,
        completed_seq: u64,
    ) {
        self.panel_ring.drain_retired(completed_seq);
        self.notice_ring.drain_retired(completed_seq);
        self.advisor_ring.drain_retired(completed_seq);
        self.menu_ring.drain_retired(completed_seq);
        self.stages_ring.drain_retired(completed_seq);

        // Stage times reads its counters right before the 1 s meter boundary resets them.
        self.stages.frame();
        let meter_line = self.meter.tick();
        self.menu.frame();
        self.panel.set_output(extent.width, extent.height);
        self.panel.frame(meter_line);
        self.advisor.frame();

        let Some(colours) = colours_vk(format) else {
            self.panel_ring.hide();
            self.notice_ring.hide();
            self.advisor_ring.hide();
            self.menu_ring.hide();
            self.stages_ring.hide();
            return;
        };
        let bpp = colours[0].len();
        let scale = (extent.height / 540).max(1);
        let dims = (extent.width, extent.height);

        // 1. Panel (F3)
        if let Some(paint) = self.panel.vk_state(dims, bpp) {
            let panel = &mut self.panel;
            self.panel_ring.update(
                dev,
                completed_seq,
                format,
                scale,
                paint,
                &mut self.scratch,
                |buf| panel.vk_paint(extent.height, colours, buf),
            );
        } else {
            self.panel_ring.hide();
        }

        // 2. Startup Notice
        if let Some(paint) = self.notice.vk_state(dims, bpp) {
            let notice = &mut self.notice;
            self.notice_ring.update(
                dev,
                completed_seq,
                format,
                scale,
                paint,
                &mut self.scratch,
                |buf| notice.vk_paint(extent.height, colours, buf),
            );
        } else {
            self.notice_ring.hide();
        }

        // 3. Performance Advisor (F2)
        let notice_showing = self.notice.showing();
        if let Some(paint) = self.advisor.vk_state(dims, bpp, notice_showing) {
            let advisor = &mut self.advisor;
            self.advisor_ring.update(
                dev,
                completed_seq,
                format,
                scale,
                paint,
                &mut self.scratch,
                |buf| advisor.vk_paint(extent.height, colours, buf),
            );
        } else {
            self.advisor_ring.hide();
        }

        // 4. Settings Menu (F1) or Top FPS Line (updates `CORNER_HIGH` before `stages`)
        if let Some((paint, line)) = self.menu.vk_state(dims, bpp) {
            let menu = &mut self.menu;
            self.menu_ring.update(
                dev,
                completed_seq,
                format,
                scale,
                paint,
                &mut self.scratch,
                |buf| menu.vk_paint(extent.height, paint.w, paint.h, line, colours, buf),
            );
        } else {
            self.menu_ring.hide();
        }

        // 5. Stage Times (positioned below Panel or FPS Line)
        if let Some(paint) = self.stages.vk_state(dims, bpp) {
            let stages = &mut self.stages;
            self.stages_ring.update(
                dev,
                completed_seq,
                format,
                scale,
                paint,
                &mut self.scratch,
                |buf| stages.vk_paint(extent.height, paint.h, colours, buf),
            );
        } else {
            self.stages_ring.hide();
        }
    }

    /// True if at least one HUD layer is currently visible.
    #[allow(dead_code)]
    pub(crate) fn has_visible_layers(&self) -> bool {
        self.panel_ring.active_blit().is_some()
            || self.notice_ring.active_blit().is_some()
            || self.advisor_ring.active_blit().is_some()
            || self.menu_ring.active_blit().is_some()
            || self.stages_ring.active_blit().is_some()
    }

    /// Finishes a swapchain image (from `COLOR_ATTACHMENT_OPTIMAL` or `TRANSFER_DST_OPTIMAL`)
    /// with optional HUD layer blits (exact D3D12 z-order: `Panel -> Notice -> Advisor -> Menu ->
    /// StageTimes`) and optional `VICTORY_VK_SNAPSHOT` readback, transitioning cleanly to
    /// `PRESENT_SRC_KHR`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_finish_swapchain_with_hud(
        &mut self,
        rec: &mut CommandRecorder<'_>,
        image: vk::Image,
        sub: vk::ImageSubresourceRange,
        extent: vk::Extent2D,
        src_layout: vk::ImageLayout,
        snap_buf: Option<(vk::Buffer, u64)>,
    ) {
        let t0 = Instant::now();
        let (src_stage, src_access) = match src_layout {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => (
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            _ => (
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
        };

        // Gather visible clipped copies in exact D3D12 z-order.
        let rings = [
            &self.panel_ring,
            &self.notice_ring,
            &self.advisor_ring,
            &self.menu_ring,
            &self.stages_ring,
        ];
        let mut blits: [(vk::Buffer, vk::BufferImageCopy); 5] =
            [(vk::Buffer::null(), vk::BufferImageCopy::default()); 5];
        let mut blit_count = 0usize;
        for ring in rings {
            if let Some((buf, x, y, w, h)) = ring.active_blit()
                && let Some(region) = clip_copy_region(x, y, w, h, extent)
            {
                blits[blit_count] = (buf, region);
                blit_count += 1;
            }
        }
        let has_visible = blit_count > 0;

        match (has_visible, snap_buf) {
            // Case 1: No HUD, no snapshot -> single barrier directly to PRESENT_SRC_KHR (0 overhead).
            (false, None) => {
                rec.image_barrier(
                    image,
                    sub,
                    src_layout,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    src_stage,
                    src_access,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
            }
            // Case 2: HUD visible, no snapshot (hot path).
            (true, None) => {
                rec.image_barrier(
                    image,
                    sub,
                    src_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage,
                    src_access,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                Self::emit_hud_blits(rec, image, &blits[..blit_count]);
                rec.image_barrier(
                    image,
                    sub,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
                set_vk_hud_last_record_us(t0.elapsed().as_micros().min(u32::MAX as u128) as u32);
            }
            // Case 3: No HUD, snapshot armed.
            (false, Some((sb, sb_off))) => {
                rec.image_barrier(
                    image,
                    sub,
                    src_layout,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage,
                    src_access,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                );
                Self::emit_snapshot_readback(rec, image, extent, sb, sb_off);
                rec.image_barrier(
                    image,
                    sub,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
            }
            // Case 4: HUD visible AND snapshot armed (snapshot captures HUD pixels too!).
            (true, Some((sb, sb_off))) => {
                rec.image_barrier(
                    image,
                    sub,
                    src_layout,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage,
                    src_access,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
                Self::emit_hud_blits(rec, image, &blits[..blit_count]);
                rec.image_barrier(
                    image,
                    sub,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                );
                Self::emit_snapshot_readback(rec, image, extent, sb, sb_off);
                rec.image_barrier(
                    image,
                    sub,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    vk::AccessFlags2::NONE,
                );
                set_vk_hud_last_record_us(t0.elapsed().as_micros().min(u32::MAX as u128) as u32);
            }
        }
    }

    fn emit_hud_blits(
        rec: &mut CommandRecorder<'_>,
        image: vk::Image,
        blits: &[(vk::Buffer, vk::BufferImageCopy)],
    ) {
        for i in 0..blits.len() {
            let (buf, region) = blits[i];
            // Only emit a lightweight TRANSFER_WRITE -> TRANSFER_WRITE barrier when a higher
            // z-order layer physically overlaps an earlier layer's pixels (zero WAW hazard).
            if blits[..i].iter().any(|(_, prev)| copy_regions_overlap(prev, &region)) {
                rec.memory_barrier(
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
            }
            rec.copy_buffer_to_image(
                buf,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&region),
            );
        }
    }

    fn emit_snapshot_readback(
        rec: &mut CommandRecorder<'_>,
        image: vk::Image,
        extent: vk::Extent2D,
        sb: vk::Buffer,
        sb_off: u64,
    ) {
        let region = vk::BufferImageCopy::default()
            .buffer_offset(sb_off)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D::default())
            .image_extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            });
        rec.copy_image_to_buffer(
            image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            sb,
            &[region],
        );
        rec.memory_barrier(
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::HOST,
            vk::AccessFlags2::HOST_READ,
        );
    }

    /// Stamps all currently visible active staging slots with timeline `seq`.
    pub(crate) fn mark_submitted(&mut self, seq: u64) {
        self.panel_ring.mark_submitted(seq);
        self.notice_ring.mark_submitted(seq);
        self.advisor_ring.mark_submitted(seq);
        self.menu_ring.mark_submitted(seq);
        self.stages_ring.mark_submitted(seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_copy_region_clips_safely_and_sets_buffer_row_length() {
        let ext = vk::Extent2D {
            width: 1280,
            height: 720,
        };
        // Normal interior blit.
        let r = clip_copy_region(100, 50, 400, 200, ext).expect("inside");
        assert_eq!(r.buffer_row_length, 400);
        assert_eq!(r.image_offset, vk::Offset3D { x: 100, y: 50, z: 0 });
        assert_eq!(r.image_extent, vk::Extent3D { width: 400, height: 200, depth: 1 });
        // Partially clipped right/bottom: `buffer_row_length` stays `src_w` >= `copy_w`.
        let r = clip_copy_region(1000, 600, 500, 300, ext).expect("clipped");
        assert_eq!(r.buffer_row_length, 500);
        assert_eq!(r.image_extent, vk::Extent3D { width: 280, height: 120, depth: 1 });
        // Completely off-screen or empty.
        assert!(clip_copy_region(1280, 0, 100, 100, ext).is_none());
        assert!(clip_copy_region(0, 720, 100, 100, ext).is_none());
        assert!(clip_copy_region(0, 0, 0, 100, ext).is_none());
        assert!(clip_copy_region(0, 0, 100, 0, ext).is_none());
    }

    #[test]
    fn copy_regions_overlap_detects_overlapping_and_disjoint_layers() {
        let ext = vk::Extent2D { width: 1920, height: 1080 };
        let panel = clip_copy_region(0, 0, 492, 420, ext).unwrap();
        let stages = clip_copy_region(0, 420, 492, 200, ext).unwrap();
        let menu = clip_copy_region(300, 200, 736, 538, ext).unwrap();
        assert!(!copy_regions_overlap(&panel, &stages));
        assert!(copy_regions_overlap(&panel, &menu));
        assert!(copy_regions_overlap(&stages, &menu));
    }

    #[test]
    fn ring_slot_rotation_never_overwrites_in_flight_slot() {
        // Fresh ring picks slot 0.
        assert_eq!(pick_next_idle_slot(0, false, &[0, 0, 0, 0], 0), Some(0));
        // Active slot 0 (seq 10) -> picks idle slot 1 (seq 0 <= 8).
        assert_eq!(pick_next_idle_slot(0, true, &[10, 0, 0, 0], 8), Some(1));
        // Next slot 2 still busy (seq 9 > 8) -> skips repaint instead of stalling!
        assert_eq!(pick_next_idle_slot(1, true, &[10, 11, 9, 8], 8), None);
        // Once completed_seq reaches 9, slot 2 becomes idle.
        assert_eq!(pick_next_idle_slot(1, true, &[10, 11, 9, 8], 9), Some(2));
    }

    #[test]
    fn frame_meter_computes_native_and_mvfg_output_fps_and_backend_kind() {
        use crate::vk_mvfg::{MvfgMode, MvfgTelemetry};
        let make_snap = |mode, gen_frames, ofa, bypass, gate, rec, wsync, wait| {
            crate::vulkan_bridge::VkHudTelemetrySnapshot {
                rec_us: rec,
                submit_us: 0,
                present_us: 0,
                wait_us: wait,
                submit_prep_us: 0,
                preimport_us: 0,
                watch_sync_us: wsync,
                draws: 1000,
                mesh_draws: 500,
                dispatches: 100,
                pso_cached: 3000,
                pso_slow_pending: 0,
                skip_draw_pso: 0,
                vram_used_bytes: 5u64 << 30,
                vram_budget_bytes: 8u64 << 30,
                tex_mb: 1500,
                vram_slab_mb: 1000,
                rt_active: true,
                rt_mode: "native-card",
                rt_blas: 400,
                rt_tlas: 1,
                sharpen: 0.35,
                ll2: true,
                present_mode: "fifo",
                mvfg: MvfgTelemetry {
                    mode,
                    generated_frames: gen_frames,
                    scene_cuts: 1,
                    ofa_frames: ofa,
                    bypass_frames: bypass,
                    gate_active: gate,
                    present_mode: "fifo",
                    pace_p50_ms: 18.0,
                    pace_p95_ms: 20.0,
                },
            }
        };
        let prev = make_snap(MvfgMode::X2, 100, 100, 0, false, 10_000, 5_000, 2_000);
        let curr_ofa = make_snap(MvfgMode::X2, 115, 115, 0, false, 160_000, 80_000, 32_000);
        let m = VkFrameMeter::compute_window_metrics(15, 0.5, Some(&prev), Some(&curr_ofa));
        assert_eq!(m.native_fps_tenths, 300); // 30.0 FPS
        assert_eq!(m.out_fps_tenths, 600); // 60.0 OUT FPS
        assert_eq!(m.mvfg_state, MVFG_STATE_OFA);
        assert_eq!(m.rec_ms_tenths, 100); // 150ms / 15 = 10.0 ms
        assert_eq!(m.wsync_ms_tenths, 50); // 75ms / 15 = 5.0 ms
        assert_eq!(m.wait_ms_tenths, 20); // 30ms / 15 = 2.0 ms

        let curr_cmp = make_snap(MvfgMode::X2, 115, 100, 0, false, 160_000, 80_000, 32_000);
        let m_cmp = VkFrameMeter::compute_window_metrics(15, 0.5, Some(&prev), Some(&curr_cmp));
        assert_eq!(m_cmp.mvfg_state, MVFG_STATE_CMP);

        let curr_bypass = make_snap(MvfgMode::X2, 100, 100, 15, true, 160_000, 80_000, 32_000);
        let m_bp = VkFrameMeter::compute_window_metrics(15, 0.5, Some(&prev), Some(&curr_bypass));
        assert_eq!(m_bp.mvfg_state, MVFG_STATE_BYPASS);
        assert_eq!(m_bp.out_fps_tenths, 300);
    }
}
