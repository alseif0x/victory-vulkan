//! Native Vulkan 1.3/1.4 backend bridge (`VICTORY_BACKEND=d3d12|shadow|vulkan`).
//!
//! - `d3d12` (default): inactive, zero Vulkan objects created.
//! - `shadow`: initializes `victory_vulkan::VulkanBackend` alongside host D3D12
//!   to validate 100% of live shaders (`dxil-spirv` -> `VkShaderModule`),
//!   zero-copy `VK_EXT_external_memory_host` guest memory imports, and
//!   `VK_EXT_descriptor_buffer` writes against real runtime traffic.
//! - `vulkan`: native Vulkan backend mode (incremental M4+ cutover).

#[cfg(feature = "vulkan")]
mod imp {
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Instant;

    use victory_vulkan::{
        DescriptorBufferHeap, DxilConverter, GpuBackend, HostImportRegion, VulkanBackend,
        shader::create_shader_module, vk,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Mode {
        D3d12,
        Shadow,
        Vulkan,
    }

    pub(crate) fn mode() -> Mode {
        static MODE: OnceLock<Mode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("VICTORY_BACKEND") {
            Ok(v) if v.eq_ignore_ascii_case("shadow") => Mode::Shadow,
            Ok(v) if v.eq_ignore_ascii_case("vulkan") => Mode::Vulkan,
            _ => Mode::D3d12,
        })
    }

    struct BridgeState {
        backend: VulkanBackend,
        desc_heap: Option<DescriptorBufferHeap>,
        cache_dir: Option<PathBuf>,
        max_host_bytes: u64,
        seen_shaders: Mutex<HashSet<String>>,
        /// Live zero-copy `VK_EXT_external_memory_host` regions keyed by aligned guest base.
        regions: Mutex<HashMap<usize, (usize, Arc<HostImportRegion>)>>,
        next_desc_slot: AtomicU32,
        // Live telemetry counters
        shaders_ok: AtomicU64,
        shaders_err: AtomicU64,
        modules_ok: AtomicU64,
        modules_err: AtomicU64,
        cache_hits: AtomicU64,
        compile_us: AtomicU64,
        mem_regions_ok: AtomicU64,
        mem_regions_err: AtomicU64,
        mem_bytes_live: AtomicU64,
        mem_bytes_total: AtomicU64,
        mem_import_us: AtomicU64,
        mem_freed: AtomicU64,
        desc_writes_ok: AtomicU64,
        last_report_ms: AtomicU64,
    }

    static BRIDGE: OnceLock<Option<BridgeState>> = OnceLock::new();

    fn get() -> Option<&'static BridgeState> {
        if mode() == Mode::D3d12 {
            return None;
        }
        BRIDGE
            .get_or_init(|| {
                let m = mode();
                match VulkanBackend::new(65_536) {
                    Ok(backend) => {
                        let c = &backend.device.caps;
                        let (maj, min, pat) = DxilConverter::api_version();
                        let desc_heap = if c.has_descriptor_buffer {
                            let ty = if c.has_mutable_descriptor_type {
                                vk::DescriptorType::MUTABLE_EXT
                            } else {
                                vk::DescriptorType::STORAGE_BUFFER
                            };
                            match DescriptorBufferHeap::new(backend.device.clone(), ty, 65_536) {
                                Ok(h) => Some(h),
                                Err(e) => {
                                    tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] DescriptorBufferHeap init failed");
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        let cache_dir = std::env::var_os("VICTORY_VK_CACHE_DIR").map(PathBuf::from);
                        if let Some(dir) = &cache_dir {
                            let _ = std::fs::create_dir_all(dir);
                        }
                        let max_mb: u64 = std::env::var("VICTORY_VK_MAX_MEM_MB")
                            .ok()
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(512);
                        tracing::info!(
                            mode = ?m,
                            gpu = %c.device_name,
                            vulkan = %format!(
                                "{}.{}.{}",
                                vk::api_version_major(c.api_version),
                                vk::api_version_minor(c.api_version),
                                vk::api_version_patch(c.api_version)
                            ),
                            host_align = c.min_imported_host_pointer_alignment,
                            desc_buf = c.has_descriptor_buffer,
                            desc_stride = c.max_resource_descriptor_size,
                            mesh_shader = c.has_mesh_shader,
                            dyn_render = c.has_dynamic_rendering,
                            dxil_spirv = %format!("{maj}.{min}.{pat}"),
                            max_host_mb = max_mb,
                            "[victory-vulkan] initialized native Vulkan bridge"
                        );
                        Some(BridgeState {
                            backend,
                            desc_heap,
                            cache_dir,
                            max_host_bytes: max_mb << 20,
                            seen_shaders: Mutex::new(HashSet::new()),
                            regions: Mutex::new(HashMap::new()),
                            next_desc_slot: AtomicU32::new(0),
                            shaders_ok: AtomicU64::new(0),
                            shaders_err: AtomicU64::new(0),
                            modules_ok: AtomicU64::new(0),
                            modules_err: AtomicU64::new(0),
                            cache_hits: AtomicU64::new(0),
                            compile_us: AtomicU64::new(0),
                            mem_regions_ok: AtomicU64::new(0),
                            mem_regions_err: AtomicU64::new(0),
                            mem_bytes_live: AtomicU64::new(0),
                            mem_bytes_total: AtomicU64::new(0),
                            mem_import_us: AtomicU64::new(0),
                            mem_freed: AtomicU64::new(0),
                            desc_writes_ok: AtomicU64::new(0),
                            last_report_ms: AtomicU64::new(0),
                        })
                    }
                    Err(e) => {
                        tracing::warn!(error = %format!("{e:#}"), "[victory-vulkan] initialization failed; staying on D3D12");
                        None
                    }
                }
            })
            .as_ref()
    }

    pub(crate) fn init() {
        let _ = get();
    }

    /// Compiles a live translated DXIL shader to SPIR-V 1.6 via `dxil-spirv` and
    /// validates `vkCreateShaderModule` directly on the native Vulkan device.
    pub(crate) fn on_shader_translated(hash: &str, stage: &str, dxil_bytes: &[u8]) {
        let Some(st) = get() else {
            return;
        };
        if dxil_bytes.len() < 4 {
            return;
        }
        {
            let mut seen = st.seen_shaders.lock().unwrap_or_else(|e| e.into_inner());
            if !seen.insert(hash.to_owned()) {
                return;
            }
        }

        let cache_path = st
            .cache_dir
            .as_ref()
            .map(|dir| dir.join(format!("{hash}.{stage}.spv")));

        let words_opt: Option<Vec<u32>> = cache_path.as_ref().and_then(|p| {
            let bytes = std::fs::read(p).ok()?;
            if bytes.len() < 20 || bytes.len() % 4 != 0 {
                return None;
            }
            st.cache_hits.fetch_add(1, Ordering::Relaxed);
            Some(
                bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )
        });

        let words = match words_opt {
            Some(w) => {
                st.shaders_ok.fetch_add(1, Ordering::Relaxed);
                w
            }
            None => {
                let t0 = Instant::now();
                match DxilConverter::compile_dxil_to_spirv(dxil_bytes) {
                    Ok(compiled) => {
                        st.compile_us
                            .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        st.shaders_ok.fetch_add(1, Ordering::Relaxed);
                        if let Some(p) = &cache_path {
                            let raw: Vec<u8> = compiled
                                .words
                                .iter()
                                .flat_map(|w| w.to_le_bytes())
                                .collect();
                            let _ = std::fs::write(p, raw);
                        }
                        compiled.words
                    }
                    Err(e) => {
                        let errs = st.shaders_err.fetch_add(1, Ordering::Relaxed);
                        if errs < 12 {
                            tracing::warn!(
                                hash,
                                stage,
                                bytes = dxil_bytes.len(),
                                error = %format!("{e:#}"),
                                "[victory-vulkan] dxil-spirv failed"
                            );
                        }
                        return;
                    }
                }
            }
        };

        match create_shader_module(&st.backend.device, &words) {
            Ok(module) => {
                st.modules_ok.fetch_add(1, Ordering::Relaxed);
                // In shadow mode, immediately destroy after verifying driver acceptance so VRAM stays 0.
                // SAFETY: `module` was just created from `st.backend.device` and is unused.
                unsafe { st.backend.device.device.destroy_shader_module(module, None) };
            }
            Err(e) => {
                let errs = st.modules_err.fetch_add(1, Ordering::Relaxed);
                if errs < 12 {
                    tracing::warn!(
                        hash,
                        stage,
                        spv_words = words.len(),
                        error = %format!("{e:#}"),
                        "[victory-vulkan] vkCreateShaderModule failed"
                    );
                }
            }
        }
    }

    /// Mirrors a live zero-copy guest memory window `[start, start + len)` into
    /// `HostMemoryPool` via `VK_EXT_external_memory_host` and tests a real
    /// `DescriptorBufferHeap` slot write with its 64-bit `VkDeviceAddress`.
    pub(crate) fn on_host_memory_placed(start: u64, len: u64) {
        let Some(st) = get() else {
            return;
        };
        const K64: usize = 64 << 10;
        let at = (start as usize) & !(K64 - 1);
        let bytes = ((start as usize) + (len as usize).max(1)).next_multiple_of(K64) - at;

        let mut map = st.regions.lock().unwrap_or_else(|e| e.into_inner());
        if map.contains_key(&at) {
            return;
        }
        // Skip overlapping existing ranges so we never double-import the same page.
        if map
            .iter()
            .any(|(&r_at, &(r_len, _))| at < r_at.saturating_add(r_len) && r_at < at.saturating_add(bytes))
        {
            return;
        }
        let live = st.mem_bytes_live.load(Ordering::Relaxed);
        if live.saturating_add(bytes as u64) > st.max_host_bytes {
            return;
        }

        let t0 = Instant::now();
        // SAFETY: `inplace::place_part` just verified `[at, at + bytes)` is committed private memory.
        match unsafe { st.backend.register_host_memory(at as *mut c_void, bytes) } {
            Ok(region) => {
                let us = t0.elapsed().as_micros() as u64;
                st.mem_import_us.fetch_add(us, Ordering::Relaxed);
                st.mem_regions_ok.fetch_add(1, Ordering::Relaxed);
                st.mem_bytes_live.fetch_add(bytes as u64, Ordering::Relaxed);
                st.mem_bytes_total.fetch_add(bytes as u64, Ordering::Relaxed);

                if let Some(heap) = &st.desc_heap {
                    let bda = region.device_address + (start - at as u64);
                    let slot = st.next_desc_slot.fetch_add(1, Ordering::Relaxed) % heap.slot_count;
                    if heap.write_storage_buffer(slot, bda, len.max(16)).is_ok() {
                        st.desc_writes_ok.fetch_add(1, Ordering::Relaxed);
                    }
                }
                map.insert(at, (bytes, region));
            }
            Err(e) => {
                let errs = st.mem_regions_err.fetch_add(1, Ordering::Relaxed);
                if errs < 8 {
                    tracing::warn!(
                        at = format_args!("{at:#x}"),
                        bytes,
                        error = %format!("{e:#}"),
                        "[victory-vulkan] VK_EXT_external_memory_host import failed"
                    );
                }
            }
        }
    }

    /// Forgets any mirrored Vulkan host-memory imports overlapping `[at, at + len)`
    /// before the title frees, decommits, or changes page protection.
    pub(crate) fn on_host_memory_freeing(at: usize, len: usize) {
        let Some(st) = get() else {
            return;
        };
        let end = at.saturating_add(len);
        let mut map = st.regions.lock().unwrap_or_else(|e| e.into_inner());
        let to_remove: Vec<usize> = map
            .iter()
            .filter_map(|(&r_at, &(r_len, _))| {
                (r_at < end && at < r_at.saturating_add(r_len)).then_some(r_at)
            })
            .collect();
        for key in to_remove {
            if let Some((r_len, region)) = map.remove(&key) {
                let _ = st.backend.host_memory.forget(key);
                drop(region);
                st.mem_bytes_live
                    .fetch_sub(r_len as u64, Ordering::Relaxed);
                st.mem_freed.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Periodic live telemetry report (every 10 s while frames are presenting).
    pub(crate) fn on_frame_presented(frame: u64) {
        let Some(st) = get() else {
            return;
        };
        let now = crate::host::now_ms();
        let last = st.last_report_ms.load(Ordering::Relaxed);
        if now < last + 10_000
            || st
                .last_report_ms
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let s_ok = st.shaders_ok.load(Ordering::Relaxed);
        let s_err = st.shaders_err.load(Ordering::Relaxed);
        let m_ok = st.modules_ok.load(Ordering::Relaxed);
        let m_err = st.modules_err.load(Ordering::Relaxed);
        let hits = st.cache_hits.load(Ordering::Relaxed);
        let compiled_fresh = s_ok.saturating_sub(hits);
        let avg_compile_ms = if compiled_fresh > 0 {
            (st.compile_us.load(Ordering::Relaxed) as f64) / (compiled_fresh as f64 * 1000.0)
        } else {
            0.0
        };
        let r_ok = st.mem_regions_ok.load(Ordering::Relaxed);
        let r_err = st.mem_regions_err.load(Ordering::Relaxed);
        let live_mb = st.mem_bytes_live.load(Ordering::Relaxed) >> 20;
        let avg_import_ms = if r_ok > 0 {
            (st.mem_import_us.load(Ordering::Relaxed) as f64) / (r_ok as f64 * 1000.0)
        } else {
            0.0
        };
        let d_ok = st.desc_writes_ok.load(Ordering::Relaxed);
        let freed = st.mem_freed.load(Ordering::Relaxed);
        tracing::info!(
            frame,
            mode = ?mode(),
            shaders_ok = s_ok,
            shaders_err = s_err,
            vk_modules_ok = m_ok,
            vk_modules_err = m_err,
            spv_cache_hits = hits,
            avg_dxil_spv_ms = format_args!("{avg_compile_ms:.2}"),
            host_regions_ok = r_ok,
            host_regions_err = r_err,
            host_live_mb = live_mb,
            host_freed = freed,
            avg_import_ms = format_args!("{avg_import_ms:.2}"),
            desc_buf_writes = d_ok,
            "[victory-vulkan] live shadow telemetry"
        );
    }
}

#[cfg(not(feature = "vulkan"))]
mod imp {
    pub(crate) fn init() {}
    pub(crate) fn on_shader_translated(_hash: &str, _stage: &str, _dxil_bytes: &[u8]) {}
    pub(crate) fn on_host_memory_placed(_start: u64, _len: u64) {}
    pub(crate) fn on_host_memory_freeing(_at: usize, _len: usize) {}
    pub(crate) fn on_frame_presented(_frame: u64) {}
}

pub(crate) use imp::{
    init, on_frame_presented, on_host_memory_freeing, on_host_memory_placed, on_shader_translated,
};
