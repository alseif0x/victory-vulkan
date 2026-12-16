//! Offline Native Vulkan Shader & PSO Pre-Warmer (`victory vk-warm`).
//!
//! Compiles DXIL -> SPIR-V (`.spv` + `.io`) and NVIDIA/Vulkan `VkPipeline`s ahead
//! of gameplay into `vk-spv-cache/` and `vk-pipeline-cache.bin`, using the exact
//! same ABI layout, stage-IO linkage, and `VulkanPipeline::new_*` paths as live
//! runs.
//!
//! - Uses `cache/pipelines/known-pipelines.bin` + `known-shaders.bin` (written by
//!   `VICTORY_PIPELINE_BOOK=1`), prioritizing `early-pipelines.txt` (the ~3,000+
//!   pipelines GTA 6 actually draws with) and scheduling `slow-pipelines.txt`
//!   first (LPT) across parallel worker threads.
//! - Fingerprints GPU (`vendor_id`, `device_id`, `driver_version`,
//!   `pipeline_cache_uuid`), `dxil-spirv` version, `victory-shader` translation
//!   key, and Vulkan ABI switches into `vk-warm-done-<fp>.txt` +
//!   `vk-warm-bad-<fp>.txt`. Any driver update, GPU swap, or flag change
//!   automatically triggers re-warming.
//! - When already warm (and `vk-pipeline-cache.bin` is present & non-empty),
//!   returns in `< 50 ms` so launchers can invoke `victory vk-warm` on every start
//!   with zero perceptible startup cost.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Options controlling an offline Vulkan pre-warm pass.
#[derive(Clone, Debug)]
pub struct VkWarmOptions {
    /// Directory containing `known-pipelines.bin`, `known-shaders.bin`,
    /// `early-pipelines.txt`, and `slow-pipelines.txt`.
    pub pipelines_dir: PathBuf,
    /// Directory containing cached DXIL translations (`cache/shaders`).
    pub shaders_dir: PathBuf,
    /// Directory containing Vulkan SPIR-V cache and `vk-pipeline-cache.bin`.
    pub vk_cache_dir: PathBuf,
    /// Parallel worker threads (`0` = auto `available_parallelism().clamp(2, 8)`).
    pub jobs: usize,
    /// Warm every pipeline in `known-pipelines.bin` instead of `early-pipelines.txt`.
    pub all: bool,
    /// Re-warm even pipelines already recorded in `vk-warm-done-<fp>.txt` / `bad`.
    pub again: bool,
    /// Optional cap on how many pipelines to compile in this invocation.
    pub limit: Option<usize>,
    /// Fast check-only mode: report remaining count without compiling.
    pub check_only: bool,
}

/// Summary returned by [`run`].
#[derive(Clone, Debug, Default)]
pub struct VkWarmReport {
    pub gpu_name: String,
    pub fingerprint: String,
    pub total_selected: usize,
    pub already_done: usize,
    pub already_bad: usize,
    pub compiled_ok: usize,
    pub skipped_left_out: usize,
    pub failed: usize,
    pub spv_hits: usize,
    pub spv_new: usize,
    pub cache_bytes: u64,
    pub elapsed_secs: f64,
    pub remaining: usize,
}

/// Parses a pipeline key (and optional slow-compile weight in ms) from one text line.
/// Accepts both `<32-hex>` (`early-pipelines.txt`, `vk-warm-done-*.txt`) and
/// `<32-hex> <ms>` (`slow-pipelines.txt`).
pub(crate) fn parse_key_line(line: &str) -> Option<(String, u64)> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let mut parts = trimmed.split_whitespace();
    let first = parts.next()?;
    let second = parts.next();
    let is_key = |s: &str| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit());
    if is_key(first) {
        let weight = second.and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
        return Some((first.to_ascii_lowercase(), weight));
    }
    if let Some(s) = second
        && is_key(s)
    {
        let weight = first.parse::<u64>().ok().unwrap_or(0);
        return Some((s.to_ascii_lowercase(), weight));
    }
    None
}

fn read_key_list(path: &Path) -> Vec<String> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for line in text.lines() {
        if let Some((key, _)) = parse_key_line(line)
            && seen.insert(key.clone())
        {
            out.push(key);
        }
    }
    out
}

fn read_slow_weights(path: &Path) -> HashMap<String, u64> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return HashMap::new();
    };
    let mut out = HashMap::new();
    for line in text.lines() {
        if let Some((key, ms)) = parse_key_line(line) {
            let entry = out.entry(key).or_insert(0);
            *entry = (*entry).max(ms.max(1));
        }
    }
    out
}

fn append_keys(path: &Path, keys: &[String]) {
    if keys.is_empty() {
        return;
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let mut buf = String::with_capacity(keys.len() * 34);
        for k in keys {
            buf.push_str(k);
            buf.push('\n');
        }
        let _ = f.write_all(buf.as_bytes());
    }
}

/// Ordered selection output of [`select_targets`].
#[derive(Debug, Default)]
pub(crate) struct TargetPlan {
    pub total_selected: usize,
    pub already_done: usize,
    pub already_bad: usize,
    /// `(index_in_known_entries, key_hex)` ordered LPT (slowest known pipelines first).
    pub todo: Vec<(usize, String)>,
}

/// Pure target selection & LPT scheduling logic (unit-tested independently of Vulkan).
pub(crate) fn select_targets(
    known_entries: &[(String, u64, u32)],
    by_key: &HashMap<String, usize>,
    early_keys: &[String],
    slow_weights: &HashMap<String, u64>,
    done_keys: &HashSet<String>,
    bad_keys: &HashSet<String>,
    has_pipeline_cache: bool,
    all: bool,
    again: bool,
    limit: Option<usize>,
) -> TargetPlan {
    let mut selected: Vec<(usize, String)> = Vec::new();
    let mut seen_idx = HashSet::new();
    if !all && !early_keys.is_empty() {
        for key in early_keys {
            if let Some(&idx) = by_key.get(key)
                && seen_idx.insert(idx)
            {
                selected.push((idx, key.clone()));
            }
        }
    } else {
        for (idx, (key, _, _)) in known_entries.iter().enumerate() {
            if seen_idx.insert(idx) {
                selected.push((idx, key.clone()));
            }
        }
    }

    let total_selected = selected.len();
    let trust_done = !again && has_pipeline_cache;
    let mut already_done = 0usize;
    let mut already_bad = 0usize;
    let mut todo: Vec<(usize, String, u64, usize)> = Vec::new();
    for (order, (idx, key)) in selected.into_iter().enumerate() {
        if trust_done && done_keys.contains(&key) {
            already_done += 1;
            continue;
        }
        if !again && bad_keys.contains(&key) {
            already_bad += 1;
            continue;
        }
        let weight = slow_weights.get(&key).copied().unwrap_or(0);
        todo.push((idx, key, weight, order));
    }

    // LPT scheduling: compile known-slow pipelines first so none forms a single-thread tail.
    todo.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.3.cmp(&b.3)));

    let mut ordered: Vec<(usize, String)> =
        todo.into_iter().map(|(idx, key, _, _)| (idx, key)).collect();
    if let Some(cap) = limit {
        ordered.truncate(cap);
    }

    TargetPlan {
        total_selected,
        already_done,
        already_bad,
        todo: ordered,
    }
}

/// Runs an offline Native Vulkan shader & PSO pre-warm pass.
#[cfg(all(windows, feature = "vulkan"))]
pub fn run(opts: VkWarmOptions) -> anyhow::Result<VkWarmReport> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Instant;

    let started = Instant::now();
    let _ = std::fs::create_dir_all(&opts.vk_cache_dir);

    // Point `shader_cache` & read-only `pipeline::library` at the configured cache folders.
    crate::pipeline::known::use_dirs_read_only(
        opts.pipelines_dir.clone(),
        opts.shaders_dir.clone(),
    );

    let dev = crate::vulkan_bridge::VkWarmDevice::new(opts.vk_cache_dir.clone())?;
    let samplers_order = crate::pipeline::known::samplers_order_bytes();
    let fp = dev.fingerprint(&samplers_order);
    let gpu_name = dev.gpu_name().to_owned();

    let cache_path = opts.vk_cache_dir.join("vk-pipeline-cache.bin");
    let cache_bytes_now = std::fs::metadata(&cache_path).map_or(0u64, |m| m.len());
    let has_delta_file = dev.has_delta_file();
    let has_pipeline_cache = cache_bytes_now > 0 || has_delta_file;

    let done_path = opts.vk_cache_dir.join(format!("vk-warm-done-{fp}.txt"));
    let bad_path = opts.vk_cache_dir.join(format!("vk-warm-bad-{fp}.txt"));

    if opts.again {
        let _ = std::fs::remove_file(&done_path);
        let _ = std::fs::remove_file(&bad_path);
    }

    let index = crate::pipeline::known::KnownIndex::load(&opts.pipelines_dir);
    if index.entries.is_empty() {
        println!(
            "[vk-warm] no known-pipelines.bin entries in {} (run the game once with VICTORY_PIPELINE_BOOK=1)",
            opts.pipelines_dir.display()
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());
        return Ok(VkWarmReport {
            gpu_name,
            fingerprint: fp,
            cache_bytes: cache_bytes_now,
            elapsed_secs: started.elapsed().as_secs_f64(),
            ..Default::default()
        });
    }

    let early_keys = read_key_list(&opts.pipelines_dir.join("early-pipelines.txt"));
    let slow_weights = read_slow_weights(&opts.pipelines_dir.join("slow-pipelines.txt"));
    let done_keys: HashSet<String> = read_key_list(&done_path).into_iter().collect();
    let bad_keys: HashSet<String> = read_key_list(&bad_path).into_iter().collect();

    let plan = select_targets(
        &index.entries,
        &index.by_key,
        &early_keys,
        &slow_weights,
        &done_keys,
        &bad_keys,
        has_pipeline_cache,
        opts.all,
        opts.again,
        opts.limit,
    );

    if plan.todo.is_empty() {
        let final_bytes = if has_delta_file && !opts.check_only {
            let init_bytes = dev.ensure_pipeline_cache_loaded().unwrap_or(cache_bytes_now);
            dev.save_cache_if_grown(init_bytes)
                .map(|(b, _)| b)
                .unwrap_or(cache_bytes_now)
        } else {
            cache_bytes_now
        };
        println!(
            "[vk-warm] cache already warm: {}/{} pipelines ready ({gpu_name}, fp={fp}, cache={:.1} MB, {:.0} ms)",
            plan.already_done,
            plan.total_selected,
            final_bytes as f64 / (1024.0 * 1024.0),
            started.elapsed().as_secs_f64() * 1000.0,
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());
        return Ok(VkWarmReport {
            gpu_name,
            fingerprint: fp,
            total_selected: plan.total_selected,
            already_done: plan.already_done,
            already_bad: plan.already_bad,
            cache_bytes: final_bytes,
            elapsed_secs: started.elapsed().as_secs_f64(),
            remaining: 0,
            ..Default::default()
        });
    }

    if opts.check_only {
        println!(
            "[vk-warm] cache needs pre-warming: {} remaining ({}/{} warm, {} bad, {gpu_name}, fp={fp})",
            plan.todo.len(),
            plan.already_done,
            plan.total_selected,
            plan.already_bad,
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());
        return Ok(VkWarmReport {
            gpu_name,
            fingerprint: fp,
            total_selected: plan.total_selected,
            already_done: plan.already_done,
            already_bad: plan.already_bad,
            cache_bytes: cache_bytes_now,
            elapsed_secs: started.elapsed().as_secs_f64(),
            remaining: plan.todo.len(),
            ..Default::default()
        });
    }

    // Load `vk-pipeline-cache.bin` (and fold any `vk-pipeline-cache-delta.bin`) ONLY when
    // there is actual compilation work to perform.
    let initial_cache_bytes = dev.ensure_pipeline_cache_loaded()?;
    let last_saved_bytes = AtomicU64::new(initial_cache_bytes);
    let last_save_ms = AtomicU64::new(started.elapsed().as_millis() as u64);

    let auto_jobs = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(2, 8);
    let jobs = if opts.jobs > 0 { opts.jobs.min(16) } else { auto_jobs }.min(plan.todo.len().max(1));

    println!(
        "[vk-warm] warming {} Vulkan pipelines ({}/{} already warm, {jobs} threads, {gpu_name}, fp={fp})...",
        plan.todo.len(),
        plan.already_done,
        plan.total_selected,
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());

    let next_pos = AtomicUsize::new(0);
    let completed = AtomicUsize::new(0);
    let ok_count = AtomicUsize::new(0);
    let skipped_count = AtomicUsize::new(0);
    let fail_count = AtomicUsize::new(0);
    let spv_hits_total = AtomicUsize::new(0);
    let spv_new_total = AtomicUsize::new(0);
    let since_checkpoint = AtomicUsize::new(0);
    let last_print_ms = AtomicU64::new(0);

    let pending_done: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let pending_bad: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let checkpoint_lock: Mutex<()> = Mutex::new(());

    let total_todo = plan.todo.len();
    let flush_checkpoint = |force_save: bool| -> u64 {
        let _guard = checkpoint_lock.lock().unwrap_or_else(|e| e.into_inner());
        let prev_saved = last_saved_bytes.load(Ordering::Acquire);
        let cur_size = dev.cache_data_size().unwrap_or(prev_saved);
        let needs_cache_write =
            cur_size != prev_saved || dev.had_delta_merged() || !cache_path.exists();

        let now_ms = started.elapsed().as_millis() as u64;
        let since_save_ms = now_ms.saturating_sub(last_save_ms.load(Ordering::Relaxed));
        // Avoid rewriting a multi-GiB pipeline cache every 64 PSOs:
        // - If cache size did not grow (pure cache hits), skip writing `vk-pipeline-cache.bin`
        //   entirely and flush `done` keys immediately (0 disk I/O!).
        // - If new ISA was compiled, gate periodic disk saves to every 60s (< 256 MiB) or
        //   180s (>= 256 MiB), and ALWAYS persist on final flush (`force_save = true`).
        // - Crash safety: never append newly-compiled `done` keys until the driver cache has
        //   been atomically persisted for them.
        let save_interval_ms = if cur_size >= (256 << 20) { 180_000 } else { 60_000 };
        let do_save = needs_cache_write && (force_save || since_save_ms >= save_interval_ms);

        let final_bytes = if do_save {
            match dev.save_cache_if_grown(prev_saved) {
                Ok((bytes, written)) => {
                    last_saved_bytes.store(bytes, Ordering::Release);
                    if written {
                        last_save_ms.store(started.elapsed().as_millis() as u64, Ordering::Release);
                    }
                    bytes
                }
                Err(e) => {
                    eprintln!("[vk-warm] warning: failed saving vk-pipeline-cache.bin: {e:#}");
                    // Do NOT mark newly-compiled keys done if cache save failed.
                    return prev_saved;
                }
            }
        } else if needs_cache_write {
            // New ISA exists in RAM but periodic save interval has not elapsed yet:
            // keep `pending_done` in memory until the next save so a crash re-warms them.
            let bad_batch: Vec<String> = {
                let mut b = pending_bad.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *b)
            };
            append_keys(&bad_path, &bad_batch);
            return prev_saved;
        } else {
            prev_saved
        };

        let done_batch: Vec<String> = {
            let mut d = pending_done.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *d)
        };
        let bad_batch: Vec<String> = {
            let mut b = pending_bad.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *b)
        };
        append_keys(&done_path, &done_batch);
        append_keys(&bad_path, &bad_batch);
        final_bytes
    };

    std::thread::scope(|scope| {
        for worker_id in 0..jobs {
            let dev = &dev;
            let index = &index;
            let todo = &plan.todo;
            let next_pos = &next_pos;
            let completed = &completed;
            let ok_count = &ok_count;
            let skipped_count = &skipped_count;
            let fail_count = &fail_count;
            let spv_hits_total = &spv_hits_total;
            let spv_new_total = &spv_new_total;
            let since_checkpoint = &since_checkpoint;
            let last_print_ms = &last_print_ms;
            let pending_done = &pending_done;
            let pending_bad = &pending_bad;
            let flush_checkpoint = &flush_checkpoint;

            let _ = std::thread::Builder::new()
                .name(format!("vk-warm-{worker_id}"))
                .spawn_scoped(scope, move || {
                    let Ok(pipelines_file) = std::fs::File::open(&index.pipelines_path) else {
                        return;
                    };
                    let Ok(shaders_file) = std::fs::File::open(&index.shaders_path) else {
                        return;
                    };
                    loop {
                        let pos = next_pos.fetch_add(1, Ordering::Relaxed);
                        let Some((entry_idx, key)) = todo.get(pos) else {
                            break;
                        };
                        let Some((shaders, g)) =
                            index.parse_entry(*entry_idx, &pipelines_file, &shaders_file)
                        else {
                            fail_count.fetch_add(1, Ordering::Relaxed);
                            pending_bad
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push(key.clone());
                            completed.fetch_add(1, Ordering::Relaxed);
                            continue;
                        };
                        if crate::pipeline::known::left_out_reason(&shaders, &g).is_some() {
                            skipped_count.fetch_add(1, Ordering::Relaxed);
                            pending_done
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push(key.clone());
                        } else {
                            match crate::pipeline::host::prepare_vk_pipeline(&shaders, g) {
                                Ok(prep) => match dev.compile_prepared(&prep) {
                                    crate::vulkan_bridge::VkWarmOutcome::Ok {
                                        spv_hits,
                                        spv_new,
                                    } => {
                                        ok_count.fetch_add(1, Ordering::Relaxed);
                                        spv_hits_total.fetch_add(spv_hits, Ordering::Relaxed);
                                        spv_new_total.fetch_add(spv_new, Ordering::Relaxed);
                                        pending_done
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .push(key.clone());
                                    }
                                    crate::vulkan_bridge::VkWarmOutcome::Skipped(_) => {
                                        skipped_count.fetch_add(1, Ordering::Relaxed);
                                        pending_done
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .push(key.clone());
                                    }
                                    crate::vulkan_bridge::VkWarmOutcome::Err(err) => {
                                        let prev = fail_count.fetch_add(1, Ordering::Relaxed);
                                        if prev < 8 {
                                            eprintln!("[vk-warm] skip failed pipeline {key}: {err}");
                                        }
                                        pending_bad
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .push(key.clone());
                                    }
                                },
                                Err(err) => {
                                    let prev = fail_count.fetch_add(1, Ordering::Relaxed);
                                    if prev < 8 {
                                        eprintln!("[vk-warm] skip untranslated pipeline {key}: {err}");
                                    }
                                    pending_bad
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .push(key.clone());
                                }
                            }
                        }

                        let done_now = completed.fetch_add(1, Ordering::Relaxed) + 1;
                        let since = since_checkpoint.fetch_add(1, Ordering::Relaxed) + 1;
                        if since >= 64
                            && since_checkpoint
                                .compare_exchange(since, 0, Ordering::AcqRel, Ordering::Relaxed)
                                .is_ok()
                        {
                            let _ = flush_checkpoint(false);
                        }

                        let elapsed_ms = started.elapsed().as_millis() as u64;
                        let prev_ms = last_print_ms.load(Ordering::Relaxed);
                        if (done_now == total_todo || elapsed_ms >= prev_ms.saturating_add(1000))
                            && last_print_ms
                                .compare_exchange(
                                    prev_ms,
                                    elapsed_ms,
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                )
                                .is_ok()
                        {
                            let secs = (elapsed_ms as f64 / 1000.0).max(0.001);
                            let rate = done_now as f64 / secs;
                            let eta = if rate > 0.0 {
                                (total_todo.saturating_sub(done_now)) as f64 / rate
                            } else {
                                0.0
                            };
                            let pct = (done_now as f64 * 100.0) / (total_todo.max(1) as f64);
                            println!(
                                "[vk-warm] {done_now}/{total_todo} ({pct:5.1}%) | ok={} skip={} fail={} | spv={}+{} | {rate:.1} pso/s | ETA {:.0}s",
                                ok_count.load(Ordering::Relaxed),
                                skipped_count.load(Ordering::Relaxed),
                                fail_count.load(Ordering::Relaxed),
                                spv_hits_total.load(Ordering::Relaxed),
                                spv_new_total.load(Ordering::Relaxed),
                                eta,
                            );
                            let _ = std::io::Write::flush(&mut std::io::stdout());
                        }
                    }
                });
        }
    });

    let final_bytes = flush_checkpoint(true);
    let elapsed_secs = started.elapsed().as_secs_f64();
    let compiled_ok = ok_count.load(Ordering::Relaxed);
    let skipped_left_out = skipped_count.load(Ordering::Relaxed);
    let failed = fail_count.load(Ordering::Relaxed);
    let spv_hits = spv_hits_total.load(Ordering::Relaxed);
    let spv_new = spv_new_total.load(Ordering::Relaxed);
    println!(
        "[vk-warm] done in {elapsed_secs:.1}s: ok={compiled_ok} skip={skipped_left_out} fail={failed} | spv_hit={spv_hits} spv_new={spv_new} | cache={:.1} MB ({gpu_name}, fp={fp})",
        final_bytes as f64 / (1024.0 * 1024.0),
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());

    Ok(VkWarmReport {
        gpu_name,
        fingerprint: fp,
        total_selected: plan.total_selected,
        already_done: plan.already_done,
        already_bad: plan.already_bad,
        compiled_ok,
        skipped_left_out,
        failed,
        spv_hits,
        spv_new,
        cache_bytes: final_bytes,
        elapsed_secs,
        remaining: 0,
    })
}

#[cfg(not(all(windows, feature = "vulkan")))]
pub fn run(_opts: VkWarmOptions) -> anyhow::Result<VkWarmReport> {
    anyhow::bail!("victory vk-warm requires building with --features vulkan on Windows/Wine")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_key(n: u8) -> String {
        format!("{n:032x}")
    }

    #[test]
    fn parse_key_line_handles_plain_and_weighted_formats() {
        let k = "2550df76074c0d1ee4e7366949085bb2";
        assert_eq!(parse_key_line(k), Some((k.to_owned(), 0)));
        assert_eq!(parse_key_line(&format!("{k} 1339")), Some((k.to_owned(), 1339)));
        assert_eq!(parse_key_line(&format!("3786 {k}")), Some((k.to_owned(), 3786)));
        assert_eq!(parse_key_line("# comment"), None);
        assert_eq!(parse_key_line("   "), None);
        assert_eq!(parse_key_line("short_key"), None);
    }

    #[test]
    fn select_targets_prioritizes_slow_and_filters_done_when_cache_present() {
        let k1 = hex_key(1);
        let k2 = hex_key(2);
        let k3 = hex_key(3);
        let k4 = hex_key(4);
        let known = vec![
            (k1.clone(), 0, 16),
            (k2.clone(), 16, 16),
            (k3.clone(), 32, 16),
            (k4.clone(), 48, 16),
        ];
        let by_key: HashMap<_, _> = known
            .iter()
            .enumerate()
            .map(|(i, (k, _, _))| (k.clone(), i))
            .collect();
        let early = vec![k1.clone(), k2.clone(), k3.clone()];
        let mut slow = HashMap::new();
        slow.insert(k3.clone(), 3500);
        let mut done = HashSet::new();
        done.insert(k1.clone());
        let bad = HashSet::new();

        let plan = select_targets(&known, &by_key, &early, &slow, &done, &bad, true, false, false, None);
        assert_eq!(plan.total_selected, 3);
        assert_eq!(plan.already_done, 1);
        assert_eq!(plan.todo, vec![(2, k3), (1, k2)]);
    }

    #[test]
    fn select_targets_ignores_done_list_when_pipeline_cache_deleted() {
        let k1 = hex_key(1);
        let k2 = hex_key(2);
        let known = vec![(k1.clone(), 0, 16), (k2.clone(), 16, 16)];
        let by_key: HashMap<_, _> = known
            .iter()
            .enumerate()
            .map(|(i, (k, _, _))| (k.clone(), i))
            .collect();
        let early = vec![k1.clone(), k2.clone()];
        let slow = HashMap::new();
        let mut done = HashSet::new();
        done.insert(k1.clone());
        done.insert(k2.clone());
        let bad = HashSet::new();

        // Pipeline cache missing -> must NOT trust `done_keys`!
        let plan = select_targets(&known, &by_key, &early, &slow, &done, &bad, false, false, false, None);
        assert_eq!(plan.already_done, 0);
        assert_eq!(plan.todo.len(), 2);
    }

    #[test]
    fn select_targets_respects_all_again_and_limit() {
        let k1 = hex_key(1);
        let k2 = hex_key(2);
        let k3 = hex_key(3);
        let known = vec![(k1.clone(), 0, 16), (k2.clone(), 16, 16), (k3.clone(), 32, 16)];
        let by_key: HashMap<_, _> = known
            .iter()
            .enumerate()
            .map(|(i, (k, _, _))| (k.clone(), i))
            .collect();
        let early = vec![k1.clone()];
        let slow = HashMap::new();
        let mut done = HashSet::new();
        done.insert(k1.clone());
        let mut bad = HashSet::new();
        bad.insert(k2.clone());

        let plan_all = select_targets(&known, &by_key, &early, &slow, &done, &bad, true, true, false, None);
        assert_eq!(plan_all.total_selected, 3);
        assert_eq!(plan_all.already_done, 1);
        assert_eq!(plan_all.already_bad, 1);
        assert_eq!(plan_all.todo, vec![(2, k3.clone())]);

        let plan_again = select_targets(&known, &by_key, &early, &slow, &done, &bad, true, true, true, Some(2));
        assert_eq!(plan_again.already_done, 0);
        assert_eq!(plan_again.already_bad, 0);
        assert_eq!(plan_again.todo.len(), 2);
    }

    #[test]
    fn done_list_append_and_reload_roundtrip() {
        let dir = std::env::temp_dir().join(format!("victory-vk-warm-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("vk-warm-done-test.txt");
        let _ = std::fs::remove_file(&path);
        let k1 = hex_key(10);
        let k2 = hex_key(11);
        append_keys(&path, &[k1.clone(), k2.clone()]);
        append_keys(&path, &[k1.clone()]);
        let loaded = read_key_list(&path);
        assert_eq!(loaded, vec![k1, k2]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
