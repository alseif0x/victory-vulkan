//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, and [`FORMAT`] raised.

use std::path::PathBuf;
use std::sync::{Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

use victory_pipeline::{Cache, CacheKey, Converter};
use victory_shader::emit::{HostShader, RayTracing, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{Container, FourCC, HwStage, RootType, native_programs};

/// Per-shader rule digests generated at build time (`build.rs`) from
/// `victory-shader/src/emit/by_hash/*.rs` and `emit/sites/table.rs`.
mod by_hash_rules {
    include!(concat!(env!("OUT_DIR"), "/by_hash_rules.rs"));
}

/// Sentinel digest when no per-shader rule or scoped hash-list switch applies.
const NO_RULES: [u8; 32] = [0; 32];

/// The form of an entry. The fingerprint (`build.rs`) reads this file without its
/// comments, but an `encode` or `decode` change can leave old entries readable and
/// wrong: raise this when entries of the old form must not be read back.
pub(crate) const FORMAT: u32 = 2;

/// The helpers of the build script's fingerprint, tested here.
#[cfg(test)]
#[path = "../fingerprint.rs"]
mod fingerprint;

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
/// `VICTORY_SHADER_CACHE_DAYS=n` (above 0; off by default): entries not used for `n` days
/// are removed, on a thread of their own, since a folder otherwise keeps every
/// translation each translator change made.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let days = std::env::var("VICTORY_SHADER_CACHE_DAYS").ok().and_then(|v| v.trim().parse::<u64>().ok());
            // The prune starts only with the call that installs the cache: a
            // second call in the process (precompile opens it twice) would
            // walk and delete in the same folder at the same time.
            if CACHE.set(cache.clone()).is_ok()
                && let Some(days) = days.filter(|&d| d > 0)
            {
                let max_age = std::time::Duration::from_secs(days.saturating_mul(24 * 60 * 60));
                let _ = std::thread::Builder::new().name("shader cache prune".into()).spawn(move || {
                    cache.prune(max_age);
                });
            }
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// The cache folder's store, when one is open: the same content-addressed
/// store holds the DXIL of our own programs (`ours/code.rs`) under a converter
/// id of its own, so no key meets a translation's.
pub(crate) fn store() -> Option<&'static Cache> {
    CACHE.get()
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// The switches that pick the form of a translation, by name and value in its
/// key. Without them there, a run with `VICTORY_WAVE_WIDE=0` was served the
/// translations an earlier run of the same executable had cached with the
/// switch unset. Runs with `VICTORY_LOOPS_WAVE=0`, `VICTORY_LDS_FIRST_INIT=0`
/// (the water light's tests, #739), `VICTORY_LDS_INIT_HOIST=0`,
/// `VICTORY_HDR_CLAMP=0`, `VICTORY_SAMPLED_MARKS=1` or `VICTORY_DEFRAG=0` still
/// were. (Upstream's order: this list was put in it at the merge, so every
/// entry was named anew once.) The other switches the translator reads are in the key another way or
/// change no translation: the tests check each of them.
/// Switches whose values list specific shader hashes: evaluated per-container in
/// [`scoped_rules_for`] rather than mixed globally into [`build`], so adding or
/// tweaking a hash does not invalidate all ~3,200 unrelated cached shaders.
#[cfg(test)]
const SCOPED_SWITCHES: [&str; 1] = ["VICTORY_WAVE_PAIR_NOT"];

const KEYED: [&str; 46] = [
    "VICTORY_WAVE_WIDE",
    "VICTORY_WATER_VOLUME_PORTALS",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_LDS_WRITE_ONLY_OK",
    "VICTORY_LDS_LAST_RESORT",
    "VICTORY_WAVE_WIDE_FALLBACK",
    "VICTORY_WAVE_WIDE_FALLBACK_SKIP",
    "VICTORY_F16_NEAREST",
    "VICTORY_FILTER_3D",
    "VICTORY_HELPER_OWN",
    "VICTORY_FIRSTLANE_OWN",
    "VICTORY_FIRST_HALF",
    "VICTORY_STRICT_JOINS",
    "VICTORY_UNIFORM_LOADS",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_BVH_FENCES",
    "VICTORY_BVH_BOUNDS",
    "VICTORY_BVH_MISS",
    "VICTORY_NAN_SCRUB",
    "VICTORY_MEMORY_NEAR",
    "VICTORY_MESH_LINK",
    "VICTORY_QUAD_DIVERGENT",
    "VICTORY_THREAD_TICKET",
    "VICTORY_LDS_LOOP_ATOMICS",
    "VICTORY_LDS_BOUNDS",
    "VICTORY_LDS_BOUNDS_EXEMPT",
    "VICTORY_LDS_MESH_FREE",
    "VICTORY_RAW_HIGH",
    "VICTORY_LOOPS_WAVE",
    "VICTORY_LDS_FIRST_INIT",
    "VICTORY_LDS_INIT_HOIST",
    "VICTORY_HDR_CLAMP",
    "VICTORY_SAMPLED_MARKS",
    "VICTORY_DEFRAG",
    "VICTORY_SAFE_SINGLE_WAVE",
    "VICTORY_CODE_TABLE_AFTER",
    "VICTORY_CODE_TABLE_PRIVATE",
    "VICTORY_WAVE_FOLDED",
    "VICTORY_WAVE_FOLDED_ONLY",
    "VICTORY_WAVE_FOLDED_SKIP",
    "VICTORY_WAVE_PAIR",
    "VICTORY_MINMAX_NONZERO",
    "VICTORY_MED3_CLAMP",
    // Whether a program made from pieces gets the resource heap's base as a
    // root parameter (`native/pieces.rs`, `heap_views_on`): this fork's, so
    // a run with it set is not served what a run without it cached, and
    // `pieces-untranslated.bin` (keyed here too) is not shared between them.
    "VICTORY_HEAP_VIEW",
];

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a translation ([`KEYED`]).
        for name in KEYED {
            bytes.extend_from_slice(name.as_bytes());
            append_setting_value(&mut bytes, std::env::var_os(name).as_deref());
        }
        // `VICTORY_BVH_MISS` is in that list by its value, but whether rays
        // miss every node is that and the title's builder being off
        // (`victory_shader::emit::bvh_miss`). `victory play` sets the switch
        // always and the menu's RAY TRACING sets the builder: under one key
        // a run with the builder was served the translations of the runs
        // without it, and a run without it those of a run with. Keyed only
        // where the switch is set: the caches of runs without it are what
        // they were.
        if std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v == "1") {
            bytes.extend_from_slice(if victory_shader::emit::bvh_miss() { b"rays miss every node\0".as_slice() } else { b"rays walk: the builder runs\0" });
        }
        // So is whether pixel programs keep the console's early depth test
        // (`VICTORY_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if victory_shader::emit::early_depth() {
            tracing::info!(
                "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"VICTORY_EARLY_DEPTH=1");
            bytes.push(0);
        }
        // And the NaN scrub (`VICTORY_NAN_SCRUB=1`), only while it is on, as above.
        if std::env::var_os("VICTORY_NAN_SCRUB").is_some_and(|v| v == "1") {
            bytes.extend_from_slice(b"VICTORY_NAN_SCRUB=1");
            bytes.push(0);
        }
        // And sampled-slot marks (`VICTORY_SAMPLED_MARKS=1`): shaders translated
        // with root UAV `u251` (`SLOT_SAMPLED`) must never be served when the
        // switch is off, or `draw` leaves the root UAV unbound and the GPU faults.
        // (`VICTORY_SAMPLED_MARKS=ps`, pixel shaders' alone, is another translation.)
        if victory_shader::emit::sampled_marks_pixel_only() {
            bytes.extend_from_slice(b"VICTORY_SAMPLED_MARKS=ps");
            bytes.push(0);
        } else if victory_shader::emit::sampled_marks_on() {
            bytes.extend_from_slice(b"VICTORY_SAMPLED_MARKS=1");
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        // Ray-tracing node tests answering no hit (`VICTORY_BVH_NO_HIT=1`,
        // opt-in; off by default and never active with `VICTORY_BVH_BUILDER=1`).
        // Keyed only when active so default full-traversal caches stay valid.
        if victory_shader::emit::bvh_no_hit() {
            bytes.extend_from_slice(b"VICTORY_BVH_NO_HIT=1\0");
        }
        // Renderer port 5 (`VICTORY_PORT_CBV=1`): constant buffers read as raw
        // bytes. Only when on, so the translations cached without it keep
        // their key.
        if victory_shader::emit::constants_raw() {
            bytes.extend_from_slice(b"VICTORY_PORT_CBV=1");
        }
        // Opt-in DXIL loop shaping (`LARP_LOOP_SHAPE*`, off by default):
        // no-op when unset so default cache keys stay unchanged.
        victory_shader::emit::loop_shape_fingerprint(&mut bytes);
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// Unset can select a built-in policy while an explicitly empty value opts out.
/// Encode presence separately. Environment values cannot contain a NUL.
fn append_setting_value(bytes: &mut Vec<u8>, value: Option<&std::ffi::OsStr>) {
    bytes.push(b'=');
    bytes.push(u8::from(value.is_some()));
    if let Some(value) = value {
        bytes.extend_from_slice(value.as_encoded_bytes());
    }
    bytes.push(0);
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// What names a container that did not translate, for the list of them that
/// pipelines from pieces keep between runs (`pipeline::pieces`): the
/// container's BLAKE3 under the translator's identity ([`build`]) and any
/// per-shader scoped rules ([`scoped_rules_for`]), so that a changed translator,
/// setting, or per-hash rule never meets an entry of an older one.
/// Hashes only: nothing of the title's bytes goes into the list.
pub(crate) fn untranslated_key(container: &[u8]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&build());
    let rules = scoped_rules_for(container);
    if rules != NO_RULES {
        hash.update(b"scoped-rules\0");
        hash.update(&rules);
    }
    hash.update(blake3::hash(container).as_bytes());
    *hash.finalize().as_bytes()
}

/// FNV-1a 64-bit hash of a program's stored GFX10 code (matches `by_hash::code_key`).
fn code_key_fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Whether `list` (comma/space/semicolon-separated hex prefixes) matches `hex`.
fn listed_hash(list: &str, hex: &str) -> bool {
    list.split([',', ' ', ';'])
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .any(|h| hex.starts_with(h.to_ascii_lowercase().as_str()))
}

/// Per-shader rule digest for `container` from `by_hash/` + `sites/table.rs`
/// (`by_hash_rules::BY_HASH_RULES`) and [`SCOPED_SWITCHES`].
/// Returns [`NO_RULES`] when no per-shader rule or scoped switch applies,
/// preserving exact backwards-compatible cache keys for unaffected shaders.
fn scoped_rules_for(container: &[u8]) -> [u8; 32] {
    static PAIR_NOT: OnceLock<String> = OnceLock::new();
    let pair_not = PAIR_NOT.get_or_init(|| std::env::var("VICTORY_WAVE_PAIR_NOT").unwrap_or_default());
    scoped_rules_with(by_hash_rules::BY_HASH_RULES, pair_not, container)
}

fn scoped_rules_with(table: &[(u64, [u8; 32])], pair_not: &str, container: &[u8]) -> [u8; 32] {
    let has_pair_not = !pair_not.trim().is_empty();
    if table.is_empty() && !has_pair_not {
        return NO_RULES;
    }
    let container_hash = blake3::hash(container);
    let mut hasher = blake3::Hasher::new();
    let mut any = false;

    if !table.is_empty() {
        let mut first = [0u8; 8];
        first.copy_from_slice(&container_hash.as_bytes()[..8]);
        let ch64 = u64::from_be_bytes(first);
        if let Ok(idx) = table.binary_search_by_key(&ch64, |&(k, _)| k) {
            hasher.update(&1u64.to_le_bytes());
            hasher.update(&table[idx].1);
            any = true;
        }
        if let Ok(parsed) = Container::parse(container) {
            if let Some(dxil) = parsed.part(FourCC::DXIL) {
                let dh = blake3::hash(dxil.data);
                let mut df = [0u8; 8];
                df.copy_from_slice(&dh.as_bytes()[..8]);
                let dh64 = u64::from_be_bytes(df);
                if dh64 != ch64
                    && let Ok(idx) = table.binary_search_by_key(&dh64, |&(k, _)| k)
                {
                    hasher.update(&2u64.to_le_bytes());
                    hasher.update(&table[idx].1);
                    any = true;
                }
                if let Ok(programs) = native_programs(dxil.data) {
                    for prog in programs {
                        let ck = code_key_fnv1a(&prog.code);
                        if let Ok(idx) = table.binary_search_by_key(&ck, |&(k, _)| k) {
                            hasher.update(&3u64.to_le_bytes());
                            hasher.update(&ck.to_le_bytes());
                            hasher.update(&table[idx].1);
                            any = true;
                        }
                    }
                }
            }
        }
    }

    if has_pair_not {
        let hex = container_hash.to_hex();
        if listed_hash(pair_not, hex.as_str()) {
            hasher.update(&4u64.to_le_bytes());
            hasher.update(b"VICTORY_WAVE_PAIR_NOT=1\0");
            any = true;
        }
    }

    if any {
        *hasher.finalize().as_bytes()
    } else {
        NO_RULES
    }
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs. The answer is this call's own
/// (other threads' translations do not change it), and "not there" when no
/// cache folder is open: nothing was kept then.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let done = looked_up(container).map(|(_, there)| there);
    // A container from pieces that does not translate goes into the list a
    // run refuses from (`pipeline::pieces`), as a run's own failure does:
    // the first run then refuses it at once instead of translating it again
    // on the title's thread. Nothing is written unless the run refuses.
    if done.is_err() {
        crate::pipeline::pieces::note_untranslated(container);
    }
    done
}

/// Whether the cache holds an entry for `container` under the key a run
/// with these settings on this card asks for, without translating it. The
/// host is opened first, as [`precompile`] does: what it tells the
/// translator is part of the key ([`build`]).
///
/// Only the entry's name is looked at. It is not decoded: one that does not
/// read back is translated by the run, as before. Nor is the list of static
/// samplers told (`pipeline::samplers::know`): it was written when the
/// entry was made.
pub fn cached_already(container: &[u8]) -> bool {
    let _ = crate::host::host();
    CACHE.get().is_some_and(|cache| {
        let path = entry(cache, &build(), container);
        let found = path.is_file();
        // A shader the precompile asks for counts as used, so the prune
        // (`VICTORY_SHADER_CACHE_DAYS`) does not take it after it was counted.
        if found {
            Cache::mark_used(&path);
        }
        found
    })
}

/// Where a container's translation is kept under the settings of this run,
/// worked out once. A tool that asks about a container more than once
/// (is it there, did it fail before, translate it) takes this and asks with
/// it, instead of hashing the container again for each question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderKey(CacheKey);

/// The key of `container`'s translation: the same one [`precompile`] and a
/// run look it up by. The host is opened first, as [`cached_already`] does.
/// Hashes the container once, in place (no copy of it is made).
pub fn shader_key(container: &[u8]) -> ShaderKey {
    let _ = crate::host::host();
    ShaderKey(key_of(&build(), container))
}

/// [`cached_already`] for a key made by [`shader_key`]: only the entry's
/// name is looked at.
pub fn key_cached(key: &ShaderKey) -> bool {
    CACHE.get().is_some_and(|cache| cache.path_for(&key.0).is_file())
}

/// Why `container` did not translate in an earlier run, when that was kept
/// (`VICTORY_SHADER_FAILS=1`, see [`failures_remembered`]) and no entry has
/// been made since: the reason as that run gave it. A container from pieces
/// goes into the list a run refuses from, as [`precompile`] does for one
/// that fails now.
pub fn known_failure(container: &[u8], key: &ShaderKey) -> Option<String> {
    if !failures_remembered() {
        return None;
    }
    let reason = read_failure(CACHE.get()?, &key.0)?;
    crate::pipeline::pieces::note_untranslated(container);
    Some(reason)
}

/// Makes the cache's 256 folders now, so that no entry written after this
/// has to look for its own (`victory precompile` writes thousands).
pub fn prepare_cache_folders() {
    if let Some(cache) = CACHE.get() {
        cache.prepare_folders();
    }
}

/// A container that gives the same translation as another already named
/// `key` (see `victory_shader::canon`): its key, and its bytes for the
/// names a failure goes into the list of pieces by.
pub struct Twin<'a> {
    pub container: &'a [u8],
    pub key: &'a ShaderKey,
}

/// What [`precompile_keyed`] came to.
pub struct Precompiled {
    /// The lead container's answer, as [`precompile`] gives it.
    pub outcome: Result<bool, String>,
    /// For each twin given, whether its entry is there now: made from the
    /// lead's bytes, or (when checking) by its own translation. A twin left
    /// `false` was not made, and is the caller's to translate.
    pub copied: Vec<bool>,
    /// Twins whose own translation, made to check, did not give the lead's
    /// bytes or did not translate at all.
    pub different: usize,
    /// When checking: for each twin, why its own translation was refused
    /// (`None` where it translated). Empty when not checking.
    pub refused: Vec<Option<String>>,
}

/// [`precompile`] for a container whose key and hash the caller has already
/// (`key` is [`shader_key`]`(container)`, `hash` its BLAKE3), with `twins`:
/// containers known to translate to the same bytes. The lead is translated
/// once and its encoded bytes are published under every twin's key as well;
/// a lead that does not translate fails every twin the same way, under the
/// same keys. With `verify` every twin is translated by itself instead and
/// compared with the lead's bytes (`different` counts those that were not
/// equal), which is how a grouping is checked before it is trusted.
///
/// Runs on a precompile worker: the translations and the files written are
/// outside every lock.
pub fn precompile_keyed(
    container: &[u8],
    key: &ShaderKey,
    hash: &[u8; 32],
    twins: &[Twin<'_>],
    verify: bool,
) -> Precompiled {
    let _ = crate::host::host();
    // (the lead's bytes are kept only when a twin is to be made from them)
    let lead = variant_with(container, None, false, Some((key, hash)), !twins.is_empty());
    // A container from pieces that does not translate goes into the list a
    // run refuses from, as in [`precompile`].
    if lead.is_err() {
        crate::pipeline::pieces::note_untranslated(container);
    }
    // A twin translated for the check is kept apart from the lead's.
    finish_group(CACHE.get(), lead, twins, verify, |twin| {
        let own_hash = *blake3::hash(twin.container).as_bytes();
        variant_with(twin.container, None, false, Some((twin.key, &own_hash)), true)
    })
}

/// What [`precompile_keyed`] does with the lead's answer: the twins' share
/// of it. `own` translates a twin by itself (for the check).
fn finish_group(
    cache: Option<&Cache>,
    lead: Result<Made, String>,
    twins: &[Twin<'_>],
    verify: bool,
    own: impl Fn(&Twin<'_>) -> Result<Made, String>,
) -> Precompiled {
    let mut result = Precompiled {
        outcome: Ok(false),
        copied: vec![false; twins.len()],
        different: 0,
        refused: Vec::new(),
    };
    // Checking: every twin is translated by itself whatever the lead came
    // to, so that a key that leaves out something a translation depends on
    // shows (a twin that fails where the lead gave bytes, or the reverse).
    // Each twin's own translation writes its own entry or note, and none is
    // left to the caller afterwards.
    if verify {
        // The lead's bytes, when it made some of its own to compare with.
        let lead_bytes = match &lead {
            Ok(made) => {
                result.outcome = Ok(made.there);
                made.encoded.as_deref()
            }
            Err(why) => {
                result.outcome = Err(why.clone());
                None
            }
        };
        for (n, twin) in twins.iter().enumerate() {
            let theirs = own(twin);
            result.copied[n] = true;
            result.refused.push(theirs.as_ref().err().cloned());
            let same = match (&lead, &theirs) {
                // Neither translates: the same answer.
                (Err(_), Err(_)) => true,
                (Err(_), Ok(_)) | (Ok(_), Err(_)) => false,
                // Bytes can be compared only when both were made here (the
                // other may have been found there already).
                (Ok(_), Ok(made)) => match (lead_bytes, made.encoded.as_deref()) {
                    (Some(a), Some(b)) => a == b,
                    _ => true,
                },
            };
            if theirs.is_err() {
                crate::pipeline::pieces::note_untranslated(twin.container);
            }
            if !same {
                result.different += 1;
            }
        }
        return result;
    }
    let lead = match lead {
        Ok(lead) => lead,
        Err(why) => {
            // The lead and each twin go into the list as `precompile` puts a
            // failing container there (the lead's own entry was done where it
            // failed), and the failure is kept under each twin's key too.
            for twin in twins {
                crate::pipeline::pieces::note_untranslated(twin.container);
                if let Some(cache) = cache {
                    remember_failure(cache, &twin.key.0, &why);
                }
            }
            result.outcome = Err(why);
            return result;
        }
    };
    result.outcome = Ok(lead.there);
    // Found there by the time this translation looked (another process made
    // it): no bytes of ours, and the twins are the caller's to make.
    let Some(bytes) = lead.encoded.as_deref() else { return result };
    for (n, twin) in twins.iter().enumerate() {
        if let Some(cache) = cache {
            match cache.store(&twin.key.0, bytes) {
                Ok(()) => result.copied[n] = true,
                Err(error) => tracing::debug!(%error, "twin shader translation not cached"),
            }
        }
    }
    result
}

/// Whether a container that did not translate is remembered between runs
/// (`VICTORY_SHADER_FAILS=1`, off unless it is `1`, read once): a note
/// beside where its entry would be, written when the translator itself
/// refuses it. With the switch on, a run and a precompile that meet the note
/// do not translate the container again; the notes are written either way, so
/// that turning it on finds them. Not a translation, so not in the key: it
/// changes only whether a refusal is looked up or made again.
fn failures_remembered() -> bool {
    #[cfg(windows)]
    {
        crate::asked_for!("VICTORY_SHADER_FAILS")
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The note's name after the entry's.
const FAIL_SUFFIX: &str = ".fail";
/// The note's magic.
const FAIL_MAGIC: &[u8; 4] = b"VSF1";
/// A reason longer than this is not kept (and a note claiming one is not read).
const FAIL_MAX: usize = 1 << 20;

/// The note's bytes: magic, the reason's length (little-endian u32), the reason.
fn encode_failure(reason: &str) -> Option<Vec<u8>> {
    let len = u32::try_from(reason.len()).ok().filter(|&n| n as usize <= FAIL_MAX)?;
    let mut out = Vec::with_capacity(8 + reason.len());
    out.extend_from_slice(FAIL_MAGIC);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(reason.as_bytes());
    Some(out)
}

/// The reason in a note, when the note is whole: the magic, a length that
/// is the rest of the file exactly, valid text. A note cut short by a crash
/// or damaged is no note (it is written whole and renamed into place, so
/// only another program could have made one).
fn decode_failure(bytes: &[u8]) -> Option<String> {
    let rest = bytes.strip_prefix(FAIL_MAGIC.as_slice())?;
    let (len, reason) = rest.split_first_chunk::<4>()?;
    let len = u32::from_le_bytes(*len) as usize;
    if len > FAIL_MAX || reason.len() != len {
        return None;
    }
    std::str::from_utf8(reason).ok().map(str::to_owned)
}

/// The reason kept for `key`, if a whole note is there.
fn read_failure(cache: &Cache, key: &CacheKey) -> Option<String> {
    decode_failure(&std::fs::read(cache.path_beside(key, FAIL_SUFFIX)).ok()?)
}

/// Keeps `reason` for `key`, unless a note is there already. Only for a
/// refusal by the translator itself: never for a file that could not be
/// written or read, nor a panic, which say nothing of the container. Any
/// failure to write it is ignored (a folder that cannot be written has no
/// notes, and the container is translated again as before).
fn remember_failure(cache: &Cache, key: &CacheKey, reason: &str) {
    if cache.path_beside(key, FAIL_SUFFIX).is_file() {
        return;
    }
    let Some(note) = encode_failure(reason) else { return };
    if let Err(error) = cache.store_beside(key, FAIL_SUFFIX, &note) {
        tracing::debug!(%error, "shader failure not kept");
    }
}

/// The file the cache keeps `container`'s translation in under the key a run
/// with these settings on this card asks for, written or not; `None` when no
/// cache folder is open. Opens the host first, as [`cached_already`] does,
/// since what it tells the translator is part of the key. For
/// `victory bench shaders`, which reads back the entry a translation made to
/// record its size and hash.
pub fn entry_path(container: &[u8]) -> Option<PathBuf> {
    let _ = crate::host::host();
    CACHE.get().map(|cache| entry(cache, &build(), container))
}

/// The stage and the DXIL size an encoded cache entry holds, or `None` when
/// it does not decode: the entry's own reader, so that a tool needs no second
/// copy of the layout.
pub fn entry_facts(bytes: &[u8]) -> Option<(String, usize)> {
    decode(bytes).map(|shader| (format!("{:?}", shader.stage), shader.dxil.len()))
}

/// Whether the host's Direct3D 12 device opens, or in a plain sentence why
/// not. Without a device the translator keeps its default host facts (wave
/// width, view heap limit): translations would go under keys that no run on
/// this PC asks for.
pub fn host_ready() -> Result<(), String> {
    if crate::host::host().is_none() {
        return Err(
            "no Direct3D 12 device could be opened: shaders translated now would be stored under keys no run of the game looks up"
                .to_owned(),
        );
    }
    Ok(())
}

/// Whether translating ahead of a run can be of any use here, or in a
/// plain sentence why not. Opens the host, as [`precompile`] does.
pub fn precompile_ready() -> Result<(), String> {
    host_ready()?;
    // Without a folder each shader would translate and be thrown away.
    if CACHE.get().is_none() {
        return Err(
            "the shader cache folder is not open (it was not named, or could not be made): nothing translated now would be kept"
                .to_owned(),
        );
    }
    Ok(())
}

/// Translations the pipeline workers run at once, when
/// `VICTORY_TRANSLATE_JOBS` is set: `n`, or `auto` for the host's
/// processors less the title's (an Xbox Series title has 7 cores, 14
/// threads), at least one. Unset, the workers translate as many as they
/// are. The title's own threads never wait here: a draw that asks for a
/// shader first translates it at once.
const TITLE_THREADS: usize = 14;

struct Turns {
    limit: usize,
    busy: Mutex<usize>,
    free: Condvar,
}

struct Turn<'a>(&'a Turns);

impl Turns {
    fn new(limit: usize) -> Self {
        Self { limit: limit.max(1), busy: Mutex::new(0), free: Condvar::new() }
    }

    fn take(&self) -> Turn<'_> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        while *busy >= self.limit {
            busy = self.free.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
        *busy += 1;
        Turn(self)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        self.0.free.notify_one();
    }
}

/// A turn to translate when this is a pipeline worker (`pipeline::make`)
/// and `VICTORY_TRANSLATE_JOBS` asks for a limit.
fn worker_turn() -> Option<Turn<'static>> {
    static TURNS: OnceLock<Option<Turns>> = OnceLock::new();
    if !std::thread::current().name().is_some_and(|n| n.starts_with("victory-pipelines-")) {
        return None;
    }
    let turns = TURNS.get_or_init(|| {
        let asked = std::env::var("VICTORY_TRANSLATE_JOBS").ok()?;
        let processors = std::thread::available_parallelism().map_or(2, |n| n.get());
        let limit = match asked.trim() {
            "auto" => processors.saturating_sub(TITLE_THREADS),
            n => n.parse().ok()?,
        };
        tracing::info!(limit = limit.max(1), "translations at once on the pipeline workers");
        Some(Turns::new(limit))
    });
    turns.as_ref().map(Turns::take)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    looked_up(container).map(|(shader, _)| shader)
}

/// [`host_shader`], and whether the translation came from the cache: the
/// one way to a translation, for a run and for the tools that translate
/// ahead of one, so both meet the same entries.
fn looked_up(container: &[u8]) -> Result<(HostShader, bool), String> {
    shader_variant_as(container, None, false)
}

pub(crate) enum MeshLink<'a> {
    Pixel { masked: bool },
    Mesh(Option<&'a [u8]>),
}

pub(crate) fn linked_shader(container: &[u8], link: MeshLink<'_>) -> Result<HostShader, String> {
    shader_variant(container, Some(link))
}

/// The translation of a pixel shader container for draws under the
/// console's sample mask (`victory_shader::emit::with_pixel_mask`), cached
/// apart from its plain one.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn host_shader_masked(container: &[u8]) -> Result<HostShader, String> {
    shader_variant_as(container, None, true).map(|(shader, _)| shader)
}

fn shader_variant(container: &[u8], link: Option<MeshLink<'_>>) -> Result<HostShader, String> {
    shader_variant_as(container, link, false).map(|(shader, _)| shader)
}

fn variant_masked(link: Option<&MeshLink<'_>>, masked: bool) -> bool {
    masked || matches!(link, Some(MeshLink::Pixel { masked: true }))
}

fn variant_key(
    base: [u8; 32],
    link: Option<&MeshLink<'_>>,
    masked: bool,
) -> [u8; 32] {
    let masked = variant_masked(link, masked);
    let mut key = base;
    if let Some(link) = link {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        match link {
            MeshLink::Pixel { .. } => {
                hasher.update(b"linked pixel");
            }
            MeshLink::Mesh(pixel) => {
                hasher.update(b"linked mesh");
                if let Some(pixel) = pixel {
                    hasher.update(pixel);
                }
            }
        }
        key = *hasher.finalize().as_bytes();
    }
    if masked {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        hasher.update(b"pixel-mask");
        key = *hasher.finalize().as_bytes();
    }
    key
}

/// The translation of a variant, and whether it came from the cache.
fn shader_variant_as(container: &[u8], link: Option<MeshLink<'_>>, masked: bool) -> Result<(HostShader, bool), String> {
    variant_with(container, link, masked, None, false).map(|made| (made.shader, made.there))
}

/// What [`variant_with`] gives: the translation, whether it came from the
/// cache, and (when asked, and made now) the bytes it was kept as.
struct Made {
    shader: HostShader,
    there: bool,
    encoded: Option<Vec<u8>>,
}

/// [`shader_variant_as`], for a caller that has the plain variant's key and
/// the container's hash already (`known`: both are only for the plain one),
/// and that may want the encoded bytes of a translation made now (`keep`).
fn variant_with(
    container: &[u8],
    link: Option<MeshLink<'_>>,
    masked: bool,
    known: Option<(&ShaderKey, &[u8; 32])>,
    keep: bool,
) -> Result<Made, String> {
    let masked = variant_masked(link.as_ref(), masked);
    debug_assert!(known.is_none() || (link.is_none() && !masked), "a known key is the plain variant's");
    use victory_shader::emit;
    // (The container's name as run logs give it, for the settings that name programs.)
    let translate = |c: &[u8]| {
        let _turn = worker_turn();
        let hash = match known {
            Some((_, hash)) => blake3::Hash::from_bytes(*hash).to_hex(),
            None => blake3::hash(c).to_hex(),
        };
        let run = || match &link {
            None => emit::translate(c),
            Some(MeshLink::Pixel { .. }) => emit::link_pixel(c),
            Some(MeshLink::Mesh(pixel)) => emit::link_mesh(c, *pixel),
        };
        emit::with_program(&hash[..16], || {
            let out = if masked { emit::with_pixel_mask(run) } else { run() };
            // (The programs still held to their header's LDS size, to find the face ones
            // missing from the exempt list.)
            #[cfg(feature = "diagnostics")]
            if emit::lds_clamped() > 0 {
                tracing::info!(
                    shader = %&hash[..16],
                    accesses = emit::lds_clamped(),
                    mesh = emit::lds_clamped_mesh(),
                    "LDS bounds kept"
                );
            }
            out
        })
        .map_err(|e| e.to_string())
    };
    let made = match CACHE.get() {
        Some(cache) => {
            let key = match known {
                Some((key, _)) => key.0,
                None => key_of(&variant_key(build(), link.as_ref(), masked), container),
            };
            cached_keyed(cache, &key, container, translate, keep, failures_remembered())?
        }
        // No folder: translated, and kept nowhere.
        None => Made { shader: translate(container)?, there: false, encoded: None },
    };
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&made.shader.static_samplers);
    Ok(made)
}

/// The cache entry's converter: the container in, the encoded translation
/// out, retaining the shader for the caller. (The entry's key is made
/// beside it, from the build and the container: [`key_of`].)
struct Translate<F> {
    translate: F,
    produced: Mutex<Option<HostShader>>,
    /// Whether the encoded bytes are kept for the caller too.
    keep: bool,
    kept: Mutex<Option<Vec<u8>>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        let shader = (self.translate)(input).map_err(anyhow::Error::msg)?;
        let encoded = encode(&shader);
        // An entry that a run would not read back is not made: the
        // translation fails here, where it is known, and is kept as a
        // failure like any other.
        if decode(&encoded).is_none() {
            anyhow::bail!("the translation does not read back from its cache entry");
        }
        if self.keep {
            *self.kept.lock().unwrap_or_else(|e| e.into_inner()) = Some(encoded.clone());
        }
        *self.produced.lock().unwrap_or_else(|e| e.into_inner()) = Some(shader);
        Ok(encoded)
    }
}

/// The key of the translation of `container` under `build` and any per-shader
/// scoped rules (`scoped_rules_for(container)`): worked out from the pieces so
/// the container is hashed where it lies, not copied behind the build first.
///
/// When no scoped rule applies (`NO_RULES`), the key is identical to the legacy
/// `[build, container]` form for full backwards compatibility with warm caches.
fn key_of(build: &[u8; 32], container: &[u8]) -> CacheKey {
    key_of_with_rules(build, &scoped_rules_for(container), container)
}

fn key_of_with_rules(build: &[u8; 32], rules: &[u8; 32], container: &[u8]) -> CacheKey {
    let converter = Translate {
        translate: |_: &[u8]| Err::<HostShader, String>(String::new()),
        produced: Mutex::new(None),
        keep: false,
        kept: Mutex::new(None),
    };
    if rules == &NO_RULES {
        CacheKey::from_parts(&converter, &[&build[..], container])
    } else {
        CacheKey::from_parts(&converter, &[&build[..], b"scoped-rules\0", &rules[..], container])
    }
}

/// Where the cache keeps the translation of `container` under `build`,
/// made or not: the file [`cached`] reads and writes.
fn entry(cache: &Cache, build: &[u8; 32], container: &[u8]) -> PathBuf {
    cache.path_for(&key_of(build, container))
}

/// The translation of `container` under `build`, and whether it came from
/// the cache (false when `translate` ran for it now).
#[cfg(test)]
fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<(HostShader, bool), String> {
    cached_keyed(cache, &key_of(build, container), container, translate, false, false).map(|made| (made.shader, made.there))
}

/// [`cached`] under a key already made, which may also keep the bytes of a
/// translation made now (`keep`). A container the translator refused is kept
/// as refused ([`remember_failure`]) and, when `refusals` (`VICTORY_SHADER_FAILS=1`),
/// not translated again while that note stands.
fn cached_keyed(
    cache: &Cache,
    key: &CacheKey,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    keep: bool,
    refusals: bool,
) -> Result<Made, String> {
    let mut converter = Translate {
        translate,
        produced: Mutex::new(None),
        keep,
        kept: Mutex::new(None),
    };
    let path = cache.path_for(key);
    if let Some(shader) = std::fs::read(&path).ok().and_then(|bytes| decode(&bytes)) {
        if !victory_shader::emit::sampled_marks_on() && shader.root_uavs.contains(&victory_shader::emit::SLOT_SAMPLED) {
            tracing::debug!(
                path = %path.display(),
                "shader cache entry carries SLOT_SAMPLED while VICTORY_SAMPLED_MARKS=0; translating again"
            );
            let _ = std::fs::remove_file(&path);
        } else {
            HITS.fetch_add(1, Ordering::Relaxed);
            // The entry was read here, not through `get_or_convert`: mark it used.
            Cache::mark_used(&path);
            tracing::debug!(path = %path.display(), "shader from the cache");
            return Ok(Made { shader, there: true, encoded: None });
        }
    }
    // Refused before, under this very key (the translator and its settings
    // are in it): the same refusal, without the translation.
    if refusals
        && let Some(reason) = read_failure(cache, key)
    {
        tracing::debug!(path = %path.display(), "shader refused in an earlier run");
        return Err(reason);
    }

    let published = cache.convert_and_store(key, &converter, container);
    if let Some(shader) = converter.produced.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
        MISSES.fetch_add(1, Ordering::Relaxed);
        match published {
            Ok(()) => tracing::debug!(path = %path.display(), "shader translated and cached"),
            Err(error) => tracing::debug!(path = %path.display(), %error, "shader translated, cache write failed"),
        }
        let encoded = converter.kept.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        return Ok(Made { shader, there: false, encoded });
    }
    // No shader retained: the converter itself refused (the write is after
    // it), so the reason is the translator's and is kept. A panic never gets
    // here, and a file that could not be written has a shader above.
    let reason = format!("{:#}", published.expect_err("successful conversion retains its shader"));
    remember_failure(cache, key, &reason);
    Err(reason)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Exact VSH1 serialized size: ten fixed words, byte payloads and records.
fn encoded_len(s: &HostShader) -> usize {
    40 + s.dxil.len()
        + 16 * s.user_data.len()
        + 16 * s.samplers.len()
        + 40 * s.static_samplers.len()
        + s.root_cbvs.len()
        + s.root_srvs.len()
        + s.root_uavs.len()
        + 20 * s.root_indexed_views.len()
        // Where its walks of the title's ray tracing structures run (`encode`'s last two dwords).
        + 4 * s.ray_tracing.words().len()
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    // Allocate once; avoid growing and copying a potentially large DXIL
    // payload when its metadata is appended.
    let mut out = Vec::with_capacity(encoded_len(s));
    out.extend_from_slice(MAGIC);
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    // Where its walks of the title's ray tracing structures run (two dwords).
    for value in s.ray_tracing.words() {
        word(&mut out, value);
    }
    // Last, and only when present: program constant table dwords.
    if !s.code_table.is_empty() {
        word(&mut out, s.code_table.len() as u32);
        for &v in &s.code_table {
            word(&mut out, v);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        // Reject impossible record counts before allocation or iteration.
        // Division avoids overflow even when a corrupt count is u32::MAX.
        fn count(&mut self, stride: usize) -> Option<usize> {
            let n = self.word()? as usize;
            (n <= self.0.len() / stride).then_some(n)
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.count(16)?;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.count(16)?;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.count(40)?;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.count(20)?;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    // (an entry written before the walks were noted ends here: refused)
    let ray_tracing = RayTracing::from_words([r.word()?, r.word()?])?;
    let mut code_table = Vec::new();
    if !r.0.is_empty() {
        let n = r.count(4)?;
        code_table.reserve(n.min(1 << 16));
        for _ in 0..n {
            code_table.push(r.word()?);
        }
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        code_table,
        ray_tracing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            code_table: vec![7, 0xdead_beef],
            ray_tracing: RayTracing::Emulated(RayTracing::NOT_RECOGNISED),
        }
    }

    #[test]
    fn unset_and_empty_settings_do_not_reuse_a_cached_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let runs = AtomicU64::new(0);
        let mut outputs = Vec::new();
        for setting in [Some(""), None, Some("skip-one"), None, Some("")] {
            let mut input = b"setting".to_vec();
            append_setting_value(&mut input, setting.map(std::ffi::OsStr::new));
            let build = blake3::hash(&input);
            let result = cached(&cache, build.as_bytes(), b"synthetic", |_| {
                runs.fetch_add(1, Ordering::Relaxed);
                let mut value = shader();
                value.dxil.push(match setting { None => 0, Some("") => 1, _ => 2 });
                Ok(value)
            }).unwrap();
            outputs.push(*result.0.dxil.last().unwrap());
        }
        assert_eq!(outputs, [1, 0, 2, 0, 1]);
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn nv06_linked_pixel_mask_cache_identity() {
        let base = [7u8; 32];

        let linked = MeshLink::Pixel { masked: false };
        let linked_masked = MeshLink::Pixel { masked: true };
        let depth_only = MeshLink::Mesh(None);
        let paired_a = MeshLink::Mesh(Some(b"synthetic pixel A"));
        let paired_b = MeshLink::Mesh(Some(b"synthetic pixel B"));

        assert!(!variant_masked(None, false));
        assert!(variant_masked(None, true));
        assert!(!variant_masked(Some(&linked), false));
        assert!(variant_masked(Some(&linked_masked), false));
        assert!(!variant_masked(Some(&depth_only), false));

        let keys = [
            variant_key(base, None, false),
            variant_key(base, None, true),
            variant_key(base, Some(&linked), false),
            variant_key(base, Some(&linked_masked), false),
            variant_key(base, Some(&depth_only), false),
            variant_key(base, Some(&paired_a), false),
            variant_key(base, Some(&paired_b), false),
        ];

        let distinct: std::collections::HashSet<_> =
            keys.iter().collect();

        assert_eq!(distinct.len(), keys.len());
        assert_eq!(keys[0], base);

        // Existing linked-pixel cache keys remain unchanged.
        let mut hash = blake3::Hasher::new();
        hash.update(&base);
        hash.update(b"linked pixel");
        assert_eq!(keys[2], *hash.finalize().as_bytes());

        // The linked and masked modes compose into a distinct key.
        let mut hash = blake3::Hasher::new();
        hash.update(&keys[2]);
        hash.update(b"pixel-mask");
        assert_eq!(keys[3], *hash.finalize().as_bytes());

        assert_eq!(
            keys[3],
            variant_key(base, Some(&linked_masked), true)
        );
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok((shader(), false)));
        assert_eq!(cached(&cache, &build, container, translate), Ok((shader(), true)));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok((shader(), false)));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok((shader(), false)));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok((shader(), true)));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    /// No more than the limit translate at once, and every one gets a turn.
    #[test]
    fn turns_hold_the_limit() {
        use std::sync::atomic::AtomicU32;
        let turns = &Turns::new(3);
        let (now, most) = (&AtomicU32::new(0), &AtomicU32::new(0));
        std::thread::scope(|s| {
            for _ in 0..12 {
                s.spawn(move || {
                    for _ in 0..20 {
                        let _turn = turns.take();
                        most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                        std::thread::yield_now();
                        now.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!((1..=3).contains(&most.load(Ordering::SeqCst)));
        assert_eq!(*turns.busy.lock().unwrap(), 0);
        assert_eq!(Turns::new(0).limit, 1);
    }

    #[test]
    fn unreplaceable_cache_entry_still_yields_the_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7; 32];
        let container = b"synthetic shader";
        assert_eq!(cached(&cache, &build, container, |_| Ok(shader())), Ok((shader(), false)));
        let path = walk(dir.path()).pop().expect("published cache entry");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let runs = AtomicU64::new(0);
        assert_eq!(cached(&cache, &build, container, |_| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        }), Ok((shader(), false)));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert!(path.is_dir());
        assert!(walk(dir.path()).is_empty());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else if e.file_name() != "touched-since" {
                // (The marker the cache makes in its folder is no entry.)
                files.push(e.path());
            }
        }
        files
    }

    /// What a tool translates ahead of a run is the entry the run then
    /// reads: one file, named by the build and the container, found by
    /// name alone before and after it is made.
    #[test]
    fn an_entry_made_ahead_is_the_one_a_run_looks_up() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        // Nothing yet, and looking does not translate or make anything.
        let file = entry(&cache, &build, container);
        assert!(!file.is_file());
        assert_eq!(runs.load(Ordering::Relaxed), 0);
        assert!(walk(dir.path()).is_empty());

        // Ahead of the run: translated once, kept in exactly that file.
        assert_eq!(cached(&cache, &build, container, translate), Ok((shader(), false)));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert!(file.is_file());
        assert_eq!(walk(dir.path()), [file.clone()]);
        assert_eq!(entry(&cache, &build, container), file);

        // The run: the same translation, from that file, with no second
        // translation and no second file.
        assert_eq!(cached(&cache, &build, container, translate), Ok((shader(), true)));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert_eq!(walk(dir.path()), [file.clone()]);

        // Another build (translator, switch or card) or another container
        // has an entry of its own, not made yet.
        let other = entry(&cache, &[8; 32], container);
        assert_ne!(other, file);
        assert!(!other.is_file());
        let other = entry(&cache, &build, b"another container");
        assert_ne!(other, file);
        assert!(!other.is_file());
    }

    /// A switch the translator reads either goes into the key or is known
    /// not to change a translation: one added there without a place here
    /// fails this, instead of serving one setting's translations to the
    /// other.
    #[test]
    fn every_switch_of_the_translator_is_keyed_or_named() {
        // Keyed by the value their own reader gives ([`build`]: the loop
        // limit, the group barriers, the early depth test, the clean-up
        // passes), and `VICTORY_RDNA_FLOAT` among the host's facts
        // (`host_settings`).
        // From upstream: the node tests' no-hit and the title's builder are
        // keyed by what `bvh_no_hit` and `bvh_miss` answer, and the
        // constants port only when it is on.
        const OWN_READER: [&str; 10] = [
            "VICTORY_BVH_BUILDER",
            "VICTORY_BVH_NO_HIT",
            "VICTORY_RT_NATIVE",
            "VICTORY_RT_HW",
            "VICTORY_PORT_CBV",
            "VICTORY_EARLY_DEPTH",
            "VICTORY_GROUP_SYNC",
            "VICTORY_RDNA_FLOAT",
            "VICTORY_SHADER_LOOP_LIMIT",
            "VICTORY_SHADER_OPT",
        ];
        // Read where each is used: none of these changes what `translate`
        // gives for a container.
        const NOT_A_TRANSLATION: [&str; 20] = [
            // Upstream's: the folded programs written out beside a
            // translation, and a test that asks for a hardware card.
            "VICTORY_FOLD_DUMP",
            "VICTORY_REQUIRE_HW_GPU",
            // Which card the device is made on, and the software one: what
            // the card then tells the translator is keyed (`host_settings`).
            "VICTORY_ADAPTER",
            "VICTORY_WARP",
            // The debug layer of the translator's own test device.
            "VICTORY_D3D12_DEBUG",
            // Lines on stderr about a refusal or a wave form, nothing else.
            "VICTORY_DESC_WHY",
            "VICTORY_WAVE_WHY",
            // Counts of what was emitted, taken beside it.
            "VICTORY_SHADER_CENSUS",
            // Where `dxil.dll` is looked for, by tests and tools that
            // validate; `translate` does not load it.
            "VICTORY_DXIL",
            // Read by the translator's tests only: compilers, references,
            // dumps, and captured descriptions outside the repository.
            "VICTORY_CONSOLE_DXC",
            "VICTORY_DIFF_ONLY",
            "VICTORY_EMIT_DUMP",
            "VICTORY_PC_DXC",
            "VICTORY_PIPELINE_DUMP",
            "VICTORY_PROBE",
            "VICTORY_REF_PS",
            "VICTORY_REF_VS",
            // The folder of saved containers the walk survey test reads.
            "VICTORY_WALKS_DIR",
            // Not switches: the two values its `build.rs` hands `env!`.
            "VICTORY_SHADER_SOURCE_HASH",
            "VICTORY_SHADER_SWITCHES",
        ];
        let mut read = 0;
        for name in victory_shader::emit::switches() {
            read += 1;
            let places = [
                KEYED.contains(&name),
                SCOPED_SWITCHES.contains(&name),
                OWN_READER.contains(&name),
                NOT_A_TRANSLATION.contains(&name),
            ];
            assert_eq!(
                places.iter().filter(|&&p| p).count(),
                1,
                "{name}: read by the translator; it belongs in KEYED or SCOPED_SWITCHES if it changes emitted code, else in this test's list (keyed {}, scoped {}, own reader {}, no change {})",
                places[0],
                places[1],
                places[2],
                places[3]
            );
        }
        // (An empty list would pass everything above.)
        assert!(read >= KEYED.len(), "the translator's list of switches is empty or cut short");
        // And the key names nothing twice: each name once, in one order.
        for (i, name) in KEYED.iter().enumerate() {
            assert!(!KEYED[..i].contains(name), "{name} is keyed twice");
            assert!(!SCOPED_SWITCHES.contains(name), "{name} is in both KEYED and SCOPED_SWITCHES");
        }
    }

    #[test]
    fn encoded_size_matches_large_and_empty_records() {
        let mut large = shader();
        large.dxil = vec![0x5a; 1 << 20];
        large.user_data = (0..513).map(|_| shader().user_data.remove(0)).collect();
        large.samplers = vec![[1, 2, 3, 4]; 257];
        large.root_indexed_views = (0..513).map(|_| shader().root_indexed_views.remove(0)).collect();
        let encoded = encode(&large);
        assert_eq!(encoded.len(), encoded_len(&large));
        assert_eq!(decode(&encoded), Some(large));

        let mut empty = shader();
        empty.dxil.clear();
        empty.user_data.clear();
        empty.samplers.clear();
        empty.static_samplers.clear();
        empty.root_cbvs.clear();
        empty.root_srvs.clear();
        empty.root_uavs.clear();
        empty.root_indexed_views.clear();
        // 40, and this fork's two ray tracing dwords.
        assert_eq!(encoded_len(&empty), 48);
        assert_eq!(encode(&empty).len(), 48);
        assert_eq!(decode(&encode(&empty)), Some(empty));
    }

    #[test]
    fn impossible_record_counts_and_all_truncated_prefixes_are_rejected() {
        let s = shader();
        let bytes = encode(&s);
        let user = 12 + s.dxil.len();
        let samplers = user + 4 + 16 * s.user_data.len();
        let static_samplers = samplers + 4 + 16 * s.samplers.len();
        let indexed = static_samplers + 4 + 40 * s.static_samplers.len()
            + 12 + s.root_cbvs.len() + s.root_srvs.len() + s.root_uavs.len();
        for offset in [user, samplers, static_samplers, indexed] {
            let mut corrupt = bytes.clone();
            corrupt[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(decode(&corrupt), None, "count at {offset}");
        }
        for end in 0..bytes.len() {
            assert_eq!(decode(&bytes[..end]), None, "truncation at {end}");
        }
        assert_eq!(decode(&bytes), Some(s));
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    /// Toggling `VICTORY_BVH_NO_HIT` or `VICTORY_BVH_BUILDER` separates the
    /// shader cache key so no-hit translations never collide with full BVH
    /// traversal translations.
    #[test]
    fn bvh_no_hit_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_BVH_NO_HIT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nbvh-cache-key={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let key = |no_hit: Option<&str>, builder: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "bvh_no_hit_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_BVH_NO_HIT")
            .env_remove("VICTORY_BVH_BUILDER");
            if let Some(v) = no_hit {
                cmd.env("VICTORY_BVH_NO_HIT", v);
            }
            if let Some(v) = builder {
                cmd.env("VICTORY_BVH_BUILDER", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("bvh-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None, None);
        let disabled = key(Some("0"), None);
        let builder_on = key(None, Some("1"));
        let builder_overrides_no_hit = key(Some("1"), Some("1"));
        let opt_in_on = key(Some("1"), None);
        let opt_in_builder_off = key(Some("1"), Some("0"));
        assert_eq!(default_key, disabled, "default is off and matches VICTORY_BVH_NO_HIT=0");
        assert_eq!(default_key, builder_on, "default shares key with VICTORY_BVH_BUILDER=1");
        assert_eq!(
            default_key, builder_overrides_no_hit,
            "VICTORY_BVH_BUILDER=1 disables VICTORY_BVH_NO_HIT=1"
        );
        assert_eq!(opt_in_on, opt_in_builder_off, "opt-in no-hit shares one key");
        assert_ne!(default_key, opt_in_on, "VICTORY_BVH_NO_HIT=1 must use a distinct key");
    }

    /// Every switch the translator reads (`victory_shader::emit::SWITCHES`,
    /// gathered from its sources at build time) is in the key by name
    /// ([`KEYED`]), in it another way, or changes no translation. A new one
    /// that is none of these fails here instead of being served translations
    /// made without it.
    #[test]
    fn every_switch_of_the_translator_is_in_the_key() {
        // `loop_limit`, `group_sync`, `early_depth`, `shader_opt`, `bvh_no_hit` (which reads
        // `VICTORY_BVH_BUILDER` too), and `host_settings` (`host_rdna`).
        const ELSEWHERE: &[&str] = &[
            "VICTORY_SHADER_LOOP_LIMIT",
            "VICTORY_GROUP_SYNC",
            "VICTORY_EARLY_DEPTH",
            "VICTORY_SHADER_OPT",
            "VICTORY_BVH_NO_HIT",
            "VICTORY_BVH_BUILDER",
            "VICTORY_RT_NATIVE",
            "VICTORY_RT_HW",
            "VICTORY_RDNA_FLOAT",
            // #404: keyed only when on, beside VICTORY_BVH_NO_HIT.
            "VICTORY_PORT_CBV",
        ];
        // What it says or writes out beside a translation, the host it is told
        // of (`host_settings` holds what it learns of it), where its tools are,
        // and its tests'.
        const NOT_TRANSLATION: &[&str] = &[
            "VICTORY_WAVE_WHY",
            "VICTORY_FOLD_DUMP",
            "VICTORY_DESC_WHY",
            "VICTORY_EMIT_DUMP",
            "VICTORY_SHADER_CENSUS",
            "VICTORY_ADAPTER",
            "VICTORY_WARP",
            "VICTORY_D3D12_DEBUG",
            "VICTORY_DXIL",
            "VICTORY_PC_DXC",
            "VICTORY_CONSOLE_DXC",
            "VICTORY_DIFF_ONLY",
            "VICTORY_PROBE",
            "VICTORY_REF_VS",
            "VICTORY_REF_PS",
            "VICTORY_SHADER_SOURCE_HASH",
            "VICTORY_SHADER_SWITCHES",
            "VICTORY_REQUIRE_HW_GPU",
            // This fork's: the pipeline dumps of its tests, and the folder
            // of saved containers the walk survey test reads.
            "VICTORY_PIPELINE_DUMP",
            "VICTORY_WALKS_DIR",
        ];
        let read: Vec<&str> = victory_shader::emit::SWITCHES.split(',').filter(|s| !s.is_empty()).collect();
        assert!(read.contains(&"VICTORY_WAVE_WIDE"), "the translator's switches are listed: {read:?}");
        let unkeyed: Vec<&str> = read
            .iter()
            .copied()
            .filter(|s| {
                !KEYED.contains(s)
                    && !SCOPED_SWITCHES.contains(s)
                    && !ELSEWHERE.contains(s)
                    && !NOT_TRANSLATION.contains(s)
            })
            .collect();
        assert!(unkeyed.is_empty(), "switches the translator reads that the shader cache's key leaves out: {unkeyed:?}");
        // And no name above is one the translator no longer reads.
        for name in KEYED
            .iter()
            .chain(SCOPED_SWITCHES.iter())
            .chain(ELSEWHERE)
            .chain(NOT_TRANSLATION)
        {
            assert!(read.contains(name), "{name} is not read by the translator any more");
        }
    }

    /// The key of a run with `vars` set (and the other names of `clear`
    /// unset), from a process of its own: the key is made once a process.
    fn key_with(test: &str, clear: &[&str], vars: &[(&str, &str)]) -> String {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([test, "--nocapture", "--test-threads=1"]).env(KEY_CHILD, "1");
        for name in clear {
            cmd.env_remove(name);
        }
        for (name, value) in vars {
            cmd.env(name, value);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find_map(|line| line.split_once("cache-key-of-child=").map(|(_, k)| k.to_owned()))
            .expect("child printed its cache key")
    }

    const KEY_CHILD: &str = "VICTORY_CACHE_KEY_CHILD";

    /// `victory play` sets `VICTORY_BVH_MISS=1` in every run, and the menu's
    /// RAY TRACING sets `VICTORY_BVH_BUILDER=1` beside it, which turns the
    /// misses off in the translator. The two runs had one key: each was
    /// served the other's translations.
    #[test]
    fn the_builder_beside_bvh_miss_changes_the_shader_cache_key() {
        const ME: &str = "the_builder_beside_bvh_miss_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("\ncache-key-of-child={}", blake3::Hash::from_bytes(build()));
            return;
        }
        let clear = ["VICTORY_BVH_MISS", "VICTORY_BVH_BUILDER", "VICTORY_BVH_NO_HIT"];
        let miss = key_with(ME, &clear, &[("VICTORY_BVH_MISS", "1")]);
        let miss_and_builder = key_with(ME, &clear, &[("VICTORY_BVH_MISS", "1"), ("VICTORY_BVH_BUILDER", "1")]);
        let miss_builder_off = key_with(ME, &clear, &[("VICTORY_BVH_MISS", "1"), ("VICTORY_BVH_BUILDER", "0")]);
        let neither = key_with(ME, &clear, &[]);
        let builder_alone = key_with(ME, &clear, &[("VICTORY_BVH_BUILDER", "1")]);
        assert_ne!(miss, miss_and_builder, "rays that miss every node and rays that walk are two translations");
        assert_eq!(miss, miss_builder_off, "a builder that is off changes nothing");
        assert_ne!(miss, neither);
        assert_eq!(neither, builder_alone, "without the switch the builder changes no translation");
    }

    /// The key made from the build and the container as two pieces is the
    /// key `CacheKey::new` makes from them put together.
    #[test]
    fn a_key_from_parts_is_the_key_of_the_concatenation() {
        let build = [9u8; 32];
        for container in [b"".as_slice(), b"x", b"a console container", &[7u8; 5000]] {
            let converter = Translate {
                translate: |_: &[u8]| Err::<HostShader, String>(String::new()),
                produced: Mutex::new(None),
                keep: false,
                kept: Mutex::new(None),
            };
            let joined = [&build[..], container].concat();
            assert_eq!(key_of(&build, container), CacheKey::new(&converter, &joined));
        }
        assert_ne!(key_of(&build, b"one"), key_of(&build, b"two"));
        assert_ne!(key_of(&build, b"one"), key_of(&[8u8; 32], b"one"));
    }

    /// A refusal by the translator is kept beside the entry, under the key
    /// of the entry. Read back (when asked), the container is not translated
    /// again and the reason is the first one's, word for word; not asked, it
    /// is translated as before.
    #[test]
    fn a_refusal_is_kept_beside_the_entry_and_not_translated_again() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a container the translator refuses".as_slice();
        let key = key_of(&build, container);
        let runs = AtomicU64::new(0);
        let refuse = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Err::<HostShader, _>("no wave32 lowering".to_owned())
        };
        let first = cached_keyed(&cache, &key, container, refuse, false, false).err().expect("refused");
        assert!(first.contains("no wave32 lowering"), "{first}");
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // the note is beside the entry's path, and there is no entry
        assert!(!cache.path_for(&key).exists());
        let note = cache.path_beside(&key, FAIL_SUFFIX);
        assert!(note.is_file());
        assert_eq!(walk(dir.path()), std::slice::from_ref(&note));
        assert_eq!(read_failure(&cache, &key), Some(first.clone()));

        // not asked for: translated again, and the note stays
        let again = cached_keyed(&cache, &key, container, refuse, false, false).err().expect("refused");
        assert_eq!(again, first);
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // asked for: the same words, with no translation
        let kept = cached_keyed(&cache, &key, container, refuse, false, true).err().expect("refused");
        assert_eq!(kept, first);
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // an entry made since wins over the note
        let ok = |_: &[u8]| Ok(shader());
        assert!(cached_keyed(&cache, &key, container, ok, false, false).is_ok());
        let hit = cached_keyed(&cache, &key, container, refuse, false, true).unwrap();
        assert!(hit.there);
        assert_eq!(runs.load(Ordering::Relaxed), 2);
    }

    /// A note that is not whole is no note: the container is translated.
    #[test]
    fn a_torn_note_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = key_of(&[7u8; 32], b"torn");
        let whole = encode_failure("the reason").unwrap();
        assert_eq!(decode_failure(&whole), Some("the reason".to_owned()));
        // cut anywhere, grown, with another magic or invalid text
        for cut in 0..whole.len() {
            assert_eq!(decode_failure(&whole[..cut]), None, "cut at {cut}");
        }
        let mut grown = whole.clone();
        grown.push(b'!');
        assert_eq!(decode_failure(&grown), None);
        let mut other = whole.clone();
        other[0] = b'X';
        assert_eq!(decode_failure(&other), None);
        let mut text = encode_failure("ab").unwrap();
        text[8] = 0xff;
        assert_eq!(decode_failure(&text), None);
        // a length that claims more than any reason
        let mut huge = FAIL_MAGIC.to_vec();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_failure(&huge), None);
        // on disk
        std::fs::create_dir_all(cache.path_beside(&key, FAIL_SUFFIX).parent().unwrap()).unwrap();
        std::fs::write(cache.path_beside(&key, FAIL_SUFFIX), &whole[..whole.len() - 1]).unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert!(cached_keyed(&cache, &key, b"torn", translate, false, true).is_ok());
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }

    /// A cache folder that cannot be written has no notes, and the refusal
    /// is still the answer.
    #[test]
    fn a_cache_that_cannot_be_written_keeps_no_note() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = key_of(&[7u8; 32], b"blocked");
        // a file where the entry's folder would be
        let folder = cache.path_for(&key).parent().unwrap().to_owned();
        std::fs::write(&folder, b"in the way").unwrap();
        let refuse = |_: &[u8]| Err::<HostShader, _>("refused".to_owned());
        let why = cached_keyed(&cache, &key, b"blocked", refuse, false, true).err().expect("refused");
        assert!(why.contains("refused"));
        assert_eq!(walk(dir.path()), [folder]);
        assert_eq!(read_failure(&cache, &key), None);
    }

    /// A translation whose file could not be written is no refusal: it keeps
    /// the translation for the caller and no note.
    #[test]
    fn a_write_that_fails_is_not_a_refusal() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = key_of(&[7u8; 32], b"unwritable");
        std::fs::create_dir_all(cache.path_for(&key)).unwrap();
        let made = cached_keyed(&cache, &key, b"unwritable", |_: &[u8]| Ok(shader()), false, true).unwrap();
        assert!(!made.there);
        assert_eq!(read_failure(&cache, &key), None);
        assert!(!cache.path_beside(&key, FAIL_SUFFIX).exists());
    }

    /// An entry that a run would not read back is not made: the translation
    /// fails there, with a reason, and no entry is left.
    #[test]
    fn an_entry_that_would_not_read_back_fails_where_it_is_made() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = key_of(&[7u8; 32], b"odd");
        let odd = || {
            let mut s = shader();
            // a shift no entry may hold (`decode` refuses it)
            s.root_indexed_views[0].shift = 40;
            s
        };
        assert!(decode(&encode(&odd())).is_none());
        let why = cached_keyed(&cache, &key, b"odd", |_: &[u8]| Ok(odd()), false, false).err().expect("refused");
        assert!(why.contains("does not read back"), "{why}");
        assert!(!cache.path_for(&key).exists());
    }

    /// The bytes of a translation made now are kept for the caller when asked,
    /// and are the entry's bytes.
    #[test]
    fn the_bytes_of_a_translation_are_the_entrys() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = key_of(&[7u8; 32], b"kept");
        let made = cached_keyed(&cache, &key, b"kept", |_: &[u8]| Ok(shader()), true, false).unwrap();
        assert_eq!(made.encoded.as_deref(), Some(std::fs::read(cache.path_for(&key)).unwrap().as_slice()));
        let hit = cached_keyed(&cache, &key, b"kept", |_: &[u8]| Ok(shader()), true, false).unwrap();
        assert!(hit.there && hit.encoded.is_none());
    }

    /// A group is one translation, its bytes under every key of it: both
    /// entries exist and are the same file, and a run finds each.
    #[test]
    fn a_group_is_translated_once_and_kept_under_every_key() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let (lead, one, two) = (b"lead container".as_slice(), b"twin one".as_slice(), b"twin two".as_slice());
        let (one_key, two_key) = (ShaderKey(key_of(&build, one)), ShaderKey(key_of(&build, two)));
        let twins = [Twin { container: one, key: &one_key }, Twin { container: two, key: &two_key }];
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let lead_key = key_of(&build, lead);
        let made = cached_keyed(&cache, &lead_key, lead, translate, true, false);
        let done = finish_group(Some(&cache), made, &twins, false, |_| panic!("no twin is translated by itself"));
        assert_eq!(done.outcome, Ok(false));
        assert_eq!(done.copied, [true, true]);
        assert_eq!(done.different, 0);
        assert_eq!(runs.load(Ordering::Relaxed), 1, "one translation for three containers");
        let lead_bytes = std::fs::read(cache.path_for(&lead_key)).unwrap();
        for key in [&one_key, &two_key] {
            assert_eq!(std::fs::read(cache.path_for(&key.0)).unwrap(), lead_bytes);
            assert_eq!(decode(&lead_bytes), Some(shader()));
        }
        // and a run asking for a twin gets the translation without translating
        let hit = cached_keyed(&cache, &one_key.0, one, |_: &[u8]| panic!("cached"), false, false).unwrap();
        assert!(hit.there);
        assert_eq!(walk(dir.path()).len(), 3);
    }

    /// A lead that was found there already (another process made it) has no
    /// bytes of ours: its twins are left to the caller.
    #[test]
    fn twins_of_a_lead_that_was_there_are_left_to_the_caller() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let (lead, one) = (b"lead".as_slice(), b"twin".as_slice());
        let one_key = ShaderKey(key_of(&build, one));
        let lead_key = key_of(&build, lead);
        assert!(cached_keyed(&cache, &lead_key, lead, |_: &[u8]| Ok(shader()), false, false).is_ok());
        let made = cached_keyed(&cache, &lead_key, lead, |_: &[u8]| panic!("cached"), true, false);
        let done = finish_group(Some(&cache), made, &[Twin { container: one, key: &one_key }], false, |_| panic!("not translated"));
        assert_eq!(done.outcome, Ok(true));
        assert_eq!(done.copied, [false]);
        assert!(!cache.path_for(&one_key.0).exists());
    }

    /// A lead that does not translate fails every twin the same way, and the
    /// failure is kept under each twin's key.
    #[test]
    fn a_group_that_fails_fails_every_twin_under_its_own_key() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let (lead, one) = (b"lead".as_slice(), b"twin".as_slice());
        let one_key = ShaderKey(key_of(&build, one));
        let lead_key = key_of(&build, lead);
        let made = cached_keyed(&cache, &lead_key, lead, |_: &[u8]| Err::<HostShader, _>("refused".to_owned()), true, false);
        let done = finish_group(Some(&cache), made, &[Twin { container: one, key: &one_key }], false, |_| panic!("not translated"));
        let why = done.outcome.expect_err("refused");
        assert!(why.contains("refused"));
        assert_eq!(done.copied, [false]);
        assert_eq!(read_failure(&cache, &lead_key), Some(why.clone()));
        assert_eq!(read_failure(&cache, &one_key.0), Some(why));
        assert!(!cache.path_for(&one_key.0).exists());
    }

    /// The check translates every twin by itself and compares: equal bytes
    /// are none different, other bytes (a translation that read something
    /// the key leaves out) are counted.
    #[test]
    fn the_check_counts_twins_whose_bytes_differ() {
        let build = [7u8; 32];
        let (lead, one, two) = (b"lead".as_slice(), b"twin one".as_slice(), b"twin two".as_slice());
        for (differs, expect) in [(false, 0), (true, 1)] {
            let dir = tempfile::tempdir().unwrap();
            let cache = Cache::open(dir.path()).unwrap();
            let (one_key, two_key) = (ShaderKey(key_of(&build, one)), ShaderKey(key_of(&build, two)));
            let twins = [Twin { container: one, key: &one_key }, Twin { container: two, key: &two_key }];
            let made = cached_keyed(&cache, &key_of(&build, lead), lead, |_: &[u8]| Ok(shader()), true, false);
            let done = finish_group(Some(&cache), made, &twins, true, |twin| {
                // the second twin reads something the first does not
                let own = move |_: &[u8]| {
                    let mut s = shader();
                    if differs && twin.container == two {
                        s.dxil.push(1);
                    }
                    Ok(s)
                };
                cached_keyed(&cache, &twin.key.0, twin.container, own, true, false)
            });
            assert_eq!(done.outcome, Ok(false));
            assert_eq!(done.copied, [true, true]);
            assert_eq!(done.different, expect);
        }
    }

    /// Scoped per-hash rules invalidate only the named shader, leaving all
    /// unrelated shaders on their exact legacy cache keys.
    #[test]
    fn scoped_rules_only_invalidate_matching_shader_keys() {
        let build = [42u8; 32];
        let shader_a = b"synthetic shader container A".as_slice();
        let shader_b = b"synthetic shader container B".as_slice();

        let hash_u64 = |bytes: &[u8]| {
            let h = blake3::hash(bytes);
            let mut first = [0u8; 8];
            first.copy_from_slice(&h.as_bytes()[..8]);
            u64::from_be_bytes(first)
        };
        let ha = hash_u64(shader_a);
        let hex_a = blake3::hash(shader_a).to_hex();

        let base_a = key_of_with_rules(&build, &NO_RULES, shader_a);
        let base_b = key_of_with_rules(&build, &NO_RULES, shader_b);

        // Adding a by_hash rule for shader A changes ONLY shader A's key.
        let table_v1 = [(ha, [1u8; 32])];
        let r_a1 = scoped_rules_with(&table_v1, "", shader_a);
        let r_b1 = scoped_rules_with(&table_v1, "", shader_b);
        assert_ne!(r_a1, NO_RULES);
        assert_eq!(r_b1, NO_RULES);
        let key_a1 = key_of_with_rules(&build, &r_a1, shader_a);
        let key_b1 = key_of_with_rules(&build, &r_b1, shader_b);
        assert_ne!(key_a1, base_a, "shader A must retranslate when its rule is added");
        assert_eq!(key_b1, base_b, "shader B must keep its warm cache key");

        // Tweaking shader A's rule changes shader A again, still leaving shader B untouched.
        let table_v2 = [(ha, [2u8; 32])];
        let key_a2 = key_of_with_rules(&build, &scoped_rules_with(&table_v2, "", shader_a), shader_a);
        let key_b2 = key_of_with_rules(&build, &scoped_rules_with(&table_v2, "", shader_b), shader_b);
        assert_ne!(key_a2, key_a1);
        assert_eq!(key_b2, base_b);

        // VICTORY_WAVE_PAIR_NOT scoped to shader A's prefix changes only shader A.
        let r_pa = scoped_rules_with(&[], &hex_a[..16], shader_a);
        let r_pb = scoped_rules_with(&[], &hex_a[..16], shader_b);
        assert_ne!(r_pa, NO_RULES);
        assert_eq!(r_pb, NO_RULES);
        assert_ne!(key_of_with_rules(&build, &r_pa, shader_a), base_a);
        assert_eq!(key_of_with_rules(&build, &r_pb, shader_b), base_b);
    }
}
