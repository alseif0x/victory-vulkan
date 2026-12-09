//! Our own compiled shaders in place of the translator's output, chosen by
//! the title program's hash (the binding contract: `shaders/replace/README.md`).
//!
//! The folder ([`folder`]) is `VICTORY_SHADER_REPLACE=<folder>` (or its alias
//! `LARP_SHADER_REPLACE=<folder>`) when set, else the first that exists of
//! `shader-replace` in the executable's folder (a distribution's layout), then
//! the build tree's `target/shader-replace` ([`candidates`] lists them). The
//! folder taken is logged, with any other set that exists beside it, so a
//! package's older shaders shadowing a local build are visible instead of
//! inferred.
//!
//! Unlike `larp`, if no compiled `shader-replace` directory is present at
//! runtime (or it cannot be read), [`open`] logs a clear warning naming the
//! folders checked and falls back cleanly to translated shaders — it never
//! aborts startup.
//!
//! The folder holds `<hash>.<stage>.dxil` and/or direct Vulkan SPIR-V
//! `<hash>.<stage>.spv`: the 16 hex digits the layer prints for a program, and
//! `vertex`, `pixel`, `compute` or `mesh`. Only the code is replaced: the
//! translation still runs (or comes from the shader cache, which therefore
//! never holds a replacement) and its [`HostShader`] is kept, its `dxil`
//! swapped for the replacement's bytes (DXIL container or direct SPIR-V words
//! starting with magic `0x0723_0203`, which `vulkan_bridge::run_pso_job`
//! consumes directly without invoking `dxil-spirv`).
//!
//! Beside a container, `<hash>.<stage>.views` declares the structure views the
//! replacement traces with ray queries ([`View`]). [`apply`] adds them to the
//! translation's interface. A view declared with `positions` also binds its top
//! level's instance array (`u<SLOT_INSTANCES + k> space1`), the triangle
//! positions pool (`u<SLOT_POOL> space1`), and the counters
//! (`u<SLOT_RT_COUNTS> space1`). A `heap` line says the replacement also traces
//! structures picked from the view heap by index (`vk_rt` / `vulkan_bridge`
//! heap TLAS slots + `SHIFT_STRUCTURE` mark in `t253`).
//!
//! A program that does not translate has no interface to take. Its replacement
//! comes with `<hash>.<stage>.interface` ([`Interface`]): the interface is made
//! from the console's layout and that file ([`without_translation`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use victory_shader::emit::{
    HostShader, ROOT_CBV_SPACE, RayTracing, SAMPLER_SPACE, SLOT_CODE_TABLE, SLOT_CODE_TABLE_PS,
    SLOT_RT_TABLE, SLOT_STRIDES, StaticSampler, USER_DATA_SPACE, UserData,
};
use victory_shader::{
    Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType, RootType, ShaderKind,
};

/// Number of root ray-tracing acceleration structure view slots (`t248..=t251`).
pub const RTAS_VIEWS: u8 = 4;
/// First root SRV register in `space1` for declared `RaytracingAccelerationStructure` views.
pub const SLOT_RTAS: u8 = 248;
/// First root UAV register in `space1` for per-TLAS instance position-pool arrays.
pub const SLOT_INSTANCES: u8 = SLOT_RTAS;
/// Root UAV register in `space1` for the triangle positions pool (`u254`).
pub const SLOT_POOL: u8 = 254;
/// Root UAV register in `space1` for replacement position-test counters (`u252`).
pub const SLOT_RT_COUNTS: u8 = 252;
/// Dword offset (`byte 34000 / 4`) inside [`SLOT_RT_COUNTS`] for replacement position counters.
pub const POSITION_COUNTS_AT: u32 = 34000 / 4;
/// Root SRV register in `space1` for descriptor table slot lists (`t252`).
pub const SLOT_TABLES: u8 = 252;
/// Root SRV register in `space1` for per-slot raw view byte shifts & structure marks (`t253`).
pub const SLOT_SHIFTS: u8 = 253;
/// Marker stored in `t253` (`view_shifts`) for view-heap slots holding a host TLAS.
pub const SHIFT_STRUCTURE: u32 = 0x80;

/// `RootType::Other` base code for replacement declared structure views (`0x110..=0x113`).
/// Chosen above `victory_shader::emit::USER_*` (`0x100..=0x109`) to avoid collisions.
pub const USER_RTAS: u32 = 0x110;
/// `RootType::Other` code for `.interface` `user <index> group-base` (`0x114`).
pub const USER_GROUP_BASE: u32 = 0x114;

/// Standard SPIR-V binary magic number (little-endian bytes `[0x03, 0x02, 0x23, 0x07]`).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Whether `slot` is one of the replacement `RaytracingAccelerationStructure` slots (`t248..=t251`).
#[inline]
pub const fn is_rtas_slot(slot: u8) -> bool {
    slot >= SLOT_RTAS && slot < SLOT_RTAS + RTAS_VIEWS
}

/// The structure view index `k` (`0..RTAS_VIEWS`) whose instance array is bound at root UAV `slot`.
#[inline]
pub const fn instances_view(slot: u8) -> Option<usize> {
    if slot >= SLOT_INSTANCES && slot < SLOT_INSTANCES + RTAS_VIEWS {
        Some((slot - SLOT_INSTANCES) as usize)
    } else {
        None
    }
}

/// Whether root UAV `slot` is one of the replacement positions bindings (`u254`, `u248..=u251`).
#[inline]
pub const fn is_positions_slot(slot: u8) -> bool {
    slot == SLOT_POOL || instances_view(slot).is_some()
}

/// Whether `bytes` is a valid little-endian SPIR-V binary blob (magic `0x0723_0203`).
#[inline]
pub fn is_spirv_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 20
        && bytes.len() % 4 == 0
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == SPIRV_MAGIC
}

/// The stages a replacement can be for, as the layer names them.
const STAGES: [(&str, ShaderKind); 4] = [
    ("vertex", ShaderKind::Vertex),
    ("pixel", ShaderKind::Pixel),
    ("compute", ShaderKind::Compute),
    ("mesh", ShaderKind::Mesh),
];

/// The layer's name of a translated program's stage.
pub fn stage_name(stage: HwStage) -> Option<&'static str> {
    match stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    }
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
    /// Whether the resource is a `RaytracingAccelerationStructure` (DXIL
    /// resource kind 16, in the records of `PSV0` version 1 and later; a raw
    /// SRV by its type).
    structure: bool,
}

/// DXIL's resource kind of a `RaytracingAccelerationStructure`.
const KIND_STRUCTURE: u32 = 16;

/// A structure view a replacement declares: the host top level bound at
/// `t<SLOT_RTAS + k> space1` is the one the title's view names that begins
/// at dword `dword` of the descriptor table at root parameter `slot`.
///
/// With `positions` (the word after the dword): also the root UAVs
/// `u<SLOT_INSTANCES + k> space1`, the instance array of that top level,
/// `u<SLOT_POOL> space1`, the pool of the bottom levels' copies of their
/// triangles' positions, and `u<SLOT_RT_COUNTS> space1`, the counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    pub k: u8,
    pub slot: u8,
    pub dword: u32,
    pub positions: bool,
}

/// Metadata returned by [`apply`] when a replacement is installed onto a `HostShader`.
#[derive(Debug, Clone, Copy)]
pub struct AppliedReplacement {
    pub path: &'static Path,
    /// Declared RTAS views `k = 0..RTAS_VIEWS`: `(root_param_slot, table_dword, positions)`.
    pub views: [Option<(u8, u32, bool)>; RTAS_VIEWS as usize],
    /// True if `.views` contained a `heap` line (picks TLAS slots from `ResourceDescriptorHeap`).
    pub heap: bool,
    /// True if the replacement reads the triangle positions pool (`u254`).
    pub reads_positions: bool,
    /// True if the replacement payload is direct Vulkan SPIR-V (`.spv`) instead of DXIL (`.dxil`).
    pub is_spirv: bool,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            4 if self.structure => ('t', "ray-tracing structure"),
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 => ('u', "structured UAV"),
            9 => ('u', "structured UAV with a counter"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// A compact key for the replacement filename's 16 hexadecimal digits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ReplacementHash(u64);

impl ReplacementHash {
    fn parse(hash: &str) -> Option<Self> {
        if hash.len() != 16 || !hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        u64::from_str_radix(hash, 16).ok().map(Self)
    }
}

/// Compiled payload for a replacement shader: either a validated DXIL container
/// (compiled via `dxil-spirv` on Vulkan or natively on D3D12) or a direct
/// precompiled Vulkan SPIR-V 1.6 module (`.spv`).
enum Payload {
    Dxil {
        /// The container, its digest set if the file's did not match.
        bytes: Vec<u8>,
        /// Whether the file's digest was wrong (zero: compiled without validation) and was set.
        digest_set: bool,
        bindings: Vec<Binding>,
        /// Optional direct `.spv` sidecar if both `.dxil` and `.spv` exist in the folder.
        spv_sidecar: Option<(PathBuf, Vec<u8>)>,
    },
    Spirv {
        /// Raw little-endian SPIR-V bytes (magic `0x0723_0203`).
        bytes: Vec<u8>,
        /// Extracted `OpEntryPoint` name.
        entry_point: String,
    },
}

/// A usable file of the folder.
struct File {
    path: PathBuf,
    payload: Payload,
    /// The structure views its `.views` file declares (none without one).
    views: Vec<View>,
    /// Its `.views` file has a `heap` line: it picks structures from the view heap.
    heap: bool,
    /// Its `.interface` file, for a program that does not translate.
    interface: Option<Interface>,
    /// Same program and interface compiled for the 2M-slot descriptor heap.
    wide: Option<Box<File>>,
    /// Sidecar `-Od` build for drivers whose compiler OOMs on the `-O3` binary.
    od: Option<Box<File>>,
}

struct FolderState {
    files: HashMap<(ReplacementHash, &'static str), File>,
    /// Reason why no folder was loaded, if fallback-to-translated was taken.
    unread: Option<String>,
}

/// The usable files of the folder (empty when switched off or when no folder is present).
static FOLDER: OnceLock<FolderState> = OnceLock::new();

/// Programs replaced; files refused (when the folder was read, or at a
/// program's first use); files whose program does not translate.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNTRANSLATED: AtomicU64 = AtomicU64::new(0);
/// Programs replaced without a translation (an interface from the layout and the file).
static WITHOUT: AtomicU64 = AtomicU64::new(0);
/// RT replacement programs (declaring `.views` or `heap`) applied so far.
static RT_REPLACED: AtomicU64 = AtomicU64::new(0);

/// What the folder [`open`] read holds, taken just before [`read`]: its path
/// and every file of it and of its variant folders, by name and bytes
/// ([`folder_identity`]).
static READ_IDENTITY: OnceLock<[u8; 32]> = OnceLock::new();

/// The programs whose replacement in use picks structures from the view heap, by hash.
static HEAP: Mutex<Vec<ReplacementHash>> = Mutex::new(Vec::new());
/// The programs whose replacement in use declares RT structure views or heap structures.
static ACTIVE_RT: Mutex<Vec<ReplacementHash>> = Mutex::new(Vec::new());

/// What identifies the replacements this run uses, for pipeline cache invalidation.
pub fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&[u8::from(switched_off())]);
    match FOLDER.get() {
        None => {
            hash.update(b"unopened");
        }
        Some(state) if state.unread.is_some() => {
            hash.update(b"unread");
            if let Some(why) = &state.unread {
                hash.update(why.as_bytes());
            }
        }
        Some(_) => {
            hash.update(b"read");
            hash.update(READ_IDENTITY.get().map_or(&[0u8; 32][..], |id| &id[..]));
        }
    }
    *hash.finalize().as_bytes()
}

/// The folder's path and its files and those of its variant folders
/// ([`attach_variants`]), each by its path in the folder and its bytes, in
/// sorted order; a file that does not read counts by its error's kind.
fn folder_identity(dir: &Path) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| {
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };
    part(dir.as_os_str().as_encoded_bytes());
    for sub in ["", "heap-2097152", "nvidia-od", "nvidia-od/heap-2097152"] {
        let at = if sub.is_empty() {
            dir.to_path_buf()
        } else {
            dir.join(sub)
        };
        let Ok(entries) = std::fs::read_dir(&at) else {
            part(format!("{sub}: none").as_bytes());
            continue;
        };
        let mut names: Vec<_> = entries
            .flatten()
            .filter(|e| e.path().is_file())
            .map(|e| e.file_name())
            .collect();
        names.sort();
        part(format!("{sub}: {}", names.len()).as_bytes());
        for name in names {
            part(name.as_encoded_bytes());
            match std::fs::read(at.join(&name)) {
                Ok(bytes) => part(&bytes),
                Err(e) => part(format!("unreadable: {:?}", e.kind()).as_bytes()),
            }
        }
    }
    *hash.finalize().as_bytes()
}

/// What `<hash>.<stage>.interface` declares, one per line (`#` begins a comment):
/// - `user <index> group-base`: user-data dword `index` is the number of the first thread
///   group in x (`USER_GROUP_BASE`), which a dispatch in parts sets;
/// - `strides`: the root SRV `t<SLOT_STRIDES> space1`, the stride table of the view heap's
///   buffer views, which also has those views made ready for the dispatch;
/// - `sampler <n> <w0> <w1> <w2> <w3> [compare]`: the immediate sampler `s<n> space0`, the
///   console's four sampler words in hex (a comparison sampler with `compare`), `n` from 0
///   without gaps.
#[derive(Debug, Clone, Default)]
struct Interface {
    group_base: Option<u32>,
    strides: bool,
    samplers: Vec<([u32; 4], bool)>,
}

fn entry(hash: &str, stage: &str) -> Option<&'static File> {
    let stage = STAGES.iter().find(|s| s.0 == stage)?.0;
    let hash = ReplacementHash::parse(hash)?;
    files().get(&(hash, stage))
}

fn pick_heap_variant(file: &File) -> Option<&File> {
    if victory_shader::emit::view_heap_limit() == (1 << 21) - 1 {
        return file.wide.as_deref();
    }
    Some(file)
}

/// The usable file for program `hash` of `stage`.
fn file(hash: &str, stage: &str) -> Option<&'static File> {
    entry(hash, stage).and_then(pick_heap_variant)
}

/// Reads the `VICTORY_SHADER_REPLACE` env var, falling back to its alias `LARP_SHADER_REPLACE`.
fn env_replace_os() -> Option<std::ffi::OsString> {
    std::env::var_os("VICTORY_SHADER_REPLACE").or_else(|| std::env::var_os("LARP_SHADER_REPLACE"))
}

/// Reads `VICTORY_NVIDIA_SHADOW_REPLACE`, falling back to `LARP_NVIDIA_SHADOW_REPLACE`.
fn env_nvidia_shadow_replace() -> Option<String> {
    std::env::var("VICTORY_NVIDIA_SHADOW_REPLACE")
        .ok()
        .or_else(|| std::env::var("LARP_NVIDIA_SHADOW_REPLACE").ok())
}

/// Whether `VICTORY_SHADER_REPLACE_PREFER_SPV=1` prefers `.spv` sidecars over `.dxil`
/// when both files exist for the same `<hash>.<stage>`.
fn prefer_spv() -> bool {
    std::env::var_os("VICTORY_SHADER_REPLACE_PREFER_SPV").is_some_and(|v| v == "1")
}

/// Reads the replacement shader folder, once. Called at startup before shaders
/// are translated.
///
/// Unlike `larp`, a missing or unreadable folder never aborts startup: it logs
/// a clear warning listing the paths checked and falls back cleanly to
/// translated shaders.
pub fn open() -> Result<(), String> {
    let _ = init_folder();
    Ok(())
}

fn init_folder() -> &'static FolderState {
    FOLDER.get_or_init(|| {
        if switched_off() {
            tracing::info!(
                "shader replacements: off (VICTORY_SHADER_REPLACE=0), every shader is the translation's"
            );
            return FolderState {
                files: HashMap::new(),
                unread: None,
            };
        }
        match folder() {
            Ok(dir) => {
                let _ = READ_IDENTITY.set(folder_identity(&dir));
                match read(&dir) {
                    Ok(loaded) => FolderState {
                        files: compact(loaded),
                        unread: None,
                    },
                    Err(why) => {
                        tracing::warn!(
                            folder = %dir.display(),
                            "shader replacements unavailable: {why}; falling back to translated shaders"
                        );
                        FolderState {
                            files: HashMap::new(),
                            unread: Some(why),
                        }
                    }
                }
            }
            Err(why) => {
                tracing::warn!(
                    "shader replacements unavailable: {why}; falling back to translated shaders"
                );
                FolderState {
                    files: HashMap::new(),
                    unread: Some(why),
                }
            }
        }
    })
}

/// `VICTORY_SHADER_REPLACE=0` (or `off` / `none`, or alias `LARP_SHADER_REPLACE`):
/// no replacement is read and every shader uses the translation.
fn switched_off() -> bool {
    env_replace_os()
        .and_then(|v| v.into_string().ok())
        .is_some_and(|v| off_value(&v))
}

/// Whether a `VICTORY_SHADER_REPLACE` value is an off value: `0`, `off` or
/// `none`, in any case, the spaces around it left out.
fn off_value(value: &str) -> bool {
    let value = value.trim();
    ["0", "off", "none"]
        .iter()
        .any(|off| value.eq_ignore_ascii_case(off))
}

/// The folder a `VICTORY_SHADER_REPLACE` value names, trimmed of surrounding spaces.
/// Spaces alone name none (the default folders are looked for, as when unset).
fn named_folder(value: &std::ffi::OsStr) -> Option<PathBuf> {
    match value.to_str() {
        Some(text) => Some(text.trim()).filter(|t| !t.is_empty()).map(PathBuf::from),
        None => Some(PathBuf::from(value)),
    }
}

/// The usable files, read by [`open`] at the start (lazily initialized on first
/// lookup if [`open`] was not explicitly called, never panicking).
fn files() -> &'static HashMap<(ReplacementHash, &'static str), File> {
    &init_folder().files
}

/// Active replacements that cannot be used with the wide descriptor heap.
#[allow(dead_code)]
pub(crate) fn missing_wide_variants() -> usize {
    FOLDER
        .get()
        .map_or(0, |state| state.files.values().filter(|file| file.wide.is_none()).count())
}

/// Whether any usable replacement declaring RT `.views` or `heap` is loaded.
pub fn has_rt_replacements() -> bool {
    FOLDER
        .get()
        .is_some_and(|state| state.files.values().any(|f| !f.views.is_empty() || f.heap))
}

/// Count of distinct RT replacement shaders applied during this run.
pub fn active_rt_replacements() -> u64 {
    RT_REPLACED.load(Relaxed)
}

/// Whether program `hash` has an active RT replacement (`.views` or `heap`).
pub fn is_replaced_rt(hash: &str) -> bool {
    ReplacementHash::parse(hash).is_some_and(|h| {
        ACTIVE_RT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&h)
    })
}

/// The replacements' folder: `VICTORY_SHADER_REPLACE` (or `LARP_SHADER_REPLACE`)
/// when set (and not [`switched_off`]), else the first that exists of [`candidates`].
fn folder() -> Result<PathBuf, String> {
    if let Some(dir) = env_replace_os().as_deref().and_then(named_folder) {
        return Ok(dir);
    }
    let exe = std::env::current_exe().map_err(|e| {
        format!("no replacement shaders: the executable's folder is not known ({e})")
    })?;
    let at = exe.parent().unwrap_or(Path::new("."));
    let looked = candidates(at);
    let taken = first_folder(&looked).ok_or_else(|| {
        let looked: Vec<String> = looked.iter().map(|d| d.display().to_string()).collect();
        format!(
            "no replacement shaders: none of these folders exists: {} (VICTORY_SHADER_REPLACE=<folder> names another)",
            looked.join(", ")
        )
    })?;
    tracing::info!(folder = %taken.display(), "shader replacements: the folder taken");
    let cwd = std::env::current_dir().ok();
    let others = other_sets(&taken, &looked, cwd.as_deref());
    if !others.is_empty() {
        let others: Vec<String> = others.iter().map(|d| d.display().to_string()).collect();
        tracing::info!(
            folders = %others.join(", "),
            "shader replacements: these other sets exist and are not the one taken"
        );
    }
    Ok(taken)
}

/// Where the replacements' folder is looked for, in order, from the
/// executable's folder `at`: beside the executable (a distribution's layout),
/// then the build tree's `target/shader-replace` (one level up from
/// `target/<profile>/` when parent is `target`, and two levels up from
/// `target/<target>/<profile>/`).
fn candidates(at: &Path) -> Vec<PathBuf> {
    let up = at
        .parent()
        .filter(|d| d.file_name().is_some_and(|n| n.eq_ignore_ascii_case("target")));
    [Some(at), up, at.parent().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .map(|d| d.join("shader-replace"))
        .collect()
}

/// The first of `looked` that is a folder.
fn first_folder(looked: &[PathBuf]) -> Option<PathBuf> {
    looked.iter().find(|d| d.is_dir()).cloned()
}

/// The sets that exist and are not `taken`: the candidates after it, and the
/// checkout's own build output when `cwd` is a repository root.
fn other_sets(taken: &Path, looked: &[PathBuf], cwd: Option<&Path>) -> Vec<PathBuf> {
    let mut others: Vec<PathBuf> = looked
        .iter()
        .filter(|dir| dir.as_path() != taken && dir.is_dir())
        .cloned()
        .collect();
    let built = cwd
        .and_then(checkout_build_output)
        .filter(|built| built != taken && !others.contains(built));
    if let Some(built) = built {
        others.push(built);
    }
    others
}

/// A checkout's own `target/shader-replace`, when `cwd` is the repository root.
fn checkout_build_output(cwd: &Path) -> Option<PathBuf> {
    let built = cwd.join("target").join("shader-replace");
    (cwd.join("Cargo.toml").is_file() && built.is_dir()).then_some(built)
}

fn read(dir: &Path) -> Result<HashMap<(String, &'static str), File>, String> {
    let mut files: HashMap<(String, &'static str), File> = HashMap::new();
    let mut refused = 0u64;
    let entries = std::fs::read_dir(dir).map_err(|e| {
        format!(
            "the replacement shaders' folder {} cannot be read: {e}",
            dir.display()
        )
    })?;
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    let names = file_names(&paths);
    let (declarations, paths): (Vec<PathBuf>, Vec<PathBuf>) = paths
        .into_iter()
        .partition(|p| p.extension().is_some_and(|e| e == "views"));
    let (interfaces, paths): (Vec<PathBuf>, Vec<PathBuf>) = paths
        .into_iter()
        .partition(|p| p.extension().is_some_and(|e| e == "interface"));
    // Load `.dxil` before `.spv` so a `.spv` beside a `.dxil` attaches as a sidecar
    // while standalone `.spv` loads as a first-class direct SPIR-V replacement.
    let (spv_paths, dxil_and_other): (Vec<PathBuf>, Vec<PathBuf>) = paths
        .into_iter()
        .partition(|p| p.extension().is_some_and(|e| e == "spv"));
    for path in dxil_and_other {
        match load_dxil(&path) {
            Ok((key, file)) => {
                files.insert(key, file);
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(
                    file = %path.display(),
                    "shader replacement refused: {why}; the translation is used"
                );
            }
        }
    }
    for path in spv_paths {
        match load_spv(&path) {
            Ok((key, spv_file)) => {
                if let Some(existing) = files.get_mut(&key) {
                    if let (
                        Payload::Dxil { spv_sidecar, .. },
                        Payload::Spirv { bytes, .. },
                    ) = (&mut existing.payload, spv_file.payload)
                    {
                        *spv_sidecar = Some((spv_file.path, bytes));
                    }
                } else {
                    files.insert(key, spv_file);
                }
            }
            Err(why) => {
                refused += 1;
                tracing::warn!(
                    file = %path.display(),
                    "shader replacement (.spv) refused: {why}; the translation is used"
                );
            }
        }
    }
    for path in declarations {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".views").ok_or_else(|| {
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.views".to_owned()
        });
        let declared = declared.and_then(|(hash, stage, _)| {
            let key = (hash, stage);
            if !files.contains_key(&key) {
                return Err(format!(
                    "a declaration of structure views with no usable {}.{}.dxil or .spv beside it",
                    key.0, key.1
                ));
            }
            match views(&path) {
                Ok((views, heap)) => {
                    let file = files.get_mut(&key).expect("checked above");
                    file.views = views;
                    file.heap = heap;
                    Ok(())
                }
                Err(why) => {
                    let name = files
                        .remove(&key)
                        .map(|f| f.path.display().to_string())
                        .unwrap_or_default();
                    Err(format!("{why}; the replacement {name} beside it is not used"))
                }
            }
        });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(
                file = %path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
        }
    }
    for path in interfaces {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let declared = key(name, ".interface")
            .ok_or_else(|| {
                "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.interface"
                    .to_owned()
            })
            .and_then(|(hash, stage, _)| {
                let key = (hash, stage);
                if !files.contains_key(&key) {
                    return Err(format!(
                        "an interface with no usable {}.{}.dxil or .spv beside it",
                        key.0, key.1
                    ));
                }
                let interface = read_interface(&path)?;
                files.get_mut(&key).expect("checked above").interface = Some(interface);
                Ok(())
            });
        if let Err(why) = declared {
            refused += 1;
            tracing::warn!(
                file = %path.display(),
                "shader replacement interface refused: {why}"
            );
        }
    }
    attach_variants(dir, &mut files, &mut refused);
    REFUSED.fetch_add(refused, Relaxed);
    let spv_count = files
        .values()
        .filter(|f| matches!(f.payload, Payload::Spirv { .. }))
        .count();
    tracing::info!(
        folder = %dir.display(),
        usable = files.len(),
        dxil = files.len().saturating_sub(spv_count),
        spv = spv_count,
        with_structure_views = files.values().filter(|f| !f.views.is_empty()).count(),
        with_interface = files.values().filter(|f| f.interface.is_some()).count(),
        refused,
        "shader replacements: folder read"
    );
    if let Some(why) = nothing_usable(files.len(), &names) {
        tracing::warn!(folder = %dir.display(), "shader replacements: {why}");
    }
    Ok(files)
}

fn load_variant(path: &Path, base: &File, label: &str, refused: &mut u64) -> Option<File> {
    if !path.is_file() {
        return None;
    }
    let loaded = if path.extension().is_some_and(|e| e == "spv") {
        load_spv(path)
    } else {
        load_dxil(path)
    };
    match loaded {
        Ok((_, mut variant)) => {
            variant.views.clone_from(&base.views);
            variant.interface.clone_from(&base.interface);
            variant.heap = base.heap;
            Some(variant)
        }
        Err(why) => {
            *refused += 1;
            tracing::warn!(file = %path.display(), "{label} shader replacement refused: {why}");
            None
        }
    }
}

fn compact(
    files: HashMap<(String, &'static str), File>,
) -> HashMap<(ReplacementHash, &'static str), File> {
    files
        .into_iter()
        .map(|((hash, stage), file)| {
            let hash =
                ReplacementHash::parse(&hash).expect("key() validated the replacement hash");
            ((hash, stage), file)
        })
        .collect()
}

/// A variant inherits the portable file's interface and structure views.
fn attach_variants(
    dir: &Path,
    files: &mut HashMap<(String, &'static str), File>,
    refused: &mut u64,
) {
    for file in files.values_mut() {
        let fname = file
            .path
            .file_name()
            .expect("loaded from the folder")
            .to_owned();
        file.wide = load_variant(&dir.join("heap-2097152").join(&fname), file, "wide", refused)
            .map(Box::new);
        if let Some(mut od) =
            load_variant(&dir.join("nvidia-od").join(&fname), file, "-Od", refused)
        {
            od.wide = load_variant(
                &dir.join("nvidia-od").join("heap-2097152").join(&fname),
                file,
                "-Od wide",
                refused,
            )
            .map(Box::new);
            file.od = Some(Box::new(od));
        }
    }
}

/// The file names of `paths` (those that are not valid Unicode left out).
fn file_names(paths: &[PathBuf]) -> Vec<String> {
    paths
        .iter()
        .filter_map(|p| p.file_name()?.to_str().map(str::to_owned))
        .collect()
}

/// Whether `name` is an HLSL source, by its extension in any case.
fn is_hlsl(name: &str) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("hlsl"))
}

/// Why a folder that gave no usable replacement deserves a warning.
fn nothing_usable(usable: usize, names: &[String]) -> Option<String> {
    if usable > 0 {
        return None;
    }
    let sources = names.iter().filter(|n| is_hlsl(n)).count();
    Some(if sources > 0 {
        format!(
            "no usable replacement: the folder holds {sources} HLSL sources (.hlsl), not compiled .dxil or .spv files; \
             name the compiled folder (target/shader-replace, or shader-replace beside victory.exe)"
        )
    } else {
        "no usable replacement in the folder: every program runs as translated \
         (VICTORY_SHADER_REPLACE=0 is the way to run without them on purpose)"
            .to_owned()
    })
}

/// The (hash, stage name, stage) a file of the folder is for, by its name:
/// `<16 lower-case hex digits>.<stage><suffix>`.
fn key(name: &str, suffix: &str) -> Option<(String, &'static str, ShaderKind)> {
    name.strip_suffix(suffix)
        .and_then(|stem| stem.split_once('.'))
        .filter(|(hash, _)| ReplacementHash::parse(hash).is_some())
        .and_then(|(hash, stage)| {
            STAGES
                .iter()
                .find(|s| s.0 == stage)
                .map(|s| (hash.to_owned(), s.0, s.1))
        })
}

/// The structure views a `.views` file declares: one per line, `<k> <root
/// parameter> <dword>` (decimal; `#` begins a comment), `k` below `RTAS_VIEWS`
/// and each at most once, `dword` a multiple of 8, optionally followed by
/// `positions`; and optionally a line `heap`.
fn views(path: &Path) -> Result<(Vec<View>, bool), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut views: Vec<View> = Vec::new();
    let mut heap = false;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        if line == "heap" {
            heap = true;
            continue;
        }
        let bad = |what: &str| {
            format!(
                "line {}: {what} (a line is `<k> <root parameter> <dword>` [positions])",
                n + 1
            )
        };
        let mut words: Vec<&str> = line.split_whitespace().collect();
        let positions = words.len() == 4 && words[3] == "positions";
        if positions {
            words.pop();
        }
        let words: Vec<u32> = words
            .into_iter()
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| bad("not three decimal numbers"))?;
        let &[k, slot, dword] = words.as_slice() else {
            return Err(bad("not three numbers"));
        };
        if k >= u32::from(RTAS_VIEWS) {
            return Err(bad(&format!(
                "structure view {k}: there are {RTAS_VIEWS} (t{SLOT_RTAS}..)"
            )));
        }
        let slot = u8::try_from(slot).map_err(|_| bad(&format!("root parameter {slot}")))?;
        if dword % 8 != 0 {
            return Err(bad(&format!(
                "dword {dword} is not the start of a descriptor (a multiple of 8)"
            )));
        }
        if views.iter().any(|v| u32::from(v.k) == k) {
            return Err(bad(&format!("structure view {k} declared twice")));
        }
        views.push(View {
            k: k as u8,
            slot,
            dword,
            positions,
        });
    }
    if views.is_empty() {
        return Err("it declares no structure view".to_owned());
    }
    Ok((views, heap))
}

/// What an `.interface` file declares ([`Interface`]).
fn read_interface(path: &Path) -> Result<Interface, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("unreadable: {e}"))?;
    let mut f = Interface::default();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        if line.is_empty() {
            continue;
        }
        let bad = |what: &str| format!("line {}: {what}", n + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["user", index, "group-base"] => {
                let index = index
                    .parse()
                    .map_err(|_| bad("not a decimal user-data dword"))?;
                if f.group_base.replace(index).is_some() {
                    return Err(bad("the group base declared twice"));
                }
            }
            ["strides"] => f.strides = true,
            ["sampler", at, w @ ..] if (4..=5).contains(&w.len()) => {
                let at: usize = at
                    .parse()
                    .map_err(|_| bad("not a decimal sampler number"))?;
                if at != f.samplers.len() {
                    return Err(bad(&format!(
                        "sampler {at} where s{} comes next",
                        f.samplers.len()
                    )));
                }
                let compare = match w.get(4) {
                    None => false,
                    Some(&"compare") => true,
                    Some(_) => {
                        return Err(bad("the word after the sampler's four is not `compare`"));
                    }
                };
                let mut words = [0u32; 4];
                for (k, word) in w[..4].iter().enumerate() {
                    words[k] = u32::from_str_radix(word.trim_start_matches("0x"), 16)
                        .map_err(|_| bad("a sampler word that is not hex"))?;
                }
                f.samplers.push((words, compare));
            }
            _ => {
                return Err(bad(
                    "not `user <index> group-base`, `strides` or `sampler <n> <four hex words> [compare]`",
                ));
            }
        }
    }
    Ok(f)
}

/// Extracts the `OpEntryPoint` UTF-8 name from a SPIR-V word stream, defaulting to `"main"`.
fn extract_spirv_entry_point(words: &[u32]) -> String {
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return "main".to_owned();
    }
    let mut idx = 5usize;
    while idx < words.len() {
        let hdr = words[idx];
        let wc = (hdr >> 16) as usize;
        let op = hdr & 0xffff;
        if wc == 0 || idx + wc > words.len() {
            break;
        }
        if op == 15 && wc >= 4 {
            let mut bytes = Vec::with_capacity((wc - 3) * 4);
            for &w in &words[idx + 3..idx + wc] {
                for b in w.to_le_bytes() {
                    if b == 0 {
                        if let Ok(s) = String::from_utf8(bytes)
                            && !s.is_empty()
                        {
                            return s;
                        }
                        return "main".to_owned();
                    }
                    bytes.push(b);
                }
            }
        }
        idx += wc;
    }
    "main".to_owned()
}

/// Loads a `.dxil` container file from the replacement folder.
fn load_dxil(path: &Path) -> Result<((String, &'static str), File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, kind)) = key(name, ".dxil") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.<dxil|spv> (or .views/.interface)"
                .to_owned(),
        );
    };
    let mut bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let c = Container::parse(&bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    if c.raw.len() != bytes.len() {
        return Err(format!("{} bytes, its container {}", bytes.len(), c.raw.len()));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data)
        .map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    if program.kind != kind {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC::RTS0).is_some() {
        return Err(
            "it has a root signature of its own (RTS0); the host's is made from the translation"
                .to_owned(),
        );
    }
    let bindings = bindings(&c)?;
    let digest = victory_shader::emit::container_hash(&bytes[20..]);
    let digest_set = bytes[4..20] != digest;
    if digest_set {
        bytes[4..20].copy_from_slice(&digest);
    }
    let file = File {
        path: path.to_owned(),
        payload: Payload::Dxil {
            bytes,
            digest_set,
            bindings,
            spv_sidecar: None,
        },
        views: Vec::new(),
        heap: false,
        interface: None,
        wide: None,
        od: None,
    };
    Ok(((hash, stage), file))
}

/// Loads a direct precompiled Vulkan SPIR-V (`.spv`) replacement file.
fn load_spv(path: &Path) -> Result<((String, &'static str), File), String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some((hash, stage, _kind)) = key(name, ".spv") else {
        return Err(
            "not named <16 lower-case hex digits>.<vertex|pixel|compute|mesh>.spv".to_owned(),
        );
    };
    let bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    if !is_spirv_bytes(&bytes) {
        return Err(format!(
            "not a valid SPIR-V binary ({} bytes, expected magic 0x{SPIRV_MAGIC:08x})",
            bytes.len()
        ));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let entry_point = extract_spirv_entry_point(&words);
    let file = File {
        path: path.to_owned(),
        payload: Payload::Spirv { bytes, entry_point },
        views: Vec::new(),
        heap: false,
        interface: None,
        wide: None,
        od: None,
    };
    Ok(((hash, stage), file))
}

/// The resources a container binds by register (`PSV0`).
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    let psv = c
        .part(FourCC::PSV0)
        .ok_or("no PSV0 part: its bindings cannot be checked")?
        .data;
    let word = |at: usize| {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count = word(4 + info)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = word(8 + info)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    (0..count)
        .map(|i| {
            let at = 12 + info + i * stride;
            Ok(Binding {
                kind: word(at)?,
                space: word(at + 4)?,
                lower: word(at + 8)?,
                upper: word(at + 12)?,
                structure: stride >= 24 && word(at + 16)? == KIND_STRUCTURE,
            })
        })
        .collect()
}

/// Whether the host's root signature declares register `register` of binding `b`'s kind.
fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| {
        b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r))
    };
    match b.kind {
        2 => {
            (b.space == USER_DATA_SPACE && register == 0 && host.user_data_dwords() > 0)
                || root(&host.root_cbvs)
        }
        4 => {
            root(&host.root_srvs)
                && u8::try_from(register).is_ok_and(is_rtas_slot) == b.structure
        }
        7 => root(&host.root_uavs),
        1 => b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len(),
        _ => false,
    }
}

/// What the host declares for a stage translated as `host`, for the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    let (structures, raw): (Vec<u8>, Vec<u8>) =
        host.root_srvs.iter().partition(|&&s| is_rtas_slot(s));
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; structures t space1 [{}]; raw UAVs u space1 [{}]; immediate samplers s0..s{} space0",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&raw),
        slots(&structures),
        slots(&host.root_uavs),
        host.static_samplers.len() as i64 - 1,
    )
}

/// The declared structure views, for the log.
fn views_text(views: &[View]) -> String {
    if views.is_empty() {
        return "none declared".to_owned();
    }
    let positions = |v: &View| {
        if v.positions {
            format!("+positions(u{},u{})", SLOT_INSTANCES + v.k, SLOT_POOL)
        } else {
            String::new()
        }
    };
    views
        .iter()
        .map(|v| format!("t{}={}/{}{}", SLOT_RTAS + v.k, v.slot, v.dword, positions(v)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether a replacement binds the positions pool (`u<SLOT_POOL> space1`).
fn reads_positions(file: &File) -> bool {
    match &file.payload {
        Payload::Dxil { bindings, .. } => bindings.iter().any(|b| {
            b.kind == 7
                && b.space == ROOT_CBV_SPACE
                && (b.lower..=b.upper).contains(&u32::from(SLOT_POOL))
        }),
        Payload::Spirv { .. } => file.views.iter().any(|v| v.positions),
    }
}

/// vkd3d-proton's hash of a shader (`vkd3d_shader_hash`, FNV-1 over the bytes).
fn fnv1(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        h.wrapping_mul(0x0000_0100_0000_01b3) ^ u64::from(b)
    })
}

/// `host` with the structure views `views` declared.
fn with_views(host: &HostShader, views: &[View]) -> Result<HostShader, String> {
    let mut with = host.clone();
    // Replacement code does not use the translated shader's `s_getpc_b64` code table
    // (`t248`/`t249`) or Victory's SW-walk slot table (`t251`), which share register
    // numbers with `t<SLOT_RTAS + k>` (`t248..=t251`). Clear them when RTAS views
    // are declared so `t248..=t251` bind exclusively to acceleration structures.
    if !views.is_empty() {
        with.code_table.clear();
        with.root_srvs
            .retain(|&s| s != SLOT_CODE_TABLE && s != SLOT_CODE_TABLE_PS && s != SLOT_RT_TABLE);
    }
    for v in views {
        let root = RootType::Other(USER_RTAS + u32::from(v.k));
        if let Some(u) = host.user_data.iter().find(|u| u.root == root) {
            if (u.slot, u.dword) != (v.slot, v.dword) {
                return Err(format!(
                    "it declares structure view {} at root parameter {} dword {}, the translation at root parameter {} \
                     dword {}",
                    v.k, v.slot, v.dword, u.slot, u.dword
                ));
            }
        } else {
            let index = with
                .user_data
                .iter()
                .map(|u| u.index + 1)
                .max()
                .unwrap_or(0);
            with.user_data.push(UserData {
                index,
                slot: v.slot,
                root,
                dword: v.dword,
            });
        }
        let slot = SLOT_RTAS + v.k;
        if !with.root_srvs.contains(&slot) {
            with.root_srvs.push(slot);
        }
        if v.positions {
            for slot in [SLOT_INSTANCES + v.k, SLOT_POOL, SLOT_RT_COUNTS] {
                if !with.root_uavs.contains(&slot) {
                    with.root_uavs.push(slot);
                }
            }
        }
    }
    Ok(with)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NvidiaShadowPolicy {
    UseO3,
    UseOd,
    SkipByOverride,
    SkipMissingOd,
}

/// Selects how `191ecaed66eea3b1` (`CS_ShadowRenderTiledCascades`) is loaded.
fn nvidia_shadow_policy(
    hash: &str,
    stage: &str,
    env_override: Option<&str>,
    driver_version: Option<u32>,
    is_blackwell: bool,
    has_od: bool,
) -> NvidiaShadowPolicy {
    if stage != "compute" || hash != "191ecaed66eea3b1" {
        return NvidiaShadowPolicy::UseO3;
    }
    match env_override.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "o3" | "on") => return NvidiaShadowPolicy::UseO3,
        Some("od") => {
            return if has_od {
                NvidiaShadowPolicy::UseOd
            } else {
                NvidiaShadowPolicy::UseO3
            };
        }
        Some("0" | "off" | "skip") => return NvidiaShadowPolicy::SkipByOverride,
        _ => {}
    }
    if is_blackwell && driver_version.is_some_and(|v| (61600..62100).contains(&v)) {
        return if has_od {
            NvidiaShadowPolicy::UseOd
        } else {
            NvidiaShadowPolicy::SkipMissingOd
        };
    }
    NvidiaShadowPolicy::UseO3
}

/// Puts the replacement for program `hash` of `stage`, if the folder has a
/// usable one, in place of `host`'s code, with the structure views it
/// declares added to the interface.
pub fn apply(hash: &str, stage: &str, host: &mut HostShader) -> Option<AppliedReplacement> {
    let base = entry(hash, stage)?;
    let o3_variant = pick_heap_variant(base);
    let od_variant = base.od.as_deref().and_then(pick_heap_variant);
    let env = env_nvidia_shadow_replace();
    let file = if stage == "compute" && hash == "191ecaed66eea3b1" {
        match nvidia_shadow_policy(hash, stage, env.as_deref(), None, false, od_variant.is_some()) {
            NvidiaShadowPolicy::SkipByOverride => {
                tracing::warn!(
                    hash,
                    "shader replacement skipped by VICTORY_NVIDIA_SHADOW_REPLACE override"
                );
                return None;
            }
            NvidiaShadowPolicy::SkipMissingOd => {
                tracing::warn!(hash, "shader replacement skipped (nvidia-od sidecar missing)");
                return None;
            }
            NvidiaShadowPolicy::UseOd => od_variant?,
            NvidiaShadowPolicy::UseO3 => {
                if env
                    .as_deref()
                    .is_some_and(|v| v.trim().eq_ignore_ascii_case("od"))
                    && od_variant.is_none()
                {
                    tracing::warn!(
                        hash,
                        stage,
                        "VICTORY_NVIDIA_SHADOW_REPLACE=od requested, but nvidia-od variant is missing; falling back to default replacement"
                    );
                }
                o3_variant?
            }
        }
    } else {
        o3_variant?
    };

    let mut with = match with_views(host, &file.views) {
        Ok(with) => with,
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: {why}; the translation is used"
            );
            return None;
        }
    };

    // Replacement HLSL compiled for `larp` binds `t252` (`SLOT_TABLES`) and `t253` (`SLOT_SHIFTS`)
    // when reading descriptor tables / raw buffer shifts / `shows_structure`. Ensure Victory's
    // interface declares `SLOT_SHIFTS` if the replacement binds it (Victory's `t252` is already
    // `SLOT_TABLE_STRIDES` when tables are read; `t253` is bound as `ViewShiftsTable` on Vulkan).
    if let Payload::Dxil { bindings, .. } = &file.payload {
        if bindings.iter().any(|b| {
            b.kind == 4
                && !b.structure
                && b.space == ROOT_CBV_SPACE
                && (b.lower..=b.upper).contains(&u32::from(SLOT_SHIFTS))
        }) && !with.root_srvs.contains(&SLOT_SHIFTS)
        {
            with.root_srvs.push(SLOT_SHIFTS);
        }
        if bindings.iter().any(|b| {
            b.kind == 4
                && !b.structure
                && b.space == ROOT_CBV_SPACE
                && (b.lower..=b.upper).contains(&u32::from(SLOT_TABLES))
        }) && !with.root_srvs.contains(&SLOT_TABLES)
        {
            with.root_srvs.push(SLOT_TABLES);
        }
        let undeclared = bindings.iter().find_map(|b| {
            let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
            (unbounded || (b.lower..=b.upper).any(|r| !declared(&with, b, r))).then_some(b)
        });
        if let Some(b) = undeclared {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %file.path.display(),
                "shader replacement refused: it binds {b}, which the host does not declare for this program (it \
                 declares: {}); the translation is used",
                interface(&with)
            );
            return None;
        }
    } else if file.heap && !with.root_srvs.contains(&SLOT_SHIFTS) {
        with.root_srvs.push(SLOT_SHIFTS);
    }

    let (chosen_path, chosen_bytes, digest_label, is_spirv) = match &file.payload {
        Payload::Dxil {
            bytes,
            digest_set,
            spv_sidecar,
            ..
        } => {
            if prefer_spv()
                && let Some((spv_path, spv_bytes)) = spv_sidecar.as_ref()
            {
                (spv_path.as_path(), spv_bytes.as_slice(), "n/a (direct SPIR-V sidecar)", true)
            } else {
                let d = if *digest_set {
                    "set (the file's did not match)"
                } else {
                    "kept"
                };
                (file.path.as_path(), bytes.as_slice(), d, false)
            }
        }
        Payload::Spirv { bytes, entry_point } => {
            tracing::debug!(hash, stage, entry_point, "shader replacement: using direct SPIR-V");
            (file.path.as_path(), bytes.as_slice(), "n/a (direct SPIR-V)", true)
        }
    };

    if !file.views.is_empty() || file.heap {
        let walks = file.views.len().max(1) as u32;
        with.ray_tracing = RayTracing::Hardware {
            walks,
            whole: walks,
        };
    }

    *host = with;
    host.dxil = chosen_bytes.to_vec();
    REPLACED.fetch_add(1, Relaxed);

    let parsed_hash =
        ReplacementHash::parse(hash).expect("entry validated the replacement hash");
    if file.heap {
        let mut heap = HEAP.lock().unwrap_or_else(|e| e.into_inner());
        if !heap.contains(&parsed_hash) {
            heap.push(parsed_hash);
        }
    }
    if !file.views.is_empty() || file.heap {
        let mut active = ACTIVE_RT.lock().unwrap_or_else(|e| e.into_inner());
        if !active.contains(&parsed_hash) {
            active.push(parsed_hash);
            RT_REPLACED.fetch_add(1, Relaxed);
        }
    }

    let mut view_slots = [None; RTAS_VIEWS as usize];
    for v in &file.views {
        view_slots[usize::from(v.k)] = Some((v.slot, v.dword, v.positions));
    }
    let pos = reads_positions(file);

    tracing::info!(
        hash,
        stage,
        file = %chosen_path.display(),
        format = if is_spirv { "spv" } else { "dxil" },
        size = chosen_bytes.len(),
        blake3 = %&blake3::hash(chosen_bytes).to_hex()[..16],
        vkd3d_hash = format_args!("{:016x}", fnv1(chosen_bytes)),
        digest = digest_label,
        structure_views = %views_text(&file.views),
        heap_structures = file.heap,
        positions = if pos { "read" } else { "not read" },
        interface = %interface(host),
        "shader replaced"
    );

    Some(AppliedReplacement {
        path: chosen_path,
        views: view_slots,
        heap: file.heap,
        reads_positions: pos,
        is_spirv,
    })
}

/// Program `hash` of `stage` does not translate: logged if the folder has a
/// replacement for it without an `.interface` file.
pub fn untranslated(hash: &str, stage: &str) {
    let Some(file) = file(hash, stage) else {
        return;
    };
    if file.interface.is_some() {
        return;
    }
    UNTRANSLATED.fetch_add(1, Relaxed);
    tracing::warn!(
        hash,
        stage,
        file = %file.path.display(),
        "shader replacement not used: the program does not translate, and its binding interface comes from the \
         translation"
    );
}

/// For program `hash` of `stage`, which does not translate, builds the
/// [`HostShader`] interface from the console layout `native` and its
/// `.interface` file.
pub fn without_translation(hash: &str, stage: &str, native: &NativeProgram) -> Option<HostShader> {
    let file = file(hash, stage)?;
    let f = file.interface.as_ref()?;
    let refuse = |why: String| {
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(hash, stage, file = %file.path.display(), "shader replacement refused: {why}");
        None
    };
    if victory_shader::spill::is_spilled(native) {
        return refuse("the program does not translate and has a spilled user-data table".to_owned());
    }
    let mut host = HostShader {
        stage: native.stage,
        dxil: Vec::new(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        code_table: Vec::new(),
        ray_tracing: RayTracing::NoWalks,
    };
    for p in &native.layout {
        match p.root {
            RootType::Constants | RootType::Table => {
                for dword in 0..p.sgprs.max(1) {
                    let index = u32::from(p.user_data) + dword;
                    if !host.user_data.iter().any(|u| u.index == index) {
                        host.user_data.push(UserData {
                            index,
                            slot: p.slot,
                            root: p.root,
                            dword,
                        });
                    }
                }
            }
            RootType::Descriptor => {
                let kinds: Vec<ResourceType> = native
                    .used
                    .iter()
                    .filter(|u| u.slot == p.slot && u.root == p.root)
                    .map(|u| u.kind)
                    .collect();
                let list = match kinds.first() {
                    Some(ResourceType::Cbv) => &mut host.root_cbvs,
                    Some(ResourceType::Srv) => &mut host.root_srvs,
                    Some(ResourceType::Uav) => &mut host.root_uavs,
                    _ => {
                        return refuse(format!(
                            "root descriptor parameter {} is read as {kinds:?}",
                            p.slot
                        ));
                    }
                };
                if !list.contains(&p.slot) {
                    list.push(p.slot);
                }
            }
            RootType::ImmediateSampler | RootType::ResourceHeap | RootType::SamplerHeap => {}
            RootType::Other(n) => return refuse(format!("a layout parameter of kind {n}")),
        }
    }
    let views_in_tables = native
        .used
        .iter()
        .any(|u| u.root == RootType::Table && !matches!(u.kind, ResourceType::Sampler));
    if views_in_tables {
        host.root_srvs.push(SLOT_TABLES);
    }
    if f.strides {
        host.root_srvs.push(SLOT_STRIDES);
    }
    if views_in_tables || f.strides {
        host.root_srvs.push(SLOT_SHIFTS);
    }
    if let Some(index) = f.group_base {
        if host.user_data.iter().any(|u| u.index == index) {
            return refuse(format!(
                "user-data dword {index} is the layout's and the group base's"
            ));
        }
        host.user_data.push(UserData {
            index,
            slot: 0,
            root: RootType::Other(USER_GROUP_BASE),
            dword: 0,
        });
    }
    for &(words, compare) in &f.samplers {
        let mut s = StaticSampler::from_words(words);
        if compare {
            s.filter |= 0x80;
        }
        host.samplers.push(words);
        host.static_samplers.push(s);
    }
    host.user_data.sort_by_key(|u| u.index);
    WITHOUT.fetch_add(1, Relaxed);
    tracing::debug!(
        hash,
        stage,
        file = %file.path.display(),
        interface = %interface(&host),
        "shader replacement: the program does not translate, the replacement's interface is made from the console \
         layout and its .interface file"
    );
    Some(host)
}

/// Whether the replacement in use for program `hash` picks structures from
/// the view heap (its `.views` file's `heap` line).
pub fn heap_structures(hash: &str) -> bool {
    ReplacementHash::parse(hash).is_some_and(|hash| {
        HEAP.lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&hash)
    })
}

/// Programs replaced, files refused and files for programs that do not
/// translate (and have no interface of their own), since the start.
pub fn counts() -> [u64; 3] {
    [
        REPLACED.load(Relaxed),
        REFUSED.load(Relaxed),
        UNTRANSLATED.load(Relaxed),
    ]
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let [replaced, refused, untranslated] = counts();
    let without_translation = WITHOUT.load(Relaxed);
    let rt_replaced = RT_REPLACED.load(Relaxed);
    tracing::debug!(
        replaced,
        rt_replaced,
        without_translation,
        refused,
        untranslated,
        "shader replacements since the start"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    fn make_minimal_spv(entry: &str) -> Vec<u8> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut name_bytes = entry.as_bytes().to_vec();
        name_bytes.push(0);
        while name_bytes.len() % 4 != 0 {
            name_bytes.push(0);
        }
        let wc = 3 + name_bytes.len() / 4;
        words.push(((wc as u32) << 16) | 15); // OpEntryPoint
        words.push(5); // GLCompute
        words.push(1);
        for chunk in name_bytes.chunks_exact(4) {
            words.push(u32::from_le_bytes(chunk.try_into().unwrap()));
        }
        words.into_iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn a_folder_of_sources_or_of_nothing_is_warned_about_and_a_usable_one_is_not() {
        let names = |list: &[&str]| list.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
        let sources = names(&[
            "002e93a6cc2aa355.compute.hlsl",
            "002e93a6cc2aa355.compute.views",
        ]);
        assert!(
            nothing_usable(0, &sources)
                .is_some_and(|w| w.contains("1 HLSL sources") && w.contains("target/shader-replace"))
        );
        assert!(
            nothing_usable(0, &names(&[]))
                .is_some_and(|w| w.contains("no usable replacement in the folder"))
        );
        assert_eq!(nothing_usable(85, &sources), None);
        assert!(
            nothing_usable(0, &names(&["002E93A6CC2AA355.COMPUTE.HLSL"]))
                .is_some_and(|w| w.contains("1 HLSL sources"))
        );
    }

    #[test]
    fn a_folder_of_hlsl_sources_reads_as_nothing_usable_and_its_names_give_the_hint() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir()
            .join(format!("victory-shader-replace-sources-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in [
            "002e93a6cc2aa355.compute.hlsl",
            "02737aba304c298a.compute.HLSL",
            "002e93a6cc2aa355.compute.views",
        ] {
            std::fs::write(dir.join(name), b"// source, not a container").unwrap();
        }
        let files = read(&dir).expect("a readable folder");
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        paths.sort();
        let warning = nothing_usable(files.len(), &file_names(&paths));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(files.is_empty());
        assert!(
            warning.is_some_and(|w| w.contains("2 HLSL sources") && w.contains("target/shader-replace"))
        );
    }

    #[test]
    fn direct_spv_replacement_with_views_and_interface_loads_cleanly() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir()
            .join(format!("victory-shader-replace-spv-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let spv = make_minimal_spv("CSMain");
        std::fs::write(dir.join("6d7fe7745ab9c6d8.compute.spv"), &spv).unwrap();
        std::fs::write(
            dir.join("6d7fe7745ab9c6d8.compute.views"),
            "# comment\n0 1 8 positions\n1 1 32 positions\n2 1 56\nheap\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("6d7fe7745ab9c6d8.compute.interface"),
            "user 7 group-base\nstrides\nsampler 0 00000000 00c00000 18500000 00000000 compare\n",
        )
        .unwrap();
        let files = read(&dir).expect("readable folder");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(files.len(), 1);
        let f = files
            .get(&("6d7fe7745ab9c6d8".to_owned(), "compute"))
            .expect("spv entry present");
        assert!(f.heap);
        assert_eq!(f.views.len(), 3);
        assert!(f.views[0].positions);
        assert!(f.views[1].positions);
        assert!(!f.views[2].positions);
        assert!(f.interface.as_ref().is_some_and(|i| i.strides && i.group_base == Some(7) && i.samplers.len() == 1));
        match &f.payload {
            Payload::Spirv { bytes, entry_point } => {
                assert!(is_spirv_bytes(bytes));
                assert_eq!(entry_point, "CSMain");
            }
            Payload::Dxil { .. } => panic!("expected Spirv payload"),
        }
        assert!(reads_positions(f));
    }

    #[test]
    fn with_views_adds_rtas_positions_and_clears_colliding_slots() {
        let mut host = HostShader {
            stage: HwStage::Cs,
            dxil: Vec::new(),
            user_data: vec![UserData {
                index: 0,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: vec![SLOT_CODE_TABLE, SLOT_RT_TABLE, SLOT_STRIDES],
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            code_table: vec![1, 2, 3],
            ray_tracing: RayTracing::NoWalks,
        };
        let declared_views = vec![
            View { k: 0, slot: 1, dword: 8, positions: true },
            View { k: 2, slot: 1, dword: 56, positions: false },
        ];
        host = with_views(&host, &declared_views).expect("with_views succeeds");
        assert!(host.code_table.is_empty());
        assert!(!host.root_srvs.contains(&SLOT_CODE_TABLE));
        assert!(!host.root_srvs.contains(&SLOT_RT_TABLE));
        assert!(host.root_srvs.contains(&(SLOT_RTAS + 0)));
        assert!(host.root_srvs.contains(&(SLOT_RTAS + 2)));
        assert!(host.root_uavs.contains(&(SLOT_INSTANCES + 0)));
        assert!(host.root_uavs.contains(&SLOT_POOL));
        assert!(host.root_uavs.contains(&SLOT_RT_COUNTS));
        assert!(host.user_data.iter().any(|u| u.root == RootType::Other(USER_RTAS) && u.slot == 1 && u.dword == 8));
        assert!(host.user_data.iter().any(|u| u.root == RootType::Other(USER_RTAS + 2) && u.slot == 1 && u.dword == 56));
    }

    #[test]
    fn replacement_folder_is_looked_for_beside_the_exe_then_in_both_build_tree_layouts() {
        let repo = Path::new("repo");
        let target = repo.join("target");
        let plain = target.join("release");
        assert_eq!(
            candidates(&plain),
            vec![
                plain.join("shader-replace"),
                target.join("shader-replace"),
                repo.join("shader-replace"),
            ]
        );
        let explicit = target.join("x86_64-pc-windows-gnu").join("release");
        assert_eq!(
            candidates(&explicit),
            vec![explicit.join("shader-replace"), target.join("shader-replace")]
        );
    }

    #[test]
    fn a_stale_target_triple_shader_replace_does_not_win_over_the_build_output() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let repo = std::env::temp_dir()
            .join(format!("victory-shader-replace-order-{}-{unique}", std::process::id()));
        let triple = repo.join("target").join("x86_64-pc-windows-gnu");
        let built = repo.join("target").join("shader-replace");
        std::fs::create_dir_all(triple.join("shader-replace")).unwrap();
        std::fs::create_dir_all(triple.join("release")).unwrap();
        std::fs::create_dir_all(&built).unwrap();
        let found = first_folder(&candidates(&triple.join("release")));
        std::fs::remove_dir_all(&repo).unwrap();
        assert_eq!(found, Some(built));
    }

    #[test]
    fn the_sets_that_lose_or_are_never_searched_are_named_and_the_taken_one_is_not() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir()
            .join(format!("victory-shader-replace-others-{}-{unique}", std::process::id()));
        let repo = root.join("repo");
        let package_bin = root.join("Victory").join("bin");
        let packaged = package_bin.join("shader-replace");
        let sibling = root.join("Victory").join("shader-replace");
        let built = repo.join("target").join("shader-replace");
        std::fs::create_dir_all(&packaged).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();
        std::fs::create_dir_all(&built).unwrap();
        std::fs::write(repo.join("Cargo.toml"), "[workspace]\n").unwrap();
        let looked = vec![packaged.clone(), sibling.clone()];
        let from_checkout = other_sets(&packaged, &looked, Some(&repo));
        let from_package = other_sets(&packaged, &looked, Some(&package_bin));
        let deduplicated = other_sets(&built, &[packaged.clone(), built.clone()], Some(&repo));
        let alone = other_sets(&packaged, std::slice::from_ref(&packaged), None);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(from_checkout, vec![sibling.clone(), built.clone()]);
        assert_eq!(from_package, vec![sibling]);
        assert_eq!(deduplicated, vec![packaged]);
        assert!(alone.is_empty());
    }

    #[test]
    fn replacement_hash_uses_inline_u64_and_preserves_filename_format() {
        assert_eq!(
            std::mem::size_of::<ReplacementHash>(),
            std::mem::size_of::<u64>()
        );
        let hash = ReplacementHash::parse("191ecaed66eea3b1").unwrap();
        assert_eq!(hash.0, 0x191ecaed66eea3b1);
        assert!(ReplacementHash::parse("191ECAED66EEA3B1").is_none());
        assert!(ReplacementHash::parse("191ecaed66eea3").is_none());
        assert!(ReplacementHash::parse("191ecaed66eea3bZ").is_none());
        let (parsed, stage, _) = key("191ecaed66eea3b1.compute.dxil", ".dxil").unwrap();
        assert_eq!(ReplacementHash::parse(&parsed), Some(hash));
        assert_eq!(stage, "compute");
        let (parsed_spv, stage_spv, _) = key("191ecaed66eea3b1.compute.spv", ".spv").unwrap();
        assert_eq!(ReplacementHash::parse(&parsed_spv), Some(hash));
        assert_eq!(stage_spv, "compute");
    }

    #[test]
    fn nvidia_shadow_policy_scopes_oom_workaround_to_blackwell_and_selects_od() {
        const H: &str = "191ecaed66eea3b1";
        assert_eq!(
            nvidia_shadow_policy(H, "compute", None, Some(61742), false, true),
            NvidiaShadowPolicy::UseO3
        );
        for drv in [61656, 61664, 61692, 61714] {
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, true),
                NvidiaShadowPolicy::UseOd
            );
            assert_eq!(
                nvidia_shadow_policy(H, "compute", None, Some(drv), true, false),
                NvidiaShadowPolicy::SkipMissingOd
            );
        }
        assert_eq!(
            nvidia_shadow_policy(H, "compute", Some("od"), Some(61742), false, true),
            NvidiaShadowPolicy::UseOd
        );
        assert_eq!(
            nvidia_shadow_policy(H, "compute", Some("off"), Some(62147), true, true),
            NvidiaShadowPolicy::SkipByOverride
        );
    }

    #[test]
    fn the_off_values_and_named_folder_trimming_work() {
        for v in ["0", "off", "none", "OFF", "Off", " None ", "0 "] {
            assert!(off_value(v), "{v:?} turns the replacements off");
        }
        for v in ["1", r"D:\shaders", "offline"] {
            assert!(!off_value(v), "{v:?} is not an off value");
        }
        assert_eq!(
            named_folder(OsStr::new(r"D:\victory\shader-replace ")),
            Some(PathBuf::from(r"D:\victory\shader-replace"))
        );
        assert_eq!(named_folder(OsStr::new("  ")), None);
    }

    #[test]
    fn open_never_aborts_when_folder_is_missing() {
        // Calling open() without any compiled shader-replace folder present must succeed cleanly.
        assert!(open().is_ok());
    }
}
