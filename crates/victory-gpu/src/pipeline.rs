//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// The same 8 bytes as a number, read once here and not on every
    /// dispatch: the key its walking dispatches' card time is added up by
    /// (`crate::host::call_stamps`). The top three bits are cleared (they say
    /// a walk was helped by the hardware's structures, and whether all or
    /// some of its walks were guided by the card), and it is never 0 (no
    /// key).
    #[cfg(windows)]
    pub(crate) key: u64,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// The title's own hash of the program, only for a container made from pieces ([`pieces`]); None for every container the title passed itself, so with `VICTORY_PIPELINE_PIECES` unset it is None everywhere and `is` behaves as plain hash equality.
    #[cfg(windows)]
    program: Option<victory_shader::pieces::ProgramHash>,
    /// The logged hashes of the title's own containers of the same program, from the containers of earlier runs (`known::stock_hashes`), resolved on first ask by `stands_for`.
    #[cfg(windows)]
    stock: OnceLock<Vec<String>>,
    /// A pixel program's part in a mirror's view ([`crate::mirror`]).
    #[cfg(windows)]
    pub(crate) mirror: Option<crate::mirror::Part>,
    /// The registry entry of ours that replaces this program (`crate::ours`), found by name or rule in the container's bytes; None with `VICTORY_OURS` unset. Read it through `ours_entry`, which also finds a container made from pieces.
    #[cfg(windows)]
    ours: Option<u8>,
    /// The same for a container made from pieces, which holds no names: found on first ask through the book of earlier runs (`ours_entry`).
    #[cfg(windows)]
    ours_pieces: OnceLock<Option<u8>>,
    /// Its entry's slots matched against its program (`crate::ours::places`), made at its first bind by `ours_outcome`.
    #[cfg(windows)]
    ours_slots: OnceLock<crate::ours::places::Outcome>,
    /// Its translation, or why it does not translate ([`Shader::refusal`]).
    #[cfg(windows)]
    translated: OnceLock<Result<Translated, String>>,
    /// A pixel shader translated for draws under the console's sample mask
    /// ([`Shader::masked`]).
    #[cfg(windows)]
    masked: bool,
    #[cfg(windows)]
    masked_twin: OnceLock<Arc<Shader>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_of(stage, std::borrow::Cow::Borrowed(bytes))
}

/// The shared container for `bytes`, which are kept as they are when they
/// come owned and no pipeline had them yet (a container put together from
/// loose pieces, [`pieces`]: read from title memory once, into this).
fn shader_of(stage: &'static str, bytes: std::borrow::Cow<[u8]>) -> Arc<Shader> {
    #[cfg(windows)]
    let find_program = pieces::asked();
    #[cfg(not(windows))]
    let find_program = false;
    shader_keyed(stage, bytes, find_program)
}

/// `shader_of`, with whether to read the program key of a container made from
/// pieces: only a run that makes some needs it, so with the switch unset the
/// title's containers are not parsed again under the lock.
#[cfg_attr(not(windows), allow(unused_variables))]
fn shader_keyed(stage: &'static str, bytes: std::borrow::Cow<[u8]>, find_program: bool) -> Arc<Shader> {
    let full = blake3::hash(&bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let made = shader_made(stage, bytes, find_program, &full);
            // counted here and not in `shader_made`, which the book's tool calls for containers it only writes down
            #[cfg(windows)]
            if let Some(index) = made.ours {
                crate::ours::note_recognised(index);
            }
            Arc::new(made)
        })
        .clone()
}

/// The shader of `bytes`, whose BLAKE3 is `full`, as the table keeps it.
#[cfg_attr(not(windows), allow(unused_variables))]
fn shader_made(stage: &'static str, bytes: std::borrow::Cow<[u8]>, find_program: bool, full: &blake3::Hash) -> Shader {
    Shader {
        stage,
        hash: full.to_hex()[..16].to_owned(),
        #[cfg(windows)]
        key: program_key(full.as_bytes()),
        #[cfg(windows)]
        ambient: (stage == "compute").then(|| crate::ambient::role(&bytes)).flatten(),
        // the hash above stays the container's own: the pipeline library and the shader
        // cache key on it, and a pipeline from pieces must not share a key with a stock one
        #[cfg(windows)]
        program: find_program.then(|| victory_shader::pieces::program_of_pieces(&bytes)).flatten(),
        #[cfg(windows)]
        stock: OnceLock::new(),
        #[cfg(windows)]
        mirror: (stage == "pixel").then(|| crate::mirror::part(&bytes)).flatten(),
        // with VICTORY_OURS unset this is None without a look at the bytes
        #[cfg(windows)]
        ours: crate::ours::known(stage, &bytes),
        #[cfg(windows)]
        ours_pieces: OnceLock::new(),
        #[cfg(windows)]
        ours_slots: OnceLock::new(),
        container: bytes.into_owned(),
        #[cfg(windows)]
        translated: OnceLock::new(),
        #[cfg(windows)]
        masked: false,
        #[cfg(windows)]
        masked_twin: OnceLock::new(),
    }
}

/// The shader of `bytes` as [`shader`] makes it (the same stage and hash, so
/// the same pipeline key), but kept by the caller alone: a tool that only
/// writes a pipeline down ahead of a run (`known::note_compute`) lets the
/// container go after it, where the table would hold every one of them (some
/// 60 MB of compute containers) until the process ends.
#[cfg(windows)]
fn shader_alone(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    Arc::new(shader_made(stage, std::borrow::Cow::Borrowed(bytes), pieces::asked(), &full))
}

/// The key of a container whose BLAKE3 begins with `hash`: its first 8
/// bytes in the order the logged hash writes them, the top three bits
/// cleared (the stamps' bits of how its walks ran) and never 0 (see
/// [`Shader::key`]).
#[cfg(windows)]
fn program_key(hash: &[u8; 32]) -> u64 {
    use crate::host::call_stamps::{CALL_STAMP_ASSISTED, CALL_STAMP_MIXED, CALL_STAMP_WHOLE};
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash[..8]);
    (u64::from_be_bytes(first) & !(CALL_STAMP_ASSISTED | CALL_STAMP_WHOLE | CALL_STAMP_MIXED)).max(1)
}

impl Shader {
    /// The program's own name where its container carries one: the first run of letters, digits and underscores that starts with CS_, PS_, VS_, MS_, GS_, HS_, DS_ or AS_ at a word boundary, up to 96 characters. Scans the whole container, so only the diagnostics that name passes (`streamline::targets`, once per pipeline) call it.
    pub(crate) fn program_name(&self) -> Option<String> {
        program_name_in(&self.container)
    }
}

/// The first program name in `bytes`, see [`Shader::program_name`].
fn program_name_in(bytes: &[u8]) -> Option<String> {
    const PREFIXES: [&[u8]; 8] = [
        b"CS_", b"PS_", b"VS_", b"MS_", b"GS_", b"HS_", b"DS_", b"AS_",
    ];
    // a name is cut here so a stray run of text cannot flood a log line
    const LONGEST: usize = 96;
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    for i in 0..bytes.len() {
        let rest = &bytes[i..];
        // a prefix only counts at a word boundary, so "xCS_" is not a name
        if i > 0 && is_word(bytes[i - 1]) {
            continue;
        }
        if !PREFIXES.iter().any(|p| rest.starts_with(p)) {
            continue;
        }
        let len = rest.iter().take(LONGEST).take_while(|&&b| is_word(b)).count();
        // a bare prefix is not a name, keep looking
        if len > 3 {
            return Some(String::from_utf8_lossy(&rest[..len]).into_owned());
        }
    }
    None
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// Oversized mesh templates are linked to a pixel signature at PSO creation.
    mesh_requires_link: bool,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it can store anywhere a later command may read, textures
    /// included ([`writes`]).
    pub(crate) writes: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
    /// Whether this stage's code was replaced by `crate::shader_replace`.
    pub(crate) replaced: bool,
    /// Structure views declared in `<hash>.<stage>.views` (`k = 0..RTAS_VIEWS`):
    /// `(root_param_slot, table_dword, positions)`.
    pub(crate) rtas_views: [Option<(u8, u32, bool)>; crate::shader_replace::RTAS_VIEWS as usize],
    /// Whether `<hash>.<stage>.views` declared `heap` (picks TLAS slots from the view heap).
    pub(crate) heap_structures: bool,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                // Time spent here is part of a slow pipeline's time
                // (`slow-pipelines.txt`); this tells it from the driver's.
                let began = std::time::Instant::now();
                let mut done = translate(&self.container, self.masked);
                let ms = began.elapsed().as_millis() as u64;
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with (before replacement)
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Programs that do not translate can still run if the replacement folder has an
                // `.interface` file beside `<hash>.<stage>.<dxil|spv>`.
                if done.is_err()
                    && let Some(built) =
                        translate_without_translation(&self.hash, self.stage, &self.container)
                {
                    done = Ok(built);
                }
                match &mut done {
                    Ok(t) => {
                        if let Some(applied) =
                            crate::shader_replace::apply(&self.hash, self.stage, &mut t.host)
                        {
                            t.replaced = true;
                            t.rtas_views = applied.views;
                            t.heap_structures = applied.heap;
                            t.mesh_requires_link = false;
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    crate::vulkan_bridge::on_shader_translated(&self.hash, self.stage, &t.host.dxil);
                }
                if let Ok(t) = &done
                    && t.host.root_uavs.contains(&victory_shader::emit::SLOT_PAIR_MISSES)
                {
                    crate::pairmiss::name(&self.container, &self.hash);
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        // where its walks of ray tracing structures run:
                        // none, hardware with how many, or emulated and why
                        ray_tracing = %t.host.ray_tracing,
                        ms,
                        "shader translated"
                    ),
                    // a stage from pieces, with refusing on, was translated
                    // by `pieces::refuse_failed` before its pipeline was handed
                    // out: that pipeline is refused, so no draw of it is
                    // dropped; every other shader's pipelines have no host
                    // pipeline and their draws and dispatches are dropped
                    Err(e) if pieces::refusing() && pieces::is_pieces(&self.container) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        ms,
                        "a stage from pieces does not translate; its pipeline is refused at creation, as with the switch off"
                    ),
                    Err(e) => {
                        refused::untranslated(&self.hash);
                        tracing::warn!(
                            stage = self.stage,
                            hash = %self.hash,
                            error = %e,
                            ms,
                            "shader does not translate; its pipelines' draws are dropped"
                        )
                    }
                }
                // a container from pieces that did not translate is kept
                // for the next run, which refuses it (`pieces::refuse_untranslated`)
                if done.is_err() {
                    pieces::note_untranslated(&self.container);
                }
                done
            })
            .as_ref()
            .ok()
    }

    /// Why it does not translate, once its translation was tried
    /// ([`Shader::translated`]) and failed.
    pub(crate) fn refusal(&self) -> Option<&str> {
        self.translated.get()?.as_ref().err().map(String::as_str)
    }
}

/// With `VICTORY_PIPELINE_PIECES=1`, once per title pipeline (at most 256):
/// what a draw or dispatch dropped without a host pipeline was aimed at, if
/// one of the pipeline's stages is a container from pieces. `shape` says
/// what was drawn and where, and is built only for a pipeline not yet
/// named. The translation state is only peeked at: the title's thread must
/// not wait for a worker's translation.
#[cfg(windows)]
pub(crate) fn note_unbuilt(this: This, shape: impl FnOnce() -> String) {
    if this.is_null() || !pieces::enabled() {
        return;
    }
    let p = pipeline(this);
    // every pipeline is judged once, and one that is not from pieces is
    // remembered too, so that its dropped draws do not parse containers again
    static SEEN: Mutex<Option<HashMap<usize, bool>>> = Mutex::new(None);
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(HashMap::new);
        if seen.contains_key(&(this as usize)) || seen.len() >= 4096 {
            return;
        }
        let room = seen.values().filter(|&&named| named).count() < 256;
        let named = room && p.shaders.iter().any(|s| pieces::is_pieces(&s.container));
        seen.insert(this as usize, named);
        if !named {
            return;
        }
    }
    let stages: Vec<String> = p
        .shaders
        .iter()
        .map(|s| {
            let state = match s.translated.get() {
                Some(Ok(_)) => "translated",
                Some(Err(_)) => "not",
                None => "pending",
            };
            format!("{} {} {state}", s.stage, s.hash)
        })
        .collect();
    tracing::warn!(
        pipeline = format_args!("{:#x}", this as usize),
        stages = %stages.join(", "),
        "a pipeline from pieces has no host pipeline, its draw is dropped: {}",
        shape()
    );
}

#[cfg(windows)]
impl Shader {
    /// The logged hashes of the title's own containers that hold this program, for a shader made from pieces (empty for any other, and when the book of earlier runs has none). The first ask of a shader from pieces may wait for the index of the book that `known::prime` builds on a worker; every later ask is a read.
    fn stands_for(&self) -> &[String] {
        match self.program {
            None => &[],
            Some(p) => self.stock.get_or_init(|| known::stock_hashes(&p)),
        }
    }

    /// Whether this shader is the program that the title's container with logged hash `stock` holds: the same hash, or (for a pipeline made from pieces, whose containers are ours and so have other hashes) a title container of the same program. Every list of stock hashes in the layer (VICTORY_LEAVE_OUT, the interface composite, the bake programs, ...) is matched through this, so a pipeline from pieces is taken for what its program is. Called per draw: for a shader that is not from pieces it is one string comparison.
    pub(crate) fn is(&self, stock: &str) -> bool {
        self.hash == stock || self.stands_for().iter().any(|h| h == stock)
    }

    /// Whether the program carries `name` (one of `known::names()`): in its own container, or for a shader from pieces, which holds no names as text, in a title container of the same program that the book of earlier runs has.
    pub(crate) fn has_name(&self, name: &[u8]) -> bool {
        self.container.windows(name.len()).any(|w| w == name)
            || self.program.is_some_and(|p| known::program_named(&p, name))
    }

    /// The registry entry of ours that replaces this program, if there is one (`crate::ours`): the entry its container's bytes gave when it was made, or for a container made from pieces, which holds no names, the entry whose name, or whose rule's verdict, the book of earlier runs has for its program (decided once, on the first ask, which may wait for the book's index as `has_name` does). None everywhere with `VICTORY_OURS` unset. Any thread; after the first ask it is a read.
    pub(crate) fn ours_entry(&self) -> Option<u8> {
        self.ours_entry_by(|| {
            crate::ours::known_in_book(
                self.stage,
                |name| self.has_name(name),
                |entry| self.program.is_some_and(|p| known::program_ruled(&p, entry)),
            )
        })
    }

    /// The slots of entry `index` (this program's, from `ours_entry`) matched against its translation `t`, made once on first ask: on the thread that first binds the program (a recording thread). A few comparisons over its used list; no device object and no lock but the `OnceLock`'s.
    pub(crate) fn ours_outcome(&self, index: u8, t: &Translated) -> &crate::ours::places::Outcome {
        self.ours_slots
            .get_or_init(|| crate::ours::places::Outcome::of(index, &crate::ours::places::Facts::of(t), &self.hash))
    }

    /// `ours_entry` with the lookup through the book given: `find` runs at most once per shader, and only for a container made from pieces (a program, and no entry from its own bytes); a hit is counted once.
    fn ours_entry_by(&self, find: impl FnOnce() -> Option<u8>) -> Option<u8> {
        if self.ours.is_some() || self.program.is_none() {
            return self.ours;
        }
        *self.ours_pieces.get_or_init(|| {
            let found = find();
            if let Some(index) = found {
                crate::ours::note_recognised(index);
            }
            found
        })
    }
}

#[cfg(windows)]
impl Shader {
    /// This pixel shader as translated for draws under the console's sample
    /// mask (`victory_shader::emit::with_pixel_mask`): another shader to
    /// pipelines and the pipeline library (its hash ends in "-mask").
    pub(crate) fn masked(&self) -> Arc<Shader> {
        self.masked_twin
            .get_or_init(|| {
                Arc::new(Shader {
                    stage: self.stage,
                    hash: format!("{}-mask", self.hash),
                    key: self.key,
                    program: self.program,
                    stock: OnceLock::new(),
                    container: self.container.clone(),
                    ambient: None,
                    mirror: self.mirror,
                    // the registry replaces compute programs; a pixel twin is a later step's
                    ours: None,
                    ours_pieces: OnceLock::from(None),
                    ours_slots: OnceLock::new(),
                    translated: OnceLock::new(),
                    masked: true,
                    masked_twin: OnceLock::new(),
                })
            })
            .clone()
    }

    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::Container;
        let c = Container::parse(&self.container).ok()?;
        victory_shader::native_programs(c.native_part()?.data).ok()
    }
}

#[cfg(windows)]
fn translate(container: &[u8], masked: bool) -> Result<Translated, String> {
    use victory_shader::{Container, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.native_part() {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = if masked {
        crate::shader_cache::host_shader_masked(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    let (stores, stores_by_address) = if programs.is_empty() {
        (true, true)
    } else {
        programs.iter().fold((false, false), |(s, sa), prog| {
            let (ps, psa) = classify_stores(prog);
            (s || ps, sa || psa)
        })
    };
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let writes = stores || programs.iter().any(writes);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    let mesh_requires_link = host.stage == HwStage::Ms
        && victory_shader::emit::mesh_link_enabled()
        && victory_shader::emit::mesh_requires_link(&host.dxil).map_err(|e| e.to_string())?;
    Ok(Translated {
        mesh_requires_link,
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        writes,
        picks: Default::default(),
        replaced: false,
        rtas_views: [None; crate::shader_replace::RTAS_VIEWS as usize],
        heap_structures: false,
    })
}

/// Builds a [`Translated`] shell for a program that did not translate, using
/// the console layout and `<hash>.<stage>.interface` via
/// [`crate::shader_replace::without_translation`].
#[cfg(windows)]
fn translate_without_translation(
    hash: &str,
    stage: &'static str,
    container: &[u8],
) -> Option<Translated> {
    use victory_shader::{Container, HwStage};
    let c = Container::parse(container).ok()?;
    let programs = victory_shader::native_programs(c.native_part()?.data).ok()?;
    let native = programs.iter().find(|p| {
        matches!(
            p.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
        )
    })?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    let (stores, stores_by_address) = programs.iter().fold((false, false), |(s, sa), prog| {
        let (ps, psa) = classify_stores(prog);
        (s || ps, sa || psa)
    });
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => {
            Some(cs.threads)
        }
        _ => None,
    });
    let writes = stores || programs.iter().any(writes);
    let used = native.used.clone();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    Some(Translated {
        mesh_requires_link: false,
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        writes,
        picks: Default::default(),
        replaced: false,
        rtas_views: [None; crate::shader_replace::RTAS_VIEWS as usize],
        heap_structures: false,
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// `VICTORY_BVH_BUILDER=1`, or `VICTORY_RT_NATIVE=1`, which asks for it
/// ([`make::builder_asked`]): upstream's callers and ours agree on when the
/// builder runs.
#[cfg(windows)]
pub(crate) fn builder_allowed() -> bool {
    make::builder_asked()
}

/// Parses `VICTORY_VK_SKIP_SW_BVH` (default `false` / `0`).
///
/// **Verified dependency audit (`vk_rt.rs` + `victory-shader/src/emit/{guide,native}.rs`)**:
/// Unlike `larp-upstream` (which replaces console BVH walkers with pure `TraceRayInline`
/// HLSL shaders in `shaders/replace/` with `SLOT_MEM=0` and intercepts `XboxBvhBuilder.dll`
/// prebuild/build/rehydrate/copy via `bvh.rs`), `victory-broadside-vulkan`'s current
/// `VICTORY_RT_HW=native-card` pipeline still HARD-DEPENDS on `XboxBvhBuilder.dll`'s console
/// BVH GPU buffer output in four places:
/// 1. `vk_rt.rs::record_leaves_pass` (`rt_leaves.rs`) reads the console BLAS header
///    (`dword 3` element count, `dword 13` elements offset) and console triangle leaf nodes
///    (`dwords 12-14` geometry/primitive/pair) at `b.dest_addr` (`fill.dest`) to populate the
///    64 MiB `RT_LEAF_VIEW` table, and console TLAS instance nodes (`dword 28`) in `places_mode`.
/// 2. `victory-shader/src/emit/guide.rs::hw_resolve` reads the console TLAS header (`row`
///    offset 48..56) and console TLAS instance node (`bottom_pointer`, `bottom_base`,
///    `dword 28`) via `SLOT_MEMORY` (`t254`) on every `RayQuery` candidate hit.
/// 3. `victory-shader/src/emit/native.rs` falls back to `NAT_OWN` (and wave walks always
///    walk) console BVH box/triangle nodes built by `XboxBvhBuilder.dll` if `hw_resolve` fails.
/// 4. `victory-hle/src/modules/bvh_builder.rs` (`PostbuildDesc`) relies on `XboxBvhBuilder`
///    writing compacted sizes that the title reads back 1-2 frames later.
///
/// Therefore this defaults to `false` (`0`) today so HW RT stays 100% intact. Once pure-`RayQuery`
/// replacement shaders (`shaders/replace/`, `SLOT_MEM=0`) and `bvh.rs` prebuild/build hooks are
/// ported, flip `VICTORY_VK_SKIP_SW_BVH=1` (or default `true`) to skip all 52 `of_builder`
/// shaders (including `c42a31951201f9a0` and `b0fc38d36f25b863`) at zero GPU cost.
pub(crate) fn parse_vk_skip_sw_bvh(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on")
    })
}

/// Whether `VICTORY_VK_SKIP_SW_BVH=1` is enabled (opt-in; default `false`, see
/// [`parse_vk_skip_sw_bvh`] for the exact `vk_rt` / `hw_resolve` dependencies).
#[cfg(windows)]
pub(crate) fn vk_skip_sw_bvh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_vk_skip_sw_bvh(std::env::var("VICTORY_VK_SKIP_SW_BVH").ok().as_deref()))
}

/// Shader hashes of `XboxBvhBuilder.dll` (`of_builder`) compute pipelines seen at creation,
/// for defense-in-depth dispatch filtering in `vulkan_bridge.rs`.
#[cfg(windows)]
static BUILDER_HASHES: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

#[cfg(windows)]
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn is_builder_shader_key(pso_key: &str) -> bool {
    let Ok(guard) = BUILDER_HASHES.lock() else {
        return false;
    };
    let Some(set) = guard.as_ref() else {
        return false;
    };
    let hash = pso_key.strip_prefix("cs:").unwrap_or(pso_key);
    set.contains(hash)
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    // (`VICTORY_BVH_BUILDER=1`, or `VICTORY_RT_NATIVE=1`, which asks for it.)
    if !make::builder_asked() {
        return false;
    }
    if vk_skip_sw_bvh()
        && crate::vulkan_bridge::bypass_d3d12()
        && crate::vulkan_bridge::rt_is_working()
    {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                "VICTORY_VK_SKIP_SW_BVH=1: skipping XboxBvhBuilder.dll console SW BVH shaders while Vulkan HW RT is active"
            );
        });
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    // Those not made yet (a title that builds right after creating them)
    // all go to the workers first, so that they are made side by side and
    // this thread waits for the slowest instead of making each in turn.
    for p in &b.pipelines {
        make::ahead(p);
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Classifies a console program's store capabilities in a single decode
/// pass, returning `(stores, stores_by_address)`.
///
/// `stores`: the program can store to buffer memory (buffer, typed-buffer,
/// scalar-memory, flat or global store or atomic, or undecodable code).
/// Stores to textures and scratch do not count.
///
/// `stores_by_address`: the program can store through raw addresses (flat
/// or global store or atomic, or undecodable code).
#[cfg(windows)]
fn classify_stores(program: &victory_shader::NativeProgram) -> (bool, bool) {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true);
    };
    let (mut stores, mut by_addr) = (false, false);
    for i in code.iter() {
        if !stores {
            let name = i.name();
            match i.encoding {
                Encoding::Mubuf
                | Encoding::Mtbuf
                | Encoding::Smem
                | Encoding::Flat
                | Encoding::Global => {
                    if name.is_none_or(|n| {
                        (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                    }) {
                        stores = true;
                    }
                }
                Encoding::Sop1 => {
                    if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                        stores = true;
                    }
                }
                _ => {}
            }
        }
        if !by_addr
            && matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name()
                .is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
        {
            by_addr = true;
        }
        if stores && by_addr {
            break;
        }
    }
    (stores, by_addr)
}

/// Whether a console program can store to a texture (an image store or
/// atomic), or code that does not decode: with [`stores`], whether a later
/// command may read what it wrote.
#[cfg(windows)]
fn writes(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        i.encoding == Encoding::Mimg && i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// The host pipeline with its pixel shader translated for the console's
    /// sample mask, made on the first draw under one ([`host_pipeline_masked`]);
    /// `None` without a pixel shader.
    #[cfg(windows)]
    masked: OnceLock<Option<Arc<make::Pending>>>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// Process-local creation ID for correlating a trace across pointer reuse.
    #[cfg(windows)]
    trace_creation: u64,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
    #[cfg(windows)]
    loose_trace::first_bind(this, p.trace_creation, &p.shaders);
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The host pipeline of a title pipeline for a draw under the console's
/// sample mask: its pixel shader discards the pixels the mask leaves out
/// (`victory_shader::emit::with_pixel_mask`). `None` while it is being made
/// (its first use starts that) or when there is none; the draw then takes
/// [`host_pipeline`].
#[cfg(windows)]
pub(crate) fn host_pipeline_masked<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let masked = p
        .masked
        .get_or_init(|| {
            let ps = p.shaders.iter().position(|s| s.stage == "pixel")?;
            let mut shaders = p.shaders.clone();
            shaders[ps] = shaders[ps].masked();
            let graphics = p.host.graphics.as_deref().map(|g| Box::new(g.clone()));
            Some(Arc::new(make::Pending::new(shaders, graphics)))
        })
        .as_ref()?;
    make::made_or_start(masked)
}

/// Whether one of the containers of the title pipeline `this` is one `f`
/// picks (false for none bound). Known at the call, before any host
/// pipeline is made.
#[cfg(windows)]
pub(crate) fn shaders_any(this: This, f: impl Fn(&Shader) -> bool) -> bool {
    !this.is_null() && pipeline(this).shaders.iter().any(|s| f(s))
}

/// A frame reached our window (`VICTORY_HELD_FRAME_MS`).
#[cfg(windows)]
pub(crate) fn presented() {
    make::presented();
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Whether the title's own ray tracing is asked for, by either switch
/// (`VICTORY_BVH_BUILDER=1` or `VICTORY_RT_NATIVE=1`): the one test of it,
/// for what the rest of the crate sets up for the builder.
#[cfg(windows)]
pub(crate) fn builder_asked() -> bool {
    make::builder_asked()
}

/// At a dropped dispatch of a builder pipeline: counts it as left out on
/// purpose when the builder was never asked for (it then shows in the frame
/// line's left-out figure, not as a drop).
#[cfg(windows)]
pub(crate) fn builder_off_counted() {
    if !make::builder_asked() {
        make::count_left_out();
    }
}

/// Draws and dispatches asked of pipelines left out on purpose since the last
/// call (ray-tracing passes without the structure builder).
#[cfg(windows)]
pub(crate) fn take_left_out() -> u64 {
    make::take_left_out()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.iter().any(|h| shader.is(h)))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    #[cfg(windows)] trace: Option<loose_trace::Created>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = make::adopt(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    known::note(host.key(), &shaders, host.graphics.as_deref());
    #[cfg(windows)]
    make::early(&host);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        if let Some(sh) = shaders.first()
            && let Ok(mut set) = BUILDER_HASHES.lock()
        {
            set.get_or_insert_with(std::collections::HashSet::new)
                .insert(sh.hash.clone());
        }
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
        drop(b);
        // With the builder asked for, its programs go to the workers now:
        // the title creates them minutes before its first build, and that
        // first build needs every one of them in the same frame.
        if make::builder_asked() && !(vk_skip_sw_bvh() && crate::vulkan_bridge::bypass_d3d12()) {
            make::ahead(&host);
        }
    }
    #[cfg(windows)]
    if host.graphics.is_none()
        && host.left_out().is_none()
        && (!builder || !vk_skip_sw_bvh())
        && crate::vulkan_bridge::bypass_d3d12()
    {
        make::note_speculative_compute(&host);
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        masked: OnceLock::new(),
        #[cfg(windows)]
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
        #[cfg(windows)]
        trace_creation: trace.as_ref().map_or(0, loose_trace::Created::seq),
    });
    #[cfg(windows)]
    let pointer = std::ptr::from_ref(&*pipeline) as usize;
    let result = object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out);
    #[cfg(windows)]
    if let Some(trace) = trace {
        trace.record(if result == crate::object::S_OK { pointer } else { 0 }, result);
    }
    result
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(windows)]
    let _fb = crate::frame_bound::call(crate::frame_bound::Call::Made);
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders: Vec<_> = stages.filter_map(|(s, c)| copy(s, c)).collect();
    #[cfg(windows)]
    let trace = loose_trace::begin(loose_trace::Operation::Graphics)
        .map(|event| loose_trace::Created::new(event, desc.root as usize, &shaders));
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        #[cfg(windows)]
        trace,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(windows)]
    let _fb = crate::frame_bound::call(crate::frame_bound::Call::Made);
    compute(desc, iid, out, false)
}

fn compute(desc: *const ComputeHead, iid: *const Iid, out: *mut This, _extended: bool) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let shaders: Vec<_> = copy("compute", &desc.stage).into_iter().collect();
    #[cfg(windows)]
    let trace = if _extended {
        loose_trace::begin(loose_trace::Operation::ComputeX)
            .map(|event| loose_trace::Created::new(event, desc.root as usize, &shaders))
    } else {
        None
    };
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        #[cfg(windows)]
        trace,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    _: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    compute(desc, iid, out, true)
}

/// The largest part of a console pipeline that is believed (the biggest seen
/// is 127 KiB of code).
const MAX_LOOSE_PART: usize = 16 << 20;

/// A container holding one `ACCC` part: an `FSPX` of `entries` (kind, data), as
/// the console compiler stores a compute program that another compiler made
/// (`victory_shader::native::fspx_program` reads it back).
fn fspx_container(entries: &[(u32, &[u8])]) -> Vec<u8> {
    let mut fspx = b"FSPX".to_vec();
    fspx.extend(1u32.to_le_bytes());
    fspx.extend((entries.len() as u32).to_le_bytes());
    fspx.extend(0u32.to_le_bytes());
    let mut at = 0x10 + 16 * entries.len();
    for (kind, data) in entries {
        for word in [*kind, at as u32, data.len() as u32, 0] {
            fspx.extend(word.to_le_bytes());
        }
        at += data.len();
    }
    for (_, data) in entries {
        fspx.extend_from_slice(data);
    }
    let size = fspx.len() as u32;
    fspx[12..16].copy_from_slice(&size.to_le_bytes());
    // The container: header, one part offset, the part.
    let total = 0x20 + 4 + 8 + fspx.len();
    let mut out = b"DXBC".to_vec();
    out.extend([0u8; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend(0x24u32.to_le_bytes());
    out.extend(b"ACCC");
    out.extend(size.to_le_bytes());
    out.extend(fspx);
    out
}

/// The container of a description of device method 0x218: the root signature
/// and (address, size) pairs of a compute pipeline's registers (0x1c bytes),
/// hash (0x14), GFX10 code and program metadata, then its registers again.
/// `None` when a part is missing or implausible.
///
/// # Safety
/// Every pair names bytes of the title that are mapped.
unsafe fn loose_compute(desc: &[u64; 11]) -> Option<Vec<u8>> {
    let part = |at: usize| -> Option<&[u8]> {
        let (address, size) = (desc[at], desc[at + 1] as usize);
        // SAFETY: the caller's.
        (address != 0 && (1..=MAX_LOOSE_PART).contains(&size))
            .then(|| unsafe { std::slice::from_raw_parts(address as *const u8, size) })
    };
    Some(fspx_container(&[(0, part(1)?), (1, part(3)?), (6, part(5)?), (7, part(7)?)]))
}

/// Device method 0x218 `(this, description, iid, out)`: a compute pipeline
/// whose console parts come loose, not in a container. They are put into one
/// and the pipeline goes on as any other.
pub(crate) extern "system" fn create_loose_compute(
    _: This,
    desc: *const [u64; 11],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // Off unless `VICTORY_LOOSE_COMPUTE=1`. Answering `E_NOTIMPL` is not going without the
    // pipeline: the title then makes it from a container through method 0x1f0
    // ([`create_compute_x`]), and those containers translate far better than the loose
    // parts do (a play session: 765 compute programs translated with the fallback, 225
    // with this, and 3 % of the draws dropped for want of a host pipeline against 29 %).
    // A 0x218 that succeeds makes the title skip the fallback.
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_LOOSE_COMPUTE").is_some_and(|v| v == "1")) {
        return E_NOTIMPL;
    }
    // SAFETY: the title passes a description (null is tolerated); its pairs
    // name its own mapped bytes.
    let container = unsafe { desc.as_ref().and_then(|desc| loose_compute(desc)) };
    let Some(container) = container else {
        return E_INVALIDARG;
    };
    hand_out(
        vec![shader("compute", &container)],
        #[cfg(windows)]
        None,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// One stage of a deserialize description: the native code and its
/// metadata, each a pointer and a byte count.
#[repr(C)]
pub(crate) struct DeserializedStage {
    code: *const u8,
    code_size: usize,
    metadata: *const u8,
    metadata_size: usize,
}

/// What device method 0x218 (`DeserializeComputePipelineStateX`) takes: the
/// root signature, the pipeline's register packet and metadata, then the
/// compute stage.
#[repr(C)]
pub(crate) struct DeserializeCompute {
    root: This,
    packet: *const u8,
    packet_size: usize,
    metadata: *const u8,
    metadata_size: usize,
    cs: DeserializedStage,
}

/// The kinds of an `FSPX` blob's entries that a compute pipeline has: the
/// register packet, the pipeline metadata, the code and its metadata.
const FSPX_KINDS: [u32; 4] = [0, 1, 6, 7];

/// The parts of a pipeline the console serialized, put back the way its
/// compiler stores them in a shader container: an `FSPX` blob (the four
/// parts, kinds [`FSPX_KINDS`], each 16-byte aligned) as the data of an
/// `ACCC` part, alone in a `DXBC` container. The translator reads that as
/// it reads the FidelityFX shaders that come as such containers
/// (`victory_shader::native::fspx_program`). The container's digest is the
/// blob's BLAKE3, cut to 16 bytes: no console compiler computed it.
pub(crate) fn fspx_container_parts(parts: [&[u8]; 4]) -> Vec<u8> {
    const HEADER: usize = 16;
    let align = |n: usize| n.next_multiple_of(16);
    let mut blob = vec![0u8; align(HEADER + 16 * parts.len())];
    let mut entries = Vec::with_capacity(parts.len());
    for (kind, part) in FSPX_KINDS.into_iter().zip(parts) {
        entries.push((kind, blob.len(), part.len()));
        blob.extend_from_slice(part);
        blob.resize(align(blob.len()), 0);
    }
    let total = blob.len();
    blob[0..4].copy_from_slice(b"FSPX");
    blob[4..8].copy_from_slice(&1u32.to_le_bytes());
    blob[8..12].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    blob[12..16].copy_from_slice(&(total as u32).to_le_bytes());
    for (i, (kind, offset, size)) in entries.into_iter().enumerate() {
        let at = HEADER + 16 * i;
        blob[at..at + 4].copy_from_slice(&kind.to_le_bytes());
        blob[at + 4..at + 8].copy_from_slice(&(offset as u32).to_le_bytes());
        blob[at + 8..at + 12].copy_from_slice(&(size as u32).to_le_bytes());
    }
    // DXBC: magic, digest, version 1.0, total size, one part at 0x24.
    const PART: usize = 0x24;
    let size = PART + 8 + blob.len();
    let mut container = Vec::with_capacity(size);
    container.extend_from_slice(b"DXBC");
    container.extend_from_slice(&blake3::hash(&blob).as_bytes()[..16]);
    container.extend_from_slice(&1u16.to_le_bytes());
    container.extend_from_slice(&0u16.to_le_bytes());
    container.extend_from_slice(&(size as u32).to_le_bytes());
    container.extend_from_slice(&1u32.to_le_bytes());
    container.extend_from_slice(&(PART as u32).to_le_bytes());
    container.extend_from_slice(b"ACCC");
    container.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    container.extend_from_slice(&blob);
    container
}

/// Whether compute pipelines the console serialized are loaded
/// (`VICTORY_DESERIALIZE_COMPUTE=1`). Off by default: refused, the title
/// builds those pipelines itself, from shaders that translate. Loaded, many
/// of its own compute pipelines (not only FidelityFX's) came from console
/// code the translator does not take, and their dispatches were dropped:
/// the scene stayed grey behind the interface (2026-11-28).
fn deserialize_compute_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DESERIALIZE_COMPUTE").is_some_and(|v| v == "1"))
}

/// Device method 0x218 `DeserializeComputePipelineStateX(desc, iid, out)`:
/// a compute pipeline from the parts `SerializeComputePipelineStateX` gave
/// on a console. The title's FidelityFX upscaler loads its pipelines this
/// way, from the same `FSPX` parts its shader containers carry, so they
/// become such a container ([`fspx_container`]) and a pipeline like any
/// other. Like [`create_compute`], the root signature is the one the list
/// binds. Only with [`deserialize_compute_on`]; otherwise refused as an
/// unloaded pipeline is ([`crate::device::unknown_pipeline`]).
pub(crate) extern "system" fn deserialize_compute(
    this: This,
    desc: *const DeserializeCompute,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    if !deserialize_compute_on() {
        return crate::device::unknown_pipeline::<0x218>(this, desc.cast(), iid, out);
    }
    load_compute(desc, iid, out)
}

/// [`deserialize_compute`]'s loading. A description with a part missing,
/// or whose program does not read, fails as a bad argument with `out` null.
fn load_compute(desc: *const DeserializeCompute, iid: *const Iid, out: *mut This) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    // SAFETY: the title passes a description (null is tolerated).
    let Some(d) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let part = |at: *const u8, size: usize| -> Option<&[u8]> {
        // SAFETY: the title passes `size` bytes at each part.
        (!at.is_null() && size > 0).then(|| unsafe { std::slice::from_raw_parts(at, size) })
    };
    let parts = [
        part(d.packet, d.packet_size),
        part(d.metadata, d.metadata_size),
        part(d.cs.code, d.cs.code_size),
        part(d.cs.metadata, d.cs.metadata_size),
    ];
    let [
        Some(packet),
        Some(metadata),
        Some(code),
        Some(code_metadata),
    ] = parts
    else {
        tracing::warn!("DeserializeComputePipelineStateX: a part is missing");
        return E_INVALIDARG;
    };
    let container = fspx_container_parts([packet, metadata, code, code_metadata]);
    if let Err(e) = victory_shader::native::fspx_program(&container[0x2c..]) {
        tracing::warn!(%e, "DeserializeComputePipelineStateX: the program does not read");
        return E_INVALIDARG;
    }
    hand_out(
        vec![shader("compute", &container)],
        #[cfg(windows)]
        None,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(windows)]
    let _fb = crate::frame_bound::call(crate::frame_bound::Call::Made);
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    #[cfg(windows)]
    let event = loose_trace::begin(loose_trace::Operation::Stream);
    #[cfg(windows)]
    let mut root = 0;
    let mut at = 0;
    while desc.size.saturating_sub(at) >= 8 {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if at.checked_add(size).is_none_or(|end| end > desc.size) {
            tracing::warn!(
                kind,
                at,
                size,
                stream = desc.size,
                "truncated pipeline subobject; the rest is ignored"
            );
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8 (may be unaligned).
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        #[cfg(windows)]
        if kind == 0 && event.is_some() && size <= desc.size - at {
            root = loose_trace::stream_root(desc.stream, at + 8);
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    #[cfg(windows)]
    let trace = event.map(|event| loose_trace::Created::new(event, root, &shaders));
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        #[cfg(windows)]
        trace,
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// `GetInformationX(type, options, blob)` (0x58): the console
/// driver's facts about the pipeline's own native shader, its scratch size
/// per wave (type 0) or its symbol table (type 1). The host's translated
/// shaders have neither, so this fails with the blob null, as `_Out_`
/// asks (the generic stub left it as the caller had it); each type is
/// logged once. AMD's upscaler asks on Series S.
extern "system" fn information_x(
    _: This,
    kind: u32,
    _options: u64,
    out: *mut *mut std::ffi::c_void,
) -> HRESULT {
    use std::sync::atomic::{AtomicU32, Ordering};
    static ASKED: AtomicU32 = AtomicU32::new(0);
    if !out.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    if kind < 32 && ASKED.fetch_or(1 << kind, Ordering::Relaxed) & (1 << kind) == 0 {
        tracing::info!(
            kind,
            "GetInformationX: the console shader's information is not known here"
        );
    }
    object::E_NOTIMPL
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[11] = information_x as *const (); // 0x58
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::PIPELINE);

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
pub(crate) mod loose_trace;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub(crate) mod pieces;
#[cfg(windows)]
pub(crate) mod samplers;
#[cfg(windows)]
pub(crate) mod refused;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The 32-hex-char [`make::Pending`] key currently being built on this thread, if any.
#[cfg(windows)]
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn current_pipeline_key() -> Option<String> {
    make::current_key()
}

/// Records an asynchronous pipeline compile duration (`ms`) for `key` into
/// `slow-pipelines.txt` (`library::note_time`).
#[cfg(windows)]
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn note_pipeline_time(key: &str, ms: u64) {
    library::note_time(key, ms);
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
    // pipelines from pieces are matched against the stock hash lists through the book of earlier
    // runs, whose index is built on a worker from here, ahead of the title's first call
    if pieces::asked() {
        known::prime();
    }
}

/// Saves the pipeline cache now if anything was added (at the end of a
/// title's run: a library grown too large is rebuilt with the pipelines the
/// run used, `library::finish`).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    refused::summary(true);
    library::finish();
    crate::vulkan_bridge::flush_pipeline_cache_sync();
}

#[cfg(test)]
mod tests {
    /// A shader of `program` (a container made from pieces when Some), recognised as `ours` from its own bytes.
    #[cfg(windows)]
    fn shader_of(
        program: Option<victory_shader::pieces::ProgramHash>,
        ours: Option<u8>,
    ) -> super::Shader {
        super::Shader {
            stage: "compute",
            hash: "1122334455667788".to_owned(),
            key: 1,
            program,
            stock: std::sync::OnceLock::new(),
            container: Vec::new(),
            ambient: None,
            mirror: None,
            ours,
            ours_pieces: std::sync::OnceLock::new(),
            ours_slots: std::sync::OnceLock::new(),
            translated: std::sync::OnceLock::from(Err(String::new())),
            masked: false,
            masked_twin: std::sync::OnceLock::new(),
        }
    }

    /// An entry found in the container's own bytes is returned without asking the book; a container with no program (the title's own) has nothing to ask it about; a container made from pieces asks once and keeps the answer.
    #[cfg(windows)]
    #[test]
    fn ours_entry_asks_the_book_only_for_a_container_from_pieces_and_once() {
        let never = || -> Option<u8> { panic!("the book was asked") };
        assert_eq!(shader_of(Some([1; 16]), Some(0)).ours_entry_by(never), Some(0));
        assert_eq!(shader_of(None, Some(3)).ours_entry_by(never), Some(3));
        let plain = shader_of(None, None);
        assert_eq!(plain.ours_entry_by(never), None);
        assert!(plain.ours_pieces.get().is_none());
        // the master is unset in the tests, so nothing is recognised through the book either
        assert_eq!(shader_of(Some([1; 16]), None).ours_entry(), None);
        // from pieces: asked once, whatever the answer, and the answer kept (an index past the registry is not counted)
        let calls = std::cell::Cell::new(0);
        let pieces = shader_of(Some([1; 16]), None);
        for _ in 0..3 {
            let found = pieces.ours_entry_by(|| {
                calls.set(calls.get() + 1);
                Some(u8::MAX)
            });
            assert_eq!(found, Some(u8::MAX));
        }
        assert_eq!(calls.get(), 1);
        let none = shader_of(Some([2; 16]), None);
        assert_eq!(none.ours_entry_by(|| None), None);
        assert_eq!(none.ours_entry_by(never), None);
    }

    /// `GetInformationX` (slot 0x58) fails for both of its types and leaves
    /// the blob null, whatever the caller's pointer held.
    #[test]
    fn information_is_refused_with_a_null_blob() {
        type Info =
            extern "system" fn(super::This, u32, u64, *mut *mut std::ffi::c_void) -> super::HRESULT;
        // SAFETY: slot 0x58 holds `information_x`, of this signature.
        let info: Info = unsafe { std::mem::transmute(super::FUNCTIONS.0[0x58 / 8]) };
        for kind in [0, 1] {
            let mut blob = std::ptr::dangling_mut::<std::ffi::c_void>();
            assert_eq!(
                info(std::ptr::null(), kind, 0, &mut blob),
                crate::object::E_NOTIMPL
            );
            assert!(blob.is_null());
        }
        assert_eq!(
            info(std::ptr::null(), 0, 0, std::ptr::null_mut()),
            crate::object::E_NOTIMPL
        );
    }

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    #[test]
    fn program_name_finds_the_first_name_at_a_word_boundary() {
        assert_eq!(
            program_name_in(b"\0\x01..PS_Example_Pass_01\0tail").as_deref(),
            Some("PS_Example_Pass_01")
        );
        assert_eq!(program_name_in(b"xCS_notaname CS_Real").as_deref(), Some("CS_Real"));
        assert_eq!(program_name_in(b"CS_ then VS_Ok").as_deref(), Some("VS_Ok"));
        assert_eq!(program_name_in(b"no names here"), None);
        assert_eq!(program_name_in(b""), None);
    }

    #[test]
    fn program_name_is_cut_at_96() {
        let mut bytes = b"\0CS_".to_vec();
        bytes.extend(std::iter::repeat_n(b'a', 200));
        let name = program_name_in(&bytes).unwrap();
        assert_eq!(name.len(), 96);
        assert!(name.starts_with("CS_aaa"));
    }

    /// The parts of a `VICTORY_DUMP_PSO` file: the 128-byte description, then
    /// each (address, size, bytes).
    fn dumped_parts(file: &[u8]) -> Vec<&[u8]> {
        let (mut parts, mut at) = (Vec::new(), 128);
        while at + 16 <= file.len() {
            let size = u64::from_le_bytes(file[at + 8..at + 16].try_into().unwrap()) as usize;
            parts.push(&file[at + 16..at + 16 + size]);
            at += 16 + size;
        }
        parts
    }

    /// The four parts of a program that does nothing (`s_endpgm`, one thread
    /// to a group), made by hand, go into a container that reads back as one
    /// compute program of that code.
    #[test]
    fn loose_parts_make_a_container_that_reads_back() {
        let code = 0xBF81_0000u32.to_le_bytes();
        // Registers (0x1c bytes): thread-group size 1 x 1 x 1 at +0x0c, flags at +0x12.
        let mut packet = vec![0u8; 0x1c];
        for axis in 0..3 {
            packet[0x0c + 2 * axis] = 1;
        }
        let hash = [0u8; 0x14];
        // Metadata: the header (0x403, its size less 0x14, code dwords, 0, 0x40, first
        // user data dword, no 0x41 record), then the 0x43 record that ends it.
        let mut meta = vec![0u8; 0x18 + 32];
        meta[0..4].copy_from_slice(&0x403u32.to_le_bytes());
        let size = meta.len() as u32 - 0x14;
        meta[4..8].copy_from_slice(&size.to_le_bytes());
        meta[8..12].copy_from_slice(&1u32.to_le_bytes());
        meta[20] = 0x40;
        meta[0x18] = 0x43;
        let container = fspx_container(&[(0, &packet), (1, &hash), (6, &code), (7, &meta)]);
        let c = victory_shader::Container::parse(&container).expect("a container");
        let part = c.part(victory_shader::FourCC::ACCC).expect("the ACCC part");
        let programs = victory_shader::native_programs(part.data).expect("reads as native programs");
        let [program] = programs.as_slice() else { panic!("{} programs", programs.len()) };
        assert_eq!(program.stage, victory_shader::HwStage::Cs);
        assert_eq!(program.code, code);
        // The same parts give the same container; another code another one.
        let again = fspx_container(&[(0, &packet), (1, &hash), (6, &code), (7, &meta)]);
        assert_eq!(container, again);
        let other = fspx_container(&[(0, &packet), (1, &hash), (6, &[0u8; 4]), (7, &meta)]);
        assert_ne!(container, other);
    }

    /// `VICTORY_TEST_PSO_DIR=<dir>` of `VICTORY_DUMP_PSO` files: every
    /// `0x218-*.bin` goes into a container, which has to read as a compute
    /// program and translate.
    #[test]
    #[ignore = "needs VICTORY_TEST_PSO_DIR"]
    fn loose_compute_dumps_translate() {
        let Some(dir) = std::env::var_os("VICTORY_TEST_PSO_DIR") else { return };
        // A host with 32 lanes in a wave, as the run's GPU says.
        victory_shader::emit::set_host_max_wave(32);
        let (mut seen, mut read, mut translated) = (0, 0, 0);
        let mut errors = std::collections::BTreeMap::<String, u32>::new();
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            if !entry.file_name().to_string_lossy().starts_with("0x218-") {
                continue;
            }
            let file = std::fs::read(entry.path()).unwrap();
            let parts = dumped_parts(&file);
            let [packet, hash, code, meta, ..] = parts.as_slice() else { continue };
            seen += 1;
            let container = fspx_container(&[(0, packet), (1, hash), (6, code), (7, meta)]);
            let c = victory_shader::Container::parse(&container).unwrap();
            let part = c.part(victory_shader::FourCC::ACCC).unwrap();
            match victory_shader::native_programs(part.data) {
                Ok(programs) if programs.len() == 1 => read += 1,
                other => {
                    *errors.entry(format!("read: {:?}", other.err())).or_default() += 1;
                    continue;
                }
            }
            match victory_shader::emit::translate(&container) {
                Ok(_) => translated += 1,
                Err(e) => *errors.entry(format!("translate: {e}")).or_default() += 1,
            }
        }
        eprintln!("{seen} dumps, {read} read, {translated} translated");
        for (what, n) in &errors {
            eprintln!("  {n:4} {what}");
        }
        assert!(seen > 0 && read == seen, "{seen} dumps, {read} read");
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    /// A compute pipeline's serialized parts, made up: an 8x4x2 group of
    /// wave32 lanes, two code dwords, no resources (the metadata's records
    /// end at once with the hash record).
    fn compute_parts() -> [Vec<u8>; 4] {
        let mut packet = vec![0u8; 0x1c];
        for (i, n) in [8u16, 4, 2].into_iter().enumerate() {
            packet[0x0c + 2 * i..0x0e + 2 * i].copy_from_slice(&n.to_le_bytes());
        }
        packet[0x12..0x14].copy_from_slice(&(1u16 << 4).to_le_bytes());
        packet[0x14..0x18].copy_from_slice(&3u32.to_le_bytes());
        packet[0x18..0x1c].copy_from_slice(&0x90u32.to_le_bytes());
        let metadata = vec![7u8; 20];
        let code = [0xbf81_0000u32, 0xbf81_0000]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>();
        let mut code_metadata = vec![0u8; 0x18 + 32];
        code_metadata[0..4].copy_from_slice(&0x403u32.to_le_bytes());
        code_metadata[4..8].copy_from_slice(&((0x18 + 32 - 0x14) as u32).to_le_bytes());
        code_metadata[8..12].copy_from_slice(&2u32.to_le_bytes());
        code_metadata[0x18] = 0x43;
        [packet, metadata, code, code_metadata]
    }

    /// The parts come back as the compiler's own containers carry them: the
    /// translator's reader finds the same program in them.
    #[test]
    fn serialized_compute_parts_read_as_a_shader_container() {
        let parts = compute_parts();
        let container = fspx_container_parts([&parts[0], &parts[1], &parts[2], &parts[3]]);
        let c = victory_shader::Container::parse(&container).unwrap();
        assert_eq!(c.parts.len(), 1);
        let accc = c.part(victory_shader::FourCC::ACCC).unwrap();
        let programs = victory_shader::native_programs(accc.data).unwrap();
        assert_eq!(programs.len(), 1);
        let p = &programs[0];
        assert!(!p.wave64);
        assert_eq!(p.vgprs, 32);
        assert_eq!(p.code, parts[2]);
        match &p.io {
            victory_shader::native::StageIo::Cs(cs) => {
                assert_eq!(cs.threads, [8, 4, 2]);
                assert_eq!(cs.rsrc2, 0x90);
            }
            other => panic!("not a compute program: {other:?}"),
        }
    }

    /// `DeserializeComputePipelineStateX` makes a pipeline of that container;
    /// one with a part missing or a program that does not read fails with
    /// `out` null.
    #[test]
    fn serialized_compute_pipelines_load() {
        let parts = compute_parts();
        let stage = |code: &[u8], meta: &[u8]| DeserializedStage {
            code: code.as_ptr(),
            code_size: code.len(),
            metadata: meta.as_ptr(),
            metadata_size: meta.len(),
        };
        let desc = |cs| DeserializeCompute {
            root: std::ptr::null(),
            packet: parts[0].as_ptr(),
            packet_size: parts[0].len(),
            metadata: parts[1].as_ptr(),
            metadata_size: parts[1].len(),
            cs,
        };
        let mut p = std::ptr::dangling();
        let whole = desc(stage(&parts[2], &parts[3]));
        assert_eq!(
            load_compute(&whole, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        let expected = fspx_container_parts([&parts[0], &parts[1], &parts[2], &parts[3]]);
        assert_eq!(shaders(p), [("compute", expected)]);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);

        let mut q = std::ptr::dangling();
        let no_code = desc(stage(&[], &parts[3]));
        assert_eq!(
            load_compute(&no_code, &PIPELINE_IIDS[0], &mut q),
            E_INVALIDARG
        );
        assert!(q.is_null());
        // The code's size disagrees with its metadata.
        let short = desc(stage(&parts[2][..4], &parts[3]));
        let mut r = std::ptr::dangling();
        assert_eq!(
            load_compute(&short, &PIPELINE_IIDS[0], &mut r),
            E_INVALIDARG
        );
        assert!(r.is_null());
    }

    /// Every `FSPX` blob in the title's FidelityFX upscaler, taken apart
    /// into the parts a deserialize description holds and put back with
    /// [`fspx_container`], reads as the same program as the blob itself.
    /// `VICTORY_FFX_DLL` names the DLL (`amd_fidelityfx_upscaler_xbox.dll`).
    #[test]
    #[ignore = "needs the title's FidelityFX upscaler: set VICTORY_FFX_DLL"]
    fn the_upscalers_serialized_pipelines_read_back() {
        let path = std::env::var_os("VICTORY_FFX_DLL").expect("VICTORY_FFX_DLL");
        let image = std::fs::read(path).unwrap();
        let le32 =
            |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        let mut checked = 0;
        let mut at = 0;
        while let Some(found) = image[at..].windows(4).position(|w| w == b"FSPX") {
            let start = at + found;
            at = start + 4;
            let Some(blob) = image.get(start..start + le32(&image, start + 12)) else {
                continue;
            };
            let part = |kind: usize| {
                (0..le32(blob, 8))
                    .map(|i| 16 + 16 * i)
                    .find(|&e| le32(blob, e) == kind)
                    .map(|e| {
                        let (offset, size) = (le32(blob, e + 4), le32(blob, e + 8));
                        &blob[offset..offset + size]
                    })
            };
            let (Some(packet), Some(metadata), Some(code), Some(meta)) =
                (part(0), part(1), part(6), part(7))
            else {
                continue;
            };
            let original = victory_shader::native::fspx_program(blob).unwrap();
            let container = fspx_container_parts([packet, metadata, code, meta]);
            let back = victory_shader::native::fspx_program(&container[0x2c..]).unwrap();
            assert_eq!(
                format!("{back:?}"),
                format!("{original:?}"),
                "blob at {start:#x}"
            );
            checked += 1;
        }
        assert!(checked > 0, "no FSPX blob found");
        println!("{checked} serialized pipelines read back");
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    /// a container made from pieces whose metadata ends in a 0x43 record holding `digest`
    #[cfg(windows)]
    fn container_from_pieces(digest: [u8; 16]) -> Vec<u8> {
        let mut packet = [0u8; victory_shader::pieces::COMPUTE_PACKET];
        packet[0x0c..0x12].copy_from_slice(&[8, 0, 8, 0, 1, 0]);
        packet[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        let mut code = 0xBF81_0000u32.to_le_bytes().to_vec();
        code.resize(16, 0);
        // a 0x18 byte header (kind at 0, code dwords at 8), then one 32 byte record
        let mut meta = vec![0u8; 0x18 + 32];
        meta[0..4].copy_from_slice(&0x403u32.to_le_bytes());
        meta[8..12].copy_from_slice(&((code.len() / 4) as u32).to_le_bytes());
        meta[0x18] = 0x43;
        meta[0x18 + 4..0x18 + 20].copy_from_slice(&digest);
        let mut draft = victory_shader::pieces::compute(&packet, code.len(), meta.len()).unwrap();
        let (c, m) = (draft.code.clone(), draft.metadata.clone());
        draft.bytes[c].copy_from_slice(&code);
        draft.bytes[m].copy_from_slice(&meta);
        draft.bytes
    }

    /// a title style container: one HASH part (a dword of flags, then the digest)
    #[cfg(windows)]
    fn container_of_title(digest: [u8; 16]) -> Vec<u8> {
        let mut out = b"DXBC".to_vec();
        out.extend([0u8; 16]);
        out.extend(1u32.to_le_bytes());
        out.extend(64u32.to_le_bytes());
        out.extend(1u32.to_le_bytes());
        out.extend(36u32.to_le_bytes());
        out.extend(b"HASH");
        out.extend(20u32.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(digest);
        out
    }

    #[cfg(windows)]
    #[test]
    fn a_shader_from_pieces_stands_for_the_stock_hash_of_its_program() {
        let digest: [u8; 16] = std::array::from_fn(|i| i as u8 + 1);
        let made = shader_keyed("compute", std::borrow::Cow::Owned(container_from_pieces(digest)), true);
        assert_eq!(made.program, Some(digest));
        // the title's own container of the same program is not from pieces
        let stock = shader("compute", &container_of_title(digest));
        assert_eq!(stock.program, None);
        assert_ne!(stock.hash, made.hash);
        // the book's answer is injected so the process wide cache folder stays untouched
        made.stock.set(vec![stock.hash.clone()]).unwrap();
        assert!(made.is(&stock.hash));
        assert!(made.is(&made.hash));
        assert!(!made.is("0000000000000000"));
        // a title container never stands for one from pieces: plain equality
        assert!(!stock.is(&made.hash));
        assert!(stock.is(&stock.hash));
        // a program the book has nothing on matches nothing but its own hash
        let other: [u8; 16] = std::array::from_fn(|i| 0x20 + i as u8);
        let lone = shader_keyed("compute", std::borrow::Cow::Owned(container_from_pieces(other)), true);
        assert_eq!(lone.program, Some(other));
        lone.stock.set(Vec::new()).unwrap();
        assert!(lone.is(&lone.hash));
        assert!(!lone.is(&stock.hash));
        assert!(!lone.is(&made.hash));
    }

    /// A compute container found in the title's files is written down under
    /// the key the title's own creation of its pipeline gets: one "compute"
    /// shader, no graphics state, by the same constructor. A container with
    /// no native part holds no compute program and gives none.
    #[cfg(windows)]
    #[test]
    fn a_compute_program_is_noted_under_the_title_s_key() {
        // (a digest of its own: the other test's containers are in the shared table)
        let digest: [u8; 16] = std::array::from_fn(|i| 0x40 + i as u8);
        let c = container_from_pieces(digest);
        let (noted, key, left_out) = known::compute_key(&c).expect("a compute program");
        let created = make::Pending::new(vec![shader("compute", &c)], None);
        assert_eq!(key, created.key());
        assert_eq!(key.len(), 32);
        assert_eq!((noted.stage, noted.container.as_slice()), ("compute", c.as_slice()));
        // the same shader a creation of the same bytes gets, kept by no table
        let shared = shader("compute", &c);
        assert_eq!(noted.hash, shared.hash);
        assert!(!Arc::ptr_eq(&noted, &shared));
        assert!(!left_out);
        // a graphics state makes another pipeline with another key
        let graphics = make::Pending::new(vec![shader("compute", &c)], Some(Box::default()));
        assert_ne!(graphics.key(), key);
        // no native part, no program, no pipeline
        assert!(known::compute_key(&container_of_title(digest)).is_none());
        assert!(known::compute_key(b"not a container").is_none());
        assert!(known::compute_key(&[]).is_none());
    }
}

#[cfg(test)]
mod safety_tests {
    use super::*;
    use crate::object::{S_OK, slot};

    struct PipelineGuard(This);
    impl PipelineGuard {
        fn release_now(&mut self) -> u32 {
            let ptr = std::mem::replace(&mut self.0, std::ptr::null());
            if ptr.is_null() {
                0
            } else {
                slot::<extern "system" fn(This) -> u32>(ptr, 0x10)(ptr)
            }
        }
    }
    impl Drop for PipelineGuard {
        fn drop(&mut self) {
            let _ = self.release_now();
        }
    }

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn unaligned_stream_yields_its_shaders() {
        let vs = [1u8, 2, 3, 4];
        let mut backing = [0u64; 5];
        // SAFETY: `backing` is 40 contiguous bytes; slicing at +1 leaves 39
        // bytes and guarantees non-8-byte alignment.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), size_of_val(&backing))
        };
        let stream = &mut bytes[1..25];
        assert_ne!(stream.as_ptr() as usize % 8, 0);
        stream[0..4].copy_from_slice(&1u32.to_le_bytes());
        stream[8..16].copy_from_slice(&(vs.as_ptr() as usize).to_le_bytes());
        stream[16..24].copy_from_slice(&vs.len().to_le_bytes());

        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut raw = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut raw),
            S_OK
        );
        let mut p = PipelineGuard(raw);
        assert_eq!(shaders(p.0), [("vertex", vs.to_vec())]);
        assert_eq!(p.release_now(), 0);
    }

    #[test]
    fn truncated_shader_subobject_does_not_read_past_stream() {
        let mut stream = [0u8; 16];
        stream[0..4].copy_from_slice(&1u32.to_le_bytes());
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut raw = std::ptr::null();
        assert_eq!(
            create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut raw),
            S_OK
        );
        let mut p = PipelineGuard(raw);
        assert!(shaders(p.0).is_empty());
        assert_eq!(p.release_now(), 0);
    }

    #[test]
    fn vk_skip_sw_bvh_defaults_off_and_parses_opt_in() {
        assert!(!parse_vk_skip_sw_bvh(None));
        assert!(!parse_vk_skip_sw_bvh(Some("")));
        assert!(!parse_vk_skip_sw_bvh(Some("0")));
        assert!(!parse_vk_skip_sw_bvh(Some("false")));
        assert!(!parse_vk_skip_sw_bvh(Some("off")));
        assert!(parse_vk_skip_sw_bvh(Some("1")));
        assert!(parse_vk_skip_sw_bvh(Some(" true ")));
        assert!(parse_vk_skip_sw_bvh(Some("ON")));
    }
}
