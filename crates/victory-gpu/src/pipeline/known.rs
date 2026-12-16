//! Every pipeline the title has ever created, kept on disk
//! (`VICTORY_PIPELINE_BOOK=1`), and their host pipelines made ahead of a run
//! (`victory warm`), so that the driver's own cache on disk has them before
//! a draw asks for one.
//!
//! The title creates 84,000 pipelines while it loads and draws with some
//! 2,000 of them; which ones is known from earlier runs (`library`), and
//! those are made during loading. One met for the first time (a place never
//! seen, or everything after a change of the translator or of the driver) is
//! compiled when a draw wants it. Making all of them in the running title
//! (`VICTORY_EARLY_ALL=1`) ended it inside the driver's compiler; made here,
//! a compiler that crashes or hangs ends a child process, costs that pipeline
//! alone and is named in `warm-bad.txt`.
//!
//! Two files beside the library, both only ever added to (a torn end is cut
//! off): `known-shaders.bin` (stage, hash, length, container) and
//! `known-pipelines.bin` (length, then the key, the shaders' stages and
//! hashes, and the graphics state). They hold the title's own code: they stay
//! in the cache folder.
//!
//! A compute pipeline is its one container and nothing else, so those the
//! title's files hold are written down ahead by `victory precompile`
//! ([`note_compute`]) under the key the title's own creation gives them, and
//! `warm` makes them on a PC no run has written anything down on yet. That
//! opens the book in a tool, which cuts a torn end off as a run does: not
//! while the game is running.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

const SHADERS: &str = "known-shaders.bin";
const PIPELINES: &str = "known-pipelines.bin";
/// Stages by their number in the files.
const STAGES: [&str; 8] =
    ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// `VICTORY_PIPELINE_BOOK=1`: the pipelines the title creates are kept.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_BOOK").is_some_and(|v| v == "1"))
}

struct Book {
    dir: PathBuf,
    /// The files are read on the book's own thread; until they are, what the
    /// title creates waits in `waiting`.
    loaded: bool,
    waiting: Vec<Noted>,
    keys: HashSet<[u8; 16]>,
    shaders: HashSet<[u8; 32]>,
    /// Not yet written: shaders, then pipelines.
    new: [Vec<u8>; 2],
    added: usize,
}

struct Noted {
    id: [u8; 16],
    shaders: Vec<Arc<Shader>>,
    state: Option<Vec<u8>>,
}

impl Book {
    fn new(dir: PathBuf) -> Self {
        Book {
            dir,
            loaded: false,
            waiting: Vec::new(),
            keys: HashSet::new(),
            shaders: HashSet::new(),
            new: Default::default(),
            added: 0,
        }
    }

    fn note(&mut self, id: [u8; 16], shaders: &[Arc<Shader>], state: Option<&[u8]>) {
        if !self.loaded {
            self.waiting.push(Noted { id, shaders: shaders.to_vec(), state: state.map(<[u8]>::to_vec) });
            return;
        }
        if shaders.is_empty() || !self.keys.insert(id) {
            return;
        }
        let mut entry = id.to_vec();
        entry.push(shaders.len() as u8);
        for s in shaders {
            let hash = *blake3::hash(&s.container).as_bytes();
            let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u8;
            entry.push(stage);
            entry.extend(hash);
            if self.shaders.insert(hash) {
                let new = &mut self.new[0];
                new.push(stage);
                new.extend(hash);
                new.extend((s.container.len() as u32).to_le_bytes());
                new.extend(&s.container);
            }
        }
        entry.push(u8::from(state.is_some()));
        entry.extend(state.unwrap_or_default());
        self.new[1].extend((entry.len() as u32).to_le_bytes());
        self.new[1].extend(entry);
        self.added += 1;
    }

    /// The files were read: what waited is noted against them.
    fn read(&mut self, keys: HashSet<[u8; 16]>, shaders: HashSet<[u8; 32]>) {
        self.keys.extend(keys);
        self.shaders.extend(shaders);
        self.loaded = true;
        for w in std::mem::take(&mut self.waiting) {
            self.note(w.id, &w.shaders, w.state.as_deref());
        }
    }

    /// What is to be written, and where.
    fn take(&mut self) -> Option<(PathBuf, [Vec<u8>; 2], usize)> {
        (self.added > 0).then(|| (self.dir.clone(), std::mem::take(&mut self.new), std::mem::take(&mut self.added)))
    }
}

static BOOK: OnceLock<Option<&'static Mutex<Book>>> = OnceLock::new();

fn book() -> Option<&'static Mutex<Book>> {
    *BOOK.get_or_init(|| {
        // (not in a read-only process: `use_library_read_only` leaves the book closed)
        let dir = super::library::folder().filter(|_| on() && !super::library::read_only())?;
        let book: &'static Mutex<Book> = Box::leak(Box::new(Mutex::new(Book::new(dir.clone()))));
        let spawned = std::thread::Builder::new().name("victory-known".into()).spawn(move || {
            let (keys, shaders) = read(&dir);
            tracing::info!(pipelines = keys.len(), shaders = shaders.len(), "title pipelines known from earlier runs");
            book.lock().unwrap_or_else(|e| e.into_inner()).read(keys, shaders);
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                flush(book);
            }
        });
        spawned.ok().map(|_| book)
    })
}

/// The keys and shaders in the files in `dir`, each file cut back to its
/// last whole entry so that what is added after it can be read.
fn read(dir: &Path) -> (HashSet<[u8; 16]>, HashSet<[u8; 32]>) {
    let _ = std::fs::create_dir_all(dir);
    let mut keys = HashSet::new();
    let mut shaders = HashSet::new();
    let ends = [
        walk_shaders(dir, |_, hash, _, _| {
            shaders.insert(hash);
        }),
        // (A read that fails truncates nothing: its end is past any length.)
        walk_pipelines(dir, |_, bytes| {
            keys.extend(bytes.first_chunk::<16>().copied());
        })
        .unwrap_or(u64::MAX),
    ];
    for (file, end) in [SHADERS, PIPELINES].iter().zip(ends) {
        let path = dir.join(file);
        if std::fs::metadata(&path).is_ok_and(|m| m.len() > end)
            && let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path)
        {
            let _ = f.set_len(end);
        }
    }
    (keys, shaders)
}

/// The title created a pipeline. The book is read on its own thread, so the
/// first of these does not wait for the files.
pub(super) fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    let Some(book) = book() else { return };
    if shaders.is_empty() {
        return;
    }
    let mut id = [0u8; 16];
    for (at, b) in id.iter_mut().enumerate() {
        *b = key.get(2 * at..2 * at + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).unwrap_or(0);
    }
    let state = graphics.map(|g| {
        let mut bytes = Vec::new();
        g.put(&mut bytes);
        bytes
    });
    book.lock().unwrap_or_else(|e| e.into_inner()).note(id, shaders, state.as_deref());
}

/// Writes what was noted.
fn flush(book: &Mutex<Book>) {
    // One writer at a time, from taking the notes to their end on disk: the
    // 2 s writer and `write_noted` both come here, each appends to two files,
    // and `write_noted` must not return while the other is still writing.
    static WRITING: Mutex<()> = Mutex::new(());
    let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let Some((dir, new, added)) = book.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    for (file, bytes) in [SHADERS, PIPELINES].iter().zip(&new) {
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(file))
            .and_then(|mut f| f.write_all(bytes));
        if let Err(e) = written {
            tracing::warn!(error = %e, file, "title pipelines not written down");
            return;
        }
    }
    tracing::info!(pipelines = added, "title pipelines written down");
}

/// Writes what was noted now, for a process that ends (or reads the files
/// back) before the 2 s writer comes round: `victory precompile`.
pub fn write_noted() {
    let Some(book) = book() else { return };
    // The files are read on the book's own thread (upstream 853af252), and
    // what is noted before that waits in the book: a tool that ends now
    // waits for the read first, or its notes would end with the process.
    // (Bounded: a read thread that never finishes must not hold it forever.)
    let began = std::time::Instant::now();
    while !book.lock().unwrap_or_else(|e| e.into_inner()).loaded {
        if began.elapsed() > std::time::Duration::from_secs(600) {
            tracing::warn!("title pipelines not written down: the book was not read in 10 minutes");
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    flush(book);
}

/// The shader, the key and whether it is left out on purpose of the compute
/// pipeline the title creates from `container` alone; `None` unless the
/// container holds a compute program. The key is the one the title's own
/// creation gets (`create_compute` hands out one "compute" shader and no
/// graphics state), by the same constructor.
pub(super) fn compute_key(container: &[u8]) -> Option<(Arc<Shader>, String, bool)> {
    use victory_shader::{Container, DxilProgram, FourCC, HwStage, ShaderKind};
    // the programs found as a translation finds them (pipeline.rs's `translate`)
    let c = Container::parse(container).ok()?;
    let part = c.native_part()?;
    // A DXIL part names its kind in its program's head: an amplification
    // program runs as a compute program on the console's hardware too, and
    // is no compute pipeline. (An ACCC part or one from pieces has no head.)
    if part.fourcc == FourCC::DXIL
        && let Ok(program) = DxilProgram::parse(part.data)
        && program.kind != ShaderKind::Compute
    {
        return None;
    }
    let programs = victory_shader::native_programs(part.data).ok()?;
    // compute programs only, and at least one
    if programs.is_empty() || programs.iter().any(|p| p.stage != HwStage::Cs) {
        return None;
    }
    // kept by no table: the caller lets the container go once it is written down
    let shader = super::shader_alone("compute", container);
    let pending = super::make::Pending::new(vec![shader.clone()], None);
    let left_out = pending.left_out().is_some();
    Some((shader, pending.key().to_owned(), left_out))
}

/// Writes down the compute pipeline of `container` ahead of a run, as the
/// title's creation of it would ([`note`]); its key, for the pipelines to
/// make, unless it is left out on purpose (named in `VICTORY_LEAVE_OUT`, the
/// ray-tracing resolves without the structure builder, ...): that one is
/// written down as a run writes it, and never asked for, as a run never
/// makes it. `None` too without a book (`VICTORY_PIPELINE_BOOK=1` and the
/// cache folder), and for a container without a compute program.
pub fn note_compute(container: &[u8]) -> Option<String> {
    // no book: nothing is written down, and no container is read for it
    book()?;
    let (shader, key, left_out) = compute_key(container)?;
    note(&key, std::slice::from_ref(&shader), None);
    (!left_out).then_some(key)
}

/// Calls `f` with each container's stage, hash, place and length; where the
/// last whole one ends.
fn walk_shaders(dir: &Path, mut f: impl FnMut(u8, [u8; 32], u64, u32)) -> u64 {
    let Ok(file) = std::fs::File::open(dir.join(SHADERS)) else { return 0 };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut file = std::io::BufReader::new(file);
    let mut at = 0;
    let mut head = [0u8; 37];
    while file.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]);
        if at + 37 + u64::from(size) > len || file.seek_relative(i64::from(size)).is_err() {
            break;
        }
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..33]);
        f(head[0], hash, at + 37, size);
        at += 37 + u64::from(size);
    }
    at
}

/// How much of each kept container is read to find its HASH part, which lies
/// after the small parts that precede it (a few KiB at most). A container
/// whose HASH part lies beyond it simply has no entry.
const PREFIX: usize = 8192;

/// The program names the layer leaves out by name (`make::left_out`), which a
/// container made from pieces does not carry as text. The index notes which
/// programs hold one, so such a pipeline is still named. In every container
/// of the book that has one, the name lies well inside `PREFIX`.
const BASE_NAMES: [&[u8]; 2] = [b"CS_RaytracingResolve", b"CS_ScreenProbes_ActivateRays"];

/// How many names the index can note: one bit each of `Known::named`.
const MAX_NAMES: usize = u64::BITS as usize;

/// `base`, then each name of `extra` that is not in it yet, in order, up to [`MAX_NAMES`]. The flag is true when a name that is not in the list yet did not fit (a duplicate is skipped before the cap is looked at, so it never counts as left out). Pure; `names` calls it once.
fn merged(
    base: &[&'static [u8]],
    extra: impl IntoIterator<Item = &'static [u8]>,
) -> (Vec<&'static [u8]>, bool) {
    let mut all: Vec<&'static [u8]> = base.iter().copied().take(MAX_NAMES).collect();
    let mut left_out = base.len() > MAX_NAMES;
    for name in extra {
        if all.contains(&name) {
            continue;
        }
        if all.len() >= MAX_NAMES {
            left_out = true;
            break;
        }
        all.push(name);
    }
    (all, left_out)
}

/// The names the index notes: `BASE_NAMES`, then the names the registry of our programs recognises by (`crate::ours::names`, none unless `VICTORY_OURS=1`), up to the 64 bits of `Known::named`. Built once, by whichever thread asks first; a name past the 64th is not noted and a warning says so.
fn names() -> &'static [&'static [u8]] {
    static NAMES: OnceLock<Vec<&'static [u8]>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let (all, left_out) = merged(&BASE_NAMES, crate::ours::names());
        if left_out {
            tracing::warn!("more than 64 program names to note in the index of the book, the rest are left out");
        }
        all
    })
}

/// What the index knows of one program of the title's own containers.
#[derive(Default)]
struct Known {
    /// The logged hashes (first 16 hex digits of the blake3) of the containers that hold it.
    /// Several containers can hold one program (variants of it share the hash), hence the list.
    stock: Vec<String>,
    /// Bit n is set when a container of it carries `names()[n]`.
    named: u64,
    /// Bit n is set when the rule of registry entry n (`crate::ours::rule_bits`) accepted a container of it.
    ruled: u64,
}

/// The title's own program hash of each kept container, with what is known
/// of it. The book is on disk and only a prefix of each kept container is
/// read, once; nothing is kept but the 16-byte keys, the logged hashes and the
/// name bits. The second number is how many containers gave no program (no
/// HASH part inside the prefix), which would otherwise be a silent hole.
fn index(dir: &Path) -> (HashMap<victory_shader::pieces::ProgramHash, Known>, usize) {
    index_with(dir, names(), &crate::ours::rule_bits)
}

/// `index` with the names to note and the rules' verdict (`ours::rule_bits`) given.
fn index_with(
    dir: &Path,
    names: &[&[u8]],
    rule_bits: &dyn Fn(&[u8]) -> u64,
) -> (HashMap<victory_shader::pieces::ProgramHash, Known>, usize) {
    use std::os::windows::fs::FileExt;
    let mut places = Vec::new();
    walk_shaders(dir, |_, hash, at, len| places.push((hash, at, len)));
    let mut map: HashMap<victory_shader::pieces::ProgramHash, Known> = HashMap::new();
    let mut skipped = 0;
    let Ok(file) = std::fs::File::open(dir.join(SHADERS)) else { return (map, skipped) };
    let mut buf = vec![0u8; PREFIX];
    for (hash, at, len) in places {
        let want = (len as usize).min(PREFIX);
        let Ok(n) = file.seek_read(&mut buf[..want], at) else { continue };
        // containers made from pieces and anything without a HASH part have
        // no program to give and are left out
        let Some(program) = victory_shader::pieces::program_of_stock(&buf[..n]) else {
            skipped += 1;
            continue;
        };
        let known = map.entry(program).or_default();
        known.stock.push(blake3::Hash::from_bytes(hash).to_hex()[..16].to_owned());
        for (bit, name) in names.iter().enumerate().take(MAX_NAMES) {
            if !name.is_empty() && buf[..n].windows(name.len()).any(|w| w == *name) {
                known.named |= 1 << bit;
            }
        }
        known.ruled |= rule_bits(&buf[..n]);
    }
    (map, skipped)
}

/// The index of the book in the cache folder, built once. It does not depend
/// on `VICTORY_PIPELINE_BOOK`, which only controls writing.
fn programs() -> &'static HashMap<victory_shader::pieces::ProgramHash, Known> {
    static PROGRAMS: OnceLock<HashMap<victory_shader::pieces::ProgramHash, Known>> = OnceLock::new();
    PROGRAMS.get_or_init(|| {
        // no cache folder configured gives an empty map
        let began = std::time::Instant::now();
        let (map, skipped) = super::library::folder().map(|dir| index(&dir)).unwrap_or_default();
        // a digest held by several containers matches every list that names one of them, so the
        // count shows how far a match by program reaches past a match by hash
        let shared = map.values().filter(|k| k.stock.len() > 1).count();
        tracing::info!(
            programs = map.len(),
            shared,
            skipped,
            ms = began.elapsed().as_secs_f64() * 1e3,
            "programs of the title's containers known from earlier runs, which the stock hash lists match pipelines from pieces by (VICTORY_PIPELINE_PIECES=1); shared: digests of several containers; skipped: containers with no HASH part inside the prefix"
        );
        map
    })
}

/// Builds the index on a worker from startup so the title's threads do not
/// wait for it; a caller that asks before it is done waits on the `OnceLock`
/// inside `programs`, which is correct and rare (the wait is logged).
pub(super) fn prime() {
    let _ = std::thread::Builder::new().name("victory-programs".into()).spawn(|| {
        programs();
    });
}

/// `programs()`, logging how long the caller waited when the worker was not
/// done yet, since the title's thread may be the one asking.
fn programs_waited() -> &'static HashMap<victory_shader::pieces::ProgramHash, Known> {
    let began = std::time::Instant::now();
    let map = programs();
    let waited = began.elapsed();
    if waited.as_millis() >= 5 {
        tracing::info!(ms = waited.as_secs_f64() * 1e3, "a pipeline from pieces waited for the index of the book");
    }
    map
}

/// The logged hashes of the title's containers kept by earlier runs that hold
/// `program`. Empty when the book has none, in which case a pipeline from
/// pieces is matched by nothing and behaves as it did before.
pub(super) fn stock_hashes(program: &victory_shader::pieces::ProgramHash) -> Vec<String> {
    programs_waited().get(program).map(|k| k.stock.clone()).unwrap_or_default()
}

/// Whether a title container of `program` carries the name `name` (one of
/// `names()`).
pub(super) fn program_named(program: &victory_shader::pieces::ProgramHash, name: &[u8]) -> bool {
    programs_waited().get(program).is_some_and(|k| has_name(k, names(), name))
}

/// Whether `known` noted the name `name`, one of `names` (a name that is not in the list is never noted).
fn has_name(known: &Known, names: &[&[u8]], name: &[u8]) -> bool {
    let Some(bit) = names.iter().position(|n| *n == name).filter(|b| *b < MAX_NAMES) else { return false };
    known.named >> bit & 1 != 0
}

/// Whether a title container of `program` was accepted by the rule of registry entry `entry` (`ours::Recognise::Rule`), as the index noted it. False for an entry past the 64 the index has bits for.
pub(super) fn program_ruled(program: &victory_shader::pieces::ProgramHash, entry: u8) -> bool {
    programs_waited().get(program).is_some_and(|k| has_rule(k, entry))
}

fn has_rule(known: &Known, entry: u8) -> bool {
    (entry as usize) < MAX_NAMES && known.ruled >> entry & 1 != 0
}

/// Calls `f` with each pipeline's number and entry; where the last whole one
/// ends.
fn walk_pipelines(dir: &Path, f: impl FnMut(usize, &[u8])) -> io::Result<u64> {
    let file = match std::fs::File::open(dir.join(PIPELINES)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        other => other?,
    };
    let len = file.metadata()?.len();
    // Snapshot the length: writers may append while warm workers scan.
    scan_records(BufReader::with_capacity(64 << 10, file.take(len)), len, f)
}

fn scan_records(mut reader: impl BufRead, len: u64, mut f: impl FnMut(usize, &[u8])) -> io::Result<u64> {
    let mut entry = Vec::new();
    let (mut at, mut n) = (0, 0);
    while len - at >= 4 {
        let mut head = [0; 4];
        reader.read_exact(&mut head)?;
        let size = u32::from_le_bytes(head);
        if u64::from(size) > len - at - 4 {
            break; // Torn tail: never allocate from an unchecked length.
        }
        let size = size as usize;
        if let Some(bytes) = reader.fill_buf()?.get(..size) {
            f(n, bytes);
            reader.consume(size);
        } else {
            // Only a record crossing a read boundary needs scratch space.
            entry.resize(size, 0);
            reader.read_exact(&mut entry)?;
            f(n, &entry);
        }
        at += 4 + size as u64;
        n += 1;
    }
    Ok(at)
}

/// How many pipelines are known in `dir`.
pub fn count(dir: &Path) -> usize {
    let mut n = 0;
    if walk_pipelines(dir, |_, _| n += 1).is_err() { return 0 }
    n
}

/// The key of each pipeline known in `dir`, as the early list has it.
pub fn keys(dir: &Path) -> Vec<String> {
    let mut all = Vec::new();
    if walk_pipelines(dir, |_, e| {
        all.push(e.get(..16).unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect());
    }).is_err() { all.clear() }
    all
}

/// Whether a pipeline entry of the file is a compute pipeline: one container, of
/// the compute stage, and no graphics state (the entry's layout is `Book::note`'s:
/// the key, the container count, each container's stage and hash, a graphics byte).
fn is_compute(entry: &[u8]) -> bool {
    let compute = STAGES.iter().position(|&x| x == "compute").unwrap_or(usize::MAX);
    // 16 key bytes, 1 count, 33 for the one container, 1 graphics flag
    entry.len() == 51 && entry[16] == 1 && usize::from(entry[17]) == compute && entry[50] == 0
}

/// The keys (as [`keys`] writes them) of the compute pipelines known in `dir`:
/// `victory warm`'s library step stores those besides the ones runs drew with
/// (`VICTORY_WARM_LIBRARY=1`).
pub fn compute_keys(dir: &Path) -> HashSet<String> {
    let mut all = HashSet::new();
    if walk_pipelines(dir, |_, e| {
        if is_compute(e) {
            all.insert(e[..16].iter().map(|b| format!("{b:02x}")).collect());
        }
    })
    .is_err()
    {
        all.clear();
    }
    all
}

/// The containers of the book in `dir`, to be read from any thread by a tool
/// that runs while no game does (`victory precompile`). Only read: a torn end
/// is left as it is (the next run's `book` cuts it off).
pub struct Kept {
    file: std::fs::File,
    /// The container's BLAKE3 (as `note` writes it), its place in the file
    /// and its length, for each whole record.
    pub places: Vec<([u8; 32], u64, u32)>,
}

/// The book's containers in `dir`; `None` when there is no book.
pub fn kept(dir: &Path) -> Option<Kept> {
    let file = std::fs::File::open(dir.join(SHADERS)).ok()?;
    let mut places = Vec::new();
    walk_shaders(dir, |_, hash, at, len| places.push((hash, at, len)));
    Some(Kept { file, places })
}

impl Kept {
    /// The bytes of container `n` of `places`; `None` past the end, or when
    /// the file gives fewer bytes than the record says.
    pub fn read(&self, n: usize) -> Option<Vec<u8>> {
        use std::os::windows::fs::FileExt;
        let &(_, at, len) = self.places.get(n)?;
        let mut buf = vec![0u8; len as usize];
        let mut got = 0;
        // (`seek_read` does not move a shared position: threads read side by side.)
        while got < buf.len() {
            match self.file.seek_read(&mut buf[got..], at + got as u64) {
                Ok(0) | Err(_) => return None,
                Ok(n) => got += n,
            }
        }
        Some(buf)
    }
}

/// What a driver's cached pipelines depend on besides the title's: the
/// translator with its settings, and the driver.
pub fn fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    h.update(&crate::shader_cache::translation());
    if let Some(host) = crate::host::host() {
        h.update(&host.driver().to_le_bytes());
    }
    h.update(&super::samplers::order());
    // The two switches that decide the form of a pipeline's root signature
    // (pipeline/host.rs reads both): a driver's pipeline made under one form
    // is no pipeline of the other. PLAY.cmd always sets the sampler table and
    // a program started with a double click does not, so a done list written
    // under one skipped the other's pipelines for good. Name and value, unset
    // as nothing: the done lists of earlier fingerprints start again once.
    for name in ["VICTORY_PIPELINE_SAMPLER_TABLE", "VICTORY_ROOT_SRV_DIRECT"] {
        h.update(name.as_bytes());
        h.update(b"=");
        if let Some(value) = std::env::var_os(name) {
            h.update(value.as_encoded_bytes());
        }
        h.update(b"\n");
    }
    h.finalize().to_hex()[..16].to_owned()
}

/// The translations of earlier runs are in `dir` (the pipeline library is
/// not used: what is made here is the driver's to keep).
pub fn use_translations(dir: PathBuf) {
    crate::shader_cache::use_shader_cache(dir);
}

/// The translations and the host pipeline library of a run are in the cache
/// folder `shaders`'s neighbours: what [`make`] makes from now on is stored in
/// that library (`victory preload`), which the runs load at their start.
pub fn use_library(shaders: PathBuf) {
    super::library::use_pipeline_cache(shaders.with_file_name("pipelines"));
    crate::shader_cache::use_shader_cache(shaders);
}

/// As [`use_library`], for a child of `victory warm` (`VICTORY_WARM_LIBRARY=1`): the
/// library is only loaded from (see `library::use_read_only`), so what is already
/// in it comes back in milliseconds and what is not is compiled as ever. The
/// translations are used as [`use_translations`] has them.
pub fn use_library_read_only(shaders: PathBuf) {
    super::library::use_read_only(shaders.with_file_name("pipelines"));
    crate::shader_cache::use_shader_cache(shaders);
}

/// How many host pipelines this process loaded from the library and how many it
/// made (compiled), since the start: a caller that looks at both before and
/// after one [`make`] step knows whether the library had it.
pub fn library_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (super::library::LOADED.load(Relaxed), super::library::MADE.load(Relaxed))
}

/// The commit the PC can still promise, in bytes (`None` when Windows does not
/// say): what `victory warm` sizes its processes by. Counted as the memory
/// guard counts it, with the growth the pagefiles still have
/// (`VICTORY_COMMIT_GROWTH=0`: the limit of the moment alone).
pub fn free_commit() -> Option<u64> {
    crate::memguard::figures_now().map(|f| f.free_commit)
}

/// Writes the library [`use_library`] filled.
pub fn keep_library() {
    super::library::save(true);
}

/// Makes the host pipelines of those of `which` (numbers in the file) and
/// lets each go again: the driver's cache on disk keeps them. `each` is told
/// the number before, and what came of it after: milliseconds, and why there
/// is no host pipeline when there is none ([`why_none`]). Told the number before, it says whether to go on: `false`
/// ends the call there, with that pipeline not begun (a stop); what it says
/// after a pipeline is not looked at.
pub fn make(dir: &Path, which: &[usize], each: impl FnMut(usize, Option<(f64, Option<String>)>) -> bool) {
    let mut at = 0;
    make_from(
        dir,
        which,
        || {
            let n = which.get(at).copied();
            at += 1;
            n
        },
        each,
        left_out_decider(),
    );
}

/// As [`make`], but the numbers are pulled one at a time off `next` (an index
/// into `which`, shared by the threads that call this), so that threads take
/// pipelines from one list as they come free, with the book's index read once
/// a thread and not once a chunk.
pub fn make_pulled(
    dir: &Path,
    which: &[usize],
    next: &std::sync::atomic::AtomicUsize,
    each: impl FnMut(usize, Option<(f64, Option<String>)>) -> bool,
) {
    make_from(
        dir,
        which,
        || {
            which
                .get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                .copied()
        },
        each,
        left_out_decider(),
    );
}

/// `VICTORY_WARM_LEFT_OUT=1` (default: off, read once): a warm tells a pipeline a run would leave
/// out on purpose (`Pending::left_out`, the one function a run asks) as not made, without a call to
/// the driver ([`make_one`]). In a configuration that leaves some out (no ray tracing switches:
/// about a thousand compute pipelines, about 3,000 s of driver time on the RTX 5090 of the study)
/// a warm makes none of them; a pipeline a run would make is never skipped.
fn left_out_asked() -> bool {
    crate::asked_for!("VICTORY_WARM_LEFT_OUT")
}

/// What decides that a pipeline is left out on purpose: its shaders and its state in, the reason
/// out. A warm asks the one function a run asks ([`as_a_run`]); a test gives its own, so that it
/// does not depend on the ray tracing switches of the shell it runs in.
type LeftOutBy = fn(&[Arc<Shader>], &Option<Box<GraphicsState>>) -> Option<&'static str>;

/// The decider a warm uses: `Pending::left_out`, as a run asks it.
fn as_a_run(shaders: &[Arc<Shader>], graphics: &Option<Box<GraphicsState>>) -> Option<&'static str> {
    super::make::Pending::new(shaders.to_vec(), graphics.clone()).left_out()
}

/// The decider for this process: [`as_a_run`] when [`left_out_asked`], else none.
fn left_out_decider() -> Option<LeftOutBy> {
    left_out_asked().then_some(as_a_run as LeftOutBy)
}

/// The work of [`make`]: `pull` gives the next number of `which` to make, or
/// `None` at the end. `left_out`: see [`left_out_decider`].
fn make_from(
    dir: &Path,
    which: &[usize],
    mut pull: impl FnMut() -> Option<usize>,
    mut each: impl FnMut(usize, Option<(f64, Option<String>)>) -> bool,
    left_out: Option<LeftOutBy>,
) {
    let mut places = HashMap::new();
    walk_shaders(dir, |stage, hash, at, len| {
        places.insert(hash, (stage, at, len));
    });
    let Ok(mut file) = std::fs::File::open(dir.join(SHADERS)) else { return };
    let wanted: HashSet<usize> = which.iter().copied().collect();
    let mut entries = HashMap::new();
    if walk_pipelines(dir, |n, bytes| {
        if wanted.contains(&n) {
            entries.insert(n, bytes.to_vec());
        }
    }).is_err() { return }
    let mut read = |hash: &[u8; 32]| {
        let &(_, at, len) = places.get(hash)?;
        let mut bytes = vec![0; len as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    };
    while let Some(n) = pull() {
        let Some(entry) = entries.get(&n) else { continue };
        if !make_one(n, entry, &mut read, &mut each, left_out) {
            return;
        }
    }
}

/// Makes the pipeline `n` from its `entry` and lets it go again; `read` gives a container by its
/// hash. `each` is told as [`make`] says. False when `each` asked for a stop before the pipeline.
/// `decide_left_out`: a pipeline it names is told as not made, with no driver call
/// ([`left_out_decider`]).
fn make_one(
    n: usize,
    entry: &[u8],
    read: &mut impl FnMut(&[u8; 32]) -> Option<Vec<u8>>,
    each: &mut impl FnMut(usize, Option<(f64, Option<String>)>) -> bool,
    decide_left_out: Option<LeftOutBy>,
) -> bool {
    // a stop is taken between pipelines, never inside the compiler
    if !each(n, None) {
        return false;
    }
    let began = std::time::Instant::now();
    let parsed = parse(entry, read);
    // (the function a run asks, so that the two cannot disagree)
    let left_out = match (&parsed, decide_left_out) {
        (Some((shaders, g)), Some(decide)) => decide(shaders, g),
        _ => None,
    };
    let made = left_out.is_none()
        && parsed
            .as_ref()
            .and_then(|(shaders, g)| HostPipeline::new(shaders, g.as_deref()))
            .is_some();
    let ms = began.elapsed().as_secs_f64() * 1e3;
    let why = (!made).then(|| match (left_out, &parsed) {
        (Some(reason), _) => format!("left out: {reason}"),
        (None, Some((shaders, _))) => why_none(shaders),
        (None, None) => "its entry or one of its shaders could not be read".to_owned(),
    });
    // (what it says here is not asked: the pipeline is made)
    let _ = each(n, Some((ms, why)));
    true
}

/// As [`make`], for a process that lives through many lists (`victory warm`'s fed processes,
/// `VICTORY_WARM_LANES=1`): `lists` gives the next list of numbers to make (`None`: no more),
/// asked for when the list before it is made. The two files are indexed once for the process, not
/// once a list: where each container and each pipeline's entry lies. An entry and its containers
/// are read from the files when their pipeline's turn comes, so a process holds the index and one
/// pipeline, not every entry it will be asked for. A number the file does not hold is passed over
/// without a line, as [`make`] does.
pub fn make_fed(
    dir: &Path,
    lists: impl FnMut() -> Option<Vec<usize>>,
    each: impl FnMut(usize, Option<(f64, Option<String>)>) -> bool,
) {
    make_fed_with(dir, lists, each, left_out_decider());
}

/// [`make_fed`] with `left_out` ([`left_out_decider`]) given.
fn make_fed_with(
    dir: &Path,
    mut lists: impl FnMut() -> Option<Vec<usize>>,
    mut each: impl FnMut(usize, Option<(f64, Option<String>)>) -> bool,
    left_out: Option<LeftOutBy>,
) {
    use std::os::windows::fs::FileExt;
    /// `len` bytes of `file` at `at`; `None` when the file gives fewer.
    fn whole(file: &std::fs::File, at: u64, len: u32) -> Option<Vec<u8>> {
        let mut bytes = vec![0; len as usize];
        let mut got = 0;
        // (`seek_read` does not move a shared position, and a short read is read on)
        while got < bytes.len() {
            match file.seek_read(&mut bytes[got..], at + got as u64) {
                Ok(0) | Err(_) => return None,
                Ok(n) => got += n,
            }
        }
        Some(bytes)
    }
    let mut places = HashMap::new();
    walk_shaders(dir, |stage, hash, at, len| {
        places.insert(hash, (stage, at, len));
    });
    let Ok(shaders) = std::fs::File::open(dir.join(SHADERS)) else {
        return;
    };
    // where each pipeline's entry lies: the records follow each other, four bytes of length
    // before each (as `scan_records` walks them)
    let mut entries: Vec<(u64, u32)> = Vec::new();
    let mut at = 0u64;
    let walked = walk_pipelines(dir, |_, bytes| {
        entries.push((at + 4, bytes.len() as u32));
        at += 4 + bytes.len() as u64;
    });
    if walked.is_err() {
        return;
    }
    let Ok(pipelines) = std::fs::File::open(dir.join(PIPELINES)) else {
        return;
    };
    let mut read = |hash: &[u8; 32]| {
        let &(_, at, len) = places.get(hash)?;
        whole(&shaders, at, len)
    };
    while let Some(list) = lists() {
        for n in list {
            let Some(entry) = entries
                .get(n)
                .and_then(|&(at, len)| whole(&pipelines, at, len))
            else {
                continue;
            };
            if !make_one(n, &entry, &mut read, &mut each, left_out) {
                return;
            }
        }
    }
}

/// What a tool knows of a pipeline of the book without reading a container: its shaders as one
/// number (pipelines made of the same containers in the same stages have the same one: they
/// differ in their graphics state alone), and the bytes of those containers together (a container
/// the book does not hold counts for 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weighed {
    pub shaders: u64,
    pub bytes: u64,
}

/// [`Weighed`] of each pipeline known in `dir`, by its number in the file. Only the heads of the
/// containers' records are read.
pub fn weighed(dir: &Path) -> Vec<Weighed> {
    let mut sizes = HashMap::new();
    walk_shaders(dir, |_, hash, _, len| {
        sizes.insert(hash, u64::from(len));
    });
    let mut all = Vec::new();
    if walk_pipelines(dir, |_, entry| all.push(weigh(entry, &sizes))).is_err() {
        all.clear();
    }
    all
}

/// [`Weighed`] of one entry of the pipelines file (`Book::note`'s layout: the key, the count of
/// containers, then each container's stage and hash), with the containers' lengths in `sizes`.
fn weigh(entry: &[u8], sizes: &HashMap<[u8; 32], u64>) -> Weighed {
    let Some((&count, rest)) = entry.get(16..).and_then(<[u8]>::split_first) else {
        return Weighed::default();
    };
    let Some(records) = rest.get(..usize::from(count) * 33) else {
        return Weighed::default();
    };
    let mut first = [0u8; 8];
    first.copy_from_slice(&blake3::hash(records).as_bytes()[..8]);
    let bytes = records
        .chunks_exact(33)
        .map(|record| {
            let mut hash = [0u8; 32];
            hash.copy_from_slice(&record[1..]);
            sizes.get(&hash).copied().unwrap_or(0)
        })
        .sum();
    Weighed {
        shaders: u64::from_le_bytes(first),
        bytes,
    }
}

/// The memory this process has committed for itself, in bytes: what a fed process of
/// `victory warm` ends by.
pub fn private_commit() -> u64 {
    crate::compilemem::process_memory().private
}

/// For a process of `victory warm` (`VICTORY_WARM_NO_RT_MEMORY=1`): the ray tracing structures'
/// memory (about 1.6 GB of commit) is not made when its device is. Called before the device
/// exists; the translator's ray tracing facts are noted as ever, so what is made is the same.
pub fn without_rt_memory() {
    crate::rt::without_memory();
}

/// Why `shaders` got no host pipeline, in short: each of them that does not
/// translate, with the translator's reason; else "refused" (a stage, or mesh
/// shaders, the host has no form for, or a root signature or pipeline the
/// driver did not make: a run's log says which).
fn why_none(shaders: &[Arc<Shader>]) -> String {
    let failed: Vec<String> = shaders
        .iter()
        .filter_map(|s| Some(format!("{s:?} does not translate: {}", s.refusal()?)))
        .collect();
    if failed.is_empty() {
        format!("refused {shaders:?}")
    } else {
        failed.join("; ")
    }
}

/// The shaders and graphics states of the pipelines known in `dir` whose keys
/// `wanted` holds (as the early list writes them), in the file's order.
#[allow(clippy::type_complexity)]
pub(super) fn recipes(dir: &Path, wanted: &HashSet<String>) -> Vec<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    let mut places = HashMap::new();
    walk_shaders(dir, |stage, hash, at, len| {
        places.insert(hash, (stage, at, len));
    });
    let Ok(mut file) = std::fs::File::open(dir.join(SHADERS)) else { return Vec::new() };
    let mut entries = Vec::new();
    // (A failed read leaves the entries read before it.)
    let _ = walk_pipelines(dir, |_, bytes| {
        let key: String = bytes.get(..16).unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect();
        if wanted.contains(&key) {
            entries.push(bytes.to_vec());
        }
    });
    let mut read = |hash: &[u8; 32]| {
        let &(_, at, len) = places.get(hash)?;
        let mut bytes = vec![0; len as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    };
    entries.iter().filter_map(|entry| parse(entry, &mut read)).collect()
}

#[allow(clippy::type_complexity)]
fn parse(
    entry: &[u8],
    read: &mut impl FnMut(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    let mut rest = entry.get(16..)?;
    let (&count, after) = rest.split_first()?;
    rest = after;
    let mut shaders = Vec::new();
    for _ in 0..count {
        let (head, after) = rest.split_first_chunk::<33>()?;
        rest = after;
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..]);
        shaders.push(super::shader(STAGES.get(usize::from(head[0]))?, &read(&hash)?));
    }
    let (&graphics, rest) = rest.split_first()?;
    let g = match graphics {
        0 => None,
        _ => Some(Box::new(GraphicsState::get(rest)?)),
    };
    Some((shaders, g))
}

/// Calls `$f` with each number of a graphics state but its input elements',
/// as a place of 32 bits, in one order.
macro_rules! numbers {
    ($g:expr, $f:ident) => {{
        $f!($g.blend.AlphaToCoverageEnable.0);
        $f!($g.blend.IndependentBlendEnable.0);
        for t in &mut $g.blend.RenderTarget {
            $f!(t.BlendEnable.0);
            $f!(t.LogicOpEnable.0);
            $f!(t.SrcBlend.0);
            $f!(t.DestBlend.0);
            $f!(t.BlendOp.0);
            $f!(t.SrcBlendAlpha.0);
            $f!(t.DestBlendAlpha.0);
            $f!(t.BlendOpAlpha.0);
            $f!(t.LogicOp.0);
            $f!(t.RenderTargetWriteMask);
        }
        $f!($g.sample_mask);
        $f!($g.rasterizer.FillMode.0);
        $f!($g.rasterizer.CullMode.0);
        $f!($g.rasterizer.FrontCounterClockwise.0);
        $f!($g.rasterizer.DepthBias);
        $f!($g.rasterizer.DepthClipEnable.0);
        $f!($g.rasterizer.MultisampleEnable.0);
        $f!($g.rasterizer.AntialiasedLineEnable.0);
        $f!($g.rasterizer.ForcedSampleCount);
        $f!($g.rasterizer.ConservativeRaster.0);
        $f!($g.depth.DepthEnable.0);
        $f!($g.depth.DepthWriteMask.0);
        $f!($g.depth.DepthFunc.0);
        $f!($g.depth.StencilEnable.0);
        $f!($g.depth.StencilReadMask);
        $f!($g.depth.StencilWriteMask);
        for face in [&mut $g.depth.FrontFace, &mut $g.depth.BackFace] {
            $f!(face.StencilFailOp.0);
            $f!(face.StencilDepthFailOp.0);
            $f!(face.StencilPassOp.0);
            $f!(face.StencilFunc.0);
        }
        $f!($g.strip_cut.0);
        $f!($g.topology.0);
        $f!($g.targets.NumRenderTargets);
        for format in &mut $g.targets.RTFormats {
            $f!(format.0);
        }
        $f!($g.depth_format.0);
        $f!($g.samples.Count);
        $f!($g.samples.Quality);
    }};
}

impl GraphicsState {
    /// The state as bytes.
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.depth_bounds));
        for f in [self.rasterizer.DepthBiasClamp, self.rasterizer.SlopeScaledDepthBias] {
            out.extend(f.to_le_bytes());
        }
        let mut plain = GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
            ..Default::default()
        };
        macro_rules! write {
            ($x:expr) => {
                out.extend(($x as u32).to_le_bytes())
            };
        }
        numbers!(plain, write);
        out.push(self.inputs.len() as u8);
        for (e, name) in self.inputs.iter().zip(&self.names) {
            let name = name.as_bytes();
            out.push(name.len() as u8);
            out.extend(name);
            for v in [
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ] {
                out.extend(v.to_le_bytes());
            }
        }
    }

    fn get(bytes: &[u8]) -> Option<GraphicsState> {
        let mut g = GraphicsState::default();
        let (&bounds, mut rest) = bytes.split_first()?;
        g.depth_bounds = bounds != 0;
        let mut next = || {
            let (head, after) = rest.split_first_chunk::<4>()?;
            rest = after;
            Some(u32::from_le_bytes(*head))
        };
        g.rasterizer.DepthBiasClamp = f32::from_bits(next()?);
        g.rasterizer.SlopeScaledDepthBias = f32::from_bits(next()?);
        macro_rules! read {
            ($x:expr) => {
                $x = next()? as _
            };
        }
        numbers!(g, read);
        let (&count, mut rest) = rest.split_first()?;
        let mut elements = Vec::new();
        for _ in 0..count {
            let (&len, after) = rest.split_first()?;
            let (name, after) = after.split_at_checked(usize::from(len))?;
            let (numbers, after) = after.split_first_chunk::<24>()?;
            rest = after;
            let mut v = [0u32; 6];
            for (v, b) in v.iter_mut().zip(numbers.chunks_exact(4)) {
                *v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            elements.push((CString::new(name).ok()?, v));
        }
        g.names = elements.iter().map(|e| e.0.clone()).collect();
        g.inputs = g
            .names
            .iter()
            .zip(&elements)
            .map(|(name, (_, v))| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: v[0],
                Format: DXGI_FORMAT(v[1] as i32),
                InputSlot: v[2],
                AlignedByteOffset: v[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(v[4] as i32),
                InstanceDataStepRate: v[5],
            })
            .collect();
        Some(g)
    }
}

/// Compact, read-only offset index into `known-pipelines.bin` and `known-shaders.bin`
/// used by offline Vulkan pre-warming (`crate::vk_warm`) without keeping the full
/// 54 MiB pipeline book or 190 MiB shader blob in RAM.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) struct KnownIndex {
    pub(crate) pipelines_path: PathBuf,
    pub(crate) shaders_path: PathBuf,
    shader_places: HashMap<[u8; 32], (u64, u32)>,
    pub(crate) entries: Vec<(String, u64, u32)>,
    pub(crate) by_key: HashMap<String, usize>,
}

#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
impl KnownIndex {
    /// Scans `known-shaders.bin` and `known-pipelines.bin` in `dir` to build an offset index.
    pub(crate) fn load(dir: &Path) -> Self {
        let shaders_path = dir.join(SHADERS);
        let pipelines_path = dir.join(PIPELINES);
        let mut shader_places = HashMap::new();
        walk_shaders(dir, |_, hash, at, len| {
            shader_places.insert(hash, (at, len));
        });
        let mut entries = Vec::new();
        let mut by_key = HashMap::new();
        if let Ok(file) = std::fs::File::open(&pipelines_path)
            && let Ok(meta) = file.metadata()
        {
            let file_len = meta.len();
            let mut reader = BufReader::with_capacity(64 << 10, file.take(file_len));
            let mut at = 0u64;
            let mut head = [0u8; 4];
            let mut key_buf = [0u8; 16];
            while file_len.saturating_sub(at) >= 4 {
                if reader.read_exact(&mut head).is_err() {
                    break;
                }
                let size = u32::from_le_bytes(head);
                let data_at = at + 4;
                if u64::from(size) > file_len.saturating_sub(data_at) {
                    break;
                }
                if size >= 16 {
                    if reader.read_exact(&mut key_buf).is_err() {
                        break;
                    }
                    let rem = (size as i64) - 16;
                    if rem > 0 && reader.seek_relative(rem).is_err() {
                        break;
                    }
                    let key: String = key_buf.iter().map(|b| format!("{b:02x}")).collect();
                    let idx = entries.len();
                    by_key.entry(key.clone()).or_insert(idx);
                    entries.push((key, data_at, size));
                } else if reader.seek_relative(i64::from(size)).is_err() {
                    break;
                }
                at = data_at + u64::from(size);
            }
        }
        Self {
            pipelines_path,
            shaders_path,
            shader_places,
            entries,
            by_key,
        }
    }

    /// Reads and parses pipeline entry `idx` using caller-owned read-only file handles
    /// (zero cross-thread lock contention).
    #[allow(clippy::type_complexity)]
    pub(crate) fn parse_entry(
        &self,
        idx: usize,
        pipelines_file: &std::fs::File,
        shaders_file: &std::fs::File,
    ) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
        use std::os::windows::fs::FileExt;
        let &(_, at, len) = self.entries.get(idx)?;
        let mut entry = vec![0u8; len as usize];
        let mut got = 0;
        while got < entry.len() {
            match pipelines_file.seek_read(&mut entry[got..], at + got as u64) {
                Ok(0) | Err(_) => return None,
                Ok(n) => got += n,
            }
        }
        let mut read = |hash: &[u8; 32]| {
            let &(s_at, s_len) = self.shader_places.get(hash)?;
            let mut bytes = vec![0u8; s_len as usize];
            let mut s_got = 0;
            while s_got < bytes.len() {
                match shaders_file.seek_read(&mut bytes[s_got..], s_at + s_got as u64) {
                    Ok(0) | Err(_) => return None,
                    Ok(n) => s_got += n,
                }
            }
            Some(bytes)
        };
        parse(&entry, &mut read)
    }
}

/// Returns the live-run `Pending::left_out()` reason for `(shaders, graphics)` so offline
/// Vulkan pre-warming skips the exact same left-out pipelines as live gameplay.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn left_out_reason(
    shaders: &[Arc<Shader>],
    graphics: &Option<Box<GraphicsState>>,
) -> Option<&'static str> {
    as_a_run(shaders, graphics)
}

/// Points the pipeline library (read-only) and DXIL shader cache at explicit folders for
/// offline Vulkan pre-warming (`crate::vk_warm`).
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn use_dirs_read_only(pipelines_dir: PathBuf, shaders_dir: PathBuf) {
    // Do NOT call `super::library::use_read_only` here: `library` calls
    // `vulkan_bridge::bypass_d3d12()`, which would initialize the full live
    // `VulkanBackend` (threads, 2M descriptor heap, RT pool, 2 GiB cache)
    // inside headless `victory vk-warm`.
    super::samplers::use_folder(pipelines_dir);
    crate::shader_cache::use_shader_cache(shaders_dir);
}

/// Returns the static-sampler ordering bytes included in pipeline fingerprints.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn samplers_order_bytes() -> Vec<u8> {
    super::samplers::order()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn a_state_comes_back_as_it_was() {
        let mut g = GraphicsState { sample_mask: 7, depth_bounds: true, ..Default::default() };
        g.rasterizer.DepthBias = -3;
        g.rasterizer.SlopeScaledDepthBias = 1.25;
        g.blend.RenderTarget[3].RenderTargetWriteMask = 5;
        g.depth.StencilReadMask = 9;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.names = vec![CString::new("POSITION").unwrap(), CString::new("T").unwrap()];
        g.inputs = g
            .names
            .iter()
            .enumerate()
            .map(|(n, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: n as u32,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 2,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 4,
            })
            .collect();
        let mut bytes = Vec::new();
        g.put(&mut bytes);
        let back = GraphicsState::get(&bytes).expect("whole");
        assert_eq!(back.describe(), g.describe());
        assert!(GraphicsState::get(&bytes[..bytes.len() - 1]).is_none());
        assert!(GraphicsState::get(&bytes[..9]).is_none());
    }

    /// A container laid out like the title's own: header, one part (HASH: a
    /// dword of flags, then the digest), and `extra` bytes after the part that
    /// stand for a variant of the same program.
    fn stock_with(digest: [u8; 16], extra: &[u8]) -> Vec<u8> {
        let total = 0x24 + 8 + 20 + extra.len() as u32;
        let mut c = b"DXBC".to_vec();
        c.extend([0u8; 16]);
        c.extend(1u32.to_le_bytes());
        c.extend(total.to_le_bytes());
        c.extend(1u32.to_le_bytes());
        c.extend(0x24u32.to_le_bytes());
        c.extend(b"HASH");
        c.extend(20u32.to_le_bytes());
        c.extend(0u32.to_le_bytes());
        c.extend(digest);
        c.extend(extra);
        c
    }

    fn stock(digest: [u8; 16]) -> Vec<u8> {
        stock_with(digest, &[])
    }

    /// One record of the shader book: stage, blake3, length, container.
    fn record(stage: u8, container: &[u8]) -> Vec<u8> {
        let mut r = vec![stage];
        r.extend(blake3::hash(container).as_bytes());
        r.extend((container.len() as u32).to_le_bytes());
        r.extend(container);
        r
    }

    fn logged(container: &[u8]) -> String {
        blake3::hash(container).to_hex()[..16].to_owned()
    }

    // programs() and stock_hashes() are not tested: they read the process-wide
    // cache folder, which a test must not touch.
    #[test]
    fn the_book_gives_the_stock_hashes_of_a_program() {
        let dir = std::env::temp_dir().join(format!("victory-programs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (d, e) = ([0x11u8; 16], [0x22u8; 16]);
        let (one, two) = (stock(d), stock(e));
        let made = b"VPCS filler".to_vec();
        let variant = stock_with(d, &[7, 7, 7, 7]);
        let mut book = Vec::new();
        for c in [&one, &two, &made, &variant] {
            book.extend(record(5, c));
        }
        // a torn tail
        book.extend_from_slice(&record(5, &one)[..20]);
        std::fs::write(dir.join(SHADERS), &book).unwrap();
        let (map, skipped) = index(&dir);
        assert_eq!(map.len(), 2);
        // the one container with no HASH part (the one made from pieces)
        assert_eq!(skipped, 1);
        assert_eq!(map[&d].stock, [logged(&one), logged(&variant)]);
        assert_eq!(map[&e].stock, [logged(&two)]);
        assert_eq!(map[&d].named, 0);
        assert!(index(&dir.join("missing")).0.is_empty());
        // a container that carries a name from `names()` marks its program with that name only
        let named = stock_with([0x33; 16], b"..CS_ScreenProbes_ActivateRays\0");
        std::fs::write(dir.join(SHADERS), record(5, &named)).unwrap();
        let (map, _) = index(&dir);
        assert_eq!(map[&[0x33; 16]].named, 0b10);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A name list of `n` distinct names, leaked (test only).
    fn many(n: usize) -> Vec<&'static [u8]> {
        (0..n).map(|i| &*Box::leak(format!("CS_Many_{i:03}_").into_bytes().into_boxed_slice())).collect()
    }

    #[test]
    fn names_merge_with_the_base_first_without_duplicates_and_capped_at_64() {
        let extra = [&b"CS_One"[..], b"CS_RaytracingResolve", b"CS_Two", b"CS_One"];
        let (all, left_out) = merged(&BASE_NAMES, extra);
        // the base keeps bits 0 and 1; the rest follow in order, a name already there is skipped
        assert_eq!(all, [&b"CS_RaytracingResolve"[..], b"CS_ScreenProbes_ActivateRays", b"CS_One", b"CS_Two"]);
        assert!(!left_out);
        assert_eq!(merged(&BASE_NAMES, []).0, BASE_NAMES);
        // exactly full: nothing is left out
        let fit = many(MAX_NAMES - BASE_NAMES.len());
        let (all, left_out) = merged(&BASE_NAMES, fit.clone());
        assert_eq!(all.len(), MAX_NAMES);
        assert!(!left_out);
        // a duplicate that arrives at 64 is not a name left out
        let (_, left_out) = merged(&all, [all[5], all[63]]);
        assert!(!left_out);
        let mut again = fit.clone();
        again.push(BASE_NAMES[0]);
        assert!(!merged(&BASE_NAMES, again).1);
        // a new name past the 64th is left out, with the 64 before it kept in order
        let mut over = fit.clone();
        over.push(b"CS_TooMany");
        let (all, left_out) = merged(&BASE_NAMES, over);
        assert!(left_out);
        assert_eq!(all.len(), MAX_NAMES);
        assert!(!all.contains(&&b"CS_TooMany"[..]));
        assert_eq!(&all[..2], BASE_NAMES);
    }

    #[test]
    fn a_name_bit_above_7_is_set_by_the_index_and_read_back() {
        let dir = std::env::temp_dir().join(format!("victory-programs-wide-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (all, _) = merged(&BASE_NAMES, many(20));
        let digest = [0x44u8; 16];
        let container = stock_with(digest, [&b".."[..], all[17], b"\0"].concat().as_slice());
        std::fs::write(dir.join(SHADERS), record(5, &container)).unwrap();
        // the rule of the (test) entry 3 accepts any container that carries "RULED"; the others never do
        let rule = |c: &[u8]| if c.windows(5).any(|w| w == b"RULED") { 1u64 << 3 } else { 0 };
        let (map, _) = index_with(&dir, &all, &rule);
        let known = &map[&digest];
        assert_eq!(known.named, 1 << 17);
        assert_eq!(known.ruled, 0);
        assert!(has_name(known, &all, all[17]));
        assert!(!has_name(known, &all, all[16]));
        assert!(!has_name(known, &all, b"not in the list"));
        // a rule's verdict: the program whose container passes it has the bit, its sibling does not
        let ruled = stock_with([0x55; 16], b"..RULED..");
        let sibling = stock_with([0x66; 16], b"..RULE_D..");
        let mut book = record(5, &ruled);
        book.extend(record(5, &sibling));
        std::fs::write(dir.join(SHADERS), book).unwrap();
        let (map, _) = index_with(&dir, &all, &rule);
        assert!(has_rule(&map[&[0x55; 16]], 3));
        assert!(!has_rule(&map[&[0x55; 16]], 2));
        assert!(!has_rule(&map[&[0x66; 16]], 3));
        assert!(!has_rule(&map[&[0x55; 16]], u8::MAX));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streamed_records_match_whole_records_at_every_truncation() {
        let records: [&[u8]; 5] = [b"", b"abc", &[42; 173], b"", b"last"];
        let full: Vec<u8> = records.iter().flat_map(|r| {
            (r.len() as u32).to_le_bytes().into_iter().chain(r.iter().copied())
        }).chain(u32::MAX.to_le_bytes()).collect();
        for cap in [1, 4, 17, 256] {
            for len in 0..=full.len() {
                let mut end = 0;
                let want = records.iter().take_while(|r| {
                    if end + 4 + r.len() > len { return false }
                    end += 4 + r.len(); true
                }).count();
                let mut count = 0;
                let actual = scan_records(BufReader::with_capacity(cap, &full[..len]), len as u64, |i, row| {
                    assert_eq!(i, count);
                    assert_eq!(row, records[i]);
                    count += 1;
                }).unwrap();
                assert_eq!((actual, count), (end as u64, want));
            }
        }
        // A short read of a length-validated record is an I/O error, not a
        // torn-tail offset that book() is allowed to truncate the file to.
        assert!(scan_records(BufReader::new(&full[..7]), 17, |_, _| ()).is_err());
    }

    #[test]
    fn a_torn_end_is_not_read() {
        let dir = std::env::temp_dir().join(format!("victory-known-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut bytes = Vec::new();
        for n in 0..3u8 {
            bytes.extend(20u32.to_le_bytes());
            bytes.extend([n; 20]);
        }
        std::fs::write(dir.join(PIPELINES), &bytes[..bytes.len() - 5]).unwrap();
        assert_eq!(count(&dir), 2);
        assert_eq!(keys(&dir)[1], "01".repeat(16));
        assert_eq!(walk_pipelines(&dir, |_, _| ()).unwrap(), 48);
        let mut shader = vec![5u8];
        shader.extend([9; 32]);
        shader.extend(4u32.to_le_bytes());
        shader.extend([1, 2, 3, 4]);
        let one = shader.len() as u64;
        shader.extend_from_slice(&shader.clone()[..20]);
        std::fs::write(dir.join(SHADERS), &shader).unwrap();
        let mut seen = Vec::new();
        assert_eq!(walk_shaders(&dir, |stage, hash, at, len| seen.push((stage, hash[0], at, len))), one);
        assert_eq!(seen, [(5, 9, 37, 4)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What a precompile reads of the book: each whole record, by its hash,
    /// from several threads at once; the torn end is not offered.
    #[test]
    fn the_kept_containers_read_back() {
        let dir = std::env::temp_dir().join(format!("victory-kept-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(kept(&dir.join("missing")).is_none());
        let (one, two) = (stock([0x44; 16]), stock_with([0x55; 16], b"a variant"));
        let mut bytes = [record(0, &one), record(1, &two)].concat();
        bytes.extend_from_slice(&record(5, &one)[..30]);
        std::fs::write(dir.join(SHADERS), &bytes).unwrap();
        let book = kept(&dir).unwrap();
        assert_eq!(book.places.len(), 2);
        assert_eq!(book.places[1].0, *blake3::hash(&two).as_bytes());
        std::thread::scope(|s| {
            let a = s.spawn(|| book.read(0));
            let b = s.spawn(|| book.read(1));
            assert_eq!(a.join().unwrap().as_deref(), Some(one.as_slice()));
            assert_eq!(b.join().unwrap().as_deref(), Some(two.as_slice()));
        });
        assert!(book.read(2).is_none());
        drop(book);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("victory-known-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn what_waited_is_noted_against_the_files() {
        let dir = scratch("waited");
        let a = super::super::shader("pixel", b"known test a");
        let b = super::super::shader("pixel", b"known test b");
        let mut book = Book::new(dir.clone());
        book.note([1; 16], std::slice::from_ref(&a), None);
        book.note([2; 16], &[a.clone(), b.clone()], Some(&[7, 8]));
        book.note([2; 16], &[a.clone(), b.clone()], Some(&[7, 8]));
        book.note([3; 16], &[], None);
        assert!(book.take().is_none());
        let mut shader = vec![1u8];
        shader.extend(blake3::hash(&a.container).as_bytes());
        shader.extend((a.container.len() as u32).to_le_bytes());
        shader.extend(&a.container);
        std::fs::write(dir.join(SHADERS), &shader).unwrap();
        let mut entry = 17u32.to_le_bytes().to_vec();
        entry.extend([1; 16]);
        entry.push(0);
        std::fs::write(dir.join(PIPELINES), &entry).unwrap();
        let (keys, shaders) = read(&dir);
        book.read(keys, shaders);
        assert!(book.waiting.is_empty());
        let (_, new, added) = book.take().expect("one new pipeline");
        assert_eq!(added, 1);
        assert_eq!(new[0].len(), 37 + b.container.len());
        assert_eq!(&new[0][1..33], blake3::hash(&b.container).as_bytes());
        assert_eq!(&new[1][4..20], &[2; 16]);
        assert_eq!(&new[1][new[1].len() - 3..], &[1, 7, 8]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_torn_end_is_cut_before_anything_is_added() {
        let dir = scratch("cut");
        let mut bytes = Vec::new();
        for n in 0..2u8 {
            bytes.extend(20u32.to_le_bytes());
            bytes.extend([n; 20]);
        }
        std::fs::write(dir.join(PIPELINES), &bytes[..bytes.len() - 5]).unwrap();
        let c = super::super::shader("pixel", b"known test c");
        let mut book = Book::new(dir.clone());
        book.note([9; 16], &[c], None);
        let (known, shaders) = read(&dir);
        book.read(known, shaders);
        flush(&Mutex::new(book));
        assert_eq!(count(&dir), 2);
        assert_eq!(keys(&dir)[1], "09".repeat(16));
        assert_eq!(walk_shaders(&dir, |_, _, _, _| ()), 37 + 12);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Only an entry of one compute container with no graphics state is a compute
    /// pipeline; a pair of containers, a pixel one or one with a state is not,
    /// and `compute_keys` names exactly those of a file.
    #[test]
    fn compute_entries_are_told_apart() {
        let dir = scratch("compute-keys");
        let mut book = Book::new(dir.clone());
        book.read(HashSet::new(), HashSet::new());
        let compute = super::super::shader("compute", b"known test compute");
        let pixel = super::super::shader("pixel", b"known test pixel");
        book.note([1; 16], std::slice::from_ref(&compute), None);
        book.note([2; 16], std::slice::from_ref(&pixel), None);
        book.note([3; 16], &[compute.clone(), pixel.clone()], None);
        book.note([4; 16], std::slice::from_ref(&compute), Some(&[0u8; 4]));
        flush(&Mutex::new(book));
        assert_eq!(count(&dir), 4);
        assert_eq!(compute_keys(&dir), HashSet::from(["01".repeat(16)]));
        // a folder with no file, and entries too short to be read as one
        assert!(compute_keys(&dir.join("nothing")).is_empty());
        assert!(!is_compute(&[]));
        assert!(!is_compute(&[1; 50]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What a tool knows of the book's pipelines without a container: pipelines of the same containers in
    /// the same stages weigh the same and have one number, another stage or another container gives another,
    /// and a container the book does not hold counts for nothing.
    #[test]
    fn pipelines_are_weighed_by_their_containers() {
        let dir = scratch("weighed");
        let mut book = Book::new(dir.clone());
        book.read(HashSet::new(), HashSet::new());
        let vertex = super::super::shader("vertex", b"known test weighed vertex");
        let pixel = super::super::shader("pixel", b"known test weighed pixel, longer");
        let other = super::super::shader("pixel", b"known test weighed other");
        book.note([1; 16], &[vertex.clone(), pixel.clone()], Some(&[1, 2, 3]));
        book.note([2; 16], &[vertex.clone(), pixel.clone()], Some(&[9]));
        book.note([3; 16], &[vertex.clone(), other.clone()], Some(&[1, 2, 3]));
        book.note([4; 16], std::slice::from_ref(&vertex), Some(&[1, 2, 3]));
        flush(&Mutex::new(book));
        let all = weighed(&dir);
        assert_eq!(all.len(), 4);
        // two states of one pair of containers
        assert_eq!(all[0], all[1]);
        assert_eq!(
            all[0].bytes,
            (vertex.container.len() + pixel.container.len()) as u64
        );
        assert_ne!(all[0].shaders, all[2].shaders);
        assert_ne!(all[0].shaders, all[3].shaders);
        assert_eq!(all[3].bytes, vertex.container.len() as u64);
        // an entry cut short, and a container the book does not hold
        assert_eq!(weigh(&[0; 10], &HashMap::new()), Weighed::default());
        let mut entry = vec![7u8; 16];
        entry.push(1);
        entry.push(1);
        entry.extend([5u8; 32]);
        entry.push(0);
        let lone = weigh(&entry, &HashMap::new());
        assert_eq!(lone.bytes, 0);
        assert_ne!(lone.shaders, all[0].shaders);
        assert!(weighed(&dir.join("nothing")).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A book of constructed pipelines: `count` of them, each of a vertex and a pixel container
    /// that are the same for runs of three (states of one pair), and compute ones among them.
    fn constructed(name: &str, count: u8) -> PathBuf {
        let dir = scratch(name);
        let mut book = Book::new(dir.clone());
        book.read(HashSet::new(), HashSet::new());
        for n in 0..count {
            let group = n / 3;
            if n % 4 == 3 {
                let compute = super::super::shader(
                    "compute",
                    format!("known test fed compute {n}").as_bytes(),
                );
                book.note([n + 1; 16], std::slice::from_ref(&compute), None);
            } else {
                let vertex = super::super::shader(
                    "vertex",
                    format!("known test fed vertex {group}").as_bytes(),
                );
                let pixel = super::super::shader(
                    "pixel",
                    format!("known test fed pixel {group}").as_bytes(),
                );
                book.note([n + 1; 16], &[vertex, pixel], Some(&[n, 2, 3]));
            }
        }
        flush(&Mutex::new(book));
        dir
    }

    /// The numbers of `list`, one a call, then `None`.
    fn pulled(list: Vec<usize>) -> impl FnMut() -> Option<usize> {
        let mut at = 0;
        move || {
            at += 1;
            list.get(at - 1).copied()
        }
    }

    /// The `lists`, one a call, then `None`; `asked` counts the calls.
    fn listed<'a>(
        lists: &'a [Vec<usize>],
        asked: &'a Cell<usize>,
    ) -> impl FnMut() -> Option<Vec<usize>> + 'a {
        move || {
            asked.set(asked.get() + 1);
            lists.get(asked.get() - 1).cloned()
        }
    }

    /// What `each` is told of every pipeline, as text without the time: the number before it, and
    /// what came of it (made, or why not).
    fn told(
        events: &mut Vec<String>,
    ) -> impl FnMut(usize, Option<(f64, Option<String>)>) -> bool + '_ {
        |n, came| {
            events.push(match came {
                None => format!("at {n}"),
                Some((_, None)) => format!("made {n}"),
                Some((_, Some(why))) => format!("none {n} {why}"),
            });
            true
        }
    }

    /// A process fed two lists makes what `make` makes for their union, in the same order and with
    /// the same account of each, from a book of constructed pipelines; a number the book does not
    /// hold is passed over in both; the lists are asked for one after the other, the second when
    /// the first is made, and a stop from `each` ends it before the next pipeline.
    #[test]
    fn a_fed_process_makes_what_make_makes_for_the_union_of_its_lists() {
        let dir = constructed("fed", 12);
        let (first, second) = (vec![5, 0, 99, 3], vec![11, 1, 7]);
        let union: Vec<usize> = first.iter().chain(&second).copied().collect();
        let mut by_make = Vec::new();
        make_from(
            &dir,
            &union,
            pulled(union.clone()),
            told(&mut by_make),
            None,
        );
        let mut by_fed = Vec::new();
        let lists = [first.clone(), second.clone()];
        let asked = Cell::new(0);
        make_fed_with(&dir, listed(&lists, &asked), told(&mut by_fed), None);
        assert_eq!(asked.get(), 3, "a list each, and the ask that ended it");
        // (at least the ten that exist; 99 is no pipeline of the book)
        assert_eq!(by_fed.iter().filter(|e| e.starts_with("at ")).count(), 6);
        assert_eq!(by_fed, by_make);
        assert!(!by_fed.iter().any(|e| e.contains(" 99")));
        // a stop before a pipeline ends the process there, with the second list not asked for
        let mut seen = 0;
        let asked = Cell::new(0);
        make_fed_with(
            &dir,
            listed(&lists, &asked),
            |_, came| {
                seen += usize::from(came.is_none());
                seen < 2
            },
            None,
        );
        assert_eq!((seen, asked.get()), (2, 1));
        // no book, nothing to make, and no list asked for
        let asked = Cell::new(0);
        make_fed_with(
            &dir.join("nothing"),
            listed(&lists, &asked),
            |_, _| true,
            None,
        );
        assert_eq!(asked.get(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// With the switch, a pipeline a run leaves out is told as not made with the reason and no
    /// driver call; one it makes is told as it always was; without the switch the pipeline goes to
    /// the maker as before. The reason is the one the decider gives; the production decider
    /// ([`as_a_run`]) is `Pending::left_out`.
    #[test]
    fn a_pipeline_a_run_leaves_out_is_not_made() {
        let dir = scratch("left-out");
        let mut book = Book::new(dir.clone());
        book.read(HashSet::new(), HashSet::new());
        let named = super::super::shader("compute", b"CS_RaytracingResolve known test");
        let plain = super::super::shader("compute", b"known test compute with no name of note");
        book.note([1; 16], std::slice::from_ref(&named), None);
        book.note([2; 16], std::slice::from_ref(&plain), None);
        flush(&Mutex::new(book));
        // (a decider of the test's own: what a run leaves out depends on the shell's switches)
        let reason = "test decider, left out";
        let decide: LeftOutBy = |shaders, _| {
            shaders
                .iter()
                .any(|s| s.has_name(b"CS_RaytracingResolve"))
                .then_some("test decider, left out")
        };
        assert_eq!(decide(std::slice::from_ref(&named), &None), Some(reason));
        assert_eq!(decide(&[plain], &None), None);
        let mut on = Vec::new();
        make_from(&dir, &[0, 1], pulled(vec![0, 1]), told(&mut on), Some(decide));
        assert_eq!(on[0], "at 0");
        assert_eq!(on[1], format!("none 0 left out: {reason}"));
        assert_eq!(on[2], "at 1");
        assert!(!on[3].contains("left out"), "{on:?}");
        // off: the one a run leaves out goes to the maker, which has no device or no program here
        let mut off = Vec::new();
        make_from(&dir, &[0], pulled(vec![0]), told(&mut off), None);
        assert!(!off[1].contains("left out"), "{off:?}");
        // the same through a fed process
        let mut fed = Vec::new();
        let asked = Cell::new(0);
        make_fed_with(&dir, listed(&[vec![0, 1]], &asked), told(&mut fed), Some(decide));
        assert_eq!(fed, on);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A pipeline without a host pipeline is told with each of its shaders
    /// that does not translate and the translator's reason, else as refused.
    #[test]
    fn why_a_pipeline_has_none_names_the_shader_and_the_reason() {
        let shader = |stage: &'static str, hash: &str, translated: OnceLock<Result<crate::pipeline::Translated, String>>| {
            Arc::new(Shader {
                stage,
                hash: hash.to_owned(),
                key: 1,
                program: None,
                stock: OnceLock::new(),
                container: Vec::new(),
                ambient: None,
                mirror: None,
                ours: None,
                ours_pieces: OnceLock::new(),
                ours_slots: OnceLock::new(),
                translated,
                masked: false,
                masked_twin: OnceLock::new(),
            })
        };
        let wave = "a program of this form is not supported";
        let cs = shader("compute", "660814153af43185", OnceLock::from(Err(wave.to_owned())));
        assert_eq!(why_none(&[cs]), format!("compute 660814153af43185 does not translate: {wave}"));
        // Shaders that translate, or were not tried: the pipeline was refused.
        let vs = shader("vertex", "1122334455667788", OnceLock::new());
        let ps = shader("pixel", "99aabbccddeeff00", OnceLock::new());
        assert_eq!(why_none(&[vs.clone(), ps]), "refused [vertex 1122334455667788, pixel 99aabbccddeeff00]");
        // Of two, the one that does not translate.
        let data = "a descriptor read only as data is not supported";
        let ps = shader("pixel", "0123456789abcdef", OnceLock::from(Err(data.to_owned())));
        assert_eq!(why_none(&[vs, ps]), format!("pixel 0123456789abcdef does not translate: {data}"));
    }
}
