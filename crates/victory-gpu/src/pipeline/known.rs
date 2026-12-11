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

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

mod writer;

const SHADERS: &str = "known-shaders.bin";
const PIPELINES: &str = "known-pipelines.bin";
/// Compiler crashes and hangs recorded by `victory warm` and the runtime guard.
pub const WARM_BAD_FILE: &str = "warm-bad.txt";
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
    keys: HashSet<[u8; 16]>,
    shaders: HashSet<[u8; 32]>,
    /// Not yet written: shaders, then pipelines.
    new: [Vec<u8>; 2],
    added: usize,
}

struct Recorder {
    book: Mutex<Book>,
    writer: writer::Writer,
}

static BOOK: OnceLock<Option<Recorder>> = OnceLock::new();

fn book() -> Option<&'static Recorder> {
    BOOK.get_or_init(|| {
        let dir = super::library::folder().filter(|_| on())?;
        std::fs::create_dir_all(&dir).ok()?;
        let mut keys = HashSet::new();
        let mut shaders = HashSet::new();
        let ends = [
            walk_shaders(&dir, |_, hash, _, _| { let _ = shaders.insert(hash); }),
            walk_pipelines(&dir, |_, bytes| {
                keys.extend(bytes.first_chunk::<16>().copied());
            }),
        ];
        for (file, end) in [SHADERS, PIPELINES].iter().zip(ends) {
            let path = dir.join(file);
            if std::fs::metadata(&path).is_ok_and(|m| m.len() > end)
                && let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path)
            {
                let _ = f.set_len(end);
            }
        }
        tracing::info!(pipelines = keys.len(), shaders = shaders.len(), "title pipelines known from earlier runs");
        Some(Recorder {
            writer: writer::Writer::start(flush).ok()?,
            book: Mutex::new(Book { dir, keys, shaders, new: Default::default(), added: 0 }),
        })
    })
    .as_ref()
}

/// The title created a pipeline.
pub(super) fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    let Some(recorder) = book() else { return };
    let mut id = [0u8; 16];
    for (at, b) in id.iter_mut().enumerate() {
        *b = key.get(2 * at..2 * at + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).unwrap_or(0);
    }
    let mut book = recorder.book.lock().unwrap_or_else(|e| e.into_inner());
    if shaders.is_empty() || !book.keys.insert(id) {
        return;
    }
    let mut entry = id.to_vec();
    entry.push(shaders.len() as u8);
    for s in shaders {
        let hash = *blake3::hash(&s.container).as_bytes();
        let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u8;
        entry.push(stage);
        entry.extend(hash);
        if book.shaders.insert(hash) {
            let new = &mut book.new[0];
            new.push(stage);
            new.extend(hash);
            new.extend((s.container.len() as u32).to_le_bytes());
            new.extend(&s.container);
        }
    }
    entry.push(u8::from(graphics.is_some()));
    if let Some(g) = graphics {
        g.put(&mut entry);
    }
    book.new[1].extend((entry.len() as u32).to_le_bytes());
    book.new[1].extend(entry);
    book.added += 1;
}

/// Appends pipelines noted since the last successful write, if the book is active.
pub fn flush() {
    let Some(Some(recorder)) = BOOK.get() else { return };
    flush_book(&recorder.book);
}

/// Gives the existing writer a short chance to save after the fatal GPU report.
pub fn flush_on_gpu_failure() {
    if let Some(Some(recorder)) = BOOK.get() {
        recorder.writer.request_flush(std::time::Duration::from_millis(250));
    }
}

fn flush_book(book: &Mutex<Book>) {
    // The timer and shutdown may both flush. Keep their writes in order while
    // allowing the title to note more pipelines during disk I/O.
    static WRITER: Mutex<()> = Mutex::new(());
    let _writer = WRITER.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, mut new, added) = {
        let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
        if book.added == 0 {
            return;
        }
        (book.dir.clone(), std::mem::take(&mut book.new), std::mem::take(&mut book.added))
    };
    for (file, bytes) in [SHADERS, PIPELINES].into_iter().zip(&mut new) {
        if bytes.is_empty() {
            continue;
        }
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(file))
            .and_then(|f| append_bytes(f, bytes));
        if let Err(e) = written {
            let mut book = book.lock().unwrap_or_else(|e| e.into_inner());
            for (mut older, newer) in new.into_iter().zip(&mut book.new) {
                if !older.is_empty() {
                    older.append(newer);
                    *newer = older;
                }
            }
            book.added += added;
            drop(book);
            tracing::warn!(error = %e, file, "keeping unwritten title pipelines for retry");
            return;
        }
    }
    tracing::info!(pipelines = added, "title pipelines written down");
}

/// A failed append may already have written a prefix of a record.
fn append_bytes(mut out: impl Write, bytes: &mut Vec<u8>) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let mut written = 0;
    let result = loop {
        if written == bytes.len() {
            break Ok(());
        }
        match out.write(&bytes[written..]) {
            Ok(0) => break Err(Error::from(ErrorKind::WriteZero)),
            Ok(n) => written += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => break Err(e),
        }
    };
    bytes.drain(..written);
    result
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

/// Calls `f` with each pipeline's number and entry; where the last whole one
/// ends.
fn walk_pipelines(dir: &Path, mut f: impl FnMut(usize, &[u8])) -> u64 {
    let bytes = std::fs::read(dir.join(PIPELINES)).unwrap_or_default();
    let (mut at, mut n) = (0, 0);
    while let Some(head) = bytes.get(at..at + 4) {
        let size = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let Some(entry) = bytes.get(at + 4..at + 4 + size) else { break };
        f(n, entry);
        (at, n) = (at + 4 + size, n + 1);
    }
    at as u64
}

/// How many pipelines are known in `dir`.
pub fn count(dir: &Path) -> usize {
    let mut n = 0;
    walk_pipelines(dir, |_, _| n += 1);
    n
}

/// Effective warm key and primary shader group hash for one `known-pipelines.bin`
/// entry. Untouched pipelines keep their stored 32-hex-char key verbatim so
/// existing `warm-done.txt` entries stay valid; pipelines that reference an
/// active `shader-replace/` override fold the override's BLAKE3 digest into the
/// key so `victory warm` and `--check` automatically detect and warm only the
/// affected pipelines.
fn entry_key_and_group(
    e: &[u8],
    replace_lookup: impl Fn(&str, &str) -> Option<[u8; 32]>,
) -> (String, [u8; 32]) {
    let base_bytes = e.get(..16).unwrap_or_default();
    let mut best_hash = [0u8; 32];
    let mut best_rank = 0u8;
    let mut replaced: Vec<(u8, [u8; 32])> = Vec::new();
    if let Some(mut rest) = e.get(16..)
        && let Some((&count, after)) = rest.split_first()
    {
        rest = after;
        for i in 0..count {
            let Some((head, after)) = rest.split_first_chunk::<33>() else { break };
            rest = after;
            let stage_idx = head[0];
            let rank = stage_group_rank(stage_idx);
            if i == 0 || rank > best_rank {
                best_rank = rank;
                best_hash.copy_from_slice(&head[1..]);
            }
            if let Some(&stage) = STAGES.get(usize::from(stage_idx)) {
                let mut short = String::with_capacity(16);
                for b in &head[1..9] {
                    use std::fmt::Write;
                    let _ = write!(short, "{b:02x}");
                }
                if let Some(rep) = replace_lookup(&short, stage) {
                    replaced.push((stage_idx, rep));
                }
            }
        }
    }
    let key = if replaced.is_empty() {
        base_bytes.iter().map(|b| format!("{b:02x}")).collect()
    } else {
        let mut h = blake3::Hasher::new();
        h.update(base_bytes);
        h.update(b"shader-replace");
        for (stage_idx, rep) in replaced {
            h.update(&[stage_idx]);
            h.update(&rep);
        }
        h.finalize().to_hex()[..32].to_owned()
    };
    (key, best_hash)
}

/// The key of each pipeline known in `dir`, as the early list has it (with
/// active `shader-replace/` digests folded into affected pipelines).
pub fn keys(dir: &Path) -> Vec<String> {
    let has_rep = crate::shader_replace::has_any();
    let mut all = Vec::new();
    walk_pipelines(dir, |_, e| {
        if !has_rep {
            all.push(e.get(..16).unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect());
        } else {
            let (key, _) = entry_key_and_group(e, |h, s| crate::shader_replace::key_digest(h, s).copied());
            all.push(key);
        }
    });
    all
}

/// Priority order when choosing a pipeline's primary shader for grouping:
/// heavier stages (pixel, compute, mesh) dominate DXIL -> ISA compile time,
/// so grouping state variants by their primary shader lets the first variant
/// warm the driver's per-shader ISA cache for every variant after it.
fn stage_group_rank(stage_idx: u8) -> u8 {
    match stage_idx {
        1 => 6, // pixel
        5 => 5, // compute
        7 => 4, // mesh
        4 => 3, // geometry
        6 => 2, // amplification
        0 => 1, // vertex
        _ => 0,
    }
}

/// Returns `(key_hex, primary_shader_hash)` for every pipeline known in `dir`.
pub fn keys_with_groups(dir: &Path) -> Vec<(String, [u8; 32])> {
    let has_rep = crate::shader_replace::has_any();
    let mut all = Vec::new();
    walk_pipelines(dir, |_, e| {
        if !has_rep {
            all.push(entry_key_and_group(e, |_, _| None));
        } else {
            all.push(entry_key_and_group(e, |h, s| crate::shader_replace::key_digest(h, s).copied()));
        }
    });
    all
}

/// What a driver's cached pipelines depend on besides the title's: the
/// translator with its settings, and the driver.
pub fn fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    h.update(&crate::shader_cache::translation());
    if let Some(host) = crate::host::host() {
        h.update(&host.driver().to_le_bytes());
    }
    h.finalize().to_hex()[..16].to_owned()
}

/// Whether `warm-bad.txt` is ignored (`VICTORY_WARM_BAD=0`).
pub fn bad_list_disabled() -> bool {
    std::env::var_os("VICTORY_WARM_BAD").is_some_and(|v| v == "0")
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Formats a `warm-bad.txt` entry with the pipeline key in column one (so
/// older binaries still quarantine the key) and a tagged fingerprint so
/// driver or translator updates retry it automatically.
pub fn format_bad_entry(key: &str, fingerprint: &str, reason: &str) -> String {
    if reason.is_empty() {
        format!("{key} fp={fingerprint}")
    } else {
        format!("{key} fp={fingerprint} {reason}")
    }
}

/// Pipeline keys from `warm-bad.txt` that apply to `fingerprint`.
///
/// Blank lines and `#` comments are ignored. Entries tagged with a
/// fingerprint (`<key> fp=<16-hex-fingerprint> ...`, or
/// `<16-hex-fingerprint> <32-hex-key> ...`) apply only when their
/// fingerprint matches `fingerprint`, so a driver or translator update
/// automatically retries them. Legacy or manually added bare-key lines
/// (`<key> ...`) continue to apply regardless of fingerprint.
pub fn parse_bad_keys(text: &str, fingerprint: &str) -> HashSet<String> {
    let mut keys = HashSet::new();
    for line in text.lines() {
        let line = line.trim_start();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(first) = parts.next() else {
            continue;
        };
        if let Some(second) = parts.next() {
            if let Some(fp) = second.strip_prefix("fp=")
                && is_hex(fp, 16)
            {
                if fp == fingerprint {
                    keys.insert(first.to_owned());
                }
                continue;
            }
            if is_hex(first, 16) && is_hex(second, 32) {
                if first == fingerprint {
                    keys.insert(second.to_owned());
                }
                continue;
            }
        }
        keys.insert(first.to_owned());
    }
    keys
}

/// The translations of earlier runs are in `dir` (the pipeline library is
/// not used unless [`use_library`] is also called).
pub fn use_translations(dir: PathBuf) {
    crate::shader_cache::use_shader_cache(dir);
}

/// Enables `ID3D12PipelineLibrary1` persistence in a warm worker so compiled
/// PSOs are written directly into `host-pipelines*.bin` (used on NVIDIA where
/// the library stores compiled SASS directly).
pub fn use_library(dir: PathBuf) {
    super::library::use_pipeline_cache(dir);
}

/// The shaders the pipelines in `dir` name (`known-shaders.bin`), which the
/// warm's workers read ([`WarmWorker::open`] gives up without it): its path,
/// or the path and why it cannot be opened.
pub fn shaders_file(dir: &Path) -> Result<PathBuf, (PathBuf, std::io::Error)> {
    let path = dir.join(SHADERS);
    std::fs::File::open(&path).map(|_| path.clone()).map_err(|e| (path, e))
}

/// Whether a live host D3D12 device is available (false if `VICTORY_D3D12_ADAPTER`
/// matched no installed GPU or D3D12 initialization failed).
pub fn has_host_device() -> bool {
    crate::host::host().is_some()
}

/// Pre-populates `static-samplers.txt` from all shaders currently in
/// `shaders-pack.bin` (NVIDIA `VICTORY_SAMPLER_ORDER` only) before warm
/// workers launch so their very first `samplers::prime()` primes every static
/// sampler in deterministic order and every PSO can be stored in the library.
pub fn seed_static_samplers() {
    if !super::samplers::on() {
        return;
    }
    let list = crate::shader_cache::collect_packed_static_samplers();
    if !list.is_empty() {
        super::samplers::know(&list);
    }
}

/// Flushes the pipeline library if enabled via [`use_library`].
pub fn save_library() {
    super::library::save(true);
}

/// Current process working-set size in bytes (0 if unavailable). Used by
/// persistent warm workers to recycle cleanly before compiler memory grows
/// unbounded across tens of thousands of pipelines.
pub fn process_rss_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut pmc: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    pmc.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: valid struct with `cb` initialized, querying current process.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    if ok != 0 { pmc.WorkingSetSize as u64 } else { 0 }
}

/// The parts AMD's driver (RX 9070 XT, 32.0.32029) keeps its disk cache of
/// compiled pipelines in, for each executable (by its file name, under
/// `%LOCALAPPDATA%\AMD\DxcCache`, `<name hash>.<…>.<n>.parc`, n = 0 to 9).
/// A process takes the first part no other process holds and keeps it while
/// it lives; it reads all ten. The eleventh process of one executable at a
/// time gets a cache of other names (another second word in the file
/// names), which no process that has one of the ten reads, and it does not
/// read the ten: it compiles every pipeline, and what it compiles is compiled
/// again by the runs. Measured (2026-11-27): eleven processes
/// of one executable holding the cache and a twelfth started beside them,
/// each compiling a pipeline of its own (500 to 800 ms); afterwards, alone,
/// the first ten's came from the cache in 0.6 ms, the eleventh's and the
/// twelfth's were compiled again (680 and 780 ms); and an eleventh process
/// beside ten compiled one the ten parts held (560 ms, against 0.6 alone). A warm of 21 processes
/// left 4.5 GB in such a cache beside the 9.6 GB of the ten parts, and 20 of
/// 117 pipelines the runs had found slow (outside the early list) were
/// compiled again in a process of its own (0.2 to 3.9 s each), against 2
/// of 297 at random.
pub const DRIVER_CACHE_PARTS: usize = 10;

/// How many other processes of this executable (by file name) run now:
/// each holds one of the driver's cache parts ([`DRIVER_CACHE_PARTS`]).
pub fn others_of_this_executable() -> usize {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW, TH32CS_SNAPPROCESS,
    };
    let Some(name) = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase()))
    else {
        return 0;
    };
    let me = std::process::id();
    let mut count = 0;
    // SAFETY: a snapshot we close; entries of the size the calls ask for.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return 0;
        }
        let mut entry: PROCESSENTRY32W = std::mem::zeroed();
        entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;
        let mut more = Process32FirstW(snapshot, &mut entry) != 0;
        while more {
            let len = entry.szExeFile.iter().position(|&c| c == 0).unwrap_or(entry.szExeFile.len());
            let exe = String::from_utf16_lossy(&entry.szExeFile[..len]).to_lowercase();
            if exe == name && entry.th32ProcessID != me {
                count += 1;
            }
            more = Process32NextW(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    count
}

/// Long-lived in-process warm session: indexes `known-shaders.bin` and
/// `known-pipelines.bin` ONCE and keeps translated DXIL shaders + root
/// signatures warm in RAM across all batches, eliminating per-batch process
/// respawns, full-file rescans, and 400 ms driver cache open stalls.
pub struct WarmWorker {
    places: HashMap<[u8; 32], (u8, u64, u32)>,
    shader_file: std::fs::File,
    pipelines: Vec<Vec<u8>>,
    shaders: Mutex<HashMap<[u8; 32], Arc<Shader>>>,
    warmed: std::sync::atomic::AtomicBool,
}

impl WarmWorker {
    pub fn open(dir: &Path) -> Option<Self> {
        fault_log::start();
        let mut places = HashMap::new();
        walk_shaders(dir, |stage, hash, at, len| {
            let _ = places.insert(hash, (stage, at, len));
        });
        let shader_file = std::fs::File::open(dir.join(SHADERS)).ok()?;
        let mut pipelines = Vec::new();
        walk_pipelines(dir, |_, bytes| {
            pipelines.push(bytes.to_vec());
        });
        Some(Self {
            places,
            shader_file,
            pipelines,
            shaders: Mutex::new(HashMap::new()),
            warmed: std::sync::atomic::AtomicBool::new(false),
        })
    }

    fn load_shader(&self, stage: &'static str, hash: &[u8; 32]) -> Option<Arc<Shader>> {
        use std::os::windows::fs::FileExt;
        if let Some(s) = self.shaders.lock().unwrap_or_else(|e| e.into_inner()).get(hash) {
            return Some(s.clone());
        }
        let &(_, at, len) = self.places.get(hash)?;
        let mut bytes = vec![0; len as usize];
        let mut done = 0;
        while done < bytes.len() {
            match self.shader_file.seek_read(&mut bytes[done..], at + done as u64) {
                Ok(0) | Err(_) => return None,
                Ok(n) => done += n,
            }
        }
        let s = super::shader(stage, &bytes);
        self.shaders.lock().unwrap_or_else(|e| e.into_inner()).insert(*hash, s.clone());
        Some(s)
    }

    /// Compiles `which` on `threads` threads using the shared in-memory shader
    /// and pipeline tables. Returns indices refused by the host driver mid-batch.
    pub fn make_batch(
        &self,
        which: &[usize],
        threads: usize,
        each: impl FnMut(usize, Option<(f64, bool)>) + Send,
    ) -> Vec<usize> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        let each = Mutex::new(each);
        let tell = |n: usize, came: Option<(f64, bool)>| (each.lock().unwrap_or_else(|e| e.into_inner()))(n, came);
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);
        let refused = Mutex::new(Vec::new());
        let shader_fn = |stage: &'static str, hash: &[u8; 32]| self.load_shader(stage, hash);
        let report = std::env::var_os("VICTORY_WARM_STDERR").is_some_and(|v| v == "1");
        let costs = || {
            let [calls, translator_us, translator_cpu_us, cpu_samples] = crate::shader_cache::warm_translation_counts();
            let (hits, misses) = crate::shader_cache::counts();
            let (_, paths) = super::library_counts();
            use super::library::{DRIVER_CACHE, FRESH, FROM_LIBRARY, LIBRARY_COMPILED};
            [
                calls, translator_us, translator_cpu_us, cpu_samples, hits, misses,
                paths[DRIVER_CACHE][0] + paths[FRESH][0],
                paths[DRIVER_CACHE][1] + paths[FRESH][1],
                paths[FROM_LIBRARY][0] + paths[LIBRARY_COMPILED][0],
                paths[FROM_LIBRARY][1] + paths[LIBRARY_COMPILED][1],
            ]
        };
        let before = report.then(|| (std::time::Instant::now(), costs()));
        let work = |one: bool| crate::shader_cache::with_warm_timing(report, || {
            while !stop.load(Ordering::Relaxed) {
                let at = next.fetch_add(1, Ordering::Relaxed);
                let Some(&n) = which.get(at) else { return };
                let Some(entry) = self.pipelines.get(n) else { continue };
                tell(n, None);
                fault_log::making(n);
                let began = std::time::Instant::now();
                let parsed = parse(entry, &shader_fn);
                let made = parsed.as_ref().and_then(|(shaders, g)| HostPipeline::new(shaders, g.as_deref())).is_some();
                if !made {
                    // Only treat failures as a driver refusal (which tears down the
                    // busy worker and isolates the pipeline) when every shader actually
                    // translated — untranslatable shaders should never kill a persistent worker.
                    let all_translated = parsed
                        .as_ref()
                        .is_some_and(|(shaders, _)| shaders.iter().all(|s| s.translated().is_some()));
                    if all_translated {
                        fault_log::refused(n);
                        if at + 1 < which.len() || threads > 1 {
                            stop.store(true, Ordering::Relaxed);
                            refused.lock().unwrap_or_else(|e| e.into_inner()).push(n);
                            return;
                        }
                    }
                }
                tell(n, Some((began.elapsed().as_secs_f64() * 1e3, made)));
                if one {
                    return;
                }
            }
        });
        let threads = threads.clamp(1, which.len().max(1));
        if threads == 1 {
            work(false);
        } else {
            // Only the very first pipeline of this worker process opens the
            // driver cache (~400 ms); subsequent batches go straight to full
            // multithreading with zero startup stall.
            if !self.warmed.swap(true, Ordering::Relaxed) {
                work(true);
            }
            std::thread::scope(|s| {
                for _ in 0..threads {
                    s.spawn(|| work(false));
                }
            });
        }
        if let Some((began, prior)) = before {
            let current = costs();
            let [calls, translator_us, translator_cpu_us, cpu_samples, hits, misses, pso_creates, pso_create_us, pso_loads, pso_load_us] =
                std::array::from_fn(|i| current[i].saturating_sub(prior[i]));
            eprintln!(
                "WARM_TRANSLATION shaders={calls} shader_cache_hits={hits} shader_cache_misses={misses} \
                 translator_us={translator_us} translator_cpu_us={translator_cpu_us} cpu_samples={cpu_samples} \
                 pso_creates={pso_creates} pso_create_us={pso_create_us} pso_loads={pso_loads} pso_load_us={pso_load_us} \
                 batch_wall_us={}",
                began.elapsed().as_micros()
            );
        }
        refused.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}

/// Makes the host pipelines of those of `which` (numbers in the file) on
/// `threads` threads, and lets each go again: the driver's cache on disk
/// keeps them. `each` is told the number before, and what came of it after:
/// milliseconds and whether there is one (from any of the threads, one at a
/// time).
///
/// Returns the numbers of pipelines the host refused while others were still
/// to come, at which the threads stopped (each finishing the one it was
/// making) without telling `each` how they went: in many processes at once,
/// AMD's driver (RX 9070 XT, 32.0.32029) refuses some pipelines it makes
/// alone, now with "out of memory", now with its device removed, after
/// which it refuses every one (44 of 10,000 in one warm, at 21 processes;
/// all 10 tried alone were made). The caller makes them again alone and the
/// rest in a process of their own.
pub fn make(
    dir: &Path,
    which: &[usize],
    threads: usize,
    each: impl FnMut(usize, Option<(f64, bool)>) + Send,
) -> Vec<usize> {
    let Some(worker) = WarmWorker::open(dir) else {
        return Vec::new();
    };
    worker.make_batch(which, threads, each)
}

#[allow(clippy::type_complexity)]
fn parse(
    entry: &[u8],
    shader: &impl Fn(&'static str, &[u8; 32]) -> Option<Arc<Shader>>,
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
        shaders.push(shader(STAGES.get(usize::from(head[0]))?, &hash)?);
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

/// Diagnostics of `victory warm`'s processes (`VICTORY_WARM_FAULTS=<file>`):
/// an access violation in one appends a line to the file before the process
/// ends as it would anyway: the pipeline being made and how many came before
/// it in this process, the time since the process began making them, whether
/// the faulting thread is the one making them, the fault address and the
/// instruction's module and offset.
mod fault_log {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
    use std::time::Instant;

    static FILE: OnceLock<std::path::PathBuf> = OnceLock::new();
    static BEGAN: OnceLock<Instant> = OnceLock::new();
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    /// The threads making pipelines and the pipeline each is making.
    static MAKERS: [(AtomicU32, AtomicUsize); 64] = [const { (AtomicU32::new(0), AtomicUsize::new(usize::MAX)) }; 64];

    pub(super) fn start() {
        use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
        let Some(path) = std::env::var_os("VICTORY_WARM_FAULTS") else { return };
        if FILE.set(path.into()).is_err() {
            return;
        }
        let _ = BEGAN.set(Instant::now());
        // SAFETY: a handler that lives as long as the process.
        unsafe { AddVectoredExceptionHandler(1, Some(fault)) };
    }

    /// The pipeline thread `thread` is making, if it makes them.
    fn made_by(thread: u32) -> Option<usize> {
        MAKERS
            .iter()
            .find(|(t, _)| t.load(Ordering::Relaxed) == thread)
            .map(|(_, n)| n.load(Ordering::Relaxed))
    }

    /// Pipeline `n` has no host pipeline (the reason is in the process's log).
    pub(super) fn refused(n: usize) {
        if let Some(path) = FILE.get() {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(f, "pipeline {n}: no host pipeline");
            }
        }
    }

    pub(super) fn making(n: usize) {
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        if FILE.get().is_some() {
            // SAFETY: a plain query.
            let thread = unsafe { GetCurrentThreadId() };
            let slot = MAKERS.iter().find(|(t, _)| t.load(Ordering::Relaxed) == thread).or_else(|| {
                MAKERS
                    .iter()
                    .find(|(t, _)| t.compare_exchange(0, thread, Ordering::Relaxed, Ordering::Relaxed).is_ok())
            });
            if let Some((_, making)) = slot {
                making.store(n, Ordering::Relaxed);
            }
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
    }

    unsafe extern "system" fn fault(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
            GetModuleHandleExW,
        };
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        const ACCESS_VIOLATION: i32 = 0xc000_0005_u32 as i32;
        // SAFETY: the system passes a live record and context.
        let (record, rip) = unsafe { (&*(*info).ExceptionRecord, (*(*info).ContextRecord).Rip) };
        if record.ExceptionCode != ACCESS_VIOLATION {
            return 0;
        }
        let mut module = std::ptr::null_mut();
        let mut name = [0u16; 260];
        // SAFETY: looks up the module holding the address, no reference; room for the name.
        let place = unsafe {
            if GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                rip as *const u16,
                &mut module,
            ) != 0
            {
                let len = GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) as usize;
                let file = String::from_utf16_lossy(&name[..len]);
                let file = file.rsplit('\\').next().unwrap_or_default().to_owned();
                format!("{file}+{:#x}", rip as usize - module as usize)
            } else {
                format!("{rip:#x}")
            }
        };
        // SAFETY: a plain query.
        let thread = unsafe { GetCurrentThreadId() };
        let making = made_by(thread);
        let line = format!(
            "pipeline {} (number {} in this process) at {:.0} ms: thread {} ({}, library call {}), {} address {:#x}, at {place}\n",
            making.map_or_else(|| "unknown".to_owned(), |n| n.to_string()),
            COUNT.load(Ordering::Relaxed),
            BEGAN.get().map_or(0.0, |b| b.elapsed().as_secs_f64() * 1e3),
            thread,
            if making.is_some() { "one making pipelines" } else { "another" },
            super::super::library::call_of(thread).unwrap_or("none"),
            if record.ExceptionInformation[0] == 0 { "reading" } else { "writing" },
            record.ExceptionInformation[1],
        );
        if let Some(path) = FILE.get() {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = f.write_all(line.as_bytes());
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_file_names_the_file_it_cannot_open() {
        let tmp = tempfile::tempdir().unwrap();
        let (path, e) = shaders_file(tmp.path()).unwrap_err();
        assert_eq!(path, tmp.path().join(SHADERS));
        assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
        std::fs::write(&path, [1]).unwrap();
        assert_eq!(shaders_file(tmp.path()).unwrap(), path);
    }

    #[test]
    fn failed_open_retries_before_later_records() {
        for blocked in [SHADERS, PIPELINES] {
            let tmp = tempfile::tempdir().unwrap();
            let dir = tmp.path();
            let book = Mutex::new(Book {
                dir: dir.into(),
                keys: HashSet::new(),
                shaders: HashSet::new(),
                new: [vec![1], vec![11]],
                added: 1,
            });
            std::fs::create_dir(dir.join(blocked)).unwrap();
            flush_book(&book);
            std::fs::remove_dir(dir.join(blocked)).unwrap();
            {
                let mut b = book.lock().unwrap();
                assert_eq!(b.added, 1);
                b.new[0].push(2);
                b.new[1].push(12);
                b.added += 1;
            }
            flush_book(&book);
            flush_book(&book);
            assert_eq!(std::fs::read(dir.join(SHADERS)).unwrap(), [1, 2]);
            assert_eq!(std::fs::read(dir.join(PIPELINES)).unwrap(), [11, 12]);
            assert_eq!(book.lock().unwrap().added, 0);
        }
    }

    #[test]
    fn a_short_write_keeps_only_the_unwritten_suffix() {
        let mut pending = vec![1, 2, 3, 4, 5];
        let mut first = [0; 2];
        // A fixed-size output accepts the prefix, then returns Ok(0).
        let err = append_bytes(&mut first[..], &mut pending).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::WriteZero);
        assert_eq!(first, [1, 2]);
        assert_eq!(pending, [3, 4, 5]);
        let mut rest = Vec::new();
        append_bytes(&mut rest, &mut pending).unwrap();
        assert!(pending.is_empty());
        assert_eq!(rest, [3, 4, 5]);
    }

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
        assert_eq!(walk_pipelines(&dir, |_, _| ()), 48);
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

    #[test]
    fn bad_keys_expire_with_fingerprint_and_skip_comments() {
        let k_stale = "a".repeat(32);
        let k_warm = "b".repeat(32);
        let k_no_reason = "c".repeat(32);
        let k_tab = "d".repeat(32);
        let k_fp_first = "e".repeat(32);
        let k_legacy = "f".repeat(32);
        let k_bare = "1".repeat(32);
        let k_bad_tag = "2".repeat(32);

        let warm_line = format_bad_entry(&k_warm, "8899aabbccddeeff", "hung for 180 s");
        assert_eq!(warm_line.split(' ').next(), Some(k_warm.as_str()));
        let stale_line = format_bad_entry(&k_stale, "0011223344556677", "exit code: 0xc0000005");
        let no_reason_line = format_bad_entry(&k_no_reason, "8899aabbccddeeff", "");
        assert_eq!(no_reason_line, format!("{k_no_reason} fp=8899aabbccddeeff"));

        let text = format!(
            "\n   \n# comment\n   # indented comment\n\
             {stale_line}\n\
             {warm_line}\n\
             {no_reason_line}\n\
             \t{k_tab}\tfp=8899aabbccddeeff\tended the compiler\n\
             8899aabbccddeeff {k_fp_first} legacy fp-first\n\
             {k_legacy} legacy crash\n\
             {k_bare}\n\
             manual-skip-key reason\n\
             {k_bad_tag} fp=nothex reason\n"
        );

        assert_eq!(
            parse_bad_keys(&text, "8899aabbccddeeff"),
            HashSet::from([
                k_warm,
                k_no_reason,
                k_tab,
                k_fp_first,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "0011223344556677"),
            HashSet::from([
                k_stale,
                k_legacy.clone(),
                k_bare.clone(),
                "manual-skip-key".to_owned(),
                k_bad_tag.clone(),
            ])
        );
        assert_eq!(
            parse_bad_keys(&text, "ffffffffffffffff"),
            HashSet::from([
                k_legacy,
                k_bare,
                "manual-skip-key".to_owned(),
                k_bad_tag,
            ])
        );
    }

    #[test]
    fn shader_replace_changes_only_affected_pipeline_keys() {
        let mut entry = vec![0xabu8; 16];
        entry.push(1); // 1 shader
        entry.push(5); // compute
        let mut sh = [0u8; 32];
        sh[..8].copy_from_slice(&[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0]);
        entry.extend_from_slice(&sh);
        entry.push(0); // no graphics state

        let (plain_key, group) = entry_key_and_group(&entry, |_, _| None);
        assert_eq!(plain_key, "ab".repeat(16));
        assert_eq!(group, sh);

        let (other_key, _) = entry_key_and_group(&entry, |h, s| {
            (h == "0000000000000000" && s == "compute").then_some([1u8; 32])
        });
        assert_eq!(other_key, plain_key);

        let (rep_v1, _) = entry_key_and_group(&entry, |h, s| {
            (h == "123456789abcdef0" && s == "compute").then_some([1u8; 32])
        });
        let (rep_v2, _) = entry_key_and_group(&entry, |h, s| {
            (h == "123456789abcdef0" && s == "compute").then_some([2u8; 32])
        });
        assert_ne!(rep_v1, plain_key);
        assert_ne!(rep_v2, plain_key);
        assert_ne!(rep_v1, rep_v2);
        assert_eq!(rep_v1.len(), 32);
    }
}
