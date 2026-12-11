//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator's
//! version ([`victory_shader::TRANSLATOR_VERSION`]) and by its settings.
//! A rebuild that leaves the version keeps every translation: the store
//! grows by the shaders a change made translate, not by a whole new set
//! each build (16 GB of sets of earlier builds had piled up when the key
//! was the translator's source). Entries go through `victory-pipeline`'s
//! content-addressed cache, which writes them atomically; an entry that
//! does not read back is translated again.
//!
//! Each entry also names the build of the translator that made it (the
//! BLAKE3 of its sources, `build.rs`). One of an earlier build is served
//! as it is, and counted; `victory shaders` ([`precompile`]) translates it
//! again, keeps the new one and says how many came out different (then
//! the version should have been bumped). `VICTORY_SHADER_FRESH=1` does the
//! same in a run; `VICTORY_SHADER_KEY=source` keys by the translator's
//! source as before (a separate set for each build).
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too, and [`FORMAT`] bumped.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The encoding of entries ([`encode`]), part of the key.
const FORMAT: u32 = 2;
/// Packed append-only shader store filename inside the shader cache directory.
const PACK_FILE: &str = "shaders-pack.bin";

use victory_pipeline::{Cache, CacheKey, Converter};
use victory_shader::emit::{HostShader, PixelMask, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static PACK: OnceLock<ShaderPack> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static WARM_TIMING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Actual translation calls, elapsed microseconds, measured CPU
/// microseconds, and calls for which both CPU timestamps were available.
static WARM_TRANSLATION: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn warm_translation_counts() -> [u64; 4] {
    WARM_TRANSLATION.each_ref().map(|value| value.load(Ordering::Relaxed))
}

pub(crate) fn with_warm_timing<T>(enabled: bool, work: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            WARM_TIMING.set(self.0);
        }
    }

    let _restore = Restore(WARM_TIMING.replace(enabled));
    work()
}

fn translation_cpu_ticks() -> Option<u64> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};

    let [mut created, mut exited, mut kernel, mut user] = [FILETIME::default(); 4];
    // SAFETY: the pseudo handle refers to this thread and the output pointers
    // are distinct, writable FILETIMEs.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut created, &mut exited, &mut kernel, &mut user) };
    let ticks = |time: FILETIME| (u64::from(time.dwHighDateTime) << 32) | u64::from(time.dwLowDateTime);
    (ok != 0).then(|| ticks(kernel) + ticks(user))
}
/// Hits on entries an earlier build of the translator made (served as they
/// are, or when refreshing translated again); of those translated again,
/// how many came out different.
static STALE: AtomicU64 = AtomicU64::new(0);
static REFRESHED: AtomicU64 = AtomicU64::new(0);
static CHANGED: AtomicU64 = AtomicU64::new(0);

/// The build of the translator (the BLAKE3 of its sources, `build.rs`).
const SOURCE: &str = env!("VICTORY_TRANSLATOR");

/// How cached translations are keyed (`VICTORY_SHADER_KEY`).
fn keyed_by_source() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHADER_KEY").is_ok_and(|v| v == "source"))
}

/// Whether a run translates entries of an earlier build again
/// (`VICTORY_SHADER_FRESH=1`; [`precompile`] always does).
fn refresh_in_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_FRESH").is_some_and(|v| v == "1"))
}

/// Whether the packed append-only shader store (`shaders-pack.bin`) is active.
/// On by default; set `VICTORY_SHADER_PACK=0` to use loose per-shader files only.
fn pack_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_PACK").is_none_or(|v| v != "0"))
}

/// Read-only memory-mapped snapshot of `shaders-pack.bin` at startup.
#[cfg(windows)]
struct MappedRead {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    _file: File,
}

#[cfg(windows)]
// SAFETY: read-only memory view backed by an open file handle.
unsafe impl Send for MappedRead {}
#[cfg(windows)]
// SAFETY: read-only memory view backed by an open file handle.
unsafe impl Sync for MappedRead {}

#[cfg(windows)]
impl MappedRead {
    fn open(path: &Path) -> Option<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY,
        };
        let file = File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if len == 0 {
            return None;
        }
        // SAFETY: `file` is open and kept alive in `_file` until after unmap.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Self { at, len, _file: file })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `at` maps `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast::<u8>(), self.len) }
    }
}

#[cfg(windows)]
impl Drop for MappedRead {
    fn drop(&mut self) {
        // SAFETY: `at` was returned by `MapViewOfFile`.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// Single append-only packed file storing encoded `VSH2` shaders:
/// `[key: 32 bytes][len: u32 LE][payload: len bytes]`.
///
/// Eliminates tens of thousands of individual NTFS file opens/renames (and
/// per-file Windows Defender scans) during `victory shaders`, `victory warm`,
/// and game startup while staying 100% backwards-compatible with loose files.
struct ShaderPack {
    #[cfg(windows)]
    mapped: Option<MappedRead>,
    reader: File,
    writer: Mutex<(File, u64)>,
    index: RwLock<HashMap<[u8; 32], (u64, u32)>>,
}

impl ShaderPack {
    fn open(dir: &Path) -> std::io::Result<Self> {
        let path = dir.join(PACK_FILE);
        let writer_file = OpenOptions::new().create(true).append(true).open(&path)?;
        let reader = File::open(&path)?;
        let file_len = reader.metadata()?.len();

        #[cfg(windows)]
        let mapped = MappedRead::open(&path);

        let mut index = HashMap::new();
        let mut valid_end = 0u64;
        #[cfg(windows)]
        let scanned_mapped = if let Some(ref m) = mapped {
            let data = m.bytes();
            let mut at = 0usize;
            while at + 36 <= data.len() {
                let len = u32::from_le_bytes([data[at + 32], data[at + 33], data[at + 34], data[at + 35]]) as usize;
                let payload_start = at + 36;
                let Some(record_end) = payload_start.checked_add(len) else { break };
                if record_end > data.len() {
                    break;
                }
                let mut key = [0u8; 32];
                key.copy_from_slice(&data[at..at + 32]);
                index.insert(key, (payload_start as u64, len as u32));
                at = record_end;
            }
            valid_end = at as u64;
            true
        } else {
            false
        };
        #[cfg(not(windows))]
        let scanned_mapped = false;

        if !scanned_mapped && file_len > 0 {
            use std::io::{BufReader, Read};
            let mut r = BufReader::new(File::open(&path)?);
            let mut at = 0u64;
            let mut hdr = [0u8; 36];
            while r.read_exact(&mut hdr).is_ok() {
                let len = u32::from_le_bytes([hdr[32], hdr[33], hdr[34], hdr[35]]);
                let payload_start = at + 36;
                let Some(record_end) = payload_start.checked_add(u64::from(len)) else { break };
                if record_end > file_len || r.seek_relative(i64::from(len)).is_err() {
                    break;
                }
                let mut key = [0u8; 32];
                key.copy_from_slice(&hdr[..32]);
                index.insert(key, (payload_start, len));
                at = record_end;
            }
            valid_end = at;
        }

        // Write cursor starts at actual EOF (not `valid_end`, so if a concurrent
        // process is mid-append we never overwrite it; if the tail is torn, new
        // records appended after EOF are fine or wait — on single-process open
        // we only truncate when we hold no mapped view past `valid_end`).
        let eof = file_len.max(valid_end);
        tracing::info!(
            entries = index.len(),
            bytes = file_len,
            "packed shader cache ready"
        );
        Ok(Self {
            #[cfg(windows)]
            mapped,
            reader,
            writer: Mutex::new((writer_file, eof)),
            index: RwLock::new(index),
        })
    }

    fn key_for(build: &[u8; 32], container: &[u8]) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(build);
        h.update(container);
        *h.finalize().as_bytes()
    }

    fn get_decoded(&self, key: &[u8; 32]) -> Option<(HostShader, Vec<u8>)> {
        let (off, len) = {
            let idx = self.index.read().unwrap_or_else(|e| e.into_inner());
            *idx.get(key)?
        };
        #[cfg(windows)]
        if let Some(ref m) = self.mapped {
            let end = (off as usize).checked_add(len as usize)?;
            if end <= m.len {
                return decode(&m.bytes()[off as usize..end]);
            }
        }
        let mut buf = vec![0u8; len as usize];
        self.read_at(off, &mut buf).ok()?;
        decode(&buf)
    }

    fn read_at(&self, mut off: u64, mut dst: &mut [u8]) -> std::io::Result<()> {
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            while !dst.is_empty() {
                let n = self.reader.seek_read(dst, off)?;
                if n == 0 {
                    return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
                }
                off += n as u64;
                dst = &mut dst[n..];
            }
            Ok(())
        }
        #[cfg(not(windows))]
        {
            use std::os::unix::fs::FileExt;
            while !dst.is_empty() {
                let n = self.reader.read_at(dst, off)?;
                if n == 0 {
                    return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "short read"));
                }
                off += n as u64;
                dst = &mut dst[n..];
            }
            Ok(())
        }
    }

    fn put(&self, key: [u8; 32], payload: &[u8]) {
        let Ok(len) = u32::try_from(payload.len()) else { return };
        let mut record = Vec::with_capacity(36 + payload.len());
        record.extend_from_slice(&key);
        record.extend_from_slice(&len.to_le_bytes());
        record.extend_from_slice(payload);
        let mut w = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        // Query true EOF before appending so multi-process appends never
        // desynchronize our recorded offset from the actual file position.
        let start = w.0.metadata().map_or(w.1, |m| m.len());
        if w.0.write_all(&record).is_ok() {
            let payload_off = start + 36;
            w.1 = start + record.len() as u64;
            drop(w);
            self.index.write().unwrap_or_else(|e| e.into_inner()).insert(key, (payload_off, len));
        }
    }

    /// Scans all entries in the packed shader cache and returns every unique
    /// `StaticSampler` referenced by translated shaders (for pre-seeding
    /// `static-samplers.txt` on NVIDIA before warm workers start).
    fn collect_static_samplers(&self) -> Vec<StaticSampler> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        let entries: Vec<(u64, u32)> = self
            .index
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .copied()
            .collect();
        for (off, len) in entries {
            let decoded = {
                #[cfg(windows)]
                {
                    if let Some(ref m) = self.mapped
                        && let Some(end) = (off as usize).checked_add(len as usize)
                        && end <= m.len
                    {
                        decode(&m.bytes()[off as usize..end])
                    } else {
                        let mut buf = vec![0u8; len as usize];
                        self.read_at(off, &mut buf).ok().and_then(|()| decode(&buf))
                    }
                }
                #[cfg(not(windows))]
                {
                    let mut buf = vec![0u8; len as usize];
                    self.read_at(off, &mut buf).ok().and_then(|()| decode(&buf))
                }
            };
            if let Some((shader, _)) = decoded {
                for s in shader.static_samplers {
                    let key = [
                        s.filter,
                        s.address[0],
                        s.address[1],
                        s.address[2],
                        s.mip_lod_bias.to_bits(),
                        s.max_anisotropy,
                        s.comparison,
                        s.border,
                        s.min_lod.to_bits(),
                        s.max_lod.to_bits(),
                    ];
                    if seen.insert(key) {
                        out.push(s);
                    }
                }
            }
        }
        out.sort_by_key(|s| {
            [
                s.filter,
                s.address[0],
                s.address[1],
                s.address[2],
                s.mip_lod_bias.to_bits(),
                s.max_anisotropy,
                s.comparison,
                s.border,
                s.min_lod.to_bits(),
                s.max_lod.to_bits(),
            ]
        });
        out
    }
}

/// Collects all unique static samplers from the packed shader cache (sorted
/// deterministically) so NVIDIA warm workers can prime `static-samplers.txt`
/// before compiling pipelines on a fresh machine.
pub(crate) fn collect_packed_static_samplers() -> Vec<StaticSampler> {
    PACK.get().map_or_else(Vec::new, ShaderPack::collect_static_samplers)
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir.clone()) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
            if pack_enabled() {
                match ShaderPack::open(&dir) {
                    Ok(pack) => {
                        let _ = PACK.set(pack);
                    }
                    Err(e) => tracing::warn!(error = %e, "packed shader cache unavailable; using loose files"),
                }
            }
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Since the start: entries of an earlier build of the translator met,
/// those of them translated again, and those that came out different.
pub fn stale_counts() -> (u64, u64, u64) {
    (STALE.load(Ordering::Relaxed), REFRESHED.load(Ordering::Relaxed), CHANGED.load(Ordering::Relaxed))
}

/// What identifies a translation beside its container: the translator's
/// version (or with `VICTORY_SHADER_KEY=source` its sources), the form of
/// entries, the settings it runs with, and what it was told of the host.
/// Not our executable: a rebuild of anything else used to translate every
/// shader again.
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
        let mut bytes = if keyed_by_source() {
            SOURCE.as_bytes().to_vec()
        } else {
            format!("version {}", victory_shader::TRANSLATOR_VERSION).into_bytes()
        };
        bytes.extend_from_slice(&FORMAT.to_le_bytes());
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_LDS_FLAGS",
            "VICTORY_F16_NEAREST",
            "VICTORY_F16_MODE",
            "VICTORY_CS_DERIVATIVES",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
            "VICTORY_CUBE_ARRAYS",
            "VICTORY_F32_DENORM",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        // Renderer port 5 (`VICTORY_PORT_CBV=1`): constant buffers read as raw
        // bytes. Only when on, so the translations cached without it keep
        // their key.
        if victory_shader::emit::constants_raw() {
            bytes.extend_from_slice(b"VICTORY_PORT_CBV=1");
        }
        // The node test's second half looked up again (`VICTORY_BVH_PAGE_REUSE=0`),
        // likewise only when set.
        if !victory_shader::emit::bvh_page_reuse() {
            bytes.extend_from_slice(b"VICTORY_BVH_PAGE_REUSE=0");
        }
        // The form of legacy products (`VICTORY_LEGACY_MUL`), likewise only
        // when set: a set of translations of its own per form.
        if let Some(form) = victory_shader::emit::legacy_mul_key() {
            bytes.extend_from_slice(b"VICTORY_LEGACY_MUL=");
            bytes.extend_from_slice(form.as_bytes());
        }
        // Guarded pixel quad reads (`VICTORY_QUAD_GUARD=1` or `2`), only when
        // enabled so existing caches keep their key.
        if let Some(mode) = victory_shader::emit::quad_guard_key() {
            bytes.extend_from_slice(b"VICTORY_QUAD_GUARD=");
            bytes.extend_from_slice(mode.as_bytes());
        }
        // Pixel colour output / image-store NaN scrubbing (`VICTORY_NAN_SCRUB`),
        // only when enabled so existing caches keep their key.
        if let Some(scrub) = victory_shader::emit::nan_scrub_key() {
            bytes.extend_from_slice(b"VICTORY_NAN_SCRUB=");
            bytes.extend_from_slice(scrub.as_bytes());
        }
        // Pixel colour output HDR range clamping (`VICTORY_HDR_CLAMP`), only
        // when enabled so existing caches keep their key.
        if victory_shader::emit::hdr_clamp_on() {
            bytes.extend_from_slice(b"VICTORY_HDR_CLAMP=1");
        }
        // The composite's dark screen edges left out (`VICTORY_DARK_EDGES=0`),
        // only when asked so existing caches keep their key.
        if !victory_shader::emit::dark_edges_on() {
            bytes.extend_from_slice(b"VICTORY_DARK_EDGES=0");
        }
        // LDS bounds checking (`VICTORY_LDS_BOUNDS=0`), only when disabled so
        // default cache keys stay unchanged while `=0` never collides.
        if !victory_shader::emit::lds_bounds_on() {
            bytes.extend_from_slice(b"VICTORY_LDS_BOUNDS=0");
        }
        // Hardware ray tracing (`VICTORY_HW_RT=1`, `VICTORY_HW_RT_LIFT=0`),
        // only when enabled so existing default caches keep their key.
        if victory_shader::emit::hw_rt() {
            bytes.extend_from_slice(b"VICTORY_HW_RT=1");
            if !victory_shader::emit::hw_rt_lift() {
                bytes.extend_from_slice(b"VICTORY_HW_RT_LIFT=0");
            }
        }
        // Per-instruction fast-math flags and Wave32 relaxation: only appended
        // when non-default so default cache keys stay unchanged and non-default
        // builds never collide with default entries.
        let fm = victory_shader::emit::fast_math();
        if fm != 0 {
            bytes.extend_from_slice(b"VICTORY_FAST_MATH=");
            bytes.push(fm);
        }
        if victory_shader::emit::wave32_relax() {
            bytes.extend_from_slice(b"VICTORY_WAVE32_RELAX=1");
        }
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    // Device-dependent effective switches hashed dynamically after host probe
    // so `VICTORY_NVIDIA` and `Native16BitShaderOpsSupported` never cause
    // cache collisions between AMD and NVIDIA adapters.
    if victory_shader::emit::native_fp16() {
        hash.update(b"VICTORY_NATIVE_FP16=1");
    }
    if !victory_shader::emit::mesh_split_on() {
        hash.update(b"VICTORY_MESH_SPLIT=0");
    }
    if victory_shader::emit::nvidia_mode() {
        hash.update(b"VICTORY_NVIDIA=4");
    }
    let hw_bvh = victory_shader::emit::host_hw_bvh_opcode();
    if hw_bvh != 0 {
        hash.update(b"VICTORY_HW_BVH=");
        hash.update(&[hw_bvh]);
        if !victory_shader::emit::bvh_va_cache_on() {
            hash.update(b"VICTORY_BVH_VA_CACHE=0");
        }
    }
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Hex encoding of the current shader translation build key (probing the host
/// first so GPU capabilities are included, as [`precompile`] does).
pub fn translation_hex() -> String {
    let _ = crate::host::host();
    blake3::Hash::from(build()).to_hex().to_string()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    let translate = |c: &[u8]| victory_shader::emit::translate(c).map_err(|e| e.to_string());
    let shader = match CACHE.get() {
        Some(cache) => cached_with_pack(cache, PACK.get(), &build(), SOURCE, container, translate, true)?,
        None => translate(container)?,
    };
    #[cfg(windows)]
    if !shader.static_samplers.is_empty() {
        crate::pipeline::samplers::know(&shader.static_samplers);
    }
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The title's batch culling programs, by the first 16 hex digits of their
/// containers' BLAKE3: `CS_Prop_BatchCull`, `CS_Tree_BatchCull`,
/// `CS_Tree_BatchCull_ImposterOnly` and `CS_Prop_BatchNoCull` (the four
/// `flashrec` and `host/card_steps.rs` name too). They are translated with
/// a floor under their stores ([`cull_floor_mb`]), which keeps the title
/// from crashing in its own code.
///
/// What they do: each dispatch is given one raw unordered-access view of
/// the title's whole 174 MB heap ([`CULL_VIEW`]) and writes all it makes
/// through it, at byte addresses it works out from job records it reads
/// through other views: an interlocked add of 1 at `X + 4 + 20 * i` for an
/// instance that passes (`X` is dword 9 of the job's record), a second add
/// at a stride of 16 bytes, and plain stores of the instance slots. The
/// view bounds nothing: wherever the address comes out, the card writes.
///
/// What goes wrong: every few minutes of play (RX 9070 XT) a burst of these
/// adds lands at the heap's first bytes instead: the same amount added to
/// every 20-byte slot over tens of KiB (0xec7 in one burst, 0x140 in
/// another), every burst seen within 262 KiB of the heap's start. The
/// records are not at fault. A run that looked at each dispatch's records
/// at submission (759,282 dispatches, 78 million records) found none with a
/// small `X` (those sampled lay 90 to 115 MB into the heap), none unlike
/// the CPU side of the host copies the dispatch reads, and the bursts came
/// all the same. So the address goes wrong after that, between those copies
/// and the program on the card. Where is not known, and nothing here puts
/// it right.
///
/// Why the title crashes: the start of the heap is not the culling passes'
/// to write. The title keeps there what it builds for the frame, among it
/// its descriptor tables (the 32-byte records `descriptor` leaves in the
/// title's slots, `VIEW_TAG` first) and the nodes of its frame allocator's
/// lists. A count added to a node's pointer moves it by that many bytes;
/// the title follows it some frames later and faults in its own code
/// (access violations at +0x4e9b54a among others, at a pointer plus a small
/// number). With the heap in place on the card (renderer port 1,
/// `VICTORY_PORT_CONSTANTS=1`, the default on AMD cards) the card writes
/// title memory itself, and nothing on the CPU side sees the adds go by: a
/// check of what is landed has nothing to act on.
const CULLS: [&str; 4] = ["17af15c4015cb4b6", "55679a0547649d0b", "89d08e561897d4e5", "fdd56d97a806bcca"];

/// The byte of the title's bindless table at which the descriptor of that
/// view sits (a raw unordered-access view of the whole heap; heap index
/// `(table + 5920) >> 5`). It is the only view the culling programs load
/// from that byte.
const CULL_VIEW: u32 = 5920;

/// `VICTORY_CULL_FLOOR_MB` (16; `0`: off): in the culling programs
/// ([`CULLS`]), a thread whose byte of the whole-heap view lies below this
/// many MiB skips its store or atomic through it.
///
/// The check is part of the translated program
/// (`victory_shader::emit::with_store_floor`), so it holds wherever the
/// write would have gone: title memory in place (port 1) as much as a host
/// copy that is landed. A stray add is dropped. What it should have counted
/// is missing where it belonged either way, so the picture is as it was;
/// the title's records and list nodes are spared.
///
/// The floor is a line drawn between what was seen, not a bound the title
/// gives: strays within 262 KiB of the start, the records' own places 90 MB
/// in and more. A stray above the floor is not caught, and the other
/// programs that write through the same view (`9209777e8face9dd` and
/// `1c4b3c0547e3e6fa` among them) are left alone. Culling output the title
/// should ever place below the floor would be dropped with the strays
/// (plants and props gone for good there, not for a frame): lower the floor
/// then.
///
/// Played on an RX 9070 XT with port 1 on and translator version 8: 230
/// stores got the check (10, 70, 70 and 80 in the four programs), and the
/// longest session played until then had no such crash.
fn cull_floor_mb() -> u32 {
    static MB: OnceLock<u32> = OnceLock::new();
    *MB.get_or_init(|| match std::env::var("VICTORY_CULL_FLOOR_MB") {
        Ok(v) => v.trim().parse().unwrap_or(16).min(2047),
        Err(_) => 16,
    })
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_as(container, None)
}

pub(crate) fn host_shader_masked(container: &[u8], mask: PixelMask) -> Result<HostShader, String> {
    host_shader_as(container, Some(mask))
}

fn host_shader_as(container: &[u8], mask: Option<PixelMask>) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        let run = || {
            let _span = crate::timeline::span("pipeline: translate shader source on cache miss");
            if !WARM_TIMING.get() {
                return victory_shader::emit::translate(c);
            }
            let cpu_before = translation_cpu_ticks();
            let start = std::time::Instant::now();
            let result = victory_shader::emit::translate(c);
            let elapsed = start.elapsed();
            WARM_TRANSLATION[0].fetch_add(1, Ordering::Relaxed);
            WARM_TRANSLATION[1].fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
            if let (Some(before), Some(after)) = (cpu_before, translation_cpu_ticks()) {
                WARM_TRANSLATION[2].fetch_add(after.saturating_sub(before) / 10, Ordering::Relaxed);
                WARM_TRANSLATION[3].fetch_add(1, Ordering::Relaxed);
            }
            result
        };
        match mask {
            Some(mask) => victory_shader::emit::with_pixel_mask(mask, run),
            None => run(),
        }
        .map_err(|e| e.to_string())
    };
    // The title's batch culling programs get a floor under their stores
    // through the whole-heap view ([`CULLS`], [`cull_floor_mb`]): their
    // stray adds at the heap's first bytes crash the title. Translated anew
    // each run and not cached, as the diagnostic below is: an entry made
    // without the floor, or with another one, is never served for them.
    let mb = cull_floor_mb();
    if mb != 0 {
        let hash = &blake3::hash(container).to_hex()[..16];
        if CULLS.contains(&hash) {
            let (shader, stores) =
                victory_shader::emit::with_store_floor(CULL_VIEW, mb << 20, || translate(container));
            match (&shader, stores) {
                (Err(_), _) => {}
                // (The translation changed and the view is no longer told
                // by its table byte: the title is not protected.)
                (Ok(_), 0) => tracing::warn!(
                    hash,
                    "VICTORY_CULL_FLOOR_MB: no store of this culling program was found to go through the view at byte 5920 of its table: nothing keeps it from the first bytes of the title's heap"
                ),
                (Ok(_), stores) => tracing::info!(
                    hash,
                    stores,
                    mb,
                    "VICTORY_CULL_FLOOR_MB: this culling program's stores through its view of the title's whole heap are skipped below that many MiB of it"
                ),
            }
            return shader;
        }
    }
    // A diagnostic (`VICTORY_ZERO_MIP_LOADS=<hash>,…`): the programs named
    // read zeros from every level they load (the title's culling programs:
    // nothing in front of anything in their depth pyramid). Translated
    // anew each run, not cached.
    if let Ok(names) = std::env::var("VICTORY_ZERO_MIP_LOADS") {
        let hash = &blake3::hash(container).to_hex()[..16];
        if names.split(',').any(|n| n.trim().eq_ignore_ascii_case(hash)) {
            tracing::warn!(hash, "VICTORY_ZERO_MIP_LOADS: this program's level reads give zeros");
            return victory_shader::emit::with_zero_mip_loads(|| translate(container));
        }
    }
    match CACHE.get() {
        Some(cache) => cached_with_pack(cache, PACK.get(), &mask_key(build(), mask), SOURCE, container, translate, refresh_in_runs()),
        None => translate(container),
    }
}

/// The cache's key for a translation in the masked form `mask` (`host_shader_masked`): `key`
/// itself for the plain form (every entry made before stays good), else one of its own for each
/// row the position is read from, so that the masked and the plain translation of a program
/// never share an entry. (`VICTORY_SAMPLE_MASK` is not in [`build`]: it says which draws ask for
/// the masked form, and no translation changes with it.)
fn mask_key(key: [u8; 32], mask: Option<PixelMask>) -> [u8; 32] {
    let Some(mask) = mask else {
        return key;
    };
    let mut hash = blake3::Hasher::new();
    hash.update(&key);
    hash.update(b"pixel program under the console's sample mask");
    hash.update(&mask.position_row.map_or(u64::MAX, u64::from).to_le_bytes());
    *hash.finalize().as_bytes()
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<'a, F> {
    translate: F,
    /// The build of the translator, written into the entry.
    source: &'a str,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<'_, F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader, self.source))
    }
}

/// `refresh`: an entry an earlier build of the translator made is
/// translated again (and replaced) rather than served.
#[cfg(test)]
fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    cached_by(cache, build, SOURCE, container, translate, refresh)
}

/// Looks up or translates a shader through `pack` (zero-syscall mapped pack
/// store) when available, falling back to reading (and promoting) legacy loose
/// files from `cache`, and writing new translations directly into `pack`.
fn cached_with_pack(
    cache: &Cache,
    pack: Option<&ShaderPack>,
    build: &[u8; 32],
    source: &str,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    let Some(pack) = pack else {
        return cached_by(cache, build, source, container, translate, refresh);
    };
    let key = ShaderPack::key_for(build, container);
    let mut old: Option<HostShader> = None;

    // 1. Fast path: memory-mapped / indexed packed store (zero file opens).
    if let Some((shader, made_by)) = pack.get_decoded(&key) {
        if made_by == source.as_bytes() {
            HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(shader);
        }
        STALE.fetch_add(1, Ordering::Relaxed);
        if !refresh {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::info!("shader translations of an earlier build of the translator (same version) are served; `victory shaders` translates them again");
            }
            HITS.fetch_add(1, Ordering::Relaxed);
            return Ok(shader);
        }
        old = Some(shader);
    }

    // 2. Legacy loose-file fallback: read existing loose file & promote into pack.
    if old.is_none() {
        let input = [&build[..], container].concat();
        let probe = Translate {
            translate: &translate,
            source,
            ran: AtomicBool::new(false),
        };
        let legacy_path = cache.path_for(&CacheKey::new(&probe, &input));
        if legacy_path.is_file()
            && let Ok(raw) = std::fs::read(&legacy_path)
            && let Some((shader, made_by)) = decode(&raw)
        {
            if made_by == source.as_bytes() {
                pack.put(key, &raw);
                HITS.fetch_add(1, Ordering::Relaxed);
                return Ok(shader);
            }
            STALE.fetch_add(1, Ordering::Relaxed);
            if !refresh {
                pack.put(key, &raw);
                HITS.fetch_add(1, Ordering::Relaxed);
                return Ok(shader);
            }
            old = Some(shader);
        }
    }

    // 3. Cache miss (or refresh of stale entry): translate once and append to pack.
    let shader = translate(container)?;
    let encoded = encode(&shader, source);
    pack.put(key, &encoded);
    if let Some(prev) = old {
        REFRESHED.fetch_add(1, Ordering::Relaxed);
        if prev != shader {
            CHANGED.fetch_add(1, Ordering::Relaxed);
        }
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    Ok(shader)
}

/// [`cached`] with the build of the translator given (`source`).
fn cached_by(
    cache: &Cache,
    build: &[u8; 32],
    source: &str,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    refresh: bool,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        source,
        ran: AtomicBool::new(false),
    };
    let mut old: Option<HostShader> = None;
    for _ in 0..3 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some((shader, made_by)) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let ran = converter.ran.load(Ordering::Relaxed);
            if !ran && made_by != source.as_bytes() {
                STALE.fetch_add(1, Ordering::Relaxed);
                if refresh && old.is_none() {
                    // Translated again in its place; what came out before
                    // is what the new one is compared with.
                    tracing::debug!(path = %path.display(), "shader cache entry of an earlier translator; translating again");
                    old = Some(shader);
                    let _ = std::fs::remove_file(&path);
                    continue;
                }
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::info!("shader translations of an earlier build of the translator (same version) are served; `victory shaders` translates them again");
                }
            }
            if let Some(old) = old.take() {
                REFRESHED.fetch_add(1, Ordering::Relaxed);
                if old != shader {
                    CHANGED.fetch_add(1, Ordering::Relaxed);
                }
            }
            let (counter, what) = if ran {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH2";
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

/// Little-endian words and length-prefixed lists, after the build of the
/// translator that made the entry (`source`, length-prefixed).
fn encode(s: &HostShader, source: &str) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    word(&mut out, source.len() as u32);
    out.extend(source.as_bytes());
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
    // With `VICTORY_HW_RT=1`: the ray queries' record after the rest, none
    // for a program without any (so every other entry is as before).
    let q = &s.ray_queries;
    if *q != victory_shader::emit::RayQueries::default() {
        word(&mut out, q.tlas_srvs.len() as u32);
        for &(tlas, table, dword) in &q.tlas_srvs {
            word(&mut out, u32::from(tlas));
            word(&mut out, u32::from(table));
            word(&mut out, dword);
        }
        word(&mut out, u32::from(q.found[0]) | u32::from(q.found[1]) << 16);
        word(&mut out, u32::from(q.lifted[0]) | u32::from(q.lifted[1]) << 16);
        let why = q.why.as_deref().unwrap_or("");
        word(&mut out, why.len() as u32);
        out.extend(why.as_bytes());
    }
    out
}

/// The shader and the build of the translator that made it.
fn decode(bytes: &[u8]) -> Option<(HostShader, Vec<u8>)> {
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
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let made_by = r.list()?;
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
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
    let n = r.word()? as usize;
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
    let mut ray_queries = victory_shader::emit::RayQueries::default();
    if !r.0.is_empty() {
        let n = r.word()? as usize;
        for _ in 0..n.min(256) {
            ray_queries.tlas_srvs.push((
                u8::try_from(r.word()?).ok()?,
                u8::try_from(r.word()?).ok()?,
                r.word()?,
            ));
        }
        if n > 256 {
            return None;
        }
        let (found, lifted) = (r.word()?, r.word()?);
        ray_queries.found = [found as u16, (found >> 16) as u16];
        ray_queries.lifted = [lifted as u16, (lifted >> 16) as u16];
        let why = r.list()?;
        if !why.is_empty() {
            ray_queries.why = Some(String::from_utf8(why).ok()?);
        }
    }
    r.0.is_empty().then_some((
        HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        ray_queries,
        },
        made_by,
    ))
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
            ray_queries: Default::default(),
        }
    }

    #[test]
    fn a_program_with_ray_queries_comes_back_with_them_and_one_without_as_before() {
        let plain = shader();
        let mut lifted = shader();
        lifted.ray_queries = victory_shader::emit::RayQueries {
            tlas_srvs: vec![(victory_shader::emit::SLOT_TLAS_BASE, 1, 16)],
            found: [3, 1],
            lifted: [2, 0],
            why: Some("bvh32: orphan inner/unpaired bvh32".to_owned()),
        };
        let bytes = encode(&lifted, "made by");
        assert_eq!(decode(&bytes).expect("decoded").0.ray_queries, lifted.ray_queries);
        // A program without any is encoded as before: no record at its end.
        assert_eq!(encode(&plain, "made by").len() + 16 + 12 + 34, bytes.len());
        assert_eq!(decode(&encode(&plain, "made by")).expect("decoded").0.ray_queries, Default::default());
        assert!(decode(&bytes[..bytes.len() - 1]).is_none(), "a cut record is no entry");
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
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH2 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate, false), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail, false).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader(), "made by");
        assert_eq!(decode(&bytes), Some((shader(), b"made by".to_vec())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        // Entries of the encoding before the translator's build was in them.
        let mut v1 = bytes.clone();
        v1[3] = b'1';
        assert_eq!(decode(&v1), None);
    }

    /// An entry an earlier build of the translator made, under the same
    /// version: served as it is; when refreshing translated again in its
    /// place, and a different result counted.
    #[test]
    fn entries_of_an_earlier_translator_are_served_or_refreshed() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [9u8; 32];
        let container = b"a container of an earlier build".as_slice();
        let runs = AtomicU64::new(0);
        let old = || {
            let mut s = shader();
            s.dxil = b"the old translation".to_vec();
            s
        };
        let first = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(old())
        };
        assert_eq!(cached_by(&cache, &build, "build a", container, first, false), Ok(old()));
        let now = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        let (stale, refreshed, changed) = stale_counts();
        // The next build, same version: the old translation, not translated.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, false), Ok(old()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        // Refreshing: translated again and kept.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // Now the entry is this build's: served when refreshing too.
        assert_eq!(cached_by(&cache, &build, "build b", container, now, true), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // (Other tests count too; these at least.)
        let (s, r, c) = stale_counts();
        assert!(s >= stale + 2 && r > refreshed && c > changed, "{s} {r} {c}");
    }

    #[test]
    fn packed_shader_cache_roundtrips_promotes_legacy_and_refreshes() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [11u8; 32];
        let legacy_container = b"legacy loose shader".as_slice();
        let new_container = b"packed only shader".as_slice();

        let runs = AtomicU64::new(0);
        let make_old = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            let mut s = shader();
            s.dxil = b"v1 dxil".to_vec();
            Ok(s)
        };
        assert!(cached_by(&cache, &build, "src-a", legacy_container, make_old, false).is_ok());
        assert_eq!(runs.load(Ordering::Relaxed), 1);

        let pack = ShaderPack::open(dir.path()).unwrap();
        let got = cached_with_pack(&cache, Some(&pack), &build, "src-a", legacy_container, make_old, false).unwrap();
        assert_eq!(got.dxil, b"v1 dxil");
        assert_eq!(runs.load(Ordering::Relaxed), 1, "legacy loose file promoted without re-translating");

        let make_new = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(
            cached_with_pack(&cache, Some(&pack), &build, "src-a", new_container, make_new, false),
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        assert_eq!(
            cached_with_pack(&cache, Some(&pack), &build, "src-a", new_container, make_new, false),
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        drop(pack);
        let pack2 = ShaderPack::open(dir.path()).unwrap();
        assert_eq!(
            cached_with_pack(&cache, Some(&pack2), &build, "src-a", new_container, make_new, false),
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        assert_eq!(pack2.collect_static_samplers().len(), 1);

        let mut updated = shader();
        updated.dxil = b"v2 dxil".to_vec();
        let make_v2 = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(updated.clone())
        };
        assert_eq!(
            cached_with_pack(&cache, Some(&pack2), &build, "src-b", new_container, make_v2, true),
            Ok(updated.clone())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        drop(pack2);
        let pack3 = ShaderPack::open(dir.path()).unwrap();
        assert_eq!(
            cached_with_pack(&cache, Some(&pack3), &build, "src-b", new_container, make_v2, true),
            Ok(updated)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }
    /// The masked form of a pixel program (`host_shader_masked`) has keys of its own, one for
    /// each row its position is read from, under every build and form; the plain one keeps its
    /// key.
    #[test]
    fn the_masked_form_never_shares_a_key_with_the_plain_one() {
        let rows = [None, Some(0), Some(1), Some(2)];
        let mut seen = Vec::new();
        for build in [[7u8; 32], [8u8; 32]] {
            for settings in [0u8, 1u8] {
                let mut plain = build;
                plain[0] = settings;
                assert_eq!(mask_key(plain, None), plain);
                seen.push(plain);
                for position_row in rows {
                    seen.push(mask_key(plain, Some(PixelMask { position_row })));
                }
            }
        }
        for (i, k) in seen.iter().enumerate() {
            assert!(seen[..i].iter().all(|other| other != k), "key {i} is another's");
        }
    }

}
