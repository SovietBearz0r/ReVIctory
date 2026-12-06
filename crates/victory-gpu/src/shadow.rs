//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Locked inside
    /// `copied`'s lock; mirrored into the seqlock below for lock-free reads.
    ranged: Mutex<[(usize, usize, u64); 2]>,
    /// Seqlock mirror of `ranged` (odd while a writer updates `ranged_slots`,
    /// 0 while never ranged): lets [`Shadow::ranged`] read without locking or
    /// writing any shared cache line.
    ranged_seq: AtomicU64,
    ranged_slots: [(AtomicUsize, AtomicUsize, AtomicU64); 2],
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Whether `pending` is non-empty (updated under `pending`'s lock): fast
    /// lock-free skip when no shader writes are in flight on this copy.
    pending_any: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// With [`copy_filter`]: for every 256 bytes of a single-sided copy, a
    /// hash of what [`Shadow::copy_filtered`] last wrote there (0: unknown),
    /// keyed with `filter_epoch` (bumped whenever another path writes `data`).
    filter: std::sync::OnceLock<Box<[AtomicU64]>>,
    filter_epoch: AtomicU64,
    /// The offset ranges in the copy that [`Shadow::copy_filtered`] passes are
    /// writing now, block-aligned: a second pass on any of the same 256-byte
    /// blocks must not run beside the first (it would record hashes for bytes
    /// the first writes over). Passes whose ranges lie apart do run together,
    /// as the parts of a big copy's refresh do. A leaf lock, taken after
    /// `merging`; a pass that finds its blocks taken copies the range whole
    /// instead.
    filter_runs: Mutex<Vec<(usize, usize)>>,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// In place, and what shaders write in it is declared as for a copy
    /// (`crate::inplace::tells`): flights hold readers of it off until they
    /// have run, and its pages are noted written when they land
    /// ([`in_place_written`]). Not for renderer port 1's region, which
    /// tells nothing by design (`crate::port`).
    place_tells: bool,
    /// Of title memory only the GPU uses (`crate::watch::gpu_only`, whole):
    /// the host copy is all there is of it. Nothing is brought up from the
    /// title, and what shaders write is not snapshotted, compared, fetched
    /// or put back (as for a copy in place).
    gpu_only: bool,
    /// True once a full-range initial `Shadow::update` has uploaded title
    /// bytes for this copy; used with `recomp_mem::is_gpu_only_dedicated` to
    /// skip post-init refreshes on `cpu_access == 0` buffers.
    init_synced: AtomicBool,
    /// Per-`Shadow` generation-stamped cache of `recomp_mem::is_gpu_only_dedicated`
    /// for single-1-MiB-bucket dedicated buffers: `(bucket_gen << 1) | bit`, or
    /// `0` if uncached. Avoids `ALLOCS.read()` / `BTreeMap` lookups on every
    /// `asked_ahead` / `refresh` / `nothing_new` / `update` call.
    recomp_dedicated_cache: AtomicU64,
    /// R2 early-copy vs active-flight coordination:
    /// - `0`: idle (no active flight or lane submission holds it, and no early
    ///   prep worker is copying into it).
    /// - `> 0`: count of active flights / lane submissions holding this copy.
    /// - `-1`: an R2 early-prep worker holds exclusive early-copy access.
    early_state: std::sync::atomic::AtomicI32,
    /// Allocation size of `buffer` when it is a plain resident `shared_buffer`
    /// eligible to return to [`crate::host::give_shared_buffer`] on drop; `0`
    /// otherwise.
    shared_cap: u64,
    /// Whether `buffer` (or `card.staging`) came from `EXACT_SPARE` (`take_exact_buffer`)
    /// rather than `host::SHARED_RESIDENT_SPARE`, so [`Drop`] returns it to the matching pool.
    from_exact: bool,
    /// Cached `crate::watch::write_combined` check for [`wc_no_back`]:
    /// `0` = unknown, `1` = no, `2` = yes.
    wc: std::sync::atomic::AtomicU8,
    /// Per-copy synced final-range generations (`crate::finals`).
    finals: crate::finals::Held,
}

/// The blocks [`Shadow::copy_filtered`] is writing, held while it writes and
/// records them; released on drop. A pass that cannot have its blocks copies
/// the range whole instead ([`Shadow::copy`] does).
struct FilterPass<'a>(&'a Mutex<Vec<(usize, usize)>>, (usize, usize));

impl Drop for FilterPass<'_> {
    fn drop(&mut self) {
        let mut runs = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = runs.iter().position(|&run| run == self.1) {
            runs.swap_remove(at);
        }
    }
}

/// Waiter synchronization for the rare case where the lane needs a `Shadow`
/// whose `early_state == -1` (an R2 early-prep worker is mid-copy).
static EARLY_WAIT: (Mutex<()>, std::sync::Condvar) = (Mutex::new(()), std::sync::Condvar::new());
static EARLY_WAITERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Exclusive early-copy hold on a `Shadow` (`early_state == -1`): released on
/// drop, waking any lane submission waiting to acquire a [`FlightGuard`].
pub(crate) struct EarlyLock(Arc<Shadow>);

impl Drop for EarlyLock {
    fn drop(&mut self) {
        self.0.early_state.store(0, Ordering::SeqCst);
        if EARLY_WAITERS.load(Ordering::SeqCst) > 0 {
            let _g = EARLY_WAIT.0.lock().unwrap_or_else(|e| e.into_inner());
            EARLY_WAIT.1.notify_all();
        }
    }
}

/// Active-flight / lane hold on a `Shadow` (`early_state > 0`): prevents R2
/// early-prep workers from mutating `self.data` while the lane or an in-flight
/// GPU submission reads or writes this copy. Released automatically on drop.
pub(crate) struct FlightGuard(Arc<Shadow>);

impl Drop for FlightGuard {
    fn drop(&mut self) {
        self.0.early_state.fetch_sub(1, Ordering::AcqRel);
    }
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made once when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: std::sync::OnceLock<ID3D12Resource>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// Byte offset of this chunk inside `Shadow::buffer` (0 for standalone
    /// buffers, multiple of 64 MiB for chunks of a reserved BVH arena pool).
    offset: u64,
    /// Whether `Shadow::buffer` is a standalone device-local UAV buffer
    /// eligible to recycle into [`CARD_UAV_SPARE`] on drop.
    reusable_vram: bool,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) const fn cards() -> bool {
    true
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
#[cfg(test)]
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    default_card_limits_mb_for(local_vram_budget, false)
}

/// Like [`default_card_limits_mb`], but under `VICTORY_NVIDIA` (`nvidia_mode`)
/// raises the 10–12 GB card buffer cap from 512 MiB to 2048 MiB so hot compute
/// buffers (skinning, tree culling, indirect args) stay in local VRAM rather
/// than falling back to PCIe system RAM (`shadow::card_for` -> `shared_buffer`).
/// `card_room_for` still enforces live WDDM VRAM budget headroom.
fn default_card_limits_mb_for(local_vram_budget: Option<u64>, nvidia_mode: bool) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const NINE_GIB_MB: u64 = 9 * 1024;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        if nvidia_mode && budget_mb >= NINE_GIB_MB {
            (4, 1536)
        } else {
            (16, 512)
        }
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
#[cfg(test)]
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    resolve_card_limits_for(local_vram_budget, min_mb_override, max_mb_override, false)
}

fn resolve_card_limits_for(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
    nvidia_mode: bool,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb_for(local_vram_budget, nvidia_mode);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards and 10–12 GB NVIDIA
/// cards under `VICTORY_NVIDIA`, 1 MiB / up to 8192 MiB on `>= 20 GiB`
/// budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits_for(
            vram_budget,
            None,
            env_mb("VICTORY_CARD_BUFFERS_MB"),
            victory_shader::emit::nvidia_mode(),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of title-memory-by-address (RT BVH) arenas placed in local VRAM.
static BY_ADDRESS_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Bytes of them placed in the PC's memory instead (no room on the card),
/// which every ray step through them reads over the bus. Never counted
/// down: arenas live as long as the process.
static BY_ADDRESS_PC_BYTES: AtomicU64 = AtomicU64::new(0);

/// Title memory by address: bytes of its copies on the card and in the PC's
/// memory (for `crate::memory`'s line).
pub(crate) fn by_address_bytes() -> [u64; 2] {
    [BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed), BY_ADDRESS_PC_BYTES.load(Ordering::Relaxed)]
}

/// Up to what share of the card's memory budget, in percent, copies of
/// title memory by address (the ray-tracing structures' arenas) are made in
/// the card's memory (`VICTORY_MEMORY_CARD_SHARE`, 97; past it, in the PC's).
/// They are never given back, and the frame takes some 40-70 ms longer once
/// the card is over its budget (docs/ray-tracing-cost.md); the video memory
/// policy aims under 90%, so 90 keeps that room for what comes later (the
/// arenas past it are read over the bus: not measured yet).
fn by_address_share() -> u64 {
    static SHARE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SHARE.get_or_init(|| {
        std::env::var("VICTORY_MEMORY_CARD_SHARE")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|p| (1..=100).contains(p))
            .unwrap_or(97)
    })
}

/// Local-VRAM buffer breakdown for the HUD: `[card_buffers_and_windows, bvh_arenas]`.
pub(crate) fn vram_breakdown() -> [u64; 2] {
    let bvh = BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed);
    let win = WINDOW_CARD_BYTES.load(Ordering::Relaxed).saturating_sub(bvh);
    let buf = CARD_BYTES[0].load(Ordering::Relaxed)
        + CARD_BYTES[1].load(Ordering::Relaxed)
        + win
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    [buf, bvh]
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
const fn card_room_kept_on() -> bool {
    true
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory, keyed by `(start, id)` so [`send_copied`]
/// queries only overlapping intervals in O(log N + K).
static CARDED: RwLock<BTreeMap<(u64, u64), std::sync::Weak<Shadow>>> = RwLock::new(BTreeMap::new());
/// Largest `shadow.len` registered in [`CARDED`], bounding lower range queries.
static CARDED_MAX_LEN: AtomicU64 = AtomicU64::new(0);
/// Insert counter triggering periodic pruning of dropped weak entries in [`CARDED`].
static CARDED_INSERTS: AtomicU64 = AtomicU64::new(0);

/// Registers a card-backed shadow in [`CARDED`], updating [`CARDED_MAX_LEN`]
/// and periodically pruning dead weak pointers.
fn register_carded(shadow: &Arc<Shadow>) {
    CARDED_MAX_LEN.fetch_max(shadow.len, Ordering::AcqRel);
    let mut carded = CARDED.write().unwrap_or_else(|e| e.into_inner());
    if CARDED_INSERTS.fetch_add(1, Ordering::Relaxed).is_multiple_of(256) {
        carded.retain(|_, w| w.strong_count() > 0);
    }
    carded.insert((shadow.start, shadow.id), Arc::downgrade(shadow));
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Bytes of buffer copies in the card's memory and in windows (for the
/// memory pressure log, [`crate::residency`]).
pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter(|w| w.strong_count() > 0)
        .count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
///
/// Returns `(buffer, reusable_vram, recycled)` where `recycled` is true when
/// `buffer` came from [`CARD_UAV_SPARE`] (and therefore must have its full
/// `[0, size)` range uploaded from the zeroed staging buffer before reads).
fn card_for(size: u64) -> Option<(ID3D12Resource, bool, bool)> {
    if let Some((buffer, recycled)) = card_room_for(size) {
        return Some((buffer, true, recycled));
    }
    if !card_all() || size >= 1 << 30 {
        return None;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some((buffer, false, false))
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// Whether a title buffer's copy takes its place on the card whatever the
/// card's use, up to the copies' own cap ([`card_limits`]' second number): on
/// a small card run as one ([`crate::vram::small_card`];
/// `VICTORY_CARD_BUFFERS_FIRST=0`: only under the line, as on other cards,
/// `=1`: on any card). A copy turned down stays in the PC's memory for as long
/// as the title keeps the buffer, and every shader that reads it reads over
/// the bus: the world's first frame takes the card to the line while the title
/// is still making its buffers (RTX 4060, Series X at a 4K output,
/// 2026-12-01: 5.7 frames a second where 320 of the first frame's copies were
/// turned down, 9.4 to 9.8 where the copies had their place and the card stood
/// over its budget; the copies' cap bounds this).
fn card_buffers_first() -> bool {
    static FIRST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FIRST.get_or_init(|| {
        let first = buffers_first_for(
            std::env::var("VICTORY_CARD_BUFFERS_FIRST").ok().as_deref(),
            crate::vram::small_card::on(),
        );
        if first {
            tracing::info!(
                "card copies of title buffers are made up to their cap whatever the card's use \
                 (VICTORY_CARD_BUFFERS_FIRST=0: only under the line)"
            );
        }
        first
    })
}

/// [`card_buffers_first`] for a setting and a card.
fn buffers_first_for(asked: Option<&str>, small_card: bool) -> bool {
    match asked.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => small_card,
    }
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<(ID3D12Resource, bool)> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Reusing an already-resident VRAM UAV buffer from `CARD_UAV_SPARE` adds
    // 0 bytes of new VRAM and avoids a synchronous `MakeResident` stall.
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    if let Some(buffer) = take_card_uav_buffer(size) {
        return Some((buffer, true));
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line. On a small card
    // run as one the copies take their place before the textures, whatever
    // the card's use: only `card_limits`' second number bounds them.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if !card_buffers_first()
        && let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    let buffer = if size <= crate::card_pool::MOST {
        crate::card_pool::buffer(&host.device, size).or_else(|| host.uav_buffer(size))
    } else {
        host.uav_buffer(size)
    };
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer.map(|b| (b, false))
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none — on a small card
/// run as one, 1 GiB unless the switch says another number).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        if let Ok(mb) = std::env::var("VICTORY_CARD_WINDOWS_MB") {
            return mb.trim().parse::<u64>().ok().unwrap_or(0) << 20;
        }
        crate::vram::small_card::window_bytes()
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
///
/// Returns `(buffer, reusable_vram, recycled)` matching [`card_for`].
fn window_card_for(size: u64) -> Option<(ID3D12Resource, bool, bool)> {
    if let Some((buffer, recycled)) = window_room_for(size) {
        return Some((buffer, true, recycled));
    }
    if !windows_own() || !cards() {
        return None;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some((buffer, false, false))
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
/// Caps ReBAR mapped-window budget by dedicated VRAM under NVIDIA compatibility
/// mode so 8–12 GiB GeForce cards do not push WDDM VidMM over budget.
fn capped_mapped_most(asked_mb: u64, vram_mb: u64, nvidia_mode: bool) -> u64 {
    let mb = if nvidia_mode && vram_mb > 0 {
        if vram_mb <= 8 * 1024 {
            0
        } else if vram_mb <= 12 * 1024 {
            asked_mb.min(512)
        } else {
            asked_mb
        }
    } else {
        asked_mb
    };
    mb << 20
}

fn window_mapped_most() -> u64 {
    static ASKED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let asked_mb = *ASKED.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
    });
    capped_mapped_most(asked_mb, crate::host::dedicated_vram_mb(), victory_shader::emit::nvidia_mode())
}

/// Up to what share of the card's budget, in percent, windows are made in
/// card memory the CPU maps ([`window_mapped_for`]): [`mapped_share_for`] the
/// residency policy's line (`crate::vram::target_percent`).
///
/// It was a fixed 90 %, above the policy's line (85 % by default), so the
/// windows' bytes made the policy let go of textures the title was drawing
/// with. At 2560x1440, walking and turning, with `VICTORY_WINDOWS_BAR_MB=3072`
/// the windows held about 2.9 GB and 117 to 176 textures shaders pick by index
/// were found let go at each look (five-second looks of the queue of such
/// textures, three ten-minute runs); with the share under the line the same
/// windows left 38 to 47 a look, about as many as with no windows at all
/// (30 to 41), at full speed (29.9-30.0 fps mean at a 30 fps cap, where no
/// windows gave 29.2-29.7). The launcher's "Extra GPU optimizations" ask for
/// 1,024 MB of them.
fn window_mapped_share() -> u64 {
    static SHARE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SHARE.get_or_init(|| mapped_share_for(crate::vram::target_percent()))
}

/// The windows' share for the residency policy's line at `target` percent:
/// five points under it, at most the 90 it was.
fn mapped_share_for(target: u64) -> u64 {
    target.saturating_sub(5).clamp(10, 90)
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Recycled `D3D12_HEAP_TYPE_GPU_UPLOAD` (ReBAR) buffers kept resident to avoid
/// per-window `MakeResident` stalls when windows churn.
struct MappedSpare {
    kept: Vec<(ID3D12Resource, usize, u64)>,
    bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded and mapped pointers are only used
// exclusively by the owner after popping from the pool.
unsafe impl Send for MappedSpare {}

static MAPPED_CARD_SPARE: Mutex<MappedSpare> = Mutex::new(MappedSpare { kept: Vec::new(), bytes: 0 });
const MAPPED_SPARE_MOST: u64 = 64 << 20;
const MAPPED_SPARE_MOST_LIMITED: u64 = 32 << 20;
const MAPPED_SPARE_MAX_ONE: u64 = 8 << 20;

fn mapped_spare_most() -> u64 {
    if crate::residency::limited_host_ram() {
        MAPPED_SPARE_MOST_LIMITED
    } else if victory_shader::emit::nvidia_mode() {
        128 << 20
    } else {
        MAPPED_SPARE_MOST
    }
}

fn mapped_bucket(size: u64) -> u64 {
    if size > 0 && size <= MAPPED_SPARE_MAX_ONE { size.next_power_of_two() } else { size }
}

fn take_mapped_card_buffer(host: &crate::host::Host, size: u64, zero: bool) -> Option<(ID3D12Resource, *mut u8)> {
    let alloc = mapped_bucket(size);
    if alloc <= MAPPED_SPARE_MAX_ONE {
        let popped = {
            let mut spare = MAPPED_CARD_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = spare.kept.iter().position(|&(_, _, s)| s == alloc) {
                let (buf, ptr, s) = spare.kept.swap_remove(i);
                spare.bytes -= s;
                Some((buf, ptr as *mut u8))
            } else {
                None
            }
        };
        if let Some((buf, data)) = popped {
            if zero && size > 0 {
                // SAFETY: exclusive ownership of `alloc >= size` mapped WC bytes.
                unsafe { std::ptr::write_bytes(data, 0, size as usize) };
            }
            return Some((buf, data));
        }
    }
    host.mapped_card_buffer(alloc, true)
}

fn give_mapped_card_buffer(buffer: ID3D12Resource, data: *mut u8, size: u64) {
    let alloc = mapped_bucket(size);
    if alloc == 0
        || alloc > MAPPED_SPARE_MAX_ONE
        || crate::residency::pressured()
        || crate::commit::low()
    {
        return;
    }
    let mut spare = MAPPED_CARD_SPARE.lock().unwrap_or_else(|e| e.into_inner());
    if spare.bytes + alloc <= mapped_spare_most() {
        spare.bytes += alloc;
        spare.kept.push((buffer, data as usize, alloc));
    }
}

/// Dedicated resident buffer spare pool (`<= 4 MiB`) used for non-big
/// [`exact`] views and regular buffers so bursts of retired 4 MiB windows in
/// `host::SHARED_RESIDENT_SPARE` cannot starve exact-view allocations and
/// trigger thousands of `CreateCommittedResource`/`MakeResident` stalls per
/// frame.
static EXACT_SPARE: Mutex<MappedSpare> = Mutex::new(MappedSpare { kept: Vec::new(), bytes: 0 });
const EXACT_SPARE_MAX_ONE: u64 = 4 << 20;
const EXACT_SPARE_MOST: u64 = 384 << 20;
const EXACT_SPARE_MOST_LIMITED: u64 = 128 << 20;

fn exact_spare_most(limited: bool) -> u64 {
    if limited { EXACT_SPARE_MOST_LIMITED } else { EXACT_SPARE_MOST }
}

fn take_exact_buffer(host: &crate::host::Host, alloc: u64, zero: bool) -> Option<(ID3D12Resource, *mut u8)> {
    let alloc = crate::host::shared_bucket_for(alloc);
    if alloc <= EXACT_SPARE_MAX_ONE {
        let popped = {
            let mut spare = EXACT_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = spare.kept.iter().position(|&(_, _, s)| s == alloc) {
                let (buf, ptr, s) = spare.kept.swap_remove(i);
                spare.bytes -= s;
                Some((buf, ptr as *mut u8))
            } else {
                None
            }
        };
        if let Some((buf, data)) = popped {
            if zero && alloc > 0 {
                // SAFETY: exclusive ownership of `alloc` mapped bytes.
                unsafe { std::ptr::write_bytes(data, 0, alloc as usize) };
            }
            return Some((buf, data));
        }
    }
    crate::host::take_shared_buffer(host, alloc, zero)
}

fn give_exact_buffer(buffer: ID3D12Resource, data: *mut u8, alloc: u64) {
    let alloc = crate::host::shared_bucket_for(alloc);
    if alloc == 0
        || alloc > EXACT_SPARE_MAX_ONE
        || crate::residency::pressured()
        || crate::commit::low()
    {
        return;
    }
    let limit = exact_spare_most(crate::residency::limited_host_ram());
    let mut spare = EXACT_SPARE.lock().unwrap_or_else(|e| e.into_inner());
    if spare.bytes + alloc <= limit {
        spare.bytes += alloc;
        spare.kept.push((buffer, data as usize, alloc));
    }
}

/// Recycled small device-local UAV buffers (`<= 1 MiB`) returned by dropped
/// card-backed title buffers so short-lived 64 KiB–1 MiB buffers do not
/// trigger thousands of `CreateCommittedResource`/`MakeResident` stalls.
/// Kept tiny (`16 MiB` max) and drained immediately under host memory/commit
/// pressure or when local VRAM exceeds 80% of budget.
struct UavSpare {
    kept: Vec<(ID3D12Resource, u64)>,
    bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded and popped exclusively here.
unsafe impl Send for UavSpare {}

static CARD_UAV_SPARE: Mutex<UavSpare> = Mutex::new(UavSpare { kept: Vec::new(), bytes: 0 });
const CARD_UAV_SPARE_MAX_ONE: u64 = 1 << 20;
const CARD_UAV_SPARE_MOST: u64 = 16 << 20;

fn take_card_uav_buffer(size: u64) -> Option<ID3D12Resource> {
    if size == 0 || size > CARD_UAV_SPARE_MAX_ONE {
        return None;
    }
    let mut spare = CARD_UAV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let i = spare.kept.iter().position(|&(_, s)| s == size)?;
    let (buf, s) = spare.kept.swap_remove(i);
    spare.bytes -= s;
    Some(buf)
}

fn give_card_uav_buffer(buffer: ID3D12Resource, size: u64) {
    if size == 0
        || size > CARD_UAV_SPARE_MAX_ONE
        || crate::residency::pressured()
        || crate::commit::low()
    {
        return;
    }
    if let Some([budget, used, ..]) = host().and_then(|h| h.video_memory())
        && used > budget / 10 * 8
    {
        return;
    }
    let mut spare = CARD_UAV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
    if spare.bytes + size <= CARD_UAV_SPARE_MOST {
        spare.bytes += size;
        spare.kept.push((buffer, size));
    }
}

/// Drops idle small VRAM UAV spare buffers when local VRAM is tight.
pub(crate) fn trim_card_uav_pool() {
    let dropped = {
        let mut spare = CARD_UAV_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.bytes = 0;
        std::mem::take(&mut spare.kept)
    };
    drop(dropped);
}

/// Drops idle ReBAR and exact-view spare buffers under memory/commit pressure
/// (`crate::residency::pressured` / `crate::commit::valve`).
pub(crate) fn trim_mapped_card_pool() {
    let dropped = {
        let mut spare = MAPPED_CARD_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.bytes = 0;
        std::mem::take(&mut spare.kept)
    };
    drop(dropped);
    let dropped_exact = {
        let mut spare = EXACT_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.bytes = 0;
        std::mem::take(&mut spare.kept)
    };
    drop(dropped_exact);
    trim_card_uav_pool();
}

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 || crate::frame::current() <= 60 {
        return None;
    }
    let host = host()?;
    if !host.mapped_card_memory() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * window_mapped_share()
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = take_mapped_card_buffer(host, size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<(ID3D12Resource, bool)> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    if let Some(buffer) = take_card_uav_buffer(size) {
        return Some((buffer, true));
    }
    // A small card run as one gives its windows room up to the line new
    // textures stop at (they are held to a third of the budget there), rather
    // than four fifths of it, as the preserved runs did.
    let share = if crate::vram::small_card::on() { crate::vram::room_percent() } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * share
    {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = if size <= crate::card_pool::MOST {
        crate::card_pool::buffer(&host.device, size).or_else(|| host.uav_buffer(size))
    } else {
        host.uav_buffer(size)
    };
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer.map(|b| (b, false))
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> (Vec<(Arc<Shadow>, Vec<(usize, usize)>)>, Vec<FlightGuard>) {
    let mut out = Vec::new();
    let mut guards = Vec::new();
    let mut carded = CARDED.write().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    carded.retain(|_, weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let touched = shadow.card.as_ref().is_some_and(|c| c.touched.load(Ordering::Acquire));
        if !touched {
            return true;
        }
        // If an R2 early-prep worker is currently copying into this card shadow
        // (and this submission itself did not acquire a FlightGuard on it, so it
        // does not use it), leave it touched for the next submission.
        let guard = if crate::host::prep::wanted() {
            let Some(guard) = shadow.try_acquire_flight_now() else {
                return true;
            };
            Some(guard)
        } else {
            None
        };
        let ranges = shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = joined(std::mem::take(&mut *dirty));
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                ranges
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, ranges));
            guards.extend(guard);
        }
        true
    });
    (out, guards)
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && !s.gpu_only && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    // (A window under several keys once, `window_reuse`.)
    all.dedup_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    if len == 0 {
        return;
    }
    let max_len = CARDED_MAX_LEN.load(Ordering::Acquire);
    if max_len == 0 {
        return;
    }
    let dst_u64 = dst as u64;
    let end_u64 = dst_u64.saturating_add(len as u64);
    let lo_key = (dst_u64.saturating_sub(max_len), 0u64);
    let hi_key = (end_u64, 0u64);
    let hits: Vec<Arc<Shadow>> = {
        let carded = CARDED.read().unwrap_or_else(|e| e.into_inner());
        carded
            .range(lo_key..hi_key)
            .filter_map(|(_, w)| w.upgrade())
            .filter(|s| s.start < end_u64 && s.start.saturating_add(s.len) > dst_u64)
            .collect()
    };
    for shadow in hits {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        if !shadow.pending_any.load(Ordering::Acquire) {
            shadow.copy(from, to);
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .filter_map(std::sync::Weak::upgrade)
        .collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "2" || v == "1") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// Original subtraction, retained for small batches and degenerate spans.
fn snapshot_parts_pairwise(
    range: (usize, usize),
    pending: &[(usize, usize)],
    inside: impl Fn((usize, usize)) -> (usize, usize),
) -> Vec<(usize, usize)> {
    let mut parts = vec![range];
    for &span in pending {
        let (a, e) = inside(span);
        let mut rest = Vec::with_capacity(parts.len() + 1);
        for (from, to) in parts {
            if e <= from || a >= to {
                rest.push((from, to));
                continue;
            }
            if from < a {
                rest.push((from, a));
            }
            if e < to {
                rest.push((e, to));
            }
        }
        parts = rest;
        if parts.is_empty() {
            break;
        }
    }
    parts
}

/// Compute the uncovered snapshot intervals without repeatedly rebuilding
/// the remaining ranges. Keep the exact old boundaries for empty spans,
/// which can split an interval despite containing no bytes.
fn snapshot_parts(
    range: (usize, usize),
    pending: &[(usize, usize)],
    inside: impl Fn((usize, usize)) -> (usize, usize),
) -> Vec<(usize, usize)> {
    let (from, to) = range;
    if pending.len() < 32 || from >= to {
        return snapshot_parts_pairwise(range, pending, inside);
    }
    let mut skip = Vec::new();
    for &span in pending {
        let (a, b) = inside(span);
        if b <= from || a >= to {
            continue;
        }
        if a >= b {
            return snapshot_parts_pairwise(range, pending, inside);
        }
        if a <= from && b >= to {
            return Vec::new();
        }
        skip.push((a, b));
    }
    outside(from, to, skip)
}

#[cfg(test)]
mod snapshot_sweep_tests {
    use super::{snapshot_parts, snapshot_parts_pairwise};

    #[test]
    fn snapshot_sweep_matches_pairwise() {
        let mut seed = 123456789u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as usize
        };
        for count in [0, 1, 31, 32, 33, 128, 1024, 2800] {
            for _ in 0..32 {
                let pending: Vec<_> = (0..count).map(|_| {
                    let a = next() % 32768;
                    (a, a + 1 + next() % 256)
                }).collect();
                let inside = |(a, b): (usize, usize)| (a.clamp(32, 32700), b.clamp(32, 32700));
                let a = next() % 16000;
                let b = a + 1 + next() % 16000;
                let range = inside((a, b));
                assert_eq!(snapshot_parts(range, &pending, inside),
                    snapshot_parts_pairwise(range, &pending, inside));
            }
        }
        let identity = |r| r;
        let mut pending: Vec<_> = (0..2800).map(|i| (i * 8 + 2, i * 8 + 4)).collect();
        for range in [(0, 22400), (8, 16), (9, 9), (50000, 60000)] {
            assert_eq!(snapshot_parts(range, &pending, identity),
                snapshot_parts_pairwise(range, &pending, identity));
        }
        pending.push((5, 5));
        assert_eq!(snapshot_parts((0, 22400), &pending, identity),
            snapshot_parts_pairwise((0, 22400), &pending, identity));
        pending.push((0, 22400));
        assert!(snapshot_parts((0, 22400), &pending, identity).is_empty());
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// What [`Shadow::unlike_beside_shader_writes`] found: the first byte (from
/// the range's start) of the title's that is not in the copy, how many such
/// bytes there are, and how many bytes were left out as the card's.
#[cfg(any(test, feature = "diagnostics"))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Unlike {
    pub(crate) first: Option<usize>,
    pub(crate) missing: usize,
    pub(crate) card: usize,
}

/// `title` against `copy`, byte by byte. In `busy` (offsets: ranges shaders
/// of flights may be writing) a byte is the card's where it differs from the
/// copy's snapshot (`held`: offsets and the snapshot's bytes there), or where
/// no snapshot says; any other byte unlike title memory is missing from the
/// copy.
#[cfg(any(test, feature = "diagnostics"))]
fn unlike_beside(title: &[u8], copy: &[u8], busy: &[(usize, usize)], held: &[(usize, usize, &[u8])]) -> Unlike {
    let mut out = Unlike::default();
    for (i, (&t, &c)) in title.iter().zip(copy).enumerate() {
        let in_busy = busy.iter().any(|&(a, e)| a <= i && i < e);
        if in_busy {
            let mut known = false;
            let mut card = false;
            for &(a, e, snap) in held {
                if a <= i && i < e {
                    known = true;
                    card |= snap[i - a] != c;
                }
            }
            if card || !known {
                out.card += usize::from(card || t != c);
                continue;
            }
        }
        if t != c {
            out.first.get_or_insert(i);
            out.missing += 1;
        }
    }
    out
}

#[cfg(test)]
mod unlike_tests {
    use super::{Unlike, unlike_beside};

    /// Where shaders may be writing, a byte the card changed since the
    /// snapshot is the card's; one it did not change and the title did is
    /// missing from the copy, as anywhere else.
    #[test]
    fn title_bytes_missing_under_declared_writes_are_told_from_the_cards() {
        let snap = [1u8; 8];
        // Declared: 2..8. The card wrote 3; the title wrote 5 and 0, and
        // the copy has neither.
        let mut copy = [1u8; 8];
        copy[3] = 9;
        let mut title = [1u8; 8];
        title[3] = 1;
        title[5] = 7;
        title[0] = 4;
        let u = unlike_beside(&title, &copy, &[(2, 8)], &[(2, 8, &snap[2..8])]);
        assert_eq!(u, Unlike { first: Some(0), missing: 2, card: 1 });
        // No snapshot to say: the declared bytes are left out.
        let u = unlike_beside(&title, &copy, &[(2, 8)], &[]);
        assert_eq!(u, Unlike { first: Some(0), missing: 1, card: 2 });
        // Nothing declared: every byte is compared.
        assert_eq!(unlike_beside(&title, &copy, &[], &[]), Unlike { first: Some(0), missing: 3, card: 0 });
        assert_eq!(unlike_beside(&copy, &copy, &[], &[]), Unlike::default());
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

/// Drops idle CPU snapshot buffers under memory/commit pressure
/// (`crate::commit::valve`).
pub(crate) fn trim_snapshot_pool() {
    let gone = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *pool)
    };
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Diagnostics, since the last frame line: of the refreshes of copies that
/// ask what was written ([`Shadow::update_free`]), on all threads, the
/// nanoseconds of the asking (`crate::watch::writes`: the journal, the
/// runtime's table, the guards, the kernel), the nanoseconds of taking the
/// pages found stale, and how many askings.
#[cfg(feature = "diagnostics")]
static UPDATE_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`UPDATE_NS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn update_split() -> [u64; 3] {
    std::array::from_fn(|i| UPDATE_NS[i].swap(0, Ordering::Relaxed))
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) const fn wide_back() -> bool {
    true
}

pub(crate) type Job = Box<dyn FnOnce() + Send>;

/// Atomic completion latch for a [`wide_spawn`] batch: workers decrement `rem`
/// lock-free and only acquire `lock` to signal `done` on the final job.
struct Latch {
    rem: std::sync::atomic::AtomicUsize,
    lock: Mutex<()>,
    done: std::sync::Condvar,
}

impl Latch {
    fn new(count: usize) -> Self {
        Self {
            rem: std::sync::atomic::AtomicUsize::new(count),
            lock: Mutex::new(()),
            done: std::sync::Condvar::new(),
        }
    }

    fn complete(&self) {
        if self.rem.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.done.notify_all();
        }
    }

    fn wait(&self) {
        spin(|| self.rem.load(Ordering::Acquire) == 0);
        if self.rem.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.rem.load(Ordering::Acquire) > 0 {
            g = self.done.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<(Job, Arc<Latch>)>>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if most == 0 {
        return;
    }
    // At most a few spin at once (`VICTORY_WIDE_SPINNERS`, 2): they take the
    // next job at once and the others are woken behind them. All six spun
    // up to `most` after every round, some 95 times a frame: a profile while
    // driving had the helpers at a third of the translating threads' CPU,
    // on the fast cores the submitting thread runs on.
    static SPINNING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static SPINNERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let spinners = *SPINNERS.get_or_init(|| std::env::var("VICTORY_WIDE_SPINNERS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2));
    if SPINNING.fetch_add(1, Ordering::AcqRel) >= spinners {
        SPINNING.fetch_sub(1, Ordering::AcqRel);
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..64 {
            std::hint::spin_loop();
        }
    }
    SPINNING.fetch_sub(1, Ordering::AcqRel);
}

/// How many threads are kept for [`wide`]: a quarter of the logical
/// processors, 2 to 6 (6 on a 16-core part with SMT), or
/// `VICTORY_WIDE_THREADS=<n>` (1 to 31). They are shared by a submission's
/// refreshes, the plan made beside it, the snapshots and the compares after
/// the card, and are kept on the fast cores with the submitting thread.
fn wide_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        wide_threads_for(
            std::env::var("VICTORY_WIDE_THREADS").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

/// [`wide_threads`], for the frame lines.
#[cfg(feature = "diagnostics")]
pub(crate) fn kept_threads() -> usize {
    wide_threads()
}

fn wide_threads_for(setting: Option<&str>, logical: Option<usize>) -> usize {
    match setting.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0) {
        Some(n) => n.min(31),
        None => logical.map_or(4, |n| n / 4).clamp(2, 8),
    }
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let workers = WORKERS.get().expect("made above");
                loop {
                    let (job, latch) = {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(item) = jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break item;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                    latch.complete();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let _wide = crate::timeline::span("work spread over threads");
    wide_spawn(jobs).wait();
}

/// Jobs handed to the kept threads ([`wide_spawn`]) and not waited for
/// yet; waited for when dropped.
pub(crate) struct Spawned {
    left: Option<Arc<Latch>>,
}

/// Hands `jobs` to the kept threads and returns at once. [`Spawned::wait`]
/// (or its drop) does what is still queued on the waiting thread, then waits
/// for the rest: what the jobs borrow must outlive that.
pub(crate) fn wide_spawn(jobs: Vec<Job>) -> Spawned {
    let count = jobs.len();
    if count == 0 {
        return Spawned { left: None };
    }
    let workers = workers();
    let left = Arc::new(Latch::new(count));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back((job, left.clone()));
        }
    }
    if count >= wide_threads() {
        workers.more.notify_all();
    } else {
        for _ in 0..count {
            workers.more.notify_one();
        }
    }
    Spawned { left: Some(left) }
}

impl Spawned {
    /// Takes jobs off the queue (these or others) until it is empty, then
    /// waits for those other threads are doing.
    pub(crate) fn wait(mut self) {
        self.finish();
    }

    fn finish(&mut self) {
        let Some(left) = self.left.take() else {
            return;
        };
        let workers = workers();
        loop {
            let item = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            match item {
                Some((job, latch)) => {
                    workers.there.fetch_sub(1, Ordering::AcqRel);
                    job();
                    latch.complete();
                }
                None => break,
            }
        }
        left.wait();
    }
}

impl Drop for Spawned {
    fn drop(&mut self) {
        self.finish();
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

thread_local! {
    /// True while this thread is executing inside a [`wide_each`] worker job,
    /// used by [`Shadow::take_all`] to avoid nesting `wide_each` onto an
    /// already-saturated worker pool.
    static IN_WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct WideScope(bool);

impl WideScope {
    fn enter() -> Self {
        let prev = IN_WIDE.with(|f| f.replace(true));
        WideScope(prev)
    }
}

impl Drop for WideScope {
    fn drop(&mut self) {
        IN_WIDE.with(|f| f.set(self.0));
    }
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, using guided chunking: stride 1 for the first `threads * 2`
/// items (preserving optimal load balance for `longest_first` refreshes) and
/// adaptive chunks up to 32 for large uniform batches (eliminating atomic
/// cache-line bouncing on `wide_fills` and large refresh sets).
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    if n == 0 {
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    let head = threads * 2;
    let chunked = n > threads * 4;
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                let _in_wide = WideScope::enter();
                loop {
                    let cur = next.load(Ordering::Relaxed);
                    if cur >= n {
                        break;
                    }
                    let stride = if !chunked || cur < head {
                        1
                    } else {
                        ((n - cur) / (threads * 4)).clamp(1, 32)
                    };
                    let start = next.fetch_add(stride, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + stride).min(n);
                    for i in start..end {
                        work(i);
                    }
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    // Pieces small enough for every thread to have some: a submission's
    // snapshots are under a megabyte most of the time, one piece of
    // [`WIDE_JOB`] that the submitting thread copied alone (1.4 ms a frame,
    // 15 MB, run 102650). `VICTORY_SNAP_PIECES=0`: pieces of [`WIDE_JOB`].
    let piece = {
        let bytes: usize = snaps.iter().map(|s| s.2).sum();
        bytes.div_ceil(wide_threads() + 1).next_multiple_of(PIECE).clamp(PIECE, WIDE_JOB)
    };
    wide(copy_jobs_of(snaps, piece));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    copy_jobs_of(copies, WIDE_JOB)
}

/// [`copy_jobs`], pieces of about `piece` bytes.
fn copy_jobs_of(copies: Vec<(usize, usize, usize)>, piece: usize) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (piece - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= piece {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies; and the bytes and
/// ranges of each of the last two that `crate::finals` proved final and so
/// were not compared ([`skip_final_compare`]).
static BACK_CLASS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// Whether a shader-declared range whose title memory [`crate::finals`]
/// proves final is left out of the CPU's search for what the card wrote:
/// no shader write can land in it, so the compare would find nothing and
/// only costs the snapshot taken for it and the search of the batch. On by
/// default; `VICTORY_SKIP_FINAL_COMPARE=0` compares every range, as before.
/// Logged once, when on.
pub(crate) fn skip_final_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SKIP_FINAL_COMPARE").is_none_or(|v| v != "0");
        if on {
            tracing::info!(
                "shader-written ranges `finals` proves final are not compared on the CPU (VICTORY_SKIP_FINAL_COMPARE=0 disables)"
            );
        }
        on
    })
}

/// What [`compare_plan`] leaves of a batch of shader-declared ranges.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ComparePlan {
    /// The ranges (absolute title addresses) the CPU must still compare.
    pub(crate) compare: Vec<(usize, usize)>,
    /// The ranges [`crate::finals::whole`] proved final, left out.
    pub(crate) skipped: Vec<(usize, usize)>,
}

impl ComparePlan {
    /// Bytes to compare.
    #[cfg(test)]
    pub(crate) fn compared_bytes(&self) -> u64 {
        self.compare.iter().map(|&(from, to)| (to - from) as u64).sum()
    }

    /// Bytes left out because they are final.
    #[cfg(test)]
    pub(crate) fn skipped_bytes(&self) -> u64 {
        self.skipped.iter().map(|&(from, to)| (to - from) as u64).sum()
    }
}

/// Splits `ranges` (absolute title addresses, in order) into those the CPU
/// must compare and those `whole` proves final without a gap. `skip` false
/// keeps every range, as before ([`skip_final_compare`] off). A range with
/// a gap between final ranges is compared whole: the compare is kept for
/// everything `finals` does not cover. Pure, for the tests; the callers
/// pass [`crate::finals::whole`].
pub(crate) fn compare_plan(
    ranges: Vec<(usize, usize)>,
    skip: bool,
    whole: impl Fn(usize, usize) -> bool,
) -> ComparePlan {
    let mut plan = ComparePlan::default();
    for (from, to) in ranges {
        if from >= to {
            continue;
        }
        if skip && whole(from, to - from) {
            plan.skipped.push((from, to));
        } else {
            plan.compare.push((from, to));
        }
    }
    plan
}

/// Since the last frame-rate line, what refreshes copied ([`Shadow::update`]),
/// bytes and microseconds (the threads' sum) of each kind: copies in the
/// card's memory (their CPU side), title buffers' copies in the PC's
/// memory, windows outside buffers; then of the last two those that could
/// be title memory in place instead (`VICTORY_INPLACE`): never given to
/// shaders to write, not view memory. Then (`crate::inplace`'s told
/// writes) the declared ranges of title memory in place whose pages were
/// noted written at landing, bytes and ranges.
static KINDS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Title memory in place that shaders wrote (`crate::inplace`, told
/// writes): `[at, at + len)` of each was noted written once the card had
/// run them, so that other copies of it and textures in it take it again.
pub(crate) fn in_place_written(spans: &[(usize, usize)]) {
    let spans: Vec<(usize, usize)> = spans.iter().copied().filter(|s| s.1 > 0).collect();
    if spans.is_empty() {
        return;
    }
    let pages: Vec<usize> = {
        let mut pages: Vec<usize> = spans.iter().flat_map(|&(at, len)| at / 4096..(at + len).div_ceil(4096)).collect();
        pages.sort_unstable();
        pages.dedup();
        pages
    };
    crate::watch::landed_beside(&pages, &spans);
    KINDS[8].fetch_add(spans.iter().map(|s| s.1 as u64).sum(), Ordering::Relaxed);
    KINDS[9].fetch_add(spans.len() as u64, Ordering::Relaxed);
}

/// For the frame-rate line: what refreshes copied, by kind, and what of it
/// could be in place (per frame); and how many refreshes that copied
/// nothing were said so quickly (`crate::watch::nothing_new_quick`).
pub(crate) fn kinds_line(frames: f64) {
    let k: Vec<f64> = KINDS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let (quick, walked) = crate::watch::quick_counts();
    let soft = crate::watch::soft_known_counts().map(|n| n as f64 / frames);
    let mb = |v: f64| v / (1 << 20) as f64;
    let ms = |v: f64| v / 1000.0;
    tracing::info!(
        "copies by kind per frame (threads' sum): in the card's memory {:.1} MB {:.2} ms, title buffers in the PC's memory {:.1} MB \
         {:.2} ms, windows outside buffers {:.1} MB {:.2} ms; of the last two {:.1} MB {:.2} ms could be in place (never written by \
         shaders, not view memory: VICTORY_INPLACE={}); title memory in place written by shaders, noted at landing: {:.1} MB in {:.1} \
         ranges; refreshes found to copy nothing: {:.0} said at once, {:.0} walked page by page (VICTORY_QUICK_CLEAN); of ranges the runtime's          table shows in part, {:.0} known by their bits (VICTORY_SOFT_KNOWN) and {:.0} asked about: {:.0} too long, {:.0} with a table \
         page not settled, {:.0} with another block not known by its bit, {:.0} noted after, {:.0} stamped after",
        mb(k[0]),
        ms(k[1]),
        mb(k[2]),
        ms(k[3]),
        mb(k[4]),
        ms(k[5]),
        mb(k[6]),
        ms(k[7]),
        crate::inplace::level(),
        mb(k[8]),
        k[9],
        quick as f64 / frames,
        walked as f64 / frames,
        soft[0],
        soft[1..].iter().sum::<f64>(),
        soft[1],
        soft[2],
        soft[3],
        soft[4],
        soft[5],
    );
}

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    let skip = skip_final_compare();
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted, {:.1} MB in {:.0} ranges skipped as final), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB \
         snapshotted, {:.1} MB in {:.0} ranges skipped as final), of them {:.1} MB in copies of 1 MiB or more \
         (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there; VICTORY_SKIP_FINAL_COMPARE={})",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[7]),
        c[8],
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[9]),
        c[10],
        mb(c[4]),
        if skip { "on" } else { "off" },
    );
}

#[cfg(test)]
mod compare_plan_tests {
    use super::{ComparePlan, compare_plan};

    /// Whether `ranges` (sorted, disjoint) cover `[from, to)` with no gap:
    /// the model of [`crate::finals::whole`] the tests below use.
    fn covered(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
        let mut at = from;
        for &(start, end) in ranges {
            if end <= at {
                continue;
            }
            if start > at {
                return false;
            }
            at = at.max(end);
            if at >= to {
                return true;
            }
        }
        at >= to
    }

    fn plan(ranges: Vec<(usize, usize)>, finals: &[(usize, usize)], skip: bool) -> ComparePlan {
        // (`whole` is asked with a length, as [`crate::finals::whole`] is.)
        compare_plan(ranges, skip, |from, len| covered(finals, from, from + len))
    }

    /// A range one or more final ranges cover whole is skipped: no shader
    /// write can land in it, so the compare would find nothing.
    #[test]
    fn a_range_covered_whole_by_final_ranges_is_skipped() {
        let finals = [(0x1000, 0x2000), (0x2000, 0x3000)];
        let got = plan(vec![(0x1000, 0x3000)], &finals, true);
        assert!(got.compare.is_empty());
        assert_eq!(got.skipped, [(0x1000, 0x3000)]);
        assert_eq!(got.skipped_bytes(), 0x2000);
        assert_eq!(got.compared_bytes(), 0);
    }

    /// A range with a gap between the final ranges is compared whole: the
    /// compare is kept for everything `finals` does not cover.
    #[test]
    fn a_range_with_a_gap_is_compared() {
        let finals = [(0x1000, 0x2000), (0x2400, 0x3000)];
        let got = plan(vec![(0x1000, 0x3000)], &finals, true);
        assert_eq!(got.compare, [(0x1000, 0x3000)]);
        assert!(got.skipped.is_empty());
    }

    /// A batch that is part final and part open compares only the open
    /// ranges, and skips the final ones.
    #[test]
    fn a_mixed_batch_compares_only_what_is_not_final() {
        let finals = [(0x4000, 0x5000), (0x8000, 0x9000)];
        let batch = vec![(0x1000, 0x2000), (0x4000, 0x5000), (0x8000, 0x9800), (0x9000, 0xa000)];
        let got = plan(batch, &finals, true);
        // (The third range starts final but ends in a gap: compared whole.)
        assert_eq!(got.compare, [(0x1000, 0x2000), (0x8000, 0x9800), (0x9000, 0xa000)]);
        assert_eq!(got.skipped, [(0x4000, 0x5000)]);
    }

    /// The plan's counters are the batch's: nothing is lost or counted
    /// twice, in bytes and in ranges.
    #[test]
    fn the_counters_add_up_to_the_batch() {
        let finals = [(0x4000, 0x5000), (0x8000, 0x9000), (0x9000, 0x9800)];
        let batch = vec![(0x1000, 0x2000), (0x3000, 0x4000), (0x4000, 0x5000), (0x8000, 0x9800), (0xa000, 0xb000)];
        let total_bytes: u64 = batch.iter().map(|&(from, to)| (to - from) as u64).sum();
        let got = plan(batch.clone(), &finals, true);
        assert_eq!(got.compared_bytes() + got.skipped_bytes(), total_bytes);
        assert_eq!(got.compare.len() + got.skipped.len(), batch.len());
        // Every byte is in exactly one of the two, and in its own range.
        let mut seen: Vec<(usize, usize)> = got.compare.iter().chain(&got.skipped).copied().collect();
        seen.sort_unstable();
        let mut want = batch.clone();
        want.sort_unstable();
        assert_eq!(seen, want);
    }

    /// A landing note — what ends a final range when the card's bytes are
    /// put into title memory (`watch::landing` -> `watch::writing` ->
    /// `finals::written`) — takes the range out of the covered set, so it
    /// is compared again.
    #[test]
    fn a_landing_note_forces_the_comparison_of_that_range() {
        let mut finals = vec![(0x1000, 0x3000)];
        let got = plan(vec![(0x1000, 0x3000)], &finals, true);
        assert!(got.compare.is_empty());
        // The card's bytes landed in it: the final range is ended.
        finals.clear();
        let got = plan(vec![(0x1000, 0x3000)], &finals, true);
        assert_eq!(got.compare, [(0x1000, 0x3000)]);
        assert!(got.skipped.is_empty());
    }

    /// With the switch off nothing is skipped, as before.
    #[test]
    fn with_the_switch_off_every_range_is_compared() {
        let finals = [(0x1000, 0x3000)];
        let got = plan(vec![(0x1000, 0x3000)], &finals, false);
        assert_eq!(got.compare, [(0x1000, 0x3000)]);
        assert!(got.skipped.is_empty());
        assert_eq!(got.skipped_bytes(), 0);
    }

    /// Empty and inverted ranges are not a compare at all.
    #[test]
    fn empty_ranges_are_left_out() {
        let got = plan(vec![(0x1000, 0x1000), (0x2000, 0x1000), (0x3000, 0x3100)], &[], true);
        assert_eq!(got.compare, [(0x3000, 0x3100)]);
        assert!(got.skipped.is_empty());
    }
}

#[cfg(test)]
mod skip_compare_tests {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    /// The copy's own check: a whole range `finals` covers is skipped, one
    /// with a gap is not, the switch off compares it, and a landing note —
    /// what ends a final range when the card's bytes are put into title
    /// memory (`watch::landing` -> `watch::writing` -> `finals::written`)
    /// — makes it compared again.
    #[test]
    fn a_range_is_skipped_exactly_while_finals_covers_it() {
        // SAFETY: a fresh allocation of four pages, ours alone.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 4 * 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!at.is_null(), "pages for the test");
        let region = at as usize;
        let copy = super::Shadow::unbacked(region as u64, at, 4 * 0x1000, false);
        let len = 0x2000usize;

        // Nothing is final yet: the compare is kept.
        assert!(!copy.compare_skippable(region, len, true));

        crate::finals::make(crate::finals::Class::WcHeap, region, region + len, region);
        assert!(copy.compare_skippable(region, len, true));
        // A part of it, and a range past it with a gap.
        assert!(copy.compare_skippable(region + 0x100, 0x100, true));
        assert!(!copy.compare_skippable(region, len + 0x100, true));
        // The switch off keeps every range compared.
        assert!(!copy.compare_skippable(region, len, false));

        // The card's bytes landed in it: the landing note ends the final
        // range, so the range is compared again.
        crate::watch::landing(region + 0x800, 0x100);
        assert!(!copy.compare_skippable(region, len, true));

        // SAFETY: the allocation above, released once.
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
    }
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, copy_jobs_of, find_pieces, wide, wide_threads_for};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A quarter of the processors, 2 to 8, unless `VICTORY_WIDE_THREADS`
    /// gives a number (at most 31; 0 and words are ignored).
    #[test]
    fn helpers_are_a_quarter_of_the_processors_or_as_asked() {
        assert_eq!(wide_threads_for(None, Some(32)), 8);
        assert_eq!(wide_threads_for(None, Some(16)), 4);
        assert_eq!(wide_threads_for(None, Some(4)), 2);
        assert_eq!(wide_threads_for(None, None), 4);
        assert_eq!(wide_threads_for(Some("12"), Some(32)), 12);
        assert_eq!(wide_threads_for(Some(" 10 "), Some(32)), 10);
        assert_eq!(wide_threads_for(Some("64"), Some(32)), 31);
        assert_eq!(wide_threads_for(Some("0"), Some(32)), 8);
        assert_eq!(wide_threads_for(Some("many"), Some(32)), 8);
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies.clone());
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
        // In small pieces too, handed off and waited for later.
        dst.iter_mut().for_each(|b| *b = 0);
        let jobs = copy_jobs_of(copies, PIECE);
        assert!(jobs.len() >= len / PIECE);
        super::wide_spawn(jobs).wait();
        assert!(src == dst);
    }

    /// Jobs handed off run once each, and their drop waits for them.
    #[test]
    fn spawned_jobs_are_waited_for_when_dropped() {
        let ran = Arc::new(AtomicUsize::new(0));
        let jobs: Vec<Job> = (0..50)
            .map(|_| {
                let ran = ran.clone();
                Box::new(move || {
                    std::thread::sleep(std::time::Duration::from_micros(200));
                    ran.fetch_add(1, Ordering::Relaxed);
                }) as Job
            })
            .collect();
        drop(super::wide_spawn(jobs));
        assert_eq!(ran.load(Ordering::Relaxed), 50);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// Since the last frame-rate line, where [`Shadow::merge_under_writes`]'s
/// time went, in ns: 0 asking which pages were written, 1 finding the
/// stale ones, 2 waiting for the locks, 3 the pages compared (the wall
/// time), 4 noting the runs; summed over threads: 5 reading title memory,
/// 6 comparing and putting in. Then 7 (unused), 8 stale pages, 9 calls.
pub(crate) static UNDER_NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn under_ns(i: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    UNDER_NS[i].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

/// [`UNDER_NS`], taken.
pub(crate) fn under_stats() -> [u64; 10] {
    std::array::from_fn(|i| UNDER_NS[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Adds the time since it was made to [`UNDER_NS`]`[6]` when dropped.
struct Compared(std::time::Instant);

impl Drop for Compared {
    fn drop(&mut self) {
        under_ns(6, self.0);
    }
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// The mode [`copy_filter`] takes from `VICTORY_COPY_FILTER`'s value: 0 off,
/// 1 on, 2 on with every skipped block read back and verified. Opt-in: unset,
/// or any value but `1` and `check`, is off (the switch was on by default in
/// the first submission of it, PR #108).
fn copy_filter_mode(value: Option<&str>) -> u8 {
    match value {
        Some("1") => 1,
        Some("check") => 2,
        _ => 0,
    }
}

/// Whether a single-sided copy into a copy in the PC's memory skips 256-byte
/// blocks whose contents match what was last copied there (off by default;
/// `VICTORY_COPY_FILTER=1`: on; `check`: read back and verify every skipped
/// block). Ported from MiniVI's `VICTORY_COPY_FILTER` (`crates/victory-gpu/src/shadow.rs`,
/// commit `4f09e058`, adapted from `ReZOnGithub/VIctory-lap` `0388407`, GPL-3.0).
/// 0: off, 1: on, 2: check.
fn copy_filter() -> u8 {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = crate::ab::pick("VICTORY_COPY_FILTER") {
        return u8::from(on && crate::copystat::mode() == 0);
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_COPY_FILTER").ok();
        let mode = copy_filter_mode(raw.as_deref());
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            // The copies of `crate::copystat` are not copies: the filter would
            // hide bytes it has to account for.
            if mode != 0 && crate::copystat::mode() != 0 {
                return 0;
            }
        }
        mode
    })
}

/// Bytes [`Shadow::copy_filtered`] inspected, skipped as unchanged, written,
/// and (with `check`) skipped erroneously; reset on each telemetry line.
static FILTER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The bytes of a copy that [`Shadow::copy_filtered`] skips or writes as one.
const BLOCK: usize = 256;

#[cfg(test)]
thread_local! {
    /// [`block_hash`] calls on this thread: the single-pass test counts them
    /// (a filtered pass must hash each block once).
    static HASH_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Fast 64-bit hash over a block of up to 256 bytes (8-byte chunks + tail bytes).
fn block_hash(bytes: &[u8]) -> u64 {
    #[cfg(test)]
    HASH_CALLS.with(|calls| calls.set(calls.get() + 1));
    const K: [u64; 4] = [
        0x9e37_79b9_7f4a_7c15,
        0xc2b2_ae3d_27d4_eb4f,
        0x1656_67b1_9e37_79f9,
        0x27d4_eb2f_1656_67c5,
    ];
    let mut lanes = [
        0x243f_6a88_85a3_08d3u64,
        0x1319_8a2e_0370_7344,
        0xa409_3822_299f_31d0,
        0x082e_fa98_ec4e_6c89,
    ];
    let (words, rest) = bytes.as_chunks::<8>();
    for four in words.chunks(4) {
        for (lane, word) in four.iter().enumerate() {
            lanes[lane] = (lanes[lane] ^ u64::from_le_bytes(*word)).wrapping_mul(K[lane]).rotate_left(29);
        }
    }
    let mut h = lanes[0] ^ lanes[1].rotate_left(17) ^ lanes[2].rotate_left(31) ^ lanes[3].rotate_left(47);
    for &b in rest {
        h = (h ^ u64::from(b)).wrapping_mul(K[0]);
    }
    h = (h ^ bytes.len() as u64).wrapping_mul(K[1]);
    h ^ (h >> 32)
}

/// The key a copy's epoch makes for [`filter_hash`]: a block's record must not
/// keep matching after the epoch moved (another path wrote the copy).
fn filter_epoch_key(epoch: u64) -> u64 {
    epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// The filter's record of `bytes` as a 256-byte block, keyed with the copy's
/// epoch: never 0, which means unknown.
fn filter_hash(bytes: &[u8], epoch_key: u64) -> u64 {
    (block_hash(bytes) ^ epoch_key) | 1
}

/// Whether [`Shadow::copy_filtered`] may skip a stretch of `bytes` of title
/// memory: only a whole 256-byte block (`whole`) whose record `cached` is the
/// hash `now` the bytes have (computed once, by the caller, and passed here:
/// hashing the block twice was one of PR #108's bugs).
fn filter_skips(whole: bool, cached: u64, now: u64) -> bool {
    whole && cached == now
}

/// What [`Shadow::copy_filtered`] records for a block it wrote: `hash`, if the
/// copy's epoch is still the one the pass began with (`raw_epoch`), or 0
/// (unknown) if it moved meanwhile, since then another path wrote the copy
/// and a record would name bytes the copy no longer holds; 0 for a
/// part-block too.
fn filter_record(whole: bool, raw_epoch: u64, epoch_now: u64, hash: u64) -> u64 {
    if whole && epoch_now == raw_epoch { hash } else { 0 }
}

/// Mark [`Shadow::changed`]'s range `[from, to)` written, joined with the run
/// before it where they touch: what a filtered copy actually wrote.
fn push_written(runs: &mut Vec<(usize, usize)>, from: usize, to: usize) {
    if from >= to {
        return;
    }
    match runs.last_mut() {
        Some((_, end)) if *end == from => *end = to,
        _ => runs.push((from, to)),
    }
}

/// For the frame line: what [`copy_filter`] skipped and wrote per frame.
pub(crate) fn filter_line(frames: f64) -> Option<String> {
    let f = [0, 1, 2, 3].map(|i| FILTER[i].swap(0, Ordering::Relaxed) as f64 / frames);
    (f[0] > 0.0).then(|| {
        format!(
            "copies from title memory into copies in the PC's memory, per frame (VICTORY_COPY_FILTER): {:.1} MB inspected, \
             {:.1} MB skipped unchanged, {:.1} MB written; check mismatches: {:.0} bytes",
            f[0] / 1e6,
            f[1] / 1e6,
            f[2] / 1e6,
            f[3]
        )
    })
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) const fn exact_back() -> bool {
    true
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether [`Shadow::merge_under_writes`] puts the title's bytes into the
/// CPU's side of a copy in the card's memory as it compares, a block of 32
/// bytes where one of its words differs (`VICTORY_UNDER_FUSED=0`: the runs
/// are found first and copied one by one afterwards, as before). The same
/// bytes end up there: the words of a block that do not differ are equal.
/// In session play-1125-1724 a frame had 190,000 runs in 400 pages, each
/// a copy of a few bytes of its own.
fn under_fused() -> bool {
    crate::toggled!("VICTORY_UNDER_FUSED")
}

/// [`word_runs`], and every 32-byte block of `held` in which a word differs
/// takes `title`'s bytes (the words of the tail that differ, one by one):
/// `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2(title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2(title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            let at = i + 32 * k;
            // SAFETY: inside both slices (`i + 256 <= n`).
            unsafe {
                let now = _mm256_loadu_si256(title.as_ptr().add(at).cast());
                let old = _mm256_loadu_si256(held.as_ptr().add(at).cast());
                let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
                if block != 0 {
                    _mm256_storeu_si256(held.as_mut_ptr().add(at).cast(), now);
                }
                differ |= u64::from(block) << (8 * k);
            }
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    let _write_guard = crate::watch::our_write_guard(at, title.len());
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

#[cfg(test)]
mod merge_tests {
    use super::{PAGE, PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs, word_runs_put};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        let _one = crate::watch::one_test_at_a_time();
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    #[test]
    fn word_runs_put_finds_the_word_runs_and_puts_the_title_in() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..300 {
            let n = [PAGE, 4096, 256, 260, 4, 0, 1000][round % 7];
            let held: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut title = held.clone();
            // Sparse words, dense stretches, single bytes of words.
            let changes = (next() % 600) as usize;
            for _ in 0..changes.min(n) {
                let at = (next() as usize) % n.max(1);
                let len = [1, 3, 4, 40, 300][(next() % 5) as usize].min(n - at);
                for b in &mut title[at..at + len] {
                    *b = b.wrapping_add(1 + (next() % 255) as u8);
                }
            }
            let want = word_runs(0, &title, &held);
            let mut merged = held.clone();
            let runs = word_runs_put(0, &title, &mut merged);
            assert_eq!(runs, want, "round {round}");
            assert_eq!(merged, title, "round {round}");
            // At most this many runs of more than 256 bytes (the page's
            // copies of their own, `merge_page_under_writes`).
            assert!(runs.iter().filter(|r| r.1 > 256).count() <= n / 260 + 1, "round {round}");
        }
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            let mapped_len = if self.shared_cap > 0 { self.shared_cap } else { self.len };
            WINDOW_MAPPED_BYTES.fetch_sub(mapped_len, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get().is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
            if self.shared_cap > 0
                && self.gpu != 0
                && crate::host::references(&card.staging) == 1
            {
                if self.from_exact {
                    give_exact_buffer(card.staging.clone(), self.data, self.shared_cap);
                } else {
                    crate::host::give_shared_buffer(card.staging.clone(), self.data, self.shared_cap);
                }
            }
            if card.reusable_vram
                && card.offset == 0
                && self.gpu != 0
                && crate::host::references(&self.buffer) == 1
            {
                give_card_uav_buffer(self.buffer.clone(), card.size);
            }
        } else if self.shared_cap > 0
            && self.gpu != 0
            && crate::host::references(&self.buffer) == 1
        {
            if self.mapped {
                give_mapped_card_buffer(self.buffer.clone(), self.data, self.shared_cap);
            } else if self.from_exact {
                give_exact_buffer(self.buffer.clone(), self.data, self.shared_cap);
            } else {
                crate::host::give_shared_buffer(self.buffer.clone(), self.data, self.shared_cap);
            }
        }
    }
}

/// Whether shader writes into large write-combined copies in card memory stay
/// on the card instead of being compared, fetched, and merged back into title
/// memory (`VICTORY_WC_NO_BACK=1`; off by default, enabled under `-Nvidia`).
fn wc_no_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

/// Minimum size (in bytes) of a write-combined card copy whose shader writes
/// stay on the card (`VICTORY_WC_NO_BACK_MIN_KB`, default `0`; `-Nvidia` sets
/// `1024` KiB so small readbacks such as exposure still come back).
fn wc_no_back_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1024)
    })
}

fn wc_no_back_applies(enabled: bool, has_card: bool, len: u64, min_bytes: u64) -> bool {
    enabled && has_card && len >= min_bytes
}

/// Title memory the title asked for with read-only GPU page protection
/// (`PAGE_GRAPHICS_READONLY` / `PAGE_GRAPHICS_EXECUTE` /
/// `PAGE_GRAPHICS_EXECUTE_READ`, without `PAGE_GRAPHICS_READWRITE` or
/// `PAGE_GRAPHICS_EXECUTE_READWRITE`). Kept sorted and merged as disjoint
/// `[start, end)` intervals.
///
/// A title may place one large buffer across adjacent regions of different GPU
/// protections (such as the 32-bit graphics heap's CPU-written constant ring
/// with `PAGE_GRAPHICS_EXECUTE_READ` followed by GPU-written culling/indirect
/// pools with `PAGE_GRAPHICS_READWRITE`) and bind one raw UAV over the whole
/// buffer. Under `VICTORY_NVIDIA`, subtracting these GPU-read-only intervals
/// from shader UAV write declarations avoids false read-after-write waits on
/// CPU constant fills (`step="a fill of upload memory"`) and skips readback of
/// pages shaders cannot write.
static GPU_READONLY: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// Lowest start and highest end across [`GPU_READONLY`] (both `0` when empty),
/// for a lock-free fast path on hot shader write declarations.
static GPU_READONLY_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn update_gpu_ro_bounds(all: &[(u64, u64)]) {
    let (lo, hi) = match (all.first(), all.last()) {
        (Some(&(first, _)), Some(&(_, last))) => (first, last),
        _ => (0, 0),
    };
    GPU_READONLY_BOUNDS[0].store(lo, Ordering::Relaxed);
    GPU_READONLY_BOUNDS[1].store(hi, Ordering::Relaxed);
}

fn gpu_ro_skip_for(nvidia: bool, disabled: bool) -> bool {
    nvidia && !disabled
}

/// `VICTORY_GPU_RO_SKIP=1` forces it on (AMD included); `=0` turns it off;
/// unset: only in NVIDIA mode.
fn gpu_ro_skip_override() -> Option<bool> {
    match std::env::var("VICTORY_GPU_RO_SKIP").ok().as_deref().map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

/// Whether shader UAV write declarations exclude GPU-read-only sub-ranges.
fn gpu_ro_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        gpu_ro_skip_override()
            .unwrap_or_else(|| gpu_ro_skip_for(victory_shader::emit::nvidia_mode(), false))
    })
}

/// Records `[at, at + len)` as GPU-read-only title memory.
pub fn title_memory_gpu_readonly(at: usize, len: usize) {
    let Some(end) = (at as u64).checked_add(len as u64) else {
        return;
    };
    let start = at as u64;
    if len == 0 {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut merged = Vec::with_capacity(all.len() + 1);
    let mut inserted = false;
    let (mut cur_s, mut cur_e) = (start, end);
    for &(a, b) in all.iter() {
        if b < cur_s {
            merged.push((a, b));
        } else if a > cur_e {
            if !inserted {
                merged.push((cur_s, cur_e));
                inserted = true;
            }
            merged.push((a, b));
        } else {
            cur_s = cur_s.min(a);
            cur_e = cur_e.max(b);
        }
    }
    if !inserted {
        merged.push((cur_s, cur_e));
    }
    *all = merged;
    update_gpu_ro_bounds(&all);
    drop(all);
    if gpu_ro_skip() {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len = format_args!("{len:#x}"),
            "GPU-read-only title memory noted (VICTORY_GPU_RO_SKIP=1 forces it on; =0 disables)"
        );
    }
}

/// Removes `[at, at + len)` from GPU-read-only tracking (splitting any larger
/// interval that contains it).
pub fn title_memory_gpu_writable(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    if GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(all.len() + 1);
    for &(a, b) in all.iter() {
        if b <= start || a >= end {
            next.push((a, b));
        } else {
            if a < start {
                next.push((a, start));
            }
            if b > end {
                next.push((end, b));
            }
        }
    }
    *all = next;
    update_gpu_ro_bounds(&all);
}

/// Forgets GPU-read-only intervals in `[at, at + len)` when the title frees
/// memory (`len == 0`: forgets any interval starting at `at`).
pub(crate) fn gpu_readonly_freed(at: usize, len: usize) {
    let start = at as u64;
    if GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start {
        return;
    }
    if len != 0 {
        title_memory_gpu_writable(at, len);
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let before = all.len();
    all.retain(|&(a, _)| a != start);
    if all.len() != before {
        update_gpu_ro_bounds(&all);
    }
}

/// Subtracts sorted disjoint `ro` intervals from `[start, start + len)`.
/// Returns `None` when nothing overlaps, or `Some(remaining)` with the
/// writable sub-ranges.
fn writable_subranges_from(ro: &[(u64, u64)], start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.saturating_add(len);
    if len == 0 {
        return None;
    }
    let mut i = ro.partition_point(|&(_, b)| b <= start);
    if ro.get(i).is_none_or(|&(a, _)| a >= end) {
        return None;
    }
    let mut out = Vec::new();
    let mut cursor = start;
    while let Some(&(a, b)) = ro.get(i) {
        if a >= end {
            break;
        }
        if a > cursor {
            out.push((cursor, a));
        }
        cursor = cursor.max(b.min(end));
        if cursor >= end {
            break;
        }
        i += 1;
    }
    if cursor < end {
        out.push((cursor, end));
    }
    Some(out)
}

/// Subtracts tracked GPU-read-only regions from `[start, start + len)`.
/// Lock-free zero-allocation fast path when nothing overlaps.
fn writable_subranges(start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return None;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    writable_subranges_from(&all, start, len)
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes; and how often the caches of made views were begun anew for want
/// of memory ([`let_go_idle`]).
static LET_GO: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 4] {
    let asked: u64 = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .iter()
            .filter(|(key, s)| own_key(key, s))
            .map(|(_, s)| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked, LET_GO[2].load(Ordering::Relaxed)]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    // Each window once, under its own key; held when more than its keys
    // hold it (`window_reuse`).
    for (_, s) in loose.iter().filter(|(key, s)| own_key(key, s)) {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > keys_of(&loose, s).len() {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// For the ledger's line (`crate::vram::tick`): the windows outside buffers
/// alive and their bytes, and of those bytes about how many smaller windows
/// would leave out: below the lowest ask of a window asked for without a
/// length, with tails ([`tails`], from the ask's [`TAIL_STEP`]); outside the
/// 1 MiB steps around what was asked for in the others, on a 1 MiB grid
/// ([`window`]). An estimate from the asks so far, with either on or not.
pub(crate) fn window_trim() -> [u64; 4] {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let mut out = [0u64; 4];
    for (&(start, len), s) in loose.iter().filter(|(key, s)| own_key(key, s)) {
        out[0] += 1;
        out[1] += len;
        let (low, end) = (s.asked[0].load(Ordering::Relaxed), s.asked[1].load(Ordering::Relaxed));
        let unsized_ask = s.unsized_asks.load(Ordering::Relaxed) > 0;
        let [tail, grid] = trimmed(start, len, low, end, unsized_ask);
        out[2] += tail;
        out[3] += grid;
    }
    out
}

/// [`window_trim`] for one window of `len` bytes at `start` asked for from
/// `low` to `end`: what a tail would leave out (`unsized_ask`) and what a
/// 1 MiB grid would (otherwise).
fn trimmed(start: u64, len: u64, low: u64, end: u64, unsized_ask: bool) -> [u64; 2] {
    const GRID: u64 = 1 << 20;
    if low >= end || low < start || end > start + len {
        return [0, 0];
    }
    if unsized_ask {
        [(low & !(TAIL_STEP - 1)).saturating_sub(start), 0]
    } else {
        let (from, to) = (low & !(GRID - 1), end.next_multiple_of(GRID).min(start + len));
        [0, len.saturating_sub(to.saturating_sub(from.max(start)))]
    }
}

/// With more than this many bytes of windows, those unused for
/// [`window_idle_s`] go.
pub(crate) const WINDOWS_MANY: u64 = 3584 << 20;

/// How long a window must have been unused to go while there are more than
/// [`WINDOWS_MANY`] bytes of them, in seconds (`VICTORY_WINDOW_IDLE_S`, 60;
/// 0: by free memory alone, as before). With 12 GB of the PC's memory free
/// nothing went for five minutes: in the four of
/// play-20261128-164643-fast-softpages none of 1,815 windows (8,368 MB) did.
pub(crate) fn window_idle_s() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("VICTORY_WINDOW_IDLE_S").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(60))
}

/// What [`window_idle_s`] lets go is bounded. A window asked for again is
/// made on the thread that asks (a draw's): a buffer made, 1 to 3 ms, and up
/// to [`WINDOW`] copied from title memory, about half a millisecond; and
/// each letting go makes the threads' remembered windows ask the map anew.
/// So at most this many go at a time, this far apart; and when more than
/// [`RETAKEN_MOST`] of them were asked for again within ten seconds (the
/// player went back to where they are used), none goes for a minute. Going
/// back costs at worst the making of what was let go until then.
const WINDOWS_A_TURN: usize = 32;
const WINDOWS_TURN_MS: u64 = 2_000;
const RETAKEN_MOST: usize = 8;

/// The windows [`window_idle_s`] let go, when each did (ms), and when such
/// were asked for again lately; until when none goes.
#[derive(Default)]
struct Ruled {
    gone: std::collections::HashMap<(u64, u64), u64>,
    again: std::collections::VecDeque<u64>,
    last: u64,
    paused: u64,
}

impl Ruled {
    /// Whether some may go at `now`.
    fn turn(&mut self, now: u64) -> bool {
        if now < self.paused || (self.last != 0 && now < self.last + WINDOWS_TURN_MS) {
            return false;
        }
        self.last = now;
        self.gone.retain(|_, at| now < *at + 300_000);
        true
    }

    /// The window of `key` is made at `now`: whether it had been let go so.
    fn made(&mut self, key: (u64, u64), now: u64) -> bool {
        if self.gone.remove(&key).is_none() {
            return false;
        }
        self.again.push_back(now);
        while self.again.front().is_some_and(|&at| at + 10_000 < now) {
            self.again.pop_front();
        }
        if self.again.len() > RETAKEN_MOST {
            self.paused = now + 60_000;
            self.again.clear();
        }
        true
    }
}

static RULED: std::sync::LazyLock<Mutex<Ruled>> = std::sync::LazyLock::new(Default::default);

/// Since the start: windows let go by [`window_idle_s`]; of them asked for
/// again, the microseconds their making took on the asking threads, the
/// longest.
pub(crate) static RULED_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The idle time of windows (ms) with `bytes` of them, by free memory
/// `by_ram` and [`window_idle_s`] `set`.
fn window_idle_ms(by_ram: u64, bytes: u64, set: u64) -> u64 {
    if set == 0 || bytes <= WINDOWS_MANY { by_ram } else { by_ram.min(set.saturating_mul(1000)) }
}

/// Windows unused for `ms` and their bytes; of them those no list and no
/// slot holds, and their bytes.
pub(crate) fn windows_idle(ms: u64) -> [u64; 4] {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let mut out = [0u64; 4];
    for (key, s) in loose.iter().filter(|(key, s)| own_key(key, s)) {
        if crate::host::long_ago(s.used.load(Ordering::Relaxed), ms, 4) {
            out[0] += 1;
            out[1] += s.len;
            if held_by_map_alone(&loose, key, s) {
                out[2] += 1;
                out[3] += s.len;
            }
        }
    }
    out
}

/// Optional byte cap for loose title-window copies, in MiB. Unset or `0`
/// keeps today's sweep. A positive value caps the copies only in the Watch
/// and High RAM bands; Calm is unchanged.
fn window_budget() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .map(|v| v.saturating_mul(1 << 20))
    })
}

/// Oldest eligible copies to remove until their unique bytes fit `keep`.
/// Entries are `(last-used moment, bytes, unique copy identity)`, already
/// sorted oldest first; one copy standing under several keys counts once.
fn window_victims(entries: &[(u64, u64, usize)], keep: u64) -> Vec<usize> {
    let mut left = 0u64;
    let mut seen = std::collections::HashSet::new();
    for &(_, bytes, id) in entries {
        if seen.insert(id) {
            left = left.saturating_add(bytes);
        }
    }
    let mut out = Vec::new();
    for (i, &(_, bytes, id)) in entries.iter().enumerate() {
        if left <= keep {
            break;
        }
        if seen.remove(&id) {
            left = left.saturating_sub(bytes);
            out.push(i);
        }
    }
    out
}

/// Under `VICTORY_NVIDIA`, once VRAM window allocations (`ReBAR` or `card`
/// windows) reach 75% of their cap, evicts unused VRAM windows after 5 s so
/// dead windows from earlier areas do not pin VRAM window slots and force
/// newly streamed areas onto PCIe system RAM (`L0`). Off when `VICTORY_NVIDIA`
/// is disabled.
fn vram_window_idle_ms(
    nvidia_mode: bool,
    mapped_used: u64,
    mapped_most: u64,
    card_used: u64,
    card_most: u64,
) -> Option<u64> {
    if !nvidia_mode {
        return None;
    }
    let mapped_busy = mapped_most > 0 && mapped_used >= mapped_most * 3 / 4;
    let card_busy = card_most > 0 && card_used >= card_most * 3 / 4;
    (mapped_busy || card_busy).then_some(5_000)
}

/// Kept between sweeps so one sample near a watermark does not toggle the
/// policy on the next submission.
static WINDOW_BAND: std::sync::Mutex<crate::host::RamBand> =
    std::sync::Mutex::new(crate::host::RamBand::Calm);

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
/// Whether a shadow in `LOOSE` or `EXACT` is eligible for idle eviction while
/// its title virtual address is still mapped.
///
/// Any shadow that is GPU-only or has received GPU writes (`gpu_only` or
/// `written`) must not be evicted while its backing VA is still committed:
/// GPU-only / write-combined-no-copyback writes are never copied back to CPU
/// title memory, so discarding and recreating from CPU memory permanently
/// destroys live GPU-computed state (e.g. lighting/radiance caches). Once the
/// title unmaps the backing VA, eviction proceeds normally.
#[inline]
fn mapped_idle_evictable(gpu_only: bool, written: bool) -> bool {
    !gpu_only && !written
}

pub(crate) fn let_go_idle() {
    sweep_exact();
    const IDLE_FRAMES: u64 = 4;
    const MIN_MAPPED_IDLE_MS: u64 = 5_000;
    const CRITICAL_AVAIL_BYTES: u64 = 1 << 30;
    let budget = window_budget();
    let avail = crate::host::available_ram();
    let mut idle_ms = crate::host::ram_idle_ms(avail);
    if avail.is_none_or(|a| a >= CRITICAL_AVAIL_BYTES) {
        idle_ms = idle_ms.max(MIN_MAPPED_IDLE_MS);
    }
    // Clear thread-local `MirrorCache` and `HELD` caches periodically when
    // RAM pressure OR ruled/budget window eviction is active so idle windows
    // are not permanently pinned by thread-local caches.
    let flush_caches = |interval_ms: u64| {
        static ANEW: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let last = ANEW.load(Ordering::Relaxed);
        if now >= last + interval_ms && ANEW.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            crate::descriptor::host::mirror_caches_anew();
            let_go_held_everywhere();
            LET_GO[2].fetch_add(1, Ordering::Relaxed);
        }
    };
    if idle_ms < 10_000 {
        flush_caches(2_000);
    }
    let mut keep = u64::MAX;
    if let Some(bytes) = budget
        && let Some((working, private, free, commit, total, limit)) = crate::host::ram_sample()
    {
        let mut band = WINDOW_BAND.lock().unwrap_or_else(|e| e.into_inner());
        *band = crate::host::ram_band(*band, working, private, free, commit, total, limit);
        match *band {
            crate::host::RamBand::Calm => {}
            crate::host::RamBand::Watch => {
                idle_ms = idle_ms.min(10_000);
                keep = bytes;
            }
            crate::host::RamBand::High => {
                idle_ms = idle_ms.min(2_000);
                keep = bytes / 2;
            }
        }
    }
    let by_ram = idle_ms;
    let (mut idle_ms, loose_bytes) = {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let bytes = map.iter().filter(|(key, s)| own_key(key, s)).map(|(_, s)| s.len).sum();
        (window_idle_ms(idle_ms, bytes, window_idle_s()), bytes)
    };
    // (Free memory that asks for more than that goes unbounded, as before.)
    let ruled = idle_ms < by_ram && keep == u64::MAX;
    if ruled && !RULED.lock().unwrap_or_else(|e| e.into_inner()).turn(crate::host::now_ms()) {
        idle_ms = by_ram;
    }
    let ruled = ruled && idle_ms < by_ram;
    if keep < u64::MAX
        || ((crate::residency::limited_host_ram() || crate::residency::pressured() || crate::commit::low())
            && ruled
            && loose_bytes > WINDOWS_MANY + (1 << 30))
    {
        flush_caches(30_000);
    }
    let vram_idle = vram_window_idle_ms(
        victory_shader::emit::nvidia_mode(),
        WINDOW_MAPPED_BYTES.load(Ordering::Relaxed),
        window_mapped_most(),
        WINDOW_CARD_BYTES.load(Ordering::Relaxed),
        window_card_most(),
    );
    if vram_idle.is_some() {
        flush_caches(5_000);
    }
    // First check under a shared read lock whether any window is even
    // eligible to be let go; in steady state none is, so avoiding
    // `LOOSE.write()` prevents stalling concurrent list translation threads.
    // (A window stands under its own key and its aliases, `window_reuse`:
    // looked at under its own, held by the map alone when only its keys
    // hold it, and taken out under all of them.)
    let idle = |map: &BTreeMap<(u64, u64), Arc<Shadow>>, key: &(u64, u64), s: &Arc<Shadow>| {
        let wait_ms = if s.mapped || s.card.is_some() {
            vram_idle.map_or(idle_ms, |v| idle_ms.min(v))
        } else {
            idle_ms
        };
        if !crate::host::long_ago(s.used.load(Ordering::Relaxed), wait_ms, IDLE_FRAMES)
            || !held_by_map_alone(map, key, s)
        {
            return false;
        }
        mapped_idle_evictable(s.gpu_only, s.written.load(Ordering::Acquire))
            || !crate::texture::committed(s.start as *const u8, 1)
    };
    {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if !map.iter().any(|(key, s)| idle(&map, key, s)) {
            return;
        }
    }
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let mut eligible: Vec<(u64, (u64, u64), usize, u64)> = map
            .iter()
            .filter(|(key, s)| idle(&map, key, s))
            .map(|(&key, s)| {
                (s.used.load(Ordering::Relaxed), key, Arc::as_ptr(s) as usize, s.len)
            })
            .collect();
        eligible.sort_unstable_by_key(|&(used, _, _, _)| used);
        if ruled {
            eligible.truncate(WINDOWS_A_TURN);
        }
        let victims = if keep == u64::MAX {
            (0..eligible.len()).collect()
        } else {
            let entries: Vec<(u64, u64, usize)> = eligible
                .iter()
                .map(|&(used, _, id, len)| (used, len, id))
                .collect();
            window_victims(&entries, keep)
        };
        if !victims.is_empty() {
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
            LOOSE_GONE.fetch_add(1, Ordering::SeqCst);
        }
        let mut gone = Vec::with_capacity(victims.len());
        for i in victims {
            let key = eligible[i].1;
            let keys = match map.get(&key) {
                Some(shadow) if window_reuse() => keys_of(&map, shadow),
                Some(_) => vec![key],
                None => continue,
            };
            let mut removed = None;
            for k in keys {
                if let Some(s) = map.remove(&k) {
                    removed.get_or_insert(s);
                }
            }
            gone.extend(removed);
        }
        gone
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    if ruled && !gone.is_empty() {
        let now = crate::host::now_ms();
        RULED_COUNTS[0].fetch_add(gone.len() as u64, Ordering::Relaxed);
        RULED.lock().unwrap_or_else(|e| e.into_inner()).gone.extend(gone.iter().map(|s| ((s.start, s.len), now)));
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// Whether this dedicated buffer copy is classified as `cpu_access == 0`
    /// (GPU-only) by surgical recomp (`recomp_mem`) and has already completed
    /// its initial creation upload (`init_synced`).
    #[inline(always)]
    pub(crate) fn is_recomp_gpu_only_synced(&self) -> bool {
        if self.window || !self.init_synced.load(Ordering::Acquire) {
            return false;
        }
        if let Some(bgen) = crate::recomp_mem::range_bucket_gen(self.start, self.len) {
            let cached = self.recomp_dedicated_cache.load(Ordering::Relaxed);
            if cached != 0 && (cached >> 1) == bgen {
                return (cached & 1) != 0;
            }
            let val = crate::recomp_mem::is_gpu_only_dedicated(self.start, self.len);
            self.recomp_dedicated_cache
                .store((bgen << 1) | u64::from(val), Ordering::Relaxed);
            return val;
        }
        crate::recomp_mem::is_gpu_only_dedicated(self.start, self.len)
    }

    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        if self.gpu_only || self.is_recomp_gpu_only_synced() {
            return false;
        }
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Whether its shaders' side is in the card's memory ([`cards`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn on_card(&self) -> bool {
        self.card.is_some()
    }

    /// Whether shaders were ever declared to write it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shader_written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool, tells: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow.place_tells = tells;
        shadow
    }

    /// Whether it is title memory in place whose shader writes are declared
    /// (its `place_tells`).
    pub(crate) fn in_place_tells(&self) -> bool {
        self.place.is_some() && self.place_tells
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        if self.kept_only(list, address, len) {
            return;
        }
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// [`Shadow::refresh`] for a list whose steps are recorded already: the
    /// range to put among them (`HostList::put_refreshes`), or `None` where
    /// there is nothing to bring up and the copy is only kept alive.
    pub(crate) fn refresh_range(self: &Arc<Self>, list: &HostList, address: u64, len: u64) -> Option<(u64, u64)> {
        let len = len.min(self.start + self.len - address);
        (!self.kept_only(list, address, len)).then_some((address, address + len))
    }

    /// Whether `[address, address + len)` has nothing to bring up to date:
    /// then the copy is kept alive until `list` is reset, and no more.
    fn kept_only(self: &Arc<Self>, list: &HostList, address: u64, len: u64) -> bool {
        // Memory only the GPU uses (`crate::watch::gpu_only`): the title has
        // nothing to bring up; only kept alive with the list, as the step
        // would have kept it.
        let recomp_synced = self.is_recomp_gpu_only_synced();
        let recomp_subrange = !recomp_synced
            && crate::recomp_mem::is_gpu_only_range_synced(address, len);
        if self.place.is_some()
            || self.gpu_only
            || recomp_synced
            || recomp_subrange
            || crate::watch::gpu_only(address as usize, (address + len) as usize)
        {
            if recomp_synced {
                crate::recomp_mem::note_refresh_skipped();
            }
            if list.first_use(1 << 62 | Arc::as_ptr(self) as usize) {
                list.keep(&self.buffer);
            }
            return true;
        }
        false
    }

    /// Whether the copy is of title memory only the GPU uses
    /// (`crate::watch::gpu_only`, as it was when the copy was made).
    pub(crate) fn gpu_only(&self) -> bool {
        self.gpu_only
    }

    /// Whether this copy is a loose window outside any placed buffer object.
    pub(crate) fn is_window(&self) -> bool {
        self.window
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            ranged: Mutex::default(),
            ranged_seq: AtomicU64::new(0),
            ranged_slots: std::array::from_fn(|_| (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0))),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            pending_any: Default::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            filter: std::sync::OnceLock::new(),
            filter_epoch: AtomicU64::new(1),
            filter_runs: Mutex::default(),
            mapped: false,
            place: None,
            place_tells: false,
            gpu_only: crate::watch::gpu_only(start as usize, (start + len) as usize),
            init_synced: AtomicBool::new(false),
            recomp_dedicated_cache: AtomicU64::new(0),
            early_state: std::sync::atomic::AtomicI32::new(0),
            shared_cap: 0,
            from_exact: false,
            wc: std::sync::atomic::AtomicU8::new(0),
            finals: crate::finals::Held::default(),
        }
    }

    /// Non-blocking attempt by an R2 early-prep worker to acquire exclusive
    /// early-copy ownership (`early_state: 0 -> -1`). Returns `None` if any
    /// flight or lane submission holds this copy, if shader writes are pending,
    /// if another early-prep worker is copying it, or if the copy needs no
    /// CPU refresh (`in_place` / `gpu_only`).
    pub(crate) fn try_early_lock(self: &Arc<Self>) -> Option<EarlyLock> {
        if self.place.is_some()
            || self.gpu_only
            || self.is_recomp_gpu_only_synced()
            || self.writes_pending()
        {
            return None;
        }
        self.early_state
            .compare_exchange(0, -1, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| EarlyLock(self.clone()))
    }

    /// Acquires an active-flight / lane hold (`early_state >= 0 -> +1`). If an
    /// R2 early-prep worker is currently mid-copy (`-1`), waits for it to
    /// finish (at which point the copy is already up to date).
    pub(crate) fn acquire_flight(self: &Arc<Self>) -> FlightGuard {
        loop {
            let state = self.early_state.load(Ordering::Acquire);
            if state >= 0 {
                if self
                    .early_state
                    .compare_exchange_weak(state, state + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return FlightGuard(self.clone());
                }
                continue;
            }
            EARLY_WAITERS.fetch_add(1, Ordering::SeqCst);
            let mut g = EARLY_WAIT.0.lock().unwrap_or_else(|e| e.into_inner());
            while self.early_state.load(Ordering::SeqCst) < 0 {
                g = EARLY_WAIT.1.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            drop(g);
            EARLY_WAITERS.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Non-blocking [`Shadow::acquire_flight`], returning `None` if an R2
    /// early-prep worker currently holds exclusive early-copy access.
    pub(crate) fn try_acquire_flight_now(self: &Arc<Self>) -> Option<FlightGuard> {
        loop {
            let state = self.early_state.load(Ordering::Acquire);
            if state < 0 {
                return None;
            }
            if self
                .early_state
                .compare_exchange_weak(state, state + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(FlightGuard(self.clone()));
            }
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut (renderer port 1, and `VICTORY_INPLACE_TELL=0`): another
        // host copy of the same bytes (a title buffer inside this one with a
        // copy of its own, a texture in it) is not told: the card's writes
        // are not seen by write watching. Only the
        // GPU's memory (`gpu_only`): nothing of it goes back either.
        // With `crate::inplace::tells` the range is declared all the same:
        // flights hold readers of it off, and it is noted written at landing
        // ([`in_place_written`]); nothing is snapshotted or compared.
        if self.gpu_only || (self.place.is_some() && !self.place_tells) {
            return;
        }
        if wc_no_back_applies(wc_no_back(), self.card.is_some(), self.len, wc_no_back_min())
            && self.write_combined()
        {
            self.written.store(true, Ordering::Release);
            return;
        }
        self.written.store(true, Ordering::Release);
        let len = len.min(self.left(address));
        self.defer_filtered_write(list, address, len);
    }

    /// Shaders of `list` may write `[address, address + len)` through an
    /// unordered-access view. Unlike [`Shadow::gpu_writes`] (which also serves
    /// explicit host-recorded `CopyBufferRegion` destinations), under
    /// `VICTORY_NVIDIA` this subtracts sub-ranges whose title page protection
    /// forbids GPU writes ([`title_memory_gpu_readonly`]) and also honors
    /// `VICTORY_WC_NO_BACK` on any remaining write-combined/non-coherent
    /// writable sub-range.
    pub(crate) fn shader_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        if self.gpu_only || (self.place.is_some() && !self.place_tells) {
            return;
        }
        let wc_eligible = wc_no_back_applies(wc_no_back(), self.card.is_some(), self.len, wc_no_back_min());
        if wc_eligible && self.write_combined() {
            self.written.store(true, Ordering::Release);
            return;
        }
        let len = len.min(self.left(address));
        if len == 0 {
            return;
        }
        if gpu_ro_skip()
            && let Some(ranges) = writable_subranges(address, len)
        {
            let kept: u64 = ranges.iter().map(|&(a, b)| b - a).sum();
            let clipped = len - kept;
            {
                static LOGGED: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
                let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
                let set = seen.get_or_insert_with(Default::default);
                if set.len() < 64 && set.insert((address, len)) {
                    let kept_desc: Vec<String> = ranges.iter().map(|&(a, b)| format!("{a:#x}..{b:#x}")).collect();
                    tracing::info!(
                        declared = format_args!("{address:#x}..{:#x}", address + len),
                        clipped_mb = format_args!("{:.1}", clipped as f64 / 1e6),
                        kept = kept_desc.join(", "),
                        "shader UAV write clipped GPU-read-only prefix/sub-range (VICTORY_GPU_RO_SKIP=1 forces it on; =0 disables)"
                    );
                }
            }
            if !ranges.is_empty() {
                self.written.store(true, Ordering::Release);
                for (a, b) in ranges {
                    if wc_eligible && crate::watch::write_combined(a as usize, b as usize) {
                        continue;
                    }
                    self.defer_filtered_write(list, a, b - a);
                }
            }
            return;
        }
        self.written.store(true, Ordering::Release);
        if wc_eligible && crate::watch::write_combined(address as usize, address.saturating_add(len) as usize) {
            return;
        }
        self.defer_filtered_write(list, address, len);
    }

    fn defer_filtered_write(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        match crate::recomp_mem::filter_gpu_write(address, len, !self.window, self.start, self.len) {
            crate::recomp_mem::WriteFilter::SkipAll => {}
            crate::recomp_mem::WriteFilter::KeepWhole => {
                list.defer_gpu_write(self, address as usize, len as usize);
            }
            crate::recomp_mem::WriteFilter::KeepSubranges(subs) => {
                for (a, b) in subs {
                    list.defer_gpu_write(self, a, b - a);
                }
            }
        }
    }

    /// Whether all of the copy's title memory was reserved/committed
    /// write-combined (`crate::watch::write_combined`), cached on first check.
    fn write_combined(&self) -> bool {
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let end = self.start.saturating_add(self.len);
                let wc = crate::watch::write_combined(self.start as usize, end as usize);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    tracing::info!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy stays on the card (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() || self.gpu_only {
            return;
        }
        if self.mapped {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    start = format_args!("{:#x}", self.start),
                    len = self.len,
                    "shader declared write to ReBAR mapped window (CPU readback will cross PCIe BAR)"
                );
            }
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            self.pending_any.store(true, Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let parts = snapshot_parts(self.inside(address, len), &pending, |(a, e)| self.inside(a, e - a));
        pending.push(range);
        self.pending_any.store(true, Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() || self.gpu_only {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// Offsets of `[address, address + len)` of the copy were proven final
    /// and left out of the CPU's comparison ([`compare_skippable`]): for the
    /// frame line's counts, apart from those compared.
    pub(crate) fn skipped_compare(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        if from >= to {
            return;
        }
        let (bytes, ranges) = if self.window { (7, 8) } else { (9, 10) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
    }

    /// Whether the whole of `[address, address + len)` of the copy is title
    /// memory [`crate::finals`] proves final, and so its CPU comparison can
    /// be skipped (`skip`: [`skip_final_compare`]; false keeps every range
    /// compared). The range is clamped to the copy, as
    /// [`Shadow::copy_back_with`] clamps it.
    pub(crate) fn compare_skippable(&self, address: usize, len: usize, skip: bool) -> bool {
        if !skip || self.place.is_some() || self.gpu_only {
            return false;
        }
        let (from, to) = self.inside(address, len);
        from < to && crate::finals::whole_for(crate::finals::Site::Compare, self.start as usize + from, to - from)
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() || self.gpu_only {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        let still_pending = !pending.is_empty();
        self.pending_any.store(still_pending, Ordering::Release);
        if still_pending || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        self.mark_changed(std::iter::once((from, to)));
    }

    /// [`Shadow::changed`] of each of `runs`, without asking [`keeps`]: the
    /// caller has (a filtered copy notes its written runs this way), and the
    /// snapshot's lock is taken once for them all. An empty `changed` (the
    /// snapshot off) does nothing.
    fn mark_changed(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for (from, to) in runs {
            if from >= to {
                continue;
            }
            for piece in self.pieces(from, to) {
                kept.0[piece] = false;
            }
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.pending_any.load(Ordering::Acquire)
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        if !self.pending_any.load(Ordering::Acquire) {
            return false;
        }
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        if !self.pending_any.load(Ordering::Acquire) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        if !self.pending_any.load(Ordering::Acquire) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        UNDER_NS[9].fetch_add(1, Ordering::Relaxed);
        for (a, e) in busy {
            let t = std::time::Instant::now();
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let t = under_ns(0, t);
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
            };
            UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
            let t = under_ns(1, t);
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            let t = under_ns(2, t);
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            let t = under_ns(3, t);
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            // The runs of all the pages, noted at once (`card.dirty` is
            // sorted and joined when it is taken).
            let mut changed: Vec<(usize, usize)> = Vec::new();
            let (mut runs_in, mut bytes_in) = (0u64, 0u64);
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                runs_in += runs.len() as u64;
                bytes_in += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                if self.card.is_some() {
                    changed.extend(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            MERGED[1].fetch_add(runs_in, Ordering::Relaxed);
            MERGED[2].fetch_add(bytes_in, Ordering::Relaxed);
            self.card_changed_runs(changed.into_iter());
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
            under_ns(4, t);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            let t = std::time::Instant::now();
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            let t = under_ns(5, t);
            let _compared = Compared(t);
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                // Compared and put in, in one pass ([`under_fused`]), where
                // the most copies of their own the page can have are left
                // to take: they are taken first, and what is not used is
                // given back. (Whole words at word offsets of the copy: a
                // copy of its own is a run of more than 256 bytes.)
                let most = (n / 260 + 1) as i64;
                let fused = crate::host::words_under()
                    && under_fused()
                    && !crate::host::upcheck::on()
                    && at.is_multiple_of(4)
                    && lo.is_multiple_of(4)
                    && n.is_multiple_of(4)
                    && {
                        if left.fetch_sub(most, Ordering::Relaxed) >= most {
                            true
                        } else {
                            left.fetch_add(most, Ordering::Relaxed);
                            false
                        }
                    };
                let runs = if fused {
                    word_runs_put(lo, title, held)
                } else if crate::host::words_under() {
                    word_runs(lo, title, held)
                } else {
                    changed_runs(title, held)
                };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if fused {
                    debug_assert!(copies <= most);
                    left.fetch_add(most - copies, Ordering::Relaxed);
                    return Ok(Some(runs));
                }
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                if !fused {
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself. Only the GPU's
        // memory: the title wrote nothing there.
        if self.place.is_some() || self.gpu_only || crate::watch::gpu_only(address, address + len) {
            return 0;
        }
        if self.is_recomp_gpu_only_synced() {
            crate::recomp_mem::note_refresh_skipped();
            return 0;
        }
        if crate::recomp_mem::is_gpu_only_range_synced(address as u64, len as u64) {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let began = std::time::Instant::now();
        let copied = self.update_in(from, to);
        if !self.window && !self.init_synced.load(Ordering::Relaxed) && from <= start && to >= end {
            self.init_synced.store(true, Ordering::Release);
        }
        crate::recomp_mem::mark_gpu_only_synced(from as u64, to as u64);
        if copied > 0 {
            self.count_copy(copied, began.elapsed());
        }
        copied
    }

    /// The copy's part in the frame line's "copies by kind" ([`kinds_line`]).
    fn count_copy(&self, bytes: usize, took: std::time::Duration) {
        let kind = if self.card.is_some() {
            0
        } else if self.window {
            2
        } else {
            1
        };
        let us = took.as_micros() as u64;
        KINDS[kind * 2].fetch_add(bytes as u64, Ordering::Relaxed);
        KINDS[kind * 2 + 1].fetch_add(us, Ordering::Relaxed);
        // Could be in place (`crate::inplace`): in the PC's memory, never
        // given to shaders to write, not a view of physical pages.
        if kind != 0
            && !self.mapped
            && !self.written()
            && crate::inplace::cover(self.start as usize, self.len as usize) == crate::inplace::Cover::None
        {
            KINDS[6].fetch_add(bytes as u64, Ordering::Relaxed);
            KINDS[7].fetch_add(us, Ordering::Relaxed);
        }
    }

    /// [`Shadow::update`] of `[from, to)`, inside the copy.
    fn update_in(&self, from: usize, to: usize) -> usize {
        if !self.pending_any.load(Ordering::Acquire) {
            return self.update_free(from, to);
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Lock-free fast subset of [`Shadow::nothing_new`]: returns `true` only
    /// when `[address, address + len)` is provably unchanged without taking any
    /// per-shadow locks (`pending` or `copied`). Safe to run on the submitting
    /// thread across thousands of spans before sorting or waking refresh workers.
    pub(crate) fn nothing_new_fast(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() || self.gpu_only || crate::watch::gpu_only(address, address + len) {
            return true;
        }
        if self.is_recomp_gpu_only_synced() {
            crate::recomp_mem::note_refresh_skipped();
            return true;
        }
        if crate::recomp_mem::is_gpu_only_range_synced(address as u64, len as u64) {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if self.pending_any.load(Ordering::Acquire) {
            return false;
        }
        // Check lock-free `watch::nothing_new_quick` first (3 ns, no locks)
        // before `finals::is_held` (which acquires `FINALS.read()`).
        if matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            let ranged = self.ranged(from, to);
            if crate::watch::nothing_new_quick(from, to, ranged) == Some(true) {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from) as u64);
                }
                return true;
            }
        }
        if crate::finals::is_held(&self.finals, from, to) {
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Checked, (to - from) as u64);
                add(C::Unchanged, (to - from) as u64);
            }
            return true;
        }
        false
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() || self.gpu_only || crate::watch::gpu_only(address, address + len) {
            return true;
        }
        if self.is_recomp_gpu_only_synced() {
            crate::recomp_mem::note_refresh_skipped();
            return true;
        }
        if crate::recomp_mem::is_gpu_only_range_synced(address as u64, len as u64) {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        // Ranges wholly covered by an in-flight shader write are skipped by
        // `update_in` without reading or copying anything; partial overlaps
        // still ask gap by gap. Skip locking `pending` when no shader writes
        // are in flight on this copy.
        if self.pending_any.load(Ordering::Acquire) {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            let mut overlapping = false;
            for &(a, e) in pending.iter() {
                if a <= from && e >= to {
                    return true;
                }
                if a < to && e > from {
                    overlapping = true;
                }
            }
            if overlapping {
                return false;
            }
        }
        // Taken whole and nothing noted since in its part of the address
        // space: said without locking `FINALS` or the copy's pages. (`ranged`
        // goes up only after the bytes are in, so it may be read alone.)
        let watched = matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED);
        let ranged = if watched { self.ranged(from, to) } else { 0 };
        let quick = if watched { crate::watch::nothing_new_quick(from, to, ranged) } else { None };
        if quick == Some(true) {
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Checked, (to - from) as u64);
                add(C::Unchanged, (to - from) as u64);
            }
            return true;
        }
        if crate::finals::is_held(&self.finals, from, to) {
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Checked, (to - from) as u64);
                add(C::Unchanged, (to - from) as u64);
            }
            return true;
        }
        if !watched || quick == Some(false) {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let same = crate::watch::nothing_new(from, to, start / PAGE, &copied, ranged);
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). Lock-free seqlock read so concurrent
    /// `nothing_new` calls never contend on a mutex or dirty a shared cache
    /// line.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        loop {
            let s0 = self.ranged_seq.load(Ordering::Acquire);
            if s0 == 0 {
                return 0;
            }
            if s0 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let mut best = 0u64;
            for slot in &self.ranged_slots {
                let a = slot.0.load(Ordering::Relaxed);
                let b = slot.1.load(Ordering::Relaxed);
                let now = slot.2.load(Ordering::Relaxed);
                if a <= from && to <= b && now > best {
                    best = now;
                }
            }
            std::sync::atomic::fence(Ordering::Acquire);
            if self.ranged_seq.load(Ordering::Relaxed) == s0 {
                return best;
            }
        }
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if let Some(copied) = crate::finals::refresh_whole(&self.finals, from, to, |a, b| {
            self.copy(a, b);
            b - a
        }) {
            return copied;
        }
        self.update_free_plain(from, to)
    }

    /// Plain (non-final) path of [`Shadow::update_free`]: asks write-watching
    /// / guards or copies `[from, to)` whole.
    fn update_free_plain(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            let answer = crate::watch::writes(from, to, true);
            #[cfg(feature = "diagnostics")]
            let taking = {
                let now = std::time::Instant::now();
                UPDATE_NS[0].fetch_add((now - asking).as_nanos() as u64, Ordering::Relaxed);
                UPDATE_NS[2].fetch_add(1, Ordering::Relaxed);
                now
            };
            if let Some((now, written)) = answer {
                // (A range whose blocks rest after a write has no guard now;
                // soft-page ranges are tracked via soft::writes and never
                // belong in kernel GetWriteWatch ask_once / ask_ahead.)
                let guarded = crate::watch::guarded(from, to)
                    || crate::soft::involved(from, to)
                    || self.watched.load(Ordering::Relaxed) == GUARDED;
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, now, &written);
                #[cfg(feature = "diagnostics")]
                UPDATE_NS[1].fetch_add(taking.elapsed().as_nanos() as u64, Ordering::Relaxed);
                self.refresh_check(from, to, now, &written);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            // What decided the refresh of this page: the
                            // asking's answer for it, when the copy last took
                            // it, the range taken whole, the runtime's table,
                            // and the guards at every address that shows its
                            // physical page.
                            let page = at / PAGE;
                            let answered = written.iter().find(|w| w.0 == page).map(|w| w.1);
                            let taken = self.copied.lock().unwrap_or_else(|e| e.into_inner()).get(page - start / PAGE).copied();
                            let ranged = self.ranged(from, to);
                            let views: Vec<String> = crate::inplace::pages_of(page * PAGE)
                                .into_iter()
                                .map(|view| format!("{view:#x}:{}", crate::watch::block_state(view)))
                                .collect();
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                asking = now,
                                answered = ?answered,
                                taken = ?taken,
                                ranged,
                                stamp = ?crate::soft::stamp_of(page),
                                here = %crate::watch::block_state(page * PAGE),
                                views = ?views,
                                title_zeros = title[..n].iter().all(|&b| b == 0),
                                copy_zeros = copy.iter().all(|&b| b == 0),
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Diagnostics (`crate::watchdraw`'s stale reads): what the copy is, and
    /// what decides the refresh of the page at title address `at`: where the
    /// copy lies, whether it is watched, the asking after which the copy last
    /// took the page, and the ranges taken whole that hold it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn stale_story(&self, at: usize) -> String {
        let start = self.start as usize;
        let taken = at
            .checked_sub(start / PAGE * PAGE)
            .and_then(|off| self.copied.lock().unwrap_or_else(|e| e.into_inner()).get(off / PAGE).copied());
        let ranged = self.ranged(at, at + 1);
        format!(
            "copy {} {start:#x}+{:#x}: on the card {}, window {}, watched {}, written by shaders {}, page taken after asking {taken:?}, range taken whole after {ranged}",
            self.id,
            self.len,
            self.card.is_some(),
            self.window,
            self.watched.load(Ordering::Relaxed),
            self.written(),
        )
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() { self.ranged(from, to) } else { 0 };
        let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
        // Pages taken before and written since: in the order of their runs.
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            let taken = (*at).max(ranged);
            if taken == 0 || write > taken {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                // Cut where pages taken before meet pages never taken.
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        let runs = if again_at.is_empty() || self.watched.load(Ordering::Relaxed) == GUARDED {
            runs
        } else {
            by_parts(runs, &again_at, &crate::watch::parts_written(&again_at))
        };
        let bytes = self.take_all(runs);
        if crate::watch::light() {
            // All of the range is in the copy as of this asking.
            let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            ranged[0] = (from, to, now);
            let update_longest = to - from >= ranged[1].1 - ranged[1].0;
            if update_longest {
                ranged[1] = (from, to, now);
            }
            let seq = self.ranged_seq.load(Ordering::Relaxed);
            self.ranged_seq.store(seq + 1, Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Release);
            self.ranged_slots[0].0.store(from, Ordering::Relaxed);
            self.ranged_slots[0].1.store(to, Ordering::Relaxed);
            self.ranged_slots[0].2.store(now, Ordering::Relaxed);
            if update_longest {
                self.ranged_slots[1].0.store(from, Ordering::Relaxed);
                self.ranged_slots[1].1.store(to, Ordering::Relaxed);
                self.ranged_slots[1].2.store(now, Ordering::Relaxed);
            }
            self.ranged_seq.store(seq + 2, Ordering::Release);
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 512 << 10;
        const PART: usize = 128 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() || IN_WIDE.with(std::cell::Cell::get) {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        // The pages are put into the copy here, not through the filter.
        self.unfiltered();
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut dirty: Vec<(usize, usize)> = Vec::new();
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), next - at) };
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        let (a, b) = (at - start, next - start);
                        match dirty.last_mut() {
                            Some((_, end)) if *end == a => *end = b,
                            _ => dirty.push((a, b)),
                        }
                    }
                    at = next;
                }
                if !dirty.is_empty() {
                    for &(a, b) in &dirty {
                        self.changed(a, b);
                    }
                    self.card_changed_runs(dirty.into_iter());
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.get().is_none();
        // The copy's CPU side is written here, not through the filter.
        self.unfiltered();
        let start = self.start as usize;
        if whole && !crate::host::upcheck::on() {
            let len = to - from;
            if len > 0 {
                // SAFETY: inside the mapping (`from` and `to` are within the
                // buffer), and no shader range holds it while refreshing.
                crate::host::copy_mapped(unsafe { self.data.add(from - start) }, from as *const u8, len, false);
                if keeps() {
                    self.changed(from - start, to - start);
                }
                self.card_changed(from - start, to - start);
                SEND[0].fetch_add(len as u64, Ordering::Relaxed);
                SEND[2].fetch_add(len as u64, Ordering::Relaxed);
                SEND[3].fetch_add(1, Ordering::Relaxed);
            }
            return len;
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                let runs = if whole {
                    held.copy_from_slice(title);
                    vec![(0, n)]
                } else {
                    word_runs_put(at, title, held)
                };
                if keeps() {
                    for &(a, len) in &runs {
                        self.changed(at - start + a, at - start + a + len);
                    }
                }
                self.card_changed_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                if runs.is_empty() {
                    SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                }
                SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                at += n;
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from < to
            && self.card.is_none()
            && self.place.is_none()
            && !self.gpu_only
            && !self.written()
            && !self.changes_only.load(Ordering::Relaxed)
        {
            let mode = copy_filter();
            if mode != 0
                && let Some(copied) = self.copy_filtered(from, to, mode == 2)
            {
                return copied;
            }
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        // A copy the filter did not make: what it recorded of the blocks is stale.
        self.unfiltered();
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        // And a filtered pass that raced this copy (or one whose records the
        // first bump above did not cover) has its records made stale again:
        // this copy's blocks are not what a record may name, whatever order
        // the two copies' writes took.
        self.unfiltered();
        to - from
    }

    /// The 256-byte blocks of the copy at offsets `[from, to)` a filtered pass
    /// would write, claimed for it: `None` if another filtered pass writes any
    /// of them. Whole blocks: two ranges that lie apart but share one block
    /// are one range here.
    fn filter_blocks(&self, from: usize, to: usize) -> Option<FilterPass<'_>> {
        let (lo, hi) = (from / BLOCK * BLOCK, to.div_ceil(BLOCK) * BLOCK);
        let mut runs = self.filter_runs.lock().unwrap_or_else(|e| e.into_inner());
        if runs.iter().any(|&(a, b)| a < hi && b > lo) {
            return None;
        }
        runs.push((lo, hi));
        Some(FilterPass(&self.filter_runs, (lo, hi)))
    }

    /// [`Shadow::copy`] with [`copy_filter`] on: reads title memory once into a
    /// thread-local buffer and skips writing whole 256-byte blocks whose
    /// contents match what was last written there (`VICTORY_COPY_FILTER`,
    /// ported from MiniVI's `crates/victory-gpu/src/shadow.rs`, commit
    /// `4f09e058`, adapted from `ReZOnGithub/VIctory-lap` `0388407`, GPL-3.0).
    ///
    /// `None`: another filtered pass writes a block of the range, or a writer
    /// holds the copy (`merging`), so the caller must copy the range whole
    /// ([`Shadow::copy`] does, and its epoch bump makes stale any record the
    /// other pass made).
    ///
    /// The pass holds `merging` shared, as a landing does, for as long as it
    /// writes the copy: it must not run while `merge_under_writes` or
    /// `placed_copy` (which hold it alone) put bytes into the copy, as those
    /// bump no epoch and a record taken here for the bytes they wrote over
    /// would name them. Lock order: `merging`, then `filter_runs` (a leaf),
    /// then `kept` (through [`Shadow::mark_changed`]); nothing takes
    /// `merging` after either of those two.
    fn copy_filtered(&self, from: usize, to: usize, check: bool) -> Option<usize> {
        let Ok(_merging) = self.merging.try_read() else {
            return None;
        };
        let start = self.start as usize;
        // The blocks this pass writes and records: no other filtered pass may
        // write them meanwhile, or one could copy a block's bytes while the
        // other stores a hash of the bytes it has since replaced (the epoch
        // stays the same), and a later pass would skip the block on a record
        // that names bytes the copy no longer holds. Passes whose blocks lie
        // apart (the parts of a big copy's refresh) run together.
        let _blocks = self.filter_blocks(from - start, to - start)?;
        thread_local! {
            /// A piece of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let len = self.len as usize;
        let filter = self.filter.get_or_init(|| (0..len.div_ceil(BLOCK)).map(|_| AtomicU64::new(0)).collect());
        let raw_epoch = self.filter_epoch.load(Ordering::Acquire);
        let epoch = filter_epoch_key(raw_epoch);
        let (mut same, mut sent, mut wrong) = (0u64, 0u64, 0u64);
        // The runs actually written: only their pieces leave a kept snapshot.
        let mut written: Vec<(usize, usize)> = Vec::new();
        TITLE.with_borrow_mut(|title| {
            title.resize(PIECE, 0);
            let mut at = from;
            while at < to {
                // Pieces end on 64 KiB boundaries relative to `start`, keeping 256-byte blocks intact.
                let n = (PIECE - (at - start) % PIECE).min(to - at);
                // Unmapped pages read as zeros.
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                let first = at - start;
                let mut o = first;
                while o < first + n {
                    let b = o / BLOCK;
                    let block_end = ((b + 1) * BLOCK).min(len);
                    let (lo, hi) = (o, (first + n).min(block_end));
                    let bytes = &title[lo - first..hi - first];
                    let whole = lo == b * BLOCK && hi == block_end;
                    // Once per block: compared with the record, and stored
                    // if the block is written (it used to be hashed twice).
                    let hash = filter_hash(bytes, epoch);
                    if filter_skips(whole, filter[b].load(Ordering::Relaxed), hash)
                        && self.filter_epoch.load(Ordering::Acquire) == raw_epoch
                    {
                        same += (hi - lo) as u64;
                        if check {
                            // SAFETY: inside the copy's mapping; diagnostic readback of a skipped block.
                            let held = unsafe { std::slice::from_raw_parts(self.data.add(lo).cast_const(), hi - lo) };
                            if held != bytes {
                                wrong += (hi - lo) as u64;
                                // SAFETY: inside the copy's mapping.
                                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(lo), hi - lo) };
                                push_written(&mut written, lo, hi);
                            }
                        }
                    } else {
                        // SAFETY: inside the copy's mapping; the ranges refreshed lie apart.
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(lo), hi - lo) };
                        let store = filter_record(whole, raw_epoch, self.filter_epoch.load(Ordering::Acquire), hash);
                        filter[b].store(store, Ordering::Relaxed);
                        sent += (hi - lo) as u64;
                        push_written(&mut written, lo, hi);
                    }
                    o = hi;
                }
                at += n;
            }
        });
        FILTER[0].fetch_add((to - from) as u64, Ordering::Relaxed);
        FILTER[1].fetch_add(same, Ordering::Relaxed);
        FILTER[2].fetch_add(sent, Ordering::Relaxed);
        FILTER[3].fetch_add(wrong, Ordering::Relaxed);
        if wrong != 0 {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    id = self.id,
                    wrong,
                    from = from - start,
                    to = to - start,
                    "blocks skipped by the copy filter disagreed with the copy's bytes (VICTORY_COPY_FILTER=check)"
                );
            }
        }
        // Only the blocks written change the copy: a range whose blocks all
        // skipped leaves a kept snapshot current.
        self.mark_changed(written.into_iter());
        Some(to - from)
    }

    /// Invalidates the [`copy_filtered`] block records because another path
    /// wrote (or may write) the copy's bytes.
    fn unfiltered(&self) {
        if self.filter.get().is_some() {
            self.filter_epoch.fetch_add(1, Ordering::Release);
        }
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let most = runs.size_hint().0;
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.reserve(most);
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        card.touched.store(true, Ordering::Release);
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Acquire)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8], sent_as: u64) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() || self.gpu_only {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        self.unfiltered();
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if let Some(card) = &self.card {
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
            if sent_as > 0 {
                let mut sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
                sent.note_joined(sent_as, vec![(from, to)]);
            }
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics (`crate::watchdraw`): the CPU side of a copy the title's
    /// memory is brought into (not one in place, nor of memory only the GPU
    /// uses), and the title range it stands for (start, bytes).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn watch_view(&self) -> Option<(*const u8, u64, u64)> {
        (self.place.is_none() && !self.gpu_only && !self.data.is_null()).then_some((self.data.cast_const(), self.start, self.len))
    }

    /// Diagnostics (`crate::watchdraw`): title memory from `from` on, as
    /// just read into `title`, against the copy's CPU side, also where
    /// shaders of flights not landed yet may be writing. There a byte the
    /// card changed since the snapshot (a copy in the PC's memory, which
    /// the card writes in place) is the card's and left out; any other byte
    /// unlike title memory is one of the title's that did not reach what
    /// the card reads. A copy in the card's memory: its CPU side holds no
    /// shader writes until they land (into title memory too), so all of it
    /// is compared. `None` for a copy that is no watched view
    /// ([`Shadow::watch_view`]) or a range outside it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn unlike_beside_shader_writes(&self, from: usize, title: &[u8]) -> Option<Unlike> {
        let (data, start, len) = self.watch_view()?;
        let (start, end) = (start as usize, (start + len) as usize);
        if from < start || from + title.len() > end || title.is_empty() {
            return None;
        }
        let at = from - start;
        let busy: Vec<(usize, usize)> = if self.card.is_some() || !self.pending_any.load(Ordering::Acquire) {
            Vec::new()
        } else {
            let to = from + title.len();
            self.pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|&&(a, e)| a < to && e > from)
                .map(|&(a, e)| (a.max(from) - from, e.min(to) - from))
                .collect()
        };
        // As `merge_under_writes` holds them while it puts the title's bytes
        // into the copy and the snapshot: never seen half done.
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // The snapshot's bytes of the declared ranges, the only ones it sets
        // (`Shadow::writing`, `take_snapshots`): none without a snapshot.
        let snapshot = before.as_ref().filter(|s| s.capacity() >= len as usize).map(|s| s.as_ptr());
        let held: Vec<(usize, usize, &[u8])> = busy
            .iter()
            .filter_map(|&(a, e)| {
                // SAFETY: the snapshot has room for the copy's length and
                // holds the bytes of every declared range at the copy's
                // offsets; its lock is held.
                snapshot.map(|s| (a, e, unsafe { std::slice::from_raw_parts(s.add(at + a), e - a) }))
            })
            .collect();
        // SAFETY: inside the copy's CPU side (checked above); a flight's
        // shaders may write it meanwhile (a copy in the PC's memory), and
        // each byte read is one it held at some moment.
        let copy = unsafe { std::slice::from_raw_parts(data.add(at), title.len()) };
        Some(unlike_beside(title, copy, &busy, &held))
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Byte offset inside `self.buffer` where this copy's card memory starts
    /// (0 for standalone buffers; non-zero for chunks of a reserved BVH arena).
    pub(crate) fn card_offset(&self) -> u64 {
        self.card.as_ref().map_or(0, |c| c.offset)
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.get().cloned();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        if card.before.get().is_some() {
            return false;
        }
        let Some(res) = make(card.size) else {
            return false;
        };
        if card.before.set(res).is_ok() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: none(),
                before: std::sync::OnceLock::new(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
                offset: 0,
                reusable_vram: false,
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), &parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            *at = (*at).max(now);
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: buffer,
            before: std::sync::OnceLock::new(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
                touched: Default::default(),
            size: len as u64,
            offset: 0,
            reusable_vram: false,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        let _one = crate::watch::one_test_at_a_time();
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        let _one = crate::watch::one_test_at_a_time();
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.pending_any.store(true, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

/// The map to change. Whoever changes what an ask in `[start, end)` finds
/// calls [`changed`] for that range under it, before the change.
fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    // (Timed only when taken by another, as the other waits of the line.)
    if let Ok(map) = BUFFERS.try_write() {
        return map;
    }
    let _wait = crate::list::thin::timed(crate::list::thin::Cost::Lock);
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

/// Counts of changes to [`BUFFERS`] by 16 MiB of title memory (a hash of
/// it): what a thread remembers of an ask ([`FOUND`]) holds while the counts
/// over the ask stay the same (`VICTORY_FOUND_SCOPED`, on; `0`: one count
/// for all, [`BUFFERS_CHANGED`]). With one count, every buffer the title
/// made or let go, and every copy made, while the player moved made every
/// translating thread look up every buffer anew: the lookups were a sixth
/// of those threads' time in a profile while driving.
static SCOPES: [AtomicU64; SCOPE_COUNT] = [const { AtomicU64::new(0) }; SCOPE_COUNT];
const SCOPE_COUNT: usize = 4096;
const SCOPE_SHIFT: u32 = 24;
/// Changes counted in [`SCOPES`], for [`copies_changed`].
static SCOPED_CHANGES: AtomicU64 = AtomicU64::new(0);

fn scoped_on() -> bool {
    crate::toggled!("VICTORY_FOUND_SCOPED")
}

/// The scopes `[start, end)` lies in, if not too many.
fn scopes(start: u64, end: u64) -> Option<std::ops::RangeInclusive<u64>> {
    let (first, last) = (start >> SCOPE_SHIFT, end.saturating_sub(1).max(start) >> SCOPE_SHIFT);
    (last - first < 256).then_some(first..=last)
}

/// What an ask in `[start, end)` finds may change (called under the map's
/// write lock, before the change).
fn changed(start: u64, end: u64) {
    match scopes(start, end).filter(|_| scoped_on()) {
        Some(range) => {
            for s in range {
                SCOPES[s as usize % SCOPE_COUNT].fetch_add(1, Ordering::SeqCst);
            }
            SCOPED_CHANGES.fetch_add(1, Ordering::SeqCst);
        }
        None => {
            BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// The counts an ask of `[address, address + len)` is answered at: the one
/// for all and its scopes'. `None`: too wide to remember.
fn stamp(address: u64, len: u64) -> Option<(u64, u64)> {
    let global = BUFFERS_CHANGED.load(Ordering::SeqCst);
    if !scoped_on() {
        return Some((global, 0));
    }
    let range = scopes(address, address.saturating_add(len.max(1)))?;
    if range.end() - range.start() >= 16 {
        return None;
    }
    let mut sum = 0u64;
    for s in range {
        sum = sum.wrapping_mul(31).wrapping_add(SCOPES[s as usize % SCOPE_COUNT].load(Ordering::SeqCst));
    }
    Some((global, sum))
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// How often a window went into [`LOOSE`] or out of it (counted under its
/// lock, before the change, as [`BUFFERS_CHANGED`] is).
static LOOSE_CHANGED: AtomicU64 = AtomicU64::new(0);

/// A count that moves whenever the tables copies are found in change
/// ([`BUFFERS`], [`LOOSE`]): while it stays the same, [`find`] and
/// [`find_any`] give for an ask the copy they gave before. Read before the
/// lookup whose answer is kept with it (`draw.rs` memos): a change under
/// way then shows as a count that moved since.
pub(crate) fn copies_changed() -> u64 {
    BUFFERS_CHANGED
        .load(Ordering::SeqCst)
        .wrapping_add(LOOSE_CHANGED.load(Ordering::SeqCst))
        .wrapping_add(SCOPED_CHANGES.load(Ordering::SeqCst))
}

/// Answers a thread remembers.
const FOUND_MOST: usize = 4096;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, (u64, u64), std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
const fn quick_find() -> bool {
    true
}

#[inline]
fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 52) as usize & (FOUND_MOST - 1)
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = stamp(address, len)?;
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (stamp(address, len) == Some(changed)).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: Option<(u64, u64)>, shadow: &Arc<Shadow>) {
    let Some(changed) = changed else {
        return;
    };
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, (0, 0), std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

thread_local! {
    /// Active scoped `HELD` nesting depth on non-translating worker threads
    /// (e.g. `victory-views-*` / `victory-aside` during `heap_buffer_pass`).
    static HELD_SCOPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Runs `f` with [`HELD`] caching enabled on the current thread and releases
/// any held copies immediately on exit so no idle windows are retained.
pub(crate) fn with_held_scope<R>(f: impl FnOnce() -> R) -> R {
    struct Guard(bool);
    impl Drop for Guard {
        fn drop(&mut self) {
            let release = HELD_SCOPED.with(|c| {
                let n = c.get().saturating_sub(1);
                c.set(n);
                n == 0
            });
            if release && !self.0 {
                let_go_held();
            }
        }
    }
    let was_translating = crate::list::thin::translating();
    HELD_SCOPED.with(|c| c.set(c.get() + 1));
    let _guard = Guard(was_translating);
    f()
}

/// Whether this thread keeps held copies (`VICTORY_FOUND_HELD`, on): always on
/// translating threads, and temporarily inside [`with_held_scope`].
#[inline]
fn held_here() -> bool {
    crate::list::thin::translating() || HELD_SCOPED.with(|c| c.get() > 0)
}

/// Answers a translating thread keeps for [`HELD_FRAMES`] frames at most:
/// all of them go when that many frames have begun since the first, when
/// [`HELD_ROUND`] moves, and when the thread has had nothing to do for a
/// while ([`let_go_held`]).
const HELD_FRAMES: u64 = 16;

/// Moved when copies held by translating threads must go at their next
/// lookup ([`let_go_held_everywhere`]).
static HELD_ROUND: AtomicU64 = AtomicU64::new(0);

/// Moved whenever a window of [`LOOSE`] is taken out of it: a window a thread
/// holds ([`HeldFound`]) is the one its ask finds while this stays.
static LOOSE_GONE: AtomicU64 = AtomicU64::new(0);

/// An ask (address, bytes), the counts it was answered at ([`stamp`]),
/// [`LOOSE_GONE`] then for a window outside buffers ([`HELD_BUFFER`] for a
/// buffer's copy), and the copy itself while it is not lent out
/// ([`find_with`]).
#[derive(Default)]
struct HeldFound {
    address: u64,
    len: u64,
    at: (u64, u64),
    gone: u64,
    shadow: Option<Arc<Shadow>>,
}

/// [`HeldFound::gone`] of a buffer's copy.
const HELD_BUFFER: u64 = u64::MAX;

/// [`Recent`] with the copy held (supports both registered buffers via
/// `gone == HELD_BUFFER` and buffer-free loose windows via `gone == LOOSE_GONE`).
struct HeldRecent {
    start: u64,
    reach: u64,
    end: u64,
    at: (u64, u64),
    gone: u64,
    unsized_ask: bool,
    shadow: Option<Arc<Shadow>>,
}

#[derive(Default)]
struct Held {
    /// The frame the answers began in, and [`HELD_ROUND`] then.
    frame: u64,
    round: u64,
    found: Vec<HeldFound>,
    recent: [Option<HeldRecent>; 16],
    next: usize,
    /// Something was kept since the last [`Held::clear`].
    kept: bool,
    /// Since the last count into [`HELD_COUNTS`]: answers lent, answers
    /// handed out as new references, lookups through the maps.
    counts: [u64; 3],
}

thread_local! {
    /// What a translating thread found: [`FOUND`] and [`RECENT`] with the
    /// copies held instead of weak references to them. Twelve threads
    /// upgraded the weak references of the same few copies, one shared count
    /// each, at every lookup, and cloned [`RECENT`]'s (a weak count): in a
    /// profile while driving, those counts and the maps' locks were a tenth
    /// of the translating threads' time. A held copy is lent to the caller
    /// ([`find_with`]) without touching its count; its stamps say whether it
    /// is still what the ask finds, as they did. A copy held here is not let
    /// go ([`let_go_idle`] sees it held): hence the answers go every
    /// [`HELD_FRAMES`] frames.
    static HELD: std::cell::RefCell<Held> = std::cell::RefCell::new(Held::default());
}

/// Lent, handed out, looked up ([`Held::counts`]), since the last line.
static HELD_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Held {
    /// Lets go of every answer if they are too old or [`HELD_ROUND`] moved.
    #[inline]
    fn fresh(&mut self) {
        let frame = crate::frame::current();
        let round = HELD_ROUND.load(Ordering::Relaxed);
        if self.round != round || frame.wrapping_sub(self.frame) >= HELD_FRAMES {
            self.clear();
            self.frame = frame;
            self.round = round;
        }
    }

    #[cold]
    #[inline(never)]
    fn clear(&mut self) {
        if !std::mem::take(&mut self.kept) {
            return;
        }
        // (Kept allocated: the next frame fills it again.)
        for f in &mut self.found {
            f.shadow = None;
        }
        self.recent = Default::default();
    }

    fn count(&mut self, which: usize) {
        self.counts[which] += 1;
        if self.counts.iter().sum::<u64>() >= 4096 {
            for (total, n) in HELD_COUNTS.iter().zip(&mut self.counts) {
                total.fetch_add(std::mem::take(n), Ordering::Relaxed);
            }
        }
    }

    /// The answer kept for an ask, if it still holds: where it is (an entry
    /// of `found`, or of `recent` past [`FOUND_MOST`]) and the copy, taken
    /// out (the caller puts it back, [`Held::put_back`]).
    fn take(&mut self, address: u64, len: u64, any: bool) -> Option<(usize, Arc<Shadow>)> {
        self.fresh();
        let end = address.checked_add(len.max(1))?;
        let i = found_at(address, len);
        if let Some(f) = self.found.get_mut(i)
            && f.address == address
            && f.len == len
            && f.shadow.is_some()
            && stamp(address, len) == Some(f.at)
        {
            if f.gone == HELD_BUFFER {
                return Some((i, f.shadow.take()?));
            }
            // A window: none went since, and the ask takes the one its range
            // names (not [`find_any`]'s choice among several).
            if f.gone == LOOSE_GONE.load(Ordering::SeqCst) && !(any && fine() && len > 1) {
                let shadow = f.shadow.take()?;
                noted(&shadow, address, end, len <= 1);
                return Some((i, shadow));
            }
        }
        let loose_gone = LOOSE_GONE.load(Ordering::SeqCst);
        let fine_on = fine();
        let k = self.recent.iter().position(|r| {
            r.as_ref().is_some_and(|r| {
                r.shadow.is_some()
                    && r.start <= address
                    && address < r.reach
                    && end <= r.end
                    && (r.gone == HELD_BUFFER
                        || (r.gone == loose_gone
                            && !(any && fine_on && len > 1)
                            && (!fine_on || (len <= 1) == r.unsized_ask)))
            })
        })?;
        let r = self.recent[k].as_mut()?;
        if stamp(r.start, r.reach - r.start) != Some(r.at) {
            return None;
        }
        let shadow = r.shadow.take()?;
        if r.gone != HELD_BUFFER {
            noted(&shadow, address, end, len <= 1);
        }
        Some((FOUND_MOST + k, shadow))
    }

    /// Puts back the copy [`Held::take`] took from `at` for the same ask, if
    /// nothing was kept there meanwhile.
    fn put_back(&mut self, at: usize, address: u64, len: u64, shadow: Arc<Shadow>) {
        match at.checked_sub(FOUND_MOST) {
            None => {
                if let Some(f) = self.found.get_mut(at)
                    && f.address == address
                    && f.len == len
                    && f.shadow.is_none()
                {
                    f.shadow = Some(shadow);
                }
            }
            Some(k) => {
                if let Some(Some(r)) = self.recent.get_mut(k)
                    && r.shadow.is_none()
                {
                    r.shadow = Some(shadow);
                }
            }
        }
    }

    /// Keeps an answer given while `at` (and `gone`) were the counts.
    fn remember(&mut self, address: u64, len: u64, at: Option<(u64, u64)>, gone: u64, shadow: &Arc<Shadow>) {
        let Some(at) = at else {
            return;
        };
        self.fresh();
        if self.found.is_empty() {
            self.found.resize_with(FOUND_MOST, HeldFound::default);
        }
        self.kept = true;
        let f = &mut self.found[found_at(address, len)];
        // The same copy again: no new reference.
        let shadow = match f.shadow.take() {
            Some(held) if Arc::ptr_eq(&held, shadow) => held,
            _ => shadow.clone(),
        };
        *f = HeldFound { address, len, at, gone, shadow: Some(shadow) };
    }

    /// [`remember_recent`] for this thread's held answers.
    #[allow(clippy::too_many_arguments)]
    fn remember_recent(
        &mut self,
        start: u64,
        reach: u64,
        end: u64,
        at: (u64, u64),
        gone: u64,
        unsized_ask: bool,
        shadow: &Arc<Shadow>,
    ) {
        self.fresh();
        self.kept = true;
        let renewed = HeldRecent { start, reach, end, at, gone, unsized_ask, shadow: Some(shadow.clone()) };
        if let Some(slot) = self
            .recent
            .iter_mut()
            .find(|r| r.as_ref().is_some_and(|r| r.start == start && r.gone == gone && r.unsized_ask == unsized_ask))
        {
            *slot = Some(renewed);
            return;
        }
        let next = self.next;
        self.recent[next] = Some(renewed);
        self.next = (next + 1) % self.recent.len();
    }
}

/// Copies this translating thread holds go now (it has had nothing to do for
/// a while: what it holds must not keep windows from going).
pub(crate) fn let_go_held() {
    let _ = HELD.try_with(|h| {
        if let Ok(mut h) = h.try_borrow_mut() {
            h.clear();
        }
    });
}

/// Whether this thread translates lists without holding what it finds
/// (`VICTORY_FOUND_HELD` turned off while running): what it held goes.
fn translating_held_left() -> bool {
    crate::list::thin::translating()
}

/// Copies every translating thread holds go at its next lookup (memory is
/// short, or title memory in place is let go).
pub(crate) fn let_go_held_everywhere() {
    HELD_ROUND.fetch_add(1, Ordering::Relaxed);
}

/// For the line of the translating threads, per frame: lookups answered by
/// a copy held and lent, by a new reference to a held copy, and through the
/// maps.
pub(crate) fn held_line(frames: f64) -> String {
    let [lent, handed, looked] = [0, 1, 2].map(|i| HELD_COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    format!("copies found held (VICTORY_FOUND_HELD): {lent:.0} lent, {handed:.0} handed out, {looked:.0} looked up")
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    if crate::list::thin::translating()
        && let Ok(map) = BUFFERS.try_read()
    {
        return map;
    }
    let _wait = crate::list::thin::timed(crate::list::thin::Cost::Lock);
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    changed(start, start + len);
    map.insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers();
    if let Some(end) = map.get(&(start, resource)).map(|e| e.end) {
        changed(start, end);
    }
    map.remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers_read()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Every window over the range, however long, by its own key; then
        // under all its keys (its aliases, `window_reuse`, lie at its start).
        let reach = LONGEST_WINDOW.load(Ordering::Relaxed).max(WINDOW);
        let hit: Vec<&Arc<Shadow>> = map
            .range((at.saturating_sub(reach), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && own_key(key, shadow) && key.0 + key.1 > at)
            .map(|(_, shadow)| shadow)
            .collect();
        let keys: Vec<(u64, u64)> = hit.into_iter().flat_map(|shadow| keys_of(&map, shadow)).collect();
        if !keys.is_empty() {
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
            LOOSE_GONE.fetch_add(1, Ordering::SeqCst);
        }
        let mut seen = std::collections::HashSet::new();
        for key in keys {
            if let Some(shadow) = map.remove(&key)
                && seen.insert(Arc::as_ptr(&shadow) as usize)
            {
                gone.push(shadow);
            }
        }
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (key, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                changed(key.0, entry.end);
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    if n > 0 {
        // What translating threads hold of it goes at their next lookup: the
        // memory is about to be given up.
        let_go_held_everywhere();
    }
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.iter().filter(|(key, s)| own_key(key, s)).map(|(&(start, len), _)| (start, len, true)));
    spans
}

/// As [`find`] with no length, for a root view a shader only reads (a root
/// constant buffer or shader resource view). Outside buffer objects an
/// address with less than [`root_reach`] left in its 4 MiB cell gets a
/// window over the cell's line, so a read past the line reads the title's
/// next bytes, as on the console, where memory is one; else it read zeros
/// there. From MTrv0/VIctory-AMD-UM e923457, by way of Zelbrad/VIda 471c423
/// ("vehicles' missing panels": the title binds a mesh's vertex block as a
/// view without a length; doors and hoods gone, bodies black in full sun).
/// Root unordered views keep [`find`]: what shaders write goes back from
/// the copy they wrote.
pub(crate) fn find_root(address: u64) -> Option<Arc<Shadow>> {
    let reach = root_reach();
    let line = (address | (WINDOW - 1)).saturating_add(1);
    if reach == 0 || address.saturating_add(reach) <= line {
        return find(address, 1);
    }
    // In a buffer object: its own copy, as before.
    let in_buffer = buffers_read().range(..=(address, usize::MAX)).rev().take(64).any(|(_, e)| e.end > address);
    if in_buffer {
        return find(address, 1);
    }
    loose(address, address.checked_add(1)?, true, false, reach)
}

/// [`find_root`], lending the copy as [`find_with`] does where no window
/// over a 4 MiB line is needed.
pub(crate) fn find_root_with<T>(address: u64, f: impl FnOnce(&Arc<Shadow>) -> T) -> Option<T> {
    let reach = root_reach();
    let line = (address | (WINDOW - 1)).saturating_add(1);
    if reach == 0 || address.saturating_add(reach) <= line {
        return find_with(address, 1, f);
    }
    find_root(address).map(|shadow| f(&shadow))
}

/// `VICTORY_ROOT_REACH_KB=<n>` (1024 unset, what MTrv0's play.ps1 and
/// VIda's launcher run with; MTrv0's code has 256; to whole 64 KiB, at most
/// 4 MiB; 0: a root view outside buffer objects reads to its 4 MiB cell's
/// end and zeros past it, as before). MTrv0's run `reach`: the vehicles'
/// paint and panels right; their paint programs bind root views 560 bytes
/// to 51 KB before the line.
fn root_reach() -> u64 {
    static REACH: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *REACH.get_or_init(|| {
        let number = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let kb = number("VICTORY_ROOT_REACH_KB").unwrap_or(1024);
        let reach = if kb == 0 { 0 } else { (kb.min(4096) << 10).next_multiple_of(64 << 10) };
        tracing::info!(reach_kb = reach >> 10, "root views near a 4 MiB line get a window over it (VICTORY_ROOT_REACH_KB)");
        reach
    })
}

/// The window an ask without a length at `address` is named by: its 4 MiB
/// cell, or with `reach` ([`find_root`]) for an address nearer the cell's
/// line than that, a bridge over the line: the last `reach` bytes of the
/// cell and the first of the next (MTrv0: not the two cells whole, 8 MiB a
/// window cost them 1.5-2 GB of windows).
fn ask_window(address: u64, end: u64, reach: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let line = cell + WINDOW;
    if reach == 0 || len != WINDOW || address.saturating_add(reach) <= line {
        return (cell, len);
    }
    let reach = reach.min(WINDOW);
    (line - reach, 2 * reach)
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

/// The title buffer [`peek`] looks in for `[address, address + len)`: its
/// first byte, its bytes, and whether it is title memory in place now
/// (`crate::inplace::copied_into`).
pub(crate) fn buffer_at(address: u64, len: u64) -> Option<(u64, u64, bool)> {
    let end = address.checked_add(len.max(1))?;
    buffers_read()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, e)| (k.0, e.end - k.0, e.shadow.as_ref().is_some_and(|s| s.place.is_some())))
}

/// [`find`], with `f` given the copy instead of a new reference to it: on a
/// translating thread, a copy it holds ([`HELD`]) is lent without touching
/// the count every thread shares.
pub(crate) fn find_with<T>(address: u64, len: u64, f: impl FnOnce(&Arc<Shadow>) -> T) -> Option<T> {
    lookup_with(address, len, false, f)
}

/// [`find_any`], lending a held copy without touching its shared `Arc` refcount.
pub(crate) fn find_any_with<T>(address: u64, len: u64, f: impl FnOnce(&Arc<Shadow>) -> T) -> Option<T> {
    lookup_with(address, len, true, f)
}

fn lookup_with<T>(address: u64, len: u64, any: bool, f: impl FnOnce(&Arc<Shadow>) -> T) -> Option<T> {
    if quick_find() && held_here() {
        let taken = HELD.with(|h| h.borrow_mut().take(address, len, any));
        if let Some((at, shadow)) = taken {
            // (Lent out of the table: `f` may look up more, and keep more.)
            let out = f(&shadow);
            HELD.with(|h| {
                let mut h = h.borrow_mut();
                h.put_back(at, address, len, shadow);
                h.count(0);
            });
            return Some(out);
        }
    }
    lookup_slow(address, len, any).map(|shadow| f(&shadow))
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    if quick_find() && held_here() {
        let handed = HELD.with(|h| {
            let mut h = h.borrow_mut();
            let (at, shadow) = h.take(address, len, any)?;
            let out = shadow.clone();
            h.put_back(at, address, len, shadow);
            h.count(1);
            Some(out)
        });
        if handed.is_some() {
            return handed;
        }
    }
    lookup_slow(address, len, any)
}

/// [`lookup`] through the maps, after what this thread remembers.
fn lookup_slow(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    let held = quick && held_here();
    if held {
        HELD.with(|h| h.borrow_mut().count(2));
    } else if translating_held_left() {
        let_go_held();
    }
    if quick && !held && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    if quick && !held && let Some(shadow) = recent(address, end) {
        return Some(shadow);
    }
    let (key, entry_end) = {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((key, Entry { shadow: Some(shadow), end: entry_end })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    if held {
                        HELD.with(|h| h.borrow_mut().remember(address, len, stamp(address, len), HELD_BUFFER, shadow));
                    } else {
                        remember(address, len, stamp(address, len), shadow);
                    }
                    // Where every ask finds this buffer: up to the next
                    // buffer's start (none sharing its start), within it.
                    let mut after = map.range(*key..);
                    after.next();
                    let reach = match after.next() {
                        Some((next, _)) if next.0 == key.0 => None,
                        Some((next, _)) => Some(next.0.min(*entry_end)),
                        None => Some(*entry_end),
                    };
                    if let Some(reach) = reach {
                        if held {
                            if recent_on() && reach > key.0 {
                                if let Some(at) = stamp(key.0, reach - key.0) {
                                    HELD.with(|h| {
                                        h.borrow_mut().remember_recent(key.0, reach, *entry_end, at, HELD_BUFFER, false, shadow)
                                    });
                                } else {
                                    // Buffers >= 256 MiB exceed `stamp`'s 16-scope limit:
                                    // cache a 128 MiB slice around `address` so repeated
                                    // offsets inside large heaps still hit `HELD.recent`.
                                    const SLICE: u64 = 8 << SCOPE_SHIFT;
                                    let sub_start = (address & !(SLICE - 1)).max(key.0);
                                    let sub_reach = sub_start.saturating_add(SLICE).min(reach);
                                    if sub_start <= address
                                        && address < sub_reach
                                        && let Some(at) = stamp(sub_start, sub_reach - sub_start)
                                    {
                                        HELD.with(|h| {
                                            h.borrow_mut().remember_recent(
                                                sub_start,
                                                sub_reach,
                                                *entry_end,
                                                at,
                                                HELD_BUFFER,
                                                false,
                                                shadow,
                                            )
                                        });
                                    }
                                }
                            }
                        } else {
                            remember_recent(key.0, reach, *entry_end, shadow);
                        }
                    }
                }
                return Some(shadow.clone());
            }
            Some((key, entry)) => (*key, entry.end),
            None => {
                // (Counted under the lock: no buffer holds the range now.)
                let at = stamp(address, len);
                // If the grid window for this loose ask has zero overlapping
                // registered buffers in `BUFFERS`, record its stamp so
                // `loose_held` can cache the whole window in `HELD.recent`.
                let free_window = if held && recent_on() {
                    let grid = if len <= 1 { WINDOW } else { window() };
                    let (w_start, w_len) = window_of(address, end, grid);
                    let w_end = w_start.saturating_add(w_len);
                    let overlaps_buf = map.range(..(w_end, 0)).rev().take(64).any(|(_, e)| e.end > w_start);
                    if !overlaps_buf {
                        stamp(w_start, w_len).map(|w_at| (w_start, w_end, w_at))
                    } else {
                        None
                    }
                } else {
                    None
                };
                drop(map);
                if held {
                    return loose_held(address, end, len, any, at, free_window);
                }
                return loose(address, end, len <= 1, any, 0);
            }
        }
    };
    // Build the host buffer OUTSIDE `BUFFERS.write()` so D3D12 resource creation
    // and residency waits (0.5-2.2 ms) never stall all 12 concurrent command
    // translator threads reading `BUFFERS`. If another thread races and installs
    // the shadow first (or unregisters the entry), our unused `Shadow` drops
    // cleanly outside the lock.
    let buf_len = entry_end - key.0;
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = buf_len.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && (size >= card_limits().0 || card_all());
    // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
    // title's 32-bit graphics heap in place, big or not.
    let made: Arc<Shadow> = if let Some(placed) = crate::port::place_for(key.0, buf_len, false) {
        Arc::new(Shadow::placed(placed, key.0, buf_len, false, false))
    } else if !big && let Some(placed) = crate::inplace::place_for(key.0, buf_len, false) {
        Arc::new(Shadow::placed(placed, key.0, buf_len, false, crate::inplace::tells()))
    } else {
        let _made = crate::list::thin::timed(crate::list::thin::Cost::Buffer);
        let exact = !big && size <= EXACT_SPARE_MAX_ONE;
        let (buffer, data) = if exact {
            take_exact_buffer(host()?, size, true)?
        } else {
            crate::host::take_shared_buffer(host()?, size, true)?
        };
        crate::host::name(&buffer, || format!("title buffer {:#x}+{buf_len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let (buffer, card) = match card_for(size) {
            Some((on_card, reusable_vram, recycled)) => {
                crate::host::name(&on_card, || format!("title buffer {:#x}+{buf_len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len = buf_len,
                    "a buffer's host copy is in the card's memory"
                );
                let dirty = if recycled { vec![(0, size as usize)] } else { Vec::new() };
                let card = Card {
                    staging: buffer,
                    before: std::sync::OnceLock::new(),
                    dirty: Mutex::new(dirty),
                    sent: Mutex::default(),
                    touched: std::sync::atomic::AtomicBool::new(recycled),
                    size,
                    offset: 0,
                    reusable_vram,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if buf_len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len = buf_len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len = buf_len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, buf_len);
        shadow.shared_cap = crate::host::shared_bucket_for(size);
        shadow.from_exact = exact;
        shadow.card = card;
        Arc::new(shadow)
    };
    let (winner, inserted_card) = {
        let mut map = buffers();
        let Some(entry) = map.get_mut(&key) else {
            drop(map);
            drop(made);
            return loose(address, end, len <= 1, any, 0);
        };
        if let Some(existing) = &entry.shadow {
            (existing.clone(), false)
        } else {
            changed(key.0, entry.end);
            let has_card = made.card.is_some();
            entry.shadow = Some(made.clone());
            (made, has_card)
        }
    };
    if inserted_card {
        register_carded(&winner);
    }
    Some(winner)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    cover(loose.iter().filter(|(key, s)| own_key(key, s)).map(|(key, _)| *key))
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
/// Shared card-memory cap and usage for [`by_address`] and [`by_address_in`].
fn by_address_budget(host: &crate::host::Host, len: u64) -> Option<&'static AtomicU64> {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * by_address_share());
    if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        Some(&USED)
    } else {
        if room {
            USED.fetch_sub(len, Ordering::Relaxed);
        }
        None
    }
}

pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    let (staging, data) = host.shared_buffer(len)?;
    let on_card = by_address_budget(host, len).and_then(|used| {
        host.uav_buffer(len).or_else(|| {
            used.fetch_sub(len, Ordering::Relaxed);
            None
        })
    });
    let buffer = match on_card {
        Some(buffer) => {
            BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
            buffer
        }
        None => {
            let buffer = host.shared_buffer(len)?.0;
            BY_ADDRESS_PC_BYTES.fetch_add(len, Ordering::Relaxed);
            buffer
        }
    };
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        before: std::sync::OnceLock::new(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        size: len,
        offset: 0,
        reusable_vram: false,
    });
    let shadow = Arc::new(shadow);
    register_carded(&shadow);
    Some(shadow)
}

/// [`by_address`] backed by a tile-mapped slice `[offset, offset + len)` of a
/// shared reserved BVH arena buffer on the card: all arenas mapped into the
/// same reserved resource share a single descriptor heap slot so wave lanes
/// never diverge into multi-iteration non-uniform descriptor waterfalls.
pub(crate) fn by_address_in(
    start: u64,
    len: u64,
    reserved: ID3D12Resource,
    offset: u64,
) -> Option<(Arc<Shadow>, windows::Win32::Graphics::Direct3D12::ID3D12Heap)> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let used = by_address_budget(host, len)?;
    let Some(heap) = host.map_buffer_tiles(&reserved, offset, len) else {
        used.fetch_sub(len, Ordering::Relaxed);
        return None;
    };
    let Some((staging, data)) = host.shared_buffer(len) else {
        used.fetch_sub(len, Ordering::Relaxed);
        return None;
    };
    BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} in arena pool, the CPU's side"));
    // SAFETY: live reserved buffer, in-bounds offset.
    let gpu = unsafe { reserved.GetGPUVirtualAddress() } + offset;
    let mut shadow = Shadow::new(reserved, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        before: std::sync::OnceLock::new(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        size: len,
        offset,
        reusable_vram: false,
    });
    let shadow = Arc::new(shadow);
    register_carded(&shadow);
    Some((shadow, heap))
}

/// Copies of title memory outside buffers, by (start, length). A window
/// stands under its own (start, length) and, with [`window_reuse`], under
/// the keys of shorter asks from the same start that it holds (aliases).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

/// Whether an ask whose window is not there takes a longer window from the
/// same start that holds it, under its own key from then on, and a new
/// window lets go at once of the shorter ones from its start that nothing
/// holds (`VICTORY_WINDOW_REUSE`, on; `0`: every ask its own window, as
/// before). After Dolberth's neptune-dolberth-nvidia-8gb 99b231f ("Loose
/// window key aliasing and superseded reclamation", GPL-3.0-or-later), after
/// MKmajster 6aeb3733.
///
/// An ask across a 4 MiB line makes a window of 8 MiB; an ask inside the
/// first cell then made one of 4 MiB of the same memory, copied and
/// refreshed apart: 5,592 MB of windows lay over 4,732 MB of title memory
/// in play-20261128-034429, 3,204 over 2,860 in play-20261128-120507, and
/// every byte of it is the PC's memory (and its commit). Only windows from
/// the same start are shared: a view's offset in its window is then the
/// same as in a window of its own, so a structured view whose stride does
/// not divide 4 MiB stays on its elements (one in a window that starts 4
/// MiB lower would not, `exact`). The key is kept with the window so that
/// an ask finds the same window every time while it lives, as a descriptor
/// slot and the pass that brings it up to date need ([`find`]).
const fn window_reuse() -> bool {
    true
}

/// The longest window made so far, for looking back far enough for windows
/// over an address.
static LONGEST_WINDOW: AtomicU64 = AtomicU64::new(WINDOW);

/// Since the start ([`window_reuse`]): asks that took a longer window and
/// the bytes their own would have had; shorter windows let go when a longer
/// one was made, and their bytes.
static WINDOW_REUSED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// For the memory line: [`WINDOW_REUSED`].
#[cfg(feature = "diagnostics")]
pub(crate) fn window_reused() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| WINDOW_REUSED[i].load(Ordering::Relaxed))
}

/// Whether `key` is the window's own key in [`LOOSE`] (not an alias).
fn own_key(key: &(u64, u64), shadow: &Shadow) -> bool {
    *key == (shadow.start, shadow.len)
}

/// The keys `shadow` stands under in `map`: its own and its aliases, all at
/// its start ([`window_reuse`]).
fn keys_of(map: &BTreeMap<(u64, u64), Arc<Shadow>>, shadow: &Arc<Shadow>) -> Vec<(u64, u64)> {
    map.range((shadow.start, 0)..=(shadow.start, u64::MAX)).filter(|(_, s)| Arc::ptr_eq(s, shadow)).map(|(k, _)| *k).collect()
}

/// Whether nothing but `map` holds the window under its own key `key`: no
/// list, pass or thread holds the copy, and no descriptor slot its buffer.
fn held_by_map_alone(map: &BTreeMap<(u64, u64), Arc<Shadow>>, key: &(u64, u64), shadow: &Arc<Shadow>) -> bool {
    let keys = if window_reuse() { keys_of(map, shadow).len() } else { 1 };
    own_key(key, shadow) && Arc::strong_count(shadow) == keys && crate::host::references(&shadow.buffer) == 1
}

/// Of the windows from `start` (their own keys, `lens`), the longest that
/// holds `len` bytes, if longer: what an ask of `(start, len)` takes.
fn longer_from(lens: impl Iterator<Item = u64>, len: u64) -> Option<u64> {
    lens.filter(|&l| l > len).max()
}

/// The shorter windows from `start` that a new window of `len` bytes
/// supersedes: their own keys (`keys`, all from `start`) shorter than it.
fn superseded(keys: impl Iterator<Item = (u64, u64)>, start: u64, len: u64) -> Vec<(u64, u64)> {
    keys.filter(|&(s, l)| s == start && l < len).collect()
}

#[cfg(test)]
mod reuse_tests {
    use super::{WINDOW, longer_from, superseded};

    /// An ask of one cell takes the window of two cells from its start; of
    /// two windows that hold it, the longest; none that is not longer.
    #[test]
    fn an_ask_takes_the_longest_window_from_its_start() {
        assert_eq!(longer_from([2 * WINDOW].into_iter(), WINDOW), Some(2 * WINDOW));
        assert_eq!(longer_from([2 * WINDOW, 3 * WINDOW].into_iter(), WINDOW), Some(3 * WINDOW));
        assert_eq!(longer_from([WINDOW].into_iter(), WINDOW), None);
        assert_eq!(longer_from(std::iter::empty(), WINDOW), None);
    }

    /// A new window supersedes the shorter ones from its start only.
    #[test]
    fn a_longer_window_supersedes_the_shorter_ones_from_its_start() {
        let s = 0x1_0000_0000;
        let keys = [(s, WINDOW), (s, 2 * WINDOW), (s, 3 * WINDOW), (s + WINDOW, WINDOW)];
        assert_eq!(superseded(keys.into_iter(), s, 2 * WINDOW), vec![(s, WINDOW)]);
        assert_eq!(superseded(keys.into_iter(), s, 3 * WINDOW), vec![(s, WINDOW), (s, 2 * WINDOW)]);
        assert!(superseded(keys.into_iter(), s, WINDOW).is_empty());
    }
}

/// Takes out of `map` the windows a new window `(start, len)` supersedes
/// ([`superseded`]) that nothing but the map holds, with their aliases.
/// Under [`LOOSE`]'s write lock; the caller retires what comes back.
fn let_go_superseded(map: &mut BTreeMap<(u64, u64), Arc<Shadow>>, start: u64, len: u64) -> Vec<Arc<Shadow>> {
    let own = map.range((start, 0)..=(start, u64::MAX)).filter(|(k, s)| own_key(k, s)).map(|(k, _)| *k);
    let mut gone = Vec::new();
    for key in superseded(own, start, len) {
        let keys = match map.get(&key) {
            Some(shadow) if held_by_map_alone(map, &key, shadow) => keys_of(map, shadow),
            _ => continue,
        };
        let mut removed = None;
        for k in keys {
            if let Some(s) = map.remove(&k) {
                removed.get_or_insert(s);
            }
        }
        gone.extend(removed);
    }
    if !gone.is_empty() {
        LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        LOOSE_GONE.fetch_add(1, Ordering::SeqCst);
    }
    gone
}

/// What [`loose`] notes of a window it hands out for an ask of `[address,
/// end)`: when it was asked for (what [`let_go_idle`] goes by), the range
/// ever asked for, asks without a length.
fn noted(shadow: &Shadow, address: u64, end: u64, unsized_ask: bool) {
    // (Read first: the lines are shared by all recording threads.)
    let now = crate::host::moment();
    if shadow.used.load(Ordering::Relaxed) != now {
        shadow.used.store(now, Ordering::Relaxed);
    }
    if shadow.asked[0].load(Ordering::Relaxed) > address {
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
    }
    if shadow.asked[1].load(Ordering::Relaxed) < end {
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
    }
    // (Only whether there were any is read: counted once.)
    if unsized_ask && shadow.unsized_asks.load(Ordering::Relaxed) == 0 {
        shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
    }
}

/// [`loose`] for a thread that holds what it finds ([`HELD`]): the window
/// is kept with the ask where its range names it alone (`at`: the counts the
/// ask was answered at, taken before).
fn loose_held(
    address: u64,
    end: u64,
    len: u64,
    any: bool,
    at: Option<(u64, u64)>,
    free_window: Option<(u64, u64, (u64, u64))>,
) -> Option<Arc<Shadow>> {
    let unsized_ask = len <= 1;
    let gone = LOOSE_GONE.load(Ordering::SeqCst);
    let shadow = loose(address, end, unsized_ask, any, 0)?;
    let named = !(unsized_ask && tails()) && !(any && fine() && !unsized_ask);
    if named {
        HELD.with(|h| {
            let mut h = h.borrow_mut();
            h.remember(address, len, at, gone, &shadow);
            if let Some((w_start, w_end, w_at)) = free_window {
                let (s_start, s_len) = shadow.span();
                if s_start == w_start && s_start.saturating_add(s_len) == w_end {
                    h.remember_recent(w_start, w_end, w_end, w_at, gone, unsized_ask, &shadow);
                }
            }
        });
    }
    Some(shadow)
}

/// `reach` ([`find_root`]): for an ask without a length, the bytes its
/// window must hold from the address on (0: to its 4 MiB cell's end).
fn loose(address: u64, end: u64, unsized_ask: bool, any: bool, reach: u64) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = if unsized_ask { ask_window(address, end, reach) } else { window_of(address, end, window()) };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| noted(shadow, address, end, unsized_ask);
    let choose = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| {
        if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if any && fine() && !unsized_ask {
            // The windows that begin in the ask's cell at or below the ask (one
            // that begins in a cell below and reaches this far is passed over:
            // the ask then makes its own).
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        }
    };
    // The window is there already (nearly always): readers share the lock for
    // every mode (fixed grid, fine grid, and tails).
    let (start, len) = {
        let map = match LOOSE.try_read() {
            Ok(map) => map,
            Err(_) => {
                let _wait = crate::list::thin::timed(crate::list::thin::Cost::Windows);
                LOOSE.read().unwrap_or_else(|e| e.into_inner())
            }
        };
        let key = choose(&map);
        if let Some(shadow) = map.get(&key) {
            note(shadow);
            return Some(shadow.clone());
        }
        key
    };
    // A longer window from the same start holds the ask: taken, and found
    // under the ask's key from now on ([`window_reuse`]).
    let reuse = window_reuse() && (start, len) == named;
    if reuse {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&(start, len)) {
            note(shadow);
            return Some(shadow.clone());
        }
        let own = map.range((start, 0)..=(start, u64::MAX)).filter(|(k, s)| own_key(k, s)).map(|(k, _)| k.1);
        if let Some(longer) = longer_from(own, len)
            && let Some(shadow) = map.get(&(start, longer)).cloned()
        {
            note(&shadow);
            LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
            map.insert((start, len), shadow.clone());
            WINDOW_REUSED[0].fetch_add(1, Ordering::Relaxed);
            WINDOW_REUSED[1].fetch_add(len, Ordering::Relaxed);
            return Some(shadow);
        }
    }
    // Build the host buffer OUTSIDE `LOOSE.write()` so D3D12 resource creation
    // and residency waits (1-3 ms) never block concurrent list translation
    // threads looking up existing windows. If another thread races to insert
    // the same window first, our unused `Shadow` drops cleanly outside the lock.
    let again = RULED_COUNTS[0].load(Ordering::Relaxed) > 0
        && RULED.lock().unwrap_or_else(|e| e.into_inner()).made((start, len), crate::host::now_ms());
    let began = again.then(std::time::Instant::now);
    let made = {
        let placed = match crate::port::place_for(start, len, true) {
            Some(placed) => Some((placed, false)),
            None => crate::inplace::place_for(start, len, true).map(|placed| (placed, crate::inplace::tells())),
        };
        if let Some((placed, tells)) = placed {
            Arc::new(Shadow::placed(placed, start, len, true, tells))
        } else {
            let _made = crate::list::thin::timed(crate::list::thin::Cost::Buffer);
            // One buffer in the card's memory, filled by the CPU through the bus.
            if let Some((buffer, data)) = window_mapped_for(len) {
                crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                let mut shadow = Shadow::new(buffer, data, gpu, start, len);
                shadow.window = true;
                shadow.mapped = true;
                shadow.shared_cap = len;
                Arc::new(shadow)
            } else {
                let (buffer, data) = crate::host::take_shared_buffer(host()?, len, true)?;
                crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
                // With room for windows on the card (`window_card_most`): shaders get a
                // buffer there, and the one just made is the CPU's side.
                let (buffer, card) = match window_card_for(len) {
                    Some((on_card, reusable_vram, recycled)) => {
                        crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
                        let dirty = if recycled { vec![(0, len as usize)] } else { Vec::new() };
                        let card = Card {
                            staging: buffer,
                            before: std::sync::OnceLock::new(),
                            dirty: Mutex::new(dirty),
                            sent: Mutex::default(),
                            touched: std::sync::atomic::AtomicBool::new(recycled),
                            size: len,
                            offset: 0,
                            reusable_vram,
                        };
                        (on_card, Some(card))
                    }
                    None => (buffer, None),
                };
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                tracing::debug!(
                    start = format_args!("{start:#x}"),
                    len,
                    "loose memory copied to the host"
                );
                let mut shadow = Shadow::new(buffer, data, gpu, start, len);
                shadow.window = true;
                shadow.shared_cap = crate::host::shared_bucket_for(len);
                shadow.card = card;
                Arc::new(shadow)
            }
        }
    };
    if let Some(began) = began {
        let us = began.elapsed().as_micros() as u64;
        RULED_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        RULED_COUNTS[2].fetch_add(us, Ordering::Relaxed);
        RULED_COUNTS[3].fetch_max(us, Ordering::Relaxed);
    }
    let (winner, superseded) = {
        let mut map = match LOOSE.try_write() {
            Ok(map) => map,
            Err(_) => {
                let _wait = crate::list::thin::timed(crate::list::thin::Cost::Windows);
                LOOSE.write().unwrap_or_else(|e| e.into_inner())
            }
        };
        let key = choose(&map);
        if let Some(existing) = map.get(&key) {
            note(existing);
            return Some(existing.clone());
        }
        note(&made);
        LOOSE_CHANGED.fetch_add(1, Ordering::SeqCst);
        LONGEST_WINDOW.fetch_max(len, Ordering::Relaxed);
        map.insert((start, len), made.clone());
        // The shorter windows from this start that nothing holds: every ask
        // of theirs takes this one from now on.
        let superseded = if reuse { let_go_superseded(&mut map, start, len) } else { Vec::new() };
        (made, superseded)
    };
    for shadow in superseded {
        WINDOW_REUSED[2].fetch_add(1, Ordering::Relaxed);
        WINDOW_REUSED[3].fetch_add(shadow.len, Ordering::Relaxed);
        crate::host::retire(shadow);
    }
    if winner.card.is_some() {
        register_carded(&winner);
    }
    Some(winner)
}

/// Shards for [`exact`] view copies: sharding by `(address, len)` with `RwLock`
/// eliminates global mutex contention across concurrent `VICTORY_THIN` worker
/// threads, and bounded cursor eviction avoids O(N) full-map COM refcount scans
/// on every miss (critical on NVIDIA where `raw_twins=false` routes thousands
/// of views/frame through `exact`).
const EXACT_SHARDS: usize = 64;
const EXACT_LATELY: u64 = 512;
const EXACT_LATELY_NVIDIA: u64 = 16_384;

/// Global-asking window before an idle [`exact`] view copy is evicted. Under
/// `VICTORY_NVIDIA` (`raw_twins=false`), ~2,300 exact views are asked per frame,
/// so `EXACT_LATELY` (512) evicted active per-frame views mid-frame (~500
/// reallocations/frame); `16_384` (~7 frames) keeps live views hot without
/// thrashing `EXACT_SPARE` / `MakeResident`.
fn exact_lately_for(nvidia_mode: bool) -> u64 {
    if nvidia_mode { EXACT_LATELY_NVIDIA } else { EXACT_LATELY }
}

fn exact_lately() -> u64 {
    exact_lately_for(victory_shader::emit::nvidia_mode())
}

struct ExactShard {
    map: BTreeMap<(u64, u64), (Arc<Shadow>, AtomicU64)>,
    misses: u64,
    cursor: Option<(u64, u64)>,
}

impl ExactShard {
    const fn new() -> Self {
        Self { map: BTreeMap::new(), misses: 0, cursor: None }
    }
}

static EXACT_TICK: AtomicU64 = AtomicU64::new(0);
static EXACT: [RwLock<ExactShard>; EXACT_SHARDS] = [const { RwLock::new(ExactShard::new()) }; EXACT_SHARDS];

fn exact_shard_index(address: u64, len: u64) -> usize {
    let mut x = address.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ len.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    (x as usize) & (EXACT_SHARDS - 1)
}

/// Evicts up to `budget` scanned entries from `shard` (starting at `shard.cursor`)
/// whose shadow is held only by the map and buffer and has not been asked for
/// within [`EXACT_LATELY`] global askings.
fn evict_exact_shard(shard: &mut ExactShard, now: u64, budget: usize) -> Vec<Arc<Shadow>> {
    if shard.map.is_empty() || budget == 0 {
        return Vec::new();
    }
    let mut gone_keys = Vec::new();
    let mut scanned = 0usize;
    let mut last_key = None;
    let start = shard.cursor;
    let lately = exact_lately();
    let should_evict = |shadow: &Arc<Shadow>, used: &AtomicU64| {
        used.load(Ordering::Relaxed) + lately <= now
            && Arc::strong_count(shadow) <= 1
            && crate::host::references(&shadow.buffer) <= 1
            && (mapped_idle_evictable(shadow.gpu_only, shadow.written.load(Ordering::Acquire))
                || !crate::texture::committed(shadow.start as *const u8, 1))
    };
    if let Some(after) = start {
        for (&k, (shadow, used)) in shard.map.range((std::ops::Bound::Excluded(after), std::ops::Bound::Unbounded)) {
            scanned += 1;
            last_key = Some(k);
            if should_evict(shadow, used) {
                gone_keys.push(k);
            }
            if scanned >= budget {
                break;
            }
        }
    }
    if scanned < budget {
        let end = match start {
            Some(bound) => std::ops::Bound::Included(bound),
            None => std::ops::Bound::Unbounded,
        };
        for (&k, (shadow, used)) in shard.map.range((std::ops::Bound::Unbounded, end)) {
            scanned += 1;
            last_key = Some(k);
            if should_evict(shadow, used) {
                gone_keys.push(k);
            }
            if scanned >= budget {
                break;
            }
        }
        if scanned < budget {
            last_key = None;
        }
    }
    shard.cursor = last_key;
    let mut evicted = Vec::with_capacity(gone_keys.len());
    for k in gone_keys {
        if let Some((shadow, _)) = shard.map.remove(&k) {
            evicted.push(shadow);
        }
    }
    evicted
}

/// Sweeps idle [`exact`] entries across all shards from the background sweep
/// thread (`let_go_idle`), keeping memory bounded and recycling resident
/// buffers without stalling `VICTORY_THIN` translation threads.
fn sweep_exact() {
    let now = EXACT_TICK.load(Ordering::Relaxed);
    if now < exact_lately() {
        return;
    }
    for lock in &EXACT {
        let len = lock.read().unwrap_or_else(|e| e.into_inner()).map.len();
        if len == 0 {
            continue;
        }
        let evicted = {
            let mut shard = lock.write().unwrap_or_else(|e| e.into_inner());
            let budget = shard.map.len();
            evict_exact_shard(&mut shard, now, budget)
        };
        for shadow in evicted {
            crate::host::retire(shadow);
        }
    }
}

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Minimum entries in one shard before inline bounded eviction runs on
    /// every `EVICT_STRIDE` misses (equivalent to 256 entries across 64 shards).
    const SHARD_MANY: usize = 4;
    const EVICT_STRIDE: u64 = 8;
    const EVICT_SCAN_BUDGET: usize = 32;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let now = EXACT_TICK.fetch_add(1, Ordering::Relaxed) + 1;
    let shard_idx = exact_shard_index(address, len);
    // Fast path: shared read lock (zero exclusive contention on hits).
    {
        let shard = EXACT[shard_idx].read().unwrap_or_else(|e| e.into_inner());
        if let Some((shadow, used)) = shard.map.get(&(address, len)) {
            used.store(now, Ordering::Relaxed);
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
    }
    let evicted = {
        let mut shard = EXACT[shard_idx].write().unwrap_or_else(|e| e.into_inner());
        if let Some((shadow, used)) = shard.map.get(&(address, len)) {
            used.store(now, Ordering::Relaxed);
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
        shard.misses += 1;
        if shard.map.len() >= SHARD_MANY && shard.misses.is_multiple_of(EVICT_STRIDE) {
            evict_exact_shard(&mut shard, now, EVICT_SCAN_BUDGET)
        } else {
            Vec::new()
        }
    };
    // Retire evicted exact shadows outside any shard lock so their buffers
    // safely recycle once active flights finish.
    for shadow in evicted {
        crate::host::retire(shadow);
    }
    // Create or reuse the host buffer OUTSIDE any shard lock so D3D12
    // resource creation / `MakeResident` waits never stall concurrent workers.
    // D3D12 committed buffers have a 64 KiB minimum allocation size anyway, so
    // unifying all small views into a 64 KiB bucket maximizes reuse from
    // `EXACT_SPARE` / `SHARED_RESIDENT_SPARE` (critical on NVIDIA where
    // `raw_twins=false`).
    let raw = len.next_multiple_of(256);
    let alloc = if raw <= 4 << 20 { raw.max(64 << 10).next_power_of_two() } else { raw };
    let (buffer, data) = take_exact_buffer(host()?, alloc, true)?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut made = Shadow::new(buffer, data, gpu, address, len);
    made.shared_cap = alloc;
    made.from_exact = alloc <= EXACT_SPARE_MAX_ONE;
    let made = Arc::new(made);
    let winner = {
        let mut shard = EXACT[shard_idx].write().unwrap_or_else(|e| e.into_inner());
        if let Some((existing, used)) = shard.map.get(&(address, len)) {
            used.store(now, Ordering::Relaxed);
            existing.used.store(crate::host::moment(), Ordering::Relaxed);
            existing.clone()
        } else {
            shard.map.insert((address, len), (made.clone(), AtomicU64::new(now)));
            EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
            OWN_MADE.fetch_add(1, Ordering::Relaxed);
            made
        }
    };
    Some(winner)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept: usize = EXACT.iter().map(|s| s.read().unwrap_or_else(|e| e.into_inner()).map.len()).sum();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, ask_window, cover, default_card_limits_mb, grid, holder, longest_tail,
        resolve_card_limits, tail_of, trimmed, window_of, window_victims,
    };

    #[test]
    fn window_budget_evicts_oldest_only_until_it_fits() {
        const M: u64 = 1 << 20;
        // Oldest first: 10, 20 and 30 MiB. Keeping 50 MiB must free only the
        // oldest copy (60 MiB left before, 50 MiB after).
        let entries = [(1u64, 10 * M, 1usize), (2, 20 * M, 2), (3, 30 * M, 3)];
        assert_eq!(window_victims(&entries, 50 * M), vec![0]);
        // A tighter cap takes the newest as well.
        assert_eq!(window_victims(&entries, 20 * M), vec![0, 1, 2]);
    }

    #[test]
    fn window_budget_counts_one_copy_under_several_keys_once() {
        const M: u64 = 1 << 20;
        // The first two entries are one copy; 50 MiB is live, not 80.
        // Without dedupe both would be picked to reach a 40 MiB cap.
        let entries = [(1u64, 30 * M, 7usize), (2, 30 * M, 7), (3, 20 * M, 8)];
        assert_eq!(window_victims(&entries, 40 * M), vec![0]);
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// Buffers' copies take their place on a small card run as one, unless
    /// told otherwise; any card may be told.
    #[test]
    fn buffers_come_before_textures_on_a_small_card() {
        assert!(super::buffers_first_for(None, true) && !super::buffers_first_for(None, false));
        assert!(!super::buffers_first_for(Some("0"), true));
        assert!(!super::buffers_first_for(Some(" 0 "), true));
        assert!(super::buffers_first_for(Some("1"), false));
        assert!(super::buffers_first_for(Some(" 1 "), false));
        // Any other value keeps the card's own answer.
        assert!(super::buffers_first_for(Some("yes"), true));
        assert!(!super::buffers_first_for(Some("yes"), false));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// The estimate of what smaller windows would leave out: below a tail's
    /// step for a window asked for without a length, outside the 1 MiB steps
    /// around the asks for the others; nothing for a window never asked.
    #[test]
    fn the_trim_estimate_follows_the_asks() {
        let cell = 0xd_1200_0000u64;
        // Asked without a length from 2.3 MiB in: the tail begins at 2.25.
        assert_eq!(trimmed(cell, WINDOW, cell + 0x24_cccc, cell + 0x25_0000, true), [0x24_0000, 0]);
        // With a length from 1.5 to 2.1 MiB: 1 to 3 MiB kept, 2 MiB left out.
        assert_eq!(trimmed(cell, WINDOW, cell + 0x18_0000, cell + 0x21_9999, false), [0, 0x20_0000]);
        // Asked to the cell's end: the last 3 MiB kept.
        assert_eq!(trimmed(cell, WINDOW, cell + 0x10_0001, cell + WINDOW, false), [0, 0x10_0000]);
        // Never asked (lowest above highest), or asks outside the window.
        assert_eq!(trimmed(cell, WINDOW, u64::MAX, 0, false), [0, 0]);
        assert_eq!(trimmed(cell, WINDOW, cell - 1, cell + 5, true), [0, 0]);
    }

    #[test]
    fn windows_go_sooner_once_there_are_many() {
        use super::{WINDOWS_MANY, window_idle_ms};
        // By free memory (five minutes with plenty of it) while they are few.
        assert_eq!(window_idle_ms(300_000, WINDOWS_MANY, 60), 300_000);
        // Many: after a minute, or sooner if memory is short.
        assert_eq!(window_idle_ms(300_000, WINDOWS_MANY + 1, 60), 60_000);
        assert_eq!(window_idle_ms(2_000, 8_368 << 20, 60), 2_000);
        // Off.
        assert_eq!(window_idle_ms(300_000, 8_368 << 20, 0), 300_000);
        // A turn at a time; what comes back stops it for a minute.
        let mut ruled = super::Ruled::default();
        assert!(ruled.turn(1_000) && !ruled.turn(2_999) && ruled.turn(3_000));
        ruled.gone.extend((0..20).map(|i| ((i, 1), 3_000)));
        assert!(!ruled.made((99, 1), 4_000), "never let go");
        assert!((0..8).all(|i| ruled.made((i, 1), 4_000)));
        assert!(!ruled.made((0, 1), 4_000), "once");
        assert!(ruled.turn(5_000), "eight are borne");
        assert!(ruled.made((8, 1), 14_001) && ruled.turn(15_000), "those of ten seconds ago do not count");
        assert!((9..17).all(|i| ruled.made((i, 1), 14_002)));
        assert!(!ruled.turn(74_001) && ruled.turn(74_002));
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }

    /// A root view that starts near its cell's 4 MiB line is named by a
    /// bridge over the line; any other by its cell, as before.
    #[test]
    fn a_root_view_near_a_cell_line_gets_a_window_over_it() {
        let (cell, reach) = (0xd_1200_0000u64, 1u64 << 20);
        let line = cell + WINDOW;
        let far = cell + 0x9000;
        assert_eq!(ask_window(far, far + 1, reach), (cell, WINDOW));
        let near = line - 560;
        assert_eq!(ask_window(near, near + 1, reach), (line - reach, 2 * reach));
        assert_eq!(ask_window(near, near + 1, 0), (cell, WINDOW));
        // Exactly `reach` before the line: still the cell.
        assert_eq!(ask_window(line - reach, line - reach + 1, reach), (cell, WINDOW));
        assert_eq!(ask_window(near, near + 1, 2 * WINDOW), (cell, 2 * WINDOW));
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers_read()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

/// The counts a copy found for `[address, address + len)` is valid at
/// ([`stamp`]): while they stay the same, a lookup there finds the same copy.
/// `None`: too wide to tell.
pub(crate) fn copies_stamp(address: u64, len: u64) -> Option<(u64, u64, u64)> {
    let (global, scoped) = stamp(address, len)?;
    Some((global, scoped, LOOSE_GONE.load(Ordering::Acquire)))
}

/// Buffers a thread found lately ([`lookup`]), by the stretch of title memory
/// where every ask finds that buffer: (start, reach, the buffer's end, the
/// counts of the stretch then, the copy) (`VICTORY_RECENT_FIND`, on). The
/// title's per-draw views lie at new offsets of a few big buffers each draw:
/// [`FOUND`], by ask, missed them all, and each went through the map's lock
/// and a dozen of its nodes (a sixth of the translating threads' time with
/// tables kept at the title's slots).
type Recent = (u64, u64, u64, (u64, u64), std::sync::Weak<Shadow>);

thread_local! {
    static RECENT: std::cell::RefCell<([Option<Recent>; 8], usize)> = const { std::cell::RefCell::new(([const { None }; 8], 0)) };
}

const fn recent_on() -> bool {
    true
}

/// The buffer a recent find says `[address, end)` is in, if nothing in its
/// stretch changed since.
fn recent(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if !recent_on() {
        return None;
    }
    let (start, reach, entry_end, at, weak) = RECENT.with(|r| {
        let r = r.borrow();
        r.0.iter()
            .flatten()
            .find(|(start, reach, entry_end, _, _)| *start <= address && address < *reach && end <= *entry_end)
            .cloned()
    })?;
    let _ = entry_end;
    if stamp(start, reach - start) != Some(at) {
        return None;
    }
    let shadow = weak.upgrade()?;
    // As [`found`]: whoever takes a copy out counts first.
    std::sync::atomic::fence(Ordering::SeqCst);
    (stamp(start, reach - start) == Some(at)).then_some(shadow)
}

/// Remembers that `[start, reach)` finds `shadow` (a buffer ending at
/// `entry_end`), under the map's read lock.
fn remember_recent(start: u64, reach: u64, entry_end: u64, shadow: &Arc<Shadow>) {
    if !recent_on() || reach <= start {
        return;
    }
    let Some(at) = stamp(start, reach - start) else {
        return;
    };
    RECENT.with(|r| {
        let mut r = r.borrow_mut();
        // The same stretch again: renewed in place.
        if let Some(slot) = r.0.iter_mut().find(|e| e.as_ref().is_some_and(|e| e.0 == start)) {
            *slot = Some((start, reach, entry_end, at, Arc::downgrade(shadow)));
            return;
        }
        let next = r.1;
        r.0[next] = Some((start, reach, entry_end, at, Arc::downgrade(shadow)));
        r.1 = (next + 1) % 8;
    });
}

#[cfg(test)]
mod held_tests {
    use super::{Arc, HELD, LOOSE_GONE, Ordering, find, find_with, let_go_held, register, unregister};

    /// Lends of this thread so far ([`super::Held::counts`]).
    fn lent() -> u64 {
        HELD.with(|h| h.borrow().counts[0])
    }

    /// Up to three tries (another test's change of a range that shares a
    /// count with this one's moves it too): whether one was lent `copy`.
    fn lends(address: u64, len: u64, copy: &Arc<super::Shadow>) -> bool {
        (0..3).any(|_| {
            let before = lent();
            find_with(address, len, |s| Arc::ptr_eq(s, copy)) == Some(true) && lent() == before + 1
        })
    }

    /// A translating thread lends the copy it found, the one `find` gives,
    /// holding it, until what the ask finds may have changed: a buffer let go,
    /// a window taken out. Letting go of what it holds leaves the copy to the
    /// tables alone.
    #[test]
    fn a_translating_thread_lends_what_it_found_until_it_may_have_changed() {
        if crate::host::host().is_none() {
            return;
        }
        crate::list::thin::translate_here(true);
        // Memory of our own, never freed: a buffer's, and memory outside buffers.
        let base = Box::leak(vec![0u8; 1 << 16].into_boxed_slice()).as_ptr() as u64;
        register(0x7e1d_0001, base, 1 << 16);
        let copy = find(base + 256, 64).unwrap();
        assert!(lends(base + 256, 64, &copy));
        // Held: the table's reference, this one, and the thread's.
        assert!(Arc::strong_count(&copy) >= 3);
        let_go_held();
        assert_eq!(Arc::strong_count(&copy), 2);
        // The buffer let go: what the thread held is not lent any more.
        let _ = find(base + 256, 64);
        unregister(0x7e1d_0001, base);
        assert_ne!(find_with(base + 256, 64, |s| Arc::ptr_eq(s, &copy)), Some(true));
        drop(copy);
        // A window outside buffers, until one is taken out.
        let loose = Box::leak(vec![0u8; 1 << 16].into_boxed_slice()).as_ptr() as u64;
        let window = find(loose + 64, 32).unwrap();
        assert!(window.window);
        assert!(lends(loose + 64, 32, &window));
        LOOSE_GONE.fetch_add(1, Ordering::SeqCst);
        let before = lent();
        assert_eq!(find_with(loose + 64, 32, |s| Arc::ptr_eq(s, &window)), Some(true));
        assert_eq!(lent(), before, "looked up again, not lent");
        let_go_held();
        crate::list::thin::translate_here(false);
    }

    #[test]
    fn nvidia_mode_caps_rebar_windows_by_vram() {
        assert_eq!(super::capped_mapped_most(1024, 8 * 1024, false), 1024 << 20);
        assert_eq!(super::capped_mapped_most(1024, 8 * 1024, true), 0);
        assert_eq!(super::capped_mapped_most(1024, 12 * 1024, true), 512 << 20);
        assert_eq!(super::capped_mapped_most(128, 12 * 1024, true), 128 << 20);
        assert_eq!(super::capped_mapped_most(1024, 16 * 1024, true), 1024 << 20);
        assert_eq!(super::capped_mapped_most(0, 16 * 1024, true), 0);
    }

    #[test]
    fn nvidia_mode_raises_12gb_card_buffer_cap_only_under_nvidia_mode() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::default_card_limits_mb_for(Some(11 * GIB), false), (16, 512));
        assert_eq!(super::default_card_limits_mb_for(Some(11 * GIB), true), (4, 1536));
        assert_eq!(super::default_card_limits_mb_for(Some(8 * GIB), true), (16, 512));
        assert_eq!(super::default_card_limits_mb_for(Some(16 * GIB), true), (4, 2048));
    }

    #[test]
    fn wc_no_back_rule_leaves_large_write_combined_card_copies_only() {
        const MIB: u64 = 1 << 20;
        assert!(!super::wc_no_back_applies(false, true, 174 * MIB, MIB));
        assert!(!super::wc_no_back_applies(true, false, 174 * MIB, MIB));
        assert!(!super::wc_no_back_applies(true, true, 256, MIB));
        assert!(super::wc_no_back_applies(true, true, MIB, MIB));
        assert!(super::wc_no_back_applies(true, true, 174 * MIB, MIB));
    }

    #[test]
    fn exact_lately_widens_only_under_nvidia_mode() {
        assert_eq!(super::exact_lately_for(false), super::EXACT_LATELY);
        assert_eq!(super::exact_lately_for(true), super::EXACT_LATELY_NVIDIA);
    }

    #[test]
    fn nvidia_mode_evicts_idle_vram_windows_when_cap_is_busy() {
        const MIB: u64 = 1 << 20;
        assert_eq!(super::vram_window_idle_ms(false, 512 * MIB, 512 * MIB, 1024 * MIB, 1024 * MIB), None);
        assert_eq!(super::vram_window_idle_ms(true, 100 * MIB, 512 * MIB, 200 * MIB, 1024 * MIB), None);
        assert_eq!(super::vram_window_idle_ms(true, 400 * MIB, 512 * MIB, 0, 1024 * MIB), Some(5_000));
        assert_eq!(super::vram_window_idle_ms(true, 0, 512 * MIB, 800 * MIB, 1024 * MIB), Some(5_000));
    }

    #[test]
    fn gpu_ro_skip_clips_readonly_subranges_only_under_nvidia_mode() {
        assert!(!super::gpu_ro_skip_for(false, false));
        assert!(!super::gpu_ro_skip_for(false, true));
        assert!(super::gpu_ro_skip_for(true, false));
        assert!(!super::gpu_ro_skip_for(true, true));
        let ro = [(0x376b_0000, 0x3910_0000), (0x4000_0000, 0x4100_0000)];
        assert_eq!(super::writable_subranges_from(&ro, 0x3910_0000, 0x0010_0000), None);
        assert_eq!(
            super::writable_subranges_from(&ro, 0x376b_0000, 0x0ae0_0000),
            Some(vec![(0x3910_0000, 0x4000_0000), (0x4100_0000, 0x424b_0000)])
        );
        assert_eq!(super::writable_subranges_from(&ro, 0x376b_0000, 0x0100_0000), Some(vec![]));
    }

    #[test]
    fn exact_spare_cap_shrinks_on_limited_host_ram_instead_of_disabling() {
        assert_eq!(super::exact_spare_most(false), super::EXACT_SPARE_MOST);
        assert_eq!(super::exact_spare_most(true), super::EXACT_SPARE_MOST_LIMITED);
        assert!(super::exact_spare_most(true) > 0);
        assert!(super::exact_spare_most(true) < super::exact_spare_most(false));
    }

    #[test]
    fn mapped_idle_eviction_never_drops_gpu_written_shadows() {
        assert!(super::mapped_idle_evictable(false, false));
        assert!(!super::mapped_idle_evictable(true, false));
        assert!(!super::mapped_idle_evictable(false, true));
        assert!(!super::mapped_idle_evictable(true, true));
    }
}
#[cfg(test)]
mod mapped_share_tests {
    use super::mapped_share_for;

    #[test]
    fn the_windows_stop_under_the_texture_line() {
        assert_eq!(mapped_share_for(85), 80);
        assert_eq!(mapped_share_for(70), 65);
        // Never above the 90 it was, never under 10.
        assert_eq!(mapped_share_for(97), 90);
        assert_eq!(mapped_share_for(12), 10);
    }
}

#[cfg(test)]
mod copy_filter_tests {
    use super::*;

    /// The [`block_hash`] calls made on this thread since the last call.
    fn hash_calls() -> u64 {
        HASH_CALLS.with(|calls| calls.replace(0))
    }

    #[test]
    fn block_hash_detects_single_bit_and_length_changes() {
        let base = [0xA5u8; BLOCK];
        let h_base = block_hash(&base);
        assert_eq!(h_base, block_hash(&base));

        // Flip every byte position across the full 256-byte block.
        for pos in [0, 1, 7, 8, 15, 31, 32, 63, 127, 128, 254, 255] {
            let mut mutated = base;
            mutated[pos] ^= 1;
            assert_ne!(block_hash(&mutated), h_base, "missed flip at byte {pos}");
        }

        // Tail-byte sensitivity on non-multiple-of-8 short blocks.
        let short = [0x3Cu8; 37];
        let h_short = block_hash(&short);
        for pos in [0, 7, 31, 32, 36] {
            let mut mutated = short;
            mutated[pos] ^= 0x80;
            assert_ne!(block_hash(&mutated), h_short, "missed short-block flip at byte {pos}");
        }
        assert_ne!(block_hash(&[0u8; 16]), block_hash(&[0u8; 24]));
    }

    #[test]
    fn only_whole_blocks_whose_record_matches_are_skipped() {
        let bytes = [0x5Au8; BLOCK];
        let epoch = filter_epoch_key(1);
        let hash = filter_hash(&bytes, epoch);
        assert_ne!(hash, 0, "a record is never 0, which means unknown");
        assert!(filter_skips(true, hash, hash));
        // A part of a block, or no record, or the bytes of another epoch: written.
        assert!(!filter_skips(false, hash, hash));
        assert!(!filter_skips(true, 0, hash));
        assert!(!filter_skips(true, hash, filter_hash(&bytes, filter_epoch_key(2))));
        assert_ne!(filter_hash(&bytes, epoch), filter_hash(&bytes, filter_epoch_key(2)));
        // Changed contents, or a changed length, are a changed block.
        let mut changed = bytes;
        changed[BLOCK / 2] ^= 1;
        assert!(!filter_skips(true, hash, filter_hash(&changed, epoch)));
        assert!(!filter_skips(true, hash, filter_hash(&bytes[..BLOCK - 1], epoch)));
    }

    #[test]
    fn copy_filter_mode_is_opt_in() {
        assert_eq!(copy_filter_mode(None), 0, "unset is off");
        for off in ["", "0", "false", "true", "on", "yes", "check ", "CHECK"] {
            assert_eq!(copy_filter_mode(Some(off)), 0, "{off:?} is not one of the two values");
        }
        assert_eq!(copy_filter_mode(Some("1")), 1);
        assert_eq!(copy_filter_mode(Some("check")), 2);
    }

    #[test]
    fn a_record_is_not_stored_once_the_epoch_moves() {
        let bytes = [0x5Au8; BLOCK];
        let raw_epoch = 9;
        let hash = filter_hash(&bytes, filter_epoch_key(raw_epoch));
        assert_eq!(filter_record(true, raw_epoch, raw_epoch, hash), hash);
        // Another path wrote the copy while the pass ran: its record would
        // name bytes the copy no longer holds, so 0 (unknown) is stored.
        assert_eq!(filter_record(true, raw_epoch, raw_epoch + 1, hash), 0);
        assert_eq!(filter_record(false, raw_epoch, raw_epoch, hash), 0, "a part-block has no record");
        assert!(!filter_skips(true, 0, hash), "0 means unknown, and nothing is skipped from it");
    }

    #[test]
    fn filtered_copy_writes_only_the_blocks_whose_contents_changed() {
        let len = 4 * BLOCK;
        let mut title = vec![0u8; len];
        let mut data = vec![0u8; len];
        let start = title.as_ptr() as u64;
        let shadow = Shadow::unbacked(start, data.as_mut_ptr(), len as u64, false);
        let (from, to) = (start as usize, start as usize + len);

        // The first copy records every block and writes all of it.
        assert_eq!(shadow.copy_filtered(from, to, false), Some(len));
        assert_eq!(data, title);

        // The copy's bytes change behind the filter's back: with title memory
        // the same, every block is skipped, so the changes stay.
        data.fill(0xAA);
        shadow.copy_filtered(from, to, false).unwrap();
        assert_eq!(data, vec![0xAA; len]);

        // Title memory changes in one block: only that block is written.
        title[..BLOCK].fill(0x11);
        shadow.copy_filtered(from, to, false).unwrap();
        assert_eq!(&data[..BLOCK], &title[..BLOCK]);
        assert_eq!(&data[BLOCK..], &vec![0xAA; len - BLOCK][..]);

        // Another path writing the copy makes the records stale: all of it is
        // written again.
        shadow.unfiltered();
        shadow.copy_filtered(from, to, false).unwrap();
        assert_eq!(data, title);

        // A skipped block that no longer matches the copy is caught and put
        // right in `check` mode.
        data[BLOCK..2 * BLOCK].fill(0xCC);
        shadow.copy_filtered(from, to, true).unwrap();
        assert_eq!(data, title);
    }

    #[test]
    fn a_filtered_copy_hashes_each_block_once() {
        let len = 4 * BLOCK;
        let title = vec![0u8; len];
        let mut data = vec![0u8; len];
        let start = title.as_ptr() as u64;
        let shadow = Shadow::unbacked(start, data.as_mut_ptr(), len as u64, false);
        let (from, to) = (start as usize, start as usize + len);

        hash_calls();
        shadow.copy_filtered(from, to, false).unwrap();
        assert_eq!(hash_calls(), 4, "each of the four blocks hashed once, not twice");

        // A pass that skips every block hashes each once too, to compare.
        hash_calls();
        shadow.copy_filtered(from, to, false).unwrap();
        assert_eq!(hash_calls(), 4);
    }

    #[test]
    fn the_filter_off_copies_like_the_plain_copy() {
        if copy_filter() != 0 {
            // The switch is set in this environment: nothing to compare to.
            return;
        }
        let len = 3 * BLOCK;
        let title = vec![0x11u8; len];
        let mut data = vec![0u8; len];
        let start = title.as_ptr() as u64;
        let shadow = Shadow::unbacked(start, data.as_mut_ptr(), len as u64, false);
        let (from, to) = (start as usize, start as usize + len);

        shadow.copy(from, to);
        assert_eq!(data, title);
        // Off: no filter records are allocated, and a copy of unchanged bytes
        // is still whole (no block is skipped).
        assert!(shadow.filter.get().is_none(), "off: no filter records are made");
        data.fill(0xAA);
        shadow.copy(from, to);
        assert_eq!(data, title);
        assert!(shadow.filter.get().is_none(), "off: still no filter records");
    }

    #[test]
    fn a_filtered_pass_declines_a_copy_another_path_holds() {
        let len = 2 * BLOCK;
        let title = vec![0u8; len];
        let mut data = vec![0u8; len];
        let start = title.as_ptr() as u64;
        let shadow = Shadow::unbacked(start, data.as_mut_ptr(), len as u64, false);
        let (from, to) = (start as usize, start as usize + len);

        // A path that holds the copy alone (`merge_under_writes`,
        // `placed_copy`): the pass must not record hashes it writes under.
        let held = shadow.merging.write().unwrap_or_else(|e| e.into_inner());
        assert_eq!(shadow.copy_filtered(from, to, false), None);
        drop(held);

        // Another filtered pass writes one block: a pass on a range that
        // shares it, even only in part, would race its record store.
        let claim = shadow.filter_blocks(0, BLOCK).unwrap();
        assert_eq!(shadow.copy_filtered(from + BLOCK / 2, to, false), None);
        assert_eq!(shadow.copy_filtered(from, from + BLOCK / 2, false), None);
        // A pass on blocks that lie apart runs beside it.
        assert!(shadow.copy_filtered(from + BLOCK, to, false).is_some());
        drop(claim);

        // Its blocks free: the pass goes ahead.
        assert_eq!(shadow.copy_filtered(from, to, false), Some(len));
    }

    #[test]
    fn filtered_passes_on_blocks_that_lie_apart_run_together() {
        let len = 2 * PIECE;
        let title = vec![0u8; len];
        let mut data = vec![0u8; len];
        let start = title.as_ptr() as u64;
        let shadow = Shadow::unbacked(start, data.as_mut_ptr(), len as u64, false);
        let (from, to) = (start as usize, start as usize + len);

        // One pass owns the first half's blocks; a pass on the second half
        // must run beside it (the parts of a big copy's refresh do).
        let claim = shadow.filter_blocks(0, PIECE).unwrap();
        let other = shadow.clone();
        let half = std::thread::spawn(move || other.copy_filtered(from + PIECE, to, false));
        assert_eq!(half.join().unwrap(), Some(PIECE));
        drop(claim);

        // The second half's blocks were recorded: a pass over the whole copy
        // writes the first half (unknown) and skips the second.
        data.fill(0xAA);
        assert_eq!(shadow.copy_filtered(from, to, false), Some(len));
        assert_eq!(&data[..PIECE], &title[..PIECE]);
        assert_eq!(&data[PIECE..], &vec![0xAA; PIECE][..]);
    }

    #[test]
    fn a_filtered_copy_changes_only_the_pieces_it_writes() {
        let len = 2 * PIECE;
        let mut title = vec![0u8; len];
        let mut data = vec![0u8; len];
        let start = title.as_ptr() as u64;
        let shadow = Shadow::unbacked(start, data.as_mut_ptr(), len as u64, false);
        let (from, to) = (start as usize, start as usize + len);
        let pieces = shadow.pieces(0, len).end;

        // A kept snapshot has a bit a piece: all of them current.
        shadow.kept.lock().unwrap_or_else(|e| e.into_inner()).0 = vec![true; pieces];

        // Every block written: no piece is current.
        shadow.copy_filtered(from, to, false).unwrap();
        assert!(
            shadow.kept.lock().unwrap_or_else(|e| e.into_inner()).0.iter().all(|current| !current),
            "a written block's piece is not current"
        );

        // Recorded now; the next pass skips every block and changes nothing.
        shadow.kept.lock().unwrap_or_else(|e| e.into_inner()).0.fill(true);
        shadow.copy_filtered(from, to, false).unwrap();
        assert!(
            shadow.kept.lock().unwrap_or_else(|e| e.into_inner()).0.iter().all(|current| *current),
            "a pass whose blocks all skipped leaves the snapshot current"
        );

        // One block of the first piece changes: only that piece is not
        // current, the second piece's blocks all skipped.
        let block = 3;
        title[block * BLOCK..(block + 1) * BLOCK].fill(0x77);
        shadow.copy_filtered(from, to, false).unwrap();
        let kept = shadow.kept.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!kept.0[0], "the piece holding the written block is not current");
        assert!(kept.0[1], "the piece whose blocks all skipped is still current");
    }
}
