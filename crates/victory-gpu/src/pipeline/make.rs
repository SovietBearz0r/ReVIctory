//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).
//!
//! Two things keep a budgeted drop from losing work for good, ported from
//! gamingwithhomie/larp commit c048b3a (GPL-3.0-or-later):
//!
//! - A pipeline whose loss lasts ([`Pending::lasting`]: a dispatch's results
//!   or a one-time decoration/LUT draw's targets, read by later passes and
//!   frames) is never budget-dropped: it gets the frame's budget and then a
//!   bounded lasting wait past it ([`wait_lasting`]). On by default.
//! - A pipeline that a budgeted wait has already dropped once waits past the
//!   budget on its next ask ([`wait_keep_once`],
//!   `VICTORY_PIPELINE_KEEP_ONCE_MS`), so a one-time draw the lasting list
//!   does not know can only be lost once. Off by default: a driver's compile
//!   can take many seconds and the wait holds the title's thread.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`].
    was_slow: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// The frame a draw or dispatch first asked for it ([`ready`]); `u64::MAX`
    /// before that. The lasting wait past the frame's budget is given only in
    /// that frame ([`wait_lasting`]): a program the title runs every frame asks
    /// again in the next one and loses one frame's output; one it runs once has
    /// no next frame.
    asked: AtomicU64,
    /// A wait within a frame's budget already dropped a draw or dispatch with
    /// this pipeline: on its next ask it waits past the budget when
    /// `VICTORY_PIPELINE_KEEP_ONCE_MS` is set ([`wait_keep_once`]), so a
    /// one-time draw unknown to [`Pending::lasting`] can only be lost once per
    /// pipeline, not forever (#335).
    dropped_once: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]).
    screen: bool,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
            // A masked twin (`Shader::masked`) has the title shader's hash: its form tells them
            // apart (the plain key stays as it was).
            if let Some(mask) = s.mask {
                key.update(b"masked");
                key.update(&mask.position_row.map_or(u64::MAX, u64::from).to_le_bytes());
            } else if let Some(rep) = crate::shader_replace::key_digest(&s.hash, s.stage) {
                key.update(b"replace");
                key.update(rep);
            }

        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        let made = OnceLock::new();
        if let Some(why) = left_out(&shaders) {
            tracing::info!(shaders = ?shaders, why, "host pipeline left out");
            let _ = made.set(None);
        }
        Pending {
            screen: graphics.as_ref().is_some_and(|g| g.screen_pass()),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            made,
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            asked: AtomicU64::new(u64::MAX),
            dropped_once: AtomicBool::new(false),
        }
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    fn computes(&self) -> bool {
        self.graphics.is_none()
    }

    /// Whether what a draw or dispatch with it would have written can be lost
    /// for good when it is dropped ([`wait_lasting`]): a dispatch's results are
    /// read by later passes and frames, and the title's one-time decoration
    /// bake and LUT integration draws write targets read for the rest of the
    /// run (black skin, crushed interiors, broken hair lighting).
    ///
    /// Ported from gamingwithhomie/larp commit c048b3a (GPL-3.0-or-later).
    fn lasting(&self) -> bool {
        !self.shaders.is_empty() && lasting(self.computes(), self.shaders.iter().map(|s| s.hash.as_str()))
    }

    /// Whether this pipeline is a non-lasting depth-tested world-geometry,
    /// depth-only, shadow-map, or quad-masked geometry pass eligible for
    /// non-blocking background compilation on first use.
    fn is_async_geometry(&self) -> bool {
        !self.lasting()
            && !self.screen
            && self
                .graphics
                .as_deref()
                .is_some_and(GraphicsState::is_depth_tested_geometry)
    }

    fn stall_kind(&self) -> &'static str {
        if self.computes() {
            "compute"
        } else if self.lasting() {
            "bake"
        } else if self
            .graphics
            .as_deref()
            .is_some_and(GraphicsState::is_depth_tested_geometry)
        {
            "graphics_depth"
        } else {
            "graphics_no_depth"
        }
    }

    fn make(&self) {
        // Not through `OnceLock::get_or_init`: a worker the driver's compiler
        // crashed under stays inside the call for good (see [`guard_start`]),
        // and anyone else asking would wait for it forever.
        if self.made.get().is_none() {
            let _ = super::library::take_last_backed();
            let made = if is_bad_key(&self.key) {
                SKIPPED_BAD.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(key = self.key, shaders = ?self.shaders, "not made: the driver's compiler crashed on it before");
                None
            } else {
                let _building = crate::timeline::span("pipeline: build a host pipeline");
                let began = Instant::now();
                let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
                let ms = began.elapsed().as_millis() as u64;
                super::library::note_time(&self.key, ms);
                if slow_log_ms().is_some_and(|limit| ms >= limit) {
                    // Timestamped like the presenter's fps lines, so a hitch
                    // in play can be matched with the pipeline behind it.
                    tracing::info!(
                        key = self.key,
                        ms,
                        screen = self.screen,
                        shaders = ?self.shaders,
                        "host pipeline took long to make (VICTORY_PIPELINE_SLOW_LOG_MS)"
                    );
                }
                made
            };
            let backed_on_disk = super::library::take_last_backed();
            if made.is_some()
                && should_release_unasked(self.computes(), self.screen, release_unasked_on(), backed_on_disk)
            {
                let (released, freed_slow) = {
                    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    try_release_unasked(self, &mut queue)
                };
                if freed_slow {
                    AVAILABLE.notify_all();
                }
                if released {
                    RELEASED_UNASKED.fetch_add(1, Ordering::Relaxed);
                    // Drop the live `ID3D12PipelineState` immediately on this
                    // worker thread; its compiled driver blob is already in the
                    // disk-backed `ID3D12PipelineLibrary` and will reload in
                    // ~0.3-1 ms if a draw ever asks for it.
                    drop(made);
                } else {
                    let _ = self.made.set(made);
                    KEPT_FOR_DRAWS.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                if made.is_some() {
                    if self.computes() {
                        KEPT_COMPUTE.fetch_add(1, Ordering::Relaxed);
                    } else {
                        KEPT_FOR_DRAWS.fetch_add(1, Ordering::Relaxed);
                    }
                }
                let _ = self.made.set(made);
            }
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Whether a pipeline made of these shaders loses work for good when a draw
/// or dispatch with it is dropped for the frame's budget
/// ([`Pending::lasting`]): a compute pipeline (its dispatches' results are
/// read by later passes and frames are all kept) or one whose draws write
/// one-time targets ([`crate::draw::BAKE_PIXEL_SHADERS`]).
///
/// Ported from gamingwithhomie/larp commit c048b3a (GPL-3.0-or-later).
fn lasting<'a>(computes: bool, hashes: impl Iterator<Item = &'a str>) -> bool {
    computes || hashes.into_iter().any(|hash| crate::draw::BAKE_PIXEL_SHADERS.contains(&hash))
}

/// Whether pre-warmed graphics pipelines that no draw has asked for yet are
/// dropped immediately after their compiled blob lands in the disk-backed
/// `ID3D12PipelineLibrary`. Auto-enabled only on RAM-constrained hosts
/// (`limited_host_ram()`); on 32+ GB desktops pre-warmed PSOs stay resident to
/// avoid mid-drive reload stalls (`VICTORY_PSO_RELEASE_UNASKED=1`/`0` overrides).
fn release_unasked_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_PSO_RELEASE_UNASKED") {
        Some(v) => v != "0",
        None => crate::residency::limited_host_ram(),
    })
}

fn should_release_unasked(computes: bool, screen: bool, release_on: bool, backed_on_disk: bool) -> bool {
    release_on && backed_on_disk && !computes && !screen
}

/// Under `QUEUE.lock()`, decides whether `p` is still unasked and, if so,
/// resets its queue state so a future draw re-queues it from the disk library.
/// Returns `(released, freed_slow_slot)`.
fn try_release_unasked(p: &Pending, queue: &mut Queue) -> (bool, bool) {
    if p.used.load(Ordering::Acquire) {
        return (false, false);
    }
    p.queue_state.store(NOT_QUEUED, Ordering::Release);
    let freed_slow = if p.was_slow.swap(false, Ordering::AcqRel) {
        queue.slow_now = queue.slow_now.saturating_sub(1);
        true
    } else {
        false
    };
    (true, freed_slow)
}

/// Pre-warmed graphics PSOs dropped right after landing in the pipeline library,
/// graphics/screen PSOs kept resident for draws, and compute PSOs kept resident.
static RELEASED_UNASKED: AtomicU64 = AtomicU64::new(0);
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);

/// From how many ms making one host pipeline is logged
/// (`VICTORY_PIPELINE_SLOW_LOG_MS`, 2000; `0` turns it off). Pipelines the
/// driver compiles fresh take 0.2 to 50 s, and the frames that need one
/// wait or leave its draws out meanwhile, so these lines name what was
/// being made when play hitched.
fn slow_log_ms() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = std::env::var("VICTORY_PIPELINE_SLOW_LOG_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(2000);
        (ms > 0).then_some(ms)
    })
}

/// Pipelines not made for being on the list of those the driver's compiler
/// crashes on.
static SKIPPED_BAD: AtomicU64 = AtomicU64::new(0);

/// The keys of the pipelines the driver's compiler crashed or hung on
/// (`warm-bad.txt` beside the pipeline library). Recorded entries use
/// `<key> fp=<fingerprint> ...` so older binaries still see the key in
/// column one while driver or translator changes retry them automatically;
/// bare `<key> ...` lines remain compatible and `#` begins a comment.
/// Loaded on first use; `VICTORY_WARM_BAD=0` leaves the file unread.
static BAD_KEYS: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);

fn bad_keys<R>(f: impl FnOnce(&mut std::collections::HashSet<String>) -> R) -> R {
    let mut keys = BAD_KEYS.lock().unwrap_or_else(|e| e.into_inner());
    let keys = keys.get_or_insert_with(|| {
        if super::known::bad_list_disabled() {
            return Default::default();
        }
        let listed = super::library::folder()
            .and_then(|d| std::fs::read_to_string(d.join(super::known::WARM_BAD_FILE)).ok())
            .unwrap_or_default();
        if listed.is_empty() {
            return Default::default();
        }
        super::known::parse_bad_keys(&listed, &super::known::fingerprint())
    });
    f(keys)
}

fn is_bad_key(key: &str) -> bool {
    bad_keys(|keys| keys.contains(key))
}

/// Whether the driver's compiler crashes are caught
/// (`VICTORY_COMPILER_GUARD=0`: not).
fn guard_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPILER_GUARD").is_none_or(|v| v != "0"))
}

/// Worker threads that can be told apart by the guard, over the run.
const MAX_SLOTS: usize = 128;
/// Per worker slot: its compile crashed (set in the handler), where.
static CRASHED: [AtomicBool; MAX_SLOTS] = [const { AtomicBool::new(false) }; MAX_SLOTS];
static FAULT_ADDR: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static FAULT_RIP: [AtomicU64; MAX_SLOTS] = [const { AtomicU64::new(0) }; MAX_SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// The event the handler signals (a Win32 handle).
static CRASH_EVENT: AtomicUsize = AtomicUsize::new(0);
/// What each slot's worker is making, and whether it takes passes over the
/// screen alone. Never locked by the handler.
static ACTIVE_JOBS: Mutex<Vec<Option<(Arc<Pending>, bool)>>> = Mutex::new(Vec::new());

thread_local! {
    /// This worker's slot (`usize::MAX`: none).
    static WORKER_SLOT: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    /// Whether this thread is inside the compile of a pipeline.
    static COMPILING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A worker's compile of `p`: noted for the guard while it lasts.
struct Compile {
    slot: usize,
}

impl Compile {
    fn begin(slot: usize, p: &Arc<Pending>, screens_only: bool) -> Compile {
        if slot < MAX_SLOTS && guard_on() {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if jobs.len() < MAX_SLOTS {
                jobs.resize(MAX_SLOTS, None);
            }
            jobs[slot] = Some((p.clone(), screens_only));
            COMPILING.set(true);
        }
        Compile { slot }
    }
}

impl Drop for Compile {
    fn drop(&mut self) {
        if COMPILING.replace(false) && self.slot < MAX_SLOTS {
            let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(self.slot) {
                *job = None;
            }
        }
    }
}

/// Installs the handler for the driver's compiler crashing (AMD's does on an
/// RX 9070 XT, and not on the same pipelines in every run: an access of the
/// first pages in `amdxc64.dll`) and the thread that deals with what it
/// left. The handler does the least there is: it notes where, signals, and
/// leaves the worker asleep for good. No allocation, no lock, no file: the
/// crash may have been under any of them. The watcher puts the pipeline on
/// the list of those left out (`warm-bad.txt`), says it is not made, gives
/// the worker's place in the counts back and starts another worker.
fn guard_start() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    use windows_sys::Win32::System::Threading::CreateEventW;
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !guard_on() {
        return;
    }
    ONCE.call_once(|| {
        // SAFETY: an unnamed auto-reset event, no security attributes.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            tracing::warn!("no event for the driver's compiler crashes: they are not caught");
            return;
        }
        CRASH_EVENT.store(event as usize, Ordering::Release);
        let spawned = std::thread::Builder::new().name("victory-pipeline-watch".into()).spawn(watch);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the driver's compiler crashes: they are not caught");
            return;
        }
        // SAFETY: a handler that lives as long as the process.
        unsafe {
            AddVectoredExceptionHandler(1, Some(compiler_crashed));
        }
        tracing::info!("the driver's compiler crashing on a worker is caught (VICTORY_COMPILER_GUARD=0: not)");
    });
}

/// The handler: a worker inside a compile read or wrote one of the first
/// pages. See [`guard_start`].
unsafe extern "system" fn compiler_crashed(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::System::Threading::{SetEvent, Sleep};
    const ACCESS_VIOLATION: i32 = 0xc000_0005_u32 as i32;
    const CONTINUE_SEARCH: i32 = 0;
    // SAFETY: the system passes a live record.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode != ACCESS_VIOLATION || record.NumberParameters < 2 || record.ExceptionInformation[1] >= 0x10000 {
        return CONTINUE_SEARCH;
    }
    if !COMPILING.try_with(|c| c.get()).unwrap_or(false) {
        return CONTINUE_SEARCH;
    }
    let slot = WORKER_SLOT.try_with(|s| s.get()).unwrap_or(usize::MAX);
    if slot >= MAX_SLOTS {
        return CONTINUE_SEARCH;
    }
    let _ = COMPILING.try_with(|c| c.set(false));
    FAULT_ADDR[slot].store(record.ExceptionInformation[1] as u64, Ordering::Relaxed);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the system passes a live context.
    FAULT_RIP[slot].store(unsafe { (*(*info).ContextRecord).Rip }, Ordering::Relaxed);
    CRASHED[slot].store(true, Ordering::Release);
    let event = CRASH_EVENT.load(Ordering::Acquire);
    if event != 0 {
        // SAFETY: the event lives as long as the process.
        unsafe { SetEvent(event as windows_sys::Win32::Foundation::HANDLE) };
    }
    loop {
        // SAFETY: a plain sleep.
        unsafe { Sleep(u32::MAX - 1) };
    }
}

/// The thread that deals with the workers the compiler crashed under.
fn watch() {
    use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
    loop {
        let event = CRASH_EVENT.load(Ordering::Acquire);
        // SAFETY: the event lives as long as the process.
        unsafe { WaitForSingleObject(event as windows_sys::Win32::Foundation::HANDLE, INFINITE) };
        for slot in 0..MAX_SLOTS {
            if CRASHED[slot].swap(false, Ordering::AcqRel) {
                lost(slot);
            }
        }
    }
}

/// The worker at `slot` is gone with the pipeline it was making.
fn lost(slot: usize) {
    let job = {
        let mut jobs = ACTIVE_JOBS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.get_mut(slot).and_then(Option::take)
    };
    let Some((p, screens_only)) = job else {
        return;
    };
    tracing::error!(
        key = p.key,
        shaders = ?p.shaders,
        rip = format_args!("{:#x}", FAULT_RIP[slot].load(Ordering::Relaxed)),
        address = format_args!("{:#x}", FAULT_ADDR[slot].load(Ordering::Relaxed)),
        "the driver's compiler crashed making a pipeline: it is left out, the worker is replaced"
    );
    let known = bad_keys(|keys| !keys.insert(p.key.clone()));
    if !known && let Some(dir) = super::library::folder() {
        use std::io::Write;
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(super::known::WARM_BAD_FILE));
        if let Ok(mut f) = file {
            let fingerprint = super::known::fingerprint();
            let reason = format!("ended the compiler in a run: {:?}", p.shaders);
            let _ = writeln!(f, "{}", super::known::format_bad_entry(&p.key, &fingerprint, &reason));
        }
    }
    let _ = p.made.set(None);
    if p.was_slow.swap(false, Ordering::Relaxed) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.slow_now = queue.slow_now.saturating_sub(1);
        AVAILABLE.notify_all();
    }
    {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    TOTAL_DONE.fetch_add(1, Ordering::Relaxed);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        drained();
    }
    if !spawn_worker(screens_only) {
        tracing::warn!("no worker to take the place of the one the compiler crashed under");
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads
/// (`VICTORY_PIPELINE_WAIT_MS`, 500; the overlay's menu changes it).
fn wait_budget() -> Duration {
    Duration::from_millis(crate::live::PIPELINE_WAIT_MS.get().max(0.0) as u64)
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// `VICTORY_PIPELINE_KEEP_ONCE_MS`: how long a pipeline that already lost a
/// draw or dispatch to a frame's budget may be waited for on its next ask,
/// past the budget (0 or unset: off, as before; the default). Off by default:
/// a pipeline the lasting list does not know can take a driver many seconds,
/// and waiting for it holds the title's thread.
fn parse_keep_once(raw: Option<&str>) -> Option<Duration> {
    let millis = raw?.trim().parse::<u64>().ok()?;
    (millis > 0).then(|| Duration::from_millis(millis))
}

fn keep_once() -> Option<Duration> {
    static ONCE: OnceLock<Option<Duration>> = OnceLock::new();
    *ONCE.get_or_init(|| {
        let budget = parse_keep_once(std::env::var("VICTORY_PIPELINE_KEEP_ONCE_MS").ok().as_deref());
        if let Some(budget) = budget {
            tracing::info!(
                budget_ms = budget.as_millis() as u64,
                "pipelines: one already dropped by a frame's budget waits past it on its next ask (VICTORY_PIPELINE_KEEP_ONCE_MS)"
            );
        }
        budget
    })
}

/// What a first use of a pipeline not made yet does ([`ready`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FirstUseWait {
    /// Within the frame's budget ([`wait`]); past it the draw or dispatch is
    /// dropped, as before.
    Budgeted,
    /// The frame's budget, then a bounded wait past it ([`wait_lasting`]):
    /// what its draws or dispatches write would be lost for good.
    Lasting,
    /// One bounded wait past the budget ([`wait_keep_once`]): a budgeted wait
    /// already dropped a draw or dispatch with this pipeline once.
    KeepOnce,
}

/// What a first use waits: a lasting pipeline is never budget-dropped (#335);
/// one a budgeted wait already dropped once waits past the budget on its next
/// ask when `keep_once` is set (off by default); the rest wait within the
/// budget.
///
/// Ported from gamingwithhomie/larp commit c048b3a (GPL-3.0-or-later).
fn first_use_wait(lasting: bool, dropped_once: bool, keep_once: bool) -> FirstUseWait {
    if lasting {
        FirstUseWait::Lasting
    } else if keep_once && dropped_once {
        FirstUseWait::KeepOnce
    } else {
        FirstUseWait::Budgeted
    }
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);
/// Monotonic count of pipelines queued for background compilation.
static TOTAL_QUEUED: AtomicU64 = AtomicU64::new(0);
/// Monotonic count of background pipeline compiles completed (succeeded, skipped, or lost).
static TOTAL_DONE: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Live background compile progress counters: `(waiting, total_queued, total_done)`.
pub(crate) fn progress() -> (u64, u64, u64) {
    (
        WAITING.load(Ordering::Relaxed),
        TOTAL_QUEUED.load(Ordering::Relaxed),
        TOTAL_DONE.load(Ordering::Relaxed),
    )
}

/// Whether depth-tested world-geometry, depth-only, shadow-map, and quad-mask
/// PSOs compile asynchronously without blocking the title thread on first use
/// (on by default; `VICTORY_ASYNC_GEOMETRY_PSO=0` or `VICTORY_WAIT_PIPELINES=1`
/// restores synchronous budgeted waits for all graphics PSOs).
fn async_geometry_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_ASYNC_GEOMETRY_PSO").is_none_or(|v| v != "0")
            && !std::env::var_os("VICTORY_WAIT_PIPELINES").is_some_and(|v| v == "1")
    })
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use. A losing budgeted drop never takes one-time work
/// that cannot be made again ([`first_use_wait`], #335).
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // Fast path: already resident (zero locks; one relaxed load once `used` is set).
    if let Some(made) = p.made.get() {
        if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
            super::library::note_used(&p.key);
        }
        return made.as_ref();
    }
    // Cold path: `start(p, REQUESTED)` sets `p.used` and checks `p.queue_state`
    // under `QUEUE.lock()`, serializing against `try_release_unasked` so a
    // pre-warmed PSO can never be dropped while a draw skips re-queuing it.
    let frame = crate::frame::current();
    // The lasting wait past the budget is for the frame it was first asked in
    // ([`wait_lasting`]): a pipeline asked for again in the next frame loses one
    // frame's output instead.
    let first_ask = p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked
            .compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok();
    start(p, REQUESTED);
    if p.is_async_geometry() && async_geometry_on() {
        return p.made.get()?.as_ref();
    }
    let lasting = p.lasting();
    match first_use_wait(lasting, p.dropped_once.load(Ordering::Relaxed), keep_once().is_some()) {
        FirstUseWait::Budgeted => {
            wait(p, frame);
            if p.made.get().is_none() {
                // This pipeline has now lost one draw or dispatch to a frame's
                // budget: with `VICTORY_PIPELINE_KEEP_ONCE_MS` set, its next
                // ask waits in full for it (below), so a one-time draw unknown
                // to [`Pending::lasting`] is lost once at most, not forever
                // (#335).
                p.dropped_once.store(true, Ordering::Relaxed);
            }
        }
        FirstUseWait::Lasting => {
            // The frame's budget first (a quick one is made at once, as
            // before); past it, the lasting wait.
            wait(p, frame);
            if p.made.get().is_none() && first_ask {
                wait_lasting(p, frame);
            }
        }
        FirstUseWait::KeepOnce => wait_keep_once(p, frame),
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    p.used.store(true, Ordering::Release);
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if p.made.get().is_none() && !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
    }
}

/// Shader hashes whose pipelines are left out in every build
/// (`VICTORY_LEAVE_OUT=<16 hex digits>[,..]`; unset/empty on AMD, set under
/// `-Nvidia` to skip the VFX triangle-clip heap defrag `02384a60fda6f2d0`
/// (`vfx_triangleClip:CS_DefragHeap_ComputeRelocations`) and heat-haze `731a39171b568298`
/// (`CS_IndirectApplyDiffusionInScattering_HeatHaze`, dark/warped silhouette blocks with
/// DLSS)).
fn parse_leave_out(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
        .collect()
}

fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| parse_leave_out(&std::env::var("VICTORY_LEAVE_OUT").unwrap_or_default()))
}

/// Tiled volumetric water lighting (`water_shading:CS_TransmissionVolumetrics_Tiled`
/// and `_Tiled_LocalLights`): single-wave64 compute shaders that only lower
/// via wave-wide fallback on 32-lane NVIDIA hosts, leaving dark rectangular
/// tile blocks along shores, around boats, and under bridges while costing
/// significant GPU time. Left out under `VICTORY_NVIDIA` on Wave32 hosts
/// unless `VICTORY_WATER_LIGHT=1` is explicitly set; AMD is untouched.
const WATER_LIGHT: [&str; 2] = ["5dc3b25986622949", "6f225b641c5b0708"];

fn water_light_left_out_for(nvidia_mode: bool, max_wave: u32, force_on: bool, hash: &str) -> bool {
    nvidia_mode && max_wave == 32 && !force_on && WATER_LIGHT.contains(&hash)
}

fn water_light_left_out(shaders: &[Arc<Shader>]) -> bool {
    static FORCE_ON: OnceLock<bool> = OnceLock::new();
    let force_on = *FORCE_ON.get_or_init(|| std::env::var_os("VICTORY_WATER_LIGHT").is_some_and(|v| v == "1"));
    let nvidia = victory_shader::emit::nvidia_mode();
    let max_wave = victory_shader::emit::host_settings()[0];
    shaders.iter().any(|s| water_light_left_out_for(nvidia, max_wave, force_on, s.hash.as_str()))
}

/// Strand-hair draws (`VS_HairStrandGeometry` x6, `PS_HairStrandGBuffer` x2,
/// `PS_HairStrandVBuffer` x1): on NVIDIA the driver compiler crashes on every
/// `CS_InterpolateStrands`, leaving strand positions unwritten so these draws
/// smear dark scribbles across characters and the frame while hair's painted
/// underlayer stays intact. Left out under `VICTORY_NVIDIA` unless
/// `VICTORY_STRAND_HAIR=1` is explicitly set; AMD is untouched.
const STRAND_HAIR: [&str; 9] = [
    "f9f378aa4d487320",
    "e38865315b050ed9",
    "643101624bd14159",
    "1df91ec81a678fd0",
    "ae6c164eea5aa84b",
    "43cfb5b69105e332",
    "0ce887704e52e51d",
    "4454eab1bf64eca9",
    "2d0cace65bc05bb2",
];

fn strand_hair_left_out_for(nvidia_mode: bool, force_on: bool, hash: &str) -> bool {
    nvidia_mode && !force_on && STRAND_HAIR.contains(&hash)
}

fn strand_hair_left_out(shaders: &[Arc<Shader>]) -> bool {
    static FORCE_ON: OnceLock<bool> = OnceLock::new();
    let force_on = *FORCE_ON.get_or_init(|| std::env::var_os("VICTORY_STRAND_HAIR").is_some_and(|v| v == "1"));
    let nvidia = victory_shader::emit::nvidia_mode();
    shaders.iter().any(|s| strand_hair_left_out_for(nvidia, force_on, s.hash.as_str()))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    let listed = leave_out();
    if !listed.is_empty() && shaders.iter().any(|s| listed.contains(&s.hash)) {
        return Some("named in VICTORY_LEAVE_OUT");
    }
    if water_light_left_out(shaders) {
        return Some("water tiled light on NVIDIA wave32 (dark tile blocks; VICTORY_WATER_LIGHT=1 runs it)");
    }
    if strand_hair_left_out(shaders) {
        return Some("strand-hair draw on NVIDIA (unwritten CS_InterpolateStrands; VICTORY_STRAND_HAIR=1 runs it)");
    }
    None
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Claims what remains of `frame`'s wait `budget` from `spent`.
/// A stale frame number (`frame < spent.0`) gets nothing instead of resetting
/// the newer frame's budget to be spent again.
fn take_frame_budget(spent: &mut (u64, Duration), frame: u64, budget: Duration, shared: bool) -> Duration {
    if spent.0 != u64::MAX && frame < spent.0 {
        return Duration::ZERO;
    }
    if spent.0 == u64::MAX || frame > spent.0 {
        *spent = (frame, Duration::ZERO);
    }
    let left = budget.saturating_sub(spent.1);
    if shared {
        spent.1 += left;
    }
    left
}

/// Waits until `p` is made or `left` has passed.
fn until_made(p: &Pending, left: Duration) {
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    let screen = p.screen && screens_first();
    let budget = if screen { screen_budget() } else { wait_budget() };
    if budget.is_zero() {
        return;
    }
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now); of the passes over the screen too.
    static SPENT: [Mutex<(u64, Duration)>; 2] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let spent_of = &SPENT[usize::from(screen)];
    let shared = shared_budget();
    let left = {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        take_frame_budget(&mut spent, frame, budget, shared)
    };
    if left.is_zero() {
        return;
    }
    let waiting = crate::timeline::span("pipeline: first use waits for a host pipeline");
    let started = Instant::now();
    until_made(p, left);
    let waited = started.elapsed().min(left);
    waiting.end();
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            key = p.key,
            ms = waited.as_millis() as u64,
            kind = p.stall_kind(),
            rts = p.graphics.as_deref().map_or(0, |g| g.targets.NumRenderTargets),
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    } else if waited >= Duration::from_millis(50) {
        tracing::info!(
            key = p.key,
            ms = waited.as_millis() as u64,
            kind = p.stall_kind(),
            rts = p.graphics.as_deref().map_or(0, |g| g.targets.NumRenderTargets),
            frame,
            being_made = self::waiting(),
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "pipeline compile wait stalled frame"
        );
    }
    {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

/// What all of a frame's lasting waits past its budget may take
/// ([`wait_lasting`]). Below the title's 30 s watchdog, as [`screen_budget`].
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// A lasting wait takes a quarter of the time that passes past the budget,
/// up to this, as a bank: later one-time work (a character baked as it streams
/// in) still finds some, and no frame is held for more than a quarter of any
/// long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// The frame `frame_spent` is of, what its lasting waits took of the frame's
/// [`LASTING_FRAME`], and what is banked and when that was last counted.
struct LastingSpent {
    frame: u64,
    frame_spent: Duration,
    bank: Option<(Duration, Instant)>,
}

impl LastingSpent {
    const fn new() -> LastingSpent {
        LastingSpent { frame: u64::MAX, frame_spent: Duration::ZERO, bank: None }
    }
}

/// The bank available after `since`: a quarter of the time that passed, up to
/// [`LASTING_BANK`].
fn lasting_room(banked: Duration, since: Duration) -> Duration {
    (banked + since / 4).min(LASTING_BANK)
}

/// Claims what a lasting wait of `frame` may take of `spent`, and takes it.
/// Ported from gamingwithhomie/larp commit c048b3a (GPL-3.0-or-later).
fn take_lasting_budget(spent: &mut LastingSpent, frame: u64, now: Instant) -> Duration {
    if spent.frame != frame {
        (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
    }
    let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
    let room = lasting_room(banked, now.saturating_duration_since(at));
    spent.bank = Some((room, now));
    let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
    spent.frame_spent += left;
    if let Some((banked, _)) = spent.bank.as_mut() {
        *banked = banked.saturating_sub(left);
    }
    left
}

/// Gives back what a lasting wait of `frame` did not use of `left`.
fn give_back_lasting(spent: &mut LastingSpent, frame: u64, left: Duration, waited: Duration) {
    if spent.frame == frame {
        spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
    }
    if let Some((banked, _)) = spent.bank.as_mut() {
        *banked = (*banked + (left - waited)).min(LASTING_BANK);
    }
}

/// Lasting waits that ended with the pipeline made, those that did not, and
/// their milliseconds.
static LASTING_WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Waits for `p` past the frame's budget ([`wait`]) when what its draw or
/// dispatch writes would be lost for good ([`Pending::lasting`]): up to
/// [`LASTING_FRAME`] for all of a frame's such waits together, and what is
/// banked ([`LASTING_BANK`]), so no frame is held anywhere near the title's
/// watchdog.
///
/// Ported from gamingwithhomie/larp commit c048b3a (GPL-3.0-or-later). LARP
/// makes a graphics pipeline on the waiting thread here ([`Pending::make`]
/// equivalent); ours leaves that to the workers and only puts `p` ahead of the
/// queue they take from ([`Queue::bump`]).
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let waiting = crate::timeline::span("pipeline: one-time pipeline waits past the frame's budget");
    static SPENT: Mutex<LastingSpent> = Mutex::new(LastingSpent::new());
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        take_lasting_budget(&mut spent, frame, Instant::now())
    };
    if left.is_zero() {
        waiting.end();
        return;
    }
    bump(p);
    let started = Instant::now();
    until_made(p, left);
    let waited = started.elapsed().min(left);
    waiting.end();
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        give_back_lasting(&mut spent, frame, left, waited);
    }
    let kept = p.made.get().is_some();
    LASTING_WAITS[0].fetch_add(u64::from(kept), Ordering::Relaxed);
    LASTING_WAITS[1].fetch_add(u64::from(!kept), Ordering::Relaxed);
    LASTING_WAITS[2].fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
}

/// Waits for `p` past the frame's budget when a budgeted wait already dropped a
/// draw or dispatch with it ([`FirstUseWait::KeepOnce`]), bounded by
/// `VICTORY_PIPELINE_KEEP_ONCE_MS` (off by default).
///
/// Ported from gamingwithhomie/larp commit c048b3a (GPL-3.0-or-later), which
/// waits in full where the title's watchdog is fed; ours bounds the wait, as a
/// driver's compile can take many seconds.
fn wait_keep_once(p: &Arc<Pending>, frame: u64) {
    let Some(budget) = keep_once() else { return };
    // The frame the budget belongs to, and what was waited of it (or is taken
    // by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let shared = shared_budget();
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        take_frame_budget(&mut spent, frame, budget, shared)
    };
    if left.is_zero() {
        return;
    }
    let waiting = crate::timeline::span("pipeline: a one-time pipeline kept after a budgeted drop");
    let started = Instant::now();
    until_made(p, left);
    let waited = started.elapsed().min(left);
    waiting.end();
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if std::env::var_os("VICTORY_PIPELINE_SLOW").is_some_and(|v| v == "0") {
            usize::MAX
        } else {
            (worker_count(
                None,
                std::thread::available_parallelism().map_or(2, |n| n.get()),
                crate::host::total_physical_ram_gib(),
            ) / 4)
            .max(1)
        }
    })
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, slow_limit() != usize::MAX && super::library::slow(&p.key))
    }

    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED && p.screen && screens_first() {
            self.screen.push_back(p.clone());
        } else if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if slow {
            self.slow.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    /// Puts `p`, asked for and not taken by a worker yet, at the front of the
    /// queue a worker takes from: a lasting wait would otherwise be spent
    /// behind the hundreds of pipelines the title asked for before it
    /// ([`wait_lasting`]). Its earlier place in the queue is dropped: a second
    /// entry would let two workers take it and make it twice.
    fn bump(&mut self, p: &Arc<Pending>) {
        if p.queue_state.load(Ordering::Relaxed) != REQUESTED {
            return;
        }
        let list = if p.screen && screens_first() {
            &mut self.screen
        } else {
            &mut self.requested
        };
        list.retain(|queued| !Arc::ptr_eq(queued, p));
        list.push_front(p.clone());
    }

    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        // An early entry can have been promoted and claimed already.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        };
        let mut p = self.screen.pop_front();
        if p.is_none() && !screens_only {
            p = self.requested.pop_front().or_else(|| unclaimed(&mut self.early));
            if p.is_none() && self.slow_now < slow_limit {
                p = unclaimed(&mut self.slow);
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                }
            }
        }
        let p = p?;
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Puts `p` at the front of the queue a worker takes from ([`Queue::bump`]).
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    queue.bump(p);
    AVAILABLE.notify_all();
}

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes, `used` promotion for `REQUESTED`, and worker claims
/// happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if priority == EARLY && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if priority == REQUESTED && !p.used.swap(true, Ordering::AcqRel) {
            super::library::note_used(&p.key);
        }
        if p.queue_state.swap(MAKING, Ordering::AcqRel) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let first_use = {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let first_use = priority == REQUESTED && !p.used.swap(true, Ordering::AcqRel);
        if p.made.get().is_none()
            && let Some(new) = queue.push(p, priority)
        {
            if new {
                TOTAL_QUEUED.fetch_add(1, Ordering::Relaxed);
                PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
            }
            // (One woken could be a worker that takes passes over the screen
            // alone: it would leave the pipeline to nobody.)
            AVAILABLE.notify_all();
        }
        first_use
    };
    if first_use {
        super::library::note_used(&p.key);
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

/// Effective concurrency limit for `slow` early pipelines. On NVIDIA
/// (`VICTORY_NVIDIA`), once a persisted pipeline library blob is loaded,
/// entries in `slow-pipelines.txt` are cached library loads rather than cold
/// multi-second compiles, so lifting the quarter-worker cap once `early` is
/// empty lets all workers finish startup 4x faster instead of idling 75% of
/// the pool. Unchanged when `VICTORY_NVIDIA` is off or on a cold cache.
fn effective_slow_limit(base_limit: usize, _nvidia_mode: bool, has_loaded_blob: bool) -> usize {
    if has_loaded_blob { usize::MAX } else { base_limit }
}

fn next(screens_only: bool) -> Arc<Pending> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let limit = effective_slow_limit(
            slow_limit(),
            victory_shader::emit::nvidia_mode(),
            super::library::has_loaded_blob(),
        );
        if let Some(p) = queue.pop(screens_only, limit) {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// How many workers make pipelines: an asked count (`VICTORY_PIPELINE_WORKERS`,
/// 1 to 64), else [`default_workers_for`] (the logical processors and the PC's
/// installed RAM). An asked count is never capped by RAM. The workers run below
/// the title's own threads, and a cold cache queues hundreds at once.
///
/// Upstream LARP `e168b47` also keeps a larger count while the title is held at
/// its menu (`hold_workers_for`, leaving the extra workers when the hold ends).
/// Our pipeline has no menu-hold signal to hook: its workers start on the
/// title's first pipeline creation and take work as draws and dispatches ask
/// for it, so there is no held count here (and no priority raise to go with it;
/// the workers already run at or below below-normal, [`spawn_worker`]).
fn worker_count(asked: Option<usize>, processors: usize, total_ram_gib: Option<u64>) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None => default_workers_for(processors, total_ram_gib),
    }
}

/// What `VICTORY_PIPELINE_WORKERS` asks for, if anything: a count (1 to 64,
/// ours), or upstream LARP `e168b47`'s words for a share of the processors
/// (`low`, `medium`/`med`, `high`, `max`/`full`, as `LARP_PRELOAD_THREADS`
/// takes them). Words are relative to the processors alone, never to RAM: the
/// switch is the caller saying it knows better. Anything else is no answer,
/// and the default applies.
fn asked_workers(value: Option<&str>, processors: usize) -> Option<usize> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((processors / 4).max(1)),
        Some("medium" | "med") => Some((processors / 2).max(2)),
        Some("high") => Some((processors * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(processors.clamp(2, 32)),
        Some(n) => n.parse().ok().map(|n: usize| n.clamp(1, 64)),
        None => None,
    }
}

/// Default pipeline compiler worker count: our processor share (two thirds of
/// the logical processors, 2 to 16) capped by physical RAM, so that concurrent
/// D3D12 driver compiles (about 400-600 MB of working set each) do not exhaust
/// memory or thrash the pagefile on a 16-32 GiB PC.
///
/// The processor share is ours as it was; the memory cap and the shape (the
/// lower of the two, never below 2) follow upstream LARP `e168b47`'s
/// `default_workers_for` and `memory_cap`. Upstream measured a 12-thread,
/// 32 GiB PC: 12 workers made the whole set anew with 11.5 GB private at most
/// and 13 GB of the PC's memory still free; the cap by installed memory is
/// what lets that many compile at once.
fn default_workers_for(logical: usize, total_ram_gib: Option<u64>) -> usize {
    let processors = (logical * 2 / 3).clamp(2, 16);
    processors.min(memory_cap(total_ram_gib)).max(2)
}

/// The most workers a PC's installed RAM lets compile at once, in GiB (rounded
/// down by [`crate::host::total_physical_ram_gib`]): upstream LARP `e168b47`'s
/// `memory_cap`, thresholds included.
///
/// An unreadable query counts as a modest PC (8), not as unlimited: the point
/// of the cap is to keep a machine whose memory we cannot see from being
/// over-committed. (A PC sold with n GiB reports a little under it, 31 for 32.)
fn memory_cap(total_ram_gib: Option<u64>) -> usize {
    match total_ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let processors = std::thread::available_parallelism().map_or(2, |n| n.get());
        let total_ram_gib = crate::host::total_physical_ram_gib();
        let asked_value = std::env::var("VICTORY_PIPELINE_WORKERS").ok();
        let asked = asked_workers(asked_value.as_deref(), processors);
        let workers = worker_count(asked, processors, total_ram_gib);
        tracing::info!(workers, processors, total_ram_gib = ?total_ram_gib, asked = ?asked, "pipeline workers");
        let screens = if screens_first() { SCREEN_WORKERS } else { 0 };
        guard_start();
        for i in 0..workers + screens {
            if spawn_worker(i >= workers) {
                running = true;
            }
        }
        running
    })
}

/// Starts one worker: one for passes over the screen alone, or one of the
/// others.
fn spawn_worker(screens_only: bool) -> bool {
    let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name(format!("victory-pipelines-{slot}"))
        .spawn(move || {
            WORKER_SLOT.set(slot);
            // Below the title's own threads (loading, recording),
            // and the streaming one, which is below normal itself
            // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
            // (Upstream `e168b47` raises the workers to normal while the title
            // is held at its menu; we have no such hold signal, so no raise.)
            let lowest = !screens_only && std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let priority = if lowest { THREAD_PRIORITY_LOWEST } else { THREAD_PRIORITY_BELOW_NORMAL };
                let _ = SetThreadPriority(GetCurrentThread(), priority);
            }
            loop {
                let p = next(screens_only);
                {
                    // (If the compiler crashes in here this thread never
                    // returns: `lost` does what follows for it.)
                    let _compile = Compile::begin(slot, &p, screens_only);
                    p.make();
                }
                if p.was_slow.swap(false, Ordering::AcqRel) {
                    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                    queue.slow_now = queue.slow_now.saturating_sub(1);
                    AVAILABLE.notify_all();
                }
                TOTAL_DONE.fetch_add(1, Ordering::Relaxed);
                if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                    drained();
                } else {
                    super::library::save(false);
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "no pipeline worker");
        false
    } else {
        true
    }
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            released_unasked = RELEASED_UNASKED.load(Ordering::Relaxed),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            lasting_waits_kept = LASTING_WAITS[0].load(Ordering::Relaxed),
            lasting_waits_lost = LASTING_WAITS[1].load(Ordering::Relaxed),
            lasting_wait_ms = LASTING_WAITS[2].load(Ordering::Relaxed),
            "host pipelines all made"
        );
        tracing::info!("{}", super::library::paths_line());
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The count policy as a truth table: logical processors x installed GiB ->
    /// workers. The default is the lower of our processor share (two thirds,
    /// 2 to 16) and upstream `e168b47`'s memory cap, never below 2; RAM never
    /// raises the count.
    #[test]
    fn the_default_worker_count_is_a_truth_table_of_processors_and_ram() {
        // (logical processors, installed GiB (None: unreadable), workers)
        let cases = [
            (1, Some(8), 2),    // the share alone is already 2
            (4, Some(8), 2),    // 2 by the processors, 4 by the memory
            (8, Some(8), 4),    // 5 by the processors, 4 by the memory
            (8, Some(16), 4),   // 16 GiB or less: 4
            (12, Some(15), 4),  // a 16 GiB PC reports 15
            (12, Some(17), 6),  // 17-24 GiB: 6
            (12, Some(24), 6),
            (12, Some(25), 8),  // 25-32 GiB: 12, so the share (8) wins
            (12, Some(31), 8),  // a 32 GiB PC reports 31
            (12, Some(32), 8),
            (12, Some(33), 8),  // 33-64 GiB: 16, the share (8) still wins
            (12, Some(63), 8),
            (12, Some(64), 8),
            (12, Some(65), 8),  // above 64 GiB: 24, the share still wins
            (20, Some(32), 12), // 13 by the processors, 12 by the memory
            (24, Some(31), 12), // 16 by the processors, 12 by the memory
            (24, Some(64), 16), // 16 by the processors, 16 by the memory
            (32, Some(64), 16), // the share is 21, capped at 16
            (32, Some(65), 16),
            (64, Some(128), 16), // a big CPU keeps our 16, as before
            (12, None, 8),       // unreadable: a modest PC, as upstream
            (4, None, 2),
            (24, Some(8), 4), // 16 by the processors, 4 by the memory
        ];
        for (logical, ram, workers) in cases {
            assert_eq!(
                default_workers_for(logical, ram),
                workers,
                "{logical} processors, {ram:?} GiB"
            );
            // The memory cap may lower the share but never raise it, and the
            // count never falls below 2.
            assert!(default_workers_for(logical, ram) >= 2);
            assert!(default_workers_for(logical, ram) <= (logical * 2 / 3).clamp(2, 16));
        }
    }

    /// Upstream `e168b47`'s `memory_cap` thresholds, and an unreadable query
    /// treated as a modest PC rather than as unlimited.
    #[test]
    fn the_memory_cap_follows_upstreams_thresholds() {
        assert_eq!(memory_cap(Some(0)), 4);
        assert_eq!(memory_cap(Some(16)), 4);
        assert_eq!(memory_cap(Some(17)), 6);
        assert_eq!(memory_cap(Some(24)), 6);
        assert_eq!(memory_cap(Some(25)), 12);
        assert_eq!(memory_cap(Some(32)), 12);
        assert_eq!(memory_cap(Some(33)), 16);
        assert_eq!(memory_cap(Some(64)), 16);
        assert_eq!(memory_cap(Some(65)), 24);
        assert_eq!(memory_cap(Some(255)), 24);
        assert_eq!(memory_cap(None), 8);
    }

    /// An asked count is never capped by RAM, and ours still goes to 64.
    #[test]
    fn an_asked_count_is_not_capped_by_ram() {
        assert_eq!(worker_count(Some(20), 24, Some(8)), 20);
        assert_eq!(worker_count(Some(64), 4, None), 64);
        assert_eq!(worker_count(Some(0), 24, Some(8)), 1);
        assert_eq!(worker_count(None, 24, Some(8)), 4);
    }

    /// `VICTORY_PIPELINE_WORKERS` takes a count (1 to 64) or upstream
    /// `e168b47`'s `low|medium|high|max` words, the words as shares of the
    /// processors alone.
    #[test]
    fn the_switch_takes_upstreams_words_or_a_count() {
        assert_eq!(asked_workers(None, 24), None);
        assert_eq!(asked_workers(Some("low"), 24), Some(6));
        assert_eq!(asked_workers(Some("medium"), 24), Some(12));
        assert_eq!(asked_workers(Some("med"), 12), Some(6));
        assert_eq!(asked_workers(Some("high"), 24), Some(18));
        assert_eq!(asked_workers(Some(" high "), 12), Some(9));
        assert_eq!(asked_workers(Some("max"), 24), Some(24));
        assert_eq!(asked_workers(Some("FULL"), 64), Some(32));
        assert_eq!(asked_workers(Some("20"), 24), Some(20));
        assert_eq!(asked_workers(Some("0"), 24), Some(1));
        assert_eq!(asked_workers(Some("999"), 24), Some(64));
        // Not a spelling or a number: no answer, so the default applies.
        assert_eq!(asked_workers(Some("many"), 24), None);
        assert_eq!(asked_workers(Some(""), 24), None);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        // A loaded runner may take seconds to hand the work to a worker.
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(60) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A pipeline the compiler crashed on is not made again: no compile.
    #[test]
    fn a_pipeline_on_the_bad_list_is_not_compiled() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "bad-pipeline-test".to_owned();
        bad_keys(|keys| keys.insert(p.key.clone()));
        let before = SKIPPED_BAD.load(Ordering::Relaxed);
        p.make();
        assert!(matches!(p.made.get(), Some(None)));
        assert!(SKIPPED_BAD.load(Ordering::Relaxed) > before);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    #[test]
    fn stale_frame_does_not_reset_wait_budget() {
        let budget = Duration::from_millis(500);
        let mut spent = (u64::MAX, Duration::ZERO);
        assert_eq!(take_frame_budget(&mut spent, 10, budget, true), budget);
        assert_eq!(spent, (10, budget));
        // An older frame arriving late gets nothing and leaves frame 10 intact.
        assert_eq!(take_frame_budget(&mut spent, 9, budget, true), Duration::ZERO);
        assert_eq!(spent, (10, budget));
        assert_eq!(take_frame_budget(&mut spent, 10, budget, true), Duration::ZERO);
        // Advancing to frame 11 grants a fresh budget.
        assert_eq!(take_frame_budget(&mut spent, 11, budget, true), budget);
        assert_eq!(spent, (11, budget));
    }

    #[test]
    fn loaded_blob_lifts_slow_worker_cap_for_all_vendors() {
        assert_eq!(effective_slow_limit(4, false, true), usize::MAX);
        assert_eq!(effective_slow_limit(4, false, false), 4);
        assert_eq!(effective_slow_limit(4, true, false), 4);
        assert_eq!(effective_slow_limit(4, true, true), usize::MAX);
    }

    #[test]
    fn water_light_and_leave_out_stay_gated_to_nvidia_wave32() {
        assert!(!water_light_left_out_for(false, 32, false, "5dc3b25986622949"));
        assert!(!water_light_left_out_for(true, 64, false, "5dc3b25986622949"));
        assert!(!water_light_left_out_for(true, 32, true, "5dc3b25986622949"));
        assert!(water_light_left_out_for(true, 32, false, "5dc3b25986622949"));
        assert!(water_light_left_out_for(true, 32, false, "6f225b641c5b0708"));
        assert!(!water_light_left_out_for(true, 32, false, "731a39171b568298"));
        assert_eq!(
            parse_leave_out("02384a60fda6f2d0, 731A39171B568298, invalid, short"),
            vec!["02384a60fda6f2d0".to_owned(), "731a39171b568298".to_owned()]
        );
    }

    #[test]
    fn unasked_release_policy_keeps_compute_screen_and_unbacked_pipelines() {
        // Pre-warmed non-screen graphics PSO backed on disk: eligible for release.
        assert!(should_release_unasked(false, false, true, true));
        // Compute pipelines stay resident.
        assert!(!should_release_unasked(true, false, true, true));
        // Screen-pass graphics pipelines stay resident.
        assert!(!should_release_unasked(false, true, true, true));
        // Disabled switch keeps everything resident.
        assert!(!should_release_unasked(false, false, false, true));
        // Unbacked compile (cache disabled or StorePipeline failed) stays resident.
        assert!(!should_release_unasked(false, false, true, false));
    }

    #[test]
    fn releasing_unasked_resets_queue_and_slow_slot_for_later_draw() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&p, EARLY, true), Some(true));
        let popped = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&popped, &p));
        assert_eq!(queue.slow_now, 1);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), MAKING);

        // Unasked worker finishes: resets queue_state and releases the slow slot.
        assert_eq!(try_release_unasked(&p, &mut queue), (true, true));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(queue.slow_now, 0);
        assert!(!p.was_slow.load(Ordering::Relaxed));

        // A later draw marks it used and re-queues it as REQUESTED cleanly.
        assert!(!p.used.swap(true, Ordering::AcqRel));
        assert_eq!(queue.push(&p, REQUESTED), Some(true));
        let popped = queue.pop(false, 1).unwrap();
        assert!(Arc::ptr_eq(&popped, &p));
        // Now that `used` is true, `try_release_unasked` refuses to drop it.
        assert_eq!(try_release_unasked(&p, &mut queue), (false, false));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), MAKING);
    }

    /// A lasting pipeline is never budget-dropped, and one a budgeted wait
    /// already dropped waits past the budget its next ask only when the switch
    /// is on (#335).
    #[test]
    fn a_lasting_pipeline_is_never_budget_dropped() {
        use FirstUseWait::*;
        assert_eq!(first_use_wait(true, false, false), Lasting);
        assert_eq!(first_use_wait(true, false, true), Lasting);
        // (A lasting pipeline is not put through the dropped-once path either.)
        assert_eq!(first_use_wait(true, true, true), Lasting);
        // One a budgeted wait dropped once: the full wait only when opted in.
        assert_eq!(first_use_wait(false, true, false), Budgeted);
        assert_eq!(first_use_wait(false, true, true), KeepOnce);
        // Nothing dropped yet: the frame's budget.
        assert_eq!(first_use_wait(false, false, false), Budgeted);
        assert_eq!(first_use_wait(false, false, true), Budgeted);
    }

    /// The lasting list is the compute pipelines and the one-time decoration /
    /// LUT pixel shaders of the title (#335), by the hashes the frame listings
    /// print; the 4 that choose the draws uploading their textures ahead stay
    /// as they were.
    #[test]
    fn lasting_covers_compute_pipelines_and_the_one_time_pixel_shaders() {
        assert!(lasting(true, std::iter::empty()));
        // The title's own names, from `known-shaders.bin` of this build.
        let one_time = [
            // PS_BakeDecorations_0000_b1e4d949
            "c0a7fe77b1862e10",
            // PS_DecorationBlend_0010, _1000 and _1010 (ff00f5de)
            "0d1575a396dfe513",
            "b7cfd8dda91ebb6b",
            "280967ad158cee0b",
            // PS_DecorationBlend_0011 and _0000 (ff00f5de), #335
            "fcee612943c008e0",
            "d126bcae5d5d8d26",
            // One-time env BRDF / area light / hair phase LUT integration
            // (e4d137db), #335
            "a467d848ace5810d",
            "8992ac65c3b6b5eb",
            "f9b6e2728e0628b0",
            "1b86ffadd1d70850",
            "8919e24c5ce2816a",
            "2a0d503ba0532798",
        ];
        assert_eq!(crate::draw::BAKE_PIXEL_SHADERS.len(), one_time.len());
        for hash in one_time {
            assert!(lasting(false, [hash].into_iter()), "{hash}");
            assert!(crate::draw::BAKE_PIXEL_SHADERS.contains(&hash), "{hash}");
        }
        assert_eq!(crate::draw::DECORATION_BAKE_PIXEL_SHADERS.len(), 4);
        assert!(!lasting(false, ["deadbeefdeadbeef"].into_iter()));
        assert!(!lasting(false, std::iter::empty()));
    }

    /// The dropped-once full wait is off unless
    /// `VICTORY_PIPELINE_KEEP_ONCE_MS` names a positive number of milliseconds.
    #[test]
    fn keep_once_switch_is_off_by_default_and_takes_milliseconds() {
        assert_eq!(parse_keep_once(None), None);
        for off in ["", "0", " 0 ", "-5", "invalid"] {
            assert_eq!(parse_keep_once(Some(off)), None, "{off:?}");
        }
        assert_eq!(parse_keep_once(Some("8")), Some(Duration::from_millis(8)));
        assert_eq!(parse_keep_once(Some(" 4000 ")), Some(Duration::from_secs(4)));
    }

    /// A lasting wait's bank grows at a quarter of the time that passes, up to
    /// 8 s, so no frame is held for long (#335).
    #[test]
    fn the_lasting_bank_grows_a_quarter_a_time_to_eight_seconds() {
        assert_eq!(lasting_room(Duration::ZERO, Duration::ZERO), Duration::ZERO);
        assert_eq!(lasting_room(Duration::ZERO, Duration::from_secs(4)), Duration::from_secs(1));
        assert_eq!(lasting_room(Duration::from_secs(1), Duration::from_secs(4)), Duration::from_secs(2));
        assert_eq!(lasting_room(Duration::ZERO, Duration::from_secs(100)), LASTING_BANK);
        assert_eq!(lasting_room(LASTING_BANK, Duration::from_secs(100)), LASTING_BANK);
    }

    /// A frame's lasting waits take at most 4 s together, the rest is banked,
    /// and a wait that ends early gives back what it did not use (#335).
    #[test]
    fn a_frames_lasting_waits_take_at_most_four_seconds_and_bank_the_rest() {
        let now = Instant::now();
        let mut spent = LastingSpent::new();
        assert_eq!(take_lasting_budget(&mut spent, 7, now), LASTING_FRAME);
        // The frame's lasting waits are used up, and the bank holds what was
        // not spent (8 s - 4 s).
        assert_eq!(take_lasting_budget(&mut spent, 7, now), Duration::ZERO);
        assert_eq!(spent.bank.map(|(banked, _)| banked), Some(LASTING_BANK - LASTING_FRAME));
        // A wait that ended after 1 s of its 4 gives 3 s back to the bank.
        give_back_lasting(&mut spent, 7, LASTING_FRAME, Duration::from_secs(1));
        assert_eq!(spent.frame_spent, Duration::from_secs(1));
        assert_eq!(spent.bank.map(|(banked, _)| banked), Some(LASTING_BANK - Duration::from_secs(1)));
        // A newer frame gets a fresh frame's worth, out of the bank.
        assert_eq!(take_lasting_budget(&mut spent, 8, now), LASTING_FRAME);
        // A wait that ended in an older frame leaves the current frame alone.
        give_back_lasting(&mut spent, 7, Duration::ZERO, Duration::ZERO);
        assert_eq!(spent.frame_spent, LASTING_FRAME);
    }

    /// A lasting wait puts its pipeline ahead of the queue it was asked for
    /// behind; one a worker has taken is not put back (#335).
    #[test]
    fn a_lasting_wait_puts_its_pipeline_ahead_of_the_queue() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (first, lasting, taken) = (new(), new(), new());
        let mut queue = Queue::new();
        assert_eq!(queue.push(&first, REQUESTED), Some(true));
        assert_eq!(queue.push(&lasting, REQUESTED), Some(true));
        queue.bump(&lasting);
        assert!(Arc::ptr_eq(&queue.pop(false, usize::MAX).unwrap(), &lasting));
        assert!(Arc::ptr_eq(&queue.pop(false, usize::MAX).unwrap(), &first));
        assert_eq!(queue.push(&taken, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(false, usize::MAX).unwrap(), &taken));
        queue.bump(&taken);
        assert!(queue.pop(false, usize::MAX).is_none());
    }

    #[test]
    fn selective_async_geometry_matches_depth_tested_and_shadow_psos_only() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN};

        // Depth-tested world geometry (depth + RT) -> async
        let mut world = GraphicsState::default();
        world.depth.DepthEnable = true.into();
        world.depth_format = DXGI_FORMAT_D32_FLOAT;
        world.targets.NumRenderTargets = 1;
        world.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let p_world = Pending::new(Vec::new(), Some(Box::new(world)));
        assert!(p_world.is_async_geometry());
        assert_eq!(p_world.stall_kind(), "graphics_depth");

        // Depth-only / shadow-map pass (depth, 0 RTs) -> async
        let mut shadow = GraphicsState::default();
        shadow.depth.DepthEnable = true.into();
        shadow.depth_format = DXGI_FORMAT_D32_FLOAT;
        shadow.targets.NumRenderTargets = 0;
        let p_shadow = Pending::new(Vec::new(), Some(Box::new(shadow)));
        assert!(p_shadow.is_async_geometry());
        assert_eq!(p_shadow.stall_kind(), "graphics_depth");

        // Fullscreen lighting / post-FX pass (no depth) -> synchronous
        let mut light = GraphicsState::default();
        light.depth.DepthEnable = false.into();
        light.depth_format = DXGI_FORMAT_UNKNOWN;
        light.targets.NumRenderTargets = 1;
        light.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let p_light = Pending::new(Vec::new(), Some(Box::new(light)));
        assert!(!p_light.is_async_geometry());
        assert_eq!(p_light.stall_kind(), "graphics_no_depth");

        // Compute pass -> synchronous
        let p_compute = Pending::new(Vec::new(), None);
        assert!(!p_compute.is_async_geometry());
        assert_eq!(p_compute.stall_kind(), "compute");
    }
}
