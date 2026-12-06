//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects. The console's PRESENT is its own bit
/// (0x10_0000, GDK gen9 header) where the host's is 0 (common) and
/// 0x10_0000 an internal bit the host refuses.
pub(crate) fn pc_state(state: u32) -> u32 {
    const CONSOLE_PRESENT: u32 = 0x10_0000;
    state & 0x01ff_ffff & !CONSOLE_PRESENT
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// Dedicated second direct queue for the title's async compute submissions
    /// (`crate::queues::COMPUTE`), overlapping with `queue` on separate GPU
    /// rings/ACEs with GPU-side fence ordering (`Host::order`).
    compute_queue: ID3D12CommandQueue,
    compute_fence: ID3D12Fence,
    /// Latest fence value actually signalled on each host queue (`[GRAPHICS, COMPUTE]`).
    signalled: [std::sync::atomic::AtomicU64; 2],
    /// Highest fence value of `other(q)` that `queues[q]` has already been
    /// ordered behind via `ID3D12CommandQueue::Wait`.
    waited: Mutex<[u64; 2]>,
    /// Latest fence value on each queue behind CPU->GPU uploads or texture
    /// mutations that bindless readers on the opposite queue must wait for.
    sends_at: [std::sync::atomic::AtomicU64; 2],
    /// The last value allocated for signalling across both host fences
    /// (single monotonic counter under the submission lock so cross-queue
    /// waits form a strict DAG).
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    pub(crate) adapter: Option<IDXGIAdapter3>,
    /// Shader-visible heaps of one slot, bound where a list sets no view or
    /// no sampler heap ([`fallback_heaps`]).
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    /// Cached Direct queue timestamp frequency (`ID3D12CommandQueue::GetTimestampFrequency`).
    timestamp_freq: OnceLock<u64>,
    /// Keeps the AMD D3D12 shader-extension interface alive while hardware BVH
    /// pipelines are compiled (`VICTORY_HW_BVH`).
    _amd_ext: Option<victory_shader::emit::host::AmdExtGuard>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
/// In parts, a thread always in the same one: the list threads and those of
/// the heaps' records retire some 10,000 views a frame, and stood 12 ms a frame
/// for one lock of them all (run city1).
/// Each part on lines of its own: side by side, five parts shared two lines,
/// and every thread's push took the line from the threads that pushed into
/// the parts beside its own (2 % of the translating threads' time in a
/// profile while driving, at the lock of a part no other thread used).
static RETIRED: [RetiredPart; 32] = [const { RetiredPart(Mutex::new(std::collections::VecDeque::new())) }; 32];

#[repr(align(128))]
struct RetiredPart(Mutex<std::collections::VecDeque<(u64, Retired)>>);

impl std::ops::Deref for RetiredPart {
    type Target = Mutex<std::collections::VecDeque<(u64, Retired)>>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// The calling thread's part of [`RETIRED`]: a translating thread has one of
/// its own (by its lane), the others share the rest in turns.
fn retired() -> std::sync::MutexGuard<'static, std::collections::VecDeque<(u64, Retired)>> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    const LANES: usize = 16;
    thread_local! {
        static PART: usize = match crate::list::thin::lane() {
            0 => LANES + NEXT.fetch_add(1, Ordering::Relaxed) % (RETIRED.len() - LANES),
            lane => (lane - 1) % LANES,
        };
    }
    // (A thread that ends may come here after its locals are gone.)
    let part = PART.try_with(|p| *p).unwrap_or(0);
    RETIRED[part].lock().unwrap_or_else(|e| e.into_inner())
}

/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Installed physical RAM in GiB (rounded down), from `GlobalMemoryStatusEx`;
/// `None` if the query fails.
///
/// Rounded down as upstream LARP's `total_ram_gib` does (`e168b47`): a PC sold
/// with n GiB reports a little under it (31 for 32), and whole GiB keep the
/// thresholds in [`crate::pipeline::make`]'s RAM cap readable. The cap itself
/// was LARP PR #528's idea (issue #520); upstream's full policy is `e168b47`'s
/// `memory_cap`.
pub(crate) fn total_physical_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    (ok && m.ullTotalPhys > 0).then_some(m.ullTotalPhys >> 30)
}

/// What the PC can still give us, in bytes: the smaller of its free physical
/// memory and the commit it has left (`GlobalMemoryStatusEx`'s
/// `ullAvailPageFile`), for the caches of our own that hold committed memory
/// (`VICTORY_IDLE_BY_COMMIT=0`: free physical memory alone, as before).
///
/// Free physical memory alone kept the windows of title memory for five
/// minutes while the commit ran out under them: run 103811 had 11 GB of
/// memory free and 1.2 GB of commit left when Windows stopped giving any,
/// with the windows' copies grown from 2,968 to 5,536 MB in 66 s of driving
/// and none of them let go until free memory fell under 12 GiB.
pub(crate) fn available_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys.min(m.ullAvailPageFile))
}

/// How long host copies of textures the title fills must have been idle to
/// be let go, in milliseconds, and how many bytes of them go at most (the
/// longest idle first): none but those of ten minutes while what is in use
/// of the card (`used`: without what our own blocks have free, with what is
/// kept free for others) is under 88 % of its budget, else enough to come
/// down to 85 %. `VICTORY_TEXTURE_KEEP=0`: [`vram_idle_ms`]' older rule,
/// all that are idle; `=1`: that rule with its two longer times.
///
/// (By those times everything idle for 2.5 s went from 75 % of the budget
/// on: 61,000 of them in the first 300 s of session play-1125-0203, at 78 to
/// 80 %, of which 13,000 were made and uploaded again.)
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 3_000;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let share = |percent: u64| budget / 100 * percent;
    if used < share(85) {
        (KEPT_MS, u64::MAX)
    } else if used < share(93) {
        (IDLE_MS, used - share(80))
    } else {
        (SHORT_MS, used - share(84))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
///
/// With room on the card nothing has to go: in session play-1125-0127 88,000
/// of them (31 GB) went after 5 s with 7 GB of the card free, and 24,700
/// (12 GB) had to be made and uploaded again.
/// `VICTORY_TEXTURE_KEEP=0`: 5 s there too, as before.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_KEEP").is_none_or(|v| v != "0"));
    vram_idle_for(video_memory, keep)
}

fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
    const KEPT_MS: u64 = 600_000;
    const LONG_MS: u64 = 30_000;
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    // A second only near the end of the budget: at 85 % (Windows takes the
    // budget down by what other programs hold, 15.4 to 11.7 GB of a 16 GB
    // card in one run) 11,800 textures went in 16 s where the player turned
    // round, and 3,100 of them were made and uploaded again, a frame of 86
    // ms on the card.
    if used_pct >= 95 {
        HIGH_MS
    } else if used_pct >= 88 {
        MODERATE_MS
    } else if used_pct >= 80 || !keep {
        NORMAL_MS
    } else if used_pct >= 68 {
        LONG_MS
    } else {
        KEPT_MS
    }
}

/// Whether a depth plane whose twin shaders wrote is drawn from the twin
/// before a use reads it, in the middle of the title's commands
/// (`VICTORY_PLANE_NOW`, on; `0`: when the list closes, as before, and the
/// use sees the plane a frame behind). The plane is the tiled lighting's
/// class depth the "equal"-tested rectangles are drawn against: a frame
/// behind wherever pixels changed (camera, foliage, shadow edges).
fn plane_now() -> bool {
    crate::toggled!("VICTORY_PLANE_NOW")
}

/// Depth planes drawn from their twins before a use ([`plane_now`]).
static PLANES_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
const fn wait_resident() -> bool {
    true
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() { D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT } else { D3D12_HEAP_FLAG_NONE }
}

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Aside {}

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some.
///
/// The lock is held only to send the copy and take its fence value; each
/// caller then waits for its own value alone. (It was held through the wait:
/// threads making memory at once, as the title does when it streams while
/// the player moves, waited one after another, each for all the mappings
/// asked for before it.) Each wait is counted by the place that asked
/// ([`mapped_line`]).
#[track_caller]
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    mapped_at(device, std::panic::Location::caller())
}

/// [`mapped`], counted for `caller` (a wrapper's own caller: the place is
/// not passed on through closures).
pub(crate) fn mapped_at(device: &ID3D12Device, caller: &'static std::panic::Location<'static>) -> windows::core::Result<()> {
    static ASIDE: Mutex<Option<Aside>> = Mutex::new(None);
    if !wait_resident() {
        return Ok(());
    }
    let _wait = crate::list::thin::timed(crate::list::thin::Cost::Mapped);
    let started = std::time::Instant::now();
    let (fence, value) = {
    let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain object creation; the objects the list names are kept.
    unsafe {
        if aside.is_none() {
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            *aside = Some(Aside {
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                value: 0,
                _keep: (allocator, [from, to]),
            });
        }
        let Some(a) = aside.as_mut() else { return Ok(()) };
        // This one recorded list is re-executed every time card memory is made.
        // Handing the copy queue a list whose previous flight has not landed is
        // what D3D12 rejects with "the command queue fence has not advanced"
        // (id 553) and then removes the device for. A null event blocks until
        // the fence reaches the value.
        if a.value > 0 && a.fence.GetCompletedValue() < a.value {
            // A null event waits instead of signalling; already inside this
            // function's unsafe block.
            a.fence.SetEventOnCompletion(a.value, windows::Win32::Foundation::HANDLE::default())?;
        }
        a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
        a.value += 1;
        a.queue.Signal(&a.fence, a.value)?;
        (a.fence.clone(), a.value)
    }
    };
    // This caller's value, without the lock: a null event makes the call
    // return only once the fence has it.
    // SAFETY: a live fence (held by this clone).
    unsafe {
        if fence.GetCompletedValue() < value {
            fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())?;
        }
    }
    let us = started.elapsed().as_micros() as u64;
    MAPPED[0].fetch_add(1, Ordering::Relaxed);
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    {
        let mut by = MAPPED_BY.lock().unwrap_or_else(|e| e.into_inner());
        let entry = by.entry((caller.file(), caller.line())).or_default();
        entry.0 += 1;
        entry.1 += us;
        entry.2 = entry.2.max(us);
    }
    let n = MAPPED[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms; by where it was asked for: {}",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0,
            mapped_line()
        );
    }
    Ok(())
}

/// [`mapped`]'s waits by the place that asked: times, microseconds, the
/// longest.
static MAPPED_BY: Mutex<std::collections::BTreeMap<(&'static str, u32), (u64, u64, u64)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// The places [`mapped`] was asked from, most waited for first.
fn mapped_line() -> String {
    let by = MAPPED_BY.lock().unwrap_or_else(|e| e.into_inner());
    let mut all: Vec<_> = by.iter().collect();
    all.sort_by_key(|a| std::cmp::Reverse(a.1.1));
    all.iter()
        .take(8)
        .map(|((file, line), (n, us, most))| {
            let file = file.rsplit(['/', '\\']).next().unwrap_or(file);
            format!("{file}:{line} {n} times {:.1} ms (longest {:.1})", *us as f64 / 1000.0, *most as f64 / 1000.0)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Times, microseconds and the longest of [`mapped`].
static MAPPED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// New memory (made with [`not_resident`]) is resident when this returns.
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

/// Times, microseconds and the longest of [`resident`].
static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free and as much commit
/// left ([`available_ram`]), and 1 GiB of
/// scratch chunks.
/// Whether a list always has a view heap and a sampler heap bound, ours of
/// one slot for one the title did not set (, from
/// codec-d/cool_fox 641835a4; off by default).
pub(crate) fn fallback_heaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FALLBACK_HEAPS").is_some_and(|v| v == "1"))
}

pub(crate) const fn keep_freed() -> bool {
    true
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    // (`VICTORY_RESIDENCY=1`: the smaller of free RAM and free commit.)
    let effective = match (avail_phys, crate::residency::headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    // Under the commit floor (`crate::commit`): the shortest, whatever free
    // memory says.
    if crate::commit::pressed() {
        return ram_idle_for(Some(0), false);
    }
    ram_idle_for(effective, keep_freed() && !crate::residency::limited_host_ram())
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// System-RAM pressure band for optional caches. Resident working set and
/// private bytes describe this process; free physical and commit headroom
/// guard the PC and other processes. Windows API queries never change the
/// pagefile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RamBand {
    Calm,
    Watch,
    High,
}

/// Band for one sample. Entering Watch or High needs a higher watermark than
/// leaving it, so a value near a threshold does not toggle the policy every
/// sample.
pub(crate) fn ram_band(
    previous: RamBand,
    working: u64,
    private: u64,
    free_physical: u64,
    commit_headroom: u64,
    total_physical: u64,
    commit_limit: u64,
) -> RamBand {
    const GIB: u64 = 1024 * 1024 * 1024;
    // Fractions of the machine, so a 64 GB host is not treated like the
    // 32 GB one. The free and headroom floors stay absolute: pressure is
    // pressure however big the machine is.
    let high = private * 5 >= commit_limit * 4
        || working * 2 >= total_physical
        || free_physical < 2 * GIB
        || commit_headroom < GIB;
    let watch = private * 10 >= commit_limit * 7
        || working * 4 >= total_physical
        || free_physical < 4 * GIB
        || commit_headroom < 2 * GIB;
    let wanted = if high {
        RamBand::High
    } else if watch {
        RamBand::Watch
    } else {
        RamBand::Calm
    };
    let safe_high = private * 20 <= commit_limit * 13
        && working * 4 <= total_physical
        && free_physical >= 4 * GIB
        && commit_headroom >= 3 * GIB;
    let safe_watch = private * 5 <= commit_limit * 3
        && working * 5 <= total_physical
        && free_physical >= 6 * GIB
        && commit_headroom >= 3 * GIB;
    match (previous, wanted) {
        (RamBand::High, RamBand::Calm) if !safe_high => RamBand::Watch,
        (RamBand::Watch, RamBand::Calm) if !safe_watch => RamBand::Watch,
        _ => wanted,
    }
}

/// The six numbers [`ram_band`] needs, from Windows. `None` if a query fails,
/// so a caller can keep its old band instead of guessing.
#[cfg(windows)]
pub(crate) fn ram_sample() -> Option<(u64, u64, u64, u64, u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: plain data the call fills in.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return None;
    }
    Some((
        c.WorkingSetSize as u64,
        c.PagefileUsage as u64,
        m.ullAvailPhys,
        m.ullAvailPageFile,
        m.ullTotalPhys,
        m.ullTotalPageFile,
    ))
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    // (`VICTORY_VRAM_POLICY`: at once, at most ten times a second, when the
    // system says it changed the card's budget, `crate::vram::watch`.)
    let due = now >= last + 1000 || (now >= last + 100 && crate::vram::budget_changed());
    if !due
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    if crate::residency::pressured() {
        trim_spare_chunks();
        crate::shadow::trim_mapped_card_pool();
    }
    // Under the commit floor (`crate::commit`): the spare things this module
    // keeps go too. (The windows, staging buffers and host textures go by
    // their sweeps below, with shorter idle times; the empty blocks by
    // `crate::pool::room`.)
    crate::commit::sample();
    crate::commit::valve(|| {
        trim_spare_chunks();
        trim_batch_buffers();
        crate::list::trim_idle();
        crate::shadow::trim_snapshot_pool();
        crate::shadow::trim_mapped_card_pool();
        preludes::trim(FINISHED.load(Ordering::Acquire));
    });
    let memory = host().and_then(|h| {
        if crate::vram::on()
            && let Some(adapter) = &h.adapter
        {
            crate::vram::watch(adapter);
            crate::vram::reserve(adapter);
        }
        h.video_memory()
    });
    crate::pool::room(memory);
    if let Some([budget, used, ..]) = memory
        && used > budget / 10 * 8
    {
        crate::shadow::trim_card_uav_pool();
    }
    crate::vram::tick(memory);
    crate::pipeline::trim_library();
    // On `victory-later` (`VICTORY_SWEEP_ASIDE`, on; `0`: here): over the
    // policy's line every sweep went through every idle texture and its
    // pool block, a tenth of the submitting thread's time in a profile
    // while streaming. Each takes only what no list and no slot holds, as
    // it did beside the recording threads. One at a time.
    static SWEEPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let go = || {
        crate::descriptor::unpin_free_dynamic_slots();
        crate::shadow::let_go_idle();
        crate::texture::let_go_idle();
        crate::texture::trim_through();
        crate::resource::let_go_idle();
        trim_unneeded();
    };
    if !SWEEPING.swap(true, Ordering::AcqRel) {
        later(move || {
            go();
            SWEEPING.store(false, Ordering::Release);
        });
    }
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    // (Those the title made and the host has not begun get the next numbers.)
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    retired().push_back((started, Retired::Any(Box::new(object))));
}

struct RetireLocal {
    items: Vec<(u64, Retired)>,
    counted: u64,
}

impl RetireLocal {
    const BATCH: usize = 64;

    const fn new() -> Self {
        Self { items: Vec::new(), counted: 0 }
    }

    fn flush(&mut self) {
        if self.items.is_empty() {
            return;
        }
        if self.counted > 0 {
            RETIREMENTS[1].fetch_add(self.counted, Ordering::Relaxed);
            self.counted = 0;
        }
        retired().extend(self.items.drain(..));
    }
}

impl Drop for RetireLocal {
    fn drop(&mut self) {
        if self.items.is_empty() {
            return;
        }
        if self.counted > 0 {
            RETIREMENTS[1].fetch_add(self.counted, Ordering::Relaxed);
            self.counted = 0;
        }
        // During thread teardown TLS locals may already be gone; route directly
        // to shard 0 rather than touching `PART` TLS.
        RETIRED[0]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(self.items.drain(..));
    }
}

thread_local! {
    static RETIRE_LOCAL: std::cell::RefCell<RetireLocal> = const { std::cell::RefCell::new(RetireLocal::new()) };
}

/// Flushes this thread's batched retired resources into its [`RETIRED`] shard.
/// Called when a translating worker finishes a list or goes idle so resources
/// are never pinned in a sleeping thread's local buffer.
pub(crate) fn flush_retired_local() {
    let _ = RETIRE_LOCAL.try_with(|cell| {
        if let Ok(mut local) = cell.try_borrow_mut() {
            local.flush();
        }
    });
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    // Batch per-thread into a local Vec and flush every 64 items (or on list
    // completion / thread exit): cuts per-slot mutex lock/unlock overhead on
    // translating threads by ~64x while preserving exact submission ordering.
    let mut pending = Some(object);
    let _ = RETIRE_LOCAL.try_with(|cell| {
        if let Ok(mut local) = cell.try_borrow_mut()
            && let Some(object) = pending.take()
        {
            if local.items.capacity() < RetireLocal::BATCH {
                let need = RetireLocal::BATCH.saturating_sub(local.items.len());
                local.items.reserve(need);
            }
            local.items.push((started, Retired::Resource(object)));
            local.counted += 1;
            if local.items.len() >= RetireLocal::BATCH {
                local.flush();
            }
        }
    });
    if let Some(object) = pending {
        RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
        retired().push_back((started, Retired::Resource(object)));
    }
}

/// Retires a batch of resources under a single lock of the caller's `RETIRED`
/// shard (used by background sweeps such as `unpin_free_dynamic_slots`).
pub(crate) fn retire_resources(objects: Vec<ID3D12Resource>) {
    if objects.is_empty() {
        return;
    }
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(objects.len() as u64, Ordering::Relaxed);
        drop(objects);
        return;
    }
    RETIREMENTS[1].fetch_add(objects.len() as u64, Ordering::Relaxed);
    let mut part = retired();
    part.reserve(objects.len());
    for object in objects {
        part.push_back((started, Retired::Resource(object)));
    }
}

/// Opt-in periodic memory-breakdown telemetry (`VICTORY_MEM_BREAKDOWN=1`):
/// logs descriptor view-table & `HostHeap::kept` slot pinning counts every 5 s.
pub(crate) fn mem_breakdown_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_MEM_BREAKDOWN"))
}

#[cfg(test)]
pub(crate) fn drain_retired_for_test() {
    flush_retired_local();
    for part in &RETIRED {
        let done: Vec<(u64, Retired)> = {
            let mut retired = part.lock().unwrap_or_else(|e| e.into_inner());
            retired.drain(..).collect()
        };
        drop(done);
    }
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `VICTORY_BURY_LAG=0`: not.
pub(crate) fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() { 16 } else { 64 };
        std::env::var("VICTORY_BURY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order, but for threads that overtake each other: one of
/// those is dropped a little later than it could be.
fn bury(finished: u64) {
    let finished = finished.saturating_sub(bury_lag());
    for part in &RETIRED {
        let done: Vec<(u64, Retired)> = {
            let mut retired = part.lock().unwrap_or_else(|e| e.into_inner());
            let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
            if n == 0 {
                continue;
            }
            retired.drain(..n).collect()
        };
        // (Thousands of references let go a frame: not on the thread that
        // lands flights, which the title's fences wait for.)
        later(move || drop(done));
    }
}

/// Runs `job` on a thread of its own, in order (`VICTORY_LATER`, on; `0`: at
/// once on the calling thread): what is let go after a landing (references,
/// a list's views) took a third of the landing thread's time in a profile
/// while driving, and the title's fences wait for that thread.
pub(crate) fn later(job: impl FnOnce() + Send + 'static) {
    type Job = Box<dyn FnOnce() + Send>;
    static QUEUE: OnceLock<Option<std::sync::mpsc::Sender<Job>>> = OnceLock::new();
    if !crate::toggled!("VICTORY_LATER") {
        return job();
    }
    let sender = QUEUE.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-later".into())
            .spawn(move || {
                while let Ok(job) = receive.recv() {
                    job();
                }
            })
            .ok()
            .map(|_| send)
    });
    match sender {
        Some(sender) => {
            if let Err(e) = sender.send(Box::new(job)) {
                (e.0)();
            }
        }
        None => job(),
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed. A second thread that finds it removed waits here
/// until the first has finished gathering DRED data instead of racing ahead
/// to terminate the process before the report hits the log.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::Once = std::sync::Once::new();
    if !(trail_on() || dred_any()) {
        return;
    }
    SAID.call_once(|| {
        tracing::error!("when the host device went: {}", removal_context());
        if dred_any() {
            let data = host().map(|h| h.removal_data(&[])).unwrap_or_default();
            tracing::error!("device-removed data{}", if data.is_empty() { "; none" } else { &data });
        }
    });
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn create() -> windows::core::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!("crash tracing asked for and not there: no device-removed data settings");
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            device = Some(victory_shader::emit::host::create_preferred_device()?);
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        let amd = crate::indirect::amd(&device);
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            victory_shader::emit::set_host_rdna(amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
        // AMD's driver makes a wrong address from a handle at a per-lane heap
        // index inside a pixel program's divergent code (RDNA 2 loses the device
        // some seconds into the world), so an index without the non-uniform
        // mark is read as one value for the wave; `VICTORY_HEAP_FIRST_LANE=0`
        // turns it off (see `victory_shader::emit::heap_first_lane`).
        victory_shader::emit::set_host_amd(amd);
        if amd {
            tracing::info!(
                heap_first_lane = victory_shader::emit::heap_first_lane(),
                "host device: AMD GPU (heap indices read as one value for the wave)"
            );
        }
        let detected_nvidia = victory_shader::emit::host::is_nvidia(&device);
        victory_shader::emit::set_host_nvidia(detected_nvidia);
        let fp16_ok = victory_shader::emit::host::native_fp16_supported(&device);
        victory_shader::emit::set_host_native_fp16(fp16_ok);
        let warp = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP");
        let amd_ext = if !warp && victory_shader::emit::hw_bvh_switch() {
            victory_shader::emit::host::enable_amd_bvh(&device)
        } else {
            None
        };
        if let Some(guard) = amd_ext.as_ref() {
            victory_shader::emit::set_host_hw_bvh(guard.opcode);
            tracing::info!(
                opcode = format_args!("{:#04x}", guard.opcode),
                support = format_args!("{:#04x}", guard.support_code),
                "AMD hardware BVH4 ray-node intersection active (VICTORY_HW_BVH)"
            );
        }
        let nv_mode = victory_shader::emit::nvidia_mode();
        crate::pipeline::samplers::prime(&device);
        if detected_nvidia || nv_mode {
            tracing::info!(
                detected_nvidia,
                nvidia_mode = nv_mode,
                native_fp16 = fp16_ok,
                mesh_split = victory_shader::emit::mesh_split_on(),
                "NVIDIA compatibility mode (VICTORY_NVIDIA)"
            );
        } else if !fp16_ok {
            tracing::info!(native_fp16 = false, "host GPU lacks SM 6.2 native 16-bit shader ops; disabling VICTORY_NATIVE_FP16");
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = match crate::dlss::init_for_device(&device) {
            Some(q) => q,
            None => device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?,
        };
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let compute_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: crate::queues::COMPUTE_TYPE,
            ..Default::default()
        })?;
        let compute_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        if let Some(adapter) = adapter.as_ref() {
            if let Ok(desc) = adapter.GetDesc1() {
                let name = String::from_utf16_lossy(&desc.Description);
                let vram_mb = (desc.DedicatedVideoMemory as u64) >> 20;
                DEDICATED_VRAM_MB.store(vram_mb, Ordering::Relaxed);
                tracing::info!(
                    adapter = name.trim_end_matches('\0'),
                    vendor = format_args!("{:#06x}", desc.VendorId),
                    device = format_args!("{:#06x}", desc.DeviceId),
                    vram_mb,
                    "host D3D12 adapter"
                );
            }
            if crate::vram::on() {
                crate::vram::watch(adapter);
            }
        }
        tracing::info!("host D3D12 device ready");
        // Said once here rather than only as one refusal per pipeline
        // (#168): without these flags nothing the title draws is made.
        if let Some(why) =
            crate::pipeline::host::runtime_refuses(crate::pipeline::host::DIRECTLY_INDEXED)
        {
            tracing::error!(
                %why,
                "the D3D12 runtime refuses directly indexed descriptor heaps (shader model 6.6), \
                 so every host pipeline will be refused; Windows 10's in-box runtime does this, \
                 and only a newer D3D12 runtime (the Agility SDK) takes them"
            );
        }
        let host = Host {
            device,
            queue,
            fence,
            compute_queue,
            compute_fence,
            signalled: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            waited: Mutex::new([0; 2]),
            sends_at: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
            timestamp_freq: OnceLock::new(),
            _amd_ext: amd_ext,
        };
        // Said at startup, not on the first window or submission that wants
        // the card's memory mapped (a minute in, and only with the launcher's
        // Extra GPU optimizations or VICTORY_SEND_BAR=1): the log is where a
        // player sees whether the ReBAR fast path is there. Not on the
        // software adapter, which has no GPU upload heaps: "check the BIOS"
        // would be wrong there.
        if !warp {
            let _ = host.mapped_card_memory();
        }
        Ok(host)
    }
}

/// Dedicated VRAM reported by the host D3D12 adapter, in MiB (0: unknown).
static DEDICATED_VRAM_MB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Dedicated VRAM reported by the host D3D12 adapter, in MiB (0: unknown).
pub(crate) fn dedicated_vram_mb() -> u64 {
    DEDICATED_VRAM_MB.load(Ordering::Relaxed)
}

impl Host {
    /// Cached Direct queue timestamp frequency in ticks/second (0 if unavailable).
    pub(crate) fn timestamp_frequency(&self) -> u64 {
        *self.timestamp_freq.get_or_init(|| {
            // SAFETY: plain query on our live Direct command queue.
            unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(0)
        })
    }

    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0))
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    /// The console's PRESENT bit is the host's PRESENT (0); its other bits
    /// are the host's, and its compression hints are dropped.
    #[test]
    fn console_states_as_host_states() {
        assert_eq!(super::pc_state(0x10_0000), 0);
        assert_eq!(super::pc_state(0x10_0000 | 0x80), 0x80);
        assert_eq!(super::pc_state(0x40_0000 | 0x0200_0000), 0x40_0000);
        assert_eq!(super::texture_state(0x10_0000 | 0x1 | 0x4), 0x4);
    }

    /// A list of ours is found by its name, with the debug layer's note or not.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_list_is_found_by_the_number_in_its_name() {
        assert_eq!(super::list_number("victory host list 7"), Some(7));
        assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
        assert_eq!(super::list_number("victory host list 7x"), None);
        assert_eq!(super::list_number("victory host list 7 x"), None);
        assert_eq!(super::list_number("another list 7"), None);
        assert_eq!(super::list_number(""), None);
    }

    /// What is there of a range some of whose pages are not: those bytes,
    /// counted, and zeros for the rest, whatever the buffer held.
    #[test]
    fn what_is_there_is_read_and_the_rest_is_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x8_0000;
        // SAFETY: a reservation of ours; only committed pages are written.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
            for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
                assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.add(from).write_bytes(0x5a, len);
            }
            // From an address inside a page, as textures are packed.
            let mut out = vec![0x77u8; SIZE - 0x300];
            assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
            for (i, &b) in out.iter().enumerate() {
                let from = i + 0x300;
                let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
                assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
            }
            // All there: one read.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
            assert!(out.iter().all(|&b| b == 0x5a));
            // Nothing there.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
            assert!(out.iter().all(|&b| b == 0));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Zeros for a title destination that went meanwhile are no fault.
    #[test]
    fn zeros_where_nothing_is_are_lost() {
        use windows_sys::Win32::System::Memory::*;
        // SAFETY: a reservation of ours, its first page committed.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(7, 4096);
            super::zero(at, 4096);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            super::zero(at.add(4096), 4096);
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }
}

/// The batches of clamped records per scratch buffer in each ping-pong pair
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 16;

/// Maps sequential batch `index` into `(buffer_index, slot_in_buffer, is_first_in_buffer)`
/// alternating across pairs of buffers of capacity `per_buf` so consecutive
/// batches avoid `INDIRECT_ARGUMENT -> UAV -> INDIRECT_ARGUMENT` hazards on
/// the same resource.
pub(crate) fn batch_slot(index: u32, per_buf: u32) -> (usize, u32, bool) {
    let pair = (index / (2 * per_buf)) as usize;
    let within = index % (2 * per_buf);
    let buf = pair * 2 + (within as usize & 1);
    let slot = within / 2;
    (buf, slot, slot == 0)
}

/// Number of ping-pong scratch buffers touched by `total` sequential batches.
pub(crate) fn batch_buffers_used(total: u32, per_buf: u32) -> usize {
    if total == 0 {
        return 0;
    }
    let last = total - 1;
    let pair = (last / (2 * per_buf)) as usize;
    let within_count = (last % (2 * per_buf)) + 1;
    pair * 2 + within_count.min(2) as usize
}

/// Pooled indirect-batch UAV buffer in `D3D12_RESOURCE_STATE_COMMON`, shared
/// across all `HostList`s so idle lists never retain duplicate VRAM buffers.
struct BatchBuf(ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded; buffers enter the pool only after
// their owning list's last GPU submission has completed and transitioned them
// back to COMMON.
unsafe impl Send for BatchBuf {}

static SPARE_BATCH: Mutex<Vec<BatchBuf>> = Mutex::new(Vec::new());
const SPARE_BATCH_MAX: usize = 64;

fn take_batch_buffer(size: u64) -> Option<ID3D12Resource> {
    let taken = {
        let mut spare = SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner());
        let taken = spare.pop();
        BATCH_LEFT.lock().unwrap_or_else(|e| e.into_inner()).left(spare.len());
        taken
    };
    if let Some(BatchBuf(buf)) = taken {
        return Some(buf);
    }
    // 64 KiB: placed together (`crate::card_pool`), not a committed resource each.
    // (Named only by the list that takes it, recorded from now on: no wait
    // for its mapping. 7,289 waits of one run.)
    let host = host()?;
    let made = crate::card_pool::buffer(&host.device, size).or_else(|| host.later_uav_buffer(size))?;
    name(&made, || format!("indirect batches {size:#x}"));
    Some(made)
}

fn give_batch_buffers(buffers: Vec<ID3D12Resource>) {
    if buffers.is_empty() {
        return;
    }
    // (Under the commit's low line, `crate::commit`, the fewer.)
    let limit = if keep_freed() && !crate::commit::low() { SPARE_BATCH_MAX } else { 16 };
    let mut overflow = Vec::new();
    {
        let mut spare = SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner());
        for buf in buffers {
            if spare.len() < limit {
                spare.push(BatchBuf(buf));
            } else {
                overflow.push(buf);
            }
        }
    }
    drop(overflow);
}

/// The fewest spare batch buffers there were lately ([`trim_unneeded`]).
static BATCH_LEFT: Mutex<crate::vram::Spare> = Mutex::new(crate::vram::Spare::new());

/// Lets go of what nothing of ours needed for a while
/// (`crate::vram::trim_idle`): the spare batch buffers never taken lately,
/// and the buffers what goes up is sent from and through. The sweep asks.
fn trim_unneeded() {
    if !crate::vram::trim_idle() {
        return;
    }
    let gone: Vec<BatchBuf> = {
        let mut spare = SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner());
        let n = BATCH_LEFT.lock().unwrap_or_else(|e| e.into_inner()).unneeded(spare.len(), now_ms());
        // (The longest given back first: the list takes the latest.)
        spare.drain(..n).collect()
    };
    for BatchBuf(buffer) in gone {
        // SAFETY: a live buffer.
        crate::vram::TRIMMED[0].fetch_add(unsafe { buffer.GetDesc() }.Width, Ordering::Relaxed);
        retire_resource(buffer);
    }
    upq::trim();
    send::trim();
}

/// Lets go of the spare batch buffers (under the commit floor,
/// `crate::commit`): buffers of the card's memory, which counts against the
/// PC's commit as well. They are made again when a list next batches.
fn trim_batch_buffers() {
    let spare = std::mem::take(&mut *SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner()));
    // (Retired as anything let go: dropped once what runs now has finished.)
    for BatchBuf(buffer) in spare {
        retire_resource(buffer);
    }
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    allocator: ID3D12CommandAllocator,
    /// With barriers held and joined (`rec`).
    pub(crate) list: rec::Rec,
    /// Work for submission time, in recorded order. `RwLock` allows `Plan::start`
    /// workers and `card_steps`/`blocked_by` to read concurrently with zero stall.
    deferred: std::sync::RwLock<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// Lock-free gate so [`HostList::twins_written`] skips locking `twins`
    /// when no depth-twin UAV write is active on the current draw/dispatch.
    has_writing_twins: std::sync::atomic::AtomicBool,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]).
    prelude: OnceLock<Option<Prelude>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// What its watched draws read (`VICTORY_WATCH_DRAW`): kept in the list,
    /// which a submission takes by value (`crate::list::Detached`), so its
    /// address is no name for it.
    #[cfg(feature = "diagnostics")]
    pub(crate) watched: crate::watchdraw::Noted,
    /// What its indirect executions ran, read back (`crate::flash`).
    #[cfg(feature = "diagnostics")]
    pub(crate) flash: crate::flash::Noted,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// The heap (its address) whose views its shaders pick, and the place
    /// among its steps where the first of them comes ([`aside::given`]).
    picks: Mutex<Option<(usize, usize)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// Like `epoch`, but only bumped on events that can invalidate buffer
    /// refreshes (list reset, title-memory copies/runs), not texture state
    /// transitions or twins.
    buffer_epoch: std::sync::atomic::AtomicU64,
    /// Unique identifier for this list's current recording (bumped on
    /// [`HostList::reset`]); lets `draw::State` detect list cuts/resets in one
    /// atomic load instead of locking `deferred` via `first_use`.
    use_id: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// With `VICTORY_RT_STAMPS`: timestamps around its ray-tracing
    /// dispatches ([`rtstamps`]).
    #[cfg(feature = "diagnostics")]
    rt: rtstamps::Noted,
    /// A pass of ours was recorded in the middle of the title's commands
    /// (the depth plane's, [`HostList::twin_use`]): it set a pipeline, a
    /// root signature, a target, viewport and scissor of its own, and the
    /// title's are set again before its next draw (`draw` `State::bind`).
    title_state_lost: std::sync::atomic::AtomicBool,
    /// It copies the picture before the title's UI composite
    /// (`crate::framegen`).
    hudless: std::sync::atomic::AtomicBool,
    /// Frame generation's prepare pass on it (0: none).
    prepared: std::sync::atomic::AtomicU64,
    /// R2 submission-time preparation attached when this list is submitted
    /// (`prep`): carries pre-folded `ListFront`, early ask, early textures/fills,
    /// and M4 timing through `Detached`, `split`, and `Joined`.
    prep: Mutex<Option<(std::sync::Arc<prep::SubmissionPrep>, usize)>>,
    /// With `VICTORY_GPU_TIMINGS=1`: release-safe coalesced GPU timestamp
    /// spans for this list (never allocated when off).
    timings: OnceLock<Option<gpu_timings::ListTimer>>,
}

impl Drop for HostList {
    fn drop(&mut self) {
        self.harvest_timings();
        if let Some((prep, _)) = self.prep.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            prep.finish_for_turn();
        }
    }
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
const fn lazy_prelude() -> bool {
    true
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Pre-planned state transitions, twin copies, and texture uploads for one
/// list's prelude so D3D12 command recording can run off the submitting thread
/// (on `victory-send`) while state atomics stay strictly ordered on
/// `victory-submit`.
pub(super) struct PreludePlan {
    aliasing: Vec<D3D12_RESOURCE_BARRIER>,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    syncs: Vec<(std::sync::Arc<crate::resource::HostTexture>, std::sync::Arc<crate::resource::Twin>, bool)>,
    uploads: Vec<(crate::texture::PreludeUpload, Option<crate::texture::CardCopy>)>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

// SAFETY: D3D12 resources and barriers (referencing resources kept alive by
// `syncs`, `uploads`, and the flight's `HostList`s until GPU completion) are
// free-threaded and recorded exclusively by one thread before submission.
unsafe impl Send for PreludePlan {}

impl PreludePlan {
    /// Records this plan into an already-open command list `list`.
    ///
    /// # Safety
    /// `list` must be an open direct command list and every resource named by
    /// the plan must remain alive until execution completes.
    unsafe fn record_into(&self, list: &ID3D12GraphicsCommandList, keep: &mut impl FnMut(&ID3D12Resource)) {
        // SAFETY: caller upholds open list and resource lifetimes.
        unsafe {
            if !self.aliasing.is_empty() {
                list.ResourceBarrier(&self.aliasing);
            }
            if !self.to_copy.is_empty() {
                list.ResourceBarrier(&self.to_copy);
            }
            for (depth, twin, colour) in &self.syncs {
                record_twin_copy(list, &depth.texture, twin, *colour);
            }
            for (upload, card) in &self.uploads {
                upload.record(list, card.as_ref(), keep);
            }
            if !self.barriers.is_empty() {
                list.ResourceBarrier(&self.barriers);
            }
        }
    }

    /// Takes a pooled prelude list for `submission`, records and closes it,
    /// and returns it as `ID3D12CommandList`.
    pub(super) fn record_pooled(
        &self,
        host: &Host,
        submission: u64,
        keep: &mut impl FnMut(&ID3D12Resource),
    ) -> ID3D12CommandList {
        let (_allocator, list) = match preludes::take(&host.device, submission, FINISHED.load(Ordering::Acquire)) {
            Ok(pair) => pair,
            Err(e) => fail(format_args!("no host list for a state prelude ({e})")),
        };
        // SAFETY: pooled prelude list is freshly reset and open; referenced
        // resources are owned by this plan and the submission's `Flight`.
        let recorded = unsafe {
            self.record_into(&list, keep);
            list.Close()
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        preludes::recorded(submission, list.clone());
        match list.cast() {
            Ok(cmd) => cmd,
            Err(e) => fail(format_args!("a host state prelude did not cast ({e})")),
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
const fn card_budget() -> bool {
    true
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if dred_any()
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if dred_any()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

mod scratch;
pub(crate) use scratch::*;

/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
const fn rehash_runs() -> bool {
    true
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
}

impl CardPlan {
    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// Active-flight guards acquired by `card_dirty` so R2 early-prep does not
    /// mutate `card.staging` while this submission uploads from it.
    _flight_guards: Vec<crate::shadow::FlightGuard>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    sends: Option<send::Memory>,
    /// With [`upq`]: the copy list and buffer what went up came through.
    up: Option<upq::Slot>,
    /// With [`send_stage`]: sync work deferred onto `victory-send` so
    /// `card_before` does not stall `victory-submit` in `send_stage::drain()`.
    pre_sync: Option<send_stage::PreSync>,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date and uploads it on the
    /// list's prelude when changed: once per submission, whichever lists
    /// sample it, until a `Copy` intervenes.
    Texture(crate::texture::PreludeUpload),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// Compact summary of a deferred step that can block a late submission or
/// participate in `card_steps` / `place::read_by` (`Step::Refresh`,
/// `Step::GpuWrite`, and `Step::Host(_, (0, 0))` are omitted so hot scans
/// skip tens of thousands of refreshes per frame).
#[derive(Clone, Copy)]
enum Blocker {
    Copy { dst: usize, src: usize, len: usize },
    Fill { src: usize, len: usize, to: bool },
    Texture { at: usize, len: usize },
    HostRead { from: usize, to: usize },
    Host,
    Placed { src: usize, dst: usize, len: usize, reads_on_cpu: bool },
}

/// An upload or later-shared buffer held by a list until reset, with optional
/// spare-pool return metadata (`pool: Some(shared)` -> [`LIST_UPLOAD_SPARE`]).
struct HeldUpload {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    pool: Option<bool>,
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Compact side list of `(index_in_copies, Blocker)` for non-refresh steps.
    blockers: Vec<(usize, Blocker)>,
    /// Incremental [`ListFront`] built while steps are recorded.
    front: FrontAcc,
    /// Index in `copies` of the first `Step::GpuWrite`, if any.
    first_gpu_write: Option<usize>,
    /// Whether `copies` contains any `Step::Copy` or `Step::Run`.
    has_copy_or_run: bool,
    /// Whether `copies` contains any `Step::Placed`.
    has_placed: bool,
    uploads: Vec<HeldUpload>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Small direct-mapped cache of `(shadow_ptr, address, len)` inserted into
    /// `refreshed` since the last title write: avoids hashing into `refreshed`
    /// across the buffers of consecutive draws.
    recent_refreshes: [(usize, usize, usize); 32],
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    gpu_written: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// The list's copies at their place so far ([`place::Placed`]) whose
    /// source and destination are still as they left them
    /// ([`place::Sources`]).
    placed: place::Sources,
    /// Which program is bound where in the steps.
    programs: early::Programs,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Last GPU source copied into each aliased host texture in this list.
    texture_aliases: std::collections::HashMap<usize, usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ReadBack, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The host copies this list's copies and resolves write, each with the
    /// subresources as [`crate::texture::GpuWritten::record`] gave them:
    /// told to the host copy once more when the list is submitted
    /// (`HostList::note_gpu_written`).
    copied_into: Vec<(std::sync::Arc<crate::resource::HostTexture>, u64)>,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(HeldUpload { buffer, data: 0, size, pool: None });
    }

    /// Holds a pool-eligible upload buffer until the list is reset, returning
    /// it to [`LIST_UPLOAD_SPARE`] in [`Deferred::clear_for_reuse`].
    fn hold_pooled_upload(&mut self, buffer: ID3D12Resource, data: *mut u8, size: u64, shared: bool) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(HeldUpload {
            buffer,
            data: data as usize,
            size,
            pool: Some(shared),
        });
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.recent_refreshes.fill((0, 0, 0));
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }

    /// Empties every field for the list's next recording while keeping
    /// modest collection capacities so resets do not churn the heap.
    fn clear_for_reuse(&mut self) {
        const CAP_MOST: usize = 4096;
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
        self.copies.clear();
        if self.copies.capacity() > CAP_MOST {
            self.copies.shrink_to(CAP_MOST);
        }
        self.blockers.clear();
        if self.blockers.capacity() > CAP_MOST {
            self.blockers.shrink_to(CAP_MOST);
        }
        self.front.clear(CAP_MOST);
        self.first_gpu_write = None;
        self.has_copy_or_run = false;
        self.has_placed = false;
        give_list_uploads(&mut self.uploads);
        if self.uploads.capacity() > CAP_MOST {
            self.uploads.shrink_to(CAP_MOST);
        }
        self.upload_bytes = 0;
        self.kept.clear();
        if self.kept.capacity() > CAP_MOST {
            self.kept.shrink_to(CAP_MOST);
        }
        self.bound.clear();
        if self.bound.capacity() > CAP_MOST {
            self.bound.shrink_to(CAP_MOST);
        }
        self.recent_refreshes.fill((0, 0, 0));
        self.refreshed.clear();
        if self.refreshed.capacity() > CAP_MOST {
            self.refreshed.shrink_to(CAP_MOST);
        }
        self.gpu_written.clear();
        if self.gpu_written.capacity() > CAP_MOST {
            self.gpu_written.shrink_to(CAP_MOST);
        }
        self.filled.clear();
        if self.filled.capacity() > CAP_MOST {
            self.filled.shrink_to(CAP_MOST);
        }
        self.placed = Default::default();
        self.programs.clear(CAP_MOST);
        self.textures.clear();
        if self.textures.capacity() > CAP_MOST {
            self.textures.shrink_to(CAP_MOST);
        }
        self.texture_aliases.clear();
        if self.texture_aliases.capacity() > CAP_MOST {
            self.texture_aliases.shrink_to(CAP_MOST);
        }
        self.writes.clear();
        if self.writes.capacity() > CAP_MOST {
            self.writes.shrink_to(CAP_MOST);
        }
        self.backs.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.budget_zeroed = false;
        self.copied_into.clear();
        self.indirect_readable = 0;
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// The frame each recent submission began in, by its number (a ring).
const BEGAN_FRAMES: usize = 1024;
static BEGAN_FRAME: [std::sync::atomic::AtomicU64; BEGAN_FRAMES] = [const { std::sync::atomic::AtomicU64::new(0) }; BEGAN_FRAMES];

/// Whether every submission in the air began at most two frames ago (and
/// none is so far behind that the ring no longer holds its frame).
fn flights_young() -> bool {
    let (started, finished) = submissions();
    if started <= finished {
        return true;
    }
    if started - finished >= BEGAN_FRAMES as u64 {
        return false;
    }
    let oldest = BEGAN_FRAME[((finished + 1) as usize) % BEGAN_FRAMES].load(Ordering::Relaxed);
    crate::frame::current().saturating_sub(oldest) <= 2
}

/// `VICTORY_SWEEP_IN_AIR` (on; `0`: off): with the present sent ahead, the
/// sweep runs while young flights are in the air ([`flights_young`]) instead
/// of settling every flight for it every 1.5 s ([`sweep_settle_ms`], left
/// as the fallback when the flights are not young).
fn sweep_in_air() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_IN_AIR").is_none_or(|v| v != "0"))
}

/// How often, with the present sent ahead ([`late_free_present`]), a
/// submission settles every flight so the sweep can run
/// (`VICTORY_SWEEP_SETTLE_MS`, 1500; `0`: never, the sweep runs only when
/// nothing is in the air of itself). The settle waits for the card to run
/// out of work: at 4K (RX 6800, ~36 ms frames) each one made a frame of
/// 50-69 ms, a hitch in the frame graph every second and a half, and the
/// card dropped from 100 to ~97 % busy.
fn sweep_settle_ms() -> Option<u64> {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_SWEEP_SETTLE_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1500)
    });
    (ms > 0).then_some(ms)
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// Exact per-range relay landing (always active whenever [`relay`] is on).
fn relay_exact() -> bool {
    relay()
}

/// Whether the pieces the relay fetches from the card's memory come over the
/// card's copy queue (`VICTORY_RELAY_COPY=1`) and not over the queue that
/// draws.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY").is_some_and(|v| v == "1"))
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], monotonic number assigned to each `Host::card_before`
/// capture of dirty ranges.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Highest `QUEUE_ORDER` whose sync list has actually been submitted to the
/// drawing queue; locked strictly around `ExecuteCommandLists` of sync lists
/// and drawing-queue relay fetches (leaf lock: never held across
/// `send_stage::drain()`).
static DRAW_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed` (`[graphics_completed, compute_completed]`): everything ahead
/// of the first flight it has not run. A later flight never lands before an
/// earlier one, and what follows a flight (its bottom-of-pipe writes, signals)
/// never before the flight.
fn landable(line: &[Option<(usize, u64)>], completed: [u64; 2]) -> usize {
    line.iter()
        .position(|f| f.is_some_and(|(q, v)| v > completed[q]))
        .unwrap_or(line.len())
}

/// Compact summary of what a flight reads and writes across textures and
/// shadow buffers, used to decide whether a submission on `other(q)` can
/// overlap with it or must insert a GPU-side fence wait (`Host::order`).
struct FlightTouch {
    /// Sorted `(host_texture_arc_ptr, mutated)` entries (`mutated` if written,
    /// state-transitioned, twin-synced, or read back).
    textures: Vec<(usize, bool)>,
    /// Sorted `(shadow_arc_ptr, lo, hi)` ranges read by shaders/steps.
    reads: Vec<(usize, usize, usize)>,
    /// Sorted `(shadow_arc_ptr, lo, hi)` ranges written by shaders/copies.
    writes: Vec<(usize, usize, usize)>,
    /// Whether this submission uploaded CPU->GPU bytes or texture data.
    has_uploads: bool,
    /// Whether this submission contained cross-queue syncs/waits.
    has_sync: bool,
}

impl FlightTouch {
    fn finalize(&mut self) {
        // Deduplicate textures, OR-ing `mutated` for duplicate keys.
        self.textures.sort_unstable_by_key(|t| t.0);
        let mut out_t: Vec<(usize, bool)> = Vec::with_capacity(self.textures.len());
        for (k, m) in self.textures.drain(..) {
            if let Some(last) = out_t.last_mut()
                && last.0 == k
            {
                last.1 |= m;
            } else {
                out_t.push((k, m));
            }
        }
        self.textures = out_t;
        Self::coalesce_ranges(&mut self.reads);
        Self::coalesce_ranges(&mut self.writes);
    }

    fn coalesce_ranges(ranges: &mut Vec<(usize, usize, usize)>) {
        if ranges.len() <= 1 {
            return;
        }
        ranges.sort_unstable();
        let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(ranges.len());
        for (s, lo, hi) in ranges.drain(..) {
            if lo >= hi {
                continue;
            }
            if let Some(last) = out.last_mut()
                && last.0 == s
                && lo <= last.2
            {
                last.2 = last.2.max(hi);
            } else {
                out.push((s, lo, hi));
            }
        }
        *ranges = out;
    }

    fn ranges_overlap(a: &[(usize, usize, usize)], b: &[(usize, usize, usize)]) -> bool {
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            let (sa, loa, hia) = a[i];
            let (sb, lob, hib) = b[j];
            if sa < sb {
                i += 1;
            } else if sb < sa {
                j += 1;
            } else if hia <= lob {
                i += 1;
            } else if hib <= loa {
                j += 1;
            } else {
                return true;
            }
        }
        false
    }

    fn textures_conflict(a: &[(usize, bool)], b: &[(usize, bool)]) -> bool {
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i].0 < b[j].0 {
                i += 1;
            } else if b[j].0 < a[i].0 {
                j += 1;
            } else {
                if a[i].1 || b[j].1 {
                    return true;
                }
                i += 1;
                j += 1;
            }
        }
        false
    }

    /// Whether `self` and `other` have a cross-queue data or state hazard.
    fn conflicts(&self, other: &FlightTouch) -> bool {
        Self::textures_conflict(&self.textures, &other.textures)
            || Self::ranges_overlap(&self.writes, &other.reads)
            || Self::ranges_overlap(&self.writes, &other.writes)
            || Self::ranges_overlap(&self.reads, &other.writes)
    }
}

fn is_write_tex_state(state: u32) -> bool {
    // RENDER_TARGET (0x4) | UNORDERED_ACCESS (0x8) | DEPTH_WRITE (0x10)
    // | COPY_DEST (0x400) | RESOLVE_DEST (0x1000)
    state & (0x4 | 0x8 | 0x10 | 0x400 | 0x1000) != 0
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

#[cfg(test)]
mod relay_tests {
    use super::{flagged_pieces, landable};

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (gfx fence 5), its write, a signal, flight (compute fence 6), its write.
        let line = [Some((0, 5)), None, None, Some((1, 6)), None];
        assert_eq!(landable(&line, [4, 0]), 0);
        assert_eq!(landable(&line, [5, 0]), 3);
        assert_eq!(landable(&line, [5, 6]), 5);
        // Compute finishing early does not let it land ahead of an unfinished graphics flight.
        assert_eq!(landable(&line, [4, 6]), 0);
        assert_eq!(landable(&line, [u64::MAX, u64::MAX]), 5);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], [0, 0]), 2);
        assert_eq!(landable(&[None, Some((0, 9)), None], [8, 8]), 1);
        assert_eq!(landable(&[], [3, 3]), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], [5, 5]), 0);
        assert_eq!(landable(&line[3..], [5, 6]), 2);
    }

    #[test]
    fn flight_touch_detects_cross_queue_hazards_and_allows_disjoint_overlap() {
        use super::FlightTouch;
        let mut gfx = FlightTouch {
            textures: vec![(0x100, false), (0x200, true)],
            reads: vec![(0xA, 0, 128)],
            writes: vec![(0xB, 64, 128)],
            has_uploads: false,
            has_sync: false,
        };
        gfx.finalize();
        // Read-only shared texture + disjoint buffer range -> overlaps cleanly!
        let mut disjoint_compute = FlightTouch {
            textures: vec![(0x100, false), (0x300, true)],
            reads: vec![(0xA, 0, 128), (0xB, 0, 64)],
            writes: vec![(0xB, 128, 256)],
            has_uploads: false,
            has_sync: false,
        };
        disjoint_compute.finalize();
        assert!(!gfx.conflicts(&disjoint_compute));
        // Reading a texture that graphics mutated -> must wait!
        let mut tex_conflict = FlightTouch {
            textures: vec![(0x200, false)],
            reads: Vec::new(),
            writes: Vec::new(),
            has_uploads: false,
            has_sync: false,
        };
        tex_conflict.finalize();
        assert!(gfx.conflicts(&tex_conflict));
        // Reading an overlapping buffer range that graphics wrote -> must wait!
        let mut buf_conflict = FlightTouch {
            textures: Vec::new(),
            reads: vec![(0xB, 100, 200)],
            writes: Vec::new(),
            has_uploads: false,
            has_sync: false,
        };
        buf_conflict.finalize();
        assert!(gfx.conflicts(&buf_conflict));
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 512; `=256` was the value before, which barely
/// held a single 210–250 list frame and stalled the submitting thread 2–3
/// times per frame for 8–14.7 ms waiting on `lists in the air`; `=128` stopped
/// it for 92–103 ms). Dynamic descriptor slots (`1M` on AMD, `393k` on NVIDIA)
/// comfortably hold two frames in flight.
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
const fn late_writes() -> bool {
    true
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    /// Host queue (`crate::queues::GRAPHICS` or `COMPUTE`) and its fence value.
    queue: usize,
    fence: u64,
    touch: Option<FlightTouch>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Active-flight guards on every `Shadow` used by this submission (R2).
    flight_guards: Vec<crate::shadow::FlightGuard>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// Host queue (`crate::queues::GRAPHICS` or `COMPUTE`) this flight runs on.
    queue: usize,
    /// The value signalled on `queue`'s host fence behind it.
    fence: u64,
    /// Compact read/write summary for cross-queue hazard checks.
    touch: Option<FlightTouch>,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
    /// Released automatically when this flight lands and is dropped (R2).
    _flight_guards: Vec<crate::shadow::FlightGuard>,
}

/// One thing in the line of what waits for the card, in order.
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on each host queue's fence behind its last flight
    /// (`[GRAPHICS, COMPUTE]`).
    target: [u64; 2],
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    lists: 0,
    target: [0; 2],
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_MOST: usize = 7;
const WHY_WRITES: usize = 8;
const WHY_FENCE: usize = 9;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

std::thread_local! {
    /// What this thread submits is a list of ours ([`Host::execute_own`]) that
    /// needs no records of the title's heaps.
    static OWN_LIST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a present's copy goes to the card without a round of the heaps'
/// records of its own (`VICTORY_PRESENT_ALONE`, on; `0`: with one, as before).
///
/// A submission waits, before it is sent, until what the title copied into its
/// descriptor heaps as bytes is made for the card: its lists read it there.
/// The present's copy is a list of ours and names nothing of the title's heaps:
/// the picture is copied (or composed, through a heap of ours), and the panel
/// drawn out of one of ours. Its round was asked for when it was prepared, with
/// nothing to run beside: the submitting thread stood through all of it,
/// 11.7 s of the 375 of play-20261128-170540, 1.1 ms a frame, the longest wait of
/// its frame for nothing. The rounds the title's submissions need are asked for
/// by them (`crate::port_journal`), and what the next one needs is there when
/// that is sent.
const fn own_needs_no_records() -> bool {
    true
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// Snapshot of title-memory ranges that flights currently in the air may write
/// (used by R2 early-prep workers to avoid copying over unlanded flight writes).
pub(super) fn flying_written_snapshot() -> Vec<(usize, usize)> {
    if !late() {
        return Vec::new();
    }
    line().written.clone()
}

/// Acquires active-flight holds (`Shadow::acquire_flight`) on every distinct
/// `Shadow` refreshed or written by `runs` so R2 early-prep workers cannot
/// mutate those copies while this submission prepares or runs on the card.
/// None without such workers ([`prep::wanted`]): some 20,000 steps and 4,500
/// copies a frame are looked through for it, on the submitting thread.
fn acquire_flight_guards(
    runs: &[&HostList],
    whole: Option<&[(&std::sync::Arc<crate::shadow::Shadow>, usize, usize)]>,
) -> Vec<crate::shadow::FlightGuard> {
    if !prep::wanted() {
        return Vec::new();
    }
    let mut seen: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>> = Default::default();
    let mut guards = Vec::new();
    if let Some(whole) = whole {
        guards.reserve(whole.len());
        for &(shadow, _, _) in whole {
            if seen.insert(std::sync::Arc::as_ptr(shadow) as usize) {
                guards.push(shadow.acquire_flight());
            }
        }
    }
    for list in runs {
        for step in &list.deferred().copies {
            let shadow = match step {
                Step::Refresh(shadow, ..) if whole.is_none() => shadow,
                Step::GpuWrite(shadow, ..) => shadow,
                Step::Placed(p) => &p.shadow,
                _ => continue,
            };
            if seen.insert(std::sync::Arc::as_ptr(shadow) as usize) {
                guards.push(shadow.acquire_flight());
            }
        }
    }
    guards
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    blocked_by(&written, runs, true)
        .or_else(|| card_steps::copied_read(&copies, runs).then_some(WHY_READ))
        .or_else(|| early::read_elsewhere(&line(), runs).then_some(WHY_READ))
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`), or only for the second reason below (`=2`); off
/// by default.
///
/// Measured (`=2` against off, A/B by 10 s): with the title's threads
/// submitting (run fills-ab3, standing) mean 88.8 ms a frame against 100.5;
/// with submissions on our thread (`VICTORY_THIN=1`, run fills-ab4, walking)
/// 60-71 against 64-65: about one submission a frame then waits 8-15 ms for
/// landings, "what a copy at its place writes" ([`place::read_by`]), which
/// with the fills blocked the card's steps took instead.
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static MODE: OnceLock<u32> = OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_FILL_TITLE").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    });
    #[cfg(feature = "diagnostics")]
    let mode = crate::ab::pick("VICTORY_FILL_TITLE").map_or(mode, |on| if on { 2 } else { 0 });
    if mode == 0 || len > SMALL {
        return false;
    }
    !crate::watch::landed_lately(src, len, 600) || mode == 1 && crate::watch::written_since_taken(src, len)
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> = Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> = Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(String::new, |p| {
                    p.stages.iter().map(|s| s.shader.hash.to_string()).collect::<Vec<_>>().join("+")
                }),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait that comes next is for these ranges ([`stale_under_flights`]).
#[cfg(feature = "diagnostics")]
fn blame_stale(stale: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if let Some((shadow, from, _)) = stale.first() {
        let (start, len) = shadow.span();
        let key = ("title memory changed under shader writes", crate::shadow::stale_why(), 0, start as usize, len as usize);
        BLAMED.lock().unwrap_or_else(|e| e.into_inner()).0 = Some((key, *from));
    }
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (("a host copy of what a copy done on the card wrote", refused, 0, 0, 0), 0),
        _ => {
            let kind = match why {
                WHY_SYNC => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(key).or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let wide = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> =
            passes.into_iter().take(5).map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames)).collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src + len) && !fill_is_titles(src, len)
}

/// Whether they stop a title buffer copy, and if so whether by its source.
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = read_blocked(written, src, len);
    (read || touches(written, dst, dst + len)).then_some(read)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    // Whether a copy at its place waits for flights if a step reads it.
    let mut placed = false;
    for list in runs {
        let deferred = list.deferred_read();
        if deferred.blockers.is_empty() {
            continue;
        }
        for &(_, blocker) in &deferred.blockers {
            match blocker {
                Blocker::Copy { dst, src, len } => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                        return Some(WHY_READ);
                    }
                }
                Blocker::Fill { src, len, .. } => {
                    if read_blocked(written, src, len) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Blocker::Texture { at, len } => {
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Blocker::HostRead { .. } | Blocker::Host => {}
                Blocker::Placed { src, dst, len, reads_on_cpu } => {
                    let source = touches(written, src, src + len);
                    if source && reads_on_cpu {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                    if source || touches(written, dst, dst + len) {
                        placed = true;
                    }
                }
            }
        }
    }
    if placed && place::read_by(runs, written) {
        #[cfg(feature = "diagnostics")]
        if count {
            blame("what a copy at its place writes", &[], 0, 0);
        }
        Some(WHY_READ)
    } else {
        None
    }
}

/// Since the last frame-rate line, ns of [`stale_under_flights`] looking
/// through the lists' refreshes for copies shaders may be writing.
static UNDER_SCAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Where each copy is in it, if shaders may be writing it (none begins to
    // while this runs): a frame has 20,000 refreshes of some 4,500 copies.
    let mut places: ByCopy<Option<usize>> = ByCopy::default();
    let scanning = std::time::Instant::now();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, address, len) = step {
                let place = places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
                    shadow.writes_pending().then(|| {
                        spans.push((shadow.clone(), *address, *address + *len));
                        spans.len() - 1
                    })
                });
                if let Some(i) = *place {
                    let s = &mut spans[i];
                    (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len));
                }
            }
        }
    }
    UNDER_SCAN.fetch_add(scanning.elapsed().as_nanos() as u64, Ordering::Relaxed);
    stale_of(spans)
}

/// [`stale_under_flights`] from the span of everything the lists refresh of
/// each copy, in the order of their first refreshes ([`join_whole`]).
fn stale_under_flights_of(whole: &[(&std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    let scanning = std::time::Instant::now();
    let spans = whole.iter().filter(|w| w.0.writes_pending()).map(|&(shadow, from, to)| (shadow.clone(), from, to)).collect();
    UNDER_SCAN.fetch_add(scanning.elapsed().as_nanos() as u64, Ordering::Relaxed);
    stale_of(spans)
}

/// The rest of [`stale_under_flights`]: of `spans` (copies shaders may be
/// writing), those whose title bytes are still to be put in.
fn stale_of(mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there. With [`card_steps`] the pages of the
        // title's ring of constants come here too, which were waited for
        // before: hundreds of short runs each, at about 1.5 us a run.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        spans.retain(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left));
        return spans;
    }
    spans.retain(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from));
    spans
}

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`; off by default, 1; `VICTORY_JOIN_LISTS`,
/// 48).
///
/// The idea is fxceless/victory-fork's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() { joins_asked() } else { (1, 1) }
}

/// Whether the parts [`joins`] prepares together go to the queue in one
/// call, a full wait between two of them (`VICTORY_JOIN_SEND=1`; off by
/// default; [`joints`]).
pub(crate) fn join_send() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_JOIN_SEND").is_some_and(|v| v == "1");
        if on {
            tracing::info!("parts of a submission prepared together go to the queue in one call, a full wait between them (VICTORY_JOIN_SEND=1)");
        }
        on
    })
}

fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (parts, lists) = *MOST.get_or_init(|| (of("VICTORY_JOIN_PARTS").unwrap_or(1).max(1), of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1)));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_PARTS") {
        return (if on { 8 } else { 1 }, lists);
    }
    (parts, lists)
}

/// Why a part could not be prepared together with those before it
/// ([`joinable`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JoinRefused {
    /// It has a title buffer copy or a step of ours done on the CPU.
    CpuStep,
    /// Something done on the CPU for it reads what those before it write.
    Reads,
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> Result<(), JoinRefused> {
    if next.iter().any(|l| l.deferred().has_copy_or_run) {
        return Err(JoinRefused::CpuStep);
    }
    let ahead: Vec<&HostList> = ahead.collect();
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead).into_iter().flat_map(|(_, ranges)| ranges).collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(deferred.writes.iter().map(|&(at, _, bytes)| (at, at + bytes)));
        written.extend(deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)));
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    if early::joined_elsewhere(&ahead, next) {
        JOIN_READS[4].fetch_add(1, Ordering::Relaxed);
        Err(JoinRefused::Reads)
    } else if blocked_by(&joined, next, false).is_some() {
        join_reads_blame(&joined, next);
        Err(JoinRefused::Reads)
    } else {
        Ok(())
    }
}

/// Since the last frame-rate line, parts not prepared with those before
/// them because a step of theirs on the CPU reads what those write
/// ([`joinable`]), by the step: a fill of upload memory, a texture's
/// upload, a buffer copy (its source or destination), a copy at its place,
/// another (what a copy at its place writes).
static JOIN_READS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// [`JOIN_READS`], taken.
pub(crate) fn join_reads_take() -> [u64; 5] {
    std::array::from_fn(|i| JOIN_READS[i].swap(0, Ordering::Relaxed))
}

/// Which step of `runs` reads what `written` holds, for [`JOIN_READS`]; the
/// first ones are said with the ranges (which title memory the title's
/// shaders write that a later part's step on the CPU reads).
fn join_reads_blame(written: &[(usize, usize)], runs: &[&HostList]) {
    let mut found: Option<(usize, &'static str, usize, usize)> = None;
    'all: for list in runs {
        for step in &list.deferred().copies {
            found = match step {
                &Step::Fill(_, src, len, _) if read_blocked(written, src, len) => Some((0, "a fill of upload memory", src, len)),
                Step::Texture(upload) => {
                    let (at, len) = upload.staging.memory();
                    touches(written, at, at + len).then_some((1, "a texture's upload", at, len))
                }
                &Step::Copy(dst, src, len) => copy_blocked(written, dst, src, len)
                    .map(|read| if read { (2, "a buffer copy's source", src, len) } else { (2, "a buffer copy's destination", dst, len) }),
                Step::Placed(p) if matches!(p.waits(written), place::Waits::Yes) => Some((3, "a buffer copy at its place", p.src, p.len)),
                _ => None,
            };
            if found.is_some() {
                break 'all;
            }
        }
    }
    let (kind, what, at, len) = found.unwrap_or((4, "what a copy at its place writes", 0, 0));
    JOIN_READS[kind].fetch_add(1, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 24 {
        let i = written.partition_point(|r| r.1 <= at);
        let (from, to) = written.get(i).copied().unwrap_or((0, 0));
        tracing::info!(
            step = what,
            read = format_args!("{at:#x}+{len:#x}"),
            written = format_args!("{from:#x}+{:#x}", to.saturating_sub(from)),
            "a part was not prepared with those before it: a step of its on the CPU reads what they write"
        );
    }
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred.writes.iter().rev().find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(last, Some((at, crate::queue::Written::Value(v), n)) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Lists and the order they run in.
type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
fn split<T>(lists: Vec<T>, order: Vec<usize>, cut: usize) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() || first.iter().any(|i| second.contains(i)) {
        return Err((lists, order));
    }
    let behind: Vec<bool> = (0..lists.len()).map(|i| second.contains(&i)).collect();
    let place = |i: usize| behind[..i].iter().filter(|&&b| b == behind[i]).count();
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`). Allocators
/// recycle immediately once their GPU fence has completed; COM/upload
/// references still respect [`bury_lag`] via [`retire`].
fn land() {
    let began = std::time::Instant::now();
    let landed: Vec<_> = {
        let mut line = line();
        std::mem::take(&mut line.landed)
    };
    let lists = landed.iter().map(|(lists, _)| lists.len() as u64).sum::<u64>();
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
    if lists > 0 {
        let at = if LANDS_FOR_SUBMIT.get() { 2 } else { 0 };
        LANDED_RESET[at].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        LANDED_RESET[at + 1].fetch_add(lists, Ordering::Relaxed);
    }
}

thread_local! {
    /// Set while the thread that prepares submissions calls [`land`] after
    /// one ([`LANDED_RESET`]).
    static LANDS_FOR_SUBMIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Since the last frame line, for the relay's line: nanoseconds of [`land`]
/// and the lists it reset, by the other threads (the late helper's, the send
/// stage's), and by the thread that prepares submissions after one.
static LANDED_RESET: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether, with the relay, the thread that prepares submissions leaves the
/// reset of the landed flights' lists to the late helper
/// (`VICTORY_LAND_HELPER=1`; off by default): it resets them after each
/// submission, while the helper is woken after every landing to do the same
/// ([`Host::relay_land`] sets `poke`), and they took turns at whatever was
/// there.
///
/// That thread is the frame's limit (31 of 34 ms a frame in the runs of
/// 2026-11-27). A reset drops the list's descriptor slots and upload memory
/// and resets its host list ([`crate::list::recycle`]). Nothing waits for
/// it but the pool of idle lists, and the helper runs [`land`] after every
/// landing whatever this says. (Not on the relay's own thread: the resets
/// take locks a thread waiting for a landing may hold.)
fn land_by_helper() -> bool {
    if !relay() || send_stage::on() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_LAND_HELPER") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_LAND_HELPER"))
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    crate::cores::keep_on_fast_cores("victory-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        // SAFETY: our fences and event.
        unsafe {
            for q in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                if target[q] > 0 && host.fence_of(q).GetCompletedValue() < target[q]
                    && host.fence_of(q).SetEventOnCompletion(target[q], event).is_ok()
                {
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(Some(target[q]));
                    WaitForSingleObject(event, INFINITE);
                }
            }
        }
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    crate::cores::keep_on_fast_cores("victory-relay");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<(usize, u64)>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some((flight.queue, flight.fence)),
                        _ => None,
                    })
                    .collect();
                // SAFETY: plain queries of both host fences.
                let completed = unsafe {
                    [
                        host.fence_of(crate::queues::GRAPHICS).GetCompletedValue(),
                        host.fence_of(crate::queues::COMPUTE).GetCompletedValue(),
                    ]
                };
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or((crate::queues::GRAPHICS, 0)));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err((queue, target)) => {
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host queue's fence and this thread's event.
                let waited = unsafe {
                    host.fence_of(queue).SetEventOnCompletion(target, event).map(|()| {
                        WaitForSingleObject(event, INFINITE);
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
struct RelayBack {
    work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    found: Option<Vec<Vec<(usize, usize)>>>,
}

fn relay_hand_back(back: &[Declared]) -> RelayBack {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Ranges `finals` proves final are left out: no shader write can land in
    // them, so the compare would find nothing (the batch's readback of the
    // copies, `find_all`, is skipped with them when none is left).
    let skip = crate::shadow::skip_final_compare();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        let plan = crate::shadow::compare_plan(spans, skip, |from, to| shadow.compare_skippable(from, to - from, skip));
        for &(from, to) in &plan.skipped {
            shadow.skipped_compare(from, to - from);
        }
        for &(from, to) in &plan.compare {
            shadow.relay_compared(from, to - from);
        }
        work.extend(plan.compare.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        self.found = Some(crate::shadow::find_all(&self.work));
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    }

    /// What differs goes into title memory.
    fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let pieces: Vec<(usize, usize, usize)> =
                found.iter().enumerate().flat_map(|(i, found)| found.iter().map(move |&(at, n)| (i, at, n))).collect();
            let start = |i: usize| self.work[i].0.span().0 as usize;
            let mut order: Vec<usize> = (0..pieces.len()).collect();
            order.sort_by_key(|&p| (start(pieces[p].0) + pieces[p].1) / crate::land::BLOCK);
            let cut: Vec<(usize, usize)> = order.iter().map(|&p| (start(pieces[p].0) + pieces[p].1, pieces[p].2)).collect();
            let jobs = land::jobs(&cut);
            let put: Vec<std::sync::atomic::AtomicU64> = self.work.iter().map(|_| Default::default()).collect();
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                for &p in &order[jobs[j].clone()] {
                    let (i, at, n) = pieces[p];
                    put[i].fetch_add(self.work[i].0.land_back(at, n, &mut notes), Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::BACK_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge = |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        let l: Vec<f64> = LANDED_RESET.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "landed flights' lists reset per frame: {:.0} lists in {:.2} ms by the thread that prepares submissions, after them, \
             {:.0} lists in {:.2} ms by other threads (the late helper, woken after each landing; the send stage) \
             (VICTORY_LAND_HELPER={}: the preparing thread leaves them to the helper)",
            l[3],
            l[2] / 1e6,
            l[1],
            l[0] / 1e6,
            u8::from(land_by_helper()),
        );
        if send::own() {
            let t: Vec<f64> = send::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters; {:.2} ms \
                 taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out              of what shaders wrote; {:.2} copies into textures out of what shaders wrote; {:.2} fills behind one in its list out of \
             its source (VICTORY_PLACED_THROUGH); {:.2} out of memory in place (VICTORY_PLACED_IN_PLACE)",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
            t[4],
            t[5],
        );
    }
    early::log(frames);
    card_steps::log(frames);
    crate::port::log(frames);
    crate::port_cbv::log(frames);
    crate::watch::port_guard_line(frames);
    crate::port_journal::line(frames);
    prep::line(frames);
    crate::picked::log(frames);
    crate::bake::log();
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    if late_exact() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
        let u = crate::shadow::under_stats().map(|n| n as f64 / frames);
        let ms = |i: usize| u[i] / 1e6;
        tracing::info!(
            "of those, ms a frame: {:.2} finding copies in the lists' refreshes, {:.0} calls: {:.2} asking what was written, {:.2} finding the pages, {:.2} waiting for the locks, {:.2} comparing pages (threads together: {:.2} reading title memory, {:.2} comparing and putting in), {:.2} noting the runs; {:.0} stale pages",
            UNDER_SCAN.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames,
            u[9],
            ms(0),
            ms(1),
            ms(2),
            ms(3),
            ms(5),
            ms(6),
            ms(4),
            u[8],
        );
    }
}

pub(crate) mod aside;
pub(crate) mod gpu_timings;
pub mod awake;
mod card_steps;
mod early;
mod front;
use front::*;
mod joints;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) mod indirects;
mod panel;
mod place;
pub(crate) mod prep;
pub(crate) mod preludes;
pub(crate) mod rec;
mod send;
mod send_stage;
mod upq;
pub(crate) use send::{goes_as_words, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod upcheck;
#[cfg(feature = "diagnostics")]
pub(crate) mod rtstamps;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
const fn join_copies() -> bool {
    true
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// See [`HostList::defer_gpu_write`].
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DECLARE_ONCE").map_or(true, |v| v != "0"))
}

/// Of declared writes that have run on the card: those into title memory
/// in place whose writes are told (`crate::inplace::tells`), each byte
/// once, noted written ([`crate::shadow::in_place_written`]).
fn in_place_landed<'a>(back: impl Iterator<Item = &'a Declared>) {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        // (The fills made ahead read title memory itself, whether another
        // copy of it has to be told or not.)
        if shadow.in_place() && prep::wanted() {
            declared.iter().for_each(|&(from, to)| crate::watch::note_other_bytes(from, to - from));
        }
        if shadow.in_place_tells() {
            ranges.extend(declared.iter().copied());
        }
    }
    if ranges.is_empty() {
        return;
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, ranges);
    let spans: Vec<(usize, usize)> = joined.into_iter().map(|(from, to)| (from, to - from)).collect();
    crate::shadow::in_place_written(&spans);
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    // Where each copy is in it, and the ranges seen: dispatches declare the
    // same ranges thousands of times a frame.
    let mut places: ByCopy<usize> = ByCopy::default();
    let mut seen = std::collections::HashSet::<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>::default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                if !seen.insert((key, *address, *len)) {
                    continue;
                }
                let i = *places.entry(key).or_insert_with(|| {
                    back.push((shadow.clone(), Vec::new()));
                    back.len() - 1
                });
                back[i].1.push((*address, *address + *len));
            }
        }
    }
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    let texbacks = list.deferred().texture_backs.len() as u64;
    read_backs_now(list);
    #[cfg(feature = "diagnostics")]
    if texbacks > 0 {
        crate::land::count(crate::land::stat::TEXBACKS, texbacks);
        crate::land::count(crate::land::stat::TEXBACK_US, began.elapsed().as_micros() as u64);
    }
}

/// Whether a landing tells the title (its fences, its bottom-of-pipe values)
/// before it lets go of the landed flights' own things: their plans of copies
/// in the card's memory, the lists of ours that ran ahead of them, their
/// lists' descriptor tables (`VICTORY_LAND_TELL_FIRST`, on; `0`: flight by
/// flight between the title's fences, as before). None of that is the title's
/// to see, and the title stands at those fences: its render thread waited on a
/// fence the relay sets 72 % of a profile's wall time (profile of
/// 2026-11-27 01:10, the title's spin with `mwaitx` and `Sleep`), and the
/// letting go took a share of the relay's "read-backs and lists" (7.7-8.4 ms a
/// frame of 14 ms landing in settled scenes, 43-62 ms of 49-71 ms in new ones;
/// run play-20261127-013509-fast).
pub(crate) const fn land_tell_first() -> bool {
    true
}

fn read_backs_now(list: &HostList) {
    // Textures shaders wrote that the title reads on the CPU
    // ([`crate::texback`]).
    for back in &list.deferred().texture_backs {
        let (from, to) = back.range();
        let _write_guard = crate::watch::our_write_guard(from, to.saturating_sub(from));
        crate::texback::land(back);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let span = if *rows == 0 { 0 } else { (*rows - 1) * pitch + row };
        let _write_guard = crate::watch::our_write_guard(*at, span);
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    // Title memory in place: nothing to compare, its pages are noted
    // written (the submissions have run).
    in_place_landed(back.iter());
    // Ranges `finals` proves final are left out: no shader write can land in
    // them, so the compare would find nothing. When a batch is left with
    // none, its readback (`find_all`, which reads every byte of it) is not
    // made at all.
    let skip = crate::shadow::skip_final_compare();
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() || shadow.in_place() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let plan = crate::shadow::compare_plan(spans, skip, |from, to| shadow.compare_skippable(from, to - from, skip));
            for &(from, to) in &plan.skipped {
                shadow.skipped_compare(from, to - from);
            }
            work.extend(plan.compare.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        let found = if work.is_empty() {
            // Nothing in the batch needs comparing: the readback is skipped.
            Vec::new()
        } else {
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let found = crate::shadow::find_all(&work);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
            found
        };
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        let plan = crate::shadow::compare_plan(spans, skip, |from, to| shadow.compare_skippable(from, to - from, skip));
        for &(from, to) in &plan.skipped {
            shadow.skipped_compare(from, to - from);
        }
        for (from, to) in plan.compare {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

/// `VICTORY_SEGMENT_TIGHT`: the reaction to the card's shared (NON_LOCAL)
/// aperture running short, strictly opt-in.
///
/// A card whose own memory is oversubscribed spills into the PC's memory
/// shared with it; submissions sent ahead then hold command allocators and
/// intermediate allocations that the title's own allocations need. Unset (or
/// `0`) the reaction is off and nothing is sampled at all; set to a percent
/// (1..=100) the aperture is looked at most every 100 ms, and while it is
/// over that percent of its budget (it must fall below `pct - 10` to
/// recover) submissions sent ahead trim the idle pools and are settled at
/// most once per 250 ms — not on every submit, so the pipeline is not
/// drained.
///
/// The state machine here has no clock, no DXGI query and no global state of
/// its own: [`SegmentTight::sample`] takes the four numbers of
/// `Host::video_memory` and the moment, and [`SegmentTight::react`] decides
/// the rate limit from that moment and a submission number, so both are
/// plain unit tests. [`state`] holds this process's state, `None` unless the
/// variable arms it.
mod segment_tight {
    use std::sync::{Mutex, OnceLock};

    /// How often the aperture is looked at while armed.
    pub(super) const SAMPLE_MS: u64 = 100;

    /// While tight, the flights are settled at most once in this many
    /// milliseconds, and never twice for one submission: 250 ms, so a submit
    /// is not drained on every one. The drain costs the pipeline; the title's
    /// allocations are the things held up without it.
    pub(super) const REACT_MS: u64 = 250;

    /// The numbers [`super::Host::video_memory`] gives, in bytes: the card's
    /// own budget and use, then the PC's memory shared with it. The reaction
    /// looks at the last two.
    pub(super) type VideoMemory = [u64; 4];

    /// The `VICTORY_SEGMENT_TIGHT` percent from the variable's text: `None`
    /// unless it is explicitly 1..=100. Unset, `0`, and anything else (a
    /// negative, `92.0`, `101`, `abc`) leave the reaction off.
    pub(super) fn pct(raw: Option<&str>) -> Option<u8> {
        raw?.trim().parse::<u8>().ok().filter(|&pct| (1..=100).contains(&pct))
    }

    /// This process's state, `None` unless the variable arms it; the text is
    /// parsed once, and then an off build does nothing else here.
    pub(super) fn state() -> Option<&'static Mutex<SegmentTight>> {
        static STATE: OnceLock<Option<Mutex<SegmentTight>>> = OnceLock::new();
        STATE
            .get_or_init(|| {
                let raw = std::env::var("VICTORY_SEGMENT_TIGHT").ok();
                pct(raw.as_deref()).map(|pct| Mutex::new(SegmentTight::new(pct)))
            })
            .as_ref()
    }

    /// The reaction's state: the percent it was armed at, whether the last
    /// sample found the aperture tight, when it last sampled, and the last
    /// submission it settled for with when it did.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct SegmentTight {
        pct: u8,
        tight: bool,
        sampled: Option<u64>,
        reacted: Option<(u64, u64)>,
    }

    impl SegmentTight {
        pub(super) const fn new(pct: u8) -> Self {
            Self { pct, tight: false, sampled: None, reacted: None }
        }

        /// The percent the variable named.
        pub(super) const fn percent(&self) -> u8 {
            self.pct
        }

        pub(super) const fn is_tight(&self) -> bool {
            self.tight
        }

        /// Whether a sample is due at `now`: [`SAMPLE_MS`] after the last.
        pub(super) fn due(&self, now: u64) -> bool {
            self.sampled.is_none_or(|last| now >= last.saturating_add(SAMPLE_MS))
        }

        /// Takes the numbers [`super::Host::video_memory`] gave at `now` and
        /// says whether the shared aperture is over its line, with hysteresis:
        /// while it is tight it must fall below `pct - 10` of the budget to
        /// recover, so one sample either way cannot flap it. `None` when no
        /// sample is due (the last answer stands); a budget of zero, which
        /// the adapter may not give, cannot recover it either.
        pub(super) fn sample(&mut self, now: u64, [_, _, budget, used]: VideoMemory) -> Option<bool> {
            if !self.due(now) {
                return None;
            }
            self.sampled = Some(now);
            if budget > 0 {
                let line = if self.tight { self.pct.saturating_sub(10) } else { self.pct };
                self.tight = u128::from(used) * 100 > u128::from(budget) * u128::from(line);
            }
            Some(self.tight)
        }

        /// Whether the tight reaction may settle the flights now, for the
        /// submission numbered `batch`: only while tight, at most once per
        /// [`REACT_MS`] window and never twice for the same submission. Takes
        /// the slot when it says yes, so submissions between windows do not
        /// pile up drains.
        pub(super) fn react(&mut self, now: u64, batch: u64) -> bool {
            if !self.tight {
                return false;
            }
            if let Some((last_batch, last_at)) = self.reacted
                && (batch == last_batch || now < last_at.saturating_add(REACT_MS))
            {
                return false;
            }
            self.reacted = Some((batch, now));
            true
        }
    }

    #[cfg(test)]
    mod tests {
        use super::{SegmentTight, pct};

        /// The reaction is strictly opt-in: unset, `0`, or anything that is
        /// not 1..=100 leaves it off; the documented 85 and 92 arm it.
        #[test]
        fn off_unless_set_to_a_percent() {
            for raw in [None, Some(""), Some("0"), Some("00"), Some("101"), Some("-1"), Some("abc"), Some("92.0"), Some("92 %")] {
                assert_eq!(pct(raw), None, "{raw:?} does not arm it");
            }
            for (raw, want) in [(Some("1"), 1), (Some("85"), 85), (Some("92"), 92), (Some(" 100 "), 100)] {
                assert_eq!(pct(raw), Some(want), "{raw:?}");
            }
        }

        /// The shared aperture is tight above 92% and recovers only below
        /// 82% (`VICTORY_SEGMENT_TIGHT=92`), so one sample either way does
        /// not flap it; samples are taken at most every 100 ms, and a budget
        /// the adapter cannot give does not recover it.
        #[test]
        fn tightens_and_recovers_with_hysteresis() {
            let budget = 1000;
            let mut state = SegmentTight::new(92);
            assert_eq!(state.sample(0, [0, 0, budget, 919]), Some(false));
            assert_eq!(state.sample(50, [0, 0, budget, 999]), None, "not due yet");
            assert_eq!(state.sample(100, [0, 0, budget, 921]), Some(true));
            assert_eq!(state.sample(200, [0, 0, budget, 829]), Some(true), "above 82: still tight");
            assert_eq!(state.sample(300, [0, 0, budget, 819]), Some(false), "below 82: recovered");
            assert_eq!(state.sample(400, [0, 0, budget, 950]), Some(true));
            assert_eq!(state.sample(500, [0, 0, 0, 0]), Some(true), "no budget: cannot recover");
            assert_eq!(state.sample(600, [0, 0, budget, 919]), Some(true), "still latched down to 82");
        }

        /// The flights are settled at most once per reaction window and never
        /// twice for one submission; it only happens while tight.
        #[test]
        fn the_reaction_is_rate_limited() {
            let mut state = SegmentTight::new(92);
            assert!(!state.react(0, 1), "not tight");
            assert_eq!(state.sample(0, [0, 0, 1000, 921]), Some(true));
            assert!(state.react(1_000, 7), "the first settle after the crossing");
            assert!(!state.react(1_001, 8), "inside the window");
            assert!(!state.react(1_249, 8), "inside the window");
            assert!(state.react(1_250, 8), "the window has passed");
            assert!(!state.react(2_000, 8), "never twice for one submission");
            assert!(state.react(2_000, 9), "a newer submission after the window");
            // Ten submissions in one window settle once, not ten times.
            let mut state = SegmentTight::new(92);
            assert_eq!(state.sample(0, [0, 0, 1000, 921]), Some(true));
            let settled = (0..10).filter(|i| state.react(3_000 + i * 10, 100 + i)).count();
            assert_eq!(settled, 1);
        }
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude = OnceLock::new();
            let alive = Counted::new();
            if !lazy_prelude() && !preludes::on() {
                let made = self.make_prelude();
                if made.is_some() {
                    alive.has_prelude();
                }
                let _ = prelude.set(made);
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            Ok(HostList {
                title_state_lost: std::sync::atomic::AtomicBool::new(false),
                hudless: std::sync::atomic::AtomicBool::new(false),
                prepared: std::sync::atomic::AtomicU64::new(0),
                prep: Mutex::new(None),
                timings: OnceLock::new(),
                allocator,
                list: rec::Rec::new(list),
                deferred: std::sync::RwLock::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                twins: Mutex::default(),
                has_writing_twins: std::sync::atomic::AtomicBool::new(false),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                watched: crate::watchdraw::Noted::default(),
                #[cfg(feature = "diagnostics")]
                flash: crate::flash::Noted::default(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                coming: Mutex::default(),
                picks: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                buffer_epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                use_id: std::sync::atomic::AtomicU64::new(next_epoch()),
                _alive: alive,
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                rt: rtstamps::Noted::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                CARD_COMPARE.as_ptr().cast(),
                CARD_COMPARE.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::wire::COMPARE.into());
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    fn card_before(&self, declared: &[Declared], picked: &crate::picked::Ranges, flown: bool, defer_sync: bool) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        let defer_sync = defer_sync && !upcheck::on();
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<&crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).collect();
        // With the relay: each taking of dirty ranges gets a monotonic number;
        // `DRAW_ORDER` is updated only once the corresponding sync list is
        // actually submitted to the drawing queue.
        let sent_as = if relay() {
            let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
            *order += 1;
            *order
        } else {
            0
        };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let (mut dirty, card_guards) = crate::shadow::card_dirty(sent_as);
        gathering.end();
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(|size| {
                let bytes = crate::shadow::card_hash_bytes(size);
                let before = crate::card_pool::buffer(&self.device, bytes).or_else(|| self.uav_buffer(bytes))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        let mut up = None;
        let mut pre_sync = None;
        // The bytes as they are now, whatever later submissions put there.
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let own = if send::own() { send::take(self, &dirty) } else { None };
        taking.end();
        if !dirty.is_empty() {
            if !defer_sync {
                // With the send stage off for this path: drain earlier jobs so
                // this immediate send goes behind them on the drawing queue.
                send_stage::drain();
            }
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            let mut up_wait = None;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<Option<ID3D12CommandList>> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    let drawing_for_upq = (!defer_sync).then_some(&self.queue);
                    if let Some(own) = &own {
                        // With `upq`: the submission's own memory (the PC's)
                        // comes whole into a buffer of ours in the card's on
                        // the copy queue; the sends come from there.
                        if looks.is_none() && upq::on() {
                            let (memory, used) = own.source();
                            if let Some((slot, wait)) = upq::send_with_wait(self, drawing_for_upq, &[(memory, 0, memory, used)], |_, _, _| {}) {
                                up = Some(slot);
                                up_wait = wait;
                            }
                        }
                        let from = up.as_ref().and_then(upq::Slot::bounce);
                        own.record(self, list, &dirty, |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)), from);
                    }
                    // With `upq`: the PC's bytes come into a buffer of ours
                    // on the copy queue, and this list copies them from
                    // there (the card's memory), after a wait for that.
                    if own.is_none() && looks.is_none() && upq::on() {
                        let sides: Vec<_> = dirty.iter().map(|(shadow, _)| shadow.card_sides()).collect();
                        let mut ranges: Vec<upq::Range<'_>> = Vec::new();
                        let mut card_offsets: Vec<u64> = Vec::new();
                        for ((shadow, rs), side) in dirty.iter().zip(&sides) {
                            if let Some((staging, _, _)) = side {
                                let card_off = shadow.card_offset();
                                for &(a, b) in rs {
                                    ranges.push((&shadow.buffer, a as u64, *staging, (b - a) as u64));
                                    card_offsets.push(card_off);
                                }
                            }
                        }
                        if let Some((slot, wait)) = upq::send_with_wait(self, drawing_for_upq, &ranges, |i, bounce, at| {
                            let (card, offset, _, bytes) = ranges[i];
                            list.CopyBufferRegion(card, card_offsets[i] + offset, bounce, at, bytes);
                        }) {
                            up = Some(slot);
                            up_wait = wait;
                        }
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() && up.is_none() {
                            let card_off = shadow.card_offset();
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(&shadow.buffer, card_off + a as u64, staging, a as u64, (b - a) as u64);
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        // (Once for each buffer, however many copies lie in
                        // it: codec-d/cool_fox 641835a4.)
                        if own.is_none() && before.is_some() && !ranges.is_empty() {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for (shadow, ranges) in &dirty {
                        let (Some((_, Some(before), _)), size) = (shadow.card_sides(), shadow.card_hash_size()) else {
                            continue;
                        };
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in run 75): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress() + shadow.card_offset());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        let joins = rehash_runs() || own.is_some();
                        let runs: Vec<crate::shadow::CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else {
                            // (In order: the next of the same piece, of the
                            // tens of thousands there are, says nothing.)
                            let mut runs: Vec<crate::shadow::CardSpan> = Vec::new();
                            for run in ranges.iter().map(|&(a, b)| shadow.card_run(a, b)) {
                                match runs.last_mut() {
                                    Some(last) if joins && (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                                    _ => runs.push(run),
                                }
                            }
                            runs
                        };
                        // The same pieces in fewer passes (`rehash_runs`).
                        let runs = if joins { crate::shadow::joined_piece_runs(runs) } else { runs };
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                        for run in runs {
                            card_pass(list, &run, size as u32, 0, 0);
                        }
                    }
                    list.Close()?;
                    let cmd: ID3D12CommandList = list.cast()?;
                    if defer_sync {
                        Ok(Some(cmd))
                    } else {
                        let mut order = DRAW_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                        self.queue.ExecuteCommandLists(&[Some(cmd)]);
                        if sent_as > 0 {
                            *order = (*order).max(sent_as);
                        }
                        drop(order);
                        Ok(None)
                    }
                })()
            };
            let deferred_cmd = match recorded {
                Ok(cmd) => cmd,
                Err(e) => fail(format_args!("host copies in the card's memory could not be brought up to date ({e})")),
            };
            if let Some(cmd) = deferred_cmd {
                pre_sync = Some(send_stage::PreSync { up_wait, sync: Some(cmd), sent_as });
            }
            used.push((false, sync));
        } else if sent_as > 0 {
            if defer_sync {
                pre_sync = Some(send_stage::PreSync { up_wait: None, sync: None, sent_as });
            } else {
                send_stage::drain();
                let mut order = DRAW_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                *order = (*order).max(sent_as);
            }
        }
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            _flight_guards: card_guards,
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            up,
            pre_sync,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air.
        let mut at = work.taken;
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (from, to),
                    span,
                    at,
                    compared,
                    picked: false,
                });
                if compared {
                    at += span.pieces;
                }
            }
        }
        for (shadow, from, len) in looked {
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(span) = shadow.card_span(*from, from + len)
                && twin
                && u64::from(at + span.pieces) * 4 <= work.differs.2
            {
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (*from, from + len),
                    span,
                    at,
                    compared: true,
                    picked: true,
                });
                at += span.pieces;
            }
        }
        work.taken = at;
        if plan.ranges.iter().any(|r| r.compared) {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // What the submission's shaders wrote, first â€” targeted to
                    // the compared buffers instead of a global NULL UAV drain.
                    let mut uav_barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
                    let mut seen_bufs: Vec<usize> = Vec::new();
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let raw = r.shadow.buffer.as_raw() as usize;
                        if !seen_bufs.contains(&raw) {
                            seen_bufs.push(raw);
                            let p = std::mem::transmute_copy::<ID3D12Resource, ID3D12Resource>(&r.shadow.buffer);
                            uav_barriers.push(D3D12_RESOURCE_BARRIER {
                                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                        pResource: std::mem::ManuallyDrop::new(Some(p)),
                                    }),
                                },
                            });
                        }
                    }
                    if !uav_barriers.is_empty() {
                        list.ResourceBarrier(&uav_barriers);
                    }
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) else {
                            continue;
                        };
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress() + r.shadow.card_offset());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        // (What is only looked at keeps its hashes: what
                        // changed there is the next declared range's to land.)
                        card_pass(list, &r.span, size as u32, r.at, if flown && !r.picked { 2 } else { 1 });
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        work.out += 1;
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        if let Some(slot) = plan.up {
            upq::give_back(slot);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        // SAFETY: plain object creation.
        let copying = relay_copy().then(|| unsafe {
            (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                    ..Default::default()
                })?;
                Ok(((allocator, list), queue))
            })()
        });
        let (list, queue) = match copying {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    fn relay_card_back(&self, plans: &[(&CardPlan, u64)], fetch: &mut Option<RelayFetch>, meanwhile: &mut dyn FnMut()) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let mut seen = std::collections::HashSet::new();
            for &(plan, behind) in plans {
                plan.picked_found(differs);
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .filter(|r| !r.picked)
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                            let wanted = suspects.map_or(flagged, |s| s.wanted((r.shadow.id(), r.span.first + p), flagged));
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, wanted)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    for p in 0..r.span.pieces {
                        if fetched.binary_search(&(copy, r.span.first + p)).is_err() {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !seen.contains(&(copy, lo, hi)) {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    continue;
                                }
                            }
                            if upcheck::on() {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            seen.insert((copy, lo, hi));
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *DRAW_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        // (With the send stage a flight joins the line before it is on the
        // queue: the last value that thread signalled, read before the
        // fetch goes, is what the fetch is known to run behind.)
        let ahead = match copy_queue {
            Some(_) => 0,
            None if crate::queues::enabled()
                && line().target[crate::queues::COMPUTE] > unsafe { self.compute_fence.GetCompletedValue() } =>
            {
                0
            }
            None if send_stage::on() => send_stage::sent_fence(),
            None => line().target[crate::queues::GRAPHICS],
        };
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in check.as_ref().map_or(&pieces, |c| &c.copies) {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = &copy_queue {
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    meanwhile();
                    fence.SetEventOnCompletion(sent, event)?;
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(None);
                    WaitForSingleObject(event, INFINITE);
                    return Ok(behind);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = DRAW_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                meanwhile();
                fence.SetEventOnCompletion(sent, event)?;
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                WaitForSingleObject(event, INFINITE);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                if let Some(check) = &check {
                    for i in jobs[j].clone() {
                        // SAFETY: as below.
                        unsafe { check.look(i, data) };
                    }
                }
                let mut notes = land::Notes::default();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    let addressed: Vec<(usize, usize, usize)> =
                        run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run, and the next waits
                    // for this call.
                    put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::CARD_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// A landed flight's own things go: its plan of copies in the card's
    /// memory, the list of ours that ran ahead of it, its lists' descriptor
    /// tables; its lists are kept in `landed` to be reset. Nothing of it is
    /// the title's to see.
    fn flight_let_go(&self, flight: Flight, landed: &mut Vec<(Vec<crate::list::Detached>, Vec<usize>)>) {
        let Flight { mut lists, order, card, own, .. } = flight;
        if let Some(card) = card {
            self.card_done(card);
        }
        if let Some(own) = own {
            own.landed();
        }
        for detached in &mut lists {
            detached.release_tables();
        }
        landed.push((lists, order));
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<(&CardPlan, u64)> = flights.iter().filter_map(|f| Some((f.card.as_ref()?, f.fence))).collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                // Title memory in place: nothing to compare, its pages are
                // noted written (the card has run the flights).
                in_place_landed(flights.iter().flat_map(|f| f.back.iter()));
                for flight in &flights {
                    for (shadow, ranges) in flight.back.iter().filter(|(shadow, _)| !shadow.carded() && !shadow.in_place()) {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(&plans, fetch, &mut || {
                    if crate::land::on() {
                        let _looking = crate::timeline::span("landing: looking through copies, beside the fetch");
                        hand_back.look(crate::land::stat::SCAN_BESIDE);
                    }
                });
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");
        let tell_first = land_tell_first();
        let mut last = 0;
        let mut landed = Vec::new();
        // With `VICTORY_LAND_TELL_FIRST`: the flights whose lists are let go
        // once the title has been told.
        let mut after: Vec<Flight> = Vec::new();
        // Whether a fence or a value in memory was told.
        let mut told = false;
        let mut telling = std::time::Instant::now();
        for item in items {
            told |= !matches!(item, Late::Run(_));
            telling = match item {
                Late::Run(flight) => {
                    last = flight.number;
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    let read = crate::land::spent(crate::land::stat::BACKS_ONLY, telling);
                    if tell_first {
                        after.push(flight);
                    } else {
                        self.flight_let_go(flight, &mut landed);
                        crate::land::spent(crate::land::stat::LET_GO, read);
                    }
                    crate::land::spent(crate::land::stat::READ_BACKS, telling)
                }
                Late::Write(at, what, bytes) => {
                    let _write_guard = crate::watch::our_write_guard(at, bytes);
                    what.write(at as *mut u8, bytes);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        // The title has been told all it is told by this landing.
        crate::land::count(crate::land::stat::TOLD_AT, landing.elapsed().as_micros() as u64);
        crate::land::count(crate::land::stat::LANDINGS, 1);
        if tell_first && told {
            // The line of submissions may stand at one of those fences or
            // values: it looks again now, not once the lists below are let
            // go and the helper has reset them (or its millisecond is up).
            crate::queue::line_moved();
        }
        if !after.is_empty() {
            stage.next("landing: lists let go after the title was told");
            let letting = std::time::Instant::now();
            for flight in after {
                self.flight_let_go(flight, &mut landed);
            }
            let us = letting.elapsed().as_micros() as u64;
            crate::land::count(crate::land::stat::LET_GO, us);
            crate::land::count(crate::land::stat::LET_GO_AFTER, us);
            telling = std::time::Instant::now();
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury(last);
            crate::descriptor::host::flip_now();
        }
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]); the bool records
    /// whether a GPU-satisfied wait or cross-queue borrow separated that part
    /// from the one before it (requiring a GPU joint barrier).
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[(usize, bool)]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs).into_iter().chain(early::cut_for(&runs)).min()
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<(usize, bool)> = parts.iter().copied().filter(|&(p, _)| p < cut).collect();
                    let second: Vec<(usize, bool)> = parts.iter().filter(|&&(p, _)| p > cut).map(|&(p, w)| (p - cut, w)).collect();
                    self.execute_parts(lists, order, &first);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        self.send_late(lists, order, parts);
    }

    /// Whether the adapter's shared (NON_LOCAL) aperture is tight, as
    /// `VICTORY_SEGMENT_TIGHT` asks ([`segment_tight`]). A card whose own
    /// memory is oversubscribed spills into that aperture, and submissions
    /// sent ahead then hold command allocators and intermediate allocations
    /// that the title's own allocations need.
    ///
    /// Strictly opt-in: unless the variable names a percent (1..=100) this
    /// returns before the clock is read or the adapter is asked, so an unset
    /// (or `0`) build samples nothing. Armed, the aperture is looked at most
    /// every 100 ms ([`segment_tight::SAMPLE_MS`]); once tight, it stays so
    /// until use falls below `pct - 10` of the budget ([`segment_tight`]'s
    /// hysteresis), and a crossing either way is logged once with the shared
    /// MB and budget. When tight, [`Host::send_late`] trims the idle lists
    /// and preludes and settles the flights in the air, rate-limited by
    /// [`Host::shared_tight_react`].
    fn shared_tight(&self) -> bool {
        let Some(state) = segment_tight::state() else {
            return false;
        };
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        let now = now_ms();
        if !state.due(now) {
            return state.is_tight();
        }
        let Some(vram) = self.video_memory() else {
            return state.is_tight();
        };
        let was = state.is_tight();
        let Some(tight) = state.sample(now, vram) else {
            return state.is_tight();
        };
        if tight != was {
            let line = if tight { state.percent() } else { state.percent().saturating_sub(10) };
            tracing::info!(
                tight,
                shared_mb = vram[3] >> 20,
                shared_budget_mb = vram[2] >> 20,
                threshold_pct = line,
                "shared GPU memory (NON_LOCAL) {} {line}% of budget",
                if tight { "exceeded; trimming idle lists and settling flights" } else { "recovered; resuming ahead flights" }
            );
        }
        tight
    }

    /// Whether the shared-aperture reaction should settle the flights now:
    /// only while [`Host::shared_tight`] is tight, at most once per
    /// [`segment_tight::REACT_MS`] (250 ms) and never twice for one
    /// submission ([`segment_tight::SegmentTight::react`]), so submissions
    /// between drains still build up in the air and the pipeline is not
    /// drained on every one. Off by default, like the rest of the reaction.
    fn shared_tight_react(&self, batch: u64) -> bool {
        let Some(state) = segment_tight::state() else {
            return false;
        };
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        state.react(now_ms(), batch)
    }

    fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[(usize, bool)]) {
        let tight = self.shared_tight();
        if tight {
            crate::list::trim_idle();
            preludes::trim(FINISHED.load(Ordering::Acquire));
        }
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let most = {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += order.len();
            target[sent.queue] = target[sent.queue].max(sent.fence);
            items.push(Late::Run(Flight {
                number: sent.number,
                queue: sent.queue,
                fence: sent.fence,
                touch: sent.touch,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                _flight_guards: sent.flight_guards,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else if tight && self.shared_tight_react(sent.number) {
            // Shared memory tight (`VICTORY_SEGMENT_TIGHT`): settle what is
            // in the air, so the title's next allocations are not held up by
            // command allocators of flights sent ahead. `shared_tight_react`
            // allows this at most every 250 ms and never twice for one
            // submission, so submissions between drains still pipeline.
            // Counted as `WHY_MOST`: what is settled is what is in the air.
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        // (With the send stage its thread does it, after each send; with
        // `VICTORY_LAND_HELPER` the late helper, after each landing.)
        if !send_stage::on() && !land_by_helper() {
            let _landing = crate::timeline::span("landed lists reset and given back");
            LANDS_FOR_SUBMIT.set(true);
            land();
            LANDS_FOR_SUBMIT.set(false);
        }
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        self.execute_owns(&[list])
    }

    /// [`Host::execute_own`] of several lists, in order.
    fn execute_owns(&self, lists: &[&HostList]) -> u64 {
        late_threads();
        OWN_LIST.set(own_needs_no_records());
        let submitted = self.submit(lists, &[], true);
        OWN_LIST.set(false);
        let Some((submitted, sent)) = submitted else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += lists.len();
            target[sent.queue] = target[sent.queue].max(sent.fence);
            items.push(Late::Run(Flight {
                number,
                queue: sent.queue,
                fence: sent.fence,
                touch: sent.touch,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
                _flight_guards: sent.flight_guards,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        // With the send stage: release `submitted` before draining so nothing
        // waits on the submission lock while the copy finishes queuing ahead
        // of DXGI's Present.
        drop(submitted);
        send_stage::drain();
        number
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        // With the send stage: what was handed to it goes to the queue
        // first. Whoever settles goes on to the queue itself, or observes
        // what everything before it did (that thread takes neither the
        // submission lock nor anything a settle's caller holds).
        send_stage::drain();
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let (items, targets) = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.lists = 0;
                (std::mem::take(&mut line.line), line.target)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fences and event are ours, under the
                // submission lock; `targets` are the last values signalled on each queue.
                unsafe {
                    for q in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                        let t = targets[q];
                        if t > 0 && self.fence_of(q).GetCompletedValue() < t {
                            match self.fence_of(q).SetEventOnCompletion(t, self.event) {
                                Ok(()) => {
                                    working(false);
                                    #[cfg(feature = "diagnostics")]
                                    let _card = crate::timeline::card_wait(Some(t));
                                    WaitForSingleObject(self.event, INFINITE);
                                    stood(waiting);
                                    working(true);
                                }
                                Err(e) => tracing::warn!(error = %e, queue = q, "submissions sent ahead not waited for"),
                            }
                        }
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        for detached in &mut flight.lists {
                            detached.release_tables();
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => {
                        let _write_guard = crate::watch::our_write_guard(at, bytes);
                        what.write(at as *mut u8, bytes);
                    }
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
                crate::descriptor::host::flip_now();
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        whole: Option<&[(&std::sync::Arc<crate::shadow::Shadow>, usize, usize)]>,
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)));
                crate::watch::ask_once(ranges);
                stale = match whole {
                    Some(whole) => stale_under_flights_of(whole),
                    None => stale_under_flights(runs),
                };
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    pub(super) fn queue_of(&self, queue: usize) -> &ID3D12CommandQueue {
        if queue == crate::queues::COMPUTE { &self.compute_queue } else { &self.queue }
    }

    pub(super) fn fence_of(&self, queue: usize) -> &ID3D12Fence {
        if queue == crate::queues::COMPUTE { &self.compute_fence } else { &self.fence }
    }

    /// Orders host queue `queue` behind `other(queue)`'s fence up to `value`
    /// via a GPU-side `ID3D12CommandQueue::Wait`, unless already ordered or
    /// already completed on the GPU.
    pub(super) fn order(&self, queue: usize, value: u64, why: usize) -> bool {
        if value == 0 {
            return false;
        }
        let other = crate::queues::other(queue);
        let mut waited = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a plain query of our fence.
        if value <= waited[queue] || unsafe { self.fence_of(other).GetCompletedValue() } >= value {
            return false;
        }
        // SAFETY: our queue and the other queue's fence at a value already
        // queued for signal on `other` (strict DAG guaranteed by monotonic counter).
        if let Err(e) = unsafe { self.queue_of(queue).Wait(self.fence_of(other), value) } {
            fail(format_args!("host queue {queue} could not wait for queue {other} fence {value} ({e})"));
        }
        waited[queue] = value;
        crate::queues::waited(queue, why);
        true
    }

    /// Notes a submission about to execute on host queue `queue`, counting
    /// whether the other queue has unwaited in-flight work (true GPU overlap).
    pub(super) fn note_queue_sent(&self, queue: usize) {
        let other = crate::queues::other(queue);
        let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[queue];
        // SAFETY: a plain query of our fence.
        let done = unsafe { self.fence_of(other).GetCompletedValue() };
        let beside = self.signalled[other].load(Ordering::Acquire) > waited.max(done);
        crate::queues::sent(queue, beside);
    }

    /// Sends a submission's `lists` to the drawing queue (`GRAPHICS`).
    ///
    /// # Safety
    /// As `ExecuteCommandLists`'s: closed lists.
    #[allow(dead_code)]
    unsafe fn send_parts(&self, lists: &[Option<ID3D12CommandList>], cuts: Vec<usize>, value: u64) {
        // SAFETY: the caller's.
        unsafe { self.send_parts_on(crate::queues::GRAPHICS, lists, cuts, value) }
    }

    /// Sends a submission's `lists` to host queue `queue`: each part (from
    /// the places in `cuts`) in a call of its own, or with
    /// [`join_send`] all in one call, a full wait between two parts. `value`:
    /// the host fence's value signalled behind them (the joints' lists are
    /// used again once it is reached).
    ///
    /// # Safety
    /// As `ExecuteCommandLists`'s: closed lists.
    pub(super) unsafe fn send_parts_on(&self, queue: usize, lists: &[Option<ID3D12CommandList>], cuts: Vec<usize>, value: u64) {
        // SAFETY: the caller's.
        unsafe { self.send_parts_as(queue, lists, cuts, value, join_send()) }
    }

    /// [`Host::send_parts_on`], joined in one call or not as `join` says.
    ///
    /// # Safety
    /// As [`Host::send_parts_on`].
    unsafe fn send_parts_as(&self, queue: usize, lists: &[Option<ID3D12CommandList>], cuts: Vec<usize>, value: u64, join: bool) {
        // (The textures on their way to the card first, for a moment at most.)
        crate::texture::ahead::land();
        let target_queue = self.queue_of(queue);
        let cuts: Vec<usize> = cuts.into_iter().filter(|&c| c > 0 && c < lists.len()).collect();
        if join
            && !cuts.is_empty()
            && let Some(joints) = joints::take(self, queue, cuts.len(), value)
        {
            let mut all = Vec::with_capacity(lists.len() + joints.len());
            let mut from = 0;
            for (to, joint) in cuts.iter().zip(joints) {
                all.extend_from_slice(&lists[from..*to]);
                all.push(Some(joint));
                from = *to;
            }
            all.extend_from_slice(&lists[from..]);
            joints::STATS[0].fetch_add(cuts.len() as u64, Ordering::Relaxed);
            // SAFETY: the caller's; the joints are closed lists of ours.
            unsafe { target_queue.ExecuteCommandLists(&all) };
            return;
        }
        let mut from = 0;
        for to in cuts.into_iter().chain([lists.len()]) {
            // SAFETY: the caller's.
            unsafe { target_queue.ExecuteCommandLists(&lists[from..to]) };
            from = to;
        }
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    fn submit<'a>(&'a self, runs: &[&HostList], parts: &[(usize, bool)], late: bool) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        // Any submission carrying a one-shot linear RT capture (e.g. phone photo
        // or selfie) lands synchronously so CPU encoders reading 2 frames later
        // never race ahead of GPU completion.
        let late = late
            && !runs
                .iter()
                .any(|l| l.deferred_read().texture_backs.iter().any(crate::texback::Back::is_packed_linear));
        for list in runs {
            if list.hudless.load(Ordering::Acquire) {
                crate::framegen::submitted_hudless();
            }
            match list.prepared.load(Ordering::Acquire) {
                0 => {}
                id => crate::framegen::submitted_prepare(id),
            }
        }
        // R2 / M4: note this submission's turn on the lane, and stop/join any
        // background submission-time prep before reading or detaching its data.
        for list in runs {
            if let Some((prep, _)) = list.prep() {
                prep.note_turn();
                prep.finish_for_turn();
            }
        }
        // What the heap pass found for these lists, among their steps before
        // anything looks at them ([`coming_at_submit`]).
        for list in runs {
            list.take_given();
            list.take_coming();
        }
        // Buffer views the title wrote into table slots after draws of the
        // frame had read them (`crate::tablewrite`): what they view is
        // brought up to date before the first of these lists, as a draw
        // translated after the write would have had it.
        if let Some(first) = runs.first() {
            first.put_refreshes(0, &crate::tablewrite::due(first));
        }
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let was_working = working(true);
        submitting(1, runs.len());
        // Reuse any `ListFront`s already folded at submission+translated time
        // (R2) of steps that are still the list's: not of one that was given
        // refreshes just now.
        let pre_folded: Vec<Option<ListFront>> = if prep::wanted() && crate::watch::once() {
            runs.iter().map(|list| list.prep().and_then(|(p, _)| p.take_front(list))).collect()
        } else {
            Vec::new()
        };
        let folded_early = pre_folded.iter().any(Option::is_some);
        // The lists folded per copy on the threads beside meanwhile
        // ([`plan_ahead`]): those R2 has no fold of.
        let mut unfolded: Vec<&HostList> = Vec::new();
        if folded_early {
            unfolded.extend(runs.iter().zip(&pre_folded).filter(|(_, front)| front.is_none()).map(|(list, _)| *list));
        }
        // Start folding lists per copy on background threads immediately;
        // `HostList::deferred` is an `RwLock` so `card_steps`/`blocked_by`
        // share read access with zero mutex contention.
        let mut plan = plan_ahead().then(|| Plan::start(if folded_early { &unfolded } else { runs }));
        #[cfg(feature = "diagnostics")]
        let ahead = Split::begin();
        #[cfg(feature = "diagnostics")]
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        stage.next("submit: steps given to the card");
        let (own, card_checked_clean) = if late { self.card_steps_checked(runs) } else { (None, false) };
        #[cfg(feature = "diagnostics")]
        ahead.part(12);
        stage.next("submit: waiting for flights it reads from");
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && !card_checked_clean
            && let Some(why) = late_blocked(runs)
        {
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none()
                        && !card_steps::copied_read(&card_steps::copies(line), runs)
                        && !early::read_elsewhere(line, runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        #[cfg(feature = "diagnostics")]
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        // Renderer port #7 (from renderer patch #4): the round asked for when
        // the title submitted it, if that is known (`crate::port_journal`).
        let heaps_on = crate::port_journal::on();
        let heaps_synced = match crate::port_journal::needed() {
            0 if OWN_LIST.get() => crate::descriptor::SyncedHeaps::none(),
            0 => crate::descriptor::begin_sync_heaps(),
            mark => crate::descriptor::begin_sync_heaps_after(mark),
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let shift = usize::from(own.is_some());
        let waited_parts: Vec<usize> = parts.iter().filter(|&&(_, w)| w).map(|&(n, _)| n + shift).collect();
        let parts: Vec<usize> = parts.iter().map(|&(n, _)| n + shift).collect();
        stage.next("submit: the sweep");
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            // (With the send stage: nothing in the air means every handed
            // submission has run; this waits for the end of its thread's
            // call, if it is still in it.)
            send_stage::drain();
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && sweep_in_air() && flights_young() {
            // What the sweep lets go of was used by no list for at least
            // `IDLE_FRAMES` (4) frames and seconds, and no list holds it;
            // every flight in the air began at most two frames ago, so none
            // can name it. No settle, no moment with the card run dry.
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && sweep_settle_ms().is_some_and(|every| now_ms() > SWEPT.load(Ordering::Relaxed) + every) {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            self.settle(&mut submitted, WHY_SYNC);
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        stage.next("submit: gathering what to ask about");
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        BEGAN_FRAME[(this_submission as usize) % BEGAN_FRAMES].store(crate::frame::current(), Ordering::Relaxed);
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        // Diagnostics: where each list of `lists` starts and what it is, for
        // a timing run to time each on its own (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let mut marks: Vec<(usize, crate::copystat::Timed)> = Vec::with_capacity(2 * runs.len() + 3);
        let mut batch = Batch::default();
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // The lists' folds made beside ([`plan_ahead`] or R2 [`prep`]), our own list's here.
        let mut folded: Option<Vec<ListFront>> = None;
        let mut turn_prep: Option<prep::TurnPrep> = None;
        let mut flight_guards: Vec<crate::shadow::FlightGuard>;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            if folded_early {
                let textures = wide_textures();
                let mut rest = match plan.take() {
                    Some(mut plan) => plan.take(&unfolded),
                    None => unfolded
                        .iter()
                        .map(|list| {
                            let d = list.deferred_read();
                            d.front.to_front(&d.copies, textures)
                        })
                        .collect(),
                }
                .into_iter();
                let mut out = Vec::with_capacity(runs.len());
                out.extend(own.as_ref().map(|own| {
                    let d = own.list().deferred_read();
                    d.front.to_front(&d.copies, textures)
                }));
                out.extend(pre_folded.into_iter().map(|front| front.or_else(|| rest.next()).unwrap_or_default()));
                folded = Some(out);
            } else if let Some(plan) = plan.as_mut() {
                folded = Some(plan.take(runs));
            } else if prep::on() {
                let textures = wide_textures();
                folded = Some(
                    runs.iter()
                        .map(|list| {
                            let d = list.deferred_read();
                            d.front.to_front(&d.copies, textures)
                        })
                        .collect(),
                );
            }
            let whole = folded.as_deref().map(join_whole);
            // Hold every `Shadow` touched by this submission so R2 early-prep
            // workers cannot mutate them while this submission prepares or flies.
            flight_guards = acquire_flight_guards(runs, whole.as_deref());
            #[cfg(feature = "diagnostics")]
            if let (Some(fronts), Some(whole)) = (folded.as_deref(), whole.as_deref()) {
                note_ask_cover(fronts, whole);
            }
            let ranges: Vec<(usize, usize)> = match &whole {
                Some(whole) => {
                    let mut ranges = Vec::with_capacity(whole.len());
                    ranges.extend(whole.iter().filter(|w| w.0.asked_ahead()).map(|w| (w.1, w.2)));
                    ranges
                }
                None => {
                    let mut spans: ByCopy<(usize, usize)> = ByCopy::default();
                    for list in runs {
                        for step in &list.deferred().copies {
                            if let Step::Refresh(shadow, address, len) = step
                                && shadow.asked_ahead()
                            {
                                let span = spans
                                    .entry(std::sync::Arc::as_ptr(shadow) as usize)
                                    .or_insert((*address, *address + *len));
                                *span = (span.0.min(*address), span.1.max(*address + *len));
                            }
                        }
                    }
                    spans.into_values().collect()
                }
            };
            #[cfg(feature = "diagnostics")]
            SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
            stage.next("submit: asking the write watch");
            if let (true, Some(fronts), Some(whole_ref)) = (prep::on(), folded.as_deref(), whole.as_deref()) {
                let air_now = flying_written_snapshot();
                turn_prep = prep::TurnPrep::apply_for_turn(runs, fronts, whole_ref, &air_now);
            }
            if turn_prep.is_none() {
                crate::watch::ask_once(&ranges);
            }
            #[cfg(feature = "diagnostics")]
            split.part(0);
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = match (behind, &whole) {
                (false, _) => Vec::new(),
                (true, Some(whole)) => stale_under_flights_of(whole),
                (true, None) => stale_under_flights(runs),
            };
            if !stale.is_empty() {
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, whole.as_deref(), stale, &ranges);
                settled += settling.elapsed();
                // Flights just landed into title memory: the fills are made
                // on the lane rather than reusing pre-landing copies.
                if let Some(tp) = &mut turn_prep {
                    tp.valid_fills.clear();
                }
            }
        } else {
            flight_guards = acquire_flight_guards(runs, None);
            if behind && !stale_under_flights(runs).is_empty() {
                let settling = std::time::Instant::now();
                self.settle(&mut submitted, WHY_STALE);
                settled += settling.elapsed();
            }
        }
        #[cfg(feature = "diagnostics")]
        split.part(1);
        // What flights in the air may write.
        let air = line().written.clone();
        batch.unlanded = early::Unlanded::begin(&air);

        stage.next("submit: refreshes ahead of writes");
        if refresh_front() {
            let folded = folded.or_else(|| plan.as_mut().map(|plan| plan.take(runs)));
            batch.refresh_front(runs, &parts, folded);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        stage.next("submit: the lists' steps");
        let valid_fills = turn_prep.as_ref().map(|tp| &tp.valid_fills);
        let mut queue_idx = if late && !OWN_LIST.get() {
            crate::queues::for_kind(current_title_queue_kind())
        } else {
            crate::queues::GRAPHICS
        };
        let dual_queues = late && crate::queues::enabled();
        let mut touch = (dual_queues && !OWN_LIST.get()).then(|| {
            let mut textures = Vec::new();
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            for list in runs {
                let states = list.states.lock().unwrap_or_else(|e| e.into_inner());
                for (&key, &(first, last, ref copy)) in states.iter() {
                    let real = copy.state.load(Ordering::Relaxed);
                    let mutated = real != first || first != last || is_write_tex_state(first) || is_write_tex_state(last);
                    textures.push((key, mutated));
                }
                drop(states);
                let twins = list.twins.lock().unwrap_or_else(|e| e.into_inner());
                for u in twins.values() {
                    textures.push((std::sync::Arc::as_ptr(&u.depth) as usize, true));
                    textures.push((std::sync::Arc::as_ptr(&u.twin.colour) as usize, true));
                }
                drop(twins);
                let def = list.deferred_read();
                let mut last_read: (usize, usize, usize) = (0, 0, 0);
                for step in &def.copies {
                    match step {
                        Step::Refresh(shadow, addr, len) => {
                            let entry = (std::sync::Arc::as_ptr(shadow) as usize, *addr, addr.saturating_add(*len));
                            if entry != last_read {
                                last_read = entry;
                                reads.push(entry);
                            }
                        }
                        Step::GpuWrite(shadow, addr, len) => {
                            writes.push((std::sync::Arc::as_ptr(shadow) as usize, *addr, addr.saturating_add(*len)));
                        }
                        _ => {}
                    }
                }
            }
            FlightTouch {
                textures,
                reads,
                writes,
                has_uploads: own.is_some(),
                has_sync: !parts.is_empty() || runs.iter().any(|l| !l.deferred_read().texture_backs.is_empty()),
            }
        });
        let defer_preludes = late && send_stage::on() && preludes::on();
        let mut prelude_plans: Vec<(usize, PreludePlan)> = Vec::new();
        #[cfg_attr(not(feature = "diagnostics"), allow(clippy::unused_enumerate_index))]
        for (_run, list) in runs.iter().enumerate() {
            let uploads = list.run_deferred(&mut batch, &air, valid_fills, |i| own.as_ref().is_some_and(|own| own.takes(list, i)));
            if let Some(t) = touch.as_mut()
                && !uploads.is_empty()
            {
                t.has_uploads = true;
            }
            firsts.push(lists.len());
            #[cfg(feature = "diagnostics")]
            let preluding = std::time::Instant::now();
            if defer_preludes {
                if let Some(plan) = list.plan_prelude(uploads) {
                    #[cfg(feature = "diagnostics")]
                    marks.push((lists.len(), crate::copystat::Timed::Prelude));
                    prelude_plans.push((lists.len(), plan));
                    lists.push(None);
                }
            } else if let Some(prelude) = list.prelude(uploads, this_submission) {
                #[cfg(feature = "diagnostics")]
                marks.push((lists.len(), crate::copystat::Timed::Prelude));
                lists.push(Some(prelude));
            }
            #[cfg(feature = "diagnostics")]
            SPLIT[17].fetch_add(preluding.elapsed().as_nanos() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            marks.push((
                lists.len(),
                match &own {
                    Some(own) if std::ptr::eq(own.list(), *list) => crate::copystat::Timed::Steps,
                    _ => crate::copystat::Timed::Title(_run),
                },
            ));
            lists.push(list.list.cast().ok());
        }
        batch.fill();
        stage.next("submit: the last refreshes");
        batch.flush();
        crate::watch::ask_once_end();
        #[cfg(feature = "diagnostics")]
        if crate::flash::on() {
            crate::flash::submitted(runs);
        }
        #[cfg(feature = "diagnostics")]
        if crate::flashrec::recording() {
            let kind = spans::title_kind();
            crate::flashrec::goes(|| format!("run {this_submission} kind {kind} of {} lists, parts at {parts:?}", runs.len()));
            for list in runs {
                crate::flashrec::list_goes(list.list.as_raw() as usize, || list.said_briefly());
            }
        }
        #[cfg(feature = "diagnostics")]
        split.part(2);
        stage.next("submit: snapshots");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        // The watched reads against title memory: after the snapshots, which
        // tell the bytes the card wrote in ranges shaders may write.
        #[cfg(feature = "diagnostics")]
        crate::watchdraw::submitted(runs);
        #[cfg(feature = "diagnostics")]
        split.part(3);
        stage.next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let picked = crate::picked::declare(runs);
        // (No step of the lists names these copies: from here on nothing is
        // copied into them ahead of a turn, as into those that are named.)
        if prep::wanted() {
            flight_guards.extend(picked.written.iter().chain(&picked.looked).map(|(shadow, ..)| shadow.acquire_flight()));
        }
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = declared_writes(runs);
        let defer_sync = late && send_stage::on();
        // When `card_before` runs synchronously on `GRAPHICS` (send_stage off),
        // order `GRAPHICS` behind any active compute flights first so CPU->GPU
        // shadow uploads never overwrite buffers compute is reading.
        if !defer_sync && dual_queues {
            let latest_compute = line().target[crate::queues::COMPUTE];
            if latest_compute > 0 {
                self.order(crate::queues::GRAPHICS, latest_compute, crate::queues::WHY_SEND);
            }
        }
        let mut card = self.card_before(&declared, &picked, flown, defer_sync);
        let pre_sync = card.as_mut().and_then(|c| c.pre_sync.take());
        // If `card_before` uploaded directly on `GRAPHICS` (send_stage off),
        // signal `GRAPHICS` so subsequent compute submissions wait for it.
        if !defer_sync && dual_queues && card.as_ref().is_some_and(|c| c.sent_as > 0) {
            *submitted += 1;
            let pre_val = *submitted;
            // SAFETY: graphics queue and fence under submission lock.
            if let Err(e) = unsafe { self.queue.Signal(&self.fence, pre_val) } {
                fail(format_args!("sync upload signal on graphics queue failed ({e})"));
            }
            self.signalled[crate::queues::GRAPHICS].store(pre_val, Ordering::Release);
            self.sends_at[crate::queues::GRAPHICS].store(pre_val, Ordering::Release);
        }
        if let Some(t) = touch.as_mut() {
            if pre_sync.is_some() || card.as_ref().is_some_and(|c| c.sent_as > 0) {
                t.has_uploads = true;
            }
            for (shadow, ranges) in &declared {
                let s = std::sync::Arc::as_ptr(shadow) as usize;
                for &(lo, hi) in ranges {
                    t.writes.push((s, lo, hi));
                }
            }
            for (shadow, at, len) in &picked.written {
                t.writes.push((std::sync::Arc::as_ptr(shadow) as usize, *at, at.saturating_add(*len)));
            }
            for (shadow, at, len) in &picked.looked {
                t.reads.push((std::sync::Arc::as_ptr(shadow) as usize, *at, at.saturating_add(*len)));
            }
            t.finalize();
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        let placed_as = card.as_ref().map_or(0, |c| c.sent_as);
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes, placed_as);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            #[cfg(feature = "diagnostics")]
            marks.push((lists.len(), crate::copystat::Timed::Compare));
            lists.push(Some(check));
        }
        #[cfg(feature = "diagnostics")]
        split.part(4);
        stage.next("submit: waiting for the heaps' records");
        // With the send stage a submission sent ahead leaves the wait for
        // its round and the slots that waited for a texture (taken now:
        // those of textures made by later submissions are theirs) to that
        // thread, which does them before its lists go to the queue.
        let to_send = if late && send_stage::on() {
            Some((heaps_synced, crate::descriptor::take_made_late()))
        } else {
            let heaps_began = std::time::Instant::now();
            drop(heaps_synced);
            crate::port_journal::heaps_waited(heaps_began.elapsed().as_nanos() as u64, heaps_on);
            // The slots that waited for a texture's host copy, before the
            // lists that may read them run.
            crate::descriptor::make_waiting();
            None
        };
        #[cfg(feature = "diagnostics")]
        split.part(15);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            marks.iter_mut().for_each(|m| m.0 += 1);
            marks.insert(0, (0, crate::copystat::Timed::Other));
            marks.push((lists.len(), crate::copystat::Timed::Other));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
            prelude_plans.iter_mut().for_each(|(i, _)| *i += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            // Compute cross-queue GPU fence waits before allocating this
            // submission's own fence value(s), guaranteeing every wait target
            // is strictly smaller than our fence value (acyclic DAG).
            // If a compute submission carries `pre_sync` uploads (which execute
            // on `GRAPHICS`), run the submission on `GRAPHICS` directly to avoid
            // a 3-way WDDM cross-queue fence ping-pong with zero overlap.
            if dual_queues && queue_idx == crate::queues::COMPUTE && pre_sync.is_some() {
                queue_idx = crate::queues::GRAPHICS;
            }
            let (mut pre_wait_compute, pre_sync_signal, mut wait_other, mut wait_why) =
                (0u64, 0u64, 0u64, crate::queues::WHY_SHARED);
            if dual_queues {
                let other = crate::queues::other(queue_idx);
                let (other_latest, conflict_fence) = {
                    let line = line();
                    let mut conflict = 0u64;
                    let mut latest = 0u64;
                    for item in &line.line {
                        if let Late::Run(f) = item
                            && f.queue == other
                        {
                            latest = latest.max(f.fence);
                            if let (Some(ours), Some(theirs)) = (touch.as_ref(), f.touch.as_ref())
                                && ours.conflicts(theirs)
                            {
                                conflict = conflict.max(f.fence);
                            }
                        }
                    }
                    (latest, conflict)
                };
                if pre_sync.is_some() {
                    pre_wait_compute = other_latest;
                }
                if OWN_LIST.get() {
                    // Present / upscaler / framegen on GRAPHICS waits for all active COMPUTE work.
                    if other_latest > 0 {
                        wait_other = other_latest;
                        wait_why = crate::queues::WHY_PRESENT;
                    }
                } else {
                    let sends = self.sends_at[other].load(Ordering::Acquire);
                    if sends > wait_other {
                        wait_other = sends;
                        wait_why = crate::queues::WHY_SEND;
                    }
                    if conflict_fence > wait_other {
                        wait_other = conflict_fence;
                        wait_why = crate::queues::WHY_SHARED;
                    }
                    if touch.as_ref().is_some_and(|t| t.has_sync) && other_latest > wait_other {
                        wait_other = other_latest;
                        wait_why = crate::queues::WHY_SETUP;
                    }
                }
            }
            *submitted += 1;
            let this_fence = *submitted;
            if dual_queues
                && touch
                    .as_ref()
                    .is_some_and(|t| t.has_uploads || t.textures.iter().any(|&(_, mutated)| mutated))
            {
                self.sends_at[queue_idx].store(this_fence, Ordering::Release);
            }
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = self.span_lists() {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
                prelude_plans.iter_mut().for_each(|(i, _)| *i += 1);
            }
            let mut cuts: Vec<usize> = waited_parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
            // The compare list goes in its own ExecuteCommandLists call: promoted to
            // COPY_DEST by an earlier list of the same call, a buffer it reads as a
            // root SRV is in an invalid state (debug layer id 538), which removes the
            // device on RDNA 2 (RX 6800 XT) about 15 s into play.
            if let Some(check) = card.as_ref().and_then(|c| c.check.as_ref())
                && let Some(at) = lists.iter().position(|l| l.as_ref() == Some(check))
                && at > 0
                && !cuts.contains(&at)
            {
                cuts.push(at);
                cuts.sort_unstable();
            }
            if gpu_timings::on() {
                for l in runs {
                    l.mark_submitted();
                }
            }
            if let Some((heaps, made)) = to_send {
                // The value is given now, and the flight joins the line
                // when this returns: the next submission sees what it
                // declared. Its lists go to the queue, in this order among
                // the others, on the send stage's thread.
                send_stage::hand(send_stage::Job {
                    queue: queue_idx,
                    pre_wait_compute,
                    pre_sync_signal,
                    wait_other,
                    wait_why,
                    pre_sync,
                    heaps,
                    heaps_on,
                    made,
                    preludes: prelude_plans,
                    lists,
                    cuts,
                    submission: this_submission,
                    value: this_fence,
                    #[cfg(feature = "diagnostics")]
                    stamp,
                });
                #[cfg(feature = "diagnostics")]
                let _ = sending;
                stage.next("submit: noting what is in the air");
            } else {
                if wait_other > 0 {
                    self.order(queue_idx, wait_other, wait_why);
                }
                self.note_queue_sent(queue_idx);
                // SAFETY: closed lists; the fence is ours.
                let signalled = unsafe {
                    self.send_parts_on(queue_idx, &lists, cuts, this_fence);
                    self.queue_of(queue_idx).Signal(self.fence_of(queue_idx), this_fence)
                };
                self.signalled[queue_idx].store(this_fence, Ordering::Release);
                awake::sent(&self.device);
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, this_fence, stamp);
                self.card_sent();
                stage.next("submit: noting what is in the air");
                if let Err(e) = signalled {
                    fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                }
            }
            #[cfg(feature = "diagnostics")]
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().texture_backs.iter().map(crate::texback::Back::range));
            }
            let writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                queue: queue_idx,
                fence: this_fence,
                touch,
                card,
                back,
                own,
                texture_back_ranges,
                writes,
                flight_guards,
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        // (Each list on its own: a run's prelude, which brings its copies up
        // to date, apart from the run's commands; the compare apart from the
        // last run.)
        let groups: Vec<(&[Option<ID3D12CommandList>], crate::copystat::Timed)> = if timing() {
            marks
                .iter()
                .zip(marks.iter().skip(1).map(|m| m.0).chain([lists.len()]))
                .filter(|&(&(a, _), b)| a < b)
                .map(|(&(a, kind), b)| (&lists[a..b], kind))
                .collect()
        } else {
            vec![(&lists[..], crate::copystat::Timed::Other)]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [(&lists[..], ())];
        // (With the send stage nothing is handed meanwhile: the settle at
        // the top drained it, and the submission lock is held since.)
        send_stage::drain();
        submitting(2, runs.len());
        if gpu_timings::on() {
            for l in runs {
                l.mark_submitted();
            }
        }
        for (_i, &(group, _kind)) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                self.card_sent();
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp);
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(*submitted));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            // The list's time from its sending to the card's signal, by what
            // it is, and of a run's the part its noted commands account for.
            #[cfg(feature = "diagnostics")]
            if timing() {
                let wall = started.elapsed().as_micros() as u64;
                let mut noted = 0.0;
                if let crate::copystat::Timed::Title(run) = _kind {
                    // SAFETY: a plain query.
                    let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                    for (ms, op) in runs[run].slowest(frequency, usize::MAX) {
                        crate::copystat::command_took(&op, ms);
                        noted += ms;
                    }
                }
                crate::copystat::list_took(_kind, wall, (noted * 1e3) as u64);
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if let (true, crate::copystat::Timed::Title(i)) = (timing() && started.elapsed() > std::time::Duration::from_millis(50), _kind) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (_i, started);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        crate::descriptor::host::flip_now();
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                let _write_guard = crate::watch::our_write_guard(at, bytes);
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*DRAW_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        drop(flight_guards);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    let Some(line) = stopped_command(history, done, p.BreadcrumbCount) else {
                        plain = p.pNext;
                        continue;
                    };
                    text.push_str(&line);
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        let _closing = crate::timeline::span("closing a host list");
        self.time_tag("list_epilogue");
        self.twins_to_depth();
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        #[cfg(feature = "diagnostics")]
        if crate::flash::on() {
            crate::flash::closing(self);
        }
        self.batches_common();
        self.card_budget_out();
        // The heap pass's refreshes are taken when the list is submitted
        // (`VICTORY_COMING_AT_SUBMIT`, on; `0`: here, as before): waiting
        // here held the translating thread and the lists behind it 10-12 ms
        // a frame (play 2026-11-27 03:29); by the submission the pass has
        // nearly always finished.
        if !coming_at_submit() {
            self.take_coming();
        }
        self.finish_timings();
        #[cfg(feature = "diagnostics")]
        self.rt_close();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    ///
    /// (A list's close leaves them to its submission: [`coming_at_submit`].)
    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, heap: usize, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::sweep(heap, work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The list copies the picture before the title's UI composite.
    pub(crate) fn copies_hudless(&self) {
        self.hudless.store(true, Ordering::Release);
    }

    /// Frame generation's prepare pass `id` is on the list.
    pub(crate) fn prepared(&self, id: u64) {
        self.prepared.store(id, Ordering::Release);
    }

    /// Stable identity of this host list across moves into `Detached` (R2).
    pub(crate) fn id(&self) -> usize {
        self.list.as_raw() as usize
    }

    /// Attaches an R2 `SubmissionPrep` (and this list's cut part index) to this
    /// host list (`queue::behind`).
    pub(crate) fn set_prep(&self, prep: std::sync::Arc<prep::SubmissionPrep>, part: usize) {
        *self.prep.lock().unwrap_or_else(|e| e.into_inner()) = Some((prep, part));
    }

    /// Returns this list's attached R2 `SubmissionPrep` and part index, if any.
    pub(crate) fn prep(&self) -> Option<(std::sync::Arc<prep::SubmissionPrep>, usize)> {
        self.prep.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// A shader of the list picks views of the heap at `heap`, from this
    /// place among its steps on.
    pub(crate) fn picks_from(&self, heap: usize) {
        let at = self.deferred().copies.len();
        self.picks.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert((heap, at));
    }

    /// Where the list picks views of a heap: the refreshes it is given as it
    /// is submitted ([`aside::given`]) are put among its steps, and the pass
    /// it began is nothing apart.
    fn take_given(&self) {
        let Some((heap, at)) = self.picks.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let own = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take();
        let given = aside::given(heap, own.as_ref().map(|own| &own.1));
        self.put_refreshes(at, &given);
    }

    /// Refreshes are put among the steps, at `at`.
    fn put_refreshes(&self, at: usize, found: &[aside::Refresh]) {
        if found.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        let at = at.min(deferred.copies.len());
        let shift = found.len();
        for (idx, _) in &mut deferred.blockers {
            if *idx >= at {
                *idx += shift;
            }
        }
        let before_any_write = deferred.first_gpu_write.is_none_or(|first| at <= first);
        if let Some(first) = &mut deferred.first_gpu_write
            && *first >= at
        {
            *first += shift;
        }
        put_among(&mut deferred.copies, at, found);
        if !deferred.front.dirty {
            if before_any_write {
                for (shadow, from, to) in found {
                    deferred.front.on_refresh_before_write(shadow, *from as usize, (to - from) as usize);
                }
            } else if found
                .iter()
                .all(|(shadow, ..)| !deferred.front.is_written(std::sync::Arc::as_ptr(shadow) as usize))
            {
                for (shadow, from, to) in found {
                    deferred.front.on_refresh(shadow, *from as usize, (to - from) as usize);
                }
            } else {
                deferred.front.dirty = true;
            }
        }
    }

    /// [`HostList::take_coming`] ahead of the list's turn ([`prep`]). Not of
    /// a list that picks views of the heap: what it gets is said at its turn
    /// ([`HostList::take_given`]), where the pass it began is asked for.
    fn take_coming_early(&self) {
        if given_at_the_turn(*self.picks.lock().unwrap_or_else(|e| e.into_inner())) {
            return;
        }
        self.take_coming();
    }

    /// The refreshes that were still to come are put among the steps.
    fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = coming.wait();
        self.put_refreshes(at, &found);
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    /// Like [`HostList::reset`], used when returning a completed list to the
    /// idle pool immediately after its GPU fence finishes: defers dropping
    /// `deferred.kept` COM references via [`retire`] when [`bury_lag`] is set.
    pub(crate) fn reset_for_pool(&self) {
        if bury_lag() > 0 {
            let kept = std::mem::take(&mut self.deferred().kept);
            if !kept.is_empty() {
                retire(kept);
            }
        }
        self.reset();
    }

    pub(crate) fn reset(&self) {
        self.harvest_timings();
        #[cfg(feature = "diagnostics")]
        if crate::flash::on() {
            crate::flash::ran(self);
        }
        #[cfg(feature = "diagnostics")]
        crate::flashrec::reset(self.list.as_raw() as usize);
        #[cfg(feature = "diagnostics")]
        self.rt_ran();
        self.changed_buffers();
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        self.hudless.store(false, Ordering::Release);
        self.prepared.store(0, Ordering::Release);
        if let Some((prep, _)) = self.prep.lock().unwrap_or_else(|e| e.into_inner()).take() {
            prep.finish_for_turn();
        }
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        *self.picks.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.deferred().clear_for_reuse();
        self.use_id.store(next_epoch(), Ordering::Relaxed);
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.has_writing_twins.store(false, Ordering::Relaxed);
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            let left = std::mem::take(&mut args.1);
            let buffers = std::mem::take(&mut args.0);
            drop(args);
            if left == 0 {
                give_batch_buffers(buffers);
            }
        }
        // SAFETY: the list is not executing.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// Something changed in this list that bringing a draw's textures up to
    /// date depends on: a texture's state or a twin.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// Something changed in this list that bringing BOTH buffers and textures
    /// up to date depends on: list reset or a step writing title memory.
    pub(crate) fn changed_buffers(&self) {
        let e = next_epoch();
        self.buffer_epoch.store(e, Ordering::Relaxed);
        self.epoch.store(e, Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// See [`HostList::changed_buffers`].
    pub(crate) fn buffer_epoch(&self) -> u64 {
        self.buffer_epoch.load(Ordering::Relaxed)
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        // The copy looked at under the resource's lock: a new reference is
        // taken only when the list's states do not hold it yet (a draw's
        // textures were each taken and let go again by every translating
        // thread, one count shared by all of them).
        // (`VICTORY_TRANSITION_LOOK`, on; `0`: a reference taken each time.)
        if crate::toggled!("VICTORY_TRANSITION_LOOK") {
            let (at, texture, flags) = crate::resource::host_copy_with(resource, |copy| {
                // SAFETY: as in `crate::resource::host_resource`; used only
                // where the list's states hold this copy (below).
                let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
                (std::sync::Arc::as_ptr(copy) as usize, texture, copy.flags())
            })?;
            let legal = legal_for(flags, wanted);
            let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
            // Held there under the same address: the same copy, alive.
            if let Some(held) = states.get_mut(&at) {
                let before = std::mem::replace(&mut held.1, legal);
                if before != legal {
                    self.changed_something();
                }
                return (before != legal).then_some((texture, before));
            }
        }
        self.transition_held(resource, wanted)
    }

    /// [`HostList::transition`] with a reference to the copy taken, for the
    /// list's states to hold.
    fn transition_held(&self, resource: crate::object::This, wanted: u32) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                // First use of this texture in this list emits no barrier and
                // changes no previously-recorded texture's state or buffer.
                v.insert((wanted, wanted, copy));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                }
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.barriers(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => {
                u.writing = true;
                self.has_writing_twins.store(true, Ordering::Release);
            }
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        // The depth plane's twin is drawn into the plane before this use
        // reads it ([`plane_now`]): the pass sets a pipeline and a target of
        // ours, and the title's are set again before its next draw
        // ([`HostList::take_title_state_lost`]). Without the switch this use
        // saw the plane as it was, a frame behind (once a frame in every run:
        // the tiled lighting's class depth), and the pass ran when the list
        // closed (`twins_to_depth`). Counted.
        let plane_now = copy && !colour && twin.plane.is_some() && plane_now();
        if copy && !colour && twin.plane.is_some() && !plane_now {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
            if plane_now {
                self.pass_plane(&depth, &twin);
                self.title_state_lost.store(true, Ordering::Release);
                PLANES_NOW.fetch_add(1, Ordering::Relaxed);
            }
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Whether a pass of ours set its own pipeline and targets since the
    /// title's were last set again ([`HostList::twin_use`]); cleared.
    pub(crate) fn take_title_state_lost(&self) -> bool {
        self.title_state_lost.swap(false, Ordering::AcqRel)
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. A list
    /// that records the title's commands afterwards sets the title's state
    /// again first ([`HostList::take_title_state_lost`]).
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw, dispatch, copy, resolve, or clear writes title texture
    /// `resource`: if it is of a kind copied back ([`crate::texback`]), the
    /// list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        if !deferred.back_wanted.iter().any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Records a GPU readback from a live target texture `tex` into title
    /// memory `[dst, dst + len)` at the current point in the command list
    /// (for `CopyMemoryToMemoryX` copying a GPU-rendered texture into CPU RAM).
    pub(crate) fn texture_copy_to_memory(
        &self,
        tex: crate::object::This,
        copy: std::sync::Arc<crate::resource::HostTexture>,
        layout: victory_formats::texture::Layout,
        is_rt: bool,
        dst: usize,
        len: usize,
    ) -> bool {
        const COPY_SOURCE: u32 = 0x800;
        self.twin_use(tex, false, false);
        if crate::texture::title_written(&copy.texture) {
            crate::texture::upload(self, tex, &copy.texture);
        }
        let Some(target) = crate::texback::Target::new_to(copy, layout, is_rt, dst, len) else {
            return false;
        };
        self.settle(&target.copy, COPY_SOURCE);
        let Some(back) = crate::texback::record(&self.list, target) else {
            return false;
        };
        self.deferred().texture_backs.push(back);
        true
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        if !self.has_writing_twins.swap(false, Ordering::AcqRel) {
            return;
        }
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
            self.changed_something();
        }
    }

    /// Plans the prelude work for this list (updating shared texture and twin
    /// state atomics strictly in submission order on the submitting thread).
    /// Returns `None` if no transitions, twin syncs, or uploads are needed.
    fn plan_prelude(&self, uploads: Vec<(crate::texture::PreludeUpload, bool)>) -> Option<PreludePlan> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut aliasing = Vec::new();
        if crate::pool::take_alias_flush() {
            aliasing.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                        pResourceBefore: std::mem::ManuallyDrop::new(None),
                        pResourceAfter: std::mem::ManuallyDrop::new(None),
                    }),
                },
            });
        }
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying: ByCopy<u32> = ByCopy::default();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        for (upload, first_upload) in &uploads {
            let copy = &upload.copy;
            let key = std::sync::Arc::as_ptr(copy) as usize;
            // A texture cut from a block may lie where another did: what the card
            // holds of that one is done with before the first upload into this one.
            if *first_upload && crate::pool::is_pooled(&copy.texture) {
                aliasing.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            // SAFETY: a borrowed pointer the barrier never releases.
                            pResourceAfter: unsafe { std::mem::transmute_copy(&copy.texture) },
                        }),
                    },
                });
            }
            let real = copying.get(&key).copied().unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
            if real != COPY_DEST {
                to_copy.push(transition(
                    &copy.texture,
                    host_state(real),
                    host_state(COPY_DEST),
                ));
                copying.insert(key, COPY_DEST);
                if !states.contains_key(&key) {
                    barriers.push(transition(
                        &copy.texture,
                        host_state(COPY_DEST),
                        host_state(real),
                    ));
                }
            } else {
                copying.insert(key, COPY_DEST);
            }
        }
        // Levels a host copy takes on the card from the one it replaced
        // (`VICTORY_KEEP_LEVELS`): that one is read in the copy source state,
        // as the twins' sources are, if nothing here writes it; the list
        // holds it until it has run.
        let planned_uploads: Vec<(crate::texture::PreludeUpload, Option<crate::texture::CardCopy>)> = uploads
            .into_iter()
            .map(|(upload, _)| {
                let card = upload.card(|old| {
                    let key = std::ptr::from_ref(old) as usize;
                    copying.get(&key).is_none_or(|&state| state == COPY_SOURCE)
                });
                (upload, card)
            })
            .collect();
        for (_, card) in &planned_uploads {
            let Some(card) = card else {
                continue;
            };
            let old = &card.old;
            let key = std::sync::Arc::as_ptr(old) as usize;
            if copying.get(&key) == Some(&COPY_SOURCE) {
                continue;
            }
            let real = old.state.load(Ordering::Relaxed);
            copying.insert(key, COPY_SOURCE);
            if real != COPY_SOURCE {
                to_copy.push(transition(&old.texture, host_state(real), host_state(COPY_SOURCE)));
                if !states.contains_key(&key) {
                    barriers.push(transition(&old.texture, host_state(COPY_SOURCE), host_state(real)));
                }
            }
            self.keep(&old.texture);
        }
        let has_copying = !copying.is_empty();
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = if has_copying {
                copying.get(key).copied().unwrap_or(real)
            } else {
                real
            };
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        if aliasing.is_empty() && barriers.is_empty() && syncs.is_empty() && planned_uploads.is_empty() {
            return None;
        }
        Some(PreludePlan {
            aliasing,
            to_copy,
            syncs,
            uploads: planned_uploads,
            barriers,
        })
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. For
    /// title-written textures refreshed on this submission (`uploads`), it
    /// records `CopyTextureRegion` right before the list runs.
    /// `submission`: the number of the submission it runs in ([`preludes`]
    /// takes its allocator and list again once that has finished).
    fn prelude(&self, uploads: Vec<(crate::texture::PreludeUpload, bool)>, submission: u64) -> Option<ID3D12CommandList> {
        let plan = self.plan_prelude(uploads)?;
        // From the pool shared by every list (`VICTORY_PRELUDE_POOL`): open
        // already; else the list's own, reset here.
        let pooled = preludes::on().then(|| {
            let taken = host()
                .ok_or_else(windows::core::Error::empty)
                .and_then(|h| preludes::take(&h.device, submission, FINISHED.load(Ordering::Acquire)));
            match taken {
                Ok(pair) => pair,
                Err(e) => fail(format_args!("no host list for a state prelude ({e})")),
            }
        });
        let (allocator, list) = match &pooled {
            Some((allocator, list)) => (allocator, list),
            None => {
                let Some((allocator, list)) = self
                    .prelude
                    .get_or_init(|| {
                        let made = host().and_then(|h| h.make_prelude());
                        if made.is_some() {
                            self._alive.has_prelude();
                        }
                        made
                    })
                    .as_ref()
                else {
                    fail(format_args!("no host list for a state prelude"));
                };
                (allocator, list)
            }
        };
        // SAFETY: the prelude is not executing (every submission is waited
        // for; a pooled one's submission finished); the textures are live.
        let recorded = unsafe {
            (if pooled.is_some() { Ok(()) } else { allocator.Reset().and_then(|()| list.Reset(allocator, None)) }).and_then(|()| {
                plan.record_into(list, &mut |r| self.keep(r));
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        if pooled.is_some() {
            preludes::recorded(submission, list.clone());
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            let steps = deferred.copies.len();
            deferred.programs.bind(steps, pso.as_raw() as usize, name);
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    fn list_timer(&self) -> Option<&gpu_timings::ListTimer> {
        if !gpu_timings::on() {
            return None;
        }
        self.timings
            .get_or_init(|| gpu_timings::ListTimer::new(&host()?.device))
            .as_ref()
    }

    /// Marks the active pipeline for release GPU timestamp profiling (`VICTORY_GPU_TIMINGS=1`).
    #[inline]
    pub(crate) fn time_pipeline(&self, name: &str) {
        if let Some(timer) = self.list_timer() {
            timer.mark(&self.list, name);
        }
    }

    /// Marks a non-pipeline GPU phase tag (`indirect_clamp`, `list_epilogue`).
    #[inline]
    pub(crate) fn time_tag(&self, tag: &str) {
        if let Some(timer) = self.list_timer() {
            timer.mark(&self.list, tag);
        }
    }

    fn finish_timings(&self) {
        if let Some(Some(timer)) = self.timings.get() {
            timer.finish(&self.list);
        }
    }

    fn mark_submitted(&self) {
        if let Some(Some(timer)) = self.timings.get() {
            timer.mark_submitted();
        }
    }

    fn harvest_timings(&self) {
        if let Some(Some(timer)) = self.timings.get()
            && let Some(h) = host()
        {
            timer.harvest(h.timestamp_frequency());
        }
    }

    /// For the frame recording: the list, the programs it binds and its
    /// bottom-of-pipe writes.
    #[cfg(feature = "diagnostics")]
    fn said_briefly(&self) -> String {
        let deferred = self.deferred();
        let writes: Vec<String> = deferred.writes.iter().map(|(at, what, _)| format!("{at:#x}={what:?}")).collect();
        let refreshes = deferred.copies.iter().filter(|s| matches!(s, Step::Refresh(..))).count();
        format!(
            "{:#x} steps {} refreshes {refreshes} programs {} writes [{}]",
            self.list.as_raw() as usize,
            deferred.copies.len(),
            deferred.programs.said(),
            writes.join(" ")
        )
    }

    /// The program bound now, for the log (where the list notes them,
    /// [`early::Programs`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn program_now(&self) -> Option<String> {
        let deferred = self.deferred();
        deferred.programs.last()
    }

    fn deferred(&self) -> std::sync::RwLockWriteGuard<'_, Deferred> {
        self.deferred.write().unwrap_or_else(|e| e.into_inner())
    }

    fn deferred_read(&self) -> std::sync::RwLockReadGuard<'_, Deferred> {
        self.deferred.read().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                if let Some((_, Blocker::Copy { len: bn, .. })) = deferred.blockers.last_mut() {
                    *bn += len;
                }
                deferred.placed.written(dst as usize, len);
                return;
            }
        }
        let idx = deferred.copies.len();
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.blockers.push((idx, Blocker::Copy { dst: dst as usize, src: src as usize, len }));
        deferred.has_copy_or_run = true;
        deferred.placed.written(dst as usize, len);
        deferred.title_written();
        self.changed_buffers();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.push_fill(dst, src, len, None);
    }

    /// A fill among the list's steps, out of the source of a copy at its
    /// place in the list ahead of it if that put all its bytes
    /// ([`place::Sources`]).
    fn push_fill(&self, dst: *mut u8, src: *const u8, len: usize, to: Option<card_steps::FillTo>) {
        let mut deferred = self.deferred();
        let mut src = src as usize;
        if let Some((from, through)) = deferred.placed.of(src, len) {
            src = from;
            let copy = deferred.copies.iter_mut().rev().find_map(|step| match step {
                Step::Placed(p) if p.dst == through => Some(p),
                _ => None,
            });
            if let Some(copy) = copy {
                copy.through = true;
            }
        }
        let idx = deferred.copies.len();
        let has_to = to.is_some();
        deferred.copies.push(Step::Fill(dst as usize, src, len, to));
        deferred.blockers.push((idx, Blocker::Fill { src, len, to: has_to }));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    pub(crate) fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, slot: (usize, u32)) {
        self.push_fill(dst, src, len, Some(card_steps::FillTo::Slot(slot.0, slot.1)));
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.push_fill(dst, src, len, to);
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        let slot = ((key.0.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ key.1.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ key.2)
            >> 59)
            & 31;
        if deferred.recent_refreshes[slot] == key {
            return;
        }
        deferred.recent_refreshes[slot] = key;
        if deferred.refreshed.insert(key) {
            deferred.front.on_refresh(shadow, address, len);
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.gpu_written.insert(key) || !declare_once() {
            let idx = deferred.copies.len();
            if deferred.first_gpu_write.is_none() {
                deferred.first_gpu_write = Some(idx);
            }
            deferred.front.on_gpu_write(key.0);
            deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
        }
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ReadBack, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset (and returned to [`LIST_UPLOAD_SPARE`] on reuse).
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it. Only
        // this list (sent after it is made) names it: no wait for its mapping
        // (each streamed texture copy waited for one).
        let shared = card_steps::stage() > 1;
        let (buffer, data, alloc, pooled) = take_list_upload(host, size, shared)?;
        name(&buffer, || format!("list upload {size:#x}"));
        if pooled {
            self.deferred().hold_pooled_upload(buffer.clone(), data, alloc, shared);
        } else {
            self.deferred().hold_upload(buffer.clone(), alloc);
        }
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        Some((unsafe { buffer.GetGPUVirtualAddress() } + at, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + at;
        Some((buffer, gpu, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((buffer, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, buffer) = (s.chunks[s.current].0.data, s.chunks[s.current].0.buffer.clone());
        let at = s.used;
        s.used += len;
        Some((buffer, at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    ///
    /// When [`crate::indirect::budget_enabled`] is false (release default),
    /// indirect clamp shaders compile with `CHECK_BUDGET=0` and never read or
    /// write the budget UAV, so this returns a valid card-local UAV address
    /// without allocating a mapped readback buffer, zeroing via
    /// `WriteBufferImmediate`, pushing a host blocker, or draining on close.
    pub(crate) fn budget(&self) -> Option<u64> {
        if !crate::indirect::budget_enabled() {
            if let Some(card) = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref() {
                // SAFETY: a live buffer (never read/written while CHECK_BUDGET=0).
                return Some(unsafe { card.GetGPUVirtualAddress() });
            }
            let (buffer, _) = self
                .budget
                .get_or_init(|| {
                    let (b, d) = host()?.later_shared_buffer(256)?;
                    Some((b, d as usize))
                })
                .as_ref()?;
            // SAFETY: a live buffer.
            return Some(unsafe { buffer.GetGPUVirtualAddress() });
        }
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                // (Named only by this list from now on: no wait for its
                // mapping.)
                let (b, d) = host()?.later_shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            });
            let idx = deferred.copies.len();
            deferred.copies.push(Step::Host(notes, (0, 0)));
            deferred.blockers.push((idx, Blocker::Host));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// What the clamps of this recording noted in the budget's mapped words,
    /// once the list has run: the work charged (0 with the card's copy,
    /// which keeps it), the largest mesh group count asked for, the mesh
    /// groups asked in all, the records refused and the largest cost asked
    /// for. `None` if nothing was clamped (`crate::flash`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn budget_notes(&self) -> Option<[u32; 5]> {
        if !self.deferred().budget_zeroed {
            return None;
        }
        let &(_, at) = self.budget.get()?.as_ref()?;
        // SAFETY: the list's own mapped words; the list has run.
        Some(std::array::from_fn(|k| unsafe { (at as *const u32).add(k).read_volatile() }))
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        // 256 bytes per list: placed together (`crate::card_pool`).
        let host = host()?;
        let buffer = crate::card_pool::buffer(&host.device, 256).or_else(|| host.later_uav_buffer(256))?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.barriers(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.barriers(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    /// Skipped when [`crate::indirect::budget_enabled`] is false (release
    /// default) so lists close without an end-of-list UAV drain or readback copy.
    fn card_budget_out(&self) {
        if !crate::indirect::budget_enabled() || !self.deferred().budget_zeroed {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.barriers(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, 4, card, 4, 16);
            self.list.barriers(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let host = host()?;
        let buffer = crate::card_pool::buffer(&host.device, alloc).or_else(|| host.uav_buffer(alloc))?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    /// `jobs`: the most records of a batch (the same in every call of a
    /// run: the pool's buffers are all of one size).
    pub(crate) fn batch_place(&self, jobs: u32) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::SLOT;
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, slot, first) = batch_slot(args.1, BATCHES);
        while args.0.len() <= buffer {
            let size = u64::from(BATCHES * jobs * SLOT);
            let made = take_batch_buffer(size)?;
            args.0.push(made);
        }
        args.1 += 1;
        // (Each buffer's first batch finds it as the recording before left
        // it: `batches_common`.)
        let state = if first { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT };
        Some((args.0[buffer].clone(), slot * jobs * SLOT, state))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let total = std::mem::take(&mut args.1);
        let used = batch_buffers_used(total, BATCHES);
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { self.list.barriers(&barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.barriers(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Unique identifier for this host list's current recording (changes on
    /// every [`HostList::reset`]).
    #[inline]
    pub(crate) fn use_id(&self) -> u64 {
        self.use_id.load(Ordering::Relaxed)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    pub(crate) fn alias_source_changed(
        &self,
        view: &ID3D12Resource,
        source: &ID3D12Resource,
    ) -> bool {
        let view = view.as_raw() as usize;
        let source = source.as_raw() as usize;
        self.deferred().texture_aliases.insert(view, source) != Some(source)
    }

    /// Runs `work` when the list is submitted, in order with its copies,
    /// for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        let idx = deferred.copies.len();
        deferred.copies.push(Step::Host(Box::new(work), (0, 0)));
        deferred.blockers.push((idx, Blocker::Host));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        let idx = deferred.copies.len();
        deferred.copies.push(Step::Host(Box::new(work), (from, from + len)));
        if len > 0 {
            deferred.blockers.push((idx, Blocker::HostRead { from, to: from + len }));
        }
    }

    /// A copy or resolve this list records writes subresource `sub` (`None`:
    /// every one) of title texture `resource` on the host. Its host copy
    /// learns it at once, for the uploads asked for from here on
    /// (`crate::texture::upload_from`), and once more when this list is
    /// submitted, for the uploads of the lists submitted after it
    /// (`crate::texture::PreludeUpload::finish_refresh`). The list holds the
    /// host copy until it is reset, as it does every texture it names.
    pub(crate) fn note_gpu_written(&self, resource: crate::object::This, sub: Option<u32>) {
        if !crate::texture::keep_gpu_written() {
            return;
        }
        let Some(copy) = crate::resource::made_copy(resource) else {
            return;
        };
        let written = copy.gpu_written.record(sub);
        if written == 0 {
            return;
        }
        let mut deferred = self.deferred();
        match deferred.copied_into.last_mut() {
            // (A bake copies level after level into one texture.)
            Some((last, mask)) if std::sync::Arc::ptr_eq(last, &copy) => *mask |= written,
            _ => deferred.copied_into.push((copy, written)),
        }
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted and records its upload on the prelude if changed, keeping
    /// both staging and host texture alive until the list is reset.
    pub(crate) fn defer_texture(&self, upload: crate::texture::PreludeUpload) {
        let (at, len) = upload.staging.memory();
        let mut deferred = self.deferred();
        let idx = deferred.copies.len();
        deferred.front.on_texture(&upload.staging);
        deferred.copies.push(Step::Texture(upload));
        deferred.blockers.push((idx, Blocker::Texture { at, len }));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]). Returns the textures whose host copies must be
    /// uploaded on this list's prelude, paired with whether it is their first
    /// upload.
    fn run_deferred(
        &self,
        batch: &mut Batch,
        air: &[(usize, usize)],
        valid_fills: Option<&std::collections::HashSet<(usize, usize)>>,
        taken: impl Fn(usize) -> bool,
    ) -> Vec<(crate::texture::PreludeUpload, bool)> {
        self.take_coming();
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        let mut textures: Vec<crate::texture::PreludeUpload> = Vec::new();
        // ([`SPLIT`] 19-21: the going through the steps, what is timed
        // apart from it, how many.)
        #[cfg(feature = "diagnostics")]
        let (walk, mut heavy, mut walked) = (std::time::Instant::now(), std::time::Duration::ZERO, 0u64);
        let deferred = self.deferred();
        let skip_refreshes = batch.front
            && !batch.title_wrote_since_turn
            && !batch.gpu_wrote_since_turn
            && batch.unlanded.is_empty()
            && !deferred.has_copy_or_run
            && !deferred.has_placed
            && deferred.first_gpu_write.is_none();
        let mut blocker_pos = 0usize;
        let mut full_pos = 0usize;
        loop {
            let (i, step) = if skip_refreshes {
                let Some(&(idx, _)) = deferred.blockers.get(blocker_pos) else {
                    break;
                };
                blocker_pos += 1;
                (idx, &deferred.copies[idx])
            } else {
                let Some(step) = deferred.copies.get(full_pos) else {
                    break;
                };
                let idx = full_pos;
                full_pos += 1;
                (idx, step)
            };
            #[cfg(feature = "diagnostics")]
            {
                walked += 1;
            }
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            batch.unlanded.read(step, &deferred.programs, i);
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    if !batch.due.is_empty() {
                        batch.refresh_textures();
                    }
                    batch.title_written_range(dst, len);
                    crate::port::copied(dst, src, len);
                    // Renderer port #7: into a heap's records, the rounds
                    // asked earlier did not see it.
                    if crate::descriptor::in_shader_heap(dst, len) {
                        // (With the send stage: not before the round
                        // handed with the submission before has read them.)
                        send_stage::before_heap_write();
                        crate::port_journal::prep_wrote();
                    }
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    crate::port::filled(src, len);
                    if !batch.title_wrote_since_turn
                        && valid_fills.is_some_and(|vf| vf.contains(&(self.id(), i)))
                        && !touches(air, src, src + len)
                    {
                        prep::stat_add(prep::S_FILLS_SKIPPED, 1);
                        continue;
                    }
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = std::time::Instant::now();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len)
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    if crate::descriptor::in_shader_heap(p.dst, p.len) {
                        send_stage::before_heap_write();
                        crate::port_journal::prep_wrote();
                    }
                    let free = !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    batch.fill();
                    if free {
                        if !batch.due.is_empty() {
                            batch.refresh_textures();
                        }
                        batch.title_written_range(p.dst, p.len);
                    }
                    if let Some(bytes) = p.prepare(free) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    batch.unlanded.placed(p, free, &deferred.programs, i);
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    batch.unlanded.refreshed(shadow, *address, *len, &deferred.programs, i);
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Host(work, _) => {
                    #[cfg(feature = "diagnostics")]
                    let arm = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                        heavy += arm.elapsed();
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    batch.gpu_wrote_since_turn = true;
                    #[cfg(feature = "diagnostics")]
                    let arm = std::time::Instant::now();
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    if !early::of_a_copy(&deferred.copies, i) {
                        batch.unlanded.written(shadow, *address, *len, &deferred.programs, i);
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                        heavy += arm.elapsed();
                    }
                    continue;
                }
                Step::Texture(upload) => {
                    if batch.texture_due(&upload.staging) {
                        batch.due.push(upload.staging.clone());
                    }
                    textures.push(upload.clone());
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        drop(deferred);
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
            SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
            let own = walk.elapsed().saturating_sub(us).saturating_sub(heavy);
            SPLIT[19].fetch_add(own.as_nanos() as u64, Ordering::Relaxed);
            SPLIT[20].fetch_add(heavy.as_nanos() as u64, Ordering::Relaxed);
            SPLIT[21].fetch_add(walked, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        let finishing = std::time::Instant::now();
        // Finish refreshing any textures not already refreshed in `refresh_front`
        // (or invalidated by a title write), then claim the ones whose staging
        // buffer changed so `self.prelude` uploads them on this exact submission.
        batch.refresh_textures();
        let mut uploads = Vec::new();
        for mut upload in textures {
            if let Some(first_upload) = upload.finish_refresh() {
                uploads.push((upload, first_upload));
            }
        }
        // What this list's copies and resolves write is written for the lists
        // submitted after it: their uploads leave those levels out. Told only
        // now: this list's own uploads, decided above, run on its prelude,
        // before its copies.
        for (copy, written) in &self.deferred().copied_into {
            copy.gpu_written.submit(*written);
        }
        #[cfg(feature = "diagnostics")]
        SPLIT[18].fetch_add(finishing.elapsed().as_nanos() as u64, Ordering::Relaxed);
        uploads
    }
}

/// The numbers of [`HostList::epoch`].
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

mod refresh;
pub(crate) use refresh::*;

mod present;
pub(crate) use present::*;

/// The one-time startup line about [`Host::mapped_card_memory`]: what can be
/// fast when the card's memory is mapped by the CPU, or what is off without
/// it, and whether the line is a warning. `None` when `on` is false
/// (`VICTORY_REBAR_WARN=0`).
fn upload_heap_line(supported: bool, on: bool) -> Option<(&'static str, bool)> {
    match (supported, on) {
        (_, false) => None,
        (true, true) => Some((
            "the card's memory is mapped by the CPU (GPU upload heaps: Resizable BAR on): ReBAR \
             mapped windows (VICTORY_WINDOWS_BAR_MB) and submission uploads through card memory \
             (VICTORY_SEND_BAR=1) are available",
            false,
        )),
        (false, true) => Some((
            "the card's memory is not mapped by the CPU: GPU upload heaps are unavailable (they \
             need Resizable BAR on in the BIOS/UEFI, Windows 11 24H2 (build 26100) or newer, and \
             a driver that offers them), so ReBAR mapped windows (VICTORY_WINDOWS_BAR_MB, part of \
             the launcher's Extra GPU optimizations) and submission uploads through card memory \
             (VICTORY_SEND_BAR=1) are off, and windows and uploads go through card buffers and the \
             upload heap as before",
            true,
        )),
    }
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let [own, shared] = self.sample_video_memory();
        let (own, shared) = (own?, shared?);
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Sample the local and non-local segments independently for the panel.
    fn sample_video_memory(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
        let groups = self.query_video_memory_groups();
        let [Some(own), Some(shared)] = groups else { return groups };
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
            // What other programs hold of the card now, said by the
            // sampler's thread once it has looked (`crate::others`).
            crate::others::nudge();
        }
        groups
    }

    fn query_video_memory_groups(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
        [DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL].map(|segment| {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: DXGI writes the result to the live structure.
            unsafe { self.adapter.as_ref()?.QueryVideoMemoryInfo(0, segment, &mut info) }.ok()?;
            Some(info)
        })
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let [own, shared] = self.query_video_memory_groups();
        let (own, shared) = (own?, shared?);
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    #[track_caller]
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.shared_buffer_for(size, false, std::panic::Location::caller())
    }

    /// [`Host::shared_buffer`] that only lists recorded after it is made
    /// name (an upload of a list being recorded): resident when made, and its
    /// mapping into the card's address space is waited for by the system
    /// before any list sent later runs, so nothing is waited for here
    /// ([`wait_resident`] is for memory a slot can show to lists in flight).
    #[track_caller]
    pub(crate) fn later_shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.shared_buffer_for(size, true, std::panic::Location::caller())
    }

    fn shared_buffer_for(
        &self,
        size: u64,
        later: bool,
        caller: &'static std::panic::Location<'static>,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    if later { D3D12_HEAP_FLAG_NONE } else { not_resident() },
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    if !later {
                        resident(&self.device, b)?;
                        mapped_at(&self.device, caller)?;
                    }
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a shared buffer".into());
        }
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::ledger::note(b, crate::ledger::slot_at("shared buffers", caller, false), crate::ledger::buffer_bytes(size), || {
                format!("a shared buffer of {} MB", size >> 20)
            });
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, a Windows 11 24H2 or
    /// newer runtime, and a driver that offers them); asked at startup, and
    /// logged once ([`upload_heap_line`]). `VICTORY_REBAR_WARN=0`: no line.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let asked = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = asked && options.GPUUploadHeapSupported.as_bool();
            let on = crate::toggled!("VICTORY_REBAR_WARN");
            if let Some((note, warning)) = upload_heap_line(supported, on) {
                if warning {
                    tracing::warn!(supported, "{note}");
                } else {
                    tracing::info!(supported, "{note}");
                }
            }
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    #[track_caller]
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        let caller = std::panic::Location::caller();
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident(&self.device, b)?;
                    mapped_at(&self.device, caller)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::ledger::note(b, crate::ledger::slot_at("mapped card buffers", caller, true), crate::ledger::buffer_bytes(size), || {
                format!("a mapped card buffer of {} MB", size >> 20)
            });
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    #[track_caller]
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        self.uav_buffer_for(size, false, std::panic::Location::caller())
    }

    /// [`Host::uav_buffer`] that only lists recorded after it is made name
    /// (a list's own budgets and batches): nothing is waited for
    /// ([`Host::later_shared_buffer`]).
    #[track_caller]
    pub(crate) fn later_uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        self.uav_buffer_for(size, true, std::panic::Location::caller())
    }

    fn uav_buffer_for(&self, size: u64, later: bool, caller: &'static std::panic::Location<'static>) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                if later { D3D12_HEAP_FLAG_NONE } else { not_resident() },
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
        }
        let made = if later {
            made
        } else {
            made.and_then(|()| buffer.as_ref().map_or(Ok(()), |b| resident(&self.device, b))).and_then(|()| mapped_at(&self.device, caller))
        };
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::ledger::note(b, crate::ledger::slot_at("card buffers", caller, true), crate::ledger::buffer_bytes(size), || {
                format!("a card buffer of {} MB", size >> 20)
            });
        }
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }

    /// Creates a reserved (tiled) raw-UAV buffer of `size` bytes (multiple of
    /// 64 KiB) whose tiles are backed incrementally via [`Host::map_buffer_tiles`].
    pub(crate) fn reserved_uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: plain feature query on a live device.
        let ok = unsafe {
            self.device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut opts).cast(), std::mem::size_of_val(&opts) as u32)
                .is_ok()
        };
        if !ok || opts.TiledResourcesTier == D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 65536,
            Width: size.max(65536),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain reserved buffer creation on a live device.
        match unsafe { self.device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) } {
            Ok(()) => {
                #[cfg(feature = "diagnostics")]
                if let Some(b) = &buffer {
                    crate::book::made(b, || "a reserved unordered access buffer".into());
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no reserved unordered-access buffer");
                None
            }
        }
    }

    /// Allocates a `size`-byte default buffer heap, makes it resident, maps it
    /// into `[offset, offset + size)` of the reserved buffer `buffer`, and
    /// waits on a fence so every queue sees the tile mapping immediately.
    #[track_caller]
    pub(crate) fn map_buffer_tiles(&self, buffer: &ID3D12Resource, offset: u64, size: u64) -> Option<ID3D12Heap> {
        const TILE: u64 = 65536;
        debug_assert!(offset.is_multiple_of(TILE) && size.is_multiple_of(TILE) && size > 0);
        let caller = std::panic::Location::caller();
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: size,
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: TILE,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | not_resident(),
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation on a live device.
        if let Err(e) = unsafe { self.device.CreateHeap(&desc, &mut heap) } {
            crate::residency::allocation_error(&e);
            tracing::warn!(error = %e, size, "no heap for reserved arena tiles");
            return None;
        }
        let heap = heap?;
        if let Err(e) = resident(&self.device, &heap) {
            tracing::warn!(error = %e, size, "reserved arena tile heap not resident");
            return None;
        }
        // Dedicated copy queue for tile mapping updates so we never contend or
        // race with `self.queue` (direct) or `upq` (upload copy queue).
        static TILE_QUEUE: Mutex<Option<(ID3D12CommandQueue, ID3D12Fence, u64)>> = Mutex::new(None);
        let tiles = (size / TILE) as u32;
        let coord = D3D12_TILED_RESOURCE_COORDINATE {
            X: (offset / TILE) as u32,
            Y: 0,
            Z: 0,
            Subresource: 0,
        };
        let region = D3D12_TILE_REGION_SIZE {
            NumTiles: tiles,
            UseBox: false.into(),
            Width: 0,
            Height: 0,
            Depth: 0,
        };
        let flags = D3D12_TILE_RANGE_FLAG_NONE;
        let heap_offset = 0u32;
        let (fence, value) = {
            let mut slot = TILE_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                // SAFETY: plain copy queue & fence creation on a live device.
                let made = unsafe {
                    (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence, u64)> {
                        let q: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_COPY,
                            ..Default::default()
                        })?;
                        let f: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                        Ok((q, f, 0))
                    })()
                };
                match made {
                    Ok(q) => *slot = Some(q),
                    Err(e) => {
                        tracing::warn!(error = %e, "no queue for reserved arena tile mappings");
                        return None;
                    }
                }
            }
            let (queue, fence, value) = slot.as_mut()?;
            // SAFETY: live reserved resource, resident heap, in-bounds tile range.
            unsafe {
                queue.UpdateTileMappings(
                    buffer,
                    1,
                    Some(&coord),
                    Some(&region),
                    Some(&heap),
                    1,
                    Some(&flags),
                    Some(&heap_offset),
                    Some(&tiles),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            *value += 1;
            // SAFETY: live queue and fence.
            if let Err(e) = unsafe { queue.Signal(&*fence, *value) } {
                tracing::warn!(error = %e, "tile mapping fence signal failed");
                return None;
            }
            (fence.clone(), *value)
        };
        // SAFETY: live fence; null event blocks until `UpdateTileMappings` completes.
        if let Err(e) = unsafe {
            if fence.GetCompletedValue() < value {
                fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())
            } else {
                Ok(())
            }
        } {
            tracing::warn!(error = %e, "tile mapping fence wait failed");
            return None;
        }
        crate::ledger::note(&heap, crate::ledger::slot_at("card buffers", caller, true), size, || {
            format!("reserved arena tiles of {} MB", size >> 20)
        });
        Some(heap)
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
fn indirects_around(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize, all: &indirects::Shared) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct { indirects::before(history, at, mesh) } else { indirects::before(history, at, indirect) };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

/// The stop line for a list with `done` breadcrumbs completed. Microsoft
/// documents `pLastBreadcrumbValue` as the *number* of completed ops: the
/// last one that finished is at `done - 1`, and `history[done]` is the
/// first that had not completed. The old "stopped at command {done} of
/// {count}" read as one-based numbering and was taken to name the last
/// completed command, so say both explicitly, with zero-based indices.
/// `None` when the runtime reports no such command in `history`.
fn stopped_command(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    done: u32,
    count: u32,
) -> Option<String> {
    if done >= count || done as usize >= history.len() {
        return None;
    }
    let op = history[done as usize].0;
    Some(if done == 0 {
        format!("; no command completed of {count}; the first uncompleted is command index 0 (op {op})")
    } else {
        let last = done - 1;
        let last_op = history[last as usize].0;
        format!(
            "; {done} of {count} commands completed, last at index {last} (op {last_op}); the first uncompleted is command index {done} (op {op})"
        )
    })
}


fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // The overlay's keys and, with its menu open, the input.
    if let Some(answer) = crate::overlay::input::message(hwnd.0 as isize, message, wparam.0, lparam.0) {
        return LRESULT(answer);
    }
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

pub(crate) fn load_app_icon(small: bool) -> HICON {
    // SAFETY: loads the embedded application icon (resource ID 1 in `victory.exe`), if present.
    unsafe {
        let Ok(module) = GetModuleHandleW(None) else {
            return HICON::default();
        };
        let (cx, cy) = if small {
            (GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON))
        } else {
            (GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON))
        };
        LoadImageW(
            Some(module.into()),
            PCWSTR(std::ptr::without_provenance(1)),
            IMAGE_ICON,
            cx,
            cy,
            LR_DEFAULTCOLOR,
        )
        .map(|h| HICON(h.0))
        .unwrap_or_default()
    }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            hIcon: load_app_icon(false),
            hIconSm: load_app_icon(true),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("Revictory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )?;
        Ok(hwnd)
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}


/// Whether a list with these [`HostList::picks`] is given its refreshes at its
/// turn ([`HostList::take_given`]) and not before.
fn given_at_the_turn(picks: Option<(usize, usize)>) -> bool {
    picks.is_some()
}

/// Refreshes are put among `steps`, at `at`.
fn put_among(steps: &mut Vec<Step>, at: usize, found: &[aside::Refresh]) {
    let at = at.min(steps.len());
    steps.splice(at..at, found.iter().map(|(shadow, from, to)| Step::Refresh(shadow.clone(), *from as usize, (to - from) as usize)));
}

/// Whether the refreshes the heap pass finds for a list are put among its
/// steps when it is submitted, not when it is closed (`VICTORY_COMING_AT_SUBMIT`).
fn coming_at_submit() -> bool {
    crate::toggled!("VICTORY_COMING_AT_SUBMIT")
}

thread_local! {
    /// Title command-queue kind (`0` direct, `1` mixed/joined, `2` compute)
    /// for the submission currently entering `Host::execute_late` / `execute_parts`.
    static TITLE_QUEUE_KIND: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn current_title_queue_kind() -> u32 {
    TITLE_QUEUE_KIND.get()
}

/// The submission this thread makes next is of a title queue of `kind`
/// (`0` direct, `1` mixed/joined, `2` compute) for dual-queue routing and
/// diagnostics spans.
#[inline]
pub(crate) fn title_queue_kind(kind: u32) {
    TITLE_QUEUE_KIND.set(kind);
    #[cfg(feature = "diagnostics")]
    spans::title_queue_kind(kind);
}

#[cfg(test)]
mod host_tests;
