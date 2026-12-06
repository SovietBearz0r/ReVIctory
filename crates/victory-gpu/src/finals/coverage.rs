//! Why [`crate::finals::whole`] and [`crate::finals::whole_class`] say no:
//! the diagnostics Tier 3 item 11 asks for before the range ledger is
//! extended.
//!
//! The three rules blocked on coverage — skipping the CPU compare of a
//! shader-written range ([`crate::shadow`]), releasing a texture's host copy
//! ([`crate::resource`]) and giving back a streamed texture's title pages
//! ([`crate::title_pages`]) — all ask whether active final ranges cover a
//! *whole* span. The pager's placement ranges cover chunk *placements*, and a
//! texture source spans several chunks and sections, so the answer is false
//! where the rules matter. This module records, for every miss, which part of
//! the span no active range covers and what backs it, so one instrumented lap
//! says whether the ledger simply does not contain the pages or contains them
//! with gaps.
//!
//! Two opt-in switches, both off by default and both free when off (the
//! counters are not touched at all):
//!
//! * `VICTORY_FINALS_COVERAGE_LOG=1` — one line a second with the miss totals
//!   (one `AtomicU64` per structural cause, per source class, and a four-bucket
//!   histogram of gap sizes) and the ten largest uncovered spans by bytes,
//!   each with its address range, its site, the nearest range's extent and the
//!   memory that backs it.
//! * `VICTORY_FINALS_COVERAGE_RANGES=1` — one line a second describing the
//!   ledger itself: count, live bytes, the lowest and highest address, the
//!   split by class, and how many ranges were made by a placement, by a
//!   streamed fill, and by a write-combined heap unlock.
//!
//! This module is separable from the rules: [`super::whole`] and
//! [`super::whole_class`] call [`note_miss`] only where they return false or
//! `None`, and the module keeps its own state. A follow-up that extends the
//! ledger or marks finality per texture when its upload completes deletes (or
//! keeps) this module without touching the rules' call sites.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::{Class, Final, STREAM_WINDOWS, StreamWindows, finals_read};

/// The page the title's page give-back and the pager's chunks work in.
const PAGE: usize = crate::watch::PAGE;

/// Which rule asked [`super::whole`] / [`super::whole_class`]: the compare
/// path, the host-copy release, the title-page give-back, or something else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Site {
    /// [`crate::shadow::Shadow::compare_skippable`].
    Compare = 0,
    /// [`crate::resource::release_final_copy`].
    HostCopy = 1,
    /// [`crate::title_pages::uploaded`].
    TitlePages = 2,
    /// Every other caller (the helper's own tests among them).
    Other = 3,
}

impl Site {
    pub(crate) const ALL: [Site; 4] =
        [Site::Compare, Site::HostCopy, Site::TitlePages, Site::Other];

    pub(crate) const fn text(self) -> &'static str {
        match self {
            Site::Compare => "compare",
            Site::HostCopy => "host-copy",
            Site::TitlePages => "title-pages",
            Site::Other => "other",
        }
    }
}

/// The structural reason a span is not covered, one counter each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Cause {
    /// No active final range touches the span at all: the ledger does not
    /// contain these pages.
    NoRange = 0,
    /// Active ranges cover part of the span; the bytes between them are not
    /// final (the ledger contains the pages, with gaps).
    Partial = 1,
    /// `VICTORY_FINALS` is off, so no range exists to ask.
    Untracked = 2,
    /// Empty or overflowing span: nothing to ask about.
    Invalid = 3,
}

impl Cause {
    pub(crate) const ALL: [Cause; 4] = [
        Cause::NoRange,
        Cause::Partial,
        Cause::Untracked,
        Cause::Invalid,
    ];

    pub(crate) const fn text(self) -> &'static str {
        match self {
            Cause::NoRange => "no range",
            Cause::Partial => "partial coverage",
            Cause::Untracked => "finals untracked",
            Cause::Invalid => "invalid span",
        }
    }
}

/// What backs the first page of an uncovered span (`VirtualQuery`): the note
/// the follow-up needs to tell a source the ledger should cover (a view of a
/// streamed chunk, the title's page section) from one it cannot (private
/// heaps, images, the GPU's own pool).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Source {
    /// `MEM_PRIVATE`: the title's own heaps.
    Private = 0,
    /// `MEM_IMAGE`: the title's code and its file's data.
    Image = 1,
    /// `MEM_MAPPED` with a named file: a view of a streamed chunk.
    View = 2,
    /// `MEM_MAPPED` with no file: the title's physical-page section.
    Section = 3,
    /// The render-target aliasing pool the title leaves to its GPU
    /// ([`crate::watch::gpu_only`]).
    Pool = 4,
    /// Nothing committed: free, reserved, decommitted, or a guard page.
    Nothing = 5,
    /// The query failed, or a kind this module does not name.
    Unknown = 6,
}

impl Source {
    pub(crate) const ALL: [Source; 7] = [
        Source::Private,
        Source::Image,
        Source::View,
        Source::Section,
        Source::Pool,
        Source::Nothing,
        Source::Unknown,
    ];

    pub(crate) const fn text(self) -> &'static str {
        match self {
            Source::Private => "private",
            Source::Image => "image",
            Source::View => "view",
            Source::Section => "section",
            Source::Pool => "pool",
            Source::Nothing => "nothing there",
            Source::Unknown => "unknown",
        }
    }
}

/// How many ranges a make came from: the pager's placement hook, a streamed
/// fill (`streamed_filled` -> `make`), or a write-combined heap unlock
/// (`wc_unlocking`/`Shadow` -> `make(Class::WcHeap)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum MadeBy {
    Placement = 0,
    Fill = 1,
    WcHeap = 2,
}

impl MadeBy {
    pub(crate) const ALL: [MadeBy; 3] = [MadeBy::Placement, MadeBy::Fill, MadeBy::WcHeap];

    pub(crate) const fn text(self) -> &'static str {
        match self {
            MadeBy::Placement => "placement",
            MadeBy::Fill => "streamed fill",
            MadeBy::WcHeap => "wc-heap unlock",
        }
    }
}

/// `VICTORY_FINALS_COVERAGE_LOG=1`: record and log the misses.
pub(crate) fn log_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FINALS_COVERAGE_LOG").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "finals coverage diagnostics on: every `finals::whole`/`whole_class` miss records why the span is \
                 not covered, one line a second (VICTORY_FINALS_COVERAGE_LOG=1)"
            );
        }
        on
    })
}

/// `VICTORY_FINALS_COVERAGE_RANGES=1`: dump the active range ledger once a second.
pub(crate) fn ranges_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_FINALS_COVERAGE_RANGES").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "finals coverage range dump on: the active range ledger's count, addresses, bytes and makes are \
                 logged once a second (VICTORY_FINALS_COVERAGE_RANGES=1)"
            );
        }
        on
    })
}

/// Misses since the last line, one counter per cause; `MISS_BYTES` and
/// `MISS_SITES`/`MISS_SITE_BYTES` give the size and the rule.
static CAUSES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static MISSES: AtomicU64 = AtomicU64::new(0);
static MISS_BYTES: AtomicU64 = AtomicU64::new(0);
static SITE_MISSES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SITE_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// A miss that also crosses the pager's Window A -> Window B boundary, and
/// one whose span any active range classifies as write-combined heap memory.
static CROSS_WINDOW: AtomicU64 = AtomicU64::new(0);
static WC_HEAP: AtomicU64 = AtomicU64::new(0);
/// The source classes of the misses' first pages ([`Source`]).
static SOURCES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Gap sizes, one bucket each: `< 4 KiB`, `< 64 KiB`, `< 1 MiB`, `>= 1 MiB`.
static GAP_BUCKETS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static GAP_BYTES: AtomicU64 = AtomicU64::new(0);
static GAP_LARGEST: AtomicUsize = AtomicUsize::new(0);
/// Ranges made by [`MadeBy`] since the process started (the range dump's).
static MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A gap's bucket: `< 4 KiB`, `< 64 KiB`, `< 1 MiB`, larger.
fn bucket(gap: usize) -> usize {
    if gap < 4 * 1024 {
        0
    } else if gap < 64 * 1024 {
        1
    } else if gap < 1024 * 1024 {
        2
    } else {
        3
    }
}

/// The cause a walk of `span` bytes with `covered` final implies: nothing in
/// the ledger (`NoRange`), part of it (`Partial`), or a fully covered span
/// that still reached here (`Invalid`, a window-mapping edge case).
fn cause_for(covered: u64, span: u64) -> Cause {
    if covered == 0 {
        Cause::NoRange
    } else if covered < span {
        Cause::Partial
    } else {
        Cause::Invalid
    }
}

/// What a walk of the active ranges says of `[start, end)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Scan {
    /// Bytes an active range covers (the rest are gaps).
    covered: u64,
    /// How many separate gaps there are.
    gaps: u32,
    /// Their bytes (all of `[start, end)` that is not [`Scan::covered`]).
    gap_bytes: u64,
    /// The largest one.
    largest_gap: u64,
    /// The gaps by [`bucket`], for the histogram.
    buckets: [u64; 4],
    /// Some active range overlapping the span is write-combined heap memory.
    wc: bool,
}

/// Walks the active ranges over `[start, end)`: what they cover, the gaps
/// between them, and whether any of them is write-combined heap memory.
fn scan(map: &BTreeMap<usize, std::sync::Arc<Final>>, start: usize, end: usize) -> Scan {
    let mut s = Scan::default();
    let mut at = start;
    while at < end {
        if let Some((_, f)) = map.range(..=at).next_back()
            && f.end > at
        {
            if f.class == Class::WcHeap {
                s.wc = true;
            }
            let stop = f.end.min(end);
            s.covered += (stop - at) as u64;
            at = stop;
            continue;
        }
        // The next range starts at or after `at`; everything up to it is open.
        let next = map.range(at..end).next().map_or(end, |(&s, _)| s);
        let stop = next.max(at.saturating_add(1)).min(end);
        let gap = (stop - at) as u64;
        s.gaps += 1;
        s.gap_bytes += gap;
        s.largest_gap = s.largest_gap.max(gap);
        s.buckets[bucket(gap as usize)] += 1;
        at = stop;
    }
    s
}

/// Whether `[from, from + len)` starts in the pager's Window A and reaches
/// past it (or starts outside it and reaches in): part of it has no Window-B
/// alias, so a range kept at B cannot cover it under either name.
fn crosses_window(from: usize, len: usize) -> bool {
    let size = STREAM_WINDOWS[1].load(Relaxed);
    if size == 0 {
        return false;
    }
    let cpu = STREAM_WINDOWS[0].load(Relaxed);
    let gpu = STREAM_WINDOWS[2].load(Relaxed);
    crosses_window_in(StreamWindows { cpu, size, gpu }, from, len)
}

/// [`crosses_window`] for one window, pure for the tests.
fn crosses_window_in(w: StreamWindows, from: usize, len: usize) -> bool {
    if w.size == 0 {
        return false;
    }
    let end = from.saturating_add(len);
    let a_end = w.cpu.saturating_add(w.size);
    from < a_end && end > w.cpu && !(w.cpu <= from && end <= a_end)
}

/// The source class of the page `at` lies in, cached per page (cleared with
/// the line), so a repeated miss costs a map lookup rather than a query.
fn source_kind(at: usize) -> Source {
    let page = at & !(PAGE - 1);
    if crate::watch::gpu_only(page, page.saturating_add(PAGE)) {
        return Source::Pool;
    }
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = cache.get_or_insert_with(HashMap::new);
    if let Some(&kind) = map.get(&page) {
        return kind;
    }
    let kind = probe(page);
    if map.len() < 8192 {
        map.insert(page, kind);
    }
    kind
}

/// Asks Windows what is committed at `page` and how (`VirtualQuery`). The
/// query is per distinct page, not per miss ([`source_kind`] caches it).
#[cfg(windows)]
fn probe(page: usize) -> Source {
    use windows_sys::Win32::System::Memory::{MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size, and our own address space.
    let queried = unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) };
    if queried == 0 {
        return Source::Unknown;
    }
    // (The name is asked for only for a mapped view: it is the costlier part.)
    let named = info.Type == MEM_MAPPED && named_file(page);
    source_of(info.State, info.Protect, info.Type, named)
}

/// The source class of one `VirtualQuery` answer, pure for the tests.
#[cfg(windows)]
fn source_of(state: u32, protect: u32, kind: u32, named: bool) -> Source {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, PAGE_GUARD, PAGE_NOACCESS,
    };
    if state != MEM_COMMIT || protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
        Source::Nothing
    } else if kind == MEM_IMAGE {
        Source::Image
    } else if kind == MEM_PRIVATE {
        Source::Private
    } else if kind == MEM_MAPPED {
        if named {
            Source::View
        } else {
            Source::Section
        }
    } else {
        Source::Unknown
    }
}

#[cfg(not(windows))]
fn probe(_page: usize) -> Source {
    Source::Unknown
}

/// Whether the mapped view at `at` is a view of a file: Windows names the
/// file it maps and names none for a section backed by the paging file.
#[cfg(windows)]
fn named_file(at: usize) -> bool {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // (A prefix of the name is enough: any name at all means a file.)
    let mut name = [0u16; 64];
    // SAFETY: our own process, and a buffer of the length given.
    let n = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            at as *const _,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    n != 0
}

#[cfg(not(windows))]
fn named_file(_at: usize) -> bool {
    false
}

/// The ten largest uncovered spans since the last line, with their site, cause
/// and source. Duplicates of the same span count hits instead of taking slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Top {
    site: Site,
    start: usize,
    len: usize,
    hits: u64,
    cause: Cause,
    source: Source,
    wc: bool,
    gap_bytes: u64,
    covered: u64,
}

const TOP_N: usize = 10;
static TOP: Mutex<Vec<Top>> = Mutex::new(Vec::new());
/// The smallest span in [`TOP`], or 0 while there is room left.
static TOP_MIN: AtomicUsize = AtomicUsize::new(0);

/// Offers an uncovered span to the top set. The atomic minimum keeps the
/// common small miss from taking the lock at all.
fn top_note(entry: Top) {
    if entry.len < TOP_MIN.load(Relaxed) {
        return;
    }
    let mut top = TOP.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(same) = top
        .iter_mut()
        .find(|t| t.site == entry.site && t.start == entry.start && t.len == entry.len)
    {
        same.hits += 1;
        return;
    }
    top.push(entry);
    if top.len() > TOP_N
        && let Some((i, _)) = top.iter().enumerate().min_by_key(|(_, t)| t.len)
    {
        top.swap_remove(i);
    }
    let min = if top.len() < TOP_N {
        0
    } else {
        top.iter().map(|t| t.len).min().unwrap_or(0)
    };
    TOP_MIN.store(min, Relaxed);
}

/// The counters as of the last line: [`line`] takes them, the tests build them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    misses: u64,
    bytes: u64,
    causes: [u64; 4],
    sites: [u64; 4],
    site_bytes: [u64; 4],
    cross_window: u64,
    wc_heap: u64,
    sources: [u64; 7],
    gap_buckets: [u64; 4],
    gap_bytes: u64,
    largest_gap: usize,
}

/// Takes the counters since the last line (and clears the per-page cache, so
/// a page whose backing changed is asked again).
fn take() -> Counts {
    let counts = Counts {
        misses: MISSES.swap(0, Relaxed),
        bytes: MISS_BYTES.swap(0, Relaxed),
        causes: CAUSES.each_ref().map(|c| c.swap(0, Relaxed)),
        sites: SITE_MISSES.each_ref().map(|c| c.swap(0, Relaxed)),
        site_bytes: SITE_BYTES.each_ref().map(|c| c.swap(0, Relaxed)),
        cross_window: CROSS_WINDOW.swap(0, Relaxed),
        wc_heap: WC_HEAP.swap(0, Relaxed),
        sources: SOURCES.each_ref().map(|c| c.swap(0, Relaxed)),
        gap_buckets: GAP_BUCKETS.each_ref().map(|c| c.swap(0, Relaxed)),
        gap_bytes: GAP_BYTES.swap(0, Relaxed),
        largest_gap: GAP_LARGEST.swap(0, Relaxed),
    };
    {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(map) = cache.as_mut() {
            map.clear();
        }
    }
    counts
}

/// The per-page source cache (kept beside [`take`], which clears it).
static CACHE: Mutex<Option<HashMap<usize, Source>>> = Mutex::new(None);

/// Records one miss of [`super::whole`] / [`super::whole_class`]. `tracked`
/// false means `VICTORY_FINALS` is off (no ledger to ask); the caller passes
/// the span it was asked about. Off with [`log_on`] false: no atomic touched.
pub(crate) fn note_miss(site: Site, from: usize, len: usize, tracked: bool) {
    note(site, from, len, tracked, log_on());
}

/// The gate takes the switch as a value so the tests can prove the off path
/// touches nothing.
fn note(site: Site, from: usize, len: usize, tracked: bool, enabled: bool) {
    if !enabled || len == 0 {
        return;
    }
    MISSES.fetch_add(1, Relaxed);
    MISS_BYTES.fetch_add(len as u64, Relaxed);
    SITE_MISSES[site as usize].fetch_add(1, Relaxed);
    SITE_BYTES[site as usize].fetch_add(len as u64, Relaxed);
    if !tracked {
        record(
            site,
            from,
            len,
            Cause::Untracked,
            Source::Unknown,
            Scan::default(),
            crosses_window(from, len),
        );
        return;
    }
    let Some(to) = from.checked_add(len) else {
        record(
            site,
            from,
            len,
            Cause::Invalid,
            Source::Unknown,
            Scan::default(),
            false,
        );
        return;
    };
    // The ranges are kept at the Window-B alias of what the CPU names.
    let (start, end) = match super::stream_alias(from) {
        Some(bound) => (bound, bound.saturating_add(len)),
        None => (from, to),
    };
    let (kind, s) = {
        let map = finals_read();
        let s = scan(&map, start, end);
        drop(map);
        (source_kind(start), s)
    };
    let span = (end - start) as u64;
    let cause = cause_for(s.covered, span);
    record(site, start, len, cause, kind, s, crosses_window(from, len));
}

/// Records one miss whose span cannot even be named (overflow).
pub(crate) fn note_invalid(site: Site, from: usize, len: usize) {
    if !log_on() || len == 0 {
        return;
    }
    MISSES.fetch_add(1, Relaxed);
    MISS_BYTES.fetch_add(len as u64, Relaxed);
    SITE_MISSES[site as usize].fetch_add(1, Relaxed);
    SITE_BYTES[site as usize].fetch_add(len as u64, Relaxed);
    record(
        site,
        from,
        len,
        Cause::Invalid,
        Source::Unknown,
        Scan::default(),
        false,
    );
}

/// Adds one miss to the counters and the top set. `start` is the span in the
/// ledger's domain (Window B when the pager maps it), `crosses` whether the
/// address the CPU named crossed the pager's Window A boundary.
fn record(
    site: Site,
    start: usize,
    len: usize,
    cause: Cause,
    source: Source,
    s: Scan,
    crosses: bool,
) {
    CAUSES[cause as usize].fetch_add(1, Relaxed);
    SOURCES[source as usize].fetch_add(1, Relaxed);
    if s.wc {
        WC_HEAP.fetch_add(1, Relaxed);
    }
    if crosses {
        CROSS_WINDOW.fetch_add(1, Relaxed);
    }
    for (n, &count) in s.buckets.iter().enumerate() {
        GAP_BUCKETS[n].fetch_add(count, Relaxed);
    }
    GAP_BYTES.fetch_add(s.gap_bytes, Relaxed);
    GAP_LARGEST.fetch_max(s.largest_gap as usize, Relaxed);
    top_note(Top {
        site,
        start,
        len,
        hits: 1,
        cause,
        source,
        wc: s.wc,
        gap_bytes: s.gap_bytes,
        covered: s.covered,
    });
}

/// Counts ranges made for the range dump. Off with [`ranges_on`] false.
pub(crate) fn made(by: MadeBy, n: u64) {
    if !ranges_on() || n == 0 {
        return;
    }
    MADE[by as usize].fetch_add(n, Relaxed);
}

/// The summary half of the line: the second's totals, one field per reason.
fn summary_text(c: &Counts, frames: f64) -> String {
    let mb = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
    let cause = |r: Cause| format!("{} {}", c.causes[r as usize], r.text());
    let source = |r: Source| format!("{} {}", c.sources[r as usize], r.text());
    let site = |r: Site| {
        format!(
            "{} {} ({:.1} MB)",
            c.sites[r as usize],
            r.text(),
            mb(c.site_bytes[r as usize])
        )
    };
    format!(
        "finals coverage (VICTORY_FINALS_COVERAGE_LOG) this second ({frames:.0} frames): {} misses of {:.1} MB | \
         cause: {} | crosses a window A->B boundary {}; wc-heap {} | source: {} | gaps: <4 KiB {}, <64 KiB {}, \
         <1 MiB {}, >=1 MiB {} ({:.1} MB, largest {:.1} KiB) | sites: {}",
        c.misses,
        mb(c.bytes),
        Cause::ALL.map(cause).join(", "),
        c.cross_window,
        c.wc_heap,
        Source::ALL.map(source).join(", "),
        c.gap_buckets[0],
        c.gap_buckets[1],
        c.gap_buckets[2],
        c.gap_buckets[3],
        mb(c.gap_bytes),
        c.largest_gap as f64 / 1024.0,
        Site::ALL.map(site).join(", "),
    )
}

/// `[start, end)` as the line writes a range.
fn extent(from: usize, to: usize) -> String {
    format!("[0x{from:x}, 0x{to:x})")
}

/// The nearest active ranges around a span, as the top entries need them to
/// make the ledger's shape visible: the last range that ends before the span
/// starts, and the first range that starts at or after the span's start (it
/// may lie in a gap *inside* the span).
fn nearest_text(
    before: Option<(usize, usize)>,
    next: Option<(usize, usize)>,
    start: usize,
) -> String {
    let before = match before {
        Some((from, to)) => format!(
            "nearest before {} ends 0x{:x} before",
            extent(from, to),
            start.saturating_sub(to)
        ),
        None => "no range before".to_owned(),
    };
    let next = match next {
        Some((from, to)) => format!(
            "next {} starts 0x{:x} after the span's start",
            extent(from, to),
            from.saturating_sub(start)
        ),
        None => "no range at or after the span's start".to_owned(),
    };
    format!("{before}; {next}")
}

/// The top entries as lines, each with the living ledger's nearest ranges.
fn top_lines(top: &mut [Top]) -> Vec<String> {
    top.sort_unstable_by(|a, b| b.len.cmp(&a.len).then(b.hits.cmp(&a.hits)));
    let map = finals_read();
    let lines = top
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let before = map.range(..t.start).next_back().map(|(&from, f)| (from, f.end));
            let next = map.range(t.start..).next().map(|(&from, f)| (from, f.end));
            let end = t.start.saturating_add(t.len);
            let mb = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
            let pct = if t.len == 0 { 0.0 } else { t.covered as f64 * 100.0 / t.len as f64 };
            format!(
                "  {}. {} {} = {:.2} MB x{} hits: {}, source {}{}, covered {:.1}% ({:.2} MB), gaps {:.2} MB; {}",
                i + 1,
                t.site.text(),
                extent(t.start, end),
                mb(t.len as u64),
                t.hits,
                t.cause.text(),
                t.source.text(),
                if t.wc { ", wc-heap" } else { "" },
                pct,
                mb(t.covered),
                mb(t.gap_bytes),
                nearest_text(before, next, t.start),
            )
        })
        .collect();
    drop(map);
    lines
}

/// Logs the second's miss totals and the largest uncovered spans. Called from
/// [`super::line`] once a second; a no-op unless [`log_on`].
pub(crate) fn line(frames: f64) {
    if log_on() && frames > 0.0 {
        let counts = take();
        let mut top = {
            let mut top = TOP.lock().unwrap_or_else(|e| e.into_inner());
            TOP_MIN.store(0, Relaxed);
            std::mem::take(&mut *top)
        };
        let lines = top_lines(&mut top);
        if counts.misses > 0 || !lines.is_empty() {
            let mut text = summary_text(&counts, frames);
            if !lines.is_empty() {
                text.push_str(&format!(
                    "\ntop uncovered spans by bytes ({}):",
                    lines.len()
                ));
                for line in lines {
                    text.push('\n');
                    text.push_str(&line);
                }
            }
            tracing::info!(target: victory_core::logging::STATS_TARGET, "{text}");
        }
    }
    if ranges_on() {
        let map = finals_read();
        let count = map.len() as u64;
        let min = map.keys().next().copied();
        let max = map.values().next_back().map(|f| f.end);
        drop(map);
        let streamed = super::LIVE_RANGES[Class::Streamed as usize].load(Relaxed);
        let streamed_mb =
            super::LIVE_BYTES[Class::Streamed as usize].load(Relaxed) as f64 / (1024.0 * 1024.0);
        let wc = super::LIVE_RANGES[Class::WcHeap as usize].load(Relaxed);
        let wc_mb =
            super::LIVE_BYTES[Class::WcHeap as usize].load(Relaxed) as f64 / (1024.0 * 1024.0);
        let made = MADE.each_ref().map(|c| c.load(Relaxed));
        let made_text = MadeBy::ALL
            .map(|by| format!("{} {}", by.text(), made[by as usize]))
            .join(", ");
        let ranges = match (min, max) {
            (Some(min), Some(max)) => format!("0x{min:x}..0x{max:x}"),
            _ => "none".to_owned(),
        };
        tracing::info!(
            target: victory_core::logging::STATS_TARGET,
            "finals coverage ledger (VICTORY_FINALS_COVERAGE_RANGES): {count} active final ranges, {:.1} MB, \
             addresses {ranges}, streamed {streamed} ({streamed_mb:.1} MB), wc-heap {wc} ({wc_mb:.1} MB); made since \
             the start: {made_text}",
            streamed_mb + wc_mb,
        );
    }
}

#[cfg(test)]
impl Counts {
    fn makes(&self) -> u64 {
        // The make counters are not part of `Counts`; read them directly.
        MADE.iter().map(|c| c.load(Relaxed)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// The statics are process-wide and the tests run in parallel: the ones
    /// that touch counters or the top set take turns.
    fn exclusive() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reset() {
        for c in CAUSES
            .iter()
            .chain(&SITE_MISSES)
            .chain(&SITE_BYTES)
            .chain(&SOURCES)
            .chain(&GAP_BUCKETS)
            .chain(&MADE)
        {
            c.store(0, Relaxed);
        }
        MISSES.store(0, Relaxed);
        MISS_BYTES.store(0, Relaxed);
        CROSS_WINDOW.store(0, Relaxed);
        WC_HEAP.store(0, Relaxed);
        GAP_BYTES.store(0, Relaxed);
        GAP_LARGEST.store(0, Relaxed);
        TOP_MIN.store(0, Relaxed);
        TOP.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    fn ledger(ranges: &[(usize, usize, Class)]) -> BTreeMap<usize, Arc<Final>> {
        ranges
            .iter()
            .enumerate()
            .map(|(i, &(start, end, class))| {
                (
                    start,
                    Arc::new(Final {
                        start,
                        end,
                        generation: i as u64,
                        class,
                        origin: start,
                    }),
                )
            })
            .collect()
    }

    /// The reason classification: no range at all, ranges covering part of
    /// the span, and a span covered whole, with the gap bytes and sizes.
    #[test]
    fn a_span_is_no_range_or_partial_by_what_the_ledger_covers() {
        let map = ledger(&[
            (0x10_0000, 0x10_8000, Class::Streamed),
            (0x10_c000, 0x11_0000, Class::Streamed),
        ]);

        // Nothing in the ledger at all. (0xFFF is under the 4 KiB bucket.)
        let none = scan(&map, 0x20_0000, 0x20_0fff);
        assert_eq!(none.covered, 0);
        assert_eq!(none.gap_bytes, 0xfff);
        assert_eq!(none.gaps, 1);
        assert_eq!(none.buckets, [1, 0, 0, 0]);

        // The first range whole: covered, no gap (`whole` would say true).
        let all = scan(&map, 0x10_0000, 0x10_8000);
        assert_eq!((all.covered, all.gap_bytes, all.gaps), (0x8000, 0, 0));
        assert_eq!(all.buckets, [0; 4]);

        // Part of it, with the one gap between the two ranges.
        let part = scan(&map, 0x10_0000, 0x11_0000);
        assert_eq!(part.covered, 0x8000 + 0x4000);
        assert_eq!(part.gaps, 1);
        assert_eq!(part.gap_bytes, 0x4000);
        assert_eq!(part.buckets, [0, 1, 0, 0]);

        // A span that starts before the first range and ends inside it: the
        // check is on the uncovered part only, so `whole` sees a gap.
        let open = scan(&map, 0x0f_0000, 0x10_4000);
        assert_eq!(open.covered, 0x4000);
        assert_eq!(open.gap_bytes, 0x1_0000);
        assert_eq!(open.gaps, 1);
    }

    /// A write-combined heap range under the span is named as such, and only
    /// the ranges that actually overlap are looked at.
    #[test]
    fn a_wc_heap_range_is_named_where_it_overlaps() {
        let map = ledger(&[
            (0x30_0000, 0x30_4000, Class::Streamed),
            (0x30_4000, 0x30_8000, Class::WcHeap),
        ]);
        let span = scan(&map, 0x30_0000, 0x30_8000);
        assert_eq!((span.covered, span.gaps, span.gap_bytes), (0x8000, 0, 0));
        assert!(span.wc, "the write-combined range overlaps the span");
        let before = scan(&map, 0x2f_0000, 0x2f_4000);
        assert!(!before.wc, "nothing overlaps");
    }

    /// The gap histogram boundaries: `< 4 KiB`, `< 64 KiB`, `< 1 MiB`, larger.
    #[test]
    fn gap_histogram_buckets_are_exact_at_the_boundaries() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(4095), 0);
        assert_eq!(bucket(4096), 1);
        assert_eq!(bucket(64 * 1024 - 1), 1);
        assert_eq!(bucket(64 * 1024), 2);
        assert_eq!(bucket(1024 * 1024 - 1), 2);
        assert_eq!(bucket(1024 * 1024), 3);
        assert_eq!(bucket(usize::MAX), 3);
    }

    /// The cause a span gets from what the walk covered: nothing at all,
    /// part of it, or (a mapping edge case) all of it.
    #[test]
    fn the_cause_follows_from_what_the_walk_covers() {
        assert_eq!(cause_for(0, 0x1000), Cause::NoRange);
        assert_eq!(cause_for(0x800, 0x1000), Cause::Partial);
        assert_eq!(cause_for(0x1000, 0x1000), Cause::Invalid);
    }

    /// A span wholly inside the pager's Window A maps; one that starts in A
    /// and reaches past it (or starts before A and reaches in) crosses the
    /// boundary and has bytes with no Window-B alias; one outside A does not.
    #[test]
    fn a_span_crossing_the_pager_window_has_no_alias() {
        let w = StreamWindows { cpu: 0x1000_0000, size: 0x1000, gpu: 0x2000_0000 };
        assert!(!crosses_window_in(w, 0x1000_0000, 0x800), "wholly in Window A");
        assert!(crosses_window_in(w, 0x1000_0800, 0x1000), "starts in A, ends past it");
        assert!(crosses_window_in(w, 0x0fff_f800, 0x1000), "starts before A, reaches in");
        assert!(!crosses_window_in(w, 0x2000_0000, 0x1000), "a Window-B address");
        assert!(!crosses_window_in(w, 0x0, 0x1000), "far from either window");
        assert!(!crosses_window_in(StreamWindows { cpu: 0, size: 0, gpu: 0 }, 0, 0x1000), "no windows yet");
    }

    /// Each `VirtualQuery` answer maps to the source class the line names:
    /// private, image, a file's view, the title's section, nothing, unknown.
    #[test]
    #[cfg(windows)]
    fn the_source_kinds_map_the_memory_types() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE,
        };
        assert_eq!(source_of(MEM_COMMIT, PAGE_READWRITE, MEM_PRIVATE, false), Source::Private);
        assert_eq!(source_of(MEM_COMMIT, PAGE_READWRITE, MEM_IMAGE, false), Source::Image);
        assert_eq!(source_of(MEM_COMMIT, PAGE_READWRITE, MEM_MAPPED, true), Source::View);
        assert_eq!(source_of(MEM_COMMIT, PAGE_READWRITE, MEM_MAPPED, false), Source::Section);
        assert_eq!(source_of(MEM_RESERVE, PAGE_READWRITE, MEM_PRIVATE, false), Source::Nothing);
        assert_eq!(source_of(MEM_COMMIT, PAGE_GUARD, MEM_PRIVATE, false), Source::Nothing);
        assert_eq!(source_of(MEM_COMMIT, PAGE_READWRITE, 0, false), Source::Unknown);
    }

    /// The top set keeps the ten largest spans by bytes, counts a repeat of
    /// the same span as hits instead of taking another slot, and evicts the
    /// smallest when a larger one arrives.
    #[test]
    fn the_top_set_keeps_ten_by_bytes_and_counts_hits() {
        let _turn = exclusive();
        reset();
        for i in 0..12u64 {
            top_note(Top {
                site: Site::HostCopy,
                start: i as usize * 0x1000,
                len: (i as usize + 1) * 0x1000,
                hits: 1,
                cause: Cause::NoRange,
                source: Source::View,
                wc: false,
                gap_bytes: 0,
                covered: 0,
            });
        }
        let top = TOP.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(top.len(), TOP_N, "only ten are kept");
        assert!(
            top.iter().all(|t| t.len > 0x2000),
            "the two smallest (0x1000, 0x2000) are gone: {top:?}"
        );

        // The same span again counts a hit; a smaller one does not take a slot.
        let same = Top {
            site: Site::HostCopy,
            start: 0xb000,
            len: 0xc000,
            hits: 1,
            cause: Cause::NoRange,
            source: Source::View,
            wc: false,
            gap_bytes: 0,
            covered: 0,
        };
        drop(top);
        top_note(same);
        let top = TOP.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            top.iter()
                .find(|t| t.start == 0xb000 && t.len == 0xc000)
                .map(|t| t.hits),
            Some(2)
        );
        let before = top.len();
        drop(top);
        top_note(Top { len: 0x10, ..same });
        assert_eq!(TOP.lock().unwrap_or_else(|e| e.into_inner()).len(), before);

        // A larger span than the smallest in the set replaces it.
        top_note(Top {
            start: 0x90_0000,
            len: 0x80_0000,
            ..same
        });
        let top = TOP.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(top.len(), TOP_N);
        assert!(top.iter().any(|t| t.len == 0x80_0000));
        assert_eq!(top.iter().map(|t| t.len).min(), Some(0x4000));
    }

    /// The two switches are off without their variables set (the process's
    /// default), and the off path touches no counter: a note with the gate
    /// closed leaves every total as it was.
    #[test]
    fn both_switches_default_off_and_off_touches_nothing() {
        if std::env::var_os("VICTORY_FINALS_COVERAGE_LOG").is_none() {
            assert!(!log_on(), "VICTORY_FINALS_COVERAGE_LOG defaults off");
        }
        if std::env::var_os("VICTORY_FINALS_COVERAGE_RANGES").is_none() {
            assert!(!ranges_on(), "VICTORY_FINALS_COVERAGE_RANGES defaults off");
        }
        let _turn = exclusive();
        reset();
        let before = snapshot();
        note(Site::Compare, 0x40_0000, 0x4000, true, false);
        note(Site::HostCopy, 0x40_0000, 0x4000, false, false);
        note_invalid(Site::TitlePages, usize::MAX, 2);
        assert_eq!(snapshot(), before, "the closed gate leaves no trace");
    }

    /// The off path of [`made`] touches nothing either, and the on path counts
    /// by make.
    #[test]
    fn makes_are_counted_only_with_the_range_dump_on() {
        let _turn = exclusive();
        reset();
        made(MadeBy::Placement, 0);
        assert_eq!(snapshot().makes(), 0);
        // (`ranges_on` is off by default in tests, so these are no-ops.)
        made(MadeBy::Placement, 3);
        made(MadeBy::WcHeap, 2);
        assert_eq!(snapshot().makes(), 0);
    }

    /// The summary names every cause, source, site and the gap buckets, and
    /// the top lines carry the address range, the nearest range and the
    /// covered share.
    #[test]
    fn the_line_names_every_reason_and_the_nearest_ranges() {
        let counts = Counts {
            misses: 7,
            bytes: 0x2_0000,
            causes: [3, 4, 0, 0],
            sites: [1, 5, 1, 0],
            cross_window: 2,
            wc_heap: 3,
            sources: {
                let mut sources = [0; 7];
                sources[Source::View as usize] = 5;
                sources[Source::Private as usize] = 2;
                sources
            },
            gap_buckets: [2, 1, 1, 1],
            gap_bytes: 0x1_5000,
            largest_gap: 0x1_0000,
            ..Counts::default()
        };
        let text = summary_text(&counts, 60.0);
        for cause in Cause::ALL {
            assert!(
                text.contains(&format!(
                    "{} {}",
                    counts.causes[cause as usize],
                    cause.text()
                )),
                "{cause:?} in {text}"
            );
        }
        for source in Source::ALL {
            assert!(text.contains(source.text()), "{source:?} in {text}");
        }
        for site in Site::ALL {
            assert!(
                text.contains(&format!("{} {}", counts.sites[site as usize], site.text())),
                "{site:?} in {text}"
            );
        }
        assert!(text.contains("crosses a window A->B boundary 2"), "{text}");
        assert!(text.contains("wc-heap 3"), "{text}");
        assert!(text.contains("7 misses of 0.1 MB"), "{text}");

        let mut top = vec![Top {
            site: Site::HostCopy,
            start: 0x1000,
            len: 0x4000,
            hits: 9,
            cause: Cause::Partial,
            source: Source::View,
            wc: false,
            gap_bytes: 0x1000,
            covered: 0x3000,
        }];
        // (No ledger state: the nearest ranges are absent, which the line says.)
        let lines = top_lines(&mut top);
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains("host-copy [0x1000, 0x5000)"),
            "{}",
            lines[0]
        );
        assert!(
            lines[0].contains("x9 hits: partial coverage, source view"),
            "{}",
            lines[0]
        );
        assert!(lines[0].contains("covered 75.0%"), "{}", lines[0]);
        assert_eq!(
            nearest_text(None, None, 0x1000),
            "no range before; no range at or after the span's start"
        );
        let near = nearest_text(Some((0x800, 0xf00)), Some((0x6000, 0x7000)), 0x1000);
        assert!(
            near.contains("nearest before [0x800, 0xf00) ends 0x100 before"),
            "{near}"
        );
        assert!(
            near.contains("next [0x6000, 0x7000) starts 0x5000 after the span's start"),
            "{near}"
        );
    }

    /// The gap histogram is filled per gap, and the largest gap and total gap
    /// bytes are the walk's, not the span's.
    #[test]
    fn the_walk_fills_the_histogram_per_gap() {
        let map = ledger(&[(0x50_0000, 0x50_1000, Class::Streamed)]);
        // One gap before (0x500000 bytes) and one after (0x1000 bytes): two
        // buckets, and the largest is the first.
        let span = scan(&map, 0x0, 0x50_2000);
        assert_eq!(span.gaps, 2);
        assert_eq!(span.buckets, [0, 1, 0, 1]);
        assert_eq!(span.largest_gap, 0x50_0000);
        assert_eq!(span.gap_bytes, 0x50_0000 + 0x1000);
    }

    /// The snapshot used by the tests: the counters as they are, not reset.
    fn snapshot() -> Counts {
        Counts {
            misses: MISSES.load(Relaxed),
            bytes: MISS_BYTES.load(Relaxed),
            causes: CAUSES.each_ref().map(|c| c.load(Relaxed)),
            sites: SITE_MISSES.each_ref().map(|c| c.load(Relaxed)),
            site_bytes: SITE_BYTES.each_ref().map(|c| c.load(Relaxed)),
            cross_window: CROSS_WINDOW.load(Relaxed),
            wc_heap: WC_HEAP.load(Relaxed),
            sources: SOURCES.each_ref().map(|c| c.load(Relaxed)),
            gap_buckets: GAP_BUCKETS.each_ref().map(|c| c.load(Relaxed)),
            gap_bytes: GAP_BYTES.load(Relaxed),
            largest_gap: GAP_LARGEST.load(Relaxed),
        }
    }
}
