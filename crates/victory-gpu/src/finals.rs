//! Event-driven final ranges of title memory: bytes the title announced
//! (through its streaming pager placement or write-combined heap unlock hooks)
//! will not be written by the CPU until a later release or write-lock event.
//!
//! Host `Shadow` copies read each final range once per generation and then
//! bypass `GetWriteWatch`, page-guard checks, and redundant `memcpy`s on every
//! subsequent draw/dispatch (`Shadow::nothing_new` & `Shadow::update_free`).
//!
//! Any write by the layer itself (`watch::writing`, `watch::note_our_write`,
//! `watch::note_beside_write`), any Heap 0/2 alloc/free (`recomp_mem`), any
//! streaming chunk release, or any `tex_lock` write-lock open immediately ends
//! overlapping final ranges so stale bytes are impossible.
//!
//! Kill-switch: `VICTORY_FINALS=0` disables final-range tracking.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, RwLock};

/// Why [`whole`]/[`whole_class`] say no (`VICTORY_FINALS_COVERAGE_LOG=1`,
/// `VICTORY_FINALS_COVERAGE_RANGES=1`): a diagnostic of the range ledger, not
/// part of the rules. See the module's notes.
pub(crate) mod coverage;
pub(crate) use coverage::Site;

/// Opt-in switch (`VICTORY_FINALS=1`; off by default because under heavy
/// driving streaming the global `FINALS` `RwLock` contends across `soft`
/// remaps, `uma_hooks`, and submission prep workers while mixed loose windows
/// already use lock-free `watch::nothing_new_quick`).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(test) || std::env::var_os("VICTORY_FINALS").is_some_and(|v| v == "1");
        if on && !cfg!(test) {
            tracing::info!("event-driven final ranges enabled (VICTORY_FINALS=1)");
        }
        on
    })
}

/// Opt-in switch for write-combined heap unlock finals (`VICTORY_FINALS_WCHEAP=1`).
/// Off by default because dynamic per-frame WC-heap ring buffers unlock whole
/// buffers every frame (forcing full-buffer copies instead of dirty-page updates)
/// and widen `SPAN` across the whole title address space.
pub fn wcheap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_FINALS_WCHEAP").is_some_and(|v| v == "1"))
}

/// Source class of a final memory range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Class {
    /// Physical chunk placed by the title's streaming pager (Window B GPU addr).
    Streamed = 0,
    /// Write-combined heap buffer closed by `tex_unlock` after a write lock.
    WcHeap = 1,
}

/// One active final range `[start, end)` with a globally unique `generation`.
pub(crate) struct Final {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) generation: u64,
    pub(crate) class: Class,
    /// Allocation origin (`window_a` address for streamed chunks, buffer base
    /// pointer for WC heap allocations).
    pub(crate) origin: usize,
}

/// Active non-overlapping final ranges keyed by `start`.
static FINALS: RwLock<BTreeMap<usize, Arc<Final>>> = RwLock::new(BTreeMap::new());
/// Monotonically widening `[min_start, max_end]` bounding box so ranges outside
/// any final region return in 2 relaxed atomic loads with zero lock acquisition.
static SPAN: [AtomicUsize; 2] = [AtomicUsize::new(usize::MAX), AtomicUsize::new(0)];
static GENERATION: AtomicU64 = AtomicU64::new(1);

/// Streaming pager windows `(cpu_window_a, window_size, gpu_window_b)` last
/// observed by streamed hooks, used to map Window-A writes into Window-B.
static STREAM_WINDOWS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// Open non-read locks on write-combined heap buffers: `ptr -> (max_end, open_count)`.
static WC_OPEN_LOCKS: std::sync::LazyLock<Mutex<HashMap<usize, (usize, u32)>>> =
    std::sync::LazyLock::new(Default::default);

/// Live range count and total bytes per class, plus per-period skip/upload stats.
static LIVE_RANGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static LIVE_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// `[0]`: `nothing_new` hits, `[1]`: `nothing_new` bytes skipped,
/// `[2]`: `refresh` skipped bytes, `[3]`: `refresh` one-time uploaded bytes,
/// `[4]`: ranges made, `[5]`: ranges ended.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The title's streaming pager CPU/GPU windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamWindows {
    pub cpu: usize,
    pub size: usize,
    pub gpu: usize,
}

impl StreamWindows {
    #[inline]
    pub fn bound(&self, at: usize) -> usize {
        if self.size != 0 && at >= self.cpu && at - self.cpu < self.size {
            at - self.cpu + self.gpu
        } else {
            at
        }
    }
}

fn note_stream_windows(w: StreamWindows) {
    if w.size == 0 {
        return;
    }
    if STREAM_WINDOWS[1].load(Relaxed) == w.size
        && STREAM_WINDOWS[0].load(Relaxed) == w.cpu
        && STREAM_WINDOWS[2].load(Relaxed) == w.gpu
    {
        return;
    }
    STREAM_WINDOWS[0].store(w.cpu, Relaxed);
    STREAM_WINDOWS[2].store(w.gpu, Relaxed);
    STREAM_WINDOWS[1].store(w.size, Relaxed);
}

#[inline]
fn stream_alias(at: usize) -> Option<usize> {
    let size = STREAM_WINDOWS[1].load(Relaxed);
    if size == 0 {
        return None;
    }
    let cpu = STREAM_WINDOWS[0].load(Relaxed);
    let gpu = STREAM_WINDOWS[2].load(Relaxed);
    let w = StreamWindows { cpu, size, gpu };
    let bound = w.bound(at);
    (bound != at).then_some(bound)
}

#[inline]
pub(crate) fn touches(from: usize, to: usize) -> bool {
    from < to && from < SPAN[1].load(Relaxed) && to > SPAN[0].load(Relaxed)
}

/// Whether active final ranges cover the title memory `[from, from + len)`
/// without a gap, `from` named as the CPU does (a Window-A address): the
/// title has finished writing it and will not write it again until a release
/// ends the ranges. A texture's bytes often span several streamed chunks, so
/// the ranges are taken together; a range is asked about at its Window-B
/// alias if Window A maps it there (the pager copies A into B;
/// `streamed_placed` keeps finals at B). False for an empty range, with final
/// ranges untracked, and where no set of them covers it: callers treat that
/// as "not known to be final".
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn whole(from: usize, len: usize) -> bool {
    whole_for(Site::Other, from, len)
}

/// [`whole`] for a named rule ([`Site`]): a miss is recorded, when
/// `VICTORY_FINALS_COVERAGE_LOG=1`, with what the ledger does not cover.
pub(crate) fn whole_for(site: Site, from: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    if !on() {
        coverage::note_miss(site, from, len, false);
        return false;
    }
    let Some(to) = from.checked_add(len) else {
        coverage::note_invalid(site, from, len);
        return false;
    };
    let whole = {
        let (mut at, end) = match stream_alias(from) {
            Some(bound) => (bound, bound.saturating_add(len)),
            None => (from, to),
        };
        let map = finals_read();
        // (Ranges are disjoint and keyed by their start: the one that covers an
        // address is the last one that starts at or before it.)
        loop {
            let Some((_, f)) = map.range(..=at).next_back() else {
                break false;
            };
            if f.start > at || f.end <= at {
                break false;
            }
            at = f.end;
            if at >= end {
                break true;
            }
        }
    };
    if !whole {
        coverage::note_miss(site, from, len, true);
    }
    whole
}

/// The class of the active final ranges that cover `[from, from + len)`
/// without a gap, `from` named as the CPU may name it (a Window-A address;
/// mapped to its Window-B alias as [`streamed_placed`] keeps the ranges
/// there), or `None` if any byte of it is not final.
///
/// A texture's bytes often span several streamed chunks, so the ranges are
/// taken together. `Some(Class::WcHeap)` if any of them is of that class: a
/// write-combined heap buffer is not memory to hand back to the OS
/// (`crate::title_pages`), whatever else covers it. `None` with final ranges
/// untracked, for an empty range, and where no set of them covers it:
/// callers treat that as "not known to be final".
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn whole_class(from: usize, len: usize) -> Option<Class> {
    whole_class_for(Site::Other, from, len)
}

/// [`whole_class`] for a named rule ([`Site`]): a miss is recorded, when
/// `VICTORY_FINALS_COVERAGE_LOG=1`, with what the ledger does not cover.
pub(crate) fn whole_class_for(site: Site, from: usize, len: usize) -> Option<Class> {
    if len == 0 {
        return None;
    }
    if !on() {
        coverage::note_miss(site, from, len, false);
        return None;
    }
    let Some(to) = from.checked_add(len) else {
        coverage::note_invalid(site, from, len);
        return None;
    };
    let class = {
        let (mut at, end) = match stream_alias(from) {
            Some(bound) => match bound.checked_add(len) {
                Some(end) => (bound, end),
                None => {
                    coverage::note_invalid(site, from, len);
                    return None;
                }
            },
            None => (from, to),
        };
        let map = finals_read();
        let mut class = Class::Streamed;
        loop {
            // (Ranges are disjoint and keyed by their start: the one that
            // covers an address is the last one that starts at or before it.)
            let Some((_, f)) = map.range(..=at).next_back() else {
                break None;
            };
            if f.start > at || f.end <= at {
                break None;
            }
            if f.class == Class::WcHeap {
                class = Class::WcHeap;
            }
            at = f.end;
            if at >= end {
                break Some(class);
            }
        }
    };
    if class.is_none() {
        coverage::note_miss(site, from, len, true);
    }
    class
}

fn finals_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Final>>> {
    FINALS.read().unwrap_or_else(|e| e.into_inner())
}

fn finals_write() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Final>>> {
    FINALS.write().unwrap_or_else(|e| e.into_inner())
}

/// Zero-allocation overlap check before allocating a `Vec` or taking a write lock.
#[inline]
fn has_overlap(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> bool {
    map.range(..to).next_back().is_some_and(|(_, f)| f.end > from)
}

fn overlapping(map: &BTreeMap<usize, Arc<Final>>, from: usize, to: usize) -> Vec<Arc<Final>> {
    if !has_overlap(map, from, to) {
        return Vec::new();
    }
    let mut v: Vec<Arc<Final>> = map
        .range(..to)
        .rev()
        .take_while(|(_, f)| f.end > from)
        .map(|(_, f)| f.clone())
        .collect();
    v.reverse();
    v
}

fn end_in(map: &mut BTreeMap<usize, Arc<Final>>, from: usize, to: usize) {
    let gone = overlapping(map, from, to);
    for f in gone {
        if map.remove(&f.start).is_some() {
            let c = f.class as usize;
            LIVE_RANGES[c].fetch_sub(1, Relaxed);
            LIVE_BYTES[c].fetch_sub((f.end - f.start) as u64, Relaxed);
            STATS[5].fetch_add(1, Relaxed);
        }
    }
}

/// Registers `[start, end)` as final under `class` with a fresh generation,
/// replacing any overlapping final range.
pub(crate) fn make(class: Class, start: usize, end: usize, origin: usize) -> u64 {
    if !on() || start >= end {
        return 0;
    }
    let generation = GENERATION.fetch_add(1, Relaxed);
    let mut map = finals_write();
    end_in(&mut map, start, end);
    map.insert(
        start,
        Arc::new(Final {
            start,
            end,
            generation,
            class,
            origin,
        }),
    );
    let c = class as usize;
    LIVE_RANGES[c].fetch_add(1, Relaxed);
    LIVE_BYTES[c].fetch_add((end - start) as u64, Relaxed);
    STATS[4].fetch_add(1, Relaxed);
    SPAN[0].fetch_min(start, Relaxed);
    SPAN[1].fetch_max(end, Relaxed);
    coverage::made(
        if class == Class::WcHeap { coverage::MadeBy::WcHeap } else { coverage::MadeBy::Fill },
        1,
    );
    generation
}

/// Ends any final range overlapping `[from, to)`.
pub(crate) fn end(from: usize, to: usize) {
    if !touches(from, to) {
        return;
    }
    if !has_overlap(&finals_read(), from, to) {
        return;
    }
    end_in(&mut finals_write(), from, to);
}

/// Ends any final ranges of `class` whose `origin` equals `origin`.
pub(crate) fn end_origin(class: Class, origin: usize) {
    if origin == 0 || !touches(origin, usize::MAX) {
        return;
    }
    let has_any = finals_read()
        .range(origin..)
        .take_while(|(_, f)| f.class == class && f.origin == origin)
        .next()
        .is_some();
    if !has_any {
        return;
    }
    let mut map = finals_write();
    let starts: Vec<usize> = map
        .range(origin..)
        .take_while(|(_, f)| f.class == class && f.origin == origin)
        .map(|(&s, _)| s)
        .collect();
    for s in starts {
        if let Some(f) = map.remove(&s) {
            let c = f.class as usize;
            LIVE_RANGES[c].fetch_sub(1, Relaxed);
            LIVE_BYTES[c].fetch_sub((f.end - f.start) as u64, Relaxed);
            STATS[5].fetch_add(1, Relaxed);
        }
    }
}

/// Called whenever the layer writes into or reallocates title memory
/// `[at, at + len)` (storage reads, GPU copy-backs, title copies, Heap 0/2
/// alloc/free). Invalidates both `at` and its Window-B alias if in Window A.
pub(crate) fn written(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let to = at.saturating_add(len);
    end(at, to);
    if let Some(bound) = stream_alias(at) {
        end(bound, bound.saturating_add(len));
    }
}

/// Batched invalidation for soft-page writes, remaps, and view opens (`soft::note_as`).
/// Takes zero locks when disabled or when none of `pages` (nor their Window-B aliases) overlaps `SPAN`.
pub(crate) fn end_pages(pages: &[usize], page_size: usize) {
    if !on() || pages.is_empty() || page_size == 0 {
        return;
    }
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for &page in pages {
        let Some(at) = page.checked_mul(page_size) else {
            continue;
        };
        let to = at.saturating_add(page_size);
        if touches(at, to) {
            spans.push((at, to));
        }
        if let Some(bound) = stream_alias(at) {
            let bto = bound.saturating_add(page_size);
            if touches(bound, bto) {
                spans.push((bound, bto));
            }
        }
    }
    if spans.is_empty() {
        return;
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let any = {
        let map = finals_read();
        merged.iter().any(|&(a, b)| has_overlap(&map, a, b))
    };
    if !any {
        return;
    }
    let mut map = finals_write();
    for &(a, b) in &merged {
        end_in(&mut map, a, b);
    }
}

/// Streamed resource placement hook: physical chunks `(window_a_addr, size)`
/// finished loading and are now final at their Window-B GPU addresses.
/// Batches all chunks under a single `FINALS.write()` lock.
pub fn streamed_placed(windows: StreamWindows, chunks: &[(usize, usize)]) {
    if !on() || chunks.is_empty() {
        return;
    }
    note_stream_windows(windows);
    let mut map = finals_write();
    let mut min_start = usize::MAX;
    let mut max_end = 0usize;
    let mut added = 0u64;
    let mut added_bytes = 0u64;
    for &(title, size) in chunks {
        if title == 0 || size == 0 {
            continue;
        }
        let start = windows.bound(title);
        let Some(end_addr) = start.checked_add(size) else {
            continue;
        };
        let generation = GENERATION.fetch_add(1, Relaxed);
        end_in(&mut map, start, end_addr);
        map.insert(
            start,
            Arc::new(Final {
                start,
                end: end_addr,
                generation,
                class: Class::Streamed,
                origin: title,
            }),
        );
        min_start = min_start.min(start);
        max_end = max_end.max(end_addr);
        added += 1;
        added_bytes += size as u64;
    }
    drop(map);
    if added > 0 {
        let c = Class::Streamed as usize;
        LIVE_RANGES[c].fetch_add(added, Relaxed);
        LIVE_BYTES[c].fetch_add(added_bytes, Relaxed);
        STATS[4].fetch_add(added, Relaxed);
        SPAN[0].fetch_min(min_start, Relaxed);
        SPAN[1].fetch_max(max_end, Relaxed);
    }
    coverage::made(coverage::MadeBy::Placement, added);
}

/// Streamed chunk release hook: ends any final range over the released chunk.
pub fn streamed_released(windows: StreamWindows, title: usize, size: usize) {
    note_stream_windows(windows);
    if title == 0 {
        return;
    }
    let start = windows.bound(title);
    end(start, start.saturating_add(size.max(1)));
}

/// Batched streamed resource-map release under a single `FINALS.write()` lock.
pub fn streamed_released_batch(windows: StreamWindows, chunks: &[(usize, usize)]) {
    note_stream_windows(windows);
    if chunks.is_empty() {
        return;
    }
    let any = {
        let map = finals_read();
        chunks.iter().any(|&(title, size)| {
            if title == 0 {
                return false;
            }
            let start = windows.bound(title);
            let to = start.saturating_add(size.max(1));
            touches(start, to) && has_overlap(&map, start, to)
        })
    };
    if !any {
        return;
    }
    let mut map = finals_write();
    for &(title, size) in chunks {
        if title == 0 {
            continue;
        }
        let start = windows.bound(title);
        end_in(&mut map, start, start.saturating_add(size.max(1)));
    }
}

/// Vertex-copy fill hook: the title finished refilling `[memory, memory + len)`
/// in the pager's window; give it a fresh final generation so `Shadow` copies
/// the updated vertices once.
pub fn streamed_filled(windows: StreamWindows, memory: usize, len: usize) {
    if !on() || memory == 0 || len == 0 {
        return;
    }
    note_stream_windows(windows);
    let start = windows.bound(memory);
    if let Some(end) = start.checked_add(len) {
        make(Class::Streamed, start, end, memory);
    }
}

/// Write-combined heap buffer `tex_lock` succeeded with `mode` (`1` read,
/// `2` write, `3` rw, `4` discard, `5` no-overwrite). Any non-read lock
/// immediately ends active final ranges over `[ptr, ptr + size)` and records
/// an open lock keyed by `ptr` so matching `wc_unlocking` only finalizes when
/// the last opener closes a plain write lock (`mode == 2`).
pub fn wc_locked(ptr: usize, size: usize, mode: u8) {
    if !on() || ptr == 0 || size == 0 || mode == 1 {
        return;
    }
    let Some(end_addr) = ptr.checked_add(size) else {
        return;
    };
    #[cfg(windows)]
    if !crate::watch::write_combined(ptr, end_addr) {
        return;
    }
    end(ptr, end_addr);
    let mut locks = WC_OPEN_LOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = locks.entry(ptr).or_insert((end_addr, 0));
    entry.0 = entry.0.max(end_addr);
    entry.1 += 1;
}

/// Write-combined heap buffer `tex_unlock`: when closing the last open lock
/// on `ptr` that `wc_locked` observed, and `mode == 2`, marks the clamped
/// `[ptr, ptr + size) ∩ [origin, origin + origin_len)` final with a new
/// generation.
pub fn wc_unlocking(ptr: usize, size: usize, mode: u8, origin: usize, origin_len: usize) {
    if !on() || ptr == 0 || size == 0 || mode == 1 {
        return;
    }
    let Some(lock_end) = ptr.checked_add(size) else {
        return;
    };
    #[cfg(windows)]
    if !crate::watch::write_combined(ptr, lock_end) {
        return;
    }
    let closed_last = {
        let mut locks = WC_OPEN_LOCKS.lock().unwrap_or_else(|e| e.into_inner());
        match locks.get_mut(&ptr) {
            Some((_, count)) if *count > 1 => {
                *count -= 1;
                false
            }
            Some(_) => {
                locks.remove(&ptr);
                true
            }
            None => false,
        }
    };
    if !closed_last || mode != 2 || origin == 0 || origin_len == 0 {
        return;
    }
    let start = ptr.max(origin);
    let end_addr = lock_end.min(origin.saturating_add(origin_len));
    if start >= end_addr {
        return;
    }
    #[cfg(windows)]
    if !crate::watch::write_combined(start, end_addr) {
        return;
    }
    make(Class::WcHeap, start, end_addr, origin);
}

/// Write-combined heap buffer release (`gbuf_release` / `gbuf_release_parts`):
/// drops any open-lock tracking and ends final ranges for this allocation.
pub fn wc_released(memory: usize, len: usize) {
    if memory == 0 {
        return;
    }
    {
        let mut locks = WC_OPEN_LOCKS.lock().unwrap_or_else(|e| e.into_inner());
        if len > 0 {
            let rel_end = memory.saturating_add(len);
            locks.retain(|&ptr, &mut (lock_end, _)| !(ptr < rel_end && lock_end > memory));
        } else {
            locks.remove(&memory);
        }
    }
    end_origin(Class::WcHeap, memory);
    if len > 0 {
        end(memory, memory.saturating_add(len));
    }
}

/// Per-`Shadow` record of which sub-ranges of which final-range generations
/// this host copy has already synced from title memory.
#[derive(Default)]
pub(crate) struct Held {
    any: AtomicBool,
    ranges: Mutex<BTreeMap<usize, (u64, Vec<(usize, usize)>)>>,
}

impl Held {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<usize, (u64, Vec<(usize, usize)>)>> {
        self.ranges.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mark(&self, f: &Final, a: usize, b: usize) {
        let mut held = self.lock();
        let entry = held.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
        if entry.0 != f.generation {
            return;
        }
        let parts = &mut entry.1;
        parts.push((a, b));
        parts.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::with_capacity(parts.len());
        for &(x, y) in parts.iter() {
            match joined.last_mut() {
                Some(last) if x <= last.1 => last.1 = last.1.max(y),
                _ => joined.push((x, y)),
            }
        }
        *parts = joined;
        self.any.store(true, Release);
    }
}

/// Returns the sub-ranges of `[a, b)` not covered by sorted disjoint `parts`.
fn missing(parts: &[(usize, usize)], a: usize, b: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = a;
    for &(x, y) in parts {
        if y <= at {
            continue;
        }
        if x >= b {
            break;
        }
        if x > at {
            out.push((at, x));
        }
        at = at.max(y);
        if at >= b {
            break;
        }
    }
    if at < b {
        out.push((at, b));
    }
    out
}

/// Fast read-only check for `Shadow::nothing_new` / `nothing_new_fast`: returns
/// `true` iff the entire `[from, to)` is covered by active final range(s) that
/// `held` has already synced at their current generation(s).
pub(crate) fn is_held(held: &Held, from: usize, to: usize) -> bool {
    if !held.any.load(Acquire) || !touches(from, to) {
        return false;
    }
    let map = finals_read();
    // Zero-allocation fast path: a single final range covers all of [from, to)
    // (the 99% case for streamed vertex/index buffers).
    if let Some((_, f)) = map.range(..=from).next_back()
        && f.end >= to
    {
        let h = held.lock();
        let ok = matches!(
            h.get(&f.start),
            Some((generation, parts)) if *generation == f.generation && missing(parts, from, to).is_empty()
        );
        if ok {
            STATS[0].fetch_add(1, Relaxed);
            STATS[1].fetch_add((to - from) as u64, Relaxed);
        }
        return ok;
    }
    let finals = overlapping(&map, from, to);
    if finals.is_empty() {
        return false;
    }
    // Verify `finals` covers `[from, to)` with zero gaps before locking `held`.
    let mut at = from;
    for f in &finals {
        if f.start > at {
            return false;
        }
        at = at.max(f.end.min(to));
        if at >= to {
            break;
        }
    }
    if at < to {
        return false;
    }
    let h = held.lock();
    for f in &finals {
        let (a, b) = (f.start.max(from), f.end.min(to));
        match h.get(&f.start) {
            Some((generation, parts)) if *generation == f.generation && missing(parts, a, b).is_empty() => {}
            _ => return false,
        }
    }
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add((to - from) as u64, Relaxed);
    true
}

/// Brings `[from, to)` up to date if — and ONLY if — the entire `[from, to)`
/// is covered by active final range(s) with zero non-final gaps.
///
/// Mixed ranges (part final, part plain) return `None` so the caller runs its
/// normal whole-range `watch::writes` refresh ONCE instead of splitting the
/// refresh into unaligned sub-gaps that shatter `Shadow::ranged` and leave
/// partial 64 KiB boundary pages unmarked in `Shadow::copied`.
pub(crate) fn refresh_whole(
    held: &Held,
    from: usize,
    to: usize,
    mut copy: impl FnMut(usize, usize) -> usize,
) -> Option<usize> {
    if !touches(from, to) {
        return None;
    }
    // Zero-allocation fast path: one final range covers all of [from, to).
    let single = {
        let map = finals_read();
        if let Some((_, f)) = map.range(..=from).next_back()
            && f.end >= to
        {
            Some(Ok(f.clone()))
        } else {
            let finals = overlapping(&map, from, to);
            if finals.is_empty() {
                None
            } else {
                let mut at = from;
                for f in &finals {
                    if f.start > at {
                        return None;
                    }
                    at = at.max(f.end.min(to));
                    if at >= to {
                        break;
                    }
                }
                if at < to {
                    return None;
                }
                Some(Err(finals))
            }
        }
    }?;

    match single {
        Ok(f) => {
            let (wanted, skipped_bytes) = {
                let mut h = held.lock();
                if h.len() > 64 {
                    h.retain(|&start, _| !(from <= start && start < to) || start == f.start);
                }
                let entry = h.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
                if entry.0 != f.generation {
                    *entry = (f.generation, Vec::new());
                }
                let wanted = missing(&entry.1, from, to);
                let taking: usize = wanted.iter().map(|r| r.1 - r.0).sum();
                (wanted, (to - from).saturating_sub(taking))
            };
            let mut copied = 0usize;
            for &(a, b) in &wanted {
                copied += copy(a, b);
                held.mark(&f, a, b);
            }
            if skipped_bytes > 0 {
                STATS[2].fetch_add(skipped_bytes as u64, Relaxed);
            }
            if copied > 0 {
                STATS[3].fetch_add(copied as u64, Relaxed);
            }
            Some(copied)
        }
        Err(finals) => {
            let mut upload: Vec<(usize, usize, &Arc<Final>)> = Vec::new();
            let mut skipped_bytes = 0usize;
            {
                let mut h = held.lock();
                h.retain(|&start, (generation, _)| {
                    !(from <= start && start < to)
                        || finals.iter().any(|f| f.start == start && f.generation == *generation)
                });
                for f in &finals {
                    let (a, b) = (f.start.max(from), f.end.min(to));
                    let entry = h.entry(f.start).or_insert_with(|| (f.generation, Vec::new()));
                    if entry.0 != f.generation {
                        *entry = (f.generation, Vec::new());
                    }
                    let wanted = missing(&entry.1, a, b);
                    let taking: usize = wanted.iter().map(|r| r.1 - r.0).sum();
                    skipped_bytes += (b - a).saturating_sub(taking);
                    upload.extend(wanted.into_iter().map(|(x, y)| (x, y, f)));
                }
            }
            let mut copied = 0usize;
            for &(a, b, f) in &upload {
                copied += copy(a, b);
                held.mark(f, a, b);
            }
            if skipped_bytes > 0 {
                STATS[2].fetch_add(skipped_bytes as u64, Relaxed);
            }
            if copied > 0 {
                STATS[3].fetch_add(copied as u64, Relaxed);
            }
            Some(copied)
        }
    }
}

/// Logs per-frame final-range savings on the periodic stats line.
pub(crate) fn line(frames: f64) {
    // (Before the early returns: the coverage line must still be said when no
    // range is live, which is exactly the "ledger does not contain the pages"
    // case.)
    coverage::line(frames);
    if !on() || frames <= 0.0 {
        return;
    }
    let s = STATS.each_ref().map(|c| c.swap(0, Relaxed) as f64);
    let live_s = LIVE_RANGES[Class::Streamed as usize].load(Relaxed);
    let live_s_mb = LIVE_BYTES[Class::Streamed as usize].load(Relaxed) as f64 / (1024.0 * 1024.0);
    let live_w = LIVE_RANGES[Class::WcHeap as usize].load(Relaxed);
    let live_w_mb = LIVE_BYTES[Class::WcHeap as usize].load(Relaxed) as f64 / (1024.0 * 1024.0);
    if live_s + live_w == 0 && s[0] + s[2] + s[3] + s[4] <= 0.0 {
        return;
    }
    tracing::info!(
        target: victory_core::logging::STATS_TARGET,
        "event-driven final ranges (VICTORY_FINALS=1): live streamed {} ({:.1} MB), wc-heap {} ({:.1} MB) | per frame: nothing_new hits {:.0} ({:.1} MB skipped), refresh skipped {:.1} MB, one-time uploaded {:.2} MB, made {:.1}, ended {:.1}",
        live_s,
        live_s_mb,
        live_w,
        live_w_mb,
        s[0] / frames,
        s[1] / (1024.0 * 1024.0) / frames,
        s[2] / (1024.0 * 1024.0) / frames,
        s[3] / (1024.0 * 1024.0) / frames,
        s[4] / frames,
        s[5] / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pager's windows (Window A -> Window B) are one per process: the
    /// tests that place streamed chunks take turns, so one does not move the
    /// windows under another's `whole` (which maps through them).
    fn streamed_turns() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn streamed_and_wcheap_final_lifecycle() {
        let _turn = streamed_turns();
        // Use a high synthetic address range disjoint from any real heap.
        let win_a = 0x7000_0000_0000usize;
        let win_b = 0x7100_0000_0000usize;
        let wins = StreamWindows { cpu: win_a, size: 0x1000_0000, gpu: win_b };
        let chunk_a = win_a + 0x10_0000;
        let chunk_b = win_b + 0x10_0000;
        let len = 0x4000usize;

        streamed_placed(wins, &[(chunk_a, len)]);
        let held = Held::default();
        assert!(!is_held(&held, chunk_b, chunk_b + len));

        // Partial / mixed coverage returns `None` so callers keep whole-range
        // `watch::writes` / `Shadow::ranged` intact instead of splitting gaps.
        assert!(refresh_whole(&held, chunk_b - 0x1000, chunk_b + len, |_, _| panic!("must not split")).is_none());
        assert!(refresh_whole(&held, chunk_b, chunk_b + len + 0x1000, |_, _| panic!("must not split")).is_none());

        // First whole-covered refresh copies once.
        let mut copies = Vec::new();
        let copied = refresh_whole(&held, chunk_b, chunk_b + len, |a, b| {
            copies.push((a, b));
            b - a
        })
        .unwrap();
        assert_eq!(copied, len);
        assert_eq!(copies, vec![(chunk_b, chunk_b + len)]);

        // Now `is_held` returns true and a second refresh copies 0 bytes.
        assert!(is_held(&held, chunk_b, chunk_b + len));
        let copied2 = refresh_whole(&held, chunk_b, chunk_b + len, |_, _| panic!("should not copy")).unwrap();
        assert_eq!(copied2, 0);

        // A write to Window A invalidates the corresponding Window B final range.
        written(chunk_a + 0x100, 0x100);
        assert!(!is_held(&held, chunk_b, chunk_b + len));

        // Soft-page batched invalidation (`end_pages`) ends overlapping ranges.
        streamed_placed(wins, &[(chunk_a, len)]);
        assert_eq!(refresh_whole(&held, chunk_b, chunk_b + len, |a, b| b - a), Some(len));
        assert!(is_held(&held, chunk_b, chunk_b + len));
        end_pages(&[chunk_b / 0x1_0000], 0x1_0000);
        assert!(!is_held(&held, chunk_b, chunk_b + len));

        // WC heap lock/unlock lifecycle: nested write locks only finalize on last unlock.
        let wc_ptr = 0x7200_0000_0000usize;
        let wc_len = 0x2000usize;
        #[cfg(windows)]
        crate::watch::title_memory_write_combined(wc_ptr, 0x1_0000);
        wc_locked(wc_ptr, wc_len, 2);
        wc_locked(wc_ptr, wc_len, 2);
        wc_unlocking(wc_ptr, wc_len, 2, wc_ptr, wc_len);
        assert!(refresh_whole(&held, wc_ptr, wc_ptr + wc_len, |_, _| 0).is_none());
        wc_unlocking(wc_ptr, wc_len, 2, wc_ptr, wc_len);
        let copied3 = refresh_whole(&held, wc_ptr, wc_ptr + wc_len, |a, b| b - a).unwrap();
        assert_eq!(copied3, wc_len);
        assert!(is_held(&held, wc_ptr, wc_ptr + wc_len));

        // Re-opening a write lock immediately invalidates the final range.
        wc_locked(wc_ptr, wc_len, 2);
        assert!(!is_held(&held, wc_ptr, wc_ptr + wc_len));
        wc_released(wc_ptr, wc_len);
    }

    /// `whole` answers for exactly the range the active final ranges cover,
    /// taken together across a texture's several chunks, at both the Window-A
    /// address the CPU names and its Window-B alias; a copy of that range may
    /// be let go (its bytes can be read again), and after the title writes it
    /// the answer is no (its old bytes are no longer there).
    #[test]
    fn a_final_range_covers_what_a_copy_may_be_read_again_for() {
        let _turn = streamed_turns();
        let (win_a, win_b) = (0x7300_0000_0000usize, 0x7400_0000_0000usize);
        let wins = StreamWindows { cpu: win_a, size: 0x1000_0000, gpu: win_b };
        let at_a = win_a + 0x20_0000;
        let at_b = win_b + 0x20_0000;
        let len = 0x8000usize;
        // A texture's bytes often span several streamed chunks: two adjacent
        // ones cover it together.
        streamed_placed(wins, &[(at_a, len / 2), (at_a + len / 2, len / 2)]);

        // The whole of it, and no more, is final.
        assert!(whole(at_a, len));
        assert!(whole(at_b, len));
        assert!(whole(at_a + 0x100, len - 0x100));
        assert!(!whole(at_a, len + 1));
        assert!(!whole(at_a - 1, len));
        assert!(!whole(at_a + len, 0x100));
        assert!(!whole(at_a, 0));

        // A gap between two final ranges is not covered.
        let gap_a = at_a + 0x1_0000;
        streamed_placed(wins, &[(gap_a, 0x2000), (gap_a + 0x3000, 0x2000)]);
        assert!(!whole(gap_a, 0x5000));
        assert!(whole(gap_a, 0x2000));
        streamed_released(wins, gap_a, 0x5000);

        // A title write over it ends the range: the copy's old bytes are not
        // what the title has any more, so a release may not call them final.
        written(at_a + 0x1000, 0x1000);
        assert!(!whole(at_a, len));
        assert!(!whole(at_a + 0x800, 0x100));

        // A new placement (the title filling it again) makes it final anew.
        streamed_filled(wins, at_a, len);
        assert!(whole(at_a, len));
        streamed_released(wins, at_a, len);
    }

    /// The fallback: after a rewrite, a read of title memory returns the new
    /// bytes, which is what a host copy let go for is made from again.
    #[test]
    #[cfg(windows)]
    fn after_a_rewrite_a_read_of_title_memory_is_the_new_bytes() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: a fresh allocation of four pages, ours alone.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 4 * 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as *mut u8;
        assert!(!at.is_null(), "a page of title memory for the test");
        let len = 0x2000usize;
        // SAFETY: inside the allocation.
        unsafe { at.write_bytes(b'A', len) };
        let final_at = at as usize;
        make(Class::Streamed, final_at, final_at + len, final_at);
        assert!(whole(final_at, len));
        let read = |at: *const u8, len: usize| {
            let mut bytes = vec![0u8; len];
            assert!(crate::host::read_into(at, &mut bytes), "title memory is mapped");
            bytes
        };
        assert!(read(at, len).iter().all(|&b| b == b'A'), "the copy's bytes, read again");

        // The title rewrites it: the range is no longer final, and what a read
        // gives is the new bytes (a copy made again is filled from them).
        // SAFETY: inside the allocation.
        unsafe { at.write_bytes(b'B', len) };
        written(final_at, len);
        assert!(!whole(final_at, len), "a rewritten range is not final");
        assert!(read(at, len).iter().all(|&b| b == b'B'), "a read after the rewrite is the new bytes");

        // SAFETY: the allocation above, released once.
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
    }

    /// `whole_class` answers for exactly what active final ranges cover,
    /// taken together across several chunks, and names write-combined heap
    /// memory as such however the rest is covered; a gap, a byte outside, an
    /// empty range and a released range are `None`.
    #[test]
    fn a_covered_range_reports_its_class() {
        // Outside the pager's windows another test sets (0x7000_0000_0000 +
        // 0x1000_0000): no Window-A alias of it is mapped.
        let at = 0x7600_0000_0000usize;
        make(Class::Streamed, at, at + 0x8000, at);
        assert_eq!(whole_class(at, 0x8000), Some(Class::Streamed));
        assert_eq!(whole_class(at + 0x100, 0x100), Some(Class::Streamed));
        assert_eq!(whole_class(at, 0x8001), None);
        assert_eq!(whole_class(at - 1, 1), None);
        assert_eq!(whole_class(at, 0), None);

        // A texture's bytes span chunks: two adjacent ones cover it together.
        make(Class::Streamed, at + 0x8000, at + 0x1_0000, at);
        assert_eq!(whole_class(at, 0x1_0000), Some(Class::Streamed));

        // A WC-heap range over part of it makes the whole answer say so: the
        // streamed ranges it replaced are gone, so the prefix is placed again.
        make(Class::WcHeap, at + 0x4000, at + 0xc000, at);
        make(Class::Streamed, at, at + 0x4000, at);
        assert_eq!(whole_class(at, 0xc000), Some(Class::WcHeap));
        assert_eq!(whole_class(at, 0xd000), None);

        // An ended range (the title wrote it, or released it) is not final.
        written(at, 0x1_0000);
        assert_eq!(whole_class(at, 0x100), None);
    }
}
