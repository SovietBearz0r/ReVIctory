//! The title's pages behind a streamed texture, given back to Windows once the
//! texture's upload is final (`VICTORY_TITLE_PAGE_DISCARD`; on unless `0`).
//!
//! A streamed texture's bytes lie in title memory that the title's streaming
//! pager has finished filling: active final ranges cover them
//! ([`crate::finals`]), so the title does not write them again until it
//! releases them (which ends the ranges). The layer reads them once for the
//! upload ([`crate::texture`]'s staging buffer keeps what was read); after
//! that, nothing of the layer needs them again until the title writes them or
//! a texture is hashed again. Keeping them in the process's working set then
//! only holds RAM: `VirtualUnlock` releases pages that are not locked from the
//! working set (its documented behaviour, and it discards no bytes), so a
//! later read of them faults them in again from where the OS kept them — the
//! file for a view of one, the paging file for a page of one of the title's
//! sections. The mapping and the texture stay.
//!
//! Only the safe subset is given back. A page must be
//!
//! 1. **covered by active final ranges** ([`crate::finals::whole_class`],
//!    taken across the several streamed chunks a texture's bytes span);
//! 2. **not write-combined** (neither its final range's class nor its
//!    protection, nor a range the title asked to be write-combined — the
//!    title's CPU reads some of that memory again);
//! 3. **not mapped for a GPU write** (no heap opened over title memory
//!    ([`crate::inplace::place_part`], [`crate::port::place_in`]), and not in
//!    the pool the title leaves to its GPU alone ([`crate::watch`]) — a page
//!    the card reads or writes must stay resident: a DMA engine cannot fault
//!    it back in);
//! 4. **not held by an unfinished copy** ([`hold`], taken by a texture refresh
//!    reading the page now, whatever its thread);
//! 5. **backed by a page the OS can bring back after a fault**: a view of a
//!    file or of one of the title's physical-page sections (pagefile-backed).
//!    Private memory — the title's own heaps — and program images are refused
//!    and counted: giving those back trades RAM for paging-file I/O that the
//!    layer cannot bound, which is not what this switch is for.
//!
//! Everything else is refused and counted by reason, and the line below is
//! printed with the other statistics once a second. `VICTORY_TITLE_PAGE_DISCARD=0`
//! turns the give-back off: nothing is looked at and no state is kept.
//!
//! The address of a page is the title's own (a Window-B GPU address for a
//! streamed texture): that is the view the layer and the title read, and the
//! one whose pages are in this process's working set. A page the runtime's
//! table shows without a view of it there (`VICTORY_SOFT_PAGES`) has nothing
//! resident at that address and is counted as not there: the streaming path
//! that maps views of the pager's chunks is the one this gives back for
//! (docs/streaming-paths.md).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::finals::Class;

/// The pages of the streaming pager, the guards and the runtime's table.
const PAGE: usize = crate::watch::PAGE;

/// Whether title pages are given back: `VICTORY_TITLE_PAGE_DISCARD`, on
/// unless `0`. With final ranges untracked (`VICTORY_FINALS`) nothing is
/// known to be final, and every page is refused as not final.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TITLE_PAGE_DISCARD").is_none_or(|v| v != "0");
        if on && crate::finals::on() {
            tracing::info!(
                "title page give-back on: the pages of title memory behind a streamed texture's finished upload are \
                 released from the working set once final ranges cover them, and a later read faults them back in \
                 (VICTORY_TITLE_PAGE_DISCARD=0 turns it off)"
            );
        } else if on {
            tracing::info!(
                "title page give-back: final ranges are not tracked, so no page is known to be final and nothing is \
                 given back (VICTORY_FINALS=1 tracks them; VICTORY_TITLE_PAGE_DISCARD=0 turns this off)"
            );
        }
        on
    })
}

/// What backs the page whose address is asked about: [`Region::query`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Backing {
    /// A view of a file: after a fault the OS reads it from the file again.
    File,
    /// A view of one of the title's physical-page sections (pagefile-backed):
    /// after a fault the OS reads it from the paging file again.
    Section,
    /// Committed private memory: one of the title's own heaps.
    Private,
    /// An image: the title's code and its file's data.
    Image,
    /// Nothing committed there (free, reserved, decommitted, or a guard).
    None,
}

/// Why a page is not given back, in the line's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Refusal {
    /// No active final range covers the whole page.
    NotFinal = 0,
    /// Write-combined memory, by its final range's class or its protection.
    WriteCombined = 1,
    /// Mapped for a GPU write: a heap over title memory, or the GPU's own pool.
    MappedForWrite = 2,
    /// An unfinished copy holds it ([`hold`]).
    Held = 3,
    /// Private memory or an image: not a page the OS can bring back as it was.
    NotFileBacked = 4,
    /// Nothing is committed at the address.
    NotThere = 5,
}

impl Refusal {
    /// Every reason, in the line's order.
    pub(crate) const ALL: [Refusal; 6] = [
        Refusal::NotFinal,
        Refusal::WriteCombined,
        Refusal::MappedForWrite,
        Refusal::Held,
        Refusal::NotFileBacked,
        Refusal::NotThere,
    ];

    /// The reason as the line names it.
    pub(crate) const fn text(self) -> &'static str {
        match self {
            Refusal::NotFinal => "not final",
            Refusal::WriteCombined => "write-combined",
            Refusal::MappedForWrite => "mapped for a GPU write",
            Refusal::Held => "held by a copy",
            Refusal::NotFileBacked => "not file-backed",
            Refusal::NotThere => "not there",
        }
    }
}

/// What the layer knows of one page, for the pure decision [`decide`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Facts {
    /// The class of the final ranges covering it; `None`: not all final.
    pub(crate) final_class: Option<Class>,
    /// Write-combined by its protection or a range the title asked for.
    pub(crate) write_combined: bool,
    /// A GPU write may reach it: a heap over title memory, or the GPU's pool.
    pub(crate) gpu_writes: bool,
    /// An unfinished copy reads it now.
    pub(crate) held: bool,
    /// What is committed at the address.
    pub(crate) backing: Backing,
}

/// Whether the page `facts` describe is one of the safe subset to give back:
/// the decision alone, with no question to the OS and no state.
pub(crate) fn decide(facts: &Facts) -> Result<(), Refusal> {
    match facts.final_class {
        None => return Err(Refusal::NotFinal),
        // A write-combined heap buffer: the title's CPU reads some of it again.
        Some(Class::WcHeap) => return Err(Refusal::WriteCombined),
        Some(Class::Streamed) => {}
    }
    if facts.write_combined {
        return Err(Refusal::WriteCombined);
    }
    if facts.gpu_writes {
        return Err(Refusal::MappedForWrite);
    }
    if facts.held {
        return Err(Refusal::Held);
    }
    match facts.backing {
        Backing::File | Backing::Section => Ok(()),
        Backing::Private | Backing::Image => Err(Refusal::NotFileBacked),
        Backing::None => Err(Refusal::NotThere),
    }
}

/// What has been looked at and given back: the pure counters, one set since
/// the last line and one since the start ([`line`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Uploads whose title pages were offered (one give-back call each).
    pub(crate) uploads: u64,
    /// Pages (64 KiB) released from the working set.
    pub(crate) pages: u64,
    /// Their bytes.
    pub(crate) bytes: u64,
    /// Pages that were already out of the working set: nothing to give back.
    pub(crate) already_out: u64,
    /// Pages whose `VirtualUnlock` failed for a reason other than not locked.
    pub(crate) failed: u64,
    /// Pages refused, by [`Refusal`]'s numbers.
    pub(crate) refused: [u64; 6],
}

impl Counts {
    /// Nothing looked at and nothing given back: no line.
    pub(crate) fn quiet(&self) -> bool {
        self.uploads == 0
            && self.pages == 0
            && self.already_out == 0
            && self.failed == 0
            && self.refused.iter().all(|&n| n == 0)
    }

    /// Counts `n` more pages refused for `reason`.
    pub(crate) fn refuse(&mut self, reason: Refusal, n: u64) {
        self.refused[reason as usize] += n;
    }

    /// Counts `n` pages of `bytes` given back.
    pub(crate) fn give(&mut self, pages: u64, bytes: u64) {
        self.pages += pages;
        self.bytes += bytes;
    }

    /// Adds another set into this one.
    pub(crate) fn add(&mut self, other: &Counts) {
        self.uploads += other.uploads;
        self.pages += other.pages;
        self.bytes += other.bytes;
        self.already_out += other.already_out;
        self.failed += other.failed;
        for (mine, theirs) in self.refused.iter_mut().zip(&other.refused) {
            *mine += theirs;
        }
    }

    /// The line: this second's counts, and the totals since the start.
    pub(crate) fn text(&self, total: &Counts, frames: f64) -> String {
        let mb = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
        let refused: Vec<String> = Refusal::ALL
            .iter()
            .map(|reason| format!("{} {}", self.refused[*reason as usize], reason.text()))
            .collect();
        format!(
            "title page give-back (VICTORY_TITLE_PAGE_DISCARD) this second ({frames:.0} frames): {} pages of 64 KiB \
             ({:.1} MB) released from the working set of {} uploads of streamed textures; {} already out; {} the host \
             refused; refused: {}; since the start {} pages ({:.1} MB) in {} uploads",
            self.pages,
            mb(self.bytes),
            self.uploads,
            self.already_out,
            self.failed,
            refused.join(", "),
            total.pages,
            mb(total.bytes),
            total.uploads,
        )
    }
}

/// Since the last line, and since the start.
static COUNTS: Mutex<Counts> = Mutex::new(Counts {
    uploads: 0,
    pages: 0,
    bytes: 0,
    already_out: 0,
    failed: 0,
    refused: [0; 6],
});
static TOTAL: Mutex<Counts> = Mutex::new(Counts {
    uploads: 0,
    pages: 0,
    bytes: 0,
    already_out: 0,
    failed: 0,
    refused: [0; 6],
});

/// Adds one give-back's counts to both sets.
fn add(counts: &Counts) {
    let mut since = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    since.add(counts);
    drop(since);
    let mut total = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    total.add(counts);
}

/// Logs what was given back and refused since the last call, once a second
/// with the other statistics (the callers' cadence). Quiet when no upload was
/// offered a page.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let since = {
        let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *counts)
    };
    if since.quiet() {
        return;
    }
    let total = *TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    tracing::info!(
        target: victory_core::logging::STATS_TARGET,
        "{}",
        since.text(&total, frames)
    );
}

/// The title memory `[at, at + len)` behind a streamed texture whose upload
/// the layer has finished: offer every page of it that is in the safe subset
/// (see the module's notes) to the OS, which releases it from the working set
/// and brings it back on the next read.
///
/// Called once per upload whose staging buffer was filled from title memory
/// (`crate::texture::PreludeUpload::finish_refresh`): the staging buffer keeps
/// the bytes, so neither the texture nor the upload reads title memory again
/// until the title writes it (which ends the final ranges) or the texture is
/// hashed again (a fault, and the page is back).
pub(crate) fn uploaded(at: usize, len: usize) {
    if !on() || at == 0 || len == 0 {
        return;
    }
    let Some(to) = at.checked_add(len) else {
        return;
    };
    let first = at & !(PAGE - 1);
    let last = to.next_multiple_of(PAGE);
    let mut counts = Counts { uploads: 1, ..Counts::default() };
    let pages = (last - first) / PAGE;
    if !crate::finals::on() || !crate::finals::touches(first, to) {
        // No final range touches the range at all (or none is tracked): the
        // common case, said without asking page by page.
        counts.refuse(Refusal::NotFinal, pages as u64);
        add(&counts);
        return;
    }
    let mut candidates: Vec<usize> = Vec::new();
    let mut region: Option<Region> = None;
    let mut page = first;
    while page < to {
        if region.as_ref().is_none_or(|r| page >= r.end) {
            region = Region::query(page);
        }
        let region = region.as_ref();
        let page_to = page.saturating_add(PAGE);
        let facts = Facts {
            final_class: crate::finals::whole_class_for(crate::finals::Site::TitlePages, page, PAGE),
            write_combined: region.is_some_and(Region::write_combined)
                || crate::watch::write_combined(page, page_to),
            gpu_writes: crate::watch::gpu_only(page, page_to) || mapped_for_gpu(page, page_to),
            held: held(page, page_to),
            backing: region.map_or(Backing::None, |r| r.backing),
        };
        match decide(&facts) {
            Ok(()) => candidates.push(page),
            Err(reason) => counts.refuse(reason, 1),
        }
        page = page_to;
    }
    if !candidates.is_empty() {
        release(&candidates, &mut counts);
    }
    add(&counts);
}

/// One Windows region (`VirtualQuery`) of the address space: what is committed
/// there and how, up to its end. Asked once per region, not once per page.
struct Region {
    end: usize,
    backing: Backing,
    protect: u32,
}

impl Region {
    /// The region `at` lies in; `None` if Windows will not say.
    fn query(at: usize) -> Option<Region> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS,
            VirtualQuery,
        };
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let queried = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if queried == 0 {
            return None;
        }
        let usable = info.State == MEM_COMMIT && info.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0;
        let backing = if !usable {
            Backing::None
        } else if info.Type == MEM_IMAGE {
            Backing::Image
        } else if info.Type == MEM_PRIVATE {
            Backing::Private
        } else if info.Type == MEM_MAPPED && named_file(at) {
            Backing::File
        } else if info.Type == MEM_MAPPED {
            Backing::Section
        } else {
            Backing::None
        };
        Some(Region {
            end: (info.BaseAddress as usize).saturating_add(info.RegionSize),
            backing,
            protect: info.Protect,
        })
    }

    /// Whether the pages are write-combined (`PAGE_WRITECOMBINE`).
    fn write_combined(&self) -> bool {
        self.protect & windows_sys::Win32::System::Memory::PAGE_WRITECOMBINE != 0
    }
}

/// Whether the mapped view `at` lies in is a view of a file (rather than of a
/// section backed by the paging file): Windows names the file it maps, and
/// names none for a section without one.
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

/// Releases the pages among `pages` (all in the safe subset) that are in the
/// working set, coalescing neighbours into one `VirtualUnlock`. Pages already
/// out are counted as such, not as given back.
fn release(pages: &[usize], counts: &mut Counts) {
    let there = resident(pages);
    let mut run: Option<(usize, usize)> = None;
    for (&page, &in_memory) in pages.iter().zip(&there) {
        if !in_memory {
            counts.already_out += 1;
            if let Some((from, to)) = run.take() {
                unlock(from, to, counts);
            }
            continue;
        }
        match run {
            Some((from, to)) if to == page => run = Some((from, to.saturating_add(PAGE))),
            Some((from, to)) => {
                unlock(from, to, counts);
                run = Some((page, page.saturating_add(PAGE)));
            }
            None => run = Some((page, page.saturating_add(PAGE))),
        }
    }
    if let Some((from, to)) = run {
        unlock(from, to, counts);
    }
}

/// `ERROR_NOT_LOCKED`: what `VirtualUnlock` reports for pages that were not
/// locked. It still releases them from the working set, as documented, so it
/// is the expected answer here and not a failure.
const ERROR_NOT_LOCKED: i32 = 158;

/// Releases `[from, to)` from the working set: `VirtualUnlock`, the documented
/// way to do that for pages that are not locked (it discards no bytes). The
/// range is committed and holds no guard page (asked before the call).
fn unlock(from: usize, to: usize, counts: &mut Counts) {
    // SAFETY: committed pages of our own address space, not a guard page.
    let unlocked = unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(from as *const _, to - from) };
    let not_locked = std::io::Error::last_os_error().raw_os_error() == Some(ERROR_NOT_LOCKED);
    if unlocked != 0 || not_locked {
        counts.give(((to - from) / PAGE) as u64, (to - from) as u64);
    } else {
        counts.failed += ((to - from) / PAGE) as u64;
    }
}

/// Which of `pages` are in the process's working set now (`K32QueryWorkingSetEx`,
/// 4,096 pages a call). A page Windows will not answer for is taken as there:
/// the release below is then tried, and costs nothing if it was out already.
fn resident(pages: &[usize]) -> Vec<bool> {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const BATCH: usize = 4096;
    let mut out = vec![false; pages.len()];
    let mut at = 0;
    while at < pages.len() {
        let n = (pages.len() - at).min(BATCH);
        // (Two words an entry, as the call fills them in: the address asked
        // about, then the attributes whose bit 0 says the page is in memory.)
        let mut asked: Vec<[usize; 2]> = pages[at..at + n].iter().map(|&page| [page, 0]).collect();
        // SAFETY: our own process, and `n` entries of the two words the call
        // writes.
        let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (n * 16) as u32) };
        if ok != 0 {
            for (i, entry) in asked.iter().enumerate() {
                out[at + i] = entry[1] & 1 != 0;
            }
        } else {
            out[at..at + n].fill(true);
        }
        at += n;
    }
    out
}

/// Title memory the layer has opened as a host heap the card reads and writes
/// in place (`crate::inplace::place_part`, `crate::port::place_in`): never
/// given back. Kept for the run, and never pruned: a page once shown to the
/// card is not given back later, whichever heap still holds it.
static GPU_MAPPED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Records title memory `[from, to)` as mapped for the GPU (in place): the
/// card reads or writes it there, so its pages are never given back.
pub(crate) fn gpu_mapped(from: usize, to: usize) {
    if !on() || from >= to {
        return;
    }
    let mut ranges = GPU_MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    let (mut from, mut to) = (from, to);
    ranges.retain(|&(a, b)| {
        if b < from || a > to {
            true
        } else {
            from = from.min(a);
            to = to.max(b);
            false
        }
    });
    let at = ranges.partition_point(|&(a, _)| a < from);
    ranges.insert(at, (from, to));
}

/// Whether any of `[from, to)` was mapped for the GPU ([`gpu_mapped`]).
fn mapped_for_gpu(from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let ranges = GPU_MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    // (Sorted and disjoint: the ranges that may overlap lie between the last
    // one starting below `to` and nothing.)
    ranges
        .binary_search_by(|&(a, b)| {
            if b <= from {
                std::cmp::Ordering::Less
            } else if a >= to {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// A copy reading title pages now ([`hold`]): they are not given back until
/// it lets go. Dropping it lets go.
pub(crate) struct Hold(Option<u64>);

impl Drop for Hold {
    fn drop(&mut self) {
        let Some(id) = self.0 else { return };
        let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
        holds.retain(|&(held, _, _)| held != id);
    }
}

/// Unfinished copies reading title memory, by an id, their range.
static HOLDS: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());
static NEXT_HOLD: AtomicU64 = AtomicU64::new(1);

/// Registers an unfinished copy reading the title memory `[from, to)`: its
/// pages are not given back until what this returns is dropped. A no-op when
/// the give-back is off.
pub(crate) fn hold(from: usize, to: usize) -> Hold {
    if !on() || from >= to {
        return Hold(None);
    }
    let id = NEXT_HOLD.fetch_add(1, Relaxed);
    HOLDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((id, from, to));
    Hold(Some(id))
}

/// Whether an unfinished copy holds any of `[from, to)`.
fn held(from: usize, to: usize) -> bool {
    HOLDS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(_, a, b)| a < to && b > from)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decision in the order the module documents, one fact at a time: a
    /// page that is not final is refused that way first, then write-combined,
    /// then mapped for a GPU write, then held, then what backs it.
    #[test]
    fn the_decision_walks_the_facts_in_order() {
        let safe = Facts {
            final_class: Some(Class::Streamed),
            write_combined: false,
            gpu_writes: false,
            held: false,
            backing: Backing::Section,
        };
        assert_eq!(decide(&safe), Ok(()));

        // (a) Not final: a page with no active final range, and one whose
        // range is write-combined heap memory, are both refused.
        let not_final = Facts { final_class: None, ..safe };
        assert_eq!(decide(&not_final), Err(Refusal::NotFinal));
        let wc_class = Facts { final_class: Some(Class::WcHeap), ..safe };
        assert_eq!(decide(&wc_class), Err(Refusal::WriteCombined));
        // Not final comes first even with every other mark set.
        let everything = Facts {
            final_class: None,
            write_combined: true,
            gpu_writes: true,
            held: true,
            backing: Backing::Private,
        };
        assert_eq!(decide(&everything), Err(Refusal::NotFinal));

        // (b) Write-combined by protection or by a range the title asked for.
        assert_eq!(decide(&Facts { write_combined: true, ..safe }), Err(Refusal::WriteCombined));
        // (c) Mapped for a GPU write.
        assert_eq!(decide(&Facts { gpu_writes: true, ..safe }), Err(Refusal::MappedForWrite));
        // (d) Held by an unfinished copy.
        assert_eq!(decide(&Facts { held: true, ..safe }), Err(Refusal::Held));
        // (e) What backs it: a file and a pagefile-backed section are given
        // back; private memory and images are refused; nothing there is not.
        assert_eq!(decide(&Facts { backing: Backing::File, ..safe }), Ok(()));
        assert_eq!(decide(&Facts { backing: Backing::Private, ..safe }), Err(Refusal::NotFileBacked));
        assert_eq!(decide(&Facts { backing: Backing::Image, ..safe }), Err(Refusal::NotFileBacked));
        assert_eq!(decide(&Facts { backing: Backing::None, ..safe }), Err(Refusal::NotThere));
    }

    /// The counters add up, and the line names every reason where the counts
    /// are and both the second's and the run's totals.
    #[test]
    fn the_line_counts_every_reason_and_both_totals() {
        let mut second = Counts { uploads: 3, ..Counts::default() };
        second.give(8, 8 * PAGE as u64);
        second.already_out = 2;
        second.failed = 1;
        second.refuse(Refusal::NotFinal, 10);
        second.refuse(Refusal::WriteCombined, 4);
        second.refuse(Refusal::MappedForWrite, 3);
        second.refuse(Refusal::Held, 2);
        second.refuse(Refusal::NotFileBacked, 1);
        assert!(!second.quiet());

        let mut total = second;
        // What an earlier second gave back: the totals keep it, the line's
        // own counts do not.
        total.give(8, 8 * PAGE as u64);
        let text = second.text(&total, 60.0);
        assert!(text.contains("8 pages of 64 KiB (0.5 MB)"), "{text}");
        assert!(text.contains("of 3 uploads"), "{text}");
        assert!(text.contains("2 already out"), "{text}");
        assert!(text.contains("1 the host refused"), "{text}");
        for reason in Refusal::ALL {
            assert!(
                text.contains(&format!("{} {}", second.refused[reason as usize], reason.text())),
                "{reason:?} in {text}"
            );
        }
        assert!(text.contains("since the start 16 pages (1.0 MB) in 3 uploads"), "{text}");

        // An empty set says nothing.
        assert!(Counts::default().quiet());
    }

    /// A hold keeps its pages out of the decision until it is dropped; it
    /// covers exactly its range, and holds do not see each other's pages.
    #[test]
    fn a_hold_holds_its_pages_until_dropped() {
        let at = 0x5000_0000_0000usize;
        let hold_one = hold(at, at + 2 * PAGE);
        assert!(held(at, at + PAGE));
        assert!(held(at + PAGE, at + 2 * PAGE));
        assert!(!held(at + 2 * PAGE, at + 3 * PAGE));
        assert!(!held(at - PAGE, at));
        {
            let _other = hold(at + 4 * PAGE, at + 5 * PAGE);
            assert!(held(at + 4 * PAGE, at + 5 * PAGE));
            assert!(!held(at + 3 * PAGE, at + 4 * PAGE));
        }
        assert!(!held(at + 4 * PAGE, at + 5 * PAGE), "the second hold is gone");
        assert!(held(at, at + PAGE), "the first is still there");
        drop(hold_one);
        assert!(!held(at, at + 2 * PAGE));
        // A range that holds nothing costs nothing and holds nothing.
        drop(hold(at, at));
        assert!(!held(at, at + PAGE));
    }

    /// The GPU's in-place ranges are recorded as they are asked for, and never
    /// given back again; recording is monotonic and merges neighbours.
    #[test]
    fn gpu_mapped_ranges_are_kept_for_good() {
        let at = 0x5100_0000_0000usize;
        assert!(!mapped_for_gpu(at, at + PAGE));
        gpu_mapped(at, at + PAGE);
        assert!(mapped_for_gpu(at, at + PAGE));
        assert!(mapped_for_gpu(at + PAGE - 1, at + PAGE));
        assert!(!mapped_for_gpu(at + PAGE, at + 2 * PAGE));
        gpu_mapped(at + PAGE, at + 2 * PAGE);
        assert!(mapped_for_gpu(at, at + 2 * PAGE), "neighbours merge");
        gpu_mapped(at - PAGE, at);
        assert!(mapped_for_gpu(at - PAGE, at + 2 * PAGE));
        assert!(!mapped_for_gpu(at + 2 * PAGE, at + 3 * PAGE));
    }

    /// A view of a file is told from a view of a pagefile-backed section (the
    /// title's physical-page pool) and from private memory: the first two are
    /// the pages the OS brings back after a fault.
    #[test]
    #[cfg(windows)]
    fn a_pages_backing_is_told_from_the_view_it_is() {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile, VirtualAlloc, VirtualFree,
        };
        let dir = std::env::temp_dir().join(format!("victory-title-pages-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a-stream.rpf");
        std::fs::write(&path, vec![0x5Au8; PAGE]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                windows_sys::Win32::System::Memory::PAGE_READONLY,
                0,
                PAGE as u32,
                std::ptr::null(),
            )
        };
        assert!(!mapping.is_null(), "a file mapping");
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, PAGE) };
        assert!(!view.Value.is_null(), "a view of the file");
        let file_page = view.Value as usize;
        let region = Region::query(file_page).expect("a region");
        assert_eq!(region.backing, Backing::File, "a view of a file is file-backed");
        assert!(!region.write_combined());
        // Its bytes are the file's, and releasing it discards nothing.
        let before = unsafe { std::slice::from_raw_parts(file_page as *const u8, PAGE).to_vec() };
        let mut counts = Counts::default();
        unlock(file_page, file_page + PAGE, &mut counts);
        let after = unsafe { std::slice::from_raw_parts(file_page as *const u8, PAGE).to_vec() };
        assert_eq!(before, after, "a released page keeps its bytes");

        // A section backed by the paging file: the title's own page pool.
        let section = unsafe { CreateFileMappingW(windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, PAGE as u32, std::ptr::null()) };
        assert!(!section.is_null(), "a section");
        let pool = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE) };
        assert!(!pool.Value.is_null(), "a view of the section");
        let pool_page = pool.Value as usize;
        let region = Region::query(pool_page).expect("a region");
        assert_eq!(region.backing, Backing::Section, "a pagefile-backed section");
        assert!(!region.write_combined());

        // Private memory: the title's own heap.
        let private = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!private.is_null(), "private memory");
        let region = Region::query(private as usize).expect("a region");
        assert_eq!(region.backing, Backing::Private);
        assert!(!region.write_combined());

        unsafe {
            VirtualFree(private, 0, MEM_RELEASE);
            UnmapViewOfFile(pool);
            UnmapViewOfFile(view);
            windows_sys::Win32::Foundation::CloseHandle(section);
            windows_sys::Win32::Foundation::CloseHandle(mapping);
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    /// The whole way on the title's own kind of memory: a page whose final
    /// range is active, backed by a view of a pagefile-backed section, is
    /// released from the working set and reads back the same bytes; once the
    /// title writes it (ending the range) it is refused as not final.
    #[test]
    #[cfg(windows)]
    fn a_final_page_of_a_section_is_given_back_and_reads_back_the_same() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE, UnmapViewOfFile,
        };
        let section = unsafe { CreateFileMappingW(windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, PAGE as u32, std::ptr::null()) };
        assert!(!section.is_null(), "a section");
        let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGE) };
        assert!(!view.Value.is_null(), "a view of the section");
        let at = view.Value as usize;
        // What the title's streaming wrote there, and touched (so it is in
        // the working set).
        unsafe { std::ptr::write_bytes(at as *mut u8, 0x3C, PAGE) };
        crate::finals::make(crate::finals::Class::Streamed, at, at + PAGE, at);

        let before = *TOTAL.lock().unwrap_or_else(|e| e.into_inner());
        uploaded(at, PAGE);
        let after = *TOTAL.lock().unwrap_or_else(|e| e.into_inner());
        assert!(after.pages > before.pages, "the final page of a section is given back: {after:?}");
        assert_eq!(after.refused[Refusal::NotFinal as usize], before.refused[Refusal::NotFinal as usize], "{after:?}");

        // A later read of it is the same bytes: it faults back in.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, PAGE) };
        assert!(bytes.iter().all(|&b| b == 0x3C), "the bytes are back as they were");

        // The title writes it: the range ends, and the page is not final.
        crate::finals::written(at, PAGE);
        let before = after;
        uploaded(at, PAGE);
        let after = *TOTAL.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(
            after.refused[Refusal::NotFinal as usize] - before.refused[Refusal::NotFinal as usize],
            1,
            "a written page is refused as not final"
        );

        unsafe {
            UnmapViewOfFile(view);
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }
}
