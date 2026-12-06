use super::*;
use crate::object::slot;

type Table = std::sync::Mutex<std::collections::BTreeSet<usize>>;

#[cfg(windows)]
#[test]
fn a_walk_in_parts_sees_what_a_walk_sees() {
    use std::sync::atomic::AtomicU32;
    let wanted = AtomicU32::new(0);
    let table: Table = std::sync::Mutex::new((0..1000).map(|n| n * 8).collect());
    let walk = |parts: bool, from: usize, most: usize, stop: usize| {
        let mut seen = Vec::new();
        in_parts(&table, &wanted, parts, from, most, |at| {
            if at == stop {
                return false;
            }
            seen.push(at);
            true
        });
        seen
    };
    for (from, most, stop) in [(0, usize::MAX, 1), (9, 300, 1), (0, 0, 1), (0, 64, 1), (8, usize::MAX, 4000), (8000, 5, 1)] {
        assert_eq!(walk(true, from, most, stop), walk(false, from, most, stop), "from {from}, {most}, until {stop}");
    }
    assert_eq!(walk(true, 0, usize::MAX, 1).len(), 1000);
    let members: Vec<usize> = (0..100).map(|n| n * 4).collect();
    for parts in [false, true] {
        let mut seen = Vec::new();
        in_parts_of(&table, &wanted, parts, &members, |&at| at, |&at| {
            seen.push(at);
            at < 160
        });
        assert_eq!(seen, (0..=20).map(|n| n * 8).collect::<Vec<_>>(), "those in the table, until it says no");
    }
    in_parts_of(&table, &wanted, false, &[0usize; 0], |&at| at, |_| panic!("none"));
    // A walk may take what it looks at out of the way of the next part.
    let empty: Table = Default::default();
    in_parts(&empty, &wanted, true, 0, usize::MAX, |_| panic!("none"));
    assert_eq!(wanted.into_inner(), 0);
}

/// Members that leave the table and are freed, and ones that join it,
/// beside walks of both kinds: none is looked at once it has left, and
/// what stayed all the while is looked at by every walk. (With the walk
/// of `snapshot`, which holds nothing while it looks, this finds freed
/// ones: `no_freed_texture_is_found_without_the_table`.) Returns how many
/// freed ones were looked at, and how many walks there were.
#[cfg(windows)]
fn walks_beside_frees(snapshot: bool, ms: u64) -> (usize, usize) {
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};
    const N: usize = 4096;
    // What a member is now: 1 alive, 2 freed.
    let state: Vec<AtomicU32> = (0..N).map(|_| AtomicU32::new(1)).collect();
    let table: Table = std::sync::Mutex::new((0..N).collect());
    let wanted = AtomicU32::new(0);
    let (stop, dead, walks) = (AtomicBool::new(false), AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for t in 0..4usize {
            let (state, table, wanted, stop) = (&state, &table, &wanted, &stop);
            s.spawn(move || {
                let mut x = t as u64 + 1;
                while !stop.load(Relaxed) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    // (The multiples of 16 stay.)
                    let at = (x as usize % N) & !3 | t;
                    if at.is_multiple_of(16) {
                        continue;
                    }
                    // Out of the table, then freed; then another there.
                    held_counted(table, wanted).remove(&at);
                    state[at].store(2, SeqCst);
                    for _ in 0..x % 64 {
                        std::hint::spin_loop();
                    }
                    state[at].store(1, SeqCst);
                    held_counted(table, wanted).insert(at);
                }
            });
        }
        let until = std::time::Instant::now() + std::time::Duration::from_millis(ms);
        while std::time::Instant::now() < until {
            let mut stayed = 0;
            let mut look = |at: usize| {
                for _ in 0..20 {
                    std::hint::spin_loop();
                }
                if state[at].load(SeqCst) != 1 {
                    dead.fetch_add(1, SeqCst);
                }
                stayed += usize::from(at.is_multiple_of(16));
                true
            };
            if snapshot {
                let all: Vec<usize> = held_counted(&table, &wanted).iter().copied().collect();
                all.into_iter().for_each(|at| {
                    look(at);
                });
            } else if walks.load(Relaxed) % 2 == 0 {
                in_parts(&table, &wanted, true, 0, usize::MAX, look);
            } else {
                let chosen: Vec<(usize, u8)> = (0..N).map(|at| (at, 0)).collect();
                in_parts_of(&table, &wanted, true, &chosen, |c| c.0, |c| look(c.0));
            }
            assert_eq!(stayed, N / 16, "what stays is looked at by every walk");
            walks.fetch_add(1, Relaxed);
        }
        stop.store(true, SeqCst);
    });
    (dead.into_inner(), walks.into_inner())
}

#[cfg(windows)]
#[test]
fn a_walk_in_parts_looks_at_no_freed_texture() {
    let (dead, walks) = walks_beside_frees(false, 400);
    assert_eq!(dead, 0, "of {walks} walks");
    assert!(walks > 1);
}

#[cfg(windows)]
#[test]
fn no_freed_texture_is_found_without_the_table() {
    // The negative control: the same walks and frees, the table not held
    // while a member is looked at. (Many runs' worth, so that it does not
    // depend on one.)
    assert!((0..10).any(|_| walks_beside_frees(true, 200).0 > 0), "the stress finds what it is for");
}

/// A thread that wants the table while a long walk is on gets it between
/// two parts, however short the time the walk lets it go for; with the
/// walk not in parts it waits for the end.
#[cfg(windows)]
#[test]
fn those_that_wait_have_the_table_between_the_parts() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
    use std::time::{Duration, Instant};
    let longest = |parts: bool| {
        let table: Table = std::sync::Mutex::new((0..2000).collect());
        let wanted = AtomicU32::new(0);
        let (begun, over) = (AtomicBool::new(false), AtomicBool::new(false));
        std::thread::scope(|s| {
            let waiter = s.spawn(|| {
                while !begun.load(Acquire) {
                    std::hint::spin_loop();
                }
                let (mut longest, mut times) = (Duration::ZERO, 0);
                while !over.load(Acquire) {
                    let began = Instant::now();
                    drop(held_counted(&table, &wanted));
                    longest = longest.max(began.elapsed());
                    times += 1;
                    std::thread::sleep(Duration::from_micros(200));
                }
                (longest, times)
            });
            in_parts(&table, &wanted, parts, 0, usize::MAX, |_| {
                begun.store(true, Release);
                let until = Instant::now() + Duration::from_micros(200);
                while Instant::now() < until {
                    std::hint::spin_loop();
                }
                true
            });
            over.store(true, Release);
            waiter.join().unwrap()
        })
    };
    // 2,000 of 200 us: 400 ms held. (A slow CI runner may start the waiter
    // late, so the bound is a fraction of that rather than of 100 ms.)
    let (whole, _) = longest(false);
    assert!(whole >= Duration::from_millis(100), "waited for the whole walk: {whole:?}");
    // (The least of some runs: the machine may be busy with others. A part
    // is 200 us, so a waiter that gets its turn between parts still waits a
    // small fraction of the whole walk even on a loaded runner.)
    let (least, times) = (0..5).map(|_| longest(true)).min().expect("runs");
    assert!(least < Duration::from_millis(80), "waited for a part: {least:?}");
    assert!(times > 5, "{times} times during the walk");
}

#[test]
fn new_copies_take_fewer_levels_from_the_policys_line() {
    // The policy at 85, new textures stop at 90.
    assert_eq!(pressure_side(70, Some(85), 90), 1024);
    assert_eq!(pressure_side(84, Some(85), 90), 1024);
    assert_eq!(pressure_side(85, Some(85), 90), 512);
    assert_eq!(pressure_side(89, Some(85), 90), 512);
    assert_eq!(pressure_side(90, Some(85), 90), 256);
    assert_eq!(pressure_side(120, Some(85), 90), 256);
    // A line above the stop: from the line straight to 256.
    assert_eq!(pressure_side(93, Some(95), 90), 1024);
    assert_eq!(pressure_side(95, Some(95), 90), 256);
    // Without the policy, the steps of before.
    assert_eq!(pressure_side(91, None, 90), 1024);
    assert_eq!(pressure_side(92, None, 90), 512);
    assert_eq!(pressure_side(97, None, 90), 256);
}

#[test]
fn the_512_step_moves_halfway_to_the_room_line_when_asked() {
    // Off: at the policy's line, as before.
    assert_eq!(midway(85, 90, false), 85);
    assert_eq!(pressure_side(86, Some(midway(85, 90, false)), 90), 512);
    // On: from 87 %, where play-20261128-105108-fast-softpages stood at
    // 85 to 88 % for minutes.
    assert_eq!(midway(85, 90, true), 87);
    assert_eq!(pressure_side(86, Some(midway(85, 90, true)), 90), 1024);
    assert_eq!(pressure_side(87, Some(midway(85, 90, true)), 90), 512);
    assert_eq!(pressure_side(90, Some(midway(85, 90, true)), 90), 256);
    // A line at or above the stop is left where it is.
    assert_eq!(midway(95, 90, true), 95);
}

#[test]
fn the_targets_room_settles_once_the_world_is_up() {
    const MB: u64 = 1 << 20;
    let most = 3_072 * MB;
    // Under half of it: what is left, however long.
    assert_eq!(targets_kept(most, 476 * MB, None, 60_000), most - 476 * MB);
    // Past half (frame 639's 2,169 MB): all of what is left for ten
    // seconds, then at most 256 MB.
    assert_eq!(targets_kept(most, 2_169 * MB, Some(26_000), 30_000), most - 2_169 * MB);
    assert_eq!(targets_kept(most, 2_311 * MB, Some(26_000), 36_000), 256 * MB);
    // Less left than that: what is left.
    assert_eq!(targets_kept(most, 2_905 * MB, Some(26_000), 120_000), 167 * MB);
    assert_eq!(targets_kept(most, 3_209 * MB, Some(26_000), 240_000), 0);
}

#[test]
fn a_draw_rate_tells_the_world_from_a_menu() {
    // 80 draws a frame in a menu, 3,500 in the world.
    let mut rate = WorldRate::new();
    assert!(!rate.world(100, 100 * 80, 1_000));
    // Below the rate for 5 s: out of the world.
    assert!(!rate.world(200, 200 * 80, 6_000));
    // The world's rate for 19.999 s is not yet in it.
    assert!(!rate.world(300, 300 * 80 + 100 * 3_500, 12_000));
    assert!(!rate.world(400, 300 * 80 + 200 * 3_500, 31_999));
    // At 20 s it is.
    assert!(rate.world(500, 300 * 80 + 300 * 3_500, 32_000));
    // One menu sample is not enough to leave, 5 s of them are.
    assert!(rate.world(510, 300 * 80 + 300 * 3_500 + 10 * 80, 33_000));
    assert!(!rate.world(520, 300 * 80 + 300 * 3_500 + 20 * 80, 38_000));
    // Fewer than ten frames between calls is not sampled.
    assert!(!rate.world(525, 300 * 80 + 300 * 3_500 + 25 * 80, 39_000));
}

#[test]
fn the_targets_room_settles_at_720p_but_not_pre_world() {
    const MB: u64 = 1 << 20;
    let most = 3_072 * MB;
    // Half of it, or a quarter while the world is drawing (never more than
    // half of a smaller `most`).
    assert_eq!(settle_floor(most, false), most / 2);
    assert_eq!(settle_floor(most, true), 768 * MB);
    assert_eq!(settle_floor(1_024 * MB, true), 512 * MB);
    // 720p: the world's targets (1,260 MiB) are under half, so only the
    // draw rate lets them settle.
    let mut room = TargetsRoom::new();
    // Before the world, 652 MiB and ~80 draws a frame: what is left.
    assert_eq!(room.kept(most, 652 * MB, 100, 8_000, 1_000), most - 652 * MB);
    // A menu of 1,100 MiB and ~80 draws a frame: still what is left.
    assert_eq!(room.kept(most, 1_100 * MB, 200, 16_000, 6_000), most - 1_100 * MB);
    // The world draws 3,500 a frame: 20 s of it makes the world, and the
    // 1,260 MiB targets then reach the 768 MiB floor.
    assert_eq!(room.kept(most, 1_260 * MB, 300, 366_000, 12_000), most - 1_260 * MB);
    assert_eq!(room.kept(most, 1_260 * MB, 400, 716_000, 31_999), most - 1_260 * MB);
    assert_eq!(room.kept(most, 1_260 * MB, 500, 1_066_000, 32_000), most - 1_260 * MB);
    // Ten seconds after that: 256 MiB at most is kept.
    assert_eq!(room.kept(most, 1_260 * MB, 600, 1_416_000, 42_000), 256 * MB);
    // Back in a menu for 5 s: all of what is left again.
    assert_eq!(room.kept(most, 1_260 * MB, 700, 1_424_000, 47_000), 256 * MB);
    assert_eq!(room.kept(most, 1_260 * MB, 800, 1_432_000, 52_000), most - 1_260 * MB);
    // 1080p/1440p targets are over half: they settle as before without the
    // world having been seen.
    let mut high = TargetsRoom::new();
    assert_eq!(high.kept(most, 2_350 * MB, 0, 0, 1_000), most - 2_350 * MB);
    assert_eq!(high.kept(most, 2_350 * MB, 0, 0, 11_000), 256 * MB);
}

#[test]
fn a8_unorm_is_not_in_the_r8_typeless_family() {
    // DXGI_FORMAT values: 60 R8_TYPELESS, 61 R8_UNORM, 62 R8_UINT,
    // 63 R8_SNORM, 64 R8_SINT, 65 A8_UNORM. The R8 typeless family is
    // 60..=64; A8_UNORM has no typeless family and cannot be cast to R8,
    // so it must stand alone rather than fold into R8_TYPELESS.
    assert_eq!(family(60), 60);
    for f in 61..=64 {
        assert_eq!(family(f), 60);
    }
    assert_eq!(family(65), 65);
    // Boundaries: 59 belongs to the preceding family, 66 is unmapped.
    assert_eq!(family(59), 53);
    assert_eq!(family(66), 66);
}

type Release = extern "system" fn(This) -> u32;
type Map = extern "system" fn(This, u32, *const c_void, *mut *mut u8) -> HRESULT;
type Address = extern "system" fn(This) -> u64;

const PROPERTIES: HeapProperties = HeapProperties {
    kind: 1,
    cpu_pages: 0,
    pool: 0,
    creation_nodes: 0,
    visible_nodes: 0,
};

fn buffer(width: u64) -> ResourceDesc {
    ResourceDesc {
        dimension: BUFFER,
        alignment: 0,
        width,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 0,
    }
}

fn texture(width: u64, height: u32, format: u32, mips: u16) -> ResourceDesc {
    ResourceDesc {
        dimension: 3,
        width,
        height,
        format,
        mip_levels: mips,
        layout: 0,
        ..buffer(0)
    }
}

fn heap(size: u64) -> This {
    let desc = HeapDesc {
        size,
        properties: PROPERTIES,
        alignment: 0,
        flags: 0,
    };
    let mut heap = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &desc, &HEAP_IIDS[0], &mut heap),
        S_OK
    );
    heap
}

#[test]
fn heaps_are_zeroed_aligned_memory() {
    let heap = heap(1 << 20);
    // SAFETY: a heap we just made.
    let memory = unsafe { &(*heap.cast::<Heap>()).memory };
    assert_eq!(memory.ptr.as_ptr() as u64 % KIB_64, 0);
    let mut back = std::mem::MaybeUninit::<HeapDesc>::uninit();
    slot::<extern "system" fn(This, *mut HeapDesc)>(heap, 0x40)(heap, back.as_mut_ptr());
    // SAFETY: written above.
    assert_eq!(unsafe { back.assume_init() }.size, 1 << 20);
    assert_eq!(slot::<Release>(heap, 0x10)(heap), 0);

    let bad = HeapDesc {
        size: 1 << 20,
        properties: PROPERTIES,
        alignment: 3,
        flags: 0,
    };
    let mut out = std::ptr::null();
    assert_eq!(
        create_heap(std::ptr::null(), &bad, &HEAP_IIDS[0], &mut out),
        E_INVALIDARG
    );
}

#[test]
fn device_setup_heap_properties_and_resources_at_addresses() {
    let device = crate::device::device();
    // GetCustomHeapProperties (0xd0): the struct comes back through the
    // hidden first argument, which is also returned.
    type Custom =
        extern "system" fn(*mut HeapProperties, This, u32, u32) -> *mut HeapProperties;
    let mut p = PROPERTIES;
    let back = slot::<Custom>(device, 0xd0)(&mut p, device, 1, 2);
    assert_eq!(back, &raw mut p);
    assert_eq!(
        (
            p.kind,
            p.cpu_pages,
            p.pool,
            p.creation_nodes,
            p.visible_nodes
        ),
        (4, 3, 1, 1, 1),
        "upload: custom, write-back, L0"
    );
    slot::<Custom>(device, 0xd0)(&mut p, device, 1, 1);
    assert_eq!(p.cpu_pages, 1, "default: not CPU-visible");

    // 0x428: a buffer over memory the title owns, as the title asks.
    type At = extern "system" fn(
        This,
        u64,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const Iid,
        *mut This,
    ) -> HRESULT;
    let memory = vec![0u8; 0x1_0000];
    let address = memory.as_ptr() as u64;
    let mut r = std::ptr::null();
    let create = slot::<At>(device, 0x428);
    let desc = buffer(0x1_0000);
    let null = std::ptr::null();
    assert_eq!(
        create(
            device,
            address,
            &desc,
            u32::MAX,
            null,
            &RESOURCE_IIDS[0],
            &mut r
        ),
        0
    );
    assert_eq!(slot::<Address>(r, 0x58)(r), address);
    assert_eq!(slot::<Release>(r, 0x10)(r), 0);
    // The title's memory is still there after the release.
    assert_eq!(memory[0xffff], 0);
    assert_ne!(
        create(device, 0, &desc, u32::MAX, null, &RESOURCE_IIDS[0], &mut r),
        0
    );
}

#[test]
fn sizes_cover_every_mip() {
    let size = |d: &ResourceDesc| footprint(d).map(|i| i.size);
    assert_eq!(size(&buffer(256)), Some(KIB_64));
    // Textures take their console layout and its alignment (4 KiB
    // standard swizzle when the description leaves it to the library):
    // 512x512 BC7 with 10 mips is 0x56000 bytes, 4 KiB aligned, as on
    // the console.
    let layout = |d: &ResourceDesc| texture_layout(d).unwrap().size;
    let rgba = texture(256, 256, 28, 0);
    assert_eq!(size(&rgba), Some(layout(&rgba).next_multiple_of(4096)));
    let bc7 = footprint(&texture(512, 512, 98, 10));
    let console = AllocationInfo {
        size: 0x56000,
        alignment: 0x1000,
    };
    assert_eq!(bc7, Some(console));
    assert!(layout(&rgba) >= 4 * (256 * 256 * 4) / 3, "every mip");
    // BC1 is 8 bytes per 4x4 block: 1024x1024, one mip = 512 KiB.
    assert_eq!(size(&texture(1024, 1024, 71, 1)), Some(512 << 10));
    assert_eq!(size(&texture(16, 16, 66, 1)), None, "1-bit format");
    // Linear layout (1) and an explicit mode (64 KiB display, 0x10a).
    let linear = ResourceDesc {
        layout: 1,
        ..texture(100, 60, 28, 1)
    };
    assert_eq!(
        texture_layout(&linear).unwrap().planes[0]
            .layout
            .desc
            .swizzle
            .0,
        0
    );
    let display = ResourceDesc {
        layout: 0x10a,
        ..texture(100, 60, 28, 1)
    };
    assert_eq!(
        texture_layout(&display).unwrap().planes[0]
            .layout
            .desc
            .swizzle
            .0,
        10
    );

    let mut info = AllocationInfo {
        size: 0,
        alignment: 0,
    };
    let descs = [buffer(100), texture(256, 256, 28, 0)];
    allocation_info(&mut info, std::ptr::null(), 0, 2, descs.as_ptr());
    assert_eq!(
        info,
        AllocationInfo {
            size: KIB_64 + size(&descs[1]).unwrap(),
            alignment: KIB_64
        }
    );
    allocation_info(&mut info, std::ptr::null(), 0, 1, &texture(1, 1, 999, 1));
    assert_eq!(info.size, u64::MAX);
}

#[test]
fn upload_footprints_follow_the_pc_rules() {
    let null = std::ptr::null();
    let mut layouts = [NO_FOOTPRINT; 2];
    let (mut rows, mut sizes, mut total) = ([0; 2], [0; 2], 0);
    let mut footprints = |desc: &ResourceDesc, first, count| {
        let (l, r, s) = (layouts.as_mut_ptr(), rows.as_mut_ptr(), sizes.as_mut_ptr());
        copyable_footprints(null, desc, first, count, 0, l, r, s, &mut total);
        (layouts, rows, sizes, total)
    };
    // 100x60 RGBA8, 2 mips: 400-byte rows pitched to 512.
    let (l, r, s, t) = footprints(&texture(100, 60, 28, 2), 0, 2);
    assert_eq!((l[0].row_pitch, r[0], s[0]), (512, 60, 400));
    // Mip 1 (50x30, 200-byte rows) starts after 59 pitched rows and one
    // packed row, rounded up to 512.
    assert_eq!(l[1].offset, (512 * 59 + 400u64).next_multiple_of(512));
    assert_eq!((l[1].width, l[1].height, r[1]), (50, 30, 30));
    assert_eq!(t, l[1].offset + 256 * 29 + 200);
    // BC1: rows of 4x4 blocks, 8 bytes each.
    let (_, r, s, _) = footprints(&texture(64, 64, 71, 1), 0, 1);
    assert_eq!((r[0], s[0]), (16, 128));
    let (_, _, _, t) = footprints(&texture(64, 64, 71, 1), 1, 1);
    assert_eq!(t, u64::MAX, "no second subresource");
}

#[test]
fn depth_stencil_footprints_follow_the_pc_plane_order() {
    // Native D3D12 reports the same layout for both depth/stencil families
    // and their view formats. Mips vary fastest, then array slices, then planes.
    let expected = [
        (512, 39, 16, 8),
        (4_608, 39, 8, 4),
        (6_656, 39, 16, 8),
        (10_752, 39, 8, 4),
        (12_800, 60, 16, 8),
        (16_896, 60, 8, 4),
        (18_944, 60, 16, 8),
        (23_040, 60, 8, 4),
    ];
    for format in (19..=22).chain(44..=47) {
        let desc = ResourceDesc {
            depth_or_array_size: 2,
            ..texture(16, 8, format, 2)
        };
        let mut layouts = [NO_FOOTPRINT; 8];
        let (mut rows, mut sizes, mut total) = ([0; 8], [0; 8], 0);
        copyable_footprints(
            std::ptr::null(),
            &desc,
            0,
            8,
            512,
            layouts.as_mut_ptr(),
            rows.as_mut_ptr(),
            sizes.as_mut_ptr(),
            &mut total,
        );

        assert_eq!(
            layouts.map(|l| (l.offset, l.format, l.width, l.height)),
            expected,
            "format {format}"
        );
        assert!(
            layouts.iter().all(|l| l.depth == 1 && l.row_pitch == 512),
            "format {format}"
        );
        assert_eq!(rows, [8, 4, 8, 4, 8, 4, 8, 4], "format {format}");
        assert_eq!(sizes, [64, 32, 64, 32, 16, 8, 16, 8], "format {format}");
        assert_eq!(total, 24_072, "format {format}");
        assert!(subresource(&desc, 8).is_none(), "format {format}");
    }
}

/// A 4x4 texture filled from a title buffer through our list and queue,
/// then read back from the host GPU.
#[cfg(windows)]
#[test]
fn buffer_data_reaches_the_host_texture() {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let null = std::ptr::null();
    let iid = &RESOURCE_IIDS[0];
    const COPY_DEST: u32 = 0x400;
    let (mut image, mut source) = (null, null);
    let rgba = texture(4, 4, 28, 1);
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &rgba,
            COPY_DEST,
            null.cast(),
            iid,
            &mut image
        ),
        S_OK
    );
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &buffer(1024),
            0,
            null.cast(),
            iid,
            &mut source
        ),
        S_OK
    );
    let (data, _) = buffer_bytes(source).unwrap();
    // SAFETY: the buffer holds 1024 bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(data, 1024) };
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }

    let queue_iid = guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    );
    let allocator_iid = guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    );
    let list_iid = guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    );
    let (mut queue, mut allocator, mut list) = (null, null, null);
    let queue_desc = [0u32; 4];
    assert_eq!(
        crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue),
        S_OK
    );
    assert_eq!(
        crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator),
        S_OK
    );
    assert_eq!(
        crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list),
        S_OK
    );

    #[repr(C)]
    struct Location {
        resource: This,
        kind: u32,
        footprint: PlacedFootprint,
    }
    let rows = PlacedFootprint {
        offset: 0,
        format: 28,
        width: 4,
        height: 4,
        depth: 1,
        row_pitch: 256,
    };
    let to = Location {
        resource: image,
        kind: 0,
        footprint: PlacedFootprint { offset: 0, ..rows },
    };
    let from = Location {
        resource: source,
        kind: 1,
        footprint: rows,
    };
    type Copy =
        extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
    slot::<Copy>(list, 0x80)(list, &to, 0, 0, 0, &from, null.cast());
    slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
    slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);

    // Read the host texture back into a readback buffer.
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let readback_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 1024,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a readback buffer.
    unsafe {
        host.device
            .CreateCommittedResource(
                &readback_heap,
                D3D12_HEAP_FLAG_NONE,
                &readback_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
    }
    let readback = readback.unwrap();
    let host_image = host_resource(image).unwrap();
    let back = host.new_list().unwrap();
    let (_, before) = host_transition(image, 0x800).unwrap();
    // The upload list holds the texture until it is reset.
    assert!(std::sync::Arc::strong_count(&host_copy(image).unwrap()) > 2);
    use windows::core::Interface;
    let out_to = Location {
        resource: readback.as_raw().cast_const().cast(),
        kind: 1,
        footprint: rows,
    };
    let out_from = Location {
        resource: host_image.as_raw().cast_const().cast(),
        kind: 0,
        footprint: to.footprint,
    };
    // SAFETY: an open list, live resources, locations in the host layout.
    unsafe {
        back.list.ResourceBarrier(&[crate::host::transition(
            host_image,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        back.list.CopyTextureRegion(
            (&raw const out_to).cast(),
            0,
            0,
            0,
            (&raw const out_from).cast(),
            None,
        );
    }
    back.close();
    host.execute(&[&back]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
    let read = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: 1024,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
    };
    for row in 0..4 {
        let at = row * 256;
        assert_eq!(read[at..at + 16], bytes[at..at + 16], "row {row}");
    }
}

/// An uploaded view must copy its first GPU writer, reuse the copy while
/// the writer is unchanged, and refresh it when a different writer is sampled.
#[cfg(all(windows, feature = "diagnostics"))]
#[test]
fn alias_after_title_upload_copies_the_gpu_atlas_and_tracks_its_source() {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;

    let Some(host) = crate::host::host() else {
        eprintln!("skipping texture alias readback: no D3D12 device");
        return;
    };
    let null = std::ptr::null();
    let mut view = null;
    let source_desc = ResourceDesc {
        flags: 4,
        ..texture(4, 4, 42, 1)
    };
    let make_source = || {
        let mut source = null;
        assert_eq!(
            create_committed(
                null,
                &PROPERTIES,
                0,
                &source_desc,
                0,
                null.cast(),
                &RESOURCE_IIDS[0],
                &mut source,
            ),
            S_OK
        );
        source
    };
    let source = make_source();
    let next_source = make_source();
    assert_eq!(
        create_at_address(
            null,
            resource(source).data() as u64,
            &texture(4, 4, 67, 1),
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut view,
        ),
        S_OK
    );
    resource(view).host.placed.store(true, Relaxed);
    assert_eq!(alias_of(view), Some(source));
    let sampled = host_resource(view).unwrap();
    let write_pattern = |list: &crate::host::HostList, target: This, value: u32| {
        let written = host_resource(target).unwrap();
        let (upload, data) = host.upload_buffer(1024).unwrap();
        // SAFETY: four rows of four texels fit in the mapped upload. The
        // list retains the upload until the GPU has consumed the copy.
        unsafe {
            for row in 0..4 {
                for x in 0..4 {
                    data.add(row * 256 + x * 4)
                        .cast::<u32>()
                        .write_unaligned(value);
                }
            }
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(written),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: written.GetDesc().Format,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            crate::list::ensure_state(list, target, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32);
            list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        list.keep(&upload);
    };
    let packed_light = 0x8c02_0100;
    let marker = 0x1234_5678;
    let next_light = 0x4a03_0201;
    let seed = host.new_list().unwrap();
    write_pattern(&seed, source, packed_light);
    write_pattern(&seed, next_source, next_light);
    seed.close();
    host.execute(&[&seed]);

    let list = host.new_list().unwrap();
    let read_view = || {
        crate::list::ensure_state(&list, view, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
        crate::capture::read_back(&host.device, &list.list, sampled).unwrap()
    };
    crate::texture::upload(&list, view, sampled);
    assert!(crate::texture::alias(&list, view, source));
    let after_upload = read_view();
    // Only change the destination. An unnecessary second copy from the
    // same writer would overwrite this marker with the first pattern.
    write_pattern(&list, view, marker);
    assert!(crate::texture::alias(&list, view, source));
    let after_repeat = read_view();
    // The new writer has no earlier use on this list. Only its identity
    // can trigger the refresh, independently of any source transition.
    assert!(crate::texture::alias(&list, view, next_source));
    let after_switch = read_view();
    list.close();
    host.execute(&[&list]);
    let first_texel =
        |(readback, rows): (ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)| {
            let mut mapped = std::ptr::null_mut();
            // SAFETY: the completed copy contains at least one 32-bit texel.
            unsafe {
                readback.Map(0, None, Some(&mut mapped)).unwrap();
                let texel = mapped
                    .cast::<u8>()
                    .add(rows.Offset as usize)
                    .cast::<u32>()
                    .read_unaligned();
                readback.Unmap(0, None);
                texel
            }
        };
    resource_release(view);
    resource_release(next_source);
    resource_release(source);
    let [first, repeated, switched] =
        [after_upload, after_repeat, after_switch].map(first_texel);
    eprintln!("alias readbacks: {first:#010x}, {repeated:#010x}, {switched:#010x}");
    assert_eq!(first, packed_light, "the view kept the title upload");
    assert_eq!(repeated, marker, "the unchanged writer was copied again");
    assert_eq!(
        switched, next_light,
        "the new writer did not refresh the view"
    );
}

/// A 16-bit depth texture the title also asks unordered access for gets
/// a colour twin, and the host copies one into the other, both ways: a
/// pattern put into the twin is copied to the depth texture, the twin
/// is overwritten with zeros, and the pattern comes back from the depth
/// texture. A copy the host does not allow ends the test (with the
/// debug layer's message under `VICTORY_D3D12_DEBUG=1` in a diagnostics
/// build).
#[cfg(windows)]
#[test]
fn a_depth_texture_and_its_twin_copy_into_each_other() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let null = std::ptr::null();
    const DEPTH_WRITE: u32 = 0x10;
    let desc = ResourceDesc {
        flags: 6,
        ..texture(4, 4, 55, 1)
    };
    let mut depth = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &desc,
            DEPTH_WRITE,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut depth
        ),
        S_OK
    );
    let host_depth = host_resource(depth).unwrap();
    let Some(twin) = twin_resource(depth) else {
        return; // twins are turned off
    };
    // SAFETY: live resources.
    let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
    // Both R16 typeless: one a depth texture, one with unordered access.
    assert_eq!((d.Format.0, d.Flags.0), (53, 2));
    assert_eq!((t.Format.0, t.Flags.0), (53, 4));

    // Four rows of four 16-bit texels, 256 bytes apart as copies place
    // them: the pattern, then as many zeros.
    let mut pattern = vec![0u8; 1024];
    for row in 0..4 {
        for b in 0..8 {
            pattern[row * 256 + b] = (1 + row * 8 + b) as u8;
        }
    }
    let (upload, data) = host.upload_buffer(2048).unwrap();
    // SAFETY: the buffer's mapping, 2048 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024);
        std::ptr::write_bytes(data.add(1024), 0, 1024);
    }
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let readback_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 1024,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a readback buffer.
    unsafe {
        host.device
            .CreateCommittedResource(
                &readback_heap,
                D3D12_HEAP_FLAG_NONE,
                &readback_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
    }
    let readback = readback.unwrap();

    // A texture's one subresource; the four rows of a buffer at `offset`.
    let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let rows = |buffer: &ID3D12Resource, offset: u64| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: offset,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT(53),
                    Width: 4,
                    Height: 4,
                    Depth: 1,
                    RowPitch: 256,
                },
            },
        },
    };
    let (written, tested, source, dest) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let moved = crate::host::transition;
    let list = host.new_list().unwrap();
    // SAFETY: an open list and live resources; the two textures are one
    // size in one format family.
    unsafe {
        let l = &list.list;
        // The pattern into the twin, the twin into the depth texture.
        l.ResourceBarrier(&[moved(twin, written, dest), moved(host_depth, tested, dest)]);
        l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 0), None);
        l.ResourceBarrier(&[moved(twin, dest, source)]);
        l.CopyResource(host_depth, twin);
        // Zeros over the twin, then the depth texture back into it.
        l.ResourceBarrier(&[moved(twin, source, dest)]);
        l.CopyTextureRegion(&whole(twin), 0, 0, 0, &rows(&upload, 1024), None);
        l.ResourceBarrier(&[moved(host_depth, dest, source)]);
        l.CopyResource(twin, host_depth);
        // The twin read back; both textures to the states they had.
        l.ResourceBarrier(&[moved(twin, dest, source)]);
        l.CopyTextureRegion(&rows(&readback, 0), 0, 0, 0, &whole(twin), None);
        l.ResourceBarrier(&[
            moved(twin, source, written),
            moved(host_depth, source, tested),
        ]);
    }
    list.close();
    host.execute(&[&list]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the copies finished (execute waits); the buffer is 1024 bytes.
    let read = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: 1024,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
    };
    for row in 0..4 {
        let at = row * 256;
        assert_eq!(read[at..at + 8], pattern[at..at + 8], "row {row}");
    }
}

/// A depth texture with a stencil plane that the title also asks
/// unordered access for gets a twin of the stencil plane, and what
/// shaders write there is in the stencil plane once the list is closed:
/// a pattern put into the twin is read back from the plane.
#[cfg(windows)]
#[test]
fn a_stencil_planes_twin_reaches_the_plane() {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let null = std::ptr::null();
    const DEPTH_WRITE: u32 = 0x10;
    let desc = ResourceDesc {
        flags: 6,
        ..texture(4, 4, 45, 1)
    };
    let mut depth = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &desc,
            DEPTH_WRITE,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut depth
        ),
        S_OK
    );
    let host_depth = host_resource(depth).unwrap();
    let Some(twin) = twin_resource(depth) else {
        return; // twins are turned off
    };
    // SAFETY: live resources.
    let (d, t) = unsafe { (host_depth.GetDesc(), twin.GetDesc()) };
    // R24G8 typeless with depth, R8 typeless with unordered access.
    assert_eq!((d.Format.0, d.Flags.0), (44, 2));
    assert_eq!((t.Format.0, t.Flags.0), (60, 4));

    // Four rows of four texels, 256 bytes apart as copies place them.
    let mut pattern = vec![0u8; 1024];
    for row in 0..4 {
        for b in 0..4 {
            pattern[row * 256 + b] = (1 + row * 4 + b) as u8;
        }
    }
    let (upload, data) = host.upload_buffer(1024).unwrap();
    // SAFETY: the buffer's mapping, 1024 bytes.
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
    let readback_heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let readback_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        // Room for the rows as the host places them (512 bytes apart
        // for the stencil plane on NVIDIA, not 256).
        Width: 4096,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a readback buffer.
    unsafe {
        host.device
            .CreateCommittedResource(
                &readback_heap,
                D3D12_HEAP_FLAG_NONE,
                &readback_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
            .unwrap();
    }
    let readback = readback.unwrap();
    // How the host lays the stencil plane (subresource 1) out in a buffer.
    let mut plane = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    // SAFETY: a plain query writing one footprint.
    unsafe {
        host.device
            .GetCopyableFootprints(&d, 1, 1, 0, Some(&mut plane), None, None, None);
    }
    let pattern_rows = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(60),
            Width: 4,
            Height: 4,
            Depth: 1,
            RowPitch: 256,
        },
    };

    // A subresource of a texture; rows of a buffer.
    let whole = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: placed,
            },
        }
    };
    let (written, source, dest) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let moved = crate::host::transition;

    // The pattern into the twin, where a shader would write it.
    let fill = host.new_list().unwrap();
    // SAFETY: an open list and live resources.
    unsafe {
        let l = &fill.list;
        l.ResourceBarrier(&[moved(twin, written, dest)]);
        l.CopyTextureRegion(&whole(twin, 0), 0, 0, 0, &rows(&upload, pattern_rows), None);
        l.ResourceBarrier(&[moved(twin, dest, written)]);
    }
    fill.close();
    host.execute(&[&fill]);

    // A list in which a shader writes the twin: closing it copies the
    // twin into the stencil plane.
    let list = host.new_list().unwrap();
    assert!(list.twin_use(depth, true, true));
    list.twins_written();
    list.close();
    host.execute(&[&list]);

    // The stencil plane read back from the state the list left it in.
    let state = host_copy(depth).unwrap().state.load(Relaxed);
    let state = D3D12_RESOURCE_STATES(state as i32);
    let back = host.new_list().unwrap();
    // SAFETY: an open list and live resources; a whole subresource.
    unsafe {
        let l = &back.list;
        l.ResourceBarrier(&[moved(host_depth, state, source)]);
        let (to, from) = (rows(&readback, plane), whole(host_depth, 1));
        l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        l.ResourceBarrier(&[moved(host_depth, source, state)]);
    }
    back.close();
    host.execute(&[&back]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the copies finished (execute waits); the buffer is 4096 bytes.
    let read = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: 4096,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        std::slice::from_raw_parts(mapped.cast::<u8>(), 4096)
    };
    let pitch = plane.Footprint.RowPitch as usize;
    for row in 0..4 {
        let (at, from) = (row * pitch, row * 256);
        assert_eq!(read[at..at + 4], pattern[from..from + 4], "row {row}");
    }
}

/// The depth plane of a depth-stencil texture is drawn from the plane's
/// twin when the list that wrote the twin closes: class numbers are put
/// into the twin of a texture in the console's 16-bit depth-stencil
/// format, and draws with the depth test "equal" at the depth the
/// title's lighting computes for a class (the number times the float
/// nearest 1/65535) then cover the texels of that class and no other.
#[cfg(windows)]
#[test]
fn a_depth_planes_twin_is_drawn_into_the_plane() {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};
    use windows::core::s;
    let Some(host) = crate::host::host() else {
        return; // no host GPU here
    };
    let null = std::ptr::null();
    const DEPTH_WRITE: u32 = 0x10;
    let desc = ResourceDesc {
        flags: 6,
        ..texture(4, 4, 118, 1)
    };
    let mut depth = null;
    assert_eq!(
        create_committed(
            null,
            &PROPERTIES,
            0,
            &desc,
            DEPTH_WRITE,
            null.cast(),
            &RESOURCE_IIDS[0],
            &mut depth
        ),
        S_OK
    );
    let host_depth = host_resource(depth).unwrap();
    let Some(plane) = twin_plane_resource(depth) else {
        return; // these twins are turned off
    };
    // SAFETY: live resources.
    let (d, t) = unsafe { (host_depth.GetDesc(), plane.GetDesc()) };
    // R24G8 typeless with depth, R16 typeless with unordered access.
    assert_eq!((d.Format.0, d.Flags.0), (44, 2));
    assert_eq!((t.Format.0, t.Flags.0), (53, 4));

    // Four rows of four class numbers (16 bits each), 256 bytes apart
    // as copies place them. 128 and 129 are the classes whose 24-bit
    // depth lies nearest a half step.
    const CLASSES: [u16; 16] = [
        8, 65, 128, 129, 65, 8, 129, 128, 0, 255, 65, 64, 129, 130, 8, 65,
    ];
    let mut pattern = vec![0u8; 1024];
    for (i, class) in CLASSES.into_iter().enumerate() {
        let at = i / 4 * 256 + i % 4 * 2;
        pattern[at..at + 2].copy_from_slice(&class.to_le_bytes());
    }
    let (upload, data) = host.upload_buffer(1024).unwrap();
    // SAFETY: the buffer's mapping, 1024 bytes.
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, 1024) };
    let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a buffer.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        made.unwrap()
    };
    let readback = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    // The colour target the draws cover: 4x4, 8 bits a texel.
    let target = {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(61),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a texture.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        made.unwrap()
    };
    let rows_of = |format: i32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(format),
            Width: 4,
            Height: 4,
            Depth: 1,
            RowPitch: 256,
        },
    };
    // A texture's one subresource; rows of a buffer.
    let whole = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    };
    let rows = |buffer: &ID3D12Resource, placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: placed,
            },
        }
    };
    let (written, source, dest, tested, drawn) = (
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
    );
    let moved = crate::host::transition;

    // The class numbers into the twin, where a shader would write them.
    let fill = host.new_list().unwrap();
    // SAFETY: an open list and live resources.
    unsafe {
        let l = &fill.list;
        l.ResourceBarrier(&[moved(plane, written, dest)]);
        l.CopyTextureRegion(&whole(plane), 0, 0, 0, &rows(&upload, rows_of(53)), None);
        l.ResourceBarrier(&[moved(plane, dest, written)]);
    }
    fill.close();
    host.execute(&[&fill]);

    // A list in which a shader writes the twins: closing it draws the
    // depth plane's twin into the plane.
    let list = host.new_list().unwrap();
    assert!(list.twin_use(depth, true, true));
    list.twins_written();
    list.close();
    host.execute(&[&list]);

    // The draws: a triangle over the target at the depth of a class,
    // as the title's lighting places its rectangles.
    const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants = 1, b0)"
cbuffer Drawn : register(b0) { uint number; };
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
float z = float(number) * asfloat(0x37800080);
return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, z, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
    let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
    let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
    let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    };
    let mut blend = D3D12_BLEND_DESC::default();
    blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
    let mut formats = [DXGI_FORMAT(0); 8];
    formats[0] = DXGI_FORMAT(61);
    // SAFETY: plain creation; the description points at live data.
    let (signature, pipeline) = unsafe {
        let signature: ID3D12RootSignature =
            host.device.CreateRootSignature(0, &vs[..]).unwrap();
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&signature),
            VS: code(&vs[..]),
            PS: code(&ps[..]),
            BlendState: blend,
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            // As the title's lighting: test "equal", nothing written.
            DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_EQUAL,
                ..Default::default()
            },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: formats,
            DSVFormat: DXGI_FORMAT(45),
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        let pipeline: ID3D12PipelineState =
            host.device.CreateGraphicsPipelineState(&desc).unwrap();
        (signature, pipeline)
    };
    let state = host_copy(depth).unwrap().state.load(Relaxed);
    let state = D3D12_RESOURCE_STATES(state as i32);
    let colour = host.rtv(Some(&target), None);
    let depth_view = host.dsv(
        host_depth,
        Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT(45),
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        }),
    );
    let back = host.new_list().unwrap();
    // SAFETY: an open list and live resources and views.
    unsafe {
        let l = &back.list;
        if state != tested {
            l.ResourceBarrier(&[moved(host_depth, state, tested)]);
        }
        l.ClearRenderTargetView(colour, &[0.0; 4], None);
        l.SetGraphicsRootSignature(&signature);
        l.SetPipelineState(&pipeline);
        l.OMSetRenderTargets(1, Some(&colour), false, Some(&depth_view));
        l.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 4.0,
            Height: 4.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        l.RSSetScissorRects(&[RECT {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        }]);
        l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
        // Classes 65 and 129 are drawn; the others are not.
        for class in [65u32, 129] {
            l.SetGraphicsRoot32BitConstant(0, class, 0);
            l.DrawInstanced(3, 1, 0, 0);
        }
        l.ResourceBarrier(&[moved(&target, drawn, source)]);
        let (to, from) = (rows(&readback, rows_of(61)), whole(&target));
        l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    back.close();
    host.execute(&[&back]);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the copy finished (execute waits); the buffer is 1024 bytes.
    let read = unsafe {
        readback
            .Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: 0,
                    End: 1024,
                }),
                Some(&mut mapped),
            )
            .unwrap();
        std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
    };
    for (i, class) in CLASSES.into_iter().enumerate() {
        let covered = read[i / 4 * 256 + i % 4] != 0;
        let drawn = matches!(class, 65 | 129);
        assert_eq!(covered, drawn, "texel {i}, class {class}");
    }
}

#[test]
fn committed_and_placed_resources_map_at_their_gpu_address() {
    let null = std::ptr::null();
    let mut committed = null;
    let hr = create_committed(
        null,
        &PROPERTIES,
        0,
        &buffer(256),
        0,
        null.cast(),
        &RESOURCE_IIDS[0],
        &mut committed,
    );
    assert_eq!(hr, S_OK);
    let mut data = std::ptr::null_mut();
    assert_eq!(
        slot::<Map>(committed, 0x40)(committed, 0, null.cast(), &mut data),
        S_OK
    );
    assert_eq!(slot::<Address>(committed, 0x58)(committed), data as u64);
    // SAFETY: the buffer is at least 256 zeroed bytes.
    assert_eq!(unsafe { *data.add(255) }, 0);
    assert_eq!(slot::<Release>(committed, 0x10)(committed), 0);

    let heap = heap(4 * KIB_64);
    let place = |offset, desc: &ResourceDesc, out: &mut This| {
        create_placed(
            null,
            heap,
            offset,
            desc,
            0,
            null.cast(),
            &RESOURCE_IIDS[0],
            out,
        )
    };
    let mut placed = null;
    assert_eq!(place(KIB_64, &buffer(KIB_64), &mut placed), S_OK);
    // SAFETY: a heap we made.
    let base = unsafe { (*heap.cast::<Heap>()).memory.ptr.as_ptr() } as u64;
    assert_eq!(slot::<Address>(placed, 0x58)(placed), base + KIB_64);
    let mut other = null;
    assert_eq!(
        place(4 * KIB_64, &buffer(1), &mut other),
        E_INVALIDARG,
        "past the end"
    );
    assert_eq!(
        place(100, &buffer(1), &mut other),
        E_INVALIDARG,
        "misaligned"
    );
    // The resource keeps the heap alive.
    assert_eq!(slot::<Release>(heap, 0x10)(heap), 1);
    assert_eq!(slot::<Release>(placed, 0x10)(placed), 0);
}

#[test]
fn texture_floor_scales_with_vram_budget() {
    const GIB: u64 = 1 << 30;
    assert_eq!(texture_floor_bytes(None), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(4 * GIB)), GIB);
    assert_eq!(texture_floor_bytes(Some(6 * GIB)), 6 * GIB / 4);
    assert_eq!(texture_floor_bytes(Some(8 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(12 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(24 * GIB)), 2 * GIB);
    assert_eq!(texture_floor_bytes(Some(32 * GIB)), 2 * GIB);
}

/// Under the policy the holes of sparse blocks count as room for new
/// textures while the card is under 95 % of its budget, and not past it
/// or when asked not to (session play-20261127-033951's numbers, MB).
#[test]
fn sparse_holes_are_room_under_95_percent() {
    const MB: u64 = 1 << 20;
    let (budget, usable, sparse, kept) = (11_935 * MB, 229 * MB, 1_580 * MB, 400 * MB);
    assert_eq!(policy_free(budget, 10_650 * MB, kept, usable, sparse, true), usable + sparse);
    assert_eq!(policy_free(budget, 10_650 * MB, kept, usable, sparse, false), usable);
    assert_eq!(policy_free(budget, 11_000 * MB, kept, usable, sparse, true), usable);
    // As `room` asks: no room by the usable room alone, room with the holes.
    let line = budget / 100 * 90;
    let room = |free: u64| (10_650 * MB).saturating_sub(free) + kept < line;
    assert!(!room(policy_free(budget, 10_650 * MB, kept, usable, sparse, false)));
    assert!(room(policy_free(budget, 10_650 * MB, kept, usable, sparse, true)));
}

/// A slot shows its texture at the write only if the card has it whole,
/// its upload has run, and its memory is as it was read.
#[test]
fn a_texture_is_there_once_filled_and_while_its_memory_stays() {
    let still = |at: u64| move |asked: u64| asked >= at;
    assert_eq!(there(true, 10, true, still(10)), There::Yes);
    assert_eq!(there(false, 10, true, still(10)), There::NoCopy);
    // Not told what it was filled from; its upload not run; changed
    // since it was read.
    assert_eq!(there(true, 0, true, still(0)), There::Filling);
    assert_eq!(there(true, 10, false, still(10)), There::Filling);
    assert_eq!(there(true, 10, true, still(11)), There::Changed);
}

/// The census of sparse blocks: only blocks under half full count, a
/// block with one texture held is not one the sweep could empty.
#[test]
fn the_census_tells_held_from_merely_used_in_sparse_blocks() {
    const MB: u64 = 1 << 20;
    let size = 64 * MB;
    // Block 0 sparse (10 MB: one held, one idle), block 1 sparse (6 MB,
    // used lately and idle), block 2 full (40 MB), block 3 empty.
    let live = [10 * MB, 6 * MB, 40 * MB, 0];
    let textures = [
        (0, 4 * MB, Pinned::Held),
        (0, 6 * MB, Pinned::Idle),
        (1, 2 * MB, Pinned::Lately),
        (1, 4 * MB, Pinned::Idle),
        (2, 40 * MB, Pinned::Held),
    ];
    let c = census_of(&textures, &live, size);
    assert_eq!(c, [2, 4 * MB, 2 * MB, 10 * MB, 1, 58 * MB]);
}

/// A placed texture viewed from a later level has a host copy of that
/// and the smaller levels; a view from an earlier one gets another.
#[cfg(windows)]
#[test]
fn a_placed_texture_is_kept_from_the_level_viewed() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    if crate::host::host().is_none() || !held_only() {
        return;
    }
    // 256x256 BC7, nine levels, 4 KiB blocks.
    let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
    let whole = placed_bytes(&desc).unwrap();
    let part = placed_bytes_from(&desc, 2).unwrap();
    assert!(part * 8 < whole, "{part} of {whole}");
    assert_eq!(placed_bytes_from(&desc, 0), Some(whole));
    // SAFETY: memory of our own that stays.
    let at = unsafe { VirtualAlloc(std::ptr::null(), whole as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    let texture = texture_at(at as u64, &desc).unwrap();
    want_level(texture, 2);
    let copy = host_copy(texture).unwrap();
    // SAFETY: a live texture.
    let d = unsafe { copy.texture.GetDesc() };
    assert_eq!((copy.base, d.Width, d.Height, d.MipLevels), (2, 64, 64, 7));
    want_level(texture, 5);
    assert_eq!(host_copy(texture).unwrap().serial, copy.serial);
    want_level(texture, 0);
    let more = host_copy(texture).unwrap();
    // SAFETY: as above.
    let d = unsafe { more.texture.GetDesc() };
    assert_eq!((more.base, d.Width, d.MipLevels), (0, 256, 9));
    assert!(more.serial != copy.serial && more.grown.load(std::sync::atomic::Ordering::Relaxed));
}

/// A view's texture takes a copy into the texture under it only where
/// the two are laid out alike: the same size and layers, blocks of the
/// same size, and no more levels than the written one
/// (`VICTORY_PLACED_COPIED`).
#[test]
fn a_view_is_a_twin_of_the_texture_under_it_where_they_are_laid_out_alike() {
    let words = |width: u32, height: u32, layers: u32, levels: u32, format: u32| {
        [3, 0, 0, 0, width, 0, height, levels << 16 | layers, format, 1, 0, 0, 0, 0]
    };
    let written = words(1024, 1024, 1, 11, 77);
    assert_eq!(twin_levels(&words(1024, 1024, 1, 9, 98), &written), Some(9));
    assert_eq!(twin_levels(&words(1024, 1024, 1, 11, 78), &written), Some(11), "the same format's sRGB");
    assert_eq!(twin_levels(&words(1024, 1024, 1, 12, 98), &written), None);
    assert_eq!(twin_levels(&words(1024, 1024, 1, 0, 98), &written), None);
    assert_eq!(twin_levels(&words(512, 512, 1, 9, 98), &written), None);
    assert_eq!(twin_levels(&words(1024, 1024, 6, 9, 98), &written), None);
    assert_eq!(twin_levels(&words(1024, 1024, 1, 9, 71), &written), None);
    assert_eq!(twin_levels(&words(1024, 1024, 1, 9, 28), &written), None);
    let mut volume = words(1024, 1024, 1, 9, 98);
    volume[0] = 4;
    assert_eq!(twin_levels(&volume, &written), None);
    assert_eq!(twin_levels(&words(8, 8, 1, 1, 200), &words(8, 8, 1, 1, 200)), None);
}

/// What the host GPU copied into a texture stays, level by level, when
/// a list that asked for the texture's upload earlier is submitted
/// after the copy's (`crate::texture::GpuWritten`).
#[cfg(windows)]
#[test]
fn what_the_host_copied_in_is_kept_from_an_upload_asked_for_earlier() {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else {
        return;
    };
    if !crate::texture::keep_gpu_written() {
        return;
    }
    let null = std::ptr::null();
    let iid = &RESOURCE_IIDS[0];
    const COPY_DEST: u32 = 0x400;
    const RGBA8: u32 = 28;
    const COPIED: u8 = 0xaa;
    let committed = |desc: &ResourceDesc| {
        let mut made = null;
        assert_eq!(
            create_committed(null, &PROPERTIES, 0, desc, COPY_DEST, null.cast(), iid, &mut made),
            S_OK
        );
        made
    };
    let (baked, streamed, read_into) = (
        committed(&texture(8, 8, RGBA8, 2)),
        committed(&texture(8, 8, RGBA8, 2)),
        committed(&texture(8, 8, RGBA8, 1)),
    );
    let source = committed(&buffer(2048));
    let (data, _) = buffer_bytes(source).unwrap();
    // SAFETY: the buffer holds 2048 bytes.
    unsafe { data.write_bytes(COPIED, 2048) };
    let fill = |image: This, value: u8| {
        let (memory, desc) = texture_memory(image).unwrap();
        let size = footprint(&desc).unwrap().size as usize;
        // SAFETY: the texture's own committed memory.
        unsafe { memory.cast_mut().write_bytes(value, size) };
    };

    let queue_iid = guid(0x0ec870a6, 0x5d7e, 0x4c22, [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed]);
    let allocator_iid = guid(0x6102dee4, 0xaf59, 0x4b09, [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24]);
    let list_iid = guid(0x5b160d0f, 0xac1b, 0x4185, [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55]);
    let mut queue = null;
    let queue_desc = [0u32; 4];
    assert_eq!(crate::queue::create(null, queue_desc.as_ptr().cast(), &queue_iid, &mut queue), S_OK);
    let new_list = || {
        let (mut allocator, mut list) = (null, null);
        assert_eq!(crate::list::create_allocator(null, 0, &allocator_iid, &mut allocator), S_OK);
        assert_eq!(crate::list::create_list(null, 0, 0, allocator, null, &list_iid, &mut list), S_OK);
        list
    };
    #[repr(C)]
    struct Location {
        resource: This,
        kind: u32,
        footprint: PlacedFootprint,
    }
    let rows = |side: u32| PlacedFootprint {
        offset: 0,
        format: RGBA8,
        width: side,
        height: side,
        depth: 1,
        row_pitch: 256,
    };
    let level = |resource: This, level: u64| Location {
        resource,
        kind: 0,
        footprint: PlacedFootprint { offset: level, ..rows(0) },
    };
    type Copy = extern "system" fn(This, *const Location, u32, u32, u32, *const Location, *const u8);
    let copy = |list: This, to: &Location, from: &Location| {
        slot::<Copy>(list, 0x80)(list, to, 0, 0, 0, from, null.cast());
    };
    let close = |list: This| {
        crate::list::thin::for_external(list).unwrap();
        slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list);
    };
    let reads = |image: This| {
        let list = new_list();
        copy(list, &level(read_into, 0), &level(image, 0));
        close(list);
        list
    };
    let copies = |image: This, levels: &[u64]| {
        let list = new_list();
        for &l in levels {
            let from = Location { resource: source, kind: 1, footprint: rows(8 >> l) };
            copy(list, &level(image, l), &from);
        }
        close(list);
        list
    };
    let submit = |list: This| {
        slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
        crate::queue::before_sync();
    };
    let held = |image: This, l: u32| -> u8 {
        use windows::core::Interface;
        let side = 8usize >> l;
        let bytes = 256 * (side - 1) + 4 * side;
        let readback = host.read_back_buffer(bytes as u64).unwrap();
        let host_image = host_resource(image).unwrap();
        let back = host.new_list().unwrap();
        let out_to = Location {
            resource: readback.as_raw().cast_const().cast(),
            kind: 1,
            footprint: rows(side as u32),
        };
        let out_from = level(host_image.as_raw().cast_const().cast(), u64::from(l));
        // SAFETY: open list, live resources, in-bounds readback.
        unsafe {
            if let Some((_, before)) = host_transition(image, 0x800) {
                back.list.ResourceBarrier(&[crate::host::transition(
                    host_image,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            back.list
                .CopyTextureRegion((&raw const out_to).cast(), 0, 0, 0, (&raw const out_from).cast(), None);
            back.close();
            host.execute(&[&back]);
            let mut mapped = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let read = std::slice::from_raw_parts(mapped.cast::<u8>(), bytes);
            let first = read[0];
            for row in 0..side {
                assert!(
                    read[row * 256..][..4 * side].iter().all(|&b| b == first),
                    "level {l}, row {row}: one value"
                );
            }
            readback.Unmap(0, None);
            first
        }
    };

    fill(baked, 0x11);
    let draws = reads(baked);
    let bake = copies(baked, &[0, 1]);
    submit(bake);
    fill(baked, 0x22);
    submit(draws);
    assert_eq!(
        (held(baked, 0), held(baked, 1)),
        (COPIED, COPIED),
        "the upload asked for before the bake landed over it"
    );

    fill(streamed, 0x11);
    let draws = reads(streamed);
    let small = copies(streamed, &[1]);
    submit(small);
    fill(streamed, 0x22);
    submit(draws);
    assert_eq!((held(streamed, 0), held(streamed, 1)), (0x22, COPIED));
    fill(streamed, 0x33);
    submit(reads(streamed));
    assert_eq!((held(streamed, 0), held(streamed, 1)), (0x33, COPIED));
}

/// A host copy goes after its upload only while it is a pure cache of title
/// memory that is final and mapped now and that nothing names: each fact
/// that would make a read give something else, or lose something, keeps it.
#[cfg(windows)]
#[test]
fn a_host_copy_goes_after_upload_only_as_a_cache_of_final_title_memory() {
    let cache = Cache {
        filled: true,
        idle: true,
        whole_final: true,
        mapped: true,
        ..Cache::default()
    };
    assert!(only_a_cache(cache), "a filled copy of final mapped title memory, held by nothing");
    for (what, kept) in [
        ("not filled", Cache { filled: false, ..cache }),
        ("made level by level", Cache { level_by_level: true, ..cache }),
        ("filled from the store", Cache { from_store: true, ..cache }),
        ("the host wrote into it", Cache { host_wrote: true, ..cache }),
        ("a list or a slot holds it", Cache { held: true, ..cache }),
        ("something asked for it lately", Cache { idle: false, ..cache }),
        ("its title memory is not final", Cache { whole_final: false, ..cache }),
        ("its title memory is not all mapped", Cache { mapped: false, ..cache }),
    ] {
        assert!(!only_a_cache(kept), "{what}: it is not only a cache");
    }
}

/// The release counts one thing per gate it refuses at, and the memory
/// line's five counts are those gates grouped.
#[cfg(windows)]
#[test]
fn the_release_counts_one_reason_for_each_gate() {
    use crate::resource::release_reason::*;
    let mut c = [0u64; REASONS];
    c[LOOKED] = 100;
    c[RELEASED] = 1;
    c[RELEASED_BYTES] = 4096;
    c[HELD_LIST] = 1;
    c[HELD_SLOT] = 20;
    c[NEVER_USED] = 2;
    c[NOT_FILLED] = 3;
    c[HOST_WROTE] = 4;
    c[NO_COPY] = 5;
    c[NO_PLACED_SOURCE] = 6;
    c[NOT_IDLE] = 7;
    c[TILED] = 8;
    c[PREFILLED] = 9;
    c[NOT_FILLED_FROM_TITLE] = 10;
    c[NOT_TRACKED] = 11;
    c[NOT_FINAL] = 12;
    c[NOT_MAPPED] = 13;
    c[SWEEP_LIMIT] = 14;
    c[NOT_A_CACHE] = 15;
    assert_eq!(
        crate::resource::refused_summary(&c),
        [100, 21, 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 14 + 15, 11 + 12, 13]
    );
}

/// The sweep's walk in parts comes back to the table's start instead of
/// staying past its last address for the rest of the run.
#[cfg(windows)]
#[test]
fn the_sweeps_walk_starts_over_after_the_tables_end() {
    use crate::resource::next_from;
    // A whole part: past the copy it ended on.
    assert_eq!(next_from(8192, 8192, 0x1234), 0x1235);
    // The table ended before the part did: the next pass starts again.
    assert_eq!(next_from(300, 8192, 0x1234), 0);
    // A start past the last address looked at nothing: it must not stay.
    assert_eq!(next_from(0, 8192, 0), 0);
    // A walk of the whole table each sweep has no resume point.
    assert_eq!(next_from(500, usize::MAX, 0x1234), 0);
}
