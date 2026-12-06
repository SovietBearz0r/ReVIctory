//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;

use victory_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

#[cfg(windows)]
impl ResourceDesc {
    /// Width, height, format and levels (`crate::texstore`).
    pub(crate) fn shape(&self) -> [u32; 4] {
        [self.width as u32, self.height, self.format, u32::from(self.mip_levels)]
    }

    /// The texture of this one's levels from `base` on.
    #[allow(clippy::wrong_self_convention)]
    fn from_level(&self, base: u32) -> ResourceDesc {
        let mut d = *self;
        if base > 0 {
            d.width = (d.width >> base).max(1);
            d.height = (d.height >> base).max(1);
            d.mip_levels -= base as u16;
        }
        d
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
pub fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`victory-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        // 64 KiB undefined swizzle: a reserved (tiled) resource, whose
        // default mode is 64 KiB display.
        2 => Swizzle::SW_64KB_D,
        l => Swizzle(texture::layout_mode(l)?),
    };
    texture::Texture::new(&TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
    .ok()
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    if desc.dimension != BUFFER
        && let Some(t) = texture_layout(desc)
    {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The title also renders to R9G9B9E5 (67), which no PC GPU does: 16-bit
/// float RGBA stands in, with at least R9G9B9E5's precision and range.
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::*;
        static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let refused = REFUSED.get_or_init(|| {
            STAND_INS.map(|(f, to)| {
                let Some(host) = crate::host::host() else {
                    return false;
                };
                let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                    Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                    ..Default::default()
                };
                // SAFETY: a plain query into our own structure.
                let asked = unsafe {
                    host.device.CheckFeatureSupport(
                        D3D12_FEATURE_FORMAT_SUPPORT,
                        (&raw mut support).cast(),
                        size_of_val(&support) as u32,
                    )
                };
                let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                    | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
                let refused = asked.is_err() || support.Support1.0 & both != both;
                if refused {
                    tracing::info!(format = f, stand_in = to, "the host does not render to this format: a stand-in is used");
                }
                refused
            })
        });
        if refused[i] {
            return STAND_INS[i].1;
        }
    }
    format
}

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[cfg(windows)]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let own = pc_format(resource(this).desc.format);
    target_format(own) != own
        && host_resource(this)
            // SAFETY: a live resource.
            .is_some_and(|host| unsafe { host.GetDesc() }.Format.0 as u32 == target_format(own))
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
#[cfg(windows)]
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    // (The host copy's count is not touched: asked for every texture a draw
    // reads, from every translating thread, and most have no twin.)
    hosted_with(this, true, |(_, twin)| twin.clone()).flatten()
}

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    // SAFETY: as in `host_resource`: the twin lives as long as the host
    // copy, which a depth texture keeps until the title releases it.
    hosted_with(this, true, |(_, twin)| twin.as_ref().map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })).flatten()
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    // SAFETY: as in `twin_resource`.
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `VICTORY_DEPTH_TWINS=0` makes none (such views stay null),
/// `VICTORY_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `VICTORY_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return None;
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    let _ = crate::host::resident(&host.device, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    static TWIN_SLOT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if crate::ledger::on() {
        crate::ledger::note(&texture, crate::ledger::slot_in(&TWIN_SLOT, "depth twins", true), host_bytes(&texture), || {
            format!("depth twin {}x{}x{} f{}", d.width, d.height, d.depth_or_array_size, d.format)
        });
    }
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("VICTORY_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            let _ = crate::host::resident(&host.device, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            if crate::ledger::on() {
                crate::ledger::note(&texture, crate::ledger::slot_in(&TWIN_SLOT, "depth twins", true), host_bytes(&texture), || {
                    format!("depth plane twin {}x{}x{} f{}", d.width, d.height, d.depth_or_array_size, d.format)
                });
            }
            std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 64),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}

/// sRGB formats and their linear twins.
pub(crate) const SRGB: [(u32, u32); 3] = [(29, 28), (91, 87), (93, 88)];

/// The format a view of a title texture must name when its host copy is
/// typeless (see [`DEPTH_FORMATS`], [`SRGB`]): the title's own; `None` if
/// the host copy is typed.
pub(crate) fn view_format(this: This) -> Option<u32> {
    // First: a view of no resource (a typed null view) has none.
    let host = host_resource(this)?;
    let own = pc_format(resource(this).desc.format);
    // SAFETY: a live resource.
    let format = unsafe { host.GetDesc() }.Format.0 as u32;
    // A stand-in target is typed.
    (format != own && format != target_format(own)).then_some(own)
}

/// Depth formats with their typeless family: depth textures that shaders
/// read are made typeless on the host, which only allows views of
/// typeless depth resources.
pub(crate) const DEPTH_FORMATS: [(u32, u32); 4] = [(20, 19), (40, 39), (45, 44), (55, 53)];

/// Mip levels, the full chain for 0.
fn mip_count(desc: &ResourceDesc) -> u32 {
    let depth = if desc.dimension == TEXTURE_3D {
        u64::from(desc.depth_or_array_size)
    } else {
        1
    };
    match desc.mip_levels {
        0 => {
            64 - desc
                .width
                .max(u64::from(desc.height))
                .max(depth)
                .max(1)
                .leading_zeros()
        }
        n => u32::from(n),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlacedFootprint {
    pub(crate) offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl PlacedFootprint {
    /// The bytes it spans in a buffer: every row pitched but the last.
    pub(crate) fn bytes(&self) -> Option<u64> {
        let (element, block) = element(self.format)?;
        let lines = u64::from(self.height).div_ceil(block) * u64::from(self.depth);
        let last = u64::from(self.width).div_ceil(block) * element;
        Some(u64::from(self.row_pitch) * lines.saturating_sub(1) + last)
    }

    /// For a read back through a host buffer: this footprint at offset 0
    /// with its rows pitched as the host wants them (multiples of 256
    /// bytes), then the bytes that buffer needs, the bytes of a row, the
    /// rows, and the title's own pitch.
    pub(crate) fn host_rows(&self) -> Option<(PlacedFootprint, [u64; 4])> {
        let (element, block) = element(self.format)?;
        let lines = (u64::from(self.height).div_ceil(block) * u64::from(self.depth)).max(1);
        let row = u64::from(self.width).div_ceil(block) * element;
        let pitch = row.max(1).next_multiple_of(256);
        let host = PlacedFootprint {
            offset: 0,
            row_pitch: u32::try_from(pitch).ok()?,
            ..*self
        };
        Some((host, [pitch * lines, row, lines, u64::from(self.row_pitch)]))
    }
}
const _: () = assert!(size_of::<PlacedFootprint>() == 32);

const NO_FOOTPRINT: PlacedFootprint = PlacedFootprint {
    offset: u64::MAX,
    format: 0,
    width: 0,
    height: 0,
    depth: 0,
    row_pitch: 0,
};

/// One subresource's upload footprint (offset 0), row count and unpadded row size.
fn subresource(desc: &ResourceDesc, index: u32) -> Option<(PlacedFootprint, u32, u64)> {
    const PITCH: u64 = 256;
    if desc.dimension == BUFFER {
        let footprint = PlacedFootprint {
            offset: 0,
            format: 0,
            width: u32::try_from(desc.width).ok()?,
            height: 1,
            depth: 1,
            row_pitch: u32::try_from(desc.width.next_multiple_of(PITCH)).ok()?,
        };
        return (index == 0).then_some((footprint, 1, desc.width));
    }
    let mips = mip_count(desc);
    let slices = if desc.dimension == TEXTURE_3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let mip = index % mips;
    let plane = index / mips / slices;
    let depth_stencil = matches!(desc.format, 19..=22 | 44..=47);
    // Each plane contains all the mip levels and array slices. Depth and
    // stencil copies use separate formats and 512-byte row alignment.
    let (format, pitch_alignment) = match (depth_stencil, plane) {
        (true, 0) => (39, 512), // DXGI_FORMAT_R32_TYPELESS
        (true, 1) => (60, 512), // DXGI_FORMAT_R8_TYPELESS
        (false, 0) => (desc.format, PITCH),
        _ => return None,
    };
    let (element, block) = element(format)?;
    let width = (desc.width >> mip).max(1).next_multiple_of(block);
    let height = (u64::from(desc.height) >> mip)
        .max(1)
        .next_multiple_of(block);
    let depth = if desc.dimension == TEXTURE_3D {
        (u32::from(desc.depth_or_array_size) >> mip).max(1)
    } else {
        1
    };
    let row_size = width / block * element;
    let footprint = PlacedFootprint {
        offset: 0,
        format,
        width: u32::try_from(width).ok()?,
        height: u32::try_from(height).ok()?,
        depth,
        row_pitch: u32::try_from(row_size.next_multiple_of(pitch_alignment)).ok()?,
    };
    Some((footprint, u32::try_from(height / block).ok()?, row_size))
}

/// Places subresources at 512-byte boundaries in an upload buffer.
/// Row pitch is aligned to 512 bytes for depth/stencil planes and 256 bytes
/// otherwise. Unknown sizes give the documented all-ones values.
pub(crate) extern "system" fn copyable_footprints(
    _: This,
    desc: *const ResourceDesc,
    first: u32,
    count: u32,
    base: u64,
    layouts: *mut PlacedFootprint,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    const PLACEMENT: u64 = 512;
    // SAFETY: the title passes a description (null is tolerated).
    let desc = unsafe { desc.as_ref() };
    let mut end = base;
    let mut known = desc.is_some();
    for i in 0..count {
        let one = desc.and_then(|d| subresource(d, first + i));
        let (layout, row_count, row_size) = match one {
            Some((mut footprint, row_count, row_size)) => {
                footprint.offset = end.next_multiple_of(PLACEMENT);
                let pitch = u64::from(footprint.row_pitch);
                let lines = u64::from(row_count) * u64::from(footprint.depth);
                end = footprint.offset + pitch * lines.saturating_sub(1) + row_size;
                (footprint, row_count, row_size)
            }
            None => {
                known = false;
                (NO_FOOTPRINT, u32::MAX, u64::MAX)
            }
        };
        let i = i as usize;
        // SAFETY: each output is null or holds `count` entries.
        unsafe {
            if !layouts.is_null() {
                layouts.add(i).write(layout);
            }
            if !rows.is_null() {
                rows.add(i).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(i).write(row_size);
            }
        }
    }
    if !known {
        tracing::warn!(?desc, "no footprint for this resource");
    }
    if !total.is_null() {
        // SAFETY: checked non-null.
        unsafe { total.write(if known { end - base } else { u64::MAX }) };
    }
}

/// Device method: the footprint of resources placed one after another.
/// Returns a 16-byte value, through a hidden first argument. Invalid input
/// gives the documented size `u64::MAX`.
pub(crate) extern "system" fn allocation_info(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(place(descs.iter(), |_, _| ())) };
    out
}

/// The newer description: the plain one, then a sampler feedback mip
/// region (width, height, depth).
#[repr(C)]
pub(crate) struct ResourceDesc1 {
    desc: ResourceDesc,
    mip_region: [u32; 3],
}
const _: () = assert!(size_of::<ResourceDesc1>() == 72);

/// Where one resource goes in [`allocation_info2`]'s placement.
#[repr(C)]
pub(crate) struct AllocationInfo1 {
    offset: u64,
    alignment: u64,
    size: u64,
}

/// Device method 0x360 (`ID3D12Device8`): [`allocation_info`] for newer
/// descriptions, also telling where each resource goes.
pub(crate) extern "system" fn allocation_info2(
    out: *mut AllocationInfo,
    _: This,
    _visible: u32,
    count: u32,
    descs: *const ResourceDesc1,
    each: *mut AllocationInfo1,
) -> *mut AllocationInfo {
    let descs = if descs.is_null() {
        &[][..]
    } else {
        // SAFETY: the title passes `count` descriptions.
        unsafe { std::slice::from_raw_parts(descs, count as usize) }
    };
    let total = place(descs.iter().map(|d| &d.desc), |i, info| {
        if !each.is_null() {
            // SAFETY: the title passes room for `count` entries.
            unsafe { each.add(i).write(info) };
        }
    });
    // SAFETY: the caller passes room for the value.
    unsafe { out.write(total) };
    out
}

/// Resources placed one after another: the whole footprint, telling `each`
/// where every resource goes. Unknown sizes give the documented `u64::MAX`.
fn place<'a>(
    descs: impl Iterator<Item = &'a ResourceDesc>,
    mut each: impl FnMut(usize, AllocationInfo1),
) -> AllocationInfo {
    let mut total = AllocationInfo {
        size: 0,
        alignment: KIB_64,
    };
    for (i, desc) in descs.enumerate() {
        let Some(one) = footprint(desc) else {
            tracing::warn!(?desc, "no size for this resource");
            each(
                i,
                AllocationInfo1 {
                    offset: u64::MAX,
                    alignment: 0,
                    size: u64::MAX,
                },
            );
            return AllocationInfo {
                size: u64::MAX,
                alignment: 0,
            };
        };
        tracing::debug!(?desc, ?one, "allocation info");
        let offset = total.size.next_multiple_of(one.alignment);
        each(
            i,
            AllocationInfo1 {
                offset,
                alignment: one.alignment,
                size: one.size,
            },
        );
        total.size = offset + one.size;
        total.alignment = total.alignment.max(one.alignment);
    }
    total
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Maps the physical pages behind one range of title memory at another,
/// `(to, from, len)` (`from` 0 unmaps); false on failure.
pub type PageMapper = fn(u64, u64, u64) -> bool;
static PAGE_MAPPER: std::sync::OnceLock<PageMapper> = std::sync::OnceLock::new();

/// The runtime's page mapper, for the queues' page-mapping copies (memory
/// is the runtime's, as on the console).
pub fn use_page_mapper(mapper: PageMapper) {
    let _ = PAGE_MAPPER.set(mapper);
}

/// As a [`PageMapper`], many at once: `(to, from, len)` each, in order.
pub type ManyPageMapper = fn(&[(u64, u64, u64)]) -> bool;

static MANY_PAGE_MAPPER: std::sync::OnceLock<ManyPageMapper> = std::sync::OnceLock::new();

/// The runtime's mapper of many pages at once.
pub fn use_many_page_mapper(mapper: ManyPageMapper) {
    let _ = MANY_PAGE_MAPPER.set(mapper);
}

pub(crate) fn many_page_mapper() -> Option<ManyPageMapper> {
    MANY_PAGE_MAPPER.get().copied()
}

pub(crate) fn page_mapper() -> Option<PageMapper> {
    PAGE_MAPPER.get().copied()
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::info!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heap"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    #[cfg(windows)]
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
#[cfg(windows)]
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    pub(crate) state: std::sync::atomic::AtomicU32,
    /// The bytes the host gives it.
    bytes: u64,
    /// Whether its contents come from title memory ([`fills`]): counted in
    /// [`KINDS`] while it lives.
    filled: bool,
    /// Made without memory of its own (`crate::tiles`): the tiles its
    /// levels have been given. Its `bytes` are 0: what it holds of the card
    /// is counted there.
    pub(crate) tiled: Option<crate::tiles::Tiled>,
    /// The title's level its level 0 is ([`held_only`]): larger levels have
    /// no place in it.
    pub(crate) base: u32,
    /// Tells host copies apart that one texture had one after the other.
    pub(crate) serial: u64,
    /// Made in place of one with fewer levels: the slots that show that one
    /// are made again once this one was filled whole.
    pub(crate) grown: std::sync::atomic::AtomicBool,
    /// What the last submitted upload put in it.
    pub(crate) holds: std::sync::Arc<Holds>,
    /// The same of its later levels alone ([`HeldLevels`]).
    pub(crate) levels: std::sync::Arc<HeldLevels>,
    /// Who makes its first upload (`crate::texture::ahead`).
    pub(crate) ahead: std::sync::atomic::AtomicU8,
    /// Made whole from the store (`crate::texstore`): its levels below the
    /// first one title memory holds, until a list copies them; then how
    /// many levels the copy put in (its views show them).
    pub(crate) prefill: std::sync::Mutex<Option<(u32, std::sync::Arc<Vec<u8>>)>>,
    pub(crate) prefilled: std::sync::atomic::AtomicU32,
    /// The host copy with fewer levels this one was made in place of, while
    /// that one is alive and this one is not uploaded whole: the levels both
    /// have and the title has not written since are copied from it on the
    /// card (`VICTORY_KEEP_LEVELS`, `crate::texture` `card_offer`).
    pub(crate) before: std::sync::Mutex<Option<std::sync::Weak<HostTexture>>>,
    /// What its last upload brought was read from title memory after this
    /// asking was numbered (`crate::watch::next_asking`; 0: not known, or not
    /// the whole texture), and is there once this submission has run
    /// ([`there_now`]).
    read_at: std::sync::atomic::AtomicU64,
    after: std::sync::atomic::AtomicU64,
    /// True once at least one real upload (`ahead::finish`, `PreludeUpload::finish_refresh`,
    /// `prefill_levels`, or on-demand tile upload) has been scheduled/completed for this
    /// host texture. Prevents `texture_slots_flip` from ever exposing raw recycled VRAM
    /// from `pool.rs` when `Staging::refresh()` aborts at submission time.
    pub(crate) ever_uploaded: std::sync::atomic::AtomicBool,
    /// The texture's flags (asked once: the runtime takes 100 ns to say, and
    /// every texture of every draw is asked about).
    flags: u32,
    /// The subresources lists' copies and resolves write on the host:
    /// uploads from title memory leave them as they are.
    pub(crate) gpu_written: crate::texture::GpuWritten,
    /// Pool block index cached once at creation (`None` for committed/reserved
    /// textures), avoiding 100k+ global `WHERE` mutex lookups during sweeps.
    block: Option<usize>,
    /// Set when `let_go_idle` hands this copy to `host::retire` so `Drop`
    /// decrements [`RETIRED_TEXTURE_BYTES`].
    retired_counted: std::sync::atomic::AtomicBool,
    /// Created via `ID3D12Device10::CreateCommittedResource3` with
    /// `DXGI_FORMAT_R9G9B9E5_SHAREDEXP` in its castable-format list, so
    /// placed R9G9B9E5 views can sample this R32_UINT texture directly
    /// without a staging copy.
    pub(crate) castable_r9g9b9e5: bool,
}

/// What a host copy was filled with last: the first level of it and the
/// hash of the title memory it was read from.
#[cfg(windows)]
pub(crate) type Holds = std::sync::Mutex<Option<(u32, crate::texture::Digest)>>;

/// Of what a host copy was filled with last ([`Holds`], told by its digest
/// here): the digest of as many bytes from the start as the levels from a
/// later one on take, for each such number of bytes. The smaller levels lie
/// first, and a texture the title moves may have only those at its new place.
#[cfg(windows)]
pub(crate) type HeldLevels = std::sync::Mutex<Option<(crate::texture::Digest, Vec<(usize, crate::texture::Digest)>)>>;

/// [`HostTexture::serial`] of the last one made.
#[cfg(windows)]
static SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
#[cfg(windows)]
type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds (run 23), on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
#[cfg(windows)]
struct Hosted {
    /// The host copy (and twin) once made. Taken out again only by
    /// [`let_go_idle`] and when the title releases the resource.
    made: std::sync::Mutex<Option<Made>>,
    /// The state and clear value the title created the texture with.
    state: u32,
    clear: Option<[u32; 5]>,
    /// When the host copy was last asked for (`crate::host::moment`),
    /// written under `made`'s lock.
    used: std::sync::atomic::AtomicU64,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// Its host copy was let go as idle once.
    gone: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// The lowest level a view asked for since it had no host copy
    /// ([`want_level`]; `u32::MAX`: none said).
    wanted: std::sync::atomic::AtomicU32,
    /// The next host copy takes the place of one with fewer levels.
    grown: std::sync::atomic::AtomicBool,
    /// The first level a partly mapped placed texture is shown from
    /// ([`show_whole_from`]; 0: from where its views say).
    shown: std::sync::atomic::AtomicU32,
    /// That one, for the next host copy to take the levels both have from
    /// on the card (`crate::texture` `card_offer`); not held: it goes as
    /// any copy replaced does.
    replaced: std::sync::Mutex<Option<std::sync::Weak<HostTexture>>>,
}

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`VICTORY_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    !crate::tiles::wanted()
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After victory-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &victory_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first.min(layout.first_tail_mip).min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size { first } else { 0 }
}

/// The share of the card's local VRAM budget in use, in percent (cached for
/// a tenth of a second via [`crate::host::now_ms`]).
#[cfg(windows)]
fn video_memory_percent() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 8 == tenth {
        return last & 0xff;
    }
    let pct = crate::host::host()
        .and_then(|h| h.video_memory())
        .and_then(|[budget, used, ..]| (budget > 0).then(|| ((u128::from(used) * 100) / u128::from(budget)).min(255) as u64))
        .unwrap_or(0);
    LAST.store((tenth << 8) | pct, Relaxed);
    pct
}

/// How many of a streamed placed 2D texture's largest mips to skip so no side
/// passes `VICTORY_TEXTURE_MAX` (0: uncapped; unset: 1024, then 512 from 92 %
/// of the VRAM budget and 256 from 97 %, after `VIctory-vitesse` 7ada43b6).
/// Keeps 16 GB cards from filling VRAM and stalling thousands of textures.
#[cfg(windows)]
fn over_cap(desc: &ResourceDesc) -> u32 {
    static SET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let set = *SET.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    if set == Some(0) {
        return 0;
    }
    let max = set.unwrap_or_else(|| pressure_side_now(video_memory_percent()));
    let mut skip = 0u32;
    while (desc.width >> skip) > max || (u64::from(desc.height) >> skip) > max {
        if skip + 1 >= u32::from(desc.mip_levels) {
            break;
        }
        skip += 1;
    }
    skip
}

/// [`pressure_side`] at `percent` of the budget in use with the lines as
/// they are set: the policy's (`crate::vram::target_percent`), moved
/// halfway to the room's with `VICTORY_LEVELS_MIDWAY` ([`midway`]).
#[cfg(windows)]
fn pressure_side_now(percent: u64) -> u64 {
    static MIDWAY: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let set = *MIDWAY.get_or_init(|| std::env::var_os("VICTORY_LEVELS_MIDWAY").map(|v| v != "0"));
    let on = set.unwrap_or_else(crate::vram::gap_on);
    let stop = crate::vram::room_percent();
    let line = crate::vram::on().then(crate::vram::target_percent);
    pressure_side(percent, line.map(|line| midway(line, stop, on)), stop)
}

/// Where the 512-texel step of [`pressure_side`] begins: at the policy's
/// `line`, or with `on` halfway from it to `stop`, the line new textures
/// stop at (`VICTORY_LEVELS_MIDWAY`, `1` or `0`; unset, on with the gap of
/// [`crate::vram::gap_on`] and off without it).
///
/// The sweep holds what is in use at its line, not under it: after the
/// budget fell to 11,810 MB in play-20261128-105108-fast-softpages every one
/// of the policy's looks for the remaining three and a half minutes was over
/// the line, at 85 to 88 % of the budget, so with the step at the line every
/// copy made in that time got at most 512 texels a side, a quarter of the
/// texels of one at 1,024, and kept them until it was let go (only a new
/// view of the title's, `want_level`, makes it again). Halfway (87 % at 85
/// and 90, 89 % at 85 and 93) the step falls where the room new textures
/// take is short. It spends up to four times the memory on a copy made
/// between the two lines, which the sweep takes back from idle copies. With
/// the gap the card stands between the two lines by design, so there the
/// step at the drain's line would hold every new copy to 512 texels for
/// good, and the room the gap opens would go unused.
#[cfg(any(windows, test))]
fn midway(line: u64, stop: u64, on: bool) -> u64 {
    if on && stop > line { line + (stop - line) / 2 } else { line }
}

/// Since the start: host copies made with fewer levels than their view
/// shows because of the card's pressure ([`over_cap`]), by the largest side
/// they got: 1,024, 512, 256 (or another, set by `VICTORY_TEXTURE_MAX`).
#[cfg(windows)]
pub(crate) static PRESSED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Counts a copy of `desc` made from level `base` for views from `first`
/// in [`PRESSED`], if the card's pressure took levels from it.
#[cfg(windows)]
fn note_pressed(desc: &ResourceDesc, first: u32, base: u32) {
    if base <= first || over_cap(desc) <= first {
        return;
    }
    // (`VICTORY_TEXTURE_MAX` set: the fourth count.)
    static SET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let slot = if *SET.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_MAX").is_some()) {
        3
    } else {
        match pressure_side_now(video_memory_percent()) {
            1024 => 0,
            512 => 1,
            256 => 2,
            _ => 3,
        }
    };
    PRESSED[slot].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The largest side a new host copy of a streamed placed texture gets at
/// `percent` of the card's budget in use ([`over_cap`]).
///
/// Under `VICTORY_VRAM_POLICY` (`line`: its [`crate::vram::target_percent`])
/// fewer levels come before refusing: 1,024 under the policy's line, 512
/// from it, 256 from the line where new textures stop
/// ([`crate::vram::room_percent`]), so a texture made then is a sixteenth of one made at
/// 1,024 and is made rather than held back black (`draw.rs`
/// `small_on_full_card`). The title rewrites a texture's view as it streams
/// its levels in, and the copy is made again with them then
/// ([`want_level`]), once the card has room. Without the policy, the steps
/// of before: 512 from 92 %, 256 from 97 %.
#[cfg(any(windows, test))]
fn pressure_side(percent: u64, line: Option<u64>, stop: u64) -> u64 {
    match line {
        Some(line) if percent >= stop.max(line) => 256,
        Some(line) if percent >= line => 512,
        Some(_) => 1024,
        None if percent >= 97 => 256,
        None if percent >= 92 => 512,
        None => 1024,
    }
}

/// The bytes the host copy of the placed texture described by `desc` (the
/// title's words) would take if made now for a view from level `first` (with
/// the levels [`base_level`] leaves it now): for the texture pass to tell a
/// texture it can make on a full card at a few levels. `None`: not a texture
/// the title fills, or no layout known.
#[cfg(windows)]
pub(crate) fn copy_bytes_now(desc: &[u32; 14], first: u32) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if !fills(&d) {
        return None;
    }
    let base = if held_only() { base_level(&d, first) } else { 0 };
    footprint(&d.from_level(base)).map(|f| f.size)
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`], [`over_cap`];
/// block-compressed formats in whole blocks).
#[cfg(windows)]
fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    base_from(desc, first.max(over_cap(desc)))
}

/// [`base_level`] whatever the card's pressure.
#[cfg(windows)]
fn base_from(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// Top levels left out of host copies of placed textures the title fills
/// (`VICTORY_TEXTURE_MIP_DROP=0..3`, `0` if unset: none). A copy starts at
/// that level, views below it show it (`descriptor::host::from_base`), and
/// uploads read from it.
#[cfg(windows)]
pub(crate) fn texture_mip_drop() -> u32 {
    static DROP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *DROP.get_or_init(|| {
        let drop = std::env::var("VICTORY_TEXTURE_MIP_DROP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0)
            .min(3);
        if drop > 0 {
            tracing::info!(
                mip_drop = drop,
                min_size = mip_drop_min_size(),
                levels_on_demand = crate::tiles::wanted(),
                held_levels = held_only(),
                "texture mip drop: host copies of placed textures start that many levels down"
            );
        }
        drop
    })
}

/// Width and height a texture needs for [`texture_mip_drop`]
/// (`VICTORY_TEXTURE_MIP_DROP_MIN_SIZE`, default `1024`).
#[cfg(windows)]
fn mip_drop_min_size() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_MIP_DROP_MIN_SIZE")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1024)
    })
}

/// First level of a host copy of `desc` under [`texture_mip_drop`]: `0` under
/// the minimum size, at least two levels kept, and valid for [`base_level`].
#[cfg(windows)]
fn mip_drop_base(desc: &ResourceDesc) -> u32 {
    mip_drop_base_with(desc, texture_mip_drop(), mip_drop_min_size())
}

/// The level a drop of `drop` starts a copy at, at least two levels kept;
/// [`base_from`] then rounds it to a level the host can take.
#[cfg(any(windows, test))]
fn mip_drop_level(desc: &ResourceDesc, drop: u32) -> u32 {
    drop.min(u32::from(desc.mip_levels).saturating_sub(2))
}

#[cfg(windows)]
fn mip_drop_base_with(desc: &ResourceDesc, drop: u32, min_size: u64) -> u32 {
    if drop == 0 || desc.width < min_size || u64::from(desc.height) < min_size {
        return 0;
    }
    base_from(desc, mip_drop_level(desc, drop))
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels, for as long as a thread
/// that asked for one may still be about to record its use
/// ([`host_resource`]): when, and the copy.
#[cfg(windows)]
static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// The larger levels of placed texture `r`, first viewed from level
/// `first`, if the store has them (`crate::texstore`): the level the title's
/// memory is read from, and the levels below it as the host lays them out.
#[cfg(windows)]
fn stored_levels(r: &Resource, first: u32) -> Option<(u32, std::sync::Arc<Vec<u8>>)> {
    if !crate::texstore::on() || r.desc.depth_or_array_size != 1 || r.desc.sample_count > 1 {
        return None;
    }
    let t = texture_layout(&r.desc).filter(|t| t.planes.len() == 1)?;
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return None;
    }
    let level = read_from(layout, first);
    let len = crate::texstore::key_levels(layout, u32::from(r.desc.mip_levels))
        .into_iter()
        .find(|&(k, _)| k == level)?
        .1 as usize;
    let mut smaller = vec![0u8; len];
    if crate::host::read_there(r.data().cast_const(), &mut smaller) != len {
        return None;
    }
    crate::texstore::find(r.desc.shape(), level, &smaller).map(|bytes| (level, bytes))
}

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether `this` has a host copy whose contents are ready to be exposed to
/// shaders as of completed GPU submission `finished`:
/// - `Some(0)`: ready right now (either host-owned/GPU-written/prefilled, or
///   uploaded and its submission has finished on the GPU).
/// - `Some(after)` (`after > finished`): an upload was submitted on submission
///   `after` and is still in flight on the GPU.
/// - `None`: a title-written texture whose host copy has NEVER been uploaded
///   (e.g. `Staging::refresh()` aborted at submission time), so flipping a slot
///   to it would expose raw recycled `pool.rs` VRAM.
#[cfg(windows)]
pub(crate) fn copy_ready_for_flip(this: This, finished: u64) -> Option<u64> {
    use std::sync::atomic::Ordering::{Acquire, SeqCst};
    if this.is_null()
        || !title_fills(this)
        || crate::texture::host_wrote(this as usize)
        || alias_of(this).is_some()
    {
        return Some(0);
    }
    let copy = made_copy(this)?;
    if copy.gpu_written.any_submitted() || copy.prefilled.load(Acquire) > 0 {
        return Some(0);
    }
    if !copy.ever_uploaded.load(Acquire) {
        return None;
    }
    let after = copy.after.load(SeqCst);
    if after <= finished { Some(0) } else { Some(after) }
}

/// Whether `this`'s host copy has already landed on the GPU and can be mirrored
/// immediately without exposing unuploaded/in-flight VRAM.
#[cfg(windows)]
pub(crate) fn copy_landed(this: This) -> bool {
    copy_ready_for_flip(this, crate::host::submissions().1) == Some(0)
}

/// Whether `this`'s host copy has actually received uploaded levels covering
/// `whole`, so unclamping `partly_shown` to `whole` will not expose unuploaded
/// top mips.
#[cfg(windows)]
pub(crate) fn copy_uploaded_covers(this: This, whole: u32) -> bool {
    use std::sync::atomic::Ordering::Acquire;
    let Some(copy) = made_copy(this) else {
        return false;
    };
    if copy.gpu_written.any_submitted() || copy.prefilled.load(Acquire) > 0 {
        return true;
    }
    if !copy.ever_uploaded.load(Acquire) {
        return false;
    }
    copy.holds
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .is_some_and(|(from, _)| from <= whole.max(copy.base))
}

/// Whether title texture `this` has a host copy now that holds the levels a
/// view from level `first` shows: making its slot takes none of the card's
/// memory (as [`want_level`] judges it: no copy with more levels is due).
/// Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_covers(this: This, first: u32) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return false;
    }
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    made.as_ref().is_some_and(|(host, _)| !held_only() || host.base == 0 || host.base <= base_level(&r.desc, first))
}

/// What [`there_now`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum There {
    /// The copy holds what the view shows, on the card.
    Yes = 0,
    /// There is no copy with those levels.
    NoCopy = 1,
    /// Its upload has not run yet, or what it was filled from is not known.
    Filling = 2,
    /// Its title memory changed since, or nothing tells whether it did.
    Changed = 3,
}

/// [`there_now`] by what is known of a copy: filled from what was read after
/// the asking `read_at` (0: not known), by a submission that has run or not,
/// its title memory unchanged since or not.
#[cfg(any(windows, test))]
fn there(covers: bool, read_at: u64, ran: bool, unchanged: impl FnOnce(u64) -> bool) -> There {
    if !covers {
        There::NoCopy
    } else if read_at == 0 || !ran {
        There::Filling
    } else if !unchanged(read_at) {
        There::Changed
    } else {
        There::Yes
    }
}

/// Whether the texture placed at `address` (its description's words `desc`)
/// has a host copy that holds what a view from level `first` shows, as title
/// memory has it now, with its upload run: a slot written with such a view
/// can show it at once (`descriptor::host`, `VICTORY_SHOW_KNOWN`). Says so
/// only of memory the runtime's table of streamed pages shows, whose every
/// change is stamped (`crate::soft::unchanged_since`). A use of the texture
/// if so.
#[cfg(windows)]
pub(crate) fn there_now(address: u64, desc: &[u32; 14], first: u32) -> There {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    let Some(this) = placed_known(address, desc) else {
        return There::NoCopy;
    };
    let r = resource(this);
    if !fills(&r.desc) || !held_only() {
        return There::NoCopy;
    }
    // (Not waited for: whoever makes it now shows it later, as before.)
    let Ok(made) = r.host.made.try_lock() else {
        return There::Filling;
    };
    let Some((host, _)) = made.as_ref() else {
        return There::NoCopy;
    };
    let covers = host.tiled.is_none() && (host.base == 0 || host.base <= base_level(&r.desc, first));
    let held = host.holds.lock().unwrap_or_else(|e| e.into_inner()).map(|(from, _)| from);
    // (A copy in place of one with fewer levels is not whole until its
    // `grown` is taken; one filled from a later level than the view's is
    // without the ones before it.)
    let whole = !host.grown.load(Relaxed) && held.is_some_and(|from| from <= first.max(host.base));
    let read_at = if whole { host.read_at.load(SeqCst) } else { 0 };
    let ran = host.after.load(SeqCst) <= crate::host::submissions().1;
    let bytes = held.and_then(|from| placed_bytes_from(&r.desc.words(), from));
    let found = there(covers, read_at, ran, |asked| {
        bytes.is_some_and(|bytes| crate::soft::unchanged_since(address as usize, bytes as usize, asked))
    });
    if found == There::Yes && (crate::texture::host_wrote(this as usize) || alias_of(this).is_some()) {
        return There::NoCopy;
    }
    if found == There::Yes {
        let now = crate::host::moment();
        if r.host.used.load(Relaxed) != now {
            r.host.used.store(now, Relaxed);
        }
    }
    found
}

/// Counted (`crate::late`): why [`there_now`] found no copy of what a slot
/// was written with.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn no_copy_why(address: u64, desc: &[u32; 14], first: u32) {
    use crate::late::Missing;
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::late::on() {
        return;
    }
    let mut had = false;
    let why = match placed_known(address, desc) {
        None => Missing::Unnamed,
        Some(this) => {
            let r = resource(this);
            let other = !fills(&r.desc) || !held_only() || crate::texture::host_wrote(this as usize) || alias_of(this).is_some();
            let needed = base_level(&r.desc, first);
            match r.host.made.try_lock().ok().as_deref() {
                None => Missing::Other,
                Some(_) if other => Missing::Other,
                Some(Some((host, _))) if host.tiled.is_none() && host.base > needed => Missing::Fewer,
                Some(Some(_)) => Missing::Other,
                Some(None) => {
                    let gone = crate::late::let_go_ago(this as usize, needed);
                    // (The sweep's letting go leaves the last levels' mark.)
                    let again = r.host.grown.load(Relaxed) && r.host.wanted.load(Relaxed) != u32::MAX;
                    had = !again && gone.is_some_and(|(_, had)| had);
                    Missing::None { again, gone: gone.map(|(ms, _)| ms) }
                }
            }
        }
    };
    crate::late::missing(why, had, address, first, placed_bytes_from(desc, first).unwrap_or(0));
}

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !(held_only() || texture_mip_drop() > 0) {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    if r.desc.mip_levels > 1 {
        crate::texlate::viewed(this as usize, first);
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    if host.base == 0 || host.base <= base_level(&r.desc, first).max(mip_drop_base(&r.desc)) {
        return;
    }
    // The texture of a view a copy went into holds what title memory does
    // not: made again from title memory it would lose that
    // (`VICTORY_PLACED_COPIED`, [`placed_twins`]). It is made whole before
    // it is first copied into (`crate::texture::twin_copy`), so this keeps
    // a whole one.
    if placed_copied() && crate::texture::host_wrote(this as usize) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        *r.host.replaced.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::downgrade(&old.0));
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
    }
}

/// Counts for the memory line: host copies of textures the title fills
/// alive and their bytes; such copies let go as idle since the start and
/// their bytes; made again after that and their bytes; and host copies made
/// since the start.
#[cfg(windows)]
pub(crate) static KINDS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every title texture alive (not buffers), by address: for the sweep and
/// the memory line. A texture leaves the table before it is freed.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Threads that wait for [`TEXTURES`] ([`in_parts`] lets them have it first).
#[cfg(windows)]
static TEXTURES_WANTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(windows)]
fn textures() -> std::sync::MutexGuard<'static, std::collections::BTreeSet<usize>> {
    use std::sync::atomic::Ordering::Relaxed;
    if let Ok(all) = TEXTURES.try_lock() {
        return all;
    }
    let began = std::time::Instant::now();
    let all = held_counted(&TEXTURES, &TEXTURES_WANTED);
    let us = began.elapsed().as_micros() as u64;
    TEXTURES_WAITED[0].fetch_add(1, Relaxed);
    TEXTURES_WAITED[1].fetch_add(us, Relaxed);
    TEXTURES_WAITED[2].fetch_max(us, Relaxed);
    all
}

/// `table` locked, this thread counted in `wanted` while it waits for it.
#[cfg(windows)]
fn held_counted<'a, T>(table: &'a std::sync::Mutex<T>, wanted: &std::sync::atomic::AtomicU32) -> std::sync::MutexGuard<'a, T> {
    use std::sync::atomic::Ordering::SeqCst;
    match table.try_lock() {
        Ok(held) => held,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            wanted.fetch_add(1, SeqCst);
            let held = table.lock().unwrap_or_else(|e| e.into_inner());
            wanted.fetch_sub(1, SeqCst);
            held
        }
    }
}

/// Whether a walk over the table of textures lets it go between parts
/// (`VICTORY_TABLE_PARTS`, on; `0`: held for the whole walk, as before).
///
/// A texture leaves the table before it is freed, so a walk that looks at
/// textures holds the table's lock; and every texture made, placed or freed
/// waits for that. The sweep's walk, once a second, held it for 34 ms at the
/// median and 119 at the most (profile of play-20261128-170540: all its
/// choosing and sorting, not only the 8 ms its line counts), the memory line's
/// walk of diagnostics builds up to 113 ms every five seconds. In the 375 s of
/// that run the title's threads waited 5.2 s for it, its main thread for up to
/// 78 ms at a time, and the threads that translate lists 23.8 s, three quarters
/// of it during a sweep.
#[cfg(windows)]
const fn table_parts() -> bool {
    true
}

/// How long a part of a walk holds the table, and how many it looks at.
#[cfg(windows)]
const PART_FOR: std::time::Duration = std::time::Duration::from_micros(100);
#[cfg(windows)]
const PART_OF: usize = 64;

/// Calls `f` with each member of `table` from `from` on, at most `most`, until
/// it says no, in order, the table held while it does: let go and taken again
/// every [`PART_OF`] of them or [`PART_FOR`], behind the threads that wait for
/// it meanwhile (`wanted`). What joins the table behind the place the walk is
/// at is not seen by it; what leaves it is seen before or not at all. Not
/// `parts`: held throughout.
#[cfg(windows)]
fn in_parts(
    table: &std::sync::Mutex<std::collections::BTreeSet<usize>>,
    wanted: &std::sync::atomic::AtomicU32,
    parts: bool,
    from: usize,
    most: usize,
    mut f: impl FnMut(usize) -> bool,
) {
    let mut next = std::ops::Bound::Included(from);
    let mut left = most;
    loop {
        let all = held_counted(table, wanted);
        let began = std::time::Instant::now();
        let mut looked = 0;
        let mut more = false;
        for &at in all.range((next, std::ops::Bound::Unbounded)) {
            if left == 0 || !f(at) {
                return;
            }
            left -= 1;
            looked += 1;
            next = std::ops::Bound::Excluded(at);
            if parts && (looked >= PART_OF || (looked & 15 == 0 && began.elapsed() >= PART_FOR)) {
                more = true;
                break;
            }
        }
        drop(all);
        if !more {
            return;
        }
        let_in(wanted);
    }
}

/// [`in_parts`] for those of `members` that are still in the table.
#[cfg(windows)]
fn in_parts_of<T>(
    table: &std::sync::Mutex<std::collections::BTreeSet<usize>>,
    wanted: &std::sync::atomic::AtomicU32,
    parts: bool,
    members: &[T],
    at: impl Fn(&T) -> usize,
    mut f: impl FnMut(&T) -> bool,
) {
    for part in members.chunks(if parts { PART_OF / 8 } else { members.len().max(1) }) {
        let all = held_counted(table, wanted);
        for member in part {
            if all.contains(&at(member)) && !f(member) {
                return;
            }
        }
        drop(all);
        if parts {
            let_in(wanted);
        }
    }
}

/// Between two parts: those that wait for the table have it first (they were
/// woken when it was let go; a thread that takes it again at once would keep
/// it from them), within a bound.
#[cfg(windows)]
fn let_in(wanted: &std::sync::atomic::AtomicU32) {
    let began = std::time::Instant::now();
    while wanted.load(std::sync::atomic::Ordering::SeqCst) > 0 && began.elapsed() < std::time::Duration::from_millis(1) {
        std::thread::yield_now();
    }
}

/// Every texture alive, as [`in_parts`] goes over them.
#[cfg(windows)]
fn each_texture(f: impl FnMut(usize) -> bool) {
    in_parts(&TEXTURES, &TEXTURES_WANTED, table_parts(), 0, usize::MAX, f);
}

/// Since the start: how often [`textures`] was waited for (a thread that made
/// or released a texture while the sweep looked, or the sweep itself), the
/// microseconds, the longest.
#[cfg(windows)]
pub(crate) static TEXTURES_WAITED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
#[cfg(windows)]
static TARGETS_AT: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other was filled from title memory, which nothing
/// writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light (run 88).
/// `VICTORY_ALIAS_COPY=0`: none is found, as before; `=1`: only textures
/// of one level and one layer, as at first.
#[cfg(windows)]
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if this.is_null()
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "0"))
    {
        return None;
    }
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole =
        *WHOLE.get_or_init(|| std::env::var_os("VICTORY_ALIAS_COPY").is_none_or(|v| v != "1"));
    let r = resource(this);
    // A level count of 0 asks for a full chain: not counted here.
    let one = |d: &ResourceDesc| {
        d.dimension != BUFFER
            && d.mip_levels >= 1
            && d.depth_or_array_size >= 1
            && (whole || (d.mip_levels == 1 && d.depth_or_array_size == 1))
            && d.sample_count <= 1
    };
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    let o = resource(other);
    const DEPTH: u32 = 0x2;
    let same = one(&o.desc)
        && o.desc.dimension == r.desc.dimension
        && o.desc.width == r.desc.width
        && o.desc.height == r.desc.height
        && o.desc.mip_levels == r.desc.mip_levels
        && o.desc.depth_or_array_size == r.desc.depth_or_array_size
        && o.desc.flags & DEPTH == 0
        && target_format(o.desc.format) == o.desc.format
        && element(o.desc.format).is_some_and(|e| e.1 == 1 && Some(e) == element(r.desc.format));
    if !same && r.desc.sample_count <= 1 {
        // What shaders wrote there is on the card in the other texture; this
        // one is filled from title memory, which they never reached. Each
        // kind of pair is said once.
        static SAID: std::sync::Mutex<std::collections::BTreeSet<[u32; 6]>> =
            std::sync::Mutex::new(std::collections::BTreeSet::new());
        let pair = [
            r.desc.width as u32,
            r.desc.height,
            r.desc.format,
            o.desc.width as u32,
            o.desc.height,
            o.desc.format,
        ];
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() < 64 && said.insert(pair) {
            tracing::warn!(
                view = ?this,
                texture = ?other,
                "a placed texture lies where a texture the host writes does, and is not like it (width, height, format of each): {pair:?}, levels {} and {}, layers {} and {}",
                r.desc.mip_levels, o.desc.mip_levels, r.desc.depth_or_array_size, o.desc.depth_or_array_size
            );
        }
    }
    same.then_some(other)
}

/// Whether host copies are made on first use. On by default;
/// `VICTORY_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// The bytes of title memory texture `this` takes whole (0 for a buffer).
#[cfg(windows)]
pub(crate) fn title_texture_bytes(this: This) -> u64 {
    if this.is_null() {
        return 0;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER { 0 } else { footprint(&r.desc).map_or(0, |f| f.size) }
}

/// Whether the host supports `D3D12_FEATURE_D3D12_OPTIONS12::RelaxedFormatCastingSupported`
/// and `ID3D12Device10::CreateCommittedResource3`, allowing R32_UINT UAV textures
/// to be sampled directly as R9G9B9E5_SHAREDEXP without a staging copy.
#[cfg(windows)]
fn relaxed_format_casting() -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var_os("VICTORY_DIRECT_ALIAS").is_some_and(|v| v == "0") {
            return false;
        }
        let Some(host) = crate::host::host() else {
            return false;
        };
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        let supported = ok.is_ok()
            && o.RelaxedFormatCastingSupported.as_bool()
            && o.EnhancedBarriersSupported.as_bool()
            && windows::core::Interface::cast::<ID3D12Device10>(&host.device).is_ok();
        tracing::info!(
            relaxed_format_casting = supported,
            "zero-copy R32_UINT -> R9G9B9E5_SHAREDEXP alias casting"
        );
        supported
    })
}

/// If `this` is a placed `R9G9B9E5_SHAREDEXP` view aliasing a written
/// `R32_UINT`/`R32_TYPELESS` target whose host copy was created with relaxed
/// format casting, returns that target so callers can create the SRV directly
/// on `source` and skip both the staging copy and allocating a duplicate host
/// texture.
#[cfg(windows)]
pub(crate) fn direct_alias_of(this: This) -> Option<This> {
    const R9G9B9E5_SHAREDEXP: u32 = 67;
    if !relaxed_format_casting() {
        return None;
    }
    let source = alias_of(this)?;
    if pc_format(resource(this).desc.format) != R9G9B9E5_SHAREDEXP {
        return None;
    }
    if host_copy_with(source, |t| t.castable_r9g9b9e5) == Some(true) {
        Some(source)
    } else {
        None
    }
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    if let Some(source) = direct_alias_of(this) {
        return host_waits(source);
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.lock().unwrap_or_else(|e| e.into_inner()).is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
fn hosted(this: This, make: bool) -> Option<Made> {
    hosted_with(this, make, Made::clone)
}

/// [`hosted`], with `f` given the host side under the resource's lock instead
/// of a new reference to it: callers that only look (its texture, its state)
/// took and let go of the shared count of the same few textures from every
/// translating thread at once (with the lock, a twentieth of their time in a
/// profile while driving).
#[cfg(windows)]
fn hosted_with<T>(this: This, make: bool, f: impl FnOnce(&Made) -> T) -> Option<T> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        let _made = crate::list::thin::timed(crate::list::thin::Cost::Texture);
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        // `VICTORY_TEXTURE_MIP_DROP` ([`mip_drop_base`]): the host copy
        // starts that many levels down instead of being tiled level by level.
        let dropped = if shape_fits && r.host.placed.load(Relaxed) && alias_of(this).is_none() {
            mip_drop_base(&r.desc)
        } else {
            0
        };
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() && dropped == 0 {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable = texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let partly = readable
                && bytes >= crate::tiles::floor()
                && (crate::tiles::all()
                    || !crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes)).is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly { host_texture_as(&r.desc, r.host.state, clear, true).map(|(t, _, _)| t) } else { None };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels)));
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        let mut prefill = None;
        if texture.is_none() && shape_fits && r.host.placed.load(Relaxed) && held_only() && alias_of(this).is_none() {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            base = base_level(&r.desc, if first == u32::MAX { 0 } else { first }).max(dropped);
            // The store has its larger levels: made whole at once.
            if dropped == 0
                && over_cap(&r.desc) == 0
                && base > 0
                && tiled.is_none()
                && let Some(found) = stored_levels(r, first)
            {
                base = 0;
                prefill = Some(found);
            }
            note_pressed(&r.desc, if first == u32::MAX { 0 } else { first }, base);
        }
        // Top levels dropped from the host copy (`VICTORY_TEXTURE_MIP_DROP`):
        // deeper than the levels its views ask for, or the store's.
        if dropped > base {
            base = dropped;
            prefill = None;
        }
        let (texture, castable_r9g9b9e5, override_state) = match texture {
            Some(texture) => (Some(texture), false, None),
            None => match host_texture(&r.desc.from_level(base), r.host.state, clear) {
                Some((t, castable, st)) => (Some(t), castable, st),
                None => (None, false, None),
            },
        };
        let Some(texture) = texture else {
            r.host.refused.store(true, Relaxed);
            return None;
        };
        let twin = twin_texture(&r.desc, &texture);
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = override_state
            .unwrap_or_else(|| crate::host::legal_state(&texture, crate::host::texture_state(r.host.state)));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.castable_r9g9b9e5 = castable_r9g9b9e5;
        host.base = base;
        *host.prefill.get_mut().unwrap_or_else(|e| e.into_inner()) = prefill;
        let grown = r.host.grown.swap(false, Relaxed);
        host.grown.store(grown, Relaxed);
        // (Taken either way: a copy made after one let go as idle has none.)
        let replaced = r.host.replaced.lock().unwrap_or_else(|e| e.into_inner()).take();
        if grown {
            *host.before.get_mut().unwrap_or_else(|e| e.into_inner()) = replaced;
        }
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.as_ref().map(f)
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    // SAFETY: as in `host_resource`.
    hosted_with(this, false, |(host, _)| unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under the share of the budget the system
/// gives it that [`crate::vram::room_percent`] says (`VICTORY_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). On a small card run as one
/// ([`crate::vram::small_card`]) the limit is a third of the budget, the
/// preserved runs' line. Past the budget the system moves the card's memory
/// into the PC's, which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static ENV_LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = (*ENV_LIMIT.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_BUDGET_MB")
            .ok()
            .and_then(|mb| mb.trim().parse::<u64>().ok())
            .map(|mb| mb << 20)
    }))
    .or_else(|| {
        let limit = crate::vram::small_card::texture_bytes(memory)?;
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            tracing::info!(
                texture_budget_mb = limit >> 20,
                "a small card (VICTORY_SMALL_CARD): host copies of the title's textures are held to a third of the budget \
                 (VICTORY_TEXTURE_BUDGET_MB sets another number, VICTORY_SMALL_CARD=0 turns this off)"
            );
        });
        Some(limit)
    });
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        // (`VICTORY_VRAM_POLICY`: only the room new textures take without a
        // new block counts as free, not the holes of sparse blocks it
        // drains, `crate::vram`.)
        // (`VICTORY_ROOM_HOLES`: and the holes of sparse blocks while the
        // card is under 95 % of its budget, [`policy_free`].)
        Some([budget, used, ..]) => used < room_to(budget, used, true),
        None => filled < WITHOUT_BUDGET,
    }
}

/// [`room`]'s measure with the card's `budget` and the `used` the system
/// counts: what may be in use for new textures to be made still
/// ([`crate::vram::admits_to`], by the room blocks have for new textures and
/// what is kept for card copies of buffers and render targets not made yet).
/// `count`: note the askings only the holes answered.
#[cfg(windows)]
fn room_to(budget: u64, used: u64, count: bool) -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = crate::shadow::card_room_kept() + targets_room_kept();
    let percent = crate::vram::room_percent();
    let free = if crate::vram::on() {
        let (usable, sparse) = crate::pool::room_parts();
        let free = policy_free(budget, used, kept, usable, sparse, room_holes());
        // How often only the holes said yes (for the line).
        if count && used >= crate::vram::admits_to(budget, percent, kept, usable) && used < crate::vram::admits_to(budget, percent, kept, free) {
            ROOM_BY_HOLES.fetch_add(1, Relaxed);
        }
        free
    } else {
        crate::pool::texture_room()
    };
    crate::vram::admits_to(budget, percent, kept, free)
}

/// The bytes new textures may still take before [`room`] says no (0 with
/// no budget known or past the line): what textures made small on a full
/// card may take back for their levels (`draw::regrow_small`).
#[cfg(windows)]
pub(crate) fn room_left(memory: Option<[u64; 4]>) -> u64 {
    match memory {
        Some([budget, used, ..]) if budget > 0 => {
            room_to(budget, used, false).saturating_sub(used)
        }
        _ => 0,
    }
}

/// Under `VICTORY_VRAM_POLICY`, the bytes [`room`] counts as free for new
/// textures: the room of blocks at least half full (`usable`), and with
/// `holes` the holes of the sparse blocks (`sparse`) too while what is in
/// use with what is `kept` stays under 95 % of the budget.
///
/// Without those holes the card had "no room" for good from two minutes
/// into session play-20261127-033951 (an RX 9070 XT, the budget down from
/// 15,419 to 11,900 MB): 10,650 MB in use against a line of 10,741, while
/// the blocks held 1,580 MB of holes in blocks under half full that new
/// textures are cut from all the same when no fuller block has room. New
/// textures were refused and held back for seconds at a time (12,361
/// passes made none), their slots null (black roads) and textures streamed
/// in at small levels kept them (flat palm trees): from slot written to
/// shown went from a mean of 0.6 s to 17.5 s for the slots that waited for
/// their memory, and from 0.3 s to 9.8 s from a small level to the whole
/// texture. A texture that fits a hole takes nothing more of the card; one
/// that does not makes a block, which the cap at 95 % bounds (the policy
/// lets idle textures go from its own line at 90 %).
#[cfg(any(windows, test))]
fn policy_free(budget: u64, used: u64, kept: u64, usable: u64, sparse: u64, holes: bool) -> u64 {
    if holes && u128::from(used.saturating_add(kept)) * 100 < u128::from(budget) * 95 {
        usable.saturating_add(sparse)
    } else {
        usable
    }
}

/// Whether [`room`] counts the holes of sparse blocks as free under the
/// policy ([`policy_free`]; `VICTORY_ROOM_HOLES=0`: only the usable room, as
/// since 1ab90188).
#[cfg(windows)]
pub(crate) fn room_holes() -> bool {
    crate::toggled!("VICTORY_ROOM_HOLES")
}

/// Askings of [`room`] that only the holes of sparse blocks answered yes
/// ([`policy_free`]), since the start.
#[cfg(windows)]
pub(crate) static ROOM_BY_HOLES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `VICTORY_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made. At 720p (Series S,
/// `VICTORY_OUTPUT=1280x720`, scales 0.85-1.0) the world's targets settle
/// around 1.0-1.25 GiB, never reaching half of the 3,072 MiB kept; without
/// the lower floor of [`settle_floor`] the whole ~1.8 GiB left stays counted
/// as used for the session, keeping [`room`] closed and the plan in its
/// urgent eviction mode.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(3072 << 20, |mb| mb.min(8192) << 20)
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    if !crate::toggled!("VICTORY_TARGETS_ROOM_SETTLE") {
        return most.saturating_sub(targets);
    }
    static ROOM: std::sync::Mutex<TargetsRoom> = std::sync::Mutex::new(TargetsRoom::new());
    let mut room = ROOM.lock().unwrap_or_else(|e| e.into_inner());
    room.kept(most, targets, crate::frame::current(), crate::draw::drawn(), crate::host::now_ms())
}

/// Draws a frame on average that tell the world from a menu, a pause screen
/// or a loading transition: ~7-85 a frame in menus, ~250-420 in pause/reload
/// screens, and 1,050-7,500+ in gameplay.
#[cfg(any(windows, test))]
const WORLD_DRAWS_PER_FRAME: u64 = 1_000;
/// Frames between draw-rate samples: one frame is too jittery to tell.
#[cfg(any(windows, test))]
const WORLD_SAMPLE_FRAMES: u64 = 10;
/// How long the draw rate must stay at [`WORLD_DRAWS_PER_FRAME`] or more
/// before the title counts as in the world.
#[cfg(any(windows, test))]
const WORLD_SETTLE_MS: u64 = 20_000;
/// How long it must stay below that before the title counts as having left.
#[cfg(any(windows, test))]
const WORLD_LEAVE_MS: u64 = 5_000;
/// The settle floor while the world is drawing: above the ~652 MiB pre-world
/// footprint and below Series S 720p (~1.0-1.25 GiB) and Series X 1080p
/// (~1.45-1.53 GiB) in-world footprints, neither of which reaches
/// `most / 2` (1,536 MiB of the 3,072 kept).
#[cfg(any(windows, test))]
const TARGETS_WORLD_FLOOR: u64 = 768 << 20;

/// The draw rate, sampled every [`WORLD_SAMPLE_FRAMES`] frames, that tells
/// whether the title is in the world ([`TARGETS_WORLD_FLOOR`]) or in a menu,
/// a pause screen or a load.
#[cfg(any(windows, test))]
struct WorldRate {
    /// The frame and the draws at the last sample.
    frames: u64,
    drawn: u64,
    /// When the rate first went to [`WORLD_DRAWS_PER_FRAME`] or more (none:
    /// it has been below since), and when it first went below.
    world_since: Option<u64>,
    non_world_since: Option<u64>,
    in_world: bool,
}

#[cfg(any(windows, test))]
impl WorldRate {
    const fn new() -> Self {
        Self { frames: 0, drawn: 0, world_since: None, non_world_since: None, in_world: false }
    }

    /// Notes the `drawn` draws run by `frames` frames at `now` (ms), samples
    /// the rate every [`WORLD_SAMPLE_FRAMES`], and answers whether the title
    /// is in the world.
    fn world(&mut self, frames: u64, drawn: u64, now: u64) -> bool {
        let ran = frames.saturating_sub(self.frames);
        if ran >= WORLD_SAMPLE_FRAMES {
            let per_frame = drawn.saturating_sub(self.drawn) / ran;
            self.frames = frames;
            self.drawn = drawn;
            if per_frame >= WORLD_DRAWS_PER_FRAME {
                self.non_world_since = None;
                let since = *self.world_since.get_or_insert(now);
                if now.saturating_sub(since) >= WORLD_SETTLE_MS {
                    self.in_world = true;
                }
            } else {
                self.world_since = None;
                let since = *self.non_world_since.get_or_insert(now);
                if now.saturating_sub(since) >= WORLD_LEAVE_MS {
                    self.in_world = false;
                }
            }
        }
        self.in_world
    }
}

/// [`targets_kept`]'s floor: half of `most`, or [`TARGETS_WORLD_FLOOR`] while
/// the world is drawing (never more than half). The world's 720p targets
/// settle around 1.0-1.25 GiB, under the 1,536 MiB half of `most`, so they
/// would keep that reserve for the whole session otherwise.
#[cfg(any(windows, test))]
fn settle_floor(most: u64, in_world: bool) -> u64 {
    if in_world { TARGETS_WORLD_FLOOR.min(most / 2) } else { most / 2 }
}

/// [`targets_room_kept`]'s state: since when the targets have been at
/// [`settle_floor`] or more, and the draw rate that sets that floor.
#[cfg(any(windows, test))]
struct TargetsRoom {
    since: Option<u64>,
    world: WorldRate,
}

#[cfg(any(windows, test))]
impl TargetsRoom {
    const fn new() -> Self {
        Self { since: None, world: WorldRate::new() }
    }

    fn kept(&mut self, most: u64, targets: u64, frames: u64, drawn: u64, now: u64) -> u64 {
        let floor = settle_floor(most, self.world.world(frames, drawn, now));
        if targets >= floor {
            let since = *self.since.get_or_insert(now);
            targets_kept(most, targets, Some(since), now)
        } else {
            self.since = None;
            targets_kept(most, targets, None, now)
        }
    }
}

/// [`targets_room_kept`] with `most` kept for the targets, `targets` bytes
/// of them made, since `settled` (ms) at [`settle_floor`] or more, at `now`
/// (`VICTORY_TARGETS_ROOM_SETTLE`, on; `0`: what is left of `most` always,
/// as before).
///
/// The room is kept for the burst of a world's first frame: in
/// play-20261128-105108-fast-softpages the targets went from 476 to 2,169 MB
/// in the five seconds of frame 639, then grew by at most 249 MB in any five
/// seconds after (to 3,209 MB in four minutes). Kept whole, the 761 to 903
/// MB left of the 3,072 counted as used for minutes: with the budget cut to
/// 11,817 MB at that frame, 10,173 MB in use and 761 kept passed the line
/// new textures stop at (10,635) where 10,173 alone did not, and 11,337
/// textures were made small in the next ten seconds. Ten seconds after the
/// targets reach [`settle_floor`] the world is up, and what is kept is the
/// most they grew by in five seconds since, 256 MB; under it (a new world)
/// all of it again.
#[cfg(any(windows, test))]
fn targets_kept(most: u64, targets: u64, settled: Option<u64>, now: u64) -> u64 {
    const SETTLE_MS: u64 = 10_000;
    const SETTLED: u64 = 256 << 20;
    let left = most.saturating_sub(targets);
    match settled {
        Some(at) if now >= at + SETTLE_MS => left.min(SETTLED),
        _ => left,
    }
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// For the card accounting line ([`card_accounting`]): the title texture
/// made for a view of memory at `address` with the resource description
/// `desc`, if there is one ([`texture_at`] makes it; this does not).
#[cfg(windows)]
pub(crate) fn placed_known(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Without the filler words and with them: whichever `texture_at` keeps.
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES[placed_shard(address)].lock().unwrap_or_else(|e| e.into_inner());
    map.get(&(address, key)).or_else(|| map.get(&(address, *desc))).map(|&r| r as This)
}

/// Whether a texture uploaded while only part of its memory is mapped is
/// shown from its first whole level (`VICTORY_PARTLY_CLAMP=0`: from the level
/// its view names, as before). On by default: a placed texture's smaller
/// levels lie first in its memory and arrive first, and the title's view
/// names levels whose memory is not there yet, which read as black.
#[cfg(windows)]
pub(crate) fn partly_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PARTLY_CLAMP").is_none_or(|v| v != "0"))
}

/// The most detailed level, from `first` on, of a placed texture described
/// by `desc` whose memory lies inside the first `mapped` bytes of what a view
/// from `first` reads; `first` where that cannot be told (a layout whose
/// levels are not cut one after another, one level).
#[cfg(windows)]
pub(crate) fn first_whole_level(desc: &[u32; 14], first: u32, mapped: u64) -> u32 {
    let levels = (desc[7] >> 16).clamp(1, 16);
    first_whole_of(first, levels, mapped, |level| placed_bytes_from(desc, level))
}

/// [`first_whole_level`] by the bytes a view from each level reads.
#[cfg(any(windows, test))]
fn first_whole_of(first: u32, levels: u32, mapped: u64, bytes_from: impl Fn(u32) -> Option<u64>) -> u32 {
    let Some(all) = bytes_from(first) else {
        return first;
    };
    if mapped >= all || first + 1 >= levels {
        return first;
    }
    // The bytes must shrink with the level, or the layout is not one this can
    // tell levels apart in (`placed_bytes_from` gives the whole texture then).
    if bytes_from(first + 1).is_none_or(|next| next >= all) {
        return first;
    }
    (first + 1..levels)
        .find(|&level| bytes_from(level).is_some_and(|bytes| bytes <= mapped))
        .unwrap_or(levels - 1)
}

/// Whether `mapped` bytes of the placed texture `desc` (viewed from `first`)
/// cover at least one complete mip level that [`first_whole_level`] can clamp
/// to cleanly without exposing unmapped top mips.
#[cfg(windows)]
pub(crate) fn has_whole_level(desc: &[u32; 14], first: u32, mapped: u64) -> bool {
    let levels = (desc[7] >> 16).clamp(1, 16);
    has_whole_of(first, levels, mapped, |level| placed_bytes_from(desc, level))
}

#[cfg(any(windows, test))]
fn has_whole_of(first: u32, levels: u32, mapped: u64, bytes_from: impl Fn(u32) -> Option<u64>) -> bool {
    let Some(all) = bytes_from(first) else {
        return false;
    };
    if mapped >= all {
        return true;
    }
    if first + 1 >= levels {
        return false;
    }
    // Only clampable when `bytes_from` shrinks with level.
    if bytes_from(first + 1).is_none_or(|next| next >= all) {
        return false;
    }
    (first + 1..levels).any(|level| bytes_from(level).is_some_and(|bytes| bytes <= mapped))
}

/// The first level a partly mapped placed texture `this` is shown from
/// ([`show_whole_from`]); 0: from where its views say.
#[cfg(windows)]
pub(crate) fn partly_shown(this: This) -> u32 {
    if this.is_null() {
        return 0;
    }
    resource(this).host.shown.load(std::sync::atomic::Ordering::Relaxed)
}

/// Shows placed texture `this` from `level` on (0: as its views say), for a
/// texture that arrived in part. Whether that changed.
#[cfg(windows)]
pub(crate) fn show_whole_from(this: This, level: u32) -> bool {
    !this.is_null()
        && resource(this)
            .host
            .shown
            .swap(level, std::sync::atomic::Ordering::Relaxed)
            != level
}
/// For the card accounting line: whether title texture `this` has a host
/// copy now (2), had one that was let go and not made again (1), or never
/// had one (0); the bytes (its host copy's on the card, or without one
/// what its console layout takes in title memory); and where its title
/// memory is. `None` for buffers. Not a use of the texture.
#[cfg(windows)]
pub(crate) fn copy_state(this: This) -> Option<(u8, u64, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let memory = r.data() as u64;
    let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    Some(match made.as_ref() {
        Some((host, _)) => (2, host.bytes, memory),
        None => (u8::from(r.host.gone.load(Relaxed)), footprint(&r.desc).map_or(0, |f| f.size), memory),
    })
}

/// One line of where the card's memory is and what the queue of textures
/// picked by index would need (`VICTORY_CARD_ACCOUNTING=1`; `draw.rs`
/// `card_accounting` says when, and hands over the queue's side: `room`
/// as the pass found it, `due` its counts, `never` and `gone` the memory
/// of the due textures without a host copy). The line holds
/// - the host copies of textures the title fills that are alive: how
///   many, their bytes, and the bytes of the levels whose title memory is
///   not mapped (a host copy is made with every level of the description;
///   a texture streaming in has its small levels only). A copy's bytes
///   are shared out to its levels by their texels, so that part is an
///   estimate;
/// - the due slots: how many, and their textures by what they have on
///   the card (a host copy alive: no card memory needed; never one; one
///   that was let go), with the bytes the last two would need and how
///   much of their memory is mapped now;
/// - the host copies let go, made again and made since the line before.
///
/// The textures are noted under the table's lock (their memory, their
/// description, their copy's bytes: about a millisecond for 18,000) and
/// the kernel is asked about their memory on a thread of its own, after
/// the lock is given back: one question for a texture that is all there
/// (up to 256 pages each; 18,000 textures of 5.5 GB are 1.4 million
/// pages, some 20,000 questions), one per level and array slice more for
/// one that is not. Not measured: a tenth to half a second is expected,
/// and the line says what it took. No line is begun while one is walking.
#[cfg(windows)]
pub(crate) fn card_accounting(room: bool, due: [u64; 5], never: Vec<(u64, u64)>, gone: Vec<(u64, u64)>) {
    use std::sync::atomic::Ordering::Relaxed;
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    // Host copies let go and their bytes, made again and their bytes, and
    // made in all, at the line before.
    static BEFORE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let began = std::time::Instant::now();
    // (The last: made level by level, its bytes are those of its tiles.)
    let mut copies: Vec<(usize, ResourceDesc, u64, bool)> = Vec::new();
    // Textures the title fills without a host copy: never one, one let go.
    let mut without = [0u64; 2];
    each_texture(|at| {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) {
            return true;
        }
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, _)) => copies.push(match &host.tiled {
                Some(tiled) => (r.data() as usize, r.desc, tiled.given_bytes(), true),
                None => (r.data() as usize, r.desc, host.bytes, false),
            }),
            None => without[usize::from(r.host.gone.load(Relaxed))] += 1,
        }
        true
    });
    let kinds = KINDS.each_ref().map(|k| k.load(Relaxed));
    let mut since = [0u64; 5];
    for ((slot, now), before) in since.iter_mut().zip([kinds[2], kinds[3], kinds[4], kinds[5], kinds[6]]).zip(&BEFORE) {
        *slot = now.saturating_sub(before.swap(now, Relaxed));
    }
    let video = crate::host::host().and_then(|h| h.video_memory());
    let noted_us = began.elapsed().as_micros() as u64;
    let walk = move || {
        fn texels(m: &texture::Mip) -> u64 {
            u64::from(m.width) * u64::from(m.height) * u64::from(m.depth)
        }
        let began = std::time::Instant::now();
        // Copies; their bytes; the bytes of levels not mapped; copies with
        // a level not mapped; with the largest level not mapped; with no
        // level mapped; copies without a console layout (not asked).
        let mut c = [0u64; 7];
        // Of the copies: made level by level, and the bytes of their tiles.
        let mut on_demand = [0u64; 2];
        for &(memory, desc, bytes, by_level) in &copies {
            c[0] += 1;
            c[1] += bytes;
            if by_level {
                on_demand[0] += 1;
                on_demand[1] += bytes;
                continue;
            }
            let Some(layout) = texture_layout(&desc).map(|t| t.planes[0].layout.clone()) else {
                c[6] += 1;
                continue;
            };
            if layout.size == 0 || crate::texture::committed(memory as *const u8, layout.size as usize) {
                continue;
            }
            c[3] += 1;
            // Every slice holds the whole chain: the levels of the tail in
            // its first block, the others after it from the smallest up
            // (`victory_formats::texture::Layout`).
            let mips = &layout.mips;
            let tail = (layout.first_tail_mip as usize).min(mips.len());
            let there = |from: u64, to: u64| {
                (0..u64::from(layout.slices)).all(|slice| {
                    let at = memory as u64 + slice * layout.slice_size + from;
                    crate::texture::committed(at as *const u8, (to - from) as usize)
                })
            };
            let all: u64 = mips.iter().map(texels).sum::<u64>().max(1);
            let (mut missing, mut any) = (0u64, false);
            for (level, m) in mips.iter().enumerate().take(tail) {
                let end = if level == 0 { layout.slice_size } else { mips[level - 1].offset };
                if end <= m.offset {
                    continue;
                }
                if there(m.offset, end) {
                    any = true;
                } else {
                    missing += texels(m);
                    c[4] += u64::from(level == 0);
                }
            }
            if tail < mips.len() {
                if there(0, layout.alignment.min(layout.slice_size).max(1)) {
                    any = true;
                } else {
                    missing += mips[tail..].iter().map(texels).sum::<u64>();
                }
            }
            c[2] += (u128::from(bytes) * u128::from(missing) / u128::from(all)) as u64;
            c[5] += u64::from(!any);
        }
        // Of the due textures without a host copy: how many; the bytes of
        // their memory; with all of it mapped, and those bytes; with part
        // of it mapped, and the bytes that are; with none of it mapped.
        let mapped = |list: &[(u64, u64)]| {
            let mut n = [0u64; 7];
            for &(at, len) in list {
                n[0] += 1;
                n[1] += len;
                let there = crate::texture::mapped_bytes(at as *const u8, len as usize);
                if len > 0 && there >= len {
                    n[2] += 1;
                    n[3] += len;
                } else if there > 0 {
                    n[4] += 1;
                    n[5] += there;
                } else {
                    n[6] += 1;
                }
            }
            n
        };
        let (never, gone) = (mapped(&never), mapped(&gone));
        let [budget_mb, used_mb] = video.map_or([0, 0], |v| [v[0] >> 20, v[1] >> 20]);
        let [copies_n, copies_mb, unmapped_mb, partly, largest, nothing, unknown] =
            [c[0], c[1] >> 20, c[2] >> 20, c[3], c[4], c[5], c[6]];
        let [without_never, without_gone] = without;
        let [due_slots, due_uploaded, due_other, alive_n, alive_mb] = [due[0], due[1], due[2], due[3], due[4] >> 20];
        let [never_n, never_mb, never_whole, never_whole_mb, never_part, never_part_mb, never_none] =
            [never[0], never[1] >> 20, never[2], never[3] >> 20, never[4], never[5] >> 20, never[6]];
        let [gone_n, gone_mb, gone_whole, gone_whole_mb, gone_part, gone_part_mb, gone_none] =
            [gone[0], gone[1] >> 20, gone[2], gone[3] >> 20, gone[4], gone[5] >> 20, gone[6]];
        let [let_go, let_go_mb, again, again_mb, made] = [since[0], since[1] >> 20, since[2], since[3] >> 20, since[4]];
        let walk_ms = began.elapsed().as_millis() as u64;
        let [by_level_n, by_level_mb] = [on_demand[0], on_demand[1] >> 20];
        tracing::info!(
            "card accounting: room {room}, the card {used_mb} MB in use of a budget of {budget_mb} MB; host copies of textures the title \
             fills: {copies_n} alive {copies_mb} MB, of which {unmapped_mb} MB are levels whose title memory is not mapped ({partly} copies \
             with such a level, {largest} of them the largest level, {nothing} with no level mapped; {unknown} without a console layout, not \
             asked); title textures without a host copy: {without_never} never had one, {without_gone} had one let go; due slots: \
             {due_slots} ({due_uploaded} uploaded before, {due_other} of nothing the title fills), their textures: {alive_n} with a host \
             copy alive ({alive_mb} MB, no card memory needed); {never_n} that never had one ({never_mb} MB of title memory: {never_whole} \
             all mapped {never_whole_mb} MB, {never_part} in part {never_part_mb} MB mapped, {never_none} not mapped); {gone_n} whose host \
             copy was let go ({gone_mb} MB: {gone_whole} all mapped {gone_whole_mb} MB, {gone_part} in part {gone_part_mb} MB mapped, \
             {gone_none} not mapped); since the line before: {let_go} host copies let go {let_go_mb} MB, {again} made again {again_mb} MB, \
             {made} made in all; noting took {noted_us} us on the frame's thread, the walk {walk_ms} ms on its own; of the host \
             copies {by_level_n} are made level by level and hold {by_level_mb} MB of tiles (in the MB alive, not in the levels not mapped)"
        );
        WALKING.store(false, Relaxed);
    };
    if std::thread::Builder::new().name("card accounting".into()).spawn(walk).is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// What keeps a texture in a block of textures where it is, for the census
/// of sparse blocks ([`block_census`]).
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pinned {
    /// A descriptor slot or a list not yet reset holds it, or the host
    /// copied into it: the sweep never lets it go.
    Held,
    /// Nothing holds it, but it was used within a second and four frames.
    Lately,
    /// Nothing holds it and it has been idle longer: the sweep may let it go.
    Idle,
}

/// The census of the blocks of textures under half full: `textures` are
/// (block, bytes, what keeps it), `live` each block's live bytes, `size` a
/// block's. Blocks under half full; their live bytes held, used lately and
/// idle; of those blocks, the ones nothing holds a texture of (each could be
/// emptied by letting go of what it holds: they come back in fuller blocks)
/// and their holes.
#[cfg(any(windows, test))]
fn census_of(textures: &[(usize, u64, Pinned)], live: &[u64], size: u64) -> [u64; 6] {
    let sparse = |b: usize| live.get(b).is_some_and(|&l| l > 0 && l < size / 2);
    let mut held = vec![false; live.len()];
    let mut c = [0u64; 6];
    c[0] = (0..live.len()).filter(|&b| sparse(b)).count() as u64;
    for &(block, bytes, pinned) in textures {
        if !sparse(block) {
            continue;
        }
        match pinned {
            Pinned::Held => {
                c[1] += bytes;
                held[block] = true;
            }
            Pinned::Lately => c[2] += bytes,
            Pinned::Idle => c[3] += bytes,
        }
    }
    for (b, &l) in live.iter().enumerate() {
        if sparse(b) && !held[b] {
            c[4] += 1;
            c[5] += size - l;
        }
    }
    c
}

/// The last census of the sparse blocks of textures ([`census_of`]), and
/// the milliseconds its walk took: for the policy's line (`crate::vram`).
#[cfg(windows)]
pub(crate) static BLOCK_CENSUS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Every five seconds, on the sweep's thread (`VICTORY_VRAM_LEDGER`, on):
/// what keeps the textures of the blocks under half full in them. In session
/// play-20261127-165235 those blocks held 2,300 MB of holes, and the drain
/// over the policy's line gave no block back in five minutes: whether their
/// textures are held by slots (only moving them would empty the blocks) or
/// merely used lately is what this tells.
/// Bytes of evicted host textures currently sitting in `host::retire` waiting
/// for in-flight GPU work to finish before dropping. Subtracted alongside
/// `pool.pending` in `vram::plan` so consecutive sweeps do not panic-evict
/// 10x the overshoot before prior retirements land.
#[cfg(windows)]
static RETIRED_TEXTURE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(windows)]
fn block_census() {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if !crate::ledger::on() || now < last + 15_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let began = std::time::Instant::now();
    let live = crate::pool::live_by_block();
    let size = crate::pool::block_bytes();
    let mut seen: Vec<(usize, u64, Pinned)> = Vec::new();
    each_texture(|at| {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) {
            return true;
        }
        let Ok(made) = r.host.made.try_lock() else { return true };
        let Some((host, _)) = made.as_ref() else { return true };
        let Some(block) = host.block else { return true };
        if !live.get(block).is_some_and(|&l| l > 0 && l < size / 2) {
            return true;
        }
        let pinned = if std::sync::Arc::strong_count(host) > 1
            || crate::host::references(&host.texture) > 1
            || crate::texture::host_wrote(at)
        {
            Pinned::Held
        } else if crate::host::long_ago(r.host.used.load(Relaxed), 1000, 4) {
            Pinned::Idle
        } else {
            Pinned::Lately
        };
        seen.push((block, host.bytes, pinned));
        true
    });
    let c = census_of(&seen, &live, size);
    for (slot, v) in BLOCK_CENSUS.iter().zip(c.into_iter().chain([began.elapsed().as_millis() as u64])) {
        slot.store(v, Relaxed);
    }
}

/// Moves the copies of whole sparse blocks into fuller ones
/// (`crate::vram::repack_order`, `VICTORY_POOL_REPACK`), at most a block's
/// bytes every half second: each such copy is replaced as one with more
/// levels is ([`want_level`]), and its slots are made due
/// (`descriptor::host::remapped`) so the texture pass makes the new one,
/// fills it (from the old one on the card where title memory holds what it
/// was filled from) and shows it once that has run. Copies the slots of a
/// draw read through a table are made anew by that draw's list.
#[cfg(windows)]
fn repack_sparse(budget: u64, used: u64, sparse_holes: u64, block: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    // Start defragmenting sparse blocks proactively at 80% (matching `vram::repack_order`)
    // before VRAM hits the 85% eviction wall and 93% full-card grey refusal cliff.
    let repack_pct = u128::from(crate::vram::target_percent().min(80));
    if !crate::vram::repack_on()
        || block == 0
        || now < last + 500
        || u128::from(used) * 100 < u128::from(budget) * repack_pct
        || sparse_holes < 4 * block
        || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err()
    {
        return;
    }
    let live = crate::pool::live_by_block();
    let mut copies: Vec<crate::vram::Movable> = Vec::new();
    each_texture(|at| {
        // SAFETY: as in `let_go_idle` (the table's lock is held).
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) {
            return true;
        }
        let Ok(made) = r.host.made.try_lock() else { return true };
        let Some((host, _)) = made.as_ref() else { return true };
        let Some(b) = host.block else { return true };
        if !live.get(b).is_some_and(|&l| l > 0 && l < block / 2) {
            return true;
        }
        let movable = r.host.placed.load(Relaxed)
            && host.tiled.is_none()
            && !crate::texture::host_wrote(at)
            && host.prefill.lock().is_ok_and(|p| p.is_none());
        copies.push(crate::vram::Movable { at, block: b, bytes: host.bytes, movable });
        true
    });
    let most = if sparse_holes >= 8 * block { 2 * block } else { block };
    let (chosen, emptied) = crate::vram::repack_order(&copies, &live, block, budget, used, sparse_holes, most);
    let mut moved = 0u64;
    let mut due: Vec<(u64, u64)> = Vec::new();
    // (Those still there: the table was let go since, `table_parts`.)
    in_parts_of(&TEXTURES, &TEXTURES_WANTED, table_parts(), &chosen, |&at| at, |&at| {
        // SAFETY: as above.
        let r = unsafe { &*(at as *const Resource) };
        // (Not one whose memory is another target's: its copy comes from
        // that target, `alias_of`.)
        if alias_of(at as This).is_some() {
            return true;
        }
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some(old) = made.take() else { return true };
        moved += old.0.bytes;
        // Under the lock, as in `want_level`.
        crate::texture::unstage(at as This);
        r.host.grown.store(true, Relaxed);
        *r.host.replaced.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::downgrade(&old.0));
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
        drop(made);
        due.push((r.data() as u64, footprint(&r.desc).map_or(1, |f| f.size)));
        crate::vram::REPACKED[0].fetch_add(1, Relaxed);
        true
    });
    crate::vram::REPACKED[1].fetch_add(moved, Relaxed);
    crate::vram::REPACKED[2].fetch_add(emptied, Relaxed);
    for (at, len) in due {
        crate::descriptor::host::remapped(at as usize, len as usize);
    }
}

impl ResourceDesc {
    /// The description's words, as a view the title placed has them
    /// ([`placed_bytes_from`]).
    #[cfg(windows)]
    fn words(&self) -> [u32; 14] {
        // SAFETY: 56 bytes of plain data (the assertion above), read as words.
        unsafe { std::ptr::from_ref(self).cast::<[u32; 14]>().read_unaligned() }
    }
}

/// What the title has of the memory host copy `host` of placed texture `r`
/// was filled from ([`crate::vram::backing`]): the levels the copy holds.
/// [`Backing::Held`](crate::vram::Backing) for textures that are not placed.
#[cfg(windows)]
fn title_backing(r: &Resource, host: &HostTexture) -> crate::vram::Backing {
    use std::sync::atomic::Ordering::Relaxed;
    if !r.host.placed.load(Relaxed) || host.tiled.is_some() {
        return crate::vram::Backing::Held;
    }
    let Some(bytes) = placed_bytes_from(&r.desc.words(), host.base) else {
        return crate::vram::Backing::Held;
    };
    let at = r.data();
    let mapped = crate::texture::mapped_bytes(at.cast_const(), bytes as usize);
    let (_, changed) = crate::soft::texture_pages(at as usize, bytes as usize);
    crate::vram::backing(bytes, mapped, changed, r.host.used.load(Relaxed) >> 32)
}

/// Tests: the host copy `this` has now, by its address, if it has one.
#[cfg(all(test, windows))]
pub(crate) fn host_copy_if_made(this: This) -> Option<usize> {
    use windows::core::Interface;
    let made = resource(this).host.made.lock().unwrap_or_else(|e| e.into_inner());
    made.as_ref().map(|(host, _)| host.texture.as_raw() as usize)
}

/// The levels of `host`, the copy of placed texture `r`, that the title let
/// go of: the first level it still views in a slot shaders pick by index,
/// if that is later than the copy's first and the memory of the copy's first
/// level is not all mapped any more; and the bytes a copy without them
/// takes. `None`: none, or not such a copy.
///
/// Both signs: a view of later levels alone is not the title letting go of
/// the larger ones (a slot elsewhere may view them), nor is memory unmapped
/// for a moment while the title moves it.
#[cfg(windows)]
fn title_excess(r: &Resource, host: &HostTexture) -> Option<(u32, u64)> {
    let first = crate::descriptor::host::first_viewed(r.data() as u64).filter(|&first| first > host.base)?;
    let base = base_from(&r.desc, first);
    if base <= host.base {
        return None;
    }
    let bytes = placed_bytes_from(&r.desc.words(), host.base)?;
    let mapped = crate::texture::mapped_bytes(r.data().cast_const(), bytes as usize);
    let rest = placed_bytes_from(&r.desc.words(), base)?;
    if mapped >= bytes || mapped < rest {
        return None;
    }
    footprint(&r.desc.from_level(base)).map(|f| (base, f.size))
}

/// Over the policy's line, makes copies that slots hold again without the
/// levels the title let go of ([`title_excess`], `crate::vram::shrink_order`):
/// at most `most` bytes given back and a block's bytes made each half second,
/// replaced as a copy with more levels is ([`want_level`]), and the slots
/// show the old one until the new one has been filled (a slot's descriptor
/// and what it keeps are not touched here: the slot is only looked at again,
/// [`crate::descriptor::host::remapped`]). The textures are looked at in
/// turns, for two milliseconds a look (on the sweep's thread), in parts
/// ([`look_at`]); and a copy is made again only when two
/// looks a second or more apart find the same ([`crate::vram::settled`]): a
/// texture the title moves has its old place unmapped in part for a frame or
/// two while a slot may still name it, and one let go for a moment comes back.
#[cfg(windows)]
pub(crate) fn shrink_held(most: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static SEEN: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<usize, (u32, u64)>>> =
        std::sync::LazyLock::new(Default::default);
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 500 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let mut found: Vec<(crate::vram::Excess, u32)> = Vec::new();
    look_at(&FROM, 2_000, |at| {
        // SAFETY: as in `let_go_idle` (the table's lock is held).
        let r = unsafe { &*(at as *const Resource) };
        if r.host.used.load(Relaxed) == 0 || !fills(&r.desc) || !r.host.placed.load(Relaxed) {
            return;
        }
        let Ok(made) = r.host.made.try_lock() else { return };
        let Some((host, _)) = made.as_ref() else { return };
        // (Too small to be worth it, made level by level, or not from title
        // memory alone.)
        if host.bytes < 64 << 10
            || host.tiled.is_some()
            || crate::texture::host_wrote(at)
            || host.prefill.lock().is_ok_and(|p| p.is_some())
            || host.prefilled.load(Relaxed) > 0
        {
            return;
        }
        if let Some((base, without)) = title_excess(r, host) {
            found.push((crate::vram::Excess { at, bytes: host.bytes, without }, base));
        }
    });
    let copies: Vec<crate::vram::Excess> = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        crate::vram::settled(&mut seen, &found, now)
    };
    let mut due: Vec<(u64, u64)> = Vec::new();
    let chosen = crate::vram::shrink_order(&copies, most, crate::pool::block_bytes());
    // (Those still there: the table was let go since.)
    in_parts_of(&TEXTURES, &TEXTURES_WANTED, table_parts(), &chosen, |&at| at, |&at| {
        // SAFETY: as above.
        let r = unsafe { &*(at as *const Resource) };
        if alias_of(at as This).is_some() {
            return true;
        }
        let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((base, without)) = made.as_ref().and_then(|(host, _)| title_excess(r, host)) else { return true };
        let Some(old) = made.take() else { return true };
        crate::vram::SHRUNK[0].fetch_add(1, Relaxed);
        crate::vram::SHRUNK[1].fetch_add(old.0.bytes.saturating_sub(without), Relaxed);
        // Under the lock, as in `want_level`.
        crate::texture::unstage(at as This);
        r.host.wanted.store(base, Relaxed);
        r.host.grown.store(true, Relaxed);
        *r.host.replaced.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::downgrade(&old.0));
        REPLACED.lock().unwrap_or_else(|e| e.into_inner()).push((crate::host::moment(), old));
        drop(made);
        due.push((r.data() as u64, footprint(&r.desc).map_or(1, |f| f.size)));
        true
    });
    for (at, len) in due {
        crate::descriptor::host::remapped(at as usize, len as usize);
    }
}

/// Runs `each` on the textures of the table from `from` on, in parts
/// ([`in_parts`]), until all have been looked at or `us` microseconds have
/// passed: where the next call begins is left in `from`. True: all have been,
/// the next call begins anew. (An address is followed only while the table is
/// held that it was found in: a texture leaves it before it is freed.)
#[cfg(windows)]
fn look_at(from: &std::sync::atomic::AtomicUsize, us: u128, mut each: impl FnMut(usize)) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let (mut n, mut next) = (0u64, 0);
    in_parts(&TEXTURES, &TEXTURES_WANTED, table_parts(), from.load(Relaxed), usize::MAX, |at| {
        n += 1;
        if n % 16 == 0 && began.elapsed().as_micros() > us {
            next = at;
            return false;
        }
        each(at);
        true
    });
    from.store(next, Relaxed);
    next == 0
}

/// Diagnostics: what the host copies of placed textures hold that the title
/// does not have any more, by what it is and whether a slot or a list holds
/// the copy (`VICTORY_VRAM_TITLE_CENSUS=1`; off): the
/// worth of following the title's frees (`crate::vram::title_frees`). The
/// textures are looked at in turns, for two milliseconds a sweep; a line
/// is said each time all have been.
#[cfg(all(windows, feature = "diagnostics"))]
fn title_census() {
    use crate::vram::Backing;
    use std::sync::atomic::Ordering::Relaxed;
    #[derive(Default)]
    struct Census {
        began: u64,
        /// Copies and their bytes; of them held by a slot or a list.
        all: [u64; 4],
        /// By [`Backing`]: copies, bytes, bytes of those held.
        backing: [[u64; 3]; 4],
        /// Levels above what the title views and has mapped: copies, bytes of
        /// those levels, bytes of those of copies held.
        excess: [u64; 3],
        /// Levels above what any slot views, mapped or not: the same.
        unviewed: [u64; 3],
        /// Copies no slot shaders pick by index views, and their bytes.
        nowhere: [u64; 2],
    }
    static CENSUS: std::sync::Mutex<Option<Census>> = std::sync::Mutex::new(None);
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = crate::ab::pick("VICTORY_VRAM_TITLE_CENSUS")
        .unwrap_or_else(|| *ON.get_or_init(|| crate::switch::on("VICTORY_VRAM_TITLE_CENSUS")));
    if !on {
        return;
    }
    let mut guard = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = guard.get_or_insert_with(|| Census { began: crate::host::now_ms(), ..Census::default() });
    let whole = look_at(&FROM, 2_000, |at| {
        // SAFETY: as in `let_go_idle` (the table's lock is held).
        let r = unsafe { &*(at as *const Resource) };
        if r.host.used.load(Relaxed) == 0 || !fills(&r.desc) || !r.host.placed.load(Relaxed) {
            return;
        }
        let Ok(made) = r.host.made.try_lock() else { return };
        let Some((host, _)) = made.as_ref() else { return };
        let held = std::sync::Arc::strong_count(host) > 1 || crate::host::references(&host.texture) > 1;
        let of_held = |bytes: u64| if held { bytes } else { 0 };
        for (sum, add) in c.all.iter_mut().zip([1, host.bytes, u64::from(held), of_held(host.bytes)]) {
            *sum += add;
        }
        let backing = title_backing(r, host);
        for (sum, add) in c.backing[backing as usize].iter_mut().zip([1, host.bytes, of_held(host.bytes)]) {
            *sum += add;
        }
        match crate::descriptor::host::first_viewed(r.data() as u64) {
            None => {
                c.nowhere[0] += 1;
                c.nowhere[1] += host.bytes;
            }
            Some(first) if first > host.base => {
                let without = footprint(&r.desc.from_level(base_from(&r.desc, first))).map_or(host.bytes, |f| f.size);
                let over = host.bytes.saturating_sub(without);
                if over > 0 {
                    for (sum, add) in c.unviewed.iter_mut().zip([1, over, of_held(over)]) {
                        *sum += add;
                    }
                }
                if let Some((_, without)) = title_excess(r, host).filter(|_| backing != Backing::Gone) {
                    let over = host.bytes.saturating_sub(without);
                    for (sum, add) in c.excess.iter_mut().zip([1, over, of_held(over)]) {
                        *sum += add;
                    }
                }
            }
            Some(_) => {}
        }
    });
    if !whole {
        return;
    }
    let Some(c) = guard.take() else { return };
    let mb = |b: u64| b >> 20;
    let part = |b: Backing| {
        let [n, bytes, held] = c.backing[b as usize];
        format!("{n} {} MB ({} MB of it held by a slot or a list)", mb(bytes), mb(held))
    };
    let shrunk = crate::vram::SHRUNK.each_ref().map(|s| s.load(Relaxed));
    let let_go = crate::vram::LET_GO_AS.each_ref().map(|s| s.each_ref().map(|v| v.load(Relaxed)));
    tracing::info!(
        "copies of placed textures against what the title has (VICTORY_VRAM_TITLE_CENSUS; looked at over {} s): {} copies {} MB, {} of them {} MB held by a slot or a list;          their memory not mapped any more: {}; mapped, changed since last used: {}; the largest levels not mapped: {}; all there: {};          levels above what slots view and the title has mapped: in {} copies {} MB ({} MB of it in copies held); above what slots view, mapped or not: in {} copies {} MB ({} MB held);          viewed by no slot shaders pick by index: {} copies {} MB;          let go since the start (VICTORY_VRAM_TITLE_FREES={}): gone {} {} MB, changed {} {} MB, partly there {} {} MB, all there {} {} MB; made again without the levels the title let go of: {} copies, {} MB given back",
        crate::host::now_ms().saturating_sub(c.began) / 1000,
        c.all[0],
        mb(c.all[1]),
        c.all[2],
        mb(c.all[3]),
        part(Backing::Gone),
        part(Backing::Changed),
        part(Backing::Partly),
        part(Backing::Held),
        c.excess[0],
        mb(c.excess[1]),
        mb(c.excess[2]),
        c.unviewed[0],
        mb(c.unviewed[1]),
        mb(c.unviewed[2]),
        c.nowhere[0],
        mb(c.nowhere[1]),
        u8::from(crate::vram::title_frees()),
        let_go[0][0],
        mb(let_go[0][1]),
        let_go[1][0],
        mb(let_go[1][1]),
        let_go[2][0],
        mb(let_go[2][1]),
        let_go[3][0],
        mb(let_go[3][1]),
        shrunk[0],
        mb(shrunk[1]),
    );
}

/// Whether the host copies of textures the title fills may be let go as
/// soon as nothing names them, while the title's bytes they hold are final
/// ([`release_final_copies`]). On by default;
/// `VICTORY_HOST_COPY_RELEASE=0` lets the sweep go by its idle times alone,
/// as before.
#[cfg(windows)]
fn release_final_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HOST_COPY_RELEASE").is_none_or(|v| v != "0");
        if on && !crate::finals::on() {
            tracing::info!(
                "host copy release: nothing is let go after upload: final ranges are not tracked (VICTORY_FINALS=1 \
                 tracks them; VICTORY_HOST_COPY_RELEASE=0 turns the release off)"
            );
        }
        on
    })
}

/// The facts a host copy's release after upload weighs, all of one copy: the
/// pure decision is [`only_a_cache`].
#[cfg(windows)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Cache {
    /// Its contents come from title memory (`HostTexture::filled`).
    pub(crate) filled: bool,
    /// Made level by level without memory of its own (`crate::tiles`).
    pub(crate) level_by_level: bool,
    /// Its larger levels come from the store, not from title memory.
    pub(crate) from_store: bool,
    /// The host GPU copied into it, or rendered to it: title memory never
    /// holds those bytes, so a read would not bring them back.
    pub(crate) host_wrote: bool,
    /// A list not yet reset or a descriptor slot holds it.
    pub(crate) held: bool,
    /// Nothing asked for it for the guard time and frames
    /// ([`FINAL_IDLE_MS`]).
    pub(crate) idle: bool,
    /// One final range covers the title memory it holds
    /// (`crate::finals::whole`): the title will not write it until a release,
    /// and it can be read again.
    pub(crate) whole_final: bool,
    /// All of that title memory is mapped now.
    pub(crate) mapped: bool,
}

/// Whether a host copy is only a cache of title memory that can be read again
/// as it is, so it may be let go as soon as nothing names it: its bytes come
/// from title memory (not from the host GPU or the store), it is not made
/// level by level, no list and no slot holds it, nothing asked for it for the
/// guard time, and one final range (`crate::finals::whole`) covers title
/// memory that is all mapped now. The next use makes the copy anew and reads
/// all of it from title memory again.
pub(crate) fn only_a_cache(c: Cache) -> bool {
    c.filled
        && !c.level_by_level
        && !c.from_store
        && !c.host_wrote
        && !c.held
        && c.idle
        && c.whole_final
        && c.mapped
}

/// How long nothing may have asked for a copy before [`release_final_copies`]
/// lets it go, in milliseconds, and how many frames. This is the guard
/// [`let_go_idle`] gives a thread that asked for a host copy and has not yet
/// recorded its use (the sweep never goes under a second); two seconds keep
/// a texture used every frame or every other one from being made and read
/// again between two of its uses.
#[cfg(windows)]
const FINAL_IDLE_MS: u64 = 2_000;
#[cfg(windows)]
const FINAL_IDLE_FRAMES: u64 = 4;

/// The gates [`release_final_copy`] weighs, in the order it asks them, one
/// counter each: what a lap's line ([`log_release_line`]) says about the
/// copies looked at and the copies kept, and why.
#[cfg(windows)]
pub(crate) mod release_reason {
    /// Calls of the decision, from the staging pass and the sweep's walk.
    pub(crate) const LOOKED: usize = 0;
    /// Copies let go, and the bytes they gave back.
    pub(crate) const RELEASED: usize = 1;
    pub(crate) const RELEASED_BYTES: usize = 2;
    /// Nothing has used the texture: no use to guard, nothing to lose.
    pub(crate) const NEVER_USED: usize = 3;
    /// The title does not fill it (a buffer, a target, depth or unordered
    /// access): the copy holds what title memory never has.
    pub(crate) const NOT_FILLED: usize = 4;
    /// The host GPU copied into it or rendered to it.
    pub(crate) const HOST_WROTE: usize = 5;
    /// A list that recorded this copy and has not been reset holds it
    /// (`HostList::states` keeps the copy itself), or a thread's use of it is
    /// in flight: the shared count of the copy, above one.
    pub(crate) const HELD_LIST: usize = 6;
    /// A descriptor slot keeps the host texture (`HostHeap::kept`), or a
    /// prelude keeps a copy it replaced: one COM reference each, and the
    /// count cannot say which.
    pub(crate) const HELD_SLOT: usize = 7;
    /// No host copy is made: nothing to let go.
    pub(crate) const NO_COPY: usize = 8;
    /// Its memory is not title memory the title placed (or has no bytes): a
    /// read could not bring it back.
    pub(crate) const NO_PLACED_SOURCE: usize = 9;
    /// Nothing asked for it for `FINAL_IDLE_MS` and `FINAL_IDLE_FRAMES`.
    pub(crate) const NOT_IDLE: usize = 10;
    /// Made level by level (`crate::tiles`).
    pub(crate) const TILED: usize = 11;
    /// Its larger levels come from the store (`crate::texstore`).
    pub(crate) const PREFILLED: usize = 12;
    /// Not filled from title memory after all (`HostTexture::filled`).
    pub(crate) const NOT_FILLED_FROM_TITLE: usize = 13;
    /// Final ranges are not tracked (`VICTORY_FINALS`): no coverage can be
    /// known, so no copy can go, whatever else is true.
    pub(crate) const NOT_TRACKED: usize = 14;
    /// Active final ranges do not cover its source without a gap.
    pub(crate) const NOT_FINAL: usize = 15;
    /// Its title memory is not all mapped as the copy last saw it.
    pub(crate) const NOT_MAPPED: usize = 16;
    /// The sweep's limit was spent before this copy was reached.
    pub(crate) const SWEEP_LIMIT: usize = 17;
    /// The decision as a whole said no where every fact passed (never today:
    /// the last word stays with [`super::only_a_cache`]).
    pub(crate) const NOT_A_CACHE: usize = 18;
    pub(crate) const REASONS: usize = 19;
}

/// [`release_reason`] since the start.
#[cfg(windows)]
static RELEASE: [std::sync::atomic::AtomicU64; release_reason::REASONS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; release_reason::REASONS];

/// The counters as of the last line ([`log_release_line`]), for the change
/// since then.
#[cfg(windows)]
static RELEASE_LINE: std::sync::Mutex<[u64; release_reason::REASONS]> =
    std::sync::Mutex::new([0; release_reason::REASONS]);

/// Counts one answer of the decision, [`release_final_copy`].
#[cfg(windows)]
fn counted(reason: usize) {
    RELEASE[reason].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// For the memory line: the host copies [`release_final_copies`] let go, and
/// their bytes.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn released_after_upload() -> [u64; 2] {
    use release_reason::{RELEASED, RELEASED_BYTES};
    use std::sync::atomic::Ordering::Relaxed;
    [RELEASE[RELEASED].load(Relaxed), RELEASE[RELEASED_BYTES].load(Relaxed)]
}

/// The five counts the memory line prints, from the counters in
/// [`release_reason`]: copies looked at, those a list, a slot or a thread
/// holds, those not only a cache, those whose title memory is not final, and
/// those final but not all mapped. (The memory line is in diagnostics builds
/// and the tests use it otherwise.)
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn refused_summary(counts: &[u64; release_reason::REASONS]) -> [u64; 5] {
    use release_reason::*;
    [
        counts[LOOKED],
        counts[HELD_LIST] + counts[HELD_SLOT],
        counts[NEVER_USED]
            + counts[NOT_FILLED]
            + counts[HOST_WROTE]
            + counts[NO_COPY]
            + counts[NO_PLACED_SOURCE]
            + counts[NOT_IDLE]
            + counts[TILED]
            + counts[PREFILLED]
            + counts[NOT_FILLED_FROM_TITLE]
            + counts[SWEEP_LIMIT]
            + counts[NOT_A_CACHE],
        counts[NOT_TRACKED] + counts[NOT_FINAL],
        counts[NOT_MAPPED],
    ]
}

/// For the memory line: [`refused_summary`] of [`RELEASE`].
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn release_refused() -> [u64; 5] {
    use std::sync::atomic::Ordering::Relaxed;
    refused_summary(&RELEASE.each_ref().map(|c| c.load(Relaxed)))
}

/// Logs, once a second while the release is on, what it looked at and why it
/// kept the rest: every counter's change since the last line, then the totals
/// since the start. Each copy counts under the first gate it failed, so one
/// line of a lap reads: looked at N, let go M; the rest, by that gate.
#[cfg(windows)]
fn log_release_line() {
    use release_reason::*;
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 1_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let at = |i: usize| RELEASE[i].load(Relaxed);
    let mut since = [0u64; REASONS];
    {
        let mut seen = RELEASE_LINE.lock().unwrap_or_else(|e| e.into_inner());
        for (i, was) in seen.iter_mut().enumerate() {
            since[i] = at(i).saturating_sub(*was);
            *was = at(i);
        }
    }
    tracing::info!(
        "host copy release (VICTORY_HOST_COPY_RELEASE=0 turns it off; final ranges tracked: {}), last second: looked \
         at {}, let go {} ({} KiB); refused: held by a list {} (its states keep the copy), held by a slot {} (a COM \
         reference), never used {}, the title does not fill it {}, the host wrote it {}, no host copy {}, no placed \
         title memory {}, idle time not met {}, made level by level {}, prefilled from the store {}, final ranges not \
         tracked {}, final ranges not covering {}, title memory not held or changed {}, the sweep's limit spent {}, not \
         only a cache {}; since the start: {} looked at, {} let go ({} KiB)",
        if crate::finals::on() { "yes" } else { "no (VICTORY_FINALS=1 tracks them)" },
        since[LOOKED],
        since[RELEASED],
        since[RELEASED_BYTES] >> 10,
        since[HELD_LIST],
        since[HELD_SLOT],
        since[NEVER_USED],
        since[NOT_FILLED],
        since[HOST_WROTE],
        since[NO_COPY],
        since[NO_PLACED_SOURCE],
        since[NOT_IDLE],
        since[TILED],
        since[PREFILLED],
        since[NOT_TRACKED],
        since[NOT_FINAL],
        since[NOT_MAPPED],
        since[SWEEP_LIMIT],
        since[NOT_A_CACHE],
        at(LOOKED),
        at(RELEASED),
        at(RELEASED_BYTES) >> 10,
    );
}

/// Copies [`release_final_copy`] may still let go this sweep, and the most a
/// sweep may: a burst of thousands of the card's textures destroyed at once
/// stalls it, as the sweep's own limit says. Refilled by [`let_go_idle`].
#[cfg(windows)]
static RELEASE_LEFT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(windows)]
const RELEASE_MOST: usize = 512;

/// The title memory the host copy `host` of `r` was filled from, if the title
/// placed the texture in its memory (the kind title memory is final for):
/// the address the CPU names, and the bytes the copy holds from its first
/// level on.
#[cfg(windows)]
fn copy_source(r: &Resource, host: &HostTexture) -> Option<(usize, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    if !r.host.placed.load(Relaxed) || host.tiled.is_some() {
        return None;
    }
    let bytes = placed_bytes_from(&r.desc.words(), host.base)?;
    Some((r.data() as usize, bytes))
}

/// Lets the host copy of title texture `at` go if it is only a cache of
/// title memory that is final now ([`only_a_cache`]): its bytes can be read
/// again, so a later use makes the copy anew and uploads all of it from title
/// memory. Returns the bytes it gave back. Callers hold the table's lock (the
/// address is live) and have asked nothing else of the copy. Each way it can
/// refuse counts once, in [`release_reason`], under the first gate it failed.
#[cfg(windows)]
fn release_final_copy(at: usize) -> Option<u64> {
    use release_reason::*;
    use std::sync::atomic::Ordering::Relaxed;
    counted(LOOKED);
    // SAFETY: as in `let_go_idle` (the table's lock is held).
    let r = unsafe { &*(at as *const Resource) };
    let used = r.host.used.load(Relaxed);
    if used == 0 {
        counted(NEVER_USED);
        return None;
    }
    if !fills(&r.desc) {
        counted(NOT_FILLED);
        return None;
    }
    if crate::texture::host_wrote(at) {
        counted(HOST_WROTE);
        return None;
    }
    // (Nothing asked for it lately: the translation threads' guard.)
    if !crate::host::long_ago(used, FINAL_IDLE_MS, FINAL_IDLE_FRAMES) {
        counted(NOT_IDLE);
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        counted(NO_COPY);
        return None;
    };
    if host.tiled.is_some() {
        counted(TILED);
        return None;
    }
    let Some((from, bytes)) = copy_source(r, host) else {
        counted(NO_PLACED_SOURCE);
        return None;
    };
    // (A list that recorded it and has not been reset holds the copy itself;
    // a thread that asked for it and has not yet recorded its use is guarded
    // by the idle time above, and shows here as one more count.)
    if std::sync::Arc::strong_count(host) != 1 {
        counted(HELD_LIST);
        return None;
    }
    // (A descriptor slot keeps the host texture, a prelude one it replaced:
    // one COM reference each. Both keep it alive; the count does not say
    // which, though a slot is the one that stays.)
    if crate::host::references(&host.texture) != 1 {
        counted(HELD_SLOT);
        return None;
    }
    let mut facts = Cache {
        filled: host.filled,
        level_by_level: false,
        from_store: host.prefill.lock().is_ok_and(|p| p.is_some()) || host.prefilled.load(Relaxed) > 0,
        host_wrote: false,
        held: false,
        idle: true,
        whole_final: false,
        mapped: false,
    };
    if !facts.filled {
        counted(NOT_FILLED_FROM_TITLE);
        return None;
    }
    if facts.from_store {
        counted(PREFILLED);
        return None;
    }
    // (`VICTORY_FINALS` off: nothing registers final ranges, so no range can
    // cover the copy's source and the release cannot fire. Said here rather
    // than counted as "not final", which would blame the copy's memory.)
    if !crate::finals::on() {
        counted(NOT_TRACKED);
        return None;
    }
    facts.whole_final = crate::finals::whole_for(crate::finals::Site::HostCopy, from, bytes as usize);
    if !facts.whole_final {
        counted(NOT_FINAL);
        return None;
    }
    facts.mapped = title_backing(r, host) == crate::vram::Backing::Held;
    if !facts.mapped {
        counted(NOT_MAPPED);
        return None;
    }
    if !only_a_cache(facts) {
        counted(NOT_A_CACHE);
        return None;
    }
    // (At most so many a sweep: the sweep's own limit, for the same reason.)
    if RELEASE_LEFT.fetch_update(Relaxed, Relaxed, |left| left.checked_sub(1)).is_err() {
        counted(SWEEP_LIMIT);
        return None;
    }
    let (host, _) = made.take()?;
    // Under the lock: the next use must not find the staging state of the
    // texture let go (it says "uploaded").
    crate::texture::unstage(at as This);
    r.host.wanted.store(u32::MAX, Relaxed);
    r.host.gone.store(true, Relaxed);
    KINDS[2].fetch_add(1, Relaxed);
    KINDS[3].fetch_add(host.bytes, Relaxed);
    if !host.retired_counted.swap(true, Relaxed) {
        RETIRED_TEXTURE_BYTES.fetch_add(host.bytes, Relaxed);
    }
    let given = host.bytes;
    RELEASE[RELEASED].fetch_add(1, Relaxed);
    RELEASE[RELEASED_BYTES].fetch_add(given, Relaxed);
    crate::vram::let_go(1, given, false);
    crate::host::retire(host);
    Some(given)
}

/// Lets go of the host copies of textures the title fills that are only
/// caches of final title memory ([`only_a_cache`]), right after their upload
/// rather than after the sweep's idle times: the textures with a staging
/// buffer are those a list asked to upload lately
/// (`crate::texture::staged_resources`), and of them those nothing names any
/// more and whose bytes are final go. [`let_go_idle`]'s walk in parts looks
/// at the rest in turn. Called once a second with the sweep;
/// `VICTORY_HOST_COPY_RELEASE=0` lets nothing go. What it looked at, what it
/// let go and which gate kept the rest is logged once a second
/// ([`log_release_line`]).
#[cfg(windows)]
fn release_final_copies() {
    if !release_final_on() {
        return;
    }
    // (What the release looked at since the last second, and why it kept the
    // rest: one line, before the passes, whether or not anything is staged.)
    log_release_line();
    let staged = crate::texture::staged_resources();
    if staged.is_empty() {
        return;
    }
    let (mut went, mut bytes, mut first) = (0u64, 0u64, 0usize);
    // (Only those still in the table: a texture leaves it before it is freed.)
    in_parts_of(&TEXTURES, &TEXTURES_WANTED, table_parts(), &staged, |&at| at, |&at| {
        if let Some(given) = release_final_copy(at) {
            went += 1;
            bytes += given;
            if first == 0 {
                first = at;
            }
        }
        true
    });
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "release: {went} host copies of textures the title fills, only caches of final title memory, let go after \
                 upload ({} KiB); the first: title texture {first:#x}",
                bytes >> 10
            )
        });
    }
}

/// Where the sweep's walk in parts starts at its next pass: past the copy
/// this one ended on, after a whole part; at the table's start when the part
/// reached the end of the table, or stopped early, or looked at nothing.
/// (The table is ordered by address, and that is not the order the copies are
/// used in: a start left past the last address would never move again, and
/// every copy before it — the ones whose lists and slots have let go of them
/// by now — would not be looked at for the rest of the run.)
#[cfg(windows)]
pub(crate) const fn next_from(walked: usize, part: usize, last: usize) -> usize {
    if part != 0 && walked == part { last.saturating_add(1) } else { 0 }
}

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// And, before that, a copy nothing names whose title memory is final and all
/// mapped goes as soon as it was not asked for for `FINAL_IDLE_MS` and
/// `FINAL_IDLE_FRAMES` ([`release_final_copy`], `VICTORY_HOST_COPY_RELEASE`):
/// it is only a cache of bytes title memory can give again.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// shortcut: [`host_resource`] hands out the host texture without holding
/// it; a thread that asked for it and has not yet recorded its use (which
/// makes the list or the slot hold it) is protected by that idle time alone.
/// Every caller uses it at once, within the title's call.
/// Called before a submission starts, by the thread that submits.
/// `VICTORY_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    RELEASE_LEFT.store(RELEASE_MOST, Relaxed);
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) =
            replaced.drain(..).partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    block_census();
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP
        .get_or_init(|| !matches!(std::env::var("VICTORY_TEXTURE_KEEP").as_deref(), Ok("0") | Ok("1")));
    // (`VICTORY_VRAM_POLICY`: by the line under the budget as it is now,
    // `crate::vram::plan`; over it in `crate::vram::drain_order`.)
    // (`VICTORY_POOL_EVACUATE=1`: under the line, sparse blocks emptied of
    // what nothing holds, `crate::vram::evacuation`.)
    let (idle_ms, most, drain, empties_only) = match memory {
        Some([budget, used, ..]) if keep && crate::vram::on() => {
            let pool = crate::pool::usage();
            let kept = crate::shadow::card_room_kept() + targets_room_kept();
            let percent = crate::vram::target_percent();
            let pending = pool.pending.saturating_add(RETIRED_TEXTURE_BYTES.load(Relaxed));
            let mut plan = crate::vram::plan(budget, used, pool.usable, kept, pending, percent);
            if !plan.drain
                && crate::vram::evacuate_on()
                && let Some(evacuate) = crate::vram::evacuation(budget, used, pool.sparse_holes, pool.block, percent)
            {
                plan = evacuate;
            }
            // (`VICTORY_POOL_REPACK`: the copies of sparse blocks that a slot
            // or a list holds are moved into fuller ones, `repack_sparse`.)
            repack_sparse(budget, used, pool.sparse_holes, pool.block);
            // (`VICTORY_EVICT_FOR_ROOM`: and what textures held back for want
            // of room asked for, `crate::vram::urgent`.)
            let wanted = crate::vram::take_wanted();
            if wanted > 0 {
                crate::vram::URGENT[0].fetch_add(1, Relaxed);
                crate::vram::URGENT[1].fetch_add(wanted, Relaxed);
                plan = crate::vram::urgent(plan, wanted);
            }
            (plan.idle_ms, plan.most, plan.drain, plan.empties_only)
        }
        Some([budget, used, ..]) if keep => {
            let used = used.saturating_sub(crate::pool::texture_room())
                + crate::shadow::card_room_kept()
                + targets_room_kept();
            let (idle_ms, most) = crate::host::vram_keep(budget, used);
            (idle_ms, most, false, false)
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX, false, false),
    };
    // Under the commit lines (`crate::commit`): the card's memory counts
    // against the PC's commit too, so whatever room the card has, every
    // copy idle for 30 s goes (under the low line) or for 3 s (under the
    // floor), instead of ten minutes' keeping. (Over the policy's line its
    // own order stands.)
    let (idle_ms, most) = if crate::commit::low() && !drain {
        (crate::commit::card_idle_ms(idle_ms), u64::MAX)
    } else {
        (idle_ms, most)
    };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one; `given`: what they gave back as the limit counts.
    let (mut went, mut bytes, mut given, mut first) = (0u64, 0u64, 0u64, None);
    // (A walk that is not in parts holds the table for all of it; what is
    // chosen and sorted between the two walks holds nothing.)
    let parts = table_parts();
    // With a limit, the longest idle first; over the policy's line, in its
    // order, with what each gives back.
    let title = drain && crate::vram::title_frees();
    #[cfg(feature = "diagnostics")]
    title_census();
    // The copies nothing names any more whose title memory is final: let go
    // after their upload, not after the idle time under the card's line
    // (`VICTORY_HOST_COPY_RELEASE`).
    release_final_copies();
    if title && !empties_only {
        shrink_held(most);
    }
    let mut by_age: Vec<(usize, Option<u64>)> = Vec::new();
    let mut as_backed: std::collections::HashMap<usize, crate::vram::Backing> = std::collections::HashMap::new();
    if most != u64::MAX && most > 0 {
        let mut idle: Vec<crate::vram::Candidate> = Vec::new();
        // Those to ask about, of `idle`.
        let mut ask_of: Vec<(usize, usize)> = Vec::new();
        let now = crate::host::moment() & 0xffff_ffff;
        in_parts(&TEXTURES, &TEXTURES_WANTED, parts, 0, usize::MAX, |at| {
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                let (block, bytes, backing) = if drain {
                    match r.host.made.try_lock().ok().as_deref().and_then(Option::as_ref) {
                        // (Evacuating, one a slot or a list holds is no
                        // candidate: its block would not empty.)
                        Some((host, _))
                            if empties_only
                                && (std::sync::Arc::strong_count(host) > 1
                                    || crate::host::references(&host.texture) > 1
                                    || crate::texture::host_wrote(at)) =>
                        {
                            return true;
                        }
                        // (One a slot or a list holds is not let go: not
                        // asked about. It stays a candidate, as before.)
                        Some((host, _)) => {
                            let ask = title
                                && !empties_only
                                && std::sync::Arc::strong_count(host) == 1
                                && crate::host::references(&host.texture) == 1;
                            if ask {
                                ask_of.push((idle.len(), at));
                            }
                            (host.block, host.bytes, crate::vram::Backing::Held)
                        }
                        None => return true,
                    }
                } else {
                    (None, 0, crate::vram::Backing::Held)
                };
                let unused = now.saturating_sub(used & 0xffff_ffff);
                idle.push(crate::vram::Candidate { at, block, bytes, idle: unused, backing });
            }
            true
        });
        // What the title has of each is asked for at most so long (the bound
        // is from when the sweep ran on the submitting thread); those past
        // it count as held.
        // (`VICTORY_SWEEP_ROUND`: in rounds, each asking from where the last
        // one stopped, and for longer beside the submitting thread:
        // `crate::vram::ask_order`. From the first each time, the copies
        // behind those a look has time for were never asked about.)
        let ask_us = crate::vram::ask_us(crate::toggled!("VICTORY_LATER"));
        let asking = std::time::Instant::now();
        let mut backed: Vec<(usize, crate::vram::Backing)> = Vec::new();
        if crate::vram::round_on() {
            let copies: Vec<(usize, u64)> = ask_of.iter().map(|&(i, at)| (at, idle[i].bytes)).collect();
            let from = crate::vram::ASK_FROM.each_ref().map(|f| f.load(Relaxed));
            let kinds = crate::vram::ask_order(&copies, from);
            for (kind, order) in kinds.iter().enumerate() {
                // (Each with its place in the order: one that left the table
                // since is passed over.)
                let members: Vec<(usize, usize)> = order.iter().copied().enumerate().collect();
                let until = if kind == 0 && !kinds[1].is_empty() { ask_us * 3 / 4 } else { ask_us };
                let mut reached = 0;
                in_parts_of(&TEXTURES, &TEXTURES_WANTED, parts, &members, |&(_, j)| copies[j].0, |&(place, j)| {
                    let (i, at) = ask_of[j];
                    // SAFETY: as below.
                    let r = unsafe { &*(at as *const Resource) };
                    if let Some((host, _)) = r.host.made.try_lock().ok().as_deref().and_then(Option::as_ref) {
                        backed.push((i, title_backing(r, host)));
                    }
                    reached = place + 1;
                    reached % 16 != 0 || asking.elapsed().as_micros() < until
                });
                let (next, round) = crate::vram::ask_next(&copies, order, reached, from[kind]);
                crate::vram::ASK_FROM[kind].store(next, Relaxed);
                if kind == 0 && round {
                    crate::vram::ASKED[5].fetch_add(1, Relaxed);
                }
            }
        } else {
            in_parts_of(&TEXTURES, &TEXTURES_WANTED, parts, &ask_of, |&(_, at)| at, |&(i, at)| {
                // SAFETY: as below.
                let r = unsafe { &*(at as *const Resource) };
                if let Some((host, _)) = r.host.made.try_lock().ok().as_deref().and_then(Option::as_ref) {
                    backed.push((i, title_backing(r, host)));
                }
                backed.len() % 16 != 15 || asking.elapsed().as_micros() < ask_us
            });
        }
        if !ask_of.is_empty() {
            let let_go = backed.iter().filter(|b| b.1 != crate::vram::Backing::Held).count();
            for (sum, add) in crate::vram::ASKED.iter().zip([1, ask_of.len(), backed.len(), let_go, asking.elapsed().as_micros() as usize]) {
                sum.fetch_add(add as u64, Relaxed);
            }
        }
        for (i, backing) in backed {
            idle[i].backing = backing;
        }
        if drain {
            let live = crate::pool::live_by_block();
            as_backed = idle.iter().filter(|_| title).map(|c| (c.at, c.backing)).collect();
            by_age = crate::vram::drain_order(&idle, &live, crate::pool::block_bytes(), empties_only, title)
                .into_iter()
                .map(|(at, gives)| (at, Some(gives)))
                .collect();
        } else {
            idle.sort_unstable_by_key(|c| (std::cmp::Reverse(c.idle), c.at));
            by_age = idle.into_iter().map(|c| (c.at, None)).collect();
        }
    }
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next: a play has over 100,000
    // (`VICTORY_TEXTURE_SWEEP=whole`: all each time, as before).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let part = if most != u64::MAX {
        0
    } else if whole || idle_ms < 60_000 {
        usize::MAX
    } else {
        PART
    };
    let from = if part == PART { FROM.load(Relaxed) } else { 0 };
    // (Read after the walk, while `look` still borrows what it changes.)
    let looked = std::sync::atomic::AtomicUsize::new(0);
    // The last copy the walk in parts looked at (`next_from`).
    let last = std::sync::atomic::AtomicUsize::new(0);
    let began = std::time::Instant::now();
    let max_evict_per_tick: u64 = if drain { 4096 } else { 1024 };
    let max_sweep_us: u128 = if drain { 10_000 } else { 4_000 };
    let mut look = |at: usize, gives: Option<u64>| {
        if given >= most || went >= max_evict_per_tick || (went > 0 && looked.load(Relaxed) & 31 == 0 && began.elapsed().as_micros() >= max_sweep_us) {
            return false;
        }
        looked.fetch_add(1, Relaxed);
        last.store(at, Relaxed);
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0 || !fills(&r.desc) || crate::texture::host_wrote(at) {
            return true;
        }
        // Under the card's line a copy is kept while its texture may be used
        // again; one that is only a cache of final title memory goes after
        // its upload instead ([`release_final_copy`], here on the walk in
        // parts, which looks at every texture in turn).
        if !crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
            if part == PART && release_final_on() && crate::host::long_ago(used, FINAL_IDLE_MS, FINAL_IDLE_FRAMES) {
                release_final_copy(at);
            }
            return true;
        }
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let idle = made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
            });
            if idle {
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded").
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                made.take()
            } else {
                None
            }
        };
        if let Some((host, _)) = gone {
            r.host.gone.store(true, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::late::let_go(at, host.base);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            if let Some(&backing) = as_backed.get(&at) {
                crate::vram::LET_GO_AS[backing as usize][0].fetch_add(1, Relaxed);
                crate::vram::LET_GO_AS[backing as usize][1].fetch_add(host.bytes, Relaxed);
            }
            went += 1;
            bytes += host.bytes;
            given += gives.unwrap_or(host.bytes);
            if first.is_none() {
                first = Some(at);
            }
            if !host.retired_counted.swap(true, Relaxed) {
                RETIRED_TEXTURE_BYTES.fetch_add(host.bytes, Relaxed);
            }
            crate::host::retire(host);
        }
        true
    };
    if part > 0 {
        in_parts(&TEXTURES, &TEXTURES_WANTED, parts, from, part, |at| look(at, None));
        // (A ring: the table is ordered by address, which is not the order
        // the copies are used in, so a start left past the last address
        // would never move again and the copies behind it would not be
        // looked at for the rest of the run.)
        FROM.store(next_from(looked.load(Relaxed), part, last.load(Relaxed)), Relaxed);
    }
    in_parts_of(&TEXTURES, &TEXTURES_WANTED, parts, &by_age, |c| c.0, |&(at, gives)| look(at, gives));
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if went > 0 && empties_only {
        crate::vram::EVACUATED[0].fetch_add(went, Relaxed);
        crate::vram::EVACUATED[1].fetch_add(bytes, Relaxed);
    }
    if went > 0 {
        crate::vram::let_go(went, bytes, drain && !empties_only);
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// For the memory line: the host copies the sweep never lets go
/// ([`let_go_idle`] takes only copies of textures the title fills that the
/// host never copied into), by what would say they are dead weight. A
/// count and the bytes (twins included) of: the copies the host renders to
/// or writes; of them, those whose title memory is not mapped now (its
/// first page); those nothing has used for 30 seconds and 60 frames and
/// that no list and no slot holds; those that are both; the copies of
/// textures the title fills that the host copied into; and, of the first,
/// the placed ones. Render-target copies grew from 2,319 MB at the world's
/// first frame to 3,075 MB 150 s later in run 197 and never shrank, while
/// 26,517 copies of filled textures were let go to stay under the card's
/// line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn targets_census() -> [u64; 14] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut c = [0u64; 14];
    each_texture(|at| {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, twin)) = made.as_ref() else {
            return true;
        };
        let copied_into = host.filled && crate::texture::host_wrote(at);
        if host.filled && !copied_into {
            return true;
        }
        let bytes = host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
        let mut add = |i: usize| {
            c[i] += 1;
            c[i + 1] += bytes;
        };
        if copied_into {
            add(8);
            return true;
        }
        add(0);
        let placed = r.host.placed.load(Relaxed);
        // Its first page: what is there of a texture starts there.
        let unmapped = placed && !crate::texture::committed(r.data().cast_const(), 1);
        let idle = crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60)
            && std::sync::Arc::strong_count(host) == 1
            && crate::host::references(&host.texture) == 1;
        if unmapped {
            add(2);
        }
        if idle {
            add(4);
        }
        if unmapped && idle {
            add(6);
        }
        if placed {
            add(10);
        }
        // Unused for half a minute, whatever holds it (a slot the title does
        // not write again keeps what it views for good).
        if crate::host::long_ago(r.host.used.load(Relaxed), 30_000, 60) {
            add(12);
        }
        true
    });
    c
}

/// For the memory line: title textures with a host copy the host renders
/// to or writes and those copies' bytes (twins included); title textures
/// without a host copy and the bytes of title memory they are; host copies
/// of textures the title fills and their bytes; of all title textures,
/// the placed ones with a host copy; the bytes of the twins alone (the
/// layer's own: the console has no second texture for a depth texture
/// shaders write); and, of the host copies of placed textures the title
/// fills, the bytes of those whose title memory is not mapped any more and
/// of those a descriptor slot still shows (the card holds a texture the
/// title has given up for as long as a slot shows it). The last two are
/// estimates from every 16th such texture: asking Windows about the memory
/// of all 16,000 takes too long.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn census() -> [u64; 10] {
    const EVERY: u64 = 16;
    let mut count = [0u64; 10];
    let mut placed_filled = 0u64;
    each_texture(|at| {
        // SAFETY: as in `let_go_idle`.
        let r = unsafe { &*(at as *const Resource) };
        let made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
        match made.as_ref() {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(std::sync::atomic::Ordering::Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
            }
            None => {
                count[2] += 1;
                count[3] += footprint(&r.desc).map_or(0, |f| f.size);
            }
        }
        true
    });
    count
}

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
#[cfg(windows)]
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for `texture`.
#[cfg(windows)]
fn host_bytes(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: plain queries on a live resource and device.
    unsafe {
        let desc = texture.GetDesc();
        host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    }
}

#[cfg(windows)]
impl HostTexture {
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// The bytes the host gives it (0 for one made level by level).
    pub(crate) fn host_bytes(&self) -> u64 {
        self.bytes
    }

    /// An upload of what was read after the asking `read_at` (0: not told)
    /// is in it once submission `after` has run (0: now).
    pub(crate) fn filled_by(&self, read_at: u64, after: u64) {
        use std::sync::atomic::Ordering::{Release, SeqCst};
        // (Not told of while the two are changed.)
        self.read_at.store(0, SeqCst);
        self.after.store(after, SeqCst);
        self.read_at.store(read_at, SeqCst);
        self.ever_uploaded.store(true, Release);
    }

    /// Marks this host copy as having received real data (e.g., on-demand tile
    /// upload or `texstore` prefill).
    pub(crate) fn mark_uploaded(&self) {
        self.ever_uploaded.store(true, std::sync::atomic::Ordering::Release);
    }

    /// What it holds was found to be what title memory holds, read after the
    /// asking `asked`.
    pub(crate) fn read_again(&self, asked: u64) {
        use std::sync::atomic::Ordering::SeqCst;
        // (Only if its fill told of itself: one that did not was not whole.)
        let _ = self.read_at.fetch_update(SeqCst, SeqCst, |was| (was != 0 && was < asked).then_some(asked));
    }

    fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = host_bytes(&texture);
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let flags = desc.Flags.0 as u32;
        let block = crate::pool::block_of(&texture);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes,
            filled: false,
            tiled: None,
            base: 0,
            serial: SERIAL.fetch_add(1, Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            levels: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            before: Default::default(),
            read_at: Default::default(),
            after: Default::default(),
            ever_uploaded: std::sync::atomic::AtomicBool::new(false),
            flags,
            gpu_written: crate::texture::GpuWritten::of(&desc),
            block,
            retired_counted: std::sync::atomic::AtomicBool::new(false),
            castable_r9g9b9e5: false,
        }
    }

    /// A texture made without memory of its own (`crate::tiles`): counted
    /// as a host texture of no bytes.
    fn new_tiled(
        texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        state: u32,
        tiled: crate::tiles::Tiled,
    ) -> HostTexture {
        HOST_TEXTURES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let flags = desc.Flags.0 as u32;
        HostTexture {
            texture,
            state: std::sync::atomic::AtomicU32::new(state),
            bytes: 0,
            filled: false,
            tiled: Some(tiled),
            base: 0,
            serial: SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1,
            grown: Default::default(),
            holds: Default::default(),
            levels: Default::default(),
            ahead: crate::texture::ahead::fresh(),
            prefill: Default::default(),
            prefilled: Default::default(),
            before: Default::default(),
            read_at: Default::default(),
            after: Default::default(),
            ever_uploaded: std::sync::atomic::AtomicBool::new(false),
            flags,
            gpu_written: crate::texture::GpuWritten::of(&desc),
            block: None,
            retired_counted: std::sync::atomic::AtomicBool::new(false),
            castable_r9g9b9e5: false,
        }
    }
}

#[cfg(windows)]
impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.retired_counted.load(Relaxed) {
            RETIRED_TEXTURE_BYTES.fetch_sub(self.bytes, Relaxed);
        }
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.filled {
            KINDS[0].fetch_sub(1, Relaxed);
            KINDS[1].fetch_sub(self.bytes, Relaxed);
        }
    }
}

/// How many textures placed in title memory have a resource of ours
/// (never released), for the memory line.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.iter().map(|shard| shard.lock().unwrap_or_else(|e| e.into_inner()).len() as u64).sum()
}

/// Moves the host texture to `wanted` (a host texture state); the host
/// resource and the state it leaves, if that is a change.
#[cfg(windows)]
pub(crate) fn host_transition(this: This, wanted: u32) -> Option<(*mut c_void, u32)> {
    use windows::core::Interface;
    hosted_with(this, true, |(host, _)| {
        let before = host.state.swap(wanted, std::sync::atomic::Ordering::Relaxed);
        (before != wanted).then(|| (host.texture.as_raw(), before))
    })
    .flatten()
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the resource holds the host copy until the title releases it
    // (lists and slots that name the texture hold it past that), or until
    // `let_go_idle` takes it: only from a texture the title fills, that no
    // list and no slot holds and that nothing asked for in seconds (the
    // asking just made is noted under the same lock).
    hosted_with(this, true, |(host, _)| unsafe { &*std::ptr::from_ref(&host.texture) })
}

/// Whether `this` is a valid title resource created by this runtime.
#[cfg(windows)]
pub(crate) fn is_resource(this: This) -> bool {
    let mut table = [0; size_of::<usize>()];
    crate::host::read_into(this.cast(), &mut table)
        && usize::from_ne_bytes(table) == RESOURCE_FUNCTIONS.0.as_ptr() as usize
}

/// A title texture's host copy, shared, for a list to hold.
#[cfg(windows)]
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    // (Its twin's count is not touched: `hosted` took and let go of it.)
    host_copy_with(this, std::sync::Arc::clone)
}

/// [`host_copy`], with `f` given the copy under the resource's lock instead
/// of a new reference to it ([`hosted_with`]).
#[cfg(windows)]
pub(crate) fn host_copy_with<T>(this: This, f: impl FnOnce(&std::sync::Arc<HostTexture>) -> T) -> Option<T> {
    if this.is_null() {
        return None;
    }
    hosted_with(this, true, |(host, _)| f(host))
}

/// A title texture's host copy if it is made; not made here.
#[cfg(windows)]
pub(crate) fn made_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, bool, Option<u32>)> {
    host_texture_as(desc, state, clear, false)
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, bool, Option<u32>)> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel).
    if fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!("texture {}x{} f{} flags {:#x} (in a block)", d.width, d.height, d.format, d.flags)
        });
        return Some((t, false, None));
    }
    let mut texture: Option<ID3D12Resource> = None;
    let mut castable_r9g9b9e5 = false;
    let mut override_state = None;
    let made = if reserved {
        // The card's own layout of 64 KiB tiles, which a reserved texture
        // must have.
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
        // SAFETY: as below; a texture the title fills has no clear value.
        unsafe {
            host.device.CreateReservedResource(
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(
                    crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                ),
                None,
                &mut texture,
            )
        }
    } else {
        // Try CreateCommittedResource3 with RelaxedFormatCasting for R32_UINT
        // / R32_TYPELESS UAV textures so R9G9B9E5_SHAREDEXP placed views can
        // sample them directly with zero copy and zero duplicate VRAM.
        let mut tried_cast = None;
        if (d.format == 42 || d.format == 39)
            && d.flags & UNORDERED != 0
            && d.flags & DEPTH == 0
            && d.sample_count <= 1
            && relaxed_format_casting()
            && let Ok(device10) = windows::core::Interface::cast::<ID3D12Device10>(&host.device)
        {
            use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
            // SAFETY: ResourceDesc has the exact same layout as D3D12_RESOURCE_DESC.
            let base_desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read((&raw const d).cast()) };
            let desc1 = D3D12_RESOURCE_DESC1 {
                Dimension: base_desc.Dimension,
                Alignment: base_desc.Alignment,
                Width: base_desc.Width,
                Height: base_desc.Height,
                DepthOrArraySize: base_desc.DepthOrArraySize,
                MipLevels: base_desc.MipLevels,
                Format: base_desc.Format,
                SampleDesc: base_desc.SampleDesc,
                Layout: base_desc.Layout,
                Flags: base_desc.Flags,
                SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
            };
            const CASTABLE_TYPED: [DXGI_FORMAT; 2] = [DXGI_FORMAT(42), DXGI_FORMAT(67)];
            const CASTABLE_TYPELESS: [DXGI_FORMAT; 4] =
                [DXGI_FORMAT(42), DXGI_FORMAT(41), DXGI_FORMAT(43), DXGI_FORMAT(67)];
            let formats: &[DXGI_FORMAT] =
                if d.format == 39 { &CASTABLE_TYPELESS } else { &CASTABLE_TYPED };
            // SAFETY: valid D3D12_RESOURCE_DESC1 and castable format slice;
            // InitialLayout is COMMON (state 0), which matches override_state.
            let res = unsafe {
                device10.CreateCommittedResource3(
                    &heap,
                    crate::host::not_resident(),
                    &desc1,
                    D3D12_BARRIER_LAYOUT_COMMON,
                    clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                    None,
                    Some(formats),
                    &mut texture,
                )
            };
            if res.is_ok() && texture.is_some() {
                castable_r9g9b9e5 = true;
                override_state = Some(0);
                tried_cast = Some(Ok(()));
            } else {
                texture = None;
                tracing::debug!(error = ?res.err(), desc = ?d, "CreateCommittedResource3 castable fallback");
            }
        }
        match tried_cast {
            Some(ok) => ok,
            None => {
                // SAFETY: the description has the host layout (checked size, same
                // fields); the out pointer is ours.
                unsafe {
                    host.device.CreateCommittedResource(
                        &heap,
                        crate::host::not_resident(),
                        (&raw const d).cast(),
                        D3D12_RESOURCE_STATES(
                            crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32,
                        ),
                        // The same layout: format, then color or depth and stencil.
                        clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                        &mut texture,
                    )
                }
            }
        }
    };
    if let Err(e) = &made {
        crate::residency::allocation_error(e);
        tracing::warn!(error = %e, desc = ?d, reserved, "no host texture");
    }
    if !reserved
        && made.is_ok()
        && let Some(t) = &texture
        && let Err(e) = crate::host::resident(&host.device, t).and_then(|()| crate::host::mapped(&host.device))
    {
        tracing::warn!(error = %e, desc = ?d, "a host texture is not resident");
        texture = None;
    }
    if let Some(t) = &texture {
        crate::host::name(t, || {
            format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags)
        });
        // Targets, depth and what shaders write: the last the system moves
        // out of the card's memory (`VICTORY_VRAM_PRIORITY`).
        if !reserved && d.flags & (TARGET | DEPTH | UNORDERED) != 0 {
            crate::vram::keep_first(&host.device, t);
        }
        // (`VICTORY_VRAM_LEDGER`: by what the host does with it.)
        if !reserved && crate::ledger::on() {
            static SLOTS: [std::sync::OnceLock<usize>; 4] = [const { std::sync::OnceLock::new() }; 4];
            const NAMES: [&str; 4] = [
                "render targets (own memory)",
                "depth (own memory)",
                "textures shaders write (own memory)",
                "textures the title fills (own memory)",
            ];
            let kind = if d.flags & DEPTH != 0 {
                1
            } else if d.flags & TARGET != 0 {
                0
            } else if d.flags & UNORDERED != 0 {
                2
            } else {
                3
            };
            crate::ledger::note(t, crate::ledger::slot_in(&SLOTS[kind], NAMES[kind], true), host_bytes(t), || {
                format!("{} {}x{}x{} f{} levels {}", NAMES[kind], d.width, d.height, d.depth_or_array_size, d.format, d.mip_levels)
            });
        }
    }
    texture.map(|t| (t, castable_r9g9b9e5, override_state))
}

/// The host copy of title texture `this` if it is made and was made
/// without memory of its own (`crate::tiles`); it is not made here.
#[cfg(windows)]
pub(crate) fn host_tiled(this: This) -> Option<OnDemand> {
    if this.is_null() || !crate::tiles::wanted() {
        return None;
    }
    hosted(this, false).map(|(host, _)| host).filter(|host| host.tiled.is_some()).map(OnDemand)
}

/// The first level a view of title texture `this` may show, if its host
/// copy is made level by level and some level is held and has memory
/// (`crate::tiles::Tiled::first_shown`).
#[cfg(windows)]
pub(crate) fn first_shown(this: This) -> Option<u32> {
    host_tiled(this)?.tiled()?.first_shown()
}

/// A host copy made without memory of its own (`crate::tiles`), as a
/// submission-time step of a list holds it.
#[cfg(windows)]
#[derive(Clone)]
pub(crate) struct OnDemand(std::sync::Arc<HostTexture>);

// SAFETY: the host texture is named only in queue calls, which any thread
// may make; what it has been given is behind a lock of its own.
#[cfg(windows)]
unsafe impl Send for OnDemand {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for OnDemand {}

#[cfg(windows)]
impl OnDemand {
    pub(crate) fn tiled(&self) -> Option<&crate::tiles::Tiled> {
        self.0.tiled.as_ref()
    }

    /// [`crate::tiles::Tiled::uploaded`]; `memory`: where the texture's
    /// title memory starts (its slots are made again if the first level
    /// they may show changed).
    /// Held levels get tiles only while the card has room ([`room`]).
    /// Returns whether a level is still without its tiles: the caller
    /// records the upload again later.
    pub(crate) fn uploaded(&self, held: u32, memory: u64) -> bool {
        let Some(tiled) = &self.0.tiled else {
            return false;
        };
        let (changed, waiting) = tiled.uploaded(&self.0.texture, held, room(crate::host::host().and_then(|h| h.video_memory())));
        if changed {
            crate::descriptor::host::levels_changed(memory);
        }
        if waiting {
            crate::tiles::STATS[9].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        waiting
    }

    /// [`crate::tiles::Tiled::card_wrote`]; `memory` as above.
    pub(crate) fn card_wrote(&self, levels: u32, memory: u64) {
        if let Some(tiled) = &self.0.tiled
            && tiled.card_wrote(&self.0.texture, levels)
        {
            crate::descriptor::host::levels_changed(memory);
        }
    }
}

/// A texture's console memory and description; `None` for buffers.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER).then(|| (r.data().cast_const(), r.desc))
}

/// The format and the shader view dimension (`D3D12_SRV_DIMENSION`
/// numbering) of a view with no description of texture `this`: the whole
/// resource. `None` for a buffer.
#[cfg(windows)]
pub(crate) fn default_view_kind(this: This) -> Option<(u32, u32)> {
    let (_, d) = texture_memory(this)?;
    Some((d.format, default_view_dimension(d.dimension, d.depth_or_array_size, d.sample_count)?))
}

/// A texture's width and height (`None` for buffers).
#[cfg(windows)]
pub(crate) fn texture_size(this: This) -> Option<(u64, u32)> {
    let (_, d) = texture_memory(this)?;
    Some((d.width, d.height))
}

/// [`texture_size`] of a texture placed with the description `desc`.
#[cfg(windows)]
pub(crate) fn placed_size(desc: &[u32; 14]) -> Option<(u64, u32)> {
    // SAFETY: 56 bytes in the description's layout (as `placed_bytes`).
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    (d.dimension != BUFFER).then_some((d.width, d.height))
}

/// [`default_view_kind`]'s dimension of a resource of `dimension` (1D 2, 2D
/// 3, 3D 4), `layers` deep, of `samples`.
fn default_view_dimension(dimension: u32, layers: u16, samples: u32) -> Option<u32> {
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const TEXTURE_3D: u32 = 4;
    Some(match dimension {
        TEXTURE_1D if layers > 1 => 3,
        TEXTURE_1D => 2,
        TEXTURE_2D if samples > 1 && layers > 1 => 7,
        TEXTURE_2D if samples > 1 => 6,
        TEXTURE_2D if layers > 1 => 5,
        TEXTURE_2D => 4,
        TEXTURE_3D => 8,
        _ => return None,
    })
}

#[cfg(test)]
#[test]
fn a_view_with_no_description_shows_the_whole_texture() {
    assert_eq!(default_view_dimension(3, 1, 1), Some(4));
    assert_eq!(default_view_dimension(3, 6, 1), Some(5));
    assert_eq!(default_view_dimension(3, 1, 4), Some(6));
    assert_eq!(default_view_dimension(2, 1, 1), Some(2));
    assert_eq!(default_view_dimension(4, 1, 1), Some(8));
    assert_eq!(default_view_dimension(1, 1, 1), None);
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

impl Resource {
    fn data(&self) -> *mut u8 {
        match self.backing {
            Backing::Committed(ref memory) => memory.ptr.as_ptr(),
            // SAFETY: placement checked the range lies inside the heap.
            Backing::Placed { heap, offset } => unsafe {
                (*heap.cast::<Heap>())
                    .memory
                    .ptr
                    .as_ptr()
                    .add(offset as usize)
            },
            Backing::Address(at) => at,
        }
    }
}

fn resource<'a>(this: This) -> &'a Resource {
    // SAFETY: called from resource methods only.
    unsafe { &*this.cast::<Resource>() }
}

// The creation methods' own arguments, passed on.
#[allow(clippy::too_many_arguments)]
fn hand_out_resource(
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = (state, clear);
    let resource = Box::new(Resource {
        object: Object::new(&RESOURCE_FUNCTIONS),
        desc,
        heap,
        heap_flags,
        backing,
        #[cfg(windows)]
        host: Hosted {
            made: std::sync::Mutex::new(None),
            state,
            // SAFETY: the title passes a whole clear value (the format,
            // then color or depth and stencil: 5 words) or null.
            clear: (!clear.is_null()).then(|| unsafe { clear.cast::<[u32; 5]>().read_unaligned() }),
            used: std::sync::atomic::AtomicU64::new(0),
            refused: std::sync::atomic::AtomicBool::new(false),
            gone: std::sync::atomic::AtomicBool::new(false),
            placed: std::sync::atomic::AtomicBool::new(false),
            wanted: std::sync::atomic::AtomicU32::new(u32::MAX),
            grown: std::sync::atomic::AtomicBool::new(false),
            shown: std::sync::atomic::AtomicU32::new(0),
            replaced: std::sync::Mutex::new(None),
        },
    });
    // The host copy waits for the texture's first use ([`Hosted`]).
    #[cfg(windows)]
    if desc.dimension != BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        textures().insert(at);
        crate::texback::replaced(resource.data() as usize);
        if !fills(&desc) {
            let va = resource.data() as u64;
            let replaced = TARGETS_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(va, at)
                .is_some();
            if replaced {
                crate::descriptor::host::levels_changed(va);
            }
        }
        if !lazy() {
            let _ = hosted(at as This, true);
        }
    }
    #[cfg(windows)]
    if desc.dimension == BUFFER {
        let at = std::ptr::from_ref::<Resource>(&resource) as usize;
        crate::shadow::register(at, resource.data() as u64, desc.width);
    }
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

#[cfg(windows)]
impl Drop for Resource {
    fn drop(&mut self) {
        // Out of the table of textures first: the sweep looks at the ones
        // in it, under its lock.
        if self.desc.dimension != BUFFER {
            let address = std::ptr::from_ref::<Resource>(self) as usize;
            crate::texback::released(address);
            crate::texlate::gone(address);
            #[cfg(feature = "diagnostics")]
            crate::late::texture_gone(address);
            textures().remove(&address);
            if !fills(&self.desc) {
                let at = self.data() as u64;
                let removed = {
                    let mut targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
                    if targets.get(&at) == Some(&(std::ptr::from_ref::<Resource>(self) as usize)) {
                        targets.remove(&at);
                        true
                    } else {
                        false
                    }
                };
                if removed {
                    crate::descriptor::host::levels_changed(at);
                }
            }
        }
        let made = self
            .host
            .made
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        #[cfg(feature = "diagnostics")]
        if made
            .as_ref()
            .is_some_and(|(h, _)| std::sync::Arc::strong_count(h) > 1)
        {
            // Before lists held their textures, this freed a texture that
            // lists not yet run still named (a GPU page fault).
            static OUTLIVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = OUTLIVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    desc = ?self.desc,
                    "a title texture was released while a list not yet reset names its host copy"
                );
            }
        }
        // A running submission may still read the host copy (and a depth
        // texture's colour twin).
        if let Some((host, twin)) = made {
            if !host.retired_counted.swap(true, std::sync::atomic::Ordering::Relaxed) {
                RETIRED_TEXTURE_BYTES.fetch_add(host.bytes, std::sync::atomic::Ordering::Relaxed);
            }
            crate::host::retire(host);
            if let Some(twin) = twin {
                crate::host::retire(twin);
            }
        }
        crate::texture::forget(std::ptr::from_ref::<Resource>(self) as usize);
        crate::descriptor::forget(std::ptr::from_ref::<Resource>(self) as usize);
        if self.desc.dimension == BUFFER {
            crate::shadow::unregister(
                std::ptr::from_ref::<Resource>(self) as usize,
                self.data() as u64,
            );
        }
    }
}

pub(crate) extern "system" fn create_committed(
    _: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes both descriptions (null is tolerated).
    let (Some(&heap), Some(&desc)) = (unsafe { (heap.as_ref(), desc.as_ref()) }) else {
        return E_INVALIDARG;
    };
    let Some(info) = footprint(&desc) else {
        tracing::warn!(?desc, "no size for this resource");
        return E_INVALIDARG;
    };
    tracing::debug!(
        dimension = desc.dimension,
        size = info.size,
        heap = heap.kind,
        "committed resource"
    );
    let memory = match Memory::for_resource(info, heap.kind) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    hand_out_resource(
        desc,
        heap,
        heap_flags,
        Backing::Committed(memory),
        state,
        clear,
        iid,
        out,
    )
}

/// Device method 0x3f8, inferred from the title's calls
/// (title+0x193e1b4: its back buffers, heap flag "allow display"): the
/// committed resource creation of the enhanced-barrier interfaces,
/// `(heap, heap flags, desc1, initial layout, clear value, protected
/// session, castable format count, castable formats, iid, out)`. The host
/// copy starts in the common state, as layouts are not tracked.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn create_committed3(
    this: This,
    heap: *const HeapProperties,
    heap_flags: u32,
    desc: *const ResourceDesc,
    _layout: u32,
    clear: *const c_void,
    _protected: This,
    _castable_count: u32,
    _castable: *const u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    const COMMON: u32 = 0;
    create_committed(this, heap, heap_flags, desc, COMMON, clear, iid, out)
}

/// Registered page pools (64 KiB pages the title maps into tiled
/// resources by page index): first address and page count; a handle is an
/// index plus one, a removed pool leaves `None`.
static PAGE_POOLS: std::sync::Mutex<Vec<Option<(u64, u32)>>> = std::sync::Mutex::new(Vec::new());

fn page_pools() -> std::sync::MutexGuard<'static, Vec<Option<(u64, u32)>>> {
    PAGE_POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method 0x250: `(address, page count, handle out)`.
pub(crate) extern "system" fn register_page_pool(
    _: This,
    address: u64,
    pages: u32,
    out: *mut usize,
) -> HRESULT {
    if out.is_null() || pages == 0 || !address.is_multiple_of(KIB_64) {
        return E_INVALIDARG;
    }
    tracing::debug!(address = format_args!("{address:#x}"), pages, "page pool");
    let mut pools = page_pools();
    pools.push(Some((address, pages)));
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(pools.len()) };
    S_OK
}

/// Device method 0x258.
pub(crate) extern "system" fn unregister_page_pool(_: This, handle: usize) -> HRESULT {
    match page_pools().get_mut(handle.wrapping_sub(1)) {
        Some(pool @ Some(_)) => {
            *pool = None;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

/// Device method 0x428, one of the `ID3D12Device9` to `ID3D12Device11`
/// additions. From the title's call: a resource at a virtual
/// address the title mapped itself, `(address, desc1, initial barrier
/// layout, clear value, iid, out)`, as `CreatePlacedResourceX` with
/// enhanced barriers. GPU addresses are CPU addresses, so the resource is
/// a view of that memory. `D3D12_RESOURCE_DESC1` starts like the plain
/// description; its sampler feedback region is not needed.
pub(crate) extern "system" fn create_at_address(
    _: This,
    address: u64,
    desc: *const ResourceDesc,
    layout: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if address == 0 {
        return E_INVALIDARG;
    }
    tracing::debug!(
        address = format_args!("{address:#x}"),
        dimension = desc.dimension,
        width = desc.width,
        layout,
        "resource at an address"
    );
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    hand_out_resource(
        desc,
        DEFAULT,
        0,
        Backing::Address(address as *mut u8),
        COMMON,
        clear,
        iid,
        out,
    )
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
///
/// In shards by address, each under a lock of its own
/// (`VICTORY_PLACED_SHARDS`, on; `0`: all in the first, one lock as before):
/// every view of a placed texture a translating thread had not asked about
/// before (`texture_at`'s own memory of them is per thread) went by that one
/// lock, and the resource of a texture seen for the first time is made under
/// it: in an area being driven into, waiting there was a fortieth of the
/// translating threads' wall time (profile of play-20261127-152416, the
/// spike of 21:28:49-54). All the descriptions at one address are in one
/// shard.
#[cfg(windows)]
static PLACED_TEXTURES: [std::sync::Mutex<std::collections::BTreeMap<(u64, [u32; 14]), usize>>; PLACED_SHARDS] =
    [const { std::sync::Mutex::new(std::collections::BTreeMap::new()) }; PLACED_SHARDS];

#[cfg(windows)]
const PLACED_SHARDS: usize = 32;

/// The shard of [`PLACED_TEXTURES`] (and of [`PLACED_RAW`]) for `address`.
#[cfg(windows)]
fn placed_shard(address: u64) -> usize {
    if crate::toggled!("VICTORY_PLACED_SHARDS") {
        (address.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - PLACED_SHARDS.trailing_zeros())) as usize
    } else {
        0
    }
}

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`]. In shards as
/// [`PLACED_TEXTURES`].
#[cfg(windows)]
static PLACED_RAW: [std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>>; PLACED_SHARDS] =
    [const { std::sync::Mutex::new(std::collections::BTreeSet::new()) }; PLACED_SHARDS];

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(windows)]
static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`].
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Width, height and format of texture `this` (`None` for a buffer), for
/// `crate::texback`'s kinds.
#[cfg(windows)]
pub(crate) fn texture_kind(this: This) -> Option<(u64, u32, u32)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    (r.desc.dimension == TEXTURE_2D && r.desc.sample_count <= 1)
        .then_some((r.desc.width, r.desc.height, r.desc.format))
}

/// Whether `this` is a single-mip, single-slice, single-sample 2D RGBA8/BGRA8
/// render target explicitly created with a linear layout
/// (`D3D12_TEXTURE_LAYOUT_ROW_MAJOR = 1` or Xbox `Swizzle::LINEAR = 0x100`)
/// outside write-combined GPU-only pools. Phone photo/selfie and script
/// screenshot capture targets have this shape so CPU code can read pixels back,
/// whereas per-frame GPU-only linear render targets live in write-combined
/// pools or use non-RGBA8 formats.
#[cfg(windows)]
pub(crate) fn is_linear_2d_capture_rt(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    const TEXTURE_2D: u32 = 3;
    const ALLOW_RENDER_TARGET: u32 = 1;
    const R8G8B8A8_UNORM: u32 = 28;
    const R8G8B8A8_UNORM_SRGB: u32 = 29;
    const B8G8R8A8_UNORM: u32 = 87;
    const B8G8R8A8_UNORM_SRGB: u32 = 91;
    if r.desc.dimension != TEXTURE_2D
        || r.desc.sample_count > 1
        || r.desc.mip_levels != 1
        || r.desc.depth_or_array_size != 1
        || r.desc.flags & ALLOW_RENDER_TARGET == 0
        || !matches!(r.desc.layout, 1 | 0x100)
        || !matches!(
            r.desc.format,
            R8G8B8A8_UNORM | R8G8B8A8_UNORM_SRGB | B8G8R8A8_UNORM | B8G8R8A8_UNORM_SRGB
        )
    {
        return false;
    }
    let at = r.data() as usize;
    at != 0 && !crate::watch::write_combined(at, at.saturating_add(1))
}

/// Looks up a live render/depth/UAV target placed at `address` that already has
/// a host GPU texture materialized, returning `(this, host_copy, layout, is_rt)`
/// while holding `TARGETS_AT` so the resource cannot be dropped concurrently.
/// Used by `CopyMemoryToMemoryX` when the title copies a GPU-rendered texture
/// into a CPU staging buffer (e.g. phone photo/selfie readback).
#[cfg(windows)]
pub(crate) fn target_copy_at(
    address: u64,
) -> Option<(This, std::sync::Arc<HostTexture>, victory_formats::texture::Layout, bool)> {
    if address == 0 {
        return None;
    }
    let targets = TARGETS_AT.lock().unwrap_or_else(|e| e.into_inner());
    let this = *targets.get(&address)? as This;
    let r = resource(this);
    let copy = r.host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?.0.clone();
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    const ALLOW_RENDER_TARGET: u32 = 1;
    let is_rt = r.desc.flags & ALLOW_RENDER_TARGET != 0;
    Some((this, copy, plane.layout.clone(), is_rt))
}

/// Texture `this`'s console layout (one plane), where it lies in title
/// memory and the bytes that layout takes, for `crate::texback`; `None` for
/// a buffer or a texture with planes.
#[cfg(windows)]
pub(crate) fn title_texture(this: This) -> Option<(victory_formats::texture::Layout, usize, usize)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let t = texture_layout(&r.desc)?;
    let [plane] = &t.planes[..] else {
        return None;
    };
    Some((plane.layout.clone(), r.data() as usize, t.size as usize))
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
#[cfg(windows)]
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// The resource [`texture_at`] made for a texture placed at `address` with
/// the description `desc`, if it has made one: never made here (for the
/// frame listing, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_at_made(address: u64, desc: &[u32; 14]) -> Option<This> {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    let map = PLACED_TEXTURES[placed_shard(address)].lock().unwrap_or_else(|e| e.into_inner());
    let found = map.get(&(address, key)).or_else(|| map.get(&(address, *desc)))?;
    Some(*found as This)
}

/// Whether a copy into a title texture also goes into the textures of the
/// views placed over it before (`VICTORY_PLACED_COPIED=1`; off by default).
#[cfg(windows)]
pub(crate) fn placed_copied() -> bool {
    #[cfg(test)]
    match PLACED_COPIED_IN_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLACED_COPIED"))
}

/// A test's choice for [`placed_copied`]: 0 the switch, 1 off, 2 on.
#[cfg(all(windows, test))]
pub(crate) static PLACED_COPIED_IN_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The levels of a view's texture with description words `view` if it is
/// laid out as the texture with words `written` at the same address, so
/// that a copy into a level of that one is a copy into the same level of
/// this one: the same dimension, width, height and layers, elements or
/// blocks of the same size, and no more levels. `None` if not.
#[cfg(any(windows, test))]
fn twin_levels(view: &[u32; 14], written: &[u32; 14]) -> Option<u32> {
    let block = |f: u32| element(pc_format(f));
    let levels = view[7] >> 16;
    (view[0] == written[0]
        && (view[4], view[5], view[6]) == (written[4], written[5], written[6])
        && view[7] & 0xFFFF == written[7] & 0xFFFF
        && (1..=written[7] >> 16).contains(&levels)
        && block(view[8]).is_some()
        && block(view[8]) == block(written[8]))
    .then_some(levels)
}

/// The textures [`texture_at`] made for views placed where title texture
/// `this` lies, laid out alike ([`twin_levels`]), each with its levels:
/// what a copy into `this` is made into as well ([`placed_copied`]; none
/// without the switch).
#[cfg(windows)]
pub(crate) fn placed_twins(this: This) -> Vec<(This, u32)> {
    if this.is_null() || !placed_copied() {
        return Vec::new();
    }
    let Some((at, d)) = texture_memory(this) else {
        return Vec::new();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&d).cast::<[u32; 14]>().read_unaligned() };
    let address = at as u64;
    let map = PLACED_TEXTURES[placed_shard(address)].lock().unwrap_or_else(|e| e.into_inner());
    map.range((address, [0; 14])..=(address, [u32::MAX; 14]))
        .filter(|&(_, &r)| r != this as usize)
        .filter_map(|((_, k), &r)| twin_levels(k, &words).map(|levels| (r as This, levels)))
        .collect()
}

/// From which level on the title texture's host copy was filled, and from
/// which bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn texture_held(resource: This) -> Option<(u32, crate::texture::Digest)> {
    *made_copy(resource)?.holds.lock().unwrap_or_else(|e| e.into_inner())
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
#[cfg(windows)]
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Asked by this thread before: the resource is kept for the run, so the
    // answer stays. Every table entry of a placed texture a draw reads comes
    // here, from every translating thread, through the one lock of the map
    // and the one of the filler's (`VICTORY_PLACED_QUICK`, on; `0`: always
    // through them): 2 % of their time in a profile while driving, most of
    // it waiting for each other.
    type Asked = Option<(u64, [u32; 14], usize)>;
    thread_local! {
        static ASKED: std::cell::RefCell<Vec<Asked>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    const ASKED_MOST: usize = 512;
    let quick = crate::toggled!("VICTORY_PLACED_QUICK");
    let at = {
        let mut h = address.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for w in desc {
            h = (h ^ u64::from(*w)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        (h >> 32) as usize % ASKED_MOST
    };
    if quick
        && let Some(found) = ASKED.with(|a| a.borrow().get(at).copied().flatten().filter(|e| e.0 == address && e.1 == *desc))
    {
        return Some(found.2 as This);
    }
    let found = texture_at_locked(address, desc)?;
    if quick {
        ASKED.with(|a| {
            let mut a = a.borrow_mut();
            if a.is_empty() {
                a.resize(ASKED_MOST, None);
            }
            a[at] = Some((address, *desc, found as usize));
        });
    }
    Some(found)
}

/// [`texture_at`] through the maps.
#[cfg(windows)]
fn texture_at_locked(address: u64, desc: &[u32; 14]) -> Option<This> {
    // Words 1 and 13 of the description are the filler of its layout
    // (after the dimension, and at the end): the title leaves there what
    // its stack held, and two views of one texture that differed only in
    // them each got a resource and a host copy of their own, on a card
    // that fills at world entry. They are not part of what a texture is.
    // `VICTORY_PLACED_FILLER=1`: kept in the key, as before.
    static KEPT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let raw = *desc;
    let mut key = *desc;
    if !*KEPT.get_or_init(|| std::env::var_os("VICTORY_PLACED_FILLER").is_some_and(|v| v == "1")) {
        key[1] = 0;
        key[13] = 0;
    }
    let desc = &key;
    let shard = placed_shard(address);
    let mut map = crate::list::thin::locked(&PLACED_TEXTURES[shard], crate::list::thin::Cost::Placed);
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`).
    if raw != key {
        let mut seen = PLACED_RAW[shard].lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    if let Some(&r) = map.get(&(address, *desc)) {
        return Some(r as This);
    }
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    if made != S_OK {
        return None;
    }
    map.insert((address, *desc), out as usize);
    crate::texture::placed_in_host_written(address, desc);
    resource(out)
        .host
        .placed
        .store(true, std::sync::atomic::Ordering::Relaxed);
    Some(out)
}

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        state,
        clear,
        iid,
        out,
    )
}

extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
extern "system" fn map(this: This, _sub: u32, _read: *const c_void, out: *mut *mut u8) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(resource(this).data()) };
    }
    S_OK
}
extern "system" fn unmap(_: This, _sub: u32, _written: *const c_void) {}
extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        let backing = match r.backing {
            Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
            Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
            Backing::Address(_) => "at a title address".into(),
        };
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(crate) fn test_buffer(width: u64) -> This {
    let heap = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 0,
        visible_nodes: 0,
    };
    let desc = ResourceDesc {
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
    };
    let mut out = std::ptr::null();
    let hr = create_committed(
        std::ptr::null(),
        &heap,
        0,
        &desc,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
    );
    assert_eq!(hr, S_OK);
    out
}

#[cfg(test)]
#[path = "resource_tests.rs"]
mod tests;

#[cfg(all(test, windows))]
mod partly_levels {
    use super::{first_whole_of, has_whole_of};

    /// A texture of five levels whose views read 85, 21, 5, 1 and 1 KiB from
    /// each level on (the two smallest share a block).
    fn bytes(level: u32) -> Option<u64> {
        [85u64 << 10, 21 << 10, 5 << 10, 1 << 10, 1 << 10]
            .get(level as usize)
            .copied()
    }

    #[test]
    fn a_partly_mapped_texture_begins_at_its_first_whole_level() {
        // All there: the view's own level.
        assert_eq!(first_whole_of(0, 5, 85 << 10, bytes), 0);
        // The largest level's memory has not arrived: from the next one.
        assert_eq!(first_whole_of(0, 5, 64 << 10, bytes), 1);
        assert_eq!(first_whole_of(0, 5, 21 << 10, bytes), 1);
        // Less still: the first level that fits.
        assert_eq!(first_whole_of(0, 5, 6 << 10, bytes), 2);
        assert_eq!(first_whole_of(0, 5, 512, bytes), 4);
        // A view that starts later is asked only about its own levels.
        assert_eq!(first_whole_of(1, 5, 21 << 10, bytes), 1);
        assert_eq!(first_whole_of(1, 5, 20 << 10, bytes), 2);
    }

    #[test]
    fn a_layout_that_does_not_tell_levels_apart_is_left_alone() {
        // The whole texture's bytes for every level, or one level.
        assert_eq!(first_whole_of(0, 5, 10 << 10, |_| Some(85 << 10)), 0);
        assert_eq!(first_whole_of(0, 1, 10 << 10, bytes), 0);
        assert_eq!(first_whole_of(0, 5, 10 << 10, |_| None), 0);
    }

    #[test]
    fn has_whole_level_requires_at_least_one_complete_mip() {
        // Full texture or coarse mips mapped: clampable.
        assert!(has_whole_of(0, 5, 85 << 10, bytes));
        assert!(has_whole_of(0, 5, 21 << 10, bytes));
        assert!(has_whole_of(0, 5, 1 << 10, bytes));
        // Even the coarsest mip (1 KiB) is incomplete: not clampable.
        assert!(!has_whole_of(0, 5, 512, bytes));
        // Single-mip or non-shrinking layout: only whole when fully mapped.
        assert!(!has_whole_of(0, 1, 10 << 10, bytes));
        assert!(!has_whole_of(0, 5, 10 << 10, |_| Some(85 << 10)));
        assert!(!has_whole_of(0, 5, 10 << 10, |_| None));
    }
}

#[cfg(all(test, windows))]
mod mip_drop_tests {
    use super::*;

    fn desc(width: u64, height: u32, mip_levels: u16) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width,
            height,
            depth_or_array_size: 1,
            mip_levels,
            format: 98,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0,
        }
    }

    #[test]
    fn the_drop_keeps_at_least_two_levels() {
        let d = desc(2048, 2048, 12);
        assert_eq!(mip_drop_level(&d, 1), 1);
        assert_eq!(mip_drop_level(&d, 2), 2);
        // Fewer levels than the drop asks for: the smallest two are kept.
        assert_eq!(mip_drop_level(&desc(64, 64, 6), 9), 4);
        assert_eq!(mip_drop_level(&desc(64, 64, 1), 3), 0);
    }

    #[test]
    fn small_textures_and_the_off_setting_drop_nothing() {
        let small = desc(512, 512, 10);
        assert_eq!(mip_drop_base_with(&small, 2, 1024), 0);
        let wide = desc(2048, 512, 10);
        assert_eq!(mip_drop_base_with(&wide, 2, 1024), 0);
        let big = desc(2048, 2048, 12);
        assert_eq!(mip_drop_base_with(&big, 0, 1024), 0);
    }
}
