//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute,
//! mesh or geometry shader as a PC DXIL container (SM 6.6) that host D3D12
//! accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added 2026-11-23): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch** (added 2026-11-23). The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Geometry programs** ([`HwStage::Gs`], `gs_6_6`; added 2026-11-27):
//!   the GS half of the console's merged ES+GS stage (the title's 195
//!   `GS_VoxelizeGeneric` programs). Triangles in, a triangle strip out on
//!   stream 0, the console's maximum vertex count and signatures. Its LDS
//!   reads of input vertices are input loads (`io::Geometry`), its LDS
//!   writes of output vertices fill an array of its own, and each
//!   `s_sendmsg` GS emit stores the next vertex of it as the outputs. The
//!   pipeline's vertex shader is the vertex container's hardware-VS
//!   program, which computes the outputs its ES program writes to LDS for
//!   the GS; user data and descriptors as above (root constants visible to
//!   the geometry stage).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

pub(crate) use victory_dxil::bitcode;
mod container;
#[cfg(all(test, windows))]
mod cube_array_tests;
#[cfg(all(test, windows))]
mod cube_lod_tests;
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(all(test, windows))]
mod intersect_tests;
#[cfg(all(test, windows))]
mod isa_tests;
#[cfg(test)]
mod gs_tests;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
mod lower;
mod own_bits;
#[cfg(all(test, windows))]
mod permlane_tests;
mod rect;
mod sampler;
mod shader;
mod threading;
#[cfg(windows)]
pub mod validator;
#[cfg(all(test, windows))]
mod rayquery_tests;
#[cfg(all(test, windows))]
mod size_tests;
#[cfg(all(test, windows))]
mod typed_half_tests;
#[cfg(all(test, windows))]
mod valu_tests;
#[cfg(all(test, windows))]
mod waterfall_tests;
mod water_tile_append;
#[cfg(all(test, windows))]
mod wave64_tests;
mod wave;
pub mod postfx;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use bitcode::census;
pub use lower::{PixelMask, with_pixel_mask};
pub use shader::{USER_PIXEL_MASK, quad_pixels, quad_place};

/// Output row used for SV_Position by the stage preceding a masked pixel shader.
pub fn position_row(dxil: &[u8]) -> Option<u32> {
    let c = Container::parse(dxil).ok()?;
    signature(c.part(FourCC::OSG1)?.data).ok()?.into_iter().find(|e| e.kind == 3)?.row
}

pub use sampler::StaticSampler;
pub use lower::{
    bvh_va_cache_on, hdr_clamp_on, heap_first_lane, host_amd, host_hw_bvh_active, host_hw_bvh_opcode,
    host_native_fp16, host_nvidia, host_settings, hw_bvh_switch, lds_bounds_on, legacy_mul_key,
    mesh_split_on, nan_scrub_key, nvidia_mode, parse_nvidia_mode, quad_guard_key, quad_guard_on,
    resolve_heap_first_lane, set_host_amd, set_host_hw_bvh, set_host_max_wave, set_host_native_fp16,
    set_host_nvidia, set_host_rdna, set_thread_max_wave,
};
pub use rect::rect_list_gs;
pub use shader::{
    AMD_EXT_SPACE, MEMORY_FAULTS, MEMORY_PAGES, MEMORY_READ_ONLY, ROOT_CBV_SPACE, SAMPLER_SPACE,
    SLOT_AMD_EXT, SLOT_FAULTS, SLOT_MEMORY, SLOT_MEMORY_VAS, SLOT_STRIDES, SLOT_STRIDES_BYTES,
    SLOT_STRIDES_COUNT, SLOT_TLAS_BASE, SLOT_TLAS_MAX, USER_DATA_SPACE, USER_DISPATCH_THREADS_X,
    USER_MEMORY_BASE, USER_MESH_SPLIT, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
    VIEW_ADDRESSES, VIEW_INTEGER, VIEW_SIGNED, VIEW_SIZES, VIEW_STRIDE_BITS, VIEW_UAV,
    constants_raw, raw_views, set_raw_views, set_view_heap_limit, size_from_table, view_heap_limit,
};

/// The 16-byte DXBC MD5 digest D3D12 checks over a container's bytes past the
/// 20-byte header (`bytes[20..]`).
pub fn container_digest(bytes: &[u8]) -> [u8; 16] {
    container::hash(bytes.get(20..).unwrap_or_default())
}

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `VICTORY_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`victory-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("VICTORY_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// Whether a pixel shader's helper lane reads its own value where the console reads the first
/// lane's (`lower.rs` `first_lane`); on unless `VICTORY_HELPER_OWN=0`. Part of the translation:
/// the shader cache keys on it.
pub fn helper_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELPER_OWN").is_none_or(|v| v != "0"))
}

/// Dark screen edges (`VICTORY_DARK_EDGES`): the title's own look is kept
/// unless the variable is `0`, `off`, `false` or `no`; then the PostFX
/// composite's screen gradient and the local-exposure grid's copy of it are
/// made multiplies by 1.0 before the program is lowered ([`postfx`]). Part of
/// the translation: the shader cache keys on it.
pub fn dark_edges_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !switch_off(std::env::var("VICTORY_DARK_EDGES").ok().as_deref()))
}

/// Whether a switch's value turns its feature off: `0`, `off`, `false` or
/// `no`, case and outer spaces ignored. Pure, for testing.
fn switch_off(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Which of a translated program's group barriers wait for the whole
/// group (`GroupMemoryBarrierWithGroupSync`); the others keep their memory
/// fence and lose the wait. A wait that some thread of the group never
/// reaches is undefined on the host, and NVIDIA's wait is for every
/// thread: the group stands until Windows resets the card. (The console's
/// barrier is the wave's, whatever lanes are live, and a wave that ended
/// is not waited for.) `VICTORY_GROUP_SYNC`:
/// - unset or `2`: every barrier waits, as before.
/// - `1`: the title's `s_barrier` waits only in a block every lane runs,
///   in a program no lane can be cut out of at the iteration limit.
/// - `0`: no barrier waits, neither the title's nor the ones the
///   translation adds (wave64 programs in two host waves exchange through
///   them, so such programs compute wrong values). For one run that tells
///   whether a barrier is what stops the card: with it no run can stand in
///   a barrier.
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn group_sync() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_GROUP_SYNC").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt`], for its thread only.
    pub(crate) static TEST_HW_RT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HW_RT=1` (off by default; being measured): hardware ray tracing.
/// The console's traversal loops of the title's ray-tracing compute programs
/// (`image_bvh64_intersect_ray`, `image_bvh_intersect_ray` pairs) are lifted
/// to DXR 1.1 `RayQuery` where every value they leave behind is accounted for
/// (`rayquery.rs`); a loop that is not keeps the software traversal
/// (`intersect.rs`), which then always misses: the
/// hardware path's structures are the host's, and the console-format ones a
/// software walk would read are not kept up. The host binds the top-level
/// structures of the lifted queries at [`SLOT_TLAS_BASE`]..=[`SLOT_TLAS_MAX`]
/// ([`HostShader::ray_queries`]). Part of the translation: the shader cache
/// keys on it. With the switch off nothing of this runs and the translation
/// is what it was. (After VIctory-NVIDIA PR #3706.)
pub fn hw_rt() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_HW_RT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "standby"))
    })
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`hw_rt_lift`], for its thread only.
    pub(crate) static TEST_HW_RT_LIFT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HW_RT_LIFT=0` (diagnostic; unset or any other value: the loops
/// are lifted): with [`hw_rt`], no traversal loop is lifted to `RayQuery`,
/// so every ray takes the software walk's forced miss, while the host keeps
/// everything else of the hardware path. It tells a device removal in the
/// structure building from one in the lifted traversal. The loops are still
/// found and counted (`lifted 0 of N`, reason `VICTORY_HW_RT_LIFT=0`). Part
/// of the translation: the shader cache keys on it.
pub fn hw_rt_lift() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HW_RT_LIFT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("VICTORY_HW_RT_LIFT").is_some_and(|v| v == "0"))
}

#[cfg(test)]
thread_local! {
    /// A test's forced node-test miss ([`rt_miss`]), for its thread only.
    pub(crate) static TEST_RT_MISS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the ray-tracing node test answers "nothing hit" for every node
/// without [`hw_rt`]: never in a run (this tree has no switch for it), only
/// in a test that asks for that form (`TEST_RT_MISS`), the reference the
/// ray-query tests compare a loop left unlifted with.
pub(crate) fn rt_miss() -> bool {
    #[cfg(test)]
    if TEST_RT_MISS.get() {
        return true;
    }
    false
}

/// What became of a compute program's ray queries with [`hw_rt`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RayQueries {
    /// Root `RaytracingAccelerationStructure` SRVs of the lifted queries:
    /// `(tlas_root_slot, table_root_slot, table_dword)`, `tlas_root_slot` in
    /// `SLOT_TLAS_BASE..=SLOT_TLAS_MAX` (also in `root_srvs`). The host binds
    /// there the host structure of the console structure whose address is in
    /// the buffer descriptor at dword `table_dword` of the table of root
    /// parameter `table_root_slot`.
    pub tlas_srvs: Vec<(u8, u8, u32)>,
    /// Traversal loops found: per-lane (`image_bvh64_intersect_ray`), and
    /// wave-shared pairs (`image_bvh_intersect_ray`).
    pub found: [u16; 2],
    /// Of those, lifted to `RayQuery` (the others keep the software walk).
    pub lifted: [u16; 2],
    /// Why the first loop not lifted was not (short).
    pub why: Option<String>,
}

impl RayQueries {
    /// Traversal loops found.
    pub fn found(&self) -> u32 {
        u32::from(self.found[0]) + u32::from(self.found[1])
    }

    /// Of those, lifted.
    pub fn lifted(&self) -> u32 {
        u32::from(self.lifted[0]) + u32::from(self.lifted[1])
    }
}

/// Whether buffer atomics of the ray-tracing structure builder stand between
/// two fences (`VICTORY_BVH_FENCES=0`: they do not). Part of the
/// translation: the shader cache keys on it.
pub fn builder_fences() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_FENCES").is_none_or(|v| v != "0"))
}

/// Whether the structure builder's accesses through its root views stay near
/// them, and a size in a structure's header that cannot be one counts as none
/// (`VICTORY_BVH_BOUNDS=0`: neither). Part of the translation: the shader
/// cache keys on it.
pub fn builder_bounds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_BOUNDS").is_none_or(|v| v != "0"))
}

/// Whether the ray-tracing node test reads the second half of a 128-byte box
/// node through the first half's copy of title memory when both lie in one
/// 64 KiB page (all but nodes that start in a page's last 64 bytes), instead
/// of looking at the directory and taking a copy's view again
/// (`VICTORY_BVH_PAGE_REUSE=0`: always looked at again, as before). The
/// same bytes either way. Part of the translation: the shader cache keys on
/// it when it is set.
pub fn bvh_page_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_PAGE_REUSE").is_none_or(|v| v != "0"))
}

/// The f32 denormal mode a translation declares (DXIL's `fp32-denorm-mode`
/// on the entry), `VICTORY_F32_DENORM`: unset, none (DXIL's "any": the
/// driver picks, as before); `ftz` flushes them, as the console does (every
/// program the title made starts with MODE 0xC0: f32 denormals flushed on
/// input and output, f16 and f64 ones kept, whatever the HLSL compiler's
/// `-denorm` said: checked with its compiler, GDK 2610); `preserve` keeps
/// them. Part of the translation: the shader cache keys on it.
pub(crate) fn f32_denorm() -> Option<&'static str> {
    static MODE: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_F32_DENORM").ok().as_deref().map(str::trim) {
        Some("ftz") => Some("ftz"),
        Some("preserve") => Some("preserve"),
        _ => None,
    })
}

std::thread_local! {
    static ZERO_MIP_LOADS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A diagnostic: while `f` translates, every `image_load_mip` gives zeros
/// (`victory-gpu`'s `VICTORY_ZERO_MIP_LOADS` names the programs). The
/// title's culling programs read their depth pyramid so; zeros there (the
/// far plane with reversed depth) say nothing is in front of anything.
pub fn with_zero_mip_loads<T>(f: impl FnOnce() -> T) -> T {
    ZERO_MIP_LOADS.set(true);
    let out = f();
    ZERO_MIP_LOADS.set(false);
    out
}

fn zero_mip_loads() -> bool {
    ZERO_MIP_LOADS.get()
}

std::thread_local! {
    /// ([`with_store_floor`]) The byte of its table the view's descriptor is
    /// loaded from, and the floor.
    static STORE_FLOOR: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
    /// The stores given the check since [`with_store_floor`] began.
    static STORE_FLOOR_SITES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// While `f` translates, the program's raw stores and atomic operations
/// through one view are bounded from below: the view whose descriptor the
/// program loads from byte `table_byte` of a table, at bytes of the view
/// from `floor` on. A thread whose byte lies below the floor skips the
/// operation as a thread that is switched off does (the check joins the
/// operation's lane guard; an atomic then gives what its register held).
/// Loads are as they were, and so is every other view.
///
/// It is for a program that writes through a view far wider than what it
/// means to write, at addresses it computes, where a wrong address does
/// harm. `victory-gpu` names the title's batch culling programs
/// (`VICTORY_CULL_FLOOR_MB`, `shader_cache::CULLS`): their view is the
/// title's whole heap, and adds of theirs that stray to its first bytes
/// change the title's descriptor records and the pointers of its list
/// nodes, which the title then crashes on. With the heap in place on the
/// card nothing but the program itself can keep such a write out.
///
/// The view is told by where its descriptor is loaded from, as a program
/// has no other name for it. Only an operation whose byte address is in
/// hand gets the check (no index, or an index in bytes); one indexed in
/// elements is left alone and not counted.
///
/// Also gives how many stores got the check (over every try of the
/// translation, where it is tried more than once), so that the caller can
/// tell when none did.
pub fn with_store_floor<T>(table_byte: u32, floor: u32, f: impl FnOnce() -> T) -> (T, u32) {
    STORE_FLOOR.set(Some((table_byte, floor)));
    STORE_FLOOR_SITES.set(0);
    let out = f();
    STORE_FLOOR.set(None);
    (out, STORE_FLOOR_SITES.get())
}

fn store_floor() -> Option<(u32, u32)> {
    STORE_FLOOR.get()
}

fn store_floor_given() {
    STORE_FLOOR_SITES.set(STORE_FLOOR_SITES.get() + 1);
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `VICTORY_SHADER_OPT`:
/// - unset: every pass but the last one below (63).
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///   64 the dwords of one console load read by one call for every four
///   (not on unless asked: `127` is every pass with it),
///   128 reuse identical raw SRV loads across dominated blocks within an
///   unbroken memory region (`191` adds it to the defaults).
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("VICTORY_SHADER_OPT").ok().as_deref()))
}

/// On a host whose shaders run on the console's own kind of hardware (AMD
/// RDNA, [`set_host_rdna`]): which of the console's float instructions are
/// written as the one host operation the driver makes the same instruction
/// of, instead of spelled out in operations every host agrees on.
/// `VICTORY_RDNA_FLOAT`: a set of [`rdna`]'s bits (decimal or `0x` hex); all
/// of them when it is unset, `0` none. Nothing on other hosts.
///
/// Measured on an RX 7900 XTX (a frame of the yard, replayed turn by turn with
/// and without): the title's dispatches and draws 18.4 -> 17.6 ms, 0.4 of it
/// without [`rdna::LEGACY`]. Tried and worth nothing there: `v_mad_f32` as one
/// multiply-add, a fast reciprocal, scalar buffer loads of four dwords at once,
/// a wave size for every compute program (32, 64, the console's).
///
/// Part of the translation: the shader cache keys on it ([`host_settings`]).
pub fn rdna_float() -> u32 {
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        let value = std::env::var("VICTORY_RDNA_FLOAT").ok();
        parse_set(value.as_deref(), rdna::ALL, rdna::ALL)
    })
}

/// The bits of [`rdna_float`] (and of [`host_float`]).
pub mod rdna {
    /// `v_max_f32` and the like: the host's FMax and FMin, without the code
    /// that orders -0 below +0.
    pub const MAX_MIN: u32 = 1;
    /// `v_mul_legacy_f32` and the like (0 times anything is 0): a plain product
    /// where no factor can be an infinity or no number where the other is 0,
    /// and one comparison where it can. A zero may have the other sign.
    pub const LEGACY: u32 = 2;
    /// `v_med3_f32` of a value between two ordered constants: a minimum of a
    /// maximum.
    pub const MED3: u32 = 4;
    /// `v_fract_f32`: the host's Frc as it is.
    pub const FRACT: u32 = 8;
    /// With [`LEGACY`]: the product is +0 exactly where a factor is 0, asked
    /// of the factors, so a product of two numbers that are not 0 keeps the
    /// -0 it may round to, as on the console (NVIDIA's forms,
    /// [`super::host_float`]). Not one of [`ALL`].
    pub const ZERO_SIGN: u32 = 16;
    pub const ALL: u32 = 15;
}

/// On an NVIDIA host ([`set_host_nvidia`]), and only when `VICTORY_HOST_FLOAT`
/// asks: which of [`rdna`]'s forms are written there too, each kept only where
/// it gives the console's result to the bit on the card. The legacy product
/// then asks its factors whether one is 0 even where they are finite
/// ([`rdna::ZERO_SIGN`]), so its zeros are the hardware's. Never
/// [`rdna::FRACT`] (hosts whose Frc gives 1.0).
///
/// From Lesloo/longroad 630bdb4 (`LONGROAD_HOST_FLOAT`, off; GPL-3.0), itself
/// from HUAXIANs/VIctory-RTX 7ef45ba4 (`DARNER_HOST_FLOAT`, on Darner). Measured
/// there: on an RTX 4070 SUPER the title's pipelines 50.7 -> 40.3 and
/// 44.4 -> 36.5 ms in two of four replays; on an RTX 5080, 4K DLSS Quality with
/// ray tracing, 23.5 -> 26.2 fps, 1% low 8.7 -> 10.3, the same picture, and the
/// bit test 0 of 2,925 cases different.
///
/// Off unless set (unset or `0`: the spelled-out forms, as before): it changes
/// every translation, and its gains were measured on other cards and another
/// build. `1`: all of [`HOST_FLOAT_ALL`]; any other number (decimal or `0x`
/// hex): those of its bits. Part of the translation: the shader cache keys on
/// it ([`host_settings`]).
pub fn host_float() -> u32 {
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| parse_host_float(std::env::var("VICTORY_HOST_FLOAT").ok().as_deref()))
}

/// Every form [`host_float`] may write on an NVIDIA card.
pub const HOST_FLOAT_ALL: u32 = rdna::MAX_MIN | rdna::LEGACY | rdna::MED3 | rdna::ZERO_SIGN;

/// `VICTORY_HOST_FLOAT`'s value ([`host_float`]): unset, empty or `0` =>
/// none; `1` => all of [`HOST_FLOAT_ALL`]; otherwise those of its bits. Pure,
/// for testing.
fn parse_host_float(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        None | Some("") => 0,
        Some("1") => HOST_FLOAT_ALL,
        other => parse_set(other, 0, HOST_FLOAT_ALL),
    }
}

/// A switch's set of bits; `unset` when it is unset or unreadable. Pure, for
/// testing.
fn parse_set(value: Option<&str>, unset: u32, all: u32) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(unset, |n| n & all)
}

/// Per-instruction LLVM 3.7 fast-math flags for general floating-point ALU
/// (`VICTORY_FAST_MATH`: `0` / unset = off; `1` or `2` = `nsz | arcp` (`0x18`,
/// turns `v_rcp_f32` into 1-inst hardware reciprocal while strictly preserving
/// NaN/Inf — note LLVM 3.7 bit `0x01` `UnsafeAlgebra` implies full `fast`
/// including `nnan|ninf`, which broke volumetric raymarch loop exits in
/// `CS_Gather_Classified_0`, so it is restricted to opt-in `3`/`fast`);
/// `3` / `fast` = full `fast` (`0x1F`)).
/// Strict ops (`intersect`, `v_div_*`, `f16_nearest`, `legacy_mul` before
/// elision) always keep `flags = 0`.
pub fn fast_math() -> u8 {
    static FLAGS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *FLAGS.get_or_init(|| match std::env::var("VICTORY_FAST_MATH").ok().as_deref().map(str::trim) {
        Some("1") | Some("2") => 0x18,
        Some("3") | Some("fast") => 0x1F,
        _ => 0,
    })
}

/// Whether to emit SM 6.2 native 16-bit `half` DXIL operations for FP16 scalar
/// and packed (`v_pk_*_f16`) instructions (`VICTORY_NATIVE_FP16=1`), enabling
/// 2x FP16 throughput (`v_pk_fma_f16`) and halving FP16 VGPR pressure on GPUs
/// that report `Native16BitShaderOpsSupported`.
pub fn native_fp16() -> bool {
    #[cfg(test)]
    if let Some(on) = lower::TEST_NATIVE_FP16.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_FP16").is_some_and(|v| v == "1"))
        && lower::host_native_fp16()
}

/// Whether to allow Wave32 relaxation on wave64 compute shaders that never
/// cross 32-lane halves and use no cross-wave LDS (`VICTORY_WAVE32_RELAX=1`).
pub fn wave32_relax() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE32_RELAX").is_some_and(|v| v == "1"))
}

/// `VICTORY_SHADER_OPT`'s value; every pass when it is unset or
/// unreadable. Pure, for testing.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::DEFAULT, |n| n & bitcode::opt::ALL)
}

/// `VICTORY_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// With [`hw_rt`]: its ray queries (empty otherwise, and for programs
    /// without any).
    pub ray_queries: RayQueries,
}

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute, mesh or geometry program of a
/// console shader container.
///
/// A program refused because the first half of an interpolation is read as
/// data is translated once more with first halves evaluated as the pair
/// they start (`lower::with_first_half_pairs`), and only such a program:
/// with that on for every program, 8,551 pixel programs of the title that
/// already translated came out changed (an extra evaluation in each), for
/// the sake of 9 that did not translate.
///
/// A program refused at a lane mask with lanes elsewhere read as data is
/// translated once more with mask operations on numbers read as the
/// numbers they compute (`lower::with_mask_ops_on_numbers`), and only such
/// a program: with that on for every program, 69 compute programs that
/// already translated came out changed (`CS_RaytracingResolve`, ...).
///
/// A pixel program whose killed lanes, going on with their live quad
/// ([`structure`]), reach a lane test of a constant mask the lowering cannot
/// make is translated once more with them leaving at the kill, as before
/// (`structure::without_live_quads`): 13 of the title's programs.
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    match translate_retried(container) {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::CONSTANT_MASK => {
            #[cfg(feature = "profiling")]
            let _retry = victory_dxil::profile::span("retry.constant_mask");
            structure::without_live_quads(|| translate_retried(container))
        }
        other => other,
    }
}

fn translate_retried(container: &[u8]) -> Result<HostShader, ShaderError> {
    match translate_plain(container) {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::FIRST_HALF => {
            #[cfg(feature = "profiling")]
            let _retry = victory_dxil::profile::span("retry.first_half");
            lower::with_first_half_pairs(|| translate_plain(container))
        }
        Err(ShaderError::Unsupported { what, .. }) if what == lower::MASK_ELSEWHERE => {
            #[cfg(feature = "profiling")]
            let _retry = victory_dxil::profile::span("retry.mask_elsewhere");
            lower::with_mask_ops_on_numbers(|| translate_plain(container))
        }
        other => other,
    }
}

fn translate_plain(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .or(c.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let mut native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms | HwStage::Gs
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute, mesh or geometry program",
        })?;
    if lower::host_max_wave() == 32 && lower::nvidia_mode() && c.digest == water_tile_append::CONTAINER_ID {
        water_tile_append::rewrite(&mut native)?;
    }
    // Dark screen edges (`VICTORY_DARK_EDGES=0`): the composite's screen
    // gradient and the local-exposure grid's copy of it are made multiplies
    // by 1.0, before the program is lowered.
    postfx::apply(&mut native, container, !dark_edges_on());
    let p = crate::spill::build(&native)?;
    // Structurisation first: tracing per-lane descriptors needs it (its
    // failure is reported after the earlier stages').
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &native)?;
    let st = st?;
    emit(&c, &native, &p, &st, &io, &res)
}

/// [`emit`] with the same second tries as [`translate`] (first halves of
/// interpolations as pairs, mask operations on numbers), for tools that
/// run the stages themselves.
pub fn emit_with_retries(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    match emit(c, native, p, st, io, res) {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::FIRST_HALF => {
            lower::with_first_half_pairs(|| emit(c, native, p, st, io, res))
        }
        Err(ShaderError::Unsupported { what, .. }) if what == lower::MASK_ELSEWHERE => {
            lower::with_mask_ops_on_numbers(|| emit(c, native, p, st, io, res))
        }
        other => other,
    }
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    let original = emit_program(c, native, p, st, io, res);
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && lower::host_max_wave() == 32 {
        let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
        let report = |what: &str, r: &Result<(HostShader, Option<u32>), ShaderError>| {
            if why {
                match r {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY {what}: wave {wave:?}"),
                    Err(e) => eprintln!("WAVE64-RETRY {what}: {e}"),
                }
            }
        };
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs.
        let local_on = std::env::var_os("VICTORY_WAVE_LOCAL").is_none_or(|v| v != "0");
        // Where the wave operations are the allocation idiom
        // ([`lower::wave_local`]) that is exact. Other programs are taken
        // the same way last of all, each half-wave giving its own results
        // (approximate: a tile-wide result becomes two half-tile ones);
        // `VICTORY_WAVE_LOCAL=idiom` refuses those instead.
        let strict = std::env::var_os("VICTORY_WAVE_LOCAL").is_some_and(|v| v == "idiom");
        let idiom = |p: &ir::Program, st: &structure::Structured| match lower::wave_local(p, st) {
            Ok(()) => true,
            Err((offset, what)) => {
                if why {
                    eprintln!("WAVE64-RETRY local waves: not the allocation idiom at {offset:#x}: {what}");
                }
                false
            }
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        let form = |p: Option<ir::Program>| {
            p.and_then(|p| {
                let st = structure::structure(&p).ok()?;
                let io = io::raise(&p, native).ok()?;
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).ok()?;
                Some((p, st, io, res))
            })
        };
        let forms = [
            ("without early-outs", form(ir::without_early_outs(p))),
            ("without skips", form(ir::without_skips(p, false))),
        ];
        for (name, f) in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                report(name, &again);
                if done(&again) {
                    return again.map(|(shader, _)| shader);
                }
            }
        }
        // Off unless asked for (`VICTORY_WAVE_WIDE=1`), or for the verified
        // groups-of-64 wave64 kernels under `VICTORY_NVIDIA` (`wide_by_default`)
        // that NVIDIA otherwise refuses with `0x80070057` or lowers
        // approximately. Non-NVIDIA hosts keep `wide_on` strictly env-driven.
        let threads = match &native.io {
            crate::native::StageIo::Cs(cs) => cs.threads.iter().product::<u32>(),
            _ => 0,
        };
        let wide_option = std::env::var_os("VICTORY_WAVE_WIDE");
        let wide_on = match &wide_option {
            Some(v) => v == "1",
            None => lower::nvidia_mode() && wide_by_default(&c.digest, threads),
        };
        // Single-wave64 compute groups (`threads == 64`) on NVIDIA Wave32:
        // widening forward branches outside any divergent loop never puts a
        // barrier inside a divergent loop and keeps both 32-lane halves in
        // lockstep. Prevents critical 64-lane compute kernels such as
        // `CS_GenerateShaderBinOffsets` from falling back to approximate
        // local-wave lowering. Strictly gated under `VICTORY_NVIDIA` + Wave32.
        let safe_single_wave = safe_single_wave_for(
            lower::nvidia_mode(),
            lower::host_max_wave(),
            wide_option.is_some(),
            wide_on,
            std::env::var_os("VICTORY_SAFE_SINGLE_WAVE").is_some_and(|v| v == "0"),
            threads,
        );
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                // (`VICTORY_WAVE_DEEP_SKIPS=0` and `VICTORY_WAVE_WIDE=0` turn the two off.)
                let deep_on = std::env::var_os("VICTORY_WAVE_DEEP_SKIPS").is_none_or(|v| v != "0");
                let deep = if deep_on { form(ir::without_skips(p, true)) } else { None };
                if let Some((p, st, io, res)) = &deep {
                    let again = emit_program(c, native, p, st, io, res);
                    report("without skips, scalars followed", &again);
                    if done(&again) {
                        return again.map(|(shader, _)| shader);
                    }
                }
                // Still stopped where not every lane runs: the per-lane branches around
                // those places taken as the console takes them, by the whole wave at once
                // ([`widen`]), at two group barriers per such branch.
                if wide_on || safe_single_wave {
                    let bases = [
                        deep.as_ref().map(|f| &f.0),
                        forms[1].1.as_ref().map(|f| &f.0),
                        forms[0].1.as_ref().map(|f| &f.0),
                        Some(p),
                    ];
                    if let Some(base) = bases.into_iter().flatten().next() {
                        let mode = if wide_on { WidenMode::All } else { WidenMode::SafeSingleWave };
                        let again = widen(c, native, base, why, mode);
                        report("wave-wide branches", &again);
                        if done(&again) {
                            return again.map(|(shader, _)| shader);
                        }
                    }
                }
                if strict {
                    break;
                }
            }
            if !local_on || exact_only {
                continue;
            }
            for (name, f) in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    report(&format!("local waves ({}), {name}", if exact { "idiom" } else { "APPROXIMATE" }), &local);
                    if done(&local) {
                        return local.map(|(shader, _)| shader);
                    }
                }
            }
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                report(if exact { "local waves (idiom)" } else { "local waves (APPROXIMATE)" }, &local);
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
        }
        if local_on && !exact_only {
            // Last: every mask and lane read per host wave.
            if !strict {
                for (name, f) in &forms {
                    if let Some((p, st, io, res)) = f {
                        let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                        report(&format!("local waves (APPROXIMATE, any mask), {name}"), &local);
                        if done(&local) {
                            return local.map(|(shader, _)| shader);
                        }
                    }
                }
                let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                report("local waves (APPROXIMATE, any mask)", &local);
                if done(&local) {
                    return local.map(|(shader, _)| shader);
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs): right once the wave takes that skip together ([`widen`]; the
    // lowering has named the skipped blocks).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs
                && what == lower::LANE_MASK
                && std::env::var_os("VICTORY_WAVE_WIDE").is_none_or(|v| v != "0") =>
        {
            let again = widen(c, native, p, std::env::var_os("VICTORY_WAVE_WHY").is_some(), WidenMode::All);
            match again {
                Ok(_) => again,
                Err(_) => emit_program(c, native, p, st, io, res),
            }
        }
        other => other,
    };
    let original = original.map(|(shader, _)| shader);
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    emit_program(c, native, &p, &st, &io, &res).map(|(shader, _)| shader)
}

/// Verified groups-of-64 console wave64 compute kernels that lower cleanly
/// with wave-wide branches on 32-lane NVIDIA hosts (`VICTORY_NVIDIA`) instead
/// of being refused with `0x80070057` or degraded to approximate half-waves.
fn wide_by_default(digest: &[u8; 16], threads: u32) -> bool {
    const GROUPS_OF_64: [[u8; 16]; 17] = [
        [0x58, 0x1d, 0xab, 0x2c, 0xd8, 0xbc, 0xf2, 0x2e, 0x5c, 0x96, 0x4b, 0x98, 0xe9, 0x03, 0x48, 0xd1],
        [0x24, 0x31, 0xbb, 0xe7, 0xdc, 0x15, 0x4a, 0xd7, 0x59, 0xd2, 0x0b, 0xc9, 0x54, 0x82, 0x9c, 0x1c],
        [0x24, 0x12, 0x6c, 0x14, 0xdc, 0x76, 0x19, 0xb0, 0x82, 0xef, 0x57, 0x12, 0x96, 0x03, 0x88, 0x90],
        [0x70, 0x99, 0xa5, 0x7f, 0xde, 0xd1, 0x42, 0x61, 0x3b, 0x44, 0xf4, 0x10, 0x46, 0x3d, 0x6b, 0xe6],
        [0xf1, 0xf1, 0x61, 0xe4, 0x7e, 0xef, 0xa3, 0x64, 0x69, 0x18, 0x39, 0xfd, 0x72, 0x06, 0xcc, 0xf6],
        // Refused on RTX wave32 (`5e3dd99e0f067aee`, `ae0deeafe219c15c`,
        // `a10179ab7eda0dc3`, `57f1b81de55c2842`): groups of 64 with LDS read/write
        // in one lane-branch region.
        [0xb3, 0x0a, 0x8c, 0x4e, 0xe5, 0x8b, 0x40, 0x88, 0x85, 0x61, 0xd5, 0x2b, 0x15, 0xa8, 0x0a, 0xe2],
        [0x27, 0x7f, 0x65, 0x9e, 0x06, 0xf0, 0x2b, 0xa2, 0x68, 0x5a, 0xff, 0x1d, 0x0d, 0xf0, 0x3f, 0x5e],
        [0x4f, 0xa5, 0x83, 0x20, 0xd7, 0x61, 0xbf, 0x55, 0x81, 0x20, 0xf9, 0x2c, 0x19, 0xd3, 0x84, 0xaa],
        [0xe4, 0x91, 0x94, 0x2b, 0xdc, 0xb5, 0x01, 0x47, 0x3a, 0x9a, 0x4a, 0x00, 0xa0, 0xbd, 0x59, 0x33],
        // CS_CollisionRaytraced
        [0xd3, 0x2c, 0xbc, 0xbf, 0xff, 0x6a, 0x0c, 0x04, 0x80, 0xb5, 0x06, 0xd8, 0xf7, 0xd6, 0x58, 0xf9],
        // Tree instance culling (`55679a0547649d0b`, `89d08e561897d4e5`,
        // `7c9a6a83826cdfac`, `21f7ad7863620328`)
        [0xc0, 0xf4, 0xa2, 0x3c, 0xaa, 0xa3, 0xe2, 0x34, 0xdc, 0xac, 0x7c, 0x40, 0x4c, 0x57, 0x48, 0x57],
        [0x6a, 0xc0, 0x3a, 0x0d, 0xa9, 0xb6, 0x80, 0x0d, 0xac, 0x87, 0x42, 0x32, 0x9d, 0x4f, 0x84, 0x82],
        [0xcc, 0x6a, 0x32, 0x5b, 0xc3, 0x17, 0xec, 0x87, 0x16, 0xde, 0xe7, 0x3f, 0x03, 0xd0, 0x2d, 0xf8],
        [0xa2, 0xa8, 0x3b, 0x0c, 0x51, 0x01, 0xd1, 0xfe, 0x9e, 0xd2, 0x14, 0xd3, 0x3f, 0xb6, 0x76, 0xff],
        // CS_IrradianceCache_IntegrateIrradianceSH (`0a5d4f9047b3dce4`): avoids
        // approximate half-wave SH corruption on NVIDIA.
        [0xeb, 0x1c, 0x06, 0x2c, 0xf6, 0xb4, 0x91, 0xb7, 0xf4, 0xaf, 0xa6, 0x5b, 0xd8, 0x1f, 0x0e, 0x48],
        // RT structure builder (`28918b7150a7aad5`, `caa78b8ca62bc3d6`)
        [0xba, 0x30, 0x55, 0x38, 0xe2, 0x8d, 0x41, 0x4c, 0xaf, 0x39, 0xa5, 0x1a, 0x4b, 0xc2, 0xf3, 0x08],
        [0xd6, 0x35, 0x3b, 0xf6, 0xdf, 0x15, 0xff, 0x8e, 0xc4, 0xaa, 0xae, 0xc1, 0x0d, 0xbf, 0x39, 0x74],
    ];
    threads == 64 && GROUPS_OF_64.contains(digest)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WidenMode {
    All,
    SafeSingleWave,
}

fn safe_single_wave_for(
    nvidia: bool,
    host_max_wave: u32,
    wide_env_set: bool,
    wide_on: bool,
    disabled: bool,
    threads: u32,
) -> bool {
    nvidia && host_max_wave == 32 && !wide_env_set && !wide_on && !disabled && threads == 64
}

/// Checks whether widening `more` for exchanges in `needs` is deadlock-free for
/// a single-wave64 group (`threads == 64`):
/// 1. Every branch in `more` is strictly forward in RPO (never widens a loop latch).
/// 2. Every natural loop (defined by a back-edge `latch -> header` with
///    `rpo[header] <= rpo[latch]`) that contains any block in `needs` or `more`
///    is reducible and has ONLY strictly uniform exits and back-edges
///    (`Atom::Uniform` only, no `wave_any`, no `End`/`Indirect`).
fn safe_single_wave_widen(
    p: &ir::Program,
    st: &structure::Structured,
    rpo: &[usize],
    needs: &[usize],
    more: &[usize],
    why: bool,
) -> bool {
    let n = p.blocks.len();
    for &b in more {
        if matches!(
            p.blocks[b].exit,
            ir::Exit::Branch { taken, not_taken } if rpo[taken] <= rpo[b] || rpo[not_taken] <= rpo[b]
        ) {
            if why {
                eprintln!("WAVE64-WIDE stopped: back-edge branch B{b} in safe single-wave mode");
            }
            return false;
        }
    }

    let mut succ = vec![Vec::new(); n];
    let mut pred = vec![Vec::new(); n];
    let mut back_edges = Vec::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if rpo[b] == usize::MAX {
            continue;
        }
        match blk.exit {
            ir::Exit::Jump(t) => {
                succ[b].push(t);
                pred[t].push(b);
                if rpo[t] <= rpo[b] {
                    back_edges.push((b, t));
                }
            }
            ir::Exit::Branch { taken, not_taken } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
                pred[taken].push(b);
                pred[not_taken].push(b);
                if rpo[taken] <= rpo[b] {
                    back_edges.push((b, taken));
                }
                if rpo[not_taken] <= rpo[b] {
                    back_edges.push((b, not_taken));
                }
            }
            ir::Exit::End | ir::Exit::Indirect => {}
        }
    }

    if back_edges.is_empty() {
        return true;
    }

    let is_strictly_uniform = |u: usize| -> bool {
        match st.exits[u] {
            structure::LaneExit::Jump(_) => true,
            structure::LaneExit::Branch { when, .. } => {
                st.wave_any[u].is_none()
                    && st
                        .bools
                        .support(when)
                        .iter()
                        .all(|a| matches!(a, structure::Atom::Uniform(_)))
            }
            structure::LaneExit::End | structure::LaneExit::Indirect => false,
        }
    };

    let mut in_loop = vec![false; n];
    let mut stack = Vec::new();
    for &(latch, header) in &back_edges {
        in_loop.fill(false);
        in_loop[header] = true;
        stack.clear();
        if !in_loop[latch] {
            in_loop[latch] = true;
            stack.push(latch);
        }
        while let Some(v) = stack.pop() {
            for &pr in &pred[v] {
                if !in_loop[pr] {
                    in_loop[pr] = true;
                    stack.push(pr);
                }
            }
        }
        let touches = needs.iter().chain(more.iter()).any(|&b| in_loop[b]);
        if !touches {
            continue;
        }
        for u in 0..n {
            if !in_loop[u] {
                continue;
            }
            if u != header && pred[u].iter().any(|&pr| !in_loop[pr]) {
                if why {
                    eprintln!("WAVE64-WIDE stopped: irreducible loop H=B{header} entry at B{u}");
                }
                return false;
            }
            if matches!(st.exits[u], structure::LaneExit::End | structure::LaneExit::Indirect) {
                if why {
                    eprintln!("WAVE64-WIDE stopped: end/indirect inside loop H=B{header} at B{u}");
                }
                return false;
            }
            let exits_or_back = succ[u].iter().any(|&t| !in_loop[t] || rpo[t] <= rpo[u]);
            if exits_or_back && !is_strictly_uniform(u) {
                if why {
                    let nm = p.blocks[u].insts.last().map_or("?", |i| i.name());
                    eprintln!(
                        "WAVE64-WIDE stopped: non-uniform loop control at B{u}({nm}) in loop H=B{header}..B{latch}"
                    );
                }
                return false;
            }
        }
    }
    true
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    why: bool,
    mode: WidenMode,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && lower::host_max_wave() == 32) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        crate::native::StageIo::Cs(cs) => {
            if why {
                eprintln!("WAVE64-WIDE not tried: thread groups of {:?}", cs.threads);
            }
            return Err(NOT);
        }
        _ => return Err(NOT),
    }
    let rpo = (mode == WidenMode::SafeSingleWave).then(|| {
        let order = ir::reverse_postorder(&p.blocks);
        let mut idx = vec![usize::MAX; p.blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            idx[b] = i;
        }
        idx
    });
    let mut wide = std::collections::HashSet::new();
    loop {
        let st = structure::structure_wide(p, &wide)?;
        let io = io::raise(p, native)?;
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        lower::take_needs();
        let r = emit_program(c, native, p, &st, &io, &res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !stuck {
            if why {
                eprintln!("WAVE64-WIDE {} branches taken wave-wide", wide.len());
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around(&st, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            if why {
                eprintln!("WAVE64-WIDE stopped with {} branches wave-wide: a branch around it cannot be", wide.len());
            }
            return r;
        }
        if let Some(rpo) = &rpo
            && !safe_single_wave_widen(p, &st, rpo, &needs, &more, why)
        {
            return r;
        }
        wide.extend(more);
    }
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // (DexNom/VIctory 5f4c3df4.)
    if matches!(native.stage, HwStage::Vs | HwStage::Gs)
        && let Some(psv) = c.part(FourCC::PSV0)
    {
        vertex_output_interpolation(psv.data, &mut outputs)?;
    }
    if native.stage == HwStage::Gs {
        geometry_state(c, native)?;
        // A geometry shader's inputs carry the modes the vertex shader
        // declares its outputs with (`rect.rs`).
        for e in &mut inputs {
            e.interp = match (e.kind, e.comp) {
                (3, _) => 4,
                (0 | 6 | 7, 9) => 2,
                (0, _) => 1,
                _ => 0,
            };
        }
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    // The resource kinds the console compiler noted for the descriptor loads
    // (it notes some of them): what tells a cube array's 2D-array accesses.
    let view_kinds = c
        .part(FourCC::DXIL)
        .and_then(|d| crate::native::program_notes(d.data).ok())
        .and_then(|notes| notes.into_iter().find(|n| n.stage == native.stage))
        .map(|n| n.descriptor_loads.iter().map(|d| (d.at, d.kind)).collect())
        .unwrap_or_default();
    let l = lower::with_view_kinds(view_kinds, || {
        lower::lower(&lower::Parts {
            native,
            p,
            st,
            io,
            res,
            inputs,
            outputs,
            prims,
            mesh_stride,
        })
    })?;
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        ray_queries: RayQueries { tlas_srvs: l.tlas_srvs, ..l.ray_queries },
    };
    Ok((shader, wave_size))
}

/// Refuses a geometry program whose pipeline state the host stage cannot
/// declare as the console has it: the container's `PSV0` (geometry info:
/// input primitive, output topology, stream mask; then the maximum vertex
/// count) must say triangles in, triangle strips out on stream 0, and the
/// stage data ([`crate::native::GsIo`]) the same maximum, with one
/// invocation's output that many vertices.
fn geometry_state(c: &Container, native: &NativeProgram) -> Result<(), ShaderError> {
    use crate::dxbc::u32_at;
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let crate::native::StageIo::Gs(gs) = &native.io else {
        return Err(unsupported("a geometry program without its stage data"));
    };
    let psv = c
        .part(FourCC::PSV0)
        .map(|p| p.data)
        .ok_or(unsupported("a geometry program without PSV0"))?;
    // Size, then PSVRuntimeInfo0 (24 bytes) and Info1 (stage at 24, the
    // maximum vertex count a u16 at 26).
    let info = u32_at(psv, 0)? as usize;
    let at = |k: usize| u32_at(psv, 4 + k);
    if info < 28 || psv.len() < 4 + 28 {
        return Err(unsupported("a geometry program without its PSV0 geometry info"));
    }
    let (input, topology, streams) = (at(0)?, at(4)?, at(8)?);
    let stage = psv[4 + 24];
    let max = u32::from(u16::from_le_bytes([psv[4 + 26], psv[4 + 27]]));
    if stage != 2 {
        return Err(unsupported("a geometry program whose PSV0 is not a geometry stage's"));
    }
    if input != 3 {
        return Err(unsupported("a geometry program of other primitives than triangles"));
    }
    if topology != 5 || streams != 1 {
        return Err(unsupported("a geometry program that emits other than triangle strips on stream 0"));
    }
    if max == 0 || max != gs.max_vertices || gs.vertex_dwords == 0 || gs.primitive_dwords != max * gs.vertex_dwords {
        return Err(unsupported("geometry stage data that disagrees with PSV0"));
    }
    Ok(())
}

/// The title's vertex output interpolation lives in PSV0. A float packed
/// beside an integer can be explicitly constant, as can a float on its own.
/// OSG1 supplies the physical rows and columns used to match both tables.
fn vertex_output_interpolation(
    mut data: &[u8],
    outputs: &mut [container::SigElement],
) -> Result<(), ShaderError> {
    const TRUNCATED: ShaderError =
        ShaderError::Malformed("truncated vertex pipeline validation data");
    fn take<'a>(data: &mut &'a [u8], len: usize) -> Result<&'a [u8], ShaderError> {
        let (head, tail) = data.split_at_checked(len).ok_or(TRUNCATED)?;
        *data = tail;
        Ok(head)
    }
    fn size(data: &mut &[u8]) -> Result<usize, ShaderError> {
        Ok(u32::from_le_bytes(take(data, 4)?.try_into().unwrap()) as usize)
    }
    let info_size = size(&mut data)?;
    let info = take(&mut data, info_size)?;
    // PSVRuntimeInfo0 has no signature. PSVRuntimeInfo1 and later share
    // these stage and signature count fields (stage 1 vertex, 2 geometry).
    if info.len() < 36 || !matches!(info[24], 1 | 2) || info[29] == 0 {
        return Ok(());
    }
    let resources = size(&mut data)?;
    if resources != 0 {
        let stride = size(&mut data)?;
        take(&mut data, resources.checked_mul(stride).ok_or(TRUNCATED)?)?;
    }
    let strings = size(&mut data)?;
    take(&mut data, strings)?;
    let indices = size(&mut data)?;
    take(&mut data, indices.checked_mul(4).ok_or(TRUNCATED)?)?;
    let stride = size(&mut data)?;
    if stride < 16 {
        return Err(TRUNCATED);
    }
    let count = usize::from(info[28]) + usize::from(info[29]);
    let elements = take(&mut data, count.checked_mul(stride).ok_or(TRUNCATED)?)?;
    for record in elements.chunks_exact(stride).skip(usize::from(info[28])) {
        let packed = record[10];
        if packed & 0x40 == 0 {
            continue;
        }
        if record[13] > 7 {
            return Err(ShaderError::Malformed("invalid vertex output interpolation"));
        }
        let first = u32::from(record[9]);
        let rows = first..first + u32::from(record[8]);
        for output in outputs.iter_mut().filter(|e| {
            e.row.is_some_and(|r| rows.contains(&r))
                && e.col == ((packed >> 4) & 3)
                && e.cols == (packed & 15)
                && e.kind == record[11]
        }) {
            output.interp = record[13];
        }
    }
    Ok(())
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
