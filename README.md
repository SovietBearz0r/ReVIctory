<p align="center">
  <img src=".github/assets/hero.svg" alt="ReVIctory — Native Windows x64 Compatibility Layer" width="880" />
</p>

> **Legal notice & asset policy:** This repository contains **no copyrighted game
> files, proprietary code, encryption keys, assets, or DRM circumvention tools**.
> You must supply your own lawfully obtained copy of the title. ReVIctory is an
> independent compatibility project and is not affiliated with, endorsed by, or
> sponsored by any console manufacturer, game developer, or publisher. All
> trademarks belong to their respective owners.

- [Status](#status)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [The launcher](#the-launcher)
- [Script options](#script-options)
- [PlayStation controllers](#playstation-controllers)
- [The in-game overlay](#the-in-game-overlay)
- [Upscaling and frame generation (AMD FSR & NVIDIA DLSS)](#upscaling-and-frame-generation-amd-fsr--nvidia-dlss)
- [Streaming & graphics memory](#streaming--graphics-memory)
- [Ray tracing](#ray-tracing)
- [Logs, profiles, captures and troubleshooting](#logs-profiles-captures-and-troubleshooting)
- [How it works](#how-it-works)
- [Repacks and third-party distributions](#repacks-and-third-party-distributions)
- [Credits](#credits) · [License](#license)

---

## Status

<p align="center">
  <img src=".github/assets/status-amd.svg" alt="AMD Primary Target Status" width="880" />
</p>

<p align="center">
  <img src=".github/assets/status-nvidia.svg" alt="NVIDIA RTX Work in Progress Status" width="880" />
</p>

<p align="center">
  <img src=".github/assets/status-systems.svg" alt="Working Well and Known Issues" width="880" />
</p>

---

## Requirements

- **OS & CPU:** Windows 10 or Windows 11 (x64) with an **AVX2**-capable CPU.
  Builds from this tree target the **x86-64-v3** baseline (`-C target-cpu=x86-64-v3`
  in `.cargo/config.toml`, LARP #644): every shipping AVX2 CPU — Intel Haswell,
  AMD Excavator / Zen 1 and newer — is already x86-64-v3, so this does not raise
  the documented floor. The pre-flight check in `apps/victory/src/run.rs` still
  refuses to start without AVX2.
  - **Windows 10 users:** The in-box D3D12 runtime stops at Shader Model 6.5 and rejects
    directly indexed descriptor heaps. On startup, the launcher detects this automatically
    and offers a **one-click download and install** of the
    [D3D12 Agility SDK 1.621.0](https://www.nuget.org/packages/Microsoft.Direct3D.D3D12/1.621.0)
    into `D3D12\` next to `victory.exe` (`victory.exe` delay-loads `d3d12.dll` via
    `/DELAYLOAD:d3d12.dll` so Windows 10 uses the local SDK while Windows 11 keeps using
    the OS in-box runtime).
- **GPU:** Direct3D 12 with **Shader Model 6.6** and **Mesh Shaders**:
  - **AMD (Primary):** Radeon RX 9070 XT / RDNA 3 & 4 (16 GB recommended; built-in
    **8–12 GB VRAM tier scaling**, and GPUs with **≤ 8 GB VRAM automatically default
    to Series S** mode).
  - **NVIDIA (Work in Progress):** RTX 20+ (12 GB+ recommended; DLSS Super Resolution /
    DLAA requires RTX 20+, DLSS Frame Generation requires RTX 40+ for 2x or RTX 50+ for
    3x/4x Multi Frame Gen with Windows Hardware-Accelerated GPU Scheduling enabled).
- **System RAM:** 32 GB minimum (**64 GB recommended**; recent memory cuts reduced
  working set by ~10 GiB and private commit by ~7.5 GiB).
- **Windows Pagefile:** **32 GB+ recommended** to avoid commit-limit stutter spikes and
  out-of-memory crashes. The launcher inspects your active and configured pagefile
  (`REG_MULTI_SZ`, `REG_SZ`, and `REG_EXPAND_SZ`) and offers an automatic setup helper.
- **Build tools (if building from source):** [Rust](https://rustup.rs/) (version pinned
  in `rust-toolchain.toml`) and Visual Studio Build Tools (*Desktop development with C++*).
- **Title files:** Your own lawfully obtained copy of the title (no game files, keys, or
  assets are included or provided).

---

## Quick start

> **Before you start.** By using this project you confirm that you own or are lawfully
> authorised to use the copy of the title you point it at. This project does not help you
> obtain game files and does not support unlawfully obtained copies.

### Option A — Standalone Launcher (Recommended)

1. **Clone & configure:**

   ```powershell
   git clone https://github.com/ReTerryDavis/ReVIctory
   cd ReVIctory
   copy victory.example.toml victory.toml
   ```

   Set `[paths].game_dir` in `victory.toml` to your title folder (where the title's
   executable lives). All caches, logs, and saves are written outside the repo under
   `%LOCALAPPDATA%\revictory` by default.

2. **Build the release executable:**

   ```powershell
   cargo build --locked --release -p victory
   ```

   The release profile uses fat LTO with one codegen unit (LARP #644), so the final
   link takes several minutes; the `diag` build in Option B stays un-LTO'd and much
   faster to rebuild for day-to-day work and benchmarks.

3. **Launch `victory.exe`:** Drop `target\release\victory.exe` into your title folder
   and double-click it (no sidecar DLLs needed — AMD FidelityFX 2.4.0 and NVIDIA
   Streamline 2.14.1 are compressed inside the binary).
   - **Windows 10:** Accept the automatic Agility SDK 1.621.0 prompt if shown.
   - **Pagefile < 32 GB:** Click the Home pagefile banner if you want the launcher to
     configure a 32 GB+ pagefile for you.
4. **Warm the cache:** Click **WARM FIRST** on the **Play** hub (or **Translate Shaders**
   → **Warm Used** under **Settings → Game & Cache**). This pre-translates shaders into
   the packed cache and compiles used pipelines in persistent worker processes.
5. **Click PLAY:** GPU vendor (AMD/NVIDIA) and VRAM tier defaults are applied
   automatically.

### Option B — PowerShell Script (`diag` / CLI)

```powershell
cargo build --locked --profile diag -p victory --features diagnostics
.\scripts\play.ps1 -Shaders
.\scripts\play.ps1 -WarmAll
.\scripts\play.ps1 -Exe "C:\path\to\your\title.exe" -Log
```

Use `-Build release` to run the release build from `play.ps1`. Always run from a normal
non-administrator window so your GPU driver keeps its shader cache in the standard
location. Re-translate only when the shader translator version changes; re-warm after a
new build or GPU driver update.

**Tip:** Close GPU/RAM-heavy apps (many browser tabs, Discord hardware acceleration,
screen recorders) before playing, and ensure no previous `victory.exe` instance is still
running.

---

## The launcher

<p align="center">
  <img src=".github/assets/launcher-overview.svg" alt="ReVIctory Tactical Slate Launcher v0.5.0 Layout" width="880" />
</p>

Running `victory.exe` with no arguments opens the frameless **Tactical Slate** launcher
(`v0.5.0`), designed to match the in-game `F1`/`F3` overlay and kept strictly in sync
with `scripts\play.ps1` (enforced by unit tests). Navigate with `Q`/`E` (tabs), `Enter`
(launch), and `Esc` (return to Play or close).

- **Top command bar:** Displays `v0.5.0`, the 3 primary tabs (**Play**, **Settings**,
  **Profiles**), and a clickable **GPU selector pill** that auto-detects AMD vs NVIDIA,
  hides NVIDIA-only DLSS options on AMD, defaults **≤ 8 GB VRAM GPUs to Series S**, and
  switches `VICTORY_D3D12_ADAPTER` on multi-GPU systems.
- **Play (Hero Hub):** Full-bleed stage with a 4-column telemetry strip (**Active Save
  Profile** + quick manage, **Display & Upscaler** summary, **System Health** for pagefile
  & cache status, and an embedded progress bar with Cancel) above the **WARM FIRST / PLAY**
  action bar.
- **Settings (4-page left rail + inline contextual help + shared bottom launch dock):**
  - **Display & Output:** Output resolution presets (`720p` → `5K2K`, `16:10`, `21:9`,
    `32:9`, `Native`), Hor+ Ultrawide toggle, frame cap (`30`/`40`/`60`/Uncapped),
    borderless fullscreen, Series X / Series S profile, and a live 4-column **Active
    Output Summary** (`Output`, `Hor+ Patch`, `Render Target`, `Shader Cache`).
  - **Upscaling & Quality:** Upscaler tier (`Off`, `Native AA`, `Quality`, `Balanced`,
    `Performance`, `Ultra Performance`), engine (`FSR 4`, `FSR 3.1`, and `NVIDIA DLSS` on
    NVIDIA), frame generation (`FSR 4`, `FSR 3.1`, `DLSS FG 2x/3x/4x` on NVIDIA), ray
    tracing, and PC High quality preset — synced live with the in-game `F1` drawer.
  - **Engine & Memory:** Fast / Safe / Defaults presets, worker thread scaling, expandable
    advanced toggles (fast renderer, streaming limits, software page table, extra GPU
    optimizations, in-place memory `ID3D12Device13`, logging), live **Windows Pagefile**
    health card + UAC-assisted 32 GB+ configurator, and semicolon-separated `VICTORY_*`
    **Launch Overrides**.
  - **Game & Cache:** Executable picker with `BINARY VERIFIED` badge, Skip Intro and
    auto-prepare toggles, live **Translated Shaders** & **Used Pipelines** cards,
    **Translate Shaders**, **Warm Used**, **Warm All**, and **Open Logs Folder**.
- **Profiles:** Create, switch, rename, and delete isolated local save profiles (also
  switchable in-game via the Account Picker).
- **Standalone & zero-setup helpers:** Embeds zlib-compressed AMD FidelityFX 2.4.0 and
  NVIDIA Streamline 2.14.1 DLLs (BLAKE3-verified on extract) and automatically probes
  **Windows 10 D3D12 Agility SDK 1.621.0** on startup/launch with a one-click installer.

Shared settings persist in `%LOCALAPPDATA%\revictory\overlay.txt`, launcher preferences in
`%LOCALAPPDATA%\revictory\launcher.txt`, and inherited `VICTORY_*` variables are cleared
before launch to match `play.ps1`.

---

## Script options

`scripts\play.ps1` applies the recommended defaults (`-Fast`, `-Stream`, `-SoftPages`,
`-GpuOpt`, `-PcQuality`, auto `-Nvidia` on NVIDIA GPUs, and a 30 fps cap unless overridden
in the `F1` menu).

| Option | What it does |
|---|---|
| `-Exe <path>` | Path to the title's executable |
| `-Build diag\|release` | Choose `target\diag\victory.exe` (default) or `target\release\victory.exe` |
| `-Log` | Write detailed logs to `%LOCALAPPDATA%\revictory\logs\play-*.log` |
| `-Safe` | Disable newer fast-path optimizations (first thing to try when troubleshooting) |
| `-Fsr4K <preset>` | PC FSR upscaler (`native`, `quality`, `balanced`, `performance`, `ultra-performance`); defaults to `-FsrVersion 4` (auto-falls back to FSR 3.1) |
| `-Fsr3 <preset>` | Force AMD FSR 3.1 explicitly (same presets; works in both Series X and Series S) |
| `-FrameGen` | Enable AMD FSR frame generation alongside `-Fsr4K` / `-Fsr3` |
| `-Dlss <preset>` | NVIDIA DLSS Super Resolution / DLAA (`native`, `quality`, `balanced`, `performance`, `ultra-performance`) |
| `-DlssFrameGen` (`-DlssFgMult 2\|3\|4`) | NVIDIA DLSS Frame Generation + Reflex (2x RTX 40+, 3x/4x MFG RTX 50+) |
| `-DualSense` / `-DualShock` | Enable PS5 DualSense triggers, light bar & USB haptics (`-DualSense`) or DualShock 4 light bar (`-DualShock`) |
| `-Console series-x\|series-s` | Console model reported to the title (Series S caps output at 1920×1080 and supports PC FSR/FG) |
| `-Borderless` | Borderless fullscreen window |
| `-SkipIntro` | Skip only the 4K startup intro movie (keeps in-game cutscenes, TVs, and menus) |
| `-RayTracing` | Enable the title's ray-traced lighting, reflections, and GI |
| `-NoSoftPages` | Fallback to the legacy non-soft-page-table streaming path |
| `-NoFast`, `-NoStream`, `-NoGpuOpt`, `-NoPcQuality` | Disable individual optimization or quality presets |
| `-Nvidia`, `-NoNvidia` | Force NVIDIA Wave32 compatibility overrides on/off |
| `-Shaders`, `-Warm`, `-WarmAll` | Pre-translate shaders or warm pipelines instead of playing |
| `-Victory <path>` | Run a specific `victory.exe` binary with the same settings (A/B comparisons) |
| `-StreamLog` | Log every streaming request |
| `-More @{ NAME = 'value' }` | Pass extra `VICTORY_*` overrides cleanly (inherited env vars are cleared) |

Useful `-More` overrides:

| Setting | What it does |
|---|---|
| `VICTORY_FRAME_INTERVAL_MS = '0'` | Uncapped fps (`'16.667'` = 60 fps, `'25.000'` = 40 fps, `'33.333'` = 30 fps) |
| `VICTORY_OUTPUT = '2560x1440'` | Custom output resolution (or `'native'`; Series S caps at `1920x1080`) |
| `VICTORY_ULTRAWIDE = '1'` | Force the Hor+ ultrawide aspect-ratio patch (auto-enabled for non-16:9 outputs) |
| `VICTORY_THIN_SPLIT = '1'` | Opt-in parallel splitting of large command lists across translating threads (~40–50% faster thin translation) |
| `VICTORY_BCPACK_FAST_BC7 = '1'` | Opt-in BMI2/SSE2 packed BC7 texture decoder (fast on Zen 3+ / Intel Haswell+) |
| `VICTORY_APU_ASYNC = '0'` / `VICTORY_DSP_ASYNC = '0'` | Disable multi-threaded Opus decoding (`VICTORY_APU_THREADS`, default 4) or reverb convolution (`VICTORY_DSP_THREADS`, default 2) |
| `VICTORY_LOW_WINDOW_MB = '0'` | Disable the `< 4 GiB` reserved placeholder stretch for the 32-bit graphics heap |
| `VICTORY_TILE_HEAP_MB = '3977'` | Series X streaming heap size in MiB (1,024-6,236; the title asks for 6,236, Series S for 3,977) - less pinned RAM on 16 GB hosts |
| `VICTORY_HID_PADS = '0'` / `VICTORY_HID_GENERIC = '1'` | Disable raw HID pad polling / opt in to non-Sony generic HID gamepads |
| `VICTORY_OCCLUSION_FAR = '0'` / `VICTORY_SNAPSHOT_UAV_TABLES = '0'` | A/B toggles for the CPU occlusion far-depth stand-in and record-time UAV table snapshots |
| `VICTORY_COMING_WAITS = '0'` | Disable deferring texture uploads whose pages are actively written by DirectStorage |
| `VICTORY_AMBIENT = '0'` / `VICTORY_REFLECT_STANDIN = '0'` | Disable the no-RT indirect light or reflection stand-ins |
| `VICTORY_KBM_GTA = '1'` | PC keyboard + mouse controls on the stand-in pad (`F2`/`` ` `` toggles mouse look; `VICTORY_MOUSE_SENS`, `VICTORY_MOUSE_INVERT_Y`) |
| `VICTORY_D3D12_ADAPTER = 'NVIDIA'` | Select a GPU by index or name substring on multi-GPU systems |

---

## PlayStation controllers

A **DualSense**, **DualSense Edge**, or **DualShock 4** (USB or Bluetooth) works natively
without Steam Input or DS4Windows: Sony HID pads fill any slots XInput leaves empty, with
rumble (`VICTORY_HID_PADS = '0'` disables HID pad polling). Non-Sony HID gamepads can be
enabled with `VICTORY_HID_GENERIC = '1'` (`VICTORY_PAD_BUTTONS` remaps twelve HID button
numbers for A, B, X, Y, LB, RB, LT, RT, View, Menu, LS, RS).

`-DualSense` (`VICTORY_DUALSENSE = '1'`) adds the PS5 controller features:

- **Adaptive triggers:** Weapon resistance, feedback, vibration, and the R2 throttle notch
  in vehicles (USB and Bluetooth).
- **Light bar:** Dynamic light bar colours (USB and Bluetooth).
- **Haptics:** Routes the `PadHaptics` submix to the DualSense USB audio endpoint
  (*Speakers (DualSense Wireless Controller)*; USB required).
- **Rumble curve:** Splits single-strength rumble across the DualSense actuators.

`-DualShock` (`VICTORY_DUALSHOCK = '1'`) enables dynamic light bar colours on a DualShock 4.

| Setting | What it does |
|---|---|
| `VICTORY_HAPTICS_GAIN_DB = '8'` | Haptics gain in dB (default `8`) |
| `VICTORY_RUMBLE_GAIN = '2'` | Motor level multiplier for Sony HID pads (`0.5`–`8`, default `2`) |
| `VICTORY_DUALSENSE_RUMBLE = '0'` | Disable rumble output on Sony HID pads |
| `VICTORY_PAD_EFFECTS_LOG = '1'` / `VICTORY_HAPTICS_LOG = '1'` | Log pad effect events or the haptics audio stream |

Hooks byte-check the title before patching and stay off if a build does not match.

---

## The in-game overlay

- **`F3`** toggles the live telemetry HUD: FPS, frame time (avg / p90 / max), GPU busy,
  submit-thread prep time, **game process RAM (working set)**, VRAM usage vs Windows
  budget, late command lists, and active pipeline compilations.
- **`F1`** opens/closes the **Tactical Slate** menu (`Q`/`E` switch tabs, `Esc` closes).
  While open, game input is paused and the right-hand inspector describes the focused item.

| Tab | What is in it |
|---|---|
| **Performance** | Live FPS history, per-stage frame breakdown, command translators, CPU, GPU VRAM & process RAM, texture queue, pipelines, and caches |
| **Game Settings** | Upscaling (**Native AA** → **Ultra Performance**) & frame generation, **Vignette** and **Depth of Field** toggles, and the title's own quality knobs (Apply / Force apply / Revert / Restore all) |
| **Lighting** | No-RT indirect light stand-in, crease shading, and indoor reflections (`F6`/`F7` adjust light, `F8` toggles crease shading, `F9` resets) |
| **Runtime** | Live frame cap (30 / 40 / 60 / Uncapped), texture, pipeline, and overlay switches, plus active `VICTORY_*` variables |
| **Tools** | In-game **Save Account Picker**, log counters / VRAM breakdown dump, pipeline library save, and `VICTORY_RECORD` frame capture trigger |
| **Cheats** | Opt-in story-mode tools (enable under *Runtime → Overlay & Interface* or `VICTORY_CHEATS=1`), byte-checked before calling |

Settings persist in `%LOCALAPPDATA%\revictory\overlay.txt`.

---

## Upscaling and frame generation (AMD FSR & NVIDIA DLSS)

<p align="center">
  <img src=".github/assets/upscaling.svg" alt="Upscaling and Frame Generation Matrix" width="880" />
</p>

Both **AMD FidelityFX SDK 2.4.0** (FSR 4 / FSR 3.1) and **NVIDIA Streamline SDK 2.14.1**
(DLSS Super Resolution / DLAA + DLSS Frame Generation + Reflex) are bundled inside
`victory.exe` and extracted to `%LOCALAPPDATA%\revictory\` on first use (override with
`VICTORY_FIDELITYFX_DIR` / `VICTORY_STREAMLINE_DIR` or `victory.toml`).

```powershell
# AMD FSR 4 (default, falls back to FSR 3.1 if unsupported) + Frame Generation
.\scripts\play.ps1 -Exe <exe> -Log -Fsr4K quality -FrameGen

# Force AMD FSR 3.1 explicitly (also works with -Console series-s at 1080p)
.\scripts\play.ps1 -Exe <exe> -Log -Fsr3 quality -FrameGen

# NVIDIA DLSS / DLAA + DLSS Frame Generation (2x / 3x / 4x)
.\scripts\play.ps1 -Exe <exe> -Log -Dlss quality -DlssFrameGen -DlssFgMult 2
```

- **HUD-less frame generation (`VICTORY_FRAMEGEN_HUDLESS`, on by default):** Keeps text
  and the minimap out of interpolation. In **Series S** mode, the UI sits on a separate
  overlay plane, so both FidelityFX and DLSS frame generation use the base display plane
  directly as the HUD-less source.
- **Live changes (`F1`):** Frame generation on/off, FSR 3.1 ↔ 4, and frame cap apply
  immediately; changing upscaler profile (`native`..`ultra-performance` or `off`) takes
  effect on the next launch.
- **Pacing tip:** For smooth frame-gen pacing, cap the base frame rate at half your
  monitor's refresh rate (e.g. `VICTORY_FRAME_INTERVAL_MS = '16.667'` on 120 Hz).

---

## Streaming & graphics memory

<p align="center">
  <img src=".github/assets/memory-tiers.svg" alt="VRAM Residency Tiers and Memory Architecture" width="880" />
</p>

- **Software page table (default):** Tracks the title's 64 KiB page remaps in user space
  and maps pages lazily on touch instead of paying up to 2 ms per Windows virtual-memory
  call. DirectStorage requests are served oldest batch first, and `VICTORY_COMING_WAITS`
  (on by default) tracks in-flight and just-completed DirectStorage write spans so texture
  uploads never sample half-written pages. (`-NoSoftPages` keeps the legacy fallback path.)
- **32-bit graphics heap guard:** Reserves a zero-commit placeholder stretch below 4 GiB
  early at startup (`VICTORY_LOW_WINDOW_MB`, default 256 MiB) so the title's 32-bit
  graphics heap always fits even when drivers or overlays fragment low virtual memory.
- **VRAM tiers & residency policy:** Adapts residency targets to your GPU's VRAM tier
  (8–12 GB, 12–16 GB, >16 GB; GPUs with ≤ 8 GB auto-default to Series S), keeps ReBAR
  mapped windows 5% below the residency sweep line so live bindless textures aren't
  evicted, repacks half-empty blocks, and uses neutral stand-ins (never stale textures or
  zeroed occlusion images) while a surface loads.
- **Recent RAM cuts:** Reduced process working set by ~10 GiB and private commit by
  ~7.5 GiB via tighter backing pools, write-watched big-block allocation, and optional
  read-only page eviction.

---

## Ray tracing

- **`-RayTracing`** enables the title's own ray-traced lighting, reflections, and global
  illumination by rebuilding and traversing console acceleration structures in D3D12
  (currently ~15 fps on RX 9070 XT; ongoing optimization).
- **No-RT stand-in (default, `VICTORY_AMBIENT` / `VICTORY_REFLECT_STANDIN`):** Overhauled
  with stencil-based interior masking (`place_ext` / `gather_ext` / `bound_alpha_ext`),
  GBuffer normal-aware shading, fixed `ProbeRayMiss` lookup, and night light pop-in fixes
  so outdoor lighting stays untouched while dark interiors and glass reflections remain
  cleanly lit without ray tracing.

---

## Logs, profiles, captures and troubleshooting

| What | Where |
|---|---|
| Run logs (`-Log`) | `%LOCALAPPDATA%\revictory\logs\play-*.log` |
| Crash records & minidumps (`VICTORY_HANG_DUMP`, `VICTORY_DUMP=0\|full`) | `%LOCALAPPDATA%\revictory\data\<title id>\` |
| Overlay & launcher settings | `%LOCALAPPDATA%\revictory\overlay.txt` / `launcher.txt` |
| Shader & pipeline caches | `cache_dir` in `victory.toml` (default `%LOCALAPPDATA%\revictory\cache`) |

**Troubleshooting checklist:**

1. Try `-Safe` (or **Safe settings** in the launcher).
2. Try `-NoSoftPages`.
3. Delete `%LOCALAPPDATA%\revictory\overlay.txt` to clear saved menu overrides.
4. Clearing the shader cache is **not** needed — caches are versioned by translator &
   settings hash automatically.

**Diagnostics (`diag` build):**
- **Glitch markers:** `-Log -More @{ VICTORY_PANEL_LOG = '1'; VICTORY_LOG = 'warn,victory_gpu::perf=info' }`
  and press `F4` for a `PLAYER_MARK` (`SLOW_PRESENT` logs gaps ≥ 150 ms).
- **Frame captures:** Launch with `-More @{ VICTORY_RECORD = 'D:\victory-captures'; VICTORY_RECORD_FRAMES = '1' }`,
  trigger via `F1 → Tools` (or `New-Item D:\victory-captures\go`), then trace any pixel
  offline with `victory replay <folder> --pixel x,y`.
- **Single-frame recordings:** Press `F11` to start/stop (`%LOCALAPPDATA%\revictory\captures`).
- **Stack profiles:** `-More @{ VICTORY_PROFILE = '<from s>,<to s>,<ms>,<file>' }` (keep
  the matching `victory.pdb`).

---

## How it works

<p align="center">
  <img src=".github/assets/architecture.svg" alt="ReVIctory Architecture Pipeline" width="880" />
</p>

ReVIctory loads the title's executable directly into a Windows x64 process, answers its
console OS/runtime calls, and translates its graphics and shaders to native PC Direct3D 12:

- **`crates/victory-gpu`** — Console D3D12.X → PC D3D12 backend: multi-threaded thin
  command-list translation (with opt-in `VICTORY_THIN_SPLIT`), barrier coalescing,
  small-buffer `card_pool`, VRAM tier residency manager, FidelityFX/Streamline bridges,
  and the Tactical Slate `F1`/`F3` overlay.
- **`crates/victory-shader` + `crates/victory-dxil`** — Ahead-of-time RDNA 2 → DXIL
  compiler supporting native Wave64 (AMD) and Wave32 lowering (NVIDIA), native FP16
  chains, pure CBV CSE, packed shader caching, and a two-tier PSO library.
- **`crates/victory-recomp`** — Surgical x86-64 recompilation of 30+ hot title functions
  (descriptor table binding, vertex stream binding, constant ring allocation, and
  AVX2/AVX-512 spatial culling).
- **`crates/victory-loader`** — Byte-checked load-time patches: custom/ultrawide
  resolutions, UI scaling, ring sizing, frame-rate limiter, settings menu hooks, and
  DualSense/DualShock 4 adaptive triggers, light bar, and USB haptics.
- **`crates/victory-hle`** — Runtime services: software page table & `< 4 GiB` heap
  guard, DirectStorage, multi-threaded Opus & reverb DSP offload, XInput + native Sony
  HID controllers, offline Xbox Live, and isolated save profiles.
- **`crates/victory-replay`** — Offline frame capture replayer, divergence analyzer, and
  pass-editing diagnostics.
- **`apps/victory`** — Standalone CLI and frameless Win32 launcher with embedded
  FidelityFX/Streamline DLLs, Windows 10 Agility SDK installer, and pagefile helper.

---

## Repacks and third-party distributions

ReVIctory **does not** create, endorse, link to, or support repacks or third-party
bundles that distribute copyrighted game files, proprietary assets, encryption keys, or
cracks. Issues originating from repacked or modified distributions are out of scope.

If you redistribute a build, distribute **only** binaries built from this repository's
source (alongside its GPL-3.0 licence) and require every user to supply their own
lawfully obtained title files. Never include game files or proprietary assets in any
release archive.

---

## Credits

Built on **[VIctory](https://github.com/Marvisak/VIctory)** (Marvisak & contributors) and
**[fxceless/victory-fork](https://github.com/fxceless/victory-fork)**, with fixes and
improvements adapted from the wider community (full commit attribution is preserved in git history):

- **Upstream & community forks:** [DexNom/VIctory](https://github.com/DexNom/VIctory), [Belobug/VIctory-Belobug-AMD](https://github.com/Belobug/VIctory-Belobug-AMD), [myokex/victory-amd](https://github.com/myokex/victory-amd), [FQY55kai/ZJOU-VICTORY](https://github.com/FQY55kai/ZJOU-VICTORY), [TrustNo1/Darner](https://codefloe.com/TrustNo1/Darner) (Wave32/NVIDIA fixes), [VIctory-xmem](https://github.com/lobomfz/VIctory-xmem) (DualSense/DS4 effects), [monte-alt/vesper](https://github.com/monte-alt/vesper) (AMD hardware BVH4 RT, VRAM/RAM leak fixes, GPU timestamp profiler, and shader/CPU optimizations), and VIda / VIctory-AMD-UM.
- **Additional contributors & references:** RX 7900 XTX fork, romainhedouin, Spexivus, joroyt, tightfall, Joshua Odom, Geckomacabre, cxy0072019-sketch, and all ReVIctory PR contributors. ([XCL](https://github.com/ivall/xcl) was consulted as a reference only; no code from it is included.)

## License

GPL-3.0-or-later, as VIctory. See [LICENSE](LICENSE). Bundled third-party
redistributables (`bin/fidelityfx-2.4.0/` and `bin/streamline/`) and format tables
(`crates/victory-formats/src/bcpack-tables.bin`) remain under their respective terms.
