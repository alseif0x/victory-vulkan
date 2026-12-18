<div align="center">

# victory-vulkan

**Native Vulkan 1.3/1.4 monorepo for Broadside-RT, written in Rust**

*Zero `vkd3d-proton` translation overhead · Hardware Ray Tracing · `VK_NV_optical_flow` 2x/3x Frame Generation · Offline Shader Prewarming · Smart Hardware Launcher*

[![CI](https://github.com/alseif0x/victory-vulkan/actions/workflows/ci.yml/badge.svg)](https://github.com/alseif0x/victory-vulkan/actions/workflows/ci.yml)
[![Vulkan 1.3 / 1.4](https://img.shields.io/badge/Vulkan-1.3%20%2F%201.4-AC162C?logo=vulkan&logoColor=white)](https://www.vulkan.org/)
[![Rust](https://img.shields.io/badge/Rust-2024%20Workspace-DEA584?logo=rust&logoColor=black)](https://www.rust-lang.org/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%2F%20Proton%20%26%20Windows-1793D1?logo=linux&logoColor=white)](docs/linux-proton.md)
[![Hardware RT](https://img.shields.io/badge/Ray%20Tracing-VK__KHR__ray__query-76B900)](docs/fork-ray-tracing.md)
[![MVFG](https://img.shields.io/badge/FrameGen-VK__NV__optical__flow%202x%2F3x-76B900)](#measured-performance)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)

[Quick Start](#quick-start) · [Architecture](#architecture) · [Measured Performance](#measured-performance) · [Smart Launcher](#smart-hardware-launcher) · [Build Guide](#build-from-source) · [Docs](#documentation)

</div>

---

> [!IMPORTANT]
> **A developer tool.** This repository is for developers who want to run and test Xbox Series builds they built or
> dumped themselves on their own PC. **No game files are included** — no game code, assets, keys, or dumps, and none
> are provided or linked. It is not affiliated with or endorsed by Microsoft, NVIDIA, AMD, or any publisher.
>
> **No titles, anywhere.** No file, commit message, issue, or pull request in this project may name a copyrighted
> title, its publisher, its studio, its series, its characters, or its places (abbreviations and initials count). See
> [AGENTS.md](AGENTS.md) and [docs/asset-policy.md](docs/asset-policy.md).

---

## Why `victory-vulkan`?

Running modern console GPU workloads on Linux/Proton through Direct3D 12 + `vkd3d-proton` stacks multiple translation
layers, copies memory, and amplifies CPU/driver overhead. **`victory-vulkan`** replaces that stack with a **direct
native Vulkan 1.3/1.4 backend** inside a single unified Cargo monorepo (`main`), while preserving the upstream D3D12
backend intact.

| Capability | What it delivers |
| :--- | :--- |
| **Zero-overhead Vulkan 1.3/1.4 bypass** | `VICTORY_BACKEND=vulkan` + `VICTORY_VK_BYPASS_D3D12=1` skips D3D12 and `vkd3d-proton` completely, recording straight to Vulkan via `VK_EXT_external_memory_host`, 64-bit BDA, `VK_EXT_descriptor_buffer`, `VK_KHR_dynamic_rendering`, `VK_EXT_mesh_shader`, and `VK_EXT_host_image_copy`. |
| **Native Hardware Ray Tracing** | Builds BLAS/TLAS directly on Vulkan (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`) and traces inline on GPU RT cores (`VICTORY_RT_HW=native-card`). |
| **Hardware Optical Flow FrameGen (2x / 3x)** | Bidirectional `VK_NV_optical_flow` running on the dedicated OFA hardware queue (~20 MiB VRAM), with automatic scene-cut resets, adaptive `VICTORY_VK_MVFG_MIN_FPS` gating, and async pacing — scaling **~21 FPS native -> 56.6–60.7 FPS** on RTX 4070 Ti. |
| **Lock-free Write-Watch & Async Replay** | Lock-free `watch.rs` page bitmaps, non-blocking `publish_ranges` / `retain_retry_open_blocks`, 64 ms upload piggybacking, and an async `victory-vk-rec` recording thread (**-46% `wsync`**, **-42% `preimp`**, **0.0 ms** emulator/GPU wait on title threads). |
| **Offline Shader & PSO Prewarming** | `victory.exe vk-warm` compiles known pipelines before launch into a persistent content-addressed `vk-spv-cache` + `vk-pipeline-cache.bin`, eliminating live shader compilation storms. |
| **Zero-Shader Native HUD (`F1` / `F3`)** | Live settings overlay (including real-time MVFG mode, min-FPS gate, and CAS sharpen), stats panel, and FPS/DSTORAGE line copied directly onto the swapchain — zero extra shaders, zero VRAM cost, zero flicker under 2x/3x FrameGen. |
| **Smart Hardware Launcher (Linux / Proton)** | One-command hybrid launcher ([`victory-launcher.sh`](victory-launcher.sh)) with **interactive TUI**, **Zenity desktop GUI**, and **CLI presets** (`auto`, `ultra`, `balanced`, `native`, `performance`) that auto-tunes VRAM, threads, RT, and MVFG for your exact GPU/CPU/RAM. |

---

## Architecture

```mermaid
flowchart LR
    T["Title Executable<br/>(Xbox Series Build)"] --> R["Broadside Runtime<br/>victory-hle / victory-loader / victory-shader"]
    R --> G["victory-gpu<br/>Lock-free watch.rs · Stream Pacer · Bridge"]

    G -- "VICTORY_BACKEND=vulkan<br/>(Direct Native Path)" --> V["crates/victory-vulkan<br/>dxil-spirv · BDA · Descriptor Buffer<br/>HW RT · OFA MVFG 2x/3x · vk-warm · HUD"]
    V --> VK["Native Vulkan 1.3 / 1.4 Driver<br/>(0.0 ms emulator/GPU wait)"]

    G -. "VICTORY_BACKEND=d3d12<br/>(Upstream Windows Path)" .-> D["D3D12 / Streamline / FSR"]
```

---

## Measured Performance

Measured on real hardware under **Linux / Proton** with `VICTORY_BACKEND=vulkan` and `VICTORY_VK_BYPASS_D3D12=1` on the
same title build:

| Hardware (Linux / Proton) | Metric | Wave 12 | Wave 14 | Gain / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **RTX 4070 Ti (12 GiB)** + Ryzen 7 5800X (8C/16T) | `wsync` | 21.3–24.1 ms | **13.0–13.2 ms** | **-46%** (lock-free `watch.rs` + 16T scaling) |
| **RTX 4070 Ti (12 GiB)** + Ryzen 7 5800X (8C/16T) | `preimp` | 23.9–26.6 ms | **15.5–15.7 ms** | **-42%** (64 ms upload piggybacking) |
| **RTX 4070 Ti (12 GiB)** + Ryzen 7 5800X (8C/16T) | Native steady FPS | 18.2 FPS | **20.8–21.8 FPS** | `VICTORY_FRAME_BOUND=1`: **0.0 ms** wait on title threads |
| **RTX 4070 Ti (12 GiB)** + Ryzen 7 5800X (8C/16T) | **MVFG 2x** (OFA) | — | **39.6–40.5 FPS** | Hardware `VK_NV_optical_flow` |
| **RTX 4070 Ti (12 GiB)** + Ryzen 7 5800X (8C/16T) | **MVFG 3x** (OFA) | — | **56.6–60.7 FPS** | Hardware `VK_NV_optical_flow` |
| **RTX 3070 Ti (8 GiB)** + i5-10600K (6C/12T) | Native steady FPS | — | **15.3–15.9 FPS** | Scene-dependent up to **26.9 FPS** |
| **RTX 3070 Ti (8 GiB)** + i5-10600K (6C/12T) | **MVFG 2x** (OFA) | — | **27.3 FPS** | `VICTORY_VK_MVFG_MIN_FPS=11` |

---

## Quick Start

### Smart Hardware Launcher

[`victory-launcher.sh`](victory-launcher.sh) (powered by pure-stdlib [`scripts/victory_launcher.py`](scripts/victory_launcher.py))
detects your **GPU vendor, VRAM tier (`6 / 8 / 12 / 16 / 24+ GiB`), Vulkan API, `VK_NV_optical_flow` & HW RT support,
CPU cores/threads, RAM, Proton runtime, and existing `vk-spv-cache/`** (never wiping shader caches).

```bash
# 1. Interactive mode (TUI in terminal, Zenity GUI when launched from desktop)
./victory-launcher.sh --base-dir /path/to/title-dir

# 2. Check hardware detection, Vulkan/Proton readiness, and missing dependencies
./victory-launcher.sh --base-dir /path/to/title-dir --doctor
./victory-launcher.sh --base-dir /path/to/title-dir --check-deps
./victory-launcher.sh --base-dir /path/to/title-dir --install-deps --dry-run

# 3. Auto-install missing runtime deps (apt/pacman/dnf/zypper, GE-Proton, dxil-spirv DLL)
./victory-launcher.sh --base-dir /path/to/title-dir --install-deps

# 4. Instant launch with auto-detected profile or an explicit preset
./victory-launcher.sh --base-dir /path/to/title-dir --quick
./victory-launcher.sh --base-dir /path/to/title-dir --preset ultra --save
```

| Preset | Target Hardware | Settings |
| :--- | :--- | :--- |
| **`auto`** *(default)* | Any GPU / CPU / RAM | Picks `ultra` on `>=12 GiB` RTX, `balanced` on `8 GiB` RTX, `native` on non-OFA GPUs, `performance` on `<8 GiB`. |
| **`ultra`** | `>= 12 GiB` NVIDIA RTX | 1080p, Native HW RT ON, **MVFG 3x** (`min=14 FPS`), CAS `0.35`, `REC_ASYNC=1` on 8C/16T+. |
| **`balanced`** | `8–12 GiB` NVIDIA RTX | 1080p, Native HW RT ON, **MVFG 2x** (`min=11 FPS`), CAS `0.35`, safe VRAM budgets. |
| **`native`** | Any Vulkan 1.3/1.4 GPU | 1080p, Native HW RT ON, **MVFG OFF (1x)** for pure native frames and minimum latency. |
| **`performance`** | `6–8 GiB` GPUs | 900p, **RT OFF** (frees `>=512 MiB` VRAM), conservative VRAM budgets, MVFG 2x (if OFA). |

Preferences save cleanly to `victory-launcher.json` with strict precedence:
`CLI env > launcher overrides > F1 victory-vk-settings.txt > preset defaults`.

---

## Build from Source

<details open>
<summary><strong>1. Build <code>dxil-spirv</code> &amp; compile <code>victory.exe</code> (GNU / MSVC / Linux tests)</strong></summary>

`crates/victory-vulkan` links against `dxil-spirv-c-shared`. By default [`crates/victory-vulkan/build.rs`](crates/victory-vulkan/build.rs)
looks in `third_party/dxil-spirv/build` (Linux) and `third_party/dxil-spirv/build-win64` (Windows), or you can export
`DXIL_SPIRV_BUILD_DIR`.

```bash
# Build dxil-spirv for Linux (native GPU unit tests)
cmake -S third_party/dxil-spirv -B third_party/dxil-spirv/build \
  -DCMAKE_BUILD_TYPE=Release -DDXIL_SPIRV_ENABLE_TESTS=OFF
cmake --build third_party/dxil-spirv/build -j

# Cross-compile dxil-spirv for Windows x64 (MinGW)
cmake -S third_party/dxil-spirv -B third_party/dxil-spirv/build-win64 \
  -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc \
  -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ -DCMAKE_BUILD_TYPE=Release \
  -DDXIL_SPIRV_ENABLE_TESTS=OFF
cmake --build third_party/dxil-spirv/build-win64 -j

# Build victory.exe with the native Vulkan backend (MinGW / GNU)
cargo build --release -p victory --target x86_64-pc-windows-gnu --features vulkan

# Build victory.exe with MSVC ABI (cargo-xwin)
cargo xwin build --release -p victory --target x86_64-pc-windows-msvc --features vulkan

# Run native Linux Vulkan GPU tests & launcher unit tests
cargo test -p victory-vulkan --lib
python3 scripts/test_victory_launcher.py -v
```

Ship `dxil-spirv-c-shared.dll` next to `victory.exe` on Windows/Proton, and run `victory.exe vk-warm` once beside your
title build to precompile shaders offline.

</details>

<details>
<summary><strong>2. Monorepo structure &amp; technical deep dive (Waves 1–14)</strong></summary>

This repository is a unified single-branch (`main`) Cargo workspace containing both the console runtime and the native
Vulkan backend:

- **`crates/victory-vulkan`**: Vulkan 1.3/1.4 device, memory allocator, descriptor buffer heaps, `dxil-spirv` shader
  compiler, graphics/compute/mesh pipelines, command recording, swapchain, `VK_NV_optical_flow`, and hardware RT.
- **`crates/victory-gpu`**: host GPU translation layer and Vulkan bridge (`vulkan_bridge.rs`, `watch.rs`, `vk_mvfg.rs`,
  `vk_rt.rs`, `vk_warm.rs`, `vk_hud.rs`, `vk_upscale.rs`, `vk_gpu_detile.rs`, `vk_vram_residency.rs`), gated behind
  `--features vulkan` alongside the upstream D3D12 backend.
- **`crates/victory-{shader,hle,loader,formats,pe,core,pipeline,game}`**: shared runtime, recompiler, DirectStorage
  decompression, and format decoders.
- **`apps/victory`**: `victory.exe` launcher and offline prewarming CLI (`victory.exe vk-warm`).
- **`victory-launcher.sh` &amp; `scripts/victory_launcher.py`**: hardware-aware hybrid Linux/Proton launcher (TUI +
  Zenity GUI + CLI).

Key Wave 1–14 engineering milestones:
- **Mutable `_SRGB` storage aliasing &amp; 64-bit image atomics**: creates mutable `R8G8B8A8_SRGB` images with
  `VkImageViewUsageCreateInfo` so paired `R8G8B8A8_UNORM` UAV views work with zero extra copies, plus
  `VK_EXT_shader_image_atomic_int64` for visibility-buffer strand passes.
- **Lock-free write-watch**: `watch.rs` tracks page state through lock-free bitmaps (`CLEAN_BITS`, `HELD_BITS`,
  `ABSENT`, `PENDING_GUARD`) with non-blocking `publish_ranges` and `retain_retry_open_blocks`, 64 ms upload
  piggybacking, and 16-thread `wsync` scaling.
- **Dedicated OFA FrameGen**: bidirectional `VK_NV_optical_flow` on `queue_family=5` with scene-cut reset and async
  presentation pacing.

</details>

<details>
<summary><strong>3. Key <code>VICTORY_*</code> environment switches</strong></summary>

| Switch | Values / Default | Effect |
| :--- | :--- | :--- |
| `VICTORY_BACKEND` | `d3d12` / `shadow` / `vulkan` | Selects rendering backend (`vulkan` for native Vulkan 1.3/1.4). |
| `VICTORY_VK_BYPASS_D3D12` | `1` / `0` | Skips D3D12 device, PSO, and submission creation (zero `vkd3d-proton`). |
| `VICTORY_VK_REC_ASYNC` | auto (`1` if `>12` CPUs, else `0`) | Runs Vulkan command-buffer replay on a dedicated `victory-vk-rec` thread. |
| `VICTORY_VK_FRAMEGEN` | `0` (off) / `2` (2x) / `3` (3x) | Enables native Vulkan MVFG via `VK_NV_optical_flow` (live-toggleable in `F1`). |
| `VICTORY_VK_MVFG_MIN_FPS` | integer (default `16`, `0` = off) | Adaptive base-FPS floor below which MVFG pauses frame generation. |
| `VICTORY_RT_HW` | `native-card` (and upstream modes) | Runs hardware ray tracing on Vulkan RT cores (`VK_KHR_ray_query`). |
| `VICTORY_STREAM_PACE` | `1` / unset | Paces non-urgent texture streaming updates to smooth frame spikes. |
| `VICTORY_DSTORAGE_WORKERS` | `1`..`64` | Overrides DirectStorage decompression worker thread count. |
| `VICTORY_FRAME_BOUND` | `1` / unset | Logs per-thread frame-bound diagnostics (emulator/GPU wait on title threads). |
| `VICTORY_VK_SNAPSHOT_DIR` | directory path | Polls for a `snap` trigger file and saves swapchain PNG captures (plus `-gen.png`). |
| `VICTORY_VK_DIAG_DIR` | directory path | Polls for a `diag` trigger file and dumps one-frame draw/dispatch diagnostics. |

</details>

<details>
<summary><strong>4. Upstream Windows Direct3D 12 mode (<code>PLAY.cmd</code> / <code>LaunchAMD.bat</code>)</strong></summary>

The upstream Windows D3D12 path remains fully intact when built without `--features vulkan` or run with
`VICTORY_BACKEND=d3d12`:

- **`PLAY.cmd`**: interactive Windows launcher for NVIDIA GPUs (DLSS SR/RR, DLSS FrameGen 2x–6x, Reflex, HDR10, RT
  modes; `PLAY.cmd last` reuses saved choices; `PRECOMPILE.cmd` prebuilds D3D12 shader/pipeline caches).
- **`LaunchAMD.bat`**: Windows launcher for AMD and Intel GPUs with optional AMD FSR 4 frame generation.
- **PowerShell launcher**: `scripts\play-nvidia.ps1 -Exe <path-to-title-exe>` (and `scripts\play-foxhound.ps1` for
  Steam Input).
- **In-game shortcuts**: `F1` settings menu · `F3` stats panel · `F8` vehicle camera auto-center · `F9` mouse capture ·
  `[` / `]` mouse sensitivity.

</details>

---

## Documentation

| Document | Topic |
| :--- | :--- |
| [AGENTS.md](AGENTS.md) | Engineering rules, copy discipline, asset policy, and Vulkan monorepo gates |
| [docs/asset-policy.md](docs/asset-policy.md) | Repository asset allowlist and compliance policy |
| [docs/architecture.md](docs/architecture.md) | Runtime and GPU translation layer architecture |
| [docs/findings.md](docs/findings.md) | Profiling measurements behind frame-pipeline decisions |
| [docs/linux-proton.md](docs/linux-proton.md) | Linux build and Proton runtime notes |
| [docs/fork-ray-tracing.md](docs/fork-ray-tracing.md) | Hardware ray-tracing interception and acceleration details |
| [docs/hdr.md](docs/hdr.md) · [docs/dlss.md](docs/dlss.md) | HDR10 and upstream DLSS/Streamline documentation |
| [docs/troubleshooting.md](docs/troubleshooting.md) · [docs/windows-memory.md](docs/windows-memory.md) | Common errors, crash logs, and memory tuning |

## License & Credits

Licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)); the single constant-table exception is documented in
[docs/asset-policy.md](docs/asset-policy.md).

Built on the shoulders of [Broadside-RT](https://github.com/Kemerd/Broadside-RT),
[VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA),
[foxhound](https://github.com/readmet3xt-lab/foxhound), and
[VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors.
