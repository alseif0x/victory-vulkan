# victory-vulkan (Broadside-RT Vulkan Monorepo)

> **A developer tool.** This repository is for developers who want to run and test Xbox Series builds they built or
> dumped themselves, on their own PC. **No game files are included**: no game code, assets, keys or dumps, and none
> are provided or linked. It is not affiliated with or endorsed by Microsoft, NVIDIA, AMD or any publisher.
>
> **No titles, anywhere.** No file, commit message, issue or pull request in this project may name a copyrighted
> title, its publisher, its studio, its series, its characters or its places. Abbreviations and initials count as the
> name. Contributions that do are not accepted. See [AGENTS.md](AGENTS.md) and [docs/asset-policy.md](docs/asset-policy.md).

Native Vulkan 1.3/1.4 rendering backend for [Broadside-RT](https://github.com/Kemerd/Broadside-RT), based on
[VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA),
[foxhound](https://github.com/readmet3xt-lab/foxhound), and [VIctory](https://github.com/Marvisak/VIctory)
(GPL-3.0-or-later).

## Monorepo layout

This repository is a unified single-branch (`main`) Cargo workspace. One clone contains both the console runtime and
the native Vulkan backend:

- `crates/victory-vulkan`: standalone Vulkan 1.3/1.4 device, memory, descriptor buffer, shader (`dxil-spirv`),
  pipeline, command recording, swapchain, optical flow, and ray-tracing backend.
- `crates/victory-gpu`: host GPU translation layer and Vulkan bridge (`vulkan_bridge.rs`, `watch.rs`, `vk_mvfg.rs`,
  `vk_rt.rs`, `vk_warm.rs`, `vk_hud.rs`, `vk_upscale.rs`, `vk_gpu_detile.rs`, `vk_vram_residency.rs`), built behind
  `--features vulkan` alongside the upstream D3D12 backend.
- `crates/victory-shader`, `crates/victory-hle`, `crates/victory-loader`, `crates/victory-formats`,
  `crates/victory-pe`, `crates/victory-core`, `crates/victory-pipeline`, `crates/victory-game`: shared runtime,
  recompiler, DirectStorage decompression, and format decoders.
- `apps/victory`: the `victory.exe` launcher and offline prewarming CLI (`victory.exe vk-warm`).
- `third_party/dxil-spirv`: external DXIL-to-SPIR-V library (or pointed to via `DXIL_SPIRV_BUILD_DIR`).

## Native Vulkan 1.3/1.4 backend (Waves 1-14)

When enabled (`VICTORY_BACKEND=vulkan` with `VICTORY_VK_BYPASS_D3D12=1`), the layer bypasses D3D12 and vkd3d-proton
entirely and records straight to Vulkan:

- **Core Vulkan 1.3/1.4 path**: zero-copy host-memory import via `VK_EXT_external_memory_host`, 64-bit buffer device
  addressing (BDA), `VK_EXT_descriptor_buffer` resource heaps, `VK_KHR_dynamic_rendering`, `VK_EXT_mesh_shader`,
  `VK_KHR_timeline_semaphore` frame pipelining, and `VK_EXT_host_image_copy`.
- **Native hardware ray tracing**: `VK_KHR_acceleration_structure` and `VK_KHR_ray_query` (`VICTORY_RT_HW=native-card`)
  building BLAS/TLAS directly on Vulkan from the title's builder calls and tracing inline on card RT cores.
- **Native optical-flow frame generation (MVFG 2x / 3x)**: hardware bidirectional `VK_NV_optical_flow` running on the
  dedicated OFA queue (`queue_family=5`, ~20 MiB VRAM footprint), with automatic scene-cut reset, adaptive
  `VICTORY_VK_MVFG_MIN_FPS` gating, and an async presentation pacer.
- **Offline shader and PSO prewarming**: `victory.exe vk-warm` compiles known pipelines headlessly before launch and
  populates the persistent content-addressed `vk-spv-cache` directory and `vk-pipeline-cache.bin`, keyed by GPU,
  driver, and ABI fingerprint.
- **Mutable `_SRGB` storage aliasing and 64-bit image atomics**: creates mutable `R8G8B8A8_SRGB` images with
  `VkImageViewUsageCreateInfo` so paired `R8G8B8A8_UNORM` storage (UAV) views work without extra copies, and enables
  `VK_EXT_shader_image_atomic_int64` for visibility-buffer strand passes.
- **Lock-free write-watch and submission pipeline**: `crates/victory-gpu/src/watch.rs` tracks page state through
  lock-free bitmaps (`CLEAN_BITS`, `HELD_BITS`, `ABSENT`, `PENDING_GUARD`) with non-blocking `publish_ranges` and
  `retain_retry_open_blocks`, 64 ms upload piggybacking, 16-thread `wsync` scaling, and an async `victory-vk-rec`
  command-buffer replay thread automatically enabled on CPUs with `>12` logical processors.
- **Zero-shader native HUD (`vk_hud.rs`)**: renders the F1 settings menu (including live MVFG mode, min-FPS gate, and
  NIS sharpen controls), F3 stats panel, F2 advisor, startup notice, and FPS/DSTORAGE line into host-visible staging
  buffers copied directly onto the swapchain before present, with zero extra shaders or VRAM and no flicker under
  MVFG 2x/3x.

## Build and run

### 1. Build `dxil-spirv` (or set `DXIL_SPIRV_BUILD_DIR`)

`crates/victory-vulkan` links against `dxil-spirv-c-shared`. By default `crates/victory-vulkan/build.rs` looks in:

- `third_party/dxil-spirv/build` (Linux host builds and tests)
- `third_party/dxil-spirv/build-win64` (Windows cross-compile targets)

To point to an existing build outside the repo, export `DXIL_SPIRV_BUILD_DIR=/path/to/dxil-spirv/build-win64` (or the
Linux `build` directory for native tests).

```bash
# Linux shared library (for native GPU unit tests)
cmake -S third_party/dxil-spirv -B third_party/dxil-spirv/build \
  -DCMAKE_BUILD_TYPE=Release -DDXIL_SPIRV_ENABLE_TESTS=OFF
cmake --build third_party/dxil-spirv/build -j

# Windows x64 shared library (MinGW cross-compile example)
cmake -S third_party/dxil-spirv -B third_party/dxil-spirv/build-win64 \
  -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_C_COMPILER=x86_64-w64-mingw32-gcc \
  -DCMAKE_CXX_COMPILER=x86_64-w64-mingw32-g++ -DCMAKE_BUILD_TYPE=Release \
  -DDXIL_SPIRV_ENABLE_TESTS=OFF
cmake --build third_party/dxil-spirv/build-win64 -j
```

Ship `dxil-spirv-c-shared.dll` next to `victory.exe` on Windows/Proton.

### 2. Build `victory.exe` and run tests

```bash
# Linux -> Windows (MinGW / GNU toolchain)
cargo build --release -p victory --target x86_64-pc-windows-gnu --features vulkan

# Linux -> Windows (MSVC ABI via cargo-xwin)
cargo xwin build --release -p victory --target x86_64-pc-windows-msvc --features vulkan

# Native Linux Vulkan GPU unit tests (crates/victory-vulkan)
cargo test -p victory-vulkan --lib

# Pre-launch shader and PSO prewarmer (run beside your dump before launching)
victory.exe vk-warm
```

### 3. Smart hardware launcher (Linux / Proton)

For Linux/Proton setups, [`victory-launcher.sh`](victory-launcher.sh) (backed by [`scripts/victory_launcher.py`](scripts/victory_launcher.py), pure Python stdlib) auto-detects GPU vendor/model/VRAM tier (`6 / 8 / 12 / 16 / 24+ GiB`), Vulkan API, `VK_NV_optical_flow` MVFG & hardware RT support, CPU cores/threads, RAM, Proton runtime, and existing `vk-spv-cache/` without wiping caches.

- **Interactive TUI** in terminal, **desktop GUI via `zenity`** when launched without a TTY (or `--gui`), and **non-interactive CLI** for shortcuts/automation.
- **Presets**: `auto` (hardware-tuned default), `ultra` (RT + MVFG 3x), `balanced` (RT + MVFG 2x), `native` (RT without framegen), and `performance` (RT off, conservative 8 GiB budgets, 900p).
- **Persistence**: saves preferences to `victory-launcher.json` while keeping `CLI env > launcher overrides > F1 victory-vk-settings.txt > preset defaults` precedence.

```bash
# Interactive launcher (TUI in terminal, zenity GUI from desktop)
./victory-launcher.sh --base-dir /path/to/title-dir

# Instant launch with auto-detected hardware profile or an explicit preset
./victory-launcher.sh --quick
./victory-launcher.sh --preset ultra --save

# Inspect hardware detection, resolved budgets, and paths without launching
./victory-launcher.sh --dry-run
./victory-launcher.sh --doctor

# Launcher unit tests
python3 scripts/test_victory_launcher.py -v
```

### 4. Key `VICTORY_*` environment switches

| Switch | Values / default | Effect |
| --- | --- | --- |
| `VICTORY_BACKEND` | `d3d12` (default) / `shadow` / `vulkan` | Selects the rendering backend (`vulkan` for native Vulkan 1.3/1.4). |
| `VICTORY_VK_BYPASS_D3D12` | `1` / `0` | Skips D3D12 device, PSO, and submission creation so vkd3d-proton is bypassed completely. |
| `VICTORY_VK_REC_ASYNC` | auto (`1` if `>12` logical CPUs, else `0`) | Runs Vulkan command-buffer replay on a dedicated `victory-vk-rec` worker thread. |
| `VICTORY_VK_FRAMEGEN` | `0` (off) / `2` (2x) / `3` (3x) | Enables native Vulkan MVFG via `VK_NV_optical_flow` (live-toggleable in F1). |
| `VICTORY_VK_MVFG_MIN_FPS` | integer (default `16`, `0` = off) | Adaptive base-FPS floor below which MVFG pauses frame generation to avoid visual artifacts. |
| `VICTORY_RT_HW` | `native-card` (and upstream modes) | Runs hardware ray tracing on Vulkan RT cores (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`). |
| `VICTORY_STREAM_PACE` | `1` / unset (off) | Paces non-urgent texture streaming updates in eighths of the per-frame budget to smooth frame spikes. |
| `VICTORY_DSTORAGE_WORKERS` | `1`..`64` (unset = RAM-capped default) | Overrides DirectStorage decompression worker thread count. |
| `VICTORY_FRAME_BOUND` | `1` / unset (off) | Logs per-thread frame-bound diagnostics showing emulator/GPU wait time on the title's threads. |
| `VICTORY_VK_SNAPSHOT_DIR` | directory path | Polls for a `snap` trigger file and saves a PNG swapchain capture (plus `-gen.png` when MVFG is active). |
| `VICTORY_VK_DIAG_DIR` | directory path | Polls for a `diag` trigger file and writes a one-frame draw/dispatch diagnostic dump. |

## Measured hardware results

All figures below were measured on real hardware under Linux/Proton with `VICTORY_BACKEND=vulkan` and
`VICTORY_VK_BYPASS_D3D12=1` on the same title build.

| Hardware (Proton) | Metric | Wave 12 | Wave 14 | Notes |
| --- | --- | --- | --- | --- |
| RTX 4070 Ti (12 GiB) + Ryzen 7 5800X (8C/16T) | `wsync` | 21.3-24.1 ms | 13.0-13.2 ms (-46%) | Lock-free `watch.rs` + 16T scaling |
| RTX 4070 Ti (12 GiB) + Ryzen 7 5800X (8C/16T) | `preimp` | 23.9-26.6 ms | 15.5-15.7 ms (-42%) | 64 ms upload piggybacking |
| RTX 4070 Ti (12 GiB) + Ryzen 7 5800X (8C/16T) | Native steady FPS | 18.2 FPS | 20.8-21.8 FPS | `VICTORY_FRAME_BOUND=1`: 0.0 ms emulator/GPU wait on title threads |
| RTX 4070 Ti (12 GiB) + Ryzen 7 5800X (8C/16T) | MVFG 2x (OFA) | - | 39.6-40.5 FPS | Hardware `VK_NV_optical_flow` |
| RTX 4070 Ti (12 GiB) + Ryzen 7 5800X (8C/16T) | MVFG 3x (OFA) | - | 56.6-60.7 FPS | Hardware `VK_NV_optical_flow` |
| RTX 3070 Ti (8 GiB) + i5-10600K (6C/12T) | Native steady FPS | - | 15.3-15.9 FPS | Scene-dependent up to 26.9 FPS |
| RTX 3070 Ti (8 GiB) + i5-10600K (6C/12T) | MVFG 2x (OFA) | - | 27.3 FPS | `VICTORY_VK_MVFG_MIN_FPS=11` |

## Upstream D3D12 mode (`PLAY.cmd` / `LaunchAMD.bat`)

The upstream Windows Direct3D 12 path remains intact when built without `--features vulkan` or run with
`VICTORY_BACKEND=d3d12`:

- **`PLAY.cmd`**: interactive Windows launcher for NVIDIA cards (resolution including 21:9/32:9, console profile,
  DLSS Super Resolution and Ray Reconstruction, DLSS Frame Generation 2x-6x, Reflex, HDR10, frame cap, and D3D12
  ray-tracing modes). Run `PLAY.cmd last` to reuse saved choices, or `PRECOMPILE.cmd` to prebuild D3D12 shaders and
  pipeline libraries.
- **`LaunchAMD.bat`**: Windows launcher for AMD and Intel GPUs without NVIDIA downloads (supports optional AMD FSR 4
  frame generation via `victory.exe get-fsr` or `VICTORY_FIDELITYFX_DIR`; `LaunchAMD.bat last` reuses saved choices).
- **PowerShell script launcher**: `scripts\play-nvidia.ps1 -Exe <path-to-title-exe>` (and `scripts\play-foxhound.ps1`
  / `scripts\play-foxhound.exe` for Steam Input).
- **In-game controls**: `F1` settings menu, `F3` stats panel, `F8` vehicle camera auto-center toggle, `F9` mouse
  capture toggle, `[` / `]` mouse sensitivity step.

## Documentation

- [AGENTS.md](AGENTS.md): engineering rules, copy discipline, asset policy, and Vulkan monorepo gates.
- [docs/asset-policy.md](docs/asset-policy.md): what may and may not be stored in this repository.
- [docs/architecture.md](docs/architecture.md): overview of the runtime and GPU translation layers.
- [docs/findings.md](docs/findings.md): measurements behind frame pipeline decisions.
- [docs/linux-proton.md](docs/linux-proton.md): Linux build and Proton runtime notes.
- [docs/fork-ray-tracing.md](docs/fork-ray-tracing.md): ray-tracing interception and hardware acceleration notes.
- [docs/hdr.md](docs/hdr.md) and [docs/dlss.md](docs/dlss.md): HDR10 and upstream DLSS/Streamline details.
- [docs/troubleshooting.md](docs/troubleshooting.md) and [docs/windows-memory.md](docs/windows-memory.md): common
  errors, crash logs, and memory tuning.

## License and credits

Licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)); the single constant-table exception is documented in
[docs/asset-policy.md](docs/asset-policy.md).

Built on the work of [Broadside-RT](https://github.com/Kemerd/Broadside-RT),
[VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA),
[foxhound](https://github.com/readmet3xt-lab/foxhound), and [VIctory](https://github.com/Marvisak/VIctory) by Marvisak
and contributors.
