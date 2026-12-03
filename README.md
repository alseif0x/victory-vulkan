# victory-vulkan

Experimental pure-Rust native Linux Vulkan 1.3/1.4 backend for VIctory — zero Windows/D3D12 dependencies, zero `vkd3d-proton`, zero cross-process IPC on Linux x86-64.

> **No proprietary assets or game files are included in this repository.**

## Architecture

- **`crates/victory-vulkan/src/device.rs`**: Vulkan 1.3/1.4 instance & logical device enabling `VK_EXT_external_memory_host`, `VK_KHR_buffer_device_address`, `VK_EXT_descriptor_buffer`, `VK_EXT_descriptor_indexing`, `VK_EXT_mutable_descriptor_type`, `VK_KHR_dynamic_rendering`, `VK_KHR_timeline_semaphore`, `VK_EXT_mesh_shader`, `VK_KHR_ray_query`, and `VK_KHR_push_descriptor`.
- **`crates/victory-vulkan/src/memory.rs`**: `HostMemoryPool` importing 4 KiB-aligned host RAM regions via `VK_EXT_external_memory_host` and translating arbitrary guest virtual addresses (including 16-byte CBV offsets) to 64-bit Vulkan `VkDeviceAddress` (BDA) pointers.
- **`crates/victory-vulkan/src/descriptors.rs`**: `DescriptorBufferHeap` backed by `VK_EXT_descriptor_buffer` + `VK_EXT_mutable_descriptor_type` (direct O(1) CPU descriptor writes into persistently mapped GPU memory; zero `VkDescriptorPool` / `vkUpdateDescriptorSets`).
- **`crates/victory-vulkan/src/texture.rs`**: `VulkanTexture` (`DEVICE_LOCAL` `VkImage` + direct zero-copy host RAM → VRAM uploads without CPU staging + `VK_KHR_dynamic_rendering` passes with zero `VkRenderPass`/`VkFramebuffer`).
- **`crates/victory-vulkan/src/sync.rs`** & **`src/cmd.rs`**: `TimelineFence` (`VK_KHR_timeline_semaphore`) and `CommandRing` (`synchronization2` + `HOST_COHERENT` barriers).
- **`crates/victory-vulkan/src/shader.rs`**: FFI bindings to [`HansKristian-Work/dxil-spirv`](https://github.com/HansKristian-Work/dxil-spirv) (SM 6.6 bindless, descriptor-table remappers, and exact `VictoryAbiSpec` root-constant + 64-bit BDA root-descriptor + static-sampler ABI).
- **`crates/victory-vulkan/src/pipeline.rs`** & **`src/formats.rs`**: Full `VulkanPipeline` (Compute, Vertex+Pixel, and `VK_EXT_mesh_shader` + Pixel over `VK_KHR_dynamic_rendering` + `VK_EXT_descriptor_buffer` + embedded immutable static samplers), disk-backed `PipelineCache`, and DXGI → `VkFormat` mapping.
- **`crates/victory-vulkan/src/swapchain.rs`**: Native X11 (`VK_KHR_xlib_surface`), Wayland (`VK_KHR_wayland_surface`), and Win32 (`VK_KHR_win32_surface`) `VK_KHR_swapchain` presentation using `VK_KHR_dynamic_rendering` (zero `VkRenderPass`).
- **`crates/victory-vulkan/src/backend.rs`**: `BackendKind` (`VICTORY_BACKEND=d3d12|vulkan`) and `GpuBackend` trait seam designed to decouple `victory-hle` / `victory-gpu` from host D3D12.

## Verified Hardware Results (RTX 3070 Ti, Vulkan 1.4.351, Linux x86-64)

### Milestone M1 — Zero-Copy BDA + `dxil-spirv` FFI (`tests/hardware_m1.rs`)
- **Device capabilities**: `hostAlign=4096 B`, `descBufAlign=64 B`, all 10 required extensions verified.
- **Zero-copy BDA compute**: Imported 32 MiB host RAM in **1.76–4.46 ms** (`memType=3`, `HOST_COHERENT`, `0 memcpy`), verified **4,194,304 / 4,194,304 dwords** directly in CPU RAM via 64-bit BDA push constants (`0` descriptor sets) at **2.07 ms/frame (16.21 GB/s effective R+W)** on an idle GPU.
- **DXIL → SPIR-V + `spirv-val`**: Linked `dxil-spirv` C API **v2.79.0**; compiled a real SM 6.6 Mesh Shader (`51,084 B` SPIR-V) in **4.01 ms**, validated cleanly with `spirv-val --target-env vulkan1.3`, and created a live `VkShaderModule`.

### Milestone M2 — Descriptor Buffer + Dynamic Rendering + 100-Shader Audit (`tests/hardware_m2.rs`)
- **`VK_EXT_descriptor_buffer` + Zero-Copy**: RTX 3070 Ti descriptor sizes measured at `SSBO=16 B, UBO=8 B, SampledImg=4 B, StorageImg=4 B, Sampler=4 B, MaxMutable=16 B` (1M descriptors = 16 MiB!). Dispatched bindless compute across slots `[11 -> 42]` pointing straight into host RAM, verifying **1,048,576 / 1,048,576 dwords** in **2.83 ms** (`0 VkDescriptorPool`, `0 vkUpdateDescriptorSets`, `0 memcpy`).
- **Zero-Copy `VkImage` + `VK_KHR_dynamic_rendering`**: Uploaded `256×256 RGBA8` directly from host RAM → `DEVICE_LOCAL` VRAM (`0` CPU staging), cleared via `vkCmdBeginRendering` (`0 VkRenderPass`), and read back **65,536 / 65,536 pixels** directly into host RAM.
- **100-Shader Real DXIL → SPIR-V → `VkShaderModule` Audit**:
  - **`100 / 100` (`100.0%`)** translated by `dxil-spirv` and **`100 / 100` (`100.0%`)** accepted by `vkCreateShaderModule` on RTX 3070 Ti (`avg 16.15 ms/shader`): **24 Compute**, **25 Mesh**, **33 Pixel**, **18 Vertex**.

### Milestone M3 — Live DXIL Execution + `VK_EXT_mesh_shader` + X11 `VK_KHR_swapchain` (`tests/hardware_m3.rs`)
- **Real DXIL Compute execution on `DescriptorBufferHeap`**: Compiled a DXBC-wrapped DXIL compute shader via `dxil-spirv` (`676` SPIR-V words), dispatched it against two zero-copy host RAM buffers selected by root constant slots `[7 & 19]` in **1.03 ms**, and verified both control-flow paths directly in CPU RAM (`0 memcpy`, `0 VkDescriptorPool`).
- **`VK_EXT_mesh_shader` + real SM 6.6 `ResourceDescriptorHeap` DXIL Pixel Shader**: Rendered `128×128 RGBA8` via `vkCmdDrawMeshTasksEXT` + `VK_KHR_dynamic_rendering` (`0 VkRenderPass`) reading two zero-copy host RAM CBVs through `DescriptorBufferHeap[0/1]`, and verified **16,384 / 16,384 pixels** exact (`RGBA(191, 191, 191, 191)`) in **1.39 ms**.
- **Live X11 `VK_KHR_swapchain` Presentation**: Created an X11 surface + `B8G8R8A8_UNORM` 4-image swapchain and presented **3 frames** rendered with `VK_EXT_mesh_shader` + SM 6.6 DXIL Pixel Shader + `VK_KHR_dynamic_rendering` via `vkQueuePresentKHR` (`24.70–55.54 ms`).

### Cross-Platform `winevulkan` Probe (`examples/winevulkan_probe.rs`)
- Cross-compiled to `x86_64-pc-windows-msvc` (with Win64 `dxil-spirv-c-shared.dll` depending only on `KERNEL32.dll` + `msvcrt.dll`) and executed inside Proton `winevulkan`:
  - All 12 required extensions active (`ext_mem_host`, `bda`, `desc_buf`, `desc_idx`, `mutable`, `dyn_render`, `timeline`, `mesh`, `ray_query`, `push_desc`, `swapchain`, `win32_surf`).
  - **Zero-Copy Host Import + GPU Read/Write**: Imported 16 MiB Windows/Wine process RAM in **2.67 ms**, executed BDA compute directly over host RAM, and verified **2,097,152 / 2,097,152 dwords** in **4.68–6.20 ms** (`0 memcpy`, `0 vkd3d-proton`).
  - **`DescriptorBufferHeap`** (`16 B` mutable descriptors) + in-process **`dxil-spirv 2.79.0`** verified cleanly.

### Milestone M4 — `VictoryAbiSpec` Root-Signature ABI + Full Compute/Mesh/Graphics PSOs + `PipelineCache` (`tests/hardware_m4.rs`)
- **Unified `VictoryAbiSpec` layout** (fits within NVIDIA's `256 B` push-constant limit): `[0..8*N)` 64-bit BDA root descriptors (`space 1`), `[8*N..)` per-stage root constants (`b0, space 0`), Set 0 `ResourceDescriptorHeap` (`MUTABLE_EXT`), Set 1 `SamplerDescriptorHeap` (`SAMPLER`), Set 2 embedded immutable static samplers (`DESCRIPTOR_BUFFER_EXT | EMBEDDED_IMMUTABLE_SAMPLERS_EXT`).
- **Compute PSO + binary `PipelineCache` round-trip**: Serialized `9,160 B` NVIDIA driver cache; warm `VkComputePipeline` rebuild in **0.02 ms**.
- **Mesh+PS Dynamic-Rendering PSO**: Built 2-MRT (`RGBA16F` + `RGBA8`) + `D32F` + 2 embedded static samplers `VkGraphicsPipeline` (`VK_EXT_mesh_shader` + `VK_KHR_dynamic_rendering`, `0 VkRenderPass`) in **4.83 ms**.

### Milestone M5a — Complete Dual-Heap `DescriptorBufferHeap` + Multi-Dimensional `VulkanTexture` (`tests/hardware_m5.rs`)
- **Dual-Heap `VK_EXT_descriptor_buffer` Texture Sampling**: Bound Set 0 (`MUTABLE_EXT` with `STORAGE_BUFFER`, `UNIFORM_BUFFER`, `SAMPLED_IMAGE`, `STORAGE_IMAGE`, `UNIFORM_TEXEL_BUFFER`, `STORAGE_TEXEL_BUFFER`, `NULL`) + Set 1 (`SAMPLER`, `4 B/slot`), uploaded `64×64 RGBA8` zero-copy to `VulkanTexture`, sampled via Set 0 + Set 1, and verified **4,096 / 4,096 pixels** directly in zero-copy host RAM in **0.10 ms**.
- **Multi-Dimensional `VulkanTexture` + Views**: Verified `2D-Array` (mipmapped + slice view), `Cube` (`MUTABLE_FORMAT` + `SRGB` alias view), `3D` volume (`32×32×16`), and `D32_SFLOAT_S8_UINT` depth + stencil-only views written directly into `DescriptorBufferHeap`.

### Milestone M5b — Multi-Slot Async `CommandRing` + `CommandRecorder` + `VulkanSwapchain` Acquire/Blit/Present (`tests/hardware_m5b.rs`)
- **Multi-Pass Async `CommandRing` (`3` slots, `TimelineFence`)**: Recorded **6 back-to-back async frames** combining Compute (`VK_EXT_descriptor_buffer`), depth-tested indexed Vertex+Pixel (`D32_SFLOAT`, verifying near-quad occlusion of far-quad), `LOAD_OP::LOAD` + `VK_EXT_mesh_shader` overlay, and zero-copy host RAM readback in **0.52 ms total** (`100%` exact compute and pixel verification).
- **Live X11 `VulkanSwapchain` Acquire/Blit/Present/Recreate**: Executed `acquire_next` → `CommandRecorder::blit_image` → `submit_with_semaphores` → `present` across 4 frames including live `recreate(320, 240)`.

### Milestone M7 — `VramAllocator` 64 MiB Block Sub-Allocator (`tests/hardware_m7.rs`)
- **Bypassed GPU `maxMemoryAllocationCount` (4,096)**: Allocated **5,000 simultaneous live `VulkanTexture`s** in **21.38 ms** (`4.3 µs/texture`) backed by only **2 `64 MiB` `VkDeviceMemory` blocks** (`128 MiB` reserved, `78 MiB` used), verified zero-copy upload + dynamic-rendering clear/readback at non-zero block offsets, and confirmed **2,500 interleaved frees + re-allocations** reused **0 extra blocks** in **10.76 ms**.

### Milestones M8–M12b — Live 3D Rendering, `ExecuteIndirect`, `PlaneCompositor` & Spatial SH Ambient
> Live emulator bridge & hardware results on branch [`feat/broadside-vulkan`](https://github.com/alseif0x/victory-vulkan/tree/feat/broadside-vulkan) (`bece813..0fce58a`) paired with [`2bc40b0..0f8e284`](https://github.com/alseif0x/victory-vulkan/commits/main).

- **M8a / M8b**: 1M-slot `DescriptorBufferHeap`, synthetic BDA tables, indirect `ExecuteIndirect` (`Draw` / `Indexed` / `Dispatch` / `Mesh` + count buffer), live 3D `VK_EXT_mesh_shader` execution.
- **M9 / M10**: Native 2-plane `PlaneCompositor`, SSBO twin rewrite for bindless raw buffers, `IndirectLightFilter`, 1D/swizzled views, full-color zero-Xid 3D rendering.
- **M11 / M12 / M12b**: 32-slot async `CommandRing`, dynamic topology, pass coalescing, spatial `64×36` + `160×90` directional SH ambient, and `EXTENDED_USAGE` cross-format SRV aliasing (`R32_UINT` / `R9G9B9E5`).

### Milestones M13–M20 — D3D12 Bypass, Hollow Textures, Root-SRV Code Tables, Async Timeline Fences, CPU Opts, NVIDIA Xid 109 Fix & `DEVICE_LOCAL` VRAM Buffer Slabs (`feat/broadside-vulkan`)

| Metric (RTX 3070 Ti 8 GiB) | Phase 1 (`cf753d0`, M13+M14) | M15c (`266b230`) | M15d (`e14efa5`) | M16 (`7a51ff3`) | M17 (`29b78eb`) | M18 (`fe3e9bb`) | M19 (`844644b`) | **M20 (current)** |
|---|---|---|---|---|---|---|---|---|
| DXGI / Process VRAM | — | **`3,468–3,648 MB`** | **`3,403–3,650 MB`** (`vram_res=2,559–2,815 MB`) | **`4,158–4,297 MiB` proc** (`vram_res=2,559–2,623 MB`) | **`4,079 MiB` proc** (`vram_res=2,559–2,815 MB`) | `vram_res=2,559–2,815 MB`, `vram_used=2,484–2,695 MB` | `vram_res=2,559–2,879 MB`, `vram_used=2,488–2,762 MB` | `vram_res=2,495–2,879 MB` + `vram_slab=705 MB` (`768 MiB` `DEVICE_LOCAL` chunks) |
| Total GPU VRAM (`nvidia-smi`) | — | **`5,429–5,707 / 8,192 MiB`** | **`5,645–6,107 / 8,192 MiB`** | **`5,632–5,855 / 8,192 MiB`** (`5,344–5,693` guard-later) | **`5,346–5,971 / 8,192 MiB`** (`6,231` pipelined outdoor) | **`4,898–5,832 / 8,192 MiB`** indoor (`6,431` outdoor `slab_ch=6`) | `—` (`slab_mb=3,947`, `slab_ch=7` system RAM) | **`5,935–7,096 / 8,192 MiB`** (`slab_mb=3,830`, `slab_ch=13`) |
| 3D Frame Rate | `2.1 FPS` | `3.3–6.2 FPS` (`30.0 FPS` menu) | **`8.6–9.8 FPS` steady 3D** (`9.4` outdoor; `30.0` menu) | **`8.7–9.6 FPS` steady 3D** (`30.0 FPS` menu) | `8.1–9.2 FPS` indoor / `4.7–7.3 FPS` outdoor (`9.1` pipelined) | **`7.6–9.2 FPS` indoor / `6.1–10.1 FPS` outdoor** | **`6.2–13.7 FPS`** (`7.8 FPS` at `frame=4,173`) | **`10.1–11.3 FPS`** indoor / **`8.2–10.0 FPS`** ext / **`12.8–13.5 FPS`** late (`wait=33.0–51.3 ms/f` ext, `14.9–32.6` late — **~2x lower GPU wait**) |
| CPU Recording & Preimport `ms_f` | — | — | `wsync=16.6–19.9` | `wsync=13.2–19.0` | `rec=29.6–44.0`, `preimp=51.2–74.6` (`preimp-wsync=25.2–35.6`) | **`rec=6.9–15.4 ms/f`**, **`preimp=13.2–32.8 ms/f`** (**`preimp-wsync=0.5–3.4 ms/f`**) | **`rec=7.0–17.7 ms/f`** (`pass_merges=6,320,883`, `vk_mesh=5,159,186`) | **`rec=6.7–16.1 ms/f`** (`wsync_st=reg=0` menu; `uav_loc=60k–101k VRAM / 2k–6k Host / 67k–137k Reg`) |
| Barrier Syscalls (`bar_calls`) | — | — | 1 call / barrier | 1 call / barrier | 1 call / barrier | **`2.18x–2.4x` fewer calls** in 3D (`5.2x+` texture streaming) | Batched (`2.18x–2.4x` fewer calls retained) | Batched + in-place preemption pass splits (0 RT transitions per 32-draw split) |
| Native Swapchain / Windowing | Dual window | Single `Americas` window (`DIFF_MEAN=11.19 / 9.70`) | Single `Americas` window (`DIFF_MEAN=12.38 / 1.31`) | Single `Americas` window (`DIFF_MEAN=40.28 / 32.27`) | Single `Americas` window (`DIFF_MEAN=67.30 / 67.84`, `19.61 / 24.82` outdoor) | Single `Americas` window (`DIFF_MEAN=31.68 / 221.39`) | Single `Americas` window (`DIFF_MEAN=11.66 / 16.75 / 13.38`) | Single `Americas` window (`DIFF_MEAN=1.51 / 62.15 / 61.67`) |
| Stability | `0` Xids / `0` VK errors | `0` Xids / `0` VK errors (`frame=3,797+`) | `0` Xids / `0` VK errors (`frame=3,357+`) | `0` Xids / `0` VK/PSO errors (`2,879` shaders OK) | `0` Xids (`frame=3,169+` pip.), pre-existing outdoor `Xid 109` (`frame=2,306`) | **`0` new Xids** (`frame=2,055` clean pass, `0` slab-full warns); reaches `frame=5,239` outdoor before pre-existing `Xid 109` | **`0` `NVRM: Xid`** (`frame=4,173+`, `+2,817` 3D frames, `2,909` shaders OK, `0` errors) | **`0` `NVRM: Xid`** (`frame=4,169+`, `+2,824` 3D frames, `2,909` shaders OK, `0` errors) |

- **M15a (`Host::submit_vulkan_bypass`, `PreludeUpload::upload_to_vulkan`, `vk_bypass_draw`)**: Replaces D3D12 `ExecuteCommandLists`, shadow buffer refreshes, and copy-backs with direct Vulkan list submission and bindless `vk_heap_buffer_pass` / `State::vk_heap_buffers` descriptor sync.
- **M15b (`vk_bypass_buf_views`)**: Skips duplicate D3D12 CBV/SRV/UAV buffer view allocations while preserving Vulkan Set 0 descriptor/stride mirroring.
- **M15c (`vk_bypass_d3d12_tex`, `HostTexture::new_vk_hollow`, `make_twinned` texture view bypass)**: Replaces committed D3D12 texture copies with zero-VRAM hollow `CreateReservedResource` handles (`D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE`, `0` fallbacks on RTX 3070 Ti), skips D3D12 `CreateShaderResourceView` / `CreateUnorderedAccessView` creation under bypass, and short-circuits `resource::let_go_idle()` so 0-byte hollow handles never thrash `slot_evict` / descriptor slots. Reclaims ~2.0 GiB of physical VRAM on 8 GiB GPUs.
- **M15d (Profiling, Barrier/Read-Only Layout Fix, `preimport` Dedup & Batch `watch` Sync)**:
  - **Hardware GPU Profiler (`VICTORY_VK_PROFILE=1` + `CommandRecorder::{reset_query_pool, write_timestamp}` + `DeviceCapabilities::timestamp_period_ns`) & Split CPU/Wait Telemetry (`wait_split`, `cpu_split`, `wsync_st`)**: Isolated steady-state GPU execution (`gpu_sum = 52.49–67.68 ms` across `655–805` dispatches, `gpu_wall = 106.10–134.52 ms`), `1.0` `ReadBackTexture` sync wait/frame (`rb`, `pres=0.0 ms`), and `wsync` (`23.1–26.7 ms` -> `16.6–19.9 ms`, `cp=3.7–4.6 ms`).
  - **`transition_tex()` Explicit Layouts & Deferred UAV Reads**: Added explicit `SHADER_READ_ONLY_OPTIMAL` / `GENERAL` / `DEPTH_STENCIL_READ_ONLY_OPTIMAL` (`AccessFlags2::NONE` on read-only old layouts) arms to eliminate hundreds of full-GPU `ALL_COMMANDS | MEMORY_WRITE` drains per frame, and deferred `GENERAL -> SHADER_READ_ONLY_OPTIMAL` transitions (`dirty_uav_reads`) across consecutive compute dispatches.
  - **`preimport_batch_host_ranges` & Batch Incremental `watch` Sync**: Short-circuits `ensure_host_range_imported_ex -> bool` for zero-copy regions, deduplicates `(va, is_write)` before `shadow::extent`, coalesces contiguous 64 KiB dirty pages into single copies (`vq_cache`), and adds `watch::scan_published_batch` + `writes_since_view` + `Written::range_since_into` (`32 MiB` piece `max_w` pruning) with zero write-lock churn on clean regions. Nearly doubles steady 3D FPS (`3.3–6.2 FPS` -> **`8.6–9.8 FPS`**).
- **Whole-Span `MEM_PRIVATE` Import & Window Fix**: Extends `ensure_host_range_imported_ex` to register contiguous `AllocationBase` spans up to `1 GiB` (or `128 MiB`-aligned tiles) zero-copy via `VK_EXT_external_memory_host`, and attaches `Host::present_vulkan_native` directly to `title_window()`.
- **2-Frame Pipelining A/B Benchmark (`VICTORY_VK_PIPELINED=1`)**: Verified as opt-in only — stalled at `frame=5,825` (`37% GPU`, `0` Xids) under heavy 3D load because overlapping frames require Vulkan ownership of guest `ID3D12Fence` waits first.

- **M16 (Root-SRV Constant Tables `SLOT_CODE_TABLE=249` / `SLOT_CODE_TABLE_PS=248` & `VICTORY_GUARD_LATER=1` A/B)**:
  - **Shared Root-SRV Constant Tables (`HostShader::code_table` + `CodeTablePool`)**: Moves translated `code_dword` tables out of DXIL internal constant arrays (`SPIR-V Private`, which causes NVIDIA Vulkan drivers to reserve per-thread scratch VRAM) into deduplicated `4 MiB` `HOST_VISIBLE | HOST_COHERENT | BDA` system-RAM chunks (`0` VRAM; `SLOT_CODE_TABLE = 249` for non-PS and `SLOT_CODE_TABLE_PS = 248` for PS to avoid push-constant collisions with `SLOT_VIEW_ADDRESSES = 250` across stages, `shader_cache` `FORMAT = 2`, `VICTORY_CODE_TABLE_PRIVATE=1` fallback). Live-verified `85` unique tables (`216 KB` RAM), `2,879` shaders (`0` errors), `pso_cs=768/768`, `pso_ms=1021/1021`, `pso_vs=687/687`, `4,297 MiB` process VRAM (`vram_res=2,559–2,623 MB`), `0` Xids. (On RTX 3070 Ti Vulkan native in the prologue, peak GPU VRAM was already ~4.2 GiB rather than the 12+ GiB case, trimming peak GPU total from `6,107 MiB` -> `5,855 MiB` while keeping all later hair/fog scratch bounded.)
  - **Async Page Re-Protection A/B (`VICTORY_GUARD_LATER=1` in `watch.rs`)**: Offloads `VirtualProtect(PAGE_READONLY)` to a background `victory-guard` thread in 4-block batches without marking newly guarded blocks `clean`. Live A/B telemetry showed `nw` (`need_watch` scan count) expanding from `~10k` to `1.38–1.57M` and `wsync` increasing from `13.2–19.0 ms/f` to `24.1–30.5 ms/f` with neutral FPS (`8.3–9.0 FPS`, `0` Xids), so it is kept **opt-in** via `VICTORY_GUARD_LATER=1`.

- **M17 (Async `ReadBackTexture` + Vulkan Timeline Ownership of `ID3D12Fence` & `WriteBufferImmediate` + `VICTORY_VK_PIPELINED=1`)**:
  - **`CompletionHub` + `"vk-complete"` Thread (`CommandRing::timeline_semaphore`)**: Expands the Vulkan readback staging ring to `4 MiB` with `TRANSFER_WRITE -> HOST_READ` barriers and offloads `ReadBackTexture` (`VICTORY_VK_ASYNC_READBACK`, default on), `host::late_signal` (`defer_fence_signal`), `WriteBufferImmediate` (`defer_memory_writes`), and `ValueWait` (`pending_write_meets`) onto `VK_KHR_timeline_semaphore`. Eliminates intra-frame synchronous `ReadBackTexture` waits (`wait_split.rb = 0.0(0)`, `rb_async = 138–192`, `vk_fences = 1,166–1,903` per 10s window).
  - **`VICTORY_VK_PIPELINED=1` Verified**: Unlocked hang-free 2-frame overlap through exterior scenes (`frame=3,169+`, `0` Xids, `99%` GPU indoor, `wait_split.pres = 4.2–8.6 ms` outdoor). Kept opt-in (`VICTORY_VK_PIPELINED=1`) because indoor is already `99%` GPU-bound (`8.4–9.6 FPS`) while outdoor exposes CPU recording/preimport (`rec=26.9–42.8 ms/f`, `preimp=31.9–43.0 ms/f`) and `mapped_slab` needs double-buffering to prevent minor cloud tiles under overlap.

- **M18 (Batched `vkCmdPipelineBarrier2`, Growable `mapped_slabs`, `ImportStatus` & Per-Batch Caches)**:
  - **Batched Barriers (`CommandRecorder::pipeline_barriers` in `victory-vulkan/src/cmd.rs`, `flush_barriers` / `push_img_barrier` in `vulkan_bridge.rs`)**: Accumulates consecutive layout transitions and dirty compute barriers into `mem_bars` / `img_bars` (flushing only on duplicate `image` or before GPU draw/dispatch/transfer/present execution). Reduces `vkCmdPipelineBarrier2` calls (`bar_calls`) by **`2.18x–2.4x`** in 3D and **`5.2x+`** during texture uploads.
  - **Growable `mapped_slabs` Pool & Snapshot-Safe Lock Order**: Replaces the fixed `2,560 MiB` `mapped_slab` with an append-only chunk pool (`VICTORY_VK_MAPPED_SLAB_INIT_MB=1024`, `+512 MiB` overflow chunks up to `6144 MiB` system RAM, `0` VRAM, zero `slab full` warnings), always snapshotting `mapped_slabs` *after* `mapped_shadows` and returning `ImportStatus::MappedUnwatched` on `wide_shadows` slices.
  - **`ImportStatus` + `unmapped_vas` + `Written::max_w` O(1) Fast-Exit + Per-Batch Caches**: Avoids redundant `refresh_mapped_shadow` calls on `watch`-covered `MappedWatched` slices, skips re-probing unmapped VAs in `execute_batch_chunk`, short-circuits clean `Written` ranges in `watch.rs` (`max_w <= since`), and caches BDA/buffer/texture lookups per batch. Apples-to-apples outdoor RTX 3070 Ti gains vs M17 (`29b78eb`): `rec` drops from `29.6–44.0` -> **`6.9–15.4 ms/f`**, non-`wsync` `preimp` overhead drops from `25.2–35.6` -> **`0.5–3.4 ms/f`** (`preimp` total `51.2–74.6` -> **`13.2–32.8 ms/f`**), and outdoor FPS improves from `4.7–7.3` -> **`6.1–10.1 FPS`**.

- **M19 (NVIDIA `Xid 109` Root-Cause Fix via Preemptible Dynamic Render Passes & Opt-In GPU Breadcrumbs)**:
  - **GPU Breadcrumb Hang Diagnostics (`GpuBreadcrumbs`, opt-in `VICTORY_VK_BREADCRUMBS=1|2`, `0` overhead when unset)**: Pinpointed the deterministic pre-existing exterior `NVRM: Xid 109 (CTX SWITCH TIMEOUT)` to a single giant `vkCmdBeginRendering` dynamic render pass (`1280x720`, `rts=6`, `ds=true`) coalescing **`743` consecutive `MeshIndirect` draws** (`0` `OpControlBarrier` / `OpAtomicCompareExchange` across all cached SPIR-V shaders), which starved NVIDIA Linux GPU context-switch preemption. Splitting passes cleanly eliminated `Xid 109` across `+3,020` 3D frames (`VICTORY_VK_BREADCRUMBS=2`, `per_draw=1`).
  - **Preemptible Pass Coalescing Cap (`VICTORY_VK_MAX_PASS_DRAWS`, default `32`, `0` = unlimited)**: Limits coalesced draws per `ActiveRenderPass` (`fast_reuse_pass` and `can_reuse_pass` in `vulkan_bridge.rs`) to restore hardware preemption boundaries while preserving render-pass merging (`pass_merges=6,320,883`, `rec=7.0–17.7 ms/f`). Live-verified on RTX 3070 Ti 8 GiB with default flags from `F0=1,356` through **`frame=4,173` (`+2,817` 3D frames** across indoor, prison gate, exterior, bar cutscene, and mission gameplay; `6.2–13.7 FPS`, `DIFF_MEAN=11.66 / 16.75 / 13.38`, `2,909` shaders OK) with **`0` `NVRM: Xid`** and **`0` `wait_timeout` / `DEVICE_LOST` / `slab full`**.

- **M20 (`DEVICE_LOCAL` VRAM Buffer Slabs, Async `SlabUploadQueue`, O(dirty) `watch` Fast Path & In-Place Preemption Split)**:
  - **`DEVICE_LOCAL` VRAM Buffer Slabs (`VICTORY_VK_VRAM_SLAB_MB=1024`, `128 MiB` chunks, `256 MiB` UAV reserve) + Async `SlabUploadQueue` (`vkCmdCopyBuffer`)**: Moves hot `MEM_MAPPED` GPU buffers off PCIe Gen3 `HOST_VISIBLE | HOST_COHERENT` system RAM (`~2 GB/s`) into discrete `DEVICE_LOCAL` non-host-visible GDDR6X VRAM (`608 GB/s`) with recycled `32 MiB` staging chunks flushed before each batch (`TRANSFER -> ALL_COMMANDS`). Cuts exterior GPU `wait` in half (`74.7–111.7` -> **`33.0–51.3 ms/f`**, `14.9–32.6 ms/f` late gameplay) and lifts exterior FPS from `5.4–7.1` -> **`8.2–10.0 FPS`** (`10.1–11.3 FPS` indoor, **`12.8–13.5 FPS`** late) at `5,935–7,096 / 8,192 MiB` VRAM (`0` Xids, `0` errors across `+2,824` 3D frames).
  - **In-Place Preemption Render-Pass Split (`split_active_pass_in_place`) & `watch` Epoch/Dirty-Page Fast Path (`watch_epochs`, `dirty_pages_since`)**: Splits `MAX_PASS_DRAWS=32` passes via `end_rendering` + immediate `begin_rendering(LOAD_OP_LOAD)` with zero attachment layout transitions or global drains, and adds O(1)/O(dirty_pages) `wsync` fast paths (`reg=0` in menus) plus `uav_loc` residency telemetry.

## Roadmap (Next)
- **M21**: Promote hot `MEM_PRIVATE` (`host_regions`) UAV buffers to `DEVICE_LOCAL` VRAM (telemetry `uav_loc` shows ~55% of UAVs — `67k–137k` vs `60k–101k` — still live in zero-copy system RAM over PCIe), decouple `wsync` incremental dirty-page sync from global `PUBLISHED`/`BESIDE` churn, and explore shader/descriptor optimizations.
- **Native Linux ELF**: Integrate `victory-vulkan` with a native Linux x86-64 HLE/ELF loader to drop Wine/`.exe` completely.

## Build & Run Hardware Tests

```bash
# 1. Clone and build dxil-spirv C API
git clone --depth=1 --recurse-submodules --shallow-submodules \
  https://github.com/HansKristian-Work/dxil-spirv.git third_party/dxil-spirv
cmake -S third_party/dxil-spirv -B third_party/dxil-spirv/build -G Ninja -DCMAKE_BUILD_TYPE=Release
ninja -C third_party/dxil-spirv/build -j"$(nproc)"

# 2. Run all 18 native Linux Vulkan hardware tests (M1 + M2 + M3 + M4 + M5a + M5b + M7)
cargo test --release -- --nocapture --test-threads=1

# 3. Optional: run the 100-shader DXIL -> SPIR-V -> VkShaderModule audit against a local cache
VICTORY_TEST_DXIL_DIR=/path/to/local/dxil-cache VICTORY_TEST_DXIL_LIMIT=100 \
  cargo test --release -- --nocapture --test-threads=1
```

## License

GPL-3.0-or-later ([LICENSE](LICENSE)). `dxil-spirv` is MIT-licensed.
