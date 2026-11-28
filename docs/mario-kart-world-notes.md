# Mario Kart World emulation notes

Last updated 2026-11-28. These notes cover Mario Kart World 1.8.0 in Nixe on the Switch 2 NVN2 HLE path. Paths under `dump/` refer to local logs, captures, measurements, and SDK extracts kept outside version control.

## Verified state

**Docked Free Roam is interactive.** Run `179` reached Free Roam, responded to acceleration and steering, and exited cleanly on request. Run `181` repeated Free Roam with a diagnostic build that recorded the Vulkan memory breakdown. The game sees a disconnected camera. The sessions used SDL's dummy audio driver, so they establish graphics and controller behavior. Acceleration (`dump/mario-kart-world/179-bc7-accelerate.png`) · Steering (`dump/mario-kart-world/179-bc7-turn.png`) · Run 179 log (`dump/mario-kart-world/179-bc7-docked.log`) · Run 181 log (`dump/mario-kart-world/181-vram-docked.log`)

| Item | Observed configuration |
| --- | --- |
| Program ID | `0400C3F00006E000` |
| Launch plan | `rtld`, `main`, `subsdk0`, `subsdk1`, `sdk`, primary RomFS, zero DLC |
| Guest | Switch 2, six cores, 31.25 MHz counter, 12,288 MiB guest RAM, 9,809 MiB application pool, Ampere |
| Nintendo SDK | 21.4.0, NVN API 231.39 |
| Host | Ryzen 7 3700X, RTX 4070 Ti SUPER, NVIDIA 595.58.03 |
| Docked render sizes | 3840 × 2160 framebuffer, 2560 × 1440 output, scale 1 |
| Handheld diagnostic sizes | 3840 × 2160 framebuffer, 1920 × 1080 output, scale 1 |
| Test display and input | Xvfb, 1280 × 720 desktop, SDL virtual Pro Controller |

Handheld was a diagnostic test for `ERROR_DEVICE_LOST`. The lower output resolution left the internal framebuffer at 4K. Both modes reproduced device loss in earlier runs. Docked was used for the subsequent working BC7 and memory-diagnostic sessions. Handheld log (`dump/mario-kart-world/175-decoder-handheld.log`) · Docked RGBA8 log (`dump/mario-kart-world/177-docked.log`)

The installed title used in run `179` lacked `control.nacp`. The loader used the conventional add-on base ID `0400C3F00006F000`. The run's launch plan resolved zero DLC. Launch log (`dump/mario-kart-world/179-bc7-docked.log`)

The tested working trees are based on `bed6c42be361bf10403fa3940bab6f296d3d5e72`. The source diffs, untracked source, and binary checksums convey the exact measured revisions. Pre-BC7 source (`dump/mario-kart-world/bench/176-candidate-source.txt`) · BC7 source and binaries (`dump/mario-kart-world/bench/bc7-candidate-source.txt`)

## Startup and Horizon services

| Challenge | Nixe implementation and evidence |
| --- | --- |
| Guest start after graphics bootstrap | Winit queues an explicit `Start` event before entering the waiting event loop. The handler takes the start callback once. This covers bootstrap draining the initial window events. [Frontend](../crates/video-winit/src/lib.rs) |
| Nmouse transfer memory | HID retains the `0x9000`-byte transfer-memory object for the Nmouse lifetime, initializes the merged-pointer entry, and tracks pointer ranges. The implementation exposes the merged pointer with empty sample FIFOs when there are no physical mouse sources. `InitializeNmouse2` uses command `3139`. [Nmouse state](../crates/horizon/src/hid/nmouse.rs) · [HID IPC](../crates/horizon/src/ipc_wire/services/hid.rs) |
| Camera availability | GSV TIPC commands `601`, `602`, and `603` create, initialize, and destroy the context. The CMIF child returns `0x0dc4` on camera open and `0x07c4` on the connection query. Command `21` exports a readable event that stays unsignaled. Run `179` logged `GSV camera unavailable`. [Camera IPC](../crates/horizon/src/ipc_wire/services/gsv/camera.rs) |
| Offline GameChat and friends | GameChat maintains image and metadata pools. Image pool teardown unregisters its native images. Friend queries expose an immediately available empty list and completion event. Play-history registration returns an empty `0x40`-byte record in the offline implementation. [GameChat](../crates/horizon/src/ipc_wire/services/gsv/chat.rs) · [Friends](../crates/horizon/src/ipc_wire/services/friends.rs) |
| Network clock query | Time service command `200` returns false for sufficient network-clock accuracy. The local clock seed has no network synchronization. [Time IPC](../crates/horizon/src/ipc_wire/services/time.rs) |
| Audio renderer initialization and capture | Capture effects write mixed samples into the guest ring and track CPU and DSP counters separately. Audio renderer commands `12` and `13` store and read back the voice-drop multiplier. The host mixer mixes the active voices under the documented timing simplification. [Capture effect](../crates/horizon/src/audio_renderer/effect/capture.rs) · [Audio IPC](../crates/horizon/src/ipc_wire/services/audren.rs) |
| Versioned GSV video decoder creator | TIPC command `906` accepts a 12-byte payload. The leading field starts at `+0` and a `u64` version starts at `+4`. The observed version was `0x300020000`. The route shares the decoder-creator lifecycle with `902`. The leading field still needs semantic verification. Runs `175` and `177` selected the existing software VP9 decoder. SDK relay extract (`dump/mario-kart-world/172-versioned-decoder-sdk.s`) · [Video IPC](../crates/horizon/src/ipc_wire/services/gsv/video.rs) · Run 177 log (`dump/mario-kart-world/177-docked.log`) |

## NVN2 ABI and state

The SDK `.text` SHA-256 for the title is `ae5fd966b21c91287b9e34d69688cb823b04089f696983cb6481bdb72be751b3`. Offsets below are relative to the SDK NSO module base for this hash. API version 231.39 alone is insufficient to identify SDK offsets. Keep extracts keyed by both API version and `.text` hash in the local Switch 2 extract directory (`dump/nvn-asm/switch2/`).

### Native image exports

`nvnNativeImageInitialize` at `+0x6bb100`, `nvnNativeImageFinalize` at `+0x6bb180`, and `nvnTextureInitializeFromNativeImage` at `+0x6bb200` have their own SDK exports. The builder places the device pointer at `+0`, GSV image handle at `+8`, permission at `+0xc`, and format at `+0x10`. The SDK retains an embedded pool and a native-image descriptor. The texture initialization helper reads a packed extent stored as dimensions minus one. Initialize extract (`dump/nvn-asm/switch2/nvnNativeImageInitialize-231.39-ae5fd966b21c.s`) · Finalize extract (`dump/nvn-asm/switch2/nvnNativeImageFinalize-231.39-ae5fd966b21c.s`) · Texture extract (`dump/nvn-asm/switch2/nvnTextureInitializeFromNativeImage-231.39-ae5fd966b21c.s`)

Nixe installs the export handlers during process setup. The NVN session registers GSV image handles with captured backing, offset, size, dimensions, and pitch. Initialization reads the SDK builder and validates permission `1` and the supported formats `0x25`, `0x37`, and `0x38`. The guest-side texture initializer constructs the texture over the retained pool. Finalization tears down the pool. [Process resolver](../crates/runtime/src/process/nvn.rs) · [Native image backing](../crates/nvn/src/native_image.rs) · [Guest texture initializer](../crates/nvn/guest/src/texture.rs)

### Packaged texture data

`nvnTextureBuilderSetPackagedTextureData` at `+0x670c20` stores the borrowed pointer in the SDK builder at `+0x60`. The getter at `+0x670600` reads it and the defaults path clears it. The checked `TextureInitialize` and geometry helper indicate that this SDK revision uses the field as builder state. Nixe implements the builder round trip and continues to derive the texture from its storage and layout fields. Setter extract and inference (`dump/nvn-asm/switch2/nvnTextureBuilderSetPackagedTextureData-231.39-ae5fd966b21c.s`) · [Builder implementation](../crates/nvn/guest/src/texture.rs)

### Barriers and alpha test

- `nvnCommandBufferBarrier` at `+0x6a1c50` emits a GPU idle wait and raster-cache invalidation for mask bit 9 (`0x200`). Nixe carries the bit through NVN2 order handling to a Vulkan execution and memory dependency. Coherent resource, shader, and descriptor reads cover cache visibility. SDK barrier extract (`dump/nvn-asm/switch2/nvnCommandBufferBarrier-231.39-ae5fd966b21c.s`) · [Command processing](../crates/gpu-vulkan/src/native/nvn/mod.rs) · [Vulkan synchronization](../crates/gpu-vulkan/src/residency/sync.rs)
- `nvnColorStateSetAlphaTest` and `GetAlphaTest` use bits `27:24` of the first SDK color-state word. Numeric values `1` through `8` encode `NEVER` through `ALWAYS`. The alpha-reference setter emits word `0x200104c4` followed by the unmodified float bits. This is GA10F method `0x1310`, `SET_ALPHA_REF`. Nixe carries the comparison function and reference through recorded state into fragment translation and the shader cache keys. An integer first color target bypasses the floating-point alpha test. Color state extract (`dump/nvn-asm/switch2/nvnColorStateSetAlphaTest-231.39-ae5fd966b21c.s`) · Alpha reference extract (`dump/nvn-asm/switch2/nvnCommandBufferSetAlphaRef-231.39-ae5fd966b21c.s`) · [Shader state](../crates/gpu-vulkan/src/native/nvn/shader.rs) · [Disk cache key](../crates/gpu-vulkan/src/native/nvn/shader/disk.rs)

Rebuild the embedded AArch64 HLE image with `python3 scripts/build-nvn-guest.py` when guest entry points or the shared ABI change. Verify the checked-in image and offsets with `python3 scripts/build-nvn-guest.py --check`. [Build script](../scripts/build-nvn-guest.py)

## Rendering and shader fixes

| Challenge | Nixe implementation |
| --- | --- |
| Compressed transfers at mip edges | Complete the final encoded block and clip the Vulkan extent to the mip boundary. Use the canonical encoded-block copy when aligned source and destination footprints differ, including edge-clipped BC6H copies. Reject a misaligned origin. [NVN transfers](../crates/gpu-vulkan/src/native/nvn/transfer.rs) · [Canonical copy](../crates/gpu-vulkan/src/residency/decoded_texture.rs) |
| Indirect arguments and counts written by the GPU | Bind actual argument and count buffers for indirect draws and dispatch. Keep their storage live through recording. Reselect the dispatch argument range in the binding stabilization loop when buffer merging replaces a native allocation. This fixes the retired-slot failure observed in run `143`. [NVN selections](../crates/gpu-vulkan/src/native/nvn/selections.rs) · [Graphics execution](../crates/gpu-vulkan/src/residency/execution/graphics.rs) · Retired-slot log (`dump/mario-kart-world/143-retired-slot.log`) |
| Unbound storage descriptors | Detect and enable Vulkan `nullDescriptor` support through the robustness extension when available. Descriptor binding uses valid null storage descriptors for this path. [Device profile](../crates/gpu-vulkan/src/profile.rs) · [Descriptor binding](../crates/gpu-vulkan/src/cache/descriptors.rs) |
| Quad primitives | Assemble indexed triangles for quad topologies. The runtime reuses native index lookup storage for array draws and uses a compute pass for indexed assembly. [Quad assembly](../crates/gpu-vulkan/src/residency/quad_indices.rs) |
| Integer framebuffer attachments | Gate Vulkan fixed-function blending on the numeric type of the color attachment. Integer targets use the existing integer-output shader path. [NVN raster state](../crates/gpu-vulkan/src/native/nvn/raster.rs) |
| Task and mesh shader execution | Carry NVN2 task launch and payload state, mesh stage memory, vertex and primitive outputs, and mesh indices through IR into typed Vulkan SPIR-V interfaces. Recognize the observed `ISBERD` and `ISBEWR` forms with their stage-specific addressing. Preserve workgroup synchronization and the task-to-mesh payload relationship. [Ampere mesh translation](../crates/shader-recompiler/src/ampere/translate/mesh.rs) · [SPIR-V mesh lowering](../crates/shader-recompiler/src/spirv/mesh.rs) |
| Ampere shader instructions and dataflow | Add the observed `PLOP3`, `P2R`, and `LEA` forms and `SGXT` width clamping or wrapping. Lower observed `MEMBAR.SC` scopes to workgroup or device memory ordering. The host reports GPU faults for the `ERRBAR` path. Variable-rate shading output uses a documented 1×1 simplification. Extend operand decoding, uniform access, runtime metadata, indirect-storage analysis, and folding for those shader paths. [Ampere translation](../crates/shader-recompiler/src/ampere/translate.rs) · [Uniform operands](../crates/shader-recompiler/src/ampere/translate/uniform.rs) · [Indirect-storage analysis](../crates/shader-recompiler/src/passes/indirect_storage.rs) · [Folding tests](../crates/shader-recompiler/tests/folding.rs) |

## Texture residency and compression

### Sparse import

Dense copies of large partially mapped arrays exhausted Vulkan memory during startup. Nixe creates sparse Vulkan images for eligible single-sample 2D imports whose guest texture is block-compressed, at least 64 MiB, and mapped with holes. The sparse selection also checks the guest storage-use flag. The host path requires sparse 2D residency, sparse queue binding, and zero reads from unbound regions. Smaller and fully mapped imports use dense image storage. [Sparse eligibility and binding](../crates/gpu-vulkan/src/residency/sparse_image.rs) · [Image creation](../crates/gpu-vulkan/src/residency/image.rs)

Vulkan supplies the tile dimensions and the mip-tail layout. Nixe tests intersection against the relevant guest block-linear GOB columns for each tile and allocates only the selected tiles plus required mip tails and metadata. This avoids counting mapped columns between a tile's rows. The compressed source stays in canonical guest storage. Capturing an ASTC tile that crosses a source compression block includes the enclosing ASTC blocks before cropping back to the requested output. Pending sparse uploads are flushed and waited on at a 16 MiB staging threshold. [Sparse geometry, capture, and uploads](../crates/gpu-vulkan/src/residency/sparse_image.rs) · Sparse regression test (`dump/mario-kart-world/142-sparse-geometry-test.log`)

### ASTC fallback to BC7

The tested RTX exposes Vulkan BC compression and reports `textureCompressionASTC_LDR = 0`. Nixe first tries the native format. For ASTC LDR sampled imports on that device, it chooses BC7 if the build provides an encoder and Vulkan supports the requested image shape and usage. Sparse imports also require a compatible BC7 sparse layout. The 64 MiB threshold selects the sparse path. BC7 selection also applies to ordinary dense ASTC sampled images. Device capabilities (`dump/mario-kart-world/116-physical-sparse-features.log`) · [Format selection](../crates/gpu-vulkan/src/residency/decoded_texture.rs)

The CPU transcode decodes ASTC with `ctt-astcenc` and encodes RGBA8 texels with Intel's ISPC BC7 encoder using the alpha-capable ultra-fast settings. Nixe preserves UNORM or sRGB interpretation, crops the covered ASTC texels when tile edges require it, replicates edge texels for partial BC7 blocks, and bounds calls to 64-row strips. The output uses BC7 with the original mip count and image extent. The canonical ASTC data still serves guest memory, encoded copies, and aliases. BC7 changes sampled texels by recompression. The exact decode fallback uses RGBA8 for ASTC sRGB and FP16 for linear ASTC. [BC7 encoder and crop test](../crates/gpu-vulkan/src/residency/astc_bc7.rs) · [ASTC decoder](../crates/gpu/src/texture_decode.rs)

The two observed large color arrays are `8192 × 8192`, with 68 layers and 12 mip levels. Each used about 1,037 MiB as sparse RGBA8 in run `177` and about 429 MiB as sparse BC7 in runs `179` and `181`. A third array with the same shape uses native BC6H. In run `181` it used 429.5 MiB of sparse backing. RGBA8 allocation log (`dump/mario-kart-world/177-docked.log`) · BC7 allocation log (`dump/mario-kart-world/179-bc7-docked.log`) · Diagnostic dimensions (`dump/mario-kart-world/vram-diagnostic/report.md`)

BC7 uses one byte per texel on average and RGBA8 uses four. On the RTX, each 64 KiB sparse block spans `128 × 128` RGBA8 texels or `256 × 256` BC7 texels. An isolated populated quadrant can require a whole block in either representation. The selected tile coverage, mip tails, and alignment determine the actual sparse reservation. The two runs yielded about 2.42:1 for the measured arrays. Different in-game regions can also change which guest memory is mapped. Measured sparse formats (`dump/mario-kart-world/180-bc7-sparse-formats.log`) · [Vulkan sparse resources](https://docs.vulkan.org/spec/latest/chapters/sparsemem.html)

### VRAM pressure and allocation lifetime

Nixe reads the Vulkan device-local heap budget and usage. Residency collection targets roughly 70% of the budget after accounting for other allocations, with a harder pressure threshold around 80% and a configured ceiling. It skips entries that are in construction or still in flight. The image eviction check accounts for both internal backing references and cached views, so a cache-owned image can actually be reclaimed after its users release it. Retirement keeps storage alive through the relevant work tick. [Budget collection and eviction](../crates/gpu-vulkan/src/residency/budget.rs) · [Device-local usage](../crates/gpu-vulkan/src/device.rs)

When a GPU-only allocation returns `OutOfMemory`, Nixe retries using compatible Vulkan memory types from a non-local heap. This helps continue rendering at the cost of system-memory traffic on a discrete GPU. Run `177` logged 1,043 successful non-local retries. Run `179` logged zero. A retry message reports the requested resource size. [Allocation fallback](../crates/gpu-vulkan/src/memory.rs) · Before-and-after run data (`dump/mario-kart-world/bench/comparison-bc7.md`)

## Measurements

### Docked release observations

Runs `177` and `179` used the same title and render sizes. Their Free Roam regions and launch cache states differed. The observations establish the memory and startup behavior of those runs. A frame-matched visual and timing comparison remains open. Raw comparison (`dump/mario-kart-world/bench/comparison-bc7.md`)

| Observation | RGBA8 fallback, run 177 | BC7 fallback, run 179 |
| --- | ---: | ---: |
| Peak VRAM across the adapter | 15,944 MiB | 11,527 MiB |
| Each of the two sparse color arrays | 1,037 MiB | 429 MiB |
| Captured title screen after launch | 145.3 s | 332.0 s |
| Largest CPU frame sample reported in the timing log | 6.769 s | 35.604 s |
| Successful non-local allocation messages | 1,043 | 0 |
| Free Roam and exit | Acceleration and steering, later `ERROR_DEVICE_LOST` | Acceleration and steering, clean host-requested exit |

Run `179` recorded 76,772 BC7 upload commands and 2,347,171,312 bytes of cumulative BC7 output. Those counts describe upload work across the run. Run 179 residency counters (`dump/mario-kart-world/179-bc7-docked.log`)

### VRAM breakdown from run 181

The diagnostic run sampled live Vulkan device-local allocations grouped by image format, dimensions, creation usage, and allocation label. Near the measured peak in docked Free Roam, the adapter reported **10,932 MiB** and Nixe's allocator reported **10,186.6 MiB** of live suballocations. Vulkan estimated **10,369.6 MiB** for the process. Usage flags describe permitted operations. A color attachment can also be sampled or used for storage. Diagnostic report (`dump/mario-kart-world/vram-diagnostic/report.md`) · Adapter telemetry (`dump/mario-kart-world/181-vram-docked-gpu.csv`)

| Category | Live device-local allocation |
| --- | ---: |
| Images with color attachment usage | 4,519.0 MiB |
| Other block-compressed images | 3,231.2 MiB |
| Two sparse BC7 color arrays | 859.0 MiB |
| Sparse BC6H array | 429.5 MiB |
| Depth and stencil attachments | 812.6 MiB |
| Buffers | 335.3 MiB |

Four dense `R8_UNORM` images at `16384 × 16384` with six mips used 1,365.3 MiB. Four dense `R16G16_UNORM` images at `8192 × 8192` with five mips used another 1,365.3 MiB. Both groups advertise sampled, storage, and color attachment usage. Their exact roles inside the game are still unidentified. The ordinary `BC7_UNORM` and `BC7_SRGB` images together used 2,331.3 MiB. Allocation groups (`dump/mario-kart-world/vram-diagnostic/report.md`)

`R8_UNORM` represents one unsigned normalized byte per texel. A texel is one element of a texture. At `16384 × 16384`, even that single channel takes 256 MiB at the base level, with the measured mipmapped allocation around 341 MiB per image. [Vulkan image formats](https://docs.vulkan.org/spec/latest/chapters/formats.html)

The allocator reserved 10,305.4 MiB in blocks, with 118.8 MiB of unoccupied capacity inside them. The driver estimate exceeded the block reservation by 64.2 MiB. The remaining 562.4 MiB is the gap between the whole-adapter sample and Vulkan's process estimate. The two scopes can include different resources. Allocation accounting (`dump/mario-kart-world/vram-diagnostic/report.md`)

### Shared-path benchmarks

The paired instrumented debug runs used the same hardware, graphics settings, copied saves, initial cache state, and stationary scenes per game. Each comparison used at least 30 seconds of warm-up and two 15-second gameplay windows. The tables in the reports also include p50 and p99 frame times, emulator and busy-thread CPU utilization, adapter utilization, GPU time, and queue, wait, and readback counters. Bring-up comparison (`dump/mario-kart-world/bench/comparison-176.md`) · BC7 comparison (`dump/mario-kart-world/bench/comparison-bc7.md`)

| Workload | Bring-up baseline → pre-BC7 | Pre-BC7 → BC7 | BC7 p95 frame time |
| --- | ---: | ---: | ---: |
| Switch 1 NVN HLE, Celeste, Forsaken City | 54.020 → 53.724 FPS | 53.724 → 53.972 FPS | 20.584 → 20.405 ms |
| Switch 2 NVN2 HLE, Donkey Kong Bananza, Cave-In Site SL10 | 1.196 → 1.229 FPS | 1.229 → 1.229 FPS rounded | 852.338 → 950.695 ms |

Celeste recorded zero BC7 uploads. Bananza recorded 3,331 BC7 uploads across the full session. The timing windows measure renderer behavior as a whole. Bananza GPU time per frame rose from 41.237 to 47.074 ms and adapter utilization rose from 27.292% to 37.545%. Each Bananza window contains roughly 18 or 19 frames, so its upper percentiles are coarse. These debug-build measurements have a different purpose from Mario Kart release performance. BC7 benchmark details (`dump/mario-kart-world/bench/comparison-bc7.md`)

## Validation and remaining questions

- The pre-BC7 build passed 201 Horizon tests, 18 NVN tests, 7 shader folding tests, and 14 selected Vulkan tests. After BC7, 14 focused tests passed on the test setup, including encoded copy edges, sparse tile selection, image eviction, and cropping an ASTC region across source blocks before padding and encoding a partial BC7 block. Core tests (`dump/mario-kart-world/178-core-tests.log`) · Pre-BC7 Vulkan tests (`dump/mario-kart-world/178-vulkan-selected-tests.log`) · BC7 tests (`dump/mario-kart-world/bc7-vulkan-focused.log`)
- The earlier RGBA8 docked run lost its Vulkan device after verified steering. The kernel logged NVIDIA `Xid 109`, `CTX SWITCH TIMEOUT`. Handheld also reproduced device loss. The later BC7 sessions closed on request. The root cause of the earlier device loss and stability across longer sessions remain open. Driver log (`dump/mario-kart-world/177-docked-driver.log`) · Handheld failure (`dump/mario-kart-world/175-decoder-handheld.log`)
- CPU transcode time is a demonstrated startup regression. The current memory savings come with long loading stalls. A matched, same-scene image comparison is still needed to quantify visual loss from the current encoder. Earlier sessions also showed overly dark shadows in some areas. Dummy audio leaves audio output fidelity unverified. Release observations (`dump/mario-kart-world/bench/comparison-bc7.md`)
- The large dense `R8` and `R16G16` allocations merit mapping and producer traces. Current metadata describes dimensions and allowed Vulkan uses. Their guest purpose, the portions populated at a time, and any duplicated backing remain open. Diagnostic snapshot (`dump/mario-kart-world/vram-diagnostic/report.md`)
- Early debug attempts left multiple host processes active and triggered the Linux OOM killer. Later runs used isolated settings, saves, and caches inside bounded transient services on Xvfb. This host RAM failure is separate from the later NVIDIA device timeouts. The local runner and input helper record the setup used to reach the title, press L+R, select Free Roam with Plus, and verify motion. Local runner (`dump/mario-kart-world/run-mkw.sh`) · Xvfb setup (`dump/mario-kart-world/run-xvfb.sh`) · Controller helper (`dump/mario-kart-world/pad.py`)
