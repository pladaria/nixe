# Mario Kart World ASTC-to-BC7 encoder tiers

Nixe currently chooses BC1 RGB when it can establish that the source texture is opaque. Other textures that need BC recompression use BC7. BC1 uses 8 bytes per 4×4 block. BC3 and BC7 each use 16 bytes per 4×4 block and support alpha. BC3 was another format considered for this path.

## GPU encoder levels

| `SNX_BC7_FAST` | Search |
| --- | --- |
| `0` | Full search. An exact mode 6 fit ends the search early. |
| `1` | Fast adaptive search. It keeps the mode 6 result when the squared error across the block is at most 256. Larger errors trigger a search of other eligible modes. |
| `2` | Mode 6 search with endpoint refinement. This is the current default. |
| `3` | Mode 6 search using the first endpoint fit. |

Tiers 2 and 3 retain the encoder's separate shortcut for uniform blocks. All four tiers write 16-byte BC7 blocks. They trade encoding time against reconstruction error. Mode 6 is one of the block layouts defined by BC7.

[Tier definitions](../crates/gpu-vulkan/shaders/src/bc7-encode.inc#L57) · [Active tier](../crates/gpu-vulkan/shaders/src/astc-transcode.comp#L24) · [Format selection](../crates/gpu-vulkan/src/residency/decoded_texture.rs)

## Adjusting the tier

Set `SNX_BC7_FAST` in `crates/gpu-vulkan/shaders/src/astc-transcode.comp`. Regenerate the embedded SPIR-V with the pinned SDK using `python3 scripts/build-vulkan-shaders.py --sdk-bin <sdk-bin>`, then rebuild Nixe. [Shader build script](../scripts/build-vulkan-shaders.py)

## Mario Kart World startup benchmark — 2026-11-29

Two valid runs per tier used the same save and cache seed, docked mode, native render scale, a visible X11 window, and PulseAudio. All eight runs reached the first cinematic and closed cleanly. The host was a Ryzen 7 3700X with an RTX 4070 Ti SUPER. The isolated benchmark binary used the same BC1 shader in every run. The tier 1 BC7 shader matched the previous default SPIR-V byte for byte.

The primary comparison uses **961 BC7 conversions per run**, producing 986,804,192 bytes of BC7. Each match had the same ASTC input fingerprint, BC7 format, mip count, output size, region count, and batch count. Repeated uploads are counted as separate conversions. The timed interval covers staging, submission, and GPU completion. The primary comparison omits each format's first conversion, which can include pipeline creation, and subtracts the benchmark's fingerprinting time.

| BC7 tier | Matched BC7 work | All observed BC7 work | Largest matched atlas | Launch to cinematic |
| --- | ---: | ---: | ---: | ---: |
| 0 · Full | 38.64 s | 50.67 s | 1.861 s | 96.6 s |
| 1 · Fast adaptive | 32.22 s | 42.05 s | 1.746 s | 88.0 s |
| 2 · Mode 6 | 5.00 s | 6.77 s | 0.202 s | 53.2 s |
| 3 · First mode 6 fit | 3.21 s | 4.72 s | 0.097 s | 51.3 s |

The table reports medians across the two runs per tier. The largest matched atlas produced 126,670,752 bytes of BC7, about 120.8 MiB. The total observed work varies with the textures requested before the first cinematic capture. Captures were about four seconds apart, so the absolute startup difference between tiers 2 and 3 is smaller than the capture interval.

Tier 2 converted the matched workload **6.4× faster** than tier 1. Tier 3 was **10.0× faster** than tier 1 and saved 1.79 seconds over tier 2 in that workload. The benchmark measures time. A matched-frame image quality comparison remains open.

[Per-run results and atlas timings](../dump/mario-kart-world/bc7-tiers/summary.json) · [SPIR-V hashes](../dump/mario-kart-world/bc7-tiers/spirv.log) · [Benchmark instrumentation](../dump/mario-kart-world/bc7-tiers/benchmark-instrumentation.patch)

The production build with tier 2 reached the first cinematic at 53.5 seconds with an active PulseAudio stream and exited cleanly. Its embedded SPIR-V matches the validated tier 2 benchmark module. [Production run](../dump/mario-kart-world/bc7-mode6-default/mario-after/events.jsonl) · [Production shader validation](../dump/mario-kart-world/bc7-mode6-default/shaders-check.log)

Against the archived tier 1 release control, Celeste measured 59.98 → 60.05 FPS and recorded zero ASTC conversions. Bananza measured 14.68 → 13.66 FPS in the matched stationary scene. Both Bananza runs issued the same 811 BC1 and 5,496 BC7 region uploads over the full session. The FPS result is a comparison of the two complete builds. The two timed windows per title recorded zero shader or pipeline compilations. [Control measurements](../dump/mario-kart-world/bc7-mode6-default/comparison.md)

Orbitals reached the settlement in about 62 seconds from character confirmation with each tier. Both runs recorded zero ASTC conversions. Tier 2 averaged 17.22 FPS in its two stationary windows. The tier 1 run closed at the user's request after reaching gameplay. [Orbitals measurements](../dump/mario-kart-world/bc7-mode6-default/orbitals/comparison.md)
