# Vulkan shader, descriptor and pipeline ownership

Guest lookup follows Eden's `PipelineCache` and `ShaderCache`. Shared device
layouts and staged compilation follow Lichii at revision
`d17f0eee8befc4de714c16dcd47c9aa1fdbd941b`.

## Lookup and construction

The raw shader cache indexes immutable bytecode hashes and sizes by device address.
Tracked writes invalidate overlapping entries. Graphics pipelines use raw bytecode
hashes and feature-dependent fixed state; compute pipelines additionally key shared
memory and workgroup dimensions. A graphics lookup checks the owner's current
pipeline, its packed transition keys, and then the shared table. Feature-dependent
key prefixes use CityHash and byte comparisons. Pipeline entries remain
owned for the renderer's lifetime.

Current shader facts and the fixed pipeline key belong to the renderer. Channel
changes retain those selections and invalidate the new channel's canonical dirty
bank, native topology and stencil state. A new command buffer invalidates emitted
native state independently of the channel's persistent resource selections.

On a guest miss, the graphics owner records the environment while translating the
shader once into reusable compiler arenas. Those programs directly supply linkage
and SPIR-V emission. The new pipeline owns its Vulkan shader modules,
resource metadata and executable, and references a shared device layout. Construction workers build one complete Vulkan
pipeline; native recording waits for that executable at its ordered bind. Published
results use a lock-free read, and shader errors retain the stage and guest PC.

Static graphics contracts use one compact representation for selection, native
construction and persistence. Mutable guest state and dynamic parameters remain
separate. Dynamically excluded arrays and blend records are absent from static
storage rather than reconstructed as empty heap objects.

Variants sharing deferred emission depend on the first pipeline's CPU phase
in the existing compiler scheduler. Dependents consume no worker or admission budget before that
CPU phase completes. First demand promotes the source as well as the dependent;
cancellation retires the normal pipeline future. Each temporary preparation group
keeps its exact emitted stage/word batch; dependent driver continuations borrow
that published batch without rebuilding it or locking its stages again. Those
groups release raw words after their driver jobs, without pinning a permanent
uncompressed copy. Emitted word allocations move into their immutable shared
owner without a whole-buffer copy.

Dynamic vertex input uses a device-owned, bounded cache of immutable validated
native descriptions. Current LLE selections and recording commands share that
owner. Shader attribute types and geometry bindings derive from the same
observation; only hosts needing static vertex state construct static arrays.
Guest-specific stream and instance rules remain part of the complete cache key.
Pending Ampere graphics selection validates shader inputs before draw admission,
then prepares physical sampled resources only for admitted draws. The validated
observation is consumed directly unless its memory mapping or published write
serial changes.

The tables perform hit detection before translation or construction. Host utility
pipelines belong to their presentation, conversion or readback owners.

All construction workers use one internally synchronized `VkPipelineCache` for the
title. They do not submit work to a Vulkan queue. A single serialization worker
writes persistent records and drains before the final driver-cache checkpoint.

## Layouts and descriptors

Layout keys reflect live dense set-zero bindings, stage visibility and push ranges.
Constant buffers use uniform descriptors and storage buffers use storage descriptors.
Reflection retains combined image/sampler arrays and uniform/storage texel buffers.
Device-owned entries share equivalent descriptor-set layouts, pipeline layouts,
update templates and descriptor index plans. Identity includes expanded binding
order, array elements, descriptor kinds, stages, push ranges and template bind
point/policy. Device-limit checks and Vulkan layout calls occur on a miss.
Descriptor resource origins and access scopes remain independent of shared
Vulkan layout identity. NVN2's draw-local descriptor snapshot shares resolved
metadata between shader-contract validation and resource preparation.
Guest host parameters use the fixed SPIR-V ABI shared with the renderer; draw and
dispatch fill stack constants directly, without interpreting reflected layouts.

Pipeline binding, changed push constants and descriptor updates enter the native
recorder as one ordered configuration. The owner selects changes and retains
resources; the recording worker waits for the executable and emits the grouped
calls. Graphics, compute and host utilities consume the same configuration path.

The command owner captures resolved resources and compact template entries. Its
weak lookup reuses live CPU captures without owning their storage. The Vulkan
recording worker selects the physical set, updates it with the layout-owned
update template, and binds it in command order. CPU captures carry complete
reconstructible data and never retain a physical descriptor set.

Layout allocators share native pools by per-type capacity and grow sets in groups
of sixteen. Sets recycle by their actual last GPU tick, independently of retained
CPU preparations. Before growing, the worker refreshes actual GPU completion and
searches again. Pool exhaustion allocates another pool without submitting or
restarting a draw. Rebinding an old capture after recycling restores its data.
The worker compares its last payload using weak resource identities, so unchanged
bindings reuse their set after GPU completion without pinning staging storage or
matching a destroyed object's recycled handle. Payload metadata reuses its array.

Native pipelines, samplers and descriptor pools have stable renderer ownership.
Recording jobs borrow pipeline references under that ownership instead of cloning
pipeline handles or maintaining per-command identity sets. Object insertion locks
only cold construction. Submission drains before renderer storage is released,
including when recording fails.

Binding captures retain resolved inputs until recording consumes them. Actual
buffer/image retirement protects their physical GPU versions through completion;
stable renderer ownership protects samplers, layouts and descriptor pools. Texel views belong to their buffer and are reused by offset,
range and format. Immutable format capabilities are cached rather than queried
again after an unrelated binding changes. There is no descriptor admission budget,
page-reset loop, historical payload LRU or resource-free invalidation scan.
Resource contents are not a binding identity.
Sampler keys normalize inactive compare/anisotropy fields and include explicit
custom border components/format and reduction state with enabled feature checks.

## Persistence

Each title uses its sixteen-digit lowercase ID beneath `gpu.cache_directory`.
Its active `cache-v<format>-<shader fingerprint>/` directory holds all shader and
pipeline data. The build hashes shader translation sources, artifact encoding and
compiler dependencies. Opening a title removes its unversioned data and obsolete
generations and warns when deleting them. A generation in use by another process
is eligible for cleanup on the next launch after that process exits. The game
repopulates a new generation through normal rendering.

Each generation contains these files:

- `vulkan.bin` stores the pipeline keys and recorded guest environments, including
  the code and constant/descriptor observations required for translation.
- `spirv/` holds content-addressed SDK modules with reflection and per-configuration
  links for each recorded pipeline and render scale. Loading shares restored stages
  across pipeline workers.
- `nvn/` holds linked NVN and NVN2 modules, binding reflection and pipeline recipes.
  Program variants include the shader ISA and texture specialization inputs.
- `vulkan_pipelines.bin` stores the opaque Vulkan driver cache. Its version-one
  Vulkan header, vendor/device IDs and pipeline-cache UUID must match the device.

The environment stream and Vulkan driver blob have explicit renderer versions.
Linked modules and recipes also key the shader recompiler ABI. The renderer
checks content hashes before restoring linked modules. It rebuilds a damaged
module from the guest environment and preserves complete environment records
before an interrupted append.

Startup indexes record keys and offsets. Admitted workers read and verify the
record on the indexed file generation, then restore matching linked stages.
An Ampere linked hit without captured constant words skips control-flow
analysis. Stages with constants still recover precise branch dependencies.
Full Ampere precompilation rebuilds missing or damaged linked stages from
the saved environment and builds every compatible recorded pipeline.

With precompilation disabled, Ampere probes compute and recent graphics
pipelines with `FAIL_ON_PIPELINE_COMPILE_REQUIRED`. A miss keeps the linked
shader and resource bindings until the first draw or dispatch queues a build.
Devices without pipeline creation cache control defer those builds directly.
Older graphics entries keep a key and file offset without retaining the
startup batch's decoded stages. On first use, an in-memory shader pair takes
precedence. Otherwise the renderer reads the indexed linked SPIR-V and checks
the recorded shader queries against live inputs before reusing it. Missing
or incompatible code falls back to live translation and serialization.
Eligible draws and dispatches share a frame wait budget. Required producers
wait for their result.
Runtime misses append their environments when every instruction belongs to the cached code span, as Eden's
`CanBeSerialized` rule requires. Disk jobs consume owned environments without
cloning instruction or constant-buffer maps. Driver checkpoints use Eden's threshold of 128 new pipelines and an
interval of at least 30 seconds, increasing with the previous driver-cache size.
Disk I/O failures are logged and do not change guest execution semantics.

Native resources and descriptor payloads remain retained through CPU recording and
GPU completion. A cache hit never bypasses resource coherence or hazard tracking.

The device policy chooses native scaled formats or integer fetch with shader
conversion, as Eden's `MustEmulateScaledFormats`. The proprietary Qualcomm driver
uses the conversion path; static vertex keys preserve the original numerical
class and emitted shaders consume the same device policy. Native Vulkan format
mapping covers the reference's aliases and packed formats. A combination absent
from the selected reference path fails precisely.

Info logs include the driver-cache byte count and load duration, environment
read/queue duration, and completed pipeline count with total startup duration.
The presentation overlay reports guest stages being translated and pending guest
pipeline builds separately. Loading existing SPIR-V only counts towards a
pipeline build. Each job retires its counter on completion, cancellation or error.
