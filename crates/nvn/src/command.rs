//! Record values in the guest-provided command memory. EndRecording returns a
//! control-memory handle; a submit reads the command bytes as they stand then.
mod block_cache;

use super::*;

use nixe_memory::{DirectWordsComparison, ReadBatch};
use smallvec::SmallVec;

#[derive(Copy, Clone, Debug)]
pub struct Dynamic {
    pub depth_bounds: [f32; 2],
    pub depth_bias: [f32; 3],
    pub line_width: f32,
    pub stencil_ref: [u32; 2],
    pub stencil_compare: [u32; 2],
    pub stencil_write: [u32; 2],
}
impl Default for Dynamic {
    fn default() -> Self {
        Self {
            depth_bounds: [0., 1.],
            depth_bias: [0.; 3],
            line_width: 1.,
            stencil_ref: [0; 2],
            stencil_compare: [u32::MAX; 2],
            stencil_write: [u32::MAX; 2],
        }
    }
}
/// Immutable pipeline inputs shared by draws until the queue selects different state.
#[derive(Clone, Default, Debug, PartialEq, Eq, Hash)]
pub struct DrawPipeline {
    pub shaders: SmallVec<[Shader; 2]>,
    pub streams: SmallVec<[VertexStream; 2]>,
    pub attributes: SmallVec<[u32; 4]>,
    pub primitive: u32,
    pub primitive_restart: Option<u32>,
    pub indirect_count: bool,
    pub mesh_tasks: bool,
    pub upper_left: bool,
    pub minus_one_to_one: bool,
    pub samples: u32,
    pub viewport_count: u8,
    pub color_formats: SmallVec<[Option<u16>; 1]>,
    pub depth_format: Option<u16>,
    pub raster: RasterState,
    pub shapes: Arc<[TextureShape]>,
}
#[derive(Clone, Debug, Default)]
pub struct Attachments {
    pub colors: SmallVec<[Option<Texture>; 1]>,
    pub depth: Option<Texture>,
}
#[derive(Debug, Copy, Clone)]
pub struct Viewport {
    pub rect: [f32; 4],
    pub depth: [f32; 2],
    pub scissor: [i32; 4],
}
impl Default for Viewport {
    fn default() -> Self {
        Self {
            rect: [0., 0., 1., 1.],
            depth: [0., 1.],
            scissor: [0; 4],
        }
    }
}
#[derive(Debug)]
pub struct Draw<'a> {
    pub pipeline: &'a Arc<DrawPipeline>,
    pub dynamic: Dynamic,
    pub bindings: Bindings<'a>,
    pub attachments: &'a Arc<Attachments>,
    pub flip_y: bool,
    pub viewports: &'a [Viewport],
    pub blend_color: [f32; 4],
    pub indices: Option<(u32, u64, i32)>,
    pub indirect: Option<u64>,
    pub indirect_count: Option<IndirectCount>,

    pub vertices: &'a [(u32, Range)],

    pub first: u32,
    pub count: u32,
    pub first_instance: u32,
    pub instances: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct IndirectCount {
    pub address: std::num::NonZeroU64,
    pub max: u32,
    pub stride: u32,
}
impl std::ops::Deref for Draw<'_> {
    type Target = DrawPipeline;
    fn deref(&self) -> &DrawPipeline {
        self.pipeline
    }
}
impl Draw<'_> {
    pub fn extent(&self) -> [u32; 2] {
        self.attachments
            .colors
            .iter()
            .flatten()
            .chain(self.attachments.depth.iter())
            .map(|t| t.view_extent())
            .reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1])])
            .unwrap_or_else(|| {
                [
                    (self.viewports[0].rect[0] + self.viewports[0].rect[2])
                        .ceil()
                        .max(1.) as u32,
                    (self.viewports[0].rect[1] + self.viewports[0].rect[3])
                        .ceil()
                        .max(1.) as u32,
                ]
            })
    }
}
#[derive(Debug)]
pub enum Operation<'a> {
    ClearImage {
        texture: Texture,
        region: [u32; 6],
        color: [f32; 4],
        mask: u32,
    },
    CopyImages {
        textures: [Texture; 2],
        regions: [[u32; 6]; 2],
        flags: u32,
    },
    CopyBufferImage {
        buffer: u64,
        texture: Texture,
        region: [u32; 6],
        flags: u32,
        strides: CopyStrides,
        upload: bool,
    },
    Dispatch {
        shader: Shader,
        groups: Dispatch,
        bindings: Bindings<'a>,
    },
    ClearBuffer {
        address: u64,
        bytes: u64,
        value: u32,
    },
    CopyBuffer {
        source: u64,
        destination: u64,
        bytes: u64,
    },
    FenceSync(bool),
    WaitEvent {
        address: u64,
        mode: u32,
        value: u32,
    },
    SignalEvent {
        address: u64,
        mode: u32,
        value: u32,
        location: u32,
        flags: u32,
    },
    ResetCounter(u32),
    Report {
        kind: u32,
        address: u64,
    },
    RenderEnable {
        mode: u32,
        address: u64,
    },
    Update {
        address: u64,
        bytes: &'a [u8],
    },
    Barrier(u32),
    Clear {
        target: Texture,
        scissor: [i32; 4],
        color: [f32; 4],
        mask: u32,
    },
    ClearDepth {
        target: Texture,
        scissor: [i32; 4],
        depth: Option<f32>,
        stencil: u8,
        mask: u8,
    },
    Draw(Draw<'a>),
}

#[derive(Clone, Copy, Debug)]
pub enum Dispatch {
    Direct([u32; 3]),
    Indirect(u64),
}

fn is_dispatch(tag: u32) -> bool {
    matches!(tag, op::DISPATCH | op::DISPATCH_INDIRECT)
}

fn is_mesh_draw(tag: u32) -> bool {
    matches!(tag, op::MESH_TASKS | op::MESH_TASKS_INDIRECT)
}

fn uses_bindings(tag: u32) -> bool {
    is_dispatch(tag)
        || is_mesh_draw(tag)
        || matches!(
            tag,
            op::DRAW
                | op::INDEXED
                | op::INDEXED_INDIRECT
                | op::INDEXED_INDIRECT_COUNT
                | op::ARRAYS_INDIRECT_COUNT
        )
}
#[derive(Debug)]
struct BindingRun {
    bindings: bindings::CapturedBindings,
    uses: usize,
}
#[derive(Debug)]
struct CommandBlock {
    words: Vec<u64>,
    end: usize,
    capture_offsets: Vec<u32>,
}
impl CommandBlock {
    fn new(words: Vec<u64>, called: bool) -> Result<Self> {
        let mut block = Self {
            words,
            end: 0,
            capture_offsets: Vec::new(),
        };
        block.index_records(called)?;
        Ok(block)
    }

    fn index_records(&mut self, called: bool) -> Result<()> {
        let mut end = self.words.len();
        self.capture_offsets.clear();
        let mut index = 0;
        while index < end {
            let header = self.words[index];
            let next = index + 1 + record_words(header);
            if next > end {
                if !called {
                    return Err("truncated NVN command record".into());
                }
                // @SIMPLIFICATION A called range ending inside a replacement
                // record executes only its complete prefix.
                // https://github.com/seedds/nxnative/blob/a366365/docs/reference/nvn-objects.md#a-called-recording-recorded-over-before-its-caller-is-submitted
                end = index;
                break;
            }
            if needs_capture(record_tag(header)) {
                self.capture_offsets.push(index as u32);
            }
            if called {
                // A called range remains a span of bytes if re-recorded. Its new
                // commands can begin at different offsets than the original.
                index = next;
            } else {
                let skip = (header >> 32) as usize;
                if skip == 0 {
                    break;
                }
                index += skip;
                if index < next || index >= end {
                    return Err("invalid NVN capture offset".into());
                }
            }
        }
        self.end = end;
        Ok(())
    }
}
/// Immutable words and submit-visible descriptors for the graphics owner.
#[derive(Debug, Default)]
pub struct Submission {
    pub pool_bounds: Arc<PoolBounds>,
    blocks: SmallVec<[Arc<CommandBlock>; 4]>,
    retained_bytes: usize,
    captures: Vec<BindingRun>,
    upper_left: bool,
    minus_one_to_one: bool,
    pub(crate) sync_addresses: Vec<u64>,
    fences: PendingFences,
    pub(crate) descriptors: Option<Arc<DescriptorRegistry>>,
}
impl Submission {
    pub(crate) fn new(
        upper_left: bool,
        minus_one_to_one: bool,
        pool_bounds: Arc<PoolBounds>,
    ) -> Self {
        Self {
            upper_left,
            minus_one_to_one,
            pool_bounds,
            blocks: SmallVec::new(),
            captures: Vec::new(),
            retained_bytes: 0,
            sync_addresses: Vec::new(),
            fences: PendingFences::default(),
            descriptors: None,
        }
    }
    pub(crate) fn fence_slot(&mut self, address: u64) -> Arc<crate::Fence> {
        let fence = Arc::new(crate::Fence::default());
        self.fences.0.push(Some(fence.clone()));
        debug_assert_eq!(self.sync_addresses[self.fences.0.len() - 1], address);
        fence
    }

    pub fn next_fence(&mut self, cursor: &mut SubmissionCursor) -> Option<Arc<crate::Fence>> {
        let fence = self.fences.0.get_mut(cursor.fence)?.take()?;
        cursor.fence += 1;
        Some(fence)
    }
    #[cfg(feature = "execution-trace")]
    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }
    pub fn allocation_bytes(&self) -> usize {
        self.retained_bytes + self.captures.capacity() * size_of::<BindingRun>()
    }
    pub fn next_record(&self, cursor: &mut SubmissionCursor) -> Option<Result<Record<'_>>> {
        let mut block = self.blocks.get(cursor.block)?;
        while cursor.word == block.end {
            cursor.word = 0;
            cursor.block += 1;
            block = self.blocks.get(cursor.block)?;
        }
        let (&h, tail) = block.words[cursor.word..block.end].split_first()?;
        let Some(args) = tail.get(..record_words(h)) else {
            cursor.word = block.end;
            return Some(Err("truncated NVN command record".into()));
        };
        cursor.word += args.len() + 1;
        let tag = record_tag(h);
        let bindings = if uses_bindings(tag) {
            let Some(run) = self.captures.get(cursor.binding_run) else {
                return Some(Err("missing submit-visible NVN bindings".into()));
            };
            cursor.binding_use += 1;
            if cursor.binding_use == run.uses {
                cursor.binding_run += 1;
                cursor.binding_use = 0;
            }
            Some(&run.bindings)
        } else {
            None
        };
        Some(Ok(Record {
            tag,
            args,
            bindings,
        }))
    }
}

#[derive(Debug, Default)]
struct PendingFences(Vec<Option<Arc<crate::Fence>>>);

impl Drop for PendingFences {
    fn drop(&mut self) {
        for fence in self.0.iter().flatten() {
            fence.signal(Err("GPU owner stopped before executing NVN fence".into()));
        }
    }
}

#[derive(Default)]
pub struct SubmissionCursor {
    block: usize,
    word: usize,
    binding_run: usize,
    binding_use: usize,
    fence: usize,
}

pub struct Record<'a> {
    tag: u32,
    args: &'a [u64],
    bindings: Option<&'a bindings::CapturedBindings>,
}
#[derive(Default)]
pub(crate) struct Capture {
    bindings: [bindings::BindingState; 2],
    shaders: SmallVec<[Shader; 2]>,
    mesh_tasks: bool,
    blocks: block_cache::Blocks,
    #[cfg(feature = "execution-trace")]
    capture_counts: [u64; 4],
    #[cfg(feature = "execution-trace")]
    diagnostics: ListDiagnostics,
    texture_pool: DescriptorPool,
    sampler_pool: DescriptorPool,
}
#[cfg(feature = "execution-trace")]
#[derive(Default)]
struct ListDiagnostics {
    evicted: std::collections::HashSet<ControlEntry>,
    // attempted comparison bytes, first-seen misses, modified, evicted, coherent, evictions
    counts: [u64; 6],
    recycled: u64,
}

#[cfg(feature = "execution-trace")]
impl ListDiagnostics {
    fn record_miss(&mut self, key: ControlEntry, comparison: Option<DirectWordsComparison>) {
        let index = match comparison {
            Some(DirectWordsComparison::Different) => 2,
            Some(DirectWordsComparison::NeedsCoherentRead) => 4,
            None if self.evicted.remove(&key) => 3,
            None => 1,
            Some(DirectWordsComparison::Equal) => return,
        };
        self.counts[index] += 1;
    }

    fn note_eviction(&mut self, key: ControlEntry) {
        self.counts[5] += 1;
        if self.evicted.len() < 131_072 {
            self.evicted.insert(key);
        }
    }

    fn trace(&mut self) {
        let [compared, first, modified, evicted, coherent, removals] =
            std::mem::take(&mut self.counts);
        nixe_memory::trace::detail_event("nvn_list_comparison", compared, coherent, removals);
        nixe_memory::trace::detail_event("nvn_list_misses", first, modified, evicted);
        if self.recycled != 0 {
            nixe_memory::trace::detail_event(
                "nvn_recycled_blocks",
                std::mem::take(&mut self.recycled),
                0,
                0,
            );
        }
    }
}
impl Capture {
    #[cfg(feature = "execution-trace")]
    pub(crate) fn trace_submit(&mut self, blocks: usize) {
        let [copied, visited, reused, hits] = std::mem::take(&mut self.capture_counts);
        nixe_memory::trace::event("nvn_command_capture", copied, visited, blocks as u64);
        nixe_memory::trace::event("nvn_command_reuse", reused, hits, 0);
        self.diagnostics.trace();
    }
    pub(crate) fn list(
        &mut self,
        c: &Call,
        reader: &mut ReadBatch<'_>,
        handle: u64,
        batch: &mut Submission,
    ) -> Result<()> {
        #[cfg(feature = "execution-trace")]
        let detailed = nixe_memory::trace::detailed_active();
        let mut at = handle;
        loop {
            let entry: ControlEntry = memory::read_batched(reader, at)?;
            if let Some(target) = entry.link_target() {
                at = target;
                continue;
            }
            let address = entry.address();
            let bytes = entry.bytes();
            if bytes > MAX_COMMAND_RANGE_BYTES {
                return Err(format!(
                    "invalid NVN control entry at {at:#x} in list {handle:#x}: address={address:#x} bytes={bytes:#x}"
                ).into());
            }
            if bytes != 0 {
                let key = entry.without_end();
                let previous = self.blocks.index(&key);
                let comparison = previous
                    .map(|index| {
                        let block = self.blocks.block(index);
                        reader.compare_words(
                            nixe_memory::GuestVirtualAddress::new(address),
                            &block.words,
                        )
                    })
                    .transpose()
                    .map_err(|e| e.to_string())?;
                #[cfg(feature = "execution-trace")]
                if detailed && comparison.is_some() {
                    self.diagnostics.counts[0] += bytes;
                }
                let block = if let Some(index) = previous
                    && comparison == Some(DirectWordsComparison::Equal)
                {
                    #[cfg(feature = "execution-trace")]
                    {
                        self.capture_counts[2] += bytes;
                        self.capture_counts[3] += 1;
                    }
                    self.blocks.use_block(index)
                } else {
                    #[cfg(feature = "execution-trace")]
                    {
                        self.capture_counts[0] += bytes;
                        if detailed {
                            self.diagnostics.record_miss(key, comparison);
                        }
                    }
                    let called = entry.is_called();
                    let mut evicted = |_evicted| {
                        #[cfg(feature = "execution-trace")]
                        if detailed {
                            self.diagnostics.note_eviction(_evicted);
                        }
                    };
                    let recycled = if let Some(index) = previous {
                        self.blocks.refresh(
                            index,
                            |block| {
                                memory::read_batched_bytes(
                                    reader,
                                    address,
                                    bytemuck::cast_slice_mut(&mut block.words),
                                )?;
                                block.index_records(called)
                            },
                            &mut evicted,
                        )?
                    } else {
                        None
                    };
                    if let Some(block) = recycled {
                        #[cfg(feature = "execution-trace")]
                        if detailed {
                            self.diagnostics.recycled += 1;
                        }
                        block
                    } else {
                        let mut words = vec![0; bytes as usize / 8];
                        memory::read_batched_bytes(
                            reader,
                            address,
                            bytemuck::cast_slice_mut(&mut words),
                        )?;
                        let block = Arc::new(CommandBlock::new(words, called)?);
                        self.blocks.insert(key, previous, block.clone(), evicted);
                        block
                    }
                };
                for &index in &block.capture_offsets {
                    let i = index as usize;
                    let header = block.words[i];
                    if record_tag(header) == op::FENCE_SYNC {
                        if record_words(header) != 2 {
                            return Err("invalid NVN sync record".into());
                        }
                        batch.sync_addresses.push(block.words[i + 1]);
                        continue;
                    }
                    self.observe_record(
                        c,
                        reader,
                        record_tag(header),
                        &block.words[i + 1..i + 1 + record_words(header)],
                        &mut batch.captures,
                    )?;
                }
                batch.retained_bytes += bytes as usize;
                batch.blocks.push(block);
            }
            if entry.is_end() {
                return Ok(());
            }
            at += CONTROL_SIZE;
        }
    }
    fn observe_record(
        &mut self,
        c: &Call,
        reader: &mut ReadBatch<'_>,
        op: u32,
        w: &[u64],
        captures: &mut Vec<BindingRun>,
    ) -> Result<()> {
        #[cfg(feature = "execution-trace")]
        {
            self.capture_counts[1] += 1;
        }
        let n = w.len();
        match op {
            op::SAMPLER_POOL | op::TEXTURE_POOL if n == 3 => {
                let pool = if op == op::SAMPLER_POOL {
                    &mut self.sampler_pool
                } else {
                    &mut self.texture_pool
                };
                let next = DescriptorPool::new(w[0], w[1] as u32);
                if (pool.base, pool.count) != (next.base, next.count) {
                    *pool = next;
                    for bindings in &mut self.bindings {
                        bindings.pool_changed();
                    }
                }
            }
            op::DEFERRED if n == 4 => {
                let stage = w[0] as u32;
                let first = w[1] as u32;
                for i in 0..w[2] as u32 {
                    let handle = memory::read_batched(reader, w[3] + 8 * u64::from(i))?;
                    self.bindings[usize::from(stage == 5)].bind_texture(stage, first + i, handle);
                }
            }
            op::TEXTURE if n == 2 => {
                let stage = w[0] as u32;
                self.bindings[usize::from(stage == 5)].bind_texture(
                    stage,
                    (w[0] >> 32) as u32,
                    w[1],
                );
            }
            op::TEXTURES if n >= 2 => {
                let stage = w[0] as u32;
                let first = (w[0] >> 32) as u32;
                let bindings = &mut self.bindings[usize::from(stage == 5)];
                for (index, &handle) in w[1..].iter().enumerate() {
                    bindings.bind_texture(stage, first + index as u32, handle);
                }
            }
            op::PROGRAM if n >= 1 && (n - 1).is_multiple_of(size_of::<Shader>() / 8) => {
                select_stages(&mut self.shaders, w);
                self.bindings[0].select_shaders(graphics_stages(&self.shaders, self.mesh_tasks));
                self.bindings[1]
                    .select_shaders(self.shaders.iter().copied().filter(|s| s.stage == 5));
            }
            op if uses_bindings(op) => {
                if !is_dispatch(op) && self.mesh_tasks != is_mesh_draw(op) {
                    self.mesh_tasks = is_mesh_draw(op);
                    self.bindings[0]
                        .select_shaders(graphics_stages(&self.shaders, self.mesh_tasks));
                }
                let current = self.bindings[usize::from(is_dispatch(op))].snapshot(
                    c,
                    reader,
                    self.texture_pool,
                    self.sampler_pool,
                )?;
                if let Some(last) = captures.last_mut()
                    && current.same_selection(&last.bindings)
                {
                    last.uses += 1;
                } else {
                    captures.push(BindingRun {
                        bindings: current.clone(),
                        uses: 1,
                    });
                }
            }
            _ => {}
        }
        Ok(())
    }
}
fn select_stages(shaders: &mut SmallVec<[Shader; 2]>, w: &[u64]) {
    shaders.retain(|s| w[0] & (1 << s.stage) == 0);
    shaders.extend(
        bytemuck::cast_slice::<u64, Shader>(&w[1..])
            .iter()
            .filter(|s| w[0] & (1 << s.stage) != 0)
            .copied(),
    );
    shaders.sort_by_key(|s| s.stage);
}

fn graphics_stages(shaders: &[Shader], mesh: bool) -> impl Iterator<Item = Shader> + Clone + '_ {
    shaders.iter().copied().filter(move |s| {
        if mesh {
            matches!(s.stage, 1 | AmpereShader::TASK | AmpereShader::MESH)
        } else {
            s.stage < 5
        }
    })
}

#[derive(Default)]
pub struct CommandState {
    attachments: Arc<Attachments>,
    raster: RasterState,
    dynamic: Dynamic,
    buffers: [bindings::BufferState; 2],
    flip_y: bool,
    pipeline: Arc<DrawPipeline>,
    viewports: [Viewport; 16],
    blend_color: [f32; 4],
    primitive_restart: Option<u32>,

    shaders: SmallVec<[Shader; 2]>,
    vertices: Vec<(u32, Range)>,
    bindless: Option<bindings::BindlessState>,
}
impl CommandState {
    pub fn new(submission: &Submission) -> Self {
        // The queue initializes the clip mode and the viewport Z registers separately.
        let transform = if submission.minus_one_to_one {
            DepthTransform {
                scale: 1.,
                translate: 0.5,
            }
        } else {
            DepthTransform {
                scale: 0.5,
                translate: 0.,
            }
        };
        Self {
            bindless: submission
                .descriptors
                .as_ref()
                .map(|registry| bindings::BindlessState {
                    registry: registry.clone(),
                    pools: [DescriptorPool::default(); 2],
                }),
            pipeline: Arc::new(DrawPipeline {
                upper_left: submission.upper_left,
                minus_one_to_one: submission.minus_one_to_one,
                samples: 1,
                viewport_count: 1,
                ..Default::default()
            }),
            viewports: [Viewport {
                depth: transform.viewport_range(submission.minus_one_to_one),
                ..Viewport::default()
            }; 16],
            ..Default::default()
        }
    }
    pub fn apply<'a>(&'a mut self, record: Record<'a>) -> Result<Option<Operation<'a>>> {
        let Record {
            tag: op,
            args: w,
            bindings,
        } = record;
        let n = w.len();
        match op {
            op::PRIMITIVE_RESTART if n == 1 => {
                self.primitive_restart = (w[0] as u32 != 0).then_some((w[0] >> 32) as u32);
            }
            op::CLEAR_IMAGE if n == size_of::<Texture>() / 8 + 6 => {
                let (texture, tail) = w.split_at(size_of::<Texture>() / 8);
                return Ok(Some(Operation::ClearImage {
                    texture: bytemuck::pod_read_unaligned(bytemuck::cast_slice(texture)),
                    region: bytemuck::cast([tail[0], tail[1], tail[2]]),
                    color: bytemuck::cast([tail[3], tail[4]]),
                    mask: tail[5] as u32,
                }));
            }
            op::COPY_IMAGES if n == 2 * size_of::<Texture>() / 8 + 7 => {
                let (textures, tail) = w.split_at(2 * size_of::<Texture>() / 8);
                return Ok(Some(Operation::CopyImages {
                    textures: bytemuck::pod_read_unaligned(bytemuck::cast_slice(textures)),
                    regions: bytemuck::pod_read_unaligned(bytemuck::cast_slice(&tail[..6])),
                    flags: tail[6] as u32,
                }));
            }
            op::COPY_BUFFER_TO_TEXTURE | op::COPY_TEXTURE_TO_BUFFER
                if matches!(n.checked_sub(5 + size_of::<Texture>() / 8), Some(0 | 1)) =>
            {
                let end = 2 + size_of::<Texture>() / 8;
                let texture = bytemuck::pod_read_unaligned(bytemuck::cast_slice(&w[2..end]));
                let region = bytemuck::pod_read_unaligned(bytemuck::cast_slice(&w[end..end + 3]));
                let strides = w
                    .get(end + 3)
                    .copied()
                    .map_or_else(CopyStrides::default, bytemuck::cast);
                return Ok(Some(Operation::CopyBufferImage {
                    buffer: w[0],
                    texture,
                    region,
                    flags: w[1] as u32,
                    strides,
                    upload: op == op::COPY_BUFFER_TO_TEXTURE,
                }));
            }
            op::DISPATCH | op::DISPATCH_INDIRECT
                if (op == op::DISPATCH && n == 3) || (op == op::DISPATCH_INDIRECT && n == 1) =>
            {
                let shader = *self
                    .shaders
                    .iter()
                    .find(|s| s.stage == 5)
                    .ok_or("dispatch without compute program")?;
                return Ok(Some(Operation::Dispatch {
                    shader,
                    groups: if op == op::DISPATCH_INDIRECT {
                        Dispatch::Indirect(w[0])
                    } else {
                        Dispatch::Direct(std::array::from_fn(|i| w[i] as u32))
                    },
                    bindings: Bindings {
                        textures: bindings.unwrap(),
                        buffers: &self.buffers[1],
                        bindless: self.bindless.as_ref().map(bindings::BindlessState::pools),
                    },
                }));
            }
            op::CLEAR_BUFFER if n == 3 => {
                if w[1] != 0 {
                    return Ok(Some(Operation::ClearBuffer {
                        address: w[0],
                        bytes: w[1],
                        value: w[2] as u32,
                    }));
                }
            }
            op::COPY_BUFFER if n == 3 => {
                return Ok(Some(Operation::CopyBuffer {
                    source: w[0],
                    destination: w[1],
                    bytes: w[2],
                }));
            }
            op::FENCE_SYNC if n == 2 => return Ok(Some(Operation::FenceSync(w[1] != 0))),
            op::WAIT_SYNC if n == 1 => {
                // The Sync's producer is already on the same ordered Vulkan
                // queue. Retain memory ordering without waiting on the CPU.
                return Ok(Some(Operation::Barrier(0x10f)));
            }
            op::WAIT_EVENT if n == 2 => {
                return Ok(Some(Operation::WaitEvent {
                    address: w[0],
                    mode: w[1] as u32,
                    value: (w[1] >> 32) as u32,
                }));
            }
            op::SIGNAL_EVENT if n == 3 => {
                return Ok(Some(Operation::SignalEvent {
                    address: w[0],
                    mode: w[1] as u32,
                    value: (w[1] >> 32) as u32,
                    location: w[2] as u32,
                    flags: (w[2] >> 32) as u32,
                }));
            }
            op::PUSH_CONSTANTS if n >= 2 && (w[1] >> 32).div_ceil(8) == (n - 2) as u64 => {
                let engine = (w[0] >> 32) as usize;
                self.buffers
                    .get_mut(engine)
                    .ok_or("invalid NVN2 constant engine")?
                    .push_constants(
                        w[0] as u32 as usize,
                        w[1] as u32 as usize,
                        &bytemuck::cast_slice(&w[2..])[..(w[1] >> 32) as usize],
                    )?;
            }
            op::RESET_COUNTER if n == 1 => return Ok(Some(Operation::ResetCounter(w[0] as u32))),
            op::REPORT if n == 2 => {
                return Ok(Some(Operation::Report {
                    kind: w[0] as u32,
                    address: w[1],
                }));
            }
            op::CONDITION if n == 2 => {
                return Ok(Some(Operation::RenderEnable {
                    mode: w[0] as u32,
                    address: w[1],
                }));
            }
            op::UPDATE if n >= 2 && w[1].div_ceil(8) == (n - 2) as u64 => {
                return Ok(Some(Operation::Update {
                    address: w[0],
                    bytes: &bytemuck::cast_slice(&w[2..])[..w[1] as usize],
                }));
            }
            op::TARGETS
                if n != 0
                    && n.is_multiple_of(size_of::<Texture>() / 8)
                    && n <= 9 * size_of::<Texture>() / 8 =>
            {
                let (depth, colors) = bytemuck::cast_slice::<u64, Texture>(w)
                    .split_first()
                    .unwrap();
                let depth = (depth.address != 0).then_some(*depth);
                let n = colors
                    .iter()
                    .rposition(|t| t.address != 0)
                    .map_or(0, |i| i + 1);
                let colors = colors[..n].iter().map(|t| (t.address != 0).then_some(*t));
                if depth == self.attachments.depth
                    && colors.clone().eq(self.attachments.colors.iter().copied())
                {
                    return Ok(None);
                }
                let targets = Arc::make_mut(&mut self.attachments);
                targets.depth = depth;
                targets.colors.clear();
                targets.colors.extend(colors);
                let samples = targets
                    .colors
                    .iter()
                    .flatten()
                    .chain(depth.iter())
                    .next()
                    .map_or(1, |t| t.samples.max(1));
                let depth = depth.map(|t| t.format);
                let formats = targets.colors.iter().map(|t| t.map(|t| t.format));
                if self.pipeline.samples != samples
                    || self.pipeline.depth_format != depth
                    || !formats
                        .clone()
                        .eq(self.pipeline.color_formats.iter().copied())
                {
                    let pipeline = Arc::make_mut(&mut self.pipeline);
                    pipeline.samples = samples;
                    pipeline.depth_format = depth;
                    pipeline.color_formats.clear();
                    pipeline.color_formats.extend(formats);
                }
            }
            op::BLEND if n == 1 => {
                let blend = w[0].to_le_bytes();
                *self
                    .raster
                    .blend
                    .get_mut(usize::from(blend[0]))
                    .ok_or("invalid blend target")? = blend;
            }
            op::COLOR if n == 1 => {
                self.raster.blend_enable = w[0] as u32 & 255;
                self.raster.logic = (w[0] >> 8) as u8;
                self.raster.alpha_test = (w[0] >> 16) as u8;
            }
            op::ALPHA_REF if n == 1 => self.raster.alpha_ref = w[0] as u32,
            op::MASK if n == 1 => self.raster.channel_mask = w[0] as u32,
            op::POLY if n == 1 => self.raster.polygon = (w[0] as u32).to_le_bytes(),
            op::DEPTH if n == 1 => {
                self.raster.depth = (w[0] as u32).to_le_bytes();
                self.raster.stencil = bytemuck::cast((w[0] >> 32) as u32);
            }
            op::MULTISAMPLE if n == 1 => self.raster.multisample = w[0] as u32,
            op::CLAMP if n == 1 => self.raster.depth_clamp = w[0] as u8 != 0,
            op::DISCARD if n == 1 => self.raster.raster_discard = w[0] as u8 != 0,
            op::BOUNDS if n == 2 => {
                self.raster.depth_bounds = w[0] as u8 != 0;
                self.dynamic.depth_bounds = bytemuck::cast(w[1]);
            }
            op::LINE if n == 1 => self.dynamic.line_width = f32::from_bits(w[0] as u32),
            op::POINT if n == 1 => self.raster.point_size = w[0] as u32,
            op::OFFSET if n == 2 => {
                let [units, clamp]: [f32; 2] = bytemuck::cast(w[0]);
                self.dynamic.depth_bias = [units, clamp, f32::from_bits(w[1] as u32)]
            }
            op::REF | op::WRITE_MASK | op::COMPARE_MASK if n == 2 => {
                let values = match op {
                    op::REF => &mut self.dynamic.stencil_ref,
                    op::WRITE_MASK => &mut self.dynamic.stencil_write,
                    _ => &mut self.dynamic.stencil_compare,
                };
                for (i, v) in values.iter_mut().enumerate() {
                    if w[0] & (1 << i) != 0 {
                        *v = w[1] as u32
                    }
                }
            }
            op::CONSERVATIVE if n == 1 => self.raster.conservative_raster = w[0] as u8 != 0,
            op::DEPTH_RANGE if n == 1 => {
                self.viewports[0].depth = bytemuck::cast::<_, DepthTransform>(w[0])
                    .viewport_range(self.pipeline.minus_one_to_one);
            }
            op::VIEWPORTS | op::SCISSORS | op::DEPTH_RANGES if n >= 1 => {
                let stride = if op == op::DEPTH_RANGES { 1 } else { 2 };
                let first = w[0] as usize;
                let count = (n - 1) / stride;
                let end = first
                    .checked_add(count)
                    .filter(|&end| end <= 16 && (n - 1).is_multiple_of(stride))
                    .ok_or("invalid viewport range")?;
                if end > usize::from(self.pipeline.viewport_count) {
                    Arc::make_mut(&mut self.pipeline).viewport_count = end as u8;
                }
                for (viewport, words) in self.viewports[first..end]
                    .iter_mut()
                    .zip(w[1..].chunks_exact(stride))
                {
                    match op {
                        op::VIEWPORTS => viewport.rect = bytemuck::cast([words[0], words[1]]),
                        op::SCISSORS => viewport.scissor = bytemuck::cast([words[0], words[1]]),
                        _ => {
                            viewport.depth = bytemuck::cast::<_, DepthTransform>(words[0])
                                .viewport_range(self.pipeline.minus_one_to_one);
                        }
                    }
                }
            }
            op::SWIZZLES if n == 1 => self.flip_y = w[0] != 0,
            op::BLEND_COLOR if n == 2 => self.blend_color = bytemuck::cast([w[0], w[1]]),
            op::CLEAR_DEPTH if n == 4 => {
                if let Some(target) = self.attachments.depth {
                    return Ok(Some(Operation::ClearDepth {
                        target,
                        scissor: self.viewports[0].scissor,
                        depth: (w[1] as u8 != 0).then(|| f32::from_bits(w[0] as u32)),
                        stencil: w[2] as u8,
                        mask: w[3] as u8,
                    }));
                }
            }
            op::VIEWPORT if n == 2 => {
                self.viewports[0].rect =
                    bytemuck::cast::<_, [i32; 4]>([w[0], w[1]]).map(|v| v as f32)
            }
            op::SCISSOR if n == 2 => self.viewports[0].scissor = bytemuck::cast([w[0], w[1]]),
            op::BARRIER if n == 1 => return Ok(Some(Operation::Barrier(w[0] as u32))),
            op::CLEAR if n == 4 && w[0] < 8 => {
                if let Some(&Some(target)) = self.attachments.colors.get(w[0] as usize) {
                    return Ok(Some(Operation::Clear {
                        target,
                        scissor: self.viewports[0].scissor,
                        color: bytemuck::cast([w[1], w[2]]),
                        mask: w[3] as u32,
                    }));
                }
            }
            op::PROGRAM if n >= 1 && (n - 1).is_multiple_of(size_of::<Shader>() / 8) => {
                select_stages(&mut self.shaders, w);
                let graphics = graphics_stages(&self.shaders, self.pipeline.mesh_tasks);
                if !graphics.clone().eq(self.pipeline.shaders.iter().copied()) {
                    let pipeline = Arc::make_mut(&mut self.pipeline);
                    pipeline.shaders.clear();
                    pipeline.shaders.extend(graphics);
                }
            }
            op::ATTRIBUTES if n > 0 && w[0] <= 32 && n == 1 + (w[0] as usize).div_ceil(2) => {
                let values = &bytemuck::cast_slice(&w[1..n])[..w[0] as usize];
                if self.pipeline.attributes.as_slice() != values {
                    let pipeline = Arc::make_mut(&mut self.pipeline);
                    pipeline.attributes.clear();
                    pipeline.attributes.extend_from_slice(values);
                }
            }
            op::STREAMS if n > 0 && w[0] <= 32 && n == 1 + w[0] as usize => {
                let values = bytemuck::cast_slice(&w[1..n]);
                if self.pipeline.streams.as_slice() != values {
                    let pipeline = Arc::make_mut(&mut self.pipeline);
                    pipeline.streams.clear();
                    pipeline.streams.extend_from_slice(values);
                }
            }
            op::VERTEX if n == 3 => {
                let item = (
                    w[0] as u32,
                    Range {
                        address: w[1],
                        size: w[2],
                    },
                );
                match self.vertices.iter().position(|v| v.0 == item.0) {
                    Some(i) if self.vertices[i] == item => {}
                    Some(i) => self.vertices[i] = item,
                    None => self.vertices.push(item),
                }
            }
            op::UNIFORM | op::STORAGE if n >= 3 && n % 2 == 1 => {
                let stage = w[0] as u32;
                let first = (w[0] >> 32) as u32;
                let buffers = &mut self.buffers[usize::from(stage == 5)];
                for (i, pair) in w[1..].chunks_exact(2).enumerate() {
                    let mut range = Range {
                        address: pair[0],
                        size: u64::from(pair[1] as u32),
                    };
                    if op == op::UNIFORM && stage != 5 {
                        // Graphics constant banks encode their extent in 256-byte units.
                        range.size = u64::from((pair[1] as u32).wrapping_add(255) & !255);
                        if range.size == 0 {
                            range.address = 0;
                        }
                    }
                    buffers.bind(op == op::STORAGE, stage, first + i as u32, range)?;
                }
            }
            op::SAMPLER_POOL | op::TEXTURE_POOL if n == 3 => {
                if let Some(state) = &mut self.bindless {
                    let slot = usize::from(op == op::SAMPLER_POOL);
                    state.pools[slot] = DescriptorPool {
                        device_base: w[2],
                        ..DescriptorPool::new(w[0], w[1] as u32)
                    };
                }
            }
            op::TEXTURE if n == 2 => {}
            op::TEXTURES if n >= 2 => {}
            op::DEFERRED if n == 4 => {}
            op::DRAW
            | op::INDEXED
            | op::INDEXED_INDIRECT
            | op::INDEXED_INDIRECT_COUNT
            | op::ARRAYS_INDIRECT_COUNT
            | op::MESH_TASKS
            | op::MESH_TASKS_INDIRECT
                if ((op == op::DRAW || op == op::INDEXED_INDIRECT) && n == 3)
                    || (op == op::INDEXED && n == 4)
                    || (is_mesh_draw(op) && n == 1)
                    || (matches!(op, op::INDEXED_INDIRECT_COUNT | op::ARRAYS_INDIRECT_COUNT)
                        && n == 5) =>
            {
                let bindings = Bindings {
                    textures: bindings.unwrap(),
                    buffers: &self.buffers[0],
                    bindless: self.bindless.as_ref().map(bindings::BindlessState::pools),
                };
                let shapes = &bindings.sampled.shapes;
                let mesh_tasks = is_mesh_draw(op);
                let primitive = if mesh_tasks {
                    let mesh = self
                        .shaders
                        .iter()
                        .find(|s| s.stage == AmpereShader::MESH)
                        .ok_or("NVN2 mesh task draw without a mesh shader")?;
                    match mesh.mesh_layout().primitive_vertices {
                        1 => 0,
                        2 => 1,
                        3 => 4,
                        _ => return Err("invalid NVN2 mesh output topology".into()),
                    }
                } else {
                    w[0] as u32
                };
                let primitive_restart =
                    if mesh_tasks || matches!(op, op::DRAW | op::ARRAYS_INDIRECT_COUNT) {
                        None
                    } else {
                        self.primitive_restart
                    };
                let indirect_count =
                    matches!(op, op::INDEXED_INDIRECT_COUNT | op::ARRAYS_INDIRECT_COUNT);
                if self.pipeline.raster != self.raster
                    || self.pipeline.primitive != primitive
                    || self.pipeline.primitive_restart != primitive_restart
                    || self.pipeline.indirect_count != indirect_count
                    || self.pipeline.mesh_tasks != mesh_tasks
                    || !(Arc::ptr_eq(&self.pipeline.shapes, shapes)
                        || self.pipeline.shapes == *shapes)
                {
                    let pipeline = Arc::make_mut(&mut self.pipeline);
                    pipeline.raster = self.raster;
                    pipeline.primitive = primitive;
                    pipeline.primitive_restart = primitive_restart;
                    pipeline.indirect_count = indirect_count;
                    if pipeline.mesh_tasks != mesh_tasks {
                        pipeline.mesh_tasks = mesh_tasks;
                        pipeline.shaders.clear();
                        pipeline
                            .shaders
                            .extend(graphics_stages(&self.shaders, mesh_tasks));
                    }
                    pipeline.shapes = shapes.clone();
                }
                let indirect = match op {
                    op::MESH_TASKS_INDIRECT => Some(w[0]),
                    op::INDEXED_INDIRECT
                    | op::INDEXED_INDIRECT_COUNT
                    | op::ARRAYS_INDIRECT_COUNT => Some(w[2]),
                    _ => None,
                };
                let indirect_count = if indirect_count {
                    Some(IndirectCount {
                        address: std::num::NonZeroU64::new(w[3])
                            .ok_or("null indirect draw count address")?,
                        max: w[4] as u32,
                        stride: (w[4] >> 32) as u32,
                    })
                } else {
                    None
                };
                let (first, count, first_instance, instances) = if indirect.is_some() {
                    (0, 0, 0, 0)
                } else if mesh_tasks {
                    (w[0] as u32, (w[0] >> 32) as u32, 0, 1)
                } else {
                    (
                        (w[0] >> 32) as u32,
                        w[1] as u32,
                        w[n - 1] as u32,
                        (w[n - 1] >> 32) as u32,
                    )
                };
                return Ok(Some(Operation::Draw(Draw {
                    pipeline: &self.pipeline,
                    attachments: &self.attachments,
                    dynamic: self.dynamic,
                    bindings,
                    flip_y: self.flip_y ^ self.pipeline.upper_left,
                    viewports: &self.viewports[..usize::from(self.pipeline.viewport_count)],
                    blend_color: self.blend_color,
                    indices: match op {
                        op::INDEXED => Some(((w[0] >> 32) as u32, w[2], (w[1] >> 32) as i32)),
                        op::INDEXED_INDIRECT | op::INDEXED_INDIRECT_COUNT => {
                            Some(((w[0] >> 32) as u32, w[1], 0))
                        }
                        _ => None,
                    },
                    indirect,
                    indirect_count,
                    vertices: &self.vertices,
                    first,
                    count,
                    first_instance,
                    instances,
                })));
            }
            _ => {
                return Err(format!("invalid or unsupported NVN command {op} ({n} words)").into());
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_control_keeps_full_addresses_lengths_and_flags() {
        let address = (1 << 39) - MAX_COMMAND_RANGE_BYTES - 4;
        let range = ControlEntry::range(address, MAX_COMMAND_RANGE_BYTES).unwrap();
        let called_end = range.as_called_range().with_end();
        assert_eq!(CONTROL_SIZE, 8);
        assert_eq!(called_end.address(), address);
        assert_eq!(called_end.bytes(), MAX_COMMAND_RANGE_BYTES);
        assert_eq!(called_end.link_target(), None);
        assert!(called_end.is_called());
        assert!(called_end.is_end());
        assert_eq!(called_end.without_end(), range.as_called_range());
        assert_ne!(called_end.without_end(), range);

        let address = (1 << 39) - 8;
        assert_eq!(
            ControlEntry::link(address).unwrap().link_target(),
            Some(address)
        );
        let empty = ControlEntry::range(0, 0).unwrap().with_end();
        assert_eq!(empty.bytes(), 0);
        assert_eq!(empty.link_target(), None);
        assert!(empty.is_end());
        assert!(ControlEntry::range(1 << 39, 16).is_err());
        assert!(ControlEntry::range(4, MAX_COMMAND_RANGE_BYTES + 8).is_err());
    }

    #[test]
    fn batched_capture_follows_split_control_links_and_retains_submitted_words() {
        use nixe_memory::{
            AddressWidth, GuestVirtualAddress, Machine, MemoryPermissions, PAGE_SIZE,
        };

        let machine = Machine::new(2 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(2 * PAGE_SIZE)
            .unwrap()
            .allocate(2 * PAGE_SIZE)
            .unwrap();
        let space = AddressSpace::new(machine, AddressWidth::Bits32).unwrap();
        space
            .map(
                GuestVirtualAddress::new(0x1000),
                allocation,
                0,
                2 * PAGE_SIZE,
                MemoryPermissions::READ_WRITE,
            )
            .unwrap();
        let session = Session::new();
        let c = Call {
            session: &session,
            memory: &space,
            args: [0; 8],
            pending: Default::default(),
        };
        let words = |value: u64| [u64::from(op::BARRIER) | (1 << 8), value];
        c.write(0x1100, &words(1)).unwrap();
        c.write(0x1204, &words(2)).unwrap();
        c.write(0x1ffc, &ControlEntry::link(0x2040).unwrap())
            .unwrap();
        c.write(
            0x2040,
            &[
                ControlEntry::range(0x1100, 16).unwrap(),
                ControlEntry::range(0x1204, 16)
                    .unwrap()
                    .as_called_range()
                    .with_end(),
            ],
        )
        .unwrap();

        let mut capture = Capture::default();
        let mut submit = || {
            let mut submission = Submission::default();
            capture
                .list(&c, &mut space.read_batch(), 0x1ffc, &mut submission)
                .unwrap();
            submission
        };
        let first = submit();
        c.write(0x1100, &words(3)).unwrap();
        let second = submit();
        let values = |submission: &Submission| {
            let mut cursor = SubmissionCursor::default();
            std::iter::from_fn(|| submission.next_record(&mut cursor))
                .map(|record| record.unwrap().args[0])
                .collect::<Vec<_>>()
        };
        assert_eq!(values(&first), [1, 2]);
        assert_eq!(values(&second), [3, 2]);
    }

    #[test]
    fn buffer_arrays_start_at_the_requested_slot_and_round_only_graphics_uniforms() {
        let mut state = CommandState::new(&Submission::default());
        for (tag, stage, size) in [
            (op::STORAGE, 1, 257),
            (op::UNIFORM, 5, 257),
            (op::UNIFORM, 1, 512),
        ] {
            state
                .apply(Record {
                    tag,
                    args: &[stage | (3 << 32), 0x2000, 257, 0x4000, 0],
                    bindings: None,
                })
                .unwrap();
            let buffers = &state.buffers[usize::from(stage == 5)];
            let get = |slot| buffers.get(tag == op::STORAGE, stage as u32, slot);
            assert_eq!(get(2), None);
            assert_eq!(
                get(3),
                Some(Range {
                    address: 0x2000,
                    size
                })
            );
            let address = if size == 512 { 0 } else { 0x4000 };
            assert_eq!(get(4), Some(Range { address, size: 0 }));
        }
    }

    #[test]
    fn indirect_mesh_tasks_select_mesh_stages_and_keep_the_argument_address() {
        let mut state = CommandState::new(&Submission::default());
        let mut mesh = Shader {
            stage: AmpereShader::MESH,
            ..Default::default()
        };
        let layout = abi::MeshLayout {
            primitive_vertices: 3,
            ..Default::default()
        };
        mesh.stage_layout[..size_of_val(&layout)].copy_from_slice(bytemuck::bytes_of(&layout));
        state.shaders.extend([Shader::default(), mesh]);
        state.primitive_restart = Some(u32::MAX);
        let bindings = bindings::CapturedBindings::default();
        let args = [0x1c_28b0_ba50];
        let Some(Operation::Draw(draw)) = state
            .apply(Record {
                tag: op::MESH_TASKS_INDIRECT,
                args: &args,
                bindings: Some(&bindings),
            })
            .unwrap()
        else {
            panic!("expected indirect mesh draw");
        };
        assert!(draw.mesh_tasks);
        assert_eq!(&draw.shaders[..], &[mesh]);
        assert_eq!(draw.primitive, 4);
        assert_eq!(draw.primitive_restart, None);
        assert_eq!(draw.indirect, Some(args[0]));
        assert_eq!((draw.first, draw.count), (0, 0));
    }

    #[test]
    fn indexed_indirect_draw_separates_argument_address_from_immediate_fields() {
        let mut state = CommandState::new(&Submission::default());
        let bindings = bindings::CapturedBindings::default();
        let indices = 0x1c_0012_8000;
        let arguments = 0x1c_28b0_ba50;
        let indirect_args = [5 | (1 << 32), indices, arguments];
        let Some(Operation::Draw(draw)) = state
            .apply(Record {
                tag: op::INDEXED_INDIRECT,
                args: &indirect_args,
                bindings: Some(&bindings),
            })
            .unwrap()
        else {
            panic!("expected indexed indirect draw");
        };
        assert_eq!(draw.indices, Some((1, indices, 0)));
        assert_eq!(draw.indirect, Some(arguments));
        assert_eq!(
            (draw.first, draw.count, draw.first_instance, draw.instances),
            (0, 0, 0, 0)
        );

        let direct_args = [5 | (1 << 32), 6, indices, (2 << 32) | 17];
        let Some(Operation::Draw(draw)) = state
            .apply(Record {
                tag: op::INDEXED,
                args: &direct_args,
                bindings: Some(&bindings),
            })
            .unwrap()
        else {
            panic!("expected indexed draw");
        };
        assert_eq!(draw.indirect, None);
        assert_eq!(
            (draw.count, draw.first_instance, draw.instances),
            (6, 17, 2)
        );
    }

    #[test]
    fn indirect_count_draw_retains_separate_buffers_and_uses_index_restart_only_when_indexed() {
        let mut state = CommandState::new(&Submission::default());
        state.primitive_restart = Some(0xffff);
        let bindings = bindings::CapturedBindings::default();
        let indices = 0x1c_0012_8000;
        let arguments = 0x1c_28b0_ba50;
        let count_address = 0x1c_ffa0_0040;
        for (tag, indexed) in [
            (op::INDEXED_INDIRECT_COUNT, true),
            (op::ARRAYS_INDIRECT_COUNT, false),
        ] {
            let args = [
                5 | (1 << 32),
                indices,
                arguments,
                count_address,
                (24 << 32) | 3,
            ];
            let Some(Operation::Draw(draw)) = state
                .apply(Record {
                    tag,
                    args: &args,
                    bindings: Some(&bindings),
                })
                .unwrap()
            else {
                panic!("expected indirect-count draw");
            };
            assert_eq!(draw.indirect, Some(arguments));
            assert_eq!(draw.indices, indexed.then_some((1, indices, 0)));
            assert_eq!(draw.primitive_restart, indexed.then_some(0xffff));
            let count = draw.indirect_count.unwrap();
            assert_eq!(
                (count.address.get(), count.max, count.stride),
                (count_address, 3, 24)
            );
        }
    }

    #[test]
    fn primitive_restart_changes_only_indexed_draws() {
        let mut state = CommandState::new(&Submission::default());
        let bindings = bindings::CapturedBindings::default();
        let draw_restart = |state: &mut CommandState, tag, args: &[u64]| {
            let Some(Operation::Draw(draw)) = state
                .apply(Record {
                    tag,
                    args,
                    bindings: Some(&bindings),
                })
                .unwrap()
            else {
                panic!("expected draw");
            };
            draw.primitive_restart
        };
        let marker = u64::from(u32::MAX) << 32;
        state
            .apply(Record {
                tag: op::PRIMITIVE_RESTART,
                args: &[marker | 1],
                bindings: None,
            })
            .unwrap();
        assert_eq!(draw_restart(&mut state, op::DRAW, &[5, 3, 1 << 32]), None);
        assert_eq!(
            draw_restart(&mut state, op::INDEXED, &[5 | (1 << 32), 3, 0, 1 << 32]),
            Some(u32::MAX)
        );
        assert_eq!(
            draw_restart(&mut state, op::INDEXED_INDIRECT, &[5 | (1 << 32), 0, 0]),
            Some(u32::MAX)
        );
        state
            .apply(Record {
                tag: op::PRIMITIVE_RESTART,
                args: &[marker],
                bindings: None,
            })
            .unwrap();
        assert_eq!(
            draw_restart(&mut state, op::INDEXED, &[5 | (1 << 32), 3, 0, 1 << 32]),
            None
        );
    }

    #[test]
    fn depth_range_records_keep_the_mode_used_to_record_them() {
        let submission = Submission {
            minus_one_to_one: true,
            ..Submission::default()
        };
        let mut state = CommandState::new(&submission);
        assert_eq!(state.viewports[0].depth, [-0.5, 1.5]);
        let transform = |scale, translate| bytemuck::cast(DepthTransform { scale, translate });
        state
            .apply(Record {
                tag: op::DEPTH_RANGE,
                args: &[transform(1., 0.)],
                bindings: None,
            })
            .unwrap();
        state
            .apply(Record {
                tag: op::DEPTH_RANGES,
                args: &[1, transform(-0.25, 0.5), transform(0.25, 0.25)],
                bindings: None,
            })
            .unwrap();
        assert_eq!(state.viewports[0].depth, [-1., 1.]);
        assert_eq!(state.viewports[1].depth, [0.75, 0.25]);
        assert_eq!(state.viewports[2].depth, [0., 0.5]);

        let mut state = CommandState::new(&Submission::default());
        assert_eq!(state.viewports[0].depth, [0., 0.5]);
        state
            .apply(Record {
                tag: op::DEPTH_RANGE,
                args: &[transform(0.5, 0.25)],
                bindings: None,
            })
            .unwrap();
        assert_eq!(state.viewports[0].depth, [0.25, 0.75]);
    }

    #[test]
    fn called_ranges_follow_current_record_boundaries_and_stop_at_the_cut() {
        let h = |tag, n: u32| u64::from(tag | (n << 8));
        // A different recording now occupies this called range. Its stored
        // capture links describe a different control list.
        let block = CommandBlock::new(
            vec![
                h(op::BARRIER, 1),
                0,
                h(op::TEXTURE, 2),
                0,
                4,
                h(op::DRAW, 3),
                1,
                3,
                1 << 32,
                h(op::TARGETS, 24),
                0,
            ],
            true,
        )
        .unwrap();
        assert_eq!(block.capture_offsets, [2, 5]);
        assert_eq!(block.end, 9);
        let empty = CommandBlock::new(vec![h(op::TARGETS, 24)], true).unwrap();
        assert_eq!(empty.end, 0);
        let mut submission = Submission::default();
        submission.blocks.push(Arc::new(empty));
        submission.blocks.push(Arc::new(
            CommandBlock::new(vec![h(op::BARRIER, 1), 1], false).unwrap(),
        ));
        let mut cursor = SubmissionCursor::default();
        let mut records = std::iter::from_fn(|| submission.next_record(&mut cursor));
        assert_eq!(records.next().unwrap().unwrap().tag, op::BARRIER);
        assert!(records.next().is_none());
    }
}
