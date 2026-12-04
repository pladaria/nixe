//! Coherent rectangular transfers retain both mappings through publication.
use super::*;
use nixe_gpu::physical::{Footprint, WriteDomain};
use nixe_memory::{AccessOperation, PhysicalMapping};

fn failure(error: impl std::fmt::Display) -> Box<str> {
    error.to_string().into_boxed_str()
}
/// The producer submits the entire transfer as one ordered effect. Both
/// accelerated and coherent fallback paths execute on the native owner,
/// including semaphore publication; no intermediate result travels back.
pub(super) fn copy(
    renderer: &mut impl ampere::Rasterizer,
    waiters: &semaphore::Waiters,
    space: &Arc<RwLock<GpuAddressSpace>>,
    at: Source,
    copy: &nixe_gpu::native::MemoryCopy,
) -> Result<()> {
    let footprint = |capture: &GpuCapture, layout| {
        let ranges = capture.ranges.capture(0, capture.ranges.bytes())?;
        Footprint::new(PhysicalMapping::new(&ranges)?, WriteDomain::Image(layout))
    };
    let accelerated = {
        let mut memory = GpuMemory::new(space);
        memory
            .commit(copy.source.address, copy.source.bytes)
            .map_err(failure)?;
        memory
            .commit(copy.destination.address, copy.destination.bytes)
            .map_err(failure)?;
        renderer.copy_memory(at, copy, &mut memory)?
    };
    if accelerated {
        if waiters.active() {
            let destination = GpuMemory::new(space)
                .capture_mapped(copy.destination.address, copy.destination.bytes)
                .map_err(failure)?;
            let destination_layout =
                footprint(&destination, copy.destination.layout).map_err(failure)?;
            waiters.written_gpu(&destination_layout, |capture| {
                read_owner(renderer, &capture.ranges, 4)
            })?;
        }
        return Ok(());
    }
    let (source, destination) = {
        let space = GpuMemory::new(space);
        (
            space
                .capture_mapped(copy.source.address, copy.source.bytes)
                .map_err(failure)?,
            space
                .capture_mapped(copy.destination.address, copy.destination.bytes)
                .map_err(failure)?,
        )
    };
    let source_layout = footprint(&source, copy.source.layout).map_err(failure)?;
    let destination_layout = footprint(&destination, copy.destination.layout).map_err(failure)?;
    let bounds = source_layout.bounds();
    let ranges = source
        .ranges
        .capture(bounds.start, bounds.end - bounds.start)
        .map_err(failure)?;
    // Resolve the producer once for the whole source; never wait per GOB.
    let size = (bounds.end - bounds.start) as usize;
    let AccessResult::Read(bytes) = renderer
        .access_memory(ranges, AccessOperation::Read(vec![0; size]))
        .map_err(failure)?
    else {
        return Err("invalid DMA source read completion".into());
    };
    let pixels =
        u64::from(copy.source.layout.rect.width) * u64::from(copy.source.layout.rect.height);
    let write =
        if copy.source.layout == copy.destination.layout && bounds.end - bounds.start == pixels {
            nixe_gpu::physical::PackedWrite {
                ranges: vec![destination_layout.bounds()],
                bytes,
            }
        } else {
            destination_layout
                .repack_bytes(&source_layout, bounds.start, &bytes)
                .map_err(failure)?
        };
    let mut ranges = Vec::new();
    for run in &write.ranges {
        ranges.extend(
            destination
                .ranges
                .capture(run.start, run.end - run.start)
                .map_err(failure)?,
        );
    }
    // One exact scattered write preserves padding, CPU notifications and
    // physical aliases. The source snapshot remains independent of overlap.
    let AccessResult::Written(bytes) = renderer
        .access_memory(ranges, AccessOperation::Write(write.bytes))
        .map_err(failure)?
    else {
        return Err("invalid DMA destination write completion".into());
    };
    let mut at = 0;
    for run in write.ranges {
        let end = at + (run.end - run.start) as usize;
        waiters.written(&destination.ranges, run.start, &bytes[at..end], |source| {
            read_owner(renderer, &source.ranges, 4)
        })?;
        at = end;
    }
    Ok(())
}
