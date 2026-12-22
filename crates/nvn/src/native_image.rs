//! Native image storage supplied by the Switch 2 graphics supervisor.
use super::*;
use bytemuck::{Pod, Zeroable};
use nixe_memory::{CapturedMemory, GuestVirtualAddress};

#[derive(Clone)]
pub struct Image {
    pub address: GuestVirtualAddress,
    pub backing: Arc<CapturedMemory>,
    pub offset: u64,
    pub bytes: u64,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
}

impl Session {
    pub fn register_native_images(&self, first: u32, images: impl IntoIterator<Item = Image>) {
        let mut registry = self.native_images.lock().unwrap();
        for (index, image) in images.into_iter().enumerate() {
            registry.insert(first + index as u32, image);
        }
    }

    pub fn unregister_native_images(&self, first: u32, count: u32) {
        let mut registry = self.native_images.lock().unwrap();
        for index in 0..count {
            registry.remove(&(first + index));
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Builder {
    device: u64,
    handle: u32,
    permission: u32,
    format: u32,
    padding: u32,
}

pub fn initialize(c: &Call) -> Result<u64> {
    // These three exports are separate from the NVN resolver. Leave the
    // builder in its SDK layout so the native setters can still write it.
    // https://github.com/seedds/nxnative/blob/a3663659342ef43afe1f29909c7c36d0cf7555be/dm/gfx/nvn/hle_nvn.c#L3416-L3451
    // SDK 21.4.0, NVN 231.39, .text ae5fd966b21c, initializer at sdk+0x6bb100.
    let builder: Builder = c.read(c.args[1])?;
    let image = c
        .session
        .native_images
        .lock()
        .unwrap()
        .get(&builder.handle)
        .cloned()
        .ok_or_else(|| format!("unknown NVN2 native image {}", builder.handle))?;
    if !matches!(builder.format, 0x25 | 0x37 | 0x38) || builder.permission != 1 {
        return Err(format!(
            "unsupported NVN2 native image format {:#x}, permission {}",
            builder.format, builder.permission
        )
        .into());
    }
    let ranges = image
        .backing
        .capture(image.offset, image.bytes)
        .map_err(|e| e.to_string())?;
    c.write(
        c.args[0] + NATIVE_IMAGE_VIEW_OFFSET,
        &NativeImageView {
            device: builder.device,
            width: image.width,
            height: image.height,
            pitch: image.pitch,
            format: builder.format,
        },
    )?;
    pool::initialize_native(c, image.address, image.bytes, ranges)?;
    Ok(1)
}

pub fn finalize(c: &Call) -> Result<u64> {
    pool::finalize(c)
}
