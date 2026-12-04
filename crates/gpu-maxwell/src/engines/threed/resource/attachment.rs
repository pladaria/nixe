//! B197 render-target and 2D surface registers consumed directly as native images.
use super::*;

use nixe_gpu::physical::ImageStorage;

fn image_info(
    address: u64,
    description: ImageDescription,
    layout: ImageStorage,
    array_pitch_dwords: u32,
    packing: ImagePacking,
    sample_mode: u32,
    role: MaxwellThreeDResourceRole,
) -> Result<ImageInfo, MaxwellThreeDResourceError> {
    use nixe_gpu::nvidia::TargetStorageError as E;
    let extent = description.extent();
    let description = sampled(description, layout, sample_mode, role)?;
    nixe_gpu::nvidia::target_image(
        address,
        description,
        extent,
        layout,
        array_pitch_dwords,
        packing,
    )
    .map_err(|error| match error {
        E::InvalidLayout => MaxwellThreeDResourceError::UnsupportedImageLayout { role },
        E::Overflow => MaxwellThreeDResourceError::ArithmeticOverflow { role },
        E::InsufficientPitch => MaxwellThreeDResourceError::ContradictoryState { role },
    })
}

pub fn render_target_info(
    state: &MaxwellThreeDState,
    role: MaxwellThreeDResourceRole,
) -> Result<Option<ImageInfo>, MaxwellThreeDResourceError> {
    let r = state.register_words();
    let get = |method: usize| r[method / 4];
    let invalid = MaxwellThreeDResourceError::IncompleteState { role };
    let (upper, lower, raw_width, height, third, memory, pitch, dimension, format, kind, packing) =
        match role {
            MaxwellThreeDResourceRole::ColorTarget(index) => {
                let base = 0x800 + usize::from(index) * 64;
                let raw = get(base + 16);
                if raw == 0 {
                    return Ok(None);
                }
                let memory = get(base + 20);
                let third = get(base + 24);
                if third > 0xfffffff
                    || third == 0
                    || (memory & 0x10000 != 0 && get(base + 32) != 0 && get(base + 32) <= 0xffff)
                {
                    return Err(invalid);
                }
                (
                    get(base),
                    get(base + 4),
                    get(base + 8),
                    get(base + 12),
                    third,
                    memory,
                    get(base + 28),
                    if memory & 0x10000 != 0 {
                        ImageDimension::Three
                    } else {
                        ImageDimension::Two
                    },
                    color_image_format(u8::try_from(raw).map_err(|_| invalid.clone())?, role)?,
                    ImageKind::Color,
                    ImagePacking::Native,
                )
            }
            MaxwellThreeDResourceRole::DepthStencilTarget => {
                let sparse = get(0x1208);
                if sparse <= 3 && sparse & 1 != 0 {
                    return Err(MaxwellThreeDResourceError::UnsupportedSparseDepth {
                        value: sparse as u8,
                    });
                }
                let raw = get(0xfe8);
                let (format, packing) = nixe_gpu::nvidia::depth_target_format(raw).ok_or(
                    MaxwellThreeDResourceError::UnsupportedDepthFormat { role, format: raw },
                )?;
                let third = get(0x1230);
                let memory = get(0xfec);
                if third & !0x1ffff != 0 || memory & !0xf0 != 0 {
                    return Err(invalid);
                }
                (
                    get(0xfe0),
                    get(0xfe4),
                    get(0x1228),
                    get(0x122c),
                    if third & 0x10000 != 0 {
                        1
                    } else {
                        third & 0xffff
                    },
                    memory,
                    get(0xff0),
                    ImageDimension::Two,
                    format,
                    ImageKind::DepthStencil,
                    packing,
                )
            }
            _ => return Err(invalid),
        };
    let bh = ((memory >> 4) & 15) as u8;
    let bd = ((memory >> 8) & 15) as u8;
    let linear = memory & 0x1000 != 0;
    if upper > 0xff
        || raw_width > 0xfffffff
        || height > 0x1ffff
        || memory & !0x11ff0 != 0
        || bh > 5
        || bd > 5
        || (linear && (bh != 0 || bd != 0))
    {
        return Err(invalid);
    }
    // WIDTH counts bytes for linear color targets, stored samples otherwise.
    // https://github.com/devkitPro/deko3d/blob/350f2b00a3e76ecd4f00191f8c5d6544ffbcb9db/source/maxwell/format_traits.inc#L46-L47
    let (width, dimension, depth, layers, layout) = if linear {
        (
            raw_width / u32::from(format.plane_bytes_per_texel(0).unwrap()),
            ImageDimension::Two,
            1,
            1,
            ImageStorage::Pitch {
                row_pitch: u64::from(raw_width),
            },
        )
    } else {
        let (depth, layers) = if dimension == ImageDimension::Three {
            (third, 1)
        } else {
            (
                1,
                u16::try_from(third)
                    .map_err(|_| MaxwellThreeDResourceError::ArithmeticOverflow { role })?,
            )
        };
        (
            raw_width,
            dimension,
            depth,
            layers,
            ImageStorage::BlockLinear {
                row_alignment_log2: 0,
                block_height_log2: bh,
                block_depth_log2: bd,
            },
        )
    };
    let description = image_description(MaxwellImageDescriptionRequest {
        dimension,
        extent: ImageExtent {
            width,
            height,
            depth,
        },
        format,
        kind,
        layers,
        role,
    })?;
    image_info(
        (u64::from(upper) << 32) | u64::from(lower),
        description,
        layout,
        pitch,
        packing,
        get(0x15d0),
        role,
    )
    .map(Some)
}

fn sampled(
    description: ImageDescription,
    layout: ImageStorage,
    sample_mode: u32,
    role: MaxwellThreeDResourceRole,
) -> Result<ImageDescription, MaxwellThreeDResourceError> {
    let samples = match sample_mode {
        0 => SampleCount::One,
        2 => SampleCount::Four,
        mode => return Err(MaxwellThreeDResourceError::UnsupportedSampleMode { role, mode }),
    };
    // Target WIDTH/HEIGHT count stored samples, not raster pixels. Keep
    // their full footprint for mappings/pitches while the neutral image
    // carries pixel dimensions and a separate sample count.
    // https://github.com/devkitPro/deko3d/blob/master/source/dk_image.cpp
    let extent = description.extent();
    let description = if samples == SampleCount::Four {
        if !extent.width.is_multiple_of(2)
        || !extent.height.is_multiple_of(2)
        // Only the 32-bit color MS4 storage family is decoded below.
        // Wider single-sample formats must not inherit its PTE kind.
        || (description.kind() == ImageKind::Color
            && description.format().plane_bytes_per_texel(0) != Some(4))
        || description.dimension() != ImageDimension::Two
        || !matches!(
            layout,
            ImageStorage::BlockLinear {
            block_depth_log2: 0,
            ..
            }
        )
        || (description.kind() != ImageKind::Color
            && description.format() != ImageFormat::Depth24UnormStencil8Uint)
        {
            return Err(MaxwellThreeDResourceError::UnsupportedImageLayout { role });
        }
        ImageDescription::new(
            description.dimension(),
            ImageExtent {
                width: extent.width / 2,
                height: extent.height / 2,
                depth: 1,
            },
            description.format(),
            description.kind(),
            1,
            description.array_layers(),
            samples,
        )
        .map_err(|_| MaxwellThreeDResourceError::ContradictoryState { role })?
    } else {
        description
    };
    Ok(description)
}

pub fn solid_image_info(
    request: &crate::engines::twod::MaxwellTwoDSolidOperation,
    space: &MaxwellGpuMemory,
) -> Result<ImageInfo, MaxwellThreeDResourceError> {
    let role = if request.zeta {
        MaxwellThreeDResourceRole::DepthStencilTarget
    } else {
        MaxwellThreeDResourceRole::BlitDestination
    };
    surface_info(
        request.destination,
        space,
        role,
        request.zeta,
        request.zeta,
        false,
    )
}
pub fn blit_image_infos(
    request: &crate::engines::twod::MaxwellTwoDBlitOperation,
    space: &MaxwellGpuMemory,
) -> Result<[ImageInfo; 2], MaxwellThreeDResourceError> {
    let resolve = request
        .geometry
        .downsample(request.images[0], request.images[1]);
    Ok([
        surface_info(
            request.images[0],
            space,
            MaxwellThreeDResourceRole::BlitSource,
            false,
            true,
            resolve,
        )?,
        surface_info(
            request.images[1],
            space,
            MaxwellThreeDResourceRole::BlitDestination,
            false,
            true,
            false,
        )?,
    ])
}
fn surface_info(
    surface: nixe_gpu::nvidia::twod::Surface,
    space: &MaxwellGpuMemory,
    role: MaxwellThreeDResourceRole,
    zeta: bool,
    packed_copy: bool,
    resolve: bool,
) -> Result<ImageInfo, MaxwellThreeDResourceError> {
    let address = space.address(surface.address).map_err(|_| {
        MaxwellThreeDResourceError::AddressOutOfRange {
            role,
            address: surface.address,
        }
    })?;
    let pte_kind = space
        .page_kind(address)
        .map_err(|error| MaxwellThreeDResourceError::Resolution { role, error })?;
    let (format, kind, packing) = match pte_kind {
        MAXWELL_S8Z24_2CZ_KIND | MAXWELL_Z24S8_2CZ_KIND if packed_copy => (
            ImageFormat::Depth24UnormStencil8Uint,
            ImageKind::DepthStencil,
            if pte_kind == MAXWELL_Z24S8_2CZ_KIND {
                ImagePacking::Depth24High
            } else {
                ImagePacking::Native
            },
        ),
        _ if zeta => {
            return Err(MaxwellThreeDResourceError::UnsupportedKind {
                role,
                expected: MAXWELL_Z24S8_2CZ_KIND,
                actual: pte_kind,
            });
        }
        _ => (
            color_image_format(surface.format as u8, role)?,
            ImageKind::Color,
            ImagePacking::Native,
        ),
    };
    let description = image_description(MaxwellImageDescriptionRequest {
        dimension: ImageDimension::Two,
        extent: ImageExtent {
            width: surface.width,
            height: surface.height,
            depth: 1,
        },
        format,
        kind,
        layers: 1,
        role,
    })?;
    image_info(
        surface.address,
        description,
        surface.layout,
        0,
        packing,
        if resolve && pte_kind == MAXWELL_C32_MS4_2CBR_KIND {
            2
        } else {
            0
        },
        role,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_gpu::GpuMethodId;

    #[test]
    fn render_target_uses_stored_sample_extent_and_byte_pitch() {
        let mut state = MaxwellThreeDState::default();
        for (method, value) in [
            (0x800, 1),
            (0x804, 0x20000),
            (0x808, 128),
            (0x80c, 64),
            (0x810, 0xcf),
            (0x814, 0x10),
            (0x818, 1),
            (0x81c, 8192),
            (0x15d0, 2),
        ] {
            state.registers.write(GpuMethodId(method), value);
        }
        let info = render_target_info(&state, MaxwellThreeDResourceRole::ColorTarget(0))
            .unwrap()
            .unwrap();
        assert_eq!(info.address, 0x100020000);
        assert_eq!(info.sample_grid, [2, 2]);
        assert_eq!(
            info.description.extent(),
            ImageExtent::new(64, 32, 1).unwrap()
        );
        assert_eq!(info.size, 32768);
        assert_eq!(info.layer_stride, 32768);
    }

    #[test]
    fn pitch_linear_target_width_is_bytes() {
        let mut state = MaxwellThreeDState::default();
        for (method, value) in [
            (0x804, 0x4000),
            (0x808, 256),
            (0x80c, 32),
            (0x810, 0xcf),
            (0x814, 0x1000),
            (0x818, 1),
            (0x15d0, 0),
        ] {
            state.registers.write(GpuMethodId(method), value);
        }
        let info = render_target_info(&state, MaxwellThreeDResourceRole::ColorTarget(0))
            .unwrap()
            .unwrap();
        assert_eq!(
            info.description.extent(),
            ImageExtent::new(64, 32, 1).unwrap()
        );
        assert_eq!(info.size, 8192);
        assert_eq!(
            info.layout,
            ImageMemoryLayout {
                storage: ImageStorage::Pitch { row_pitch: 256 },
                layer_stride: 8192
            }
        );
    }
}
