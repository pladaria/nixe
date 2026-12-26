use super::{
    fold::arg,
    handle_control_flow::Dominance,
    handle_program, texture_descriptors as descriptors,
    texture_table::{indexed, storage},
    texture_tracking::{Address, Tracker, direct, sampled_limit, size_shift},
};
use crate::{
    CompileError, HostTranslateInfo, Result,
    arena::{BlockId, InstId},
    artifact::{
        DescriptorCount, ImageBufferDescriptor, ImageDescriptor, ShaderInfo,
        TextureBufferDescriptor, TextureDescriptor, num_descriptors,
    },
    diagnostics::FailureCategory,
    environment::{Environment, EnvironmentCaches},
    ir::{Emitter, Ir, Opcode as O, Program, TextureInstInfo, Value},
    types::{ByteOffset, TexturePixelFormat as P, TextureType as T},
};

fn static_count<T: DescriptorCount>(descriptors: &[T]) -> u32 {
    descriptors
        .iter()
        .filter(|d| d.count() <= 1)
        .fold(0u32, |n, d| n.wrapping_add(d.count()))
}
fn dynamic_cap(info: &ShaderInfo, host: &HostTranslateInfo, arrays: u32) -> u32 {
    let sampled = sampled_limit(host);
    let resources = host.max_per_stage_resources.max(1);
    if arrays == 0 {
        return 1024.min(sampled).min(resources);
    }
    let static_sampled = static_count(&info.texture_buffer_descriptors)
        .wrapping_add(static_count(&info.texture_descriptors));
    let static_resources = num_descriptors(&info.constant_buffer_descriptors)
        .wrapping_add(num_descriptors(&info.storage_buffers_descriptors))
        .wrapping_add(static_sampled)
        .wrapping_add(num_descriptors(&info.image_buffer_descriptors))
        .wrapping_add(num_descriptors(&info.image_descriptors));
    (sampled.saturating_sub(static_sampled) / arrays)
        .min(resources.saturating_sub(static_resources) / arrays)
        .max(1)
}
fn rectangle(ir: &mut Ir, block: BlockId, id: InstId) -> Result<()> {
    let flags = ir.inst(id)?.flags;
    let coord = ir.inst(id)?.arg(1)?;
    let mut e = Emitter::before(ir, block, id)?;
    // This query is introduced after resource collection and shares descriptor zero.
    let dimensions = e.emit(
        O::ImageQueryDimensions,
        &[Value::U32(0), Value::U32(0), Value::U1(true)],
        flags,
    )?;
    let mut normalized = [Value::None; 2];
    for (i, value) in normalized.iter_mut().enumerate() {
        let size = e.emit(
            O::CompositeExtractU32x4,
            &[dimensions, Value::U32(i as u32)],
            0,
        )?;
        let size = e.emit(O::ConvertF32U32, &[size], 0)?;
        let reciprocal = e.emit(O::FPRecip32, &[size], 0)?;
        let coordinate = e.emit(O::CompositeExtractF32x2, &[coord, Value::U32(i as u32)], 0)?;
        *value = e.emit(O::FPMul32, &[coordinate, reciprocal], 0)?;
    }
    let normalized = e.emit(O::CompositeConstructF32x2, &normalized, 0)?;
    e.ir.set_arg(id, 1, normalized)
}
fn snorm(ir: &mut Ir, block: BlockId, id: InstId, format: P) -> Result<()> {
    let scale: f32 = match format {
        P::A8B8G8R8_SNORM | P::R8G8_SNORM | P::R8_SNORM => 1.0 / 127.0,
        P::R16G16B16A16_SNORM | P::R16G16_SNORM | P::R16_SNORM => 1.0 / 32767.0,
        _ => return Ok(()),
    };
    let inst = ir.inst(id)?;
    let flags = inst.flags;
    let args = (0..inst.num_args())
        .map(|i| inst.arg(i))
        .collect::<Result<Vec<_>>>()?;
    let mut e = Emitter::before(ir, block, id)?;
    let fetch = e.emit(O::ImageFetch, &args, flags)?;
    let mut components = [Value::None; 4];
    for (i, component) in components.iter_mut().enumerate() {
        let value = e.emit(O::CompositeExtractF32x4, &[fetch, Value::U32(i as u32)], 0)?;
        let value = e.emit(O::BitCastU32F32, &[value], 0)?;
        let value = e.emit(O::ConvertF32S32, &[value], 0)?;
        *component = e.emit(O::FPMul32, &[value, Value::F32(scale.to_bits())], 0)?;
    }
    let converted = e.emit(O::CompositeConstructF32x4, &components, 0)?;
    e.ir.replace_uses_with(id, converted)
}

pub fn texture_pass(
    ir: &mut Ir,
    program: &mut Program,
    env: &mut dyn Environment,
    host: &HostTranslateInfo,
    caches: &mut EnvironmentCaches<InstId, Value>,
) -> Result<()> {
    let mut tracker = Tracker::new(env, caches, host);
    let mut dominance = None;
    let mut replacements = Vec::<(BlockId, InstId, O, Address)>::new();
    for &block in &program.post_order {
        tracker.block = Some(block);
        tracker.caches.track_cache.clear();
        for &id in ir.block(block)?.instructions() {
            let Some((op, bindless)) = indexed(ir.inst(id)?.opcode()) else {
                continue;
            };
            let address = if bindless {
                let value = arg(ir, id, 0)?;
                if let Some(address) = tracker.track(ir, value)? {
                    address
                } else {
                    let mut computed = handle_program::compile(ir, value, block, false)?;
                    let sampled = !storage(op)
                        && TextureInstInfo(ir.inst(id)?.flags).texture_type() != T::Buffer;
                    if computed.is_none() && sampled && host.support_handle_table_arrays {
                        computed = handle_program::compile(ir, value, block, true)?;
                    }
                    let (code,index) = computed.ok_or_else(|| CompileError::new(
                        FailureCategory::Unsupported,
                        format!("Texture instruction {id:?}: handle is neither a constant-buffer descriptor nor a draw-uniform handle program"),
                    ))?;
                    let program_index = if let Some(i) =
                        program.info.handle_programs.iter().position(|p| *p == code)
                    {
                        i
                    } else {
                        let i = program.info.handle_programs.len();
                        program.info.handle_programs.push(code);
                        i
                    };
                    let mut address = direct(crate::types::CbufIndex(0), ByteOffset(0));
                    address.handle_program = Some(program_index as u32);
                    if let Some(index) = index {
                        if dominance.is_none() {
                            dominance = Some(Dominance::new(ir, program)?);
                        }
                        if dominance.as_ref().unwrap().dominates(index, id) {
                            address.count = 64;
                            address.dynamic_offset = Value::Inst(index);
                        }
                    }
                    address
                }
            } else {
                let Value::U32(offset) = arg(ir, id, 0)? else {
                    return Err(CompileError::new(
                        FailureCategory::InvalidArgument,
                        "Bound texture offset must be immediate",
                    ));
                };
                direct(
                    tracker.env.metadata().texture_bound_buffer,
                    ByteOffset(offset),
                )
            };
            replacements.push((block, id, op, address));
        }
    }
    replacements.sort_unstable_by_key(|(_, _, _, address)| (address.index, address.offset));
    let arrays = replacements
        .iter()
        .filter(|(_, id, op, address)| {
            address.count > 1
                && !storage(*op)
                && TextureInstInfo(ir.inst(*id).expect("Collected instruction exists").flags)
                    .texture_type()
                    != T::Buffer
        })
        .count() as u32;
    let cap = dynamic_cap(&program.info, host, arrays);
    // Queries do not carry a dimension: use another instruction consuming the
    // same computed handle, otherwise the defined 2D default.
    let mut computed_types = std::collections::HashMap::new();
    for (_, id, op, a) in &replacements {
        if let Some(program) = a.handle_program
            && *op != O::ImageQueryDimensions
        {
            computed_types
                .entry(program)
                .or_insert(TextureInstInfo(ir.inst(*id)?.flags).texture_type());
        }
    }
    // A dimension query uses the image alone, while a sample can combine it
    // with a separate sampler. Match the primary word in the sorted bindings.
    // The normal read below records the prediction for live validation.
    if tracker.env.predict_shader_inputs() {
        for group in replacements
            .chunk_by(|(_, _, _, a), (_, _, _, b)| (a.index, a.offset) == (b.index, b.offset))
        {
            let Some((_, id, _, source)) = group.iter().find(|(_, _, op, a)| {
                *op != O::ImageQueryDimensions && a.handle_program.is_none() && a.count == 1
            }) else {
                continue;
            };
            for (_, _, op, query) in group {
                if *op == O::ImageQueryDimensions
                    && query.handle_program.is_none()
                    && query.count == 1
                    && query.shift_left == source.shift_left
                {
                    let kind = TextureInstInfo(ir.inst(*id)?.flags).texture_type();
                    let handle = tracker.handle(query)?;
                    tracker.env.suggest_texture_type(handle, kind);
                }
            }
        }
    }
    let mut last_integer = None;
    for (block, id, op, a) in replacements {
        ir.replace_opcode(id, op)?;
        let mut flags = TextureInstInfo(ir.inst(id)?.flags);
        let mut multisample = false;
        match op {
            O::ImageQueryDimensions => {
                let kind = if let Some(program) = a.handle_program {
                    computed_types.get(&program).copied().unwrap_or(T::Color2D)
                } else {
                    let handle = tracker.handle(&a)?;
                    tracker.env.read_texture_type(handle)?
                };
                flags.set_texture_type(kind);
                ir.inst_mut(id)?.flags = flags.0;
            }
            O::ImageSampleImplicitLod
                if flags.texture_type() == T::Color2D && a.handle_program.is_none() =>
            {
                let handle = tracker.handle(&a)?;
                if tracker.env.read_texture_type(handle)? == T::Color2DRect {
                    rectangle(ir, block, id)?;
                }
            }
            O::ImageFetch => {
                if matches!(
                    flags.texture_type(),
                    T::Color2D | T::Color2DRect | T::ColorArray2D
                ) {
                    multisample = arg(ir, id, 4)? != Value::None;
                } else {
                    ir.set_arg(id, 4, Value::None)?;
                }
                if flags.texture_type() == T::Color1D && a.handle_program.is_none() {
                    let handle = tracker.handle(&a)?;
                    if tracker.env.read_texture_type(handle)? == T::Buffer {
                        flags.set_texture_type(T::Buffer);
                    }
                }
            }
            _ => (),
        }
        let shift = if a.count > 1 && a.handle_program.is_none() {
            size_shift(ir, a.dynamic_offset)?
        } else {
            3
        };
        let mut count = a.count;
        let is_storage = storage(op);
        if is_storage && a.has_secondary {
            return Err(CompileError::new(
                FailureCategory::Unsupported,
                "Storage image has a separate sampler",
            ));
        }
        let integer = if a.handle_program.is_none() && flags.texture_type() != T::Buffer {
            if let Some((index, offset, integer)) = last_integer
                && index == a.index
                && offset == a.offset
            {
                integer
            } else {
                let handle = tracker.handle(&a)?;
                let integer = tracker.env.is_texture_pixel_format_integer(handle)?;
                last_integer = Some((a.index, a.offset, integer));
                integer
            }
        } else {
            false
        };
        let component_type = if flags.texture_type() == T::Buffer {
            use crate::types::{ImageFormat as F, TextureComponentType as C};
            match if is_storage {
                flags.image_format()
            } else {
                F::Typeless
            } {
                F::Typeless if a.handle_program.is_none() => {
                    let handle = tracker.handle(&a)?;
                    tracker
                        .env
                        .read_texture_pixel_format(handle)?
                        .component_type()
                }
                F::Typeless => {
                    return Err(CompileError::new(
                        FailureCategory::Unsupported,
                        "Computed texel-buffer component type",
                    ));
                }
                F::R8_SINT | F::R16_SINT => C::Sint,
                _ => C::Uint,
            }
        } else {
            crate::types::TextureComponentType::Float
        };
        let index = if is_storage {
            let written = op != O::ImageRead;
            let read = op != O::ImageWrite;
            if flags.texture_type() == T::Buffer {
                descriptors::image_buffer(
                    &mut program.info,
                    ImageBufferDescriptor {
                        format: flags.image_format(),
                        is_written: written,
                        is_read: read,
                        component_type,
                        cbuf_index: a.index,
                        cbuf_offset: a.offset,
                        count,
                        size_shift: shift,
                        handle_program: a.handle_program,
                    },
                )
            } else {
                descriptors::image(
                    &mut program.info,
                    ImageDescriptor {
                        texture_type: flags.texture_type(),
                        format: flags.image_format(),
                        is_written: written,
                        is_read: read,
                        is_integer: integer,
                        cbuf_index: a.index,
                        cbuf_offset: a.offset,
                        count,
                        size_shift: shift,
                        handle_program: a.handle_program,
                    },
                )
            }
        } else if flags.texture_type() == T::Buffer {
            descriptors::texture_buffer(
                &mut program.info,
                TextureBufferDescriptor {
                    component_type,
                    has_secondary: a.has_secondary,
                    cbuf_index: a.index,
                    cbuf_offset: a.offset,
                    shift_left: a.shift_left,
                    secondary_cbuf_index: a.secondary_index,
                    secondary_cbuf_offset: a.secondary_offset,
                    secondary_shift_left: a.secondary_shift_left,
                    count,
                    size_shift: shift,
                    handle_program: a.handle_program,
                },
            )
        } else {
            count = count.min(cap);
            flags.set_is_integer(integer);
            descriptors::texture(
                &mut program.info,
                TextureDescriptor {
                    texture_type: flags.texture_type(),
                    is_depth: flags.is_depth(),
                    is_multisample: multisample,
                    is_integer: integer,
                    has_secondary: a.has_secondary,
                    cbuf_index: a.index,
                    cbuf_offset: a.offset,
                    shift_left: a.shift_left,
                    secondary_cbuf_index: a.secondary_index,
                    secondary_cbuf_offset: a.secondary_offset,
                    secondary_shift_left: a.secondary_shift_left,
                    count,
                    size_shift: shift,
                    handle_program: a.handle_program,
                },
            )
        };
        flags.set_descriptor_index(index);
        ir.inst_mut(id)?.flags = flags.0;
        let array_index = if count > 1 {
            let mut e = Emitter::before(ir, block, id)?;
            let index = if a.handle_program.is_some() {
                a.dynamic_offset
            } else {
                e.emit(
                    O::ShiftRightLogical32,
                    &[a.dynamic_offset, Value::U32(shift)],
                    0,
                )?
            };
            e.emit(O::UMin32, &[index, Value::U32(count - 1)], 0)?
        } else {
            Value::None
        };
        ir.set_arg(id, 0, array_index)?;
        if !host.support_snorm_render_buffer
            && op == O::ImageFetch
            && flags.texture_type() == T::Buffer
        {
            let format = if a.handle_program.is_some() {
                P::A8B8G8R8_UNORM
            } else {
                let handle = tracker.handle(&a)?;
                tracker.env.read_texture_pixel_format(handle)?
            };
            snorm(ir, block, id, format)?;
        }
    }
    Ok(())
}
