//! Owned inputs for native host utility shaders. Guest cache banks and descriptor
//! queues do not pass through this capture API.
use super::*;
impl HostBinding {
    fn same_selection(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::NullBuffer, Self::NullBuffer) | (Self::NullImage, Self::NullImage) => true,
            (Self::UniformBytes(a), Self::UniformBytes(b)) => Arc::ptr_eq(a, b),
            (
                Self::UniformBytesWithIndirect {
                    bytes: a,
                    offset: x,
                    field: f,
                },
                Self::UniformBytesWithIndirect {
                    bytes: b,
                    offset: y,
                    field: g,
                },
            ) => x == y && f == g && Arc::ptr_eq(a, b),
            (Self::PointerTable(a), Self::PointerTable(b)) => Arc::ptr_eq(a, b),
            (
                Self::Buffer {
                    buffer: a,
                    offset: x,
                    size: m,
                },
                Self::Buffer {
                    buffer: b,
                    offset: y,
                    size: n,
                },
            ) => a.id == b.id && Arc::ptr_eq(&a.native, &b.native) && x == y && m == n,
            (
                Self::TexelBuffer {
                    buffer: a,
                    offset: x,
                    size: m,
                    format: f,
                    element_bytes: e,
                },
                Self::TexelBuffer {
                    buffer: b,
                    offset: y,
                    size: n,
                    format: g,
                    element_bytes: h,
                },
            ) => {
                a.id == b.id
                    && Arc::ptr_eq(&a.native, &b.native)
                    && x == y
                    && m == n
                    && f == g
                    && e == h
            }
            (Self::Image(a), Self::Image(b)) => a.id == b.id && Arc::ptr_eq(&a.native, &b.native),
            (
                Self::CombinedImageSampler {
                    image: a,
                    sampler: x,
                },
                Self::CombinedImageSampler {
                    image: b,
                    sampler: y,
                },
            ) => a.id == b.id && Arc::ptr_eq(&a.native, &b.native) && x.identity() == y.identity(),
            (Self::Sampler(a), Self::Sampler(b)) => a.identity() == b.identity(),
            _ => false,
        }
    }
}
impl Residency<'_> {
    pub(crate) fn new_nvn_program(
        &self,
        pipeline: NativePipeline,
    ) -> Result<HostProgram, VulkanError> {
        let capacity = pipeline.layout.key.bindings.len();
        let mut program = self.new_host_program(pipeline)?;
        program.direct_entries = Some(Vec::with_capacity(capacity).into());
        Ok(program)
    }
    fn new_host_program(&self, pipeline: NativePipeline) -> Result<HostProgram, VulkanError> {
        if !Arc::ptr_eq(&pipeline.owner, &self.runtime.device.owner) {
            return Err(VulkanError::InvalidResource(
                "program pipeline belongs to another device",
            ));
        }
        Ok(HostProgram {
            binding_revision: self.texture_cache.binding_revision.into(),
            dynamic_offsets: vec![0; pipeline.layout.dynamic_bindings.len()],
            pipeline,
            record: Default::default(),
            bindings: Vec::new(),
            direct_entries: None,
        })
    }
    pub fn prepare_host_program(
        &self,
        pipeline: NativePipeline,
        bindings: &[HostBinding],
    ) -> Result<HostProgram, VulkanError> {
        let mut program = self.new_host_program(pipeline)?;
        // Explicit host inputs retain their native captures until GPU completion.
        for (index, binding) in bindings.iter().enumerate() {
            self.capture_host_binding(&mut program, index, binding)?;
        }
        self.finish_host_capture(&mut program)?;
        Ok(program)
    }
    pub(crate) fn update_host_binding(
        &self,
        program: &mut HostProgram,
        index: usize,
        input: &HostBinding,
    ) -> Result<(), VulkanError> {
        if program
            .bindings
            .get(index)
            .is_none_or(|old| !old.same_selection(input))
        {
            self.capture_host_binding(program, index, input)?;
            if let Some(entries) = &mut program.direct_entries {
                let entries = entries.get_mut();
                let record = program.record.get_mut();
                record.payload = None;
                let entry = match input {
                    HostBinding::Image(view) => crate::cache::DescriptorEntry {
                        image: vk::DescriptorImageInfo::default()
                            .image_view(view.native.handle)
                            .image_layout(vk::ImageLayout::GENERAL),
                    },
                    HostBinding::NullImage => crate::cache::DescriptorEntry {
                        image: vk::DescriptorImageInfo::default()
                            .image_layout(vk::ImageLayout::GENERAL),
                    },
                    HostBinding::Sampler(sampler) => crate::cache::DescriptorEntry {
                        image: vk::DescriptorImageInfo::default()
                            .sampler(sampler.handle)
                            .image_layout(vk::ImageLayout::GENERAL),
                    },
                    HostBinding::UniformBytes(_) | HostBinding::UniformBytesWithIndirect { .. } => {
                        crate::cache::DescriptorEntry {
                            buffer: Default::default(),
                        }
                    }
                    HostBinding::TexelBuffer {
                        buffer,
                        offset,
                        size,
                        format,
                        ..
                    } => crate::cache::DescriptorEntry {
                        texel: buffer.native.texel_view(*offset, *size, *format)?,
                    },
                    HostBinding::NullBuffer => crate::cache::DescriptorEntry {
                        buffer: vk::DescriptorBufferInfo::default().range(vk::WHOLE_SIZE),
                    },
                    HostBinding::Buffer {
                        buffer,
                        offset,
                        size,
                    } => {
                        let dynamic = program
                            .pipeline
                            .layout
                            .dynamic_bindings
                            .binary_search(&index)
                            .ok()
                            .map_or(0, |i| u64::from(program.dynamic_offsets[i]));
                        crate::cache::DescriptorEntry {
                            buffer: vk::DescriptorBufferInfo::default()
                                .buffer(buffer.native.handle)
                                .offset(*offset - dynamic)
                                .range(*size),
                        }
                    }
                    HostBinding::PointerTable(binding) => {
                        let dynamic = program
                            .pipeline
                            .layout
                            .dynamic_bindings
                            .binary_search(&index)
                            .ok()
                            .map_or(0, |i| u64::from(program.dynamic_offsets[i]));
                        crate::cache::DescriptorEntry {
                            buffer: vk::DescriptorBufferInfo::default()
                                .buffer(binding.table.handle)
                                .offset(binding.offset - dynamic)
                                .range(binding.size),
                        }
                    }
                    HostBinding::CombinedImageSampler { image, sampler } => {
                        crate::cache::DescriptorEntry {
                            image: vk::DescriptorImageInfo::default()
                                .image_view(image.native.handle)
                                .image_layout(vk::ImageLayout::GENERAL)
                                .sampler(sampler.handle),
                        }
                    }
                };
                if index == entries.len() {
                    entries.push(entry);
                } else {
                    entries[index] = entry;
                }
            }
        }
        Ok(())
    }

    /// Like Eden's binding updates, changing a range does not rebuild an access
    /// list. The recorder consumes the native slots and compiled shader roles.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/buffer_cache.h
    fn capture_host_binding(
        &self,
        program: &mut HostProgram,
        index: usize,
        binding: &HostBinding,
    ) -> Result<(), VulkanError> {
        let pipeline = &program.pipeline;
        let reflected =
            pipeline
                .layout
                .key
                .bindings
                .get(index)
                .ok_or(VulkanError::InvalidResource(
                    "program binding slot exceeds its layout",
                ))?;
        let uniform = matches!(
            reflected.kind,
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
        );
        let limits = &self.runtime.device.profile().limits;
        if !self.input_binding_current(binding) {
            return Err(VulkanError::InvalidResource(
                "program selects a retired native binding",
            ));
        }
        self.validate_binding(reflected.kind, binding)?;
        if !uniform && let Ok(slot) = pipeline.layout.dynamic_bindings.binary_search(&index) {
            program.dynamic_offsets[slot] = match binding {
                HostBinding::Buffer {
                    buffer,
                    offset,
                    size,
                } => {
                    pipeline
                        .layout
                        .split_buffer_offset(
                            index,
                            self.buffer_cache.get(buffer.id).native.size(),
                            *offset,
                            *size,
                            limits,
                        )?
                        .1
                }
                HostBinding::PointerTable(binding) => {
                    pipeline
                        .layout
                        .split_buffer_offset(
                            index,
                            binding.table.size(),
                            binding.offset,
                            binding.size,
                            limits,
                        )?
                        .1
                }
                HostBinding::NullBuffer => 0,
                _ => {
                    return Err(VulkanError::InvalidResource(
                        "dynamic binding requires a buffer",
                    ));
                }
            };
        }
        if index == program.bindings.len() {
            program.bindings.push(binding.clone());
        } else {
            *program
                .bindings
                .get_mut(index)
                .ok_or(VulkanError::InvalidResource(
                    "initial program slots are not in order",
                ))? = binding.clone();
        }
        Ok(())
    }
    fn finish_host_capture(&self, program: &mut HostProgram) -> Result<(), VulkanError> {
        if program.bindings.len() != program.pipeline.layout.key.bindings.len()
            || !self.host_program_current(program)
        {
            return Err(VulkanError::InvalidResource(
                "program has incomplete or retired binding slots",
            ));
        }
        program
            .binding_revision
            .store(self.texture_cache.binding_revision, Ordering::Relaxed);
        Ok(())
    }
    fn validate_binding(
        &self,
        kind: vk::DescriptorType,
        binding: &HostBinding,
    ) -> Result<(), VulkanError> {
        match binding {
            HostBinding::UniformBytes(bytes)
            | HostBinding::UniformBytesWithIndirect { bytes, .. } => {
                if !matches!(
                    kind,
                    vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                ) || bytes.is_empty()
                    || bytes.len() > 65536
                {
                    return Err(VulkanError::InvalidResource(
                        "invalid inline uniform binding",
                    ));
                }
                if let HostBinding::UniformBytesWithIndirect { offset, .. } = binding
                    && (!offset.is_multiple_of(4)
                        || bytes
                            .get(*offset..)
                            .is_none_or(|tail| tail.is_empty() || !tail.len().is_multiple_of(4)))
                {
                    return Err(VulkanError::InvalidResource(
                        "invalid indirect uniform field extent",
                    ));
                }
            }
            HostBinding::NullBuffer => {
                if !self.runtime.device.profile().null_descriptor
                    || !matches!(
                        kind,
                        vk::DescriptorType::STORAGE_BUFFER
                            | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                            | vk::DescriptorType::UNIFORM_BUFFER
                            | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                    )
                {
                    return Err(VulkanError::InvalidResource(
                        "null buffer descriptor is not supported for this binding",
                    ));
                }
            }
            HostBinding::NullImage => {
                if kind != vk::DescriptorType::STORAGE_IMAGE
                    || !self.runtime.device.profile().null_descriptor
                {
                    return Err(VulkanError::InvalidResource(
                        "null storage image requires nullDescriptor",
                    ));
                }
            }
            HostBinding::PointerTable(_) => {
                if !matches!(
                    kind,
                    vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                ) {
                    return Err(VulkanError::InvalidResource(
                        "pointer table requires a storage buffer binding",
                    ));
                }
            }
            HostBinding::Buffer {
                buffer,
                offset,
                size,
            }
            | HostBinding::TexelBuffer {
                buffer,
                offset,
                size,
                ..
            } => {
                self.check_buffer_range(buffer.id, *offset, *size)?;
            }
            HostBinding::Image(view) | HostBinding::CombinedImageSampler { image: view, .. } => {
                let image = self.texture_cache.get(view.image);
                let description = &self.texture_cache.views[view.id].description;
                if kind == vk::DescriptorType::STORAGE_IMAGE
                    && description.swizzle != [vk::ComponentSwizzle::IDENTITY; 4]
                {
                    return Err(VulkanError::InvalidResource(
                        "storage image descriptors require identity component mapping",
                    ));
                }
                if description.aspects
                    == vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
                {
                    return Err(VulkanError::InvalidResource(
                        "shader descriptors require an individual depth or stencil view aspect",
                    ));
                }
                let usage = if kind == vk::DescriptorType::STORAGE_IMAGE {
                    vk::ImageUsageFlags::STORAGE
                } else {
                    vk::ImageUsageFlags::SAMPLED
                };
                if !image.description.usage.contains(usage) {
                    return Err(VulkanError::InvalidResource(
                        "shader image requires sampled/storage usage",
                    ));
                }
            }
            HostBinding::Sampler(_)
                if kind == vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    && !self.runtime.device.profile().null_descriptor =>
            {
                return Err(VulkanError::InvalidResource(
                    "null sampled image requires nullDescriptor",
                ));
            }
            HostBinding::Sampler(_) => {}
        }
        Ok(())
    }
}
