use super::{BufferKind as K, EmitContext, Id, StoragePointers};
use crate::{CompileError, Result, artifact::ShaderInfo, diagnostics::FailureCategory, ir::Type};
use spirv::{Decoration as D, StorageClass as S};
impl EmitContext<'_> {
    pub(super) fn buffer_element(&self, kind: K) -> (Id, u32) {
        match kind {
            K::U8 => (self.types.u8, 1),
            K::S8 => (self.types.s8, 1),
            K::U16 => (self.types.u16, 2),
            K::S16 => (self.types.s16, 2),
            K::U32 => (self.types.u32[0], 4),
            K::F32 => (self.types.f32[0], 4),
            K::U64 => (self.types.u64, 8),
            K::U32x2 => (self.types.u32[1], 8),
            K::U32x4 => (self.types.u32[3], 16),
        }
    }
    pub(super) fn bind(&mut self, id: Id, binding: u32) -> Result<()> {
        self.builder.decorate(id, D::Binding, &[binding])?;
        self.builder.decorate(id, D::DescriptorSet, &[0])?;
        self.global_interface(id);
        Ok(())
    }
    fn uniform_view(&mut self, info: &ShaderInfo, kind: K) -> Result<()> {
        let (element, stride) = self.buffer_element(kind);
        let count = self.const_u32(65536 / stride)?;
        let array = self.builder.type_array(element, count)?;
        self.builder.decorate(array, D::ArrayStride, &[stride])?;
        let structure = self.builder.type_struct(&[array])?;
        self.builder.decorate(structure, D::Block, &[])?;
        self.builder
            .member_decorate(structure, 0, D::Offset, &[0])?;
        let pointer = self.builder.type_pointer(S::Uniform, structure)?;
        self.uniform_types[kind as usize] = self.builder.type_pointer(S::Uniform, element)?;
        for (index, d) in info.constant_buffer_descriptors.iter().enumerate() {
            let binding = self
                .layout
                .binding(crate::artifact::Category::Constant, index);
            let id = self.builder.variable(pointer, S::Uniform, None)?;
            self.bind(id, binding)?;
            let end = d
                .index
                .0
                .checked_add(d.count)
                .filter(|&end| end as usize <= self.cbufs.len())
                .ok_or_else(|| {
                    CompileError::new(
                        FailureCategory::ResourceLimit,
                        "Constant buffer descriptor range exceeds compiler capacity",
                    )
                })?;
            for bank in d.index.0..end {
                self.cbufs[bank as usize][kind as usize] = id;
            }
        }
        Ok(())
    }
    pub(super) fn define_constant_buffers(&mut self, info: &ShaderInfo) -> Result<()> {
        if info.constant_buffer_descriptors.is_empty() {
            return Ok(());
        }
        if !self.profile.support_descriptor_aliasing {
            self.uniform_view(info, K::U32x4)?;
            return Ok(());
        }
        let mut types = info.used_constant_buffer_types | info.used_indirect_cbuf_types;
        if (types & Type::U8).0 != 0 {
            if self.profile.support_int8 && self.profile.support_uniform_and_storage_buffer_8bit {
                self.uniform_view(info, K::U8)?;
                self.uniform_view(info, K::S8)?;
            } else {
                types |= Type::U32;
            }
        }
        if (types & Type::U16).0 != 0 {
            if self.profile.support_int16 && self.profile.support_uniform_and_storage_buffer_16bit {
                self.uniform_view(info, K::U16)?;
                self.uniform_view(info, K::S16)?;
            } else {
                types |= Type::U32;
            }
        }
        for (ty, kind) in [
            (Type::U32, K::U32),
            (Type::F32, K::F32),
            (Type::U32x2, K::U32x2),
        ] {
            if (types & ty).0 != 0 {
                self.uniform_view(info, kind)?;
            }
        }
        Ok(())
    }
    fn storage_view(&mut self, info: &ShaderInfo, kind: K) -> Result<()> {
        let (element, stride) = self.buffer_element(kind);
        let array = self.builder.type_runtime_array(element)?;
        self.builder.decorate(array, D::ArrayStride, &[stride])?;
        let structure = self.builder.type_struct(&[array])?;
        self.builder.decorate(structure, D::Block, &[])?;
        self.builder
            .member_decorate(structure, 0, D::Offset, &[0])?;
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/backend/spirv/spirv_emit_context.cpp#L317-L319
        if info.requires_coherent_global_memory {
            self.builder
                .member_decorate(structure, 0, D::Coherent, &[])?;
        }
        let pointer = self.builder.type_pointer(S::StorageBuffer, structure)?;
        let element = self.builder.type_pointer(S::StorageBuffer, element)?;
        self.storage_types[kind as usize] = StoragePointers {
            array: pointer,
            element,
        };
        let mut index = 0u32;
        for (descriptor, d) in info.storage_buffers_descriptors.iter().enumerate() {
            let binding = self
                .layout
                .binding(crate::artifact::Category::Storage, descriptor);
            let id = self.builder.variable(pointer, S::StorageBuffer, None)?;
            if matches!(
                d.address,
                crate::artifact::StorageAddress::Table(_)
                    | crate::artifact::StorageAddress::Ranges { .. }
            ) {
                self.builder.decorate(id, D::NonWritable, &[])?;
            }
            self.bind(id, binding)?;
            let end = index
                .checked_add(d.count)
                .filter(|&end| end as usize <= self.ssbos.len())
                .ok_or_else(|| {
                    CompileError::new(
                        FailureCategory::ResourceLimit,
                        "Storage descriptor range exceeds compiler capacity",
                    )
                })?;
            for slot in index..end {
                self.ssbos[slot as usize][kind as usize] = id;
            }
            index = end;
        }
        Ok(())
    }
    pub(super) fn define_storage_buffers(&mut self, info: &ShaderInfo) -> Result<()> {
        if info.storage_buffers_descriptors.is_empty() {
            return Ok(());
        }
        self.builder
            .extension("SPV_KHR_storage_buffer_storage_class")?;
        let types = if self.profile.support_descriptor_aliasing {
            info.used_storage_buffer_types | Type::U32
        } else {
            Type::U32
        };
        if self.profile.support_int8
            && self.profile.support_storage_buffer_8bit
            && (types & Type::U8).0 != 0
        {
            self.storage_view(info, K::U8)?;
            self.storage_view(info, K::S8)?;
        }
        if self.profile.support_int16
            && self.profile.support_storage_buffer_16bit
            && (types & Type::U16).0 != 0
        {
            self.storage_view(info, K::U16)?;
            self.storage_view(info, K::S16)?;
        }
        for (ty, kind) in [
            (Type::U32, K::U32),
            (Type::F32, K::F32),
            (Type::U64, K::U64),
            (Type::U32x2, K::U32x2),
            (Type::U32x4, K::U32x4),
        ] {
            if (types & ty).0 != 0 {
                self.storage_view(info, kind)?;
            }
        }
        Ok(())
    }
}
