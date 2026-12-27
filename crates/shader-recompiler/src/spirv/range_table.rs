//! Keep guest addresses in the shader. Only a checked offset into a retained
//! device range can reach a PhysicalStorageBuffer instruction.
use super::{BufferKind as K, EmitContext, Id};
use crate::{
    Result,
    artifact::{ShaderInfo, StorageAddress},
};
use spirv::{MemoryAccess, Op, Scope, StorageClass as S};

impl EmitContext<'_> {
    fn range_lookup(&mut self, info: &ShaderInfo, write: bool) -> Result<Id> {
        let u = self.types.u32[0];
        let wide = self.types.u64;
        let boolean = self.types.bool;
        let zero = self.constants.u32_zero;
        let ty = self.builder.type_function(wide, &[wide, wide])?;
        let function = self.builder.begin_function(wide, ty)?;
        let address = self.builder.parameter(wide)?;
        let width = self.builder.parameter(wide)?;
        self.builder.new_label()?;
        let ptr = self.builder.type_pointer(S::Function, u)?;
        let cursor = self.builder.variable(ptr, S::Function, None)?;
        let three = self.const_u32(3)?;
        let one = self.const_u32(1)?;
        let mask = self.builder.constant(wide, &[3, 0])?;
        let zero64 = self.builder.constant_null(wide)?;
        let low = self.op(Op::BitwiseAnd, wide, &[address, mask])?;
        let aligned = self.op(Op::IEqual, boolean, &[low, zero64])?;
        for (binding, d) in info.storage_buffers_descriptors.iter().enumerate() {
            if !d.address.is_range_table() || (write && !d.is_written) {
                continue;
            }
            // Three little-endian u64s per position. Unbound entries have
            // length zero. The table itself is read-only and host-owned.
            let table = self.ssbos[binding][K::U32x2 as usize];
            let ty = self.storage_types[K::U32x2 as usize].element;
            let count = match d.address {
                StorageAddress::Ranges { direct, indirect } => {
                    self.const_u32(3 * (direct.count_ones() + indirect.count_ones()))?
                }
                // The descriptor covers just the translated triples for this dispatch.
                StorageAddress::StridedRanges { .. } => {
                    self.builder.result(Op::ArrayLength, u, &[table.0, 0])?
                }
                _ => unreachable!(),
            };
            let head = self.builder.reserve_id()?;
            let body = self.builder.reserve_id()?;
            let next = self.builder.reserve_id()?;
            let end = self.builder.reserve_id()?;
            self.builder.instruction(Op::Store, &[cursor.0, zero.0])?;
            self.builder.instruction(Op::Branch, &[head.0])?;
            self.builder.label(head)?;
            let index = self.op(Op::Load, u, &[cursor])?;
            let more = self.op(Op::ULessThan, boolean, &[index, count])?;
            self.builder
                .instruction(Op::LoopMerge, &[end.0, next.0, 0])?;
            self.builder
                .instruction(Op::BranchConditional, &[more.0, body.0, end.0])?;
            self.builder.label(body)?;
            let load = |this: &mut Self, i| -> Result<Id> {
                let ptr = this.op(Op::AccessChain, ty, &[table, zero, i])?;
                let words = this.op(Op::Load, this.types.u32[1], &[ptr])?;
                this.op(Op::Bitcast, wide, &[words])
            };
            let base = load(self, index)?;
            let at = self.op(Op::IAdd, u, &[index, one])?;
            let length = load(self, at)?;
            let offset = self.op(Op::ISub, wide, &[address, base])?;
            let room = self.op(Op::UGreaterThanEqual, boolean, &[length, width])?;
            let last = self.op(Op::ISub, wide, &[length, width])?;
            let inside = self.op(Op::ULessThanEqual, boolean, &[offset, last])?;
            let valid = self.op(Op::LogicalAnd, boolean, &[room, inside])?;
            let valid = self.op(Op::LogicalAnd, boolean, &[valid, aligned])?;
            // Lookups are shared by all global instructions. A different
            // table may authorize a write to the same address. Keep searching
            // for that alias instead of granting it through a tail-only table.
            let valid = if write && d.write_extent.record_tail_only {
                let eight = self.builder.constant(wide, &[8, 0])?;
                let four = self.builder.constant(wide, &[4, 0])?;
                let half = self.op(Op::BitwiseAnd, wide, &[offset, eight])?;
                let tail = self.op(Op::INotEqual, boolean, &[half, zero64])?;
                let word = self.op(Op::IEqual, boolean, &[width, four])?;
                let allowed = self.op(Op::LogicalAnd, boolean, &[word, tail])?;
                self.op(Op::LogicalAnd, boolean, &[valid, allowed])?
            } else {
                valid
            };
            let hit = self.builder.reserve_id()?;
            let miss = self.builder.reserve_id()?;
            self.builder.instruction(Op::SelectionMerge, &[miss.0, 0])?;
            self.builder
                .instruction(Op::BranchConditional, &[valid.0, hit.0, miss.0])?;
            self.builder.label(hit)?;
            let at = self.op(Op::IAdd, u, &[at, one])?;
            let host = load(self, at)?;
            let translated = self.op(Op::IAdd, wide, &[host, offset])?;
            self.builder.instruction(Op::ReturnValue, &[translated.0])?;
            self.builder.label(miss)?;
            self.builder.instruction(Op::Branch, &[next.0])?;
            self.builder.label(next)?;
            let index = self.op(Op::IAdd, u, &[index, three])?;
            self.builder.instruction(Op::Store, &[cursor.0, index.0])?;
            self.builder.instruction(Op::Branch, &[head.0])?;
            self.builder.label(end)?;
        }
        self.builder.instruction(Op::ReturnValue, &[zero64.0])?;
        self.builder.end_function()?;
        Ok(function)
    }

    fn range_access(&mut self, lookup: Id, kind: K, op: Op) -> Result<Id> {
        let (element, bytes) = self.buffer_element(kind);
        let wide = self.types.u64;
        let result = if op == Op::Store {
            self.types.void
        } else {
            element
        };
        let args = [wide, element];
        let ty = self
            .builder
            .type_function(result, &args[..if op == Op::Load { 1 } else { 2 }])?;
        let f = self.builder.begin_function(result, ty)?;
        let addr = self.builder.parameter(wide)?;
        let input = if op == Op::Load {
            Id::NONE
        } else {
            self.builder.parameter(element)?
        };
        self.builder.new_label()?;
        let width = self.builder.constant(wide, &[bytes, 0])?;
        let native = self.op(Op::FunctionCall, wide, &[lookup, addr, width])?;
        let null = self.builder.constant_null(wide)?;
        let valid = self.op(Op::INotEqual, self.types.bool, &[native, null])?;
        let yes = self.builder.reserve_id()?;
        let end = self.builder.reserve_id()?;
        self.builder.instruction(Op::SelectionMerge, &[end.0, 0])?;
        self.builder
            .instruction(Op::BranchConditional, &[valid.0, yes.0, end.0])?;
        self.builder.label(yes)?;
        let ty = self
            .builder
            .type_pointer(S::PhysicalStorageBuffer, element)?;
        let ptr = self.op(Op::ConvertUToPtr, ty, &[native])?;
        let aligned = MemoryAccess::ALIGNED.bits();
        if op == Op::Store {
            self.builder
                .instruction(Op::Store, &[ptr.0, input.0, aligned, 4])?;
            self.builder.instruction(Op::Branch, &[end.0])?;
            self.builder.label(end)?;
            self.builder.instruction(Op::Return, &[])?;
        } else {
            let value = if op == Op::Load {
                self.builder
                    .result(Op::Load, element, &[ptr.0, aligned, 4])?
            } else {
                let scope = self.const_u32(Scope::Device as u32)?;
                self.op(op, element, &[ptr, scope, self.constants.u32_zero, input])?
            };
            self.builder.instruction(Op::ReturnValue, &[value.0])?;
            self.builder.label(end)?;
            let zero = self.builder.constant_null(element)?;
            self.builder.instruction(Op::ReturnValue, &[zero.0])?;
        }
        self.builder.end_function()?;
        Ok(f)
    }

    pub(super) fn define_range_accessors(&mut self, info: &ShaderInfo) -> Result<()> {
        if !self.profile.support_descriptor_aliasing {
            return Err(crate::CompileError::new(
                crate::diagnostics::FailureCategory::Unsupported,
                "Native range tables require typed storage views",
            ));
        }
        let read = self.range_lookup(info, false)?;
        let write = self.range_lookup(info, true)?;
        self.objects.load_global_func_u32 = self.range_access(read, K::U32, Op::Load)?;
        self.objects.load_global_func_u32x2 = self.range_access(read, K::U32x2, Op::Load)?;
        self.objects.load_global_func_u32x4 = self.range_access(read, K::U32x4, Op::Load)?;
        self.objects.write_global_func_u32 = self.range_access(write, K::U32, Op::Store)?;
        self.objects.write_global_func_u32x2 = self.range_access(write, K::U32x2, Op::Store)?;
        self.objects.write_global_func_u32x4 = self.range_access(write, K::U32x4, Op::Store)?;
        self.objects.add_global = self.range_access(write, K::U32, Op::AtomicIAdd)?;
        self.objects.max_global = self.range_access(write, K::U32, Op::AtomicUMax)?;
        Ok(())
    }
}
