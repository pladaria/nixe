use super::*;
use crate::ir::{GLOBAL_COHERENT, Opcode as O};

// @SIMPLIFICATION: LDGSTS groups complete synchronously. The source predicate
// disables only the global load, unlike the outer execution predicate.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L1757-L1787
pub(super) fn global_to_shared(
    code: &mut CodeBlock<'_>,
    metadata: &crate::environment::EnvironmentMetadata,
    i: Instruction,
) -> Result<()> {
    let mode = i.bits(64, 32);
    let promoted = mode & !0x0780003f == 0x08101d40;
    let descriptor = mode & !0x0380007e == 0x0c101c00;
    if (!promoted && !descriptor) || i.bits(44, 4) != 0 || i.bits(24, 1) != 0 {
        return Err(unsupported("Native global-to-shared copy mode"));
    }
    let mut visitor = Visitor {
        metadata,
        emit: Emitter::new(code.ir, code.current)?,
        instruction: i,
    };
    let pred = Pred::new(i.bits(87, 3) as u8)?;
    let enabled = visitor
        .emit
        .get_pred(pred, i.bits(if promoted { 90 } else { 70 }, 1) != 0)?;
    let base = visitor.reg(i.bits(16, 8))?;
    let offset = (i.bits(48, 16) as i16 as i32) << 4;
    let shared = visitor.emit.i_add(base, Value::U32(offset as u32))?;
    let global = visitor.address_pair(i.bits(24, 8), false)?;
    let offset = (i.bits(32, 12) as i32) << 20 >> 20;
    let global = visitor.emit.i_add(global, Value::U64(offset as u64))?;
    let copy = |emit: &mut Emitter<'_>, load: bool| -> Result<()> {
        let value = if load {
            emit.emit(O::LoadGlobal128, &[global], 0)?
        } else {
            emit.composite_construct(&[Value::U32(0); 4])?
        };
        emit.write_shared(128, shared, value)?;
        Ok(())
    };
    if let Value::U1(load) = enabled {
        return copy(&mut visitor.emit, load);
    }
    let disabled = visitor.emit.logical_not(enabled)?;
    let yes = visitor.emit.condition_ref(enabled)?;
    let no = visitor.emit.condition_ref(disabled)?;
    code.if_then(yes, |ir, block| copy(&mut Emitter::new(ir, block)?, true))?;
    code.if_then(no, |ir, block| copy(&mut Emitter::new(ir, block)?, false))
}

#[test]
fn disabled_ldgsts_zero_fills_without_loading_global_memory() -> Result<()> {
    let mut ir = crate::ir::Ir::new()?;
    let block = ir.new_block()?;
    let mut code = CodeBlock {
        ir: &mut ir,
        current: block,
        syntax: &mut Vec::new(),
    };
    // LDGSTS.E.BYPASS.128 [R13], desc[UR8][R2.64], !PT
    global_to_shared(
        &mut code,
        &Default::default(),
        Instruction(0x0003e200_0f901c48_00000000_020d7fae),
    )?;
    assert_eq!(code.current, block);
    let instructions = ir.block(block)?.instructions();
    assert!(
        instructions
            .iter()
            .all(|&id| ir.inst(id).unwrap().opcode() != O::LoadGlobal128)
    );
    let store = ir.inst(*instructions.last().unwrap())?;
    assert_eq!(store.opcode(), O::WriteSharedU128);
    let Value::Inst(zero) = store.arg(1)? else {
        panic!("expected zero vector")
    };
    for component in 0..4 {
        assert_eq!(ir.inst(zero)?.arg(component)?, Value::U32(0));
    }
    Ok(())
}

impl Visitor<'_> {
    pub(super) fn local_memory(&mut self) -> Result<()> {
        // LDL/STL use invocation-private byte addresses, with an optional
        // uniform base added to the lane's address register.
        // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L3065-L3112
        let i = self.instruction;
        let store = i.opcode() != 0x983;
        let uniform = i.bits(91, 1) != 0;
        let kind = i.bits(73, 3);
        let words = if kind == 6 {
            4
        } else if kind == 5 {
            2
        } else {
            1
        };
        let bytes = if kind < 2 {
            1
        } else if kind < 4 {
            2
        } else {
            4
        };
        let data = i.bits(if store { 32 } else { 16 }, 8);
        let base = Reg(i.bits(24, 8) as u8);
        let offset = i.bits(40, 24);
        let variable = (if store { 0xe00 } else { 0x200e00 })
            | if uniform {
                0x08000000 | if store { 0x3f } else { 0 }
            } else {
                0
            };
        if kind > 6
            || i.bits(64, 32) & !variable != 0x00100000
            || (store && i.bits(16, 8) != 0)
            || (!store && (data == 255 || (!uniform && i.bits(32, 8) != 0)))
            || (i.opcode() == 0x987 && !uniform)
            || (data != 255 && (!data.is_multiple_of(words) || data + words > 255))
            || offset & (bytes - 1) != 0
            || offset + bytes * words > 0x800000
            // A fixed displacement from RZ can use the existing bounds
            // handling even when the declared positive allocation is empty.
            || (self.metadata.local_memory_size == 0 && (base != Reg::RZ || uniform))
        {
            return Err(unsupported(
                "Native local memory size/addressing/register mode",
            ));
        }
        let mut address = if base == Reg::RZ {
            Value::U32(0)
        } else {
            self.emit.get_reg(base)?
        };
        if uniform {
            let base = self.ureg(i.bits(if store { 64 } else { 32 }, if store { 6 } else { 8 }))?;
            address = self.emit.i_add(address, base)?;
        }
        let address = if let Value::U32(base) = address {
            Value::U32(base.wrapping_add(offset))
        } else {
            self.emit.i_add(address, Value::U32(offset))?
        };
        for index in 0..words {
            let at = if let Value::U32(base) = address {
                Value::U32(base.wrapping_add(index * 4))
            } else {
                self.emit.i_add(address, Value::U32(index * 4))?
            };
            if store && matches!(at, Value::U32(at) if at >= self.metadata.local_memory_size) {
                continue;
            }
            // @SIMPLIFICATION: dynamic local stores trust the guest compiler's
            // declared spill/array bounds. Constant out-of-range stores are
            // discarded, and loads preserve the reference's zero-result check.
            // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/shader_recompiler/frontend/maxwell/translate/impl/load_store_local_shared.cpp#L90-L188
            let in_range = match at {
                _ if store => Value::U1(true),
                Value::U32(at) => Value::U1(at < self.metadata.local_memory_size),
                _ => {
                    self.emit
                        .i_less_than(at, Value::U32(self.metadata.local_memory_size), false)?
                }
            };
            let word = if let Value::U32(at) = at {
                Value::U32(at / 4)
            } else {
                self.emit.shift_right_logical(at, Value::U32(2))?
            };
            let register = Reg(if data == 255 {
                255
            } else {
                (data + index) as u8
            });
            let mut value = if store {
                self.emit.get_reg(register)?
            } else if in_range == Value::U1(false) {
                Value::U32(0)
            } else {
                let value = self.emit.load_local(word)?;
                self.emit.select(in_range, value, Value::U32(0))?
            };
            if bytes < 4 {
                let shift = self.emit.shift_left_logical(at, Value::U32(3))?;
                let shift = self
                    .emit
                    .bitwise_and(shift, Value::U32(if bytes == 1 { 24 } else { 16 }))?;
                value = if store {
                    let old = self.emit.load_local(word)?;
                    self.emit
                        .bit_field_insert(old, value, shift, Value::U32(bytes * 8))?
                } else {
                    self.emit.bit_field_extract(
                        value,
                        shift,
                        Value::U32(bytes * 8),
                        matches!(kind, 1 | 3),
                    )?
                };
            }
            if store {
                self.emit.write_local(word, value)?;
            } else {
                self.emit.set_reg(register, value)?;
            }
        }
        Ok(())
    }

    pub(super) fn shared_increment(&mut self) -> Result<()> {
        // ATOMS.POPC.INC.32, with the old value discarded in RZ.
        // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L1458-L1473
        let i = self.instruction;
        let offset = ((i.bits(40, 24) as i32) << 8 >> 8) as u32;
        if i.bits(16, 8) != 255
            || i.bits(32, 8) != 0
            || offset & 3 != 0
            || i.bits(64, 32) & !0xc000 != 0x0d00003f
        {
            return Err(unsupported("Native shared increment mode"));
        }
        let mut address = self.reg(i.bits(24, 8))?;
        let stride = i.bits(78, 2);
        if stride != 0 {
            address = self
                .emit
                .shift_left_logical(address, Value::U32(stride + 1))?;
        }
        let address = self.emit.i_add(address, Value::U32(offset))?;
        // @SIMPLIFICATION: omit warp coalescing for the no-result form. Atomic
        // increments by participating invocations preserve the counter and its
        // workgroup-barrier ordering without exposing per-lane return values.
        self.emit.shared_atomic_i_add(address, Value::U32(1))?;
        Ok(())
    }

    pub(super) fn shared_atomic(&mut self) -> Result<()> {
        let i = self.instruction;
        let operation = i.bits(87, 4);
        let offset = ((i.bits(40, 24) as i32) << 8 >> 8) as u32;
        if i.bits(64, 32) & !0x07800200 != 0 || operation > 8 || offset & 3 != 0 {
            return Err(unsupported("Native shared atomic mode"));
        }
        // ATOMS uses a signed 24-bit byte displacement, verified with nvdisasm.
        // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L1475-L1486
        let address = self.reg(i.bits(24, 8))?;
        let address = self.emit.i_add(address, Value::U32(offset))?;
        let value = self.reg(i.bits(32, 8))?;
        let signed = i.bits(73, 1) != 0;
        let result = match operation {
            0 => self.emit.shared_atomic_i_add(address, value)?,
            1 => self.emit.shared_atomic_i_min(address, value, signed)?,
            2 => self.emit.shared_atomic_i_max(address, value, signed)?,
            3 => self.emit.shared_atomic_inc(address, value)?,
            4 => self.emit.shared_atomic_dec(address, value)?,
            5 => self.emit.shared_atomic_and(address, value)?,
            6 => self.emit.shared_atomic_or(address, value)?,
            7 => self.emit.shared_atomic_xor(address, value)?,
            _ => self.emit.shared_atomic_exchange(address, value)?,
        };
        self.write(result)
    }

    pub(super) fn shared_memory(&mut self) -> Result<()> {
        let i = self.instruction;
        let kind = i.bits(73, 3);
        let stride = i.bits(78, 2);
        let store = i.opcode() != 0x984;
        let uniform = i.opcode() != 0x388 && i.bits(91, 1) != 0;
        let variable = if uniform {
            if store { 0x080000ff } else { 0x08000000 }
        } else {
            0
        };
        if kind > 6
            || i.bits(64, 32) & !variable != (kind << 9 | stride << 14)
            || (!uniform && (!store && i.bits(32, 8) != 0 || i.opcode() == 0x988))
        {
            return Err(unsupported("Native shared memory addressing mode"));
        }
        let (bits, signed) = match kind {
            0 => (8, false),
            1 => (8, true),
            2 => (16, false),
            3 => (16, true),
            _ => (32 << (kind - 4), false),
        };
        let words = (bits / 32).max(1);
        let data = i.bits(if store { 32 } else { 16 }, 8);
        let alignment = if store { words.min(2) } else { words };
        if data != 255 && (!data.is_multiple_of(alignment) || data + words > 255) {
            return Err(unsupported("Native shared memory register alignment"));
        }
        let mut address = self.reg(i.bits(24, 8))?;
        if stride != 0 {
            address = self
                .emit
                .shift_left_logical(address, Value::U32(stride + 1))?;
        }
        if uniform {
            let base = self.ureg(i.bits(if store { 64 } else { 32 }, 8))?;
            address = self.emit.i_add(address, base)?;
        }
        let offset = ((i.bits(40, 24) as i32) << 8 >> 8) as u32;
        address = self.emit.i_add(address, Value::U32(offset))?;
        if store {
            let mut values = [Value::None; 4];
            for (word, value) in values.iter_mut().enumerate().take(words as usize) {
                *value = self.reg(if data == 255 {
                    data
                } else {
                    data + word as u32
                })?;
            }
            let value = if words == 1 {
                values[0]
            } else {
                self.emit.composite_construct(&values[..words as usize])?
            };
            self.emit.write_shared(bits, address, value)?;
        } else {
            let value = self.emit.load_shared(bits, signed, address)?;
            for word in 0..words {
                let component = if words == 1 {
                    value
                } else {
                    self.emit.composite_extract(value, word as usize)?
                };
                self.emit.set_reg(
                    Reg(if data == 255 {
                        255
                    } else {
                        (data + word) as u8
                    }),
                    component,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn global_atomic(&mut self) -> Result<()> {
        let i = self.instruction;
        let uniform = i.opcode() == 0x9a8;
        let operation = i.bits(87, 4);
        if if uniform {
            i.bits(24, 8) != 255 || i.bits(64, 32) & !0x3f != 0x081ee140
        } else {
            i.bits(64, 32) & !0x07800000 != 0x001ee100 || operation > 8
        } {
            return Err(unsupported("Native global atomic mode"));
        }
        let register = if uniform {
            i.bits(64, 6)
        } else {
            i.bits(24, 8)
        };
        let base = self.address_pair(register, uniform)?;
        let offset = ((i.bits(40, 24) as i32) << 8 >> 8) as u64;
        let address = self.emit.i_add(base, Value::U64(offset))?;
        let value = self.reg(i.bits(32, 8))?;
        let result = self.integer_atomic(address, value, operation, false)?;
        self.write(result)
    }

    fn integer_atomic(
        &mut self,
        address: Value,
        value: Value,
        operation: u32,
        signed: bool,
    ) -> Result<Value> {
        match operation {
            0 => self.emit.global_atomic_i_add(address, value),
            1 => self.emit.global_atomic_i_min(address, value, signed),
            2 => self.emit.global_atomic_i_max(address, value, signed),
            3 => self.emit.global_atomic_inc(address, value),
            4 => self.emit.global_atomic_dec(address, value),
            5 => self.emit.global_atomic_and(address, value),
            6 => self.emit.global_atomic_or(address, value),
            7 => self.emit.global_atomic_xor(address, value),
            8 => self.emit.global_atomic_exchange(address, value),
            _ => Err(unsupported("Native integer atomic operation")),
        }
    }
    pub(super) fn global_reduction(&mut self) -> Result<()> {
        let i = self.instruction;
        let kind = i.bits(73, 3);
        let operation = i.bits(87, 3);
        let uniform = i.bits(24, 8) == 255;
        let variable = 0x03800e00 | if uniform { 0x3f } else { 0 };
        let mode = if uniform { 0x0c10e100 } else { 0x0010e100 };
        // RED.E.STRONG.GPU carries no result register. Its global operation
        // remains atomic when lowered to a physical storage-buffer binding.
        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L1327-L1349
        if i.bits(64, 32) & !variable != mode
            || !matches!(kind, 0 | 1 | 3)
            || (kind == 3 && operation != 0)
            || matches!(operation, 3 | 4)
        {
            return Err(unsupported("Native global reduction format/operation"));
        }
        let base = self.address_pair(
            if uniform {
                i.bits(64, 6)
            } else {
                i.bits(24, 8)
            },
            uniform,
        )?;
        let offset = ((i.bits(40, 24) as i32) << 8 >> 8) as u64;
        let address = self.emit.i_add(base, Value::U64(offset))?;
        let value = self.reg(i.bits(32, 8))?;
        if kind == 3 {
            let value = self.emit.bit_cast(Type::F32, value)?;
            self.emit.global_atomic_f32_add(
                address,
                value,
                FpControl {
                    no_contraction: false,
                    rounding: FpRounding::RN,
                    fmz_mode: FmzMode::FTZ,
                },
            )?;
        } else {
            self.integer_atomic(address, value, operation, kind == 1)?;
        }
        Ok(())
    }

    fn address_words(&mut self, register: u32, uniform: bool) -> Result<[Value; 2]> {
        if register == if uniform { 63 } else { 255 } {
            return Ok([Value::U32(0); 2]);
        }
        if register & 1 != 0 || register >= if uniform { 62 } else { 254 } {
            return Err(unsupported("Native memory address register pair"));
        }
        let low = self.register(register, uniform)?;
        let high = self.register(register + 1, uniform)?;
        Ok([low, high])
    }
    fn address_pair(&mut self, register: u32, uniform: bool) -> Result<Value> {
        let words = self.address_words(register, uniform)?;
        let pair = self.emit.composite_construct(&words)?;
        self.emit.pack_uint2x32(pair)
    }

    fn uniform_address(&mut self, base: u32, offset: u32, wide: bool) -> Result<Value> {
        let base = self.address_words(base, true)?;
        let offset = if wide {
            self.address_words(offset, false)?
        } else {
            [self.reg(offset)?, Value::U32(0)]
        };
        // Keep both halves and the carry explicit. This also preserves pointer
        // provenance for storage-buffer rebasing without host 64-bit arithmetic.
        let low = self.emit.i_add(base[0], offset[0])?;
        let carry = self.emit.get_carry_from_op(low)?;
        let carry = self.emit.select(carry, Value::U32(1), Value::U32(0))?;
        let high = self.emit.i_add(base[1], offset[1])?;
        let high = self.emit.i_add(high, carry)?;
        let pair = self.emit.composite_construct(&[low, high])?;
        self.emit.pack_uint2x32(pair)
    }
    pub(super) fn global_store(&mut self) -> Result<()> {
        let i = self.instruction;
        let size = i.bits(73, 3);
        let words = if size <= 4 { 1 } else { 1 << (size - 4) };
        let data = i.bits(32, 8);
        if size > 6 || (data != 255 && (!data.is_multiple_of(words) || data + words > 255)) {
            return Err(unsupported("Native global store size/data registers"));
        }
        let address = self.global_address()?;
        let mut values = [Value::U32(0); 4];
        for (word, value) in values[..words as usize].iter_mut().enumerate() {
            *value = self.reg(if data == 255 { 255 } else { data + word as u32 })?;
        }
        let value = if words == 1 {
            values[0]
        } else {
            self.emit.composite_construct(&values[..words as usize])?
        };
        let op = match size {
            0 => O::WriteGlobalU8,
            1 => O::WriteGlobalS8,
            2 => O::WriteGlobalU16,
            3 => O::WriteGlobalS16,
            4 => O::WriteGlobal32,
            5 => O::WriteGlobal64,
            6 => O::WriteGlobal128,
            _ => unreachable!(),
        };
        let policy = if self.strong_gpu() {
            GLOBAL_COHERENT
        } else {
            0
        };
        self.emit.emit(op, &[address, value], policy)?;
        Ok(())
    }
    // LDG.E.STRONG.GPU is memory order 7. MKW also uses this order for
    // STG.E (0x0c10e906). Bit 78 is otherwise reserved in these forms.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L2066-L2095
    fn strong_gpu(&self) -> bool {
        matches!(self.instruction.opcode(), 0x981 | 0x986) && self.instruction.bits(77, 4) == 7
    }
    pub(super) fn global_load(&mut self) -> Result<()> {
        let address = self.global_load_address()?;
        self.global_load_value(address)
    }
    pub(super) fn global_load_address(&mut self) -> Result<Value> {
        let i = self.instruction;
        let size = i.bits(73, 3);
        let dest = Reg(i.bits(16, 8) as u8);
        let words = if size <= 4 { 1 } else { 1 << (size - 4) };
        if size > 6
            || (dest != Reg::RZ
                && (u32::from(dest.0) % words != 0 || u32::from(dest.0) + words > 255))
        {
            return Err(unsupported("Native global load size/destination"));
        }
        self.global_address()
    }

    fn global_address(&mut self) -> Result<Value> {
        let i = self.instruction;
        let ra = i.bits(24, 8);
        let mode = i.bits(64, 32);
        let strong = if self.strong_gpu() { 0x4000 } else { 0 };
        // In desc[URn][Ra.64] the uniform pair specifies a cache policy.
        // Ra already contains the full address. Only the additive forms
        // use the uniform value as a base.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L2084-L2098
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L2153-L2162
        let base = match i.opcode() {
            0x381 if i.bits(32, 8) == 0 && mode & !0x2e0f == 0x001e8100 => {
                self.address_pair(ra, false)?
            }
            0x386 if mode & !0xe00 == 0x0010a100 => self.address_pair(ra, false)?,
            0x981 if i.bits(38, 2) == 0 => {
                let ur = i.bits(32, 6);
                if (mode & !0xe0f == 0x0c1e1100 || mode == 0x0c1ebd00) && ur & 1 == 0 {
                    self.address_pair(ra, false)?
                } else if mode & !(0x04002e0f | strong) == 0x081e8100 {
                    self.uniform_address(ur, ra, i.bits(90, 1) != 0)?
                } else {
                    return Err(unsupported("Native global load descriptor mode"));
                }
            }
            0x986 if mode & !0xe3e == 0x0c101100 => self.address_pair(ra, false)?,
            0x986 if mode & !(0x04000e3f | strong) == 0x0810a100 => {
                self.uniform_address(i.bits(64, 6), ra, i.bits(90, 1) != 0)?
            }
            _ => return Err(unsupported("Native global address mode")),
        };
        let offset = ((i.bits(40, 24) as i32) << 8 >> 8) as u64;
        self.emit.i_add(base, Value::U64(offset))
    }
    pub(super) fn global_load_value(&mut self, address: Value) -> Result<()> {
        let i = self.instruction;
        let size = i.bits(73, 3);
        let words = if size <= 4 { 1 } else { 1 << (size - 4) };
        let dest = Reg(i.bits(16, 8) as u8);
        let op = match size {
            0 => O::LoadGlobalU8,
            1 => O::LoadGlobalS8,
            2 => O::LoadGlobalU16,
            3 => O::LoadGlobalS16,
            4 => O::LoadGlobal32,
            5 => O::LoadGlobal64,
            6 => O::LoadGlobal128,
            _ => unreachable!(),
        };
        let policy = if self.strong_gpu() {
            GLOBAL_COHERENT
        } else {
            0
        };
        let value = self.emit.emit(op, &[address], policy)?;
        if words == 1 {
            return self.write(value);
        }
        for word in 0..words {
            let component = self.emit.composite_extract(value, word as usize)?;
            let register = if dest == Reg::RZ {
                dest
            } else {
                dest.offset(word)?
            };
            self.emit.set_reg(register, component)?;
        }
        Ok(())
    }
}
