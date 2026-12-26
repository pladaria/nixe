//! Native 128-bit encoding and semantic control flow.
//! Encoding reference: https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h
use crate::{
    CompileError, Environment, Result,
    diagnostics::FailureCategory,
    ir::{Condition, FlowTest, Pred},
    types::ProgramOffset,
};

#[derive(Clone, Copy, Debug)]
pub struct Instruction(pub u128);
impl Instruction {
    pub fn fetch(env: &mut impl Environment, pc: ProgramOffset) -> Result<Self> {
        if pc.0 & 15 != 0 {
            return Err(unsupported("Unaligned native shader instruction"));
        }
        let high =
            pc.0.checked_add(8)
                .ok_or_else(|| unsupported("Shader address overflow"))?;
        Ok(Self(
            u128::from(env.read_instruction(pc)?)
                | (u128::from(env.read_instruction(ProgramOffset(high))?) << 64),
        ))
    }
    pub fn bits(self, offset: u32, count: u32) -> u32 {
        ((self.0 >> offset) & ((1u128 << count) - 1)) as u32
    }
    pub fn opcode(self) -> u32 {
        self.bits(0, 12)
    }
    /// FMUL, FADD and FFMA always write one GPR, including the forms
    /// that read a uniform register.
    pub(super) fn is_fp32_arithmetic(self) -> bool {
        matches!(
            self.opcode(),
            0x220
                | 0x820
                | 0xa20
                | 0xc20
                | 0x221
                | 0x421
                | 0x621
                | 0x821
                | 0xa21
                | 0xe21
                | 0x223
                | 0x423
                | 0x623
                | 0x823
                | 0xa23
                | 0xc23
                | 0xe23
        )
    }
    pub fn condition(self) -> Result<Condition> {
        // Reconvergence membership does not predicate an invocation effect.
        if matches!(self.opcode(), 0x941 | 0x942 | 0x945) {
            return Ok(Condition::always(true));
        }
        // R2UR's lane predicate selects the broadcast source; it must not
        // exclude the other active lanes from the subgroup operation.
        if self.opcode() == 0x3c2 {
            return Ok(Condition::always(true));
        }
        let index = self.bits(12, 3) as u8;
        Ok(Condition {
            flow_test: FlowTest::T,
            predicate: if matches!(
                self.opcode(),
                0xc82
                    | 0x882
                    | 0x883
                    | 0x89c
                    | 0x88c
                    | 0x28c
                    | 0x290
                    | 0x890
                    | 0x291
                    | 0x891
                    | 0x292
                    | 0x892
                    | 0x2a4
                    | 0x4a4
                    | 0x8a4
                    | 0x2a5
                    | 0x8a5
                    | 0x899
                    | 0x299
                    | 0x499
                    | 0xab9
                    | 0xabb
                    | 0x287
                    | 0x887
                    | 0x2bd
                    | 0x2be
                    | 0x2bf
                    | 0x958
            ) {
                Pred::uniform(index)?
            } else {
                Pred::new(index)?
            },
            negated: self.bits(15, 1) != 0,
        })
    }
    pub fn branch_target(self, pc: ProgramOffset) -> Result<ProgramOffset> {
        // BRA mode 1 retains both predicates. The low two bits encode the
        // branch mode, not part of the signed displacement from the next PC.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L4035-L4067
        let mode = self.bits(32, 2);
        let masked = self.opcode() == 0x947 && mode >= 2 && self.bits(24, 8) < 64;
        if (mode != 0
            && !masked
            && !(self.opcode() == 0x947 && mode == 1 && self.bits(92, 13) == 0))
            || self.bits(82, 5)
                != if matches!(self.opcode(), 0x944 | 0x950) {
                    16
                } else {
                    0
                }
            || (self.opcode() != 0x947 && self.bits(87, 4) != 7)
            || self.bits(91, 1) != u32::from(self.opcode() == 0x958 || masked)
        {
            return Err(unsupported(format!(
                "Native branch convergence/extra predicate mode at {:#x}: instruction={:032x}",
                pc.0, self.0
            )));
        }
        let raw = ((self.0 >> 32) & ((1u128 << 50) - 1)) as u64 & !3;
        let relative = ((raw << 14) as i64) >> 14;
        let target = i64::from(pc.0) + 16 + relative;
        if target < 0 || target > i64::from(u32::MAX) || target & 15 != 0 {
            return Err(unsupported("Native branch target outside program offsets"));
        }
        Ok(ProgramOffset(target as u32))
    }
    /// Native BRA/EXIT have an instruction predicate and a separate control predicate.
    /// Use the existing predicate-before block for their conjunction, without
    /// inventing a temporary predicate register or rewriting shader instructions.
    pub fn control_predicates(self) -> Result<(Condition, Condition)> {
        // @SIMPLIFICATION Structured subgroup execution uses the converged
        // path of the compiler's shuffle sequences. BRA.DIV falls through
        // and BRA.CONV keeps both predicates, bypassing the WARPSYNC helper.
        // This does not model independent hardware lane scheduling.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L4035-L4054
        if self.opcode() == 0x947 && self.bits(32, 2) == 2 {
            return Ok((Condition::always(true), Condition::always(false)));
        }
        let primary = self.condition()?;
        let secondary = if matches!(self.opcode(), 0x947 | 0x94d) {
            Condition {
                flow_test: FlowTest::T,
                predicate: Pred::new(self.bits(87, 3) as u8)?,
                negated: self.bits(90, 1) != 0,
            }
        } else {
            Condition::always(true)
        };
        Ok(
            if primary == Condition::always(false) || secondary == Condition::always(false) {
                (Condition::always(true), Condition::always(false))
            } else if secondary == Condition::always(true) {
                (Condition::always(true), primary)
            } else if primary == Condition::always(true) {
                (Condition::always(true), secondary)
            } else {
                (primary, secondary)
            },
        )
    }
}
pub(crate) fn unsupported(message: impl Into<String>) -> CompileError {
    CompileError::new(FailureCategory::Unsupported, message)
}
