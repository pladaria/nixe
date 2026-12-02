//! Transactional MME evaluation for GPU-produced macro operands. A deferred
//! word may move unchanged through registers, data RAM and an emitted word.
//! Any operation that would require its numeric value declines the plan.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/nx2_list_indirect.h
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeferredWord {
    pub snapshot: u64,
    pub index: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Word {
    Immediate(u32),
    Deferred(DeferredWord),
}
impl Default for Word {
    fn default() -> Self {
        Self::Immediate(0)
    }
}
impl Word {
    fn immediate(self) -> Option<u32> {
        match self {
            Self::Immediate(value) => Some(value),
            Self::Deferred(_) => None,
        }
    }
}
#[derive(Default)]
pub(crate) struct Plan {
    pub registers: Vec<(u32, Word)>,
    pub data: Vec<(usize, Word)>,
}
#[derive(Default)]
struct TaggedRun {
    regs: [Word; 24],
    carry: u32,
    pc: usize,
    loops: u32,
    loop_start: usize,
    loop_end: usize,
    end: bool,
    method: u32,
    increment: u32,
}
impl TaggedRun {
    fn operand(
        &self,
        index: u8,
        lane: usize,
        decoded: Instruction,
        loads: [Word; 2],
    ) -> Option<Word> {
        Some(match index {
            0..=23 => self.regs[index as usize],
            24 => Word::Immediate(0),
            25 => Word::Immediate(decoded.alu[lane].imm as i16 as i32 as u32),
            26 => Word::Immediate(decoded.alu[1 - lane].imm as i16 as i32 as u32),
            27 => Word::Immediate(
                (u32::from(decoded.alu[0].imm) << 16) | u32::from(decoded.alu[1].imm),
            ),
            28..=29 => loads[(index - 28) as usize],
            _ => return None,
        })
    }
}

fn output(selector: u8, decoded: Instruction, loads: [Word; 2], alu: [Word; 2]) -> Option<Word> {
    match selector {
        1..=2 => Some(alu[(selector - 1) as usize]),
        3..=4 => Some(loads[(selector - 3) as usize]),
        // The remaining selectors contain only instruction immediates.
        _ => super::out(selector, decoded, [0; 2], [0; 2])
            .ok()
            .map(Word::Immediate),
    }
}

/// Operations identity for every possible value of a deferred word. Carry
/// from an identity add/subtract is known to be zero.
fn identity(op: u8, x: Word, y: Word, carry: &mut u32, immediate: u16) -> Option<Word> {
    let zero = Word::Immediate(0);
    let ones = Word::Immediate(u32::MAX);
    match op {
        0 if x == zero || y == zero => {
            *carry = 0;
            Some(if x == zero { y } else { x })
        }
        2 if y == zero => {
            *carry = 0;
            Some(x)
        }
        1 if *carry == 0 && (x == zero || y == zero) => Some(if x == zero { y } else { x }),
        3 if *carry == 0 && y == zero => Some(x),
        9..=11 if y.immediate().is_some_and(|shift| shift & 31 == 0) => Some(x),
        12 if x == ones || y == ones => Some(if x == ones { y } else { x }),
        14 | 15 if x == zero || y == zero => Some(if x == zero { y } else { x }),
        16 if (immediate >> 5) & 31 == 0 => Some(x),
        _ => None,
    }
}

/// The plan owns only effects and can be discarded without changing engine
/// state, parameter storage or data RAM. Its caller validates the destination
/// of each deferred register write before applying any of the effects.
pub(super) fn evaluate(
    code: &Code,
    start: u32,
    parameters: &[Word],
    mut read_register: impl FnMut(u32) -> Option<Word>,
    mut read_data: impl FnMut(usize) -> Option<Word>,
    mut allow_emit: impl FnMut(u32, Word) -> bool,
) -> Option<Plan> {
    let mut run = TaggedRun {
        pc: start as usize,
        ..Default::default()
    };
    let mut plan = Plan::default();
    let mut consumed = 0;
    // A long or effectful call can use the original coherent path.
    for _ in 0..16384 {
        let pc = run.pc;
        if code.uploaded.get(pc) != Some(&7) {
            return None;
        }
        let decoded = code.decoded[pc];
        let mut loads = [Word::default(); 2];
        for (i, load) in loads.iter_mut().enumerate() {
            if decoded.loads[i] {
                *load = *parameters.get(consumed)?;
                consumed += 1;
            }
        }
        let mask = if decoded.predicate == 0 {
            15
        } else {
            if matches!(decoded.predicate_reg, 25 | 26) {
                return None;
            }
            let value = run
                .operand(decoded.predicate_reg, 0, decoded, loads)?
                .immediate()?;
            PREDICATES[decoded.predicate as usize]
                .iter()
                .enumerate()
                .fold(0, |mask, (i, &predicate)| {
                    mask | (u8::from(predicate != if value != 0 { b'T' } else { b'F' }) << i)
                })
        };
        let mut operands = [[Word::default(); 2]; 2];
        for (i, pair) in operands.iter_mut().enumerate() {
            if mask & (1 << i) != 0 {
                *pair = [
                    run.operand(decoded.alu[i].x, i, decoded, loads)?,
                    run.operand(decoded.alu[i].y, i, decoded, loads)?,
                ];
            }
        }
        let mut next = pc + 1;
        let mut values = [Word::default(); 2];
        let mut stop = false;
        let mut cancel_end = false;
        for i in 0..2 {
            if mask & (1 << i) == 0 {
                continue;
            }
            let a = decoded.alu[i];
            let [x, y] = operands[i];
            if (a.op == 1 && (i != 1 || decoded.alu[0].op != 0))
                || (a.op == 3 && (i != 1 || decoded.alu[0].op != 2))
            {
                return None;
            }
            let value = match a.op {
                22 => {
                    let method = (x.immediate()?.wrapping_add(y.immediate()?) & 0xffff) * 4;
                    plan.registers
                        .iter()
                        .rev()
                        .find_map(|&(m, v)| (m == method).then_some(v))
                        .or_else(|| read_register(method))?
                }
                30 => {
                    if a.y != 24 {
                        return None;
                    }
                    let at = x.immediate()? as usize;
                    if at >= DRAM_WORDS {
                        return None;
                    }
                    plan.data
                        .iter()
                        .rev()
                        .find_map(|&(m, v)| (m == at).then_some(v))
                        .or_else(|| read_data(at))?
                }
                31 => {
                    if a.dst != 24 {
                        return None;
                    }
                    let at = x.immediate()? as usize;
                    if at >= DRAM_WORDS {
                        return None;
                    }
                    plan.data.push((at, y));
                    Word::default()
                }
                _ => match (x.immediate(), y.immediate()) {
                    (Some(x), Some(y)) => Word::Immediate(match a.op {
                        0 => {
                            let (v, c) = x.overflowing_add(y);
                            run.carry = u32::from(c);
                            v
                        }
                        1 => x.wrapping_add(y).wrapping_add(run.carry),
                        2 => {
                            let (v, c) = x.overflowing_sub(y);
                            run.carry = u32::from(c);
                            v
                        }
                        3 => x.wrapping_sub(y).wrapping_sub(run.carry),
                        4 | 6 => {
                            let v = if a.op == 4 {
                                (x as i32 as i64 as u64).wrapping_mul(y as i32 as i64 as u64)
                            } else {
                                u64::from(x) * u64::from(y)
                            };
                            run.carry = (v >> 32) as u32;
                            v as u32
                        }
                        5 => {
                            if a.x != 24 || a.y != 24 {
                                return None;
                            }
                            run.carry
                        }
                        7 => {
                            if x != 0x1000 || y != 1 {
                                return None;
                            }
                            0
                        }
                        8 => x.leading_zeros(),
                        9 => x << (y & 31),
                        10 => x >> (y & 31),
                        11 => ((x as i32) >> (y & 31)) as u32,
                        12 => x & y,
                        13 => !(x & y),
                        14 => x | y,
                        15 => x ^ y,
                        16 => {
                            let dst = (a.imm >> 10) & 63;
                            if dst >= 32 {
                                return None;
                            }
                            let mask = (1u32 << ((a.imm >> 5) & 31)) - 1;
                            (x & !(mask << dst)) | (((y >> (a.imm & 31)) & mask) << dst)
                        }
                        17..=21 => {
                            if compare(a.op, x, y) {
                                u32::MAX
                            } else {
                                0
                            }
                        }
                        23 => {
                            if run.loops != 0 || a.imm < 2 || a.dst != 24 || a.y != 24 {
                                return None;
                            }
                            if x == 0 {
                                next = pc + a.imm as usize;
                            } else {
                                run.loops = x - 1;
                                run.loop_start = pc + 1;
                                run.loop_end = pc + a.imm as usize - 1;
                            }
                            0
                        }
                        24 => {
                            if a.dst != 24 || a.x != 24 || a.y != 24 || a.imm & 0x8000 == 0 {
                                return None;
                            }
                            next = pc + (a.imm & 0x7fff) as usize;
                            0
                        }
                        25..=29 => {
                            if a.dst != 24 {
                                return None;
                            }
                            if compare(a.op - 8, x, y) == (a.imm & 0x8000 != 0) {
                                let offset = ((i32::from(a.imm) << 19) >> 19) as isize;
                                if offset == -4096 {
                                    stop = true;
                                } else {
                                    next = pc.checked_add_signed(offset)?;
                                    cancel_end = a.imm & 0x4000 != 0;
                                }
                            }
                            0
                        }
                        _ => return None,
                    }),
                    _ => {
                        if a.op == 16 && (a.imm >> 10) & 63 >= 32 {
                            return None;
                        }
                        identity(a.op, x, y, &mut run.carry, a.imm)?
                    }
                },
            };
            if a.dst < 24 {
                run.regs[a.dst as usize] = value;
            } else if a.dst != 24 {
                return None;
            }
            values[i] = value;
        }
        for (i, selectors) in decoded.output.into_iter().enumerate() {
            if mask & (4 << i) == 0 {
                continue;
            }
            if selectors[0] != 0 {
                let value = output(selectors[0], decoded, loads, values)?.immediate()?;
                run.method = (value & 0xfff) * 4;
                run.increment = ((value >> 12) & 15) * 4;
            }
            if selectors[1] != 0 {
                let value = output(selectors[1], decoded, loads, values)?;
                if !allow_emit(run.method, value) {
                    return None;
                }
                plan.registers.push((run.method, value));
                run.method += run.increment;
            }
        }
        if stop || run.end {
            return Some(plan);
        }
        run.end = decoded.end && !cancel_end;
        if run.loops != 0 && pc == run.loop_end {
            run.loops -= 1;
            next = run.loop_start;
        }
        run.pc = next;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(first: Instruction) -> Code {
        Code {
            words: vec![[0; 3]; 2].into_boxed_slice(),
            uploaded: vec![7; 2].into_boxed_slice(),
            decoded: vec![first, Instruction::default()].into_boxed_slice(),
        }
    }
    #[test]
    fn deferred_parameter_can_be_stored_but_cannot_steer_execution() {
        let word = Word::Deferred(DeferredWord {
            snapshot: 42,
            index: 1,
        });
        let mut instruction = Instruction {
            end: true,
            loads: [true, false],
            ..Default::default()
        };
        instruction.alu[0] = Alu {
            op: 31,
            dst: 24,
            x: 25,
            y: 28,
            imm: 17,
        };
        instruction.alu[1] = Alu {
            op: 0,
            dst: 24,
            x: 24,
            y: 24,
            imm: 0,
        };
        let plan = evaluate(
            &code(instruction),
            0,
            &[word],
            |_| None,
            |_| None,
            |_, _| false,
        )
        .unwrap();
        assert_eq!(plan.data, [(17, word)]);
        assert!(plan.registers.is_empty());

        instruction.alu[0] = Alu {
            op: 25,
            dst: 24,
            x: 28,
            y: 24,
            imm: 0x8001,
        };
        assert!(
            evaluate(
                &code(instruction),
                0,
                &[word],
                |_| None,
                |_| None,
                |_, _| false
            )
            .is_none()
        );
    }
    #[test]
    fn deferred_moves_do_not_approximate_arithmetic() {
        let word = Word::Deferred(DeferredWord {
            snapshot: 42,
            index: 0,
        });
        let mut carry = 1;
        assert_eq!(
            identity(0, word, Word::Immediate(0), &mut carry, 0),
            Some(word)
        );
        assert_eq!(carry, 0);
        assert_eq!(identity(0, word, Word::Immediate(1), &mut carry, 0), None);
        assert_eq!(identity(9, word, Word::Immediate(1), &mut carry, 0), None);
    }
}
