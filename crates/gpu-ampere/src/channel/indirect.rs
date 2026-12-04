//! Frontend ownership of deferred compute operands. The command parser only
//! skips GPU-written words when the actual uploaded macro proves they are
//! data, and the interpreter can track every use until a native consumer.
use super::*;
use crate::mme::tagged::{DeferredWord, Plan, Word};
use crate::{IndirectSnapshot, IndirectWord};
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Default)]
pub(super) struct State {
    pub(super) data: BTreeMap<usize, DeferredWord>,
    pub(super) registers: BTreeMap<u32, DeferredWord>,
    snapshots: BTreeMap<u64, Arc<IndirectSnapshot>>,
    checked: u64,
    compute_calls: u64,
    refused: u64,
    captured: u64,
    escapes: u64,
}
impl Drop for State {
    fn drop(&mut self) {
        if self.checked != 0 {
            log::info!(
                "Ampere indirect lists: checked={} compute_calls={} refused={} captured={} escapes={}",
                self.checked,
                self.compute_calls,
                self.refused,
                self.captured,
                self.escapes
            );
        }
    }
}
impl State {
    pub(super) fn active(&self) -> bool {
        !self.data.is_empty() || !self.registers.is_empty()
    }
    fn word(&self, tag: DeferredWord) -> IndirectWord {
        IndirectWord {
            snapshot: self.snapshots[&tag.snapshot].clone(),
            index: tag.index,
        }
    }
    pub(super) fn prune(&mut self) {
        let data = &self.data;
        let registers = &self.registers;
        self.snapshots.retain(|&id, _| {
            data.values()
                .chain(registers.values())
                .any(|tag| tag.snapshot == id)
        });
    }
    fn plan(
        &self,
        mme: &Mme,
        start: u32,
        regs: &Registers,
        data: &[u32],
        parameters: &[Word],
    ) -> Option<Plan> {
        if regs.get(0x124) > 1 {
            return None;
        }
        mme.tagged_plan(
            start,
            parameters,
            |method| {
                regs.method(method)?;
                Some(
                    self.registers
                        .get(&method)
                        .copied()
                        .map_or(Word::Immediate(regs.get(method)), Word::Deferred),
                )
            },
            |index| {
                Some(
                    self.data
                        .get(&index)
                        .copied()
                        .map_or(Word::Immediate(*data.get(index)?), Word::Deferred),
                )
            },
            |method, value| {
                if regs.method(method).is_none() || matches!(method, 0x114..=0x124 | 0x55c | 0x560)
                {
                    return false;
                }
                match value {
                    Word::Immediate(_) => true,
                    Word::Deferred(_) => matches!(method, 0x1b4 | 0x350 | 0x354 | 0x358),
                }
            },
        )
    }
    fn apply_data(&mut self, dram: &mut [u32], writes: Vec<(usize, Word)>) {
        for (at, value) in writes {
            match value {
                Word::Immediate(value) => {
                    self.data.remove(&at);
                    dram[at] = value;
                }
                Word::Deferred(tag) => {
                    self.data.insert(at, tag);
                    // The numeric storage is never exposed to a macro which
                    // can read this word while the deferred tag exists.
                    dram[at] = 0;
                }
            }
        }
    }
}

impl Channel {
    /// This entry contains only three parameters of one complete compute
    /// macro call. Headers, partial invocations and ordinary GPU data retain
    /// the normal coherent command fetch.
    pub fn take_indirect_parameters(
        &mut self,
        mut source: Source,
        host: &mut impl FrontendHost,
    ) -> Result<bool> {
        self.indirect.checked += 1;
        let mut packet = self.packet.clone();
        let Some(run) = packet.macro_run(3) else {
            return Ok(false);
        };
        if run.count != 3
            || !run.last
            || run.first & 4 != 0
            || self.bindings[run.subchannel as usize] != Some(Class::Compute)
        {
            return Ok(false);
        }
        let engine = &self.engines[Class::Compute.index()];
        if engine.macro_call.is_some() {
            return Ok(false);
        }
        self.indirect.compute_calls += 1;
        let slot = ((run.first - 0x3800) / 8) as usize;
        let mme = self.compute_mme.as_mut().unwrap_or(&mut self.graphics_mme);
        let start = match mme.resolve(slot, false)? {
            mme::Entry::Front(start) => start,
            _ => unreachable!("compute macro disposition"),
        };
        let snapshot = IndirectSnapshot::new();
        let parameters = std::array::from_fn::<_, 3, _>(|index| {
            Word::Deferred(DeferredWord {
                snapshot: snapshot.id,
                index: index as u8,
            })
        });
        let Some(plan) = self
            .indirect
            .plan(mme, start, &engine.regs, &self.dram, &parameters)
        else {
            self.indirect.refused += 1;
            return Ok(false);
        };
        // Each argument must survive as a deferred data RAM word. A macro
        // which consumes data in any other way is read and executed normally.
        if !parameters
            .iter()
            .all(|word| plan.data.iter().any(|(_, value)| value == word))
        {
            return Ok(false);
        }
        if !host.snapshot_indirect(source, snapshot.clone())? {
            return Ok(false);
        }
        self.indirect.captured += 1;
        self.packet = packet;
        self.indirect.snapshots.insert(snapshot.id, snapshot);
        source.offset += 2;
        source.subchannel = run.subchannel;
        source.class = Class::Compute as u32;
        source.method = run.last_method;
        source.argument = 0;
        self.apply_indirect_plan(source, plan, host)?;
        Ok(true)
    }
    pub(super) fn apply_indirect_plan(
        &mut self,
        source: Source,
        plan: Plan,
        host: &mut impl FrontendHost,
    ) -> Result<()> {
        self.indirect.apply_data(&mut self.dram, plan.data);
        let engine = &mut self.engines[Class::Compute.index()];
        for (method, value) in plan.registers {
            match value {
                Word::Immediate(argument) => {
                    let mut callback = MacroHost {
                        regs: &mut engine.regs,
                        shadow: &mut engine.shadow,
                        ownership: engine.ownership.as_mut(),
                        upload_writes: &mut engine.upload_writes,
                        indirect: Some(&mut self.indirect.registers),
                        source,
                        host,
                    };
                    if callback.emit(method, argument)? != mme::Emission::Complete {
                        return Err("deferred macro plan unexpectedly requested DMA".into());
                    }
                }
                Word::Deferred(tag) => {
                    engine.regs.set(method, 0);
                    engine.shadow[method as usize / 4] = 0;
                    self.indirect.registers.insert(method, tag);
                    let word = self.indirect.word(tag);
                    let writes = if method == 0x1b4 {
                        engine.upload_writes.data(&engine.regs)
                    } else {
                        crate::MemoryWrites::None
                    };
                    host.deferred_method(
                        Source {
                            method,
                            argument: 0,
                            ..source
                        },
                        word,
                        writes,
                    )?;
                }
            }
        }
        self.indirect.prune();
        Ok(())
    }
    pub(super) fn run_indirect_macro(
        &mut self,
        source: Source,
        slot: usize,
        bytes: &[u8],
        host: &mut impl FrontendHost,
    ) -> Result<()> {
        let engine = &self.engines[Class::Compute.index()];
        let mme = self.compute_mme.as_mut().unwrap_or(&mut self.graphics_mme);
        let start = match mme.resolve(slot, false)? {
            mme::Entry::Front(start) => start,
            _ => unreachable!("compute macro disposition"),
        };
        let parameters: Vec<_> = bytes
            .chunks_exact(4)
            .map(|bytes| Word::Immediate(u32::from_le_bytes(bytes.try_into().unwrap())))
            .collect();
        if let Some(plan) = self
            .indirect
            .plan(mme, start, &engine.regs, &self.dram, &parameters)
        {
            return self.apply_indirect_plan(source, plan, host);
        }
        // Escape: read the retained GPU snapshot instead of the original list,
        // which may have been overwritten since the command was fetched.
        self.indirect.escapes += 1;
        self.materialize_indirect(source, host)?;
        self.macro_parameters(source, 0x3800 + slot as u32 * 8, true, bytes, host)
    }
    pub(super) fn materialize_indirect(
        &mut self,
        source: Source,
        host: &mut impl FrontendHost,
    ) -> Result<()> {
        if !self.indirect.active() {
            return Ok(());
        }
        let mut values = BTreeMap::new();
        for (&id, snapshot) in &self.indirect.snapshots {
            values.insert(id, host.read_indirect(snapshot.clone())?);
        }
        for (at, tag) in std::mem::take(&mut self.indirect.data) {
            self.dram[at] = values[&tag.snapshot][tag.index as usize];
        }
        let engine = &mut self.engines[Class::Compute.index()];
        for (method, tag) in std::mem::take(&mut self.indirect.registers) {
            let value = values[&tag.snapshot][tag.index as usize];
            engine.regs.set(method, value);
            engine.shadow[method as usize / 4] = value;
            host.resolve_deferred_register(Source {
                class: Class::Compute as u32,
                method,
                argument: value,
                ..source
            })?;
        }
        self.indirect.snapshots.clear();
        Ok(())
    }
}
