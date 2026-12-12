//! NVN2 task/mesh inter-stage buffer instructions.
//! https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/gpu/shader/sm86_translate.c#L2622-L2686
use super::*;
use crate::{Stage, ir::Opcode};

impl Visitor<'_> {
    pub(super) fn mesh_stage_memory(&mut self) -> Result<()> {
        if !self.metadata.stage.uses_mesh_pipeline() {
            return Err(unsupported(
                "ISBE instruction outside a task or mesh shader",
            ));
        }
        let i = self.instruction;
        let write = i.opcode() == 0x927;
        let task = self.metadata.stage == Stage::Task;
        let has_task = self
            .metadata
            .mesh
            .as_ref()
            .ok_or_else(|| unsupported("missing NVN2 task or mesh metadata"))?
            .has_task;
        let base = i.bits(24, 8);
        let immediate = i.bits(40, 16);
        let mode = i.bits(72, 8);
        let fixed = base == u32::from(Reg::RZ.0);
        if !write && fixed && immediate == 0 && mode == if task || !has_task { 0x78 } else { 0x38 }
        {
            let group = self.emit.workgroup_id_x()?;
            let index = if task || !has_task {
                let first = self.emit.emit(Opcode::MeshFirstWorkgroup, &[], 0)?;
                self.emit.i_add(group, first)?
            } else {
                group
            };
            self.emit.set_reg(Reg(i.bits(16, 8) as u8), index)?;
            return Ok(());
        }
        let address = if fixed {
            Value::U32(immediate)
        } else {
            let base = self.reg(base)?;
            self.emit.i_add(base, Value::U32(immediate))?
        };
        if !write && !task && has_task && mode == 0x38 {
            let word = self.emit.shift_right_logical(address, Value::U32(2))?;
            let data = self.emit.emit(Opcode::LoadTaskPayload, &[word], 0)?;
            self.emit.set_reg(Reg(i.bits(16, 8) as u8), data)?;
            return Ok(());
        }
        if !write {
            return Err(unsupported(format!(
                "unsupported NVN2 ISBERD mode {mode:#x}"
            )));
        }
        let data_register = i.bits(32, 8);
        let data = self.reg(data_register)?;
        let (opcode, index, value) = match (task, mode) {
            (true, 0xb8) => {
                // The entry point initializes the launch count before all invocations run.
                if fixed
                    && immediate == 4
                    && data_register == u32::from(Reg::RZ.0)
                    && i.bits(12, 4) == 7
                {
                    return Ok(());
                }
                (
                    Opcode::StoreTaskPayload,
                    self.emit.shift_right_logical(address, Value::U32(2))?,
                    data,
                )
            }
            (false, 0xf8) => (
                Opcode::StoreMeshOutput,
                self.emit.shift_right_logical(address, Value::U32(2))?,
                data,
            ),
            (false, 0x80) => (
                Opcode::StoreMeshIndex,
                address,
                self.emit.bitwise_and(data, Value::U32(0xff))?,
            ),
            (false, 0x88) if fixed && immediate == 3 => {
                if data_register == u32::from(Reg::RZ.0) && i.bits(12, 4) == 7 {
                    return Ok(());
                }
                (Opcode::StoreMeshIndex, Value::U32(3), data)
            }
            _ => {
                return Err(unsupported(format!(
                    "unsupported NVN2 ISBEWR mode {mode:#x}"
                )));
            }
        };
        self.emit.emit(opcode, &[index, value], 0)?;
        Ok(())
    }
}
