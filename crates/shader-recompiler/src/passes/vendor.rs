use super::fold::{arg, node};
use crate::{
    Result,
    ir::{Emitter, Ir, Opcode as O, Program, SyntaxNode, Value},
};

pub fn vendor_workaround(ir: &mut Ir, p: &Program) -> Result<()> {
    for &block in &p.post_order {
        for id in ir.block(block)?.instructions().to_vec() {
            if ir.inst(id)?.opcode() != O::IAdd32 {
                continue;
            }
            let (Some(left), Some(right)) = (
                node(ir, arg(ir, id, 0)?, O::ShiftLeftLogical32)?,
                node(ir, arg(ir, id, 1)?, O::BitFieldUExtract)?,
            ) else {
                continue;
            };
            if arg(ir, left, 1)? != Value::U32(16)
                || arg(ir, right, 1)? != Value::U32(16)
                || arg(ir, right, 2)? != Value::U32(16)
            {
                continue;
            }
            let mut low = arg(ir, left, 0)?;
            if let Some(mul) = node(ir, low, O::IMul32)? {
                low = arg(ir, mul, 0)?;
            }
            let Some(low) = node(ir, low, O::BitFieldUExtract)? else {
                continue;
            };
            if arg(ir, low, 1)? != Value::U32(0) || arg(ir, low, 2)? != Value::U32(16) {
                continue;
            }
            let args = [ir.inst(id)?.arg(0)?, ir.inst(id)?.arg(1)?];
            let mut e = Emitter::before(ir, block, id)?;
            let result = e.emit(O::BitwiseOr32, &args, 0)?;
            e.ir.replace_uses_with(id, result)?;
        }
    }
    Ok(())
}

// @SIMPLIFICATION: StarFox's 1080p reconstruction feeds 480x270 features to
// the first convolution. The backing planes are 288 rows apart and reused
// for later activations. Reading their unwritten tail feeds stale FP16 values
// into the next frame and eventually produces infinities along the bottom.
// Restrict the three unsigned bounds checks in this exact kernel only. The
// plane stride still needs the full allocation height, as do other shapes.
pub(crate) fn guard_feature_rows(ir: &mut Ir, syntax: &[SyntaxNode]) -> Result<()> {
    for statement in syntax {
        let SyntaxNode::Block(block) = *statement else {
            continue;
        };
        let mut checks = Vec::new();
        for &id in ir.block(block)?.instructions() {
            if ir.inst(id)?.opcode() != O::ULessThan {
                continue;
            }
            let Some(rows) = node(ir, arg(ir, id, 1)?, O::GetCbufU32)? else {
                continue;
            };
            if arg(ir, rows, 0)? == Value::U32(0) && arg(ir, rows, 1)? == Value::U32(0x29c) {
                checks.push(id);
            }
        }
        let Some(&first) = checks.first() else {
            continue;
        };
        let rows = arg(ir, first, 1)?;
        let mut e = Emitter::before(ir, block, first)?;
        let columns = e.get_cbuf(Value::U32(0), Value::U32(0x2a0), 32, false)?;
        let width_matches = e.i_equal(columns, Value::U32(480))?;
        let height_matches = e.i_equal(rows, Value::U32(288))?;
        let padded = e.logical_and(width_matches, height_matches)?;
        let active = e.select(padded, Value::U32(270), rows)?;
        for id in checks {
            ir.set_arg(id, 1, active)?;
        }
    }
    Ok(())
}

#[test]
fn feature_bounds_keep_the_original_plane_stride() -> Result<()> {
    let mut ir = Ir::new()?;
    let block = ir.new_block()?;
    let mut e = Emitter::new(&mut ir, block)?;
    let rows = e.get_cbuf(Value::U32(0), Value::U32(0x29c), 32, false)?;
    let width = e.get_cbuf(Value::U32(0), Value::U32(0x2a0), 32, false)?;
    let other = e.get_cbuf(Value::U32(1), Value::U32(0x29c), 32, false)?;
    let mut compare = |limit| ir.append(block, O::ULessThan, &[Value::U32(271), limit], 0);
    let bounds = [compare(rows)?, compare(rows)?, compare(rows)?];
    let x = compare(width)?;
    let unrelated = compare(other)?;
    let stride = ir.append(block, O::IMul32, &[Value::U32(7680), rows], 0)?;

    guard_feature_rows(&mut ir, &[SyntaxNode::Block(block)])?;
    let limit = arg(&ir, bounds[0], 1)?;
    let select = node(&ir, limit, O::SelectU32)?.unwrap();
    assert_eq!(arg(&ir, select, 1)?, Value::U32(270));
    assert_eq!(arg(&ir, select, 2)?, rows);
    for id in bounds {
        assert_eq!(arg(&ir, id, 1)?, limit);
    }
    assert_eq!(arg(&ir, x, 1)?, width);
    assert_eq!(arg(&ir, unrelated, 1)?, other);
    assert_eq!(arg(&ir, stride, 1)?, rows);
    Ok(())
}
