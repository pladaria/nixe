//! NVN2 shader programs in the effective RomFS. No guest launch state is inferred here.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_warm/shader_archives.cpp
mod pdat;
use crate::{
    RomFsArchive, RomFsFile,
    binary::{read_i32, read_u16, read_u32, read_u64},
};
use std::sync::atomic::{AtomicBool, Ordering};

const MAX_ARCHIVE: usize = 256 << 20;
const MAX_PROGRAM: usize = 1 << 20;
const MAGIC: &[u8] = b"BNSH\0\0\0\0";

fn candidate(path: &str) -> bool {
    let path = path
        .strip_suffix(".zs")
        .or_else(|| path.strip_suffix(".zst"))
        .unwrap_or(path);
    [
        ".bnsh",
        ".bfsha",
        ".sarc",
        ".blarc",
        ".sharcb",
        ".esetb.byml",
        ".vsetb.byml",
    ]
    .iter()
    .any(|suffix| path.ends_with(suffix))
}

impl RomFsArchive {
    fn shader_archive(&self, file: &RomFsFile) -> Result<Vec<u8>, String> {
        if file.size() > MAX_ARCHIVE as u64 {
            return Err("shader archive exceeds 256 MiB".into());
        }
        let mut bytes = vec![0; file.size() as usize];
        self.open_file(file)
            .map_err(|e| e.to_string())?
            .read_at(0, &mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
            bytes = zstd::bulk::decompress(&bytes, MAX_ARCHIVE).map_err(|e| e.to_string())?;
        }
        Ok(bytes)
    }

    /// The callback borrows program bytes only while their container is resident.
    /// A partial read must not be recorded as a successful cache build.
    /// The last graphics argument predicts a minus-one-to-one clip depth.
    /// @SPECULATIVE PDAT programs observed in Kirby use zero-to-one depth,
    /// while the BNSH/BAHS programs in Mario Kart World use minus-one-to-one.
    /// Neither archive encodes the live viewport state. Validate it at draw time.
    pub fn visit_shaders(
        &self,
        stop: &AtomicBool,
        mut compute: impl FnMut(&[u8], [u32; 3], u32, u32),
        mut graphics: impl FnMut(&[u8], &[u8], bool),
    ) -> bool {
        let mut complete = true;
        for file in self.files() {
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            if file.path().ends_with("/assets.cat") {
                if let Err(error) = pdat::visit(self, file, stop, &mut compute, &mut |v, f| {
                    graphics(v, f, false)
                }) {
                    log::warn!("cannot scan shader catalog {}: {error}", file.path());
                    complete = false;
                }
                continue;
            }
            if !candidate(file.path()) {
                continue;
            }
            match self.shader_archive(file) {
                Ok(data) => {
                    // Embedded BNSH offsets are relative to the BNSH, even in
                    // nested SARC, FSHA and effect sets. Skip validated allocations.
                    let mut graphics = |v: &[u8], f: &[u8]| graphics(v, f, true);
                    let mut rest = data.as_slice();
                    while let Some(at) = memchr::memchr(b'B', rest) {
                        let head = &rest[at..];
                        rest = &head[1..];
                        let size = if head.starts_with(MAGIC) {
                            parse_bnsh(head, &mut compute, &mut graphics)
                        } else if head.starts_with(b"BAHS") {
                            parse_bahs(head, &mut compute, &mut graphics)
                        } else {
                            continue;
                        };
                        if stop.load(Ordering::Relaxed) {
                            return false;
                        }
                        if let Some(size) = size {
                            rest = &head[size..];
                        }
                    }
                }
                Err(error) => {
                    log::warn!("cannot read shader archive {}: {error}", file.path());
                    complete = false;
                }
            }
        }
        complete
    }
}

fn parse_bnsh(
    data: &[u8],
    compute: &mut impl FnMut(&[u8], [u32; 3], u32, u32),
    graphics: &mut impl FnMut(&[u8], &[u8]),
) -> Option<usize> {
    let header = data.get(..0x98)?;
    if !matches!(&header[8..12], [0, 4, 2, 0] | [1, 3, 2, 0] | [1, 4, 2, 0])
        || header[12..14] != [0xff, 0xfe]
        || &header[0x60..0x64] != b"grsc"
        || read_u16(header, 0x70) != 4
        || read_u16(header, 0x72) != 200
    {
        return None;
    }
    let size = read_u32(header, 0x1c) as usize;
    let data = data.get(..size)?;
    let range = |base: &[u8], field: usize, len: usize| {
        let offset = usize::try_from(read_u64(base, field)).ok()?;
        if offset < 0x98 {
            return None;
        }
        data.get(offset..)?.get(..len)
    };
    let stage = |program: &[u8], slot: usize| {
        let record = range(program, slot * 8, 0x20)?;
        let len = read_u32(record, 24) as usize;
        if len == 0 || len > MAX_PROGRAM || !len.is_multiple_of(16) {
            return None;
        }
        let code = range(record, 16, len)?;
        if slot != 6 && (len <= 128 || (read_u32(code, 0) >> 10) & 15 != slot as u32) {
            return None;
        }
        Some((record, code))
    };
    let count = read_u32(header, 0x7c) as usize;
    let variants = range(header, 0x80, count.checked_mul(0x40)?)?;
    for variant in variants.chunks_exact(0x40) {
        let program = range(variant, 0x10, 0x38)?;
        if read_u64(program, 0x30) != 0 {
            let (record, code) = stage(program, 6)?;
            if read_u32(record, 28) >= 108 {
                emit(code, range(record, 8, 108)?, compute)?;
            }
        } else if read_u64(program, 8) != 0
            && read_u64(program, 40) != 0
            && (2..=4).all(|slot| read_u64(program, slot * 8) == 0)
            && !(header[8..12] == [1, 4, 2, 0] && read_u64(program, 0) == 2)
        {
            // Keep the pairing chosen by the author. A missing geometry,
            // tessellation or mesh stage would change the shader interface.
            graphics(stage(program, 1)?.1, stage(program, 5)?.1);
        }
    }
    Some(size)
}

// AGL sharcb v11 stores code in a separate pool. The signed control
// displacement allows later variants to reuse an earlier control block.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_warm/shader_archives.cpp#L630-L728
fn parse_bahs(
    data: &[u8],
    compute: &mut impl FnMut(&[u8], [u32; 3], u32, u32),
    graphics: &mut impl FnMut(&[u8], &[u8]),
) -> Option<usize> {
    let header = data.get(..32)?;
    let size = read_u32(header, 8) as usize;
    let base = read_u32(header, 20) as usize;
    let pool_len = read_u32(header, 24) as usize;
    let pool = read_u32(header, 28) as usize;
    if read_u32(header, 4) != 11
        || read_u32(header, 12) != 5
        || read_u32(header, 16) != 0
        || base < 32
        || pool.checked_add(pool_len)? != size
    {
        return None;
    }
    let data = data.get(..size)?;
    let table = data.get(base.checked_add(0x150)?..pool)?;
    let table = table.get(..read_u32(table.get(..8)?, 0) as usize)?;
    let count = read_u32(table.get(..8)?, 4) as usize;
    let mut vertex = None;
    let mut pos = 8usize;
    for _ in 0..count {
        let rec = table.get(pos..)?.get(..32)?;
        let len = read_u32(rec, 0) as usize;
        if len < 32 || read_u32(rec, 12) as usize != len - 16 || len > table.len() - pos {
            return None;
        }
        let slot = read_u32(rec, 4);
        let previous = vertex.take();
        if matches!(slot, 0 | 1 | 3) {
            let at = (pos + 16).checked_add_signed(read_i32(rec, 28) as isize)?;
            let control = table.get(at..)?.get(..read_u32(rec, 24) as usize)?;
            if at < 8
                || control.len() < if slot == 3 { 108 } else { 104 }
                || read_u64(control, 0) != 0xc998761234
                || read_u32(control, 84) >> 16 != if slot == 3 { 5 } else { slot }
            {
                return None;
            }
            let n = read_u32(control, 56) as usize;
            let reserved = read_u32(control, 64) as usize;
            let alloc = read_u32(control, 68) as usize;
            if n == 0 || !n.is_multiple_of(16) || n > reserved || reserved > alloc {
                return None;
            }
            let offset = usize::try_from(read_u64(rec, 16)).ok()?;
            let buffer = data[pool..].get(offset..)?.get(..alloc)?;
            if slot == 3 {
                if n <= MAX_PROGRAM {
                    emit(&buffer[..n], control, compute)?;
                }
            } else if (129..=MAX_PROGRAM).contains(&reserved) && reserved.is_multiple_of(16) {
                let code = &buffer[..reserved];
                // @SPECULATIVE Consecutive vertex/fragment records are warmup
                // candidates only. A draw must confirm both program identities,
                // all specialization inputs and the render state. Never cross
                // a compute, task, mesh or other intervening record.
                match (slot, (read_u32(code, 0) >> 10) & 15, previous) {
                    (0, 1, _) => vertex = Some(code),
                    (1, 5, Some(v)) => graphics(v, code),
                    _ => {}
                }
            }
        }
        pos += len;
    }
    (pos == table.len()).then_some(size)
}

fn emit(
    code: &[u8],
    control: &[u8],
    visit: &mut impl FnMut(&[u8], [u32; 3], u32, u32),
) -> Option<()> {
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_warm/warm_records.cpp#L110-L122
    let group = std::array::from_fn(|i| read_u32(control, 88 + i * 4));
    let shared = read_u32(control, 100).checked_next_multiple_of(256)?;
    let local = read_u32(control, 104);
    if !group.contains(&0)
        && group.iter().copied().fold(1, u32::saturating_mul) <= 1024
        && shared <= 256 << 10
        && local <= 1 << 20
    {
        visit(code, group, shared, local);
    }

    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReadOnlyTree;
    use nixe_loader_storage::BytesStorage;
    use std::sync::Arc;

    fn write(buf: &mut [u8], at: usize, n: u32) {
        buf[at..at + 4].copy_from_slice(&n.to_le_bytes());
    }

    #[test]
    fn embedded_compute_with_shared_control_and_truncated_tail() {
        let table = 32 + 0x150;
        let pool = table + 8 + 140 + 32;
        let mut archive = vec![0; pool + 32];
        archive[..4].copy_from_slice(b"BAHS");
        for (i, n) in [11, pool as u32 + 32, 5, 0, 32, 32, pool as u32]
            .into_iter()
            .enumerate()
        {
            write(&mut archive, 4 + i * 4, n);
        }
        let records = &mut archive[table..pool];
        write(records, 0, 180);
        write(records, 4, 2);
        for (pos, len, offset) in [(8, 140, 0), (148, 32, 16)] {
            write(records, pos, len);
            write(records, pos + 4, 3);
            write(records, pos + 12, len - 16);
            write(records, pos + 16, offset);
            write(records, pos + 24, 108);
            write(records, pos + 28, 40u32.wrapping_sub(pos as u32 + 16));
        }
        let control = &mut records[40..148];
        control[..8].copy_from_slice(&0xc998761234u64.to_le_bytes());
        for i in [56, 64, 68] {
            write(control, i, 16);
        }
        write(control, 84, 5 << 16);
        for (i, n) in [32, 2, 1, 257, 64].into_iter().enumerate() {
            write(control, 88 + i * 4, n);
        }
        archive[pool + 16] = 1;
        let mut data = b"SARC".to_vec();
        data.extend_from_slice(&archive);
        data.extend_from_slice(&archive[..pool]);
        let packed = zstd::bulk::compress(&data, 1).unwrap();
        let mut tree = ReadOnlyTree::default();
        tree.insert_file("/example.sarc.zs", Arc::new(BytesStorage(packed.into())))
            .unwrap();
        let rom = RomFsArchive::from_tree(tree).unwrap();
        let mut values = Vec::new();
        assert!(rom.visit_shaders(
            &AtomicBool::new(false),
            |code, g, s, l| values.push((code[0], g, s, l)),
            |_, _, _| unreachable!()
        ));
        assert_eq!(values, [(0, [32, 2, 1], 512, 64), (1, [32, 2, 1], 512, 64)]);
        assert!(!rom.visit_shaders(
            &AtomicBool::new(true),
            |_, _, _, _| unreachable!(),
            |_, _, _| unreachable!()
        ));
    }
    #[test]
    fn bahs_requires_adjacent_graphics_slots_and_uses_the_instruction_allocation() {
        let table = 32 + 0x150;
        let pool = table + 8 + 136 * 2 + 32 * 4;
        let mut archive = vec![0; pool + 1024];
        archive[..4].copy_from_slice(b"BAHS");
        for (i, n) in [11, pool as u32 + 1024, 5, 0, 32, 1024, pool as u32]
            .into_iter()
            .enumerate()
        {
            write(&mut archive, 4 + i * 4, n);
        }
        let records = &mut archive[table..pool];
        write(records, 0, (pool - table) as u32);
        write(records, 4, 6);
        let mut pos = 8;
        for (i, slot) in [0, 1, 0, 5, 1, 1].into_iter().enumerate() {
            let len = if i < 2 { 136 } else { 32 };
            write(records, pos, len);
            write(records, pos + 4, slot);
            write(records, pos + 12, len - 16);
            write(records, pos + 16, slot * 512);
            write(records, pos + 24, 104);
            let at = 40 + slot * 136;
            write(records, pos + 28, at.wrapping_sub(pos as u32 + 16));
            if i < 2 {
                let control = &mut records[at as usize..];
                control[..8].copy_from_slice(&0xc998761234u64.to_le_bytes());
                write(control, 56, 16);
                write(control, 64, 256);
                write(control, 68, 512);
                write(control, 84, slot << 16);
            }
            pos += len as usize;
        }
        write(&mut archive, pool, 1 << 10);
        write(&mut archive, pool + 512, 5 << 10);
        let mut pairs = Vec::new();
        let size = parse_bahs(&archive, &mut |_, _, _, _| unreachable!(), &mut |v, f| {
            pairs.push((v.len(), f.len()))
        });
        assert_eq!(size, Some(archive.len()));
        assert_eq!(pairs, [(256, 256)]);
        write(&mut archive, table + 8 + 16, 1024);
        assert!(
            parse_bahs(
                &archive,
                &mut |_, _, _, _| unreachable!(),
                &mut |_, _| unreachable!()
            )
            .is_none()
        );
    }
    #[test]
    fn bnsh_preserves_graphics_pairs_and_skips_partial_pipelines() {
        let mut b = vec![0u8; 0x400];
        b[..8].copy_from_slice(MAGIC);
        b[8..14].copy_from_slice(&[1, 4, 2, 0, 0xff, 0xfe]);
        b[0x60..0x64].copy_from_slice(b"grsc");
        for (at, value) in [
            (0x1c, 0x400),
            (0x70, 4 | (200 << 16)),
            (0x7c, 1),
            (0x80, 0xa0),
            (0xb0, 0x100),
            (0x108, 0x140),
            (0x128, 0x180),
            (0x150, 0x200),
            (0x190, 0x300),
            (0x158, 144),
            (0x198, 160),
            (0x200, 1 << 10),
            (0x300, 5 << 10),
        ] {
            write(&mut b, at, value);
        }
        let mut pairs = Vec::new();
        let mut run = |data: &[u8]| {
            parse_bnsh(data, &mut |_, _, _, _| unreachable!(), &mut |v, f| {
                pairs.push((v.len(), f.len()))
            })
        };
        assert_eq!(run(&b), Some(0x400));
        write(&mut b, 0x120, 0x1c0);
        assert_eq!(run(&b), Some(0x400));
        write(&mut b, 0x120, 0);
        write(&mut b, 0x300, 1 << 10);
        assert_eq!(run(&b), None);
        assert_eq!(pairs, [(144, 160)]);
    }
}
