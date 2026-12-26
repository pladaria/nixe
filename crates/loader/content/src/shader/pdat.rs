//! PARC v4 asset catalogs index individual programs inside PDAT packs.
//! @SPECULATIVE The catalog layout and Bin/SdB asset tags are inferred from
//! Kirby Air Riders. Verify pack identity, control records and stage headers
//! before offering candidates for live specialization checks.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_warm/shader_archives.cpp#L936-L1049
use super::*;
use std::collections::{BTreeMap, BTreeSet};

const WINDOW: usize = 4 << 20;
const CONTROL: [u8; 8] = 0xc998761234u64.to_le_bytes();

fn section<'a>(data: &mut &'a [u8], header_excluded: bool) -> Option<(usize, &'a [u8])> {
    let header = data.get(..8)?;
    let len = read_u32(header, 0) as usize;
    let size = if header_excluded {
        len.checked_add(8)?
    } else {
        len
    };
    let (section, rest) = data.split_at_checked(size)?;
    *data = rest;
    Some((read_u32(header, 4) as usize, section.get(8..)?))
}

struct Catalog<'a> {
    packs: &'a [u8],
    entries: &'a [u8],
    shaders: BTreeMap<u32, BTreeSet<usize>>,
}

impl<'a> Catalog<'a> {
    fn parse(bytes: &'a [u8]) -> Option<Self> {
        let mut data = bytes.get(56..)?;
        if bytes.get(..4)? != b"PARC"
            || read_u32(bytes, 4) != 4
            || read_u64(bytes, 8) != data.len() as u64
        {
            return None;
        }
        let (count, packs) = section(&mut data, false)?;
        let packs = packs.get(4..)?;
        if packs.len() != count.checked_mul(32)? {
            return None;
        }
        // Name indexes, resource metadata and dependencies precede the
        // variable-length asset lists. Only the last size omits its header.
        for _ in 0..4 {
            section(&mut data, false)?;
        }
        section(&mut data, true)?;
        let (assets, lists) = section(&mut data, false)?;
        let (offsets, lists) = lists.split_at_checked(assets.checked_mul(4)?)?;
        let (count, entries) = section(&mut data, false)?;
        if entries.len() != count.checked_mul(64)? || !data.is_empty() {
            return None;
        }
        let mut shaders = BTreeMap::new();
        let mut position = 0;
        for offset in offsets.chunks_exact(4) {
            if read_u32(offset, 0) as usize != position {
                return None;
            }
            let list = lists.get(position..)?;
            let n = read_u32(list.get(..40)?, 0) as usize;
            let fields = list[40..].get(..n.checked_mul(48)?)?;
            position += 40 + fields.len();
            for field in fields.chunks_exact(48) {
                if matches!(&field[..4], b"Bin\0" | b"SdB\0") {
                    let index = read_u32(field, 8) as usize;
                    if index >= count {
                        return None;
                    }
                    let id = read_u32(entries, index * 64);
                    if id as usize >= packs.len() / 32 {
                        return None;
                    }
                    shaders
                        .entry(id)
                        .or_insert_with(BTreeSet::new)
                        .insert(index);
                }
            }
        }
        (position == lists.len()).then_some(Self {
            packs,
            entries,
            shaders,
        })
    }

    fn visit(
        self,
        rom: &RomFsArchive,
        stem: &str,
        stop: &AtomicBool,
        compute: &mut impl FnMut(&[u8], [u32; 3], u32, u32),
        graphics: &mut impl FnMut(&[u8], &[u8]),
    ) -> Result<(), String> {
        let mut pending = self.shaders;
        let mut decoder = zstd::bulk::Decompressor::new().map_err(|e| e.to_string())?;
        let mut window = Vec::new();
        let mut output = Vec::with_capacity(WINDOW);
        for file in rom.files().iter().filter(|f| {
            f.path()
                .strip_prefix(stem)
                .is_some_and(|p| p.starts_with('_') && p.ends_with(".dat"))
        }) {
            if stop.load(Ordering::Relaxed) {
                return Err("scan stopped".into());
            }
            if pending.is_empty() {
                break;
            }
            let pack = rom.open_file(file).map_err(|e| e.to_string())?;
            let mut header = [0; 64];
            pack.read_at(0, &mut header).map_err(|e| e.to_string())?;
            let id = read_u32(&header, 8);
            if &header[..4] != b"PDAT"
                || read_u32(&header, 4) != 2
                || read_u64(&header, 16).checked_add(64) != Some(file.size())
                || self.packs.chunks_exact(32).nth(id as usize) != Some(&header[24..56])
            {
                continue;
            }
            let Some(indices) = pending.remove(&id) else {
                continue;
            };
            let mut start = u64::MAX;
            for index in indices {
                if stop.load(Ordering::Relaxed) {
                    return Err("scan stopped".into());
                }
                let entry = &self.entries[index * 64..];
                let offset = read_u64(entry, 8);
                let len = read_u64(entry, 16);
                let decoded = read_u64(entry, 24);
                if len == 0
                    || len > WINDOW as u64
                    || decoded > WINDOW as u64
                    || offset.checked_add(len).is_none_or(|end| end > file.size())
                {
                    return Err(format!("invalid PDAT asset extent for entry {index}"));
                }
                // Neighboring assets share a read. No full pack or decompressed
                // archive is retained, even for files larger than 4 GiB.
                if offset < start || offset - start + len > window.len() as u64 {
                    start = offset;
                    window.resize((file.size() - offset).min(WINDOW as u64) as usize, 0);
                    pack.read_at(start, &mut window)
                        .map_err(|e| e.to_string())?;
                }
                let at = (offset - start) as usize;
                let frame = &window[at..at + len as usize];
                let data = match read_u32(entry, 4) {
                    0 => frame,
                    1 => {
                        output.clear();
                        decoder
                            .decompress_to_buffer(frame, &mut output)
                            .map_err(|e| e.to_string())?;
                        &output
                    }
                    format => return Err(format!("unsupported PDAT compression {format}")),
                };
                if data.len() as u64 != decoded {
                    return Err(format!("incorrect PDAT asset size for entry {index}"));
                }
                programs(data, compute, graphics);
            }
        }
        if !pending.is_empty() {
            return Err(format!("missing {} PDAT packs", pending.len()));
        }
        Ok(())
    }
}

fn programs(
    data: &[u8],
    compute: &mut impl FnMut(&[u8], [u32; 3], u32, u32),
    graphics: &mut impl FnMut(&[u8], &[u8]),
) {
    let mut rest = data;
    let mut vertex = None;
    let mut pair = None;
    while let Some(at) = memchr::memmem::find(rest, &CONTROL) {
        let record = &rest[at..];
        if record.len() < 88 {
            return;
        }
        let control = read_u32(record, 48) as usize;
        let size = read_u32(record, 56) as usize;
        let reserved = read_u32(record, 64) as usize;
        let alloc = read_u32(record, 68) as usize;
        if control < 88
            || size == 0
            || !size.is_multiple_of(16)
            || size > reserved
            || reserved > alloc
            || reserved > MAX_PROGRAM
            || !reserved.is_multiple_of(16)
        {
            return;
        }
        let Some((header, body)) = record.split_at_checked(control) else {
            return;
        };
        let Some((code, next)) = body.split_at_checked(alloc) else {
            return;
        };
        rest = next;
        let code = &code[..reserved];
        match header[86] {
            5 if control >= 108 => {
                emit(&code[..size], header, compute);
                return;
            }
            0 if code.len() > 128 && (read_u32(code, 0) >> 10) & 15 == 1 && vertex.is_none() => {
                vertex = Some(code)
            }
            1 if code.len() > 128 && (read_u32(code, 0) >> 10) & 15 == 5 && pair.is_none() => {
                pair = vertex.map(|v| (v, code))
            }
            _ => return,
        }
    }
    // A third stage, e.g. geometry, changes the vertex/fragment interface.
    if let Some((v, f)) = pair {
        graphics(v, f);
    }
}

pub(super) fn visit(
    rom: &RomFsArchive,
    file: &RomFsFile,
    stop: &AtomicBool,
    compute: &mut impl FnMut(&[u8], [u32; 3], u32, u32),
    graphics: &mut impl FnMut(&[u8], &[u8]),
) -> Result<(), String> {
    let bytes = rom.shader_archive(file)?;
    if !bytes.starts_with(b"PARC") {
        return Ok(());
    }
    let catalog = Catalog::parse(&bytes).ok_or("invalid PARC shader catalog")?;
    catalog.visit(
        rom,
        file.path().trim_end_matches(".cat"),
        stop,
        compute,
        graphics,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(data: &mut [u8], offset: usize, value: u32) {
        data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn program(stage: u8) -> Vec<u8> {
        let mut data = vec![0; 112 + 256];
        data[..8].copy_from_slice(&CONTROL);
        for (offset, value) in [
            (48, 112),
            (56, 144),
            (64, 160),
            (68, 256),
            (88, 32),
            (92, 1),
            (96, 1),
            (100, 257),
            (104, 16),
        ] {
            word(&mut data, offset, value);
        }
        data[86] = stage;
        word(&mut data, 112, if stage == 0 { 1 << 10 } else { 5 << 10 });
        data
    }

    #[test]
    fn only_complete_graphics_pairs_are_candidates() {
        let mut data = [program(0), program(1)].concat();
        let mut pairs = Vec::new();
        let mut visit = |v: &[u8], f: &[u8]| pairs.push((v.len(), f.len()));
        programs(&data, &mut |_, _, _, _| unreachable!(), &mut visit);
        programs(
            &data[..data.len() - 1],
            &mut |_, _, _, _| unreachable!(),
            &mut visit,
        );
        data.extend(program(2));
        programs(&data, &mut |_, _, _, _| unreachable!(), &mut visit);
        assert_eq!(pairs, [(160, 160)]);
    }

    #[test]
    fn compute_excludes_padding_and_uses_control_dimensions() {
        let mut data = program(5);
        let mut compute = Vec::new();
        let mut record =
            |code: &[u8], group, shared, local| compute.push((code.len(), group, shared, local));
        programs(&data, &mut record, &mut |_, _| unreachable!());
        word(&mut data, 56, 176);
        programs(&data, &mut record, &mut |_, _| unreachable!());
        assert_eq!(compute, [(144, [32, 1, 1], 512, 16)]);
    }
}
