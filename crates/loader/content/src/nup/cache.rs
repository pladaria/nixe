use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};

use nixe_loader_storage::{Storage, StorageError, SubStorage};
use sha2::{Digest, Sha256};
use zstd::zstd_safe::{self, DCtx, DParameter, InBuffer, OutBuffer};

use crate::zstd_stream::MAX_WINDOW_LOG;

const BUDGET: u64 = 512 * 1024 * 1024;
const IN_MEMORY_LIMIT: u64 = BUDGET / 2;
const INPUT_CHUNK: usize = 128 * 1024;
// Includes the decoder context and its compressed block buffer.
const DECODER_CHARGE: u64 = 256 * 1024;

/// One container owns the cache; opening the same physical extent shares its decoding state.
#[derive(Default)]
pub(super) struct Cache {
    entries: HashMap<u64, Entry>,
    ages: BTreeMap<u64, u64>,
    clock: u64,
    bytes: u64,
}

struct Entry {
    age: u64,
    charge: u64,
    member: Arc<Mutex<Member>>,
}

impl Cache {
    fn get(&mut self, view: &CompressedFile) -> Result<Arc<Mutex<Member>>, StorageError> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or_else(|| invalid("NUP cache age overflow"))?;
        if let Some(entry) = self.entries.get_mut(&view.key) {
            self.ages.remove(&entry.age);
            entry.age = self.clock;
            self.ages.insert(entry.age, view.key);
            return Ok(entry.member.clone());
        }
        // A stable destination doubles as Zstd's history window. Only spill
        // decoders need a separate window and a reusable output chunk.
        let charge = DECODER_CHARGE
            + if view.size <= IN_MEMORY_LIMIT {
                view.size
            } else {
                (1 << MAX_WINDOW_LOG) + DCtx::out_size() as u64
            };
        while self.bytes + charge > BUDGET {
            let Some((_, key)) = self.ages.pop_first() else {
                break;
            };
            let entry = self.entries.remove(&key).expect("cache age has an entry");
            self.bytes -= entry.charge;
        }
        // Reserve the entry under the index lock. The first reader opens
        // the stream and allocates its destination under the member lock.
        let member = Arc::new(Mutex::new(Member::default()));
        self.bytes += charge;
        self.ages.insert(self.clock, view.key);
        self.entries.insert(
            view.key,
            Entry {
                age: self.clock,
                charge,
                member: member.clone(),
            },
        );
        Ok(member)
    }
}

#[derive(Default)]
struct Member {
    // In memory this is the immutable decoded prefix. For a spill it is
    // just the current block, which is appended to the temporary file.
    bytes: Vec<u8>,
    spill: Option<File>,
    produced: u64,
    consumed: u64,
    decoder: Option<DCtx<'static>>,
    hash: Sha256,
    failure: Option<String>,
}

impl Member {
    fn start(&mut self, size: u64, header: &[u8]) -> Result<(), StorageError> {
        if !header.starts_with(&[0x28, 0xb5, 0x2f, 0xfd])
            || zstd_safe::get_frame_content_size(header).ok().flatten() != Some(size)
        {
            return Err(invalid("invalid NUP Zstandard frame or content size"));
        }
        let mut decoder =
            DCtx::try_create().ok_or_else(|| invalid("cannot allocate NUP decoder"))?;
        decoder
            .set_parameter(DParameter::WindowLogMax(MAX_WINDOW_LOG))
            .map_err(zstd_error)?;
        let capacity = if size <= IN_MEMORY_LIMIT {
            // ZSTD_d_stableOutBuffer in the bundled zstd.h. Never move or
            // mutate the initialized prefix while the decoder references it.
            decoder
                .set_parameter(DParameter::StableOutBuffer(true))
                .map_err(zstd_error)?;
            size as usize
        } else {
            self.spill = Some(tempfile::tempfile()?);
            DCtx::out_size()
        };
        self.bytes
            .try_reserve_exact(capacity)
            .map_err(|e| invalid(e.to_string()))?;
        self.decoder = Some(decoder);
        Ok(())
    }

    fn decode(
        &mut self,
        view: &CompressedFile,
        end: u64,
        scratch: &mut [u8],
    ) -> Result<(), StorageError> {
        let extent = view.source.len()?;
        if let Some(file) = &mut self.spill {
            file.seek(SeekFrom::Start(self.produced))?;
        }
        loop {
            let count = (extent - self.consumed).min(INPUT_CHUNK as u64) as usize;
            if count == 0 {
                return Err(invalid("truncated NUP Zstandard frame"));
            }
            let chunk = &mut scratch[..count];
            view.source.read_at(self.consumed, chunk)?;
            if self.consumed == 0 {
                self.start(view.size, chunk)?;
            }
            self.consumed += count as u64;
            let decoder = self.decoder.as_mut().expect("active NUP decoder");
            let mut input = InBuffer { src: chunk, pos: 0 };
            loop {
                if self.spill.is_some() {
                    self.bytes.clear();
                }
                let start = self.bytes.len();
                let before = input.pos;
                // OutBuffer publishes only initialized bytes to the Vec.
                let mut out = OutBuffer::around_pos(&mut self.bytes, start);
                let remaining = decoder
                    .decompress_stream(&mut out, &mut input)
                    .map_err(zstd_error)?;
                let data = &self.bytes[start..];
                if data.len() as u64 > view.size - self.produced {
                    return Err(invalid("NUP member exceeds declared size"));
                }
                self.hash.update(data);
                if let Some(file) = &mut self.spill {
                    file.write_all(data)?;
                }
                self.produced += data.len() as u64;
                if remaining == 0 {
                    if input.pos != count || self.consumed != extent || self.produced != view.size {
                        return Err(invalid("NUP frame does not match declared extent or size"));
                    }
                    if self.hash.finalize_reset().as_slice() != view.hash {
                        return Err(invalid("NUP member SHA-256 mismatch"));
                    }
                    self.decoder = None;
                    return Ok(());
                }
                if input.pos == count
                    && (self.spill.is_none() || self.bytes.len() < self.bytes.capacity())
                {
                    break;
                }
                if input.pos == before && data.is_empty() {
                    return Err(invalid("NUP decoder made no progress"));
                }
            }
            // Consume whole compressed chunks so no member retains an input
            // buffer. Verify the frame trailer before exposing the last byte.
            if self.produced >= end && self.produced < view.size {
                return Ok(());
            }
        }
    }
}

fn zstd_error(code: usize) -> StorageError {
    invalid(format!(
        "NUP Zstandard decode failed: {}",
        zstd_safe::get_error_name(code)
    ))
}

pub(super) struct CompressedFile {
    pub(super) source: SubStorage,
    pub(super) key: u64,
    pub(super) size: u64,
    pub(super) hash: [u8; 32],
    pub(super) cache: Arc<Mutex<Cache>>,
}

impl Storage for CompressedFile {
    fn len(&self) -> Result<u64, StorageError> {
        Ok(self.size)
    }

    fn read_at(&self, offset: u64, bytes: &mut [u8]) -> Result<(), StorageError> {
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or(StorageError::OutOfBounds)?;
        if end > self.size {
            return Err(StorageError::OutOfBounds);
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let member = self
            .cache
            .lock()
            .map_err(|_| invalid("NUP cache lock poisoned"))?
            .get(self)?;
        let mut member = member
            .lock()
            .map_err(|_| invalid("NUP member lock poisoned"))?;
        if let Some(reason) = &member.failure {
            return Err(invalid(reason.clone()));
        }
        if end > member.produced {
            thread_local! {
                static INPUT: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
            }
            let mut input = INPUT.take();
            // A nested archive read on this thread can temporarily own the buffer.
            input.resize(INPUT_CHUNK, 0);
            let result = member.decode(self, end, &mut input);
            INPUT.set(input);
            if let Err(error) = result {
                member.decoder = None;
                member.failure = Some(error.to_string());
                return Err(error);
            }
        }
        if let Some(file) = &mut member.spill {
            file.seek(SeekFrom::Start(offset))?;
            file.read_exact(bytes)?;
        } else {
            bytes.copy_from_slice(&member.bytes[offset as usize..end as usize]);
        }
        Ok(())
    }
}

fn invalid(reason: impl Into<String>) -> StorageError {
    StorageError::InvalidData(reason.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_loader_storage::BytesStorage;

    fn file(plain: &[u8], encoded: Vec<u8>) -> CompressedFile {
        let len = encoded.len() as u64;
        CompressedFile {
            source: SubStorage::new(Arc::new(BytesStorage(encoded.into())), 0, len).unwrap(),
            key: 0,
            size: plain.len() as u64,
            hash: Sha256::digest(plain).into(),
            cache: Arc::default(),
        }
    }

    #[test]
    fn incremental_reads_share_a_stable_prefix() {
        // Incompressible blocks keep the first request short of the end of the frame.
        let mut seed = 7_u32;
        let plain: Vec<_> = (0..5 * INPUT_CHUNK)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect();
        let view = file(&plain, zstd::bulk::compress(&plain, 1).unwrap());
        let mut data = [0; 31];
        view.read_at(0, &mut data).unwrap();
        let entry = view.cache.lock().unwrap().get(&view).unwrap();
        let prefix = entry.lock().unwrap().produced;
        assert!(prefix >= data.len() as u64 && prefix < view.size);
        assert_eq!(data, plain[..data.len()]);
        let alias = CompressedFile {
            source: view.source.clone(),
            cache: view.cache.clone(),
            ..view
        };
        alias.read_at(1, &mut data).unwrap();
        assert_eq!(data, plain[1..1 + data.len()]);
        let last = plain.len() - data.len();
        view.read_at(last as u64, &mut data).unwrap();
        assert_eq!(data, plain[last..]);
        assert!(entry.lock().unwrap().decoder.is_none());
        alias.read_at(prefix - 1, &mut data).unwrap();
        assert_eq!(data, plain[prefix as usize - 1..][..data.len()]);
    }

    #[test]
    fn invalid_frame_never_publishes_cached_output() {
        let plain = b"verify the frame before serving its last byte";
        let frame = zstd::bulk::compress(plain, 1).unwrap();
        let mut wrong_hash = file(plain, frame.clone());
        wrong_hash.hash[0] ^= 1;
        for view in [
            wrong_hash,
            file(plain, frame[..frame.len() - 1].to_vec()),
            file(plain, [frame.as_slice(), &[0]].concat()),
            file(&plain[1..], frame),
        ] {
            let mut byte = [0];
            assert!(view.read_at(view.size - 1, &mut byte).is_err());
            assert!(view.read_at(0, &mut byte).is_err());
            assert_eq!(byte, [0]);
        }
    }
}
