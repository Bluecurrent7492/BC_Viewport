// Copyright 2026 Jinu Park d/b/a Bluecurrent
// SPDX-License-Identifier: Apache-2.0

//! Fail-closed, little-endian SLART001 artifacts.

use crate::scene::SceneError;
use bc_viewport_types::slart::{
    ArtifactKind, SLART001_ALIGN, SLART001_HEADER_BYTES, SLART001_MAGIC, SLART001_SCHEMA_V1,
    SLART001_SECTION_ENTRY_BYTES,
};
use std::fmt;

mod mesh;
mod records;
pub use mesh::{decode_mesh_edges, encode_mesh_edges};
pub use records::{decode_ebom_meta, decode_import_audit, encode_ebom_meta, encode_import_audit};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CodecError {
    Truncated,
    BadMagic,
    UnsupportedVersion,
    WrongKind,
    NonZeroFlags,
    TotalBytesMismatch,
    Misaligned,
    OutOfBounds,
    Overlap,
    DuplicateSection,
    UnknownSection,
    MissingSection,
    LengthMismatch,
    ArithmeticOverflow,
    NonZeroPadding,
    InvalidUtf8,
    IndexOutOfRange,
    InvalidEnum,
    InvalidBool,
    NonFinite,
    CsrViolation,
    Scene(SceneError),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scene(e) => write!(f, "scene validation: {e}"),
            other => write!(f, "SLART001: {other:?}"),
        }
    }
}

impl std::error::Error for CodecError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Scene(e) => Some(e),
            _ => None,
        }
    }
}

impl From<SceneError> for CodecError {
    fn from(e: SceneError) -> Self {
        Self::Scene(e)
    }
}

type Result<T> = std::result::Result<T, CodecError>;

fn count(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| CodecError::ArithmeticOverflow)
}
fn size(n: u32) -> Result<usize> {
    usize::try_from(n).map_err(|_| CodecError::ArithmeticOverflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(CodecError::ArithmeticOverflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CodecError::ArithmeticOverflow)
}
fn align(n: usize) -> Result<usize> {
    Ok(add(n, SLART001_ALIGN - 1)? & !(SLART001_ALIGN - 1))
}
fn wire_size(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| CodecError::ArithmeticOverflow)
}

#[derive(Default)]
struct RecordWriter {
    bytes: Vec<u8>,
}
impl RecordWriter {
    fn u32(&mut self, n: u32) {
        self.bytes.extend_from_slice(&n.to_le_bytes());
    }
    fn u64(&mut self, n: u64) {
        self.bytes.extend_from_slice(&n.to_le_bytes());
    }
    fn f32(&mut self, n: f32) {
        self.bytes.extend_from_slice(&n.to_le_bytes());
    }
    fn f64(&mut self, n: f64) {
        self.bytes.extend_from_slice(&n.to_le_bytes());
    }
    fn vec3(&mut self, p: [f32; 3]) {
        for v in p {
            self.f32(v);
        }
    }
}

struct RecordReader<'a> {
    bytes: &'a [u8],
    at: usize,
}
impl<'a> RecordReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = add(self.at, N)?;
        let slice = self.bytes.get(self.at..end).ok_or(CodecError::Truncated)?;
        let result = slice.try_into().map_err(|_| CodecError::Truncated)?;
        self.at = end;
        Ok(result)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take()?))
    }
    fn f32(&mut self) -> Result<f32> {
        let n = f32::from_le_bytes(self.take()?);
        if !n.is_finite() {
            return Err(CodecError::NonFinite);
        }
        Ok(n)
    }
    fn f64(&mut self) -> Result<f64> {
        let n = f64::from_le_bytes(self.take()?);
        if !n.is_finite() {
            return Err(CodecError::NonFinite);
        }
        Ok(n)
    }
    fn bool(&mut self) -> Result<bool> {
        match self.u32()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CodecError::InvalidBool),
        }
    }
    fn pad(&mut self) -> Result<()> {
        if self.u32()? != 0 {
            return Err(CodecError::NonZeroPadding);
        }
        Ok(())
    }
    fn vec3(&mut self) -> Result<[f32; 3]> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }
}

struct Section {
    id: u32,
    count: u32,
    bytes: Vec<u8>,
}
impl Section {
    fn new(id: u32, count: u32, record_size: usize, bytes: Vec<u8>) -> Result<Self> {
        if mul(size(count)?, record_size)? != bytes.len() {
            return Err(CodecError::LengthMismatch);
        }
        Ok(Self { id, count, bytes })
    }
}

/// The single container writer shared by all artifact kinds.
struct SlartContainerWriter;
impl SlartContainerWriter {
    fn encode(kind: ArtifactKind, mut sections: Vec<Section>) -> Result<Vec<u8>> {
        sections.sort_by_key(|s| s.id);
        if sections.windows(2).any(|s| s[0].id == s[1].id) {
            return Err(CodecError::DuplicateSection);
        }
        let n = count(sections.len())?;
        let directory_end = add(
            SLART001_HEADER_BYTES,
            mul(sections.len(), SLART001_SECTION_ENTRY_BYTES)?,
        )?;
        let mut offset = align(directory_end)?;
        let mut directory = RecordWriter::default();
        for s in &sections {
            directory.u32(s.id);
            directory.u32(s.count);
            directory.u64(wire_size(offset)?);
            directory.u64(wire_size(s.bytes.len())?);
            offset = align(add(offset, s.bytes.len())?)?;
        }
        let mut w = RecordWriter::default();
        w.bytes.extend_from_slice(&SLART001_MAGIC);
        w.u32(SLART001_SCHEMA_V1);
        w.u32(kind.as_u32());
        w.u32(n);
        w.u32(0);
        w.u64(wire_size(offset)?);
        w.bytes.extend_from_slice(&directory.bytes);
        for s in sections {
            w.bytes.resize(align(w.bytes.len())?, 0);
            w.bytes.extend_from_slice(&s.bytes);
        }
        w.bytes.resize(offset, 0);
        Ok(w.bytes)
    }
}

struct SectionView<'a> {
    id: u32,
    count: u32,
    bytes: &'a [u8],
}

/// Validates all framing before a record decoder can inspect any section.
struct SlartContainerReader<'a> {
    sections: Vec<SectionView<'a>>,
}
impl<'a> SlartContainerReader<'a> {
    /// `specs` are the required sections; `optional` ones may be present or absent.
    fn new(
        bytes: &'a [u8],
        kind: ArtifactKind,
        specs: &[(u32, usize)],
        optional: &[(u32, usize)],
    ) -> Result<Self> {
        if bytes.len() < SLART001_HEADER_BYTES {
            return Err(CodecError::Truncated);
        }
        let mut r = RecordReader::new(bytes);
        if r.take::<8>()? != SLART001_MAGIC {
            return Err(CodecError::BadMagic);
        }
        if r.u32()? != SLART001_SCHEMA_V1 {
            return Err(CodecError::UnsupportedVersion);
        }
        if r.u32()? != kind.as_u32() {
            return Err(CodecError::WrongKind);
        }
        let n = size(r.u32()?)?;
        if r.u32()? != 0 {
            return Err(CodecError::NonZeroFlags);
        }
        let total = r.u64()?;
        if total != wire_size(bytes.len())? {
            return Err(CodecError::TotalBytesMismatch);
        }
        if total % 8 != 0 {
            return Err(CodecError::Misaligned);
        }
        let directory_end = add(SLART001_HEADER_BYTES, mul(n, SLART001_SECTION_ENTRY_BYTES)?)?;
        if directory_end > bytes.len() {
            return Err(CodecError::Truncated);
        }
        if n < specs.len() || n > specs.len() + optional.len() {
            return Err(CodecError::MissingSection);
        }
        let mut sections = Vec::new();
        let mut ranges = Vec::new();
        for _ in 0..n {
            let id = r.u32()?;
            let count = r.u32()?;
            let offset = r.u64()?;
            let length = r.u64()?;
            let record_size = specs
                .iter()
                .chain(optional)
                .find(|s| s.0 == id)
                .ok_or(CodecError::UnknownSection)?
                .1;
            if sections.iter().any(|s: &SectionView<'_>| s.id == id) {
                return Err(CodecError::DuplicateSection);
            }
            // Check wire arithmetic before alignment, including adversarial u64 offsets.
            let end = offset
                .checked_add(length)
                .ok_or(CodecError::ArithmeticOverflow)?;
            if offset % 8 != 0 {
                return Err(CodecError::Misaligned);
            }
            let start = usize::try_from(offset).map_err(|_| CodecError::ArithmeticOverflow)?;
            let end = usize::try_from(end).map_err(|_| CodecError::ArithmeticOverflow)?;
            if start < directory_end || end > bytes.len() {
                return Err(CodecError::OutOfBounds);
            }
            let expected = u64::from(count)
                .checked_mul(wire_size(record_size)?)
                .ok_or(CodecError::ArithmeticOverflow)?;
            if length != expected {
                return Err(CodecError::LengthMismatch);
            }
            let data = bytes.get(start..end).ok_or(CodecError::OutOfBounds)?;
            sections.push(SectionView {
                id,
                count,
                bytes: data,
            });
            ranges.push((start, end));
        }
        if specs
            .iter()
            .any(|(id, _)| !sections.iter().any(|s| s.id == *id))
        {
            return Err(CodecError::MissingSection);
        }
        ranges.sort_unstable();
        let mut covered_end = directory_end;
        for (start, end) in ranges {
            // Empty sections cover no bytes and may share boundaries.
            if start == end {
                continue;
            }
            if start < covered_end {
                return Err(CodecError::Overlap);
            }
            if bytes
                .get(covered_end..start)
                .ok_or(CodecError::OutOfBounds)?
                .iter()
                .any(|b| *b != 0)
            {
                return Err(CodecError::NonZeroPadding);
            }
            covered_end = end;
        }
        if bytes
            .get(covered_end..)
            .ok_or(CodecError::OutOfBounds)?
            .iter()
            .any(|b| *b != 0)
        {
            return Err(CodecError::NonZeroPadding);
        }
        Ok(Self { sections })
    }
    fn section(&self, id: u32) -> Result<&'a [u8]> {
        self.sections
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.bytes)
            .ok_or(CodecError::MissingSection)
    }
    fn has(&self, id: u32) -> bool {
        self.sections.iter().any(|s| s.id == id)
    }
    fn count(&self, id: u32) -> Result<u32> {
        self.sections
            .iter()
            .find(|s| s.id == id)
            .map(|s| s.count)
            .ok_or(CodecError::MissingSection)
    }
}

fn string_at(bytes: &[u8], offset: u32, len: u32) -> Result<String> {
    let start = size(offset)?;
    let end = add(start, size(len)?)?;
    let range = bytes.get(start..end).ok_or(CodecError::IndexOutOfRange)?;
    Ok(std::str::from_utf8(range)
        .map_err(|_| CodecError::InvalidUtf8)?
        .to_owned())
}

fn append_string(bytes: &mut Vec<u8>, text: &str) -> Result<(u32, u32)> {
    let offset = count(bytes.len())?;
    let len = count(text.len())?;
    count(add(bytes.len(), text.len())?)?;
    bytes.extend_from_slice(text.as_bytes());
    Ok((offset, len))
}

#[cfg(test)]
mod tests;
