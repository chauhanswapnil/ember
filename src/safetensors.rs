//! Reads tensors from a memory-mapped safetensors file.
//!
//! Format: an 8-byte little-endian header length, a JSON header, then the raw
//! tensor data. See <https://github.com/huggingface/safetensors#format>.

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use serde_json::Value;

use crate::error::{Error, Result, bail};
use crate::tensor::{Affine, Halves, Mapped, Matrix, Plain, Weights, cast_slice};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dtype {
    Bf16,
    F16,
    F32,
    U32,
}

impl Dtype {
    fn size(self) -> usize {
        match self {
            Dtype::Bf16 | Dtype::F16 => 2,
            Dtype::F32 | Dtype::U32 => 4,
        }
    }
}

struct Entry {
    dtype: Dtype,
    shape: Vec<usize>,
    /// Byte range in the whole file.
    bytes: Range<usize>,
}

pub struct SafeTensors {
    path: PathBuf,
    map: Arc<Mmap>,
    entries: HashMap<String, Entry>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| Error::in_file(path, e))?;
        // SAFETY: the mapping is read-only. As with any mapped file, another
        // process that truncates or rewrites it while Ember runs would break
        // this. Model files are written once, so we accept that.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| Error::in_file(path, e))?;
        let entries = parse_header(&map).map_err(|e| Error::in_file(path, e))?;
        Ok(SafeTensors {
            path: path.to_owned(),
            map: Arc::new(map),
            entries,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// The weights of `<name>.weight`: bf16, or 4-bit in groups of `group`.
    pub fn matrix(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        group: Option<usize>,
    ) -> Result<Matrix> {
        let weight = format!("{name}.weight");
        let weights = match group {
            None => Weights::Bf16(self.mapped(&weight, Dtype::Bf16, &[rows, cols])?),
            Some(group) => {
                let shape = [rows, cols / group];
                Weights::Affine(Affine {
                    // Eight codes to a word.
                    codes: self.mapped(&weight, Dtype::U32, &[rows, cols / 8])?,
                    scales: self.halves(&format!("{name}.scales"), &shape)?,
                    biases: self.halves(&format!("{name}.biases"), &shape)?,
                    group,
                })
            }
        };
        Matrix::new(rows, cols, weights).map_err(|e| self.error(&weight, e))
    }

    fn mapped<T: Plain>(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<Mapped<T>> {
        let entry = self.entry(name, dtype, shape)?;
        Mapped::new(self.map.clone(), entry.bytes.clone()).map_err(|e| self.error(name, e))
    }

    fn halves(&self, name: &str, shape: &[usize]) -> Result<Halves> {
        match self.entries.get(name).map(|e| e.dtype) {
            Some(Dtype::F16) => Ok(Halves::F16(self.mapped(name, Dtype::F16, shape)?)),
            _ => Ok(Halves::Bf16(self.mapped(name, Dtype::Bf16, shape)?)),
        }
    }

    /// A 1-D tensor of any float type, widened to f32.
    pub fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        self.floats(name, &[len])
    }

    /// The values of a tensor of any shape and float type, widened to f32.
    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        if let Some(Dtype::F32) = self.entries.get(name).map(|e| e.dtype) {
            let values: Mapped<f32> = self.mapped(name, Dtype::F32, shape)?;
            return Ok(values.values().to_vec());
        }
        let values = self.halves(name, shape)?;
        Ok((0..shape.iter().product()).map(|i| values.get(i)).collect())
    }

    /// The shape of a tensor, if there is one with this name.
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    /// A 2-D f32 tensor with a given number of columns, as `(rows, values)`.
    pub fn f32_rows(&self, name: &str, cols: usize) -> Result<(usize, &[f32])> {
        let rows = match self.entries.get(name).map(|e| e.shape.as_slice()) {
            Some(&[rows, _]) => rows,
            _ => 0,
        };
        let entry = self.entry(name, Dtype::F32, &[rows, cols])?;
        let values = cast_slice(&self.map[entry.bytes.clone()]).map_err(|e| self.error(name, e))?;
        Ok((rows, values))
    }

    fn entry(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<&Entry> {
        let Some(entry) = self.entries.get(name) else {
            return Err(self.error(name, "tensor not found"));
        };
        if entry.dtype != dtype || entry.shape != shape {
            return Err(self.error(
                name,
                format!(
                    "expected {dtype:?} {shape:?}, found {:?} {:?}",
                    entry.dtype, entry.shape
                ),
            ));
        }
        Ok(entry)
    }

    fn error(&self, name: &str, cause: impl std::fmt::Display) -> Error {
        Error::in_file(&self.path, format!("{name}: {cause}"))
    }
}

/// Parses and bounds-checks the header, so later slicing cannot fail.
fn parse_header(file: &[u8]) -> Result<HashMap<String, Entry>> {
    let Some((len, rest)) = file.split_first_chunk::<8>() else {
        bail!("too short to be a safetensors file");
    };
    let len = u64::from_le_bytes(*len);
    let Some(header) = usize::try_from(len).ok().and_then(|len| rest.get(..len)) else {
        bail!("header length {len} runs past the end of the file");
    };
    let data_start = 8 + header.len();
    let data_len = file.len() - data_start;

    let header: Value =
        serde_json::from_slice(header).map_err(|e| Error::new(format!("bad header: {e}")))?;
    let Value::Object(header) = header else {
        bail!("header is not a JSON object");
    };

    let mut entries = HashMap::with_capacity(header.len());
    for (name, info) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = match info["dtype"].as_str() {
            Some("BF16") => Dtype::Bf16,
            Some("F16") => Dtype::F16,
            Some("F32") => Dtype::F32,
            Some("U32") => Dtype::U32,
            other => bail!("{name}: unsupported dtype {other:?}"),
        };
        let (Some(shape), Some(offsets)) = (
            usize_array(&info["shape"]),
            usize_array(&info["data_offsets"]),
        ) else {
            bail!("{name}: malformed shape or data_offsets");
        };
        let &[start, end] = offsets.as_slice() else {
            bail!("{name}: data_offsets must have two entries");
        };
        let size = shape
            .iter()
            .try_fold(dtype.size(), |size, &dim| size.checked_mul(dim));
        if start > end || end > data_len || size != Some(end - start) {
            bail!("{name}: data_offsets {start}..{end} do not fit the shape or the file");
        }
        entries.insert(
            name,
            Entry {
                dtype,
                shape,
                bytes: data_start + start..data_start + end,
            },
        );
    }
    Ok(entries)
}

fn usize_array(value: &Value) -> Option<Vec<usize>> {
    value
        .as_array()?
        .iter()
        .map(|v| v.as_u64().and_then(|v| usize::try_from(v).ok()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        bytes
    }

    #[test]
    fn reads_a_valid_header() {
        let bytes = file(
            r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}}"#,
            &[0; 12],
        );
        let entries = parse_header(&bytes).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries["a"].shape, [2, 3]);
        assert_eq!(entries["a"].bytes, bytes.len() - 12..bytes.len());
    }

    #[test]
    fn rejects_malformed_files() {
        let tensor = |fields: &str| file(&format!(r#"{{"a":{{{fields}}}}}"#), &[0; 12]);
        let cases = [
            ("empty file", vec![]),
            ("header past the end", 100u64.to_le_bytes().to_vec()),
            ("huge header", u64::MAX.to_le_bytes().to_vec()),
            ("header is not JSON", file("nope", &[])),
            (
                "offsets past the end",
                tensor(r#""dtype":"BF16","shape":[2,4],"data_offsets":[0,16]"#),
            ),
            (
                "offsets disagree with the shape",
                tensor(r#""dtype":"BF16","shape":[2,3],"data_offsets":[0,10]"#),
            ),
            (
                "reversed offsets",
                tensor(r#""dtype":"BF16","shape":[0],"data_offsets":[4,2]"#),
            ),
            (
                "shape overflows",
                tensor(r#""dtype":"BF16","shape":[9223372036854775807,4],"data_offsets":[0,12]"#),
            ),
            (
                "unknown dtype",
                tensor(r#""dtype":"I64","shape":[1],"data_offsets":[0,8]"#),
            ),
        ];
        for (what, bytes) in cases {
            assert!(parse_header(&bytes).is_err(), "accepted: {what}");
        }
    }
}
