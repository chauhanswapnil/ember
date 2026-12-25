//! Weight storage.

use std::ops::Range;
use std::sync::Arc;

use memmap2::Mmap;

use crate::error::{Result, bail};

#[cfg(target_endian = "big")]
compile_error!("Ember reads little-endian weights in place, so it needs a little-endian machine");

/// The upper half of an `f32`. Widening it is exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bf16(u16);

impl Bf16 {
    #[inline(always)]
    pub fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

/// Types that any correctly sized and aligned bytes are a valid value of.
///
/// # Safety
/// Implementors must have no padding and no invalid bit patterns.
pub unsafe trait Plain: Copy {}

// SAFETY: a transparent wrapper around u16.
unsafe impl Plain for Bf16 {}
// SAFETY: every bit pattern is an f32.
unsafe impl Plain for f32 {}

/// Reinterprets raw bytes, failing if they are misaligned or the wrong length.
pub fn cast_slice<T: Plain>(bytes: &[u8]) -> Result<&[T]> {
    // SAFETY: `Plain` guarantees that any bytes form a valid `T`.
    let (before, values, after) = unsafe { bytes.align_to::<T>() };
    if !before.is_empty() || !after.is_empty() {
        bail!("data is not aligned to {} bytes", size_of::<T>());
    }
    Ok(values)
}

/// A row-major bf16 matrix that stays in the mapped model file.
///
/// The file's pages are clean, so the system can drop and reload them under
/// memory pressure. Copying them to the heap would lose that, and widening
/// them to f32 would double their size.
pub struct Matrix {
    file: Arc<Mmap>,
    bytes: Range<usize>,
    rows: usize,
    cols: usize,
}

impl Matrix {
    pub fn new(file: Arc<Mmap>, bytes: Range<usize>, rows: usize, cols: usize) -> Result<Self> {
        let values: &[Bf16] = cast_slice(&file[bytes.clone()])?;
        if Some(values.len()) != rows.checked_mul(cols) {
            bail!("{} values cannot form a {rows}x{cols} matrix", values.len());
        }
        Ok(Matrix {
            file,
            bytes,
            rows,
            cols,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn values(&self) -> &[Bf16] {
        cast_slice(&self.file[self.bytes.clone()]).expect("checked in Matrix::new")
    }

    pub fn row(&self, row: usize) -> &[Bf16] {
        &self.values()[row * self.cols..][..self.cols]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_is_the_upper_half_of_f32() {
        for (bits, value) in [
            (0x3f80, 1.0),
            (0xc000, -2.0),
            (0x0000, 0.0),
            (0x7f80, f32::INFINITY),
            (0x0001, f32::from_bits(0x0001_0000)),
        ] {
            assert_eq!(Bf16(bits).to_f32(), value);
        }
    }

    #[test]
    fn casting_checks_alignment_and_length() {
        let words = [1.0f32, 2.0];
        // SAFETY: any f32 is four valid bytes.
        let (_, bytes, _) = unsafe { words.align_to::<u8>() };
        assert_eq!(cast_slice::<f32>(bytes).unwrap(), words);
        assert!(cast_slice::<f32>(&bytes[1..5]).is_err());
        assert!(cast_slice::<f32>(&bytes[..6]).is_err());
    }
}
