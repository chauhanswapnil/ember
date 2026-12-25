//! Weight storage.

use std::marker::PhantomData;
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

/// IEEE half precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct F16(u16);

impl F16 {
    /// Exact for finite values. Infinities and NaN are not supported.
    #[inline(always)]
    pub fn to_f32(self) -> f32 {
        // Put exponent and mantissa in place, then correct the exponent bias
        // with a multiplication, which also normalises subnormals.
        let magnitude = f32::from_bits(((self.0 & 0x7fff) as u32) << 13);
        let bias = f32::from_bits((127 + 127 - 15) << 23);
        let sign = ((self.0 & 0x8000) as u32) << 16;
        f32::from_bits((magnitude * bias).to_bits() | sign)
    }

    /// Rounds to nearest, ties to even. Values out of range become the largest
    /// finite one.
    pub fn from_f32(value: f32) -> Self {
        let sign = ((value.to_bits() >> 16) & 0x8000) as u16;
        let magnitude = value.abs().min(65504.0);
        let bits = if magnitude < f32::from_bits((127 - 14) << 23) {
            // Subnormal: the result counts multiples of 2^-24.
            (magnitude * f32::from_bits((127 + 24) << 23)).round_ties_even() as u16
        } else {
            let bits = magnitude.to_bits() - ((127 - 15) << 23);
            let (kept, dropped) = (bits >> 13, bits & 0x1fff);
            let round_up = dropped > 0x1000 || (dropped == 0x1000 && kept & 1 == 1);
            kept as u16 + round_up as u16
        };
        F16(sign | bits)
    }

    pub fn to_bits(self) -> u16 {
        self.0
    }
}

impl From<f32> for F16 {
    fn from(value: f32) -> Self {
        F16::from_f32(value)
    }
}

/// Types that any correctly sized and aligned bytes are a valid value of.
///
/// # Safety
/// Implementors must have no padding and no invalid bit patterns.
pub unsafe trait Plain: Copy {}

// SAFETY: a transparent wrapper around u16.
unsafe impl Plain for Bf16 {}
// SAFETY: a transparent wrapper around u16.
unsafe impl Plain for F16 {}
// SAFETY: every bit pattern is a u8.
unsafe impl Plain for u8 {}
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

/// Part of a mapped file, checked to hold values of type `T`.
///
/// The file's pages are clean, so the system can drop and reload them under
/// memory pressure. Copying them to the heap would lose that.
#[derive(Clone)]
pub struct Mapped<T> {
    file: Arc<Mmap>,
    bytes: Range<usize>,
    of: PhantomData<T>,
}

impl<T: Plain> Mapped<T> {
    pub fn new(file: Arc<Mmap>, bytes: Range<usize>) -> Result<Self> {
        cast_slice::<T>(&file[bytes.clone()])?;
        Ok(Mapped {
            file,
            bytes,
            of: PhantomData,
        })
    }

    pub fn values(&self) -> &[T] {
        cast_slice(&self.file[self.bytes.clone()]).expect("checked in Mapped::new")
    }

    /// The whole file, and where in it the values start.
    pub fn location(&self) -> (&Arc<Mmap>, usize) {
        (&self.file, self.bytes.start)
    }
}

/// A row-major weight matrix. Cloning it does not copy the weights.
#[derive(Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    weights: Weights,
}

#[derive(Clone)]
pub enum Weights {
    Bf16(Mapped<Bf16>),
    Affine(Affine),
}

/// 4-bit weights. Each run of `group` weights in a row shares a scale and a
/// bias, and a weight is `code * scale + bias` for a code from 0 to 15.
///
/// This is the layout that MLX uses, so either engine can read the other's
/// files. Each byte holds two codes, the first in its low half.
#[derive(Clone)]
pub struct Affine {
    pub codes: Mapped<u8>,
    pub scales: Halves,
    pub biases: Halves,
    pub group: usize,
}

/// 16-bit floats of either kind. MLX writes whichever the model was in.
#[derive(Clone)]
pub enum Halves {
    F16(Mapped<F16>),
    Bf16(Mapped<Bf16>),
}

impl Halves {
    fn len(&self) -> usize {
        match self {
            Halves::F16(values) => values.values().len(),
            Halves::Bf16(values) => values.values().len(),
        }
    }

    pub fn get(&self, i: usize) -> f32 {
        match self {
            Halves::F16(values) => values.values()[i].to_f32(),
            Halves::Bf16(values) => values.values()[i].to_f32(),
        }
    }
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, weights: Weights) -> Result<Self> {
        let values = rows * cols;
        let fits = match &weights {
            Weights::Bf16(weights) => weights.values().len() == values,
            Weights::Affine(affine) => {
                affine.group.is_multiple_of(2)
                    && cols.is_multiple_of(affine.group)
                    && affine.codes.values().len() == values / 2
                    && affine.scales.len() == values / affine.group
                    && affine.biases.len() == values / affine.group
            }
        };
        if !fits {
            bail!("the data does not form a {rows}x{cols} matrix");
        }
        Ok(Matrix {
            rows,
            cols,
            weights,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Writes one row as f32.
    pub fn read_row(&self, row: usize, out: &mut [f32]) {
        let cols = self.cols;
        match &self.weights {
            Weights::Bf16(weights) => {
                for (out, w) in out.iter_mut().zip(&weights.values()[row * cols..][..cols]) {
                    *out = w.to_f32();
                }
            }
            Weights::Affine(affine) => affine.read_row(row, out),
        }
    }
}

impl Affine {
    fn read_row(&self, row: usize, out: &mut [f32]) {
        let cols = out.len();
        let codes = &self.codes.values()[row * cols / 2..][..cols / 2];
        let first_group = row * cols / self.group;
        for (i, (out, codes)) in out
            .chunks_exact_mut(self.group)
            .zip(codes.chunks_exact(self.group / 2))
            .enumerate()
        {
            let scale = self.scales.get(first_group + i);
            let bias = self.biases.get(first_group + i);
            for (out, codes) in out.as_chunks_mut::<2>().0.iter_mut().zip(codes) {
                *out = [codes & 15, codes >> 4].map(|code| code as f32 * scale + bias);
            }
        }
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
    fn f16_round_trips_every_finite_value() {
        for bits in (0..=u16::MAX).filter(|bits| bits & 0x7c00 != 0x7c00) {
            assert_eq!(F16::from_f32(F16(bits).to_f32()), F16(bits), "{bits:#x}");
        }
        assert_eq!(F16(0x3c00).to_f32(), 1.0);
        assert_eq!(F16(0xc000).to_f32(), -2.0);
        assert_eq!(F16(0x0001).to_f32(), 2f32.powi(-24));
    }

    #[test]
    fn f16_rounds_to_nearest_even() {
        let step = 2f32.powi(-10);
        for (value, expected) in [
            (1.0 + 0.5 * step, 1.0),
            (1.0 + 0.51 * step, 1.0 + step),
            (1.0 + 1.5 * step, 1.0 + 2.0 * step),
            (2.0 - 0.1 * step, 2.0),
            (0.5 * 2f32.powi(-24), 0.0),
            (1e6, 65504.0),
            (-1e6, -65504.0),
        ] {
            assert_eq!(F16::from_f32(value).to_f32(), expected, "{value}");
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
