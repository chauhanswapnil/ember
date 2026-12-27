//! Sixteen f32 lanes that are certain to stay in vector registers.
//!
//! The compiler can vectorise plain loops over arrays, but whether it does so
//! well changes with the code around them, by up to a factor of ten. The one
//! loop that takes most of the engine's time should not depend on that.

pub const LANES: usize = 16;

#[derive(Clone, Copy)]
pub struct Lanes(imp::Vectors);

impl Lanes {
    #[inline(always)]
    pub fn new(values: [f32; LANES]) -> Self {
        Lanes(imp::load(&values))
    }

    /// `self * b + c`
    #[inline(always)]
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        Lanes(imp::mul_add(self.0, b.0, c.0))
    }

    #[inline(always)]
    pub fn to_array(self) -> [f32; LANES] {
        imp::store(self.0)
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use std::arch::aarch64::{float32x4_t, vfmaq_f32};
    use std::array::from_fn;
    use std::mem::transmute;

    pub type Vectors = [float32x4_t; 4];

    #[inline(always)]
    pub fn load(values: &[f32; 16]) -> Vectors {
        // SAFETY: both are 64 bytes, and any bits are valid in either.
        unsafe { transmute::<[f32; 16], Vectors>(*values) }
    }

    #[inline(always)]
    pub fn store(vectors: Vectors) -> [f32; 16] {
        // SAFETY: as in `load`.
        unsafe { transmute::<Vectors, [f32; 16]>(vectors) }
    }

    #[inline(always)]
    pub fn mul_add(a: Vectors, b: Vectors, c: Vectors) -> Vectors {
        // SAFETY: every aarch64 target that Ember supports has NEON.
        from_fn(|i| unsafe { vfmaq_f32(c[i], a[i], b[i]) })
    }
}

/// For development on other machines, when built with
/// `RUSTFLAGS="-C target-cpu=native"`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
mod imp {
    use std::arch::x86_64::{__m256, _mm256_fmadd_ps};
    use std::array::from_fn;
    use std::mem::transmute;

    pub type Vectors = [__m256; 2];

    #[inline(always)]
    pub fn load(values: &[f32; 16]) -> Vectors {
        // SAFETY: both are 64 bytes, and any bits are valid in either.
        unsafe { transmute::<[f32; 16], Vectors>(*values) }
    }

    #[inline(always)]
    pub fn store(vectors: Vectors) -> [f32; 16] {
        // SAFETY: as in `load`.
        unsafe { transmute::<Vectors, [f32; 16]>(vectors) }
    }

    #[inline(always)]
    pub fn mul_add(a: Vectors, b: Vectors, c: Vectors) -> Vectors {
        // SAFETY: this module is only compiled where the features are enabled.
        from_fn(|i| unsafe { _mm256_fmadd_ps(a[i], b[i], c[i]) })
    }
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )
)))]
mod imp {
    pub type Vectors = [f32; 16];

    #[inline(always)]
    pub fn load(values: &[f32; 16]) -> Vectors {
        *values
    }

    #[inline(always)]
    pub fn store(vectors: Vectors) -> [f32; 16] {
        vectors
    }

    #[inline(always)]
    pub fn mul_add(a: Vectors, b: Vectors, c: Vectors) -> Vectors {
        std::array::from_fn(|i| a[i] * b[i] + c[i])
    }
}
