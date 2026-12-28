//! CPU kernels. Batches are row-major with one row per token.
//!
//! A result never depends on how many tokens are processed together or on how
//! work is split between threads, down to the last bit. That is what makes
//! output with the KV cache on and off exactly equal, and it holds because
//! every sum is accumulated in one fixed order: see [`dot`].

use rayon::prelude::*;

use crate::backend::DeltaWeights;
use crate::simd::{LANES, Lanes};
use crate::tensor::{Bf16, F16, Matrix};

/// Tokens multiplied by the same matrix row at once, so that each weight is loaded
/// once for all of them. Their running sums fill half of the 32 NEON registers.
const TOKENS_PER_BLOCK: usize = 4;

/// Work is handed to threads in pieces of about this many values. Small enough
/// for fast and slow cores to finish together, large enough to hide the cost
/// of handing it over.
const VALUES_PER_TASK: usize = 64 * 1024;

pub trait Widen: Copy {
    fn widen(self) -> f32;
}

impl Widen for f32 {
    #[inline(always)]
    fn widen(self) -> f32 {
        self
    }
}

impl Widen for Bf16 {
    #[inline(always)]
    fn widen(self) -> f32 {
        self.to_f32()
    }
}

impl Widen for F16 {
    #[inline(always)]
    fn widen(self) -> f32 {
        self.to_f32()
    }
}

impl Widen for i8 {
    #[inline(always)]
    fn widen(self) -> f32 {
        self as f32
    }
}

/// What a cached key or value is made of. A row holds one head's `dim` numbers,
/// which have to be multiplied by the row's scale, and then whatever encodes that
/// scale.
pub trait Stored: Widen + Default + Sync {
    fn row_len(dim: usize) -> usize;
    fn write(row: &mut [Self], values: &[f32]);
    fn scale(row: &[Self], dim: usize) -> f32;
}

impl Stored for f32 {
    fn row_len(dim: usize) -> usize {
        dim
    }

    fn write(row: &mut [Self], values: &[f32]) {
        row.copy_from_slice(values);
    }

    #[inline(always)]
    fn scale(_row: &[Self], _dim: usize) -> f32 {
        1.0
    }
}

impl Stored for F16 {
    fn row_len(dim: usize) -> usize {
        dim
    }

    fn write(row: &mut [Self], values: &[f32]) {
        for (to, value) in row.iter_mut().zip(values) {
            *to = F16::from_f32(*value);
        }
    }

    #[inline(always)]
    fn scale(_row: &[Self], _dim: usize) -> f32 {
        1.0
    }
}

/// Whole numbers from -127 to 127, then the four bytes of the scale.
impl Stored for i8 {
    fn row_len(dim: usize) -> usize {
        dim + size_of::<f32>()
    }

    fn write(row: &mut [Self], values: &[f32]) {
        let (codes, scale_bytes) = row.split_at_mut(values.len());
        let largest = values.iter().fold(0.0, |max: f32, x| max.max(x.abs()));
        let scale = largest / 127.0;
        for (code, value) in codes.iter_mut().zip(values) {
            // A row of zeros divides by zero, and the cast turns NaN into 0.
            *code = (value / scale).round_ties_even() as i8;
        }
        scale_bytes.copy_from_slice(&scale.to_le_bytes().map(|byte| byte as i8));
    }

    #[inline(always)]
    fn scale(row: &[Self], dim: usize) -> f32 {
        f32::from_le_bytes(std::array::from_fn(|i| row[dim + i] as u8))
    }
}

/// `a * b + c`. Fused only where the target has the instruction, because
/// `f32::mul_add` is a slow library call everywhere else.
#[inline(always)]
fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Dot products of `a` with each of `bs`.
///
/// Element `i` always goes to lane `i % LANES` and the lanes are always added
/// in the same order, so the result is the same for every `N`.
#[inline(always)]
fn dot<A: Widen, B: Widen, const N: usize>(a: &[A], bs: [&[B]; N]) -> [f32; N] {
    let (a_chunks, a_rest) = a.as_chunks::<LANES>();
    let bs = bs.map(|b| {
        assert_eq!(a.len(), b.len());
        let (chunks, rest) = b.as_chunks::<LANES>();
        (&chunks[..a_chunks.len()], rest)
    });

    let mut sums = [Lanes::new([0.0; LANES]); N];
    for (i, a) in a_chunks.iter().enumerate() {
        let a = Lanes::new(a.map(A::widen));
        for n in 0..N {
            let b = Lanes::new(bs[n].0[i].map(B::widen));
            sums[n] = a.mul_add(b, sums[n]);
        }
    }
    let mut sums = sums.map(Lanes::to_array);
    for n in 0..N {
        for ((sum, a), b) in sums[n].iter_mut().zip(a_rest).zip(bs[n].1) {
            *sum = mul_add(a.widen(), b.widen(), *sum);
        }
    }
    sums.map(sum_lanes)
}

#[inline(always)]
fn sum_lanes(mut lanes: [f32; LANES]) -> f32 {
    let mut width = LANES / 2;
    while width > 0 {
        for i in 0..width {
            lanes[i] += lanes[i + width];
        }
        width /= 2;
    }
    lanes[0]
}

/// Dot products of `a` with the start of every row of `rows`, which are `row_len`
/// long.
#[inline(always)]
fn dot_rows<A: Widen, B: Widen>(a: &[A], rows: &[B], row_len: usize, out: &mut [f32]) {
    let dim = a.len();
    let (outs, rest) = out.as_chunks_mut::<TOKENS_PER_BLOCK>();
    let (blocks, rest_rows) = rows.split_at(outs.len() * TOKENS_PER_BLOCK * row_len);
    for (out, block) in outs
        .iter_mut()
        .zip(blocks.chunks_exact(TOKENS_PER_BLOCK * row_len))
    {
        *out = dot(a, std::array::from_fn(|i| &block[i * row_len..][..dim]));
    }
    for (out, row) in rest.iter_mut().zip(rest_rows.chunks_exact(row_len)) {
        [*out] = dot(a, [&row[..dim]]);
    }
}

/// `out = x * weights^T` for each token row of `x`.
pub fn linear(weights: &Matrix, x: &[f32], out: &mut [f32]) {
    let (rows, cols) = (weights.rows(), weights.cols());
    let tokens = x.len() / cols;
    assert_eq!(x.len(), tokens * cols);
    assert_eq!(out.len(), tokens * rows);
    let rows_per_task = VALUES_PER_TASK.div_ceil(cols);

    // One output row per matrix row, so that threads write separate memory.
    let multiply = |out: &mut [f32]| {
        out.par_chunks_mut(rows_per_task * tokens)
            .enumerate()
            .for_each_init(
                || vec![0.0; cols],
                |row, (task, out)| {
                    let first_row = task * rows_per_task;
                    for (i, out) in out.chunks_exact_mut(tokens).enumerate() {
                        weights.read_row(first_row + i, row);
                        dot_rows(row, x, cols, out);
                    }
                },
            );
    };
    if tokens == 1 {
        multiply(out);
    } else {
        let mut transposed = vec![0.0; out.len()];
        multiply(&mut transposed);
        transpose(&transposed, tokens, out);
    }
}

/// Transposes `from`, which has rows of `cols` values.
fn transpose(from: &[f32], cols: usize, to: &mut [f32]) {
    // Reading a few columns at a time uses more of each cache line.
    const BLOCK: usize = 8;
    let rows = from.len() / cols;
    to.par_chunks_mut(BLOCK * rows)
        .enumerate()
        .for_each(|(block, to)| {
            for (row, from) in from.chunks_exact(cols).enumerate() {
                for (to, value) in to.chunks_exact_mut(rows).zip(&from[block * BLOCK..]) {
                    to[row] = *value;
                }
            }
        });
}

/// Scales each row of `x` to a root mean square of 1, then by `weight`.
pub fn rms_norm(x: &mut [f32], weight: &[f32], eps: f32) {
    let dim = weight.len();
    x.par_chunks_mut(dim)
        .with_min_len(VALUES_PER_TASK / dim)
        .for_each(|row| {
            let [sum] = dot(row, [row]);
            let scale = 1.0 / (sum / dim as f32 + eps).sqrt();
            for (x, w) in row.iter_mut().zip(weight) {
                *x = *x * scale * w;
            }
        });
}

/// `gate = silu(gate) * up`
pub fn silu_gate(gate: &mut [f32], up: &[f32]) {
    const CHUNK: usize = 1024;
    gate.par_chunks_mut(CHUNK)
        .zip(up.par_chunks(CHUNK))
        .for_each(|(gate, up)| {
            for (g, u) in gate.iter_mut().zip(up) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }
        });
}

pub fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}

/// Rotary position embeddings for a run of consecutive positions: one row per
/// position with a cosine and a sine for every pair of values in a head.
///
/// Works in f32 throughout, as the reference does. Rounding matters here: an
/// angle is a position times a frequency, so a different rounding of the
/// frequency grows with the position.
pub fn rotation(theta: f32, head_dim: usize, first_position: usize, positions: usize) -> Vec<f32> {
    let frequencies: Vec<f32> = (0..head_dim / 2)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    (first_position..first_position + positions)
        .flat_map(|position| frequencies.iter().map(move |f| position as f32 * f))
        .flat_map(|angle| [angle.cos(), angle.sin()])
        .collect()
}

/// Rotates the first `rotary_dim` values of every head of `x` by its token's row of
/// [`rotation`].
pub fn rotate(x: &mut [f32], rotation: &[f32], rotary_dim: usize, head_dim: usize) {
    let tokens = rotation.len() / rotary_dim;
    let rows = x.chunks_exact_mut(x.len() / tokens);
    for (row, angles) in rows.zip(rotation.chunks_exact(rotary_dim)) {
        for head in row.chunks_exact_mut(head_dim) {
            let (a, b) = head[..rotary_dim].split_at_mut(rotary_dim / 2);
            for ((a, b), [cos, sin]) in a.iter_mut().zip(b).zip(angles.as_chunks::<2>().0) {
                (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
            }
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x = x * sigmoid(gate)`
pub fn sigmoid_gate(x: &mut [f32], gate: &[f32]) {
    for (x, gate) in x.iter_mut().zip(gate) {
        *x *= sigmoid(*gate);
    }
}

/// `ln(1 + exp(x))`, without overflow.
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// The first step of [`crate::backend::Backend::delta_rule`]: blends every number of
/// `x` with the same number of the tokens before it, then applies SiLU. `history`
/// holds the tokens before the first and is moved on to the last.
pub fn convolve(x: &[f32], weights: &DeltaWeights, history: &mut [f32]) -> Vec<f32> {
    let (cols, window) = (weights.shape.mixed(), weights.shape.window);
    let all = [&*history, x].concat();
    let mut out = vec![0.0; x.len()];
    out.par_chunks_exact_mut(cols)
        .zip(all.par_windows(window * cols).step_by(cols))
        .for_each(|(out, tokens)| {
            let kernels = weights.convolution.chunks_exact(window);
            for (i, (out, kernel)) in out.iter_mut().zip(kernels).enumerate() {
                let column = tokens[i..].iter().step_by(cols);
                let sum: f32 = column.zip(kernel).map(|(x, w)| x * w).sum();
                *out = sum * sigmoid(sum);
            }
        });
    history.copy_from_slice(&all[x.len()..]);
    out
}

/// The rest of [`crate::backend::Backend::delta_rule`]. `mixed` comes from
/// [`convolve`], and `memory` is `[value_head][key_dim][value_dim]`.
pub fn delta_rule(
    mut mixed: Vec<f32>,
    write: &[f32],
    decay: &[f32],
    weights: &DeltaWeights,
    memory: &mut [f32],
) -> Vec<f32> {
    const EPS: f32 = 1e-6;
    let shape = weights.shape;
    let (key_dim, value_dim) = (shape.key_dim, shape.value_dim);
    let keys = shape.key_heads * key_dim;
    // Queries are also divided by the square root of their length.
    let query_scale = 1.0 / (key_dim as f32).sqrt();
    mixed.par_chunks_exact_mut(shape.mixed()).for_each(|token| {
        for (i, head) in token[..2 * keys].chunks_exact_mut(key_dim).enumerate() {
            let [sum] = dot(head, [head]);
            let scale = if i < shape.key_heads {
                query_scale
            } else {
                1.0
            };
            let scale = scale / (sum + EPS).sqrt();
            head.iter_mut().for_each(|x| *x *= scale);
        }
    });

    // One output row per head and token, so that threads write separate memory.
    let tokens = mixed.len() / shape.mixed();
    let mut by_head = vec![0.0; tokens * shape.values()];
    by_head
        .par_chunks_exact_mut(tokens * value_dim)
        .zip(memory.par_chunks_exact_mut(key_dim * value_dim))
        .enumerate()
        .for_each(|(head, (out, memory))| {
            let key_start = head / (shape.value_heads / shape.key_heads) * key_dim;
            let mut change = vec![0.0; value_dim];
            for (t, out) in out.chunks_exact_mut(value_dim).enumerate() {
                let token = &mixed[t * shape.mixed()..][..shape.mixed()];
                let query = &token[key_start..][..key_dim];
                let key = &token[keys + key_start..][..key_dim];
                let value = &token[2 * keys + head * value_dim..][..value_dim];
                let i = t * shape.value_heads + head;
                let beta = sigmoid(write[i]);
                let forget = softplus(decay[i] + weights.decay_bias[head]);
                let keep = (-weights.decay_rate[head] * forget).exp();

                change.fill(0.0);
                for (row, k) in memory.chunks_exact_mut(value_dim).zip(key) {
                    for (m, sum) in row.iter_mut().zip(&mut change) {
                        *m *= keep;
                        *sum += *m * k;
                    }
                }
                for (change, v) in change.iter_mut().zip(value) {
                    *change = (v - *change) * beta;
                }
                let rows = memory.chunks_exact_mut(value_dim);
                for ((row, k), q) in rows.zip(key).zip(query) {
                    for ((m, change), out) in row.iter_mut().zip(&change).zip(&mut *out) {
                        *m += k * change;
                        *out += *m * q;
                    }
                }
            }
        });

    let mut out = vec![0.0; by_head.len()];
    for (head, rows) in by_head.chunks_exact(tokens * value_dim).enumerate() {
        for (t, row) in rows.chunks_exact(value_dim).enumerate() {
            let start = (t * shape.value_heads + head) * value_dim;
            out[start..][..value_dim].copy_from_slice(row);
        }
    }
    out
}

/// Keys and values that attention reads, laid out as `[kv_head][position][row]`
/// with room for `capacity` positions. [`Stored`] describes a row.
pub struct KeysValues<'a, T> {
    pub keys: &'a [T],
    pub values: &'a [T],
    pub kv_heads: usize,
    pub capacity: usize,
}

/// Every head's first `filled` rows of keys or values from a cache as plain numbers,
/// `[kv_head][position][head_dim]`.
pub fn unpack<T: Stored>(rows: &[T], capacity: usize, filled: usize, head_dim: usize) -> Vec<f32> {
    let row_len = T::row_len(head_dim);
    let mut out = Vec::with_capacity(rows.len() / row_len / capacity * filled * head_dim);
    for head in rows.chunks_exact(capacity * row_len) {
        for row in head[..filled * row_len].chunks_exact(row_len) {
            let scale = T::scale(row, head_dim);
            out.extend(row[..head_dim].iter().map(|x| x.widen() * scale));
        }
    }
    out
}

/// Causal grouped-query attention.
///
/// `queries` and `out` are `[token][head][head_dim]`, and the first token is at
/// `first_position`. Each token sees itself and every earlier position.
pub fn attention<T: Stored>(
    queries: &[f32],
    cached: &KeysValues<T>,
    first_position: usize,
    heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let heads_per_kv = heads / cached.kv_heads;
    let row_len = T::row_len(head_dim);
    let last_position = first_position + queries.len() / (heads * head_dim);

    out.par_chunks_exact_mut(head_dim)
        .zip(queries.par_chunks_exact(head_dim))
        .enumerate()
        .for_each_init(
            || vec![0.0; last_position],
            |scores, (i, (out, query))| {
                let (token, head) = (i / heads, i % heads);
                let start = head / heads_per_kv * cached.capacity * row_len;
                let visible = first_position + token + 1;
                let keys = &cached.keys[start..][..visible * row_len];
                let values = &cached.values[start..][..visible * row_len];
                let scores = &mut scores[..visible];

                dot_rows(query, keys, row_len, scores);
                for (score, key) in scores.iter_mut().zip(keys.chunks_exact(row_len)) {
                    *score *= scale * T::scale(key, head_dim);
                }
                softmax(scores);
                out.fill(0.0);
                for (score, value) in scores.iter().zip(values.chunks_exact(row_len)) {
                    let weight = score * T::scale(value, head_dim);
                    for (out, value) in out.iter_mut().zip(value) {
                        *out = mul_add(weight, value.widen(), *out);
                    }
                }
            },
        );
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for x in x.iter_mut() {
        *x = (*x - max).exp();
    }
    let mut lanes = [0.0; LANES];
    for chunk in x.chunks(LANES) {
        for (lane, x) in lanes.iter_mut().zip(chunk) {
            *lane += x;
        }
    }
    let scale = 1.0 / sum_lanes(lanes);
    for x in x.iter_mut() {
        *x *= scale;
    }
}

/// Index of the largest value; the first one if several are equal.
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, value) in x.iter().enumerate() {
        if *value > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Repeatable values in about -1..1.
    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tolerance,
                "at {i}: {a} is not close to {e}"
            );
        }
    }

    #[test]
    fn dot_matches_a_plain_sum_for_every_length() {
        for len in 0..70 {
            let (a, b) = (noise(len, 1), noise(len, 2));
            let expected: f64 = a.iter().zip(&b).map(|(a, b)| *a as f64 * *b as f64).sum();
            let [actual] = dot(&a, [&b]);
            assert!((actual as f64 - expected).abs() < 1e-5, "length {len}");
        }
    }

    #[test]
    fn dot_does_not_depend_on_the_block_size() {
        for len in [1, 15, 16, 17, 128, 1000] {
            let a = noise(len, 1);
            let rows = noise(7 * len, 2);
            let mut together = vec![0.0; 7];
            dot_rows(&a, &rows, len, &mut together);
            for (row, together) in rows.chunks(len).zip(together) {
                assert_eq!(dot(&a, [row]), [together]);
            }
        }
    }

    #[test]
    fn transpose_swaps_rows_and_columns() {
        for (rows, cols) in [(1, 5), (3, 8), (5, 19)] {
            let from = noise(rows * cols, 3);
            let mut to = vec![0.0; from.len()];
            transpose(&from, cols, &mut to);
            for row in 0..rows {
                for col in 0..cols {
                    assert_eq!(to[col * rows + row], from[row * cols + col]);
                }
            }
        }
    }

    #[test]
    fn rms_norm_scales_to_unit_size() {
        let mut x = vec![3.0, -3.0, 3.0, -3.0, 0.0, 0.0, 0.0, 0.0];
        rms_norm(&mut x, &[1.0, 2.0, 1.0, 1.0], 1e-6);
        assert_close(&x, &[1.0, -2.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0], 1e-6);
    }

    #[test]
    fn softmax_survives_large_scores() {
        let mut x = vec![1000.0, 1000.0, -1000.0];
        softmax(&mut x);
        assert_close(&x, &[0.5, 0.5, 0.0], 1e-7);
    }

    #[test]
    fn silu_handles_extremes() {
        let mut gate = vec![0.0, 1.0, -200.0, 200.0];
        silu_gate(&mut gate, &[2.0, 2.0, 2.0, 2.0]);
        assert_close(&gate, &[0.0, 1.462_117_2, 0.0, 400.0], 1e-6);
    }

    #[test]
    fn rotation_starts_at_the_given_position() {
        let dim = 8;
        let original = noise(5 * dim, 4);
        let mut all = original.clone();
        rotate(&mut all, &rotation(1e4, dim, 0, 5), dim, dim);
        assert_eq!(all[..dim], original[..dim], "position 0 is not rotated");

        let mut later = original[3 * dim..].to_vec();
        rotate(&mut later, &rotation(1e4, dim, 3, 2), dim, dim);
        assert_eq!(later, all[3 * dim..]);
    }

    #[test]
    fn bytes_are_within_half_a_step() {
        let mut values = noise(24, 8);
        values[5] = -3.0;
        for factor in [1.0, 1e-20, 1e20] {
            let values: Vec<f32> = values.iter().map(|v| v * factor).collect();
            let mut row = vec![0i8; i8::row_len(values.len())];
            i8::write(&mut row, &values);
            let scale = i8::scale(&row, values.len());
            assert_eq!(row[5], -127, "the largest value uses the whole range");
            let read: Vec<f32> = row.iter().map(|code| *code as f32 * scale).collect();
            assert_close(&read[..values.len()], &values, 0.501 * 3.0 / 127.0 * factor);
        }
    }

    #[test]
    fn a_row_of_zeros_stays_zero_in_bytes() {
        let mut row = vec![1i8; i8::row_len(8)];
        i8::write(&mut row, &[0.0; 8]);
        assert_eq!(row, [0; 12]);
    }

    #[test]
    fn attention_ignores_positions_that_are_not_visible() {
        let (heads, kv_heads, dim, capacity) = (4, 2, 8, 6);
        let queries = noise(2 * heads * dim, 5);
        let mut keys = noise(kv_heads * capacity * dim, 6);
        let mut values = noise(kv_heads * capacity * dim, 7);
        let run = |keys: &[f32], values: &[f32]| {
            let cached = KeysValues {
                keys,
                values,
                kv_heads,
                capacity,
            };
            let mut out = vec![0.0; queries.len()];
            attention(&queries, &cached, 2, heads, dim, &mut out);
            out
        };
        let before = run(&keys, &values);

        // Tokens at positions 2 and 3: the first must not see position 3, and
        // neither may see 4 or 5.
        for head in 0..kv_heads {
            for position in 3..capacity {
                let start = (head * capacity + position) * dim;
                keys[start..][..dim].fill(9.0);
                values[start..][..dim].fill(9.0);
            }
        }
        let after = run(&keys, &values);
        let (first, second) = (..heads * dim, heads * dim..);
        assert_eq!(before[first], after[first]);
        assert_ne!(before[second.clone()], after[second]);
    }

    #[test]
    fn argmax_takes_the_first_of_equal_values() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
    }
}
