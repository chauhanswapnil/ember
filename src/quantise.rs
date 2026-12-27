//! Turns a bf16 checkpoint into a 4-bit one, in the layout that MLX uses.
//!
//! Every matrix is quantised, embeddings included. Each group of 32 weights gets
//! the scale and bias that minimise its squared error, where the error of a
//! weight counts in proportion to the mean square of the input it multiplies.
//! Those means are measured by running the model on a calibration text.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::backend::Precision;
use crate::error::{Error, Result, bail};
use crate::model::{Input, Logits, Model};
use crate::safetensors::SafeTensors;
use crate::tensor::{F16, Matrix};

const GROUP: usize = 32;
const LARGEST_CODE: f32 = 15.0;

/// Tokens per calibration run, each from an empty cache.
const WINDOW: usize = 1024;

/// Reads the checkpoint in `from` and writes a quantised one to `to`, which must
/// not exist yet.
pub fn quantise(from: &Path, to: &Path, calibration: &[u32]) -> Result<()> {
    let model = Model::load(from)?;
    if model.config().quantised_group.is_some() {
        bail!("{} is already quantised", from.display());
    }
    if calibration.is_empty() {
        bail!("the calibration text is empty");
    }
    let importance = Importance::measure(&model, calibration)?;

    let mut tensors = Vec::new();
    for (name, matrix, input) in model.matrices() {
        if !matrix.cols().is_multiple_of(GROUP) {
            bail!(
                "{name} has {} columns, not a multiple of {GROUP}",
                matrix.cols()
            );
        }
        tensors.extend(quantise_matrix(&name, matrix, importance.of(input)));
    }
    let checkpoint = SafeTensors::open(&from.join("model.safetensors"))?;
    for (name, shape) in model.vectors() {
        let values = checkpoint.floats(&name, &shape)?;
        // The logarithm of a rate: rounding it would change the rate by more.
        tensors.push(match name.ends_with(".A_log") {
            true => Tensor::full(name, shape, &values),
            false => Tensor::half(name, shape, &values),
        });
    }

    let write = |result: std::io::Result<()>| result.map_err(|e| Error::in_file(to, e));
    write(fs::create_dir(to))?;
    write(write_safetensors(&to.join("model.safetensors"), &tensors))?;
    for file in [
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
    ] {
        if from.join(file).exists() {
            write(fs::copy(from.join(file), to.join(file)).map(drop))?;
        }
    }
    let config = from.join("config.json");
    let text = fs::read_to_string(&config).map_err(|e| Error::in_file(&config, e))?;
    let mut config: Value = serde_json::from_str(&text).map_err(|e| Error::in_file(&config, e))?;
    config["quantization"] = json!({"group_size": GROUP, "bits": 4});
    write(fs::write(to.join("config.json"), format!("{config:#}\n")))
}

/// The mean square of every column of every matrix input, up to a common factor.
struct Importance(Vec<(Input, Vec<f32>)>);

impl Importance {
    fn measure(model: &Model, tokens: &[u32]) -> Result<Self> {
        let mut sums: Vec<(Input, Vec<f32>)> = Vec::new();
        let mut cache = model.new_cache(WINDOW, Precision::Full)?;
        for window in tokens.chunks(WINDOW) {
            cache.truncate(model.backend(), 0)?;
            model.forward_observed(window, &mut cache, Logits::All, &mut |input, cols, x| {
                let index = match sums.iter().position(|(i, _)| *i == input) {
                    Some(index) => index,
                    None => {
                        sums.push((input, vec![0.0; cols]));
                        sums.len() - 1
                    }
                };
                for row in x.chunks_exact(cols) {
                    for (sum, x) in sums[index].1.iter_mut().zip(row) {
                        *sum += x * x;
                    }
                }
            })?;
        }
        Ok(Importance(sums))
    }

    fn of(&self, input: Input) -> &[f32] {
        let found = self.0.iter().find(|(i, _)| *i == input);
        &found.expect("a forward pass uses every matrix").1
    }
}

struct Tensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Tensor {
    fn half(name: String, shape: Vec<usize>, values: &[f32]) -> Self {
        let bytes = values
            .iter()
            .flat_map(|v| F16::from_f32(*v).to_bits().to_le_bytes())
            .collect();
        Tensor {
            name,
            dtype: "F16",
            shape,
            bytes,
        }
    }

    fn full(name: String, shape: Vec<usize>, values: &[f32]) -> Self {
        Tensor {
            name,
            dtype: "F32",
            shape,
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }
}

fn quantise_matrix(name: &str, matrix: &Matrix, importance: &[f32]) -> [Tensor; 3] {
    let (rows, cols) = (matrix.rows(), matrix.cols());
    let groups = cols / GROUP;
    let mut codes = vec![0u8; rows * cols / 2];
    let mut scales = vec![0.0; rows * groups];
    let mut biases = vec![0.0; rows * groups];
    codes
        .par_chunks_exact_mut(cols / 2)
        .zip(scales.par_chunks_exact_mut(groups))
        .zip(biases.par_chunks_exact_mut(groups))
        .enumerate()
        .for_each_init(
            || vec![0.0; cols],
            |weights, (row, ((codes, scales), biases))| {
                matrix.read_row(row, weights);
                let groups = weights
                    .as_chunks::<GROUP>()
                    .0
                    .iter()
                    .zip(importance.as_chunks::<GROUP>().0);
                for (i, (weights, importance)) in groups.enumerate() {
                    let fit = Fit::best(weights, importance);
                    scales[i] = fit.scale;
                    biases[i] = fit.bias;
                    let pairs = fit.codes(weights);
                    for (byte, pair) in codes[i * GROUP / 2..]
                        .iter_mut()
                        .zip(pairs.as_chunks::<2>().0)
                    {
                        *byte = pair[0] as u8 | (pair[1] as u8) << 4;
                    }
                }
            },
        );
    [
        Tensor {
            name: format!("{name}.weight"),
            dtype: "U32",
            shape: vec![rows, cols / 8],
            bytes: codes,
        },
        Tensor::half(format!("{name}.scales"), vec![rows, groups], &scales),
        Tensor::half(format!("{name}.biases"), vec![rows, groups], &biases),
    ]
}

/// A scale and bias for one group.
#[derive(Clone, Copy)]
struct Fit {
    scale: f32,
    bias: f32,
}

impl Fit {
    /// Tries several ranges of values to cover. Covering less than the full
    /// range clips the outliers but gives every other weight a finer step.
    fn best(weights: &[f32; GROUP], importance: &[f32; GROUP]) -> Self {
        let low = weights.iter().copied().fold(f32::INFINITY, f32::min);
        let high = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let (middle, range) = ((low + high) / 2.0, high - low);
        let mut best = (f32::INFINITY, Fit::rounded(0.0, middle));
        for share in [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05] {
            let scale = range * share / LARGEST_CODE;
            let mut fit = Fit::rounded(scale, middle - scale * LARGEST_CODE / 2.0);
            for _ in 0..4 {
                let error = fit.error(weights, importance);
                if error < best.0 {
                    best = (error, fit);
                }
                match fit.refined(weights, importance) {
                    Some(refined) => fit = refined,
                    None => break,
                }
            }
        }
        best.1
    }

    /// Rounded as they will be stored, so that errors are judged on what the
    /// engine will compute.
    fn rounded(scale: f32, bias: f32) -> Self {
        Fit {
            scale: F16::from_f32(scale).to_f32(),
            bias: F16::from_f32(bias).to_f32(),
        }
    }

    fn codes(&self, weights: &[f32; GROUP]) -> [f32; GROUP] {
        if self.scale == 0.0 {
            return [0.0; GROUP];
        }
        weights.map(|w| {
            ((w - self.bias) / self.scale)
                .round_ties_even()
                .clamp(0.0, LARGEST_CODE)
        })
    }

    fn error(&self, weights: &[f32; GROUP], importance: &[f32; GROUP]) -> f32 {
        let codes = self.codes(weights);
        let errors = codes.iter().zip(weights).zip(importance);
        errors
            .map(|((code, w), i)| (code * self.scale + self.bias - w).powi(2) * i)
            .sum()
    }

    /// The best scale and bias for the current codes: a weighted linear
    /// regression of weights on codes.
    fn refined(&self, weights: &[f32; GROUP], importance: &[f32; GROUP]) -> Option<Self> {
        let codes = self.codes(weights);
        let total: f32 = importance.iter().sum();
        let mean = |values: &[f32; GROUP]| {
            let sum: f32 = values.iter().zip(importance).map(|(v, i)| v * i).sum();
            sum / total
        };
        let (mean_code, mean_weight) = (mean(&codes), mean(weights));
        let (mut covariance, mut variance) = (0.0, 0.0);
        for ((code, w), i) in codes.iter().zip(weights).zip(importance) {
            covariance += i * (code - mean_code) * (w - mean_weight);
            variance += i * (code - mean_code).powi(2);
        }
        let scale = covariance / variance;
        (scale.is_finite() && scale > 0.0)
            .then(|| Fit::rounded(scale, mean_weight - scale * mean_code))
    }
}

fn write_safetensors(path: &Path, tensors: &[Tensor]) -> std::io::Result<()> {
    let mut header = Map::new();
    header.insert("__metadata__".into(), json!({"format": "mlx"}));
    let mut offset = 0;
    for tensor in tensors {
        let end = offset + tensor.bytes.len();
        header.insert(
            tensor.name.clone(),
            json!({"dtype": tensor.dtype, "shape": tensor.shape, "data_offsets": [offset, end]}),
        );
        offset = end;
    }
    let mut header = Value::Object(header).to_string();
    // Pad so that the data starts at a multiple of 8 bytes.
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    for tensor in tensors {
        out.write_all(&tensor.bytes)?;
    }
    out.flush()
}
