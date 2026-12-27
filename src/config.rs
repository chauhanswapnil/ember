//! Reads the parts of a Hugging Face `config.json` that Ember needs.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::backend::DeltaShape;
use crate::error::{Error, Result, bail};
use crate::tokenizer::Tokenizer;

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub max_positions: usize,
    pub norm_eps: f32,
    pub rope_theta: f32,
    /// How many values of a head are rotated by its position: the first ones.
    pub rotary_dim: usize,
    pub tied_embeddings: bool,
    /// Weights per scale and bias if the checkpoint is 4-bit.
    pub quantised_group: Option<usize>,
    /// What Qwen3.5 has and Qwen3 does not.
    pub hybrid: Option<Hybrid>,
}

/// Qwen3.5 replaces attention in most layers with a recurrent state of fixed size,
/// and gates the output of the attention that is left.
#[derive(Clone, Debug)]
pub struct Hybrid {
    /// For every layer, whether it is recurrent.
    pub recurrent: Vec<bool>,
    pub shape: DeltaShape,
}

impl Config {
    pub fn is_recurrent(&self, layer: usize) -> bool {
        self.hybrid.as_ref().is_some_and(|h| h.recurrent[layer])
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|e| Error::in_file(path, e))?;
        Self::parse(&text).map_err(|e| Error::in_file(path, e))
    }

    /// Fails on any setting that would change the maths and that Ember does
    /// not implement, because ignoring one gives wrong output silently.
    fn parse(text: &str) -> Result<Self> {
        let file: Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("not valid JSON: {e}")))?;
        // Models that also read images keep the settings of the language model apart.
        let json = match &file["text_config"] {
            Value::Null => &file,
            settings => settings,
        };

        let expect = |key: &str, supported: Value| {
            let value = &json[key];
            if *value != supported {
                bail!("{key} is {value}, but Ember only supports {supported}");
            }
            Ok(())
        };
        expect("hidden_act", "silu".into())?;
        expect("attention_bias", false.into())?;
        let layers = size(json, "num_hidden_layers")?;
        let head_dim = size(json, "head_dim")?;
        let mut rotary_dim = head_dim;
        let hybrid = match json["model_type"].as_str() {
            Some("qwen3") => {
                expect("use_sliding_window", false.into())?;
                None
            }
            Some("qwen3_5_text") => {
                // Written by some versions of Transformers only.
                if json["attn_output_gate"] == false {
                    bail!("attn_output_gate is false, which is not supported");
                }
                let share = &json["rope_parameters"]["partial_rotary_factor"];
                let share = float(share, "partial_rotary_factor")?;
                rotary_dim = (head_dim as f32 * share) as usize;
                Some(Hybrid::parse(json, layers)?)
            }
            _ => bail!(
                "model_type is {}, but Ember only supports qwen3 and qwen3_5_text",
                json["model_type"]
            ),
        };

        let config = Config {
            vocab_size: size(json, "vocab_size")?,
            hidden_size: size(json, "hidden_size")?,
            intermediate_size: size(json, "intermediate_size")?,
            layers,
            heads: size(json, "num_attention_heads")?,
            kv_heads: size(json, "num_key_value_heads")?,
            head_dim,
            max_positions: size(json, "max_position_embeddings")?,
            norm_eps: float(&json["rms_norm_eps"], "rms_norm_eps")?,
            rope_theta: rope_theta(json)?,
            rotary_dim,
            tied_embeddings: match &json["tie_word_embeddings"] {
                Value::Bool(tied) => *tied,
                other => bail!("tie_word_embeddings is {other}, expected true or false"),
            },
            quantised_group: quantised_group(&file["quantization"])?,
            hybrid,
        };
        if !config.heads.is_multiple_of(config.kv_heads) {
            bail!(
                "{} attention heads cannot share {} key-value heads evenly",
                config.heads,
                config.kv_heads
            );
        }
        if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            bail!("rotary embeddings need an even size, not {rotary_dim} of {head_dim}");
        }
        Ok(config)
    }
}

impl Hybrid {
    fn parse(json: &Value, layers: usize) -> Result<Self> {
        let kinds = json["layer_types"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        let recurrent = kinds.iter().map(|kind| match kind.as_str() {
            Some("linear_attention") => Ok(true),
            Some("full_attention") => Ok(false),
            _ => bail!("layer_types has {kind}, which is not supported"),
        });
        let recurrent: Vec<bool> = recurrent.collect::<Result<_>>()?;
        if recurrent.len() != layers {
            bail!("layer_types has {} of {layers} layers", recurrent.len());
        }
        let shape = DeltaShape {
            key_heads: size(json, "linear_num_key_heads")?,
            key_dim: size(json, "linear_key_head_dim")?,
            value_heads: size(json, "linear_num_value_heads")?,
            value_dim: size(json, "linear_value_head_dim")?,
            window: size(json, "linear_conv_kernel_dim")?,
        };
        if !shape.value_heads.is_multiple_of(shape.key_heads) {
            bail!(
                "{} value heads cannot share {} key heads evenly",
                shape.value_heads,
                shape.key_heads
            );
        }
        Ok(Hybrid { recurrent, shape })
    }
}

/// The tokens that end a reply, from `generation_config.json`. Qwen3.5 comes without
/// that file. Its `config.json` has the one that ends a text, and
/// `tokenizer_config.json` names the one that ends a message.
pub fn stop_tokens(directory: &Path, tokenizer: &Tokenizer) -> Result<Vec<u32>> {
    let read = |file: &str| -> Result<Value> {
        let path = directory.join(file);
        let text = fs::read_to_string(&path).map_err(|e| Error::in_file(&path, e))?;
        serde_json::from_str(&text).map_err(|e| Error::in_file(&path, e))
    };
    let path = directory.join("generation_config.json");
    if !path.exists() {
        let name = &read("tokenizer_config.json")?["eos_token"];
        let ends_message = name.as_str().and_then(|name| tokenizer.special_token(name));
        let ends_text = &read("config.json")?["text_config"]["eos_token_id"];
        let ends_text = ends_text.as_u64().and_then(|id| u32::try_from(id).ok());
        return match (ends_message, ends_text) {
            (Some(message), Some(text)) => Ok(vec![message, text]),
            _ => Err(Error::in_file(
                &path,
                "missing, and no other file says how replies end",
            )),
        };
    }
    let json = read("generation_config.json")?;
    let ids = match &json["eos_token_id"] {
        Value::Array(ids) => ids.as_slice(),
        id => std::slice::from_ref(id),
    };
    ids.iter()
        .map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()))
        .collect::<Option<_>>()
        .ok_or_else(|| Error::in_file(&path, "eos_token_id is not a token id or a list of them"))
}

/// Transformers 5 moved `rope_theta` into `rope_parameters`; published Qwen3
/// checkpoints use the older layout. Neither may ask for scaled positions.
fn rope_theta(json: &Value) -> Result<f32> {
    let rope = &json["rope_parameters"];
    if rope.is_null() {
        if !json["rope_scaling"].is_null() {
            bail!(
                "rope_scaling is {}, which is not supported",
                json["rope_scaling"]
            );
        }
        return float(&json["rope_theta"], "rope_theta");
    }
    if rope["rope_type"] != "default" {
        bail!("rope_type is {}, which is not supported", rope["rope_type"]);
    }
    float(&rope["rope_theta"], "rope_theta")
}

/// MLX's description of how weights are quantised. It may also list layers that
/// are treated differently, which Ember does not support.
fn quantised_group(json: &Value) -> Result<Option<usize>> {
    let Value::Object(fields) = json else {
        return Ok(None);
    };
    for (key, value) in fields {
        let supported = match key.as_str() {
            "bits" => value == 4,
            "mode" => value == "affine",
            "group_size" => true,
            _ => false,
        };
        if !supported {
            bail!("quantization has {key} {value}, which is not supported");
        }
    }
    if json["bits"].is_null() {
        bail!("quantization does not say how many bits");
    }
    let group = size(json, "group_size")?;
    Ok(Some(group))
}

fn size(json: &Value, key: &str) -> Result<usize> {
    match json[key].as_u64().and_then(|v| usize::try_from(v).ok()) {
        Some(value) if value > 0 => Ok(value),
        _ => bail!("{key} is {}, expected a positive integer", json[key]),
    }
}

fn float(value: &Value, key: &str) -> Result<f32> {
    match value.as_f64() {
        Some(value) if value > 0.0 => Ok(value as f32),
        _ => bail!("{key} is {value}, expected a positive number"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &str = r#"{
        "model_type": "qwen3", "hidden_act": "silu", "attention_bias": false,
        "use_sliding_window": false, "vocab_size": 151936, "hidden_size": 1024,
        "intermediate_size": 3072, "num_hidden_layers": 28, "num_attention_heads": 16,
        "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960,
        "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000,
        "tie_word_embeddings": true
    }"#;

    #[test]
    fn reads_both_rope_layouts() {
        assert_eq!(Config::parse(VALID).unwrap().rope_theta, 1e6);
        let newer = VALID.replace(
            r#""rope_scaling": null, "rope_theta": 1000000"#,
            r#""rope_parameters": {"rope_type": "default", "rope_theta": 5000}"#,
        );
        assert_eq!(Config::parse(&newer).unwrap().rope_theta, 5e3);
    }

    #[test]
    fn rejects_unsupported_settings() {
        for (from, to) in [
            (r#""qwen3""#, r#""llama""#),
            (r#""silu""#, r#""gelu""#),
            (r#""attention_bias": false"#, r#""attention_bias": true"#),
            (
                r#""use_sliding_window": false"#,
                r#""use_sliding_window": true"#,
            ),
            (
                r#""rope_scaling": null"#,
                r#""rope_scaling": {"rope_type": "yarn"}"#,
            ),
            (r#""num_key_value_heads": 8"#, r#""num_key_value_heads": 5"#),
            (r#""num_key_value_heads": 8"#, r#""num_key_value_heads": 0"#),
            (r#""head_dim": 128"#, r#""head_dim": 127"#),
            (r#""rms_norm_eps": 1e-06"#, r#""rms_norm_eps": null"#),
        ] {
            let text = VALID.replace(from, to);
            assert_ne!(text, VALID);
            assert!(Config::parse(&text).is_err(), "accepted {to}");
        }
    }
}
