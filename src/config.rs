//! Reads the parts of a Hugging Face `config.json` that Ember needs.

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::error::{Error, Result, bail};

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
    pub tied_embeddings: bool,
    /// Weights per scale and bias if the checkpoint is 4-bit.
    pub quantised_group: Option<usize>,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|e| Error::in_file(path, e))?;
        Self::parse(&text).map_err(|e| Error::in_file(path, e))
    }

    /// Fails on any setting that would change the maths and that Ember does
    /// not implement, because ignoring one gives wrong output silently.
    fn parse(text: &str) -> Result<Self> {
        let json: Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("not valid JSON: {e}")))?;

        let expect = |key: &str, supported: Value| {
            let value = &json[key];
            if *value != supported {
                bail!("{key} is {value}, but Ember only supports {supported}");
            }
            Ok(())
        };
        expect("model_type", "qwen3".into())?;
        expect("hidden_act", "silu".into())?;
        expect("attention_bias", false.into())?;
        expect("use_sliding_window", false.into())?;

        let config = Config {
            vocab_size: size(&json, "vocab_size")?,
            hidden_size: size(&json, "hidden_size")?,
            intermediate_size: size(&json, "intermediate_size")?,
            layers: size(&json, "num_hidden_layers")?,
            heads: size(&json, "num_attention_heads")?,
            kv_heads: size(&json, "num_key_value_heads")?,
            head_dim: size(&json, "head_dim")?,
            max_positions: size(&json, "max_position_embeddings")?,
            norm_eps: float(&json["rms_norm_eps"], "rms_norm_eps")?,
            rope_theta: rope_theta(&json)?,
            tied_embeddings: match &json["tie_word_embeddings"] {
                Value::Bool(tied) => *tied,
                other => bail!("tie_word_embeddings is {other}, expected true or false"),
            },
            quantised_group: quantised_group(&json["quantization"])?,
        };
        if !config.heads.is_multiple_of(config.kv_heads) {
            bail!(
                "{} attention heads cannot share {} key-value heads evenly",
                config.heads,
                config.kv_heads
            );
        }
        if !config.head_dim.is_multiple_of(2) {
            bail!(
                "head_dim is {}, but rotary embeddings need an even size",
                config.head_dim
            );
        }
        Ok(config)
    }
}

/// The tokens that end a reply, from `generation_config.json`.
pub fn stop_tokens(path: &Path) -> Result<Vec<u32>> {
    let text = fs::read_to_string(path).map_err(|e| Error::in_file(path, e))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| Error::in_file(path, e))?;
    let ids = match &json["eos_token_id"] {
        Value::Array(ids) => ids.as_slice(),
        id => std::slice::from_ref(id),
    };
    ids.iter()
        .map(|id| id.as_u64().and_then(|id| u32::try_from(id).ok()))
        .collect::<Option<_>>()
        .ok_or_else(|| Error::in_file(path, "eos_token_id is not a token id or a list of them"))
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
