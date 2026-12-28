//! Ember runs open language models on devices with little memory.
//!
//! The library exists so that the command-line tool and the tests share code.
//! Its interface is not designed yet and will change without notice.

pub mod backend;
pub mod bench;
pub mod cache;
pub mod config;
pub mod cpu;
mod delta_net;
pub mod error;
pub mod memory;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod model;
pub mod ops;
pub mod perplexity;
pub mod quantise;
pub mod safetensors;
pub mod session;
mod simd;
pub mod tensor;
pub mod tokenizer;
pub mod verify;
