//! Ember runs open language models on devices with little memory.
//!
//! The library exists so that the command-line tool and the tests share code.
//! Its interface is not designed yet and will change without notice.

pub mod bench;
pub mod cache;
pub mod config;
pub mod error;
pub mod memory;
pub mod model;
pub mod ops;
pub mod safetensors;
pub mod tensor;
pub mod tokenizer;
pub mod verify;
