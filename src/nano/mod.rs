//! Mistral 5 Nano (`nemochonk`): its weights, its pass in 64-bit arithmetic, and what of it runs on the card so far.

pub mod chat;
pub mod columns;
pub mod exact;
pub mod forward;
pub mod gpu_attention;
pub mod gpu_draft;
pub mod gpu_ffn;
pub mod gpu_gdp;
pub mod gpu_streams;
pub mod gpu_vision;
pub mod model;
pub mod reply;
pub mod vision;
