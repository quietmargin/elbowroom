//! Qwen4: its weights, its layers on the card and on the host, and its image encoder.

pub mod attn;
pub mod chat;
pub mod engram;
pub mod exact;
pub mod ffn;
pub mod forward;
pub mod gdn;
pub mod gpu_attn;
pub mod gpu_engram;
pub mod gpu_ffn;
pub mod gpu_gdn;
pub mod gpu_hc;
pub mod gpu_vision;
pub mod hc;
pub mod host;
pub mod model;
pub mod reply;
pub mod vision;
