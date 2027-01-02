//! Compares the engine's math with a reference dump, and the engine with itself.
//! In `layers` every piece gets its input from the dump, so an error in one piece does not hide the next.

mod image;
mod layers;
mod nano;
mod nano_attention;
mod nano_draft;
mod nano_draft_pass;
mod nano_ffn;
mod nano_gdp;
mod nano_image;
mod nano_pass;
mod nano_save;
mod parts;
mod passes;
mod session;

pub use image::{check_image, check_image_attn, check_image_engram, check_nano_vision, check_nano_vision_gpu, check_vision, check_vision_gpu, encode_image};
pub use layers::{check_attn, check_engram, check_ffn, check_gdn, check_hc, check_pick};
pub use nano::{bench_nano_streams, check_nano_parts};
pub use nano_attention::bench_nano_attention;
pub use nano_draft::probe_nano_draft;
pub use nano_draft_pass::check_nano_draft;
pub use nano_ffn::bench_nano_ffn;
pub use nano_gdp::bench_nano_gdp;
pub use nano_image::check_nano_image;
pub use nano_pass::check_nano_pass;
pub use nano_save::check_nano_save;
pub use parts::check_parts;
pub use passes::{check_exact, check_forward};
pub use session::{check_ondemand, check_repeat};

use std::path::Path;

/// Relative RMS error of `got` against `want`, kept as the worst one seen.
#[derive(Default, Clone, Copy)]
struct Worst(f32);

/// Pieces compared, and how many of them were off by more than float rounding.
static PIECES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

static COARSE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

const FINE: f64 = 1e-5;

impl Worst {
    fn add(&mut self, got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        let err: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        let rel = (err / norm.max(1e-30)).sqrt();
        PIECES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        COARSE.fetch_add((rel > FINE) as u32, std::sync::atomic::Ordering::Relaxed);
        self.0 = self.0.max(rel as f32);
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |m| m.0)
}

/// The tokens of a --steps dump, one per step.
fn step_tokens(dir: &Path, n: usize) -> Result<Vec<u32>, String> {
    let tokens: Vec<u32> = std::fs::read_to_string(dir.join("tokens.txt"))
        .map_err(|e| format!("tokens.txt: {e}"))?
        .split_whitespace()
        .map(|t| t.parse().map_err(|_| "bad tokens.txt".to_string()))
        .collect::<Result<_, _>>()?;
    if tokens.len() != n {
        return Err("tokens.txt does not match the number of steps".into());
    }
    Ok(tokens)
}

fn softmax64(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v)) as f64;
    let e: Vec<f64> = logits.iter().map(|v| (*v as f64 - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}
