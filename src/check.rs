//! Compares the engine's math with a reference dump, one piece at a time.
//! Every piece gets its input from the dump, so an error in one piece does not hide the next.

use crate::attn::{self, AttnState};
use crate::engram::{self, EngramState};
use crate::ffn;
use crate::forward::{Forward, GpuForward, HostForward};
use crate::gdn::{self, GdnState};
use crate::gguf::Gguf;
use crate::gpu_attn::{AttnKernels, GpuAttn};
use crate::gpu_engram::{EngramKernels, GpuEngram};
use crate::gpu_ffn::{FfnKernels, GpuFfn};
use crate::gpu_gdn::{GdnKernels, GpuGdn};
use crate::gpu_hc::GpuHc;
use crate::hc::{self, HcMix};
use crate::hip::Gpu;
use crate::model::{HcWeights, Model};
use crate::quant::matvec_q8_0;
use crate::refdump::Dump;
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

/// Where the checked math runs.
enum Backend<'a> {
    /// the weights of the mixer used last
    Host(&'a Model<'a>, Option<(String, HcWeights<'a>)>),
    Gpu(GpuHc<'a>),
}

impl<'a> Backend<'a> {
    /// The embedding of a token, once per stream.
    fn embd(&mut self, token: u32) -> Result<Vec<f32>, String> {
        match self {
            Backend::Host(m, _) => {
                let mut row = vec![0f32; m.hp.n_embd];
                m.tok_embd()?.dequant_row(token as usize, &mut row);
                Ok(row.repeat(m.hp.hc))
            }
            Backend::Gpu(g) => g.embd(token),
        }
    }

    fn mix(&mut self, prefix: &str, res: &[f32]) -> Result<HcMix, String> {
        match self {
            Backend::Host(m, cache) => {
                if cache.as_ref().is_none_or(|c| c.0 != prefix) {
                    *cache = Some((prefix.to_string(), m.hc(prefix)?));
                }
                Ok(hc::mix(&m.hp, &cache.as_ref().unwrap().1, res))
            }
            Backend::Gpu(g) => g.mix(prefix, res),
        }
    }

    fn combine(&mut self, res: &[f32], block_out: &[f32], inject: &[f32]) -> Result<Vec<f32>, String> {
        match self {
            Backend::Host(m, _) => {
                let mut out = res.to_vec();
                hc::combine(&m.hp, &mut out, block_out, inject);
                Ok(out)
            }
            Backend::Gpu(g) => g.combine(res, block_out, inject),
        }
    }

    fn logits(&mut self, x: &[f32]) -> Result<Vec<f32>, String> {
        match self {
            Backend::Host(m, _) => {
                let mut y = vec![0f32; m.hp.n_vocab];
                matvec_q8_0(&m.output()?, x, &mut y);
                Ok(y)
            }
            Backend::Gpu(g) => g.logits(x),
        }
    }
}

/// Embedding, every hyper-connection mix and combine, the output head and the logits, on the host or the GPU.
pub fn check_hc(model_path: &str, dump_dir: &str, on_gpu: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let d = Dump::open(Path::new(dump_dir))?;
    let mut be = if on_gpu { Backend::Gpu(GpuHc::new(&m)?) } else { Backend::Host(&m, None) };
    let hp = &m.hp;
    let (n, wide) = (hp.n_embd, hp.n_embd * hp.hc);
    let nt = d.tokens.len();
    let mut all = Worst::default();

    // embedding lookup, and the residual's start as hc copies of it
    let want_embd = d.load("model.input_embed.bin", n)?;
    let want_init = d.load("hc_init.bin", wide)?;
    let mut w_embd = Worst::default();
    for (t, &tok) in d.tokens.iter().enumerate() {
        let got = be.embd(tok)?;
        w_embd.add(&got[..n], want_embd.col(t));
        w_embd.add(&got, want_init.col(t));
    }
    println!("embedding, {nt} tokens: {:.1e}", w_embd.0);
    all.0 = all.0.max(w_embd.0);

    println!("layer  attn: norm    mixed   combine   ffn: norm    mixed   combine   (worst relative RMS error over the tokens)");
    for il in 0..hp.n_layer {
        let res_in = if il == 0 { want_init.data.clone() } else { d.load(&format!("l_last-{}.bin", il - 1), wide)?.data };
        let mixer_file = [format!("linear_attn_out-{il}.bin"), format!("attn_output-{il}.bin")];
        let mixer_out = d.load(if d.has(&mixer_file[0]) { &mixer_file[0] } else { &mixer_file[1] }, n)?;
        let comb = d.load(&format!("hc_combine-{il}.bin"), wide)?;
        // the last layer keeps only the tokens that need an output
        let first = nt - comb.cols;

        let mut w = [Worst::default(); 6];
        // layer 1 adds the engram embedding to the residual before its first mix; that is not built yet
        let attn_side = il != 1;
        if attn_side {
            let prefix = format!("blk.{il}.hc_attn");
            let want_norm = d.load(&format!("hc_norm-{il}.bin"), wide)?;
            let want_mixed = d.load(&format!("hc_mixed-{il}.bin"), n)?;
            for t in 0..nt {
                let res = &res_in[t * wide..(t + 1) * wide];
                let mix = be.mix(&prefix, res)?;
                w[0].add(&mix.xn, want_norm.col(t));
                w[1].add(&mix.mixed, want_mixed.col(t));
                if t >= first {
                    w[2].add(&be.combine(res, mixer_out.col(t), &mix.inject)?, comb.col(t - first));
                }
            }
        }

        let prefix = format!("blk.{il}.hc_ffn");
        let want_norm = d.load(&format!("hc_norm-{il}#2.bin"), wide)?;
        let want_mixed = d.load(&format!("hc_mixed-{il}#2.bin"), n)?;
        let ffn_out = d.load(&format!("ffn_out-{il}.bin"), n)?;
        let last = d.load(&format!("l_last-{il}.bin"), wide)?;
        for j in 0..comb.cols {
            let mix = be.mix(&prefix, comb.col(j))?;
            w[3].add(&mix.xn, want_norm.col(j));
            w[4].add(&mix.mixed, want_mixed.col(j));
            w[5].add(&be.combine(comb.col(j), ffn_out.col(j), &mix.inject)?, last.col(j));
        }

        let cell = |x: &Worst, on: bool| if on { format!("{:8.1e}", x.0) } else { " skipped".to_string() };
        println!(
            "{il:5}       {} {} {}        {} {} {}",
            cell(&w[0], attn_side),
            cell(&w[1], attn_side),
            cell(&w[2], attn_side),
            cell(&w[3], true),
            cell(&w[4], true),
            cell(&w[5], true)
        );
        w.iter().for_each(|x| all.0 = all.0.max(x.0));
    }

    // the head's mixer is the output norm; then the vocabulary projection
    let last = d.load(&format!("l_last-{}.bin", hp.n_layer - 1), wide)?;
    let mix = be.mix("output_hc", last.col(last.cols - 1))?;
    let mut w_head = [Worst::default(); 3];
    w_head[0].add(&mix.xn, d.load("hc_norm.bin", wide)?.col(0));
    w_head[1].add(&mix.mixed, d.load("result_norm.bin", n)?.col(0));
    let logits = be.logits(&mix.mixed)?;
    let want_logits = d.logits()?;
    w_head[2].add(&logits, &want_logits);
    println!("head: norm {:.1e}, mixed {:.1e}, logits {:.1e}", w_head[0].0, w_head[1].0, w_head[2].0);
    println!("top token: engine {}, llama.cpp {}", argmax(&logits), argmax(&want_logits));
    w_head.iter().for_each(|x| all.0 = all.0.max(x.0));

    let load = |c: &std::sync::atomic::AtomicU32| c.load(std::sync::atomic::Ordering::Relaxed);
    println!("worst relative error: {:.1e}; {} of {} pieces above {FINE:.0e}", all.0, load(&COARSE), load(&PIECES));
    // An activation that lands on the other side of an int8 rounding step moves a piece by 1e-4 to 1e-2.
    // A wrong formula or a wrong weight moves it by far more.
    if all.0 > 2e-2 || argmax(&logits) != argmax(&want_logits) {
        return Err("check-hc FAILED".into());
    }
    Ok(())
}

/// Every delta-net layer over the tokens of a --steps dump. The layer input comes from the dump;
/// the convolution history and the state matrices are the engine's own, carried from token to token.
pub fn check_gdn(model_path: &str, dump_dir: &str, on_gpu: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let steps = Dump::open_steps(Path::new(dump_dir))?;
    let hp = &m.hp;
    let (channels, inner) = (hp.gdn_channels(), hp.gdn_inner());
    let mut all = Worst::default();
    let gpu = if on_gpu { Some(Gpu::new()?) } else { None };
    let kernels = gpu.as_ref().map(|g| GdnKernels::new(g, &m)).transpose()?;

    println!("{} tokens, one decode each", steps.len());
    println!("layer    qkv+z    conv  history    attn    state    gated     out   (worst relative RMS error over the tokens)");
    for il in (0..hp.n_layer).filter(|&il| hp.recurrent[il]) {
        let w = m.gdn(il)?;
        let mut st = GdnState::new(hp);
        let mut dev = gpu.as_ref().map(|g| GpuGdn::new(g, &m, il)).transpose()?;
        let mut worst = [Worst::default(); 7];
        for d in &steps {
            let file = |name: &str| format!("{name}-{il}.bin");
            let x = d.load(&file("hc_mixed"), hp.n_embd)?;
            // the engram layer has a convolution history of its own under the same name, dumped first
            let hist = d.load(&file("conv_state_at"), st.conv.len()).ok().filter(|h| h.cols == 1);
            let hist = hist.map_or_else(|| d.load(&format!("conv_state_at-{il}#2.bin"), st.conv.len()), Ok)?;
            worst[2].add(&st.conv, &hist.data);
            let out = match (&gpu, &kernels, &mut dev) {
                (Some(g), Some(k), Some(dev)) => {
                    let out = dev.step(g, k, &m, x.col(0))?;
                    // the device's history before this token was checked through st a token ago; fetch the new one
                    (st.conv, st.s) = dev.state(g)?;
                    out
                }
                _ => gdn::step(hp, &w, &mut st, x.col(0)),
            };
            worst[0].add(&out.qkvz, &d.load(&file("linear_attn_qkvz"), channels + inner)?.data);
            worst[1].add(&out.conv_silu, &d.load(&file("conv_output_silu"), channels)?.data);
            worst[3].add(&out.attn, &d.load(&file("attn_output"), inner)?.data);
            worst[4].add(&st.s, &d.load(&file("new_state"), st.s.len())?.data);
            worst[5].add(&out.gated, &d.load(&file("final_output"), inner)?.data);
            worst[6].add(&out.out, &d.load(&file("linear_attn_out"), hp.n_embd)?.data);
        }
        let cells: Vec<String> = worst.iter().map(|x| format!("{:8.1e}", x.0)).collect();
        println!("{il:5} {}", cells.join(" "));
        worst.iter().for_each(|x| all.0 = all.0.max(x.0));
    }
    let load = |c: &std::sync::atomic::AtomicU32| c.load(std::sync::atomic::Ordering::Relaxed);
    println!("worst relative error: {:.1e}; {} of {} pieces above {FINE:.0e}", all.0, load(&COARSE), load(&PIECES));
    if all.0 > 2e-2 {
        return Err("check-gdn FAILED".into());
    }
    Ok(())
}

/// The feed-forward part of every layer over the tokens of a --steps dump: router, the 8 chosen experts,
/// the shared expert. The layer input comes from the dump.
pub fn check_ffn(model_path: &str, dump_dir: &str, on_gpu: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let steps = Dump::open_steps(Path::new(dump_dir))?;
    let hp = &m.hp;
    let (n, ff, k) = (hp.n_embd, hp.n_ff, hp.n_expert_used);
    let mut all = Worst::default();
    let mut wrong_experts = 0;
    let gpu = if on_gpu { Some(Gpu::new()?) } else { None };
    let kernels = gpu.as_ref().map(|g| FfnKernels::new(g, &m)).transpose()?;

    println!("{} tokens, one decode each", steps.len());
    println!("layer   router  weights   hidden     down  moe out   shared      out   experts   (worst relative RMS error over the tokens)");
    for il in 0..hp.n_layer {
        let w = m.ffn(il)?;
        // room for the experts of every token of the dump, so nothing is dropped during a layer
        let mut dev = gpu.as_ref().map(|g| GpuFfn::new(g, &m, il, (steps.len() * k).min(hp.n_expert))).transpose()?;
        let mut worst = [Worst::default(); 7];
        let mut same = 0;
        for d in &steps {
            let file = |name: &str| format!("{name}-{il}.bin");
            let x = d.load(&format!("hc_mixed-{il}#2.bin"), n)?;
            let out = match (&gpu, &kernels, &mut dev) {
                (Some(g), Some(kn), Some(dev)) => dev.step(g, kn, &m, x.col(0))?,
                _ => ffn::step(hp, &w, x.col(0)),
            };
            worst[0].add(&out.logits, &d.load(&file("ffn_moe_logits"), hp.n_expert)?.data);
            let want: Vec<u32> = d.load_i32(&file("ffn_moe_topk"))?.iter().map(|&e| e as u32).collect();
            if out.experts != want {
                // a different choice makes every later piece of this token incomparable
                continue;
            }
            same += 1;
            worst[1].add(&out.weights, &d.load(&file("ffn_moe_weights_norm"), k)?.data);
            worst[2].add(&out.hidden, &d.load(&file("ffn_moe_swiglu"), k * ff)?.data);
            worst[3].add(&out.down, &d.load(&file("ffn_moe_down"), k * n)?.data);
            worst[4].add(&out.moe_out, &d.load(&file("ffn_moe_out"), n)?.data);
            worst[5].add(&out.shexp, &d.load(&file("ffn_shexp"), n)?.data);
            worst[6].add(&out.out, &d.load(&file("ffn_out"), n)?.data);
        }
        let cells: Vec<String> = worst.iter().map(|x| format!("{:8.1e}", x.0)).collect();
        println!("{il:5} {}   {same:2}/{}", cells.join(" "), steps.len());
        worst.iter().for_each(|x| all.0 = all.0.max(x.0));
        wrong_experts += steps.len() - same;
    }
    let load = |c: &std::sync::atomic::AtomicU32| c.load(std::sync::atomic::Ordering::Relaxed);
    println!("worst relative error: {:.1e}; {} of {} pieces above {FINE:.0e}", all.0, load(&COARSE), load(&PIECES));
    println!("tokens with a different expert choice or order: {wrong_experts}");
    if all.0 > 2e-2 || wrong_experts > 0 {
        return Err("check-ffn FAILED".into());
    }
    Ok(())
}

/// Every sparse attention layer over the tokens of a --steps dump. The layer input comes from the dump;
/// keys, values and indexer keys of the earlier tokens are the engine's own.
pub fn check_attn(model_path: &str, dump_dir: &str, on_gpu: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let steps = Dump::open_steps(Path::new(dump_dir))?;
    let hp = &m.hp;
    let (d, di) = (hp.head_dim, hp.idx_dim);
    let mut all = Worst::default();
    let mut wrong_cells = 0;
    let gpu = if on_gpu { Some(Gpu::new()?) } else { None };
    let kernels = gpu.as_ref().map(|g| AttnKernels::new(g, &m)).transpose()?;

    println!("{} tokens, one decode each", steps.len());
    println!("layer      qkv    q rot    k rot  idx key   pooled    idx q    score  pregate      out   cells   (worst relative RMS error over the tokens)");
    for il in (0..hp.n_layer).filter(|&il| !hp.recurrent[il]) {
        let w = m.attn(il)?;
        let mut st = AttnState::new(hp, il);
        let mut dev = gpu.as_ref().map(|g| GpuAttn::new(g, &m, il, steps.len(), steps.len())).transpose()?;
        let mut worst = [Worst::default(); 9];
        let mut same = 0;
        for dmp in &steps {
            let file = |name: &str| format!("{name}-{il}.bin");
            let x = dmp.load(&file("hc_mixed"), hp.n_embd)?;
            let pos = st.n;
            let out = match (&gpu, &kernels, &mut dev) {
                (Some(g), Some(kn), Some(dev)) => {
                    st.n += 1;
                    dev.step(g, kn, &m, x.col(0))?
                }
                _ => attn::step(hp, &w, &mut st, x.col(0)),
            };

            worst[0].add(&out.q_full, &dmp.load(&file("Qcur_full"), out.q_full.len())?.data);
            worst[0].add(&out.k_proj, &dmp.load(&file("Kcur"), out.k_proj.len())?.data);
            worst[0].add(&out.v, &dmp.load(&file("Vcur"), out.v.len())?.data);
            worst[1].add(&out.q, &dmp.load(&file("Qcur"), d)?.data);
            worst[2].add(&out.k, &dmp.load(&format!("Kcur-{il}#2.bin"), d)?.data);
            worst[3].add(&out.idx_k_raw, &dmp.load(&file("indexer_k_raw"), di)?.data);
            if let Some(pooled) = &out.pool_new {
                worst[4].add(pooled, &dmp.load(&file("indexer_pool_k_new"), di)?.data);
            }
            worst[5].add(&out.idx_q, &dmp.load(&file("indexer_q"), di)?.data);
            // the dump pads the blocks to a fixed count; the padding scores -inf
            let scores = dmp.load(&file("indexer_score"), 1)?.data;
            if scores[out.scores.len()..].iter().any(|s| *s != f32::NEG_INFINITY) {
                return Err(format!("layer {il}, position {pos}: llama.cpp sees more than {} blocks", out.scores.len()));
            }
            if !out.scores.is_empty() {
                worst[6].add(&out.scores, &scores[..out.scores.len()]);
            }
            let mask = dmp.load_f16(&file("indexer_sel"))?;
            let want: Vec<u32> = (0..mask.len() as u32).filter(|c| mask[*c as usize] == 0.0).collect();
            same += (out.cells == want) as usize;
            worst[7].add(&out.pregate, &dmp.load(&file("attn_pregate"), out.pregate.len())?.data);
            worst[8].add(&out.out, &dmp.load(&file("attn_output"), hp.n_embd)?.data);
        }
        let cells: Vec<String> = worst.iter().map(|x| format!("{:8.1e}", x.0)).collect();
        println!("{il:5} {}   {same:2}/{}", cells.join(" "), steps.len());
        worst.iter().for_each(|x| all.0 = all.0.max(x.0));
        wrong_cells += steps.len() - same;
    }
    let load = |c: &std::sync::atomic::AtomicU32| c.load(std::sync::atomic::Ordering::Relaxed);
    println!("worst relative error: {:.1e}; {} of {} pieces above {FINE:.0e}", all.0, load(&COARSE), load(&PIECES));
    println!("tokens that read a different set of cells: {wrong_cells}");
    if all.0 > 2e-2 || wrong_cells > 0 {
        return Err("check-attn FAILED".into());
    }
    Ok(())
}

/// The engram lookup over the tokens of a --steps dump. The residual streams come from the dump;
/// the token window and the convolution history are the engine's own.
pub fn check_engram(model_path: &str, dump_dir: &str, on_gpu: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let dir = Path::new(dump_dir);
    let steps = Dump::open_steps(dir)?;
    let tokens = step_tokens(dir, steps.len())?;
    let hp = &m.hp;
    let il = hp.ple_layer;
    let (n, wide, keep) = (hp.n_embd, hp.hc * hp.n_embd, EngramState::hist_len(hp));
    let w = m.engram()?;
    let mut st = EngramState::new(hp);
    let mut all = Worst::default();
    let gpu = if on_gpu { Some(Gpu::new()?) } else { None };
    let kernels = gpu.as_ref().map(EngramKernels::new).transpose()?;
    let mut dev = gpu.as_ref().map(|g| GpuEngram::new(g, &m)).transpose()?;

    println!("{} tokens, one decode each; engram at layer {il}", steps.len());
    println!("token   table rows    gate    gated  history    conv   (relative RMS error)");
    for (d, &token) in steps.iter().zip(&tokens) {
        let res = d.load(&format!("l_last-{}.bin", il - 1), n)?;
        // the dump stores the history with the time axis first, as the engine does
        let hist = d.load(&format!("conv_state_at-{il}.bin"), keep)?;
        let mut worst = [Worst::default(); 5];
        let out = match (&gpu, &kernels, &mut dev) {
            (Some(g), Some(kn), Some(dev)) => {
                worst[3].add(&dev.hist(g)?, &hist.data);
                dev.step(g, kn, &m, token, &res.data)?
            }
            _ => {
                worst[3].add(&st.hist, &hist.data);
                engram::step(hp, &w, &mut st, token, &res.data)
            }
        };
        // the new streams are the sum of three compared pieces
        let sum: Vec<f32> = res.data.iter().zip(&out.gated).zip(&out.conv_out).map(|((r, g), c)| r + (g + c)).collect();
        let mut off = Worst::default();
        off.add(&out.res, &sum);
        if off.0 > 1e-6 || out.rows.len() * hp.ple_dim != n {
            return Err("check-engram FAILED: the new streams are not the sum of their parts".into());
        }
        worst[0].add(&out.emb, &d.load("ple_embd.bin", n)?.data);
        worst[1].add(&out.gate, &d.load(&format!("ple_gate-{il}.bin"), 1)?.data);
        worst[2].add(&out.gated, &d.load(&format!("ple_gated_value-{il}.bin"), wide)?.data);
        worst[4].add(&out.conv_out, &d.load(&format!("ple_conv_out-{il}.bin"), wide)?.data);
        let cells: Vec<String> = worst.iter().map(|x| format!("{:8.1e}", x.0)).collect();
        println!("{token:6} {}", cells.join(" ").replacen(' ', "     ", 1));
        worst.iter().for_each(|x| all.0 = all.0.max(x.0));
    }
    let load = |c: &std::sync::atomic::AtomicU32| c.load(std::sync::atomic::Ordering::Relaxed);
    println!("worst relative error: {:.1e}; {} of {} pieces above {FINE:.0e}", all.0, load(&COARSE), load(&PIECES));
    if all.0 > 2e-2 {
        return Err("check-engram FAILED".into());
    }
    Ok(())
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

/// The whole forward pass over the tokens of a --steps dump. Nothing comes from the dump but the tokens:
/// every layer reads what the engine's own layers before it wrote.
pub fn check_forward(model_path: &str, dump_dir: &str, on_gpu: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let dir = Path::new(dump_dir);
    let steps = Dump::open_steps(dir)?;
    let tokens = step_tokens(dir, steps.len())?;
    let hp = &m.hp;
    let wide = hp.hc * hp.n_embd;
    let mut fwd: Box<dyn Forward + '_> = if on_gpu {
        let mut f = GpuForward::new(&m, steps.len(), 32, false)?;
        f.trace = true;
        Box::new(f)
    } else {
        Box::new(HostForward::new(&m)?)
    };

    println!("{} tokens, one decode each; relative RMS error of the residual streams after a layer and of the head,", steps.len());
    println!("then the next-token distribution against llama.cpp's (its logits are rebuilt from its head values)");
    println!("token   layer 0  layer 9 layer 19 layer 29 layer 39     head        KL   top token: engine, llama.cpp");
    let output = m.output()?;
    let mut per_layer = vec![0f32; hp.n_layer];
    let (mut kl_sum, mut kl_max, mut same_top) = (0f64, 0f64, 0);
    let mut last = (Vec::new(), 0f64);
    for (d, &token) in steps.iter().zip(&tokens) {
        let out = fwd.step(token, true)?;
        let mut errs = Vec::with_capacity(hp.n_layer);
        for (il, res) in out.layers.iter().enumerate() {
            let mut w = Worst::default();
            w.add(res, &d.load(&format!("l_last-{il}.bin"), wide)?.data);
            per_layer[il] = per_layer[il].max(w.0);
            errs.push(w.0);
        }
        let want_head = d.load("result_norm.bin", hp.n_embd)?;
        let mut head = Worst::default();
        head.add(&out.head, &want_head.data);
        let mut want = vec![0f32; hp.n_vocab];
        matvec_q8_0(&output, &want_head.data, &mut want);
        let logits = out.logits.ok_or("no logits")?;
        let (p, q) = (softmax64(&want), softmax64(&logits));
        let kl: f64 = p.iter().zip(&q).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-300)).ln()).sum();
        let (a, b) = (argmax(&logits), argmax(&want));
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        same_top += (a == b) as usize;
        let shown: Vec<String> = [0, 9, 19, 29, 39].iter().filter(|il| **il < hp.n_layer).map(|il| format!("{:8.1e}", errs[*il])).collect();
        println!("{token:6} {} {:8.1e}  {kl:8.1e}   {a} ({:.3}), {b} ({:.3}){}", shown.join(" "), head.0, q[a], p[b], if a == b { "" } else { "  DIFFERENT" });
        last = (logits, kl);
    }
    let worst = (0..hp.n_layer).max_by(|a, b| per_layer[*a].total_cmp(&per_layer[*b])).unwrap();
    println!("worst layer over all tokens: {:.1e} after layer {worst}", per_layer[worst]);
    let n = steps.len();
    println!("KL(llama.cpp || engine): mean {:.2e}, largest {kl_max:.2e}; same top token on {same_top} of {n}", kl_sum / n as f64);

    // the last token against the logits llama.cpp wrote itself
    let want: Vec<f32> =
        std::fs::read(dir.join("logits.bin")).map_err(|e| format!("logits.bin: {e}"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    if want.len() != last.0.len() {
        return Err("logits.bin does not match the vocabulary".into());
    }
    let mut w = Worst::default();
    w.add(&last.0, &want);
    println!("last token against llama.cpp's own logits: relative error {:.1e}, top token {} and {}", w.0, argmax(&last.0), argmax(&want));
    if kl_sum / n as f64 > 0.04 || argmax(&last.0) != argmax(&want) {
        return Err("check-forward FAILED".into());
    }
    Ok(())
}

/// elb_idx_pick against `attn::select` on made-up scores: few distinct values, so many are equal,
/// negative ones, both zeros, and block counts up to 30,000.
pub fn check_pick() -> Result<(), String> {
    let gpu = crate::hip::Gpu::new()?;
    let k = gpu.kernel("elb_idx_pick")?;
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut cases, mut wrong) = (0, 0);
    for n_pools in [2usize, 3, 31, 255, 256, 257, 513, 1023, 1024, 1025, 4097, 13000, 30000] {
        for ratio in [1usize, 4, 7] {
            for kind in 0..6 {
                let scores: Vec<f32> = (0..n_pools)
                    .map(|_| {
                        let r = next();
                        match kind {
                            0 => (r % 1_000_003) as f32 * 1e-3,
                            1 => (r % 5) as f32,
                            2 => 0.0,
                            3 => [0.0, -0.0, 1.0, -1.0][(r % 4) as usize],
                            4 => (r % 2001) as f32 * 1e-3 - 1.0,
                            _ => f32::from_bits(0x3f80_0000 + (r % 3) as u32),
                        }
                    })
                    .collect();
                for n_keep in [1, n_pools / 2, n_pools - 1, 512.min(n_pools - 1)] {
                    if n_keep == 0 {
                        continue;
                    }
                    // 0 to ratio - 1 cells after the last complete block
                    let pos = n_pools * ratio - 1 + (next() as usize % ratio);
                    // the kernel takes -0 and +0 as equal, `select` orders them
                    let plain: Vec<f32> = scores.iter().map(|s| s + 0.0).collect();
                    let want = crate::attn::select(&plain, pos, ratio, n_keep * ratio);
                    let (dev, cells) = (gpu.upload(&scores)?, gpu.alloc::<i32>(want.len())?);
                    let n = gpu.idx_cells(&k, &dev, n_keep, ratio, pos, &cells)?;
                    gpu.sync()?;
                    let got = gpu.download(&cells)?;
                    cases += 1;
                    if n != want.len() || got.iter().zip(&want).any(|(g, w)| *g as u32 != *w) {
                        wrong += 1;
                        println!("different: {n_pools} blocks, keep {n_keep}, ratio {ratio}, kind {kind}");
                    }
                }
            }
        }
    }
    println!("block selections that differ from the host's: {wrong} of {cases}");
    if wrong > 0 {
        Err("check-pick failed".into())
    } else {
        Ok(())
    }
}

/// The vision encoder on the host against a dump of llama.cpp's (`tools/dump-vision.cpp`), tensor by tensor.
/// Each tensor is the encoder's own, so an error early on shows in all that follow; with `from_dump` every
/// tensor is replaced by the dump's after it is compared, so each line is one piece alone.
pub fn check_vision(mmproj: &str, image: &str, dump_dir: &str, rounding: crate::vision::Rounding, from_dump: bool) -> Result<(), String> {
    use crate::{image, vision};
    let g = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&g)?;
    let vis = vision::Vision::from_gguf(&g)?;
    let dump = Dump::open(Path::new(dump_dir))?;
    let img = image::decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = prep.target_size(img.w, img.h);
    let px = prep.normalize(&image::resize(&img, w, h));
    println!("{w} x {h} pixels, {} rows; rounding: {rounding:?}{}", prep.tokens(w, h), if from_dump { "; every tensor continues from the dump" } else { "" });
    println!("{:18} {:>12} {:>12}", "tensor", "rel. RMS", "largest");

    let start = std::time::Instant::now();
    let mut failure = None;
    let mut compared = 0;
    let mut tap = |name: &str, got: &mut [f32]| {
        let file = format!("{name}.bin");
        if !dump.has(&file) || failure.is_some() {
            return;
        }
        let want = match dump.load(&file, 1) {
            Ok(t) => t.data,
            Err(e) => return failure = Some(e),
        };
        if want.len() != got.len() {
            return failure = Some(format!("{name}: {} values, the dump has {}", got.len(), want.len()));
        }
        let err: f64 = got.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        let largest = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("{name:18} {:12.3e} {largest:12.3e}", (err / norm.max(1e-30)).sqrt());
        compared += 1;
        if from_dump {
            got.copy_from_slice(&want);
        }
    };
    vis.encode(&px, w, h, rounding, &mut tap)?;
    if let Some(e) = failure {
        return Err(e);
    }
    if compared == 0 {
        return Err(format!("{dump_dir}: no tensor of the encoder is in the dump"));
    }
    println!("{compared} tensors compared, encoded in {:.1} s", start.elapsed().as_secs_f64());
    Ok(())
}

/// The blocks of the vision encoder that `check_vision_gpu` takes apart.
const PIECE_LAYERS: [usize; 3] = [0, 13, 26];

/// The largest relative RMS of a tensor in `check_vision_gpu` that passes; 0.01 is usual.
const VISION_MAX_RMS: f64 = 0.03;

/// The vision encoder on the GPU against the host's with the kernels' rounding, tensor by tensor, and its time.
pub fn check_vision_gpu(mmproj: &str, image: &str, dumps: &[String]) -> Result<(), String> {
    use crate::{gpu_vision::GpuVision, image, vision};
    let g = Gpu::new()?;
    let file = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&file)?;
    let vis = vision::Vision::from_gguf(&file)?;
    let img = image::decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = prep.target_size(img.w, img.h);
    let px = prep.normalize(&image::resize(&img, w, h));
    println!("{w} x {h} pixels, {} rows", prep.tokens(w, h));

    let before = crate::hip::allocated();
    let start = std::time::Instant::now();
    let gv = GpuVision::new(&g, &file, &vis)?;
    g.sync()?;
    println!("weights on the card in {:.2} s, {} MiB", start.elapsed().as_secs_f64(), (crate::hip::allocated() - before) >> 20);

    let mut want = std::collections::HashMap::new();
    vis.encode(&px, w, h, vision::Rounding::Matrix, &mut |name: &str, x: &mut [f32]| {
        let detail = PIECE_LAYERS.iter().any(|l| name.ends_with(&format!("-{l}")));
        if name == "inp_pos_emb" || name == "final" || name.starts_with("layer_out-") || detail {
            want.insert(name.to_string(), x.to_vec());
        }
    })?;
    // single pieces of a few blocks, each from the host's values
    let order = vision::patch_order(w / vis.patch, h / vis.patch);
    for l in PIECE_LAYERS {
        let pieces = gv.check_block(&g, &vis, l, &order, &want)?;
        println!("block {l:2} piece by piece: {}", pieces.iter().map(|(n, r)| format!("{n} {r:.1e}")).collect::<Vec<_>>().join(", "));
    }
    println!("the whole encoder:");
    println!("{:18} {:>12} {:>12}", "tensor", "rel. RMS", "largest");
    let mut worst = 0f64;
    let mut tap = |name: &str, got: &[f32]| {
        let Some(want) = want.get(name) else { return };
        let err: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        let largest = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let rel = (err / norm.max(1e-30)).sqrt();
        // `max` would drop a NaN
        worst = if rel.is_nan() || rel > worst { rel } else { worst };
        println!("{name:18} {rel:12.3e} {largest:12.3e}");
    };
    gv.encode(&g, &vis, &px, w, h, Some(&mut tap))?;

    // the time without reading tensors back: the best of three
    let mut best = f64::MAX;
    let mut first = Vec::new();
    for i in 0..3 {
        let start = std::time::Instant::now();
        let rows = gv.encode(&g, &vis, &px, w, h, None)?;
        best = best.min(start.elapsed().as_secs_f64());
        if i == 0 {
            first = rows;
        } else if first != rows {
            return Err("two runs of the encoder gave other bits".to_string());
        }
    }
    println!("encoded on the card in {:.0} ms (best of 3, the same bits each time); worst relative RMS {worst:.1e}", best * 1e3);
    if worst.is_nan() || worst > VISION_MAX_RMS {
        return Err(format!("the encoder on the card is too far from the host's: relative RMS {worst:.1e}, at most {VISION_MAX_RMS} passes"));
    }
    for dir in dumps {
        let theirs = Dump::open(Path::new(dir))?.load("final.bin", 1)?.data;
        if theirs.len() != first.len() {
            return Err(format!("{dir}: final.bin has {} values, the encoder gave {}", theirs.len(), first.len()));
        }
        let err: f64 = first.iter().zip(&theirs).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let norm: f64 = theirs.iter().map(|b| (*b as f64).powi(2)).sum();
        println!("final rows against {dir}: relative RMS {:.2e}", (err / norm.max(1e-30)).sqrt());
    }
    Ok(())
}

/// The rows the engine's own encoder makes of an image file, with their grid: columns and rows.
pub fn encode_image(mmproj: &str, image: &str) -> Result<(Vec<f32>, usize, usize), String> {
    use crate::{gpu_vision::GpuVision, image, vision};
    let g = Gpu::new()?;
    let file = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&file)?;
    let vis = vision::Vision::from_gguf(&file)?;
    let img = image::decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = prep.target_size(img.w, img.h);
    let px = prep.normalize(&image::resize(&img, w, h));
    let rows = GpuVision::new(&g, &file, &vis)?.encode(&g, &vis, &px, w, h, None)?;
    Ok((rows, w / (2 * vis.patch), h / (2 * vis.patch)))
}

/// A prompt with an image through the trunk against a dump from tools/dump-image: text tokens one at a time, the
/// image's rows in one step. `rows`: the rows to read in place of the dump's own (llama.cpp's encoder's).
pub fn check_image(model_path: &str, dump_dir: &str, on_gpu: bool, rows: Option<Vec<f32>>) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let wide = check_image_pass(&m, dump_dir, on_gpu, rows.clone(), false, true, false)?;
    if on_gpu {
        check_image_pass(&m, dump_dir, on_gpu, rows.clone(), false, false, true)?;
        // the image's rows a few at a time must leave the same bits behind as all at once
        let steps = check_image_pass(&m, dump_dir, on_gpu, rows, true, false, false)?;
        let mut differ = 0;
        for ((name, a), (_, b)) in wide.iter().zip(&steps) {
            let n = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len());
            if n > 0 {
                println!("{name}: {n} of {} values differ between reading the image at once and in steps", a.len());
                differ += 1;
            }
        }
        println!(
            "reading the image at once and in steps of {} rows: {} parts of the state, {}",
            crate::hip::T_MAX,
            wide.len(),
            if differ == 0 { "the same bits in all".to_string() } else { format!("{differ} differ") }
        );
        if differ > 0 {
            return Err("check-image FAILED".into());
        }
    }
    Ok(())
}

/// Tokens of the reply `check_image` prints after a prompt read with the engine's own rows.
const REPLY: usize = 80;

/// One pass of `check_image`. Returns what the pass left behind on the device, see `GpuForward::state`.
fn check_image_pass(
    m: &Model,
    dump_dir: &str,
    on_gpu: bool,
    rows: Option<Vec<f32>>,
    steps: bool,
    print: bool,
    timed: bool,
) -> Result<Vec<(String, Vec<f32>)>, String> {
    let hp = &m.hp;
    let dir = Path::new(dump_dir);
    let wide = hp.hc * hp.n_embd;
    let items = std::fs::read_to_string(dir.join("items.txt")).map_err(|e| format!("items.txt: {e}"))?;
    let items: Vec<Vec<&str>> = items.lines().map(|l| l.split(' ').collect()).collect();
    let own = rows.is_some();
    let rows = match rows {
        Some(r) => r,
        None => std::fs::read(dir.join("rows.bin")).map_err(|e| format!("rows.bin: {e}"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
    };
    let cells: usize = items.iter().map(|i| if i[0] == "img" { i[3].parse().unwrap_or(0) } else { 1 }).sum();
    let mut mtp = false;
    let mut host = if on_gpu { None } else { Some(HostForward::new(m)?) };
    let mut gpu = if on_gpu {
        let mut f = GpuForward::new(m, cells + 64 + REPLY, 32, false)?;
        f.trace = print;
        // the draft block sees every row too
        mtp = f.enable_mtp(cells + 64 + REPLY).is_ok();
        Some(f)
    } else {
        None
    };
    macro_rules! say {
        ($($a:tt)*) => {
            if print {
                println!($($a)*);
            }
        };
    }
    say!("{} decodes, {cells} cells; relative RMS error of the residual streams after a layer and of the head,", items.len());
    say!("then the next-token distribution against llama.cpp's (its logits are rebuilt from its head values)");
    say!("decode   layer 0  layer 9 layer 19 layer 29 layer 39     head        KL   top token: engine, llama.cpp");
    let output = m.output()?;
    let shown = |errs: &[f32]| [0, 9, 19, 29, 39].iter().filter(|il| **il < errs.len()).map(|il| format!("{:8.1e}", errs[*il])).collect::<Vec<_>>().join(" ");
    let (mut kl_sum, mut n_text, mut same_top, mut after) = (0f64, 0usize, 0usize, false);
    let (mut worst_before, mut worst_image, mut worst_after) = (0f32, 0f32, 0f32);
    let mut last = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let d = Dump::open(&dir.join(format!("t{i}")))?;
        let num = |s: &str| s.parse::<usize>().map_err(|_| format!("items.txt: bad line {}", i + 1));
        if item[0] == "img" {
            let (nx, ny) = (num(item[1])?, num(item[2])?);
            if rows.len() != nx * ny * hp.n_embd {
                return Err(format!("{} values of rows for an image of {nx} by {ny}", rows.len()));
            }
            // per layer the streams of all rows
            let layers: Vec<Vec<f32>> = match (&mut host, &mut gpu) {
                (Some(f), _) => {
                    let steps = f.image(&rows, nx, ny)?;
                    (0..hp.n_layer).map(|il| steps.iter().flat_map(|s| s.layers[il].iter().copied()).collect()).collect()
                }
                (_, Some(f)) => {
                    let start = std::time::Instant::now();
                    if steps {
                        f.read_image_as(&rows, nx, ny, true)?;
                    } else {
                        f.read_image(&rows, nx, ny)?;
                    }
                    f.finish()?;
                    if timed {
                        let s = start.elapsed().as_secs_f64();
                        println!("the image's {} rows through the trunk in {:.2} s, {:.0} rows/s (32 expert slots a layer, experts not page-locked: not the server's settings)", nx * ny, s, (nx * ny) as f64 / s);
                    }
                    std::mem::take(&mut f.trace_rows)
                }
                _ => unreachable!("one of the two is made above"),
            };
            let mut errs = Vec::new();
            for (il, res) in layers.iter().enumerate() {
                let name = format!("l_last-{il}.bin");
                if !d.has(&name) {
                    continue;
                }
                // llama.cpp works the last layer out only for rows whose logits are asked for: none of an image's
                let want = std::fs::metadata(dir.join(format!("t{i}")).join(&name)).map_or(0, |f| f.len());
                if want == 0 || res.len() as u64 * 4 != want {
                    continue;
                }
                let mut w = Worst::default();
                w.add(res, &d.load(&name, wide)?.data);
                errs.push(w.0);
            }
            worst_image = errs.iter().fold(worst_image, |m, e| m.max(*e));
            say!("image {nx}x{ny} {}{}", shown(&errs), if errs.is_empty() { "(no layers in the dump, or none traced)" } else { "" });
            after = true;
            continue;
        }
        let token = num(item[1])? as u32;
        if !print {
            if let Some(f) = gpu.as_mut() {
                f.step(token, false)?;
            }
            continue;
        }
        let out = match (&mut host, &mut gpu) {
            (Some(f), _) => f.step(token, true)?,
            (_, Some(f)) => f.step(token, true)?,
            _ => unreachable!("one of the two is made above"),
        };
        let mut errs = Vec::with_capacity(hp.n_layer);
        for (il, res) in out.layers.iter().enumerate() {
            let mut w = Worst::default();
            w.add(res, &d.load(&format!("l_last-{il}.bin"), wide)?.data);
            errs.push(w.0);
        }
        let worst = errs.iter().fold(0f32, |m, e| m.max(*e));
        if after {
            worst_after = worst_after.max(worst);
        } else {
            worst_before = worst_before.max(worst);
        }
        let want_head = d.load("result_norm.bin", hp.n_embd)?;
        let mut head = Worst::default();
        head.add(&out.head, &want_head.data);
        let mut want = vec![0f32; hp.n_vocab];
        matvec_q8_0(&output, &want_head.data, &mut want);
        let logits = out.logits.ok_or("no logits")?;
        let (p, q) = (softmax64(&want), softmax64(&logits));
        let kl: f64 = p.iter().zip(&q).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-300)).ln()).sum();
        let (a, b) = (argmax(&logits), argmax(&want));
        kl_sum += kl;
        n_text += 1;
        same_top += (a == b) as usize;
        say!("{token:6} {} {:8.1e}  {kl:8.1e}   {a} ({:.3}), {b} ({:.3}){}", shown(&errs), head.0, q[a], p[b], if a == b { "" } else { "  DIFFERENT" });
        last = logits;
    }
    let state = match &gpu {
        Some(f) => f.state()?,
        None => Vec::new(),
    };
    if !print {
        return Ok(state);
    }
    println!(
        "worst layer of a text token before the image {worst_before:.1e}, of the image's rows {worst_image:.1e}, of a text token after it {worst_after:.1e}"
    );
    println!("KL(llama.cpp || engine): mean {:.2e}; same top token on {same_top} of {n_text}", kl_sum / n_text.max(1) as f64);
    let want: Vec<f32> =
        std::fs::read(dir.join("logits.bin")).map_err(|e| format!("logits.bin: {e}"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    if want.len() != last.len() {
        return Err("logits.bin does not match the vocabulary".into());
    }
    let mut w = Worst::default();
    w.add(&last, &want);
    println!("last token against llama.cpp's own logits: relative error {:.1e}, top token {} and {}", w.0, argmax(&last), argmax(&want));
    if let Some(f) = gpu.as_mut().filter(|_| mtp) {
        // the draft block after an image: its first draft against the trunk's own next token
        let top = argmax(&last) as u32;
        let drafts = f.draft(top, 3)?;
        let next = argmax(&f.step(top, true)?.logits.ok_or("no logits")?);
        println!("after token {top} the draft block gives {drafts:?}, the trunk {next}");
        if own {
            // what the engine says of the picture, greedy
            let tok = crate::tokenizer::Tokenizer::from_gguf(m.g)?;
            let (mut text, mut t) = (tok.piece(top), next as u32);
            for _ in 0..REPLY {
                text.extend(tok.piece(t));
                t = argmax(&f.step(t, true)?.logits.ok_or("no logits")?) as u32;
            }
            println!("the engine's reply, {} tokens, greedy: {}", REPLY + 1, String::from_utf8_lossy(&text).escape_debug());
        }
    }
    // llama.cpp decodes an image in one batch, which differs from its own token by token decoding by as much
    // as the engine does; the pieces are checked with --attn and --engram
    if !own && (same_top * 5 < n_text * 4 || argmax(&last) != argmax(&want)) {
        return Err("check-image FAILED".into());
    }
    Ok(state)
}

/// The engram on the rows of a dump from tools/dump-image made with every tensor: the streams that enter come
/// from the dump, the token window and the convolution history are the engine's own.
pub fn check_image_engram(model_path: &str, dump_dir: &str) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let hp = &m.hp;
    let dir = Path::new(dump_dir);
    let il = hp.ple_layer;
    let (n, wide) = (hp.n_embd, hp.hc * hp.n_embd);
    let w = m.engram()?;
    let mut st = EngramState::new(hp);
    let items = std::fs::read_to_string(dir.join("items.txt")).map_err(|e| format!("items.txt: {e}"))?;
    println!("decode, row    table rows    gate    gated    conv   (relative RMS error)");
    for (i, item) in items.lines().enumerate() {
        let d = Dump::open(&dir.join(format!("t{i}")))?;
        let f: Vec<&str> = item.split(' ').collect();
        let (token, count) = if f[0] == "img" { (hp.ple_image, f[3].parse().unwrap_or(0)) } else { (f[1].parse().unwrap_or(0), 1) };
        let res = d.load(&format!("l_last-{}.bin", il - 1), wide)?;
        let (emb, gate) = (d.load("ple_embd.bin", n)?, d.load(&format!("ple_gate-{il}.bin"), hp.hc)?);
        let (gated, conv) = (d.load(&format!("ple_gated_value-{il}.bin"), wide)?, d.load(&format!("ple_conv_out-{il}.bin"), wide)?);
        for r in 0..count {
            let out = engram::step(hp, &w, &mut st, token, res.col(r));
            let mut worst = [Worst::default(); 4];
            worst[0].add(&out.emb, emb.col(r));
            worst[1].add(&out.gate, gate.col(r));
            worst[2].add(&out.gated, gated.col(r));
            worst[3].add(&out.conv_out, conv.col(r));
            if count == 1 || r < 6 || worst.iter().any(|x| x.0 > 1e-5) {
                println!("{i:3} {r:4}   {}", worst.iter().map(|x| format!("{:8.1e}", x.0)).collect::<Vec<_>>().join(" "));
            }
        }
    }
    Ok(())
}

/// Every sparse attention layer on the rows of a dump from tools/dump-image made with every tensor: the layer
/// input comes from the dump; positions, keys, values and indexer keys are the engine's own.
pub fn check_image_attn(model_path: &str, dump_dir: &str) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let hp = &m.hp;
    let dir = Path::new(dump_dir);
    let items = std::fs::read_to_string(dir.join("items.txt")).map_err(|e| format!("items.txt: {e}"))?;
    let items: Vec<Vec<usize>> = items.lines().map(|l| l.split(' ').skip(1).filter_map(|f| f.parse().ok()).collect()).collect();
    let dumps = (0..items.len()).map(|i| Dump::open(&dir.join(format!("t{i}")))).collect::<Result<Vec<_>, _>>()?;
    let (d, di) = (hp.head_dim, hp.idx_dim);
    println!("worst relative RMS error over: the text tokens before the image | the image's rows | the text tokens after");
    println!("layer   q rot    k rot   pooled    idx q  pregate      out |   q rot    k rot   pooled    idx q  pregate      out |   q rot    k rot   pooled    idx q  pregate      out");
    let (mut all, mut worst_turned) = (Worst::default(), Worst::default());
    for il in (0..hp.n_layer).filter(|&il| !hp.recurrent[il]) {
        let w = m.attn(il)?;
        let mut st = AttnState::new(hp, il);
        let mut worst = [[Worst::default(); 6]; 3];
        let (mut p, mut part) = (0u32, 0);
        for (item, dmp) in items.iter().zip(&dumps) {
            let file = |name: &str| format!("{name}-{il}.bin");
            let image = item.len() == 3;
            let (nx, count) = if image { (item[0], item[2]) } else { (1, 1) };
            if image {
                part = 1;
            }
            let x = dmp.load(&file("hc_mixed"), hp.n_embd)?;
            let (q, k) = (dmp.load(&file("Qcur"), hp.n_head * d)?, dmp.load(&format!("Kcur-{il}#2.bin"), hp.n_head_kv * d)?);
            let (idx_q, pre, out_w) =
                (dmp.load(&file("indexer_q"), hp.idx_heads * di)?, dmp.load(&file("attn_pregate"), hp.n_head * d)?, dmp.load(&file("attn_output"), hp.n_embd)?);
            let pooled = dmp.load(&file("indexer_pool_k_new"), di)?;
            let mut n_pooled = 0;
            for r in 0..count {
                let at = if image { crate::forward::row_pos(p, nx, r) } else { [p; 3] };
                let out = attn::step_at(hp, &w, &mut st, x.col(r), at);
                let ws = &mut worst[part];
                ws[0].add(&out.q, q.col(r));
                ws[1].add(&out.k, k.col(r));
                if let Some(pk) = &out.pool_new {
                    ws[2].add(pk, pooled.col(n_pooled));
                    n_pooled += 1;
                }
                ws[3].add(&out.idx_q, idx_q.col(r));
                ws[4].add(&out.pregate, pre.col(r));
                ws[5].add(&out.out, out_w.col(r));
            }
            p += if image { item[0].max(item[1]) as u32 } else { 1 };
            if image {
                part = 2;
            }
        }
        let cells: Vec<String> = worst.iter().map(|ws| ws.iter().map(|x| format!("{:8.1e}", x.0)).collect::<Vec<_>>().join(" ")).collect();
        println!("{il:5} {}", cells.join(" |"));
        worst.iter().flatten().for_each(|x| all.0 = all.0.max(x.0));
        worst.iter().for_each(|ws| [0, 1, 3].iter().for_each(|i| worst_turned.0 = worst_turned.0.max(ws[*i].0)));
    }
    println!("worst relative error: {:.1e}", all.0);
    // positions decide the rotated queries and keys; the rest also has what llama.cpp's batch leaves different
    println!("worst of the rotated queries, keys and index queries: {:.1e}", worst_turned.0);
    if all.0 > 2e-2 || worst_turned.0 > 1e-5 {
        return Err("check-image --attn FAILED".into());
    }
    Ok(())
}

/// What one contender of `check_exact` has for one cell: the streams after each layer and the head's input.
/// A part it does not have is empty.
#[derive(Default, Clone)]
struct Got {
    layers: Vec<Vec<f32>>,
    head: Vec<f32>,
}

fn floats(path: &Path) -> Vec<f32> {
    std::fs::read(path).map_or(Vec::new(), |b| b.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// Row `col` of a dump tensor of `of` rows of `wide` values; a tensor with one row holds the last one.
fn dump_row(all: &[f32], wide: usize, col: usize, of: usize) -> Vec<f32> {
    if all.len() == of * wide {
        all[col * wide..(col + 1) * wide].to_vec()
    } else if all.len() == wide && col + 1 == of {
        all.to_vec()
    } else {
        Vec::new()
    }
}

/// llama.cpp and the engine against the forward pass in f64 (`exact::Exact`), on a --steps dump of dump-ref
/// (with `batch_dir`, also a dump of the same prompt decoded as one batch) or on a dump of dump-image.
/// Nothing comes from a dump but the tokens and the image's rows; it says who is nearer, and fails nothing.
pub fn check_exact(model_path: &str, dump_dir: &str, batch_dir: Option<&str>, llama_rounding: bool, on_gpu: bool) -> Result<(), String> {
    use crate::exact::{Exact, Rounding};
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let hp = &m.hp;
    let (n, wide) = (hp.n_embd, hp.hc * hp.n_embd);
    let dir = Path::new(dump_dir);

    // the decodes: a token, or an image of nx by ny rows
    let image_dump = dir.join("items.txt").exists();
    let items: Vec<(u32, usize, usize)> = if image_dump {
        let text = std::fs::read_to_string(dir.join("items.txt")).map_err(|e| format!("items.txt: {e}"))?;
        text.lines()
            .map(|l| {
                let f: Vec<usize> = l.split(' ').skip(1).filter_map(|f| f.parse().ok()).collect();
                match (l.starts_with("img"), f.as_slice()) {
                    (true, [nx, ny, _]) => Ok((0, *nx, *ny)),
                    (false, [t]) => Ok((*t as u32, 0, 0)),
                    _ => Err(format!("items.txt: bad line {l}")),
                }
            })
            .collect::<Result<_, _>>()?
    } else {
        let text = std::fs::read_to_string(dir.join("tokens.txt")).map_err(|e| format!("tokens.txt: {e}"))?;
        text.split_whitespace().map(|t| t.parse().map(|t| (t, 0, 0)).map_err(|_| "bad tokens.txt".to_string())).collect::<Result<_, _>>()?
    };
    let rows = floats(&dir.join("rows.bin"));
    // per cell: its part of the prompt (before an image, the image, after it), its decode, its row in the decode
    let mut cells = Vec::new();
    let mut part = 0;
    for (i, item) in items.iter().enumerate() {
        if item.1 > 0 {
            cells.extend((0..item.1 * item.2).map(|r| (1, i, r)));
            part = 2;
        } else {
            cells.push((part, i, 0));
        }
    }

    let rounding = if llama_rounding { Rounding::Llama } else { Rounding::None };
    let start = std::time::Instant::now();
    let mut exact = Exact::new(&m, rounding)?;
    let mut want = Vec::with_capacity(cells.len());
    for item in &items {
        if item.1 > 0 {
            want.extend(exact.image(&rows, item.1, item.2)?);
        } else {
            want.push(exact.step(item.0, true)?);
        }
    }
    println!(
        "{} cells in f64 in {:.0} s; {}",
        cells.len(),
        start.elapsed().as_secs_f64(),
        if llama_rounding {
            "rounded where llama.cpp rounds (8-bit inputs of quantized products, BF16 inputs, f16 keys and values)"
        } else {
            "nothing rounded but the stored weights"
        }
    );

    let mut all: Vec<(String, Vec<Got>)> = Vec::new();
    // llama.cpp, as the dump has it
    let mut fork = Vec::with_capacity(cells.len());
    for (i, item) in items.iter().enumerate() {
        let d = dir.join(format!("t{i}"));
        let count = (item.1 * item.2).max(1);
        let layers: Vec<Vec<f32>> = (0..hp.n_layer).map(|il| floats(&d.join(format!("l_last-{il}.bin")))).collect();
        let head = floats(&d.join("result_norm.bin"));
        fork.extend((0..count).map(|r| Got { layers: layers.iter().map(|l| dump_row(l, wide, r, count)).collect(), head: dump_row(&head, n, r, count) }));
    }
    all.push((if image_dump { "llama.cpp: text a token a decode, the image one batch" } else { "llama.cpp: a token a decode" }.to_string(), fork));
    if let Some(b) = batch_dir {
        let b = Path::new(b);
        let layers: Vec<Vec<f32>> = (0..hp.n_layer).map(|il| floats(&b.join(format!("l_last-{il}.bin")))).collect();
        let head = floats(&b.join("result_norm.bin"));
        let count = cells.len();
        all.push((
            "llama.cpp: one batch".to_string(),
            (0..count).map(|r| Got { layers: layers.iter().map(|l| dump_row(l, wide, r, count)).collect(), head: dump_row(&head, n, r, count) }).collect(),
        ));
    }
    // the engine's host reference, and the card
    let mut host = HostForward::new(&m)?;
    let mut got = Vec::with_capacity(cells.len());
    for item in &items {
        if item.1 > 0 {
            got.extend(host.image(&rows, item.1, item.2)?.into_iter().map(|s| Got { layers: s.layers, head: s.head }));
        } else {
            let s = host.step(item.0, false)?;
            got.push(Got { layers: s.layers, head: s.head });
        }
    }
    all.push(("the engine on the host (f32)".to_string(), got));
    if on_gpu {
        let mut f = GpuForward::new(&m, cells.len() + 64, 32, false)?;
        f.trace = true;
        let mut got = Vec::with_capacity(cells.len());
        for item in &items {
            if item.1 > 0 {
                f.read_image(&rows, item.1, item.2)?;
                let layers = std::mem::take(&mut f.trace_rows);
                got.extend(
                    (0..item.1 * item.2).map(|r| Got { layers: layers.iter().map(|l| dump_row(l, wide, r, item.1 * item.2)).collect(), head: Vec::new() }),
                );
            } else {
                let s = f.step(item.0, true)?;
                got.push(Got { layers: s.layers, head: s.head });
            }
        }
        all.push(("the engine on the card".to_string(), got));
    }

    let rel = |a: &[f32], b: &[f64]| -> f64 {
        let err: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum();
        (err / b.iter().map(|y| y * y).sum::<f64>().max(1e-300)).sqrt()
    };
    let shown: Vec<usize> = [0, 1, 2, 3, 9, 19, 29, 38, 39].into_iter().filter(|il| *il < hp.n_layer).collect();
    let output = m.output()?;
    println!("relative RMS distance from the f64 pass, the root mean square over the cells and (second line) the largest;");
    println!("KL is KL(f64 pass || contender), the contender's logits made from its head values as llama.cpp makes them");
    println!("{:54} cells {}     head  mean KL  same top", "", shown.iter().map(|il| format!("layer {il:2}")).collect::<Vec<_>>().join(" "));
    for (name, got) in &all {
        println!("{name}");
        for (p, part) in [if image_dump { "text before the image" } else { "text" }, "the image's rows", "text after the image"].iter().enumerate() {
            let mine: Vec<usize> = (0..cells.len()).filter(|c| cells[*c].0 == p).collect();
            if mine.is_empty() {
                continue;
            }
            // per column: the distances of the cells that have the part
            let col = |f: &dyn Fn(usize) -> Option<f64>| -> (String, String) {
                let d: Vec<f64> = mine.iter().filter_map(|c| f(*c)).collect();
                if d.is_empty() {
                    return ("       -".into(), "       -".into());
                }
                (format!("{:8.1e}", (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt()), format!("{:8.1e}", d.iter().fold(0f64, |m, x| m.max(*x))))
            };
            let mut cols: Vec<(String, String)> =
                shown.iter().map(|&il| col(&|c| got[c].layers.get(il).filter(|l| l.len() == wide).map(|l| rel(l, &want[c].layers[il])))).collect();
            cols.push(col(&|c| Some(&got[c].head).filter(|h| h.len() == n).map(|h| rel(h, &want[c].head))));
            let (mut kl_sum, mut kl_n, mut same) = (0f64, 0usize, 0usize);
            for &c in &mine {
                let (Some(exact_logits), true) = (&want[c].logits, got[c].head.len() == n) else { continue };
                let mut y = vec![0f32; hp.n_vocab];
                matvec_q8_0(&output, &got[c].head, &mut y);
                let max = exact_logits.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
                let e: Vec<f64> = exact_logits.iter().map(|v| (v - max).exp()).collect();
                let sum: f64 = e.iter().sum();
                let q = softmax64(&y);
                kl_sum += e.iter().zip(&q).filter(|(a, _)| **a > 0.0).map(|(a, b)| a / sum * (a / sum / b.max(1e-300)).ln()).sum::<f64>();
                kl_n += 1;
                same += (argmax(&y) == e.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |m| m.0)) as usize;
            }
            let kl = if kl_n > 0 { format!("{:8.1e}  {same} of {kl_n}", kl_sum / kl_n as f64) } else { "       -".into() };
            println!("  {part:52} {:5} {} {kl}", mine.len(), cols.iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join(" "));
            println!("  {:52} {:5} {}", "", "", cols.iter().map(|c| c.1.as_str()).collect::<Vec<_>>().join(" "));
        }
    }
    Ok(())
}

/// What one run of `check_ondemand` leaves to compare.
struct Session {
    /// every image's rows, and every reply token with its logits, as bits
    bits: Vec<u32>,
    text: String,
    /// seconds: the encoder (room, load, encode, give back), the images through the trunk, the reply's first
    /// 16 tokens, its other tokens
    secs: [f64; 7],
    /// experts copied to the card: while the images went through the trunk, in the reply
    copied: [usize; 2],
    /// slots a layer before the images, while the encoder was on the card, after
    slots: [usize; 3],
    /// bytes of device buffers before the images, at most while the encoder was there, after
    mem: [usize; 3],
}

/// A turn of text, then a turn with `images`, in one session. `hold`: the encoder is on the card from the
/// start and stays; else it is there only while the images are encoded.
fn ondemand_session(
    m: &Model,
    tok: &crate::tokenizer::Tokenizer,
    file: &Gguf,
    first: &[u32],
    images: &[(Vec<f32>, usize, usize)],
    budget: usize,
    pin: bool,
    hold: bool,
    n: usize,
) -> Result<Session, String> {
    use crate::{gpu_vision::GpuVision, vision::Vision};
    let vis = Vision::for_card(file)?;
    let work = images.iter().map(|(_, w, h)| GpuVision::work_bytes(&vis, *w, *h)).max().unwrap_or(0);
    let mut f = GpuForward::new_elastic(m, 16384, budget + if hold { GpuVision::weight_bytes(file, &vis)? + work } else { 0 }, pin)?;
    let held = if hold { Some(GpuVision::new(f.gpu(), file, &vis)?) } else { None };
    let mut s = Session { bits: Vec::new(), text: String::new(), secs: [0.0; 7], copied: [0; 2], slots: [0; 3], mem: [0; 3] };
    let special = |t: &str| tok.tokenize(t.as_bytes(), false, true);

    // the first turn: text only, so the bank is full of the experts a session uses
    f.read(&first[..first.len() - 1])?;
    let mut next = argmax(&f.step(first[first.len() - 1], true)?.logits.ok_or("no logits")?) as u32;
    let reply = |f: &mut GpuForward, next: &mut u32, s: &mut Session, count: usize| -> Result<Vec<f64>, String> {
        let mut at = Vec::with_capacity(count);
        for _ in 0..count {
            let start = std::time::Instant::now();
            let logits = f.step(*next, true)?.logits.ok_or("no logits")?;
            f.finish()?;
            at.push(start.elapsed().as_secs_f64());
            s.bits.push(*next);
            s.bits.extend(logits.iter().map(|v| v.to_bits()));
            s.text.push_str(&String::from_utf8_lossy(&tok.piece(*next)));
            *next = argmax(&logits) as u32;
        }
        Ok(at)
    };
    reply(&mut f, &mut next, &mut s, n)?;
    s.text.push_str("\n---\n");

    // the second turn: the images, then a question
    f.read(&special("<|im_end|>\n<|im_start|>user\n"))?;
    f.finish()?;
    (s.slots[0], s.mem[0]) = (f.slots(), crate::hip::allocated());
    crate::hip::take_peak();
    let encode = |gpu: &Gpu, gv: &GpuVision| images.iter().map(|(px, w, h)| gv.encode(gpu, &vis, px, *w, *h, None)).collect::<Result<Vec<_>, String>>();
    let start = std::time::Instant::now();
    let rows = match &held {
        Some(gv) => {
            let r = encode(f.gpu(), gv)?;
            s.secs[2] = start.elapsed().as_secs_f64();
            s.slots[1] = f.slots();
            r
        }
        None => {
            let (r, secs) = f.with_vision(file, &vis, work, encode)?;
            s.secs[..4].copy_from_slice(&secs);
            r
        }
    };
    s.mem[1] = crate::hip::take_peak();
    (s.slots[2], s.mem[2]) = (f.slots(), crate::hip::allocated());
    let copied = f.expert_uploads();
    let start = std::time::Instant::now();
    for (r, (_, w, h)) in rows.iter().zip(images) {
        s.bits.extend(r.iter().map(|v| v.to_bits()));
        f.read(&special("<|vision_start|>"))?;
        f.read_image(r, w / (2 * vis.patch), h / (2 * vis.patch))?;
        f.read(&special("<|vision_end|>"))?;
    }
    let ask = special("What is in the picture? Answer in two sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    f.read(&ask[..ask.len() - 1])?;
    next = argmax(&f.step(ask[ask.len() - 1], true)?.logits.ok_or("no logits")?) as u32;
    f.finish()?;
    s.secs[4] = start.elapsed().as_secs_f64();
    s.copied[0] = f.expert_uploads() - copied;
    let at = reply(&mut f, &mut next, &mut s, n)?;
    s.secs[5] = at.iter().take(16).sum();
    s.secs[6] = at.iter().skip(16).sum();
    s.copied[1] = f.expert_uploads() - copied - s.copied[0];
    Ok(s)
}

/// The same prompt read from the start `reps` times as the server reads it: the images encoded with the encoder
/// loaded for that, then text, an image, text and so on through the trunk. Every reading must leave the bits
/// of the first: the images' rows, and the state after the prompt. Says which part differs, for each reading.
pub fn check_repeat(
    model_path: &str,
    mmproj: &str,
    tokens_path: &str,
    images: &[String],
    vram: usize,
    pin: bool,
    n: usize,
    reps: usize,
    draft: usize,
    draft_vocab: usize,
    n_reply: usize,
    n_ctx: usize,
) -> Result<(), String> {
    use crate::{gpu_vision::GpuVision, image, vision::Vision};
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let text = std::fs::read_to_string(tokens_path).map_err(|e| format!("{tokens_path}: {e}"))?;
    let tokens: Vec<u32> = text.split(|c: char| !c.is_ascii_digit()).filter(|t| !t.is_empty()).filter_map(|t| t.parse().ok()).take(n).collect();
    let file = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&file)?;
    let vis = Vision::for_card(&file)?;
    let mut sized = Vec::new();
    for path in images {
        let img = image::decode(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)?;
        let (w, h) = prep.target_size(img.w, img.h);
        sized.push((prep.normalize(&image::resize(&img, w, h)), w, h));
    }
    let rows_all: usize = sized.iter().map(|(_, w, h)| prep.tokens(*w, *h)).sum();
    let budget = vram.saturating_sub(crate::generate::VRAM_NOT_BUFFERS_MIB) << 20;
    let mut fwd = GpuForward::new_elastic(&m, n_ctx.max(tokens.len() + rows_all + n_reply + 64), budget, pin)?;
    if draft > 0 {
        fwd.enable_mtp(n_ctx.max(tokens.len() + rows_all + n_reply + 64))?;
        fwd.set_draft_vocab(draft_vocab);
    }
    let per = tokens.len() / (sized.len() + 1);
    let mut first: Option<(Vec<Vec<f32>>, Vec<(String, Vec<f32>)>)> = None;
    let mut failed = 0;
    for rep in 0..reps {
        fwd.reset()?;
        let work = sized.iter().map(|(_, w, h)| GpuVision::work_bytes(&vis, *w, *h)).max().unwrap_or(0);
        let rows = if sized.is_empty() {
            Vec::new()
        } else {
            fwd.with_vision(&file, &vis, work, |gpu, gv| {
                sized.iter().map(|(px, w, h)| gv.encode(gpu, &vis, px, *w, *h, None)).collect::<Result<Vec<_>, String>>()
            })?
            .0
        };
        for (i, part) in tokens.chunks(per.max(1)).enumerate() {
            let step = fwd.long();
            part.chunks(step).try_for_each(|c| fwd.read(c))?;
            if let Some(r) = rows.get(i) {
                let (nx, ny) = (sized[i].1 / (prep.patch * prep.merge), sized[i].2 / (prep.patch * prep.merge));
                fwd.read_image(r, nx, ny)?;
            }
        }
        fwd.finish()?;
        let mut state = fwd.state()?;
        if n_reply > 0 {
            // a reply at the largest logit, with drafts as the server makes it
            let logits = fwd.step_batch(&tokens[..1], true)?.0.remove(0);
            let r = crate::generate::reply(&mut fwd, logits, n_reply, draft, &[], &mut Vec::new(), &mut crate::sample::Sampler::greedy(), None, &mut |_| true)?;
            fwd.finish()?;
            state.push(("the reply's tokens".to_string(), r.tokens.iter().map(|t| *t as f32).collect()));
            state.extend(fwd.state()?.into_iter().map(|(name, v)| (format!("after the reply, {name}"), v)));
        }
        let count = |v: &[f32]| v.iter().filter(|f| !f.is_finite()).count();
        let bad_rows: usize = rows.iter().map(|r| count(r)).sum();
        let bad_state: usize = state.iter().map(|(_, v)| count(v)).sum();
        match &first {
            None => {
                println!(
                    "reading 1: {} tokens and {} image(s) of {rows_all} rows; values not finite: {bad_rows} in the rows, {bad_state} in the state",
                    tokens.len(),
                    sized.len()
                );
                first = Some((rows, state));
            }
            Some((rows0, state0)) => {
                let differ = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                let d_rows: Vec<String> = rows0
                    .iter()
                    .zip(&rows)
                    .enumerate()
                    .filter(|(_, (a, b))| differ(a, b) > 0)
                    .map(|(i, (a, b))| format!("image {i}: {} of {}", differ(a, b), a.len()))
                    .collect();
                let d_state: Vec<String> = state0
                    .iter()
                    .zip(&state)
                    .filter(|((_, a), (_, b))| differ(a, b) > 0)
                    .map(|((name, a), (_, b))| format!("{name}: {} of {}", differ(a, b), a.len()))
                    .collect();
                if d_rows.is_empty() && d_state.is_empty() && bad_rows + bad_state == 0 {
                    println!("reading {}: the same bits", rep + 1);
                } else {
                    failed += 1;
                    println!(
                        "reading {}: DIFFERENT. Rows: {}. State, {} parts: {}. Not finite: {bad_rows} in the rows, {bad_state} in the state",
                        rep + 1,
                        if d_rows.is_empty() { "the same".to_string() } else { d_rows.join(", ") },
                        d_state.len(),
                        d_state.iter().take(6).cloned().collect::<Vec<_>>().join("; ")
                    );
                }
            }
        }
    }
    if failed > 0 {
        Err(format!("{failed} of {} readings differ from the first", reps - 1))
    } else {
        Ok(())
    }
}

/// The image encoder on the card only while images are encoded, in a session under a memory budget, against
/// the same session with the encoder on the card throughout and the budget raised by what it takes
/// (`alone`: without that second session, which needs the memory for both).
pub fn check_ondemand(model_path: &str, mmproj: &str, prompt: &str, images: &[String], vram: usize, pin: bool, n: usize, alone: bool) -> Result<(), String> {
    use crate::{gpu_vision::GpuVision, image, vision::Vision};
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let tok = crate::tokenizer::Tokenizer::from_gguf(&g)?;
    let first = tok.tokenize(&std::fs::read(prompt).map_err(|e| format!("{prompt}: {e}"))?, false, true);
    let start = std::time::Instant::now();
    let file = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&file)?;
    let vis = Vision::for_card(&file)?;
    let opened = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let mut sized = Vec::new();
    for path in images {
        let img = image::decode(&std::fs::read(path).map_err(|e| format!("{path}: {e}"))?)?;
        let (w, h) = prep.target_size(img.w, img.h);
        sized.push((prep.normalize(&image::resize(&img, w, h)), w, h));
    }
    let budget = vram.saturating_sub(crate::generate::VRAM_NOT_BUFFERS_MIB) << 20;
    let mib = |b: usize| b >> 20;
    println!(
        "the encoder file opened in {opened:.3} s; {} image(s) read, resized and normalized on the host in {:.3} s: {} rows",
        images.len(),
        start.elapsed().as_secs_f64(),
        sized.iter().map(|(_, w, h)| prep.tokens(*w, *h).to_string()).collect::<Vec<_>>().join(", ")
    );
    println!(
        "weights {} MiB, work memory for the largest image {} MiB, budget for buffers {} MiB",
        mib(GpuVision::weight_bytes(&file, &vis)?),
        mib(sized.iter().map(|(_, w, h)| GpuVision::work_bytes(&vis, *w, *h)).max().unwrap_or(0)),
        mib(budget)
    );

    let a = ondemand_session(&m, &tok, &file, &first, &sized, budget, pin, false, n)?;
    println!("on demand:");
    println!("  room made in {:.3} s, weights loaded in {:.3} s, encoded in {:.3} s, given back in {:.3} s", a.secs[0], a.secs[1], a.secs[2], a.secs[3]);
    println!(
        "  buffers: {} MiB before, {} MiB at most with the encoder, {} MiB after; budget {} MiB{}",
        mib(a.mem[0]),
        mib(a.mem[1]),
        mib(a.mem[2]),
        mib(budget),
        if a.mem[1] > budget { "  OVER THE BUDGET" } else { "" }
    );
    println!("  expert slots a layer: {} before, {} after", a.slots[0], a.slots[2]);
    let line = |s: &Session| {
        println!("  images and question through the trunk in {:.2} s ({} experts copied); the reply's first 16 tokens in {:.2} s, the next {} in {:.2} s ({:.1} tokens/s; {} experts copied)", s.secs[4], s.copied[0], s.secs[5], n.saturating_sub(16), s.secs[6], n.saturating_sub(16) as f64 / s.secs[6].max(1e-9), s.copied[1]);
    };
    line(&a);
    if alone {
        println!("the session's text:\n{}", a.text);
        return if a.mem[1] > budget { Err("check-ondemand FAILED".into()) } else { Ok(()) };
    }
    let b = ondemand_session(&m, &tok, &file, &first, &sized, budget, pin, true, n)?;
    println!("the encoder on the card throughout, the budget raised by its weights and work memory:");
    println!("  encoded in {:.3} s; expert slots a layer {} before the images, {} after", b.secs[2], b.slots[0], b.slots[2]);
    line(&b);
    let extra = a.secs[..7].iter().sum::<f64>() - b.secs[..7].iter().sum::<f64>();
    println!("the turn with the image(s), on demand against throughout: {extra:+.2} s");
    let same = a.bits == b.bits;
    println!("rows, reply tokens and logits of both turns, {} values: {}", a.bits.len(), if same { "the same bits" } else { "DIFFERENT" });
    println!("the session's text:\n{}", a.text);
    if !same || a.mem[1] > budget {
        return Err("check-ondemand FAILED".into());
    }
    Ok(())
}
