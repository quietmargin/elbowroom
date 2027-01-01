//! One kind of layer at a time against a dump from llama.cpp, and the choice of attention blocks, card against host.

use super::{argmax, step_tokens, Worst, COARSE, FINE, PIECES};
use crate::gguf::Gguf;
use crate::hip::Gpu;
use crate::quant::matvec_q8_0;
use crate::qwen4::attn::{self, AttnState};
use crate::qwen4::engram::{self, EngramState};
use crate::qwen4::ffn;
use crate::qwen4::gdn::{self, GdnState};
use crate::qwen4::gpu_attn::{AttnKernels, GpuAttn};
use crate::qwen4::gpu_engram::{EngramKernels, GpuEngram};
use crate::qwen4::gpu_ffn::{FfnKernels, GpuFfn};
use crate::qwen4::gpu_gdn::{GdnKernels, GpuGdn};
use crate::qwen4::gpu_hc::GpuHc;
use crate::qwen4::hc::{self, HcMix};
use crate::qwen4::model::{HcWeights, Model};
use crate::refdump::Dump;
use std::path::Path;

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
            // the mask is over all cells, or in a newer llama.cpp over a list of them
            let cells: Vec<u32> = if dmp.has(&file("indexer_sel_rows")) {
                dmp.load_i32(&file("indexer_sel_rows"))?.iter().map(|c| *c as u32).collect()
            } else {
                (0..mask.len() as u32).collect()
            };
            if cells.len() != mask.len() {
                return Err(format!("layer {il}, position {pos}: {} cells listed and {} in the mask", cells.len(), mask.len()));
            }
            let mut want: Vec<u32> = cells.iter().zip(&mask).filter(|(_, m)| **m == 0.0).map(|(c, _)| *c).collect();
            want.sort_unstable();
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
                    let want = crate::qwen4::attn::select(&plain, pos, ratio, n_keep * ratio);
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
        return Err("check-pick failed".into());
    }
    super::nano_attention::check_nano_pick(&gpu)
}
