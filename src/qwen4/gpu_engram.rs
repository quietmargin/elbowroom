//! The engram lookup on the GPU with the plain kernels. The table is far too large for the card:
//! the host hashes the tokens, reads the rows from the mapped file and uploads them.

use crate::hip::{DevBuf, Gpu, Kernel, Ring, T_MAX};
use crate::qwen4::engram::{rows, EngramOut, EngramState};
use crate::qwen4::model::{EngramWeights, Model};

pub struct EngramKernels {
    mv_bf16: Kernel,
    norm: Kernel,
    gate: Kernel,
    conv: Kernel,
    gate_w: Kernel,
    conv_w: Kernel,
}

impl EngramKernels {
    pub fn new(gpu: &Gpu) -> Result<EngramKernels, String> {
        Ok(EngramKernels {
            mv_bf16: gpu.kernel("elb_mv_bf16")?,
            norm: gpu.kernel("elb_hc_norm")?,
            gate: gpu.kernel("elb_ple_gate")?,
            conv: gpu.kernel("elb_ple_conv")?,
            gate_w: gpu.kernel("elb_ple_gate_w")?,
            conv_w: gpu.kernel("elb_ple_conv_w")?,
        })
    }
}

pub struct GpuEngram<'a> {
    w: EngramWeights<'a>,
    key: DevBuf<u16>,
    value: DevBuf<u16>,
    norm_key: DevBuf<f32>,
    norm_query: DevBuf<f32>,
    norm_conv: DevBuf<f32>,
    conv: DevBuf<u16>,
    /// every token so far; the lookup reads the last few
    seen: Vec<u32>,
    hist: Ring<f32>,
    // work buffers
    emb: DevBuf<f32>,
    key_p: DevBuf<f32>,
    value_p: DevBuf<f32>,
    key_n: DevBuf<f32>,
    query: DevBuf<f32>,
    gate: DevBuf<f32>,
    gated: DevBuf<f32>,
    normalized: DevBuf<f32>,
    conv_out: DevBuf<f32>,
    /// for more than `T_MAX` tokens in one `run`: [tokens][hc][n_embd] each, and the values [tokens][n_embd]
    wide: Vec<DevBuf<f32>>,
    wide_value: Option<DevBuf<f32>>,
}

impl<'a> GpuEngram<'a> {
    pub fn new(gpu: &Gpu, m: &Model<'a>) -> Result<GpuEngram<'a>, String> {
        let w = m.engram()?;
        // the values are exact BF16, so the upper half of the bits is all of them
        let bf16 = |v: &[f32]| v.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>();
        let f16: Vec<u16> = w.conv.iter().map(|x| crate::quant::f32_to_f16(*x)).collect();
        let hist = Ring::new(gpu, EngramState::new(&m.hp).hist.len())?;
        let (n, wide) = (m.hp.n_embd, m.hp.hc * m.hp.n_embd);
        Ok(GpuEngram {
            key: gpu.upload(&bf16(&w.key))?,
            value: gpu.upload(&bf16(&w.value))?,
            norm_key: gpu.upload(&w.norm_key)?,
            norm_query: gpu.upload(&w.norm_query)?,
            norm_conv: gpu.upload(&w.norm_conv)?,
            conv: gpu.upload(&f16)?,
            seen: Vec::new(),
            hist,
            emb: gpu.alloc(T_MAX * n)?,
            key_p: gpu.alloc(wide)?,
            value_p: gpu.alloc(n)?,
            key_n: gpu.alloc(wide)?,
            query: gpu.alloc(wide)?,
            gate: gpu.alloc(m.hp.hc)?,
            gated: gpu.alloc(wide)?,
            normalized: gpu.alloc(wide)?,
            conv_out: gpu.alloc(wide)?,
            wide: Vec::new(),
            wide_value: None,
            w,
        })
    }

    /// Room for `cap` tokens in one `run`.
    pub fn grow(&mut self, gpu: &Gpu, m: &Model, cap: usize) -> Result<(), String> {
        if cap * m.hp.n_embd > self.emb.len() {
            gpu.sync()?;
            self.wide = (0..4).map(|_| gpu.alloc(cap * m.hp.hc * m.hp.n_embd)).collect::<Result<_, _>>()?;
            self.wide_value = Some(gpu.alloc(cap * m.hp.n_embd)?);
            // last, as its size says that the others are there too
            self.emb = gpu.alloc(cap * m.hp.n_embd)?;
        }
        Ok(())
    }

    /// The convolution history, for a check.
    pub fn hist(&self, gpu: &Gpu) -> Result<Vec<f32>, String> {
        gpu.download(self.hist.cur())
    }

    /// The device's part of what the lookup carries from token to token.
    pub fn state(&self) -> &DevBuf<f32> {
        self.hist.cur()
    }

    /// Returns to the state before the first token.
    pub fn reset(&mut self, gpu: &Gpu) -> Result<(), String> {
        self.seen.clear();
        self.hist.reset(gpu)
    }

    /// Tokens seen so far.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    /// Forgets the tokens after the first `len`. The caller writes the device's part, see `state`.
    pub fn cut(&mut self, len: usize) {
        self.seen.truncate(len);
    }

    /// Returns to the state before the last `n` tokens.
    pub fn back(&mut self, n: usize) {
        self.hist.back(n);
        self.seen.truncate(self.seen.len() - n);
    }

    /// Launches the lookup for the tokens: reads their streams in `res` ([tokens][hc][n_embd]), writes the new ones
    /// to `res_out`. The host hashes the tokens and uploads the table rows; nothing is read back.
    /// Returns the rows and their values, token after token.
    pub fn run(
        &mut self,
        gpu: &Gpu,
        k: &EngramKernels,
        m: &Model,
        tokens: &[u32],
        res: &DevBuf<f32>,
        res_out: &DevBuf<f32>,
    ) -> Result<(Vec<u64>, Vec<f32>), String> {
        let hp = &m.hp;
        let (n, wide) = (hp.n_embd, hp.n_embd * hp.hc);
        let mut all_rows = Vec::new();
        for &token in tokens {
            all_rows.extend(rows(hp, token, &self.seen[self.seen.len().saturating_sub(hp.ple_ngram - 1)..]));
            self.seen.push(token);
        }
        // rows are far apart in a table larger than the page cache: start all disk reads before the first wait
        self.w.table.will_need(all_rows.iter().map(|r| *r as usize));
        let mut emb = vec![0f32; tokens.len() * n];
        for (row, part) in all_rows.iter().zip(emb.chunks_exact_mut(hp.ple_dim)) {
            self.w.table.dequant_row(*row as usize, part);
        }
        // the last step's kernels may still read the buffer
        gpu.sync()?;
        gpu.put(&self.emb, &emb)?;

        let t = tokens.len();
        if t > T_MAX {
            // all tokens per launch, the same values; the convolution goes through the tokens in order
            let [key_p, key_n, query, gated] = [0, 1, 2, 3].map(|i| self.wide[i].slice(0, t * wide));
            let (emb_d, value_p, res) =
                (self.emb.slice(0, t * n), self.wide_value.as_ref().expect("`grow` comes before a wide step").slice(0, t * n), res.slice(0, t * wide));
            gpu.mv_bf16_n(&k.mv_bf16, &self.key, &emb_d, &key_p, t)?;
            gpu.mv_bf16_n(&k.mv_bf16, &self.value, &emb_d, &value_p, t)?;
            gpu.hc_norm(&k.norm, &key_p, &self.norm_key, n, hp.rms_eps, &key_n, None)?;
            gpu.hc_norm(&k.norm, &res, &self.norm_query, n, hp.rms_eps, &query, None)?;
            gpu.ple_gate_w(&k.gate_w, &key_n, &query, &value_p, n, hp.hc, &gated)?;
            // key_p is free again
            gpu.hc_norm(&k.norm, &gated, &self.norm_conv, n, hp.rms_eps, &key_p, None)?;
            gpu.ple_conv_w(
                &k.conv_w,
                self.hist.cur(),
                self.hist.next(),
                &key_p,
                &self.conv,
                hp.ple_conv,
                hp.ple_ngram,
                &res,
                &gated,
                &res_out.slice(0, t * wide),
                t,
            )?;
            self.hist.advance();
            return Ok((all_rows, emb));
        }

        for i in 0..tokens.len() {
            let res = res.slice(i * wide, wide);
            gpu.mv_bf16(&k.mv_bf16, &self.key, &self.emb.slice(i * n, n), &self.key_p)?;
            gpu.mv_bf16(&k.mv_bf16, &self.value, &self.emb.slice(i * n, n), &self.value_p)?;
            gpu.hc_norm(&k.norm, &self.key_p, &self.norm_key, n, hp.rms_eps, &self.key_n, None)?;
            gpu.hc_norm(&k.norm, &res, &self.norm_query, n, hp.rms_eps, &self.query, None)?;
            gpu.ple_gate(&k.gate, &self.key_n, &self.query, &self.value_p, &self.gate, &self.gated)?;
            gpu.hc_norm(&k.norm, &self.gated, &self.norm_conv, n, hp.rms_eps, &self.normalized, None)?;
            gpu.ple_conv(
                &k.conv,
                self.hist.cur(),
                self.hist.next(),
                &self.normalized,
                &self.conv,
                hp.ple_conv,
                hp.ple_ngram,
                &res,
                &self.gated,
                &self.conv_out,
                &res_out.slice(i * wide, wide),
            )?;
            self.hist.advance();
        }
        Ok((all_rows, emb))
    }

    /// One token from host values, with every intermediate value downloaded.
    pub fn step(&mut self, gpu: &Gpu, k: &EngramKernels, m: &Model, token: u32, res: &[f32]) -> Result<EngramOut, String> {
        let res = gpu.upload(res)?;
        let res_out = gpu.alloc::<f32>(res.len())?;
        let (rows, emb) = self.run(gpu, k, m, &[token], &res, &res_out)?;
        gpu.sync()?;
        Ok(EngramOut {
            rows,
            emb,
            gate: gpu.download(&self.gate)?,
            gated: gpu.download(&self.gated)?,
            conv_out: gpu.download(&self.conv_out)?,
            res: gpu.download(&res_out)?,
        })
    }
}
