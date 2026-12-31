//! A recurrent layer (GDP) on the card. The state, the convolution's history and every value in between stay on the
//! device.

use crate::hip::{
    regroup, DevBuf, GdpKernels, GdpOut, GdpScales, Gpu, Kernel, PartIn, Ring, GDP_CHANNELS, GDP_HEADS, GDP_HEAD_VALUES, GDP_INNER, GDP_KEY, GDP_RATES,
    GDP_STATE, GDP_UPDATES, GDP_VALUE, NS_WIDTH,
};
use crate::nano::exact::QK_EPS;
use crate::nano::model::{Nano, UPDATES};
use crate::quant::Matrix;

/// A token's q, k, v and gate, one product.
const WIDE: usize = GDP_CHANNELS + GDP_INNER;

pub struct GdpLayerKernels {
    conv: Kernel,
    conv_read: Kernel,
    state: GdpKernels,
}

impl GdpLayerKernels {
    pub fn new(gpu: &Gpu) -> Result<GdpLayerKernels, String> {
        Ok(GdpLayerKernels { conv: gpu.kernel("elb_gdn_conv_l2")?, conv_read: gpu.kernel("elb_gdn_conv_l2_w")?, state: GdpKernels::new(gpu)? })
    }
}

/// The weights of a layer as they go to the card.
pub struct GdpWeights<'a> {
    /// q of all heads, then k and v by update and head, a matrix for each, then the gate
    pub qkvz: Vec<Matrix<'a>>,
    /// alpha of all heads, then beta by update and head, a row for each
    pub rates: Vec<Matrix<'a>>,
    pub out: Matrix<'a>,
    /// per channel of q, k, v
    pub conv: Vec<f32>,
    pub dt: Vec<f32>,
    pub a: Vec<f32>,
    pub norm: Vec<f32>,
    pub qk_eps: f32,
    pub eps: f32,
    pub taps: usize,
}

/// `m` cut into matrices of `rows` rows.
fn cut<'a>(m: &Matrix<'a>, rows: usize) -> Vec<Matrix<'a>> {
    m.data.chunks_exact(rows * m.row_bytes()).map(|data| Matrix { data, n_out: rows, ..*m }).collect()
}

impl<'a> GdpWeights<'a> {
    pub fn of(m: &Nano<'a>, il: usize) -> Result<GdpWeights<'a>, String> {
        let s = &m.s;
        if (s.n_embd, s.heads, s.key, s.value, UPDATES) != (NS_WIDTH, GDP_HEADS, GDP_KEY, GDP_VALUE, GDP_UPDATES) {
            return Err(format!("recurrent layers of {} heads, keys of {}, values of {}: the kernels are not made for it", s.heads, s.key, s.value));
        }
        let q8 = |t: &str, n_in, n_out| m.q8(&format!("blk.{il}.{t}.weight"), n_in, n_out);
        let f32s = |t: &str, len| m.f32s(&format!("blk.{il}.{t}"), len);
        let each = UPDATES * GDP_HEADS;
        let mut qkvz = vec![q8("attn_q", NS_WIDTH, GDP_HEADS * GDP_KEY)?];
        qkvz.extend(cut(&q8("attn_k", NS_WIDTH, each * GDP_KEY)?, GDP_KEY));
        qkvz.extend(cut(&q8("attn_v", NS_WIDTH, each * GDP_VALUE)?, GDP_VALUE));
        qkvz.push(q8("attn_gate", NS_WIDTH, GDP_INNER)?);
        let mut rates = cut(&q8("ssm_alpha", NS_WIDTH, GDP_HEADS)?, 1);
        rates.extend(cut(&q8("ssm_beta", NS_WIDTH, each)?, 1));
        Ok(GdpWeights {
            qkvz,
            rates,
            out: q8("attn_output", GDP_INNER, NS_WIDTH)?,
            conv: f32s("ssm_conv1d.weight", s.taps * GDP_CHANNELS)?,
            dt: f32s("ssm_dt.bias", GDP_HEADS)?,
            a: f32s("ssm_a.weight", GDP_HEADS)?,
            norm: f32s("ssm_norm.weight", GDP_INNER)?,
            qk_eps: QK_EPS as f32,
            eps: s.rms_eps as f32,
            taps: s.taps,
        })
    }
}

/// Work buffers for up to `cap` tokens at once, which all layers share.
pub struct GdpWork {
    qkvz: DevBuf<f32>,
    pub rates: DevBuf<f32>,
    pub qkv: DevBuf<f32>,
    heads: DevBuf<f32>,
    /// what q reads from the state, in `run_wide`
    pub attn: DevBuf<f32>,
    /// the input of the last product
    pub inner: GdpOut,
    out: DevBuf<f32>,
    cap: usize,
}

impl GdpWork {
    pub fn new(gpu: &Gpu, cap: usize) -> Result<GdpWork, String> {
        let n = cap * GDP_INNER;
        Ok(GdpWork {
            qkvz: gpu.alloc(cap * WIDE)?,
            rates: gpu.alloc(cap * GDP_RATES)?,
            qkv: gpu.alloc(cap * GDP_CHANNELS)?,
            heads: gpu.alloc(cap * GDP_HEADS * GDP_HEAD_VALUES)?,
            attn: gpu.alloc(n)?,
            inner: GdpOut { x: gpu.alloc(n)?, q: gpu.alloc(n)?, d: gpu.alloc(n / 32)? },
            out: gpu.alloc(cap * NS_WIDTH)?,
            cap,
        })
    }
}

/// The weights and the carried state of one layer.
pub struct GpuGdp {
    /// the rows of q, k, v and the gate, then those of the rates
    w: DevBuf<u8>,
    out_w: DevBuf<u8>,
    conv: DevBuf<f32>,
    scales: GdpScales,
    qk_eps: f32,
    eps: f32,
    taps: usize,
    hist: Ring<f32>,
    state: Ring<f32>,
}

impl GpuGdp {
    pub fn new(gpu: &Gpu, w: &GdpWeights) -> Result<GpuGdp, String> {
        let mut rows = regroup(&w.qkvz.iter().collect::<Vec<_>>());
        rows.extend(regroup(&w.rates.iter().collect::<Vec<_>>()));
        Ok(GpuGdp {
            w: gpu.upload(&rows)?,
            out_w: gpu.upload(&regroup(&[&w.out]))?,
            conv: gpu.upload(&w.conv)?,
            scales: GdpScales { dt: gpu.upload(&w.dt)?, a: gpu.upload(&w.a)?, gain: gpu.upload(&w.norm)? },
            qk_eps: w.qk_eps,
            eps: w.eps,
            taps: w.taps,
            hist: Ring::new(gpu, (w.taps - 1) * GDP_CHANNELS)?,
            state: Ring::new(gpu, GDP_STATE)?,
        })
    }

    /// The convolution's history and the state, as they are now.
    pub fn carried(&self) -> [&DevBuf<f32>; 2] {
        [self.hist.cur(), self.state.cur()]
    }

    /// Returns to the state before the first token.
    pub fn reset(&mut self, gpu: &Gpu) -> Result<(), String> {
        self.hist.reset(gpu)?;
        self.state.reset(gpu)
    }

    /// Returns to the state before the last `n` tokens, all of them from `run`.
    pub fn back(&mut self, n: usize) {
        self.hist.back(n);
        self.state.back(n);
    }

    fn products(&self, gpu: &Gpu, x: &PartIn, t: usize, w: &GdpWork) -> Result<(), String> {
        if t > w.cap {
            return Err("GDP: more tokens than the work buffers hold".into());
        }
        gpu.mvg_q8_0_parts(&self.w, NS_WIDTH, &x.q, &x.d, &[(&w.qkvz, WIDE, WIDE), (&w.rates, GDP_RATES, GDP_RATES)], t, NS_WIDTH)
    }

    fn last(&self, gpu: &Gpu, t: usize, w: &GdpWork) -> Result<DevBuf<f32>, String> {
        gpu.mvg_q8_0(&self.out_w, GDP_INNER, NS_WIDTH, &w.inner.q, &w.inner.d, &w.out, 1.0, 0, t, GDP_INNER, NS_WIDTH)?;
        Ok(w.out.slice(0, t * NS_WIDTH))
    }

    /// The layer for `t` tokens, at most `T_MAX`, from their inputs in `x`: [t][NS_WIDTH]. Each of them can be taken back.
    pub fn run(&mut self, gpu: &Gpu, k: &GdpLayerKernels, x: &PartIn, t: usize, w: &GdpWork) -> Result<DevBuf<f32>, String> {
        self.products(gpu, x, t, w)?;
        let normed = (1 + UPDATES) * GDP_HEADS;
        gpu.gdn_conv_l2(&k.conv, &self.hist, &w.qkvz, WIDE, &self.conv, self.taps, GDP_KEY, normed, self.qk_eps, t, &w.qkv, None)?;
        let z = w.qkvz.slice(GDP_CHANNELS, w.qkvz.len() - GDP_CHANNELS);
        gpu.gdp_steps(&k.state, &self.state, &w.qkv, &w.rates, &self.scales, (&z, WIDE), self.eps, t, &w.inner)?;
        self.hist.advance_by(t);
        self.state.advance_by(t);
        self.last(gpu, t, w)
    }

    /// `run` for any number of tokens the buffers of `w` hold, with the same bits. No token of it can be taken back.
    pub fn run_wide(&mut self, gpu: &Gpu, k: &GdpLayerKernels, x: &PartIn, t: usize, w: &GdpWork) -> Result<DevBuf<f32>, String> {
        self.products(gpu, x, t, w)?;
        let (from, to) = (self.hist.cur(), self.hist.next());
        let normed = (1 + UPDATES) * GDP_HEADS;
        gpu.gdn_conv_l2_w(&k.conv_read, from, to, &w.qkvz, WIDE, &self.conv, self.taps, GDP_KEY, normed, self.qk_eps, t, &w.qkv)?;
        self.hist.advance();
        self.read_states(gpu, k, t, w)?;
        let z = w.qkvz.slice(GDP_CHANNELS, w.qkvz.len() - GDP_CHANNELS);
        gpu.gdp_out(&k.state, &w.attn, (&z, WIDE), &self.scales.gain, self.eps, t, &w.inner)?;
        self.last(gpu, t, w)
    }

    /// The state part of `run_wide` alone, from q, k, v and the rates in `w`.
    pub fn read_states(&mut self, gpu: &Gpu, k: &GdpLayerKernels, t: usize, w: &GdpWork) -> Result<(), String> {
        gpu.gdp_read(&k.state, self.state.cur(), self.state.next(), &w.qkv, &w.rates, &self.scales, t, &w.heads, &w.attn)?;
        self.state.advance();
        Ok(())
    }
}
