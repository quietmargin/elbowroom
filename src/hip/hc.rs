//! Wrappers of `kernels/hc.hip`: the token table and the residual streams.

use super::args::{args, NULL};
use super::memory::DevBuf;
use super::{need, Gpu, Kernel};
use crate::quant::Format;

/// A layer's output for the streams: the values, or the parts of an expert layer that `elb_ffn_sum` adds up.
pub enum LayerOut {
    Sum(DevBuf<f32>),
    Ffn { down: DevBuf<f32>, weights: DevBuf<f32>, shexp: DevBuf<f32>, shared_gate: DevBuf<f32>, top: usize },
}

impl LayerOut {
    /// The number of tokens, after a check of the sizes.
    fn n_tok(&self, n_embd: usize) -> Result<usize, String> {
        match self {
            LayerOut::Sum(o) => {
                need(o.len % n_embd == 0, "layer output: size mismatch")?;
                Ok(o.len / n_embd)
            }
            LayerOut::Ffn { down, weights, shexp, shared_gate, top } => {
                let t = shared_gate.len;
                need(*top >= 1 && weights.len == t * top && shexp.len == t * n_embd && down.len == t * top * n_embd, "layer output: size mismatch")?;
                Ok(t)
            }
        }
    }
}

impl Gpu {
    /// elb_embd_q8_0 or elb_embd_q6_k(const uint8_t * W, int token, int n_embd, int hc, float * out), `k` the kernel for `fmt`
    pub fn embd(&self, k: &Kernel, w: &DevBuf<u8>, fmt: Format, token: u32, n_embd: usize, hc: usize, out: &DevBuf<f32>) -> Result<(), String> {
        need(n_embd > 0 && n_embd.is_multiple_of(fmt.block()) && w.len.is_multiple_of(fmt.bytes(n_embd)), "embd: bad table size")?;
        need((token as usize) < w.len / fmt.bytes(n_embd), "embd: token out of range")?;
        need(out.len == n_embd * hc, "embd: bad output size")?;
        let (token, n, hc) = (token as i32, n_embd as i32, hc as i32);
        // SAFETY: the parameters of elb_embd_q8_0 and elb_embd_q6_k in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![w.arg(), token, n, hc, out.arg()]) }
    }

    /// elb_embd_n_q8_0 or elb_embd_n_q6_k: the embedding of each of the first `n_tok` tokens of `tokens`, once per
    /// stream, into `out`: [n_tok][hc][n_embd]. The caller has checked the ids.
    pub fn embd_n(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        fmt: Format,
        tokens: &DevBuf<i32>,
        n_tok: usize,
        n_embd: usize,
        hc: usize,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n_embd > 0 && n_embd.is_multiple_of(fmt.block()) && w.len.is_multiple_of(fmt.bytes(n_embd)), "embd_n: bad table size")?;
        need(n_tok >= 1 && tokens.len >= n_tok && out.len == n_tok * n_embd * hc, "embd_n: bad sizes")?;
        let (nt, n, hc) = (n_tok as i32, n_embd as i32, hc as i32);
        self.check_range("embd_n: token", tokens, n_tok, w.len / fmt.bytes(n_embd))?;
        // SAFETY: the parameters of elb_embd_n_q8_0 and elb_embd_n_q6_k in order, sizes checked above; the token ids are the caller's part.
        unsafe { self.launch(k, ((n_tok * n_embd) as u32).div_ceil(256), 256, &args![w.arg(), tokens.arg(), nt, n, hc, out.arg()]) }
    }

    /// elb_embd_rows(const float * rows, int n_tok, int n_embd, int hc, float * out)
    pub fn embd_rows(&self, k: &Kernel, rows: &DevBuf<f32>, n_embd: usize, hc: usize, out: &DevBuf<f32>) -> Result<(), String> {
        need(n_embd > 0 && rows.len.is_multiple_of(n_embd) && rows.len > 0 && out.len == rows.len * hc, "embd_rows: bad sizes")?;
        let (nt, n, h) = ((rows.len / n_embd) as i32, n_embd as i32, hc as i32);
        // SAFETY: the parameters of elb_embd_rows in order, sizes checked above.
        unsafe { self.launch(k, (rows.len as u32).div_ceil(256), 256, &args![rows.arg(), nt, n, h, out.arg()]) }
    }

    /// elb_hc_norm(const float * res, const float * gain, int n_embd, float eps, float * xn)
    /// `q`: the output also in 16 bits for `mvg_q16`.
    pub fn hc_norm(
        &self,
        k: &Kernel,
        res: &DevBuf<f32>,
        gain: &DevBuf<f32>,
        n_embd: usize,
        eps: f32,
        xn: &DevBuf<f32>,
        q: Option<(&DevBuf<i8>, &DevBuf<f32>)>,
    ) -> Result<(), String> {
        need(gain.len.is_multiple_of(n_embd) && gain.len > 0 && res.len.is_multiple_of(gain.len) && xn.len == res.len, "hc_norm: size mismatch")?;
        if let Some((q, dq)) = q {
            need(n_embd.is_multiple_of(256) && q.len >= 2 * res.len && dq.len >= res.len / 32, "hc_norm: quantized output too small")?;
        }
        let (qp, dp) = q.map_or((NULL, NULL), |(q, d)| (q.arg(), d.arg()));
        let (n, gs) = (n_embd as i32, (gain.len / n_embd) as i32);
        // SAFETY: the parameters of elb_hc_norm in order, sizes checked above.
        unsafe { self.launch(k, (res.len / n_embd) as u32, 256, &args![res.arg(), gain.arg(), n, eps, xn.arg(), gs, qp, dp]) }
    }

    /// elb_hc_combine_norm: `hc_combine` of a layer's output into `res`, then `hc_norm` of `res` into `xn` and (q, dq).
    pub fn hc_combine_norm(
        &self,
        k: &Kernel,
        res: &DevBuf<f32>,
        out: &LayerOut,
        inject: &DevBuf<f32>,
        n_embd: usize,
        hc: usize,
        stride: usize,
        gain: &DevBuf<f32>,
        eps: f32,
        xn: &DevBuf<f32>,
        q: &DevBuf<i8>,
        dq: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_tok = out.n_tok(n_embd)?;
        need(n_tok >= 1 && res.len == n_tok * n_embd * hc && inject.len >= (n_tok - 1) * stride + hc, "hc_combine_norm: size mismatch")?;
        need(gain.len.is_multiple_of(n_embd) && gain.len > 0 && res.len.is_multiple_of(gain.len) && xn.len == res.len, "hc_combine_norm: gain size mismatch")?;
        need(
            n_embd.is_multiple_of(1024) && n_embd <= 4096 && q.len >= 2 * res.len && dq.len >= res.len / 32,
            "hc_combine_norm: bad width or quantized output too small",
        )?;
        let (n, h, st, gs) = (n_embd as i32, hc as i32, stride as i32, (gain.len / n_embd) as i32);
        let null = NULL;
        let (bo, down, weights, shexp, gate, top) = match out {
            LayerOut::Sum(o) => (o.arg(), null, null, null, null, 0i32),
            LayerOut::Ffn { down, weights, shexp, shared_gate, top } => (null, down.arg(), weights.arg(), shexp.arg(), shared_gate.arg(), *top as i32),
        };
        // SAFETY: the parameters of elb_hc_combine_norm in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (res.len / n_embd) as u32,
                1024,
                &args![res.arg(), bo, down, weights, shexp, gate, top, inject.arg(), st, h, gain.arg(), n, eps, xn.arg(), gs, q.arg(), dq.arg()],
            )
        }
    }

    /// elb_hc_mixed(const float * xn, const float * gate, int n_embd, int hc, float * mixed, int n_tok)
    /// `mixed` also quantized for a Q8_0 product (q0, d0) and for a Q6_K product (qk, dk).
    pub fn hc_mixed(
        &self,
        k: &Kernel,
        xn: &DevBuf<f32>,
        gate: &DevBuf<f32>,
        n_embd: usize,
        hc: usize,
        mixed: &DevBuf<f32>,
        q0: &DevBuf<i8>,
        d0: &DevBuf<f32>,
        qk: &DevBuf<i8>,
        dk: &DevBuf<f32>,
    ) -> Result<(), String> {
        let len = mixed.len;
        need(len.is_multiple_of(n_embd) && len.is_multiple_of(256) && len > 0 && xn.len == len * hc && gate.len == xn.len, "hc_mixed: size mismatch")?;
        need(q0.len >= len && d0.len >= len / 32 && qk.len >= len && dk.len >= len / 256, "hc_mixed: quantized output too small")?;
        let (n, hc, nt) = (n_embd as i32, hc as i32, (len / n_embd) as i32);
        // SAFETY: the parameters of elb_hc_mixed in order, sizes checked above.
        unsafe { self.launch(k, (len / 256) as u32, 256, &args![xn.arg(), gate.arg(), n, hc, mixed.arg(), nt, q0.arg(), d0.arg(), qk.arg(), dk.arg()]) }
    }

    /// elb_hc_combine(float * res, const float * block_out, const float * inject, int n_embd, int hc, int n_tok, int inject_stride)
    /// `inject` starts at the first token's weights; the next token's are `stride` values on.
    pub fn hc_combine(
        &self,
        k: &Kernel,
        res: &DevBuf<f32>,
        block_out: &DevBuf<f32>,
        inject: &DevBuf<f32>,
        n_embd: usize,
        hc: usize,
        stride: usize,
    ) -> Result<(), String> {
        let n_tok = block_out.len / n_embd;
        need(
            n_tok >= 1 && block_out.len == n_tok * n_embd && res.len == block_out.len * hc && inject.len >= (n_tok - 1) * stride + hc,
            "hc_combine: size mismatch",
        )?;
        let (n, hc, nt, st) = (n_embd as i32, hc as i32, n_tok as i32, stride as i32);
        // SAFETY: the parameters of elb_hc_combine in order, sizes checked above.
        unsafe { self.launch(k, (res.len as u32).div_ceil(256), 256, &args![res.arg(), block_out.arg(), inject.arg(), n, hc, nt, st]) }
    }

    /// elb_cat2(const float * a, const float * b, int n, int hc, float * out)
    pub fn cat2(&self, k: &Kernel, a: &DevBuf<f32>, b: &DevBuf<f32>, n: usize, out: &DevBuf<f32>) -> Result<(), String> {
        need(a.len.is_multiple_of(n) && b.len == a.len && out.len == 2 * a.len, "cat2: size mismatch")?;
        let (n_arg, hc) = (n as i32, (a.len / n) as i32);
        // SAFETY: the parameters of elb_cat2 in order, sizes checked above.
        unsafe { self.launch(k, (a.len as u32).div_ceil(256), 256, &args![a.arg(), b.arg(), n_arg, hc, out.arg()]) }
    }
}
