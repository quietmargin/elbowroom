//! Wrappers of `kernels/engram.hip`.

use super::args::args;
use super::memory::DevBuf;
use super::{need, Gpu, Kernel};

impl Gpu {
    /// elb_ple_gate(const float * key, const float * query, const float * value, int n, float * gate, float * gated)
    pub fn ple_gate(
        &self,
        k: &Kernel,
        key: &DevBuf<f32>,
        query: &DevBuf<f32>,
        value: &DevBuf<f32>,
        gate: &DevBuf<f32>,
        gated: &DevBuf<f32>,
    ) -> Result<(), String> {
        let (n, streams) = (value.len, gate.len);
        need(n > 0 && key.len == streams * n && query.len == key.len && gated.len == key.len, "ple_gate: size mismatch")?;
        let ni = n as i32;
        // SAFETY: the parameters of elb_ple_gate in order, sizes checked above.
        unsafe { self.launch(k, streams as u32, 256, &args![key.arg(), query.arg(), value.arg(), ni, gate.arg(), gated.arg()]) }
    }

    /// elb_ple_gate_w: `ple_gate` for many tokens; `value` is [tokens][n], the others [tokens][hc][n].
    pub fn ple_gate_w(
        &self,
        k: &Kernel,
        key: &DevBuf<f32>,
        query: &DevBuf<f32>,
        value: &DevBuf<f32>,
        n: usize,
        hc: usize,
        gated: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n > 0 && value.len.is_multiple_of(n) && key.len == value.len * hc && query.len == key.len && gated.len == key.len, "ple_gate_w: size mismatch")?;
        let (ni, h) = (n as i32, hc as i32);
        // SAFETY: the parameters of elb_ple_gate_w in order, sizes checked above.
        unsafe { self.launch(k, (key.len / n) as u32, 256, &args![key.arg(), query.arg(), value.arg(), ni, h, gated.arg()]) }
    }

    /// elb_ple_conv_w: `ple_conv` for `n_tok` tokens, one after the other; x, res, gated, res_out are [n_tok][ch].
    pub fn ple_conv_w(
        &self,
        k: &Kernel,
        hist: &DevBuf<f32>,
        hist_out: &DevBuf<f32>,
        x: &DevBuf<f32>,
        taps_w: &DevBuf<u16>,
        taps: usize,
        dil: usize,
        res: &DevBuf<f32>,
        gated: &DevBuf<f32>,
        res_out: &DevBuf<f32>,
        n_tok: usize,
    ) -> Result<(), String> {
        need(n_tok > 0 && taps >= 2 && dil >= 1 && taps_w.len.is_multiple_of(taps), "ple_conv_w: size mismatch")?;
        let ch = taps_w.len / taps;
        need(hist.len == ch * (taps - 1) * dil && hist_out.len == hist.len && hist_out.ptr != hist.ptr, "ple_conv_w: size mismatch")?;
        need(x.len == n_tok * ch && res.len == x.len && gated.len == x.len && res_out.len == x.len && res_out.ptr != res.ptr, "ple_conv_w: size mismatch")?;
        let (c, t, d, nt) = (ch as i32, taps as i32, dil as i32, n_tok as i32);
        // SAFETY: the parameters of elb_ple_conv_w in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (ch as u32).div_ceil(256),
                256,
                &args![hist.arg(), hist_out.arg(), x.arg(), taps_w.arg(), c, t, d, res.arg(), gated.arg(), res_out.arg(), nt],
            )
        }
    }

    /// elb_ple_conv(float * hist, const float * x, const uint16_t * taps_w, int channels, int taps, int dil, const float * res,
    ///              const float * gated, float * conv_out, float * res_out)
    pub fn ple_conv(
        &self,
        k: &Kernel,
        hist: &DevBuf<f32>,
        hist_out: &DevBuf<f32>,
        x: &DevBuf<f32>,
        taps_w: &DevBuf<u16>,
        taps: usize,
        dil: usize,
        res: &DevBuf<f32>,
        gated: &DevBuf<f32>,
        conv_out: &DevBuf<f32>,
        res_out: &DevBuf<f32>,
    ) -> Result<(), String> {
        let ch = x.len;
        need(
            taps >= 2 && dil >= 1 && hist.len == ch * (taps - 1) * dil && hist_out.len == hist.len && hist_out.ptr != hist.ptr && taps_w.len == ch * taps,
            "ple_conv: size mismatch",
        )?;
        need(res.len == ch && gated.len == ch && conv_out.len == ch && res_out.len == ch, "ple_conv: size mismatch")?;
        let (c, t, d) = (ch as i32, taps as i32, dil as i32);
        // SAFETY: the parameters of elb_ple_conv in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (ch as u32).div_ceil(256),
                256,
                &args![hist.arg(), hist_out.arg(), x.arg(), taps_w.arg(), c, t, d, res.arg(), gated.arg(), conv_out.arg(), res_out.arg()],
            )
        }
    }
}
