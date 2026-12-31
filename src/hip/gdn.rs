//! Wrappers of `kernels/gdn.hip`: the delta-net layers.

use super::args::{args, Arg, Plain, NULL};
use super::memory::{DevBuf, Ring};
use super::{need, Gpu, Kernel, T_MAX};

impl Gpu {
    /// The four output pointers of a launch that writes the next `t` states of a ring; the unused ones are null.
    pub(super) fn ring_outs<T: Plain + Default>(ring: &Ring<T>, t: usize) -> [Arg; 4] {
        std::array::from_fn(|i| if i < t { ring.ahead(i + 1).arg() } else { NULL })
    }

    /// elb_gdn_conv_l2: convolution and unit length of q and k for `t` tokens. x is `t` rows of `x_stride`, out is
    /// [t][channels]; the ring gets the history after each token, the caller advances it.
    pub fn gdn_conv_l2(
        &self,
        k: &Kernel,
        hist: &Ring<f32>,
        x: &DevBuf<f32>,
        x_stride: usize,
        taps_w: &DevBuf<f32>,
        taps: usize,
        d: usize,
        n_l2: usize,
        eps: f32,
        t: usize,
        out: &DevBuf<f32>,
        pre: Option<&DevBuf<f32>>,
    ) -> Result<(), String> {
        need((1..=T_MAX).contains(&t) && taps >= 2 && d.is_multiple_of(32) && d > 0, "gdn_conv_l2: bad sizes")?;
        let channels = taps_w.len / taps;
        need(
            channels.is_multiple_of(d) && taps_w.len == channels * taps && hist.cur().len == channels * (taps - 1) && n_l2 <= channels / d,
            "gdn_conv_l2: size mismatch",
        )?;
        need(
            x_stride >= channels && x.len >= (t - 1) * x_stride + channels && out.len >= t * channels && pre.is_none_or(|p| p.len >= t * channels),
            "gdn_conv_l2: buffer too small",
        )?;
        let ho = Self::ring_outs(hist, t);
        let pre = pre.map_or(NULL, |p| p.arg());
        let (xs, c, tp, da, nl, nt) = (x_stride as i32, channels as i32, taps as i32, d as i32, n_l2 as i32, t as i32);
        // SAFETY: the parameters of elb_gdn_conv_l2 in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (channels / d) as u32,
                d.min(256) as u32,
                &args![hist.cur().arg(), ho[0], ho[1], ho[2], ho[3], x.arg(), xs, taps_w.arg(), c, tp, da, nl, eps, nt, out.arg(), pre],
            )
        }
    }

    /// elb_gdn_conv_l2_w: `gdn_conv_l2` for any number of tokens; `hist_out` gets the history after the last one.
    pub fn gdn_conv_l2_w(
        &self,
        k: &Kernel,
        hist: &DevBuf<f32>,
        hist_out: &DevBuf<f32>,
        x: &DevBuf<f32>,
        x_stride: usize,
        taps_w: &DevBuf<f32>,
        taps: usize,
        d: usize,
        n_l2: usize,
        eps: f32,
        t: usize,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(t >= 1 && taps >= 2 && d.is_multiple_of(32) && d > 0, "gdn_conv_l2_w: bad sizes")?;
        let channels = taps_w.len / taps;
        need(
            channels.is_multiple_of(d)
                && taps_w.len == channels * taps
                && hist.len == channels * (taps - 1)
                && hist_out.len == hist.len
                && n_l2 <= channels / d,
            "gdn_conv_l2_w: size mismatch",
        )?;
        need(x_stride >= channels && x.len >= (t - 1) * x_stride + channels && out.len >= t * channels, "gdn_conv_l2_w: buffer too small")?;
        let (xs, c, tp, da, nl, nt) = (x_stride as i32, channels as i32, taps as i32, d as i32, n_l2 as i32, t as i32);
        // SAFETY: the parameters of elb_gdn_conv_l2_w in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (t * channels / d) as u32,
                d.min(256) as u32,
                &args![hist.arg(), hist_out.arg(), x.arg(), xs, taps_w.arg(), c, tp, da, nl, eps, nt, out.arg()],
            )
        }
    }

    /// True when the delta-net steps run with 4 state rows a wave (elb_gdn_steps_c and elb_gdn_steps_cw):
    /// another order of sums than the kernels of before, the same for a step and a read. ELBOW_GDN_OLD keeps those.
    fn gdn_rows4(&self, d: usize, vh: usize) -> bool {
        !self.gdn_old && d.is_multiple_of(8) && d <= 128 && (vh * d).is_multiple_of(4)
    }

    /// elb_gdn_steps_w: `gdn_steps` for any number of tokens; `s_out` gets the state after the last one.
    /// `k` is elb_gdn_steps_w, elb_gdn_gates, elb_gdn_steps_w2 and elb_gdn_steps_cw; the last two take the gates
    /// worked out once per token and head in `gates`, [t][2 * v_heads]. ELBOW_GDN_SLOW keeps the first.
    pub fn gdn_steps_w(
        &self,
        k: [&Kernel; 4],
        gates: &DevBuf<f32>,
        s: &DevBuf<f32>,
        s_out: &DevBuf<f32>,
        qkv: &DevBuf<f32>,
        ba: &DevBuf<f32>,
        dt_bias: &DevBuf<f32>,
        a: &DevBuf<f32>,
        d: usize,
        k_heads: usize,
        t: usize,
        attn: &DevBuf<f32>,
    ) -> Result<(), String> {
        let vh = a.len;
        let channels = (2 * k_heads + vh) * d;
        need(
            t >= 1 && d.is_multiple_of(32) && d > 0 && d <= 256 && k_heads > 0 && dt_bias.len == vh && s.len == vh * d * d && s_out.len == s.len,
            "gdn_steps_w: size mismatch",
        )?;
        need(qkv.len >= t * channels && ba.len >= t * 2 * vh && attn.len >= t * vh * d, "gdn_steps_w: buffer too small")?;
        let (c, da, kh, vha, nt) = (channels as i32, d as i32, k_heads as i32, vh as i32, t as i32);
        if self.gdn_rows4(d, vh) {
            need(gates.len >= t * 2 * vh, "gdn_steps_w: gates too small")?;
            // SAFETY: the parameters of elb_gdn_gates in order, sizes checked above.
            unsafe { self.launch(k[1], ((t * vh) as u32).div_ceil(256), 256, &args![ba.arg(), dt_bias.arg(), a.arg(), vha, nt, gates.arg()]) }?;
            // SAFETY: the parameters of elb_gdn_steps_cw in order, sizes checked above.
            return unsafe {
                self.launch(k[3], ((vh * d / 4) as u32).div_ceil(8), 256, &args![s.arg(), s_out.arg(), qkv.arg(), c, gates.arg(), da, kh, vha, nt, attn.arg()])
            };
        }
        if !self.gdn_slow && gates.len >= t * 2 * vh {
            // SAFETY: the parameters of elb_gdn_gates in order, sizes checked above.
            unsafe { self.launch(k[1], ((t * vh) as u32).div_ceil(256), 256, &args![ba.arg(), dt_bias.arg(), a.arg(), vha, nt, gates.arg()]) }?;
            // SAFETY: the parameters of elb_gdn_steps_w2 in order, sizes checked above.
            return unsafe {
                self.launch(k[2], ((vh * d / 2) as u32).div_ceil(8), 256, &args![s.arg(), s_out.arg(), qkv.arg(), c, gates.arg(), da, kh, vha, nt, attn.arg()])
            };
        }
        // SAFETY: the parameters of elb_gdn_steps_w in order, sizes checked above.
        unsafe {
            self.launch(
                k[0],
                ((vh * d) as u32).div_ceil(8),
                256,
                &args![s.arg(), s_out.arg(), qkv.arg(), c, ba.arg(), dt_bias.arg(), a.arg(), da, kh, vha, nt, attn.arg()],
            )
        }
    }

    /// elb_gdn_steps: gates and state step for `t` tokens. qkv is [t][channels], ba is [t][2 * v_heads], attn is
    /// [t][v_heads * d]; the ring gets the state after each token, the caller advances it. `k` is elb_gdn_steps
    /// and elb_gdn_steps_c.
    pub fn gdn_steps(
        &self,
        k: [&Kernel; 2],
        s: &Ring<f32>,
        qkv: &DevBuf<f32>,
        ba: &DevBuf<f32>,
        dt_bias: &DevBuf<f32>,
        a: &DevBuf<f32>,
        d: usize,
        k_heads: usize,
        t: usize,
        attn: &DevBuf<f32>,
    ) -> Result<(), String> {
        let vh = a.len;
        let channels = (2 * k_heads + vh) * d;
        need(
            (1..=T_MAX).contains(&t) && d.is_multiple_of(32) && d > 0 && k_heads > 0 && dt_bias.len == vh && s.cur().len == vh * d * d,
            "gdn_steps: size mismatch",
        )?;
        need(qkv.len >= t * channels && ba.len >= t * 2 * vh && attn.len >= t * vh * d, "gdn_steps: buffer too small")?;
        let so = Self::ring_outs(s, t);
        let (c, da, kh, vha, nt) = (channels as i32, d as i32, k_heads as i32, vh as i32, t as i32);
        let (k, rows) = if self.gdn_rows4(d, vh) { (k[1], 4) } else { (k[0], 1) };
        // SAFETY: the parameters of elb_gdn_steps or elb_gdn_steps_c in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                ((vh * d / rows) as u32).div_ceil(8),
                256,
                &args![s.cur().arg(), so[0], so[1], so[2], so[3], qkv.arg(), c, ba.arg(), dt_bias.arg(), a.arg(), da, kh, vha, nt, attn.arg()],
            )
        }
    }

    /// elb_gdn_norm_gate_q: norm and gate of `t` tokens, float and quantized. attn, out and q are [t][inner],
    /// the gate z of a token is at `z_at` in its row of `z_stride` in qkvz.
    pub fn gdn_norm_gate_q(
        &self,
        k: &Kernel,
        attn: &DevBuf<f32>,
        gain: &DevBuf<f32>,
        qkvz: &DevBuf<f32>,
        z_at: usize,
        z_stride: usize,
        inner: usize,
        eps: f32,
        t: usize,
        out: &DevBuf<f32>,
        q: &DevBuf<i8>,
        dq: &DevBuf<f32>,
    ) -> Result<(), String> {
        let d = gain.len;
        need(t >= 1 && d.is_multiple_of(32) && d > 0 && inner.is_multiple_of(d) && z_at + inner <= z_stride, "gdn_norm_gate_q: bad sizes")?;
        need(
            attn.len >= t * inner && out.len >= t * inner && q.len >= t * inner && dq.len >= t * inner / 32 && qkvz.len >= t * z_stride,
            "gdn_norm_gate_q: buffer too small",
        )?;
        let z = qkvz.slice(z_at, qkvz.len - z_at).arg();
        let (zs, groups, da) = (z_stride as i32, (inner / d) as i32, d as i32);
        // SAFETY: the parameters of elb_gdn_norm_gate_q in order, sizes checked above.
        unsafe {
            self.launch(k, (t * inner / d) as u32, d.min(256) as u32, &args![attn.arg(), gain.arg(), z, zs, groups, da, eps, out.arg(), q.arg(), dq.arg()])
        }
    }
}
