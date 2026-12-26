//! One delta-net layer on the GPU with the plain kernels. The convolution history, the state matrices and
//! every intermediate value stay on the device; `step` downloads them for a check.

use crate::gdn::GdnOut;
use crate::gpu_hc::MixedQ;
use crate::hip::{DevBuf, Gpu, Kernel, Ring, T_MAX};
use crate::model::Model;

pub struct GdnKernels {
    quant: Kernel,
    conv_l2: Kernel,
    steps: Kernel,
    norm_gate_q: Kernel,
    // for a wide step
    conv_l2_w: Kernel,
    steps_w: Kernel,
    gates: Kernel,
    steps_w2: Kernel,
    steps_c: Kernel,
    steps_cw: Kernel,
}

impl GdnKernels {
    pub fn new(gpu: &Gpu, _m: &Model) -> Result<GdnKernels, String> {
        Ok(GdnKernels {
            conv_l2_w: gpu.kernel("elb_gdn_conv_l2_w")?,
            steps_w: gpu.kernel("elb_gdn_steps_w")?,
            gates: gpu.kernel("elb_gdn_gates")?,
            steps_w2: gpu.kernel("elb_gdn_steps_w2")?,
            steps_c: gpu.kernel("elb_gdn_steps_c")?,
            steps_cw: gpu.kernel("elb_gdn_steps_cw")?,
            quant: gpu.kernel("elb_quant_q8_0")?,
            conv_l2: gpu.kernel("elb_gdn_conv_l2")?,
            steps: gpu.kernel("elb_gdn_steps")?,
            norm_gate_q: gpu.kernel("elb_gdn_norm_gate_q")?,
        })
    }
}

/// The work buffers of a wide step, which all layers share.
pub struct GdnWide {
    qkvz: DevBuf<f32>,
    ba: DevBuf<f32>,
    gates: DevBuf<f32>,
    conv: DevBuf<f32>,
    attn: DevBuf<f32>,
    gated: DevBuf<f32>,
    gq: DevBuf<i8>,
    gd: DevBuf<f32>,
    out: DevBuf<f32>,
}

impl GdnWide {
    /// Buffers for `cap` tokens.
    pub fn new(gpu: &Gpu, m: &Model, cap: usize) -> Result<GdnWide, String> {
        let hp = &m.hp;
        let (channels, inner) = (hp.gdn_channels(), hp.gdn_inner());
        Ok(GdnWide {
            qkvz: gpu.alloc(cap * (channels + inner))?,
            ba: gpu.alloc(cap * 2 * hp.gdn_v_heads)?,
            gates: gpu.alloc(cap * 2 * hp.gdn_v_heads)?,
            conv: gpu.alloc(cap * channels)?,
            attn: gpu.alloc(cap * inner)?,
            gated: gpu.alloc(cap * inner)?,
            gq: gpu.alloc(cap * inner)?,
            gd: gpu.alloc(cap * inner / 32)?,
            out: gpu.alloc(cap * hp.n_embd)?,
        })
    }
}

/// The weights, the carried state and the work buffers of one layer, on the device.
pub struct GpuGdn {
    /// the regrouped rows of qkv_gate, then those of beta_alpha
    qkv_ba: DevBuf<u8>,
    qkv_gate: DevBuf<u8>,
    beta_alpha: DevBuf<u8>,
    dt_bias: DevBuf<f32>,
    a: DevBuf<f32>,
    conv_w: DevBuf<f32>,
    norm: DevBuf<f32>,
    out_w: DevBuf<u8>,
    hist: Ring<f32>,
    s: Ring<f32>,
    xq: DevBuf<i8>,
    xd: DevBuf<f32>,
    qkvz: DevBuf<f32>,
    ba: DevBuf<f32>,
    conv: DevBuf<f32>,
    conv_pre: DevBuf<f32>,
    attn: DevBuf<f32>,
    gated: DevBuf<f32>,
    gq: DevBuf<i8>,
    gd: DevBuf<f32>,
    out: DevBuf<f32>,
}

impl GpuGdn {
    pub fn new(gpu: &Gpu, m: &Model, il: usize) -> Result<GpuGdn, String> {
        let hp = &m.hp;
        let w = m.gdn(il)?;
        let (n, channels, inner, vh) = (hp.n_embd, hp.gdn_channels(), hp.gdn_inner(), hp.gdn_v_heads);
        let hist = Ring::new(gpu, (hp.gdn_conv - 1) * channels)?;
        let s = Ring::new(gpu, vh * hp.gdn_head * hp.gdn_head)?;
        let mut both = crate::hip::regroup_q8_0_mat(w.qkv_gate.data, hp.n_embd);
        let qkv_bytes = both.len();
        both.extend(crate::hip::regroup_q8_0_mat(w.beta_alpha.data, hp.n_embd));
        let qkv_ba = gpu.upload(&both)?;
        Ok(GpuGdn {
            qkv_gate: qkv_ba.slice(0, qkv_bytes),
            beta_alpha: qkv_ba.slice(qkv_bytes, both.len() - qkv_bytes),
            qkv_ba,
            dt_bias: gpu.upload(&w.dt_bias)?,
            a: gpu.upload(&w.a)?,
            conv_w: gpu.upload(&w.conv)?,
            norm: gpu.upload(&w.norm)?,
            out_w: gpu.upload(&crate::hip::regroup_q8_0_mat(w.out.data, hp.gdn_inner()))?,
            hist,
            s,
            xq: gpu.alloc(T_MAX * n)?,
            xd: gpu.alloc(T_MAX * n / 32)?,
            qkvz: gpu.alloc(T_MAX * (channels + inner))?,
            ba: gpu.alloc(T_MAX * 2 * vh)?,
            conv: gpu.alloc(T_MAX * channels)?,
            conv_pre: gpu.alloc(channels)?,
            attn: gpu.alloc(T_MAX * inner)?,
            gated: gpu.alloc(T_MAX * inner)?,
            gq: gpu.alloc(T_MAX * inner)?,
            gd: gpu.alloc(T_MAX * inner / 32)?,
            out: gpu.alloc(T_MAX * n)?,
        })
    }

    /// For checks: the convolution history and the state matrices, copied to the host.
    pub fn state(&self, gpu: &Gpu) -> Result<(Vec<f32>, Vec<f32>), String> {
        Ok((gpu.download(self.hist.cur())?, gpu.download(self.s.cur())?))
    }

    /// The state the layer carries from token to token, as it is now.
    pub fn carried(&self) -> [&DevBuf<f32>; 2] {
        [self.hist.cur(), self.s.cur()]
    }

    /// Returns to the state before the first token.
    pub fn reset(&mut self, gpu: &Gpu) -> Result<(), String> {
        self.hist.reset(gpu)?;
        self.s.reset(gpu)
    }

    /// Returns to the state before the last `n` tokens.
    pub fn back(&mut self, n: usize) {
        self.hist.back(n);
        self.s.back(n);
    }

    /// Launches the layer for `t` tokens, x is [t][n_embd] (`pre`: x already quantized), and returns its output [t][n_embd]. Nothing is read
    /// back, unless `conv_probe` asks for the convolution output before it is normalized in place (one token only).
    pub fn run(
        &mut self,
        gpu: &Gpu,
        k: &GdnKernels,
        m: &Model,
        x: &DevBuf<f32>,
        pre: Option<&MixedQ>,
        t: usize,
        mut conv_probe: Option<&mut Vec<f32>>,
    ) -> Result<DevBuf<f32>, String> {
        let hp = &m.hp;
        let (d, kh, vh) = (hp.gdn_head, hp.gdn_k_heads, hp.gdn_v_heads);
        let (n, channels, inner) = (hp.n_embd, hp.gdn_channels(), hp.gdn_inner());
        let wide = channels + inner;

        // the layer input, quantized once for both products
        let (xq, xd) = match pre {
            Some(p) => (p.q0.slice(0, t * n), p.d0.slice(0, t * n / 32)),
            None => {
                gpu.quant_q8_0(&k.quant, x, t * n, &self.xq, &self.xd)?;
                (self.xq.slice(0, t * n), self.xd.slice(0, t * n / 32))
            }
        };
        gpu.mvg_q8_0_parts(&self.qkv_ba, n, &xq, &xd, &[(&self.qkvz, wide, wide), (&self.ba, 2 * vh, 2 * vh)], t, n)?;
        // the state goes from token to token inside these launches
        let probe = if conv_probe.is_some() && t == 1 { Some(&self.conv_pre) } else { None };
        gpu.gdn_conv_l2(&k.conv_l2, &self.hist, &self.qkvz, wide, &self.conv_w, hp.gdn_conv, d, 2 * kh, hp.rms_eps, t, &self.conv, probe)?;
        if let (Some(out), Some(pre)) = (conv_probe.as_mut(), probe) {
            gpu.sync()?;
            **out = gpu.download(pre)?;
        }
        gpu.gdn_steps([&k.steps, &k.steps_c], &self.s, &self.conv, &self.ba, &self.dt_bias, &self.a, d, kh, t, &self.attn)?;
        gpu.gdn_norm_gate_q(&k.norm_gate_q, &self.attn, &self.norm, &self.qkvz, channels, wide, inner, hp.rms_eps, t, &self.gated, &self.gq, &self.gd)?;
        self.hist.advance_by(t);
        self.s.advance_by(t);
        gpu.mvg_q8_0(&self.out_w, inner, n, &self.gq, &self.gd, &self.out, 1.0, 0, t, inner, n)?;
        Ok(self.out.slice(0, t * n))
    }

    /// `run` for any number of tokens the buffers of `w` hold, with the same values. Only the state after the last
    /// token is kept: no token of the call can be taken back.
    pub fn run_wide(&mut self, gpu: &Gpu, k: &GdnKernels, m: &Model, pre: &MixedQ, t: usize, w: &GdnWide) -> Result<DevBuf<f32>, String> {
        let hp = &m.hp;
        let (d, kh, vh) = (hp.gdn_head, hp.gdn_k_heads, hp.gdn_v_heads);
        let (n, channels, inner) = (hp.n_embd, hp.gdn_channels(), hp.gdn_inner());
        let wide = channels + inner;
        let (xq, xd) = (pre.q0.slice(0, t * n), pre.d0.slice(0, t * n / 32));
        gpu.mvg_q8_0(&self.qkv_gate, n, wide, &xq, &xd, &w.qkvz, 1.0, 0, t, n, wide)?;
        gpu.mvg_q8_0(&self.beta_alpha, n, 2 * vh, &xq, &xd, &w.ba, 1.0, 0, t, n, 2 * vh)?;
        gpu.gdn_conv_l2_w(&k.conv_l2_w, self.hist.cur(), self.hist.next(), &w.qkvz, wide, &self.conv_w, hp.gdn_conv, d, 2 * kh, hp.rms_eps, t, &w.conv)?;
        gpu.gdn_steps_w(
            [&k.steps_w, &k.gates, &k.steps_w2, &k.steps_cw],
            &w.gates,
            self.s.cur(),
            self.s.next(),
            &w.conv,
            &w.ba,
            &self.dt_bias,
            &self.a,
            d,
            kh,
            t,
            &w.attn,
        )?;
        gpu.gdn_norm_gate_q(&k.norm_gate_q, &w.attn, &self.norm, &w.qkvz, channels, wide, inner, hp.rms_eps, t, &w.gated, &w.gq, &w.gd)?;
        self.hist.advance();
        self.s.advance();
        gpu.mvg_q8_0(&self.out_w, inner, n, &w.gq, &w.gd, &w.out, 1.0, 0, t, inner, n)?;
        Ok(w.out.slice(0, t * n))
    }

    /// One token from host values, with every intermediate value downloaded.
    pub fn step(&mut self, gpu: &Gpu, k: &GdnKernels, m: &Model, x: &[f32]) -> Result<GdnOut, String> {
        let hp = &m.hp;
        let x = gpu.upload(x)?;
        let mut conv_silu = Vec::new();
        let out = self.run(gpu, k, m, &x, None, 1, Some(&mut conv_silu))?;
        gpu.sync()?;
        Ok(GdnOut {
            qkvz: gpu.download(&self.qkvz.slice(0, hp.gdn_channels() + hp.gdn_inner()))?,
            conv_silu,
            attn: gpu.download(&self.attn.slice(0, hp.gdn_inner()))?,
            gated: gpu.download(&self.gated.slice(0, hp.gdn_inner()))?,
            out: gpu.download(&out)?,
        })
    }
}
