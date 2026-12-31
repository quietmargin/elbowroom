//! Wrappers of `kernels/nano_gdp.hip`: the recurrent layers of Mistral 5 Nano.

use super::args::args;
use super::memory::{DevBuf, Ring};
use super::{need, Gpu, Kernel, T_MAX};

/// The sizes the kernels are made for: heads, values of a key and of a head's output, updates per token.
pub const GDP_HEADS: usize = 24;
pub const GDP_KEY: usize = 128;
pub const GDP_VALUE: usize = 64;
pub const GDP_UPDATES: usize = 3;
/// Values of all heads' output, of a token's q, k and v, of its rates (alpha, then beta), and of the state.
pub const GDP_INNER: usize = GDP_HEADS * GDP_VALUE;
pub const GDP_CHANNELS: usize = GDP_HEADS * (GDP_KEY + GDP_UPDATES * (GDP_KEY + GDP_VALUE));
pub const GDP_RATES: usize = GDP_HEADS * (1 + GDP_UPDATES);
pub const GDP_STATE: usize = GDP_INNER * GDP_KEY;
/// Values per token and head that `gdp_read` works out first.
pub const GDP_HEAD_VALUES: usize = 4;

/// The last product's input: [n_tok][GDP_INNER] as it is, and for a Q8_0 product.
pub struct GdpOut {
    pub x: DevBuf<f32>,
    pub q: DevBuf<i8>,
    pub d: DevBuf<f32>,
}

impl GdpOut {
    fn holds(&self, t: usize) -> bool {
        let n = t * GDP_INNER;
        self.x.len >= n && self.q.len >= n && self.d.len >= n / 32
    }
}

/// The weights of a layer that are not matrices: of each head's decay, and of the norm of the output.
pub struct GdpScales {
    pub dt: DevBuf<f32>,
    pub a: DevBuf<f32>,
    pub gain: DevBuf<f32>,
}

impl GdpScales {
    fn fit(&self) -> bool {
        self.dt.len == GDP_HEADS && self.a.len == GDP_HEADS && self.gain.len == GDP_INNER
    }
}

/// The state kernels.
pub struct GdpKernels {
    steps: Kernel,
    heads: Kernel,
    read: Kernel,
    out: Kernel,
}

impl GdpKernels {
    pub fn new(gpu: &Gpu) -> Result<GdpKernels, String> {
        Ok(GdpKernels {
            steps: gpu.kernel("elb_gdp_steps")?,
            heads: gpu.kernel("elb_gdp_heads")?,
            read: gpu.kernel("elb_gdp_read")?,
            out: gpu.kernel("elb_gdp_out")?,
        })
    }
}

impl Gpu {
    /// elb_gdp_steps: the state after each of `t` tokens, at most `T_MAX`, into the ring, which the caller advances, and
    /// the input of the last product. qkv is [t][GDP_CHANNELS], rates [t][GDP_RATES], z rows of `z_stride`.
    pub fn gdp_steps(
        &self,
        k: &GdpKernels,
        s: &Ring<f32>,
        qkv: &DevBuf<f32>,
        rates: &DevBuf<f32>,
        w: &GdpScales,
        (z, z_stride): (&DevBuf<f32>, usize),
        eps: f32,
        t: usize,
        out: &GdpOut,
    ) -> Result<(), String> {
        need((1..=T_MAX).contains(&t) && s.cur().len == GDP_STATE && w.fit(), "gdp_steps: size mismatch")?;
        need(qkv.len >= t * GDP_CHANNELS && rates.len >= t * GDP_RATES && out.holds(t), "gdp_steps: buffer too small")?;
        need(z_stride >= GDP_INNER && z.len >= (t - 1) * z_stride + GDP_INNER, "gdp_steps: gate too small")?;
        let [so0, so1, so2, so3] = Self::ring_outs(s, t);
        let (now, dt, a, gain) = (s.cur().arg(), w.dt.arg(), w.a.arg(), w.gain.arg());
        let (nt, zs) = (t as i32, z_stride as i32);
        let to = [out.x.arg(), out.q.arg(), out.d.arg()];
        // SAFETY: the parameters of elb_gdp_steps in order, sizes checked above.
        unsafe {
            self.launch(
                &k.steps,
                GDP_HEADS as u32,
                (GDP_VALUE * 8) as u32,
                &args![now, so0, so1, so2, so3, qkv.arg(), rates.arg(), dt, a, nt, z.arg(), zs, gain, eps, to[0], to[1], to[2]],
            )
        }
    }

    /// elb_gdp_heads and elb_gdp_read: the states of any number of tokens: `s_out` gets the last one, attn [t][GDP_INNER] what q reads after each.
    /// `heads` is scratch for [t][GDP_HEADS][GDP_HEAD_VALUES].
    pub fn gdp_read(
        &self,
        k: &GdpKernels,
        s: &DevBuf<f32>,
        s_out: &DevBuf<f32>,
        qkv: &DevBuf<f32>,
        rates: &DevBuf<f32>,
        w: &GdpScales,
        t: usize,
        heads: &DevBuf<f32>,
        attn: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(t >= 1 && s.len == GDP_STATE && s_out.len == GDP_STATE && w.fit(), "gdp_read: size mismatch")?;
        need(qkv.len >= t * GDP_CHANNELS && rates.len >= t * GDP_RATES && attn.len >= t * GDP_INNER, "gdp_read: buffer too small")?;
        need(heads.len >= t * GDP_HEADS * GDP_HEAD_VALUES, "gdp_read: scratch too small")?;
        // SAFETY: the parameters in order, sizes checked above; a gdp_head is GDP_HEAD_VALUES floats.
        unsafe {
            self.launch(&k.heads, ((t * GDP_HEADS) as u32).div_ceil(256), 256, &args![rates.arg(), w.dt.arg(), w.a.arg(), t as i32, heads.arg()])?;
            self.launch(&k.read, (GDP_INNER / 32) as u32, 256, &args![s.arg(), s_out.arg(), qkv.arg(), heads.arg(), t as i32, attn.arg()])
        }
    }

    /// elb_gdp_out: gate and norm of what `gdp_read` left, for `t` tokens.
    pub fn gdp_out(
        &self,
        k: &GdpKernels,
        attn: &DevBuf<f32>,
        (z, z_stride): (&DevBuf<f32>, usize),
        gain: &DevBuf<f32>,
        eps: f32,
        t: usize,
        out: &GdpOut,
    ) -> Result<(), String> {
        need(t >= 1 && gain.len == GDP_INNER && attn.len >= t * GDP_INNER, "gdp_out: size mismatch")?;
        need(z_stride >= GDP_INNER && z.len >= (t - 1) * z_stride + GDP_INNER, "gdp_out: gate too small")?;
        need(out.holds(t), "gdp_out: output too small")?;
        // SAFETY: the parameters of elb_gdp_out in order, sizes checked above.
        unsafe {
            self.launch(
                &k.out,
                ((t * GDP_HEADS) as u32).div_ceil(8),
                256,
                &args![attn.arg(), z.arg(), z_stride as i32, gain.arg(), eps, t as i32, out.x.arg(), out.q.arg(), out.d.arg()],
            )
        }
    }
}
