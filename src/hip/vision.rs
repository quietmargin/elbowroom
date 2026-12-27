//! Wrappers of `kernels/vision.hip`: the image encoder.

use super::args::args;
use super::memory::DevBuf;
use super::{need, Gpu, Kernel};

impl Gpu {
    /// elb_v_add(float * x, const float * a, int n)
    pub fn v_add(&self, k: &Kernel, x: &DevBuf<f32>, a: &DevBuf<f32>) -> Result<(), String> {
        need(x.len == a.len && x.len <= i32::MAX as usize, "v_add: size mismatch")?;
        let n = x.len as i32;
        // SAFETY: the parameters of elb_v_add in order, sizes checked above.
        unsafe { self.launch(k, (x.len as u32).div_ceil(256), 256, &args![x.arg(), a.arg(), n]) }
    }

    /// elb_v_norm(const float * x, const float * gain, const float * bias, int d, float eps, float * out)
    /// Rows of `gain.len` values.
    pub fn v_norm(&self, k: &Kernel, x: &DevBuf<f32>, gain: &DevBuf<f32>, bias: &DevBuf<f32>, eps: f32, out: &DevBuf<f32>) -> Result<(), String> {
        let d = gain.len;
        need(d > 0 && bias.len == d && x.len.is_multiple_of(d) && out.len == x.len, "v_norm: size mismatch")?;
        let di = d as i32;
        // SAFETY: the parameters of elb_v_norm in order, sizes checked above.
        unsafe { self.launch(k, (x.len / d) as u32, 256, &args![x.arg(), gain.arg(), bias.arg(), di, eps, out.arg()]) }
    }

    /// elb_v_bias(float * y, const float * b, int n_out, int n, int gelu)
    pub fn v_bias(&self, k: &Kernel, y: &DevBuf<f32>, b: &DevBuf<f32>, gelu: bool) -> Result<(), String> {
        need(b.len > 0 && y.len.is_multiple_of(b.len) && y.len <= i32::MAX as usize, "v_bias: size mismatch")?;
        let (no, n, g) = (b.len as i32, y.len as i32, gelu as i32);
        // SAFETY: the parameters of elb_v_bias in order, sizes checked above.
        unsafe { self.launch(k, (y.len as u32).div_ceil(256), 256, &args![y.arg(), b.arg(), no, n, g]) }
    }

    /// elb_v_add_bias(float * x, const float * y, const float * b, int n_out, int n)
    pub fn v_add_bias(&self, k: &Kernel, x: &DevBuf<f32>, y: &DevBuf<f32>, b: &DevBuf<f32>) -> Result<(), String> {
        need(b.len > 0 && x.len == y.len && x.len.is_multiple_of(b.len) && x.len <= i32::MAX as usize, "v_add_bias: size mismatch")?;
        let (no, n) = (b.len as i32, x.len as i32);
        // SAFETY: the parameters of elb_v_add_bias in order, sizes checked above.
        unsafe { self.launch(k, (x.len as u32).div_ceil(256), 256, &args![x.arg(), y.arg(), b.arg(), no, n]) }
    }

    /// elb_v_split(const float * qkv, const float * bias, const float * cs, float * Q, _Float16 * Kh, _Float16 * Vt, int n)
    /// `n` patches of 16 heads of 72 values; Kh and Vt hold 16 * 80 values for each of n rounded up to 16.
    pub fn v_split(
        &self,
        k: &Kernel,
        qkv: &DevBuf<f32>,
        bias: &DevBuf<f32>,
        cs: &DevBuf<f32>,
        q: &DevBuf<f32>,
        kh: &DevBuf<u16>,
        vt: &DevBuf<u16>,
        n: usize,
    ) -> Result<(), String> {
        let padded = n.next_multiple_of(16) * 16 * 80;
        need(
            n > 0 && qkv.len == n * 3456 && bias.len == 3456 && cs.len == n * 72 && q.len == n * 1152 && kh.len == padded && vt.len == padded,
            "v_split: size mismatch",
        )?;
        need(padded <= u32::MAX as usize, "v_split: too many patches")?;
        let ni = n as i32;
        // SAFETY: the parameters of elb_v_split in order, sizes checked above.
        unsafe { self.launch(k, (padded as u32).div_ceil(256), 256, &args![qkv.arg(), bias.arg(), cs.arg(), q.arg(), kh.arg(), vt.arg(), ni]) }
    }

    /// elb_v_attn(const float * Q, const _Float16 * Kh, const _Float16 * Vt, float * out, int n, float scale)
    pub fn v_attn(&self, k: &Kernel, q: &DevBuf<f32>, kh: &DevBuf<u16>, vt: &DevBuf<u16>, out: &DevBuf<f32>, n: usize) -> Result<(), String> {
        let padded = n.next_multiple_of(16) * 16 * 80;
        need(n > 0 && q.len == n * 1152 && out.len == n * 1152 && kh.len == padded && vt.len == padded, "v_attn: size mismatch")?;
        let (ni, scale) = (n as i32, 1.0 / 72f32.sqrt());
        // SAFETY: the parameters of elb_v_attn in order, sizes checked above.
        unsafe { self.launch(k, (16 * n.div_ceil(8)).div_ceil(32) as u32, 1024, &args![q.arg(), kh.arg(), vt.arg(), out.arg(), ni, scale]) }
    }
}
