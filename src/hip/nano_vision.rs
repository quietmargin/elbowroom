//! Wrappers of `kernels/nano_vision.hip`: the image encoder of Mistral 5 Nano.

use super::args::args;
use super::memory::DevBuf;
use super::{need, Gpu, Kernel};

/// The sizes the kernels are made for: heads, and the values of one.
pub const NV_HEADS: usize = 16;
pub const NV_HEAD: usize = 128;
const WIDTH: usize = NV_HEADS * NV_HEAD;

pub struct NvKernels {
    norm: Kernel,
    heads: Kernel,
    attn: Kernel,
    gate: Kernel,
    gelu: Kernel,
    cells: Kernel,
    add: Kernel,
}

impl NvKernels {
    pub fn new(gpu: &Gpu) -> Result<NvKernels, String> {
        Ok(NvKernels {
            norm: gpu.kernel("elb_nv_norm")?,
            heads: gpu.kernel("elb_nv_heads")?,
            attn: gpu.kernel("elb_nv_attn")?,
            gate: gpu.kernel("elb_nv_gate")?,
            gelu: gpu.kernel("elb_nv_gelu")?,
            cells: gpu.kernel("elb_nv_cells")?,
            add: gpu.kernel("elb_v_add")?,
        })
    }
}

/// Values of the keys, and of the values, of `n` patches as `nv_heads` leaves them.
pub fn nv_padded(n: usize) -> usize {
    n.next_multiple_of(16) * WIDTH
}

impl Gpu {
    /// elb_nv_norm(const float * x, const float * gain, int d, float eps, float * out)
    pub fn nv_norm(&self, k: &NvKernels, x: &DevBuf<f32>, gain: &DevBuf<f32>, eps: f32, out: &DevBuf<f32>) -> Result<(), String> {
        let d = gain.len;
        need(d > 0 && x.len.is_multiple_of(d) && out.len == x.len, "nv_norm: size mismatch")?;
        let di = d as i32;
        // SAFETY: the parameters of elb_nv_norm in order, sizes checked above.
        unsafe { self.launch(&k.norm, (x.len / d) as u32, 256, &args![x.arg(), gain.arg(), di, eps, out.arg()]) }
    }

    /// elb_nv_heads(float * q, const float * k, const float * v, const float * cs, _Float16 * Kh, _Float16 * Vt, int n)
    #[allow(clippy::too_many_arguments)]
    pub fn nv_heads(
        &self,
        kn: &NvKernels,
        q: &DevBuf<f32>,
        k: &DevBuf<f32>,
        v: &DevBuf<f32>,
        cs: &DevBuf<f32>,
        kh: &DevBuf<u16>,
        vt: &DevBuf<u16>,
    ) -> Result<(), String> {
        let n = q.len / WIDTH;
        let padded = nv_padded(n);
        need(n > 0 && [q.len, k.len, v.len] == [n * WIDTH; 3] && cs.len == n * NV_HEAD && kh.len == padded && vt.len == padded, "nv_heads: size mismatch")?;
        need(padded <= i32::MAX as usize, "nv_heads: too many patches")?;
        let ni = n as i32;
        // SAFETY: the parameters of elb_nv_heads in order, sizes checked above.
        unsafe { self.launch(&kn.heads, (padded as u32 / 2).div_ceil(256), 256, &args![q.arg(), k.arg(), v.arg(), cs.arg(), kh.arg(), vt.arg(), ni]) }
    }

    /// elb_nv_attn(const float * Q, const _Float16 * Kh, const _Float16 * Vt, float * out, int n, float scale)
    pub fn nv_attn(&self, k: &NvKernels, q: &DevBuf<f32>, kh: &DevBuf<u16>, vt: &DevBuf<u16>, out: &DevBuf<f32>) -> Result<(), String> {
        let n = q.len / WIDTH;
        let padded = nv_padded(n);
        need(n > 0 && q.len == n * WIDTH && out.len == q.len && kh.len == padded && vt.len == padded, "nv_attn: size mismatch")?;
        let (ni, scale) = (n as i32, 1.0 / (NV_HEAD as f32).sqrt());
        let waves = NV_HEADS * n.div_ceil(8);
        // SAFETY: the parameters of elb_nv_attn in order, sizes checked above.
        unsafe { self.launch(&k.attn, waves.div_ceil(32) as u32, 1024, &args![q.arg(), kh.arg(), vt.arg(), out.arg(), ni, scale]) }
    }

    /// elb_nv_gate(float * u, const float * g, int n)
    pub fn nv_gate(&self, k: &NvKernels, u: &DevBuf<f32>, g: &DevBuf<f32>) -> Result<(), String> {
        need(u.len == g.len && u.len <= i32::MAX as usize, "nv_gate: size mismatch")?;
        let n = u.len as i32;
        // SAFETY: the parameters of elb_nv_gate in order, sizes checked above.
        unsafe { self.launch(&k.gate, (u.len as u32).div_ceil(256), 256, &args![u.arg(), g.arg(), n]) }
    }

    /// elb_nv_gelu(float * y, int n)
    pub fn nv_gelu(&self, k: &NvKernels, y: &DevBuf<f32>) -> Result<(), String> {
        need(y.len <= i32::MAX as usize, "nv_gelu: too many values")?;
        let n = y.len as i32;
        // SAFETY: the parameters of elb_nv_gelu in order, sizes checked above.
        unsafe { self.launch(&k.gelu, (y.len as u32).div_ceil(256), 256, &args![y.arg(), n]) }
    }

    /// elb_nv_cells(const float * x, float * out, int gw, int e, int n): `x` is a grid `gw` wide of rows of `e` values.
    pub fn nv_cells(&self, k: &NvKernels, x: &DevBuf<f32>, out: &DevBuf<f32>, gw: usize, e: usize) -> Result<(), String> {
        need(gw > 0 && e > 0 && gw.is_multiple_of(2) && x.len.is_multiple_of(2 * gw * e) && out.len == x.len, "nv_cells: size mismatch")?;
        need(x.len <= i32::MAX as usize, "nv_cells: too many values")?;
        let (w, ei, n) = (gw as i32, e as i32, (x.len / e) as i32);
        // SAFETY: the parameters of elb_nv_cells in order, sizes checked above.
        unsafe { self.launch(&k.cells, (x.len as u32).div_ceil(256), 256, &args![x.arg(), out.arg(), w, ei, n]) }
    }

    /// x += a
    pub fn nv_add(&self, k: &NvKernels, x: &DevBuf<f32>, a: &DevBuf<f32>) -> Result<(), String> {
        self.v_add(&k.add, x, a)
    }
}
