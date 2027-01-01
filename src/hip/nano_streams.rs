//! Wrapper of `kernels/nano_streams.hip`: the residual streams of Mistral 5 Nano.

use super::args::{args, NULL};
use super::memory::DevBuf;
use super::{need, Gpu, Kernel};

/// Values of a stream, and how many streams there are: the kernel is made for these.
pub const NS_WIDTH: usize = 3072;
pub const NS_STREAMS: usize = 3;
/// Weights of one launch: what each stream keeps, its share of the output, its weight in each of two inputs.
pub const NS_WEIGHTS: usize = 4 * NS_STREAMS;

/// Where the input of a layer's part goes: [n_tok][NS_WIDTH] as it is, and for a Q8_0 product.
pub struct PartIn {
    pub x: DevBuf<f32>,
    pub q: DevBuf<i8>,
    pub d: DevBuf<f32>,
}

impl PartIn {
    /// of one token
    pub const BYTES: usize = NS_WIDTH * 5 + NS_WIDTH / 8;

    pub fn new(gpu: &Gpu, n_tok: usize) -> Result<PartIn, String> {
        let n = n_tok * NS_WIDTH;
        Ok(PartIn { x: gpu.alloc(n)?, q: gpu.alloc(n)?, d: gpu.alloc(n / 32)? })
    }

    /// The input of `n_tok` tokens from token `first` on, a view.
    pub fn slice(&self, first: usize, n_tok: usize) -> PartIn {
        let (at, n) = (first * NS_WIDTH, n_tok * NS_WIDTH);
        PartIn { x: self.x.slice(at, n), q: self.q.slice(at, n), d: self.d.slice(at / 32, n / 32) }
    }
}

impl Gpu {
    /// elb_ns_pass(float * res, const float * out, const float * w, float eps, const float * gain, float * x, int8_t * q,
    ///             float * d, const float * gain2, float * x2, int8_t * q2, float * d2)
    /// `reads`: the gain of each input and where it goes, one or two. `out`: what to write to the streams first.
    pub fn ns_pass(
        &self,
        k: &Kernel,
        res: &DevBuf<f32>,
        out: Option<&DevBuf<f32>>,
        w: &DevBuf<f32>,
        eps: f32,
        first: (&DevBuf<f32>, &PartIn),
        second: Option<(&DevBuf<f32>, &PartIn)>,
    ) -> Result<(), String> {
        let n = res.len / NS_STREAMS;
        need(n > 0 && res.len.is_multiple_of(NS_STREAMS * NS_WIDTH) && w.len == NS_WEIGHTS, "ns_pass: bad sizes")?;
        need(out.is_none_or(|o| o.len == n), "ns_pass: the output does not match the streams")?;
        for (gain, to) in [Some(first), second].into_iter().flatten() {
            need(gain.len == NS_WIDTH && to.x.len >= n && to.q.len >= n && to.d.len >= n / 32, "ns_pass: an input does not match the streams")?;
        }
        let [g2, x2, q2, d2] = second.map_or([NULL; 4], |(g, p)| [g.arg(), p.x.arg(), p.q.arg(), p.d.arg()]);
        let (g, p) = first;
        let o = out.map_or(NULL, DevBuf::arg);
        // SAFETY: the parameters of elb_ns_pass in order, sizes checked above.
        unsafe { self.launch(k, (n / NS_WIDTH) as u32, 1024, &args![res.arg(), o, w.arg(), eps, g.arg(), p.x.arg(), p.q.arg(), p.d.arg(), g2, x2, q2, d2]) }
    }
}
