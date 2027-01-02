//! Wrappers of `kernels/nano_experts.hip`: the feed-forward parts of Mistral 5 Nano.

use super::args::{args, Experts};
use super::memory::{check_live, DevBuf};
use super::{need, Gpu, Kernel};

/// Sizes the kernels are made for: values an expert takes and gives, its inner width, experts of a layer.
pub const NX_LATENT: usize = 768;
pub const NX_FF: usize = 4096;
pub const NX_EXPERTS: usize = 512;
/// Bytes of either matrix of an expert, which has them one after the other: up, then down.
pub const NX_MATRIX: usize = NX_LATENT * NX_FF / 32 * 17;
/// Of a down matrix by column: bytes of its scales, which come first, and of one of its `NX_FF` columns.
pub const NX_SCALES: usize = NX_LATENT * NX_FF / 32;
pub const NX_COLUMN: usize = NX_LATENT / 2;
/// Bytes of the place elb_mx_rows brings a down matrix to: behind it a bit for each column that is there.
pub const NX_ROWS: usize = NX_MATRIX + NX_FF / 8;
/// The sums elb_mxs_down_cols leaves for each value, which `nx_sum` adds.
pub const NX_SPLIT: usize = 8;

/// The kernels of the feed-forward parts.
pub struct NxKernels {
    route: Kernel,
    act: Kernel,
    sum: Kernel,
    step_up: Kernel,
    step_down: Kernel,
    step_columns: Kernel,
    sum_split: Kernel,
    rows: Kernel,
    read_up: Kernel,
    read_down: Kernel,
}

impl NxKernels {
    pub fn new(gpu: &Gpu) -> Result<NxKernels, String> {
        Ok(NxKernels {
            route: gpu.kernel("elb_nx_route")?,
            act: gpu.kernel("elb_nx_act")?,
            sum: gpu.kernel("elb_nx_sum")?,
            step_up: gpu.kernel("elb_mxs_up")?,
            step_down: gpu.kernel("elb_mxs_down")?,
            step_columns: gpu.kernel("elb_mxs_down_cols")?,
            sum_split: gpu.kernel("elb_nx_sum_split")?,
            rows: gpu.kernel("elb_mx_rows")?,
            read_up: gpu.kernel("elb_mxr_up")?,
            read_down: gpu.kernel("elb_mxr_down")?,
        })
    }
}

/// One of an expert's two matrices.
#[derive(Clone, Copy, PartialEq)]
pub enum NxMatrix {
    Up,
    Down,
    /// the down matrix alone, as elb_mx_rows leaves it
    DownAlone,
}

impl NxMatrix {
    /// Values in, values out, and where it starts in an expert.
    fn sizes(self) -> (usize, usize, usize) {
        match self {
            NxMatrix::Up => (NX_LATENT, NX_FF, 0),
            NxMatrix::Down => (NX_FF, NX_LATENT, NX_MATRIX),
            NxMatrix::DownAlone => (NX_FF, NX_LATENT, 0),
        }
    }
}

/// How many selections share an x of `xq`: 1 with one each, more with one per token.
fn sharing(n_sel: usize, n_in: usize, xq: &DevBuf<i8>, xd: &DevBuf<f32>) -> Result<usize, String> {
    need(n_sel > 0 && xq.len > 0 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 32, "expert product: vector size mismatch")?;
    need(n_sel.is_multiple_of(xq.len / n_in), "expert product: selections and vectors do not match")?;
    Ok(n_sel / (xq.len / n_in))
}

impl Gpu {
    /// elb_nx_route: the `top` experts of each of `t` tokens and their weights, [t][top]. logits is [t][NX_EXPERTS].
    pub fn nx_route(
        &self,
        k: &NxKernels,
        logits: &DevBuf<f32>,
        bias: &DevBuf<f32>,
        t: usize,
        (top, scale): (usize, f32),
        ids: &DevBuf<i32>,
        weights: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(t > 0 && (1..=64).contains(&top) && logits.len >= t * NX_EXPERTS && bias.len == NX_EXPERTS, "nx_route: size mismatch")?;
        need(ids.len >= t * top && weights.len >= t * top, "nx_route: output too small")?;
        // SAFETY: the parameters of elb_nx_route in order, sizes checked above.
        unsafe { self.launch(&k.route, t as u32, NX_EXPERTS as u32, &args![logits.arg(), bias.arg(), top as i32, scale, ids.arg(), weights.arg()]) }
    }

    /// elb_nx_act: the activation of `rows` rows of `width` values, for a Q8_0 product; a row of `q` is `stride` long.
    pub fn nx_act(&self, k: &NxKernels, x: &DevBuf<f32>, rows: usize, width: usize, q: &DevBuf<i8>, d: &DevBuf<f32>, stride: usize) -> Result<(), String> {
        need(rows > 0 && width > 0 && width.is_multiple_of(256) && stride >= width && stride.is_multiple_of(32), "nx_act: bad sizes")?;
        let end = (rows - 1) * stride + width;
        need(x.len >= rows * width && q.len >= end && d.len >= end / 32, "nx_act: size mismatch")?;
        // SAFETY: the parameters of elb_nx_act in order, sizes checked above.
        unsafe { self.launch(&k.act, (rows * width / 256) as u32, 256, &args![x.arg(), width as i32, q.arg(), d.arg(), stride as i32]) }
    }

    /// elb_nx_sum: each token's `top` experts summed and normed, for a Q8_0 product. down is [t][top][NX_LATENT]; a row of
    /// `q` is `stride` long. `split`: down is [t][top][NX_SPLIT][NX_LATENT], from `mx_step_columns`.
    pub fn nx_sum(
        &self,
        k: &NxKernels,
        down: &DevBuf<f32>,
        weights: &DevBuf<f32>,
        (t, top): (usize, usize),
        (gain, eps): (&DevBuf<f32>, f32),
        (q, d, stride): (&DevBuf<i8>, &DevBuf<f32>, usize),
        split: bool,
    ) -> Result<(), String> {
        let sums = if split { NX_SPLIT } else { 1 };
        need(t > 0 && top > 0 && down.len >= t * top * sums * NX_LATENT && weights.len >= t * top && gain.len == NX_LATENT, "nx_sum: size mismatch")?;
        let end = (t - 1) * stride + NX_LATENT;
        need(stride >= NX_LATENT && stride.is_multiple_of(32) && q.len >= end && d.len >= end / 32, "nx_sum: output too small")?;
        let a = args![down.arg(), weights.arg(), top as i32, gain.arg(), eps, q.arg(), d.arg(), stride as i32];
        // SAFETY: the parameters of elb_nx_sum in order, sizes checked above.
        unsafe { self.launch(if split { &k.sum_split } else { &k.sum }, t as u32, NX_LATENT as u32, &a) }
    }

    /// elb_mxs_*: a matrix of each expert in `uniq` (see `uniq_slots`) times the activations of the selections that chose
    /// it. `xq` has a vector per selection or per token.
    pub fn mx_step(
        &self,
        k: &NxKernels,
        m: NxMatrix,
        bank: (&DevBuf<u64>, usize),
        slot_bytes: usize,
        uniq: &DevBuf<i32>,
        n_sel: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let (n_in, n_out, off) = m.sizes();
        let x_div = sharing(n_sel, n_in, xq, xd)?;
        need(uniq.len.is_multiple_of(5) && (1..=n_sel).contains(&(uniq.len / 5)) && bank.1 > 0, "mx_step: bad list of experts")?;
        need(y.len >= n_sel * n_out, "mx_step: output too small")?;
        need(slot_bytes >= off + NX_MATRIX, "mx_step: the slots do not hold this matrix")?;
        self.check_uniq("mx_step", bank, uniq, n_sel, slot_bytes)?;
        // the lanes a row takes: see the kernel
        let (kernel, lanes) = if m == NxMatrix::Up { (&k.step_up, 8) } else { (&k.step_down, 32) };
        let grid = (uniq.len / 5 * (n_out * lanes / 1024)) as u32;
        // SAFETY: the parameters of elb_mxs_* in order, sizes checked above; what `uniq` lists is the caller's part.
        unsafe { self.launch(kernel, grid, 1024, &args![bank.0.arg(), bank.1 as i32, uniq.arg(), slot_bytes, off, xq.arg(), xd.arg(), x_div as i32, y.arg()]) }
    }

    /// elb_mxs_down_cols: the down matrices by column, straight from page-locked memory. Per entry of `uniq` two addresses in
    /// `at`: the scales and the columns. y is [n_sel][NX_SPLIT][NX_LATENT].
    pub fn mx_step_columns(
        &self,
        k: &NxKernels,
        at: &DevBuf<u64>,
        uniq: &DevBuf<i32>,
        n_sel: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n = uniq.len / 5;
        need(uniq.len.is_multiple_of(5) && (1..=n_sel).contains(&n) && at.len == 2 * n, "mx_step_columns: bad list of experts")?;
        need(xq.len >= n_sel * NX_FF && xd.len >= n_sel * NX_FF / 32 && y.len >= n_sel * NX_SPLIT * NX_LATENT, "mx_step_columns: size mismatch")?;
        if self.check {
            for a in self.list(at, 2 * n)?.chunks(2) {
                check_live("mx_step_columns", a[0], NX_SCALES)?;
                check_live("mx_step_columns", a[1], NX_FF * NX_COLUMN)?;
            }
            let sels: Vec<i32> = self.list(uniq, uniq.len)?.chunks(5).flat_map(|e| e[1..].to_vec()).filter(|s| *s >= 0).collect();
            need(sels.iter().all(|s| (*s as usize) < n_sel), "mx_step_columns: a selection out of range")?;
        }
        // SAFETY: the parameters of elb_mxs_down_cols in order, sizes checked above; what the lists say is the caller's part.
        unsafe { self.launch(&k.step_columns, (n * NX_SPLIT) as u32, NX_LATENT as u32, &args![at.arg(), uniq.arg(), xq.arg(), xd.arg(), y.arg()]) }
    }

    /// elb_mx_rows: brings `n` down matrices by column to where `mx_read` can take them. Per expert three values in `at`: where
    /// its scales are, with the columns behind them, the place of `NX_ROWS` bytes, and 0 if that has
    /// something of it, 1 if not, 2 if not and all columns are wanted, whatever the selections need.
    pub fn mx_rows(&self, k: &NxKernels, at: &DevBuf<u64>, span: &DevBuf<i32>, sels: &DevBuf<i32>, n_sel: usize, xq: &DevBuf<i8>) -> Result<(), String> {
        let n = at.len / 3;
        need(n > 0 && at.len == 3 * n && span.len == 2 * n && sels.len >= n_sel && xq.len >= n_sel * NX_FF, "mx_rows: size mismatch")?;
        if self.check {
            for a in self.list(at, 3 * n)?.chunks(3) {
                check_live("mx_rows", a[0], NX_SCALES + NX_FF * NX_COLUMN)?;
                check_live("mx_rows", a[1], NX_ROWS)?;
            }
            need(self.list(span, 2 * n)?.chunks(2).all(|s| s[0] >= 0 && s[1] >= 0 && (s[0] + s[1]) as usize <= n_sel), "mx_rows: a span out of range")?;
            need(self.list(sels, n_sel)?.iter().all(|s| (0..n_sel as i32).contains(s)), "mx_rows: a selection out of range")?;
        }
        // SAFETY: the parameters of elb_mx_rows in order, sizes checked above; what the lists say is the caller's part.
        unsafe { self.launch(&k.rows, (n * NX_SPLIT) as u32, NX_LATENT as u32, &args![at.arg(), span.arg(), sels.arg(), xq.arg()]) }
    }

    /// elb_mxr_*: the same for the experts at `addr` with their selections in `span` and `sels`; `work` is from `mvq_work`.
    pub fn mx_read(
        &self,
        k: &NxKernels,
        m: NxMatrix,
        (addr, span): (&DevBuf<u64>, &DevBuf<i32>),
        sels: &DevBuf<i32>,
        n_sel: usize,
        work: &DevBuf<i32>,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let (n_in, n_out, off) = m.sizes();
        let x_div = sharing(n_sel, n_in, xq, xd)?;
        need(work.len >= 3 && work.len.is_multiple_of(3) && sels.len >= n_sel && y.len >= n_sel * n_out, "mx_read: size mismatch")?;
        if self.check {
            let experts = Experts { addr, span, sels, n_sel, end: off + NX_MATRIX };
            self.check_work("mx_read", experts, &self.list(work, work.len)?, 3, 2)?;
        }
        let kernel = if m == NxMatrix::Up { &k.read_up } else { &k.read_down };
        let a = args![addr.arg(), span.arg(), sels.arg(), work.arg(), off, xq.arg(), xd.arg(), x_div as i32, y.arg()];
        // SAFETY: the parameters of elb_mxr_* in order, sizes checked above; addresses, spans, selections and `work` are the caller's part.
        unsafe { self.launch(kernel, (work.len / 3 * (n_out / 256)) as u32, 512, &a) }
    }
}
