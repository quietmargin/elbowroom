//! Arithmetic in f64 for the exact passes (`qwen4/exact.rs`, `nano/exact.rs`): products with the stored weights, norms, and
//! the roundings a pass can be asked to make.

use crate::quant::{f16_to_f32, f32_to_f16, mxfp4_block, mxfp4_block_fast, Format, Matrix, K_BLOCK, Q8_BLOCK, Q8_BLOCK_BYTES};

#[derive(Clone, Copy, PartialEq)]
pub enum Rounding {
    None,
    Llama,
    /// as `Llama`, but so many steps on each side of zero where that has 127: as good a rounding, whose errors fall otherwise
    Steps(u8),
    /// as `Llama`, but the mixes get their inputs in 16 bits, as the kernels do
    Engine,
}

/// f(i) for i below n, on all cores.
pub fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::with_capacity(n));
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |t| t.get()).min(n) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let v = f(i);
                done.lock().unwrap().push((i, v));
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

/// y[r] = f(r), on all cores when there are many rows and `spread` is set.
fn par(n: usize, spread: bool, f: impl Fn(usize) -> f64 + Sync) -> Vec<f64> {
    let mut y = vec![0f64; n];
    if n < 256 || !spread {
        y.iter_mut().enumerate().for_each(|(r, v)| *v = f(r));
        return y;
    }
    let per = n.div_ceil(std::thread::available_parallelism().map_or(1, |t| t.get()));
    std::thread::scope(|s| {
        for (c, chunk) in y.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || chunk.iter_mut().enumerate().for_each(|(i, v)| *v = f(c * per + i)));
        }
    });
    y
}

/// The sum of f(a) * b, in eight sums side by side so that the compiler can use wide instructions.
pub fn sum_of<A: Copy>(a: &[A], b: &[f64], f: impl Fn(A) -> f64) -> f64 {
    let ((a8, a_rest), (b8, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut acc = [0f64; 8];
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            acc[i] += f(x[i]) * y[i];
        }
    }
    acc.iter().sum::<f64>() + a_rest.iter().zip(b_rest).map(|(x, y)| f(*x) * y).sum::<f64>()
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    sum_of(a, b, |v| v)
}

/// Scale and values of every block of 32 in row `r` of a Q8_0 or MXFP4 matrix.
fn row_blocks(w: &Matrix, r: usize, mut put: impl FnMut(usize, f64, [i8; Q8_BLOCK])) {
    if w.fmt == Format::Q8_0 {
        for (i, b) in w.row(r).as_chunks::<Q8_BLOCK_BYTES>().0.iter().enumerate() {
            put(i, f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64, std::array::from_fn(|j| b[2 + j] as i8));
        }
    } else {
        for (i, b) in w.row(r).as_chunks::<17>().0.iter().enumerate() {
            let (scale, values) = mxfp4_block_fast(b);
            put(i, scale, values);
        }
    }
}

/// Rows and inputs that `many_plain` multiplies together: what the processor's registers hold.
const ROWS: usize = 4;
const SIDE: usize = 8;

fn many_plain(w: &Matrix, xs: &[&[f64]], out: &mut [Vec<f64>]) {
    let blocks = w.n_in / Q8_BLOCK;
    // [block][place][input]
    let beside = |xs: &[&[f64]]| {
        let mut all = vec![[[0f64; SIDE]; Q8_BLOCK]; blocks];
        for (k, x) in xs.iter().enumerate() {
            for (all, block) in all.iter_mut().zip(x.as_chunks::<Q8_BLOCK>().0) {
                all.iter_mut().zip(block).for_each(|(a, v)| a[k] = *v);
            }
        }
        all
    };
    let xs: Vec<_> = xs.chunks(SIDE).map(beside).collect();
    // [block], in it per row the scale and the values. Rows past the last stay as they were, and nobody takes their sums
    let mut rows = vec![([0f64; ROWS], [[0f64; Q8_BLOCK]; ROWS]); blocks];
    for first in (0..w.n_out).step_by(ROWS) {
        let n = ROWS.min(w.n_out - first);
        for r in 0..n {
            row_blocks(w, first + r, |b, scale, values| (rows[b].0[r], rows[b].1[r]) = (scale, values.map(f64::from)));
        }
        for (x, out) in xs.iter().zip(out.chunks_mut(SIDE)) {
            let sums = plain_dots(&rows, x);
            for (k, out) in out.iter_mut().enumerate() {
                (0..n).for_each(|r| out[first + r] = sums[r][k]);
            }
        }
    }
}

/// `ROWS` rows times `SIDE` inputs: per block its scale times `dot`. The additions are those of `dot` in its order, each
/// done for all rows and inputs at once. Plain loops, which the compiler turns into wide instructions.
#[allow(clippy::needless_range_loop)]
fn plain_dots(rows: &[([f64; ROWS], [[f64; Q8_BLOCK]; ROWS])], xs: &[[[f64; SIDE]; Q8_BLOCK]]) -> [[f64; SIDE]; ROWS] {
    let mut sums = [[0f64; SIDE]; ROWS];
    for ((scales, values), x) in rows.iter().zip(xs) {
        let mut block = [[0f64; SIDE]; ROWS];
        // the eight sums of `dot`, each of every eighth value, one after the other
        for i in 0..8 {
            let mut acc = [[0f64; SIDE]; ROWS];
            for at in [i, i + 8, i + 16, i + 24] {
                for r in 0..ROWS {
                    for k in 0..SIDE {
                        acc[r][k] += values[r][at] * x[at][k];
                    }
                }
            }
            for r in 0..ROWS {
                for k in 0..SIDE {
                    block[r][k] += acc[r][k];
                }
            }
        }
        for r in 0..ROWS {
            for k in 0..SIDE {
                sums[r][k] += scales[r] * block[r][k];
            }
        }
    }
    sums
}

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn rms_norm(x: &mut [f64], gain: &[f32], eps: f64) {
    for head in x.chunks_exact_mut(gain.len()) {
        let scale = 1.0 / (dot(head, head) / gain.len() as f64 + eps).sqrt();
        head.iter_mut().zip(gain).for_each(|(v, g)| *v = *v * scale * *g as f64);
    }
}

/// Mean and spread taken off, then a weight and a bias per value: `gain` has both.
pub fn layer_norm(x: &mut [f64], gain: &[Vec<f32>; 2], eps: f64) {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    x.iter_mut().for_each(|v| *v -= mean);
    let scale = 1.0 / (dot(x, x) / n + eps).sqrt();
    x.iter_mut().zip(&gain[0]).zip(&gain[1]).for_each(|((v, w), b)| *v = *v * scale * *w as f64 + *b as f64);
}

pub fn rope(head: &mut [f64], pos: [u32; 3], dims: usize, base: f64) {
    for i in 0..dims / 2 {
        let theta = pos[i % 3] as f64 * base.powf(-2.0 * i as f64 / dims as f64);
        let (a, b) = (head[i], head[i + dims / 2]);
        head[i] = a * theta.cos() - b * theta.sin();
        head[i + dims / 2] = a * theta.sin() + b * theta.cos();
    }
}

/// RMS norm over each stream, times a weight that covers all streams.
pub fn stream_norm(x: &[f64], gain: &[f32], n: usize, eps: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for (stream, g) in x.chunks_exact(n).zip(gain.chunks_exact(n)) {
        let scale = 1.0 / (dot(stream, stream) / n as f64 + eps).sqrt();
        out.extend(stream.iter().zip(g).map(|(v, g)| v * scale * *g as f64));
    }
    out
}

#[derive(Clone, Copy)]
pub struct Math {
    pub rounding: Rounding,
    /// a product on all cores; off where the callers already run side by side
    pub spread: bool,
}

impl Math {
    /// `mv_q8` or `mv_mx` for many inputs, with the same bits. A row of weights is taken apart once for `AT_ONCE` inputs; rounded
    /// inputs are multiplied in whole numbers, others eight side by side.
    pub fn many(&self, w: &Matrix, xs: &[&[f64]]) -> Vec<Vec<f64>> {
        const AT_ONCE: usize = 64;
        assert!(matches!(w.fmt, Format::Q8_0 | Format::Mxfp4) && xs.iter().all(|x| x.len() == w.n_in));
        let mut out = vec![vec![0f64; w.n_out]; xs.len()];
        for (xs, out) in xs.chunks(AT_ONCE).zip(out.chunks_mut(AT_ONCE)) {
            if self.rounding == Rounding::None {
                many_plain(w, xs, out);
            } else {
                self.many_rounded(w, xs, out);
            }
        }
        out
    }

    fn many_rounded(&self, w: &Matrix, xs: &[&[f64]], out: &mut [Vec<f64>]) {
        let xs: Vec<Vec<(f64, [i16; Q8_BLOCK])>> = xs.iter().map(|x| self.act_ints(x)).collect();
        let mut row = vec![(0f64, [0i16; Q8_BLOCK]); w.n_in / Q8_BLOCK];
        for r in 0..w.n_out {
            row_blocks(w, r, |b, scale, values| row[b] = (scale, values.map(i16::from)));
            for (x, out) in xs.iter().zip(out.iter_mut()) {
                out[r] = row.iter().zip(x).fold(0.0, |sum, ((d, a), (dx, b))| {
                    // both scales have few digits, so nothing is rounded before the sum over the blocks
                    let block: i32 = a.iter().zip(b).map(|(a, b)| i32::from(*a) * i32::from(*b)).sum();
                    sum + d * (dx * f64::from(block))
                });
            }
        }
    }

    /// What `act` makes of blocks of 32, before the whole numbers are multiplied by their scale.
    fn act_ints(&self, x: &[f64]) -> Vec<(f64, [i16; Q8_BLOCK])> {
        let steps = self.steps();
        let block = |b: &[f64; Q8_BLOCK]| {
            let amax = b.iter().fold(0f64, |m, v| m.max(v.abs()));
            let mul = if amax > 0.0 { steps / amax } else { 0.0 };
            (f16_to_f32(f32_to_f16((amax / steps) as f32)) as f64, b.map(|v| (v * mul).round_ties_even() as i16))
        };
        x.as_chunks::<Q8_BLOCK>().0.iter().map(block).collect()
    }

    fn steps(&self) -> f64 {
        if let Rounding::Steps(n) = self.rounding {
            f64::from(n)
        } else {
            127.0
        }
    }

    /// The input of a product with a Q8_0 matrix (blocks of 32) or a Q6_K, Q5_K or Q4_K one (blocks of 256).
    fn act(&self, x: &[f64], block: usize) -> Vec<f64> {
        if self.rounding == Rounding::None {
            return x.to_vec();
        }
        let steps = self.steps();
        let mut out = Vec::with_capacity(x.len());
        for b in x.chunks_exact(block) {
            if block == Q8_BLOCK {
                let amax = b.iter().fold(0f64, |m, v| m.max(v.abs()));
                let mul = if amax > 0.0 { steps / amax } else { 0.0 };
                let d = f16_to_f32(f32_to_f16((amax / steps) as f32)) as f64;
                out.extend(b.iter().map(|v| d * (v * mul).round_ties_even()));
            } else {
                let max = b.iter().fold(0f64, |m, &v| if v.abs() > m.abs() { v } else { m });
                let iscale = if max == 0.0 { 0.0 } else { -steps / max };
                out.extend(b.iter().map(|v| if max == 0.0 { 0.0 } else { (iscale * v).round_ties_even().min(steps) / iscale }));
            }
        }
        out
    }

    /// A value llama.cpp keeps as f16 from one token to the next.
    pub fn kept(&self, x: f64) -> f64 {
        match self.rounding {
            Rounding::None => x,
            Rounding::Llama | Rounding::Steps(_) | Rounding::Engine => f16_to_f32(f32_to_f16(x as f32)) as f64,
        }
    }

    pub fn mv_q8(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in && w.fmt == Format::Q8_0);
        self.product_q8(w, &self.act(x, Q8_BLOCK))
    }

    /// The product in a mix. Those of the draft block are not Q8_0 in every file.
    pub fn mv_mix(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        let q8 = w.fmt == Format::Q8_0;
        if self.rounding != Rounding::Engine {
            return if q8 { self.mv_q8(w, x) } else { self.mv_k(w, x) };
        }
        let mut rounded = Vec::with_capacity(x.len());
        for b in x.as_chunks::<Q8_BLOCK>().0 {
            let step = b.iter().fold(0f64, |m, v| m.max(v.abs())) / 32639.0;
            rounded.extend(b.iter().map(|v| if step > 0.0 { step * (v / step).round_ties_even() } else { 0.0 }));
        }
        if q8 {
            self.product_q8(w, &rounded)
        } else {
            self.product_k(w, &rounded)
        }
    }

    fn product_q8(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in && w.fmt == Format::Q8_0);
        par(w.n_out, self.spread, |r| {
            let mut sum = 0f64;
            for (block, xb) in w.row(r).as_chunks::<Q8_BLOCK_BYTES>().0.iter().zip(x.as_chunks::<Q8_BLOCK>().0) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]])) as f64;
                sum += d * sum_of(&block[2..], xb, |v| (v as i8) as f64);
            }
            sum
        })
    }

    /// A product with an MXFP4 matrix; llama.cpp rounds its input as that of a Q8_0 one.
    pub fn mv_mx(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in && w.fmt == Format::Mxfp4);
        let x = self.act(x, Q8_BLOCK);
        par(w.n_out, self.spread, |r| {
            let mut sum = 0f64;
            for (block, xb) in w.row(r).as_chunks::<17>().0.iter().zip(x.as_chunks::<Q8_BLOCK>().0) {
                let (d, values) = mxfp4_block(block);
                sum += d * sum_of(&values, xb, |v| v as f64);
            }
            sum
        })
    }

    pub fn mv_k(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        self.product_k(w, &self.act(x, K_BLOCK))
    }

    fn product_k(&self, w: &Matrix, x: &[f64]) -> Vec<f64> {
        assert!(x.len() == w.n_in);
        // for the minimums, one per 32 values
        let sums: Vec<f64> = x.as_chunks::<32>().0.iter().map(|b| b.iter().sum()).collect();
        par(w.n_out, self.spread, |r| {
            let mut sum = 0f64;
            for ((block, xb), sums) in w.k_blocks(r).zip(x.as_chunks::<K_BLOCK>().0).zip(sums.as_chunks::<8>().0) {
                sum += block.d as f64 * sum_of(&block.ints, xb, |v| v as f64);
                sum -= block.dmin as f64 * sum_of(&block.mins, sums, |v| v as f64);
            }
            sum
        })
    }

    /// A product with a matrix of floats; llama.cpp rounds the input of a BF16 matrix to BF16.
    pub fn mv_f(&self, w: &[f32], x: &[f64], bf16: bool) -> Vec<f64> {
        let n = x.len();
        let x: Vec<f64> =
            if bf16 && self.rounding != Rounding::None { x.iter().map(|v| crate::quant::to_bf16(*v as f32) as f64).collect() } else { x.to_vec() };
        par(w.len() / n, self.spread, |r| sum_of(&w[r * n..(r + 1) * n], &x, |v| v as f64))
    }
}

pub fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|x| *x as f32).collect()
}

/// `v` as f32, and `v` itself rounded to that.
pub fn round_f32(v: &mut [f64]) -> Vec<f32> {
    v.iter_mut().for_each(|x| *x = *x as f32 as f64);
    to_f32(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_products_have_the_bits_of_single_ones() {
        const N: usize = 96;
        // no whole number of fours
        const ROWS_OF: usize = 10;
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        // more than go at once
        let xs: Vec<Vec<f64>> = (0..67).map(|_| (0..N).map(|_| (f64::from(next()) - 127.3) * f64::from(next())).collect()).collect();
        for (fmt, bytes) in [(Format::Q8_0, Q8_BLOCK_BYTES), (Format::Mxfp4, 17)] {
            let mut data: Vec<u8> = (0..ROWS_OF * N / Q8_BLOCK * bytes).map(|_| next()).collect();
            // scales as files have them
            data.chunks_exact_mut(bytes).for_each(|b| if fmt == Format::Q8_0 { b[1] = 0x14 | b[1] & 3 } else { b[0] = 115 + b[0] % 9 });
            let w = Matrix { data: &data, fmt, n_in: N, n_out: ROWS_OF };
            for rounding in [Rounding::None, Rounding::Llama, Rounding::Engine, Rounding::Steps(125), Rounding::Steps(200)] {
                let math = Math { rounding, spread: false };
                let many = math.many(&w, &xs.iter().map(Vec::as_slice).collect::<Vec<_>>());
                for (x, got) in xs.iter().zip(&many) {
                    let want = if fmt == Format::Q8_0 { math.mv_q8(&w, x) } else { math.mv_mx(&w, x) };
                    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits() && *a != 0.0), "{got:?} {want:?}");
                }
            }
        }
    }

    #[test]
    fn other_steps_round_as_finely() {
        let x: Vec<f64> = (0..K_BLOCK).map(|i| (i as f64 * 0.7).sin()).collect();
        let run = |rounding, block| Math { rounding, spread: false }.act(&x, block);
        for block in [Q8_BLOCK, K_BLOCK] {
            assert!(run(Rounding::Llama, block) == run(Rounding::Steps(127), block));
            let other = run(Rounding::Steps(125), block);
            assert!(other != run(Rounding::Llama, block));
            // half a step, and what the f16 of the step itself adds
            assert!(x.iter().zip(&other).all(|(a, b)| (a - b).abs() < 0.51 / 125.0 + 1e-3 * a.abs()));
        }
    }

    #[test]
    fn side_by_side_sums_take_every_value_once() {
        for n in 0..40 {
            let a: Vec<i32> = (0..n).map(|i| i * 3 - 20).collect();
            let b: Vec<f64> = (0..n).map(|i| f64::from(i * i % 17 - 5)).collect();
            // whole numbers this small add up exactly in any order
            let plain: f64 = a.iter().zip(&b).map(|(x, y)| f64::from(*x) * y).sum();
            assert_eq!(sum_of(&a, &b, f64::from), plain, "{n} values");
        }
    }
}
