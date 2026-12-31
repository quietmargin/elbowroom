//! Wrappers of `kernels/products.hip`: matrix products that are not over experts, and the weights regrouped for them.

use super::args::{args, NULL};
use super::memory::DevBuf;
use super::{need, Gpu, Kernel};
use crate::quant::{half, q45k_values, q6k_values, Format, Matrix, K_BLOCK};

/// The Q8_0 products on regrouped weights: for many tokens with 1 or 2 groups of 16 a wave, and for at most 16
/// tokens; `glu` the same for a gate and up pair.
pub(super) struct Mvg {
    plain: [Kernel; 3],
    glu: [Kernel; 3],
    wide: [Kernel; 3],
    parts: Kernel,
}

/// Bytes of a record of regrouped weights (16 rows of one block of 32) from Q8_0, Q6_K and Q5_K, and the blocks of a
/// segment of a sum.
pub(super) const Q8G_REC: usize = 544;

const Q6G_REC: usize = 640;

const Q5G_REC: usize = 608;

/// The products on regrouped weights: plain, a gate and an up matrix in one, or with x in 16 bits.
#[derive(Clone, Copy, PartialEq)]
enum MvgKind {
    Plain,
    Glu,
    Wide,
}

/// The records of the three formats; their sizes differ, which tells them apart.
const RECORDS: [(usize, &str); 3] = [(Q8G_REC, "q8_0"), (Q6G_REC, "q6_k"), (Q5G_REC, "q5_k")];

pub(super) const Q8G_SEG: usize = 8;

/// The rows of matrices in one format (Q8_0, Q6_K or Q5_K), one matrix after the other, in the form the elb_mvg*
/// kernels read: per group of 16 rows and block of 32 values the 16 scales, for Q6_K those of the first 16 values and
/// then those of the others, for Q5_K the four numbers that make a scale and a minimum, then the 16 rows' values. Rows
/// past the last are zero.
pub fn regroup(mats: &[&Matrix]) -> Vec<u8> {
    let (fmt, n_in) = (mats[0].fmt, mats[0].n_in);
    assert!(mats.iter().all(|m| m.fmt == fmt && m.n_in == n_in), "regroup: matrices of two kinds");
    regroup_rows(&mats.iter().flat_map(|m| (0..m.n_out).map(|r| m.row(r))).collect::<Vec<_>>(), fmt, n_in)
}

/// `regroup` of a gate and an up matrix for `mvg_glu_q8_0`: 4 gate rows, then the 4 up rows of the same indices, and
/// so on.
pub fn regroup_glu(gate: &Matrix, up: &Matrix) -> Vec<u8> {
    assert!((gate.fmt, gate.n_in, gate.n_out) == (up.fmt, up.n_in, up.n_out) && gate.n_out.is_multiple_of(4), "regroup_glu: the matrices do not pair");
    let rows: Vec<&[u8]> = (0..gate.n_out).step_by(4).flat_map(|r| [gate, up].into_iter().flat_map(move |m| (r..r + 4).map(|r| m.row(r)))).collect();
    regroup_rows(&rows, gate.fmt, gate.n_in)
}

/// Bytes of a record in `len` bytes of regrouped weights with `blocks` records, which tells the forms apart.
fn regrouped(len: usize, blocks: usize) -> Result<usize, String> {
    RECORDS.into_iter().map(|r| r.0).find(|rec| len == blocks * rec).ok_or_else(|| "regrouped weights: size mismatch".into())
}

fn regroup_rows(rows: &[&[u8]], fmt: Format, n_in: usize) -> Vec<u8> {
    let rec = match fmt {
        Format::Q8_0 => Q8G_REC,
        Format::Q6K => Q6G_REC,
        Format::Q5K => Q5G_REC,
        _ => panic!("regroup: not for {fmt:?}"),
    };
    assert!(n_in.is_multiple_of(fmt.block()), "regroup: not whole blocks");
    let n_blk = n_in / 32;
    let mut out = vec![0u8; rows.len().div_ceil(16) * n_blk * rec];
    for (r, row) in rows.iter().enumerate() {
        let (first, r) = (r / 16 * n_blk * rec, r % 16);
        if fmt == Format::Q6K {
            for (k, blk) in row.chunks_exact(fmt.bytes(K_BLOCK)).enumerate() {
                for (b, q) in q6k_values(blk).as_chunks::<32>().0.iter().enumerate() {
                    let to = &mut out[first + (k * 8 + b) * rec..][..rec];
                    for s in 0..2 {
                        let scale = half(blk, 208) * (blk[192 + 2 * b + s] as i8) as f32;
                        to[s * 64 + r * 4..][..4].copy_from_slice(&scale.to_le_bytes());
                    }
                    to[128 + r * 32..][..32].iter_mut().zip(q).for_each(|(o, q)| *o = *q as u8);
                }
            }
        } else if fmt == Format::Q5K {
            for (k, blk) in row.chunks_exact(fmt.bytes(K_BLOCK)).enumerate() {
                let (values, scales) = q45k_values(blk);
                for (b, (q, (scale, min))) in values.as_chunks::<32>().0.iter().zip(scales).enumerate() {
                    let to = &mut out[first + (k * 8 + b) * rec..][..rec];
                    to[r * 2..][..2].copy_from_slice(&blk[..2]);
                    to[32 + r * 2..][..2].copy_from_slice(&blk[2..4]);
                    (to[64 + r], to[80 + r]) = (scale, min);
                    to[96 + r * 32..][..32].copy_from_slice(q);
                }
            }
        } else {
            for (b, blk) in row.as_chunks::<34>().0.iter().enumerate() {
                let to = &mut out[first + b * rec..][..rec];
                to[r * 2..][..2].copy_from_slice(&blk[..2]);
                to[32 + r * 32..][..32].copy_from_slice(&blk[2..]);
            }
        }
    }
    out
}

/// The kernels of the float products for many tokens and the scratch for an input rounded to BF16.
pub(super) struct Fl {
    mvt48_f32: Kernel,
    to_bf16: Kernel,
    mvm1_bf16: Kernel,
    mvm4_bf16: Kernel,
    xb: DevBuf<u16>,
}

/// The fewest tokens for elb_mvm4_bf16; below it elb_mvm1_bf16 does less work.
const MVM4_MIN: usize = 48;

/// The kernels and scratch memory of the Q8_0 product with the matrix instruction.
pub(super) struct Mvt {
    kernels: Vec<Kernel>,
    xd_t: Kernel,
    xdt: DevBuf<f32>,
    pub(super) part: DevBuf<f32>,
}

/// The kinds of `elb_mvt*_q8_0`: the blocks of a leaf and the leaves of a slice.
const MVT_KINDS: [(usize, usize); 4] = [(1, 8), (1, 16), (2, 8), (4, 4)];

/// The most tokens of one launch of `elb_mvt*_q8_0`, and the floats of its `part`.
const MVT_RUN: usize = 256;

pub(super) const MVT_PART: usize = 4 << 20;

/// The kind of `elb_mvt*_q8_0` for a product, if it is faster there than the wide kernel (timed on gfx1201).
pub fn mvt_kind(n_in: usize, n_out: usize, n_tok: usize) -> Option<usize> {
    if !n_out.is_multiple_of(16) {
        return None;
    }
    let (kind, least) = match n_in {
        256 if n_out >= 1024 => (0, 16),
        512 if n_out >= 1024 => (1, 16),
        2048 if n_out >= 2048 => (2, 64),
        2048 if n_out >= 1024 => (2, 128),
        4096 if n_out >= 2048 => (3, 128),
        _ => return None,
    };
    (n_tok >= least).then_some(kind)
}

/// Runs the self-test kernel and checks every output value.
/// The wide Q8_0 product kernel for rows of `n_in` values, `rows` of them per wave: 1, 2 or 4, with more than 4,096 values 1 or 2.
pub fn mvw_name(n_in: usize, rows: usize) -> String {
    format!(
        "elb_mvw{}r{rows}_q8_0",
        if n_in <= 1024 {
            1
        } else if n_in <= 2048 {
            2
        } else if n_in <= 4096 {
            4
        } else {
            8
        }
    )
}

impl Gpu {
    /// elb_quant_q8_0(const float * x, int n_blk, int8_t * q, float * d)
    /// Quantizes the first `n` values of `x`.
    pub fn quant_q8_0(&self, k: &Kernel, x: &DevBuf<f32>, n: usize, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        need(n.is_multiple_of(32) && n <= x.len && n <= q.len && n / 32 <= d.len, "quant_q8_0: size mismatch")?;
        let n_blk = (n / 32) as i32;
        // SAFETY: the parameters of elb_quant_q8_0 in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![x.arg(), n_blk, q.arg(), d.arg()]) }
    }

    /// elb_mv_q8_0(const uint8_t * W, const int8_t * xq, const float * xd, float * y, int n_in, int n_out, float scale,
    ///             int silu_rows, int n_tok, int x_stride, int y_stride)
    pub fn mv_q8_0_n(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        self.mv_q8_0_q(k, w, n_in, n_out, xq, xd, y, scale, silu_rows, n_tok, x_stride, y_stride, None)
    }

    /// elb_mv_q8_0_rows: y[i] = W[rows[i], :] . x for the first `n_rows` of `rows`; W has `n_out` rows.
    pub fn mv_q8_0_rows(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        rows: &DevBuf<i32>,
        n_rows: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n_in.is_multiple_of(32) && w.len == n_out * (n_in / 32 * 34), "mv_q8_0_rows: weight size mismatch")?;
        need(n_rows >= 1 && n_rows <= rows.len && xq.len >= n_in && xd.len >= n_in / 32 && y.len >= n_rows, "mv_q8_0_rows: size mismatch")?;
        let (nr, ni) = (n_rows as i32, n_in as i32);
        self.check_range("mv_q8_0_rows: row", rows, n_rows, n_out)?;
        // SAFETY: the parameters of elb_mv_q8_0_rows in order, sizes checked above; the row numbers are the caller's part.
        unsafe { self.launch(k, (n_rows as u32).div_ceil(32), 1024, &args![w.arg(), rows.arg(), nr, xq.arg(), xd.arg(), y.arg(), ni]) }
    }

    /// `mv_q8_0_n` that also writes the complete blocks of 32 rows of y quantized for a Q8_0 product, to `yq`.
    pub fn mv_q8_0_q(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
        yq: Option<(&DevBuf<i8>, &DevBuf<f32>)>,
    ) -> Result<(), String> {
        need(n_in.is_multiple_of(32) && w.len == n_out * (n_in / 32 * 34), "mv_q8_0: weight size mismatch")?;
        need(n_tok >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in && y_stride >= n_out, "mv_q8_0: bad strides")?;
        let last = n_tok - 1;
        need(xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32 && y.len >= last * y_stride + n_out, "mv_q8_0: vector size mismatch")?;
        let (n_in, n_out_i, silu) = (n_in as i32, n_out as i32, silu_rows as i32);
        let (nt, xs, ys) = (n_tok as i32, x_stride as i32, y_stride as i32);
        if let Some((q, d)) = yq {
            need(y_stride.is_multiple_of(32) && q.len >= n_tok * y_stride && d.len >= n_tok * y_stride / 32, "mv_q8_0: quantized output too small")?;
        }
        let (yq_p, yd_p) = yq.map_or((NULL, NULL), |(q, d)| (q.arg(), d.arg()));
        let grid = (n_tok.div_ceil(4) * n_out.div_ceil(32)) as u32;
        // SAFETY: the parameters of elb_mv_q8_0 in order, sizes checked above.
        unsafe { self.launch(k, grid, 1024, &args![w.arg(), xq.arg(), xd.arg(), y.arg(), n_in, n_out_i, scale, silu, nt, xs, ys, yq_p, yd_p]) }
    }

    /// y[t][r] = scale * (W[r, :] . x[t]) for `n_tok` tokens, rows below `silu_rows` with SiLU after the scale. `w`
    /// is from `regroup` and has `n_out` rows; x is as `quant_q8_0` writes it. The same bits for any number
    /// of tokens.
    pub fn mvg_q8_0(
        &self,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        need(y_stride >= n_out && n_tok >= 1 && y.len >= (n_tok - 1) * y_stride + n_out, "mvg_q8_0: output too small")?;
        self.mvg_launch(MvgKind::Plain, w, n_in, n_out, xq, xd, y, scale, silu_rows, n_tok, x_stride, y_stride)
    }

    /// Activations in 16 bits for `mvg_q16`: `q` has two bytes a value.
    pub fn quant_q16(&self, k: &Kernel, x: &DevBuf<f32>, n: usize, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        need(n.is_multiple_of(32) && n <= x.len && 2 * n <= q.len && n / 32 <= d.len, "quant_q16: size mismatch")?;
        // SAFETY: the parameters of elb_quant_q16 in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![x.arg(), (n / 32) as i32, q.arg(), d.arg()]) }
    }

    /// `mvg_q8_0` for x as `quant_q16` writes it: more exact, and dearer when many tokens are read at once.
    pub fn mvg_q16(
        &self,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        need(y_stride >= n_out && n_tok >= 1 && y.len >= (n_tok - 1) * y_stride + n_out, "mvg_q16: output too small")?;
        self.mvg_launch(MvgKind::Wide, w, n_in, n_out, xq, xd, y, scale, silu_rows, n_tok, x_stride, y_stride)
    }

    /// `mvg_q8_0` with scale 1 for two or three matrices of one x that lie end to end in `w`: `parts` has each
    /// one's output, rows and output stride. At most 16 tokens go in one launch if every matrix but the last has
    /// its rows in 16s; ELBOW_NO_MERGE: a launch each. The same bits.
    pub fn mvg_q8_0_parts(
        &self,
        w: &DevBuf<u8>,
        n_in: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        parts: &[(&DevBuf<f32>, usize, usize)],
        n_tok: usize,
        x_stride: usize,
    ) -> Result<(), String> {
        need((2..=3).contains(&parts.len()), "mvg_q8_0_parts: two or three matrices")?;
        let blocks = |rows: usize| rows.div_ceil(16) * (n_in / 32);
        let bytes = regrouped(w.len, parts.iter().map(|p| blocks(p.1)).sum())?;
        let rec = |rows: usize| blocks(rows) * bytes;
        let merged = n_tok <= 16 && !self.merge_off && parts[..parts.len() - 1].iter().all(|p| p.1 % 16 == 0);
        if !merged {
            let mut at = 0;
            for &(y, rows, stride) in parts {
                self.mvg_q8_0(&w.slice(at, rec(rows)), n_in, rows, xq, xd, y, 1.0, 0, n_tok, x_stride, stride)?;
                at += rec(rows);
            }
            return Ok(());
        }
        let n_out: usize = parts.iter().map(|p| p.1).sum();
        need(n_in.is_multiple_of(32 * Q8G_SEG) && n_in <= 1024 * Q8G_SEG && w.len == rec(n_out), "mvg_q8_0_parts: weight size mismatch")?;
        need(n_tok >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in, "mvg_q8_0_parts: bad stride")?;
        let last = n_tok - 1;
        need(xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32, "mvg_q8_0_parts: vector size mismatch")?;
        need(parts.iter().all(|&(y, rows, stride)| stride >= rows && y.len >= last * stride + rows), "mvg_q8_0_parts: output too small")?;
        let (r1, r2) = (parts[0].1, if parts.len() == 3 { parts[0].1 + parts[1].1 } else { n_out });
        // with two matrices no row is past r2: there is no third output
        let (y2, stride2) = parts.get(2).map_or((NULL, 0), |p| (p.0.arg(), p.2));
        let held = self.mvg_held(bytes)?;
        let k = &held.as_ref().expect("`mvg_held` fills it").parts;
        let a = args![
            w.arg(),
            xq.arg(),
            xd.arg(),
            parts[0].0.arg(),
            parts[1].0.arg(),
            y2,
            n_in as i32,
            r1 as i32,
            r2 as i32,
            n_out as i32,
            n_tok as i32,
            x_stride as i32,
            parts[0].2 as i32,
            parts[1].2 as i32,
            stride2 as i32
        ];
        // SAFETY: the parameters of elb_mvgsp_* in order, sizes checked above.
        unsafe { self.launch(k, n_out.div_ceil(16) as u32, (n_in / Q8G_SEG) as u32, &a) }
    }

    /// out[t] = silu(Wg . x[t]) * (Wu . x[t]) for `n_tok` tokens: [n_tok][n_ff]. `w` is from `regroup_glu`.
    pub fn mvg_glu_q8_0(
        &self,
        w: &DevBuf<u8>,
        n_in: usize,
        n_ff: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        out: &DevBuf<f32>,
        n_tok: usize,
        x_stride: usize,
    ) -> Result<(), String> {
        need(n_ff.is_multiple_of(8) && out.len >= n_tok * n_ff, "mvg_glu_q8_0: output too small")?;
        self.mvg_launch(MvgKind::Glu, w, n_in, 2 * n_ff, xq, xd, out, 1.0, 0, n_tok, x_stride, n_ff)
    }

    /// The kernels for records of `bytes`, see `regrouped`.
    fn mvg_held(&self, bytes: usize) -> Result<std::cell::RefMut<'_, Option<Mvg>>, String> {
        let i = RECORDS.iter().position(|r| r.0 == bytes).ok_or("regrouped weights: no such record")?;
        let mut held = self.mvg[i].borrow_mut();
        if held.is_none() {
            let fmt = RECORDS[i].1;
            let three = |tag: &str| -> Result<[Kernel; 3], String> {
                Ok([
                    self.kernel(&format!("elb_mvg1{tag}_{fmt}"))?,
                    self.kernel(&format!("elb_mvg2{tag}_{fmt}"))?,
                    self.kernel(&format!("elb_mvgs{tag}_{fmt}"))?,
                ])
            };
            *held = Some(Mvg { plain: three("")?, glu: three("_glu")?, wide: three("_wide")?, parts: self.kernel(&format!("elb_mvgsp_{fmt}"))? });
        }
        Ok(held)
    }

    fn mvg_launch(
        &self,
        kind: MvgKind,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        let (n_blk, n_rg) = (n_in / 32, n_out.div_ceil(16));
        need(n_in.is_multiple_of(32 * Q8G_SEG) && n_in <= 1024 * Q8G_SEG, "mvg_q8_0: bad row length")?;
        let bytes = regrouped(w.len, n_rg * n_blk)?;
        need(n_tok >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in, "mvg_q8_0: bad stride")?;
        let last = n_tok - 1;
        let per_value = if kind == MvgKind::Wide { 2 } else { 1 };
        need(xq.len >= per_value * (last * x_stride + n_in) && xd.len >= (last * x_stride + n_in) / 32, "mvg_q8_0: vector size mismatch")?;
        let held = self.mvg_held(bytes)?;
        let k = held.as_ref().expect("`mvg_held` fills it");
        let k = match kind {
            MvgKind::Plain => &k.plain,
            MvgKind::Glu => &k.glu,
            MvgKind::Wide => &k.wide,
        };
        let (ni, no, silu, nt, xs, ys) = (n_in as i32, n_out as i32, silu_rows as i32, n_tok as i32, x_stride as i32, y_stride as i32);
        let a = args![w.arg(), xq.arg(), xd.arg(), y.arg(), ni, no, scale, silu, nt, xs, ys];
        let (groups, row_blocks) = (n_tok.div_ceil(16), n_rg.div_ceil(32));
        // one block has room for 32 groups of rows: with fewer its waves would stand idle, so a row is shared out too
        let few_rows = kind == MvgKind::Wide && n_rg < 32 && n_in > 32 * Q8G_SEG;
        if n_tok <= 16 || few_rows {
            // SAFETY: the parameters of elb_mvgs*_* in order, sizes checked above; those of _wide take more than 16 tokens.
            return unsafe { self.launch(&k[2], (n_rg * groups) as u32, (n_in / Q8G_SEG) as u32, &a) };
        }
        // two groups of tokens a wave where that leaves the device 32 blocks (timed on gfx1201)
        let ng = if groups.div_ceil(2) * row_blocks >= 32 { 2 } else { 1 };
        // SAFETY: the parameters of elb_mvg1* and elb_mvg2* in order, sizes checked above.
        unsafe { self.launch(&k[ng - 1], (groups.div_ceil(ng) * row_blocks) as u32, 1024, &a) }
    }

    /// Gives back the scratch the BF16 products grew to; the next product makes its own. Waits for the device.
    pub fn trim_float_scratch(&self) -> Result<(), String> {
        self.sync()?;
        if let Some(fl) = self.fl.borrow_mut().as_mut() {
            fl.xb = self.alloc(16)?;
        }
        Ok(())
    }

    fn fl_held(&self) -> Result<std::cell::RefMut<'_, Option<Fl>>, String> {
        let mut held = self.fl.borrow_mut();
        if held.is_none() {
            *held = Some(Fl {
                mvt48_f32: self.kernel("elb_mvt48_f32")?,
                to_bf16: self.kernel("elb_to_bf16")?,
                mvm1_bf16: self.kernel("elb_mvm1_bf16")?,
                mvm4_bf16: self.kernel("elb_mvm4_bf16")?,
                xb: self.alloc(16)?,
            });
        }
        Ok(held)
    }

    pub(super) fn mvt_held(&self) -> Result<std::cell::RefMut<'_, Option<Mvt>>, String> {
        let mut held = self.mvt.borrow_mut();
        if held.is_none() {
            *held = Some(Mvt {
                kernels: MVT_KINDS.iter().map(|(nbv, m)| self.kernel(&format!("elb_mvt{nbv}m{m}_q8_0"))).collect::<Result<_, _>>()?,
                xd_t: self.kernel("elb_xd_t")?,
                xdt: self.alloc(129 * MVT_RUN)?,
                part: self.alloc(MVT_PART)?,
            });
        }
        Ok(held)
    }

    /// The product of `mvw_q8_0_wide` with elb_mvt*_q8_0, the same bits: `kind` is from `mvt_kind`. The tokens go in
    /// runs that `part` has room for; each run first gets its scales as elb_xd_t writes them.
    pub fn mvt_q8_0(
        &self,
        kind: usize,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        let (nbv, m) = MVT_KINDS[kind];
        let n_blk = n_in / 32;
        need(n_in.is_multiple_of(32) && n_out.is_multiple_of(16) && w.len == n_out * n_blk * 34, "mvt_q8_0: weight size mismatch")?;
        need(
            n_blk.is_power_of_two() && n_blk >= nbv * m && (nbv == 1 || n_blk == 32 * nbv) && n_blk <= 32 * nbv,
            "mvt_q8_0: not the kind for this row length",
        )?;
        need(n_tok >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in && y_stride >= n_out, "mvt_q8_0: bad strides")?;
        let last = n_tok - 1;
        need(
            xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32 && y.len >= last * y_stride + n_out,
            "mvt_q8_0: vector size mismatch",
        )?;
        let levels = (n_blk / nbv / m).trailing_zeros() as usize;
        let run = if levels == 0 { MVT_RUN } else { (MVT_PART / (levels * n_out) / 16 * 16).min(MVT_RUN) };
        need(run >= 16 && n_blk * MVT_RUN + 16 <= 129 * MVT_RUN, "mvt_q8_0: the product is too large")?;
        let held = self.mvt_held()?;
        let s = held.as_ref().expect("`mvt_held` fills it");
        let (ni, no, silu, xs, ys) = (n_in as i32, n_out as i32, silu_rows as i32, x_stride as i32, y_stride as i32);
        let row_blocks = n_out.div_ceil(512);
        let mut t0 = 0;
        while t0 < n_tok {
            let nt = run.min(n_tok - t0);
            let groups = nt.div_ceil(16);
            // as many groups a wave as leave the device 32 blocks, 8 at most
            let mut chunk = 8;
            while chunk > 1 && row_blocks * groups.div_ceil(chunk) < 32 {
                chunk /= 2;
            }
            let (xq0, xd0, y0) = (xq.slice(t0 * x_stride, n_in), xd.slice(t0 * x_stride / 32, n_blk), y.slice(t0 * y_stride, n_out));
            let (nti, nb, st, ch) = (nt as i32, n_blk as i32, (x_stride / 32) as i32, chunk as i32);
            // SAFETY: the parameters of elb_xd_t and elb_mvt*_q8_0 in order, sizes checked above.
            unsafe {
                self.launch(&s.xd_t, (n_blk * nt).div_ceil(256) as u32, 256, &args![xd0.arg(), st, nb, nti, s.xdt.arg()])?;
                let grid = (row_blocks * groups.div_ceil(chunk)) as u32;
                self.launch(
                    &s.kernels[kind],
                    grid,
                    1024,
                    &args![w.arg(), xq0.arg(), s.xdt.arg(), y0.arg(), s.part.arg(), ni, no, scale, silu, nti, xs, ys, ch],
                )?;
            }
            t0 += nt;
        }
        Ok(())
    }

    /// elb_mvw*_q8_0: `mv_q8_0_n` with a row read once per `chunk` tokens and a token's values once per `rows`
    /// rows. `k` is the kernel for this `n_in` and `rows`, see `mvw_name`.
    pub fn mvw_q8_0_wide(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
        chunk: usize,
        rows: usize,
    ) -> Result<(), String> {
        need(n_in.is_multiple_of(32) && n_in <= 8192 && w.len == n_out * (n_in / 32 * 34), "mvw_q8_0: weight size mismatch")?;
        need(n_tok >= 1 && chunk >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in && y_stride >= n_out, "mvw_q8_0: bad strides")?;
        let last = n_tok - 1;
        need(
            xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32 && y.len >= last * y_stride + n_out,
            "mvw_q8_0: vector size mismatch",
        )?;
        let (n_in, n_out_i, silu) = (n_in as i32, n_out as i32, silu_rows as i32);
        let (nt, xs, ys, ch) = (n_tok as i32, x_stride as i32, y_stride as i32, chunk as i32);
        let grid = (n_tok.div_ceil(chunk) * n_out.div_ceil(32 * rows)) as u32;
        // SAFETY: the parameters of elb_mvw*_q8_0 in order, sizes checked above.
        unsafe { self.launch(k, grid, 1024, &args![w.arg(), xq.arg(), xd.arg(), y.arg(), n_in, n_out_i, scale, silu, nt, xs, ys, ch]) }
    }

    /// `mv_f32_n` for two matrices of one x, `k2` is elb_mv2_f32: one launch for fewer than 8 tokens, else and with
    /// ELBOW_NO_MERGE a launch each. The same bits.
    pub fn mv2_f32_n(
        &self,
        k: &Kernel,
        k2: &Kernel,
        w0: &DevBuf<f32>,
        w1: &DevBuf<f32>,
        x: &DevBuf<f32>,
        y0: &DevBuf<f32>,
        y1: &DevBuf<f32>,
        n_tok: usize,
    ) -> Result<(), String> {
        if n_tok >= 8 || self.merge_off || self.fl_slow {
            self.mv_f32_n(k, w0, x, y0, n_tok)?;
            return self.mv_f32_n(k, w1, x, y1, n_tok);
        }
        need(n_tok >= 1 && x.len.is_multiple_of(n_tok) && y0.len.is_multiple_of(n_tok) && y1.len.is_multiple_of(n_tok), "mv2_f32: size mismatch")?;
        let (n_in, r1, r2) = (x.len / n_tok, y0.len / n_tok, y1.len / n_tok);
        need(n_in > 0 && w0.len == n_in * r1 && w1.len == n_in * r2, "mv2_f32: size mismatch")?;
        let grid = (n_tok * (r1 + r2).div_ceil(32)) as u32;
        // SAFETY: the parameters of elb_mv2_f32 in order, sizes checked above.
        unsafe { self.launch(k2, grid, 1024, &args![w0.arg(), w1.arg(), x.arg(), y0.arg(), y1.arg(), n_in as i32, r1 as i32, (r1 + r2) as i32, n_tok as i32]) }
    }

    /// elb_mv_f32(const float * W, const float * x, float * y, int n_in, int n_out, int n_tok)
    /// x is [n_tok][n_in], y is [n_tok][n_out].
    pub fn mv_f32_n(&self, k: &Kernel, w: &DevBuf<f32>, x: &DevBuf<f32>, y: &DevBuf<f32>, n_tok: usize) -> Result<(), String> {
        need(n_tok >= 1 && x.len.is_multiple_of(n_tok) && y.len.is_multiple_of(n_tok), "mv_f32: size mismatch")?;
        let (n_in, n_out) = (x.len / n_tok, y.len / n_tok);
        need(n_in > 0 && w.len == n_in * n_out, "mv_f32: size mismatch")?;
        let (ni, no, nt) = (n_in as i32, n_out as i32, n_tok as i32);
        // the same bits with fewer loads; ELBOW_FLOAT_SLOW keeps the kernels of before for float products
        if !self.fl_slow && n_tok >= 8 && n_out % 4 == 0 {
            let held = self.fl_held()?;
            let grid = (n_tok.div_ceil(8) * n_out.div_ceil(128)) as u32;
            // SAFETY: the parameters of elb_mvt48_f32 in order, sizes checked above.
            return unsafe { self.launch(&held.as_ref().expect("`fl_held` fills it").mvt48_f32, grid, 1024, &args![w.arg(), x.arg(), y.arg(), ni, no, nt]) };
        }
        // SAFETY: the parameters of elb_mv_f32 in order, sizes checked above.
        unsafe { self.launch(k, (n_tok * n_out.div_ceil(32)) as u32, 1024, &args![w.arg(), x.arg(), y.arg(), ni, no, nt]) }
    }

    /// elb_mv_bf16(const uint16_t * W, const float * x, float * y, int n_in, int n_out)
    pub fn mv_bf16(&self, k: &Kernel, w: &DevBuf<u16>, x: &DevBuf<f32>, y: &DevBuf<f32>) -> Result<(), String> {
        self.mv_bf16_n(k, w, x, y, 1)
    }

    /// x is [t][n_in], y is [t][n_out].
    pub fn mv_bf16_n(&self, k: &Kernel, w: &DevBuf<u16>, x: &DevBuf<f32>, y: &DevBuf<f32>, t: usize) -> Result<(), String> {
        need(t >= 1 && x.len.is_multiple_of(t) && y.len.is_multiple_of(t), "mv_bf16: size mismatch")?;
        let (n_in, n_out) = (x.len / t, y.len / t);
        need(n_in > 0 && w.len == n_in * n_out, "mv_bf16: size mismatch")?;
        let (ni, no) = (n_in as i32, n_out as i32);
        // with the float matrix instruction: another order of sums than elb_mv_bf16, the same for any `t`
        if !self.fl_slow && n_in % 16 == 0 && n_out % 16 == 0 {
            let mut held = self.fl_held()?;
            let fl = held.as_mut().expect("`fl_held` fills it");
            let nt = t as i32;
            if t < MVM4_MIN {
                let grid = (t.div_ceil(16) * n_out.div_ceil(512)) as u32;
                // SAFETY: the parameters of elb_mvm1_bf16 in order, sizes checked above.
                return unsafe { self.launch(&fl.mvm1_bf16, grid, 1024, &args![w.arg(), x.arg(), y.arg(), ni, no, nt]) };
            }
            if fl.xb.len < x.len {
                // kernels of the product before may still read the old scratch
                self.sync()?;
                fl.xb = self.alloc(x.len)?;
            }
            let n = x.len as i32;
            // SAFETY: the parameters of elb_to_bf16 in order, sizes checked above.
            unsafe { self.launch(&fl.to_bf16, (x.len as u32).div_ceil(256), 256, &args![x.arg(), fl.xb.arg(), n]) }?;
            let grid = (t.div_ceil(64) * n_out.div_ceil(512)) as u32;
            // SAFETY: the parameters of elb_mvm4_bf16 in order, sizes checked above.
            return unsafe { self.launch(&fl.mvm4_bf16, grid, 1024, &args![w.arg(), fl.xb.arg(), y.arg(), ni, no, nt]) };
        }
        // SAFETY: the parameters of elb_mv_bf16 in order, sizes checked above.
        unsafe { self.launch(k, (t * n_out.div_ceil(32)) as u32, 1024, &args![w.arg(), x.arg(), y.arg(), ni, no]) }
    }
}
