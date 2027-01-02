//! The image encoder of Mistral 5 Nano (`pixtral` in its mmproj file) in 64-bit arithmetic on the host: an image to the rows
//! that go to the language model. Slow; it is the reference for the kernels to come.
//!
//! The sizes, the resize and the order of the values follow mistral-common and Mistral's own encoder, and were compared with
//! llama.cpp's graph (`tools/mtmd/models/pixtral.cpp`), see `check-nano-vision`.

use crate::gguf::{Gguf, Value};
use crate::image::{decode_on_white, Prepare, Rgb};
use crate::math64::{dot, par_map, rms_norm};
use crate::quant::{f16_to_f32, f32_to_f16, to_bf16};

const TYPE_F32: u32 = 0;
const TYPE_BF16: u32 = 30;

/// How values are rounded on the way.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Rounding {
    None,
    /// As llama.cpp on the processor: the input of a BF16 matrix in BF16, keys and values in 16 bits, GELU by its table.
    /// Its sums in 32 bits are not followed.
    Llama,
}

/// What the file says about the size of images.
#[derive(Clone, Debug)]
pub struct Prep {
    pub patch: usize,
    pub merge: usize,
    /// the longest side in pixels
    pub longest: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Prep {
    /// The size an image is resized to: no side longer than `longest`, then each side up to a multiple of a cell's.
    pub fn target_size(&self, w: usize, h: usize) -> (usize, usize) {
        let ratio = w.max(h) as f64 / self.longest as f64;
        let side = |n: usize| {
            let n = if ratio > 1.0 { ((n as f64 / ratio).round_ties_even() as usize).max(1) } else { n };
            n.next_multiple_of(self.patch * self.merge)
        };
        (side(w), side(h))
    }

    /// The rows an image of this target size becomes: one a cell, and a break after each row of cells but the last.
    pub fn rows(&self, w: usize, h: usize) -> usize {
        let cell = self.patch * self.merge;
        (w / cell + 1) * (h / cell) - 1
    }

    /// The image in its target size, normalized: 3 values a pixel, row by row.
    pub fn pixels(&self, img: &Rgb, w: usize, h: usize) -> Vec<f32> {
        let mut px = resize(img, w, h);
        for p in px.as_chunks_mut::<3>().0 {
            for c in 0..3 {
                p[c] = (p[c] / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        px
    }
}

impl Prepare for Prep {
    fn decode(&self, file: &[u8]) -> Result<Rgb, String> {
        decode_on_white(file)
    }

    fn size(&self, w: usize, h: usize) -> (usize, usize) {
        self.target_size(w, h)
    }

    fn cell(&self) -> usize {
        self.patch * self.merge
    }

    fn rows(&self, w: usize, h: usize) -> usize {
        Prep::rows(self, w, h)
    }

    fn pixels(&self, img: &Rgb, w: usize, h: usize) -> Vec<f32> {
        Prep::pixels(self, img, w, h)
    }
}

/// For each output position four input positions and their weights: OpenCV's `INTER_CUBIC`, a = -0.75, the edge repeated.
/// No wider when the image shrinks, as OpenCV has it.
fn cubic(n_in: usize, n_out: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    let scale = n_in as f64 / n_out as f64;
    (0..n_out)
        .map(|i| {
            let pos = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let x = pos - pos.floor();
            let y = 1.0 - x;
            let near = |t: f32| ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
            let (w0, w1, w2) = (A * x * y * y, near(x), near(y));
            let at = std::array::from_fn(|j| (pos.floor() as i64 + j as i64 - 1).clamp(0, n_in as i64 - 1) as usize);
            (at, [w0, w1, w2, 1.0 - w0 - w1 - w2])
        })
        .collect()
}

/// Values of 0 to 255, and a little outside where the filter overshoots: neither rounded nor cut.
fn resize(src: &Rgb, w: usize, h: usize) -> Vec<f32> {
    if (w, h) == (src.w, src.h) {
        return src.px.iter().map(|v| f32::from(*v)).collect();
    }
    let (cols, rows) = (cubic(src.w, w), cubic(src.h, h));
    let mut out = Vec::with_capacity(w * h * 3);
    for (ys, wy) in &rows {
        for (xs, wx) in &cols {
            let mut rgb = [0f32; 3];
            for (y, wy) in ys.iter().zip(wy) {
                for (x, wx) in xs.iter().zip(wx) {
                    let p = &src.px[(y * src.w + x) * 3..][..3];
                    let weight = wx * wy;
                    rgb.iter_mut().zip(p).for_each(|(a, p)| *a += f32::from(*p) * weight);
                }
            }
            out.extend(rgb);
        }
    }
    out
}

/// A matrix in the file, row by row.
pub(super) struct Weights<'a> {
    pub(super) data: &'a [u8],
    pub(super) bf16: bool,
    n_in: usize,
    pub(super) n_out: usize,
}

impl Weights<'_> {
    fn row(&self, r: usize, to: &mut [f64]) {
        if self.bf16 {
            let b = self.data[r * self.n_in * 2..].as_chunks::<2>().0;
            to.iter_mut().zip(b).for_each(|(t, b)| *t = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16) as f64);
        } else {
            let b = self.data[r * self.n_in * 4..].as_chunks::<4>().0;
            to.iter_mut().zip(b).for_each(|(t, b)| *t = f32::from_le_bytes(*b) as f64);
        }
    }

    /// The product with every `n_in` values of `x`.
    fn times(&self, x: &[f64], rounding: Rounding) -> Vec<f64> {
        let rounded: Vec<f64>;
        let x = if self.bf16 && rounding == Rounding::Llama {
            rounded = x.iter().map(|v| to_bf16(*v as f32) as f64).collect();
            &rounded[..]
        } else {
            x
        };
        let n = x.len() / self.n_in;
        let sums = par_map(self.n_out, |r| {
            let mut w = vec![0f64; self.n_in];
            self.row(r, &mut w);
            x.chunks_exact(self.n_in).map(|x| dot(&w, x)).collect::<Vec<f64>>()
        });
        let mut out = vec![0f64; n * self.n_out];
        for (r, sums) in sums.iter().enumerate() {
            sums.iter().enumerate().for_each(|(t, s)| out[t * self.n_out + r] = *s);
        }
        out
    }
}

pub(super) struct Block<'a> {
    pub(super) norm1: Vec<f32>,
    pub(super) q: Weights<'a>,
    pub(super) k: Weights<'a>,
    pub(super) v: Weights<'a>,
    pub(super) out: Weights<'a>,
    pub(super) norm2: Vec<f32>,
    pub(super) gate: Weights<'a>,
    pub(super) up: Weights<'a>,
    pub(super) down: Weights<'a>,
}

pub struct Vision<'a> {
    pub prep: Prep,
    pub n_embd: usize,
    pub n_head: usize,
    pub(super) eps: f64,
    pub(super) base: f64,
    pub(super) patches: Weights<'a>,
    pub(super) pre_norm: Vec<f32>,
    pub(super) blocks: Vec<Block<'a>>,
    pub(super) merge_norm: Vec<f32>,
    pub(super) merge: Weights<'a>,
    pub(super) mm1: Weights<'a>,
    pub(super) mm2: Weights<'a>,
    pub(super) row_break: Vec<f32>,
}

fn weights<'a>(g: &'a Gguf, name: &str, dims: &[usize], n_out: usize) -> Result<Weights<'a>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("{name} is missing"))?;
    if t.dims.iter().map(|d| *d as usize).ne(dims.iter().copied()) {
        return Err(format!("{name}: dimensions {:?}, expected {dims:?}", t.dims));
    }
    if t.ty != TYPE_F32 && t.ty != TYPE_BF16 {
        return Err(format!("{name}: tensor type {} is not read", t.ty));
    }
    Ok(Weights { data: g.data(t), bf16: t.ty == TYPE_BF16, n_in: dims.iter().product::<usize>() / n_out, n_out })
}

fn vector(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let w = weights(g, name, &[n], 1)?;
    let mut v = vec![0f64; n];
    w.row(0, &mut v);
    Ok(v.iter().map(|v| *v as f32).collect())
}

fn gelu(x: f64, rounding: Rounding) -> f64 {
    let exact = |x: f64| 0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * x * (1.0 + 0.044715 * x * x)).tanh());
    let f16 = |x: f64| f16_to_f32(f32_to_f16(x as f32)) as f64;
    match rounding {
        Rounding::None => exact(x),
        Rounding::Llama if x <= -10.0 => 0.0,
        Rounding::Llama if x >= 10.0 => x,
        Rounding::Llama => f16(exact(f16(x))),
    }
}

/// The angle of each pair of a head of `dim` values: the pairs with an even step by the row of the patch, those with an odd
/// one by its column. The file has the two values of a pair next to each other, the pairs of the row first.
fn turns(dim: usize, row: usize, col: usize, base: f64) -> Vec<f64> {
    let angle = |pos: usize, step: usize| pos as f64 * base.powf(-2.0 * step as f64 / dim as f64);
    (0..dim / 4).map(|i| angle(row, 2 * i)).chain((0..dim / 4).map(|i| angle(col, 2 * i + 1))).collect()
}

fn rope(head: &mut [f64], turns: &[f64]) {
    for (pair, theta) in head.as_chunks_mut::<2>().0.iter_mut().zip(turns) {
        let [a, b] = *pair;
        *pair = [a * theta.cos() - b * theta.sin(), a * theta.sin() + b * theta.cos()];
    }
}

/// Every patch looks at every patch. `q`, `k` and `v` hold [patch][head][values]; so does the result.
fn attention(q: &[f64], k: &[f64], v: &[f64], n_embd: usize, n_head: usize) -> Vec<f64> {
    let d = n_embd / n_head;
    let rows = par_map(q.len() / n_embd, |t| {
        let mut out = vec![0f64; n_embd];
        for (h, out) in out.chunks_exact_mut(d).enumerate() {
            let at = |x: &'_ [f64], t: usize| -> std::ops::Range<usize> {
                debug_assert!(x.len() >= (t + 1) * n_embd);
                t * n_embd + h * d..t * n_embd + (h + 1) * d
            };
            let query = &q[at(q, t)];
            let mut p: Vec<f64> = (0..k.len() / n_embd).map(|s| dot(query, &k[at(k, s)]) / (d as f64).sqrt()).collect();
            let max = p.iter().fold(f64::NEG_INFINITY, |m, s| m.max(*s));
            p.iter_mut().for_each(|s| *s = (*s - max).exp());
            let sum: f64 = p.iter().sum();
            for (s, p) in p.iter().enumerate() {
                out.iter_mut().zip(&v[at(v, s)]).for_each(|(o, v)| *o += p / sum * v);
            }
        }
        out
    });
    rows.concat()
}

impl Vision<'_> {
    pub fn open(g: &Gguf) -> Result<Vision<'_>, String> {
        let text = |key: &str| g.meta.get(key).and_then(Value::as_str);
        let int = |key: &str| g.meta.get(key).and_then(Value::as_u64).map(|v| v as usize).filter(|v| *v > 0).ok_or_else(|| format!("{key} is missing"));
        let float = |key: &str| match g.meta.get(key) {
            Some(Value::F64(v)) => Ok(*v),
            _ => Err(format!("{key} is missing")),
        };
        let three = |key: &str| match g.meta.get(key) {
            Some(Value::Floats(v)) if v.len() == 3 => Ok([v[0] as f32, v[1] as f32, v[2] as f32]),
            _ => Err(format!("{key}: 3 floats expected")),
        };
        if text("clip.projector_type") != Some("pixtral") {
            return Err(format!("the projector type is {:?}, not \"pixtral\"", text("clip.projector_type")));
        }
        if text("clip.vision.image_resize_algo") != Some("bicubic_opencv") || g.meta.get("clip.use_silu").and_then(Value::as_bool) != Some(true) {
            return Err("only the resize \"bicubic_opencv\" and SiLU are built".to_string());
        }
        let (e, n_head, ff) = (int("clip.vision.embedding_length")?, int("clip.vision.attention.head_count")?, int("clip.vision.feed_forward_length")?);
        let (n_out, patch, merge) = (int("clip.vision.projection_dim")?, int("clip.vision.patch_size")?, int("clip.vision.spatial_merge_size")?);
        if e % n_head != 0 || !(e / n_head).is_multiple_of(4) {
            return Err(format!("width {e} with {n_head} heads: a head must hold a multiple of 4 values"));
        }
        let blocks = (0..int("clip.vision.block_count")?)
            .map(|l| {
                let name = |part: &str| format!("v.blk.{l}.{part}.weight");
                Ok(Block {
                    norm1: vector(g, &name("ln1"), e)?,
                    q: weights(g, &name("attn_q"), &[e, e], e)?,
                    k: weights(g, &name("attn_k"), &[e, e], e)?,
                    v: weights(g, &name("attn_v"), &[e, e], e)?,
                    out: weights(g, &name("attn_out"), &[e, e], e)?,
                    norm2: vector(g, &name("ln2"), e)?,
                    gate: weights(g, &name("ffn_gate"), &[e, ff], ff)?,
                    up: weights(g, &name("ffn_up"), &[e, ff], ff)?,
                    down: weights(g, &name("ffn_down"), &[ff, e], e)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        // 9 tensors a block and 7 others: one more would be a part that is not built
        if g.tensors.len() != 9 * blocks.len() + 7 {
            return Err(format!("{} tensors, expected {}", g.tensors.len(), 9 * blocks.len() + 7));
        }
        Ok(Vision {
            prep: Prep {
                patch,
                merge,
                longest: int("clip.vision.preproc_image_size")?,
                mean: three("clip.vision.image_mean")?,
                std: three("clip.vision.image_std")?,
            },
            n_embd: e,
            n_head,
            eps: float("clip.vision.attention.layer_norm_epsilon")?,
            base: float("clip.rope.freq_base")?,
            patches: weights(g, "v.patch_embd.weight", &[patch, patch, 3, e], e)?,
            pre_norm: vector(g, "v.pre_ln.weight", e)?,
            blocks,
            merge_norm: vector(g, "mm.input_norm.weight", e)?,
            merge: weights(g, "mm.patch_merger.weight", &[merge * merge * e, e], e)?,
            mm1: weights(g, "mm.1.weight", &[e, n_out], n_out)?,
            mm2: weights(g, "mm.2.weight", &[n_out, n_out], n_out)?,
            row_break: vector(g, "v.token_embd.img_break", n_out)?,
        })
    }

    /// Patches in a row and in a column of an image in a target size.
    pub(super) fn grid(&self, px: &[f32], w: usize, h: usize) -> Result<(usize, usize), String> {
        let (p, cell) = (self.prep.patch, self.prep.patch * self.prep.merge);
        if px.len() != w * h * 3 || px.is_empty() || !w.is_multiple_of(cell) || !h.is_multiple_of(cell) {
            return Err(format!("{w} x {h} pixels with {} values: both sides must be multiples of {cell}", px.len()));
        }
        Ok((w / p, h / p))
    }

    /// The pixels patch by patch: [patch, row by row][channel][row][column].
    pub(super) fn cut(&self, px: &[f32], w: usize, gw: usize, gh: usize) -> Vec<f32> {
        let p = self.prep.patch;
        let mut cut = Vec::with_capacity(px.len());
        for i in 0..gw * gh {
            for c in 0..3 {
                for y in 0..p {
                    cut.extend((0..p).map(|x| px[((i / gw * p + y) * w + i % gw * p + x) * 3 + c]));
                }
            }
        }
        cut
    }

    pub(super) fn turns(&self, row: usize, col: usize) -> Vec<f64> {
        turns(self.n_embd / self.n_head, row, col, self.base)
    }

    /// The rows of the cells, `cw` of them in a row of the grid, with the file's break after each row of the grid but the last.
    pub(super) fn with_breaks<T: Copy + From<f32>>(&self, cells: &[T], cw: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(cells.len() + cells.len() / cw);
        for (r, row) in cells.chunks_exact(cw * self.row_break.len()).enumerate() {
            if r > 0 {
                out.extend(self.row_break.iter().map(|v| T::from(*v)));
            }
            out.extend(row);
        }
        out
    }

    /// Normalized pixels of a target size to `Prep::rows` rows for the language model. `tap` gets the values on the way under
    /// llama.cpp's names, [patch, row by row][value]; the encoder goes on with what `tap` leaves there.
    pub fn encode(&self, px: &[f32], w: usize, h: usize, rounding: Rounding, tap: &mut dyn FnMut(&str, &mut [f64])) -> Result<Vec<f64>, String> {
        let (e, m) = (self.n_embd, self.prep.merge);
        let (gw, gh) = self.grid(px, w, h)?;
        let cut: Vec<f64> = self.cut(px, w, gw, gh).iter().map(|v| *v as f64).collect();
        let mut x = self.patches.times(&cut, rounding);
        rms_norm(&mut x, &self.pre_norm, self.eps);
        tap("pre_ln", &mut x);

        for (l, b) in self.blocks.iter().enumerate() {
            let mut normed = x.clone();
            rms_norm(&mut normed, &b.norm1, self.eps);
            tap(&format!("layer_inp_normed-{l}"), &mut normed);
            let [mut q, mut k, mut v] = [&b.q, &b.k, &b.v].map(|w| w.times(&normed, rounding));
            for t in [&mut q, &mut k] {
                for (i, patch) in t.chunks_exact_mut(e).enumerate() {
                    let turns = self.turns(i / gw, i % gw);
                    patch.chunks_exact_mut(e / self.n_head).for_each(|head| rope(head, &turns));
                }
            }
            tap(&format!("Qcur_pos-{l}"), &mut q);
            tap(&format!("Kcur_pos-{l}"), &mut k);
            if rounding == Rounding::Llama {
                k.iter_mut().chain(&mut v).for_each(|a| *a = f16_to_f32(f32_to_f16(*a as f32)) as f64);
            }
            let mut mixed = b.out.times(&attention(&q, &k, &v, e, self.n_head), rounding);
            tap(&format!("attn_out-{l}"), &mut mixed);
            x.iter_mut().zip(&mixed).for_each(|(x, a)| *x += a);
            tap(&format!("ffn_inp-{l}"), &mut x);
            let mut normed = x.clone();
            rms_norm(&mut normed, &b.norm2, self.eps);
            tap(&format!("ffn_inp_normed-{l}"), &mut normed);
            let mut inner = b.up.times(&normed, rounding);
            inner.iter_mut().zip(b.gate.times(&normed, rounding)).for_each(|(u, g)| *u *= g / (1.0 + (-g).exp()));
            let mut ffn = b.down.times(&inner, rounding);
            tap(&format!("ffn_out-{l}"), &mut ffn);
            x.iter_mut().zip(&ffn).for_each(|(x, f)| *x += f);
            tap(&format!("layer_out-{l}"), &mut x);
        }

        rms_norm(&mut x, &self.merge_norm, self.eps);
        // a cell is [value][row][column]: the same value of its patches lies together
        let (cw, ch) = (gw / m, gh / m);
        let mut cells = Vec::with_capacity(x.len());
        for c in 0..cw * ch {
            for i in 0..e {
                cells.extend((0..m * m).map(|n| x[((c / cw * m + n / m) * gw + c % cw * m + n % m) * e + i]));
            }
        }
        let merged = self.merge.times(&cells, rounding);
        let mut y = self.mm1.times(&merged, rounding);
        y.iter_mut().for_each(|v| *v = gelu(*v, rounding));
        let y = self.mm2.times(&y, rounding);
        let mut out = self.with_breaks(&y, cw);
        tap("final", &mut out);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prep() -> Prep {
        Prep { patch: 14, merge: 2, longest: 1540, mean: [0.5; 3], std: [0.5; 3] }
    }

    #[test]
    fn sides_go_up_to_whole_cells() {
        let p = prep();
        for (from, to) in [
            ((1, 1), (28, 28)),
            ((28, 29), (28, 56)),
            ((1540, 1540), (1540, 1540)),
            ((1541, 100), (1540, 112)),
            ((3080, 1000), (1540, 504)),
            ((9000, 3), (1540, 28)),
            // 77.5 pixels: to the even 78, and not that it mattered here
            ((3080, 155), (1540, 84)),
        ] {
            assert_eq!(p.target_size(from.0, from.1), to, "{from:?}");
        }
        assert_eq!((p.rows(28, 28), p.rows(84, 56), p.rows(1540, 1540)), (1, 7, 3079));
    }

    #[test]
    fn resize_keeps_flat_colors_and_the_order_of_values() {
        let flat = Rgb { w: 5, h: 3, px: [10, 20, 30].repeat(15) };
        for p in resize(&flat, 28, 28).chunks(3) {
            assert!(p.iter().zip([10.0, 20.0, 30.0]).all(|(a, b)| (a - b).abs() < 1e-3), "{p:?}");
        }
        // to half the size: the middle of two pixels, weights -3/32, 19/32, 19/32, -3/32
        let line = Rgb { w: 4, h: 1, px: [0u8, 0, 0, 32, 32, 32, 64, 64, 64, 96, 96, 96].to_vec() };
        let got = resize(&line, 2, 1);
        assert!((got[0] - (32.0 * 19.0 / 32.0 - 64.0 * 3.0 / 32.0)).abs() < 1e-4, "{got:?}");
    }

    #[test]
    fn rope_turns_even_steps_by_row_and_odd_ones_by_column() {
        let start = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let mut head = start;
        rope(&mut head, &turns(8, 3, 0, 10000.0));
        assert!((head[0] - 3f64.cos()).abs() < 1e-12 && (head[2] - 0.03f64.cos()).abs() < 1e-12);
        assert_eq!(head[4..], start[4..]);
        let mut head = start;
        rope(&mut head, &turns(8, 0, 5, 10000.0));
        assert_eq!(head[..4], start[..4]);
        assert!((head[4] - 0.5f64.cos()).abs() < 1e-12 && (head[7] - 0.005f64.sin()).abs() < 1e-12);
    }
}
