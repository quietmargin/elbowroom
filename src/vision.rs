//! The vision encoder of a `qwen3vl_merger` mmproj file on the host: normalized pixels to the rows that go to
//! the language model. Follows llama.cpp's graph (`tools/mtmd/models/qwen3vl.cpp`). Slow; it is the reference
//! for the kernels.

use crate::gguf::{Gguf, Value};
use crate::quant::{f16_to_f32, f32_to_f16};

/// How values are rounded on the way.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Rounding {
    /// f32 all the way.
    None,
    /// As the engine's kernels: the input of a BF16 matrix to BF16 and keys and values to f16, as llama.cpp's CPU
    /// path has them; all else f32.
    Matrix,
    /// As llama.cpp's CPU backend with flash attention: the input of a BF16 matrix to BF16, pixels and patch
    /// kernels to f16, keys and values to f16 (queries stay f32), GELU of an f16 value as f16.
    LlamaCpu,
}

/// out = W x + b, the matrix row by row.
pub(crate) struct Linear {
    /// the tensors are `<name>.weight` and `<name>.bias`
    pub(crate) name: String,
    pub(crate) n_in: usize,
    /// empty when the matrices were not read, see `Vision::for_card`
    pub(crate) w: Vec<f32>,
    pub(crate) b: Vec<f32>,
    /// llama.cpp rounds the input of this matrix to BF16
    pub(crate) bf16: bool,
}

pub(crate) struct Norm {
    pub(crate) w: Vec<f32>,
    pub(crate) b: Vec<f32>,
}

pub(crate) struct Block {
    pub(crate) ln1: Norm,
    pub(crate) qkv: Linear,
    pub(crate) out: Linear,
    pub(crate) ln2: Norm,
    pub(crate) up: Linear,
    pub(crate) down: Linear,
}

pub struct Vision {
    pub n_embd: usize,
    pub n_head: usize,
    pub patch: usize,
    pub(crate) eps: f32,
    /// two kernels of [n_embd][3][patch][patch]; a still image goes through both
    pub(crate) patch_w: [Vec<f32>; 2],
    pub(crate) patch_b: Vec<f32>,
    /// [side * side][n_embd], row by row of the grid
    pos: Vec<f32>,
    pos_side: usize,
    pub(crate) blocks: Vec<Block>,
    pub(crate) post_ln: Option<Norm>,
    pub(crate) mm0: Linear,
    pub(crate) mm2: Linear,
}

const TYPE_F32: u32 = 0;
const TYPE_F16: u32 = 1;
const TYPE_BF16: u32 = 30;

fn tensor(g: &Gguf, name: &str, dims: &[usize]) -> Result<(Vec<f32>, u32), String> {
    let t = g.tensor(name).ok_or_else(|| format!("{name} is missing"))?;
    if t.dims.iter().map(|d| *d as usize).ne(dims.iter().copied()) {
        return Err(format!("{name}: dimensions {:?}, expected {dims:?}", t.dims));
    }
    let d = g.data(t);
    let v = match t.ty {
        TYPE_F32 => d.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        TYPE_F16 => d.as_chunks::<2>().0.iter().map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
        TYPE_BF16 => d.as_chunks::<2>().0.iter().map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        ty => return Err(format!("{name}: tensor type {ty} is not read")),
    };
    Ok((v, t.ty))
}

fn linear(g: &Gguf, name: &str, n_in: usize, n_out: usize, read: bool) -> Result<Linear, String> {
    let (w, ty) = if read {
        tensor(g, &format!("{name}.weight"), &[n_in, n_out])?
    } else {
        let t = g.tensor(&format!("{name}.weight")).ok_or_else(|| format!("{name}.weight is missing"))?;
        if t.dims != [n_in as u64, n_out as u64] {
            return Err(format!("{name}.weight: dimensions {:?}, expected [{n_in}, {n_out}]", t.dims));
        }
        (Vec::new(), t.ty)
    };
    Ok(Linear { name: name.to_string(), n_in, w, b: tensor(g, &format!("{name}.bias"), &[n_out])?.0, bf16: ty == TYPE_BF16 })
}

fn norm(g: &Gguf, name: &str, n: usize) -> Result<Norm, String> {
    Ok(Norm { w: tensor(g, &format!("{name}.weight"), &[n])?.0, b: tensor(g, &format!("{name}.bias"), &[n])?.0 })
}

fn to_bf16(x: f32) -> f32 {
    let i = x.to_bits();
    f32::from_bits((i.wrapping_add(0x7fff + ((i >> 16) & 1)) >> 16) << 16)
}

fn to_f16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// Runs `f(first row, rows)` over `out` cut into pieces of whole rows, one piece a thread.
fn par_rows(out: &mut [f32], row: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let n = out.len() / row;
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get()).min(n.max(1));
    let per = n.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for (i, piece) in out.chunks_mut(per * row).enumerate() {
            let f = &f;
            sc.spawn(move || f(i * per, piece));
        }
    });
}

impl Linear {
    fn n_out(&self) -> usize {
        self.b.len()
    }

    /// One output row of `n_out` for every input row of `n_in`.
    fn apply(&self, x: &[f32], rounding: Rounding) -> Vec<f32> {
        let rounded: Vec<f32>;
        let x = if rounding != Rounding::None && self.bf16 {
            rounded = x.iter().map(|v| to_bf16(*v)).collect();
            &rounded[..]
        } else {
            x
        };
        let (n_in, n_out) = (self.n_in, self.n_out());
        let mut out = vec![0f32; x.len() / n_in * n_out];
        par_rows(&mut out, n_out, |first, piece| {
            // a few input rows at a time, so a matrix row meets them while they are in the cache
            for (g, group) in piece.chunks_mut(8 * n_out).enumerate() {
                let x0 = (first + g * 8) * n_in;
                for (r, w) in self.w.chunks_exact(n_in).enumerate() {
                    for (t, o) in group.chunks_exact_mut(n_out).enumerate() {
                        o[r] = dot(w, &x[x0 + t * n_in..x0 + (t + 1) * n_in]) + self.b[r];
                    }
                }
            }
        });
        out
    }
}

impl Norm {
    /// Layer norm of every row of `w.len()` values, as `ggml_norm` with a gain and a bias.
    fn apply(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let n = self.w.len();
        let mut out = x.to_vec();
        for row in out.chunks_exact_mut(n) {
            let mean = (row.iter().map(|v| *v as f64).sum::<f64>() / n as f64) as f32;
            row.iter_mut().for_each(|v| *v -= mean);
            let var = (row.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / n as f64) as f32;
            let scale = 1.0 / (var + eps).sqrt();
            for ((v, w), b) in row.iter_mut().zip(&self.w).zip(&self.b) {
                *v = *v * scale * w + b;
            }
        }
        out
    }
}

fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_56_f32 * x * (1.0 + 0.044715 * x * x)).tanh())
}

fn gelu(x: &mut [f32], rounding: Rounding) {
    for v in x {
        *v = match rounding {
            Rounding::None | Rounding::Matrix => gelu_f32(*v),
            Rounding::LlamaCpu if *v <= -10.0 => 0.0,
            Rounding::LlamaCpu if *v >= 10.0 => *v,
            Rounding::LlamaCpu => to_f16(gelu_f32(to_f16(*v))),
        };
    }
}

/// cos and sin for the 36 pairs of a head, per token: the first half of the pairs turns with the row of the
/// patch, the second half with its column.
pub(crate) fn rope_table(d_head: usize, pos: &[(usize, usize)]) -> Vec<f32> {
    let pairs = d_head / 2;
    let theta_scale = 10000f32.powf(-2.0 / pairs as f32);
    let mut table = Vec::with_capacity(pos.len() * d_head);
    for &(y, x) in pos {
        let mut theta = 0f32;
        for p in 0..pairs {
            if p == 0 {
                theta = y as f32;
            } else if p == pairs / 2 {
                theta = x as f32;
            }
            table.extend([theta.cos(), theta.sin()]);
            theta *= theta_scale;
        }
    }
    table
}

/// llama.cpp's order of patches as (row, column): the four of a merged cell together, cells row by row.
pub(crate) fn patch_order(gw: usize, gh: usize) -> Vec<(usize, usize)> {
    let mut order = Vec::with_capacity(gw * gh);
    for cy in 0..gh / 2 {
        for cx in 0..gw / 2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    order.push((2 * cy + dy, 2 * cx + dx));
                }
            }
        }
    }
    order
}

/// Turns value p with value p + d_head / 2 in every head of `d_head` values.
fn rope(x: &mut [f32], d_head: usize, n_head: usize, table: &[f32]) {
    let pairs = d_head / 2;
    for (token, cs) in x.chunks_exact_mut(d_head * n_head).zip(table.chunks_exact(d_head)) {
        for head in token.chunks_exact_mut(d_head) {
            for p in 0..pairs {
                let (c, s) = (cs[2 * p], cs[2 * p + 1]);
                let (x0, x1) = (head[p], head[p + pairs]);
                head[p] = x0 * c - x1 * s;
                head[p + pairs] = x0 * s + x1 * c;
            }
        }
    }
}

/// Every token looks at every token, head by head. `q`, `k`, `v` hold [token][head][d_head]; so does the result.
fn attention(q: &[f32], k: &[f32], v: &[f32], d_head: usize, n_head: usize) -> Vec<f32> {
    let n_embd = d_head * n_head;
    let n = q.len() / n_embd;
    let scale = 1.0 / (d_head as f32).sqrt();
    // keys and values head by head, so a head's rows lie together
    let by_head = |x: &[f32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len());
        for h in 0..n_head {
            for t in 0..n {
                out.extend(&x[t * n_embd + h * d_head..t * n_embd + (h + 1) * d_head]);
            }
        }
        out
    };
    let (kh, vh) = (by_head(k), by_head(v));
    let mut out = vec![0f32; q.len()];
    par_rows(&mut out, n_embd, |first, piece| {
        let mut p = vec![0f32; n];
        for (t, row) in piece.chunks_exact_mut(n_embd).enumerate() {
            for h in 0..n_head {
                let qh = &q[(first + t) * n_embd + h * d_head..][..d_head];
                let keys = &kh[h * n * d_head..][..n * d_head];
                for (s, key) in p.iter_mut().zip(keys.chunks_exact(d_head)) {
                    *s = dot(qh, key) * scale;
                }
                let max = p.iter().fold(f32::NEG_INFINITY, |m, s| m.max(*s));
                p.iter_mut().for_each(|s| *s = (*s - max).exp());
                let inv = (1.0 / p.iter().map(|s| *s as f64).sum::<f64>()) as f32;
                let o = &mut row[h * d_head..(h + 1) * d_head];
                for (s, val) in p.iter().zip(vh[h * n * d_head..][..n * d_head].chunks_exact(d_head)) {
                    for (a, b) in o.iter_mut().zip(val) {
                        *a += s * b;
                    }
                }
                o.iter_mut().for_each(|a| *a *= inv);
            }
        }
    });
    out
}

impl Vision {
    /// The encoder with its matrices on the host, for `encode`.
    pub fn from_gguf(g: &Gguf) -> Result<Vision, String> {
        Vision::read(g, true)
    }

    /// The encoder without its matrices, which `GpuVision` takes from the file: a few MiB on the host.
    /// `encode` needs the matrices.
    pub fn for_card(g: &Gguf) -> Result<Vision, String> {
        Vision::read(g, false)
    }

    fn read(g: &Gguf, matrices: bool) -> Result<Vision, String> {
        let kind = g.meta.get("clip.projector_type").and_then(Value::as_str);
        if kind != Some("qwen3vl_merger") {
            return Err(format!("the projector type is {kind:?}, not \"qwen3vl_merger\""));
        }
        let int = |key: &str| g.meta.get(key).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| format!("{key} is missing"));
        let n_embd = int("clip.vision.embedding_length")?;
        let n_head = int("clip.vision.attention.head_count")?;
        let n_ff = int("clip.vision.feed_forward_length")?;
        let n_layer = int("clip.vision.block_count")?;
        let patch = int("clip.vision.patch_size")?;
        let n_out = int("clip.vision.projection_dim")?;
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") {
            Some(Value::F64(v)) => *v as f32,
            _ => return Err("clip.vision.attention.layer_norm_epsilon is missing".to_string()),
        };
        if g.meta.get("clip.use_gelu").and_then(Value::as_bool) != Some(true) {
            return Err("clip.use_gelu is not set: only GELU is built".to_string());
        }
        if n_head == 0 || n_embd % n_head != 0 || (n_embd / n_head) % 4 != 0 {
            return Err(format!("width {n_embd} with {n_head} heads: a head must hold a multiple of 4 values"));
        }
        // parts of llama.cpp's graph that this file does not have and that are not built here
        for t in &g.tensors {
            if t.name.starts_with("v.pre_ln") || t.name.contains("deepstack") || t.name.contains("ffn_gate") || t.name == "v.class_embd" {
                return Err(format!("{}: not built", t.name));
            }
        }
        let kernel = |name: &str| -> Result<Vec<f32>, String> {
            // stored as [n_embd][3][patch rows][patch columns], which is the order used here
            Ok(tensor(g, name, &[patch, patch, 3, n_embd])?.0)
        };
        let pos_t = g.tensor("v.position_embd.weight").ok_or("v.position_embd.weight is missing")?;
        let n_pos = pos_t.dims.get(1).copied().unwrap_or(0) as usize;
        let pos_side = (n_pos as f64).sqrt() as usize;
        if pos_side * pos_side != n_pos || pos_side < 2 {
            return Err(format!("{n_pos} learned positions are not a square grid"));
        }
        let blocks = (0..n_layer)
            .map(|l| {
                let p = format!("v.blk.{l}");
                Ok(Block {
                    ln1: norm(g, &format!("{p}.ln1"), n_embd)?,
                    qkv: linear(g, &format!("{p}.attn_qkv"), n_embd, 3 * n_embd, matrices)?,
                    out: linear(g, &format!("{p}.attn_out"), n_embd, n_embd, matrices)?,
                    ln2: norm(g, &format!("{p}.ln2"), n_embd)?,
                    up: linear(g, &format!("{p}.ffn_up"), n_embd, n_ff, matrices)?,
                    down: linear(g, &format!("{p}.ffn_down"), n_ff, n_embd, matrices)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Vision {
            n_embd,
            n_head,
            patch,
            eps,
            patch_w: [kernel("v.patch_embd.weight")?, kernel("v.patch_embd.weight.1")?],
            patch_b: tensor(g, "v.patch_embd.bias", &[n_embd])?.0,
            pos: tensor(g, "v.position_embd.weight", &[n_embd, n_pos])?.0,
            pos_side,
            blocks,
            post_ln: if g.tensor("v.post_ln.weight").is_some() { Some(norm(g, "v.post_ln", n_embd)?) } else { None },
            mm0: linear(g, "mm.0", 4 * n_embd, 4 * n_embd, matrices)?,
            mm2: linear(g, "mm.2", 4 * n_embd, n_out, matrices)?,
        })
    }

    /// Both patch kernels over every patch, added: [patch, row by row][n_embd], without the bias.
    fn patches(&self, px: &[f32], w: usize, gw: usize, gh: usize, rounding: Rounding) -> Vec<f32> {
        let (p, e) = (self.patch, self.n_embd);
        let len = 3 * p * p;
        let r = |v: f32| if rounding == Rounding::LlamaCpu { to_f16(v) } else { v };
        let kernels: Vec<Vec<f32>> = match rounding {
            Rounding::None | Rounding::Matrix => vec![self.patch_w[0].iter().zip(&self.patch_w[1]).map(|(a, b)| a + b).collect()],
            Rounding::LlamaCpu => self.patch_w.iter().map(|k| k.iter().map(|v| to_f16(*v)).collect()).collect(),
        };
        let mut out = vec![0f32; gw * gh * e];
        par_rows(&mut out, e, |first, piece| {
            let mut cut = vec![0f32; len];
            for (i, row) in piece.chunks_exact_mut(e).enumerate() {
                let (gx, gy) = ((first + i) % gw, (first + i) / gw);
                for c in 0..3 {
                    for ky in 0..p {
                        for kx in 0..p {
                            cut[(c * p + ky) * p + kx] = r(px[((gy * p + ky) * w + gx * p + kx) * 3 + c]);
                        }
                    }
                }
                for k in &kernels {
                    for (o, kw) in row.iter_mut().zip(k.chunks_exact(len)) {
                        *o += dot(kw, &cut);
                    }
                }
            }
        });
        out
    }

    /// The learned positions for a grid of `gw` by `gh` patches: [patch, row by row][n_embd]. Bilinear with
    /// the corners kept, in f32 as `ggml_interpolate` has it.
    pub(crate) fn positions(&self, gw: usize, gh: usize) -> Vec<f32> {
        let (s, e) = (self.pos_side, self.n_embd);
        if gw == s && gh == s {
            return self.pos.clone();
        }
        let factor = |n: usize| if n > 1 { (n - 1) as f32 / (s - 1) as f32 } else { n as f32 / s as f32 };
        let at = |i: usize, f: f32| {
            let v = i as f32 / f;
            let i0 = (v.floor() as usize).min(s - 1);
            (i0, (i0 + 1).min(s - 1), (v - i0 as f32).clamp(0.0, 1.0))
        };
        let (fx, fy) = (factor(gw), factor(gh));
        let mut out = Vec::with_capacity(gw * gh * e);
        for y in 0..gh {
            let (y0, y1, dy) = at(y, fy);
            for x in 0..gw {
                let (x0, x1, dx) = at(x, fx);
                let cell = |cx: usize, cy: usize| &self.pos[(cx + s * cy) * e..][..e];
                let (a, b, c, d) = (cell(x0, y0), cell(x1, y0), cell(x0, y1), cell(x1, y1));
                out.extend((0..e).map(|i| a[i] * (1.0 - dx) * (1.0 - dy) + b[i] * dx * (1.0 - dy) + c[i] * (1.0 - dx) * dy + d[i] * dx * dy));
            }
        }
        out
    }

    /// Normalized pixels (`w` by `h`, 3 values a pixel) to rows of `n_out`, one for each 2 by 2 patches.
    /// `tap` gets every tensor llama.cpp names, under that name; the encoder goes on with what `tap` leaves in it.
    pub fn encode(&self, px: &[f32], w: usize, h: usize, rounding: Rounding, tap: &mut dyn FnMut(&str, &mut [f32])) -> Result<Vec<f32>, String> {
        let (p, e) = (self.patch, self.n_embd);
        if px.len() != w * h * 3 || w == 0 || h == 0 || !w.is_multiple_of(2 * p) || !h.is_multiple_of(2 * p) {
            return Err(format!("{w} x {h} pixels with {} values: both edges must be multiples of {}", px.len(), 2 * p));
        }
        if self.mm0.w.is_empty() {
            return Err("the encoder's matrices were not read".to_string());
        }
        let (gw, gh) = (w / p, h / p);
        let order = patch_order(gw, gh);
        let reorder = |x: &[f32]| -> Vec<f32> { order.iter().flat_map(|&(y, x_)| &x[(y * gw + x_) * e..][..e]).copied().collect() };

        let mut x = reorder(&self.patches(px, w, gw, gh, rounding));
        for row in x.chunks_exact_mut(e) {
            row.iter_mut().zip(&self.patch_b).for_each(|(v, b)| *v += b);
        }
        tap("patch_bias", &mut x);
        x.iter_mut().zip(reorder(&self.positions(gw, gh))).for_each(|(v, q)| *v += q);
        tap("inp_pos_emb", &mut x);

        let d_head = e / self.n_head;
        let table = rope_table(d_head, &order);
        for (l, b) in self.blocks.iter().enumerate() {
            let mut normed = b.ln1.apply(&x, self.eps);
            tap(&format!("ln1-{l}"), &mut normed);
            let qkv = b.qkv.apply(&normed, rounding);
            let part = |i: usize| -> Vec<f32> { qkv.chunks_exact(3 * e).flat_map(|t| &t[i * e..(i + 1) * e]).copied().collect() };
            let (mut q, mut k, mut v) = (part(0), part(1), part(2));
            rope(&mut q, d_head, self.n_head, &table);
            rope(&mut k, d_head, self.n_head, &table);
            tap(&format!("Qcur_rope-{l}"), &mut q);
            tap(&format!("Kcur_rope-{l}"), &mut k);
            if rounding != Rounding::None {
                for t in [&mut k, &mut v] {
                    t.iter_mut().for_each(|a| *a = to_f16(*a));
                }
            }
            let mut mixed = attention(&q, &k, &v, d_head, self.n_head);
            tap(&format!("kqv_out-{l}"), &mut mixed);
            let mut attn = b.out.apply(&mixed, rounding);
            tap(&format!("attn_out-{l}"), &mut attn);
            x.iter_mut().zip(&attn).for_each(|(a, b)| *a += b);
            tap(&format!("ffn_inp-{l}"), &mut x);
            let mut normed = b.ln2.apply(&x, self.eps);
            tap(&format!("ffn_inp_normed-{l}"), &mut normed);
            let mut up = b.up.apply(&normed, rounding);
            gelu(&mut up, rounding);
            let mut ffn = b.down.apply(&up, rounding);
            tap(&format!("ffn_out-{l}"), &mut ffn);
            x.iter_mut().zip(&ffn).for_each(|(a, b)| *a += b);
            tap(&format!("layer_out-{l}"), &mut x);
        }
        if let Some(ln) = &self.post_ln {
            x = ln.apply(&x, self.eps);
        }
        // the four patches of a cell lie together, so a cell is 4 * n_embd values in a row
        let mut y = self.mm0.apply(&x, rounding);
        gelu(&mut y, rounding);
        let mut out = self.mm2.apply(&y, rounding);
        tap("final", &mut out);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_turns_rows_then_columns() {
        let table = rope_table(8, &[(0, 0), (3, 5)]);
        // a token at the origin is not turned
        assert_eq!(&table[..8], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        // pair 0 turns by the row, pair 2 by the column, pairs 1 and 3 by those times 10000^(-1/2)
        assert_eq!(table[8], 3f32.cos());
        assert_eq!(table[12], 5f32.cos());
        assert!((table[10] - 0.03f32.cos()).abs() < 1e-6);
        assert!((table[15] - 0.05f32.sin()).abs() < 1e-6);
        let mut x = vec![0f32; 16];
        x[8] = 1.0; // head 0 of the second token, value 0, whose partner is value 4
        rope(&mut x, 8, 1, &table);
        assert_eq!((x[8], x[12]), (3f32.cos(), 3f32.sin()));
    }

    #[test]
    fn attention_of_equal_keys_is_the_mean_value() {
        let (d, n) = (4, 3);
        let q = vec![0.5f32; d * n];
        let k = vec![0.25f32; d * n];
        let v: Vec<f32> = (0..d * n).map(|i| i as f32).collect();
        let out = attention(&q, &k, &v, d, 1);
        for t in 0..n {
            for i in 0..d {
                assert!((out[t * d + i] - (4 + i) as f32).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn linear_rounds_its_input_only_when_asked() {
        let lin = Linear { name: String::new(), n_in: 2, w: vec![1.0, 0.0, 0.0, 1.0], b: vec![0.0, 1.0], bf16: true };
        let x = [1.0 + 1.0 / 1024.0, 2.0];
        assert_eq!(lin.apply(&x, Rounding::None), vec![x[0], 3.0]);
        assert_eq!(lin.apply(&x, Rounding::LlamaCpu), vec![1.0, 3.0]);
        assert_eq!(lin.apply(&x, Rounding::Matrix), vec![1.0, 3.0]);
    }

    #[test]
    fn gelu_matches_known_values() {
        let mut x = [0.0f32, 1.0, -1.0, 12.0, -12.0];
        gelu(&mut x, Rounding::None);
        assert!((x[1] - 0.841192).abs() < 1e-5 && (x[2] + 0.158808).abs() < 1e-5 && x[0] == 0.0);
        let mut y = [1.0f32, 12.0, -12.0];
        gelu(&mut y, Rounding::LlamaCpu);
        assert!((y[0] - 0.841192).abs() < 1e-3 && y[1] == 12.0 && y[2] == 0.0);
    }
}
