//! The vision encoder on the GPU: the BF16 products through the kernels of the float products, attention with
//! the float matrix instruction. The host cuts the patches, resizes the learned positions and makes the rotary
//! table; the rest runs on the card. `vision::Vision::encode` with `Rounding::Matrix` is its reference.

use crate::gguf::Gguf;
use crate::hip::{DevBuf, Gpu, Kernel};
use crate::qwen4::vision::{patch_order, rope_table, Linear, Norm, Vision};

struct Lin {
    w: DevBuf<u16>,
    b: DevBuf<f32>,
    n_in: usize,
}

struct Ln {
    w: DevBuf<f32>,
    b: DevBuf<f32>,
}

struct Blk {
    ln1: Ln,
    qkv: Lin,
    out: Lin,
    ln2: Ln,
    up: Lin,
    down: Lin,
}

pub struct GpuVision {
    /// the two patch kernels added: [n_embd][3 * patch * patch]
    patch_w: DevBuf<f32>,
    blocks: Vec<Blk>,
    post_ln: Option<Ln>,
    mm0: Lin,
    mm2: Lin,
    mv_bf16: Kernel,
    mv_f32: Kernel,
    add: Kernel,
    norm: Kernel,
    bias: Kernel,
    add_bias: Kernel,
    split: Kernel,
    attn: Kernel,
}

/// The stored bytes of a matrix of the encoder.
fn matrix<'a>(g: &'a Gguf, l: &Linear) -> Result<&'a [u8], String> {
    if !l.bf16 {
        return Err("a matrix of the encoder is not BF16: not built".to_string());
    }
    let t = g.tensor(&format!("{}.weight", l.name)).ok_or_else(|| format!("{}.weight is missing", l.name))?;
    Ok(g.data(t))
}

/// The matrix goes from the file to the card as it is stored.
fn lin(gpu: &Gpu, g: &Gguf, l: &Linear) -> Result<Lin, String> {
    let bytes = matrix(g, l)?;
    let w = gpu.alloc::<u16>(bytes.len() / 2)?;
    gpu.write_any(&w, bytes)?;
    Ok(Lin { w, b: gpu.upload(&l.b)?, n_in: l.n_in })
}

fn ln(gpu: &Gpu, n: &Norm) -> Result<Ln, String> {
    Ok(Ln { w: gpu.upload(&n.w)?, b: gpu.upload(&n.b)? })
}

impl GpuVision {
    /// Bytes of device memory the weights take.
    pub fn weight_bytes(g: &Gguf, v: &Vision) -> Result<usize, String> {
        let lin = |l: &Linear| Ok::<usize, String>(matrix(g, l)?.len() + 4 * l.b.len());
        let ln = |n: &Norm| 4 * (n.w.len() + n.b.len());
        let mut sum = 4 * v.patch_w[0].len() + lin(&v.mm0)? + lin(&v.mm2)? + v.post_ln.as_ref().map_or(0, ln);
        for b in &v.blocks {
            sum += ln(&b.ln1) + ln(&b.ln2) + lin(&b.qkv)? + lin(&b.out)? + lin(&b.up)? + lin(&b.down)?;
        }
        Ok(sum)
    }

    /// Bytes of device memory `encode` takes for an image of `w` by `h` pixels while it runs.
    pub fn work_bytes(v: &Vision, w: usize, h: usize) -> usize {
        let (p, e) = (v.patch, v.n_embd);
        let n = (w / p) * (h / p);
        let n_ff = v.blocks.first().map_or(e, |b| b.up.b.len());
        let padded = n.next_multiple_of(16) * 16 * 80;
        // the rotary table, the cut patches and the positions, then x, t1, t3, q, t2, t4, kh and vt
        let own = 4 * n * (e / v.n_head) + 4 * n * 3 * p * p + 4 * n * e + 4 * n * e * 4 + 4 * n * 3 * e + 4 * n * n_ff.max(e) + 2 * 2 * padded;
        // the BF16 products' scratch grows to their largest input, and the one before is there until then
        own + 2 * n * n_ff.max(e) + 2 * n * e
    }

    /// Puts the encoder's weights on the card, the matrices straight from the file `v` was read from.
    pub fn new(gpu: &Gpu, g: &Gguf, v: &Vision) -> Result<GpuVision, String> {
        if v.n_embd != 1152 || v.n_head != 16 {
            return Err(format!("width {} with {} heads: the kernels are built for 1152 and 16", v.n_embd, v.n_head));
        }
        let patch_w: Vec<f32> = v.patch_w[0].iter().zip(&v.patch_w[1]).map(|(a, b)| a + b).collect();
        let blocks = v
            .blocks
            .iter()
            .map(|b| {
                Ok(Blk {
                    ln1: ln(gpu, &b.ln1)?,
                    qkv: lin(gpu, g, &b.qkv)?,
                    out: lin(gpu, g, &b.out)?,
                    ln2: ln(gpu, &b.ln2)?,
                    up: lin(gpu, g, &b.up)?,
                    down: lin(gpu, g, &b.down)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(GpuVision {
            patch_w: gpu.upload(&patch_w)?,
            blocks,
            post_ln: v.post_ln.as_ref().map(|n| ln(gpu, n)).transpose()?,
            mm0: lin(gpu, g, &v.mm0)?,
            mm2: lin(gpu, g, &v.mm2)?,
            mv_bf16: gpu.kernel("elb_mv_bf16")?,
            mv_f32: gpu.kernel("elb_mv_f32")?,
            add: gpu.kernel("elb_v_add")?,
            norm: gpu.kernel("elb_v_norm")?,
            bias: gpu.kernel("elb_v_bias")?,
            add_bias: gpu.kernel("elb_v_add_bias")?,
            split: gpu.kernel("elb_v_split")?,
            attn: gpu.kernel("elb_v_attn")?,
        })
    }

    /// y = W x for every row of x, without the bias.
    fn mv(&self, gpu: &Gpu, l: &Lin, x: &DevBuf<f32>, y: &DevBuf<f32>) -> Result<(), String> {
        gpu.mv_bf16_n(&self.mv_bf16, &l.w, x, y, x.len() / l.n_in)
    }

    /// Block `l` piece by piece, each piece from the host's values in `host` (the tensors `Vision::encode` taps
    /// for `n` patches at `order`). Returns each piece's name and its relative RMS error against the host's.
    pub fn check_block(
        &self,
        gpu: &Gpu,
        v: &Vision,
        l: usize,
        order: &[(usize, usize)],
        host: &std::collections::HashMap<String, Vec<f32>>,
    ) -> Result<Vec<(String, f64)>, String> {
        let (e, n, b) = (v.n_embd, order.len(), &self.blocks[l]);
        let get = |name: String| host.get(&name).ok_or(format!("{name} was not kept"));
        let mut found = Vec::new();
        let mut cmp = |name: &str, got: &DevBuf<f32>| -> Result<(), String> {
            let (got, want) = (gpu.download(got)?, get(format!("{name}-{l}"))?);
            let err: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
            found.push((name.to_string(), (err / norm.max(1e-30)).sqrt()));
            Ok(())
        };
        let x_in = get(if l == 0 { "inp_pos_emb".to_string() } else { format!("layer_out-{}", l - 1) })?;
        let padded = n.next_multiple_of(16) * 16 * 80;
        let (t1, t3, q) = (gpu.alloc::<f32>(n * e)?, gpu.alloc::<f32>(n * e)?, gpu.alloc::<f32>(n * e)?);
        let (t2, up) = (gpu.alloc::<f32>(n * 3 * e)?, gpu.alloc::<f32>(n * b.up.b.len())?);
        let (kh, vt) = (gpu.alloc::<u16>(padded)?, gpu.alloc::<u16>(padded)?);
        let cs = gpu.upload(&rope_table(e / v.n_head, order))?;

        let x = gpu.upload(x_in)?;
        gpu.v_norm(&self.norm, &x, &b.ln1.w, &b.ln1.b, v.eps, &t1)?;
        cmp("ln1", &t1)?;
        self.mv(gpu, &b.qkv, &gpu.upload(get(format!("ln1-{l}"))?)?, &t2)?;
        gpu.v_split(&self.split, &t2, &b.qkv.b, &cs, &q, &kh, &vt, n)?;
        cmp("Qcur_rope", &q)?;
        gpu.v_attn(&self.attn, &q, &kh, &vt, &t1, n)?;
        cmp("kqv_out", &t1)?;
        self.mv(gpu, &b.out, &gpu.upload(get(format!("kqv_out-{l}"))?)?, &t3)?;
        gpu.v_add_bias(&self.add_bias, &x, &t3, &b.out.b)?;
        cmp("ffn_inp", &x)?;
        gpu.v_norm(&self.norm, &gpu.upload(get(format!("ffn_inp-{l}"))?)?, &b.ln2.w, &b.ln2.b, v.eps, &t1)?;
        cmp("ffn_inp_normed", &t1)?;
        self.mv(gpu, &b.up, &gpu.upload(get(format!("ffn_inp_normed-{l}"))?)?, &up)?;
        gpu.v_bias(&self.bias, &up, &b.up.b, true)?;
        self.mv(gpu, &b.down, &up, &t3)?;
        gpu.v_bias(&self.bias, &t3, &b.down.b, false)?;
        cmp("ffn_out", &t3)?;
        Ok(found)
    }

    /// Normalized pixels (`w` by `h`, 3 values a pixel) to rows for the language model, as `Vision::encode`.
    /// `tap` gets the tensors `inp_pos_emb`, `layer_out-<l>` and `final`; without it nothing is read back but
    /// the result. `between` is called before every block, with nothing awaited: it may give card memory back.
    pub fn encode(
        &self,
        gpu: &Gpu,
        v: &Vision,
        px: &[f32],
        w: usize,
        h: usize,
        between: &mut dyn FnMut() -> Result<(), String>,
        mut tap: Option<&mut dyn FnMut(&str, &[f32])>,
    ) -> Result<Vec<f32>, String> {
        let (p, e) = (v.patch, v.n_embd);
        if px.len() != w * h * 3 || w == 0 || h == 0 || !w.is_multiple_of(2 * p) || !h.is_multiple_of(2 * p) {
            return Err(format!("{w} x {h} pixels with {} values: both edges must be multiples of {}", px.len(), 2 * p));
        }
        let (gw, gh) = (w / p, h / p);
        let n = gw * gh;
        let order = patch_order(gw, gh);
        // the host's part: the pixels of each patch in a row, the positions with the patch bias, the rotary table
        let len = 3 * p * p;
        let mut cut = vec![0f32; n * len];
        for (row, &(gy, gx)) in cut.chunks_exact_mut(len).zip(&order) {
            for c in 0..3 {
                for ky in 0..p {
                    for kx in 0..p {
                        row[(c * p + ky) * p + kx] = px[((gy * p + ky) * w + gx * p + kx) * 3 + c];
                    }
                }
            }
        }
        let pos = v.positions(gw, gh);
        let mut posb = Vec::with_capacity(n * e);
        for &(gy, gx) in &order {
            posb.extend(pos[(gy * gw + gx) * e..][..e].iter().zip(&v.patch_b).map(|(a, b)| a + b));
        }
        let cs = gpu.upload(&rope_table(e / v.n_head, &order))?;
        let (cut, posb) = (gpu.upload(&cut)?, gpu.upload(&posb)?);

        let n_ff = v.blocks.first().map_or(e, |b| b.up.b.len());
        let padded = n.next_multiple_of(16) * 16 * 80;
        let x = gpu.alloc::<f32>(n * e)?;
        let (t1, t3, q) = (gpu.alloc::<f32>(n * e)?, gpu.alloc::<f32>(n * e)?, gpu.alloc::<f32>(n * e)?);
        let t2 = gpu.alloc::<f32>(n * 3 * e)?;
        let t4 = gpu.alloc::<f32>(n * n_ff.max(e))?;
        let (kh, vt) = (gpu.alloc::<u16>(padded)?, gpu.alloc::<u16>(padded)?);
        let mut read = |gpu: &Gpu, name: &str, buf: &DevBuf<f32>| -> Result<(), String> {
            if let Some(t) = tap.as_mut() {
                t(name, &gpu.download(buf)?);
            }
            Ok(())
        };

        gpu.mv_f32_n(&self.mv_f32, &self.patch_w, &cut, &x, n)?;
        gpu.v_add(&self.add, &x, &posb)?;
        read(gpu, "inp_pos_emb", &x)?;
        for (l, b) in self.blocks.iter().enumerate() {
            between()?;
            gpu.v_norm(&self.norm, &x, &b.ln1.w, &b.ln1.b, v.eps, &t1)?;
            self.mv(gpu, &b.qkv, &t1, &t2)?;
            gpu.v_split(&self.split, &t2, &b.qkv.b, &cs, &q, &kh, &vt, n)?;
            gpu.v_attn(&self.attn, &q, &kh, &vt, &t1, n)?;
            self.mv(gpu, &b.out, &t1, &t3)?;
            gpu.v_add_bias(&self.add_bias, &x, &t3, &b.out.b)?;
            gpu.v_norm(&self.norm, &x, &b.ln2.w, &b.ln2.b, v.eps, &t1)?;
            let up = t4.slice(0, n * b.up.b.len());
            self.mv(gpu, &b.up, &t1, &up)?;
            gpu.v_bias(&self.bias, &up, &b.up.b, true)?;
            self.mv(gpu, &b.down, &up, &t3)?;
            gpu.v_add_bias(&self.add_bias, &x, &t3, &b.down.b)?;
            read(gpu, &format!("layer_out-{l}"), &x)?;
        }
        let last = match &self.post_ln {
            Some(n) => {
                gpu.v_norm(&self.norm, &x, &n.w, &n.b, v.eps, &t1)?;
                &t1
            }
            None => &x,
        };
        // the four patches of a cell lie together, so a cell is 4 * n_embd values in a row
        let mid = t2.slice(0, n / 4 * self.mm0.b.len());
        self.mv(gpu, &self.mm0, last, &mid)?;
        gpu.v_bias(&self.bias, &mid, &self.mm0.b, true)?;
        let out = t3.slice(0, n / 4 * self.mm2.b.len());
        self.mv(gpu, &self.mm2, &mid, &out)?;
        gpu.v_bias(&self.bias, &out, &self.mm2.b, false)?;
        let rows = gpu.download(&out)?;
        if let Some(t) = tap.as_mut() {
            t("final", &rows);
        }
        Ok(rows)
    }
}
