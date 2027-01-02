//! The image encoder of Mistral 5 Nano on the card. The host prepares the pixels and the rotary table and puts the breaks
//! between the rows; the rest runs on the card. `vision::Vision::encode` with `Rounding::Llama` is its reference: BF16
//! matrices get their input in BF16, keys and values are f16. GELU is not rounded.

use super::vision::{Vision, Weights};
use crate::gguf::Gguf;
use crate::hip::{nv_padded, DevBuf, Gpu, Kernel, NvKernels, Plain, NV_HEAD, NV_HEADS};
use crate::ram::in_threads;

/// Bytes read from the file at a time, and by how many threads.
const PIECE: usize = 16 << 20;
const READERS: usize = 4;
/// Patches whose gated part is worked out at a time, which bounds the memory it takes.
const FFN_AT_ONCE: usize = 2048;

struct Blk {
    norm1: DevBuf<f32>,
    qkv: [DevBuf<u16>; 3],
    out: DevBuf<u16>,
    norm2: DevBuf<f32>,
    gate: DevBuf<u16>,
    up: DevBuf<u16>,
    down: DevBuf<u16>,
}

pub struct GpuVision {
    patches: DevBuf<f32>,
    pre_norm: DevBuf<f32>,
    blocks: Vec<Blk>,
    merge_norm: DevBuf<f32>,
    merge: DevBuf<f32>,
    mm1: DevBuf<u16>,
    mm2: DevBuf<u16>,
    n_ff: usize,
    kernels: NvKernels,
    mv_bf16: Kernel,
    mv_f32: Kernel,
}

/// Gets what the card has worked out, by the names of `Vision::encode`. What it returns takes the place of that.
pub type Tap<'a> = &'a mut dyn FnMut(&str, &[f32]) -> Result<Option<Vec<f32>>, String>;

/// Takes matrices from the file to the card. Not through the system's file cache: the experts leave it little room in RAM, and
/// when it wants the last of it the driver stops the card, see docs/FINDINGS.md.
struct Loader<'a> {
    gpu: &'a Gpu,
    file: &'a Gguf,
    piece: Vec<u8>,
}

impl Loader<'_> {
    fn load<T: Plain>(&mut self, data: &[u8]) -> Result<DevBuf<T>, String> {
        let buf = self.gpu.alloc::<T>(data.len() / size_of::<T>())?;
        for (i, from) in data.chunks(PIECE).enumerate() {
            let to = &mut self.piece[..from.len()];
            let part = from.len().div_ceil(READERS).next_multiple_of(4096);
            let mut work: Vec<(&[u8], &mut [u8])> = from.chunks(part).zip(to.chunks_mut(part)).collect();
            in_threads(&mut work, READERS, |w| w.iter_mut().try_for_each(|(from, to)| self.file.read(from, to)))?;
            let at = i * PIECE / size_of::<T>();
            self.gpu.write_any(&buf.slice(at, from.len() / size_of::<T>()), &self.piece[..from.len()])?;
        }
        Ok(buf)
    }

    fn bf16(&mut self, w: &Weights) -> Result<DevBuf<u16>, String> {
        if !w.bf16 {
            return Err("a matrix of the image encoder is not BF16 as expected".to_string());
        }
        self.load(w.data)
    }

    fn float(&mut self, w: &Weights) -> Result<DevBuf<f32>, String> {
        if w.bf16 {
            return Err("a matrix of the image encoder is not F32 as expected".to_string());
        }
        self.load(w.data)
    }
}

impl GpuVision {
    /// Bytes of card memory the weights take.
    pub fn weight_bytes(v: &Vision) -> usize {
        let blocks = v.blocks.iter().map(|b| {
            let matrices = [&b.q, &b.k, &b.v, &b.out, &b.gate, &b.up, &b.down];
            matrices.iter().map(|w| w.data.len()).sum::<usize>() + 4 * (b.norm1.len() + b.norm2.len())
        });
        blocks.sum::<usize>() + [&v.patches, &v.merge, &v.mm1, &v.mm2].iter().map(|w| w.data.len()).sum::<usize>() + 4 * (v.pre_norm.len() + v.merge_norm.len())
    }

    /// Bytes of card memory `encode` takes for an image of `w` by `h` pixels while it runs, besides the weights.
    pub fn work_bytes(v: &Vision, w: usize, h: usize) -> usize {
        let (p, e, ff) = (v.prep.patch, v.n_embd, v.blocks.first().map_or(0, |b| b.up.n_out));
        let n = (w / p) * (h / p);
        let part = n.min(FFN_AT_ONCE);
        // the pixels and the rotary table, then x, normed, q, k, v and mixed, then keys and values again in 16 bits
        let own = 4 * n * (3 * p * p + NV_HEAD) + 4 * n * e * 6 + 2 * 2 * nv_padded(n) + 2 * 4 * part * ff;
        // the input of a product in BF16, and the smaller one before it
        own + 2 * (n * e).max(part * ff) + 2 * n * e
    }

    /// `file`: the one `v` was opened from.
    pub fn new(gpu: &Gpu, file: &Gguf, v: &Vision) -> Result<GpuVision, String> {
        if (v.n_embd, v.n_head) != (NV_HEADS * NV_HEAD, NV_HEADS) || v.prep.merge != 2 {
            return Err(format!("width {} with {} heads, {} patches a side of a cell: the kernels are for others", v.n_embd, v.n_head, v.prep.merge));
        }
        let mut l = Loader { gpu, file, piece: vec![0; PIECE] };
        let blocks = v
            .blocks
            .iter()
            .map(|b| {
                Ok(Blk {
                    norm1: gpu.upload(&b.norm1)?,
                    qkv: [l.bf16(&b.q)?, l.bf16(&b.k)?, l.bf16(&b.v)?],
                    out: l.bf16(&b.out)?,
                    norm2: gpu.upload(&b.norm2)?,
                    gate: l.bf16(&b.gate)?,
                    up: l.bf16(&b.up)?,
                    down: l.bf16(&b.down)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(GpuVision {
            patches: l.float(&v.patches)?,
            pre_norm: gpu.upload(&v.pre_norm)?,
            blocks,
            merge_norm: gpu.upload(&v.merge_norm)?,
            merge: l.float(&v.merge)?,
            mm1: l.bf16(&v.mm1)?,
            mm2: l.bf16(&v.mm2)?,
            n_ff: v.blocks.first().map_or(0, |b| b.up.n_out),
            kernels: NvKernels::new(gpu)?,
            mv_bf16: gpu.kernel("elb_mv_bf16")?,
            mv_f32: gpu.kernel("elb_mv_f32")?,
        })
    }

    /// Normalized pixels of a target size to the rows for the language model, as `Vision::encode`. `between` is called before
    /// every block, with nothing awaited: it may give card memory back. Without `tap` only the result is read back.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        gpu: &Gpu,
        v: &Vision,
        px: &[f32],
        w: usize,
        h: usize,
        between: &mut dyn FnMut() -> Result<(), String>,
        mut tap: Option<Tap>,
    ) -> Result<Vec<f32>, String> {
        let (k, e) = (&self.kernels, v.n_embd);
        let (gw, gh) = v.grid(px, w, h)?;
        let n = gw * gh;
        let eps = v.eps as f32;
        let mut show = |name: String, buf: &DevBuf<f32>| -> Result<(), String> {
            match &mut tap {
                Some(tap) => match tap(&name, &gpu.download(buf)?)? {
                    Some(other) => gpu.put(buf, &other),
                    None => Ok(()),
                },
                None => Ok(()),
            }
        };
        let cut = gpu.upload(&v.cut(px, w, gw, gh))?;
        let turns: Vec<f32> = (0..n).flat_map(|i| v.turns(i / gw, i % gw)).flat_map(|t| [t.cos() as f32, t.sin() as f32]).collect();
        let cs = gpu.upload(&turns)?;
        let [x, normed, q, key, val, mixed] = {
            let mut bufs = Vec::new();
            for _ in 0..6 {
                bufs.push(gpu.alloc::<f32>(n * e)?);
            }
            <[DevBuf<f32>; 6]>::try_from(bufs).map_err(|_| "six buffers")?
        };
        let (kh, vt) = (gpu.alloc::<u16>(nv_padded(n))?, gpu.alloc::<u16>(nv_padded(n))?);
        let part = n.min(FFN_AT_ONCE);
        let (up, gate) = (gpu.alloc::<f32>(part * self.n_ff)?, gpu.alloc::<f32>(part * self.n_ff)?);

        gpu.mv_f32_n(&self.mv_f32, &self.patches, &cut, &normed, n)?;
        gpu.nv_norm(k, &normed, &self.pre_norm, eps, &x)?;
        show("pre_ln".into(), &x)?;
        for (l, b) in self.blocks.iter().enumerate() {
            between()?;
            gpu.nv_norm(k, &x, &b.norm1, eps, &normed)?;
            for (w, to) in b.qkv.iter().zip([&q, &key, &val]) {
                gpu.mv_bf16_n(&self.mv_bf16, w, &normed, to, n)?;
            }
            gpu.nv_heads(k, &q, &key, &val, &cs, &kh, &vt)?;
            gpu.nv_attn(k, &q, &kh, &vt, &mixed)?;
            gpu.mv_bf16_n(&self.mv_bf16, &b.out, &mixed, &normed, n)?;
            show(format!("attn_out-{l}"), &normed)?;
            gpu.nv_add(k, &x, &normed)?;
            gpu.nv_norm(k, &x, &b.norm2, eps, &normed)?;
            for from in (0..n).step_by(FFN_AT_ONCE) {
                let t = FFN_AT_ONCE.min(n - from);
                let (input, output) = (normed.slice(from * e, t * e), mixed.slice(from * e, t * e));
                let (up, gate) = (up.slice(0, t * self.n_ff), gate.slice(0, t * self.n_ff));
                gpu.mv_bf16_n(&self.mv_bf16, &b.up, &input, &up, t)?;
                gpu.mv_bf16_n(&self.mv_bf16, &b.gate, &input, &gate, t)?;
                gpu.nv_gate(k, &up, &gate)?;
                gpu.mv_bf16_n(&self.mv_bf16, &b.down, &up, &output, t)?;
            }
            show(format!("ffn_out-{l}"), &mixed)?;
            gpu.nv_add(k, &x, &mixed)?;
            show(format!("layer_out-{l}"), &x)?;
        }
        gpu.nv_norm(k, &x, &self.merge_norm, eps, &normed)?;
        gpu.nv_cells(k, &normed, &q, gw, e)?;
        let (cells, n_out) = (n / 4, v.mm2.n_out);
        let merged = key.slice(0, cells * e);
        gpu.mv_f32_n(&self.mv_f32, &self.merge, &q, &merged, cells)?;
        let (mid, out) = (val.slice(0, cells * n_out), mixed.slice(0, cells * n_out));
        gpu.mv_bf16_n(&self.mv_bf16, &self.mm1, &merged, &mid, cells)?;
        gpu.nv_gelu(k, &mid)?;
        gpu.mv_bf16_n(&self.mv_bf16, &self.mm2, &mid, &out, cells)?;
        let rows = v.with_breaks(&gpu.download(&out)?, gw / 2);
        if let Some(tap) = tap {
            tap("final", &rows)?;
        }
        Ok(rows)
    }
}
