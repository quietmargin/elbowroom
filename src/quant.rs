//! Half floats and the formats of quantized weights, on the host. This is the reference the kernels are checked against.
//! It follows ggml's CPU path: a matrix product with Q8_0 weights first quantizes the activations to Q8_0.

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = (h as u32 & 0x8000) << 16;
    let exp = (h >> 10 & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // subnormal: shift the mantissa up until its top bit is set
            let shift = man.leading_zeros() - 21;
            sign | (113 - shift) << 23 | (man << shift & 0x3FF) << 13
        }
        (31, _) => sign | 0x7F80_0000 | man << 13,
        _ => sign | (exp + 112) << 23 | man << 13,
    };
    f32::from_bits(bits)
}

/// Rounds to the nearest BF16 value, ties to even.
pub fn to_bf16(x: f32) -> f32 {
    let i = x.to_bits();
    f32::from_bits((i.wrapping_add(0x7fff + ((i >> 16) & 1)) >> 16) << 16)
}

/// Round to nearest, ties to even, as the F16C instruction does.
pub fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = (x >> 16 & 0x8000) as u16;
    let exp = (x >> 23 & 0xFF) as i32;
    let man = x & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    let round = |value: u32, rem: u32, half: u32| value + (rem > half || (rem == half && value & 1 == 1)) as u32;
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        return sign | round(m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1)) as u16;
    }
    sign | round((e as u32) << 10 | man >> 13, man & 0x1FFF, 0x1000) as u16
}

/// Values in a Q8_0 block, and the bytes it takes: an f16 scale and 32 x i8.
pub const Q8_BLOCK: usize = 32;
pub const Q8_BLOCK_BYTES: usize = 34;

/// Activations quantized to Q8_0: one f32 scale (already rounded through f16) and 32 x i8 per block.
pub struct Q8Vec {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
}

/// Panics if the length is not a multiple of 32.
pub fn quantize_q8_0(x: &[f32]) -> Q8Vec {
    assert!(x.len().is_multiple_of(Q8_BLOCK));
    let mut out = Q8Vec { d: Vec::with_capacity(x.len() / Q8_BLOCK), q: Vec::with_capacity(x.len()) };
    for block in x.as_chunks::<Q8_BLOCK>().0 {
        let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let mul = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        out.d.push(f16_to_f32(f32_to_f16(amax / 127.0)));
        out.q.extend(block.iter().map(|v| (v * mul).round_ties_even() as i8));
    }
    out
}

/// y = W x with x quantized to Q8_0 first. A Q8_0 matrix goes as in ggml's CPU path; a Q6_K or Q5_K one (the draft
/// block's shared matrices in some files) in blocks of 32 as well, with a sum for each of its scales and minimums, as
/// ggml's GPU path does with Q6_K.
pub fn matvec_q8_0(w: &Matrix, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == w.n_in && y.len() == w.n_out);
    let xq = quantize_q8_0(x);
    for (r, out) in y.iter_mut().enumerate() {
        let mut sum = 0f32;
        if matches!(w.fmt, Format::Q6K | Format::Q5K) {
            for (b, block) in w.k_blocks(r).enumerate() {
                for (s, ints) in block.ints.as_chunks::<16>().0.iter().enumerate() {
                    let at = b * K_BLOCK + s * 16;
                    let dot: i32 = ints.iter().zip(&xq.q[at..]).map(|(a, b)| a * *b as i32).sum();
                    sum += block.d * xq.d[at / Q8_BLOCK] * dot as f32;
                }
                if w.fmt == Format::Q5K {
                    for (s, min) in block.mins.iter().enumerate() {
                        let at = b * K_BLOCK + s * Q8_BLOCK;
                        let low: i32 = xq.q[at..at + Q8_BLOCK].iter().map(|v| *v as i32).sum::<i32>() * min;
                        sum -= block.dmin * xq.d[at / Q8_BLOCK] * low as f32;
                    }
                }
            }
        } else {
            assert!(w.fmt == Format::Q8_0, "matvec_q8_0: not for {:?}", w.fmt);
            for (b, block) in w.row(r).as_chunks::<Q8_BLOCK_BYTES>().0.iter().enumerate() {
                let qx = &xq.q[b * Q8_BLOCK..(b + 1) * Q8_BLOCK];
                let dot: i32 = block[2..].iter().zip(qx).map(|(a, b)| (*a as i8) as i32 * *b as i32).sum();
                sum += half(block, 0) * xq.d[b] * dot as f32;
            }
        }
        *out = sum;
    }
}

/// How a tensor's values are packed: ggml's type, as far as the engine reads it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Format {
    /// f16 scale, 32 x i8
    Q8_0,
    /// 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 x i8 scales (one per 16 values), f16 block scale
    Q6K,
    /// f16 block scale, f16 scale of the minimums, 8 scales and 8 minimums of 6 bits (one per 32 values) in 12 bytes,
    /// 32 bytes of high bits, 128 bytes of low nibbles
    Q5K,
    /// Q5_K without the high bits: the same 16 bytes of scales and minimums, then 128 bytes of nibbles
    Q4K,
    /// f16 scale, f16 minimum, 4 bytes of high bits, 16 bytes of low nibbles
    Q5_1,
    /// f16 scale, 16 bytes of nibbles that pick one of the 16 values of `IQ4_NL_VALUES`
    Iq4Nl,
    /// a byte e, then 16 bytes of nibbles that pick from `MXFP4_VALUES`, the low ones first; the scale is 2^(e - 128)
    Mxfp4,
}

/// What the nibbles of MXFP4 stand for: twice the 4-bit float, so that all are whole.
const MXFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Scale and values of an MXFP4 block.
pub fn mxfp4_block(b: &[u8; 17]) -> (f64, [i8; 32]) {
    let nibble = |j: usize| b[1 + j % 16] >> (4 * (j / 16)) & 0xF;
    (mxfp4_scale(b), std::array::from_fn(|j| MXFP4_VALUES[nibble(j) as usize]))
}

fn mxfp4_scale(b: &[u8; 17]) -> f64 {
    2f64.powi(b[0] as i32 - 128)
}

/// `mxfp4_block` with the values worked out and not looked up, which the compiler does for many at a time.
pub fn mxfp4_block_fast(b: &[u8; 17]) -> (f64, [i8; 32]) {
    let value = |n: u8| {
        let low = n & 3;
        // below 4 the number itself, then 4, 6, 8, 12
        let size = if n & 4 == 0 { low } else { (4 + 2 * (low & 1)) << (low >> 1) } as i8;
        if n & 8 == 0 {
            size
        } else {
            -size
        }
    };
    let mut out = [0; 32];
    let (low, high) = out.split_at_mut(16);
    for ((l, h), b) in low.iter_mut().zip(high).zip(&b[1..]) {
        *l = value(b & 0xF);
        *h = value(b >> 4);
    }
    (mxfp4_scale(b), out)
}

/// What the nibbles of IQ4_NL stand for, before the scale.
const IQ4_NL_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

impl Format {
    /// The format of a tensor type as `Tensor::type_name` gives it.
    pub fn of(type_name: &str) -> Option<Format> {
        Some(match type_name {
            "Q8_0" => Format::Q8_0,
            "Q6_K" => Format::Q6K,
            "Q5_K" => Format::Q5K,
            "Q4_K" => Format::Q4K,
            "Q5_1" => Format::Q5_1,
            "IQ4_NL" => Format::Iq4Nl,
            "MXFP4" => Format::Mxfp4,
            _ => return None,
        })
    }

    /// Values in a block.
    pub fn block(self) -> usize {
        match self {
            Format::Q8_0 | Format::Q5_1 | Format::Iq4Nl | Format::Mxfp4 => 32,
            Format::Q6K | Format::Q5K | Format::Q4K => K_BLOCK,
        }
    }

    /// Bytes of `n` values, which are whole blocks.
    pub fn bytes(self, n: usize) -> usize {
        let block = match self {
            Format::Q8_0 => Q8_BLOCK_BYTES,
            Format::Q6K => 210,
            Format::Q5K => 176,
            Format::Q4K => 144,
            Format::Q5_1 => 24,
            Format::Iq4Nl => 18,
            Format::Mxfp4 => 17,
        };
        n / self.block() * block
    }
}

/// Values in a block of Q6_K, Q5_K or Q4_K.
pub const K_BLOCK: usize = 256;

/// A matrix as the file has it, in any `Format`: `n_out` rows of `n_in` values. Also a table whose rows are looked up.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub data: &'a [u8],
    pub fmt: Format,
    pub n_in: usize,
    pub n_out: usize,
}

/// The 256 values of a Q6_K block before their scales, from -32 to 31. The scales are the i8 at 192 to 207, for 16
/// values each, times the f16 at 208.
pub fn q6k_values(block: &[u8]) -> [i8; K_BLOCK] {
    let (ql, qh) = (&block[..128], &block[128..192]);
    let mut out = [0; K_BLOCK];
    for half in 0..2 {
        for l in 0..32 {
            let h = qh[half * 32 + l];
            for quarter in 0..4 {
                let nib = ql[half * 64 + l + (quarter & 1) * 32];
                let low = if quarter >= 2 { nib >> 4 } else { nib & 0xF };
                out[half * 128 + quarter * 32 + l] = (low | (h >> (2 * quarter) & 3) << 4) as i8 - 32;
            }
        }
    }
    out
}

/// The 256 weights of a Q6_K block as integers: value * its sub-block scale.
fn q6k_block_ints(block: &[u8], out: &mut [i32; K_BLOCK]) {
    for (pos, (o, q)) in out.iter_mut().zip(q6k_values(block)).enumerate() {
        *o = q as i32 * (block[192 + pos / 16] as i8) as i32;
    }
}

/// A Q5_K or Q4_K block before its two f16: the 256 values of 5 or 4 bits, and for each 32 of them the scale and the
/// minimum of 6 bits.
pub fn q45k_values(block: &[u8]) -> ([u8; K_BLOCK], [(u8, u8); 8]) {
    let (s, rest) = (&block[4..16], &block[16..]);
    // Q4_K has no high bits
    let (qh, qs) = rest.split_at(rest.len() - 128);
    let (mut out, mut scales) = ([0; K_BLOCK], [(0, 0); 8]);
    for j in 0..8 {
        scales[j] = if j < 4 { (s[j] & 63, s[j + 4] & 63) } else { (s[j + 4] & 0xF | s[j - 4] >> 6 << 4, s[j + 4] >> 4 | s[j] >> 6 << 4) };
        for l in 0..32 {
            let nib = qs[j / 2 * 32 + l];
            let low = if j % 2 == 1 { nib >> 4 } else { nib & 0xF };
            let high = qh.get(l).map_or(0, |h| h >> j & 1);
            out[j * 32 + l] = low | high << 4;
        }
    }
    (out, scales)
}

/// The 256 weights of a Q5_K or Q4_K block as integers, value * scale of its 32, and the 8 minimums.
fn q45k_block_ints(block: &[u8], out: &mut [i32; K_BLOCK]) -> [i32; 8] {
    let (values, scales) = q45k_values(block);
    for (p, (o, v)) in out.iter_mut().zip(values).enumerate() {
        *o = v as i32 * scales[p / 32].0 as i32;
    }
    scales.map(|(_, min)| min as i32)
}

/// A block of Q6_K, Q5_K or Q4_K. Value p is d * ints[p] - dmin * mins[p / 32]; Q6_K has no minimums.
pub struct KBlock {
    pub d: f32,
    pub ints: [i32; K_BLOCK],
    pub dmin: f32,
    pub mins: [i32; 8],
}

/// The f16 at byte `at`.
pub fn half(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

impl<'a> Matrix<'a> {
    pub fn row_bytes(&self) -> usize {
        self.fmt.bytes(self.n_in)
    }

    pub fn row(&self, r: usize) -> &'a [u8] {
        &self.data[r * self.row_bytes()..(r + 1) * self.row_bytes()]
    }

    /// Matrix `i` of a stack of equal matrices stored one after the other (the experts of a layer).
    pub fn of_stack(data: &'a [u8], fmt: Format, i: usize, n_in: usize, n_out: usize) -> Matrix<'a> {
        let bytes = n_out * fmt.bytes(n_in);
        Matrix { data: &data[i * bytes..(i + 1) * bytes], fmt, n_in, n_out }
    }

    /// The blocks of a row of Q6_K, Q5_K or Q4_K. Panics for another format.
    pub fn k_blocks(&self, r: usize) -> impl Iterator<Item = KBlock> + 'a {
        let fmt = self.fmt;
        assert!(fmt.block() == K_BLOCK, "not a format with blocks of 256");
        self.row(r).chunks_exact(fmt.bytes(K_BLOCK)).map(move |b| {
            let mut ints = [0; K_BLOCK];
            if fmt == Format::Q6K {
                q6k_block_ints(b, &mut ints);
                KBlock { d: half(b, 208), ints, dmin: 0.0, mins: [0; 8] }
            } else {
                let mins = q45k_block_ints(b, &mut ints);
                KBlock { d: half(b, 0), ints, dmin: half(b, 2), mins }
            }
        })
    }

    /// Asks the system to start reading the rows from disk, if they are in a mapped file and not in memory.
    /// It does not wait: reads of many rows overlap, and a later `row` waits only for what is still on its way.
    pub fn will_need(&self, rows: impl Iterator<Item = usize>) {
        rows.for_each(|r| crate::system::file::will_need(self.row(r)));
    }

    /// The values of a row.
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        match self.fmt {
            Format::Q8_0 => {
                for (b, o) in self.row(r).as_chunks::<Q8_BLOCK_BYTES>().0.iter().zip(out.as_chunks_mut::<Q8_BLOCK>().0) {
                    let d = half(b, 0);
                    for (q, v) in b[2..].iter().zip(o) {
                        *v = d * (*q as i8) as f32;
                    }
                }
            }
            Format::Q5_1 => {
                for (b, o) in self.row(r).as_chunks::<24>().0.iter().zip(out.as_chunks_mut::<32>().0) {
                    let (d, min, high) = (half(b, 0), half(b, 2), u32::from_le_bytes([b[4], b[5], b[6], b[7]]));
                    for (j, v) in o.iter_mut().enumerate() {
                        let nib = b[8 + j % 16];
                        let low = if j >= 16 { nib >> 4 } else { nib & 0xF };
                        *v = (low as u32 | (high >> j & 1) << 4) as f32 * d + min;
                    }
                }
            }
            Format::Iq4Nl => {
                for (b, o) in self.row(r).as_chunks::<18>().0.iter().zip(out.as_chunks_mut::<32>().0) {
                    let d = half(b, 0);
                    for (j, v) in o.iter_mut().enumerate() {
                        let nib = b[2 + j % 16] >> (4 * (j / 16)) & 0xF;
                        *v = d * IQ4_NL_VALUES[nib as usize] as f32;
                    }
                }
            }
            Format::Mxfp4 => {
                for (b, o) in self.row(r).as_chunks::<17>().0.iter().zip(out.as_chunks_mut::<32>().0) {
                    let (d, values) = mxfp4_block(b);
                    o.iter_mut().zip(values).for_each(|(v, q)| *v = (d * q as f64) as f32);
                }
            }
            // scale times integer is exact in an f32, so the order of the factors does not matter
            Format::Q6K | Format::Q5K | Format::Q4K => {
                for (b, o) in self.k_blocks(r).zip(out.as_chunks_mut::<K_BLOCK>().0) {
                    for (p, v) in o.iter_mut().enumerate() {
                        *v = b.d * b.ints[p] as f32 - b.dmin * b.mins[p / 32] as f32;
                    }
                }
            }
        }
    }
}

/// Activations quantized to ggml's Q8_K: per block of 256 one f32 scale and 256 x i8.
pub struct Q8KVec {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
}

/// Panics if the length is not a multiple of 256.
pub fn quantize_q8_k(x: &[f32]) -> Q8KVec {
    assert!(x.len().is_multiple_of(K_BLOCK));
    let mut out = Q8KVec { d: Vec::with_capacity(x.len() / K_BLOCK), q: Vec::with_capacity(x.len()) };
    for block in x.as_chunks::<K_BLOCK>().0 {
        // the first value with the largest magnitude, with its sign
        let max = block.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        if max == 0.0 {
            out.d.push(0.0);
            out.q.extend(std::iter::repeat_n(0, K_BLOCK));
            continue;
        }
        let iscale = -127.0 / max;
        out.d.push(1.0 / iscale);
        out.q.extend(block.iter().map(|v| ((iscale * v).round_ties_even() as i32).min(127) as i8));
    }
    out
}

/// y = W x for a Q6_K, Q5_K or Q4_K matrix, with x quantized to Q8_K first, as ggml's CPU path does.
pub fn matvec_k(w: &Matrix, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == w.n_in && y.len() == w.n_out);
    let xq = quantize_q8_k(x);
    for (r, out) in y.iter_mut().enumerate() {
        let mut sum = 0f32;
        for (b, block) in w.k_blocks(r).enumerate() {
            let qx = &xq.q[b * K_BLOCK..(b + 1) * K_BLOCK];
            let dot: i32 = block.ints.iter().zip(qx).map(|(a, b)| a * *b as i32).sum();
            sum += block.d * xq.d[b] * dot as f32;
            if w.fmt != Format::Q6K {
                let low: i32 = qx.as_chunks::<32>().0.iter().zip(&block.mins).map(|(q, m)| q.iter().map(|v| *v as i32).sum::<i32>() * m).sum();
                sum -= block.dmin * xq.d[b] * low as f32;
            }
        }
        *out = sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_round_trips() {
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "half {h:#06x} = {f}");
        }
    }

    #[test]
    fn mxfp4_reads_low_nibbles_first() {
        let mut b = [0u8; 17];
        b[0] = 129;
        b[1] = 0xF7; // value 0 is 6 and value 16 is -6 as 4-bit floats, times 2^(129 - 127)
        b[2] = 0x91; // 0.5 and -0.5
        let (d, v) = mxfp4_block(&b);
        assert_eq!([0, 16, 1, 17, 2].map(|j| d * v[j] as f64), [24.0, -24.0, 2.0, -2.0, 0.0]);
        for n in 0..=255u8 {
            let b: [u8; 17] = std::array::from_fn(|i| n.wrapping_add(i as u8 * 37));
            assert_eq!(mxfp4_block_fast(&b), mxfp4_block(&b));
        }
        let mut row = [1f32; 32];
        Matrix { data: &b, fmt: Format::Mxfp4, n_in: 32, n_out: 1 }.dequant_row(0, &mut row);
        assert!(row.iter().zip(v).all(|(r, q)| *r as f64 == d * q as f64));
    }

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3C00); // tie goes to even
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3C02);
    }

    #[test]
    fn matvec_is_close_to_float_math() {
        let n_in = 64;
        let x: Vec<f32> = (0..n_in).map(|i| ((i * 37 % 19) as f32 - 9.0) / 7.0).collect();
        let mut data = Vec::new();
        let mut exact = Vec::new();
        for r in 0..3 {
            let mut acc = 0f32;
            for b in 0..n_in / 32 {
                let d = 0.01 * (r + b + 1) as f32;
                data.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                for j in 0..32 {
                    let q = ((r * 31 + b * 17 + j * 7) % 255) as i32 - 127;
                    data.push(q as i8 as u8);
                    acc += f16_to_f32(f32_to_f16(d)) * q as f32 * x[b * 32 + j];
                }
            }
            exact.push(acc);
        }
        let w = Matrix { data: &data, fmt: Format::Q8_0, n_in, n_out: 3 };
        let mut y = [0f32; 3];
        matvec_q8_0(&w, &x, &mut y);
        for (a, b) in y.iter().zip(&exact) {
            assert!((a - b).abs() < 0.02 * b.abs().max(1.0), "{a} vs {b}");
        }
        let mut row = vec![0f32; n_in];
        w.dequant_row(1, &mut row);
        assert_eq!(row[0], f16_to_f32(f32_to_f16(0.02)) * -96.0);
    }

    #[test]
    fn q6k_block_layout() {
        // value p of the block gets the 6-bit code (p * 7 + 3) % 64 and sub-block scale (p / 16) - 5
        let mut block = [0u8; 210];
        for p in 0..256 {
            let code = ((p * 7 + 3) % 64) as u8;
            let (half, within) = (p / 128, p % 128);
            let (quarter, l) = (within / 32, within % 32);
            let nib = half * 64 + l + (quarter & 1) * 32;
            block[nib] |= (code & 0xF) << if quarter >= 2 { 4 } else { 0 };
            block[128 + half * 32 + l] |= (code >> 4) << (2 * quarter);
            block[192 + p / 16] = ((p / 16) as i8 - 5) as u8;
        }
        let mut ints = [0i32; 256];
        q6k_block_ints(&block, &mut ints);
        for p in 0..256 {
            assert_eq!(ints[p], (((p * 7 + 3) % 64) as i32 - 32) * ((p / 16) as i32 - 5), "value {p}");
        }
    }

    /// Rows of made-up bytes with these halves in them, against the values llama.cpp's own code unpacks: an FNV-1a hash
    /// of their bits, with -0 taken as 0.
    #[test]
    fn rows_unpack_as_in_llama_cpp() {
        let cases: [(Format, &[(usize, u16)], u64); 5] = [
            (Format::Q6K, &[(208, 0x1400), (418, 0x9433)], 0x4f2f_e016_cb50_b9e1),
            (Format::Q5K, &[(0, 0x1400), (2, 0x1C33), (176, 0x9433), (178, 0x1801)], 0x8db9_f33a_0bdd_5d58),
            (Format::Q4K, &[(0, 0x1400), (2, 0x1C33), (144, 0x9433), (146, 0x1801)], 0x4980_c46b_c786_7b3b),
            (Format::Iq4Nl, &[(0, 0x2E66), (18, 0xAE01)], 0xfea9_1ebf_b330_a152),
            (Format::Q5_1, &[(0, 0x2E66), (2, 0xC100), (24, 0xAE01), (26, 0x3C00)], 0xe8a2_1286_b7ac_9218),
        ];
        for (fmt, halves, want) in cases {
            let n = 2 * fmt.block();
            let mut data: Vec<u8> = (0..fmt.bytes(n)).map(|i| (i * i * 31 + i * 73 + 41) as u8).collect();
            for (at, h) in halves {
                data[*at..at + 2].copy_from_slice(&h.to_le_bytes());
            }
            let mut row = vec![0f32; n];
            Matrix { data: &data, fmt, n_in: n, n_out: 1 }.dequant_row(0, &mut row);
            let bytes = row.iter().flat_map(|v| (v + 0.0).to_le_bytes());
            let hash = bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
            assert_eq!(hash, want, "{fmt:?}: starts {:?}", &row[..4]);
        }
    }

    #[test]
    fn products_with_minimums_are_close_to_float_math() {
        for fmt in [Format::Q5K, Format::Q4K] {
            let len = fmt.bytes(K_BLOCK);
            let mut data: Vec<u8> = (0..2 * len).map(|i| (i * i * 31 + i * 73 + 41) as u8).collect();
            for (at, h) in [(0, 0x1400u16), (2, 0x1C33), (len, 0x1433), (len + 2, 0x1801)] {
                data[at..at + 2].copy_from_slice(&h.to_le_bytes());
            }
            product_is_close(&Matrix { data: &data, fmt, n_in: 512, n_out: 1 });
        }
    }

    fn product_is_close(w: &Matrix) {
        let x: Vec<f32> = (0..512).map(|i| ((i * 37 % 101) as f32 - 40.0) / 50.0).collect();
        let mut row = vec![0f32; 512];
        w.dequant_row(0, &mut row);
        let exact: f64 = row.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        let size: f64 = row.iter().zip(&x).map(|(a, b)| (*a as f64 * *b as f64).abs()).sum();
        let mut y = [0f32];
        matvec_k(w, &x, &mut y);
        assert!((y[0] as f64 - exact).abs() < 2e-3 * size, "{:?}: {} vs {exact}, terms {size}", w.fmt, y[0]);
    }

    #[test]
    fn q8_k_takes_the_sign_of_the_largest_value() {
        let mut x = vec![0.5f32; 256];
        x[7] = -2.0;
        let v = quantize_q8_k(&x);
        assert_eq!((v.q[7], v.q[0]), (-127, 32));
        assert!((v.d[0] * -127.0 - -2.0).abs() < 1e-6);
        assert_eq!(quantize_q8_k(&[0.0; 256]).d[0], 0.0);
    }
}
