//! Half floats and the Q8_0 format, on the host. This is the reference the kernels are checked against.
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

/// A Q8_0 matrix as stored in the GGUF: `n_out` rows of `n_in` values, 32 values per block (f16 scale, 32 x i8).
#[derive(Clone, Copy)]
pub struct Q8Matrix<'a> {
    pub data: &'a [u8],
    pub n_in: usize,
    pub n_out: usize,
}

impl<'a> Q8Matrix<'a> {
    pub fn row_bytes(&self) -> usize {
        self.n_in / Q8_BLOCK * Q8_BLOCK_BYTES
    }

    pub fn row(&self, r: usize) -> &'a [u8] {
        &self.data[r * self.row_bytes()..(r + 1) * self.row_bytes()]
    }

    /// Asks the system to start reading the rows from disk, if they are in a mapped file and not in memory.
    /// It does not wait: reads of many rows overlap, and a later `row` waits only for what is still on its way.
    pub fn will_need(&self, rows: impl Iterator<Item = usize>) {
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_WILLNEED: i32 = 3;
        const PAGE: usize = 4096;
        for r in rows {
            let row = self.row(r).as_ptr_range();
            let start = row.start as usize & !(PAGE - 1);
            // a hint: a failure costs time, nothing else
            unsafe { madvise(start as *mut std::ffi::c_void, row.end as usize - start, MADV_WILLNEED) };
        }
    }

    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        for (block, o) in self.row(r).as_chunks::<Q8_BLOCK_BYTES>().0.iter().zip(out.as_chunks_mut::<Q8_BLOCK>().0) {
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            for (q, v) in block[2..].iter().zip(o) {
                *v = d * (*q as i8) as f32;
            }
        }
    }
}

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

/// y = W x, with x quantized to Q8_0 first.
pub fn matvec_q8_0(w: &Q8Matrix, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == w.n_in && y.len() == w.n_out);
    let xq = quantize_q8_0(x);
    for (r, out) in y.iter_mut().enumerate() {
        let mut sum = 0f32;
        for (b, block) in w.row(r).as_chunks::<Q8_BLOCK_BYTES>().0.iter().enumerate() {
            let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let qx = &xq.q[b * Q8_BLOCK..(b + 1) * Q8_BLOCK];
            let dot: i32 = block[2..].iter().zip(qx).map(|(a, b)| (*a as i8) as i32 * *b as i32).sum();
            sum += d * xq.d[b] * dot as f32;
        }
        *out = sum;
    }
}

/// Values in a Q6_K block, and the bytes it takes.
pub const Q6K_BLOCK: usize = 256;
pub const Q6K_BLOCK_BYTES: usize = 210;

/// A Q6_K matrix: `n_out` rows of `n_in` values, 256 values per block:
/// 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 x i8 scales (one per 16 values), f16 block scale.
#[derive(Clone, Copy)]
pub struct Q6Matrix<'a> {
    pub data: &'a [u8],
    pub n_in: usize,
    pub n_out: usize,
}

/// The 256 weights of a Q6_K block as integers: (6-bit value - 32) * its sub-block scale.
pub fn q6k_block_ints(block: &[u8], out: &mut [i32; Q6K_BLOCK]) {
    let (ql, qh, sc) = (&block[..128], &block[128..192], &block[192..208]);
    for half in 0..2 {
        for l in 0..32 {
            let h = qh[half * 32 + l];
            for quarter in 0..4 {
                let nib = ql[half * 64 + l + (quarter & 1) * 32];
                let low = if quarter >= 2 { nib >> 4 } else { nib & 0xF };
                let q = (low | (h >> (2 * quarter) & 3) << 4) as i32 - 32;
                let pos = half * 128 + quarter * 32 + l;
                out[pos] = q * (sc[pos / 16] as i8) as i32;
            }
        }
    }
}

impl<'a> Q6Matrix<'a> {
    pub fn row_bytes(&self) -> usize {
        self.n_in / Q6K_BLOCK * Q6K_BLOCK_BYTES
    }

    /// Matrix `i` of a stack of equal matrices stored one after the other (the experts of a layer).
    pub fn of_stack(data: &'a [u8], i: usize, n_in: usize, n_out: usize) -> Q6Matrix<'a> {
        let bytes = n_out * (n_in / Q6K_BLOCK * Q6K_BLOCK_BYTES);
        Q6Matrix { data: &data[i * bytes..(i + 1) * bytes], n_in, n_out }
    }
}

/// Activations quantized to ggml's Q8_K: per block of 256 one f32 scale and 256 x i8.
pub struct Q8KVec {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
}

/// Panics if the length is not a multiple of 256.
pub fn quantize_q8_k(x: &[f32]) -> Q8KVec {
    assert!(x.len().is_multiple_of(Q6K_BLOCK));
    let mut out = Q8KVec { d: Vec::with_capacity(x.len() / Q6K_BLOCK), q: Vec::with_capacity(x.len()) };
    for block in x.as_chunks::<Q6K_BLOCK>().0 {
        // the first value with the largest magnitude, with its sign
        let max = block.iter().fold(0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
        if max == 0.0 {
            out.d.push(0.0);
            out.q.extend(std::iter::repeat_n(0, Q6K_BLOCK));
            continue;
        }
        let iscale = -127.0 / max;
        out.d.push(1.0 / iscale);
        out.q.extend(block.iter().map(|v| ((iscale * v).round_ties_even() as i32).min(127) as i8));
    }
    out
}

/// y = W x for a Q6_K matrix, with x quantized to Q8_K first, as ggml's CPU path does.
pub fn matvec_q6_k(w: &Q6Matrix, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == w.n_in && y.len() == w.n_out);
    let xq = quantize_q8_k(x);
    let mut ints = [0i32; Q6K_BLOCK];
    for (r, out) in y.iter_mut().enumerate() {
        let row = &w.data[r * w.row_bytes()..(r + 1) * w.row_bytes()];
        let mut sum = 0f32;
        for (b, block) in row.as_chunks::<Q6K_BLOCK_BYTES>().0.iter().enumerate() {
            q6k_block_ints(block, &mut ints);
            let qx = &xq.q[b * Q6K_BLOCK..(b + 1) * Q6K_BLOCK];
            let dot: i32 = ints.iter().zip(qx).map(|(a, b)| a * *b as i32).sum();
            sum += f16_to_f32(u16::from_le_bytes([block[208], block[209]])) * xq.d[b] * dot as f32;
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
        let w = Q8Matrix { data: &data, n_in, n_out: 3 };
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
        let mut block = [0u8; Q6K_BLOCK_BYTES];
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
