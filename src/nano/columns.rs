//! The form in which the experts lie in page-locked RAM: the up matrix as the file has it, then the down matrix by column,
//! so that the card can read only the columns whose input is not zero. `kernels/nano_experts.hip` reads it.

use crate::hip::{NX_COLUMN, NX_FF, NX_LATENT, NX_MATRIX, NX_SCALES};

/// Bytes of a block of 32 weights in the file: its scale, then weights 0 to 15 in the low halves and 16 to 31 in the high ones.
const BLOCK: usize = 17;
const BLOCKS: usize = NX_FF / 32;
/// Blocks of a row whose scales lie together.
const GROUP: usize = 16;

/// Brings the down matrix of an expert as the file has it into that form, in its place, with so many threads.
pub fn by_column(expert: &mut [u8], threads: usize) {
    let down = &mut expert[NX_MATRIX..];
    let file = down.to_vec();
    let (scales, columns) = down.split_at_mut(NX_SCALES);
    for (r, row) in file.as_chunks::<{ BLOCKS * BLOCK }>().0.iter().enumerate() {
        for (b, blk) in row.as_chunks::<BLOCK>().0.iter().enumerate() {
            scales[(b / GROUP * NX_LATENT + r) * GROUP + b % GROUP] = blk[0];
        }
    }
    let each = BLOCKS.div_ceil(threads.max(1));
    std::thread::scope(|sc| {
        let (mut first, file) = (None, &file);
        for (i, part) in columns.chunks_mut(each * 32 * NX_COLUMN).enumerate() {
            if i == 0 {
                first = Some(part);
            } else {
                sc.spawn(move || blocks_by_column(file, i * each, part));
            }
        }
        if let Some(part) = first {
            blocks_by_column(file, 0, part);
        }
    });
}

/// The columns of the blocks from `first` on, as many as `columns` has room for.
fn blocks_by_column(file: &[u8], first: usize, columns: &mut [u8]) {
    // Two rows make the bytes of a column. 16 such pairs at a time, as the vector instructions take them, and a block after
    // the other, so that few columns are written to at a time.
    for (b, columns) in (first..).zip(columns.as_chunks_mut::<{ 32 * NX_COLUMN }>().0) {
        let (low, high) = columns.split_at_mut(16 * NX_COLUMN);
        for at in (0..NX_COLUMN).step_by(16) {
            let (mut lows, mut highs) = ([[0u8; 16]; 16], [[0u8; 16]; 16]);
            for (r, (l, h)) in lows.iter_mut().zip(&mut highs).enumerate() {
                let weights = |row: usize| &file[(row * BLOCKS + b) * BLOCK + 1..][..16];
                let (even, odd) = (weights(2 * (at + r)), weights(2 * (at + r) + 1));
                for i in 0..16 {
                    l[i] = even[i] & 15 | odd[i] << 4;
                    h[i] = even[i] >> 4 | odd[i] & 0xf0;
                }
            }
            for (to, from) in [(&mut *low, transposed(lows)), (&mut *high, transposed(highs))] {
                for (i, column) in from.iter().enumerate() {
                    to[i * NX_COLUMN + at..][..16].copy_from_slice(column);
                }
            }
        }
    }
}

/// Rows for columns: four times the rows of the first half interleaved with those of the second.
fn transposed(mut m: [[u8; 16]; 16]) -> [[u8; 16]; 16] {
    for _ in 0..4 {
        let from = m;
        for i in 0..8 {
            for k in 0..8 {
                m[2 * i][2 * k] = from[i][k];
                m[2 * i][2 * k + 1] = from[i + 8][k];
                m[2 * i + 1][2 * k] = from[i][k + 8];
                m[2 * i + 1][2 * k + 1] = from[i + 8][k + 8];
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_weight_and_scale_is_where_the_kernels_look() {
        let file: Vec<u8> = (0..2 * NX_MATRIX as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        let (mut form, mut alone) = (file.clone(), file.clone());
        by_column(&mut form, 5);
        by_column(&mut alone, 1);
        assert!(form == alone);
        assert!(form[..NX_MATRIX] == file[..NX_MATRIX]);
        for r in 0..NX_LATENT {
            for c in 0..NX_FF {
                let blk = &file[NX_MATRIX + (r * BLOCKS + c / 32) * BLOCK..][..BLOCK];
                let want = blk[1 + c % 16] >> (c % 32 / 16 * 4) & 15;
                assert_eq!(form[NX_MATRIX + NX_SCALES + c * NX_COLUMN + r / 2] >> (r % 2 * 4) & 15, want, "row {r}, column {c}");
                assert_eq!(form[NX_MATRIX + (c / 512 * NX_LATENT + r) * 16 + c / 32 % 16], blk[0], "row {r}, column {c}");
            }
        }
    }
}
