//! Wrappers of `kernels/expert_products.hip`: products over the experts of a step or a read.

use super::args::{args, Experts, NULL};
use super::memory::DevBuf;
use super::products::MVT_PART;
use super::{need, Gpu, Kernel};
use crate::quant::Format;

/// The fewest selections of an expert for elb_mvs_q6_k; below it the wide kernel is as fast (timed on gfx1201).
pub const MVS_MIN: usize = 8;

/// The wide Q6_K product kernel for rows of `n_in` values, `rows` of them per wave: for the two matrices that
/// take a layer's input (1 or 2 rows), or for one matrix of at most 512 values a row (1, 2 or 4 rows).
pub fn mvw_q6_name(n_in: usize, rows: usize, two: bool) -> String {
    format!("elb_mvw{}_q6_k_s{}r{rows}", if two { 2 } else { 1 }, if n_in <= 512 { 1 } else { 4 })
}

impl Gpu {
    /// elb_quant_q8_k(const float * x, int8_t * q, float * d), over all of `x`
    pub fn quant_q8_k(&self, k: &Kernel, x: &DevBuf<f32>, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        need(x.len.is_multiple_of(256) && q.len == x.len && d.len == x.len / 256, "quant_q8_k: size mismatch")?;
        // SAFETY: the parameters of elb_quant_q8_k in order, sizes checked above.
        unsafe { self.launch(k, (x.len / 256) as u32, 256, &args![x.arg(), q.arg(), d.arg()]) }
    }

    /// elb_mv_q6_k: `uniq` holds 5 values per distinct expert, its slot and the selections that chose it (see
    /// `uniq_slots`); `n_sel` selections in all. One x per selection, or one per token for all its selections.
    /// The caller guarantees that every slot in `uniq` is a slot of `bank` and every selection is below `n_sel`.
    pub fn mv_q6_k(
        &self,
        k: &Kernel,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_uniq = uniq.len / 5;
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(n_in.is_multiple_of(256) && mat_off + n_out * (n_in / 256 * 210) <= slot_bytes && bank.1 > 0, "mv_q6_k: matrix does not fit the slot")?;
        need(uniq.len.is_multiple_of(5) && n_uniq >= 1 && n_uniq <= n_sel, "mv_q6_k: bad list of experts")?;
        need(x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && y.len == n_sel * n_out, "mv_q6_k: vector size mismatch")?;
        let (ps, ni, no, per) = (x_div as i32, n_in as i32, n_out as i32, bank.1 as i32);
        let grid = (n_uniq * n_out.div_ceil(32)) as u32;
        self.check_uniq("mv_q6_k", bank, uniq, n_sel, slot_bytes)?;
        // SAFETY: the parameters of elb_mv_q6_k in order, sizes checked above; what `uniq` lists is the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![bank.0.arg(), per, uniq.arg(), slot_bytes, mat_off, xq.arg(), xd.arg(), ps, ni, no, y.arg()]) }
    }

    /// elb_mv2_q6_k: `mv_q6_k` for the two matrices at the start of a slot, `mat_bytes` each, with the same x.
    pub fn mv2_q6_k(
        &self,
        k: &Kernel,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_bytes: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        ya: &DevBuf<f32>,
        yb: &DevBuf<f32>,
    ) -> Result<(), String> {
        self.mv2_k(k, Format::Q6K, bank, uniq, n_sel, slot_bytes, mat_bytes, xq, xd, n_in, n_out, ya, yb)
    }

    fn mv2_k(
        &self,
        k: &Kernel,
        fmt: Format,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_bytes: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        ya: &DevBuf<f32>,
        yb: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_uniq = uniq.len / 5;
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(
            n_in.is_multiple_of(256) && mat_bytes == n_out * fmt.bytes(n_in) && 2 * mat_bytes <= slot_bytes && bank.1 > 0,
            "mv2_k: matrices do not fit the slot",
        )?;
        need(uniq.len.is_multiple_of(5) && n_uniq >= 1 && n_uniq <= n_sel, "mv2_k: bad list of experts")?;
        need(
            x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && ya.len == n_sel * n_out && yb.len == n_sel * n_out,
            "mv2_k: vector size mismatch",
        )?;
        let (ps, ni, no, per) = (x_div as i32, n_in as i32, n_out as i32, bank.1 as i32);
        let grid = (n_uniq * n_out.div_ceil(32)) as u32;
        self.check_uniq("mv2_k", bank, uniq, n_sel, slot_bytes)?;
        // SAFETY: the parameters of elb_mv2_q6_k, elb_mvqs2_q6_k and elb_mvqs2_q5_k in order, sizes checked above; what `uniq` lists is the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![bank.0.arg(), per, uniq.arg(), slot_bytes, mat_bytes, xq.arg(), xd.arg(), ps, ni, no, ya.arg(), yb.arg()]) }
    }

    /// elb_mvw*_q6_k: the Q6_K matrix `mat_off` bytes into each of the `n_uniq` experts at `addr` (with `yb`, also
    /// the matrix `mat_bytes` after it) times the x of every selection that chose the expert: expert e has
    /// `span[2 * e + 1]` entries of `sels` from `span[2 * e]` on. x and y as in `mv_q6_k`, `n_sel` selections in all.
    /// `k` is the kernel for this `n_in`, `rows` and number of matrices, see `mvw_q6_name`.
    /// The caller guarantees the addresses, the spans and that every selection is below `n_sel`.
    pub fn mvw_q6_k(
        &self,
        k: &Kernel,
        addr: &DevBuf<u64>,
        span: &DevBuf<i32>,
        n_uniq: usize,
        sels: &DevBuf<i32>,
        n_sel: usize,
        mat_off: usize,
        mat_bytes: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        ya: &DevBuf<f32>,
        yb: Option<&DevBuf<f32>>,
        rows: usize,
    ) -> Result<(), String> {
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(n_in.is_multiple_of(256) && n_in <= 2048 && mat_bytes == n_out * (n_in / 256 * 210), "mvw_q6_k: bad matrix size")?;
        need(n_uniq >= 1 && addr.len >= n_uniq && span.len >= 2 * n_uniq && sels.len >= n_sel, "mvw_q6_k: bad lists")?;
        need(
            x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && ya.len == n_sel * n_out && yb.is_none_or(|y| y.len == ya.len),
            "mvw_q6_k: vector size mismatch",
        )?;
        let (ps, ni, no) = (x_div as i32, n_in as i32, n_out as i32);
        let yb = yb.map_or(NULL, |y| y.arg());
        let grid = (n_uniq * n_out.div_ceil(32 * rows)) as u32;
        if self.check {
            let experts = Experts { addr, span, sels, n_sel, end: mat_off + mat_bytes * if yb.value != 0 { 2 } else { 1 } };
            self.check_experts("mvw_q6_k", experts, 0..n_uniq)?;
        }
        // SAFETY: the parameters of elb_mvw*_q6_k in order, sizes checked above; addresses, spans and selections are the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![addr.arg(), span.arg(), sels.arg(), mat_off, mat_bytes, xq.arg(), xd.arg(), ps, ni, no, ya.arg(), yb]) }
    }

    /// True when the Q6_K expert products run in tiles (elb_mvq_q6_k_b3, _b1, elb_mvqs2_q6_k, elb_mvqs_q6_k):
    /// another order of sums than the kernels of before, the same for a step and a read. ELBOW_Q6_OLD keeps those,
    /// but a layer with Q5_K matrices always runs in tiles.
    pub fn q6_tiles(&self, n_embd: usize, n_ff: usize) -> bool {
        !self.q6_old && n_embd == 2048 && n_ff == 512
    }

    /// The work list of elb_mvq_q6_k_*: per expert, given by its count of selections, its groups of 16 selections
    /// two to an entry, as (place in addr and span, first group, group after the last).
    pub fn mvq_work(counts: impl Iterator<Item = usize>) -> Vec<i32> {
        let mut work = Vec::new();
        for (place, count) in counts.enumerate() {
            let groups = count.div_ceil(16);
            for g in (0..groups).step_by(2) {
                work.extend([place as i32, g as i32, (g + 2).min(groups) as i32]);
            }
        }
        work
    }

    /// elb_mvq_q6_k_b3 (rows of 2,048 values), _b1 (rows of 512) or elb_mvq_q5_k_b3: one matrix in `fmt` `mat_off` bytes into each
    /// expert at `addr` times the x of its selections, lists as in `mvw_q6_k`, `work` from `mvq_work`.
    pub fn mvq_k(
        &self,
        k: &Kernel,
        fmt: Format,
        addr: &DevBuf<u64>,
        span: &DevBuf<i32>,
        sels: &DevBuf<i32>,
        n_sel: usize,
        work: &DevBuf<i32>,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(
            (n_in == 2048 || n_in == 512 && fmt == Format::Q6K)
                && n_out.is_multiple_of(512)
                && work.len >= 3
                && work.len.is_multiple_of(3)
                && sels.len >= n_sel,
            "mvq_k: bad lists",
        )?;
        need(x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && y.len == n_sel * n_out, "mvq_k: vector size mismatch")?;
        let grid = (work.len / 3 * (n_out / 512)) as u32;
        if self.check {
            let experts = Experts { addr, span, sels, n_sel, end: mat_off + n_out * fmt.bytes(n_in) };
            self.check_work("mvq_k", experts, &self.list(work, work.len)?, 3, 2)?;
        }
        // SAFETY: the parameters of elb_mvq_q6_k_* and elb_mvq_q5_k_b3 in order, sizes checked above; addresses, spans, selections and `work` are the caller's part.
        unsafe {
            self.launch(k, grid, 1024, &args![addr.arg(), span.arg(), sels.arg(), work.arg(), mat_off, xq.arg(), xd.arg(), x_div as i32, n_out as i32, y.arg()])
        }
    }

    /// elb_mvqs2_q6_k or elb_mvqs2_q5_k: `mv2_q6_k` for matrices in `fmt`, in the order of sums of the tiles, for rows of 2,048 values.
    pub fn mvqs2_k(
        &self,
        k: &Kernel,
        fmt: Format,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_bytes: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        ya: &DevBuf<f32>,
        yb: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n_in == 2048, "mvqs2_k: rows of 2048 values only")?;
        self.mv2_k(k, fmt, bank, uniq, n_sel, slot_bytes, mat_bytes, xq, xd, n_in, n_out, ya, yb)
    }

    /// elb_mvqs_q6_k: `mv_q6_k` in the order of sums of the tiles, for rows of 512 values, 4 rows a wave.
    pub fn mvqs_q6_k(
        &self,
        k: &Kernel,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_uniq = uniq.len / 5;
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(
            n_in == 512 && n_out.is_multiple_of(4) && mat_off + n_out * (n_in / 256 * 210) <= slot_bytes && bank.1 > 0,
            "mvqs_q6_k: matrix does not fit the slot",
        )?;
        need(uniq.len.is_multiple_of(5) && n_uniq >= 1 && n_uniq <= n_sel, "mvqs_q6_k: bad list of experts")?;
        need(x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && y.len == n_sel * n_out, "mvqs_q6_k: vector size mismatch")?;
        let (ps, ni, no, per) = (x_div as i32, n_in as i32, n_out as i32, bank.1 as i32);
        let grid = (n_uniq * n_out.div_ceil(128)) as u32;
        self.check_uniq("mvqs_q6_k", bank, uniq, n_sel, slot_bytes)?;
        // SAFETY: the parameters of elb_mvqs_q6_k in order, sizes checked above; what `uniq` lists is the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![bank.0.arg(), per, uniq.arg(), slot_bytes, mat_off, xq.arg(), xd.arg(), ps, ni, no, y.arg()]) }
    }

    /// False with ELBOW_NO_MVT or ELBOW_NO_MVS set: the Q6_K products stay with `mvw_q6_k`.
    pub fn mvs_on(&self) -> bool {
        !self.mvs_off
    }

    /// The work list of elb_mvs_q6_k for experts given as (place in addr and span, selections), and the launches
    /// it goes in as (first entry, entries), each with no more groups than the scratch memory has room for.
    pub fn mvs_work(experts: &[(usize, usize)], n_out: usize) -> (Vec<i32>, Vec<(usize, usize)>) {
        let room = (MVT_PART / (n_out * 16)).max(16);
        let (mut work, mut runs) = (Vec::new(), Vec::new());
        let (mut run_first, mut run_groups) = (0, 0);
        for &(place, count) in experts {
            let groups = count.div_ceil(16);
            for g in (0..groups).step_by(16) {
                let n = (groups - g).min(16);
                if run_groups + n > room {
                    runs.push((run_first, work.len() / 4 - run_first));
                    (run_first, run_groups) = (work.len() / 4, 0);
                }
                work.extend([place as i32, g as i32, (g + n) as i32, run_groups as i32]);
                run_groups += n;
            }
        }
        if work.len() / 4 > run_first {
            runs.push((run_first, work.len() / 4 - run_first));
        }
        (work, runs)
    }

    /// elb_mvs_q6_k: the product of `mvw_q6_k` for one matrix with rows of 512 values and one x per selection,
    /// the same bits. `work` is one launch of `mvs_work`.
    pub fn mvs_q6_k(
        &self,
        k: &Kernel,
        addr: &DevBuf<u64>,
        span: &DevBuf<i32>,
        sels: &DevBuf<i32>,
        n_sel: usize,
        work: &DevBuf<i32>,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n_out.is_multiple_of(512) && work.len >= 4 && work.len.is_multiple_of(4) && sels.len >= n_sel, "mvs_q6_k: bad lists")?;
        need(xq.len == n_sel * 512 && xd.len == n_sel * 2 && y.len == n_sel * n_out, "mvs_q6_k: vector size mismatch")?;
        let held = self.mvt_held()?;
        let part = &held.as_ref().expect("`mvt_held` fills it").part;
        let grid = (work.len / 4 * (n_out / 512)) as u32;
        if self.check {
            let entries = self.list(work, work.len)?;
            let experts = Experts { addr, span, sels, n_sel, end: mat_off + n_out * (2 * 210) };
            self.check_work("mvs_q6_k", experts, &entries, 4, 16)?;
            let fits = entries.chunks(4).all(|e| e[3] >= 0 && (e[3] + e[2] - e[1]) as usize * n_out * 16 <= part.len);
            need(fits, "mvs_q6_k: a group outside the scratch memory")?;
        }
        // SAFETY: the parameters of elb_mvs_q6_k in order, sizes checked above; addresses, spans, selections and `work` are the caller's part.
        unsafe {
            self.launch(k, grid, 1024, &args![addr.arg(), span.arg(), sels.arg(), work.arg(), mat_off, xq.arg(), xd.arg(), n_out as i32, y.arg(), part.arg()])
        }
    }

    /// The list `mv_q6_k` takes: per distinct slot of `slots`, in order of first use, the slot and the up to four
    /// selections (indices into `slots`) that have it, -1 after the last.
    pub fn uniq_slots(slots: &[i32]) -> Result<Vec<i32>, String> {
        let mut uniq: Vec<i32> = Vec::with_capacity(slots.len() * 5);
        for (sel, &slot) in slots.iter().enumerate() {
            match uniq.as_chunks_mut::<5>().0.iter_mut().find(|e| e[0] == slot) {
                Some(e) => *e[1..].iter_mut().find(|s| **s < 0).ok_or("an expert was chosen more than four times in a step")? = sel as i32,
                None => uniq.extend([slot, sel as i32, -1, -1, -1]),
            }
        }
        Ok(uniq)
    }

    /// elb_mv_q8_0_sel, the same arguments as elb_mv_q6_k
    pub fn mv_q8_0_sel(
        &self,
        k: &Kernel,
        bank: (&DevBuf<u64>, usize),
        slots: &DevBuf<i32>,
        slot_bytes: usize,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_sel = slots.len;
        // x vectors: one per selection, or one per token for all of the token's selections
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(n_in.is_multiple_of(32) && mat_off + n_out * (n_in / 32 * 34) <= slot_bytes && bank.1 > 0, "mv_q8_0_sel: matrix does not fit the slot")?;
        need(x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 32 && y.len == n_sel * n_out, "mv_q8_0_sel: vector size mismatch")?;
        let (ps, ni, no, per) = (x_div as i32, n_in as i32, n_out as i32, bank.1 as i32);
        let grid = (n_sel * n_out.div_ceil(32)) as u32;
        if self.check {
            self.check_slots("mv_q8_0_sel", bank, &self.list(slots, n_sel)?, slot_bytes)?;
        }
        // SAFETY: the parameters of elb_mv_q8_0_sel in order, sizes checked above; the slots are the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![bank.0.arg(), per, slots.arg(), slot_bytes, mat_off, xq.arg(), xd.arg(), ps, ni, no, y.arg()]) }
    }
}

#[cfg(test)]
mod mvs_tests {
    use super::*;

    #[test]
    fn work_list_covers_every_group_once() {
        // 2,048 rows: the scratch memory has room for 128 groups
        let experts = [(0, 8), (3, 16), (4, 17), (7, 1000), (9, 1024), (10, 300)];
        let (work, runs) = Gpu::mvs_work(&experts, 2048);
        let mut groups = std::collections::HashMap::new();
        let mut next = 0;
        for &(first, len) in &runs {
            assert_eq!(first, next);
            let mut at = 0;
            for e in work[4 * first..4 * (first + len)].chunks(4) {
                assert!(e[2] > e[1] && e[2] - e[1] <= 16 && e[3] == at);
                at += e[2] - e[1];
                let g = groups.entry(e[0]).or_insert(0);
                assert_eq!(*g, e[1]);
                *g = e[2];
            }
            assert!(at <= 128);
            next = first + len;
        }
        assert_eq!(next, work.len() / 4);
        for (place, count) in experts {
            assert_eq!(groups[&(place as i32)], count.div_ceil(16) as i32);
        }
    }
}
