//! Wrappers of `kernels/experts.hip`: routing, the plan and copies of the bank, activation and sum.

use super::args::{args, NULL};
use super::ffi::hipStreamQuery;
use super::memory::{check_live, DevBuf, Pinned, Shared};
use super::{need, Gpu, Kernel};
use std::ptr;

impl Gpu {
    /// elb_route(const float * logits, int n, int k, int * ids, float * weights)
    /// logits is [t][n], ids and weights are [t][top].
    pub fn route(&self, k: &Kernel, logits: &DevBuf<f32>, n: usize, top: usize, ids: &DevBuf<i32>, weights: &DevBuf<f32>) -> Result<(), String> {
        need(n > 0 && logits.len.is_multiple_of(n) && n.is_multiple_of(32) && n <= 1024 && top <= 64 && top <= n, "route: size mismatch")?;
        let t = logits.len / n;
        need(t >= 1 && ids.len == t * top && weights.len == t * top, "route: size mismatch")?;
        let (ni, ki) = (n as i32, top as i32);
        // SAFETY: the parameters of elb_route in order, sizes checked above.
        unsafe { self.launch(k, t as u32, n as u32, &args![logits.arg(), ni, ki, ids.arg(), weights.arg()]) }
    }

    /// down is [t][top][n], weights [t][top], shared_gate [t], the rest [t][n].
    pub fn ffn_sum(
        &self,
        k: &Kernel,
        down: &DevBuf<f32>,
        weights: &DevBuf<f32>,
        shexp: &DevBuf<f32>,
        shared_gate: &DevBuf<f32>,
        top: usize,
        moe_out: &DevBuf<f32>,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        let t = shared_gate.len;
        need(t >= 1 && top >= 1 && weights.len == t * top && shexp.len.is_multiple_of(t), "ffn_sum: size mismatch")?;
        let n = shexp.len / t;
        need(down.len == t * top * n && moe_out.len == t * n && out.len == t * n, "ffn_sum: size mismatch")?;
        let (ki, ni, ti) = (top as i32, n as i32, t as i32);
        // SAFETY: the parameters of elb_ffn_sum in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                ((t * n) as u32).div_ceil(256),
                256,
                &args![down.arg(), weights.arg(), shexp.arg(), shared_gate.arg(), ki, ni, ti, moe_out.arg(), out.arg()],
            )
        }
    }

    /// Waits until a kernel has written the first `n` values of `ids`, which the host set to -1 before the launch,
    /// and returns them. Kernels launched after that one go on running.
    pub fn await_ids(&self, ids: &Shared<i32>, n: usize) -> Result<Vec<i32>, String> {
        self.await_ids_for(ids, n, 2000)
    }

    /// `await_ids` that asks the device to finish everything only after `micros` without the values.
    pub fn await_ids_for(&self, ids: &Shared<i32>, n: usize, micros: u128) -> Result<Vec<i32>, String> {
        let start = std::time::Instant::now();
        let mut spins = 0u32;
        // asks whether the device is done, which hands it the launches so far; the answer is not used
        // SAFETY: null is the default stream.
        unsafe { hipStreamQuery(ptr::null_mut()) };
        let got = loop {
            let got = ids.read(n);
            if got.iter().all(|&i| i >= 0) {
                break got;
            }
            spins += 1;
            // the runtime may hold launches back until it is asked to wait
            if spins.is_multiple_of(4096) && start.elapsed().as_micros() > micros {
                self.sync()?;
                self.late_ids.set(self.late_ids.get() + 1);
                return Ok(ids.read(n));
            }
            std::hint::spin_loop();
        };
        let mut spent = self.spent.get();
        spent[1].0 += start.elapsed().as_secs_f64();
        spent[1].1 += 1;
        self.spent.set(spent);
        Ok(got)
    }

    /// elb_plan: the slots of the `n_sel` experts in `ids`, for a layer whose keys start at `key0`; see the kernel.
    pub fn plan(
        &self,
        k: &Kernel,
        ids: &DevBuf<i32>,
        n_sel: usize,
        key0: usize,
        n_expert: usize,
        slot_tab: &Shared<i32>,
        key_tab: &Shared<i32>,
        victims: &Shared<i32>,
        n_victims: usize,
        cursor: &DevBuf<i32>,
        restart: bool,
        slots: &DevBuf<i32>,
        uniq: &DevBuf<i32>,
        log: &DevBuf<i32>,
        fetch: (&DevBuf<u64>, &DevBuf<u64>, &DevBuf<i32>),
        chunks: (&DevBuf<u64>, usize),
        slot_bytes: usize,
        split: Option<(&DevBuf<i32>, &DevBuf<i32>)>,
    ) -> Result<(), String> {
        need(split.is_none_or(|(held, brought)| held.len >= n_sel * 5 && brought.len >= n_sel * 5), "plan: split lists too small")?;
        let (held, brought) = split.map_or((NULL, NULL), |s| (s.0.arg(), s.1.arg()));
        need((1..=64).contains(&n_sel) && ids.len >= n_sel && slots.len >= n_sel && uniq.len >= n_sel * 5 && log.len > 2 * n_sel, "plan: list too small")?;
        need(
            key0 + n_expert <= slot_tab.len && n_victims >= 1 && n_victims <= victims.len && n_victims <= key_tab.len && cursor.len >= 1,
            "plan: table too small",
        )?;
        need(
            slot_bytes.is_multiple_of(16) && chunks.1 > 0 && fetch.0.len >= n_sel && fetch.1.len >= n_sel && fetch.2.len >= 1,
            "plan: bad slot size or fetch lists",
        )?;
        let (ns, k0, ne, nv, per, slot16) = (n_sel as i32, key0 as i32, n_expert as i32, n_victims as i32, chunks.1 as i32, slot_bytes / 16);
        if self.check {
            self.check_range("plan: expert", ids, n_sel, n_expert)?;
            if !restart {
                self.check_range("plan: place in the list of slots", cursor, 1, n_victims)?;
            }
            let (list, slots, keys) = (victims.read(n_victims), slot_tab.read(slot_tab.len), key_tab.read(n_victims));
            self.check_slots("plan", chunks, &list, slot_bytes)?;
            let mut seen = vec![false; n_victims];
            let once = list.iter().all(|&v| (v as usize) < n_victims && !std::mem::replace(&mut seen[v as usize], true));
            need(once, "plan: a slot is outside the list or twice in it")?;
            let agree = slots.iter().enumerate().all(|(key, &s)| s == -1 || keys.get(s as usize) == Some(&(key as i32)));
            let held = |v: &[i32]| v.iter().filter(|x| **x != -1).count();
            need(agree && held(&slots) == held(&keys), "plan: the tables of slots and keys do not agree")?;
        }
        // SAFETY: the parameters of elb_plan in order, sizes checked above; what the tables and `chunks` hold is the caller's part.
        unsafe {
            self.launch(
                k,
                1,
                64,
                &args![
                    ids.arg(),
                    ns,
                    k0,
                    ne,
                    slot_tab.arg(),
                    key_tab.arg(),
                    victims.arg(),
                    nv,
                    cursor.arg(),
                    slots.arg(),
                    uniq.arg(),
                    log.arg(),
                    fetch.0.arg(),
                    fetch.1.arg(),
                    fetch.2.arg(),
                    chunks.0.arg(),
                    per,
                    slot16,
                    held,
                    brought,
                    restart as i32
                ],
            )
        }
    }

    /// elb_fetch(const u128 * src, const uint64_t * src_off, u128 * const * dst, size_t chunk16, int blocks_per_chunk)
    /// Copies `n` chunks of `chunk` bytes from pinned memory, each from an offset in bytes to a device address.
    /// This checks the offsets; the caller answers for the addresses. The offset lists are shared memory: no kernel
    /// that reads them may still run.
    pub fn fetch(
        &self,
        k: &Kernel,
        src: &Pinned,
        offs: &[(usize, u64)],
        chunk: usize,
        src_off: &Shared<u64>,
        dst: &Shared<u64>,
        blocks: usize,
    ) -> Result<(), String> {
        let n = offs.len();
        need(n >= 1 && n <= src_off.len && n <= dst.len && chunk.is_multiple_of(16) && chunk > 0, "fetch: bad chunk list")?;
        need(offs.iter().all(|&(s, d)| s % 16 == 0 && d % 16 == 0 && d != 0 && s + chunk <= src.len), "fetch: chunk outside the memory")?;
        src_off.write(&offs.iter().map(|o| (o.0 / 16) as u64).collect::<Vec<u64>>());
        dst.write(&offs.iter().map(|o| o.1).collect::<Vec<u64>>());
        let (chunk16, per) = (chunk / 16, blocks as i32);
        let none = NULL;
        if self.check {
            for &(_, d) in offs {
                check_live("fetch", d, chunk)?;
            }
        }
        // SAFETY: the parameters of elb_fetch in order, sizes checked above; the device addresses are the caller's part.
        unsafe { self.launch(k, (n * per as usize) as u32, 256, &args![src.arg(), src_off.arg(), dst.arg(), chunk16, per, none]) }
    }

    /// `fetch` where each chunk comes from an address of its own, so from any of several pieces of page-locked memory:
    /// (from, to) each. The caller answers for both addresses.
    pub fn fetch_at(&self, k: &Kernel, copies: &[(u64, u64)], chunk: usize, src_off: &Shared<u64>, dst: &Shared<u64>, blocks: usize) -> Result<(), String> {
        let n = copies.len();
        need(n >= 1 && n <= src_off.len && n <= dst.len && chunk.is_multiple_of(16) && chunk > 0, "fetch_at: bad chunk list")?;
        need(copies.iter().all(|&(s, d)| s % 16 == 0 && d % 16 == 0 && s != 0 && d != 0), "fetch_at: bad address")?;
        // the kernel counts from its `src`, which is address 0 here
        src_off.write(&copies.iter().map(|c| c.0 / 16).collect::<Vec<u64>>());
        dst.write(&copies.iter().map(|c| c.1).collect::<Vec<u64>>());
        if self.check {
            for &(s, d) in copies {
                check_live("fetch_at", s, chunk)?;
                check_live("fetch_at", d, chunk)?;
            }
        }
        let (chunk16, per, none, base) = (chunk / 16, blocks as i32, NULL, NULL);
        // SAFETY: the parameters of elb_fetch in order, sizes checked above; the addresses are the caller's part.
        unsafe { self.launch(k, (n * blocks) as u32, 256, &args![base, src_off.arg(), dst.arg(), chunk16, per, none]) }
    }

    /// elb_fetch for the up to `max` chunks in the lists a kernel before it wrote, `count` of them.
    pub fn fetch_listed(
        &self,
        k: &Kernel,
        src: &Pinned,
        src_off: &DevBuf<u64>,
        dst: &DevBuf<u64>,
        count: &DevBuf<i32>,
        max: usize,
        chunk: usize,
        blocks: usize,
    ) -> Result<(), String> {
        need(
            max >= 1 && max <= src_off.len && max <= dst.len && count.len >= 1 && chunk.is_multiple_of(16) && chunk > 0 && chunk <= src.len,
            "fetch_listed: bad lists",
        )?;
        let (chunk16, per) = (chunk / 16, blocks as i32);
        if self.check {
            let n = self.list(count, 1)?[0];
            need(n >= 0 && n as usize <= max, "fetch_listed: bad count")?;
            self.check_copies("fetch_listed", src, &self.list(src_off, n as usize)?, &self.list(dst, n as usize)?, chunk)?;
        }
        // SAFETY: the parameters of elb_fetch in order, sizes checked above; the offsets and addresses listed are the caller's part.
        unsafe { self.launch(k, (max * blocks) as u32, 256, &args![src.arg(), src_off.arg(), dst.arg(), chunk16, per, count.arg()]) }
    }

    /// elb_fetch for the first `n` chunks of lists the host wrote: chunk m from `src_off[m]` * 16 bytes into `src`
    /// to the device address `dst[m]`.
    pub fn fetch_n(&self, k: &Kernel, src: &Pinned, src_off: &DevBuf<u64>, dst: &DevBuf<u64>, n: usize, chunk: usize, blocks: usize) -> Result<(), String> {
        need(n >= 1 && n <= src_off.len && n <= dst.len && chunk.is_multiple_of(16) && chunk > 0 && chunk <= src.len, "fetch_n: bad lists")?;
        let (chunk16, per) = (chunk / 16, blocks as i32);
        let none = NULL;
        if self.check {
            self.check_copies("fetch_n", src, &self.list(src_off, n)?, &self.list(dst, n)?, chunk)?;
        }
        // SAFETY: the parameters of elb_fetch in order, sizes checked above; the offsets and addresses listed are the caller's part.
        unsafe { self.launch(k, (n * blocks) as u32, 256, &args![src.arg(), src_off.arg(), dst.arg(), chunk16, per, none]) }
    }

    /// elb_swiglu_q8_k: out = silu(gate) * up, float and quantized for a Q6_K product.
    pub fn swiglu_q8_k(&self, k: &Kernel, gate: &DevBuf<f32>, up: &DevBuf<f32>, out: &DevBuf<f32>, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        let n = gate.len;
        need(n.is_multiple_of(256) && n > 0 && up.len == n && out.len == n && q.len == n && d.len == n / 256, "swiglu_q8_k: size mismatch")?;
        // SAFETY: the parameters of elb_swiglu_q8_k in order, sizes checked above.
        unsafe { self.launch(k, (n / 256) as u32, 256, &args![gate.arg(), up.arg(), out.arg(), q.arg(), d.arg()]) }
    }

    /// elb_swiglu_q8_0: out = silu(gate) * up, float and quantized for a Q8_0 product.
    pub fn swiglu_q8_0(&self, k: &Kernel, gate: &DevBuf<f32>, up: &DevBuf<f32>, out: &DevBuf<f32>, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        let n = gate.len;
        need(n.is_multiple_of(32) && n > 0 && up.len == n && out.len == n && q.len >= n && d.len >= n / 32, "swiglu_q8_0: size mismatch")?;
        let ni = n as i32;
        // SAFETY: the parameters of elb_swiglu_q8_0 in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![gate.arg(), up.arg(), ni, out.arg(), q.arg(), d.arg()]) }
    }
}
