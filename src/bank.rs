//! The expert bank: device memory for the routed experts of a group of layers, far fewer slots than experts.
//! An expert is copied into a slot on first use. The eviction rule is llama.cpp's ClassLRU (llama-moe-cache.cpp):
//! every expert has a count of its uses that decays with a half-life of 128 tokens and survives evictions; its
//! class is the floor of log2 of that count; the victim is, among the least recently used slot of each class,
//! the one with the largest age / 2^class. Experts of the current step are never victims.

use crate::hip::{DevBuf, Gpu, Kernel, Pinned, Shared};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// All experts of a layer, expert after expert: the matrices that make one, in the order they have in a slot. One that the
/// model does not have is empty.
pub type Experts<'a> = [&'a [u8]; 3];

/// Expert `e` of `n`: its part of each matrix.
pub fn expert<'a>(all: Experts<'a>, e: usize, n: usize) -> [&'a [u8]; 3] {
    all.map(|m| &m[e * (m.len() / n)..(e + 1) * (m.len() / n)])
}

const N_CLASS: usize = 8;
const HALF_LIFE: f32 = 128.0;
/// Blocks of 256 threads that copy one missed expert.
const FETCH_BLOCKS: usize = 4;

/// The most allocations a bank is made of.
const MAX_CHUNKS: usize = 1024;
/// Slots at the head of the device's list of victims that are in the order of the eviction rule.
const VICTIMS_IN_ORDER: usize = 128;

/// What the device needs to find and place experts itself (`elb_plan`); the host follows from its log.
struct DevPlan {
    k: Kernel,
    /// per key the slot or -1; per slot the key or -1
    slot_tab: Shared<i32>,
    key_tab: Shared<i32>,
    /// the slots in the order the device takes them for a missing expert
    victims: Shared<i32>,
    /// the device's place in that list, for the device alone. In shared memory, with the host setting it to 0 for each
    /// step, a step now and then went on from the place of the step before: `settle` waits for the log, not for this
    cursor: DevBuf<i32>,
    /// the next plan is the first of a step and starts at the head of the list
    restart: bool,
    /// layers whose plan the host has not followed yet
    pending: usize,
    /// what a plan leaves for the fetch after it: where each missing expert is and goes, and how many
    src_off: DevBuf<u64>,
    dst: DevBuf<u64>,
    n_fetch: DevBuf<i32>,
    /// the plan's list for the products in two: the experts that were in the bank, and the ones being copied
    held: DevBuf<i32>,
    brought: DevBuf<i32>,
}

/// `ELBOW_ROUTE_LOG=<file>`: a line "S <slots>" at every step's start and "F <layer> <tokens> <copied> <experts...>"
/// for every layer the bank followed, for `elbowroom bank-replay`.
fn route_log(line: std::fmt::Arguments) {
    use std::io::Write;
    static LOG: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let log = LOG.get_or_init(|| std::env::var("ELBOW_ROUTE_LOG").ok().and_then(|p| std::fs::File::create(p).ok()).map(std::sync::Mutex::new));
    if let Some(f) = log {
        let _ = writeln!(f.lock().unwrap(), "{line}");
    }
}

/// The banks of the trunk's layers: one per size of expert, as the slots of a bank are all of one size. Each has the
/// same number of slots per layer, and they get and give back memory together.
pub struct Banks {
    banks: Vec<Rc<RefCell<ExpertBank>>>,
    /// slots per layer that `drop_chunk` leaves
    least: usize,
}

impl Banks {
    /// `slot_bytes`: the size of an expert in each layer; `per_layer`: slots per layer. With `pin` every expert gets
    /// page-locked host memory. `elastic`: an allocation holds one slot per layer, for `add_chunk` and `drop_chunk`,
    /// and no bank gets fewer slots than `step`, the most experts a step of one layer uses.
    pub fn new(gpu: &Gpu, slot_bytes: &[usize], per_layer: usize, n_expert: usize, step: usize, pin: bool, elastic: bool) -> Result<Banks, String> {
        let mut sizes: Vec<(usize, Vec<usize>)> = Vec::new();
        for (il, &bytes) in slot_bytes.iter().enumerate() {
            match sizes.iter_mut().find(|s| s.0 == bytes) {
                Some(s) => s.1.push(il),
                None => sizes.push((bytes, vec![il])),
            }
        }
        // a bank of few layers needs more slots per layer to hold a step's experts
        let least = sizes.iter().map(|s| step.div_ceil(s.1.len())).max().unwrap_or(1);
        let per_layer = if elastic { per_layer.max(least) } else { per_layer };
        let bank = |(bytes, layers): (usize, Vec<usize>)| {
            let n = layers.len();
            ExpertBank::new(gpu, bytes, n * per_layer, n_expert, layers, pin, elastic.then_some(n)).map(|b| Rc::new(RefCell::new(b)))
        };
        Ok(Banks { banks: sizes.into_iter().map(bank).collect::<Result<_, _>>()?, least })
    }

    /// The bank that holds the experts of layer `il`.
    pub fn of(&self, il: usize) -> Rc<RefCell<ExpertBank>> {
        self.banks.iter().find(|b| b.borrow().layers.contains(&il)).expect("`new` gives every layer a bank").clone()
    }

    fn sum(&self, f: impl Fn(&ExpertBank) -> usize) -> usize {
        self.banks.iter().map(|b| f(&b.borrow())).sum()
    }

    /// Slots of all layers.
    pub fn n_slots(&self) -> usize {
        self.sum(|b| b.n_slots)
    }

    /// Bytes of all slots.
    pub fn bytes(&self) -> usize {
        self.sum(|b| b.n_slots * b.slot_bytes)
    }

    /// Experts copied into the banks so far, and into the page-locked memory.
    pub fn uploads(&self) -> usize {
        self.sum(|b| b.uploads)
    }

    pub fn pinned(&self) -> usize {
        self.sum(|b| b.pinned)
    }

    pub fn can_fetch(&self) -> bool {
        self.banks.iter().all(|b| b.borrow().can_fetch())
    }

    /// Bytes `add_chunk` takes.
    pub fn chunk_bytes(&self) -> usize {
        self.sum(ExpertBank::chunk_bytes)
    }

    /// One more slot per layer.
    pub fn add_chunk(&self, gpu: &Gpu) -> Result<(), String> {
        self.banks.iter().try_for_each(|b| b.borrow_mut().add_chunk(gpu))
    }

    /// Gives back a slot per layer; false when a step needs those left. See `ExpertBank::drop_chunk`.
    pub fn drop_chunk(&self, gpu: &Gpu) -> Result<bool, String> {
        if self.banks.iter().any(|b| b.borrow().chunks.len() <= self.least) {
            return Ok(false);
        }
        self.banks.iter().try_fold(true, |all, b| Ok(b.borrow_mut().drop_chunk(gpu)? && all))
    }

    /// `ExpertBank::begin_step` for every bank.
    pub fn begin_step(&self) -> Result<(), String> {
        route_log(format_args!("S {}", self.n_slots()));
        self.banks.iter().try_for_each(|b| b.borrow_mut().begin_step())
    }

    /// Fills the page-locked memory (`ExpertBank::pin_all`), then the device plans. `layers`: the weights of all layers.
    pub fn pin_all(&self, gpu: &Gpu, layers: &[Experts], done: impl Fn(&[u8]) + Sync) -> Result<(), String> {
        for bank in &self.banks {
            let mut bank = bank.borrow_mut();
            let own: Vec<Experts> = bank.layers.iter().map(|&il| layers[il]).collect();
            bank.pin_all(&own, &done)?;
            bank.plan_on_device(gpu)?;
        }
        Ok(())
    }

    /// `ExpertBank::fetch_cost` of the first bank.
    pub fn fetch_cost(&self, gpu: &Gpu, blocks: usize, n: usize) -> Result<f64, String> {
        self.banks[0].borrow().fetch_cost(gpu, blocks, n)
    }
}

pub struct ExpertBank {
    /// the layers whose experts it holds
    layers: Vec<usize>,
    /// the slots, `per_chunk` in each allocation; with several, the last can be given back and others added
    chunks: Vec<DevBuf<u8>>,
    per_chunk: usize,
    /// the address of each allocation, for the kernels
    table: DevBuf<u64>,
    pub slot_bytes: usize,
    n_slots: usize,
    n_expert: usize,
    /// key = place in `layers` * n_expert + expert
    slot_of: HashMap<usize, usize>,
    /// per filled slot: its key, its class as of its last use, and when that was in the order of all uses
    key_of: Vec<usize>,
    class_of: Vec<u8>,
    stamp: Vec<u64>,
    seq: u64,
    /// per key: the decayed use count and the layer's clock at the last use
    crf: Vec<f32>,
    last_use: Vec<u64>,
    /// per layer: tokens seen
    clock: Vec<u64>,
    /// experts copied into the bank so far
    pub uploads: usize,
    /// page-locked host memory for every expert of the group, one slot-sized record per key, and which records
    /// are filled; with it the device copies the misses itself
    host: Option<(Pinned, Vec<bool>, Kernel, Shared<u64>, Shared<u64>)>,
    /// experts copied into the page-locked memory so far
    pub pinned: usize,
    dev: Option<DevPlan>,
}

impl ExpertBank {
    /// A bank for the experts of `layers`, `slot_bytes` each.
    /// `pin`: the experts get page-locked host memory, filled on first use; else misses are copied from the model
    /// file's mapping.
    /// `per_chunk`: slots per allocation; `n_slots` is rounded down to whole allocations. None for one allocation.
    pub fn new(
        gpu: &Gpu,
        slot_bytes: usize,
        n_slots: usize,
        n_expert: usize,
        layers: Vec<usize>,
        pin: bool,
        per_chunk: Option<usize>,
    ) -> Result<ExpertBank, String> {
        let per_chunk = per_chunk.unwrap_or(n_slots).max(1);
        let n_chunks = (n_slots / per_chunk).clamp(1, MAX_CHUNKS);
        let host = if pin {
            let keys = layers.len() * n_expert;
            Some((gpu.pin(keys * slot_bytes)?, vec![false; keys], gpu.kernel("elb_fetch")?, gpu.shared(64)?, gpu.shared(64)?))
        } else {
            None
        };
        let mut bank = ExpertBank {
            layers,
            host,
            dev: None,
            pinned: 0,
            chunks: Vec::new(),
            per_chunk,
            table: gpu.alloc::<u64>(MAX_CHUNKS)?,
            slot_bytes,
            n_slots: 0,
            n_expert,
            slot_of: HashMap::new(),
            key_of: Vec::new(),
            class_of: Vec::new(),
            stamp: Vec::new(),
            seq: 0,
            crf: Vec::new(),
            last_use: Vec::new(),
            clock: Vec::new(),
            uploads: 0,
        };
        for _ in 0..n_chunks {
            bank.add_chunk(gpu)?;
        }
        Ok(bank)
    }

    /// The first key of layer `il`.
    fn key0(&self, il: usize) -> Result<usize, String> {
        let at = self.layers.iter().position(|l| *l == il).ok_or_else(|| format!("layer {il} has another expert bank"))?;
        Ok(at * self.n_expert)
    }

    /// Whether every expert is in page-locked memory, so that `fetch_to` can copy any of them.
    pub fn can_fetch(&self) -> bool {
        self.host.as_ref().is_some_and(|h| self.pinned == h.1.len())
    }

    /// The device address of expert `e` of layer `il`, if the bank holds it. With plans made on the device, only
    /// right once the host has followed them.
    pub fn addr_of(&self, il: usize, e: usize) -> Option<u64> {
        self.slot_of.get(&(self.key0(il).ok()? + e)).map(|s| self.addr(*s))
    }

    /// Where the record of expert `e` of layer `il` starts in the page-locked memory, in units of 16 bytes.
    pub fn record_of(&self, il: usize, e: usize) -> Result<u64, String> {
        Ok(((self.key0(il)? + e) * (self.slot_bytes / 16)) as u64)
    }

    /// Launches the copy of `n` experts from page-locked memory to device addresses outside the bank: expert m
    /// from `src_off[m]` (`record_of`) to `dst[m]`. The bank's own slots and records do not change.
    pub fn fetch_to(&mut self, gpu: &Gpu, src_off: &DevBuf<u64>, dst: &DevBuf<u64>, n: usize) -> Result<(), String> {
        let Some((mem, _, k_fetch, ..)) = &self.host else { return Err("no page-locked memory".into()) };
        self.uploads += n;
        gpu.fetch_n(k_fetch, mem, src_off, dst, n, self.slot_bytes, FETCH_BLOCKS)
    }

    /// What the kernels take to find a slot: the list of allocations and the slots in each.
    pub fn mem(&self) -> (&DevBuf<u64>, usize) {
        (&self.table, self.per_chunk)
    }

    /// Bytes of one allocation: what `drop_chunk` gives back.
    pub fn chunk_bytes(&self) -> usize {
        self.per_chunk * self.slot_bytes
    }

    fn addr(&self, slot: usize) -> u64 {
        self.chunks[slot / self.per_chunk].addr() + ((slot % self.per_chunk) * self.slot_bytes) as u64
    }

    fn write_table(&self, gpu: &Gpu) -> Result<(), String> {
        let addrs: Vec<u64> = self.chunks.iter().map(|c| c.addr()).collect();
        let bytes: Vec<u8> = addrs.iter().flat_map(|a| a.to_ne_bytes()).collect();
        gpu.write_any(&self.table, &bytes)
    }

    /// One more allocation of slots. Waits for the device first.
    pub fn add_chunk(&mut self, gpu: &Gpu) -> Result<(), String> {
        if self.chunks.len() == MAX_CHUNKS {
            return Err("the expert bank has no room for another allocation".into());
        }
        gpu.sync()?;
        self.chunks.push(gpu.alloc::<u8>(self.per_chunk * self.slot_bytes)?);
        self.n_slots += self.per_chunk;
        self.write_table(gpu)
    }

    /// Gives the last allocation back, and with it the experts in its slots; they are fetched again when chosen.
    /// False when only one allocation is left. Not while a step's kernels may still run.
    pub fn drop_chunk(&mut self, gpu: &Gpu) -> Result<bool, String> {
        if self.chunks.len() <= 1 {
            return Ok(false);
        }
        gpu.sync()?;
        self.chunks.pop();
        self.n_slots -= self.per_chunk;
        while self.key_of.len() > self.n_slots {
            if let Some(key) = self.key_of.pop() {
                self.slot_of.remove(&key);
                if let Some(d) = &self.dev {
                    d.slot_tab.set(key, -1);
                    d.key_tab.set(self.key_of.len(), -1);
                }
            }
            self.class_of.pop();
            self.stamp.pop();
        }
        self.write_table(gpu)?;
        Ok(true)
    }

    fn touch(&mut self, slot: usize, key: usize) {
        self.seq += 1;
        self.stamp[slot] = self.seq;
        self.class_of[slot] = (self.crf[key].log2() as usize).min(N_CLASS - 1) as u8;
    }

    /// The slot to give up for the layer at place `at`: per class the least recently used one that this step does
    /// not use, then the one with the largest age / 2^class.
    fn victim(&self, at: usize, chosen: &[u32]) -> Option<usize> {
        let mut cand = [usize::MAX; N_CLASS];
        for s in 0..self.key_of.len() {
            let key = self.key_of[s];
            if key / self.n_expert == at && chosen.contains(&((key % self.n_expert) as u32)) {
                continue;
            }
            let c = self.class_of[s] as usize;
            if cand[c] == usize::MAX || self.stamp[s] < self.stamp[cand[c]] {
                cand[c] = s;
            }
        }
        let mut best: Option<(usize, f64)> = None;
        for (c, &s) in cand.iter().enumerate() {
            if s == usize::MAX {
                continue;
            }
            let key = self.key_of[s];
            let age = self.clock[key / self.n_expert] - self.last_use[key];
            let score = age as f64 / (1u64 << c) as f64;
            if best.is_none_or(|b| score > b.1) {
                best = Some((s, score));
            }
        }
        best.map(|b| b.0)
    }

    /// Fills the page-locked memory with every expert of the given layers, on several threads. `done` gets each
    /// layer's matrices once all of its experts are copied.
    fn pin_all(&mut self, layers: &[Experts], done: impl Fn(&[u8]) + Sync) -> Result<(), String> {
        let Some((mem, filled, ..)) = &mut self.host else { return Err("no page-locked memory".into()) };
        let (slot_bytes, ne) = (self.slot_bytes, self.n_expert);
        let same = |w: &Experts| w.iter().all(|m| m.len().is_multiple_of(ne)) && w.iter().map(|m| m.len()).sum::<usize>() == ne * slot_bytes;
        if layers.len() * ne != filled.len() || filled.len() * slot_bytes != mem.len() || !layers.iter().all(same) {
            return Err("the layers do not match the page-locked memory".into());
        }
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        // each thread gets the records of its own experts
        let mut shares: Vec<Vec<(usize, &mut [u8])>> = (0..threads).map(|_| Vec::new()).collect();
        for (key, record) in mem.bytes_mut().chunks_exact_mut(slot_bytes).enumerate() {
            shares[key % threads].push((key, record));
        }
        let left: Vec<AtomicUsize> = layers.iter().map(|_| AtomicUsize::new(ne)).collect();
        let (left, done) = (&left, &done);
        std::thread::scope(|sc| {
            for share in shares {
                sc.spawn(move || {
                    for (key, record) in share {
                        let mut at = 0;
                        for part in expert(layers[key / ne], key % ne, ne) {
                            record[at..at + part.len()].copy_from_slice(part);
                            at += part.len();
                        }
                        if left[key / ne].fetch_sub(1, Ordering::AcqRel) == 1 {
                            layers[key / ne].into_iter().filter(|m| !m.is_empty()).for_each(done);
                        }
                    }
                });
            }
        });
        self.pinned = filled.len();
        filled.fill(true);
        Ok(())
    }

    /// From here on the device finds and places the experts itself. Needs every expert in page-locked memory
    /// (`pin_all`) and an empty bank.
    pub fn plan_on_device(&mut self, gpu: &Gpu) -> Result<(), String> {
        let Some((_, filled, ..)) = &self.host else { return Err("no page-locked memory".into()) };
        if self.pinned != filled.len() || !self.key_of.is_empty() {
            return Err("the device can only plan for a bank that is empty and has every expert in page-locked memory".into());
        }
        let max_slots = MAX_CHUNKS * self.per_chunk;
        let d = DevPlan {
            k: gpu.kernel("elb_plan")?,
            slot_tab: gpu.shared(filled.len())?,
            key_tab: gpu.shared(max_slots)?,
            victims: gpu.shared(max_slots)?,
            cursor: gpu.alloc(1)?,
            restart: true,
            pending: 0,
            src_off: gpu.alloc(64)?,
            dst: gpu.alloc(64)?,
            n_fetch: gpu.alloc(1)?,
            held: gpu.alloc(64 * 5)?,
            brought: gpu.alloc(64 * 5)?,
        };
        d.slot_tab.write(&vec![-1; filled.len()]);
        d.key_tab.write(&vec![-1; max_slots]);
        self.dev = Some(d);
        Ok(())
    }

    /// Whether the device plans (`plan_on_device`).
    pub fn on_device(&self) -> bool {
        self.dev.is_some()
    }

    /// Before the first plan of a step: the order in which the device takes slots for missing experts. Free
    /// slots first, then the `VICTIMS_IN_ORDER` slots with the largest age / 2^class, oldest use first among
    /// equals, then the rest. Every plan of the step before must have been followed (`follow`).
    pub fn begin_step(&mut self) -> Result<(), String> {
        let Some(d) = &mut self.dev else { return Ok(()) };
        if d.pending != 0 {
            return Err("a step began before the host followed the plans of the step before".into());
        }
        let mut order: Vec<(f64, u64, i32)> = (0..self.key_of.len())
            .map(|s| {
                let key = self.key_of[s];
                let age = self.clock[key / self.n_expert] - self.last_use[key];
                (age as f64 / (1u64 << self.class_of[s]) as f64, self.stamp[s], s as i32)
            })
            .collect();
        let by_rule = |a: &(f64, u64, i32), b: &(f64, u64, i32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        if order.len() > VICTIMS_IN_ORDER {
            order.select_nth_unstable_by(VICTIMS_IN_ORDER, by_rule);
            order[..VICTIMS_IN_ORDER].sort_unstable_by(by_rule);
        } else {
            order.sort_unstable_by(by_rule);
        }
        let mut list: Vec<i32> = (self.key_of.len()..self.n_slots).map(|s| s as i32).collect();
        list.extend(order.iter().map(|o| o.2));
        d.victims.write(&list);
        d.restart = true;
        Ok(())
    }

    /// Launches the device's plan for the `n_sel` experts in `ids` of layer `il`; see `Gpu::plan`. With `split` it
    /// returns `uniq` in two lists: the experts that were in the bank, whose products need not wait for the copies
    /// this launches last, and the ones being copied. Both hold until the bank's next plan.
    pub fn launch_plan(
        &mut self,
        gpu: &Gpu,
        il: usize,
        ids: &DevBuf<i32>,
        n_sel: usize,
        slots: &DevBuf<i32>,
        uniq: &DevBuf<i32>,
        log: &DevBuf<i32>,
        split: bool,
    ) -> Result<Option<(DevBuf<i32>, DevBuf<i32>)>, String> {
        let key0 = self.key0(il)?;
        let (Some(d), Some((mem, _, k_fetch, ..))) = (&mut self.dev, &self.host) else { return Err("the device does not plan for this bank".into()) };
        d.pending += 1;
        let lists = (&d.src_off, &d.dst, &d.n_fetch);
        gpu.plan(
            &d.k,
            ids,
            n_sel,
            key0,
            self.n_expert,
            &d.slot_tab,
            &d.key_tab,
            &d.victims,
            self.n_slots,
            &d.cursor,
            std::mem::take(&mut d.restart),
            slots,
            uniq,
            log,
            lists,
            (&self.table, self.per_chunk),
            self.slot_bytes,
            split.then_some((&d.held, &d.brought)),
        )?;
        gpu.fetch_listed(k_fetch, mem, &d.src_off, &d.dst, &d.n_fetch, n_sel, self.slot_bytes, FETCH_BLOCKS)?;
        Ok(split.then(|| (d.held.slice(0, n_sel * 5), d.brought.slice(0, n_sel * 5))))
    }

    /// The host's side of a plan the device made for layer `il`: the use counts of `plan`, and the experts the
    /// device copied, as (expert, slot) in its order.
    pub fn follow(&mut self, il: usize, experts: &[u32], t: usize, copied: &[(u32, usize)]) -> Result<(), String> {
        let key0 = self.key0(il)?;
        let Some(d) = &mut self.dev else { return Err("the device does not plan for this bank".into()) };
        d.pending -= 1;
        route_log(format_args!("F {il} {t} {} {}", copied.len(), experts.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(" ")));
        let (at, keys) = (key0 / self.n_expert, key0 + self.n_expert);
        if self.crf.len() < keys {
            self.crf.resize(keys, 0.0);
            self.last_use.resize(keys, 0);
            self.clock.resize(at + 1, 0);
        }
        self.clock[at] += t as u64;
        let mut uniq: Vec<u32> = Vec::with_capacity(experts.len());
        for &e in experts {
            if e as usize >= self.n_expert {
                return Err(format!("the router chose expert {e}"));
            }
            if !uniq.contains(&e) {
                uniq.push(e);
            }
        }
        for &e in &uniq {
            let key = key0 + e as usize;
            let decayed = self.crf[key] * (-((self.clock[at] - self.last_use[key]) as f32) / HALF_LIFE).exp2();
            self.crf[key] = decayed + 1.0;
            self.last_use[key] = self.clock[at];
            if !copied.iter().any(|c| c.0 == e) {
                let slot = *self.slot_of.get(&key).ok_or("the host's record of the bank does not match the device's")?;
                self.touch(slot, key);
            }
        }
        for &(e, slot) in copied {
            let key = key0 + e as usize;
            if slot == self.key_of.len() && slot < self.n_slots {
                self.key_of.push(key);
                self.class_of.push(0);
                self.stamp.push(0);
            } else if slot < self.key_of.len() {
                self.slot_of.remove(&self.key_of[slot]);
                self.key_of[slot] = key;
            } else {
                return Err("the device filled a slot out of order".into());
            }
            self.slot_of.insert(key, slot);
            self.touch(slot, key);
            self.uploads += 1;
        }
        Ok(())
    }

    /// Microseconds per expert for the device to fetch `n` experts at a time from page-locked memory into the first slots, with
    /// `blocks` blocks per expert. Overwrites those slots, so only for a benchmark that is over.
    pub fn fetch_cost(&self, gpu: &Gpu, blocks: usize, n: usize) -> Result<f64, String> {
        let Some((mem, filled, k, src_off, dst_off)) = &self.host else { return Err("no page-locked memory".into()) };
        let offs: Vec<(usize, u64)> = (0..n).map(|i| ((i * 97 % filled.len()) * self.slot_bytes, self.addr(i))).collect();
        gpu.sync()?;
        let start = std::time::Instant::now();
        for _ in 0..200 {
            gpu.fetch(k, mem, &offs, self.slot_bytes, src_off, dst_off, blocks)?;
        }
        gpu.sync()?;
        Ok(1e6 * start.elapsed().as_secs_f64() / (200.0 * n as f64))
    }

    /// Finds a slot for each of the experts layer `il` chose for `t` tokens. Returns the missing ones and the device address
    /// each must be copied to before a kernel uses it; the bank counts them as there already.
    pub fn place(&mut self, il: usize, experts: &[u32], t: usize) -> Result<Vec<(u32, u64)>, String> {
        let missing = self.place_slots(il, experts, t)?;
        Ok(missing.into_iter().map(|(e, slot)| (e, self.addr(slot))).collect())
    }

    /// The slots of experts of layer `il` that all have one.
    pub fn slots_of(&self, il: usize, experts: &[u32]) -> Result<Vec<i32>, String> {
        let key0 = self.key0(il)?;
        experts.iter().map(|&e| self.slot_of.get(&(key0 + e as usize)).map(|s| *s as i32).ok_or_else(|| format!("expert {e} has no slot"))).collect()
    }

    fn place_slots(&mut self, il: usize, experts: &[u32], t: usize) -> Result<Vec<(u32, usize)>, String> {
        if let Some(e) = experts.iter().find(|&&e| e as usize >= self.n_expert) {
            return Err(format!("the router chose expert {e}"));
        }
        let key0 = self.key0(il)?;
        let (at, keys) = (key0 / self.n_expert, key0 + self.n_expert);
        if self.crf.len() < keys {
            self.crf.resize(keys, 0.0);
            self.last_use.resize(keys, 0);
            self.clock.resize(at + 1, 0);
        }
        self.clock[at] += t as u64;
        let mut uniq: Vec<u32> = Vec::with_capacity(experts.len());
        for &e in experts {
            if !uniq.contains(&e) {
                uniq.push(e);
            }
        }
        // count the use of every chosen expert and refresh the cached ones before any victim is picked
        let mut misses = Vec::new();
        for &e in &uniq {
            let key = key0 + e as usize;
            let decayed = self.crf[key] * (-((self.clock[at] - self.last_use[key]) as f32) / HALF_LIFE).exp2();
            self.crf[key] = decayed + 1.0;
            self.last_use[key] = self.clock[at];
            match self.slot_of.get(&key) {
                Some(&slot) => self.touch(slot, key),
                None => misses.push(e),
            }
        }
        let mut placed = Vec::with_capacity(misses.len());
        for e in misses {
            let key = key0 + e as usize;
            let slot = if self.key_of.len() < self.n_slots {
                self.key_of.push(key);
                self.class_of.push(0);
                self.stamp.push(0);
                self.key_of.len() - 1
            } else {
                let slot = self.victim(at, &uniq).ok_or("the expert bank is smaller than one step's experts")?;
                self.slot_of.remove(&self.key_of[slot]);
                self.key_of[slot] = key;
                slot
            };
            self.slot_of.insert(key, slot);
            self.touch(slot, key);
            self.uploads += 1;
            placed.push((e, slot));
        }
        Ok(placed)
    }

    /// The slots of the experts layer `il` chose for `t` tokens, copying the missing ones into the bank.
    pub fn plan(&mut self, gpu: &Gpu, il: usize, experts: &[u32], t: usize, all: Experts) -> Result<Vec<i32>, String> {
        if all.iter().map(|m| m.len()).sum::<usize>() != self.n_expert * self.slot_bytes {
            return Err("the expert does not fit the bank's slots".into());
        }
        let key0 = self.key0(il)?;
        let mut fetch = Vec::new();
        for (e, slot) in self.place_slots(il, experts, t)? {
            let key = key0 + e as usize;
            let (e, addr) = (e as usize, self.addr(slot));
            let parts = expert(all, e, self.n_expert);
            match &mut self.host {
                Some((mem, filled, ..)) if key < filled.len() => {
                    if !filled[key] {
                        let mut off = key * self.slot_bytes;
                        for part in parts {
                            mem.write(off, part);
                            off += part.len();
                        }
                        filled[key] = true;
                        self.pinned += 1;
                    }
                    fetch.push((key * self.slot_bytes, addr));
                }
                _ => {
                    let mut off = (slot % self.per_chunk) * self.slot_bytes;
                    for part in parts {
                        gpu.write(&self.chunks[slot / self.per_chunk], off, part)?;
                        off += part.len();
                    }
                }
            }
        }
        if let (Some((mem, _, k, src_off, dst_off)), false) = (&self.host, fetch.is_empty()) {
            // the caller has waited for the device, so the lists of the last fetch are free
            for (i, part) in fetch.chunks(src_off.len()).enumerate() {
                if i > 0 {
                    gpu.sync()?;
                }
                gpu.fetch(k, mem, part, self.slot_bytes, src_off, dst_off, FETCH_BLOCKS)?;
            }
        }
        self.slots_of(il, experts)
    }
}
