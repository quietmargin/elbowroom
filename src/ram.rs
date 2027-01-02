//! Experts in page-locked RAM, from which the card copies them, in blocks that can be given back while other programs need
//! the memory. What is not there is read from the model file when it is chosen, in place of the expert that was used
//! longest ago. Page-locked is the runtime's word: the system may still try to swap this memory out, and the card's work
//! stands still while it does, see docs/FINDINGS.md. Where an expert comes from changes the time a step takes and nothing else.
//!
//! No list of rarely used experts decides what goes: which ones are rare depends on the subject of the text.

use crate::bank::{expert, Experts};
use crate::gguf::Gguf;
use crate::give_back::{GiveBack, Rule, LOOK_EVERY};
use crate::hip::{Gpu, Kernel, Pinned, Shared};
use crate::system::ram::available;
use std::time::{Duration, Instant};

/// About the size of a block. Locking one takes some 42 ms, giving it back 13.
const BLOCK: usize = 256 << 20;
/// Threads that read from the file at once: more did not read more a second.
const READERS: usize = 8;
/// Threads that bring experts into their form.
const FORMERS: usize = 16;
/// Those a single one gets: to start more takes longer than they save.
const FORM_SHARE: usize = 4;
/// Threads that move experts between blocks.
const MOVERS: usize = 4;
/// Blocks of 256 of the card's threads that copy one expert. 4 do not fill the link when only one or two experts are
/// copied; 16 do, and 64 were no faster. Measured on one machine, an RX 9070 XT on PCIe 5 x16.
const FETCH_BLOCKS: usize = 16;
/// The most experts one launch copies.
const FETCH_MOST: usize = 512;

/// Which expert is in which slot. A slot is a place for one expert; `per` of them make a block. Knows nothing of the memory.
struct Places {
    per: usize,
    slot_of: Vec<Option<usize>>,
    key_of: Vec<Option<usize>>,
    /// per slot: the call that fetched it last
    stamp: Vec<u64>,
    now: u64,
}

/// What `Places::shrink` wants done: first the copies, from slot to slot, then the blocks go, the last one first. All by
/// the numbers from before.
#[derive(Debug, PartialEq)]
struct Shrink {
    moves: Vec<(usize, usize)>,
    blocks: Vec<usize>,
}

impl Places {
    fn new(per: usize, n_keys: usize) -> Places {
        Places { per, slot_of: vec![None; n_keys], key_of: Vec::new(), stamp: Vec::new(), now: 0 }
    }

    fn blocks(&self) -> usize {
        self.key_of.len() / self.per
    }

    fn grow(&mut self) {
        let n = self.key_of.len() + self.per;
        self.key_of.resize(n, None);
        self.stamp.resize(n, 0);
    }

    /// The slot of an expert that is there, which counts as fetched now.
    fn touch(&mut self, key: usize) -> Option<usize> {
        let slot = self.slot_of[key]?;
        self.stamp[slot] = self.now;
        Some(slot)
    }

    /// `n` slots to write to: empty ones, then those of the experts fetched longest ago, which are gone from then on. None if
    /// there are not so many that this call does not use. Until `put` a slot holds nothing, but it is not handed out again in
    /// this call.
    fn take(&mut self, n: usize) -> Option<Vec<usize>> {
        let mut free: Vec<usize> = (0..self.key_of.len()).filter(|s| self.stamp[*s] < self.now).collect();
        if free.len() < n {
            return None;
        }
        if n < free.len() {
            free.select_nth_unstable_by_key(n, |s| (self.key_of[*s].is_some(), self.stamp[*s], *s));
            free.truncate(n);
        }
        for &slot in &free {
            if let Some(key) = self.key_of[slot].take() {
                self.slot_of[key] = None;
            }
            self.stamp[slot] = self.now;
        }
        Some(free)
    }

    fn put(&mut self, slot: usize, key: usize) {
        self.key_of[slot] = Some(key);
        self.slot_of[key] = Some(slot);
    }

    /// `n` blocks fewer. The experts fetched longest ago go; the others in those blocks move to where such were.
    fn shrink(&mut self, n: usize) -> Shrink {
        let n = n.min(self.blocks());
        let mut order: Vec<usize> = (0..self.key_of.len()).collect();
        order.sort_by_key(|s| (self.key_of[*s].is_some(), self.stamp[*s]));
        let mut goes = vec![false; order.len()];
        for &s in &order[..n * self.per] {
            goes[s] = true;
        }
        // the blocks with the least to move
        let mut blocks: Vec<usize> = (0..self.blocks()).collect();
        blocks.sort_by_key(|b| goes[b * self.per..(b + 1) * self.per].iter().filter(|g| !**g).count());
        blocks.truncate(n);
        blocks.sort_by(|a, b| b.cmp(a));
        let leaves = |s: usize| blocks.contains(&(s / self.per));
        let from = (0..goes.len()).filter(|s| !goes[*s] && leaves(*s));
        let to = (0..goes.len()).filter(|s| goes[*s] && !leaves(*s));
        let moves: Vec<(usize, usize)> = from.zip(to).collect();
        for (s, _) in goes.iter().enumerate().filter(|g| *g.1) {
            self.key_of[s] = None;
        }
        for &(from, to) in &moves {
            self.key_of[to] = self.key_of[from].take();
            self.stamp[to] = self.stamp[from];
        }
        for b in &blocks {
            self.key_of.drain(b * self.per..(b + 1) * self.per);
            self.stamp.drain(b * self.per..(b + 1) * self.per);
        }
        self.slot_of.fill(None);
        for (s, key) in self.key_of.iter().enumerate() {
            if let Some(key) = key {
                self.slot_of[*key] = Some(s);
            }
        }
        Shrink { moves, blocks }
    }
}

/// When to look at the machine's RAM, and the rule for what to make of it.
struct Watch {
    rule: GiveBack,
    start: Instant,
    looked: Option<Instant>,
}

pub struct RamExperts<'a> {
    /// per layer with experts, by its place among them: the file they are in, and where
    layers: Vec<(&'a Gguf, Experts<'a>)>,
    n_expert: usize,
    record: usize,
    /// what is done to an expert as the file has it before the card sees it, with so many threads
    form: fn(&mut [u8], usize),
    places: Places,
    blocks: Vec<Pinned>,
    watch: Watch,
    k_fetch: Kernel,
    src: Shared<u64>,
    dst: Shared<u64>,
    /// experts read from the file since the start, those of `fill` left out
    pub from_file: usize,
}

impl<'a> RamExperts<'a> {
    /// Locks memory for the experts of `layers`, `record` bytes each, and fills it; `form` turns an expert as the file has it
    /// into what the card reads, in its place. Never more than `limit` bytes, never so
    /// much that less than `reserve` would be left for other programs, and never less than one block. An error if the free
    /// RAM cannot be read: memory nobody watches would not be given back.
    pub fn new(
        gpu: &Gpu,
        layers: Vec<(&'a Gguf, Experts<'a>)>,
        n_expert: usize,
        (record, form): (usize, fn(&mut [u8], usize)),
        limit: usize,
        reserve: usize,
    ) -> Result<RamExperts<'a>, String> {
        if n_expert == 0 || record == 0 || layers.iter().any(|(_, w)| w.iter().map(|m| m.len()).sum::<usize>() != n_expert * record) {
            return Err("experts in RAM: the layers do not have the size given".into());
        }
        let n_keys = layers.len() * n_expert;
        let per = (BLOCK / record).max(1);
        let block = per * record;
        let limit = limit.min(n_keys.div_ceil(per) * block);
        let room = available().ok_or("experts in RAM: how much of it is free cannot be read")?;
        let mut rule = GiveBack::new(Rule { limit, reserve, chunk: block, quiet: Duration::from_secs(30) });
        let budget = rule.look(Duration::ZERO, room);
        let mut ram = RamExperts {
            layers,
            n_expert,
            record,
            form,
            places: Places::new(per, n_keys),
            blocks: Vec::new(),
            watch: Watch { rule, start: Instant::now(), looked: None },
            k_fetch: gpu.kernel("elb_fetch")?,
            src: gpu.shared(FETCH_MOST)?,
            dst: gpu.shared(FETCH_MOST)?,
            from_file: 0,
        };
        // the same share of every layer
        let n_layers = ram.layers.len();
        let mut keys = (0..n_expert).flat_map(|e| (0..n_layers).map(move |il| il * n_expert + e));
        while ram.blocks.is_empty() || (ram.bytes() + block <= budget && available().is_some_and(|a| a >= reserve + block)) {
            ram.add_block(gpu)?;
            let first = ram.places.key_of.len() - per;
            let part: Vec<(usize, usize)> = keys.by_ref().take(per).enumerate().map(|(i, key)| (first + i, key)).collect();
            ram.load(&part)?;
        }
        Ok(ram)
    }

    /// Bytes of page-locked memory now.
    pub fn bytes(&self) -> usize {
        self.blocks.iter().map(Pinned::len).sum()
    }

    /// Bytes of one block.
    pub fn block(&self) -> usize {
        self.places.per * self.record
    }

    fn add_block(&mut self, gpu: &Gpu) -> Result<(), String> {
        self.blocks.push(gpu.pin_block(self.block())?);
        self.places.grow();
        Ok(())
    }

    /// The memory of every slot. No kernel may be reading one that is written to.
    fn records(&mut self) -> Vec<Option<&mut [u8]>> {
        self.blocks.iter_mut().flat_map(|b| b.bytes_mut().chunks_exact_mut(self.record)).map(Some).collect()
    }

    /// Reads experts from the file: (slot, key) each. They are in their places only if all went well.
    fn load(&mut self, part: &[(usize, usize)]) -> Result<(), String> {
        let n = self.n_expert;
        let sources: Vec<(&Gguf, Experts)> = part.iter().map(|(_, key)| (self.layers[key / n].0, expert(self.layers[key / n].1, key % n, n))).collect();
        let mut records = self.records();
        // each matrix is a piece of its own: they are far apart in the file
        let mut work: Vec<(&Gguf, &[u8], &mut [u8])> = Vec::with_capacity(2 * part.len());
        for ((slot, _), (g, from)) in part.iter().zip(sources) {
            let mut to = records[*slot].take().ok_or("experts in RAM: a slot is written twice")?;
            for matrix in from.into_iter().filter(|m| !m.is_empty()) {
                let (head, rest) = to.split_at_mut(matrix.len());
                work.push((g, matrix, head));
                to = rest;
            }
        }
        in_threads(&mut work, READERS, |w| w.iter_mut().try_for_each(|(g, from, to)| g.read(from, to)))?;
        let form = self.form;
        let mut records = self.records();
        let mut work: Vec<&mut [u8]> = part.iter().filter_map(|(slot, _)| records[*slot].take()).collect();
        // of few experts each gets several
        let threads = (FORM_SHARE / work.len().max(1)).max(1);
        in_threads(&mut work, FORMERS, |w| {
            w.iter_mut().for_each(|r| form(r, threads));
            Ok(())
        })?;
        for &(slot, key) in part {
            self.places.put(slot, key);
        }
        Ok(())
    }

    /// Copies the first `bytes` of experts of the layer at place `il` to the card: (expert, device address) each, no expert
    /// twice. What is not in RAM is read from the file first. The caller has waited for the device, as for `ExpertBank::plan`.
    pub fn fetch(&mut self, gpu: &Gpu, il: usize, wanted: &[(u32, u64)], bytes: usize) -> Result<(), String> {
        let experts: Vec<u32> = wanted.iter().map(|w| w.0).collect();
        self.in_parts(gpu, il, &experts, |ram, part, at| {
            let copies: Vec<(u64, u64)> = at.iter().zip(&wanted[part]).map(|(a, w)| (*a, w.1)).collect();
            gpu.fetch_at(&ram.k_fetch, &copies, bytes, &ram.src, &ram.dst, FETCH_BLOCKS)
        })
    }

    /// Calls `launch` with the addresses of `experts` of the layer at place `il`, as many at a time as RAM can hold, and waits
    /// for the device between the calls. No expert twice.
    pub fn in_parts(
        &mut self,
        gpu: &Gpu,
        il: usize,
        experts: &[u32],
        mut launch: impl FnMut(&Self, std::ops::Range<usize>, &[u64]) -> Result<(), String>,
    ) -> Result<(), String> {
        let most = FETCH_MOST.min(self.places.key_of.len());
        for (i, part) in experts.chunks(most).enumerate() {
            if i > 0 {
                // the launches before read lists that are written to now
                gpu.sync()?;
            }
            let at = self.find(gpu, il, part)?;
            launch(self, i * most..i * most + part.len(), &at)?;
        }
        Ok(())
    }

    /// The addresses at which the card reads `experts` of the layer at place `il`, each given once and all used now: none
    /// makes way for another. What is not in RAM is read from the file first, after a wait for the device.
    pub fn find(&mut self, gpu: &Gpu, il: usize, experts: &[u32]) -> Result<Vec<u64>, String> {
        self.places.now += 1;
        let keys: Vec<usize> = experts.iter().map(|e| il * self.n_expert + *e as usize).collect();
        // those that are there first, so that none of them has to make way
        let missing: Vec<usize> = keys.iter().copied().filter(|k| self.places.touch(*k).is_none()).collect();
        if !missing.is_empty() {
            gpu.sync()?;
            let slots = self.places.take(missing.len()).ok_or("experts in RAM: fewer slots than one launch's experts")?;
            self.from_file += missing.len();
            self.load(&slots.into_iter().zip(missing).collect::<Vec<_>>())?;
        }
        keys.iter()
            .map(|key| {
                let slot = self.places.slot_of[*key].ok_or("experts in RAM: one is not where it was put")?;
                Ok(self.blocks[slot / self.places.per].addr() + (slot % self.places.per * self.record) as u64)
            })
            .collect()
    }

    /// Makes the memory as many whole blocks as fit in `bytes`, at least one. New blocks are empty and fill as experts are
    /// chosen. Between steps.
    pub fn resize(&mut self, gpu: &Gpu, bytes: usize) -> Result<(), String> {
        let most = self.places.slot_of.len().div_ceil(self.places.per);
        let want = (bytes / self.block()).clamp(1, most);
        let now = self.blocks.len();
        if want < now {
            gpu.sync()?;
            let Shrink { moves, blocks } = self.places.shrink(now - want);
            let mut records = self.records();
            let mut work = Vec::with_capacity(moves.len());
            for (from, to) in moves {
                let pair = records[from].take().zip(records[to].take());
                work.push(pair.ok_or("experts in RAM: a slot is moved twice")?);
            }
            in_threads(&mut work, MOVERS, |w| {
                w.iter_mut().for_each(|(from, to)| to.copy_from_slice(from));
                Ok(())
            })?;
            drop(records);
            for b in blocks {
                self.blocks.remove(b);
            }
        }
        for _ in now..want {
            self.add_block(gpu)?;
        }
        Ok(())
    }

    /// Looks at what other programs need, if it is time to, and gives blocks back at once or takes one after a quiet time.
    /// Between steps, and about ten times a second while there are none.
    pub fn give_back(&mut self, gpu: &Gpu) -> Result<(), String> {
        if self.watch.looked.is_some_and(|t| t.elapsed() < LOOK_EVERY) {
            return Ok(());
        }
        self.watch.looked = Some(Instant::now());
        // no reading: the memory stays as it is
        let Some(free) = available() else { return Ok(()) };
        let had = self.bytes();
        let budget = self.watch.rule.look(self.watch.start.elapsed(), free + had);
        self.resize(gpu, budget)?;
        if self.bytes() != had && std::env::var_os("ELBOW_MEM").is_some() {
            println!(
                "RAM: {} MiB available, {} -> {} MiB of experts, in {:.0} ms",
                free >> 20,
                had >> 20,
                self.bytes() >> 20,
                1e3 * self.watch.looked.map_or(0.0, |t| t.elapsed().as_secs_f64())
            );
        }
        Ok(())
    }
}

/// Splits `work` among up to `most` threads. One piece needs none.
pub fn in_threads<T: Send>(work: &mut [T], most: usize, run: impl Fn(&mut [T]) -> Result<(), String> + Sync) -> Result<(), String> {
    if work.len() < 2 {
        return run(work);
    }
    let each = work.len().div_ceil(most);
    std::thread::scope(|sc| {
        let run = &run;
        let threads: Vec<_> = work.chunks_mut(each).map(|part| sc.spawn(move || run(part))).collect();
        threads.into_iter().try_for_each(|t| t.join().unwrap_or_else(|_| Err("a thread stopped".into())))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two blocks of three slots with the experts 0 to 5, fetched in the order given.
    fn places(order: &[usize]) -> Places {
        let mut p = Places::new(3, 10);
        p.grow();
        p.grow();
        (0..6).for_each(|i| p.put(i, i));
        for &key in order {
            p.now += 1;
            p.touch(key);
        }
        p
    }

    #[test]
    fn the_expert_fetched_longest_ago_makes_way() {
        let mut p = places(&[5, 3, 0, 1, 2, 4]);
        p.now += 1;
        assert_eq!(p.take(1), Some(vec![5]));
        p.put(5, 9);
        assert_eq!((p.slot_of[5], p.slot_of[9]), (None, Some(5)));
        assert_eq!(p.take(1), Some(vec![3]));
    }

    #[test]
    fn a_call_never_overwrites_what_it_uses() {
        let mut p = places(&[0, 1, 2, 3, 4, 5]);
        p.now += 1;
        p.touch(0);
        assert_eq!(p.take(6), None);
        let mut taken = p.take(3).unwrap();
        taken.sort();
        assert_eq!(taken, [1, 2, 3]);
        assert_eq!(p.take(3), None);
        assert_eq!(p.take(2).map(|s| s.len()), Some(2));
        assert_eq!(p.slot_of[0], Some(0));
    }

    #[test]
    fn empty_slots_are_used_first() {
        let mut p = places(&[0, 1, 2, 3, 4, 5]);
        p.grow();
        p.now += 1;
        assert_eq!(p.take(1), Some(vec![6]));
        assert_eq!(p.slot_of[0], Some(0));
    }

    #[test]
    fn shrinking_keeps_the_experts_fetched_last() {
        // 1, 3 and 5 were fetched last; they end up together, each with its own content
        let mut p = places(&[0, 2, 4, 1, 3, 5]);
        let mut memory: Vec<Option<usize>> = p.key_of.clone();
        let s = p.shrink(1);
        assert_eq!(s.blocks.len(), 1);
        assert_eq!(s.moves.len(), 1);
        for (from, to) in s.moves {
            memory[to] = memory[from];
        }
        memory.drain(s.blocks[0] * 3..(s.blocks[0] + 1) * 3);
        assert_eq!(memory, p.key_of);
        let mut left: Vec<usize> = p.key_of.iter().flatten().copied().collect();
        left.sort();
        assert_eq!(left, [1, 3, 5]);
        for key in 0..10 {
            assert_eq!(p.slot_of[key], p.key_of.iter().position(|k| *k == Some(key)));
        }
    }

    #[test]
    fn shrinking_and_growing_at_random_loses_track_of_nothing() {
        let (per, n_keys) = (4, 60);
        let mut p = Places::new(per, n_keys);
        let mut memory: Vec<Option<usize>> = Vec::new();
        let mut x = 7usize;
        let mut random = |n: usize| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        for _ in 0..2000 {
            let blocks = 1 + random(15);
            if blocks < p.blocks() {
                let s = p.shrink(p.blocks() - blocks);
                for (from, to) in s.moves {
                    memory[to] = memory[from];
                }
                for b in s.blocks {
                    memory.drain(b * per..(b + 1) * per);
                }
            }
            while p.blocks() < blocks {
                p.grow();
                memory.resize(memory.len() + per, None);
            }
            p.now += 1;
            let key = random(n_keys);
            if p.touch(key).is_none() {
                let slot = p.take(1).unwrap()[0];
                memory[slot] = Some(key);
                p.put(slot, key);
            }
            for (key, slot) in p.slot_of.iter().enumerate() {
                assert!(slot.is_none_or(|s| memory[s] == Some(key) && p.key_of[s] == Some(key)));
            }
            assert_eq!(p.slot_of.iter().flatten().count(), p.key_of.iter().flatten().count());
        }
    }
}
