//! Where a read of many tokens finds its experts: those the bank holds are used where they are, the others are copied
//! from RAM into a scratch area, in rounds if they are more than it holds. They stay there while the
//! reads that follow are for the same layer. The bank does not change.

use crate::bank::ExpertBank;
use crate::hip::{DevBuf, Gpu};

/// The scratch area and the lists the kernels take, which all layers share. It knows a layer by its number alone, so
/// layers of the same number in different banks need one each.
pub struct ReadExperts {
    /// per distinct expert of a layer: where it is, and its selections in `sels` as (first, count)
    pub addr: DevBuf<u64>,
    pub span: DevBuf<i32>,
    pub sels: DevBuf<i32>,
    /// per expert to fetch: its record in page-locked memory and where it goes in `scratch`
    src_off: DevBuf<u64>,
    dst: DevBuf<u64>,
    scratch: DevBuf<u8>,
    slot_bytes: usize,
    held: Held,
}

/// What the scratch area holds: the layer, and the expert in each slot.
struct Held {
    il: usize,
    slot_exp: Vec<Option<usize>>,
}

/// Experts of `addr` and `span` whose products can run once the last `fetch` of them are copied.
#[derive(Debug, PartialEq, Clone, Copy)]
pub struct Round {
    pub first: usize,
    pub count: usize,
    fetch: usize,
}

/// A layer's experts in the order they are used.
pub struct Found {
    pub rounds: Vec<Round>,
    /// as on the card
    pub addr: Vec<u64>,
    pub span: Vec<i32>,
    /// the experts
    order: Vec<u32>,
}

impl Found {
    /// What round `r` has to copy: (expert, device address) each.
    pub fn copies(&self, r: usize) -> Vec<(u32, u64)> {
        let Round { first, count, fetch } = self.rounds[r];
        (first + count - fetch..first + count).map(|i| (self.order[i], self.addr[i])).collect()
    }

    /// The experts of round `r`, and how many of them are there already; those come first.
    pub fn round(&self, r: usize) -> (&[u32], usize) {
        let Round { first, count, fetch } = self.rounds[r];
        (&self.order[first..first + count], count - fetch)
    }
}

/// The selections of each of `n_expert` experts. None if one is out of range.
pub fn by_expert(chosen: &[i32], n_expert: usize) -> Option<Vec<Vec<i32>>> {
    let mut by_exp: Vec<Vec<i32>> = vec![Vec::new(); n_expert];
    for (s, &e) in chosen.iter().enumerate() {
        by_exp.get_mut(e as usize)?.push(s as i32);
    }
    Some(by_exp)
}

/// Where an expert of a read is.
#[derive(Debug, PartialEq, Clone, Copy)]
enum At {
    Bank(u64),
    Slot(usize),
}

impl Held {
    /// The experts that `used` marks, those that are ready first; the last `misses` of them have to be copied to their
    /// slots, in the rounds given.
    fn place(&mut self, il: usize, used: &[bool], in_bank: impl Fn(usize) -> Option<u64>) -> (Vec<(usize, At)>, usize, Vec<Round>) {
        let slots = self.slot_exp.len();
        if self.il != il {
            self.il = il;
            self.slot_exp.fill(None);
        }
        let mut in_scratch: Vec<Option<usize>> = vec![None; used.len()];
        for (slot, e) in self.slot_exp.iter().enumerate() {
            if let Some(e) = e {
                in_scratch[*e] = Some(slot);
            }
        }
        let (mut order, mut misses): (Vec<(usize, At)>, Vec<usize>) = (Vec::new(), Vec::new());
        for e in (0..used.len()).filter(|e| used[*e]) {
            match (in_bank(e), in_scratch[e]) {
                (Some(at), _) => order.push((e, At::Bank(at))),
                (None, Some(slot)) => order.push((e, At::Slot(slot))),
                (None, None) => misses.push(e),
            }
        }
        // round 0 fetches into the slots that hold nothing this call needs, the empty ones first; a later round
        // may write over any slot, since what was there is done
        let mut free: Vec<usize> = (0..slots).filter(|s| self.slot_exp[*s].is_none()).collect();
        free.extend((0..slots).filter(|s| self.slot_exp[*s].is_some_and(|e| !used[e])));
        let fetch0 = misses.len().min(free.len());
        let n_ready = order.len();
        for (i, &e) in misses.iter().enumerate() {
            let slot = if i < fetch0 { free[i] } else { (i - fetch0) % slots };
            self.slot_exp[slot] = Some(e);
            order.push((e, At::Slot(slot)));
        }
        // round 0: the experts that are ready and the first fetches; then the fetches that are left
        let mut rounds = Vec::new();
        let (mut first, mut fetched) = (0, 0);
        while first < order.len() {
            let fetch = if first == 0 { fetch0 } else { (misses.len() - fetched).min(slots) };
            let count = if first == 0 { n_ready + fetch } else { fetch };
            rounds.push(Round { first, count, fetch });
            first += count;
            fetched += fetch;
        }
        (order, misses.len(), rounds)
    }
}

impl ReadExperts {
    /// For up to `n_sel` selections of `n_expert` experts, with a scratch area of `slots` of `slot_bytes`.
    pub fn new(gpu: &Gpu, n_expert: usize, n_sel: usize, slots: usize, slot_bytes: usize) -> Result<ReadExperts, String> {
        let slots = slots.max(1);
        Ok(ReadExperts {
            addr: gpu.alloc(n_expert)?,
            span: gpu.alloc(2 * n_expert)?,
            sels: gpu.alloc(n_sel)?,
            src_off: gpu.alloc(n_expert)?,
            dst: gpu.alloc(n_expert)?,
            scratch: gpu.alloc(slots * slot_bytes)?,
            slot_bytes,
            held: Held { il: usize::MAX, slot_exp: vec![None; slots] },
        })
    }

    /// Finds a place for every expert of layer `il` that `by_exp` (see `by_expert`) has selections for, and puts the lists
    /// on the card. The device must be done with those of the read before. `bank`: None if the experts have no slots there.
    /// `from_bank`: the bank has the experts in
    /// page-locked memory and `fetch` copies them; else the caller does, see `Found::copies`.
    pub fn list(&mut self, gpu: &Gpu, bank: Option<&ExpertBank>, il: usize, by_exp: &[Vec<i32>], from_bank: bool) -> Result<Found, String> {
        let used: Vec<bool> = by_exp.iter().map(|s| !s.is_empty()).collect();
        let (order, n_miss, rounds) = self.held.place(il, &used, |e| bank.and_then(|b| b.addr_of(il, e)));
        let (mut addr, mut span, mut sels) = (Vec::with_capacity(order.len()), Vec::with_capacity(2 * order.len()), Vec::new());
        for (e, at) in &order {
            addr.push(match at {
                At::Bank(a) => *a,
                At::Slot(slot) => self.scratch.addr() + (slot * self.slot_bytes) as u64,
            });
            span.extend([sels.len() as i32, by_exp[*e].len() as i32]);
            sels.extend(&by_exp[*e]);
        }
        gpu.put(&self.addr, &addr)?;
        gpu.put(&self.span, &span)?;
        gpu.put(&self.sels, &sels)?;
        if let Some(bank) = bank.filter(|_| n_miss > 0 && from_bank) {
            let ready = order.len() - n_miss;
            let src_off = order[ready..].iter().map(|(e, _)| bank.record_of(il, *e)).collect::<Result<Vec<u64>, String>>()?;
            gpu.put(&self.src_off, &src_off)?;
            gpu.put(&self.dst, &addr[ready..])?;
        }
        Ok(Found { rounds, addr, span, order: order.iter().map(|o| o.0 as u32).collect() })
    }

    /// What the scratch area holds counts as gone.
    pub fn forget(&mut self) {
        self.held.slot_exp.fill(None);
    }

    /// Launches the copies of round `r`.
    pub fn fetch(&self, gpu: &Gpu, bank: &mut ExpertBank, found: &Found, r: usize) -> Result<(), String> {
        let before: usize = found.rounds[..r].iter().map(|r| r.fetch).sum();
        let n = found.rounds[r].fetch;
        if n == 0 {
            return Ok(());
        }
        bank.fetch_to(gpu, &self.src_off.slice(before, n), &self.dst.slice(before, n), n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selections_are_listed_by_expert() {
        assert_eq!(by_expert(&[2, 0, 2], 3), Some(vec![vec![1], vec![], vec![0, 2]]));
        assert_eq!(by_expert(&[3], 3), None);
        assert_eq!(by_expert(&[-1], 3), None);
    }

    #[test]
    fn experts_that_are_there_come_first_and_the_others_in_rounds() {
        let mut held = Held { il: usize::MAX, slot_exp: vec![None; 2] };
        let bank = |e| (e == 4).then_some(77);
        // 4 is in the bank; 1, 2, 3, 5 are copied two at a time
        let (order, misses, rounds) = held.place(0, &[false, true, true, true, true, true], bank);
        assert_eq!(order, [(4, At::Bank(77)), (1, At::Slot(0)), (2, At::Slot(1)), (3, At::Slot(0)), (5, At::Slot(1))]);
        assert_eq!((misses, rounds), (4, vec![Round { first: 0, count: 3, fetch: 2 }, Round { first: 3, count: 2, fetch: 2 }]));
        // the same layer again: 5 is still there and keeps its slot, 0 takes the other
        let (order, misses, _) = held.place(0, &[true, false, false, false, false, true], bank);
        assert_eq!((order, misses), (vec![(5, At::Slot(1)), (0, At::Slot(0))], 1));
        // another layer: nothing of it is there
        assert_eq!(held.place(1, &[true, false, false, false, false, true], |_| None).1, 2);
    }

    #[test]
    fn a_slot_is_not_overwritten_before_its_expert_is_used() {
        let mut held = Held { il: 0, slot_exp: vec![Some(0), Some(1)] };
        // both slots are needed in round 0, so the copy waits for round 1
        let (order, _, rounds) = held.place(0, &[true, true, true], |_| None);
        assert_eq!(order[2], (2, At::Slot(0)));
        assert_eq!(rounds, [Round { first: 0, count: 2, fetch: 0 }, Round { first: 2, count: 1, fetch: 1 }]);
    }
}
