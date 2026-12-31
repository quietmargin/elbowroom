//! The card memory of a pass: the expert banks take what the attention caches leave, and give it back as those grow or
//! as other programs need it. A model owns a `Memory`, says how large its caches get, and calls it between its steps
//! and layers; nothing here knows what a layer is made of.

use crate::bank::Banks;
use crate::give_back::{GiveBack, Rule, LOOK_EVERY};
use crate::hip::Gpu;

/// Tokens the attention caches grow by.
const CTX_STEP: usize = 4096;

/// The attention caches start small and grow with the context; the expert bank takes the device memory they
/// leave under `budget` and gives it back as they grow.
struct Elastic {
    /// the most bytes of device buffers, see `hip::allocated`
    limit: usize,
    /// what the bank goes by: `limit`, or less while other programs need card memory, see `give_back`
    budget: usize,
    sharing: Option<Sharing>,
    max_ctx: usize,
    /// bytes of device buffers when the bank last got the slots the budget allows; 0 for not yet
    settled: usize,
}

impl Elastic {
    /// The bytes of device buffers to stay within when `need` more are wanted: the budget, or more if the bank
    /// would be left with fewer than `LEAST_SLOTS`, but never more than the limit.
    fn target(&self, banks: &Banks, need: usize) -> usize {
        let fixed = crate::hip::allocated().saturating_sub(banks.bytes());
        self.budget.max(fixed + need + LEAST_SLOTS * banks.chunk_bytes()).min(self.limit)
    }

    /// The bank gives up slots until `need` more bytes fit. False if they do not even then.
    fn make_room(&self, banks: &Banks, gpu: &Gpu, need: usize) -> Result<bool, String> {
        let target = self.target(banks, need);
        while crate::hip::allocated() + need > target && banks.drop_chunk(gpu)? {}
        Ok(crate::hip::allocated() + need <= self.limit)
    }

    /// Looks at what other programs need, if it is time to. True if the budget is another one now.
    fn look(&mut self) -> bool {
        let limit = self.limit;
        let Some(budget) = self.sharing.as_mut().and_then(|s| s.look(limit)) else { return false };
        std::mem::replace(&mut self.budget, budget) != budget
    }

    /// With ELBOW_MEM set: a line when the bank had `before` slots per layer and has `now`.
    fn report(&self, before: usize, now: usize) {
        if before != now && std::env::var_os("ELBOW_MEM").is_some() {
            println!("card memory: {} MiB for buffers, {} in use; {before} -> {now} slots per layer", self.budget >> 20, crate::hip::allocated() >> 20);
        }
    }
}

/// Slots per layer the bank keeps when other programs need card memory.
const LEAST_SLOTS: usize = 32;

/// Card memory given back to other programs, see `Memory::share`.
struct Sharing {
    rule: GiveBack,
    card: Box<dyn crate::system::card::Room>,
    start: std::time::Instant,
    /// when the card was last looked at
    looked: Option<std::time::Instant>,
    /// ELBOW_BUDGET_JUMPS=<seed>: another size at every chance to look, whatever the card holds, for a check:
    /// where the experts are must not change a bit
    jumps: Option<u64>,
}

impl Sharing {
    /// The bytes the engine may take now, if it is time for another look.
    fn look(&mut self, limit: usize) -> Option<usize> {
        if let Some(x) = &mut self.jumps {
            // xorshift
            *x ^= *x << 13;
            *x ^= *x >> 7;
            *x ^= *x << 17;
            return Some(limit - *x as usize % (limit / 2).max(1));
        }
        if self.looked.is_some_and(|t| t.elapsed() < LOOK_EVERY) {
            return None;
        }
        self.looked = Some(std::time::Instant::now());
        let at = self.start.elapsed();
        let room = self.card.room(at, crate::hip::allocated())?;
        Some(self.rule.look(at, room))
    }
}

pub struct Memory {
    /// where the experts of the trunk layers are on the device
    pub banks: Banks,
    n_layer: usize,
    /// None: the banks have the slots they were made with, and the caches their full size
    elastic: Option<Elastic>,
}

impl Memory {
    /// `budget`: the most bytes of device buffers; None if nothing is to grow or shrink. `max_ctx`: tokens the
    /// context may reach.
    pub fn new(banks: Banks, n_layer: usize, budget: Option<usize>, max_ctx: usize) -> Memory {
        Memory { banks, n_layer, elastic: budget.map(|budget| Elastic { limit: budget, budget, sharing: None, max_ctx, settled: 0 }) }
    }

    /// The tokens the attention caches have room for at the start.
    pub fn first_ctx(elastic: bool, max_ctx: usize) -> usize {
        if elastic {
            max_ctx.min(CTX_STEP)
        } else {
            max_ctx
        }
    }

    pub fn is_elastic(&self) -> bool {
        self.elastic.is_some()
    }

    /// With elastic memory: tokens the context may reach.
    pub fn max_ctx(&self) -> Option<usize> {
        self.elastic.as_ref().map(|el| el.max_ctx)
    }

    /// Slots of the expert banks now, per layer on average.
    pub fn slots(&self) -> usize {
        self.banks.n_slots() / self.n_layer
    }

    /// With elastic memory: the bytes of device buffers to stay within now.
    pub fn target(&self) -> Option<usize> {
        self.elastic.as_ref().map(|el| el.target(&self.banks, 0))
    }

    /// With elastic memory: the banks give up slots until `need` more bytes fit. False if they do not even then.
    pub fn make_room(&self, gpu: &Gpu, need: usize) -> Result<bool, String> {
        self.elastic.as_ref().map_or(Ok(true), |el| el.make_room(&self.banks, gpu, need))
    }

    /// With elastic memory: the banks get the slots the budget allows now.
    pub fn settle(&mut self, gpu: &Gpu) -> Result<(), String> {
        let Some(budget) = self.target() else { return Ok(()) };
        self.make_room(gpu, 0)?;
        while crate::hip::allocated() + self.banks.chunk_bytes() <= budget {
            self.banks.add_chunk(gpu)?;
        }
        if let Some(el) = self.elastic.as_mut() {
            el.settled = crate::hip::allocated();
        }
        Ok(())
    }

    /// Whether nothing was allocated or freed since the banks last got their slots.
    pub fn is_settled(&self) -> bool {
        self.elastic.as_ref().is_none_or(|el| el.settled == crate::hip::allocated())
    }

    /// A new pass: the banks wait with their slots until the first step has made its buffers.
    pub fn start_over(&mut self) {
        if let Some(el) = self.elastic.as_mut() {
            el.settled = 0;
        }
    }

    /// With elastic memory: the size caches of `cap` tokens must grow to for `need` tokens, or None if they do.
    pub fn next_ctx(&self, need: usize, cap: usize) -> Result<Option<usize>, String> {
        let Some(max_ctx) = self.max_ctx().filter(|_| need > cap) else { return Ok(None) };
        if need > max_ctx {
            return Err(format!("the context is full at {max_ctx} tokens"));
        }
        Ok(Some(need.div_ceil(CTX_STEP).saturating_mul(CTX_STEP).min(max_ctx)))
    }

    /// With elastic memory: from now on the banks give up slots while other programs need card memory, so that
    /// `reserve` bytes stay free, and take them back once the memory has stayed free for a while. What the
    /// context or an image needs still goes by the limit alone. False, and nothing changes, if the driver's count
    /// of the card's memory cannot be read.
    pub fn share(&mut self, gpu: &Gpu, reserve: usize) -> Result<bool, String> {
        let chunk = self.banks.chunk_bytes();
        let el = self.elastic.as_mut().ok_or("card memory can only be given back with --vram")?;
        let Some(card) = crate::system::card::room() else {
            eprintln!("card memory is not given back to other programs: the driver's count of it cannot be read");
            return Ok(false);
        };
        el.sharing = Some(Sharing {
            rule: GiveBack::new(Rule { limit: el.limit, reserve, chunk, quiet: std::time::Duration::from_secs(30) }),
            card,
            start: std::time::Instant::now(),
            looked: None,
            jumps: std::env::var("ELBOW_BUDGET_JUMPS").ok().and_then(|v| v.parse().ok()).map(|seed: u64| seed.max(1)),
        });
        self.give_back(gpu, false)?;
        Ok(true)
    }

    /// Looks at what other programs need, if it is time to, and gives the banks the slots that fits. `grow`: they may
    /// get more slots too, not only fewer. Between two steps, or between two layers of a read.
    pub fn give_back(&mut self, gpu: &Gpu, grow: bool) -> Result<(), String> {
        if !self.elastic.as_mut().is_some_and(Elastic::look) {
            return Ok(());
        }
        let slots = self.slots();
        // before the first step the banks wait for the buffers that step makes
        if grow && self.elastic.as_ref().is_some_and(|el| el.settled > 0) {
            self.settle(gpu)?;
        } else {
            self.make_room(gpu, 0)?;
        }
        if let Some(el) = &self.elastic {
            el.report(slots, self.slots());
        }
        Ok(())
    }

    /// `give_back` in the middle of other work on the card, which it waits for.
    pub fn give_back_during(&mut self, gpu: &Gpu) -> Result<(), String> {
        if self.elastic.as_ref().is_none_or(|el| el.sharing.is_none()) {
            return Ok(());
        }
        // launches do not wait: without this all looks would come before the work
        gpu.sync()?;
        self.give_back(gpu, false)
    }
}
