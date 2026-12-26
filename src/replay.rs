//! The expert bank's rule on the host, over a log of what the layers chose (`ELBOW_ROUTE_LOG`), to count the
//! experts a rule would copy without running the model.

const N_CLASS: usize = 8;
const HALF_LIFE: f32 = 128.0;
const N_EXPERT: usize = 256;

#[derive(Clone, Copy, PartialEq)]
enum Victim {
    /// the list made at a step's start, as the device takes it
    StepList,
    /// llama.cpp's ClassLRU, looked up again at every miss
    ClassLru,
    /// the smallest decayed count
    LeastUsed,
}

struct Sim {
    victim: Victim,
    /// a missing expert takes a slot only when its count is at least the victim's plus this; None: always
    admit: Option<f32>,
    slots_scale: f64,
    key_tab: Vec<i64>,
    slot_tab: Vec<i32>,
    class_of: Vec<u8>,
    stamp: Vec<u64>,
    seq: u64,
    crf: Vec<f32>,
    last_use: Vec<u64>,
    clock: Vec<u64>,
    list: Vec<usize>,
    cursor: usize,
    copies: usize,
    refused: usize,
}

impl Sim {
    fn count_now(&self, key: usize) -> f32 {
        self.crf[key] * (-((self.clock[key / N_EXPERT] - self.last_use[key]) as f32) / HALF_LIFE).exp2()
    }

    fn score(&self, s: usize) -> f64 {
        let key = self.key_tab[s] as usize;
        (self.clock[key / N_EXPERT] - self.last_use[key]) as f64 / (1u64 << self.class_of[s]) as f64
    }

    fn begin_step(&mut self, n_slots: usize) {
        let n = ((n_slots as f64 * self.slots_scale) as usize).max(64);
        while self.key_tab.len() > n {
            if let Some(key) = self.key_tab.pop() {
                if key >= 0 {
                    self.slot_tab[key as usize] = -1;
                }
            }
            self.class_of.pop();
            self.stamp.pop();
        }
        self.key_tab.resize(n, -1);
        self.class_of.resize(n, 0);
        self.stamp.resize(n, 0);
        if self.victim == Victim::StepList {
            let mut order: Vec<(f64, u64, usize)> = (0..n).filter(|&s| self.key_tab[s] >= 0).map(|s| (self.score(s), self.stamp[s], s)).collect();
            order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            self.list = (0..n).filter(|&s| self.key_tab[s] < 0).collect();
            self.list.extend(order.iter().map(|o| o.2));
            self.cursor = 0;
        }
    }

    fn touch(&mut self, slot: usize, key: usize) {
        self.seq += 1;
        self.stamp[slot] = self.seq;
        self.class_of[slot] = (self.crf[key].log2() as usize).min(N_CLASS - 1) as u8;
    }

    /// The slot a missing expert of layer `il` would take, and where the list's cursor would be after it.
    fn pick(&self, il: usize, uniq: &[u32]) -> Option<(usize, usize)> {
        let used = |s: usize| {
            let key = self.key_tab[s];
            key >= 0 && key as usize / N_EXPERT == il && uniq.contains(&((key as usize % N_EXPERT) as u32))
        };
        match self.victim {
            Victim::StepList => {
                let mut c = self.cursor;
                for _ in 0..self.list.len() {
                    let v = self.list[c];
                    c = if c + 1 < self.list.len() { c + 1 } else { 0 };
                    if !used(v) {
                        return Some((v, c));
                    }
                }
                None
            }
            Victim::ClassLru => {
                if let Some(s) = self.key_tab.iter().position(|&k| k < 0) {
                    return Some((s, 0));
                }
                let mut cand = [usize::MAX; N_CLASS];
                for s in 0..self.key_tab.len() {
                    if used(s) {
                        continue;
                    }
                    let c = self.class_of[s] as usize;
                    if cand[c] == usize::MAX || self.stamp[s] < self.stamp[cand[c]] {
                        cand[c] = s;
                    }
                }
                let mut best: Option<(usize, f64)> = None;
                for &s in cand.iter().filter(|&&s| s != usize::MAX) {
                    let score = self.score(s);
                    if best.map_or(true, |b| score > b.1) {
                        best = Some((s, score));
                    }
                }
                best.map(|b| (b.0, 0))
            }
            Victim::LeastUsed => {
                if let Some(s) = self.key_tab.iter().position(|&k| k < 0) {
                    return Some((s, 0));
                }
                let mut best: Option<(usize, f32)> = None;
                for s in 0..self.key_tab.len() {
                    if used(s) {
                        continue;
                    }
                    let c = self.count_now(self.key_tab[s] as usize);
                    if best.map_or(true, |b| c < b.1) {
                        best = Some((s, c));
                    }
                }
                best.map(|b| (b.0, 0))
            }
        }
    }

    fn layer(&mut self, il: usize, t: usize, experts: &[u32]) {
        let keys = (il + 1) * N_EXPERT;
        if self.crf.len() < keys {
            self.crf.resize(keys, 0.0);
            self.last_use.resize(keys, 0);
            self.slot_tab.resize(keys, -1);
            self.clock.resize(il + 1, 0);
        }
        let mut uniq: Vec<u32> = Vec::new();
        for &e in experts {
            if !uniq.contains(&e) {
                uniq.push(e);
            }
        }
        // the device places the experts before the host counts their use; the other rules count first, as the host's own plan does
        let count = |sim: &mut Sim| {
            sim.clock[il] += t as u64;
            for &e in &uniq {
                let key = il * N_EXPERT + e as usize;
                sim.crf[key] = sim.count_now_at(key, il) + 1.0;
                sim.last_use[key] = sim.clock[il];
                if sim.slot_tab[key] >= 0 {
                    sim.touch(sim.slot_tab[key] as usize, key);
                }
            }
        };
        let place = |sim: &mut Sim| {
            let mut placed = Vec::new();
            for &e in &uniq {
                let key = il * N_EXPERT + e as usize;
                if sim.slot_tab[key] >= 0 {
                    continue;
                }
                sim.copies += 1;
                let Some((slot, cursor)) = sim.pick(il, &uniq) else { continue };
                let old = sim.key_tab[slot];
                if let (Some(margin), true) = (sim.admit, old >= 0) {
                    // the count this use will bring the expert to
                    let mine = sim.count_now(key) + if sim.last_use[key] == sim.clock[il] && sim.crf[key] >= 1.0 { 0.0 } else { 1.0 };
                    if mine < sim.count_now(old as usize) + margin {
                        sim.refused += 1;
                        continue;
                    }
                }
                sim.cursor = cursor;
                if old >= 0 {
                    sim.slot_tab[old as usize] = -1;
                }
                sim.key_tab[slot] = key as i64;
                sim.slot_tab[key] = slot as i32;
                placed.push((slot, key));
            }
            placed
        };
        if self.victim == Victim::StepList {
            let placed = place(self);
            count(self);
            for (slot, key) in placed {
                self.touch(slot, key);
            }
        } else {
            count(self);
            for (slot, key) in place(self) {
                self.touch(slot, key);
            }
        }
    }

    fn count_now_at(&self, key: usize, il: usize) -> f32 {
        self.crf[key] * (-((self.clock[il] - self.last_use[key]) as f32) / HALF_LIFE).exp2()
    }
}

/// Replays `log` under every rule and prints the experts each would copy. `skip`: steps at the log's start that are
/// replayed but not counted.
pub fn run(log: &str, skip: usize) -> Result<(), String> {
    let text = std::fs::read_to_string(log).map_err(|e| format!("{log}: {e}"))?;
    let mut rules: Vec<(String, Victim, Option<f32>, f64)> = vec![("the engine's rule (a list at a step's start)".into(), Victim::StepList, None, 1.0)];
    for (name, v) in [("list at a step's start", Victim::StepList), ("ClassLRU at every miss", Victim::ClassLru), ("least used", Victim::LeastUsed)] {
        for admit in [None, Some(0.0), Some(0.5), Some(1.0), Some(2.0)] {
            if v != Victim::StepList || admit.is_some() {
                rules.push((
                    format!("{name}, {}", admit.map_or("every miss admitted".into(), |m| format!("admitted at the victim's count + {m}"))),
                    v,
                    admit,
                    1.0,
                ));
            }
        }
    }
    for scale in [0.75, 1.25, 1.5, 2.0] {
        rules.push((format!("the engine's rule with {scale} times the slots"), Victim::StepList, None, scale));
    }
    for (name, victim, admit, slots_scale) in rules {
        let mut sim = Sim {
            victim,
            admit,
            slots_scale,
            key_tab: Vec::new(),
            slot_tab: Vec::new(),
            class_of: Vec::new(),
            stamp: Vec::new(),
            seq: 0,
            crf: Vec::new(),
            last_use: Vec::new(),
            clock: Vec::new(),
            list: Vec::new(),
            cursor: 0,
            copies: 0,
            refused: 0,
        };
        let (mut steps, mut tokens, mut chosen, mut logged, mut base, mut slots) = (0usize, 0usize, 0usize, 0usize, (0usize, 0usize), 0usize);
        for line in text.lines() {
            let mut it = line.split(' ');
            match it.next() {
                Some("S") => {
                    slots = it.next().and_then(|v| v.parse().ok()).ok_or("a step's line without its slots")?;
                    sim.begin_step(slots);
                    steps += 1;
                    if steps == skip + 1 {
                        base = (sim.copies, sim.refused);
                    }
                }
                Some("F") => {
                    let v: Vec<usize> = it.map(|v| v.parse().map_err(|_| "a layer's line is not numbers")).collect::<Result<_, _>>()?;
                    let experts: Vec<u32> = v[3..].iter().map(|&e| e as u32).collect();
                    sim.layer(v[0], v[1], &experts);
                    if steps > skip {
                        chosen += experts.len();
                        logged += v[2];
                        if v[0] == 0 {
                            tokens += v[1];
                        }
                    }
                }
                _ => {}
            }
        }
        let (copies, refused) = (sim.copies - base.0, sim.refused - base.1);
        println!("{name:62} {copies:8} copied ({:5.2} a token, {:4.1}% of {chosen} chosen), {refused:7} of them not kept | logged {logged}, {tokens} tokens, {} steps, {slots} slots at the end", copies as f64 / tokens.max(1) as f64, 100.0 * copies as f64 / chosen.max(1) as f64, steps - skip.min(steps));
    }
    Ok(())
}
