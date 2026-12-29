//! Drivers that are not there, to hold `card::Room` and the rule of `give_back` to what they promise. One counts as
//! amdgpu does, one gives each program a budget, as Windows is said to; three have faults. A driver for another
//! system should pass `shares_well` too, with its own readings fed in. That a real one behaves like its copy here
//! only the real one can show.

use super::card::{release_time, Counted, Room};
use crate::give_back::{GiveBack, Rule};
use std::cell::Cell;
use std::rc::Rc;
use std::time::Duration;

const MIB: usize = 1 << 20;
const TOTAL: usize = 16000;
const RULE: Rule = Rule { limit: 14000 * MIB, reserve: 500 * MIB, chunk: 100 * MIB, quiet: Duration::from_secs(30) };

/// MiB other programs hold.
type Others = Rc<Cell<usize>>;

/// One count for all programs, in which freed memory stays nearly as long as `release_time` allows.
struct Counts {
    others: Others,
    counted: Counted,
    sizes: Vec<(Duration, usize)>,
}

impl Room for Counts {
    fn room(&mut self, at: Duration, engine: usize) -> Option<usize> {
        self.sizes.push((at, engine));
        let still = |s: &[(Duration, usize)]| at < s[1].0 + release_time(s[0].1.saturating_sub(s[1].1)).mul_f64(0.9);
        let held = self.sizes.windows(2).filter(|s| still(s)).map(|s| s[0].1).fold(engine, usize::max);
        Some(self.counted.room(at, self.others.get() * MIB + held, engine))
    }
}

/// A budget for this program alone, worked out anew twice a second.
struct Budget {
    others: Others,
    last: Option<(Duration, usize)>,
}

impl Room for Budget {
    fn room(&mut self, at: Duration, _engine: usize) -> Option<usize> {
        if self.last.is_none_or(|(then, _)| at - then >= Duration::from_millis(500)) {
            self.last = Some((at, (TOTAL - self.others.get()) * MIB));
        }
        self.last.map(|l| l.1)
    }
}

/// The readings of another driver, changed: `fault` gets the time and all readings so far.
struct Faulty<F> {
    inner: Counts,
    readings: Vec<usize>,
    fault: F,
}

impl<F: Fn(Duration, &[usize]) -> Option<usize>> Room for Faulty<F> {
    fn room(&mut self, at: Duration, engine: usize) -> Option<usize> {
        self.readings.extend(self.inner.room(at, engine));
        (self.fault)(at, &self.readings)
    }
}

fn counts(others: &Others) -> Counts {
    Counts { others: others.clone(), counted: Counted::new(TOTAL * MIB, release_time), sizes: Vec::new() }
}

fn faulty(others: &Others, fault: impl Fn(Duration, &[usize]) -> Option<usize> + 'static) -> Box<dyn Room> {
    Box::new(Faulty { inner: counts(others), readings: Vec::new(), fault })
}

/// An engine that follows the rule at once, looking ten times a second.
struct Desk {
    others: Others,
    card: Box<dyn Room>,
    rule: GiveBack,
    looks: u64,
    /// MiB of the engine's buffers
    engine: usize,
}

impl Desk {
    fn new(driver: impl Fn(&Others) -> Box<dyn Room>) -> Desk {
        let others = Rc::new(Cell::new(1000));
        Desk { card: driver(&others), others, rule: GiveBack::new(RULE), looks: 0, engine: RULE.limit / MIB }
    }

    /// Other programs hold `others` MiB for so many looks; the least and the most the engine had after one.
    fn hold(&mut self, others: usize, looks: usize) -> (usize, usize) {
        self.others.set(others);
        let (mut least, mut most) = (usize::MAX, 0);
        for _ in 0..looks {
            let at = Duration::from_millis(100 * self.looks);
            self.looks += 1;
            if let Some(room) = self.card.room(at, self.engine * MIB) {
                self.engine = self.rule.look(at, room) / MIB;
            }
            assert!(self.engine <= RULE.limit / MIB, "over the limit");
            (least, most) = (least.min(self.engine), most.max(self.engine));
        }
        (least, most)
    }
}

/// What any driver must allow the engine to do.
fn shares_well(driver: impl Fn(&Others) -> Box<dyn Room>) {
    let mut d = Desk::new(driver);
    assert_eq!(d.hold(1000, 600), (14000, 14000), "full size with room to spare");
    // others grow: within a second the reserve is free again, and no more than that was given back
    d.hold(3000, 10);
    assert_eq!(d.hold(3000, 100), (12500, 12500), "the reserve free, and not more");
    for others in (3200..=5000).step_by(200) {
        d.hold(others, 1);
    }
    d.hold(5000, 10);
    assert_eq!(d.hold(5000, 100), (10500, 10500), "the same after growth in steps");
    // others leave: nothing at first, then a chunk a second, up to the limit
    assert_eq!(d.hold(1000, 290), (10500, 10500), "no growth before the quiet time is over");
    d.hold(1000, 400);
    assert_eq!(d.engine, 14000, "back to the full size");
}

#[test]
fn a_count_that_lags() {
    shares_well(|o| Box::new(counts(o)));
}

#[test]
fn a_budget_per_program() {
    shares_well(|o| Box::new(Budget { others: o.clone(), last: None }));
}

#[test]
fn readings_that_come_late() {
    shares_well(|o| faulty(o, |_, r| Some(r[r.len().saturating_sub(4)])));
}

#[test]
fn readings_that_jump_do_no_lasting_harm() {
    // for ten seconds every seventh reading is nonsense, by turns nothing and far too much
    let mut d = Desk::new(|o| {
        faulty(o, |at, r| {
            let n = r.len();
            Some(if at.as_secs() < 10 && n % 7 == 0 { [0, usize::MAX][n / 7 % 2] } else { r[n - 1] })
        })
    });
    d.hold(1000, 100);
    assert_eq!(d.engine, 0, "it believes a card without room");
    d.hold(1000, 10 * (30 + 140 + 1));
    assert_eq!(d.engine, 14000);
}

#[test]
fn no_growth_into_memory_nobody_looked_at() {
    // no readings from second 10 to 60
    let mut d = Desk::new(|o| faulty(o, |at, r| (!(10..60).contains(&at.as_secs())).then_some(r[r.len() - 1])));
    d.hold(3000, 80);
    // the others leave two seconds before the readings stop; what they do then nobody knows
    assert_eq!(d.hold(1000, 520), (12500, 12500));
    // so the quiet time starts when the readings are back
    assert_eq!(d.hold(1000, 290), (12500, 12500), "grew into memory it had not watched");
    d.hold(1000, 200);
    assert_eq!(d.engine, 14000);
}

#[test]
fn without_readings_nothing_moves() {
    let mut d = Desk::new(|o| faulty(o, |_, _| None));
    assert_eq!(d.hold(9000, 1000), (14000, 14000));
}
