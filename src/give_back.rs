//! How much card memory the engine may take while other programs want some too. The room on the card goes
//! in, a size comes out: nothing here reads the card, the clock or a setting. `system::card` finds the room.

use std::collections::VecDeque;
use std::time::Duration;

/// The time between two looks at the card.
pub const LOOK_EVERY: Duration = Duration::from_millis(100);

/// What the rule goes by. Sizes in bytes.
#[derive(Clone, Copy)]
pub struct Rule {
    /// the engine never takes more than this
    pub limit: usize,
    /// what stays free for the next thing another program asks for
    pub reserve: usize,
    /// what the engine grows by at a time
    pub chunk: usize,
    /// the engine grows into what was free for this long without a break
    pub quiet: Duration,
}

/// At least this long between two chunks, so that growing never holds up a reply for long.
const GROW_EVERY: Duration = Duration::from_secs(1);

/// After so long without a look nobody knows what stayed free, and the quiet time starts again.
const UNSEEN: Duration = Duration::from_secs(5);

/// Shrinks at once by all that is missing; grows slowly, and only into memory that has stayed free.
pub struct GiveBack {
    rule: Rule,
    budget: usize,
    /// what the engine could have had at each look, back to the last one `quiet` ago or more
    rooms: VecDeque<(Duration, usize)>,
    grown: Duration,
}

impl GiveBack {
    pub fn new(rule: Rule) -> GiveBack {
        GiveBack { rule, budget: rule.limit, rooms: VecDeque::new(), grown: Duration::ZERO }
    }

    /// The bytes the engine may take from now on; what it cannot do without is the caller's part. `room`: see
    /// `system::card::Room`. Looks come in the order of their times `at`.
    pub fn look(&mut self, at: Duration, room: usize) -> usize {
        let Rule { limit, reserve, chunk, quiet } = self.rule;
        let room = room.saturating_sub(reserve);
        if self.rooms.back().is_some_and(|last| at.saturating_sub(last.0) >= UNSEEN) {
            self.rooms.clear();
        }
        self.rooms.push_back((at, room));
        while self.rooms.len() > 1 && at.saturating_sub(self.rooms[1].0) >= quiet {
            self.rooms.pop_front();
        }
        if room < self.budget {
            self.budget = room;
        } else if at.saturating_sub(self.rooms[0].0) >= quiet && at.saturating_sub(self.grown) >= GROW_EVERY {
            let stayed = self.rooms.iter().map(|r| r.1).min().unwrap_or(0).min(limit);
            if stayed >= self.budget + chunk {
                self.budget += chunk;
                self.grown = at;
            } else if stayed == limit {
                // the last step up to the limit is smaller than a chunk
                self.budget = limit;
            }
        }
        self.budget
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::card::Counted;

    const MIB: usize = 1 << 20;
    const RULE: Rule = Rule { limit: 14000 * MIB, reserve: 500 * MIB, chunk: 100 * MIB, quiet: Duration::from_secs(30) };

    fn card() -> Counted {
        Counted::new(16000 * MIB, |freed| Duration::from_micros(50_000 + 60 * (freed / MIB) as u64))
    }

    /// The rule with an engine that follows it at once and a card whose count follows the engine a look later.
    struct Bench {
        rule: GiveBack,
        card: Counted,
        ms: u64,
        engine: usize,
        /// what the card still counts for the engine
        held: usize,
    }

    impl Bench {
        fn new() -> Bench {
            Bench { rule: GiveBack::new(RULE), card: card(), ms: 0, engine: 14000, held: 14000 }
        }

        /// One look with other programs at `others`; the budget in MiB.
        fn look(&mut self, others: usize) -> usize {
            let at = Duration::from_millis(self.ms);
            let room = self.card.room(at, (others + self.held) * MIB, self.engine * MIB);
            self.ms += 100;
            self.held = self.engine;
            self.engine = self.rule.look(at, room) / MIB;
            self.engine
        }

        fn looks(&mut self, others: usize, seconds: usize) -> usize {
            (0..10 * seconds).map(|_| self.look(others)).last().unwrap()
        }
    }

    #[test]
    fn stays_at_the_limit_with_room_to_spare() {
        assert_eq!(Bench::new().looks(1500, 60), 14000);
        assert_eq!(Bench::new().looks(200, 60), 14000);
    }

    #[test]
    fn shrinks_at_once_by_all_that_is_missing() {
        let mut b = Bench::new();
        b.looks(1500, 5);
        assert_eq!(b.look(2300), 13200);
    }

    #[test]
    fn does_not_shrink_twice_for_one_need() {
        let mut b = Bench::new();
        b.looks(1500, 5);
        // the look after the shrink still finds the freed memory in the card's count
        assert_eq!([b.look(3500), b.look(3500), b.look(3500), b.look(3500)], [12000; 4]);
    }

    #[test]
    fn waits_for_a_size_that_changed_since_a_look_long_ago() {
        let (mut rule, mut card) = (GiveBack::new(RULE), card());
        let mut look = |ms, engine: usize, held: usize| {
            let at = Duration::from_millis(ms);
            rule.look(at, card.room(at, (1500 + held) * MIB, engine * MIB)) / MIB
        };
        look(0, 14000, 14000);
        // the engine gave 2000 MiB back itself, for a longer context, just before a look that came late
        assert_eq!(look(5000, 12000, 14000), 14000);
    }

    #[test]
    fn goes_on_shrinking_while_others_grow() {
        let mut b = Bench::new();
        b.looks(1500, 5);
        assert_eq!([b.look(1700), b.look(1900), b.look(2100)], [13800, 13600, 13400]);
    }

    #[test]
    fn grows_after_a_quiet_time_a_chunk_a_second_up_to_the_limit() {
        let mut b = Bench::new();
        b.looks(1750, 5);
        assert_eq!(b.engine, 13750);
        assert_eq!(b.looks(1000, 30), 13750);
        assert_eq!(b.look(1000), 13850);
        assert_eq!(b.looks(1000, 1), 13950);
        assert_eq!(b.looks(1000, 1), 14000);
    }

    #[test]
    fn does_not_grow_into_what_is_wanted_again_and_again() {
        let mut b = Bench::new();
        b.looks(2500, 1);
        for _ in 0..10 {
            b.looks(1500, 20);
            assert_eq!(b.look(2500), 13000);
        }
    }

    #[test]
    fn grows_only_as_far_as_the_least_that_stayed_free() {
        let mut b = Bench::new();
        b.looks(3000, 1);
        for _ in 0..20 {
            b.looks(1500, 4);
            b.look(2650);
        }
        // 12850 stayed free: three chunks from 12500 fit, a fourth does not
        assert_eq!(b.engine, 12800);
    }

    #[test]
    fn small_changes_move_nothing_back_and_forth() {
        let mut b = Bench::new();
        b.looks(2060, 1);
        for i in 0..2000 {
            assert_eq!(b.look(if i % 7 < 3 { 2060 } else { 1970 }), 13440);
        }
    }

    #[test]
    fn counts_that_do_not_fit_together_do_no_harm() {
        let (mut rule, mut card, later) = (GiveBack::new(RULE), card(), Duration::from_millis(100));
        assert_eq!(rule.look(Duration::ZERO, card.room(Duration::ZERO, 0, 14000 * MIB)), RULE.limit);
        assert_eq!(rule.look(later, card.room(later, 99000 * MIB, 0)), 0);
    }
}
