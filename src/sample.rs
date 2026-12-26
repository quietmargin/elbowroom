//! Choosing a token from the logits: greedy, or llama.cpp's default chain of top-k, top-p, min-p and
//! temperature in that order, then a draw from what is left.

use crate::generate::top2;
use crate::gguf::{Gguf, Value};

/// What the command line gave; what it left out comes from the model file, then from llama.cpp's defaults.
#[derive(Default, Clone)]
pub struct SampleOpts {
    /// sample even if no value is given
    pub on: bool,
    pub temp: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub seed: Option<u64>,
}

/// Two samplers with the same values and seed draw the same tokens from the same logits.
pub struct Sampler {
    /// 0 or less: the token with the largest logit, the lower id of equals
    pub temp: f32,
    /// 0: no limit
    pub top_k: usize,
    /// 1 or more: no limit
    pub top_p: f32,
    /// 0 or less: no limit
    pub min_p: f32,
    pub seed: u64,
    state: u64,
    cand: Vec<(u32, f32)>,
    probs: Vec<f32>,
}

impl Sampler {
    pub fn greedy() -> Sampler {
        Sampler::new(0.0, 0, 1.0, 0.0, 0)
    }

    pub fn new(temp: f32, top_k: usize, top_p: f32, min_p: f32, seed: u64) -> Sampler {
        Sampler { temp, top_k, top_p, min_p, seed, state: seed, cand: Vec::new(), probs: Vec::new() }
    }

    /// Greedy unless the options ask for sampling. Then the values the options leave out are the model file's
    /// `general.sampling.*`, as llama.cpp takes them, and after those llama.cpp's own defaults; the seed is the
    /// clock's.
    pub fn from_opts(o: &SampleOpts, g: &Gguf) -> Sampler {
        if !o.on && o.temp.is_none() && o.top_k.is_none() && o.top_p.is_none() && o.min_p.is_none() && o.seed.is_none() {
            return Sampler::greedy();
        }
        let file = |key: &str| match g.meta.get(&format!("general.sampling.{key}")) {
            Some(Value::F64(v)) => Some(*v),
            Some(v) => v.as_u64().map(|v| v as f64),
            None => None,
        };
        let clock = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        Sampler::new(
            o.temp.or(file("temp").map(|v| v as f32)).unwrap_or(0.8),
            o.top_k.or(file("top_k").map(|v| v as usize)).unwrap_or(40),
            o.top_p.or(file("top_p").map(|v| v as f32)).unwrap_or(0.95),
            o.min_p.or(file("min_p").map(|v| v as f32)).unwrap_or(0.05),
            o.seed.unwrap_or_else(clock),
        )
    }

    pub fn is_greedy(&self) -> bool {
        self.temp <= 0.0
    }

    pub fn describe(&self) -> String {
        if self.is_greedy() {
            "greedy".into()
        } else {
            format!("temperature {}, top-k {}, top-p {}, min-p {}, seed {}", self.temp, self.top_k, self.top_p, self.min_p, self.seed)
        }
    }

    /// The next value of splitmix64, as a number in [0, 1).
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// probs = softmax of the candidates' logits
    fn softmax(&mut self) {
        let max = self.cand.iter().fold(f32::NEG_INFINITY, |m, c| m.max(c.1));
        self.probs.clear();
        self.probs.extend(self.cand.iter().map(|c| (c.1 - max).exp()));
        let sum: f32 = self.probs.iter().sum();
        self.probs.iter_mut().for_each(|p| *p /= sum);
    }

    /// The tokens a draw can give and the probability of each, most probable first. Greedy: the one token.
    pub fn candidates(&mut self, logits: &[f32]) -> (&[(u32, f32)], &[f32]) {
        self.cand.clear();
        if self.is_greedy() {
            self.cand.push(top2(logits).0);
            self.probs.clear();
            self.probs.push(1.0);
            return (&self.cand, &self.probs);
        }
        // top-k: the k largest logits in falling order, the lower id first among equals
        let k = if self.top_k == 0 { logits.len() } else { self.top_k.min(logits.len()) };
        if k * 8 < logits.len() {
            let mut floor = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                // not `l <= floor`: a NaN has to be passed over too
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if self.cand.len() == k && !(l > floor) {
                    continue;
                }
                let at = self.cand.partition_point(|c| c.1 >= l);
                self.cand.insert(at, (i as u32, l));
                self.cand.truncate(k);
                if self.cand.len() == k {
                    floor = self.cand[k - 1].1;
                }
            }
        } else {
            self.cand.extend(logits.iter().enumerate().map(|(i, &l)| (i as u32, l)));
            self.cand.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            self.cand.truncate(k);
        }
        // top-p: the shortest head of the list whose probabilities reach p
        if self.top_p < 1.0 {
            self.softmax();
            let mut cum = 0.0f32;
            let mut keep = self.cand.len();
            for (i, p) in self.probs.iter().enumerate() {
                cum += p;
                if cum >= self.top_p {
                    keep = i + 1;
                    break;
                }
            }
            self.cand.truncate(keep);
        }
        // min-p: logits no further below the largest than ln(min_p)
        if self.min_p > 0.0 && !self.cand.is_empty() {
            let floor = self.cand[0].1 + self.min_p.ln();
            let keep = self.cand.iter().take_while(|c| c.1 >= floor).count().max(1);
            self.cand.truncate(keep);
        }
        let temp = self.temp;
        self.cand.iter_mut().for_each(|c| c.1 /= temp);
        self.softmax();
        (&self.cand, &self.probs)
    }

    /// The token for these logits. One draw, whatever the candidates, so that a seed gives the same text with
    /// and without drafted tokens.
    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        if self.is_greedy() {
            return top2(logits).0 .0;
        }
        let u = self.uniform() as f32;
        let (cand, probs) = self.candidates(logits);
        let mut cum = 0.0f32;
        for (c, p) in cand.iter().zip(probs) {
            cum += p;
            if u < cum {
                return c.0;
            }
        }
        cand[cand.len() - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits() -> Vec<f32> {
        // probabilities 0.5, 0.25, 0.125, 0.0625, 0.0625 at ids 3, 0, 4, 1, 2
        [0.25f32, 0.0625, 0.0625, 0.5, 0.125].iter().map(|p| p.ln()).collect()
    }

    #[test]
    fn greedy_takes_the_largest_and_the_lower_id_of_equals() {
        let mut s = Sampler::greedy();
        assert_eq!(s.pick(&logits()), 3);
        assert_eq!(s.pick(&[1.0, 2.0, 2.0, 0.0]), 1);
    }

    #[test]
    fn top_k_keeps_the_k_largest_in_order() {
        let mut s = Sampler::new(1.0, 3, 1.0, 0.0, 1);
        let ids: Vec<u32> = s.candidates(&logits()).0.iter().map(|c| c.0).collect();
        assert_eq!(ids, [3, 0, 4]);
        // the same list from the path for a small k in a long vocabulary
        let mut long = vec![-30.0f32; 1000];
        long[..5].copy_from_slice(&logits());
        let ids: Vec<u32> = s.candidates(&long).0.iter().map(|c| c.0).collect();
        assert_eq!(ids, [3, 0, 4]);
        // equal logits: the lower id first
        let ids: Vec<u32> = Sampler::new(1.0, 2, 1.0, 0.0, 1).candidates(&[0.0; 100]).0.iter().map(|c| c.0).collect();
        assert_eq!(ids, [0, 1]);
    }

    #[test]
    fn top_p_keeps_the_head_that_reaches_p() {
        let mut s = Sampler::new(1.0, 0, 0.7, 0.0, 1);
        let ids: Vec<u32> = s.candidates(&logits()).0.iter().map(|c| c.0).collect();
        assert_eq!(ids, [3, 0]);
        s.top_p = 0.5;
        assert_eq!(s.candidates(&logits()).0.len(), 1);
    }

    #[test]
    fn min_p_drops_what_is_far_below_the_largest() {
        let mut s = Sampler::new(1.0, 0, 1.0, 0.2, 1);
        let ids: Vec<u32> = s.candidates(&logits()).0.iter().map(|c| c.0).collect();
        // 0.2 of the largest probability is 0.1
        assert_eq!(ids, [3, 0, 4]);
    }

    #[test]
    fn probabilities_follow_the_temperature() {
        let mut s = Sampler::new(0.5, 2, 1.0, 0.0, 1);
        let (_, p) = s.candidates(&logits());
        // 0.5 and 0.25 squared, scaled to sum 1
        assert!((p[0] - 0.8).abs() < 1e-5 && (p[1] - 0.2).abs() < 1e-5);
    }

    #[test]
    fn draws_follow_the_probabilities_and_the_seed() {
        let mut s = Sampler::new(1.0, 0, 1.0, 0.0, 7);
        let mut count = [0usize; 5];
        let first: Vec<u32> = (0..20_000).map(|_| s.pick(&logits())).collect();
        first.iter().for_each(|&t| count[t as usize] += 1);
        for (id, p) in [(3, 0.5), (0, 0.25), (4, 0.125), (1, 0.0625), (2, 0.0625)] {
            assert!((count[id] as f64 / 20_000.0 - p).abs() < 0.01, "token {id}: {} draws", count[id]);
        }
        let mut again = Sampler::new(1.0, 0, 1.0, 0.0, 7);
        assert!(first.iter().all(|&t| again.pick(&logits()) == t));
        let mut other = Sampler::new(1.0, 0, 1.0, 0.0, 8);
        assert!(first.iter().any(|&t| other.pick(&logits()) != t));
    }
}
