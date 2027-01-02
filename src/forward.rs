//! What the engine asks of a model, whichever it is. The generator, the server and the gate go through these two
//! traits; what is behind them (layers, state, kernels, the order of the work) is the model's own. The line goes
//! around the whole model and not around its layers: which kernels are launched together, across the parts of a layer
//! and from one layer to the next, is where much of the speed comes from.

use crate::hip::Gpu;
use crate::memory::Memory;

/// A token id with this bit set stands for a row of the image being read: the row's index is the rest of the id.
pub const ROW: u32 = 1 << 31;

/// What one token produced.
pub struct Step {
    /// the streams after each layer; empty when the pass was not asked to trace
    pub layers: Vec<Vec<f32>>,
    /// the input of the vocabulary projection; empty when the pass was not asked to trace
    pub head: Vec<f32>,
    pub logits: Option<Vec<f32>>,
}

/// A copy of what a pass carries from token to token, see `Forward::keep`.
pub struct Kept {
    /// tokens taken
    n: usize,
    /// what it takes in RAM
    bytes: usize,
    /// what the model put there
    state: Box<dyn std::any::Any>,
}

impl Kept {
    pub fn new(n: usize, bytes: usize, state: impl std::any::Any) -> Kept {
        Kept { n, bytes, state: Box::new(state) }
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn n(&self) -> usize {
        self.n
    }

    /// The state, if it is of the model that asks.
    pub fn state<T: 'static>(&self) -> Result<&T, String> {
        self.state.downcast_ref().ok_or_else(|| "a kept copy is of another model".into())
    }
}

/// A whole conversation off the card, see `Forward::save`.
pub struct Saved {
    /// tokens taken
    n: usize,
    /// what it takes in RAM
    bytes: usize,
    /// what the model put there
    state: Box<dyn std::any::Any>,
}

impl Saved {
    pub fn new(n: usize, bytes: usize, state: impl std::any::Any) -> Saved {
        Saved { n, bytes, state: Box::new(state) }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The state, if it is of the model that asks.
    pub fn state<T: 'static>(&self) -> Result<&T, String> {
        self.state.downcast_ref().ok_or_else(|| "a saved conversation is of another model".into())
    }
}

/// `Forward::read_keeping` as a read up to each place.
pub fn read_in_pieces<F: Forward + ?Sized>(fwd: &mut F, tokens: &[u32], at: &[usize]) -> Result<Vec<Kept>, String> {
    let (mut kept, mut done) = (Vec::with_capacity(at.len()), 0);
    for &a in at {
        fwd.read(&tokens[done..a])?;
        kept.push(fwd.keep()?);
        done = a;
    }
    fwd.read(&tokens[done..])?;
    Ok(kept)
}

/// One sequence, token by token: each step goes on from the one before. Only `step` is asked of every pass; what a
/// pass cannot do beyond that fails, or goes one token at a time.
pub trait Forward {
    /// Runs one token. The logits cost a product with the whole vocabulary, so they are optional.
    fn step(&mut self, token: u32, want_logits: bool) -> Result<Step, String>;

    /// Up to `hip::T_MAX` tokens in one pass, each after the one before. Returns per token the logits, if asked for.
    /// The last `undo()` of them can be taken back until the next step.
    fn step_batch(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::new();
        for &t in tokens {
            out.extend(self.step(t, want_logits)?.logits);
        }
        Ok(out)
    }

    /// The most tokens `read` takes.
    fn long(&self) -> usize {
        usize::MAX
    }

    /// Up to `long()` tokens for reading a prompt, with the values of `step_batch`: no logits, and no token can be
    /// taken back.
    fn read(&mut self, tokens: &[u32]) -> Result<(), String> {
        tokens.iter().try_for_each(|&t| self.step(t, false).map(|_| ()))
    }

    /// `read`, with a copy as `keep` makes it after the first `at[i]` tokens, for each i: rising, more than none of the tokens
    /// and fewer than all.
    fn read_keeping(&mut self, tokens: &[u32], at: &[usize]) -> Result<Vec<Kept>, String> {
        read_in_pieces(self, tokens, at)
    }

    /// How many of the newest tokens `rollback` can take back now.
    fn undo(&self) -> usize {
        0
    }

    /// Takes back the last `n` tokens. Fails if `n` is more than `undo()`.
    fn rollback(&mut self, n: usize) -> Result<(), String> {
        if n > self.undo() {
            return Err(format!("cannot take back {n} tokens, only {}", self.undo()));
        }
        Ok(())
    }

    /// Forgets every token: the state of a new pass.
    fn reset(&mut self) -> Result<(), String> {
        Err("this pass cannot start over".into())
    }

    /// Drafts up to `depth` tokens that may follow `token`, which the trunk has not seen yet: the token after
    /// `token`, then the one after that, and so on; greedy.
    fn draft(&mut self, _token: u32, _depth: usize) -> Result<Vec<u32>, String> {
        Err("the draft block is not loaded".into())
    }

    /// What the drafts since the last call were sure of, one entry a drafted token; empty if the model does not say.
    fn draft_conf(&mut self) -> Vec<[f32; 2]> {
        Vec::new()
    }

    /// A copy of what the pass carries from token to token, on the host: `restore` returns to this place as long as
    /// the pass has only gone on from it. Between steps only.
    fn keep(&self) -> Result<Kept, String> {
        Err("this pass keeps no copies".into())
    }

    /// Back to the place of `k`: the tokens after it are forgotten, none can be taken back.
    fn restore(&mut self, _k: &Kept) -> Result<(), String> {
        Err("this pass keeps no copies".into())
    }

    /// Whether the pass can `save` and `load`.
    fn can_save(&self) -> bool {
        false
    }

    /// Everything the pass holds of its tokens, on the host: `load` returns to it whatever the pass has done since, and
    /// so do the copies `keep` made on the way here. Between steps only.
    fn save(&self) -> Result<Saved, String> {
        Err("this pass saves no conversations".into())
    }

    /// In place of what the pass holds: `s`, of which no token can be taken back. When it fails the pass holds nothing.
    fn load(&mut self, _s: &Saved) -> Result<(), String> {
        Err("this pass saves no conversations".into())
    }
}

/// An image's pixels as the encoder takes them, and its width and height.
pub type Pixels = (Vec<f32>, usize, usize);

/// A pass on the card, with what the card brings along: memory to share, and buffers to look into.
pub trait OnCard: Forward {
    /// Waiting for the card, launches, times and the profile are asked of the card itself.
    fn gpu(&self) -> &Gpu;

    /// Where the experts are, and how much of the card the pass may take.
    fn memory(&self) -> &Memory;

    /// From now on the pass keeps `reserve` bytes of the card free for other programs, see `Memory::share`. False,
    /// and nothing changes, if the driver's count of the card's memory cannot be read.
    fn share_card(&mut self, reserve: usize) -> Result<bool, String>;

    /// Looks at what other programs need, if it is time to. `grow`: the pass may also take more memory than it has,
    /// not only less. Between two steps.
    fn give_back(&mut self, grow: bool) -> Result<(), String>;

    /// Loads the draft block, for up to `n_ctx` tokens. Drafts pick among the first `vocab` tokens and what the text
    /// adds, see `DraftList`; 0 for the whole vocabulary. Before the first token: the block has to see every one.
    fn load_draft(&mut self, n_ctx: usize, vocab: usize) -> Result<(), String>;

    /// Sets the most tokens `read` takes.
    fn set_long(&mut self, cap: usize);

    /// What the image encoder makes of each image, for `read_image`. Nothing of it stays on the card.
    fn encode(&mut self, _images: &[Pixels]) -> Result<Vec<Vec<f32>>, String> {
        Err("no image encoder".into())
    }

    /// The rows of an image, as `encode` gave them, in place of tokens; `nx` by `ny`: its grid. No row can be taken back.
    fn read_image(&mut self, _rows: &[f32], _nx: usize, _ny: usize) -> Result<(), String> {
        Err("the model takes no images".into())
    }

    /// Bytes of experts in RAM that are given back when other programs need them; None if none are.
    fn experts_in_ram(&self) -> Option<usize> {
        None
    }

    /// What the tokens so far left behind, by name, for a check: two passes that agree here agree from here on.
    fn state(&self) -> Result<Vec<(String, Vec<f32>)>, String>;
}
