//! The models the engine knows: a file's architecture decides which one reads it. The only place outside a model's
//! own folder, the checks and the command line that names one.

use crate::chat_form::ChatForm;
use crate::forward::{Forward, OnCard};
use crate::generate::VRAM_NOT_BUFFERS_MIB;
use crate::gguf::{Gguf, Value};
use crate::image::Prepare;
use crate::math64::Rounding;
use crate::tokenizer::Tokenizer;
use crate::{nano, qwen4};

/// The experts' room on the card.
#[derive(Clone, Copy)]
pub enum Room {
    /// slots per layer, for good
    Slots(usize),
    /// as many as fit in so many bytes of device buffers next to the context so far
    Bytes(usize),
}

impl Room {
    /// `vram`: the card memory the whole process may take, in MiB; without it `n_slots` per layer.
    pub fn of(vram: Option<usize>, n_slots: usize) -> Room {
        vram.map_or(Room::Slots(n_slots), |mib| Room::Bytes(mib.saturating_sub(VRAM_NOT_BUFFERS_MIB) << 20))
    }
}

pub struct CardOpts<'a> {
    /// the most tokens the context may reach
    pub n_ctx: usize,
    pub room: Room,
    /// keep the experts in page-locked host memory. Qwen4: all of them, so the card fetches misses itself. Mistral 5 Nano: as
    /// many as fit, given back while other programs need the memory
    pub pin: bool,
    /// the draft block's file, for a model that has it apart
    pub draft: Option<&'a Gguf>,
    /// the image encoder's file
    pub encoder: Option<&'a Gguf>,
}

/// A model's weights in their file.
pub enum Weights<'a> {
    Qwen4(qwen4::model::Model<'a>),
    Nano(Box<nano::model::Nano<'a>>),
}

impl<'a> Weights<'a> {
    pub fn open(g: &'a Gguf) -> Result<Weights<'a>, String> {
        match g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("") {
            "qwen4exp" => Ok(Weights::Qwen4(qwen4::model::Model::new(g)?)),
            "nemochonk" => Ok(Weights::Nano(Box::new(nano::model::Nano::new(g)?))),
            other => Err(format!("unsupported architecture {other:?}")),
        }
    }

    /// What the server calls it, unless told otherwise.
    pub fn name(&self) -> &'static str {
        match self {
            Weights::Qwen4(_) => "qwen4-a3b",
            Weights::Nano(_) => "mistral-5-nano",
        }
    }

    pub fn n_vocab(&self) -> usize {
        match self {
            Weights::Qwen4(m) => m.hp.n_vocab,
            Weights::Nano(m) => m.s.n_vocab,
        }
    }

    /// How the model writes chats; `tok` is of the same file.
    pub fn chat_form(&self, tok: &Tokenizer) -> Result<Box<dyn ChatForm>, String> {
        Ok(match self {
            Weights::Qwen4(_) => Box::new(qwen4::chat::Form::new(tok)?),
            Weights::Nano(_) => Box::new(nano::chat::Form::new(tok)?),
        })
    }

    /// The pass in 64-bit arithmetic: the logits of the tokens from `first` on go to `keep`, in any order and from several
    /// threads.
    pub fn exact_logits(&self, rounding: Rounding, tokens: &[u32], first: usize, keep: impl Fn(usize, &[f64]) + Sync) -> Result<(), String> {
        match self {
            Weights::Qwen4(m) => qwen4::exact::Exact::logits(m, rounding, tokens, first, keep),
            Weights::Nano(m) => m.logits(rounding, tokens, first, keep),
        }
    }

    pub fn on_card<'s>(&'s self, o: &CardOpts<'s>) -> Result<Box<dyn OnCard + 's>, String> {
        match self {
            Weights::Qwen4(m) => {
                if o.draft.is_some() {
                    return Err("this model's draft block is in its own file: start it without --draft-model".into());
                }
                let mut fwd = match o.room {
                    Room::Slots(n) => qwen4::forward::GpuForward::new(m, o.n_ctx, n, o.pin)?,
                    Room::Bytes(b) => qwen4::forward::GpuForward::new_elastic(m, o.n_ctx, b, o.pin)?,
                };
                if let Some(file) = o.encoder {
                    fwd.set_encoder(file)?;
                }
                Ok(Box::new(fwd))
            }
            Weights::Nano(m) => {
                if o.encoder.is_some() {
                    return Err("the engine takes no images for this model yet: start it without --mmproj".into());
                }
                let draft = o.draft.map(nano::model::Nano::new).transpose()?;
                let ram = o.pin.then_some((usize::MAX, crate::system::ram::RESERVE_MIB << 20));
                Ok(Box::new(match o.room {
                    Room::Slots(n) => nano::forward::NanoForward::new(m, draft.as_ref(), o.n_ctx, n, ram)?,
                    Room::Bytes(b) => nano::forward::NanoForward::new_elastic(m, draft.as_ref(), o.n_ctx, b, ram)?,
                }))
            }
        }
    }

    /// How images are made ready for the encoder in `file`.
    pub fn image_prep(&self, file: &Gguf) -> Result<Box<dyn Prepare>, String> {
        Ok(match self {
            Weights::Qwen4(_) => Box::new(crate::image::Prep::from_gguf(file)?),
            Weights::Nano(_) => return Err("the engine takes no images for this model yet: start it without --mmproj".into()),
        })
    }

    /// The slow, plain pass on the host.
    pub fn on_host(&self) -> Result<Box<dyn Forward + '_>, String> {
        match self {
            Weights::Qwen4(m) => Ok(Box::new(qwen4::host::HostForward::new(m)?)),
            Weights::Nano(_) => Err("this model has no pass on the host that goes token by token; `nano-exact` runs a whole text".into()),
        }
    }
}
