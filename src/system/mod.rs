//! What the engine asks of the operating system and the graphics driver, besides the runtime in `hip/`. Another system
//! or driver needs its own version of these four files and nothing else outside `hip/`:
//!
//! - `card`: how much of the card's memory the engine could have, while other programs use the card too;
//! - `file`: the model file in memory, read when it is touched, and dropped again without being closed;
//! - `ram`: how much of the machine's RAM programs could still get;
//! - `process`: figures about this process that are only printed.
//!
//! Each file says what its functions promise, and its tests hold any version to that. Now: Linux, with amdgpu.

pub mod card;
pub mod file;
pub mod process;
pub mod ram;

#[cfg(test)]
mod simulated;
