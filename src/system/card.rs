//! How much of the card's memory the engine could have while other programs use the card too, and how the graphics
//! driver behaves. For amdgpu on Linux. The numbers were measured on an RX 9070 XT; another driver or system needs
//! its own, see docs/PORTING.md.

use std::collections::VecDeque;
use std::time::Duration;

/// MiB kept free for other programs unless a setting says otherwise. The driver began to move their memory to RAM
/// with about 190 still free, and everyday programs took up to 241 in 0.1 s.
pub const RESERVE_MIB: usize = 512;

/// The longest the card may go on counting `freed` bytes after they were given back.
pub fn release_time(freed: usize) -> Duration {
    Duration::from_micros(50_000 + 60 * (freed >> 20) as u64)
}

/// The time it usually takes, about 20 ms a GiB measured, with some room. For when the count cannot be read.
pub fn release_usual(freed: usize) -> Duration {
    Duration::from_micros(25 * (freed >> 20) as u64)
}

/// Bytes all programs hold of the card together, by the kernel driver's own count (mem_info_vram_used of the device
/// the runtime uses). None if it cannot be read; the engine then waits by the clock for memory it has freed. The
/// runtime's `hipMemGetInfo` does not do: it counts a buffer as gone at once.
pub fn used() -> Option<usize> {
    count("mem_info_vram_used")
}

fn count(name: &str) -> Option<usize> {
    static FOLDER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let folder = FOLDER.get_or_init(|| {
        // ELBOW_FREE_BLIND: as on a system without that count
        if std::env::var_os("ELBOW_FREE_BLIND").is_some() {
            return None;
        }
        let folder = format!("/sys/bus/pci/devices/{}", crate::hip::pci_address()?);
        std::fs::read_to_string(format!("{folder}/mem_info_vram_used")).ok().map(|_| folder)
    });
    std::fs::read_to_string(format!("{}/{name}", folder.as_ref()?)).ok()?.trim().parse().ok()
}

/// What sharing the card needs to know, asked about ten times a second between two steps.
pub trait Room {
    /// The bytes the engine's buffers could take now if nothing had to stay free: what they take, and what no program
    /// has. `engine`: what they take, see `hip::allocated`. `at`: time since any fixed start, never less than before.
    ///
    /// - What the runtime takes beside those buffers counts as another program's.
    /// - Memory the engine has just freed must not look like another program's, however long the driver counts it.
    /// - None if there is no reading now. No guess, and not the last one again: the engine then stays as it is.
    /// - It does not wait, and takes well under a millisecond.
    fn room(&mut self, at: Duration, engine: usize) -> Option<usize>;
}

/// The card's memory as this system tells it; None if it does not.
pub fn room() -> Option<Box<dyn Room>> {
    let total = count("mem_info_vram_total")?;
    used()?;
    Some(Box::new(Amdgpu(Counted::new(total, release_time))))
}

struct Amdgpu(Counted);

impl Room for Amdgpu {
    fn room(&mut self, at: Duration, engine: usize) -> Option<usize> {
        Some(self.0.room(at, used()?, engine))
    }
}

/// The room by a count of what all programs hold together, which goes on counting a freed buffer for a while. Reads
/// nothing itself.
pub struct Counted {
    total: usize,
    /// the longest so many freed bytes stay in the count
    release: fn(usize) -> Duration,
    /// the engine's size at each reading, as long as the card may still count it; the last is the size now
    sizes: VecDeque<(Duration, usize)>,
}

impl Counted {
    pub fn new(total: usize, release: fn(usize) -> Duration) -> Counted {
        Counted { total, release, sizes: VecDeque::new() }
    }

    /// As `Room::room`, with what the card holds as `used`.
    pub fn room(&mut self, at: Duration, used: usize, engine: usize) -> usize {
        // A freed buffer that is still counted, taken for another program's, would make the engine shrink a second
        // time for the same need.
        self.sizes.push_back((at, engine));
        while self.sizes.len() > 1 && at >= self.sizes[1].0 + (self.release)(self.sizes[0].1.saturating_sub(self.sizes[1].1)) && at > self.sizes[1].0 {
            self.sizes.pop_front();
        }
        let engine = self.sizes.iter().map(|s| s.1).max().unwrap_or(engine);
        self.total.saturating_sub(used.saturating_sub(engine))
    }
}
