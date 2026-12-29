//! What the engine knows of the graphics driver: how much of the card is in use, and how the driver behaves.
//! For amdgpu on Linux. The numbers were measured on an RX 9070 XT; another driver or system needs its own, see
//! docs/PORTING.md.

use super::ffi::hipDeviceGetPCIBusId;
use std::ffi::{c_char, CStr};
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

/// Bytes the card holds, by the kernel driver's own count (amdgpu's mem_info_vram_used of the device the runtime
/// uses), if it can be read. The runtime's `hipMemGetInfo` does not do: it counts a buffer as gone at once.
pub fn card_used() -> Option<usize> {
    card_count("mem_info_vram_used")
}

/// Bytes of memory the card has, by the same count.
pub fn card_total() -> Option<usize> {
    card_count("mem_info_vram_total")
}

fn card_count(name: &str) -> Option<usize> {
    static FOLDER: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let folder = FOLDER.get_or_init(|| {
        // ELBOW_FREE_BLIND: as on a system without that count
        if std::env::var_os("ELBOW_FREE_BLIND").is_some() {
            return None;
        }
        let mut id = [0 as c_char; 32];
        // SAFETY: the runtime writes at most the length given.
        if unsafe { hipDeviceGetPCIBusId(id.as_mut_ptr(), id.len() as i32, 0) } != 0 {
            return None;
        }
        let id = CStr::from_bytes_until_nul(&id.map(|c| c as u8)).ok()?.to_str().ok()?.to_lowercase();
        let folder = format!("/sys/bus/pci/devices/{id}");
        std::fs::read_to_string(format!("{folder}/mem_info_vram_used")).ok().map(|_| folder)
    });
    std::fs::read_to_string(format!("{}/{name}", folder.as_ref()?)).ok()?.trim().parse().ok()
}
