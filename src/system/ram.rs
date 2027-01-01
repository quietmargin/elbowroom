//! How much of the machine's RAM programs could still get. For Linux.

/// MiB of RAM that stay free for other programs while experts are held in page-locked memory, which the system cannot
/// take back by itself.
pub const RESERVE_MIB: usize = 4096;

/// Bytes programs could get now without anything being swapped out: free memory, and what the system would drop for them,
/// such as files it keeps in memory. Page-locked memory counts as taken, and as free again at once when it is given back.
/// None if there is no reading. It does not wait.
pub fn available() -> Option<usize> {
    field(&std::fs::read_to_string("/proc/meminfo").ok()?, "MemAvailable:")
}

fn field(info: &str, name: &str) -> Option<usize> {
    let kib: usize = info.lines().find_map(|l| l.strip_prefix(name))?.trim().strip_suffix("kB")?.trim().parse().ok()?;
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_field() {
        assert_eq!(field("MemTotal:  9 kB\nMemAvailable:   52 kB\n", "MemAvailable:"), Some(52 * 1024));
        assert_eq!(field("MemTotal:  9 kB\n", "MemAvailable:"), None);
        assert_eq!(field("MemAvailable: many\n", "MemAvailable:"), None);
    }
}
