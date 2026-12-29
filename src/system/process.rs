//! Figures about this process. They are printed and decide nothing, so a system that does not have one says 0.

/// Reads from disk so far because of a page that was not in memory; 0 if unknown.
pub fn disk_faults() -> u64 {
    std::fs::read_to_string("/proc/self/stat").ok().and_then(|stat| majflt(&stat)).unwrap_or(0)
}

/// The fields after the process name, which may hold spaces and brackets: state is the first, majflt the tenth.
fn majflt(stat: &str) -> Option<u64> {
    stat.rsplit_once(')')?.1.split_whitespace().nth(9)?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_field_after_any_name() {
        assert_eq!(majflt("12 (a b) c) S 1 2 3 4 5 6 7 8 99 10 11"), Some(99));
        assert_eq!(majflt("12 (a) S 1"), None);
        assert_eq!(majflt(""), None);
    }
}
