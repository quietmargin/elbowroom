//! Host memory of our own in pages of 2 MiB. The system moves small pages about when another program asks for large ones,
//! and the driver stops the card meanwhile; a page that is large already it leaves alone. See docs/FINDINGS.md.

use std::ffi::c_void;
use std::io::Error;
use std::ptr;

const PROT_READ_WRITE: i32 = 1 | 2;
const MAP_PRIVATE_ANONYMOUS: i32 = 0x02 | 0x20;
const MADV_HUGEPAGE: i32 = 14;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

const LARGE: usize = 2 << 20;

/// Threads that have the system clear new pages.
const CLEARERS: usize = 8;

/// Zeroed memory that starts on a large page and is whole large pages long. Where the system has no large page left it
/// gives small ones.
pub(super) struct LargePages {
    map: *mut c_void,
    map_len: usize,
    start: *mut u8,
    len: usize,
}

impl LargePages {
    pub(super) fn new(len: usize) -> Result<LargePages, String> {
        let len = len.max(1).checked_next_multiple_of(LARGE).ok_or("memory in large pages: too much")?;
        // room to start on a large page
        let map_len = len.checked_add(LARGE).ok_or("memory in large pages: too much")?;
        // SAFETY: a new private mapping with no file behind it, at an address of the system's choice.
        let map = unsafe { mmap(ptr::null_mut(), map_len, PROT_READ_WRITE, MAP_PRIVATE_ANONYMOUS, -1, 0) };
        if map as isize == -1 {
            return Err(format!("memory in large pages: mmap: {}", Error::last_os_error()));
        }
        let skip = (map as usize).next_multiple_of(LARGE) - map as usize;
        let pages = LargePages { map, map_len, start: (map as *mut u8).wrapping_add(skip), len };
        // SAFETY: the range is inside the mapping, as `skip` is below `LARGE`.
        if unsafe { madvise(pages.start as *mut c_void, len, MADV_HUGEPAGE) } != 0 {
            return Err(format!("memory in large pages: madvise: {}", Error::last_os_error()));
        }
        pages.touch();
        Ok(pages)
    }

    pub(super) fn start(&self) -> *mut u8 {
        self.start
    }

    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Writes to every large page, for the system to put memory behind it: several threads are faster than the driver's one.
    fn touch(&self) {
        let (start, n) = (self.start as usize, self.len / LARGE);
        std::thread::scope(|sc| {
            for t in 0..CLEARERS.min(n) {
                sc.spawn(move || {
                    for i in (t..n).step_by(CLEARERS) {
                        // SAFETY: page `i` is inside the mapping, and only this thread writes to it.
                        unsafe { ptr::write_volatile((start + i * LARGE) as *mut u8, 0) };
                    }
                });
            }
        });
    }
}

impl Drop for LargePages {
    fn drop(&mut self) {
        // SAFETY: `new` made this mapping, and it is taken down once.
        unsafe { munmap(self.map, self.map_len) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_on_a_large_page_and_holds_what_is_written() {
        for len in [1, LARGE, 5 * LARGE + 1] {
            let p = LargePages::new(len).unwrap();
            assert_eq!((p.start() as usize % LARGE, p.len()), (0, len.next_multiple_of(LARGE)));
            // SAFETY: the memory is `len()` bytes long, and nothing else uses it.
            let all = unsafe { std::slice::from_raw_parts_mut(p.start(), p.len()) };
            assert!(all.iter().all(|b| *b == 0));
            all.fill(7);
            assert_eq!(all.last(), Some(&7));
        }
        assert!(LargePages::new(usize::MAX - 5).is_err());
        // more than any address space has
        assert!(LargePages::new(1 << 60).is_err());
    }
}
