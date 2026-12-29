//! Read-only mapping of a file, and the hints to the system that go with it. For Linux.
//! With `hip/` the only module that may use `unsafe`.
//!
//! The model is larger than some machines' RAM and its experts are copied to page-locked memory, so what the engine
//! needs beside the mapping itself is `release`: without it the experts are in RAM twice. The two hints may do nothing
//! on another system, but the bytes must be right whatever was released.
#![allow(unsafe_code)]

use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_WILLNEED: i32 = 3;
const MADV_DONTNEED: i32 = 4;
const POSIX_FADV_DONTNEED: i32 = 4;
const PAGE: usize = 4096;

/// Read-only private mapping of a whole file.
/// The bytes are only stable while nobody rewrites the file underneath.
pub struct Mmap {
    ptr: *mut c_void,
    len: usize,
    file: File,
}

// SAFETY: the mapping belongs to the process and not to a thread, and `munmap` may be called from any of them.
unsafe impl Send for Mmap {}
// SAFETY: the mapping is read-only, and `release` only drops pages that the next read brings back.
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> Result<Mmap, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
        let len = usize::try_from(len).map_err(|_| "file too large")?;
        if len == 0 {
            return Err(format!("{}: empty file", path.display()));
        }
        // SAFETY: a new mapping at an address the system picks touches no memory in use; the result is checked below.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(format!("{}: mmap failed: {}", path.display(), std::io::Error::last_os_error()));
        }
        Ok(Mmap { ptr, len, file })
    }

    /// The whole file. Pages are read from disk when they are first touched. If the file is cut short while it is
    /// mapped, reading past its new end kills the program (SIGBUS).
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `open` mapped `len` readable bytes here, and they stay mapped as long as `self`. That nobody
        // rewrites the file meanwhile cannot be checked: whoever runs the engine answers for it.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    /// Lets the system drop the whole pages of a range from memory. A later read brings them back from disk.
    pub fn release(&self, start: usize, end: usize) {
        let (start, end) = (start.next_multiple_of(PAGE), end.min(self.len) & !(PAGE - 1));
        if start >= end {
            return;
        }
        // hints: a failure costs memory, nothing else. The mapping goes first, mapped pages are not dropped
        // SAFETY: the range is whole pages inside the mapping. Nothing can have written to them, so dropping them
        // loses nothing.
        unsafe {
            madvise((self.ptr as *mut u8).add(start) as *mut c_void, end - start, MADV_DONTNEED);
            posix_fadvise(self.file.as_raw_fd(), start as i64, (end - start) as i64, POSIX_FADV_DONTNEED);
        }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // SAFETY: `open` made this mapping, and every slice of it borrows `self`, so none is left.
        unsafe { munmap(self.ptr, self.len) };
    }
}

/// Asks the system to start reading `bytes` from disk, if they are in a mapped file and not in memory. It does
/// not wait.
pub fn will_need(bytes: &[u8]) {
    let range = bytes.as_ptr_range();
    let start = range.start as usize & !(PAGE - 1);
    // a hint: a failure costs time, nothing else
    // SAFETY: MADV_WILLNEED changes no memory, whatever the range; this one is the pages that hold `bytes`.
    unsafe { madvise(start as *mut c_void, range.end as usize - start, MADV_WILLNEED) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_pages_come_back() {
        let path = std::env::temp_dir().join(format!("elbowroom-mmap-{}", std::process::id()));
        let data: Vec<u8> = (0..3 * PAGE + 100).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let map = Mmap::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(map.bytes() == data);
        // more than the file, and a range with no whole page in it
        map.release(1, usize::MAX);
        map.release(10, 20);
        will_need(&map.bytes()[PAGE + 5..2 * PAGE]);
        will_need(&[]);
        assert!(map.bytes() == data);
    }

    #[test]
    fn a_file_that_is_missing_or_empty_is_an_error() {
        let path = std::env::temp_dir().join(format!("elbowroom-empty-{}", std::process::id()));
        assert!(Mmap::open(&path).is_err());
        std::fs::write(&path, b"").unwrap();
        let empty = Mmap::open(&path);
        std::fs::remove_file(&path).unwrap();
        assert!(empty.is_err());
    }
}
