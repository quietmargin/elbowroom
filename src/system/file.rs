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
use std::os::unix::fs::{FileExt, OpenOptionsExt};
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
    /// the file again, for reads that go past the system's cache; None if it cannot be opened so
    direct: Option<File>,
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
        Ok(Mmap { ptr, len, file, direct: open_direct(path) })
    }

    /// The whole file. Pages are read from disk when they are first touched. If the file is cut short while it is
    /// mapped, reading past its new end kills the program (SIGBUS).
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `open` mapped `len` readable bytes here, and they stay mapped as long as `self`. That nobody
        // rewrites the file meanwhile cannot be checked: whoever runs the engine answers for it.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    /// Copies the bytes from `start` on to `to` from the disk. They do not stay in memory a second time, if the system can
    /// read so.
    pub fn read(&self, start: usize, to: &mut [u8]) -> Result<(), String> {
        let end = start.checked_add(to.len()).filter(|end| *end <= self.len).ok_or("reading the model file: past its end")?;
        if self.direct.as_ref().is_some_and(|f| read_direct(f, start, to).is_ok()) {
            return Ok(());
        }
        self.file.read_exact_at(to, start as u64).map_err(|e| format!("reading the model file: {e}"))?;
        self.release(start, end);
        Ok(())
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

/// `O_DIRECT`, whose value depends on the processor.
#[cfg(target_arch = "x86_64")]
fn open_direct(path: &Path) -> Option<File> {
    const O_DIRECT: i32 = 0x4000;
    std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path).ok()
}

#[cfg(not(target_arch = "x86_64"))]
fn open_direct(_: &Path) -> Option<File> {
    None
}

/// Reads whole pages around the bytes wanted into a buffer that starts on a page, as `O_DIRECT` asks, and copies them.
fn read_direct(file: &File, start: usize, to: &mut [u8]) -> std::io::Result<()> {
    thread_local!(static BUFFER: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) });
    BUFFER.with_borrow_mut(|buffer| {
        let from = start & !(PAGE - 1);
        let (skip, whole) = (start - from, (start - from + to.len()).next_multiple_of(PAGE));
        if buffer.len() < whole + PAGE {
            buffer.resize(whole + PAGE, 0);
        }
        let at = buffer.as_ptr().align_offset(PAGE);
        let pages = &mut buffer[at..at + whole];
        let mut got = 0;
        // the last page of the file comes short
        while got < skip + to.len() {
            match file.read_at(&mut pages[got..], (from + got) as u64)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                n => got += n,
            }
        }
        to.copy_from_slice(&pages[skip..skip + to.len()]);
        Ok(())
    })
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
        let mut part = vec![0; PAGE];
        map.read(100, &mut part).unwrap();
        assert!(part == data[100..100 + PAGE]);
        // up to the end of the file, and one byte more
        map.read(2 * PAGE + 100, &mut part).unwrap();
        assert!(part == data[2 * PAGE + 100..]);
        assert!(map.read(2 * PAGE + 101, &mut part).is_err());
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
