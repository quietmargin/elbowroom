//! Memory: buffers on the card, page-locked and shared memory on the host, and how much of the card is in use.

use super::args::{Arg, Plain};
use super::ffi::{
    hipDeviceGetPCIBusId, hipDeviceSynchronize, hipFree, hipHostFree, hipHostGetDevicePointer, hipHostMalloc, hipHostRegister, hipHostUnregister, hipMalloc,
    hipMemGetInfo, hipMemcpy, hipMemset, HIP_MEMCPY_DEVICE_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE,
};
use super::pages::LargePages;
use super::{check, need, Gpu};
use crate::system::card::{release_time, release_usual, used};
use std::ffi::{c_char, c_void, CStr};
use std::ptr;

static ALLOCATED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

static PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The most `allocated` has been since the last call, which starts again from what it is now.
pub fn take_peak() -> usize {
    PEAK.swap(allocated(), std::sync::atomic::Ordering::Relaxed)
}

/// A buffer of this size or more is waited for when it is freed, see `wait_freed`.
const FREE_WAIT_MIN: usize = 4 << 20;

/// Large buffers freed that the card may still hold: what the card held before the first of them, their bytes,
/// the bytes of buffers made since, and when the last of them was freed.
static FREED: std::sync::Mutex<(Option<usize>, usize, usize, Option<std::time::Instant>)> = std::sync::Mutex::new((None, 0, 0, None));

/// Waits of `wait_freed` so far and their microseconds.
static FREE_WAITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

static FREE_WAIT_US: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Where the card the runtime uses sits on the PCI bus, as the system writes it: `0000:03:00.0`.
pub fn pci_address() -> Option<String> {
    let mut id = [0 as c_char; 32];
    // SAFETY: the runtime writes at most the length given.
    if unsafe { hipDeviceGetPCIBusId(id.as_mut_ptr(), id.len() as i32, 0) } != 0 {
        return None;
    }
    Some(CStr::from_bytes_until_nul(&id.map(|c| c as u8)).ok()?.to_str().ok()?.to_lowercase())
}

/// Waits of `wait_freed` so far, and their seconds.
pub fn free_waits() -> (usize, f64) {
    (FREE_WAITS.load(std::sync::atomic::Ordering::Relaxed), 1e-6 * FREE_WAIT_US.load(std::sync::atomic::Ordering::Relaxed) as f64)
}

/// The card goes on holding a freed buffer for a while after `hipFree` returns, and
/// a buffer made in that time stands beside it. This waits until the card has given up the large buffers freed
/// so far: until its own count has fallen by their bytes, or, where that count cannot be read, for a time by
/// their size. The time counts from the last of them on: long after it, a count that is still high is another
/// program's. ELBOW_FREE_NOWAIT: no wait.
fn wait_freed() {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (base, freed, made, last) = std::mem::take(&mut *FREED.lock().unwrap());
    if freed == 0 || *OFF.get_or_init(|| std::env::var_os("ELBOW_FREE_NOWAIT").is_some()) {
        return;
    }
    let start = std::time::Instant::now();
    let last = last.unwrap_or(start);
    match base {
        Some(base) => {
            // what the card should hold once they are gone, with some room for what else uses the card
            let want = (base + made).saturating_sub(freed) + (16 << 20);
            let most = release_time(freed);
            while used().is_some_and(|u| u > want) && last.elapsed() < most {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        None => std::thread::sleep(release_usual(freed).saturating_sub(last.elapsed())),
    }
    FREE_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FREE_WAIT_US.fetch_add(start.elapsed().as_micros() as usize, std::sync::atomic::Ordering::Relaxed);
}

/// The memory got from the runtime and not given back: device address and size in bytes.
pub(super) static LIVE: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether `bytes` from `addr` on lie in one piece of live memory. Memory given back whose place was given out
/// again counts as live, so this can miss a view that outlived its buffer.
pub(super) fn check_live(what: &str, addr: u64, bytes: usize) -> Result<(), String> {
    let live = LIVE.lock().unwrap();
    let inside = live.range(..=addr).next_back().is_some_and(|(at, len)| (addr - at) as usize + bytes <= *len);
    if inside || bytes == 0 {
        Ok(())
    } else {
        Err(format!("{what}: {bytes} bytes at {addr:#x} are not in live memory"))
    }
}

/// Bytes the card has free, as the runtime says.
pub fn card_free() -> usize {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: both are live and of the type the call writes.
    unsafe { hipMemGetInfo(&mut free, &mut total) };
    free
}

/// Bytes of device memory in buffers now. The runtime and the kernels take more that is not counted.
pub fn allocated() -> usize {
    ALLOCATED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Device memory holding `len` values of `T`.
pub struct DevBuf<T: Plain> {
    pub(super) ptr: *mut c_void,
    pub(super) len: usize,
    /// false for a view into another buffer, which frees nothing
    owned: bool,
    _t: std::marker::PhantomData<T>,
}

impl<T: Plain> DevBuf<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub(super) fn arg(&self) -> Arg {
        Arg { value: self.ptr as u64, kind: T::KIND, pointer: true, bytes: self.len * std::mem::size_of::<T>() }
    }

    /// The device address, for a kernel that takes a list of buffers.
    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }

    /// A view of `len` values from `offset` on. The caller keeps the parent alive while the view is in use.
    pub fn slice(&self, offset: usize, len: usize) -> DevBuf<T> {
        assert!(offset.checked_add(len).is_some_and(|end| end <= self.len), "slice outside the buffer");
        DevBuf { ptr: (self.ptr as *mut T).wrapping_add(offset) as *mut c_void, len, owned: false, _t: std::marker::PhantomData }
    }
}

/// Page-locked host memory that kernels can read.
pub struct Pinned {
    pub(super) host: *mut u8,
    dev: *mut c_void,
    pub(super) len: usize,
    /// the memory, if it is our own and not the runtime's
    pages: Option<LargePages>,
}

impl Pinned {
    pub fn len(&self) -> usize {
        self.len
    }

    pub(super) fn arg(&self) -> Arg {
        Arg { value: self.dev as u64, kind: b'b', pointer: true, bytes: self.len }
    }

    /// The address kernels read it at.
    pub fn addr(&self) -> u64 {
        self.dev as u64
    }

    /// The memory on the host, for filling.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        // SAFETY: `pin` got `len` bytes here that live as long as `self`, and `&mut self` keeps the rest of the
        // host out. That no kernel uses them now is the caller's part, see the top of the file.
        unsafe { std::slice::from_raw_parts_mut(self.host, self.len) }
    }

    /// Copies `data` into the memory at `offset`, on the host.
    pub fn write(&mut self, offset: usize, data: &[u8]) {
        assert!(offset.checked_add(data.len()).is_some_and(|end| end <= self.len), "write outside the pinned memory");
        self.bytes_mut()[offset..offset + data.len()].copy_from_slice(data);
    }
}

/// Page-locked host memory for `len` values that the host and the kernels both read and write, with no copy call.
/// The host must not use it while a launched kernel that uses it may still run.
pub struct Shared<T: Plain> {
    mem: Pinned,
    pub(super) len: usize,
    _t: std::marker::PhantomData<T>,
}

impl<T: Plain> Shared<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub(super) fn arg(&self) -> Arg {
        self.dev().arg()
    }

    /// The memory as kernels address it.
    pub fn dev(&self) -> DevBuf<T> {
        DevBuf { ptr: self.mem.dev, len: self.len, owned: false, _t: std::marker::PhantomData }
    }

    /// Sets value `i`, on the host.
    pub fn set(&self, i: usize, v: T) {
        assert!(i < self.len, "write outside the shared memory");
        // SAFETY: the memory has room for `len` values of T and starts on a page, and `i` is below `len`.
        unsafe { ptr::write_volatile((self.mem.host as *mut T).add(i), v) };
    }

    /// Copies `data` to the start of the memory, on the host.
    pub fn write(&self, data: &[T]) {
        assert!(data.len() <= self.len, "write outside the shared memory");
        // SAFETY: the memory has room for `len` values of T and starts on a page. `data` is not
        // in it: nothing hands out a slice of shared memory.
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), self.mem.host as *mut T, data.len()) };
    }

    /// The first `n` values, as a kernel left them.
    pub fn read(&self, n: usize) -> Vec<T> {
        assert!(n <= self.len, "read outside the shared memory");
        // SAFETY: the memory has room for `len` values of T and starts on a page, `i` is below `len`,
        // and whatever a kernel left there is a `Plain` value.
        (0..n).map(|i| unsafe { ptr::read_volatile((self.mem.host as *const T).add(i)) }).collect()
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        LIVE.lock().unwrap().remove(&(self.dev as u64));
        let Some(pages) = self.pages.take() else {
            // SAFETY: `pin` got this memory and it is freed once. The runtime first waits for the device.
            unsafe { hipHostFree(self.host as *mut c_void) };
            return;
        };
        // SAFETY: waits for the device, which may still read the memory; then ends what `pin_large` began, once.
        let freed = check("hipDeviceSynchronize", unsafe { hipDeviceSynchronize() })
            .and_then(|()| check("hipHostUnregister", unsafe { hipHostUnregister(self.host as *mut c_void) }));
        if let Err(e) = freed {
            // the card may still know the memory: it stays
            eprintln!("page-locked memory is not given back: {e}");
            std::mem::forget(pages);
        }
    }
}

/// Copies of one piece of carried state, the newest `RING - 1` tokens deep. A token reads `cur()` and writes
/// `next()`, then `advance()` makes that the current one; `back(n)` returns to the state before the last n tokens.
pub struct Ring<T: Plain> {
    bufs: Vec<DevBuf<T>>,
    cur: usize,
}

/// Tokens a step may take back, plus one.
pub const RING: usize = 5;

impl<T: Plain + Default> Ring<T> {
    /// `RING` buffers of `len` values; the current one is zero.
    pub fn new(gpu: &Gpu, len: usize) -> Result<Ring<T>, String> {
        let bufs = (0..RING).map(|_| gpu.alloc::<T>(len)).collect::<Result<Vec<_>, _>>()?;
        gpu.zero(&bufs[0])?;
        Ok(Ring { bufs, cur: 0 })
    }

    /// Back to the state of `new`: the current buffer is zero, nothing can be taken back.
    pub fn reset(&mut self, gpu: &Gpu) -> Result<(), String> {
        gpu.zero(&self.bufs[self.cur])
    }

    pub fn cur(&self) -> &DevBuf<T> {
        &self.bufs[self.cur]
    }

    /// The buffer `n` tokens ahead of the current one, `n` below `RING`.
    pub fn ahead(&self, n: usize) -> &DevBuf<T> {
        assert!(n < RING);
        &self.bufs[(self.cur + n) % RING]
    }

    pub fn advance_by(&mut self, n: usize) {
        assert!(n < RING);
        self.cur = (self.cur + n) % RING;
    }

    pub fn next(&self) -> &DevBuf<T> {
        &self.bufs[(self.cur + 1) % RING]
    }

    pub fn advance(&mut self) {
        self.cur = (self.cur + 1) % RING;
    }

    /// Only the last `RING - 1` tokens can be taken back; the caller counts.
    pub fn back(&mut self, n: usize) {
        assert!(n < RING);
        self.cur = (self.cur + RING - n) % RING;
    }
}

impl<T: Plain> Drop for DevBuf<T> {
    fn drop(&mut self) {
        if self.owned {
            let bytes = self.len * std::mem::size_of::<T>();
            ALLOCATED.fetch_sub(bytes, std::sync::atomic::Ordering::Relaxed);
            if bytes >= FREE_WAIT_MIN {
                let mut freed = FREED.lock().unwrap();
                if freed.1 == 0 {
                    freed.0 = used();
                }
                freed.1 += bytes;
                freed.3 = Some(std::time::Instant::now());
            }
            LIVE.lock().unwrap().remove(&(self.ptr as u64));
            // SAFETY: `alloc` got this memory and only its owner frees it. The runtime first waits for the device.
            unsafe { hipFree(self.ptr) };
        }
    }
}

impl Gpu {
    /// A new buffer. What is in it is not defined. A large one first waits until the card has given up the large
    /// buffers freed before, see `wait_freed`.
    pub fn alloc<T: Plain>(&self, len: usize) -> Result<DevBuf<T>, String> {
        let bytes = len.checked_mul(std::mem::size_of::<T>()).ok_or("allocation size overflow")?;
        if bytes >= FREE_WAIT_MIN {
            wait_freed();
        } else {
            let mut freed = FREED.lock().unwrap();
            if freed.1 > 0 {
                freed.2 += bytes;
            }
        }
        let mut p = ptr::null_mut();
        // SAFETY: `p` is where the address goes.
        check("hipMalloc", unsafe { hipMalloc(&mut p, bytes) })?;
        PEAK.fetch_max(ALLOCATED.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed) + bytes, std::sync::atomic::Ordering::Relaxed);
        LIVE.lock().unwrap().insert(p as u64, bytes);
        let buf = DevBuf { ptr: p, len, owned: true, _t: std::marker::PhantomData };
        // ELBOW_POISON=<byte>: every new buffer is filled with it, so that a read of memory nothing wrote shows:
        // 255 makes such values NaN, another byte changes them from run to run of the same work
        static POISON: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
        if let Some(byte) = *POISON.get_or_init(|| std::env::var("ELBOW_POISON").ok().and_then(|v| v.parse().ok())) {
            if bytes > 0 {
                self.fill(&buf, byte)?;
            }
        }
        Ok(buf)
    }

    /// Sets every byte of a buffer to `byte`.
    pub(super) fn fill<T: Plain>(&self, buf: &DevBuf<T>, byte: i32) -> Result<(), String> {
        // SAFETY: the buffer has `len` values, and any bytes are values of a `Plain` type.
        check("hipMemset", unsafe { hipMemset(buf.ptr, byte, buf.len * std::mem::size_of::<T>()) })
    }

    /// Copies `data` into a buffer from value `at` on. Every copy from the host goes through here, but for the one
    /// that `bench_overlap` times.
    fn copy_in<T: Plain>(&self, buf: &DevBuf<T>, at: usize, data: &[T]) -> Result<(), String> {
        need(at.checked_add(data.len()).is_some_and(|end| end <= buf.len), "copy to the card: outside the buffer")?;
        let dst = (buf.ptr as *mut T).wrapping_add(at) as *mut c_void;
        // SAFETY: the values fit behind `at`, as just checked, and the call returns once `data` has been read.
        check("hipMemcpy", unsafe { hipMemcpy(dst, data.as_ptr() as *const c_void, std::mem::size_of_val(data), HIP_MEMCPY_HOST_TO_DEVICE) })
    }

    /// Copies the first `len` values of `src` to the start of `dst`, on the device.
    fn copy_on_card<T: Plain>(&self, src: &DevBuf<T>, dst: &DevBuf<T>, len: usize) -> Result<(), String> {
        need(len <= src.len && len <= dst.len, "copy on the card: outside a buffer")?;
        // SAFETY: both have `len` values, as just checked. Two views that overlap are the caller's part.
        check("hipMemcpy", unsafe { hipMemcpy(dst.ptr, src.ptr, len * std::mem::size_of::<T>(), HIP_MEMCPY_DEVICE_TO_DEVICE) })
    }

    /// Gives `buf` room for `len` values and keeps its first `keep`. Waits for the device first.
    pub fn resize<T: Plain>(&self, buf: &mut DevBuf<T>, len: usize, keep: usize) -> Result<(), String> {
        need(buf.owned && keep <= len.min(buf.len), "resize: a view, or more to keep than there is")?;
        self.sync()?;
        let new = self.alloc::<T>(len)?;
        if keep > 0 {
            self.copy_on_card(buf, &new, keep)?;
        }
        *buf = new;
        Ok(())
    }

    /// Copies `src` to the start of `dst` on the device, after the kernels launched so far. The two do not overlap.
    pub fn copy<T: Plain>(&self, src: &DevBuf<T>, dst: &DevBuf<T>) -> Result<(), String> {
        need(src.len <= dst.len, "copy: larger than the buffer")?;
        self.copy_on_card(src, dst, src.len)
    }

    /// A new buffer with a copy of `data`.
    pub fn upload<T: Plain>(&self, data: &[T]) -> Result<DevBuf<T>, String> {
        let buf = self.alloc::<T>(data.len())?;
        self.copy_in(&buf, 0, data)?;
        Ok(buf)
    }

    /// The whole buffer, copied to the host.
    pub fn download<T: Plain + Default>(&self, buf: &DevBuf<T>) -> Result<Vec<T>, String> {
        let mut out = vec![T::default(); buf.len];
        let bytes = std::mem::size_of_val(out.as_slice());
        // SAFETY: `out` has the length of the buffer, and any bytes are values of a `Plain` type.
        self.timed(2, || check("hipMemcpy", unsafe { hipMemcpy(out.as_mut_ptr() as *mut c_void, buf.ptr, bytes, HIP_MEMCPY_DEVICE_TO_HOST) }))?;
        Ok(out)
    }

    /// Copies `data` to the start of a device buffer.
    pub fn put<T: Plain>(&self, buf: &DevBuf<T>, data: &[T]) -> Result<(), String> {
        need(data.len() <= buf.len, "put: larger than the buffer")?;
        self.timed(3, || self.copy_in(buf, 0, data))
    }

    /// Overwrites a device buffer with zeros.
    pub fn zero<T: Plain + Default>(&self, buf: &DevBuf<T>) -> Result<(), String> {
        self.copy_in(buf, 0, &vec![T::default(); buf.len])
    }

    /// `len` bytes of page-locked host memory, with the default flags.
    pub fn pin(&self, len: usize) -> Result<Pinned, String> {
        let mut host = ptr::null_mut();
        // SAFETY: `host` is where the address goes.
        check("hipHostMalloc", unsafe { hipHostMalloc(&mut host, len, 0) })?;
        let mut mem = Pinned { host: host as *mut u8, dev: ptr::null_mut(), len, pages: None };
        // SAFETY: `host` is from the call above, and `dev` is where its address on the device goes.
        check("hipHostGetDevicePointer", unsafe { hipHostGetDevicePointer(&mut mem.dev, host, 0) })?;
        LIVE.lock().unwrap().insert(mem.dev as u64, len);
        Ok(mem)
    }

    /// `pin` for memory in many blocks: of large pages if `ELBOW_LARGE_PAGES` is 1, and where that fails as `pin` has it.
    /// Not for one block of all experts: the card then stood still for longer, not shorter.
    pub fn pin_block(&self, len: usize) -> Result<Pinned, String> {
        static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASKED.get_or_init(|| std::env::var_os("ELBOW_LARGE_PAGES").is_some_and(|v| v == "1")) {
            match self.pin_large(len) {
                Ok(mem) => return Ok(mem),
                Err(e) => eprintln!("{e}; the usual page-locked memory instead"),
            }
        }
        self.pin(len)
    }

    /// `pin` with memory of our own in large pages.
    fn pin_large(&self, len: usize) -> Result<Pinned, String> {
        let pages = LargePages::new(len)?;
        let host = pages.start();
        // SAFETY: the memory is mapped, `pages.len()` bytes from `host` on, and stays so until `Pinned` has unregistered it.
        check("hipHostRegister", unsafe { hipHostRegister(host as *mut c_void, pages.len(), 0) })?;
        let mut mem = Pinned { host, dev: ptr::null_mut(), len, pages: Some(pages) };
        // SAFETY: `host` was registered above, and `dev` is where its address on the device goes.
        check("hipHostGetDevicePointer", unsafe { hipHostGetDevicePointer(&mut mem.dev, host as *mut c_void, 0) })?;
        LIVE.lock().unwrap().insert(mem.dev as u64, len);
        Ok(mem)
    }

    pub fn shared<T: Plain>(&self, len: usize) -> Result<Shared<T>, String> {
        Ok(Shared { mem: self.pin(len.max(1) * std::mem::size_of::<T>())?, len, _t: std::marker::PhantomData })
    }

    /// Copies `data`, the bytes of whole values, to the start of a device buffer.
    pub fn write_any<T: Plain>(&self, buf: &DevBuf<T>, data: &[u8]) -> Result<(), String> {
        need(data.len().is_multiple_of(std::mem::size_of::<T>()) && data.len() <= buf.len * std::mem::size_of::<T>(), "write_any: outside the buffer")?;
        let bytes = DevBuf { ptr: buf.ptr, len: buf.len * std::mem::size_of::<T>(), owned: false, _t: std::marker::PhantomData };
        self.copy_in(&bytes, 0, data)
    }

    /// Copies `data` into a device byte buffer at `offset`.
    pub fn write(&self, buf: &DevBuf<u8>, offset: usize, data: &[u8]) -> Result<(), String> {
        need(offset.checked_add(data.len()).is_some_and(|end| end <= buf.len), "write: outside the buffer")?;
        self.timed(4, || self.copy_in(buf, offset, data))
    }
}
