//! Thin binding to the HIP C API: load the kernel code object, allocate, copy, launch.
//! Kernel arguments are packed by hand, in one wrapper function per kernel. `launch` holds their number and types
//! against the kernel's parameters, which build.rs reads from the source.
//!
//! With `mmap.rs` the only module that may use `unsafe`. The wrappers check the sizes of the buffers they are
//! given. What they cannot check, and their callers answer for:
//! - a `Kernel` is the one the wrapper names: one with other parameters is refused, one with the same is not;
//! - a view (`DevBuf::slice`, `Shared::dev`) is not used after the buffer it looks into is gone (*);
//! - slots, addresses, cells and other indices that lie in device or shared memory are in range (*);
//! - a buffer that a kernel writes is not passed to it a second time under another name (*);
//! - the host leaves shared and page-locked memory alone while a kernel that uses it may still run.
//!
//! With ELBOW_CHECK set those marked (*) are checked before every launch, which is slow.
#![allow(unsafe_code)]

use crate::quant::{f32_to_f16, half, matvec_q8_0, q6k_values, quantize_q8_0, Format, Matrix, K_BLOCK};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;

static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.co"));

const HIP_MEMCPY_HOST_TO_DEVICE: u32 = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: u32 = 2;
const HIP_EXT_ANY_ORDER_LAUNCH: u32 = 1;
const HIP_MEMCPY_DEVICE_TO_DEVICE: u32 = 3;

#[link(name = "amdhip64")]
extern "C" {
    fn hipInit(flags: u32) -> i32;
    fn hipGetErrorString(err: i32) -> *const c_char;
    fn hipModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> i32;
    fn hipModuleUnload(module: *mut c_void) -> i32;
    fn hipModuleGetFunction(func: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> i32;
    fn hipModuleLaunchKernel(
        func: *mut c_void,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_mem_bytes: u32,
        stream: *mut c_void,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;
    /// takes the grid in threads, not in blocks
    fn hipExtModuleLaunchKernel(
        func: *mut c_void,
        threads_x: u32,
        threads_y: u32,
        threads_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_mem_bytes: usize,
        stream: *mut c_void,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
        start_event: *mut c_void,
        stop_event: *mut c_void,
        flags: u32,
    ) -> i32;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    fn hipMemset(dst: *mut c_void, value: i32, size: usize) -> i32;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn hipHostFree(ptr: *mut c_void) -> i32;
    fn hipHostGetDevicePointer(dev: *mut *mut c_void, host: *mut c_void, flags: u32) -> i32;
    fn hipFree(ptr: *mut c_void) -> i32;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: u32) -> i32;
    fn hipDeviceSynchronize() -> i32;
    fn hipStreamQuery(stream: *mut c_void) -> i32;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn hipDeviceGetPCIBusId(pci_bus_id: *mut c_char, len: i32, device: i32) -> i32;
    fn hipStreamCreate(stream: *mut *mut c_void) -> i32;
    fn hipStreamDestroy(stream: *mut c_void) -> i32;
    fn hipMemcpyAsync(dst: *mut c_void, src: *const c_void, size: usize, kind: u32, stream: *mut c_void) -> i32;
}

/// Types whose values may be copied to and from the card as bytes.
///
/// # Safety
/// Every pattern of bits must be a value of the type, and the type must have no padding.
pub unsafe trait Plain: Copy {
    /// a letter for the type, for holding arguments against a kernel's parameters
    const KIND: u8;
}
// SAFETY: integers and floats have no padding, and any bits are a value.
unsafe impl Plain for u8 {
    const KIND: u8 = b'b';
}
// SAFETY: as for u8.
unsafe impl Plain for i8 {
    const KIND: u8 = b'c';
}
// SAFETY: as for u8.
unsafe impl Plain for u16 {
    const KIND: u8 = b'h';
}
// SAFETY: as for u8.
unsafe impl Plain for i32 {
    const KIND: u8 = b'i';
}
// SAFETY: as for u8.
unsafe impl Plain for u64 {
    const KIND: u8 = b'l';
}
// SAFETY: as for u8.
unsafe impl Plain for f32 {
    const KIND: u8 = b'f';
}

fn need(ok: bool, msg: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(msg.to_string())
    }
}

/// A parameter of a kernel, from the source the kernels were compiled from (`signatures` in build.rs).
struct Param {
    /// the type of the value or of what the pointer points at, as `Plain::KIND`; 'x' is 16 bytes of anything
    kind: u8,
    pointer: bool,
    /// the kernel may write through the pointer
    written: bool,
    /// `__restrict__`: what is written through any pointer of the kernel does not overlap this one
    alone: bool,
}

static SIGNATURES: &[(&str, &[Param])] = include!(concat!(env!("OUT_DIR"), "/signatures.rs"));

/// The most parameters of a kernel that `launch` takes.
const MAX_ARGS: usize = 32;

/// An argument of a kernel: its value, and what `launch` holds against the kernel's parameter.
#[derive(Clone, Copy)]
struct Arg {
    value: u64,
    kind: u8,
    pointer: bool,
    /// size of the memory at a pointer
    bytes: usize,
}

/// A pointer to nothing, for a part of a kernel that is not used.
const NULL: Arg = Arg { value: 0, kind: 0, pointer: true, bytes: 0 };

impl Arg {
    fn fits(&self, p: &Param) -> bool {
        self.pointer == p.pointer && (self.kind == p.kind || self.pointer && (self.value == 0 || p.kind == b'x'))
    }

    fn overlaps(&self, other: &Arg) -> bool {
        let (a, b) = (self.value as usize, other.value as usize);
        self.pointer && other.pointer && a < b + other.bytes && b < a + self.bytes
    }

    fn name(&self) -> String {
        format!("{}{}", self.kind as char, if self.pointer { "*" } else { "" })
    }
}

/// Lists of experts as `mvw_q6_k` takes them, for a check; a kernel reads each expert up to byte `end`.
struct Experts<'a> {
    addr: &'a DevBuf<u64>,
    span: &'a DevBuf<i32>,
    sels: &'a DevBuf<i32>,
    n_sel: usize,
    end: usize,
}

fn in_range(what: &str, list: &[i32], end: usize) -> Result<(), String> {
    match list.iter().position(|&i| i < 0 || i as usize >= end) {
        Some(at) => Err(format!("{what} {} at place {at}, not below {end}", list[at])),
        None => Ok(()),
    }
}

trait ToArg {
    fn to_arg(self) -> Arg;
}

impl ToArg for Arg {
    fn to_arg(self) -> Arg {
        self
    }
}

impl ToArg for i32 {
    fn to_arg(self) -> Arg {
        Arg { value: self as u32 as u64, kind: b'i', pointer: false, bytes: 0 }
    }
}

impl ToArg for u32 {
    fn to_arg(self) -> Arg {
        Arg { value: self as u64, kind: b'u', pointer: false, bytes: 0 }
    }
}

impl ToArg for f32 {
    fn to_arg(self) -> Arg {
        Arg { value: self.to_bits() as u64, kind: b'f', pointer: false, bytes: 0 }
    }
}

impl ToArg for usize {
    fn to_arg(self) -> Arg {
        Arg { value: self as u64, kind: b'l', pointer: false, bytes: 0 }
    }
}

/// The arguments of a kernel in the order of its parameters; `launch` checks their types.
macro_rules! args {
    ($($a:expr),*) => {
        [$(ToArg::to_arg($a)),*]
    };
}

fn check(what: &str, err: i32) -> Result<(), String> {
    if err == 0 {
        return Ok(());
    }
    // SAFETY: the runtime returns a string constant for any number, known or not.
    let msg = unsafe { CStr::from_ptr(hipGetErrorString(err)) }.to_string_lossy().into_owned();
    Err(format!("{what}: HIP error {err} ({msg})"))
}

/// The kinds of device call that `Gpu::spent` times. A wait, a download and an upload also wait for the kernels
/// launched before them, so their time is mostly the device's work.
pub const CALLS: [&str; 5] = ["launching kernels", "waits", "downloads", "small uploads", "expert copies"];

/// The loaded kernel module. One per process.
pub struct Gpu {
    module: *mut c_void,
    /// kernel launches so far
    pub launches: std::cell::Cell<u64>,
    /// seconds and calls so far, per kind of device call, see `CALLS`
    pub spent: std::cell::Cell<[(f64, u64); 5]>,
    /// ELBOW_CHECK is set: slow checks of what the wrappers' callers answer for
    check: bool,
    merge_off: bool,
    /// with ELBOW_PROFILE set: per kernel its name, launches and seconds, each launch waited for
    profile: Option<std::cell::RefCell<std::collections::HashMap<usize, (String, u64, f64)>>>,
    by_grid: bool,
    /// waits of `await_ids` that had to fall back to a device wait
    pub late_ids: std::cell::Cell<u64>,
    /// what `mvt_q8_0` needs, made at its first call
    mvt: std::cell::RefCell<Option<Mvt>>,
    /// ELBOW_NO_MVT or ELBOW_NO_MVS is set: see `mvs_on`
    mvs_off: bool,
    /// ELBOW_ATTN_SLOW is set: `attn_w` stays with elb_attn_scores_w and elb_attn_mix_w
    attn_slow: bool,
    /// ELBOW_ATTN_OLD is set: the attention scores stay with the kernels of before, see `attn_m`
    attn_old: bool,
    gdn_slow: bool,
    /// ELBOW_GDN_OLD or ELBOW_GDN_SLOW is set: the delta-net steps stay with one or two rows a wave, see `gdn_rows4`
    gdn_old: bool,
    /// ELBOW_Q6_OLD is set: the Q6_K expert products stay with the kernels of before, see `q6_tiles`
    q6_old: bool,
    fl: std::cell::RefCell<Option<Fl>>,
    fl_slow: bool,
    /// the kernels of `mvg_q8_0` for weights from Q8_0 and from Q6_K, made at the first call
    mvg: [std::cell::RefCell<Option<Mvg>>; 2],
    /// ELBOW_NO_OVERLAP is set: a step's expert products wait for the copies, see `overlap`
    overlap_off: bool,
    /// the launches do not wait for the ones before them, see `unordered`
    any_order: std::cell::Cell<bool>,
    /// the stream of the launches; null is the default one. Only `bench_overlap` sets another.
    stream: std::cell::Cell<*mut c_void>,
}

/// The Q8_0 products on regrouped weights: for many tokens with 1 or 2 groups of 16 a wave, and for at most 16
/// tokens; `glu` the same for a gate and up pair.
struct Mvg {
    plain: [Kernel; 3],
    glu: [Kernel; 3],
    parts: Kernel,
}

/// Bytes of a record of regrouped weights (16 rows of one block of 32) from Q8_0 and from Q6_K, and the blocks of a
/// segment of a sum.
const Q8G_REC: usize = 544;
const Q6G_REC: usize = 640;
const Q8G_SEG: usize = 8;

/// The rows of matrices in one format (Q8_0 or Q6_K), one matrix after the other, in the form elb_mvg*_q8_0 and
/// elb_mvg*_q6_k read: per group of 16 rows and block of 32 values the 16 scales, for Q6_K those of the first 16
/// values and then those of the others, then the 16 rows' values. Rows past the last are zero.
pub fn regroup(mats: &[&Matrix]) -> Vec<u8> {
    let (fmt, n_in) = (mats[0].fmt, mats[0].n_in);
    assert!(mats.iter().all(|m| m.fmt == fmt && m.n_in == n_in), "regroup: matrices of two kinds");
    regroup_rows(&mats.iter().flat_map(|m| (0..m.n_out).map(|r| m.row(r))).collect::<Vec<_>>(), fmt, n_in)
}

/// `regroup` of a gate and an up matrix for `mvg_glu_q8_0`: 4 gate rows, then the 4 up rows of the same indices, and
/// so on.
pub fn regroup_glu(gate: &Matrix, up: &Matrix) -> Vec<u8> {
    assert!((gate.fmt, gate.n_in, gate.n_out) == (up.fmt, up.n_in, up.n_out) && gate.n_out.is_multiple_of(4), "regroup_glu: the matrices do not pair");
    let rows: Vec<&[u8]> = (0..gate.n_out).step_by(4).flat_map(|r| [gate, up].into_iter().flat_map(move |m| (r..r + 4).map(|r| m.row(r)))).collect();
    regroup_rows(&rows, gate.fmt, gate.n_in)
}

/// Bytes of a record in `len` bytes of regrouped weights with `blocks` records, which tells the two forms apart.
fn regrouped(len: usize, blocks: usize) -> Result<usize, String> {
    [Q8G_REC, Q6G_REC].into_iter().find(|rec| len == blocks * rec).ok_or_else(|| "regrouped weights: size mismatch".into())
}

fn regroup_rows(rows: &[&[u8]], fmt: Format, n_in: usize) -> Vec<u8> {
    let (n_blk, rec) = (n_in / 32, if fmt == Format::Q6K { Q6G_REC } else { Q8G_REC });
    assert!(n_in.is_multiple_of(fmt.block()) && matches!(fmt, Format::Q8_0 | Format::Q6K), "regroup: not for these rows");
    let mut out = vec![0u8; rows.len().div_ceil(16) * n_blk * rec];
    for (r, row) in rows.iter().enumerate() {
        let (first, r) = (r / 16 * n_blk * rec, r % 16);
        if fmt == Format::Q6K {
            for (k, blk) in row.chunks_exact(fmt.bytes(K_BLOCK)).enumerate() {
                for (b, q) in q6k_values(blk).as_chunks::<32>().0.iter().enumerate() {
                    let to = &mut out[first + (k * 8 + b) * rec..][..rec];
                    for s in 0..2 {
                        let scale = half(blk, 208) * (blk[192 + 2 * b + s] as i8) as f32;
                        to[s * 64 + r * 4..][..4].copy_from_slice(&scale.to_le_bytes());
                    }
                    to[128 + r * 32..][..32].iter_mut().zip(q).for_each(|(o, q)| *o = *q as u8);
                }
            }
        } else {
            for (b, blk) in row.as_chunks::<34>().0.iter().enumerate() {
                let to = &mut out[first + b * rec..][..rec];
                to[r * 2..][..2].copy_from_slice(&blk[..2]);
                to[32 + r * 32..][..32].copy_from_slice(&blk[2..]);
            }
        }
    }
    out
}

/// The kernels and scratch memory of the Q8_0 product with the matrix instruction.
/// The kernels of the float products for many tokens and the scratch for an input rounded to BF16.
struct Fl {
    mvt48_f32: Kernel,
    to_bf16: Kernel,
    mvm1_bf16: Kernel,
    mvm4_bf16: Kernel,
    xb: DevBuf<u16>,
}

/// The fewest tokens for elb_mvm4_bf16; below it elb_mvm1_bf16 does less work.
const MVM4_MIN: usize = 48;

struct Mvt {
    kernels: Vec<Kernel>,
    xd_t: Kernel,
    xdt: DevBuf<f32>,
    part: DevBuf<f32>,
}

/// The kinds of `elb_mvt*_q8_0`: the blocks of a leaf and the leaves of a slice.
const MVT_KINDS: [(usize, usize); 4] = [(1, 8), (1, 16), (2, 8), (4, 4)];
/// The most tokens of one launch of `elb_mvt*_q8_0`, and the floats of its `part`.
const MVT_RUN: usize = 256;
const MVT_PART: usize = 4 << 20;
/// The fewest selections of an expert for elb_mvs_q6_k; below it the wide kernel is as fast (timed on gfx1201).
pub const MVS_MIN: usize = 8;

/// The kind of `elb_mvt*_q8_0` for a product, if it is faster there than the wide kernel (timed on gfx1201).
pub fn mvt_kind(n_in: usize, n_out: usize, n_tok: usize) -> Option<usize> {
    if !n_out.is_multiple_of(16) {
        return None;
    }
    let (kind, least) = match n_in {
        256 if n_out >= 1024 => (0, 16),
        512 if n_out >= 1024 => (1, 16),
        2048 if n_out >= 2048 => (2, 64),
        2048 if n_out >= 1024 => (2, 128),
        4096 if n_out >= 2048 => (3, 128),
        _ => return None,
    };
    (n_tok >= least).then_some(kind)
}

static ALLOCATED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The most `allocated` has been since the last call, which starts again from what it is now.
pub fn take_peak() -> usize {
    PEAK.swap(allocated(), std::sync::atomic::Ordering::Relaxed)
}

/// A buffer of this size or more is waited for when it is freed, see `wait_freed`.
const FREE_WAIT_MIN: usize = 4 << 20;

/// Large buffers freed that the card may still hold: what the card held before the first of them, their bytes,
/// and the bytes of buffers made since.
static FREED: std::sync::Mutex<(Option<usize>, usize, usize)> = std::sync::Mutex::new((None, 0, 0));
/// Waits of `wait_freed` so far and their microseconds.
static FREE_WAITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static FREE_WAIT_US: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Bytes the card holds, by the kernel driver's own count (amdgpu's mem_info_vram_used of the device the runtime
/// uses), if it can be read. The runtime's `hipMemGetInfo` does not do: it counts a buffer as gone at once.
fn card_used() -> Option<usize> {
    static FILE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let file = FILE.get_or_init(|| {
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
        let file = format!("/sys/bus/pci/devices/{id}/mem_info_vram_used");
        std::fs::read_to_string(&file).ok().map(|_| file)
    });
    std::fs::read_to_string(file.as_ref()?).ok()?.trim().parse().ok()
}

/// Waits of `wait_freed` so far, and their seconds.
pub fn free_waits() -> (usize, f64) {
    (FREE_WAITS.load(std::sync::atomic::Ordering::Relaxed), 1e-6 * FREE_WAIT_US.load(std::sync::atomic::Ordering::Relaxed) as f64)
}

/// The card goes on holding a freed buffer for a while after `hipFree` returns (about 20 ms a GiB measured), and
/// a buffer made in that time stands beside it. This waits until the card has given up the large buffers freed
/// so far: until its own count has fallen by their bytes, or, where that count cannot be read, for a time by
/// their size. ELBOW_FREE_NOWAIT: no wait.
fn wait_freed() {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (base, freed, made) = std::mem::take(&mut *FREED.lock().unwrap());
    if freed == 0 || *OFF.get_or_init(|| std::env::var_os("ELBOW_FREE_NOWAIT").is_some()) {
        return;
    }
    let start = std::time::Instant::now();
    match base {
        Some(base) => {
            // what the card should hold once they are gone, with some room for what else uses the card
            let want = (base + made).saturating_sub(freed) + (16 << 20);
            let most = std::time::Duration::from_micros(50_000 + 60 * (freed >> 20) as u64);
            while card_used().is_some_and(|u| u > want) && start.elapsed() < most {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        None => std::thread::sleep(std::time::Duration::from_micros(25 * (freed >> 20) as u64)),
    }
    FREE_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    FREE_WAIT_US.fetch_add(start.elapsed().as_micros() as usize, std::sync::atomic::Ordering::Relaxed);
}

/// The memory got from the runtime and not given back: device address and size in bytes.
static LIVE: std::sync::Mutex<std::collections::BTreeMap<u64, usize>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether `bytes` from `addr` on lie in one piece of live memory. Memory given back whose place was given out
/// again counts as live, so this can miss a view that outlived its buffer.
fn check_live(what: &str, addr: u64, bytes: usize) -> Result<(), String> {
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
    ptr: *mut c_void,
    len: usize,
    /// false for a view into another buffer, which frees nothing
    owned: bool,
    _t: std::marker::PhantomData<T>,
}

impl<T: Plain> DevBuf<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    fn arg(&self) -> Arg {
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

/// A kernel of the engine's code object. It must not be launched after its `Gpu` is dropped, which unloads the code.
pub struct Kernel {
    func: *mut c_void,
    name: &'static str,
    params: &'static [Param],
}

/// Page-locked host memory that kernels can read.
pub struct Pinned {
    host: *mut u8,
    dev: *mut c_void,
    len: usize,
}

impl Pinned {
    pub fn len(&self) -> usize {
        self.len
    }

    fn arg(&self) -> Arg {
        Arg { value: self.dev as u64, kind: b'b', pointer: true, bytes: self.len }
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
    len: usize,
    _t: std::marker::PhantomData<T>,
}

impl<T: Plain> Shared<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    fn arg(&self) -> Arg {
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
        // SAFETY: `pin` got this memory and it is freed once. The runtime first waits for the device.
        unsafe { hipHostFree(self.host as *mut c_void) };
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
/// Tokens one step can take.
pub const T_MAX: usize = RING - 1;
/// Tokens one wide step can take, see `GpuForward::step_wide`.
pub const WIDE_MAX: usize = 256;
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

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        let mut module = ptr::null_mut();
        // SAFETY: KERNELS is a whole code object made by the build, and `module` is where the handle goes.
        unsafe {
            check("hipInit", hipInit(0))?;
            check("hipModuleLoadData", hipModuleLoadData(&mut module, KERNELS.as_ptr() as *const c_void))?;
        }
        Ok(Gpu {
            module,
            check: std::env::var_os("ELBOW_CHECK").is_some(),
            merge_off: std::env::var_os("ELBOW_NO_MERGE").is_some(),
            overlap_off: std::env::var_os("ELBOW_NO_OVERLAP").is_some(),
            any_order: std::cell::Cell::new(false),
            stream: std::cell::Cell::new(ptr::null_mut()),
            launches: std::cell::Cell::new(0),
            spent: Default::default(),
            profile: std::env::var_os("ELBOW_PROFILE").map(|_| Default::default()),
            by_grid: std::env::var_os("ELBOW_PROFILE").is_some_and(|v| v == "grid"),
            late_ids: Default::default(),
            mvt: Default::default(),
            mvs_off: std::env::var_os("ELBOW_NO_MVT").is_some() || std::env::var_os("ELBOW_NO_MVS").is_some(),
            attn_slow: std::env::var_os("ELBOW_ATTN_SLOW").is_some(),
            gdn_slow: std::env::var_os("ELBOW_GDN_SLOW").is_some(),
            gdn_old: std::env::var_os("ELBOW_GDN_OLD").is_some() || std::env::var_os("ELBOW_GDN_SLOW").is_some(),
            q6_old: std::env::var_os("ELBOW_Q6_OLD").is_some(),
            attn_old: std::env::var_os("ELBOW_ATTN_OLD").is_some(),
            fl: Default::default(),
            fl_slow: std::env::var_os("ELBOW_FLOAT_SLOW").is_some(),
            mvg: Default::default(),
        })
    }

    /// Looks a kernel up by its name in `kernels.hip`.
    pub fn kernel(&self, name: &str) -> Result<Kernel, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut func = ptr::null_mut();
        // SAFETY: the module is loaded as long as `self` lives, and the name ends in a zero.
        check(name, unsafe { hipModuleGetFunction(&mut func, self.module, cname.as_ptr()) })?;
        if let Some(p) = &self.profile {
            p.borrow_mut().insert(func as usize, (name.to_string(), 0, 0.0));
        }
        let (name, params) = SIGNATURES.iter().find(|s| s.0 == name).ok_or_else(|| format!("{name}: not in the list of kernels"))?;
        Ok(Kernel { func, name, params })
    }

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
    fn fill<T: Plain>(&self, buf: &DevBuf<T>, byte: i32) -> Result<(), String> {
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

    fn timed<R>(&self, kind: usize, f: impl FnOnce() -> R) -> R {
        let start = std::time::Instant::now();
        let r = f();
        let mut spent = self.spent.get();
        spent[kind].0 += start.elapsed().as_secs_f64();
        spent[kind].1 += 1;
        self.spent.set(spent);
        r
    }

    /// Waits until everything launched so far is done.
    pub fn sync(&self) -> Result<(), String> {
        // SAFETY: the call takes nothing and only waits.
        self.timed(1, || check("hipDeviceSynchronize", unsafe { hipDeviceSynchronize() }))
    }

    /// The launches made in `f` do not wait for the launches before them; the next launch outside waits for all.
    /// Nothing in `f` may read or write what a launch still running writes, or write what it reads: that is every
    /// launch since the last one outside an `unordered`, that one included.
    pub fn unordered<R>(&self, f: impl FnOnce() -> R) -> R {
        let before = self.any_order.replace(true);
        let r = f();
        self.any_order.set(before);
        r
    }

    /// False with ELBOW_NO_OVERLAP set: a step's expert copies and products run one after the other.
    pub fn overlap(&self) -> bool {
        !self.overlap_off
    }

    /// Holds the arguments against the parameters of the kernel: how many, and the type of each. With ELBOW_CHECK
    /// set also that nothing the kernel writes overlaps another argument, where its source says so.
    fn check_args(&self, k: &Kernel, args: &[Arg]) -> Result<(), String> {
        if args.len() != k.params.len() || args.len() > MAX_ARGS {
            return Err(format!("{}: {} arguments for {} parameters", k.name, args.len(), k.params.len()));
        }
        // nearly always every type is the same: one pass without branches, as this runs before every launch
        let same = args.iter().zip(k.params).fold(true, |same, (a, p)| same & (a.kind == p.kind) & (a.pointer == p.pointer));
        if let Some(i) = if same { None } else { args.iter().zip(k.params).position(|(a, p)| !a.fits(p)) } {
            return Err(format!("{}: argument {i} is {}, not what the kernel takes", k.name, args[i].name()));
        }
        if self.check {
            for (i, a) in args.iter().enumerate().filter(|(_, a)| a.pointer && a.value != 0) {
                check_live(&format!("{}: argument {i}", k.name), a.value, a.bytes)?;
            }
            for (i, (a, p)) in args.iter().zip(k.params).enumerate().filter(|(_, (_, p))| p.written) {
                for (j, (b, q)) in args.iter().zip(k.params).enumerate() {
                    if i != j && (p.alone || q.alone) && a.overlaps(b) {
                        return Err(format!("{}: argument {i} is written and overlaps argument {j}", k.name));
                    }
                }
            }
        }
        Ok(())
    }

    /// The first `n` values of a list for a check, as they are once everything launched is done.
    fn list<T: Plain + Default>(&self, buf: &DevBuf<T>, n: usize) -> Result<Vec<T>, String> {
        let part = buf.slice(0, n);
        check_live("a list", part.addr(), n * std::mem::size_of::<T>())?;
        self.sync()?;
        self.download(&part)
    }

    /// With ELBOW_CHECK set: the first `n` values of `buf` are indices below `end`.
    fn check_range(&self, what: &str, buf: &DevBuf<i32>, n: usize, end: usize) -> Result<(), String> {
        if !self.check {
            return Ok(());
        }
        in_range(what, &self.list(buf, n)?, end)
    }

    /// Every one of `slots` is in an allocation of the bank that is live.
    fn check_slots(&self, what: &str, bank: (&DevBuf<u64>, usize), slots: &[i32], slot_bytes: usize) -> Result<(), String> {
        in_range(&format!("{what}: slot"), slots, bank.0.len * bank.1)?;
        let table = self.list(bank.0, slots.iter().map(|&s| s as usize / bank.1 + 1).max().unwrap_or(0))?;
        slots.iter().try_for_each(|&s| check_live(what, table[s as usize / bank.1] + (s as usize % bank.1 * slot_bytes) as u64, slot_bytes))
    }

    /// With ELBOW_CHECK set: a list as `uniq_slots` makes it, every slot in the bank and every selection below `n_sel`.
    fn check_uniq(&self, what: &str, bank: (&DevBuf<u64>, usize), uniq: &DevBuf<i32>, n_sel: usize, slot_bytes: usize) -> Result<(), String> {
        if !self.check {
            return Ok(());
        }
        let list = self.list(uniq, uniq.len)?;
        let used: Vec<&[i32]> = list.chunks(5).filter(|e| e[0] != -1).collect();
        let sels: Vec<i32> = used.iter().flat_map(|e| e[1..].iter().copied().take_while(|s| *s >= 0)).collect();
        in_range(&format!("{what}: selection"), &sels, n_sel)?;
        self.check_slots(what, bank, &used.iter().map(|e| e[0]).collect::<Vec<i32>>(), slot_bytes)
    }

    /// The experts at `places` are in live memory, and their selections are below `n_sel`. Returns how many each has.
    fn check_experts(&self, what: &str, e: Experts, places: std::ops::Range<usize>) -> Result<Vec<usize>, String> {
        let (addr, span, sels) = (self.list(e.addr, places.end)?, self.list(e.span, 2 * places.end)?, self.list(e.sels, e.n_sel)?);
        in_range(&format!("{what}: selection"), &sels, e.n_sel)?;
        places
            .map(|i| {
                check_live(what, addr[i], e.end)?;
                let (first, count) = (span[2 * i], span[2 * i + 1]);
                need(first >= 0 && count >= 0 && first as usize + count as usize <= e.n_sel, &format!("{what}: a span outside the selections"))?;
                Ok(count as usize)
            })
            .collect()
    }

    /// A list of `mvq_work` or `mvs_work`, `width` values an entry of at most `most` groups.
    fn check_work(&self, what: &str, e: Experts, work: &[i32], width: usize, most: i32) -> Result<(), String> {
        let places: Vec<i32> = work.chunks(width).map(|w| w[0]).collect();
        in_range(&format!("{what}: expert"), &places, e.addr.len.min(e.span.len / 2))?;
        let counts = self.check_experts(what, e, 0..places.iter().max().map_or(0, |p| *p as usize + 1))?;
        let fits = |w: &[i32]| w[1] >= 0 && w[1] < w[2] && w[2] - w[1] <= most && w[2] as usize <= counts[w[0] as usize].div_ceil(16);
        need(work.chunks(width).all(fits), &format!("{what}: a group outside its expert"))
    }

    /// Copies of `chunk` bytes from `off[i]` * 16 bytes into `src` to `dst[i]` stay in both.
    fn check_copies(&self, what: &str, src: &Pinned, off: &[u64], dst: &[u64], chunk: usize) -> Result<(), String> {
        need(off.iter().all(|&o| o as usize <= (src.len - chunk) / 16), &format!("{what}: a chunk outside the page-locked memory"))?;
        dst.iter().try_for_each(|&d| check_live(what, d, chunk))
    }

    /// Launch on the default stream with a 1-D grid. The runtime copies the arguments before it returns.
    ///
    /// # Safety
    /// - The arguments mean what the kernel takes them for: their number and types are checked, two of the same
    ///   type in the wrong order are not seen.
    /// - With these values, `grid` and `block` the kernel stays inside the buffers it is given.
    ///
    /// The callers, all in this file, check the second by the sizes of the buffers; what sizes do not show is
    /// listed at the top of the file.
    unsafe fn launch(&self, k: &Kernel, grid: u32, block: u32, args: &[Arg]) -> Result<(), String> {
        self.check_args(k, args)?;
        let mut packed = [ptr::null_mut::<c_void>(); MAX_ARGS];
        for (p, a) in packed.iter_mut().zip(args) {
            *p = &a.value as *const u64 as *mut c_void;
        }
        self.launches.set(self.launches.get() + 1);
        let (stream, args, null) = (self.stream.get(), packed.as_mut_ptr(), ptr::null_mut());
        let in_order = || {
            // SAFETY: the caller answers for the arguments, and the stream is the default one or one that is live.
            let err = unsafe { hipModuleLaunchKernel(k.func, grid, 1, 1, block, 1, 1, 0, stream, args, ptr::null_mut()) };
            check("hipModuleLaunchKernel", err)
        };
        let Some(profile) = &self.profile else {
            if self.any_order.get() {
                let threads = grid.checked_mul(block).ok_or("launch: grid too large")?;
                return self.timed(0, || {
                    // SAFETY: as above; this call takes the grid in threads.
                    let err = unsafe {
                        hipExtModuleLaunchKernel(k.func, threads, 1, 1, block, 1, 1, 0, stream, args, ptr::null_mut(), null, null, HIP_EXT_ANY_ORDER_LAUNCH)
                    };
                    check("hipExtModuleLaunchKernel", err)
                });
            }
            return self.timed(0, in_order);
        };
        // waiting after every launch makes the run slower; the split between the kernels is what counts
        self.sync()?;
        let start = std::time::Instant::now();
        in_order()?;
        self.sync()?;
        let spent = start.elapsed().as_secs_f64();
        let mut profile = profile.borrow_mut();
        // ELBOW_PROFILE=grid: a row per kernel and grid size, which tells the call sites of one kernel apart
        if self.by_grid {
            let name = profile.get(&(k.func as usize)).map(|e| e.0.clone()).unwrap_or_default();
            let e = profile.entry(k.func as usize ^ (grid as usize) << 48).or_insert_with(|| (format!("{name} x{grid}"), 0, 0.0));
            e.1 += 1;
            e.2 += spent;
        } else if let Some(e) = profile.get_mut(&(k.func as usize)) {
            e.1 += 1;
            e.2 += spent;
        }
        Ok(())
    }

    /// Starts the profile and the call times over.
    pub fn reset_profile(&self) {
        self.spent.set(Default::default());
        if let Some(p) = &self.profile {
            p.borrow_mut().values_mut().for_each(|r| (r.1, r.2) = (0, 0.0));
        }
    }

    /// Prints the profile, if one was taken: per kernel the launches and milliseconds per `per` (tokens, say).
    pub fn print_profile(&self, per: f64) {
        let Some(profile) = &self.profile else { return };
        let mut rows: Vec<(String, u64, f64)> = profile.borrow().values().filter(|r| r.1 > 0).cloned().collect();
        rows.sort_by(|a, b| b.2.total_cmp(&a.2));
        let total: f64 = rows.iter().map(|r| r.2).sum();
        println!("kernel                       launches      ms   share   microseconds each");
        for (name, n, t) in &rows {
            println!("{name:<28} {:>8.1} {:>7.2} {:>6.1}% {:>8.1}", *n as f64 / per, 1e3 * t / per, 100.0 * t / total, 1e6 * t / *n as f64);
        }
        println!("{:<28} {:>8.1} {:>7.2}", "all", rows.iter().map(|r| r.1).sum::<u64>() as f64 / per, 1e3 * total / per);
    }

    /// elb_selftest_scale(const float * x, float * y, float a, unsigned n)
    pub fn selftest_scale(&self, k: &Kernel, x: &DevBuf<f32>, y: &DevBuf<f32>, a: f32) -> Result<(), String> {
        need(x.len == y.len, "selftest_scale: length mismatch")?;
        let n = x.len as u32;
        // SAFETY: the parameters of elb_selftest_scale in order, sizes checked above.
        unsafe { self.launch(k, n.div_ceil(256), 256, &args![x.arg(), y.arg(), a, n]) }
    }

    /// elb_embd_q8_0 or elb_embd_q6_k(const uint8_t * W, int token, int n_embd, int hc, float * out), `k` the kernel for `fmt`
    pub fn embd(&self, k: &Kernel, w: &DevBuf<u8>, fmt: Format, token: u32, n_embd: usize, hc: usize, out: &DevBuf<f32>) -> Result<(), String> {
        need(n_embd > 0 && n_embd.is_multiple_of(fmt.block()) && w.len.is_multiple_of(fmt.bytes(n_embd)), "embd: bad table size")?;
        need((token as usize) < w.len / fmt.bytes(n_embd), "embd: token out of range")?;
        need(out.len == n_embd * hc, "embd: bad output size")?;
        let (token, n, hc) = (token as i32, n_embd as i32, hc as i32);
        // SAFETY: the parameters of elb_embd_q8_0 and elb_embd_q6_k in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![w.arg(), token, n, hc, out.arg()]) }
    }

    /// elb_embd_n_q8_0 or elb_embd_n_q6_k: the embedding of each of the first `n_tok` tokens of `tokens`, once per
    /// stream, into `out`: [n_tok][hc][n_embd]. The caller has checked the ids.
    pub fn embd_n(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        fmt: Format,
        tokens: &DevBuf<i32>,
        n_tok: usize,
        n_embd: usize,
        hc: usize,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n_embd > 0 && n_embd.is_multiple_of(fmt.block()) && w.len.is_multiple_of(fmt.bytes(n_embd)), "embd_n: bad table size")?;
        need(n_tok >= 1 && tokens.len >= n_tok && out.len == n_tok * n_embd * hc, "embd_n: bad sizes")?;
        let (nt, n, hc) = (n_tok as i32, n_embd as i32, hc as i32);
        self.check_range("embd_n: token", tokens, n_tok, w.len / fmt.bytes(n_embd))?;
        // SAFETY: the parameters of elb_embd_n_q8_0 and elb_embd_n_q6_k in order, sizes checked above; the token ids are the caller's part.
        unsafe { self.launch(k, ((n_tok * n_embd) as u32).div_ceil(256), 256, &args![w.arg(), tokens.arg(), nt, n, hc, out.arg()]) }
    }

    /// elb_embd_rows(const float * rows, int n_tok, int n_embd, int hc, float * out)
    pub fn embd_rows(&self, k: &Kernel, rows: &DevBuf<f32>, n_embd: usize, hc: usize, out: &DevBuf<f32>) -> Result<(), String> {
        need(n_embd > 0 && rows.len.is_multiple_of(n_embd) && rows.len > 0 && out.len == rows.len * hc, "embd_rows: bad sizes")?;
        let (nt, n, h) = ((rows.len / n_embd) as i32, n_embd as i32, hc as i32);
        // SAFETY: the parameters of elb_embd_rows in order, sizes checked above.
        unsafe { self.launch(k, (rows.len as u32).div_ceil(256), 256, &args![rows.arg(), nt, n, h, out.arg()]) }
    }

    /// elb_hc_norm(const float * res, const float * gain, int n_embd, float eps, float * xn)
    /// `q`: the output also quantized for a Q8_0 product.
    pub fn hc_norm(
        &self,
        k: &Kernel,
        res: &DevBuf<f32>,
        gain: &DevBuf<f32>,
        n_embd: usize,
        eps: f32,
        xn: &DevBuf<f32>,
        q: Option<(&DevBuf<i8>, &DevBuf<f32>)>,
    ) -> Result<(), String> {
        need(gain.len.is_multiple_of(n_embd) && gain.len > 0 && res.len.is_multiple_of(gain.len) && xn.len == res.len, "hc_norm: size mismatch")?;
        if let Some((q, dq)) = q {
            need(n_embd.is_multiple_of(256) && q.len >= res.len && dq.len >= res.len / 32, "hc_norm: quantized output too small")?;
        }
        let (qp, dp) = q.map_or((NULL, NULL), |(q, d)| (q.arg(), d.arg()));
        let (n, gs) = (n_embd as i32, (gain.len / n_embd) as i32);
        // SAFETY: the parameters of elb_hc_norm in order, sizes checked above.
        unsafe { self.launch(k, (res.len / n_embd) as u32, 256, &args![res.arg(), gain.arg(), n, eps, xn.arg(), gs, qp, dp]) }
    }

    /// elb_hc_combine_norm: `hc_combine` of a layer's output into `res`, then `hc_norm` of `res` into `xn` and (q, dq).
    pub fn hc_combine_norm(
        &self,
        k: &Kernel,
        res: &DevBuf<f32>,
        out: &LayerOut,
        inject: &DevBuf<f32>,
        n_embd: usize,
        hc: usize,
        stride: usize,
        gain: &DevBuf<f32>,
        eps: f32,
        xn: &DevBuf<f32>,
        q: &DevBuf<i8>,
        dq: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_tok = out.n_tok(n_embd)?;
        need(n_tok >= 1 && res.len == n_tok * n_embd * hc && inject.len >= (n_tok - 1) * stride + hc, "hc_combine_norm: size mismatch")?;
        need(gain.len.is_multiple_of(n_embd) && gain.len > 0 && res.len.is_multiple_of(gain.len) && xn.len == res.len, "hc_combine_norm: gain size mismatch")?;
        need(
            n_embd.is_multiple_of(1024) && n_embd <= 4096 && q.len >= res.len && dq.len >= res.len / 32,
            "hc_combine_norm: bad width or quantized output too small",
        )?;
        let (n, h, st, gs) = (n_embd as i32, hc as i32, stride as i32, (gain.len / n_embd) as i32);
        let null = NULL;
        let (bo, down, weights, shexp, gate, top) = match out {
            LayerOut::Sum(o) => (o.arg(), null, null, null, null, 0i32),
            LayerOut::Ffn { down, weights, shexp, shared_gate, top } => (null, down.arg(), weights.arg(), shexp.arg(), shared_gate.arg(), *top as i32),
        };
        // SAFETY: the parameters of elb_hc_combine_norm in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (res.len / n_embd) as u32,
                1024,
                &args![res.arg(), bo, down, weights, shexp, gate, top, inject.arg(), st, h, gain.arg(), n, eps, xn.arg(), gs, q.arg(), dq.arg()],
            )
        }
    }

    /// elb_quant_q8_0(const float * x, int n_blk, int8_t * q, float * d)
    /// Quantizes the first `n` values of `x`.
    pub fn quant_q8_0(&self, k: &Kernel, x: &DevBuf<f32>, n: usize, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        need(n.is_multiple_of(32) && n <= x.len && n <= q.len && n / 32 <= d.len, "quant_q8_0: size mismatch")?;
        let n_blk = (n / 32) as i32;
        // SAFETY: the parameters of elb_quant_q8_0 in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![x.arg(), n_blk, q.arg(), d.arg()]) }
    }

    /// elb_mv_q8_0(const uint8_t * W, const int8_t * xq, const float * xd, float * y, int n_in, int n_out, float scale,
    ///             int silu_rows, int n_tok, int x_stride, int y_stride)
    pub fn mv_q8_0_n(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        self.mv_q8_0_q(k, w, n_in, n_out, xq, xd, y, scale, silu_rows, n_tok, x_stride, y_stride, None)
    }

    /// elb_mv_q8_0_rows: y[i] = W[rows[i], :] . x for the first `n_rows` of `rows`; W has `n_out` rows.
    pub fn mv_q8_0_rows(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        rows: &DevBuf<i32>,
        n_rows: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n_in.is_multiple_of(32) && w.len == n_out * (n_in / 32 * 34), "mv_q8_0_rows: weight size mismatch")?;
        need(n_rows >= 1 && n_rows <= rows.len && xq.len >= n_in && xd.len >= n_in / 32 && y.len >= n_rows, "mv_q8_0_rows: size mismatch")?;
        let (nr, ni) = (n_rows as i32, n_in as i32);
        self.check_range("mv_q8_0_rows: row", rows, n_rows, n_out)?;
        // SAFETY: the parameters of elb_mv_q8_0_rows in order, sizes checked above; the row numbers are the caller's part.
        unsafe { self.launch(k, (n_rows as u32).div_ceil(32), 1024, &args![w.arg(), rows.arg(), nr, xq.arg(), xd.arg(), y.arg(), ni]) }
    }

    /// `mv_q8_0_n` that also writes the complete blocks of 32 rows of y quantized for a Q8_0 product, to `yq`.
    pub fn mv_q8_0_q(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
        yq: Option<(&DevBuf<i8>, &DevBuf<f32>)>,
    ) -> Result<(), String> {
        need(n_in.is_multiple_of(32) && w.len == n_out * (n_in / 32 * 34), "mv_q8_0: weight size mismatch")?;
        need(n_tok >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in && y_stride >= n_out, "mv_q8_0: bad strides")?;
        let last = n_tok - 1;
        need(xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32 && y.len >= last * y_stride + n_out, "mv_q8_0: vector size mismatch")?;
        let (n_in, n_out_i, silu) = (n_in as i32, n_out as i32, silu_rows as i32);
        let (nt, xs, ys) = (n_tok as i32, x_stride as i32, y_stride as i32);
        if let Some((q, d)) = yq {
            need(y_stride.is_multiple_of(32) && q.len >= n_tok * y_stride && d.len >= n_tok * y_stride / 32, "mv_q8_0: quantized output too small")?;
        }
        let (yq_p, yd_p) = yq.map_or((NULL, NULL), |(q, d)| (q.arg(), d.arg()));
        let grid = (n_tok.div_ceil(4) * n_out.div_ceil(32)) as u32;
        // SAFETY: the parameters of elb_mv_q8_0 in order, sizes checked above.
        unsafe { self.launch(k, grid, 1024, &args![w.arg(), xq.arg(), xd.arg(), y.arg(), n_in, n_out_i, scale, silu, nt, xs, ys, yq_p, yd_p]) }
    }

    /// y[t][r] = scale * (W[r, :] . x[t]) for `n_tok` tokens, rows below `silu_rows` with SiLU after the scale. `w`
    /// is from `regroup` and has `n_out` rows; x is as `quant_q8_0` writes it. The same bits for any number
    /// of tokens.
    pub fn mvg_q8_0(
        &self,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        need(y_stride >= n_out && n_tok >= 1 && y.len >= (n_tok - 1) * y_stride + n_out, "mvg_q8_0: output too small")?;
        self.mvg_launch(false, w, n_in, n_out, xq, xd, y, scale, silu_rows, n_tok, x_stride, y_stride)
    }

    /// `mvg_q8_0` with scale 1 for two or three matrices of one x that lie end to end in `w`: `parts` has each
    /// one's output, rows and output stride. At most 16 tokens go in one launch if every matrix but the last has
    /// its rows in 16s; ELBOW_NO_MERGE: a launch each. The same bits.
    pub fn mvg_q8_0_parts(
        &self,
        w: &DevBuf<u8>,
        n_in: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        parts: &[(&DevBuf<f32>, usize, usize)],
        n_tok: usize,
        x_stride: usize,
    ) -> Result<(), String> {
        need((2..=3).contains(&parts.len()), "mvg_q8_0_parts: two or three matrices")?;
        let blocks = |rows: usize| rows.div_ceil(16) * (n_in / 32);
        let bytes = regrouped(w.len, parts.iter().map(|p| blocks(p.1)).sum())?;
        let rec = |rows: usize| blocks(rows) * bytes;
        let merged = n_tok <= 16 && !self.merge_off && parts[..parts.len() - 1].iter().all(|p| p.1 % 16 == 0);
        if !merged {
            let mut at = 0;
            for &(y, rows, stride) in parts {
                self.mvg_q8_0(&w.slice(at, rec(rows)), n_in, rows, xq, xd, y, 1.0, 0, n_tok, x_stride, stride)?;
                at += rec(rows);
            }
            return Ok(());
        }
        let n_out: usize = parts.iter().map(|p| p.1).sum();
        need(n_in.is_multiple_of(32 * Q8G_SEG) && n_in <= 1024 * Q8G_SEG && w.len == rec(n_out), "mvg_q8_0_parts: weight size mismatch")?;
        need(n_tok >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in, "mvg_q8_0_parts: bad stride")?;
        let last = n_tok - 1;
        need(xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32, "mvg_q8_0_parts: vector size mismatch")?;
        need(parts.iter().all(|&(y, rows, stride)| stride >= rows && y.len >= last * stride + rows), "mvg_q8_0_parts: output too small")?;
        let (r1, r2) = (parts[0].1, if parts.len() == 3 { parts[0].1 + parts[1].1 } else { n_out });
        // with two matrices no row is past r2: there is no third output
        let (y2, stride2) = parts.get(2).map_or((NULL, 0), |p| (p.0.arg(), p.2));
        let held = self.mvg_held(bytes)?;
        let k = &held.as_ref().expect("`mvg_held` fills it").parts;
        let a = args![
            w.arg(),
            xq.arg(),
            xd.arg(),
            parts[0].0.arg(),
            parts[1].0.arg(),
            y2,
            n_in as i32,
            r1 as i32,
            r2 as i32,
            n_out as i32,
            n_tok as i32,
            x_stride as i32,
            parts[0].2 as i32,
            parts[1].2 as i32,
            stride2 as i32
        ];
        // SAFETY: the parameters of elb_mvgsp_q8_0 and elb_mvgsp_q6_k in order, sizes checked above.
        unsafe { self.launch(k, n_out.div_ceil(16) as u32, (n_in / Q8G_SEG) as u32, &a) }
    }

    /// out[t] = silu(Wg . x[t]) * (Wu . x[t]) for `n_tok` tokens: [n_tok][n_ff]. `w` is from `regroup_glu`.
    pub fn mvg_glu_q8_0(
        &self,
        w: &DevBuf<u8>,
        n_in: usize,
        n_ff: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        out: &DevBuf<f32>,
        n_tok: usize,
        x_stride: usize,
    ) -> Result<(), String> {
        need(n_ff.is_multiple_of(8) && out.len >= n_tok * n_ff, "mvg_glu_q8_0: output too small")?;
        self.mvg_launch(true, w, n_in, 2 * n_ff, xq, xd, out, 1.0, 0, n_tok, x_stride, n_ff)
    }

    /// The kernels for records of `bytes`, see `regrouped`.
    fn mvg_held(&self, bytes: usize) -> Result<std::cell::RefMut<'_, Option<Mvg>>, String> {
        let q6 = bytes == Q6G_REC;
        let mut held = self.mvg[q6 as usize].borrow_mut();
        if held.is_none() {
            let fmt = if q6 { "q6_k" } else { "q8_0" };
            let three = |tag: &str| -> Result<[Kernel; 3], String> {
                Ok([
                    self.kernel(&format!("elb_mvg1{tag}_{fmt}"))?,
                    self.kernel(&format!("elb_mvg2{tag}_{fmt}"))?,
                    self.kernel(&format!("elb_mvgs{tag}_{fmt}"))?,
                ])
            };
            *held = Some(Mvg { plain: three("")?, glu: three("_glu")?, parts: self.kernel(&format!("elb_mvgsp_{fmt}"))? });
        }
        Ok(held)
    }

    fn mvg_launch(
        &self,
        glu: bool,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        let (n_blk, n_rg) = (n_in / 32, n_out.div_ceil(16));
        need(n_in.is_multiple_of(32 * Q8G_SEG) && n_in <= 1024 * Q8G_SEG, "mvg_q8_0: bad row length")?;
        let bytes = regrouped(w.len, n_rg * n_blk)?;
        need(n_tok >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in, "mvg_q8_0: bad stride")?;
        let last = n_tok - 1;
        need(xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32, "mvg_q8_0: vector size mismatch")?;
        let held = self.mvg_held(bytes)?;
        let k = held.as_ref().expect("`mvg_held` fills it");
        let k = if glu { &k.glu } else { &k.plain };
        let (ni, no, silu, nt, xs, ys) = (n_in as i32, n_out as i32, silu_rows as i32, n_tok as i32, x_stride as i32, y_stride as i32);
        let a = args![w.arg(), xq.arg(), xd.arg(), y.arg(), ni, no, scale, silu, nt, xs, ys];
        if n_tok <= 16 {
            // SAFETY: the parameters of elb_mvgs*_q8_0 and elb_mvgs*_q6_k in order, sizes checked above.
            return unsafe { self.launch(&k[2], n_rg as u32, (n_in / Q8G_SEG) as u32, &a) };
        }
        // two groups of tokens a wave where that leaves the device 32 blocks (timed on gfx1201)
        let (groups, row_blocks) = (n_tok.div_ceil(16), n_rg.div_ceil(32));
        let ng = if groups.div_ceil(2) * row_blocks >= 32 { 2 } else { 1 };
        // SAFETY: the parameters of elb_mvg1* and elb_mvg2* for both formats in order, sizes checked above.
        unsafe { self.launch(&k[ng - 1], (groups.div_ceil(ng) * row_blocks) as u32, 1024, &a) }
    }

    /// Gives back the scratch the BF16 products grew to; the next product makes its own. Waits for the device.
    pub fn trim_float_scratch(&self) -> Result<(), String> {
        self.sync()?;
        if let Some(fl) = self.fl.borrow_mut().as_mut() {
            fl.xb = self.alloc(16)?;
        }
        Ok(())
    }

    fn fl_held(&self) -> Result<std::cell::RefMut<'_, Option<Fl>>, String> {
        let mut held = self.fl.borrow_mut();
        if held.is_none() {
            *held = Some(Fl {
                mvt48_f32: self.kernel("elb_mvt48_f32")?,
                to_bf16: self.kernel("elb_to_bf16")?,
                mvm1_bf16: self.kernel("elb_mvm1_bf16")?,
                mvm4_bf16: self.kernel("elb_mvm4_bf16")?,
                xb: self.alloc(16)?,
            });
        }
        Ok(held)
    }

    fn mvt_held(&self) -> Result<std::cell::RefMut<'_, Option<Mvt>>, String> {
        let mut held = self.mvt.borrow_mut();
        if held.is_none() {
            *held = Some(Mvt {
                kernels: MVT_KINDS.iter().map(|(nbv, m)| self.kernel(&format!("elb_mvt{nbv}m{m}_q8_0"))).collect::<Result<_, _>>()?,
                xd_t: self.kernel("elb_xd_t")?,
                xdt: self.alloc(129 * MVT_RUN)?,
                part: self.alloc(MVT_PART)?,
            });
        }
        Ok(held)
    }

    /// The product of `mvw_q8_0_wide` with elb_mvt*_q8_0, the same bits: `kind` is from `mvt_kind`. The tokens go in
    /// runs that `part` has room for; each run first gets its scales as elb_xd_t writes them.
    pub fn mvt_q8_0(
        &self,
        kind: usize,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), String> {
        let (nbv, m) = MVT_KINDS[kind];
        let n_blk = n_in / 32;
        need(n_in.is_multiple_of(32) && n_out.is_multiple_of(16) && w.len == n_out * n_blk * 34, "mvt_q8_0: weight size mismatch")?;
        need(
            n_blk.is_power_of_two() && n_blk >= nbv * m && (nbv == 1 || n_blk == 32 * nbv) && n_blk <= 32 * nbv,
            "mvt_q8_0: not the kind for this row length",
        )?;
        need(n_tok >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in && y_stride >= n_out, "mvt_q8_0: bad strides")?;
        let last = n_tok - 1;
        need(
            xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32 && y.len >= last * y_stride + n_out,
            "mvt_q8_0: vector size mismatch",
        )?;
        let levels = (n_blk / nbv / m).trailing_zeros() as usize;
        let run = if levels == 0 { MVT_RUN } else { (MVT_PART / (levels * n_out) / 16 * 16).min(MVT_RUN) };
        need(run >= 16 && n_blk * MVT_RUN + 16 <= 129 * MVT_RUN, "mvt_q8_0: the product is too large")?;
        let held = self.mvt_held()?;
        let s = held.as_ref().expect("`mvt_held` fills it");
        let (ni, no, silu, xs, ys) = (n_in as i32, n_out as i32, silu_rows as i32, x_stride as i32, y_stride as i32);
        let row_blocks = n_out.div_ceil(512);
        let mut t0 = 0;
        while t0 < n_tok {
            let nt = run.min(n_tok - t0);
            let groups = nt.div_ceil(16);
            // as many groups a wave as leave the device 32 blocks, 8 at most
            let mut chunk = 8;
            while chunk > 1 && row_blocks * groups.div_ceil(chunk) < 32 {
                chunk /= 2;
            }
            let (xq0, xd0, y0) = (xq.slice(t0 * x_stride, n_in), xd.slice(t0 * x_stride / 32, n_blk), y.slice(t0 * y_stride, n_out));
            let (nti, nb, st, ch) = (nt as i32, n_blk as i32, (x_stride / 32) as i32, chunk as i32);
            // SAFETY: the parameters of elb_xd_t and elb_mvt*_q8_0 in order, sizes checked above.
            unsafe {
                self.launch(&s.xd_t, (n_blk * nt).div_ceil(256) as u32, 256, &args![xd0.arg(), st, nb, nti, s.xdt.arg()])?;
                let grid = (row_blocks * groups.div_ceil(chunk)) as u32;
                self.launch(
                    &s.kernels[kind],
                    grid,
                    1024,
                    &args![w.arg(), xq0.arg(), s.xdt.arg(), y0.arg(), s.part.arg(), ni, no, scale, silu, nti, xs, ys, ch],
                )?;
            }
            t0 += nt;
        }
        Ok(())
    }

    /// elb_mvw*_q8_0: `mv_q8_0_n` with a row read once per `chunk` tokens and a token's values once per `rows`
    /// rows. `k` is the kernel for this `n_in` and `rows`, see `mvw_name`.
    pub fn mvw_q8_0_wide(
        &self,
        k: &Kernel,
        w: &DevBuf<u8>,
        n_in: usize,
        n_out: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        y: &DevBuf<f32>,
        scale: f32,
        silu_rows: usize,
        n_tok: usize,
        x_stride: usize,
        y_stride: usize,
        chunk: usize,
        rows: usize,
    ) -> Result<(), String> {
        need(n_in.is_multiple_of(32) && n_in <= 8192 && w.len == n_out * (n_in / 32 * 34), "mvw_q8_0: weight size mismatch")?;
        need(n_tok >= 1 && chunk >= 1 && x_stride.is_multiple_of(32) && x_stride >= n_in && y_stride >= n_out, "mvw_q8_0: bad strides")?;
        let last = n_tok - 1;
        need(
            xq.len >= last * x_stride + n_in && xd.len >= (last * x_stride + n_in) / 32 && y.len >= last * y_stride + n_out,
            "mvw_q8_0: vector size mismatch",
        )?;
        let (n_in, n_out_i, silu) = (n_in as i32, n_out as i32, silu_rows as i32);
        let (nt, xs, ys, ch) = (n_tok as i32, x_stride as i32, y_stride as i32, chunk as i32);
        let grid = (n_tok.div_ceil(chunk) * n_out.div_ceil(32 * rows)) as u32;
        // SAFETY: the parameters of elb_mvw*_q8_0 in order, sizes checked above.
        unsafe { self.launch(k, grid, 1024, &args![w.arg(), xq.arg(), xd.arg(), y.arg(), n_in, n_out_i, scale, silu, nt, xs, ys, ch]) }
    }

    /// elb_hc_mixed(const float * xn, const float * gate, int n_embd, int hc, float * mixed, int n_tok)
    /// `mixed` also quantized for a Q8_0 product (q0, d0) and for a Q6_K product (qk, dk).
    pub fn hc_mixed(
        &self,
        k: &Kernel,
        xn: &DevBuf<f32>,
        gate: &DevBuf<f32>,
        n_embd: usize,
        hc: usize,
        mixed: &DevBuf<f32>,
        q0: &DevBuf<i8>,
        d0: &DevBuf<f32>,
        qk: &DevBuf<i8>,
        dk: &DevBuf<f32>,
    ) -> Result<(), String> {
        let len = mixed.len;
        need(len.is_multiple_of(n_embd) && len.is_multiple_of(256) && len > 0 && xn.len == len * hc && gate.len == xn.len, "hc_mixed: size mismatch")?;
        need(q0.len >= len && d0.len >= len / 32 && qk.len >= len && dk.len >= len / 256, "hc_mixed: quantized output too small")?;
        let (n, hc, nt) = (n_embd as i32, hc as i32, (len / n_embd) as i32);
        // SAFETY: the parameters of elb_hc_mixed in order, sizes checked above.
        unsafe { self.launch(k, (len / 256) as u32, 256, &args![xn.arg(), gate.arg(), n, hc, mixed.arg(), nt, q0.arg(), d0.arg(), qk.arg(), dk.arg()]) }
    }

    /// elb_hc_combine(float * res, const float * block_out, const float * inject, int n_embd, int hc, int n_tok, int inject_stride)
    /// `inject` starts at the first token's weights; the next token's are `stride` values on.
    pub fn hc_combine(
        &self,
        k: &Kernel,
        res: &DevBuf<f32>,
        block_out: &DevBuf<f32>,
        inject: &DevBuf<f32>,
        n_embd: usize,
        hc: usize,
        stride: usize,
    ) -> Result<(), String> {
        let n_tok = block_out.len / n_embd;
        need(
            n_tok >= 1 && block_out.len == n_tok * n_embd && res.len == block_out.len * hc && inject.len >= (n_tok - 1) * stride + hc,
            "hc_combine: size mismatch",
        )?;
        let (n, hc, nt, st) = (n_embd as i32, hc as i32, n_tok as i32, stride as i32);
        // SAFETY: the parameters of elb_hc_combine in order, sizes checked above.
        unsafe { self.launch(k, (res.len as u32).div_ceil(256), 256, &args![res.arg(), block_out.arg(), inject.arg(), n, hc, nt, st]) }
    }
}

/// A layer's output for the streams: the values, or the parts of an expert layer that `elb_ffn_sum` adds up.
pub enum LayerOut {
    Sum(DevBuf<f32>),
    Ffn { down: DevBuf<f32>, weights: DevBuf<f32>, shexp: DevBuf<f32>, shared_gate: DevBuf<f32>, top: usize },
}

impl LayerOut {
    /// The number of tokens, after a check of the sizes.
    fn n_tok(&self, n_embd: usize) -> Result<usize, String> {
        match self {
            LayerOut::Sum(o) => {
                need(o.len % n_embd == 0, "layer output: size mismatch")?;
                Ok(o.len / n_embd)
            }
            LayerOut::Ffn { down, weights, shexp, shared_gate, top } => {
                let t = shared_gate.len;
                need(*top >= 1 && weights.len == t * top && shexp.len == t * n_embd && down.len == t * top * n_embd, "layer output: size mismatch")?;
                Ok(t)
            }
        }
    }
}

impl Gpu {
    /// The four output pointers of a launch that writes the next `t` states of a ring; the unused ones are null.
    fn ring_outs<T: Plain + Default>(ring: &Ring<T>, t: usize) -> [Arg; 4] {
        std::array::from_fn(|i| if i < t { ring.ahead(i + 1).arg() } else { NULL })
    }

    /// elb_gdn_conv_l2: convolution and unit length of q and k for `t` tokens. x is `t` rows of `x_stride`, out is
    /// [t][channels]; the ring gets the history after each token, the caller advances it.
    pub fn gdn_conv_l2(
        &self,
        k: &Kernel,
        hist: &Ring<f32>,
        x: &DevBuf<f32>,
        x_stride: usize,
        taps_w: &DevBuf<f32>,
        taps: usize,
        d: usize,
        n_l2: usize,
        eps: f32,
        t: usize,
        out: &DevBuf<f32>,
        pre: Option<&DevBuf<f32>>,
    ) -> Result<(), String> {
        need((1..=T_MAX).contains(&t) && taps >= 2 && d.is_multiple_of(32) && d > 0, "gdn_conv_l2: bad sizes")?;
        let channels = taps_w.len / taps;
        need(
            channels.is_multiple_of(d) && taps_w.len == channels * taps && hist.cur().len == channels * (taps - 1) && n_l2 <= channels / d,
            "gdn_conv_l2: size mismatch",
        )?;
        need(
            x_stride >= channels && x.len >= (t - 1) * x_stride + channels && out.len >= t * channels && pre.is_none_or(|p| p.len >= t * channels),
            "gdn_conv_l2: buffer too small",
        )?;
        let ho = Self::ring_outs(hist, t);
        let pre = pre.map_or(NULL, |p| p.arg());
        let (xs, c, tp, da, nl, nt) = (x_stride as i32, channels as i32, taps as i32, d as i32, n_l2 as i32, t as i32);
        // SAFETY: the parameters of elb_gdn_conv_l2 in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (channels / d) as u32,
                d.min(256) as u32,
                &args![hist.cur().arg(), ho[0], ho[1], ho[2], ho[3], x.arg(), xs, taps_w.arg(), c, tp, da, nl, eps, nt, out.arg(), pre],
            )
        }
    }

    /// elb_gdn_conv_l2_w: `gdn_conv_l2` for any number of tokens; `hist_out` gets the history after the last one.
    pub fn gdn_conv_l2_w(
        &self,
        k: &Kernel,
        hist: &DevBuf<f32>,
        hist_out: &DevBuf<f32>,
        x: &DevBuf<f32>,
        x_stride: usize,
        taps_w: &DevBuf<f32>,
        taps: usize,
        d: usize,
        n_l2: usize,
        eps: f32,
        t: usize,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(t >= 1 && taps >= 2 && d.is_multiple_of(32) && d > 0, "gdn_conv_l2_w: bad sizes")?;
        let channels = taps_w.len / taps;
        need(
            channels.is_multiple_of(d)
                && taps_w.len == channels * taps
                && hist.len == channels * (taps - 1)
                && hist_out.len == hist.len
                && n_l2 <= channels / d,
            "gdn_conv_l2_w: size mismatch",
        )?;
        need(x_stride >= channels && x.len >= (t - 1) * x_stride + channels && out.len >= t * channels, "gdn_conv_l2_w: buffer too small")?;
        let (xs, c, tp, da, nl, nt) = (x_stride as i32, channels as i32, taps as i32, d as i32, n_l2 as i32, t as i32);
        // SAFETY: the parameters of elb_gdn_conv_l2_w in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (t * channels / d) as u32,
                d.min(256) as u32,
                &args![hist.arg(), hist_out.arg(), x.arg(), xs, taps_w.arg(), c, tp, da, nl, eps, nt, out.arg()],
            )
        }
    }

    /// True when the delta-net steps run with 4 state rows a wave (elb_gdn_steps_c and elb_gdn_steps_cw):
    /// another order of sums than the kernels of before, the same for a step and a read. ELBOW_GDN_OLD keeps those.
    fn gdn_rows4(&self, d: usize, vh: usize) -> bool {
        !self.gdn_old && d.is_multiple_of(8) && d <= 128 && (vh * d).is_multiple_of(4)
    }

    /// elb_gdn_steps_w: `gdn_steps` for any number of tokens; `s_out` gets the state after the last one.
    /// `k` is elb_gdn_steps_w, elb_gdn_gates, elb_gdn_steps_w2 and elb_gdn_steps_cw; the last two take the gates
    /// worked out once per token and head in `gates`, [t][2 * v_heads]. ELBOW_GDN_SLOW keeps the first.
    pub fn gdn_steps_w(
        &self,
        k: [&Kernel; 4],
        gates: &DevBuf<f32>,
        s: &DevBuf<f32>,
        s_out: &DevBuf<f32>,
        qkv: &DevBuf<f32>,
        ba: &DevBuf<f32>,
        dt_bias: &DevBuf<f32>,
        a: &DevBuf<f32>,
        d: usize,
        k_heads: usize,
        t: usize,
        attn: &DevBuf<f32>,
    ) -> Result<(), String> {
        let vh = a.len;
        let channels = (2 * k_heads + vh) * d;
        need(
            t >= 1 && d.is_multiple_of(32) && d > 0 && d <= 256 && k_heads > 0 && dt_bias.len == vh && s.len == vh * d * d && s_out.len == s.len,
            "gdn_steps_w: size mismatch",
        )?;
        need(qkv.len >= t * channels && ba.len >= t * 2 * vh && attn.len >= t * vh * d, "gdn_steps_w: buffer too small")?;
        let (c, da, kh, vha, nt) = (channels as i32, d as i32, k_heads as i32, vh as i32, t as i32);
        if self.gdn_rows4(d, vh) {
            need(gates.len >= t * 2 * vh, "gdn_steps_w: gates too small")?;
            // SAFETY: the parameters of elb_gdn_gates in order, sizes checked above.
            unsafe { self.launch(k[1], ((t * vh) as u32).div_ceil(256), 256, &args![ba.arg(), dt_bias.arg(), a.arg(), vha, nt, gates.arg()]) }?;
            // SAFETY: the parameters of elb_gdn_steps_cw in order, sizes checked above.
            return unsafe {
                self.launch(k[3], ((vh * d / 4) as u32).div_ceil(8), 256, &args![s.arg(), s_out.arg(), qkv.arg(), c, gates.arg(), da, kh, vha, nt, attn.arg()])
            };
        }
        if !self.gdn_slow && gates.len >= t * 2 * vh {
            // SAFETY: the parameters of elb_gdn_gates in order, sizes checked above.
            unsafe { self.launch(k[1], ((t * vh) as u32).div_ceil(256), 256, &args![ba.arg(), dt_bias.arg(), a.arg(), vha, nt, gates.arg()]) }?;
            // SAFETY: the parameters of elb_gdn_steps_w2 in order, sizes checked above.
            return unsafe {
                self.launch(k[2], ((vh * d / 2) as u32).div_ceil(8), 256, &args![s.arg(), s_out.arg(), qkv.arg(), c, gates.arg(), da, kh, vha, nt, attn.arg()])
            };
        }
        // SAFETY: the parameters of elb_gdn_steps_w in order, sizes checked above.
        unsafe {
            self.launch(
                k[0],
                ((vh * d) as u32).div_ceil(8),
                256,
                &args![s.arg(), s_out.arg(), qkv.arg(), c, ba.arg(), dt_bias.arg(), a.arg(), da, kh, vha, nt, attn.arg()],
            )
        }
    }

    /// elb_gdn_steps: gates and state step for `t` tokens. qkv is [t][channels], ba is [t][2 * v_heads], attn is
    /// [t][v_heads * d]; the ring gets the state after each token, the caller advances it. `k` is elb_gdn_steps
    /// and elb_gdn_steps_c.
    pub fn gdn_steps(
        &self,
        k: [&Kernel; 2],
        s: &Ring<f32>,
        qkv: &DevBuf<f32>,
        ba: &DevBuf<f32>,
        dt_bias: &DevBuf<f32>,
        a: &DevBuf<f32>,
        d: usize,
        k_heads: usize,
        t: usize,
        attn: &DevBuf<f32>,
    ) -> Result<(), String> {
        let vh = a.len;
        let channels = (2 * k_heads + vh) * d;
        need(
            (1..=T_MAX).contains(&t) && d.is_multiple_of(32) && d > 0 && k_heads > 0 && dt_bias.len == vh && s.cur().len == vh * d * d,
            "gdn_steps: size mismatch",
        )?;
        need(qkv.len >= t * channels && ba.len >= t * 2 * vh && attn.len >= t * vh * d, "gdn_steps: buffer too small")?;
        let so = Self::ring_outs(s, t);
        let (c, da, kh, vha, nt) = (channels as i32, d as i32, k_heads as i32, vh as i32, t as i32);
        let (k, rows) = if self.gdn_rows4(d, vh) { (k[1], 4) } else { (k[0], 1) };
        // SAFETY: the parameters of elb_gdn_steps or elb_gdn_steps_c in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                ((vh * d / rows) as u32).div_ceil(8),
                256,
                &args![s.cur().arg(), so[0], so[1], so[2], so[3], qkv.arg(), c, ba.arg(), dt_bias.arg(), a.arg(), da, kh, vha, nt, attn.arg()],
            )
        }
    }

    /// elb_gdn_norm_gate_q: norm and gate of `t` tokens, float and quantized. attn, out and q are [t][inner],
    /// the gate z of a token is at `z_at` in its row of `z_stride` in qkvz.
    pub fn gdn_norm_gate_q(
        &self,
        k: &Kernel,
        attn: &DevBuf<f32>,
        gain: &DevBuf<f32>,
        qkvz: &DevBuf<f32>,
        z_at: usize,
        z_stride: usize,
        inner: usize,
        eps: f32,
        t: usize,
        out: &DevBuf<f32>,
        q: &DevBuf<i8>,
        dq: &DevBuf<f32>,
    ) -> Result<(), String> {
        let d = gain.len;
        need(t >= 1 && d.is_multiple_of(32) && d > 0 && inner.is_multiple_of(d) && z_at + inner <= z_stride, "gdn_norm_gate_q: bad sizes")?;
        need(
            attn.len >= t * inner && out.len >= t * inner && q.len >= t * inner && dq.len >= t * inner / 32 && qkvz.len >= t * z_stride,
            "gdn_norm_gate_q: buffer too small",
        )?;
        let z = qkvz.slice(z_at, qkvz.len - z_at).arg();
        let (zs, groups, da) = (z_stride as i32, (inner / d) as i32, d as i32);
        // SAFETY: the parameters of elb_gdn_norm_gate_q in order, sizes checked above.
        unsafe {
            self.launch(k, (t * inner / d) as u32, d.min(256) as u32, &args![attn.arg(), gain.arg(), z, zs, groups, da, eps, out.arg(), q.arg(), dq.arg()])
        }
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
}

impl Gpu {
    /// `mv_f32_n` for two matrices of one x, `k2` is elb_mv2_f32: one launch for fewer than 8 tokens, else and with
    /// ELBOW_NO_MERGE a launch each. The same bits.
    pub fn mv2_f32_n(
        &self,
        k: &Kernel,
        k2: &Kernel,
        w0: &DevBuf<f32>,
        w1: &DevBuf<f32>,
        x: &DevBuf<f32>,
        y0: &DevBuf<f32>,
        y1: &DevBuf<f32>,
        n_tok: usize,
    ) -> Result<(), String> {
        if n_tok >= 8 || self.merge_off || self.fl_slow {
            self.mv_f32_n(k, w0, x, y0, n_tok)?;
            return self.mv_f32_n(k, w1, x, y1, n_tok);
        }
        need(n_tok >= 1 && x.len.is_multiple_of(n_tok) && y0.len.is_multiple_of(n_tok) && y1.len.is_multiple_of(n_tok), "mv2_f32: size mismatch")?;
        let (n_in, r1, r2) = (x.len / n_tok, y0.len / n_tok, y1.len / n_tok);
        need(n_in > 0 && w0.len == n_in * r1 && w1.len == n_in * r2, "mv2_f32: size mismatch")?;
        let grid = (n_tok * (r1 + r2).div_ceil(32)) as u32;
        // SAFETY: the parameters of elb_mv2_f32 in order, sizes checked above.
        unsafe { self.launch(k2, grid, 1024, &args![w0.arg(), w1.arg(), x.arg(), y0.arg(), y1.arg(), n_in as i32, r1 as i32, (r1 + r2) as i32, n_tok as i32]) }
    }

    /// elb_mv_f32(const float * W, const float * x, float * y, int n_in, int n_out, int n_tok)
    /// x is [n_tok][n_in], y is [n_tok][n_out].
    pub fn mv_f32_n(&self, k: &Kernel, w: &DevBuf<f32>, x: &DevBuf<f32>, y: &DevBuf<f32>, n_tok: usize) -> Result<(), String> {
        need(n_tok >= 1 && x.len.is_multiple_of(n_tok) && y.len.is_multiple_of(n_tok), "mv_f32: size mismatch")?;
        let (n_in, n_out) = (x.len / n_tok, y.len / n_tok);
        need(n_in > 0 && w.len == n_in * n_out, "mv_f32: size mismatch")?;
        let (ni, no, nt) = (n_in as i32, n_out as i32, n_tok as i32);
        // the same bits with fewer loads; ELBOW_FLOAT_SLOW keeps the kernels of before for float products
        if !self.fl_slow && n_tok >= 8 && n_out % 4 == 0 {
            let held = self.fl_held()?;
            let grid = (n_tok.div_ceil(8) * n_out.div_ceil(128)) as u32;
            // SAFETY: the parameters of elb_mvt48_f32 in order, sizes checked above.
            return unsafe { self.launch(&held.as_ref().expect("`fl_held` fills it").mvt48_f32, grid, 1024, &args![w.arg(), x.arg(), y.arg(), ni, no, nt]) };
        }
        // SAFETY: the parameters of elb_mv_f32 in order, sizes checked above.
        unsafe { self.launch(k, (n_tok * n_out.div_ceil(32)) as u32, 1024, &args![w.arg(), x.arg(), y.arg(), ni, no, nt]) }
    }

    /// elb_route(const float * logits, int n, int k, int * ids, float * weights)
    /// logits is [t][n], ids and weights are [t][top].
    pub fn route(&self, k: &Kernel, logits: &DevBuf<f32>, n: usize, top: usize, ids: &DevBuf<i32>, weights: &DevBuf<f32>) -> Result<(), String> {
        need(n > 0 && logits.len.is_multiple_of(n) && n.is_multiple_of(32) && n <= 1024 && top <= 64 && top <= n, "route: size mismatch")?;
        let t = logits.len / n;
        need(t >= 1 && ids.len == t * top && weights.len == t * top, "route: size mismatch")?;
        let (ni, ki) = (n as i32, top as i32);
        // SAFETY: the parameters of elb_route in order, sizes checked above.
        unsafe { self.launch(k, t as u32, n as u32, &args![logits.arg(), ni, ki, ids.arg(), weights.arg()]) }
    }
    /// down is [t][top][n], weights [t][top], shared_gate [t], the rest [t][n].
    pub fn ffn_sum(
        &self,
        k: &Kernel,
        down: &DevBuf<f32>,
        weights: &DevBuf<f32>,
        shexp: &DevBuf<f32>,
        shared_gate: &DevBuf<f32>,
        top: usize,
        moe_out: &DevBuf<f32>,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        let t = shared_gate.len;
        need(t >= 1 && top >= 1 && weights.len == t * top && shexp.len.is_multiple_of(t), "ffn_sum: size mismatch")?;
        let n = shexp.len / t;
        need(down.len == t * top * n && moe_out.len == t * n && out.len == t * n, "ffn_sum: size mismatch")?;
        let (ki, ni, ti) = (top as i32, n as i32, t as i32);
        // SAFETY: the parameters of elb_ffn_sum in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                ((t * n) as u32).div_ceil(256),
                256,
                &args![down.arg(), weights.arg(), shexp.arg(), shared_gate.arg(), ki, ni, ti, moe_out.arg(), out.arg()],
            )
        }
    }
    /// elb_quant_q8_k(const float * x, int8_t * q, float * d), over all of `x`
    pub fn quant_q8_k(&self, k: &Kernel, x: &DevBuf<f32>, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        need(x.len.is_multiple_of(256) && q.len == x.len && d.len == x.len / 256, "quant_q8_k: size mismatch")?;
        // SAFETY: the parameters of elb_quant_q8_k in order, sizes checked above.
        unsafe { self.launch(k, (x.len / 256) as u32, 256, &args![x.arg(), q.arg(), d.arg()]) }
    }

    /// elb_mv_q6_k: `uniq` holds 5 values per distinct expert, its slot and the selections that chose it (see
    /// `uniq_slots`); `n_sel` selections in all. One x per selection, or one per token for all its selections.
    /// The caller guarantees that every slot in `uniq` is a slot of `bank` and every selection is below `n_sel`.
    pub fn mv_q6_k(
        &self,
        k: &Kernel,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_uniq = uniq.len / 5;
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(n_in.is_multiple_of(256) && mat_off + n_out * (n_in / 256 * 210) <= slot_bytes && bank.1 > 0, "mv_q6_k: matrix does not fit the slot")?;
        need(uniq.len.is_multiple_of(5) && n_uniq >= 1 && n_uniq <= n_sel, "mv_q6_k: bad list of experts")?;
        need(x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && y.len == n_sel * n_out, "mv_q6_k: vector size mismatch")?;
        let (ps, ni, no, per) = (x_div as i32, n_in as i32, n_out as i32, bank.1 as i32);
        let grid = (n_uniq * n_out.div_ceil(32)) as u32;
        self.check_uniq("mv_q6_k", bank, uniq, n_sel, slot_bytes)?;
        // SAFETY: the parameters of elb_mv_q6_k in order, sizes checked above; what `uniq` lists is the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![bank.0.arg(), per, uniq.arg(), slot_bytes, mat_off, xq.arg(), xd.arg(), ps, ni, no, y.arg()]) }
    }

    /// elb_mv2_q6_k: `mv_q6_k` for the two matrices at the start of a slot, `mat_bytes` each, with the same x.
    pub fn mv2_q6_k(
        &self,
        k: &Kernel,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_bytes: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        ya: &DevBuf<f32>,
        yb: &DevBuf<f32>,
    ) -> Result<(), String> {
        self.mv2_k(k, Format::Q6K, bank, uniq, n_sel, slot_bytes, mat_bytes, xq, xd, n_in, n_out, ya, yb)
    }

    fn mv2_k(
        &self,
        k: &Kernel,
        fmt: Format,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_bytes: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        ya: &DevBuf<f32>,
        yb: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_uniq = uniq.len / 5;
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(
            n_in.is_multiple_of(256) && mat_bytes == n_out * fmt.bytes(n_in) && 2 * mat_bytes <= slot_bytes && bank.1 > 0,
            "mv2_k: matrices do not fit the slot",
        )?;
        need(uniq.len.is_multiple_of(5) && n_uniq >= 1 && n_uniq <= n_sel, "mv2_k: bad list of experts")?;
        need(
            x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && ya.len == n_sel * n_out && yb.len == n_sel * n_out,
            "mv2_k: vector size mismatch",
        )?;
        let (ps, ni, no, per) = (x_div as i32, n_in as i32, n_out as i32, bank.1 as i32);
        let grid = (n_uniq * n_out.div_ceil(32)) as u32;
        self.check_uniq("mv2_k", bank, uniq, n_sel, slot_bytes)?;
        // SAFETY: the parameters of elb_mv2_q6_k, elb_mvqs2_q6_k and elb_mvqs2_q5_k in order, sizes checked above; what `uniq` lists is the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![bank.0.arg(), per, uniq.arg(), slot_bytes, mat_bytes, xq.arg(), xd.arg(), ps, ni, no, ya.arg(), yb.arg()]) }
    }

    /// elb_mvw*_q6_k: the Q6_K matrix `mat_off` bytes into each of the `n_uniq` experts at `addr` (with `yb`, also
    /// the matrix `mat_bytes` after it) times the x of every selection that chose the expert: expert e has
    /// `span[2 * e + 1]` entries of `sels` from `span[2 * e]` on. x and y as in `mv_q6_k`, `n_sel` selections in all.
    /// `k` is the kernel for this `n_in`, `rows` and number of matrices, see `mvw_q6_name`.
    /// The caller guarantees the addresses, the spans and that every selection is below `n_sel`.
    pub fn mvw_q6_k(
        &self,
        k: &Kernel,
        addr: &DevBuf<u64>,
        span: &DevBuf<i32>,
        n_uniq: usize,
        sels: &DevBuf<i32>,
        n_sel: usize,
        mat_off: usize,
        mat_bytes: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        ya: &DevBuf<f32>,
        yb: Option<&DevBuf<f32>>,
        rows: usize,
    ) -> Result<(), String> {
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(n_in.is_multiple_of(256) && n_in <= 2048 && mat_bytes == n_out * (n_in / 256 * 210), "mvw_q6_k: bad matrix size")?;
        need(n_uniq >= 1 && addr.len >= n_uniq && span.len >= 2 * n_uniq && sels.len >= n_sel, "mvw_q6_k: bad lists")?;
        need(
            x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && ya.len == n_sel * n_out && yb.is_none_or(|y| y.len == ya.len),
            "mvw_q6_k: vector size mismatch",
        )?;
        let (ps, ni, no) = (x_div as i32, n_in as i32, n_out as i32);
        let yb = yb.map_or(NULL, |y| y.arg());
        let grid = (n_uniq * n_out.div_ceil(32 * rows)) as u32;
        if self.check {
            let experts = Experts { addr, span, sels, n_sel, end: mat_off + mat_bytes * if yb.value != 0 { 2 } else { 1 } };
            self.check_experts("mvw_q6_k", experts, 0..n_uniq)?;
        }
        // SAFETY: the parameters of elb_mvw*_q6_k in order, sizes checked above; addresses, spans and selections are the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![addr.arg(), span.arg(), sels.arg(), mat_off, mat_bytes, xq.arg(), xd.arg(), ps, ni, no, ya.arg(), yb]) }
    }

    /// True when the Q6_K expert products run in tiles (elb_mvq_q6_k_b3, _b1, elb_mvqs2_q6_k, elb_mvqs_q6_k):
    /// another order of sums than the kernels of before, the same for a step and a read. ELBOW_Q6_OLD keeps those,
    /// but a layer with Q5_K matrices always runs in tiles.
    pub fn q6_tiles(&self, n_embd: usize, n_ff: usize) -> bool {
        !self.q6_old && n_embd == 2048 && n_ff == 512
    }

    /// The work list of elb_mvq_q6_k_*: per expert, given by its count of selections, its groups of 16 selections
    /// two to an entry, as (place in addr and span, first group, group after the last).
    pub fn mvq_work(counts: impl Iterator<Item = usize>) -> Vec<i32> {
        let mut work = Vec::new();
        for (place, count) in counts.enumerate() {
            let groups = count.div_ceil(16);
            for g in (0..groups).step_by(2) {
                work.extend([place as i32, g as i32, (g + 2).min(groups) as i32]);
            }
        }
        work
    }

    /// elb_mvq_q6_k_b3 (rows of 2,048 values), _b1 (rows of 512) or elb_mvq_q5_k_b3: one matrix in `fmt` `mat_off` bytes into each
    /// expert at `addr` times the x of its selections, lists as in `mvw_q6_k`, `work` from `mvq_work`.
    pub fn mvq_k(
        &self,
        k: &Kernel,
        fmt: Format,
        addr: &DevBuf<u64>,
        span: &DevBuf<i32>,
        sels: &DevBuf<i32>,
        n_sel: usize,
        work: &DevBuf<i32>,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(
            (n_in == 2048 || n_in == 512 && fmt == Format::Q6K)
                && n_out.is_multiple_of(512)
                && work.len >= 3
                && work.len.is_multiple_of(3)
                && sels.len >= n_sel,
            "mvq_k: bad lists",
        )?;
        need(x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && y.len == n_sel * n_out, "mvq_k: vector size mismatch")?;
        let grid = (work.len / 3 * (n_out / 512)) as u32;
        if self.check {
            let experts = Experts { addr, span, sels, n_sel, end: mat_off + n_out * fmt.bytes(n_in) };
            self.check_work("mvq_k", experts, &self.list(work, work.len)?, 3, 2)?;
        }
        // SAFETY: the parameters of elb_mvq_q6_k_* and elb_mvq_q5_k_b3 in order, sizes checked above; addresses, spans, selections and `work` are the caller's part.
        unsafe {
            self.launch(k, grid, 1024, &args![addr.arg(), span.arg(), sels.arg(), work.arg(), mat_off, xq.arg(), xd.arg(), x_div as i32, n_out as i32, y.arg()])
        }
    }

    /// elb_mvqs2_q6_k or elb_mvqs2_q5_k: `mv2_q6_k` for matrices in `fmt`, in the order of sums of the tiles, for rows of 2,048 values.
    pub fn mvqs2_k(
        &self,
        k: &Kernel,
        fmt: Format,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_bytes: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        ya: &DevBuf<f32>,
        yb: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n_in == 2048, "mvqs2_k: rows of 2048 values only")?;
        self.mv2_k(k, fmt, bank, uniq, n_sel, slot_bytes, mat_bytes, xq, xd, n_in, n_out, ya, yb)
    }

    /// elb_mvqs_q6_k: `mv_q6_k` in the order of sums of the tiles, for rows of 512 values, 4 rows a wave.
    pub fn mvqs_q6_k(
        &self,
        k: &Kernel,
        bank: (&DevBuf<u64>, usize),
        uniq: &DevBuf<i32>,
        n_sel: usize,
        slot_bytes: usize,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_uniq = uniq.len / 5;
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(
            n_in == 512 && n_out.is_multiple_of(4) && mat_off + n_out * (n_in / 256 * 210) <= slot_bytes && bank.1 > 0,
            "mvqs_q6_k: matrix does not fit the slot",
        )?;
        need(uniq.len.is_multiple_of(5) && n_uniq >= 1 && n_uniq <= n_sel, "mvqs_q6_k: bad list of experts")?;
        need(x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 256 && y.len == n_sel * n_out, "mvqs_q6_k: vector size mismatch")?;
        let (ps, ni, no, per) = (x_div as i32, n_in as i32, n_out as i32, bank.1 as i32);
        let grid = (n_uniq * n_out.div_ceil(128)) as u32;
        self.check_uniq("mvqs_q6_k", bank, uniq, n_sel, slot_bytes)?;
        // SAFETY: the parameters of elb_mvqs_q6_k in order, sizes checked above; what `uniq` lists is the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![bank.0.arg(), per, uniq.arg(), slot_bytes, mat_off, xq.arg(), xd.arg(), ps, ni, no, y.arg()]) }
    }

    /// False with ELBOW_NO_MVT or ELBOW_NO_MVS set: the Q6_K products stay with `mvw_q6_k`.
    pub fn mvs_on(&self) -> bool {
        !self.mvs_off
    }

    /// The work list of elb_mvs_q6_k for experts given as (place in addr and span, selections), and the launches
    /// it goes in as (first entry, entries), each with no more groups than the scratch memory has room for.
    pub fn mvs_work(experts: &[(usize, usize)], n_out: usize) -> (Vec<i32>, Vec<(usize, usize)>) {
        let room = (MVT_PART / (n_out * 16)).max(16);
        let (mut work, mut runs) = (Vec::new(), Vec::new());
        let (mut run_first, mut run_groups) = (0, 0);
        for &(place, count) in experts {
            let groups = count.div_ceil(16);
            for g in (0..groups).step_by(16) {
                let n = (groups - g).min(16);
                if run_groups + n > room {
                    runs.push((run_first, work.len() / 4 - run_first));
                    (run_first, run_groups) = (work.len() / 4, 0);
                }
                work.extend([place as i32, g as i32, (g + n) as i32, run_groups as i32]);
                run_groups += n;
            }
        }
        if work.len() / 4 > run_first {
            runs.push((run_first, work.len() / 4 - run_first));
        }
        (work, runs)
    }

    /// elb_mvs_q6_k: the product of `mvw_q6_k` for one matrix with rows of 512 values and one x per selection,
    /// the same bits. `work` is one launch of `mvs_work`.
    pub fn mvs_q6_k(
        &self,
        k: &Kernel,
        addr: &DevBuf<u64>,
        span: &DevBuf<i32>,
        sels: &DevBuf<i32>,
        n_sel: usize,
        work: &DevBuf<i32>,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n_out.is_multiple_of(512) && work.len >= 4 && work.len.is_multiple_of(4) && sels.len >= n_sel, "mvs_q6_k: bad lists")?;
        need(xq.len == n_sel * 512 && xd.len == n_sel * 2 && y.len == n_sel * n_out, "mvs_q6_k: vector size mismatch")?;
        let held = self.mvt_held()?;
        let part = &held.as_ref().expect("`mvt_held` fills it").part;
        let grid = (work.len / 4 * (n_out / 512)) as u32;
        if self.check {
            let entries = self.list(work, work.len)?;
            let experts = Experts { addr, span, sels, n_sel, end: mat_off + n_out * (2 * 210) };
            self.check_work("mvs_q6_k", experts, &entries, 4, 16)?;
            let fits = entries.chunks(4).all(|e| e[3] >= 0 && (e[3] + e[2] - e[1]) as usize * n_out * 16 <= part.len);
            need(fits, "mvs_q6_k: a group outside the scratch memory")?;
        }
        // SAFETY: the parameters of elb_mvs_q6_k in order, sizes checked above; addresses, spans, selections and `work` are the caller's part.
        unsafe {
            self.launch(k, grid, 1024, &args![addr.arg(), span.arg(), sels.arg(), work.arg(), mat_off, xq.arg(), xd.arg(), n_out as i32, y.arg(), part.arg()])
        }
    }

    /// The list `mv_q6_k` takes: per distinct slot of `slots`, in order of first use, the slot and the up to four
    /// selections (indices into `slots`) that have it, -1 after the last.
    pub fn uniq_slots(slots: &[i32]) -> Result<Vec<i32>, String> {
        let mut uniq: Vec<i32> = Vec::with_capacity(slots.len() * 5);
        for (sel, &slot) in slots.iter().enumerate() {
            match uniq.as_chunks_mut::<5>().0.iter_mut().find(|e| e[0] == slot) {
                Some(e) => *e[1..].iter_mut().find(|s| **s < 0).ok_or("an expert was chosen more than four times in a step")? = sel as i32,
                None => uniq.extend([slot, sel as i32, -1, -1, -1]),
            }
        }
        Ok(uniq)
    }

    /// elb_mv_q8_0_sel, the same arguments as elb_mv_q6_k
    pub fn mv_q8_0_sel(
        &self,
        k: &Kernel,
        bank: (&DevBuf<u64>, usize),
        slots: &DevBuf<i32>,
        slot_bytes: usize,
        mat_off: usize,
        xq: &DevBuf<i8>,
        xd: &DevBuf<f32>,
        n_in: usize,
        n_out: usize,
        y: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n_sel = slots.len;
        // x vectors: one per selection, or one per token for all of the token's selections
        let x_div = if xq.len > 0 && (n_sel * n_in).is_multiple_of(xq.len) { n_sel * n_in / xq.len } else { 0 };
        need(n_in.is_multiple_of(32) && mat_off + n_out * (n_in / 32 * 34) <= slot_bytes && bank.1 > 0, "mv_q8_0_sel: matrix does not fit the slot")?;
        need(x_div >= 1 && xq.len.is_multiple_of(n_in) && xd.len == xq.len / 32 && y.len == n_sel * n_out, "mv_q8_0_sel: vector size mismatch")?;
        let (ps, ni, no, per) = (x_div as i32, n_in as i32, n_out as i32, bank.1 as i32);
        let grid = (n_sel * n_out.div_ceil(32)) as u32;
        if self.check {
            self.check_slots("mv_q8_0_sel", bank, &self.list(slots, n_sel)?, slot_bytes)?;
        }
        // SAFETY: the parameters of elb_mv_q8_0_sel in order, sizes checked above; the slots are the caller's part.
        unsafe { self.launch(k, grid, 1024, &args![bank.0.arg(), per, slots.arg(), slot_bytes, mat_off, xq.arg(), xd.arg(), ps, ni, no, y.arg()]) }
    }

    /// elb_cat2(const float * a, const float * b, int n, int hc, float * out)
    pub fn cat2(&self, k: &Kernel, a: &DevBuf<f32>, b: &DevBuf<f32>, n: usize, out: &DevBuf<f32>) -> Result<(), String> {
        need(a.len.is_multiple_of(n) && b.len == a.len && out.len == 2 * a.len, "cat2: size mismatch")?;
        let (n_arg, hc) = (n as i32, (a.len / n) as i32);
        // SAFETY: the parameters of elb_cat2 in order, sizes checked above.
        unsafe { self.launch(k, (a.len as u32).div_ceil(256), 256, &args![a.arg(), b.arg(), n_arg, hc, out.arg()]) }
    }

    /// `len` bytes of page-locked host memory, with the default flags.
    pub fn pin(&self, len: usize) -> Result<Pinned, String> {
        let mut host = ptr::null_mut();
        // SAFETY: `host` is where the address goes.
        check("hipHostMalloc", unsafe { hipHostMalloc(&mut host, len, 0) })?;
        let mut mem = Pinned { host: host as *mut u8, dev: ptr::null_mut(), len };
        // SAFETY: `host` is from the call above, and `dev` is where its address on the device goes.
        check("hipHostGetDevicePointer", unsafe { hipHostGetDevicePointer(&mut mem.dev, host, 0) })?;
        LIVE.lock().unwrap().insert(mem.dev as u64, len);
        Ok(mem)
    }

    /// Waits until a kernel has written the first `n` values of `ids`, which the host set to -1 before the launch,
    /// and returns them. Kernels launched after that one go on running.
    pub fn await_ids(&self, ids: &Shared<i32>, n: usize) -> Result<Vec<i32>, String> {
        self.await_ids_for(ids, n, 2000)
    }

    /// `await_ids` that asks the device to finish everything only after `micros` without the values.
    pub fn await_ids_for(&self, ids: &Shared<i32>, n: usize, micros: u128) -> Result<Vec<i32>, String> {
        let start = std::time::Instant::now();
        let mut spins = 0u32;
        // asks whether the device is done, which hands it the launches so far; the answer is not used
        // SAFETY: null is the default stream.
        unsafe { hipStreamQuery(ptr::null_mut()) };
        let got = loop {
            let got = ids.read(n);
            if got.iter().all(|&i| i >= 0) {
                break got;
            }
            spins += 1;
            // the runtime may hold launches back until it is asked to wait
            if spins.is_multiple_of(4096) && start.elapsed().as_micros() > micros {
                self.sync()?;
                self.late_ids.set(self.late_ids.get() + 1);
                return Ok(ids.read(n));
            }
            std::hint::spin_loop();
        };
        let mut spent = self.spent.get();
        spent[1].0 += start.elapsed().as_secs_f64();
        spent[1].1 += 1;
        self.spent.set(spent);
        Ok(got)
    }

    /// elb_plan: the slots of the `n_sel` experts in `ids`, for a layer whose keys start at `key0`; see the kernel.
    pub fn plan(
        &self,
        k: &Kernel,
        ids: &DevBuf<i32>,
        n_sel: usize,
        key0: usize,
        n_expert: usize,
        slot_tab: &Shared<i32>,
        key_tab: &Shared<i32>,
        victims: &Shared<i32>,
        n_victims: usize,
        cursor: &DevBuf<i32>,
        restart: bool,
        slots: &DevBuf<i32>,
        uniq: &DevBuf<i32>,
        log: &DevBuf<i32>,
        fetch: (&DevBuf<u64>, &DevBuf<u64>, &DevBuf<i32>),
        chunks: (&DevBuf<u64>, usize),
        slot_bytes: usize,
        split: Option<(&DevBuf<i32>, &DevBuf<i32>)>,
    ) -> Result<(), String> {
        need(split.is_none_or(|(held, brought)| held.len >= n_sel * 5 && brought.len >= n_sel * 5), "plan: split lists too small")?;
        let (held, brought) = split.map_or((NULL, NULL), |s| (s.0.arg(), s.1.arg()));
        need((1..=64).contains(&n_sel) && ids.len >= n_sel && slots.len >= n_sel && uniq.len >= n_sel * 5 && log.len > 2 * n_sel, "plan: list too small")?;
        need(
            key0 + n_expert <= slot_tab.len && n_victims >= 1 && n_victims <= victims.len && n_victims <= key_tab.len && cursor.len >= 1,
            "plan: table too small",
        )?;
        need(
            slot_bytes.is_multiple_of(16) && chunks.1 > 0 && fetch.0.len >= n_sel && fetch.1.len >= n_sel && fetch.2.len >= 1,
            "plan: bad slot size or fetch lists",
        )?;
        let (ns, k0, ne, nv, per, slot16) = (n_sel as i32, key0 as i32, n_expert as i32, n_victims as i32, chunks.1 as i32, slot_bytes / 16);
        if self.check {
            self.check_range("plan: expert", ids, n_sel, n_expert)?;
            if !restart {
                self.check_range("plan: place in the list of slots", cursor, 1, n_victims)?;
            }
            let (list, slots, keys) = (victims.read(n_victims), slot_tab.read(slot_tab.len), key_tab.read(n_victims));
            self.check_slots("plan", chunks, &list, slot_bytes)?;
            let mut seen = vec![false; n_victims];
            let once = list.iter().all(|&v| (v as usize) < n_victims && !std::mem::replace(&mut seen[v as usize], true));
            need(once, "plan: a slot is outside the list or twice in it")?;
            let agree = slots.iter().enumerate().all(|(key, &s)| s == -1 || keys.get(s as usize) == Some(&(key as i32)));
            let held = |v: &[i32]| v.iter().filter(|x| **x != -1).count();
            need(agree && held(&slots) == held(&keys), "plan: the tables of slots and keys do not agree")?;
        }
        // SAFETY: the parameters of elb_plan in order, sizes checked above; what the tables and `chunks` hold is the caller's part.
        unsafe {
            self.launch(
                k,
                1,
                64,
                &args![
                    ids.arg(),
                    ns,
                    k0,
                    ne,
                    slot_tab.arg(),
                    key_tab.arg(),
                    victims.arg(),
                    nv,
                    cursor.arg(),
                    slots.arg(),
                    uniq.arg(),
                    log.arg(),
                    fetch.0.arg(),
                    fetch.1.arg(),
                    fetch.2.arg(),
                    chunks.0.arg(),
                    per,
                    slot16,
                    held,
                    brought,
                    restart as i32
                ],
            )
        }
    }

    pub fn shared<T: Plain>(&self, len: usize) -> Result<Shared<T>, String> {
        Ok(Shared { mem: self.pin(len.max(1) * std::mem::size_of::<T>())?, len, _t: std::marker::PhantomData })
    }

    /// elb_fetch(const u128 * src, const uint64_t * src_off, u128 * const * dst, size_t chunk16, int blocks_per_chunk)
    /// Copies `n` chunks of `chunk` bytes from pinned memory, each from an offset in bytes to a device address.
    /// This checks the offsets; the caller answers for the addresses. The offset lists are shared memory: no kernel
    /// that reads them may still run.
    pub fn fetch(
        &self,
        k: &Kernel,
        src: &Pinned,
        offs: &[(usize, u64)],
        chunk: usize,
        src_off: &Shared<u64>,
        dst: &Shared<u64>,
        blocks: usize,
    ) -> Result<(), String> {
        let n = offs.len();
        need(n >= 1 && n <= src_off.len && n <= dst.len && chunk.is_multiple_of(16) && chunk > 0, "fetch: bad chunk list")?;
        need(offs.iter().all(|&(s, d)| s % 16 == 0 && d % 16 == 0 && d != 0 && s + chunk <= src.len), "fetch: chunk outside the memory")?;
        src_off.write(&offs.iter().map(|o| (o.0 / 16) as u64).collect::<Vec<u64>>());
        dst.write(&offs.iter().map(|o| o.1).collect::<Vec<u64>>());
        let (chunk16, per) = (chunk / 16, blocks as i32);
        let none = NULL;
        if self.check {
            for &(_, d) in offs {
                check_live("fetch", d, chunk)?;
            }
        }
        // SAFETY: the parameters of elb_fetch in order, sizes checked above; the device addresses are the caller's part.
        unsafe { self.launch(k, (n * per as usize) as u32, 256, &args![src.arg(), src_off.arg(), dst.arg(), chunk16, per, none]) }
    }

    /// elb_fetch for the up to `max` chunks in the lists a kernel before it wrote, `count` of them.
    pub fn fetch_listed(
        &self,
        k: &Kernel,
        src: &Pinned,
        src_off: &DevBuf<u64>,
        dst: &DevBuf<u64>,
        count: &DevBuf<i32>,
        max: usize,
        chunk: usize,
        blocks: usize,
    ) -> Result<(), String> {
        need(
            max >= 1 && max <= src_off.len && max <= dst.len && count.len >= 1 && chunk.is_multiple_of(16) && chunk > 0 && chunk <= src.len,
            "fetch_listed: bad lists",
        )?;
        let (chunk16, per) = (chunk / 16, blocks as i32);
        if self.check {
            let n = self.list(count, 1)?[0];
            need(n >= 0 && n as usize <= max, "fetch_listed: bad count")?;
            self.check_copies("fetch_listed", src, &self.list(src_off, n as usize)?, &self.list(dst, n as usize)?, chunk)?;
        }
        // SAFETY: the parameters of elb_fetch in order, sizes checked above; the offsets and addresses listed are the caller's part.
        unsafe { self.launch(k, (max * blocks) as u32, 256, &args![src.arg(), src_off.arg(), dst.arg(), chunk16, per, count.arg()]) }
    }

    /// elb_fetch for the first `n` chunks of lists the host wrote: chunk m from `src_off[m]` * 16 bytes into `src`
    /// to the device address `dst[m]`.
    pub fn fetch_n(&self, k: &Kernel, src: &Pinned, src_off: &DevBuf<u64>, dst: &DevBuf<u64>, n: usize, chunk: usize, blocks: usize) -> Result<(), String> {
        need(n >= 1 && n <= src_off.len && n <= dst.len && chunk.is_multiple_of(16) && chunk > 0 && chunk <= src.len, "fetch_n: bad lists")?;
        let (chunk16, per) = (chunk / 16, blocks as i32);
        let none = NULL;
        if self.check {
            self.check_copies("fetch_n", src, &self.list(src_off, n)?, &self.list(dst, n)?, chunk)?;
        }
        // SAFETY: the parameters of elb_fetch in order, sizes checked above; the offsets and addresses listed are the caller's part.
        unsafe { self.launch(k, (n * blocks) as u32, 256, &args![src.arg(), src_off.arg(), dst.arg(), chunk16, per, none]) }
    }

    /// elb_swiglu_q8_k: out = silu(gate) * up, float and quantized for a Q6_K product.
    pub fn swiglu_q8_k(&self, k: &Kernel, gate: &DevBuf<f32>, up: &DevBuf<f32>, out: &DevBuf<f32>, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        let n = gate.len;
        need(n.is_multiple_of(256) && n > 0 && up.len == n && out.len == n && q.len == n && d.len == n / 256, "swiglu_q8_k: size mismatch")?;
        // SAFETY: the parameters of elb_swiglu_q8_k in order, sizes checked above.
        unsafe { self.launch(k, (n / 256) as u32, 256, &args![gate.arg(), up.arg(), out.arg(), q.arg(), d.arg()]) }
    }

    /// elb_swiglu_q8_0: out = silu(gate) * up, float and quantized for a Q8_0 product.
    pub fn swiglu_q8_0(&self, k: &Kernel, gate: &DevBuf<f32>, up: &DevBuf<f32>, out: &DevBuf<f32>, q: &DevBuf<i8>, d: &DevBuf<f32>) -> Result<(), String> {
        let n = gate.len;
        need(n.is_multiple_of(32) && n > 0 && up.len == n && out.len == n && q.len >= n && d.len >= n / 32, "swiglu_q8_0: size mismatch")?;
        let ni = n as i32;
        // SAFETY: the parameters of elb_swiglu_q8_0 in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![gate.arg(), up.arg(), ni, out.arg(), q.arg(), d.arg()]) }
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

impl Gpu {
    /// elb_mv_bf16(const uint16_t * W, const float * x, float * y, int n_in, int n_out)
    pub fn mv_bf16(&self, k: &Kernel, w: &DevBuf<u16>, x: &DevBuf<f32>, y: &DevBuf<f32>) -> Result<(), String> {
        self.mv_bf16_n(k, w, x, y, 1)
    }

    /// x is [t][n_in], y is [t][n_out].
    pub fn mv_bf16_n(&self, k: &Kernel, w: &DevBuf<u16>, x: &DevBuf<f32>, y: &DevBuf<f32>, t: usize) -> Result<(), String> {
        need(t >= 1 && x.len.is_multiple_of(t) && y.len.is_multiple_of(t), "mv_bf16: size mismatch")?;
        let (n_in, n_out) = (x.len / t, y.len / t);
        need(n_in > 0 && w.len == n_in * n_out, "mv_bf16: size mismatch")?;
        let (ni, no) = (n_in as i32, n_out as i32);
        // with the float matrix instruction: another order of sums than elb_mv_bf16, the same for any `t`
        if !self.fl_slow && n_in % 16 == 0 && n_out % 16 == 0 {
            let mut held = self.fl_held()?;
            let fl = held.as_mut().expect("`fl_held` fills it");
            let nt = t as i32;
            if t < MVM4_MIN {
                let grid = (t.div_ceil(16) * n_out.div_ceil(512)) as u32;
                // SAFETY: the parameters of elb_mvm1_bf16 in order, sizes checked above.
                return unsafe { self.launch(&fl.mvm1_bf16, grid, 1024, &args![w.arg(), x.arg(), y.arg(), ni, no, nt]) };
            }
            if fl.xb.len < x.len {
                // kernels of the product before may still read the old scratch
                self.sync()?;
                fl.xb = self.alloc(x.len)?;
            }
            let n = x.len as i32;
            // SAFETY: the parameters of elb_to_bf16 in order, sizes checked above.
            unsafe { self.launch(&fl.to_bf16, (x.len as u32).div_ceil(256), 256, &args![x.arg(), fl.xb.arg(), n]) }?;
            let grid = (t.div_ceil(64) * n_out.div_ceil(512)) as u32;
            // SAFETY: the parameters of elb_mvm4_bf16 in order, sizes checked above.
            return unsafe { self.launch(&fl.mvm4_bf16, grid, 1024, &args![w.arg(), fl.xb.arg(), y.arg(), ni, no, nt]) };
        }
        // SAFETY: the parameters of elb_mv_bf16 in order, sizes checked above.
        unsafe { self.launch(k, (t * n_out.div_ceil(32)) as u32, 1024, &args![w.arg(), x.arg(), y.arg(), ni, no]) }
    }

    /// elb_norm_rope(const float * x, int stride, const float * gain, int d, float eps, int pos, int rope_dims, float rope_step, float * out)
    /// `heads` heads of `gain.len` values each, head h read at h * stride.
    /// Head h of token i is at x[i * tok_stride + h * stride], its position is pos + i; out is [t][heads][d].
    /// `pos3`: the three positions of each token, [t][3], in place of `pos`.
    pub fn norm_rope(
        &self,
        k: &Kernel,
        x: &DevBuf<f32>,
        stride: usize,
        gain: &DevBuf<f32>,
        heads: usize,
        eps: f32,
        pos: usize,
        rope_dims: usize,
        rope_step: f32,
        out: &DevBuf<f32>,
        t: usize,
        tok_stride: usize,
        pos3: Option<&DevBuf<i32>>,
    ) -> Result<(), String> {
        let d = gain.len;
        need(pos3.is_none_or(|p| p.len >= 3 * t), "norm_rope: positions missing")?;
        let p3 = pos3.map_or(NULL, |p| p.arg());
        need(d.is_multiple_of(32) && d <= 256 && rope_dims.is_multiple_of(2) && rope_dims <= d, "norm_rope: unsupported head")?;
        need(
            t >= 1 && heads > 0 && stride >= d && (t - 1) * tok_stride + (heads - 1) * stride + d <= x.len && out.len == t * heads * d,
            "norm_rope: size mismatch",
        )?;
        let (st, di, p, rd, hi, ts) = (stride as i32, d as i32, pos as i32, rope_dims as i32, heads as i32, tok_stride as i32);
        // SAFETY: the parameters of elb_norm_rope in order, sizes checked above.
        unsafe { self.launch(k, (t * heads) as u32, d as u32, &args![x.arg(), st, gain.arg(), di, eps, p, rd, rope_step, out.arg(), hi, ts, p3]) }
    }

    /// elb_store_f16(const float * src, int n, uint16_t * dst, size_t offset), all of `src`
    pub fn store_f16(&self, k: &Kernel, src: &DevBuf<f32>, dst: &DevBuf<u16>, offset: usize) -> Result<(), String> {
        need(offset.checked_add(src.len).is_some_and(|end| end <= dst.len), "store_f16: outside the buffer")?;
        let n = src.len as i32;
        // SAFETY: the parameters of elb_store_f16 in order, sizes checked above.
        unsafe { self.launch(k, (src.len as u32).div_ceil(256), 256, &args![src.arg(), n, dst.arg(), offset]) }
    }

    /// elb_store3_f16: `store_f16` for three (src, dst, offset) in one launch
    pub fn store3_f16(&self, k: &Kernel, rows: [(&DevBuf<f32>, &DevBuf<u16>, usize); 3]) -> Result<(), String> {
        for (src, dst, offset) in rows {
            need(offset.checked_add(src.len).is_some_and(|end| end <= dst.len), "store3_f16: outside the buffer")?;
        }
        let [(s0, d0, o0), (s1, d1, o1), (s2, d2, o2)] = rows;
        let (n0, n1, n2) = (s0.len as i32, s1.len as i32, s2.len as i32);
        let grid = ((s0.len + s1.len + s2.len) as u32).div_ceil(256);
        // SAFETY: the parameters of elb_store3_f16 in order, sizes checked above.
        unsafe { self.launch(k, grid, 256, &args![s0.arg(), n0, d0.arg(), o0, s1.arg(), n1, d1.arg(), o1, s2.arg(), n2, d2.arg(), o2]) }
    }

    /// elb_mean_f16(const uint16_t * rows, size_t first, int n_rows, int d, float * out)
    pub fn mean_f16(&self, k: &Kernel, rows: &DevBuf<u16>, first: usize, n_rows: usize, out: &DevBuf<f32>) -> Result<(), String> {
        let d = out.len;
        need(n_rows > 0 && first + n_rows * d <= rows.len, "mean_f16: outside the buffer")?;
        let (nr, di) = (n_rows as i32, d as i32);
        // SAFETY: the parameters of elb_mean_f16 in order, sizes checked above.
        unsafe { self.launch(k, (d as u32).div_ceil(256), 256, &args![rows.arg(), first, nr, di, out.arg()]) }
    }

    /// elb_pool_w: the pooled keys of blocks `b0 .. b0 + n_b` from the indexer rows of their tokens.
    /// `pos3`: the three positions of every cell, [cells][3], in place of a cell's index.
    pub fn pool_w(
        &self,
        k: &Kernel,
        rows: &DevBuf<u16>,
        b0: usize,
        n_b: usize,
        ratio: usize,
        d: usize,
        gain: &DevBuf<f32>,
        eps: f32,
        rope_dims: usize,
        rope_step: f32,
        pooled: &DevBuf<u16>,
        pos3: Option<&DevBuf<i32>>,
    ) -> Result<(), String> {
        need(n_b > 0 && d <= 256 && gain.len == d && (b0 + n_b) * ratio * d <= rows.len && (b0 + n_b) * d <= pooled.len, "pool_w: size mismatch")?;
        need(pos3.is_none_or(|p| p.len >= 3 * (b0 + n_b) * ratio), "pool_w: positions missing")?;
        let (b, r, di, rd) = (b0 as i32, ratio as i32, d as i32, rope_dims as i32);
        let p3 = pos3.map_or(NULL, |p| p.arg());
        // SAFETY: the parameters of elb_pool_w in order, sizes checked above.
        unsafe { self.launch(k, n_b as u32, d as u32, &args![rows.arg(), b, r, di, gain.arg(), eps, rd, rope_step, pooled.arg(), p3]) }
    }

    /// elb_idx_score_w and elb_idx_pick_w: the cell lists of the tokens past the indexer limit among the `t`
    /// tokens from `pos0` on; token i is token `tok0 + i` of its step and its list goes to row `1 + tok0 + i` of
    /// `lists`. `q` is [t][heads][d]; `scores` is work room for t times the block count of the last token.
    pub fn idx_lists_w(
        &self,
        k_score: &Kernel,
        k_pick: &Kernel,
        q: &DevBuf<f32>,
        pooled: &DevBuf<u16>,
        pos0: usize,
        t: usize,
        tok0: usize,
        ratio: usize,
        keep: usize,
        heads: usize,
        d: usize,
        weight: f32,
        scores: &DevBuf<f32>,
        lists: &DevBuf<i32>,
        cells_stride: usize,
    ) -> Result<(), String> {
        let n_pools = (pos0 + t) / ratio;
        need(t > 0 && heads <= 8 && q.len == t * heads * d && n_pools * d <= pooled.len && scores.len >= t * n_pools, "idx_lists_w: size mismatch")?;
        need(cells_stride >= keep * ratio + ratio && lists.len >= (1 + tok0 + t) * cells_stride, "idx_lists_w: cell lists too small")?;
        let per_tok = n_pools.div_ceil(32);
        let (p0, r, kp, nh, di, pt, ss, cs, t0) =
            (pos0 as i32, ratio as i32, keep as i32, heads as i32, d as i32, per_tok as i32, n_pools as i32, cells_stride as i32, tok0 as i32);
        // SAFETY: the parameters of elb_idx_score_w and elb_idx_pick_w in order, sizes checked above.
        unsafe {
            self.launch(k_score, (t * per_tok) as u32, 1024, &args![q.arg(), pooled.arg(), p0, r, kp, nh, di, weight, scores.arg(), pt, ss])?;
            self.launch(k_pick, t as u32, 1024, &args![scores.arg(), ss, p0, r, kp, lists.arg(), cs, t0])
        }
    }

    /// elb_attn_scores_w (or elb_attn_scores_q), elb_attn_softmax_w and elb_attn_mix_w (or elb_attn_mix_8) for `t` tokens from `pos0` on: scores into `p`,
    /// softmax in place, the mix of the values into `out` [t][n_head][d]. `lists`: row 0 holds 0, 1, 2, ..., row
    /// 1 + i the list of token i if it is past the limit. `max_cells`: the most cells a token of the step reads.
    pub fn attn_w(
        &self,
        k: [&Kernel; 6],
        q: &DevBuf<f32>,
        kc: &DevBuf<u16>,
        vc: &DevBuf<u16>,
        lists: &DevBuf<i32>,
        cells_stride: usize,
        pos0: usize,
        t: usize,
        ratio: usize,
        keep: usize,
        max_cells: usize,
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        scale: f32,
        p: &DevBuf<f32>,
        p_stride: usize,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(
            t > 0 && n_head.is_multiple_of(n_head_kv) && n_head / n_head_kv <= 8 && q.len == t * n_head * d && out.len == t * n_head * d,
            "attn_w: size mismatch",
        )?;
        need(
            max_cells <= cells_stride && lists.len >= (1 + t) * cells_stride && p_stride >= n_head * max_cells && p.len >= t * p_stride,
            "attn_w: buffers too small",
        )?;
        need((pos0 + t) * n_head_kv * d <= kc.len.min(vc.len), "attn_w: outside the caches")?;
        let (p0, r, kp, nh, nkv, di) = (pos0 as i32, ratio as i32, keep as i32, n_head as i32, n_head_kv as i32, d as i32);
        let (cs, ps) = (cells_stride as i32, p_stride as i32);
        // k[3] and k[4] are elb_attn_scores_q and elb_attn_mix_8, for the sizes they take; k[5] is elb_attn_scores_mw
        const CH: usize = 16;
        let fast = !self.attn_slow && d == 256 && n_head == 8 * n_head_kv;
        let pt_s = if fast { (n_head_kv * max_cells.div_ceil(CH)).div_ceil(32) } else { (n_head_kv * max_cells).div_ceil(32) };
        let pt_m = if fast { (n_head_kv * d / 8).div_ceil(32) } else { (n_head_kv * d).div_ceil(32) };
        let (pts, ptm) = (pt_s as i32, pt_m as i32);
        for i in 0..if self.check { t } else { 0 } {
            // as elb_wide_cells: up to the limit all cells from row 0, past it the kept blocks and the open one
            let (cells, blocks) = (pos0 + i + 1, (pos0 + i + 1) / ratio);
            let (row, n) = if blocks <= keep { (0, cells) } else { (1 + i, keep * ratio + cells - blocks * ratio) };
            need(n <= max_cells, "attn_w: a token reads more cells than there is room for")?;
            self.check_range("attn_w: cell", &lists.slice(row * cells_stride, n), n, cells)?;
        }
        // SAFETY: the parameters of the scores, softmax and mix kernels chosen in order, sizes checked above; the cells listed and `max_cells` are the caller's part.
        unsafe {
            if self.attn_m(d, n_head, n_head_kv) {
                let pt = (n_head_kv * max_cells.div_ceil(128)).div_ceil(32);
                self.launch(k[5], (t * pt) as u32, 1024, &args![q.arg(), kc.arg(), lists.arg(), cs, p0, r, kp, nh, nkv, scale, p.arg(), pt as i32, ps])?;
            } else if fast {
                self.launch(
                    k[3],
                    (t * pt_s) as u32,
                    1024,
                    &args![q.arg(), kc.arg(), lists.arg(), cs, p0, r, kp, nh, nkv, di, scale, p.arg(), pts, ps, CH as i32],
                )?;
            } else {
                self.launch(k[0], (t * pt_s) as u32, 1024, &args![q.arg(), kc.arg(), lists.arg(), cs, p0, r, kp, nh, nkv, di, scale, p.arg(), pts, ps])?;
            }
            self.launch(k[1], (t * n_head) as u32, 256, &args![p.arg(), p0, r, kp, nh, ps])?;
            self.launch(
                k[if fast { 4 } else { 2 }],
                (t * pt_m) as u32,
                1024,
                &args![p.arg(), vc.arg(), lists.arg(), cs, p0, r, kp, nh, nkv, di, out.arg(), ps, ptm],
            )
        }
    }

    /// elb_idx_score(const float * q, const uint16_t * pooled, int n_pools, int heads, int d, float weight, float * scores)
    /// The cells of a token at `pos` past the indexer limit, chosen on the device from the block scores
    /// by elb_idx_pick. Returns the cell count.
    pub fn idx_cells(&self, k: &Kernel, scores: &DevBuf<f32>, n_keep: usize, ratio: usize, pos: usize, cells: &DevBuf<i32>) -> Result<usize, String> {
        let n_pools = scores.len;
        need(
            (1..=256).contains(&ratio) && n_keep >= 1 && n_pools > n_keep && pos + 1 >= n_pools * ratio && pos + 1 < (n_pools + 1) * ratio,
            "idx_cells: size mismatch",
        )?;
        let tail = pos + 1 - n_pools * ratio;
        let n_cells = n_keep * ratio + tail;
        need(cells.len >= n_cells, "idx_cells: cell list too small")?;
        let (np, nk, r, p) = (n_pools as i32, n_keep as i32, ratio as i32, pos as i32);
        // SAFETY: the parameters of elb_idx_pick in order, sizes checked above.
        unsafe {
            self.launch(k, 1, 1024, &args![scores.arg(), np, nk, r, p, cells.arg()])?;
        }
        Ok(n_cells)
    }

    /// elb_idx_score: per block key, `weight` times the sum over the heads of max(0, q . key).
    /// `q` is [heads][d], at most 8 heads; `pooled` is [n_pools][d] in f16.
    pub fn idx_score(
        &self,
        k: &Kernel,
        q: &DevBuf<f32>,
        pooled: &DevBuf<u16>,
        n_pools: usize,
        d: usize,
        weight: f32,
        scores: &DevBuf<f32>,
    ) -> Result<(), String> {
        let heads = q.len / d;
        need(heads <= 8 && q.len == heads * d && n_pools > 0 && n_pools * d <= pooled.len && scores.len == n_pools, "idx_score: size mismatch")?;
        let (np, nh, di) = (n_pools as i32, heads as i32, d as i32);
        // SAFETY: the parameters of elb_idx_score in order, sizes checked above.
        unsafe { self.launch(k, (n_pools as u32).div_ceil(32), 1024, &args![q.arg(), pooled.arg(), np, nh, di, weight, scores.arg()]) }
    }

    /// The cell counts of up to four tokens as the attention kernels take them.
    fn tok_cells(counts: &[usize]) -> [i32; 4] {
        std::array::from_fn(|i| counts.get(i).map_or(0, |c| *c as i32))
    }

    /// True when the attention scores run with the float matrix instruction (elb_attn_scores_m, _mw): another
    /// order of sums than the kernels of before, the same for a step and a read. ELBOW_ATTN_OLD keeps those.
    pub fn attn_m(&self, d: usize, n_head: usize, n_head_kv: usize) -> bool {
        !self.attn_old && d == 256 && n_head == 8 * n_head_kv
    }

    /// `attn_scores` with elb_attn_scores_m, for the sizes of `attn_m`.
    pub fn attn_scores_m(
        &self,
        k: &Kernel,
        q: &DevBuf<f32>,
        kc: &DevBuf<u16>,
        cells: &DevBuf<i32>,
        cells_stride: usize,
        counts: &[usize],
        n_head: usize,
        n_head_kv: usize,
        scale: f32,
        s: &DevBuf<f32>,
        s_stride: usize,
    ) -> Result<(), String> {
        let (t, last) = (counts.len(), counts.iter().copied().max().unwrap_or(0));
        need((1..=4).contains(&t) && counts.iter().all(|c| *c > 0) && (t - 1) * cells_stride + last <= cells.len, "attn_scores_m: size mismatch")?;
        need(n_head == 8 * n_head_kv && q.len == t * n_head * 256, "attn_scores_m: size mismatch")?;
        need(s_stride >= n_head * last && s.len >= (t - 1) * s_stride + n_head * last, "attn_scores_m: score buffer too small")?;
        let [n0, n1, n2, n3] = Self::tok_cells(counts);
        let (nh, nkv) = (n_head as i32, n_head_kv as i32);
        let per_tok = (n_head_kv * last.div_ceil(16)).div_ceil(32);
        let (cs, pt, ss) = (cells_stride as i32, per_tok as i32, s_stride as i32);
        for (i, &n) in counts.iter().enumerate() {
            self.check_range("attn_scores_m: cell", &cells.slice(i * cells_stride, n), n, kc.len / (n_head_kv * 256))?;
        }
        // SAFETY: the parameters of elb_attn_scores_m in order, sizes checked above; the cells listed are the caller's part.
        unsafe { self.launch(k, (t * per_tok) as u32, 1024, &args![q.arg(), kc.arg(), cells.arg(), cs, n0, n1, n2, n3, nh, nkv, scale, s.arg(), pt, ss]) }
    }

    /// Token i reads `counts[i]` cells from the list at `cells[i * cells_stride]`, its query is q[i], its scores go
    /// to s[i * s_stride]. The caller guarantees that every cell listed is a written cell of the cache.
    pub fn attn_scores(
        &self,
        k: &Kernel,
        q: &DevBuf<f32>,
        kc: &DevBuf<u16>,
        cells: &DevBuf<i32>,
        cells_stride: usize,
        counts: &[usize],
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        scale: f32,
        s: &DevBuf<f32>,
        s_stride: usize,
    ) -> Result<(), String> {
        let (t, last) = (counts.len(), counts.iter().copied().max().unwrap_or(0));
        need((1..=4).contains(&t) && counts.iter().all(|c| *c > 0) && (t - 1) * cells_stride + last <= cells.len, "attn_scores: size mismatch")?;
        need(n_head.is_multiple_of(n_head_kv) && n_head / n_head_kv <= 8 && q.len == t * n_head * d, "attn_scores: size mismatch")?;
        need(s_stride >= n_head * last && s.len >= (t - 1) * s_stride + n_head * last, "attn_scores: score buffer too small")?;
        let [n0, n1, n2, n3] = Self::tok_cells(counts);
        let (nh, nkv, di) = (n_head as i32, n_head_kv as i32, d as i32);
        let per_tok = (n_head_kv * last).div_ceil(32);
        let (cs, pt, ss) = (cells_stride as i32, per_tok as i32, s_stride as i32);
        for (i, &n) in counts.iter().enumerate() {
            self.check_range("attn_scores: cell", &cells.slice(i * cells_stride, n), n, kc.len / (n_head_kv * d))?;
        }
        // SAFETY: the parameters of elb_attn_scores in order, sizes checked above; the cells listed are the caller's part.
        unsafe { self.launch(k, (t * per_tok) as u32, 1024, &args![q.arg(), kc.arg(), cells.arg(), cs, n0, n1, n2, n3, nh, nkv, di, scale, s.arg(), pt, ss]) }
    }

    /// Softmax over each head's row of scores, in place. Tokens as in `attn_scores`.
    pub fn attn_softmax(&self, k: &Kernel, s: &DevBuf<f32>, counts: &[usize], n_head: usize, s_stride: usize) -> Result<(), String> {
        let (t, last) = (counts.len(), counts.iter().copied().max().unwrap_or(0));
        need(
            (1..=4).contains(&t) && counts.iter().all(|c| *c > 0) && s_stride >= n_head * last && s.len >= (t - 1) * s_stride + n_head * last,
            "attn_softmax: size mismatch",
        )?;
        let [n0, n1, n2, n3] = Self::tok_cells(counts);
        let (nh, ss) = (n_head as i32, s_stride as i32);
        // SAFETY: the parameters of elb_attn_softmax in order, sizes checked above.
        unsafe { self.launch(k, (t * n_head) as u32, 256, &args![s.arg(), n0, n1, n2, n3, nh, ss]) }
    }

    /// elb_attn_mix: out[h] = sum over the cells of p[h, c] * V[cells[c], kv head of h].
    /// Tokens as in `attn_scores`; out is [t][n_head][d].
    pub fn attn_mix(
        &self,
        k: &Kernel,
        p: &DevBuf<f32>,
        p_stride: usize,
        vc: &DevBuf<u16>,
        cells: &DevBuf<i32>,
        cells_stride: usize,
        counts: &[usize],
        n_head: usize,
        n_head_kv: usize,
        d: usize,
        out: &DevBuf<f32>,
    ) -> Result<(), String> {
        let (t, last) = (counts.len(), counts.iter().copied().max().unwrap_or(0));
        need((1..=4).contains(&t) && counts.iter().all(|c| *c > 0) && (t - 1) * cells_stride + last <= cells.len, "attn_mix: size mismatch")?;
        need(n_head.is_multiple_of(n_head_kv) && n_head / n_head_kv <= 8 && out.len == t * n_head * d, "attn_mix: size mismatch")?;
        need(p_stride >= n_head * last && p.len >= (t - 1) * p_stride + n_head * last, "attn_mix: weight buffer too small")?;
        let [n0, n1, n2, n3] = Self::tok_cells(counts);
        let (nh, nkv, di, cs, ps) = (n_head as i32, n_head_kv as i32, d as i32, cells_stride as i32, p_stride as i32);
        let per_tok = (n_head_kv * d).div_ceil(32);
        let pt = per_tok as i32;
        for (i, &n) in counts.iter().enumerate() {
            self.check_range("attn_mix: cell", &cells.slice(i * cells_stride, n), n, vc.len / (n_head_kv * d))?;
        }
        // SAFETY: the parameters of elb_attn_mix in order, sizes checked above; the cells listed are the caller's part.
        unsafe { self.launch(k, (t * per_tok) as u32, 1024, &args![p.arg(), vc.arg(), cells.arg(), cs, n0, n1, n2, n3, nh, nkv, di, out.arg(), ps, pt]) }
    }

    /// elb_attn_gate(const float * pregate, const float * q_full, int d, int n, float * out)
    /// Any number of tokens; the output also quantized for a Q8_0 product.
    pub fn attn_gate(
        &self,
        k: &Kernel,
        pregate: &DevBuf<f32>,
        q_full: &DevBuf<f32>,
        d: usize,
        out: &DevBuf<f32>,
        q: &DevBuf<i8>,
        dq: &DevBuf<f32>,
    ) -> Result<(), String> {
        let n = pregate.len;
        need(
            d > 0 && n.is_multiple_of(d) && n.is_multiple_of(32) && q_full.len == 2 * n && out.len == n && q.len >= n && dq.len >= n / 32,
            "attn_gate: size mismatch",
        )?;
        let (di, ni) = (d as i32, n as i32);
        // SAFETY: the parameters of elb_attn_gate in order, sizes checked above.
        unsafe { self.launch(k, (n as u32).div_ceil(256), 256, &args![pregate.arg(), q_full.arg(), di, ni, out.arg(), q.arg(), dq.arg()]) }
    }
}

impl Gpu {
    /// elb_ple_gate(const float * key, const float * query, const float * value, int n, float * gate, float * gated)
    pub fn ple_gate(
        &self,
        k: &Kernel,
        key: &DevBuf<f32>,
        query: &DevBuf<f32>,
        value: &DevBuf<f32>,
        gate: &DevBuf<f32>,
        gated: &DevBuf<f32>,
    ) -> Result<(), String> {
        let (n, streams) = (value.len, gate.len);
        need(n > 0 && key.len == streams * n && query.len == key.len && gated.len == key.len, "ple_gate: size mismatch")?;
        let ni = n as i32;
        // SAFETY: the parameters of elb_ple_gate in order, sizes checked above.
        unsafe { self.launch(k, streams as u32, 256, &args![key.arg(), query.arg(), value.arg(), ni, gate.arg(), gated.arg()]) }
    }

    /// elb_ple_gate_w: `ple_gate` for many tokens; `value` is [tokens][n], the others [tokens][hc][n].
    pub fn ple_gate_w(
        &self,
        k: &Kernel,
        key: &DevBuf<f32>,
        query: &DevBuf<f32>,
        value: &DevBuf<f32>,
        n: usize,
        hc: usize,
        gated: &DevBuf<f32>,
    ) -> Result<(), String> {
        need(n > 0 && value.len.is_multiple_of(n) && key.len == value.len * hc && query.len == key.len && gated.len == key.len, "ple_gate_w: size mismatch")?;
        let (ni, h) = (n as i32, hc as i32);
        // SAFETY: the parameters of elb_ple_gate_w in order, sizes checked above.
        unsafe { self.launch(k, (key.len / n) as u32, 256, &args![key.arg(), query.arg(), value.arg(), ni, h, gated.arg()]) }
    }

    /// elb_ple_conv_w: `ple_conv` for `n_tok` tokens, one after the other; x, res, gated, res_out are [n_tok][ch].
    pub fn ple_conv_w(
        &self,
        k: &Kernel,
        hist: &DevBuf<f32>,
        hist_out: &DevBuf<f32>,
        x: &DevBuf<f32>,
        taps_w: &DevBuf<u16>,
        taps: usize,
        dil: usize,
        res: &DevBuf<f32>,
        gated: &DevBuf<f32>,
        res_out: &DevBuf<f32>,
        n_tok: usize,
    ) -> Result<(), String> {
        need(n_tok > 0 && taps >= 2 && dil >= 1 && taps_w.len.is_multiple_of(taps), "ple_conv_w: size mismatch")?;
        let ch = taps_w.len / taps;
        need(hist.len == ch * (taps - 1) * dil && hist_out.len == hist.len && hist_out.ptr != hist.ptr, "ple_conv_w: size mismatch")?;
        need(x.len == n_tok * ch && res.len == x.len && gated.len == x.len && res_out.len == x.len && res_out.ptr != res.ptr, "ple_conv_w: size mismatch")?;
        let (c, t, d, nt) = (ch as i32, taps as i32, dil as i32, n_tok as i32);
        // SAFETY: the parameters of elb_ple_conv_w in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (ch as u32).div_ceil(256),
                256,
                &args![hist.arg(), hist_out.arg(), x.arg(), taps_w.arg(), c, t, d, res.arg(), gated.arg(), res_out.arg(), nt],
            )
        }
    }

    /// elb_ple_conv(float * hist, const float * x, const uint16_t * taps_w, int channels, int taps, int dil, const float * res,
    ///              const float * gated, float * conv_out, float * res_out)
    pub fn ple_conv(
        &self,
        k: &Kernel,
        hist: &DevBuf<f32>,
        hist_out: &DevBuf<f32>,
        x: &DevBuf<f32>,
        taps_w: &DevBuf<u16>,
        taps: usize,
        dil: usize,
        res: &DevBuf<f32>,
        gated: &DevBuf<f32>,
        conv_out: &DevBuf<f32>,
        res_out: &DevBuf<f32>,
    ) -> Result<(), String> {
        let ch = x.len;
        need(
            taps >= 2 && dil >= 1 && hist.len == ch * (taps - 1) * dil && hist_out.len == hist.len && hist_out.ptr != hist.ptr && taps_w.len == ch * taps,
            "ple_conv: size mismatch",
        )?;
        need(res.len == ch && gated.len == ch && conv_out.len == ch && res_out.len == ch, "ple_conv: size mismatch")?;
        let (c, t, d) = (ch as i32, taps as i32, dil as i32);
        // SAFETY: the parameters of elb_ple_conv in order, sizes checked above.
        unsafe {
            self.launch(
                k,
                (ch as u32).div_ceil(256),
                256,
                &args![hist.arg(), hist_out.arg(), x.arg(), taps_w.arg(), c, t, d, res.arg(), gated.arg(), conv_out.arg(), res_out.arg()],
            )
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.mvt.borrow_mut().take();
        self.fl.borrow_mut().take();
        // a kernel that still runs needs its code
        let _ = self.sync();
        // SAFETY: `new` loaded the module, it is unloaded once, and nothing runs from it now. That no `Kernel` of
        // it is launched later is the caller's part, see `Kernel`.
        unsafe { hipModuleUnload(self.module) };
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
                    freed.0 = card_used();
                }
                freed.1 += bytes;
            }
            LIVE.lock().unwrap().remove(&(self.ptr as u64));
            // SAFETY: `alloc` got this memory and only its owner frees it. The runtime first waits for the device.
            unsafe { hipFree(self.ptr) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(name: &str) -> &'static [Param] {
        SIGNATURES.iter().find(|s| s.0 == name).unwrap().1
    }

    #[test]
    fn signatures_are_read_from_the_source() {
        let p = params("elb_selftest_scale");
        let seen: Vec<_> = p.iter().map(|p| (p.kind as char, p.pointer, p.written, p.alone)).collect();
        assert_eq!(seen, [('f', true, false, false), ('f', true, true, false), ('f', false, false, false), ('u', false, false, false)]);
        // a list of pointers that is only read, though what they point at is written
        let p = &params("elb_fetch")[1..3];
        assert!(p.iter().all(|p| p.kind == b'l' && p.pointer && !p.written && p.alone));
        // made by a macro
        assert_eq!(params("elb_mvw1r1_q8_0").len(), 12);
        assert!(SIGNATURES.iter().all(|s| s.1.len() <= MAX_ARGS));
    }

    #[test]
    fn arguments_of_another_type_do_not_fit() {
        let p = params("elb_selftest_scale");
        let at = |kind, value, bytes| Arg { value, kind, pointer: true, bytes };
        assert!(at(b'f', 64, 4).fits(&p[0]) && NULL.fits(&p[0]));
        assert!(!at(b'i', 64, 4).fits(&p[0]) && !1f32.to_arg().fits(&p[0]));
        assert!(1f32.to_arg().fits(&p[2]) && !1i32.to_arg().fits(&p[2]) && !1i32.to_arg().fits(&p[3]));
        assert!(at(b'f', 64, 8).overlaps(&at(b'i', 68, 4)));
        assert!(!at(b'f', 64, 8).overlaps(&at(b'i', 72, 4)) && !NULL.overlaps(&NULL));
        assert_eq!((-1i32).to_arg().value, 0xffff_ffff);
    }

    #[test]
    fn indices_and_memory_are_held_to_their_bounds() {
        assert!(in_range("x", &[0, 3], 4).is_ok() && in_range("x", &[], 0).is_ok());
        assert!(in_range("x", &[0, 4], 4).is_err() && in_range("x", &[-1], 4).is_err());
        // addresses no real allocation has
        LIVE.lock().unwrap().insert(16, 32);
        assert!(check_live("x", 16, 32).is_ok() && check_live("x", 40, 8).is_ok());
        assert!(check_live("x", 40, 9).is_err() && check_live("x", 8, 4).is_err() && check_live("x", 48, 1).is_err());
        LIVE.lock().unwrap().remove(&16);
        assert!(check_live("x", 16, 32).is_err());
    }
}

/// Runs the self-test kernel and checks every output value.
/// The wide Q8_0 product kernel for rows of `n_in` values, `rows` of them per wave: 1, 2 or 4, with more than 4,096 values 1 or 2.
pub fn mvw_name(n_in: usize, rows: usize) -> String {
    format!(
        "elb_mvw{}r{rows}_q8_0",
        if n_in <= 1024 {
            1
        } else if n_in <= 2048 {
            2
        } else if n_in <= 4096 {
            4
        } else {
            8
        }
    )
}

/// The wide Q6_K product kernel for rows of `n_in` values, `rows` of them per wave: for the two matrices that
/// take a layer's input (1 or 2 rows), or for one matrix of at most 512 values a row (1, 2 or 4 rows).
pub fn mvw_q6_name(n_in: usize, rows: usize, two: bool) -> String {
    format!("elb_mvw{}_q6_k_s{}r{rows}", if two { 2 } else { 1 }, if n_in <= 512 { 1 } else { 4 })
}

/// Times the expert products of one layer for `n_tok` tokens that choose `top` of `n_exp` experts each, with
/// made-up weights: today's kernels on steps of 4 tokens against the wide ones on all tokens at once, and checks
/// that every value is the same.
/// What a kernel launch costs when its work is next to nothing: `n` launches of the Q8_0 quantization of
/// 32 values, one after the other on the stream, then one wait.
pub fn bench_launch(n: usize) -> Result<(), String> {
    let gpu = Gpu::new()?;
    let k = gpu.kernel("elb_quant_q8_0")?;
    let x = gpu.upload(&[0.5f32; 32])?;
    let (q, d) = (gpu.alloc::<i8>(32)?, gpu.alloc::<f32>(1)?);
    for round in 0..5 {
        let start = std::time::Instant::now();
        for _ in 0..n {
            gpu.quant_q8_0(&k, &x, 32, &q, &d)?;
        }
        let queued = start.elapsed().as_secs_f64();
        gpu.sync()?;
        let all = start.elapsed().as_secs_f64();
        println!("run {round}: {n} launches, {:.2} microseconds each ({:.2} to queue one)", 1e6 * all / n as f64, 1e6 * queued / n as f64);
        // the same with a wait after every `per` launches
        for per in [1usize, 3, 10] {
            let start = std::time::Instant::now();
            for i in 0..n {
                gpu.quant_q8_0(&k, &x, 32, &q, &d)?;
                if (i + 1) % per == 0 {
                    gpu.sync()?;
                }
            }
            gpu.sync()?;
            let all = start.elapsed().as_secs_f64();
            println!(
                "   a wait every {per}: {:.2} microseconds a launch, so {:.1} a wait",
                1e6 * all / n as f64,
                (1e6 * all / n as f64 - 1e6 * queued.max(0.0) / n as f64 * 0.0 - 4.0) * per as f64
            );
        }
    }
    Ok(())
}

/// Products of one Q8_0 vector with `k` matrices of `n_out` rows, made-up weights: a launch each against one
/// launch over the matrices end to end, which gives the same rows.
pub fn bench_merge(n_in: usize, n_out: usize, k: usize, n_tok: usize) -> Result<(), String> {
    need(
        n_out.is_multiple_of(16) && n_in.is_multiple_of(32 * Q8G_SEG) && k >= 1 && (1..=16).contains(&n_tok),
        "bench-merge: rows in 16s, inputs in 256s, 1 to 16 tokens",
    )?;
    let gpu = Gpu::new()?;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let rec = n_out / 16 * (n_in / 32) * Q8G_REC;
    let mut w = vec![0u8; k * rec];
    for r in w.chunks_mut(Q8G_REC) {
        r[32..].iter_mut().for_each(|v| *v = next() as u8);
        for h in r[..32].chunks_mut(2) {
            h.copy_from_slice(&crate::quant::f32_to_f16(1e-3 + (next() % 1000) as f32 * 1e-6).to_le_bytes());
        }
    }
    let dw = gpu.upload(&w)?;
    let x: Vec<f32> = (0..n_tok * n_in).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
    let dx = gpu.upload(&x)?;
    let (xq, xd) = (gpu.alloc::<i8>(n_tok * n_in)?, gpu.alloc::<f32>(n_tok * n_in / 32)?);
    gpu.quant_q8_0(&gpu.kernel("elb_quant_q8_0")?, &dx, n_tok * n_in, &xq, &xd)?;
    let (ya, yb) = (gpu.alloc::<f32>(n_tok * k * n_out)?, gpu.alloc::<f32>(n_tok * k * n_out)?);
    const REPS: usize = 2000;
    for round in 0..4 {
        gpu.sync()?;
        let start = std::time::Instant::now();
        for _ in 0..REPS {
            for i in 0..k {
                // matrix i writes rows i * n_out.. of every token
                gpu.mvg_q8_0(&dw.slice(i * rec, rec), n_in, n_out, &xq, &xd, &ya.slice(i * n_out, ya.len - i * n_out), 1.0, 0, n_tok, n_in, k * n_out)?;
            }
        }
        gpu.sync()?;
        let apart = 1e6 * start.elapsed().as_secs_f64() / REPS as f64;
        let start = std::time::Instant::now();
        for _ in 0..REPS {
            gpu.mvg_q8_0(&dw, n_in, k * n_out, &xq, &xd, &yb, 1.0, 0, n_tok, n_in, k * n_out)?;
        }
        gpu.sync()?;
        let merged = 1e6 * start.elapsed().as_secs_f64() / REPS as f64;
        let same = gpu.download(&ya)?.iter().zip(&gpu.download(&yb)?).all(|(a, b)| a.to_bits() == b.to_bits());
        println!(
            "run {round}: {k} launches {apart:.1} microseconds, one launch {merged:.1}, {:.1} less a launch saved; {}",
            (apart - merged) / (k - 1).max(1) as f64,
            if same { "the same bits" } else { "NOT the same bits" }
        );
    }
    Ok(())
}

pub fn bench_q6(n_tok: usize, n_exp: usize) -> Result<(), String> {
    let (n, ff, top) = (2048usize, 512usize, 8usize);
    need(n_exp >= top && n_tok >= 1, "bench-q6: at least 8 experts and 1 token")?;
    let gpu = Gpu::new()?;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mat = ff * (n / 256 * 210);
    need(mat == n * (ff / 256 * 210), "bench-q6: the three matrices have one size")?;
    let slot = 3 * mat;
    let mut w = vec![0u8; n_exp * slot];
    for blk in w.chunks_mut(210) {
        blk[..208].iter_mut().for_each(|v| *v = next() as u8);
        let d = crate::quant::f32_to_f16(1e-4 + (next() % 1000) as f32 * 1e-6).to_le_bytes();
        (blk[208], blk[209]) = (d[0], d[1]);
    }
    let dw = gpu.upload(&w)?;
    // each token chooses `top` distinct experts
    let mut ids = Vec::with_capacity(n_tok * top);
    for _ in 0..n_tok {
        let mut mine: Vec<i32> = Vec::with_capacity(top);
        while mine.len() < top {
            let e = (next() % n_exp as u64) as i32;
            if !mine.contains(&e) {
                mine.push(e);
            }
        }
        ids.extend(mine);
    }
    let n_sel = n_tok * top;
    let acts = |len: usize, next: &mut dyn FnMut() -> u64| -> (Vec<i8>, Vec<f32>) {
        ((0..len).map(|_| next() as i8).collect(), (0..len / 256).map(|_| 0.01 + (next() % 1000) as f32 * 1e-4).collect())
    };
    let (xq, xd) = acts(n_tok * n, &mut next);
    let (hq, hd) = acts(n_sel * ff, &mut next);
    let (dxq, dxd, dhq, dhd) = (gpu.upload(&xq)?, gpu.upload(&xd)?, gpu.upload(&hq)?, gpu.upload(&hd)?);
    let alloc3 = || -> Result<[DevBuf<f32>; 3], String> { Ok([gpu.alloc(n_sel * ff)?, gpu.alloc(n_sel * ff)?, gpu.alloc(n_sel * n)?]) };
    let (old, new) = (alloc3()?, alloc3()?);

    // today's: a list per step of 4 tokens, the experts as the slots of one allocation
    let table = gpu.upload(&[dw.ptr as u64])?;
    let steps: Vec<(usize, usize, DevBuf<i32>)> =
        ids.chunks(4 * top).enumerate().map(|(g, c)| Ok((g * 4, c.len() / top, gpu.upload(&Gpu::uniq_slots(c)?)?))).collect::<Result<_, String>>()?;
    let (k_mv, k_mv2) = (gpu.kernel("elb_mv_q6_k")?, gpu.kernel("elb_mv2_q6_k")?);
    // the wide ones: per expert its address and its selections
    let mut by_exp: Vec<Vec<i32>> = vec![Vec::new(); n_exp];
    ids.iter().enumerate().for_each(|(sel, e)| by_exp[*e as usize].push(sel as i32));
    let used: Vec<usize> = (0..n_exp).filter(|e| !by_exp[*e].is_empty()).collect();
    let addr = gpu.upload(&used.iter().map(|e| dw.ptr as u64 + (e * slot) as u64).collect::<Vec<u64>>())?;
    let (mut span, mut sels) = (Vec::new(), Vec::new());
    for e in &used {
        span.extend([sels.len() as i32, by_exp[*e].len() as i32]);
        sels.extend(&by_exp[*e]);
    }
    let (span, sels) = (gpu.upload(&span)?, gpu.upload(&sels)?);

    let reps = 20;
    let time = |run: &dyn Fn() -> Result<(), String>| -> Result<f64, String> {
        run()?;
        gpu.sync()?;
        let start = std::time::Instant::now();
        for _ in 0..reps {
            run()?;
        }
        gpu.sync()?;
        Ok(1e6 * start.elapsed().as_secs_f64() / reps as f64 / n_tok as f64)
    };
    println!("{n_tok} tokens, {} of {n_exp} experts chosen, {:.1} selections each; microseconds per token", used.len(), n_sel as f64 / used.len() as f64);
    let gu_old = time(&|| {
        for (t0, t, uniq) in &steps {
            let (s0, ns) = (t0 * top, t * top);
            gpu.mv2_q6_k(
                &k_mv2,
                (&table, n_exp),
                uniq,
                ns,
                slot,
                mat,
                &dxq.slice(t0 * n, t * n),
                &dxd.slice(t0 * n / 256, t * n / 256),
                n,
                ff,
                &old[0].slice(s0 * ff, ns * ff),
                &old[1].slice(s0 * ff, ns * ff),
            )?;
        }
        Ok(())
    })?;
    let down_old = time(&|| {
        for (t0, t, uniq) in &steps {
            let (s0, ns) = (t0 * top, t * top);
            gpu.mv_q6_k(
                &k_mv,
                (&table, n_exp),
                uniq,
                ns,
                slot,
                2 * mat,
                &dhq.slice(s0 * ff, ns * ff),
                &dhd.slice(s0 * ff / 256, ns * ff / 256),
                ff,
                n,
                &old[2].slice(s0 * n, ns * n),
            )?;
        }
        Ok(())
    })?;
    println!("  today's, steps of 4:   gate and up {gu_old:6.1}, down {down_old:6.1}, together {:6.1}", gu_old + down_old);
    let want: Vec<Vec<f32>> = old.iter().map(|b| gpu.download(b)).collect::<Result<_, _>>()?;
    let same = |bufs: &[&DevBuf<f32>], at: usize| -> Result<String, String> {
        let mut differ = 0;
        for (i, b) in bufs.iter().enumerate() {
            differ += gpu.download(b)?.iter().zip(&want[at + i]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        }
        Ok(if differ == 0 { "same values".to_string() } else { format!("{differ} VALUES DIFFER") })
    };
    for rows in [1, 2] {
        let k = gpu.kernel(&mvw_q6_name(n, rows, true))?;
        let us = time(&|| gpu.mvw_q6_k(&k, &addr, &span, used.len(), &sels, n_sel, 0, mat, &dxq, &dxd, n, ff, &new[0], Some(&new[1]), rows))?;
        println!("  wide, gate and up, {rows} rows a wave: {us:6.1}, {:.1} times, {}", gu_old / us, same(&[&new[0], &new[1]], 0)?);
    }
    for rows in [1, 2, 4] {
        let k = gpu.kernel(&mvw_q6_name(ff, rows, false))?;
        let us = time(&|| gpu.mvw_q6_k(&k, &addr, &span, used.len(), &sels, n_sel, 2 * mat, mat, &dhq, &dhd, ff, n, &new[2], None, rows))?;
        println!("  wide, down, {rows} rows a wave:        {us:6.1}, {:.1} times, {}", down_old / us, same(&[&new[2]], 2)?);
    }
    Ok(())
}

/// Times the Q8_0 product of `n_tok` tokens with made-up weights, with a row read once per 4 tokens by
/// elb_mv_q8_0 and once per chunk by the wide kernel, and checks that every value is the same.
pub fn bench_mv(n_in: usize, n_out: usize, n_tok: usize) -> Result<(), String> {
    let gpu = Gpu::new()?;
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let n_blk = n_in / 32;
    let mut w = vec![0u8; n_out * n_blk * 34];
    for blk in w.chunks_mut(34) {
        let d = crate::quant::f32_to_f16(0.001 + (next() % 1000) as f32 * 1e-5).to_le_bytes();
        blk[0] = d[0];
        blk[1] = d[1];
        blk[2..].iter_mut().for_each(|v| *v = next() as u8);
    }
    let xq: Vec<i8> = (0..n_tok * n_in).map(|_| next() as i8).collect();
    let xd: Vec<f32> = (0..n_tok * n_blk).map(|_| 0.01 + (next() % 1000) as f32 * 1e-4).collect();
    let (dw, dxq, dxd) = (gpu.upload(&w)?, gpu.upload(&xq)?, gpu.upload(&xd)?);
    let (y_ref, y) = (gpu.alloc::<f32>(n_tok * n_out)?, gpu.alloc::<f32>(n_tok * n_out)?);
    let k_ref = gpu.kernel("elb_mv_q8_0")?;
    let reps = 30;
    let time = |run: &dyn Fn() -> Result<(), String>| -> Result<f64, String> {
        // the card is slow for the first fraction of a second of work
        let warm = std::time::Instant::now();
        while warm.elapsed().as_secs_f64() < 0.3 {
            run()?;
            gpu.sync()?;
        }
        let start = std::time::Instant::now();
        for _ in 0..reps {
            run()?;
        }
        gpu.sync()?;
        Ok(start.elapsed().as_secs_f64() / reps as f64)
    };
    let mac = (n_in * n_out * n_tok) as f64;
    let line = |name: &str, s: f64, same: &str| {
        println!("  {name:<28} {:>9.1} us, {:>6.2} us per token, {:>5.2} e12 products/s{same}", 1e6 * s, 1e6 * s / n_tok as f64, mac / s / 1e12)
    };
    println!("{n_in} -> {n_out}, {n_tok} tokens, weights {:.1} MiB", w.len() as f64 / 1048576.0);
    let s = time(&|| gpu.mv_q8_0_n(&k_ref, &dw, n_in, n_out, &dxq, &dxd, &y_ref, 1.0, n_out / 2, n_tok, n_in, n_out))?;
    line("elb_mv_q8_0, 4 a row read", s, "");
    let want = gpu.download(&y_ref)?;
    for rows in if n_in > 4096 { vec![1, 2] } else { vec![1, 2, 4] } {
        let k = gpu.kernel(&mvw_name(n_in, rows))?;
        for chunk in [4, 16, 32, 64, 256] {
            if chunk > n_tok && chunk != 4 {
                break;
            }
            let s = time(&|| gpu.mvw_q8_0_wide(&k, &dw, n_in, n_out, &dxq, &dxd, &y, 1.0, n_out / 2, n_tok, n_in, n_out, chunk, rows))?;
            let got = gpu.download(&y)?;
            let differ = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            line(
                &format!("wide, {rows} rows, {chunk} tokens"),
                s,
                &if differ == 0 { ", same values".to_string() } else { format!(", {differ} VALUES DIFFER") },
            );
        }
    }
    if let Some(kind) = mvt_kind(n_in, n_out, n_tok) {
        gpu.zero(&y)?;
        let s = time(&|| gpu.mvt_q8_0(kind, &dw, n_in, n_out, &dxq, &dxd, &y, 1.0, n_out / 2, n_tok, n_in, n_out))?;
        let got = gpu.download(&y)?;
        let differ = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        line("matrix instruction", s, &if differ == 0 { ", same values".to_string() } else { format!(", {differ} VALUES DIFFER") });
    } else {
        println!("  the matrix instruction is not used for this product");
    }
    Ok(())
}

pub fn selftest() -> Result<String, String> {
    let gpu = Gpu::new()?;
    let k = gpu.kernel("elb_selftest_scale")?;
    let n = 1_000_003usize;
    let x: Vec<f32> = (0..n).map(|i| (i % 1000) as f32).collect();
    let dx = gpu.upload(&x)?;
    let dy = gpu.alloc::<f32>(n)?;
    gpu.selftest_scale(&k, &dx, &dy, 2.5)?;
    gpu.sync()?;
    let y = gpu.download(&dy)?;
    for (i, (xv, yv)) in x.iter().zip(&y).enumerate() {
        if *yv != 2.5 * *xv {
            return Err(format!("selftest: y[{i}] = {yv}, expected {}", 2.5 * *xv));
        }
    }
    let worst = selftest_shared(&gpu)?;
    Ok(format!("selftest ok: {n} values through elb_selftest_scale; shared products of made-up weights within {worst:.1e} of the host's"))
}

/// The products with regrouped Q8_0 and Q6_K weights, made up: every form gives the same bits, and they are the
/// host's values but for the order of sums. Returns the largest relative RMS error.
fn selftest_shared(gpu: &Gpu) -> Result<f64, String> {
    const N_IN: usize = 2048;
    const TOKENS: usize = 40;
    let mut seed = 1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as u8
    };
    let x: Vec<f32> = (0..TOKENS * N_IN).map(|_| (next() as f32 - 127.5) / 50.0).collect();
    let quantized = quantize_q8_0(&x);
    let (xq, xd) = (gpu.upload(&quantized.q)?, gpu.upload(&quantized.d)?);
    let mut worst = 0f64;
    for fmt in [Format::Q8_0, Format::Q6K] {
        // a: 64 rows, b: 32 rows; as a pair for the gated form a gives its first 32
        let block = fmt.bytes(fmt.block());
        let mut data: Vec<u8> = (0..96 * fmt.bytes(N_IN)).map(|_| next()).collect();
        for blk in data.chunks_exact_mut(block) {
            let scale = f32_to_f16((next() as f32 - 100.0) / 60_000.0).to_le_bytes();
            blk[if fmt == Format::Q6K { 208 } else { 0 }..][..2].copy_from_slice(&scale);
        }
        let mat = |first: usize, n_out: usize| Matrix { data: &data[first * fmt.bytes(N_IN)..][..n_out * fmt.bytes(N_IN)], fmt, n_in: N_IN, n_out };
        let host = |m: &Matrix| -> Vec<f32> {
            let mut y = vec![0f32; TOKENS * m.n_out];
            x.as_chunks::<N_IN>().0.iter().zip(y.chunks_exact_mut(m.n_out)).for_each(|(x, y)| matvec_q8_0(m, x, y));
            y
        };
        let (a, b, gate) = (mat(0, 64), mat(64, 32), mat(0, 32));
        let (want_a, want_b, want_gate) = (host(&a), host(&b), host(&gate));
        let want_glu: Vec<f32> = want_gate.iter().zip(&want_b).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        let (dw, dg) = (gpu.upload(&regroup(&[&a, &b]))?, gpu.upload(&regroup_glu(&gate, &b))?);
        let only_a = dw.slice(0, dw.len / 3 * 2);
        for t in [TOKENS, 3] {
            let (ya, ya2, yb, yg) = (gpu.alloc::<f32>(t * 64)?, gpu.alloc::<f32>(t * 64)?, gpu.alloc::<f32>(t * 32)?, gpu.alloc::<f32>(t * 32)?);
            gpu.mvg_q8_0(&only_a, N_IN, 64, &xq, &xd, &ya, 1.0, 0, t, N_IN, 64)?;
            gpu.mvg_q8_0_parts(&dw, N_IN, &xq, &xd, &[(&ya2, 64, 64), (&yb, 32, 32)], t, N_IN)?;
            gpu.mvg_glu_q8_0(&dg, N_IN, 32, &xq, &xd, &yg, t, N_IN)?;
            gpu.sync()?;
            let (ya, ya2, yb, yg) = (gpu.download(&ya)?, gpu.download(&ya2)?, gpu.download(&yb)?, gpu.download(&yg)?);
            need(ya == ya2, "selftest: the shared products of two launches differ")?;
            if t == TOKENS {
                // the few tokens again, which take another kernel
                let few = gpu.alloc::<f32>(3 * 64)?;
                gpu.mvg_q8_0(&only_a, N_IN, 64, &xq, &xd, &few, 1.0, 0, 3, N_IN, 64)?;
                gpu.sync()?;
                need(gpu.download(&few)? == ya[..3 * 64], "selftest: the shared products of 3 and of 40 tokens differ")?;
            }
            for (got, want) in [(&ya, &want_a), (&yb, &want_b), (&yg, &want_glu)] {
                let sum = |f: &dyn Fn(f64, f64) -> f64| got.iter().zip(want.iter()).map(|(g, w)| f(*g as f64, *w as f64)).sum::<f64>();
                let error = (sum(&|g, w| (g - w).powi(2)) / sum(&|_, w| w * w)).sqrt();
                worst = worst.max(error);
                need(error < 1e-5, &format!("selftest: shared products in {fmt:?}, {t} tokens: relative error {error:.1e}"))?;
            }
        }
    }
    Ok(worst)
}

/// The vision encoder's kernels.
impl Gpu {
    /// elb_v_add(float * x, const float * a, int n)
    pub fn v_add(&self, k: &Kernel, x: &DevBuf<f32>, a: &DevBuf<f32>) -> Result<(), String> {
        need(x.len == a.len && x.len <= i32::MAX as usize, "v_add: size mismatch")?;
        let n = x.len as i32;
        // SAFETY: the parameters of elb_v_add in order, sizes checked above.
        unsafe { self.launch(k, (x.len as u32).div_ceil(256), 256, &args![x.arg(), a.arg(), n]) }
    }

    /// elb_v_norm(const float * x, const float * gain, const float * bias, int d, float eps, float * out)
    /// Rows of `gain.len` values.
    pub fn v_norm(&self, k: &Kernel, x: &DevBuf<f32>, gain: &DevBuf<f32>, bias: &DevBuf<f32>, eps: f32, out: &DevBuf<f32>) -> Result<(), String> {
        let d = gain.len;
        need(d > 0 && bias.len == d && x.len.is_multiple_of(d) && out.len == x.len, "v_norm: size mismatch")?;
        let di = d as i32;
        // SAFETY: the parameters of elb_v_norm in order, sizes checked above.
        unsafe { self.launch(k, (x.len / d) as u32, 256, &args![x.arg(), gain.arg(), bias.arg(), di, eps, out.arg()]) }
    }

    /// elb_v_bias(float * y, const float * b, int n_out, int n, int gelu)
    pub fn v_bias(&self, k: &Kernel, y: &DevBuf<f32>, b: &DevBuf<f32>, gelu: bool) -> Result<(), String> {
        need(b.len > 0 && y.len.is_multiple_of(b.len) && y.len <= i32::MAX as usize, "v_bias: size mismatch")?;
        let (no, n, g) = (b.len as i32, y.len as i32, gelu as i32);
        // SAFETY: the parameters of elb_v_bias in order, sizes checked above.
        unsafe { self.launch(k, (y.len as u32).div_ceil(256), 256, &args![y.arg(), b.arg(), no, n, g]) }
    }

    /// elb_v_add_bias(float * x, const float * y, const float * b, int n_out, int n)
    pub fn v_add_bias(&self, k: &Kernel, x: &DevBuf<f32>, y: &DevBuf<f32>, b: &DevBuf<f32>) -> Result<(), String> {
        need(b.len > 0 && x.len == y.len && x.len.is_multiple_of(b.len) && x.len <= i32::MAX as usize, "v_add_bias: size mismatch")?;
        let (no, n) = (b.len as i32, x.len as i32);
        // SAFETY: the parameters of elb_v_add_bias in order, sizes checked above.
        unsafe { self.launch(k, (x.len as u32).div_ceil(256), 256, &args![x.arg(), y.arg(), b.arg(), no, n]) }
    }

    /// elb_v_split(const float * qkv, const float * bias, const float * cs, float * Q, _Float16 * Kh, _Float16 * Vt, int n)
    /// `n` patches of 16 heads of 72 values; Kh and Vt hold 16 * 80 values for each of n rounded up to 16.
    pub fn v_split(
        &self,
        k: &Kernel,
        qkv: &DevBuf<f32>,
        bias: &DevBuf<f32>,
        cs: &DevBuf<f32>,
        q: &DevBuf<f32>,
        kh: &DevBuf<u16>,
        vt: &DevBuf<u16>,
        n: usize,
    ) -> Result<(), String> {
        let padded = n.next_multiple_of(16) * 16 * 80;
        need(
            n > 0 && qkv.len == n * 3456 && bias.len == 3456 && cs.len == n * 72 && q.len == n * 1152 && kh.len == padded && vt.len == padded,
            "v_split: size mismatch",
        )?;
        need(padded <= u32::MAX as usize, "v_split: too many patches")?;
        let ni = n as i32;
        // SAFETY: the parameters of elb_v_split in order, sizes checked above.
        unsafe { self.launch(k, (padded as u32).div_ceil(256), 256, &args![qkv.arg(), bias.arg(), cs.arg(), q.arg(), kh.arg(), vt.arg(), ni]) }
    }

    /// elb_v_attn(const float * Q, const _Float16 * Kh, const _Float16 * Vt, float * out, int n, float scale)
    pub fn v_attn(&self, k: &Kernel, q: &DevBuf<f32>, kh: &DevBuf<u16>, vt: &DevBuf<u16>, out: &DevBuf<f32>, n: usize) -> Result<(), String> {
        let padded = n.next_multiple_of(16) * 16 * 80;
        need(n > 0 && q.len == n * 1152 && out.len == n * 1152 && kh.len == padded && vt.len == padded, "v_attn: size mismatch")?;
        let (ni, scale) = (n as i32, 1.0 / 72f32.sqrt());
        // SAFETY: the parameters of elb_v_attn in order, sizes checked above.
        unsafe { self.launch(k, (16 * n.div_ceil(8)).div_ceil(32) as u32, 1024, &args![q.arg(), kh.arg(), vt.arg(), out.arg(), ni, scale]) }
    }
}

/// Whether experts can be fetched while products run: `mib` of page-locked host memory copied to the device
/// beside a loop of Q8_0 products that takes about as long, three ways, against one after the other.
pub fn bench_overlap(mib: usize, n_in: usize, n_out: usize, n_tok: usize) -> Result<(), String> {
    let gpu = Gpu::new()?;
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let n_blk = n_in / 32;
    let mut w = vec![0u8; n_out * n_blk * 34];
    for blk in w.chunks_mut(34) {
        let d = crate::quant::f32_to_f16(0.001 + (next() % 1000) as f32 * 1e-5).to_le_bytes();
        blk[0] = d[0];
        blk[1] = d[1];
        blk[2..].iter_mut().for_each(|v| *v = next() as u8);
    }
    let xq: Vec<i8> = (0..n_tok * n_in).map(|_| next() as i8).collect();
    let xd: Vec<f32> = (0..n_tok * n_blk).map(|_| 0.01 + (next() % 1000) as f32 * 1e-4).collect();
    let (dw, dxq, dxd) = (gpu.upload(&w)?, gpu.upload(&xq)?, gpu.upload(&xd)?);
    let y = gpu.alloc::<f32>(n_tok * n_out)?;
    let k_mv = gpu.kernel(&mvw_name(n_in, 2))?;
    let k_fetch = gpu.kernel("elb_fetch")?;
    // the experts of a layer: chunks of 4 MiB
    let (chunk, n) = (4usize << 20, mib / 4);
    let mut src = gpu.pin(n * chunk)?;
    let piece: Vec<u8> = (0..chunk).map(|_| next() as u8).collect();
    for i in 0..n {
        src.write(i * chunk, &piece);
    }
    let dst = gpu.alloc::<u8>(n * chunk)?;
    let (src_off, dst_off) = (gpu.shared::<u64>(n)?, gpu.shared::<u64>(n)?);
    let offs: Vec<(usize, u64)> = (0..n).map(|i| (i * chunk, dst.ptr as u64 + (i * chunk) as u64)).collect();
    let mut side = ptr::null_mut();
    // SAFETY: `side` is where the handle goes.
    check("hipStreamCreate", unsafe { hipStreamCreate(&mut side) })?;

    let products = |reps: usize| -> Result<(), String> {
        (0..reps).try_for_each(|_| gpu.mvw_q8_0_wide(&k_mv, &dw, n_in, n_out, &dxq, &dxd, &y, 1.0, 0, n_tok, n_in, n_out, 64, 2))
    };
    let fetch = |stream: *mut c_void| -> Result<(), String> {
        gpu.stream.set(stream);
        let r = gpu.fetch(&k_fetch, &src, &offs, chunk, &src_off, &dst_off, 4);
        gpu.stream.set(ptr::null_mut());
        r
    };
    let copy = |stream: *mut c_void| {
        // SAFETY: both hold `n * chunk` bytes and outlive the copy: `time` waits for the device after each run.
        check("hipMemcpyAsync", unsafe { hipMemcpyAsync(dst.ptr, src.host as *const c_void, n * chunk, HIP_MEMCPY_HOST_TO_DEVICE, stream) })
    };
    // the best of 5, after a warm run
    let time = |run: &dyn Fn() -> Result<(), String>| -> Result<f64, String> {
        let mut best = f64::MAX;
        for i in 0..6 {
            gpu.sync()?;
            let start = std::time::Instant::now();
            run()?;
            gpu.sync()?;
            if i > 0 {
                best = best.min(start.elapsed().as_secs_f64());
            }
        }
        Ok(best)
    };
    let t_fetch = time(&|| fetch(ptr::null_mut()))?;
    let t_copy = time(&|| copy(ptr::null_mut()))?;
    // products that take about as long as the fetch
    let t_one = time(&|| products(20))? / 20.0;
    let reps = ((t_fetch / t_one) as usize).max(1);
    let t_products = time(&|| products(reps))?;
    println!("{mib} MiB from page-locked memory; {reps} products of {n_in} -> {n_out} over {n_tok} tokens");
    println!("  the fetch by kernel alone        {:>7.1} ms, {:.1} GiB/s", 1e3 * t_fetch, (n * chunk) as f64 / t_fetch / (1u64 << 30) as f64);
    println!("  the copy call alone              {:>7.1} ms, {:.1} GiB/s", 1e3 * t_copy, (n * chunk) as f64 / t_copy / (1u64 << 30) as f64);
    println!("  the products alone               {:>7.1} ms", 1e3 * t_products);
    let line = |name: &str, t: f64, alone: f64| {
        println!(
            "  {name:<32} {:>7.1} ms, {:>5.1} ms saved of the {:.1} ms that the shorter one takes ({:.0}%)",
            1e3 * t,
            1e3 * (alone + t_products - t),
            1e3 * alone.min(t_products),
            100.0 * (alone + t_products - t) / alone.min(t_products)
        );
    };
    line("fetch, then products, one stream", time(&|| fetch(ptr::null_mut()).and_then(|_| products(reps)))?, t_fetch);
    line("fetch on a second stream", time(&|| fetch(side).and_then(|_| products(reps)))?, t_fetch);
    line("copy call on a second stream", time(&|| copy(side).and_then(|_| products(reps)))?, t_copy);
    line("copy call, the same stream", time(&|| copy(ptr::null_mut()).and_then(|_| products(reps)))?, t_copy);
    let got = gpu.download(&dst.slice(0, 64))?;
    need(got == piece[..64], "the copy is not the source")?;
    // SAFETY: the stream was made above, `download` has waited for its work, and nothing uses it after this.
    check("hipStreamDestroy", unsafe { hipStreamDestroy(side) })
}

/// How long the card still counts a buffer after it is freed, and what the card shows when a buffer of the same
/// size is made right after: `mib` at a time, `reps` times. `card` is the card's mem_info_vram_used file.
pub fn bench_free(card: &str, mib: usize, reps: usize) -> Result<(), String> {
    let gpu = Gpu::new()?;
    let used = || std::fs::read_to_string(card).ok().and_then(|t| t.trim().parse::<usize>().ok()).unwrap_or(0) >> 20;
    let make = || -> Result<DevBuf<u8>, String> {
        let b = gpu.alloc::<u8>(mib << 20)?;
        // written, so that the card really holds it
        gpu.fill(&b, 1)?;
        gpu.sync()?;
        Ok(b)
    };
    let base = used();
    println!("the card holds {base} MiB; buffers of {mib} MiB");
    for i in 0..reps {
        let b = make()?;
        let with = used();
        let q = std::time::Instant::now();
        let free_before = card_free();
        let query = q.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        drop(b);
        let call = start.elapsed().as_secs_f64();
        // the same by the runtime's own count of free memory
        let mut by_query = None;
        while start.elapsed().as_secs_f64() < 1.0 {
            if card_free() > free_before + (mib << 19) {
                by_query = Some(start.elapsed().as_secs_f64());
                break;
            }
        }
        println!(
            "  {i}: the runtime's free memory right after the free: +{} MiB; it shows the buffer gone after {} (a query takes {:.1} us)",
            (card_free().saturating_sub(free_before)) >> 20,
            by_query.map_or("more than a second".to_string(), |g| format!("{:.2} ms", 1e3 * g)),
            1e6 * query
        );
        // until the card no longer counts it, at most a second
        let mut gone = None;
        while start.elapsed().as_secs_f64() < 1.0 {
            if used() < with - mib / 2 {
                gone = Some(start.elapsed().as_secs_f64());
                break;
            }
        }
        println!(
            "  {i}: with the buffer {with} MiB; the free call took {:.2} ms; the card gave it up after {}",
            1e3 * call,
            gone.map_or("more than a second".to_string(), |g| format!("{:.2} ms", 1e3 * g))
        );
    }
    // a buffer freed and one of the same size made at once, as a read does with its work buffers
    for i in 0..reps {
        let b = make()?;
        let with = used();
        let top = std::sync::atomic::AtomicUsize::new(0);
        let done = std::sync::atomic::AtomicBool::new(false);
        let next = std::thread::scope(|s| {
            s.spawn(|| {
                while !done.load(std::sync::atomic::Ordering::Relaxed) {
                    top.fetch_max(used(), std::sync::atomic::Ordering::Relaxed);
                }
            });
            drop(b);
            let next = make();
            std::thread::sleep(std::time::Duration::from_millis(20));
            done.store(true, std::sync::atomic::Ordering::Relaxed);
            next
        })?;
        println!("  {i}: freed and made again: the card showed at most {} MiB, {} with one buffer", top.load(std::sync::atomic::Ordering::Relaxed), with);
        drop(next);
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    Ok(())
}

#[cfg(test)]
mod mvs_tests {
    use super::*;

    #[test]
    fn work_list_covers_every_group_once() {
        // 2,048 rows: the scratch memory has room for 128 groups
        let experts = [(0, 8), (3, 16), (4, 17), (7, 1000), (9, 1024), (10, 300)];
        let (work, runs) = Gpu::mvs_work(&experts, 2048);
        let mut groups = std::collections::HashMap::new();
        let mut next = 0;
        for &(first, len) in &runs {
            assert_eq!(first, next);
            let mut at = 0;
            for e in work[4 * first..4 * (first + len)].chunks(4) {
                assert!(e[2] > e[1] && e[2] - e[1] <= 16 && e[3] == at);
                at += e[2] - e[1];
                let g = groups.entry(e[0]).or_insert(0);
                assert_eq!(*g, e[1]);
                *g = e[2];
            }
            assert!(at <= 128);
            next = first + len;
        }
        assert_eq!(next, work.len() / 4);
        for (place, count) in experts {
            assert_eq!(groups[&(place as i32)], count.div_ceil(16) as i32);
        }
    }
}
