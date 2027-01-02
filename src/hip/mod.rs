//! Thin binding to the HIP C API: load the kernel code object, allocate, copy, launch.
//! Kernel arguments are packed by hand, in one wrapper function per kernel. `launch` holds their number and types
//! against the kernel's parameters, which build.rs reads from the source.
//!
//! Here are the card, its kernels and `launch`. The wrappers are in files named as those of `kernels/`.
//!
//! This folder is the only place besides `system/file.rs` that may use `unsafe`. The wrappers check the sizes of the buffers
//! they are given. What they cannot check, and their callers answer for:
//! - a `Kernel` is the one the wrapper names: one with other parameters is refused, one with the same is not;
//! - a view (`DevBuf::slice`, `Shared::dev`) is not used after the buffer it looks into is gone (*);
//! - slots, addresses, cells and other indices that lie in device or shared memory are in range (*);
//! - a buffer that a kernel writes is not passed to it a second time under another name (*);
//! - the host leaves shared and page-locked memory alone while a kernel that uses it may still run.
//!
//! With ELBOW_CHECK set those marked (*) are checked before every launch, which is slow.
#![allow(unsafe_code)]

mod args;
mod attention;
mod bench;
mod engram;
mod expert_products;
mod experts;
mod ffi;
mod gdn;
mod hc;
mod memory;
mod nano_attention;
mod nano_experts;
mod nano_gdp;
mod nano_streams;
mod nano_vision;
mod pages;
mod products;
mod vision;

pub use args::Plain;
pub use bench::{bench_free, bench_launch, bench_merge, bench_mv, bench_overlap, bench_q6, selftest};
pub use expert_products::{mvw_q6_name, MVS_MIN};
pub use hc::LayerOut;
pub use memory::{allocated, free_waits, pci_address, take_peak, DevBuf, Pinned, Ring, Shared, RING};
pub use nano_attention::*;
pub use nano_experts::*;
pub use nano_gdp::*;
pub use nano_streams::{PartIn, NS_STREAMS, NS_WEIGHTS, NS_WIDTH};
pub use nano_vision::*;
pub use products::{regroup, regroup_glu};

use args::{Arg, Param, MAX_ARGS, SIGNATURES};
use ffi::{
    hipDeviceSynchronize, hipExtModuleLaunchKernel, hipGetErrorString, hipInit, hipModuleGetFunction, hipModuleLaunchKernel, hipModuleLoadData,
    hipModuleUnload, HIP_EXT_ANY_ORDER_LAUNCH,
};
use products::{Fl, Mvg, Mvt};
use std::ffi::{c_void, CStr, CString};
use std::ptr;

static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.co"));

fn need(ok: bool, msg: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(msg.to_string())
    }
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
    /// the kernels of `mvg_q8_0` for weights from Q8_0, Q6_K and Q5_K, made at the first call
    mvg: [std::cell::RefCell<Option<Mvg>>; 3],
    /// ELBOW_NO_OVERLAP is set: a step's expert products wait for the copies, see `overlap`
    overlap_off: bool,
    /// the launches do not wait for the ones before them, see `unordered`
    any_order: std::cell::Cell<bool>,
    /// the stream of the launches; null is the default one. Only `bench_overlap` sets another.
    stream: std::cell::Cell<*mut c_void>,
}

/// A kernel of the engine's code object. It must not be launched after its `Gpu` is dropped, which unloads the code.
pub struct Kernel {
    func: *mut c_void,
    name: &'static str,
    params: &'static [Param],
}

/// Tokens one step can take.
pub const T_MAX: usize = RING - 1;

/// Tokens one wide step can take, see `GpuForward::step_wide`.
pub const WIDE_MAX: usize = 256;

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

    /// Looks a kernel up by its name in `kernels/`.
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

    /// Prints the kernel profile per `per` (rounds, say) and starts it over, with the call times.
    pub fn take_profile(&self, per: f64) {
        self.print_profile(per);
        self.reset_profile();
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
}
