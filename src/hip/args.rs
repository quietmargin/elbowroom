//! The arguments of a kernel, held against its parameters; and, with ELBOW_CHECK set, what they point at.

use super::memory::{check_live, DevBuf, Pinned};
use super::{need, Gpu, Kernel};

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

/// A parameter of a kernel, from the source the kernels were compiled from (`signatures` in build.rs).
pub(super) struct Param {
    /// the type of the value or of what the pointer points at, as `Plain::KIND`; 'x' is 16 bytes of anything
    kind: u8,
    pointer: bool,
    /// the kernel may write through the pointer
    written: bool,
    /// `__restrict__`: what is written through any pointer of the kernel does not overlap this one
    alone: bool,
}

pub(super) static SIGNATURES: &[(&str, &[Param])] = include!(concat!(env!("OUT_DIR"), "/signatures.rs"));

/// The most parameters of a kernel that `launch` takes.
pub(super) const MAX_ARGS: usize = 32;

/// An argument of a kernel: its value, and what `launch` holds against the kernel's parameter.
#[derive(Clone, Copy)]
pub(super) struct Arg {
    pub(super) value: u64,
    pub(super) kind: u8,
    pub(super) pointer: bool,
    /// size of the memory at a pointer
    pub(super) bytes: usize,
}

/// A pointer to nothing, for a part of a kernel that is not used.
pub(super) const NULL: Arg = Arg { value: 0, kind: 0, pointer: true, bytes: 0 };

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
pub(super) struct Experts<'a> {
    pub(super) addr: &'a DevBuf<u64>,
    pub(super) span: &'a DevBuf<i32>,
    pub(super) sels: &'a DevBuf<i32>,
    pub(super) n_sel: usize,
    pub(super) end: usize,
}

fn in_range(what: &str, list: &[i32], end: usize) -> Result<(), String> {
    match list.iter().position(|&i| i < 0 || i as usize >= end) {
        Some(at) => Err(format!("{what} {} at place {at}, not below {end}", list[at])),
        None => Ok(()),
    }
}

pub(super) trait ToArg {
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
        [$($crate::hip::args::ToArg::to_arg($a)),*]
    };
}
pub(super) use args;

impl Gpu {
    /// Holds the arguments against the parameters of the kernel: how many, and the type of each. With ELBOW_CHECK
    /// set also that nothing the kernel writes overlaps another argument, where its source says so.
    pub(super) fn check_args(&self, k: &Kernel, args: &[Arg]) -> Result<(), String> {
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
    pub(super) fn list<T: Plain + Default>(&self, buf: &DevBuf<T>, n: usize) -> Result<Vec<T>, String> {
        let part = buf.slice(0, n);
        check_live("a list", part.addr(), n * std::mem::size_of::<T>())?;
        self.sync()?;
        self.download(&part)
    }

    /// With ELBOW_CHECK set: the first `n` values of `buf` are indices below `end`.
    pub(super) fn check_range(&self, what: &str, buf: &DevBuf<i32>, n: usize, end: usize) -> Result<(), String> {
        if !self.check {
            return Ok(());
        }
        in_range(what, &self.list(buf, n)?, end)
    }

    /// Every one of `slots` is in an allocation of the bank that is live.
    pub(super) fn check_slots(&self, what: &str, bank: (&DevBuf<u64>, usize), slots: &[i32], slot_bytes: usize) -> Result<(), String> {
        in_range(&format!("{what}: slot"), slots, bank.0.len * bank.1)?;
        let table = self.list(bank.0, slots.iter().map(|&s| s as usize / bank.1 + 1).max().unwrap_or(0))?;
        slots.iter().try_for_each(|&s| check_live(what, table[s as usize / bank.1] + (s as usize % bank.1 * slot_bytes) as u64, slot_bytes))
    }

    /// With ELBOW_CHECK set: a list as `uniq_slots` makes it, every slot in the bank and every selection below `n_sel`.
    pub(super) fn check_uniq(&self, what: &str, bank: (&DevBuf<u64>, usize), uniq: &DevBuf<i32>, n_sel: usize, slot_bytes: usize) -> Result<(), String> {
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
    pub(super) fn check_experts(&self, what: &str, e: Experts, places: std::ops::Range<usize>) -> Result<Vec<usize>, String> {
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
    pub(super) fn check_work(&self, what: &str, e: Experts, work: &[i32], width: usize, most: i32) -> Result<(), String> {
        let places: Vec<i32> = work.chunks(width).map(|w| w[0]).collect();
        in_range(&format!("{what}: expert"), &places, e.addr.len.min(e.span.len / 2))?;
        let counts = self.check_experts(what, e, 0..places.iter().max().map_or(0, |p| *p as usize + 1))?;
        let fits = |w: &[i32]| w[1] >= 0 && w[1] < w[2] && w[2] - w[1] <= most && w[2] as usize <= counts[w[0] as usize].div_ceil(16);
        need(work.chunks(width).all(fits), &format!("{what}: a group outside its expert"))
    }

    /// Copies of `chunk` bytes from `off[i]` * 16 bytes into `src` to `dst[i]` stay in both.
    pub(super) fn check_copies(&self, what: &str, src: &Pinned, off: &[u64], dst: &[u64], chunk: usize) -> Result<(), String> {
        need(off.iter().all(|&o| o as usize <= (src.len - chunk) / 16), &format!("{what}: a chunk outside the page-locked memory"))?;
        dst.iter().try_for_each(|&d| check_live(what, d, chunk))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hip::memory::LIVE;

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
