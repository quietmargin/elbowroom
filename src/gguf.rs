//! GGUF reader: header, metadata, tensor table, read-only mmap of every shard.
//! The file is outside input: every length and offset is checked before use.

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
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

unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}

impl Mmap {
    pub fn open(path: &Path) -> Result<Mmap, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = file.metadata().map_err(|e| format!("{}: {e}", path.display()))?.len();
        let len = usize::try_from(len).map_err(|_| "file too large")?;
        if len == 0 {
            return Err(format!("{}: empty file", path.display()));
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(format!("{}: mmap failed: {}", path.display(), std::io::Error::last_os_error()));
        }
        Ok(Mmap { ptr, len, file })
    }

    /// The whole file. Pages are read from disk when they are first touched. If the file is cut short while it is
    /// mapped, reading past its new end kills the program (SIGBUS).
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    /// Lets the system drop the whole pages of a range from memory. A later read brings them back from disk.
    fn release(&self, start: usize, end: usize) {
        let (start, end) = (start.next_multiple_of(PAGE), end.min(self.len) & !(PAGE - 1));
        if start >= end {
            return;
        }
        // hints: a failure costs memory, nothing else. The mapping goes first, mapped pages are not dropped
        unsafe {
            madvise((self.ptr as *mut u8).add(start) as *mut c_void, end - start, MADV_DONTNEED);
            posix_fadvise(self.file.as_raw_fd(), start as i64, (end - start) as i64, POSIX_FADV_DONTNEED);
        }
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        unsafe { munmap(self.ptr, self.len) };
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(Vec<u8>),
    /// Array of integers of any width, widened.
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Strs(Vec<Vec<u8>>),
    /// Arrays of bools or of arrays. Not used by the files this engine reads.
    Other(Vec<Value>),
}

impl Value {
    /// For integers of any width; None for a negative one.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U64(v) => Some(v),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(v) => Some(v),
            _ => None,
        }
    }
    /// None also for a string that is not UTF-8.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(v) => std::str::from_utf8(v).ok(),
            _ => None,
        }
    }
    pub fn summary(&self) -> String {
        match self {
            Value::U64(v) => v.to_string(),
            Value::I64(v) => v.to_string(),
            Value::F64(v) => v.to_string(),
            Value::Bool(v) => v.to_string(),
            Value::Str(v) => {
                let s = String::from_utf8_lossy(v);
                if s.chars().count() > 80 {
                    format!("{:?}... ({} bytes)", s.chars().take(80).collect::<String>(), v.len())
                } else {
                    format!("{s:?}")
                }
            }
            Value::Ints(v) => format!("[{} ints] {:?}", v.len(), &v[..v.len().min(8)]),
            Value::Floats(v) => format!("[{} floats] {:?}", v.len(), &v[..v.len().min(8)]),
            Value::Strs(v) => format!("[{} strings]", v.len()),
            Value::Other(v) => format!("[{} values]", v.len()),
        }
    }
}

pub struct TensorInfo {
    pub name: String,
    /// GGUF order: dims[0] is the row length.
    pub dims: Vec<u64>,
    pub ty: u32,
    pub shard: usize,
    /// Byte offset in the shard file.
    pub offset: usize,
    pub size: usize,
}

impl TensorInfo {
    /// The name of the tensor's type, such as "Q8_0".
    pub fn type_name(&self) -> &'static str {
        type_info(self.ty).expect("a file with an unknown type is refused when it is opened").0
    }
}

pub struct Gguf {
    pub paths: Vec<PathBuf>,
    pub meta: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    maps: Vec<Mmap>,
    index: HashMap<String, usize>,
}

/// (name, values per block, bytes per block) of a ggml tensor type.
pub fn type_info(ty: u32) -> Option<(&'static str, u64, u64)> {
    Some(match ty {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        _ => return None,
    })
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len());
        let end = end.ok_or_else(|| format!("truncated file: need {n} bytes at offset {}", self.pos))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn len(&mut self) -> Result<usize, String> {
        usize::try_from(self.u64()?).map_err(|_| "length does not fit in memory".to_string())
    }
    fn string(&mut self) -> Result<&'a [u8], String> {
        let n = self.len()?;
        self.take(n)
    }

    fn scalar(&mut self, ty: u32) -> Result<Value, String> {
        Ok(match ty {
            0 => Value::U64(self.take(1)?[0] as u64),
            1 => Value::I64(self.take(1)?[0] as i8 as i64),
            2 => Value::U64(u16::from_le_bytes(self.take(2)?.try_into().unwrap()) as u64),
            3 => Value::I64(i16::from_le_bytes(self.take(2)?.try_into().unwrap()) as i64),
            4 => Value::U64(self.u32()? as u64),
            5 => Value::I64(self.u32()? as i32 as i64),
            6 => Value::F64(f32::from_le_bytes(self.take(4)?.try_into().unwrap()) as f64),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?.to_vec()),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            _ => return Err(format!("unknown GGUF value type {ty}")),
        })
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value, String> {
        if ty != 9 {
            return self.scalar(ty);
        }
        if depth > 4 {
            return Err("GGUF arrays nested too deep".into());
        }
        let et = self.u32()?;
        let n = self.len()?;
        // every element takes at least one byte, so this bounds the allocation
        if n > self.buf.len() - self.pos {
            return Err(format!("array of {n} elements does not fit in the file"));
        }
        Ok(match et {
            0..=5 | 10 | 11 => {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(match self.scalar(et)? {
                        Value::U64(x) => i64::try_from(x).map_err(|_| "integer does not fit in i64")?,
                        Value::I64(x) => x,
                        _ => unreachable!("these types are integers"),
                    });
                }
                Value::Ints(v)
            }
            6 | 12 => {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    match self.scalar(et)? {
                        Value::F64(x) => v.push(x),
                        _ => unreachable!("these types are floats"),
                    }
                }
                Value::Floats(v)
            }
            8 => {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.string()?.to_vec());
                }
                Value::Strs(v)
            }
            _ => {
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Other(v)
            }
        })
    }
}

/// The shard paths of a split model, given any path named `<base>-NNNNN-of-MMMMM.gguf`.
fn shard_paths(first: &Path) -> Result<Vec<PathBuf>, String> {
    let name = first.file_name().and_then(|n| n.to_str()).ok_or("bad model path")?;
    let parts = name.strip_suffix(".gguf").and_then(|stem| {
        let (rest, total) = stem.rsplit_once("-of-")?;
        let (base, idx) = rest.rsplit_once('-')?;
        let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
        (digits(idx) && digits(total)).then(|| (base, total.parse::<u32>().expect("five digits fit")))
    });
    let Some((base, total)) = parts else {
        return Ok(vec![first.to_path_buf()]);
    };
    if total == 0 || total > 1000 {
        return Err(format!("{name}: bad shard count {total}"));
    }
    Ok((1..=total).map(|i| first.with_file_name(format!("{base}-{i:05}-of-{total:05}.gguf"))).collect())
}

impl Gguf {
    /// Lets the system drop `data`, a part of a mapped shard, from memory; it stays readable, from disk.
    pub fn release(&self, data: &[u8]) {
        let at = data.as_ptr() as usize;
        for map in &self.maps {
            let base = map.ptr as usize;
            if at >= base && at < base + map.len {
                map.release(at - base, at - base + data.len());
            }
        }
    }

    /// Opens a model. For a split model pass any shard: all of them are opened.
    pub fn open(path: &Path) -> Result<Gguf, String> {
        let paths = shard_paths(path)?;
        let mut g = Gguf { paths: paths.clone(), meta: BTreeMap::new(), tensors: Vec::new(), maps: Vec::new(), index: HashMap::new() };
        for (shard, p) in paths.iter().enumerate() {
            let map = Mmap::open(p)?;
            g.parse_shard(shard, map.bytes()).map_err(|e| format!("{}: {e}", p.display()))?;
            g.maps.push(map);
        }
        if let Some(n) = g.meta.get("split.count").and_then(Value::as_u64) {
            if n as usize != paths.len() {
                return Err(format!("split.count is {n} but {} shards were found by name", paths.len()));
            }
        }
        Ok(g)
    }

    fn parse_shard(&mut self, shard: usize, buf: &[u8]) -> Result<(), String> {
        let mut c = Cursor { buf, pos: 0 };
        if c.take(4)? != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let n_tensors = c.len()?;
        let n_kv = c.len()?;

        let mut align = 32u64;
        for _ in 0..n_kv {
            let key = String::from_utf8(c.string()?.to_vec()).map_err(|_| "metadata key is not UTF-8")?;
            let ty = c.u32()?;
            let value = c.value(ty, 0).map_err(|e| format!("key {key}: {e}"))?;
            if key == "general.alignment" {
                align = value.as_u64().filter(|a| a.is_power_of_two()).ok_or("bad general.alignment")?;
            }
            // the first shard carries the model metadata; later shards repeat only the split keys
            self.meta.entry(key).or_insert(value);
        }

        if n_tensors > (buf.len() - c.pos) / 24 {
            return Err(format!("tensor count {n_tensors} does not fit in the file"));
        }
        let mut infos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = String::from_utf8(c.string()?.to_vec()).map_err(|_| "tensor name is not UTF-8")?;
            let nd = c.u32()?;
            if nd > 4 {
                return Err(format!("tensor {name}: {nd} dimensions"));
            }
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let ty = c.u32()?;
            let rel = c.u64()?;
            infos.push((name, dims, ty, rel));
        }

        let data_start = (c.pos as u64).div_ceil(align) * align;
        for (name, dims, ty, rel) in infos {
            let (tname, block, block_bytes) = type_info(ty).ok_or_else(|| format!("tensor {name}: unknown type {ty}"))?;
            let n = dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or_else(|| format!("tensor {name}: size overflow"))?;
            let row = dims.first().copied().unwrap_or(1);
            if row % block != 0 {
                return Err(format!("tensor {name}: row length {row} is not a multiple of the {tname} block size {block}"));
            }
            let size = (n / block).checked_mul(block_bytes).ok_or_else(|| format!("tensor {name}: size overflow"))?;
            let offset = data_start.checked_add(rel).ok_or_else(|| format!("tensor {name}: offset overflow"))?;
            if rel % align != 0 {
                return Err(format!("tensor {name}: offset {rel} is not aligned to {align}"));
            }
            if offset.checked_add(size).is_none_or(|end| end > buf.len() as u64) {
                return Err(format!("tensor {name}: data [{offset}, +{size}) is outside the file"));
            }
            if self.index.insert(name.clone(), self.tensors.len()).is_some() {
                return Err(format!("tensor {name}: duplicate name"));
            }
            self.tensors.push(TensorInfo { name, dims, ty, shard, offset: offset as usize, size: size as usize });
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// The bytes as the file has them, in its mapping.
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.maps[t.shard].bytes()[t.offset..t.offset + t.size]
    }

    /// Checks that no two tensors of a shard overlap. Returns the bytes of tensor data per shard.
    pub fn check_layout(&self) -> Result<Vec<usize>, String> {
        let mut total = vec![0usize; self.tensors.iter().map(|t| t.shard + 1).max().unwrap_or(0)];
        let mut order: Vec<&TensorInfo> = self.tensors.iter().collect();
        order.sort_by_key(|t| (t.shard, t.offset));
        for w in order.windows(2) {
            if w[0].shard == w[1].shard && w[0].offset + w[0].size > w[1].offset {
                return Err(format!("tensors {} and {} overlap", w[0].name, w[1].name));
            }
        }
        for t in &self.tensors {
            total[t.shard] += t.size;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &mut Vec<u8>, text: &str) {
        v.extend_from_slice(&(text.len() as u64).to_le_bytes());
        v.extend_from_slice(text.as_bytes());
    }

    /// Two metadata keys and two tensors (F32 [4], Q8_0 [32, 2]).
    fn sample() -> Vec<u8> {
        let mut v = b"GGUF".to_vec();
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&2u64.to_le_bytes());
        v.extend_from_slice(&2u64.to_le_bytes());
        s(&mut v, "general.architecture");
        v.extend_from_slice(&8u32.to_le_bytes());
        s(&mut v, "qwen4exp");
        s(&mut v, "list");
        v.extend_from_slice(&9u32.to_le_bytes());
        v.extend_from_slice(&5u32.to_le_bytes());
        v.extend_from_slice(&3u64.to_le_bytes());
        for x in [1i32, -2, 3] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        s(&mut v, "a");
        v.extend_from_slice(&1u32.to_le_bytes());
        v.extend_from_slice(&4u64.to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        s(&mut v, "b");
        v.extend_from_slice(&2u32.to_le_bytes());
        v.extend_from_slice(&32u64.to_le_bytes());
        v.extend_from_slice(&2u64.to_le_bytes());
        v.extend_from_slice(&8u32.to_le_bytes());
        v.extend_from_slice(&32u64.to_le_bytes());
        v.resize(v.len().div_ceil(32) * 32 + 32 + 68, 7);
        v
    }

    fn parse(buf: &[u8]) -> Result<Gguf, String> {
        let mut g = Gguf { paths: vec![], meta: BTreeMap::new(), tensors: vec![], maps: vec![], index: HashMap::new() };
        g.parse_shard(0, buf)?;
        Ok(g)
    }

    #[test]
    fn reads_a_small_file() {
        let buf = sample();
        let g = parse(&buf).unwrap();
        assert_eq!(g.meta["general.architecture"].as_str(), Some("qwen4exp"));
        assert_eq!(g.meta["list"], Value::Ints(vec![1, -2, 3]));
        let b = g.tensor("b").unwrap();
        assert_eq!((b.dims.as_slice(), b.size, b.offset + b.size), (&[32u64, 2][..], 68, buf.len()));
        assert_eq!(g.tensor("a").unwrap().size, 16);
        g.check_layout().unwrap();
    }

    #[test]
    fn rejects_every_truncation_without_panic() {
        let buf = sample();
        for n in 0..buf.len() {
            assert!(parse(&buf[..n]).is_err(), "accepted a file cut at {n}");
        }
    }

    #[test]
    fn rejects_damaged_lengths_without_panic() {
        let buf = sample();
        for at in 0..buf.len() - 68 {
            let mut bad = buf.clone();
            bad[at] = 0xFF;
            let _ = parse(&bad);
        }
    }

    #[test]
    fn finds_shards_by_name() {
        let p = shard_paths(Path::new("/m/x-00002-of-00003.gguf")).unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p[0], Path::new("/m/x-00001-of-00003.gguf"));
        assert_eq!(shard_paths(Path::new("/m/x.gguf")).unwrap().len(), 1);
    }
}
