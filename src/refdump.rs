//! Reads a reference dump written by tools/dump-ref.cpp.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub struct Dump {
    dir: PathBuf,
    /// file name -> dimensions
    entries: HashMap<String, [usize; 4]>,
    pub tokens: Vec<u32>,
}

/// One dumped f32 tensor as columns of `rows` values (the last dimension that is not 1 counts the columns).
pub struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn col(&self, c: usize) -> &[f32] {
        &self.data[c * self.rows..(c + 1) * self.rows]
    }
}

impl Dump {
    pub fn open(dir: &Path) -> Result<Dump, String> {
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| format!("{}/{name}: {e}", dir.display()));
        let mut entries = HashMap::new();
        for line in read("manifest.txt")?.lines() {
            let f: Vec<&str> = line.split(' ').collect();
            if f.len() < 7 {
                return Err(format!("bad manifest line: {line}"));
            }
            if !["f32", "i32", "f16"].contains(&f[1]) {
                continue;
            }
            let mut dims = [0usize; 4];
            for (d, s) in dims.iter_mut().zip(&f[2..6]) {
                *d = s.parse().map_err(|_| format!("bad manifest line: {line}"))?;
            }
            entries.insert(f[0].to_string(), dims);
        }
        // a per-token directory of a --steps dump has no token list of its own
        let tokens = match read("tokens.txt") {
            Ok(text) => text.split_whitespace().map(|t| t.parse().map_err(|_| "bad tokens.txt".to_string())).collect::<Result<_, _>>()?,
            Err(_) => Vec::new(),
        };
        Ok(Dump { dir: dir.to_path_buf(), entries, tokens })
    }

    /// The per-token directories t0, t1, ... of a dump made with --steps.
    pub fn open_steps(dir: &Path) -> Result<Vec<Dump>, String> {
        let mut steps = Vec::new();
        while dir.join(format!("t{}", steps.len())).is_dir() {
            steps.push(Dump::open(&dir.join(format!("t{}", steps.len())))?);
        }
        if steps.is_empty() {
            return Err(format!("{}: no t0 directory; make the dump with --steps --names all", dir.display()));
        }
        Ok(steps)
    }

    pub fn has(&self, file: &str) -> bool {
        self.entries.contains_key(file)
    }

    /// Loads `<file>` and views it as columns of `rows` values.
    pub fn load(&self, file: &str, rows: usize) -> Result<Tensor, String> {
        let dims = self.entries.get(file).ok_or_else(|| format!("{file} is not in the dump"))?;
        let n: usize = dims.iter().product();
        let bytes = std::fs::read(self.dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
        if bytes.len() != n * 4 || rows == 0 || n % rows != 0 {
            return Err(format!("{file}: {} bytes do not fit dimensions {dims:?} in columns of {rows}", bytes.len()));
        }
        let data = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        Ok(Tensor { rows, cols: n / rows, data })
    }

    /// Loads an i32 tensor as a flat list.
    pub fn load_i32(&self, file: &str) -> Result<Vec<i32>, String> {
        if !self.has(file) {
            return Err(format!("{file} is not in the dump"));
        }
        let bytes = std::fs::read(self.dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
        Ok(bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    /// Loads an f16 tensor as a flat list of f32.
    pub fn load_f16(&self, file: &str) -> Result<Vec<f32>, String> {
        if !self.has(file) {
            return Err(format!("{file} is not in the dump"));
        }
        let bytes = std::fs::read(self.dir.join(file)).map_err(|e| format!("{file}: {e}"))?;
        Ok(bytes.chunks_exact(2).map(|b| crate::quant::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect())
    }

    /// The raw logits of the last token.
    pub fn logits(&self) -> Result<Vec<f32>, String> {
        let bytes = std::fs::read(self.dir.join("logits.bin")).map_err(|e| format!("logits.bin: {e}"))?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }
}
