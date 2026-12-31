//! The whole pass: against llama.cpp's logits, and both against a pass in 64-bit arithmetic.

use super::{argmax, softmax64, step_tokens, Worst};
use crate::forward::{Forward, OnCard};
use crate::gguf::Gguf;
use crate::quant::matvec_q8_0;
use crate::qwen4::forward::GpuForward;
use crate::qwen4::host::HostForward;
use crate::qwen4::model::Model;
use crate::refdump::Dump;
use std::path::Path;

/// The whole forward pass over the tokens of a --steps dump. Nothing comes from the dump but the tokens:
/// every layer reads what the engine's own layers before it wrote. It reports and gives no verdict: llama.cpp's own
/// rounding moves its output as far as the engine's does. `check_exact` holds both against the exact result.
pub fn check_forward(model_path: &str, dump_dir: &str, on_gpu: bool) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let dir = Path::new(dump_dir);
    let steps = Dump::open_steps(dir)?;
    let tokens = step_tokens(dir, steps.len())?;
    let hp = &m.hp;
    let wide = hp.hc * hp.n_embd;
    let mut fwd: Box<dyn Forward + '_> = if on_gpu {
        let mut f = GpuForward::new(&m, steps.len(), 32, false)?;
        f.trace = true;
        Box::new(f)
    } else {
        Box::new(HostForward::new(&m)?)
    };

    println!("{} tokens, one decode each; relative RMS error of the residual streams after a layer and of the head,", steps.len());
    println!("then the next-token distribution against llama.cpp's (its logits are rebuilt from its head values)");
    println!("token   layer 0  layer 9 layer 19 layer 29 layer 39     head        KL   top token: engine, llama.cpp");
    let output = m.output()?;
    let mut per_layer = vec![0f32; hp.n_layer];
    let (mut kl_sum, mut kl_max, mut same_top) = (0f64, 0f64, 0);
    let mut last = (Vec::new(), 0f64);
    for (d, &token) in steps.iter().zip(&tokens) {
        let out = fwd.step(token, true)?;
        let mut errs = Vec::with_capacity(hp.n_layer);
        for (il, res) in out.layers.iter().enumerate() {
            let mut w = Worst::default();
            w.add(res, &d.load(&format!("l_last-{il}.bin"), wide)?.data);
            per_layer[il] = per_layer[il].max(w.0);
            errs.push(w.0);
        }
        let want_head = d.load("result_norm.bin", hp.n_embd)?;
        let mut head = Worst::default();
        head.add(&out.head, &want_head.data);
        let mut want = vec![0f32; hp.n_vocab];
        matvec_q8_0(&output, &want_head.data, &mut want);
        let logits = out.logits.ok_or("no logits")?;
        let (p, q) = (softmax64(&want), softmax64(&logits));
        let kl: f64 = p.iter().zip(&q).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-300)).ln()).sum();
        let (a, b) = (argmax(&logits), argmax(&want));
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        same_top += (a == b) as usize;
        let shown: Vec<String> = [0, 9, 19, 29, 39].iter().filter(|il| **il < hp.n_layer).map(|il| format!("{:8.1e}", errs[*il])).collect();
        println!("{token:6} {} {:8.1e}  {kl:8.1e}   {a} ({:.3}), {b} ({:.3}){}", shown.join(" "), head.0, q[a], p[b], if a == b { "" } else { "  DIFFERENT" });
        last = (logits, kl);
    }
    let worst = (0..hp.n_layer).max_by(|a, b| per_layer[*a].total_cmp(&per_layer[*b])).unwrap();
    println!("worst layer over all tokens: {:.1e} after layer {worst}", per_layer[worst]);
    let n = steps.len();
    println!("KL(llama.cpp || engine): mean {:.2e}, largest {kl_max:.2e}; same top token on {same_top} of {n}", kl_sum / n as f64);

    // the last token against the logits llama.cpp wrote itself
    let want: Vec<f32> =
        std::fs::read(dir.join("logits.bin")).map_err(|e| format!("logits.bin: {e}"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    if want.len() != last.0.len() {
        return Err("logits.bin does not match the vocabulary".into());
    }
    let mut w = Worst::default();
    w.add(&last.0, &want);
    println!("last token against llama.cpp's own logits: relative error {:.1e}, top token {} and {}", w.0, argmax(&last.0), argmax(&want));
    Ok(())
}

/// `check_exact` fails when the engine is further from the f64 pass than this many times llama.cpp's distance, over
/// the tokens of text, after layer 0 or as the mean over the layers. Prompts of 30 to 90 tokens gave at most 1.022 and
/// 1.102. With faults put in on purpose, a decay in the delta-net 1% off gave 1.13 or more after layer 0. A fault that
/// first shows in a later layer drowns in the rounding of the layers before it: the checks in `layers` are for that.
/// An image's rows have no limit: llama.cpp reads them as one batch, which rounds otherwise.
const MAX_FIRST: f64 = 1.1;
const MAX_MEAN: f64 = 1.25;
/// Fewer tokens of text give no verdict: 20 of them once gave a mean of 1.326, and 68 and 92 with the same image 1.01.
const MIN_TEXT: usize = 30;

/// What one contender of `check_exact` has for one cell: the streams after each layer and the head's input.
/// A part it does not have is empty.
#[derive(Default, Clone)]
struct Got {
    layers: Vec<Vec<f32>>,
    head: Vec<f32>,
}

fn floats(path: &Path) -> Vec<f32> {
    std::fs::read(path).map_or(Vec::new(), |b| b.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

/// Row `col` of a dump tensor of `of` rows of `wide` values; a tensor with one row holds the last one.
fn dump_row(all: &[f32], wide: usize, col: usize, of: usize) -> Vec<f32> {
    if all.len() == of * wide {
        all[col * wide..(col + 1) * wide].to_vec()
    } else if all.len() == wide && col + 1 == of {
        all.to_vec()
    } else {
        Vec::new()
    }
}

/// How far llama.cpp was from the f64 pass on one prompt, so that `check_exact` can do without llama.cpp and its dump.
/// The files are tests/exact/<quant>.txt, one line per token.
struct Reference {
    tokens: Vec<u32>,
    /// the length of the streams after the last layer in the f64 pass: another model file gives other ones
    lengths: Vec<f64>,
    /// per token and layer the relative RMS distance of llama.cpp
    distances: Vec<Vec<f64>>,
}

impl Reference {
    const HEAD: &str = "# How far llama.cpp was from the pass in 64-bit arithmetic, written by check-exact --save.
# Per line: the token, the length of the exact streams after the last layer, and llama.cpp's distance after each layer.
";

    fn parse(text: &str, n_layer: usize) -> Result<Reference, String> {
        let mut r = Reference { tokens: Vec::new(), lengths: Vec::new(), distances: Vec::new() };
        for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.starts_with('#') && !l.is_empty()) {
            let bad = || format!("line {} of the reference is not a token, a length and {n_layer} distances", i + 1);
            let (token, rest) = line.split_once(' ').ok_or_else(bad)?;
            let mut values: Vec<f64> = rest.split(' ').map(|v| v.parse().map_err(|_| bad())).collect::<Result<_, _>>()?;
            if values.len() != n_layer + 1 || values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
                return Err(bad());
            }
            r.tokens.push(token.parse().map_err(|_| bad())?);
            r.lengths.push(values.remove(0));
            r.distances.push(values);
        }
        Ok(r)
    }

    fn text(&self) -> String {
        let mut out = Self::HEAD.to_string();
        for ((token, length), distances) in self.tokens.iter().zip(&self.lengths).zip(&self.distances) {
            out += &format!("{token} {length:.9e}");
            for d in distances {
                out += &format!(" {d:.3e}");
            }
            out.push('\n');
        }
        out
    }
}

/// llama.cpp and the engine against the forward pass in f64 (`exact::Exact`), on a --steps dump of dump-ref
/// (with `batch_dir`, also a dump of the same prompt decoded as one batch) or on a dump of dump-image.
/// Nothing comes from a dump but the tokens and the image's rows. It fails when the engine is clearly further from
/// the f64 pass than llama.cpp, see `MAX_FIRST`. In place of the dump it takes a file of `Reference`, which `save`
/// writes from a dump of text.
pub fn check_exact(model_path: &str, dump_dir: &str, batch_dir: Option<&str>, save: Option<&str>, llama_rounding: bool, on_gpu: bool) -> Result<(), String> {
    use crate::{math64::Rounding, qwen4::exact::Exact};
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let hp = &m.hp;
    let (n, wide) = (hp.n_embd, hp.hc * hp.n_embd);
    let dir = Path::new(dump_dir);

    let reference = if dir.is_file() {
        let text = std::fs::read_to_string(dir).map_err(|e| format!("{dump_dir}: {e}"))?;
        Some(Reference::parse(&text, hp.n_layer).map_err(|e| format!("{dump_dir}: {e}"))?)
    } else {
        None
    };
    if reference.is_some() && (batch_dir.is_some() || save.is_some() || llama_rounding) {
        return Err("--batch, --save and --llama-rounding need a dump, not a reference file".into());
    }

    // the decodes: a token, or an image of nx by ny rows
    let image_dump = dir.join("items.txt").exists();
    if save.is_some() && (image_dump || llama_rounding) {
        return Err("--save takes a dump of text, without --llama-rounding".into());
    }
    let items: Vec<(u32, usize, usize)> = if let Some(r) = &reference {
        r.tokens.iter().map(|t| (*t, 0, 0)).collect()
    } else if image_dump {
        let text = std::fs::read_to_string(dir.join("items.txt")).map_err(|e| format!("items.txt: {e}"))?;
        text.lines()
            .map(|l| {
                let f: Vec<usize> = l.split(' ').skip(1).filter_map(|f| f.parse().ok()).collect();
                match (l.starts_with("img"), f.as_slice()) {
                    (true, [nx, ny, _]) => Ok((0, *nx, *ny)),
                    (false, [t]) => Ok((*t as u32, 0, 0)),
                    _ => Err(format!("items.txt: bad line {l}")),
                }
            })
            .collect::<Result<_, _>>()?
    } else {
        let text = std::fs::read_to_string(dir.join("tokens.txt")).map_err(|e| format!("tokens.txt: {e}"))?;
        text.split_whitespace().map(|t| t.parse().map(|t| (t, 0, 0)).map_err(|_| "bad tokens.txt".to_string())).collect::<Result<_, _>>()?
    };
    let rows = floats(&dir.join("rows.bin"));
    // per cell: its part of the prompt (before an image, the image, after it), its decode, its row in the decode
    let mut cells = Vec::new();
    let mut part = 0;
    for (i, item) in items.iter().enumerate() {
        if item.1 > 0 {
            cells.extend((0..item.1 * item.2).map(|r| (1, i, r)));
            part = 2;
        } else {
            cells.push((part, i, 0));
        }
    }

    let rounding = if llama_rounding { Rounding::Llama } else { Rounding::None };
    let start = std::time::Instant::now();
    let mut exact = Exact::new(&m, rounding)?;
    let mut want = Vec::with_capacity(cells.len());
    for item in &items {
        if item.1 > 0 {
            want.extend(exact.image(&rows, item.1, item.2)?);
        } else {
            want.push(exact.step(item.0, true)?);
        }
    }
    println!(
        "{} cells in f64 in {:.0} s; {}",
        cells.len(),
        start.elapsed().as_secs_f64(),
        if llama_rounding {
            "rounded where llama.cpp rounds (8-bit inputs of quantized products, BF16 inputs, f16 keys and values)"
        } else {
            "nothing rounded but the stored weights"
        }
    );

    let rel = |a: &[f32], b: &[f64]| -> f64 {
        let err: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum();
        (err / b.iter().map(|y| y * y).sum::<f64>().max(1e-300)).sqrt()
    };
    let lengths: Vec<f64> = want.iter().map(|w| w.layers.last().map_or(0.0, |l| l.iter().map(|y| y * y).sum::<f64>().sqrt())).collect();
    if let Some(r) = &reference {
        // the same file and the same arithmetic give the same numbers but for the order of sums
        if let Some(c) = (0..cells.len()).find(|c| (lengths[*c] / r.lengths[*c] - 1.0).abs() > 1e-6) {
            return Err(format!("{dump_dir} is of another model file, or `exact` works otherwise than when it was written: token {} differs", c + 1));
        }
    }

    let mut all: Vec<(String, Vec<Got>)> = Vec::new();
    // llama.cpp, as the dump has it
    if reference.is_none() {
        let mut fork = Vec::with_capacity(cells.len());
        for (i, item) in items.iter().enumerate() {
            let d = dir.join(format!("t{i}"));
            let count = (item.1 * item.2).max(1);
            let layers: Vec<Vec<f32>> = (0..hp.n_layer).map(|il| floats(&d.join(format!("l_last-{il}.bin")))).collect();
            let head = floats(&d.join("result_norm.bin"));
            fork.extend((0..count).map(|r| Got { layers: layers.iter().map(|l| dump_row(l, wide, r, count)).collect(), head: dump_row(&head, n, r, count) }));
        }
        all.push((if image_dump { "llama.cpp: text a token a decode, the image one batch" } else { "llama.cpp: a token a decode" }.to_string(), fork));
    }
    if let Some(b) = batch_dir {
        let b = Path::new(b);
        let layers: Vec<Vec<f32>> = (0..hp.n_layer).map(|il| floats(&b.join(format!("l_last-{il}.bin")))).collect();
        let head = floats(&b.join("result_norm.bin"));
        let count = cells.len();
        all.push((
            "llama.cpp: one batch".to_string(),
            (0..count).map(|r| Got { layers: layers.iter().map(|l| dump_row(l, wide, r, count)).collect(), head: dump_row(&head, n, r, count) }).collect(),
        ));
    }
    // the engine's host reference, and the card
    let mut host = HostForward::new(&m)?;
    let mut got = Vec::with_capacity(cells.len());
    for item in &items {
        if item.1 > 0 {
            got.extend(host.image(&rows, item.1, item.2)?.into_iter().map(|s| Got { layers: s.layers, head: s.head }));
        } else {
            let s = host.step(item.0, false)?;
            got.push(Got { layers: s.layers, head: s.head });
        }
    }
    all.push(("the engine on the host (f32)".to_string(), got));
    if on_gpu {
        let mut f = GpuForward::new(&m, cells.len() + 64, 32, false)?;
        f.trace = true;
        let mut got = Vec::with_capacity(cells.len());
        for item in &items {
            if item.1 > 0 {
                f.read_image(&rows, item.1, item.2)?;
                let layers = std::mem::take(&mut f.trace_rows);
                got.extend(
                    (0..item.1 * item.2).map(|r| Got { layers: layers.iter().map(|l| dump_row(l, wide, r, item.1 * item.2)).collect(), head: Vec::new() }),
                );
            } else {
                let s = f.step(item.0, true)?;
                got.push(Got { layers: s.layers, head: s.head });
            }
        }
        all.push(("the engine on the card".to_string(), got));
    }

    let shown: Vec<usize> = [0, 1, 2, 3, 9, 19, 29, 38, 39].into_iter().filter(|il| *il < hp.n_layer).collect();
    let output = m.output()?;
    println!("relative RMS distance from the f64 pass, the root mean square over the cells and (second line) the largest;");
    println!("KL is KL(f64 pass || contender), the contender's logits made from its head values as llama.cpp makes them");
    println!("{:54} cells {}     head  mean KL  same top", "", shown.iter().map(|il| format!("layer {il:2}")).collect::<Vec<_>>().join(" "));
    for (name, got) in &all {
        println!("{name}");
        for (p, part) in [if image_dump { "text before the image" } else { "text" }, "the image's rows", "text after the image"].iter().enumerate() {
            let mine: Vec<usize> = (0..cells.len()).filter(|c| cells[*c].0 == p).collect();
            if mine.is_empty() {
                continue;
            }
            // per column: the distances of the cells that have the part
            let col = |f: &dyn Fn(usize) -> Option<f64>| -> (String, String) {
                let d: Vec<f64> = mine.iter().filter_map(|c| f(*c)).collect();
                if d.is_empty() {
                    return ("       -".into(), "       -".into());
                }
                (format!("{:8.1e}", (d.iter().map(|x| x * x).sum::<f64>() / d.len() as f64).sqrt()), format!("{:8.1e}", d.iter().fold(0f64, |m, x| m.max(*x))))
            };
            let mut cols: Vec<(String, String)> =
                shown.iter().map(|&il| col(&|c| got[c].layers.get(il).filter(|l| l.len() == wide).map(|l| rel(l, &want[c].layers[il])))).collect();
            cols.push(col(&|c| Some(&got[c].head).filter(|h| h.len() == n).map(|h| rel(h, &want[c].head))));
            let (mut kl_sum, mut kl_n, mut same) = (0f64, 0usize, 0usize);
            for &c in &mine {
                let (Some(exact_logits), true) = (&want[c].logits, got[c].head.len() == n) else { continue };
                let mut y = vec![0f32; hp.n_vocab];
                matvec_q8_0(&output, &got[c].head, &mut y);
                let max = exact_logits.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
                let e: Vec<f64> = exact_logits.iter().map(|v| (v - max).exp()).collect();
                let sum: f64 = e.iter().sum();
                let q = softmax64(&y);
                kl_sum += e.iter().zip(&q).filter(|(a, _)| **a > 0.0).map(|(a, b)| a / sum * (a / sum / b.max(1e-300)).ln()).sum::<f64>();
                kl_n += 1;
                same += (argmax(&y) == e.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |m| m.0)) as usize;
            }
            let kl = if kl_n > 0 { format!("{:8.1e}  {same} of {kl_n}", kl_sum / kl_n as f64) } else { "       -".into() };
            println!("  {part:52} {:5} {} {kl}", mine.len(), cols.iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join(" "));
            println!("  {:52} {:5} {}", "", "", cols.iter().map(|c| c.1.as_str()).collect::<Vec<_>>().join(" "));
        }
    }
    if llama_rounding {
        // this pass rounds as llama.cpp does, which is no fair ground for a verdict
        return Ok(());
    }

    // llama.cpp's distance per cell and layer; none where the dump lacks the part
    let theirs: Vec<Vec<Option<f64>>> = match &reference {
        Some(r) => r.distances.iter().map(|d| d.iter().map(|x| Some(*x)).collect()).collect(),
        None => {
            let of_cell = |(got, want): (&Got, &crate::qwen4::exact::ExactStep)| {
                got.layers.iter().zip(&want.layers).map(|(g, w)| (g.len() == wide).then(|| rel(g, w).max(1e-12))).collect()
            };
            all[0].1.iter().zip(&want).map(of_cell).collect()
        }
    };
    if let Some(file) = save {
        let distances = theirs.iter().map(|d| d.iter().copied().collect::<Option<Vec<f64>>>()).collect::<Option<Vec<_>>>();
        let r = Reference { tokens: items.iter().map(|i| i.0).collect(), lengths, distances: distances.ok_or("the dump lacks layers")? };
        std::fs::write(file, r.text()).map_err(|e| format!("{file}: {e}"))?;
        println!("wrote {file}");
    }
    println!("the engine's distance over llama.cpp's, geometric mean over the cells:");
    let mut failed = false;
    for (name, got) in all.iter().filter(|(name, _)| !name.starts_with("llama.cpp")) {
        // per layer, the mean of the ratio's logarithm over the cells of text or over an image's rows
        let log_ratios = |image: bool| -> Vec<f64> {
            let of_layer = |il: usize| {
                let logs: Vec<f64> = (0..cells.len())
                    .filter(|c| (cells[*c].0 == 1) == image)
                    .filter_map(|c| {
                        let (mine, theirs) = (got[c].layers.get(il)?, (*theirs[c].get(il)?)?);
                        (mine.len() == wide).then(|| (rel(mine, &want[c].layers[il]).max(1e-12) / theirs).ln())
                    })
                    .collect();
                (!logs.is_empty()).then(|| logs.iter().sum::<f64>() / logs.len() as f64)
            };
            (0..hp.n_layer).filter_map(of_layer).collect()
        };
        let mean = |r: &[f64]| (r.iter().sum::<f64>() / r.len() as f64).exp();
        let text = log_ratios(false);
        if text.len() != hp.n_layer {
            return Err(format!("{name}: only {} of {} layers can be compared", text.len(), hp.n_layer));
        }
        let (first, all_layers) = (text[0].exp(), mean(&text));
        println!("  {name:30} text: after layer 0 {first:.3} (limit {MAX_FIRST}), mean over the layers {all_layers:.3} (limit {MAX_MEAN})");
        // not `>`, so that a NaN fails
        failed |= !(first <= MAX_FIRST && all_layers <= MAX_MEAN);
        let rows = log_ratios(true);
        if !rows.is_empty() {
            println!("  {:30} the image's rows, no limit: {:.3}, {:.3}", "", rows[0].exp(), mean(&rows));
        }
    }
    let n_text = cells.iter().filter(|c| c.0 != 1).count();
    if n_text < MIN_TEXT {
        return Err(format!("check-exact: no verdict on {n_text} tokens of text, it takes {MIN_TEXT}"));
    }
    if failed {
        return Err("check-exact FAILED".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Reference;

    #[test]
    fn a_reference_survives_writing_and_reading() {
        let r = Reference { tokens: vec![7, 248053], lengths: vec![12.5, 3.25e4], distances: vec![vec![1.5e-3, 0.25], vec![2.5e-2, 1.0]] };
        let back = Reference::parse(&r.text(), 2).unwrap();
        assert_eq!((back.tokens, back.lengths, back.distances), (r.tokens, r.lengths, r.distances));
    }

    #[test]
    fn a_damaged_reference_is_refused() {
        for bad in ["7 1.0 0.1", "7 1.0 0.1 0.2 0.3", "7 1.0 0.1 NaN", "7 1.0 0.1 0", "x 1.0 0.1 0.2", "7"] {
            assert!(Reference::parse(bad, 2).is_err(), "{bad}");
        }
    }
}
