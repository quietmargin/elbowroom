//! The image encoder, and prompts with an image.

use super::{argmax, softmax64, Worst};
use crate::forward::{Forward, OnCard};
use crate::gguf::Gguf;
use crate::hip::Gpu;
use crate::quant::matvec_q8_0;
use crate::qwen4::attn::{self, AttnState};
use crate::qwen4::engram::{self, EngramState};
use crate::qwen4::forward::GpuForward;
use crate::qwen4::host::HostForward;
use crate::qwen4::model::Model;
use crate::refdump::Dump;
use std::path::Path;

/// The vision encoder on the host against a dump of llama.cpp's (`tools/dump-vision.cpp`), tensor by tensor.
/// Each tensor is the encoder's own, so an error early on shows in all that follow; with `from_dump` every
/// tensor is replaced by the dump's after it is compared, so each line is one piece alone.
pub fn check_vision(mmproj: &str, image: &str, dump_dir: &str, rounding: crate::qwen4::vision::Rounding, from_dump: bool) -> Result<(), String> {
    use crate::image;
    use crate::qwen4::vision;
    let g = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&g)?;
    let vis = vision::Vision::from_gguf(&g)?;
    let dump = Dump::open(Path::new(dump_dir))?;
    let img = image::decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = prep.target_size(img.w, img.h);
    let px = prep.normalize(&image::resize(&img, w, h));
    println!("{w} x {h} pixels, {} rows; rounding: {rounding:?}{}", prep.tokens(w, h), if from_dump { "; every tensor continues from the dump" } else { "" });
    println!("{:18} {:>12} {:>12}", "tensor", "rel. RMS", "largest");

    let start = std::time::Instant::now();
    let mut failure = None;
    let mut compared = 0;
    let mut tap = |name: &str, got: &mut [f32]| {
        let file = format!("{name}.bin");
        if !dump.has(&file) || failure.is_some() {
            return;
        }
        let want = match dump.load(&file, 1) {
            Ok(t) => t.data,
            Err(e) => return failure = Some(e),
        };
        if want.len() != got.len() {
            return failure = Some(format!("{name}: {} values, the dump has {}", got.len(), want.len()));
        }
        let err: f64 = got.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        let largest = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("{name:18} {:12.3e} {largest:12.3e}", (err / norm.max(1e-30)).sqrt());
        compared += 1;
        if from_dump {
            got.copy_from_slice(&want);
        }
    };
    vis.encode(&px, w, h, rounding, &mut tap)?;
    if let Some(e) = failure {
        return Err(e);
    }
    if compared == 0 {
        return Err(format!("{dump_dir}: no tensor of the encoder is in the dump"));
    }
    println!("{compared} tensors compared, encoded in {:.1} s", start.elapsed().as_secs_f64());
    Ok(())
}

/// Mistral 5 Nano's image encoder in 64-bit arithmetic against a dump of llama.cpp's (`tools/dump-vision.cpp`), as `check_vision`.
pub fn check_nano_vision(mmproj: &str, image: &str, dump_dir: &str, rounding: crate::nano::vision::Rounding, from_dump: bool) -> Result<(), String> {
    use crate::nano::vision::Vision;
    let g = Gguf::open(Path::new(mmproj))?;
    let vis = Vision::open(&g)?;
    let dump = Dump::open(Path::new(dump_dir))?;
    let img = crate::image::decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = vis.prep.target_size(img.w, img.h);
    println!(
        "{} x {} to {w} x {h} pixels, {} rows; rounding: {rounding:?}{}",
        img.w,
        img.h,
        vis.prep.rows(w, h),
        if from_dump { "; every tensor continues from the dump" } else { "" }
    );
    println!("{:18} {:>12} {:>12}", "tensor", "rel. RMS", "largest");
    let mut compared = 0;
    let mut compare = |name: &str, got: &mut [f64]| -> Result<(), String> {
        let file = format!("{name}.bin");
        if !dump.has(&file) {
            return Ok(());
        }
        let want = dump.load(&file, 1)?.data;
        if want.len() != got.len() {
            return Err(format!("{name}: {} values, the dump has {}", got.len(), want.len()));
        }
        let off = || got.iter().zip(&want).map(|(a, b)| (a - *b as f64).abs());
        let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        println!("{name:18} {:12.3e} {:12.3e}", (off().map(|d| d * d).sum::<f64>() / norm.max(1e-30)).sqrt(), off().fold(0.0, f64::max));
        compared += 1;
        if from_dump {
            got.iter_mut().zip(&want).for_each(|(a, b)| *a = *b as f64);
        }
        Ok(())
    };
    let px = vis.prep.pixels(&img, w, h);
    // the dump has them channel by channel
    let mut planes: Vec<f64> = (0..3).flat_map(|c| px.iter().skip(c).step_by(3).map(|v| *v as f64)).collect();
    compare("inp_raw", &mut planes)?;
    let mut failed = Ok(());
    let start = std::time::Instant::now();
    vis.encode(&px, w, h, rounding, &mut |name, got| {
        if failed.is_ok() {
            failed = compare(name, got);
        }
    })?;
    failed?;
    if compared == 0 {
        return Err(format!("{dump_dir}: no tensor of the encoder is in the dump"));
    }
    println!("{compared} tensors compared, encoded in {:.1} s", start.elapsed().as_secs_f64());
    Ok(())
}

/// The largest relative RMS that passes for a piece of Mistral 5 Nano's encoder alone.
const NANO_PIECE_MAX_RMS: f64 = 0.003;

/// Mistral 5 Nano's image encoder on the card against the one on the host with the same roundings: each piece from the host's
/// values, which has to agree, then the whole, whose differences this encoder makes larger from layer to layer; and its time.
/// `time_only` leaves the host out, which takes minutes for a large image.
pub fn check_nano_vision_gpu(mmproj: &str, image: &str, time_only: bool) -> Result<(), String> {
    use crate::nano::{gpu_vision::GpuVision, vision};
    let g = Gpu::new()?;
    let file = Gguf::open(Path::new(mmproj))?;
    let vis = vision::Vision::open(&file)?;
    let img = crate::image::decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = vis.prep.target_size(img.w, img.h);
    let px = vis.prep.pixels(&img, w, h);
    println!("{} x {} to {w} x {h} pixels, {} rows", img.w, img.h, vis.prep.rows(w, h));
    let on_card = GpuVision::new(&g, &file, &vis)?;
    println!("{} MiB of card memory while it works, besides the weights", GpuVision::work_bytes(&vis, w, h) >> 20);
    let mut want = std::collections::HashMap::new();
    if !time_only {
        vis.encode(&px, w, h, vision::Rounding::Llama, &mut |name, x| {
            if ["pre_ln", "attn_out", "ffn_out", "layer_out", "final"].iter().any(|n| name.starts_with(n)) {
                want.insert(name.to_string(), x.iter().map(|v| *v as f32).collect::<Vec<f32>>());
            }
        })?;
    }
    let mut worst = (0f64, String::new());
    for alone in [true, false].into_iter().filter(|_| !time_only) {
        println!("{}", if alone { "each piece from the host's values:" } else { "the whole encoder:" });
        on_card.encode(
            &g,
            &vis,
            &px,
            w,
            h,
            &mut || Ok(()),
            Some(&mut |name: &str, got: &[f32]| {
                let want = want.get(name).ok_or_else(|| format!("{name}: the host has none"))?;
                let err: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
                let rel = (err / norm.max(1e-30)).sqrt();
                if got.len() != want.len() {
                    return Err(format!("{name}: {} values, the host has {}", got.len(), want.len()));
                }
                // `max` would drop a NaN
                if alone && (rel.is_nan() || rel > worst.0) {
                    worst = (rel, name.to_string());
                }
                if !alone || !name.starts_with("layer_out") {
                    println!("  {name:14} {rel:10.2e}");
                }
                Ok(alone.then(|| want.clone()))
            }),
        )?;
    }
    let mut best = f64::MAX;
    let mut first = Vec::new();
    for i in 0..3 {
        let start = std::time::Instant::now();
        let rows = on_card.encode(&g, &vis, &px, w, h, &mut || Ok(()), None)?;
        best = best.min(start.elapsed().as_secs_f64());
        if i == 0 {
            first = rows;
        } else if first != rows {
            return Err("two runs of the encoder gave other bits".to_string());
        }
    }
    println!("encoded on the card in {:.0} ms (best of 3, the same bits each time)", best * 1e3);
    if time_only {
        return Ok(());
    }
    println!("worst piece: {} with {:.1e}", worst.1, worst.0);
    if worst.0.is_nan() || worst.0 > NANO_PIECE_MAX_RMS {
        return Err(format!("a piece of the encoder on the card is too far from the host's: {} {:.1e}, at most {NANO_PIECE_MAX_RMS} passes", worst.1, worst.0));
    }
    Ok(())
}

/// The blocks of the vision encoder that `check_vision_gpu` takes apart.
const PIECE_LAYERS: [usize; 3] = [0, 13, 26];

/// The largest relative RMS of a tensor in `check_vision_gpu` that passes; 0.01 is usual.
const VISION_MAX_RMS: f64 = 0.03;

/// The vision encoder on the GPU against the host's with the kernels' rounding, tensor by tensor, and its time.
pub fn check_vision_gpu(mmproj: &str, image: &str, dumps: &[String]) -> Result<(), String> {
    use crate::image;
    use crate::qwen4::{gpu_vision::GpuVision, vision};
    let g = Gpu::new()?;
    let file = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&file)?;
    let vis = vision::Vision::from_gguf(&file)?;
    let img = image::decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = prep.target_size(img.w, img.h);
    let px = prep.normalize(&image::resize(&img, w, h));
    println!("{w} x {h} pixels, {} rows", prep.tokens(w, h));

    let before = crate::hip::allocated();
    let start = std::time::Instant::now();
    let gv = GpuVision::new(&g, &file, &vis)?;
    g.sync()?;
    println!("weights on the card in {:.2} s, {} MiB", start.elapsed().as_secs_f64(), (crate::hip::allocated() - before) >> 20);

    let mut want = std::collections::HashMap::new();
    vis.encode(&px, w, h, vision::Rounding::Matrix, &mut |name: &str, x: &mut [f32]| {
        let detail = PIECE_LAYERS.iter().any(|l| name.ends_with(&format!("-{l}")));
        if name == "inp_pos_emb" || name == "final" || name.starts_with("layer_out-") || detail {
            want.insert(name.to_string(), x.to_vec());
        }
    })?;
    // single pieces of a few blocks, each from the host's values
    let order = vision::patch_order(w / vis.patch, h / vis.patch);
    for l in PIECE_LAYERS {
        let pieces = gv.check_block(&g, &vis, l, &order, &want)?;
        println!("block {l:2} piece by piece: {}", pieces.iter().map(|(n, r)| format!("{n} {r:.1e}")).collect::<Vec<_>>().join(", "));
    }
    println!("the whole encoder:");
    println!("{:18} {:>12} {:>12}", "tensor", "rel. RMS", "largest");
    let mut worst = 0f64;
    let mut tap = |name: &str, got: &[f32]| {
        let Some(want) = want.get(name) else { return };
        let err: f64 = got.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let norm: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
        let largest = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let rel = (err / norm.max(1e-30)).sqrt();
        // `max` would drop a NaN
        worst = if rel.is_nan() || rel > worst { rel } else { worst };
        println!("{name:18} {rel:12.3e} {largest:12.3e}");
    };
    gv.encode(&g, &vis, &px, w, h, &mut || Ok(()), Some(&mut tap))?;

    // the time without reading tensors back: the best of three
    let mut best = f64::MAX;
    let mut first = Vec::new();
    for i in 0..3 {
        let start = std::time::Instant::now();
        let rows = gv.encode(&g, &vis, &px, w, h, &mut || Ok(()), None)?;
        best = best.min(start.elapsed().as_secs_f64());
        if i == 0 {
            first = rows;
        } else if first != rows {
            return Err("two runs of the encoder gave other bits".to_string());
        }
    }
    println!("encoded on the card in {:.0} ms (best of 3, the same bits each time); worst relative RMS {worst:.1e}", best * 1e3);
    if worst.is_nan() || worst > VISION_MAX_RMS {
        return Err(format!("the encoder on the card is too far from the host's: relative RMS {worst:.1e}, at most {VISION_MAX_RMS} passes"));
    }
    for dir in dumps {
        let theirs = Dump::open(Path::new(dir))?.load("final.bin", 1)?.data;
        if theirs.len() != first.len() {
            return Err(format!("{dir}: final.bin has {} values, the encoder gave {}", theirs.len(), first.len()));
        }
        let err: f64 = first.iter().zip(&theirs).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let norm: f64 = theirs.iter().map(|b| (*b as f64).powi(2)).sum();
        println!("final rows against {dir}: relative RMS {:.2e}", (err / norm.max(1e-30)).sqrt());
    }
    Ok(())
}

/// The rows the engine's own encoder makes of an image file, with their grid: columns and rows.
pub fn encode_image(mmproj: &str, image: &str) -> Result<(Vec<f32>, usize, usize), String> {
    use crate::image;
    use crate::qwen4::{gpu_vision::GpuVision, vision};
    let g = Gpu::new()?;
    let file = Gguf::open(Path::new(mmproj))?;
    let prep = image::Prep::from_gguf(&file)?;
    let vis = vision::Vision::from_gguf(&file)?;
    let img = image::decode(&std::fs::read(image).map_err(|e| format!("{image}: {e}"))?)?;
    let (w, h) = prep.target_size(img.w, img.h);
    let px = prep.normalize(&image::resize(&img, w, h));
    let rows = GpuVision::new(&g, &file, &vis)?.encode(&g, &vis, &px, w, h, &mut || Ok(()), None)?;
    Ok((rows, w / (2 * vis.patch), h / (2 * vis.patch)))
}

/// A prompt with an image through the trunk against a dump from tools/dump-image: text tokens one at a time, the
/// image's rows in one step. `rows`: the rows to read in place of the dump's own (llama.cpp's encoder's).
pub fn check_image(model_path: &str, dump_dir: &str, on_gpu: bool, rows: Option<Vec<f32>>) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let wide = check_image_pass(&m, dump_dir, on_gpu, rows.clone(), false, true, false)?;
    if on_gpu {
        check_image_pass(&m, dump_dir, on_gpu, rows.clone(), false, false, true)?;
        // the image's rows a few at a time must leave the same bits behind as all at once
        let steps = check_image_pass(&m, dump_dir, on_gpu, rows, true, false, false)?;
        let mut differ = 0;
        for ((name, a), (_, b)) in wide.iter().zip(&steps) {
            let n = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len());
            if n > 0 {
                println!("{name}: {n} of {} values differ between reading the image at once and in steps", a.len());
                differ += 1;
            }
        }
        println!(
            "reading the image at once and in steps of {} rows: {} parts of the state, {}",
            crate::hip::T_MAX,
            wide.len(),
            if differ == 0 { "the same bits in all".to_string() } else { format!("{differ} differ") }
        );
        if differ > 0 {
            return Err("check-image FAILED".into());
        }
    }
    Ok(())
}

/// Tokens of the reply `check_image` prints after a prompt read with the engine's own rows.
const REPLY: usize = 80;

/// One pass of `check_image`. Returns what the pass left behind on the device, see `GpuForward::state`.
fn check_image_pass(
    m: &Model,
    dump_dir: &str,
    on_gpu: bool,
    rows: Option<Vec<f32>>,
    steps: bool,
    print: bool,
    timed: bool,
) -> Result<Vec<(String, Vec<f32>)>, String> {
    let hp = &m.hp;
    let dir = Path::new(dump_dir);
    let wide = hp.hc * hp.n_embd;
    let items = std::fs::read_to_string(dir.join("items.txt")).map_err(|e| format!("items.txt: {e}"))?;
    let items: Vec<Vec<&str>> = items.lines().map(|l| l.split(' ').collect()).collect();
    let own = rows.is_some();
    let rows = match rows {
        Some(r) => r,
        None => std::fs::read(dir.join("rows.bin")).map_err(|e| format!("rows.bin: {e}"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
    };
    let cells: usize = items.iter().map(|i| if i[0] == "img" { i[3].parse().unwrap_or(0) } else { 1 }).sum();
    let mut mtp = false;
    let mut host = if on_gpu { None } else { Some(HostForward::new(m)?) };
    let mut gpu = if on_gpu {
        let mut f = GpuForward::new(m, cells + 64 + REPLY, 32, false)?;
        f.trace = print;
        // the draft block sees every row too
        mtp = f.enable_mtp(cells + 64 + REPLY).is_ok();
        Some(f)
    } else {
        None
    };
    macro_rules! say {
        ($($a:tt)*) => {
            if print {
                println!($($a)*);
            }
        };
    }
    say!("{} decodes, {cells} cells; relative RMS error of the residual streams after a layer and of the head,", items.len());
    say!("then the next-token distribution against llama.cpp's (its logits are rebuilt from its head values)");
    say!("decode   layer 0  layer 9 layer 19 layer 29 layer 39     head        KL   top token: engine, llama.cpp");
    let output = m.output()?;
    let shown = |errs: &[f32]| [0, 9, 19, 29, 39].iter().filter(|il| **il < errs.len()).map(|il| format!("{:8.1e}", errs[*il])).collect::<Vec<_>>().join(" ");
    let (mut kl_sum, mut n_text, mut same_top, mut after) = (0f64, 0usize, 0usize, false);
    let (mut worst_before, mut worst_image, mut worst_after) = (0f32, 0f32, 0f32);
    let mut last = Vec::new();
    for (i, item) in items.iter().enumerate() {
        let d = Dump::open(&dir.join(format!("t{i}")))?;
        let num = |s: &str| s.parse::<usize>().map_err(|_| format!("items.txt: bad line {}", i + 1));
        if item[0] == "img" {
            let (nx, ny) = (num(item[1])?, num(item[2])?);
            if rows.len() != nx * ny * hp.n_embd {
                return Err(format!("{} values of rows for an image of {nx} by {ny}", rows.len()));
            }
            // per layer the streams of all rows
            let layers: Vec<Vec<f32>> = match (&mut host, &mut gpu) {
                (Some(f), _) => {
                    let steps = f.image(&rows, nx, ny)?;
                    (0..hp.n_layer).map(|il| steps.iter().flat_map(|s| s.layers[il].iter().copied()).collect()).collect()
                }
                (_, Some(f)) => {
                    let start = std::time::Instant::now();
                    if steps {
                        f.read_image_as(&rows, nx, ny, true)?;
                    } else {
                        f.read_image(&rows, nx, ny)?;
                    }
                    f.gpu().sync()?;
                    if timed {
                        let s = start.elapsed().as_secs_f64();
                        println!("the image's {} rows through the trunk in {:.2} s, {:.0} rows/s (32 expert slots a layer, experts not page-locked: not the server's settings)", nx * ny, s, (nx * ny) as f64 / s);
                    }
                    std::mem::take(&mut f.trace_rows)
                }
                _ => unreachable!("one of the two is made above"),
            };
            let mut errs = Vec::new();
            for (il, res) in layers.iter().enumerate() {
                let name = format!("l_last-{il}.bin");
                if !d.has(&name) {
                    continue;
                }
                // llama.cpp works the last layer out only for rows whose logits are asked for: none of an image's
                let want = std::fs::metadata(dir.join(format!("t{i}")).join(&name)).map_or(0, |f| f.len());
                if want == 0 || res.len() as u64 * 4 != want {
                    continue;
                }
                let mut w = Worst::default();
                w.add(res, &d.load(&name, wide)?.data);
                errs.push(w.0);
            }
            worst_image = errs.iter().fold(worst_image, |m, e| m.max(*e));
            say!("image {nx}x{ny} {}{}", shown(&errs), if errs.is_empty() { "(no layers in the dump, or none traced)" } else { "" });
            after = true;
            continue;
        }
        let token = num(item[1])? as u32;
        if !print {
            if let Some(f) = gpu.as_mut() {
                f.step(token, false)?;
            }
            continue;
        }
        let out = match (&mut host, &mut gpu) {
            (Some(f), _) => f.step(token, true)?,
            (_, Some(f)) => f.step(token, true)?,
            _ => unreachable!("one of the two is made above"),
        };
        let mut errs = Vec::with_capacity(hp.n_layer);
        for (il, res) in out.layers.iter().enumerate() {
            let mut w = Worst::default();
            w.add(res, &d.load(&format!("l_last-{il}.bin"), wide)?.data);
            errs.push(w.0);
        }
        let worst = errs.iter().fold(0f32, |m, e| m.max(*e));
        if after {
            worst_after = worst_after.max(worst);
        } else {
            worst_before = worst_before.max(worst);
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
        n_text += 1;
        same_top += (a == b) as usize;
        say!("{token:6} {} {:8.1e}  {kl:8.1e}   {a} ({:.3}), {b} ({:.3}){}", shown(&errs), head.0, q[a], p[b], if a == b { "" } else { "  DIFFERENT" });
        last = logits;
    }
    let state = match &gpu {
        Some(f) => f.state()?,
        None => Vec::new(),
    };
    if !print {
        return Ok(state);
    }
    println!(
        "worst layer of a text token before the image {worst_before:.1e}, of the image's rows {worst_image:.1e}, of a text token after it {worst_after:.1e}"
    );
    println!("KL(llama.cpp || engine): mean {:.2e}; same top token on {same_top} of {n_text}", kl_sum / n_text.max(1) as f64);
    let want: Vec<f32> =
        std::fs::read(dir.join("logits.bin")).map_err(|e| format!("logits.bin: {e}"))?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    if want.len() != last.len() {
        return Err("logits.bin does not match the vocabulary".into());
    }
    let mut w = Worst::default();
    w.add(&last, &want);
    println!("last token against llama.cpp's own logits: relative error {:.1e}, top token {} and {}", w.0, argmax(&last), argmax(&want));
    if let Some(f) = gpu.as_mut().filter(|_| mtp) {
        // the draft block after an image: its first draft against the trunk's own next token
        let top = argmax(&last) as u32;
        let drafts = f.draft(top, 3)?;
        let next = argmax(&f.step(top, true)?.logits.ok_or("no logits")?);
        println!("after token {top} the draft block gives {drafts:?}, the trunk {next}");
        if own {
            // what the engine says of the picture, greedy
            let tok = crate::tokenizer::Tokenizer::from_gguf(m.g)?;
            let (mut text, mut t) = (tok.piece(top), next as u32);
            for _ in 0..REPLY {
                text.extend(tok.piece(t));
                t = argmax(&f.step(t, true)?.logits.ok_or("no logits")?) as u32;
            }
            println!("the engine's reply, {} tokens, greedy: {}", REPLY + 1, String::from_utf8_lossy(&text).escape_debug());
        }
    }
    // no verdict on these figures: llama.cpp decodes an image in one batch, which differs from its own token by token
    // decoding by as much as the engine does. `check_exact` judges the whole, --attn and --engram the pieces
    Ok(state)
}

/// The engram on the rows of a dump from tools/dump-image made with every tensor: the streams that enter come
/// from the dump, the token window and the convolution history are the engine's own.
pub fn check_image_engram(model_path: &str, dump_dir: &str) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let hp = &m.hp;
    let dir = Path::new(dump_dir);
    let il = hp.ple_layer;
    let (n, wide) = (hp.n_embd, hp.hc * hp.n_embd);
    let w = m.engram()?;
    let mut st = EngramState::new(hp);
    let items = std::fs::read_to_string(dir.join("items.txt")).map_err(|e| format!("items.txt: {e}"))?;
    println!("decode, row    table rows    gate    gated    conv   (relative RMS error)");
    for (i, item) in items.lines().enumerate() {
        let d = Dump::open(&dir.join(format!("t{i}")))?;
        let f: Vec<&str> = item.split(' ').collect();
        let (token, count) = if f[0] == "img" { (hp.ple_image, f[3].parse().unwrap_or(0)) } else { (f[1].parse().unwrap_or(0), 1) };
        let res = d.load(&format!("l_last-{}.bin", il - 1), wide)?;
        let (emb, gate) = (d.load("ple_embd.bin", n)?, d.load(&format!("ple_gate-{il}.bin"), hp.hc)?);
        let (gated, conv) = (d.load(&format!("ple_gated_value-{il}.bin"), wide)?, d.load(&format!("ple_conv_out-{il}.bin"), wide)?);
        for r in 0..count {
            let out = engram::step(hp, &w, &mut st, token, res.col(r));
            let mut worst = [Worst::default(); 4];
            worst[0].add(&out.emb, emb.col(r));
            worst[1].add(&out.gate, gate.col(r));
            worst[2].add(&out.gated, gated.col(r));
            worst[3].add(&out.conv_out, conv.col(r));
            if count == 1 || r < 6 || worst.iter().any(|x| x.0 > 1e-5) {
                println!("{i:3} {r:4}   {}", worst.iter().map(|x| format!("{:8.1e}", x.0)).collect::<Vec<_>>().join(" "));
            }
        }
    }
    Ok(())
}

/// Every sparse attention layer on the rows of a dump from tools/dump-image made with every tensor: the layer
/// input comes from the dump; positions, keys, values and indexer keys are the engine's own.
pub fn check_image_attn(model_path: &str, dump_dir: &str) -> Result<(), String> {
    let g = Gguf::open(Path::new(model_path))?;
    let m = Model::new(&g)?;
    let hp = &m.hp;
    let dir = Path::new(dump_dir);
    let items = std::fs::read_to_string(dir.join("items.txt")).map_err(|e| format!("items.txt: {e}"))?;
    let items: Vec<Vec<usize>> = items.lines().map(|l| l.split(' ').skip(1).filter_map(|f| f.parse().ok()).collect()).collect();
    let dumps = (0..items.len()).map(|i| Dump::open(&dir.join(format!("t{i}")))).collect::<Result<Vec<_>, _>>()?;
    let (d, di) = (hp.head_dim, hp.idx_dim);
    println!("worst relative RMS error over: the text tokens before the image | the image's rows | the text tokens after");
    println!("layer   q rot    k rot   pooled    idx q  pregate      out |   q rot    k rot   pooled    idx q  pregate      out |   q rot    k rot   pooled    idx q  pregate      out");
    let (mut all, mut worst_turned) = (Worst::default(), Worst::default());
    for il in (0..hp.n_layer).filter(|&il| !hp.recurrent[il]) {
        let w = m.attn(il)?;
        let mut st = AttnState::new(hp, il);
        let mut worst = [[Worst::default(); 6]; 3];
        let (mut p, mut part) = (0u32, 0);
        for (item, dmp) in items.iter().zip(&dumps) {
            let file = |name: &str| format!("{name}-{il}.bin");
            let image = item.len() == 3;
            let (nx, count) = if image { (item[0], item[2]) } else { (1, 1) };
            if image {
                part = 1;
            }
            let x = dmp.load(&file("hc_mixed"), hp.n_embd)?;
            let (q, k) = (dmp.load(&file("Qcur"), hp.n_head * d)?, dmp.load(&format!("Kcur-{il}#2.bin"), hp.n_head_kv * d)?);
            let (idx_q, pre, out_w) =
                (dmp.load(&file("indexer_q"), hp.idx_heads * di)?, dmp.load(&file("attn_pregate"), hp.n_head * d)?, dmp.load(&file("attn_output"), hp.n_embd)?);
            let pooled = dmp.load(&file("indexer_pool_k_new"), di)?;
            let mut n_pooled = 0;
            for r in 0..count {
                let at = if image { crate::qwen4::host::row_pos(p, nx, r) } else { [p; 3] };
                let out = attn::step_at(hp, &w, &mut st, x.col(r), at);
                let ws = &mut worst[part];
                ws[0].add(&out.q, q.col(r));
                ws[1].add(&out.k, k.col(r));
                if let Some(pk) = &out.pool_new {
                    ws[2].add(pk, pooled.col(n_pooled));
                    n_pooled += 1;
                }
                ws[3].add(&out.idx_q, idx_q.col(r));
                ws[4].add(&out.pregate, pre.col(r));
                ws[5].add(&out.out, out_w.col(r));
            }
            p += if image { item[0].max(item[1]) as u32 } else { 1 };
            if image {
                part = 2;
            }
        }
        let cells: Vec<String> = worst.iter().map(|ws| ws.iter().map(|x| format!("{:8.1e}", x.0)).collect::<Vec<_>>().join(" ")).collect();
        println!("{il:5} {}", cells.join(" |"));
        worst.iter().flatten().for_each(|x| all.0 = all.0.max(x.0));
        worst.iter().for_each(|ws| [0, 1, 3].iter().for_each(|i| worst_turned.0 = worst_turned.0.max(ws[*i].0)));
    }
    println!("worst relative error: {:.1e}", all.0);
    // positions decide the rotated queries and keys; the rest also has what llama.cpp's batch leaves different
    println!("worst of the rotated queries, keys and index queries: {:.1e}", worst_turned.0);
    if all.0 > 2e-2 || worst_turned.0 > 1e-5 {
        return Err("check-image --attn FAILED".into());
    }
    Ok(())
}
