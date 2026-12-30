//! What the card itself costs, and the self-test.

use super::args::args;
use super::expert_products::mvw_q6_name;
use super::ffi::{hipMemcpyAsync, hipStreamCreate, hipStreamDestroy, HIP_MEMCPY_HOST_TO_DEVICE};
use super::memory::{card_free, DevBuf};
use super::products::{mvt_kind, mvw_name, regroup, regroup_glu, Q8G_REC, Q8G_SEG};
use super::{check, need, Gpu, Kernel};
use crate::quant::{f32_to_f16, matvec_k, matvec_q8_0, quantize_q8_0, quantize_q8_k, Format, Matrix};
use std::ffi::c_void;
use std::ptr;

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
    let (shared, experts) = (selftest_shared(&gpu)?, selftest_experts(&gpu)?);
    Ok(format!(
        "selftest ok: {n} values through elb_selftest_scale; products of made-up weights against the host's: shared within {shared:.1e}, experts within {experts:.1e}"
    ))
}

/// The experts' products in tiles for every format they come in, with made-up weights: a read and steps of 4 tokens
/// give the same bits, and they are the host's values but for the order of sums. Returns the largest relative RMS error.
fn selftest_experts(gpu: &Gpu) -> Result<f64, String> {
    const EXPERTS: usize = 3;
    // more than 32 selections for one expert, so that it takes two entries of a read's work list
    const TOKENS: usize = 40;
    let mut seed = 7u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as u8
    };
    let mut worst = 0f64;
    for (fmt, name, n_in, n_out) in [
        (Format::Q6K, "q6_k", 2048, 512),
        (Format::Q5K, "q5_k", 2048, 512),
        (Format::Q4K, "q4_k", 2048, 512),
        (Format::Q6K, "q6_k", 512, 2048),
        (Format::Q5K, "q5_k", 512, 2048),
    ] {
        // a slot has two matrices; the products with rows of 512 take the second
        let (mat, two) = (n_out * fmt.bytes(n_in), n_in == 2048);
        let slot = 2 * mat;
        let mut data: Vec<u8> = (0..EXPERTS * slot).map(|_| next()).collect();
        for blk in data.chunks_exact_mut(fmt.bytes(256)) {
            for at in if fmt == Format::Q6K { 208..209 } else { 0..2 } {
                let at = if at < 2 { 2 * at } else { at };
                blk[at..at + 2].copy_from_slice(&f32_to_f16((next() as f32 - 100.0) / 60_000.0).to_le_bytes());
            }
        }
        // token t chooses the experts 0 and 1 + t % 2, one x for each selection
        let chosen: Vec<i32> = (0..TOKENS).flat_map(|t| [0, 1 + (t % 2) as i32]).collect();
        let n_sel = chosen.len();
        let x: Vec<f32> = (0..n_sel * n_in).map(|_| (next() as f32 - 127.5) / 50.0).collect();
        let quantized = quantize_q8_k(&x);
        let (xq, xd, bank) = (gpu.upload(&quantized.q)?, gpu.upload(&quantized.d)?, gpu.upload(&data)?);
        let table = gpu.upload(&[bank.addr()])?;

        let mut lists: [Vec<i32>; EXPERTS] = Default::default();
        chosen.iter().enumerate().for_each(|(sel, e)| lists[*e as usize].push(sel as i32));
        let addr = gpu.upload(&(0..EXPERTS).map(|e| bank.addr() + (e * slot) as u64).collect::<Vec<u64>>())?;
        let span: Vec<i32> = lists.iter().scan(0, |at, l| Some([std::mem::replace(at, *at + l.len() as i32), l.len() as i32])).flatten().collect();
        let (span, sels) = (gpu.upload(&span)?, gpu.upload(&lists.concat())?);
        let work = gpu.upload(&Gpu::mvq_work(lists.iter().map(Vec::len)))?;
        let read = gpu.kernel(&format!("elb_mvq_{name}_b{}", if two { 3 } else { 1 }))?;
        let step = gpu.kernel(&format!("elb_mvqs{}_{name}", if two { "2" } else { "" }))?;
        for m in if two { 0..2 } else { 1..2 } {
            let (wide, small, other) = (gpu.alloc::<f32>(n_sel * n_out)?, gpu.alloc::<f32>(n_sel * n_out)?, gpu.alloc::<f32>(n_sel * n_out)?);
            gpu.mvq_k(&read, fmt, &addr, &span, &sels, n_sel, &work, m * mat, &xq, &xd, n_in, n_out, &wide)?;
            for s0 in (0..n_sel).step_by(8) {
                let uniq = gpu.upload(&Gpu::uniq_slots(&chosen[s0..s0 + 8])?)?;
                let (xq, xd) = (xq.slice(s0 * n_in, 8 * n_in), xd.slice(s0 * n_in / 256, 8 * n_in / 256));
                let (y, y2) = (small.slice(s0 * n_out, 8 * n_out), other.slice(s0 * n_out, 8 * n_out));
                if two {
                    let (ya, yb) = if m == 0 { (&y, &y2) } else { (&y2, &y) };
                    gpu.mvqs2_k(&step, fmt, (&table, EXPERTS), &uniq, 8, slot, mat, &xq, &xd, n_in, n_out, ya, yb)?;
                } else {
                    gpu.mvqs_k(&step, fmt, (&table, EXPERTS), &uniq, 8, slot, m * mat, &xq, &xd, n_in, n_out, &y)?;
                }
                gpu.sync()?;
            }
            let (wide, small) = (gpu.download(&wide)?, gpu.download(&small)?);
            need(wide == small, &format!("selftest: the experts' products in {fmt:?} of a read and of steps differ"))?;
            let (mut off, mut size) = (0f64, 0f64);
            let mut want = vec![0f32; n_out];
            for (sel, got) in wide.chunks_exact(n_out).enumerate() {
                let w = Matrix::of_stack(&data[chosen[sel] as usize * slot..], fmt, m, n_in, n_out);
                matvec_k(&w, &x[sel * n_in..(sel + 1) * n_in], &mut want);
                for (g, w) in got.iter().zip(&want) {
                    off += (*g as f64 - *w as f64).powi(2);
                    size += (*w as f64).powi(2);
                }
            }
            let error = (off / size).sqrt();
            worst = worst.max(error);
            need(error < 1e-5, &format!("selftest: the experts' products in {fmt:?}, rows of {n_in}: relative error {error:.1e}"))?;
        }
    }
    Ok(worst)
}

/// The products with regrouped Q8_0, Q6_K and Q5_K weights, made up: every form gives the same bits, and they are the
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
    for fmt in [Format::Q8_0, Format::Q6K, Format::Q5K] {
        // a: 64 rows, b: 32 rows; as a pair for the gated form a gives its first 32
        let block = fmt.bytes(fmt.block());
        let mut data: Vec<u8> = (0..96 * fmt.bytes(N_IN)).map(|_| next()).collect();
        for blk in data.chunks_exact_mut(block) {
            let places: &[usize] = match fmt {
                Format::Q6K => &[208],
                Format::Q5K => &[0, 2],
                _ => &[0],
            };
            for &at in places {
                blk[at..at + 2].copy_from_slice(&f32_to_f16((next() as f32 - 100.0) / 60_000.0).to_le_bytes());
            }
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

impl Gpu {
    /// elb_selftest_scale(const float * x, float * y, float a, unsigned n)
    pub fn selftest_scale(&self, k: &Kernel, x: &DevBuf<f32>, y: &DevBuf<f32>, a: f32) -> Result<(), String> {
        need(x.len == y.len, "selftest_scale: length mismatch")?;
        let n = x.len as u32;
        // SAFETY: the parameters of elb_selftest_scale in order, sizes checked above.
        unsafe { self.launch(k, n.div_ceil(256), 256, &args![x.arg(), y.arg(), a, n]) }
    }
}
