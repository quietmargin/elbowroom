mod bank;
mod chat_form;
mod check;
mod draft_list;
mod forward;
mod gate;
mod generate;
mod gguf;
mod give_back;
mod give_back_replay;
mod hip;
mod image;
mod json;
mod math64;
mod memory;
mod models;
mod nano;
mod output;
mod quant;
mod qwen4;
mod ram;
mod read_experts;
mod reasoning;
mod refdump;
mod replay;
mod sample;
mod saved;
mod server;
mod system;
mod template;
mod tokenizer;
mod unicode;
#[rustfmt::skip] // generated
mod unicode_data;

use qwen4::vision;
use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "usage:
  elbowroom info <model.gguf> [--tensors]       metadata and tensor table; pass any shard of a split model
  elbowroom image-prep <mmproj.gguf> <image> [--dump=<prefix>]
  elbowroom check-vision <mmproj.gguf> <image> <dump dir> [--exact|--llama-cpu-rounding] [--from-dump]
  elbowroom check-vision <mmproj.gguf> <image> [<dump dir> ...] --gpu
                                          a PNG or JPEG file sized for the vision encoder; with --dump the resized
                                          pixels go to <prefix>.rgb (width and height, a newline, 3 bytes a pixel)
                                          and the normalized values to <prefix>.f32
  elbowroom tokenize <model.gguf> <text file> [--no-bos] [--no-parse-special]
                                          token ids in the format of `llama-tokenize --ids`
  elbowroom check-template <cases.json> <reference dir> [<model.gguf>]
                                          the chat template against prompts llama-server rendered
                                          (tools/template-ref.py); with a model the token ids too
  elbowroom check-hc <model.gguf> <dump dir> [--gpu]
                                          embedding, hyper-connections and output head against a dump from
                                          tools/dump-ref; on the host, or with the kernels
  elbowroom check-gdn <model.gguf> <steps dump dir> [--gpu]
                                          every delta-net layer, token by token, against a dump made with
                                          dump-ref --steps --names all
  elbowroom check-ffn <model.gguf> <steps dump dir> [--gpu]
                                          router, experts and shared expert of every layer, same kind of dump
  elbowroom check-attn <model.gguf> <steps dump dir> [--gpu]
                                          every sparse attention layer with its indexer, same kind of dump
  elbowroom check-engram <model.gguf> <steps dump dir> [--gpu]
                                          the engram lookup, token by token, same kind of dump
  elbowroom check-parts <model.gguf> <token ids>   every part of every layer alone against a pass in 64-bit arithmetic
  elbowroom check-pick                    the choice of blocks, and of Mistral 5 Nano's tokens, on the GPU against the
                                          host's, no model needed
  elbowroom check-image <model.gguf> <dump dir> [--gpu]
                                          a prompt with an image through the trunk against a dump from
                                          tools/dump-image, the image's rows taken from the dump; with --gpu
                                          also the image read at once against in steps, and its time
  elbowroom check-image <model.gguf> <dump dir> <mmproj.gguf> <image> [--gpu]
                                          the same with the rows of the engine's own encoder
  elbowroom check-repeat <model.gguf> <mmproj.gguf> <token ids file> [<image>...] [--n=N] [--reps=N] [--vram=MiB] [--pin] [--draft=N]
                         [--draft-vocab=N] [--reply=N] [--ctx=N]
                                          the same prompt with its images read from the start --reps times, as the
                                          server reads it, with a reply of --reply tokens at the largest logit:
                                          every reading must leave the bits of the first
  elbowroom check-ondemand <model.gguf> <mmproj.gguf> <prompt file> <image>... [--vram=MiB] [--pin] [--n=N] [--alone]
                                          a turn of text, then a turn with the images, the encoder on the card
                                          only while they are encoded: memory against the budget, times, and
                                          the same bits as with the encoder on the card throughout
  elbowroom check-exact <model.gguf> <dump dir> [--batch=<dump dir>] [--save=<file>] [--llama-rounding] [--gpu]
  elbowroom check-exact <model.gguf> <reference file> [--gpu]
                                          llama.cpp (a --steps dump of dump-ref, with --batch also the same
                                          prompt as one batch, or a dump of dump-image) and the engine against
                                          the forward pass in f64; --llama-rounding rounds in it what llama.cpp
                                          rounds. Fails if the engine is clearly further from it than llama.cpp
                                          (not with --llama-rounding), and with fewer than 30 tokens of text.
                                          --save keeps llama.cpp's distances in a small file that does in place of
                                          a dump: tests/exact/ has one per quant, so llama.cpp is not needed
  elbowroom check-image <model.gguf> <dump dir> --attn | --engram
                                          the attention layers, or the engram, piece by piece on a dump made
                                          with --names all (--attn: hc_mixed, Qcur, Kcur, indexer_q,
                                          indexer_pool_k_new, attn_pregate, attn_output are enough)
  elbowroom check-forward <model.gguf> <steps dump dir> [--gpu]
                                          the whole forward pass on the dump's tokens: the engine's own layers
                                          feed each other, compared after every layer and at the logits
  elbowroom gate <model.gguf> <exact file> <rounded file>... --rounded [--gpu] [--slots=N] [--chunks=N]
                 [--batched] [--save=<file>]
                                          the accuracy gate: KL and top-token agreement against the exact
                                          result. The files are from write-exact, without and with
                                          --llama-rounding; the second gives the limits. With several
                                          rounded files, or what base-kl --save wrote of them, large jumps
                                          are counted and not averaged. --batched: the same bits in less time,
                                          if the checks of reads pass; --save: every position's KL
  elbowroom gate-again <exact file> <positions of the engine> <rounded file> <rounded file>...
                                          that verdict on positions which gate --save wrote
  elbowroom gate <model.gguf> <base file> [--gpu] [--slots=N] [--chunks=N]
                                          the same numbers against one file, also one from
                                          llama-perplexity --kl-divergence-base; no verdict
  elbowroom base-kl <base file> <other base file> [--save=<file>]
                                          the same numbers between two such files of the same text
  elbowroom check-wide <model.gguf> <token ids file> [--n=N] [--wide=N] [--slots=N] [--vram=MiB] [--pin] [--draft=N]
                                          the first N tokens read with steps of 4 and with wide steps: the same bits
  elbowroom bench-launch [--n=N]                 what a kernel launch with next to no work costs
  elbowroom bench-merge [--in=N] [--out=N] [--k=N] [--tokens=N]
                                          k Q8_0 products of one vector: a launch each against one launch for all
  elbowroom bench-q6 [--tokens=N] [--experts=N] the expert products of one layer with made-up weights: today's kernels on
                                          steps of 4 tokens against the wide ones, no model needed
  elbowroom bench-free <the card's mem_info_vram_used file> [--mib=N] [--reps=N]
                                          how long the card still counts a freed buffer, and what it shows when one
                                          of the same size is made right after
  elbowroom give-back-replay <log.jsonl> [--leave=MiB] [--reserve=MiB] [--quiet=seconds] [--every=N]
                                          a log of tools/card-memory.py: when the engine would have given card memory
                                          back and taken it again, looking at one sample in N; no card needed
  elbowroom bench-overlap [--mib=N] [--in=N] [--out=N] [--tokens=N]
                                          page-locked memory copied to the device beside a loop of Q8_0 products,
                                          on a second stream and with the copy call, against one after the other
  elbowroom bench-mv [--in=N] [--out=N] [--tokens=N]
                                          a Q8_0 product of many tokens with made-up weights: a row read once per 4
                                          tokens against once per chunk, no model needed
  elbowroom check-copies <model.gguf> <token ids file> [--n=N] [--at=N] [--slots=N] [--pin] [--draft=N] [--vram=MiB]
                                          a prompt read in one go, in two parts split at --at, and from a copy of
                                          the carried state kept at --at: the same bits
  elbowroom bench <model.gguf> <token ids file> [--n=N] [--slots=N] [--t=N] [--pin]
                                          tokens per second of the GPU forward pass. --pin (also for generate): keep
                                          the experts in page-locked host memory, 25 GiB, and let the device fetch them
  elbowroom serve <model.gguf> [--port=N] [--name=S] [--slots=N] [--draft=N] [--pin] [--ctx=N] [--vram=MiB] [--draft-vocab=N] [--mmproj=<file>]
                         [--draft-model=<file>]
                         [--reasoning-budget-message=S] [--reasoning-effort=S]
                         [--copies=N] [--saved=MiB] [--read=N] [--give-back[=MiB]] [--no-warm-up] [--no-keep-reasoning] [--temp=F] [--top-k=N] [--top-p=F] [--min-p=F] [--seed=N]
                                          the chat server on 127.0.0.1: /v1/chat/completions, /v1/models, /health.
                                          Port 9931 unless given, and the model's own name. It samples with the model
                                          file's values unless given; --temp=0 for the largest logit. --copies: the
                                          most copies of the carried state it keeps on the host, 63 MiB each, to go
                                          on from when a prompt leaves what is held before its end; 16, 0 for none.
                                          --saved: RAM for whole conversations that wait while another one is on the
                                          card, 4096 MiB unless given, 0 for none; Mistral 5 Nano only so far.
                                          --read: the most tokens of a prompt read at a time, 4096 to 16384, 16384
                                          unless given. More is faster (4096 takes about a sixth longer); a copy is
                                          kept (but for Mistral 5 Nano) and a closed connection seen only between two reads.
                                          --give-back: with --vram, experts leave the card while other programs need
                                          its memory, so that 512 MiB (or as many as given) stay free; 0: they do not
                                          --no-warm-up: do not write a short reply for nobody before the first
                                          request; the first reply is then about half a second slower
                                          --no-keep-reasoning: a client that leaves the reasoning out of older
                                          replies gets its way; else the server puts it back where that saves
                                          reading 1,024 tokens or more again
                                          --draft-model: the draft block's file, for a model that has it apart
  elbowroom converse <model.gguf> <conversation file>... [--n=N] [--slots=N] [--draft=N] [--pin] [--ctx=N] [--vram=MiB] [--give-back[=MiB]] [--draft-vocab=N]
                                         [--draft-model=<file>] [--keep-reasoning] [--sample] [--temp=F] [--top-k=N] [--top-p=F] [--min-p=F] [--seed=N]
                                          chat requests turn by turn, as a server gets them, with tokens/s per request;
                                          tools/gdepth-convs.py writes the gdepth conversations
  elbowroom generate <model.gguf> <prompt file> [--n=N] [--slots=N] [--trace=<file>] [--draft=N] [--verify] [--pin] [--draft-vocab=N]
                         [--draft-model=<file>]
                                          continue the prompt at temperature 0 on the GPU; the trace has one
                                          line per token: id, logit margin, runner-up id, both texts. --draft counts
                                          how many tokens of the draft block the trunk would accept; --verify runs
                                          them through the trunk and takes back the rejected ones
  elbowroom same-text <model.gguf> <trace file> <text file>
                                          compare a trace with the continuation another engine wrote
  elbowroom write-exact <model.gguf> <token ids file, or base file for its tokens> <out file> [--at-once=N] [--chunks=N] [--llama-rounding | --steps=N]
                                          a base file for `gate` from the pass in 64-bit arithmetic, in chunks of 4096;
                                          --steps: rounds as llama.cpp does, with N steps a side for its 127
  elbowroom nano-exact <model.gguf> <token ids file> <out> [--llama-rounding] [--layers=N] [--top-k=N]
                                          Mistral 5 Nano in 64-bit arithmetic; writes <out>.layers, .head, .logits
                                          and .choices
  elbowroom check-nano-vision <mmproj.gguf> <image> <dump dir> [--llama-rounding] [--from-dump]
                                          Mistral 5 Nano's image encoder in 64-bit arithmetic against llama.cpp's
  elbowroom check-nano-vision <mmproj.gguf> <image> --gpu [--time]
                                          the same encoder on the card against that one, piece by piece, and its time;
                                          with --time only that
  elbowroom nano-parts <model.gguf> <token ids>    the parts of Mistral 5 Nano that run on the card, each alone against that pass
  elbowroom nano-pass <model.gguf> <token ids> [--slots=N | --vram=MiB] [--n=N] [--ram=MiB] [--ram-reserve=MiB]
                 [--no-exact]
                                          its whole pass on the card against that pass, then N more tokens;
                                          --ram: up to so much of the experts in page-locked RAM, given back
                                          while other programs need it
  elbowroom nano-draft <model.gguf> <draft block.gguf> <token ids> [--slots=N | --vram=MiB] [--n=N] [--ram=MiB] [--ram-reserve=MiB]
                 [--no-exact]
                                          its draft block on the card against the one in 64-bit arithmetic, and
                                          against itself with other steps; then the time of a guess over N tokens
  elbowroom nano-save <model.gguf> <draft block.gguf> <token ids> [--slots=N | --vram=MiB] [--n=N] [--ram=MiB] [--ram-reserve=MiB]
                                          two conversations take turns, saved to RAM and loaded again: the same
                                          bits as without, over N tokens with drafts, and the time it takes
  elbowroom nano-image <model.gguf> <draft block.gguf> <mmproj.gguf> <image> [--ask=<question>] [--slots=N | --vram=MiB] [--n=N] [--ram=MiB]
                                          an image between two texts: read at once it leaves the bits that steps
                                          leave; then a reply of up to N tokens about it
  elbowroom nano-draft-probe <model.gguf> <draft block.gguf> <requests.json> <out.jsonl> [--slots=N | --vram=MiB]
                                          Mistral 5 Nano answers requests on the card; then its draft block, in 64-bit
                                          arithmetic, guesses after every token of the replies
  elbowroom bench-nano-streams <model.gguf>        times its residual streams and its token table
  elbowroom bench-nano-gdp <model.gguf>            times its recurrent layers
  elbowroom bench-nano-attention <model.gguf>      times its attention layers
  elbowroom bench-nano-ffn <model.gguf>            times its feed-forward parts
  elbowroom write-base <model.gguf> <token ids file> <out file> --ctx=N [--gpu]
                                          the same kind of file from the engine itself
  elbowroom selftest                            run one kernel on the GPU and check its output";

fn image_prep(mmproj: &str, file: &str, dump: Option<&str>) -> Result<(), String> {
    let prep = image::Prep::from_gguf(&gguf::Gguf::open(Path::new(mmproj))?)?;
    let data = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
    let start = std::time::Instant::now();
    let img = image::decode(&data)?;
    let decoded = start.elapsed();
    let (w, h) = prep.target_size(img.w, img.h);
    let sized = image::resize(&img, w, h);
    let values = prep.normalize(&sized);
    println!("{} x {} pixels, decoded in {:.1} ms", img.w, img.h, decoded.as_secs_f64() * 1e3);
    println!("resized to {w} x {h} in {:.1} ms: {} rows for the language model", (start.elapsed() - decoded).as_secs_f64() * 1e3, prep.tokens(w, h));
    if let Some(prefix) = dump {
        let mut rgb = format!("{w} {h}\n").into_bytes();
        rgb.extend(&sized.px);
        std::fs::write(format!("{prefix}.rgb"), rgb).map_err(|e| format!("{prefix}.rgb: {e}"))?;
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{prefix}.f32"), bytes).map_err(|e| format!("{prefix}.f32: {e}"))?;
    }
    Ok(())
}

fn info(path: &str, list: bool) -> Result<(), String> {
    let g = gguf::Gguf::open(Path::new(path))?;
    let per_shard = g.check_layout()?;
    let mut out = std::io::stdout().lock();
    // a closed pipe (`elbowroom info | head`) is not an error
    let mut w = |s: String| match writeln!(out, "{s}") {
        Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => Err(e.to_string()),
        _ => Ok(()),
    };
    for (p, bytes) in g.paths.iter().zip(&per_shard) {
        w(format!("shard {}: {:.2} GiB of tensor data", p.display(), *bytes as f64 / (1u64 << 30) as f64))?;
    }
    w(format!("{} metadata keys, {} tensors", g.meta.len(), g.tensors.len()))?;
    for (k, v) in &g.meta {
        w(format!("  {k} = {}", v.summary()))?;
    }
    let mut by_type = std::collections::BTreeMap::<&str, (usize, usize)>::new();
    for t in &g.tensors {
        let e = by_type.entry(t.type_name()).or_default();
        e.0 += 1;
        e.1 += t.size;
    }
    for (name, (n, bytes)) in by_type {
        w(format!("  {name:8} {n:6} tensors {:10.1} MiB", bytes as f64 / (1u64 << 20) as f64))?;
    }
    if list {
        for t in &g.tensors {
            w(format!("  {} {} {:?} shard {} offset {} size {}", t.name, t.type_name(), t.dims, t.shard, t.offset, t.size))?;
        }
    }
    Ok(())
}

fn tokenize(model: &str, file: &str, add_bos: bool, parse_special: bool) -> Result<(), String> {
    let g = gguf::Gguf::open(Path::new(model))?;
    let tok = tokenizer::Tokenizer::from_gguf(&g)?;
    let text = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
    let ids: Vec<String> = tok.tokenize(&text, add_bos, parse_special).iter().map(u32::to_string).collect();
    println!("[{}]", ids.join(", "));
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let pos: Vec<&str> = args.iter().filter(|a| !a.starts_with("--")).map(String::as_str).collect();
    let value = |f: &str| args.iter().find_map(|a| a.strip_prefix(f)?.strip_prefix('=')?.parse::<usize>().ok());
    if value("--draft").is_some_and(|d| d > generate::DRAFT_MAX) {
        eprintln!("--draft takes at most {}", generate::DRAFT_MAX);
        return ExitCode::FAILURE;
    }
    let real = |f: &str| args.iter().find_map(|a| a.strip_prefix(f)?.strip_prefix('=')?.parse::<f32>().ok());
    let draft_model = args.iter().find_map(|a| a.strip_prefix("--draft-model="));
    let give_back = value("--give-back").or(flag("--give-back").then_some(system::card::RESERVE_MIB)).filter(|&mib| mib > 0);
    let sample = sample::SampleOpts {
        on: flag("--sample"),
        temp: real("--temp"),
        top_k: value("--top-k"),
        top_p: real("--top-p"),
        min_p: real("--min-p"),
        seed: value("--seed").map(|s| s as u64),
    };
    let result = match pos.as_slice() {
        ["info", model] => info(model, flag("--tensors")),
        ["image-prep", mmproj, file] => image_prep(mmproj, file, args.iter().find_map(|a| a.strip_prefix("--dump="))),
        ["tokenize", model, file] => tokenize(model, file, !flag("--no-bos"), !flag("--no-parse-special")),
        ["check-hc", model, dump] => check::check_hc(model, dump, flag("--gpu")),
        ["check-gdn", model, dump] => check::check_gdn(model, dump, flag("--gpu")),
        ["check-ffn", model, dump] => check::check_ffn(model, dump, flag("--gpu")),
        ["check-attn", model, dump] => check::check_attn(model, dump, flag("--gpu")),
        ["check-engram", model, dump] => check::check_engram(model, dump, flag("--gpu")),
        ["check-vision", mmproj, image, dumps @ ..] if flag("--gpu") => {
            check::check_vision_gpu(mmproj, image, &dumps.iter().map(|d| d.to_string()).collect::<Vec<_>>())
        }
        ["check-vision", mmproj, image, dump] => {
            let rounding = if flag("--llama-cpu-rounding") {
                vision::Rounding::LlamaCpu
            } else if flag("--exact") {
                vision::Rounding::None
            } else {
                vision::Rounding::Matrix
            };
            check::check_vision(mmproj, image, dump, rounding, flag("--from-dump"))
        }
        ["check-nano-vision", mmproj, image] if flag("--gpu") => check::check_nano_vision_gpu(mmproj, image, flag("--time")),
        ["check-nano-vision", mmproj, image, dump] => {
            let rounding = if flag("--llama-rounding") { nano::vision::Rounding::Llama } else { nano::vision::Rounding::None };
            check::check_nano_vision(mmproj, image, dump, rounding, flag("--from-dump"))
        }
        ["check-parts", model, ids] => check::check_parts(model, ids),
        ["check-pick"] => check::check_pick(),
        ["check-template", cases, dir] => template::check(cases, dir, &qwen4::chat::EFFORTS, &|c| Ok(qwen4::chat::render(c).0), None),
        ["check-template", cases, dir, model] => gguf::Gguf::open(Path::new(model)).and_then(|g| {
            let tok = tokenizer::Tokenizer::from_gguf(&g)?;
            let form = models::Weights::open(&g)?.chat_form(&tok)?;
            template::check(cases, dir, form.efforts(), &|c| form.refuses(c).map_or_else(|| Ok(form.render(c).0), |e| Err(e.to_string())), Some(&tok))
        }),
        ["check-repeat", model, mmproj, tokens, images @ ..] => check::check_repeat(
            model,
            mmproj,
            tokens,
            &images.iter().map(|d| d.to_string()).collect::<Vec<_>>(),
            value("--vram").unwrap_or(12000),
            flag("--pin"),
            value("--n").unwrap_or(30000),
            value("--reps").unwrap_or(10),
            value("--draft").unwrap_or(0),
            value("--draft-vocab").unwrap_or(0),
            value("--reply").unwrap_or(0),
            value("--ctx").unwrap_or(0),
        ),
        ["check-ondemand", model, mmproj, prompt, images @ ..] if !images.is_empty() => check::check_ondemand(
            model,
            mmproj,
            prompt,
            &images.iter().map(|d| d.to_string()).collect::<Vec<_>>(),
            value("--vram").unwrap_or(12000),
            flag("--pin"),
            value("--n").unwrap_or(64),
            flag("--alone"),
        ),
        ["check-exact", model, dump] => {
            let path = |name| args.iter().find_map(|a| a.strip_prefix(name));
            check::check_exact(model, dump, path("--batch="), path("--save="), flag("--llama-rounding"), flag("--gpu"))
        }
        ["check-image", model, dump] if flag("--attn") => check::check_image_attn(model, dump),
        ["check-image", model, dump] if flag("--engram") => check::check_image_engram(model, dump),
        ["check-image", model, dump] => check::check_image(model, dump, flag("--gpu"), None),
        ["check-image", model, dump, mmproj, image] => check::encode_image(mmproj, image).and_then(|(rows, nx, ny)| {
            println!("the engine's own encoder: {} rows, a grid of {nx} by {ny}", nx * ny);
            check::check_image(model, dump, flag("--gpu"), Some(rows))
        }),
        ["check-forward", model, dump] => check::check_forward(model, dump, flag("--gpu")),
        ["gate", model, base, ref rounded @ ..] if rounded.is_empty() != flag("--rounded") => gate::gate(
            model,
            base,
            rounded,
            &gate::GateOpts {
                on_gpu: flag("--gpu"),
                n_slots: value("--slots").unwrap_or(32),
                max_chunks: value("--chunks"),
                batched: flag("--batched"),
                save: args.iter().find_map(|a| a.strip_prefix("--save=")),
            },
        ),
        ["gate-again", exact, engine, ref rounded @ ..] if rounded.len() > 1 => gate::gate_again(exact, engine, rounded),
        ["check-wide", model, tokens] => gate::check_wide(
            model,
            tokens,
            value("--n").unwrap_or(1024),
            value("--wide").unwrap_or(hip::WIDE_MAX),
            value("--slots").unwrap_or(32),
            flag("--pin"),
            value("--draft").unwrap_or(0),
            value("--scratch").unwrap_or(128),
            value("--layerwise").unwrap_or(0),
            value("--vram"),
        ),
        ["check-copies", model, tokens] => gate::check_copies(
            model,
            tokens,
            value("--n").unwrap_or(4096),
            value("--at").unwrap_or(1500),
            value("--slots").unwrap_or(32),
            flag("--pin"),
            value("--draft").unwrap_or(0),
            value("--vram"),
        ),
        ["bench", model, tokens] => {
            gate::bench(model, tokens, value("--n").unwrap_or(512), value("--slots").unwrap_or(32), value("--t").unwrap_or(1), flag("--pin"))
        }
        ["serve", model] => server::serve(
            model,
            &server::ServeOpts {
                port: value("--port").unwrap_or(9931) as u16,
                name: args.iter().find_map(|a| a.strip_prefix("--name=")).map(str::to_string),
                n_slots: value("--slots").unwrap_or(32),
                draft: value("--draft").unwrap_or(0),
                pin: flag("--pin"),
                n_ctx: value("--ctx").unwrap_or(16384),
                vram: value("--vram"),
                give_back,
                draft_vocab: value("--draft-vocab").unwrap_or(0),
                draft_model: draft_model.map(str::to_string),
                sample: sample.clone(),
                mmproj: args.iter().find_map(|a| a.strip_prefix("--mmproj=")).map(str::to_string),
                copies: value("--copies").unwrap_or(16),
                saved: value("--saved").unwrap_or(4096),
                read: value("--read"),
                effort: args.iter().find_map(|a| a.strip_prefix("--reasoning-effort=")).unwrap_or("high").to_string(),
                budget_message: args.iter().find_map(|a| a.strip_prefix("--reasoning-budget-message=")).unwrap_or("").to_string(),
                warm_up: !flag("--no-warm-up"),
                keep_reasoning: !flag("--no-keep-reasoning"),
            },
        ),
        ["converse", model, files @ ..] if !files.is_empty() => generate::converse(
            model,
            files,
            value("--n").unwrap_or(700),
            value("--slots").unwrap_or(32),
            value("--draft").unwrap_or(0),
            flag("--pin"),
            value("--ctx").unwrap_or(16384),
            value("--vram"),
            give_back,
            value("--draft-vocab").unwrap_or(0),
            draft_model,
            flag("--keep-reasoning"),
            &sample,
        ),
        ["generate", model, prompt] => {
            let trace = args.iter().find_map(|a| a.strip_prefix("--trace="));
            generate::generate(
                model,
                prompt,
                value("--n").unwrap_or(128),
                value("--slots").unwrap_or(32),
                trace,
                value("--draft").unwrap_or(0),
                flag("--verify"),
                flag("--pin"),
                value("--draft-vocab").unwrap_or(0),
                draft_model,
            )
        }
        ["same-text", model, trace, other] => generate::same_text(model, trace, other),
        ["base-kl", a, b] => gate::base_kl(a, b, args.iter().find_map(|a| a.strip_prefix("--save="))).map(|_| ()),
        ["write-exact", ..] if value("--steps").is_some_and(|n| !(64..=255).contains(&n)) => Err("--steps takes 64 to 255".into()),
        ["write-exact", model, like, out] => {
            let rounding = match value("--steps") {
                Some(n) => math64::Rounding::Steps(n as u8),
                None if flag("--llama-rounding") => math64::Rounding::Llama,
                None => math64::Rounding::None,
            };
            gate::write_exact(model, like, out, rounding, value("--at-once").unwrap_or(2), value("--chunks"))
        }
        ["nano-parts", model, ids] => check::check_nano_parts(model, ids),
        ["nano-pass", model, ids] => check::check_nano_pass(
            model,
            ids,
            models::Room::of(value("--vram"), value("--slots").unwrap_or(64)),
            value("--n").unwrap_or(0),
            value("--ram").map(|mib| (mib << 20, value("--ram-reserve").unwrap_or(system::ram::RESERVE_MIB) << 20)),
            !flag("--no-exact"),
        ),
        ["nano-draft", model, draft, ids] => check::check_nano_draft(
            model,
            draft,
            ids,
            models::Room::of(value("--vram"), value("--slots").unwrap_or(64)),
            value("--n").unwrap_or(64),
            value("--ram").map(|mib| (mib << 20, value("--ram-reserve").unwrap_or(system::ram::RESERVE_MIB) << 20)),
            !flag("--no-exact"),
        ),
        ["nano-save", model, draft, ids] => check::check_nano_save(
            model,
            draft,
            ids,
            models::Room::of(value("--vram"), value("--slots").unwrap_or(64)),
            value("--n").unwrap_or(200),
            value("--ram").map(|mib| (mib << 20, value("--ram-reserve").unwrap_or(system::ram::RESERVE_MIB) << 20)),
        ),
        ["nano-image", model, draft, mmproj, image] => check::check_nano_image(
            model,
            draft,
            mmproj,
            image,
            args.iter().find_map(|a| a.strip_prefix("--ask=")).unwrap_or("What is in this picture? Answer in two sentences."),
            models::Room::of(value("--vram"), value("--slots").unwrap_or(32)),
            value("--ram").map(|mib| (mib << 20, value("--ram-reserve").unwrap_or(system::ram::RESERVE_MIB) << 20)),
            value("--n").unwrap_or(200),
        ),
        ["nano-draft-probe", model, draft, requests, out] => {
            check::probe_nano_draft(model, draft, requests, out, models::Room::of(value("--vram"), value("--slots").unwrap_or(64)))
        }
        ["bench-nano-streams", model] => check::bench_nano_streams(model),
        ["bench-nano-ffn", model] => check::bench_nano_ffn(model),
        ["bench-nano-attention", model] => check::bench_nano_attention(model),
        ["bench-nano-gdp", model] => check::bench_nano_gdp(model),
        ["nano-exact", model, ids, out] => nano::exact::run(
            model,
            ids,
            out,
            if flag("--llama-rounding") { math64::Rounding::Llama } else { math64::Rounding::None },
            value("--layers"),
            value("--top-k"),
        ),
        ["write-base", model, tokens, out] => match value("--ctx") {
            Some(n_ctx) => gate::write_base(model, tokens, out, n_ctx, flag("--gpu")),
            None => Err(USAGE.to_string()),
        },
        ["bench-launch"] => hip::bench_launch(value("--n").unwrap_or(1160)),
        ["bench-merge"] => {
            hip::bench_merge(value("--in").unwrap_or(2048), value("--out").unwrap_or(512), value("--k").unwrap_or(3), value("--tokens").unwrap_or(1))
        }
        ["bench-q6"] => hip::bench_q6(value("--tokens").unwrap_or(256), value("--experts").unwrap_or(153)),
        ["bank-replay", log] => replay::run(log, value("--skip").unwrap_or(0)),
        ["give-back-replay", log] => give_back_replay::run(
            log,
            value("--leave").unwrap_or(2048),
            value("--reserve").unwrap_or(system::card::RESERVE_MIB),
            value("--quiet").unwrap_or(30),
            value("--every").unwrap_or(1),
        ),
        ["bench-free", card] => hip::bench_free(card, value("--mib").unwrap_or(1024), value("--reps").unwrap_or(4)),
        ["bench-overlap"] => {
            hip::bench_overlap(value("--mib").unwrap_or(512), value("--in").unwrap_or(2048), value("--out").unwrap_or(2048), value("--tokens").unwrap_or(256))
        }
        ["bench-mv"] => hip::bench_mv(value("--in").unwrap_or(2048), value("--out").unwrap_or(2048), value("--tokens").unwrap_or(256)),
        ["selftest"] => hip::selftest().map(|s| println!("{s}")),
        _ => Err(USAGE.to_string()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
