# Contributing

Reports from other machines help as much as code, even "it ran" or "it did not start".

## Reporting a result

Please include the card, the system RAM, the PCIe link, the kernel version, your `elbowroom.conf`, and what `tools/check.sh quick` and `tools/check.sh speed` print.

If replies look wrong, add the lines the server printed for that request. **Read them before posting:** the log can name fields of your requests, though not their text.

## The three rules

1. **Accuracy is not traded for speed.** The exact result, a pass in 64-bit arithmetic over the stored weights, is the reference. A change that alters results must pass the accuracy gate, and the change of text is stated in the pull request.
2. **Reading in one piece and going token by token give the same bits.** `check-wide` says whether they do.
3. **Room for the desktop is the point.** Nothing may go over the memory limit the user set, not even for a moment.

A change made for speed comes with figures from before and after, taken within the same hour, from the second run on. One that gains nothing is still worth writing down in [FINDINGS.md](docs/FINDINGS.md).

## The checks

```sh
tools/check.sh code                      # seconds, without the card or the model: format, lints, unit tests; lists changed kernels
tools/check.sh quick                     # about two minutes: unit tests, the card, reads against single steps, launches held to their bounds, an image, two known texts. Mistral 5 Nano: seven minutes, see below
tools/check.sh exact                     # about two minutes: is every part of every layer right, and the engine as near to the exact result as llama.cpp? Needs no llama.cpp
tools/check.sh speed [llama.cpp folder]  # gdepth: tokens/s over code, prose and reasoning
tools/check.sh soak                      # half an hour or more: does speed hold as a conversation grows
tools/check.sh gate-exact <exact> <rounded>...  # the accuracy gate, see below
tools/check.sh gate <base file>          # the same figures against llama.cpp, for information
```

Run `quick` before every pull request, and `exact` and `speed` as well if you touched the forward pass or a kernel. Stop the server first: two copies do not fit on one card.

**With Mistral 5 Nano,** `quick` also checks drafts and conversations saved to RAM. Its image, and the image encoder in `exact`, are checked if `mmproj-BF16.gguf` is next to the model. It takes about seven minutes, most of them for 2,304 tokens that go through in steps, in reads, with drafts taken back and with changing RAM, all to the same bits. `exact` compares every part and then the whole pass with 64-bit arithmetic, against fixed limits, as there are no figures of llama.cpp for this model. The model is the one that `MODEL` in `elbowroom.conf` names, so a change to code that both share needs `quick` twice, once with each.

There are two known texts for each quant in `tests/traces/`; `quick` takes those of your model. They were made on `gfx1201`. On another chip a near tie may go the other way, which is no fault by itself; `gate` decides then.

`quick` and `gate` need about 9 GB of card memory for the engine. On a 12 GB card `quick` takes fewer slots by itself, which changes the time and not the result.

### Comparing with llama.cpp

`code`, `quick`, `exact` and `soak` need no llama.cpp. `speed` takes its texts from llama.cpp's source, `gate` needs a file that llama.cpp writes (`gate-exact` does not), and the checks of single layers against llama.cpp need a dump. To set it up for those:

```sh
tools/setup-llama.sh
```

It fetches and builds llama.cpp b13144, or takes a folder you point it to: the source of b13144 or newer, built with shared libraries. An installed llama.cpp is not enough, as it has the programs only. A build for the processor will do. The checks were also tried with llama.cpp's master of 27 December 2026 (`fd36a77`). The script then builds the tools that write dumps, tests them against the engine, and keeps the folder in `elbowroom.conf`.

A dump and the checks that read it, about 0.5 GB per token with every tensor:

```sh
. ./elbowroom.conf; mkdir -p ref
printf 'The quick brown fox' > ref/prompt.txt
target/dump-ref "$MODEL" ref/prompt.txt ref/steps --steps --names all
target/release/elbowroom check-attn "$MODEL" ref/steps --gpu    # likewise check-gdn, check-ffn, check-engram, check-forward
target/dump-ref "$MODEL" ref/prompt.txt ref/batch --names all
target/release/elbowroom check-hc "$MODEL" ref/batch --gpu
```

`exact` checks single layers without a dump, against our own exact pass (`check-parts`). The checks above remain as the comparison with code that is not ours, for a port to another model. For whole passes `exact` does without llama.cpp because `tests/exact/` keeps how far llama.cpp was from the exact result on one prompt. If `src/qwen4/exact.rs` changes its results or a quant is added, write the file anew, from a dump with less in it:

```sh
target/dump-ref "$MODEL" tests/exact/prompt.txt ref/exact --steps --names l_last,result_norm
target/release/elbowroom check-exact "$MODEL" ref/exact --save=tests/exact/q6.txt --gpu
```

### The accuracy gate

It asks how far the engine is from the exact result, on 24,564 positions of `tests/gate-text.txt`. `write-exact` makes the two files it takes, from a pass in 64-bit arithmetic. In the first nothing is rounded but the stored weights; in the second, with `--llama-rounding`, also what llama.cpp rounds on the way. The second shows what an engine that rounds like llama.cpp and has no faults would reach, and gives the limits: 1.09 times its distance from the exact result, and 0.7 points less than its share of same top tokens.

```sh
. ./elbowroom.conf
target/release/elbowroom tokenize "$MODEL" tests/gate-text.txt --no-bos --no-parse-special > gate.ids
target/release/elbowroom write-exact "$MODEL" gate.ids exact.bin --chunks=12
target/release/elbowroom write-exact "$MODEL" gate.ids rounded.bin --chunks=12 --llama-rounding
tools/check.sh gate-exact exact.bin rounded.bin
```

**Several rounded passes.** Mistral 5 Nano reads the best 2,048 earlier tokens, and a near-tie for the last place can go either way on the last bit. Now and then that shows as one large jump, which moves the mean of all positions. So its gate takes several rounded passes, `write-exact --steps=125` and so on: 8-bit inputs with that many steps on each side of zero in place of 127, about as coarse, with the errors falling elsewhere. Given more than one, the gate asks three things:

1. The mean KL without the worst 1 in 1,000 positions is at most 1.09 times the mean of that figure over the rounded passes.
2. The positions with a KL over 0.1, and those over 0.5, are no more than chance allows (1%) at the mean count of the rounded passes.
3. The share of same top tokens is at most 0.7 points under their mean.

`gate --save=<file>` and `base-kl --save=<file>` keep one line a position. Such a file stands in for a rounded file of 12 GB, and `gate-again` judges from them alone, in a second. With one rounded file the rule is the one above. Nano's text needs the start token in front of each piece of 4,096 ([figures](docs/FINDINGS.md#how-near-to-the-exact-result)). The gate does not see small faults in Nano's indexer; `nano-parts` does, so run both.

The gate goes one token at a time, so run `quick` first: it shows that prompt reading gives the same bits. The files are made once per model file and text, without the card: about 50 minutes each on a 16-core processor, 12 GB each. For Mistral 5 Nano it is about 27 minutes, or 14 with `--llama-rounding`, with `--at-once=4` and a build that uses all the processor can do, in a folder of its own: `RUSTFLAGS="-C target-cpu=native" cargo build --release --locked --target-dir target/native`. **Run nothing else that reads a model meanwhile, the gate least of all.** With 60 GB of RAM the two files pushed each other out of memory, and the card stood still for 28 minutes until the writer was done.

| distance from the exact result | rounded pass | Elbowroom | llama.cpp b13144, `-ub 1024` | llama.cpp b13144, `-ub 256` | limits |
|---|--:|--:|--:|--:|--:|
| Q6 | 0.0452, 94.8% | 0.0382, 95.2% | 0.0431, 95.0% | 0.0421, 94.9% | 0.0493, 94.1% |
| Q5 | 0.0445, 94.8% | 0.0373, 95.1% | 0.0422, 94.9% | 0.0429, 94.8% | 0.0485, 94.1% |
| Q4 | 0.0460, 94.6% | 0.0386, 95.0% | 0.0430, 94.9% | 0.0431, 94.9% | 0.0501, 93.9% |

The standard error of the engine's KL is 0.001. The engine is below its rounded pass because it gives the mixes 16-bit inputs, so a fault has to use up that lead first. A small fault in one kind of layer can pass the gate; `check-parts` is for those.

**Beside llama.cpp.** The gate was once the distance from llama.cpp, and that was a mistake: it rewards rounding the way llama.cpp does, right or wrong. The 16-bit inputs of the mixes brought the engine nearer to the exact result and further from llama.cpp:

| KL from llama.cpp b13144, `-ub 1024` | Elbowroom before | Elbowroom now | exact result | old limit |
|---|--:|--:|--:|--:|
| Q6 | 0.041 to 0.043 | 0.0470 | 0.0439 | 0.0450 |
| Q5 | 0.041 | 0.0466 | 0.0419 | 0.0439 |
| Q4 | 0.043 | 0.0484 | 0.0434 | 0.0449 |

The comparison is still worth having for a new model: a misreading of the model that the engine and our exact pass share shows only beside code that is not ours. It gives figures and no verdict. llama.cpp writes its side on any backend, or on the CPU, where the build of `tools/setup-llama.sh` took about 20 seconds for each of the 12 chunks:

```sh
. ./elbowroom.conf
"$LLAMA_BIN"/llama-perplexity -m "$MODEL" -f tests/gate-text.txt -c 4096 --chunks 12 -b 4096 -ub 1024 \
  -ngl 99 -cmoe -ot per_layer_token_embd=CPU --kl-divergence-base base.bin
tools/check.sh gate base.bin
```

`base.bin` is 12 GB. `-cmoe` and `-ot` keep the experts and the lookup table in RAM, so this fits a small card. `elbowroom base-kl exact.bin base.bin` says how far llama.cpp itself is from the exact result.

### Other tools

| tool | what it shows |
|---|---|
| `ELBOW_CHECK=1` | stops before a kernel that would read or write outside its memory by an index in a list, use a buffer already given back, or be handed its output twice. Slow, and it waits after every list, so it can hide a race. `quick` runs with it once |
| `ELBOW_PROFILE=1` | time per kernel, with `bench`, `converse` or `check-wide` |
| `ELBOW_MEM=1` | the server prints its memory peak and the experts copied, per request |
| `ELBOW_SERVE_HASH=1` | the server prints a digest of its state per request: two builds, the same requests, the same digests |
| `ELBOW_BUDGET_JUMPS=<seed>` | with `--give-back`: another size of the expert bank at every look, at random. With `ELBOW_SERVE_HASH=1` the digests must be those of a run without it |
| `tools/card-memory.py`, then `give-back-replay <log>` | what other programs take of the card and how fast, and when the engine would have made room for them. Needs no model |
| `ELBOW_ROUTE_LOG=<file>`, then `bank-replay <file>` | what another number of slots or another cache rule would copy, without running the model |
| `check-hc`, `check-gdn`, `check-ffn`, `check-attn`, `check-engram` | one kind of layer against a dump from llama.cpp (`tools/dump-ref.cpp`) |
| `tools/compare-kernels.py <commit>` | which kernels compile to other machine code than at a commit; for moved code and ports. Needs no card |
| `check-parts` | the first half of `tools/check.sh exact`: every part of every layer alone, card against 64-bit arithmetic, each given the exact input, so that a small fault in any layer shows. With attention past 2,048 tokens, where the card chooses what to read. Of the draft block only its mixes; not the image encoder |
| `check-exact` | the second half of `tools/check.sh exact`: the engine and llama.cpp against a pass in 64-bit arithmetic, on a file of `tests/exact/` or on a dump of a prompt with 30 tokens of text or more; fewer give no verdict. Fails if the engine is clearly further from it than llama.cpp. A small fault in a later layer, such as attention, does not show here: `check-parts` is for those |
| `check-forward`, `check-image` | the whole pass, or a prompt with an image, beside llama.cpp's. They only report the distance, but `check-image --gpu` fails if an image read at once and in steps leaves different bits |
| `check-nano-vision` | Mistral 5 Nano's image encoder in 64-bit arithmetic beside a dump of llama.cpp's (`tools/dump-vision.cpp`), reported only; with `--gpu` the card beside that arithmetic, which fails if a part is off; with `--gpu --time` only the time |
| `nano-image` | an image between two texts through Mistral 5 Nano's pass: fails if it leaves other bits read at once than in steps, then writes a reply about it |
| `tools/template-jinja.py`, then `check-template` | the prompts the engine writes, byte for byte beside those of the template in the model file, on `tools/template-cases*.json`. Needs Python's `jinja2`, no card |
| `bench-launch`, `bench-merge`, `bench-overlap`, `bench-free` | what the card itself costs: a launch, a merge, a copy beside a product, a freed buffer. No model needed |

`target/release/elbowroom` without arguments lists everything.

## Good first jobs

- **R9700 or another 32 GB RDNA 4 card:** run it and tell us. The order we would try things in is at the end of [FINDINGS.md](docs/FINDINGS.md).
- **Stop the bank at 256 slots per layer.** Given more memory than all experts need (above 32 GB), it goes on reserving slots nothing will use. `Memory::settle` in `src/memory.rs`.
- **Give back the RAM copy** of the experts once every one of them is on the card.
- **RDNA 3 and RDNA 2:** see [PORTING.md](docs/PORTING.md).

## Style

Match the code around you, and let `tools/check.sh code` pass before each commit. `git config core.hooksPath .githooks`, once per clone, has git run it for you. If you changed something in `kernels/`, it lists the kernels that compile to other code than at the last commit. The list stops nothing: read it for kernels you did not mean to change. Comments are short, say what the code cannot, and make sense to someone who was not there. A new dependency needs a reason and a permissive licence.

Code written with AI help is welcome. You answer for every line of it, and you have run the checks yourself.
