# Elbowroom

A local inference engine for two models, **Qwen4-35B-A3B** and, in beta, **Mistral 5 Nano**, on one AMD RDNA 4 card. It runs models larger than the card at a good speed and leaves room on the card for your desktop.

Qwen4's files are 34 to 49 GiB by quant, Nano's are 53, and a 16 GB card cannot hold any of them. Elbowroom keeps the experts in RAM, copies the ones a token needs to the card while the card computes, and holds its own use of the card to a limit you choose. By default it leaves 2 GB for everything else.

**It makes room while it runs.** Open a browser or start a video, and the engine hands card memory over, even in the middle of a reply. Once the memory is free again, it takes it back. No restart, and the reply keeps its words; it only comes a little slower meanwhile. [How it shares the card](#sharing-the-card)

It is a chat server with an OpenAI-style API, so editors and agents that talk to a local llama.cpp server can talk to it. It takes tool calls and images.

Built and tested on one machine: an RX 9070 XT (16 GB), 64 GB of RAM and PCIe 5 x16, on Fedora and in an Ubuntu container. Reports from other setups are welcome.

## What it does today

This table is for Qwen4-35B-A3B. [Mistral 5 Nano](#mistral-5-nano) has its own below.

| feature | measured or supported |
|---|---|
| Model | Qwen4-35B-A3B, Unsloth's UD-Q6_K_XL, UD-Q5_K_XL or UD-Q4_K_XL, [as published](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). [Which one?](#q6-q5-or-q4) |
| Replies | about 120 tokens/s with Q6, 125 with Q5 and 132 with Q4 over a mix of code, prose and reasoning (roughly 100 to 170 by kind of text) |
| Reading a prompt | about 3,000 tokens/s for prompts of 7,000 to 15,000 tokens |
| Sharing the card | gives memory to other programs within a fraction of a second, and takes it back after 30 quiet seconds. On by default |
| Context | up to 131,072 tokens |
| Card memory | at most 14,256 MiB of 16,304 by default, less while other programs need it |
| RAM | held in place while it runs: 24.6 GiB for the experts of Q6, 22.5 for those of Q5, 19.9 for those of Q4. The server needs up to 1.6 GiB more |
| Accuracy | closer than llama.cpp (b13144) to a pass in 64-bit arithmetic over the same files: with Q6 the same top token on 95.2% of 24,564 positions, llama.cpp on 95.0%; with Q5 95.1 and 94.9%, with Q4 95.0 and 94.9%. By KL divergence it is 9 to 13% closer. [How it is measured](CONTRIBUTING.md#the-accuracy-gate) |

Speeds are from the machine above, with drafting on.

### Q6, Q5 or Q4

| | Q6 | Q5 | Q4 |
|---|--:|--:|--:|
| Made for | 48 GB of RAM or more | 32 GB of RAM | 12 GB cards, 32 GB of RAM |
| RAM the server cannot do without | about 26.3 GiB | about 24.1 GiB | about 21.5 GiB |
| Tokens/s with 14,256 MiB of the card | 120 | 125 | 132 |
| Tokens/s with 10,240 MiB, as on a 12 GB card | 98 | 107 | 118 |
| Disk, with the lookup table of Q6 | 49 GiB | 46 GiB | 44 GiB |
| Distance from Q6 with that table (mean KL, less is closer) | 0.038 | 0.049 | 0.062 |
| Disk, as published | 49 GiB | 40 GiB | 34 GiB |
| Distance from Q6 as published | 0.038 | 0.053 | 0.070 |

Take the highest one that fits. On a 16 GB card Q4 gains little speed for what it loses.

The distance was measured with llama.cpp alone. Two runs of Q6 with different batch sizes are 0.038 apart, so that is as close as this measure gets.

The lookup table is the second of the two files. Those of Q5 and Q4 round more; the one of Q6 fits both as it is, and changes neither the speed nor the RAM. The installer offers either table, and links files you already have.

**32 GB of RAM was tried under a memory limit, not on a real 32 GB machine.** With 25,000 MiB for the engine, Q5 answered at close to full speed, images included. That leaves about 2 GiB to spare next to a light desktop, so keep heavy programs closed.

**No 12 GB card has run this yet.** Q4 was tried on the 16 GB card with the engine held to 10,240 MiB, which imitates the memory of a smaller card but not its slower chip. In that state, and with 25,000 MiB of RAM, its server answered text and images without an error.

**Being looked at:** Q3 for 8 GB cards. The memory works out on paper; its accuracy has not been measured.

### Mistral 5 Nano

The larger model: 95B parameters, of which 7B work on a token. Its full name is NemoChonk-Nano-95B-A7B-Preview, and a preview may still change.

**Support for it is in beta.** It passes the same kinds of checks as Qwen4, but it is days old and has not been through long daily use yet. If a reply looks wrong or the server stops, a report with the server's last lines helps. Read them before you post them: those with "read again" quote a few words of the conversation.

| feature | measured or supported |
|---|---|
| Model | Unsloth's UD-Q4_K_XL with its draft block, [as published](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF). The experts are in the form Mistral released them in |
| Replies | about 80 tokens/s over a mix of code, prose and reasoning (roughly 75 to 105 by kind of text), 65 without the draft block |
| Reading a prompt | about 1,800 to 2,200 tokens/s for prompts of 4,700 to 59,000 tokens |
| Context | up to 131,072 tokens |
| RAM | made for 64 GB. All its experts take about 46 GiB. They are given back while other programs need the memory, and read from the SSD again |
| Disk | 53 GiB |
| Accuracy | the same top token as a pass in 64-bit arithmetic on 98.5% of 24,564 positions. llama.cpp was not run on it. [How it is measured](CONTRIBUTING.md#the-accuracy-gate) |
| Images | PNG and JPEG, up to 1,540 pixels a side, larger ones are made smaller. They need the model's own image encoder (3.4 GB), which the installer offers. One of 700 x 700 takes about 2 seconds before the reply starts, one of full size about 6 |

Its reasoning can be set to less, but not turned off.

**With less RAM it gets slower.** Held to about 29 GiB for the experts, and without drafts, it wrote 39 tokens/s in place of 61. No machine with less than 64 GB has run it.

**To set it up,** choose `N` in the last part of the [installer](#install). It fetches the model with its draft block, 53 GiB, and the image encoder if you want images. Run it again to change to the other model. If you have both, changing `MODEL` in `elbowroom.conf` and restarting is enough.

Its licence is Mistral's own, the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). Read it before you use the model.

## What you need

| part | needed | tested with |
|---|---|---|
| System | Linux. [Windows](docs/PORTING.md#windows) is unattempted and needs some porting | Fedora 45, Ubuntu 24.04 in a container |
| Card | RDNA 4 with 16 GB or more; with Q4, 12 GB should do. RDNA 3 and RDNA 2 need [some porting](docs/PORTING.md) | RX 9070 XT |
| RAM | 48 GB for Q6, 32 GB for Q5 or Q4 with little else running, 64 GB for Mistral 5 Nano | 64 GB, and Q5 and Q4 under a limit of 25,000 MiB |
| Disk | 37 to 60 GB for the model, on a fast SSD: part of it is read while the engine writes. 4 GB more for AMD's ROCm kit | NVMe SSD |

The R9700 uses the same chip as the RX 9070 XT, and the kernels also compile for the RX 9060 series. Both are untested.

## Install

```sh
git clone https://github.com/quietmargin/elbowroom.git
cd elbowroom
./install.sh
```

It installs one part at a time, and you can skip any of them or stop. It never uses `sudo`.

`./install.sh --dry-run` goes through the same steps and changes nothing.

To update, run `git pull && ./install.sh`, then restart the server. It keeps your settings and what is already installed, and builds the engine again.

## Run

```sh
./run.sh
```

The server listens on `http://127.0.0.1:9931`, with the model name `qwen4-a3b` or `mistral-5-nano`. It answers `/v1/chat/completions`, `/v1/models` and `/health`, and is only reachable from your own machine.

### Defaults, and how to change them

**The defaults are for the machine it was built on:** a 16 GB card that also drives a desktop, and 64 GB of RAM. They live in one file, `elbowroom.conf`, which the installer writes.

| setting | default | what it does |
|---|---|---|
| `LEAVE_MIB` | 2048 | card memory left for everything else, in MiB. The engine gets the rest; 0 gives it the whole card |
| `GIVE_BACK` | 512 | when other programs need more than that, the engine gives them card memory so that this many MiB stay free. 0 turns it off. See [below](#sharing-the-card) |
| `CTX` | 131072 | the longest context, in tokens. Memory for it is taken as it grows |
| `DRAFT` | 3 | tokens guessed ahead per step, 0 to 3. They change the speed, not the reply |
| `COPIES` | 16 | states kept in RAM to go back in a conversation without reading it all again, 63 MiB each with Qwen4. The installer sets 4 on a 32 GB machine |
| `PORT` | 9931 | the server's port |
| `MODEL`, `MMPROJ` | set by the installer | the model's first file, and the image encoder's (empty: no images). For Mistral 5 Nano the encoder is looked for next to the model |
| `DRAFT_MODEL` | empty: `mtp-*.gguf` next to the model | the file of the draft block, for Mistral 5 Nano only |
| `LARGE_PAGES` | 0 | 1: Mistral 5 Nano's experts lie in RAM in pages of 2 MiB, so the card mostly stands still for less time when another program takes a lot of RAM. New and off by default ([figures](docs/FINDINGS.md#its-experts-in-ram-given-back-when-programs-need-it)) |
| `VRAM_MIB` | empty: ask the driver | how much memory the card has in total, in MiB. Only needed if the driver gives no size or that of another card. `LEAVE_MIB` is taken off it |

A lower `LEAVE_MIB` gains perhaps 3 to 5% on a 16 GB card, and risks stutter when another program needs the memory. By our sums a 32 GB card holds every Q6 expert at once.

### Sharing the card

You can open a browser or play a video while the server runs. The engine looks at the card ten times a second, also in the middle of a reply. When less than `GIVE_BACK` MiB are free, it drops some experts from the card at once. It takes the room back once the memory has stayed free for 30 seconds, about 100 MiB a second.

- **The words of a reply do not change, only its speed.** In a conversation of 60 turns, replies were 4% slower on average while another program kept taking and freeing 2 to 2.8 GB. With nothing else asking for memory the speed is the same.
- **Not for games.** Even a light one took 1.4 GB within a second, faster than the engine can follow. Stop the server first.
- **It has a floor.** The engine keeps 32 experts per layer, and what a long conversation or an image needs, up to the limit that `LEAVE_MIB` sets.
- **On a card nothing else uses,** set `LEAVE_MIB=0` and `GIVE_BACK=0`. Otherwise the engine keeps 512 MiB free for nobody.

## Small enough to audit

You should be able to trust what you run. Elbowroom is kept small on purpose, so that one person can audit it, with or without an LLM's help.

| what | what you will find |
|---|---|
| Size | 32,000 lines of Rust (6,100 are checks and measurements), 5,000 of GPU code, and a generated Unicode table. [Where everything is](docs/DESIGN.md#the-source) |
| Dependencies | 13 small image reading packages |
| Network | No outgoing connections. The server listens on `127.0.0.1` only |
| Files | The server writes none by default. Two debug variables can save conversations: `ELBOW_PROMPT_IDS` and `ELBOW_DRAFT_PROBE_OUT` |
| Unsafe code | Only in `src/hip/`, which talks to the card, and `src/system/file.rs`, which maps the model file. The compiler refuses it elsewhere, and each use says why it is sound |
| Installer | One script. It names each download and its source, and asks first. Downloaded model files are checked against checksums kept here |
| Not covered | AMD's ROCm kit and the graphics driver, both far larger than the engine |

## Known issues

- **`tool_choice` is ignored:** the model decides by itself whether it calls a tool.
- **A rare wrong token while reading a long prompt.** In the last two searches, one token's values came out different once in about 12,800 reads of the same prompt. Earlier builds showed it more often. When it happens a reply can take other words; it does not crash. The cause is not known.
- The text of a control token inside a message (say `<|im_end|>` in a file a tool reads) is read as that token. llama-server does the same.

## More

- [How it works](docs/DESIGN.md)
- [What was tried, what helped and what did not](docs/FINDINGS.md), useful if you have another card
- [Contributing](CONTRIBUTING.md) and [porting to other cards](docs/PORTING.md)
- [Credits and licences](NOTICES.md)

Elbowroom is MIT licensed. Most of the code and documentation was written by Claude.
