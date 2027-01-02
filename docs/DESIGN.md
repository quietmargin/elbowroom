# How it works

Rust on the host, HIP C++ kernels on the card, and few dependencies: the HIP runtime and two crates that decode images.

## The problem

Qwen4-35B-A3B has 40 layers. In each, a router picks 8 of 256 experts for every token. At Q6 the parts are:

| part | size | where it lives |
|---|---|---|
| experts of the 40 layers | 24.6 GiB | RAM, page-locked; the ones in use on the card |
| engram table (looked up by the last few tokens) | 20.3 GiB | the file on disk, 16 rows read per token |
| everything else, the draft block's experts included | 3.7 GiB | the card |

A 16 GB card with a desktop on it has room for about a third of the experts.

## A step

1. **Draft.** The model's own draft block (MTP) guesses up to 3 tokens. It does not pick from the whole vocabulary, which would take longer than it gains, but from the first 65,536 tokens, those seen in the conversation, and all tokens of a script the text is using, such as Chinese or Cyrillic.
2. **Verify.** The trunk takes the last token and the guesses in one pass. A guess holds only if the trunk picks the same token, so drafting changes the speed and not the text. Wrong guesses are taken back: the state that carries over from token to token lives in rings of buffers.
3. **In each layer** the router's choice stays on the card. A small kernel finds which chosen experts are already there, gives the missing ones a slot, and launches their copy out of page-locked memory. Experts already on the card are computed while the copies run.

## The expert bank

One pool of slots for all layers. A slot goes to the expert used least lately, weighted by how often it was used (llama.cpp's ClassLRU rule). The host keeps the counts and hands the card a list of slots to take at each step, so the card never waits for the host.

A slot has the size of an expert. In the Q5 file the last 8 layers have larger experts than the others, and the Q4 file has three sizes, so there is a pool for each size, with the same number of slots per layer. The Q6 file needs one.

**Memory is elastic.** `--vram` is the most the engine may use. The attention caches start small and grow with the conversation; the bank has what is left and gives slots back as they grow. The image encoder is on the card only while an image is encoded. Where an expert sits never changes a result, only the time.

**The bank also makes room for other programs** (`--give-back`, which `run.sh` sets). The engine reads the driver's count of card memory every 0.1 s: before a step, between the layers of a read and the blocks of the image encoder, and while the server waits for a request. What the card holds beside the engine's own buffers belongs to others. If less than the reserve is free, the bank drops all the slots that are missing at once, down to 32 per layer. It grows by one slot per layer a second, and only into memory that stayed free for 30 seconds. The context and images still go by `--vram` alone, so a request does not fail because a browser is open.

## Reading a prompt

A prompt is read up to 16,384 tokens at a time, layer by layer: all of them go through one layer before the next, so an expert is copied about once per read and its weights serve many tokens. Kernels for this path use the card's matrix instructions.

**Going back.** Recurrent layers cannot take tokens out of their middle, so the server keeps copies of what they carry, at the starts of the last messages among other places, and a prompt that differs from what is held goes on from the nearest one. Mistral 5 Nano makes these copies while a read passes their places; Qwen4 ends the read at each.

**Reasoning that a client leaves out.** Some clients send older replies back without their reasoning, and everything after the first of them would be read again. The server remembers the reasoning of its own replies and puts it back where that saves reading 1,024 tokens or more and leaves room for the reply (`src/reasoning.rs`). The model then reads more than the client sent, which can change a reply, and the prompt counts as longer. `--no-keep-reasoning` turns it off.

**One rule holds throughout: reading in one piece and going token by token give the same bits.** Every sum has one fixed order, whatever the number of tokens. That makes most faults visible as a plain difference, and `check-wide` tests it.

## Accuracy

The reference is the exact result: a pass in 64-bit arithmetic over the weights as stored. Weights are used as the file has them, and speed is not bought with accuracy. Adding the same numbers in another order already moves this model's output a little, so two batch sizes of llama.cpp differ too. On short prompts a pass in 64-bit arithmetic (`check-exact`) found neither of the two nearer to the exact result; over the 24,564 positions of the gate, Elbowroom is 9 to 13% nearer to it than llama.cpp b13144, by KL divergence. That comes from the mixes, the small matrices that join the residual streams before every part of a layer: their inputs go into the product in 16 bits, where llama.cpp and our other products round to 8. Of all rounding on the way, that of the mixes cost the most ([findings](FINDINGS.md#where-the-rounding-costs-accuracy)). The figures and limits are in [CONTRIBUTING.md](../CONTRIBUTING.md#the-accuracy-gate).

## One engine, several models

What is the same for every model stands on one side of a line, and each model on the other, in a folder of its own.

- **Shared:** the server, the reply loop with its drafts, sampling, the card memory, the expert bank, the products and the other wrappers around the card.
- **The line** is two traits in `src/forward.rs`. `Forward` is one sequence: step, read, draft, take tokens back, keep a copy and return to it. `OnCard` adds what the card brings along: sharing its memory, images, and a look at the state for checks.
- **A second, smaller line** is in `src/chat_form.rs`: `ChatForm` writes a conversation the way the model was trained on and says how its reasoning starts and ends, `ReplyForm` takes a reply apart into reasoning, text and tool calls.
- **Of the model:** its weights, layers and state, the kernels it launches and in which order, how it reads a long prompt, and the exact pass its results are measured by.

The line goes around the whole model, not around its layers. Kernels are launched together across the parts of a layer and from one layer to the next, and a common "layer" would forbid that. It is crossed once per step, so it costs nothing that can be measured.

Two models share code where the arithmetic is the same: one source, compiled for each shape. Where sharing would put a choice into a hot loop, or would change the kernels of a model that is done, the code is copied instead.

**Half an expert on the card.** Most inputs of the second matrix of a Mistral 5 Nano expert are zero. With the experts in page-locked RAM the bank's slots hold the first matrix and the scales of the second; its weights stay in RAM by column, and a step reads the columns it needs each time. A read brings them into rows on the card first.

`src/models.rs` picks the model by the file's architecture. Mistral 5 Nano runs in the server too, text only. Its draft block is a file of its own (`--draft-model`), and a round's guesses end where the block is no longer sure of them. The shared side can be tested without a card or a model: the tests in `src/generate.rs` run the reply loop on a rule that stands in for one.

## The source

| file | what is in it |
|---|---|
| `src/hip/` | the only place that calls the HIP runtime: the card in `mod.rs`, buffers in `memory.rs`, RAM in pages of 2 MiB in `pages.rs`, argument checks in `args.rs`, and a typed wrapper per kernel in files named as those of `kernels/` |
| `src/system/` | what the engine asks of the operating system and the graphics driver: the room on the card in `card.rs`, the mapping of the model file in `file.rs` (with `hip/` the only place with `unsafe` code), the free RAM in `ram.rs`, printed figures in `process.rs`. `simulated.rs` has drivers that are not there, for tests |
| `kernels/` | the kernels, a file per kind of layer; `kernels.hip` includes them all, `common.hip` has what they share |
| `src/forward.rs`, `models.rs` | what the engine asks of a model, and which model a file is |
| `src/generate.rs` | the reply loop: a prompt read, tokens drafted, checked and taken back |
| `src/memory.rs` | card memory shared out between the attention caches and the bank |
| `src/draft_list.rs` | which tokens a draft may pick from |
| `src/saved.rs` | the conversations that wait in RAM while another one is on the card |
| `src/reasoning.rs` | the reasoning of older replies, put back when a client leaves it out |
| `src/bank.rs` | the expert bank, one per size of expert |
| `src/read_experts.rs` | where a read of many tokens finds its experts: in the bank, or copied to a scratch area in rounds |
| `src/ram.rs` | experts in page-locked RAM, in blocks that are given back while other programs need them; only Mistral 5 Nano uses it |
| `src/give_back.rs` | the rule for giving memory to other programs, on the card and in RAM: the room there is in, a size out |
| `src/quant.rs` | the formats of the weights, unpacked on the host |
| `src/math64.rs` | 64-bit arithmetic for the exact passes |
| `src/qwen4/forward.rs` | Qwen4's forward pass on the card: steps, reads, rollback |
| `src/qwen4/gpu_*.rs` | its layers on the card |
| `src/qwen4/attn.rs`, `gdn.rs`, `ffn.rs`, `hc.rs`, `engram.rs`, `vision.rs` | the same layers on the host: slow, plain, the reference for the kernels; `host.rs` is the pass over them |
| `src/qwen4/exact.rs` | the forward pass in 64-bit arithmetic, for checks; also part by part |
| `src/nano/` | Mistral 5 Nano: sizes and weights in `model.rs`, the pass in 64-bit arithmetic in `exact.rs`, the layers on the card in `gpu_*.rs`, the form of the experts in RAM in `columns.rs`, its draft block in `gpu_draft.rs`, its image encoder in `vision.rs` (64-bit, on the host) and `gpu_vision.rs`, the pass over them in `forward.rs`, its chats in `chat.rs` and `reply.rs` |
| `src/chat_form.rs` | what the server asks of a model's way of writing chats; Qwen4's is in `src/qwen4/chat.rs` and `reply.rs` |
| `src/server.rs`, `template.rs`, `output.rs` | the chat server, the request read, the parts of a reply |
| `src/check/`, `gate.rs`, `replay.rs`, `give_back_replay.rs` | checks and measurements; `check/` has single layers, whole passes, images and sessions in a file each |
