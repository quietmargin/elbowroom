# Credits and licences

Elbowroom is under the [MIT licence](LICENSE). It stands on the work of others.

## Code and methods

**[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT, Copyright (c) 2023-2026 The ggml authors) is the reference for everything the model computes, and parts of this engine follow its source closely:

- the forward pass of the model, the tokenizer, the chat template's behaviour, image sizing and resizing, and the vision encoder
- the expert cache's rule (`llama-moe-cache.cpp`)
- the shape of several kernels, after `gated_delta_net_cuda`, the `mul_mat_q` tiles, `flash_attn_ext_f16` and the tiled Q8_0 product
- `src/unicode_data.rs`, generated from its Unicode tables
- reading a prompt layer by layer, after [pull request 33946](https://github.com/ggml-org/llama.cpp/pull/33946)
- `tests/gate-text.txt`, put together from its documentation
- two prompts under `prompts/`, taken from its documentation

**[achyudh's fork of llama.cpp](https://github.com/achyudh/llama.cpp)** (MIT): work for AMD cards that this engine learned from.

**rocBLAS** (AMD, MIT): the idea of tiling float products over rows and tokens, and of using the matrix instruction for BF16. No code of it is used.

**[Strata](https://github.com/Niko1221/Strata)** (MIT): the first idea for an engine of this kind, and a look at how it scores many tokens at once for the indexer of Mistral 5 Nano. No code of it is used.

**[SmallTide](https://github.com/raspy135/SmallTide)** (MIT, Copyright (c) 2026 Ryan Kojima): the idea of giving card memory back to other programs while the engine runs. No code of it is used.

**Radiance** by StillDeadcode (Apache 2.0; its page is no longer online): its published R9700 results were a reason to believe this could work, and its indexer showed one matrix form serving every number of tokens, and a choice by a sampled limit. No code of it is used.

The MIT licence's text, which covers the parts that follow llama.cpp, is the one in [LICENSE](LICENSE), with the copyright line given above.

## Dependencies

| dependency | licence |
|---|---|
| `png`, `zune-jpeg` and what they pull in | MIT or Apache 2.0 (`zune-jpeg` also Zlib) |
| AMD's ROCm kit, installed separately and not part of this repository | its own licences, mostly MIT |

## The models

Not part of this repository. Qwen4-35B-A3B is by the Qwen team, and its GGUF files are by Unsloth; both are published under Apache 2.0. Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) is by Mistral AI, under the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md); its GGUF files are by Unsloth and name the same licence.
