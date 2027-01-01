# Porting

Elbowroom runs on RDNA 4 through HIP. Everything else is untested. This page says what is in the way, card by card, and what the engine asks of any other backend. Where it describes an unattempted port, it is a starting point and not a recipe.

A port is **experimental** until it passes the accuracy gate, and it needs somebody with that hardware who looks after it. The maintainers can only test on their own card.

## AMD cards, through HIP

Set the target with `ELBOW_GPU_ARCH=gfx1100 cargo build --release`.

| card | target | what is in the way |
|---|---|---|
| RX 9070 series | `gfx1201` | nothing, this is the tested one |
| R9700 (32 GB) | `gfx1201` | nothing known; untested |
| RX 9060 series | `gfx1200` | the kernels compile; untested. The 8 GB cards need a smaller quant than Q6 |
| RDNA 3 | `gfx1100` and up | the matrix instructions. With those stubbed out the kernels compile |
| RDNA 2 | `gfx1030` and up | the matrix instructions, and the signed-by-unsigned dot product |

**The matrix instructions.** RDNA 4's `wmma` builtins (search `kernels/` for `_gfx12`) are used for the Q8_0, Q6_K and BF16 products, for attention scores and for the indexer of Mistral 5 Nano. RDNA 3 has matrix instructions of its own with other shapes and types. The easy way is a plain loop in their place; for Q6_K, the Q8_0 path of small steps, float products and attention an older plain kernel may serve as a model, and several can still be switched on (`ELBOW_Q6_OLD`, `ELBOW_FLOAT_SLOW`, `ELBOW_ATTN_OLD`).

**Mind the order of sums.** A kernel for reading a prompt and its counterpart for single steps must add in the same order, or the two paths part. Replace both together.

**The dot product.** Everything goes through one helper, `dp4a` in `kernels/common.hip`. RDNA 2 has `sdot4` and `udot4` but not the mixed form; the usual trick is to shift the unsigned side and correct the sum.

## The operating system and the graphics driver

Apart from the runtime, everything the engine asks of a system is in **`src/system/`**, four small files. Each says what its functions promise.

| file | what it promises | without it |
|---|---|---|
| `card.rs`, `room` | the bytes the engine could have on the card now, while other programs use it too | the engine says so and does not share the card |
| `card.rs`, `used` | what all programs hold of the card together. Not the runtime's own count, which takes a freed buffer off at once | the engine waits a fixed time for memory it has freed |
| `file.rs` | the model file as bytes, read when touched, and parts of it dropped from RAM again | needed. The two hints in it may do nothing, but without the dropping the experts are in RAM twice |
| `ram.rs` | the RAM programs could get without anything being swapped out | Mistral 5 Nano's experts are not held in page-locked RAM |
| `process.rs` | a figure that is printed | 0 |

**To add a driver,** write a `Room` for it. One that counts for all programs together can use `Counted`, as amdgpu does; one that gives each program a budget returns that budget. Then put its readings through `shares_well` in `src/system/simulated.rs`. The simulated drivers there test the engine's side. They cannot show that a real driver behaves as we think, so a port stays experimental until it has run on one.

**The numbers in `card.rs` are measured,** on an RX 9070 XT with amdgpu:

| what | now | how to find it elsewhere |
|---|---|---|
| `release_time` | a freed buffer is gone from the count after 50 ms + 60 µs a MiB at the latest | `bench-free`, idle and with the card busy |
| `release_usual` | 25 µs a MiB, for when there is no count | `bench-free` |
| `RESERVE_MIB` | 512 stay free; the driver evicted other programs' memory with about 190 left | `tools/card-memory.py` while you open what you usually have open; it reads amdgpu's files, so another driver needs its own reader there too |

Older AMD cards on Linux have the same files in `/sys`, so only the numbers should need another look. Untested.

## Windows

Unattempted so far. The kernels should not need a change, since AMD's HIP exists for Windows too. What does:

| part | now | on Windows |
|---|---|---|
| `src/system/file.rs` | `mmap`, `madvise`, `posix_fadvise` for the model file, and `O_DIRECT` to read from it past the cache | `CreateFileMapping`, `PrefetchVirtualMemory`, and a way to give the file's pages back |
| `src/system/card.rs` | the card's memory in use, from the Linux driver, and [how that driver behaves](#the-operating-system-and-the-graphics-driver) | it can be left out to start. Later DXGI, which gives each program a budget; the simulated `Budget` is our guess at it |
| `src/system/ram.rs` | the RAM programs could still get, from `/proc/meminfo` | `GlobalMemoryStatusEx`; only Mistral 5 Nano needs it |
| `src/system/process.rs` | page faults from `/proc` | only a printed figure, 0 without it |
| `build.rs` | the kit's Linux layout and library name | AMD publishes the same kit, same versions, as Windows wheels; their layout is unchecked |
| `install.sh`, `run.sh`, `tools/*.sh` | bash, `/sys`, `/proc` | PowerShell, with `VRAM_MIB` set |

**Try this first:** page-lock 25 GiB with `hipHostMalloc`. Windows limits how much RAM a graphics card may use. [CUDA users report about half of the total](https://forums.developer.nvidia.com/t/change-limit-of-50-for-cudahostalloc-pinned-memory-on-windows-10-11/228235); we found no figure for HIP. With 64 GB that would just do, with 48 GB it would not. Without page-locked experts the engine works, but copies are slower.

Then check two things that Windows may do differently: whether launches that need not wait for the ones before them (`hipExtAnyOrderLaunch`) gain anything, and whether the limit you set holds while the desktop wants memory, since Windows may move a program's card memory out to RAM.

WSL2 is no shortcut we can vouch for: the card is reached another way there, `/sys` does not show it, and its limits on page-locked memory may be lower.

## Other backends

All calls to the HIP runtime are in **`src/hip/`**: 21 runtime functions, and a typed wrapper for each kernel. The rest of the engine sees buffers and those wrappers. The device code is 112 kernels in `kernels/`, a file per kind of layer.

There is no general layer for several backends. We would rather shape one around a second backend that exists than guess at it beforehand.

**What the engine asks of a backend**

- Host memory that is page-locked and that kernels can read, 25 GiB of it. If kernels cannot read it, ordinary copies will do, more slowly.
- Kernels that follow addresses: experts sit in many separate allocations, and a kernel gets a list of them.
- A small piece of memory both sides see while kernels run. The card reports the experts it chose there.
- Waves of 32 lanes with sums and maxima across a wave. Another width needs care, since the order of sums depends on it.
- A way to launch work that need not wait for the work before it, to compute beside a copy. Without it everything still works, about 5% slower.
- An honest count of the card's memory in use.

**An order that works.** It is how this engine was built:

1. The plain kernels, checked one kind of layer at a time against dumps from llama.cpp (`check-hc`, `check-gdn`, `check-ffn`, `check-attn`, `check-engram`), then all of them against the exact pass (`check-parts`), which sees smaller faults.
2. The whole pass (`check-forward` to see where it departs, `tools/check.sh exact` for a verdict), then the accuracy gate.
3. Steps of several tokens, then reads, with `check-wide` after each.
4. Only then the fast forms.

## How to check a port

**That the tested card is left alone.** If you change shared kernel files for another AMD card, compare what they compile to for RDNA 4 with the commit you started from:

```sh
python3 tools/compare-kernels.py <commit>
```

You need the ROCm kit for this, not the card. A path of your own behind `#if` should leave all kernels the same. Say in the pull request which ones changed and why. A changed kernel is not a wrong one: the compiler may only have picked other registers. Those that changed have to be tested again on an RDNA 4 card.

**That the port is right.**

The checks go through the engine and not around it, so they run on any backend once `src/hip/` has its counterpart.

| check | on another chip or backend |
|---|---|
| `check-wide`: a read against single steps | must give the same bits. It compares the port with itself, so no difference is excused |
| `check-pick`: choice of attention blocks, and of Mistral 5 Nano's tokens | must agree with the host |
| `check-hc`, `check-gdn`, `check-ffn`, `check-attn`, `check-engram` | small differences from llama.cpp's dump are normal; a layer that stands out is not |
| the two known texts | may differ after a near tie |
| the accuracy gate | must pass. It decides |

The gate's two files need neither card nor llama.cpp and are the same for every backend; see [CONTRIBUTING.md](../CONTRIBUTING.md#the-accuracy-gate).

**What is for AMD only outside the engine:** `build.rs` (compiles the kernels) and the ROCm part and card check of `install.sh`. A port brings its own. `run.sh` and `tools/check.sh` read the size of the card from AMD's driver; set `VRAM_MIB` in `elbowroom.conf` and they do not.

## Notes on each

| backend | what carries over | what must be written anew | who it reaches |
|---|---|---|---|
| CUDA | the most: HIP is modelled on it, and most of the 21 functions have a twin of almost the same name | the matrix kernels, and unordered launches, which are HIP's own; streams would take their place | NVIDIA |
| Vulkan | the design. Buffer device addresses cover the lists of experts, subgroup operations the waves, and cooperative matrices the fast products where a driver has them | every kernel | Intel, NVIDIA and older AMD cards |
| SYCL | the design, and more of the kernels' C++ than with Vulkan | the runtime calls and the matrix kernels | mostly Intel |

If you know neither Vulkan nor SYCL, start with Vulkan.
