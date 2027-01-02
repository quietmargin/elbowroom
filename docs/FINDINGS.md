# What was tried

The short form of the development log: what helped, what did not, and what might turn out differently on your card. Everything was measured on one RX 9070 XT (16 GB) with PCIe 5 x16 at Q6, between 14 and 25 December 2026. "A round" is one step of drafting and verifying, about 21 to 27 ms. Figures from different days are not exactly comparable; those side by side in one line are.

The marks in the tables and lists: **[memory]** may turn out differently with more memory on the card, **[link]** with a slower or faster PCIe link, **[instr]** needs RDNA 4's matrix instructions, **[any]** should hold on any card.

## Numbers worth knowing

| what | measured |
|---|---|
| copying an expert (2.46 MiB) to the card | about 41 to 47 µs, 52 to 55 GB/s: the link's limit |
| launching a kernel | 3 to 4.4 µs on the card, 0.6 µs on the host |
| waiting for the card | 16 to 20 µs |
| a round | 1,370 to 1,500 launches |
| one more drafted token in a round | 2.4 to 3.7 ms on a step of about 15 ms |
| experts missing in a long reply | 22 to 28 per token of 320 chosen |
| copies in a 381-token reply | 12.6% of its time |
| the card holds on to a freed buffer | about 20 ms per GiB |
| estimated ceiling with every expert on the card | about 190 tokens/s (from an early model of the work, not measured) |

**Slots against speed [memory].** Fewer slots mean more copies. A short greedy chat, the same reply each time:

| slots per layer | 24 | 36 | 64 | 85 |
|---|---|---|---|---|
| tokens/s | 71 | 88 | 112 | 119 |

A replay of a longer session: 0.75, 1.25, 1.5 and 2 times the slots give +56%, -33%, -55% and -79% copies. With all 256 there are none once they have been fetched.

## Replies: what helped

In the order they were made. Each gain is over the build just before it.

| change | tokens/s | mark |
|---|--:|---|
| Experts in page-locked memory, copied by a kernel | +16 to 23% | link |
| All tokens of a step in one launch per product: 1,303 launches in place of 2,718 | +18% | any |
| Router results through memory both sides see, not copy calls | +8% | any |
| Each distinct expert read once per step (20 of 32 choices are distinct) | +4% | any |
| 90 slots per layer in place of 64 | +7% | memory |
| Drafts chosen from the first 65,536 tokens of the vocabulary and those seen so far | +6% | any |
| Three small stream kernels merged, blocks kept as wide as before | +2% | any |
| The card plans the expert cache itself | +1 to 3% | any |
| Q8_0 products in segments, weights regrouped at load | +8% | any |
| Independent products that share an input in one launch | +3% | any |
| Copies of missing experts run beside the products of those present | +5% | memory, link |
| Drafts may also pick any token of a script the text uses (the first 65,536 have next to no Chinese or Cyrillic) | Russian and Chinese +23%, Japanese +13%, others the same | any |

With every expert on the card there is nothing left to copy, so the changes to copying, slots, cache planning and overlap no longer matter. The time then goes to memory bandwidth and launches.

## Replies: what did not help

- **A draft window deeper than 3 [memory].** Only text that repeats its input gains. Each further token costs about 63 MiB of kept state. With all experts resident a drafted token is cheaper, so this is worth another look on a 32 GB card.
- **More of the vocabulary for every draft.** All of it in place of the first 65,536 tokens: 1% more drafts accepted on English and code, and 7 to 8% slower. German and French are 6 to 7% slower too: their drafts are weaker for another reason than the list.
- **A window that adapts to how sure the draft is.** About 2%; not built.
- **Copying drafts from the context (prompt lookup).** Good on whole files returned unchanged, nothing elsewhere. In real agent sessions about 7% of the output was long copies.
- **DFlash2, a separate drafter [memory].** Measured in llama.cpp, not here. Over nine kinds of text it gave 95 tokens/s with 4 drafted and 87 with 7, against 82 for MTP: far better on maths, code and JSON, worse on prose with 7 drafted. MTP drafts are much cheaper in this engine, and by our estimate DFlash2 would come out 4 to 8% slower overall. On a card with memory to spare it deserves a real test.
- **Smarter cache rules.** Admitting an expert only if it is used often: 27 to 40% more copies. Evicting the least used: 18% more. An exact ClassLRU: 2.7% fewer, about 0.3% of speed. Slots are the lever, not the rule.
- **Filling the cache from the prompt's routing.** At most 2% on the first reply after a change of subject.
- **Merging a small kernel into the next one in a chain.** Slower when the work is then done more than once, or when the merged kernel runs on fewer threads than the ones it replaces.
- **More threads per row for small matrices.** Nothing, or worse, since a row is then read more than once.

## Reading a prompt: what helped

Tokens/s, in the order the changes were made. Each before and after was measured side by side, but the rows on different days, so a row can start a little away from where the last one ended. The first row is the exception: its two figures are from separate runs.

A prompt of 2,048 tokens:

| change | before | after | gain | mark |
|---|--:|--:|--:|---|
| Steps of 256 tokens in place of 4, with kernels made for them (before: at 4,096 tokens) | 173 | 638 | 3.7x | any |
| Layer by layer, so an expert is fetched about once per read | 659 | 899 | +36% | link |
| Q8_0 products with the matrix instruction | 899 | 994 | +11% | instr |
| Attention: a query held for 16 cells, a probability loaded once for 8 values | 1,005 | 1,203 | +20% | any |
| Recurrent layers: gates and decay worked out once per token | 1,202 | 1,282 | +7% | any |

A prompt of 4,096 tokens, all with room for a layer's experts (the next table):

| change | before | after | gain | mark |
|---|--:|--:|--:|---|
| A layer's experts over 2,048 tokens at once, not 256 | 1,355 | 1,506 | +11% | memory |
| Float products tiled over rows and tokens; BF16 with the matrix instruction | 1,506 | 1,776 | +18% | instr, in part |
| Q8_0 weights regrouped, sums in segments | 1,750 | 2,056 | +17% | instr |
| Recurrent layers: four rows of the state at a time | 2,052 | 2,262 | +10% | any |
| Q6_K experts in tiles (costs replies about 2%) | 2,260 | 2,685 | +19% | instr |
| A layer's experts over 4,096 tokens at once | 2,682 | 2,791 | +4% | memory |
| Attention scores with the matrix instruction | 2,785 | 2,956 | +6% | instr |

Two changes depend on the setup too much for one figure:

| change | gain | mark |
|---|--:|---|
| Room for all of a layer's experts during a read | +33% with 8 slots per layer, +3% with 80 | memory |
| Reads of 16,384 tokens, 8,192 at a time through the experts | +12 to 22% on longer prompts | memory |

With all of them, prompts of 7,000 to 15,000 tokens are read at 3,038 to 3,149 tokens/s through the server.

## Reading a prompt: what did not help

- **rocBLAS.** Its ideas did (see [credits](../NOTICES.md)), but its results depend on the number of tokens per call, which breaks the same-bits rule. It is also slow for few tokens and takes 117 MiB of the card.
- **Copying the next layer's experts on a second stream while this one computes.** The card takes turns: at most 4% of a read.
- **The value half of attention with the matrix instruction.** Faster for reads, but slower for single tokens and far less exact.
- **Skipping the last layer for all but the last tokens.** One layer in 40, and the draft block needs its output.
- **Tiles that keep the old order of sums.** No faster. Changing the order once, for reads and steps alike, is what paid.

## Memory

- **The driver's count lags behind.** A freed buffer stays counted for a while. Before the engine waited for it, long reads went 1.0 to 1.5 GB over their budget for some milliseconds.
- **Selecting attention blocks by comparing each with every other** cost 14 ms a round at 53,000 tokens. A histogram over the key's bytes made it flat.
- **Page-locked experts were in RAM twice,** once in the page cache. Giving the file's pages back freed over 20 GB and shortened the pauses seen when a desktop program wants memory.
- **The driver pauses the queue now and then** when the machine is short of memory. That shows as a slow moment in a reply.
- **The driver evicts before the card is full.** With some 190 MiB still free it began to move other programs' memory to RAM. That is why the engine keeps 512 MiB free when it shares the card.
- **How fast programs take memory.** A browser and videos: at most 241 MiB in 0.1 s and 553 in a second. A light game: 1,388 in a second. One desktop, two runs.
- **The image encoder needs looks of its own.** It takes about a second for a large image. Without a look in that time, another program growing by 900 MiB left 181 to 208 MiB free, and up to 121 MiB of other programs were evicted. With one before each block, 266 to 391 MiB and nothing evicted. The waits this needs cost no time that could be measured.

## What the checks can see

Faults put into the kernels on purpose, and which check noticed. `check-exact` compares the distance from a pass in 64-bit arithmetic with llama.cpp's distance; the figure is the ratio after layer 0, on a text and on a prompt with an image, its rows included. Unbroken builds give up to 1.02, and the limit is 1.1.

| fault | ratio | `check-exact` | check of that layer |
|---|--:|---|---|
| 8-bit rounding cut off | 3.8 to 4.7 | over the limit | not tried |
| one expert left out | 1.8 to 2.0 | over the limit | `check-ffn` |
| delta-net decay 1% off | 1.13 to 1.32 | over the limit | `check-gdn` |
| delta-net decay 0.1% off | 1.02 to 1.09 | not seen | not tried |
| attention scores 5% off | unchanged | not seen | `check-attn` |
| rotation of attention's positions 1% off | unchanged | not seen | `check-attn` |

`check-parts` gives every part of every layer the exact input and compares what comes out, so nothing piles up. On Q4, the median distance over the tokens of the part named:

| fault | unbroken | with the fault |
|---|--:|--:|
| delta-net decay 0.1% off; 0.001% | 1.7e-7 | 4.7e-3; 4.8e-5 |
| attention scores 5% off; 0.01% | 1.1e-6 | 2.0e-2; 4.2e-5 |
| gate of attention 0.1% off (seen in the output) | 1.7e-7 | 1.2e-3 |
| one stream's gate in the mix 0.1% off (measured when mixes still took 8-bit inputs) | 7.6e-8 | 3.1e-4 |
| a layer's output added to the streams 0.1% off | 1.4e-8 | 1.7e-4 |
| engram gate 0.1% off | 7.9e-7 | 2.4e-3 |
| shared expert 0.1% off | 2.1e-7 | 3.5e-4 |
| one expert left out | 2.1e-7 | 1.4e-1 |
| rotation of attention's positions 1% off; 0.01% | | other blocks chosen |
| a block's key rotated to its second cell; the indexer's scores without their floor at 0 | | other blocks chosen |

All of them fail. The limit is 5e-6 for the median over all layers; unbroken builds of Q6, Q5 and Q4 stay below 3e-6. The highest is the draft block's mixes: 16-bit inputs leave no steps for the card and the host to agree on, so what shows is the f32 of the kernels.

- **One token proves nothing.** Where a value lies next to an 8-bit step, card and host may round it to different sides, and that token is off by up to 6e-3 in an unbroken build. So medians are held tightly, single tokens only to 2e-2. A fault that touches few tokens, or one layer by less than 2e-4 before its last product, can still pass.
- **`check-parts` runs the kernels of single tokens**, and those of reads for the long attention run only. `check-wide` ties the others to them, bit for bit.
- **Whole passes hide small faults** in all but the first layers: the rounding of the layers before is larger.
- **The same top token as llama.cpp is no test on a short prompt.** On 122 tokens the pass in 64-bit arithmetic agreed with llama.cpp on 112, with the engine on 114.
- **An exact reference does not make the gate sharper.** Q4, two chunks of the gate's text, KL from llama.cpp's file and from the exact result: unbroken 0.031 and 0.035, decay 0.1% off 0.450 and 0.446, attention scores 5% off 0.037 and 0.038. The last passes either way. What it gives is a yardstick that is not another program's rounding.
- **Nor do limits from our own rounded pass.** The same two chunks, limits 0.0374 and 95.0% (1.09 times the rounded pass's 0.0343, 0.7 points below its 95.7%):

  | fault | KL from exact | same top token | |
  |---|--:|--:|---|
  | none | 0.0352 | 95.2% | passes |
  | shared expert 0.1% off | 0.0343 | 95.7% | passes |
  | one expert left out | 0.0347 | 95.9% | passes |
  | indexer without its maximum | 0.0362 | 95.5% | passes |
  | rotation 1% off | 0.0364 | 95.7% | passes |
  | attention scores 5% off | 0.0377 | 95.6% | just over, by less than the standard error of 0.002 |
  | decay 0.1% off | 0.446 | 85.6% | fails |

  `check-parts` sees every one of them. The gate is for the sum of all errors, not for finding one.
- **Few tokens mislead.** 20 tokens of text around an image gave a mean ratio of 1.33 over the layers, 68 and 92 around the same image 1.01.

`nano-parts` does the same for what runs of Mistral 5 Nano so far, its residual streams: 73 places, each given the exact input, on 60 tokens. Unbroken: at most 5.8e-8 for the streams, 2.3e-7 for the inputs read from them; the limit is 5e-7 for every single token, since these are plain f32 sums. The check puts these faults in on every run and fails if one does not show:

| fault | places that show it | largest distance |
|---|--:|--:|
| two streams' weights swapped | 70 of 73 | 2.0 |
| the experts' weights swapped | 28 of 28 | 1.6 |
| what a stream keeps and its share swapped | 72 of 72 | 15 |
| 1e-6 for 1e-5 in the norm | 62 of 73 | 0.93 |
| one stream's share 0.1% off | 62 of 72 | 1.7e-3 |
| one stream's weight 0.1% off | 57 of 73 | 1.1e-3 |
| the experts' input taken after the mixer | 28 of 28 | 1.4 |

Its 32 recurrent layers, the same 60 tokens. Each token starts from the exact state; then the card carries its own state on.

| | count | median | worst |
|---|--:|--:|--:|
| state after a token | 1853 | 7.6e-8 | 1.9e-7 |
| before the last product | 1853 | 1.6e-7 | 4.3e-7 |
| output | 1920 | 8.3e-8 | 3.4e-3 |
| before the last product, own state carried on | 1920 | 2.2e-7 | 4.1e-4 |

- **Tokens next to an 8-bit step can be told apart beforehand.** In 67 of the 1,920 the layer's input rounds to another side in f32 than in f64, and all that follows is off by up to 4e-4. The check finds those on the host and leaves them out of the first two rows, so every other token is held to 1e-6. Without that, a fault of 0.1% in one tap (2.9e-5) would lie below the noise.
- **Over a long text the state drifts about in step with the length:** 1.3e-6 after 480 tokens, 3.5e-6 after 2,040, 1.4e-5 after 8,160, in the worst layer. Not measured further.
- Eight faults go in on every run, tried in 4 layers. The smallest that shows is the one in a tap.
- Put into the kernels once, all seen (median before the last product): norm before the gate 0.97, a sigmoid for SiLU 1.2, the state read before the third update 0.26, the decay after the first update 0.11, one rate of one head 0.1% off 1.4e-5.

Its 8 attention layers: the 60 tokens with every token read and with only the best 16 read, then 2,304 made-up inputs (sums of two of the text's) to pass the real limit of 2,048.

| | count | median | worst |
|---|--:|--:|--:|
| before the last product | 478 | 5.5e-7 | 2.4e-5 |
| output | 480 | 1.8e-7 | 2.3e-3 |
| the best 2,048, output | 256 | 2.0e-7 | 8.2e-4 |

- **Kept keys and values are f16, so they are compared in f16 steps:** 117 of 305,920 are rounded to the other side, none is further off. A relative limit on whole rows would have had to be loosened for those few.
- **Which tokens are read is the same** in all 352 cases with 16, and in all 256 past 2,048 from the exact pass's rows. From the card's own rows one token of 256 exchanges one of its 2,048.
- Eight faults on every run. The weakest, one head's weight in the choice 1% off, shows in only 1 of 8 layers.
- Put into the kernels once, all seen: negative head weights cut to zero, the heads' sum not cut at zero, the newest token never scored, half the heads with the other half's scores, a wrong scale, four tokens sharing the first one's choice. This was before the last two changes for speed.

Its feed-forward parts: 4 plain ones, 28 with experts.

| | count | median | worst |
|---|--:|--:|--:|
| the experts' products alone | 80 | | 9.0e-8 |
| the experts' weights | 1680 | 1.0e-7 | 2.3e-7 |
| output, with experts | 1680 | 9.5e-8 | 5.9e-3 |
| output, plain | 240 | 7.5e-8 | 3.0e-4 |

- **Every token chooses the experts of the exact pass.**
- Steps of 1 and 4 and reads give the same bits, also when the bank is smaller than what the tokens use and the card places the experts itself.
- Seven faults on every run, each seen in all 4 layers it is tried in.
- Put into the kernels once, all seen: weights with the choice's bias in them, the activation without its cap, a block's two halves swapped, a read that adds its parts in another order, the experts' sum not normed.

`nano-pass` runs the whole pass, on the same 60 tokens. These are too few to judge accuracy by; the gate's figures are [below](#how-near-to-the-exact-result).

| | KL median | worst | same top token |
|---|--:|--:|--:|
| the card, from the exact pass that rounds as it does | 1.8e-3 | 1.5e-2 | 59 of 60 |
| the card, from the exact pass without rounding | 1.4e-3 | 1.8e-2 | 59 of 60 |
| those two exact passes from each other | 1.7e-3 | 1.2e-2 | 58 of 60 |

Steps of one and of four, and steps of which some tokens are taken back, give the same bits.

## Where the rounding costs accuracy

The pass in 64-bit arithmetic with llama.cpp's rounding, and the same with one kind of it left out. Q4, the 24,564 positions of the gate, KL from the exact result. The standard error between two rows is about 0.001.

| left out | mean KL | same top token |
|---|--:|--:|
| nothing | 0.0460 | 94.6% |
| 8-bit inputs of the mixes | 0.0378 | 95.1% |
| 8-bit inputs of everything but the experts | 0.0359 | 95.3% |
| 8-bit inputs of the experts | 0.0430 | 94.8% |
| 8-bit inputs of the delta-net | 0.0453 | 94.6% |
| 8-bit inputs of attention | 0.0464 | 94.5% |
| keys and values kept as f16 | 0.0456 | 94.6% |
| scales of 8-bit inputs as f16 | 0.0462 | 94.8% |
| BF16 inputs | 0.0463 | 94.8% |
| as llama.cpp's card code: f32 scales, and one per 32 values for the experts too | 0.0436 | 94.9% |

- **The mixes were the largest source, and cheap to mend.** Their inputs are 16-bit now, taken as two bytes that meet the same weights in two integer products. KL from the exact result, before and after: Q6 0.0442 and 0.0382, Q5 0.0441 and 0.0373, Q4 0.0453 and 0.0386; llama.cpp has 0.0431, 0.0422 and 0.0430.
- **What it costs:** nothing that shows in replies, where the product waits for the weights and not for the arithmetic. A read of 51,516 tokens took 20.8 s in place of 20.3, and takes 20.4 s since the first product of a mix shares out each row too: it has 17 groups of rows, and with one wave for each most of the card stood idle. The bits are the same.
- **Other parts in 16 bits** would gain less each, and most of them have far larger matrices. Not tried.

## Mistral 5 Nano, so far

Every kind of layer runs on the card. Writing a part's output to the three streams and reading the next part's input from them is one kernel, `elb_ns_pass`, launched 73 times a step.

| tokens at once | microseconds a launch | a step |
|--:|--:|--:|
| 1 | 6.3 | 0.46 ms |
| 4 | 6.3 | 0.46 ms |
| 64 | 13.3 | 0.96 ms |
| 256 | 33.6 | 2.4 ms |

- **Two launches with the work over more blocks did not help:** 6.5 for one token, 6.9 for 4, 19 for 64, 38 for 256.
- **Some runs take 11 microseconds a launch for one token from start to end,** with either form and the same build. Why is not known; the recurrent layers show it too.
- **The token table can stay in RAM.** Sending each token's row instead gives the same bits and frees 0.8 GiB, room for 256 of the model's 14,336 experts. It costs 19 microseconds for one token, 25 for 4 and about 0.45 ms for 256, so about 30 ms for a read of 16,384 (calculated). Measured with the table's pages already in memory. What the experts bring shows only once whole steps run.

A recurrent layer is a delta-net with three updates of the state per token: 4 launches for a step, one fewer than Qwen4's, because gate and norm are done by the state kernel.

| tokens at once | microseconds a layer | all 32 layers |
|--:|--:|--:|
| 1 | 126 | 4.0 ms |
| 4 | 142 | 4.5 ms |
| 64 | 282 | 9.0 ms |
| 256 | 804 | 25.7 ms |

- **Reading the weights sets the time of a step:** 60 MB a layer for q, k, v, the gate and the rates, about 1.9 GB a step.
- **All three updates from one read of the state did not help.** The three products with the keys can be taken at once and corrected by the keys' products with each other: as exact, and within 1% of doing them in turn, for one token and for 256. Two rows of the state a wave in place of four: the same.
- **Gate and norm in the state's launch:** 3 microseconds a layer less for one token, 2 for 4.
- **The slow runs again:** in some processes a layer takes 142 to 147 microseconds for one token, about 3 more a launch.

An attention layer, in microseconds, by the tokens that came before. Up to 2,048 every token is read and nothing has to be chosen: 6 launches, 4 more after that.

| tokens at once | 1,000 | 4,000 | 32,000 | 128,000 |
|--:|--:|--:|--:|--:|
| 1 | 95 | 153 | 224 | 443 |
| 4 | 95 | 159 | 265 | 588 |
| 256 | 671 | 1,521 | 5,700 | 21,100 |

- **Two launches made one, and fewer values a wave for steps:** 4% less for one token up to 2,048 tokens, 11% past them.

A feed-forward part with every expert it needs already on the card:

| tokens at once | with experts | plain |
|--:|--:|--:|
| 1 | 201 | 149 |
| 4 | 354 | 169 |
| 64 | 1,622 | |
| 256 | 2,694 | 2,700 |

- **A row of the experts' second matrix is shared out over 32 lanes, not 8:** with 8, a step had too few waves to fill the card. 328 to 201 microseconds for one token, 660 to 354 for four.
- **In a read, the sums of four parts at a time instead of a loop over single ones:** 2,900 to 1,620 for 64 tokens, 4,290 to 2,690 for 256. The order of the sums, and so the bits, stay those of a step.
- The plain parts are slow in a read because their second matrix is too wide for the newer products. Only 4 layers have one; not looked into.

The whole pass, text only, without drafts, 400 tokens after a prompt of 60. Missing experts are copied from the file's mapping, with its pages in memory.

| slots a layer | buffers on the card | median a token | mean | experts copied a token |
|--:|--:|--:|--:|--:|
| 64 | 10.1 GiB | 24.4 ms | 25.7 ms | 104 of 280 |
| 100 | 13.2 GiB | 19.8 ms | 20.2 ms | 73 of 280 |

- **1 GiB of card memory is worth about 2.5%** with the experts in page-locked RAM: median 18.0 and 18.1 ms with `--vram=14256`, 18.4 and 18.6 with 13232 (77 and 86 experts copied a token, 400 tokens, two runs each).
- **About 50 tokens/s, one run each.** The text is the same with both.
- Everything but the experts takes 4.5 GiB, with caches for 4,096 tokens.

### Reading its prompts

A prompt goes through layer by layer, as with Qwen4. The mixers take 256 tokens at a time, the experts more, and each expert the bank lacks is copied once per layer and read.

| prompt | experts 256 at a time | 1,024 | 2,048 | 4,096 |
|--:|--:|--:|--:|--:|
| 3,448 | | 1,686 | 1,825 | 1,863 |
| 8,036 | 1,443 | | 2,220 | |
| 15,254 | | 2,135 | 2,306 | 2,384 |
| 45,758 | | 1,849 | 1,972 | 2,014 |

- **In tokens/s, through the server, one run each,** `--vram=14256` with all experts in RAM. Prompts of a few hundred tokens: about 600. Before, four tokens at a time, about 140 (from the step times below).
- **2,048 was taken.** 4,096 reads 2 to 3% faster, but its work buffers are larger and come out of the bank's room.
- **Same bits** as single steps, in reads of 700, 1,050 and 2,098 tokens; in the server also with reads of 4,096 in place of 16,384 tokens, and with the bank's size jumping.
- While a read lasts, the streams and the last part's output of all its tokens are on the card, 49 KB a token. The bank gives up the room and takes it back at the next step.
- Replies after a prompt of 8,000 tokens: 56 to 59 tokens/s without drafts.
- **Card memory outside the engine's buffers:** about 750 MiB, less than the 950 allowed for with Qwen4.

### Several tokens in one step

`--vram=14256`, all experts in RAM, 480 tokens of one text, two rounds within 0.5 ms of each other.

| tokens | median | experts copied |
|--:|--:|--:|
| 1 | 16.5 ms | 51 |
| 2 | 20.8 ms | 101 |
| 3 | 24.8 ms | 150 |
| 4 | 28.9 ms | 198 |

- **A further token costs a quarter of a step,** because it brings experts of its own. With wrong tokens in the step, as from drafts that do not hold, it is 0.4 to 2 ms more. So drafts must hold more often than with Qwen4 to gain anything.

### How often its draft block guesses right

The card wrote 24 replies of up to 500 tokens; then the block, in 64-bit arithmetic, guessed three tokens after every token (`nano-draft-probe`). The speeds are worked out from that and the step times above, with about 1 ms assumed for a guess; without drafts 60.6.

| | first guess holds | window of 3 | stops when unsure |
|---|--:|--:|--:|
| code, edits, tool calls | 68 to 85% | 64 to 86 | 80 to 95 |
| reasoning | 76 to 82% | 71 to 78 | 82 to 89 |
| English prose | 46 to 57% | 51 to 58 | 66 to 72 |
| five other languages | 42 to 58% | 46 to 54 | 64 to 71 |

- **A fixed window of 3, as for Qwen4, would make prose slower.** "Unsure": the product of the block's own probabilities is below 0.6.
- **The list of the first 65,536 tokens is right here too.** Half of it does as well, twice as much is 2 to 3% slower, all tokens 8%, German and French included.
- **The time of a guess matters more than the list.** With 2 ms in place of 1, prose gains next to nothing.

### With its draft block on the card

The same 24 requests to the server, up to 500 tokens each, with up to three drafts and without, 14,256 MiB, one run each. Every reply is the same word for word, sampled ones included.

| tokens/s | without | with |
|---|--:|--:|
| code, edits, tool calls | 57 to 61 | 72 to 89 |
| reasoning | 60 to 62 | 82 to 94 |
| English prose | 59 to 61 | 63 to 71 |
| five other languages | 61 to 65 | 65 to 74 |
| mean | 60.9 | 75.4 |

- A guess takes 1.1 to 1.3 ms, and 2.6 to 3 when it may be any token of the vocabulary.
- The block has no kernel of its own: its single stream goes through the kernel for three, with weights that leave two out. Its experts are one more layer of the bank.
- Against the block in 64-bit arithmetic with the same rounding its output is off by 0.6 to 0.7%, by 0.9% at worst; rounding itself makes 1.3 to 2.6%. The guesses are the same, but for the third at 3 places of 58.
- A wrong guess never shows in a reply, so a damaged draft block would only make it slower. The checks therefore compare the block's own bits, and how many guesses were made and held. Both stay the same while card memory and RAM come and go between the steps (`nano-draft` with `ELBOW_BUDGET_JUMPS`), and in the server over a prompt of 9,700 tokens, turns after it, an edited message and tool calls: with random sizes of the bank (865 changes), and with another program taking 6 GiB of RAM.
- **When to stop.** Eight requests of up to 300 tokens, sampled, two rounds, all tokens over all seconds: without drafts 59.2 both times; going on while the product of the block's probabilities is at least 0.5: 74.5 and 73.7; 0.6: 76.1 and 75.1; 0.7: 74.8 both times; 0.8: 72.2 and 74.0. It is 0.6.
- **Its experts share the bank.** With all of them on the card, 1.7 GiB that the trunk's then lack, the same requests came to 72.6 and 74.4. Left out again.
- **1 GiB less for the desktop gained nothing measurable here** (75.2 and 74.2): the desktop itself used about 1.4 GiB, so the engine could take 185 MiB more and no further.
- Kept from swapping, the engine was 2% faster with drafts, in both of two rounds.
- A reply that fills the context ends three tokens earlier with drafts: the server keeps their places free.

### How near to the exact result

The gate's text in 12 pieces of 4,096 tokens, each begun with `<s>`, 24,564 positions compared, one token at a time. The reference is the pass in 64-bit arithmetic, which was itself compared with Transformers, layer by layer.

| distance from the exact result | mean KL | same top token |
|---|--:|--:|
| the exact pass, rounding as llama.cpp does | 0.00160 | 98.4% |
| the card | 0.00166 | 98.4% |

- **Perplexity** 3.3677 on the card, 3.3662 exact. Standard error of the card's KL: 0.00004.
- **The limits** first followed Qwen4's rule, from one rounded pass: a KL of at most 0.00174 and at least 97.7%. They now come from five, see below.
- **Rounding costs this model far less than Qwen4,** whose rounded pass is at 0.045.
- llama.cpp itself was not run on it.
- The two reference files took 90 minutes each, two pieces at a time, 12 GiB each. Now many tokens go through each matrix together (`Math::many`), and the bytes are the same: with a build for the machine's own processor and four pieces at a time, four pieces take 9 minutes without rounding and 4½ with it, so a file about 27 and 14 minutes. Compared were the first four of the twelve pieces on a Ryzen 9 9950X3D.

**One rounded pass was too few.** Five of them, 8-bit inputs with 125 to 129 steps on each side of zero, all about equally coarse:

| | mean KL | without the worst 24 positions | over 0.1 | over 0.5 | largest | same top token |
|---|--:|--:|--:|--:|--:|--:|
| 125 steps | 0.00168 | 0.00152 | 23 | 0 | 0.28 | 98.47% |
| 126 | 0.00170 | 0.00149 | 15 | 1 | 2.41 | 98.46% |
| 127, as llama.cpp | 0.00160 | 0.00147 | 13 | 0 | 0.34 | 98.41% |
| 128 | 0.00156 | 0.00145 | 14 | 0 | 0.25 | 98.53% |
| 129 | 0.00152 | 0.00141 | 9 | 1 | 0.52 | 98.53% |
| **limits** | | 0.00160 | 24 | 2 | | 97.78% |
| the card, indexer's scores as first built | 0.00166 | 0.00151 | 19 | 0 | 0.37 | 98.38% |
| the card, scores with the matrix instruction | 0.00175 | 0.00150 | 15 | 1 | 2.88 | 98.52% |

- **Jumps belong to the model, not to one kernel:** two of the five rounded passes have one over 0.5 as well. Under the old rule the limit would have been anything from 0.00166 to 0.00185, by which pass it was taken from.
- **The rule was written down before the other four passes were made** and not changed after. It is in [CONTRIBUTING.md](../CONTRIBUTING.md#the-accuracy-gate).
- **The limit for jumps over 0.5 is weak:** it rests on two in five passes. It sees a build that jumps often, not one that jumps a little more than it should.

Faults put into the kernels, the whole text each:

| | without the worst 24 | over 0.1 | over 0.5 | same top token | gate | `nano-parts` |
|---|--:|--:|--:|--:|---|---|
| decay 0.1% off | 0.03617 | 2,387 | 157 | 93.38% | seen | |
| decay 0.01% off | 0.00295 | 34 | 0 | 97.97% | seen | |
| the last of 10 experts left out | 0.00551 | 99 | 3 | 97.20% | seen | |
| attention scores 5% off | 0.00265 | 26 | 1 | 98.11% | seen | |
| indexer's queries cut to 8 bits of mantissa | 0.00142 | 13 | 1 | 98.46% | **not seen** | seen |
| indexer's sum not cut at zero | 0.00146 | 13 | 1 | 98.53% | **not seen** | seen |

- **The gate is nearly blind to the indexer.** The old rule passes the same two faults. Which tokens stand at the edge of 2,048 matters little to the output on pieces of 4,096 tokens. `nano-parts` finds 63 and 173 of 256 tokens with other picks; the unbroken build has at most one. A change to the indexer needs both checks.
- Empty cells were not run in this round.

### Waiting after tool calls

A session with a coding agent, 31 requests of up to 112,000 tokens, had long waits after tool calls. Worked out from the client's times and the sizes of its prompts, with a model that explains 98% of the differences between requests:

| part of the reading | share |
|---|--:|
| the tokens themselves | 46% |
| attention, whose indexer scores every earlier token | 36% |
| ending the read for a copy at the start of each of the last 8 messages, about 0.5 s each time | 18% |

On every second request the client left the reasoning out of two older replies, and the turns after them were read again: about 300,000 tokens in all.

**Copies made inside a read, and reasoning put back.** A session made for this, 9 requests of up to 27,000 tokens with five tool results each, from a client that leaves reasoning out in the same way:

| | tokens read | time reading |
|---|--:|--:|
| before | 48,973 | 38.9 s |
| copies inside the read | 48,973 | 28.4 s |
| reasoning put back as well | 26,516 | 17.1 s |

- The first 7 requests again, twice each: 37.5 and 37.5 s before, 27.3 and 28.2 s with copies inside the read.
- **Same bits:** the copies are those of a read that ends at each place (`nano-draft`), and the state and replies in the server are the same with both builds.
- With the reasoning put back, the replies are those a client gets that never left it out.
- **Pauses of 3 to 10 s came in some runs of either build,** outside reading and writing, when free RAM and swap were both used up. They are not part of the times above.
- Qwen4 still ends its reads for the copies.

### Long contexts, and the indexer's scores

Reading slowed to half between 16,000 and 117,000 tokens. A profile of a read from 68,000 to 120,000 tokens: 37% of the kernels' time went into the indexer's scores, which every token gives to all earlier ones, and 14% into picking the best 2,048. The scores now come from the float matrix instruction, 8 tokens a wave, one kernel for steps and reads.

| a layer's attention, 256 tokens at once | before | with the matrix instruction |
|---|--:|--:|
| 32,000 tokens before | 5.5 ms | 2.2 ms |
| 128,000 tokens before | 21.1 ms | 8.0 ms |
| of that the scores (profiled) | 14.4 ms | 1.4 ms |

In the server, two runs each in turn, a conversation that grows to 121,000 tokens:

| tokens/s | before | with the matrix instruction |
|---|--:|--:|
| reading 8,400, to 15,700 | 1,990 and 1,998 | 2,182 and 2,177 |
| reading 27,300, to 64,000 | 1,510 and 1,515 | 2,043 and 2,012 |
| reading 19,200, to 117,000 | 1,026 and 1,027 | 1,610 and 1,605 |
| reading 3,400, to 120,700 | 841 and 850 | 1,251 and 1,249 |
| writing at 117,000 | 58.3 and 58.3 | 62.4 and 63.3 |

- **Replies change,** as the last bits of the scores do and near-ties are picked otherwise. Steps and reads still give the same bits.
- **Against 64-bit arithmetic** (`nano-parts`) the picks are those of the kernels before. Over 16,376 picks in a piece of the gate's text each of the two differs from 64-bit scores in one token. The error of a score is twice what it was, about one step of f32.
- **The accuracy gate passes** with limits from five rounded passes ([figures](#how-near-to-the-exact-result)). With limits from one it was missed by a hair: KL 0.00175, limit 0.00174. One position of 24,564 made the difference, with a KL of 2.88; without it the mean is 0.00163. The cause is one near-tie (3.0841517 against 3.0841413) 372 tokens earlier: the same exchange put into 64-bit scores gives the same 2.877059. Of 12 other exchanges of the last pick for the next, each put into 64-bit scores alone, two did it as well.
- **Tried, no gain:** other sizes of the scores' buffer, from a quarter to eight times. Four times took twice as long at 128,000 tokens.
- **After this, picking the best 2,048 was the largest part** of attention at 128,000 tokens, about 70%. See below.
- **Counted, not built: leaving out blocks of keys that cannot reach the choice,** by the smallest and largest value of each of a block's 128 columns (Strata's idea), or by its middle and radius. Keys and queries of all 8 layers from a read of code to 126,000 tokens and one of prose to 104,000, 8 tokens each at up to 15 lengths. Blocks of 8 or more: none ruled out at any length, though 88 to 93% of the blocks of 8 hold no chosen token past 60,000. Blocks of 4: under 1% on average. Blocks of 2: 4 to 24%, which the bounds themselves would cost more than. Neighbouring tokens' keys are too unlike: the bound of a block of 8 is typically 6 times the limit or more.

### Picking the best 2,048

The choice went over all scores seven times, and counted them by one byte at a time, most of them in the same few counters. Now a sample of 4,096 scores says about how high the limit is, one pass over all scores keeps what is above it, at most 4,096, and the exact choice is made among those (`elb_na_pick`). The idea of a sampled limit is Radiance's and NVIDIA's.

| a layer's attention, made-up keys | before | with the sampled limit |
|---|--:|--:|
| 32,000 tokens before, 1 at once | 0.25 ms | 0.21 ms |
| 32,000 tokens before, 256 at once | 2.3 ms | 1.6 ms |
| 128,000 tokens before, 1 at once | 0.43 ms | 0.27 ms |
| 128,000 tokens before, 256 at once | 8.0 ms | 3.3 ms |

In the server, two runs each in turn, a conversation that grows to 119,000 tokens:

| tokens/s | before | with the sampled limit |
|---|--:|--:|
| reading 11,300 | 1,650 and 1,979 | 1,862 and 2,080 |
| reading 3,000, to 14,600 | 1,547 and 1,605 | 1,584 and 1,550 |
| reading 48,600, to 63,400 | 2,128 and 2,111 | 2,294 and 2,266 |
| reading 3,000, to 66,600 | 1,293 and 1,320 | 862 and 1,305 |
| reading 49,000, to 115,800 | 1,776 and 1,776 | 2,131 and 2,114 |
| reading 3,300, to 119,300 | 1,145 and 1,088 | 1,363 and 1,354 |
| writing at 119,300 | 60.4 and 60.9 | 63.4 and 63.0 |

- **The same tokens are chosen, so replies do not change.** 1.8 million choices in a read of code and one of prose, each made by both kernels: none differs. The six replies were the same in all four runs.
- **The 862** is one pause of about a second. The same request took the usual time in the other run, with the same work; swap was full.
- **The sample is a guess, the choice is not.** In those reads 404 choices of 1.8 million needed a second or third limit, none a count over all scores, which is what follows after three. `check-pick` has scores made to mislead the sample and fails if one of these ways was not used.
- **Runs of 4 neighbours in the sample.** With runs of 16 one choice in 100 needed a second limit; with single scores 7 in a million. The speed of these was not compared.

### Several conversations, saved to RAM

The card holds one conversation. An agent and its subagents take turns, and each used to be read again from where it parts from the one before. Now the server saves a conversation that a prompt leaves by 1,024 tokens or more, and loads it when it comes back (`src/saved.rs`; `--saved=<MiB>`, 4096 unless given).

| tokens | size | saved | loaded | read instead |
|---|---|---|---|---|
| 20,000 | 249 MiB | 12 to 37 ms | 16 to 19 ms | 14.5 s |
| 50,000 | 579 MiB | 50 to 72 ms | 26 to 31 ms | 28 s |
| 100,000 | 1,128 MiB | 93 to 188 ms | 32 to 33 ms | 69 s |

- **A main chat and three subagents taking turns,** 17 requests of up to 23,000 tokens, with drafts: reading 94 s without, 41 s with, the whole run 112 and 62 s. Writing is as fast. The longer the conversations, the larger the gain.
- **Same bits** after every return, also with card memory and RAM changing in between (`nano-save`), and the same replies in the server: with a client that left in the middle, a context almost full, and another program taking 6 and 11 GiB of RAM.
- When other programs need RAM the experts go first, down to four fifths of the most there were, then the conversations, oldest first. Under 11 GiB of pressure all went, and the prompts were read again as before.
- Qwen4 does not have it yet.

### Its experts in RAM, given back when programs need it

All 14,336 experts take 44.6 GiB, on a machine with 60. They are held in blocks of 255 MiB (`src/ram.rs`). While less than 4 GiB is left for other programs the blocks go, those with the experts fetched longest ago first; a missing expert is read from the SSD past the system's cache. 100 slots a layer on the card, no drafts.

| experts in RAM | median | read from the SSD a token |
|---|---|---|
| the file's mapping, its pages in memory | 19.4 ms | |
| all | 16.9 to 17.2 ms | 0 |
| 40.8 GiB, just started | 19.0 ms | 2.1 |
| 35.9 GiB, just started | 23.6 ms | 4.8 |
| 35.9 GiB, after 2,100 tokens of one text | 17.3 ms (38 GiB: 17.2) | 0.34 |

- **400 tokens after a short prompt, one run each but the second row, three;** the last row is 600 tokens of another text. A read from the SSD costs 1 to 1.5 ms in a step. Through the system's cache, dropped again afterwards, it was 1.7.
- **More of the card's threads for each copy.** 4 blocks of 256 threads an expert, as Qwen4 has them, do not fill the link when a layer misses only one or two. 28 launches, experts of 3.3 MB, from 24 GiB of page-locked RAM:

  | experts a launch | 4 blocks | 8 | 16 | 32, 64 |
  |--:|--:|--:|--:|--:|
  | 1 | 4.8 ms | 2.7 | 2.0 | 2.0 |
  | 2 | 4.4 ms | 3.5 | 3.5 | 3.5 |
  | 3 and more | the same in all | | | |

  With 16 in the server, median of four replies of 300 tokens: 60.5 to 62.5 tokens/s without drafts; with drafts a story 69.5 to 70.5, a sum 91.9 to 92.0. The same replies. Qwen4's own number was not tried.
- **Copies beside products gain nothing here,** unlike in Qwen4. The first products of the experts on the card ran while the others were copied, same bits. Medians over two starts each: 62.2 tokens/s against 62.5 without drafts, with drafts 70.4 against 70.5 and 92.2 against 92.0. Left out.
- **Which experts are rare depends on the subject.** In 16 texts of some 1,000 tokens, each left 26 to 50% of the experts unused, but only 1.2% were used by none. The 30% that the other 15 texts used least got 21% of a text's choices in the median and 39% at worst. So no fixed list decides what goes.
- **Same bits** with the RAM jumping between 1 and 12 blocks before every step.
- **A program that takes 12 GiB in bursts** gets them. Least RAM available: 3.8 GiB at 1 GiB/s, 2.9 to 3.3 at 4 to 6 GiB/s in three runs each with the engine kept out of swap (one run at the slower rate).
- **"Page-locked" memory is not locked.** The runtime backs `hipHostMalloc` with shared memory that the system may swap out (`Locked: 0 kB` in `smaps`). When free RAM ran out in such a burst, with 5 to 6 GiB still counted as available, the card's work stood still for 5 to 10 s. Our reading: the system tries to swap the blocks out and the driver stops the queue each time. With swap off for the engine alone (`systemd-run --user --scope -p MemorySwapMax=0`) the longest pause in a burst was 0.6 s, and 0.3 at 1 GiB/s. One pause of 2 s later in a run is not explained. 
- **Qwen4 has the same pauses, shorter.** Q6, a reply running while another program three times took RAM until about 3 GiB were available, two runs each:

| | tokens/s | longest pause | all long pauses |
|---|--:|--:|--:|
| nothing else running | about 119 | | |
| as it is | 85 and 97 | 7.3 and 2.7 s | 9.6 and 5.2 s |
| swap off for the engine | 103 and 104 | 2.3 and 2.3 s | 2.8 and 2.9 s |

- **The system also moves the blocks about, and the card stands still for that too, with no swapping at all.** When a program asks for 2 MiB pages (`MADV_HUGEPAGE`), the system makes room by moving 4 KiB pages together, ours among them. The driver's own count of the time it stopped the card (`/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`) accounts for most of each long pause. Nano, a reply of 1,500 tokens while another program three times took up to 12 GiB, swap full the whole time and nothing swapped:

| the other program's pages | runs | card stopped | longest pause |
|---|--:|--:|--:|
| 4 KiB, engine just started | 1 | 0.04 s | 0.10 s |
| 2 MiB, first time after a start | 3 | 5.0, 5.6, 12.4 s | 1.8 to 2.8 s |
| 2 MiB, later times | 5 | 0 to 1.5 s | 0.06 to 0.5 s |

  With `HSA_USERPTR_FOR_PAGED_MEM=0` Qwen4 was still stopped for 1.0 and 0.3 s.
- **Once stopped, the card stays stopped until memory is free again.** During an accuracy gate with about 46 GiB in blocks, another process read a file of 3.4 GB and ended. The card did nothing for two minutes more, with some 500 MiB free, and went on at once when that file was dropped from the system's cache. Compiling beside a gate cost another 75 s.
- **Blocks made of 2 MiB pages are mostly stopped for less: a switch, `LARGE_PAGES=1`, off by default.** The system leaves a page alone that is already as large as the one it wants. The blocks then lie in memory of our own (`mmap`, `MADV_HUGEPAGE`, `hipHostRegister`), about four fifths of it in large pages. A reply of 1,500 tokens while another program three times took up to 12 GiB in 2 MiB pages, the two taking turns; time the card was stopped, median and range:

| Nano | starts each | as it was | large pages |
|---|--:|--:|--:|
| first time after a start | 5 | 5.9 s (4.4 to 6.8) | 1.9 s (1.0 to 3.5) |
| second time | 5 | 0.3 s (0.04 to 1.3) | under 0.02 s |
| free RAM in pieces before the start | 9 | 11.1 s (10.2 to 11.9) | 2.9 s (1.3 to 10.7) |

  Same replies, and as fast when nothing disturbs them (76 and 77 tokens/s). Blocks come back during replies in 11 ms each where it was 26, without a pause over 0.1 s. Swap was full throughout; with room in it this was not tried.
- **The longest single pause can still be long.** With RAM in pieces it was 2.2 to 3.1 s as it was; with large pages 0.4 to 2.1 s in seven starts of nine, 4.1 and 7.8 s in the other two. Blocks are given back between steps only. If the card is stopped within a step while RAM is short, nothing is given back, and it waits until the other program lets go.
- **For Qwen4 large pages are worse,** so it does not get them. Its experts are one block that is never given back. With 13 GiB still available the card was stopped for 0.1 to 1.0 s the first time in five starts, and not at all without. With RAM taken down to about 1.3 GiB, ten replies each: 27 s (21 to 31) against 16 s (12 to 20).
- **An idle server gives RAM back too.** A program that took 5 GiB in 3 s: 3.9 GiB still available at the lowest, about 15 ms a block. The engine had its blocks back 40 s after the program ended.

### Its image encoder

Pixtral's form: patches of 14 x 14 pixels, 30 layers of width 2,048, every patch sees every other, then 2 x 2 patches become one row for the model, with a break row after each line of the grid. `check-nano-vision` and `nano-image`.

- **Two encoders that are both right end far apart.** Given the same input, every part agrees within 3e-4 with llama.cpp's on the processor, and within 1.3e-3 on the card. Over 30 layers such differences grow: at the end llama.cpp is 1.1% away from 64-bit arithmetic for an image of 17 rows and 17% for one of 383 rows, the card 1.5% and 8% from that arithmetic with llama.cpp's roundings. So a check has to take each part alone; the distance at the end says little.
- **Time on the card**, without loading the weights: 23 ms for 17 rows, 0.29 s for 383, 0.49 s for 649, 3.4 s for the largest image (3,079 rows, 12,100 patches), which takes 885 MiB besides the weights' 3.4 GB.
- **In the server,** loading the weights from the SSD and reading the rows included: 1.7 to 2.4 s for an image of 700 x 700 (3 requests), 5.8 to 6.2 s for one of 1,540 x 1,540 (4 requests).
- **Reading the encoder's file the usual way stopped the card for good.** The server holds experts in all the RAM but 4 GiB. Its 3.4 GB then went through the system's file cache as well, and the first request with an image was still waiting after 100 and 200 s, with the card stopped as described above. Read past the cache, 16 MiB at a time, the same requests took 4.9 and 9.7 s, with the card stopped for 1.4 and 1.8 s of them, and later images next to nothing.
- **Photos are turned as their EXIF data say, for both models; llama.cpp leaves them as they are stored.** It matters for text: of a drawn table of 12 rows Nano wrote 10 down right, and 4, 0 and 3 when it was turned by 90, 180 and 270 degrees, without a word about it. Qwen4 made the same kind of mistakes. With the note in the file, every turn of three pictures gave the reply of the upright one, in both models.
- **A conversation that waits in RAM keeps the numbers of its images.** They stand for the images' rows in the list of what was read. Given to another image, a number would have made one chat go on with the picture of the other.

### Only the columns that are needed

After the activation and its rounding, 86% of the values that go into an expert's second matrix are zero (three replies of 500 tokens: code, prose, reasoning). One token needs 572 of the 4,096 columns of an expert, the tokens of a step of four together 756. So the card keeps only the first matrix of an expert and the scales of the second. The second lies in page-locked RAM by column, and `elb_mxs_down_cols` reads the columns it needs at every use and multiplies while they arrive. There are 169 slots a layer where there were 89, and experts are copied 35 times a token instead of 77.

| tokens/s with drafts, the same replies | before | now |
|---|--:|--:|
| a story | 70.8 | 80.1 |
| a sum | 92.7 | 105.2 |
| code | 73.5 | 81.6 |
| 400 tokens after 20,000, prose and code | 70.2, 67.5 | 79.1, 75.8 |
| 400 tokens after 60,000, prose and code | 70.3, 66.4 | 79.1, 78.3 |
| without drafts, a story | 62.7 | 67 |

- **Same bits.** Block sums are whole numbers, so a zero left out changes nothing, and the sums keep their order. `nano-parts` compares the products before they are rounded, and steps and reads with RAM for 76 experts only. Six faults put in by hand are all found; two that only changed the order of adding were not before the products were compared alone.
- **Many threads have to wait at once.** 28 layers' products of one token, columns included: 6.6 ms with one block of threads an expert, 2.2 with eight, each with its own 512 columns. The last three levels of the sum are then left to `elb_nx_sum_split`.
- **The card reads RAM in units of 256 bytes.** Random pieces of 256 or 512 bytes come at 52 GB/s, a column of 384 at 40.
- **Prompts.** `elb_mx_rows` brings the columns that any of an expert's tokens needs into rows for the products of a read. Up to 1,300 tokens are mostly read faster, by up to 10%. In a long read, 2,048 tokens at a time go through a layer's experts, and adding columns to those already there made it 11 to 18% slower. There the whole matrix is fetched once, which leaves 1 to 5% slower than before, from 4,600 to 59,000 tokens.
- **Less RAM, less gain.** An expert on the card now needs its columns in RAM as well, and one read from the SSD has to be brought into columns first (0.3 ms on one thread, now spread over four). 400 tokens without drafts: with 45 GiB of experts in RAM 18.2 to 16.4 ms a token, with 37 about the same as before, with 29 about 4% slower.

## Traps in measuring

- The first run of a series is slower. Compare from the second on, and run both builds within the same hour.
- Text whose table rows are already in the page cache runs up to 12% faster than new text.
- Another order of sums changes a reply's words, and with them how many drafts hold. That moves tokens/s by several percent without the engine being faster. Compare time per round.
- The profile (`ELBOW_PROFILE=1`) adds 16 to 20 µs to every launch.

## If you have an R9700 or another 32 GB card

In the order we would try it:

1. Run it as it is with `LEAVE_MIB=2048`, and `GIVE_BACK=0` for steady figures. By our sums about 30 GB holds every Q6 expert at a short context.
2. See where the time goes with `ELBOW_PROFILE=1`. The estimate of 190 tokens/s says memory bandwidth, then launches.
3. Try more drafted tokens, and DFlash2. Both lost here mainly for want of memory.

## If you have an RDNA 3 or RDNA 2 card

The rows marked [any] are the ones to count on. Those marked [instr] need another form of the kernel, so expect prompt reading to suffer more than replies. See [porting](PORTING.md).
