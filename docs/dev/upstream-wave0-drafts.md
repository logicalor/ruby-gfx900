# Upstream wave 0: drafts for Bryan's approval

Four texts for G0ldd1/ruby-gfx906. **Nothing here has been posted.** Copy only what is between the `BEGIN` and `END` lines of each draft.

Checked on 2026-12-27 against upstream `main` f1cfe90 and the PR heads #89 062869b, #90 30a3d0d, #91 d20f564, #92 4787eae, #98 6e762c9,
#99 e290396, #100 2e29dd1, #101 35e6a4b, #102 a00529e, #103 e0b6a2f, #104 c52b0d3. All of it is code reading and arithmetic:
no kernel was run on a GPU for these drafts.

## Read this first

**Where the drafts differ from the plan files.** Rechecking the code changed five claims:

| Plan | What the code says | Draft |
|---|---|---|
| bf16 weights lose precision in fp16 below 6.1e-5, and become 0 below 6e-8 | bf16 has 8 significant bits, so fp16 subnormals still hold every bf16 value from 2^-17 (7.6e-6) up. Zero starts at 2^-25 (3.0e-8). Checked over every positive bf16 value | 3 |
| An 802816x1 image gives 28,672 rows | `grid_size` returns that, but `resize_lanczos` refuses a side over 65,536, so it never reaches the encoder. 57344x14 does get through, with 2,048 rows. The most any image gets is about 2,340 | 3 |
| No exchange-only combination gives 236 | True only when all launches have the same width. Mixed widths can: 4 x 36 + 2 x 16 + 60. A missed grid barrier is the simplest fit, not the only one | 4 |
| `k_q4_hcf` and `k_hcfn` have no deadline | G0ldd1 ticked exactly that in #88, so it is left out | 4 |
| Assume main still hangs | Nobody has retried iskyun's setup on 2.2.2. urani-dev saw no hang there in three tries (#86, 25 Dec; MTP head not stated) | 4 |

**Decide or check before posting**

- [x] Draft 1 promises a branch, `bench/gl-draft-ctl`. Built and locally verified on `bench/gl-draft-ctl` (`e88af55`, `#101` + `#100` + comparison commit).
- [ ] Draft 1 says B1, B2, B3 and the `mv.hip` split are coming. Post it when you're ready to follow up.
- [ ] Draft 3, weights: **the Glimmer mmproj is not on this PC, so its small weights are not counted.** On the GPU host:
      `python3 -I scripts/bf16_scan.py MMPROJ.gguf` (CPU only, about a minute). If "changed by fp16" is 0, drop item 3.
- [ ] Drafts 2 and 3 are comments on your own PRs, so they are written as "I".
- [ ] NemoChonk: `g9-kld` can now load it, but no KLD has been run. No numbers go out until f16 and rotor4 both have one.

---

## Draft 1: reply in Discussion #86

To @randomdreft and @G0ldd1.

<!-- BEGIN 1 -->

@randomdreft @G0ldd1 thanks both. Here is where I land on the overlaps.

**Several chats: let's take #102.** It drafts while several chats are writing; mine only drafts when one chat is alone. I won't open a second PR. Please keep #103 on top of it. Once #102 is in, I'll add the tool/JSON grammars, thinking budgets and my slot tests on top.

Four notes from reading #102 (line numbers in `tools/g9-server-glimmer.inc` at a00529e). I haven't run it:

1. **Lookup width.** `lk_n` still defaults to `NMAX - 1` (23) in both loops (384, 836). #99 lowers it to `GLW4_NT - 1` (15), so that the pending token and its drafts fit one `k_gl_w4` weight read.
2. **End token in greedy verify.** The sampled paths stop accepting at `glimmer_end`, but the greedy loops don't, so drafts at and after `<|eot|>` can be committed. Main has the same gap in its single-chat loop.
3. **Pass timing.** One slot with `tkK < 1` sets `timed = false` for the whole pass (966). Grammar replies will need full logits, so one of them would stop the cost model learning for everyone. Timing `forward_multi` separately from the readback would avoid that.
4. **Two settings for one idea.** `G9_GL_DEC_SHARE` is a percentage (35) and the existing `G9_DECODE_SHARE` is a fraction (0.5). One name and one unit would be easier to document.

For #103, the case I'd most like to see tested is a client that disconnects halfway through a pipelined read.

**Adaptive DFlash-2: yes please to the MI50 comparison.** I've pushed a single-binary comparison branch at [`vega-bench/ruby-gfx900@bench/gl-draft-ctl`](https://github.com/vega-bench/ruby-gfx900/tree/bench/gl-draft-ctl) (#101 + #100 + `GlDflCtl` behind `G9_GL_DRAFT_CTL=adapt|w5` and `G9_GL_DFL_V0` for seeding MI50 times; see `bench/gl-draft-ctl-README.md`). Suggested rules:

- Four arms: plain, all 15 drafts, #101, `GlDflCtl`. Lookup off, same prompts, greedy and seeded.
- Your usual procedure: idle GPU, 225 W, 120 s cool-down, one warm-up, two measured runs. My pass-time table comes from MI25s, so it needs your MI50 times first.
- The text must be the same in all arms.
- #101 stays unless mine is more than 2 % faster on the geometric mean and never more than 2 % slower than plain decoding.

**#104 overlaps some of this**, so for planning the merges:

- A trial merge conflicts with #89 (`g9-kld.cpp`) and with #90, #101 and #102 (`glimmer.h`, `glimmer.hip`, the Glimmer server file, and more for #102). It merges cleanly with #91.
- It has a third adaptive DFlash-2 controller (`Dfl2Adapt`).
- It adds a NemoChonk engine with the same class and arch names as the one in my fork. I won't open a competing PR. I'm happy to work out with @akashskypatel whether my two-card parts are useful on top.

**My PRs, in this order:**

| | What | Built on |
|---|---|---|
| 1 | `mv.hip` split into smaller build units, no kernel changes | main |
| 2 | B3: two-card vision, off unless `G9_VISION_DUAL=1` | #91 |
| 3 | B1: tool and JSON grammars, thinking budgets | #98 |
| 4 | B2: `k_gl_attn_v2`, as a draft and off by default | #90 |

B2 stays a draft until someone has run it on an MI50. My +22.6 % was at 60K context with 16 columns, on MI25s only. All my speeds are from MI25s, and I'll say so in each PR.

**@G0ldd1, two questions:**

1. B1 touches the same server code as your `parallel_tool_calls` and `G9_STRICT_TOOLS` work, which is ticked in #88 but not public yet. Should I open B1 now, or wait until yours is merged and build on it?
2. Is now a good time for the `mv.hip` split, or do you still have kernel changes there? It moves a lot of code, so I can also redo it on top of yours later.

**NemoChonk:** I'm holding the numbers until I've checked it against llama.cpp with `g9-kld`. So far I've only compared it with itself.

<!-- END 1 -->

---

## Draft 2: comment on PR #92

<!-- BEGIN 2 -->

@G0ldd1 I saw in #88 that you're working on an accuracy issue here, so I went back through the PR. This is from reading the code only; I haven't reproduced a failure. I found no wrong offsets or decoding, but three things I should have pointed out. Lines are at 4787eae.

**1. It changes more than the experts.** `mv_set_mmq_k(true)` (`inkling.hip:1667`) also lets `mmq_dense` (`inkling.hip:1884`) take the dense IQ4_XS matrices. I didn't intend that: `docs/env.md` describes that path as Q8_0 / NVFP4 only. In GSQ IQ3_S that should be `attn_q` in 5 layers and `attn_gate` in 2 (`g9-info --layouts` will confirm). `G9_INK_MMQ_CHECK` doesn't cover them either, as it only checks the MoE matrices.

**2. IQ3_XXS is scaled differently.** The matvec follows ggml's integer step, `sumi = (ls * sumi + sumi / 2) / 2`, which truncates (`mv_fast.inc:58`). The MMQ kernel uses the exact scale, `d * (0.5 * ls + 0.25)` (`mv_mmq.inc:318`). That is closer to the weights but further from llama.cpp and from our own decode. It fits the larger differences I reported for `iq3_xxs` (up to 1.2e-4) than for `iq3_s` (up to 2.9e-6). I don't know whether it is enough to move the KLD.

**3. The gate has little room on this file.** Your MI50 prefill result for IQ3_S is 0.004786 / 96.765 %, which is 987 of 1020 positions. The 95 % line is 969, so 18 changed positions fail it. The new kernel also adds in a different order, and that alone can flip close calls.

My own evidence had a gap too: the 0.002126 / 98.627 % in the description has no `G9_MMQ_K=0` run next to it, and it was on an MI25. It shows a pass, not "no change".

**Which test failed for you, on which file and card, and with what numbers?**

If it helps to narrow it down, these six runs separate the causes. Same `.kldbase` for all, `g9-kld --prefill --chunks 4` unless noted:

| Run | Setting | What it shows |
|---|---|---|
| A | `G9_MMQ_K=0` | The old path, as the baseline |
| B | none | The whole PR |
| C | `G9_MMQ_IQ4=0` | IQ3 experts only |
| D | `G9_MMQ_IQ3=0` | Dense IQ4_XS only |
| E | `G9_INK_MMQ_CHECK=1` | Largest difference per layer on the same inputs |
| F | no `--prefill`, with and without `G9_MMQ_K=0` | Decode; both should be identical |

- C matches A but B is worse: it's the dense IQ4_XS.
- D matches A but C is worse: it's the experts.
- E is much larger on your MI50 than my numbers above: probably code generation on gfx906, which I can't test here.

**Proposed fix, once we know the cause:** limit `mmq_dense` to Q8_0 / NVFP4 again, and give the IQ3 experts a mode that uses ggml's integer scaling and the matvec's order of additions. The target is a difference of exactly 0 in run E. It may cost some of the speedup, so I'd measure that again.

I can add it here as an extra commit or open a separate PR, whichever suits you. I won't touch this branch until you say so. You also ticked a `k_mmqk_items` change in #88; if that rewrites the same code, I'd rather build on yours.

<!-- END 2 -->

---

## Draft 3: comment on PR #91

<!-- BEGIN 3 -->

@G0ldd1 I went over this PR again and found three things worth hardening. None is a confirmed crash or wrong output in normal use, and the first two are already in main. This is from reading the code at d20f564.

**1. Image size isn't checked before decoding (already in main).** `g9-server-glimmer.inc:508` decodes the whole file with `stbi_load_from_memory` without looking at its dimensions first through `stbi_info`. Very wide, flat images also get past the row limit: when no candidate grid fits, `grid_size` falls back to one that ignores the limit. A 57344x14 image gets 2,048 rows where the limit is 1,024. That is too big for the GPU buffers, so it goes to the slow CPU encoder.

**2. One lock covers the cache and the encoder (already in main).** `rows()` holds `mu` from the lookup to the end of the encode (`g9-server-glimmer.inc:500`). An image that's already cached has to wait for another image's encode: seconds on the GPU, minutes on the CPU. Together with 1, a single odd image can hold up all image requests.

**3. bf16 weights are stored as fp16 (new in this PR).** `k_glv_w` (`glimmer_vision_gpu.inc:28`) converts them. fp16 can't hold every small bf16 value: below about 7.6e-6 they get rounded, and below about 3e-8 they become 0. Keeping bf16 and expanding to fp32 on the card is exact and uses the same VRAM. I haven't counted how many weights in the Glimmer mmproj are that small, so please read this as hardening, not as an accuracy fix.

My fork already handles all three: a header check (at most 16,384 a side and 100 megapixels), a second lock for the encoder, and bf16 kept as is.

One small thing: the summary line at `g9-server.cpp:3571` always says "Muse Glimmer CPU encoder", even after a GPU encode. The line printed for each image, ending in `(GPU)` or `(CPU)`, is the right one.

**Would you like these as one extra commit here, or together with the two-card vision PR I'm building on top of this?** I'll leave this branch alone until you say.

<!-- END 3 -->

---

## Draft 4: comment on issue #57

<!-- BEGIN 4 -->

@iskyun @G0ldd1 I read through the row-split code for this one. I haven't reproduced it and **I don't have a proven cause**, but I think the error message points the wrong way. Lines are at f1cfe90. The exchange code is the same as in 2.2.0, apart from one function that moved to another file.

**"sum 236" is probably not a sequence number.** The same `err` value is used in two ways:

- An all-reduce or a join that times out stores its sequence number (`tsplit.inc:31`). By this point that would be far above 236, since one 2,048-token chunk alone does roughly 18 joins in each of 40 layers.
- In `k_ffn` / `k_ffn5`, every block that times out adds 1 (`gbar` and `xswap`, `qwen4_rsplit.inc:31` and `:47`).

So 236 looks like a count of blocks. **236 = 4 x 59**, and these kernels run 60 blocks that all have to be on the card at once. If one block can't start, the other 59 wait at the grid barrier, time out and count 59 each time. That would mean a block that never got a compute unit, not two cards that diverged. Other sums can also give 236, for example exchange timeouts in passes of different widths, so this is the simplest fit and not proof.

It also suggests where it hangs. `k_ffn5` only runs for passes of up to 8 columns, so it would be the short request **after** the abort, not the aborted chunk. At most 120 blocks can time out in one 30 s round over both cards, so 236 needs at least two rounds.

**What differs with the built-in head.** Two things change at once in the test matrix:

| | Built-in `blk.40` | Separate Q8_0 head |
|---|---|---|
| Shared expert while reading a prompt | Q5_K, unpacked on a second GPU stream (`sdq_`) | Q8_0, read in place, no second stream |
| Drafting with `--mtp 2` | gap 0, full vocabulary, so more 3-column passes | gap 4, first 65,536 tokens |

My first suspect is work from that second stream still on the card when `k_ffn5` starts. That is a guess until a run shows it.

**@iskyun, if you have time:** does 2.2.2 still hang with your setup? And how long after the short request does the error appear: about 30 s, or 60 s and more? If it still hangs, these runs each change one thing. Start from your failing command and add `--mtp-file none`, so that a head file next to the model isn't picked up:

| Run | If the hang goes away |
|---|---|
| `--mtp-gap 4 --draft-vocab 65536` | It's the drafting settings, not the tensor types |
| Separate head with `--mtp-gap 0 --draft-vocab 0` | The reverse check: if this one **starts** to hang, it's the drafting settings |
| `G9_RS_FFN2=1` | The grid barrier (same arithmetic without one) |
| `G9_GEMM_SYNC=1` | The second stream |
| `G9_RS_FFN5=0` | Something specific to `k_ffn5`, such as its register or scratch use |
| `G9_READ_KEEP=0` | The checkpoint saved when the client leaves |

The first three tell us the most.

**@G0ldd1, I can send a small PR now that doesn't claim to fix this:**

1. Count barrier and exchange timeouts separately for each card, so the error says which one it was. It would only say "diverged" for an exchange.
2. Make `drop_n()` clear both cards. It only clears `last_n_` on the first one (`qwen35.h:184`). It's a separate small bug, not this hang.
3. Extend `row_abort.py` and `split.sh`. Today the test runs with `G9_PREFILL_N=1`, 16K context and no checkpoint flags, so the default prompt path is never tested. I'd add a long prompt on that path with the built-in head, several follow-up lengths, a comparison with the reply before the abort, and 20 repeats.

Does that overlap with the time limits you added for #88? If so, I'll build on yours. The actual fix would be a second PR, once a run fails without it and passes with it.

For reference, @urani-dev saw no hang on 2.2.2 in three tries with a 73k-token prompt on a row split (in #86). I don't know which MTP head that was.

<!-- END 4 -->
