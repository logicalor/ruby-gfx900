# Upstream v2.2.4: drafts for Bryan's approval

Ready-to-post comments and PR descriptions for `G0ldd1/ruby-gfx906` following `v2.2.3` (`e4f59b6`, 2026-12-27) and Issue `#115`. **Nothing here has been posted or pushed.** Copy only what is between the `BEGIN` and `END` markers.

---

## Draft 1: comment on Issue #115 ("Coming in 2.2.4")

<!-- BEGIN 1 -->

Congrats on shipping 2.2.3, and thanks for pulling in #89, #90, #91, #92, #98, #99, and `4a705a4` — especially the exact IQ3_XXS fix on #92!

Checking in on overlap and coordination for 2.2.4:

1. **#105 (`mv.hip` 53-unit split) and #106 (`G9_VISION_DUAL=1`):** Leaving both untouched as requested (no rebase unless you ask). Just noting that `4a705a4` already landed the single-card exact-bf16 / padded-score-rows / GPU-patch-embed commit from #106 in 2.2.3, so only the dual-card sharing commit (`92708db`) remains in #106.
2. **Opening B1 — Muse Glimmer tool & JSON schema grammars + thinking budgets:** Now that #98, #102, `parallel_tool_calls`, and `G9_STRICT_TOOLS` are all in `main`, I've rebased B1 onto `v2.2.3` (`e4f59b6`), wired it into #102's multi-slot loop, and verified all CPU chat/API/grammar tests. This addresses the `#24` note that Muse Glimmer doesn't yet enforce `response_format` or `tool_choice: required`. Let me know if it touches anything in your strict JSON pre-stream rejection work for 2.2.4.
3. **Opening B2 (Draft PR, off by default) — `k_gl_attn_v2`:** Packed fp16 decode/verify attention for long contexts (`G9_GL_ATTN_V2=1`), rebased onto `v2.2.3` with `forward_multi` fallback preserved. Keeping it as a Draft PR because my +22.6 % figure at 60K / 16 cols is from MI25s (`gfx900`) only, and `#108` / `#109` touch the same attention area in `glimmer.hip`.
4. **NemoChonk (#112) & SpillMoe (#116):** Not opening a competing NemoChonk PR. Once `#112` settles, I'd be happy to coordinate with @akashskypatel and @glock2how on adding two-card row split (`G9_RSPLIT=0,1`) and comparing notes on our elastic HBM2/GTT `exp_cache` vs SpillMoe.
5. **#117 audit items & physical 16 GB testing:** Happy to pick up the Glimmer items in #117 (`E05` earliest stop string, `E08` Glimmer thinking defaults, `E01` nonstreaming disconnect, `E14` checkpoint budget) with regression tests once B1 settles, and to run `ruby plan` / `ruby configure` memory checks on physical 16 GB cards as 2.2.4 comes together.

<!-- END 1 -->

---

## Draft 2: short note on PR #106

<!-- BEGIN 2 -->

@G0ldd1 Quick housekeeping note now that 2.2.3 is out: commit `97e4ec5` (exact bf16 weights, padded score rows, GPU patch embedding) already landed in `v2.2.3` as `4a705a4`, so only the second commit (`92708db`, two-card `G9_VISION_DUAL=1`) remains here. Leaving the branch untouched per #115 — happy to rebase onto `v2.2.3` whenever you'd like it refreshed.

<!-- END 2 -->

---

## Draft 3: coordination comment on PR #112 (NemoChonk) / Discussion #116 (SpillMoe)

<!-- BEGIN 3 -->

@akashskypatel @glock2how @G0ldd1 Great work on both #112 and #116. I'm not opening a competing NemoChonk PR — just sharing data points from my `gfx900` fork where I just finished the `g9-kld` gate against llama.cpp on two physical 16 GB MI25s (`NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL` + `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, details posted in #86):

- Each 16 GB card holds the 2.47 GB tensor-split trunk + ~55–57 % of MXFP4 experts in HBM2 (~12.6–12.8 GiB), overflowing the rest over zero-copy GTT pinned host RAM with decaying-LFU promotion and elastic HBM2 shrinking.
- Both `f16` and `q8_0` KV pass the llama.cpp KLD gate cleanly, and MTP-3 speculative verification matches plain decode.

Once #112 lands (and when @glock2how is back from vacation), I'd be glad to help contribute two modular pieces on top rather than duplicating work:
1. Two-card row split (`G9_RSPLIT=0,1`) for NemoChonk so 16 GB pairs (and 2×32 GB MI50s at higher quants/context) can run it.
2. Comparing notes between SpillMoe (#116) and our elastic HBM2/GTT `exp_cache` (warm-start expert profiles, token-counted decaying-LFU promotion, elastic HBM chunk reclaim) so Ruby ends up with one clean offloader shared across NemoChonk, Qwen4, and Flash-Next.

<!-- END 3 -->

---

## Draft 4: PR description for B1 (`pr/glimmer-tool-grammar-think`)

**Title:** `Muse Glimmer: tool and JSON schema grammars, and a client's thinking budget`  
**Base:** `main` (`v2.2.3`, `e4f59b6`) · **Head:** `pr/glimmer-tool-grammar-think` (`e28f981`)

<!-- BEGIN 4 -->

Closes the `#24` gap where Muse Glimmer 1.5 had no tool-call or JSON-schema grammar enforcement (`tool_choice: required`, `response_format`), and adds client-controlled thinking budgets (`reasoning_budget_tokens` / `thinking_budget` / Anthropic `thinking.budget_tokens`) across both single-slot and `#102` multi-slot batched serving.

### What changed
- **ATEM tool & JSON grammars (`src/text/glimmer_chat.{h,cpp}`):** Generates GBNF grammars for Muse Glimmer's ATEM tool-call format (optional for `auto`, mandatory for `required`, respecting `parallel_tool_calls` and `G9_TOOL_GRAMMAR=0`) and for `response_format` (`json_object` / `json_schema`). Returning 400 when `response_format` and `tools` are combined on Glimmer is documented in `docs/api.md` and `docs/muse-glimmer.md`.
- **Unified reply / verify / thinking-budget helper (`tools/g9-glimmer-reply.h`, `tools/g9-server-glimmer.inc`):**
  - Wires `GlReply<Text, Sampler>` into both single-slot (`!batch_`) and `#102` multi-slot (`batch_pass` / `forward_multi`), preserving `#102`'s separate `forward_multi` timing when a grammar or logprobs slot needs full logits (`tkK < 1`), `ReadCuts` pass boundaries, `TurnLock`, and FIM `extra_stop` delimiters.
  - Handles thinking-budget close-out (`close_think`) in both single-slot and batched loops, feeding the wrap-up tokens through `m.prefill(v)` (with active-slot DFlash-2 tap ingestion) and releasing the GPU lock before streaming to slow clients.
- **`G9_STRICT_TOOLS=1` & `parallel_tool_calls` (`tools/g9-server.cpp`, `docs/strict-tools.md`):** Probes compiled tool grammars on Glimmer just like Qwen (falling back cleanly when `G9_TOOL_GRAMMAR=0` or compilation fails) and runs `strict.verify()` on final calls. Note: ATEM string parameters are unconstrained free text in GBNF and tools with >6 required parameters do not track the full required set in GBNF, so `strict.verify()` remains the hard final gate.

### Verification (ROCm 6.3.4 `gfx906` compile + CPU tests + dual-MI25 GPU parity)
- **Real ROCm 6.3.4 `gfx906` build (`clang++`):** `g9-server.cpp.o` and `glimmer_chat.cpp.o` compiled cleanly with 0 errors and 0 new warnings.
- **CPU unit tests (ROCm `clang++` & WSL `g++ 13.3.0`):**
  - `test_glimmer_chat`: **230 / 230 PASS**
  - `test_glimmer_api`: **81 / 81 PASS** (100 tools: 202 KB grammar in 2.2 ms, parsed & run in 5.3 ms; 38 budget closes, 8 grammar fallbacks, 50 free / 43 tools / 33 required / 48 JSON)
  - `g9-api-test`: **436 / 436 PASS** (including strict-tool and compaction checks)
  - `test_draftlen`, `test_turn`, `g9-read-cuts-test`, `g9-release-units`: **all PASS**
- **Live GPU multi-slot parity (physical 2×16 GB MI25 `gfx900`, `G9_TSPLIT=0,1`, 75 W cap, `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` + `dflash-Q4_K_M`, `--slots 1` vs `--slots 4`):** All 4 concurrent requests (`tool_choice: required`, `json_schema`, `reasoning_budget_tokens: 32`, `plain_greedy`) completed with 0 errors, valid tool call / JSON / wrapped thinking budget, and **bit-identical parity vs `--slots 1`** (tested on our `gfx900` fork carrying the same grammar/reply engine; MI50 `gfx906` GPU run pending).

<!-- END 4 -->

---

## Draft 5: Draft PR description for B2 (`pr/glimmer-attn-v2`)

**Title:** `glimmer: k_gl_attn_v2, packed fp16 decode / verify attention for long contexts (G9_GL_ATTN_V2, off)`  
**Base:** `main` (`v2.2.3`, `e4f59b6`) · **Head:** `pr/glimmer-attn-v2` (`79a6ad1`) · **Mark as Draft**

<!-- BEGIN 5 -->

Adds an opt-in packed-fp16 decode/verify attention kernel (`k_gl_attn_v2`, enabled with `G9_GL_ATTN_V2=1`, **off by default**) for Muse Glimmer 1.5 long contexts.

**Keeping as Draft while folding in @randomdreft's `forward_multi` + `gfx906` `v_fma_mix_f32` commits and `g9-kld` gate:**
- My initial measurements were from physical 16 GB MI25s (`gfx900`): +22.6 % on 60K context with 16 columns.
- @randomdreft independently tested this kernel from my fork on 2×32 GB MI50s (`G9_TSPLIT=0,1`, 225 W, 56K cached prefix, `UD-Q4_K_XL`, details in #86): **+10 %** plain decode (55.5 → 61.2 tok/s), **+10–20 %** with DFlash-2 + #101 (75.9 → 83.3 / 90.8 tok/s), and **+7 %** on 4 concurrent chats with his `forward_multi` form; `--check-n` 0/24, `--check-multi 4` 0/368, `--check-pf` KLD 0.00078 / 98.8 % pass.
- This touches `src/models/muse-glimmer/glimmer.hip` in the same attention path as `#108` (quantized KV) and `#109` (HIP decode/verify graphs / multi-column verify); happy to coordinate or adapt as those land.

### Scope & `v2.2.3` (`#102` / `#103`) compatibility
- **`G9_GL_ATTN_V2=0` (default):** 100 % untouched code path across `dec_nch`, `attn_dec`, `part_`, `k_gl_comb`, and `multi_exact()`.
- **Single-sequence only (`!multi_`):** `attn_dec` guards `v2 = attn_v2_ && !multi_`, and `dec_nch(..., bool v2 = false)` keeps `pass_multi` on `gl_ch` (32-aligned, up to 256 chunks) so `forward_multi` never dispatches `k_gl_attn_v2` or truncates tail chunks.
- **`multi_exact()`:** Returns `mv_exact() && !attn_v2_`, so `g9-server --slots N` with `G9_GL_ATTN_V2=1` runs slots in turn with consistent `k_gl_attn_v2` logits.
- **`#103` pipeline helper instances:** Fallback warning is gated with `&& !part_ly_` to avoid duplicate log lines.

### Verification (ROCm 6.3.4 `gfx906` compile + CPU tests + dual-MI25 `g9-kld` vs llama.cpp)
- **Real ROCm 6.3.4 `gfx906` HIP build (`clang++`):** `src/models/muse-glimmer/glimmer.hip.o` compiled cleanly for `gfx906` with 0 errors and 0 new warnings.
- **`g9-kld` decode vs llama.cpp (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL`, `wiki.test.raw`, 4×512 = 1,020 scored positions, dual 16 GB MI25 `gfx900`, `G9_TSPLIT=0,1`, 75 W cap):**
  - `G9_GL_ATTN_V2=0`: mean KLD `0.000013 ± 0.000001`, median `0.000004`, max `0.000307`, same top-1 **99.902 %** (1019/1020), PPL `6.2136` vs `6.1898`; `--check-n`: 0 of 176 columns differ (`max |diff| 0`, hash `c2706e1a9913ca33`).
  - `G9_GL_ATTN_V2=1`: mean KLD `0.000022 ± 0.000002`, median `0.000006`, max `0.000882`, same top-1 **99.902 %** (1019/1020), PPL `6.2127` vs `6.1898`; `--check-n`: 0 of 176 columns differ (`max |diff| 0`, hash `a014d4bdb51dd534`) — **KLD GATE PASS** (note: `n_ctx=512` exercises the kernel on every decode step, though a longer-context KLD check on MI50 is still worth running before making it default).
- `tests/read-cuts.cpp`: PASS
- `tests/test_draftlen.cpp`: 27/27 PASS
- Standalone `gl_ch2` / `gl_lo` / `gl_cap2` chunking & bounds sweep (`1,728` cases across `nch2 ∈ {4..256}`, `swa ∈ {0, 512}`, `nt ∈ {1..64}`, `p0` up to `131000`): PASS

<!-- END 5 -->

---

## Draft 6: reply to @randomdreft in Discussion #86

<!-- BEGIN 6 -->

@randomdreft Thanks so much for testing `k_gl_attn_v2` on your MI50s — +10 % plain decode, +10–20 % with DFlash-2 + #101, and +7 % with four chats at 56K is a great confirmation!

I just pushed the `v2.2.3`-rebased Draft PR (`pr/glimmer-attn-v2`, `79a6ad1`, real ROCm 6.3.4 `gfx906` compile verified): <PASTE B2 DRAFT PR LINK>. Right now it guards `forward_multi` (`!multi_`) and sets `multi_exact() = mv_exact() && !attn_v2_` so `--slots N` stays safe until your batched path is added.

Yes please — would love to take both your `forward_multi` form and the `gfx906` `v_fma_mix_f32` commit on top of the Draft PR (with your authorship kept).

Just ran `g9-kld` decode vs `llama.cpp` on my dual 16 GB MI25s (`G9_TSPLIT=0,1`, `UD-Q4_K_XL`, `wiki.test.raw`, 4×512 = 1,020 scored positions, 75 W cap):
- `G9_GL_ATTN_V2=0`: mean KLD `0.000013` (max `0.000307`), same top-1 **99.902 %**, PPL `6.2136` vs `6.1898`; `--check-n`: 0/176 differ (`max |diff| 0`).
- `G9_GL_ATTN_V2=1`: mean KLD `0.000022` (max `0.000882`), same top-1 **99.902 %**, PPL `6.2127` vs `6.1898`; `--check-n`: 0/176 differ (`max |diff| 0`).

Once your commits are in and MI50-measured + KLD-checked we can mark it ready for review.

Also opening B1 (Glimmer tool & JSON schema grammars + thinking budgets, rebased onto `v2.2.3` with `#102` multi-slot support) right alongside it: <PASTE B1 PR LINK>.

<!-- END 6 -->
