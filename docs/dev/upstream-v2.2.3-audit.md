# Upstream v2.2.3 audit (G0ldd1/ruby-gfx906)

What upstream added between `v2.2.2` and `v2.2.3`, what of it is already in `gfx900-mi25`, what works on Vega 10 (`gfx900` / MI25 16 GiB), and what to port.

- **Ours:** `1837675` (`gfx900-mi25`, v0.17 + dual-MI25 NemoChonk KLD/MTP verification).
- **Upstream:** `e4f59b6` (`v2.2.3`, 2026-12-27). Previous audit ended at `f1cfe90` (2026-12-24).
- **Delta audited:** `f1cfe90..e4f59b6` — 236 commits (183 non-merge), 292 files (+52,024 / -1,451 lines).
- **Method:** Every new kernel and feature guard was checked in the `upstream/main` source and compared against our working tree (not by commit titles). **No C++ or HIP was built and nothing ran on a GPU for this audit.** Upstream speed numbers are from 32 GB MI50s (`gfx906`); MI25 (`gfx900`) impact must be measured on hardware.

## Carry-over from the v2.2.2 audit

Rechecking [upstream-v2.2.2-audit.md](upstream-v2.2.2-audit.md) against `1837675`:

| Item | Status in `1837675` |
| :--- | :--- |
| Router auth + 100 MiB body limit (`1a06211`, `7a946c1`) | **Done** (`scripts/ruby_router.py` checks `authorized()` before `read_body()`, enforces `max_body = 100 << 20`). |
| Harness full approval preview (`aa18ddc`) | **Done** (`harness/ruby_harness/core.py` shows final rewritten arguments). |
| `G9_LOGIT_HASH=1` (`bd27c1a`, `8de0a08`) | **Done** (`tools/g9-gen.cpp`, including Muse Glimmer). |
| Clef-2 P0 (`b00c2ab`..`4144f5c`) | **Done** (ported in v0.17). |
| `G9_R13_GDN` & `G9_MTP_VERIFY_CHECK` | **Done** (ported in v0.17). |
| **CMake HIP target order (`d06486c`)** | **Still open.** `CMakeLists.txt` still calls `project(g9 LANGUAGES C CXX HIP)` on line 2 before inspecting `GPU_TARGETS` / `CMAKE_HIP_ARCHITECTURES` on lines 15–20. |

---

## Summary of v2.2.3 (`f1cfe90..e4f59b6`)

| Priority | Item | Upstream refs | gfx900 / MI25 fit | Conflict |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | Inkling `#92` IQ3_XXS arithmetic & dense MMQ fix | `93df6ba` | **Bug fix.** Fixes Inkling IQ3_S 1/7 greedy (0.025 KLD) → 7/7 greedy (0 KLD). Our `mv_mmq.inc:322` and `inkling.hip:1889` still have the buggy formula. | low (by hand into split `mv`) |
| **P0** | `G9_WAIT_LIMIT` + two-card timeout naming + `drop_n()` both cards | `2915e03` `a6a510f` `3d1b3e3` `a83088b` | Pure HIP (`wall_clock64`, `dispatch_ptr`, atomics). Directly helps MI25 multi-card debugging. | low–med |
| **P0** | `ROC_ACTIVE_WAIT_TIMEOUT=2000` default | `062458b` (`src/core/device.h`) | 1-line ROCm runtime default. Upstream +5–6% Qwen4 decode; measure on MI25. | none |
| **P0** | Server/split correctness & latency fixes | `ceb06bd` `501c034` `7bba604` `40b5b00` `2f7ab41` `35a6643` `29c09b8` `9fd671a` `5a78ac1` | Pure host C++: 27B tsplit cancel, 2-layer prefill throttle, crowded writer probes, `null` template / thinking-off fix, tools+schema, anti-starvation read order, session-isolated Glimmer resume, `timings.draft`. | low–med |
| **P0** | CMake HIP target order (v2.2.2 carryover) | `d06486c`, `528e0a5` | Respects `-DCMAKE_HIP_ARCHITECTURES=gfx900`; skips `tests/` targets when `tests/` absent. | by hand |
| **P1** | `G9_RS_TAG` (tagged row-split `xswap`) | `711299f` `7212384` | **High MI25 value.** 30 lines in `qwen4_rsplit.inc`, zero `v_dot4`, halves PCIe trips in `xswap` on `G9_RSPLIT`. | low |
| **P1** | `G9_GDN_SOPT` (LDS-padded GDN prompt scan) | `446fb00` | Pure HIP, bit-identical, no split guard — reachable on every Qwen4/27B split. | low |
| **P1** | `G9_MTP_FILL` (skip unused MTP prefill/lookup work) | `a44c016` | Pure host/HIP, bit-identical, reachable on splits. | low |
| **P1** | `G9_PIPE_MTP` & `G9_PNXT_A` (layer-split MTP & run-ahead) | `ec370b9` `57f7575` `be98098` | Zero gfx906 asm. Directly speeds up 2×16 GiB MI25 `G9_SPLIT` runs. | medium |
| **P1** | `scripts/ruby_kit/` (9 CLI tools) & `ruby_models_api.py` | `a9bd5ba` `c2f7d0c` | Pure Python, no GPU. Adapt `fit.py`/`catalog.py` for MI25 16 GiB & N-card splits. | low |
| **P1** | LoRA adapters (`--adapter` 1–2 cards, `--lora` 1 card) | `531a9ed`..`26b8803` `0cb0a2e` `cb495b8` `e1b28e3` | Pure HIP/C++, works on Qwen4/27B; verify 2-card `--adapter` on MI25 splits. | medium |
| **P1** | API expansion (Gemini, FIM, strict/batch tools, Responses state/WS/compact, `/ruby/v1/`) | `ac041cd` | Builds on our v0.17 Responses API; brings parity with Codex/Gemini/editor clients. | high in `g9-server.cpp` |
| **P1** | `G9_PLE_IO=direct` (`ple_io.h`) & `G9_SUFFIX` (`suffix_ctl.h`) | `81d6ce3` `25a76cb` | Host C++ (`O_DIRECT` saves ~11.5 GB RAM on Qwen4; compare `G9_SUFFIX` vs our `NgramStack`). | low |
| **P1** | Muse Glimmer `#101` (`G9_GL_DRAFT_ADAPT`) & `#102` (`forward_multi`) reconciliation | `c8276f7` `57dfb2c` `e4f59b6` | Reconcile our `verify_batch` + `GlDflCtl` with upstream's multi-slot API (`G9_DECODE_SHARE`, timed `forward_multi`). | high |
| **P2** | Engine plug-in (`src/engine/*`), CPU testbed (`tests/testbed/`), `G9_GL_BATCH_Q8_ATTN`, `G9_DRAFT_SPECIAL` | `2836c29` `38decb9` `9965261` `dd54cc5` `21a3e90` | Useful infrastructure / niche single-card features; defer until P0/P1 settle. | low–med |
| **Skip** | Already here, replaced by ours, or `gfx906`-only (`v_dot4` / single-card Qwen4) | see below | `G9_GL_W4_DOT4`, `G9_MV_KQ`, `G9_MMQK_SHARE`, `G9_R25_ASM`, `G9_R27_HC`, `G9_Q6_EXACT`, `G9_IQ4_FUSE`, `G9_FAST`/`G9_FAST_SPLIT`, `--kv tq4` (we have `kv_rotor`). | — |

---

## P0: Port now

### 1. Inkling `#92` IQ3_XXS arithmetic and dense MMQ restriction (`93df6ba`)

- **Files:** `src/kernels/iq3_items_math.h` (new), `src/kernels/mv_mmq.inc`, `src/kernels/mv_fast.inc`, `src/models/inkling-2-mini/inkling.hip`, `tests/iq3-items.cpp`.
- **Why P0:** Our `src/kernels/mv_mmq.inc:322` still computes `s[k] = d * (0.5f * (float)(aux >> 28) + 0.25f)` instead of ggml's truncating integer step, and `src/models/inkling-2-mini/inkling.hip:1889` still routes dense IQ4_XS matrices through `mmq_dense` when `G9_MMQ_K=1`. Upstream measured `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` improving from **1/7 identical greedy replies (worst KLD 0.025084) to 7/7 identical (KLD 0, 0 differing floats across 888 expert checks)** after this fix, and then enabled `G9_MMQ_K=1` by default (`e4f59b6`).
- **Porting note:** Our `mv.hip` is split into units (`src/kernels/mv/`), so apply the `mv_mmq.inc`, `mv_fast.inc`, and `inkling.hip` hunks by hand and keep `G9_MMQ_K` verified with `g9-kld --prefill` on MI25.

### 2. GPU wait deadline and two-card timeout diagnostics (`2915e03`, `a6a510f`, `3d1b3e3`, `a83088b`)

- **Files:** `src/core/wait_limit.h`, `src/models/qwen3.8-27b/ts_wait.h`, `src/models/qwen3.8-27b/qwen35.{h,hip}`, `src/models/qwen3.8-27b/tsplit.inc`, `src/models/qwen4-35b-a3b/qwen4_rsplit.inc`, `src/models/qwen4-35b-a3b/qwen4_dec.inc`, `src/models/qwen4-35b-a3b/qwen4_mixn.inc`.
- **Why P0:** Uses standard GCN/ROCm intrinsics (`wall_clock64()`, `__builtin_amdgcn_dispatch_ptr()`, `__builtin_amdgcn_s_sleep(1)`, `__hip_atomic_load`) — completely `gfx900`-compatible. Ends stuck launches after `G9_WAIT_LIMIT` (30 s) naming the kernel, card, and wait kind, and fixes `drop_n()` so both ranks clear `last_n_` on abort/error.

### 3. `ROC_ACTIVE_WAIT_TIMEOUT=2000` default (`062458b`)

- **File:** `src/core/device.h` (1 line: `inline const bool g9_active_wait_default = (setenv("ROC_ACTIVE_WAIT_TIMEOUT", "2000", 0), true);`).
- **Why P0:** Pure ROCm runtime setting; zero hardware dependency. Upstream measured Qwen4 Q4 decode rising from 131.7 → 139.5 tok/s (+5.9%) and with MTP 194.5 → 204.2 tok/s (+5.0%) by polling for 2 ms before sleeping. Users can disable with `ROC_ACTIVE_WAIT_TIMEOUT=0`. Verify on MI25 (both single-card and dual-MI25 row split) to ensure no CPU-starvation regression on multi-rank dispatch.

### 4. Server & multi-card correctness fixes

All pure host C++ (no `gfx906` dependencies):

- **`ceb06bd` (`G9_TSPLIT_CANCEL`):** Qwen3.8-27B tensor split checks client disconnect during prompt reading and aborts cleanly.
- **`501c034`:** Prompt reader stays at most 2 layers ahead of the GPU so a newly arriving writer slot doesn't stall 0.3–1.3 s behind a fully queued chunk when `G9_MOE_DEV=1`.
- **`7bba604`:** Batch crowded Qwen4 writer probes while a prompt shares the card.
- **`29c09b8` (`src/core/read_order.h`):** Prevents long prompts from being starved indefinitely by shorter ones.
- **`40b5b00`:** `null` chat template kwargs count as unset; a request can disable thinking even when the server sets a default reasoning effort.
- **`2f7ab41` + `35a6643`:** Supports `tools` + JSON `response_format` schema together (e.g. `codex exec --output-schema`).
- **`9fd671a`:** `X-Ruby-Session` isolation in Muse Glimmer chat resume.
- **`5a78ac1`:** Adds `timings.draft` to responses showing how tokens were drafted.

### 5. CMake HIP target order & Docker test-dir guard (`d06486c`, `528e0a5`)

- Move `GPU_TARGETS` / `AMDGPU_TARGETS` / `CMAKE_HIP_ARCHITECTURES` selection before `project(g9 LANGUAGES C CXX HIP)` in `CMakeLists.txt` (still unfixed since v2.2.2), and guard `tests/` CMake targets with `if (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")` (`528e0a5`) so Docker builds without `tests/` succeed.

---

## P1: High-value MI25 performance & features (measure on hardware)

### 1. `G9_RS_TAG` — tagged row-split `xswap` (`711299f`, `7212384`)

- **Files:** `src/models/qwen4-35b-a3b/qwen4_rsplit.inc` (~30 lines).
- **What it does:** Packs 3 ints + `seq` into one 16-byte `volatile` vector store (`ext_vector_type(4)`), eliminating the separate flag round-trip across PCIe during `xswap`.
- **gfx900 / MI25 fit:** Zero `v_dot4`, zero `gfx906`-only instructions. Our `qwen4_rsplit.inc` has the exact `xswap` structure (with an extra optional `sp` profiling arg). Because Qwen4 on 2×16 GiB MI25s **always** runs split (typically `G9_RSPLIT=0,1`), cutting `xswap` PCIe trips in half is the single highest-ROI kernel change in `v2.2.3` for MI25. Port behind `G9_RS_TAG` (off until measured on dual-MI25; verify 16-byte PCIe atomicity/ordering on our Vega 10 PCIe setup with `--check-n` and a soak test).

### 2. `G9_GDN_SOPT` — LDS-padded GDN prompt scan (`446fb00`)

- **Files:** `src/models/qwen3.8-27b/qwen35.{h,hip}`, `src/models/qwen4-35b-a3b/qwen4_host.inc`, `src/models/qwen4-35b-a3b/qwen4_qsa.inc`.
- **What it does:** Keeps a lane's `k`/`q` values contiguous in LDS (stride `RPL + 4`, two `b128` reads, bank-conflict-free) and evaluates `expf(g)` once per token.
- **gfx900 / MI25 fit:** Pure HIP, bit-identical, **no split guard** — active on Qwen4 row/layer splits and Qwen3.8-27B. Measure prompt prefill speedup on MI25 via `tune/autotune.py`.

### 3. `G9_MTP_FILL` — skip unused MTP layer compute during prefill/lookup (`a44c016`)

- **Files:** `src/models/qwen3.8-27b/qwen35.{h,hip}`, `qwen4_host.inc`, `tools/g9-gen.cpp`, `tools/g9-server.cpp`.
- **What it does:** Only writes MTP KV/cache rows for tokens nobody drafts from during prompt reading and lookup runs. Bit-identical outputs and drafts; reachable on splits.

### 4. Layer-split MTP & run-ahead drafting: `G9_PIPE_MTP` (`ec370b9`) and `G9_PNXT_A` (`57f7575`, `be98098`)

- **Files:** `src/core/pipe_groups.h`, `src/models/qwen4-35b-a3b/qwen4_pipe_verify.inc`, `qwen35.{h,hip}`, `qwen4_host.inc`, `qwen4_batch.inc`, `tools/g9-server.cpp`.
- **What it does:** `G9_PIPE_MTP` enables MTP drafting across 2–8 concurrent chats on a layer split (upstream: +10–20% aggregate tok/s). `G9_PNXT_A` lets card 0 start drafting the next cycle while card 1 finishes verifying the current one (single chat on layer split, bit-identical).
- **gfx900 / MI25 fit:** Zero `gfx906` assembly. Directly relevant to 2×16 GiB MI25 users running Qwen4 under `G9_SPLIT`. Note: check interaction with our 2–8 card pipeline split (`t3/n-card-pipeline-tensor-split`) before enabling for >2 cards (restrict initially to `n_split == 2`).

### 5. `scripts/ruby_kit/` CLI suite (`a9bd5ba`, `c2f7d0c`)

- **Files:** `scripts/ruby.py`, `scripts/ruby_kit/*.py` (15 files), `scripts/ruby_models_api.py`, `models/manifest.json`.
- **What it does:** Adds `ruby catalog`, `inspect`, `configure`, `doctor`, `client`, `bench`, `top`, `transcript`, `profile`. Pure Python, zero GPU code.
- **Porting note:** Keep our gfx900 `ruby pull` additions (v0.17) and extend `ruby_kit/fit.py` / `catalog.py` so MI25 16 GiB constraints and 2–8 card splits (`G9_RSPLIT`/`G9_TSPLIT`/`G9_SPLIT`) are accurately modeled.

### 6. LoRA adapters (`531a9ed`..`26b8803`, `0cb0a2e`, `cb495b8`, `e1b28e3`)

- **Files:** `src/core/adapter.{h,cpp}`, `src/core/adapter_stack.cpp`, `tools/adapter/peft_to_gguf.py`, `qwen35.{h,hip}`, `tools/g9-server.cpp`, `tools/g9-loader-test.cpp`.
- **What it does:** `--adapter` (one GGUF merged at load, 1–2 cards) and `--lora` (up to 8 PEFT/GGUF runtime adapters on 1 card, `#96`) for Qwen4 / Qwen3.8-27B. No `gfx906`-only instructions; includes `cb495b8` (preserve adapter replacements when releasing mapped pages).

### 7. Server API parity (`ac041cd`)

- Our v0.17 tree already has base OpenAI Responses (`/v1/responses`, `/v1/responses/input_tokens`), `/v1/messages` `seed`, and `--chat-template*`.
- Upstream `v2.2.3` adds on top: **Gemini `/v1beta` API**, **FIM** (`/v1/completions` + Ollama `/api/generate` with `suffix`), opt-in **`G9_STRICT_TOOLS=1`**, **`G9_TOOL_BATCH=1`**, **`G9_RESPONSES_{STATE,WS,COMPACT}`**, per-session prompt cache (`X-Ruby-Session`), and **`/ruby/v1/`** runtime/model snapshots.
- **Porting note:** Most of the new code lives in clean modular headers (`tools/g9-gemini*.{h,inc}`, `tools/g9-fim*.{h,inc}`, `tools/g9-strict.h`, `tools/g9-parallel.h`, `tools/response_*.h`), with wiring conflicts concentrated in `tools/g9-server.cpp`. Porting `G9_STRICT_TOOLS` and `parallel_tool_calls` also aligns our fork with our upstream Glimmer grammar PR (B1).

### 8. `G9_PLE_IO=direct` (`ple_io.h`) & `G9_SUFFIX` (`suffix_ctl.h`)

- **`src/core/ple_io.h`:** Reads Qwen4's 11.5 GB PLE table with `O_DIRECT` (+ optional `io_uring`) bypassing Linux page cache — valuable on low-RAM MI25 hosts (especially when NemoChonk or host KV competes for RAM).
- **`src/core/suffix_ctl.h`:** Suffix-index prompt lookup. Compare against our `NgramStack` before deciding whether to carry both.

### 9. Muse Glimmer `#101` / `#102` reconciliation

- Our fork has `verify_batch` + `GlDflCtl` (v0.17); upstream `v2.2.3` merged `#101` (`G9_GL_DRAFT_ADAPT` / `tools/g9-draftlen.h`) and `#102` (`forward_multi` + `--slots N` + `G9_DECODE_SHARE`).
- Keep our `verify_batch` / 4-card `G9_TSPLIT` support, and align the server-side `G9_DECODE_SHARE` / separate `forward_multi` timing so future upstream Glimmer PRs merge cleanly both ways.

---

## P2: Defer / evaluate later

| Item | Upstream refs | Notes for MI25 / `gfx900` |
| :--- | :--- | :--- |
| Engine plug-in (`src/engine/*`, `g9-server-plug.inc`, `G9_ENGINE_LOOP`) | `2836c29` `38decb9` `9965261` | CPU-tested only upstream; no shipping plug-in yet. Revisit once 2.2.4 stabilizes the ABI. |
| CPU HTTP testbed (`tests/testbed/`) | `21a3e90`..`bd9db63` | Great for offline CI of server routes without a GPU; port alongside the `ac041cd` API expansion. |
| `G9_GL_PF_PIPE` (`pipeline.inc`, `#103`) | `e5d3c3d` | Costs ~4.8 GB extra VRAM per card (duplicates half of the other rank's weights). Too tight on 2×16 GiB MI25s for Glimmer 30B (~9–10 GB weights/card + KV + vision); only viable on 4×MI25 or 32 GB cards. |
| `G9_GL_BATCH_Q8_ATTN=1` | `e0a764b` `dd54cc5` | Opt-in mixed Q8-attn / Q4-FFN Glimmer batching; low priority unless Q4_K_M multi-slot is needed on MI25. |
| `G9_DRAFT_SPECIAL` & `G9_DRAFT_SHORTLIST` | `c830db5` `a44c016` `draft_short.{h,hip}` | Single-card only (`off` on splits); shortlist showed no steady gain upstream. Check `G9_DRAFT_SPECIAL` only if running single-MI25 Qwen3.8-27B. |
| `src/exec/args/launch_args.cpp` | `24ce064` | Opt-in HSA preload library; upstream itself deferred `#65` over concurrent slot-reuse safety. Skip until upstream resolves `#65`. |

---

## Skip

### Already in `gfx900-mi25`

- **Our own upstreamed PRs:** `#89` (`g9-kld` Glimmer), `#90` (Glimmer KV ring / checkpoints / resume), `#91` (Glimmer GPU vision), `#98` (truncated tool calls / incremental ATEM), `#99` (lookup strip / width), `4a705a4` (exact bf16 vision weights / padded score rows / GPU patch embed), `a83088b` Glimmer hardening (`stbi_info`, split cache/encode lock, greedy EoT stop), and `G9_LOOKUP_TRAIL`.
- **Ported in v0.17:** Base OpenAI Responses API (`#81`, `3cd1acf`/`265c5ba`), `/v1/messages` `seed` (`#87`), `--chat-template*` (`#95`), and penalties with MTP/drafts (`#64`, `G9_PEN_MTP`/`G9_PEN_DRAFT`).

### Replaced by our own

- **`--kv tq4` (`src/kernels/kv_tq4.cuh`, `#94`):** Uses hardware `v_dot4_i32_i8` + `__gfx906__` DPP/swizzle helpers. Our `kv_rotor` (rotated 4-bit + `q8_0` with fp16 sink/recent window) already works natively on `gfx900` and passed NemoChonk KLD on dual-MI25.

### `gfx906`-only (`v_dot4` / assembly) or single-card Qwen4 only

| Upstream feature | Files / refs | Why skipped on `gfx900` / 16 GiB MI25 |
| :--- | :--- | :--- |
| `G9_GL_W4_DOT4` (`#100`) | `gl_w4.hip` (`83d9271`) | Literal `v_dot4_i32_i8` inline assembly; does not assemble on `gfx900` (our `gl_w4` already uses `v_pk_mad_i16` / gfx900 path). |
| `G9_MV_KQ` (27B Q4_K/Q5_K) | `mv_kq.hip` (14,440 lines, 2,617 `v_dot4` hits) | Hand-generated `gfx906` assembly; does not assemble on `gfx900`. |
| `G9_MMQK_SHARE` | `mv_share.hip` | Uses `v_dot4_i32_i8 ..., src_lds_direct` inline assembly. (The *idea* — sharing activations in LDS across 4 row groups — could be written with `g9_sdot4` later, but the upstream file cannot be taken as-is.) |
| `G9_R25_ASM` (`#69`) | `qwen4_r25.hip` (168 `v_dot4` hits) | Generated `gfx906` assembly + requires `G9_R11_PACK` (single-card Qwen4). |
| `G9_R27_HC` (`#66`) | `qwen4_r27_asm.inc`, `qwen4_r27.hip` | Generated `gfx906` assembly + single-card Qwen4. |
| `G9_Q6_EXACT` (`#76`) | `qwen4_q6x.inc` (`1567b65`) | Requires `G9_R11_PACK=1` (single-card Qwen4; doesn't fit 16 GiB MI25). |
| `G9_IQ4_FUSE` (`#94`) | `mv.hip`, `qwen35.hip` (`448b032`) | Guarded by `!split_ && !comm_ && !rs_` (single-card Qwen4 only). |
| `G9_FAST` / `G9_FAST_SPLIT` | `src/core/fast.h` (`20d0406`) | `fast_device()` is `gfx906`-only; no-op on MI25. |
| `qwen4_qsread.inc` DOT4 path (`#94`) | `qwen4_qsread.inc` | Guarded by `__gfx906__` DPP + `v_dot4_i32_i8`. |

---

## Recommended port order for `gfx900-mi25` (v0.18)

1. **Correctness & stability wave (P0):**
   - Port `93df6ba` (Inkling `#92` IQ3_XXS exact math + `mmq_dense` restriction) → verify with `g9-kld --prefill` on MI25, then enable `G9_MMQ_K=1` by default.
   - Port `d06486c` + `528e0a5` (`CMakeLists.txt` HIP target order & optional `tests/`).
   - Port `G9_WAIT_LIMIT` + `ts_wait.h` + `drop_n()` both-cards clear (`2915e03`..`a83088b`).
   - Port `ROC_ACTIVE_WAIT_TIMEOUT=2000` (`src/core/device.h`), `ceb06bd` (`G9_TSPLIT_CANCEL`), `501c034`, `7bba604`, `29c09b8`, `40b5b00`, `2f7ab41`/`35a6643`, `9fd671a`, `5a78ac1`.
2. **MI25 split-speed wave (P1, measured with `tune/autotune.py` on dual-MI25):**
   - Port `G9_RS_TAG` (`711299f`), `G9_GDN_SOPT` (`446fb00`), `G9_MTP_FILL` (`a44c016`), and benchmark each with `--check-n` + `G9_LOGIT_HASH=1` on 2×MI25.
   - Port `G9_PIPE_MTP` (`ec370b9`) and `G9_PNXT_A` (`57f7575`, `be98098`) for 2-card `G9_SPLIT`, benchmark on 2×MI25.
3. **Ecosystem & API wave (P1):**
   - Port `scripts/ruby_kit/` (keep gfx900 `ruby pull` & MI25 fit rules).
   - Port LoRA (`--adapter`, `--lora`, `#96`) and `G9_PLE_IO=direct`.
   - Port Gemini `/v1beta`, FIM, `G9_STRICT_TOOLS`, `G9_TOOL_BATCH`, Responses state/WS/compact, and `/ruby/v1/`.
