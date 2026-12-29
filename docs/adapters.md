# LoRA adapters

A LoRA adapter is a small file that changes how a model answers, for example one trained for a coding agent. Ruby can add one while it loads the
model, so you don't need a second copy of the weights. It works on Qwen4-35B-A3B and Qwen3.8-27B. No adapter is used unless you name one.

There are two ways. Use one or the other, not both:

| | `--adapter` | `--lora` |
|---|---|---|
| Files | one LoRA GGUF | PEFT folders, `.safetensors` files or LoRA GGUFs |
| How many | 1 | up to 8, added together |
| Cards | one card, replicas, or a split with merged weights; Qwen3.8-27B also with the tensor split | one card, or Qwen4 attention on two cards with `G9_RSPLIT`, without DFlash2 |
| Docker | `-e ADAPTER=file.gguf` | `-e G9_LORA=/models/folder` |

`--lora` is based on [@glock2how](https://github.com/glock2how)'s work in [#96](https://github.com/G0ldd1/ruby-gfx906/pull/96).

## One adapter: `--adapter`

Put the adapter in your models folder, next to the model. Add this to your usual `docker run`:

```bash
-e ADAPTER=my-adapter.gguf
```

Without Docker:

```bash
g9-server Qwen3.8-27B-UD-IQ3_XXS.gguf --adapter my-adapter.gguf
```

The log then says which adapter was loaded, with its number of matrices and its rank:

```
adapter: NAME (PATH): N matrices, rank R, ...
```

- `ADAPTER` takes a file name in `/models` or a full path.
- `--adapter-scale 0.5` (Docker: `-e G9_ADAPTER_SCALE=0.5`) adds half of it. The default is 1.
- `--adapter off` loads none, also when `G9_ADAPTER` is set.

### Convert a PEFT adapter

Most adapters on Hugging Face are PEFT folders with an `adapter_config.json`. This makes one GGUF from such a folder. It needs Python with numpy, and runs from a checkout:

```bash
python3 tools/adapter/peft_to_gguf.py ADAPTER_DIR my-adapter.gguf --arch qwen35 --name "My adapter"
```

Use `--arch qwen35` for Qwen3.8-27B and `--arch qwen4exp` for Qwen4-35B-A3B. It takes plain LoRA on the attention and dense feed-forward layers. It
refuses DoRA, rsLoRA, `modules_to_save`, trained biases, and ranks or alphas that differ by layer. If ranks or alphas differ by layer, use `--lora` with the folder itself.

## Several adapters: `--lora`

```bash
g9-server MODEL.gguf --lora ~/adapters/style --lora ~/adapters/tools:0.5
```

- Add `:SCALE` to a path, or write `--lora-scaled PATH SCALE`. Repeat either for more adapters.
- A `.safetensors` file needs its `adapter_config.json` beside it.
- Ranks and alphas that differ by layer work. Trained biases don't.
- In Docker, list them with commas: `-e G9_LORA=/models/style,/models/tools:0.5`. `--lora` on the command line replaces that list.

## Unmerged Qwen4 attention

On two MI25s, `G9_RSPLIT` with `--lora` keeps the base weights intact, even for Q8_0.
Instead of rounding the adapter into the quantized matrix, Ruby adds `scale * B * (A * x)`
to each projection. The adapter is fixed at startup and shared by all slots.

```bash
G9_RSPLIT=0,1 g9-server MODEL.gguf --lora ADAPTER.gguf --slots 4
G9_RSPLIT=0,1 G9_LORA=/models/adapter.gguf g9-gen MODEL.gguf --check-n --mtp 0 -p "Write a Python function to sort an array."
```

* `--adapter FILE` still merges Qwen4 weights by default. Set `G9_ADAPTER_BESIDE=1`
  to request unmerged execution with that flag, or with `--lora` on one card.
* Runtime mode accepts trunk `attn_q`, `attn_k`, `attn_v` and `attn_output` only.
  A stack containing another active target fails at startup. Use a single merged
  GGUF for other projections. Layer and tensor splits and DFlash are excluded.
* Both ranks keep A for Q/K/V and the B rows belonging to their heads. For output,
  the default splits A by input columns and keeps all of B on both cards. With
  `G9_RS_KO=0` each rank uses the full adapter after joining the floating-point inputs.
* `g9-lora-test MODEL.gguf ADAPTER-F16.gguf --cpu` compares the packed full and split
  updates with a double-precision reference and checks the fit on both ranks.
  Omit `--cpu` to test both HIP matvec and rocBLAS prefill on a single GPU. Use
  `g9-gen --check-n` and `--batch 4` on the pair for integration checks.

## Tools

`g9-gen` takes the same flags as `g9-server`. `g9-kld` reads `G9_ADAPTER` or `G9_LORA`.
Build and run `g9-loader-test` and `g9-adapter-stack-test` for CPU checks. To check target names,
shapes and extra memory against a model without loading it on a GPU:

```bash
g9-adapter-stack-test --plan MODEL.gguf ADAPTER.gguf
```

## With `ruby serve`

Give the adapter to a model as one of its settings. The same file can be recorded twice, with and without it:

```bash
ruby add qwen27b Qwen3.8-27B-UD-IQ3_XXS.gguf
ruby add qwen27b-tools Qwen3.8-27B-UD-IQ3_XXS.gguf --env G9_ADAPTER=/models/my-adapter.gguf
```

Requests then choose with the `model` field. Each entry is a server of its own, so switching between them loads the model again unless both fit.

## Memory and speed

Outside the Qwen4 runtime mode above, what happens to a weight matrix depends on its type:

| Matrix | With an adapter |
|---|---|
| 8 bits and up (Q8_0, F16, BF16, F32) | The adapter is added into the weights at load. Same size, and no extra work for each token |
| Below 8 bits, Qwen3.8-27B | The matrix stays as it is and the adapter runs beside it, which is extra work for each token |
| Below 8 bits, elsewhere | The matrix becomes Q8_0 and takes more VRAM |

Ruby refuses an adapter that would make the model more than 1 GiB larger. In that case, merge it into the model and make a new GGUF.

## If it doesn't load

| Message | What to do |
|---|---|
| `is for X, the model is Y` | The adapter was made for another architecture |
| `has another shape than the model's` | It was trained for a model of another size |
| `is not a LoRA adapter` | `--adapter` wants a LoRA GGUF. [Convert](#convert-a-peft-adapter) a PEFT folder first, or use `--lora` |
| `would make the model N MB larger` | Use a model file with the adapter merged in |
| `cannot combine --adapter/G9_ADAPTER with --lora/G9_LORA` | Use one of the two |
| `stacked adapters require one card or Qwen4 G9_RSPLIT without DFlash` | Use a supported layout without the drafter |

An adapter changes the replies, so the quality figures in the README don't apply with one loaded.
Activated LoRA (invocation tokens) is not supported.

Ported from [Ruby v2.2.4](https://github.com/G0ldd1/ruby-gfx906/tree/v2.2.4), including
the low-rank evaluator, the converter and the adapter stack tests. Placement uses gfx900's
tensor cuts and stage ownership.
