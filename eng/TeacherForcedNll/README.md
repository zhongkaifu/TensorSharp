# TeacherForcedNll

Teacher-forced negative log-likelihood over fixed text windows, through `ModelBase` only (any family, any backend). Every
scored position is kept: the target's NLL (double), the top-K ids and log-probabilities, so two runs (a reference and a
candidate) compare chunk by chunk and token by token without storing full logits. The protocol is llama-perplexity's: the
second half of each `--ctx` window is scored; the first `ctx/2 - 1` tokens are one prompt forward and the rest one token at a
time (decode), so a run covers both the prompt and the decode paths.

```bash
dotnet build eng/TeacherForcedNll -c Release -o out/tfnll
TENSORSHARP_LAYER_SPLIT_DEGREE=4 dotnet out/tfnll/TeacherForcedNll.dll model.gguf ggml_cuda runs/a wiki.test.raw --ctx 4608 --chunks 20
```

Outputs in the run directory: `summary.json` (`complete` is false until the end; per-chunk `nll_sum`, `ppl`, `top1`, token
hashes), `targets.i32`, `nll.f64`, `topk_ids.i32`, `topk_lp.f32` (one row per scored position).

- `--append`: continue an earlier run in the same directory up to `--chunks` in total; the chunks already scored must cover
  the same tokens (per-chunk SHA-256).
- `--cases FILE`: teacher-force recorded continuations after their prompts (`[{"name", "prompt", "continuation"}]`, raw text
  with special tokens) instead of a corpus; `--block N` feeds them N tokens a forward (a verify-shaped step). Writes
  `cases.json` with each continuation token's log-probability, rank, top-K and top-2 margin.
- `--runtime`: a DeepSeek V4.1 GGUF loads as the unified-runtime family while the legacy model is still the default (the
  internal seam `eng/validation/DeepSeekRuntimeHost` sets). Refused once the runtime is the default.

Layer split and tensor parallelism come from `TENSORSHARP_LAYER_SPLIT_DEGREE` / `TENSORSHARP_TP_DEGREE`. Building against
another tree (`-p:TsTree=<tree>`) measures that tree's code unchanged, which is how a legacy arm is run beside a candidate.
