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

- `--bos`: every window begins with BOS in place of its first token, as llama-perplexity's do for a vocabulary that adds one.
- `--window N`: the scored half runs as the verify windows of a drafted reply, N rows a forward, every row scored: compared
  with a run of one row at a time (`compare.py`), it shows whether a window's rows are as good as plain decode's. `--keep K`
  keeps the first K rows of each window and starts the next one after them, as when the drafts past them were refused (a hybrid
  stack's recurrent states go back to the kept row, which they hold for windows of up to 16 rows: a wider one is kept whole).
- `--tree PERCENT` (with `--window N`): the windows are a request's of a batched step, and that share of their rows holds other
  tokens, each following any row before it: the text's rows lie among them as in a verify whose drafts branch, are scored, and
  move to their places at the commit. `--tree 0` runs the same steps without branches, the run to compare with. A chunk's last
  tokens that fill no window are not scored.
- `--prompt-products f16|int8`: the CLI's flag of that name for the prompt forward on `ggml_metal`; without it the family's own
  default. With `--window 8` behind it the rounding of a prompt is all that differs between two runs.
- `--append`: continue an earlier run in the same directory up to `--chunks` in total; the chunks already scored must cover
  the same tokens (per-chunk SHA-256).
- `--cases FILE`: teacher-force recorded continuations after their prompts (`[{"name", "prompt", "continuation"}]`, raw text
  with special tokens) instead of a corpus; `--block N` feeds them N tokens a forward (a verify-shaped step). Writes
  `cases.json` with each continuation token's log-probability, rank, top-K and top-2 margin.
- `--runtime` was removed with DeepSeek's legacy model: a DeepSeek V4.1 GGUF always loads as the unified-runtime family, and
  the flag is refused (exit 2).

Layer split and tensor parallelism come from `TENSORSHARP_LAYER_SPLIT_DEGREE` / `TENSORSHARP_TP_DEGREE`. Building against
another tree (`-p:TsTree=<tree>`) measures that tree's code unchanged, which is how a legacy arm is run beside a candidate.
