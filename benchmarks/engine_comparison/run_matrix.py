#!/usr/bin/env python3
"""
Cross-engine inference benchmark driver.

Compares TensorSharp, llama.cpp and vLLM on the same GGUF files across text /
image / audio / video / single-turn / multi-turn / function-call / structured
scenarios, on any compute backend declared in the config's `backends` registry
(e.g. ggml_cuda, ggml_vulkan, ggml_metal, ggml_cpu, cpu). One server instance
is launched per (engine, backend, model) group, all of that group's scenarios
run against it, then it is torn down — so per-scenario timings exclude
model-load cost.

Each cell writes one JSON file to the results directory:
    results/{engine}__{backend}__{model}__{scenario}.json

Model files are provisioned automatically: any file a selected model resolves to
that is not on disk yet is downloaded from the source URL its config entry
declares (`source` / per-file `url`) into exactly that path, so the next run
reuses it. Disable with `--download never`, re-fetch with `--download force`.

Four extra axes are optional and default to the single baseline point so old
invocations are unchanged:
    --mtp off|on|off,on    MTP/NextN speculative decoding (TensorSharp only;
                           relaunches the server per mode)
    --tp 1,2,4             tensor parallelism — split one model across N GPUs
                           (TensorSharp `--tp N`, llama.cpp `--split-mode tensor`);
                           relaunches the server per degree
    --n-cpu-moe off,8,all  MoE CPU offload — keep the routed experts of the
                           first N layers in system RAM and multiply them on the
                           host; relaunches the server per point. Pair it with
                           --cpu-moe-threads to size that host matmul.
    --concurrency 1,4,8    fire N identical requests in parallel per cell and
                           record system-wide aggregate decode throughput

Two scenarios drive more than one round trip per cell and work against any
config file without being declared in it (like `prefill_<N>`):
    agentic     two dependent tool calls then an answer only the tool results
                can produce
    code_edit   generate a small program, then apply one specific edit to it,
                checked by parsing the edited source

Examples
--------
# Smoke test one cheap cell
python run_matrix.py --engines tensorsharp --backends ggml_cuda \
    --models gemma4-12b --scenarios text_short,multi_turn

# Same model on several backends (any id from the config's `backends` registry;
# a config may also declare aliases such as gpu)
python run_matrix.py --engines tensorsharp,llamacpp \
    --backends ggml_cuda,ggml_vulkan,ggml_cpu,cpu \
    --models gemma4-12b --scenarios text_short

# MTP on vs off (TensorSharp), single-stream
python run_matrix.py --engines tensorsharp --backends gpu \
    --models qwen36-35b-a3b,gemma4-12b --scenarios text_short --mtp off,on

# Tensor-parallel scaling on a multi-GPU host (both engines), 1 vs 2 vs 4 GPUs
python run_matrix.py --engines tensorsharp,llamacpp --backends ggml_cuda \
    --models qwen35-35b-a3b --scenarios text_short,text_long --tp 1,2,4

# Parallel-request scaling (aggregate throughput under load)
python run_matrix.py --engines tensorsharp,llamacpp --backends gpu \
    --models gemma4-12b --scenarios text_short --concurrency 1,4,8

# What MoE CPU offload costs: fully resident vs 8 offloaded layers vs all of them
python run_matrix.py --engines tensorsharp --backends ggml_cuda \
    --models qwen36-35b-a3b --scenarios text_short,prefill_8k \
    --n-cpu-moe off,8,all --cpu-moe-threads 48

# Multi-step agentic tool use and a code generate-then-edit workflow
python run_matrix.py --engines tensorsharp,llamacpp --backends ggml_cuda \
    --models qwen36-35b-a3b --scenarios agentic,code_edit

# Full matrix (engines auto-skip when a binary / endpoint is missing)
python run_matrix.py --engines tensorsharp,llamacpp,vllm --backends gpu,cpu \
    --models gemma4-12b,qwen36-35b-a3b,diffusiongemma --mtp off,on --concurrency 1,8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from itertools import groupby
from pathlib import Path


def _peek_config_arg(argv) -> str | None:
    """`--config PATH` must be honored before `config` imports + loads its JSON,
    so peek at argv here (argparse runs too late)."""
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--config="):
            return a.split("=", 1)[1]
    return None


_cfg_arg = _peek_config_arg(sys.argv[1:])
if _cfg_arg:
    os.environ["BENCH_CONFIG"] = _cfg_arg

import config
import downloads
import engines
import scenarios as scen


def _result_path(results_dir: Path, engine, backend, model_id, scenario,
                 mtp: bool = False, concurrency: int = 1, tp: int = 1,
                 cpu_moe=None) -> Path:
    # Baseline cells (no MTP, single GPU, no MoE offload, single request) keep
    # their historical filename so prior results stay valid; extra axes only add
    # a suffix when non-default.
    name = f"{engine}__{backend}__{model_id}__{scenario}"
    if mtp:
        name += "__mtp"
    if tp and tp > 1:
        name += f"__tp{tp}"
    name += (cpu_moe or config.CpuMoeSpec()).tag
    if concurrency and concurrency > 1:
        name += f"__c{concurrency}"
    return results_dir / f"{name}.json"


def _write(results_dir: Path, res: engines.BenchResult):
    p = _result_path(results_dir, res.engine, res.backend, res.model, res.scenario,
                     res.mtp, res.concurrency, res.tp,
                     config.CpuMoeSpec(res.cpu_moe_layers, res.cpu_moe_threads))
    p.write_text(json.dumps(asdict(res), indent=2), encoding="utf-8")


def _run_cell(server, engine_id, backend, model, scenario_id, max_tokens,
              mtp=False, concurrency=1, tp=1,
              cpu_moe=None) -> engines.BenchResult:
    cpu_moe = cpu_moe or config.CpuMoeSpec()
    res = engines.BenchResult(engine=engine_id, backend=backend,
                              model=model.short_id, scenario=scenario_id,
                              mtp=mtp, concurrency=concurrency, tp=tp,
                              cpu_moe_layers=cpu_moe.layers,
                              cpu_moe_threads=cpu_moe.threads)
    sc = config.SCENARIOS[scenario_id]

    try:
        req = scen.build_request(scenario_id, engine_id, model)
    except Exception as ex:  # asset / decode error
        res.status = "fail"
        res.detail = f"build error: {ex}"
        return res
    if req.get("messages") is None:
        res.status = "skipped"
        res.detail = req.get("detail", "no request payload")
        return res

    model_name = engines.served_model_name(engine_id, server, model)
    eff_max_tokens = sc.max_tokens if sc.max_tokens else max_tokens
    # Put every engine in the SAME reasoning mode (they disagree by default).
    extra_body = engines.thinking_body(engine_id, config.THINKING)
    # A scenario with follow-ups is a client-driven conversation: each turn's
    # request is built from the previous turn's response (see scenarios.py).
    followups = req.get("followups")
    try:
        if followups and concurrency > 1:
            m = engines.run_conversation_parallel(
                server.base_url, model_name, req["messages"],
                concurrency=concurrency,
                followups=followups,
                tools=req.get("tools"),
                response_format=req.get("response_format"),
                max_tokens=eff_max_tokens,
                extra_body=extra_body,
                stream=not model.is_diffusion)
        elif followups:
            m = engines.run_conversation(
                server.base_url, model_name, req["messages"],
                followups=followups,
                tools=req.get("tools"),
                response_format=req.get("response_format"),
                max_tokens=eff_max_tokens,
                extra_body=extra_body,
                stream=not model.is_diffusion)
        elif concurrency > 1:
            m = engines.run_openai_chat_parallel(
                server.base_url, model_name, req["messages"],
                concurrency=concurrency,
                tools=req.get("tools"),
                response_format=req.get("response_format"),
                max_tokens=eff_max_tokens,
                extra_body=extra_body,
                stream=not model.is_diffusion)
        else:
            m = engines.run_openai_chat(
                server.base_url, model_name, req["messages"],
                tools=req.get("tools"),
                response_format=req.get("response_format"),
                max_tokens=eff_max_tokens,
                extra_body=extra_body,
                stream=not model.is_diffusion)
    except Exception as ex:
        res.status = "fail"
        res.detail = f"request error: {ex}"
        return res

    res.status = "ok"
    res.prompt_tokens = m["prompt_tokens"]
    res.completion_tokens = m["completion_tokens"]
    res.ttft_ms = round(m["ttft_ms"], 1)
    res.prefill_tps = round(m["prefill_tps"], 1)
    res.decode_tps = round(m["decode_tps"], 1)
    res.stream_decode_tps = round(m.get("stream_decode_tps", 0.0) or 0.0, 1)
    res.server_decode_tps = round(m.get("server_decode_tps", 0.0) or 0.0, 1)
    res.aggregate_decode_tps = round(m.get("aggregate_decode_tps", m["decode_tps"]), 1)
    res.requests_ok = int(m.get("requests_ok", 1))
    res.total_wall_ms = round(m["total_wall_ms"], 1)
    res.finish_reason = m["finish_reason"]
    res.output_preview = (m.get("output_text") or "")[:300]
    res.output_text = (m.get("output_text") or "")[:8000]
    res.turns = int(m.get("turns", 1) or 1)
    res.turns_expected = len(followups) + 1 if followups else 1
    notes = []
    if concurrency > 1 and res.requests_ok < concurrency:
        notes.append(f"{res.requests_ok}/{concurrency} parallel requests ok")
    # A workflow that could not continue is still a served request, so the cell
    # stays `ok` and carries its timings; the checker below marks it incorrect
    # and this says which turn stopped it and why.
    if m.get("conversation_detail"):
        notes.append(str(m["conversation_detail"]))
    if notes:
        res.detail = "; ".join(notes)
    checker = req.get("checker")
    if checker is not None:
        try:
            res.tool_call_ok = bool(checker(m))
        except Exception:
            res.tool_call_ok = None
    return res


def _warmup(server, engine_id, model):
    try:
        engines.run_openai_chat(
            server.base_url, engines.served_model_name(engine_id, server, model),
            [{"role": "user", "content": "Hello"}],
            max_tokens=8, stream=not model.is_diffusion, timeout_s=600)
    except Exception:
        pass


def _parse_mtp(s: str) -> list:
    """'off' | 'on' | 'off,on' -> [False] | [True] | [False, True]."""
    out = []
    for tok in (s or "").split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok in ("off", "0", "false", "no", "none"):
            if False not in out:
                out.append(False)
        elif tok in ("on", "1", "true", "yes", "mtp"):
            if True not in out:
                out.append(True)
        elif tok in ("both", "off,on"):
            out = [False, True]
        else:
            raise SystemExit(f"--mtp: unrecognized value '{tok}' (use off | on | off,on)")
    return out or list(config.DEFAULT_MTP_MODES)


def _parse_ints(s: str, flag: str, fallback) -> list:
    """'1,4,8' -> [1, 4, 8] (deduped, positive, ordered)."""
    out = []
    for tok in (s or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            n = int(tok)
        except ValueError:
            raise SystemExit(f"{flag}: '{tok}' is not an integer")
        if n < 1:
            raise SystemExit(f"{flag}: '{tok}' must be >= 1")
        if n not in out:
            out.append(n)
    return out or list(fallback)


def _parse_concurrency(s: str) -> list:
    return _parse_ints(s, "--concurrency", config.DEFAULT_CONCURRENCY)


def _parse_tp(s: str) -> list:
    return _parse_ints(s, "--tp", config.DEFAULT_TP_DEGREES)


def _parse_cpu_moe_layers(s: str) -> list:
    """'off,8,all' -> [0, 8, CPU_MOE_ALL] (deduped, ordered). Same vocabulary as
    the server's own `--n-cpu-moe`, plus `off` for the baseline point."""
    out = []
    for tok in (s or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            n = config.parse_cpu_moe_layers(tok)
        except ValueError:
            raise SystemExit(f"--n-cpu-moe: '{tok}' is not off, a non-negative "
                             f"integer, or all")
        if n not in out:
            out.append(n)
    return out or list(config.DEFAULT_CPU_MOE_LAYERS)


def _parse_cpu_moe_threads(s: str) -> list:
    """'0,48' -> [0, 48]; 0 means "leave the engine's own default alone"."""
    out = []
    for tok in (s or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            n = int(tok)
        except ValueError:
            raise SystemExit(f"--cpu-moe-threads: '{tok}' is not an integer")
        if n < 0:
            raise SystemExit(f"--cpu-moe-threads: '{tok}' must be >= 0 "
                             f"(0 = the engine's own default)")
        if n not in out:
            out.append(n)
    return out or list(config.DEFAULT_CPU_MOE_THREADS)


def _csv(s: str) -> list:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def _prefill_target(scenario_id: str) -> int:
    """Target prompt-token count for a `prefill_<N>` / `prefill_<N>k` scenario, or
    0 for any non-prefill scenario."""
    if not scenario_id.startswith("prefill_"):
        return 0
    suffix = scenario_id.split("prefill_", 1)[-1].strip().lower()
    try:
        return (int(round(float(suffix[:-1]) * 1024))
                if suffix.endswith("k") else int(suffix))
    except ValueError:
        return 0


def main():
    # Every default below comes from the config file (selected via --config /
    # BENCH_CONFIG); a command-line flag, when given, overrides that default.
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, metavar="PATH",
                    help="JSON benchmark config file (default: benchmark_config.json, "
                         "or set BENCH_CONFIG). All defaults below are read from it.")
    ap.add_argument("--engines", default=None,
                    help=f"comma list (default from config: {','.join(config.DEFAULT_ENGINES)})")
    ap.add_argument("--backends", default=None,
                    help=f"comma list of backend ids from the config's `backends` registry "
                         f"(available: {','.join(config.BACKENDS)}; "
                         f"default: {','.join(config.DEFAULT_BACKENDS)})")
    ap.add_argument("--models", default=None,
                    help=f"comma list (default from config: {','.join(config.DEFAULT_MODELS)})")
    ap.add_argument("--scenarios", default=None,
                    help=f"comma list (default from config: {','.join(config.DEFAULT_SCENARIOS)})")
    ap.add_argument("--mtp", default=None,
                    help="MTP/NextN speculative decoding modes: off | on | off,on "
                         "(TensorSharp only; relaunches the server per mode)")
    ap.add_argument("--tp", default=None,
                    help="tensor-parallel degrees, e.g. 1 or 1,2,4 — split one model "
                         "across N GPUs (TensorSharp `--tp N`, llama.cpp "
                         "`--split-mode tensor`); relaunches the server per degree "
                         f"(default from config: {','.join(str(t) for t in config.DEFAULT_TP_DEGREES)})")
    ap.add_argument("--n-cpu-moe", dest="n_cpu_moe", default=None,
                    help="MoE CPU-offload points, e.g. off or off,8,all — keep the "
                         "routed experts of the first N layers in system RAM and "
                         "multiply them on the host (TensorSharp / llama.cpp "
                         "`--n-cpu-moe N`); relaunches the server per point "
                         f"(default from config: "
                         f"{','.join(config.CpuMoeSpec(n).label for n in config.DEFAULT_CPU_MOE_LAYERS)})")
    ap.add_argument("--cpu-moe-threads", dest="cpu_moe_threads", default=None,
                    help="host worker threads for the offloaded expert matmul, e.g. "
                         "48 or 32,64 — only applies to the offloaded points of "
                         "--n-cpu-moe; 0 leaves each engine's own default alone "
                         f"(default from config: "
                         f"{','.join(str(t) for t in config.DEFAULT_CPU_MOE_THREADS)})")
    ap.add_argument("--concurrency", default=None,
                    help="parallel identical requests per cell, e.g. 1 or 1,4,8 "
                         "(measures aggregate decode throughput under load; each "
                         "cell records per-request and system-aggregate decode "
                         "throughput plus how many requests succeeded)")
    ap.add_argument("--download", choices=("auto", "never", "force"), default="auto",
                    help="fetch missing model files from the source URLs declared in "
                         "the config (auto, the default), never download (never), or "
                         "re-download everything (force)")
    ap.add_argument("--results", default=None,
                    help="results directory (default from config)")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help=f"per-request max tokens (default from config: {config.DEFAULT_MAX_TOKENS})")
    ap.add_argument("--warmup", type=int, default=None,
                    help=f"warmup requests per server, 0 to disable (default from config: {config.DEFAULT_WARMUP})")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    engine_ids = _csv(args.engines) or list(config.DEFAULT_ENGINES)
    backend_ids = []
    for b in (_csv(args.backends) or list(config.DEFAULT_BACKENDS)):
        rid = config.resolve_backend(b)
        if rid is None:
            raise SystemExit(f"--backends: unknown backend '{b}' "
                             f"(available: {', '.join(config.BACKENDS)})")
        if rid not in backend_ids:
            backend_ids.append(rid)
    model_ids = _csv(args.models) or list(config.DEFAULT_MODELS)
    scenario_ids = _csv(args.scenarios) or list(config.DEFAULT_SCENARIOS)
    mtp_modes = _parse_mtp(args.mtp) if args.mtp else list(config.DEFAULT_MTP_MODES)
    tp_degrees = _parse_tp(args.tp) if args.tp else list(config.DEFAULT_TP_DEGREES)
    cpu_moe_points = config.cpu_moe_axis(
        _parse_cpu_moe_layers(args.n_cpu_moe) if args.n_cpu_moe
        else list(config.DEFAULT_CPU_MOE_LAYERS),
        _parse_cpu_moe_threads(args.cpu_moe_threads) if args.cpu_moe_threads
        else list(config.DEFAULT_CPU_MOE_THREADS))
    # A host-thread count only reaches an engine on a point that offloads
    # something. Asked for one with nothing offloaded, the flag would be dropped
    # in silence and the run would look like it had measured a thread count it
    # never sent, so say so instead. (A config DEFAULT of the same shape is not
    # an error — it is just the axis sitting at its baseline.)
    if args.cpu_moe_threads and not any(c.active for c in cpu_moe_points):
        raise SystemExit("--cpu-moe-threads has nothing to size: every --n-cpu-moe "
                         "point is the fully-resident baseline. Add an offloaded "
                         "point, e.g. --n-cpu-moe 8.")
    concurrency_levels = _parse_concurrency(args.concurrency) if args.concurrency else list(config.DEFAULT_CONCURRENCY)
    max_tokens = args.max_tokens if args.max_tokens is not None else config.DEFAULT_MAX_TOKENS
    warmup = args.warmup if args.warmup is not None else config.DEFAULT_WARMUP

    # Long-prompt prefill scenarios (`prefill_<N>`) need llama.cpp's context to be
    # big enough to hold the prompt (TensorSharp sizes its context dynamically).
    # If any selected prefill target exceeds the configured `-c`, raise it for this
    # run, padded for tokenizer variance + chat template.
    max_prefill = max((_prefill_target(s) for s in scenario_ids), default=0)
    if max_prefill:
        needed = int(max_prefill * 1.3) + 128
        if needed > config.LLAMA_CONTEXT_SIZE:
            print(f"note: raising llama.cpp context_size {config.LLAMA_CONTEXT_SIZE} -> "
                  f"{needed} to fit prefill scenarios (max ~{max_prefill} prompt tokens)")
            config.LLAMA_CONTEXT_SIZE = needed

    results_dir = Path(args.results) if args.results else config.RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    media = config.resolve_media()
    print("# engine-comparison benchmark")
    print(f"config     : {config.CONFIG_PATH}")
    print(f"engines    : {engine_ids}")
    print(f"backends   : {backend_ids}")
    print(f"models     : {model_ids}")
    print(f"scenarios  : {scenario_ids}")
    print(f"mtp        : {['on' if m else 'off' for m in mtp_modes]}")
    print(f"tp         : {tp_degrees}"
          + (f"  (devices {config.TP_DEVICES})" if config.TP_DEVICES else ""))
    print(f"n_cpu_moe  : {[c.label for c in cpu_moe_points]}")
    print(f"concurrency: {concurrency_levels}")
    print(f"results    : {results_dir}")
    print(f"media      : image={media['image']} audio={media['audio']} video={media['video']}")
    print(f"download   : {args.download}")
    print()

    # Provision model files up front: anything missing is fetched from the source
    # URL its config entry declares, into the exact path the config resolves, so
    # the next run finds it locally. Failures are not fatal here — the group's
    # pre-flight below records the affected cells as skipped with the reason.
    fetch_status = {}
    for model_id in model_ids:
        model = config.MODELS.get(model_id)
        if model is None:
            continue
        missing = model.missing_files()
        if not missing and args.download != "force":
            continue
        if args.download == "never":
            fetch_status[model_id] = (False, f"model file not found: {missing[0][1]} "
                                             f"(downloads disabled)")
            continue
        print(f"[{model_id}] re-fetching every model file (--download force)"
              if args.download == "force"
              else f"[{model_id}] {len(missing)} model file(s) missing — fetching",
              flush=True)
        ok, detail = downloads.ensure_model(model, mode=args.download,
                                            log=lambda s: print(s, flush=True))
        fetch_status[model_id] = (ok, detail)
        if not ok:
            print(f"[{model_id}] {detail}", flush=True)
    if fetch_status:
        print()

    # Build the full plan, splitting into gated-skips and runnable cells. The
    # (engine, backend, model, mtp, tp, cpu_moe) tuple fixes how the server is
    # launched; the concurrency axis is applied per-cell against that one server.
    plan = []   # (engine, backend, model_id, scenario_id, mtp, tp, cpu_moe, applies, reason)
    for engine_id in engine_ids:
        if engine_id not in config.ENGINES:
            print(f"  unknown engine '{engine_id}', skipping")
            continue
        for backend in backend_ids:
            for model_id in model_ids:
                model = config.MODELS[model_id]
                for mtp in mtp_modes:
                    for tp in tp_degrees:
                        for cmoe in cpu_moe_points:
                            for scenario_id in scenario_ids:
                                sc = config.SCENARIOS[scenario_id]
                                ok, why = config.applies(engine_id, backend, model, sc,
                                                         mtp=mtp, tp=tp, cpu_moe=cmoe)
                                plan.append((engine_id, backend, model_id, scenario_id,
                                             mtp, tp, cmoe, ok, why))

    runnable = [p for p in plan if p[7]]
    gated = [p for p in plan if not p[7]]

    # Record gated cells as skips (one per concurrency level) so the matrix is complete.
    for engine_id, backend, model_id, scenario_id, mtp, tp, cmoe, _, why in gated:
        for conc in concurrency_levels:
            res = engines.BenchResult(engine=engine_id, backend=backend, model=model_id,
                                      scenario=scenario_id, status="skipped", detail=why,
                                      mtp=mtp, tp=tp, concurrency=conc,
                                      cpu_moe_layers=cmoe.layers,
                                      cpu_moe_threads=cmoe.threads)
            _write(results_dir, res)

    n_runnable_cells = len(runnable) * len(concurrency_levels)
    print(f"{n_runnable_cells} runnable cells "
          f"({len(runnable)} scenario-points x {len(concurrency_levels)} concurrency), "
          f"{len(gated) * len(concurrency_levels)} gated (recorded as skipped)\n")

    # Group runnable cells by (engine, backend, model, mtp, tp, cpu_moe) so each
    # server starts once.
    def _gkey(p):
        return (p[0], p[1], p[2], p[4], p[5], p[6])

    # Offload points sort resident-first, then by layer count, with `all` last
    # (it is the most offloaded point there is, not the least), so the console
    # shows the axis in the order the report tabulates it.
    runnable.sort(key=lambda p: (p[0], p[1], p[2], p[4], p[5],
                                 p[6].layers != 0,
                                 float("inf") if p[6].layers < 0 else p[6].layers,
                                 p[6].threads))
    groups = [(k, list(g)) for k, g in groupby(runnable, key=_gkey)]

    for (engine_id, backend, model_id, mtp, tp, cmoe), cells in groups:
        model = config.MODELS[model_id]
        scen_ids = [c[3] for c in cells]
        mtp_tag = " mtp=on" if mtp else ""
        tp_tag = f" tp={tp}" if tp > 1 else ""
        cmoe_tag = f" n_cpu_moe={cmoe.label}" if cmoe.active else ""
        header = f"[{engine_id}/{backend}/{model_id}{mtp_tag}{tp_tag}{cmoe_tag}]"
        print(f"=== {header}  scenarios={scen_ids}  concurrency={concurrency_levels} ===", flush=True)

        # Pre-flight: model files (all shards + mmproj / MTP draft) and engine binary present?
        missing = None
        fetched_ok, fetch_detail = fetch_status.get(model_id, (True, ""))
        model_missing = model.missing_files()
        if model_missing:
            missing = (fetch_detail if not fetched_ok
                       else f"model file not found: {model_missing[0][1]}")
        elif engine_id == "tensorsharp" and not config.TENSORSHARP_SERVER_DLL.exists():
            missing = f"TensorSharp.Server.Host.dll not found: {config.TENSORSHARP_SERVER_DLL}"
        elif engine_id == "llamacpp" and not config.llama_server_exe_for(backend).exists():
            missing = (f"llama-server for backend '{backend}' not found: "
                       f"{config.llama_server_exe_for(backend)}")
        elif engine_id == "magnitude" and (config.MAGNITUDE_ENGINE is None or not config.MAGNITUDE_ENGINE.exists()):
            missing = f"magnitude-engine not found: {config.MAGNITUDE_ENGINE} (paths.magnitude_engine)"
        if missing:
            print(f"    SKIP group: {missing}")
            for c in cells:
                for conc in concurrency_levels:
                    _write(results_dir, engines.BenchResult(
                        engine=engine_id, backend=backend, model=model_id,
                        scenario=c[3], status="skipped", detail=missing,
                        mtp=mtp, tp=tp, concurrency=conc,
                        cpu_moe_layers=cmoe.layers, cpu_moe_threads=cmoe.threads))
            continue

        # Separate log per (engine, backend, model, mtp, tp, cpu_moe) so the MTP /
        # TP / offload variants of one model don't clobber each other's server log.
        log_name = (f"{engine_id}__{backend}__{model_id}"
                    + ("__mtp" if mtp else "") + (f"__tp{tp}" if tp > 1 else "")
                    + cmoe.tag)
        log_path = results_dir / "logs" / f"{log_name}.log"
        # Server max-tokens must cover the busiest cell: concurrency doesn't raise
        # per-request length, but keep the configured headroom.
        server = engines.make_server(engine_id, model, backend, log_path,
                                     max_tokens=config.SERVER_MAX_TOKENS, mtp=mtp, tp=tp,
                                     cpu_moe=cmoe)

        t0 = time.monotonic()
        try:
            server.start()
        except Exception as ex:
            detail = f"server launch failed: {ex}"
            print(f"    FAIL group: {detail}")
            for c in cells:
                for conc in concurrency_levels:
                    _write(results_dir, engines.BenchResult(
                        engine=engine_id, backend=backend, model=model_id,
                        scenario=c[3], status="fail", detail=detail,
                        mtp=mtp, tp=tp, concurrency=conc,
                        cpu_moe_layers=cmoe.layers, cpu_moe_threads=cmoe.threads))
            server.stop()
            continue
        timeout = config.READY_TIMEOUT_S[model.size_class]
        ready = server.wait_ready(timeout)
        load_s = time.monotonic() - t0
        if not ready:
            status = "skipped" if engine_id == "vllm" else "fail"
            detail = (f"engine unavailable at {server.base_url}"
                      if engine_id == "vllm"
                      else f"server not ready in {load_s:.0f}s; {server.ready_hint}"
                           f"log tail:\n{server.tail_log()}")
            print(f"    {status.upper()} group: server not ready ({load_s:.0f}s)")
            for c in cells:
                for conc in concurrency_levels:
                    _write(results_dir, engines.BenchResult(
                        engine=engine_id, backend=backend, model=model_id,
                        scenario=c[3], status=status, detail=detail,
                        mtp=mtp, tp=tp, concurrency=conc,
                        cpu_moe_layers=cmoe.layers, cpu_moe_threads=cmoe.threads))
            server.stop()
            continue
        print(f"    server ready in {load_s:.0f}s", flush=True)

        if warmup > 0:
            for _ in range(warmup):
                _warmup(server, engine_id, model)

        for c in cells:
            scenario_id = c[3]
            for conc in concurrency_levels:
                out_file = _result_path(results_dir, engine_id, backend, model_id,
                                        scenario_id, mtp, conc, tp, cmoe)
                if args.skip_existing and out_file.exists():
                    try:
                        prev = json.loads(out_file.read_text(encoding="utf-8"))
                        if prev.get("status") == "ok":
                            print(f"    {scenario_id:14s} c={conc:<3d} cached")
                            continue
                    except Exception:
                        pass
                t = time.monotonic()
                res = _run_cell(server, engine_id, backend, model, scenario_id,
                                max_tokens, mtp=mtp, concurrency=conc, tp=tp,
                                cpu_moe=cmoe)
                _write(results_dir, res)
                wall = time.monotonic() - t
                extra = ""
                # `turns=1/3` is the shape that matters: a workflow that
                # stopped at its first turn would otherwise print nothing at all.
                if res.turns_expected > 1:
                    extra += f"  turns={res.turns}/{res.turns_expected}"
                if res.tool_call_ok is not None:
                    extra += f"  tool_ok={res.tool_call_ok}"
                agg = (f"  agg={res.aggregate_decode_tps:7.1f} t/s"
                       f"  ok={res.requests_ok}/{conc}" if conc > 1 else "")
                print(f"    {scenario_id:14s} c={conc:<3d} {res.status:7s}  "
                      f"prefill={res.prefill_tps:7.1f} t/s  decode={res.decode_tps:6.1f} t/s "
                      f"(stream {res.stream_decode_tps:6.1f}, server {res.server_decode_tps:6.1f}){agg}  "
                      f"ttft={res.ttft_ms:7.0f}ms  wall={wall:5.1f}s{extra}  {res.detail[:50]}",
                      flush=True)

        server.stop()
        print()

    print("done. Generate the report with:  python report.py")


if __name__ == "__main__":
    main()
