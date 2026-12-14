"""Cold and warm structured-output decode in one TensorSharp server process.

The engine-comparison harness (benchmarks/engine_comparison) starts a fresh server per pass and times each scenario
once, so its json_mode cell is always the process's FIRST json_object request. This driver launches the server the
same way (the harness's own TensorSharpServer, request builders and streaming client) and sends a scenario sequence
in one process, so the first (cold) and later (warm) constrained requests can be told apart.

  BENCH_CONFIG=... BENCH_TS_SERVER_DLL=... BENCH_MODEL_ROOT=... python repeat_requests.py HARNESS_DIR MODEL BACKEND \
      OUT.json text_short,json_mode,json_mode,json_mode,function_call
"""
import json
import sys
import time
from pathlib import Path

harness, model_id, backend, out = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
sequence = sys.argv[5].split(",")
sys.path.insert(0, harness)
import config  # noqa: E402
import engines  # noqa: E402
import scenarios  # noqa: E402

model = config.MODELS[model_id]
server = engines.TensorSharpServer(model, backend, out.with_suffix(".server.log"))
rows = []
server.start()
try:
    if not server.wait_ready(config.READY_TIMEOUT_S.get(model.size_class, 1200)):
        raise RuntimeError("server not ready:\n" + server.tail_log())
    name = engines.served_model_name("tensorsharp", server, model)
    extra = engines.thinking_body("tensorsharp", config.THINKING)
    for i, sid in enumerate(sequence):
        req = scenarios.build_request(sid, "tensorsharp", model)
        spec = config.SCENARIOS[sid]
        t = time.monotonic()
        m = engines.run_openai_chat(server.base_url, name, req["messages"], tools=req["tools"],
                                    response_format=req["response_format"], max_tokens=spec.max_tokens,
                                    extra_body=extra)
        row = {"i": i, "scenario": sid, "completion_tokens": m["completion_tokens"], "ttft_ms": round(m["ttft_ms"], 1),
               "decode_tps": round(m["decode_tps"], 2), "wall_ms": round((time.monotonic() - t) * 1000, 1),
               "finish": m["finish_reason"], "tools": m.get("tool_calls"), "text": m["output_text"]}
        rows.append(row)
        print(f"{i:2d} {sid:14s} tokens {row['completion_tokens']:4d} ttft {row['ttft_ms']:8.1f} ms "
              f"decode {row['decode_tps']:7.2f} t/s  {json.dumps(row['text'])[:90]}", flush=True)
finally:
    server.stop()
    out.write_text(json.dumps({"model": model_id, "backend": backend, "dll": str(config.TENSORSHARP_SERVER_DLL),
                               "rows": rows}, indent=1))
