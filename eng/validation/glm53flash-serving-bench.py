#!/usr/bin/env python3
"""GLM-5.3 Flash (glm5next) serving baseline: one ARM (a TensorSharp tree on one placement), three server sessions.

Stage S0-VM of docs/design/glm53flash-unified.md records the legacy's real-weight speed with this script; later stages run
the same script on the runtime tree, arm against arm (eng/validation/glm53flash-serving-abba.sh rotates the arms), and the
summary (glm53flash-serving-summary.py) puts medians and spreads side by side. Nothing in here names a host: the tree, the
model, the corpus, the port and the output directory are arguments.

Session "plain" (``--no-prefix-cache``, no speculation; optionally after evicting the model's pages: a cold load):
  * load: wall time to a ready ``/api/tags``, the loader's own "loaded ... in Xs" line, its placement lines;
  * greedy: 8 fixed prompts x 256 tokens (greedy references; the short-prompt decode speed);
  * prefill: bodies of ~512, 2K, 4K and 16K tokens (a different body per repeat, the same bodies in every arm and round),
    then 128 tokens: prefill tok/s, TTFT, decode tok/s after a long prompt;
  * concurrency: C = 4 requests of ~512-token prompts x 256 tokens started together: aggregate tok/s;
  * ngram-plain: the n-gram prompts without speculation (the reference the speculative session is measured against);
  * multiturn-plain: the multi-turn conversations without reuse.
Session "spec" (``--no-prefix-cache --spec --spec-type ngram``; a warm load):
  * ngram: the same prompts with the n-gram drafter: tok/s, drafted/accepted (the server log's stats line), lossless check.
Session "reuse" (the prefix cache on, its default; no speculation; a warm load):
  * multiturn: a client that sends every reply back as received, three turns over a ~2K-token document: prompt tokens
    served from the cache, TTFT.
Session "vision" (opt-in: --sessions ...,vision with --mmproj and --media MANIFEST; the prefix cache off, a warm load): the
labeled images of MANIFEST (eng/minimax-m3-bench-media/manifest.json: file, question, expect_regex) one request each, greedy
-> the answer, whether it matches, TTFT (the image's encode is inside it) and the prompt tokens.
Every session runs with MAX_CONTEXT = --max-context (20,480 by default: the 16K prefill fits, and so does --tp 4 once its
reserve is lowered): left to itself the legacy sizes the context to fill VRAM (561,152 tokens at --layer-split 4), and then
a second sequence slot no longer fits (2.5 GiB a slot on device 0) and C = 4 runs one request at a time.
Prompt bodies are corpus slices sized with the server's own token count (/v1/messages/count_tokens) to within 1%.
Every request is greedy (pinned on the server: temperature 0, top-k 1, top-p 1, repeat penalty 1, seed 0) with think:false.
GLM-5.3 Flash's template opens <think> whatever think says (it has no thinking-off prompt); with think:false the model mostly
closes it at once or after a few words (the stream's `thinking` field), and both parts are recorded.
After every phase, idle: per-GPU used memory (nvidia-smi) and the server's RSS (VmHWM is the peak).

Usage: glm53flash-serving-bench.py --tree TREE --model SHARD1.gguf --corpus TEXT --placement ggml_cuda-ls4 --out DIR
       [--label base] [--round 1] [--evict] [--port 5180] [--sessions plain,spec,reuse] [--max-context 20480]
       [--dotnet dotnet] [--quick] [--mmproj MMPROJ.gguf --media MANIFEST.json]
"""
import argparse
import base64
import glob
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

# Placement -> (server arguments, extra environment). The "-fit" TP variants: at the defaults the legacy refuses --tp 4 on 4x A40
# for UD-Q3_K_XL even at an 8,192-token context (its estimate: 40.1 GiB of weights a rank plus the caches against 41.1 GiB usable
# after its 3 GiB TS_GLM_VRAM_RESERVE_MB; loaded, a rank holds ~35.4 GiB and keeps 8 GiB free), so they lower the reserve to
# 1 GiB (with the default 20,480-token context below); every routed expert stays in VRAM.
FIT_TP = {"TS_GLM_VRAM_RESERVE_MB": "1024"}
PLACEMENTS = {
    "ggml_cuda-ls4": (["--backend", "ggml_cuda", "--layer-split", "4"], {}),
    "ggml_cuda-tp4": (["--backend", "ggml_cuda", "--tp", "4"], {}),
    "ggml_cuda-tp4-fit": (["--backend", "ggml_cuda", "--tp", "4"], FIT_TP),
    "cuda-ls4": (["--backend", "cuda", "--layer-split", "4"], {}),
    "ggml_vulkan-ls4": (["--backend", "ggml_vulkan", "--layer-split", "4"], {}),
    "ggml_vulkan-tp4": (["--backend", "ggml_vulkan", "--tp", "4"], {}),
    "ggml_vulkan-tp4-fit": (["--backend", "ggml_vulkan", "--tp", "4"], FIT_TP),
    # Host experts where they are needed (stage S8): UD-Q3_K_XL over three A40s does not fit with every routed expert in VRAM.
    # The "-auto" variant leaves the placement to the runtime's planner (the legacy refuses it and names --n-cpu-moe).
    "ggml_cuda-ls3-ncpumoe10": (["--backend", "ggml_cuda", "--layer-split", "3", "--n-cpu-moe", "10"], {}),
    "ggml_cuda-ls3-auto": (["--backend", "ggml_cuda", "--layer-split", "3"], {}),
    # Two A40s (UD-Q3_K_XL needs about 62 GiB of experts in host memory there): --tp with host experts (the legacy's combined
    # scheduler; the runtime's per-rank graphs with one host seam a hosted layer) and the layer split with them.
    "ggml_cuda-tp2-ncpumoe24": (["--backend", "ggml_cuda", "--tp", "2", "--n-cpu-moe", "24"], {}),
    # Four A40s with four layers' experts on the host: --tp beside host experts at a host share a 32-core VM serves in time.
    "ggml_cuda-tp4-ncpumoe4": (["--backend", "ggml_cuda", "--tp", "4", "--n-cpu-moe", "4"], {}),
    "ggml_cuda-ls4-ncpumoe4": (["--backend", "ggml_cuda", "--layer-split", "4", "--n-cpu-moe", "4"], {}),
    "ggml_cuda-ls2-ncpumoe24": (["--backend", "ggml_cuda", "--layer-split", "2", "--n-cpu-moe", "24"], {}),
    "cuda-ls4-ncpumoe4": (["--backend", "cuda", "--layer-split", "4", "--n-cpu-moe", "4"], {}),
    # The hybrid (two whole-layer stages of two ranks): the runtime's; the legacy refuses --tp with --layer-split.
    "ggml_cuda-ls2-tp2": (["--backend", "ggml_cuda", "--layer-split", "2", "--tp", "2"], {}),
    # One device of a multi-GPU box (a model that fits one GPU; e.g. a ggml upgrade's A/B on other models than GLM-5.3 Flash).
    "ggml_cuda-1": (["--backend", "ggml_cuda"], {"CUDA_VISIBLE_DEVICES": "0"}),
    "ggml_vulkan-1": (["--backend", "ggml_vulkan"], {"GGML_VK_VISIBLE_DEVICES": "0"}),
}

GREEDY_PROMPTS = [
    "Explain how a hash map handles collisions, with one short example.",
    "A train leaves at 9:40 and arrives at 13:15. How long is the trip? Show the steps.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, and explain it.",
    "请用三句话介绍长城的历史。",
    "List five practical tips for writing clear technical documentation.",
    "Translate into French: 'The library opens at nine and closes at six on weekdays.'",
    "Write a short poem about a lighthouse keeper.",
    "What is the difference between a process and a thread? Answer briefly.",
]
GREEDY_TOKENS = 256
PREFILL_SIZES = [512, 2048, 4096, 16384]
PREFILL_REPEATS = 3
PREFILL_DECODE = 128
CONC = 4
CONC_LEVELS = [4]  # --concurrency: the levels run (C = 4 is the S0-VM baselines' "concurrency")
CONC_REPEATS = 3
CONC_PROMPT = 512
CONC_TOKENS = 256
CONC8 = False   # --conc8: a C = 8 wave after the C = 4 one
NGRAM_PROMPTS = 3
NGRAM_BODY = 400
NGRAM_TOKENS = 512
MULTITURN_BODY = 2048
MULTITURN_TOKENS = 768
MULTITURN_QUESTIONS = [
    "In one sentence, what is the text above about?",
    "Name one technical term the text uses and explain it in one sentence.",
    "Give one question a reader might still have after reading it. One sentence.",
]
CHARS_PER_TOKEN = 3.81  # the corpus (main's docs/*.md) measured with GLM-5.3 Flash's tokenizer: 1,698,535 bytes / 445,970 tokens

LOAD_RE = re.compile(r"(\[glm(?:-cuda)?\][^\n]*?(?:loaded|model ready)[^\n]*)")
SPEC_RE = re.compile(r"Speculative decoding stats for (\S+): drafted=(\d+) accepted=(\d+) acceptance=[^v]*verifySteps=(\d+) plainSteps=(\d+) rollbacks=(\d+)")


def now():
    return time.perf_counter()


class Corpus:
    def __init__(self, path):
        with open(path, encoding="utf-8", errors="replace") as f:
            # Special-token look-alikes in the docs would be parsed as control tokens by the chat tokenizer.
            self.text = f.read().replace("<|", "< |").replace("|>", "| >")
        self.sized = {}

    def slice(self, slot, chars):
        """`chars` characters of the corpus from a deterministic line start for `slot` (a string)."""
        h = 0
        for ch in slot:
            h = (h * 131 + ord(ch)) % 2_147_483_647
        start = h % max(1, len(self.text) - 400_000)
        nl = self.text.find("\n", start)
        if 0 <= nl < start + 2000:
            start = nl + 1
        return self.text[start:start + chars]

    def body(self, server, tokens, slot, suffix):
        """A corpus slice for `slot` whose prompt (slice + suffix, as one user message rendered by the server's chat template)
        is `tokens` tokens within 1%: the server's own count (/v1/messages/count_tokens), so every arm sends the same text."""
        key = (tokens, slot, suffix)
        if key in self.sized:
            return self.sized[key]
        n = int(tokens * CHARS_PER_TOKEN)
        text = self.slice(slot, n)
        for _ in range(6):
            c = count_tokens(server, text + suffix)
            if abs(c - tokens) <= max(2, tokens // 100):
                break
            n = max(16, int(n * tokens / c))
            text = self.slice(slot, n)
        self.sized[key] = text
        return text


class Server:
    def __init__(self, args, session, extra_args, out_dir):
        self.args, self.session = args, session
        self.base = f"http://127.0.0.1:{args.port}"
        self.log_path = os.path.join(out_dir, f"server-{session}.log")
        dll = os.path.join(args.tree, "TensorSharp.Server.Host", "bin", args.server_dll)
        if not os.path.exists(dll):
            sys.exit(f"no server build at {dll}")
        scratch = os.path.join(out_dir, f"scratch-{session}")
        os.makedirs(os.path.join(scratch, "prefix-cache"), exist_ok=True)
        os.makedirs(os.path.join(scratch, "studio"), exist_ok=True)
        mmproj = args.mmproj if session == "vision" and args.mmproj else "none"
        cmd = [args.dotnet, dll, "--model", args.model, "--mmproj", mmproj, "--host", "127.0.0.1", "--port", str(args.port),
               "--no-webui", "--no-multi-agent", "--no-skills",
               "--temperature", "0", "--top-k", "1", "--top-p", "1", "--min-p", "0", "--repeat-penalty", "1", "--seed", "0",
               "--max-tokens", "32768"] + placement_args(args) + extra_args
        env = os.environ.copy()
        env.update(placement_env(args))
        self.env_extra = placement_env(args)
        env["TENSORSHARP_PREFIX_CACHE_DIR"] = os.path.join(scratch, "prefix-cache")
        env["TS_STUDIO_DIRECTORY"] = os.path.join(scratch, "studio")
        self.cmd = cmd
        self.t_start = now()
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                     start_new_session=True, cwd=scratch)
        self.model_name = None

    def wait_ready(self, timeout=3600):
        while now() - self.t_start < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode} while loading; see {self.log_path}")
            try:
                with urllib.request.urlopen(self.base + "/api/tags", timeout=5) as r:
                    tags = json.load(r)
                models = tags.get("models") or []
                if models:
                    self.model_name = models[0].get("name") or models[0].get("model")
                    return now() - self.t_start
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError, OSError):
                pass
            time.sleep(0.5)
        raise RuntimeError("server not ready in time")

    def log_text(self):
        self.log.flush()
        with open(self.log_path, encoding="utf-8", errors="replace") as f:
            return f.read()

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.log.close()


def placement_args(args):
    if args.placement in PLACEMENTS:
        return PLACEMENTS[args.placement][0]
    return args.placement_args.split()


def placement_env(args):
    env = {"MAX_CONTEXT": str(args.max_context)} if args.max_context > 0 else {}
    env.update(PLACEMENTS[args.placement][1] if args.placement in PLACEMENTS else {})
    return env


def chat(server, messages, num_predict, effort=None, timeout=7200):
    body = {"model": server.model_name, "messages": messages, "stream": True, "think": False,
            "options": {"num_predict": num_predict, "temperature": 0, "top_k": 1, "top_p": 1, "repeat_penalty": 1, "seed": 0}}
    if effort:
        body["reasoning_effort"] = effort
    req = urllib.request.Request(server.base + "/api/chat/ollama", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = now()
    first = last = None
    thinking, content, final = [], [], None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if o.get("error"):
                raise RuntimeError(o["error"])
            msg = o.get("message") or {}
            c, t = msg.get("content") or "", msg.get("thinking") or ""
            if c or t:
                ts = now()
                if first is None:
                    first = ts
                last = ts
            content.append(c)
            thinking.append(t)
            if o.get("done"):
                final = o
    t1 = now()
    f = final or {}
    prompt_tokens, hit = f.get("prompt_eval_count", 0), f.get("prompt_cache_hit_tokens", 0)
    prompt_s, eval_s = f.get("prompt_eval_duration", 0) / 1e9, f.get("eval_duration", 0) / 1e9
    evals = f.get("eval_count", 0)
    res = {
        "t_send": t0, "t_first": first, "t_last": last, "t_done": t1,
        "ttft_s": (first - t0) if first else None, "wall_s": t1 - t0,
        "prompt_tokens": prompt_tokens, "cache_hit_tokens": hit, "prompt_s": prompt_s,
        "prefill_tps": (prompt_tokens - hit) / prompt_s if prompt_s > 0 else None,
        "eval_tokens": evals, "eval_s": eval_s, "decode_tps": evals / eval_s if eval_s > 0 else None,
        "client_decode_tps": (evals - 1) / (last - first) if first and last and last > first and evals > 1 else None,
        "done_reason": f.get("done_reason"), "thinking": "".join(thinking), "content": "".join(content),
    }
    return res


def count_tokens(server, text):
    req = urllib.request.Request(server.base + "/v1/messages/count_tokens",
                                 data=json.dumps({"model": server.model_name, "messages": [{"role": "user", "content": text}]}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["input_tokens"]


def union_seconds(intervals):
    total, end = 0.0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def gpu_memory():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        return {int(a): int(b) for a, b, _ in (l.split(", ") for l in out.strip().splitlines())}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}


def proc_memory(pid):
    keys = ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem")
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                k = line.split(":")[0]
                if k in keys:
                    out[k + "_kib"] = int(line.split()[1])
    except OSError:
        pass
    return out


def cgroup_file_bytes():
    for path in ("/sys/fs/cgroup/memory.stat", "/sys/fs/cgroup/memory/memory.stat"):
        try:
            with open(path) as f:
                for line in f:
                    k, v = line.split()
                    if k in ("file", "cache"):
                        return int(v)
        except OSError:
            continue
    return None


def shards(model):
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", model)
    return sorted(glob.glob(f"{m.group(1)}-*-of-{m.group(2)}.gguf")) if m else [model]


def cached_bytes(paths):
    """The bytes of PATHS in the page cache (mincore over a fresh read-only mapping; None where that is not available)."""
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        total = 0
        for p in paths:
            size = os.path.getsize(p)
            if size == 0:
                continue
            fd = os.open(p, os.O_RDONLY)
            try:
                addr = libc.mmap(None, size, 1, 1, fd, 0)
                if addr in (None, ctypes.c_void_p(-1).value):
                    return None
                try:
                    vec = (ctypes.c_ubyte * ((size + 4095) // 4096))()
                    if libc.mincore(addr, size, vec) != 0:
                        return None
                    total += sum(v & 1 for v in bytes(vec)) * 4096
                finally:
                    libc.munmap(addr, size)
            finally:
                os.close(fd)
        return total
    except (OSError, AttributeError):
        return None


def evict(model):
    before = cgroup_file_bytes()
    t0 = now()
    for p in shards(model):
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    # The model's own pages left cached (another process mapping them keeps them): a cold load needs this near 0.
    return {"files": len(shards(model)), "cgroup_file_bytes_before": before, "cgroup_file_bytes_after": cgroup_file_bytes(),
            "model_cached_bytes_after": cached_bytes(shards(model)), "seconds": now() - t0}


class Recorder:
    def __init__(self, server):
        self.server = server
        self.samples = []

    def sample(self, phase):
        s = {"phase": phase, "gpu_mib": gpu_memory(), "proc": proc_memory(self.server.proc.pid), "cgroup_file_bytes": cgroup_file_bytes()}
        self.samples.append(s)
        return s


def run_plain(server, corpus, rec, results):
    rec.sample("loaded")
    results["warmup"] = chat(server, [{"role": "user", "content": "Say hello."}], 32)

    greedy = []
    for i, p in enumerate(GREEDY_PROMPTS):
        r = chat(server, [{"role": "user", "content": p}], GREEDY_TOKENS)
        r["name"], r["prompt"] = f"greedy-{i}", p
        greedy.append(r)
    results["greedy"] = greedy
    rec.sample("greedy")

    prefill = []
    for size in PREFILL_SIZES:
        for rep in range(PREFILL_REPEATS):
            q = "\n\nIn two sentences, what is the text above about?"
            body = corpus.body(server, size, f"prefill-{size}-{rep}", q)
            r = chat(server, [{"role": "user", "content": body + q}], PREFILL_DECODE)
            r.update(name=f"prefill-{size}-{rep}", size=size, repeat=rep)
            r.pop("thinking"); r.pop("content")
            prefill.append(r)
        rec.sample(f"prefill-{size}")
    results["prefill"] = prefill

    for c_level in CONC_LEVELS:
        conc = run_concurrency(server, corpus, c_level)
        results.setdefault("concurrency_by_c", {})[str(c_level)] = conc
        if c_level == CONC:
            results["concurrency"] = conc
        if c_level == 8:
            results["concurrency8"] = conc   # --conc8 (D57/D60's C = 8 wave), the key S8/S9's runs and summaries read
        rec.sample(f"concurrency-{c_level}")

    results["ngram_plain"] = run_ngram(server, corpus)
    rec.sample("ngram-plain")
    results["multiturn_plain"] = run_multiturn(server, corpus)
    rec.sample("multiturn-plain")


def run_concurrency(server, corpus, CONC):
    """CONC requests of ~CONC_PROMPT-token prompts x CONC_TOKENS started together, CONC_REPEATS times (C = 4's bodies are the
    bench's original ones; other levels take their own slots of the corpus)."""
    conc = []
    for rep in range(CONC_REPEATS):
        q = "\n\nSummarize the text above in a short paragraph."
        slot = (lambda k: f"conc-{rep}-{k}") if CONC == 4 else (lambda k: f"conc{CONC}-{rep}-{k}")
        prompts = [corpus.body(server, CONC_PROMPT, slot(k), q) + q for k in range(CONC)]
        out = [None] * CONC
        barrier = threading.Barrier(CONC)

        def go(k):
            barrier.wait()
            out[k] = chat(server, [{"role": "user", "content": prompts[k]}], CONC_TOKENS)

        threads = [threading.Thread(target=go, args=(k,)) for k in range(CONC)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for r in out:
            r.pop("thinking"); r.pop("content")
        start, end = min(r["t_send"] for r in out), max(r["t_done"] for r in out)
        toks = sum(r["eval_tokens"] for r in out)
        # Decode throughput over the union of the requests' decode windows: requests served one at a time add their windows
        # (a single stream's rate), requests decoded together share one (up to C times it).
        decoding = union_seconds([(r["t_first"], r["t_last"]) for r in out if r["t_first"] and r["t_last"]])
        conc.append({"repeat": rep, "requests": out, "wall_s": end - start, "eval_tokens": toks,
                     "aggregate_tps": toks / (end - start),
                     "aggregate_decode_tps": sum(r["eval_tokens"] - 1 for r in out) / decoding if decoding > 0 else None,
                     "first_token_spread_s": max(r["t_first"] for r in out) - min(r["t_first"] for r in out)})
    return conc


def ngram_messages(server, corpus, k):
    q = "\n\nReproduce the text above verbatim inside one fenced code block. Add nothing else."
    return [{"role": "user", "content": corpus.body(server, NGRAM_BODY, f"ngram-{k}", q) + q}]


def run_ngram(server, corpus):
    out = []
    for k in range(NGRAM_PROMPTS):
        r = chat(server, ngram_messages(server, corpus, k), NGRAM_TOKENS, effort="low")
        r["name"] = f"ngram-{k}"
        out.append(r)
    return out


def run_multiturn(server, corpus):
    """A client that sends each reply back as it received it (its reasoning, if any, inside <think></think>, where the
    template keeps past reasoning), over three turns; turn 0 carries a ~2K-token document."""
    convs = []
    for style in ("reply-echoed",):
        body = corpus.body(server, MULTITURN_BODY, "multiturn", "\n\n" + MULTITURN_QUESTIONS[0])
        messages, turns = [], []
        for t, q in enumerate(MULTITURN_QUESTIONS):
            messages.append({"role": "user", "content": (body + "\n\n" + q) if t == 0 else q})
            r = chat(server, messages, MULTITURN_TOKENS, effort="low")
            r["turn"] = t
            reply = r["content"].strip()
            if r["thinking"]:
                reply = "<think>" + r["thinking"] + "</think>" + reply
            messages.append({"role": "assistant", "content": reply})
            turns.append(r)
        convs.append({"style": style, "turns": turns})
    return convs


def spec_stats(server, log_before):
    time.sleep(1.0)
    stats = SPEC_RE.findall(server.log_text()[log_before:])
    return [dict(zip(("request", "drafted", "accepted", "verify_steps", "plain_steps", "rollbacks"),
                     (s[0],) + tuple(int(x) for x in s[1:]))) for s in stats]


def run_spec(server, corpus, rec, results):
    """The speculative sessions ("spec": --spec-type ngram; "nextn": --spec-type draft-head, the checkpoint's NextN head, which
    the runtime family loads only then, D25): the n-gram prompts (they quote their input), then the free-text greedy prompts
    (the plain session's; lossless and speed against its streams)."""
    rec.sample("loaded")
    results["warmup"] = chat(server, [{"role": "user", "content": "Say hello."}], 32)
    log_before = len(server.log_text())
    results["ngram"] = run_ngram(server, corpus)
    results["ngram_stats_lines"] = spec_stats(server, log_before)
    rec.sample("ngram")
    log_before = len(server.log_text())
    greedy = []
    for i, p in enumerate(GREEDY_PROMPTS):
        r = chat(server, [{"role": "user", "content": p}], GREEDY_TOKENS)
        r["name"], r["prompt"] = f"greedy-{i}", p
        greedy.append(r)
    results["greedy"] = greedy
    results["greedy_stats_lines"] = spec_stats(server, log_before)
    rec.sample("greedy")


def run_vision(server, corpus, rec, results):
    rec.sample("loaded")
    results["warmup"] = chat(server, [{"role": "user", "content": "Say hello."}], 32)
    manifest = json.load(open(server.args.media))
    base = os.path.dirname(os.path.abspath(server.args.media))
    out = []
    for it in manifest["images"]:
        with open(os.path.join(base, it["file"]), "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        r = chat(server, [{"role": "user", "content": it["question"], "images": [b64]}], 512)
        r.update(name=it["file"], question=it["question"],
                 correct=re.search(it["expect_regex"], r["content"], re.I) is not None)
        out.append(r)
    results["images"] = out
    rec.sample("vision")


def run_reuse(server, corpus, rec, results):
    rec.sample("loaded")
    results["warmup"] = chat(server, [{"role": "user", "content": "Say hello."}], 32)
    log_before = len(server.log_text())
    results["multiturn"] = run_multiturn(server, corpus)
    time.sleep(1.0)
    results["reuse_lines"] = [l.strip() for l in server.log_text()[log_before:].splitlines()
                              if re.search(r"Radix prompt reuse|no room for another sequence slot|chat\.complete", l)][:40]
    rec.sample("multiturn")


def session(args, name, extra, corpus, out_dir, evict_first):
    res = {"session": name}
    if evict_first:
        res["evict"] = evict(args.model)
    res["cgroup_file_bytes_at_start"] = cgroup_file_bytes()
    srv = Server(args, name, extra, out_dir)
    res["command"] = srv.cmd
    res["placement_env"] = srv.env_extra
    rec = Recorder(srv)
    try:
        res["ready_s"] = srv.wait_ready()
        res["model_name"] = srv.model_name
        {"plain": run_plain, "spec": run_spec, "nextn": run_spec, "reuse": run_reuse, "vision": run_vision}[name](srv, corpus, rec, res)
    except Exception as ex:  # recorded, never a pass
        res["error"] = f"{type(ex).__name__}: {ex}"
    finally:
        log = srv.log_text()
        res["loader_lines"] = LOAD_RE.findall(log)
        res["placement_lines"] = [l for l in log.splitlines() if re.search(r"\[glm(-cuda)?\]\s+(device|context|rank|tp|tensor|layer)", l)][:40]
        res["warnings"] = [l for l in log.splitlines()
                           if re.search(r"fallback|unavailable|preempt|waits for capacity|has no GPU implementation|OutOfMemory|out of memory", l, re.I)
                           and not re.search(r"userInput=|assistantOutput=|fullInput=", l)][:40]
        res["memory_samples"] = rec.samples
        srv.stop()
        res["exit_code"] = srv.proc.returncode
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--placement", required=True)
    ap.add_argument("--placement-args", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="arm")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--evict", action="store_true", help="evict the model's pages before the plain session (a cold load)")
    ap.add_argument("--port", type=int, default=5180)
    ap.add_argument("--sessions", default="plain,spec,reuse")
    ap.add_argument("--conc8", action="store_true", help="a C = 8 wave after the C = 4 one (aggregate tok/s at C = 8)")
    ap.add_argument("--max-context", type=int, default=20480, help="MAX_CONTEXT for every session; 0 leaves it unset")
    ap.add_argument("--dotnet", default="dotnet")
    ap.add_argument("--server-dll", default="TensorSharp.Server.Host.dll",
                    help="the host in TREE/TensorSharp.Server.Host/bin: the shipped server (a tree before the switch, main "
                         "94e7ffdc: the legacy; since stage S10: the runtime family)")
    ap.add_argument("--quick", action="store_true", help="a smoke run of every phase at a fraction of its size")
    ap.add_argument("--mmproj", default="", help="the vision companion GGUF (the vision session)")
    ap.add_argument("--media", default="", help="a labeled image manifest (the vision session)")
    ap.add_argument("--prefill-sizes", default="", help="comma list of prefill body sizes (default 512,2048,4096,16384; a 32768 "
                                                        "body needs --max-context of about 40960)")
    ap.add_argument("--concurrency", default="", help="comma list of concurrency levels (default 4)")
    args = ap.parse_args()
    global GREEDY_PROMPTS, GREEDY_TOKENS, PREFILL_SIZES, PREFILL_REPEATS, CONC_REPEATS, CONC_TOKENS, NGRAM_PROMPTS, MULTITURN_QUESTIONS
    global CONC_LEVELS
    if args.prefill_sizes:
        PREFILL_SIZES = [int(x) for x in args.prefill_sizes.split(",") if x]
    if args.concurrency:
        CONC_LEVELS = [int(x) for x in args.concurrency.split(",") if x]
    global CONC8
    CONC8 = args.conc8
    if CONC8 and 8 not in CONC_LEVELS:
        CONC_LEVELS = CONC_LEVELS + [8]
    if args.quick:
        GREEDY_PROMPTS, GREEDY_TOKENS, PREFILL_SIZES, PREFILL_REPEATS = GREEDY_PROMPTS[:2], 32, [512], 1
        CONC_REPEATS, CONC_TOKENS, NGRAM_PROMPTS, MULTITURN_QUESTIONS = 1, 32, 1, MULTITURN_QUESTIONS[:2]
    out_dir = os.path.join(args.out, f"{args.label}.{args.placement}.r{args.round}")
    os.makedirs(out_dir, exist_ok=True)
    corpus = Corpus(args.corpus)
    run = {"label": args.label, "tree": os.path.abspath(args.tree), "server_dll": args.server_dll, "placement": args.placement, "round": args.round,
           "model": args.model, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sessions": {}}
    try:
        with open(os.path.join(args.tree, ".s0-commit")) as f:
            run["tree_commit"] = f.read().strip()
    except OSError:
        pass
    for name in args.sessions.split(","):
        extra = {"plain": ["--no-prefix-cache"], "spec": ["--no-prefix-cache", "--spec", "--spec-type", "ngram"], "reuse": [],
                 "vision": ["--no-prefix-cache"],
                 "nextn": ["--no-prefix-cache", "--spec", "--spec-type", "draft-head"]}[name]
        run["sessions"][name] = session(args, name, extra, corpus, out_dir, evict_first=args.evict and name == "plain")
        with open(os.path.join(out_dir, "result.json"), "w") as f:
            json.dump(run, f, indent=1)
    run["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(run, f, indent=1)
    errors = [s.get("error") for s in run["sessions"].values() if s.get("error")]
    print(f"{args.label} {args.placement} r{args.round}: " + ("; ".join(errors) if errors else "ok"))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
