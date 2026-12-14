#!/usr/bin/env python3
"""GLM-5.3 Flash (glm5next) host and device memory probe: one server session on one placement, phase by phase.

Stage S9 of docs/design/glm53flash-unified.md (section 6.3: peak VRAM per GPU and host RSS at 512, 16K and 32K contexts and at
C = 4, with and without --spec; a long-prompt C = 4 wave must be admitted or refused cleanly, never abort). It reuses the serving
bench's server and request helpers (glm53flash-serving-bench.py: same flags, the same greedy pinning, corpus bodies sized by the
server's own token count), and after every phase records:
  * the server's /proc status (VmHWM = peak RSS, VmRSS, RssAnon, RssFile),
  * /proc/<pid>/smaps classified: the native heap ([heap]), anonymous mappings (the .NET GC's regions and glibc's arenas; the
    validation host's SIGUSR1 line gives the managed heap's committed bytes so the rest is native), the GPU driver's mappings
    (/dev/nvidia*), the model files' pages (*.gguf), code (*.so, *.dll), other files,
  * the validation host's managed-heap line (SIGUSR1 -> "[gcinfo] ..."; the legacy's own host has none),
  * per-GPU used memory: after the phase, and the peak over the phase (nvidia-smi polled every 0.25 s while it runs),
  * while the server loads: its RSS, anonymous and file peaks (/proc status every 0.2 s), each with the log line it followed.
Phases: loaded, short (one short request), p512 / p16k / p32k (one prompt each, then 64 tokens), c4 (4 x ~512-token prompts x 256
tokens together), c4long (4 x --long-tokens prompts together: admitted, queued or refused - each outcome is recorded with the
server's answer; the process must still be serving afterwards).

Usage: glm53flash-memory-probe.py --tree TREE --model SHARD1.gguf --corpus TEXT --placement ggml_cuda-ls4 --out DIR
       [--server-dll Glm5NextRuntimeHost.dll] [--max-context 40960] [--spec] [--phases loaded,short,p512,p16k,p32k,c4,c4long]
       [--long-tokens 16384] [--evict] [--port 5186] [--gcinfo]
"""
import argparse
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("glm53bench", os.path.join(_here, "glm53flash-serving-bench.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def classify_smaps(pid):
    """Rss and Anonymous kB per class of mapping."""
    classes = {}
    current = None
    try:
        with open(f"/proc/{pid}/smaps") as f:
            for line in f:
                if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
                    parts = line.split(None, 5)
                    path = parts[5].strip() if len(parts) > 5 else ""
                    if path == "[heap]":
                        current = "native_heap"
                    elif path == "":
                        current = "anon_mmap"
                    elif path.startswith("/dev/nvidia") or "nvidia" in path and path.startswith("/dev"):
                        current = "gpu_driver"
                    elif path.endswith(".gguf"):
                        current = "model_files"
                    elif path.startswith("[stack") or path in ("[vvar]", "[vdso]", "[vsyscall]"):
                        current = "stacks_kernel"
                    elif re.search(r"\.(so(\.\d+)*|dll)$", path):
                        current = "code"
                    elif path.startswith("/memfd:") or path.startswith("/dev/shm") or "(deleted)" in path:
                        current = "shm_deleted"
                    else:
                        current = "other_files"
                    c = classes.setdefault(current, {"rss_kib": 0, "anon_kib": 0, "mappings": 0})
                    c["mappings"] += 1
                elif current and line.startswith("Rss:"):
                    classes[current]["rss_kib"] += int(line.split()[1])
                elif current and line.startswith("Anonymous:"):
                    classes[current]["anon_kib"] += int(line.split()[1])
    except OSError:
        pass
    return classes


def anon_mmap_sizes(pid, top=12):
    """The largest anonymous mappings by resident bytes (size kB, rss kB, anon kB): GC regions vs native arenas by shape."""
    out, cur = [], None
    try:
        with open(f"/proc/{pid}/smaps") as f:
            for line in f:
                m = re.match(r"^([0-9a-f]+)-([0-9a-f]+) \S+ \S+ \S+ \S+\s*(.*)$", line)
                if m:
                    cur = None
                    if m.group(3).strip() == "":
                        cur = {"size_kib": (int(m.group(2), 16) - int(m.group(1), 16)) // 1024, "rss_kib": 0}
                        out.append(cur)
                elif cur is not None and line.startswith("Rss:"):
                    cur["rss_kib"] = int(line.split()[1])
    except OSError:
        pass
    out.sort(key=lambda x: -x["rss_kib"])
    return out[:top]


class GpuPeak:
    """Per-GPU used memory peak while a phase runs (nvidia-smi every 0.25 s)."""

    def __init__(self):
        self.peak, self._stop, self._t = {}, threading.Event(), None

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            for k, v in bench.gpu_memory().items():
                self.peak[k] = max(self.peak.get(k, 0), v)
            self._stop.wait(0.25)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


class LoadTrace:
    """The server's host memory while it loads (/proc/<pid>/status every 0.2 s): the samples at the peaks of RSS, of its anonymous
    part and of its file part, each with the server log's last line then (which load step was running)."""

    def __init__(self, server):
        self.server, self.peaks, self._stop, self._t = server, {}, threading.Event(), None

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        t0 = time.time()
        while not self._stop.is_set():
            m = bench.proc_memory(self.server.proc.pid)
            for key in ("VmRSS_kib", "RssAnon_kib", "RssFile_kib"):
                if m.get(key, 0) > self.peaks.get(key, {}).get(key, -1):
                    try:
                        lines = [l for l in self.server.log_text().splitlines() if l.strip()]
                    except OSError:
                        lines = []
                    self.peaks[key] = dict(m, t=round(time.time() - t0, 1), last_log=(lines[-1][:200] if lines else ""))
            self._stop.wait(0.2)

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def describe(self):
        return "; ".join(f"peak {k[:-4]} {v[k] / 1048576:.2f} GiB at {v['t']} s (anon {v.get('RssAnon_kib', 0) / 1048576:.2f}, "
                         f"file {v.get('RssFile_kib', 0) / 1048576:.2f}) after \"{v['last_log'][:120]}\""
                         for k, v in self.peaks.items())


def gcinfo(server, timeout=5.0):
    """The validation host's managed-heap line after SIGUSR1 (None from a host without the probe)."""
    before = len(server.log_text())
    try:
        os.kill(server.proc.pid, signal.SIGUSR1)
    except OSError:
        return None
    t0 = time.time()
    while time.time() - t0 < timeout:
        text = server.log_text()[before:]
        m = re.search(r"\[gcinfo\] ([^\n]*)", text)
        if m:
            return dict(kv.split("=", 1) for kv in m.group(1).split())
        time.sleep(0.2)
    return None


def snapshot(server, phase, peak, extra=None):
    s = {"phase": phase, "t": time.time(), "proc": bench.proc_memory(server.proc.pid), "smaps": classify_smaps(server.proc.pid),
         "anon_top": anon_mmap_sizes(server.proc.pid), "gpu_mib_after": bench.gpu_memory(), "gpu_mib_peak": peak,
         "gcinfo": gcinfo(server) if server.args.gcinfo else None}
    if extra:
        s.update(extra)
    p = s["proc"]
    print(f"[{phase}] VmHWM {p.get('VmHWM_kib', 0) / 1048576:.2f} GiB, RSS {p.get('VmRSS_kib', 0) / 1048576:.2f}, "
          f"anon {p.get('RssAnon_kib', 0) / 1048576:.2f}, file {p.get('RssFile_kib', 0) / 1048576:.2f}; GPU peak {peak}; "
          f"heap {s['smaps'].get('native_heap', {}).get('rss_kib', 0) / 1048576:.2f}, anon mmap "
          f"{s['smaps'].get('anon_mmap', {}).get('rss_kib', 0) / 1048576:.2f}; gc {s['gcinfo']}", flush=True)
    return s


def one(server, corpus, tokens, slot, decode=64):
    q = "\n\nIn two sentences, what is the text above about?"
    body = corpus.body(server, tokens, slot, q)
    r = bench.chat(server, [{"role": "user", "content": body + q}], decode)
    r.pop("thinking", None)
    r.pop("content", None)
    return r


def together(server, corpus, tokens, slot, count, decode):
    q = "\n\nSummarize the text above in a short paragraph."
    prompts = [corpus.body(server, tokens, f"{slot}-{k}", q) + q for k in range(count)]
    out = [None] * count
    barrier = threading.Barrier(count)

    def go(k):
        barrier.wait()
        try:
            r = bench.chat(server, [{"role": "user", "content": prompts[k]}], decode)
            r.pop("thinking", None)
            r.pop("content", None)
            out[k] = r
        except Exception as e:  # a refused request: its answer is the record
            out[k] = {"error": f"{type(e).__name__}: {e}"}

    threads = [threading.Thread(target=go, args=(k,)) for k in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--placement", required=True)
    ap.add_argument("--placement-args", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-dll", default="TensorSharp.Server.Host.dll")
    ap.add_argument("--max-context", type=int, default=40960)
    ap.add_argument("--spec", action="store_true", help="--spec (the NextN head drafts on the runtime; the legacy prints a notice)")
    ap.add_argument("--phases", default="loaded,short,p512,p16k,p32k,c4,c4long")
    ap.add_argument("--long-tokens", type=int, default=16384)
    ap.add_argument("--evict", action="store_true")
    ap.add_argument("--port", type=int, default=5186)
    ap.add_argument("--dotnet", default="dotnet")
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--gcinfo", action="store_true",
                    help="send SIGUSR1 for the managed-heap line (only a host with the probe: SIGUSR1 ends a process without a handler)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    phases = args.phases.split(",")
    record = {"args": vars(args), "phases": []}
    if args.evict:
        record["evict"] = bench.evict(args.model)
    corpus = bench.Corpus(args.corpus)
    extra = ["--no-prefix-cache"] + (["--spec"] if args.spec else [])
    server = bench.Server(args, "memory" + ("-spec" if args.spec else ""), extra, args.out)
    try:
        with GpuPeak() as gp, LoadTrace(server) as lt:
            record["ready_s"] = server.wait_ready()
        record["load_trace"] = lt.peaks
        print(f"[load] ready in {record['ready_s']:.1f} s; {lt.describe()}", flush=True)
        record["phases"].append(snapshot(server, "loaded", gp.peak))
        plan = {"short": ("one", 0), "p512": ("one", 512), "p16k": ("one", 16384), "p32k": ("one", 32768)}
        for phase in phases[1:]:
            with GpuPeak() as gp:
                if phase == "short":
                    res = bench.chat(server, [{"role": "user", "content": "Say hello."}], 32)
                    res.pop("thinking", None)
                    res.pop("content", None)
                elif phase in plan:
                    res = one(server, corpus, plan[phase][1], f"mem-{phase}")
                elif phase == "c4":
                    res = together(server, corpus, 512, "mem-c4", 4, 256)
                elif phase == "c4long":
                    res = together(server, corpus, args.long_tokens, "mem-c4long", 4, 64)
                else:
                    raise SystemExit(f"unknown phase {phase}")
            alive = server.proc.poll() is None
            snap = snapshot(server, phase, gp.peak, {"result": res, "alive": alive})
            record["phases"].append(snap)
            if not alive:
                print(f"[{phase}] the server exited ({server.proc.returncode})", flush=True)
                break
        if server.proc.poll() is None:
            record["after"] = bench.chat(server, [{"role": "user", "content": "Say hello."}], 16)
            record["after"].pop("thinking", None)
    finally:
        server.stop()
        with open(os.path.join(args.out, "memory.json"), "w") as f:
            json.dump(record, f, indent=1, default=str)


if __name__ == "__main__":
    main()
