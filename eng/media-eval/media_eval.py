#!/usr/bin/env python3
"""media_eval.py: runs image and video generation engines over seeded cases and records what happened.

    media_eval.py list     --cases cases/qwen-image.json
    media_eval.py plan     --machine machines/mac.json --cases cases/qwen-image.json --suite timing --arms ts-metal,sdcpp-metal
    media_eval.py run      --machine machines/mac.json --cases cases/qwen-image.json --suite timing --arms ts-metal,sdcpp-metal --out <dir>
    media_eval.py session  --machine machines/mac.json --cases cases/qwen-image.json --session repeat4 --arms ts-metal --out <dir>
    media_eval.py sources  --machine machines/mac.json --cases cases/qwen-image.json --out <dir>        (edit/keyframe pictures)

A CELL is one request: (case, variant, size, seed). `run` executes every cell of a suite on every arm, `warmup + reps`
times, the arms in rotated order (two arms: A B, B A, A B, ...), one engine process per request, each through the
machine's job wrapper (runner.py measures inside the wrapper). Every finished request appends one JSON line to
<out>/runs/<machine>-<family>.jsonl; outputs, logs and job files go under <out>/outputs/. A cell that already has its
record is skipped, so an interrupted run continues where it stopped (--redo runs it again). On a busy lock queue run the
whole command inside one ticket instead (`<wrap> media_eval.py run ... --no-wrap --budget 600`, repeated while it exits 75).

What is recorded per request: the arm and the engine's revision, the model files with bytes and SHA-256, the exact
command and environment additions, exit code, wall time, the engine's own stage times (load, text, vision, VAE encode,
per step, denoise, decode, audio), sampled peak memory, the engine's placement lines, the output's hash and size, load
average, and whether the request was a warm-up. Nothing is estimated: a stage an engine does not print is absent.

Quality is scored afterwards by score.py from these records; summarize.py writes the tables.
Standard library only (it must run unchanged on macOS and Ubuntu 24.04).
"""
import argparse
import fnmatch
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engines  # noqa: E402
import families  # noqa: E402

RUNNER = os.path.join(HERE, "runner.py")


# ---------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------
def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_machine(path):
    """A machine file, every "~/..." in it expanded: it names one computer's own directories."""
    if not os.path.isfile(path):
        raise SystemExit(f"no machine file {path}: copy an example from {os.path.join(HERE, 'machines')} to it and set its "
                         "paths (git ignores the copy)")

    def expand(value):
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        if isinstance(value, list):
            return [expand(v) for v in value]
        return os.path.expanduser(value) if isinstance(value, str) and value.startswith("~/") else value
    return expand(read_json(path))


def write_json(path, value):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def append_jsonl(path, value):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")


def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(26)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", head[16:24])


def write_mask_png(path, width, height, box):
    """An 8-bit grayscale mask: white inside the normalized box [x0, y0, x1, y1], black elsewhere."""
    x0, y0, x1, y1 = (int(round(box[0] * width)), int(round(box[1] * height)),
                      int(round(box[2] * width)), int(round(box[3] * height)))
    white, black = b"\xff", b"\x00"
    inside = b"\x00" + black * x0 + white * (x1 - x0) + black * (width - x1)
    outside = b"\x00" + black * width
    raw = outside * y0 + inside * (y1 - y0) + outside * (height - y1)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return [x0, y0, x1, y1]


def host_info():
    info = {"node": platform.node(), "platform": platform.platform(), "machine": platform.machine()}
    if sys.platform == "darwin":
        for key, name in (("cpu", "machdep.cpu.brand_string"), ("memory_bytes", "hw.memsize"), ("cores", "hw.ncpu")):
            try:
                info[key] = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
    else:
        for key, path in (("cgroup_memory_max", "/sys/fs/cgroup/memory.max"), ("cgroup_cpu_max", "/sys/fs/cgroup/cpu.max")):
            try:
                with open(path) as f:
                    info[key] = f.read().strip()
            except OSError:
                pass
        try:
            info["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                          capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            pass
    return info


# ---------------------------------------------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------------------------------------------
class Family:
    """One cases/<family>.json with its prompt set expanded into cases."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.spec = read_json(self.path)
        self.family = self.spec["family"]
        self.cases = {}
        if self.spec.get("prompts"):
            prompts = read_json(os.path.join(os.path.dirname(self.path), self.spec["prompts"]))
            for item in prompts["t2i"]:
                case = dict(item, id="t2i-" + item["id"], kind="t2i")
                self.cases[case["id"]] = case
        for group in ("edits", "videos"):
            for item in self.spec.get(group, []):
                self.cases[item["id"]] = dict(item)

    def suite(self, name):
        if name not in self.spec["suites"]:
            raise SystemExit(f"{self.path}: no suite {name!r} (have: {', '.join(self.spec['suites'])})")
        return self.spec["suites"][name]

    def select(self, patterns):
        chosen = []
        for pattern in patterns:
            matched = [cid for cid in self.cases if fnmatch.fnmatchcase(cid, pattern)]
            if not matched:
                raise SystemExit(f"{self.path}: no case matches {pattern!r}")
            chosen += [cid for cid in matched if cid not in chosen]
        return chosen

    def size(self, name):
        value = self.spec["sizes"][name]
        return {"width": value[0], "height": value[1], **({"frames": value[2]} if len(value) > 2 else {})}

    def cell_id(self, case_id, variant, size, seed):
        dims = "x".join(str(v) for v in self.spec["sizes"][size])
        return f"{case_id}@{variant}@{dims}@s{seed}"


def cells_of(family, suite, args):
    spec = dict(family.suite(suite))
    cells = []
    for case_id in family.select(args.case or spec["cases"]):
        for variant in (args.variant or spec["variants"]):
            for seed in (args.seed or spec["seeds"]):
                cells.append({"case": case_id, "variant": variant, "size": args.size or spec["size"], "seed": seed,
                              "steps": args.steps or spec.get("steps")})
    warmup = spec.get("warmup", 0) if args.warmup is None else args.warmup
    reps = spec.get("reps", 1) if args.reps is None else args.reps
    return cells, warmup, reps


# ---------------------------------------------------------------------------------------------------------------
# The run context: machine, arms, model sets, sources
# ---------------------------------------------------------------------------------------------------------------
class Context:
    def __init__(self, args):
        self.args = args
        self.machine = load_machine(args.machine)
        self.name = self.machine["machine"]
        self.out = os.path.abspath(args.out) if getattr(args, "out", None) else None
        self.hashes = families.HashCache(os.path.join(self.out, "sha256-cache.json")) if self.out and not args.no_hash else None
        self.adapters, self.identities, self.model_cache, self.host = {}, {}, {}, host_info()

    def arm(self, name):
        if name not in self.machine["arms"]:
            raise SystemExit(f"{self.args.machine}: no arm {name!r} (have: {', '.join(self.machine['arms'])})")
        if name not in self.adapters:
            self.adapters[name] = engines.make(self.machine["arms"][name])
            self.identities[name] = self.adapters[name].identity()
        return self.adapters[name]

    def model_set(self, family, variant, arm_name):
        arm = self.machine["arms"][arm_name]
        chosen = ((arm.get("model_sets") or {}).get(family, {}).get(variant)
                  or (self.machine.get("model_sets") or {}).get(family, {}).get(variant)
                  or families.DEFAULT_MODEL_SET[family][variant])
        if chosen not in self.model_cache:
            files = families.resolve(chosen, self.machine)
            self.model_cache[chosen] = (files, families.describe(chosen, files, self.hashes))
        return (chosen,) + self.model_cache[chosen]

    def jsonl(self, family):
        return os.path.join(self.out, "runs", f"{self.name}-{family}.jsonl")

    # ---- one measured engine process ----------------------------------------------------------------------
    def launch(self, job, wrap=True):
        write_json(job["job_file"], job)
        if os.path.exists(job["result"]):
            os.remove(job["result"])
        wrap = wrap and not getattr(self.args, "no_wrap", False)
        command = (self.machine.get("wrap", []) if wrap else []) + [self.machine.get("python", sys.executable), RUNNER, job["job_file"]]
        waited = time.monotonic()
        code = subprocess.call(command)
        waited = time.monotonic() - waited
        if not os.path.isfile(job["result"]):
            return {"exit_code": None, "wall_seconds": None, "runner_failed": code, "memory": {}}, waited
        return read_json(job["result"]), waited

    def base_job(self, directory, stem, timeout):
        os.makedirs(directory, exist_ok=True)
        job = {"id": stem, "log": os.path.join(directory, stem + ".log"), "result": os.path.join(directory, stem + ".result.json"),
               "job_file": os.path.join(directory, stem + ".job.json"), "timeout": timeout,
               "sample_seconds": self.machine.get("sample_seconds", 2), "guard": self.machine.get("guard", {})}
        if os.path.exists(job["log"]):
            os.remove(job["log"])
        return job


def concrete_case(ctx, family, cell, source_arm):
    """The cell's case with its size, steps and file paths filled in (sources and masks are made when missing)."""
    case = dict(family.cases[cell["case"]])
    variant = family.spec["variants"][cell["variant"]]
    case.update(family.size(cell["size"]))
    case["steps"] = cell.get("steps") or case.get("steps") or variant.get("steps")
    case["cfg"] = case.get("cfg", variant.get("cfg", 1))
    for key in ("images",):
        if case.get(key):
            case[key] = [ensure_source(ctx, family, name, source_arm) for name in case[key]]
    for key in ("first_frame", "last_frame"):
        if case.get(key):
            case[key] = ensure_source(ctx, family, case[key], source_arm)
    if case.get("mask_box"):
        width, height = png_size(case["images"][0])
        mask = os.path.join(ctx.out, "masks", family.family, f"{cell['case']}-{width}x{height}.png")
        case["mask_pixels"] = write_mask_png(mask, width, height, case["mask_box"])
        case["mask"] = mask
    return case


def ensure_source(ctx, family, name, source_arm):
    """The picture an edit or keyframe case starts from: one text-to-image output of `source_arm`, made once per
    output directory and then given to every engine as the same file."""
    spec = family.spec["sources"][name]
    owner = family if spec.get("family", family.family) == family.family else Family(
        os.path.join(os.path.dirname(family.path), spec["family"] + ".json"))
    dims = "x".join(str(v) for v in owner.spec["sizes"][spec["size"]])
    target = os.path.join(ctx.out, "sources", owner.family, f"{spec['case']}@{spec['variant']}@{dims}@s{spec['seed']}.png")
    if os.path.isfile(target):
        return target
    if not source_arm:
        raise SystemExit(f"source picture {target} is missing: run `media_eval.py sources` first, or pass --source-arm")
    cell = {"case": spec["case"], "variant": spec["variant"], "size": spec["size"], "seed": spec["seed"], "steps": None}
    print(f"[sources] making {os.path.basename(target)} with {source_arm}", flush=True)
    record = run_request(ctx, owner, cell, source_arm, rep=0, warmup=False, source_arm=None, purpose="source")
    if record["status"] != "ok":
        raise SystemExit(f"could not make source picture {name}: {record['status']} (log {record.get('log')})")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(record["output"]["path"], target)
    write_json(target + ".json", {"made_by": source_arm, "cell": record["cell"], "sha256": record["output"]["sha256"],
                                  "command": record["command"], "engine": record["engine"], "date": record["date"]})
    return target


def classify(result, parsed, output, adapter_kind):
    if result.get("exit_code") is None:
        return "runner_failed"
    memory = result.get("memory") or {}
    if memory.get("guard_trip"):
        return "guard"
    if result.get("timed_out"):
        return "timeout"
    if result["exit_code"] != 0:
        return "refused" if (adapter_kind == "tensorsharp" and result["exit_code"] == 2) else "failed"
    if not os.path.isfile(output) or os.path.getsize(output) == 0:
        return "no_output"
    return "ok" if parsed.get("complete") else "incomplete_log"


def output_info(path):
    if not os.path.isfile(path):
        return {"path": path, "exists": False}
    info = {"path": path, "exists": True, "bytes": os.path.getsize(path), "sha256": sha256_file(path)}
    size = png_size(path) if path.endswith(".png") else None
    if size:
        info.update(width=size[0], height=size[1])
    wav = os.path.splitext(path)[0] + ".wav"
    if os.path.isfile(wav):
        info["audio_sidecar"] = wav
    return info


def run_request(ctx, family, cell, arm_name, rep, warmup, source_arm, purpose="measure"):
    adapter = ctx.arm(arm_name)
    cell_id = family.cell_id(cell["case"], cell["variant"], cell["size"], cell["seed"])
    record = {"schema": 1, "machine": ctx.name, "family": family.family, "cell": cell_id, "case": cell["case"],
              "kind": family.cases[cell["case"]].get("kind"), "variant": cell["variant"], "size": cell["size"],
              "seed": cell["seed"], "arm": arm_name, "rep": rep, "warmup": warmup, "mode": "cli", "purpose": purpose,
              "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": ctx.host, "engine": ctx.identities[arm_name],
              "arm_definition": ctx.machine["arms"][arm_name], "noise_class": adapter.noise.get(family.family)}
    try:
        model_set, files, described = ctx.model_set(family.family, cell["variant"], arm_name)
    except FileNotFoundError as error:
        return dict(record, status="not_measured", reason=f"weights not local: {error}")
    record.update(model_set=model_set, models=described)
    case = concrete_case(ctx, family, cell, source_arm)
    record["request"] = {k: case.get(k) for k in ("prompt", "width", "height", "frames", "steps", "cfg", "images", "mask",
                                                  "mask_pixels", "mask_crop", "first_frame", "last_frame", "video_mode")
                         if case.get(k) is not None}
    record["references"] = [{"path": p, "sha256": sha256_file(p)} for p in
                            (case.get("images") or []) + [case[k] for k in ("first_frame", "last_frame", "mask") if case.get(k)]]
    reason = adapter.supports(case)
    if reason:
        return dict(record, status="unsupported", reason=reason)
    extension = ".mp4" if family.family == "h3-video" else ".png"
    directory = os.path.join(ctx.out, "outputs", family.family, cell_id.replace("/", "_"), arm_name)
    stem = f"r{rep}" if purpose == "measure" else purpose
    output = os.path.join(directory, stem + extension)
    for stale in (output, os.path.splitext(output)[0] + ".wav"):
        if os.path.exists(stale):
            os.remove(stale)        # never mistake an earlier run's file for this run's output
    job = ctx.base_job(directory, stem, ctx.args.timeout)
    job.update(adapter.cli_job(family.family, cell["variant"], files, case, cell["seed"], output))
    if ctx.args.cold and ctx.machine.get("evict"):
        job.update(evict=sorted(set(files.values())), evict_command=ctx.machine["evict"])
        record["cold"] = True
    result, waited = ctx.launch(job)
    log_text = ""
    if os.path.isfile(job["log"]):
        with open(job["log"], errors="replace") as f:
            log_text = f.read()
    parsed = adapter.parse(log_text, case)
    stages = parsed["stages"]
    if stages.get("steps"):
        stages["step_first"] = stages["steps"][0]
        stages["step_steady_median"] = engines.steady(stages["steps"])
    record.update(command=job["command"], env=job.get("env", {}), log=job["log"], exit_code=result.get("exit_code"),
                  wall_seconds=result.get("wall_seconds"), queue_seconds=waited - (result.get("wall_seconds") or 0),
                  load_average_before=result.get("load_average_before"), load_average_after=result.get("load_average_after"),
                  stages=stages, placement=parsed["placement"], errors=parsed["errors"],
                  memory={k: v for k, v in (result.get("memory") or {}).items() if k != "series"},
                  output=output_info(output))
    record["status"] = classify(result, parsed, output, adapter.kind)
    if record["status"] in ("refused", "failed", "guard", "timeout"):
        record["reason"] = "; ".join(parsed["errors"][:3]) or (result.get("memory") or {}).get("guard_trip") or "see the log"
    return record


def rotated(arms, rep):
    n = len(arms)
    order = arms[rep % n:] + arms[:rep % n]
    return order[::-1] if (rep // n) % 2 else order


def summary_line(record):
    stages = record.get("stages") or {}
    peaks = (record.get("memory") or {}).get("peaks") or {}
    memory = peaks.get("lifetime_max_footprint_bytes") or peaks.get("tree_rss_bytes")
    parts = [f"{record['status']:<12}", f"wall {record['wall_seconds']:.1f}s" if record.get("wall_seconds") else "wall -"]
    for key, label in (("text", "text"), ("denoise", "denoise"), ("step_steady_median", "step"), ("decode", "decode")):
        if stages.get(key) is not None:
            parts.append(f"{label} {stages[key]:.2f}s")
    if memory:
        parts.append(f"mem {memory / (1 << 30):.1f}GiB")
    if peaks.get("system_wired_bytes"):
        parts.append(f"wired {peaks['system_wired_bytes'] / (1 << 30):.1f}GiB")
    if peaks.get("tree_gpu_mib"):
        parts.append(f"vram {peaks['tree_gpu_mib']}MiB")
    if record.get("reason"):
        parts.append(str(record["reason"])[:160])
    return "  ".join(parts)


# ---------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------
def cmd_list(args):
    family = Family(args.cases)
    print(f"family {family.family}: sizes {family.spec['sizes']}, variants {family.spec['variants']}")
    for case_id, case in family.cases.items():
        print(f"  {case_id:<28} {case.get('kind', ''):<12} {case['prompt'][:90]}")
    for name, suite in family.spec["suites"].items():
        print(f"  suite {name:<14} {json.dumps(suite, ensure_ascii=False)}")
    for session in family.spec.get("sessions", []):
        print(f"  session {session['id']:<12} {len(session['requests'])} requests, {session['variant']} at {session['size']}")


def cmd_run(args):
    ctx = Context(args)
    family = Family(args.cases)
    arms = args.arms.split(",")
    for arm in arms:
        ctx.arm(arm)
    source_arm = args.source_arm or ctx.machine.get("source_arm")
    if source_arm:
        ctx.arm(source_arm)
    cells, warmup, reps = cells_of(family, args.suite, args)
    done = {(r["cell"], r["arm"], r["rep"]) for r in read_jsonl(ctx.jsonl(family.family))
            if r.get("mode") == "cli" and r.get("purpose", "measure") == "measure"
            and r.get("status") in ("ok", "refused", "unsupported", "not_measured")}
    plan = [(cell, rep, arm) for cell in cells for rep in range(warmup + reps) for arm in rotated(arms, rep)]
    print(f"{family.family} suite {args.suite}: {len(cells)} cell(s) x {len(arms)} arm(s) x ({warmup} warm-up + {reps}) = "
          f"{len(plan)} request(s) -> {ctx.jsonl(family.family)}", flush=True)
    first = True
    started = time.monotonic()
    for index, (cell, rep, arm) in enumerate(plan):
        cell_id = family.cell_id(cell["case"], cell["variant"], cell["size"], cell["seed"])
        label = f"[{index + 1}/{len(plan)}] {cell_id} {arm} r{rep}{' (warm-up)' if rep < warmup else ''}"
        if (cell_id, arm, rep) in done and not args.redo:
            print(f"{label}: already recorded", flush=True)
            continue
        if args.dry_run:
            print(label)
            continue
        if args.budget and time.monotonic() - started > args.budget:
            print(f"budget of {args.budget:.0f}s used with requests left: run the same command again to continue", flush=True)
            return 75
        if not first and args.cooldown > 0:
            time.sleep(args.cooldown)       # outside the lock: the machine cools while others may run
        first = False
        record = run_request(ctx, family, cell, arm, rep, rep < warmup, source_arm)
        record["suite"] = args.suite
        append_jsonl(ctx.jsonl(family.family), record)
        print(f"{label}: {summary_line(record)}", flush=True)
        # A request an engine cannot run is recorded once, not once per repetition.
        if record["status"] in ("unsupported", "not_measured", "refused"):
            for later in range(rep + 1, warmup + reps):
                done.add((cell_id, arm, later))
    return 0


def cmd_sources(args):
    ctx = Context(args)
    family = Family(args.cases)
    source_arm = args.source_arm or ctx.machine.get("source_arm")
    if not source_arm:
        raise SystemExit("name the arm that makes the source pictures: --source-arm, or \"source_arm\" in the machine file")
    ctx.arm(source_arm)
    for name in family.spec.get("sources", {}):
        print(f"{name}: {ensure_source(ctx, family, name, source_arm)}")
    return 0


def cmd_session(args):
    """A server session: one loaded process, the session's requests in order (model reuse, no reload)."""
    ctx = Context(args)
    family = Family(args.cases)
    sessions = {s["id"]: s for s in family.spec.get("sessions", [])}
    if args.session not in sessions:
        raise SystemExit(f"{args.cases}: no session {args.session!r} (have: {', '.join(sessions)})")
    session = sessions[args.session]
    for round_index in range(args.reps or 1):
        for arm_name in rotated(args.arms.split(","), round_index):
            adapter = ctx.arm(arm_name)
            if not hasattr(adapter, "server_job"):
                print(f"{arm_name}: no server mode in its adapter; not measured")
                continue
            model_set, files, described = ctx.model_set(family.family, session["variant"], arm_name)
            directory = os.path.join(ctx.out, "sessions", family.family, f"{session['id']}@{session['variant']}@{session['size']}",
                                     arm_name, f"round{round_index}")
            os.makedirs(directory, exist_ok=True)
            port = args.port + round_index
            server = adapter.server_job(family.family, session["variant"], files, port, directory)
            requests, cases = [], []
            for index, item in enumerate(session["requests"]):
                cell = {"case": item["case"], "variant": session["variant"], "size": session["size"], "seed": item["seed"], "steps": None}
                case = concrete_case(ctx, family, cell, args.source_arm or ctx.machine.get("source_arm"))
                output = os.path.join(directory, f"q{index}.png" if family.family != "h3-video" else f"q{index}.mp4")
                if os.path.exists(output):
                    os.remove(output)
                requests.append(adapter.server_request(server["base_url"], family.family, session["variant"], case, item["seed"], output, index))
                cases.append((cell, case, output))
            job = ctx.base_job(directory, "session", args.timeout)
            job.update(command=server["command"], env=server.get("env", {}), cwd=server.get("cwd"),
                       session={"ready_url": server["ready_url"], "base_url": server["base_url"], "requests": requests,
                                "pause_between": args.cooldown, "ready_timeout": 900})
            result, waited = ctx.launch(job)
            log_text = open(job["log"], errors="replace").read() if os.path.isfile(job["log"]) else ""
            pieces = adapter.split_requests(log_text) if hasattr(adapter, "split_requests") else []
            session_result = result.get("session") or {}
            for index, (cell, case, output) in enumerate(cases):
                reply = (session_result.get("requests") or [])[index] if index < len(session_result.get("requests") or []) else {}
                parsed = pieces[index] if index < len(pieces) else {"stages": {}, "placement": [], "errors": []}
                stages = parsed["stages"]
                if stages.get("steps"):
                    stages["step_first"] = stages["steps"][0]
                    stages["step_steady_median"] = engines.steady(stages["steps"])
                record = {"schema": 1, "machine": ctx.name, "family": family.family, "mode": "server", "session": session["id"],
                          "round": round_index, "request_index": index, "arm": arm_name, "rep": round_index,
                          "warmup": False, "cell": family.cell_id(cell["case"], cell["variant"], cell["size"], cell["seed"]),
                          "case": cell["case"], "variant": cell["variant"], "size": cell["size"], "seed": cell["seed"],
                          "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": ctx.host, "engine": ctx.identities[arm_name],
                          "arm_definition": ctx.machine["arms"][arm_name], "model_set": model_set, "models": described,
                          "command": job["command"], "env": job.get("env", {}), "log": job["log"],
                          "request": {k: case.get(k) for k in ("prompt", "width", "height", "frames", "steps", "cfg")},
                          "wall_seconds": reply.get("seconds"), "http_status": reply.get("status"),
                          "server_ready_seconds": session_result.get("ready_seconds"), "stages": stages,
                          "placement": parsed["placement"] if index == 0 else [], "errors": parsed["errors"],
                          "memory": {k: v for k, v in (result.get("memory") or {}).items() if k != "series"},
                          "load_average_before": result.get("load_average_before"), "output": output_info(output)}
                record["status"] = "ok" if (reply.get("status") == 200 and record["output"].get("exists")) else "failed"
                if record["status"] != "ok":
                    record["reason"] = reply.get("error") or json.dumps(reply.get("json"))[:300]
                append_jsonl(ctx.jsonl(family.family), record)
                print(f"[{session['id']} {arm_name} round {round_index} q{index}] {summary_line(record)}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, run=True):
        p.add_argument("--cases", required=True, help="cases/<family>.json")
        if run:
            p.add_argument("--machine", required=True, help="machines/<machine>.json (your copy of an example there): "
                           "arms, model root, job wrapper, guard")
            p.add_argument("--out", required=True, help="output directory (ignored artifacts/...)")
            p.add_argument("--timeout", type=float, default=2700, help="seconds per engine process (default 2700)")
            p.add_argument("--cooldown", type=float, default=10, help="seconds between engine processes, outside the lock")
            p.add_argument("--source-arm", help="the arm that makes edit/keyframe source pictures when they are missing")
            p.add_argument("--no-hash", action="store_true", help="do not SHA-256 the model files (smoke runs only)")
            p.add_argument("--cold", action="store_true", help="evict the model files from the page cache before each process "
                                                              "(needs \"evict\" in the machine file)")
            p.add_argument("--no-wrap", action="store_true", help="do not put each engine process in the machine's job wrapper: "
                           "for running this whole command inside ONE ticket of that wrapper (a busy lock queue)")
            p.add_argument("--budget", type=float, default=0, help="with --no-wrap: stop before the next request once this many "
                           "seconds have passed and exit 75; the same command continues in the next ticket")

    p = sub.add_parser("list", help="show a cases file's cases, suites and sessions")
    common(p, run=False)
    p.set_defaults(func=cmd_list)

    for name in ("run", "plan"):
        p = sub.add_parser(name, help="run a suite" if name == "run" else "print what `run` would do")
        common(p)
        p.add_argument("--suite", required=True)
        p.add_argument("--arms", required=True, help="comma-separated arm names from the machine file")
        p.add_argument("--case", action="append", help="only these cases (glob); repeatable; overrides the suite's list")
        p.add_argument("--variant", action="append")
        p.add_argument("--seed", action="append", type=int)
        p.add_argument("--size", help="a size name of the cases file; overrides the suite's")
        p.add_argument("--steps", type=int, help="override the step count (not for distilled checkpoints)")
        p.add_argument("--warmup", type=int)
        p.add_argument("--reps", type=int)
        p.add_argument("--redo", action="store_true", help="run cells again that already have a record")
        p.set_defaults(func=cmd_run, dry_run=(name == "plan"))

    p = sub.add_parser("sources", help="make the source pictures of the edit and keyframe cases")
    common(p)
    p.set_defaults(func=cmd_sources)

    p = sub.add_parser("session", help="run a server session (several requests in one loaded process)")
    common(p)
    p.add_argument("--session", required=True)
    p.add_argument("--arms", required=True)
    p.add_argument("--reps", type=int, default=1, help="how many times to run the whole session (each in a new process)")
    p.add_argument("--port", type=int, default=18480)
    p.set_defaults(func=cmd_session)

    args = parser.parse_args()
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
