#!/usr/bin/env python3
"""Engine evaluation driver: launches one inference engine on one model and runs the suites against it over HTTP.

  python3 eng/engine-eval/run.py --machine mac --engine tensorsharp --model gemma-4-e4b --quick \\
      --out artifacts/engine-eval/mac-gemma4-quick.jsonl
  python3 eng/engine-eval/run.py --machine mac --engine llamacpp --model gemma-4-e4b --full --suites speed,longctx \\
      --out artifacts/engine-eval/mac-gemma4.jsonl
  python3 eng/engine-eval/summarize.py artifacts/engine-eval/*.jsonl > report.md

One invocation = one (machine, engine, variant, backend, model, profile). Rows are appended to --out (one file per
machine and model family is the convention); a rerun skips the cells that file already holds. See README.md for the
suites, the metric definitions, the spec files and how to add an engine.

Exit code: 0 every selected cell measured or skipped with a reason, 1 some cell failed, 2 usage or spec error,
3 the engine did not start, 124 --time-limit reached (rerun to continue), 130 interrupted.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from evalcore import engines, machine, profiles, records  # noqa: E402
from evalcore.client import ChatClient, merge  # noqa: E402
import suites  # noqa: E402


def find_spec(kind: str, name: str) -> str:
    if os.path.isfile(name):
        return name
    path = os.path.join(HERE, "specs", kind, name + ".json")
    if not os.path.isfile(path):
        have = sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "specs", kind)) if f.endswith(".json"))
        copy = f"; copy a .example.json of specs/{kind} to {name}.json and set its paths" if kind == "machines" else ""
        raise engines.SpecError(f"no {kind} spec '{name}' (have: {', '.join(have)}; or pass a path{copy})")
    return path


def repo_file(relative: str) -> str | None:
    """A file of the TensorSharp repository this harness reuses: in the checkout, or in the copy synced beside the
    harness on a machine without the checkout (_repo/)."""
    for root in (os.path.dirname(os.path.dirname(HERE)), os.path.join(HERE, "_repo")):
        path = os.path.join(root, relative)
        if os.path.isfile(path):
            return path
    return None


class TimeLimit(KeyboardInterrupt):
    """--time-limit ran out (a KeyboardInterrupt, so no suite swallows it)."""


class Context:
    """What a suite gets: the client, the recorder, the profile and the specs."""

    def __init__(self, args, rec, profile, model, engine, mach, server, client, run_dir, sampler, files):
        self.args, self.rec, self.profile, self.model, self.engine, self.machine = args, rec, profile, model, engine, mach
        self.server, self.client, self.run_dir, self.sampler, self.files = server, client, run_dir, sampler, files
        self.serving = rec.identity.get("serving") or {}     # slots, context per request, KV pool, the engine's flags
        self.scenarios = [s for s in (args.scenarios or "").split(",") if s]
        self.repo_file = repo_file
        self.ctx_tokens = min(int(model.get("ctx", 8192)), int(profile["ctx_cap"]))

    def p(self, key, default=None):
        return self.profile.get(key, default)

    def want(self, scenario: str) -> bool:
        return not self.scenarios or scenario in self.scenarios

    def capable(self, feature: str) -> bool:
        """Both the model and the engine declare the feature (tools, vision, audio, video, json_schema, logprobs)."""
        model_side = self.model.get("capabilities", {}).get(feature, feature in ("json_schema", "logprobs"))
        return bool(model_side) and bool(self.engine.get("capabilities", {}).get(feature))

    def chars_for(self, tokens: int, lang: str = "en") -> int:
        ratio = {**profiles.DEFAULT_CHARS_PER_TOKEN, **self.model.get("chars_per_token", {})}[lang]
        return int(tokens * ratio)

    def fits(self, prompt_tokens: int, reply_tokens: int = 0) -> bool:
        return prompt_tokens + reply_tokens + int(self.p("context_reserve_tokens", 1024)) <= self.ctx_tokens

    def cold_paths(self):
        return [f["path"] for f in self.files]

    def restart(self, cold: bool = False) -> dict:
        """Stops and starts the engine (for load-time cells). Returns the readiness record with first_reply_s."""
        if self.server is None:
            raise RuntimeError("the server is external (--url): it cannot be restarted")
        self.server.stop()
        ready = self.server.start(cold_paths=self.cold_paths() if cold else None)
        if ready["ok"]:
            self.client.url = self.server.url
            self.client.port = int(self.server.url.rsplit(":", 1)[1])
            first = first_reply(self.client)
            ready["first_reply_s"] = (first.t_end - ready["started"]) if first.ok else None
            ready["first_reply_error"] = first.error
            if self.sampler is not None:
                self.sampler.pid = self.server.pid
        return ready


def first_reply(client: ChatClient):
    return client.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=8, timeout=1800)


def expand_path(value: str) -> str:
    return os.path.expandvars(os.path.expanduser(value))


def resolve_files(model: dict, mach: dict, hash_cache: str, want_hash: bool) -> tuple:
    """(variables for the model's files, [{name, path, bytes, sha256, sha256_source}])."""
    files = dict(model.get("files", {}))
    declared = dict(model.get("sha256", {}))
    roots = [expand_path(r) for r in mach.get("models_root", [])]
    variables, listed = {}, []
    for name, relative in files.items():
        if not relative:
            continue
        candidates = [expand_path(relative)] if os.path.isabs(expand_path(relative)) else [
            os.path.join(root, relative) for root in roots]
        path = next((c for c in candidates if os.path.exists(c)), None)
        if path is None:
            raise engines.WeightsNotLocal(
                f"weights not local: {name}={relative} not found under {roots or 'models_root (unset)'}")
        variables[name] = path
        if os.path.isfile(path):
            entry = {"name": name, "path": path, "bytes": os.path.getsize(path)}
            if declared.get(name):
                entry.update(sha256=declared[name], sha256_source="declared")
            elif want_hash:
                entry.update(sha256=machine.sha256_file(path, hash_cache), sha256_source="computed")
            else:
                entry.update(sha256=None, sha256_source="not computed (--no-hash)")
            listed.append(entry)
    return variables, listed


def resolve_arm(machine_arg, engine_arg, model_arg, variant, backend_arg, profile, var_items, out_dir, want_hash,
                port=None, overrides=(), selected=None) -> dict:
    """Loads the three specs of an arm and resolves its variables and files (raises SpecError on a spec problem;
    missing weights are returned as `not_local`, a reason, since they are a result to record).

    `profile` is completed in place: the model spec's own "profile" block (a model or a machine may need other sizes
    than the profile's defaults), then `overrides` (--set), then the launch knobs of a suite that runs by itself
    (`selected` holds one suite whose module has LAUNCH)."""
    not_local = None
    mach = engines.load_json(find_spec("machines", machine_arg))
    # --engine names an entry of the machine file's "engines" (which may point at a spec with "spec": NAME, so one
    # machine can hold two builds of an engine under two names), else a spec.
    engine_name = engine_arg if not os.path.isfile(engine_arg) else None
    alias = mach.get("engines", {}).get(engine_arg, {})
    engine = engines.load_json(find_spec("engines", alias.get("spec", engine_arg)))
    engine_name = engine_name or engine["engine"]
    model = engines.load_json(find_spec("models", model_arg))
    # A machine's block of the model spec overrides the spec (files, hashes, ctx, engine args, variants).
    model = merge({k: v for k, v in model.items() if k != "machines"},
                  model.get("machines", {}).get(mach["machine"], {}))
    block = model.get("engines", {}).get(engine_name) or model.get("engines", {}).get(engine["engine"])
    if block is None:
        raise engines.SpecError(f"model spec {model['model']} has no block for engine {engine_name}")
    profile.update(model.get("profile") or {})
    profiles.apply(profile, overrides)
    if selected and len(selected) == 1:
        for knob, key in getattr(suites.load(selected[0]), "LAUNCH", {}).items():
            if profile.get(key) is not None:
                profile[knob] = profile[key]
    variants = {k: v for k, v in block.get("variants", {"plain": []}).items() if v is not None}
    if variant not in variants:
        raise engines.SpecError(f"variant '{variant}' not in {sorted(variants)} for {engine_name} on {model['model']}")
    backend = (backend_arg or mach.get("backend", {}).get(engine_name)
               or mach.get("backend", {}).get(engine["engine"]) or "default")
    try:
        file_vars, files = resolve_files(model, mach, os.path.join(out_dir, ".sha256-cache.json"), want_hash)
    except engines.WeightsNotLocal as e:
        not_local, file_vars, files = str(e), {}, []
    ctx_tokens = min(int(model.get("ctx", 8192)), int(profile["ctx_cap"]))
    variables = {**engine.get("vars", {}), **mach.get("vars", {}), **alias.get("vars", {}),
                 **model.get("vars", {}), **file_vars, **block.get("vars", {}),
                 "ctx": ctx_tokens, "parallel": int(profile["parallel"]), "backend": backend, "variant": variant,
                 "models_roots": [expand_path(r) for r in mach.get("models_root", [])],
                 "ctx_total": ctx_tokens * (int(profile["parallel"]) if engine.get("ctx_is_per_slot") else 1)}
    if port:
        variables["port"] = port
    for item in var_items:
        name, _, value = item.partition("=")
        variables[name] = value
    variables = {k: expand_path(v) if isinstance(v, str) and v[:1] in "~$" else v for k, v in variables.items()}
    # A KV pool sized in tokens (a spec variable, --var, or the profile of a suite with its own launch): engine specs
    # turn it into their own flags only when it is set, so every other launch stays as it was.
    kv_tokens = variables.get("kv_tokens") or profile.get("kv_tokens")
    if kv_tokens:
        variables["kv_tokens"] = int(kv_tokens)
        variables["kv_blocks"] = -(-int(kv_tokens) // int(variables.get("kv_block_tokens") or 256))
    extra_args = list(block.get("args", [])) + list(variants[variant])
    if block.get("env"):
        engine = merge(engine, {"launch": {"env": block["env"]}})
    if block.get("request"):      # a model whose template spells a switch differently (e.g. thinking off)
        engine = merge(engine, {"request": block["request"]})
    return {"mach": mach, "engine": engine, "engine_name": engine_name, "model": model, "block": block,
            "backend": backend, "variables": variables, "files": files, "not_local": not_local,
            "ctx_tokens": ctx_tokens, "extra_args": extra_args}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True, help="specs/machines/<name>.json (copy an example there) or a path")
    ap.add_argument("--engine", required=True, help="specs/engines/<name>.json or a path")
    ap.add_argument("--model", required=True, help="specs/models/<name>.json or a path")
    ap.add_argument("--variant", default="plain", help="a variant of the model spec's engine block (plain, spec, ...)")
    ap.add_argument("--backend", help="overrides the machine file's backend for this engine")
    ap.add_argument("--profile", choices=sorted(profiles.PROFILES), default=None)
    ap.add_argument("--quick", action="store_const", const="quick", dest="profile")
    ap.add_argument("--full", action="store_const", const="full", dest="profile")
    ap.add_argument("--suites", default="all", help=f"comma list of {','.join(suites.KNOWN)} (default: all = "
                    f"{','.join(suites.ORDER)}; {','.join(suites.EXTRA)} is run by itself: it has its own launch)")
    ap.add_argument("--scenarios", default="", help="comma list: only these scenarios of the selected suites")
    ap.add_argument("--out", required=True, help="results JSONL (appended)")
    ap.add_argument("--run-dir", help="logs and scratch of this run (default: <out without .jsonl>.runs/<stamp>-<engine>-<variant>)")
    ap.add_argument("--media-dir", help="generated media (default: <harness>/media, else <out dir>/media)")
    ap.add_argument("--url", help="measure a server that is already running (no launch, no load-time cells)")
    ap.add_argument("--port", type=int, help="port for the launched server (default: a free one)")
    ap.add_argument("--var", action="append", default=[], metavar="NAME=VALUE", help="template variable for the specs")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="profile override")
    ap.add_argument("--force", action="store_true", help="measure cells again even if --out holds them")
    ap.add_argument("--retry-failed", action="store_true", help="measure cells again that an earlier run recorded as failed")
    ap.add_argument("--no-hash", action="store_true", help="do not compute SHA-256 of model files without a declared hash")
    ap.add_argument("--time-limit", type=float, default=0, metavar="SECONDS",
                    help="stop cleanly after this long (exit 124); finished cells are kept and a rerun continues")
    ap.add_argument("--dry-run", action="store_true", help="print the launch command and exit")
    args = ap.parse_args()

    profile_name = args.profile or "quick"
    selected = suites.ORDER if args.suites == "all" else [s for s in args.suites.split(",") if s]
    unknown = [s for s in selected if s not in suites.KNOWN]
    if unknown:
        print(f"error: unknown suite(s) {unknown}; have {suites.KNOWN}", file=sys.stderr)
        return 2
    try:
        profile = profiles.build(profile_name)
        arm = resolve_arm(args.machine, args.engine, args.model, args.variant, args.backend, profile, args.var,
                          os.path.dirname(os.path.abspath(args.out)), not (args.no_hash or args.dry_run), args.port,
                          overrides=args.set, selected=selected)
    except (engines.SpecError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    mach, engine, engine_name, model, backend = arm["mach"], arm["engine"], arm["engine_name"], arm["model"], arm["backend"]
    variables, files, not_local, ctx_tokens, extra_args = (arm["variables"], arm["files"], arm["not_local"],
                                                           arm["ctx_tokens"], arm["extra_args"])

    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    run_dir = args.run_dir or os.path.join(
        os.path.splitext(os.path.abspath(args.out))[0] + ".runs", f"{stamp}-{engine_name}-{args.variant}-{profile_name}")
    serving = engines.serving_record(engine, variables, extra_args)
    if args.url:
        serving = {"slots": variables.get("parallel"), "ctx": ctx_tokens, "kv_tokens": variables.get("kv_tokens"),
                   "launched": False}     # an external server: these are the profile's values, not the server's own

    server = None if args.url else engines.Server(engine, variables, run_dir, extra_args)
    if args.dry_run:
        probe = engines.Server(engine, {**variables, "port": args.port or 0}, run_dir, extra_args)
        launch = engine["launch"]
        v = {**probe.variables, "run_dir": run_dir, "launch": 1}
        print("cwd:", engines.expand(launch.get("cwd", "."), v))
        print("env:", engines.expand_env(launch.get("env", {}), v))
        command = engines.expand(launch["cmd"], v) + engines.expand(extra_args, v)
        print("cmd:", " ".join(command))
        if not_local:
            print("REFUSED:", not_local)
        try:
            print("preflight:", engines.preflight(engine, command, engines.expand(launch["cwd"], v) if launch.get("cwd")
                                                  else None, v) or "nothing to check (no preset on the command line)")
        except engines.SpecError as e:
            print("REFUSED:", e)
        print("suites:", ",".join(selected), "profile:", profile_name, "ctx:", ctx_tokens)
        print("serving:", serving)
        return 0

    os.makedirs(run_dir, exist_ok=True)
    version = engines.version(engine, variables) if not not_local else {"version": None, "detail": {}}
    main_file = next((f for f in files if f["name"] == "model_file"), files[0] if files else {})
    identity = {"machine": mach["machine"], "engine": engine_name, "engine_version": version["version"],
                "variant": args.variant, "backend": backend, "model": model["model"],
                "model_sha256": main_file.get("sha256"), "profile": profile_name, "run_id": f"{stamp}-{os.getpid()}",
                "serving": serving}
    rec = records.Recorder(args.out, identity, force=args.force, retry_failed=args.retry_failed)
    print(f"== {identity['machine']} {engine_name}/{args.variant} {backend} {model['model']} profile={profile_name} "
          f"version={version['version']} out={args.out}", flush=True)

    def on_term(signum, frame):
        raise KeyboardInterrupt

    def on_limit(signum, frame):
        raise TimeLimit
    signal.signal(signal.SIGTERM, on_term)
    if args.time_limit > 0:
        signal.signal(signal.SIGALRM, on_limit)
        signal.setitimer(signal.ITIMER_REAL, args.time_limit)

    sampler = None
    failed_before = rec.counts["failed"]
    if not_local:
        # Never start an engine whose weights are not on this machine: it may download them.
        rec.write("run", error=not_local, machine_info=machine.info())
        rec.fail("run", "launch", "weights", not_local)
        rec.close()
        print(f"error: {not_local}", file=sys.stderr)
        return 3
    try:
        ready = {}
        if server is not None:
            ready = server.start()
            if not ready["ok"]:
                rec.write("run", error=ready.get("error"), command=server.command, env=server.env_overrides,
                          version_detail=version["detail"], files=files, machine_info=machine.info())
                rec.fail("run", "launch", "weights" if ready.get("not_local") else "start",
                         ready.get("error", "the engine did not start"))
                print(f"error: {ready.get('error')}", file=sys.stderr)
                return 3
            url = server.url
        else:
            url = args.url
        client = ChatClient(url, model=engine.get("request_model") or None, request_spec=engine.get("request", {}),
                            timeout=float(profile["request_timeout_s"]))
        first = first_reply(client)
        if not first.ok:
            rec.write("run", error=first.error, command=server.command if server else None, files=files,
                      version_detail=version["detail"], machine_info=machine.info())
            rec.fail("run", "launch", "first_reply", first.error)
            print(f"error: the first request failed: {first.error}", file=sys.stderr)
            return 3
        if server is not None:
            ready["first_reply_s"] = first.t_end - ready["started"]
            sampler = machine.MemorySampler(server.pid, os.path.join(run_dir, "memory.tsv"),
                                            float(profile["memory_interval_s"]))
            sampler.start()
        rec.write("run", command=server.command if server else None, env=server.env_overrides if server else None,
                  url=None if server else url, served_model=client.model, version_detail=version["detail"], files=files,
                  machine_info=machine.info(), profile_settings=profile, ctx_tokens=ctx_tokens, run_dir=run_dir,
                  ready={k: v for k, v in ready.items() if k != "started"},
                  engine_lines=server.log_matches("log_lines") if server else None,
                  first_reply={"text": first.text, "prompt_tokens": first.prompt_tokens})
        context = Context(args, rec, profile, model, engine, mach, server, client, run_dir, sampler, files)
        context.initial_ready = ready
        for name in selected:
            print(f"-- suite {name}", flush=True)
            if sampler is not None:
                sampler.tag = name
            started = time.time()
            try:
                suites.load(name).run(context)
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - one suite's bug must not lose the others' results
                rec.fail(name, "_suite", "_error", f"{type(e).__name__}: {e}",
                         traceback=traceback.format_exc()[-2000:])
            if sampler is not None:
                sampler.sample()
                peaks = sampler.peaks(name)
                for field in machine.MemorySampler.FIELDS:
                    if peaks[field] is not None:
                        rec.metric("memory", name, "peak", field, [peaks[field]], unit="MiB", better="lower",
                                   samples=peaks["samples"])
            print(f"-- suite {name} took {time.time() - started:.0f} s", flush=True)
            if server is not None and not server.alive():
                rec.note(f"the engine process died during suite {name}: {server.tail(8)}", suite=name)
                again = context.restart()
                if not again["ok"]:
                    rec.fail("run", "launch", f"restart-after-{name}", again.get("error", "restart failed"))
                    return 3
        if server is not None:
            for line in server.log_matches("log_warnings"):
                rec.note("engine log warning: " + line, warning=True)
            rec.write("run_end", engine_lines=server.log_matches("log_lines"), counts=rec.counts,
                      load_average=machine.load_average())
    except TimeLimit:
        print(f"time limit of {args.time_limit:.0f} s reached: stopped; rerun the same command to continue", file=sys.stderr)
        return 124
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if sampler is not None:
            sampler.stop()
        if server is not None:
            server.stop()
        rec.close()
    print(f"== done: {rec.counts}", flush=True)
    return 1 if rec.counts["failed"] > failed_before else 0


if __name__ == "__main__":
    sys.exit(main())
