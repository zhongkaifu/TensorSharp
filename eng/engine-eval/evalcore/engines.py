"""Engine launch specs: start one inference server, wait until it answers, capture what it says about itself, stop it.

An engine is a JSON file in specs/engines/ (see README.md, "Adding an engine"). Nothing here knows any engine by name:
the spec gives the command line, the environment, the readiness probe, how to read the version, which log lines describe
placement and memory, which log lines are warnings that spoil a comparison, and how the engine spells the per-request
switches (thinking off, prompt cache off).

Template variables ({name} in any string of the spec) come from, lowest to highest priority: the machine file's "vars",
the model spec's "vars" and "files", the model spec's per-engine "vars", built-ins (port, ctx, parallel, backend, run_dir,
variant) and --var on the command line. A list item {"if": "name", "args": [...]} is kept only when variable `name` is set
and not empty; {"unless": "name", "args": [...]} only when it is not.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import time

from . import machine


class SpecError(Exception):
    pass


class WeightsNotLocal(SpecError):
    """A file the launch needs is not on this machine. The engine is never started (it might download it)."""


def strip_jsonc(text: str) -> str:
    """Removes // and /* */ comments and trailing commas outside strings (the repo's config files allow them)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
        elif text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
        else:
            out.append(c)
            i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def load_json(path: str) -> dict:
    """JSON with comments and trailing commas allowed (as in the repo's config files)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(strip_jsonc(text))
    except ValueError as e:
        raise SpecError(f"{path}: {e}") from e


def _preset_expand(value: str, variables: dict, env: dict, depth: int = 0) -> str:
    """${name} and ${name:-fallback} as TensorSharp's config files resolve them (config/README.md, "Variables")."""
    if depth > 16:
        raise SpecError(f"preset variables nest too deep near {value!r}")

    def sub(match):
        name, has_fallback, fallback = match.group(1), match.group(2), match.group(3)
        if name in variables:
            return _preset_expand(str(variables[name]), variables, env, depth + 1)
        if env.get(name):
            return env[name]
        if has_fallback:
            return _preset_expand(fallback, variables, env, depth + 1)
        raise SpecError(f"preset variable ${{{name}}} is defined nowhere")
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}", sub, value)


def preset_download_entries(preset_path: str, env: dict, overridden=(), extra_variables=None) -> list:
    """[(option, absolute path)] for every file a TensorSharp --config preset would DOWNLOAD when it is missing:
    each object with a "path" and "urls" (or "url"), and the shards under its "files". Options the command line sets
    itself (`overridden`, e.g. {"model", "mmproj"}) are left out, as the host skips their entries."""
    preset = load_json(preset_path)
    variables = {**(preset.get("variables") or {}), **(extra_variables or {})}
    base = os.path.dirname(os.path.abspath(preset_path))
    found = []

    def take(option, entry):
        if isinstance(entry, dict) and "path" in entry and ("urls" in entry or "url" in entry):
            path = os.path.expanduser(_preset_expand(str(entry["path"]), variables, env))
            found.append((option, os.path.normpath(path if os.path.isabs(path) else os.path.join(base, path))))
            for shard in entry.get("files") or []:
                take(option, shard)
        elif isinstance(entry, list):
            for item in entry:
                take(option, item)

    for key, value in preset.items():
        option = key.lstrip("-")
        if option in ("variables", "environment") or option in overridden:
            continue
        take(option, value)
    return found


def preflight(spec: dict, command: list, cwd: str | None, variables: dict) -> dict:
    """Checks, before anything is started, that a launch cannot download weights. Returns environment to add.

    For a spec with "preflight": {"kind": "tensorsharp-preset", "preset_arg": "--config", "models_env": NAME}: every
    preset on the command line is read, NAME is set to the first of the machine's model roots (absolute, resolved with
    the real home) under which all of the preset's download entries exist, and WeightsNotLocal is raised when there is
    no such root. The host has no switch that forbids downloading, and a preset fetches what it does not find.
    """
    rules = spec.get("preflight") or {}
    if rules.get("kind") != "tensorsharp-preset":
        return {}
    flag, models_env = rules.get("preset_arg", "--config"), rules.get("models_env", "TENSORSHARP_MODELS")
    presets = [command[i + 1] for i, arg in enumerate(command[:-1]) if arg == flag]
    if not presets:
        return {}
    overridden = {arg[2:] for arg in command if arg.startswith("--")}
    roots = [r for r in variables.get("models_roots", []) if os.path.isabs(r)]
    if not roots:
        raise WeightsNotLocal(f"weights not local: no absolute models_root in the machine file, and {flag} would "
                              f"download into a path relative to the preset")
    extra = {"appBaseDirectory": os.path.join(cwd or ".", "TensorSharp.Server.Host", "bin")}
    report = []
    for root in roots:
        env = {**os.environ, models_env: root}
        missing = []
        for preset in presets:
            path = preset if os.path.isabs(preset) else os.path.join(cwd or ".", preset)
            if not os.path.isfile(path):
                raise SpecError(f"preset {path} not found")
            missing += [f"{option}={p}" for option, p in preset_download_entries(path, env, overridden, extra)
                        if not os.path.exists(p)]
        if not missing:
            return {models_env: root}
        report.append(f"under {root}: {', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''}")
    raise WeightsNotLocal("weights not local (the preset would download them; the engine was not started): "
                          + "; ".join(report))


def expand(value, variables: dict):
    """Substitutes {name} in strings; expands conditional list items."""
    if isinstance(value, str):
        def sub(match):
            name = match.group(1)
            if name not in variables or variables[name] in (None, ""):
                raise SpecError(f"variable {{{name}}} is not set (machine file, model spec or --var {name}=...)")
            return str(variables[name])
        return re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", sub, value)
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict) and ("if" in item or "unless" in item):
                if _wanted(item, variables):
                    out.extend(expand(item.get("args", []), variables))
            else:
                out.append(expand(item, variables))
        return out
    if isinstance(value, dict):
        return {k: expand(v, variables) for k, v in value.items()}
    return value


def _names(value) -> list:
    return [] if value is None else [value] if isinstance(value, str) else list(value)


def _wanted(item: dict, variables: dict) -> bool:
    return (all(variables.get(n) not in (None, "", False) for n in _names(item.get("if")))
            and all(variables.get(n) in (None, "", False) for n in _names(item.get("unless"))))


def expand_env(env: dict, variables: dict) -> dict:
    """The launch environment. A value {"if": NAME, "value": TEXT} (or "unless") is set only when the variable is."""
    out = {}
    for name, value in (env or {}).items():
        if isinstance(value, dict) and ("if" in value or "unless" in value):
            if _wanted(value, variables):
                out[name] = expand(value.get("value", ""), variables)
        else:
            out[name] = expand(value, variables)
    return out


def serving_record(spec: dict, variables: dict, extra_args=None) -> dict:
    """How this launch serves concurrent requests, for every row of the run: the slots, the context one request may
    use, the KV pool in tokens (None = the engine's own default), and the effective values of the engine's own flags
    and environment variables that give them (the spec's "serving": {"args": [flags], "env": [names]})."""
    launch = spec.get("launch", {})
    v = {"port": 0, "run_dir": "RUN_DIR", "launch": 1, **{k: x for k, x in variables.items() if x not in (None, "")}}
    v["port"] = v["port"] or 0
    record = {"slots": variables.get("parallel"), "ctx": variables.get("ctx"), "kv_tokens": variables.get("kv_tokens") or None}
    try:
        command = expand(launch.get("cmd", []), v) + expand(list(extra_args or []), v)
        env = expand_env(launch.get("env", {}), v)
    except SpecError as e:
        record["error"] = str(e)
        return record
    names = spec.get("serving") or {}
    args = {}
    for flag in names.get("args", []):
        if flag in command:
            following = command[command.index(flag) + 1] if command.index(flag) + 1 < len(command) else None
            args[flag] = True if following is None or (following.startswith("-") and not following[1:2].isdigit()) else following
    record["args"] = args
    record["env"] = {name: env[name] for name in names.get("env", []) if name in env}
    return record


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex((host, port)) == 0


class Server:
    """One launched engine process (its own session, so stopping it never touches anything else)."""

    def __init__(self, spec: dict, variables: dict, run_dir: str, extra_args=None, echo=print):
        self.spec, self.variables, self.run_dir, self.echo = spec, dict(variables), run_dir, echo
        self.extra_args = list(extra_args or [])
        self.process = None
        self.log_path = None
        self.launches = 0
        self.url = None
        self.command = None
        self.env_overrides = {}
        self.ready = {}

    # -- start / stop -----------------------------------------------------------------------------------------------
    def start(self, cold_paths=None) -> dict:
        """Starts the server and waits for it. Returns the readiness record (also kept in self.ready).

        cold_paths: files whose page cache is dropped first (a cold start); None for a start as the cache is.
        """
        launch = self.spec["launch"]
        self.launches += 1
        port = self.variables.get("port") or free_port()
        variables = {**self.variables, "port": port, "run_dir": self.run_dir, "launch": self.launches}
        self._launch_variables = variables
        for directory in launch.get("mkdirs", []):
            os.makedirs(expand(directory, variables), exist_ok=True)
        self.command = expand(launch["cmd"], variables) + expand(self.extra_args, variables)
        self.env_overrides = expand_env(launch.get("env", {}), variables)
        cwd = expand(launch["cwd"], variables) if launch.get("cwd") else None
        try:
            self.env_overrides.update(preflight(self.spec, self.command, cwd, variables))
        except SpecError as e:
            self.ready = {"launch": self.launches, "ok": False, "error": str(e), "ready_s": None, "started": None,
                          "not_local": isinstance(e, WeightsNotLocal)}
            return self.ready
        env = {**os.environ, **self.env_overrides}
        for name in launch.get("unset_env", []):
            env.pop(name, None)
        self.url = f"http://127.0.0.1:{port}"
        self.log_path = os.path.join(self.run_dir, f"server-{self.launches}.log")
        evicted = machine.evict(cold_paths) if cold_paths else None
        if port_open(port):
            raise RuntimeError(f"port {port} is already in use; stop that process or pass another --port")
        self.echo(f"  launch: {' '.join(self.command)}")
        log = open(self.log_path, "wb")
        started = time.perf_counter()
        self.process = subprocess.Popen(self.command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
        log.close()
        probe = self.spec.get("ready", {})
        deadline = started + float(probe.get("timeout_s", 1800))
        path, ok, aborted = probe.get("path", "/v1/models"), False, None
        abort = [re.compile(p) for p in self.spec.get("abort_patterns", [])]
        polls = 0
        while time.perf_counter() < deadline:
            if self.process.poll() is not None:
                break
            if self._probe(port, path):
                ok = True
                break
            polls += 1
            if abort and polls % 4 == 0:   # about once a second: a launch must never download a model
                aborted = next((line.strip()[:300] for line in self.log_text().splitlines()
                                if any(p.search(line) for p in abort)), None)
                if aborted:
                    break
            time.sleep(0.25)
        ready_s = time.perf_counter() - started
        self.ready = {"launch": self.launches, "ready_s": ready_s if ok else None, "cold": bool(cold_paths),
                      "evicted": evicted, "exit_code": self.process.poll(), "started": started, "ok": ok}
        if not ok:
            code = self.process.poll()
            if aborted:
                self.ready["error"] = f"launch aborted, the engine log shows a download or a refusal: {aborted}"
                self.ready["not_local"] = True
            else:
                reason = f"exited with code {code}" if code is not None else f"not ready after {ready_s:.0f} s"
                self.ready["error"] = f"{reason}; last log lines: {self.tail(12)}"
            self.stop()
        return self.ready

    @staticmethod
    def _probe(port: int, path: str) -> bool:
        import http.client
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
            conn.request("GET", path)
            response = conn.getresponse()
            response.read()
            conn.close()
            return response.status == 200
        except (OSError, http.client.HTTPException):
            return False

    def stop(self):
        if self.process is None:
            return
        grace = float(self.spec.get("stop", {}).get("grace_s", 30))
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                self.process.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                self.process.wait(timeout=30)
        self.process = None
        port = int(self.url.rsplit(":", 1)[1])
        for _ in range(60):
            if not port_open(port):
                break
            time.sleep(0.5)
        self.cleanup()

    def cleanup(self) -> list:
        """Removes the scratch directories of the launch that has just stopped (the spec's launch "cleanup": state the
        engine wrote for itself and that is no evidence, e.g. prompt checkpoints of hundreds of megabytes each).
        Only directories inside this run's own directory are ever removed. Returns what was removed."""
        removed = []
        root = os.path.realpath(self.run_dir) + os.sep
        for item in self.spec.get("launch", {}).get("cleanup", []):
            try:
                path = os.path.realpath(expand(item, getattr(self, "_launch_variables", self.variables)))
            except SpecError:
                continue
            if path.startswith(root) and os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
                removed.append(path)
        return removed

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @property
    def pid(self):
        return self.process.pid if self.process else None

    # -- what the engine says about itself ---------------------------------------------------------------------------
    def log_text(self) -> str:
        if not self.log_path or not os.path.exists(self.log_path):
            return ""
        with open(self.log_path, "rb") as f:
            return f.read().decode("utf-8", "replace")

    def tail(self, lines: int = 12) -> str:
        return " | ".join(self.log_text().splitlines()[-lines:])[-1500:]

    def log_matches(self, key: str, limit: int = 60) -> list:
        """Log lines that match any regex of spec[key] ("log_lines": placement and memory; "log_warnings")."""
        patterns = [re.compile(p) for p in self.spec.get(key, [])]
        found = []
        if patterns:
            for line in self.log_text().splitlines():
                clean = re.sub(r"\x1b\[[0-9;]*m", "", line).strip()
                if any(p.search(clean) for p in patterns) and clean not in found:
                    found.append(clean[:400])
                    if len(found) >= limit:
                        break
        return found


def version(spec: dict, variables: dict) -> dict:
    """The engine's version as its spec says to read it: {"version": text, "detail": {...}}."""
    out = {"version": None, "detail": {}}
    for name, probe in (spec.get("version") or {}).items():
        try:
            cmd = expand(probe["cmd"], variables)
            cwd = expand(probe["cwd"], variables) if probe.get("cwd") else None
            done = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60)
            text = (done.stdout + done.stderr).strip()
            if probe.get("regex"):
                m = re.search(probe["regex"], text)
                text = m.group(1) if m else None
            else:
                text = text.splitlines()[0] if text else None
        except (OSError, subprocess.SubprocessError, SpecError, KeyError) as e:
            text = None
            out["detail"][name + "_error"] = str(e)[:200]
        if not text and probe.get("fallback_var"):
            text = variables.get(probe["fallback_var"])   # e.g. a tree copied without its .git
        out["detail"][name] = text
    order = (spec.get("version_order") or list((spec.get("version") or {}).keys()))
    parts = [str(out["detail"][n]) for n in order if out["detail"].get(n)]
    out["version"] = " ".join(parts) if parts else None
    return out
