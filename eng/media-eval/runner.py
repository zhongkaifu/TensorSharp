#!/usr/bin/env python3
"""Runs ONE engine process (or one server session) for media_eval.py and measures it.

media_eval.py starts this script through the machine's job wrapper (the Mac's heavy-job lock, a VM's GPU FIFO), so
everything timed here happens while the wrapper's lock is held and no queueing time enters a measurement:

    <wrap...> python3 runner.py <job.json>

The job file names the command, its environment, the log file and the result file. This script
- starts the command in its own process group, with stdout and stderr appended to the log;
- samples memory every `sample_seconds` (default 2): the process tree's resident size, on macOS the process's physical
  footprint and the system's wired memory, on Linux each GPU's used memory and the tree's own GPU memory (nvidia-smi);
- stops the whole process group when a guard trips: macOS system wired memory above `guard.wired_gb`, the timeout;
- with `timestamps`, prefixes every output line with the seconds since the process started (for engines that print
  progress but no stage times);
- for a server session (`session`), waits for the server, sends the session's requests in order, times each one and
  saves each response's output, then stops the server;
- writes one JSON result (wall time, exit code, samples' peaks, guard trips, the requests' timings).

Standard library only: it must run unchanged on macOS and Ubuntu 24.04 with the system python3.
"""
import ctypes
import ctypes.util
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

IS_DARWIN = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")


# ---------------------------------------------------------------------------------------------------------------
# Memory sampling
# ---------------------------------------------------------------------------------------------------------------
class _RUsageInfoV4(ctypes.Structure):
    # <sys/resource.h> struct rusage_info_v4; only the leading fields are read, the tail is padding for the kernel.
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins", "ri_wired_size",
        "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime", "ri_proc_exit_abstime",
        "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
        "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten",
        "ri_cpu_time_qos_default", "ri_cpu_time_qos_maintenance", "ri_cpu_time_qos_background",
        "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy", "ri_cpu_time_qos_user_initiated",
        "ri_cpu_time_qos_user_interactive", "ri_billed_system_time", "ri_serviced_system_time",
        "ri_logical_writes", "ri_lifetime_max_phys_footprint", "ri_instructions", "ri_cycles", "ri_billed_energy",
        "ri_serviced_energy", "ri_interval_max_phys_footprint", "ri_runnable_time")] + [("pad", ctypes.c_uint64 * 16)]


_libproc = None
if IS_DARWIN:
    try:
        _libproc = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib", use_errno=True)
        _libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _libproc.proc_pid_rusage.restype = ctypes.c_int
    except OSError:
        _libproc = None


def darwin_footprint(pid):
    """(physical footprint, lifetime peak footprint, resident) bytes of one process, or None when it is gone."""
    if _libproc is None:
        return None
    info = _RUsageInfoV4()
    if _libproc.proc_pid_rusage(pid, 4, ctypes.byref(info)) != 0:
        return None
    return info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint, info.ri_resident_size


def darwin_vm():
    """System-wide wired, free and compressed bytes from host statistics (vm_stat's numbers)."""
    try:
        out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    page = 16384
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        page = int(m.group(1))
    values = {}
    for name, key in (("Pages wired down", "wired"), ("Pages free", "free"), ("Pages inactive", "inactive"),
                      ("Pages speculative", "speculative"), ("Pages occupied by compressor", "compressor"),
                      ("Pages purgeable", "purgeable")):
        m = re.search(re.escape(name) + r":\s+(\d+)", out)
        if m:
            values[key] = int(m.group(1)) * page
    return values


def process_tree(root):
    """The pids of `root` and its descendants (ps on macOS, /proc on Linux)."""
    children = {}
    if IS_LINUX:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat") as f:
                    stat = f.read()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            children.setdefault(ppid, []).append(int(entry))
    else:
        try:
            out = subprocess.run(["/bin/ps", "-axo", "pid=,ppid="], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return [root]
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                children.setdefault(int(parts[1]), []).append(int(parts[0]))
    seen, stack = [], [root]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.append(pid)
        stack.extend(children.get(pid, []))
    return seen


def linux_rss(pids):
    total = 0
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
    return total


def darwin_rss(pids):
    try:
        out = subprocess.run(["/bin/ps", "-o", "rss=", "-p", ",".join(map(str, pids))], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(int(v) for v in out.split() if v.isdigit()) * 1024


_NVIDIA_SMI = shutil.which("nvidia-smi") if IS_LINUX else None


def nvidia_sample(pids):
    """({gpu index: used MiB}, MiB used by `pids` over all GPUs) or ({}, None) without nvidia-smi."""
    if not _NVIDIA_SMI:
        return {}, None
    try:
        devices = subprocess.run([_NVIDIA_SMI, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
        apps = subprocess.run([_NVIDIA_SMI, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {}, None
    used = {}
    for line in devices.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1].isdigit():
            used[parts[0]] = int(parts[1])
    mine, wanted = 0, set(pids)
    for line in apps.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[0]) in wanted:
            mine += int(parts[1])
    return used, mine


class Sampler(threading.Thread):
    """Samples the process tree until stopped; trips the guard by killing the process group."""

    def __init__(self, child, interval, guard, log):
        super().__init__(daemon=True)
        self.child, self.interval, self.guard, self.log = child, max(0.5, float(interval)), guard or {}, log
        self.stop_event = threading.Event()
        self.started = time.monotonic()
        self.samples = 0
        self.peaks = {}
        self.baseline = {}
        self.trip = None
        self.series = []          # (elapsed s, footprint or rss bytes, system wired or gpu MiB): kept sparse for the record

    def _peak(self, key, value):
        if value is not None and value > self.peaks.get(key, -1):
            self.peaks[key] = value

    def sample(self):
        pids = process_tree(self.child.pid)
        elapsed = round(time.monotonic() - self.started, 1)
        point = {"t": elapsed}
        if IS_DARWIN:
            footprint = 0
            for pid in pids:
                info = darwin_footprint(pid)
                if info:
                    footprint += info[0]
                    self._peak("lifetime_max_footprint_bytes", info[1])
            rss = darwin_rss(pids)
            vm = darwin_vm()
            self._peak("tree_footprint_bytes", footprint)
            self._peak("tree_rss_bytes", rss)
            self._peak("system_wired_bytes", vm.get("wired"))
            self._peak("system_compressor_bytes", vm.get("compressor"))
            if "free" in vm:
                available = vm["free"] + vm.get("inactive", 0) + vm.get("speculative", 0)
                if "system_min_available_bytes" not in self.peaks or available < self.peaks["system_min_available_bytes"]:
                    self.peaks["system_min_available_bytes"] = available
            if not self.baseline and vm:
                self.baseline = {"system_wired_bytes": vm.get("wired"), "system_compressor_bytes": vm.get("compressor")}
            point.update(footprint=footprint, rss=rss, wired=vm.get("wired"))
            limit = self.guard.get("wired_gb")
            if limit and vm.get("wired", 0) > float(limit) * (1 << 30):
                self.trip = f"system wired memory {vm['wired'] / (1 << 30):.1f} GiB exceeded the guard of {limit} GiB"
        else:
            rss = linux_rss(pids)
            self._peak("tree_rss_bytes", rss)
            used, mine = nvidia_sample(pids)
            for index, mib in used.items():
                self._peak(f"gpu{index}_used_mib", mib)
            self._peak("tree_gpu_mib", mine)
            if not self.baseline and used:
                self.baseline = {f"gpu{index}_used_mib": mib for index, mib in used.items()}
            point.update(rss=rss, gpu=used, tree_gpu=mine)
            limit = self.guard.get("rss_gb")
            if limit and rss > float(limit) * (1 << 30):
                self.trip = f"process tree RSS {rss / (1 << 30):.1f} GiB exceeded the guard of {limit} GiB"
        self.samples += 1
        self.series.append(point)
        if self.trip:
            self.log(f"[runner] GUARD: {self.trip}; stopping the process group")
            kill_group(self.child, signal.SIGKILL)

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.sample()
            except Exception as error:  # a sampling failure must never end a measurement
                self.log(f"[runner] sample failed: {error}")
            if self.trip or self.stop_event.wait(self.interval):
                break

    def result(self):
        series = self.series
        if len(series) > 400:      # keep the record small: every k-th point plus the last
            step = len(series) // 400 + 1
            series = series[::step] + [series[-1]]
        return {"interval_seconds": self.interval, "samples": self.samples, "peaks": self.peaks,
                "baseline": self.baseline, "guard": self.guard, "guard_trip": self.trip, "series": series}


def kill_group(child, sig):
    try:
        os.killpg(child.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


# ---------------------------------------------------------------------------------------------------------------
# Server sessions
# ---------------------------------------------------------------------------------------------------------------
def http(method, url, headers=None, body=None, timeout=3600):
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers or {}), error.read()


def multipart(fields, files):
    """multipart/form-data body: fields = [(name, text)], files = [(name, filename, bytes, content type)]."""
    boundary = "----mediaeval" + os.urandom(8).hex()
    parts = []
    for name, value in fields:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode() + str(value).encode() + b"\r\n")
    for name, filename, data, ctype in files:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                     f"Content-Type: {ctype}\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def wait_ready(session, child, log, deadline):
    url = session["ready_url"]
    while time.monotonic() < deadline:
        if child.poll() is not None:
            return False
        try:
            status, _, _ = http("GET", url, timeout=5)
            if status < 500:
                return True
        except (urllib.error.URLError, OSError, TimeoutError):
            pass
        time.sleep(0.5)
    log(f"[runner] the server did not answer {url} in time")
    return False


def run_session(session, child, log, deadline):
    """Sends the session's requests in order. A request is {id, method, url, json | multipart, save, save_from}."""
    results = []
    started = time.monotonic()
    ready = wait_ready(session, child, log, min(deadline, time.monotonic() + float(session.get("ready_timeout", 900))))
    ready_seconds = time.monotonic() - started
    log(f"[runner] server ready={ready} after {ready_seconds:.2f}s")
    if not ready:
        return {"ready": False, "ready_seconds": ready_seconds, "requests": results}
    for request in session["requests"]:
        if child.poll() is not None:
            results.append({"id": request["id"], "error": "the server exited before this request"})
            break
        headers = dict(request.get("headers") or {})
        if "multipart" in request:
            files = []
            for part in request["multipart"].get("files", []):
                with open(part["path"], "rb") as f:
                    files.append((part["name"], os.path.basename(part["path"]), f.read(), part.get("type", "image/png")))
            body, ctype = multipart(request["multipart"].get("fields", []), files)
            headers["Content-Type"] = ctype
        elif "json" in request:
            body = json.dumps(request["json"]).encode()
            headers["Content-Type"] = "application/json"
        else:
            body = None
        log(f"[runner] request {request['id']} -> {request['method']} {request['url']}")
        log_offset = request.get("_log_size_before")
        t0 = time.monotonic()
        entry = {"id": request["id"], "started_at_log_bytes": os.path.getsize(session["log"]) if session.get("log") else log_offset}
        try:
            status, response_headers, payload = http(request["method"], request["url"], headers, body,
                                                     timeout=max(10, deadline - time.monotonic()))
            entry.update(status=status, seconds=time.monotonic() - t0, bytes=len(payload))
            saved = save_response(request, session, payload, response_headers, entry, deadline)
            entry["saved"] = saved
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as error:
            entry.update(error=str(error), seconds=time.monotonic() - t0)
        entry["ended_at_log_bytes"] = os.path.getsize(session["log"]) if session.get("log") else None
        log(f"[runner] request {request['id']} done in {entry.get('seconds', 0):.2f}s status {entry.get('status')} {entry.get('error', '')}")
        results.append(entry)
        if "error" in entry or entry.get("status", 500) >= 400:
            if session.get("stop_on_error", True):
                break
        pause = float(request.get("pause_after", session.get("pause_between", 0)))
        if pause > 0:
            time.sleep(pause)
    return {"ready": True, "ready_seconds": ready_seconds, "requests": results}


def dig(value, path):
    for key in path:
        if isinstance(value, list):
            value = value[int(key)]
        else:
            value = value[key]
    return value


def save_response(request, session, payload, headers, entry, deadline):
    """Writes the request's output to request['save'].

    save_from: {"kind": "body"} the response body itself;
               {"kind": "json_url", "path": [...]} a URL (absolute, or relative to the server) inside a JSON response;
               {"kind": "json_b64", "path": [...]} base64 data inside a JSON response;
               {"kind": "file", "path": ...} a file the server wrote (copied).
    """
    target, how = request.get("save"), request.get("save_from") or {"kind": "body"}
    ctype = (headers.get("Content-Type") or headers.get("content-type") or "").lower()
    if "json" in ctype:
        try:
            entry["json"] = json.loads(payload.decode("utf-8", "replace"))
            # Keep the record small: long base64 strings are not kept.
            entry["json"] = _shorten(entry["json"])
        except ValueError:
            pass
    if not target:
        return None
    os.makedirs(os.path.dirname(target), exist_ok=True)
    kind = how.get("kind", "body")
    if kind == "body":
        data = payload
    elif kind in ("json_url", "json_b64"):
        value = dig(json.loads(payload.decode("utf-8", "replace")), how["path"])
        if kind == "json_b64":
            import base64
            data = base64.b64decode(value.split(",", 1)[1] if value.startswith("data:") else value)
        else:
            url = value if re.match(r"^https?://", value) else session["base_url"].rstrip("/") + "/" + value.lstrip("/")
            status, _, data = http("GET", url, timeout=max(10, deadline - time.monotonic()))
            if status >= 400:
                raise ValueError(f"GET {url} returned {status}")
    elif kind == "file":
        with open(how["path"], "rb") as f:
            data = f.read()
    else:
        raise ValueError(f"unknown save_from kind {kind}")
    with open(target, "wb") as f:
        f.write(data)
    return target


def _shorten(value):
    if isinstance(value, dict):
        return {k: _shorten(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shorten(v) for v in value[:64]]
    if isinstance(value, str) and len(value) > 512:
        return value[:128] + f"...({len(value)} chars)"
    return value


# ---------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------
def pump_timestamped(pipe, log_file, started):
    """Copies the child's output to the log, each line stamped with the time its FIRST byte arrived (a progress bar
    writes its text after a carriage return and ends it only with the next one)."""
    tail, tail_time = b"", 0.0
    descriptor = pipe.fileno()

    def emit(stamp, piece):
        if piece.strip():
            log_file.write(b"[+%.3f] " % stamp + piece + b"\n")

    while True:
        try:
            chunk = os.read(descriptor, 1 << 16)
        except OSError:
            break
        if not chunk:
            break
        now = time.monotonic() - started
        pieces = re.split(rb"[\r\n]", chunk)
        if len(pieces) == 1:                 # no line end in this chunk: it continues the open line
            if not tail:
                tail_time = now
            tail += chunk
            continue
        emit(tail_time if tail else now, tail + pieces[0])
        for piece in pieces[1:-1]:
            emit(now, piece)
        tail, tail_time = pieces[-1], now
    emit(tail_time, tail)


def load_average():
    try:
        return list(os.getloadavg())
    except OSError:
        return None


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    with open(sys.argv[1]) as f:
        job = json.load(f)
    log_path = job["log"]
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log_file = open(log_path, "ab", buffering=0)

    def log(text):
        log_file.write((text + "\n").encode())

    for path in job.get("evict", []):     # cold-start arms: drop the files from the page cache first (machine's own tool)
        command = job["evict_command"] + [path]
        rc = subprocess.call(command, stdout=log_file, stderr=subprocess.STDOUT)
        log(f"[runner] evict {path}: rc={rc}")

    env = dict(os.environ)
    for key in job.get("env_remove", []):
        env.pop(key, None)
    env.update({k: str(v) for k, v in (job.get("env") or {}).items()})
    command = job["command"]
    timer = "/usr/bin/time"
    measured = ([timer, "-l" if IS_DARWIN else "-v"] + command) if os.path.exists(timer) and job.get("time", True) else command
    result = {"schema": 1, "job": job.get("id"), "command": command, "host": platform.node(),
              "load_average_before": load_average(), "started_unix": time.time()}
    log(f"[runner] {time.strftime('%Y-%m-%d %H:%M:%S')} load {result['load_average_before']} command: {json.dumps(command)}")
    timeout = float(job.get("timeout", 3600))
    started = time.monotonic()
    pump = None
    if job.get("timestamps"):
        # For engines that print progress but no stage times: every output line (a carriage return ends one too) is
        # written with the seconds since the process started, "[+12.345] text", so the adapter can time the steps.
        child = subprocess.Popen(measured, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=job.get("cwd") or None,
                                 start_new_session=True, stdin=subprocess.DEVNULL)
        pump = threading.Thread(target=pump_timestamped, args=(child.stdout, log_file, started), daemon=True)
        pump.start()
    else:
        child = subprocess.Popen(measured, stdout=log_file, stderr=subprocess.STDOUT, env=env, cwd=job.get("cwd") or None,
                                 start_new_session=True, stdin=subprocess.DEVNULL)
    sampler = Sampler(child, job.get("sample_seconds", 2), job.get("guard"), log)
    sampler.start()
    timed_out = False
    session_result = None
    try:
        if job.get("session"):
            session = dict(job["session"], log=log_path)
            session_result = run_session(session, child, log, started + timeout)
            session_result["seconds_until_stop"] = time.monotonic() - started
            if child.poll() is None:      # the measurements are done: stop the server (its own group)
                kill_group(child, signal.SIGTERM)
                try:
                    child.wait(timeout=float(session.get("stop_timeout", 60)))
                except subprocess.TimeoutExpired:
                    kill_group(child, signal.SIGKILL)
        try:
            code = child.wait(timeout=max(1.0, started + timeout - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            log(f"[runner] timeout after {timeout:.0f}s; stopping the process group")
            kill_group(child, signal.SIGKILL)
            code = child.wait()
    finally:
        wall = time.monotonic() - started
        kill_group(child, signal.SIGKILL)     # nothing of this job may outlive it (the next job needs the machine)
        sampler.stop_event.set()
        sampler.join(timeout=30)
        if pump is not None:
            pump.join(timeout=30)
    result.update(exit_code=code, wall_seconds=wall, timed_out=timed_out, memory=sampler.result(),
                  load_average_after=load_average(), session=session_result)
    log(f"[runner] exit {code} wall {wall:.2f}s guard={sampler.trip}")
    log_file.close()
    tmp = job["result"] + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=1)
    os.replace(tmp, job["result"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
