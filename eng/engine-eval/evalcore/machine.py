"""Machine probes: what the box is, how loaded it is, how much memory a server holds, and the page cache of its files.

Standard library only; every probe degrades to None where the platform has no such number (never to a made-up one).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import mmap
import os
import platform
import re
import subprocess
import sys
import threading
import time


def _run(cmd, timeout=20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def load_average():
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def _number(text: str) -> float | None:
    """nvidia-smi writes "[N/A]" or "[Insufficient Permissions]" where it has no number."""
    try:
        return float(text)
    except ValueError:
        return None


def mig_partitions() -> list:
    """The MIG partitions CUDA_VISIBLE_DEVICES names (all of them when it names none), with their memory. nvidia-smi's queries
    know only whole cards; its lists have the partitions."""
    uuids, gpu = {}, None
    for line in _run(["nvidia-smi", "-L"]).splitlines():
        if m := re.match(r"GPU (\d+):", line):
            gpu = int(m.group(1))
        elif m := re.match(r"\s+MIG (\S+)\s+Device\s+(\d+): \(UUID: (MIG-[^)]+)\)", line):
            uuids[gpu, int(m.group(2))] = (m.group(3), m.group(1))
    if not uuids:
        return []
    wanted, found = os.environ.get("CUDA_VISIBLE_DEVICES", ""), []
    for m in re.finditer(r"^\|\s+(\d+)\s+\d+\s+\d+\s+(\d+)\s+\|\s+(\d+)MiB\s*/\s*(\d+)MiB", _run(["nvidia-smi"]), re.M):
        uuid, profile = uuids.get((int(m.group(1)), int(m.group(2))), (None, None))
        if uuid and ("MIG-" not in wanted or uuid in wanted):
            found.append({"uuid": uuid, "profile": profile, "memory_used_mib": float(m.group(3)), "memory_total_mib": float(m.group(4))})
    return found


def gpus() -> list:
    """NVIDIA GPUs as nvidia-smi names them (one query, never -l)."""
    out = _run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version",
                "--format=csv,noheader,nounits"])
    found = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            found.append({"index": int(parts[0]), "name": parts[1], "memory_total_mib": _number(parts[2]),
                          "memory_used_mib": _number(parts[3]), "driver": parts[4]})
    if any(gpu["memory_total_mib"] is None for gpu in found) and (partitions := mig_partitions()):
        for gpu in found:
            gpu["mig_partitions"] = partitions
    return found


def info() -> dict:
    """Static description of the machine, written once per run row."""
    out = {"platform": platform.platform(), "python": platform.python_version(), "hostname": platform.node(),
           "cpu_count": os.cpu_count(), "load_average": load_average()}
    if sys.platform == "darwin":
        out["cpu"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        mem = _run(["sysctl", "-n", "hw.memsize"]).strip()
        out["memory_gib"] = round(int(mem) / 2**30, 1) if mem.isdigit() else None
        out["os"] = _run(["sw_vers", "-productVersion"]).strip()
    else:
        cpuinfo = _read("/proc/cpuinfo") or ""
        m = re.search(r"model name\s*:\s*(.+)", cpuinfo)
        out["cpu"] = m.group(1).strip() if m else None
        meminfo = _read("/proc/meminfo") or ""
        m = re.search(r"MemTotal:\s*(\d+) kB", meminfo)
        out["memory_gib"] = round(int(m.group(1)) / 2**20, 1) if m else None
        # The container's real limits (free / nproc show the host).
        limit = _read("/sys/fs/cgroup/memory.max")
        out["cgroup_memory_gib"] = round(int(limit) / 2**30, 1) if limit and limit.isdigit() else None
        cpu_max = (_read("/sys/fs/cgroup/cpu.max") or "").split()
        if len(cpu_max) == 2 and cpu_max[0].isdigit():
            out["cgroup_cpus"] = round(int(cpu_max[0]) / int(cpu_max[1]), 2)
        out["gpus"] = gpus()
    return out


# -- memory of a server process ------------------------------------------------------------------------------------
def _descendants(pid: int) -> list:
    out = _run(["ps", "-A", "-o", "pid=,ppid="])
    children = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found, queue = [pid], [pid]
    while queue:
        for child in children.get(queue.pop(), []):
            found.append(child)
            queue.append(child)
    return found


def rss_mib(pids) -> float | None:
    out = _run(["ps", "-o", "rss=", "-p", ",".join(str(p) for p in pids)])
    values = [int(x) for x in out.split() if x.isdigit()]
    return round(sum(values) / 1024, 1) if values else None


def mac_footprint_mib(pids) -> float | None:
    """phys_footprint (what Activity Monitor shows as Memory; includes the GPU allocations charged to the process)."""
    out = _run(["/usr/bin/footprint"] + [str(p) for p in pids], timeout=30)
    total, seen = 0.0, False
    for m in re.finditer(r"phys_footprint:\s*([\d.]+)\s*(KB|MB|GB|B)", out):
        total += float(m.group(1)) * {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}[m.group(2)]
        seen = True
    if not seen:
        for m in re.finditer(r"Footprint:\s*([\d.]+)\s*(KB|MB|GB|B)", out):
            total += float(m.group(1)) * {"B": 1 / 2**20, "KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}[m.group(2)]
            seen = True
    return round(total, 1) if seen else None


def mac_wired_mib() -> float | None:
    out = _run(["vm_stat"])
    page = re.search(r"page size of (\d+) bytes", out)
    wired = re.search(r"Pages wired down:\s+(\d+)", out)
    return round(int(wired.group(1)) * int(page.group(1)) / 2**20, 1) if page and wired else None


def vram_mib(pids) -> tuple:
    """(MiB the given processes hold on NVIDIA GPUs, MiB used on all GPUs) or (None, None) without nvidia-smi."""
    apps = _run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
    used = _run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    if not used.strip():
        return None, None
    if not any(_number(x) is not None for x in used.splitlines()):
        # Partitions of a card: a server has its own to itself.
        partitions = mig_partitions()
        total = round(sum(p["memory_used_mib"] for p in partitions), 1) if partitions else None
        return total, total
    mine, wanted = 0.0, set(pids)
    for line in apps.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in wanted and parts[1].replace(".", "").isdigit():
            mine += float(parts[1])
    total = sum(float(x) for x in used.split() if x.replace(".", "").isdigit())
    return round(mine, 1), round(total, 1)


class MemorySampler(threading.Thread):
    """Samples the server's memory every `interval` seconds (>= 5: nvidia-smi is one query per sample, never -l).

    peaks(tag) gives the maxima seen while `tag` was current; the whole series goes to a TSV beside the results.
    """

    FIELDS = ("rss_mib", "footprint_mib", "wired_mib", "vram_process_mib", "vram_used_mib")

    def __init__(self, pid: int, tsv_path: str | None = None, interval: float = 5.0):
        super().__init__(daemon=True)
        self.pid, self.interval = pid, max(5.0, interval)
        self.tsv_path = tsv_path
        self.tag = "load"
        self.samples = []
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def sample(self) -> dict:
        pids = _descendants(self.pid)
        row = {"t": time.time(), "tag": self.tag, "rss_mib": rss_mib(pids), "footprint_mib": None, "wired_mib": None,
               "vram_process_mib": None, "vram_used_mib": None}
        if sys.platform == "darwin":
            row["footprint_mib"] = mac_footprint_mib(pids)
            row["wired_mib"] = mac_wired_mib()
        else:
            row["vram_process_mib"], row["vram_used_mib"] = vram_mib(pids)
        with self._lock:
            self.samples.append(row)
        if self.tsv_path:
            new = not os.path.exists(self.tsv_path)
            with open(self.tsv_path, "a") as f:
                if new:
                    f.write("time\ttag\t" + "\t".join(self.FIELDS) + "\n")
                f.write(f"{row['t']:.0f}\t{row['tag']}\t" + "\t".join(str(row[k]) for k in self.FIELDS) + "\n")
        return row

    def run(self):
        while not self._stop_event.is_set():
            try:
                self.sample()
            except Exception:  # noqa: BLE001 - a failed probe must not end the run
                pass
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()

    def peaks(self, tag: str | None = None) -> dict:
        with self._lock:
            # a suite may tag its cells "<suite>/<scenario>/<case>": the suite's own peak covers them
            rows = [r for r in self.samples if tag is None or r["tag"] == tag or str(r["tag"]).startswith(tag + "/")]
        out = {"samples": len(rows)}
        for field in self.FIELDS:
            values = [r[field] for r in rows if r[field] is not None]
            out[field] = max(values) if values else None
        return out


# -- page cache -----------------------------------------------------------------------------------------------------
_PROT_READ, _MAP_SHARED, _MS_INVALIDATE = 1, 1, 2
_LOW_BIT = bytes(b & 1 for b in range(256))


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    return libc


def _mapped_windows(path: str, window: int = 1 << 30):
    """Yields (libc, address, length) for read-only shared mappings that cover the file, a window at a time."""
    size = os.path.getsize(path)
    if size == 0:
        return
    libc = _libc()
    fd = os.open(path, os.O_RDONLY)
    try:
        for offset in range(0, size, window):
            length = min(window, size - offset)
            address = libc.mmap(None, length, _PROT_READ, _MAP_SHARED, fd, offset)
            if address in (None, ctypes.c_void_p(-1).value):
                raise OSError(ctypes.get_errno(), "mmap failed")
            try:
                yield libc, address, length
            finally:
                libc.munmap(address, length)
    finally:
        os.close(fd)


def resident_fraction(path: str) -> float | None:
    """Fraction of the file's pages that are in the page cache (mincore), or None where that cannot be read."""
    try:
        page = mmap.PAGESIZE
        resident = pages = 0
        for libc, address, length in _mapped_windows(path):
            count = (length + page - 1) // page
            vec = ctypes.create_string_buffer(count)
            if libc.mincore(address, length, vec) != 0:
                return None
            resident += vec.raw.translate(_LOW_BIT).count(b"\x01")
            pages += count
        return resident / pages if pages else 0.0
    except (OSError, ValueError, AttributeError):
        return None


def evict(paths) -> dict:
    """Drops the page cache of the given files without privileges, and says how well that worked.

    Linux: posix_fadvise(DONTNEED) (drop_caches is read-only in a container). macOS: msync(MS_INVALIDATE) on a shared
    mapping, which is best effort. `resident_after` (mincore over every page) is the evidence: a load is only cold when
    it is near 0.
    """
    paths = list(paths)
    started, total = time.time(), 0
    for path in paths:
        try:
            total += os.path.getsize(path)
            if hasattr(os, "posix_fadvise"):
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            else:
                for libc, address, length in _mapped_windows(path):
                    libc.msync(address, length, _MS_INVALIDATE)
        except OSError:
            continue
    after = [f for f in (resident_fraction(p) for p in paths) if f is not None]
    return {"files": len(paths), "gib": round(total / 2**30, 2), "seconds": round(time.time() - started, 1),
            "resident_after": round(max(after), 3) if after else None,
            "method": "posix_fadvise" if hasattr(os, "posix_fadvise") else "msync(MS_INVALIDATE)"}


# -- file hashes ----------------------------------------------------------------------------------------------------
def sha256_file(path: str, cache_path: str | None = None) -> str:
    """SHA-256 of a file, cached by (path, size, mtime) so a model is read once per machine, not once per run.

    Hashing reads the whole file and so warms the page cache: run it before any cold-load arm evicts.
    """
    stat = os.stat(path)
    key = f"{os.path.realpath(path)}|{stat.st_size}|{int(stat.st_mtime)}"
    cache = {}
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path) as f:
                cache = json.load(f)
        except (OSError, ValueError):
            cache = {}
    if key in cache:
        return cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(1 << 24)
            if not block:
                break
            h.update(block)
    cache[key] = h.hexdigest()
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        tmp = cache_path + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(cache, f, indent=0)
        os.replace(tmp, cache_path)
    return cache[key]
