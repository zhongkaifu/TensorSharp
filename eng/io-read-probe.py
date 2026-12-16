#!/usr/bin/env python3
# Read-throughput probe of a model file (Linux): a region dropped from the page cache (POSIX_FADV_DONTNEED), then read
# cold and warm four ways - page faults through an mmap on one thread (what a single pageable copy from a mapping does),
# and pread with 4 MB / 256 KB requests on 16 / 4 threads (what a reader pool does). It sizes the host-expert streaming
# paths (ggml_ops_moe.cpp: the prompt conveyor reads with pread). Usage: io-read-probe.py FILE [OFFSET] [BYTES]
import mmap, os, sys, time, threading

path = sys.argv[1]
offset = int(sys.argv[2]) if len(sys.argv) > 2 else 8 << 30
size = int(sys.argv[3]) if len(sys.argv) > 3 else 2 << 30
fd = os.open(path, os.O_RDONLY)

def drop():
    os.posix_fadvise(fd, offset, size, os.POSIX_FADV_DONTNEED)

def faults():
    mm = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
    t = time.time(); s = 0
    for o in range(offset, offset + size, 4096):
        s += mm[o]
    dt = time.time() - t
    mm.close()
    return dt

def preads(threads, req):
    reqs = list(range(offset, offset + size, req))
    lock = threading.Lock(); it = iter(reqs)
    def work():
        while True:
            with lock:
                o = next(it, None)
            if o is None: return
            os.pread(fd, min(req, offset + size - o), o)
    t = time.time()
    ts = [threading.Thread(target=work) for _ in range(threads)]
    for x in ts: x.start()
    for x in ts: x.join()
    return time.time() - t

gb = size / 1e9
for name, f in [("mmap faults 1 thread", faults), ("pread 4 MB x 16 threads", lambda: preads(16, 4 << 20)),
                ("pread 256 KB x 16 threads", lambda: preads(16, 256 << 10)), ("pread 4 MB x 4 threads", lambda: preads(4, 4 << 20))]:
    drop()
    cold = f()
    warm = f()
    print(f"{name:28s} cold {gb / cold:6.2f} GB/s  warm {gb / warm:6.2f} GB/s", flush=True)
drop()
