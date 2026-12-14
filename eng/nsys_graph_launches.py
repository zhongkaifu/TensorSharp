#!/usr/bin/env python3
# Per graph launch breakdown of an Nsight Systems sqlite export (nsys ... --cuda-graph-trace=node; nsys export -t sqlite).
#
# Every kernel a cudaGraphLaunch ran carries that launch's correlation id, so the kernels group by launch: the launch's
# kernel count, summed kernel time, its device span (first kernel start to last kernel end) and the host gap before it.
# Launches are classified by their kernel count (a verify window, a drafter block, a plain decode step and a recurrent
# commit are different programs), which tells the phases of a speculative round apart without NVTX ranges.
#
#   nsys_graph_launches.py DB [--from-ms X] [--to-ms Y] [--top 12] [--kernels COUNT]
#
# --kernels COUNT prints the per-kernel-name totals of the launches with that kernel count (averaged per launch).
import argparse
import collections
import sqlite3

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("--from-ms", type=float, default=0)
ap.add_argument("--to-ms", type=float, default=1e12)
ap.add_argument("--top", type=int, default=12)
ap.add_argument("--kernels", type=int, default=-1)
ap.add_argument("--timeline", type=int, default=0, help="print the first N launches/syncs in order")
a = ap.parse_args()

c = sqlite3.connect(a.db)
names = dict(c.execute("select id, value from StringIds"))
t0 = c.execute("select min(start) from CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()[0]


def ms(t):
    return (t - t0) / 1e6


rt = list(c.execute("select start, end, nameId, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start"))
cols = [r[1] for r in c.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")]
name_col = "shortName" if "shortName" in cols else "demangledName"
kern = list(c.execute(f"select start, end, correlationId, {name_col} from CUPTI_ACTIVITY_KIND_KERNEL order by start"))
memcpy = []
try:
    memcpy = list(c.execute("select start, end, correlationId, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start"))
except sqlite3.OperationalError:
    pass

by_corr = collections.defaultdict(list)
for s, e, corr, n in kern:
    by_corr[corr].append((s, e, names.get(n, str(n))))

launches = []   # (api start, api end, corr, kernels)
other_api = []
for s, e, n, corr in rt:
    if not (a.from_ms <= ms(s) <= a.to_ms):
        continue
    nm = names.get(n, str(n))
    if nm.startswith("cudaGraphLaunch"):
        launches.append((s, e, corr, by_corr.get(corr, [])))
    elif nm.startswith("cudaLaunchKernel") or nm.startswith("cuLaunchKernel"):
        launches.append((s, e, corr, by_corr.get(corr, [])))
    else:
        other_api.append((s, e, nm))

graphs = [l for l in launches if len(l[3]) > 1]
single = [l for l in launches if len(l[3]) <= 1]
by_count = collections.defaultdict(list)
for s, e, corr, ks in graphs:
    k0 = min(k[0] for k in ks)
    k1 = max(k[1] for k in ks)
    busy = sum(k[1] - k[0] for k in ks)
    by_count[len(ks)].append((s, k0, k1, busy))

print(f"window {a.from_ms:.0f}..{min(a.to_ms, ms(rt[-1][1])):.0f} ms: {len(graphs)} graph launches, {len(single)} single kernel launches "
      f"({sum(len(l[3]) for l in single)} kernels, {sum(k[1] - k[0] for l in single for k in l[3]) / 1e6:.1f} ms)")
print(f"{'kernels':>8} {'launches':>8} {'span ms':>8} {'busy ms':>8} {'launch->1st kernel ms':>22}")
for n, v in sorted(by_count.items(), key=lambda kv: -len(kv[1]) * (sum(x[2] - x[1] for x in kv[1]))):
    span = sum(x[2] - x[1] for x in v) / len(v) / 1e6
    busy = sum(x[3] for x in v) / len(v) / 1e6
    lat = sum(x[1] - x[0] for x in v) / len(v) / 1e6
    print(f"{n:8d} {len(v):8d} {span:8.3f} {busy:8.3f} {lat:22.3f}")

api = collections.Counter()
api_ms = collections.Counter()
for s, e, nm in other_api:
    key = nm.split("_v")[0]
    api[key] += 1
    api_ms[key] += (e - s) / 1e6
print("host API calls (count, total ms):")
for k, v in api_ms.most_common(a.top):
    print(f"  {k:40s} x{api[k]:<7d} {v:9.2f}")
if memcpy:
    w = [m for m in memcpy if a.from_ms <= ms(m[0]) <= a.to_ms]
    kinds = collections.Counter()
    kb = collections.Counter()
    kt = collections.Counter()
    for s, e, corr, b, kind in w:
        kinds[kind] += 1
        kb[kind] += b
        kt[kind] += (e - s) / 1e6
    print("memcpy (kind: count, MB, device ms): " + "  ".join(f"{k}: {kinds[k]}, {kb[k] / 1e6:.1f}, {kt[k]:.2f}" for k in kinds))

if a.kernels >= 0:
    tot = collections.Counter()
    cnt = collections.Counter()
    sel = [l for l in launches if len(l[3]) == a.kernels]
    for s, e, corr, ks in sel:
        for k in ks:
            tot[k[2]] += (k[1] - k[0]) / 1e6
            cnt[k[2]] += 1
    n = max(1, len(sel))
    print(f"kernels of the {len(sel)} launches with {a.kernels} kernels (per launch: count, ms):")
    for k, v in tot.most_common(40):
        print(f"  {cnt[k] / n:6.1f} {v / n:8.3f}  {k[:110]}")

if a.timeline:
    ev = [(s, "G%d" % len(ks), (max(k[1] for k in ks) - min(k[0] for k in ks)) / 1e6 if ks else 0.0) for s, e, corr, ks in launches]
    ev += [(s, nm.split("_v")[0], (e - s) / 1e6) for s, e, nm in other_api]
    ev.sort()
    prev = None
    for s, nm, d in ev[:a.timeline]:
        gap = 0 if prev is None else (s - prev) / 1e6
        print(f"{ms(s):10.3f} +{gap:7.3f}  {nm:32s} {d:8.3f}")
        prev = s
