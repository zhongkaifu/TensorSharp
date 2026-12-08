#!/usr/bin/env python3
"""Summarize StageHandOffProbe outputs: summarize.py <bench-dir>. One row per config and arm over every timed repeat."""
import re, sys, glob, os, statistics as st
from collections import defaultdict

d = sys.argv[1]
rep = defaultdict(list)       # (config, arm) -> list of dict
census = defaultdict(dict)    # (config, arm) -> {'prompt': {...}, 'decode': {...}} from the first timed run
syncs = defaultdict(dict)
for path in sorted(glob.glob(os.path.join(d, '*.txt'))):
    name = os.path.basename(path)[:-4]
    parts = name.split('.')
    config, arm, tag = parts[0], parts[1], parts[2]
    text = open(path, errors='replace').read()
    if tag == 'syncs':
        for m in re.finditer(r'^SYNCS 0 (prompt|decode) (.*)$', text, re.M):
            syncs[(config, arm)][m.group(1)] = dict(kv.split('=') for kv in m.group(2).split())
        continue
    for m in re.finditer(r'^REPEAT \d+ (.*)$', text, re.M):
        rep[(config, arm)].append({k: float(v) for k, v in (kv.split('=') for kv in m.group(1).split())})
    if tag == 'r1':
        for m in re.finditer(r'^CENSUS 0 (prompt|decode) (.*)$', text, re.M):
            census[(config, arm)][m.group(1)] = dict(kv.split('=') for kv in m.group(2).split())

def fmt(values):
    return f"{st.median(values):.2f} [{min(values):.2f}-{max(values):.2f}]"

print("| config | arm | n | TTFT ms med [min-max] | ITL median ms med [min-max] | ITL p90 ms | prompt alloc KB | decode alloc KB/step | "
      "prompt: output B / staged B / host-handoff B | decode/step: output B / staged B | DtoH syncs prompt / decode/step | HtoD prompt / decode/step |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for key in sorted(rep):
    r = rep[key]
    c = census.get(key, {})
    p, dc = c.get('prompt', {}), c.get('decode', {})
    s = syncs.get(key, {})
    sp, sd = s.get('prompt', {}), s.get('decode', {})
    print(f"| {key[0]} | {key[1]} | {len(r)} | {fmt([x['ttft_ms'] for x in r])} | {fmt([x['itl_median_ms'] for x in r])} | "
          f"{st.median([x['itl_p90_ms'] for x in r]):.2f} | {st.median([x['prompt_alloc_kb'] for x in r]):.0f} | "
          f"{st.median([x['decode_alloc_kb_per_step'] for x in r]):.1f} | "
          f"{p.get('OutputBytes', '-')} / {p.get('StagedHandOffBytes', '-')} / {p.get('HostHandOffBytes', '-')} | "
          f"{dc.get('OutputBytes', '-')} / {dc.get('StagedHandOffBytes', '-')} | "
          f"{sp.get('DtoH(sync)', '-')} / {sd.get('DtoH(sync)', '-')} | {sp.get('HtoD(async)', '-')} / {sd.get('HtoD(async)', '-')} |")
