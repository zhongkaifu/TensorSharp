#!/usr/bin/env python3
# Summarise a TensorSharp server log of a run with TS_HOST_MOE_TIMING=3 (any family with host-served experts): per request
# (chat.complete), its prompt passes (HOSTMOE-PASS lines of seq > 8: accelerator, host experts, upload) and the prompt
# cold-route split (HOSTMOE-PROMPT-COLD: experts and routes on the host and the device, bytes streamed, times), plus the
# speculative stats lines. Usage: hostmoe-timing-summary.py SERVER_LOG
import re, sys
pass_re = re.compile(r"\[HOSTMOE-PASS\] .* seq=(\d+) segments=(\d+) per pass: total ([\d.]+) ms = accelerator ([\d.]+) \+ host experts ([\d.]+) .* \+ upload ([\d.]+) \+ other ([-\d.]+)")
cold_re = re.compile(r"\[HOSTMOE-PROMPT-COLD\] layer=(\d+) rows=(\d+) routes=(\d+) experts=(\d+) \| host (\d+) experts (\d+) routes ([\d.]+) ms \| device (\d+) experts (\d+) routes ([\d.]+) MiB ([\d.]+) ms \| total ([\d.]+) ms")
done_re = re.compile(r"chat.complete tokens=(\d+).* promptTokens=(\d+).* ttftMs=(\d+) elapsedMs=([\d.]+) tokensPerSec=([\d.]+)")
spec_re = re.compile(r"Speculative decoding stats .* drafted=(\d+) accepted=(\d+) acceptance=(\d+)")
def fresh():
    return dict(passes=0, total=0.0, acc=0.0, host=0.0, up=0.0, other=0.0, cold_spans=0, cold_ms=0.0, cold_host_ms=0.0,
                cold_dev_ms=0.0, cold_dev_mib=0.0, cold_host_routes=0, cold_dev_routes=0, cold_host_exp=0, cold_dev_exp=0, decode=0)
a = fresh()
for line in open(sys.argv[1], errors="replace"):
    m = pass_re.search(line)
    if m:
        if int(m.group(1)) > 8:
            a["passes"] += 1; a["total"] += float(m.group(3)); a["acc"] += float(m.group(4)); a["host"] += float(m.group(5))
            a["up"] += float(m.group(6)); a["other"] += float(m.group(7))
        else:
            a["decode"] += 1
        continue
    m = cold_re.search(line)
    if m:
        a["cold_spans"] += 1; a["cold_ms"] += float(m.group(12)); a["cold_host_ms"] += float(m.group(7)); a["cold_dev_ms"] += float(m.group(11))
        a["cold_dev_mib"] += float(m.group(10)); a["cold_host_routes"] += int(m.group(6)); a["cold_dev_routes"] += int(m.group(9))
        a["cold_host_exp"] += int(m.group(5)); a["cold_dev_exp"] += int(m.group(8))
        continue
    m = spec_re.search(line)
    if m:
        print(f"   spec: drafted {m.group(1)} accepted {m.group(2)} ({m.group(3)}%)")
        continue
    m = done_re.search(line)
    if m:
        s = (f"request: prompt {m.group(2)} tok, ttft {int(m.group(3))/1000:.1f} s, {m.group(1)} tokens, {m.group(5)} tok/s | "
             f"prompt passes {a['passes']}: total {a['total']/1000:.1f} s = accel {a['acc']/1000:.1f} + host experts {a['host']/1000:.1f} "
             f"+ upload {a['up']/1000:.1f} + other {a['other']/1000:.1f}")
        if a["cold_spans"]:
            s += (f" | cold spans {a['cold_spans']}: {a['cold_ms']/1000:.1f} s (host {a['cold_host_exp']} experts / {a['cold_host_routes']} routes "
                  f"{a['cold_host_ms']/1000:.1f} s; device {a['cold_dev_exp']} experts / {a['cold_dev_routes']} routes "
                  f"{a['cold_dev_mib']/1024:.1f} GiB {a['cold_dev_ms']/1000:.1f} s)")
        print(s)
        a = fresh()
