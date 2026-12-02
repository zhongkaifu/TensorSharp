# Copyright (c) Zhongkai Fu. All rights reserved.
# Licensed under the BSD-3-Clause license in the repository root.
#
# table.py RUNS_DIR: one row per CLI log (RUNS_DIR/<case>/<arm>-<tag>.log, its .guard beside it) of a MiniMax-H3-Image A/B:
# phase times, step 1, the median of the later steps, the whole picture and the peak wired memory; then each case's arm
# medians and int8's change against base.
import glob, os, re, statistics, sys

root = sys.argv[1]
rows = []
for log in sorted(glob.glob(os.path.join(root, '*', '*.log'))):
    case = os.path.basename(os.path.dirname(log))
    name = os.path.basename(log)[:-4]
    arm = name.split('-')[0]
    text = open(log, errors='replace').read()
    m = re.search(r'\[diffusion\] minimax-h3-image .*?: text ([\d.]+)s, vision ([\d.]+)s, VAE encode ([\d.]+)s, denoise ([\d.]+)s '
                  r'\(([\d.]+)s/step\), decode ([\d.]+)s, total ([\d.]+)s', text)
    if not m:
        continue
    steps = [float(s) for s in re.findall(r'step \d+/\d+ .*?\) ([\d.]+)s', text)]
    guard = log[:-4] + '.guard'
    peak = re.search(r'peak wired (\d+) GB', open(guard).read()) if os.path.exists(guard) else None
    rows.append(dict(case=case, name=name, arm=arm, text=float(m[1]), vision=float(m[2]), enc=float(m[3]),
                     denoise=float(m[4]), step1=steps[0] if steps else 0.0,
                     step=statistics.median(steps[1:]) if len(steps) > 1 else (steps[0] if steps else 0.0),
                     decode=float(m[6]), total=float(m[7]), peak=int(peak[1]) if peak else -1, n=len(steps)))
print(f"{'case':7} {'run':12} {'text':>6} {'vision':>6} {'enc':>6} {'step1':>6} {'step':>6} {'denoise':>8} {'decode':>6} {'total':>7} {'wired':>5}")
for r in rows:
    print(f"{r['case']:7} {r['name']:12} {r['text']:6.2f} {r['vision']:6.2f} {r['enc']:6.2f} {r['step1']:6.2f} {r['step']:6.2f} "
          f"{r['denoise']:8.2f} {r['decode']:6.2f} {r['total']:7.2f} {r['peak']:5d}")
print()
for case in sorted({r['case'] for r in rows}):
    med = {}
    for arm in ('base', 'int8', 'def'):
        rs = [r for r in rows if r['case'] == case and r['arm'] == arm]
        if rs:
            med[arm] = {k: statistics.median(r[k] for r in rs) for k in ('step1', 'step', 'denoise', 'total', 'peak')}
            med[arm]['n'] = len(rs)
    if 'base' in med and 'int8' in med:
        b, i = med['base'], med['int8']
        print(f"{case:7} base n={b['n']} step {b['step']:.2f} s, denoise {b['denoise']:.2f} s, picture {b['total']:.2f} s, wired {b['peak']:.0f} GB | "
              f"int8 n={i['n']} step {i['step']:.2f} s ({100 * (i['step'] / b['step'] - 1):+.1f}%), denoise {i['denoise']:.2f} s "
              f"({100 * (i['denoise'] / b['denoise'] - 1):+.1f}%), picture {i['total']:.2f} s ({100 * (i['total'] / b['total'] - 1):+.1f}%), "
              f"wired {i['peak']:.0f} GB")
