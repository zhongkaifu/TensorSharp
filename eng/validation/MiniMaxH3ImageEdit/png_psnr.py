#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""png_psnr.py A.png B.png [MASK.png]: PSNR, the largest channel difference and the differing pixels of two RGB pictures
of one size, over the whole picture and, with a mask (white = edited), inside the selection."""
import sys

import numpy as np
from PIL import Image

a = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.float64)
b = np.asarray(Image.open(sys.argv[2]).convert('RGB'), dtype=np.float64)


def psnr(x, y):
    m = np.mean((x - y) ** 2)
    return float('inf') if m == 0 else 10 * np.log10(255.0 ** 2 / m)


out = f"all: PSNR {psnr(a, b):.2f} dB, max |d| {np.abs(a - b).max():.0f}, differing px {(np.abs(a - b).sum(-1) > 0).sum()}"
if len(sys.argv) > 3:
    m = np.asarray(Image.open(sys.argv[3]).convert('L')) > 0
    out += f" | selection ({m.sum()} px): PSNR {psnr(a[m], b[m]):.2f} dB, MAD {np.abs(a[m] - b[m]).mean():.2f}"
print(out)
