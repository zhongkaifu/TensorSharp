#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
#
# This file is part of TensorSharp.
#
# TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
"""The ear's rows of `SophonProbe ear` against the project's own.

    compare-ear.py REFERENCE_DIR PROBE_DIR

REFERENCE_DIR holds what `reference.py ear` wrote (NAME.mel.npy, NAME.rows.npy), PROBE_DIR what the probe did (NAME.mel.f32,
NAME.rows.f32). For every clip in both: the rows' relative error and largest difference, the least cosine of a row, and the
mel features' largest difference. Needs numpy.
"""
import glob
import os
import sys

import numpy as np


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    reference, probe = sys.argv[1:]
    for path in sorted(glob.glob(f"{reference}/*.rows.npy")):
        name = os.path.basename(path)[:-len(".rows.npy")]
        if not os.path.exists(f"{probe}/{name}.rows.f32"):
            continue
        expected, rows = np.load(path), np.fromfile(f"{probe}/{name}.rows.f32", "<f4")
        if rows.size != expected.size:
            print(f"{name}: {rows.size / expected.shape[1]} rows, not {expected.shape[0]}")
            continue
        rows = rows.reshape(expected.shape)
        off, lengths = rows - expected, np.linalg.norm(rows, axis=1) * np.linalg.norm(expected, axis=1)
        mel = np.fromfile(f"{probe}/{name}.mel.f32", "<f4").reshape(128, -1)
        expected_mel = np.concatenate(list(np.load(f"{reference}/{name}.mel.npy")), axis=1)[:, :mel.shape[1]]
        print(f"{name:12s} {expected.shape[0]:4d} rows: relative error {np.linalg.norm(off) / np.linalg.norm(expected):.2e}, "
              f"largest difference {np.abs(off).max():.2e} of {np.abs(expected).max():.2f}, least cosine {((rows * expected).sum(1) / lengths).min():.8f}; "
              f"mel within {np.abs(mel - expected_mel).max():.1e}")


if __name__ == "__main__":
    main()
