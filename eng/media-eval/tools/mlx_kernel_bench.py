#!/usr/bin/env python3
"""MLX kernel throughput at Qwen-Image-2.1's DiT shapes (1024x1024: 4,096 image rows + 39 prompt rows), per activation
dtype: the 4-bit quantized linear layers of one block and its attention. Attributes mflux's step time to its kernels and
its precision. Random weights and inputs: speed only. Prints one JSON line per measurement."""
import json, sys, time
import mlx.core as mx
import mlx.nn as nn

ROWS, DIM, FF, HEADS, HD = 4096, 4096, 12288, 32, 128
REPEAT = int(sys.argv[1]) if len(sys.argv) > 1 else 8
# rows in the products: 4096 = the image rows a cached step computes; 4135 = with a 39-row prompt (the first step)
PREFIX = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def timed(fn, *args):
    mx.eval(fn(*args))                      # warm-up: compile, allocate
    mx.eval(fn(*args))
    times = []
    for _ in range(REPEAT):
        t = time.perf_counter()
        mx.eval(fn(*args))
        times.append(time.perf_counter() - t)
    times.sort()
    return times[len(times) // 2], times[0], times[-1]


def report(name, dtype, gflop, stats):
    median, low, high = stats
    print(json.dumps({"op": name, "dtype": str(dtype).replace("mlx.core.", ""), "gflop": round(gflop, 1), "ms_median": round(median * 1e3, 2),
                      "ms_min": round(low * 1e3, 2), "ms_max": round(high * 1e3, 2), "tflop_per_s": round(gflop / median / 1e3, 1)}), flush=True)


print(json.dumps({"mlx": mx.__version__, "device": str(mx.default_device()), "repeat": REPEAT, "rows": ROWS + PREFIX}), flush=True)
for dtype in (mx.bfloat16, mx.float16, mx.float32):
    x = mx.random.normal((1, ROWS + PREFIX, DIM)).astype(dtype)
    for name, n_in, n_out in (("qlinear4 4096->4096 (q, k, v, out)", DIM, DIM), ("qlinear4 4096->24576 (gate|up)", DIM, 2 * FF),
                              ("qlinear4 12288->4096 (down)", FF, DIM)):
        layer = nn.QuantizedLinear.from_linear(nn.Linear(n_in, n_out, bias=False), group_size=64, bits=4)
        inp = x if n_in == DIM else mx.random.normal((1, ROWS + PREFIX, n_in)).astype(dtype)
        mx.eval(layer.parameters(), inp)
        report(name, dtype, 2.0 * (ROWS + PREFIX) * n_in * n_out / 1e9, timed(lambda a: layer(a), inp))
        del layer
    q = mx.random.normal((1, HEADS, ROWS, HD)).astype(dtype)
    k = mx.random.normal((1, HEADS, ROWS + PREFIX, HD)).astype(dtype)
    v = mx.random.normal((1, HEADS, ROWS + PREFIX, HD)).astype(dtype)
    mx.eval(q, k, v)
    gflop = 2.0 * 2.0 * ROWS * (ROWS + PREFIX) * HD * HEADS / 1e9
    report("scaled_dot_product_attention 32 heads x 128, 4096 queries x 4135 keys", dtype, gflop,
           timed(lambda a, b, c: mx.fast.scaled_dot_product_attention(a, b, c, scale=HD ** -0.5), q, k, v))
    # the pointwise work around them: one RMS norm over the stream and one add
    norm = nn.RMSNorm(DIM)
    mx.eval(norm.parameters())
    report("rms_norm + add over [4135, 4096]", dtype, 0.0, timed(lambda a: norm(a) + a, x))
