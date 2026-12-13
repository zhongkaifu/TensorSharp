#!/usr/bin/env python3
# ruff: noqa: E501
r"""
MiniMax-H3 vision oracle: transformers' own Qwen3VLVisionModel, built from the Qwen3-VL-32B
vision configuration and filled with the BF16 tensors of MiniMax-H3's text-encoder GGUF
(qwen3vl_32b_minimax_h3-*.gguf, tensors visual.*), run in F32 on given pixels.

The GGUF's tensors under visual.* are the Hugging Face state dict of the vision tower with
the prefix renamed; their ggml extents reversed are the PyTorch shapes (the Conv3d patch
kernel's [C_out * C_in, T, P, P] is reshaped to [C_out, C_in, T, P, P]). Nothing here reads
TensorSharp's code: the oracle is transformers' implementation.

Input: a still image's (or a video block's two frames') pixels as the tower reads them,
channel-first F32 in [-1, 1] at a size whose sides are multiples of 32: VisionEncoderBench's
TS_VBENCH_PIXELS_OUT file (TS_VBENCH_TYPE=minimax-h3). Output OUT: int32 count, then each token's
merged row followed by its three DeepStack rows, F32 (the layout of VisionEncoderBench's
TS_VBENCH_DUMP and of TS_QWEN_VISION_DUMP); --layout blocks writes the merged rows, then each
DeepStack merger's rows.

Usage:
    TS_VBENCH_TYPE=minimax-h3 TS_VBENCH_MMPROJ=TE.gguf TS_VBENCH_IMAGE=photo.png \
        TS_VBENCH_BACKEND=ggml_cuda TS_VBENCH_PIXELS_OUT=pixels.f32 TS_VBENCH_DUMP=candidate.f32 \
        dotnet run -c Release --project benchmarks/VisionEncoderBench    # prints the WxH it encoded
    PYTHONPATH=<dir with the gguf package> python eng/minimax-h3-vision-reference.py \
        TE.gguf pixels.f32 HEIGHT WIDTH reference.f32 [--second PIXELS2.f32] [--threads N]
    python eng/validation/compare-vision-embeddings.py reference.f32 candidate.f32 --width 5120
"""

import argparse
import sys
import time

import numpy as np
import torch
from gguf import GGUFReader
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

PATCH, MERGE, TEMPORAL = 16, 2, 2


def tensor_f32(t):
    raw = np.asarray(t.data)
    name = t.tensor_type.name
    if name == "BF16":
        values = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif name == "F16":
        values = raw.view(np.float16).astype(np.float32)
    elif name == "F32":
        values = raw.view(np.float32)
    else:
        raise SystemExit(f"{t.name}: unsupported type {name}")
    shape = [int(x) for x in reversed(t.shape)]
    return values.reshape(shape)


def load_state(path):
    reader = GGUFReader(path, "r")
    state = {}
    for t in reader.tensors:
        if not t.name.startswith("visual."):
            continue
        state[t.name[len("visual."):]] = tensor_f32(t)
    if not state:
        raise SystemExit(f"{path} carries no vision tower (no visual.* tensors)")
    return state


def config_for(state):
    hidden = state["blocks.0.norm1.weight"].shape[0]
    depth = 0
    while f"blocks.{depth}.norm1.weight" in state:
        depth += 1
    taps = {27: [8, 16, 24], 24: [5, 11, 17]}[depth]
    return Qwen3VLVisionConfig(
        depth=depth,
        hidden_size=hidden,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=state["blocks.0.mlp.linear_fc1.weight"].shape[0],
        num_heads=16,
        in_channels=3,
        patch_size=PATCH,
        spatial_merge_size=MERGE,
        temporal_patch_size=TEMPORAL,
        out_hidden_size=state["merger.linear_fc2.weight"].shape[0],
        num_position_embeddings=state["pos_embed.weight"].shape[0],
        deepstack_visual_indexes=taps,
    )


def patch_rows(frames, height, width):
    """HF Qwen3-VL processor order: rows in merge-block order (block row, block col, inner row,
    inner col), each row (channel, temporal, y, x)."""
    gh, gw = height // PATCH, width // PATCH
    video = np.stack(frames, axis=0)  # [T, 3, H, W]
    v = video.reshape(TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    v = v.transpose(2, 5, 3, 6, 1, 0, 4, 7)  # [bh, bw, ih, iw, C, T, py, px]
    return np.ascontiguousarray(v.reshape(gh * gw, 3 * TEMPORAL * PATCH * PATCH)), gh, gw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("pixels")
    ap.add_argument("height", type=int)
    ap.add_argument("width", type=int)
    ap.add_argument("out")
    ap.add_argument("--second", default=None, help="a video block's second frame")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--layout", choices=("tokens", "blocks"), default="tokens",
                    help="tokens: each token's merged row, then its DeepStack rows; blocks: each output's rows in turn")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    t0 = time.time()
    state = load_state(args.gguf)
    config = config_for(state)
    config._attn_implementation = "eager"
    model = Qwen3VLVisionModel(config).eval().to(torch.float32)
    torch_state = {}
    for k, v in state.items():
        want = model.state_dict()[k].shape
        torch_state[k] = torch.from_numpy(v.reshape(tuple(want)).copy())
    missing, unexpected = model.load_state_dict(torch_state, strict=True), None
    t1 = time.time()

    first = np.fromfile(args.pixels, dtype="<f4").reshape(3, args.height, args.width)
    second = first if args.second is None else np.fromfile(args.second, dtype="<f4").reshape(3, args.height, args.width)
    rows, gh, gw = patch_rows([first, second], args.height, args.width)
    with torch.no_grad():
        out = model(torch.from_numpy(rows), torch.tensor([[1, gh, gw]], dtype=torch.long))
    merged = out.pooler_output.float().numpy()
    taps = [t.float().numpy() for t in out.deepstack_features]
    t2 = time.time()

    everything = [merged] + taps
    if args.layout == "tokens":
        everything = [np.concatenate(everything, axis=1)]
    with open(args.out, "wb") as f:
        np.array([sum(a.size for a in everything)], dtype="<i4").tofile(f)
        for a in everything:
            np.ascontiguousarray(a, dtype="<f4").tofile(f)
    print(f"merged {merged.shape}, {len(taps)} taps; load {t1 - t0:.1f} s, forward {t2 - t1:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
