#!/usr/bin/env python3
# Copyright (c) Zhongkai Fu. All rights reserved.
# https://github.com/zhongkaifu/TensorSharp
"""
Gemma 4's attention masks over media rows, from the publisher's reference implementation (Hugging Face transformers),
for InferenceWeb.Tests/Gemma4MediaAttentionTests.

Nothing here is transcribed: every mask is what transformers' own functions return for a sequence of token types,

  null     Gemma4Model.forward with text_config.use_bidirectional_attention = None (E2B, E4B):
           masking_utils.create_masks_for_generate, no block ids
  vision   Gemma4Model.forward with "vision" (26B-A4B, 31B): modeling_gemma4.create_masks_for_vision_model over
           modeling_gemma4.get_block_sequence_ids_for_mask(mm_token_type_ids)

each as the "full_attention" and the "sliding_attention" mask of one prefill of the whole sequence (the forward of
generate()'s first iteration, the only one that receives mm_token_type_ids).

The 12B (model_type gemma4_unified, "vision") has two mask paths in transformers 5.15 to 5.27: Gemma4UnifiedModel.forward
passes block_sequence_ids to the generic create_masks_for_generate (Gemma 3's mask: blockwise on every layer, outside the
window too), while the class's inherited static create_masks_for_generate (compiled static caches) calls
create_masks_for_vision_model. llama.cpp and vLLM run the 12B under the "vision" masks above; this file writes those.

A layout is a string over T (text: mm_token_type_ids 0), I (image: 1), V (video frame: 2) and A (audio: 3), one letter a
row; spaces are ignored. Output: a JSON file whose masks are rows of '1' (the query row reads the key column) and '0'.

    python3 eng/gemma4-media-mask-reference.py --out InferenceWeb.Tests/Fixtures/Gemma4/MediaAttention/reference-masks.json

Needs torch and a transformers release with models/gemma4 (the mask code is the same from 5.15.1 to 5.27.1; 5.27.1 adds
only a guard against flash attention with mask overlays). No model weights are read.
"""
import argparse
import hashlib
import inspect
import json
import sys

import torch
import transformers
from transformers import masking_utils
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

TYPES = {"T": 0, "I": 1, "V": 2, "A": 3}

# (name, layout, sliding windows). The synthetic fixtures are written with these windows; 6 puts an image block and a
# prompt across the window, 32 holds every block inside it.
CASES = [
    ("text", "TTTTTTTTTTTT", [6, 32]),
    ("one-image", "TTT IIIII TT", [6, 32]),
    ("image-first", "IIIII TTT", [6, 32]),
    ("image-last", "TTT IIIII", [6, 32]),
    ("two-images", "TT IIII T IIIII TT", [6, 32]),
    ("two-images-one-marker-apart", "T IIII TT IIII T", [6, 32]),
    ("image-past-the-window", "TT IIIIIIIIIIII TTT", [6, 32]),
    ("video-frames", "T VVV TT VVV TT VVV T", [6, 32]),
    ("audio-and-image", "T AAAAA T IIII TT", [6, 32]),
    ("image-then-audio-touching", "T IIII AAAA T", [6, 32]),
    ("image-and-frame-touching", "T IIVVV T", [6, 32]),
    ("long-prefix", "T" * 40 + " IIIIII TT IIIIII T", [6, 32]),
]


def text_config(cls, window, bidirectional):
    # Two layers, one of each kind: the masks depend on the layer kind and the window only.
    config = cls(
        vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, global_head_dim=8, sliding_window=window,
        layer_types=["sliding_attention", "full_attention"], use_bidirectional_attention=bidirectional,
        hidden_size_per_layer_input=0, vocab_size_per_layer_input=32,
    )
    config._attn_implementation = "eager"   # additive masks with every cell written (sdpa may return None for causal)
    return config


def rows_of(mask, length):
    """A [1, 1, q, kv] mask (bool: True reads; float: 0 reads) as '0'/'1' strings."""
    if mask is None:
        raise SystemExit("a mask came back as None (an attention implementation that skips causal masks)")
    m = mask[0, 0]
    if m.shape != (length, length):
        raise SystemExit(f"mask shape {tuple(m.shape)} for a {length}-row prefill")
    reads = m if m.dtype == torch.bool else (m == 0)
    return ["".join("1" if bool(v) else "0" for v in row) for row in reads]


def both(masks, length):
    return {"full": rows_of(masks["full_attention"], length), "sliding": rows_of(masks["sliding_attention"], length)}


def masks_of(layout, window):
    types = [TYPES[c] for c in layout if c != " "]
    n = len(types)
    mm = torch.tensor([types])
    embeds = torch.empty((1, n, 0))
    positions = torch.arange(n).unsqueeze(0)
    out = {}

    config = text_config(Gemma4TextConfig, window, None)
    out["null"] = both(masking_utils.create_masks_for_generate(
        config=config, inputs_embeds=embeds, attention_mask=None, cache=None, position_ids=positions), n)

    config = text_config(Gemma4TextConfig, window, "vision")
    blocks = modeling_gemma4.get_block_sequence_ids_for_mask(mm, device=embeds.device)
    out["vision"] = both(modeling_gemma4.create_masks_for_vision_model(
        config=config, inputs_embeds=embeds, attention_mask=None, cache=None, position_ids=positions,
        block_sequence_ids=blocks), n)

    return out, blocks[0].tolist()


def source_sha(*objects):
    h = hashlib.sha256()
    for o in objects:
        h.update(inspect.getsource(o).encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # The call sites this file reproduces must still be the reference's: fail loudly when a release moves them.
    forward = inspect.getsource(modeling_gemma4.Gemma4Model.forward)
    if "create_masks_for_vision_model(" not in forward or 'use_bidirectional_attention == "vision"' not in forward:
        raise SystemExit("Gemma4Model.forward no longer builds its vision masks with create_masks_for_vision_model")

    cases = []
    for name, layout, windows in CASES:
        compact = layout.replace(" ", "")
        entry = {"name": name, "layout": compact, "windows": {}}
        for window in windows:
            masks, blocks = masks_of(layout, window)
            entry["blocks"] = blocks
            entry["windows"][str(window)] = masks
        cases.append(entry)

    doc = {
        "generator": "eng/gemma4-media-mask-reference.py",
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "source_sha256": {
            "modeling_gemma4.create_masks_for_vision_model+get_block_sequence_ids_for_mask": source_sha(
                modeling_gemma4.create_masks_for_vision_model, modeling_gemma4.get_block_sequence_ids_for_mask),
            "masking_utils.create_causal_mask+create_sliding_window_causal_mask+blockwise_overlay+sliding_window_overlay": source_sha(
                masking_utils.create_causal_mask, masking_utils.create_sliding_window_causal_mask,
                masking_utils.blockwise_overlay, masking_utils.sliding_window_overlay),
        },
        "token_types": TYPES,
        "policies": {
            "null": "Gemma4Model.forward, use_bidirectional_attention = None (E2B, E4B)",
            "vision": "Gemma4Model.forward, use_bidirectional_attention = \"vision\" (26B-A4B, 31B)",
        },
        "mask_rows": "one string a query row; character k is '1' when the row reads key k",
        "cases": cases,
    }
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(f"{len(cases)} cases, transformers {transformers.__version__} -> {args.out}")


if __name__ == "__main__":
    main()
