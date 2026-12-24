// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>A small LFM3 vision projector (projector type <c>lfm3vl</c>): the real file's tensors at toy sizes, attention in every
/// layer.</summary>
internal static class Lfm3SyntheticMmproj
{
    internal const int Width = 64, Heads = 4, FeedForward = 96, Layers = 4, Hidden = 128, Projection = 32;

    internal static void Write(string path)
    {
        const int patch = Lfm3ImageProcessor.PatchSize, merged = Lfm3ImageProcessor.MergeSize * Lfm3ImageProcessor.MergeSize * Width;
        var kv = new List<SyntheticGguf.Kv>
        {
            new SyntheticGguf.Str { Key = "general.architecture", V = "clip" },
            new SyntheticGguf.Bool { Key = "clip.has_vision_encoder", V = true },
            new SyntheticGguf.Str { Key = "clip.vision.projector_type", V = "lfm3vl" },
            new SyntheticGguf.U32 { Key = "clip.vision.patch_size", V = patch },
            new SyntheticGguf.U32 { Key = "clip.vision.spatial_merge_size", V = Lfm3ImageProcessor.MergeSize },
            new SyntheticGguf.U32 { Key = "clip.vision.embedding_length", V = Width },
            new SyntheticGguf.U32 { Key = "clip.vision.block_count", V = Layers },
            new SyntheticGguf.U32 { Key = "clip.vision.attention.head_count", V = Heads },
            new SyntheticGguf.U32 { Key = "clip.vision.feed_forward_length", V = FeedForward },
            new SyntheticGguf.F32 { Key = "clip.vision.attention.layer_norm_epsilon", V = 1e-5f },
            new SyntheticGguf.U32 { Key = "clip.vision.projection_dim", V = Projection },
        };
        var t = new List<SyntheticGguf.Tensor>
        {
            SyntheticGguf.Gen("v.patch_embd.weight", 0.15f, patch, patch, 3, Width),
            SyntheticGguf.Gen("v.patch_embd.weight.1", 0.15f, patch, patch, 3, Width),
            SyntheticGguf.GenAround("v.embedding_norm.weight", 1f, 0.2f, Width),
            SyntheticGguf.GenAround("mm.input_norm.weight", 1f, 0.2f, Width),
            SyntheticGguf.Gen("mm.input_norm.bias", 0.05f, Width),
            SyntheticGguf.Gen("mm.0.weight", 0.15f, merged, Hidden),
            SyntheticGguf.Gen("mm.0.bias", 0.05f, Hidden),
            SyntheticGguf.Gen("mm.2.weight", 0.2f, Hidden, Projection),
            SyntheticGguf.Gen("mm.2.bias", 0.05f, Projection),
        };
        for (int l = 0; l < Layers; l++)
        {
            string p = $"v.blk.{l}.";
            foreach (string norm in new[] { "ln1", "ln2" }) t.Add(SyntheticGguf.GenAround(p + norm + ".weight", 1f, 0.2f, Width));
            foreach (string norm in new[] { "attn_q_norm", "attn_k_norm" }) t.Add(SyntheticGguf.GenAround(p + norm + ".weight", 1f, 0.2f, Width / Heads));
            foreach (string n in new[] { "attn_q", "attn_k", "attn_v", "attn_out" }) t.Add(SyntheticGguf.Gen(p + n + ".weight", 0.25f, Width, Width));
            foreach (string n in new[] { "ffn_gate", "ffn_up" }) t.Add(SyntheticGguf.Gen(p + n + ".weight", 0.2f, Width, FeedForward));
            t.Add(SyntheticGguf.Gen(p + "ffn_down.weight", 0.15f, FeedForward, Width));
        }
        SyntheticGguf.Write(path, kv, t);
    }
}
