// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using TensorSharp.Graph;
using TensorSharp.Runtime;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>A Wan DiT tensor as the denoiser's programs bind it: a matrix [in, out] in its stored format, bound from the GGUF
    /// mapping, or an F32 vector (a bias, norm gain or modulation table: the mapping's bytes where they are F32, else a copy
    /// dequantized once).</summary>
    internal sealed record WanWeight(int Format, long Ne0, long Ne1, IntPtr Data, long Bytes, bool Vector = false) : IGraphWeight
    {
        public long Ne2 => 1;
        public IntPtr CacheKey => Data;
    }

    /// <summary>A projection: its weight [in, out] and its F32 bias [out] (null where the checkpoint has none).</summary>
    internal sealed record WanLinear(WanWeight Weight, WanWeight Bias);

    /// <summary>One DiT block: self-attention (q/k RMS-normed over the whole width), cross-attention over the text, the GELU
    /// feed-forward, and the block's learned AdaLN table [6 dim].</summary>
    internal sealed class WanBlock
    {
        public WanWeight Modulation;
        public WanLinear SelfQ, SelfK, SelfV, SelfO;
        public WanWeight SelfNormQ, SelfNormK;
        public WanWeight Norm3W, Norm3B;
        public WanLinear CrossQ, CrossK, CrossV, CrossO;
        public WanWeight CrossNormQ, CrossNormK;
        public WanLinear Ffn0, Ffn2;
    }

    /// <summary>The tensors of one Wan DiT GGUF (<c>general.architecture = wan</c>), bound for the denoiser's programs: the
    /// geometry read from the tensors' shapes, the matrices on the GGUF mapping and the vectors as F32.</summary>
    internal sealed class WanDenoiserWeights : IDisposable
    {
        private readonly GgufFile _gguf;
        private readonly Dictionary<string, WanWeight> _vectors = new(StringComparer.Ordinal);
        private readonly List<IntPtr> _owned = new();
        private readonly List<WanWeight> _all = new();

        public int Dim { get; }
        public int Layers { get; }
        public int Heads { get; }
        public int Ff { get; }

        /// <summary>DiT input channels (16 T2V, 36 A14B I2V, 48 TI2V-5B).</summary>
        public int InDim { get; }
        public int OutDim { get; }

        /// <summary>Features a token holds in and out (channels x 2 x 2).</summary>
        public int InTok => InDim * WanLayout.PatchH * WanLayout.PatchW;
        public int OutTok => OutDim * WanLayout.PatchH * WanLayout.PatchW;

        public WanLinear Patch, Text0, Text2, Time0, Time2, TimeProjection, Head;
        public WanWeight HeadModulation;
        public WanBlock[] Blocks;

        /// <summary>The GGUF the weights are bound from (the model's mapping; not owned).</summary>
        public GgufFile File => _gguf;

        /// <summary>Every weight leaf: the matrices and the vectors.</summary>
        public IReadOnlyList<WanWeight> All => _all;

        /// <summary>The matrices' and vectors' bytes, the device bytes a step's weights take.</summary>
        public long Bytes { get; }

        public WanDenoiserWeights(GgufFile gguf)
        {
            _gguf = gguf ?? throw new ArgumentNullException(nameof(gguf));
            try
            {
                int layers = 0;
                foreach (string name in gguf.Tensors.Keys)
                {
                    if (!name.StartsWith("blocks.", StringComparison.Ordinal)) continue;
                    int dot = name.IndexOf('.', 7);
                    if (dot > 7 && int.TryParse(name.AsSpan(7, dot - 7), out int idx)) layers = Math.Max(layers, idx + 1);
                }
                if (layers == 0) throw new InvalidDataException("Wan DiT GGUF has no 'blocks.N.*' tensors.");
                if (gguf.Tensors.ContainsKey("blocks.0.cross_attn.k_img.weight"))
                    throw new NotSupportedException(
                        "This Wan DiT is a Wan 2.1 image-to-video checkpoint (CLIP-conditioned k_img/v_img " +
                        "cross-attention), which TensorSharp does not support. For image-to-video use the " +
                        "Wan 2.2 models (Wan2.2-TI2V-5B or Wan2.2-I2V-A14B), which need no image encoder.");
                Layers = layers;
                Dim = (int)gguf.Tensors["blocks.0.self_attn.q.weight"].Shape[0];
                Heads = Dim / WanLayout.HeadDim;
                Ff = (int)gguf.Tensors["blocks.0.ffn.0.weight"].Shape[1];
                var patch = gguf.Tensors["patch_embedding.weight"];
                if (patch.Shape.Length < 5) throw new InvalidDataException("Wan DiT GGUF has no 5D patch_embedding.weight tensor.");
                InDim = (int)patch.Shape[3];
                OutDim = (int)(gguf.Tensors["head.head.weight"].Shape[1] / (WanLayout.PatchH * WanLayout.PatchW));

                Patch = new WanLinear(PatchMatrix(), VectorOrNull("patch_embedding.bias"));
                Text0 = Linear("text_embedding.0");
                Text2 = Linear("text_embedding.2");
                Time0 = Linear("time_embedding.0");
                Time2 = Linear("time_embedding.2");
                TimeProjection = Linear("time_projection.1");
                Head = Linear("head.head");
                HeadModulation = Vector("head.modulation");
                Blocks = new WanBlock[layers];
                for (int l = 0; l < layers; l++)
                {
                    string p = $"blocks.{l}.";
                    Blocks[l] = new WanBlock
                    {
                        Modulation = Vector(p + "modulation"),
                        SelfQ = Linear(p + "self_attn.q"), SelfK = Linear(p + "self_attn.k"),
                        SelfV = Linear(p + "self_attn.v"), SelfO = Linear(p + "self_attn.o"),
                        SelfNormQ = Vector(p + "self_attn.norm_q.weight"), SelfNormK = Vector(p + "self_attn.norm_k.weight"),
                        Norm3W = Vector(p + "norm3.weight"), Norm3B = Vector(p + "norm3.bias"),
                        CrossQ = Linear(p + "cross_attn.q"), CrossK = Linear(p + "cross_attn.k"),
                        CrossV = Linear(p + "cross_attn.v"), CrossO = Linear(p + "cross_attn.o"),
                        CrossNormQ = Vector(p + "cross_attn.norm_q.weight"), CrossNormK = Vector(p + "cross_attn.norm_k.weight"),
                        Ffn0 = Linear(p + "ffn.0"), Ffn2 = Linear(p + "ffn.2"),
                    };
                }
                long bytes = 0;
                foreach (WanWeight w in _all) bytes += w.Bytes;
                Bytes = bytes;
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>The 5-D patch-embedding conv [kw = 2, kh = 2, kd = 1, ic, oc] is, in memory, exactly the [ic kh kw, oc]
        /// product's weight over tokens whose in-feature index is kw + 2 kh + 4 ic (<see cref="WanLayout.Patchify"/>).</summary>
        private WanWeight PatchMatrix()
        {
            var info = _gguf.Tensors["patch_embedding.weight"];
            long inTok = 1;
            for (int i = 0; i + 1 < info.Shape.Length; i++) inTok *= (long)info.Shape[i];
            long oc = (long)info.Shape[^1];
            long blockSize = GgufFile.GetBlockSize(info.Type);
            if (blockSize > 1 && inTok % blockSize != 0)
                throw new NotSupportedException(
                    $"patch_embedding.weight is {info.Type} with block size {blockSize}, which does not divide " +
                    $"the {inTok}-wide patch rows; requantize the DiT with an F16/F32 patch embedding.");
            if (!_gguf.TryGetTensorDataPointer(info, out IntPtr p))
                throw new InvalidDataException("GGUF tensor 'patch_embedding.weight' has no data pointer.");
            return Add(new WanWeight((int)info.Type, inTok, oc, p, _gguf.GetTensorByteCount(info)));
        }

        private WanLinear Linear(string prefix) => new(Matrix(prefix + ".weight"), VectorOrNull(prefix + ".bias"));

        private WanWeight Matrix(string name)
        {
            var info = _gguf.Tensors[name];
            if (!_gguf.TryGetTensorDataPointer(info, out IntPtr p))
                throw new InvalidDataException($"GGUF tensor '{name}' has no data pointer.");
            long ne0 = (long)info.Shape[0];
            long ne1 = info.Shape.Length > 1 ? (long)info.Shape[1] : 1;
            return Add(new WanWeight((int)info.Type, ne0, ne1, p, _gguf.GetTensorByteCount(info)));
        }

        private WanWeight VectorOrNull(string name) => _gguf.Tensors.ContainsKey(name) ? Vector(name) : null;

        /// <summary>A stable F32 copy of a small tensor: the mapping's bytes for an F32 tensor, else dequantized once (the
        /// Wan 2.2 GGUFs store biases, norms and modulation as F16).</summary>
        private WanWeight Vector(string name)
        {
            if (_vectors.TryGetValue(name, out WanWeight known)) return known;
            var info = _gguf.Tensors[name];
            long n = info.NumElements;
            IntPtr data;
            if (info.Type == GgmlTensorType.F32)
            {
                if (!_gguf.TryGetTensorDataPointer(info, out data))
                    throw new InvalidDataException($"GGUF tensor '{name}' has no data pointer.");
            }
            else
            {
                long srcBytes = _gguf.GetTensorByteCount(info);
                data = Marshal.AllocHGlobal((IntPtr)(n * sizeof(float)));
                _owned.Add(data);
                IntPtr tmp = Marshal.AllocHGlobal((IntPtr)srcBytes);
                try
                {
                    _gguf.ReadTensorDataToNative(info, tmp, srcBytes);
                    NativeDequant.DequantizeToFloat32Native((int)info.Type, tmp, data, n);
                }
                finally { Marshal.FreeHGlobal(tmp); }
            }
            var w = Add(new WanWeight(GraphFormat.F32, n, 1, data, n * sizeof(float), Vector: true));
            _vectors[name] = w;
            return w;
        }

        private WanWeight Add(WanWeight w)
        {
            _all.Add(w);
            return w;
        }

        /// <summary>The F32 values of vector <paramref name="name"/> (a LoRA's bias or norm difference is added to a copy).</summary>
        internal float[] VectorValues(WanWeight vector)
        {
            var values = new float[vector.Ne0];
            Marshal.Copy(vector.Data, values, 0, values.Length);
            return values;
        }

        /// <summary>The DiT's vectors by GGUF name (a LoRA's difference tensors are keyed so).</summary>
        internal bool TryGetVector(string name, out WanWeight vector) => _vectors.TryGetValue(name, out vector);

        public void Dispose()
        {
            foreach (IntPtr p in _owned) Marshal.FreeHGlobal(p);
            _owned.Clear();
            _vectors.Clear();
            _all.Clear();
        }
    }
}
