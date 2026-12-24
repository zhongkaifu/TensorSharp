// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// ============================================================================
// Fused whole-VAE graph for Qwen-Image-2.1 (TSGgml_QwenVaeRun).
//
// The per-conv path (QwenImage21Vae / VaeReferenceMath) runs the VAE as a C# op
// chain where only the convs go to the device — each conv re-uploads its weights
// and the full feature map and downloads the result, and SiLU / channel-RMSNorm /
// nearest-upsample run as C# loops over the host arrays in between.
//
// This class emits the SAME topology as QwenImage21Vae's Encode21/Decode21 as a
// flat op list that the native kernel executes as ONE device-resident ggml graph:
// features never leave the GPU, weights are bound resident from stable unmanaged
// buffers (uploaded once, reused across encode/decode/edits), and every conv
// keeps F32 intermediates (Aux=1), because the 2.1 decoder exceeds the F16 range.
// Per call: one input upload, one compute, one sync, one output download.
//
// The op lists are resolution-independent (shapes flow from the input tensor),
// so one build serves every image size. A non-finite result falls back to the
// per-conv path.
//
// Each direction is built at its first use, and only then are its weights read:
// a text-to-image request never touches the encoder's 79 M values, and an encode
// does not wait for the decoder's 259 M. A weight is converted once, straight
// from the file into the unmanaged buffer the device binds (BF16 widened to F32
// as VaeWeights.Get widens it), the weights of a direction in parallel. Prepare
// builds a direction ahead of its first use, on any thread (host work only), so
// a pipeline can have the decoder's weights ready while the denoiser runs.
// ============================================================================
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using TensorSharp.GGML;

namespace TensorSharp.Models.QwenImage
{
    internal sealed class QwenImageVaeGraph : IDisposable, IGgmlHostMemoryOwner
    {
        private const int KConv = 0, KNorm = 1, KSilu = 2, KUp = 3, KSave = 4, KAdd = 5, KAttn = 6,
            KAverageDown21 = 7, KDuplicateUp21 = 8;
        private const int LatentChannels = 64;
        private const int PixelChannels = 4;   // RGBA
        private const int SpatialFactor = 16;

        /// <summary>One direction's op list and the weights it binds.</summary>
        private sealed class Side
        {
            public QwenVaeOp[] Ops;
            public QwenVaeWeightRef[] Weights;
        }

        private readonly object _gate = new();
        private readonly List<IntPtr> _allocs = new();
        private readonly VaeWeights _source;
        private Side _encoder, _decoder;
        private bool _encoderFailed, _decoderFailed;
        private bool _disposed;

        private QwenImageVaeGraph(VaeWeights w) => _source = w;

        /// <summary>The graph over <paramref name="w"/>'s weights. Nothing is read yet: each direction is built at its
        /// first use (or by <see cref="Prepare"/>).</summary>
        public static QwenImageVaeGraph TryBuild(VaeWeights w) => new QwenImageVaeGraph(w ?? throw new ArgumentNullException(nameof(w)));

        /// <summary>Builds a direction's op list and reads its weights now (host work only: no device call), so its first
        /// run does not wait for them. Any thread; a direction is built once. False where the build failed (that direction
        /// then runs per convolution).</summary>
        public bool Prepare(bool decoder) => SideFor(decoder) != null;

        private Side SideFor(bool decoder)
        {
            lock (_gate)
            {
                if (_disposed) return null;
                if (decoder ? _decoderFailed : _encoderFailed) return null;
                Side side = decoder ? _decoder : _encoder;
                if (side != null) return side;
                try
                {
                    side = Build(_source, decoder);
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"  [vae-fused] {(decoder ? "decoder" : "encoder")} build failed, using per-conv path: {ex.Message}");
                    if (decoder) _decoderFailed = true; else _encoderFailed = true;
                    return null;
                }
                if (decoder) _decoder = side; else _encoder = side;
                return side;
            }
        }

        public unsafe bool TryEncode(float[] chw, int H, int W, out float[] z32, out int lh, out int lw)
        {
            lh = H / SpatialFactor; lw = W / SpatialFactor;
            z32 = null;
            if (H % SpatialFactor != 0 || W % SpatialFactor != 0) return false;
            Side side = SideFor(decoder: false);
            if (side == null) return false;
            var outp = new float[2L * LatentChannels * lh * lw];
            if (!Ran(Run(side, chw, W, H, PixelChannels, outp), decoder: false) || !Finite21(outp)) return false;
            z32 = outp;
            return true;
        }

        public unsafe bool TryDecode(float[] latent, int lh, int lw, out float[] rgb, out int H, out int W)
        {
            H = lh * SpatialFactor; W = lw * SpatialFactor;
            rgb = null;
            Side side = SideFor(decoder: true);
            if (side == null) return false;
            var outp = new float[(long)PixelChannels * H * W];
            if (!Ran(Run(side, latent, lw, lh, LatentChannels, outp), decoder: true) || !Finite21(outp)) return false;
            rgb = outp;
            return true;
        }

        private unsafe bool Run(Side side, float[] input, int inW, int inH, int inC, float[] output)
        {
            fixed (float* ip = input, op = output)
            fixed (QwenVaeOp* opsPtr = side.Ops)
            fixed (QwenVaeWeightRef* wPtr = side.Weights)
            {
                var a = new QwenVaeArgs
                {
                    Input = (IntPtr)ip, InW = inW, InH = inH, InC = inC,
                    Output = (IntPtr)op, OutLen = output.LongLength,
                    Ops = (IntPtr)opsPtr, NumOps = side.Ops.Length,
                    Weights = (IntPtr)wPtr, NumWeights = side.Weights.Length,
                    StructBytes = Marshal.SizeOf<QwenVaeArgs>(),
                };
                return GgmlBasicOps.TryQwenVaeRun(in a);
            }
        }

        /// <summary>Names why the device declined a direction's graph (an allocation it could not make at this size, an
        /// op it does not run), once a direction: the per-convolution path then runs, several times slower, and nothing
        /// else would say so.</summary>
        private bool Ran(bool ran, bool decoder)
        {
            if (ran) return true;
            ref bool told = ref decoder ? ref _toldDecoder : ref _toldEncoder;
            if (!told)
                Console.WriteLine($"  [vae-fused] the device declined the {(decoder ? "decoder" : "encoder")} graph (" +
                    GgmlBasicOps.LastNativeError("no native error") + "); using the per-conv path.");
            told = true;
            return false;
        }

        private bool _toldDecoder, _toldEncoder;

        private bool Finite21(float[] values)
        {
            if (!Array.Exists(values, v => !float.IsFinite(v))) return true;
            Console.WriteLine("  [vae-fused] non-finite output, retrying the per-conv path.");
            return false;
        }

        // ---- build ------------------------------------------------------------

        /// <summary>One direction's ops (the same lists, op for op, the two-direction build made) and its weights, read once
        /// each into unmanaged buffers, in parallel.</summary>
        private unsafe Side Build(VaeWeights w, bool decoder)
        {
            // A weight is registered by what to read (the build's order gives the ops their indices) and read afterwards.
            var pending = new List<(string Name, long Elements, float[] Values)>();

            // A tensor read from the file as it is.
            int Reg(string name)
            {
                pending.Add((name, w.Elements(name), null));
                return pending.Count - 1;
            }
            // Values made here (a temporal slice).
            int RegValues(float[] data)
            {
                pending.Add((null, data.LongLength, data));
                return pending.Count - 1;
            }
            // Causal Conv3d on T=1 uses only the last temporal slice (kd = KD-1) of the
            // 5D (oc,ic,kd,kh,kw) weight — same slicing as VaeReferenceMath.LastTemporalSlice
            // (which the managed decoder reads once per layer through VaeWeights.KernelSlice / PackedKernel).
            int RegSlice(string name, int OC, int IC, int KD, int KH, int KW)
            {
                if (KD == 1) return Reg(name);
                float[] w5d = w.Get(name);
                var slice = new float[(long)OC * IC * KH * KW];
                int khw = KH * KW, kdhw = KD * KH * KW;
                Parallel.For(0, OC, oc =>
                {
                    for (int ic = 0; ic < IC; ic++)
                    {
                        long src = ((long)oc * IC + ic) * kdhw + (long)(KD - 1) * khw;
                        long dst = ((long)oc * IC + ic) * khw;
                        Array.Copy(w5d, src, slice, dst, khw);
                    }
                });
                return RegValues(slice);
            }

            List<QwenVaeOp> ops = null;
            // Every conv keeps F32 intermediates (Aux=1): the 2.1 decoder's activations
            // exceed the F16 range before its final norm.
            void Emit(int kind, int wi = -1, int bi = -1, int oc = 0, int ic = 0, int kh = 0, int kw = 0,
                      int sh = 1, int sw = 1, int pt = 0, int pb = 0, int pl = 0, int pr = 0,
                      int src = 0, int dst = 0, int aux = 0) =>
                ops.Add(new QwenVaeOp { Kind = kind, W = wi, B = bi, Oc = oc, Ic = ic, Kh = kh, Kw = kw,
                                        Sh = sh, Sw = sw, Pt = pt, Pb = pb, Pl = pl, Pr = pr,
                                        Src = src, Dst = dst, Aux = kind == KConv ? 1 : aux });

            void Norm(string gammaName) => Emit(KNorm, Reg(gammaName));
            void Silu() => Emit(KSilu);

            void AttentionBlock(string prefix, int c)
            {
                Emit(KSave, src: 0, dst: 1);
                Norm(prefix + ".norm.gamma");
                Emit(KConv, Reg(prefix + ".to_qkv.weight"), Reg(prefix + ".to_qkv.bias"), 3 * c, c, 1, 1);
                Emit(KAttn, oc: c);
                Emit(KConv, Reg(prefix + ".proj.weight"), Reg(prefix + ".proj.bias"), c, c, 1, 1);
                Emit(KAdd, src: 0, dst: 0, aux: 1);
            }
            void Conv21(string prefix, int pad, int src = 0, int dst = 0, int stride = 1, bool endPad = false)
            {
                var shape = w.Shape(prefix + ".weight");
                int oc = (int)shape[0], ic = (int)shape[1], kh = (int)shape[^2], kw = (int)shape[^1];
                int kd = shape.Length == 5 ? (int)shape[2] : 1;
                Emit(KConv, RegSlice(prefix + ".weight", oc, ic, kd, kh, kw), Reg(prefix + ".bias"),
                    oc, ic, kh, kw, sh: stride, sw: stride, pt: pad, pb: endPad ? 1 : pad,
                    pl: pad, pr: endPad ? 1 : pad, src: src, dst: dst);
            }
            void Residual21(string prefix)
            {
                if (w.Has(prefix + ".shortcut.weight")) Conv21(prefix + ".shortcut", 0, dst: 1);
                else Emit(KSave, dst: 1);
                Norm(prefix + ".residual.0.gamma"); Silu();
                Conv21(prefix + ".residual.2", 1);
                Norm(prefix + ".residual.3.gamma"); Silu();
                Conv21(prefix + ".residual.6", 1);
                Emit(KAdd, aux: 1);
            }
            void Mid21(string prefix)
            {
                Residual21(prefix + ".0");
                AttentionBlock(prefix + ".1", checked((int)w.Elements(prefix + ".1.norm.gamma")));
                Residual21(prefix + ".2");
            }

            ops = new List<QwenVaeOp>();
            if (!decoder)
            {
                // ---- encoder (mirrors VaeReferenceMath.Encode21 after pixel normalize) ----
                Conv21("encoder.conv1", 1);
                for (int stage = 0; stage < 5; ++stage)
                {
                    string prefix = $"encoder.downsamples.{stage}.downsamples";
                    // The stage's width (96, 192, 384, 768, 768 in the release), read from its first convolution.
                    int stageChannels = checked((int)w.Shape(prefix + ".0.residual.2.weight")[0]);
                    Emit(KAverageDown21, oc: stageChannels, kh: stage is >= 1 and <= 3 ? 2 : 1,
                        kw: stage < 4 ? 2 : 1, dst: 2);
                    Residual21(prefix + ".0"); Residual21(prefix + ".1");
                    if (stage < 4) Conv21(prefix + ".2.resample.1", 0, stride: 2, endPad: true);
                    Emit(KAdd, aux: 2);
                }
                Mid21("encoder.middle");
                Norm("encoder.head.0.gamma"); Silu();
                Conv21("encoder.head.2", 1); Conv21("conv1", 0);
            }
            else
            {
                // ---- decoder (mirrors VaeReferenceMath.Decode21 before the [-1,1]->[0,1] map) ----
                Conv21("conv2", 0); Conv21("decoder.conv1", 1);
                Mid21("decoder.middle");
                for (int stage = 0; stage < 5; ++stage)
                {
                    string prefix = $"decoder.upsamples.{stage}.upsamples";
                    // The stage's width (1152, 1152, 576, 288, 144 in the release), read from its first convolution.
                    int stageChannels = checked((int)w.Shape(prefix + ".0.residual.2.weight")[0]);
                    if (stage < 4) Emit(KDuplicateUp21, oc: stageChannels, kh: stage < 3 ? 2 : 1, kw: 2, dst: 2);
                    for (int j = 0; j < 3; ++j) Residual21(prefix + $".{j}");
                    if (stage < 4)
                    {
                        Emit(KUp); Conv21(prefix + ".3.resample.1", 1);
                        Emit(KAdd, aux: 2);
                    }
                }
                Norm("decoder.head.0.gamma"); Silu(); Conv21("decoder.head.2", 1);
            }

            // ---- the weights: one unmanaged buffer each, filled in parallel (the conversions are independent, and the file
            // reads straight into them). A failed read frees what this build allocated.
            var refs = new QwenVaeWeightRef[pending.Count];
            var mine = new List<IntPtr>(pending.Count);
            try
            {
                for (int i = 0; i < pending.Count; i++)
                {
                    long bytes = pending[i].Elements * sizeof(float);
                    IntPtr p = Marshal.AllocHGlobal((IntPtr)bytes);
                    mine.Add(p);
                    refs[i] = new QwenVaeWeightRef { Data = p, Bytes = bytes };
                }
                Parallel.For(0, pending.Count, i =>
                {
                    var (name, elements, values) = pending[i];
                    if (values != null) Marshal.Copy(values, 0, refs[i].Data, values.Length);
                    else w.Read(name, (float*)refs[i].Data, elements);
                });
            }
            catch
            {
                foreach (IntPtr p in mine) Marshal.FreeHGlobal(p);
                throw;
            }
            _allocs.AddRange(mine);
            return new Side { Ops = ops.ToArray(), Weights = refs };
        }

        /// <summary>The weight copies this graph allocated (their device copies are keyed by them).</summary>
        void IGgmlHostMemoryOwner.CollectHostMemory(System.Collections.Generic.List<(IntPtr Base, long Length)> ranges,
            System.Collections.Generic.List<IntPtr> keys)
        {
            lock (_gate) keys.AddRange(_allocs);
        }

        public void Dispose()
        {
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                foreach (var p in _allocs)
                {
                    GgmlBasicOps.InvalidateHostBuffer(p);
                    Marshal.FreeHGlobal(p);
                }
                _allocs.Clear();
                _encoder = _decoder = null;
            }
        }
    }
}
