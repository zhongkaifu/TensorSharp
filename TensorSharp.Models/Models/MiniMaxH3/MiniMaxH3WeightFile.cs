// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The file a MiniMax-H3 denoiser is read from: a GGUF, as the video denoisers ship
// (unsloth/MiniMax-H3-GGUF), or a safetensors file in the original tensor names, as
// MiniMax-H3-Image ships (Comfy-Org/MiniMax-H3-Image, minimax_h3_image_pruned_bf16).
// Both expose one tensor table in GGUF terms (ne-order shapes, ggml types) and a
// pointer into the mapping, so the DiT binds either the same way.
//
// A quantized ComfyUI release (minimax_h3_image_pruned_int8_convrot, the W4A8 / W6A8 files) is a safetensors file whose
// block projections are rotated INT8 rows (ComfyQuantizedSafetensors): each is exposed as an I8 tensor [in, out] whose
// pointer is its int8 rows, and RotatedInt8 names its scales and rotation, which the denoiser registers with the GGML
// backend (GgmlInt8Rot.RegisterCodes) so that its products run as the int8 form (--diffusion-products int8's arithmetic).
using System;
using System.Collections.Generic;
using System.IO;
using TensorSharp.Runtime;

namespace TensorSharp.Models.MiniMaxH3
{
    internal sealed class MiniMaxH3WeightFile : IDisposable
    {
        private readonly SafetensorsFile _safetensors;
        private readonly Dictionary<string, GgufTensorInfo> _tensors;
        private readonly Dictionary<string, SafetensorTensorInfo> _safetensorsInfo;
        private readonly ComfyQuantizedSafetensors _quantized;

        /// <summary>The GGUF, or null when the weights are a safetensors file.</summary>
        public GgufFile Gguf { get; }
        public string Path { get; }

        /// <summary>Every tensor in ggml terms: the shape in ne order (contraction dim first)
        /// and the ggml type of the stored data.</summary>
        public IReadOnlyDictionary<string, GgufTensorInfo> Tensors => Gguf != null ? Gguf.Tensors : _tensors;

        /// <summary>The safetensors <c>__metadata__</c> map, empty for a GGUF.</summary>
        public IReadOnlyDictionary<string, string> SafetensorsMetadata =>
            _safetensors?.Metadata ?? (IReadOnlyDictionary<string, string>)new Dictionary<string, string>();

        /// <summary>The projections the file stores as rotated INT8 rows (a quantized ComfyUI release), by tensor name; empty
        /// for a GGUF or a float safetensors file. Each is also in <see cref="Tensors"/> as an I8 tensor [in, out].</summary>
        public IReadOnlyDictionary<string, RotatedInt8Weight> RotatedInt8 =>
            _quantized?.Weights ?? (IReadOnlyDictionary<string, RotatedInt8Weight>)new Dictionary<string, RotatedInt8Weight>();

        public static bool IsSafetensors(string path) =>
            path != null && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);

        public MiniMaxH3WeightFile(string path) : this(path, headerOnly: false) { }

        /// <param name="headerOnly">True for a probe of the tensor table (a model's checks before it loads anything): the rows
        /// of a quantized release's grouped modules (W4A8, W6A8 ...) are not decoded, so its <see cref="RotatedInt8"/> entries
        /// may hold null rows.</param>
        public MiniMaxH3WeightFile(string path, bool headerOnly)
        {
            Path = path ?? throw new ArgumentNullException(nameof(path));
            if (!IsSafetensors(path))
            {
                Gguf = new GgufFile(path);
                return;
            }

            _safetensors = new SafetensorsFile(path);
            try
            {
                _tensors = new Dictionary<string, GgufTensorInfo>(StringComparer.Ordinal);
                _safetensorsInfo = new Dictionary<string, SafetensorTensorInfo>(StringComparer.Ordinal);
                if (ComfyQuantizedSafetensors.IsQuantized(_safetensors)) _quantized = new ComfyQuantizedSafetensors(_safetensors, decode: !headerOnly);
                foreach (var (name, info) in _safetensors.Tensors)
                {
                    if (_quantized != null)
                    {
                        if (_quantized.Weights.TryGetValue(name, out RotatedInt8Weight rows))
                        {
                            _tensors[name] = new GgufTensorInfo
                            {
                                Name = name,
                                Shape = new[] { (ulong)rows.In, (ulong)rows.Out },
                                Type = GgmlTensorType.I8,
                                Offset = (ulong)info.Begin,
                            };
                            continue;
                        }
                        if (ComfyQuantizedSafetensors.IsSideTensor(name)) continue;
                    }
                    GgmlTensorType type;
                    switch (info.Dtype)
                    {
                        case SafetensorDtype.F32: type = GgmlTensorType.F32; break;
                        case SafetensorDtype.F16: type = GgmlTensorType.F16; break;
                        case SafetensorDtype.BF16: type = GgmlTensorType.BF16; break;
                        default:
                            // ComfyUI's own quantized repacks (int8 + convrot scales, fp8) store
                            // the projections in formats ggml has no type for. Their U8 side
                            // tensors (an attention config per block) are not weights and are skipped.
                            if (info.Dtype != SafetensorDtype.U8 && name.EndsWith(".weight", StringComparison.Ordinal))
                                throw new NotSupportedException(
                                    $"'{System.IO.Path.GetFileName(path)}' stores '{name}' as {info.Dtype}, a ComfyUI-specific " +
                                    "quantization TensorSharp does not read. Use an INT8 ConvRot, W4A8 or W6A8 release, the bf16 " +
                                    "safetensors release (e.g. minimax_h3_image_pruned_bf16.safetensors) or a GGUF.");
                            continue;
                    }
                    var shape = new ulong[info.Shape.Length];
                    for (int i = 0; i < shape.Length; i++)
                        shape[i] = (ulong)info.Shape[info.Shape.Length - 1 - i];
                    _tensors[name] = new GgufTensorInfo
                    {
                        Name = name,
                        Shape = shape,
                        Type = type,
                        Offset = (ulong)info.Begin,
                    };
                    _safetensorsInfo[name] = info;
                }
            }
            catch
            {
                _quantized?.Dispose();
                _safetensors.Dispose();
                throw;
            }
        }

        public bool TryGetTensorDataPointer(GgufTensorInfo info, out IntPtr pointer)
        {
            if (Gguf != null) return Gguf.TryGetTensorDataPointer(info, out pointer);
            pointer = IntPtr.Zero;
            if (info != null && _quantized != null && _quantized.Weights.TryGetValue(info.Name, out RotatedInt8Weight rows))
            {
                pointer = rows.Codes;
                return true;
            }
            return info != null && _safetensorsInfo.TryGetValue(info.Name, out var st)
                   && _safetensors.TryGetTensorDataPointer(st, out pointer);
        }

        /// <summary>The mappings behind the tensor pointers, for the native direct reads.</summary>
        public IReadOnlyList<(IntPtr Base, long Length, string Path)> MappedRegions()
        {
            if (Gguf != null) return Gguf.MappedRegions();
            var (address, length) = _safetensors.MappedRegion();
            return new[] { (address, length, Path) };
        }

        public void Dispose()
        {
            Gguf?.Dispose();
            _quantized?.Dispose();
            _safetensors?.Dispose();
        }
    }
}
