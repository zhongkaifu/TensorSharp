// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Buffers.Binary;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using TensorSharp.Runtime;

namespace TensorSharp.Models;

internal sealed partial class Qwen4HuggingFaceCheckpoint
{
    private void PlanMixer(string destination, string source, bool block)
    {
        AddNorm(destination + "norm.weight", source + "hc_norm.weight");
        AddOriginal(destination + "down.weight", source + "input_mix_weight_down.weight");
        AddOriginal(destination + "up.weight", source + "input_mix_weight_up.weight");
        if (block) AddOriginal(destination + "inject.weight", source + "block_inject_weight.weight");
    }

    private void PlanLayer(string destination, string source, bool recurrent)
    {
        PlanMixer(destination + "hc_attn_", source + "attn_hyper_connection.", block: true);
        PlanMixer(destination + "hc_ffn_", source + "mlp_hyper_connection.", block: true);

        AddOriginal(destination + "ffn_gate_inp.weight", source + "mlp.gate.weight");
        var sharedGate = Get(source + "mlp.shared_expert_gate.weight");
        RequireShape(sharedGate.Info, 1, _hidden);
        // The shared expert reads this as a scalar gate vector, which loads into the runtime's F32 weight table.
        AddMapped(destination + "ffn_gate_inp_shexp.weight", sharedGate, GetFloatType(sharedGate.Info),
            new[] { (ulong)_hidden });
        foreach (string projection in new[] { "gate", "up", "down" })
            AddOriginal(destination + $"ffn_{projection}_shexp.weight", source + $"mlp.shared_expert.{projection}_proj.weight");
        PlanExperts(destination, source + "mlp.experts.");

        if (recurrent)
            PlanRecurrent(destination, source + "linear_attn.");
        else
            PlanAttention(destination, source + "self_attn.");
    }

    private void PlanRecurrent(string destination, string source)
    {
        int qkRows = checked(2 * _keyHeads * _keyHeadDim);
        AddNorm(destination + "ssm_norm.weight", source + "norm.weight", addOne: false);
        AddReordered(destination + "attn_qkv.weight", source + "in_proj_qkv.weight", qkRows, _valueHeadDim);
        AddReordered(destination + "attn_gate.weight", source + "in_proj_z.weight", 0, _valueHeadDim);
        AddReordered(destination + "ssm_alpha.weight", source + "in_proj_a.weight", 0, 1);
        AddReordered(destination + "ssm_beta.weight", source + "in_proj_b.weight", 0, 1);
        AddReordered(destination + "ssm_dt.bias", source + "dt_bias", 0, 1);
        AddReordered(destination + "ssm_conv1d.weight", source + "conv1d.weight", qkRows, _valueHeadDim, convolution: true);
        AddReordered(destination + "ssm_out.weight", source + "out_proj.weight", 0, _valueHeadDim, columns: true);

        var decay = Get(source + "A_log");
        RequireShape(decay.Info, _valueHeads);
        AddDerived(destination + "ssm_a", GgmlTensorType.F32, Shape(decay.Info), stream =>
        {
            float[] logValues = decay.File.ReadFloat32(decay.Info.Name);
            var values = new float[_valueHeads];
            for (int i = 0; i < values.Length; i++) values[i] = -MathF.Exp(logValues[ReorderedValueIndex(i, 1)]);
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
        });
    }

    private void PlanAttention(string destination, string source)
    {
        foreach (string kind in new[] { "q", "k", "v" })
            AddOriginal(destination + $"attn_{kind}.weight", source + $"{kind}_proj.weight");
        AddOriginal(destination + "attn_output.weight", source + "o_proj.weight");
        AddNorm(destination + "attn_q_norm.weight", source + "q_norm.weight");
        AddNorm(destination + "attn_k_norm.weight", source + "k_norm.weight");
        AddNorm(destination + "indexer.q_norm.weight", source + "indexer.q_layernorm.weight");
        AddNorm(destination + "indexer.k_norm.weight", source + "indexer.k_layernorm.weight");
        var index = Get(source + "indexer.index_qk_proj.weight");
        int queryRows = checked(_indexHeads * _indexDim);
        RequireShape(index.Info, queryRows + _indexDim, _hidden);
        GgmlTensorType type = GetFloatType(index.Info);
        long queryBytes = checked(index.Info.ByteCount * queryRows / index.Info.Shape[0]);
        AddMapped(destination + "indexer.q_proj.weight", index, type, new[] { (ulong)_hidden, (ulong)queryRows });
        AddMapped(destination + "indexer.k_proj.weight", index, type, new[] { (ulong)_hidden, (ulong)_indexDim }, queryBytes);
    }

    private void PlanExperts(string destination, string source)
    {
        if (_modelOpt && _weights.HasTensor(source + "0.gate_proj.weight"))
        {
            foreach (string projection in new[] { "gate", "up", "down" })
                PlanModelOptExperts(destination + $"ffn_{projection}_exps", source, projection);
            return;
        }

        var down = Get(source + "down_proj");
        RequireShape(down.Info, _experts, _hidden, _expertWidth);
        AddMapped(destination + "ffn_down_exps.weight", down, GetFloatType(down.Info), Shape(down.Info));
        var gateUp = Get(source + "gate_up_proj");
        RequireShape(gateUp.Info, _experts, 2L * _expertWidth, _hidden);
        GgmlTensorType type = GetFloatType(gateUp.Info);
        ulong[] shape = { (ulong)_hidden, (ulong)_expertWidth, (ulong)_experts };
        int partBytes = checked((int)(gateUp.Info.ByteCount / (2L * _experts)));
        for (int half = 0; half < 2; half++)
        {
            int part = half;
            string kind = half == 0 ? "gate" : "up";
            AddDerived(destination + $"ffn_{kind}_exps.weight", type, shape, stream =>
            {
                for (int expert = 0; expert < _experts; expert++)
                    stream.Write(Raw(gateUp, partBytes * (2L * expert + part), partBytes));
            });
        }
    }

    private void PlanModelOptExperts(string destination, string source, string projection)
    {
        bool down = projection == "down";
        int columns = down ? _expertWidth : _hidden;
        int rows = down ? _hidden : _expertWidth;
        if (columns % Qwen4ModelOptNvfp4.ValuesPerBlock != 0)
            throw new InvalidDataException("A Qwen4 NVFP4 expert column count must be a multiple of 64.");
        var tensors = new ((SafetensorsFile File, SafetensorTensorInfo Info) Packed,
            (SafetensorsFile File, SafetensorTensorInfo Info) Scale)[_experts];
        var outer = new float[_experts];
        for (int expert = 0; expert < _experts; expert++)
        {
            string prefix = source + $"{expert}.{projection}_proj.";
            var packed = Get(prefix + "weight");
            var scale = Get(prefix + "weight_scale");
            RequireShape(packed.Info, rows, columns / 2);
            RequireShape(scale.Info, rows, columns / 16);
            if (packed.Info.Dtype != SafetensorDtype.U8 || scale.Info.Dtype != SafetensorDtype.F8_E4M3)
                throw new InvalidDataException($"Qwen4 NVFP4 expert {prefix} requires U8 weights and E4M3 block scales.");
            tensors[expert] = (packed, scale);
            outer[expert] = ReadScale(prefix + "weight_scale_2");
        }
        ulong[] shape = { (ulong)columns, (ulong)rows, (ulong)_experts };
        AddDerived(destination + ".weight", GgmlTensorType.NVFP4, shape, stream =>
        {
            int bytes = checked(rows * (columns / Qwen4ModelOptNvfp4.ValuesPerBlock) * Qwen4ModelOptNvfp4.BytesPerBlock);
            var repacked = new byte[bytes];
            foreach (var (packed, scale) in tensors)
            {
                Qwen4ModelOptNvfp4.Pack(Raw(packed), Raw(scale), repacked);
                stream.Write(repacked);
            }
        });
        AddDerived(destination + ".scale", GgmlTensorType.F32, new[] { (ulong)_experts },
            stream => stream.Write(MemoryMarshal.AsBytes(outer.AsSpan())));
    }

    private void AddDraftProjection(string destination)
    {
        var embedding = Get("mtp.fc_embedding.weight");
        var hidden = Get("mtp.fc_hidden.weight");
        RequireShape(embedding.Info, _hidden, _hidden);
        RequireShape(hidden.Info, _hidden, _hidden);
        GgmlTensorType type = GetFloatType(embedding.Info);
        if (GetFloatType(hidden.Info) != type)
            throw new InvalidDataException("Qwen4 MTP projections must have the same dtype.");
        int rowBytes = checked((int)(embedding.Info.ByteCount / _hidden));
        AddDerived(destination, type, new[] { (ulong)_hidden * 2, (ulong)_hidden }, stream =>
        {
            for (int row = 0; row < _hidden; row++)
            {
                stream.Write(Raw(embedding, (long)row * rowBytes, rowBytes));
                stream.Write(Raw(hidden, (long)row * rowBytes, rowBytes));
            }
        });
    }

    private void AddReordered(string name, string source, int prefix, int headDim, bool convolution = false, bool columns = false)
    {
        var tensor = Get(source);
        GgmlTensorType type = GetFloatType(tensor.Info);
        ulong[] shape = convolution ? SqueezeConv(tensor.Info) : Shape(tensor.Info);
        if (columns && shape.Length != 2)
            throw new InvalidDataException($"Qwen4 tensor '{source}' must be a matrix.");
        int axis = columns ? 0 : shape.Length - 1;
        if (shape[axis] != (ulong)checked(prefix + _valueHeads * headDim))
            throw new InvalidDataException($"Qwen4 tensor '{source}' has the wrong value head dimension.");
        if (_keyHeads == _valueHeads)
        {
            AddMapped(name, tensor, type, shape);
            return;
        }
        AddDerived(name, type, shape, stream =>
        {
            if (!columns)
            {
                int rowBytes = checked((int)(tensor.Info.ByteCount / (long)shape[axis]));
                stream.Write(Raw(tensor, 0, checked(prefix * rowBytes)));
                for (int head = 0; head < _valueHeads; head++)
                    stream.Write(Raw(tensor, (long)(prefix + ReorderedValueIndex(head * headDim, headDim)) * rowBytes,
                        checked(headDim * rowBytes)));
            }
            else
            {
                int bytesPerElement = checked((int)GgufFile.GetTypeSize(type));
                int rowBytes = checked((int)shape[0] * bytesPerElement);
                int headBytes = checked(headDim * bytesPerElement);
                var row = new byte[rowBytes];
                for (long i = 0; i < (long)shape[1]; i++)
                {
                    var input = Raw(tensor, i * rowBytes, rowBytes);
                    for (int head = 0; head < _valueHeads; head++)
                        input.Slice(ReorderedValueIndex(head * headDim, headDim) * bytesPerElement, headBytes)
                            .CopyTo(row.AsSpan(head * headBytes, headBytes));
                    stream.Write(row);
                }
            }
        });
    }

    // HF stores V heads grouped by their K head. The decoder broadcasts K by tiling.
    private int ReorderedValueIndex(int index, int headDim)
    {
        int head = index / headDim;
        int headsPerKey = _valueHeads / _keyHeads;
        int sourceHead = (head % _keyHeads) * headsPerKey + head / _keyHeads;
        return sourceHead * headDim + index % headDim;
    }

    private void AddNorm(string name, string source, bool addOne = true)
    {
        var tensor = Get(source);
        _ = GetFloatType(tensor.Info);
        if (!addOne)
        {
            AddMapped(name, tensor, GetFloatType(tensor.Info), Shape(tensor.Info));
            return;
        }
        if (tensor.Info.Shape.Length != 1)
            throw new InvalidDataException($"Qwen4 norm '{source}' must be a vector.");
        AddDerived(name, GgmlTensorType.F32, Shape(tensor.Info), stream =>
        {
            float[] values = tensor.File.ReadFloat32(tensor.Info.Name);
            for (int i = 0; i < values.Length; i++) values[i] += 1f;
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
        });
    }

    private (SafetensorsFile File, SafetensorTensorInfo Info) Get(string name)
        => _weights.TensorOwners.TryGetValue(name, out var file)
            ? (file, file.GetInfo(name))
            : throw new InvalidDataException($"Required Qwen4 tensor '{name}' is missing.");

    private void AddOriginal(string name, string source)
    {
        var tensor = Get(source);
        AddMapped(name, tensor, GetFloatType(tensor.Info), Shape(tensor.Info));
    }

    private void AddMapped(string name, (SafetensorsFile File, SafetensorTensorInfo Info) tensor,
        GgmlTensorType type, ulong[] shape, long offset = 0)
    {
        var info = new GgufTensorInfo
        {
            Name = name,
            Type = type,
            Shape = shape,
            Offset = checked((ulong)(tensor.File.DataOffset + tensor.Info.Begin + offset)),
        };
        if (offset < 0 || ByteCount(type, shape) > tensor.Info.ByteCount - offset)
            throw new InvalidDataException($"Qwen4 tensor view '{name}' extends beyond '{tensor.Info.Name}'.");
        _views.Add((tensor.File.Path, info));
    }

    private void AddDerived(string name, GgmlTensorType type, ulong[] shape, Action<Stream> write)
    {
        _derivedBytes = checked((_derivedBytes + 63) / 64 * 64);
        var info = new GgufTensorInfo { Name = name, Type = type, Shape = shape, Offset = (ulong)_derivedBytes };
        _derived.Add((info, write));
        _derivedBytes = checked(_derivedBytes + ByteCount(type, shape));
    }

    private static long ByteCount(GgmlTensorType type, ulong[] shape)
    {
        long block = GgufFile.GetBlockSize(type);
        if (shape.Length == 0 || shape[0] == 0 || shape[0] % (ulong)block != 0)
            throw new InvalidDataException($"Unsupported {type} tensor geometry.");
        long bytes = checked((long)shape[0] / block * GgufFile.GetTypeSize(type));
        for (int axis = 1; axis < shape.Length; axis++) bytes = checked(bytes * (long)shape[axis]);
        if (bytes == 0) throw new InvalidDataException("A Qwen4 weight tensor must not be empty.");
        return bytes;
    }

    private static GgmlTensorType GetFloatType(SafetensorTensorInfo info) => info.Dtype switch
    {
        SafetensorDtype.F32 => GgmlTensorType.F32,
        SafetensorDtype.F16 => GgmlTensorType.F16,
        SafetensorDtype.BF16 => GgmlTensorType.BF16,
        _ => throw new NotSupportedException($"Unsupported Qwen4 tensor dtype {info.Dtype} on '{info.Name}'."),
    };

    private static ulong[] Shape(SafetensorTensorInfo info) =>
        info.Shape.Reverse().Select(dimension => checked((ulong)dimension)).ToArray();

    private static ulong[] SqueezeConv(SafetensorTensorInfo info)
    {
        if (info.Shape.Length != 3 || info.Shape[1] != 1)
            throw new InvalidDataException($"Qwen4 convolution '{info.Name}' must have shape [channels, 1, taps].");
        return new[] { checked((ulong)info.Shape[2]), checked((ulong)info.Shape[0]) };
    }

    private static void RequireShape(SafetensorTensorInfo info, params long[] shape)
    {
        if (!info.Shape.AsSpan().SequenceEqual(shape))
            throw new InvalidDataException($"Qwen4 tensor '{info.Name}' has shape [{string.Join(", ", info.Shape)}], " +
                $"expected [{string.Join(", ", shape)}].");
    }

    private static ReadOnlySpan<byte> Raw((SafetensorsFile File, SafetensorTensorInfo Info) tensor)
        => Raw(tensor, 0, checked((int)tensor.Info.ByteCount));

    private static unsafe ReadOnlySpan<byte> Raw((SafetensorsFile File, SafetensorTensorInfo Info) tensor, long offset, int size)
    {
        tensor.File.TryGetTensorDataPointer(tensor.Info, out var pointer);
        return new ReadOnlySpan<byte>((byte*)pointer + offset, size);
    }

    private string WriteDerivedWeights(string directory)
    {
        if (_derived.Count == 0) return null;
        // The source snapshot stays read-only. Quantized experts have to be interleaved
        // and reordered constants have to be materialized; other weights remain mapped
        // from the original safetensors files.
        string storage = Environment.GetEnvironmentVariable("TENSORSHARP_HF_CACHE")
            ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "TensorSharp", "huggingface");
        Directory.CreateDirectory(storage);
        using var key = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        key.AppendData(Encoding.UTF8.GetBytes("Qwen4 safetensors derived layout v1\n" + directory + "\n"));
        key.AppendData(File.ReadAllBytes(Path.Combine(directory, "config.json")));
        Span<byte> fingerprint = stackalloc byte[16];
        foreach (var file in _weights.Files)
        {
            var identity = File.ResolveLinkTarget(file.Path, returnFinalTarget: true) ?? new FileInfo(file.Path);
            key.AppendData(Encoding.UTF8.GetBytes(identity.FullName + "\n"));
            BinaryPrimitives.WriteInt64LittleEndian(fingerprint, ((FileInfo)identity).Length);
            BinaryPrimitives.WriteInt64LittleEndian(fingerprint[8..], identity.LastWriteTimeUtc.Ticks);
            key.AppendData(fingerprint);
        }
        string digest = Convert.ToHexStringLower(key.GetHashAndReset());
        string path = Path.Combine(Path.GetFullPath(storage), $"qwen4-{digest}.weights");
        if (Complete(path)) return path;

        using var writer = new Mutex(initiallyOwned: false, "TensorSharp.Qwen4Cache." + digest);
        try { writer.WaitOne(); }
        catch (AbandonedMutexException) { } // this caller now owns the mutex
        string temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            if (Complete(path)) return path;
            Console.WriteLine($"Preparing Qwen4 Hugging Face weights ({_derivedBytes / 1e9:F2} GB) in {path}.");
            using (var stream = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                bufferSize: 1024 * 1024, FileOptions.SequentialScan))
            {
                foreach (var (tensor, write) in _derived)
                {
                    stream.Position = checked((long)tensor.Offset);
                    write(stream);
                    if (stream.Position != (long)tensor.Offset + ByteCount(tensor.Type, tensor.Shape))
                        throw new InvalidDataException($"Qwen4 weight materialization failed for '{tensor.Name}'.");
                }
                stream.Flush(flushToDisk: true);
            }
            File.Move(temporary, path, overwrite: true);
            return path;
        }
        finally
        {
            try { if (File.Exists(temporary)) File.Delete(temporary); }
            finally { writer.ReleaseMutex(); }
        }

        bool Complete(string file) => new FileInfo(file) is { Exists: true } entry && entry.Length == _derivedBytes;
    }
}
