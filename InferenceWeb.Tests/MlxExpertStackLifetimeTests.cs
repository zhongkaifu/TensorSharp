// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.MLX;
using TensorSharp.Models;
using TensorSharp.Models.Backends;

namespace InferenceWeb.Tests;

/// <summary>
/// Real MLX regressions for the resident expert stacks introduced by PR #437. The caller deliberately keeps the session
/// alive after unloading a model: the allocator's final device-wide cleanup must not hide missing model-owned releases.
/// </summary>
public sealed class MlxExpertStackLifetimeTests
{
    private static readonly FieldInfo StackField = typeof(ModelBase).GetField("_stackedExpertWeights", BindingFlags.Instance | BindingFlags.NonPublic)!;
    private static readonly int[] PromptTokens = { 1, 2, 3, 4 };
    private static readonly int[] DecodeTokens = { 5, 6, 7, 8, 9, 10, 11, 12 };

    private static StackedExpertWeights[] Stacks(ModelBase model)
        => ((Dictionary<string, StackedExpertWeights>)StackField.GetValue(model)!).Values.Distinct().ToArray();

    private static bool Resident(MlxAllocator allocator, StackedExpertWeights stack)
        => MlxQuantizedOps.HasResidentExpertStack(allocator, stack.CacheKey, stack.GgmlType,
            stack.PerExpertNe0, stack.PerExpertNe1, stack.NumExperts);

    private static float[] Capture(ModelBase model, int[] tokens) => (float[])model.Forward(tokens).Clone();

    private static float[][] ReferenceConversation(string path, BackendType backend)
    {
        using ModelBase model = ModelBase.Create(path, backend);
        var logits = new float[DecodeTokens.Length + 1][];
        logits[0] = Capture(model, PromptTokens);
        for (int step = 0; step < DecodeTokens.Length; step++)
            logits[step + 1] = Capture(model, new[] { DecodeTokens[step] });
        return logits;
    }

    [MlxFact]
    public void GemmaStacksRetireWithoutClearingTheOtherModelsCopiesOrRetiringTheSession()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-mlx-stack-lifetime-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        BackendSession? session = null;
        ModelBase? first = null, second = null;
        try
        {
            string path = new Gemma4MoeSyntheticModelBuilder
            {
                Pattern = new[] { true, false }, Experts = 4, TopK = 2, ExpertFf = 64,
                EmbeddingScale = 0.05f, AttentionPostNorm = 1f, UntiedOutput = true,
            }.Write(Path.Combine(dir, "moe.gguf"));
            float[][] expected = ReferenceConversation(path, BackendType.Mlx);
            session = BackendSessions.Create(BackendSessionRequest.Single(BackendType.Mlx));
            var allocator = Assert.IsType<MlxAllocator>(session.Allocator);
            first = ModelBase.Create(path, session);
            second = ModelBase.Create(path, session);
            StackedExpertWeights[] a = Stacks(first), b = Stacks(second);
            Assert.NotEmpty(a);
            Assert.NotEmpty(b);
            Assert.All(a.Concat(b), stack => Assert.True(Resident(allocator, stack)));
            Assert.All(a, stack => Assert.DoesNotContain(b, other => other.CacheKey == stack.CacheKey));
            Assert.Equal(3, session.References);
            Assert.Equal(expected[0], Capture(second, PromptTokens));
            Assert.Equal(expected[1], Capture(second, new[] { DecodeTokens[0] }));
            Capture(first, PromptTokens);
            Capture(first, new[] { DecodeTokens[0] });

            first.Dispose();
            Assert.False(session.IsRetired);
            Assert.Equal(2, session.References);
            Assert.All(a, stack => Assert.False(Resident(allocator, stack)));
            // Check before running B: a device-wide flush could otherwise go unnoticed if B silently uploaded again.
            Assert.All(b, stack => Assert.True(Resident(allocator, stack)));
            // No ResetKVCache: B's existing conversation, including device-resident KV, must survive A's retirement.
            Assert.Equal(expected[2], Capture(second, new[] { DecodeTokens[1] }));
            first.Dispose();
            Assert.Equal(2, session.References);

            // More load/unload cycles on the same allocator must not accumulate resident stack entries.
            for (int cycle = 0; cycle < 3; cycle++)
            {
                using ModelBase reloaded = ModelBase.Create(path, session);
                StackedExpertWeights[] stacks = Stacks(reloaded);
                Assert.NotEmpty(stacks);
                Assert.All(stacks, stack => Assert.True(Resident(allocator, stack)));
                Capture(reloaded, PromptTokens);
                Capture(reloaded, new[] { DecodeTokens[0] });
                reloaded.Dispose();
                Assert.All(stacks, stack => Assert.False(Resident(allocator, stack)));
                Assert.All(b, stack => Assert.True(Resident(allocator, stack)));
                Assert.Equal(2, session.References);
                Assert.Equal(expected[cycle + 3], Capture(second, new[] { DecodeTokens[cycle + 2] }));
            }
            for (int step = 5; step < DecodeTokens.Length; step++)
                Assert.Equal(expected[step + 1], Capture(second, new[] { DecodeTokens[step] }));
            Assert.Equal(PromptTokens.Length + DecodeTokens.Length, second.CacheSeqLen);
            second.Dispose();
            Assert.All(b, stack => Assert.False(Resident(allocator, stack)));
            Assert.Equal(1, session.References);
            Assert.False(session.IsRetired);
        }
        finally
        {
            first?.Dispose();
            second?.Dispose();
            session?.Release();
            Directory.Delete(dir, recursive: true);
        }
        Assert.True(session!.IsRetired);
    }

    private static readonly FieldInfo AllocatorField = typeof(ModelBase).GetField("_allocator", BindingFlags.Instance | BindingFlags.NonPublic)!;

    [MlxFact]
    public void AModelKeepsDecodingWhenAnotherModelsOwnSessionRetires()
    {
        // The hosts load every model on a session of its own: one MLX allocator each, on the same device, whose resident
        // weights are keyed by device. Retiring one model's session must leave the other model's weights alone. The kept
        // model's preloaded weights gave their host bytes back, so a device-wide clear fails its next step outright.
        string dir = Path.Combine(Path.GetTempPath(), "ts-mlx-own-sessions-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        ModelBase? kept = null, other = null;
        try
        {
            string path = new Gemma4MoeSyntheticModelBuilder
            {
                Pattern = new[] { true, false }, Experts = 4, TopK = 2, ExpertFf = 64,
                EmbeddingScale = 0.05f, AttentionPostNorm = 1f, UntiedOutput = true,
            }.Write(Path.Combine(dir, "moe.gguf"));
            float[][] expected = ReferenceConversation(path, BackendType.Mlx);
            kept = ModelBase.Create(path, BackendType.Mlx);
            var allocator = Assert.IsType<MlxAllocator>(AllocatorField.GetValue(kept));
            StackedExpertWeights[] keptStacks = Stacks(kept);
            Assert.NotEmpty(keptStacks);
            Assert.Equal(expected[0], Capture(kept, PromptTokens));
            Assert.Equal(expected[1], Capture(kept, new[] { DecodeTokens[0] }));

            for (int cycle = 0; cycle < 2; cycle++)
            {
                other = ModelBase.Create(path, BackendType.Mlx);
                Assert.NotSame(allocator, AllocatorField.GetValue(other));
                StackedExpertWeights[] otherStacks = Stacks(other);
                Capture(other, PromptTokens);
                Capture(other, new[] { DecodeTokens[0] });
                other.Dispose();
                other = null;
                Assert.All(otherStacks, stack => Assert.False(Resident(allocator, stack)));
                // Checked before the kept model's next step, which could otherwise hide a lost copy behind a reupload.
                Assert.All(keptStacks, stack => Assert.True(Resident(allocator, stack)));
                Assert.Equal(expected[cycle + 2], Capture(kept, new[] { DecodeTokens[cycle + 1] }));
            }
            for (int step = 3; step < DecodeTokens.Length; step++)
                Assert.Equal(expected[step + 1], Capture(kept, new[] { DecodeTokens[step] }));
        }
        finally
        {
            other?.Dispose();
            kept?.Dispose();
            Directory.Delete(dir, recursive: true);
        }
    }

    [MlxFact]
    public void OnlyTheDevicesLastSessionAllocatorClearsItsResidentWeights()
    {
        const int input = 32, output = 8, experts = 2;
        byte[] bytes = ConstantQ4Blocks(0.25f, experts * output * input);
        IntPtr host = QuantizedWeight.AllocateBuffer(bytes.Length);
        try
        {
            Marshal.Copy(bytes, 0, host, bytes.Length);
            var stack = new StackedExpertWeights(host, 2, input, output, experts, bytes.Length,
                isExternalView: false, ownerToken: this, ownedBuffer: IntPtr.Zero);
            // The backend sessions' allocators, as two models get them. Other tests' sessions can come and go meanwhile:
            // the counts are bounded below, never compared exactly.
            var first = MlxAllocator.ForSharedDevice(0);
            var second = MlxAllocator.ForSharedDevice(0);
            Assert.True(MlxAllocator.LiveSharedAllocators(0) >= 2);
            Preload(first, stack);
            Assert.True(Resident(second, stack));
            first.Dispose();
            first.Dispose();
            // The second session allocator is live throughout, so neither disposal can have cleared the device.
            Assert.True(MlxAllocator.LiveSharedAllocators(0) >= 1);
            Assert.True(Resident(second, stack));
            Assert.All(Product(second, stack), value => Assert.InRange(value, 7.99f, 8.01f));
            second.Dispose();
            // With no session allocator left, the last one's disposal cleared the device (under the count's gate).
            if (MlxAllocator.LiveSharedAllocators(0) == 0) Assert.False(Resident(second, stack));
            MlxQuantizedOps.ReleaseQuantizedWeight(0, stack.CacheKey);
        }
        finally { QuantizedWeight.FreeBuffer(host); }
    }

    /// <summary>A real MLX session whose allocator two probe models borrow, just as the public session factory does.</summary>
    private sealed class SharedMlxProvider : IBackendSessionProvider, IDisposable
    {
        private readonly IBackendSessionProvider _previous = BackendSessions.ProviderFor(BackendType.Mlx);
        public BackendSession Session { get; } = BackendSessions.Create(BackendSessionRequest.Single(BackendType.Mlx));

        public SharedMlxProvider() => BackendSessions.Register(BackendType.Mlx, this);
        public BackendSession Create(BackendSessionRequest request) => Session.Retain();
        public void Dispose()
        {
            BackendSessions.Register(BackendType.Mlx, _previous);
            Session.Release();
        }
    }

    private sealed class StackOwner : ModelBase
    {
        public StackOwner(IntPtr data, long bytes, int inDim, int outDim, int experts, int ggmlType = 2)
            : base("mlx-stack-owner.gguf", BackendType.Mlx, openGguf: false)
        {
            Config = new ModelConfig { Architecture = "probe", VocabSize = 8, NumLayers = 1 };
            Stack = new StackedExpertWeights(data, ggmlType, inDim, outDim, experts, bytes,
                isExternalView: false, ownerToken: this, ownedBuffer: IntPtr.Zero);
            _stackedExpertWeights.Add("blk.0.ffn_gate_exps.weight", Stack);
        }
        public StackedExpertWeights Stack { get; }
        protected override float[] ForwardCore(int[] tokens) => throw new NotSupportedException();
        protected override void ResetKVCacheCore() { }
    }

    private static void Preload(MlxAllocator allocator, StackedExpertWeights stack)
        => MlxQuantizedOps.PreloadQuantizedWeight(allocator, stack.CacheKey, stack.Data, stack.GgmlType,
            stack.PerExpertNe0, stack.PerExpertNe1 * stack.NumExperts, stack.TotalRawBytes);

    private static float[] Product(MlxAllocator allocator, StackedExpertWeights stack)
    {
        using var input = new Tensor(allocator, DType.Float32, 1, stack.PerExpertNe0);
        input.SetElementsAsFloat(Enumerable.Repeat(1f, (int)stack.PerExpertNe0).ToArray());
        using var result = new Tensor(allocator, DType.Float32, 1, stack.PerExpertNe1);
        Assert.True(MlxQuantizedOps.TryAddmmStackedExpert(result, input, stack.CacheKey, stack.Data, stack.GgmlType,
            stack.PerExpertNe0, stack.PerExpertNe1, stack.NumExperts, stack.TotalRawBytes, 0));
        return result.GetElementsAsFloat((int)stack.PerExpertNe1);
    }

    private static byte[] ConstantQ4Blocks(float value, int elements)
    {
        // Q4_0: one half scale and 16 packed bytes for 32 values. All nibbles are zero, so d * (q - 8) is value.
        var bytes = new byte[elements / 32 * 18];
        ushort scale = BitConverter.HalfToUInt16Bits((System.Half)(-value / 8));
        for (int offset = 0; offset < bytes.Length; offset += 18)
        {
            bytes[offset] = (byte)scale;
            bytes[offset + 1] = (byte)(scale >> 8);
        }
        return bytes;
    }

    [MlxFact]
    public void TwoLiveStacksAtTheSameHostAddressKeepDifferentDeviceCopies()
    {
        const int input = 32, output = 8, experts = 2;
        byte[] oldBytes = ConstantQ4Blocks(0.25f, experts * output * input);
        byte[] newBytes = ConstantQ4Blocks(0.75f, experts * output * input);
        IntPtr host = QuantizedWeight.AllocateBuffer(oldBytes.Length);
        try
        {
            using var provider = new SharedMlxProvider();
            var allocator = Assert.IsType<MlxAllocator>(provider.Session.Allocator);
            Marshal.Copy(oldBytes, 0, host, oldBytes.Length);
            using var first = new StackOwner(host, oldBytes.Length, input, output, experts);
            Preload(allocator, first.Stack);
            float[] original = Product(allocator, first.Stack);   // also drains the upload before the host bytes change
            Assert.All(original, value => Assert.InRange(value, 7.99f, 8.01f));

            // Repacking made A independent of its original mapping. Reuse exactly that address for a different model of
            // the same shape, so EnsureWeight cannot detect the error by shape and an address-keyed cache returns A.
            Marshal.Copy(newBytes, 0, host, newBytes.Length);
            using var second = new StackOwner(host, newBytes.Length, input, output, experts);
            Assert.Equal(first.Stack.Data, second.Stack.Data);
            Assert.NotEqual(first.Stack.CacheKey, second.Stack.CacheKey);
            Preload(allocator, second.Stack);
            float[] replacement = Product(allocator, second.Stack);
            Assert.All(replacement, value => Assert.InRange(value, 23.99f, 24.01f));
            Assert.Equal(original, Product(allocator, first.Stack));

            first.Dispose();
            Assert.False(Resident(allocator, first.Stack));
            Assert.True(Resident(allocator, second.Stack));
            Assert.Equal(replacement, Product(allocator, second.Stack));
            Assert.Equal(2, provider.Session.References);
            second.Dispose();
            Assert.False(Resident(allocator, second.Stack));
            Assert.Equal(1, provider.Session.References);
        }
        finally { QuantizedWeight.FreeBuffer(host); }
    }

    private sealed unsafe class PageAlignedBlocks : IDisposable
    {
        private IntPtr _data;
        public IntPtr Data => _data;
        public long Bytes { get; }

        public PageAlignedBlocks(byte[] bytes)
        {
            // Raw MLX formats wrap these bytes without a copy. Give that wrapper whole, aligned pages, held until the
            // model's eviction and stream synchronization finish. No unmanaged pointer is read after that retirement.
            const int alignment = 16384;
            nuint capacity = (nuint)((bytes.LongLength + alignment - 1) & ~(long)(alignment - 1));
            _data = (IntPtr)NativeMemory.AlignedAlloc(capacity, alignment);
            if (_data == IntPtr.Zero) throw new OutOfMemoryException();
            Bytes = bytes.LongLength;
            Marshal.Copy(bytes, 0, _data, bytes.Length);
        }

        public void Dispose()
        {
            if (_data == IntPtr.Zero) return;
            NativeMemory.AlignedFree(_data.ToPointer());
            _data = IntPtr.Zero;
        }
    }

    private static byte[] ConstantIq4NlBlocks(float value, int elements)
    {
        // IQ4_NL has the same block size as Q4_0, but a codebook: index 8 decodes to +1, hence d=value and q=8.
        var bytes = new byte[elements / 32 * 18];
        ushort scale = BitConverter.HalfToUInt16Bits((System.Half)value);
        for (int offset = 0; offset < bytes.Length; offset += 18)
        {
            bytes[offset] = (byte)scale;
            bytes[offset + 1] = (byte)(scale >> 8);
            Array.Fill(bytes, (byte)0x88, offset + 2, 16);
        }
        return bytes;
    }

    private static float[] RawProduct(MlxAllocator allocator, StackedExpertWeights stack, IntPtr hostData)
    {
        using var input = new Tensor(allocator, DType.Float32, 1, stack.PerExpertNe0);
        input.SetElementsAsFloat(Enumerable.Repeat(1f, (int)stack.PerExpertNe0).ToArray());
        using var ids = new Tensor(allocator, DType.Int32, 2);
        ids.SetElementsAsInt(new[] { 1, 0 });
        using var result = new Tensor(allocator, DType.Float32, 2, stack.PerExpertNe1);
        Assert.True(MlxQuantizedOps.TryMoeMatmulBatched(result, input, ids, stack.CacheKey, hostData, stack.GgmlType,
            stack.PerExpertNe0, stack.PerExpertNe1, stack.NumExperts, stack.TotalRawBytes, sharedInput: true));
        return result.GetElementsAsFloat((int)(2 * stack.PerExpertNe1));
    }

    [MlxFact]
    public void LazyIq4NlStackCopiesRetirePerModelWhileTheSharedSessionStaysLive()
    {
        const int input = 256, output = 16, experts = 2;
        using var provider = new SharedMlxProvider();
        var allocator = Assert.IsType<MlxAllocator>(provider.Session.Allocator);
        using var firstBlocks = new PageAlignedBlocks(ConstantIq4NlBlocks(0.25f, input * output * experts));
        using var secondBlocks = new PageAlignedBlocks(ConstantIq4NlBlocks(0.75f, input * output * experts));
        using var first = new StackOwner(firstBlocks.Data, firstBlocks.Bytes, input, output, experts, ggmlType: 20);
        using var second = new StackOwner(secondBlocks.Data, secondBlocks.Bytes, input, output, experts, ggmlType: 20);
        Assert.True(MlxQuantizedOps.SupportsBatchedMoeMatmul(20));

        var beforeUpload = Assert.Throws<InvalidOperationException>(() => RawProduct(allocator, first.Stack, IntPtr.Zero));
        Assert.Contains("not preloaded", beforeUpload.Message);
        // No preload: the first batched operation materializes the stack. The subsequent hostData=0 calls cannot upload
        // it again, so successful products also prove that warm decoding reuses its resident entry.
        float[] a = RawProduct(allocator, first.Stack, firstBlocks.Data);
        float[] b = RawProduct(allocator, second.Stack, secondBlocks.Data);
        Assert.All(a, value => Assert.InRange(value, 63.99f, 64.01f));
        Assert.All(b, value => Assert.InRange(value, 191.99f, 192.01f));
        Assert.Equal(a, RawProduct(allocator, first.Stack, IntPtr.Zero));
        Assert.Equal(b, RawProduct(allocator, second.Stack, IntPtr.Zero));

        first.Dispose();
        Assert.Equal(2, provider.Session.References);
        var afterUnload = Assert.Throws<InvalidOperationException>(() => RawProduct(allocator, first.Stack, IntPtr.Zero));
        Assert.Contains("not preloaded", afterUnload.Message);
        Assert.Equal(b, RawProduct(allocator, second.Stack, IntPtr.Zero));
        first.Dispose();
        Assert.Equal(2, provider.Session.References);
        second.Dispose();
        Assert.Equal(1, provider.Session.References);
        Assert.False(provider.Session.IsRetired);
        var afterLastModel = Assert.Throws<InvalidOperationException>(() => RawProduct(allocator, second.Stack, IntPtr.Zero));
        Assert.Contains("not preloaded", afterLastModel.Message);
    }
}
