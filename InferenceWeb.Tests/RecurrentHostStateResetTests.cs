// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Graph;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>The reset of a slot's recurrent states where their device copies live (StandardDecoderModel.TryResetCachedHostStates):
/// every state of every layer, a tensor-parallel layer having one for each rank, is named once, its owner and the view of it as
/// separate keys; then the host's values go, by giving their pages back where the executor does that. Where the backend declines, no
/// value has changed.</summary>
public sealed class RecurrentHostStateResetTests
{
    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void ABackendClearKeepsTheStateViewAndOwnerAsSeparateKeys(bool succeeded, bool givesPagesBack)
    {
        var allocator = new CpuAllocator(BlasEnum.DotNet);
        var executor = new CachedHostExecutor(succeeded, givesPagesBack);
        using var gdn = new Qwen35RuntimeModel.DeviceGdnState(allocator, executor,
            TensorComputePrimitives.GetStoragePointer, 1, 4, 1, 1, 2);
        int elements = checked((int)gdn.Backing.ElementCount());
        gdn.Backing.SetElementsAsFloat(Enumerable.Repeat(3f, elements).ToArray());
        gdn.Conv.SetElementsAsFloat([1f, 2f, 3f, 4f]);
        using var extra = new HostMetadataState(allocator);
        using var secondRank = new HostMetadataState(allocator);
        executor.Pages.Clear();   // (a new state asks for its pages too)

        Assert.Equal(succeeded, StandardDecoderModel.TryResetCachedHostStates([[gdn], null, [extra, null, secondRank]], executor.TryZeroDeviceCopies, executor));

        Assert.Equal(new[] { gdn.Conv, gdn.Backing, gdn.Ssm, extra.History, secondRank.History }
            .Select(TensorComputePrimitives.GetStoragePointer).ToArray(), executor.Keys);
        Assert.Equal(new[] { 16L, (long)elements * sizeof(float), 8L, 4L, 4L }, executor.Lengths);
        // (The view lies in its owner's pages.)
        Assert.Equal(succeeded ? new[] { gdn.Conv, gdn.Backing, extra.History, secondRank.History }.Select(t => t.Storage).ToHashSet() : [],
            executor.Pages.ToHashSet());
        Assert.Equal(succeeded ? new float[4] : [1f, 2f, 3f, 4f], gdn.Conv.GetElementsAsFloat(4));
        Assert.All(gdn.Backing.GetElementsAsFloat(elements), value => Assert.Equal(succeeded ? 0f : 3f, value));
        foreach (HostMetadataState state in new[] { extra, secondRank })
        {
            Assert.Equal(succeeded ? 0f : 7f, state.History.GetElementsAsFloat(1)[0]);
            Assert.Equal(succeeded, state.MetadataReset);
        }
    }

    /// <summary>A state that names nothing to clear leaves the whole reset to the ordinary way.</summary>
    [Fact]
    public void AStateWithoutTargetsLeavesTheResetToTheOrdinaryWay()
    {
        var allocator = new CpuAllocator(BlasEnum.DotNet);
        var executor = new CachedHostExecutor(succeeded: true, givesPagesBack: true);
        using var named = new HostMetadataState(allocator);
        using var unnamed = new HostMetadataState(allocator, named: false);
        Assert.False(StandardDecoderModel.TryResetCachedHostStates([[named, unnamed]], executor.TryZeroDeviceCopies, executor));
        Assert.False(StandardDecoderModel.TryResetCachedHostStates([null, []], executor.TryZeroDeviceCopies, executor));
        Assert.Null(executor.Keys);
        Assert.Equal(7f, named.History.GetElementsAsFloat(1)[0]);
        Assert.False(named.MetadataReset);
    }

    private sealed class HostMetadataState : StandardDecoderModel.RecurrentState
    {
        private readonly bool _named;

        public HostMetadataState(IAllocator allocator, bool named = true)
        {
            _named = named;
            History = new Tensor(allocator, DType.Float32, 1);
            History.SetElementsAsFloat([7f]);
        }

        public Tensor History { get; }
        public bool MetadataReset { get; private set; }
        protected internal override int CachedResetTargetCount => _named ? 1 : 0;
        protected internal override (Tensor Tensor, bool ClearHost) CachedResetTarget(int index) => (History, true);
        protected internal override void ResetHostMetadata() => MetadataReset = true;
        public override void Reset() => throw new InvalidOperationException();
        public override void Dispose() => History.Dispose();
    }

    private sealed class CachedHostExecutor(bool succeeded, bool givesPagesBack) : IHostStateGraphExecutor
    {
        public GraphCapabilities Capabilities { get; } = new() { BindsHostPointers = true, SeparateDeviceCopies = true };
        public IntPtr[] Keys { get; private set; }
        public long[] Lengths { get; private set; }
        public System.Collections.Concurrent.ConcurrentBag<Storage> Pages { get; } = [];
        public IGraphPlan Compile(GraphProgram program) => throw new NotSupportedException();
        public void SyncToHost(IntPtr data, long bytes) => throw new NotSupportedException();
        public void Invalidate(IntPtr data) { }

        public bool TryZeroDeviceCopies(ReadOnlySpan<IntPtr> keys, ReadOnlySpan<long> lengths)
        {
            Keys = keys.ToArray();
            Lengths = lengths.ToArray();
            return succeeded;
        }

        public unsafe bool TryZeroOwnedHostStorage(Storage storage)
        {
            Pages.Add(storage);
            if (givesPagesBack) new Span<byte>((void*)storage.PtrAtElement(0), checked((int)storage.ByteLength)).Clear();
            return givesPagesBack;
        }
    }
}
