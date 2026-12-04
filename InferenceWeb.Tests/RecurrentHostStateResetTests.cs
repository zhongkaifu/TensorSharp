// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.Cpu;
using TensorSharp.Graph;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

public sealed class RecurrentHostStateResetTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ABackendClearKeepsTheStateViewAndOwnerAsSeparateKeys(bool succeeded)
    {
        var allocator = new CpuAllocator(BlasEnum.DotNet);
        var executor = new CachedHostExecutor(succeeded);
        using var gdn = new Qwen35RuntimeModel.DeviceGdnState(allocator, executor,
            TensorComputePrimitives.GetStoragePointer, 1, 4, 1, 1, 2);
        int elements = checked((int)gdn.Backing.ElementCount());
        gdn.Backing.SetElementsAsFloat(Enumerable.Repeat(3f, elements).ToArray());
        gdn.Conv.SetElementsAsFloat([1f, 2f, 3f, 4f]);
        using var extra = new HostMetadataState(allocator);

        Assert.Equal(succeeded, StandardDecoderModel.TryResetCachedHostStates(executor, [[gdn], null, [extra]]));

        Assert.Equal(new[] { gdn.Conv, gdn.Backing, gdn.Ssm, extra.History }
            .Select(TensorComputePrimitives.GetStoragePointer).ToArray(), executor.Keys);
        Assert.Equal(new[] { 16L, (long)elements * sizeof(float), 8L, 4L }, executor.Lengths);
        Assert.Equal(succeeded ? new float[4] : [1f, 2f, 3f, 4f], gdn.Conv.GetElementsAsFloat(4));
        Assert.All(gdn.Backing.GetElementsAsFloat(elements), value => Assert.Equal(succeeded ? 0f : 3f, value));
        Assert.Equal(succeeded ? 0f : 7f, extra.History.GetElementsAsFloat(1)[0]);
        Assert.Equal(succeeded, extra.MetadataReset);
    }

    private sealed class HostMetadataState : StandardDecoderModel.RecurrentState
    {
        public HostMetadataState(IAllocator allocator)
        {
            History = new Tensor(allocator, DType.Float32, 1);
            History.SetElementsAsFloat([7f]);
        }

        public Tensor History { get; }
        public bool MetadataReset { get; private set; }
        protected internal override int CachedResetTargetCount => 1;
        protected internal override (Tensor Tensor, bool ClearHost) CachedResetTarget(int index) => (History, true);
        protected internal override void ResetHostMetadata() => MetadataReset = true;
        public override void Reset() => throw new InvalidOperationException();
        public override void Dispose() => History.Dispose();
    }

    private sealed class CachedHostExecutor(bool succeeded) : IHostStateGraphExecutor
    {
        public GraphCapabilities Capabilities { get; } = new() { BindsHostPointers = true, SeparateDeviceCopies = true };
        public IntPtr[] Keys { get; private set; }
        public long[] Lengths { get; private set; }
        public bool CanZeroCachedHostState(bool enabledForModel) => true;
        public bool TryZeroOwnedHostStorage(Storage storage, bool enabledForModel) => false;
        public IGraphPlan Compile(GraphProgram program) => throw new NotSupportedException();
        public void SyncToHost(IntPtr data, long bytes) => throw new NotSupportedException();
        public void Invalidate(IntPtr data) { }

        public bool TryZeroCachedHostState(ReadOnlySpan<IntPtr> keys, ReadOnlySpan<long> lengths)
        {
            Keys = keys.ToArray();
            Lengths = lengths.ToArray();
            return succeeded;
        }
    }
}
