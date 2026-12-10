// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// The multi-node preflight of the <c>deepseek41</c> descriptor (host only: no weights, native library or device): distributed
/// tensor parallelism and the distributed layer split run on ggml_cuda (the runtime's ranked and staged graphs over the nested
/// group's cross-node transport, MultiNodeGraphPipelineTests) and are refused on every other backend before a peer is contacted.
/// </summary>
public sealed class DeepSeek41DistributedTests
{
    [Theory]
    [InlineData(1, 2, 0, 2)]
    [InlineData(1, 2, 1, 2)]
    [InlineData(2, 4, 0, 2)]
    [InlineData(2, 4, 2, 2)]
    [InlineData(3, 6, 3, 2)]
    [InlineData(8, 16, 8, 2)]
    public void ExistingNestedTransportSupportsEveryLocalRankInTheGlobalInterval(int local, int global, int offset, int nodes)
    {
        var group = new Group(local, global, offset, nodes);
        ITensorParallelGroup resolved = group;
        Assert.Equal(local, ModelBase.ResolveTensorParallelSupport(DeepSeek41Architecture.Descriptor,
            BackendType.GgmlCuda, local, ref resolved, out int split));
        Assert.Same(group, resolved);
        Assert.Equal(1, split);
    }

    [Theory]
    [InlineData(BackendType.Cuda)]
    [InlineData(BackendType.Cpu)]
    [InlineData(BackendType.GgmlCpu)]
    [InlineData(BackendType.GgmlVulkan)]
    [InlineData(BackendType.GgmlMetal)]
    [InlineData(BackendType.Mlx)]
    public void UnsupportedDistributedBackendsAreRejectedBeforeConnecting(BackendType backend)
    {
        var tp = Assert.Throws<NotSupportedException>(() => ModelBase.ValidateDistributedTensorParallelism(
            DeepSeek41Architecture.Descriptor, backend));
        // A multi-device backend is refused naming the one with the collectives; a single-device one before that.
        if (backend is BackendType.Cuda or BackendType.GgmlVulkan)
            Assert.Contains("Use one of its distributed backends: --backend ggml_cuda.", tp.Message);
        Assert.Throws<NotSupportedException>(() => ModelBase.ValidateDistributedLayerSplit(DeepSeek41Architecture.Descriptor, backend));
    }

    [Fact]
    public void GgmlCudaPassesDistributedPreflightAndPreservesLocalLayerPlacement()
    {
        ModelBase.ValidateDistributedTensorParallelism(DeepSeek41Architecture.Descriptor, BackendType.GgmlCuda);
        ModelBase.ValidateDistributedLayerSplit(DeepSeek41Architecture.Descriptor, BackendType.GgmlCuda);
        Assert.True(DeepSeek41Architecture.Descriptor.SupportsDistributedTensorParallel);
        ITensorParallelGroup group = null;
        Assert.Equal(1, ModelBase.ResolveTensorParallelSupport(DeepSeek41Architecture.Descriptor,
            BackendType.GgmlCuda, 1, ref group, out int split, 2));
        Assert.Equal(2, split);
        Assert.Null(group);
    }

    [Theory]
    [InlineData(1, 2, 0)]
    [InlineData(2, 2, 1)]
    [InlineData(3, 3, 2)]
    public void LayerPipelineUsesItsOwnPlacementWithoutTensorParallelSharding(int local, int nodes, int node)
    {
        var layers = new LayerGroup(local, nodes, node);
        ITensorParallelGroup group = layers;
        Assert.Equal(1, ModelBase.ResolveTensorParallelSupport(DeepSeek41Architecture.Descriptor,
            BackendType.GgmlCuda, 1, ref group, out int split, local));
        Assert.Equal(local, split);
        Assert.Same(layers, group);
    }

    private sealed class LayerGroup(int local, int nodes, int node)
        : Group(local, checked(local * nodes), checked(local * node), nodes), ILayerSplitGroup, IDistributedExecutionGroup
    {
        public int NodeId => node;
        public int AbortCount { get; private set; }
        public Exception? Failure { get; private set; }
        public void Abort(Exception failure) { AbortCount++; Failure = failure; }
        public void Send(float[] buffer, int count, int destination) => throw new NotSupportedException();
        public void Receive(float[] buffer, int count, int source) => throw new NotSupportedException();
    }

    private class Group(int local, int global, int offset, int nodes, Action<float[], int>? reduce = null)
        : ITensorParallelGroup, INestedTensorParallelGroup
    {
        public int Degree => local;
        public int GlobalDegree => global;
        public int GlobalRankOffset => offset;
        public int NodeCount => nodes;
        public bool IsActive => true;
        public int DisposeCount { get; private set; }
        public ITensorParallelGroup LocalGroup => throw new NotSupportedException("Geometry validation must not initialize devices.");
        public IAllocator GetAllocator(int rank) => throw new NotSupportedException();
        public void AllReduce(Tensor[] tensors) => throw new NotSupportedException();
        public void CrossNodeAllReduce(float[] buffer, int count)
        {
            if (reduce == null) throw new NotSupportedException();
            reduce(buffer, count);
        }
        public void Synchronize() => throw new NotSupportedException();
        public void Barrier() => throw new NotSupportedException();
        public void BroadcastControl(int op, int[] payload) => throw new NotSupportedException();
        public (int op, int[] payload) ReceiveControl() => throw new NotSupportedException();
        public void Dispose() => DisposeCount++;
    }
}
