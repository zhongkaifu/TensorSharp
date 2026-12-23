// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using TensorSharp.Models;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

public sealed class Qwen4ExpCudaPlacementTests
{
    private const long GiB = 1L << 30;

    [Fact]
    public void Plan_UsesFreeMemoryAfterPreloadAndKeepsOnlyFittingTrailingLayers()
    {
        // A 16 GiB card with 10 GiB free, 1 GiB of pending cache/float
        // bindings, 1 GiB headroom and the 3 GiB graph scratch reserve.
        long[] layers = { 4 * GiB, 3 * GiB, 2 * GiB, GiB };
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, 0));
        Assert.Equal(0, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 4 * GiB, GiB, 0));
    }

    /// <summary>A tier holds experts, so it takes the room the last whole layer would have left.</summary>
    [Fact]
    public void Plan_ATierTakesTheRoomPastTheWholeLayers()
    {
        long[] layers = { 4 * GiB, 3 * GiB, 2 * GiB, GiB };
        // As the first test's card: 5 GiB past the reserves, of which the whole layers took 3.
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, 0));
        Assert.Equal(5 * GiB, ExpertPlacementPlanner.TierRoom(10 * GiB, GiB, 10 * GiB, GiB));
        Assert.Equal(4 * GiB, ExpertPlacementPlanner.TierRoom(4 * GiB, GiB, 10 * GiB, GiB));
        Assert.Equal(0, ExpertPlacementPlanner.TierRoom(10 * GiB, GiB, 4 * GiB, GiB));
        // A stage that computes a prompt's last rows only keeps a third of the scratch.
        Assert.Equal(7 * GiB, ExpertPlacementPlanner.TierRoom(10 * GiB, GiB, 10 * GiB, GiB, ExpertPlacementPlanner.ReplayStageScratchBytes));
    }

    /// <summary>The host memory left beside page-locked experts follows what is available, between 4 and 8 GiB.</summary>
    [Theory]
    [InlineData(16, 4)]
    [InlineData(60, 5)]
    [InlineData(500, 8)]
    public void Plan_ThePinnedExpertsLeaveTheHostAReserve(int availableGiB, int reserveGiB)
        => Assert.Equal(reserveGiB * GiB, ModelBase.PinnedExpertReserve(availableGiB * GiB));

    [Fact]
    public void Plan_ACallerSizedReserveReplacesTheGraphScratch()
    {
        long[] layers = { 4 * GiB, 3 * GiB, 2 * GiB, GiB };
        // 10 GiB free, 1 GiB pending, 1 GiB headroom: the 3 GiB graph scratch leaves 5 GiB (two layers) ...
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, 0));
        // ... a whole-layer plan's own reserve in its place (here 2 GiB as the headroom, no scratch) 7 GiB (three).
        Assert.Equal(3, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, 2 * GiB, 0, scratchBytes: 0));
        // An A40's whole-layer reserve: the runtime's headroom beside its slots (1/32), the conveyor's staging, one step.
        Assert.Equal((45L * GiB / 32) + (640L << 20) + GiB, TensorSharp.Models.StandardDecoderModel.WholeLayerReserveBytes(45L * GiB));
        Assert.Equal(GiB + (640L << 20) + GiB, TensorSharp.Models.StandardDecoderModel.WholeLayerReserveBytes(16L * GiB));
    }

    [Fact]
    public void Plan_HostCacheHoldsHostExpertsOnlyWithinTheRoomPastTheHeadroom()
    {
        // 55 GiB available (a 55 GB cgroup): 47 GiB of room past the 8 GiB the rest of the process takes.
        Assert.True(ExpertPlacementPlanner.HostCacheHoldsExperts(16 * GiB, 55 * GiB, out long room));
        Assert.Equal(47 * GiB, room);
        Assert.True(ExpertPlacementPlanner.HostCacheHoldsExperts(47 * GiB, 55 * GiB, out _));
        // DeepSeek V4.1 GSQ-RCO IQ2_XXS's 31 whole host layers on an A40: 93 GiB of experts.
        Assert.False(ExpertPlacementPlanner.HostCacheHoldsExperts(93 * GiB, 55 * GiB, out room));
        Assert.Equal(47 * GiB, room);
        Assert.False(ExpertPlacementPlanner.HostCacheHoldsExperts(1, 4 * GiB, out room));
        Assert.Equal(0, room);
        // An unknown reading: they fit.
        Assert.True(ExpertPlacementPlanner.HostCacheHoldsExperts(93 * GiB, 0, out room));
        Assert.Equal(0, room);
    }

    [Fact]
    public void Plan_ExpertCacheServesEveryLayerWhenWholeModelDoesNotFit()
    {
        long[] layers = { 4 * GiB, 3 * GiB, 2 * GiB, GiB };
        long[] minimum = { GiB, GiB, GiB, GiB };
        Assert.Equal(0, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, 4 * GiB, minimum, 4));
        // An all-resident model keeps its single graph even with a cache request.
        Assert.Equal(4, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 15 * GiB, GiB, 4 * GiB, minimum, 4));
    }

    [Fact]
    public void Plan_InsufficientCachePreservesResidentTrailingLayers()
    {
        long[] layers = { 4 * GiB, 3 * GiB, 2 * GiB, GiB };
        long minimum = CacheMinimum();
        long[] cache = { minimum, minimum, minimum, minimum };
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, 1L << 20, cache, 4));
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, minimum * 4 - 1, cache, 4));
        Assert.Equal(0, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, minimum * 4, cache, 4));
    }

    [Fact]
    public void Plan_UnsupportedOrDisabledCacheKeepsWholeResidentLayers()
    {
        long[] layers = { 4 * GiB, 3 * GiB, 2 * GiB, GiB };
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, 4 * GiB, new long[4], 4));
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, 4 * GiB, new[] { GiB, GiB, GiB, GiB }, 0));
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB, 4 * GiB));
    }

    [Fact]
    public void Plan_HeterogeneousCacheAndResidentLayersShareTheAvailableMemory()
    {
        long[] layers = { 4 * GiB, 3 * GiB, 2 * GiB, GiB };
        // Only the first layer can cache. Its 2 GiB quota must be reserved
        // before keeping the 1+2 GiB trailing layers in the 5 GiB available.
        Assert.Equal(2, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 10 * GiB, GiB,
            8 * GiB, new[] { GiB, 0L, 0L, 0L }, 4));
        // With one less GiB available, retaining both tiers would overcommit.
        Assert.Equal(1, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 9 * GiB, GiB,
            8 * GiB, new[] { GiB, 0L, 0L, 0L }, 4));
        // Offloading that third layer adds another eligible cache quota, so
        // the plan must repeat the reservation and release the final layer too.
        Assert.Equal(0, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(layers, GiB, 9 * GiB, GiB,
            8 * GiB, new[] { GiB, 0L, GiB, 0L }, 4));
    }

    [Fact]
    public void Plan_ReservesPossibleNativeCacheEvenBelowConservativeFitThreshold()
    {
        // Four GiB remains. Both trailing layers fit without a cache. The native
        // allocator may reuse buffers and fit the first layer into its 2 GiB
        // quota although the conservative graph estimate is 3 GiB. Retaining
        // both layers as well would spend 5 GiB, so only the last can remain.
        Assert.Equal(1, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(
            new[] { 4 * GiB, 3 * GiB, 2 * GiB, GiB }, GiB, 9 * GiB, GiB,
            8 * GiB, new[] { 3 * GiB, 0L, 0L, 0L }, 4,
            new[] { GiB, 0L, 0L, 0L }));
    }

    [Fact]
    public void CacheMinimum_RequiresQuantizedSplitWeightsAndCompleteSelectedSlots()
    {
        Assert.InRange(CacheMinimum(), (1L << 20) + 1, 2L << 20);
        var gate = Expert(GgmlTensorType.IQ3_S, 256, 128);
        var up = Expert(GgmlTensorType.IQ4_XS, 256, 128);
        var down = Expert(GgmlTensorType.IQ4_NL, 128, 256);
        foreach (var type in new[] { GgmlTensorType.F16, GgmlTensorType.BF16, GgmlTensorType.I8 })
            Assert.Equal(0, ExpertPlacementPlanner.MinimumCudaExpertCacheBytes(Expert(type, 256, 128), up, down, 256, 128, 4, 16));
        Assert.Equal(0, ExpertPlacementPlanner.MinimumCudaExpertCacheBytes(null!, null!, down, 256, 128, 4, 16));
        Assert.Equal(0, ExpertPlacementPlanner.MinimumCudaExpertCacheBytes(gate, up, down, 256, 128, 17, 16));
        Assert.Equal(0, ExpertPlacementPlanner.MinimumCudaExpertCacheBytes(gate, up, down, 320, 128, 4, 16));
        Assert.Equal(0, ExpertPlacementPlanner.MinimumCudaExpertCacheBytes(
            Expert(GgmlTensorType.IQ3_S, 256, 128, gate.TotalRawBytes + 1), up, down, 256, 128, 4, 16));
    }

    private static StackedExpertWeights Expert(GgmlTensorType type, int width, int rows, long? bytes = null)
        => new(new IntPtr(1), (int)type, width, rows, 16,
            bytes ?? width / GgufFile.GetBlockSize(type) * GgufFile.GetTypeSize(type) * rows * 16,
            isExternalView: true, ownerToken: null, ownedBuffer: IntPtr.Zero);

    private static long CacheMinimum() => ExpertPlacementPlanner.MinimumCudaExpertCacheBytes(
        Expert(GgmlTensorType.IQ3_S, 256, 128), Expert(GgmlTensorType.IQ4_XS, 256, 128),
        Expert(GgmlTensorType.IQ4_NL, 128, 256), 256, 128, 4, 16);

    [Fact]
    public void Plan_DoesNotOverflowWhenReportedMemoryOrWeightsReachInt64Limit()
    {
        Assert.Equal(0, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(
            new[] { long.MaxValue }, long.MaxValue, long.MaxValue, GiB, 0));
        Assert.Equal(0, ExpertPlacementPlanner.PlanCudaDeviceExpertLayers(new[] { GiB }, 0, -1, GiB, 0));
    }

    [Theory]
    [InlineData(null, 0)]
    [InlineData("", 0)]
    [InlineData("invalid", 0)]
    [InlineData("8192 ", 0)]
    [InlineData(" 8192", 0)]
    [InlineData("+8192", 0)]
    [InlineData("-1", 0)]
    [InlineData("0", 0)]
    [InlineData("1", 1048576)]
    [InlineData("8192", 8589934592)]
    [InlineData("9223372036854775807", 0)]
    public void CacheBudget_RejectsInvalidOrOverflowingValues(string? input, long expected)
        => Assert.Equal(expected, ExpertPlacementPlanner.ResolveCudaExpertCacheBudget(input!));

    [Theory]
    [InlineData(null, 48)]
    [InlineData("", 48)]
    [InlineData("8", 8)]
    [InlineData("0008", 8)]
    [InlineData("0", 0)]
    [InlineData("invalid", 0)]
    [InlineData(" 8", 0)]
    [InlineData("8 ", 0)]
    [InlineData("+8", 0)]
    [InlineData("-8", 0)]
    [InlineData("18446744073709551615", ulong.MaxValue)]
    [InlineData("18446744073709551616", 0)]
    public void CacheLayers_MatchNativeDefaultsAndRejectDisabledOrMalformedQuotas(string? input, ulong expected)
        => Assert.Equal(expected, ExpertPlacementPlanner.ResolveCudaExpertCacheLayers(input!));
}
