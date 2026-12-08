// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Runtime.InteropServices;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace InferenceWeb.Tests;

public sealed class GgmlCudaStructuralCausalMaskTests
{
    [Fact]
    public unsafe void StructuralMaskCapabilitiesMatchTheirBackendConfiguration()
    {
        bool enabled = Environment.GetEnvironmentVariable("TS_GGML_CUDA_STRUCTURAL_CAUSAL_MASKS") == "1";
        Assert.Equal(enabled, GgmlGraphExecutor.For(GgmlBackendType.Cuda).Capabilities.StructuralCausalMasks);
        Assert.False(GgmlGraphExecutor.For(GgmlBackendType.Cpu).Capabilities.StructuralCausalMasks);
        bool metalEnabled = OperatingSystem.IsMacOS() && Environment.GetEnvironmentVariable("TS_GGML_METAL_STRUCTURAL_CAUSAL_MASKS") != "0";
        bool metalCapability = GgmlGraphExecutor.For(GgmlBackendType.Metal).Capabilities.StructuralCausalMasks;
        bool metalSupported = false;
        if (metalEnabled && GgmlBasicOps.IsNativeLibraryLoaded)
        {
            IntPtr bridge = NativeLibrary.Load(TestGates.MappedNativeGgmlOpsPath());
            try
            {
                metalSupported = NativeLibrary.TryGetExport(bridge, "TSGgml_GraphMetalCausalMasksSupported", out IntPtr symbol)
                    && ((delegate* unmanaged[Cdecl]<int>)symbol)() != 0;
            }
            finally { NativeLibrary.Free(bridge); }
        }
        Assert.Equal(metalSupported, metalCapability);
        Assert.False(GgmlGraphExecutor.For(GgmlBackendType.Vulkan).Capabilities.StructuralCausalMasks);
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public unsafe void RegeneratesLiveMasksAndSkipsAnUnusedMaskAcrossRuns()
    {
        const int width = 29, rows = 19, picksPerRow = 2;
        var g = new GraphProgramBuilder(record: true);
        int mask = g.Leaf(GraphLeafRole.Input, GraphFormat.F16, [width, rows], IntPtr.Zero, 0);
        int picks = g.Leaf(GraphLeafRole.Input, GraphFormat.I32, [picksPerRow, rows], IntPtr.Zero, 0);
        var unused = new CausalMaskInput(262144, 262144 - 16384, 16384, 0);
        int dead = g.Leaf(GraphLeafRole.Input, GraphFormat.F16, [unused.Width, unused.Count], IntPtr.Zero, 0);
        int witness = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [1], IntPtr.Zero, 0);
        g.Output(g.Op(GraphOp.Cast, [mask], [GraphFormat.F32]), width * rows);
        g.Output(g.Op(GraphOp.Cast, [g.Op(GraphOp.TopKMask, [mask, picks])], [GraphFormat.F32]), width * rows);
        g.Output(g.Op(GraphOp.Scale, [witness], default, [1f]), 1);
        using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Cuda).Compile(g.ToProgram(replayable: true, reorder: false));

        int[] indices = new int[rows * picksPerRow];
        for (int row = 0; row < rows; row++)
        {
            indices[row * picksPerRow] = row;
            indices[row * picksPerRow + 1] = width - 1;
        }
        var hostMask = new ushort[width * rows];
        float witnessValue = 0f;
        int[] nodes = [mask, picks, dead, witness];
        long[] bytes = [hostMask.LongLength * sizeof(ushort), indices.LongLength * sizeof(int), unused.Values * sizeof(ushort), sizeof(float)];
        var patterns = new[] {
            new CausalMaskInput(width, 7, rows, 9),
            new CausalMaskInput(width, 13, rows, 0),
            new CausalMaskInput(width, int.MaxValue - 3, rows, 17),
            new CausalMaskInput(width, 6, rows, 0, blockSize: 4),
        };
        fixed (int* selected = indices)
        fixed (ushort* explicitMask = hostMask)
        {
            for (int run = 0; run < patterns.Length; run++)
            {
                CausalMaskInput pattern = patterns[run];
                pattern.FillF16(hostMask);
                witnessValue = run + 1;
                bool structural = run != 1;
                Assert.True(plan.Run(nodes, [structural ? IntPtr.Zero : (IntPtr)explicitMask, (IntPtr)selected, IntPtr.Zero,
                        (IntPtr)(&witnessValue)], bytes, [structural ? pattern : null, null, structural ? unused : null, null]), plan.LastError);
                Assert.Equal(witnessValue, plan.Outputs[2][0]);
                for (int r = 0; r < rows; r++)
                    for (int c = 0; c < width; c++)
                    {
                        int cell = r * width + c;
                        float expected = hostMask[cell] == 0 ? 0f : float.NegativeInfinity;
                        Assert.Equal(expected, plan.Outputs[0][cell]);
                        Assert.Equal(c == r || c == width - 1 ? expected : float.NegativeInfinity, plan.Outputs[1][cell]);
                    }
            }
        }
    }
}
