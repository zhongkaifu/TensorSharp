// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace InferenceWeb.Tests;

public sealed class GgmlMetalStructuralCausalMaskTests
{
    [GgmlTheory(BackendType.GgmlMetal)]
    [InlineData(true)]
    [InlineData(false)]
    public unsafe void ProducesExactBitsForAlignedAndUnalignedMasksAndReplacesTheirDescriptors(bool device)
    {
        using var env = new NativeEnvScope();
        env.Set("TS_GGML_METAL_CAUSAL_MASK_DEVICE", device ? "1" : "0");
        const int rows = 19;
        foreach (int width in new[] { 29, 64, 32770 })
        {
            var builder = new GraphProgramBuilder(record: true);
            int mask = builder.Leaf(GraphLeafRole.Input, GraphFormat.F16, [width, rows], IntPtr.Zero, 0);
            builder.Output(builder.Op(GraphOp.Cast, [mask], [GraphFormat.F32]), width * rows);
            using IGraphPlan plan = GgmlGraphExecutor.For(GgmlBackendType.Metal)
                .Compile(builder.ToProgram(replayable: true, reorder: false));
            var reference = new ushort[width * rows];
            var patterns = new[]
            {
                new CausalMaskInput(width, 7, rows, 9),
                new CausalMaskInput(width, 1, rows, 4, blockSize: 4),
                new CausalMaskInput(width, int.MaxValue - 3, rows, 17),
                new CausalMaskInput(width, 0, rows, 0),
            };
            for (int i = 0; i < patterns.Length; i++)
            {
                CausalMaskInput pattern = patterns[i];
                pattern.FillF16(reference);
                bool structural = i != 1;
                fixed (ushort* dense = reference)
                    Assert.True(plan.Run([mask], [structural ? IntPtr.Zero : (IntPtr)dense], [pattern.Values * sizeof(ushort)],
                        [structural ? pattern : null]), plan.LastError);
                float[] result = plan.Outputs[0];
                for (int j = 0; j < result.Length; j++)
                    Assert.Equal(reference[j] == 0 ? 0 : unchecked((int)0xff800000), BitConverter.SingleToInt32Bits(result[j]));
            }
        }
    }
}
