// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Graph;

namespace InferenceWeb.Tests;

/// <summary>D07: the attributes of the steps an executor runs are one immutable <see cref="GraphRunContext"/>, entered for a
/// scope and restored when it ends, instead of each caller setting and restoring the executor's properties.</summary>
public sealed class GraphRunContextTests
{
    private sealed class AttributeExecutor : IGraphExecutor
    {
        public GraphCapabilities Capabilities { get; } = new();
        public IGraphPlan Compile(GraphProgram program) => throw new NotSupportedException();
        public void SyncToHost(IntPtr data, long bytes) { }
        public void Invalidate(IntPtr data) { }
        public bool Drafting { get; set; }
        public int StepSequences { get; set; }
        public bool BatchedTokenDecode { get; set; }
    }

    [Fact]
    public void AScopeRunsUnderItsContextAndRestoresTheOneBefore()
    {
        IGraphExecutor executor = new AttributeExecutor { StepSequences = 3 };
        Assert.Equal(new GraphRunContext(false, 3), executor.RunContext);
        using (executor.EnterRun(new GraphRunContext(Drafting: true, StepSequences: 1)))
        {
            Assert.Equal(new GraphRunContext(true, 1), executor.RunContext);
            var decode = new GraphRunContext(Drafting: false, StepSequences: 4) { BatchedTokenDecode = true };
            using (executor.EnterRun(decode))
                Assert.Equal(decode, executor.RunContext);
            Assert.Equal(new GraphRunContext(true, 1), executor.RunContext);
        }
        Assert.Equal(new GraphRunContext(false, 3), executor.RunContext);
    }

    [Fact]
    public void AScopeRestoresItsContextWhenTheRunThrows()
    {
        IGraphExecutor executor = new AttributeExecutor();
        Action run = () =>
        {
            using (executor.EnterRun(new GraphRunContext(false, 2) { BatchedTokenDecode = true }))
                throw new InvalidOperationException("the step failed");
        };
        Assert.Throws<InvalidOperationException>(run);
        Assert.Equal(default, executor.RunContext);
        default(GraphRunScope).Dispose();   // an empty scope is harmless
    }

    [GgmlFact(BackendType.GgmlCuda)]
    public void BatchedTokenPlansAdvanceOnlyTheirOwnSlotsAcrossShapeChanges()
    {
        const int width = 1024;
        const long bytes = width * sizeof(float);
        int[] expected = [100, 200, 300, 400];
        var states = expected.Select(value => Enumerable.Repeat((float)value, width).ToArray()).ToArray();
        var delta = new float[width];
        var pins = states.Select(state => GCHandle.Alloc(state, GCHandleType.Pinned)).ToArray();
        var deltaPin = GCHandle.Alloc(delta, GCHandleType.Pinned);
        try
        {
            GgmlBasicOps.EnsureBackendAvailable(GgmlBackendType.Cuda);
            IGraphExecutor executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda);

            (IGraphPlan Plan, int Input) Compile(int[] slots)
            {
                var g = new GraphProgramBuilder(record: true);
                int input = g.Leaf(GraphLeafRole.Input, GraphFormat.F32, [width], 0, bytes);
                foreach (int slot in slots)
                {
                    int state = g.Leaf(GraphLeafRole.State, GraphFormat.F32, [width], pins[slot].AddrOfPinnedObject(), bytes);
                    int next = g.Op(GraphOp.Add, input, state);
                    g.Effect(g.Op(GraphOp.Cpy, next, state));
                    g.Output(next, width);
                }
                using var scope = executor.EnterRun(new GraphRunContext(Drafting: false, slots.Length) { BatchedTokenDecode = slots.Length > 1 });
                return (executor.Compile(g.ToProgram(replayable: true, reorder: false)), input);
            }

            int[] all = [0, 1, 2, 3], pair = [3, 1], single = [0];
            var (four, fourInput) = Compile(all);
            using var fourScope = four;
            var (two, twoInput) = Compile(pair);
            using var twoScope = two;
            var (one, oneInput) = Compile(single);
            using var oneScope = one;

            void Step(IGraphPlan plan, int input, int[] slots, int add)
            {
                Array.Fill(delta, (float)add);
                Assert.True(plan.Run([input], [deltaPin.AddrOfPinnedObject()], [bytes]), plan.LastError);
                for (int lane = 0; lane < slots.Length; lane++)
                {
                    int slot = slots[lane];
                    expected[slot] += add;
                    Assert.All(plan.Outputs[lane], value => Assert.Equal((float)expected[slot], value));
                }
            }

            Step(four, fourInput, all, 1);
            Step(four, fourInput, all, 2);
            Step(two, twoInput, pair, 4);
            Step(two, twoInput, pair, 8);
            Step(one, oneInput, single, 16);
            Step(two, twoInput, pair, 32);
            Step(four, fourInput, all, 64);
        }
        finally
        {
            deltaPin.Free();
            foreach (var pin in pins)
            {
                GgmlBasicOps.InvalidateHostBuffer(pin.AddrOfPinnedObject());
                pin.Free();
            }
        }
    }
}
