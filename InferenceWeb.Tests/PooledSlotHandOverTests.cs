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
using TensorSharp.Cpu;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The slot a request gives back is handed to the next one (StandardDecoderModel's slot pool), with nothing of its last request
/// that the new one can read. Its recurrent states are those of a slot no request used, in host memory, in device memory and in
/// what they keep beside their tensors, before the new request's first step - whether the host's copies of them were never
/// written (they live on the device) or hold the last request's values. The rows of its caches stay where they are, dead: a
/// request reads the rows it wrote, so its logits are bit for bit those of an unused slot, whether the last request was longer
/// than it or shorter.
/// </summary>
public sealed class PooledSlotHandOverTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-pooled-slot-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>
    /// Every class of recurrent state: the families whose slots the hand-over runs with it, and whether it names what a reset
    /// clears (RecurrentState.CachedResetTarget). Named, ggml_cuda and ggml_vulkan zero it where its device copies live; not
    /// named, each reset clears it on the host and uploads the zeros, which cost Nemotron 3.5 Lightning 12-35 ms a prompt while
    /// its Mamba states (47 MiB a slot) were not. A new class goes here.
    /// </summary>
    private static readonly Dictionary<string, (string[] Families, bool Named)> StateClasses = new()
    {
        ["DeviceGdnState"] = (["qwen35", "qwen4exp", "glm5next"], true),   // delta nets (Qwen 3.5 to 4), Kimi delta attention (GLM-5.3 Flash)
        ["PleGdnState"] = (["qwen4exp"], true),                // ... on the layers with an n-gram history
        ["Mamba2State"] = (["nemotron"], true),                // Mamba-2 (Nemotron-H)
        ["ShortConvState"] = (["lfm3"], false),                // short convolutions (LFM3, Inkling 2): two or three columns a layer
        ["DeepSeek41State"] = (["deepseek41"], false),         // compressor rings and a token history (DeepSeek V4.1)
        ["CompressorState"] = ([], false),                     // (its base, never made itself)
        ["GdnState"] = ([], false),                            // (managed arrays of the per-op path: no device copy)
    };

    public static TheoryData<string> Families()
    {
        var data = new TheoryData<string>();
        foreach (string family in StateClasses.Values.SelectMany(c => c.Families).Distinct()) data.Add(family);
        return data;
    }

    /// <summary>A class of state that <see cref="StateClasses"/> does not know, or that names its reset's targets otherwise than
    /// said there, is noticed.</summary>
    [Fact]
    public void EveryClassOfStateIsHandedOverAndNamesWhatAResetClears()
    {
        Type root = typeof(StandardDecoderModel.RecurrentState);
        Type[] classes = root.Assembly.GetTypes().Where(t => !t.IsAbstract && root.IsAssignableFrom(t)).ToArray();
        Assert.Equal(StateClasses.Keys.Order(), classes.Select(t => t.Name).Order());
        foreach (Type type in classes)
        {
            MethodInfo count = type.GetProperty(nameof(StandardDecoderModel.RecurrentState.CachedResetTargetCount),
                BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public).GetMethod;
            Assert.True(StateClasses[type.Name].Named == (count.DeclaringType != root), $"{type.Name} {(count.DeclaringType == root ? "does not name" : "names")} what a reset clears");
        }
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void ANewRequestGetsNothingOfTheSlotsLastOne(string family)
    {
        using var cacheFormat = KvCacheDtypeConfig.ForCurrentFlowInTests(KvCacheDtype.F32);
        BackendType backend = TestGates.PinnedGgmlBackend;
        string path = Fixture(family);
        int[][] prompts = [Tokens(17, 7, 4), Tokens(90, 5, 1)];   // after a request of 60 tokens, then after the first of these
        byte[][] unusedStates = null;
        var unused = new List<List<byte[]>>();
        using (var model = (StandardDecoderModel)ModelBase.Create(path, backend))
            foreach (int[] prompt in prompts)
            {
                string id = $"unused {prompt.Length}";
                Assert.Equal(0, ((IUnifiedBatchModel)model).EnsureSequenceSlot(id, 128));   // (kept: the next one gets no pooled slot)
                unusedStates ??= HostStates(model, id);
                AssertSame(unusedStates, HostStates(model, id), $"{family}: an unused slot's states");
                unused.Add(Generate(model, id, prompt));
            }

        // (The CPU backend keeps no device copies: the host holds every request's states.)
        foreach (bool hostHoldsTheLastRequest in backend == BackendType.GgmlCpu ? new[] { true } : new[] { false, true })
        {
            using var used = (StandardDecoderModel)ModelBase.Create(path, backend);
            string last = "last";
            Assert.Equal(0, ((IUnifiedBatchModel)used).EnsureSequenceSlot(last, 128));
            Generate(used, last, Tokens(60, 3, 7));
            Assert.Equal(StateClasses.Where(c => c.Value.Families.Contains(family)).Select(c => c.Key).Order(),
                States(used, last).Select(s => s.GetType().Name).Distinct().Order());
            Tensor[] tensors = Tensors(used, last);
            for (int i = 0; i < prompts.Length; i++)
            {
                int untouched = tensors.Count(t => GgmlBasicOps.NeverWritten(Pointer(t), Bytes(t)));
                if (hostHoldsTheLastRequest)
                {
                    CopyToHost(used, last);
                    Assert.Contains(HostStates(used, last).Zip(unusedStates), pair => !pair.First.AsSpan().SequenceEqual(pair.Second));
                }
                used.OnSequenceReleased(last);
                Assert.Equal(1, used.SlotPoolForTests.Pooled);

                string id = $"new {prompts[i].Length}";
                Assert.Equal(0, ((IUnifiedBatchModel)used).EnsureSequenceSlot(id, 128));
                Assert.Equal(0, used.SlotPoolForTests.Pooled);
                Assert.Equal(tensors.Select(Pointer), Tensors(used, id).Select(Pointer));   // (that slot)
                AssertSame(unusedStates, HostStates(used, id), $"{family}: the host's states");
                CopyToHost(used, id);
                AssertSame(unusedStates, HostStates(used, id), $"{family}: the device's states");
                AssertSame(unused[i], Generate(used, id, prompts[i]), $"{family}: the logits of {prompts[i].Length} tokens");
                output.WriteLine($"{family} on {backend}, prompt of {prompts[i].Length}: {tensors.Length} state tensors, {untouched} of them never written on the host by the slot's last request; " +
                    $"{used.DeviceStateZeroResets} reset(s) zeroed on the device so far");
                last = id;
            }
            NamesEveryTensorGraphsBind(used, last, unusedStates, family);
        }
    }

    /// <summary>The reset ggml_cuda and ggml_vulkan run, on any backend, on a slot whose states hold a request's values: it names
    /// every tensor the graphs bind and every other view of its bytes (each may have a device copy of its own), whole, and leaves
    /// the host's states an unused slot's. A class without targets declines it.</summary>
    private static void NamesEveryTensorGraphsBind(StandardDecoderModel model, string id, byte[][] unusedStates, string family)
    {
        CopyToHost(model, id);
        StandardDecoderModel.RecurrentState[] states = States(model, id);
        var named = new HashSet<(IntPtr, long)>();
        bool ran = StandardDecoderModel.TryResetCachedHostStates(states.Select(s => new[] { s }).ToArray(), (keys, lengths) =>
        {
            for (int i = 0; i < keys.Length; i++) named.Add((keys[i], lengths[i]));
            return true;
        });
        Assert.All(states, s => Assert.Equal(StateClasses[s.GetType().Name].Named, ran));
        if (!ran) return;
        foreach (StandardDecoderModel.RecurrentState state in states)
            foreach (Tensor t in state.GraphTensors.Concat(state.HostTensors.Where(view => state.GraphTensors.Any(bound => Overlap(view, bound)))))
                Assert.True(named.Contains((Pointer(t), Bytes(t))), $"{family}: a reset names no target for a tensor of {Bytes(t)} bytes that the graphs bind");
        AssertSame(unusedStates, HostStates(model, id), $"{family}: the host's states after the batched reset");
    }

    private string Fixture(string family)
    {
        string path = Path.Combine(_dir, family + ".gguf");
        return family switch
        {
            "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true }.Write(path),
            "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(path),
            "nemotron" => new NemotronSyntheticModelBuilder { Layout = "SAMSM" }.Write(path),
            "lfm3" => new Lfm3SyntheticModelBuilder { HeadDimension = 64 }.Write(path),
            "glm5next" => GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(path),
            "deepseek41" => Dsv41SyntheticModelBuilder.Fixture(),
            _ => throw new ArgumentOutOfRangeException(nameof(family)),
        };
    }

    private static int[] Tokens(int count, int step, int from)
        => Enumerable.Range(0, count).Select(i => 3 + (from + i * step + i / 5) % 40).ToArray();

    /// <summary>The prompt in one step, then four greedy tokens: every step's logits.</summary>
    private static List<byte[]> Generate(StandardDecoderModel model, string id, int[] prompt)
    {
        var unified = (IUnifiedBatchModel)model;
        var steps = new List<byte[]>();
        int[] tokens = prompt;
        for (int step = 0, length = 0; step < 5; step++)
        {
            var logits = new float[1][];
            Assert.True(unified.TryForwardUnified([id], [tokens], [length], logits));
            steps.Add(MemoryMarshal.AsBytes<float>(logits[0]).ToArray());
            length += tokens.Length;
            tokens = [Array.IndexOf(logits[0], logits[0].Max())];
        }
        return steps;
    }

    private static IntPtr Pointer(Tensor t) => TensorComputePrimitives.GetStoragePointer(t);

    private static long Bytes(Tensor t) => t.ElementCount() * t.ElementType.Size();

    private static bool Overlap(Tensor a, Tensor b)
        => (long)Pointer(a) < (long)Pointer(b) + Bytes(b) && (long)Pointer(b) < (long)Pointer(a) + Bytes(a);

    private static StandardDecoderModel.RecurrentState[] States(StandardDecoderModel model, string id)
        => Enumerable.Range(0, model.Config.NumLayers).Select(l => model.RecurrentStateForProbe(id, l)).Where(s => s != null).ToArray();

    /// <summary>Every tensor of the slot's states, views too: each may have a device copy of its own.</summary>
    private static Tensor[] Tensors(StandardDecoderModel model, string id)
        => States(model, id).SelectMany(s => s.HostTensors).Where(t => t != null).ToArray();

    /// <summary>The slot's states as host memory holds them: their tensors, then what each keeps beside them.</summary>
    private static byte[][] HostStates(StandardDecoderModel model, string id)
        => Tensors(model, id).Select(t =>
        {
            var values = new byte[Bytes(t)];
            Marshal.Copy(Pointer(t), values, 0, values.Length);
            return values;
        }).Concat(States(model, id).Select(s => s.HostCheckpointBytes())).ToArray();

    /// <summary>Every device copy of the slot's states written into host memory (nothing where a backend keeps none).</summary>
    private static void CopyToHost(StandardDecoderModel model, string id)
    {
        foreach (Tensor t in Tensors(model, id)) GgmlBasicOps.SyncHostBuffer(Pointer(t), Bytes(t));
    }

    private static void AssertSame(IReadOnlyList<byte[]> want, IReadOnlyList<byte[]> got, string what)
    {
        Assert.Equal(want.Count, got.Count);
        for (int i = 0; i < want.Count; i++)
        {
            Assert.Equal(want[i].Length, got[i].Length);
            int at = want[i].AsSpan().CommonPrefixLength(got[i]) / sizeof(float) * sizeof(float);
            Assert.True(at == want[i].Length, at == want[i].Length ? ""
                : $"{what}: {i} of {want.Count}, value {at / sizeof(float)} is {BitConverter.ToSingle(got[i], at):R}, on an unused slot {BitConverter.ToSingle(want[i], at):R}");
        }
    }
}
