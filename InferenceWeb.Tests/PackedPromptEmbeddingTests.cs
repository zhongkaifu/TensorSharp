// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using static InferenceWeb.Tests.SyntheticGguf;

namespace InferenceWeb.Tests;

public sealed class PackedPromptEmbeddingTests
{
    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData((int)GgmlType.IQ4_NL)]
    [InlineData((int)GgmlType.BF16)]
    [InlineData((int)GgmlType.F16)]
    [InlineData((int)GgmlType.Q8_0)]
    [InlineData((int)GgmlType.Q5_K)]
    public void CudaExpandedRowsMatchHostEmbeddings(int format)
        => CheckPrompt(BackendType.GgmlCuda, (GgmlType)format);

    [GgmlFact(BackendType.GgmlMetal)]
    public void MetalExpandedIq4RowsMatchHostEmbeddings()
        => CheckPrompt(BackendType.GgmlMetal, GgmlType.IQ4_NL);

    private static void CheckPrompt(BackendType backend, GgmlType format)
    {
        string directory = Directory.CreateTempSubdirectory("ts-packed-embedding-").FullName;
        using var environment = new NativeEnvScope();
        try
        {
            string path = Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(directory, "qwen4.gguf"), embeddingType: format,
                indexerHeads: 4);
            const string id = "prompt";
            int[][] chunks = [
                Enumerable.Range(0, 256).Select(i => (i * 7) % Qwen4ExpSyntheticModelBuilder.Vocab).ToArray(),
                Enumerable.Range(0, 160).Select(i => (i * 11 + 1) % Qwen4ExpSyntheticModelBuilder.Vocab).ToArray(),
                [0, 0, Qwen4ExpSyntheticModelBuilder.Vocab - 1],
            ];

            (float[][] Logits, long InputBytes) Run(bool packed)
            {
                environment.Set("TS_PACKED_PROMPT_EMBEDDING", packed ? "1" : "0");
                using var model = new Qwen4ExpRuntimeModel(path, backend);
                var runtime = (IUnifiedBatchModel)model;
                Assert.Equal(0, runtime.EnsureSequenceSlot(id, 512));
                var logits = new List<float[]>();
                long inputBytes = model.Census.InputBytes;
                Assert.True(runtime.TryForwardUnifiedRows([id], [chunks[0]], [0], new float[1][], [false],
                    new float[1][], new float[1][]));
                int position = chunks[0].Length;
                foreach (int[] chunk in chunks.AsSpan(1))
                {
                    var output = new float[1][];
                    Assert.True(runtime.TryForwardUnified([id], [chunk], [position], output));
                    logits.Add((float[])output[0].Clone());
                    position += chunk.Length;
                }
                model.OnSequenceReleased(id);
                model.ResetKVCache();
                var specLogits = new float[model.Config.VocabSize];
                model.SpecForwardPrompt(chunks[1], null, specLogits);
                logits.Add(specLogits);
                return (logits.ToArray(), model.Census.InputBytes - inputBytes);
            }

            var baseline = Run(packed: false);
            var candidate = Run(packed: true);
            for (int i = 0; i < baseline.Logits.Length; i++)
                Assert.True(MemoryMarshal.Cast<float, int>(baseline.Logits[i].AsSpan())
                    .SequenceEqual(MemoryMarshal.Cast<float, int>(candidate.Logits[i].AsSpan())));

            long rowBytes = NativeDequant.RowSize((int)format, Qwen4ExpSyntheticModelBuilder.Hidden);
            long expectedSavings = (chunks[0].Length + 2 * chunks[1].Length)
                * (Qwen4ExpSyntheticModelBuilder.Hidden * sizeof(float) - rowBytes - sizeof(int));
            Assert.Equal(expectedSavings, baseline.InputBytes - candidate.InputBytes);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
