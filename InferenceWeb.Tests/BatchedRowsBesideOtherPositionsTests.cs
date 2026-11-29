// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A sequence's decode rows in a batched unified step are the rows it decodes alone, bit for bit, whatever position the
/// sequence beside it is at: the same prompt length (every row at the same position) and a longer one (the rows apart).
/// On Qwen3.8 Flash Next on ggml_cuda, four greedy requests admitted together decoded each request's solo stream when their
/// prompts were all 256 tokens, and one stopped at 55 tokens (an end-of-text near-tie) in six of six runs when the prompts
/// were 256, 264, 272 and 280 tokens, as it did whenever a request was admitted while the others decoded.
/// </summary>
public sealed class BatchedRowsBesideOtherPositionsTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("rows-beside").FullName;
    private readonly ITestOutputHelper _output;

    public BatchedRowsBesideOtherPositionsTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private string Fixture(string family) => family switch
    {
        "qwen4exp" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e.gguf"), indexerTopK: 64, qsa: false),
        "qwen4exp-qsa" => Qwen4ExpSyntheticModelBuilder.Write(Path.Combine(_dir, "q4e-qsa.gguf"), indexerTopK: 64, qsa: true),
        "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 4, UntiedOutput = true }.Write(Path.Combine(_dir, "q35.gguf")),
        "mistral3" => new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }.Write(Path.Combine(_dir, "mistral3.gguf")),
        "lfm3" => new Lfm3SyntheticModelBuilder { UntiedOutput = true }.Write(Path.Combine(_dir, "lfm3.gguf")),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    private static int[] Prompt(int length, int salt) => Enumerable.Range(0, length).Select(i => 30 + (i * 13 + salt * 7) % 160).ToArray();

    private static int Token(int s, int t) => 40 + (t * 31 + s * 17) % 150;

    private const int Steps = 6;

    /// <summary>Sequence a's decode rows (its prompt, then <see cref="Steps"/> teacher-forced tokens), alone or with b beside it
    /// from its first decode step (b's prompt <paramref name="otherPrompt"/> tokens long, prefilled on its own first).</summary>
    private static List<float[]> RowsOfA(ModelBase model, int otherPrompt, string tag)
    {
        var unified = Assert.IsAssignableFrom<IUnifiedBatchModel>(model);
        var runtime = Assert.IsAssignableFrom<StandardDecoderModel>(model);
        string a = "a" + tag, b = "b" + tag;
        int[] promptA = Prompt(9, 0);
        var rows = new List<float[]>();
        unified.EnsureSequenceSlot(a, 256);
        var one = new float[1][];
        Assert.True(unified.TryForwardUnified(new[] { a }, new[] { promptA }, new[] { 0 }, one));
        int startA = promptA.Length, startB = 0;
        bool pair = otherPrompt > 0;
        if (pair)
        {
            int[] promptB = Prompt(otherPrompt, 1);
            unified.EnsureSequenceSlot(b, 256);
            Assert.True(unified.TryForwardUnified(new[] { b }, new[] { promptB }, new[] { 0 }, one));
            startB = promptB.Length;
        }
        for (int t = 0; t < Steps; t++)
        {
            string[] ids = pair ? new[] { a, b } : new[] { a };
            int[][] tokens = pair ? new[] { new[] { Token(0, t) }, new[] { Token(1, t) } } : new[] { new[] { Token(0, t) } };
            int[] at = pair ? new[] { startA, startB } : new[] { startA };
            var logits = new float[ids.Length][];
            Assert.True(unified.TryForwardUnified(ids, tokens, at, logits));
            rows.Add((float[])logits[0].Clone());
            startA++;
            startB++;
        }
        runtime.OnSequenceReleased(a);
        if (pair) runtime.OnSequenceReleased(b);
        return rows;
    }

    private void AssertRowsBesideOthers(string family, BackendType backend)
    {
        string path = Fixture(family);
        using ModelBase model = ModelBase.Create(path, backend);
        List<float[]> alone = RowsOfA(model, 0, "1");
        var failures = new List<string>();
        foreach (int other in new[] { 9, 16, 30 })
        {
            List<float[]> beside = RowsOfA(model, other, "o" + other);
            for (int i = 0; i < Steps; i++)
            {
                if (alone[i].AsSpan().SequenceEqual(beside[i])) continue;
                double worst = 0;
                for (int v = 0; v < alone[i].Length; v++) worst = Math.Max(worst, Math.Abs(alone[i][v] - beside[i][v]));
                failures.Add($"b's prompt {other} (a's 9): a's decode row {i} differs (largest {worst:E2})");
                break;
            }
        }
        _output.WriteLine($"{family} on {backend}: " + (failures.Count == 0 ? "every row bit for bit" : string.Join("; ", failures)));
        Assert.True(failures.Count == 0, $"{family} on {backend}: " + string.Join("; ", failures));
    }

    [Theory]
    [InlineData("qwen4exp")]
    [InlineData("qwen4exp-qsa")]
    [InlineData("qwen35")]
    [InlineData("mistral3")]
    [InlineData("lfm3")]
    public void GgmlRowsBesideOtherPositionsAreTheRowsAlone(string family) => AssertRowsBesideOthers(family, TestGates.PinnedGgmlBackend);

    [CudaTheory]
    [InlineData("qwen4exp")]
    [InlineData("qwen4exp-qsa")]
    [InlineData("qwen35")]
    public void DirectCudaRowsBesideOtherPositionsAreTheRowsAlone(string family) => AssertRowsBesideOthers(family, BackendType.Cuda);
}
