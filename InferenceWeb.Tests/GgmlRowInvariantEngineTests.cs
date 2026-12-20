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
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// With ggml_cuda's row-invariant steps on (TS_GGML_ROW_INVARIANT_DECODE=1), greedy requests served together are their lone
/// runs, token for token: four prompts of 40 to 300 tokens submitted at once, and the same four one at a time. The decode
/// steps were already row-invariant; the prompts were not: the scheduler prefilled them in one step (and cut a prompt by the
/// requests beside it), which rounded apart from the prompt run alone, and the requests' texts parted (Qwen4-35B-A3B on an
/// A40: three of four, one at its first token). Under the switch every prompt is computed alone, in the same chunks as a lone
/// request's (IUnifiedBatchModel.PromptStepsAloneChunk).
/// </summary>
public sealed class GgmlRowInvariantEngineTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("ggml-rowinv-engine").FullName;
    private readonly ITestOutputHelper _output;

    public GgmlRowInvariantEngineTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private const int NewTokens = 48;

    private string Fixture(string family) => family switch
    {
        "qwen35" => new Qwen35DenseSyntheticModelBuilder { Layers = 8, UntiedOutput = true, Width = 1024 }
            .Write(Path.Combine(_dir, "q35.gguf")),
        "gemma4" => new Gemma4DenseSyntheticModelBuilder().Write(Path.Combine(_dir, "gemma4.gguf")),
        // Routed experts: ggml-cuda fuses a token's weighted routes into one sum (moe_weighted_reduction) where the allocator
        // placed the step's tensors apart, which a step of other sequences or rows did not, and the fused sum rounds
        // otherwise (an A40 had parted one of four requests from its lone run, GGML_CUDA_DISABLE_FUSION=1 holding it):
        // under the switch every step sums them unfused.
        "qwen35moe" => new Qwen35MoeSyntheticModelBuilder { Layers = 4 }.Write(Path.Combine(_dir, "q35moe.gguf")),
        _ => throw new ArgumentOutOfRangeException(nameof(family)),
    };

    [GgmlTheory(BackendType.GgmlCuda)]
    [InlineData("qwen35")]
    [InlineData("gemma4")]
    [InlineData("qwen35moe")]
    public async Task GreedyRequestsServedTogetherAreTheirLoneRuns(string family)
    {
        using IDisposable invariant = RowInvariantGgmlCuda.On();
        using ModelBase model = ModelBase.Create(Fixture(family), BackendType.GgmlCuda);
        int vocab = model.Config.VocabSize;
        int[][] prompts = new[] { 40, 75, 120, 300 }
            .Select((n, p) => Enumerable.Range(0, n).Select(i => 3 + (i * 37 + p * 11 + i / 7) % (vocab - 6)).ToArray()).ToArray();
        var alone = new int[prompts.Length][];
        for (int p = 0; p < prompts.Length; p++) alone[p] = (await Serve(model, new[] { prompts[p] }))[0];
        int[][] together = await Serve(model, prompts);
        var apart = new List<string>();
        for (int p = 0; p < prompts.Length; p++)
        {
            int at = 0;
            while (at < NewTokens && alone[p][at] == together[p][at]) at++;
            if (at < NewTokens) apart.Add($"request {p} ({prompts[p].Length}-token prompt) parts at token {at}");
        }
        _output.WriteLine($"{family}: " + (apart.Count == 0 ? $"4 requests together, {NewTokens} tokens each, their lone runs" : string.Join("; ", apart)));
        Assert.True(apart.Count == 0, $"{family}: " + string.Join("; ", apart));
    }

    private static async Task<int[][]> Serve(ModelBase model, int[][] prompts)
    {
        var cfg = new SchedulerConfig
        {
            MaxNumBatchedTokens = 4096,
            MaxNumRunningSequences = prompts.Length,
            NumBlocks = 512,
            BlockSize = 16,
            EnablePrefixCaching = false,
        };
        using var engine = new InferenceEngine(model, cfg, NullLogger.Instance);
        var sampling = SamplingConfig.Greedy;
        sampling.IgnoreEos = true;
        sampling.StopRepetition = false;
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(5));
        var runs = prompts.Select(async (prompt, i) =>
        {
            var handle = engine.SubmitRequest(new SequenceState($"r{i}-{Guid.NewGuid():N}", prompt, NewTokens, cfg.BlockSize, sampling), timeout.Token);
            var tokens = new List<int>();
            await foreach (int t in handle.Tokens.ReadAllAsync(timeout.Token)) tokens.Add(t);
            await handle.Completion.WaitAsync(timeout.Token);
            return tokens.ToArray();
        }).ToArray();
        return await Task.WhenAll(runs);
    }
}
