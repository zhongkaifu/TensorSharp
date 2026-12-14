// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The frozen second-arithmetic record of decision D33 (Glm5NextSecondArithmetic): always run, on every pin, so the fixture the
// real-weight tests assert against cannot go missing or drift from its own counts.
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using TensorSharp;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

public sealed class Glm5NextSecondArithmeticTests(ITestOutputHelper output)
{
    /// <summary>Each lane's counts are its cases' (first partings by stream, the widest first gap, the partings by position).</summary>
    [Fact]
    public void EveryLaneRecordIsItsOwnCasesSummed()
    {
        using Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream("InferenceWeb.Tests.Fixtures.Glm5Next.LegacyRealWeights.second-arithmetic.json")!;
        using JsonDocument doc = JsonDocument.Parse(s);
        Assert.Equal("D33", doc.RootElement.GetProperty("rule").GetString());
        foreach (JsonProperty lane in doc.RootElement.GetProperty("lanes").EnumerateObject())
        {
            Glm5NextSecondArithmetic record = Glm5NextSecondArithmetic.Lanes[lane.Name];
            var cases = lane.Value.GetProperty("cases").EnumerateArray().ToList();
            Assert.Equal(record.Streams, cases.Count);
            var firsts = cases.Where(c => c.GetProperty("first").ValueKind != JsonValueKind.Null).Select(c => c.GetProperty("first").GetProperty("gap").GetDouble()).ToList();
            Assert.Equal(record.StreamsIdentical, cases.Count - firsts.Count);
            Assert.Equal(record.FirstHard, firsts.Count(g => g > Glm5NextSecondArithmetic.TieNats));
            Assert.Equal(record.FirstNearTie, firsts.Count(g => g <= Glm5NextSecondArithmetic.TieNats));
            Assert.Equal(record.WidestFirstNats, firsts.DefaultIfEmpty(0).Max());
            Assert.Equal(record.Hard, cases.Sum(c => c.GetProperty("hard").GetArrayLength()));
            Assert.Equal(record.NearTie, cases.Sum(c => c.GetProperty("near_tie").GetArrayLength()));
            Assert.Equal(record.Positions, cases.Sum(c => c.GetProperty("tokens").GetInt32()));
            output.WriteLine($"{lane.Name}: {record.Streams} streams ({record.StreamsIdentical} identical), first partings {record.FirstNearTie} near-tie / " +
                $"{record.FirstHard} hard, widest {record.WidestFirstNats} nat; {record.Hard} hard and {record.NearTie} near-tie partings of {record.Positions} positions");
        }
        // The VM lanes carry a record: ggml_cuda and direct CUDA (the legacy's two arithmetics), ggml_vulkan (D48).
        Assert.NotNull(Glm5NextSecondArithmetic.For(BackendType.GgmlCuda));
        Assert.NotNull(Glm5NextSecondArithmetic.For(BackendType.Cuda));
        Assert.NotNull(Glm5NextSecondArithmetic.For(BackendType.GgmlVulkan));
    }

    /// <summary>The rule's arithmetic: hard first partings no more a stream than the record's, rounded down; the widest no wider
    /// than its widest; a lane without a record allows none past 0.05 nat.</summary>
    [Fact]
    public void TheRuleScalesTheRecordsRateToTheStreams()
    {
        Glm5NextSecondArithmetic ggml = Glm5NextSecondArithmetic.For(BackendType.GgmlCuda);
        Assert.Equal(8, ggml.Streams);
        Assert.Equal(4, ggml.FirstHard);
        Assert.Equal(4, ggml.HardFirstPartingsAllowed(8));
        Assert.Equal(2, ggml.HardFirstPartingsAllowed(4));
        Assert.Equal(2, ggml.HardFirstPartingsAllowed(5));
        Assert.Equal(0, ggml.HardFirstPartingsAllowed(1));
        // S3's runtime arm on the same cases (design §7.6): 4 hard first partings of 8 streams, the widest 1.03919 nat - passes.
        Glm5NextSecondArithmetic.AssertFirstPartings(BackendType.GgmlCuda, "S3 runtime ggml_cuda", 8,
            new List<(string, double)> { ("greedy-0", 0.13313), ("greedy-1", 0.17428), ("greedy-2", 0.01005), ("greedy-3", 1.03919),
                ("greedy-4", 0.04553), ("greedy-6", 0.35484), ("greedy-7", 0.0006) }, output);
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => Glm5NextSecondArithmetic.AssertFirstPartings(BackendType.GgmlCuda, "too many", 4,
            new List<(string, double)> { ("a", 0.1), ("b", 0.2), ("c", 0.3) }, output));
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => Glm5NextSecondArithmetic.AssertFirstPartings(BackendType.GgmlCuda, "too wide", 8,
            new List<(string, double)> { ("a", 1.5) }, output));
        Glm5NextSecondArithmetic.AssertFirstPartings(BackendType.GgmlMetal, "no record", 4, new List<(string, double)> { ("a", 0.04) }, output);
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => Glm5NextSecondArithmetic.AssertFirstPartings(BackendType.GgmlMetal, "no record", 4,
            new List<(string, double)> { ("a", 0.06) }, output));
    }
}
