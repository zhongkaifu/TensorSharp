// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Decision D33 of docs/design/glm53flash-unified.md: real-weight greedy streams on a lane with a record are held to how far the
// legacy's other arithmetic (its native ggml_cuda executor or its direct-CUDA engine) parts from the lane's own legacy greedy
// streams, not to a fixed 0.05-nat near-tie bound, which the legacy itself fails there (D48 measured ggml_vulkan's the same way).
// The records are frozen in Fixtures/Glm5Next/LegacyRealWeights/second-arithmetic.json
// (eng/validation/glm53flash-freeze-second-arithmetic.py; its README section says where each lane's numbers come from). A lane
// without a record keeps 0.05 nat.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using TensorSharp;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>A lane's frozen second-arithmetic record (D33): the legacy's other engine teacher-forced on the lane's legacy greedy
/// streams, by the reference's own top-10 margins.</summary>
internal sealed record Glm5NextSecondArithmetic(string Lane, int Streams, int StreamsIdentical, int FirstNearTie, int FirstHard,
    double WidestFirstNats, int Positions, int NearTie, int Hard)
{
    /// <summary>The near-tie class (nats): a parting this close is a tie on any lane, and the bound on a lane with one legacy
    /// arithmetic (§6.1).</summary>
    internal const double TieNats = 0.05;

    private const string Resource = "InferenceWeb.Tests.Fixtures.Glm5Next.LegacyRealWeights.second-arithmetic.json";

    private static readonly Lazy<Dictionary<string, Glm5NextSecondArithmetic>> s_lanes = new(Load);

    /// <summary>The fixture's lanes by name (ggml_cuda, cuda, ggml_vulkan).</summary>
    internal static IReadOnlyDictionary<string, Glm5NextSecondArithmetic> Lanes => s_lanes.Value;

    /// <summary>The record of <paramref name="backend"/>'s lane, or null where there is none (0.05 nat).</summary>
    internal static Glm5NextSecondArithmetic For(BackendType backend)
        => backend switch
        {
            BackendType.GgmlCuda => Lanes.GetValueOrDefault("ggml_cuda"),
            BackendType.Cuda => Lanes.GetValueOrDefault("cuda"),
            BackendType.GgmlVulkan => Lanes.GetValueOrDefault("ggml_vulkan"),
            _ => null,
        };

    /// <summary>The most hard first partings (past <see cref="TieNats"/>) <paramref name="streams"/> streams may show: no more a
    /// stream than the record's (rounded down).</summary>
    internal int HardFirstPartingsAllowed(int streams) => FirstHard * streams / Streams;

    /// <summary>
    /// D33 on the first partings of <paramref name="streams"/> greedy streams from their references (<paramref name="partings"/>:
    /// one per stream that parted, its gap in nats below the reference's token by a reference run's logits there; a stream that
    /// did not part has none): on a lane with a record, the hard ones no more frequent a stream than the record's and the widest
    /// no wider than its widest; elsewhere every gap within <see cref="TieNats"/>. Prints the verdict's numbers either way.
    /// </summary>
    internal static void AssertFirstPartings(BackendType lane, string label, int streams, IReadOnlyList<(string Where, double Gap)> partings,
        ITestOutputHelper output)
    {
        Assert.True(partings.Count <= streams, $"{label}: {partings.Count} partings of {streams} streams");
        Glm5NextSecondArithmetic record = For(lane);
        var hard = partings.Where(p => !(p.Gap <= TieNats)).ToList();
        double widest = partings.Count == 0 ? 0 : partings.Max(p => p.Gap);
        string list = string.Join("; ", partings.Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.Where} {p.Gap:F4}")));
        if (record == null)
        {
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{label}: {streams - partings.Count}/{streams} streams identical, {hard.Count} first partings past {TieNats} nat (no second-arithmetic record on {lane}: none allowed)")
                + (partings.Count > 0 ? $": {list}" : ""));
            Assert.True(hard.Count == 0, $"{label}: {hard.Count} partings past the near-tie bound ({TieNats} nat): {list}");
            return;
        }
        int allowed = record.HardFirstPartingsAllowed(streams);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"{label}: {streams - partings.Count}/{streams} streams identical; first partings {partings.Count - hard.Count} near-tie, {hard.Count} hard " +
            $"(D33 on {record.Lane}: at most {allowed}, the legacy's second arithmetic {record.FirstHard} of {record.Streams}), widest {widest:F4} nat " +
            $"(at most {record.WidestFirstNats:F4})") + (partings.Count > 0 ? $": {list}" : ""));
        Assert.True(hard.Count <= allowed,
            $"{label}: {hard.Count} hard first partings of {streams} streams, more a stream than the legacy's second arithmetic on {record.Lane} " +
            $"({record.FirstHard} of {record.Streams}): {list}");
        Assert.True(widest <= record.WidestFirstNats,
            string.Create(CultureInfo.InvariantCulture, $"{label}: a first parting {widest:F4} nat wide, past the legacy's second arithmetic's widest on {record.Lane} ({record.WidestFirstNats:F4}): {list}"));
    }

    private static Dictionary<string, Glm5NextSecondArithmetic> Load()
    {
        using Stream s = Assembly.GetExecutingAssembly().GetManifestResourceStream(Resource)
            ?? throw new InvalidOperationException($"missing embedded fixture {Resource}");
        using JsonDocument doc = JsonDocument.Parse(s);
        var lanes = new Dictionary<string, Glm5NextSecondArithmetic>();
        foreach (JsonProperty lane in doc.RootElement.GetProperty("lanes").EnumerateObject())
        {
            JsonElement e = lane.Value;
            lanes[lane.Name] = new Glm5NextSecondArithmetic(lane.Name, e.GetProperty("streams").GetInt32(), e.GetProperty("streams_identical").GetInt32(),
                e.GetProperty("first_near_tie").GetInt32(), e.GetProperty("first_hard").GetInt32(), e.GetProperty("widest_first_nats").GetDouble(),
                e.GetProperty("positions").GetInt32(), e.GetProperty("near_tie").GetInt32(), e.GetProperty("hard").GetInt32());
        }
        return lanes;
    }
}
