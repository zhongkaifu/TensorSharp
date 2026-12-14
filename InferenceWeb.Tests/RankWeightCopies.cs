// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using TensorSharp.GGML;
using TensorSharp.Models;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Every rank's device copies of its quantized shards and expert stacks, read back from the devices (a multi-device process: one
/// rank's cache at a time), to hold a load whose copies the file loader assembled from pieces of the model files against one
/// whose copies were cut on the host (StandardDecoderModel.FilePiecesForTests).
/// </summary>
internal static class RankWeightCopies
{
    /// <summary>The SHA-256 of each rank's device copy, by weight name and device slot.</summary>
    public static Dictionary<(string Name, int Device), string> Hashes(StandardDecoderModel model)
    {
        var hashes = new Dictionary<(string, int), string>();
        foreach (var (name, device, key, bytes) in model.RankWeightCopiesForTests())
        {
            byte[] copy = GgmlBasicOps.ReadRankDeviceCopy(device, key, bytes);
            Assert.True(copy != null, $"{name}: device {device} holds no copy of its {bytes} bytes");
            hashes[(name, device)] = Convert.ToHexString(SHA256.HashData(copy));
        }
        return hashes;
    }

    /// <summary>Every device copy of <paramref name="actual"/> is <paramref name="expected"/>'s, byte for byte, and they hold the
    /// same copies.</summary>
    public static void AssertEqual(Dictionary<(string Name, int Device), string> expected, Dictionary<(string Name, int Device), string> actual,
        ITestOutputHelper output, string label)
    {
        Assert.Equal(expected.Keys.OrderBy(k => k.Name, StringComparer.Ordinal).ThenBy(k => k.Device),
            actual.Keys.OrderBy(k => k.Name, StringComparer.Ordinal).ThenBy(k => k.Device));
        string[] differ = expected.Where(kv => actual[kv.Key] != kv.Value).Select(kv => $"{kv.Key.Name}@{kv.Key.Device}").ToArray();
        Assert.True(differ.Length == 0, $"{label}: {differ.Length} device copies differ: {string.Join(", ", differ.Take(8))}");
        output.WriteLine($"{label}: {expected.Count} device copies byte for byte");
    }
}
