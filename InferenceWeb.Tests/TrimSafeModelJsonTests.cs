// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

public sealed class TrimSafeModelJsonTests
{
    [Fact]
    public void TranscriptionJsonPreservesNamesUnicodeRoundingAndNullOmission()
    {
        var response = new TranscriptionResult
        {
            Text = " 你好 ", Task = "transcribe", Duration = 2.12349,
            Segments = [
                new() { Id = 3, Start = 0.25, End = 2, Text = " 你好 ", Tokens = [42],
                    AvgLogprob = -0.12345678, CompressionRatio = 1.12345678, NoSpeechProb = 0.12345678,
                    Words = [new() { Word = " 你好 ", Start = 0.25, End = 2, Probability = 0.5 }] },
            ],
        };
        Assert.Equal("""{"text":"你好"}""", TranscriptFormats.Render(response, "json"));
        const string withoutWords = """{"task":"transcribe","duration":2.123,"text":"你好","segments":[{"id":3,"seek":0,"start":0.25,"end":2,"text":" 你好 ","tokens":[42],"temperature":0,"avg_logprob":-0.123457,"compression_ratio":1.123457,"no_speech_prob":0.123457}]}""";
        Assert.Equal(withoutWords, TranscriptFormats.Render(response, "verbose_json"));
        Assert.Equal(withoutWords[..^1] + ""","words":[{"word":"你好","start":0.25,"end":2,"probability":0.5}]}""",
            TranscriptFormats.Render(response, "verbose_json", words: true));
    }

    [Fact]
    public void DistributedMetadataIdentityRetainsLegacyBytesForEveryGgufMetadataType()
    {
        string path = Path.Combine(Path.GetTempPath(), "trim-json-" + Guid.NewGuid().ToString("N") + ".gguf");
        try
        {
            GlmDsaSyntheticModelBuilder.Write(path);
            using var file = new GgufFile(path);
            object?[] values =
            [
                null, true, "雪", (byte)255, (sbyte)-23, (ushort)65000, (short)-30000,
                uint.MaxValue, int.MinValue, ulong.MaxValue, long.MinValue, 1.25f, -0.5,
                new[] { false, true }, new[] { null, "雪" }, new byte[] { 255, 17 }, new sbyte[] { -23, 0 },
                new ushort[] { 65000 }, new short[] { -30000 }, new[] { uint.MaxValue }, new[] { int.MinValue },
                new[] { ulong.MaxValue }, new[] { long.MinValue }, new[] { 1.25f, -0f }, new[] { -0.5, 0d },
            ];
            for (int i = 0; i < values.Length; i++) file.Metadata[$"trim-test.{i}"] = values[i]!;

            using var legacy = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            void Append(byte[] bytes)
            {
                Span<byte> length = stackalloc byte[4];
                BinaryPrimitives.WriteInt32LittleEndian(length, bytes.Length);
                legacy.AppendData(length);
                legacy.AppendData(bytes);
            }
            void Text(string value) => Append(Encoding.UTF8.GetBytes(value));
            Text("TensorSharp.GGUF.metadata.v1");
            Append(JsonSerializer.SerializeToUtf8Bytes(file.Version));
            foreach (var pair in file.Metadata.OrderBy(x => x.Key, StringComparer.Ordinal))
            {
                Text("metadata");
                Text(pair.Key);
                Text(pair.Value?.GetType().FullName ?? "null");
                Append(JsonSerializer.SerializeToUtf8Bytes(pair.Value));
            }
            foreach (var pair in file.Tensors.OrderBy(x => x.Key, StringComparer.Ordinal))
            {
                Text("tensor");
                Text(pair.Key);
                Append(JsonSerializer.SerializeToUtf8Bytes(new
                {
                    pair.Value.Name, Type = (uint)pair.Value.Type, pair.Value.Shape, pair.Value.Offset
                }));
            }
            Assert.Equal(Convert.ToHexString(legacy.GetHashAndReset()), NativeDistributedExecution.MetadataIdentity(file));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void TimingReportKeepsNestedCountersAndNullFields()
    {
        var report = new MuseSparkPhaseReport(1, "test", 2, 3, false, 4.5, new() { ["Setup"] = 4.5 },
            [new Dictionary<string, double> { ["AttentionInputCopy"] = 1.25 }], [1],
            host_pool_before: new GgmlMemoryPoolStatistics(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, false));
        Assert.Equal(JsonSerializer.Serialize(report),
            JsonSerializer.Serialize(report, ModelJsonContext.Default.MuseSparkPhaseReport));
    }
}
