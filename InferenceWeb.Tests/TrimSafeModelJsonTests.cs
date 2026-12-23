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
    public void TimingReportKeepsNestedCountersAndNullFields()
    {
        var report = new MuseSparkPhaseReport(1, "test", 2, 3, false, 4.5, new() { ["Setup"] = 4.5 },
            [new Dictionary<string, double> { ["AttentionInputCopy"] = 1.25 }], [1],
            host_pool_before: new GgmlMemoryPoolStatistics(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, false));
        Assert.Equal(JsonSerializer.Serialize(report),
            JsonSerializer.Serialize(report, ModelJsonContext.Default.MuseSparkPhaseReport));
    }
}
