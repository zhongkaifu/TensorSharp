// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Text;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Video;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server;

namespace InferenceWeb.Tests;

/// <summary>
/// A clip of speech written down in several languages at once, of which the likeliest is kept: how a request adds up its likelihood
/// and gives up, and the requests about a clip on the engine with a toy model that hears.
/// </summary>
public sealed class SpeechWritingTests(SophonSyntheticCompanion files) : IClassFixture<SophonSyntheticCompanion>
{
    private const int End = 3;

    /// <summary>A row of scores whose <paramref name="token"/> is the likeliest, with the probability given.</summary>
    private static float[] Row(int token, double p)
    {
        var row = new float[8];
        Array.Fill(row, 5f);
        row[token] = 5f + (float)Math.Log(p / ((1 - p) / 7));
        return row;
    }

    private static DriverSlot Step(SpeechWritingDriver driver, int token, double p)
    {
        Assert.True(driver.NextNeedsLogits);
        Assert.False(driver.NextNeedsHidden);
        float[] row = Row(token, p);
        // The draw may use the row up.
        return driver.Next(row, null, () => token);
    }

    [Fact]
    public void ARequestAddsUpHowLikelyItsWordsAre()
    {
        using var driver = new SpeechWritingDriver(new SpeechWritingDriver.Contest(1), token => token == End);
        Assert.Equal(DriverSlot.Text(1), Step(driver, 1, 0.5));
        Assert.Equal(DriverSlot.Text(4), Step(driver, 4, 0.25));
        Assert.False(driver.IsWhole);
        Assert.Equal(Math.Log(0.5) + Math.Log(0.25), driver.LogLikelihood, 5);
        Assert.Equal(DriverSlot.Stop(), Step(driver, End, 0.8));
        Assert.True(driver.IsWhole);
        // Its end counts, and is not one of its words.
        Assert.Equal(Math.Log(0.5) + Math.Log(0.25) + Math.Log(0.8), driver.LogLikelihood, 5);
        Assert.Equal(new[] { 1, 4 }, driver.Tokens);
        Assert.False(driver.NextNeedsLogits);
        Assert.Equal(DriverSlot.Stop(), driver.Next(null, null, () => throw new InvalidOperationException("over")));
    }

    [Fact]
    public void ARequestEndsAsSoonAsAnotherIsLikelier()
    {
        var contest = new SpeechWritingDriver.Contest(1);
        using SpeechWritingDriver first = new(contest, token => token == End), second = new(contest, token => token == End), third = new(contest, token => token == End);
        // Nothing is given up while none is done, however unlikely.
        Assert.Equal(DriverSlot.Text(1), Step(first, 1, 0.9));
        Assert.Equal(DriverSlot.Text(1), Step(second, 1, 0.3));
        Assert.Equal(DriverSlot.Text(1), Step(third, 1, 0.2));
        Assert.Equal(DriverSlot.Stop(), Step(first, End, 0.9));   // ln 0.81 = -0.2
        // Less likely, but by less than the margin (ln 0.3 = -1.2, just above -1.21): it goes on, and may still count for more.
        Assert.Equal(DriverSlot.Text(1), Step(second, 1, 0.999));
        Assert.Equal(DriverSlot.Stop(), Step(third, 1, 0.99));
        Assert.False(third.IsWhole);
        Assert.False(third.NextNeedsLogits);
        Assert.Equal(DriverSlot.Stop(), Step(second, 1, 0.9));
        Assert.False(second.IsWhole);
    }

    [Fact]
    public void ALikelierOneThatEndsLaterWins()
    {
        var contest = new SpeechWritingDriver.Contest(0);
        using SpeechWritingDriver first = new(contest, token => token == End), second = new(contest, token => token == End);
        Assert.Equal(DriverSlot.Stop(), Step(first, End, 0.3));
        for (int i = 0; i < 5; i++) Assert.Equal(DriverSlot.Text(2), Step(second, 2, 0.95));
        Assert.Equal(DriverSlot.Stop(), Step(second, End, 0.95));
        Assert.True(first.IsWhole && second.IsWhole);
        Assert.True(second.LogLikelihood > first.LogLikelihood);
    }

    // ================================================================ on the engine

    /// <summary>The toy thinker with its ear, asked to write: what it writes means nothing, and is another thing for each language.</summary>
    private sealed class Writer(string path) : Qwen3Model(path, BackendType.Cpu), ISpeechTranscribingModel
    {
        public bool WritesDownSpeech => true;

        // The toy has no chat template: the clip's place is in the text.
        public (string System, string Text) TranscriptionPrompt(string language) => (language == null ? "Write." : $"Write in {language}.", "<|audio|>");

        public IReadOnlyList<string> LanguagesToName => new[] { "zh", "ja" };
    }

    private ModelService Service()
    {
        var service = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => new Writer(path));
        service.LoadModel(files.Thinker, files.Ear, "cpu");
        return service;
    }

    private static string Clip(double seconds, int seed)
    {
        string path = Path.Combine(Path.GetTempPath(), $"ts-speech-writing-{Guid.NewGuid():N}.wav");
        WavWriter.Write(path, new[] { SophonSyntheticCompanion.Clip(seconds, seed) }, 16000);
        return path;
    }

    private static async Task<string> WrittenIn(ModelService service, string clip, string language, int tokens)
    {
        var words = new StringBuilder();
        await foreach (WrittenToken token in service.WriteDownSpeechAsync(clip, language, null, tokens, CancellationToken.None)) words.Append(token.Text);
        return words.ToString().Trim();
    }

    [Fact]
    public async Task AClipIsWrittenDownInEveryLanguageAtOnce()
    {
        using ModelService service = Service();
        string clip = Clip(1.3, 3);
        try
        {
            IReadOnlyList<SpeechWriting> heard = await service.HearSpeechAsync(clip, margin: 1000, maxTokens: 12, CancellationToken.None);
            var alone = new List<string>();
            foreach (string language in new[] { null, "zh", "ja" }) alone.Add(await WrittenIn(service, clip, language, 12));
            // The toy ends in the middle of a character at times, which a stream keeps to itself.
            static string Whole(string words) => words.TrimEnd('\uFFFD');
            Assert.Equal(alone.Select(Whole).Distinct().Order(StringComparer.Ordinal), heard.Select(words => Whole(words.Words)).Order(StringComparer.Ordinal));
            Assert.Equal(heard.OrderByDescending(words => words.LogLikelihood), heard);
            Assert.All(heard, words => Assert.True(words.LogLikelihood < 0));
            Assert.Equal(heard, await service.HearSpeechAsync(clip, margin: 1000, maxTokens: 12, CancellationToken.None));
        }
        finally { File.Delete(clip); }
    }

    [Fact]
    public async Task QuestionsAboutTurnsAreAnsweredTogetherAsAlone()
    {
        using ModelService service = Service();
        string[] clips = { Clip(0.7, 1), Clip(1.1, 2), Clip(1.9, 3) };
        try
        {
            Assert.True(service.SpokenTurnModel.JudgesSpokenTurns);
            var alone = new List<SpokenTurnState>();
            foreach (string clip in clips) alone.Add(await service.JudgeSpokenTurnAsync(clip, "zh", "你好。", CancellationToken.None));
            foreach (SpokenTurnState state in alone) Assert.Equal(1, state.Finished + state.Unfinished + state.Hesitating + state.Backchannel, 4);
            Assert.Equal(3, alone.Distinct().Count());
            SpokenTurnState[] together = await Task.WhenAll(clips.Select(clip => service.JudgeSpokenTurnAsync(clip, "zh", "你好。", CancellationToken.None)));
            for (int i = 0; i < clips.Length; i++) Assert.Equal(alone[i].Finished, together[i].Finished, 4);
        }
        finally { foreach (string clip in clips) File.Delete(clip); }
    }

    [Fact]
    public async Task ARequestAboutAClipEndsWithItsCaller()
    {
        using ModelService service = Service();
        string clip = Clip(1, 5);
        try
        {
            using var stop = new CancellationTokenSource();
            Task<IReadOnlyList<SpeechWriting>> writing = service.HearSpeechAsync(clip, margin: 1000, maxTokens: 20_000, stop.Token);
            await Task.Delay(50);
            stop.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => writing.WaitAsync(TimeSpan.FromSeconds(30)));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => service.JudgeSpokenTurnAsync(clip, "zh", null, new CancellationToken(true)));
            // Its clip is gone.
            await Assert.ThrowsAnyAsync<Exception>(() => service.HearSpeechAsync(clip + ".gone", margin: 1, maxTokens: 4, CancellationToken.None));
            // The engine goes on.
            Assert.NotEmpty(await service.HearSpeechAsync(clip, margin: 1, maxTokens: 4, CancellationToken.None));
        }
        finally { File.Delete(clip); }
    }

    [Fact]
    public async Task AModelThatDoesNotWriteIsNotAsked()
    {
        using var service = new ModelService(NullLogger<ModelService>.Instance);
        await Assert.ThrowsAsync<InvalidOperationException>(() => service.HearSpeechAsync("a.wav", 1, 4, CancellationToken.None));
        service.LoadModel(files.Thinker, files.Ear, "cpu");
        await Assert.ThrowsAsync<NotSupportedException>(() => service.HearSpeechAsync("a.wav", 1, 4, CancellationToken.None));
    }
}
