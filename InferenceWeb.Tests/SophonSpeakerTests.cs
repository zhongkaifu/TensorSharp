// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Sophon;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// Sophon-Realtime's voice (<see cref="SophonSpeaker"/>) on toy files: several texts spoken at once on every executor, and on the
/// managed CPU, whose products do not depend on the batch, that a reply says the same alone and beside others, however its text
/// comes; that it stops where it should; and that one that stops leaves the others alone.
/// </summary>
public sealed class SophonSpeakerTests : IClassFixture<SophonSyntheticCompanion>
{
    private static readonly string[] Texts =
    {
        "Hello there, how are you today?", "你好，今天天气不错。我们出去走走吧。", "One, two, three.", "It rains. Take an umbrella, please!", "好。",
    };

    private readonly SophonSyntheticCompanion _files;
    private readonly ITestOutputHelper _output;

    public SophonSpeakerTests(SophonSyntheticCompanion files, ITestOutputHelper output)
    {
        _files = files;
        _output = output;
    }

    private Qwen3Model Load(BackendType backend)
    {
        var model = new Qwen3Model(_files.Thinker, backend);
        model.Sophon.LoadEar(_files.Ear);
        model.Sophon.LoadSpeech();
        Assert.True(model.Sophon.HasSpeechOutput, model.Sophon.SpeechOutputUnavailableReason);
        return model;
    }

    private static ISpokenText Start(Qwen3Model model, int which, float temperature = 0, int frames = 14)
        => model.Sophon.SpeakText(new SpeechReplyOptions { Temperature = temperature, Seed = (uint)(100 + which), MaxFrames = frames });

    private static ISpokenText Say(Qwen3Model model, int which, float temperature = 0, int frames = 14)
    {
        ISpokenText speech = Start(model, which, temperature, frames);
        speech.Append(Texts[which]);
        speech.Complete();
        return speech;
    }

    /// <summary>The speech to its end: its codes and samples, which must be a frame's worth each.</summary>
    private static async Task<(string Codes, float[] Samples)> Listen(ISpokenText speech)
    {
        using var limit = new CancellationTokenSource(TimeSpan.FromMinutes(3));
        var samples = new List<float>();
        await foreach (float[] piece in speech.Audio.ReadAllAsync(limit.Token)) samples.AddRange(piece);
        IReadOnlyList<int[]> frames = speech.Frames;
        Assert.Equal(frames.Count * SophonCodecDecoder.SamplesPerFrame, samples.Count);
        Assert.All(frames, f =>
        {
            Assert.Equal(SophonCodecDecoder.Codebooks, f.Length);
            Assert.All(f, code => Assert.InRange(code, 0, SophonCodecDecoder.CodebookSize - 1));
        });
        Assert.All(samples, v => Assert.InRange(v, -1f, 1f));
        return (string.Join('\n', frames.Select(f => string.Join(' ', f))), samples.ToArray());
    }

    // ================================================================ every executor

    [Fact]
    public Task SeveralTextsAtOnce_ManagedCpu() => SeveralTextsAtOnce(BackendType.Cpu);

    [GgmlFact(BackendType.GgmlCpu)]
    public Task SeveralTextsAtOnce_GgmlCpu() => SeveralTextsAtOnce(BackendType.GgmlCpu);

    [GgmlFact(BackendType.GgmlMetal)]
    public Task SeveralTextsAtOnce_GgmlMetal() => SeveralTextsAtOnce(BackendType.GgmlMetal);

    [MlxFact]
    public Task SeveralTextsAtOnce_Mlx() => SeveralTextsAtOnce(BackendType.Mlx);

    [GgmlFact(BackendType.GgmlCuda)]
    public Task SeveralTextsAtOnce_GgmlCuda() => SeveralTextsAtOnce(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public Task SeveralTextsAtOnce_GgmlVulkan() => SeveralTextsAtOnce(BackendType.GgmlVulkan);

    [CudaFact]
    public Task SeveralTextsAtOnce_DirectCuda() => SeveralTextsAtOnce(BackendType.Cuda);

    /// <summary>Drawn replies of every size of round up to eight (four live conversations at once had ended a server on
    /// ggml_metal: several rows of a top-k, picked), and greedy ones after them.</summary>
    private async Task SeveralTextsAtOnce(BackendType backend)
    {
        using Qwen3Model model = Load(backend);
        foreach (float temperature in new[] { 0.7f, 0f })
        {
            ISpokenText[] speeches = Enumerable.Range(0, 7).Select(i => Say(model, i % Texts.Length, temperature, frames: 4 + 2 * i)).ToArray();
            for (int i = 0; i < speeches.Length; i++)
            {
                (_, float[] samples) = await Listen(speeches[i]);
                Assert.Equal((4 + 2 * i) * SophonCodecDecoder.SamplesPerFrame, samples.Length);
                Assert.True(samples.Max(Math.Abs) > 0.01f, $"reply {i} is silent");
            }
        }
        _output.WriteLine($"{backend}: {model.Sophon.Speaker.FramesMade} frames in {model.Sophon.Speaker.Rounds} rounds");
    }

    // ================================================================ what a reply says

    [Fact]
    public async Task AReplySaysTheSameBesideOthers()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        foreach (float temperature in new[] { 0f, 0.7f })
        {
            var alone = new List<(string Codes, float[] Samples)>();
            for (int i = 0; i < Texts.Length; i++) alone.Add(await Listen(Say(model, i, temperature)));
            ISpokenText[] together = Enumerable.Range(0, Texts.Length).Select(i => Say(model, i, temperature)).ToArray();
            for (int i = 0; i < Texts.Length; i++)
            {
                (string codes, float[] samples) = await Listen(together[i]);
                Assert.Equal(alone[i].Codes, codes);
                Assert.Equal(alone[i].Samples.Length, samples.Length);
                Assert.True(samples.Zip(alone[i].Samples).All(p => Math.Abs(p.First - p.Second) < 1e-4f), $"text {i} sounds different beside others");
            }
            Assert.Equal(Texts.Length, alone.Select(a => a.Codes).Distinct().Count());
        }
    }

    [Fact]
    public async Task HowTheTextComesDoesNotMatter()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        string whole = (await Listen(Say(model, 0))).Codes;

        // A letter at a time, with waits in which the speaker catches up.
        ISpokenText slow = Start(model, 0);
        for (int i = 0; i < Texts[0].Length; i++)
        {
            slow.Append(Texts[0][i..(i + 1)]);
            if (i % 5 == 0) await Task.Delay(10);
        }
        slow.Complete();
        Assert.Equal(whole, (await Listen(slow)).Codes);

        // Words that are taken back before anybody heard them (a tool call's beginning, read as text at first).
        ISpokenText corrected = Start(model, 0);
        corrected.Append(Texts[0][..6]);
        corrected.Append(Texts[0][6..] + " <tool");
        corrected.Retract(" <tool");
        corrected.Complete();
        Assert.Equal(whole, (await Listen(corrected)).Codes);
    }

    /// <summary>A passage is spoken to its end while the reply goes on (a tool call follows its first words); what comes after
    /// opens a new one.</summary>
    [Fact]
    public async Task APassageIsSpokenWithoutTheTextAfterIt()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        ISpokenText speech = Start(model, 4, frames: 400);
        speech.Append(Texts[4]);
        speech.EndPassage();
        // The toy talker ends a segment by its limit at the latest: 12 frames a token and 60.
        int tokens = model.Tokenizer.Encode(Texts[4], addSpecial: false).Count, first = await Still(speech);
        Assert.InRange(first, tokens, 12 * tokens + 62);
        speech.Append(Texts[4]);
        speech.Complete();
        (string codes, _) = await Listen(speech);
        Assert.InRange(codes.Split('\n').Length, first + tokens, 400);
    }

    /// <summary>Whoever writes the text can tell when all of it so far has been said.</summary>
    [Fact]
    public async Task AReplyWaitsOnceItHasSaidWhatItMay()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        ISpokenText speech = Start(model, 1, frames: 400);
        Assert.True(speech.IsWaiting);
        speech.Append(Texts[1]);
        Assert.False(speech.IsWaiting);
        int first = await Waiting(speech);
        Assert.True(first > 0);
        // Nothing is made while it waits, and more text ends the wait.
        await Task.Delay(100);
        Assert.Equal(first, speech.Frames.Count);
        speech.Append(Texts[0]);
        speech.EndPassage();
        Assert.False(speech.IsWaiting);
        Assert.True(await Waiting(speech) > first);
        speech.Complete();
        await Listen(speech);
        Assert.True(speech.IsWaiting);
    }

    /// <summary>The frames made by the time the reply waits for more text.</summary>
    private static async Task<int> Waiting(ISpokenText speech)
    {
        using var limit = new CancellationTokenSource(TimeSpan.FromMinutes(1));
        while (!speech.IsWaiting) await Task.Delay(5, limit.Token);
        return speech.Frames.Count;
    }

    /// <summary>Beside an engine whose steps take long, a reply that somebody waits for makes more than one frame between two of them.</summary>
    [Fact]
    public async Task AReplyKeepsUpBesideLongSteps()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        await Listen(Say(model, 2, frames: 4));
        using var over = new CancellationTokenSource();
        int steps = 0;
        var engine = new Thread(() =>
        {
            while (!over.IsCancellationRequested)
            {
                GpuLockWaiters.YieldToWaiters(model.GpuComputeLock, TimeSpan.FromSeconds(1));
                GpuLockWaiters.StepDue(model.GpuComputeLock);
                lock (model.GpuComputeLock)
                {
                    GpuLockWaiters.StepBegun(model.GpuComputeLock);
                    Thread.Sleep(250);
                    GpuLockWaiters.StepEnded(model.GpuComputeLock);
                }
                Interlocked.Increment(ref steps);
            }
        });
        engine.Start();
        try
        {
            while (Volatile.Read(ref steps) < 2) await Task.Delay(5);
            int before = Volatile.Read(ref steps);
            await Listen(Say(model, 0, frames: 12));
            Assert.InRange(Volatile.Read(ref steps) - before, 1, 9);
        }
        finally
        {
            over.Cancel();
            engine.Join();
        }
    }

    /// <summary>What is written while a reply has its turn is said in it: the end of the text comes with a step's end, and the next may be a long one.</summary>
    [Fact]
    public async Task ATurnGoesOnWithWhatIsWrittenMeanwhile()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        await Listen(Say(model, 2, frames: 4));
        ISpokenText speech = null;
        int first = 0, made = 0;
        using var begins = new ManualResetEventSlim();
        void Step(Action within = null)
        {
            GpuLockWaiters.StepDue(model.GpuComputeLock);
            lock (model.GpuComputeLock)
            {
                GpuLockWaiters.StepBegun(model.GpuComputeLock);
                within?.Invoke();
                Thread.Sleep(400);
                GpuLockWaiters.StepEnded(model.GpuComputeLock);
            }
        }
        var engine = new Thread(() =>
        {
            Step();
            Step(() =>
            {
                begins.Set();
                Assert.True(SpinWait.SpinUntil(() => GpuLockWaiters.Count(model.GpuComputeLock) == 1, TimeSpan.FromSeconds(30)));
            });
            // The speaker has its turn, with what it knew of the text when it asked for it.
            SpinWait.SpinUntil(() => GpuLockWaiters.Count(model.GpuComputeLock) == 0, TimeSpan.FromSeconds(10));
            speech.Complete();
            first = speech.Frames.Count;
            Step(() => made = speech.Frames.Count);
        });
        engine.Start();
        begins.Wait(TimeSpan.FromMinutes(1));
        speech = Start(model, 1, frames: 9);
        speech.Append("Hello.");
        await Listen(speech);
        engine.Join();
        Assert.True(first < speech.Frames.Count);
        Assert.Equal(speech.Frames.Count, made);
    }

    /// <summary>A reply shares the device evenly with the engine, and has more of it while the next step would keep its listener waiting. Without an
    /// engine at work every turn is one round.</summary>
    [Theory]
    [InlineData(150, 200, 1)]
    [InlineData(200, 200, 1)]
    [InlineData(201, 200, 0.4)]
    [InlineData(600, 200, 0.4)]
    [InlineData(601, 200, 0)]
    [InlineData(1, 0, 0)]
    public void AReplyThatHasLittleLeftToHearHasALongerTurn(int end, int step, double lead)
        => Assert.Equal(lead, SophonSpeaker.LeadWorthATurn(TimeSpan.FromMilliseconds(end), TimeSpan.FromMilliseconds(step)));

    [Theory]
    [InlineData(62, 25, true)]
    [InlineData(33, 10, false)]
    [InlineData(150, 10, true)]
    // (The engine is at rest: the text is written.)
    [InlineData(0, 100, false)]
    public void AReplyFallsBehindItsListenerWhereAStepAndAFrameTakeLongerThanTheFrame(int step, int frame, bool falls)
        => Assert.Equal(falls, SophonSpeaker.FallsBehind(TimeSpan.FromMilliseconds(step), TimeSpan.FromMilliseconds(frame)));

    /// <summary>One step that took long, as somebody else's prompt does, is no sign that the next one will.</summary>
    [Theory]
    [InlineData(0, 0, 0)]
    [InlineData(0, 150, 150)]
    [InlineData(20, 150, 20)]
    [InlineData(150, 20, 20)]
    [InlineData(150, 160, 150)]
    [InlineData(150, 0, 0)]
    public void TheNextStepIsLikelyToTakeTheLessOfTheLastTwo(int before, int last, int next)
        => Assert.Equal(next, SophonSpeaker.NextStep(TimeSpan.FromMilliseconds(before), TimeSpan.FromMilliseconds(last)).TotalMilliseconds);

    /// <summary>The language of a segment goes by the text before it as well, where that goes on in it. Where a few words do not tell, the conversation does.</summary>
    [Theory]
    [InlineData("OpenAI的", null, null, "en")]
    [InlineData("你可以先学一门编程语言，OpenAI的", null, "zh", "zh")]
    [InlineData("おすすめは京都です。一方、大阪", null, null, "ja")]
    [InlineData("東京都内", null, null, "zh")]
    [InlineData("東京都内", null, "zh", "zh")]
    [InlineData("東京都内", null, "ja", "ja")]
    [InlineData("東京都内", "ja", "zh", "ja")]
    [InlineData("NBA的", null, null, "en")]
    [InlineData("NBA的", null, "zh", "zh")]
    [InlineData("NBA的", "zh", "en", "zh")]
    [InlineData("NBA的", null, "en", "en")]
    [InlineData("NBA는", null, "ko", "ko")]
    [InlineData("「こんにちは」", null, "zh", "ja")]
    [InlineData("你好", null, "en", "zh")]
    [InlineData("你好，我是你的助手，很高兴认识你。", null, "ja", "zh")]
    [InlineData("It is", null, "ja", "en")]
    [InlineData("15", null, "ja", "ja")]
    [InlineData("15", null, null, "zh")]
    public void ASegmentIsSpokenInTheLanguageOfItsText(string text, string asked, string likely, string language)
        => Assert.Equal(language, SophonSpeaker.LanguageOf(text, asked, likely));

    /// <summary>What a voice waits for says whether its words are to be said to their end first: that of a large model does so at once where the writer waits, before a number with little left
    /// to hear, and between any two words where the next would come too late. One that keeps up does it for nothing but what is not said.</summary>
    [Theory]
    [InlineData(true, true, 1.0, 0.09, "ForWriter")]
    [InlineData(true, false, 0.2, 0.09, null)]
    [InlineData(true, false, 0.12, 0.09, "ForNumber")]
    [InlineData(true, false, 0.08, 0.09, "ForWords")]
    [InlineData(true, false, 0.2, 0.3, "ForWords")]
    [InlineData(false, true, 0.2, 0.3, null)]
    [InlineData(false, true, 0.12, 0.3, "ForAside")]
    public void AVoiceSaysItsWordsToTheirEndForWhatItWaitsFor(bool isBehind, bool writerWaits, double lead, double next, string what)
        => Assert.Equal(what, SophonSpeaker.WaitsFor(isBehind, writerWaits, lead, next)?.ToString());

    /// <summary>Beside a large model the next word may come too late, or not at all for a while: the voice does not stop within the last one it has. Beside a small one it waits for
    /// the rest of the text.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AVoiceThatIsBehindDoesNotBreakOffWithinAWord(bool isBehind)
    {
        // (One word of it is left when the voice has read all that it may: it wants a token more than it says.)
        const string Words = "You and I";
        using Qwen3Model model = Load(BackendType.Cpu);
        await Listen(Say(model, 2, frames: 4));
        int tokens = model.Tokenizer.Encode(Words, addSpecial: false).Count;
        using var over = new CancellationTokenSource();
        var engine = new Thread(() =>
        {
            while (isBehind && !over.IsCancellationRequested)
            {
                GpuLockWaiters.StepDue(model.GpuComputeLock);
                GpuLockWaiters.YieldToWaiters(model.GpuComputeLock, TimeSpan.FromSeconds(1));
                lock (model.GpuComputeLock)
                {
                    GpuLockWaiters.StepBegun(model.GpuComputeLock);
                    Thread.Sleep(150);
                    GpuLockWaiters.StepEnded(model.GpuComputeLock);
                }
            }
        });
        engine.Start();
        try
        {
            while (isBehind && GpuLockWaiters.LastStep(model.GpuComputeLock) == TimeSpan.Zero) await Task.Delay(5);
            ISpokenText speech = Start(model, 1, frames: 400);
            speech.Append(Words);
            int first = await Still(speech);
            _output.WriteLine($"{tokens} tokens: {first} frames before more text comes");
            if (isBehind) Assert.True(first > tokens, $"{first} frames of {tokens} tokens");
            else Assert.InRange(first, 1, tokens);
            speech.Append(" of mine.");
            speech.Complete();
            await Listen(speech);
            Assert.True(speech.Frames.Count > first);
        }
        finally
        {
            over.Cancel();
            engine.Join();
        }
    }

    /// <summary>The less its listener has left to hear, the more; what begins is not known to be late yet.</summary>
    [Theory]
    [InlineData(0, false, 2)]
    [InlineData(0, true, 3)]
    [InlineData(0.04, true, 3)]
    [InlineData(0.05, true, 2)]
    [InlineData(0.12, true, 1)]
    [InlineData(0.3, true, 0)]
    public void SuchAReplyIsDrawnOutTheMoreTheLessIsLeftToHear(double lead, bool hasSpoken, int places)
        => Assert.Equal(places, SophonSpeaker.DrawnOutIn(lead, hasSpoken));

    /// <summary>Such a reply is drawn out: its voice keeps its pitch and has no click, silence stays silence, and what has no period is left as it is.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void SpeechIsDrawnOutWithoutAChangeOfItsPitch(int places)
    {
        const int Rate = 24000, Frame = 1920;
        static double Jump(List<float> pcm) => pcm.Zip(pcm.Skip(1), (a, b) => Math.Abs(a - b)).Max();
        // (How alike a sound and the same one a while later are.)
        static double Alike(List<float> pcm, int lag)
        {
            double both = 0, one = 0, later = 0;
            for (int i = 0; i + lag < pcm.Count; i++)
            {
                both += pcm[i] * pcm[i + lag];
                one += pcm[i] * pcm[i];
                later += pcm[i + lag] * pcm[i + lag];
            }
            return both / Math.Sqrt(one * later);
        }
        foreach (double pitch in new[] { 85.0, 125, 210, 330 })
        {
            List<float> voice = Enumerable.Range(0, 2 * Frame).Select(i => 2 * Math.PI * pitch * i / Rate)
                .Select(x => (float)(0.2 * Math.Sin(x) + 0.1 * Math.Sin(2 * x + 1) + 0.05 * Math.Sin(3 * x + 2))).ToList(), drawn = voice.ToList();
            SophonSpeaker.DrawOut(drawn, places);
            _output.WriteLine($"{places} x {pitch} Hz: {voice.Count} -> {drawn.Count} samples, alike {Alike(drawn, (int)Math.Round(Rate / pitch)):F4}, jump {Jump(voice):F4} -> {Jump(drawn):F4}");
            // Two frames, each with 5 to 12.5 ms more in each place.
            Assert.InRange(drawn.Count - voice.Count, 2 * places * Rate / 200, 2 * places * Rate / 80);
            Assert.InRange(Alike(drawn, (int)Math.Round(Rate / pitch)), 0.98, 1.0001);
            Assert.InRange(Jump(drawn), 0, 1.1 * Jump(voice));
            Assert.Equal((voice[0], voice[^1]), (drawn[0], drawn[^1]));
        }

        var silence = new List<float>(new float[Frame]);
        SophonSpeaker.DrawOut(silence, places);
        Assert.Equal(new float[Frame + places * Rate / 80], silence);

        var noise = new Random(1);
        List<float> hiss = Enumerable.Range(0, Frame).Select(_ => (float)(noise.NextDouble() - 0.5)).ToList(), same = hiss.ToList();
        SophonSpeaker.DrawOut(same, places);
        Assert.Equal(hiss, same);
        SophonSpeaker.DrawOut(same = new List<float>(new float[Frame]), 0);
        Assert.Equal(Frame, same.Count);
        // A word that begins in it: only the voice comes twice.
        List<float> word = hiss[..960].Concat(Enumerable.Range(0, 960).Select(i => (float)(0.3 * Math.Sin(2 * Math.PI * 200 * i / Rate)))).ToList();
        SophonSpeaker.DrawOut(word);
        Assert.Equal(hiss[..960], word[..960]);
        Assert.InRange(word.Count - Frame, Rate / 200, Rate / 80);

        var nothing = new List<float>();
        SophonSpeaker.DrawOut(nothing);
        Assert.Empty(nothing);
    }

    /// <summary>The frames made once no more come for a while.</summary>
    private static async Task<int> Still(ISpokenText speech)
    {
        int frames = 0;
        for (int quiet = 0; quiet < 40;)
        {
            await Task.Delay(25);
            int now = speech.Frames.Count;
            quiet = now == frames ? quiet + 1 : 0;
            if (now == 0) quiet = 0;
            frames = now;
        }
        return frames;
    }

    // ================================================================ how a reply ends

    [Fact]
    public async Task AStoppedReplyLeavesTheOthersAlone()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        string expected = (await Listen(Say(model, 1, frames: 30))).Codes;
        ISpokenText other = Say(model, 0, frames: 2000), kept = Say(model, 1, frames: 30);
        await other.Audio.WaitToReadAsync();
        other.Dispose();
        Assert.Equal(expected, (await Listen(kept)).Codes);
        // Its audio ends there, without an error; nothing more is written to it.
        using var limit = new CancellationTokenSource(TimeSpan.FromMinutes(1));
        await foreach (float[] _ in other.Audio.ReadAllAsync(limit.Token)) { }
        int made = other.Frames.Count;
        other.Append("more");
        other.Complete();
        await Listen(Say(model, 2, frames: 3));
        Assert.Equal(made, other.Frames.Count);
        Assert.InRange(made, 1, 1999);
    }

    /// <summary>A step for several replies finds no device memory: some of its rows ran, others did not. The one reply that finds
    /// none by itself either ends with that; the others say what they say alone.</summary>
    [Fact]
    public async Task AReplyThatFindsNoMemoryEndsAlone()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        List<string> alone = await EachAlone(model);
        SophonTalkerModel talker = model.Sophon.Speaker.Talker;
        string failing = $"speech-{Texts.Length + 3}";   // the third of them to begin, whichever that is
        int steps = 0;
        talker.ForwardAllocationFailureForTests = (ids, rows) => rows[0] == 1 && ids.Contains(failing) && ++steps > 3;
        ISpokenText[] together = Enumerable.Range(0, Texts.Length).Select(i => Say(model, i)).ToArray();
        int failed = 0;
        for (int i = 0; i < Texts.Length; i++)
        {
            try { Assert.Equal(alone[i], (await Listen(together[i])).Codes); }
            catch (DeviceMemoryExhaustedException) { failed++; }
        }
        Assert.Equal(1, failed);
        Assert.Equal(0, model.Sophon.Speaker.RoomRefusals);
        Assert.Equal(alone[1], (await Listen(Say(model, 1))).Codes);
    }

    /// <summary>A cache of four bits is the thinker's alone: over one, the voice draws its words out.</summary>
    [Theory]
    [InlineData(KvCacheDtype.Q4_0, KvCacheDtype.F16)]
    [InlineData(KvCacheDtype.Q8_0, KvCacheDtype.Q8_0)]
    [InlineData(KvCacheDtype.F16, KvCacheDtype.F16)]
    public void TheVoiceKeepsNoCacheOfFourBits(KvCacheDtype asked, KvCacheDtype kept)
    {
        SophonCompanion companion = SophonCompanion.Locate(_files.Ear);
        using IDisposable flow = KvCacheDtypeConfig.ForCurrentFlowInTests(asked);
        using var talker = new SophonTalkerModel(companion.TalkerPath, companion.OpenTalker(), BackendType.Cpu, asQ8: false);
        Assert.Equal(kept, talker.KvCacheDtype);
    }

    /// <summary>The device has memory for two contexts' prompts at a time: the other replies wait for theirs, and all are spoken.
    /// One that finds none although no other reply holds any ends with that.</summary>
    [Fact]
    public async Task AReplyWaitsForTheMemoryOfAnother()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        List<string> alone = await EachAlone(model);
        SophonTalkerModel talker = model.Sophon.Speaker.Talker;
        int most = 0;
        talker.ForwardAllocationFailureForTests = (_, rows) =>
        {
            bool fits = rows[0] == 1 || talker.RunningSlotCountForTests <= 2;
            if (fits) most = Math.Max(most, talker.RunningSlotCountForTests);
            return !fits;
        };
        ISpokenText[] together = Enumerable.Range(0, Texts.Length).Select(i => Say(model, i)).ToArray();
        for (int i = 0; i < Texts.Length; i++) Assert.Equal(alone[i], (await Listen(together[i])).Codes);
        Assert.Equal(2, most);
        Assert.InRange(model.Sophon.Speaker.RoomRefusals, 1, 100);

        talker.ForwardAllocationFailureForTests = (_, rows) => rows[0] > 1;
        await Assert.ThrowsAsync<DeviceMemoryExhaustedException>(() => Listen(Say(model, 0)));
        talker.ForwardAllocationFailureForTests = null;
        Assert.Equal(alone[0], (await Listen(Say(model, 0))).Codes);
    }

    /// <summary>The first word to nobody finds the device's memory with a reply that is being spoken. The caller has the GPU lock, so
    /// that none would come back while it waited: it does not, and the reply goes on.</summary>
    [Fact]
    public async Task AWarmUpWithoutRoomIsLeftOut()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        string alone = (await Listen(Say(model, 0, frames: 30))).Codes;
        SophonTalkerModel talker = model.Sophon.Speaker.Talker;
        ISpokenText speech = Start(model, 0, frames: 30);
        speech.Append(Texts[0]);
        await speech.Audio.WaitToReadAsync();
        talker.ForwardAllocationFailureForTests = (_, rows) => rows[0] > 1;
        try
        {
            await Task.Run(() =>
            {
                lock (model.GpuComputeLock) model.Sophon.Speaker.WarmUp(_ => new float[talker.Config.HiddenSize]);
            }).WaitAsync(TimeSpan.FromSeconds(60));
        }
        finally
        {
            talker.ForwardAllocationFailureForTests = null;
        }
        Assert.Equal(1, model.Sophon.Speaker.RoomRefusals);
        speech.Complete();
        Assert.Equal(alone, (await Listen(speech)).Codes);
    }

    private static async Task<List<string>> EachAlone(Qwen3Model model)
    {
        var codes = new List<string>();
        for (int i = 0; i < Texts.Length; i++) codes.Add((await Listen(Say(model, i))).Codes);
        return codes;
    }

    [GgmlFact(BackendType.GgmlMetal)]
    public Task AReplyWithoutRoomWaits_GgmlMetal() => AReplyWithoutRoomWaits(BackendType.GgmlMetal);

    [GgmlFact(BackendType.GgmlCuda)]
    public Task AReplyWithoutRoomWaits_GgmlCuda() => AReplyWithoutRoomWaits(BackendType.GgmlCuda);

    [GgmlFact(BackendType.GgmlVulkan)]
    public Task AReplyWithoutRoomWaits_GgmlVulkan() => AReplyWithoutRoomWaits(BackendType.GgmlVulkan);

    [CudaFact]
    public Task AReplyWithoutRoomWaits_DirectCuda() => AReplyWithoutRoomWaits(BackendType.Cuda);

    /// <summary>A device that holds one reply's context and no second: the replies are spoken one after another, whole.</summary>
    private async Task AReplyWithoutRoomWaits(BackendType backend)
    {
        using Qwen3Model model = Load(backend);
        SophonTalkerModel talker = model.Sophon.Speaker.Talker;
        await Listen(Say(model, 0, frames: 2));   // (a slot's size is known once there was one)
        int most = 0;
        (long, long) Memory()
        {
            most = Math.Max(most, talker.RunningSlotCountForTests);
            return (talker.RunningSlotCountForTests == 0 ? 8L << 30 : 64L << 20, 16L << 30);
        }
        talker.DeviceMemoryProbe = () => Memory();
        if (backend == BackendType.Cuda) talker.DeviceRoomForTests = Memory;
        talker.CountPooledCopiesAsDroppedForTests();
        ISpokenText[] speeches = Enumerable.Range(0, 3).Select(i => Say(model, i, frames: 6 + i)).ToArray();
        for (int i = 0; i < speeches.Length; i++)
            Assert.Equal((6 + i) * SophonCodecDecoder.SamplesPerFrame, (await Listen(speeches[i])).Samples.Length);
        _output.WriteLine($"{backend}: {model.Sophon.Speaker.RoomRefusals} times without room, at most {most} contexts at once");
        Assert.True(model.Sophon.Speaker.RoomRefusals > 0, "no reply was without room");
    }

    /// <summary>Text no Unicode form is defined for is spoken like any other.</summary>
    [Fact]
    public async Task MalformedTextIsNoEnd()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        foreach (string text in new[] { "One \ud83d two.", "One \ufffe two." })
        {
            using ISpokenText speech = model.Sophon.SpeakText(new SpeechReplyOptions { Temperature = 0, MaxFrames = 8 });
            speech.Append(text);
            speech.Complete();
            Assert.Equal(8 * SophonCodecDecoder.SamplesPerFrame, (await Listen(speech)).Samples.Length);
        }
    }

    [Fact]
    public async Task NothingToSayIsAnEmptySpeech()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        foreach (string text in new[] { "", "  \n", "```\ncode\n```" })
        {
            ISpokenText speech = Start(model, 0);
            speech.Append(text);
            speech.Complete();
            Assert.Empty((await Listen(speech)).Samples);
        }
    }

    /// <summary>The talker can miss the end of its text and go on in silence: that is over two seconds after the last sound,
    /// however many frames are made at once - but not before there was voice for the text.</summary>
    [Theory]
    [InlineData(1, 12, true)]
    [InlineData(4, 12, true)]
    [InlineData(4, 25, false)]
    [InlineData(4, null, false)]
    public void SilenceAfterTheTextIsTheEnd(int group, int? tokens, bool ends)
    {
        const int Frame = SophonCodecDecoder.SamplesPerFrame, Rate = SophonCodecDecoder.SampleRate;
        // A hum before the first word, a long pause between words, and nothing after the last.
        var speech = new List<float>();
        foreach ((double seconds, float level) in new[] { (0.4, 0.05f), (3, 0f), (1, 0.4f), (1.9, 0.002f), (0.5, 0.4f), (12, 0.002f) })
            speech.AddRange(Enumerable.Range(0, (int)(seconds * Rate)).Select(i => i % 2 == 0 ? level : -level));
        speech.AddRange(new float[(Frame - speech.Count % Frame) % Frame]);

        var pause = new SophonSpeaker.Pause();
        var heard = new List<float>();
        for (int at = 0; at < speech.Count && !pause.IsEnd; at += group * Frame)
        {
            int before = heard.Count;
            heard.AddRange(speech.Skip(at).Take(group * Frame));
            pause.Follow(heard, before, tokens);
        }
        Assert.Equal(ends, pause.IsEnd);
        // To the end of the first frame that is more than two seconds after the last sound.
        Assert.Equal(ends ? ((int)((6.8 + SophonSpeaker.LongestPauseSeconds) * Rate) / Frame + 1) * Frame : speech.Count, heard.Count);
    }

    /// <summary>A reply's first 20 ms come up from silence, and nothing after them is changed.</summary>
    [Fact]
    public async Task SpeechBeginsOutOfSilence()
    {
        const int Fade = SophonCodecDecoder.SampleRate / 50;
        float[] level = Enumerable.Repeat(1f, 3 * Fade).ToArray();
        SophonSpeaker.FadeIn(level);
        Assert.InRange(level[0], 0, 1e-4f);
        Assert.InRange(level[Fade / 2], 0.49f, 0.51f);
        Assert.All(level.Take(Fade).Zip(level.Skip(1)), p => Assert.True(p.First <= p.Second));
        Assert.All(level.Skip(Fade), x => Assert.Equal(1, x));

        using Qwen3Model model = Load(BackendType.Cpu);
        for (int text = 0; text < Texts.Length; text++)
        {
            (_, float[] samples) = await Listen(Say(model, text));
            Assert.InRange(samples.Take(5).Max(Math.Abs), 0, 3e-4f);
            Assert.True(samples.Take(Fade).Max(Math.Abs) > 1e-3f);
        }
    }

    [Fact]
    public async Task TheModelsEndEndsTheSpeech()
    {
        Qwen3Model model = Load(BackendType.Cpu);
        ISpokenText speaking = Say(model, 0, frames: 2000), waiting = Start(model, 1);
        await speaking.Audio.WaitToReadAsync();
        model.Dispose();
        foreach (ISpokenText speech in new[] { speaking, waiting })
        {
            using var limit = new CancellationTokenSource(TimeSpan.FromMinutes(1));
            await Assert.ThrowsAsync<ModelUnloadedException>(async () =>
            {
                await foreach (float[] _ in speech.Audio.ReadAllAsync(limit.Token)) { }
            });
        }
    }

    // ================================================================ voices

    [Fact]
    public async Task VoicesAndTheirLanguages()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        Assert.Equal(new[] { "chelsie", "brand" }, model.Sophon.SpeechVoices);
        Assert.True(model.Sophon.IsSpeechVoice("Brand"));
        Assert.True(model.Sophon.IsSpeechVoice("chelsie_en"));
        Assert.False(model.Sophon.IsSpeechVoice("alloy"));
        Assert.Contains("alloy", Assert.Throws<ArgumentException>(() => model.Sophon.SpeakText(new SpeechReplyOptions { Voice = "alloy" })).Message);

        async Task<string> With(string voice, string language, bool synthesis = false)
        {
            using ISpokenText speech = model.Sophon.SpeakText(new SpeechReplyOptions { Voice = voice, Language = language, Temperature = 0, MaxFrames = 6, Synthesis = synthesis });
            speech.Append("Two or three.");
            speech.Complete();
            return (await Listen(speech)).Codes;
        }
        string standard = await With(null, null);
        Assert.Equal(standard, await With("chelsie", "en"));
        Assert.NotEqual(standard, await With("brand", "en"));
        Assert.NotEqual(standard, await With("chelsie", "de"));
        // The words are not Chinese, whatever was asked for: they are read as what they are.
        Assert.Equal(standard, await With("chelsie", "zh"));
        // A conversation may be in a language the talker has not; a text to be spoken in it is refused.
        Assert.Equal(standard, await With("chelsie", "nl"));
        Assert.Equal(standard, await With("chelsie", "English", synthesis: true));
        Assert.Matches("'nl'.*zh, en, de", (await Assert.ThrowsAsync<ArgumentException>(() => With("chelsie", "nl", synthesis: true))).Message);
        Assert.Throws<ArgumentException>(() => model.Sophon.Synthesize("Twee of drie.", new SpeechSynthesisOptions { Language = "nl" }));
    }

    /// <summary>A voice made from a recording is spoken with as the model's own are; one that is taken away speaks to the end of what it began.</summary>
    [Fact]
    public async Task AVoiceIsMadeFromARecording()
    {
        using Qwen3Model model = Load(BackendType.Cpu);
        IVoiceCloningModel cloner = model;
        Assert.True(cloner.ClonesVoices, cloner.VoiceCloningUnavailableReason);
        static DecodedAudio Recording(double seconds, int seed, int rate, int channels)
            => new() { Channels = Enumerable.Repeat(SophonSyntheticCompanion.Clip(seconds, seed, rate), channels).ToArray(), SampleRate = rate };
        float[] anna = cloner.VoiceOf(Recording(4, 1, 24000, 1)), bela = cloner.VoiceOf(Recording(4, 2, 44100, 2));
        Assert.All(new[] { anna, bela }, voice => Assert.Equal(model.Sophon.Speaker.VoiceWidth, voice.Length));
        Assert.NotEqual(anna, bela);
        // Of a long recording the first twelve seconds are heard; too short a one, and one in which nothing is said, are refused.
        Assert.Equal(cloner.VoiceOf(Recording(12, 1, 24000, 1)), cloner.VoiceOf(Recording(14, 1, 24000, 1)));
        Assert.Contains("the recording has 2.9", Assert.Throws<ArgumentException>(() => cloner.VoiceOf(Recording(2.9, 1, 24000, 1))).Message);
        Assert.Throws<ArgumentException>(() => cloner.VoiceOf(new DecodedAudio { Channels = new[] { new float[5 * 24000] }, SampleRate = 24000 }));
        // The voice is as loud as the model's own, however far from the microphone its speaker was; the recording stays as it is.
        DecodedAudio far = Recording(4, 1, 24000, 1);
        float[] samples = far.Channels[0], quiet = samples.Select(v => v / 32).ToArray();
        quiet.CopyTo(samples, 0);
        float[] same = cloner.VoiceOf(far);
        Assert.Equal(quiet, samples);
        Assert.InRange(anna.Zip(same, (a, b) => (double)Math.Abs(a - b)).Max(), 0, 1e-3 * anna.Max(Math.Abs));
        Assert.InRange(SophonRealtime.SpeechLevel(SophonSyntheticCompanion.Clip(4, 1, 24000)) - SophonRealtime.SpeechLevel(quiet), 30.0, 30.2);

        async Task<string> With(ISpokenText speech)
        {
            using (speech)
            {
                speech.Append("Two or three.");
                speech.Complete();
                return (await Listen(speech)).Codes;
            }
        }
        ISpokenText As(string voice) => model.Sophon.SpeakText(new SpeechReplyOptions { Voice = voice, Temperature = 0, MaxFrames = 6 });
        string own = await With(As("chelsie")), brand = await With(As("brand"));
        cloner.SetClonedVoices(new Dictionary<string, float[]> { ["Anna B."] = anna, ["bela"] = bela, ["Brand"] = anna, ["chelsie_en"] = anna, ["short"] = new float[3], ["odd"] = anna.Select(_ => float.NaN).ToArray() });
        Assert.Equal(new[] { "chelsie", "brand", "Anna B.", "bela" }, model.Sophon.SpeechVoices);
        Assert.True(model.Sophon.IsSpeechVoice("anna b."));
        string first = await With(As("anna b."));
        Assert.Equal(4, new[] { own, brand, first, await With(As("bela")) }.Distinct().Count());
        // The model's own are what they were.
        Assert.Equal(brand, await With(As("brand")));

        ISpokenText speaking = As("Anna B.");
        cloner.SetClonedVoices(new Dictionary<string, float[]> { ["bela"] = bela });
        Assert.Throws<ArgumentException>(() => As("Anna B."));
        Assert.Equal(first, await With(speaking));
    }

    /// <summary>Beside an ear in a folder of its own files may lie another program's that is only named like a voice: it is left
    /// out. A file in <c>voices/</c> is meant to be one.</summary>
    [Fact]
    public void WhatIsNoVoiceIsLeftOut()
    {
        string folder = Path.Combine(Path.GetTempPath(), "ts-voices-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(folder, "voices"));
        try
        {
            const int Width = 64;
            void Vector(string name, int width) => SophonSyntheticCompanion.WriteNpy(Path.Combine(folder, name), Enumerable.Range(0, width).Select(i => i / 8f).ToArray());
            Vector("anna_en.npy", Width);
            Vector("wide_en.npy", 2 * Width);
            Vector("matrix_ab.npy", 1 << 19);
            File.WriteAllText(Path.Combine(folder, "notes_en.npy"), "not an array");
            File.WriteAllText(Path.Combine(folder, "notes_de.pt"), "not an archive");
            using (var archive = ZipFile.Open(Path.Combine(folder, "large_en.pt"), ZipArchiveMode.Create))
            {
                using (var pickle = new StreamWriter(archive.CreateEntry("x/data.pkl").Open())) pickle.Write("torch FloatStorage");
                using Stream storage = archive.CreateEntry("x/data/0").Open();
                storage.Write(new byte[4 << 20]);
            }
            Vector(Path.Combine("voices", "bella_en.npy"), Width);
            Vector(Path.Combine("voices", "broken_en.npy"), Width - 1);

            SophonCompanion companion = SophonCompanion.Locate(Path.Combine(folder, "ear.safetensors"));
            Assert.Equal(8, companion.Voices.Count);
            foreach (string voice in new[] { "anna_en", "bella_en" })
                Assert.Equal(Enumerable.Range(0, Width).Select(i => i / 8f), companion.ReadVoice(voice, Width));
            foreach (string other in new[] { "wide_en", "matrix_ab", "notes_en", "notes_de", "large_en" }) Assert.Null(companion.ReadVoice(other, Width));
            Assert.Contains("broken_en.npy", Assert.Throws<InvalidDataException>(() => companion.ReadVoice("broken_en", Width)).Message);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    // ================================================================ the talker

    [Fact]
    public void Talker_ManagedCpu() => Talker(BackendType.Cpu, 2e-4);

    // These products have the file's BF16 weights (a loaded model holds the talker as Q8_0). Only on ARM64 does ggml_cpu keep
    // their activations in F32; elsewhere ggml rounds them to BF16 as well: 2.6e-3 to 6.9e-3 from the managed CPU on a Xeon.
    [GgmlFact(BackendType.GgmlCpu)]
    public void Talker_GgmlCpu() => Talker(BackendType.GgmlCpu, QwenVLVisionTower.GlmOcrPolicy.GgmlCpuBFloat16ProductsKeepF32Activations ? 2e-3 : 1.5e-2);

    [GgmlFact(BackendType.GgmlMetal)]
    public void Talker_GgmlMetal() => Talker(BackendType.GgmlMetal, 5e-3);

    [MlxFact]
    public void Talker_Mlx() => Talker(BackendType.Mlx, 5e-3);

    [GgmlFact(BackendType.GgmlCuda)]
    public void Talker_GgmlCuda() => Talker(BackendType.GgmlCuda, 1.5e-2);

    [GgmlFact(BackendType.GgmlVulkan)]
    public void Talker_GgmlVulkan() => Talker(BackendType.GgmlVulkan, 1.5e-2);

    [CudaFact]
    public void Talker_DirectCuda() => Talker(BackendType.Cuda, 1.5e-2);

    /// <summary>Two contexts of rows, stepped together and each alone, against the managed CPU.</summary>
    private void Talker(BackendType backend, double tolerance)
    {
        float[][] expected = Rows(BackendType.Cpu, together: false);
        foreach (bool together in new[] { false, true })
        {
            float[][] actual = Rows(backend, together);
            for (int i = 0; i < expected.Length; i++)
            {
                double d = 0, n = 0;
                for (int k = 0; k < expected[i].Length; k++)
                {
                    d += Math.Pow(actual[i][k] - (double)expected[i][k], 2);
                    n += Math.Pow(expected[i][k], 2);
                }
                double rel = Math.Sqrt(d / n);
                _output.WriteLine($"{backend} {(together ? "together" : "alone")}: rows {i} relative L2 {rel:E2}");
                Assert.True(rel <= tolerance, $"{backend} {(together ? "together" : "alone")}: rows {i} relative L2 {rel:E2}");
            }
        }
    }

    /// <summary>The logits and hidden rows of two contexts (their prompts, then three rows each).</summary>
    private float[][] Rows(BackendType backend, bool together)
    {
        const int Steps = 3, Prompt = SophonCodes.PromptRows;
        SophonCompanion companion = SophonCompanion.Locate(_files.Ear);
        using var talker = new SophonTalkerModel(companion.TalkerPath, companion.OpenTalker(), backend, asQ8: false);
        int width = talker.Config.HiddenSize;
        var rng = new Random(5);
        float[][] inputs = Enumerable.Range(0, 2).Select(_ => Enumerable.Range(0, (Prompt + Steps) * width).Select(_ => (float)(rng.NextDouble() - 0.5)).ToArray()).ToArray();
        string[] ids = { "a", "b" };
        var made = new List<float[]>();
        float[][] hidden = { new float[width], new float[width] };
        for (int i = 0; i < 2; i++)
        {
            talker.EnsureSequenceSlot(ids[i], 64);
            made.Add((float[])talker.Prefill(ids[i], inputs[i][..(Prompt * width)], hidden[i]).Clone());
            made.Add((float[])hidden[i].Clone());
        }
        for (int s = 0; s < Steps; s++)
        {
            foreach (int[] group in together ? new[] { new[] { 0, 1 } } : new[] { new[] { 0 }, new[] { 1 } })
            {
                var logits = new float[group.Length][];
                Assert.True(talker.TryForwardUnifiedRows(group.Select(i => ids[i]).ToArray(), group.Select(_ => new[] { 0 }).ToArray(), group.Select(_ => Prompt + s).ToArray(),
                    group.Select(i => inputs[i][((Prompt + s) * width)..((Prompt + s + 1) * width)]).ToArray(), group.Select(_ => true).ToArray(), logits, group.Select(i => hidden[i]).ToArray()));
                for (int g = 0; g < group.Length; g++)
                {
                    made.Add((float[])logits[g].Clone());
                    made.Add((float[])hidden[group[g]].Clone());
                }
            }
        }
        foreach (string id in ids) talker.OnSequenceReleased(id);
        return made.ToArray();
    }
}
