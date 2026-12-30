// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Threading.Channels;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime;
using TensorSharp.Server;

namespace InferenceWeb.Tests;

/// <summary>A reply spoken by a speech decoder that reads its text as it comes (<see cref="ISpokenText"/>, Sophon-Realtime's): the
/// decoder is told all that happens to the text, and the listener gets its samples as they are made.</summary>
public sealed class ReplySpeakerStreamedTests
{
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(30);

    /// <summary>A decoder that writes down what it is told.</summary>
    private sealed class Decoder : ISpokenText
    {
        public Channel<float[]> Made { get; } = Channel.CreateUnbounded<float[]>();

        public List<string> Told { get; } = new();

        public TaskCompletionSource Disposed { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public int SampleRate => 24000;

        public ChannelReader<float[]> Audio => Made.Reader;

        public IReadOnlyList<int[]> Frames { get; } = new[] { new[] { 1, 2 }, new[] { 3, 4 } };

        public void Append(string text) => Told.Add("+" + text);

        public void Retract(string text) => Told.Add("-" + text);

        public void EndPassage() => Told.Add("|");

        public void Complete() => Told.Add(".");

        public bool IsWaiting => true;

        public void Dispose() => Disposed.TrySetResult();
    }

    [Fact]
    public async Task TheDecoderIsToldAllThatHappensToTheText()
    {
        var decoder = new Decoder();
        using var speaker = new ReplySpeaker(decoder, CancellationToken.None);
        speaker.Say("Let me see. ");
        speaker.Say("");
        speaker.Say("<too");
        speaker.Retract("<too");
        speaker.Pause();
        speaker.Say("It is sunny.");
        speaker.Complete();
        speaker.Say("too late");
        speaker.Retract("sunny.");
        speaker.Pause();
        Assert.Equal(new[] { "+Let me see. ", "+<too", "-<too", "|", "+It is sunny.", "." }, decoder.Told);

        decoder.Made.Writer.TryWrite(new float[1920]);
        decoder.Made.Writer.TryWrite(new float[3840]);
        decoder.Made.Writer.TryComplete();
        await speaker.Completion.WaitAsync(Patience);
        var updates = new List<ChatStreamUpdate>();
        await foreach (ChatStreamUpdate update in speaker.Audio.ReadAllAsync()) updates.Add(update);
        Assert.Equal(new[] { 1920, 3840 }, updates.Select(u => u.Audio.Length));
        Assert.All(updates, u => Assert.Equal(24000, u.AudioSampleRate));
        // What was said: the text without what was taken back.
        Assert.Equal(new[] { "Let me see. It is sunny." }, speaker.Spoken);
        Assert.Equal((5760, 24000, 1, 2), (speaker.Samples, speaker.SampleRate, speaker.Pieces, speaker.Frames.Count));
        await decoder.Disposed.Task.WaitAsync(Patience);
    }

    [Fact]
    public async Task ATextWithNothingToSayIsNoSpeech()
    {
        var decoder = new Decoder();
        using var speaker = new ReplySpeaker(decoder, CancellationToken.None);
        speaker.Complete();
        decoder.Made.Writer.TryComplete();
        await speaker.Completion.WaitAsync(Patience);
        Assert.Empty(speaker.Spoken);
        Assert.Equal((0L, 0), (speaker.Samples, speaker.Pieces));
    }

    [Fact]
    public async Task AStoppedReplyStopsTheDecoder()
    {
        var decoder = new Decoder();
        var speaker = new ReplySpeaker(decoder, CancellationToken.None);
        speaker.Say("A long story");
        speaker.Dispose();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => speaker.Completion.WaitAsync(Patience));
        await decoder.Disposed.Task.WaitAsync(Patience);
        Assert.False(await speaker.Audio.WaitToReadAsync().AsTask().WaitAsync(Patience));
    }

    [Fact]
    public async Task TheDecodersErrorIsTheSpeechs()
    {
        var decoder = new Decoder();
        using var speaker = new ReplySpeaker(decoder, CancellationToken.None);
        decoder.Made.Writer.TryWrite(new float[1920]);
        decoder.Made.Writer.TryComplete(new InvalidOperationException("the talker broke"));
        Assert.Equal("the talker broke", (await Assert.ThrowsAsync<InvalidOperationException>(() => speaker.Completion.WaitAsync(Patience))).Message);
        // What it made before is heard.
        Assert.True(speaker.Audio.TryRead(out ChatStreamUpdate first));
        Assert.Equal(1920, first.Audio.Length);
    }
}
