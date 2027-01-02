// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Concurrent;
using System.Threading.Channels;
using TensorSharp.Models.Audio;
using TensorSharp.Server.Realtime;

namespace InferenceWeb.Tests;

/// <summary>A turn that is written down again and again while the user goes on: what is certain of it is not written again. (A "+" before a token: the model is sure of
/// it; a "~": it only guesses.)</summary>
public sealed class SpokenWordsTests
{
    private static readonly ConcurrentDictionary<string, int> s_tokens = new();

    private static string Plain(string token) => token.TrimStart('+', '~');

    private static WrittenToken Token(string text) => new(s_tokens.GetOrAdd(Plain(text), _ => s_tokens.Count), Plain(text),
        text.StartsWith('+') ? SpokenWords.Sure : text.StartsWith('~') ? SpokenWords.SureTwice - 0.01 : SpokenWords.SureTwice);

    /// <summary>A clip whose words the test writes, and how many of them were known.</summary>
    private sealed class Clip
    {
        private readonly Channel<WrittenToken> _tokens = Channel.CreateUnbounded<WrittenToken>();
        private readonly TaskCompletionSource<int> _known = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public Clip(Clip earlier = null)
            => Words = new SpokenWords(null, earlier?.Words, CancellationToken.None, (begins, stop) =>
            {
                _known.SetResult(begins.Count);
                return _tokens.Reader.ReadAllAsync(stop);
            });

        public SpokenWords Words { get; }

        public Task<int> Known => _known.Task;

        /// <summary>All that the clip says, of which the model writes what is not known.</summary>
        public async Task<Clip> Says(params string[] tokens)
        {
            await Begins(tokens);
            _tokens.Writer.Complete();
            Assert.Equal(string.Concat(tokens.Select(Plain)).Trim(), await Words.Words);
            return this;
        }

        /// <summary>... as far as that.</summary>
        public async Task<Clip> Begins(params string[] tokens)
        {
            foreach (string token in tokens.Skip(await Known)) _tokens.Writer.TryWrite(Token(token));
            string all = string.Concat(tokens.Select(Plain)), read = "";
            if (all.Length == 0) return this;
            await foreach (string piece in Words.ReadAsync(CancellationToken.None))
                if ((read += piece) == all) break;
            return this;
        }
    }

    [Fact]
    public async Task WhatTwoInARowHaveInCommonIsCertain()
    {
        Clip first = await new Clip().Says("Could", " you", " open", " the", " brow", ".");
        Assert.Equal("", first.Words.Certain);
        Clip second = await new Clip(first).Says("Could", " you", " open", " the", " browser", " and", " check", ".");
        Assert.Equal((0, "Could you open the"), (await second.Known, second.Words.Certain));
        Clip third = await new Clip(second).Says("Could", " you", " open", " the", " browser", " and", " check", " whether", " it");
        Assert.Equal((4, "Could you open the browser and check"), (await third.Known, third.Words.Certain));
        // What is certain stays so, whatever comes.
        Clip fourth = await new Clip(third).Says("Could", " you", " open", " the", " browser", " and", " check", ".");
        Assert.Equal((7, "Could you open the browser and check"), (await fourth.Known, fourth.Words.Certain));
    }

    /// <summary>What the model is sure of is there at once, but for the last token: the clip may end in the middle of a word.</summary>
    [Fact]
    public async Task WhatTheModelIsSureOfIsCertainAtOnce()
    {
        Clip first = await new Clip().Says("+Could", "+ you", "+ open", "+ the", "+ bro");
        Assert.Equal("Could you open the", first.Words.Certain);
        Clip second = await new Clip(first).Says("+Could", "+ you", "+ open", "+ the", "+ browser", "+,", " and", "+ check", "+ it");
        Assert.Equal((4, "Could you open the browser"), (await second.Known, second.Words.Certain));
        // (What comes after a token it was not sure of hangs on that.)
        Clip third = await new Clip(second).Says("+Could", "+ you", "+ open", "+ the", "+ browser", " and", "+ check", "+ it", "+ twice");
        Assert.Equal((5, "Could you open the browser"), (await third.Known, third.Words.Certain));
        Clip fourth = await new Clip(third).Says("+Could", "+ you", "+ open", "+ the", "+ browser", " and", "+ check", "+ it", "+ twice", "+?");
        Assert.Equal((5, "Could you open the browser and check it twice"), (await fourth.Known, fourth.Words.Certain));
    }

    /// <summary>A guess is none the better for being made twice.</summary>
    [Fact]
    public async Task WhatIsUnlikelyStaysNotEvenTheSecondTime()
    {
        Clip first = await new Clip().Says("~Read", "+ an", "+ email");
        Clip second = await new Clip(first).Says("~Read", "+ an", "+ email", "+ to");
        Assert.Equal((0, ""), (await second.Known, second.Words.Certain));
        Clip third = await new Clip(second).Says("+Write", "+ an", " email", "+ to", "+ Mr", "+.");
        Assert.Equal((0, "Write an"), (await third.Known, third.Words.Certain));
        Clip fourth = await new Clip(third).Says("+Write", "+ an", " email", "~ to", "+ Mr", "+.");
        Assert.Equal((2, "Write an email"), (await fourth.Known, fourth.Words.Certain));
    }

    /// <summary>... but what follows does not wait until the user has ended: the third time it stays.</summary>
    [Fact]
    public async Task WhatStaysTheSameOftenIsCertain()
    {
        string[] said = { "~Well", "~,", "+ can", "+ you", "+ help", "+ me" };
        Clip clip = null;
        for (int times = 1; times <= SpokenWords.Often; times++)
        {
            clip = await new Clip(clip).Says(said);
            Assert.Equal(times < SpokenWords.Often ? ("", 0.0) : ("Well, can you help me", 1.0), (clip.Words.Certain, clip.Words.Share));
        }

        // It is counted anew where it was another in between, or where another stood before it.
        foreach (string between in new[] { "~Wall", "Will" })
        {
            clip = null;
            foreach (string begins in new[] { "~Well", "~Well", between, "~Well", "~Well" })
            {
                clip = await new Clip(clip).Says(begins, "~ can", "+ you", "+ help");
                Assert.Equal("", clip.Words.Certain);
            }
            Assert.Equal("Well can you help", (await new Clip(clip).Says("~Well", "~ can", "+ you", "+ help")).Words.Certain);
        }

        // The last one may be half a word however often it comes.
        clip = null;
        for (int times = 0; times < SpokenWords.Often + 1; times++) clip = await new Clip(clip).Says("~We");
        Assert.Equal("", clip.Words.Certain);
    }

    [Theory]
    [InlineData("I", "+I", "+ don", "'t")]
    [InlineData("It costs", "+It", "+ costs", "+ ", "+1", "+2", "5")]
    [InlineData("Milli says", "+Mil", "+li", "+ says", "+ Mil", "li")]
    [InlineData("从北京", "+从", "+北京", "+12", "3")]
    [InlineData("第12号", "+第", "+12", "+号", "线")]
    [InlineData("I like", "+I", "+ like", "+ caf", "+")]
    [InlineData("안녕하세요", "+안녕", "+하세요", "+ 오늘", "은")]
    [InlineData("मुझे", "+मुझे", "+ ह", "ि")]
    public async Task AWordIsNotTakenApart(string certain, params string[] tokens) => Assert.Equal(certain, (await new Clip().Says(tokens)).Words.Certain);

    /// <summary>A clip that ends in the middle of a sentence has a full stop at its end all the same. And a character that takes two tokens is not taken apart.</summary>
    [Fact]
    public async Task WhatIsCertainEndsWithAWord()
    {
        Clip first = await new Clip().Says("明天", "，", "上海", "。");
        Clip second = await new Clip(first).Says("明天", "，", "上海", "。", "会");
        Assert.Equal("明天，上海", second.Words.Certain);
        first = await new Clip().Says("吃", "", "鱻");
        second = await new Clip(first).Says("吃", "", "魚");
        Assert.Equal("吃", second.Words.Certain);
        Clip marks = await new Clip(await new Clip().Says("…", " ")).Says("…", " ");
        Assert.Equal("", marks.Words.Certain);
    }

    /// <summary>The user stops in the middle of such a second: what was written until then counts, and where that is no news, what was written before it.</summary>
    [Fact]
    public async Task OneThatIsStoppedCountsAsFarAsItCame()
    {
        Clip first = await new Clip().Says("one", " two", " three", " four");
        Clip second = await new Clip(first).Says("one", " two", " three", " four", " five");
        Clip stopped = await new Clip(second).Begins("one", " two", " three", " four");
        Clip next = new Clip(stopped);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => stopped.Words.Words);
        await next.Says("one", " two", " three", " four", " five", " six");
        Assert.Equal((4, "one two three four five"), (await next.Known, next.Words.Certain));

        stopped = await new Clip(second).Begins("one", " two", " three", " four", " fine");
        next = await new Clip(stopped).Says("one", " two", " three", " four", " fine", " six");
        Assert.Equal((4, "one two three four fine"), (await next.Known, next.Words.Certain));
    }

    /// <summary>Who reads it has all of it, with what was known before it began.</summary>
    [Fact]
    public async Task ItIsReadFromItsBeginning()
    {
        Clip first = await new Clip().Says(" one", " two", ".");
        Clip second = await new Clip(first).Says(" one", " two", " three", ".");
        Clip third = await new Clip(second).Says(" one", " two", " three", " four", "?");
        Assert.Equal(2, await third.Known);
        var pieces = new List<string>();
        await foreach (string piece in third.Words.ReadAsync(CancellationToken.None)) pieces.Add(piece);
        Assert.Equal(" one two three four?", string.Concat(pieces));
        Assert.Equal("one two three four?", await third.Words.Words);
    }
}
