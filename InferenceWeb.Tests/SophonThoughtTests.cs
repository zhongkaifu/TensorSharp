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
using System.Security.Cryptography;
using System.Text;
using TensorSharp;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Sophon;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>What Sophon-Realtime v2 is told and asked while it thinks and speaks at once, and how its words are cut.</summary>
public sealed class SophonThoughtTests
{
    private static readonly SpokenThoughtPolicy Policy = SophonRelease.V2.Thought;

    private static readonly int[][] s_letters = { new[] { 1, 11 }, new[] { 2 }, new[] { 3 }, new[] { 4 } };

    /// <summary>The project's prompts (prompts/system.txt and prompts/about.txt), byte for byte.</summary>
    [Fact]
    public void ThePromptsAreTheProjects()
    {
        static string Hash(string text) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
        Assert.Equal("ec0cd9ab1e667dae3a030bce78db42a2c0ff2af876810e6eefdf4da79e0ef4e1", Hash(SophonPrompts.SystemV2));
        Assert.Equal("4e810e542bef7577eda3c3365d3843e8224a1518a39ee213c455159706ee8555", Hash(Policy.Facts));
        Assert.Equal(SophonPrompts.SystemV2, SophonRelease.V2.System("zh"));
        Assert.Equal(SophonPrompts.SystemV2, SophonRelease.V2.System(null));
        Assert.StartsWith("You are Sophon", SophonRelease.V2.Assistant, StringComparison.Ordinal);
        Assert.Null(SophonRelease.Flash.Assistant);
        // The first release does not think while it speaks.
        Assert.Null(SophonRelease.Flash.Thought);
    }

    /// <summary>A clause has six words, or twelve characters where there is Chinese in it: the first mark from there on ends it.</summary>
    [Theory]
    [InlineData("Yes, it is a good idea, and here is why.", "Yes, it is a good idea,")]
    [InlineData("It costs 81.8 dollars, or 1,000 in all, I think.", "It costs 81.8 dollars, or 1,000 in all,")]
    [InlineData("Well now. That is what they all say. Yes.", "Well now. That is what they all say.")]
    [InlineData("It is a nice day today", null)]
    [InlineData("It is a nice day today.", null)]
    [InlineData("It is a nice day today! ", "It is a nice day today!")]
    [InlineData("One, two, three.", null)]
    [InlineData("好的，我们明天下午三点见面，然后再说。", "好的，我们明天下午三点见面，")]
    [InlineData("好的，没问题。", null)]
    [InlineData("", null)]
    [InlineData(" , ", null)]
    public void AClauseEndsAtAMark(string text, string clause)
        => Assert.Equal(clause ?? "", text[..Math.Max(0, Policy.ClauseEnd(text))]);

    [Theory]
    [InlineData(" check that for you. It is", " check that for you.")]
    [InlineData("想一想，大概是", "想一想，")]
    [InlineData(" see", "")]
    public void AFillerEndsAtTheFirstMark(string text, string filler) => Assert.Equal(filler, text[..Math.Max(0, Policy.FillerEnd(text))]);

    [Theory]
    [InlineData(" Let me check that.", true)]
    [InlineData(" Hold on, let me know", true)]
    [InlineData(" Let me knock first.", true)]
    [InlineData(" Let me know your time zone.", false)]
    [InlineData(" 让我想想。", true)]
    [InlineData(" 让我知道你在哪里。", false)]
    public void AnInvitationPromisesNothing(string filler, bool promises) => Assert.Equal(promises, Policy.Promises(filler));

    /// <summary>What must not be said before the thought is over: an answer, a verdict, a number.</summary>
    [Theory]
    [InlineData("Let me see, the answer is clear.", "answer is")]
    [InlineData("Sally has two brothers.", "two")]
    [InlineData("Yes, it does.", "Yes")]
    [InlineData("The argument is not valid.", "is not valid")]
    [InlineData("It doesn't follow from that.", "doesn't follow")]
    [InlineData("所以答案是巴黎。", "答案是")]
    [InlineData("一共三个苹果。", "三个")]
    [InlineData("That is a lovely question about Paris.", null)]
    [InlineData("这个问题很有意思。", null)]
    public void AConclusionIsRecognized(string text, string conclusion)
    {
        int at = Policy.Conclusion(text);
        if (conclusion == null) Assert.Equal(-1, at);
        else Assert.StartsWith(conclusion, text[at..].TrimStart(), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("I think that it is quite all right.", true)]
    [InlineData("He said that it is quite all right.\"", true)]
    [InlineData("It is quite all right, I think,", false)]
    [InlineData("I spoke to Dr.", false)]
    [InlineData("今天的天气真的非常不错呢。", true)]
    [InlineData("好的。", false)]
    public void ASentenceEndsAPassage(string text, bool ends) => Assert.Equal(ends, Policy.EndsPassage(text));

    /// <summary>The short question that stands in the conversation has two answers; the others are not likely at all.</summary>
    [Fact]
    public void TheQuestionWithinTheConversationIsTheProjects()
    {
        SpokenTurnQuestion question = SophonTurns.QuestionWithin(s_letters);
        Assert.Equal("<|audio|>\n\n用户说完了吗？A. 说完了 B. 没说完 只答字母。", question.Text);
        var logits = new float[16];
        Array.Fill(logits, 20f);
        logits[1] = -5f;
        logits[11] = MathF.Log(3);
        logits[2] = MathF.Log(1);
        SpokenTurnState state = question.Read(logits);
        Assert.Equal((0.75f, 0.25f, 0f, 0f), (state.Finished, state.Unfinished, state.Backchannel, state.Hesitating));
        Assert.Throws<ArgumentException>(() => new SpokenTurnQuestion("?", s_letters, new[] { 0 }));
        Assert.Throws<ArgumentException>(() => new SpokenTurnQuestion("?", s_letters[..1], new[] { 0, 1 }));
    }

    /// <summary>A clause that is still being written is said up to its last word, which may go on, or to the words a conclusion may begin with.</summary>
    [Theory]
    [InlineData("I can't", 0)]
    [InlineData("I can't check li", 13)]
    [InlineData("I can't check live,", 19)]
    [InlineData("Well, this argument is ", 19)]
    [InlineData("Well, this argument is not deduct", 19)]
    [InlineData("Well, this argument is about", 19)]
    [InlineData("Well, this argument is about ", 28)]
    [InlineData("So I think the ans", 14)]
    [InlineData("So I think the answer ", 14)]
    [InlineData("So the thing does no", 12)]
    [InlineData("我无", 0)]
    [InlineData("我无法直接", 5)]
    [InlineData("你说的这个论证是", 7)]
    [InlineData("你说的这个论证不成", 7)]
    [InlineData("我觉得正确的答案", 6)]
    [InlineData("篮子里一共有三", 6)]
    [InlineData("我是Sophon", 0)]
    [InlineData("你好，我是Soph", 4)]
    public void AClauseInTheMakingIsSaidUpToWhatMayStillChange(string text, int sayable)
    {
        Assert.Equal(-1, SophonThoughts.Policy.Conclusion(text));
        Assert.Equal(sayable, SophonThoughts.Policy.Sayable(text));
    }

    /// <summary>The longer the user has been speaking the more silence there must be, however sure the model is.</summary>
    [Fact]
    public void ALongerTurnNeedsMoreSilence()
    {
        Func<double, double, double> least = SophonRelease.V2.Turns.LeastSilence;
        Assert.Equal(new[] { 0.35, 0.65, 0.95, 1.1, 1.1 }, new[] { 1.0, 3, 5, 6, 60 }.Select(seconds => Math.Round(least(seconds, 0), 3)));
        // Longer than a pause that the user went on from.
        Assert.Equal(new[] { 0.7, 1.1, 1.54, 1.6 }, new[] { (1.0, 0.5), (6, 0.5), (6, 1.1), (6, 1.9) }.Select(turn => Math.Round(least(turn.Item1, turn.Item2), 3)));
        Assert.Null(SophonRelease.Flash.Turns.LeastSilence);
    }

    /// <summary>The model is believed the sooner the longer the user has been silent, and not at all before the first check.</summary>
    [Fact]
    public void ALongerSilenceNeedsLessCertainty()
    {
        SpokenTurnPolicy policy = SophonRelease.V2.Turns;
        Assert.True(policy.AsksWithReply);
        Assert.Equal(new[] { float.PositiveInfinity, 0.95f, 0.95f, 0.93f, 0.85f, 0.85f, 0.5f, 0.3f, 0.15f, 0.15f },
            new[] { 0.19, 0.2, 0.59, 0.6, 0.9, 1.1, 1.2, 1.5, 2, 9 }.Select(policy.EnoughAfter));
        Assert.False(SophonRelease.Flash.Turns.AsksWithReply);
    }

    /// <summary>A clip stands before the words of its message, whichever renderer the prompt takes.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AThinkersPromptHasAPlaceForAClip(bool fromTemplate)
    {
        string template = null;
        if (fromTemplate)
        {
            using Stream file = typeof(SophonThoughtTests).Assembly.GetManifestResourceStream("InferenceWeb.Tests.Fixtures.Qwen35.chat_template.jinja");
            template = new StreamReader(file).ReadToEnd();
        }
        var history = new List<ChatMessage>
        {
            new() { Role = "system", Content = "Be brief." },
            new() { Role = "user", Content = "", AudioPaths = new() { "a.wav" } },
            new() { Role = "assistant", Content = "Yes." },
            new() { Role = "user", Content = "And this?", AudioPaths = new() { "b.wav" } },
        };
        string prompt = ChatTemplate.RenderFromGgufTemplate(template, history, architecture: "qwen35", enableThinking: false);
        Assert.Contains("<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n", prompt, StringComparison.Ordinal);
        Assert.Contains("<|im_start|>user\n<|audio|>\nAnd this?<|im_end|>\n", prompt, StringComparison.Ordinal);
        Assert.EndsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n", prompt, StringComparison.Ordinal);
    }
}
