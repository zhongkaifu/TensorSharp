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
using TensorSharp.Server.Realtime;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>What Sophon-Realtime v2 is told and asked while it thinks and speaks at once, and how its words are cut.</summary>
public sealed class SophonThoughtTests
{
    private static readonly SpokenThoughtPolicy Policy = SophonRelease.V2.Thought;

    private static readonly int[][] s_letters = { new[] { 1, 11 }, new[] { 2 }, new[] { 3 }, new[] { 4 } };

    /// <summary>Two numbers with an operator between them: what follows is their result. Null: the text's end may still become that.</summary>
    [Theory]
    [InlineData("327加48等于375。", true)]
    [InlineData("327 乘以 48", true)]
    [InlineData("三百二十七乘四十八", true)]
    [InlineData("23 times 17 is 391.", true)]
    [InlineData("Sure, 23 Multiplied by 17", true)]
    [InlineData("Twenty plus five", true)]
    [InlineData("1,500 + 2.5", true)]
    [InlineData("12 / 4", true)]
    [InlineData("12÷4", true)]
    [InlineData("327", null)]
    [InlineData("327 ", null)]
    [InlineData("327 t", null)]
    [InlineData("327 multiplied", null)]
    [InlineData("327加", null)]
    [InlineData("327 加上 ", null)]
    [InlineData(" “327", null)]
    [InlineData("Sure, 327", false)]
    [InlineData("Sure, 327 ", false)]
    [InlineData("Sure, 327 times", null)]
    [InlineData("Sure, 327 times 48", true)]
    [InlineData("It is Thursday, December 31st, 2026", false)]
    [InlineData("It's 9", false)]
    [InlineData("I'll put the three", false)]
    [InlineData("我来帮你写一", false)]
    [InlineData("It's 9:44 PM on the 30th,", false)]
    [InlineData("今天是2026年12月30日，", false)]
    [InlineData("一起加油，", false)]
    [InlineData("It takes 10-15 minutes, ", false)]
    [InlineData("They are open 24/7 for you.", false)]
    [InlineData("I have told you 3 times already.", false)]
    [InlineData("There are three files in it.", false)]
    [InlineData("", false)]
    public void ASumIsToldFromItsTerms(string text, bool? worksOut) => Assert.Equal(worksOut, Policy.WorksOut(text));

    /// <summary>The project's prompts (prompts/system.txt and prompts/about.txt), byte for byte.</summary>
    [Fact]
    public void ThePromptsAreTheProjects()
    {
        static string Hash(string text) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
        Assert.Equal("ec0cd9ab1e667dae3a030bce78db42a2c0ff2af876810e6eefdf4da79e0ef4e1", Hash(SophonPrompts.SystemV2));
        Assert.Equal(SophonPrompts.SystemV2, Policy.SystemPrompt);
        // (Nothing has to tell a conclusion apart in a reply that is written after its thought: it is all in the user's language.)
        Assert.Contains($"say it right away as \"{Policy.Concludes}\" followed by the option letter or word.", SophonPrompts.SystemV2, StringComparison.Ordinal);
        Assert.Contains("tell the user right away, in their own language, what the answer is: the option letter or word.", SophonPrompts.WrittenV2, StringComparison.Ordinal);
        Assert.DoesNotContain(Policy.Concludes, SophonPrompts.WrittenV2, StringComparison.Ordinal);
        Assert.Equal("4e810e542bef7577eda3c3365d3843e8224a1518a39ee213c455159706ee8555", Hash(Policy.Facts));
        Assert.Equal(SophonPrompts.WrittenV2, SophonRelease.V2.System("zh"));
        Assert.Equal(SophonPrompts.WrittenV2, SophonRelease.V2.System(null));
        Assert.Equal("en", SpokenLanguage.Of(SophonPrompts.SystemV2));   // (what a first turn's language is compared with where a client adds its own)
        Assert.StartsWith("You are Sophon", SophonRelease.V2.Assistant, StringComparison.Ordinal);
        Assert.Null(SophonRelease.Flash.Assistant);
        // It follows its user by itself, but not under a client's instructions.
        Assert.Null(SophonRelease.V2.LanguageChange("zh", false));
        Assert.StartsWith("（用户现在说的是中文。", SophonRelease.V2.LanguageChange("zh", true), StringComparison.Ordinal);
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

    /// <summary>Whether a whole reply only announces something its model is asked with the reply's words; unless it asks something back, says that it thinks, or is too long for that.</summary>
    [Theory]
    [InlineData("好，那我给你讲一个关于月亮和星星的睡前故事。", true)]
    [InlineData("I'll craft a longer bedtime story for you right now.\n\nLet me start with the keeper's quiet routine.", true)]
    [InlineData("The Titanic sank in 1912.", true)]
    [InlineData("三国故事可太多了，你想听哪一段？", false)]
    [InlineData("Which file do you mean? ", false)]
    [InlineData("我来算一下。", false)]
    [InlineData("I'll work that out for you.", false)]
    [InlineData(" \n", false)]
    [InlineData("", false)]
    public void AReplyIsAskedAboutWhereItEnds(string words, bool asks)
    {
        SpokenJudgement judgement = Policy.OnlyAnnounces(words);
        Assert.Equal(asks, judgement != null);
        if (asks) Assert.Contains($"\"{words}\"", judgement.Question);
        Assert.Null(Policy.OnlyAnnounces(words + string.Concat(Enumerable.Repeat(" And then it went on.", 12))));
    }

    /// <summary>A number or a day of the week in an answer. Null: the text's end may begin one.</summary>
    [Theory]
    [InlineData("It's 5", true)]
    [InlineData("Tom is twelve", true)]
    [InlineData("A dozen", true)]
    [InlineData("Today is Thursday", true)]
    [InlineData("还剩十四块", true)]
    [InlineData("一共三千多", null)]
    [InlineData("一共三千多元", true)]
    [InlineData("差不多了", false)]
    [InlineData("今天是星期四", true)]
    [InlineData("今天是星期", null)]
    [InlineData("一共十四", null)]
    [InlineData("You told me one thing", false)]
    [InlineData("从前有一个小女孩", false)]
    [InlineData("The Eiffel Tower is about", false)]
    [InlineData("", false)]
    public void ANumberIsRecognized(string text, bool? states) => Assert.Equal(states, Policy.StatesNumber(text));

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
    [InlineData("It is a Friday.", "Friday")]
    [InlineData("那天是星期五。", "星期五")]
    [InlineData("下周三就到了。", "周三")]
    [InlineData("That is a lovely question about Paris.", null)]
    [InlineData("That is a lovely way to end the week.", null)]
    [InlineData("这个问题很有意思。", null)]
    [InlineData("这周的天气不错，周围也很安静。", null)]
    [InlineData("我没法实时联网，所以不知道今天有什么新闻。", null)]
    [InlineData("那一定是一次很棒的旅行。", null)]
    public void AConclusionIsRecognized(string text, string conclusion)
    {
        int at = Policy.Conclusion(text);
        if (conclusion == null) Assert.Equal(-1, at);
        else Assert.StartsWith(conclusion, text[at..].TrimStart(), StringComparison.Ordinal);
    }

    /// <summary>A conclusion in the words of another language is one as well: a reply that goes on has said it.</summary>
    [Theory]
    [InlineData("zh")]
    [InlineData("de")]
    [InlineData("es")]
    [InlineData("fr")]
    [InlineData("it")]
    [InlineData("pt")]
    [InlineData("ja")]
    [InlineData("ko")]
    [InlineData("ru")]
    public void WhatAnotherLanguageConcludesWithIsRecognized(string language)
    {
        Assert.NotEqual(-1, Policy.Conclusion($"… {Policy.ConcludesIn(language)} B"));
        Assert.NotEqual(-1, Policy.Conclusion(Policy.Concludes + " B"));
        Assert.Contains(Policy.ConcludesIn(language), Policy.Answers);
        Assert.Contains(Policy.Concludes, Policy.Answers);
        Assert.Null(Policy.ConcludesIn("en"));
    }

    [Theory]
    [InlineData("I'll work that out for you. It will be", "I'll work that out for you.")]
    [InlineData("Let me count them, one by one", "Let me count them,")]
    [InlineData("I'll work that out for you", "")]
    [InlineData("I'll work out 1,250 over 2.5. That", "I'll work out 1,250 over 2.5.")]
    [InlineData("I'll count from 6:45", "")]
    [InlineData("我来算一下到6:45还有多久。还", "我来算一下到6:45还有多久。")]
    [InlineData("I'll work on that file.", "")]
    [InlineData("Let me look at the counter.", "")]
    [InlineData("I think that it rains.", "")]
    [InlineData("好的，我来算一下。所以", "好的，我来算一下。")]
    [InlineData("让我仔细梳理一下这个逻辑关系。", "让我仔细梳理一下这个逻辑关系。")]
    [InlineData("我来数一下，", "我来数一下，")]
    [InlineData("我来处理一下。", "")]
    [InlineData("我去查一下数据。", "")]
    [InlineData("", "")]
    public void WhoSaysThatItThinksMust(string text, string said) => Assert.Equal(said, text[..Policy.SaysItThinks(text)]);

    /// <summary>Whatever a model says over and over, looking through it takes no time to speak of.</summary>
    [Fact]
    public async Task RepeatedWordsTakeNoLongerThanOthers()
    {
        string[] texts = [.. new[] { "当然可以", "当然可以，", "好的，没问题，", "明白了", "sure, of course, ", "all right, ", "I'll work ", "我来算一下，", "3, " }
            .Select(words => string.Concat(Enumerable.Repeat(words, 100)))];
        await Task.Run(() =>
        {
            foreach (string text in texts)
            {
                Assert.InRange(Policy.Announces(text), 0, text.Length);
                Assert.InRange(Policy.SaysItThinks(text), 0, text.Length);
                Assert.NotNull(Policy.Remembered(text));
            }
        }).WaitAsync(RealtimeTalk.Patience);
    }

    /// <summary>What its server had a reply say while it thought is not among the model's own words when it reads that later.</summary>
    [Theory]
    [InlineData("I'll work that out for you.   I'm still thinking. Bear with me. So the answer is Friday.", "I'll work that out for you. So the answer is Friday.")]
    [InlineData("我来算一下。  我还在想。  所以答案是15696。", "我来算一下。  所以答案是15696。")]
    [InlineData("我来算一下。我还在想。请再等一下。还需要一点时间。", "我来算一下。")]
    [InlineData("  It is  a quarter past eight. ", "  It is  a quarter past eight. ")]
    [InlineData(" I'm still thinking.", " I'm still thinking.")]
    [InlineData("", "")]
    public void AReplyIsRememberedWithoutItsWaiting(string said, string remembered)
    {
        Assert.Equal(remembered, Policy.Remembered(said));
        var history = new List<ChatMessage>
        {
            new() { Role = "user", Content = said }, new() { Role = "assistant", Content = said, ToolCalls = [new ToolCall { Name = "look_up" }] }, new() { Role = "assistant" },
        };
        List<ChatMessage> read = HostedRealtimeModel.Remembered(history, Policy.Remembered);
        Assert.Equal((said, remembered, "", "look_up"), (read[0].Content, read[1].Content, read[2].Content, Assert.Single(read[1].ToolCalls).Name));
        Assert.Equal(said, history[1].Content);
        Assert.Equal(said == remembered, ReferenceEquals(history[1], read[1]));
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
    [InlineData("My dear friend, it is a Fri", 18)]
    [InlineData("那一天应该是星", 5)]
    [InlineData("我没法实时联网，所", 9)]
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
