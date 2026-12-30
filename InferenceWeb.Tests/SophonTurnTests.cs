// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Sophon;
using TensorSharp.Runtime.Scheduling;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>The question Sophon-Realtime answers about its user's turn, and how its answer is read.</summary>
public sealed class SophonTurnTests : IClassFixture<SophonSyntheticCompanion>
{
    private static readonly int[][] s_letters = { new[] { 1, 11 }, new[] { 2 }, new[] { 3 }, new[] { 4 } };

    private readonly SophonSyntheticCompanion _files;

    public SophonTurnTests(SophonSyntheticCompanion files) => _files = files;

    /// <summary>The project's prompts, word for word (its duplex loop's turn check).</summary>
    [Fact]
    public void TheQuestionIsTheProjects()
    {
        Assert.Equal(
            "助手刚才说的是：“今天 晴。”\n\n用户说：<|audio|>\n\n问题：用户现在处于什么话轮状态？\n\n选项：\nA. 句子没说完，还在继续\nB. 还在组织语言，或要求先等一下\n" +
            "C. 简短附和，不是要接话\nD. 话说完了，可以接话\n\n请只回答正确选项的字母。",
            SophonTurns.Question("zh", " 今天\n晴。 ", s_letters).Text);
        Assert.Equal(
            "The user said: <|audio|>\n\nQuestion: Has the user finished speaking?\n\nOptions:\nA. just a backchannel, not taking the turn\n" +
            "B. not finished, still talking\nC. finished, the assistant can reply\nD. hesitating or asking to wait\n\nAnswer with only the letter of the correct option.",
            SophonTurns.Question("en", null, s_letters).Text);
        Assert.StartsWith("用户说：", SophonTurns.Question(null, "", s_letters).Text);
    }

    [Fact]
    public void ALongReplyIsQuotedByItsEnd()
    {
        string end = new('好', 299);
        string text = SophonTurns.Question("zh", "开头" + end + "。", s_letters).Text;
        Assert.StartsWith("助手刚才说的是：“" + end + "。”", text);
        // Not through the middle of a character of two code units.
        Assert.StartsWith("助手刚才说的是：“" + end + "”", SophonTurns.Question("zh", "开头😀" + end, s_letters).Text);
    }

    /// <summary>The letters' probabilities among themselves, each the best of its spellings, put where the option says.</summary>
    [Fact]
    public void TheAnswerIsReadFromTheLetters()
    {
        var logits = new float[16];
        Array.Fill(logits, 20f);
        logits[1] = -5f;
        logits[11] = MathF.Log(1);
        logits[2] = MathF.Log(2);
        logits[3] = MathF.Log(3);
        logits[4] = MathF.Log(4);
        SpokenTurnState zh = SophonTurns.Question("zh", null, s_letters).Read(logits), en = SophonTurns.Question("en", null, s_letters).Read(logits);
        void Is(double expected, float actual) => Assert.Equal(expected, actual, 5);
        Is(0.1, zh.Unfinished);
        Is(0.2, zh.Hesitating);
        Is(0.3, zh.Backchannel);
        Is(0.4, zh.Finished);
        Is(0.1, en.Backchannel);
        Is(0.2, en.Unfinished);
        Is(0.3, en.Finished);
        Is(0.4, en.Hesitating);
    }

    /// <summary>The request that asks ends at its prompt: nothing is decoded.</summary>
    [Fact]
    public void AskingTakesNoToken()
    {
        using var driver = new SpokenTurnDriver(SophonTurns.Question("zh", null, s_letters));
        Assert.True(driver.NextNeedsLogits);
        Assert.Null(driver.Answer);
        var logits = new float[16];
        logits[4] = 10;
        DriverSlot slot = driver.Next(logits, null, () => throw new InvalidOperationException("no token is drawn"));
        Assert.Equal(DriverSlot.Stop(), slot);
        Assert.True(driver.Answer.Value.Finished > 0.99f);
    }

    [Fact]
    public void AModelWithItsEarIsAsked()
    {
        using var thinker = new Qwen3Model(_files.Thinker, BackendType.Cpu);
        ISophonThinker model = thinker;
        Assert.False(model.JudgesSpokenTurns);
        // A Qwen3 is Sophon only with it, and only Sophon is told that it is.
        Assert.Null(model.SpokenReplySystemPrompt(null));
        Assert.Null(model.SpokenReplyToolsPrompt("en"));
        Assert.Null(model.LanguageChangeNote("en"));
        model.LoadAudioEncoder(_files.Ear);
        Assert.StartsWith("You are Sophon", model.SpokenReplySystemPrompt(null), StringComparison.Ordinal);
        Assert.StartsWith("你是智子", model.SpokenReplySystemPrompt("Chinese"), StringComparison.Ordinal);
        Assert.StartsWith("You can call", model.SpokenReplyToolsPrompt("English"), StringComparison.Ordinal);
        Assert.Null(model.AssistantSystemPrompt);   // (it calls none of a host's)
        Assert.Equal("(The user is speaking English now.)", model.LanguageChangeNote("English"));
        Assert.All(new[] { "zh", "en", "ja", "ko" }, language => Assert.NotNull(SpokenLanguage.Of(model.LanguageChangeNote(language))));
        Assert.True(model.JudgesSpokenTurns);
        Assert.True(model.HearsItsOwnReplies);
        Assert.Null(model.SpokenThought);
        int[][] letters = SpokenTurnQuestion.LetterTokens(thinker.Tokenizer);
        Assert.Equal(4, letters.Length);
        for (int i = 0; i < 4; i++) Assert.All(letters[i], token => Assert.Equal(((char)('A' + i)).ToString(), thinker.Tokenizer.Decode(new() { token }).Trim()));
        // Later in a pause the model need be less sure; after the longest one it is not asked.
        SpokenTurnPolicy policy = model.SpokenTurnPolicy;
        Assert.Equal(policy.Checks.OrderBy(c => c.SilenceSeconds), policy.Checks);
        Assert.Equal(policy.Checks.OrderByDescending(c => c.Finished), policy.Checks);
        Assert.True(policy.Checks[^1].SilenceSeconds <= policy.LongestSilenceSeconds);
    }
}
