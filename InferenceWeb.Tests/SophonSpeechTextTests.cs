// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using TensorSharp.Models.Sophon;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// What Sophon-Realtime's talker reads of a reply (<see cref="SophonSpeechText"/>): the text it speaks, with the project's own
/// results for the same texts; where a long text is cut; and that neither depends on how the text comes.
/// </summary>
public sealed class SophonSpeechTextTests
{
    /// <summary>A text; what may be spoken of it while more can follow; and once it is whole. The results are those of the
    /// project's <c>tag_clean</c>.</summary>
    public static TheoryData<string, string, string> Spoken => new()
    {
        { "[laughter]好的，我知道了。", "[laughter]好的，我知道了。", "[laughter]好的，我知道了。" },
        { "他<strong>真的</strong>来了。", "他<strong>真的</strong>来了。", "他<strong>真的</strong>来了。" },
        { "这个<strong>非常重要，一定要记住", "这个<strong>非常重要</strong>，一定要记住", "这个<strong>非常重要</strong>，一定要记住" },
        { "<laughter>哈哈哈</laughter>，太好笑了", "<laughter>哈哈哈</laughter>，太好笑了", "<laughter>哈哈哈</laughter>，太好笑了" },
        { "[smiles] Sure (quietly), let's go.", " Sure , let's go.", " Sure , let's go." },
        { "（小声地）你好【注】吗？", "你好吗？", "你好吗？" },
        { "**重点**：`x`#1", "重点：x1", "重点：x1" },
        { "Call (415) 555-2671, (123) or so.", "Call 415-555-2671,  or so.", "Call 415-555-2671,  or so." },
        { "电话（021）12345678。", "电话021-12345678。", "电话021-12345678。" },
        { "It is (415) ", "It is ", "It is  " },
        { "12 * 4 = 48, 2*3, **5** 6, *5* 6, 7 ** 8", "12 × 4 = 48, 2×3, 5 6, 5 6, 7  8", "12 × 4 = 48, 2×3, 5 6, 5 6, 7  8" },
        { "It is 12 *", "It is 12 ", "It is 12 " },
        { "三个数 [1, 2, 3 都在", "三个数 ", "三个数 " },
        { "a < b and c > d", "a  d", "a  d" },
        { "把温度调到≥26度，不要≤20", "把温度调到 at least 26度，不要 at most 20", "把温度调到 at least 26度，不要 at most 20" },
        { "A→B", "A, so B", "A, so B" },
        { "an open (aside that goes on for much longer than forty characters) here", "an open aside that goes on for much longer than forty characters) here", "an open aside that goes on for much longer than forty characters) here" },
        { "an open [bracket that never closes and goes on for a long while without an end", "an open bracket that never closes and goes on for a long while without an end", "an open bracket that never closes and goes on for a long while without an end" },
        { "[breath", "", "" },
        { "你好 [laug", "你好 ", "你好 " },
        { "</strong>没有开头", "没有开头", "没有开头" },
        { "<strong><strong>两次</strong></strong>完", "<strong>两次</strong>完", "<strong>两次</strong>完" },
        { "一<laughter>二<strong>三，四", "一<laughter>二<strong>三</strong>，四", "一<laughter>二<strong>三</strong>，四</laughter>" },
        { "[sigh][cough][quick_breath]嗯", "[sigh][cough][quick_breath]嗯", "[sigh][cough][quick_breath]嗯" },
        { "x<b>粗</b>y", "x粗y", "x粗y" },
        { "数学：f(x)=2x+1", "数学：f=2x+1", "数学：f=2x+1" },
    };

    [Theory]
    [MemberData(nameof(Spoken))]
    public void SoundsStayAndMarksGo(string text, string soFar, string whole)
    {
        Assert.Equal(soFar, SophonSpeechText.Speakable(text, final: false));
        Assert.Equal(whole, SophonSpeechText.Speakable(text, final: true));
    }

    /// <summary>Ours: nobody wants to hear code or a table read out.</summary>
    [Theory]
    [InlineData("Run this:\n```sh\nls -l\n```\nThen look.", "Run this:\nThen look.")]
    [InlineData("看表：\n| a | b |\n|---|---|\n| 1 | 2 |\n就这些。", "看表：\n就这些。")]
    [InlineData("```\nonly code", "")]
    [InlineData("Steps:\n1. ```sh\n   ls -l\n   ```\n2. Look.\n- ~\n", "Steps:\n2. Look.\n- ~\n")]
    [InlineData("> ```\n> code\n> ```\nAfter it.", "After it.")]
    [InlineData("````md\n```\ncode\n```\nstill code\n````\nAfter it.", "After it.")]
    [InlineData("```sh\nls\n```sh\n- ```\n  ```  \nAfter it.", "After it.")]
    // Code on a line of the text is a part of it.
    [InlineData("Type ```ls -l``` there.\nThen look.", "Type ls -l there.\nThen look.")]
    [InlineData("```ls -l```\nThen look.", "ls -l\nThen look.")]
    [InlineData("- ``ls`` shows it.\n- |x| is a size.", "- ls shows it.\n- |x| is a size.")]
    public void CodeAndTablesAreNotSpoken(string text, string spoken)
    {
        Assert.Equal(spoken, SophonSpeechText.Speakable(text, final: true));
        for (int n = 0; n <= text.Length; n++) Assert.StartsWith(SophonSpeechText.Speakable(text[..n], final: false), spoken, StringComparison.Ordinal);
    }

    /// <summary>What was given out while a text came is the beginning of what is spoken of the whole.</summary>
    [Fact]
    public void WhatIsSpokenOnlyGrows()
    {
        string[] bits =
        {
            "[laughter]", "<strong>", "</strong>", "<laughter>", "</laughter>", "[smiles]", "(aside)", "（旁白）", "**", "`", "```", "\n", "| x |\n", "→", "(", "[", "<", ")", "]", ">",
            "你好", "，", "。", "hello", " world", "3.5", ".", new string('x', 45), "- ", "1", "2) ", "> ", "  ", " ",
        };
        var rng = new Random(3);
        for (int i = 0; i < 1000; i++)
        {
            string text = string.Concat(Enumerable.Range(0, rng.Next(1, 14)).Select(_ => bits[rng.Next(bits.Length)])), last = "";
            for (int n = 1; n <= text.Length; n++)
            {
                string now = SophonSpeechText.Speakable(text[..n], final: false);
                Assert.True(now.StartsWith(last, StringComparison.Ordinal), $"'{text}' at {n}: '{last}' then '{now}'");
                last = now;
            }
            Assert.StartsWith(last, SophonSpeechText.Speakable(text, final: true), StringComparison.Ordinal);
        }
    }

    // ================================================================ segments

    /// <summary>A sentence of 11 characters: ten take 2.2 s by the estimate.</summary>
    private const string Sentence = "今天的天气真是太好了。";

    [Fact]
    public void ALongTextIsCutAtItsSentences()
    {
        // 25 s of speech are past in the twelfth sentence.
        string[] segments = Segments(string.Concat(Enumerable.Repeat(Sentence, 30)));
        Assert.Equal(new[] { 12 * 11, 12 * 11, 6 * 11 }, segments.Select(s => s.Length));
        // Words take 0.4 s: the 63rd is at 25.2 s. "3.5" ends no sentence. (German numbers are not put into words.)
        string words = string.Join(' ', Enumerable.Repeat("Wort", 64)) + " ist 3.5 nun. Und dies folgt.";
        Assert.Equal(new[] { words[..(words.IndexOf("nun.", StringComparison.Ordinal) + 4)], "Und dies folgt." }, Segments(words));
    }

    [Fact]
    public void ATextWithoutSentencesIsCutAtAClause()
    {
        // 40 s are 182 characters; the comma five after them is within reach.
        string clause = new string('天', 187) + "，" + new string('地', 20);
        Assert.Equal(new[] { 188, 20 }, Segments(clause).Select(s => s.Length));
        // No clause ends near: right there.
        Assert.Equal(new[] { 182, 118 }, Segments(new string('天', 300)).Select(s => s.Length));
        // Marks alone take no time, but a context has its limit.
        Assert.All(Segments(string.Concat(Enumerable.Repeat("- ", 700)) + "好。"), s => Assert.InRange(s.Length, 1, 600));
    }

    /// <summary>v2's talker says 150 characters in one go: the segment ends with the clause.</summary>
    [Fact]
    public void AShortWindedTalkerIsCutAtItsClauses()
    {
        string clause = "这是一个很长的句子，";
        Assert.Equal(new[] { 150, 50 }, Segments(string.Concat(Enumerable.Repeat(clause, 20)), segments: SophonSegments.V2).Select(s => s.Length));
        // "1,000" and "3.5" end nothing; a comma with a space after it does.
        string words = new string('a', 149) + " 1,000 oder 3.5 davon, und nicht mehr.";
        Assert.Equal(new[] { words[..(words.IndexOf("davon,", StringComparison.Ordinal) + 6)], "und nicht mehr." }, Segments(words, segments: SophonSegments.V2));
        // Without any end near, twice as far.
        Assert.Equal(new[] { 300, 100 }, Segments(new string('天', 400), segments: SophonSegments.V2).Select(s => s.Length));

        var rng = new Random(5);
        string text = string.Concat(Enumerable.Range(0, 80).Select(i => i % 7 == 0 ? "It costs 1,000 now. " : i % 3 == 0 ? "hello world, " : Sentence));
        string[] whole = Segments(text, segments: SophonSegments.V2);
        Assert.Equal(whole, Segments(text, () => rng.Next(1, 9), SophonSegments.V2));
        Assert.Equal(whole, Segments(text, () => 1, SophonSegments.V2));
        Assert.All(whole.SkipLast(1), s => Assert.InRange(s.Length, 150, 175));
    }

    /// <summary>A voice with little in hand ends its segment with the next clause, for with all of a segment's text it waits for no more: one of a few letters goes with the
    /// next, and nothing ends within a number or behind "Dr.". How the text comes does not matter.</summary>
    [Theory]
    [InlineData("好的，北京的历史很长，有300万人住在那里，都城。就这样。", "好的，北京的历史很长，", "有三百万人住在那里，", "都城。就这样。")]
    [InlineData("配料如下：三个鸡蛋，还有一杯牛奶和糖。好的。", "配料如下：三个鸡蛋，", "还有一杯牛奶和糖。", "好的。")]
    [InlineData("Well, I think Dr. Lee said so. It costs 1,000 now, or 3.5 then. Is that all?", "Well, I think Dr. Lee said so.", "It costs one thousand now,", "or three point five then.", "Is that all?")]
    [InlineData("There are three things: one, two and three. Fine.", "There are three things:", "one, two and three.", "Fine.")]
    // A point with a space behind it ends a sentence, though its last word is short, but no abbreviation.
    [InlineData("You could go for a swim. There is a cafe as well. I like it.", "You could go for a swim.", "There is a cafe as well.", "I like it.")]
    [InlineData("It is at 5 p.m. today in the U.S. office. Prof. Ray and J. Smith were there, a.k.a. The Two. So it is.",
        "It is at five p.m. today in the U.S. office.", "Prof. Ray and J. Smith were there,", "a.k.a. The Two. So it is.")]
    [InlineData("You may bring fruit, e.g. some apples, or the like etc. and a cake.", "You may bring fruit,", "e.g. some apples,", "or the like etc. and a cake.")]
    [InlineData("오늘은 날씨가 좋아요. 밖에 나가서 놀아요. 네.", "오늘은 날씨가 좋아요.", "밖에 나가서 놀아요.", "네.")]
    // (The comma of a Japanese text is no clause's end in a Chinese one: it stands in lists.)
    [InlineData("玉ねぎを炒めてから、肉と野菜を加えて、煮ます。", "玉ねぎを炒めてから、", "肉と野菜を加えて、", "煮ます。")]
    [InlineData("请你买苹果、香蕉、梨子、葡萄和牛奶，再买面包。", "请你买苹果、香蕉、梨子、葡萄和牛奶，", "再买面包。")]
    // (What a tag is around stays together.)
    [InlineData("It was <laughter>so very funny, really, I say</laughter> that day, yes.", "It was <laughter>so very funny, really, I say</laughter> that day,", "yes.")]
    public void AVoiceWithLittleInHandIsCutAtItsClauses(string text, params string[] cut)
    {
        Assert.Equal(cut, Segments(text, segments: SophonSegments.V2, soon: true));
        Assert.Equal(cut, Segments(text, () => 1, SophonSegments.V2, soon: true));
        Assert.Single(Segments(text, () => 1, SophonSegments.V2));
    }

    /// <summary>... with one that the talker has not read into: what it was given of later ones goes back. A voice that has enough again goes on in the segment it is in.</summary>
    [Fact]
    public void WhatTheTalkerHasReadStaysInItsSegment()
    {
        var speech = new SophonSpeechText(Encode, Decode, SophonSegments.V2);
        speech.Append("今天的天气真是太好了，我们去公园吧，好不好？那");
        speech.Update();
        Assert.False(speech.SegmentEnded);
        int first = Encode("今天的天气真是太好了，").Count;
        Assert.True(speech.Tokens.Count > first);
        speech.EndsSoonFrom = first + 1;
        speech.Update();
        Assert.Equal("今天的天气真是太好了，我们去公园吧，", Decode(speech.Tokens.ToList()));
        Assert.True(speech.SegmentEnded);

        speech.NextSegment();
        speech.Append("就走，现在就走，一起走。");
        speech.Update();
        Assert.Equal("好不好？那就走，现在就走，一起走", Decode(speech.Tokens.ToList()));
        Assert.False(speech.SegmentEnded);
        speech.EndsSoonFrom = 1;
        speech.EndsSoonFrom = int.MaxValue;
        speech.Update();
        Assert.False(speech.SegmentEnded);
        speech.Complete();
        speech.Update();
        Assert.Equal("好不好？那就走，现在就走，一起走。", Decode(speech.Tokens.ToList()));
        Assert.True(speech.SegmentEnded);
    }

    /// <summary>Marks that lead nowhere cost no more than other text: a long one is cleaned in one pass.</summary>
    [Fact]
    public void ALongTextFullOfMarksIsSpoken()
    {
        string line = "一(二[三*四<五#六`七（八【九，";
        string text = string.Concat(Enumerable.Repeat(line, 20000));
        string spoken = SophonSpeechText.Speakable(text, final: true);
        Assert.StartsWith("一二三四五六七八九，", spoken, StringComparison.Ordinal);
        Assert.InRange(spoken.Length, 20000 * 9, 20000 * 10);
    }

    [Fact]
    public void ACutLeavesNoEmptySegment()
    {
        string text = string.Concat(Enumerable.Repeat(Sentence, 12));
        Assert.Equal(new[] { text }, Segments(text));
        Assert.Equal(new[] { text }, Segments(text + "\n\n"));
        Assert.Empty(Segments(""));
        Assert.Empty(Segments(" \n** **"));
    }

    [Fact]
    public void HowTheTextComesChangesNothing()
    {
        string[] bits = { Sentence, "你好，", "The rest. ", "hello world, ", "early clearly ", "[laughter]", "<strong>很好</strong>", "3.5 ", "\n", "```\ncode\n```\n", "天地玄黄宇宙洪荒", "(aside) " };
        var rng = new Random(9);
        for (int i = 0; i < 60; i++)
        {
            string text = string.Concat(Enumerable.Range(0, rng.Next(1, 60)).Select(_ => bits[rng.Next(bits.Length)]));
            string[] whole = Segments(text);
            Assert.Equal(whole, Segments(text, () => rng.Next(1, 9)));
            Assert.Equal(whole, Segments(text, () => 1));
        }
    }

    [Fact]
    public void APassageEndsItsSegment()
    {
        var speech = new SophonSpeechText(Encode, Decode);
        speech.Append("我查一下");
        speech.Update();
        // The last token waits for what follows it.
        Assert.Equal("我查一", Decode(speech.Tokens.ToList()));
        Assert.False(speech.SegmentEnded);
        speech.EndPassage();
        speech.Update();
        Assert.Equal("我查一下", Decode(speech.Tokens.ToList()));
        Assert.True(speech.SegmentEnded);
        Assert.False(speech.Finished);
        speech.Append("  晴天。");
        speech.NextSegment();
        Assert.Equal("晴天", Decode(speech.Tokens.ToList()));
        speech.Complete();
        speech.Update();
        Assert.Equal("晴天。", Decode(speech.Tokens.ToList()));
        Assert.True(speech.Finished);
    }

    /// <summary>The talker gets numbers in words, each once it is known to be whole. Waiting for that is no reason to end the words before it, and text that is
    /// taken back behind it takes nothing of it away.</summary>
    [Fact]
    public void NumbersComeInWords()
    {
        var speech = new SophonSpeechText(Encode, Decode);
        speech.Append("一共是15");
        speech.Update();
        Assert.Equal("一共", Decode(speech.Tokens.ToList()));
        speech.EndBeforeWait();
        Assert.False(speech.SegmentEnded);
        speech.Append(",6");
        speech.Append("96元。");
        speech.Append("不对");
        speech.Update();
        Assert.Equal("一共是一万五千六百九十六元。不", Decode(speech.Tokens.ToList()));

        speech = new SophonSpeechText(Encode, Decode);
        speech.Append("一共是15");
        speech.Append("，不对");
        speech.Retract("，不对");
        speech.Append("个。");
        speech.Complete();
        speech.Update();
        Assert.Equal("一共是十五个。", Decode(speech.Tokens.ToList()));
        Assert.Equal(new[] { "It costs one thousand two hundred thirty-four now." }, Segments("It costs 1,234 now.", () => 1));
    }

    /// <summary>The voice has nothing left to say while something is written that it does not: the words before that are said to their end, and the text goes on
    /// behind it.</summary>
    [Theory]
    [InlineData("Apples ($1.20 each", ") and pears ($1.50 each).", "Apples", "and pears .")]
    [InlineData("因为它太累了（two", "-tired）。", "因为它太累了", "")]
    [InlineData("价格如下：\n| 苹果 |", " 1.20 |\n就这些。", "价格如下：", "就这些。")]
    [InlineData("Look:\n```sh\nls", " -l\n```\nThat is all.", "Look:", "That is all.")]
    [InlineData("他们（the one in the red coat", " whom you met there last week) came", "他们", "the one in the red coat whom you met there last week) came")]
    public void WordsAreSaidToTheirEndBeforeAnAside(string first, string second, string before, string after)
    {
        var speech = new SophonSpeechText(Encode, Decode);
        speech.EndBeforeWait();
        Assert.False(speech.SegmentEnded);
        speech.Append(first);
        speech.Update();
        Assert.False(speech.SegmentEnded);
        speech.EndBeforeWait();
        Assert.True(speech.SegmentEnded);
        Assert.Equal(before, Decode(speech.Tokens.ToList()));

        speech.Append(second);
        speech.Complete();
        speech.Update();
        Assert.Equal(before, Decode(speech.Tokens.ToList()));
        speech.NextSegment();
        Assert.Equal(after, Decode(speech.Tokens.ToList()));
        Assert.True(speech.Finished);
    }

    /// <summary>A voice that is behind does not catch up with a number that is being written, either. What the number is a part of waits with it.</summary>
    [Theory]
    [InlineData("So the answer is 3", "91.", "So the answer is", "three hundred ninety-one.")]
    [InlineData("一共是15", "个。", "一共是", "十五个。")]
    [InlineData("Seats: 12", " of them.", "Seats:", "twelve of them.")]
    [InlineData("It is <strong>15", "</strong> then.", "It is", "<strong>fifteen</strong> then.")]
    [InlineData("It runs on GPT-4", " now.", null, "It runs on GPT-four now.")]
    [InlineData("这是第3", "次。", null, "这是第三次。")]
    public void WordsAreSaidToTheirEndBeforeANumber(string first, string second, string before, string after)
    {
        var speech = new SophonSpeechText(Encode, Decode);
        speech.Append(first);
        speech.Update();
        speech.EndBeforeWait(SophonSpeechText.Wait.ForAside);
        Assert.False(speech.SegmentEnded);
        speech.EndBeforeWait(SophonSpeechText.Wait.ForNumber);
        Assert.Equal(before != null, speech.SegmentEnded);
        if (before != null)
        {
            Assert.Equal(before, Decode(speech.Tokens.ToList()));
            speech.NextSegment();
        }
        speech.Append(second);
        speech.Complete();
        speech.Update();
        Assert.Equal(after, Decode(speech.Tokens.ToList()));
        Assert.True(speech.Finished);
    }

    /// <summary>... nor with a word that comes too late: it ends behind a whole one, unless it has read into the last. Where the writer holds the next one back, the last is whole.</summary>
    [Theory]
    [InlineData("I will look", 0, "I will", "look at it.")]
    [InlineData("I will look ", 11, "I will look", "at it.")]
    [InlineData("I will look", 7, "I will ", "look at it.")]
    [InlineData("I will look", 8, null, null)]
    [InlineData("Look", 0, null, null)]
    [InlineData("I will look,", 3, "I will look,", "at it.")]
    [InlineData("It's Tom's", 0, "It's", "Tom's at it.")]
    [InlineData("我来看", 2, "我来看", "at it.")]
    [InlineData("좋은 날", 0, "좋은", "날 at it.")]
    public void SlowWordsAreSaidToTheirEnd(string text, int read, string before, string after)
    {
        foreach (SophonSpeechText.Wait wait in new[] { SophonSpeechText.Wait.ForWords, SophonSpeechText.Wait.ForWriter })
        {
            var speech = new SophonSpeechText(Encode, Decode);
            speech.Append(text);
            speech.Update();
            speech.EndBeforeWait(SophonSpeechText.Wait.ForNumber, read);
            Assert.False(speech.SegmentEnded);
            speech.EndBeforeWait(wait, read);
            bool held = wait == SophonSpeechText.Wait.ForWriter;
            Assert.Equal(held || before != null, speech.SegmentEnded);
            if (!speech.SegmentEnded) continue;
            Assert.Equal(held ? text.TrimEnd() : before, Decode(speech.Tokens.ToList()));
            speech.Append(" at it.");
            speech.Complete();
            speech.NextSegment();
            Assert.Equal(held ? "at it." : after, Decode(speech.Tokens.ToList()));
            Assert.True(speech.Finished);
        }
    }

    /// <summary>... whatever its last token is, and nothing of the text is lost there: a mark between two letters is a part of a word, as is a character that takes several tokens,
    /// and a Japanese word begins where hiragana end.</summary>
    [Theory]
    [InlineData("They are at openai.com for it", "They| are| at| openai.com| for| it")]
    [InlineData("In a T-shirt at 5 p.m. it's so", "In| a| T-shirt| at| five| p.m.| it's| so")]
    [InlineData("J. Smith of the U.S. army", "J.| Smith| of| the| U.S.| army")]
    [InlineData("Use .NET or the .env file, AC/DC", "Use| .NET| or| the| .env| file,| AC/DC")]
    [InlineData("어제는 회의가 안 됐습니다", "어제는| 회의가| 안| 됐습니다")]
    [InlineData("昨日の夜は家でお茶を飲みましたよ。AIは", "昨日の|夜は|家で|お茶を|飲みましたよ。|AIは")]
    [InlineData("我用OpenAI写，好", "我|用|OpenAI|写|，|好")]
    [InlineData("It is <strong>so good</strong> then", "It| is| <strong>so good</strong>| then")]
    public void SlowWordsAreWhole(string text, string pauses)
    {
        // The bytes of a syllable of Korean are tokens of their own, as in the talker's vocabulary where it has none for it.
        List<int> Bytes(string of) => Encoding.UTF8.GetBytes(of).Select(b => (int)b).ToList();
        string Of(List<int> tokens) => Encoding.UTF8.GetString(tokens.Select(t => (byte)t).ToArray());
        foreach ((Func<string, List<int>> encode, Func<List<int>, string> decode) in new (Func<string, List<int>>, Func<List<int>, string>)[] { (Encode, Decode), (Bytes, Of) })
        {
            string[] words = pauses.Split('|');
            for (int length = 1; length <= text.Length; length++)
            {
                var speech = new SophonSpeechText(encode, decode, language: text.Contains('は') ? "ja" : null);
                speech.Append(text[..length]);
                speech.Update();
                if (speech.Tokens.Count == 0) continue;
                speech.EndBeforeWait(SophonSpeechText.Wait.ForWords);
                string said = speech.SegmentEnded ? decode(speech.Tokens.ToList()) : "";
                // (A point behind a word is taken for a sentence's while nothing has followed it: "They are at openai.")
                if (said.Length > 0 && !(said.EndsWith('.') && text[length..].StartsWith("com"))) Assert.Contains(said, Enumerable.Range(1, words.Length).Select(n => string.Concat(words.Take(n)).TrimEnd()));
                speech.Append(text[length..]);
                speech.Complete();
                speech.Update();
                if (said.Length > 0) speech.NextSegment();
                Assert.True(speech.Finished);
                // (A comma behind the pause is not said.)
                string Letters(string of) => of.Replace(" ", "").Replace(",", "").Replace("，", "");
                Assert.Equal(Letters(pauses.Replace("|", "")), Letters(said + decode(speech.Tokens.ToList())));
            }
        }
    }

    /// <summary>... nor is it lost where nothing was said before it.</summary>
    [Theory]
    [InlineData(".NET 10 is out.", ".NET ten is out.")]
    [InlineData("’Tis so.", "’Tis so.")]
    public void AMarkAtTheBeginningStays(string text, string said)
    {
        Assert.Equal(new[] { said }, Segments(text));
        Assert.Equal(new[] { said }, Segments(text, () => 1, SophonSegments.V2, soon: true));
    }

    /// <summary>The language of a segment goes by what those before it said, where the text goes on: one that ended by itself, or with its passage, tells nothing of the next.</summary>
    [Fact]
    public void ASegmentKnowsWhatWasSaidBeforeItInTheSameText()
    {
        var speech = new SophonSpeechText(Encode, Decode, SophonSegments.V2) { EndsSoonFrom = 1 };
        speech.Append("这个助手真的很好用，OpenAI的文档也");
        speech.Update();
        Assert.Equal("", speech.Before);
        speech.NextSegment();
        Assert.Equal("这个助手真的很好用，", speech.Before);
        speech.EndBeforeWait(SophonSpeechText.Wait.ForWords);
        speech.NextSegment();
        Assert.Equal("这个助手真的很好用，OpenAI的文档也", speech.Before);
        speech.Append("清楚。");
        speech.EndPassage();
        speech.Update();
        Assert.Equal("这个助手真的很好用，OpenAI的文档也", speech.Before);
        speech.Append("Next");
        speech.NextSegment();
        Assert.Equal(("", "Nex"), (speech.Before, Decode(speech.Tokens.ToList())));
        // (Nothing is left of this one when it ends.)
        speech.EndBeforeWait(SophonSpeechText.Wait.ForWriter);
        speech.EndPassage();
        speech.Append("And so.");
        speech.NextSegment();
        Assert.Equal(("", "And so"), (speech.Before, Decode(speech.Tokens.ToList())));
    }

    /// <summary>... which a voice that keeps up does not do for text that is only slow.</summary>
    [Theory]
    [InlineData("I will look")]
    [InlineData("**重点")]
    [InlineData("数学：f(x)")]
    [InlineData("One.\nTwo")]
    public void SlowTextIsNotCut(string text)
    {
        var speech = new SophonSpeechText(Encode, Decode);
        speech.Append(text);
        speech.Update();
        Assert.NotEmpty(speech.Tokens);
        speech.EndBeforeWait();
        Assert.False(speech.SegmentEnded);
    }

    /// <summary>Between two segments: what is kept behind the last one is still to be said, and what comes instead of its words begins anew.</summary>
    [Fact]
    public void TextIsTakenBackBehindASegment()
    {
        foreach (bool begun in new[] { false, true })
        {
            var speech = new SophonSpeechText(Encode, Decode);
            speech.Append("苹果很多（三个");
            speech.Update();
            speech.EndBeforeWait();
            speech.Append("）和梨。我查");
            speech.Retract("我查");
            if (begun) speech.NextSegment();
            speech.Complete();
            if (!begun) speech.NextSegment();
            else speech.Update();
            Assert.Equal("和梨。", Decode(speech.Tokens.ToList()));
            Assert.True(speech.Finished);

            speech = new SophonSpeechText(Encode, Decode);
            speech.Append("苹果很多（三个");
            speech.Update();
            speech.EndBeforeWait();
            speech.Retract("很多（三个");
            if (begun) speech.NextSegment();
            speech.Append("也有梨。");
            speech.Complete();
            if (!begun) speech.NextSegment();
            else speech.Update();
            Assert.Equal("也有梨。", Decode(speech.Tokens.ToList()));
            Assert.True(speech.Finished);
        }
    }

    [Fact]
    public void TextTakenBackIsNotSpoken()
    {
        var speech = new SophonSpeechText(Encode, Decode);
        speech.Append("好的。");
        speech.Append("我想想");
        speech.Retract("我想想");
        speech.Append("晴天。");
        speech.Complete();
        speech.Update();
        Assert.Equal("好的。晴天。", Decode(speech.Tokens.ToList()));

        // What the talker already took stands; the rest of the passage goes, and what follows is a segment of its own.
        speech = new SophonSpeechText(Encode, Decode);
        speech.Append("我想一想再说");
        speech.Update();
        Assert.Equal(5, speech.Tokens.Count);
        speech.Retract("我想一想再说");
        Assert.True(speech.SegmentEnded);
        Assert.Equal(5, speech.Tokens.Count);
        speech.Append("晴天。");
        speech.Complete();
        speech.NextSegment();
        Assert.Equal("晴天。", Decode(speech.Tokens.ToList()));
    }

    /// <summary>The segments a text is spoken in, given out whole, or in pieces of the lengths <paramref name="piece"/> says while
    /// the talker takes what is ready.</summary>
    private static string[] Segments(string text, Func<int> piece = null, SophonSegments segments = null, bool soon = false)
    {
        var speech = new SophonSpeechText(Encode, Decode, segments);
        var cut = new List<string>();
        void Take()
        {
            for (Update(); speech.SegmentEnded && speech.Tokens.Count > 0; Update())
            {
                cut.Add(Decode(speech.Tokens.ToList()));
                speech.NextSegment();
            }
        }
        void Update()
        {
            if (soon) speech.EndsSoonFrom = 1;
            speech.Update();
        }
        for (int at = 0; at < text.Length;)
        {
            int take = Math.Min(text.Length - at, piece?.Invoke() ?? text.Length);
            speech.Append(text[at..(at += take)]);
            int had = speech.Tokens.Count;
            string before = Decode(speech.Tokens.ToList());
            Take();
            if (speech.Tokens.Count >= had && !speech.SegmentEnded && cut.Count == 0) Assert.StartsWith(before, Decode(speech.Tokens.ToList()), StringComparison.Ordinal);
        }
        speech.Complete();
        Take();
        Assert.True(speech.Finished);
        return cut.ToArray();
    }

    /// <summary>The project's prompts are for a conversation whose language is known. Under the English one the model answers each user in
    /// their own, so that is the one where nobody named a language; the English words on functions are not, which make it answer in English.</summary>
    [Fact]
    public void AConversationIsPromptedInItsLanguage()
    {
        Assert.StartsWith("你是智子", SophonPrompts.System("zh"), StringComparison.Ordinal);
        Assert.StartsWith("你可以调用", SophonPrompts.Tools("zh"), StringComparison.Ordinal);
        foreach (string language in new[] { "en", "de" })
        {
            Assert.StartsWith("You are Sophon", SophonPrompts.System(language), StringComparison.Ordinal);
            Assert.StartsWith("You can call", SophonPrompts.Tools(language), StringComparison.Ordinal);
        }
        Assert.Equal(SophonPrompts.System("en"), SophonPrompts.System(null));
        Assert.Null(SophonPrompts.Tools(null));
        // A change of language is stated in words that name it, and only for one that a text tells for certain.
        Assert.Equal(new[] { "（用户现在说的是中文。）", "(The user is speaking English now.)", "(The user is speaking Japanese now.)", "(The user is speaking Korean now.)", null, null },
            new[] { "zh", "en", "ja", "ko", "fr", null }.Select(language => SophonPrompts.LanguageChange(language, instructed: false)));
        // Under a client's instructions it is an order that leaves room for a wish.
        Assert.Equal(new[] { "（用户现在说的是中文。除非他们要求用别的语言，否则用中文回答。）", "(The user is speaking English now. Unless they have asked for another language, answer in English.)",
                "(The user is speaking Korean now. Unless they have asked for another language, answer in Korean.)", null },
            new[] { "zh", "en", "ko", "fr" }.Select(language => SophonPrompts.LanguageChange(language, instructed: true)));
        Assert.Null(SophonCodes.LanguageCode(null));
        Assert.Equal(("zh", "zh", "en"), (SophonCodes.LanguageCode("zh-CN"), SophonCodes.LanguageCode("Chinese"), SophonCodes.LanguageCode("en-US")));
    }

    // ================================================================ a tokenizer: characters, and a few longer pieces

    private static readonly string[] s_pieces = { "hello", " world", " the", "word", " word", "cl", "early", "clear", "ly", " ea", "今天", "天气", "```" };

    private static List<int> Encode(string text)
    {
        var ids = new List<int>();
        for (int at = 0; at < text.Length;)
        {
            int best = -1;
            for (int p = 0; p < s_pieces.Length; p++)
                if (string.CompareOrdinal(text, at, s_pieces[p], 0, s_pieces[p].Length) == 0 && (best < 0 || s_pieces[p].Length > s_pieces[best].Length)) best = p;
            ids.Add(best >= 0 ? 0x10000 + best : text[at]);
            at += best >= 0 ? s_pieces[best].Length : 1;
        }
        return ids;
    }

    private static string Decode(List<int> ids) => string.Concat(ids.Select(id => id >= 0x10000 ? s_pieces[id - 0x10000] : ((char)id).ToString()));
}
