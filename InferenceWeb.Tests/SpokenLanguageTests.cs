// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Text;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server;

namespace InferenceWeb.Tests;

/// <summary>
/// The language a user speaks: what a text tells of it, how much of a reply it takes to tell it, the request that finds it out on the
/// engine with a toy model that hears, and the note that a conversation gets when it has changed.
/// </summary>
public sealed class SpokenLanguageTests(SophonSyntheticCompanion files) : IClassFixture<SophonSyntheticCompanion>
{
    [Theory]
    [InlineData("一年有几个季节？", "zh")]
    [InlineData("用Python写一个程序。", "zh")]
    [InlineData("日本で一番高い山は富士山です。", "ja")]
    [InlineData("내일 부산 가는 기차표를 알아봐 주세요.", "ko")]
    [InlineData("What does 你好 mean?", "en")]
    [InlineData("Tell me a joke.", "en")]
    [InlineData("I'm a bit tired.", "en")]
    [InlineData("I agree.", "en")]
    [InlineData("i gatti", null)]
    [InlineData("Hallo, wie ist das Wetter heute? Kannst du mir helfen?", null)]
    [InlineData("Raconte-moi une blague. Quelle est la plus haute montagne de France ?", null)]
    [InlineData("Jaja, eres muy gracioso. ¿Has visto el río más largo de España?", null)]
    [InlineData("Certo, qui c’è una barzelletta. Sei davvero divertente.", null)]
    [InlineData("Olá, como está o tempo hoje? Você sabe cozinhar?", null)]
    [InlineData("New Recording 12.m4a", null)]
    [InlineData("12:30", null)]
    [InlineData(" ", null)]
    [InlineData(null, null)]
    public void ATextNamesItsLanguageOnlyWhereThatIsCertain(string text, string language) => Assert.Equal(language, SpokenLanguage.Of(text));

    /// <summary>Tokens spelled out; the empty one ends a reply.</summary>
    private sealed class Pieces(params string[] pieces) : ITokenizer
    {
        public string[] Vocab => pieces;
        public int VocabSize => pieces.Length;
        public int BosTokenId => -1;
        public int[] EosTokenIds => Array.Empty<int>();
        public bool IsEos(int id) => pieces[id].Length == 0;
        public int LookupToken(string token) => -1;
        public List<int> Encode(string text, bool addSpecial = true) => throw new NotSupportedException();
        public string Decode(List<int> tokens) => string.Concat(tokens.Select(id => pieces[id]));
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.AddRange(Encoding.UTF8.GetBytes(pieces[token]));
    }

    [Theory]
    [InlineData("一年|有四个|季节", "zh", 2)]
    [InlineData("你好|，|我是", "zh", 3)]
    [InlineData("明日|の|天気", "ja", 2)]        // what it begins with may be Chinese too
    [InlineData("もちろん|です", "ja", 1)]
    [InlineData("안녕|하세요", "ko", 1)]
    [InlineData("Sure|,| here", "en", 2)]       // a word is over when another begins
    [InlineData("I|'m| glad", "en", 2)]
    [InlineData("It|alia", null, 3)]            // (the end)
    [InlineData("[|laugh|ter|]| Thank| you", "en", 6)]
    [InlineData("<|strong|>|OK|</|strong|>|，|好的|，没问题", "zh", 10)]   // a tag's words are none of the reply's
    [InlineData("Ich| kann| dir| dabei| helfen", null, 4)]
    [InlineData("Bien| sûr| !", null, 4)]
    [InlineData("好", "zh", 2)]
    [InlineData("", null, 1)]
    public void AReplyIsReadUntilItTellsItsLanguage(string reply, string language, int tokens)
    {
        var tokenizer = new Pieces([.. reply.Split('|', StringSplitOptions.RemoveEmptyEntries), ""]);
        using var driver = new SpokenLanguageDriver(tokenizer);
        int taken = 0;
        while (driver.NextNeedsLogits)
        {
            Assert.False(driver.NextNeedsHidden);
            Assert.Null(driver.Language);
            int token = taken++;
            DriverSlot slot = driver.Next(new float[1], null, () => token);
            Assert.Equal(driver.NextNeedsLogits ? DriverSlot.Text(token) : DriverSlot.Stop(), slot);
        }
        Assert.Equal((language, tokens), (driver.Language, taken));
        Assert.Equal(DriverSlot.Stop(), driver.Next(null, null, () => throw new InvalidOperationException("over")));
    }

    // ================================================================ on the engine

    /// <summary>Tokens that all say the same words, and the prompts they were asked for.</summary>
    private sealed class Saying(ITokenizer inner, string words) : ITokenizer
    {
        public List<string> Asked { get; } = new();
        public string[] Vocab => inner.Vocab;
        public int VocabSize => inner.VocabSize;
        public int BosTokenId => inner.BosTokenId;
        public int[] EosTokenIds => inner.EosTokenIds;
        public bool IsEos(int id) => false;
        public int LookupToken(string token) => inner.LookupToken(token);
        public string Decode(List<int> tokens) => inner.Decode(tokens);
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.AddRange(Encoding.UTF8.GetBytes(words));

        public List<int> Encode(string text, bool addSpecial = true)
        {
            lock (Asked) Asked.Add(text);
            return inner.Encode(text, addSpecial);
        }
    }

    /// <summary>The toy thinker with its ear, which says that whatever it hears.</summary>
    private sealed class Listener : Qwen3Model
    {
        public Listener(string path, string words) : base(path, BackendType.Cpu)
        {
            Tokenizer = new Saying(Tokenizer, words);
            Config.ChatTemplate = "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}"
                + "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";
        }
    }

    /// <summary>The model is asked for the reply to the clip alone, under its own prompt.</summary>
    [Theory]
    [InlineData("sure ", "en")]
    [InlineData("好的，没问题", "zh")]
    [InlineData("über ", null)]
    [InlineData("…", null)]
    public async Task ASpokenTurnsLanguageIsTheOneItWouldBeAnsweredIn(string words, string language)
    {
        Listener model = null;
        using var service = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => model = new Listener(path, words));
        service.LoadModel(files.Thinker, files.Ear, "cpu");
        string[] clips = Enumerable.Range(1, 3).Select(seed => Clip(0.6 + 0.3 * seed, seed)).ToArray();
        try
        {
            var asked = ((Saying)model.Tokenizer).Asked;
            asked.Clear();
            Assert.Equal(new[] { language, language, language }, await Task.WhenAll(clips.Select(clip => service.LanguageOfSpeechAsync(clip, CancellationToken.None))));
            string prompt = service.SpeechOutputModel.SpokenReplySystemPrompt(null);
            Assert.StartsWith("You are Sophon", prompt, StringComparison.Ordinal);
            // (And its prompt alone, to see where what conversations share ends.)
            Assert.Equal($"<|im_start|>system\n{prompt}<|im_end|>\n<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n", Assert.Single(asked.Distinct(), text => text.Contains("<|audio|>")));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => service.LanguageOfSpeechAsync(clips[0], new CancellationToken(true)));
            await Assert.ThrowsAnyAsync<Exception>(() => service.LanguageOfSpeechAsync(clips[0] + ".gone", CancellationToken.None));
        }
        finally { foreach (string clip in clips) File.Delete(clip); }
    }

    /// <summary>It starts from the state of the model's own prompt, which conversations have too, and leaves no other.</summary>
    [Fact]
    public async Task AskingForASpokenTurnsLanguageStartsFromTheModelsOwnPrompt()
    {
        Listener model = null;
        var log = new Lines();
        using var service = new ModelService(log, (path, _, _, _) => model = new Listener(path, "sure "));
        service.LoadModel(files.Thinker, files.Ear, "cpu");
        int own = model.Tokenizer.Encode($"<|im_start|>system\n{service.SpeechOutputModel.SpokenReplySystemPrompt(null)}<|im_end|>", false).Count;
        string[] clips = { Clip(0.9, 1), Clip(1.4, 2) };
        try
        {
            foreach (string clip in new[] { clips[0], clips[0], clips[1] }) Assert.Equal("en", await service.LanguageOfSpeechAsync(clip, CancellationToken.None));
            Assert.Equal(new[] { 0, own, own }, log.Of("speech.language promptTokens=").Select(line => int.Parse(line.Split("reusedTokens=")[1].Split(' ')[0])));
        }
        finally { foreach (string clip in clips) File.Delete(clip); }
    }

    private static string Clip(double seconds, int seed)
    {
        string path = Path.Combine(Path.GetTempPath(), $"ts-spoken-language-{Guid.NewGuid():N}.wav");
        WavWriter.Write(path, new[] { SophonSyntheticCompanion.Clip(seconds, seed) }, 16000);
        return path;
    }

    // ================================================================ the note

    /// <summary>A speaker with a note for Chinese and English.</summary>
    private sealed class Speaker : ISpeechOutputModel
    {
        public string LanguageChangeNote(string language) => language is "zh" or "en" ? $"(now {language})" : null;
        public bool HasSpeechOutput => true;
        public string SpeechOutputUnavailableReason => null;
        public IReadOnlyList<string> SpeechVoices => Array.Empty<string>();
        public int SpeechSampleRate => 24000;
        public bool IsSpeechVoice(string voice) => false;
        public List<int> SpeechSynthesisPrompt(string text, string language, string voice) => new();
        public string SpeechReplyInstruction(SpeechReplyOptions options) => "";
        public int SpeechOpeningToken(SpeechReplyMode mode) => -1;
        public SpeechReplyDriver CreateSpeechDriver(IReadOnlyList<int> promptTokens, SpeechReplyOptions options) => throw new NotSupportedException();
    }

    private static ChatMessage User(string words, string clip = null) => new() { Role = "user", Content = words, AudioPaths = clip == null ? null : new() { clip } };

    private static ChatMessage Assistant(string words) => new() { Role = "assistant", Content = words };

    private static Task<List<ChatMessage>> Noted(List<ChatMessage> history, string spoken, List<string> asked, string lastReply = null, ILogger log = null)
        => ChatGenerationPipeline.WithLanguageNoteAsync(history, lastReply, new Speaker(), (clip, _) =>
        {
            asked.Add(clip);
            return spoken == "?" ? Task.FromException<string>(new IOException("the clip is gone")) : Task.FromResult(spoken);
        }, log ?? NullLogger.Instance, CancellationToken.None);

    [Theory]
    [InlineData("四个。", "", "en", "(now en)")]
    [InlineData("Four of them.", "", "zh", "(now zh)")]
    [InlineData("Four of them.", "New Recording 12.m4a", "zh", "New Recording 12.m4a\n(now zh)")]   // a page's name for the clip
    [InlineData("Quatre.", "", "en", "(now en)")]                                                  // nothing tells it was not
    [InlineData("Four of them.", "", "en", null)]
    [InlineData("四个。", "", "zh", null)]
    [InlineData("四个。", "", null, null)]
    [InlineData("四个。", "", "ar", null)]
    public async Task ASpokenTurnInANewLanguageSaysSo(string lastReply, string words, string spoken, string noted)
    {
        var asked = new List<string>();
        var history = new List<ChatMessage> { User("How many?"), Assistant("One."), Assistant(lastReply), User(words, "a.wav") };
        List<ChatMessage> result = await Noted(history, spoken, asked);
        Assert.Equal("a.wav", Assert.Single(asked));
        Assert.Equal(words, history[^1].Content);
        if (noted == null)
        {
            Assert.Null(result);
            return;
        }
        Assert.Equal(noted, result[^1].Content);
        Assert.Equal("a.wav", Assert.Single(result[^1].AudioPaths));
        Assert.Equal(history.SkipLast(1), result.SkipLast(1));
    }

    /// <summary>Typed words the model follows better, and a page of English under a Chinese question would tell the wrong language.</summary>
    [Fact]
    public async Task WhatIsTypedNeedsNoNote()
    {
        var asked = new List<string>();
        foreach (ChatMessage turn in new[] { User("And in English?"), User("What is said here?", "a.wav"), User("这里说的是什么？", "a.wav") })
            Assert.Null(await Noted(new() { User("几个？"), Assistant("四个。"), turn }, "en", asked));
        // Nor does a first turn, or one after nothing but a call.
        Assert.Null(await Noted(new() { User("", "a.wav") }, "en", asked));
        Assert.Null(await Noted(new() { User("几个？"), Assistant(""), User("", "a.wav") }, "en", asked));
        Assert.Null(await Noted(new() { Assistant("四个。") }, "en", asked));
        Assert.Empty(asked);
    }

    [Fact]
    public async Task ALiveConversationSaysWhatItsLastReplySaid()
    {
        var asked = new List<string>();
        // The model is given its replies' sound, and a function's result comes after the turn.
        var history = new List<ChatMessage>
        {
            User("", "a.wav"), new() { Role = "assistant", Content = "", AudioPaths = new() { "b.wav" } }, User("", "c.wav"), Assistant("Let me see."),
            new() { Role = "tool", Content = "晴" },
        };
        List<ChatMessage> result = await Noted(history, "en", asked, lastReply: "四个。");
        Assert.Equal("c.wav", Assert.Single(asked));
        Assert.Equal(new[] { "", "", "(now en)", "Let me see.", "晴" }, result.Select(message => message.Content));
    }

    [Fact]
    public async Task ALanguageThatCannotBeFoundOutLeavesTheTurnAsItIs()
    {
        var asked = new List<string>();
        var log = new Lines();
        Assert.Null(await Noted(new() { User("几个？"), Assistant("四个。"), User("", "a.wav") }, "?", asked, log: log));
        Assert.Contains("could not be found out", Assert.Single(log.Of("speech.language")), StringComparison.Ordinal);
    }

    private sealed class Lines : ILogger<ModelService>
    {
        private readonly List<string> _lines = new();
        public string[] Of(string opening) { lock (_lines) return _lines.Where(line => line.StartsWith(opening, StringComparison.Ordinal)).ToArray(); }
        public IDisposable BeginScope<TState>(TState state) where TState : notnull => null;
        public bool IsEnabled(LogLevel logLevel) => true;
        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception exception, Func<TState, Exception, string> formatter)
        {
            lock (_lines) _lines.Add(formatter(state, exception));
        }
    }
}
