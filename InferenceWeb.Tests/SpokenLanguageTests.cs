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
    [InlineData("I gatti dormono sul divano.", null)]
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
    [InlineData("I| think| so", "en", 3)]       // (or an Italian article)
    [InlineData("I| color|i| dell|'|ar", null, 5)]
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
    private class Listener : Qwen3Model
    {
        public Listener(string path, string words) : base(path, BackendType.Cpu)
        {
            Tokenizer = new Saying(Tokenizer, words);
            Config.ChatTemplate = "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}"
                + "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";
        }
    }

    private sealed class WritingListener(string path, string words) : Listener(path, words), ISpeechTranscribingModel
    {
        public bool WritesDownSpeech => true;
        public (string System, string Text) TranscriptionPrompt(string language) => (language == null ? "Write down." : $"Write down in {language}.", "");
        public IReadOnlyList<string> LanguagesToName => Array.Empty<string>();
    }

    /// <summary>A model that writes down what it hears is asked for that: an answer may be a number.</summary>
    [Fact]
    public async Task ASpokenTurnsLanguageIsTheOneOfItsWords()
    {
        Listener model = null;
        using var service = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => model = new WritingListener(path, "三百二十七"));
        service.LoadModel(files.Thinker, files.Ear, "cpu");
        string clip = Clip(1.1, 4);
        try
        {
            var asked = ((Saying)model.Tokenizer).Asked;
            asked.Clear();
            Assert.Equal("zh", await service.LanguageOfSpeechAsync(clip, CancellationToken.None));
            Assert.Equal("<|im_start|>system\nWrite down.<|im_end|>\n<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n",
                Assert.Single(asked.Distinct(), text => text.Contains("<|audio|>")));
        }
        finally { File.Delete(clip); }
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
        public string Prompt { get; init; }
        public string SpokenReplySystemPrompt(string language) => Prompt;
        public string LanguageChangeNote(string language, bool instructed) => language is "zh" or "en" ? $"(the {language}{(instructed ? ", please" : "")})" : null;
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

    private static async Task<List<ChatMessage>> Noted(List<ChatMessage> history, string spoken, List<string> asked, string lastReply = null)
        => await ChatGenerationPipeline.LanguageNoteAsync(history, lastReply, null, new Speaker(), (clip, _) =>
        {
            asked.Add(clip);
            return Task.FromResult(spoken);
        }, NullLogger.Instance, CancellationToken.None) is { } note ? ChatGenerationPipeline.WithNote(history, history.FindLastIndex(m => m.Role == "user"), note) : null;

    /// <summary>Under a client's instructions the note is an order, and the first turn may need one too: they are what the model would go on in the language of.</summary>
    [Theory]
    [InlineData("Answer in one short sentence, and be kind.", null, "zh", "(the zh, please)")]
    [InlineData("Answer in one short sentence, and be kind.", null, "en", null)]
    [InlineData("请简短回答。", null, "en", "(the en, please)")]
    [InlineData("Answer in one short sentence, and be kind.", "四个。", "en", "(the en, please)")]
    [InlineData("Answer in one short sentence, and be kind.", "四个。", "zh", null)]
    [InlineData(null, null, "zh", null)]                                   // nothing has a language yet
    public async Task UnderInstructionsTheNoteIsAnOrder(string instructions, string lastReply, string spoken, string noted)
    {
        var history = new List<ChatMessage>();
        if (instructions != null) history.Add(new ChatMessage { Role = "system", Content = instructions });
        if (lastReply != null) history.AddRange([User("How many?"), Assistant(lastReply)]);
        history.Add(User("", "a.wav"));
        List<ChatMessage> result = await Noted(history, spoken, new List<string>());
        Assert.Equal(noted, result?[^1].Content);
    }

    [Theory]
    [InlineData("四个。", "", "en", "(the en)")]
    [InlineData("Four of them.", "", "zh", "(the zh)")]
    [InlineData("Four of them.", "New Recording 12.m4a", "zh", "New Recording 12.m4a\n(the zh)")]   // a page's name for the clip
    [InlineData("Quatre.", "", "en", "(the en)")]                                                  // nothing tells it was not
    [InlineData("Quatre.", "", "zh", "(the zh)")]
    [InlineData("Four of them.", "", "en", null)]
    [InlineData("四个。", "", "zh", null)]
    [InlineData("四个。", "", null, null)]
    [InlineData("四个。", "", "ar", null)]
    public async Task ASpokenTurnInANewLanguageSaysSo(string lastReply, string words, string spoken, string noted)
    {
        var asked = new List<string>();
        var history = new List<ChatMessage> { User("How many?"), Assistant("Un."), Assistant(lastReply), User(words, "a.wav") };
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

    /// <summary>A short reply seldom tells its language, but one before it did.</summary>
    [Fact]
    public async Task TheNewestReplyThatTellsItsLanguageCounts()
    {
        var asked = new List<string>();
        ChatMessage en = Assistant("You have four of them."), zh = Assistant("四个。"), spoken = User("", "a.wav");
        Assert.Null(await Noted(new() { spoken, zh, spoken, en, spoken, Assistant("Paris."), spoken, Assistant(""), spoken }, "en", asked));
        Assert.Equal("(the en)", (await Noted(new() { spoken, en, spoken, zh, spoken, Assistant("2027."), spoken }, "en", asked))[^1].Content);
        // One after the turn is none of the last.
        Assert.Equal("(the zh)", (await Noted(new() { spoken, en, spoken, zh }, "zh", asked))[2].Content);

        Assert.Equal("四个。", SpokenLanguage.Telling(new[] { "", "Seven.", "四个。", "You have four." }));
        Assert.Equal("Seven.", SpokenLanguage.Telling(new[] { null, " ", "Seven.", "Paris." }));
        Assert.Null(SpokenLanguage.Telling(new[] { "", null }));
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
        Assert.Equal(new[] { "", "", "(the en)", "Let me see.", "晴" }, result.Select(message => message.Content));
    }

    /// <summary>A client sends its conversation without the notes: they stand again where the replies went over to another language.</summary>
    [Fact]
    public void EarlierTurnsKeepTheirNotes()
    {
        static string[] Notes(params ChatMessage[] history)
        {
            string[] before = history.Select(message => message.Content).ToArray();
            List<ChatMessage> noted = ChatGenerationPipeline.WithEarlierLanguageNotes(new(history), new Speaker());
            Assert.Equal(before, history.Select(message => message.Content));
            Assert.Equal(history.Select(message => (message.Role, message.AudioPaths)), noted.Select(message => (message.Role, message.AudioPaths)));
            return noted.Select(message => message.Content).Where((words, i) => words != before[i]).ToArray();
        }
        ChatMessage spoken = User("", "a.wav"), zh = Assistant("四个。"), en = Assistant("Four of them.");
        Assert.Equal(new[] { "(the en)", "(the zh)", "name.m4a\n(the en)" },
            Notes(User("几个？"), zh, spoken, zh, spoken, en, spoken, en, spoken, zh, User("name.m4a", "b.wav"), en, spoken));
        // A call in between, and replies that tell no language.
        Assert.Equal(new[] { "(the en)" }, Notes(spoken, zh, spoken, Assistant(""), new() { Role = "tool", Content = "4" }, en, spoken, Assistant("4"), spoken, en));
        // The newest turn's is asked of the model (LanguageNoteAsync), whatever was said to it already: it would have two else.
        Assert.Empty(Notes(spoken, zh, spoken, en, new() { Role = "tool", Content = "4" }));
        // A first reply changes nothing, nor is there one for what is typed, or for a language without a note.
        Assert.Empty(Notes(spoken, en, spoken, en, User("几个？"), zh, User("7 + 5?"), en, User("How many?", "a.wav"), zh, spoken, Assistant("四つです。")));
        Assert.Empty(Notes(zh, en, spoken));
    }

    /// <summary>The reply does without it, and ends by itself where nobody wants it any more or the model is gone.</summary>
    [Fact]
    public async Task ALanguageThatCannotBeFoundOutLeavesTheTurnAsItIs()
    {
        var history = new List<ChatMessage> { User("几个？"), Assistant("四个。"), User("", "a.wav") };
        foreach (Exception failure in new Exception[] { new IOException("the clip is gone"), new ModelUnloadedException(), new OperationCanceledException() })
            foreach (CancellationToken wanted in new[] { CancellationToken.None, new CancellationToken(canceled: true) })
            {
                var log = new Lines();
                Assert.Same(history, await ChatGenerationPipeline.WithLanguageNoteAsync(history, history, new Speaker { Prompt = "You are heard." }, null,
                    (_, _) => Task.FromException<string>(failure), log, wanted));
                Assert.Equal(wanted.IsCancellationRequested ? 0 : 1, log.Of("speech.language could not be found out").Length);
            }
    }

    private static async Task<(string[] Pieces, int Asked)> ConcludedAsync(string likely, string named, params string[] pieces)
    {
        int asked = 0;
        async IAsyncEnumerable<ChatStreamUpdate> Reply()
        {
            foreach (string piece in pieces)
            {
                await Task.Yield();
                yield return ChatStreamUpdate.Text(piece);
            }
            yield return new ChatStreamUpdate("", true, 1, 2, 3, 4, 5, 6, "stop");
        }
        var given = new List<ChatStreamUpdate>();
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.ConcludedInItsLanguageAsync(Reply(), TensorSharp.Models.Sophon.SophonThoughts.Policy, "",
            text => named ?? SpokenLanguage.Of(text) ?? (text.Any(char.IsLetter) ? "en" : null), _ => { asked++; return Task.FromResult(likely); }, CancellationToken.None)) given.Add(update);
        Assert.True(given[^1] is { Done: true, FinishReason: "stop", PromptTokens: 1 });
        Assert.DoesNotContain(given.SkipLast(1), update => update.Done);
        return (given.SkipLast(1).Select(update => update.Piece).ToArray(), asked);
    }

    /// <summary>The prompt has the model begin its conclusion with English words, which nobody else wants to hear.</summary>
    [Theory]
    [InlineData("我来算一下。|  So| the| answer| is| |391|平方米。", "我来算一下。|  |所以答案是391|平方米。")]
    [InlineData("我来算一下。 So the answer is 8岁。", "我来算一下。 所以答案是8岁。")]
    [InlineData("我想了想，so the answer is: B。", "我想了想，所以答案是: B。")]
    [InlineData("算一算。 So the answer is 3。 对，So the answer is 3。", "算一算。 所以答案是3。 对，所以答案是3。")]
    [InlineData("計算してみますね。 So the answer is 8歳です。", "計算してみますね。 答えは8歳です。")]
    [InlineData("한번 계산해 볼게요. So the answer is 여덟 살이에요.", "한번 계산해 볼게요. 그래서 답은 여덟 살이에요.")]
    // Other words that begin like those.
    [InlineData("这首歌叫 So| the| answer|是一首老歌。", "这首歌叫 |So the answer是一首老歌。")]
    [InlineData("这首歌叫 So the answer isn't here。", "这首歌叫 So the answer isn't here。")]
    [InlineData("他说 Also the answer is no。", "他说 Also the answer is no。")]
    [InlineData("最后一句是 So the answer", "最后一句是 |So the answer")]
    // In English nothing waits.
    [InlineData("Let me see. | So| the| answer| is| 8.", "Let me see. | So| the| answer| is| 8.")]
    [InlineData("Let me see. So the answer is 我.", "Let me see. So the answer is 我.")]
    public async Task AConclusionBeginsInTheLanguageOfItsReply(string pieces, string said)
    {
        (string[] given, int asked) = await ConcludedAsync(null, null, pieces.Split('|'));
        Assert.Equal(said, string.Join('|', given));
        Assert.Equal(0, asked);
    }

    /// <summary>A reply that begins with its conclusion shows no language: it is the user's, and nobody asks for it until those words are there.</summary>
    [Theory]
    [InlineData("zh", " So| the| answer is| 8岁。", " |所以答案是8岁。", 1)]
    [InlineData("en", "So| the| answer is| 8.", "So the answer is 8.", 1)]
    [InlineData(null, "So the answer is 8.", "So the answer is 8.", 1)]
    [InlineData("zh", "So|, 你好。", "So, 你好。", 0)]
    [InlineData("zh", "8| So the answer is 8。", "8| 所以答案是8。", 1)]
    public async Task AReplyThatBeginsWithItsConclusionIsInItsUsersLanguage(string likely, string pieces, string said, int asked)
    {
        (string[] given, int times) = await ConcludedAsync(likely, null, pieces.Split('|'));
        Assert.Equal((said, asked), (string.Join('|', given), times));
    }

    /// <summary>Latin letters do not tell their language: that is known where the client has named it.</summary>
    [Theory]
    [InlineData("de", "Lass mich kurz rechnen. So the answer is acht.", "Lass mich kurz rechnen. Die Antwort ist also acht.")]
    [InlineData("fr", "Je calcule, so the answer is huit.", "Je calcule, donc la réponse est huit.")]
    [InlineData("vi", "Để tôi tính. So the answer is tám.", "Để tôi tính. So the answer is tám.")]
    public async Task ANamedLanguageIsTheOneOfItsConclusion(string named, string reply, string said)
        => Assert.Equal(said, string.Concat((await ConcludedAsync("zh", named, reply)).Pieces));

    /// <summary>What is no text comes after the words before it.</summary>
    [Fact]
    public async Task WordsThatWaitGoBeforeACall()
    {
        static async IAsyncEnumerable<ChatStreamUpdate> Reply()
        {
            await Task.Yield();
            yield return ChatStreamUpdate.Text("我来看看。So");
            yield return ChatStreamUpdate.Parsed("", null, new List<ToolCall> { new() { Name = "f" } });
            yield return new ChatStreamUpdate("", true, 0, 0, 0, 0, 0, 0, "stop");
        }
        var given = new List<ChatStreamUpdate>();
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.ConcludedInItsLanguageAsync(Reply(), TensorSharp.Models.Sophon.SophonThoughts.Policy, null,
            SpokenLanguage.Of, _ => Task.FromResult<string>(null), CancellationToken.None)) given.Add(update);
        Assert.Equal(["我来看看。", "So", "", ""], given.Select(update => update.Piece));
        Assert.Equal("f", Assert.Single(given[2].ParsedToolCalls).Name);
        Assert.True(given[3].Done);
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
