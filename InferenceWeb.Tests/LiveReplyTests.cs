// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Channels;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Lfm3;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Realtime;

namespace InferenceWeb.Tests;

/// <summary>
/// A reply in a live conversation as the host has it made: its words and calls told apart, spoken while they are written, gone on
/// with after a cut, spoken by the model itself or from its text, and to words where the model does not answer a language by ear.
/// </summary>
public sealed class LiveReplyTests : IDisposable
{
    private static readonly TimeSpan Patience = TimeSpan.FromSeconds(30);

    private readonly string _path = Path.Combine(Path.GetTempPath(), $"ts-live-reply-{Guid.NewGuid():N}.gguf");

    public LiveReplyTests() => BackendFailureWarmupTests.WriteProbeGguf(_path);

    public void Dispose() => File.Delete(_path);

    // ================================================================ on the pipeline

    /// <summary>Writes a script after the prompt's '»', from wherever it is, and its speech decoder says what it is given.</summary>
    private sealed class ScriptedSpeaker : ModelBase, ISpeechOutputModel, ISpokenThoughtModel
    {
        private readonly StringBuilder _fed = new();

        public ScriptedSpeaker(string path, string architecture) : base(path, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = architecture, VocabSize = 0x10000, NumLayers = 1 };
            Tokenizer = new CharTokenizer();
        }

        public string Script { get; init; } = "";
        public bool Loaded { get; init; } = true;
        /// <summary>It has a prompt for spoken conversations.</summary>
        public bool Prompted { get; init; }
        /// <summary>Its vocabulary has the marks of reasoning.</summary>
        public bool Reasons { init => Tokenizer = new CharTokenizer(value); }
        public SpokenThoughtPolicy SpokenThought { get; init; }
        public ConcurrentQueue<string> Prompts { get; } = new();
        public List<SpeechReplyOptions> Asked { get; } = new();
        public List<SpokenScript> Spoken { get; } = new();

        public override bool SupportsKVStateSnapshot => true;
        public override bool SupportsCrossSequenceKvReuse => false;
        public override string KVStateFingerprint => "live-reply";
        public override long ComputeKVBlockByteSize(int tokenCount) => 4L * tokenCount;
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination) => true;
        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source) => true;

        protected override float[] ForwardCore(int[] tokens)
        {
            foreach (int token in tokens) _fed.Append((char)token);
            string text = _fed.ToString(), said = text[(text.LastIndexOf('»') + 1)..];
            if (tokens.Length > 1) Prompts.Enqueue(text);
            var logits = new float[0x10000];
            logits[CharTokenizer.End] = 5;
            logits[said.Length < Script.Length && Script.StartsWith(said, StringComparison.Ordinal) ? Script[said.Length] : CharTokenizer.End] = 10;
            return logits;
        }

        protected override void ResetKVCacheCore() => _fed.Clear();

        public bool HasSpeechOutput => Loaded;
        public string SpeechOutputUnavailableReason => Loaded ? null : "its voice is missing";
        public IReadOnlyList<string> SpeechVoices => new[] { "one", "two" };
        public int SpeechSampleRate => 24000;
        public bool IsSpeechVoice(string voice) => voice is "one" or "two";
        public List<int> SpeechSynthesisPrompt(string text, string language, string voice) => new();
        public string SpeechReplyInstruction(SpeechReplyOptions options) => "";
        public int SpeechOpeningToken(SpeechReplyMode mode) => -1;
        public SpeechReplyDriver CreateSpeechDriver(IReadOnlyList<int> promptTokens, SpeechReplyOptions options) => throw new NotSupportedException();
        public SpeechReplyPath SpeechReplyPathFor(string language) => SpeechReplyPath.Streamed;
        public string SpokenReplySystemPrompt(string language) => Prompted ? $"Speak {language ?? "as I do"}." : null;
        public string LanguageChangeNote(string language) => $"(the {language})";
        public string SpeechLanguageOf(string text, string preferred) => Prompted ? Lfm3SpeechPrompt.SpeechLanguageOf(text, preferred) : preferred;

        public ISpokenText SpeakText(SpeechReplyOptions options)
        {
            var speech = new SpokenScript();
            lock (Spoken)
            {
                Asked.Add(options);
                Spoken.Add(speech);
            }
            return speech;
        }
    }

    /// <summary>Says each piece of text as one chunk of audio, a sample a character; '|' marks the end of a passage.</summary>
    private sealed class SpokenScript : ISpokenText
    {
        private readonly Channel<float[]> _audio = Channel.CreateUnbounded<float[]>();
        private readonly StringBuilder _text = new();

        public string Text { get { lock (_text) return _text.ToString(); } }
        public int SampleRate => 24000;
        public ChannelReader<float[]> Audio => _audio.Reader;
        public IReadOnlyList<int[]> Frames => new[] { new[] { 1 } };

        public void Append(string text)
        {
            lock (_text) _text.Append(text);
            _audio.Writer.TryWrite(new float[text.Length]);
        }

        public void Retract(string text) { lock (_text) _text.Append("<-").Append(text); }
        public void EndPassage() { lock (_text) _text.Append('|'); }
        public void Complete() => _audio.Writer.TryComplete();
        public bool IsWaiting => true;
        public void Dispose() => _audio.Writer.TryComplete();
    }

    private sealed class CharTokenizer(bool reasons = false) : ITokenizer
    {
        public const int End = 1;
        public const char Open = '\u0002', Close = '\u0003';

        public string[] Vocab { get; } = Enumerable.Range(0, 0x10000).Select(i => i switch
        {
            End => "<|im_end|>",
            Open when reasons => "<think>",
            Close when reasons => "</think>",
            _ => ((char)i).ToString(),
        }).ToArray();
        public int VocabSize => 0x10000;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { End };
        public bool IsEos(int id) => id == End;
        public int LookupToken(string token) => reasons && token is "<think>" or "</think>" ? Array.IndexOf(Vocab, token) : -1;
        public List<int> Encode(string text, bool addSpecial = true) => text.Select(c => (int)c).ToList();
        public string Decode(List<int> tokens) => string.Concat(tokens.Select(id => Vocab[id]));
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.AddRange(Encoding.UTF8.GetBytes(Vocab[token]));
    }

    private sealed class PlainRenderer : IPromptRenderer
    {
        public string Render(string template, List<ChatMessage> messages, bool addGenerationPrompt = true, string architecture = null,
            List<ToolFunction> tools = null, bool enableThinking = false)
            => (tools is { Count: > 0 } ? $"[{string.Join(",", tools.Select(tool => tool.Name))}]" : "") + string.Concat(messages.Select(message => $"{message.Role}:{message.Content};")) + "»";
    }

    private async Task<(ScriptedSpeaker Model, List<ChatStreamUpdate> Updates)> Reply(RealtimeReplyRequest request, string script, string architecture = "qwen3", bool speaks = true,
        string template = null, SpeechReplyOptions spoken = null, Func<string, CancellationToken, Task<string>> languageOf = null, ILogger log = null,
        SpokenThoughtPolicy thought = null)
    {
        ScriptedSpeaker model = null;
        using var lifecycle = new ModelLifecycleService(NullLogger.Instance, (path, backend, tp, draft) =>
        {
            model = new ScriptedSpeaker(path, architecture)
            {
                Script = script, Loaded = speaks, Prompted = spoken != null, SpokenThought = thought, Reasons = template?.Contains(CharTokenizer.Close) == true,
            };
            model.Config.ChatTemplate = template;
            return model;
        });
        lifecycle.LoadModel(_path, null, "cpu");
        using var host = new InferenceEngineHost(lifecycle, NullLogger.Instance)
        {
            SchedulerConfigOverride = new SchedulerConfig
            {
                BlockSize = 2, NumBlocks = 512, MaxNumRunningSequences = 2, MaxNumBatchedTokens = 256, MaxPrefillChunkSize = 256, SoloPrefillChunkSize = 256,
                EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
            },
        };
        var pipeline = new ChatGenerationPipeline(lifecycle, host, new KVCachePromptRenderer(template == null ? new PlainRenderer() : new GgufPromptRenderer()), new InferenceTelemetry(NullLogger.Instance), log ?? NullLogger.Instance)
        {
            LanguageOfSpeechOverride = languageOf,
        };
        using var session = new ChatSession();
        var updates = new List<ChatStreamUpdate>();
        using var stop = new CancellationTokenSource(Patience);
        IAsyncEnumerable<ChatStreamUpdate> reply = spoken == null ? pipeline.LiveReplyStreamAsync(session, request, 300, SamplingConfig.Greedy, stop.Token)
            : pipeline.SpokenReplyStreamAsync(session, request.History, 300, stop.Token, SamplingConfig.Greedy, enableThinking: false, spoken, lora: null);
        await foreach (ChatStreamUpdate update in reply) updates.Add(update);
        return (model, updates);
    }

    private static List<ChatMessage> Ask(string text) => new() { new() { Role = "user", Content = text } };

    private static string Words(IEnumerable<ChatStreamUpdate> updates) => string.Concat(updates.Where(update => !update.Done).Select(update => update.Piece));

    private static readonly List<ToolFunction> Weather = new()
    {
        new() { Name = "get_weather", Parameters = new() { ["city"] = new() { Type = "string" } }, Required = new() { "city" } },
    };

    [Fact]
    public async Task AReplyIsSpokenWhileItIsWritten()
    {
        var request = new RealtimeReplyRequest { History = Ask("Hello"), Speaks = true, Voice = "two", LikelyLanguage = "en", SpeechSeed = 7, SpeechTemperature = 0.5f };
        var (model, updates) = await Reply(request, "Hi there. How are you?");
        Assert.Equal("user:Hello;»", Assert.Single(model.Prompts));
        Assert.Equal("Hi there. How are you?", Words(updates));
        Assert.Equal("Hi there. How are you?", Assert.Single(model.Spoken).Text);
        Assert.Equal("Hi there. How are you?".Length, updates.Sum(update => update.Audio?.Length ?? 0));
        ChatStreamUpdate last = updates[^1];
        Assert.True(last.Done);
        Assert.Equal("eos", last.FinishReason);
        Assert.Single(last.SpeechFrames);
        Assert.Null(last.SpokenTurn);
        // The language was only likely: the decoder reads it from the words. How far it may run ahead is limited.
        SpeechReplyOptions asked = Assert.Single(model.Asked);
        Assert.Equal(("two", null, 7u, 0.5f, ReplySpeaker.DefaultMaxLeadSeconds), (asked.Voice, asked.Language, asked.Seed, asked.Temperature, asked.MaxLeadSeconds));
        (model, _) = await Reply(request with { Language = "zh" }, "Hi.");
        Assert.Equal("zh", Assert.Single(model.Asked).Language);
    }

    [Fact]
    public async Task AReplyGoesOnFromTheWordsItHasSaid()
    {
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask("Count"), Speaks = true, Said = "One, two," }, "One, two, three, four.");
        Assert.Equal("user:Count;»One, two,", Assert.Single(model.Prompts));
        Assert.Equal(" three, four.", Words(updates));
        Assert.Equal(" three, four.", Assert.Single(model.Spoken).Text);
        // What it answered from is no reply of its own: a later turn renders the words, not these tokens.
        Assert.Null(updates[^1].RawOutputTokens);
        Assert.Equal("eos", updates[^1].FinishReason);
    }

    [Fact]
    public async Task ACallIsToldApartAndTheWordsBeforeItAreSaidAtOnce()
    {
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask("Weather?"), Speaks = true, Tools = Weather }, "Let me check." + WeatherCall);
        Assert.StartsWith("[get_weather]", Assert.Single(model.Prompts));
        Assert.Equal("Let me check.", Words(updates));
        Assert.Equal("Let me check.||", Assert.Single(model.Spoken).Text);
        ToolCall made = Assert.Single(updates.SelectMany(update => update.ParsedToolCalls ?? new List<ToolCall>()));
        Assert.Equal("get_weather", made.Name);
        Assert.Equal("Paris", made.Arguments["city"].ToString());
        Assert.True(updates[^1].Done);
        Assert.DoesNotContain(updates, update => update.Piece?.Contains("tool_call") == true);
    }

    /// <summary>A Thinking checkpoint reasons in a conversation too, where nobody asks it to: its prompt opens the block. None of
    /// that is said.</summary>
    private const string WeatherCall = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

    [Theory]
    [InlineData("", true, "zh: one moment.|<call>|")]
    [InlineData("\n", true, "zh: one moment.|<call>|")]
    [InlineData("Let me see.", true, "Let me see.|<call>|")]
    [InlineData("", false, "<call>")]
    public async Task AUserIsToldThatAFunctionIsCalledBeforeTheCallIsWritten(string before, bool speaks, string expected)
    {
        var policy = new SpokenThoughtPolicy { CallNotice = language => language + ": one moment." };
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask("巴黎的天气怎么样？"), Speaks = speaks, Tools = Weather, LikelyLanguage = "en" },
            before + WeatherCall, thought: policy);
        var told = new StringBuilder();
        foreach (ChatStreamUpdate update in updates.Where(update => !update.Done && update.Audio == null))
            told.Append(update.ParsedToolCalls is { Count: > 0 } ? "<call>" : update.Piece?.Trim('\n'));
        Assert.Equal(expected.Replace("|", ""), told.ToString());
        // The passage ends with the words, not with the call.
        if (speaks) Assert.Equal(expected.Replace("<call>", ""), Assert.Single(model.Spoken).Text.Trim('\n'));
        Assert.Single(updates.SelectMany(update => update.ParsedToolCalls ?? new List<ToolCall>()));
    }

    [Fact]
    public async Task TheUserIsToldOnceAndInTheirLanguage()
    {
        var asked = new List<string>();
        Task<string> Heard(string clip, CancellationToken _)
        {
            asked.Add(clip);
            return clip switch { "deutsch" => Task.FromResult("de"), "noise" => Task.FromResult<string>(null), _ => throw new InvalidOperationException("the engine is gone") };
        }
        Task<string> Notice(RealtimeReplyRequest request)
            => ChatGenerationPipeline.CallNoticeAsync(request, language => language, Heard, NullLogger.Instance, CancellationToken.None);
        RealtimeReplyRequest Spoken(string clip) => new() { History = new() { new() { Role = "user", Content = "", AudioPaths = new() { clip } } }, LikelyLanguage = "fr" };

        Assert.Equal("de", await Notice(Spoken("deutsch")));
        Assert.Equal("fr", await Notice(Spoken("noise")));
        Assert.Equal("en", await Notice(Spoken("noise") with { LikelyLanguage = null }));
        Assert.Null(await Notice(Spoken("broken")));
        Assert.Equal(4, asked.Count);
        // Nobody asks what is known.
        Assert.Equal("ja", await Notice(Spoken("broken") with { Language = "ja" }));
        Assert.Equal("zh", await Notice(new RealtimeReplyRequest { History = Ask("今天天气怎么样？"), LikelyLanguage = "fr" }));
        // The user has heard it: before the call whose result is answered now, or in the words the reply goes on from.
        RealtimeReplyRequest results = Spoken("deutsch");
        results.History.Add(new ChatMessage { Role = "assistant", Content = "Einen Moment." });
        results.History.Add(new ChatMessage { Role = "tool", Content = "17 degrees" });
        Assert.Null(await Notice(results));
        Assert.Null(await Notice(Spoken("deutsch") with { Said = "Ja," }));
        Assert.Equal(4, asked.Count);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ReasoningNobodyAskedForIsNotSaid(bool speaks)
    {
        const string template = "{%- for message in messages %}{{- message.role + ':' + message.content + ';' }}{%- endfor %}{%- if add_generation_prompt %}{{- '»<think>\\n' }}{%- endif %}";
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask("Hello"), Speaks = speaks }, "<think>\nThey greet me.\n</think>\n\nHi there.", template: template);
        Assert.Equal("user:Hello;»<think>\n", Assert.Single(model.Prompts));
        Assert.Equal("Hi there.", Words(updates));
        if (speaks) Assert.Equal("Hi there.", Assert.Single(model.Spoken).Text);
        Assert.Equal("eos", updates[^1].FinishReason);
    }

    /// <summary>A model that reasons while it speaks writes replies from inside its reasoning as well, and may take for one of those a reply whose
    /// prompt has closed it: it gives its answer, closes the reasoning and gives the answer again.</summary>
    [Theory]
    [InlineData(true, "It is blue.")]
    [InlineData(false, "It is blue.</think>It is blue.")]
    public async Task ReasoningThatIsClosedIsNotClosedAgain(bool reasonsWhileItSpeaks, string said)
    {
        string closed = $"{CharTokenizer.Open}\n\n{CharTokenizer.Close}";
        string template = "{%- for message in messages %}{{- message.role + ':' + message.content + ';' }}{%- endfor %}{{- '»" + closed.Replace("\n", "\\n") + "' }}";
        var policy = new SpokenThoughtPolicy { Opening = "<think>\n", ClosingToken = "</think>" };
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask("Why?") }, closed + "It is blue." + CharTokenizer.Close + "It is blue.", "qwen35",
            template: template, spoken: new SpeechReplyOptions(), thought: reasonsWhileItSpeaks ? policy : null);
        Assert.EndsWith("»" + closed, Assert.Single(model.Prompts));
        Assert.Equal(said, Words(updates));
        Assert.Equal("eos", updates[^1].FinishReason);
        if (!reasonsWhileItSpeaks) return;
        Assert.Equal(said, Assert.Single(model.Spoken).Text);
        // Whatever words a host has put after it. A prompt that opens the reasoning lets the model close it.
        IReadOnlyList<int> Never(string prompt) => ChatGenerationPipeline.NeverClosesAgain(model, model.Tokenizer, model.Tokenizer.Encode(prompt));
        Assert.Equal(new[] { (int)CharTokenizer.Close }, Never(closed + "So the answer is"));
        Assert.Null(Never(closed + "Hi." + CharTokenizer.Open + "\n"));
        Assert.Null(Never("Hi."));
    }

    [Fact]
    public async Task AReplyInTextIsNotSpoken()
    {
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask("Hello") }, "Hi.");
        Assert.Equal("Hi.", Words(updates));
        Assert.Empty(model.Spoken);
        Assert.DoesNotContain(updates, update => update.Audio != null);
        (_, updates) = await Reply(new RealtimeReplyRequest { History = Ask("Hello") }, "Hi.", speaks: false);
        Assert.Equal("Hi.", Words(updates));
    }

    [Fact]
    public async Task WhatCannotSpeakSaysWhy()
    {
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => Reply(new RealtimeReplyRequest { History = Ask("Hello"), Speaks = true }, "Hi.", speaks: false));
        Assert.Equal("its voice is missing", error.Message);
        await Assert.ThrowsAsync<ArgumentException>(() => Reply(new RealtimeReplyRequest { History = Ask("Hello"), Speaks = true, Voice = "three" }, "Hi."));
    }

    /// <summary>A reply spoken to a request of its own: the model's prompt is that of the language the request names. What its last message is
    /// written in, which may be another in the next request, does not choose it.</summary>
    [Theory]
    [InlineData(null, "你好", "Speak as I do.")]
    [InlineData(null, "Hello", "Speak as I do.")]
    [InlineData("zh", "Hello", "Speak zh.")]
    public async Task ASpokenReplysPromptIsTheNamedLanguages(string named, string text, string prompt)
    {
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask(text) }, "Hi.", spoken: new SpeechReplyOptions { Language = named });
        Assert.Equal("Hi.", Words(updates));
        Assert.StartsWith($"system:{prompt};user:{text};", Assert.Single(model.Prompts), StringComparison.Ordinal);
    }

    /// <summary>A user who goes on in another language is followed: the model is asked which one it hears, and told. Not where a language is named, or
    /// the request has instructions of its own; and a model that cannot be asked answers as it will.</summary>
    [Theory]
    [InlineData(null, null, true, "(the en)")]
    [InlineData(null, null, false, "")]
    [InlineData("zh", null, true, "")]
    [InlineData(null, "Be brief.", true, "")]
    public async Task ASpokenReplyIsToldOfAChangeOfLanguage(string named, string instructions, bool answers, string note)
    {
        var history = new List<ChatMessage>
        {
            new() { Role = "user", Content = "一年有几个季节？" }, new() { Role = "assistant", Content = "四个。" }, Said("a.wav"),
        };
        if (instructions != null) history.Insert(0, new() { Role = "system", Content = instructions });
        var asked = new List<string>();
        var log = new Warnings();
        // (A family that needs no ear to be told of a clip, and does not run on the shared runtime, which answers such questions.)
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = history }, "The sky.", architecture: "gemma4", log: log,
            spoken: new SpeechReplyOptions { Language = named }, languageOf: !answers ? null : (clip, _) =>
            {
                asked.Add(clip);
                return Task.FromResult("en");
            });
        Assert.Equal("The sky.", Words(updates));
        Assert.Equal($"system:{instructions ?? $"Speak {named ?? "as I do"}."};user:一年有几个季节？;assistant:四个。;user:{note};»", Assert.Single(model.Prompts));
        Assert.Equal(note.Length > 0 ? new[] { "a.wav" } : Array.Empty<string>(), asked);
        if (answers) Assert.Empty(log.Lines);
        else Assert.Contains("could not be found out", Assert.Single(log.Lines), StringComparison.Ordinal);
    }

    // ================================================================ in the language it turns out to be in

    private sealed class EnglishSpeaker : ISpeechOutputModel
    {
        /// <summary>It has a prompt for spoken conversations.</summary>
        public bool Prompted { get; init; }
        /// <summary>What it would speak with is not there.</summary>
        public bool Mute { get; init; }
        public string SpokenReplySystemPrompt(string language) => Prompted ? $"Speak {language ?? "as I do"}." : null;
        public string SpokenReplyToolsPrompt(string language) => Prompted ? $"Call {language ?? "any"}." : null;
        public string LanguageChangeNote(string language) => $"(the {language})";

        public bool HasSpeechOutput => !Mute;
        public string SpeechOutputUnavailableReason => null;
        public IReadOnlyList<string> SpeechVoices => new[] { "one" };
        public int SpeechSampleRate => 24000;
        public bool IsSpeechVoice(string voice) => voice == "one";
        public List<int> SpeechSynthesisPrompt(string text, string language, string voice) => new();
        public string SpeechReplyInstruction(SpeechReplyOptions options) => "";
        public int SpeechOpeningToken(SpeechReplyMode mode) => -1;
        public SpeechReplyDriver CreateSpeechDriver(IReadOnlyList<int> promptTokens, SpeechReplyOptions options) => throw new NotSupportedException();
        public string SpeechLanguageOf(string text, string preferred) => Lfm3SpeechPrompt.SpeechLanguageOf(text, preferred);
        public SpeechReplyPath SpeechReplyPathFor(string language) => Lfm3SpeechPrompt.SpeaksRepliesIn(language) ? SpeechReplyPath.Direct : SpeechReplyPath.Synthesized;
    }

    private sealed class Source(params object[] updates)
    {
        public int Given;
        public bool Stopped;

        public async IAsyncEnumerable<ChatStreamUpdate> Run([EnumeratorCancellation] CancellationToken ct = default)
        {
            try
            {
                foreach (object update in updates)
                {
                    await Task.Yield();
                    ct.ThrowIfCancellationRequested();
                    Given++;
                    yield return update switch
                    {
                        string words => ChatStreamUpdate.Text(words),
                        int samples => ChatStreamUpdate.AudioChunk(new float[samples], 24000),
                        _ => new ChatStreamUpdate("", true, 3, 4, 0, 0, 0, 0, "eos"),
                    };
                }
            }
            finally
            {
                Stopped = Given < updates.Length || ct.IsCancellationRequested;
            }
        }
    }

    private static string Told(ChatStreamUpdate update) => update.Done ? "end" : update.Audio != null ? $"({update.Audio.Length})" : update.Piece;

    [Fact]
    public async Task TheModelsOwnSpeechIsGivenWhereItSpeaksTheLanguage()
    {
        var own = new Source("The sky", " is", 10, " blue.", 20, true);
        var told = new List<string>();
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.InSpokenLanguageAsync(own.Run(), new EnglishSpeaker(),
            (_, _) => throw new InvalidOperationException("not needed"), NullLogger.Instance, default))
        {
            // Its words are held until the first of its speech.
            if (told.Count == 0) Assert.Equal(3, own.Given);
            told.Add(Told(update));
        }
        Assert.Equal(new[] { "The sky", " is", "(10)", " blue.", "(20)", "end" }, told);
        Assert.False(own.Stopped);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AReplyInALanguageTheModelsOwnSpeechDoesNotSpeakIsMadeAnew(bool speechFirst)
    {
        Source own = speechFirst ? new Source("天空", 10, "是蓝色的。", true) : new Source("天空是蓝色的。", true), text = new("天空是蓝色的。", 30, true);
        string language = null;
        var told = new List<string>();
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.InSpokenLanguageAsync(own.Run(), new EnglishSpeaker(),
            (named, ct) =>
            {
                Assert.True(own.Stopped);   // one at a time
                language = named;
                return text.Run(ct);
            }, NullLogger.Instance, default))
            told.Add(Told(update));
        Assert.Equal("zh", language);
        Assert.Equal(new[] { "天空是蓝色的。", "(30)", "end" }, told);
    }

    // ================================================================ by ear or in words

    /// <summary>A model that answers Chinese and Japanese from their words, as LFM3-Omni.</summary>
    private sealed class ListeningModel(string path) : ModelBase(path, BackendType.Cpu), ISpeechTranscribingModel
    {
        protected override float[] ForwardCore(int[] tokens) => [];
        protected override void ResetKVCacheCore() { }
        public (string System, string Text) TranscriptionPrompt(string language) => ("Write.", "");
        public IReadOnlyList<string> LanguagesAnsweredFromWords => new[] { "zh", "ja" };
        public IReadOnlyList<string> LanguagesToName => new[] { "zh", "ja" };
    }

    private sealed class PlainModel(string path) : ModelBase(path, BackendType.Cpu)
    {
        protected override float[] ForwardCore(int[] tokens) => [];
        protected override void ResetKVCacheCore() { }
    }

    private sealed class Host(bool transcribes) : ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => transcribes ? new ListeningModel(path) : new PlainModel(path))
    {
        private readonly object _gate = new();

        /// <summary>What is said in each clip.</summary>
        public ConcurrentDictionary<string, string> Clips { get; } = new();

        /// <summary>What else is made of a clip, and how likely that is where its words are at -4.</summary>
        public ConcurrentDictionary<string, SpeechWriting[]> Others { get; } = new();

        /// <summary>The words of a clip wait for this.</summary>
        public TaskCompletionSource Writing;

        /// <summary>How many were given up while they waited.</summary>
        public int Withdrawn;

        public List<string> Written { get; } = new();
        public List<string> Asked { get; } = new();
        public List<string> Stopped { get; } = new();
        public List<RealtimeReplyRequest> Requests { get; } = new();

        public EnglishSpeaker Speaker { get; init; } = new();

        public override ISpeechOutputModel SpeechOutputModel => Speaker;

        /// <summary>The language of what is said in each clip, where the model is asked for that alone.</summary>
        public ConcurrentDictionary<string, string> Languages { get; } = new();

        /// <summary>Those answers wait for this.</summary>
        public TaskCompletionSource Telling;

        public ConcurrentQueue<string> Told { get; } = new();

        internal override async Task<string> LanguageOfSpeechAsync(string clipPath, CancellationToken cancellationToken)
        {
            string clip = Path.GetFileNameWithoutExtension(clipPath);
            Told.Enqueue(clip);
            try
            {
                if (Telling != null) await Telling.Task.WaitAsync(cancellationToken);
            }
            catch (OperationCanceledException)
            {
                Interlocked.Increment(ref Withdrawn);
                throw;
            }
            return Languages.TryGetValue(clip, out string language) ? language : throw new IOException("the clip is gone");
        }

        internal override async IAsyncEnumerable<string> WriteDownSpeechAsync(string clipPath, string language, int maxTokens, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            lock (_gate) Written.Add($"{Path.GetFileNameWithoutExtension(clipPath)}/{language ?? "?"}");
            try
            {
                if (Writing != null) await Writing.Task.WaitAsync(cancellationToken);
            }
            catch (OperationCanceledException)
            {
                Interlocked.Increment(ref Withdrawn);
                throw;
            }
            await Task.Yield();
            if (Clips[Path.GetFileNameWithoutExtension(clipPath)] is not { } words) throw new IOException("the clip is gone");
            foreach (string piece in words.Split('_')) yield return piece;
        }

        internal override async Task<IReadOnlyList<SpeechWriting>> HearSpeechAsync(string clipPath, double margin, int maxTokens, CancellationToken cancellationToken)
        {
            Assert.True(margin > 0);
            string clip = Path.GetFileNameWithoutExtension(clipPath);
            var words = new StringBuilder();
            await foreach (string piece in WriteDownSpeechAsync(clipPath, null, maxTokens, cancellationToken)) words.Append(piece);
            return Others.GetValueOrDefault(clip, []).Append(new SpeechWriting(words.ToString(), -4)).OrderByDescending(writing => writing.LogLikelihood).ToList();
        }

        internal override async IAsyncEnumerable<ChatStreamUpdate> LiveReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens, SamplingConfig sampling,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            string asked = string.Join(" ", request.History.Select(message => $"{message.Role[0]}:{message.Content}{string.Concat(message.AudioPaths?.Select(clip => $"({Path.GetFileNameWithoutExtension(clip)})") ?? [])}"));
            lock (_gate)
            {
                Requests.Add(request);
                Asked.Add(asked);
            }
            bool whole = false;
            try
            {
                foreach (string piece in new[] { "to ", asked })
                {
                    await Task.Yield();
                    cancellationToken.ThrowIfCancellationRequested();
                    yield return ChatStreamUpdate.Text(piece);
                }
                yield return new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos");
                whole = true;
            }
            finally
            {
                if (!whole) lock (_gate) Stopped.Add(cancellationToken.IsCancellationRequested ? asked : asked + " (left, not stopped)");
            }
        }
    }

    private (Host Host, HostedRealtimeModel Model) Hosted(bool transcribes = true, ILogger log = null, bool prompted = false, bool mute = false)
    {
        var host = new Host(transcribes) { Speaker = new EnglishSpeaker { Prompted = prompted, Mute = mute } };
        host.LoadModel(_path, null, "cpu");
        return (host, new HostedRealtimeModel(host, EmbeddingEndpointTests.Options(embeddings: false), log ?? NullLogger.Instance));
    }

    private string Clip(Host host, string name, string words)
    {
        host.Clips[name] = words;
        string path = Path.Combine(Path.GetTempPath(), $"{name}.wav");
        File.WriteAllBytes(path, new byte[32044]);
        return path;
    }

    private static ChatMessage Said(string clip) => new() { Role = "user", Content = "", AudioPaths = new List<string> { clip } };

    private static async Task<string> Answer(HostedRealtimeModel model, RealtimeReplyRequest request)
    {
        var words = new StringBuilder();
        bool done = false;
        await foreach (ChatStreamUpdate update in model.ReplyAsync(request, CancellationToken.None))
        {
            Assert.False(done);
            words.Append(update.Piece);
            done = update.Done;
        }
        Assert.True(done);
        return words.ToString();
    }

    /// <summary>The prompt that a model is made for spoken conversations with is the one of the language the client named, or the same in
    /// every turn: with another one the model would have to read the whole conversation anew. A client's instructions replace it.</summary>
    [Fact]
    public async Task ThePromptIsTheNamedLanguagesAndNeverChanges()
    {
        var (host, model) = Hosted(transcribes: false, prompted: true);
        using (host)
        await using (model)
        {
            foreach (bool speaks in new[] { true, false })
            {
                foreach (string likely in new[] { null, "zh", "en" })
                    Assert.Equal("to s:Speak as I do. u:Hi", await Answer(model, new RealtimeReplyRequest { History = Ask("Hi"), Speaks = speaks, LikelyLanguage = likely }));
                Assert.Equal("to s:Speak zh. u:Hi", await Answer(model, new RealtimeReplyRequest { History = Ask("Hi"), Speaks = speaks, Language = "zh", LikelyLanguage = "en" }));
                Assert.Equal("to s:Speak as I do.\n\nCall any. u:Hi", await Answer(model, new RealtimeReplyRequest { History = Ask("Hi"), Speaks = speaks, Tools = Weather }));
                List<ChatMessage> instructed = Ask("Hi");
                instructed.Insert(0, new() { Role = "system", Content = "Be brief." });
                Assert.Equal("to s:Be brief.\n\nCall zh. u:Hi", await Answer(model, new RealtimeReplyRequest { History = instructed, Speaks = speaks, Tools = Weather, Language = "zh" }));
            }
        }
    }

    /// <summary>Under its own prompt the model is told when the user goes on in another language than it last answered in. Its reply is begun
    /// without waiting for that, and begun again if so.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AUserWhoChangesTheLanguageIsFollowed(bool speaks)
    {
        var log = new Warnings();
        var (host, model) = Hosted(transcribes: false, log: log, prompted: true);
        using (host)
        await using (model)
        {
            string clip = Clip(host, "live-q", null);
            var request = new RealtimeReplyRequest
            {
                History = new() { Said("live-1.wav"), new() { Role = "assistant", Content = "", AudioPaths = new() { "live-2.wav" } }, Said(clip) }, LastReply = "四个。", Speaks = speaks,
            };
            const string before = "s:Speak as I do. u:(live-1) a:(live-2) u:";
            host.Languages["live-q"] = "en";
            host.Telling = new TaskCompletionSource();
            Task<string> answer = Answer(model, request);
            await Until(() => host.Asked.Count == 1 && host.Told.Count == 1);
            await Task.Delay(30);
            Assert.False(answer.IsCompleted);
            host.Telling.SetResult();
            Assert.Equal($"to {before}(the en)(live-q)", await answer.WaitAsync(Patience));
            Assert.Equal(new[] { before + "(live-q)", before + "(the en)(live-q)" }, host.Asked);
            Assert.Equal(before + "(live-q)", Assert.Single(host.Stopped));
            Assert.Equal("", request.History[^1].Content);

            // They have not changed it, or nobody can tell: the reply begun is the one. What an earlier one was told stays there.
            string next = Clip(host, "live-n", null);
            request = request with { History = new(request.History) { new() { Role = "assistant", Content = "", AudioPaths = new() { "live-3.wav" } }, Said(next) }, LastReply = "Four of them." };
            const string then = before + "(the en)(live-q) a:(live-3) u:(live-n)";
            foreach (string language in new[] { "en", null })
            {
                host.Languages["live-n"] = language;
                Assert.Equal($"to {then}", await Answer(model, request));
            }
            Assert.Empty(log.Lines);
            host.Languages.Clear();
            Assert.Equal($"to {then}", await Answer(model, request));
            Assert.Contains("could not be found out", Assert.Single(log.Lines), StringComparison.Ordinal);
            Assert.Equal((5, 1, 4), (host.Asked.Count, host.Stopped.Count, host.Told.Count));

            // Also where a reply goes on from its own words, or is asked for once more: nothing has to be found out for those. With a language
            // that is named they have no place.
            Assert.Equal($"to {then}", await Answer(model, request with { Said = "Four" }));
            Assert.Equal($"to {before}(the en)(live-q)", await Answer(model, request with { History = request.History.SkipLast(2).ToList(), LastReply = "四个。" }));
            Assert.Equal($"to {then.Replace("(the en)", "").Replace("as I do.", "zh.")}", await Answer(model, request with { Language = "zh" }));
            Assert.Equal((8, 1, 4), (host.Asked.Count, host.Stopped.Count, host.Told.Count));

            // It goes with its clip.
            model.Forget(clip);
            Assert.Equal($"to {then.Replace("(the en)", "")}", await Answer(model, request with { Said = "Four" }));
        }
    }

    /// <summary>The note beside a turn goes on saying what it says. After "Paris." the last reply that tells a language is an older one, in the
    /// language the user now comes back to: without a note of its own their turn would be answered in the other.</summary>
    [Fact]
    public async Task AUserWhoComesBackToTheirLanguageIsFollowedAsWell()
    {
        var (host, model) = Hosted(transcribes: false, prompted: true);
        using (host)
        await using (model)
        {
            (host.Languages["live-q"], host.Languages["live-n"]) = ("en", "zh");
            string back = Clip(host, "live-n", null);
            ChatMessage paris = new() { Role = "assistant", Content = "", AudioPaths = new() { "live-3.wav" } };
            var request = new RealtimeReplyRequest { History = new() { Said(Clip(host, "live-q", null)) }, LastReply = "四个。" };
            const string changed = "to s:Speak as I do. u:(the en)(live-q)";
            Assert.Equal(changed, await Answer(model, request));
            request = request with { History = new(request.History) { paris, Said(back) } };
            const string cameBack = changed + " a:(live-3) u:(the zh)(live-n)";
            Assert.Equal(cameBack, await Answer(model, request));
            // The newer of the two notes counts: one who goes on needs no more.
            host.Languages["live-o"] = "zh";
            Assert.Equal(cameBack + " a:(live-3) u:(live-o)", await Answer(model, request with { History = new(request.History) { paris, Said(Clip(host, "live-o", null)) } }));

            // Also where the client has taken away the replies that told one.
            model.Forget(back);
            Assert.Equal(cameBack, await Answer(model, request with { LastReply = null }));

            // One who stays gets none once a reply was in their language, nor does one whose language nothing tells.
            model.Forget(back);
            host.Languages["live-n"] = "en";
            Assert.Equal(changed + " a:(live-3) u:(live-n)", await Answer(model, request with { LastReply = "Four of them." }));
            host.Languages["live-n"] = null;
            Assert.Equal(changed + " a:(live-3) u:(live-n)", await Answer(model, request));
        }
    }

    [Fact]
    public async Task ALanguageThatIsNamedOrSettledIsNotLookedFor()
    {
        var (host, model) = Hosted(transcribes: false, prompted: true);
        using (host)
        await using (model)
        {
            string clip = Clip(host, "live-r", null);
            host.Languages["live-r"] = "en";
            var changed = new RealtimeReplyRequest { History = new() { Said(clip) }, LastReply = "四个。" };
            var instructed = new List<ChatMessage> { new() { Role = "system", Content = "Be brief." }, Said(clip) };
            foreach (RealtimeReplyRequest request in new[]
            {
                changed with { Language = "zh" }, changed with { History = instructed }, changed with { Said = "The sky" }, changed with { LastReply = null }, changed with { LastReply = " " },
                changed with { History = Ask("Hello") },
            })
                await Answer(model, request);
            Assert.Empty(host.Told);
            Assert.Empty(host.Stopped);
            Assert.Equal("to s:Speak as I do. u:(the en)(live-r)", await Answer(model, changed));
            // A client's own conversation has the words.
            var own = new RealtimeReplyRequest { History = new() { new() { Role = "assistant", Content = "四个。" }, Said(clip) } };
            Assert.Equal("to s:Speak as I do. a:四个。 u:(the en)(live-r)", await Answer(model, own));
        }
        // One that only writes here hears its user all the same.
        var (quiet, writer) = Hosted(transcribes: false, prompted: true, mute: true);
        using (quiet)
        await using (writer)
        {
            quiet.Languages["live-t"] = "en";
            Assert.Empty(writer.Voices);
            Assert.Equal("to s:Speak as I do. u:(the en)(live-t)", await Answer(writer, new RealtimeReplyRequest { History = new() { Said(Clip(quiet, "live-t", null)) }, LastReply = "四个。" }));
        }
        // A model without such a prompt follows by itself, or not at all.
        var (other, plain) = Hosted(transcribes: false);
        using (other)
        await using (plain)
        {
            Assert.Equal("to u:(live-r)", await Answer(plain, new RealtimeReplyRequest { History = new() { Said("live-r.wav") }, LastReply = "四个。" }));
            Assert.Empty(other.Told);
        }
    }

    [Fact]
    public async Task AReplyThatNobodyWaitsForLooksForNoLanguage()
    {
        var log = new Warnings();
        var (host, model) = Hosted(transcribes: false, log: log, prompted: true);
        using (host)
        await using (model)
        {
            host.Telling = new TaskCompletionSource();
            using var stop = new CancellationTokenSource();
            var request = new RealtimeReplyRequest { History = new() { Said(Clip(host, "live-s", null)) }, LastReply = "四个。" };
            Task answer = Task.Run(async () =>
            {
                await foreach (ChatStreamUpdate _ in model.ReplyAsync(request, stop.Token)) { }
            });
            await Until(() => host.Told.Count == 1);
            stop.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => answer);
            await Until(() => host.Withdrawn == 1);
            Assert.Empty(log.Lines);
        }
    }

    [Fact]
    public async Task WhatIsSaidInALanguageTheModelAnswersByEarStaysSpeech()
    {
        var (host, model) = Hosted();
        await using (model)
        {
            host.Writing = new TaskCompletionSource();
            Task<string> answer = Answer(model, new RealtimeReplyRequest { History = new() { Said(Clip(host, "live-a", "Why is_ the sky blue?")) } });
            // The reply by ear is begun without waiting, and given once the language is known.
            await Until(() => host.Asked.Count == 1);
            await Task.Delay(30);
            Assert.False(answer.IsCompleted);
            host.Writing.SetResult();
            Assert.Equal("to u:(live-a)", await answer.WaitAsync(Patience));
            Assert.Equal("live-a/?", Assert.Single(host.Written));
            Assert.Empty(host.Stopped);

            // The next turn has it as it was, and only its own speech is new.
            Assert.Equal("to u:(live-a) a:Because. u:(live-b)", await Answer(model, new RealtimeReplyRequest
            {
                History = new() { Said(Path.Combine(Path.GetTempPath(), "live-a.wav")), new() { Role = "assistant", Content = "Because." }, Said(Clip(host, "live-b", "Really?")) }, LikelyLanguage = "en",
            }));
            Assert.Equal(new[] { "live-a/?", "live-b/?" }, host.Written);
        }
    }

    [Fact]
    public async Task WhatIsSaidInAnotherLanguageIsReadAsWords()
    {
        var (host, model) = Hosted();
        await using (model)
        {
            string first = Clip(host, "live-c", "一年有几个_季节？"), second = Clip(host, "live-d", "谢谢。"), third = Clip(host, "live-e", "And in English?");
            Assert.Equal("to u:一年有几个季节？", await Answer(model, new RealtimeReplyRequest { History = new() { Said(first) } }));
            // Nothing told the language: the reply by ear had begun, and no one heard of it.
            Assert.Equal(new[] { "u:(live-c)", "u:一年有几个季节？" }, host.Asked);
            Assert.Equal("u:(live-c)", Assert.Single(host.Stopped));
            Assert.Equal("zh", host.Requests[^1].LikelyLanguage);

            // In a conversation that is in Chinese the words come first.
            var history = new List<ChatMessage> { Said(first), new() { Role = "assistant", Content = "四个。" }, Said(second) };
            Assert.Equal("to u:一年有几个季节？ a:四个。 u:谢谢。", await Answer(model, new RealtimeReplyRequest { History = history, LikelyLanguage = "zh" }));
            Assert.Equal(3, host.Asked.Count);
            // The user speaks English again: that is answered by ear, and what was said before stays as it was.
            history.AddRange(new ChatMessage[] { new() { Role = "assistant", Content = "不客气。" }, Said(third) });
            Assert.Equal("to u:一年有几个季节？ a:四个。 u:谢谢。 a:不客气。 u:(live-e)", await Answer(model, new RealtimeReplyRequest { History = history, LikelyLanguage = "zh" }));
            Assert.Equal(4, host.Asked.Count);
            Assert.Equal(new[] { "live-c/?", "live-d/?", "live-e/?" }, host.Written);
            Assert.Single(host.Stopped);
            // The history the session gave is not changed.
            Assert.Equal(first, Assert.Single(history[0].AudioPaths));

            // The client asks for the same words: they are there already. In a language of its own naming they are not.
            Assert.Equal("一年有几个季节？", await Transcript(model, first, null));
            Assert.Equal(3, host.Written.Count);
            Assert.Equal("一年有几个季节？", await Transcript(model, first, "ja"));
            Assert.Equal("live-c/ja", host.Written[^1]);
        }
    }

    [Fact]
    public async Task TheLikeliestWordsAreWhatWasSaid()
    {
        var (host, model) = Hosted();
        await using (model)
        {
            // Asked for no language, the model writes the question in hangul.
            string clip = Clip(host, "live-j", "이면 여러 기절.");
            host.Others["live-j"] = new[] { new SpeechWriting("一年有几个季节？", -0.5), new SpeechWriting("今夜有几个季节？", -1.4) };
            Assert.Equal("to u:一年有几个季节？", await Answer(model, new RealtimeReplyRequest { History = new() { Said(clip) } }));
            Assert.Equal("一年有几个季节？", await Transcript(model, clip, null));

            // The client only wants the words: they are the likeliest too.
            string other = Clip(host, "live-k", "하하");
            host.Others["live-k"] = new[] { new SpeechWriting("哈哈，你真会聊天。", -1) };
            Assert.Equal("哈哈，你真会聊天。", await Transcript(model, other, null));
        }
    }

    [Theory]
    [InlineData(null, "to u:(live-m)")]
    [InlineData("en", "to u:(live-m)")]
    [InlineData("ja", "to u:(live-m)")]
    [InlineData("zh", "to u:More than今天天气怎么样？")]
    [InlineData("zh-TW", "to u:More than今天天气怎么样？")]
    public async Task TheLanguageTheUserSpeaksCountsForSomething(string likely, string answer)
    {
        var (host, model) = Hosted();
        await using (model)
        {
            string clip = Clip(host, "live-m", "More than今天天气怎么样？");
            host.Others["live-m"] = new[] { new SpeechWriting("More and Xin Tian Tianqi", -3.5) };
            Assert.Equal(answer, await Answer(model, new RealtimeReplyRequest { History = new() { Said(clip) }, LikelyLanguage = likely }));
            // Not for much: what is far likelier is what was said.
            string sure = Clip(host, "live-n", "怀");
            host.Others["live-n"] = new[] { new SpeechWriting("Why?", -0.1) };
            Assert.Equal("to u:(live-n)", await Answer(model, new RealtimeReplyRequest { History = new() { Said(sure) }, LikelyLanguage = likely }));
        }
    }

    [Theory]
    [InlineData("zh", "to u:你好。", "live-f/zh")]
    [InlineData("zh-CN", "to u:你好。", "live-f/zh-CN")]
    [InlineData("fr", "to u:(live-f)", null)]
    [InlineData("en", "to u:(live-f)", null)]
    public async Task ANamedLanguageSaysIt(string language, string answer, string written)
    {
        var (host, model) = Hosted();
        await using (model)
        {
            Assert.Equal(answer, await Answer(model, new RealtimeReplyRequest { History = new() { Said(Clip(host, "live-f", "你好。")) }, Language = language }));
            Assert.Single(host.Asked);
            Assert.Equal(written == null ? new string[0] : new[] { written }, host.Written);
        }
    }

    [Fact]
    public async Task WordsThatCannotBeHadLeaveTheSpeech()
    {
        var (host, model) = Hosted();
        await using (model)
        {
            string gone = Clip(host, "live-g", null), silent = Clip(host, "live-h", "");
            Assert.Equal("to u:(live-g)", await Answer(model, new RealtimeReplyRequest { History = new() { Said(gone) }, LikelyLanguage = "zh" }));
            Assert.Equal("to u:(live-h)", await Answer(model, new RealtimeReplyRequest { History = new() { Said(silent) }, Language = "zh" }));
            // They are asked for again when they are wanted again.
            host.Clips["live-g"] = "你好。";
            Assert.Equal("to u:你好。", await Answer(model, new RealtimeReplyRequest { History = new() { Said(gone) }, LikelyLanguage = "zh" }));
        }
    }

    /// <summary>A reply that was begun in a pause and dropped takes its clip with it: nobody writes that down any more, and nothing is
    /// logged about it.</summary>
    [Fact]
    public async Task AForgottenClipIsNotWrittenDown()
    {
        var log = new Warnings();
        var (host, model) = Hosted(log: log);
        await using (model)
        {
            host.Writing = new TaskCompletionSource();
            string dropped = Clip(host, "live-o", "你好。"), kept = Clip(host, "live-p", null);
            using var stop = new CancellationTokenSource();
            Task Asked(string clip, CancellationToken ct) => Task.Run(async () =>
            {
                await foreach (ChatStreamUpdate _ in model.ReplyAsync(new RealtimeReplyRequest { History = new() { Said(clip) } }, ct)) { }
            });
            Task early = Asked(dropped, stop.Token);
            await Until(() => host.Written.Count == 1);
            stop.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => early);
            Assert.Equal(0, host.Withdrawn);
            model.Forget(dropped);
            await Until(() => host.Withdrawn == 1);
            // One that is still wanted, and cannot be had, is another matter.
            Task answer = Asked(kept, CancellationToken.None);
            await Until(() => host.Written.Count == 2);
            host.Writing.SetResult();
            await answer;
            Assert.Contains("could not be written down", Assert.Single(log.Lines));
        }
    }

    private sealed class Warnings : ILogger
    {
        public ConcurrentQueue<string> Lines { get; } = new();

        public IDisposable BeginScope<TState>(TState state) where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => logLevel >= LogLevel.Warning;

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception exception, Func<TState, Exception, string> formatter)
        {
            if (IsEnabled(logLevel)) Lines.Enqueue(formatter(state, exception));
        }
    }

    /// <summary>One that only writes here reads the user's words all the same.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheWordsTellTheLanguageWhetherTheModelSpeaksOrNot(bool mute)
    {
        var (host, model) = Hosted(mute: mute);
        using (host)
        await using (model)
        {
            Assert.Equal(("zh", "ja", "en", null, null), (model.LanguageOf("你好。"), model.LanguageOf("こんにちは。"), model.LanguageOf("Hello."), model.LanguageOf("7 + 5?"), model.LanguageOf(" ")));
            Assert.Equal("to u:你好。", await Answer(model, new RealtimeReplyRequest { History = new() { Said(Clip(host, "live-j", "你好。")) } }));
        }
    }

    [Fact]
    public async Task AModelThatAnswersByEarIsNeverAskedToWrite()
    {
        var (host, model) = Hosted(transcribes: false);
        await using (model)
        {
            Assert.False(model.Transcribes);
            Assert.Equal("to u:(live-i)", await Answer(model, new RealtimeReplyRequest { History = new() { Said(Clip(host, "live-i", "你好。")) }, LikelyLanguage = "zh" }));
            Assert.Empty(host.Written);
            await Assert.ThrowsAsync<NotSupportedException>(() => Transcript(model, "live-i.wav", null));
        }
    }

    [Fact]
    public async Task AConversationEndsWithTheModelItBeganWith()
    {
        var (host, model) = Hosted();
        await using (model)
        {
            host.LoadModel(_path, null, "cpu");
            Assert.Throws<ModelUnloadedException>(() => { model.ReplyAsync(new RealtimeReplyRequest { History = Ask("Hello") }, default); });
        }
    }

    private static async Task<string> Transcript(HostedRealtimeModel model, string clip, string language)
    {
        var words = new StringBuilder();
        await foreach (string piece in model.TranscribeAsync(clip, new RealtimeTranscription { Language = language }, CancellationToken.None)) words.Append(piece);
        return words.ToString();
    }

    private static async Task Until(Func<bool> condition)
    {
        for (int i = 0; i < 3000 && !condition(); i++) await Task.Delay(10);
        Assert.True(condition());
    }
}
