// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Channels;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Sophon;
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
        /// <summary>What it writes, where that depends on the prompt: given all of that and what stands after its '»', the whole of the latter.</summary>
        public Func<string, string, string> Writes { get; init; }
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
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination)
        {
            MemoryMarshal.Cast<char, byte>(_fed.ToString(start, count).AsSpan()).CopyTo(destination);
            return true;
        }

        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source)
        {
            _fed.Length = start;
            _fed.Append(MemoryMarshal.Cast<byte, char>(source)[..count]);
            return true;
        }

        protected override float[] ForwardCore(int[] tokens)
        {
            foreach (int token in tokens) _fed.Append((char)token);
            string text = _fed.ToString(), said = text[(text.LastIndexOf('»') + 1)..];
            if (tokens.Length > 1) Prompts.Enqueue(text);
            var logits = new float[0x10000];
            logits[CharTokenizer.End] = 5;
            string script = Writes?.Invoke(text, said) ?? Script;
            logits[said.Length < script.Length && script.StartsWith(said, StringComparison.Ordinal) ? script[said.Length] : CharTokenizer.End] = 10;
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
        public string LanguageChangeNote(string language, bool instructed) => $"(the {language})";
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
        // (One that has ended does not end again.)
        public void EndPassage() { lock (_text) if (_text is { Length: > 0 } && _text[^1] != '|') _text.Append('|'); }
        public void Complete() => _audio.Writer.TryComplete();
        public bool IsWaiting => true;
        public void Dispose() => _audio.Writer.TryComplete();
    }

    private sealed class CharTokenizer(bool reasons = false) : ITokenizer
    {
        public const int End = 1;
        public const char Open = '\u0002', Close = '\u0003', Call = '\u0004';

        public string[] Vocab { get; } = Enumerable.Range(0, 0x10000).Select(i => i switch
        {
            End => "<|im_end|>",
            Open when reasons => "<think>",
            Close when reasons => "</think>",
            Call when reasons => "<tool_call>",
            _ => ((char)i).ToString(),
        }).ToArray();
        public int VocabSize => 0x10000;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { End };
        public bool IsEos(int id) => id == End;
        public int LookupToken(string token) => reasons && token is "<think>" or "</think>" or "<tool_call>" ? Array.IndexOf(Vocab, token) : -1;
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
        SpokenThoughtPolicy thought = null, Func<string, string, string> writes = null)
    {
        ScriptedSpeaker model = null;
        using var lifecycle = new ModelLifecycleService(NullLogger.Instance, (path, backend, tp, draft) =>
        {
            model = new ScriptedSpeaker(path, architecture)
            {
                Script = script, Writes = writes, Loaded = speaks, Prompted = spoken != null, SpokenThought = thought, Reasons = template?.Contains(CharTokenizer.Close) == true,
            };
            model.Config.ChatTemplate = template;
            return model;
        });
        lifecycle.LoadModel(_path, null, "cpu");
        using var host = new InferenceEngineHost(lifecycle, NullLogger.Instance)
        {
            SchedulerConfigOverride = new SchedulerConfig
            {
                BlockSize = 2, NumBlocks = 2048, MaxNumRunningSequences = 2, MaxNumBatchedTokens = 256, MaxPrefillChunkSize = 256, SoloPrefillChunkSize = 256,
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
        Assert.Equal("Let me check.|", Assert.Single(model.Spoken).Text);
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
    [InlineData("", true, "zh: one moment.|<call>")]
    [InlineData("\n", true, "zh: one moment.|<call>")]
    [InlineData("Let me see.", true, "Let me see.|<call>")]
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

    /// <summary>A reply that may call functions is written without a thought until its model asks for one, with a function that nobody else hears of:
    /// then a request thinks about what the user said, and the reply goes on from its words once there is a thought.</summary>
    [Theory]
    [InlineData(true, "")]
    [InlineData(true, "Let me think.")]
    [InlineData(false, "Let me think.")]
    public async Task AReplyThatMayCallFunctionsThinksWhenItsModelWantsTo(bool speaks, string before)
    {
        string open = CharTokenizer.Open.ToString(), close = CharTokenizer.Close.ToString();
        string template = "{%- if tools %}[{% for tool in tools %}{{- tool.function.name + ',' }}{%- endfor %}]{%- endif %}{%- for message in messages %}{{- message.role + ':' + message.content + ';' }}"
            + "{%- endfor %}{%- if add_generation_prompt %}{{- '»" + open + "\\n' }}{%- if not enable_thinking %}{{- '\\n" + close + "\\n\\n' }}{%- endif %}{%- endif %}";
        SpokenThoughtPolicy policy = SophonThoughts.Policy with
        {
            Opening = open + "\n", Closing = "\n" + close + "\n\n", ClosingToken = close, Facts = "Facts.", CallNotice = _ => "(A function is called.)",
        };
        const string thought = "Thirty-two rows of ten and a half dozen more make 326.";
        string Writes(string prompt, string said)
        {
            int closed = said.IndexOf(CharTokenizer.Close);
            if (closed < 0) return open + "\n" + thought + "\n" + close;
            while (++closed < said.Length && said[closed] == '\n') { }
            string so = said[..closed];
            return prompt.StartsWith("[get_weather,think,]", StringComparison.Ordinal) ? so + before + "<tool_call>\n{\"name\": \"think\", \"arguments\": {}}\n</tool_call>"
                : so + (before.Length > 0 ? before : "Let me count.") + (said.Contains(thought + "\n" + close) ? " There are 326 of them." : "");
        }
        // What the thought is told of the conversation, where there is something.
        string told = speaks ? null : " It is noon.\n";
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask("How many?"), Speaks = speaks, Tools = Weather, LikelyLanguage = "en", ReasoningInstructions = told },
            "", "qwen35", template: template, thought: policy, writes: Writes);

        string first = before.Length > 0 ? before : "Let me count.";
        Assert.Equal(first + " There are 326 of them.", Words(updates));
        Assert.DoesNotContain(updates, update => update.ParsedToolCalls is { Count: > 0 });
        Assert.Single(updates, update => update.Done);
        // (With the white space around it.)
        Assert.InRange(updates[^1].ReasoningTokens, thought.Length, thought.Length + 2);
        // What thinks and what speaks from the thought know nothing of functions.
        Assert.Contains(model.Prompts, prompt => prompt.TrimEnd('\n') == $"system:Facts.{(told == null ? "" : "\n\nIt is noon.")};user:How many?;»{open}");
        Assert.Contains($"user:How many?;»{open}\n[think-level: 1]\n{thought}\n{close}\n\n{first}", model.Prompts);
        // One that has said something is heard to the end of that. One that has not says first that it thinks.
        if (before.Length == 0) Assert.Contains($"user:How many?;»{open}\n[think-level: 1]\n{close}\n\nLet me", model.Prompts);
        else if (speaks) Assert.StartsWith(before + "|", Assert.Single(model.Spoken).Text);
    }

    /// <summary>What has been thought about may still have to be done: where the model would call a function then, the reply goes on as one that can. It does not
    /// think again.</summary>
    [Theory]
    [InlineData(true, " That makes two days.", "get_weather", "Let me count. That makes two days.", 1)]
    [InlineData(false, " That makes two days.", "get_weather", "Let me count. That makes two days.", 1)]
    [InlineData(true, "", "get_weather", "Let me count.", 1)]
    [InlineData(false, "", "get_weather", "Let me count.", 1)]
    [InlineData(true, " That makes two days.", "think", "Let me count. That makes two days.", 0)]
    public async Task WhatWasThoughtAboutMayStillCallAFunction(bool speaks, string answer, string function, string expected, int calls)
    {
        string open = CharTokenizer.Open.ToString(), close = CharTokenizer.Close.ToString();
        string template = "{%- if tools %}[{% for tool in tools %}{{- tool.function.name + ',' }}{%- endfor %}]{%- endif %}{%- for message in messages %}{{- message.role + ':' + message.content + ';' }}"
            + "{%- endfor %}{%- if add_generation_prompt %}{{- '»" + open + "\\n' }}{%- if not enable_thinking %}{{- '\\n" + close + "\\n\\n' }}{%- endif %}{%- endif %}";
        SpokenThoughtPolicy policy = SophonThoughts.Policy with
        {
            Opening = open + "\n", Closing = "\n" + close + "\n\n", ClosingToken = close, Facts = "Facts.", CallNotice = _ => "(A function is called.)",
        };
        const string thought = "Today is the thirtieth.", first = "Let me count.";
        static string Call(string name) => CharTokenizer.Call + "\n{\"name\": \"" + name + "\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        bool hasThought = false;
        string Writes(string prompt, string said)
        {
            int closed = said.IndexOf(CharTokenizer.Close);
            if (closed < 0) return open + "\n" + thought + "\n" + close;
            while (++closed < said.Length && said[closed] == '\n') { }
            string so = said[..closed];
            if (prompt.StartsWith("[get_weather,think,]", StringComparison.Ordinal)) return so + first + (hasThought ? answer + Call(function) : Call("think"));
            // One that knows the thought would call the function.
            if (!said.Contains(thought + "\n" + close, StringComparison.Ordinal)) return so + first;
            hasThought = true;
            return so + first + answer + Call(function);
        }
        var (model, updates) = await Reply(new RealtimeReplyRequest { History = Ask("How many?"), Speaks = speaks, Tools = Weather, LikelyLanguage = "en" }, "", "qwen35",
            template: template, thought: policy, writes: Writes);

        Assert.Equal(expected, Words(updates));
        Assert.Equal(Enumerable.Repeat("get_weather", calls), updates.SelectMany(update => update.ParsedToolCalls ?? new List<ToolCall>()).Select(call => call.Name));
        Assert.Single(updates, update => update.Done);
        Assert.InRange(updates[^1].ReasoningTokens, thought.Length, thought.Length + 2);
        if (speaks) Assert.DoesNotContain("tool_call", Assert.Single(model.Spoken).Text);
    }

    [Fact]
    public async Task WhatACallBringsComesBeforeAThought()
    {
        static ToolCall Call(string name) => new() { Name = name, Arguments = new() };
        static async IAsyncEnumerable<ChatStreamUpdate> Told(params ChatStreamUpdate[] updates)
        {
            foreach (ChatStreamUpdate update in updates) yield return update;
            await Task.CompletedTask;
        }
        static ChatStreamUpdate Calls(params string[] names) => ChatStreamUpdate.Parsed(null, null, names.Select(Call).ToList());
        async Task<string> All(params ChatStreamUpdate[] updates)
        {
            var told = new StringBuilder();
            await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Told(updates), new SpokenThoughtPolicy { ThinkFunction = new ToolFunction { Name = "think" } },
                new RealtimeReplyRequest { History = Ask("What?") }, said => Told(ChatStreamUpdate.Parsed($"(thinks after '{said}')", null, null)), CancellationToken.None))
                told.Append(update.Piece).AppendJoin("", (update.ParsedToolCalls ?? Array.Empty<ToolCall>()).Select(call => $"<{call.Name}>"));
            return told.ToString();
        }
        ChatStreamUpdate Says(string words) => ChatStreamUpdate.Parsed(words, null, null);

        Assert.Equal("Well, so.(thinks after 'Well, so.')", await All(Says("Well,"), Says(" so."), Calls("think"), Says("never said")));
        Assert.Equal("(thinks after '')", await All(Calls("think", "look_up")));
        Assert.Equal("Well.<look_up> There.", await All(Says("Well."), Calls("look_up", "think"), Says(" There.")));
        Assert.Equal("Well.<look_up>", await All(Says("Well."), Calls("look_up"), Calls("think")));
        Assert.Equal("Well.", await All(Says("Well.")));

        // The client's own function of that name is the client's.
        var policy = new SpokenThoughtPolicy { ThinkFunction = new ToolFunction { Name = "think" } };
        Assert.Equal(new[] { "get_weather", "think" }, ChatGenerationPipeline.FunctionsOf(Weather, policy).Select(tool => tool.Name));
        Assert.Single(Weather);
        var own = new List<ToolFunction> { new() { Name = "think" } };
        Assert.Same(own, ChatGenerationPipeline.FunctionsOf(own, policy));
        Assert.Same(Weather, ChatGenerationPipeline.FunctionsOf(Weather, new SpokenThoughtPolicy()));
        Assert.Same(Weather, ChatGenerationPipeline.FunctionsOf(Weather, null));
    }

    /// <summary>A reply that goes on and on after its first sentence explains something: it is thought about from there on, though its model has not
    /// asked for that. What it said after that sentence nobody has heard.</summary>
    [Theory]
    // It ends soon, or was a word ahead of a call.
    [InlineData("user", null, "It is a quarter past eight now.| Shall I| go on?", "It is a quarter past eight now. Shall I go on?")]
    [InlineData("user", null, "I will do that for you.| It takes a while.|<look_up>", "I will do that for you. It takes a while.<look_up>")]
    [InlineData("user", null, "On it. I will fill in three apples and the name, submit the order,| then tell you its number.|<look_up>",
        "On it. I will fill in three apples and the name, submit the order, then tell you its number.<look_up>")]
    // It explains.
    [InlineData("user", null, "Let us trace the chain of statements.| If the last one tells the truth, then the one before him lies,| which means that the one before that tells the truth as well, and so the| first one does.| So yes.",
        "Let us trace the chain of statements.(thinks after 'Let us trace the chain of statements.')")]
    [InlineData("user", null, "我们一步一步来看这个问题吧。|如果最后一个人说的是真话，|那么前面那个人说的就是假话，|所以第一个人说的也是假话，因此答案就是，|是的。",
        "我们一步一步来看这个问题吧。(thinks after '我们一步一步来看这个问题吧。')")]
    // It goes on after the user has hummed: from a sentence, and from an explanation.
    [InlineData("user", "Let us trace the chain of statements.", " If the last one tells the truth, then the one before him lies,| which means that the one before that tells the truth as well, and so the| first one does.| So yes.", "(thinks after '')")]
    [InlineData("user", "Let us trace the chain of statements. If the last one tells the truth, then the one before him lies, which means that the one before that tells the truth, and so the first", " one does.", "(thinks after '')")]
    // What came of a function is told as it is.
    [InlineData("tool", null, "Here is what I have found out for you.| It rains in the morning, and in the| afternoon the sun comes out,| with some wind from the west.",
        "Here is what I have found out for you. It rains in the morning, and in the afternoon the sun comes out, with some wind from the west.")]
    public async Task AnExplanationIsThoughtAboutThoughItsModelDidNotAsk(string role, string before, string pieces, string expected)
    {
        static async IAsyncEnumerable<ChatStreamUpdate> Told(IEnumerable<ChatStreamUpdate> updates)
        {
            foreach (ChatStreamUpdate update in updates) yield return update;
            await Task.CompletedTask;
        }
        var request = new RealtimeReplyRequest { History = [.. Ask("Is it so?"), new ChatMessage { Role = role, Content = "It is so." }], Said = before };
        IEnumerable<ChatStreamUpdate> reply = pieces.Split('|').Select(piece => piece[0] == '<'
            ? ChatStreamUpdate.Parsed(null, null, [new ToolCall { Name = piece.Trim('<', '>'), Arguments = new() }]) : ChatStreamUpdate.Parsed(piece, null, null))
            .Append(new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos"));
        var told = new StringBuilder();
        int ends = 0;
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Told(reply), SophonThoughts.Policy, request,
            said => Told([ChatStreamUpdate.Parsed($"(thinks after '{said}')", null, null), new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos")]), CancellationToken.None))
        {
            told.Append(update.Piece).AppendJoin("", (update.ParsedToolCalls ?? Array.Empty<ToolCall>()).Select(call => $"<{call.Name}>"));
            if (update.Done) ends++;
        }
        Assert.Equal(expected, told.ToString());
        Assert.Equal(1, ends);
    }

    /// <summary>Speech is made of a word once the next one is known. Where the words after a sentence wait it is told that nothing follows, or it would stand still in
    /// the middle of the last one.</summary>
    [Theory]
    [InlineData("It| is| a| quarter| past| eight| now|.| Shall| I| go| on|?", "It is a quarter past eight now.| Shall I go on?")]
    [InlineData("It| is| a| quarter| past| eight| now|.", "It is a quarter past eight now.")]
    [InlineData("为什么|电脑|从来|不会|感冒|？|因为它|有太多|窗口|了|。", "为什么电脑从来不会感冒？|因为它有太多窗口了。")]
    // (That is no sentence's end.)
    [InlineData("The| ratio| that| you| want| is| 3|.|14|159|,| or| so|.| Is| that| enough|?", "The ratio that you want is 3.14159, or so.| Is that enough?")]
    [InlineData("I| will| do| that| for| you|.| It| takes| a| while|.|<look_up>", "I will do that for you.| It takes a while.<look_up>")]
    [InlineData("On| it|.| Now| I| have| to| look| up| what| it| costs|.|\n\n|<look_up>", "On it. Now I have to look up what it costs.|\n\n<look_up>")]
    // It is thought about from there on.
    [InlineData("我们一步|一步来看|这个问题吧|。|如果最后一个人说的是真话，|那么前面那个人说的就是假话，|所以第一个人说的也是假话，因此答案就是，|是的。",
        "我们一步一步来看这个问题吧。|(thinks after '我们一步一步来看这个问题吧。')")]
    // From what is no sentence by its length, or ends in a comma, as well.
    [InlineData("I'll| work| that| out|.| So| the| answer| is| 4|.", "I'll work that out.|(thinks after 'I'll work that out.')")]
    [InlineData("I'll| work| that| out|.", "I'll work that out.|(thinks after 'I'll work that out.')")]
    [InlineData("让我|算一下|具体|时长|。|从现在|算起", "让我算一下具体时长。|(thinks after '让我算一下具体时长。')")]
    [InlineData("我来|算一下|，|12|减|5", "我来算一下，|(thinks after '我来算一下，')")]
    public async Task ASentenceIsSaidToItsEndWhereTheNextOneWaits(string pieces, string expected)
    {
        async IAsyncEnumerable<ChatStreamUpdate> Told(IEnumerable<ChatStreamUpdate> updates)
        {
            foreach (ChatStreamUpdate update in updates) yield return update;
            await Task.CompletedTask;
        }
        IEnumerable<ChatStreamUpdate> reply = pieces.Split('|').Select(piece => piece[0] == '<'
            ? ChatStreamUpdate.Parsed(null, null, [new ToolCall { Name = piece.Trim('<', '>'), Arguments = new() }]) : ChatStreamUpdate.Parsed(piece, null, null))
            .Append(new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos"));
        var told = new StringBuilder();
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Told(reply), SophonThoughts.Policy, new RealtimeReplyRequest { History = Ask("Is it so?") },
            said => Told([ChatStreamUpdate.Parsed($"(thinks after '{said}')", null, null), new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos")]), CancellationToken.None,
            () => told.Append('|')))
            told.Append(update.Piece).AppendJoin("", (update.ParsedToolCalls ?? Array.Empty<ToolCall>()).Select(call => $"<{call.Name}>"));
        Assert.Equal(expected, told.ToString());
    }

    /// <summary>Those that waited are given once a call opens: they do not answer. A guess that is all it has said waits until the function has its name: that may be the
    /// one with which it thinks.</summary>
    [Theory]
    [InlineData("It| is| done|,| all| three| files|.|<...>", "It is done, all three files.|")]
    [InlineData("Three| files|.|<...>", "")]
    [InlineData("Three| files|.|<...>|<look_up...>", "Three files.")]
    public async Task WordsThatWaitedAreGivenOnceACallOpens(string pieces, string expected)
    {
        async IAsyncEnumerable<ChatStreamUpdate> Told()
        {
            foreach (string piece in pieces.Split('|'))
                yield return piece[0] == '<' ? ChatStreamUpdate.ToolProgress("writing", piece == "<...>" ? null : piece.Trim('<', '>', '.')) : ChatStreamUpdate.Parsed(piece, null, null);
            await Task.CompletedTask;
        }
        var told = new StringBuilder();
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Told(), SophonThoughts.Policy, new RealtimeReplyRequest { History = Ask(""), TurnSeconds = 9 },
            said => throw new InvalidOperationException(said), CancellationToken.None, () => told.Append('|')))
            told.Append(update.Piece);
        Assert.Equal(expected.TrimEnd('|'), told.ToString());
    }

    /// <summary>A reply whose words only announce what it was to give goes on from there, once: with that, or with the call that brings it. Its model is asked where the reply ends by
    /// itself and has called nothing, and its words are said to their end meanwhile.</summary>
    [Theory]
    [InlineData("I'll| tell| you| one|.", "eos", true, "\n\n|Two| men| walk| into| a| bar|.", "I'll tell you one.|\n\nTwo men walk into a bar.", 1)]
    [InlineData("I'll| look| that| up|.", "eos", true, "<...>|<look_up>", "I'll look that up.|<look_up>", 1)]
    [InlineData("It| is| Paris|.", "eos", false, "No", "It is Paris.|", 1)]
    [InlineData("I'll| look| that| up|.|<...>|<look_up>", "eos", true, "No", "I'll look that up.<look_up>", 0)]
    [InlineData("I'll| tell| you", "max_tokens", true, "No", "I'll tell you", 0)]
    public async Task AReplyGivesWhatItAnnounces(string pieces, string finish, bool announces, string more, string expected, int asked)
    {
        static async IAsyncEnumerable<ChatStreamUpdate> Told(string pieces, string finish)
        {
            foreach (string piece in pieces.Split('|'))
                yield return piece == "<...>" ? ChatStreamUpdate.ToolProgress("writing", "look_up")
                    : piece[0] == '<' ? ChatStreamUpdate.Parsed(null, null, [new ToolCall { Name = piece.Trim('<', '>'), Arguments = new() }]) : ChatStreamUpdate.Parsed(piece, null, null);
            await Task.CompletedTask;
            yield return new ChatStreamUpdate("", true, 1, 7, 0, 0, 0, 0, finish);
        }
        var told = new StringBuilder();
        var asks = new List<string>();
        var ends = new List<ChatStreamUpdate>();
        string whole = pieces.Replace("|", "");
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.InFullAsync(Told(pieces, finish), words =>
            {
                asks.Add(words);
                return Task.FromResult(announces);
            }, words =>
            {
                Assert.Equal(whole, words);
                return Told(more, "eos");
            }, () => told.Append('|'), CancellationToken.None))
        {
            told.Append(update.Piece).AppendJoin("", (update.ParsedToolCalls ?? Array.Empty<ToolCall>()).Select(call => $"<{call.Name}>"));
            if (update.Done) ends.Add(update);
        }
        Assert.Equal(expected, told.ToString());
        Assert.Equal(Enumerable.Repeat(whole, asked), asks);
        Assert.Equal((finish, asked > 0 && announces ? 14 : 7), (Assert.Single(ends).FinishReason, ends[0].EvalTokens));
    }

    /// <summary>A number in a short reply waits for what its model says of it. Once that is known the reply's words are all said to their end, and only then is its model asked
    /// whether there were to be more.</summary>
    [Theory]
    [InlineData("There| are| 8| planets|.", 0.3, "There are 8 planets.|?")]
    [InlineData("There| are| 8| planets|.", 0.9, "There are|(thinks after 'There are')")]
    [InlineData("It| is| 8|.", 0.7, "It is 8.|?")]
    [InlineData("It| is| so|.", 0.9, "It is so.|?")]
    public async Task AShortAnswerWithANumberIsSaidInOnePiece(string pieces, double workedOut, string expected)
    {
        var told = new StringBuilder();
        var over = new TaskCompletionSource();
        async IAsyncEnumerable<ChatStreamUpdate> Written()
        {
            foreach (string piece in pieces.Split('|')) yield return ChatStreamUpdate.Parsed(piece, null, null);
            await Task.CompletedTask;
            over.TrySetResult();
            yield return new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos");
        }
        static async IAsyncEnumerable<ChatStreamUpdate> Thinking(string said)
        {
            await Task.CompletedTask;
            yield return ChatStreamUpdate.Parsed($"(thinks after '{said}')", null, null);
        }
        IAsyncEnumerable<ChatStreamUpdate> whole = ChatGenerationPipeline.InFullAsync(Written(), _ =>
        {
            told.Append('?');
            return Task.FromResult(false);
        }, _ => throw new InvalidOperationException("It is whole."), () => told.Append('|'), CancellationToken.None);
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(whole, SophonThoughts.Policy, new RealtimeReplyRequest { History = Ask("How many?"), TurnSeconds = 2 },
            Thinking, CancellationToken.None, () => told.Append('|'), async _ =>
            {
                await over.Task;
                return workedOut;
            }))
            told.Append(update.Piece);
        Assert.Equal(expected, told.ToString());
    }

    /// <summary>The point of a number is not the end of its sentence, when its model is known to have nothing to work out just then.</summary>
    [Fact]
    public async Task ANumberIsNotSaidInTwoPieces()
    {
        static async IAsyncEnumerable<ChatStreamUpdate> Written()
        {
            foreach (string piece in "Pi is exactly or nearly| 3|.|14|.| It| goes| on|.".Split('|')) yield return ChatStreamUpdate.Parsed(piece, null, null);
            await Task.CompletedTask;
            yield return new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos");
        }
        var told = new StringBuilder();
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Written(), SophonThoughts.Policy, new RealtimeReplyRequest { History = Ask("What is pi?"), TurnSeconds = 2 },
            said => throw new InvalidOperationException(said), CancellationToken.None, () => told.Append('|'), _ => Task.FromResult(0.7)))
            told.Append(update.Piece);
        Assert.Equal("Pi is exactly or nearly 3.14.| It goes on.", told.ToString());
    }

    /// <summary>What goes on does not end before it has said something, and a line of its own is nothing.</summary>
    [Fact]
    public void WhatMustGoOnDoesNotEndAtOnce()
    {
        var tokenizer = new Letters("\n", "a", "<end>", "<call>");
        foreach ((int call, string expected) in new[] { (-1, "3"), (3, "0 1 -") })
        {
            using ISequenceStepDriver driver = new ChatGenerationPipeline.NotOverYet(tokenizer, call);
            var drawn = new List<string>();
            for (int step = 0; step < 3; step++)
            {
                // (The end is likeliest, then a call, a new line and a letter; the line only once.)
                float[] logits = [step == 0 ? 1 : -9, 0, 3, 2];
                DriverSlot slot = driver.Next(logits, null, () => Array.IndexOf(logits, logits.Max()));
                drawn.Add(slot.IsStop ? "-" : slot.Token.ToString());
                if (slot.IsStop || call < 0) break;
            }
            Assert.Equal(expected, string.Join(' ', drawn));
        }
    }

    private sealed class Letters(params string[] tokens) : ITokenizer
    {
        public string[] Vocab => tokens;
        public int VocabSize => tokens.Length;
        public int BosTokenId => -1;
        public int[] EosTokenIds => [2];
        public List<int> Encode(string text, bool addSpecial = true) => throw new NotSupportedException();
        public string Decode(List<int> ids) => string.Concat(ids.Select(id => tokens[id]));
        public void AppendTokenBytes(int tokenId, List<byte> buffer) => buffer.AddRange(Encoding.UTF8.GetBytes(tokens[tokenId]));
        public bool IsEos(int tokenId) => tokenId == 2;
        public int LookupToken(string tokenStr) => Array.IndexOf(tokens, tokenStr);
    }

    /// <summary>So are the words before a call once it opens: which function it calls takes its model a while to write.</summary>
    [Fact]
    public async Task TheWordsBeforeACallAreSaidToTheirEndOnceItOpens()
    {
        string[] pieces = { "Let", " me", " see.", "<tool_call>", "\n{\"name\": \"", "get_weather", "\", \"arguments\": {}}\n</tool_call>" };
        var told = new StringBuilder();
        async IAsyncEnumerable<ChatStreamUpdate> Written()
        {
            foreach (string piece in pieces)
            {
                told.Append($"({Array.IndexOf(pieces, piece)})");
                yield return ChatStreamUpdate.Text(piece);
            }
            await Task.CompletedTask;
            yield return new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos");
        }
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.TellCallsApartAsync(Written(), "qwen35", Weather, CancellationToken.None, () => told.Append('|')))
            told.Append(update.Piece).AppendJoin("", (update.ParsedToolCalls ?? Array.Empty<ToolCall>()).Select(call => $"<{call.Name}>"));
        Assert.StartsWith("(0)Let(1) me(2) see.(3)|(4)(5)", told.ToString());
        Assert.Contains("(6)<get_weather>", told.ToString());
    }

    /// <summary>What an answer to a long question concludes in its first sentence, and the result of any sum, is a guess where its model has not thought about it. The
    /// words ahead of a call are none.</summary>
    [Theory]
    // It took long to ask.
    [InlineData(9, "You| have| 5| musical| instruments|.", "(thinks after '')")]
    [InlineData(9, "No|,| you| end| up| elsewhere|.| Is| there| more|?", "(thinks after '')")]
    [InlineData(9, "Looking| at| your| list|,| you| have| 5|.", "Looking at your list, you(thinks after 'Looking at your list, you')")]
    [InlineData(9, "I| like| them| all|,| and| the| violin| most|.", "I like them all, and the violin most.")]
    [InlineData(9, "I| will| put| three| files| in| it|.|<...>|<look_up>", "I will put three files in it.<look_up>")]
    [InlineData(9, "I| will| count| those| seven| things| for| you|.|<think>", "I will count those seven things for you.(thinks after 'I will count those seven things for you.')")]
    [InlineData(9, "Seven|.|<think>", "(thinks after '')")]
    [InlineData(9, "Seven|.|<...>|<look_up>", "Seven.<look_up>")]
    // (What it is about to do is no conclusion. What it says after that may be one.)
    [InlineData(9, "I|'ll| put| the| three| files| in| it|.", "I'll put the three files in it.")]
    [InlineData(9, "On| it|.| I| will| fill| in| three| apples| and| the| name|.", "On it. I will fill in three apples and the name.")]
    [InlineData(9, "我来|介绍|一下|这|三个|数|。", "我来介绍一下这三个数。")]
    [InlineData(9, "我来|算|一下|，|一共|三个|。", "我来算一下，(thinks after '我来算一下，')")]
    [InlineData(9, "I| think| it| is| three|.", "I think it(thinks after 'I think it')")]
    // It did not.
    [InlineData(3, "You| have| 5| musical| instruments|.", "You have 5 musical instruments.")]
    [InlineData(3, "It's| 9|:44| PM|.", "It's 9:44 PM.")]
    [InlineData(3, "327|加|48|等于|375|。", "(thinks after '')")]
    [InlineData(3, "Sure|,| 23| times| 17| is| 391|.", "Sure, 23(thinks after 'Sure, 23')")]
    [InlineData(3, "I| told| you| 3| times| already|.", "I told you 3 times already.")]
    // It says that it has worked it out.
    [InlineData(3, "I'll| work| that| out| for| you|.| I'm| still| thinking|.| So| the| answer| is| Friday|.", "I'll work that out for you.(thinks after 'I'll work that out for you.')")]
    [InlineData(3, "我来|算一下|。|  所以|答案|是|43|天|。", "我来算一下。(thinks after '我来算一下。')")]
    [InlineData(3, "So| the| answer| is| 43| days|.", "(thinks after '')")]
    [InlineData(3, "So| the| answers| are| in| the| file|.", "So the answers are in the file.")]
    // It says that it works it out, and then does not.
    [InlineData(3, "I'll| work| that| out| for| you|.| It| will| be| in| February|.", "I'll work that out for you.(thinks after 'I'll work that out for you.')")]
    [InlineData(3, "Sure|,| let| me| think|.| It| rains|.", "Sure, let me think.(thinks after 'Sure, let me think.')")]
    [InlineData(3, "我来|算一下|。| 离|那天|还有|四十三天|。", "我来算一下。(thinks after '我来算一下。')")]
    [InlineData(3, "我来|算|一下|这|三个|数|。", "我来算一下这三个数。(thinks after '我来算一下这三个数。')")]
    [InlineData(3, "I'll| work| out| 1|,|250| over| 2|.|5|.| 480|.", "I'll work out 1,250 over 2.5.(thinks after 'I'll work out 1,250 over 2.5.')")]
    [InlineData(3, "I'll| work| that| out| for| you|.|\n\n|<look_up>", "I'll work that out for you.\n\n<look_up>")]
    [InlineData(3, "I'll| work| that| out| for| you|.|<think>", "I'll work that out for you.(thinks after 'I'll work that out for you.')")]
    [InlineData(3, "我来|处理|一下|。| 请|稍等|。|<look_up>", "我来处理一下。 请稍等。<look_up>")]
    [InlineData(3, "Let| me| tell| you| one|.| Two| men| walk| into| a| bar|.", "Let me tell you one. Two men walk into a bar.")]
    [InlineData(3, "I| see|.| So| the| answer|er| was| you|.| So| the| answer", "I see. So the answerer was you. So the answer")]
    [InlineData(3, "There| are| 3", "There are 3")]
    public async Task AGuessIsThoughtAboutBeforeItIsSaid(double seconds, string pieces, string expected)
    {
        static async IAsyncEnumerable<ChatStreamUpdate> Told(IEnumerable<ChatStreamUpdate> updates)
        {
            foreach (ChatStreamUpdate update in updates) yield return update;
            await Task.CompletedTask;
        }
        IEnumerable<ChatStreamUpdate> reply = pieces.Split('|').Select(piece => piece == "<...>" ? ChatStreamUpdate.ToolProgress("writing", "look_up")
            : piece[0] == '<' ? ChatStreamUpdate.Parsed(null, null, [new ToolCall { Name = piece.Trim('<', '>'), Arguments = new() }]) : ChatStreamUpdate.Parsed(piece, null, null))
            .Append(new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos"));
        async Task<(string Told, int Ends)> All(RealtimeReplyRequest request)
        {
            var told = new StringBuilder();
            int ends = 0;
            await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Told(reply), SophonThoughts.Policy, request,
                said => Told([ChatStreamUpdate.Parsed($"(thinks after '{said}')", null, null), new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos")]), CancellationToken.None))
            {
                Assert.Null(update.ToolProgressPhase);
                told.Append(update.Piece).AppendJoin("", (update.ParsedToolCalls ?? Array.Empty<ToolCall>()).Select(call => $"<{call.Name}>"));
                if (update.Done) ends++;
            }
            return (told.ToString(), ends);
        }
        Assert.Equal((expected, 1), await All(new RealtimeReplyRequest { History = Ask(""), TurnSeconds = seconds }));
        // (A note beside it says in which language it is.)
        List<ChatMessage> noted = Ask(string.Concat(Enumerable.Repeat("The user speaks English now. ", 9)));
        noted[^1].AudioPaths = ["question.wav"];
        Assert.Equal((expected, 1), await All(new RealtimeReplyRequest { History = noted, TurnSeconds = seconds }));
        // What is typed is as long as it would take to say.
        if (seconds > 6) Assert.Equal((expected, 1), await All(new RealtimeReplyRequest { History = Ask(string.Concat(Enumerable.Repeat("I have a piano, a violin and a drum. ", 4))) }));
        // What came of a function is told as it is.
        List<ChatMessage> results = [.. Ask(""), new ChatMessage { Role = "tool", Content = "5" }];
        if (!pieces.Contains('<')) Assert.Equal((pieces.Replace("|", ""), 1), await All(new RealtimeReplyRequest { History = results, TurnSeconds = seconds }));
    }

    /// <summary>That it goes on for long, or answers a long question at once, or any with a number, is only a cause to ask whether there was anything to work out. Its model is asked once
    /// the reply does; if there was not, all of it is given as it comes. Where it shows that it works something out nobody is asked.</summary>
    [Theory]
    [InlineData(3, true, "Once upon a time there was a fox.| He counted| the stars every night, until one of them fell into the lake behind the hill,| and that was the 7th of them.| It shone on.|",
        "Once upon a time there was a fox. He counted the stars every night, until one of them fell into the lake behind the hill, and that was the 7th of them. It shone on.", 1)]
    [InlineData(3, false, "Once upon a time there was a fox.| He counted| the stars every night, until one of them fell into the lake behind the hill, and it was cold, and it was dark, and it was late, and he was all alone out there,|| and that was the 7th.",
        "Once upon a time there was a fox.(thinks after 'Once upon a time there was a fox.')", 1)]
    // It ends before that, or calls something: it is given either way.
    [InlineData(3, false, "It is raining in Paris now.| Shall I| go on?", "It is raining in Paris now. Shall I go on?", 1)]
    [InlineData(3, false, "I will do that for you.| It takes a while.|<look_up>", "I will do that for you. It takes a while.<look_up>", 1)]
    // The question took long.
    [InlineData(9, true, "There| are| 3| ways| to| do| that|.| The| first| is| yours|.", "There are 3 ways to do that. The first is yours.", 1)]
    [InlineData(9, false, "There| are| 3| ways| to| do| that|.| The| first| is| yours|.", "(thinks after '')", 1)]
    [InlineData(9, true, "Three|.", "Three.", 1)]
    // The answer is a number.
    [InlineData(3, true, "You| have| 5| instruments|.", "You have 5 instruments.", 1)]
    [InlineData(3, false, "You| have| 5| instruments|.", "You have(thinks after 'You have')", 1)]
    [InlineData(3, true, "一共|是|十|四|块|。", "一共是十四块。", 1)]
    [InlineData(3, false, "一共|是|十|四|块|。", "一共是(thinks after '一共是')", 1)]
    [InlineData(3, false, "Nine| to| five|.|<think>", "(thinks after '')", 1)]
    // (What it is about to do is none.)
    [InlineData(3, false, "I'll| set| that| for| 5| minutes|.|<look_up>", "I'll set that for 5 minutes.<look_up>", 0)]
    // One sentence, or nothing but a call: nobody asks.
    [InlineData(3, false, "It is raining in Paris now.", "It is raining in Paris now.", 0)]
    [InlineData(3, false, "Let me look that up for you.|<look_up>", "Let me look that up for you.<look_up>", 0)]
    [InlineData(3, true, "|<think>", "(thinks after '')", 0)]
    // It works something out.
    [InlineData(3, true, "327|加|48|等于|375|。", "(thinks after '')", 0)]
    [InlineData(3, true, "I'll| work| that| out|.| So| the| answer| is| 4|.", "I'll work that out.(thinks after 'I'll work that out.')", 0)]
    public Task ItsModelIsAskedWhetherAnAnswerHadToBeThoughtAbout(double seconds, bool told, string pieces, string expected, int asked) => IsAskedAsync(seconds, told ? 0 : 1, pieces, expected, asked);

    /// <summary>A number is there already, and most of them are right: it waits for a thought only if the model is quite sure. What is explained after it still does.</summary>
    [Theory]
    [InlineData(3, "You| have| 5| instruments|.", "You have 5 instruments.")]
    [InlineData(3, "You| have| 5| instruments|.| Shall| I| go| on|?", "You have 5 instruments. Shall I go on?")]
    [InlineData(3, "There| are| 3| of| them| in| all|.| He counted them every night, until one of them fell into the lake behind the hill, and it was cold, and it was dark, and it was late, and he was all alone out there,|| and that",
        "There are 3 of them in all.(thinks after 'There are 3 of them in all.')")]
    // The question took long.
    [InlineData(9, "You| have| 5| instruments|.", "(thinks after '')")]
    public Task ANumberNeedsASurerModelToWait(double seconds, string pieces, string expected)
        => IsAskedAsync(seconds, (SophonThoughts.Policy.Judgement.Least + SophonThoughts.Policy.LeastForNumber) / 2, pieces, expected, 1);

    private static async Task IsAskedAsync(double seconds, double workedOut, string pieces, string expected, int asked)
    {
        foreach (bool atOnce in new[] { true, false })
        {
            int asks = 0;
            var answered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            async IAsyncEnumerable<ChatStreamUpdate> Reply()
            {
                foreach (string piece in pieces.Split('|'))
                {
                    if (piece.Length > 0 && piece[0] == '<') yield return ChatStreamUpdate.Parsed(null, null, [new ToolCall { Name = piece.Trim('<', '>'), Arguments = new() }]);
                    else yield return ChatStreamUpdate.Parsed(piece, null, null);
                }
                // (Only one that gives cause to waits for the answer.)
                answered.TrySetResult(true);
                await Task.CompletedTask;
                yield return new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos");
            }
            static async IAsyncEnumerable<ChatStreamUpdate> Thinking(string said)
            {
                yield return ChatStreamUpdate.Parsed($"(thinks after '{said}')", null, null);
                await Task.CompletedTask;
                yield return new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos");
            }
            var given = new StringBuilder();
            int ends = 0;
            await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Reply(), SophonThoughts.Policy, new RealtimeReplyRequest { History = Ask("Is it so?"), TurnSeconds = seconds },
                Thinking, CancellationToken.None, judge: async stop =>
                {
                    asks++;
                    if (!atOnce) await Task.WhenAny(answered.Task, Task.Delay(50, stop));
                    return workedOut;
                }))
            {
                given.Append(update.Piece).AppendJoin("", (update.ParsedToolCalls ?? Array.Empty<ToolCall>()).Select(call => $"<{call.Name}>"));
                if (update.Done) ends++;
            }
            Assert.Equal((expected, 1, asked), (given.ToString(), ends, asks));
        }
    }

    /// <summary>What speaks the reply learns that its words wait before the model is asked: that may take longer than there is left to hear.</summary>
    [Fact]
    public async Task TheVoiceLearnsThatTheWordsWaitBeforeTheModelIsAsked()
    {
        static async IAsyncEnumerable<ChatStreamUpdate> Told(params string[] pieces)
        {
            foreach (string piece in pieces) yield return ChatStreamUpdate.Parsed(piece, null, null);
            await Task.CompletedTask;
        }
        var order = new List<string>();
        Task<double> Judge(CancellationToken stop)
        {
            order.Add("asked");
            return Task.FromResult(0.0);
        }
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Told("You", " have", " 5", " instruments", "."), SophonThoughts.Policy,
            new RealtimeReplyRequest { History = Ask("Is it so?"), TurnSeconds = 3 }, said => Told(), CancellationToken.None, judge: Judge, hold: () => order.Add("waits")))
            order.Add(update.Piece);
        Assert.Equal("You| have|waits|asked| 5| instruments|.", string.Join('|', order));
    }

    /// <summary>One that goes on after it has explained for long is asked about before it does.</summary>
    [Theory]
    [InlineData(true, " one does.")]
    [InlineData(false, "(thinks after '')")]
    public async Task AnExplanationThatGoesOnIsAskedAboutFirst(bool told, string expected)
    {
        static async IAsyncEnumerable<ChatStreamUpdate> Told(params ChatStreamUpdate[] updates)
        {
            foreach (ChatStreamUpdate update in updates) yield return update;
            await Task.CompletedTask;
        }
        var request = new RealtimeReplyRequest
        {
            History = Ask("Is it so?"),
            Said = "Let us trace the chain of statements. If the last one tells the truth, then the one before him lies, which means that the one before that tells the truth, and so the first",
        };
        int asks = 0;
        var given = new StringBuilder();
        await foreach (ChatStreamUpdate update in ChatGenerationPipeline.UntilItThinksAsync(Told(ChatStreamUpdate.Parsed(" one", null, null), ChatStreamUpdate.Parsed(" does.", null, null)),
            SophonThoughts.Policy, request, said => Told(ChatStreamUpdate.Parsed($"(thinks after '{said}')", null, null)), CancellationToken.None, judge: _ => Task.FromResult(asks++ < 0 || !told ? 1.0 : 0)))
            given.Append(update.Piece);
        Assert.Equal((expected, 1), (given.ToString(), asks));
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
        public string LanguageChangeNote(string language, bool instructed) => $"(the {language})";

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
        public (string System, string Text) TranscriptionPrompt(string language) => (language == null ? "Write." : $"Write in {language}.", "");
        public IReadOnlyList<string> LanguagesAnsweredFromWords => new[] { "zh", "ja" };
        public IReadOnlyList<string> LanguagesToName { get; init; } = new[] { "zh", "ja" };
    }

    private sealed class PlainModel(string path) : ModelBase(path, BackendType.Cpu)
    {
        protected override float[] ForwardCore(int[] tokens) => [];
        protected override void ResetKVCacheCore() { }
    }

    private sealed class Host(bool transcribes, bool named = true) : ModelService(NullLogger<ModelService>.Instance,
        (path, _, _, _) => !transcribes ? new PlainModel(path) : named ? new ListeningModel(path) : new ListeningModel(path) { LanguagesToName = [] })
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

        /// <summary>What the reply to something says before that, piece by piece.</summary>
        public Func<string, string[]> Opening { get; set; } = _ => ["to "];

        /// <summary>The opening of a model that goes on in Chinese unless a note tells it of another language.</summary>
        public static string[] InChinese(string asked) => asked.Contains("(the ", StringComparison.Ordinal) ? ["to "] : ["四个人的 ", "to "];

        /// <summary>The conversations that were read ahead of the next turn, and those a turn was judged in.</summary>
        public ConcurrentQueue<string> Ahead { get; } = new();

        internal override Task ReadAheadAsync(ChatSession session, RealtimeReplyRequest conversation, CancellationToken cancellationToken, RealtimeReplyRequest another = null)
        {
            Ahead.Enqueue(Text(conversation.History));
            return Task.CompletedTask;
        }

        internal override Task<SpokenTurnState> JudgeSpokenTurnAsync(ChatSession session, List<ChatMessage> conversation, string clipPath, CancellationToken cancellationToken)
        {
            Ahead.Enqueue(Text(conversation));
            return Task.FromResult(default(SpokenTurnState));
        }

        private static string Text(List<ChatMessage> history)
            => string.Join(" ", history.Select(message => $"{message.Role[0]}:{message.Content}{string.Concat(message.AudioPaths?.Select(clip => $"({Path.GetFileNameWithoutExtension(clip)})") ?? [])}"));

        private readonly ConcurrentDictionary<string, int> _tokens = new();

        internal override async IAsyncEnumerable<WrittenToken> WriteDownSpeechAsync(string clipPath, string language, IReadOnlyList<int> begins, int maxTokens,
            [EnumeratorCancellation] CancellationToken cancellationToken, bool isAhead = false)
        {
            int known = begins?.Count ?? 0;
            lock (_gate) Written.Add($"{Path.GetFileNameWithoutExtension(clipPath)}/{language ?? "?"}{(known > 0 ? $"/after {known}" : "")}{(isAhead ? "/ahead" : "")}");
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
            foreach (string piece in words.Split('_').Skip(known)) yield return new WrittenToken(_tokens.GetOrAdd(piece, _ => _tokens.Count), piece, 1);
        }

        internal override async Task<IReadOnlyList<SpeechWriting>> HearSpeechAsync(string clipPath, double margin, int maxTokens, CancellationToken cancellationToken)
        {
            Assert.True(margin > 0);
            string clip = Path.GetFileNameWithoutExtension(clipPath);
            var words = new StringBuilder();
            await foreach (WrittenToken token in WriteDownSpeechAsync(clipPath, null, null, maxTokens, cancellationToken)) words.Append(token.Text);
            return Others.GetValueOrDefault(clip, []).Append(new SpeechWriting(words.ToString(), -4)).OrderByDescending(writing => writing.LogLikelihood).ToList();
        }

        internal override async IAsyncEnumerable<ChatStreamUpdate> LiveReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens, SamplingConfig sampling,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            string asked = Text(request.History);
            lock (_gate)
            {
                Requests.Add(request);
                Asked.Add(asked);
            }
            bool whole = false;
            try
            {
                foreach (string piece in Opening(asked).Append(asked))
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

    private (Host Host, HostedRealtimeModel Model) Hosted(bool transcribes = true, ILogger log = null, bool prompted = false, bool mute = false, bool named = true)
    {
        var host = new Host(transcribes, named) { Speaker = new EnglishSpeaker { Prompted = prompted, Mute = mute } };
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

    /// <summary>What a client tells the model itself stands at the beginning, also where it does so between two turns: chat templates have no place for it there.
    /// The model's thoughts are told the same, but nothing of how its voice speaks; or what the client names for them.</summary>
    [Fact]
    public async Task WhatAClientTellsTheModelStandsAtTheBeginning()
    {
        var (host, model) = Hosted(transcribes: false, prompted: true);
        using (host)
        await using (model)
        {
            static ChatMessage System(string text) => new() { Role = "system", Content = text };
            const string added = "It rains.\n\nIt is cold.", turns = " u:Hi a:Hello u:And now?";
            List<ChatMessage> talk = [.. Ask("Hi"), new() { Role = "assistant", Content = "Hello" }, System("It rains."), System("It is cold."), .. Ask("And now?")];
            List<ChatMessage> instructed = [System("Be brief."), .. talk];
            foreach ((RealtimeReplyRequest request, string prompt, string told) in new (RealtimeReplyRequest, string, string)[]
            {
                (new() { History = Ask("Hi") }, "s:Speak as I do. u:Hi", ""),
                (new() { History = talk }, $"s:Speak as I do.\n\n{added}{turns}", added),
                (new() { History = talk, Tools = Weather }, $"s:Speak as I do.\n\nCall any.\n\n{added}{turns}", added),
                (new() { History = instructed, Tools = Weather }, $"s:Be brief.\n\nCall any.\n\n{added}{turns}", "Be brief.\n\n" + added),
                (new() { History = instructed, ReasoningInstructions = "It is noon." }, $"s:Be brief.\n\n{added}{turns}", "It is noon.\n\n" + added),
                (new() { History = [System("Be brief."), .. Ask("Hi")], ReasoningInstructions = "" }, "s:Be brief. u:Hi", ""),
            })
            {
                Assert.Equal("to " + prompt, await Answer(model, request));
                Assert.Equal(told, host.Requests[^1].ReasoningInstructions);
                await model.ReadAheadAsync(request, CancellationToken.None);
                Assert.Equal(prompt, host.Ahead.Last());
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
            host.Opening = Host.InChinese;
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
                // What the reply says before its model has said anything is in that language as well: it is asked for once.
                Assert.Equal(language, await host.Requests[^1].LanguageOf(next, CancellationToken.None));
                model.Forget(next);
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
            Assert.Equal($"四个人的 to {then.Replace("(the en)", "").Replace("as I do.", "zh.")}", await Answer(model, request with { Language = "zh" }));
            Assert.Equal((8, 1, 4), (host.Asked.Count, host.Stopped.Count, host.Told.Count));

            // Whatever goes on from the conversation reads the same: else the next reply would have to read it all again.
            await model.ReadAheadAsync(request, CancellationToken.None);
            await model.JudgeTurnAsync(next, null, null, request, CancellationToken.None);
            await model.ReadAheadAsync(request with { Language = "zh" }, CancellationToken.None);
            Assert.Equal(new[] { then, then, then.Replace("(the en)", "").Replace("as I do.", "zh.") }, host.Ahead);

            // It goes with its clip.
            model.Forget(clip);
            Assert.Equal($"四个人的 to {then.Replace("(the en)", "")}", await Answer(model, request with { Said = "Four" }));
        }
    }

    /// <summary>A reply that was begun without a note, and has begun in the user's language by itself, is not begun again: neither it nor what goes on from it
    /// has one then. Its first words are held until they tell.</summary>
    [Theory]
    [InlineData("zh", true, "为什么", "电脑从来")]
    [InlineData("zh", true, "[laughter]", "为什么", "电脑从来")]
    [InlineData("zh", false, "Why ", "do ")]
    [InlineData("ja", false, "为什么", "电脑从来")]
    [InlineData("zh", false, "42", " ")]          // (what follows is English)
    public async Task AReplyThatBeganInTheirLanguageByItselfIsGiven(string language, bool given, params string[] opening)
    {
        var (host, model) = Hosted(transcribes: false, prompted: true);
        using (host)
        await using (model)
        {
            string clip = Clip(host, "live-q", null);
            host.Languages["live-q"] = language;
            host.Opening = _ => opening;
            var request = new RealtimeReplyRequest
            {
                History = new() { new() { Role = "system", Content = "Answer each user in their language." }, Said(clip) }, LastReply = null, Speaks = true, FollowsUser = true,
            };
            string note = "(the " + language, answer = await Answer(model, request).WaitAsync(Patience);
            Assert.StartsWith(string.Concat(opening), answer, StringComparison.Ordinal);
            Assert.Equal(!given, answer.Contains(note, StringComparison.Ordinal));
            Assert.Equal((given ? 1 : 2, given ? 0 : 1), (host.Asked.Count, host.Stopped.Count));
            await model.ReadAheadAsync(request, CancellationToken.None);
            Assert.Equal(!given, host.Ahead.Last().Contains(note, StringComparison.Ordinal));

            // One that was begun with a note in vain is not kept, whatever it says.
            model.Forget(clip);
            Assert.DoesNotContain("(the en", await Answer(model, request with { TurnLanguage = Task.FromResult("en"), LastReply = "四个。" }), StringComparison.Ordinal);
        }
    }

    /// <summary>Under a client's instructions that want each user answered in their language, the first turn may already be in another one than those.</summary>
    [Fact]
    public async Task AUserWhoBeginsInAnotherLanguageThanTheInstructionsIsFollowed()
    {
        var (host, model) = Hosted(transcribes: false, prompted: true);
        using (host)
        await using (model)
        {
            string clip = Clip(host, "live-q", null);
            host.Languages["live-q"] = "zh";
            var request = new RealtimeReplyRequest
            {
                History = new() { new() { Role = "system", Content = "Answer each user in their language." }, Said(clip) }, LastReply = null, Speaks = true, FollowsUser = true,
            };
            Assert.Contains("(the zh", await Answer(model, request).WaitAsync(Patience), StringComparison.Ordinal);
            Assert.Equal((2, 1), (host.Asked.Count, host.Told.Count));
            // Their instructions are none of the model's own that follow the user by themselves.
            model.Forget(clip);
            Assert.DoesNotContain("(the zh", await Answer(model, request with { FollowsUser = false }), StringComparison.Ordinal);

            // They began in another language: the reply is begun in it, and once more if the whole turn tells that it was not.
            Assert.Equal((3, 1), (host.Asked.Count, host.Told.Count));
            Assert.Contains("(the zh", await Answer(model, request with { TurnLanguage = Task.FromResult("zh") }), StringComparison.Ordinal);
            Assert.Equal((4, 2), (host.Asked.Count, host.Told.Count));
            // What the reply says before the model has said anything is in it too, and nobody asks a second time.
            Assert.Equal("zh", await host.Requests[^1].LanguageOf(clip, CancellationToken.None));
            Assert.Equal(2, host.Told.Count);
            Assert.Contains("(the zh", await Answer(model, request with { Said = "Four" }), StringComparison.Ordinal);
            model.Forget(clip);
            host.Languages["live-q"] = "en";
            Assert.DoesNotContain("(the zh", await Answer(model, request with { TurnLanguage = Task.FromResult("zh") }), StringComparison.Ordinal);
            Assert.Equal((7, 3), (host.Asked.Count, host.Told.Count));
            Assert.Contains("(the zh", host.Asked[^2], StringComparison.Ordinal);
            Assert.DoesNotContain("(the zh", await Answer(model, request with { Said = "Four" }), StringComparison.Ordinal);
            model.Forget(clip);
            // They go on in the conversation's: that is enough to know.
            host.Languages["live-q"] = "zh";
            Assert.DoesNotContain("(the zh", await Answer(model, request with { TurnLanguage = Task.FromResult("en") }), StringComparison.Ordinal);
            Assert.Equal("en", await host.Requests[^1].LanguageOf(clip, CancellationToken.None));
            Assert.Equal((9, 3), (host.Asked.Count, host.Told.Count));
            // Whatever was not told of the beginning is asked of the whole.
            foreach (Task<string> none in new[] { Task.FromResult<string>(null), Task.FromException<string>(new InvalidOperationException("no memory")) })
            {
                int asked = host.Asked.Count, told = host.Told.Count;
                Assert.Contains("(the zh", await Answer(model, request with { TurnLanguage = none }), StringComparison.Ordinal);
                Assert.Equal(told + 1, host.Told.Count);
                Assert.InRange(host.Asked.Count, asked + 1, asked + 2);   // (that may be known before the reply is begun)
                model.Forget(clip);
            }
            // The model asks for it itself where a session offers it, unless nothing comes of it.
            Assert.Equal("zh", await model.LanguageOfTurnAsync(clip, CancellationToken.None));
            Assert.True(model.NeedsLanguageAfter(request));
            Assert.False(model.NeedsLanguageAfter(request with { FollowsUser = false }));
            Assert.False(model.NeedsLanguageAfter(request with { Language = "en" }));
            Assert.True(model.NeedsLanguageAfter(new RealtimeReplyRequest { History = new() }));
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
            host.Opening = Host.InChinese;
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
            model.Forget(back);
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
            host.Opening = Host.InChinese;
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
            // Nor under a client's instructions, unless it asks for that.
            Assert.Equal("to s:Be brief. u:(the en)(live-r)", await Answer(model, changed with { History = instructed, FollowsUser = true }));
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
            quiet.Opening = Host.InChinese;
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
            // Whoever else wants to know it does not ask again, until the session gives up the clip.
            Assert.Equal(0, host.Withdrawn);
            model.Forget(request.History[0].AudioPaths[0]);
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

    /// <summary>A turn is written down while the user goes on, each time from what is certain of it. What was written from its beginning is not written again when it is asked
    /// for; what was gone on with is.</summary>
    [Fact]
    public async Task ATurnIsWrittenDownAlongWithTheUser()
    {
        var (host, model) = Hosted(named: false);
        using (host)
        await using (model)
        {
            Assert.True(model.WritesAlong);
            var options = new RealtimeTranscription();
            string[] clips = { Clip(host, "along-1", "Could_ you_ open."), Clip(host, "along-2", "Could_ you_ open_ the door."), Clip(host, "along-3", "Could_ you_ open_ the door_ please?") };
            ISpokenWords first = model.WriteAlong(clips[0], null, options, null, ends: false);
            Assert.Equal(("Could you open.", "Could you", true), (await Read(first), first.Certain, first.IsWhole));
            Assert.Equal("Could you open.", await Transcript(model, clips[0], null));
            ISpokenWords second = model.WriteAlong(clips[1], first, options, null, ends: false);
            Assert.Equal(("Could you open the door.", "Could you open", false), (await Read(second), second.Certain, second.IsWhole));
            ISpokenWords third = model.WriteAlong(clips[2], second, options, null, ends: true);
            Assert.Equal(("Could you open the door please?", "Could you open the door", false), (await Read(third), third.Certain, third.IsWhole));
            Assert.Equal("Could you open the door please?", await Transcript(model, clips[2], null));
            Assert.Equal(new[] { "along-1/?/ahead", "along-2/?/after 2/ahead", "along-3/?/after 3", "along-3/?" }, host.Written);

            // Who has asked for all of it has written it down already.
            ISpokenWords again = model.WriteAlong(clips[2], third, options, null, ends: true);
            Assert.True(again.IsWhole);
            Assert.Equal("Could you open the door please?", await Read(again));
            Assert.Equal(4, host.Written.Count);

            // One in another language has nothing in common with it, and what nobody wants any more is stopped.
            host.Writing = new TaskCompletionSource();
            ISpokenWords other = model.WriteAlong(Clip(host, "along-4", "Could_ you_ open_ the door_ please?"), third, options with { Language = "zh" }, null, ends: true);
            Assert.True(other.IsWhole);
            await Until(() => host.Written.Count == 5);
            model.Forget(Path.Combine(Path.GetTempPath(), "along-4.wav"));
            await Until(() => host.Withdrawn == 1);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Read(other));
        }
        (host, model) = Hosted();
        using (host)
        await using (model)
            Assert.False(model.WritesAlong);
        (host, model) = Hosted(transcribes: false);
        using (host)
        await using (model)
            Assert.False(model.WritesAlong);

        static async Task<string> Read(ISpokenWords words)
        {
            var text = new StringBuilder();
            await foreach (string piece in words.ReadAsync(CancellationToken.None)) text.Append(piece);
            return text.ToString();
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
