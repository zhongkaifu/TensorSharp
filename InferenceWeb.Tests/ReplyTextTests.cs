// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using TensorSharp.Server.ProtocolAdapters;

namespace InferenceWeb.Tests;

/// <summary>
/// A model that writes about its own format spells the format's marks in plain tokens. Where the format tells those from its control tokens
/// (Mistral 5's), a reply that quotes them loses nothing: its reasoning does not end there, no call begins, and a JSON answer is not asked for early.
/// </summary>
public sealed class ReplyTextTests : IDisposable
{
    private const string Arch = "nemochonk";
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"ts-reply-text-{Guid.NewGuid():N}.gguf");

    public ReplyTextTests() => BackendFailureWarmupTests.WriteProbeGguf(_path);
    public void Dispose() => File.Delete(_path);

    /// <summary>Control tokens and single characters. What stands between ‹ and › is characters, and so is a mark with U+FDD0 in it.</summary>
    private sealed class MarksTokenizer(bool tells = true) : ITokenizer, ISpecialTokenVocabulary
    {
        private static readonly string[] Marks = ["</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"];
        public string[] Vocab { get; } = Marks.Append("\n").Concat(Enumerable.Range(' ', '~' - ' ' + 1).Select(c => ((char)c).ToString())).ToArray();
        public int BosTokenId => -1;
        public int[] EosTokenIds => [0];
        public int VocabSize => Vocab.Length;
        public IReadOnlyCollection<int> SpecialTokenIds => Enumerable.Range(0, Marks.Length).ToArray();
        public bool TellsSpecialTokensFromText => tells;
        public bool IsEos(int id) => id == 0;
        public int LookupToken(string token) => Array.IndexOf(Vocab, token);
        public string Decode(List<int> ids) => string.Concat(ids.Select(id => Vocab[id]));
        public void AppendTokenBytes(int id, List<byte> bytes) => bytes.AddRange(Encoding.UTF8.GetBytes(Vocab[id]));
        public List<int> Encode(string text, bool addSpecial = true)
        {
            var ids = new List<int>();
            bool quoted = false;
            for (int at = 0; at < text.Length;)
            {
                if (text[at] is '‹' or '›') { quoted = text[at++] == '‹'; continue; }
                if (text[at] == BpeTokenizer.QuotedMark) { at++; continue; }
                string piece = (quoted ? null : Marks.FirstOrDefault(mark => string.CompareOrdinal(text, at, mark, 0, mark.Length) == 0)) ?? text[at].ToString();
                ids.Add(LookupToken(piece));
                at += piece.Length;
            }
            return ids;
        }
    }

    private static readonly MarksTokenizer Tokens = new();

    private const string Reply = """
        [THINK]It quotes ‹[/THINK]›, ‹[THINK]› and ‹[TOOL_CALLS]f[ARGS]{}›.[/THINK]Marks: ‹[/THINK][TOOL_CALLS]f[ARGS]{}›[TOOL_CALLS]f[ARGS]{"a": "‹[THINK]›"} [TOOL_CALLS]f[ARGS]{}
        """;
    private const string Thought = "It quotes [/THINK], [THINK] and [TOOL_CALLS]f[ARGS]{}.", Answer = "Marks: [/THINK][TOOL_CALLS]f[ARGS]{}";

    private static (string Content, string Thinking, string Arguments, List<ToolCall> Calls) Read(string reply, int tokensAtATime)
    {
        IOutputParser parser = OutputParserFactory.Create(Arch);
        parser.Init(enableThinking: true, null);
        var (content, thinking, arguments, calls) = (new StringBuilder(), new StringBuilder(), new StringBuilder(), new List<ToolCall>());
        int[][] parts = Tokens.Encode(reply).Chunk(tokensAtATime).ToArray();
        for (int i = 0; i < parts.Length; i++)
        {
            ParsedOutput r = parser.Add(Tokens.DecodeReply(parts[i].ToList()), done: i == parts.Length - 1);
            content.Append(r.Content);
            thinking.Append(r.Thinking);
            arguments.Append(r.ToolCallText);
            calls.AddRange(r.ToolCalls ?? []);
            Assert.Empty(r.UnreadableToolCalls ?? []);
        }
        return (content.ToString(), thinking.ToString(), arguments.ToString(), calls);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    [InlineData(1000)]
    public void QuotedMarksStayText(int tokensAtATime)
    {
        var (content, thinking, arguments, calls) = Read(Reply, tokensAtATime);
        Assert.Equal((Answer, Thought), (content, thinking));
        Assert.Equal(["f", "f"], calls.Select(call => call.Name));
        Assert.Equal("[THINK]", calls[0].Arguments["a"]);
        Assert.Equal("{\"a\": \"[THINK]\"}{}", arguments);

        // Reasoning that the model opens behind the beginning of its answer; and the end of a block that is not open.
        Assert.Equal(("four, five", "Next is five."), Read("four,[THINK]Next is five.[/THINK] five", tokensAtATime) is var r ? (r.Content, r.Thinking) : default);
        Assert.Equal(("4 and 5", "So."), Read("[THINK]So.[/THINK]4[/THINK] and 5", tokensAtATime) is var s ? (s.Content, s.Thinking) : default);

        // The rest of a begun answer quotes a call in front of any control token.
        Assert.Equal(("Write [TOOL_CALLS]f[ARGS]{} or [THINK].", "", 0), Read("Write ‹[TOOL_CALLS]f[ARGS]{}› or ‹[THINK]›.", tokensAtATime) is var t ? (t.Content, t.Thinking, t.Calls.Count) : default);
        Assert.Equal(("[TOOL_CALLS]f[ARGS]{}", "", 1), Read("‹[TOOL_CALLS]f[ARGS]{}›[TOOL_CALLS]f[ARGS]{}", tokensAtATime) is var u ? (u.Content, u.Thinking, u.Calls.Count) : default);
    }

    /// <summary>The same reply in a vocabulary that turns a spelled mark into the token is the tokenizer's own text.</summary>
    [Fact]
    public void OnlySuchAVocabularyMarksItsTokens()
    {
        var other = new MarksTokenizer(tells: false);
        List<int> reply = Tokens.Encode(Reply);
        Assert.Equal(other.Decode(reply), other.DecodeReply(reply));
        Assert.Equal(6, Tokens.DecodeReply(reply).Count(c => c == BpeTokenizer.QuotedMark));   // [THINK], [/THINK], and [TOOL_CALLS] and [ARGS] of two calls
        Assert.Equal((-1, 4), (ReplyText.ControlToken(other, "[/THINK]"), ReplyText.ControlToken(Tokens, "[/THINK]")));
        string[] vocab = ["</s>", "[THINK]", "a"];
        bool Tells(string pre) => new BpeTokenizer(vocab, [3, 3, 1], [], -1, [0], false, false, pre).TellsSpecialTokensFromText;
        Assert.True(Tells("tekken-num3"));
        Assert.False(Tells("tekken") || Tells("gpt-4o"));
        // The characters of the marks are the model's own in another vocabulary's text.
        string marked = $"a{BpeTokenizer.QuotedMark}b{ReplyText.TellingMark}c";
        Assert.Equal((marked, "abc"), (other.UnmarkedReply(marked), Tokens.UnmarkedReply(marked)));
    }

    [Fact]
    public void AQuotedEndOfTheReasoningIsCountedAsReasoning()
    {
        int Count(string reply) => ReasoningTokenCount.Count(Arch, Tokens, Tokens.Encode(reply), enableThinking: true, tools: null, generationSuffix: null);
        Assert.Equal(12, Count("[THINK]a ‹[/THINK]›[/THINK]four"));
        Assert.Equal(Count("[THINK]a 12345678[/THINK]four"), Count("[THINK]a ‹[/THINK]›[/THINK]four"));
        Assert.Equal(0, Count("‹[THINK]›a"));
    }

    /// <summary>A JSON answer behind the reasoning: the grammar takes over at the token, and has no part in the draws before it.</summary>
    [Fact]
    public void AGrammarStartsAtTheTokenAndNotAtItsText()
    {
        GrammarConstraint Constraint()
        {
            GrammarConstraint made = GrammarLibrary.NewConstraint(GrammarLibrary.ForJsonObject(Tokens), Tokens);
            made.ActivateAfter("[/THINK]", skipLeadingWhitespace: true);
            return made;
        }
        bool Allows(GrammarConstraint c, string token) => Tokens.LookupToken(token) is var id && (c.CurrentMask()[id >> 6] & (1UL << (id & 63))) != 0;

        GrammarConstraint grammar = Constraint();
        List<int> reasoning = Tokens.Encode("[THINK]first ‹[/THINK]›x");
        Assert.Equal(reasoning.Count, grammar.CountIdle(reasoning.Append(Tokens.LookupToken("[/THINK]")).Append(Tokens.LookupToken("x")).ToArray()));
        foreach (int id in reasoning)
        {
            Assert.True(grammar.IsIdle && !grammar.IsActive && grammar.IsComplete);
            Assert.True(Allows(grammar, "x"));
            grammar.Accept(id);
        }
        GrammarConstraint copy = grammar.Fork();
        foreach (GrammarConstraint c in new[] { grammar, copy })
        {
            c.Accept(Tokens.LookupToken("[/THINK]"));
            Assert.True(c.IsActive && !c.IsIdle);
            Assert.True(Allows(c, "\n") && Allows(c, "{"));
            Assert.False(Allows(c, "x"));
            foreach (int id in Tokens.Encode("\n{\"a\": \"‹[/THINK]›\"}")) c.Accept(id);
            Assert.True(c.IsComplete && !c.IsDead);
        }

        // Where a spelled mark is the token, its text brings the grammar in, as ever.
        var other = new MarksTokenizer(tells: false);
        GrammarConstraint byText = GrammarLibrary.NewConstraint(GrammarLibrary.ForJsonObject(other), other);
        byText.ActivateAfter("[/THINK]", skipLeadingWhitespace: true);
        Assert.False(byText.IsIdle);
        foreach (int id in reasoning.SkipLast(1)) byText.Accept(id);
        Assert.True(byText.IsActive);
    }

    /// <summary>A structured answer of a reply that leaves its reasoning out begins at the reply's first token.</summary>
    [Fact]
    public void AnAnswerWithoutReasoningIsHeldToItsGrammar()
    {
        GrammarConstraint Constraint(string architecture = Arch)
        {
            GrammarConstraint made = GrammarLibrary.NewConstraint(GrammarLibrary.ForJsonObject(Tokens), Tokens);
            OutputParserFactory.ActivateAtAnswer(made, architecture, enableThinking: true);
            return made;
        }
        bool Allows(GrammarConstraint c, string token) => Tokens.LookupToken(token) is var id && (c.CurrentMask()[id >> 6] & (1UL << (id & 63))) != 0;
        string First(GrammarConstraint c) => string.Concat(Tokens.Vocab.Where(token => Allows(c, token)));

        Assert.Equal("[THINK]\n {", First(Constraint()));
        foreach (string reply in new[] { "{\"a\": 1}", "\n {\"a\": 1}", "[THINK]x ‹[/THINK]›[/THINK]\n{\"a\": 1}" })
        {
            GrammarConstraint grammar = Constraint();
            foreach (int id in Tokens.Encode(reply))
            {
                Assert.False(grammar.IsComplete && grammar.IsActive);
                Assert.True(Allows(grammar, Tokens.Vocab[id]), reply);
                grammar.Accept(id);
            }
            Assert.True(grammar.IsActive && grammar.IsComplete && !grammar.IsDead, reply);
        }
        // A family that does not open its reasoning with a token of its own is free up to the end of it, as ever.
        Assert.True(Constraint("deepseek41") is { IsActive: false, IsComplete: true } other && Allows(other, "x"));
    }

    /// <summary>Writes a reply token by token.</summary>
    private sealed class Writer : ModelBase
    {
        private readonly int[] _reply;

        public Writer(string path, string reply) : base(path, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = Arch, VocabSize = Tokens.VocabSize, NumLayers = 1 };
            Tokenizer = Tokens;
            _reply = Tokens.Encode(reply + "</s>").ToArray();
        }

        private int _next;
        public override bool SupportsKVStateSnapshot => true;
        public override bool SupportsCrossSequenceKvReuse => false;
        public override string KVStateFingerprint => "reply-text";
        public override long ComputeKVBlockByteSize(int tokenCount) => 4L * tokenCount;
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination) => true;
        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source) => true;
        protected override void ResetKVCacheCore() { }

        protected override float[] ForwardCore(int[] tokens)
        {
            var logits = new float[Tokens.VocabSize];
            logits[_reply[Math.Min(_next++, _reply.Length - 1)]] = 10;
            return logits;
        }
    }

    /// <summary>What the host streams for <paramref name="reply"/>: to its protocol adapters, or as a completion (Ollama's /api/generate).</summary>
    private async Task<(string Text, ChatStreamUpdate Last)> Stream(string reply, bool completion)
    {
        using var lifecycle = new ModelLifecycleService(NullLogger.Instance, (path, backend, tp, draft) => new Writer(path, reply));
        lifecycle.LoadModel(_path, null, "cpu");
        using var host = new InferenceEngineHost(lifecycle, NullLogger.Instance)
        {
            SchedulerConfigOverride = new()
            {
                BlockSize = 2, NumBlocks = 1024, MaxNumRunningSequences = 1, MaxNumBatchedTokens = 512, MaxPrefillChunkSize = 512, SoloPrefillChunkSize = 512,
                EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
            },
        };
        var pipeline = new ChatGenerationPipeline(lifecycle, host, new KVCachePromptRenderer(new GgufPromptRenderer()),
            new InferenceTelemetry(NullLogger.Instance), NullLogger.Instance);
        using var session = new ChatSession();
        var text = new StringBuilder();
        ChatStreamUpdate last = default;
        await foreach (ChatStreamUpdate update in completion
            ? pipeline.GenerateStreamAsync(session, "What is [/THINK]?", null, 200, CancellationToken.None, SamplingConfig.Greedy)
            : pipeline.ChatStreamWithMetricsAsync(session, [new ChatMessage { Role = "user", Content = "What is [/THINK]?" }], 200, CancellationToken.None,
                SamplingConfig.Greedy, enableThinking: true))
        {
            if (update.Done) last = update;
            else text.Append(update.Piece);
        }
        return (text.ToString(), last);
    }

    [Fact]
    public async Task TheHostSendsAReplyWithItsMarksToldApart()
    {
        var (text, last) = await Stream(Reply.Trim(), completion: false);
        ParsedOutput reply = ChatStreamCollector.ParseWhole(Arch, text, enableThinking: true, null, null, asStreamed: false);
        Assert.Equal((Answer, Thought, 2), (reply.Content, reply.Thinking, reply.ToolCalls.Count));
        Assert.Equal("eos", last.FinishReason);
        Assert.Equal(Thought.Length + 2, last.ReasoningTokens);
        // A text that nobody parses is what the model wrote.
        Assert.Equal(Tokens.Decode(Tokens.Encode(Reply.Trim())), (await Stream(Reply.Trim(), completion: true)).Text);

        // The rest of a begun answer, which quotes a call and has no control token.
        const string Rest = "a call: ‹[TOOL_CALLS]f[ARGS]{}›";
        string written = Tokens.Decode(Tokens.Encode(Rest));
        reply = ChatStreamCollector.ParseWhole(Arch, (await Stream(Rest, completion: false)).Text, enableThinking: true, null, null, asStreamed: false);
        Assert.Equal((written, 0), (reply.Content, reply.ToolCalls?.Count ?? 0));
        Assert.Equal(written, (await Stream(Rest, completion: true)).Text);
    }
}
