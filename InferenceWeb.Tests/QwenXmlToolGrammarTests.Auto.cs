// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Server.RequestParsers;

namespace InferenceWeb.Tests;

/// <summary>
/// The grammar of a reply that may call a tool (<c>tool_choice</c> <c>auto</c>, <see cref="QwenXmlToolGrammar.OnDemand"/>):
/// nothing until the model opens a call, then the call to its close. Qwen4 ended replies at <c>&lt;/function</c>, with no
/// wrong operation behind it. What a client must not notice is a call or a text that works without the grammar and not
/// with it, so most of these replies are ones the grammar has to leave alone.
/// </summary>
public partial class QwenXmlToolGrammarTests
{
    private static readonly List<ToolFunction> Desk = ToolFunction.ParseList("""
        [
          {"name": "book", "parameters": {"type": "object", "properties": {
            "guests": {"type": "integer"}, "day": {"type": "string"}, "price": {"type": "number"},
            "room": {"type": "string", "enum": ["Blue room", "ünder \"roof\"", "a\\b"]}, "paid": {"type": "boolean"},
            "limit": {"type": ["integer", "null"]},
            "address": {"type": "object", "properties": {"street": {"type": "string"}, "tags": {"type": "array", "items": {"type": "object"}}}},
            "seats": {"type": "array", "items": {"type": "integer"}}}, "required": ["guests", "day"]}},
          {"name": "write_file", "parameters": {"type": "object", "properties": {
            "content": {"type": "string"}, "path": {"type": "string"}}, "required": ["path", "content"]}},
          {"name": "note", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
          {"name": "anything", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "additionalProperties": true}},
          {"name": "ping"}
        ]
        """);

    private static GrammarConstraint Auto(List<ToolFunction> tools, bool thinking = false, bool parallel = true, ITokenizer? tokenizer = null)
        => QwenXmlToolGrammar.OnDemand(tools, tokenizer ?? Tokens, thinking, parallel, reason => Assert.Fail("declined: " + reason));

    private static string Raw(string name, string value) => $"<parameter={name}>{value}</parameter>\n";

    /// <summary>What a client gets from the reply: every call with its arguments as JSON, and how many calls it cannot read.</summary>
    private static (List<string> Calls, int Unreadable) Parsed(string architecture, List<ToolFunction> tools, string reply)
    {
        var parser = ChatProtocolRegistry.For(architecture)!.CreateOutputParser!();
        parser.Init(false, tools);
        ParsedOutput parsed = parser.Add(reply, true);
        return ((parsed.ToolCalls ?? []).Select(c => c.Name + " " + JsonSerializer.Serialize(c.Arguments)).ToList(), parsed.UnreadableToolCalls?.Count ?? 0);
    }

    public static IEnumerable<object[]> DeskCalls() =>
    [
        // The parameters in any order, required ones last, first or between, optional ones left out.
        [Call("book", Param("guests", "2") + Param("day", "Monday"))],
        [Call("book", Param("day", "Monday") + Param("guests", "2"))],
        [Call("book", Param("paid", "true") + Param("day", "Monday") + Param("price", "12.5") + Param("guests", "2") + Param("room", "Blue room"))],
        // Every type, in each spelling the parser reads.
        [Call("book", Param("guests", "123456789012345678901234567890") + Param("day", "") + Param("price", "-3.25e-7") + Param("paid", "False"))],
        [Call("book", Param("guests", "0") + Param("day", "x") + Param("room", "ünder \"roof\""))],
        [Call("book", Param("guests", "0") + Param("day", "x") + Param("room", "a\\b") + Param("limit", "null") + Param("price", "None"))],
        [Call("book", Param("guests", "7") + Param("day", "x") + Param("room", "null"))],
        [Call("book", Param("guests", "7") + Param("day", "x") + Param("seats", "[1, 2,\n  3]")
            + Param("address", "{\n    \"street\": \"\\u00dc <b>\\n\",\n    \"tags\": [{\"a\": [null, true, {}]}, {}]\n}"))],
        [Call("book", Param("guests", "7") + Param("day", "x") + Param("address", "{}") + Param("seats", "[]"))],
        // Text: markup, quotes, blank lines, tags of the call itself, the start of a close tag.
        [Call("write_file", Param("path", "a b/ü.html") + Param("content", "<div class=\"x\">\n\n  <p>a &amp; b</p>\n</div>\n"))],
        [Call("write_file", Param("path", "p") + Param("content", "</param </parameter </paramete>\n<tool_call>\n<function=note>\n</function>\n</tool_call>"))],
        [Call("write_file", Param("content", "if (a < b && c > d) {\n  return \"{}\";\n}") + Param("path", "p"))],
        // No line breaks around the values, and many of them between the tags.
        ["<tool_call><function=book><parameter=guests>2</parameter><parameter=day>Monday</parameter></function></tool_call>"],
        ["<tool_call>\n\n<function=book>\n\n" + Raw("guests", " 2 ") + "\n\n" + Raw("day", " Monday ") + "\n\n</function>\n\n</tool_call>\n\n"],
        // No parameters, declared or not; a parameter the schema leaves open.
        [Call("note", "")],
        [Call("ping", "")],
        [Call("ping", Param("count", "3"))],
        [Call("anything", Param("text", "a") + Param("other name", "{\"b\": 1}"))],
        // Several calls, and text before them.
        [Call("note", Param("text", "one")) + "\n" + Call("ping", "") + "\n" + Call("note", Param("text", "two")) + "\n"],
        ["I will write < two > notes.\n\n" + Call("note", Param("text", "one"))],
    ];

    /// <summary>A reply that works without the grammar goes through it token by token, and the turn can end after it and
    /// nowhere inside a call.</summary>
    [Theory]
    [MemberData(nameof(DeskCalls))]
    public void Auto_LeavesACallThatWorksAlone(string reply)
    {
        GrammarConstraint constraint = Auto(Desk);
        List<int> ids = Tokens.Encode(reply);
        int open = Tokens.LookupToken("<tool_call>"), close = Tokens.LookupToken("</tool_call>");
        bool opened = false, inText = false, inCall = false;
        for (int i = 0; i < ids.Count; i++)
        {
            Assert.True(Allowed(constraint, ids[i]), $"masked at token {i}: {JsonSerializer.Serialize(Tokens.Decode(ids.Take(i + 1).ToList()))}");
            constraint.Accept(ids[i]);
            string tag = Tokens.Vocab[ids[i]];
            // The tags inside a text value are its text.
            if (!inText && ids[i] == open) opened = inCall = true;
            if (!inText && ids[i] == close) inCall = false;
            if (tag == "<parameter=") inText = true;
            if (tag == "</parameter>") inText = false;
            Assert.Equal(!opened, constraint.IsIdle);
            if (opened) Assert.True(constraint.IsComplete == !inCall, $"token {i}: complete is {constraint.IsComplete}");
        }
        Assert.False(constraint.IsDead);
        foreach (string architecture in new[] { "lfm3", "qwen4exp" })
        {
            var (calls, unreadable) = Parsed(architecture, Desk, reply);
            Assert.Equal(0, unreadable);
            Assert.NotEmpty(calls);
        }
    }

    [Theory]
    [MemberData(nameof(Replies))]
    public void Auto_LeavesTheCallsOfARequiredChoiceAlone(string calls)
    {
        GrammarConstraint constraint = Auto(Tools);
        Assert.Equal(-1, FirstRejected(constraint, Tokens, calls));
        Assert.True(constraint.IsComplete && !constraint.IsDead);
    }

    /// <summary>Text with a tag that opens no XML call, and a call whose value goes on past a literal close tag: the reply is
    /// free from there, and reads as it does without a grammar.</summary>
    [Theory]
    [InlineData("Write <tool_call> and </tool_call> around it.")]
    [InlineData("<tool_call>\n{\"name\": \"note\", \"arguments\": {\"text\": \"a\"}}\n</tool_call>")]
    [InlineData("<tool_call>\n<function=write_file>\n<parameter=path>\np\n</parameter>\n<parameter=content>\n</parameter> closes it.\n</parameter>\n</function>\n</tool_call>")]
    [InlineData("<tool_call>\n<function=write_file>\n<parameter=path>\np\n</parameter>\n<parameter=content>\n<parameter=a>b</parameter></parameter>\n")]
    [InlineData("<tool_call>\n<function=note>\n<parameter=text>\nx</parameter></div>")]
    [InlineData("<tool_call>\n<function=note>\n<parameter=text>\nx</parameter><table>")]
    [InlineData("<tool_call>\n<function=note>\n</function>\nis how it looks.")]
    public void Auto_LetsGoOfWhatIsNoCallOfItsForm(string reply)
    {
        GrammarConstraint constraint = Auto(Desk);
        int rejected = FirstRejected(constraint, Tokens, reply);
        Assert.True(rejected < 0, $"masked at token {rejected}: {JsonSerializer.Serialize(Tokens.Decode(Tokens.Encode(reply).Take(rejected + 1).ToList()))}");
        Assert.True(constraint.IsComplete);
    }

    /// <summary>What the grammar cannot help: a reply that never writes <c>&lt;tool_call&gt;</c> starts none, as on
    /// llama.cpp's server. Qwen4 wrote both forms in place of a call. The parser still reads a complete invoke block as the
    /// call it is (<see cref="InvokeFormToolCallTests"/>); the other form reaches the client as text.</summary>
    [Theory]
    [InlineData("I'll look.\n\n<note>\n<parameter=text>\na\n</parameter>\n</function>\n</tool_call>")]
    [InlineData("<function_calls>\n<invoke name=\"note\">\n<parameter name=\"text\">a</parameter>\n</invoke>\n</function_calls>", "note {\"text\":\"a\"}")]
    public void Auto_AReplyThatNeverOpensACallIsNotHeld(string reply, params string[] calls)
    {
        GrammarConstraint constraint = Auto(Desk);
        Assert.Equal(-1, FirstRejected(constraint, Tokens, reply));
        Assert.True(constraint.IsIdle && constraint.IsComplete);
        Assert.Equal(calls, Parsed("qwen4exp", Desk, reply).Calls);
    }

    [Theory]
    // The close tags, each due where the model would leave it out or write another.
    [InlineData("<tool_call>\n<function=note>\n<parameter=text>\nx\n</parameter>\n", "</tool_call>")]
    [InlineData("<tool_call>\n<function=note>\n<parameter=text>\nx\n</parameter>\n", "<tool_call>")]
    [InlineData("<tool_call>\n<function=note>\n<parameter=text>\nx\n</parameter>\n", "<function=")]
    [InlineData("<tool_call>\n<function=write_file>\n<parameter=path>\np\n</parameter>\n", "<tool_call>")]
    [InlineData("<tool_call>\n<function=note>\n<parameter=text>\nx\n</parameter>\n</function>\n", "</function>")]
    [InlineData("<tool_call>\n<function=book>\n<parameter=guests>\n2\n", "</function>")]
    [InlineData("<tool_call>\n<function=book>\n<parameter=paid>\ntrue\n</parameter>\n", "x")]
    // A required parameter that is missing: the last one written was a text, or was not.
    [InlineData("<tool_call>\n<function=write_file>\n<parameter=path>\np\n</parameter>\n", "</function>")]
    [InlineData("<tool_call>\n<function=book>\n<parameter=guests>\n2\n</parameter>\n", "</function>")]
    [InlineData("<tool_call>\n<function=book>\n", "</function>")]
    // Names and values the tool does not declare.
    [InlineData("<tool_call>\n<function=", "x")]
    [InlineData("<tool_call>\n<function=note", "s")]
    [InlineData("<tool_call>\n<function=note>\n<parameter=", "o")]
    [InlineData("<tool_call>\n<function=book>\n<parameter=guests>\n", "t")]
    [InlineData("<tool_call>\n<function=book>\n<parameter=guests>\n2", ".")]
    [InlineData("<tool_call>\n<function=book>\n<parameter=room>\nBlue room", "s")]
    [InlineData("<tool_call>\n<function=book>\n<parameter=address>\n{", "'")]
    // After a call: another one, or the end of the turn.
    [InlineData("<tool_call>\n<function=ping>\n</function>\n</tool_call>\n", "x")]
    public void Auto_RefusesWhatWouldLoseTheCall(string reply, string next)
    {
        GrammarConstraint constraint = Auto(Desk);
        Assert.Equal(-1, FirstRejected(constraint, Tokens, reply));
        Assert.Equal(reply.EndsWith("</tool_call>\n", StringComparison.Ordinal), constraint.IsComplete);
        Assert.False(Allowed(constraint, Tokens.LookupToken(next)), $"{next} after {JsonSerializer.Serialize(reply)}");
    }

    [Fact]
    public void Auto_OneCallWithoutParallelCalls()
    {
        string call = Call("ping", "") + "\n";
        foreach (bool parallel in new[] { true, false })
        {
            GrammarConstraint constraint = Auto(Desk, parallel: parallel);
            Assert.Equal(-1, FirstRejected(constraint, Tokens, call));
            Assert.True(constraint.IsComplete);
            Assert.Equal(parallel, Allowed(constraint, Tokens.LookupToken("<tool_call>")));
        }
    }

    [Fact]
    public void Auto_ATagInTheReasoningOpensNoCall()
    {
        GrammarConstraint constraint = Auto(Desk, thinking: true);
        Assert.Equal(-1, FirstRejected(constraint, Tokens, "I could write <tool_call>\n<function=nothing> here, or not."));
        Assert.True(constraint.IsIdle);
        Assert.Equal(-1, FirstRejected(constraint, Tokens, "</think>\n\nI will.\n"));
        Assert.True(constraint.IsIdle);
        Assert.Equal(-1, FirstRejected(constraint, Tokens, "<tool_call>\n<function="));
        Assert.False(constraint.IsIdle);
        Assert.False(Allowed(constraint, Tokens.LookupToken("x")));
    }

    /// <summary>Tools the grammar cannot be written for: the reply is what it is without one, and the reason is given once,
    /// for all the requests with these tools.</summary>
    [Theory]
    [InlineData("two words", "{\"type\":\"object\"}")]
    [InlineData("run", "{\"type\":\"object\",\"properties\":{\"a>b\":{\"type\":\"string\"}}}")]
    [InlineData("run", "not JSON")]
    public void Auto_ToolsItCannotBeWrittenForLeaveTheReplyFree(string name, string schema)
    {
        var tools = new List<ToolFunction> { new() { Name = "ok" }, new() { Name = name, ParametersSchemaJson = schema } };
        var reasons = new List<string>();
        for (int request = 0; request < 3; request++)
        {
            GrammarConstraint constraint = QwenXmlToolGrammar.OnDemand(tools, Tokens, false, true, reason => { lock (reasons) reasons.Add(reason); });
            Assert.Equal(-1, FirstRejected(constraint, Tokens, "Hm. <tool_call>\n<function=anything at all</function>"));
            Assert.True(constraint.IsIdle);
            var row = Enumerable.Range(0, Tokens.VocabSize).Select(i => (float)i).ToArray();
            SamplingConfig greedy = SamplingConfig.Greedy;
            greedy.Grammar = constraint;
            var sampler = new TokenSampler(greedy);
            Assert.True(sampler.IsPlainGreedyArgmax);
            Assert.Equal(Tokens.VocabSize - 1, sampler.Sample(row, new List<int> { 5 }));
        }
        Assert.Single(reasons);
    }

    /// <summary>The same tools share one grammar, whoever asks; any difference in what the client declared makes another.</summary>
    [Fact]
    public void Auto_IsMadeOnceForTheSameTools()
    {
        int made = 0;
        Task<GrammarMaskCache?> Get(string key) => GrammarLibrary.OnDemand(key, Tokens, () =>
        {
            Interlocked.Increment(ref made);
            return ("root ::= \"a\"", Array.Empty<int>());
        }, ex => Assert.Fail(ex.ToString()));
        string mine = Guid.NewGuid().ToString("N");
        Task<GrammarMaskCache?>[] same = Enumerable.Range(0, 16).AsParallel().Select(_ => Get(mine)).ToArray();
        Assert.All(same, t => Assert.Same(same[0], t));
        Assert.NotNull(same[0].Result);
        Assert.Equal(1, made);
        // Bounded: a client that never sends the same tools twice keeps no more than the last few.
        for (int i = 0; i < 200; i++) _ = Get(mine + i).Result;
        Task<GrammarMaskCache?> again = Get(mine);
        Assert.NotSame(same[0], again);
        Assert.NotNull(again.Result);
        Assert.Equal(202, made);
    }

    /// <summary>Eight requests at once, each with its own tool: every one is held to its own.</summary>
    [Fact]
    public void Auto_RequestsWithDifferentToolsAtOnce()
    {
        string run = Guid.NewGuid().ToString("N")[..6];
        Parallel.For(0, 64, new ParallelOptions { MaxDegreeOfParallelism = 8 }, i =>
        {
            int own = i % 8;
            var tools = ToolFunction.ParseList($$$"""
                [{"name": "tool_{{{run}}}_{{{own}}}", "parameters": {"type": "object", "properties": {"value_{{{own}}}": {"type": "integer"}}, "required": ["value_{{{own}}}"]}}]
                """);
            GrammarConstraint constraint = Auto(tools);
            Assert.Equal(-1, FirstRejected(constraint, Tokens, $"<tool_call>\n<function=tool_{run}_"));
            for (int digit = 0; digit < 8; digit++)
                Assert.Equal(digit == own, Allowed(constraint, Tokens.LookupToken(digit.ToString())));
            Assert.Equal(-1, FirstRejected(constraint, Tokens, $"{own}>\n<parameter=value_{own}>\n{i}\n</parameter>\n</function>\n</tool_call>"));
            Assert.True(constraint.IsComplete && !constraint.IsDead);
        });
    }

    private static SamplingConfig[] Samplings() =>
    [
        SamplingConfig.Greedy,
        new() { Temperature = 0f, RepetitionPenalty = 1.1f, PresencePenalty = 0.3f },
        new() { Temperature = 0.8f, TopP = 0.9f, TopK = 20, Seed = 11 },
        new() { Temperature = 1f, MinP = 0.05f, Seed = 12 },
    ];

    private static float[] RandomRow(Random rng) => Enumerable.Range(0, Tokens.VocabSize).Select(_ => (float)(rng.NextDouble() * 8 - 4)).ToArray();

    /// <summary>A reply without a call draws the tokens it draws without a grammar, by the paths it draws them on: the row
    /// is never masked, and a greedy reply stays the device's to pick.</summary>
    [Fact]
    public void Auto_AReplyWithoutACallIsDrawnAsWithoutAGrammar()
    {
        int open = Tokens.LookupToken("<tool_call>");
        foreach (SamplingConfig sampling in Samplings())
        {
            var rows = new Random(3);
            SamplingConfig with = sampling.Clone(), without = sampling.Clone();
            with.Grammar = Auto(Desk);
            TokenSampler constrained = new(with), plain = new(without);
            var history = new List<int>();
            for (int step = 0; step < 400; step++)
            {
                float[] row = RandomRow(rows);
                row[open] = -20;
                int expected = plain.Sample((float[])row.Clone(), history);
                Assert.Equal(plain.IsPlainGreedyArgmax, constrained.IsPlainGreedyArgmax);
                Assert.Equal(expected, constrained.Sample(row, history));
                Assert.Equal(1, constrained.GreedyTokens([expected]));
                history.Add(expected);
                with.Grammar.Accept(expected);
            }
            Assert.Equal(0, constrained.GrammarGreedyKept + constrained.GrammarGreedyMasked + constrained.GrammarSampledKept + constrained.GrammarSampledMasked);
            Assert.False(with.Grammar.PrefetchMasks);
        }
    }

    /// <summary>
    /// A model that would end its turn at every token, and otherwise writes anything, opens a call. Whatever comes of it, the
    /// client is never handed a call the grammar should have finished: each call it can run names a declared function, has
    /// its required parameters and values of their types; and a reply that kept to the form lost none.
    /// </summary>
    [Theory]
    [InlineData(0f)]
    [InlineData(1f)]
    public void Auto_WhateverTheModelWrites_NoCallIsHalfWritten(float temperature)
    {
        int eos = 0, wellFormed = 0, masked = 0;
        var letGo = new List<string>();
        int[] tags = Tags.Take(6).Select(Tokens.LookupToken).ToArray();
        int[] closers = new[] { "\"", "}", "]", ">" }.Select(Tokens.LookupToken).ToArray();
        // Between two tags of a call.
        var between = new System.Text.RegularExpressions.Regex(@"(<tool_call>|</tool_call>|</function>|</parameter>|<function=[a-z_]+>)\s*$");
        var form = new System.Text.RegularExpressions.Regex(
            @"^(\s*<tool_call>\s*<function=[^>]+>(\s*<parameter=[^>]+>((?!</parameter>).)*</parameter>)*\s*</function>\s*</tool_call>)+\s*$",
            System.Text.RegularExpressions.RegexOptions.Singleline);
        for (int seed = 0; seed < 400; seed++)
        {
            var rng = new Random(seed);
            GrammarConstraint constraint = Auto(Desk);
            var sampler = new TokenSampler(new SamplingConfig { Temperature = temperature, Seed = seed, Grammar = constraint });
            var ids = new List<int> { Tokens.LookupToken("<tool_call>") };
            constraint.Accept(ids[0]);
            while (ids.Count < 4000)
            {
                float[] row = RandomRow(rng);
                row[eos] = 20;                                                   // it would rather end its turn
                // It knows how to go on, or half knows.
                bool tagsAlone = between.IsMatch(Tokens.Decode(ids.TakeLast(60).ToList()));
                foreach (int next in tagsAlone ? tags : [.. tags, .. closers]) row[next] += seed % 4 == 0 ? 3 : 9;
                int drawn = sampler.Sample(row, ids);
                if (drawn == eos) break;
                ids.Add(drawn);
                constraint.Accept(drawn);
            }
            if (ids.Count >= 4000) Assert.Fail($"seed {seed} never ended: {Tokens.Decode(ids)[..300]}");
            Assert.False(constraint.IsDead);
            masked += sampler.GrammarGreedyMasked + sampler.GrammarSampledMasked;

            string reply = Tokens.Decode(ids);
            (List<string> calls, int unreadable) = Parsed("qwen4exp", Desk, reply);
            if (form.Match(reply) is not { Success: true } whole)
            {
                letGo.Add(reply);
                continue;
            }
            wellFormed++;
            Assert.True(unreadable == 0 && calls.Count == whole.Groups[1].Captures.Count,
                $"seed {seed}: {calls.Count} call(s), {unreadable} unreadable: {reply}");
            foreach (string call in calls)
            {
                ToolFunction tool = Assert.Single(Desk, t => call.StartsWith(t.Name + " ", StringComparison.Ordinal));
                using JsonDocument arguments = JsonDocument.Parse(call[(tool.Name.Length + 1)..]);
                if (tool.Name == "book")
                {
                    Assert.Equal(JsonValueKind.Number, arguments.RootElement.GetProperty("guests").ValueKind);
                    Assert.Equal(JsonValueKind.String, arguments.RootElement.GetProperty("day").ValueKind);
                }
                if (tool.Name == "write_file")
                    Assert.Equal(new[] { "content", "path" }, arguments.RootElement.EnumerateObject().Select(p => p.Name).Order().ToArray());
            }
        }
        Assert.True(wellFormed > 100 && letGo.Count > 20, $"{wellFormed} replies kept to the form, {letGo.Count} were let go: "
            + string.Join(" || ", letGo.Where((_, i) => i % 40 == 1).Select(r => r[..Math.Min(r.Length, 160)])));
        Assert.True(masked > 1000, $"{masked} draws were refused");
    }

    /// <summary>Tokens a step picks without the grammar stop before the one that brings it in.</summary>
    [Fact]
    public void Auto_CountsTheTokensThatLeaveItOut()
    {
        GrammarConstraint constraint = Auto(Desk);
        int[] before = Tokens.Encode("I will.\n").ToArray(), call = Tokens.Encode(Call("ping", "")).ToArray();
        Assert.Equal(before.Length, constraint.CountIdle([.. before, .. call]));
        Assert.Equal(before.Length, constraint.CountIdle(before));
        Assert.Equal(0, constraint.CountIdle(call));
        Assert.True(constraint.IsIdle);                                          // nothing was accepted
        constraint.Accept(call[0]);
        Assert.Equal(0, constraint.CountIdle(before));

        // Spelled out in plain characters, the marker is complete with its last one.
        var letters = new AnthropicMessagesApiTests.CharTokenizer();
        GrammarConstraint spelled = Auto(Desk, tokenizer: letters);
        Assert.Equal("<tool_call".Length, spelled.CountIdle(letters.Encode("<tool_call>\n").ToArray()));
        foreach (int id in letters.Encode("<tool_")) spelled.Accept(id);
        Assert.Equal(4, spelled.CountIdle(letters.Encode("call>").ToArray()));
        // A copy goes its own way.
        GrammarConstraint copy = spelled.Fork();
        foreach (int id in letters.Encode("call>\n<function=")) copy.Accept(id);
        Assert.True(spelled.IsIdle);
        Assert.False(copy.IsIdle);
        Assert.False(Allowed(copy, 'x'));
    }

    /// <summary>A tool with more required parameters than the grammar tracks, and a list whose tools spell out more than it
    /// allows itself: every parameter is still taken in any order, and the call still closes.</summary>
    [Fact]
    public void Auto_ManyRequiredParametersAndManyTools()
    {
        static string Tool(string name, int required, int optional) => "{\"name\":\"" + name + "\",\"parameters\":{\"type\":\"object\",\"properties\":{"
            + string.Join(",", Enumerable.Range(0, required + optional).Select(i => $"\"p{i}\":{{\"type\":\"{(i % 2 == 0 ? "string" : "integer")}\"}}"))
            + "},\"required\":[" + string.Join(",", Enumerable.Range(0, required).Select(i => $"\"p{i}\"")) + "]}}";
        List<ToolFunction> tools = ToolFunction.ParseList("[" + Tool("wide", 9, 3) + ","
            + string.Join(",", Enumerable.Range(0, 80).Select(i => Tool("tool" + i, 5, 20))) + "]");
        foreach (var (name, count) in new[] { ("wide", 9), ("tool0", 5), ("tool79", 5) })
        {
            string parameters = string.Concat(Enumerable.Range(0, count).Reverse().Select(i => Param("p" + i, i % 2 == 0 ? "x" : "1")));
            GrammarConstraint constraint = Auto(tools);
            Assert.Equal(-1, FirstRejected(constraint, Tokens, Call(name, parameters)));
            Assert.True(constraint.IsComplete && !constraint.IsDead);
        }
        // Tracked for the first tools, not for the last ones.
        foreach (var (name, tracked) in new[] { ("tool0", true), ("tool79", false), ("wide", false) })
        {
            GrammarConstraint constraint = Auto(tools);
            Assert.Equal(-1, FirstRejected(constraint, Tokens, $"<tool_call>\n<function={name}>\n"));
            Assert.Equal(!tracked, Allowed(constraint, Tokens.LookupToken("</function>")));
        }
    }

    /// <summary>The routes' switch for one call at a time reaches the sampling configuration, and copies of it.</summary>
    [Fact]
    public void ParallelToolCalls_IsReadFromEveryRoutesRequest()
    {
        static JsonElement Body(string json) => JsonDocument.Parse(json).RootElement;
        Assert.True(SamplingConfigParser.ParseOpenAI(Body("{}")).ParallelToolCalls);
        Assert.True(SamplingConfigParser.ParseOpenAI(Body("{\"parallel_tool_calls\":true}")).ParallelToolCalls);
        Assert.False(SamplingConfigParser.ParseOpenAI(Body("{\"parallel_tool_calls\":false}")).Clone().ParallelToolCalls);
        Assert.True(SamplingConfigParser.ParseAnthropic(Body("{\"tool_choice\":{\"type\":\"auto\"}}")).ParallelToolCalls);
        Assert.False(SamplingConfigParser.ParseAnthropic(Body("{\"tool_choice\":{\"type\":\"auto\",\"disable_parallel_tool_use\":true}}")).ParallelToolCalls);
    }

    /// <summary>Which requests are held to their calls: those of the two tested families that show the model tools and bring
    /// no grammar of their own. The caller's configuration stays as it is.</summary>
    [Fact]
    public void Pipeline_ArmsTheFamiliesWhoseCallsHaveTheGrammar()
    {
        string template = Qwen4ChatProtocolTests.Template.Value;
        var sampling = new SamplingConfig { Temperature = 0.5f };
        SamplingConfig Arm(string architecture, string? chatTemplate, List<ToolFunction>? tools, SamplingConfig config)
            => ChatGenerationPipeline.WithToolCallGrammar(config, Tokens, architecture, chatTemplate!, tools!, thinking: false, NullLogger.Instance);
        foreach (var (architecture, chatTemplate) in new[] { ("qwen4exp", template), ("lfm3", null) })
        {
            SamplingConfig armed = Arm(architecture, chatTemplate, Desk, sampling);
            Assert.NotSame(sampling, armed);
            Assert.True(armed.Grammar!.IsIdle);
            Assert.Equal(0.5f, armed.Temperature);
            Assert.Null(sampling.Grammar);
            Assert.Same(sampling, Arm(architecture, chatTemplate, null, sampling));
            Assert.Same(sampling, Arm(architecture, chatTemplate, [], sampling));
            Assert.Same(armed, Arm(architecture, chatTemplate, Desk, armed));    // one the caller installed stands
        }
        Assert.Same(sampling, Arm("qwen4exp", null, Desk, sampling));             // Flash Next, the same architecture
        Assert.Same(sampling, Arm("qwen35", template, Desk, sampling));
        Assert.Same(sampling, Arm("nemotron_h", null, Desk, sampling));
    }

    [ModelFact("TS_TEST_LFM3_GGUF")]
    public void Auto_LeavesTheRealTokenizationOfCallsAlone() => CheckRealAutoTokenization(Environment.GetEnvironmentVariable("TS_TEST_LFM3_GGUF")!);

    [ModelFact("TS_TEST_QWEN4_35B_MODEL")]
    public void Qwen4_Auto_LeavesTheRealTokenizationOfCallsAlone() => CheckRealAutoTokenization(Environment.GetEnvironmentVariable("TS_TEST_QWEN4_35B_MODEL")!);

    private static void CheckRealAutoTokenization(string modelPath)
    {
        ITokenizer tokenizer;
        using (var gguf = GgufFile.OpenWithoutSiblingShards(modelPath))
            tokenizer = ModelBase.CreateTokenizerFromGguf(gguf);
        foreach (string reply in DeskCalls().Select(c => (string)c[0]))
        {
            GrammarConstraint constraint = Auto(Desk, tokenizer: tokenizer);
            Assert.Equal(-1, FirstRejected(constraint, tokenizer, reply));
            Assert.True(constraint.IsComplete && !constraint.IsDead && !constraint.IsIdle);
        }
        // Qwen4's defect: the end of the turn where the '>' of the close tag was due.
        GrammarConstraint broken = Auto(Desk, tokenizer: tokenizer);
        Assert.Equal(-1, FirstRejected(broken, tokenizer, "<tool_call>\n<function=note>\n<parameter=text>\nx\n</parameter>\n"));
        foreach (int id in tokenizer.Encode("</function", false)) broken.Accept(id);
        Assert.False(broken.IsComplete);
    }
}
