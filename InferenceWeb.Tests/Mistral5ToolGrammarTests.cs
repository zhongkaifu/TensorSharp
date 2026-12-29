// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Server;
using TensorSharp.Server.ProtocolAdapters;

namespace InferenceWeb.Tests;

/// <summary>
/// <see cref="Mistral5ToolGrammar"/> over a vocabulary of single characters plus the format's control tokens, so that every byte of a reply
/// is a sampling decision: what the grammar admits and what it masks, and that the replies it admits parse back into their calls.
/// </summary>
public class Mistral5ToolGrammarTests
{
    private const string Arch = "nemochonk";

    private static readonly List<ToolFunction> Tools = ToolFunction.ParseList("""
        [
          {"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}},
          {"name": "get", "parameters": {"type": "object",
            "properties": {"city": {"type": "integer"}, "how": {"$ref": "#/$defs/Unit"}}, "required": ["city", "how"],
            "$defs": {"Unit": {"type": "object", "properties": {"unit": {"type": "boolean"}}, "required": ["unit"]}}}},
          {"name": "ping", "parameters": {"type": "object", "properties": {}}},
          {"name": "anything"}
        ]
        """);

    private static readonly string[] Tags = { "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[INST]" };

    /// <summary>EOS, the control tokens, then one token per character.</summary>
    private sealed class CharTokenizer(bool tells) : ITokenizer, ISpecialTokenVocabulary
    {
        public string[] Vocab { get; } = new[] { "</s>" }.Concat(Tags).Append("\n").Concat(Enumerable.Range(' ', '~' - ' ' + 1).Select(c => ((char)c).ToString())).Append("ü").ToArray();
        public int BosTokenId => -1;
        public int[] EosTokenIds => [0];
        public int VocabSize => Vocab.Length;
        public bool TellsSpecialTokensFromText => tells;
        public IReadOnlyCollection<int> SpecialTokenIds => Enumerable.Range(0, Tags.Length + 1).ToArray();
        /// <summary>What stands between ‹ and › is quoted: its tags are characters, as a model writes about them.</summary>
        public List<int> Encode(string text, bool addSpecial = true)
        {
            var ids = new List<int>();
            bool quoted = false;
            for (int at = 0; at < text.Length;)
            {
                if (text[at] is '‹' or '›') { quoted = text[at++] == '‹'; continue; }
                string piece = (quoted ? null : Tags.FirstOrDefault(tag => string.CompareOrdinal(text, at, tag, 0, tag.Length) == 0)) ?? text[at].ToString();
                ids.Add(LookupToken(piece));
                at += piece.Length;
            }
            return ids;
        }
        public string Decode(List<int> ids) => string.Concat(ids.Select(id => Vocab[id]));
        public void AppendTokenBytes(int tokenId, List<byte> bytes) => bytes.AddRange(Encoding.UTF8.GetBytes(Vocab[tokenId]));
        public bool IsEos(int tokenId) => tokenId == 0;
        public int LookupToken(string token) => Array.IndexOf(Vocab, token);
    }

    /// <summary>The format's own vocabulary, and one that takes text for the token it spells.</summary>
    private static readonly CharTokenizer Tokens = new(tells: true), OtherTokens = new(tells: false);

    private static string Call(string name, string arguments) => $"[TOOL_CALLS]{name}[ARGS]{arguments}";

    private static string Unquoted(string reply) => reply.Replace("‹", "").Replace("›", "");

    /// <summary>What of <paramref name="reply"/> the constraint takes before it masks a token: all of it where it masks none.</summary>
    private static string Taken(GrammarConstraint constraint, string reply)
    {
        var taken = new StringBuilder();
        foreach (int id in Tokens.Encode(reply))
        {
            // The answer for one token is the mask's.
            bool[] kept = Enumerable.Range(0, Tokens.VocabSize).Select(token => constraint.KeepsLogit(token, Tokens.VocabSize, allowEos: false)).ToArray();
            ulong[] mask = constraint.CurrentMask();
            Assert.Equal(Enumerable.Range(0, Tokens.VocabSize).Select(token => (mask[token >> 6] & (1UL << (token & 63))) != 0), kept);
            if (!kept[id]) break;
            constraint.Accept(id);
            taken.Append(Tokens.Vocab[id]);
        }
        return taken.ToString();
    }

    /// <summary>The reply passes token by token, may end where it ends, and reads as <paramref name="calls"/> calls.</summary>
    private static void AssertTaken(GrammarConstraint constraint, string reply, int calls, CharTokenizer? tokens = null)
    {
        Assert.Equal(Unquoted(reply), Taken(constraint, reply));
        Assert.True(constraint.IsComplete && !constraint.IsDead, "the reply does not complete the grammar");
        var parser = OutputParserFactory.Create(Arch);
        parser.Init(true, Tools);
        ParsedOutput parsed = parser.Add((tokens ?? Tokens).DecodeReply(Tokens.Encode(reply)), true);
        Assert.Empty(parsed.UnreadableToolCalls ?? []);
        Assert.Equal(calls, parsed.ToolCalls?.Count ?? 0);
        Assert.All(parsed.ToolCalls ?? [], call => Assert.False(call.EndedWithReply));
    }

    private static GrammarConstraint Forced(Mistral5ToolChoice choice = Mistral5ToolChoice.Required, string? name = null, bool parallel = true, CharTokenizer? tokens = null)
        => Mistral5ToolGrammar.Compile(Tools, choice, name, parallel).NewConstraint(tokens ?? Tokens, thinking: false);

    private static GrammarConstraint Auto(bool parallel = true, List<ToolFunction>? tools = null, CharTokenizer? tokens = null)
        => Mistral5ToolGrammar.OnDemand(tools ?? Tools, tokens ?? Tokens, parallel, reason => Assert.Fail(reason));

    public static TheoryData<string, int> Replies => new()
    {
        { Call("get_weather", "{\"city\": \"Paris\"}"), 1 },
        { Call("get_weather", "{\"city\":\"S\\u00fcd \\\"b\\\" ‹[ARGS]› ü\",\"unit\":\"celsius\"}"), 1 },
        // Two functions with a parameter of one name and different types, one's name the beginning of the other's.
        { Call("get", "{\"city\": 7, \"how\": {\"unit\": true}}") + Call("get_weather", "{\"city\": \"7\"}"), 2 },
        { Call("ping", "{}") + Call("ping", "{}") + Call("anything", "{\"a\": [1, {\"b\": null}]}"), 3 },
        { Call("get_weather", "{\n  \"city\": \"Oslo\"\n}\n") + Call("ping", "{ }"), 2 },
    };

    [Theory]
    [MemberData(nameof(Replies))]
    public void WellFormedCallsPass(string calls, int count)
    {
        const string Reasoning = "[THINK]The user wants a call: \"‹[TOOL_CALLS]›\" opens one.[/THINK]";
        foreach (CharTokenizer tokens in new[] { Tokens, OtherTokens })
        {
            AssertTaken(Forced(tokens: tokens), Reasoning + calls, count, tokens);
            AssertTaken(Auto(tokens: tokens), Reasoning + calls, count, tokens);
        }
        AssertTaken(Auto(), Reasoning + "Let me look: a[0] < b, ‹[TOOL_CALLS]› and so on.\n" + calls, count);
        AssertTaken(Auto(), "[THINK]I call right here: " + calls, count);
        // One call at a time: the reply ends with the first one.
        foreach (GrammarConstraint one in new[] { Forced(parallel: false), Auto(parallel: false) })
        {
            string first = calls.LastIndexOf("[TOOL_CALLS]", StringComparison.Ordinal) is > 0 ? calls[..calls.IndexOf("[TOOL_CALLS]", 1, StringComparison.Ordinal)] : calls;
            Assert.Equal(Unquoted(Reasoning + first), Taken(one, Reasoning + calls));
            Assert.True(one.IsComplete);
        }
    }

    [Theory]
    [InlineData("Here is a joke.", "")]
    [InlineData("[INST]", "")]
    [InlineData("[TOOL_CALLS]nothing[ARGS]{}", "[TOOL_CALLS]")]
    [InlineData("[TOOL_CALLS]get[ARGS]{\"city\": \"7\"", "[TOOL_CALLS]get[ARGS]{\"city\": ")]
    [InlineData("[TOOL_CALLS]get[ARGS]{\"city\": 7}", "[TOOL_CALLS]get[ARGS]{\"city\": 7")]
    [InlineData("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"a\", \"unit\": \"kelvin\"}", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"a\", \"unit\": \"")]
    [InlineData("[TOOL_CALLS]get_weather[ARGS]{}", "[TOOL_CALLS]get_weather[ARGS]{")]
    [InlineData("[TOOL_CALLS]ping[ARGS]{\"a\": 1}", "[TOOL_CALLS]ping[ARGS]{")]
    [InlineData("[TOOL_CALLS]ping[ARGS]{} and more", "[TOOL_CALLS]ping[ARGS]{} ")]
    public void ARequiredCallIsOneOfTheFunctionsSchemas(string reply, string taken)
    {
        GrammarConstraint constraint = Forced();
        Assert.Equal("[THINK]No tool.[/THINK]" + taken, Taken(constraint, "[THINK]No tool.[/THINK]" + reply));
        Assert.Equal(taken.EndsWith("{} ", StringComparison.Ordinal), constraint.IsComplete);   // (the end of a turn is refused as long as no call is whole)
    }

    [Fact]
    public void ANamedChoiceIsOneCallOfThatFunction()
    {
        string weather = Call("get_weather", "{\"city\": \"Paris\"}");
        AssertTaken(Forced(Mistral5ToolChoice.Named, "get_weather"), "[THINK]Hm.[/THINK]" + weather, 1);
        Assert.Equal("[THINK][/THINK]" + weather, Taken(Forced(Mistral5ToolChoice.Named, "get_weather"), "[THINK][/THINK]" + weather + weather));
        Assert.Equal("[THINK][/THINK][TOOL_CALLS]", Taken(Forced(Mistral5ToolChoice.Named, "get_weather"), "[THINK][/THINK]" + Call("ping", "{}")));
        // (Of two names that begin alike, the shorter one ends where its arguments begin.)
        Assert.Equal("[THINK][/THINK][TOOL_CALLS]get", Taken(Forced(Mistral5ToolChoice.Named, "get"), "[THINK][/THINK]" + weather));
        Assert.Throws<NotSupportedException>(() => Mistral5ToolGrammar.Compile(Tools, Mistral5ToolChoice.Named, "nothing"));
    }

    /// <summary>
    /// Plain tokens that spell a mark are not the mark: the parser sees no call there, and a required one would come to nothing. Nor is a
    /// control token a part of a string.
    /// </summary>
    [Theory]
    [InlineData("‹[TOOL_CALLS]›ping[ARGS]{}", "")]
    [InlineData("[TOOL_CALLS]ping‹[ARGS]›{}", "[TOOL_CALLS]ping")]
    [InlineData("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"[ARGS]\"}", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"")]
    [InlineData("[TOOL_CALLS]get_weather[ARGS]{\"city\": \"‹[ARGS]›\"}‹[TOOL_CALLS]›", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"[ARGS]\"}")]
    public void TheMarksOfACallAreControlTokens(string reply, string taken)
    {
        const string Reasoning = "[THINK]x[/THINK]";
        Assert.Equal(Reasoning + taken, Taken(Forced(), Reasoning + reply));
        if (taken.Length > 0) Assert.Equal(Reasoning + taken, Taken(Auto(), Reasoning + reply));   // (else no call to hold to its form)
        // Where text that spells a mark is the mark, as in a file of another pre-tokenizer, it passes for it.
        Assert.Equal(Unquoted(Reasoning + reply), Taken(Forced(tokens: OtherTokens), Reasoning + reply.Replace("}‹[TOOL_CALLS]›", "}")) + (reply.EndsWith('›') ? "[TOOL_CALLS]" : ""));
    }

    /// <summary>A reply may leave its reasoning out, as the rest of a begun answer does: it is held to the call from its first token.</summary>
    [Fact]
    public void ACallIsRequiredOfAReplyWithoutReasoning()
    {
        foreach (string call in new[] { Call("ping", "{}"), "[THINK]x[/THINK]" + Call("ping", "{}") }) AssertTaken(Forced(), call, 1);
        foreach (string other in new[] { "Paris.", "\n", "[/THINK]", "‹[THINK]›x", "‹[TOOL_CALLS]›ping", "[ARGS]" })
        {
            GrammarConstraint constraint = Forced();
            Assert.False(constraint.IsActive || constraint.IsIdle || constraint.IsComplete || constraint.Fork().IsComplete);
            Assert.Equal(0, constraint.CountIdle([Tokens.LookupToken("[THINK]")]));
            Assert.Equal("", Taken(constraint, other));
        }
        // A thinking budget has its part in the reply: it is not one that a grammar shapes from the first token on.
        var sampling = new SamplingConfig { Grammar = Forced() };
        SamplingConfig budgeted = ChatGenerationPipeline.WithThinkingBudget(sampling, Tokens, Arch, 100, out bool installed);
        Assert.True(installed && budgeted.ThinkingBudget != null);
        AssertTaken(budgeted.Grammar!, "[THINK]x[/THINK]" + Call("ping", "{}"), 1);
    }

    /// <summary>A call the model opened itself: what would lose it is refused, and what only a schema would mind is not.</summary>
    [Theory]
    [InlineData("nothing[ARGS]{}", "")]
    [InlineData("get_weather[ARGS]Paris", "get_weather[ARGS]")]
    [InlineData("get_weather[ARGS]{\"city\": \"a\nb\"}", "get_weather[ARGS]{\"city\": \"a")]
    [InlineData("get_weather[ARGS]{\"city\": Paris}", "get_weather[ARGS]{\"city\": ")]
    [InlineData("get_weather[ARGS]{\"city\": \"a\"} Done.", "get_weather[ARGS]{\"city\": \"a\"} ")]
    [InlineData("get_weather[ARGS]{\"unit\": \"kelvin\", \"town\": -1.5e3, \"city\": null}", null)]
    [InlineData("ping[ARGS]{\"a\": 1}", null)]
    [InlineData("get[ARGS] {}", null)]
    public void ACallTheModelOpensIsHeldToItsForm(string call, string? taken)
    {
        const string Before = "[THINK]x[/THINK]I will look. [TOOL_CALLS]";
        GrammarConstraint constraint = Auto();
        Assert.Equal(Before + (taken ?? call), Taken(constraint, Before + call));
        Assert.Equal(taken?.EndsWith("} ", StringComparison.Ordinal) ?? true, constraint.IsComplete);
    }

    /// <summary>Until the model writes the control token of a call, an auto choice has no part in the draws.</summary>
    [Fact]
    public void AReplyWithoutACallIsFree()
    {
        const string Reply = "[THINK]Call ‹[TOOL_CALLS]ping[ARGS]›? No.[/THINK]No tool is needed: ‹[TOOL_CALLS]›x[1] = {\"a\": 1}.";
        GrammarConstraint constraint = Auto();
        foreach (int id in Tokens.Encode(Reply))
        {
            Assert.True(constraint.IsIdle && constraint.IsComplete);
            constraint.Accept(id);
        }
        Assert.True(constraint.IsIdle && constraint.IsComplete && constraint.Fork().IsIdle);
        Assert.Equal(Tokens.Encode(Reply).Count, constraint.CountIdle(Tokens.Encode(Reply).ToArray()));
        List<int> next = Tokens.Encode("Now: [TOOL_CALLS]ping");
        Assert.Equal(5, constraint.CountIdle(next.ToArray()));
        foreach (int id in next.Take(6)) constraint.Accept(id);
        Assert.False(constraint.IsIdle || constraint.IsComplete);
    }

    [Theory]
    [InlineData("two words", "{\"type\":\"object\"}")]
    [InlineData("a[b", "{\"type\":\"object\"}")]
    [InlineData("", "{\"type\":\"object\"}")]
    [InlineData("run", "[]")]
    [InlineData("run", "not JSON")]
    public void ToolsItCannotBeWrittenFor(string name, string schema)
    {
        var tools = new List<ToolFunction> { new() { Name = name, ParametersSchemaJson = schema } };
        Assert.Throws<NotSupportedException>(() => Mistral5ToolGrammar.Compile(tools, Mistral5ToolChoice.Required));
        if (name == "run") return;   // an auto choice reads no schema
        string? declined = null;
        GrammarConstraint constraint = Mistral5ToolGrammar.OnDemand(tools, Tokens, true, reason => declined = reason);
        const string Reply = "[/THINK][TOOL_CALLS]anything at all";
        Assert.Equal(Reply, Taken(constraint, Reply));
        Assert.Contains("function names", declined);
    }

    [Fact]
    public void ADuplicateOrTooManyFunctionsAreRefusedWhereACallIsRequired()
    {
        ToolFunction F(string name) => new() { Name = name };
        Assert.Throws<NotSupportedException>(() => Mistral5ToolGrammar.Compile([F("a"), F("a")], Mistral5ToolChoice.Required));
        List<ToolFunction> many = Enumerable.Range(0, 200).Select(i => F("tool_" + i)).ToList();
        Assert.Throws<NotSupportedException>(() => Mistral5ToolGrammar.Compile(many, Mistral5ToolChoice.Required));
        AssertTaken(Auto(tools: many), "[/THINK]" + Call("tool_199", "{\"x\": 1}"), 1);
    }

    /// <summary>A grammar as a part of another: only its rules' names change, not its literals, classes and counts.</summary>
    [Fact]
    public void WithPrefix_RenamesTheRulesOnly()
    {
        Assert.Equal("p-root ::= \"root \\\" ws\" p-ws [a-z\\]x] (p-ws | p-b-1){0,20} p-b-1*\np-ws ::= [ \\t]{2}\np-b-1 ::= \"b\" # b\n".Replace("# b", "# p-b"),
            Grammar.WithPrefix("root ::= \"root \\\" ws\" ws [a-z\\]x] (ws | b-1){0,20} b-1*\nws ::= [ \\t]{2}\nb-1 ::= \"b\" # b\n", "p-"));
        // Every schema's rules under a prefix take what they take without it.
        string schema = Tools[1].ParametersSchemaJson!, alone = JsonSchemaGrammarCompiler.Compile(schema);
        string part = "root ::= f0-root\n" + Grammar.WithPrefix(alone, "f0-");
        foreach (string text in new[] { "{\"city\": 7, \"how\": {\"unit\": true}}", "{\"city\": 7}", "{\"city\": 7, \"how\": {\"unit\": 1}}" })
        {
            bool Takes(string gbnf)
            {
                var matcher = new GrammarMatcher(Grammar.Parse(gbnf));
                return text.Aggregate(matcher.InitialState, (state, c) => matcher.AcceptCodePoint(state, c)).CanTerminate;
            }
            Assert.Equal(Takes(alone), Takes(part));
        }
    }

    [Fact]
    public void Adapter_CompilesTheChoiceOfTheRequest()
    {
        static JsonElement Body(string json) => JsonDocument.Parse(json).RootElement;
        IToolCallGrammar? Of(string body, StructuredOutputFormat? format = null) => OpenAIChatAdapter.PrepareToolGrammar(Arch, null, Body(body), Tools, Tools, format);
        foreach (string free in new[] { "{}", "{\"tool_choice\":\"auto\"}", "{\"tool_choice\":\"none\"}", "{\"parallel_tool_calls\":false}" }) Assert.Null(Of(free));
        Assert.Equal(Mistral5ToolChoice.Required, Assert.IsType<Mistral5ToolGrammar>(Of("{\"tool_choice\":\"required\"}")).Choice);
        const string Named = "{\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"ping\"}}}";
        var named = Assert.IsType<Mistral5ToolGrammar>(Of(Named));
        Assert.Equal(Mistral5ToolChoice.Named, named.Choice);
        Assert.Contains("\"ping\"", named.Source);
        Assert.DoesNotContain("get_weather", named.Source);
        // One call where the request says so.
        string two = "[THINK][/THINK]" + Call("ping", "{}") + Call("ping", "{}");
        Assert.Equal(two, Taken(Of("{\"tool_choice\":\"required\"}")!.NewConstraint(Tokens, true), two));
        Assert.Equal("[THINK][/THINK]" + Call("ping", "{}"), Taken(Of("{\"tool_choice\":\"required\",\"parallel_tool_calls\":false}")!.NewConstraint(Tokens, true), two));
        Assert.Throws<NotSupportedException>(() => Of(Named, StructuredOutputFormat.JsonObject()));
        // Families without a grammar of their own take the choice as they did.
        Assert.Null(OpenAIChatAdapter.PrepareToolGrammar("nemotron_h", null, Body("{\"tool_choice\":\"required\"}"), Tools, Tools, null));
    }

    [Fact]
    public void Pipeline_ArmsTheCallsOfAnAutoChoice()
    {
        var sampling = new SamplingConfig { Temperature = 0.5f, ParallelToolCalls = false };
        SamplingConfig Arm(List<ToolFunction>? tools, SamplingConfig config)
            => ChatGenerationPipeline.WithToolCallGrammar(config, Tokens, Arch, null!, tools!, thinking: true, NullLogger.Instance);
        SamplingConfig armed = Arm(Tools, sampling);
        Assert.True(armed.Grammar!.IsIdle);
        Assert.Null(sampling.Grammar);
        Assert.Same(sampling, Arm(null, sampling));
        Assert.Same(armed, Arm(Tools, armed));
        string one = "[/THINK]" + Call("ping", "{}");
        Assert.Equal(one, Taken(armed.Grammar, one + Call("ping", "{}")));
    }
}
