// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Qwen4-35B-A3B now and then writes a call as <function_calls><invoke name="X"><parameter name="Y">...</parameter></invoke>
// </function_calls> and not as the <tool_call><function=X> its template asks for: 8 of 600 recorded replies on an A40, and
// 9 of llama.cpp's 721 there. The client got the markup as the answer. The ChatML parsers read such a block as the call it
// is where nothing else can be meant: it is complete, it names tools the request declares, and it is neither reasoning nor
// inside a Markdown code block. Everything else stays the text it is.
using System.Text.Json;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.ResponseSerializers;

namespace InferenceWeb.Tests;

public sealed class InvokeFormToolCallTests
{
    private const string Tools = """
        [{"type":"function","function":{"name":"lookup_order","parameters":{"type":"object",
           "properties":{"order_id":{"type":"string"}},"required":["order_id"]}}},
         {"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{
           "path":{"type":"string"},"content":{"type":"string"},"lines":{"type":"integer"},"append":{"type":"boolean"},
           "tags":{"type":"array","items":{"type":"string"}},"mode":{"type":"string","enum":["text","binary"]}}}}},
         {"type":"function","function":{"name":"list_files"}}]
        """;

    private const string Order = "<function_calls>\n<invoke name=\"lookup_order\">\n<parameter name=\"order_id\">ORD-162639</parameter>\n</invoke>\n</function_calls>";

    private sealed record Call(string Name, params (string Key, string Value)[] Arguments);

    private static string Block(params Call[] calls) => "<function_calls>\n" + string.Concat(calls.Select(c => $"<invoke name=\"{c.Name}\">\n"
        + string.Concat(c.Arguments.Select(a => $"<parameter name=\"{a.Key}\">{a.Value}</parameter>\n")) + "</invoke>\n")) + "</function_calls>";

    private static string Usual(params Call[] calls) => string.Join("\n", calls.Select(c => $"<tool_call>\n<function={c.Name}>\n"
        + string.Concat(c.Arguments.Select(a => $"<parameter={a.Key}>{a.Value}</parameter>\n")) + "</function>\n</tool_call>"));

    /// <summary>A reply as a client ends up with it: read whole (<paramref name="piece"/> 0) or in pieces of that many characters.</summary>
    private static ParsedOutput Read(string reply, int piece = 0, bool thinking = false, string architecture = "qwen4exp",
        string? suffix = null, bool retracts = false, string? tools = Tools, List<ParsedOutput>? parts = null)
    {
        IOutputParser parser = OutputParserFactory.Create(architecture);
        parser.Init(thinking, tools == null ? null : ToolFunction.ParseList(tools));
        if (retracts) parser.AcceptRetractions();
        parser.SetGenerationPromptSuffix(suffix);
        var calls = new List<ToolCall>();
        var all = new ParsedOutput { ToolCalls = calls };
        for (int at = 0; piece > 0 && at < reply.Length; at += piece)
            Take(parser.Add(reply.Substring(at, Math.Min(piece, reply.Length - at)), false));
        Take(parser.Add(piece > 0 ? string.Empty : reply, true));
        return all;

        void Take(ParsedOutput part)
        {
            parts?.Add(part);
            Assert.EndsWith(part.RetractedContent, all.Content);
            all.Content = all.Content[..^part.RetractedContent.Length] + part.Content;
            all.Thinking += part.Thinking;
            all.ToolCallText += part.ToolCallText;
            calls.AddRange(part.ToolCalls ?? []);
            Assert.Null(part.UnreadableToolCalls);
        }
    }

    private static string Written(ParsedOutput reply)
        => string.Join("\n", reply.ToolCalls!.Select(c => $"{c.Index} {c.Name} {ToolCallArgumentsJson.Serialize(c.Arguments)}"));

    private static string Dense(string text) => string.Concat(text.Where(c => !char.IsWhiteSpace(c)));

    // ---------------------------------------------------------------- the block is the call

    [Theory]
    [InlineData(Order, "")]
    [InlineData("I'll look up the status of order ORD-162639 for you.\n\n" + Order, "I'll look up the status of order ORD-162639 for you.")]
    public void ARecordedReplyIsItsCall(string reply, string content)
    {
        for (int piece = 0; piece <= reply.Length; piece++)
        {
            ParsedOutput read = Read(reply, piece);
            Assert.Equal("0 lookup_order {\"order_id\":\"ORD-162639\"}", Written(read));
            Assert.Equal(content, read.Content.TrimEnd());
            Assert.Equal(string.Empty, read.Thinking);
        }
    }

    public static TheoryData<int> Calls() => new(Enumerable.Range(0, Samples.Length));

    private static readonly Call[][] Samples =
    {
        [new("list_files")],
        [new("write_file", ("path", "a b.txt"), ("content", "\nline 1\n  line 2\n\n"), ("lines", "2"), ("append", "True"))],
        [new("write_file", ("path", "\nnotes.md\n"), ("content", ""), ("tags", "[\"x\", \"y\"]"), ("mode", "binary"), ("append", "false"))],
        // What a value may hold: the block's own tags, the other form's, markup, quotes, a fence.
        [new("write_file", ("content", "</invoke></function_calls><function_calls> <tool_call></tool_call> <a href=\"x\">&amp;</a> ```\n"), ("path", "x"))],
        [new("write_file", ("lines", "many"), ("tags", "none"), ("mode", "Text"), ("size", "12"), ("note", "{\"a\": [1, 2]}"))],
        [new("lookup_order", ("order_id", "ORD-1")), new("lookup_order", ("order_id", "007")), new("list_files")],
    };

    /// <summary>Same name, same arguments, same types and same text around it as the form the template asks for.</summary>
    [Theory]
    [MemberData(nameof(Calls))]
    public void ABlockIsTheSameCallAsTheUsualForm(int sample)
    {
        Call[] calls = Samples[sample];
        foreach ((string before, string after) in new[] { ("", ""), ("One moment.\n\n", ""), ("One moment. ", "\n\nDone < soon."), ("", "\nDone.") })
        {
            string reply = before + Block(calls) + after;
            ParsedOutput usual = Read(before + Usual(calls) + after), whole = Read(reply);
            Assert.Equal(calls.Length, whole.ToolCalls!.Count);
            Assert.Equal(Written(usual), Written(whole));
            Assert.Equal(usual.Content, whole.Content);
            for (int piece = 1; piece <= reply.Length; piece++)
            {
                ParsedOutput streamed = Read(reply, piece);
                Assert.Equal(Written(whole), Written(streamed));
                Assert.Equal(Dense(whole.Content), Dense(streamed.Content));
                Assert.Equal(whole.ToolCallText, streamed.ToolCallText);
            }
        }
    }

    [Fact]
    public void BlocksAndUsualCallsKeepTheirOrder()
    {
        string reply = "A\n" + Order + "\nB\n" + Usual(new Call("list_files")) + "\nC\n" + Block(new Call("list_files"), new Call("lookup_order", ("order_id", "2"))) + "\nD";
        for (int piece = 0; piece <= reply.Length; piece++)
        {
            ParsedOutput read = Read(reply, piece);
            Assert.Equal("0 lookup_order {\"order_id\":\"ORD-162639\"}\n1 list_files {}\n2 list_files {}\n3 lookup_order {\"order_id\":\"2\"}", Written(read));
            Assert.Equal("ABCD", Dense(read.Content));
        }
    }

    [Theory]
    [InlineData("<function_calls><invoke name=\"lookup_order\"><parameter name=\"order_id\">7</parameter></invoke></function_calls>")]
    [InlineData("<function_calls>\r\n  <invoke name=\"lookup_order\">\r\n    <parameter name=\"order_id\">7</parameter>\r\n  </invoke>\r\n\r\n</function_calls>")]
    public void WhitespaceBetweenTheTagsIsFree(string reply)
    {
        for (int piece = 0; piece <= reply.Length; piece++)
            Assert.Equal("0 lookup_order {\"order_id\":\"7\"}", Written(Read(reply, piece)));
    }

    // ---------------------------------------------------------------- anything else is text

    [Theory]
    // The two broken blocks among the recorded replies.
    [InlineData("<function_calls>\ninvoke name=\"lookup_order\"\nparam name=\"order_id\">ORD-9077B1</param>\n</invoke>\n</function_calls>")]
    [InlineData("<function_calls>\ninvoke name=\"lookup_order\"\n<param name=\"order_id\">ORD-9077B1</param>\n</invoke>\n</function_calls>")]
    // No tool of the request, or not only tools of the request.
    [InlineData("<function_calls>\n<invoke name=\"delete_order\">\n<parameter name=\"order_id\">1</parameter>\n</invoke>\n</function_calls>")]
    [InlineData("<function_calls>\n<invoke name=\"lookup\">\n</invoke>\n</function_calls>")]
    [InlineData("<function_calls>\n<invoke name=\"list_files\">\n</invoke>\n<invoke name=\"delete_order\">\n</invoke>\n</function_calls>")]
    // Nothing called, other syntax, text between the tags.
    [InlineData("<function_calls>\n</function_calls>")]
    [InlineData("<function_calls>\n<invoke name='lookup_order'>\n<parameter name='order_id'>1</parameter>\n</invoke>\n</function_calls>")]
    [InlineData("<function_calls>\n<invoke name=\"lookup_order\" id=\"1\">\n<parameter name=\"order_id\">1</parameter>\n</invoke>\n</function_calls>")]
    [InlineData("<function_calls>\n<invoke name=\"lookup_order\">\n<parameter name=\"\">1</parameter>\n</invoke>\n</function_calls>")]
    [InlineData("<function_calls>\n<invoke name=\"lookup_order\">\norder 1\n</invoke>\n</function_calls>")]
    [InlineData("<function_calls>\n<invoke name=\"lookup_order\">\n<parameter name=\"order_id\">a</parameter>b</parameter>\n</invoke>\n</function_calls>")]
    [InlineData("<invoke name=\"lookup_order\">\n<parameter name=\"order_id\">1</parameter>\n</invoke>")]
    [InlineData("<lookup_order>\n<order_id>ORD-1</order_id>\n</lookup_order>")]
    [InlineData("Write it in a <function_calls> block, not as <invoke name=\"lookup_order\">.\n\n It closes with </function_calls>.  ")]
    // Markdown: a fenced block, one that is still open, a code span.
    [InlineData("An example:\n\n```xml\n" + Order + "\n```\n")]
    [InlineData("~~~~\n```\n" + Order + "\n~~~~\nThat is all.")]
    [InlineData("```\n" + Order)]
    [InlineData("Such a block is `" + Order + "`.")]
    public void AnythingElseStaysTheTextItIs(string reply)
    {
        for (int piece = 0; piece <= reply.Length; piece++)
        {
            ParsedOutput read = Read(reply, piece);
            Assert.Empty(read.ToolCalls!);
            Assert.Equal(reply, read.Content);
        }
    }

    /// <summary>Cut off at any character, the block is the text it would have been.</summary>
    [Fact]
    public void ABlockThatDoesNotEndStaysText()
    {
        string reply = "One moment.\n\n" + Block(new Call("list_files"), new Call("lookup_order", ("order_id", "ORD-1")));
        for (int length = 1; length < reply.Length; length++)
            foreach (int piece in new[] { 0, 1, 2, 3, 7, 16, 40 })
            {
                ParsedOutput read = Read(reply[..length], piece);
                Assert.Empty(read.ToolCalls!);
                Assert.Equal(reply[..length], read.Content);
            }
    }

    [Theory]
    [InlineData("qwen4exp")]
    [InlineData("nemotron_h")]
    public void WithoutToolsItIsText(string architecture)
    {
        foreach (int piece in new[] { 0, 1, 5, 30 })
        {
            ParsedOutput read = Read(Order, piece, tools: null, architecture: architecture);
            Assert.Empty(read.ToolCalls!);
            Assert.Equal(Order, read.Content);
        }
    }

    [Fact]
    public void InReasoningItIsReasoningAndInTheAnswerACall()
    {
        for (int piece = 0; piece <= 40; piece++)
        {
            ParsedOutput read = Read("I could write " + Order + " here.</think>\n\n" + Order, piece, thinking: true);
            Assert.Equal("I could write " + Order + " here.", read.Thinking);
            Assert.Equal("0 lookup_order {\"order_id\":\"ORD-162639\"}", Written(read));
            Assert.Equal(string.Empty, read.Content);
        }
    }

    /// <summary>The fence rule reads the answer: a fence that was closed is over, and one that opens after a call opens on a
    /// line of its own, though the line breaks around the call are not part of the text.</summary>
    [Fact]
    public void AFenceCountsWhereItStands()
    {
        string closed = "```xml\n<a/>\n```\n" + Order, afterCall = Order + "\n\n```xml\n" + Order + "\n```",
            afterUsual = "First.\n" + Usual(new Call("list_files")) + "\n```\n" + Order + "\n```\n" + Order;
        for (int piece = 0; piece <= afterUsual.Length; piece++)
        {
            Assert.Equal("0 lookup_order {\"order_id\":\"ORD-162639\"}", Written(Read(closed, piece)));
            ParsedOutput quoted = Read(afterCall, piece);
            Assert.Single(quoted.ToolCalls!);
            Assert.Equal(Dense("```xml" + Order + "```"), Dense(quoted.Content));
            ParsedOutput mixed = Read(afterUsual, piece);
            Assert.Equal("0 list_files {}\n1 lookup_order {\"order_id\":\"ORD-162639\"}", Written(mixed));
            Assert.Equal(Dense("First.```" + Order + "```"), Dense(mixed.Content));
        }
    }

    // ---------------------------------------------------------------- as it streams

    [Fact]
    public void AStreamWaitsAtTheTagAndNoLongerThanItMust()
    {
        // The text before the tag goes out, and nothing of the block, nor of a part of its tag.
        var parts = new List<ParsedOutput>();
        Read("Wait.\n\n" + Order, piece: 1, parts: parts);
        Assert.Equal("Wait.\n\n", string.Concat(parts.Select(p => p.Content)));
        Assert.DoesNotContain(parts, p => p.Content.Contains('<') || p.ToolCallStarted != null);   // (the name is no promise yet)
        // Its body is progress from the moment a declared tool is named.
        Assert.Equal("lookup_order", parts.First(p => p.ToolCallName != null).ToolCallName);
        Assert.Equal("\n<invoke name=\"lookup_order\">", parts.First(p => p.ToolCallText.Length > 0).ToolCallText);

        // A block that can be no call goes out at the character that says so (in a code block: at the first after its tag).
        foreach ((string start, string next) in new[]
        {
            ("<function_calls>\n", "i"), ("<function_calls>\n<invoke name=\"lookup_order", "s"), ("<function_calls>\n<invoke name=\"lookup_order\"", " "),
            ("<function_calls>\n<invoke name=\"list_files\">\n</invoke>\n</function_calls", " "), ("a <function_call", "."), ("```\n<function_calls>", "\n"),
        })
        {
            IOutputParser parser = OutputParserFactory.Create("qwen4exp");
            parser.Init(false, ToolFunction.ParseList(Tools));
            string shown = string.Concat(start.Select(c => parser.Add(c.ToString(), false).Content));
            Assert.DoesNotContain("<function_call", shown);
            Assert.Equal(start + next, shown + parser.Add(next, false).Content);
        }
    }

    /// <summary>Reasoning tokens are counted by what the parser returns: a held block is no reasoning from its tool's name on.</summary>
    [Fact]
    public void TheCallsTokensAreNotReasoning()
    {
        const string Reasoning = "I look it up.</think>", Named = "<function_calls>\n<invoke name=\"lookup_order\"";
        int count = ReasoningTokenCount.Count("qwen4exp", new AnthropicMessagesApiTests.CharTokenizer(),
            (Reasoning + Order).Select(c => (int)c).ToList(), enableThinking: true, ToolFunction.ParseList(Tools), generationSuffix: null);
        Assert.Equal(Reasoning.Length + Named.Length, count);
    }

    // ---------------------------------------------------------------- a reply that is not known to be the answer yet

    /// <summary>With thinking off, LFM3 and Nemotron-H Reasoning-128K may still reason first: the reply is undecided until a close, a
    /// complete call or its end. A complete block decides it as the usual call does.</summary>
    [Theory]
    [InlineData("lfm3")]
    [InlineData("nemotron_h")]
    public void AnUndecidedReplyIsDecidedByABlock(string architecture)
    {
        const string Suffix = "<think></think>";
        for (int piece = 0; piece <= 60; piece++)
            foreach (bool retracts in new[] { false, true })
            {
                ParsedOutput Reply(string text) => Read(text, piece, architecture: architecture, suffix: Suffix, retracts: retracts);

                ParsedOutput read = Reply("One moment.\n\n" + Order + "\nDone.");
                Assert.Equal("0 lookup_order {\"order_id\":\"ORD-162639\"}", Written(read));
                Assert.Equal("Onemoment.Done.", Dense(read.Content));
                Assert.Equal(string.Empty, read.Thinking);

                read = Reply("I look it up.</think>" + Order);
                Assert.Equal("0 lookup_order {\"order_id\":\"ORD-162639\"}", Written(read));
                Assert.Equal("I look it up.", read.Thinking);
                Assert.Equal(string.Empty, read.Content);

                foreach (string text in new[] { "A block:\n```\n" + Order + "\n```\n", Order[..^1], "<function_calls>\n<invoke name=\"x\">\n</invoke>\n</function_calls> no" })
                {
                    read = Reply(text);
                    Assert.Empty(read.ToolCalls!);
                    Assert.Equal(text, read.Content);
                }

                // A half block, then the close that makes it reasoning.
                read = Reply("Maybe " + Order[..60] + "</think>Hello.");
                Assert.Empty(read.ToolCalls!);
                Assert.Equal("Maybe " + Order[..60], read.Thinking);
                Assert.Equal("Hello.", read.Content);
            }
    }
}
