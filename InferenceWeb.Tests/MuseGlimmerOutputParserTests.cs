// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
//
// Unit tests for the Muse-Glimmer streaming output parser. Muse-Glimmer frames
// every assistant message as
//   <|start|>assistant[ to=RECIPIENT]<|message|>BODY<|eom|>   (more this turn)
//   <|start|>assistant<|message|>BODY<|eot|>                  (turn over)
// with the reasoning channel addressed "to=self" and tool calls addressed to the
// tool, carrying an ATEM XML body. Before this parser existed the architecture
// fell through to PassthroughOutputParser, so every reply began with the literal
// text " to=self<|message|>" and streamed the whole chain of thought as content.
// These run without a model.

using System.Collections.Generic;
using System.Text;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

public class MuseGlimmerOutputParserTests
{
    private static IOutputParser NewParser()
    {
        var p = OutputParserFactory.Create("muse-glimmer");
        p.Init(enableThinking: true, tools: new List<ToolFunction>());
        return p;
    }

    /// <summary>Feed the text one character at a time to exercise the streaming holdback.</summary>
    private static (string content, string thinking, List<ToolCall> calls) StreamCharByChar(string text)
    {
        var p = NewParser();
        var content = new StringBuilder();
        var thinking = new StringBuilder();
        var calls = new List<ToolCall>();
        for (int i = 0; i < text.Length; i++)
        {
            var r = p.Add(text[i].ToString(), done: i == text.Length - 1);
            content.Append(r.Content);
            thinking.Append(r.Thinking);
            if (r.ToolCalls != null) calls.AddRange(r.ToolCalls);
        }
        return (content.ToString(), thinking.ToString(), calls);
    }

    private static (string content, string thinking, List<ToolCall> calls) ParseWhole(string text)
    {
        var p = NewParser();
        var r = p.Add(text, done: true);
        return (r.Content, r.Thinking, r.ToolCalls ?? new List<ToolCall>());
    }

    [Fact]
    public void FactoryReturnsMuseGlimmerParser()
    {
        Assert.IsType<MuseGlimmerOutputParser>(OutputParserFactory.Create("muse-glimmer"));
        Assert.True(OutputParserFactory.IsAlwaysRequired("muse-glimmer"));
    }

    [Fact]
    public void SelfChannelBecomesThinking_AnswerBecomesContent()
    {
        // The prompt ends at "<|start|>assistant", so generation resumes mid-header.
        const string gen =
            " to=self<|message|>Rayleigh scattering. Keep it to four sentences.<|eom|>" +
            "<|start|>assistant<|message|>The sky is blue because air scatters short wavelengths.<|eot|>";

        var (content, thinking, calls) = ParseWhole(gen);
        Assert.Equal("The sky is blue because air scatters short wavelengths.", content);
        Assert.Equal("Rayleigh scattering. Keep it to four sentences.", thinking);
        Assert.Empty(calls);
        // No framing leaks into either stream.
        Assert.DoesNotContain("<|", content);
        Assert.DoesNotContain("to=self", content);
    }

    [Fact]
    public void StreamingCharByChar_MatchesWholeParse()
    {
        const string gen =
            " to=self<|message|>think a<|eom|><|start|>assistant<|message|>answer b<|eot|>";
        var whole = ParseWhole(gen);
        var streamed = StreamCharByChar(gen);
        Assert.Equal(whole.content, streamed.content);
        Assert.Equal(whole.thinking, streamed.thinking);
        Assert.Equal("answer b", streamed.content);
        Assert.Equal("think a", streamed.thinking);
    }

    [Fact]
    public void NoReasoningChannel_AnswerStillParsed()
    {
        var (content, thinking, _) = ParseWhole("<|message|>Direct answer.<|eot|>");
        Assert.Equal("Direct answer.", content);
        Assert.Equal("", thinking);
    }

    [Fact]
    public void TruncatedGeneration_FlushesPartialContent()
    {
        // max_tokens hit mid-answer: no closing <|eot|> is ever emitted.
        var (content, thinking, _) = ParseWhole(
            " to=self<|message|>reasoning<|eom|><|start|>assistant<|message|>partial ans");
        Assert.Equal("partial ans", content);
        Assert.Equal("reasoning", thinking);
    }

    [Fact]
    public void AtemToolCall_ParsedWithTypedArguments()
    {
        const string gen =
            " to=self<|message|>Need the weather.<|eom|>" +
            "<|start|>assistant to=weather.get<|message|><atem:function_calls>\n" +
            "<atem:invoke name=\"weather.get\">\n" +
            "<atem:parameter name=\"location\">Paris</atem:parameter>\n" +
            "<atem:parameter name=\"days\">3</atem:parameter>\n" +
            "<atem:parameter name=\"metric\">true</atem:parameter>\n" +
            "<atem:parameter name=\"tags\">[\"a\", \"b\"]</atem:parameter>\n" +
            "</atem:invoke>\n</atem:function_calls><|eom|>";

        var (content, thinking, calls) = ParseWhole(gen);
        Assert.Equal("Need the weather.", thinking);
        // The ATEM block is a tool call, not prose: it must not reach the user.
        Assert.Equal("", content);
        var call = Assert.Single(calls);
        Assert.Equal("weather.get", call.Name);
        Assert.Equal("Paris", call.Arguments["location"]);
        // Integers arrive as long, matching every other parser's JSON decoding.
        Assert.Equal(3L, call.Arguments["days"]);
        Assert.Equal(true, call.Arguments["metric"]);
        Assert.Equal(new List<object> { "a", "b" }, call.Arguments["tags"]);
    }

    [Fact]
    public void ToUserRecipient_IsContentNotToolCall()
    {
        var (content, _, calls) = ParseWhole("<|start|>assistant to=user<|message|>hello<|eot|>");
        Assert.Equal("hello", content);
        Assert.Empty(calls);
    }

    [Theory]
    [InlineData("muse-glimmer", 1)]
    [InlineData("muse-glimmer", 1000)]
    [InlineData("muse_glimmer", 1)]
    [InlineData("muse_glimmer", 1000)]
    public void ToolNamedCommentaryRemainsAFunctionForGlimmer(string architecture, int chunkSize)
    {
        var parser = OutputParserFactory.Create(architecture);
        parser.Init(false, [new() { Name = "commentary" }]);
        const string generated = " to=commentary<|message|><atem:function_calls>"
            + "<atem:invoke name=\"commentary\"><atem:parameter name=\"text\">hello</atem:parameter>"
            + "</atem:invoke></atem:function_calls><|eot|>";
        var content = new StringBuilder();
        var calls = new List<ToolCall>();
        for (int offset = 0; offset < generated.Length; offset += chunkSize)
        {
            int count = Math.Min(chunkSize, generated.Length - offset);
            var parsed = parser.Add(generated.Substring(offset, count), offset + count == generated.Length);
            content.Append(parsed.Content);
            if (parsed.ToolCalls != null) calls.AddRange(parsed.ToolCalls);
        }
        Assert.Equal("", content.ToString());
        var call = Assert.Single(calls);
        Assert.Equal("commentary", call.Name);
        Assert.Equal("hello", call.Arguments["text"]);
    }

    /// <summary>
    /// The reply continues the message whose header the prompt's end completed, whatever the prompt wrote before that header (a
    /// closed reasoning message, or the whole tail a caller hands over); a bare assistant marker leaves the header to the model.
    /// </summary>
    [Theory]
    [InlineData(" to=user<|message|>", "Hi.<|eot|>", "Hi.", "")]
    [InlineData(" to=self<|message|><|eom|><|start|>assistant to=user<|message|>", "Hi.<|eot|>", "Hi.", "")]
    [InlineData("to=self?<|eot|><|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>", "Hi.<|eot|>", "Hi.", "")]
    [InlineData(" to=self<|message|>", "Plan.<|eom|><|start|>assistant to=user<|message|>Hi.<|eot|>", "Hi.", "Plan.")]
    [InlineData(" to=self<|message|><|eom|><|start|>assistant", " to=user<|message|>Hi.<|eot|>", "Hi.", "")]
    [InlineData("How are you?<|eot|><|start|>assistant", " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>Hi.<|eot|>", "Hi.", "Plan.")]
    [InlineData("", " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>Hi.<|eot|>", "Hi.", "Plan.")]
    [InlineData(null, " to=user<|message|>Hi.<|eot|>", "Hi.", "")]
    public void TheReplyContinuesTheMessageThePromptOpened(string? promptEnd, string reply, string content, string thinking)
    {
        foreach (string architecture in new[] { "muse-glimmer", "muse-spark", "muse-glimmer-1.5" })
            foreach (int size in new[] { 1, 3, 1000 })
            {
                IOutputParser parser = OutputParserFactory.Create(architecture);
                parser.Init(false, null);
                parser.SetGenerationPromptSuffix(promptEnd);
                Assert.Equal(promptEnd == " to=self<|message|>", parser.IsThinkingChannelOpen);
                var text = new StringBuilder();
                var reasoning = new StringBuilder();
                for (int at = 0; at < reply.Length; at += size)
                {
                    ParsedOutput parsed = parser.Add(reply.Substring(at, Math.Min(size, reply.Length - at)), done: false);
                    if (at == 0 && size == 1 && promptEnd?.EndsWith("to=user<|message|>", StringComparison.Ordinal) == true)
                        Assert.Equal("H", parsed.Content);
                    text.Append(parsed.Content);
                    reasoning.Append(parsed.Thinking);
                }
                ParsedOutput last = parser.Add(string.Empty, done: true);
                Assert.Equal((content, thinking), (text.Append(last.Content).ToString(), reasoning.Append(last.Thinking).ToString()));
            }
    }

    // ---- Headerless replies (campaign 2026-09-16, B6) -----------------------------
    //
    // A structured-output grammar armed from token 0 forbids the " to=user<|message|>"
    // header, so Muse-Glimmer's first sampled token is already the object's "{". The
    // server log showed the correct object while the stream delivered content null and
    // json_schema answered 422: the parser sat in its header state waiting for a
    // <|message|> that the grammar made impossible.

    private const string HeaderlessJson = "{\"name\":\"Mars\",\"moons\":2,\"habitable\":false}";

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void HeaderlessJson_IsContent_WholeAndStreamed(bool thinking)
    {
        var whole = OutputParserFactory.Create("muse-glimmer");
        whole.Init(thinking, null);
        Assert.Equal(HeaderlessJson, whole.Add(HeaderlessJson, done: true).Content);

        var streamed = OutputParserFactory.Create("muse-glimmer");
        streamed.Init(thinking, null);
        var content = new StringBuilder();
        // Token-sized pieces, as the grammar-constrained stream delivers them.
        foreach (string piece in new[] { "{\"", "name", "\":\"", "Mars", "\",\"", "moons", "\":", "2", ",\"",
                                         "habitable", "\":", "false", "}" })
        {
            var r = streamed.Add(piece, done: false);
            content.Append(r.Content);
            Assert.Equal("", r.Thinking);
        }
        content.Append(streamed.Add("", done: true).Content);
        Assert.Equal(HeaderlessJson, content.ToString());
    }

    [Fact]
    public void HeaderlessJson_FirstPieceIsDeliveredBeforeTheStreamEnds()
    {
        // TTFT: the answer must not be held back until done just because no header came.
        var p = OutputParserFactory.Create("muse-glimmer");
        p.Init(false, null);
        Assert.Equal("{\"", p.Add("{\"", done: false).Content);
    }

    [Fact]
    public void HeaderlessJson_SurvivesTheJsonSchemaNormalizationPath()
    {
        // The buffered json_schema flush parses the whole reply and normalizes the
        // parsed content; an empty string there is what produced HTTP 422.
        var format = StructuredOutputFormat.JsonSchema("planet", """
        {"type":"object","properties":{"name":{"type":"string"},"moons":{"type":"integer"},
         "habitable":{"type":"boolean"}},"required":["name","moons","habitable"],
         "additionalProperties":false}
        """);
        var p = OutputParserFactory.Create("muse-glimmer");
        p.Init(false, null);
        var normalized = StructuredOutputValidator.NormalizeOutput(p.Add(HeaderlessJson, done: true).Content, format);
        Assert.True(normalized.IsValid, normalized.ErrorMessage);
        Assert.Equal(HeaderlessJson, normalized.NormalizedContent);
    }

    [Fact]
    public void HeaderlessProse_IsFlushedAtTheEndInsteadOfDropped()
    {
        // Letters could still be a role word, so prose is buffered as a possible header,
        // but a reply that never framed itself must reach the client when it ends.
        var (content, thinking, _) = ParseWhole("Plain answer with no framing.");
        Assert.Equal("Plain answer with no framing.", content);
        Assert.Equal("", thinking);
    }

    [Theory]
    [InlineData(" to=self")]
    [InlineData(" to=self<|mess")]
    [InlineData("<|start|>assistant to=functions.get")]
    public void UnfinishedHeaderAtEnd_EmitsNothing(string text)
    {
        var (content, thinking, calls) = ParseWhole(text);
        Assert.Equal("", content);
        Assert.Equal("", thinking);
        Assert.Empty(calls);
    }
}
