// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Text;
using System.Text.Json;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Server;

namespace InferenceWeb.Tests;

/// <summary>Muse-Glimmer 1.5's chat protocol over the released template (Fixtures/MuseGlimmer/chat_template_1_5.jinja), against
/// Python Jinja2's renders of it (eng/validation/generate_muse_glimmer15_protocol_fixtures.py).</summary>
public sealed class MuseGlimmer15ProtocolTests
{
    private const string Arch = ChatProtocolRegistry.MuseGlimmer15;
    internal static readonly string Template = Fixture("chat_template_1_5.jinja");

    private static string Fixture(string name)
    {
        using Stream s = typeof(MuseGlimmer15ProtocolTests).Assembly.GetManifestResourceStream("InferenceWeb.Tests.Fixtures.MuseGlimmer." + name)
            ?? throw new FileNotFoundException(name);
        using var reader = new StreamReader(s);
        return reader.ReadToEnd();
    }

    private static string Render(List<ChatMessage> messages, bool thinking = true, List<ToolFunction> tools = null, string effort = null)
        => ChatTemplate.RenderFromGgufTemplate(Template, messages, architecture: Arch, tools: tools, enableThinking: thinking, reasoningEffort: effort);

    [Fact]
    public void OnlyThe15TemplateSelectsThe15Protocol()
    {
        Assert.True(ChatProtocolRegistry.IsMuseGlimmer15Template(Template));
        Assert.False(ChatProtocolRegistry.IsMuseGlimmer15Template(Fixture("chat_template.jinja")));
        Assert.False(ChatProtocolRegistry.IsMuseGlimmer15Template(null));
        Assert.Equal("muse-glimmer", ChatProtocolRegistry.For("muse-glimmer")!.Id);
        Assert.Equal(Arch, ChatProtocolRegistry.For(Arch)!.Id);
    }

    /// <summary>The system message says today's date, as transformers and llama.cpp render it.</summary>
    [Fact]
    public void TheSystemMessageIsDated()
        => Assert.Contains($"Knowledge cutoff: 2026-02-28.\n\nCurrent date: {DateTime.Now:yyyy-MM-dd}.\n\nReasoning strength",
            Render([new ChatMessage { Role = "user", Content = "Hi" }]));

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void TheTemplateRendersAsPythonJinjaRendersIt(int index)
    {
        using var data = JsonDocument.Parse(Fixture("chat_template_1_5_reference.json"));
        JsonElement c = data.RootElement[index];
        var context = (Dictionary<string, object>)ChatMlOutputParser.JsonElementToObject(c.GetProperty("context"))!;
        Assert.Equal(c.GetProperty("expected").GetString(), new Jinja2Template(Template).Render(context));
    }

    [Theory]
    [InlineData(null, 512)]
    [InlineData("low", 8)]
    [InlineData("medium", 32)]
    [InlineData("high", 256)]
    [InlineData("xhigh", 512)]
    public void EachReasoningLevelIsItsOwnStrength(string effort, int strength)
        => Assert.Contains($"Reasoning strength: {strength}.", Render([new() { Role = "user", Content = "Hi" }], effort: effort));

    /// <summary>The template escapes <c>&lt;|</c> in text: a placeholder put into the text was escaped with it, and the image
    /// was dropped.</summary>
    [Fact]
    public void MediaReachesTheTemplateAsPartsAndControlTextStaysEscaped()
    {
        string prompt = Render([new() { Role = "user", Content = "Compare <|eot|> <image>.", ImagePaths = ["a.png", "b.png"] }]);
        Assert.Contains("<|start|>user<|message|><|patch|><|patch|>Compare < |eot|> < image>.<|eot|>", prompt);
    }

    [Fact]
    public void TimedFramesAreOneVideoPartAClipAndUntimedOnesAreStills()
    {
        ChatMessage message = new()
        {
            Role = "user", Content = "What happens?", IsVideo = true,
            ImagePaths = ["still.png", "f0.png", "f1.png", "f2.png", "g0.png", "g1.png"],
            ImageTimestamps = [null, 0, 0.5, 1.0, 0, 0.5],
        };
        Assert.Equal(["image", "video", "video"], MuseVideoFrames.TypedParts(message));
        Assert.Contains("<|message|><|patch|><|video|><|video|>What happens?<|eot|>", Render([message]));
        Assert.True(ChatProtocolRegistry.For(Arch)!.CapsVideoFrames);
    }

    /// <summary>Python's <c>f"Time: {t:.1f}s"</c>, whose ties go to the even digit.</summary>
    [Theory]
    [InlineData(0, "Time: 0.0s")]
    [InlineData(0.25, "Time: 0.2s")]
    [InlineData(0.35, "Time: 0.3s")]
    [InlineData(0.45, "Time: 0.5s")]
    [InlineData(0.75, "Time: 0.8s")]
    [InlineData(1.25, "Time: 1.2s")]
    [InlineData(12.0, "Time: 12.0s")]
    public void AGroupsTimeIsPythonsText(double seconds, string expected) => Assert.Equal(expected, MuseVideoFrames.TimeLabel(seconds));

    /// <summary>What a prompt without thinking and tools ends with after its assistant marker: a reasoning message, opened and closed,
    /// and the answer's header. Opened at the answer alone, the INT4 release repeated one sentence in most essays.</summary>
    private const string DirectAnswer = " to=self<|message|><|eom|><|start|>assistant to=user<|message|>";
    private const string AnswerHeader = " to=user<|message|>";

    [Fact]
    public void ThinkingOffClosesTheReasoningAndOpensTheAnswerAndOtherRoundsStayOpen()
    {
        List<ChatMessage> messages = [new() { Role = "user", Content = "Hi" }];
        Assert.EndsWith("<|message|>Hi<|eot|><|start|>assistant" + DirectAnswer, Render(messages, thinking: false));
        var tools = new List<ToolFunction> { new() { Name = "time.get", Description = "Get time.", Parameters = new() } };
        Assert.EndsWith("Hi<|eot|><|start|>assistant", Render(messages, thinking: false, tools: tools));
        Assert.EndsWith("Hi<|eot|><|start|>assistant", Render(messages, thinking: true));
    }

    /// <summary>The pipeline records the suffix, tells every parser about it (a constrained reply's too), and a structured reply is
    /// constrained from its first token: the prompt has already written the whole header.</summary>
    [Fact]
    public void TheDirectAnswerIsRecordedAnnouncedAndConstrainedFromItsFirstToken()
    {
        var tokenizer = new Utf8Tokenizer();
        List<int> prompt = tokenizer.Encode(Render([new() { Role = "user", Content = "Hi" }], thinking: false));
        Assert.Equal(DirectAnswer, ChatGenerationPipeline.RecordedGenerationSuffix(tokenizer, prompt, Arch, false, Template));
        var json = new SamplingConfig { Grammar = new GrammarConstraint(Grammar.JsonObject(), tokenizer) };
        Assert.True(ChatGenerationPipeline.AnnouncesGenerationSuffix(Arch, Template, DirectAnswer));
        Assert.True(ChatGenerationPipeline.AnnouncesGenerationSuffix(Arch, Template, DirectAnswer, json));
        Assert.Null(OutputParserFactory.GrammarActivationTrigger(Arch, enableThinking: false));
        EmittedAssistantTurn emitted = ChatGenerationPipeline.BuildEmittedTurn(Arch, "{\"sum\":5}", false, null, DirectAnswer, false);
        Assert.Equal("{\"sum\":5}", emitted.Content);
        Assert.True(string.IsNullOrEmpty(emitted.Thinking));
    }

    /// <summary>A template that opens the answer itself is left as it is, and its header is recorded and announced as before.</summary>
    [Fact]
    public void ATemplateThatOpensTheAnswerItselfKeepsItsOwnHeader()
    {
        const string routed = "{% for m in messages %}{{ m.content }}{% endfor %}<|start|>assistant to=user<|message|>";
        var tokenizer = new Utf8Tokenizer();
        string prompt = ChatTemplate.RenderFromGgufTemplate(routed, [new() { Role = "user", Content = "Hi" }], architecture: Arch);
        Assert.Equal("Hi<|start|>assistant" + AnswerHeader, prompt);
        Assert.Equal(AnswerHeader, ChatGenerationPipeline.RecordedGenerationSuffix(tokenizer, tokenizer.Encode(prompt), Arch, false, routed));
        Assert.True(ChatGenerationPipeline.AnnouncesGenerationSuffix(Arch, routed, AnswerHeader));
        Assert.False(ChatGenerationPipeline.AnnouncesGenerationSuffix(Arch, routed, ""));
    }

    [Fact]
    public void CommentaryIsContentAndToolMessagesAreCalls()
    {
        IOutputParser parser = ChatProtocolRegistry.For(Arch)!.CreateOutputParser!();
        parser.Init(true, null);
        ParsedOutput parsed = parser.Add(" to=self<|message|>Plan.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
            + "<|start|>assistant to=time.get<|message|><atem:function_calls>\n<atem:invoke name=\"time.get\">\n</atem:invoke>\n</atem:function_calls><|eot|>", true);
        Assert.Equal("Plan.", parsed.Thinking);
        Assert.Equal("Checking.", parsed.Content);
        Assert.Equal("time.get", Assert.Single(parsed.ToolCalls!).Name);
    }

    /// <summary>Every prompt begins with all that the turns before it left in the cache (their prompts, their tokens, the end of the
    /// turn), also when the thinking switch changes between turns.</summary>
    [Theory]
    [InlineData(false, false, false)]
    [InlineData(true, true, true)]
    [InlineData(true, false, true)]
    [InlineData(false, true, false)]
    public void EachTurnExtendsTheCachedConversationExactly(bool first, bool second, bool third)
    {
        var tokenizer = new Utf8Tokenizer();
        var renderer = new KVCachePromptRenderer(new GgufPromptRenderer());
        List<ChatMessage> messages = [];
        int[] cached = [];
        foreach (bool thinking in new[] { first, second, third })
        {
            messages.Add(new() { Role = "user", Content = $"What is {messages.Count} + 3?" });
            List<int> prompt = renderer.RenderToTokens(tokenizer, Template, messages, Arch, true, out _, out string trailing, tools: null, enableThinking: thinking);
            Assert.Equal(cached, prompt.Take(cached.Length));
            string suffix = ChatGenerationPipeline.RecordedGenerationSuffix(tokenizer, prompt, Arch, thinking, Template);
            Assert.EndsWith("3?<|eot|><|start|>assistant" + suffix, tokenizer.Decode(prompt));
            string answer = $"{messages.Count + 2}.";
            List<int> raw = tokenizer.Encode(thinking ? " to=self<|message|>Add.<|eom|><|start|>assistant to=user<|message|>" + answer : answer);
            messages.Add(new() { Role = "assistant", Content = answer, RawOutputTokens = raw, RawGenerationSuffix = suffix, RawPromptTrailingWhitespace = trailing });
            cached = [.. prompt, .. raw, .. tokenizer.Encode("<|eot|>")];
        }
    }

    /// <summary>A turn whose prompt opened the answer alone (recorded by an earlier version) is rendered back as it was cached.</summary>
    [Fact]
    public void ATurnRecordedWithTheAnswerHeaderAloneIsRenderedBackAsItWas()
    {
        var tokenizer = new Utf8Tokenizer();
        List<ChatMessage> messages =
        [
            new() { Role = "user", Content = "What is 2 + 3?" },
            new() { Role = "assistant", Content = "5.", RawOutputTokens = tokenizer.Encode("5."), RawGenerationSuffix = AnswerHeader, RawPromptTrailingWhitespace = "" },
            new() { Role = "user", Content = "And 2 + 4?" },
        ];
        string next = tokenizer.Decode(new KVCachePromptRenderer(new GgufPromptRenderer()).RenderToTokens(tokenizer, Template, messages, Arch, true, tools: null, enableThinking: false));
        Assert.EndsWith("What is 2 + 3?<|eot|><|start|>assistant" + AnswerHeader + "5.<|eot|><|start|>user<|message|>And 2 + 4?<|eot|><|start|>assistant" + DirectAnswer, next);
    }

    private sealed class Utf8Tokenizer : ITokenizer
    {
        public string[] Vocab => Enumerable.Range(0, 256).Select(i => ((char)i).ToString()).ToArray();
        public int VocabSize => 256;
        public int BosTokenId => -1;
        public int[] EosTokenIds => [];
        public bool IsEos(int id) => false;
        public int LookupToken(string token) => -1;
        public List<int> Encode(string text, bool addSpecial = true) => Encoding.UTF8.GetBytes(text).Select(b => (int)b).ToList();
        public string Decode(List<int> tokens) => Encoding.UTF8.GetString(tokens.Select(t => (byte)t).ToArray());
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.Add((byte)token);
    }
}
