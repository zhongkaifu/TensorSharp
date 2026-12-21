// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Text;
using System.Text.Json;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>Muse-Glimmer 1.5's chat protocol over the released template (Fixtures/MuseGlimmer/chat_template_1_5.jinja), against
/// Python Jinja2's renders of it (eng/validation/generate_muse_glimmer15_protocol_fixtures.py).</summary>
public sealed class MuseGlimmer15ProtocolTests
{
    private const string Arch = ChatProtocolRegistry.MuseGlimmer15;
    private static readonly string Template = Fixture("chat_template_1_5.jinja");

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

    [Fact]
    public void ThinkingOffPrimesTheAnswerAndToolRoundsStayOpen()
    {
        Assert.EndsWith("<|start|>assistant to=user<|message|>", Render([new() { Role = "user", Content = "Hi" }], thinking: false));
        var tools = new List<ToolFunction> { new() { Name = "time.get", Description = "Get time.", Parameters = new() } };
        Assert.EndsWith("<|start|>assistant", Render([new() { Role = "user", Content = "Hi" }], thinking: false, tools: tools));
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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFollowUpExtendsTheCachedTurnExactly(bool thinking)
    {
        var tokenizer = new Utf8Tokenizer();
        var renderer = new KVCachePromptRenderer(new GgufPromptRenderer());
        List<ChatMessage> messages = [new() { Role = "user", Content = "What is 2 + 3?" }];
        List<int> first = renderer.RenderToTokens(tokenizer, Template, messages, Arch, true, out _, out string trailing, tools: null, enableThinking: thinking);
        List<int> raw = tokenizer.Encode(thinking ? " to=self<|message|>Add.<|eom|><|start|>assistant to=user<|message|>5." : "5.");
        messages.Add(new() { Role = "assistant", Content = "5.", RawOutputTokens = raw,
            RawGenerationSuffix = thinking ? "" : " to=user<|message|>", RawPromptTrailingWhitespace = trailing });
        messages.Add(new() { Role = "user", Content = "And 2 + 4?" });
        List<int> next = renderer.RenderToTokens(tokenizer, Template, messages, Arch, true, tools: null, enableThinking: thinking);
        int[] prefix = first.Concat(raw).Concat(tokenizer.Encode("<|eot|>")).ToArray();
        Assert.Equal(prefix, next.Take(prefix.Length));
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
