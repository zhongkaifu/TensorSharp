// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text;
using System.Text.Json;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.RequestParsers;

namespace InferenceWeb.Tests;

/// <summary>
/// Qwen4 (Qwen4-35B-A3B, GGUF <c>qwen4exp</c>) chat format: the GGUF's template rendered by TensorSharp's Jinja engine
/// against the Hugging Face render of the same request (what vLLM and SGLang serve), the effort levels the template
/// accepts, and the protocol facts KV-cache replay needs.
///
/// <para>Fixtures/Qwen4/chat_reference.json holds transformers' render of OpenAI request bodies through
/// Fixtures/Qwen4/chat_template.jinja (the GGUF's <c>tokenizer.chat_template</c>, which llama.cpp ships as
/// models/templates/Qwen4-35B-A3B.jinja). Regenerate it with eng/qwen4/chat-template-fixtures.py. Each case runs the
/// SAME request body through TensorSharp's OpenAI message, tool, thinking and effort parsers.</para>
/// </summary>
public class Qwen4ChatProtocolTests : IDisposable
{
    private const string Arch = "qwen4exp";

    internal sealed record ReferenceCase(string Name, JsonElement Request, string Expected);

    private static readonly Lazy<IReadOnlyList<ReferenceCase>> Cases = new(LoadCases);
    internal static readonly Lazy<string> Template = new(() => ReadResource("chat_template.jinja"));

    private readonly string _uploads = Path.Combine(Path.GetTempPath(), "ts-qwen4-protocol-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_uploads, recursive: true); } catch (DirectoryNotFoundException) { }
    }

    private static string ReadResource(string name)
    {
        using Stream stream = typeof(Qwen4ChatProtocolTests).Assembly.GetManifestResourceStream(
            "InferenceWeb.Tests.Fixtures.Qwen4." + name)!;
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    }

    private static IReadOnlyList<ReferenceCase> LoadCases()
    {
        using var doc = JsonDocument.Parse(ReadResource("chat_reference.json"));
        return doc.RootElement.GetProperty("cases").EnumerateArray().Select(c => new ReferenceCase(
            c.GetProperty("name").GetString()!,
            c.GetProperty("request").Clone(),
            c.GetProperty("expected").GetString()!)).ToList();
    }

    /// <summary>Every case but the one TensorSharp renders differently on purpose: a request that names no thinking
    /// switch and no level thinks on Hugging Face (the template's default) and not here (every family's endpoint
    /// default is off; <see cref="ARequestWithoutASwitch_RendersThinkingOff"/>).</summary>
    public static IEnumerable<object[]> CaseIds()
        => LoadCases().Where(c => c.Name != "user_default").Select(c => new object[] { c.Name });

    private static ReferenceCase Find(string name) => Cases.Value.Single(c => c.Name == name);

    private (List<ChatMessage> Messages, List<ToolFunction>? Tools, bool Think, string? Effort, bool AddGenerationPrompt) Parse(
        JsonElement request)
    {
        Directory.CreateDirectory(_uploads);
        var messages = ChatMessageParser.ParseOpenAI(request.GetProperty("messages"), new UploadStoragePolicy(_uploads),
            architecture: Arch);
        var tools = ToolFunctionParser.ParseOpenAI(request);
        Assert.True(ThinkingSwitchParser.TryParse(request, out bool think, out _, out string? error), error);
        Assert.True(ReasoningEffortParser.TryParse(request, out string? effort, out error), error);
        bool addGenerationPrompt = !request.TryGetProperty("add_generation_prompt", out JsonElement add) || add.GetBoolean();
        return (messages, tools, think, effort, addGenerationPrompt);
    }

    [Theory]
    [MemberData(nameof(CaseIds))]
    public void GgufTemplate_RendersExactlyWhatHuggingFaceRenders(string name)
    {
        ReferenceCase c = Find(name);
        var (messages, tools, think, effort, addGenerationPrompt) = Parse(c.Request);
        string rendered = ChatTemplate.RenderFromGgufTemplate(Template.Value, messages, addGenerationPrompt, Arch, tools, think, effort);
        Assert.Equal(c.Expected, rendered);
    }

    [Fact]
    public void ARequestWithoutASwitch_RendersThinkingOff()
    {
        var (messages, tools, think, effort, addGenerationPrompt) = Parse(Find("user_default").Request);
        Assert.False(think);
        string rendered = ChatTemplate.RenderFromGgufTemplate(Template.Value, messages, addGenerationPrompt, Arch, tools, think, effort);
        Assert.Equal(Find("user_off").Expected, rendered);
    }

    [Theory]
    [InlineData(null, true, null)]
    [InlineData("low", true, "low")]
    [InlineData("medium", true, "high")]
    [InlineData("high", true, "high")]
    [InlineData("xhigh", true, "xhigh")]
    [InlineData("low", false, null)]
    [InlineData("xhigh", false, null)]
    public void Qwen4Levels_AreTheOnesItsTemplateAccepts(string? level, bool thinking, string? expected)
        => Assert.Equal(expected, ChatTemplate.Qwen4ExpTemplateReasoningEffort(level, thinking, Template.Value));

    [Fact]
    public void MediumAndThinkFalseWithALevel_RenderInsteadOfRaising()
    {
        // The template raises on "medium" and on thinking off with a level; TensorSharp maps both (a raise would fall back
        // to a generic ChatML prompt the model was not trained on).
        var messages = new List<ChatMessage> { new() { Role = "user", Content = "Hello" } };
        string medium = ChatTemplate.RenderFromGgufTemplate(Template.Value, messages, true, Arch, null, true, "medium");
        Assert.Equal(Find("effort_high").Expected, medium);
        string offWithLevel = ChatTemplate.RenderFromGgufTemplate(Template.Value, messages, true, Arch, null, false, "low");
        Assert.Equal(Find("user_off").Expected, offWithLevel);
    }

    [Fact]
    public void FlashNextTemplate_IsNotQwen4s()
    {
        Assert.True(ChatTemplate.IsQwen4Template(Template.Value));
        Assert.False(ChatTemplate.IsQwen4Template(null));
        Assert.False(ChatTemplate.IsQwen4Template("{{- '<|im_start|>assistant\\n<think>\\n' }}"));
        // Flash Next's levels pass as they are (its template maps high to xhigh itself).
        Assert.Equal("medium", ChatTemplate.Qwen4ExpTemplateReasoningEffort("medium", true, "{{ reasoning_effort }}"));
    }

    [Fact]
    public void ForcedToolCalls_UseXmlOnlyForTheTestedTemplates()
    {
        Assert.True(TensorSharp.Runtime.Grammar.QwenXmlToolGrammar.AppliesTo(Arch, Template.Value));
        Assert.False(TensorSharp.Runtime.Grammar.QwenXmlToolGrammar.AppliesTo(Arch, null));
        Assert.False(TensorSharp.Runtime.Grammar.QwenXmlToolGrammar.AppliesTo(Arch, "{{- '<|im_start|>assistant\\n<think>\\n' }}"));
        Assert.False(TensorSharp.Runtime.Grammar.QwenXmlToolGrammar.AppliesTo("qwen35", Template.Value));
        Assert.True(TensorSharp.Runtime.Grammar.QwenXmlToolGrammar.AppliesTo("lfm3", null));
    }

    [Fact]
    public void Registry_DeclaresTheQwen4Framing()
    {
        ChatProtocol protocol = ChatProtocolRegistry.For(Arch)!;
        Assert.Equal("qwen4exp", protocol.Id);
        Assert.IsType<Qwen35OutputParser>(OutputParserFactory.Create(Arch));
        Assert.Equal("<think>", KVCachePromptRenderer.GetAssistantGenerationSuffix(Arch, enableThinking: true, Template.Value));
        Assert.Equal("<think></think>", KVCachePromptRenderer.GetAssistantGenerationSuffix(Arch, enableThinking: false, Template.Value));
        // Flash Next keeps Qwen 3.5's framing.
        Assert.Equal("<think>\n", KVCachePromptRenderer.GetAssistantGenerationSuffix(Arch, enableThinking: true, chatTemplate: null));
        Assert.Equal("<think>\n\n</think>\n\n", KVCachePromptRenderer.GetAssistantGenerationSuffix(Arch, enableThinking: false, chatTemplate: null));
        Assert.True(protocol.EmitsEmptyThinkBlockForPastTurns!(true));
        Assert.Equal(ToolCallRawSplicing.Always, protocol.ToolCallRawSplicing);
        Assert.True(protocol.RendersAssistantReasoning);
        Assert.True(protocol.RendersReasoningEffort);
        Assert.Equal("</think>", protocol.ThinkingBudgetEndToken);
        Assert.Equal("</think>", protocol.ThinkingGrammarActivationTrigger);
    }

    [Theory]
    [InlineData("xhigh", "xhigh")]
    [InlineData("off", "low")]
    [InlineData("none", "low")]
    public void RequestLevels_ParseWithoutA400(string sent, string parsed)
    {
        using var doc = JsonDocument.Parse($$"""{"reasoning_effort":"{{sent}}"}""");
        Assert.True(ReasoningEffortParser.TryParse(doc.RootElement, out string? effort, out string? error), error);
        Assert.Equal(parsed, effort);
        Assert.Equal(sent is "off" or "none", ReasoningEffortParser.AsksNotToReason(doc.RootElement));
    }

    [Theory]
    [InlineData("""{"chat_template_kwargs":{"reasoning_effort":"low"}}""", true, "low")]
    [InlineData("""{"chat_template_kwargs":{"reasoning_effort":"xhigh"}}""", true, "xhigh")]
    [InlineData("""{"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"off"}}""", false, "low")]
    [InlineData("""{"reasoning_effort":"high","chat_template_kwargs":{"reasoning_effort":"low"}}""", true, "high")]
    public void TheTemplateKwargsSpellingOfTheLevel_IsRead(string body, bool thinks, string effort)
    {
        // vLLM / SGLang clients put the level in chat_template_kwargs for templates that read it; the flat field wins.
        using var doc = JsonDocument.Parse(body);
        Assert.True(ThinkingSwitchParser.TryParse(doc.RootElement, out bool think, out IReadOnlyList<string> ignored, out string? error), error);
        Assert.Equal(thinks, think);
        Assert.DoesNotContain("reasoning_effort", ignored);
        Assert.True(ReasoningEffortParser.TryParse(doc.RootElement, out string? level, out error), error);
        Assert.Equal(effort, level);
    }

    [Fact]
    public void XHigh_ReadsAsHighWhereATemplateKnowsOnlyThree()
    {
        Assert.Equal("high", ReasoningEffort.Collapse("xhigh"));
        Assert.Equal("high", ReasoningEffort.Resolve("xhigh"));
        Assert.Equal("low", ReasoningEffort.Collapse("low"));
        Assert.Null(ReasoningEffort.Collapse(null));
    }
}
