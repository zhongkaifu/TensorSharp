using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using TensorSharp.Runtime;
using TensorSharp.Server.RequestParsers;

namespace InferenceWeb.Tests;

/// <summary>
/// The prompts of the Nemotron 3 models against their own published templates (Fixtures/Nemotron): each case is the body of an
/// OpenAI chat request, read by the server's parsers and rendered as a request is, and compared with Python Jinja2's text
/// (eng/validation/generate_nemotron_protocol_fixtures.py).
/// </summary>
public sealed class NemotronChatTemplateParityTests
{
    internal static readonly string Lightning = Fixture("chat_template_3_5_lightning.jinja");
    internal static readonly string Omni = Fixture("chat_template_3_nano_omni.jinja");
    private const string Arch = "nemotron_h_moe";

    private static readonly Lazy<JsonDocument> Reference = new(() => JsonDocument.Parse(Fixture("chat_reference.json")));

    private static string Fixture(string name)
    {
        using Stream s = typeof(NemotronChatTemplateParityTests).Assembly.GetManifestResourceStream("InferenceWeb.Tests.Fixtures.Nemotron." + name)
            ?? throw new FileNotFoundException(name);
        using var r = new StreamReader(s);
        return r.ReadToEnd().Replace("\r\n", "\n", StringComparison.Ordinal);
    }

    public static IEnumerable<object[]> LightningCases() => Cases("3_5_lightning");
    public static IEnumerable<object[]> OmniCases() => Cases("3_nano_omni");

    private static IEnumerable<object[]> Cases(string template) => Reference.Value.RootElement.EnumerateArray()
        .Where(row => row.GetProperty("expected").TryGetProperty(template, out _))
        .Select(row => new object[] { row.GetProperty("name").GetString()!, row.GetProperty("thinking").GetBoolean() });

    private static JsonElement Row(string name, bool thinking) => Reference.Value.RootElement.EnumerateArray()
        .Single(row => row.GetProperty("name").GetString() == name && row.GetProperty("thinking").GetBoolean() == thinking);

    private static (List<ChatMessage> Messages, List<ToolFunction> Tools) Read(JsonElement request)
    {
        JsonElement messages = request.GetProperty("messages");
        List<ChatMessage> read = ChatMessageParser.ParseOpenAI(messages, uploads: null);
        for (int i = 0; i < read.Count; i++)
        {
            // The picture's or clip's bytes play no part in the text: its place in the lists is enough.
            if (messages[i].GetProperty("content").ValueKind != JsonValueKind.Array) continue;
            List<string> Paths(string type) => messages[i].GetProperty("content").EnumerateArray()
                .Where(part => part.GetProperty("type").GetString() == type).Select((_, n) => $"{type}{n}").ToList();
            (read[i].ImagePaths, read[i].AudioPaths) = (Paths("image"), Paths("audio"));
        }
        return (read, request.TryGetProperty("tools", out _) ? ToolFunctionParser.ParseOpenAI(request) : null);
    }

    [Theory]
    [MemberData(nameof(LightningCases))]
    public void Lightning_prompt_is_its_own_templates(string name, bool thinking)
    {
        JsonElement row = Row(name, thinking);
        (List<ChatMessage> messages, List<ToolFunction> tools) = Read(row.GetProperty("request"));
        Assert.Equal(row.GetProperty("expected").GetProperty("3_5_lightning").GetString(),
            ChatTemplate.RenderFromGgufTemplate(Lightning, messages, true, Arch, tools, thinking));
    }

    [Theory]
    [MemberData(nameof(OmniCases))]
    public void Omni_prompt_is_its_own_templates(string name, bool thinking)
    {
        JsonElement row = Row(name, thinking);
        (List<ChatMessage> messages, List<ToolFunction> tools) = Read(row.GetProperty("request"));
        Assert.Equal(row.GetProperty("expected").GetProperty("3_nano_omni").GetString(),
            ChatTemplate.RenderFromGgufTemplate(Omni, messages, true, Arch, tools, thinking));
    }

    /// <summary>A file without a template gets the built-in renderer: the same prompts as the newest published template.</summary>
    [Theory]
    [MemberData(nameof(LightningCases))]
    public void A_file_without_a_template_gets_the_same_prompt(string name, bool thinking)
    {
        JsonElement row = Row(name, thinking);
        (List<ChatMessage> messages, List<ToolFunction> tools) = Read(row.GetProperty("request"));
        Assert.Equal(row.GetProperty("expected").GetProperty("3_5_lightning").GetString(),
            ChatTemplate.RenderFromGgufTemplate(null, messages, true, Arch, tools, thinking));
    }

    public static IEnumerable<object[]> FollowUps()
        => Enumerable.Range(0, 16).Select(i => new object[] { (i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0 });

    /// <summary>
    /// A follow-up's prompt starts with every token the cache holds, the reply and its reasoning included. The recurrent state
    /// cannot go back, so a prompt that leaves the cache inside the last turn computes the conversation again.
    /// </summary>
    [Theory]
    [MemberData(nameof(FollowUps))]
    public void A_follow_up_starts_with_everything_the_cache_holds(bool omni, bool toolRound, bool thinking, bool nextThinking)
    {
        string template = omni ? Omni : Lightning;
        var tokenizer = new DeepSeek41ToolGrammarTests.ByteTokenizer();
        var renderer = new KVCachePromptRenderer(new GgufPromptRenderer());
        (_, List<ToolFunction> tools) = Read(Row("tools", thinking).GetProperty("request"));
        if (!toolRound) tools = null;
        var first = new List<ChatMessage> { new() { Role = "user", Content = "Weather in Oslo? " } };
        List<int> prompt1 = renderer.RenderToTokens(tokenizer, template, first, Arch, true,
            out _, out string trailing, tools: tools, enableThinking: thinking);

        string reply = (thinking ? "Let me see.\n</think>\n" : "")
            + (toolRound ? "I look.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>\n" : "It is sunny.");
        List<int> raw = tokenizer.Encode(reply, addSpecial: false);
        var second = new List<ChatMessage>(first)
        {
            new()
            {
                Role = "assistant", Content = toolRound ? "I look." : "It is sunny.", Thinking = thinking ? "Let me see." : null, RawOutputTokens = raw,
                RawPromptTrailingWhitespace = trailing,
                RawGenerationSuffix = TensorSharp.Server.ChatGenerationPipeline.RecordedGenerationSuffix(tokenizer, prompt1, Arch, thinking, template),
                ToolCalls = toolRound ? [new ToolCall { Name = "get_weather", Arguments = new Dictionary<string, object> { ["city"] = "Oslo" } }] : null,
            },
            toolRound ? new() { Role = "tool", Content = "Sunny, 21 C" } : new() { Role = "user", Content = "And in Rome?" },
        };
        List<int> prompt2 = renderer.RenderToTokens(tokenizer, template, second, Arch, true, tools: tools, enableThinking: nextThinking);

        string cached = tokenizer.Decode(prompt1) + reply + "<|im_end|>", next = tokenizer.Decode(prompt2);
        Assert.StartsWith(cached, next);
        Assert.Equal((toolRound ? "\n<|im_start|>user\n<tool_response>\nSunny, 21 C\n</tool_response>\n<|im_end|>\n" : "\n<|im_start|>user\nAnd in Rome?<|im_end|>\n")
            + "<|im_start|>assistant\n" + (nextThinking ? "<think>\n" : "<think></think>"), next[cached.Length..]);
    }

    /// <summary>A file whose template writes no empty system turn gets none, as before.</summary>
    [Fact]
    public void A_template_without_the_empty_system_turn_gets_none()
    {
        const string template = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}";
        Assert.Equal("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>",
            ChatTemplate.RenderFromGgufTemplate(template, [new() { Role = "user", Content = "Hi" }], true, Arch));
    }

    /// <summary>A template saved with the other quotes is the same template.</summary>
    [Theory]
    [InlineData("plain", false)]
    [InlineData("call-with-reasoning", true)]
    [InlineData("no-think-in-a-text", false)]
    public void The_templates_rules_do_not_depend_on_its_quotes(string name, bool thinking)
    {
        (List<ChatMessage> messages, List<ToolFunction> tools) = Read(Row(name, thinking).GetProperty("request"));
        foreach (string template in new[] { Lightning, Omni })
        {
            string exchanged = string.Concat(template.Select(c => c switch { '"' => '\'', '\'' => '"', _ => c }));
            Assert.Equal(ChatTemplate.RenderFromGgufTemplate(template, messages, true, Arch, tools, thinking),
                ChatTemplate.RenderFromGgufTemplate(exchanged, messages, true, Arch, tools, thinking));
        }
    }

    /// <summary>TensorSharp's own tools come without a JSON Schema: only what they declare is written.</summary>
    [Fact]
    public void A_tool_without_a_schema_is_declared_with_what_it_has()
    {
        var tool = new ToolFunction
        {
            Name = "shell", Description = "Run a command.", Required = ["command"],
            Parameters = new() { ["command"] = new() { Type = "string", Description = "The command" }, ["mode"] = new() { Type = "string", Enum = ["a", "b"] } },
        };
        string prompt = ChatTemplate.RenderFromGgufTemplate(Lightning, [new() { Role = "user", Content = "Hi" }], true, Arch, [tool, new() { Name = "ping" }]);
        Assert.Contains("<tools>\n<function>\n<name>shell</name>\n<description>Run a command.</description>\n<parameters>"
            + "\n<parameter>\n<name>command</name>\n<type>string</type>\n<description>The command</description>\n</parameter>"
            + "\n<parameter>\n<name>mode</name>\n<type>string</type>\n<enum>[\"a\", \"b\"]</enum>\n</parameter>"
            + "\n<required>[\"command\"]</required>\n</parameters>\n</function>"
            + "\n<function>\n<name>ping</name>\n<parameters>\n</parameters>\n</function>\n</tools>", prompt);
    }
}
