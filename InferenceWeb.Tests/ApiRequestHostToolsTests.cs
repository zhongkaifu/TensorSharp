// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.AgentHost.Agents;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Models;
using TensorSharp.Models.Lora;
using TensorSharp.Chat;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Responses;
using TensorSharp.Server.Skills;

namespace InferenceWeb.Tests;

/// <summary>
/// What an API request hands the model on a host with skills, code execution and sub-agents all on: on the OpenAI-,
/// Anthropic- and Ollama-compatible endpoints, the request's own messages and tools and nothing of the host's unless it
/// asks (<c>skills</c>, <c>skills_discovery: true</c>, <c>multi_agent: true</c>); the Web UI's chat keeps the host's
/// tools. PC Watch's engine comparison (2026-12-14) measured the old default: a ~1,900-token plain completion was
/// reported as ~5,270 prompt tokens, ~3,350 of them the host's skills catalog, instructions and tool declarations.
/// Each request runs through the real adapter to the generation call, which a fake model service records.
/// </summary>
public sealed class ApiRequestHostToolsTests : IDisposable
{
    private const string ClientTool = "read";
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-api-host-tools-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;
    private readonly string _skills;

    public ApiRequestHostToolsTests()
    {
        Directory.CreateDirectory(_root);
        _model = Path.Combine(_root, "probe.gguf");
        BackendFailureWarmupTests.WriteProbeGguf(_model);
        _skills = Path.Combine(_root, "skills");
        Directory.CreateDirectory(Path.Combine(_skills, "acme"));
        File.WriteAllText(Path.Combine(_skills, "acme", "SKILL.md"),
            "---\nname: acme\ndescription: Formats ACME invoice numbers.\n---\n\nThe format is ACME-<region>.\n");
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ }
    }

    public static IEnumerable<object[]> Endpoints() =>
        new[] { "openai-chat", "openai-responses", "anthropic", "ollama-chat" }.Select(e => new object[] { e });

    [Theory]
    [MemberData(nameof(Endpoints))]
    public async Task APlainRequest_ReachesTheModelAsTheClientSentIt(string endpoint)
    {
        Turn turn = await Send(endpoint, clientTools: false, extra: null);

        Assert.Empty(turn.ToolNames);
        Assert.DoesNotContain(turn.History, m => m.Role == "system");
        Assert.Equal("hello", Assert.Single(turn.History).Content);
        Assert.True(turn.Plan == null || (!turn.Plan.ToolsOffered && turn.Plan.MultiAgent == null));
    }

    [Theory]
    [MemberData(nameof(Endpoints))]
    public async Task ARequestWithItsOwnTools_GetsOnlyItsOwnTools(string endpoint)
    {
        Turn turn = await Send(endpoint, clientTools: true, extra: null);

        Assert.Equal(new[] { ClientTool }, turn.ToolNames);
        Assert.DoesNotContain(turn.History, m => m.Role == "system");
    }

    [Theory]
    [MemberData(nameof(Endpoints))]
    public async Task ARequestThatAsks_GetsTheHostsTools(string endpoint)
    {
        foreach (bool own in new[] { false, true })
        {
            Turn discovered = await Send(endpoint, own, "\"skills_discovery\":true");
            Assert.Contains(discovered.ToolNames, SkillTools.IsSkillTool);
            Assert.Contains(SkillToolNames.Shell, discovered.ToolNames);
            Assert.DoesNotContain(discovered.ToolNames, MultiAgentTools.IsTool);
            Assert.Contains(discovered.History, m => m.Role == "system" && m.Content.Contains("acme", StringComparison.Ordinal));
            Assert.Equal(own, discovered.ToolNames.Contains(ClientTool));

            Turn named = await Send(endpoint, own, "\"skills\":[\"acme\"]");
            Assert.Contains(named.Plan!.Selected, s => s.Id == "acme");

            Turn delegated = await Send(endpoint, own, "\"multi_agent\":true");
            Assert.Contains(delegated.ToolNames, MultiAgentTools.IsTool);
            Assert.DoesNotContain(delegated.ToolNames, SkillTools.IsSkillTool);
            Assert.DoesNotContain(SkillToolNames.Shell, delegated.ToolNames);
        }
    }

    /// <summary>
    /// With two MCP servers attached (<c>dict</c>, <c>thesaurus</c>), <c>mcp_servers</c> opts an API request in to exactly
    /// the servers it lists: one listed server's tools and none of the other's, both when both are listed, nothing for a
    /// name the host does not have, and nothing without the field - with or without tools of its own.
    /// </summary>
    [Theory]
    [MemberData(nameof(Endpoints))]
    public async Task ARequestGetsOnlyTheMcpServersItLists(string endpoint)
    {
        await using McpToolHost host = await McpClientTests.StartTwoServersAsync();

        foreach (bool own in new[] { false, true })
        {
            async Task<string[]> Mcp(string? listed) =>
                (await Send(endpoint, own, listed == null ? null : "\"mcp_servers\":" + listed, host)).ToolNames
                    .Where(n => n.StartsWith(McpToolHost.NamePrefix, StringComparison.Ordinal))
                    .OrderBy(n => n, StringComparer.Ordinal).ToArray();

            Assert.Empty(await Mcp(null));
            Assert.Empty(await Mcp("[]"));
            Assert.Equal(new[] { "mcp__dict__lookup" }, await Mcp("[\"dict\"]"));
            Assert.Equal(new[] { "mcp__thesaurus__lookup" }, await Mcp("[\"thesaurus\"]"));
            Assert.Equal(new[] { "mcp__dict__lookup", "mcp__thesaurus__lookup" }, await Mcp("[\"dict\",\"thesaurus\"]"));
            Assert.Empty(await Mcp("[\"nope\"]"));
        }
    }

    [Fact]
    public async Task TheWebUi_KeepsTheHostsTools()
    {
        using var service = new RecordingService();
        ServerHostingOptions options = Options();
        service.LoadModel(_model, null, options.DefaultBackend);
        var sessions = new SessionManager();
        ChatSession session = sessions.CreateSession();
        var chat = new WebUiChatService(service, sessions, options, Uploads(), Registry(), new CodeTools(), Workspaces(),
            codeArtifacts: null, NullLoggerFactory.Instance);
        JsonElement body = JsonSerializer.SerializeToElement(new
        {
            sessionId = session.Id,
            messages = new[] { new { role = "user", content = "hello" } },
        });

        await foreach (object _ in chat.ChatStreamAsync(body, CancellationToken.None)) { }

        Turn turn = Assert.Single(service.Turns);
        Assert.Contains(turn.ToolNames, SkillTools.IsSkillTool);
        Assert.Contains(turn.ToolNames, MultiAgentTools.IsTool);
        Assert.Contains(SkillToolNames.Shell, turn.ToolNames);
    }

    // ---------------------------------------------------------------- requests

    private async Task<Turn> Send(string endpoint, bool clientTools, string? extra, McpToolHost? mcp = null)
    {
        using var service = new RecordingService();
        ServerHostingOptions options = Options();
        if (mcp != null)
            options.AttachMcp(mcp);
        service.LoadModel(_model, null, options.DefaultBackend);
        var context = new DefaultHttpContext();
        context.Request.ContentType = "application/json";
        context.Request.Body = new MemoryStream(Encoding.UTF8.GetBytes(Body(endpoint, clientTools, extra)));
        context.Response.Body = new MemoryStream();
        using var store = new InMemoryResponsesStore();

        switch (endpoint)
        {
            case "openai-chat":
                await new OpenAIChatAdapter(service, options, Uploads(), Registry(), new CodeTools(), Workspaces(),
                    NullLoggerFactory.Instance).ChatCompletionsAsync(context);
                break;
            case "openai-responses":
                await new OpenAIResponsesAdapter(service, options, Uploads(), Registry(), new CodeTools(), Workspaces(),
                    NullLoggerFactory.Instance, store).CreateResponseAsync(context);
                break;
            case "anthropic":
                await new AnthropicMessagesAdapter(service, options, Uploads(), Registry(), new CodeTools(), Workspaces(),
                    NullLoggerFactory.Instance).MessagesAsync(context);
                break;
            case "ollama-chat":
                await new OllamaAdapter(service, options, Uploads(), Registry(), new CodeTools(), Workspaces(),
                    NullLoggerFactory.Instance).ChatAsync(context);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(endpoint));
        }

        context.Response.Body.Position = 0;
        string response = await new StreamReader(context.Response.Body).ReadToEndAsync();
        Assert.True(context.Response.StatusCode == StatusCodes.Status200OK, $"{endpoint}: HTTP {context.Response.StatusCode} {response}");
        return Assert.Single(service.Turns);
    }

    private static string Body(string endpoint, bool clientTools, string? extra)
    {
        string fields = extra == null ? string.Empty : "," + extra;
        const string parameters = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}},\"required\":[\"path\"]}";
        string tools = !clientTools ? string.Empty : endpoint switch
        {
            "openai-responses" => ",\"tools\":[{\"type\":\"function\",\"name\":\"read\",\"description\":\"Read a file\",\"parameters\":" + parameters + "}]",
            "anthropic" => ",\"tools\":[{\"name\":\"read\",\"description\":\"Read a file\",\"input_schema\":" + parameters + "}]",
            _ => ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read\",\"description\":\"Read a file\",\"parameters\":" + parameters + "}}]",
        };
        return endpoint switch
        {
            "openai-responses" => "{\"model\":\"probe.gguf\",\"input\":\"hello\",\"stream\":false,\"store\":false" + tools + fields + "}",
            "anthropic" => "{\"model\":\"probe.gguf\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}]" + tools + fields + "}",
            _ => "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":false" + tools + fields + "}",
        };
    }

    /// <summary>Skills (one installed), discovery, code execution and sub-agents all at their defaults: on.</summary>
    private ServerHostingOptions Options()
    {
        ServerHostingOptions options = ServerOptionsBuilder.Build(
            new[] { "--model", _model, "--backend", "cpu", "--max-tokens", "64", "--skills-dir", _skills }, _root);
        Assert.True(options.SkillsEnabled && options.SkillsDiscovery && options.MultiAgent.Enabled);
        return options;
    }

    private SkillRegistry Registry() => new(new SkillRegistryOptions { Roots = new[] { _skills } });

    private UploadStoragePolicy Uploads() => new(Path.Combine(_root, "uploads"));

    private SessionWorkspaceManager Workspaces() => new(Path.Combine(_root, "workspaces"));

    // ---------------------------------------------------------------- fakes

    internal sealed record Turn(List<ChatMessage> History, string[] ToolNames, SkillRequestPlan? Plan);

    /// <summary>Records what one turn hands the model: the messages, and the tools a generation would declare (the
    /// plan's when it offers tools, as <see cref="ModelService.ChatStreamWithSkillsAsync"/> runs them).</summary>
    private sealed class RecordingService : ModelService
    {
        public RecordingService() : base(NullLogger<ModelService>.Instance, (path, _, _, _) => new ProbeModel(path)) { }

        public List<Turn> Turns { get; } = new();

        public override string Architecture => "qwen35";

        internal override async IAsyncEnumerable<ChatStreamUpdate> ChatStreamWithSkillsAsync(ChatSession session,
            List<ChatMessage> history, int maxTokens, [EnumeratorCancellation] CancellationToken cancellationToken,
            SamplingConfig? samplingConfig, List<ToolFunction>? tools, bool enableThinking, SkillRequestPlan? skills,
            ILogger logger = null, int? thinkingTokenLimit = null, TextLoraAdapter? lora = null)
        {
            List<ToolFunction>? declared = skills is { ToolsOffered: true } ? skills.Tools : tools;
            Turns.Add(new Turn(history.ToList(), declared?.Select(t => t.Name).ToArray() ?? Array.Empty<string>(), skills));
            await Task.Yield();
            yield return skills is { ToolsOffered: true } ? ChatStreamUpdate.Parsed("ok", null, null) : ChatStreamUpdate.Text("ok");
            yield return new ChatStreamUpdate("", true, 10, 1, 0, 0, 0, 0, "stop");
        }
    }

    private sealed class ProbeModel(string path) : ModelBase(path, BackendType.Cpu)
    {
        protected override float[] ForwardCore(int[] tokens) => [];
        protected override void ResetKVCacheCore() { }
    }

    /// <summary>The host's code tools (--code-exec); nothing is run.</summary>
    private sealed class CodeTools : ICodeRunner
    {
        public bool CanRun => true;
        public string? UnavailableReason => null;
        public ToolFunction Declare() => new() { Name = SkillToolNames.Shell };
        public IReadOnlyList<ToolFunction> DeclareTools(bool persists) => new[] { Declare() };
        public SkillToolResult Execute(ToolCall call, IReadOnlyList<CodeInputFile>? inputFiles = null,
            Action<string>? onOutput = null, SessionWorkspace? workspace = null, IReadOnlyList<string>? skillDirectories = null) =>
            throw new InvalidOperationException("no tool runs in these tests");
    }
}
