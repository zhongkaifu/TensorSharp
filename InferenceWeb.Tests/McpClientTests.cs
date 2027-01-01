// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Skills;

namespace InferenceWeb.Tests;

/// <summary>
/// The MCP client (<c>--mcp-config</c>): the configuration file, the model-visible names, a real stdio server
/// (<see cref="McpFixtureServer"/>, run as its own process), the Streamable HTTP transport (an in-process server),
/// and how a request's tool plan offers and answers the servers' tools.
/// </summary>
public sealed class McpClientTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-mcp-tests-" + Guid.NewGuid().ToString("N"));

    public McpClientTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static string DotnetHost()
    {
        string? path = Environment.ProcessPath;
        return path != null && Path.GetFileNameWithoutExtension(path).Equals("dotnet", StringComparison.OrdinalIgnoreCase) ? path : "dotnet";
    }

    private static string FixtureServerJson(string name, string extra = "") =>
        "\"" + name + "\": { \"command\": " + JsonSerializer.Serialize(DotnetHost())
        + ", \"args\": [" + JsonSerializer.Serialize(typeof(McpFixtureServer).Assembly.Location) + ", \"" + McpFixtureServer.Verb + "\"]"
        + extra + " }";

    private static ToolCall Call(string name, object? arguments = null) => new()
    {
        Name = name,
        Arguments = arguments == null
            ? new Dictionary<string, object?>()
            : JsonSerializer.Deserialize<Dictionary<string, object?>>(JsonSerializer.Serialize(arguments))!,
    };

    // ---------------------------------------------------------------- configuration

    [Fact]
    public void AConfigurationReadsBothTransportsAndTheirOptions()
    {
        var env = new Dictionary<string, string> { ["DOCS_TOKEN"] = "t0k" };
        McpConfig config = McpConfig.Parse("""
            {
              // comments and trailing commas are allowed, as in the files people copy these from
              "mcpServers": {
                "playwright": { "command": "npx", "args": ["@playwright/mcp@latest", "--headless"], "env": { "A": "1" },
                                "disabledTools": ["browser_install"], "startupTimeoutSec": 60 },
                "docs": { "url": "https://example.com/mcp", "headers": { "Authorization": "Bearer ${env:DOCS_TOKEN}" },
                          "enabledTools": ["search"], "toolTimeoutSec": 20, "autoApprove": [] },
                "off": { "command": "nothing", "disabled": true },
              }
            }
            """, "test.json", name => env.GetValueOrDefault(name));

        Assert.Equal(new[] { "playwright", "docs" }, config.Servers.Select(s => s.Name));
        McpServerConfig playwright = config.Servers[0];
        Assert.Equal(McpTransportKind.Stdio, playwright.Transport);
        Assert.Equal("npx", playwright.Command);
        Assert.Equal(new[] { "@playwright/mcp@latest", "--headless" }, playwright.Args);
        Assert.Equal("1", playwright.Env["A"]);
        Assert.False(playwright.Allows("browser_install"));
        Assert.True(playwright.Allows("browser_navigate"));
        Assert.Equal(TimeSpan.FromSeconds(60), playwright.StartupTimeout);
        Assert.Equal(TimeSpan.FromSeconds(McpServerConfig.DefaultToolTimeoutSeconds), playwright.ToolTimeout);

        McpServerConfig docs = config.Servers[1];
        Assert.Equal(McpTransportKind.Http, docs.Transport);
        Assert.Equal(new Uri("https://example.com/mcp"), docs.Url);
        Assert.Equal("Bearer t0k", docs.Headers["Authorization"]);
        Assert.True(docs.Allows("search"));
        Assert.False(docs.Allows("delete_everything"));
        Assert.Equal(TimeSpan.FromSeconds(20), docs.ToolTimeout);

        // A key this host does not read is reported, not silently dropped.
        Assert.Equal(new[] { "docs.autoApprove" }, config.IgnoredKeys);
    }

    [Theory]
    [InlineData("""{ "servers": {} }""", "no \"mcpServers\"")]
    [InlineData("""{ "mcpServers": { "x": { "command": "a", "url": "http://h/mcp" } } }""", "both \"command\" and \"url\"")]
    [InlineData("""{ "mcpServers": { "x": {} } }""", "neither \"command\"")]
    [InlineData("""{ "mcpServers": { "x": { "type": "sse", "url": "http://h/sse" } } }""", "\"type\" is 'sse'")]
    [InlineData("""{ "mcpServers": { "x": { "url": "ftp://h/mcp" } } }""", "not an http or https URL")]
    [InlineData("""{ "mcpServers": { "x": { "command": "a", "toolTimeoutSec": 0 } } }""", "toolTimeoutSec")]
    [InlineData("""{ "mcpServers": { "x": { "command": "a", "args": "--flag" } } }""", "\"args\" must be an array")]
    [InlineData("""{ "mcpServers": { "x": { "url": "http://h/mcp", "headers": { "A": "${env:TS_MCP_TEST_UNSET_VAR}" } } } }""", "TS_MCP_TEST_UNSET_VAR")]
    [InlineData("""{ "mcpServers": { "x": { "builtin": "toaster" } } }""", "must name a server this program has: computer")]
    [InlineData("""{ "mcpServers": { "x": { "type": "builtin" } } }""", "must name a server this program has: computer")]
    [InlineData("""{ "mcpServers": { "x": { "builtin": "computer", "command": "a" } } }""", "built-in server and also has a \"command\"")]
    [InlineData("""{ "mcpServers": { "x": { "builtin": "computer", "type": "stdio" } } }""", "a built-in server is part of this program")]
    [InlineData("""not json""", "not valid JSON")]
    public void AMistakeInTheConfigurationIsAnErrorThatSaysWhere(string json, string expected)
    {
        var error = Assert.Throws<ArgumentException>(() => McpConfig.Parse(json, "bad.json", _ => null));
        Assert.Contains(expected, error.Message);
        Assert.Contains(McpConfig.Flag, error.Message);
    }

    [Fact]
    public void AServerOfThisProgramIsNamedAndTakesTheSameOptions()
    {
        McpConfig config = McpConfig.Parse("""
            { "mcpServers": { "computer": { "builtin": "computer", "disabledTools": ["drag"], "toolTimeoutSec": 30 } } }
            """, "test.json", _ => null);
        McpServerConfig computer = Assert.Single(config.Servers);
        Assert.Equal((McpTransportKind.Builtin, "computer"), (computer.Transport, computer.Builtin));
        Assert.Null(computer.Command);
        Assert.Null(computer.Url);
        Assert.False(computer.Allows("drag"));
        Assert.Equal(TimeSpan.FromSeconds(30), computer.ToolTimeout);
        Assert.Empty(config.IgnoredKeys);
    }

    [Fact]
    public void AStdioServerInheritsOnlyWhatAProgramNeedsAndWhatItsConfigNames()
    {
        McpConfig config = McpConfig.Parse(
            "{ \"mcpServers\": { \"fs\": { \"command\": \"mcp-fs\", \"envVars\": [\"DOTNET_ROOT\"], "
            + "\"env\": { \"MODE\": \"ro\", \"PATH\": \"/srv/bin\" } } } }", "test.json", _ => null);
        McpServerConfig fs = Assert.Single(config.Servers);
        Assert.Equal(new[] { "DOTNET_ROOT" }, fs.EnvVars);
        var host = new Dictionary<string, string?>
        {
            ["PATH"] = "/usr/bin", ["HOME"] = "/home/me", ["LANG"] = "C.UTF-8", ["SSL_CERT_FILE"] = "/etc/ca.pem",
            ["DOTNET_ROOT"] = "/opt/dotnet", ["HF_TOKEN"] = "hf_secret", ["OPENAI_API_KEY"] = "sk-secret", ["UNSET"] = null,
        };

        Dictionary<string, string> env = McpStdioConnection.ServerEnvironment(host, fs);

        Assert.Equal("/home/me", env["HOME"]);
        Assert.Equal("C.UTF-8", env["LANG"]);
        Assert.Equal("/etc/ca.pem", env["SSL_CERT_FILE"]);
        Assert.Equal("/opt/dotnet", env["DOTNET_ROOT"]);
        Assert.Equal("ro", env["MODE"]);
        Assert.Equal("/srv/bin", env["PATH"]);   // what the config sets wins over what it inherits
        Assert.False(env.ContainsKey("HF_TOKEN"));
        Assert.False(env.ContainsKey("OPENAI_API_KEY"));
        Assert.False(env.ContainsKey("UNSET"));
    }

    [Fact]
    public void AMissingConfigurationFileStopsTheServerBeforeTheModelLoads()
    {
        string missing = Path.Combine(_root, "absent.json");
        var error = Assert.Throws<ArgumentException>(() =>
            ServerOptionsBuilder.Build(new[] { McpConfig.Flag, missing }, _root));
        Assert.Contains(missing, error.Message);

        string file = Path.Combine(_root, "mcp.json");
        File.WriteAllText(file, """{ "mcpServers": { "fs": { "command": "mcp-fs", "args": ["/srv"] } } }""");
        ServerHostingOptions options = ServerOptionsBuilder.Build(new[] { McpConfig.Flag + "=" + file }, _root);
        Assert.Equal("fs", Assert.Single(options.McpConfig!.Servers).Name);
        Assert.Null(options.Mcp);   // connected by the host at startup, not by the parser
    }

    // ---------------------------------------------------------------- names

    [Fact]
    public void ToolNamesAreCodexsAndUniqueWithinTheLimit()
    {
        IReadOnlyList<string> names = McpToolHost.ModelNames(new[]
        {
            ("playwright", "browser_navigate"),
            ("my server", "do.thing"),
            ("my_server", "do_thing"),          // the same name as the one above once sanitized
            ("s", new string('x', 80)),
        });
        Assert.Equal("mcp__playwright__browser_navigate", names[0]);
        Assert.StartsWith("mcp__my_server__do_thing_", names[1]);
        Assert.StartsWith("mcp__my_server__do_thing_", names[2]);
        Assert.NotEqual(names[1], names[2]);
        Assert.True(names[3].Length <= McpToolHost.MaxNameLength);
        Assert.All(names, name => Assert.Matches("^[A-Za-z0-9_-]+$", name));

        // The same pair always gets the same name, so the prompt prefix is stable across restarts.
        Assert.Equal(names, McpToolHost.ModelNames(new[]
        {
            ("playwright", "browser_navigate"), ("my server", "do.thing"), ("my_server", "do_thing"), ("s", new string('x', 80)),
        }));
    }

    // ---------------------------------------------------------------- stdio

    [Fact]
    public async Task AStdioServersToolsAreOfferedAndAnswered()
    {
        McpConfig config = McpConfig.Parse("{ \"mcpServers\": { "
            + FixtureServerJson("fix", ", \"disabledTools\": [\"secret\"], \"toolTimeoutSec\": 2")
            + ", \"broken\": { \"command\": \"ts-mcp-no-such-program\" } } }", "test.json");
        await using McpToolHost host = await McpToolHost.StartAsync(config);

        // Every page was read; the filtered tool and the server that did not start contribute nothing.
        Assert.Equal(
            new[] { "add", "crash", "echo", "fail", "grow", "image", "ping_client", "slow" }.Select(t => "mcp__fix__" + t),
            host.Declarations.Select(d => d.Name));
        ToolFunction echo = host.Declarations.Single(d => d.Name == "mcp__fix__echo");
        Assert.Equal("The fixture's echo tool.", echo.Description);
        Assert.Equal(new[] { "text" }, echo.Required);
        Assert.Equal("string", echo.Parameters["text"].Type);
        Assert.Equal(new Dictionary<string, int> { ["fix"] = 8 }, host.ToolCounts);

        SkillToolResult said = host.Execute(Call("mcp__fix__echo", new { text = "hello" }), null, default);
        Assert.True(said.Ok);
        Assert.Equal("hello", said.Content);

        SkillToolResult sum = host.Execute(Call("mcp__fix__add", new { a = 2, b = 3.5 }), null, default);
        Assert.Equal("5.5", sum.Content);

        SkillToolResult failed = host.Execute(Call("mcp__fix__fail"), null, default);
        Assert.False(failed.Ok);
        Assert.Equal("Error: the widget is broken", failed.Content);

        // The server asks the client something of its own mid-call; the client answers.
        Assert.Equal("pong", host.Execute(Call("mcp__fix__ping_client"), null, default).Content);

        // An image is saved into the workspace and named; without one it is only described.
        var workspace = new SessionWorkspace(Path.Combine(_root, "ws"), "s1");
        SkillToolResult image = host.Execute(Call("mcp__fix__image"), workspace, default);
        Assert.Contains("a screenshot", image.Content);
        Assert.Contains("saved as mcp/fix-image-", image.Content);
        string saved = image.Content[(image.Content.IndexOf("saved as ", StringComparison.Ordinal) + 9)..].TrimEnd(']');
        Assert.True(File.Exists(Path.Combine(workspace.WorkDirectory, saved)));
        Assert.Contains("[the tool succeeded and returned an image (image/png, 70 bytes); this request keeps no files, so it is not shown]",
            host.Execute(Call("mcp__fix__image"), null, default).Content);

        // A call past the tool timeout is cancelled and reported; the server keeps answering.
        SkillToolResult slow = host.Execute(Call("mcp__fix__slow", new { ms = 3000 }), null, default);
        Assert.False(slow.Ok);
        Assert.Contains("did not finish within 2 s", slow.Content);
        // (The fixture answers one request at a time, so this one waits out the rest of the sleep;
        // the late answer to the cancelled call is dropped.)
        Assert.Equal("after", host.Execute(Call("mcp__fix__echo", new { text = "after" }), null, default).Content);

        // A server that dies fails the call in progress, and is started again for the next one.
        SkillToolResult crashed = host.Execute(Call("mcp__fix__crash"), null, default);
        Assert.False(crashed.Ok);
        Assert.Contains("crashing on purpose", crashed.Content);
        Assert.Equal("again", host.Execute(Call("mcp__fix__echo", new { text = "again" }), null, default).Content);

        // A changed tool list is read again.
        Assert.Equal("grown", host.Execute(Call("mcp__fix__grow"), null, default).Content);
        for (int i = 0; i < 200 && !host.Owns("mcp__fix__late"); i++)
            await Task.Delay(50);
        Assert.True(host.Owns("mcp__fix__late"));
        Assert.Equal("Late tool", host.Declarations.Single(d => d.Name == "mcp__fix__late").Description);
        Assert.Equal("late tool", host.Execute(Call("mcp__fix__late"), null, default).Content);

        Assert.False(host.Execute(Call("mcp__fix__secret"), null, default).Ok);
    }

    [Fact]
    public async Task ServersThatDoNotLeaveAreEndedAllAtOnce()
    {
        // Each has two seconds to leave when its stdin closes. A program that quits has about five for everything, so three of them must not take six.
        string stays = ", \"env\": { \"" + McpFixtureServer.Stays + "\": \"1\" }";
        McpToolHost host = await McpToolHost.StartAsync(McpConfig.Parse("{ \"mcpServers\": { "
            + string.Join(", ", new[] { "one", "two", "three" }.Select(name => FixtureServerJson(name, stays))) + " } }", "test.json"));
        Assert.Equal(3, host.ToolCounts.Count(server => server.Value > 0));

        var clock = System.Diagnostics.Stopwatch.StartNew();
        await host.DisposeAsync();
        Assert.InRange(clock.Elapsed.TotalSeconds, 1.9, 5.8);
    }

    [Fact]
    public async Task ClosingDoesNotWaitForAServerThatIsStillStarting()
    {
        McpServerConfig silent = McpConfig.Parse("{ \"mcpServers\": { "
            + FixtureServerJson("silent", ", \"startupTimeoutSec\": 600, \"env\": { \"" + McpFixtureServer.Silent + "\": \"1\" }") + " } }", "test.json").Servers.Single();
        Assert.Equal(TimeSpan.FromMinutes(10), silent.StartupTimeout);
        var client = new McpClient(silent);
        Task starting = client.ConnectAsync(CancellationToken.None);   // returns in the handshake, which the server never answers
        Assert.False(starting.IsCompleted);

        await client.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(30));
        McpException closed = await Assert.ThrowsAsync<McpException>(() => starting.WaitAsync(TimeSpan.FromSeconds(30)));
        Assert.Contains("closed while it was starting", closed.Message);
    }

    [Fact]
    public async Task AHostEndsTheServerThatIsStillStartingToo()
    {
        // It is not among the host's servers until it has answered, and an app that quit left such a process behind.
        McpServerConfig silent = McpConfig.Parse("{ \"mcpServers\": { "
            + FixtureServerJson("silent", ", \"startupTimeoutSec\": 600, \"env\": { \"" + McpFixtureServer.Silent + "\": \"1\" }") + " } }", "test.json").Servers.Single();
        McpToolHost host = McpToolHost.CreateEmpty();
        Task adding = host.AddAsync(silent);
        Assert.False(adding.IsCompleted);

        await host.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(30));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => adding.WaitAsync(TimeSpan.FromSeconds(30)));
        await Assert.ThrowsAsync<ObjectDisposedException>(() => host.AddAsync(silent));
        Assert.Empty(host.Servers);
    }

    // ---------------------------------------------------------------- Streamable HTTP

    /// <summary>A Streamable HTTP MCP server in the test process.</summary>
    internal sealed class HttpServer : HttpMessageHandler
    {
        public int Initializations;
        public bool ExpireOnNextCall;
        public bool Deleted;
        public JsonNode? Called;
        public readonly List<string?> ProtocolHeaders = new();
        private string? _session;

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            request.Headers.TryGetValues("Mcp-Session-Id", out IEnumerable<string>? sessions);
            string? session = sessions?.FirstOrDefault();
            if (request.Method == HttpMethod.Delete)
            {
                Deleted = session == _session;
                return new HttpResponseMessage(HttpStatusCode.OK);
            }
            Assert.Equal("Bearer secret", request.Headers.Authorization?.ToString());
            Assert.Contains(request.Headers.Accept, a => a.MediaType == "text/event-stream");
            JsonNode message = JsonNode.Parse(await request.Content!.ReadAsStringAsync(cancellationToken))!;
            string? method = message["method"]?.GetValue<string>();
            JsonNode? id = message["id"]?.DeepClone();
            if (method != "initialize")
            {
                if (session != _session)
                    return new HttpResponseMessage(HttpStatusCode.BadRequest);
                request.Headers.TryGetValues("MCP-Protocol-Version", out IEnumerable<string>? versions);
                ProtocolHeaders.Add(versions?.FirstOrDefault());
            }
            if (id == null)
                return new HttpResponseMessage(HttpStatusCode.Accepted);

            string Respond(JsonNode result) =>
                new JsonObject { ["jsonrpc"] = "2.0", ["id"] = id.DeepClone(), ["result"] = result }.ToJsonString();

            switch (method)
            {
                case "initialize":
                {
                    Initializations++;
                    _session = "session-" + Initializations;
                    var response = Json(Respond(new JsonObject
                    {
                        ["protocolVersion"] = "2025-06-18",
                        ["capabilities"] = new JsonObject { ["tools"] = new JsonObject() },
                        ["serverInfo"] = new JsonObject { ["name"] = "http-fixture", ["version"] = "2" },
                    }));
                    response.Headers.Add("Mcp-Session-Id", _session);
                    return response;
                }
                case "tools/list":
                {
                    // An event stream with a notification ahead of the answer.
                    string stream =
                        "event: message\ndata: " + new JsonObject { ["jsonrpc"] = "2.0", ["method"] = "notifications/message",
                            ["params"] = new JsonObject { ["level"] = "info", ["data"] = "listing" } }.ToJsonString() + "\n\n"
                        + ": a comment line\n"
                        + "event: message\ndata: " + Respond(new JsonObject
                        {
                            ["tools"] = new JsonArray(new JsonObject
                            {
                                ["name"] = "lookup",
                                ["description"] = "Look a word up.",
                                ["inputSchema"] = JsonNode.Parse("""{"type":"object","properties":{"word":{"type":"string"}},"required":["word"]}"""),
                            }),
                        }) + "\n\n";
                    return new HttpResponseMessage(HttpStatusCode.OK)
                    {
                        Content = new StringContent(stream, Encoding.UTF8, "text/event-stream"),
                    };
                }
                case "tools/call":
                    if (ExpireOnNextCall)
                    {
                        ExpireOnNextCall = false;
                        return new HttpResponseMessage(HttpStatusCode.NotFound);
                    }
                    Called = message["params"];
                    string word = Called?["arguments"]?["word"]?.GetValue<string>() ?? "";
                    return Json(Respond(new JsonObject
                    {
                        ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = word + ": a definition" }),
                    }));
                default:
                    return new HttpResponseMessage(HttpStatusCode.BadRequest);
            }
        }

        private static HttpResponseMessage Json(string body) => new(HttpStatusCode.OK)
        {
            Content = new StringContent(body, Encoding.UTF8, "application/json"),
        };
    }

    private static McpConfig HttpConfig() => McpConfig.Parse(
        """{ "mcpServers": { "dict": { "url": "http://localhost:9/mcp", "headers": { "Authorization": "Bearer secret" } } } }""",
        "test.json");

    /// <summary>
    /// Two servers, <c>dict</c> and <c>thesaurus</c>, each its own <see cref="HttpServer"/> (its own session) behind one
    /// handler that routes by path; each offers a <c>lookup</c> tool, so the host declares <c>mcp__dict__lookup</c> and
    /// <c>mcp__thesaurus__lookup</c>.
    /// </summary>
    internal static Task<McpToolHost> StartTwoServersAsync() => McpToolHost.StartAsync(McpConfig.Parse(
        """
        { "mcpServers": {
            "dict": { "url": "http://localhost:9/dict/mcp", "headers": { "Authorization": "Bearer secret" } },
            "thesaurus": { "url": "http://localhost:9/thesaurus/mcp", "headers": { "Authorization": "Bearer secret" } } } }
        """, "two.json"), httpHandler: new RoutingHandler());

    private sealed class RoutingHandler : HttpMessageHandler
    {
        private readonly Dictionary<string, HttpMessageInvoker> _servers = new(StringComparer.Ordinal)
        {
            ["/dict/mcp"] = new HttpMessageInvoker(new HttpServer()),
            ["/thesaurus/mcp"] = new HttpMessageInvoker(new HttpServer()),
        };

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken) =>
            _servers[request.RequestUri!.AbsolutePath].SendAsync(request, cancellationToken);
    }

    [Fact]
    public async Task AStreamableHttpServerKeepsItsSessionAndStartsANewOneWhenItIsForgotten()
    {
        var server = new HttpServer();
        McpToolHost host = await McpToolHost.StartAsync(HttpConfig(), httpHandler: server);

        ToolFunction lookup = Assert.Single(host.Declarations);
        Assert.Equal("mcp__dict__lookup", lookup.Name);
        Assert.Equal(new[] { "word" }, lookup.Required);

        Assert.Equal("cat: a definition", host.Execute(Call("mcp__dict__lookup", new { word = "cat" }), null, default, conversation: "a chat").Content);
        // Which of the host's chats calls is not told to a server outside of it.
        Assert.Equal("{\"name\":\"lookup\",\"arguments\":{\"word\":\"cat\"}}", server.Called?.ToJsonString());
        Assert.Equal(1, server.Initializations);
        // Every request after initialize carries the agreed protocol version.
        Assert.All(server.ProtocolHeaders, version => Assert.Equal("2025-06-18", version));

        // HTTP 404 on the session: a new session, and the same call once more.
        server.ExpireOnNextCall = true;
        Assert.Equal("dog: a definition", host.Execute(Call("mcp__dict__lookup", new { word = "dog" }), null, default).Content);
        Assert.Equal(2, server.Initializations);

        await host.DisposeAsync();
        Assert.True(server.Deleted);
    }

    // ---------------------------------------------------------------- the request's tool plan

    [Fact]
    public async Task TheWebUiIsOfferedTheServersTools_AnApiRequestOnlyTheServersItNames()
    {
        var server = new HttpServer();
        await using McpToolHost host = await McpToolHost.StartAsync(HttpConfig(), httpHandler: server);
        ServerHostingOptions options = ServerOptionsBuilder.Build(new[] { "--no-skills" }, _root);
        options.AttachMcp(host);

        SkillRequestPlan plan = Assert.IsType<SkillRequestPlan>(SkillRequestPlan.Create(
            null!, null, null, null, "qwen35", 32768, options, out _));
        Assert.Contains(plan.Tools, tool => tool.Name == "mcp__dict__lookup");
        Assert.True(plan.ToolContext.IsMcpTool("mcp__dict__lookup"));

        // The loop answers the call itself: it is the host's, not the client's or nobody's.
        ToolCall call = Call("mcp__dict__lookup", new { word = "owl" });
        SkillTools.Partition(new[] { call }, plan.ClientTools, out var ours, out var theirs, out var unknown, plan.ToolContext);
        Assert.Same(call, Assert.Single(ours));
        Assert.Empty(theirs);
        Assert.Empty(unknown);
        Assert.Equal("owl: a definition", SkillTools.Execute(call, plan.ToolContext).Content);

        // In a browser or a program each click is a round. An operator's own number is kept.
        Assert.Equal(SkillHostOptions.McpRounds, plan.LoopOptions.MaxRounds);
        ServerHostingOptions few = ServerOptionsBuilder.Build(new[] { "--no-skills", "--skills-max-rounds", "3" }, _root);
        few.AttachMcp(host);
        Assert.Equal(3, Assert.IsType<SkillRequestPlan>(SkillRequestPlan.Create(null!, null, null, null, "qwen35", 32768, few, out _)).LoopOptions.MaxRounds);

        // An API request (with or without tools of its own) gets this host's tools only on request: no MCP tool
        // unless it names the server in mcp_servers (an empty list names none).
        var clientTools = new List<ToolFunction> { new() { Name = "read", Description = "Read a file." } };
        foreach (List<ToolFunction>? own in new[] { clientTools, null })
        {
            foreach (IReadOnlyList<string>? named in new IReadOnlyList<string>?[] { null, Array.Empty<string>() })
            {
                SkillRequestPlan? apiPlan = SkillRequestPlan.Create(
                    null!, null, null, own, "qwen35", 32768, options, out _, hostToolsOnRequestOnly: true, mcpServers: named);
                Assert.True(apiPlan == null || apiPlan.Tools.All(tool => !tool.Name.StartsWith(McpToolHost.NamePrefix, StringComparison.Ordinal)));
            }
            SkillRequestPlan optedIn = Assert.IsType<SkillRequestPlan>(SkillRequestPlan.Create(
                null!, null, null, own, "qwen35", 32768, options, out _, hostToolsOnRequestOnly: true, mcpServers: new[] { "dict" }));
            Assert.Contains(optedIn.Tools, tool => tool.Name == "mcp__dict__lookup");
            Assert.Equal(own != null, optedIn.Tools.Any(tool => tool.Name == "read"));
        }

        // A request that takes no tools (structured output) gets none.
        SkillRequestPlan? noTools = SkillRequestPlan.Create(
            null!, null, null, null, "qwen35", 32768, options, out _, allowTools: false);
        Assert.True(noTools == null || noTools.Tools.All(tool => !tool.Name.StartsWith(McpToolHost.NamePrefix, StringComparison.Ordinal)));
    }

    /// <summary>
    /// An API request's <c>mcp_servers</c> opts in to exactly the servers it lists: one listed server's tools and none of
    /// the other's, both when it lists both, nothing for a name the host does not have, nothing without the field - with
    /// or without tools of its own. The Web UI (not on request only) gets every server's without the field.
    /// </summary>
    [Fact]
    public async Task AnApiRequestGetsOnlyTheMcpServersItLists()
    {
        await using McpToolHost host = await StartTwoServersAsync();
        Assert.Equal(new[] { "mcp__dict__lookup", "mcp__thesaurus__lookup" }, host.Declarations.Select(t => t.Name).OrderBy(n => n));
        ServerHostingOptions options = ServerOptionsBuilder.Build(new[] { "--no-skills", "--no-multi-agent" }, _root);
        options.AttachMcp(host);
        var clientTools = new List<ToolFunction> { new() { Name = "read", Description = "Read a file." } };

        string[] Mcp(List<ToolFunction>? own, IReadOnlyList<string>? listed, bool onRequestOnly = true) =>
            SkillRequestPlan.Create(null!, null, null, own, "qwen35", 32768, options, out _,
                    hostToolsOnRequestOnly: onRequestOnly, mcpServers: listed)?.Tools
                .Select(t => t.Name).Where(n => n.StartsWith(McpToolHost.NamePrefix, StringComparison.Ordinal))
                .OrderBy(n => n, StringComparer.Ordinal).ToArray() ?? Array.Empty<string>();

        foreach (List<ToolFunction>? own in new[] { null, clientTools })
        {
            Assert.Equal(new[] { "mcp__dict__lookup" }, Mcp(own, new[] { "dict" }));
            Assert.Equal(new[] { "mcp__thesaurus__lookup" }, Mcp(own, new[] { "thesaurus" }));
            Assert.Equal(new[] { "mcp__dict__lookup", "mcp__thesaurus__lookup" }, Mcp(own, new[] { "dict", "thesaurus" }));
            Assert.Empty(Mcp(own, new[] { "nope" }));
            Assert.Equal(new[] { "mcp__dict__lookup" }, Mcp(own, new[] { "dict", "nope" }));
            Assert.Empty(Mcp(own, Array.Empty<string>()));
            Assert.Empty(Mcp(own, null));
        }
        Assert.Equal(new[] { "mcp__dict__lookup", "mcp__thesaurus__lookup" }, Mcp(null, null, onRequestOnly: false));
    }
}
