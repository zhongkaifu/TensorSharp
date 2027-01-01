// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Net;
using System.Net.Http;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.Server;
using TensorSharp.Server.Endpoints;
using TensorSharp.Server.Hosting;

namespace InferenceWeb.Tests;

/// <summary>
/// The user's own MCP servers (<see cref="McpUserServers"/>), the registry the Web UI, the CLI and TensorAgent
/// manage them through (<see cref="McpServerRegistry"/>), the Web UI's endpoints for it, and how a server's
/// launcher is found outside PATH (<see cref="McpLaunchers"/>). No network: the servers are the fixture.
/// </summary>
public sealed class McpServerRegistryTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-mcp-registry-" + Guid.NewGuid().ToString("N"));

    public McpServerRegistryTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private string StorePath => Path.Combine(_root, "home", ".tensorsharp", McpUserServers.FileName);

    private static string FixtureJson() =>
        "{ \"command\": " + JsonSerializer.Serialize(DotnetHost())
        + ", \"args\": [" + JsonSerializer.Serialize(typeof(McpFixtureServer).Assembly.Location) + ", \"" + McpFixtureServer.Verb + "\"] }";

    private static string DotnetHost()
    {
        string? path = Environment.ProcessPath;
        return path != null && Path.GetFileNameWithoutExtension(path).Equals("dotnet", StringComparison.OrdinalIgnoreCase) ? path : "dotnet";
    }

    private McpServerRegistry Registry(McpToolHost host, McpUserServers store, McpConfig? configFile = null) =>
        new(host, store, Path.Combine(_root, "work"), stateRoot: Path.Combine(_root, "state"), configFile: configFile);

    // ---------------------------------------------------------------- the store

    [Fact]
    public void TheStoreKeepsServersRemovalsAndOnStateInItsFile()
    {
        McpUserServers store = McpUserServers.Load(StorePath);
        Assert.Null(store.LoadError);
        Assert.Empty(store.Servers);

        store.Set(new McpUserServer("docs", "{\"url\":\"https://mcp.example.com/mcp\"}", "Team docs", "Our handbook"));
        store.Set(new McpUserServer("tool", "{\"command\":\"npx\",\"args\":[\"-y\",\"x@1.0.0\"]}"));
        store.SetRemoved("grep-app", true);
        store.SetOn("docs", true);
        store.SetOn("fetch", true);
        Assert.True(File.Exists(StorePath));
        if (!OperatingSystem.IsWindows())
            Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite, File.GetUnixFileMode(StorePath));

        McpUserServers again = McpUserServers.Load(StorePath);
        Assert.Equal(new[] { "docs", "tool" }, again.Servers.Select(s => s.Id));
        McpUserServer docs = again.Find("docs")!;
        Assert.Equal("Team docs", docs.Name);
        Assert.Equal("Our handbook", docs.Description);
        // Name and description live beside the server's keys in the file, not inside its object.
        Assert.DoesNotContain("name", docs.ServerJson);
        Assert.Equal(new[] { "grep-app" }, again.RemovedCatalogServers);
        Assert.Equal(new[] { "docs", "fetch" }, again.On);

        Assert.True(again.Delete("docs"));
        Assert.False(again.Delete("docs"));
        Assert.DoesNotContain("docs", McpUserServers.Load(StorePath).On);
        // A pasted Claude Desktop file is a valid store.
        using JsonDocument file = JsonDocument.Parse(File.ReadAllText(StorePath));
        Assert.True(file.RootElement.GetProperty("mcpServers").TryGetProperty("tool", out _));
    }

    [Fact]
    public void AnUnreadableStoreIsNeverOverwritten()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(StorePath)!);
        File.WriteAllText(StorePath, "{ \"mcpServers\": { \"broken\": ");
        McpUserServers store = McpUserServers.Load(StorePath);
        Assert.NotNull(store.LoadError);
        Assert.Contains(StorePath, store.LoadError);
        Assert.Empty(store.Servers);
        Assert.Throws<ArgumentException>(() => store.Set(new McpUserServer("x", "{\"url\":\"https://e.invalid/mcp\"}")));
        Assert.Equal("{ \"mcpServers\": { \"broken\": ", File.ReadAllText(StorePath));
    }

    [Theory]
    [InlineData("ok-id_1.v2", true)]
    [InlineData("a", true)]
    [InlineData("-dash", false)]
    [InlineData("has space", false)]
    [InlineData("slash/name", false)]
    [InlineData("", false)]
    public void ServerNamesAreChecked(string id, bool valid) => Assert.Equal(valid, McpUserServers.IsValidId(id));

    // ---------------------------------------------------------------- checking a server object

    [Fact]
    public void AServerObjectIsCheckedAsTheConfigurationFileWouldBe()
    {
        Assert.Empty(McpServerRegistry.Check("ok", "{\"command\":\"npx\",\"args\":[\"-y\",\"x@1\"]}"));
        // A variable need not be set to save a server; it is needed when the server starts.
        Assert.Empty(McpServerRegistry.Check("tok", "{\"url\":\"https://e.invalid/mcp\",\"headers\":{\"Authorization\":\"Bearer ${env:TS_TEST_NEVER_SET}\"}}"));
        // Placeholders of the catalog's own are allowed too.
        Assert.Empty(McpServerRegistry.Check("ws", "{\"command\":\"uvx\",\"args\":[\"x@1\",\"${workspace}\",\"${state}\"]}"));
        // One of this program's own servers.
        Assert.Empty(McpServerRegistry.Check("desk", "{\"builtin\":\"computer\",\"disabledTools\":[\"drag\"]}"));
        // Keys this host does not read are warnings, not errors.
        Assert.Equal(new[] { "cline.autoApprove" }, McpServerRegistry.Check("cline", "{\"command\":\"npx\",\"autoApprove\":[]}"));

        Assert.Contains("JSON", Assert.Throws<ArgumentException>(() => McpServerRegistry.Check("bad", "{not json")).Message);
        Assert.Contains("object", Assert.Throws<ArgumentException>(() => McpServerRegistry.Check("arr", "[1]")).Message);
        Assert.Contains("both", Assert.Throws<ArgumentException>(() => McpServerRegistry.Check("two", "{\"command\":\"x\",\"url\":\"https://e.invalid\"}")).Message);
        Assert.Contains("neither", Assert.Throws<ArgumentException>(() => McpServerRegistry.Check("none", "{}")).Message);
        Assert.Contains("disabled", Assert.Throws<ArgumentException>(() => McpServerRegistry.Check("off", "{\"command\":\"x\",\"disabled\":true}")).Message);
        Assert.Contains("valid MCP server name", Assert.Throws<ArgumentException>(() => McpServerRegistry.Check("bad name", "{\"command\":\"x\"}")).Message);
    }

    // ---------------------------------------------------------------- the registry

    [Fact]
    public async Task AServerTheUserAddsStartsIsListedAndCanBeDeleted()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpUserServers store = McpUserServers.Load(StorePath);
        McpServerRegistry registry = Registry(host, store);
        var switched = new List<(string, bool)>();
        registry.Switched += (id, on) => switched.Add((id, on));

        McpSaveResult saved = await registry.SaveAsync("mine", FixtureJson(), "My fixture", "Echoes text");
        Assert.Null(saved.Error);
        Assert.True(saved.Status is { Connected: true });
        Assert.Contains(host.Declarations, d => d.Name == "mcp__mine__echo");
        Assert.Contains(("mine", true), switched);

        McpListedServer row = registry.List().Single(r => r.Id == "mine");
        Assert.Equal("custom", row.Source);
        Assert.Equal("My fixture", row.Name);
        Assert.Equal("Echoes text", row.Description);
        Assert.True(row.Enabled && row.Connected && row.Editable);
        Assert.False(row.Catalog);
        Assert.Contains("\"command\"", registry.EditableJson("mine"));
        // --mcp names it like a catalog server.
        Assert.Equal("mine", Assert.Single(McpServerRegistry.ParseSelection("mine", store)).Id);
        // Kept for the next start.
        Assert.NotNull(McpUserServers.Load(StorePath).Find("mine"));

        // Off, then edited while off: it stays off; saved again while on, it restarts.
        await registry.SwitchAsync("mine", false);
        Assert.False(host.Has("mine"));
        McpSaveResult whileOff = await registry.SaveAsync("mine", FixtureJson(), "Renamed", null);
        Assert.Null(whileOff.Status);
        Assert.False(host.Has("mine"));
        Assert.Equal("Renamed", registry.List().Single(r => r.Id == "mine").Name);

        await registry.SwitchAsync("mine", true);
        await registry.DeleteAsync("mine");
        Assert.False(host.Has("mine"));
        Assert.DoesNotContain(registry.List(), r => r.Id == "mine");
        Assert.Null(McpUserServers.Load(StorePath).Find("mine"));
        Assert.Throws<ArgumentException>(() => McpServerRegistry.ParseSelection("mine", store));
        await Assert.ThrowsAsync<ArgumentException>(() => registry.DeleteAsync("mine"));
    }

    /// <summary>In an app, whose own directory is the app itself, a local server runs in a directory of its own, unless it names one.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AServerRunsInItsOwnDirectoryWhereTheHostHasNone(bool ownFolders)
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        string state = Path.Combine(_root, "state"), named = Directory.CreateDirectory(Path.Combine(_root, "named")).FullName;
        var registry = new McpServerRegistry(host, McpUserServers.Load(StorePath), null, stateRoot: state, ownFolders: ownFolders);
        string json = FixtureJson().Replace("\"" + McpFixtureServer.Verb + "\"]", "\"" + McpFixtureServer.Verb + "\", \"where\"]");
        Assert.True((await registry.SaveAsync("plain", json, null, null)).Status is { Connected: true });
        Assert.True((await registry.SaveAsync("placed", json[..^1] + ", \"cwd\": " + JsonSerializer.Serialize(named) + " }", null, null)).Status is { Connected: true });

        // (macOS spells a temporary folder in two ways.)
        string Plain(string path) => path.Trim().Replace("/private/", "/", StringComparison.Ordinal);
        string Where(string server) => Plain(host.Execute(new ToolCall { Name = "mcp__" + server + "__where", Arguments = new() }, null, default).Content);
        Assert.Equal(Plain(ownFolders ? Path.Combine(state, "plain") : Environment.CurrentDirectory), Where("plain"));
        Assert.Equal(Plain(named), Where("placed"));
    }

    [Fact]
    public async Task ACatalogServerCanBeEditedRemovedAndRestored()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpUserServers store = McpUserServers.Load(StorePath);
        McpServerRegistry registry = Registry(host, store);
        McpCatalogEntry catalog = McpCatalog.Find("deepwiki")!;

        // Editing a catalog server saves the user's copy under its id; it keeps the catalog's name and category.
        // A server that was off stays off when edited; turned on, it runs the user's copy.
        McpSaveResult edited = await registry.SaveAsync("DeepWiki", FixtureJson());
        Assert.Equal("deepwiki", edited.Id);
        Assert.Null(edited.Status);
        Assert.False(host.Has("deepwiki"));
        Assert.True((await registry.SwitchAsync("deepwiki", true)) is { Connected: true });
        Assert.Contains(host.Declarations, d => d.Name == "mcp__deepwiki__echo");
        McpListedServer row = registry.List().Single(r => r.Id == "deepwiki");
        Assert.True(row.Catalog && row.Customized);
        Assert.Equal(catalog.Name, row.Name);
        Assert.Equal(catalog.Category, row.Category);
        Assert.Equal("stdio", row.Transport);
        Assert.Contains("mcp-fixture-server", registry.EditableJson("deepwiki"));

        // Restored (off, so nothing reaches the real service): the catalog's own settings again.
        await registry.SwitchAsync("deepwiki", false);
        Assert.Null(await registry.RestoreAsync("deepwiki"));
        Assert.Null(store.Find("deepwiki"));
        Assert.Contains("mcp.deepwiki.com", registry.EditableJson("deepwiki"));
        Assert.False(registry.List().Single(r => r.Id == "deepwiki").Customized);

        // Deleting a catalog server takes it off the list until it is restored.
        await registry.DeleteAsync("deepwiki");
        Assert.DoesNotContain(registry.List(), r => r.Id == "deepwiki");
        Assert.Contains(registry.Removed, e => e.Id == "deepwiki");
        Assert.Null(registry.Find("deepwiki"));
        await Assert.ThrowsAsync<ArgumentException>(() => registry.SwitchAsync("deepwiki", true));
        await registry.RestoreAsync("deepwiki");
        Assert.Contains(registry.List(), r => r.Id == "deepwiki");
        Assert.Empty(registry.Removed);
        await Assert.ThrowsAsync<ArgumentException>(() => registry.RestoreAsync("not-a-catalog-id"));
    }

    [Fact]
    public async Task TheListNeverRepeatsAKeyAndAnUnchangedCatalogServerIsNoEdit()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpUserServers store = McpUserServers.Load(StorePath);
        McpServerRegistry registry = Registry(host, store);
        store.Set(new McpUserServer("keyed", "{\"url\":\"https://user:pw@mcp.example.com/v1/mcp?apikey=SECRET1\"}"));
        store.Set(new McpUserServer("flagged", "{\"command\":\"npx\",\"args\":[\"-y\",\"--api-key\",\"SECRET2\",\"pkg@1.0.0\"]}"));
        string listed = JsonSerializer.Serialize(registry.List());
        Assert.DoesNotContain("SECRET", listed);
        Assert.DoesNotContain("pw@", listed);
        Assert.Equal("https://mcp.example.com/v1/mcp", registry.List().Single(r => r.Id == "keyed").Description);

        // Saving a catalog server exactly as the catalog has it keeps no copy.
        await registry.SaveAsync("time", McpCatalog.Find("time")!.ServerJson);
        Assert.Null(store.Find("time"));
        Assert.False(registry.List().Single(r => r.Id == "time").Customized);

        // Named with --mcp, a catalog server the user took off the list still starts.
        await registry.DeleteAsync("time");
        Assert.Equal("time", Assert.Single(McpServerRegistry.ParseSelection("time", store)).Id);
    }

    [Fact]
    public async Task AnEditedServerOfThisProgramStaysOne()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpServerRegistry registry = Registry(host, McpUserServers.Load(StorePath));
        await registry.SaveAsync("computer", "{\"builtin\":\"computer\",\"disabledTools\":[\"drag\"]}");
        await registry.SaveAsync("desk", "{\"builtin\":\"computer\"}");

        McpListedServer edited = registry.List().Single(r => r.Id == "computer"), own = registry.List().Single(r => r.Id == "desk");
        Assert.Equal(("builtin", false, true), (edited.Transport, edited.Remote, edited.Customized));
        Assert.Equal(McpCatalog.Find("computer")!.Name, edited.Name);
        Assert.Equal(("builtin", false, "TensorSharp's own computer server"), (own.Transport, own.Remote, own.Description));
        Assert.Equal(McpBuiltinServers.Unavailable("computer"), own.Unavailable);
    }

    [Fact]
    public async Task AConfigFileServerIsSwitchedButNotEdited()
    {
        McpConfig file = McpConfig.Parse("{ \"mcpServers\": { \"filed\": " + FixtureJson() + " } }", "f.json");
        await using McpToolHost host = await McpToolHost.StartAsync(file);
        McpServerRegistry registry = Registry(host, McpUserServers.Load(StorePath), file);

        McpListedServer row = registry.List().Single(r => r.Id == "filed");
        Assert.Equal("config", row.Source);
        Assert.False(row.Editable);
        Assert.Null(registry.EditableJson("filed"));
        await Assert.ThrowsAsync<ArgumentException>(() => registry.SaveAsync("filed", FixtureJson()));
        await Assert.ThrowsAsync<ArgumentException>(() => registry.DeleteAsync("filed"));

        // Off and on again from its own definition.
        await registry.SwitchAsync("filed", false);
        Assert.False(host.Has("filed"));
        Assert.True((await registry.SwitchAsync("filed", true)) is { Connected: true });
    }

    [Fact]
    public async Task APastedConfigurationAddsEachServerAndReportsTheBadOnes()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpServerRegistry registry = Registry(host, McpUserServers.Load(StorePath));
        string pasted = "{ \"mcpServers\": { \"first\": " + FixtureJson() + ", \"bad name\": { \"command\": \"x\" }, \"second\": { \"url\": \"https://example.invalid/mcp\" } } }";

        IReadOnlyList<McpSaveResult> results = await registry.ImportAsync(pasted);
        Assert.Equal(new[] { "first", "bad name", "second" }, results.Select(r => r.Id));
        Assert.True(results[0].Status is { Connected: true });
        Assert.Contains("valid MCP server name", results[1].Error);
        // Saved, but a host that does not answer is reported as not started.
        Assert.NotNull(results[2].Error);
        Assert.NotNull(registry.Find("second"));

        await Assert.ThrowsAsync<ArgumentException>(() => registry.ImportAsync("{\"servers\":{}}"));
        await Assert.ThrowsAsync<ArgumentException>(() => registry.ImportAsync("not json"));
    }

    [Fact]
    public async Task SavedServersStartAgainAndUnknownOnesAreSkipped()
    {
        McpUserServers store = McpUserServers.Load(StorePath);
        store.Set(new McpUserServer("mine", FixtureJson()));
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpServerRegistry registry = Registry(host, store);
        await registry.StartSavedAsync(new[] { "mine", "no-such-server" });
        Assert.True(host.Has("mine"));
        Assert.False(host.Has("no-such-server"));
    }

    // ---------------------------------------------------------------- launchers outside PATH

    [Fact]
    public void ALauncherInstalledOutsidePathIsFound()
    {
        if (OperatingSystem.IsWindows())
            return;
        // uv's installer puts uvx in ~/.local/bin; a host started without it on PATH must still find it.
        string home = Path.Combine(_root, "home");
        string bin = Path.Combine(home, ".local", "bin");
        Directory.CreateDirectory(bin);
        string launcher = Path.Combine(bin, "ts-fake-launcher");
        File.WriteAllText(launcher, "#!/bin/sh\nexit 0\n");
        File.SetUnixFileMode(launcher, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        Func<string, string?> env = name => name switch { "HOME" => home, "PATH" => "/nonexistent-dir", _ => null };

        Assert.Equal(launcher, McpLaunchers.Locate("ts-fake-launcher", env));
        Assert.Contains(bin, McpLaunchers.WellKnownDirectories(env));
        Assert.Null(McpLaunchers.Locate("ts-no-such-launcher", env));
        // A file that is not executable is not a launcher.
        string plain = Path.Combine(bin, "ts-plain-file");
        File.WriteAllText(plain, "x");
        File.SetUnixFileMode(plain, UnixFileMode.UserRead | UnixFileMode.UserWrite);
        Assert.Null(McpLaunchers.Locate("ts-plain-file", env));

        // The server's PATH keeps the host's order and ends with the install folders.
        string path = McpLaunchers.ExtendPath("/first:/second", env);
        Assert.StartsWith("/first:/second:", path, StringComparison.Ordinal);
        Assert.Contains(bin, path.Split(':'));

        // A user server whose command is found there is available; one found nowhere says so.
        McpCatalogEntry custom = McpServerRegistry.Entry(new McpUserServer("c", "{\"command\":\"ts-fake-launcher\"}"), null);
        Assert.Null(McpCatalog.Unavailable(custom, env));
        McpCatalogEntry missing = McpServerRegistry.Entry(new McpUserServer("m", "{\"command\":\"ts-no-such-launcher\"}"), null);
        Assert.Contains("ts-no-such-launcher", McpCatalog.Unavailable(missing, env));
    }

    // ---------------------------------------------------------------- every tool loop runs MCP tools

    [Fact]
    public void EveryToolLoopPartitionsWithItsToolContext()
    {
        // SkillTools.Partition knows an MCP server's tool (and a provided one) only through the context; a loop that
        // left it out handed every mcp__ call back to its caller unrun. The CLI's chat and one-shot loops did, so a
        // server turned on with --mcp or /mcp on gave the model tools it could never use.
        string root = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        while (!File.Exists(Path.Combine(root, "TensorSharp.slnx")))
            root = Path.GetDirectoryName(root) ?? throw new InvalidOperationException("repository root not found");
        var calls = new List<(string File, int Line, int Arguments)>();
        foreach (string dir in new[] { "TensorSharp.Cli", "TensorSharp.Chat", "TensorSharp.AgentHost", "TensorSharp.Server" })
            foreach (string file in Directory.EnumerateFiles(Path.Combine(root, dir), "*.cs", SearchOption.AllDirectories))
            {
                if (file.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.Ordinal)
                    || file.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
                    continue;
                string text = File.ReadAllText(file);
                for (int at = text.IndexOf("SkillTools.Partition(", StringComparison.Ordinal); at >= 0;
                     at = text.IndexOf("SkillTools.Partition(", at + 1, StringComparison.Ordinal))
                {
                    int depth = 0, commas = 0, i = at + "SkillTools.Partition".Length;
                    for (; i < text.Length; i++)
                    {
                        char c = text[i];
                        if (c is '(' or '<' or '[') depth++;
                        else if (c is ')' or '>' or ']') { depth--; if (depth == 0) break; }
                        else if (c == ',' && depth == 1) commas++;
                    }
                    calls.Add((Path.GetRelativePath(root, file), text[..at].Count(ch => ch == '\n') + 1, commas + 1));
                }
            }
        Assert.True(calls.Count >= 7, $"found only {calls.Count} Partition calls");
        Assert.All(calls, call => Assert.True(call.Arguments == 6, $"{call.File}:{call.Line} passes {call.Arguments} arguments, no tool context"));
    }

    // ---------------------------------------------------------------- the Web UI's endpoints

    private const string Code = "0123456789abcdef";

    /// <summary>A server with the MCP endpoints alone, at an address of its own.</summary>
    private async Task<(WebApplication App, string Address)> ServeAsync(McpToolHost host)
    {
        ServerHostingOptions options = ServerOptionsBuilder.Build(new[] { "--no-skills" }, _root);
        options.AttachMcp(Registry(host, McpUserServers.Load(StorePath)));
        var builder = WebApplication.CreateBuilder(new WebApplicationOptions { EnvironmentName = "Production" });
        builder.Logging.ClearProviders();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddSingleton(options);
        WebApplication app = builder.Build();
        app.MapMcpEndpoints(Code);
        await app.StartAsync();
        return (app, app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.Single());
    }

    /// <summary>
    /// The agent's browser can run a script in the host's own page, and its shell may reach the host's address: both send
    /// whatever header and origin they like from this machine. What they do not have is the code of the terminal.
    /// </summary>
    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("1")]   // what was enough before there was a code
    [InlineData("0123456789abcdeF")]
    [InlineData("0123456789abcdef0")]
    public async Task AChangeWithoutTheCodeOfTheTerminalIsRefused(string? sent)
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        (WebApplication app, string address) = await ServeAsync(host);
        await using WebApplication _ = app;
        using var client = new HttpClient { BaseAddress = new Uri(address) };
        await host.AddAsync(McpConfig.Parse("{ \"mcpServers\": { \"there\": " + FixtureJson() + " } }", "there.json").Servers.Single());

        async Task<HttpResponseMessage> Send(HttpMethod method, string path, string? body, string? code, string? origin)
        {
            using var request = new HttpRequestMessage(method, path);
            if (code != null)
                request.Headers.TryAddWithoutValidation(McpEndpoints.MutationHeader, code);
            if (origin != null)
                request.Headers.Add("Origin", origin);
            if (body != null)
                request.Content = new StringContent(body);
            return await client.SendAsync(request);
        }

        (HttpMethod Method, string Path, string? Body)[] guarded =
        [
            (HttpMethod.Post, "/api/mcp/fetch", "{\"enabled\": true}"),
            (HttpMethod.Post, "/api/mcp/there", "{\"enabled\": false}"),
            (HttpMethod.Get, "/api/mcp/servers/fetch", null),
            (HttpMethod.Put, "/api/mcp/servers/probe", "{\"server\": " + FixtureJson() + "}"),
            (HttpMethod.Delete, "/api/mcp/servers/fetch", null),
            (HttpMethod.Post, "/api/mcp/servers/fetch/restore", null),
            (HttpMethod.Post, "/api/mcp/servers", "{\"mcpServers\": {\"probe\": " + FixtureJson() + "}}"),
        ];
        foreach (var (method, path, body) in guarded)
            foreach (string? origin in new[] { null, address.TrimEnd('/') })
            {
                using HttpResponseMessage refused = await Send(method, path, body, sent, origin);
                Assert.True(refused.StatusCode == HttpStatusCode.Forbidden, $"{method} {path} answered {refused.StatusCode}");
                string answer = await refused.Content.ReadAsStringAsync();
                Assert.Contains("printed in its terminal", answer);
                Assert.DoesNotContain(Code, answer);
            }

        // The list stays readable, says what is missing, and gives neither the code nor the file's place away.
        using HttpResponseMessage read = await Send(HttpMethod.Get, "/api/mcp", null, sent, null);
        string listed = await read.Content.ReadAsStringAsync();
        Assert.DoesNotContain(Code, listed);
        JsonElement list = JsonDocument.Parse(listed).RootElement;
        Assert.False(list.GetProperty("canManage").GetBoolean());
        Assert.True(list.GetProperty("needsCode").GetBoolean());
        Assert.Equal(JsonValueKind.Null, list.GetProperty("storePath").ValueKind);
        Assert.Contains(list.GetProperty("servers").EnumerateArray(), row => row.GetProperty("id").GetString() == "fetch");

        // Nothing changed.
        Assert.True(host.Has("there"));
        Assert.False(host.Has("probe"));
        Assert.False(File.Exists(StorePath));

        // And the code is no pass for another site's page.
        using HttpResponseMessage elsewhere = await Send(HttpMethod.Put, guarded[3].Path, guarded[3].Body, Code, "https://example.com");
        Assert.Equal(HttpStatusCode.Forbidden, elsewhere.StatusCode);
    }

    [Theory]
    [InlineData("http://0.0.0.0:5000", "http://127.0.0.1:5000/#mcp=" + Code)]
    [InlineData("http://[::]:5000", "http://127.0.0.1:5000/#mcp=" + Code)]
    [InlineData("http://*:8080", "http://127.0.0.1:8080/#mcp=" + Code)]
    [InlineData("http://localhost:5001", "http://localhost:5001/#mcp=" + Code)]
    [InlineData("http://192.168.1.4:5000;https://127.0.0.1:5443", "https://127.0.0.1:5443/#mcp=" + Code)]
    [InlineData("http://192.168.1.4:5000", null)]   // No browser can come from this machine's loopback address there.
    public void TheTerminalShowsTheLinkToChangeServersWith(string addresses, string? link)
    {
        string? page = McpEndpoints.DescribeAccess(addresses.Split(';'), Code, webUi: true);
        string? api = McpEndpoints.DescribeAccess(addresses.Split(';'), Code, webUi: false);
        if (link == null)
        {
            Assert.Null(page);
            Assert.Null(api);
            return;
        }
        Assert.EndsWith("\n  " + link, page);
        Assert.EndsWith("\n  X-TensorSharp-Mcp: " + Code, api);
    }

    [Fact]
    public void EveryStartHasACodeOfItsOwn()
    {
        string code = McpEndpoints.NewChangeCode();
        Assert.Matches("^[0-9a-f]{48}$", code);
        Assert.NotEqual(code, McpEndpoints.NewChangeCode());
    }

    /// <summary>The page takes the code from the link's fragment, out of the address bar, and sends it with every MCP request.</summary>
    [Fact]
    public void ThePageSendsTheCodeOfTheLinkAndSaysWhereToFindIt()
    {
        string html = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "wwwroot", "index.html"));
        Assert.DoesNotContain("'X-TensorSharp-Mcp': '1'", html);
        Assert.Equal(2, html.Split("'X-TensorSharp-Mcp': mcpCode").Length - 1);   // the list, and everything else
        Assert.Contains("const link = /^#mcp=([0-9a-f]+)$/.exec(window.location.hash);", html);
        Assert.Contains("window.history.replaceState(null, '', window.location.pathname + window.location.search);", html);
        Assert.Contains("window.addEventListener('hashchange', takeMcpCode);", html);
        Assert.Contains("'To turn servers on or off or change them, open the link that the server printed in its terminal when it last started.'", html);
    }

    [Fact]
    public async Task TheWebUiAddsEditsDeletesAndRestoresServers()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        (WebApplication app, string address) = await ServeAsync(host);
        await using WebApplication _ = app;
        using var client = new HttpClient { BaseAddress = new Uri(address) };
        client.DefaultRequestHeaders.Add(McpEndpoints.MutationHeader, Code);

        HttpRequestMessage Change(HttpMethod method, string path, object? body = null)
        {
            var request = new HttpRequestMessage(method, path);
            request.Headers.Add("Origin", address.TrimEnd('/'));
            if (body != null)
                request.Content = body is string text ? new StringContent(text) : JsonContent.Create(body);
            return request;
        }

        JsonElement list = await client.GetFromJsonAsync<JsonElement>("/api/mcp");
        Assert.True(list.GetProperty("canManage").GetBoolean());
        Assert.False(list.GetProperty("needsCode").GetBoolean());
        Assert.Equal(StorePath, list.GetProperty("storePath").GetString());
        Assert.Contains(list.GetProperty("servers").EnumerateArray(), r => r.GetProperty("id").GetString() == "fetch");

        // Add: saved and started.
        using (var put = await client.SendAsync(Change(HttpMethod.Put, "/api/mcp/servers/mine",
                   new { server = JsonDocument.Parse(FixtureJson()).RootElement, name = "Mine", description = "Fixture" })))
        {
            Assert.Equal(HttpStatusCode.OK, put.StatusCode);
            JsonElement saved = await put.Content.ReadFromJsonAsync<JsonElement>();
            Assert.Equal(JsonValueKind.Null, saved.GetProperty("error").ValueKind);
            Assert.True(saved.GetProperty("server").GetProperty("connected").GetBoolean());
            Assert.Equal("custom", saved.GetProperty("server").GetProperty("source").GetString());
        }
        Assert.True(host.Has("mine"));

        // Its settings, for the editor.
        using var read = await client.SendAsync(Change(HttpMethod.Get, "/api/mcp/servers/mine"));
        JsonElement settings = await read.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("Mine", settings.GetProperty("name").GetString());
        Assert.Equal(McpFixtureServer.Verb, settings.GetProperty("server").GetProperty("args")[1].GetString());

        // A bad object is a 400 with the reason.
        using (var bad = await client.SendAsync(Change(HttpMethod.Put, "/api/mcp/servers/mine", new { server = new { } })))
        {
            Assert.Equal(HttpStatusCode.BadRequest, bad.StatusCode);
            Assert.Contains("neither", await bad.Content.ReadAsStringAsync());
        }

        // Switch off and on through the old route.
        using (var off = await client.SendAsync(Change(HttpMethod.Post, "/api/mcp/mine", new { enabled = false })))
            Assert.Equal(HttpStatusCode.OK, off.StatusCode);
        Assert.False(host.Has("mine"));

        // Delete a catalog server, then restore it.
        using (var del = await client.SendAsync(Change(HttpMethod.Delete, "/api/mcp/servers/grep-app")))
            Assert.Equal(HttpStatusCode.OK, del.StatusCode);
        list = await client.GetFromJsonAsync<JsonElement>("/api/mcp");
        Assert.DoesNotContain(list.GetProperty("servers").EnumerateArray(), r => r.GetProperty("id").GetString() == "grep-app");
        Assert.Contains(list.GetProperty("removed").EnumerateArray(), r => r.GetProperty("id").GetString() == "grep-app");
        using (var restore = await client.SendAsync(Change(HttpMethod.Post, "/api/mcp/servers/grep-app/restore")))
            Assert.Equal(HttpStatusCode.OK, restore.StatusCode);
        list = await client.GetFromJsonAsync<JsonElement>("/api/mcp");
        Assert.Contains(list.GetProperty("servers").EnumerateArray(), r => r.GetProperty("id").GetString() == "grep-app");

        // Import a pasted configuration.
        using (var import = await client.SendAsync(Change(HttpMethod.Post, "/api/mcp/servers",
                   "{ \"mcpServers\": { \"pasted\": " + FixtureJson() + " } }")))
        {
            Assert.Equal(HttpStatusCode.OK, import.StatusCode);
            JsonElement results = (await import.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("results");
            Assert.Equal("pasted", results[0].GetProperty("id").GetString());
        }
        Assert.True(host.Has("pasted"));

        // Delete the user's own.
        using (var gone = await client.SendAsync(Change(HttpMethod.Delete, "/api/mcp/servers/pasted")))
            Assert.Equal(HttpStatusCode.OK, gone.StatusCode);
        Assert.False(host.Has("pasted"));
        using (var missing = await client.SendAsync(Change(HttpMethod.Get, "/api/mcp/servers/pasted")))
            Assert.Equal(HttpStatusCode.NotFound, missing.StatusCode);

        await app.StopAsync();
    }
}
