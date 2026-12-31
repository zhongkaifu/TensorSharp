// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Net;
using System.Net.Http;

using System.Text.Json;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.RequestParsers;
using TensorSharp.Server.Skills;

namespace InferenceWeb.Tests;

/// <summary>
/// The built-in MCP catalog (<c>--mcp</c>, the Web UI's list, the CLI's <c>/mcp</c>, TensorAgent's sheet) and the
/// host's servers turned on and off while it runs. The catalog's servers themselves are checked end to end
/// with a real model by eng/agent-harness/mcp-catalog/run.sh; these tests need no network.
/// </summary>
public sealed class McpCatalogTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-mcp-catalog-" + Guid.NewGuid().ToString("N"));

    public McpCatalogTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static Func<string, string?> Env(params (string Name, string Value)[] values) =>
        name => values.FirstOrDefault(v => v.Name == name).Value;

    private static McpCatalogEntry Entry(string id) => Assert.IsType<McpCatalogEntry>(McpCatalog.Find(id));

    private static string FixtureServerJson() =>
        "{ \"command\": " + JsonSerializer.Serialize(DotnetHost())
        + ", \"args\": [" + JsonSerializer.Serialize(typeof(McpFixtureServer).Assembly.Location) + ", \"" + McpFixtureServer.Verb + "\"] }";

    private static string DotnetHost()
    {
        string? path = Environment.ProcessPath;
        return path != null && Path.GetFileNameWithoutExtension(path).Equals("dotnet", StringComparison.OrdinalIgnoreCase) ? path : "dotnet";
    }

    private static McpServerConfig Fixture(string name) =>
        McpConfig.Parse("{ \"mcpServers\": { " + JsonSerializer.Serialize(name) + ": " + FixtureServerJson() + " } }", "test.json")
            .Servers.Single();

    private static ToolCall Call(string name, object arguments) => new()
    {
        Name = name,
        Arguments = JsonSerializer.Deserialize<Dictionary<string, object?>>(JsonSerializer.Serialize(arguments))!,
    };

    // ---------------------------------------------------------------- the shipped catalog

    [Fact]
    public void EveryShippedServerIsPinnedAndConfigures()
    {
        Assert.NotEmpty(McpCatalog.Entries);
        Assert.Equal(McpCatalog.Entries.Count, McpCatalog.Entries.Select(e => e.Id).Distinct(StringComparer.OrdinalIgnoreCase).Count());
        foreach (McpCatalogEntry entry in McpCatalog.Entries)
        {
            Assert.False(string.IsNullOrWhiteSpace(entry.Name), entry.Id);
            Assert.False(string.IsNullOrWhiteSpace(entry.Description), entry.Id);
            Assert.False(string.IsNullOrWhiteSpace(entry.Homepage), entry.Id);
            // Optional keys only: every entry the catalog offers starts with nothing to sign up for. A program
            // to install (FFmpeg) is the one thing that may be required.
            Assert.All(entry.Requires, need => Assert.True(need.Optional || need.Program != null || need.GitWorkspace,
                $"{entry.Id} requires {need.EnvVar}"));
            Assert.All(entry.Requires, need => Assert.True(
                (need.EnvVar != null ? 1 : 0) + (need.Program != null ? 1 : 0) + (need.GitWorkspace ? 1 : 0) == 1, $"{entry.Id}: {need.Label}"));

            McpServerConfig config = McpCatalog.ToServerConfig(entry, _root, Env(), Path.Combine(_root, "state"));
            Assert.Equal(entry.Id, config.Name);
            if (entry.IsStdio)
            {
                Assert.Equal(McpTransportKind.Stdio, config.Transport);
                Assert.Contains(config.Command, new[] { "npx", "uvx" });
                // A pinned version, so what runs is what the end-to-end check ran: pkg@1.2.3, pkg==1.2.3, 0.0.1a9.
                Assert.Contains(config.Args, arg => System.Text.RegularExpressions.Regex.IsMatch(arg, @"^[@\w./-]+(@|==)\d+(\.\d+)+[a-z0-9]*$"));
                Assert.DoesNotContain(config.Args, arg => arg.EndsWith("@latest", StringComparison.Ordinal));
                Assert.DoesNotContain(config.Args, arg => arg.Contains("${", StringComparison.Ordinal));
            }
            else if (entry.Builtin != null)
            {
                Assert.Equal((McpTransportKind.Builtin, entry.Builtin), (config.Transport, config.Builtin));
                Assert.Equal("builtin", entry.Runtime);
                Assert.False(entry.Remote, entry.Id);
            }
            else
            {
                Assert.Equal(McpTransportKind.Http, config.Transport);
                Assert.StartsWith("https://", config.Url!.ToString(), StringComparison.Ordinal);
                Assert.True(entry.Remote, entry.Id);
            }
        }
    }

    [Fact]
    public void TheWorkspaceStateAndOptionalKeysAreFilledIn()
    {
        string workspace = Path.Combine(_root, "work space");
        McpServerConfig files = McpCatalog.ToServerConfig(Entry("filesystem"), workspace, Env());
        Assert.Equal(Path.GetFullPath(workspace), files.Args.Last());

        // The memory server's file goes in a directory of its own, created for it.
        string state = Path.Combine(_root, "state");
        McpServerConfig memory = McpCatalog.ToServerConfig(Entry("memory"), workspace, Env(), state);
        Assert.Equal(Path.Combine(Path.GetFullPath(state), "memory") + "/memory.jsonl", memory.Env["MEMORY_FILE_PATH"]);
        Assert.True(Directory.Exists(Path.Combine(state, "memory")));

        // So do the pages a browser's server writes where it runs. A local server that names no folder runs where the host does,
        // or, for a host whose folder is no place to write to, in its own.
        Assert.Equal(Path.Combine(Path.GetFullPath(state), "playwright"), McpCatalog.ToServerConfig(Entry("playwright"), null, Env(), state).Cwd);
        Assert.Null(McpCatalog.ToServerConfig(Entry("fetch"), null, Env(), state).Cwd);
        McpServerConfig apart = McpCatalog.ToServerConfig(Entry("chrome-devtools"), null, Env(), state, runningAsRoot: true, ownFolder: true);
        Assert.Equal(Path.Combine(Path.GetFullPath(state), "chrome-devtools"), apart.Cwd);
        Assert.True(Directory.Exists(apart.Cwd));
        Assert.Contains("--chrome-arg=--no-sandbox", apart.Args);
        Assert.Null(McpCatalog.ToServerConfig(Entry("context7"), null, Env(), state, ownFolder: true).Cwd);

        // An optional key left unset drops its header; set, it is sent.
        Assert.False(McpCatalog.ToServerConfig(Entry("context7"), null, Env()).Headers.ContainsKey("Authorization"));
        Assert.Equal("Bearer k-1", McpCatalog.ToServerConfig(Entry("context7"), null, Env(("CONTEXT7_API_KEY", "k-1"))).Headers["Authorization"]);

        Assert.Throws<ArgumentException>(() => McpCatalog.ToServerConfig(Entry("filesystem"), null, Env()));

        // Chrome does not start as root with its sandbox on: the browser servers take --no-sandbox only then.
        Assert.Contains("--no-sandbox", McpCatalog.ToServerConfig(Entry("playwright"), null, Env(), runningAsRoot: true).Args);
        Assert.DoesNotContain("--no-sandbox", McpCatalog.ToServerConfig(Entry("playwright"), null, Env(), runningAsRoot: false).Args);
        Assert.Contains("--chrome-arg=--no-sandbox", McpCatalog.ToServerConfig(Entry("chrome-devtools"), null, Env(), runningAsRoot: true).Args);
        Assert.Empty(McpCatalog.ToServerConfig(Entry("fetch"), null, Env(), runningAsRoot: true).Args.Where(a => a.Contains("sandbox")));
    }

    [Fact]
    public void ASelectionNamesCatalogServersOnly()
    {
        Assert.Equal(new[] { "fetch", "time" }, McpCatalog.ParseSelection(" fetch, time,fetch ").Select(e => e.Id));
        Assert.Empty(McpCatalog.ParseSelection(null));
        var error = Assert.Throws<ArgumentException>(() => McpCatalog.ParseSelection("fetch,no-such-server"));
        Assert.Contains("no-such-server", error.Message);
        Assert.Contains("filesystem", error.Message);
    }

    [Fact]
    public void EveryShippedServerHasASmokeCall()
    {
        // probe.sh runs one real call per catalog server; a server without one is never checked.
        string smoke = Path.Combine(RepoRoot(), "eng", "agent-harness", "mcp-catalog", "smoke.json");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(smoke), new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip });
        var ids = doc.RootElement.EnumerateObject().Select(p => p.Name).ToHashSet(StringComparer.Ordinal);
        Assert.All(McpCatalog.Entries, entry => Assert.True(ids.Contains(entry.Id), $"{entry.Id} has no smoke call"));
        Assert.All(ids, id => Assert.NotNull(McpCatalog.Find(id)));
    }

    private static string RepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir != null && !File.Exists(Path.Combine(dir, "TensorSharp.slnx")))
            dir = Path.GetDirectoryName(dir);
        return dir ?? throw new InvalidOperationException("The repository root was not found above the test binaries.");
    }

    [Fact]
    public void WhatCannotStartHereIsSaid()
    {
        Func<string, bool> nothingOnPath = _ => false;
        Func<string, bool> everythingOnPath = _ => true;
        Assert.Contains("npx", McpCatalog.Unavailable(Entry("filesystem"), Env(), onPath: nothingOnPath));
        Assert.Contains("uvx", McpCatalog.Unavailable(Entry("time"), Env(), onPath: nothingOnPath));
        // The git server opens its workspace as a repository and exits when it is not one: said before it is started.
        string plain = Path.Combine(_root, "plain");
        Directory.CreateDirectory(plain);
        Assert.Contains("not a Git repository", McpCatalog.Unavailable(Entry("git"), Env(), onPath: everythingOnPath, workspace: plain));
        Directory.CreateDirectory(Path.Combine(plain, ".git"));
        Assert.Null(McpCatalog.Unavailable(Entry("git"), Env(), onPath: everythingOnPath, workspace: plain));
        // A program a server runs, looked for as its launcher is.
        Assert.Contains("FFmpeg", McpCatalog.Unavailable(Entry("ffmpeg"), Env(), onPath: name => name == "npx"));
        Assert.Null(McpCatalog.Unavailable(Entry("ffmpeg"), Env(), onPath: everythingOnPath));
        Assert.Null(McpCatalog.Unavailable(Entry("time"), Env(), onPath: everythingOnPath));
        // A phone: no local program, but a remote service is fine.
        Assert.Contains("local program", McpCatalog.Unavailable(Entry("time"), Env(), canStartProcesses: false, onPath: everythingOnPath));
        Assert.Null(McpCatalog.Unavailable(Entry("deepwiki"), Env(), canStartProcesses: false, onPath: nothingOnPath));
        // A server of this program needs neither, only a system it can work on.
        Assert.Equal(McpBuiltinServers.Unavailable("computer"),
            McpCatalog.Unavailable(Entry("computer"), Env(), canStartProcesses: false, onPath: nothingOnPath));

        McpConfig file = McpConfig.Parse("{ \"mcpServers\": { \"deepwiki\": { \"url\": \"https://example.invalid/mcp\" } } }", "f.json");
        var clash = Assert.Throws<ArgumentException>(() => McpCatalog.Combine(file, McpCatalog.ParseSelection("deepwiki"), _root, Env()));
        Assert.Contains("--mcp-config", clash.Message);
        McpConfig both = Assert.IsType<McpConfig>(McpCatalog.Combine(file, McpCatalog.ParseSelection("exa"), _root, Env()));
        Assert.Equal(new[] { "deepwiki", "exa" }, both.Servers.Select(s => s.Name));
        Assert.Same(file, McpCatalog.Combine(file, Array.Empty<McpCatalogEntry>(), _root));
    }

    [Fact]
    public void TheServerOptionsTakeMcpAndItsVariable()
    {
        ServerHostingOptions chosen = ServerOptionsBuilder.Build(new[] { "--no-skills", "--mcp", "deepwiki", "--mcp", "exa" }, _root);
        Assert.Equal(new[] { "deepwiki", "exa" }, chosen.McpConfig!.Servers.Select(s => s.Name));
        Assert.Throws<ArgumentException>(() => ServerOptionsBuilder.Build(new[] { "--mcp", "nope" }, _root));
    }

    // ---------------------------------------------------------------- servers on and off at run time

    [Fact]
    public async Task ServersAreTurnedOnAndOffAndARequestCanNameItsOwn()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        Assert.False(host.HasTools);

        McpServerStatus one = await host.AddAsync(Fixture("one"));
        McpServerStatus two = await host.AddAsync(Fixture("two"));
        Assert.True(one.Connected && two.Connected);
        Assert.Contains(host.Declarations, d => d.Name == "mcp__one__echo");
        Assert.Contains(host.Declarations, d => d.Name == "mcp__two__echo");

        // A request naming one server is offered that server's tools only, and calls through the view work.
        McpToolHost onlyOne = host.Only(new[] { "one" });
        Assert.All(onlyOne.Declarations, d => Assert.StartsWith("mcp__one__", d.Name, StringComparison.Ordinal));
        Assert.False(onlyOne.Owns("mcp__two__echo"));
        Assert.Equal("hi", onlyOne.Execute(Call("mcp__one__echo", new { text = "hi" }), null, default).Content);
        Assert.False(host.Only(Array.Empty<string>()).HasTools);

        // Off: its tools go, and a call already planned against it says so.
        Assert.True(await host.RemoveAsync("one"));
        Assert.False(host.Has("one"));
        Assert.DoesNotContain(host.Declarations, d => d.Name.StartsWith("mcp__one__", StringComparison.Ordinal));
        Assert.False(onlyOne.HasTools);
        Assert.False(await host.RemoveAsync("one"));

        // The list a UI shows: the catalog first, then this host's other servers.
        IReadOnlyList<McpListedServer> rows = McpCatalog.List(host);
        Assert.Equal(McpCatalog.Entries.Select(e => e.Id).Append("two"), rows.Select(r => r.Id));
        McpListedServer custom = rows.Last();
        Assert.False(custom.Catalog);
        Assert.True(custom.Enabled && custom.Connected);
        Assert.Equal(host.ToolCounts["two"], custom.Tools);
    }

    [Fact]
    public async Task AServerThatDoesNotStartIsListedWithItsError()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpServerConfig broken = McpConfig.Parse("{ \"mcpServers\": { \"broken\": { \"command\": \"ts-mcp-no-such-program\" } } }", "b.json")
            .Servers.Single();
        McpServerStatus status = await host.AddAsync(broken);
        Assert.False(status.Connected);
        Assert.False(string.IsNullOrEmpty(status.Error));
        Assert.False(host.HasTools);
    }

    [Fact]
    public async Task ALongResultKeepsItsHeadAndTail()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        await host.AddAsync(Fixture("fix"));
        string text = "HEAD-" + new string('x', 5000) + "-TAIL";

        string kept = host.Execute(Call("mcp__fix__echo", new { text }), null, default, maxChars: 200).Content;
        Assert.StartsWith("HEAD-", kept, StringComparison.Ordinal);
        Assert.EndsWith("-TAIL", kept, StringComparison.Ordinal);
        Assert.Contains("chars truncated", kept, StringComparison.Ordinal);
        Assert.True(kept.Length < 260, kept.Length.ToString());
        Assert.Equal(text, host.Execute(Call("mcp__fix__echo", new { text }), null, default).Content);
    }

    [Fact]
    public async Task ARequestsMcpServersNarrowItsTools()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        await host.AddAsync(Fixture("one"));
        await host.AddAsync(Fixture("two"));
        ServerHostingOptions options = ServerOptionsBuilder.Build(new[] { "--no-skills" }, _root);
        options.AttachMcp(host);

        SkillRequestPlan all = Assert.IsType<SkillRequestPlan>(SkillRequestPlan.Create(
            null!, null, null, null, "qwen35", 32768, options, out _));
        Assert.Contains(all.Tools, t => t.Name == "mcp__one__echo");
        Assert.Contains(all.Tools, t => t.Name == "mcp__two__echo");
        // The read cap of a 32k window, not the default: an MCP result is held to it.
        Assert.Equal(SkillRequestPlan.ReadCapFor(32768), all.ToolContext.MaxReadBytes);

        SkillRequestPlan narrowed = Assert.IsType<SkillRequestPlan>(SkillRequestPlan.Create(
            null!, null, null, null, "qwen35", 32768, options, out _, mcpServers: new[] { "two" }));
        Assert.DoesNotContain(narrowed.Tools, t => t.Name.StartsWith("mcp__one__", StringComparison.Ordinal));
        Assert.Contains(narrowed.Tools, t => t.Name == "mcp__two__echo");

        SkillRequestPlan? none = SkillRequestPlan.Create(
            null!, null, null, null, "qwen35", 32768, options, out _, mcpServers: Array.Empty<string>());
        Assert.True(none == null || none.Tools.All(t => !t.Name.StartsWith(McpToolHost.NamePrefix, StringComparison.Ordinal)));
    }

    [Theory]
    [InlineData("{}", null)]
    [InlineData("{\"mcp_servers\": null}", null)]
    [InlineData("{\"mcp_servers\": []}", "")]
    [InlineData("{\"mcp_servers\": [\"exa\", \"time\"]}", "exa,time")]
    public void TheRequestFieldIsRead(string body, string? expected)
    {
        using JsonDocument doc = JsonDocument.Parse(body);
        IReadOnlyList<string>? servers = SkillSelectionParser.ParseMcpServers(doc.RootElement);
        Assert.Equal(expected, servers == null ? null : string.Join(",", servers));
    }
}
