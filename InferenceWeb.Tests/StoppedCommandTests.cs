// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.AgentHost.CodeExec;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// A turn that is stopped stops what it runs.
///
/// <para>
/// The loop that is told to stop gives its tool call up at once. The command behind it ran on for as long as its own deadline
/// allowed, up to ten minutes, and held the conversation's workspace: whoever said "stop, do this instead" waited for a result
/// that nobody would see.
/// </para>
/// </summary>
public sealed class StoppedCommandTests : IDisposable
{
    private readonly string _base = Path.Combine(Path.GetTempPath(), "ts-stopped-" + Guid.NewGuid().ToString("N"));
    private readonly SessionWorkspaceManager _workspaces;
    private readonly SessionWorkspace _workspace;
    private readonly CancellationTokenSource _stop = new();

    public StoppedCommandTests()
    {
        Directory.CreateDirectory(_base);
        _workspaces = new SessionWorkspaceManager(Path.Combine(_base, "sessions"));
        _workspace = _workspaces.GetOrCreate("stopped");
    }

    public void Dispose()
    {
        _workspaces.Release("stopped");
        try { Directory.Delete(_base, recursive: true); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { /* best effort */ }
        _stop.Dispose();
    }

    private static bool HavePosixShell =>
        ShellProgram.TryResolve(null, out ShellProgram? shell, out _) && shell is { Kind: ShellKind.Posix };

    private CodeExecOptions Options() => new()
    {
        Enabled = true,
        Sandbox = SkillSandboxMode.Off,
        Timeout = TimeSpan.FromMinutes(5),
        ScratchDirectory = _base,
    };

    private SkillToolContext Context(ShellRunner runner) => new([])
    {
        CodeRunner = new CodeRunnerAdapter(runner, Options()),
        Workspace = _workspace,
    };

    private static ToolCall Shell(string command, bool background = false)
    {
        var call = new ToolCall { Name = ShellTools.ShellToolName, Arguments = new Dictionary<string, object> { ["command"] = command } };
        if (background)
            call.Arguments["run_in_background"] = true;
        return call;
    }

    // The id that a command has written, once it runs.
    private int IdOf(string file)
    {
        string path = Path.Combine(_workspace.WorkDirectory, file);
        for (var waited = Stopwatch.StartNew(); waited.Elapsed < TimeSpan.FromSeconds(60); Thread.Sleep(20))
        {
            if (File.Exists(path) && int.TryParse(File.ReadAllText(path), NumberStyles.Integer, CultureInfo.InvariantCulture, out int id))
                return id;
        }
        throw new TimeoutException("the command did not start");
    }

    private static bool Runs(int id) => PosixSpawn.getpgid(id) >= 0;

    private static bool EndsWithin(int id, int seconds)
    {
        for (var waited = Stopwatch.StartNew(); waited.Elapsed < TimeSpan.FromSeconds(seconds); Thread.Sleep(20))
        {
            if (!Runs(id))
                return true;
        }
        return false;
    }

    [Fact]
    public async Task AStoppedCallEndsItsCommand_AndTheNextOneDoesNotWaitForIt()
    {
        if (!HavePosixShell) return;
        using var runner = new ShellRunner(Options());
        SkillToolContext context = Context(runner);
        Task<SkillToolResult> stopped = Task.Run(() => SkillTools.Execute(
            Shell("echo $$ > id; sleep 120; echo late > late"), context, cancellationToken: _stop.Token));
        int id = IdOf("id");

        _stop.Cancel();
        var waited = Stopwatch.StartNew();
        SkillToolResult next = await Task.Run(() => SkillTools.Execute(Shell("echo the next one"), context));

        Assert.True(waited.Elapsed < TimeSpan.FromSeconds(60), $"the next command waited for {waited.Elapsed.TotalSeconds:0} s");
        Assert.Contains("the next one", next.Content, StringComparison.Ordinal);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => stopped);
        Assert.False(Runs(id), "the command goes on");
        Assert.False(File.Exists(Path.Combine(_workspace.WorkDirectory, "late")));
    }

    [Fact]
    public async Task AStoppedCallEndsTheScriptOfItsSkillToo()
    {
        if (!HavePosixShell) return;
        string root = Path.Combine(_base, "skills"), skill = Path.Combine(root, "waits");
        Directory.CreateDirectory(Path.Combine(skill, "scripts"));
        File.WriteAllText(Path.Combine(skill, "SKILL.md"), "---\nname: waits\ndescription: a script that takes long\n---\nBody.");
        File.WriteAllText(Path.Combine(skill, "scripts", "wait.sh"), "echo $$ > id\nsleep 120\n");
        var context = new SkillToolContext(new SkillRegistry(new SkillRegistryOptions { Roots = [root] }).Skills)
        {
            ScriptRunner = new SkillScriptRunner(new SkillScriptRunnerOptions
            {
                Sandbox = SkillSandboxMode.Off, Workspace = _workspace, Timeout = TimeSpan.FromMinutes(5),
            }),
            Workspace = _workspace,
        };
        Task<SkillToolResult> stopped = Task.Run(() => SkillTools.Execute(new ToolCall
        {
            Name = SkillTools.RunToolName,
            Arguments = new Dictionary<string, object> { ["skill"] = "waits", ["path"] = "scripts/wait.sh" },
        }, context, cancellationToken: _stop.Token));
        int id = IdOf("id");

        _stop.Cancel();

        Assert.Same(stopped, await Task.WhenAny(stopped, Task.Delay(TimeSpan.FromSeconds(60))));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => stopped);
        Assert.False(Runs(id), "the script goes on");
    }

    [Fact]
    public void AStoppedCallStartsNothingMore()
    {
        // The command fails on a missing package as it is stopped. The host would install that and run the command again.
        var backend = new FakeShellBackend
        {
            Answer = _ =>
            {
                _stop.Cancel();
                return FakeShellBackend.Ok("", "ModuleNotFoundError: No module named 'missing'\n", exitCode: 1);
            },
        };
        var installer = new RecordingInstaller();
        using var runner = new ShellRunner(Options(), backend: backend, installer: installer);

        Assert.ThrowsAny<OperationCanceledException>(() => SkillTools.Execute(Shell("python3 report.py"), Context(runner), cancellationToken: _stop.Token));

        Assert.Single(backend.Launches);
        Assert.Empty(installer.Requests);
    }

    [Fact]
    public void ACommandInTheBackgroundOutlivesTheCallThatStartedIt()
    {
        if (!HavePosixShell) return;
        using var runner = new ShellRunner(Options());
        SkillToolResult started = SkillTools.Execute(Shell("echo $$ > id; sleep 120", background: true), Context(runner), cancellationToken: _stop.Token);
        Assert.True(started.Ok, started.Content);
        int id = IdOf("id");

        _stop.Cancel();
        Assert.False(EndsWithin(id, 1), "a command in the background ended with the turn that started it");

        _workspaces.Release("stopped");
        Assert.True(EndsWithin(id, 30), "a command in the background outlived its conversation");
    }
}
