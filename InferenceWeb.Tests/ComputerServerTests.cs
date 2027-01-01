// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Computer;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.Runtime;
using static InferenceWeb.Tests.ComputerSnapshotTests;

namespace InferenceWeb.Tests;

/// <summary>
/// The catalog's <c>computer</c> server (<see cref="ComputerServer"/>) on a desktop that is only told about: what each
/// tool does and answers, what it refuses, that one action runs at a time, and that a cancelled one lets go of what it
/// held. Real desktops are used by eng/agent-harness/computer/computer_e2e.py.
/// </summary>
public sealed class ComputerServerTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-computer-tests-" + Guid.NewGuid().ToString("N"));
    private readonly FakeDesktop _desktop = new();
    private readonly Recorder _log = new();
    private readonly HostPlaces _own = new();
    private readonly ComputerServer _server;
    private string _chat = "chat";

    public ComputerServerTests()
    {
        Directory.CreateDirectory(_root);
        _server = Server(_desktop);
    }

    public void Dispose()
    {
        _server.Dispose();
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private ComputerServer Server(IDesktop desktop, Func<string, IEnumerable<string>>? entries = null, double patience = 60) =>
        new(desktop, _log, Path.Combine(_root, "state", "computer.lock"), TimeSpan.FromMilliseconds(1))
        {
            DocumentFolders = [Path.Combine(_root, "home"), Path.Combine(_root, "home", "Desktop"), "", Path.Combine(_root, "home", "Desktop")],
            EntriesOf = entries ?? Directory.EnumerateFileSystemEntries, FolderPatience = TimeSpan.FromSeconds(patience), Own = _own,
        };

    private async Task<(string Text, bool Ok)> Call(string tool, object? arguments = null, CancellationToken cancellationToken = default)
    {
        JsonObject result = await _server.CallToolAsync(tool, JsonSerializer.SerializeToElement(arguments ?? new { }), _chat, cancellationToken);
        return ((string)result["content"]![0]!["text"]!, result["isError"] == null);
    }

    private async Task<string> Ok(string tool, object? arguments = null)
    {
        (string text, bool ok) = await Call(tool, arguments);
        Assert.True(ok, text);
        return text;
    }

    private async Task<string> Refused(string tool, object? arguments = null)
    {
        int done = _desktop.Done.Count;
        (string text, bool ok) = await Call(tool, arguments);
        Assert.False(ok, text);
        Assert.DoesNotContain(_desktop.Done.Skip(done), one => !one.StartsWith("move", StringComparison.Ordinal));
        return text;
    }

    // ---------------------------------------------------------------- a desktop to be told about

    /// <summary>An editor in front of a terminal; what the server does with them is written down.</summary>
    private sealed class FakeDesktop : IDesktop
    {
        private int _inside;

        public readonly DesktopWindow Editor = new("editor", "letter.txt - Editor", new ScreenRect(100, 100, 800, 600), true);
        public readonly DesktopWindow Second = new("second", "notes.txt - Editor", new ScreenRect(300, 200, 400, 300), false);
        public readonly DesktopWindow Terminal = new("terminal", "ada@host: ~", new ScreenRect(0, 0, 500, 300), false);
        public string Text = "Dear Ada,";
        public UiElement? HasFocus;

        /// <summary>Called for each question what has the focus, to have it change.</summary>
        public Action? Asked { get; set; }

        public FakeDesktop() => Apps =
        [
            new("Editor", 11, ["org.example.Editor", "example-editor"], [Editor, Second]),
            new("XTerm", 12, ["xterm"], [Terminal]),
        ];

        public List<DesktopApp> Apps { get; set; }

        /// <summary>What was done to it, in order.</summary>
        public List<string> Done { get; } = [];

        /// <summary>Whether two calls were ever inside it together.</summary>
        public bool Overlapped { get; private set; }

        /// <summary>Called for each thing done, to have it change something.</summary>
        public Action<string>? React { get; set; }

        public Func<DesktopWindow, UiElement?>? Shows { get; set; }

        public Func<(int Pid, object? Window)?>? Under { get; set; }

        /// <summary>What becomes of a text that a field is given through accessibility.</summary>
        public Insertion Takes { get; set; } = Insertion.Done;

        /// <summary>Whether windows come to the front.</summary>
        public bool Comes { get; set; } = true;

        /// <summary>What lies over the windows.</summary>
        public List<(DesktopApp App, DesktopWindow Window)> Over { get; } = [];

        public List<InstalledApp> Installed { get; } =
        [
            new("Editor", ["org.example.Editor"], "/bin/editor"), new("Calculator", ["org.example.Calculator", "計算機"], "/bin/calc"),
            new("XTerm", ["xterm"], "/bin/xterm"), new("Htop", ["htop"], "/bin/htop", Terminal: true),
        ];

        private void Do(string what)
        {
            lock (Done)
                Done.Add(what);
            React?.Invoke(what);
        }

        private T Alone<T>(Func<T> work)
        {
            Overlapped |= Interlocked.Increment(ref _inside) != 1;
            try { return work(); }
            finally { Interlocked.Decrement(ref _inside); }
        }

        public McpAccessNotice? Notice { get; set; }

        public McpAccessNotice? PictureNotice { get; set; }

        public void RequestAccess() => Do("request access");

        public KeyModifiers ShortcutModifier { get; set; } = KeyModifiers.Control;

        public IReadOnlyList<DesktopApp> RunningApps(CancellationToken cancellationToken) => Alone(() => Apps.ToArray());

        public IReadOnlyList<InstalledApp> InstalledApps(CancellationToken cancellationToken) => Installed;

        public void Open(InstalledApp app, string? file, CancellationToken cancellationToken) => Do($"open {app.Handle} {file}".Trim());

        public bool Activate(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken)
        {
            Do("activate " + window.Handle);
            return Comes;
        }

        public IReadOnlyList<(DesktopApp App, DesktopWindow Window)> Above(DesktopApp app, DesktopWindow window, ScreenRect area, CancellationToken cancellationToken) => Over;

        public UiElement? Read(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken) => Alone(() =>
        {
            Thread.Sleep(1);
            return Shows != null ? Shows(window) : window.Handle == Editor.Handle ? Window() : Element("window", window.Title, at: (0, 0, 10, 10), children: Element("text", value: "Only text"));
        });

        public UiElement Window() => Element("window", Editor.Title, at: (100, 100, 800, 600), children: Parts());

        public UiElement[] Parts() =>
        [
            Element("button", "Save", handle: "save", state: ElementState.Reachable, at: (110, 110, 60, 30)),
            Element("button", "Undo", handle: "undo", state: ElementState.Reachable | ElementState.Disabled, at: (180, 110, 60, 30)),
            Element("textbox", "Subject", handle: "subject", state: ElementState.Reachable | ElementState.Editable, at: (110, 150, 300, 30)),
            Element("textbox", "Password", handle: "password", state: ElementState.Reachable | ElementState.Password, at: (450, 150, 300, 30)),
            Element("textbox", "Letter", Text, ElementState.Reachable | ElementState.Editable | ElementState.MultiLine, (110, 200, 700, 400), handle: "letter"),
        ];

        public string? Reason { get; set; }

        public string? Unreadable(DesktopApp app) => Reason;

        public UiElement? Read(object element, CancellationToken cancellationToken) =>
            All((Shows != null ? Shows(Editor) : null) ?? Window()).FirstOrDefault(part => part.Handle.Equals(element));

        private static IEnumerable<UiElement> All(UiElement element) => element.Children.SelectMany(All).Prepend(element);

        public UiElement? Focused(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken)
        {
            Asked?.Invoke();
            return HasFocus;
        }

        public bool PointerFirst { get; set; } = true;

        public bool Press(object element, CancellationToken cancellationToken)
        {
            Do("press " + element);
            return true;
        }

        public bool Focus(object element, CancellationToken cancellationToken)
        {
            Do("focus " + element);
            HasFocus = Read(element, cancellationToken);
            return true;
        }

        public Insertion Insert(object element, string text, bool replace, CancellationToken cancellationToken)
        {
            if (Takes != Insertion.Refused)
                Do($"{(replace ? "fill" : "insert into")} {element}: {text}");
            return Takes;
        }

        public (int Pid, object? Window)? At(int x, int y) => Under != null ? Under() : (11, Editor.Handle);

        public void MovePointer(int x, int y) => Do($"move {x},{y}");

        public void Button(PointerButton button, bool down, int clicks) => Do($"{button} {(down ? "down" : "up")} {clicks}");

        public void Wheel(int stepsRight, int stepsDown) => Do($"wheel {stepsRight},{stepsDown}");

        public void Key(DesktopApp app, KeyStroke stroke, bool down) =>
            Do($"{(stroke == new KeyStroke(stroke.Modifiers, NamedKey.None) ? stroke.Modifiers.ToString() : stroke with { Modifiers = KeyModifiers.None })} {(down ? "down" : "up")}");

        public void TypeKeys(DesktopApp app, string text, CancellationToken cancellationToken) => Do("keys " + text);

        public (Picture Picture, ScreenRect Area) Capture(DesktopApp app, DesktopWindow window, ScreenRect area, CancellationToken cancellationToken)
        {
            Do($"picture {area.X},{area.Y} {area.Width}x{area.Height}");
            return (new Picture(area.Width * 2, area.Height * 2, Enumerable.Repeat((byte)200, area.Width * area.Height * 12).ToArray()), area);  // two pixels for each point
        }

        public void Disconnect() => Alone(() =>
        {
            Thread.Sleep(1);
            Do("disconnect");
            return 0;
        });

        public void Dispose() => Do("dispose");
    }

    private sealed class Recorder : ILogger
    {
        public List<string> Lines { get; } = [];

        public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
        {
            lock (Lines)
                Lines.Add(formatter(state, exception));
        }
    }

    // ---------------------------------------------------------------- the server among the others

    [Fact]
    public async Task ItsToolsAreUsedLikeThoseOfAnyServer()
    {
        McpServerConfig config = McpConfig.Parse("{ \"mcpServers\": { \"computer\": { \"builtin\": \"computer\" } } }", "test.json").Servers.Single();
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpServerStatus status = await host.AddAsync(new McpClient(config, _server), default);
        Assert.True(status.Connected, status.Error);
        Assert.Null(status.Notice);
        Assert.Equal(new[] { "list_apps", "open_app", "snapshot", "click", "type", "press_key", "scroll", "drag", "take_screenshot", "wait_for" }
            .Select(tool => "mcp__computer__" + tool).Order(StringComparer.Ordinal), host.Declarations.Select(tool => tool.Name).Order(StringComparer.Ordinal));
        // Every chat that has them on carries them: they stay small.
        Assert.InRange(_server.ListTools().ToJsonString().Length, 1000, 6000);

        var call = new ToolCall { Name = "mcp__computer__snapshot", Arguments = new Dictionary<string, object?> { ["app"] = "editor" } };
        var answer = host.Execute(call, null, default);
        Assert.True(answer.Ok);
        Assert.StartsWith("Window \"letter.txt - Editor\" of Editor:\n- button \"Save\" [ref=e1]\n- button \"Undo\" [disabled] [ref=e2]\n", answer.Content, StringComparison.Ordinal);
        Assert.Contains("- textbox \"Letter\" [ref=e5]: Dear Ada,", answer.Content);
        Assert.Contains("Other windows of Editor (click a ref to bring one to the front): \"notes.txt - Editor\" [ref=e6]", answer.Content);

        call = new ToolCall { Name = "mcp__computer__click", Arguments = new Dictionary<string, object?> { ["ref"] = "e2" } };
        answer = host.Execute(call, null, default);
        Assert.False(answer.Ok);
        Assert.Contains("is disabled, so nothing was clicked", answer.Content);
    }

    [Fact]
    public async Task WithoutThePermissionEveryCallSaysWhatToAllowUntilItIsGiven()
    {
        _desktop.Notice = new McpAccessNotice("Switch TensorAgent on in System Settings.", "accessibility", "TensorAgent");
        await using McpToolHost host = McpToolHost.CreateEmpty();
        McpServerConfig config = McpConfig.Parse("{ \"mcpServers\": { \"computer\": { \"builtin\": \"computer\" } } }", "test.json").Servers.Single();
        McpServerStatus status = await host.AddAsync(new McpClient(config, _server), default);
        Assert.True(status.Connected);
        Assert.Equal(_desktop.Notice, status.Notice);
        Assert.Equal(_desktop.Notice, McpCatalog.List(host).Single(row => row.Id == "computer").Notice);
        Assert.Equal(_desktop.Notice.Text, await Refused("list_apps"));
        Assert.Empty(_desktop.Done);  // nothing but a person's own switch makes the system ask

        host.RequestAccess("computer");
        Assert.Equal(new[] { "request access" }, _desktop.Done);
        _desktop.Notice = null;
        await Ok("list_apps");
        Assert.Null(McpCatalog.List(host).Single(row => row.Id == "computer").Notice);

        // Pictures need a permission of their own; the rest works without it.
        _desktop.PictureNotice = new McpAccessNotice("Allow screen recording.", "screen-recording", "TensorAgent");
        Assert.Equal(_desktop.PictureNotice, McpCatalog.List(host).Single(row => row.Id == "computer").Notice);
        Assert.Equal(_desktop.PictureNotice.Text, await Refused("take_screenshot"));
        await Ok("snapshot");
    }

    /// <summary>The source files of the hosts and what they are made of that hold each of the given pieces of code.</summary>
    private static Func<string, string[]> Sources()
    {
        string root = AppContext.BaseDirectory;
        while (!File.Exists(Path.Combine(root, "TensorSharp.slnx")))
            root = Path.GetDirectoryName(root)!;
        (string Name, string Text)[] sources = Directory.EnumerateDirectories(root, "TensorSharp.*").Append(Path.Combine(root, "TensorAgent", "src"))
            .SelectMany(dir => Directory.EnumerateFiles(dir, "*.cs", SearchOption.AllDirectories))
            .Select(file => (Path.GetRelativePath(root, file).Replace('\\', '/'), File.ReadAllText(file))).ToArray();
        return code => sources.Where(source => source.Text.Contains(code)).Select(source => source.Name).Order(StringComparer.Ordinal).ToArray();
    }

    [Fact]
    public void OnlyTheUsersSwitchInTheAppMakesTheSystemAsk()
    {
        Func<string, string[]> sourcesWith = Sources();
        const string App = "TensorAgent/src/TensorAgent.Core/Hosting/", Mac = "TensorSharp.AgentHost/Computer/Mac/";
        Assert.Equal(new[] { App + "WebUiRoutes.Mcp.cs" }, sourcesWith(".SwitchMcpAsync("));
        Assert.Equal(new[] { App + "AgentAppHost.cs" }, sourcesWith("Mcp.RequestAccess("));
        Assert.Equal(new[] { Mac + "MacDesktop.cs" }, sourcesWith("MacPermission.Ask("));
        Assert.Equal(new[] { Mac + "MacPermission.cs" }, sourcesWith("MacNative.PromptOption"));
        Assert.Equal(new[] { Mac + "MacPermission.cs" }, sourcesWith("MacNative.CGRequestScreenCaptureAccess"));
    }

    /// <summary>What a host does not name is not kept from the model.</summary>
    [Fact]
    public void EveryHostNamesItsPageAndItsSettings()
    {
        Func<string, string[]> sourcesWith = Sources();
        const string App = "TensorAgent/src/TensorAgent.Core/Hosting/AgentAppHost.cs", Server = "TensorSharp.Server.Host/Program.cs";
        Assert.Equal(new[] { App, Server }, sourcesWith("HostPlaces.Own.AddPage("));
        Assert.Equal(new[] { App, "TensorSharp.Cli/Program.cs", Server }, sourcesWith("HostPlaces.Own.AddFolder("));
        Assert.Equal(new[] { Server }, sourcesWith("app.UseFrameRefusal()"));
    }

    // ---------------------------------------------------------------- programs

    [Fact]
    public async Task ProgramsAreListedWithWhatMayBeDoneWithThem()
    {
        _desktop.Apps.Add(new DesktopApp("KeePassXC", 13, ["org.keepassxc.KeePassXC"], [new DesktopWindow("vault", "Vault", default, false, Minimized: true)]));
        Assert.Equal("Programs with a window open, the one in front first:\n- Editor: \"letter.txt - Editor\", \"notes.txt - Editor\"\n"
            + "- XTerm: \"ada@host: ~\" (only to look at)\n- KeePassXC: \"Vault\" (minimized) (only for the user)\n", await Ok("list_apps"));
        // The ones that would be refused are not offered.
        Assert.Equal("Programs that can be opened (2): Calculator, Editor.", await Ok("list_apps", new { installed = true }));
        Assert.Contains("Only the user may use it", await Refused("snapshot", new { app = "KeePassXC" }));

        _desktop.Apps.Clear();
        Assert.Contains("open_app opens one", await Ok("list_apps"));
        Assert.Contains("open_app can open", await Refused("snapshot"));
    }

    [Fact]
    public async Task AProgramIsOpenedByAnyOfItsNames()
    {
        var calculator = new DesktopApp("Calculator", 21, ["org.example.Calculator"], [new DesktopWindow("calc", "Calculator", default, true)]);
        _desktop.React = done => { if (done.StartsWith("open", StringComparison.Ordinal)) _desktop.Apps.Insert(0, calculator); };
        Assert.StartsWith("Opened Calculator.\nWindow \"Calculator\" of Calculator:\n", await Ok("open_app", new { name = "計算機" }), StringComparison.Ordinal);
        Assert.Equal(new[] { "open /bin/calc" }, _desktop.Done);

        _desktop.Done.Clear();
        Assert.StartsWith("Editor is running; its window is in front now.\n", await Ok("open_app", new { name = "example editor" }), StringComparison.Ordinal);
        Assert.Equal(new[] { "activate editor" }, _desktop.Done);

        Assert.Equal("There is no program 'Example Paint' on this computer. Similar ones: Editor, Calculator.", await Refused("open_app", new { name = "Example Paint" }));
        Assert.Contains("list_apps with installed: true", await Refused("open_app", new { name = "Word" }));
        Assert.Contains("outside the sandbox", await Refused("open_app", new { name = "htop" }));
        Assert.Equal("'name' is missing.", await Refused("open_app"));

        _desktop.Apps.Remove(calculator);
        _desktop.Shows = _ => null;
        Assert.EndsWith("It may still be starting; wait_for with a time looks again.\n", await Ok("open_app", new { name = "Calculator" }), StringComparison.Ordinal);
    }

    [Fact]
    public async Task AFileIsHandedOnByItsFullPath()
    {
        string file = Path.Combine(_root, "letter.txt");
        File.WriteAllText(file, "Dear Ada");
        _desktop.React = done => _desktop.Apps[0] = _desktop.Apps[0] with { Windows = [_desktop.Editor with { Title = "other.txt - Editor" }] };
        Assert.StartsWith("Opened Editor.\n", await Ok("open_app", new { name = "Editor", file }), StringComparison.Ordinal);
        Assert.Equal("open /bin/editor " + file, _desktop.Done.Single());
        Assert.Equal($"There is no file '{file}.gone'.", await Refused("open_app", new { name = "Editor", file = file + ".gone" }));
        string launcher = Path.Combine(_root, "x.desktop");
        File.WriteAllText(launcher, "");
        Assert.Contains("only open documents", await Refused("open_app", new { name = "Editor", file = launcher }));

        // An editor would change the host's settings, and a file manager opens a file in whatever is meant for it.
        _own.AddFolder(Path.Combine(_root, "settings"));
        Directory.CreateDirectory(Path.Combine(_root, "settings"));
        string servers = Path.Combine(_root, "settings", "mcp-servers.json");
        File.WriteAllText(servers, "{}");
        Assert.Contains("belongs to the settings of the program you are part of", await Refused("open_app", new { name = "Editor", file = servers }));
        _desktop.Installed.Add(new InstalledApp("Files", ["org.example.Files"], "/bin/files", FileManager: true));
        Assert.Contains("it opens only folders here", await Refused("open_app", new { name = "Files", file }));
        _desktop.React = done => { if (done.StartsWith("open", StringComparison.Ordinal)) _desktop.Apps.Insert(0, new("Files", 16, ["org.example.Files"], [new DesktopWindow("folder", "ada", default, true)])); };
        Assert.StartsWith("Opened Files.\n", await Ok("open_app", new { name = "Files", file = _root }), StringComparison.Ordinal);
    }

    /// <summary>"Open the letter": the model knows what a file is called, and not where the user's folders are.</summary>
    [Fact]
    public async Task AFileInTheUsersOwnFoldersIsFoundByItsName()
    {
        string home = Path.Combine(_root, "home"), desk = Path.Combine(home, "Desktop");
        Directory.CreateDirectory(Path.Combine(home, "papers"));
        Directory.CreateDirectory(desk);
        string letter = Path.Combine(desk, "letter.txt"), plan = Path.Combine(home, "papers", "plan.txt");
        File.WriteAllText(letter, "Dear Ada");
        File.WriteAllText(plan, "1. Tea");
        int opened = 0;
        _desktop.React = done => _desktop.Apps[0] = _desktop.Apps[0] with { Windows = [_desktop.Editor with { Title = $"{++opened} - Editor" }] };
        foreach ((string given, string found) in new[] { ("letter.txt", letter), ("Desktop/letter.txt", letter), ("~/papers/plan.txt", plan), ("papers/plan.txt", plan) })
        {
            _desktop.Done.Clear();
            Assert.StartsWith($"Opened Editor with {found}.\n", await Ok("open_app", new { name = "Editor", file = given }), StringComparison.Ordinal);
            Assert.Equal("open /bin/editor " + found, _desktop.Done.Single());
        }
        Assert.Contains("There is no file 'plan.txt' in the user's home folder", await Refused("open_app", new { name = "Editor", file = "plan.txt" }));
        File.WriteAllText(Path.Combine(home, "letter.txt"), "Dear Bob");
        string several = await Refused("open_app", new { name = "Editor", file = "letter.txt" });
        Assert.Contains($"There are several: {Path.Combine(home, "letter.txt")}, {letter}.", several);
        File.WriteAllText(Path.Combine(home, "run.desktop"), "");
        Assert.Contains("only open documents", await Refused("open_app", new { name = "Editor", file = "run.desktop" }));
    }

    /// <summary>"Open my notes": nobody says ".txt", and the agent's shell, which could look, has another home folder.</summary>
    [Fact]
    public async Task AFileIsFoundByItsNameAsPeopleSayIt()
    {
        string home = Path.Combine(_root, "home"), desk = Path.Combine(home, "Desktop");
        Directory.CreateDirectory(desk);
        string notes = Path.Combine(home, "notes.txt"), list = Path.Combine(desk, "Shopping-List.md"), minutes = Path.Combine(desk, "会议记录.docx");
        foreach (string file in new[] { notes, list, minutes, Path.Combine(home, ".shopping-list"), Path.Combine(home, "notes 2.txt"), Path.Combine(home, "run.desktop") })
            File.WriteAllText(file, "");
        int opened = 0;
        _desktop.React = done => _desktop.Apps[0] = _desktop.Apps[0] with { Windows = [_desktop.Editor with { Title = $"{++opened} - Editor" }] };
        foreach ((string given, string found) in new[] { ("notes", notes), ("~/notes", notes), (Path.Combine(home, "notes"), notes), ("shopping list", list), ("会议记录", minutes) })
        {
            _desktop.Done.Clear();
            Assert.StartsWith($"Opened Editor with {found}.\n", await Ok("open_app", new { name = "Editor", file = given }), StringComparison.Ordinal);
            Assert.Equal("open /bin/editor " + found, _desktop.Done.Single());
        }
        Assert.Contains("There is no file 'note' in the user's home folder", await Refused("open_app", new { name = "Editor", file = "note" }));
        Assert.Equal($"There is no file '{Path.Combine(_root, "gone", "notes")}'.", await Refused("open_app", new { name = "Editor", file = Path.Combine(_root, "gone", "notes") }));
        Assert.Contains("only open documents", await Refused("open_app", new { name = "Editor", file = "run" }));
        File.WriteAllText(Path.Combine(desk, "Notes.md"), "");
        Assert.Contains($"There are several: {notes}, {Path.Combine(desk, "Notes.md")}.", await Refused("open_app", new { name = "Editor", file = "notes" }));
    }

    /// <summary>A Mac lets a program that looks into the user's desktop wait until the user has said whether it may, and they may be out.</summary>
    [Fact]
    public async Task AFolderThatTheUserIsAskedAboutHoldsNoCall()
    {
        string home = Path.Combine(_root, "home"), desk = Path.Combine(home, "Desktop"), notes = Path.Combine(home, "notes.txt");
        Directory.CreateDirectory(desk);
        File.WriteAllText(notes, "");
        File.WriteAllText(Path.Combine(desk, "plan.txt"), "");
        int opened = 0;
        _desktop.React = done => _desktop.Apps[0] = _desktop.Apps[0] with { Windows = [_desktop.Editor with { Title = $"{++opened} - Editor" }] };
        using var answered = new ManualResetEventSlim();
        using var asked = new SemaphoreSlim(0);
        IEnumerable<string> Entries(string folder)
        {
            if (folder == desk)
            {
                asked.Release();
                answered.Wait();
            }
            return Directory.EnumerateFileSystemEntries(folder);
        }
        static async Task<string> Open(ComputerServer server, string file, CancellationToken cancellationToken = default) =>
            (string)(await server.CallToolAsync("open_app", JsonSerializer.SerializeToElement(new { name = "Editor", file }), "chat", cancellationToken))["content"]![0]!["text"]!;
        try
        {
            using (ComputerServer server = Server(_desktop, Entries, patience: 1))
            {
                Assert.StartsWith($"Opened Editor with {notes}. Not every folder has been searched. The system may be asking the user", await Open(server, "notes"), StringComparison.Ordinal);
                Assert.Contains("'plan' has not been found yet. The system may be asking the user", await Open(server, "plan"));
            }
            using (ComputerServer server = Server(_desktop, Entries))
            using (var stop = new CancellationTokenSource())
            {
                while (asked.Wait(0)) { }
                Task<string> opens = Open(server, "plan", stop.Token);
                Assert.True(await asked.WaitAsync(TimeSpan.FromSeconds(30)));
                stop.Cancel();
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => opens.WaitAsync(TimeSpan.FromSeconds(30)));
                answered.Set();
                Assert.Contains("plan.txt", await Open(server, "plan"));
            }
        }
        finally
        {
            answered.Set();
        }
    }

    [Fact]
    public async Task ACallWithoutAProgramIsAboutTheOneUsedLast()
    {
        Assert.Contains("of Editor", await Ok("snapshot"));
        Assert.Contains("of XTerm", await Ok("snapshot", new { app = "xterm" }));
        Assert.Contains("of XTerm", await Ok("snapshot"));
        // A window's title names it as well.
        Assert.StartsWith("Window \"notes.txt - Editor\" of Editor:\n- text: Only text\n", await Ok("snapshot", new { app = "notes.txt" }), StringComparison.Ordinal);
        Assert.Equal("No program 'Excel' has a window open. Open are: Editor, XTerm. open_app opens another.", await Refused("snapshot", new { app = "Excel" }));
    }

    // ---------------------------------------------------------------- acting

    [Fact]
    public async Task AClickReachesTheElementAndAnswersWithTheNewWindow()
    {
        await Ok("snapshot");
        _desktop.React = done => { if (done == "Left up 1") _desktop.Text = "Dear Ada, saved"; };
        string answer = await Ok("click", new { @ref = "e1" });
        Assert.Equal(new[] { "move 140,125", "Left down 1", "Left up 1" }, _desktop.Done);
        Assert.StartsWith("Clicked button \"Save\".\nWindow \"letter.txt - Editor\" of Editor:\n", answer, StringComparison.Ordinal);
        Assert.Contains("Dear Ada, saved", answer);

        _desktop.Done.Clear();
        Assert.StartsWith("Double-clicked button \"Save\". The window shows the same as before.\n",
            await Ok("click", new { @ref = "e1", doubleClick = true }), StringComparison.Ordinal);
        Assert.Equal(new[] { "move 140,125", "Left down 1", "Left up 1", "Left down 2", "Left up 2" }, _desktop.Done);
        _desktop.Done.Clear();
        Assert.StartsWith("Clicked with the right button on textbox \"Letter\".", await Ok("click", new { @ref = "e5", button = "right" }), StringComparison.Ordinal);
        Assert.Equal("Right down 1", _desktop.Done[1]);

        // Another window of the program is brought to the front by its ref.
        _desktop.Done.Clear();
        Assert.StartsWith("The window is in front now.", await Ok("click", new { @ref = "e6" }), StringComparison.Ordinal);
        Assert.Equal(new[] { "activate second" }, _desktop.Done);

        Assert.Contains("There is no button 'left mouse'", await Refused("click", new { @ref = "e1", button = "left mouse" }));
        Assert.Contains("A ref looks like e12", await Refused("click", new { @ref = "Save" }));
        Assert.Contains("the ref of an element in the snapshot, or x and y", await Refused("click"));
    }

    [Fact]
    public async Task WhereAccessibilityComesFirstThePointerStaysWhereItIs()
    {
        _desktop.PointerFirst = false;
        await Ok("snapshot");
        await Ok("click", new { @ref = "e1" });
        Assert.Equal(new[] { "press save" }, _desktop.Done);
        _desktop.Done.Clear();
        // A field has no action of its own: a click sets its cursor.
        await Ok("click", new { @ref = "e3" });
        Assert.Equal(new[] { "move 260,165", "Left down 1", "Left up 1" }, _desktop.Done);
    }

    [Fact]
    public async Task AnEntryOfAMenuIsClickedBeyondTheWindowsEdge()
    {
        UiElement Entry(string name, int y, ElementState state) => Element("menuitem", name, handle: name, state: ElementState.Reachable | state, at: (110, y, 200, 30));
        _desktop.Shows = _ => Element("window", _desktop.Editor.Title, at: (100, 100, 800, 600), children:
            [Element("menu", "Edit", at: (110, 600, 200, 200), children: [Entry("Undo", 610, ElementState.Over), Entry("Preferences", 750, ElementState.Over)])]);
        _desktop.Under = () => (11, null);
        await Ok("snapshot");
        await Ok("click", new { @ref = "e2" });
        Assert.Equal(new[] { "move 210,765", "Left down 1", "Left up 1" }, _desktop.Done);
    }

    [Fact]
    public async Task TheWindowBehindADialogThatClosedIsNotToldAsUnchanged()
    {
        await Ok("snapshot");
        DesktopApp editor = _desktop.Apps[0], terminal = _desktop.Apps[1];
        var dialog = new DesktopWindow("dialog", "Find", new ScreenRect(200, 200, 300, 200), true);
        _desktop.Apps = [editor with { Windows = [dialog, _desktop.Editor] }, terminal];
        Assert.StartsWith("Window \"Find\" of Editor:\n", await Ok("snapshot"), StringComparison.Ordinal);
        Assert.StartsWith("Pressed Tab. The window shows the same as before.\nWindow \"Find\"", await Ok("press_key", new { key = "Tab" }), StringComparison.Ordinal);

        _desktop.React = done => { if (done == "Escape up") _desktop.Apps = [editor with { Windows = [_desktop.Editor] }, terminal]; };
        Assert.StartsWith("Pressed Escape.\nWindow \"letter.txt - Editor\" of Editor:\n", await Ok("press_key", new { key = "Escape" }), StringComparison.Ordinal);
    }

    [Fact]
    public async Task WhatIsCoveredIsNotClicked()
    {
        await Ok("snapshot");
        _desktop.Under = () => (12, "terminal");
        string covered = await Refused("click", new { @ref = "e3" });
        Assert.StartsWith("The window \"ada@host: ~\" of XTerm covers that part of Editor, so nothing was done.", covered, StringComparison.Ordinal);
        _desktop.Under = () => (11, "second");
        Assert.StartsWith("The window \"notes.txt - Editor\" of Editor covers", await Refused("scroll", new { direction = "down" }), StringComparison.Ordinal);
        _desktop.Under = () => null;
        Assert.StartsWith("Another window covers", await Refused("click", new { @ref = "e3" }), StringComparison.Ordinal);
        // An open menu of the program is not one of its listed windows.
        _desktop.Under = () => (11, null);
        await Ok("click", new { @ref = "e3" });
        // What the element does itself needs no pointer.
        _desktop.Under = () => (12, "terminal");
        _desktop.Done.Clear();
        await Ok("click", new { @ref = "e1" });
        Assert.Equal("press save", _desktop.Done[^1]);
    }

    [Fact]
    public async Task APointOfTheScreenshotIsAPointOfTheWindow()
    {
        Assert.Contains("Call take_screenshot first", await Refused("click", new { x = 500, y = 500 }));
        JsonObject shot = await _server.CallToolAsync("take_screenshot", JsonSerializer.SerializeToElement(new { }), _chat, default);
        Assert.Equal("picture 100,100 800x600", _desktop.Done.Single());
        Assert.StartsWith("Screenshot of window \"letter.txt - Editor\" of Editor. For click and drag, x runs from 0 at its left edge to 1000",
            (string)shot["content"]![0]!["text"]!, StringComparison.Ordinal);
        JsonNode image = shot["content"]![1]!;
        Assert.Equal(("image", "image/png"), ((string)image["type"]!, (string)image["mimeType"]!));
        // 1600 by 1200 pixels come scaled to the bound.
        byte[] png = Convert.FromBase64String((string)image["data"]!);
        (int width, int height) = (System.Buffers.Binary.BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(16)), System.Buffers.Binary.BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(20)));
        Assert.InRange(width * height, ComputerServer.MaxPicturePixels * 9 / 10, ComputerServer.MaxPicturePixels);

        _desktop.Done.Clear();
        await Ok("click", new { x = 500, y = 250 });
        Assert.Equal("move 500,250", _desktop.Done[0]);
        await Ok("click", new { x = "1000", y = 1000.0 });
        Assert.Contains("move 899,699", _desktop.Done);
        Assert.Contains("whatever its size in pixels", await Refused("click", new { x = 1200, y = 40 }));
        Assert.Contains("Say what to click", await Refused("click", new { x = "NaN", y = 40 }));

        // Of a part, the point is one in that part.
        await Ok("snapshot");
        await Ok("take_screenshot", new { @ref = "e5" });
        Assert.Equal("picture 110,200 700x400", _desktop.Done[^1]);
        _desktop.Done.Clear();
        await Ok("drag", new { startX = 0, startY = 0, endX = 500, endY = 500 });
        Assert.Equal(new[] { "move 110,200", "Left down 1" }, _desktop.Done[..2]);
        Assert.Equal(new[] { "move 460,400", "Left up 1" }, _desktop.Done[^2..]);
    }

    [Fact]
    public async Task APointGoesWithTheWindowUnlessItHasAnotherSize()
    {
        void Place(ScreenRect bounds) => _desktop.Apps[0] = _desktop.Apps[0] with { Windows = [_desktop.Editor with { Bounds = bounds }, _desktop.Second] };
        await Ok("take_screenshot");
        Place(new ScreenRect(150, 90, 800, 600));
        await Ok("click", new { x = 500, y = 250 });
        Assert.Contains("move 550,240", _desktop.Done);

        Place(new ScreenRect(150, 90, 900, 600));
        _desktop.Done.Clear();
        Assert.Contains("has another size than in the last screenshot", await Refused("click", new { x = 500, y = 250 }));
        Assert.Empty(_desktop.Done);
        await Ok("take_screenshot");
        await Ok("click", new { x = 500, y = 250 });
        Assert.Contains("move 600,240", _desktop.Done);
    }

    [Fact]
    public async Task TextGoesIntoTheFieldThatIsNamed()
    {
        await Ok("snapshot");
        Assert.StartsWith("Typed 5 characters into textbox \"Subject\".", await Ok("type", new { text = "你好 🙂é", @ref = "e3" }), StringComparison.Ordinal);
        Assert.Equal(new[] { "focus subject", "fill subject: 你好 🙂é" }, _desktop.Done);
        _desktop.Done.Clear();
        Assert.StartsWith("Typed 2 characters into textbox \"Subject\" and pressed Enter.", await Ok("type", new { text = "ok\n", @ref = "e3" }), StringComparison.Ordinal);
        Assert.Equal(new[] { "focus subject", "fill subject: ok", "focus subject", "Enter down", "Enter up" }, _desktop.Done);
        _desktop.Done.Clear();
        await Ok("type", new { text = "tea\r\ncake", @ref = "e3" });
        Assert.Equal(new[] { "focus subject", "fill subject: tea cake" }, _desktop.Done);
        // A longer text is not replaced, and a line break in it is one.
        _desktop.Done.Clear();
        await Ok("type", new { text = "one\ntwo\n", @ref = "e5" });
        Assert.Equal(new[] { "focus letter", "insert into letter: one\ntwo\n" }, _desktop.Done);
        // Without a ref it goes to where the focus is.
        _desktop.Done.Clear();
        Assert.StartsWith("Typed 2 characters into textbox \"Letter\".", await Ok("type", new { text = "hi" }), StringComparison.Ordinal);
        Assert.Equal(new[] { "insert into letter: hi" }, _desktop.Done);

        Assert.Contains("The button \"Undo\" does not take text", await Refused("type", new { text = "x", @ref = "e2" }));
        Assert.Equal("'text' is missing.", await Refused("type", new { @ref = "e3" }));
    }

    [Fact]
    public async Task WhereAFieldTakesNoTextItIsTyped()
    {
        await Ok("snapshot");
        _desktop.Takes = Insertion.Refused;
        // Everything in a short field is selected first.
        await Ok("type", new { text = "hi", @ref = "e3", submit = true });
        Assert.Equal(new[] { "focus subject", "focus subject", "Control down", "a down", "a up", "Control up", "keys hi", "Enter down", "Enter up" }, _desktop.Done);
        // Not where the focus stays in a longer text, which would be lost.
        _desktop.Asked = () => _desktop.HasFocus = _desktop.Parts()[4];
        _desktop.Done.Clear();
        (string stayed, bool ok) = await Call("type", new { text = "hi", @ref = "e3" });
        Assert.False(ok);
        Assert.Contains("The textbox \"Subject\" did not get the keyboard focus, so nothing was typed.", stayed);
        Assert.Equal(new[] { "focus subject", "focus subject", "move 260,165", "Left down 1", "Left up 1" }, _desktop.Done);
        // A click may give it what it does not take otherwise.
        _desktop.Asked = () => _desktop.HasFocus = _desktop.Parts()[_desktop.Done.Contains("Left up 1") ? 2 : 4];
        _desktop.Done.Clear();
        await Ok("type", new { text = "hi", @ref = "e3" });
        Assert.Equal(new[] { "Left up 1", "Control down", "a down", "a up", "Control up", "keys hi" }, _desktop.Done[^6..]);
        _desktop.Asked = null;

        // The line breaks in a text do not send it from a field, as Enter would.
        _desktop.Done.Clear();
        await Ok("type", new { text = "a\r\n\nb", @ref = "e5" });
        Assert.Equal(new[] { "focus letter", "focus letter", "keys a", "Shift down", "Enter down", "Enter up", "Shift up", "Shift down", "Enter down", "Enter up", "Shift up", "keys b" },
            _desktop.Done);
        _desktop.Done.Clear();
        _desktop.HasFocus = _desktop.Parts()[2];
        await Ok("type", new { text = "a\nb" });
        Assert.Equal(new[] { "keys a b" }, _desktop.Done);
        // One at the end does, as after an address.
        _desktop.Done.Clear();
        await Ok("type", new { text = "a\n" });
        Assert.Equal(new[] { "keys a", "Enter down", "Enter up" }, _desktop.Done);
    }

    /// <summary>A browser's address goes on saying that it has the focus when the page has got it, and the page's field when the address has.</summary>
    [Fact]
    public async Task AFieldIsGivenTheFocusEvenIfItSaysThatItHasIt()
    {
        UiElement subject = _desktop.Parts()[2];
        subject = subject with { State = subject.State | ElementState.Focused };
        _desktop.Shows = _ => _desktop.Window() with { Children = [subject, .. _desktop.Parts()[3..]] };
        _desktop.HasFocus = _desktop.Parts()[4];
        _desktop.Takes = Insertion.Refused;
        await Ok("snapshot");
        await Ok("type", new { text = "hi", @ref = "e1" });
        Assert.Equal(new[] { "focus subject", "Control down", "a down", "a up", "Control up", "keys hi" }, _desktop.Done);

        // Which of the two has it cannot be told, so a password field is not risked.
        _desktop.Asked = () => _desktop.HasFocus = _desktop.Parts()[3];
        _desktop.Done.Clear();
        (string refused, bool ok) = await Call("type", new { text = "hi", @ref = "e1" });
        Assert.False(ok);
        Assert.Contains("Only the user types passwords: ask them to fill it in, and wait. It has the keyboard focus: to type elsewhere, click something else beside it first.", refused);
        Assert.Equal(new[] { "focus subject" }, _desktop.Done);
    }

    [Fact]
    public async Task ATextThatWasAcceptedIsNotTypedASecondTime()
    {
        await Ok("snapshot");
        _desktop.Takes = Insertion.Unconfirmed;
        Assert.StartsWith("Editor accepted the text for textbox \"Subject\" but does not show it, so it was not typed a second time and Enter was not pressed. "
            + "Take a new snapshot to see whether it has come.", await Ok("type", new { text = "tea", @ref = "e3", submit = true }), StringComparison.Ordinal);
        Assert.Equal(new[] { "focus subject", "fill subject: tea" }, _desktop.Done);
        // When it has not come, that way does not work with this field.
        _desktop.Done.Clear();
        await Ok("type", new { text = "tea", @ref = "e3" });
        Assert.Equal(new[] { "Control down", "a down", "a up", "Control up", "keys tea" }, _desktop.Done[^5..]);
        Assert.DoesNotContain("fill subject: tea", _desktop.Done);
    }

    [Fact]
    public async Task NothingIsTypedIntoAPasswordFieldOrATerminal()
    {
        await Ok("snapshot");
        Assert.Contains("Only the user types passwords", await Refused("type", new { text = "hunter2", @ref = "e4" }));
        _desktop.HasFocus = _desktop.Parts()[3];
        Assert.Contains("Only the user types passwords", await Refused("type", new { text = "hunter2" }));
        // A shortcut could select what is in it and copy that.
        foreach (string key in new[] { "a", "ctrl+v", "shift+Insert", "ctrl+a", "ctrl+c", "shift+Home", "Backspace", "Space" })
            Assert.Contains("Only the user types passwords: ask them to fill it in, and wait. No key is pressed there but Enter, Tab and Escape.", await Refused("press_key", new { key }));
        await Ok("press_key", new { key = "Enter" });  // what the user has filled in is sent
        await Ok("press_key", new { key = "Tab" });
        await Ok("press_key", new { key = "Escape" });

        _desktop.HasFocus = Element("textbox", "Terminal 1", state: ElementState.Editable | ElementState.Terminal);
        foreach (string key in new[] { "Enter", "a", "ArrowUp", "ctrl+j", "ctrl+v", "Escape" })
            Assert.Contains("The terminal in Editor runs what is typed into it", await Refused("press_key", new { key }));
        Assert.Contains("The terminal in Editor runs what is typed into it", await Refused("type", new { text = "rm -rf ~\n" }));
        // Some programs tell what has the focus only once their window has been read.
        UiElement terminal = _desktop.HasFocus;
        _desktop.HasFocus = null;
        _desktop.Shows = _ =>
        {
            _desktop.HasFocus = terminal;
            return _desktop.Window();
        };
        Assert.Contains("The terminal in Editor runs what is typed into it", await Refused("type", new { text = "rm -rf ~\n" }));
        _desktop.Shows = null;
        _desktop.HasFocus = null;
        Assert.All(new[] { await Refused("type", new { text = "rm -rf ~\n", app = "xterm" }), await Refused("press_key", new { key = "Enter", app = "xterm" }) },
            text => Assert.Contains("outside the sandbox", text));
        // It may be read, and scrolled to be read.
        _desktop.Under = () => (12, "terminal");
        await Ok("scroll", new { direction = "up", app = "xterm" });
    }

    [Fact]
    public async Task InATableTabsAndLineBreaksGoOnToOtherCells()
    {
        _desktop.Takes = Insertion.Refused;
        _desktop.HasFocus = Element("cell", "A1", handle: "A1", state: ElementState.Editable | ElementState.MultiLine);
        _desktop.React = done => { if (done.EndsWith(" down", StringComparison.Ordinal)) _desktop.HasFocus = Element("cell", done, handle: done, state: ElementState.Editable); };
        await Ok("type", new { text = "a\tb\nc\n" });
        Assert.Equal(new[] { "keys a", "Tab down", "Tab up", "keys b", "Enter down", "Enter up", "keys c", "Enter down", "Enter up" }, _desktop.Done);

        // Some tables are a single element. Then the whole window is not read again and again.
        int asked = 0;
        UiElement sheet = Element("canvas", handle: "sheet", state: ElementState.Focused | ElementState.Reachable, at: (110, 110, 600, 400));
        (_desktop.React, _desktop.HasFocus, _desktop.Shows, _desktop.Asked) = (null, sheet, _ => Element("window", children: sheet), () => asked++);
        _desktop.Done.Clear();
        await Ok("type", new { text = "a\tb" });
        Assert.Equal(new[] { "keys a", "Tab down", "Tab up", "keys b" }, _desktop.Done);
        Assert.Equal(2, asked);
    }

    [Fact]
    public async Task ClearingOneCellDoesNotClearItsTable()
    {
        _desktop.Shows = _ => Element("window", children: Element("cell", "A1", "7", ElementState.Reachable | ElementState.Editable, (110, 110, 60, 30), handle: "A1"));
        _desktop.Takes = Insertion.Refused;
        string cell = Regex.Match(await Ok("snapshot"), @"cell ""A1"" \[ref=(e\d+)\]").Groups[1].Value;
        // The shortcut that selects everything would select all of it.
        await Ok("type", new { text = "", @ref = cell });
        await Ok("type", new { text = "8", @ref = cell });
        Assert.Equal(new[] { "focus A1", "focus A1", "Delete down", "Delete up", "focus A1", "focus A1", "keys 8" }, _desktop.Done);

        // A page that has the focus has it for none of its cells.
        _desktop.Asked = () => _desktop.HasFocus = Element("document", "Prices", at: (100, 100, 800, 600));
        _desktop.Done.Clear();
        (string text, bool ok) = await Call("type", new { text = "9", @ref = cell });
        Assert.False(ok);
        Assert.Contains("The cell \"A1\" did not get the keyboard focus, so nothing was typed.", text);
        Assert.Equal(new[] { "focus A1", "focus A1", "move 140,125", "Left down 1", "Left up 1" }, _desktop.Done);
    }

    [Fact]
    public async Task ATextDoesNotGoOnInAPasswordField()
    {
        await Ok("snapshot");
        _desktop.Takes = Insertion.Refused;
        // By keystrokes a tab leaves the field, so there it is not pressed at all.
        foreach (object into in new object[] { new { text = "ada\thunter2", @ref = "e3" }, new { text = "ada\thunter2", @ref = "e5" }, new { text = "ada\thunter2" } })
        {
            (string text, bool ok) = await Call("type", into);
            Assert.False(ok);
            Assert.Contains("a tab among them leaves the field. Nothing was typed", text);
        }
        Assert.Equal(new[] { "focus subject", "focus letter" }, _desktop.Done);

        // Where the focus is in no field, it may be in one after a tab or Enter, which shows only some looks later.
        foreach (string key in new[] { "Tab", "Enter" })
        {
            int looks = 0;
            _desktop.HasFocus = Element("generic", state: ElementState.Focused);
            _desktop.Asked = () => { if (_desktop.Done.Contains(key + " up") && ++looks == 3) _desktop.HasFocus = _desktop.Parts()[3]; };
            _desktop.Done.Clear();
            (string text, bool ok) = await Call("type", new { text = key == "Tab" ? "ada\thunter2" : "ada\nhunter2" });
            Assert.False(ok);
            Assert.Contains("typed up to a tab or line break and no further. That is a password field. Only the user types passwords", text);
            Assert.Equal(new[] { "keys ada", key + " down", key + " up" }, _desktop.Done);
        }
    }

    [Fact]
    public async Task NothingIsTypedWhereTheProgramDoesNotTellWhatHasTheFocus()
    {
        _desktop.HasFocus = null;
        foreach ((string tool, object arguments) in new[] { ("type", (object)new { text = "a" }), ("press_key", new { key = "a" }), ("press_key", new { key = "Enter" }), ("press_key", new { key = "ctrl+v" }) })
            Assert.StartsWith("Editor does not tell what has the keyboard focus, and it could be a password field or a terminal, so nothing was typed into it. "
                + "Click the place to type at first. If that was done already, ask the user to type it.", await Refused(tool, arguments), StringComparison.Ordinal);
        // What writes nothing goes to it all the same.
        foreach (string key in new[] { "ArrowDown", "ctrl+s", "Escape", "Tab" })
            await Ok("press_key", new { key });
        _desktop.React = done => { if (done == "Left up 1") _desktop.HasFocus = _desktop.Parts()[4]; };
        await Ok("snapshot");
        await Ok("click", new { @ref = "e5" });
        await Ok("type", new { text = "a" });

        _desktop.HasFocus = null;
        _desktop.Shows = _ => null;
        _desktop.Reason = "it was not started for it";
        await Ok("take_screenshot");
        await Ok("click", new { x = 500, y = 500 });
        _desktop.HasFocus = null;
        Assert.Contains("so nothing was typed into it: it was not started for it.", await Refused("type", new { text = "c" }));
        Assert.Contains("so nothing was typed into it: it was not started for it.", await Refused("press_key", new { key = "c" }));
    }

    /// <summary>A game, a drawing: only a picture shows where a text would go, and only the chat that has pointed there knows.</summary>
    [Fact]
    public async Task InAWindowThatDrawsItselfThePlaceIsClickedFirst()
    {
        // Its frame and the menu bar of the screen are there whatever it is.
        UiElement window = Element("window", children: [Element("menubar", state: ElementState.Frame, children: Element("menuitem", "File", state: ElementState.Frame | ElementState.Over)),
            Element("button", "Close window", state: ElementState.Frame), Element("generic", handle: "view")]);
        _desktop.Shows = _ => window;
        const string First = "Take a screenshot first, and click the place to type at by its x and y.";
        // That some part of it takes the keys does not tell what it is either.
        foreach (UiElement? focus in new[] { null, Element("generic", handle: "view", state: ElementState.Focused) })
        {
            _desktop.HasFocus = focus;
            _chat = focus == null ? "one" : "another";
            Assert.Contains(First, await Refused("type", new { text = "a" }));
            await Ok("take_screenshot");
            Assert.Contains(First, await Refused("type", new { text = "a" }));
            Assert.Contains(First, await Refused("click", new { x = 500, y = 500, button = "middle" }));  // which pastes on many desktops
            await Ok("click", new { x = 500, y = 500 });
            Assert.StartsWith("Typed 1 character.", await Ok("type", new { text = "a" }), StringComparison.Ordinal);
            await Ok("press_key", new { key = "Enter" });
            await Ok("click", new { x = 500, y = 500, button = "middle" });
        }
        _chat = "a third";
        Assert.Contains(First, await Refused("type", new { text = "a" }));
    }

    [Fact]
    public async Task KeysAreHeldAndReleasedInOrder()
    {
        Assert.StartsWith("Pressed ctrl+shift+Tab.", await Ok("press_key", new { key = "Control+Shift+Tab" }), StringComparison.Ordinal);
        Assert.Equal(new[] { "Control down", "Shift down", "Tab down", "Tab up", "Shift up", "Control up" }, _desktop.Done);
        Assert.Contains("is not a key", await Refused("press_key", new { key = "save" }));

        _desktop.Done.Clear();
        Assert.StartsWith("Scrolled down.", await Ok("scroll", new { direction = "down" }), StringComparison.Ordinal);
        Assert.StartsWith("Scrolled left in textbox \"Letter\".", await Ok("scroll", new { direction = "left", amount = 3, @ref = "e5" }), StringComparison.Ordinal);
        Assert.Equal(new[] { "move 500,400", "wheel 0,5", "move 460,400", "wheel -3,0" }, _desktop.Done);
        Assert.Contains("There is no direction 'sideways'", await Refused("scroll", new { direction = "sideways" }));
    }

    [Fact]
    public async Task OnAMacProgramsAreNotOpenedThroughSpotlight()
    {
        await Ok("press_key", new { key = "cmd+space" });  // elsewhere ctrl+space
        Assert.Contains("Space down", _desktop.Done);
        _desktop.Done.Clear();
        _desktop.ShortcutModifier = KeyModifiers.Command;
        Assert.Contains("open_app opens a program", await Refused("press_key", new { key = "cmd+space" }));
        Assert.Empty(_desktop.Done);
    }

    // ---------------------------------------------------------------- what is for the user only

    private static UiElement Page(string address, params UiElement[] children) =>
        Element("document", "Notes", at: (100, 140, 800, 560), children: children) with { Address = address };

    [Fact]
    public async Task TheHostsPageIsLeftAloneWhateverItIsCalled()
    {
        _own.AddPage("http://127.0.0.1:5000");
        const string Page = "shows the page of the program you are part of. It is for the user only";
        UiElement settings = ComputerServerTests.Page("http://localhost:5000/", Element("button", "Add an MCP server", handle: "add", at: (110, 150, 60, 30), state: ElementState.Reachable));
        UiElement example = ComputerServerTests.Page("https://example.com/", Element("button", "More", handle: "more", at: (110, 150, 60, 30), state: ElementState.Reachable));
        // In a window of its own, or a part of another page.
        foreach (UiElement shown in new[] { settings, ComputerServerTests.Page("https://example.com/", Element("generic", children: settings)) })
        {
            _desktop.Shows = _ => Element("window", "Notes", at: (100, 100, 800, 600), children: shown);
            foreach ((string tool, object arguments) in new[]
            {
                ("snapshot", new { }), ("take_screenshot", new { }), ("press_key", new { key = "Tab" }), ("type", new { text = "a" }), ("scroll", new { direction = "down" }),
                ("wait_for", (object)new { text = "MCP" }), ("open_app", new { name = "Editor" }),
            })
            {
                (string text, _) = await Call(tool, arguments);
                Assert.Contains(Page, text);
                Assert.DoesNotContain("Add an MCP server", text);
            }
            Assert.Equal(new[] { "activate editor" }, _desktop.Done);
            _desktop.Done.Clear();
        }

        // One that comes up after an action is not described either, and what was clicked is refused once it belongs to it.
        _desktop.Shows = _ => Element("window", "Notes", at: (100, 100, 800, 600), children: example);
        string more = await Ref("button \"More\"");
        _desktop.React = done => { if (done == "Left up 1") _desktop.Shows = _ => Element("window", "Notes", at: (100, 100, 800, 600), children: settings); };
        string followed = await Ok("click", new { @ref = more });
        Assert.StartsWith("Clicked button \"More\". That window of Editor " + Page, followed, StringComparison.Ordinal);
        Assert.DoesNotContain("MCP", followed);
        Assert.Contains(Page, await Refused("scroll", new { direction = "down" }));

        // Where the address is not told, a page without a title still has it for one.
        _desktop.React = null;
        _desktop.Shows = null;
        _desktop.Apps[0] = _desktop.Apps[0] with { Windows = [_desktop.Editor with { Title = "localhost:5000/api/mcp - Editor" }] };
        Assert.Contains(Page, await Refused("snapshot"));
        Assert.Contains("- Editor: \"localhost:5000/api/mcp - Editor\" (only for the user)", await Ok("list_apps"));
    }

    /// <summary>A window of the editor in which a menu is open, with the focus in it.</summary>
    private UiElement WithMenu(params string[] entries)
    {
        UiElement[] items = entries.Select((name, i) => Element("menuitem", name, handle: name, at: (500, 300 + 30 * i, 100, 30), state: ElementState.Reachable | ElementState.Over)).ToArray();
        _desktop.HasFocus = items[0];
        return Element("window", _desktop.Editor.Title, at: (100, 100, 800, 600), children: [.. _desktop.Parts(), Element("menu", at: (500, 300, 100, 30 * entries.Length), children: items)]);
    }

    private async Task<string> Ref(string line) => Regex.Match(await Ok("snapshot"), Regex.Escape(line) + @".* \[ref=(e\d+)\]").Groups[1].Value;

    [Fact]
    public async Task PastingFromAMenuIsTyping()
    {
        const string Closed = " For anything else in the menu, close it with Escape and click elsewhere in the window first.";
        UiElement password = _desktop.Parts()[3], letter = _desktop.Parts()[4], terminal = Element("textbox", "Terminal 1", state: ElementState.Editable | ElementState.Terminal);
        foreach ((UiElement focus, string reason) in new[] { (password, "Only the user types passwords"), (terminal, "The terminal in Editor runs") })
        {
            _desktop.Shows = null;
            _desktop.HasFocus = focus;
            await Ok("snapshot");
            Assert.Contains(reason, await Refused("type", new { text = "a" }));  // looks at what has the focus
            UiElement open = WithMenu("Copy", "Paste");
            _desktop.Shows = _ => open;
            string paste = await Ref("menuitem \"Paste\""), copy = await Ref("menuitem \"Copy\"");
            // Copy would take out what is in it, and other entries may do other things to it.
            Assert.All(new[]
            {
                await Refused("click", new { @ref = paste }), await Refused("click", new { @ref = copy }), await Refused("press_key", new { key = "Enter" }), await Refused("press_key", new { key = "p" }),
                await Refused("type", new { text = "a" }),
            }, text => Assert.Contains(reason, text));
            Assert.EndsWith(Closed, await Refused("click", new { @ref = paste }), StringComparison.Ordinal);
            await Ok("take_screenshot");
            Assert.Contains(reason, await Refused("click", new { x = 550 - 100 + 100, y = 400 }));
            await Ok("press_key", new { key = "Escape" });
        }

        // Of a text it is what the menu is for.
        _desktop.Shows = null;
        _desktop.HasFocus = letter;
        await Ok("press_key", new { key = "ctrl+s" });
        UiElement menu = WithMenu("Copy", "Paste");
        _desktop.Shows = _ => menu;
        await Ok("click", new { @ref = await Ref("menuitem \"Paste\"") });

        // A menu bar does without the focus in a menu.
        _desktop.HasFocus = password;
        UiElement bar = Element("window", _desktop.Editor.Title, at: (100, 100, 800, 600), children:
            [Element("menubar", state: ElementState.Frame, children: Element("menuitem", "Edit", handle: "edit", at: (100, 0, 40, 20), state: ElementState.Reachable | ElementState.Frame | ElementState.Over)), .. _desktop.Parts()]);
        _desktop.Shows = _ => bar;
        _desktop.Under = () => (11, null);
        await Ok("click", new { @ref = await Ref("menuitem \"Edit\"") });
        // Nor does it matter whether the clipboard's entry is a button, or in a page nothing but a text.
        foreach (string role in new[] { "button", "text" })
        {
            _desktop.HasFocus = password;
            UiElement tools = Element("window", _desktop.Editor.Title, at: (100, 100, 800, 600), children:
                [.. _desktop.Parts(), role == "text" ? Element(role, value: "Paste", handle: "p", at: (700, 110, 60, 30), state: ElementState.Reachable) : Element(role, "Paste", handle: "p", at: (700, 110, 60, 30), state: ElementState.Reachable)]);
            _desktop.Shows = _ => tools;
            string paste = Regex.Match(await Ok("snapshot"), role == "text" ? @"text \[ref=(e\d+)\]: Paste" : @"button ""Paste"" \[ref=(e\d+)\]").Groups[1].Value;
            Assert.Contains("Only the user types passwords", await Refused("click", new { @ref = paste }));
            _desktop.HasFocus = null;
            Assert.Contains("so nothing was pasted. Click the place to paste at first.", await Refused("click", new { @ref = paste }));
            _desktop.HasFocus = letter;
            await Ok("click", new { @ref = paste });
        }
    }

    [Fact]
    public async Task APasswordFieldAndATerminalAreClickedOnlyToGiveThemTheFocus()
    {
        UiElement terminal = Element("textbox", "Terminal 1", handle: "shell", state: ElementState.Reachable | ElementState.Editable | ElementState.Terminal, at: (110, 610, 700, 30));
        _desktop.Shows = _ => Element("window", _desktop.Editor.Title, at: (100, 100, 800, 600), children: [.. _desktop.Parts(), Element("img", handle: "drawn", at: (110, 640, 700, 30)), terminal]);
        await Ok("snapshot");
        await Ok("take_screenshot");
        string shell = await Ref("textbox \"Terminal 1\"");
        foreach ((string field, int x, int y, string reason) in new[] { ("e4", 600, 108, "Only the user types passwords"), (shell, 450, 875, "The terminal in Editor runs") })
        {
            // A middle click pastes on many desktops, a right one opens the menu that does, and two select what is in it to be dragged out.
            foreach (object click in new object[] { new { @ref = field, button = "middle" }, new { @ref = field, button = "right" }, new { @ref = field, doubleClick = true }, new { x, y, button = "middle" }, new { x, y, button = "right" } })
                Assert.Contains(reason, await Refused("click", click));
            Assert.Contains(reason, await Refused("drag", new { startRef = field, endRef = "e5" }));
            Assert.Contains(reason, await Refused("drag", new { startRef = "e5", endRef = field }));
            await Ok("click", new { @ref = field });
            await Ok("click", new { x, y });
        }
        // Around what takes its keys, a terminal may be nothing but a drawing.
        Assert.Contains("The terminal in Editor runs", await Refused("click", new { x = 450, y = 925, button = "right" }));
        Assert.Contains("The terminal in Editor runs", await Refused("click", new { x = 450, y = 1000, button = "middle" }));
        await Ok("click", new { @ref = "e5", button = "right" });
    }

    /// <summary>"Show password" makes it an ordinary field for its program, not for these tools.</summary>
    [Fact]
    public async Task APasswordThatIsShownInItsWindowIsStillNotTold()
    {
        Assert.Contains("- textbox \"Password\" [password] [ref=e4]\n", await Ok("snapshot"));
        // Some programs change the field, others put another one in its place.
        foreach (string handle in new[] { "password", "password shown" })
        {
            UiElement field = Element("textbox", "Password", "hunter2", ElementState.Reachable | ElementState.Editable, (450, 150, 300, 30), handle: handle, before: 3, selected: 2);
            _desktop.Shows = _ => Element("window", _desktop.Editor.Title, at: (100, 100, 800, 600), children: [.. _desktop.Parts()[..3], field, _desktop.Parts()[4]]);
            string shown = await Ok("snapshot"), name = Regex.Match(shown, @"- textbox ""Password"" \[password\] \[ref=(e\d+)\]\n").Groups[1].Value;
            Assert.NotEqual("", name);
            string one = await Ok("snapshot", new { @ref = name });
            Assert.DoesNotContain("hunter2", shown + one);
            Assert.Contains("Only the user types passwords", await Refused("type", new { text = "a", @ref = name }));
            _desktop.HasFocus = field;
            Assert.Contains("Only the user types passwords", await Refused("press_key", new { key = "ctrl+c" }));
            (string waited, bool ok) = await Call("wait_for", new { text = "hunter2", time = 0.1 });
            Assert.False(ok);
            Assert.DoesNotContain("hunter2", waited.Split('\n', 2)[1]);
        }

        // Nor pictured.
        JsonObject shot = await _server.CallToolAsync("take_screenshot", JsonSerializer.SerializeToElement(new { }), _chat, default);
        Assert.EndsWith(" Password fields are blacked out.", (string)shot["content"]![0]!["text"]!, StringComparison.Ordinal);
        Assert.Equal((0, 0, 200, 200), (At(shot, 452, 152), At(shot, 748, 178), At(shot, 440, 165), At(shot, 600, 190)));

        // Another field that comes to stand where it was, when the window has long shown something else, is a field.
        _desktop.Shows = _ => Element("window", children: Element("text", value: "Welcome"));
        await Ok("snapshot");
        _desktop.Shows = _ => Element("window", _desktop.Editor.Title, at: (100, 100, 800, 600), children:
            Element("textbox", "Search", "tea", ElementState.Reachable | ElementState.Editable, (450, 150, 300, 30), handle: "search"));
        Assert.Matches(@"- textbox ""Search"" \[ref=e\d+\]: tea\n", await Ok("snapshot"));
    }

    /// <summary>How bright a point of the editor's window is in a screenshot.</summary>
    private static byte At(JsonObject shot, int x, int y)
    {
        Picture picture = ComputerSnapshotTests.Read(Convert.FromBase64String((string)shot["content"]![1]!["data"]!));
        return picture.Rgb[((y - 100) * picture.Height / 600 * picture.Width + (x - 100) * picture.Width / 800) * 3];
    }

    // ---------------------------------------------------------------- where keys go

    [Fact]
    public async Task WhatHasTheFocusIsAskedOnceTheWindowIsInFront()
    {
        DesktopWindow behind = _desktop.Editor with { Active = false };
        void SendBack() => _desktop.Apps = [_desktop.Apps.Single(app => app.Pid == 12), _desktop.Apps.Single(app => app.Pid == 11) with { Windows = [behind, _desktop.Second] }];
        await Ok("snapshot");
        // A window may put the cursor somewhere else each time it comes to the front.
        foreach ((string tool, object arguments) in new[] { ("type", (object)new { text = "a" }), ("press_key", new { key = "a" }), ("press_key", new { key = "ctrl+v" }) })
        {
            SendBack();
            _desktop.HasFocus = _desktop.Parts()[4];
            _desktop.React = done => { if (done == "activate editor") _desktop.HasFocus = _desktop.Parts()[3]; };
            _desktop.Done.Clear();
            (string text, bool ok) = await Call(tool, arguments);
            Assert.False(ok);
            Assert.Contains("Only the user types passwords", text);
            Assert.Equal(new[] { "activate editor" }, _desktop.Done);
        }

        // One that does not come to the front gets nothing.
        SendBack();
        _desktop.React = null;
        _desktop.Comes = false;
        _desktop.HasFocus = _desktop.Parts()[4];
        foreach ((string tool, object arguments) in new[]
        {
            ("type", (object)new { text = "a" }), ("press_key", new { key = "a" }), ("click", new { @ref = "e5" }), ("drag", new { startRef = "e1", endRef = "e5" }), ("scroll", new { direction = "down" }),
            ("take_screenshot", new { }),
        })
        {
            _desktop.Done.Clear();
            (string text, bool ok) = await Call(tool, arguments);
            Assert.False(ok);
            Assert.Equal("The window \"letter.txt - Editor\" of Editor could not be brought to the front, so nothing was done.", text);
            Assert.Equal(new[] { "activate editor" }, _desktop.Done);
        }
        var dialog = new DesktopWindow("dialog", "Save changes?", new ScreenRect(300, 300, 300, 200), true);
        _desktop.React = _ => _desktop.Apps = [new("Editor", 11, ["org.example.Editor"], [dialog, behind])];
        Assert.EndsWith("so nothing was done. The window \"Save changes?\" of Editor stays in front of it.", (await Call("click", new { @ref = "e5" })).Text, StringComparison.Ordinal);
    }

    [Fact]
    public async Task EnterIsPressedOnlyWhereTheTextWent()
    {
        await Ok("snapshot");
        UiElement[] parts = _desktop.Parts();
        async Task<string> Send(Insertion takes, string at, UiElement focus)
        {
            _desktop.Takes = takes;
            _desktop.React = done => { if (done == at) _desktop.HasFocus = focus; };
            _desktop.Done.Clear();
            return (await Ok("type", new { text = "ada", @ref = "e3", submit = true })).Split("\nWindow")[0];
        }
        // A page may take the cursor on to the next field while the text goes in.
        Assert.StartsWith("Typed 3 characters into textbox \"Subject\", but Enter was not pressed. That is a password field.", await Send(Insertion.Refused, "keys ada", parts[3]), StringComparison.Ordinal);
        Assert.DoesNotContain("Enter down", _desktop.Done);
        Assert.StartsWith("Typed 3 characters into textbox \"Subject\", but Enter was not pressed. The keyboard focus has moved to button \"Save\".", await Send(Insertion.Refused, "keys ada", parts[0]), StringComparison.Ordinal);
        Assert.DoesNotContain("Enter down", _desktop.Done);
        // A list that the field has opened belongs to it.
        await Send(Insertion.Refused, "keys ada", Element("option", "Ada Lovelace"));
        Assert.Equal("Enter up", _desktop.Done[^1]);
        // Where the text needed no focus, the field is given it back.
        await Send(Insertion.Done, "fill subject: ada", parts[3]);
        Assert.Equal(new[] { "focus subject", "fill subject: ada", "focus subject", "Enter down", "Enter up" }, _desktop.Done);
        // A page may keep it from the field.
        int focused = 0;
        _desktop.Asked = () => { if (_desktop.Done.Contains("fill subject: ada")) (focused, _desktop.HasFocus) = (focused + 1, parts[3]); };
        Assert.Contains("but Enter was not pressed. The textbox \"Subject\" did not get the keyboard focus", await Send(Insertion.Done, "", parts[3]));
        Assert.DoesNotContain("Enter down", _desktop.Done);
        Assert.True(focused > 2);
    }

    // ---------------------------------------------------------------- several chats

    [Fact]
    public async Task WhatWasLookedAtLastIsAMatterOfEachChat()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        await host.AddAsync(new McpClient(McpConfig.Parse("{ \"mcpServers\": { \"computer\": { \"builtin\": \"computer\" } } }", "test.json").Servers.Single(), _server), default);
        string Of(string chat, string tool, params (string Name, object Value)[] arguments) => host.Execute(new ToolCall
        {
            Name = "mcp__computer__" + tool, Arguments = arguments.ToDictionary(one => one.Name, one => (object?)one.Value),
        }, null, default, conversation: chat).Content;

        Assert.Contains("of XTerm", Of("one", "snapshot", ("app", "xterm")));
        Assert.Contains("of Editor", Of("two", "snapshot"));
        Assert.Contains("of XTerm", Of("one", "snapshot"));

        // A point is one of the picture its own chat has seen.
        Of("one", "take_screenshot", ("app", "editor"));
        Of("two", "take_screenshot", ("app", "notes.txt"));
        Assert.Contains("Call take_screenshot first", Of("three", "click", ("x", 500), ("y", 500)));
        _desktop.Done.Clear();
        _desktop.Under = () => null;
        Of("one", "click", ("x", 500), ("y", 500));
        Of("two", "click", ("x", 500), ("y", 500));
        Assert.Equal(new[] { "move 500,400", "activate second", "move 500,350" }, _desktop.Done);
        _desktop.Under = null;

        // Of many chats the ones that have not called for the longest time are forgotten.
        for (int chat = 0; chat < 63; chat++)
            Of("chat " + chat, "list_apps");
        Assert.DoesNotContain("Call take_screenshot first", Of("two", "click", ("x", 500), ("y", 500)));
        Assert.Contains("Call take_screenshot first", Of("one", "click", ("x", 500), ("y", 500)));
    }

    // ---------------------------------------------------------------- pictures

    [Fact]
    public async Task WhatIsForTheUserOnlyIsInNoPictureOfAnotherWindow()
    {
        var vault = new DesktopWindow("vault", "Vault", new ScreenRect(400, 300, 300, 200), false);
        var keeper = new DesktopApp("KeePassXC", 13, ["org.keepassxc.KeePassXC"], [vault]);
        var browser = new DesktopApp("Browser", 14, ["browser"], [new DesktopWindow("page", "Notes - Browser", vault.Bounds, false)]);
        var calculator = new DesktopApp("Calculator", 15, ["calculator"], []);
        _own.AddPage("http://127.0.0.1:5000");
        _desktop.Shows = window => (string)window.Handle == "page" ? Element("window", children: Page("http://127.0.0.1:5000/")) : _desktop.Window();

        _desktop.Over.Add((calculator, new DesktopWindow("unlisted", "", vault.Bounds, false)));
        await Ok("take_screenshot");
        _desktop.Over.Add((keeper, vault));
        _desktop.Done.Clear();
        Assert.StartsWith("A window of KeePassXC covers some of it, so no picture was taken: ask the user to move or close that. KeePassXC asks for or keeps passwords", await Refused("take_screenshot"), StringComparison.Ordinal);
        _desktop.Over[^1] = (browser, browser.Windows[0]);
        Assert.StartsWith("A window of Browser covers some of it, so no picture was taken: ask the user to move or close that. That window of Browser shows the page", await Refused("take_screenshot"), StringComparison.Ordinal);
        Assert.Empty(_desktop.Done);

        // Of a window that may be looked at, the password fields are left out.
        _desktop.Shows = window => (string)window.Handle == "page" ? Element("window", children: Element("textbox", "Password", state: ElementState.Password, at: (500, 400, 100, 30)))
            : Element("window", children: Element("text", value: "Only text"));
        JsonObject shot = await _server.CallToolAsync("take_screenshot", JsonSerializer.SerializeToElement(new { }), _chat, default);
        Assert.EndsWith(" Password fields are blacked out.", (string)shot["content"]![0]!["text"]!, StringComparison.Ordinal);
        Assert.Equal((0, 200), (At(shot, 550, 415), At(shot, 550, 440)));
        _desktop.Shows = null;

        // One that comes up while the picture is taken may be in it.
        _desktop.Over.RemoveAt(1);
        _desktop.Done.Clear();
        _desktop.React = _ => _desktop.Over.Add((keeper, vault));
        (string late, bool ok) = await Call("take_screenshot");
        Assert.False(ok);
        Assert.Contains("A window of KeePassXC covers some of it", late);
    }

    // ---------------------------------------------------------------- what an action leads to

    [Fact]
    public async Task TheAnswerComesWhenTheWindowHasSettled()
    {
        int looks = 0;
        bool pressed = false;
        _desktop.HasFocus = _desktop.Parts()[4];
        _desktop.React = done => pressed |= done == "Enter up";
        _desktop.Shows = _ => Element("window", children: Element("text", value: pressed ? $"Loading {Math.Min(++looks, 40)}" : "Ready"));
        Assert.Contains("- text: Ready\n", await Ok("snapshot"));
        Assert.Equal("Pressed Enter.\nWindow \"letter.txt - Editor\" of Editor:\n- text: Loading 40\n",
            (await Ok("press_key", new { key = "Enter" })).Split("Other windows")[0]);
        // One that never does is answered with what it shows by then.
        _desktop.Shows = _ => Element("window", children: Element("text", value: $"Clock {++looks}"));
        Assert.Contains("- text: Clock ", await Ok("press_key", new { key = "Enter" }));
    }

    [Fact]
    public async Task AWindowThatClosesAProgramInFrontAndAClosedElementAreSaid()
    {
        await Ok("snapshot");
        _desktop.React = done => { if (done == "Left up 1") _desktop.Apps.RemoveAt(0); };
        Assert.Equal("Clicked button \"Save\". The program has no window open any more.\n", await Ok("click", new { @ref = "e1" }));
        Assert.Contains("no longer there", await Refused("click", new { @ref = "e1" }));

        // A link that opens in another program.
        var desktop = new FakeDesktop();
        using ComputerServer server = Server(desktop);
        await server.CallToolAsync("snapshot", default, _chat, default);
        desktop.React = done =>
        {
            if (done == "Left up 1")
                desktop.Apps.Insert(0, new DesktopApp("Firefox", 31, ["firefox"], [new DesktopWindow("page", "Example", default, true)]));
        };
        JsonObject result = await server.CallToolAsync("click", JsonSerializer.SerializeToElement(new { @ref = "e1" }), _chat, default);
        Assert.Contains("In front of it now: window \"Example\" of Firefox.\n", (string)result["content"]![0]!["text"]!);
    }

    [Fact]
    public async Task AProgramThatDoesNotAnswerAndALostConnectionAreExplained()
    {
        _desktop.Shows = _ => throw new TimeoutException();
        Assert.Contains("Editor does not answer; it may be busy. Use wait_for", await Refused("snapshot"));
        (string text, bool ok) = await Call("press_key", new { key = "Escape" });
        Assert.True(ok);
        Assert.StartsWith("Pressed Escape. Editor does not answer since", text, StringComparison.Ordinal);

        _desktop.Shows = _ => throw new IOException("Broken pipe");
        (text, ok) = await Call("snapshot");
        Assert.False(ok);
        Assert.Equal("The connection to the desktop was lost (Broken pipe). Try once more; if that does not help, tell the user.", text);
        Assert.Equal("disconnect", _desktop.Done[^1]);

        _desktop.Shows = _ => null;
        Assert.Contains("it does not tell what it shows. take_screenshot shows it", await Ok("snapshot"));
    }

    [Fact]
    public async Task WaitingLooksUntilTheTextIsThereAndLetsOthersActMeanwhile()
    {
        Task<string> waiting = Ok("wait_for", new { text = "saved", time = 20 });
        await Ok("snapshot");  // does not wait for it to end
        _desktop.Text = "Dear Ada, SAVED";
        Assert.Matches("^\"saved\" is there after [0-9.]+ s\\.\nWindow \"letter.txt - Editor\"", await waiting);
        Assert.Contains("is gone after", await Ok("wait_for", new { textGone = "loading" }));

        (string text, bool ok) = await Call("wait_for", new { text = "never", time = 0.1 });
        Assert.False(ok);
        Assert.StartsWith("\"never\" did not appear within 0.1 s.\nWindow", text, StringComparison.Ordinal);
        Assert.StartsWith("Waited 0.1 s.\nWindow", await Ok("wait_for", new { time = "0.1" }), StringComparison.Ordinal);
        Assert.Contains("Say what to wait for", await Refused("wait_for"));
    }

    // ---------------------------------------------------------------- one at a time, and cancelled

    [Fact]
    public async Task OneActionRunsAtATimeWhateverServerItComesThrough()
    {
        using ComputerServer other = Server(_desktop);
        await Task.WhenAll(Enumerable.Range(0, 12).Select(i => Task.Run(() =>
            (i % 2 == 0 ? _server : other).CallToolAsync(i % 3 == 0 ? "scroll" : "snapshot", JsonSerializer.SerializeToElement(new { direction = "down" }), _chat, default))));
        Assert.False(_desktop.Overlapped);

        // Another program on the machine takes its turn by the same file.
        Task<string> held;
        using (new FileStream(Path.Combine(_root, "state", "computer.lock"), FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        {
            held = Ok("snapshot");
            await Task.Delay(250);
            Assert.False(held.IsCompleted);
        }
        Assert.Contains("of Editor", await held);
    }

    [Theory]
    [InlineData("click", "Left down 1", "Left up 1")]
    [InlineData("press_key", "a down", "Control up")]
    [InlineData("press_key", "Control down", "Control up")]
    [InlineData("drag", "move 460,400", "Left up 1")]
    public async Task ACancelledActionLetsGoOfWhatItHolds(string tool, string at, string last)
    {
        await Ok("snapshot");
        using var cancel = new CancellationTokenSource();
        _desktop.React = done =>
        {
            if (done == at)
                cancel.Cancel();
        };
        object arguments = tool switch
        {
            "click" => new { @ref = "e1", doubleClick = true }, "press_key" => new { key = "ctrl+a" }, _ => new { startRef = "e1", endRef = "e5" },
        };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Call(tool, arguments, cancel.Token));
        Assert.Equal(last, _desktop.Done[^1]);
        Assert.Equal(_desktop.Done.Count(done => done.Contains(" down", StringComparison.Ordinal)), _desktop.Done.Count(done => done.Contains(" up", StringComparison.Ordinal)));
        Assert.DoesNotContain("Left down 2", _desktop.Done);
        // The next one has its turn.
        _desktop.React = null;
        await Ok("snapshot");
    }

    /// <summary>Switched off in the middle of an action, the server lets go of what that holds and only then of the desktop.</summary>
    [Theory]
    [InlineData("press_key", "a down", new[] { "Control down", "a down", "a up", "Control up", "dispose" })]
    [InlineData("click", "Left down 1", new[] { "move 140,125", "Left down 1", "Left up 1", "dispose" })]
    public async Task ClosingWaitsForTheActionThatRuns(string tool, string at, string[] expected)
    {
        var desktop = new FakeDesktop { HasFocus = _desktop.Parts()[4] };
        ComputerServer server = Server(desktop);
        await server.CallToolAsync("snapshot", default, _chat, default);
        Task closing = Task.CompletedTask;
        desktop.React = done =>
        {
            if (done != at)
                return;
            closing = Task.Run(server.Dispose);
            Thread.Sleep(100);  // time enough to do it at the wrong moment
        };
        JsonObject answer = await server.CallToolAsync(tool, JsonSerializer.SerializeToElement(new { key = "ctrl+a", @ref = "e1" }), _chat, default);
        Assert.Equal("The computer tools were turned off.", (string)answer["content"]![0]!["text"]!);
        await closing.WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(expected, desktop.Done);

        // What calls it later is told too, and closing twice is no harm.
        server.Dispose();
        answer = await server.CallToolAsync("snapshot", default, _chat, default);
        Assert.Equal(("The computer tools were turned off.", true), ((string)answer["content"]![0]!["text"]!, (bool)answer["isError"]!));
        Assert.Equal(expected, desktop.Done);
    }

    [Fact]
    public async Task ALostConnectionIsGivenUpBeforeTheNextActionBegins()
    {
        int looks = 0;
        _desktop.Shows = _ => Interlocked.Increment(ref looks) % 2 == 0 ? throw new IOException("Broken pipe") : _desktop.Window();
        await Task.WhenAll(Enumerable.Range(0, 20).Select(_ => Task.Run(() => Call("snapshot"))));
        Assert.Equal(10, _desktop.Done.Count(done => done == "disconnect"));
        Assert.False(_desktop.Overlapped);
    }

    [Fact]
    public async Task TheLogNamesTheToolAndTheProgramOnly()
    {
        await Ok("snapshot");
        await Ok("type", new { text = "a secret plan", @ref = "e3" });
        await Refused("type", new { text = "a secret plan", app = "xterm" });
        Assert.Matches("^computer\\.tool tool=snapshot app=Editor ok=True ms=[0-9]+$", _log.Lines[0]);
        Assert.Matches("^computer\\.tool tool=type app=Editor ok=True ms=[0-9]+$", _log.Lines[1]);
        Assert.Matches("^computer\\.tool tool=type app=XTerm ok=False ms=[0-9]+$", _log.Lines[2]);
        Assert.Equal(3, _log.Lines.Count);
        Assert.DoesNotContain(_log.Lines, line => line.Contains("secret") || line.Contains("letter.txt"));
    }
}
