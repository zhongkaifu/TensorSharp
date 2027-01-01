// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.Runtime.Logging;

namespace TensorSharp.AgentHost.Computer
{
    /// <summary>
    /// The catalog's <c>computer</c> server: the programs on this machine's desktop, read as text and operated with
    /// a pointer and a keyboard. It is part of the host's process because on macOS the permission to control the
    /// computer belongs to the program whose code does it. The names and arguments follow Playwright MCP's where the
    /// two do the same thing; every action answers with a snapshot of the window once it has settled.
    /// </summary>
    internal sealed class ComputerServer : IMcpBuiltinServer
    {
        public const string ServerName = "computer";

        /// <summary>A picture's bound: about 1,000 tokens for the models that see (32 by 32 pixels each).</summary>
        internal const int MaxPicturePixels = 1024 * 1024;
        internal const int MaxPictureSide = 1280;

        /// <summary>The scale of x and y over the last screenshot, which the models that point at pictures use whatever its size.</summary>
        internal const int PointScale = 1000;

        private const int DefaultWaitSeconds = 10, MaxWaitSeconds = 120, DefaultScrollSteps = 5, MaxScrollSteps = 50, MaxConversations = 64;

        // One action at a time on this machine, whatever number of chats there are; other hosts take turns by a file.
        private static readonly SemaphoreSlim Turn = new(1, 1);

        private readonly IDesktop _desktop;
        private readonly ILogger? _logger;
        private readonly string? _turnFile;
        private readonly TimeSpan _pause;
        private readonly CancellationTokenSource _closed = new();
        private readonly ElementRefs _refs = new();
        private readonly PasswordFields _passwords = new();
        private readonly OrderedDictionary<string, Conversation> _conversations = new();

        // Of each window: what it showed when last described, and what outside of its menus last had the keyboard focus.
        private readonly Dictionary<object, string> _described = new();
        private readonly Dictionary<object, UiElement> _beforeMenu = new();

        // Fields that have accepted a text and did not show it: the next one goes there as keystrokes.
        private readonly HashSet<object> _unsure = new();

        // The window in front when the programs were last listed.
        private object? _front;

        /// <summary>What the next calls of one conversation refer to.</summary>
        private sealed class Conversation
        {
            /// <summary>The program it used last, for calls that name none.</summary>
            public int App { get; set; }

            /// <summary>Its last screenshot: the window as it was then, and the part of the screen it shows.</summary>
            public (DesktopWindow Window, ScreenRect Area)? Picture { get; set; }

            /// <summary>Windows that do not tell what they show, in which it has clicked a point of a screenshot.</summary>
            public HashSet<object> Pointed { get; } = new();
        }

        public ComputerServer(ILogger? logger)
            : this(CreateDesktop(), logger, Path.Combine(McpCatalog.DefaultStateRoot, "computer.lock"), TimeSpan.FromMilliseconds(80))
        {
        }

        /// <param name="turnFile">The file the hosts of this machine take turns by; null for none.</param>
        /// <param name="pause">The time between two looks at a window that may still be changing.</param>
        internal ComputerServer(IDesktop desktop, ILogger? logger, string? turnFile, TimeSpan pause)
        {
            _desktop = desktop;
            _logger = logger;
            _turnFile = turnFile;
            _pause = pause;
        }

        public string Name => "TensorSharp computer";

        public string Version => typeof(ComputerServer).Assembly.GetName().Version?.ToString() ?? "0";

        public McpAccessNotice? Notice => _desktop.Notice ?? _desktop.PictureNotice;

        public void RequestAccess() => _desktop.RequestAccess();

        /// <summary>What belongs to the host itself, which these tools leave alone.</summary>
        internal HostPlaces Own { get; init; } = HostPlaces.Own;

        /// <summary>Ends the call that runs, and gives up the desktop once that has let go of every key and button.</summary>
        public void Dispose()
        {
            if (_closed.IsCancellationRequested)
                return;
            _closed.Cancel();
            // A call that a program keeps waiting for longer than this still ends before the desktop is given up.
            CloseAsync().Wait(TimeSpan.FromSeconds(5));

            async Task CloseAsync()
            {
                await Turn.WaitAsync().ConfigureAwait(false);
                try
                {
                    _desktop.Dispose();
                }
                finally
                {
                    Turn.Release();
                }
            }
        }

        /// <summary>Why this machine's desktop cannot be used at all; null when it can.</summary>
        public static string? Unavailable()
        {
            if (HostOS.IsMacDesktop)
                return null;
            if (OperatingSystem.IsLinux())
                return Linux.LinuxDesktop.Unavailable(Environment.GetEnvironmentVariable);
            return HostOS.IsAppleMobile || OperatingSystem.IsAndroid()
                ? "this device does not let an app use other apps"
                : "it works on macOS and on Linux with X11, not on this system";
        }

        private static IDesktop CreateDesktop() =>
            Unavailable() is { } reason ? throw new McpException(reason) : HostOS.IsMacDesktop ? new Mac.MacDesktop() : new Linux.LinuxDesktop();

        // ------------------------------------------------------------------ the tools

        public JsonArray ListTools()
        {
            string shortcut = _desktop.ShortcutModifier == KeyModifiers.Command ? "cmd" : "ctrl";
            const string Ask = " Ask the user before anything that sends, buys, deletes or cannot be undone.";
            var app = ("app", "string", "The program's name; without it, the one used last.");
            return
            [
                Tool("list_apps", "The programs that have a window open. installed: true lists the ones that can be opened instead.", true,
                    [("installed", "boolean", null)]),
                Tool("open_app", "Open a program, or bring it to the front if it is running, and read its window. The user's own files open with it too: "
                    + "a shell here has another home folder, without them.", false,
                    [("name", "string", null), ("file", "string", "A document to open in it: its path. The name is enough, with or without its ending, for one in "
                        + "the user's home folder, on their desktop or in their documents or downloads.")], "name"),
                Tool("snapshot", "Read what a program's window shows as text: one line per element, with a ref for the other tools. Use it to see a window; "
                    + "take_screenshot is for what is not text.", true, [app, ("ref", "string", "Only this element, in more detail.")]),
                Tool("click", "Click an element of a window. Like every action, it answers with a new snapshot." + Ask, false,
                [
                    ("ref", "string", "The element's ref in the snapshot."),
                    ("x", "number", $"Without a ref: the point in the last screenshot, 0 to {PointScale} from left to right."),
                    ("y", "number", $"0 to {PointScale} from top to bottom."),
                    ("button", "string:left,right,middle", null), ("doubleClick", "boolean", null),
                ]),
                Tool("type", "Type text into the field ref names, or without a ref where the keyboard focus is. The old text of a one-line field is replaced; "
                    + "in a longer text it goes in at the cursor. In a spreadsheet its tabs and line breaks go on to other cells." + Ask, false,
                    [("text", "string", null), ("ref", "string", null), ("submit", "boolean", "Press Enter afterwards."), app], "text"),
                Tool("press_key", $"Press a key or a shortcut, such as Enter, Escape, ArrowDown or {shortcut}+s." + Ask, false,
                    [("key", "string", null), app], "key"),
                Tool("scroll", "Scroll a window, or the part of it ref names.", false,
                [
                    ("direction", "string:up,down,left,right", null), ("amount", "integer", $"Steps of the wheel; {DefaultScrollSteps} without it."),
                    ("ref", "string", null), app,
                ], "direction"),
                Tool("drag", "Drag from one element to another, or between two points of the last screenshot." + Ask, false,
                [
                    ("startRef", "string", null), ("endRef", "string", null), ("startX", "number", null), ("startY", "number", null),
                    ("endX", "number", null), ("endY", "number", null),
                ]),
                Tool("take_screenshot", "A picture of a program's window, for what the snapshot does not tell: drawings, photos, colors, layout.", true,
                    [app, ("ref", "string", "Only this element.")]),
                Tool("wait_for", "Wait until the window shows a text, or no longer shows it, or for some seconds; then read the window.", true,
                    [("text", "string", null), ("textGone", "string", null),
                        ("time", "number", $"Seconds to wait at most; {DefaultWaitSeconds} without it."), app]),
            ];
        }

        private static JsonObject Tool(string name, string description, bool readOnly, (string Name, string Type, string? Description)[] parameters,
            params string[] required)
        {
            var properties = new JsonObject();
            foreach ((string parameter, string type, string? about) in parameters)
            {
                string[] parts = type.Split(':');
                var schema = new JsonObject { ["type"] = parts[0] };
                if (parts.Length > 1)
                    schema["enum"] = new JsonArray(parts[1].Split(',').Select(value => (JsonNode)value).ToArray());
                if (about != null)
                    schema["description"] = about;
                properties[parameter] = schema;
            }
            var input = new JsonObject { ["type"] = "object", ["properties"] = properties };
            if (required.Length > 0)
                input["required"] = new JsonArray(required.Select(value => (JsonNode)value).ToArray());
            return new JsonObject
            {
                ["name"] = name, ["description"] = description, ["inputSchema"] = input,
                ["annotations"] = new JsonObject { ["readOnlyHint"] = readOnly },
            };
        }

        public async Task<JsonObject> CallToolAsync(string tool, JsonElement arguments, string conversation, CancellationToken cancellationToken)
        {
            var clock = Stopwatch.StartNew();
            using var ending = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, _closed.Token);
            var call = new Call(arguments, conversation, ending.Token);
            bool ok = false;
            try
            {
                call.Cancel.ThrowIfCancellationRequested();
                if (_desktop.Notice is { } notice)
                    throw new ComputerException(notice.Text);
                JsonObject result = tool == "wait_for"
                    ? await WaitForAsync(call).ConfigureAwait(false)
                    : await InTurnAsync(call, () => Run(tool, call)).ConfigureAwait(false);
                ok = result["isError"] == null;
                return result;
            }
            catch (ComputerException ex)
            {
                return Text(ex.Message, isError: true);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                return Text("The computer tools were turned off.", isError: true);
            }
            catch (TimeoutException)
            {
                return Text($"{call.App ?? "The program"} does not answer; it may be busy. Use wait_for with a time, then take a new snapshot. If it stays like this, tell the user.",
                    isError: true);
            }
            catch (Exception ex) when (ex is IOException or SocketException)
            {
                return Text($"The connection to the desktop was lost ({ex.Message}). Try once more; if that does not help, tell the user.", isError: true);
            }
            finally
            {
                // Which program, never what was typed or shown: a window's title can be a document's or a person's name.
                _logger?.LogInformation(LogEventIds.ComputerTool, "computer.tool tool={Tool} app={App} ok={Ok} ms={Elapsed}",
                    tool, call.App ?? "-", ok, clock.ElapsedMilliseconds);
            }
        }

        private JsonObject Run(string tool, Call call) => tool switch
        {
            "list_apps" => Text(ListApps(call)),
            "open_app" => Text(OpenApp(call)),
            "snapshot" => Text(TakeSnapshot(call)),
            "click" => Text(Click(call)),
            "type" => Text(Type(call)),
            "press_key" => Text(PressKey(call)),
            "scroll" => Text(Scroll(call)),
            "drag" => Text(Drag(call)),
            "take_screenshot" => TakeScreenshot(call),
            _ => throw new ComputerException($"There is no tool '{tool}'."),
        };

        private static JsonObject Text(string text, bool isError = false)
        {
            var result = new JsonObject { ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = text }) };
            if (isError)
                result["isError"] = true;
            return result;
        }

        // Runs the work when no other call, of this host or another on the machine, uses the desktop.
        private async Task<T> InTurnAsync<T>(Call call, Func<T> work)
        {
            await Turn.WaitAsync(call.Cancel).ConfigureAwait(false);
            try
            {
                using FileStream? turn = await TakeTurnFileAsync(call.Cancel).ConfigureAwait(false);
                // The desktops' calls block, and their caller waits for the end of a cancelled one too: by then
                // every key and button is released.
                return await Task.Run(() =>
                {
                    call.Cancel.ThrowIfCancellationRequested();
                    call.Conversation = ConversationOf(call.ConversationName);
                    try
                    {
                        return work();
                    }
                    catch (Exception ex) when (ex is IOException or SocketException)
                    {
                        _desktop.Disconnect();
                        throw;
                    }
                }, CancellationToken.None).ConfigureAwait(false);
            }
            finally
            {
                Turn.Release();
            }
        }

        // Nobody says when a conversation has ended, so the one that has not called for the longest time is forgotten.
        private Conversation ConversationOf(string name)
        {
            if (!_conversations.Remove(name, out Conversation? conversation))
                conversation = new Conversation();
            _conversations[name] = conversation;
            if (_conversations.Count > MaxConversations)
                _conversations.RemoveAt(0);
            return conversation;
        }

        private async Task<FileStream?> TakeTurnFileAsync(CancellationToken cancellationToken)
        {
            if (_turnFile == null)
                return null;
            while (true)
            {
                try
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(_turnFile)!);
                    return new FileStream(_turnFile, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
                }
                catch (IOException) when (File.Exists(_turnFile))
                {
                    await Task.Delay(100, cancellationToken).ConfigureAwait(false);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    return null;  // no home directory to write to: this process's own turns are what is left
                }
            }
        }

        // ------------------------------------------------------------------ programs

        private string ListApps(Call call)
        {
            if (call.Flag("installed"))
            {
                string[] installed = _desktop.InstalledApps(call.Cancel).Where(app => ComputerPolicy.Refusal(app) == null).Select(app => app.Name)
                    .Distinct().Order(StringComparer.CurrentCultureIgnoreCase).ToArray();
                return $"Programs that can be opened ({installed.Length}): {string.Join(", ", installed)}.";
            }
            IReadOnlyList<DesktopApp> apps = Running(call);
            if (apps.Count == 0)
                return "No program has a window open. open_app opens one.";
            var text = new StringBuilder("Programs with a window open, the one in front first:\n");
            foreach (DesktopApp app in apps)
            {
                text.Append("- ").Append(app.Name).Append(": ")
                    .AppendJoin(", ", app.Windows.Select(window => $"\"{SnapshotText.OneLine(window.Title)}\"" + (window.Minimized ? " (minimized)" : "")));
                if (Refusal(app, app.Windows[0], looking: true) != null)
                    text.Append(" (only for the user)");
                else if (Refusal(app, app.Windows[0], looking: false) != null)
                    text.Append(" (only to look at)");
                text.Append('\n');
            }
            return text.ToString();
        }

        private string OpenApp(Call call)
        {
            string name = call.Required("name");
            string? given = call.String("file")?.Trim();
            (string? file, bool searched) = Document(given, call.Cancel);
            // Where it was found, for a user who has two of that name, and a folder that could not be looked into.
            string document = (file == given ? "" : $" with {file}") + "." + (searched ? "" : " Not every folder has been searched. " + FoldersWait);
            IReadOnlyList<DesktopApp> before = Running(call);
            DesktopApp? running = Match(before, name, app => app.Ids.Prepend(app.Name));
            if (running != null && file == null)
            {
                Use(call, running, running.Windows[0], looking: true);
                return Settled(call, _desktop.Activate(running, running.Windows[0], call.Cancel) ? $"{running.Name} is running; its window is in front now."
                    : $"{running.Name} is running, but its window could not be brought to the front.", running.Pid);
            }
            IReadOnlyList<InstalledApp> installed = _desktop.InstalledApps(call.Cancel);
            InstalledApp chosen = Match(installed, name, app => app.Ids.Prepend(app.Name))
                ?? (running == null ? null : installed.FirstOrDefault(app => Same(app, running)))
                ?? throw new ComputerException(NoSuchProgram(name, installed));
            if ((ComputerPolicy.Refusal(chosen) ?? (file == null ? null : ComputerPolicy.RefuseFile(file, chosen, Own))) is { } refusal)
                throw new ComputerException(refusal);
            _desktop.Open(chosen, file, call.Cancel);

            // Its window may take a while. A program that was running may show the file in a window it has, under another title.
            var known = before.SelectMany(app => app.Windows).ToDictionary(window => window.Handle, window => window.Title);
            for (var clock = Stopwatch.StartNew(); clock.Elapsed.TotalSeconds < 30;)
            {
                Pause(call, 2);
                IReadOnlyList<DesktopApp> now = Running(call);
                DesktopApp? opened = now.FirstOrDefault(app => Same(chosen, app) && app.Windows.Any(window => known.GetValueOrDefault(window.Handle) != window.Title));
                string done = $"Opened {chosen.Name}{document}";
                if (opened == null && clock.Elapsed.TotalSeconds > 5)
                {
                    // The window may be of another name than the menu's, or the program had nothing new to show.
                    opened = now.FirstOrDefault(app => app.Windows.Any(window => !known.ContainsKey(window.Handle)));
                    if (opened == null && (opened = now.FirstOrDefault(app => Same(chosen, app))) != null)
                        done = $"{chosen.Name} was running already and shows no new window.";
                }
                if (opened == null)
                    continue;
                Use(call, opened, opened.Windows[0], looking: true);
                string text = Settled(call, done, opened.Pid, seconds: 6);
                return IsSilent(text) ? text + "It may still be starting; wait_for with a time looks again.\n" : text;
            }
            throw new ComputerException($"{chosen.Name} was started but has not opened a window in 30 seconds. wait_for waits longer, list_apps shows what is open.");
        }

        /// <summary>Where a document is that is given by less than its full path. (What else could be asked, the chat's shell, has a home folder of its own.)</summary>
        internal IReadOnlyList<string> DocumentFolders { get; init; } =
        [
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
            Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads"),
        ];

        /// <summary>How long each of those folders may take to answer. A Mac asks the user before a program looks into some of them, and lets the program wait until they have answered.</summary>
        internal TimeSpan FolderPatience { get; init; } = TimeSpan.FromSeconds(15);

        internal Func<string, IEnumerable<string>> EntriesOf { get; init; } = Directory.EnumerateFileSystemEntries;

        private const string FoldersWait = "The system may be asking the user, on the screen of this computer, whether this program may look into their folders. Tell them.";

        /// <summary>The path of the document that is <paramref name="given"/>, and whether all folders it may be in were looked into.</summary>
        private (string? Path, bool Searched) Document(string? given, CancellationToken cancellationToken)
        {
            if (string.IsNullOrEmpty(given))
                return (null, true);
            bool whole = Path.IsPathRooted(given);
            string[] places = (whole ? [given] : given.StartsWith("~/", StringComparison.Ordinal) ? [Path.Combine(DocumentFolders[0], given[2..])]
                : DocumentFolders.Where(folder => folder.Length > 0).Select(folder => Path.Combine(folder, given)))
                .Select(Path.GetFullPath).Distinct().ToArray();
            // On a thread of its own, which such a folder may hold for longer than the call lasts.
            var seen = new ConcurrentQueue<string>();
            int answers = 0, before = -1;
            Task search = Task.Factory.StartNew(() =>
            {
                foreach (string path in places.Where(path => File.Exists(path) || Directory.Exists(path)))
                    seen.Enqueue(path);
                foreach (string place in seen.IsEmpty ? places : [])
                {
                    foreach (string path in NamedAlike(place))
                        seen.Enqueue(path);
                    Interlocked.Increment(ref answers);
                }
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            while (!search.Wait(FolderPatience, cancellationToken) && Volatile.Read(ref answers) is var now && now != before)
                before = now;
            bool searched = search.IsCompleted;
            string[] found = seen.Distinct().ToArray();
            if (found.Length > 1)
                throw new ComputerException($"There are several: {string.Join(", ", found)}. Give the full path of the one that is meant.");
            if (found.Length == 1)
                return (found[0], searched);
            if (!searched)
                throw new ComputerException($"'{given}' has not been found yet. {FoldersWait} Try again when they have answered.");
            throw new ComputerException($"There is no file '{given}'" + (whole ? "." : " in the user's home folder, on their desktop or in their documents or downloads. Give its full path."));
        }

        /// <summary>What is in the folder of <paramref name="path"/> and has its name as people say one: notes.txt is "notes", and Shopping-List.md "shopping list".</summary>
        private IReadOnlyList<string> NamedAlike(string path)
        {
            string key = Key(Path.GetFileName(path));
            if (key.Length == 0 || Path.GetDirectoryName(path) is not { Length: > 0 } folder)
                return [];
            try
            {
                return EntriesOf(folder).Where(entry => Path.GetFileName(entry) is var name && name[0] != '.'
                    && (Key(name) == key || Key(Path.GetFileNameWithoutExtension(name)) == key)).Order(StringComparer.Ordinal).ToArray();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // There is no such folder, or the system does not let this program look into it.
                return [];
            }
        }

        private static string NoSuchProgram(string name, IReadOnlyList<InstalledApp> installed)
        {
            string[] words = name.Split([' ', '-', '.', '_'], StringSplitOptions.RemoveEmptyEntries).Where(word => word.Length > 2).ToArray();
            string[] like = installed.Where(app => words.Any(word => app.Ids.Prepend(app.Name).Any(id => id.Contains(word, StringComparison.OrdinalIgnoreCase))))
                .Select(app => app.Name).Distinct().Take(8).ToArray();
            return $"There is no program '{name}' on this computer. "
                + (like.Length > 0 ? $"Similar ones: {string.Join(", ", like)}." : "list_apps with installed: true lists the ones there are.");
        }

        private static bool Same(InstalledApp installed, DesktopApp running)
        {
            var names = installed.Ids.Prepend(installed.Name).Select(Key).ToHashSet();
            return running.Ids.Prepend(running.Name).Any(id => names.Contains(Key(id)));
        }

        // The one of that name, however it is written; else the only kind of name that begins with it, else that has it inside.
        private static T? Match<T>(IReadOnlyList<T> items, string name, Func<T, IEnumerable<string>> names) where T : class
        {
            string key = Key(name.EndsWith(".app", StringComparison.OrdinalIgnoreCase) ? name[..^4] : name);
            if (key.Length == 0)
                return null;
            return items.FirstOrDefault(item => Key(names(item).First()) == key)
                ?? items.FirstOrDefault(item => names(item).Any(id => Key(id) == key))
                ?? items.FirstOrDefault(item => names(item).Any(id => Key(id).StartsWith(key, StringComparison.Ordinal)))
                ?? items.FirstOrDefault(item => key.Length > 3 && names(item).Any(id => Key(id).Contains(key, StringComparison.Ordinal)));
        }

        // A name without case, spaces and punctuation: "GNOME Calculator" is "gnome-calculator".
        private static string Key(string name) => string.Concat(name.Where(char.IsLetterOrDigit)).ToLowerInvariant();

        private IReadOnlyList<DesktopApp> Running(Call call)
        {
            IReadOnlyList<DesktopApp> apps = _desktop.RunningApps(call.Cancel);
            var open = apps.SelectMany(app => app.Windows).Select(window => window.Handle).ToHashSet();
            _front = apps.Count > 0 ? apps[0].Windows[0].Handle : null;
            _refs.KeepWindows(open);
            foreach (object window in _described.Keys.Concat(_beforeMenu.Keys).Where(window => !open.Contains(window)).ToArray())
            {
                _described.Remove(window);
                _beforeMenu.Remove(window);
            }
            foreach (Conversation conversation in _conversations.Values)
                conversation.Pointed.IntersectWith(open);
            return apps;
        }

        /// <summary>The program and window a call without a ref is about.</summary>
        private (DesktopApp App, DesktopWindow Window) Target(Call call, bool looking)
        {
            IReadOnlyList<DesktopApp> apps = Running(call);
            string? name = call.String("app");
            DesktopApp app;
            DesktopWindow? window = null;
            if (name != null)
            {
                app = Match(apps, name, one => one.Ids.Prepend(one.Name))
                    // A model that has only seen the list may name the window.
                    ?? apps.FirstOrDefault(one => (window = one.Windows.FirstOrDefault(w => w.Title.Contains(name, StringComparison.OrdinalIgnoreCase))) != null)
                    ?? throw new ComputerException(apps.Count == 0
                        ? $"No program has a window open. open_app opens '{name}'."
                        : $"No program '{name}' has a window open. Open are: {string.Join(", ", apps.Select(one => one.Name))}. open_app opens another.");
            }
            else
                app = apps.FirstOrDefault(one => one.Pid == call.Conversation.App)
                    ?? apps.FirstOrDefault(one => Refusal(one, one.Windows[0], looking: true) == null)
                    ?? throw new ComputerException("No program has a window open. list_apps with installed: true lists what open_app can open.");
            window ??= app.Windows[0];
            Use(call, app, window, looking);
            return (app, window);
        }

        /// <summary>The element, program and window <paramref name="reference"/> means, as they are now.</summary>
        private (DesktopApp App, DesktopWindow Window, UiElement? Element) Target(Call call, string reference, bool looking)
        {
            IReadOnlyList<DesktopApp> apps = Running(call);
            ElementRefs.Target target = _refs.Resolve(reference);
            DesktopApp? app = apps.FirstOrDefault(one => one.Pid == target.App.Pid);
            DesktopWindow window = app?.Windows.FirstOrDefault(one => one.Handle.Equals(target.Window.Handle)) ?? throw ElementRefs.Gone(reference);
            Use(call, app!, window, looking);
            if (target.Element == null)
                return (app!, window, null);
            return (app!, window, _passwords.Veil(Allowed(app!, _desktop.Read(target.Element.Handle, call.Cancel) ?? throw ElementRefs.Gone(reference))));
        }

        private void Use(Call call, DesktopApp app, DesktopWindow window, bool looking)
        {
            call.App = app.Name;
            if (Refusal(app, window, looking) is { } refusal)
                throw new ComputerException(refusal);
            call.Conversation.App = app.Pid;
        }

        private string? Refusal(DesktopApp app, DesktopWindow window, bool looking) =>
            ComputerPolicy.Refusal(app, window, looking) ?? (Own.IsNamedIn(window.Title) ? ComputerPolicy.HostPage(app.Name) : null);

        // ------------------------------------------------------------------ looking

        private string TakeSnapshot(Call call)
        {
            if (call.String("ref") is not { } reference)
            {
                (DesktopApp app, DesktopWindow window) = Target(call, looking: true);
                string text = Describe(call, app, window);
                for (int looks = 0; looks < 12 && IsSilent(text); looks++)
                {
                    Pause(call);
                    text = Describe(call, app, window);
                }
                return text;
            }
            (DesktopApp owner, DesktopWindow of, UiElement? element) = Target(call, reference, looking: true);
            return element == null
                ? Describe(call, owner, of)
                : $"{reference} in {Title(owner, of)}:\n" + SnapshotText.Write(element, one => _refs.Of(owner, of, one), wholeWindow: false);
        }

        private static string Title(DesktopApp app, DesktopWindow window) => SnapshotText.OneLine(window.Title) is { } title
            ? $"window \"{title}\" of {app.Name}"
            : $"a window of {app.Name}";

        private const string Silent = "- (it does not tell what it shows";

        // Said of a program that has just started, it is often no longer true a moment later.
        private static bool IsSilent(string text) => text.Contains(Silent, StringComparison.Ordinal);

        /// <summary>What the window shows now, without what is in its password fields; null when its program does not tell.</summary>
        private UiElement? Look(Call call, DesktopApp app, DesktopWindow window) =>
            _desktop.Read(app, window, call.Cancel) is { } root ? _passwords.Veil(window, Allowed(app, root)) : null;

        // The host's own page may have any title, and may be a part of another page.
        private UiElement Allowed(DesktopApp app, UiElement element) =>
            All(element).Select(one => ComputerPolicy.RefusePage(app.Name, one.Address, Own)).FirstOrDefault(refusal => refusal != null) is { } refusal
                ? throw new ComputerException(refusal) : element;

        /// <summary>Whether a reading tells anything about what is in the window.</summary>
        private static bool Tells(UiElement? root) => root != null && SnapshotText.Write(
            root with { Children = root.Children.Where(child => !child.Is(ElementState.Frame)).ToArray() }, _ => "", wholeWindow: true).Length > 0;

        private string Describe(Call call, DesktopApp app, DesktopWindow window)
        {
            UiElement? root = Look(call, app, window);
            string text = Title(app, window);
            text = char.ToUpperInvariant(text[0]) + text[1..] + ":\n";
            if (root != null)
            {
                var shown = new HashSet<object>();
                Collect(root, shown);
                _refs.Keep(window, shown);
                text += SnapshotText.Write(root, one => _refs.Of(app, window, one), wholeWindow: true);
            }
            bool tells = Tells(root);
            if (!tells)
                text += $"{Silent}{(_desktop.Unreadable(app) is { } reason ? ": " + reason : "")}. take_screenshot shows it"
                    + (Refusal(app, window, looking: false) == null ? ", and click takes a point x, y of that)\n" : ")\n");
            DesktopWindow[] others = app.Windows.Where(one => !one.Handle.Equals(window.Handle)).ToArray();
            if (others.Length > 0)
                text += $"Other windows of {app.Name} (click a ref to bring one to the front): "
                    + string.Join(", ", others.Take(12).Select(one => $"\"{SnapshotText.OneLine(one.Title)}\" [ref={_refs.Of(app, one)}]")) + "\n";
            if (tells)
                _described[window.Handle] = text;
            return text;
        }

        private static void Collect(UiElement element, HashSet<object> handles)
        {
            handles.Add(element.Handle);
            foreach (UiElement child in element.Children)
                Collect(child, handles);
        }

        /// <summary>
        /// What an action led to: the program's front window once it has stayed the same for a moment, or after some
        /// seconds as it is then (a clock, a progress bar). The moment is longer than the time in which a browser
        /// gathers what has changed before it tells.
        /// </summary>
        /// <param name="before">Of an action, the window it was in and what that showed when it was last read.</param>
        private string Settled(Call call, string done, int pid, double seconds = 2.5, (object? Window, string? Text)? before = null, object? front = null)
        {
            var clock = Stopwatch.StartNew();
            string? last = null;
            TimeSpan since = default;
            while (true)
            {
                Pause(call);
                IReadOnlyList<DesktopApp> apps = Running(call);
                DesktopApp? app = apps.FirstOrDefault(one => one.Pid == pid);
                if (app == null)
                {
                    // Give a program that replaces its window a moment.
                    if (last == "" || clock.Elapsed.TotalSeconds > seconds)
                        return done + " The program has no window open any more.\n";
                    last = "";
                    continue;
                }
                DesktopWindow window = app.Windows[0];
                if (Refusal(app, window, looking: true) is { } refusal)
                    return done + " " + refusal + "\n";
                string text;
                try
                {
                    text = Describe(call, app, window);
                }
                catch (ComputerException ex)
                {
                    return $"{done} {ex.Message}\n";
                }
                catch (TimeoutException)
                {
                    return $"{done} {app.Name} does not answer since; it may be busy with it. Use wait_for with a time to look again.\n";
                }
                // One that shows no change yet gets a little longer: a dialog may be on its way. So does one that tells
                // nothing, a program that has just started above all.
                bool silent = IsSilent(text);
                bool same = !silent && window.Handle.Equals(before?.Window) && text == before?.Text;
                TimeSpan least = _pause * (silent && before == null ? 36 : silent || same ? 12 : 0);
                if ((text == last && clock.Elapsed - since >= _pause * 5 && clock.Elapsed > least) || clock.Elapsed.TotalSeconds > seconds)
                    return done + (same ? " The window shows the same as before.\n" : "\n") + InFront(apps[0], pid, front) + text;
                if (text != last)
                    (last, since) = (text, clock.Elapsed);
            }
        }

        // Another program's window that came to the front meanwhile, such as a browser that opened a link.
        private string InFront(DesktopApp app, int pid, object? before) =>
            app.Pid == pid || before == null || app.Windows[0].Handle.Equals(before) ? ""
            : (Refusal(app, app.Windows[0], looking: true) ?? $"In front of it now: {Title(app, app.Windows[0])}.") + "\n";

        // An action in a window (or on the window itself: null), then what it led to.
        private string Act(Call call, DesktopApp app, DesktopWindow? window, Func<string> action)
        {
            (object?, string?) before = (window?.Handle, window == null ? null : _described.GetValueOrDefault(window.Handle));
            object? front = _front;
            return Settled(call, action(), app.Pid, before: before, front: front);
        }

        private void Pause(Call call, int times = 1)
        {
            if (call.Cancel.WaitHandle.WaitOne(_pause * times))
                throw new OperationCanceledException(call.Cancel);
        }

        private JsonObject TakeScreenshot(Call call)
        {
            if (_desktop.PictureNotice is { } notice)
                throw new ComputerException(notice.Text);
            DesktopApp app;
            DesktopWindow window;
            UiElement? element = null;
            if (call.String("ref") is { } reference)
                (app, window, element) = Target(call, reference, looking: true);
            else
                (app, window) = Target(call, looking: true);
            if (!window.Active)
            {
                (app, window) = ToFront(call, app, window, looking: true);
                Pause(call, 2);
            }
            var passwords = new List<ScreenRect>();
            try
            {
                Add(passwords, Look(call, app, window));
            }
            catch (TimeoutException) { }  // a program that does not answer still has a window to be pictured
            ScreenRect area = window.Bounds;
            if (element is { Bounds.IsEmpty: false } && element.Bounds.Intersect(area) is { IsEmpty: false } part)
                area = part;
            Uncovered(call, app, window, area, passwords);
            (Picture picture, area) = _desktop.Capture(app, window, area, call.Cancel);
            Uncovered(call, app, window, area, passwords);  // nothing has come over it meanwhile
            passwords.RemoveAll(place => place.Intersect(area).IsEmpty);
            foreach (ScreenRect place in passwords)
                picture.Cover(place, area);
            Picture sent = picture.Fit(MaxPicturePixels, MaxPictureSide);
            call.Conversation.Picture = (window, area);
            return new JsonObject
            {
                ["content"] = new JsonArray(
                    new JsonObject
                    {
                        ["type"] = "text",
                        ["text"] = $"Screenshot of {(element == null ? "" : Named(element) + " in ")}{Title(app, window)}. For click and drag, x runs from 0 at its "
                            + $"left edge to {PointScale} at its right edge, y from 0 at the top to {PointScale} at the bottom."
                            + (passwords.Count > 0 ? " Password fields are blacked out." : ""),
                    },
                    new JsonObject { ["type"] = "image", ["data"] = Convert.ToBase64String(sent.ToPng()), ["mimeType"] = "image/png" }),
            };
        }

        private static void Add(List<ScreenRect> passwords, UiElement? root) =>
            passwords.AddRange(root == null ? [] : All(root).Where(one => one.Is(ElementState.Password)).Select(one => one.Bounds));

        /// <summary>
        /// Stop if something that only the user may look at lies over a part of the screen that is to be pictured. Of any other
        /// window there, its password fields are added to <paramref name="passwords"/>.
        /// </summary>
        private void Uncovered(Call call, DesktopApp app, DesktopWindow window, ScreenRect area, List<ScreenRect> passwords)
        {
            foreach ((DesktopApp over, DesktopWindow above) in _desktop.Above(app, window, area, call.Cancel))
            {
                string? refusal = Refusal(over, above, looking: true);
                if (refusal == null && over.Windows.Contains(above))
                    try
                    {
                        Add(passwords, Look(call, over, above));
                    }
                    catch (ComputerException ex)
                    {
                        refusal = ex.Message;
                    }
                    catch (TimeoutException) { }  // its title is all that is known
                if (refusal != null)
                    throw new ComputerException($"A window of {over.Name} covers some of it, so no picture was taken: ask the user to move or close that. {refusal}");
            }
        }

        private static IEnumerable<UiElement> All(UiElement element) => element.Children.SelectMany(All).Prepend(element);

        private async Task<JsonObject> WaitForAsync(Call call)
        {
            string? text = call.String("text"), gone = call.String("textGone");
            double limit = Math.Clamp(call.Number("time") ?? DefaultWaitSeconds, 0, MaxWaitSeconds);
            if (text == null && gone == null && call.Number("time") == null)
                throw new ComputerException("Say what to wait for: text, textGone, or time in seconds.");
            if (text == null && gone == null)
            {
                await Task.Delay(TimeSpan.FromSeconds(limit), call.Cancel).ConfigureAwait(false);
                return Text(await InTurnAsync(call, () => $"Waited {Seconds(limit)}.\n" + TakeSnapshot(call)).ConfigureAwait(false));
            }
            var clock = Stopwatch.StartNew();
            while (true)
            {
                // Other calls have their turn between two looks.
                (bool there, string window) = await InTurnAsync(call, () =>
                {
                    (DesktopApp app, DesktopWindow window) = Target(call, looking: true);
                    UiElement? root = Look(call, app, window);
                    if (root == null && clock.Elapsed.TotalSeconds < Math.Min(limit, 3))
                        return (false, "");
                    if (root == null)
                        throw new ComputerException($"{app.Name} does not tell what its window shows, so there is no text to wait for. Give only time, then take_screenshot.");
                    bool met = (text == null || Shows(root, window, text)) && (gone == null || !Shows(root, window, gone));
                    return (met, met || clock.Elapsed.TotalSeconds >= limit ? Describe(call, app, window) : "");
                }).ConfigureAwait(false);
                string what = text != null ? $"\"{text}\"" : $"\"{gone}\"";
                if (there)
                    return Text($"{what} {(text != null ? "is there" : "is gone")} after {Seconds(clock.Elapsed.TotalSeconds)}.\n{window}");
                if (window.Length > 0)
                    return Text($"{what} {(text != null ? "did not appear" : "did not go away")} within {Seconds(limit)}.\n{window}", isError: true);
                await Task.Delay(TimeSpan.FromMilliseconds(300), call.Cancel).ConfigureAwait(false);
            }
        }

        private static string Seconds(double seconds) => seconds.ToString("0.#", CultureInfo.InvariantCulture) + " s";

        private static bool Shows(UiElement element, DesktopWindow window, string text) =>
            window.Title.Contains(text, StringComparison.OrdinalIgnoreCase) || Shows(element, text);

        private static bool Shows(UiElement element, string text) =>
            SnapshotText.OneLine(element.Name)?.Contains(text, StringComparison.OrdinalIgnoreCase) == true
            || element.Value?.Contains(text, StringComparison.OrdinalIgnoreCase) == true
            || element.Children.Any(child => Shows(child, text));

        // ------------------------------------------------------------------ acting

        /// <summary>A window that is about to be acted on, as it is at that moment.</summary>
        /// <param name="Root">What it shows; null when its program does not tell.</param>
        /// <param name="Focus">What has the keyboard focus; null when that is not known.</param>
        /// <param name="Menu">Whether a menu is open in it.</param>
        /// <param name="Gets">What a text would go into: the focus, or when that is in a menu what had it before.</param>
        /// <param name="Answers">Whether the program answers.</param>
        private sealed record Aimed(DesktopApp App, DesktopWindow Window, UiElement? Root, UiElement? Focus, bool Menu, UiElement? Gets, bool Answers);

        /// <summary>
        /// Bring the window to the front and look at it: every key and click begins here, because either may be meant
        /// for something else once another window or field has the keyboard.
        /// </summary>
        /// <param name="front">False for what needs no window in front.</param>
        private Aimed Aim(Call call, DesktopApp app, DesktopWindow window, bool front = true)
        {
            if (front && !window.Active)
                (app, window) = ToFront(call, app, window, looking: false);
            UiElement? root = null, focus = null;
            bool answers = true;
            try
            {
                root = Look(call, app, window);
                focus = Focused(call, app, window);
            }
            catch (TimeoutException)
            {
                answers = false;  // it may still take a click, or the Escape that ends what it is at
            }
            // A window that draws itself may name the part of it that takes the keys, which does not say what that is.
            if (focus is { Role: "generic" } && !focus.Is(ElementState.Password | ElementState.Terminal) && !Tells(root))
                focus = null;
            bool menu = root != null && All(root).Any(IsOpenEntry);
            if (focus != null && !focus.Role.StartsWith("menu", StringComparison.Ordinal) && !(menu && focus.Is(ElementState.Over)))
                _beforeMenu[window.Handle] = focus;
            else if (focus == null && !menu)
                _beforeMenu.Remove(window.Handle);
            return new Aimed(app, window, root, focus, menu, _beforeMenu.GetValueOrDefault(window.Handle), answers);
        }

        private UiElement? Focused(Call call, DesktopApp app, DesktopWindow window) =>
            _desktop.Focused(app, window, call.Cancel) is { } focused ? _passwords.Veil(Allowed(app, focused)) : null;

        // An entry of a menu that is open. Those of a menu bar are always there.
        private static bool IsOpenEntry(UiElement element) =>
            element.Role.StartsWith("menuitem", StringComparison.Ordinal) && element.Is(ElementState.Over) && !element.Is(ElementState.Frame);

        private (DesktopApp App, DesktopWindow Window) ToFront(Call call, DesktopApp app, DesktopWindow window, bool looking)
        {
            bool front = _desktop.Activate(app, window, call.Cancel);
            DesktopApp? now = Running(call).FirstOrDefault(one => one.Pid == app.Pid);
            if (!front)
                throw new ComputerException($"{The(app, window)} could not be brought to the front, so nothing was done."
                    + (now?.Windows[0] is { Active: true } dialog && !dialog.Handle.Equals(window.Handle) ? $" {The(app, dialog)} stays in front of it." : ""));
            window = now?.Windows.FirstOrDefault(one => one.Handle.Equals(window.Handle)) ?? throw new ComputerException("The window closed in the meantime.");
            Use(call, now!, window, looking);
            return (now!, window);
        }

        /// <summary>Stop unless a text may go where it would go now.</summary>
        private void MayWrite(Call call, Aimed at)
        {
            if (ComputerPolicy.RefuseTyping(at.App, at.Gets) is { } refusal)
                throw new ComputerException(refusal + " It has the keyboard focus: to type elsewhere, click something else beside it first.");
            if (at.Gets != null)
                return;
            if (!at.Answers)
                throw new TimeoutException();
            const string Unknown = "does not tell what has the keyboard focus, and it could be a password field or a terminal, so nothing was typed into it";
            if (Tells(at.Root))
                throw new ComputerException($"{at.App.Name} {Unknown}. Click the place to type at first. If that was done already, ask the user to type it.");
            if (_desktop.Unreadable(at.App) is { } reason)
                throw new ComputerException($"{at.App.Name} {Unknown}: {reason}.");
            // It draws itself, so a picture is all there is to go by.
            if (!call.Conversation.Pointed.Contains(at.Window.Handle))
                throw new ComputerException($"{at.App.Name} {Unknown}. Take a screenshot first, and click the place to type at by its x and y.");
        }

        /// <summary>
        /// Stop if a click would do what typing may not: put a text into a password field or a terminal, or take one out. An
        /// entry of an open menu may, a button that pastes, and any button of the pointer but the left one.
        /// </summary>
        /// <param name="element">What is meant; null when only the point is known.</param>
        private void MayClick(Call call, Aimed at, UiElement? element, (int X, int Y) point, PointerButton button, int clicks)
        {
            UiElement[] under = Under(at.Root, point);
            UiElement[] meant = element == null ? under : [.. under, element];
            if (button != PointerButton.Left || clicks > 1)
                MayPut(at, meant);
            if (button == PointerButton.Middle && !Tells(at.Root))
                MayWrite(call, at);
            foreach (UiElement one in meant)
                MayChoose(at, one);
        }

        /// <summary>Stop if any of these is where typing is refused.</summary>
        private static void MayPut(Aimed at, UiElement[] under)
        {
            if (under.Select(one => ComputerPolicy.RefuseTyping(at.App, one)).FirstOrDefault(reason => reason != null) is { } refusal)
                throw new ComputerException(refusal);
            // Some terminals tell only of the small field that takes their keys, and nothing of the area around it.
            if (at.Root != null && under.LastOrDefault()?.Role is null or "window" or "generic" or "canvas" or "img" or "document"
                && All(at.Root).FirstOrDefault(one => one.Is(ElementState.Terminal)) is { } terminal)
                throw new ComputerException(ComputerPolicy.RefuseTyping(at.App, terminal)!);
        }

        /// <summary>Stop if <paramref name="entry"/> would paste where typing is refused, or belongs to the menu of such a place.</summary>
        private static void MayChoose(Aimed at, UiElement entry)
        {
            // A page may have menus and buttons that are nothing but texts. The word in a longer text is no name of one.
            string name = entry.Name ?? entry.Value ?? "";
            bool pastes = (HasOwnAction(entry) || (entry.Role == "text" && name.Length <= 40)) && ComputerPolicy.Pastes().IsMatch(name);
            if (!pastes && !IsOpenEntry(entry))
                return;
            if (ComputerPolicy.RefuseTyping(at.App, at.Gets) is { } refusal)
                throw new ComputerException(refusal + (at.Menu ? " For anything else in the menu, close it with Escape and click elsewhere in the window first." : ""));
            if (pastes && at.Gets == null)
                throw new ComputerException($"{at.App.Name} does not tell what has the keyboard focus, and it could be a password field or a terminal, so nothing was pasted. "
                    + "Click the place to paste at first.");
        }

        private static UiElement[] Under(UiElement? root, (int X, int Y) point) =>
            root == null ? [] : All(root).Where(one => one.Bounds.Contains(point.X, point.Y)).ToArray();

        private string Click(Call call)
        {
            PointerButton button = call.String("button")?.ToLowerInvariant() switch
            {
                null or "left" => PointerButton.Left, "right" => PointerButton.Right, "middle" => PointerButton.Middle,
                { } other => throw new ComputerException($"There is no button '{other}': use left, right or middle."),
            };
            int clicks = call.Flag("doubleClick") ? 2 : 1;
            string verb = clicks == 2 ? "Double-clicked" : button == PointerButton.Left ? "Clicked" : $"Clicked with the {button.ToString().ToLowerInvariant()} button on";
            if (call.String("ref") is { } reference)
            {
                (DesktopApp app, DesktopWindow window, UiElement? element) = Target(call, reference, looking: false);
                if (element == null)
                    return Act(call, app, null, () => _desktop.Activate(app, window, call.Cancel)
                        ? "The window is in front now." : throw new ComputerException("The window could not be brought to the front."));
                if (element.Is(ElementState.Disabled))
                    throw new ComputerException($"{The(Named(element))} is disabled, so nothing was clicked. Something else has to be done first.");
                bool own = button == PointerButton.Left && clicks == 1 && HasOwnAction(element);
                return Act(call, app, window, () =>
                {
                    if (own && !_desktop.PointerFirst)
                    {
                        MayClick(call, Aim(call, app, window, front: false), element, element.Bounds.Center, button, clicks);
                        if (_desktop.Press(element.Handle, call.Cancel))
                            return $"{verb} {Named(element)}.";
                    }
                    Aimed at = Aim(call, app, window);
                    MayClick(call, at, element, element.Bounds.Center, button, clicks);
                    try
                    {
                        PointAndClick(call, at, Middle(element, at.Window), button, clicks);
                    }
                    // What the element itself offers does not depend on what covers it.
                    catch (ComputerException) when (own && _desktop.PointerFirst && _desktop.Press(element.Handle, call.Cancel)) { }
                    return $"{verb} {Named(element)}.";
                });
            }
            (DesktopApp pictured, DesktopWindow on, (int X, int Y) point) = PicturePoint(call, call.Number("x"), call.Number("y"));
            return Act(call, pictured, on, () =>
            {
                Aimed at = Aim(call, pictured, on);
                MayClick(call, at, null, point, button, clicks);
                PointAndClick(call, at, point, button, clicks);
                if (!Tells(at.Root))
                    call.Conversation.Pointed.Add(on.Handle);
                return $"{verb} the point.";
            });
        }

        private static bool HasOwnAction(UiElement element) => element.Role is "button" or "checkbox" or "radio" or "switch" or "link" or "menuitem"
            or "menuitemcheckbox" or "menuitemradio" or "tab" or "combobox";

        private static (int X, int Y) Middle(UiElement element, DesktopWindow window)
        {
            ScreenRect visible = element.Bounds.IsEmpty || element.Is(ElementState.Over) ? element.Bounds : element.Bounds.Intersect(window.Bounds);
            return visible.IsEmpty
                ? throw new ComputerException($"{The(Named(element))} is not on the part of the window that shows. Scroll to it and take a new snapshot.")
                : visible.Center;
        }

        private (DesktopApp App, DesktopWindow Window, (int X, int Y) Point) PicturePoint(Call call, double? x, double? y)
        {
            if (x == null || y == null)
                throw new ComputerException("Say what to click: the ref of an element in the snapshot, or x and y in the last screenshot.");
            if (call.Conversation.Picture is not { } picture)
                throw new ComputerException($"x and y are a point in the last screenshot, from 0 to {PointScale} across and down it. Call take_screenshot first, or use a ref.");
            if (x is < 0 or > PointScale || y is < 0 or > PointScale)
                throw new ComputerException($"x and y run from 0 to {PointScale} over the last screenshot, whatever its size in pixels; {x}, {y} is outside it.");
            DesktopApp? app = null;
            DesktopWindow window = Running(call).Select(one => (App: app = one, Window: one.Windows.FirstOrDefault(w => w.Handle.Equals(picture.Window.Handle))))
                .FirstOrDefault(pair => pair.Window != null).Window ?? throw new ComputerException("The window of the last screenshot is closed. Take a new one.");
            Use(call, app!, window, looking: false);
            ScreenRect then = picture.Window.Bounds, now = window.Bounds, area = picture.Area;
            if ((then.Width, then.Height) != (now.Width, now.Height))
                throw new ComputerException("The window has another size than in the last screenshot, so that point may be something else now. Take a new one.");
            return (app!, window, (now.X - then.X + area.X + (int)Math.Min(area.Width - 1, x.Value * area.Width / PointScale),
                now.Y - then.Y + area.Y + (int)Math.Min(area.Height - 1, y.Value * area.Height / PointScale)));
        }

        private void PointAndClick(Call call, Aimed at, (int X, int Y) point, PointerButton button, int clicks)
        {
            _desktop.MovePointer(point.X, point.Y);
            Reaches(call, at.App, at.Window, point);
            for (int click = 1; click <= clicks; click++)
                Hold(call, () => _desktop.Button(button, true, click), () => { }, () => _desktop.Button(button, false, click));
            // The menu that opens is for what was clicked. Around a terminal, that cannot be told.
            if (button != PointerButton.Right || at.Menu)
                return;
            if (Under(at.Root, point).LastOrDefault(one => one.Is(ElementState.Editable)) is { } field)
                _beforeMenu[at.Window.Handle] = field;
            else if (at.Root != null && All(at.Root).Any(one => one.Is(ElementState.Terminal)))
                _beforeMenu.Remove(at.Window.Handle);
        }

        // A key or button that is down comes up again whatever happens in between.
        private void Hold(Call call, Action press, Action during, Action release)
        {
            call.Cancel.ThrowIfCancellationRequested();
            try
            {
                press();
                during();
                // Programs that look at the keyboard or pointer now and then need to find it down.
                if (call.Cancel.WaitHandle.WaitOne(12))
                    throw new OperationCanceledException(call.Cancel);
            }
            finally
            {
                release();
            }
        }

        private void Reaches(Call call, DesktopApp app, DesktopWindow window, (int X, int Y) point)
        {
            (int Pid, object? Window)? at = null;
            // What is over it may be about to go: a menu that closes, the frame of a window that has just closed.
            for (int look = 0; look < 8; look++)
            {
                at = _desktop.At(point.X, point.Y);
                if (at is { } hit && hit.Pid == app.Pid && (hit.Window ?? window.Handle).Equals(window.Handle))
                    return;
                Pause(call);
            }
            string over = Running(call).SelectMany(one => one.Windows.Select(w => (App: one, Window: w))).Where(one => one.Window.Handle.Equals(at?.Window))
                .Select(one => The(one.App, one.Window)).FirstOrDefault("Another window");
            throw new ComputerException($"{over} covers that part of {app.Name}, so nothing was done. Close or move it if it is not needed any more, or tell the user.");
        }

        private string Type(Call call)
        {
            string text = call.Required("text", emptyAllowed: true);
            bool submit = call.Flag("submit"), named = call.String("ref") != null;
            DesktopApp app;
            DesktopWindow window;
            UiElement? element;
            Aimed? at = null;
            if (call.String("ref") is { } reference)
            {
                (app, window, element) = Target(call, reference, looking: false);
                if (element == null || !element.Is(ElementState.Editable | ElementState.Reachable | ElementState.Password) || element.Is(ElementState.Disabled))
                    throw new ComputerException($"{(element == null ? "A window" : The(Named(element)))} does not take text. Use the ref of a field, or click where to type and leave ref out.");
                if (ComputerPolicy.RefuseTyping(app, element) is { } refusal)
                    throw new ComputerException(refusal);
            }
            else
            {
                (app, window) = Target(call, looking: false);
                at = Aim(call, app, window);
                MayWrite(call, at);
                (app, window, element) = (at.App, at.Window, at.Focus);
            }
            bool field = element != null && element.Is(ElementState.Editable);
            bool line = field && !element!.Is(ElementState.MultiLine), replace = named && line;
            // The Enter a one-line field would get as its last character.
            if (line && text.EndsWith('\n'))
                (text, submit) = (text.TrimEnd('\r', '\n'), true);
            if (line && IsForm(element))
                text = text.ReplaceLineEndings(" ");
            return Act(call, app, window, () =>
            {
                if (at == null && !element!.Is(ElementState.Focused))
                    _desktop.Focus(element.Handle, call.Cancel);
                Insertion insertion = !field ? Insertion.Refused : text.Length == 0 && !replace ? Insertion.Done
                    : _unsure.Contains(element!.Handle) ? Insertion.Refused : _desktop.Insert(element.Handle, text, replace, call.Cancel);
                if (insertion == Insertion.Unconfirmed)
                {
                    _unsure.Add(element!.Handle);
                    return $"{app.Name} accepted the text for {Named(element)} but does not show it, so it was not typed a second time"
                        + (submit ? " and Enter was not pressed." : ".") + " Take a new snapshot to see whether it has come.";
                }
                if (insertion == Insertion.Refused)
                {
                    // The key would take what follows to the next field, which may be the one for a password.
                    if (IsForm(element) && text.Contains('\t'))
                        throw new ComputerException($"{app.Name} takes this text only as keystrokes, and a tab among them leaves the field. "
                            + "Nothing was typed: type into each field by its ref, or use spaces.");
                    at ??= AimAt(call, app, window, element!);
                    // A text takes the place of what a cell holds by itself, and the shortcut would select the whole table.
                    if (replace && IsForm(element))
                        Stroke(call, app, new KeyStroke(_desktop.ShortcutModifier, NamedKey.None, new Rune('a')));
                    if (text.Length > 0)
                        TypeKeys(call, app, text, element);
                    else if (replace)
                        Stroke(call, app, new KeyStroke(KeyModifiers.None, NamedKey.Delete));
                }
                int length = new StringInfo(text).LengthInTextElements;
                string typed = $"Typed {length} character{(length == 1 ? "" : "s")}{(element == null ? "" : " into " + Named(element))}";
                if (!submit)
                    return typed + ".";
                try
                {
                    Submit(call, app, window, element, typedKeys: insertion == Insertion.Refused);
                    return typed + " and pressed Enter.";
                }
                catch (ComputerException ex)
                {
                    return $"{typed}, but Enter was not pressed. {ex.Message}";
                }
            });
        }

        /// <summary>Press Enter where a text has just been put.</summary>
        /// <param name="typedKeys">Whether it was typed, so that the focus was there.</param>
        private void Submit(Call call, DesktopApp app, DesktopWindow window, UiElement? element, bool typedKeys)
        {
            Aimed at = element != null && !typedKeys ? AimAt(call, app, window, element) : Aim(call, app, window);
            bool has = element != null && Has(call, at, element, given: true);
            // What the element says of itself does when the program does not tell what has the focus.
            if (at.Focus != null || !has)
                MayWrite(call, at);
            // Typing may have moved the focus on, and Enter would press a button. The entry of a list that the field has opened is part of it.
            if (IsForm(element) && !has && at.Focus is { } focus && !focus.Is(ElementState.Editable) && focus.Role is not ("option" or "listitem" or "row" or "cell"))
                throw new ComputerException($"The keyboard focus has moved to {Named(focus)}.");
            Stroke(call, app, new KeyStroke(KeyModifiers.None, NamedKey.Enter));
        }

        /// <summary>The window in front with the keyboard focus in <paramref name="element"/>.</summary>
        private Aimed AimAt(Call call, DesktopApp app, DesktopWindow window, UiElement element)
        {
            Aimed at = Aim(call, app, window);
            // It is given in any case: what says that it has the focus may have lost it, as a browser's address to the page.
            if (!(_desktop.Focus(element.Handle, call.Cancel) ? Comes() : Has(call, at, element, given: false)))
            {
                PointAndClick(call, at, Middle(element, at.Window), PointerButton.Left, 1);
                if (!Comes())
                    throw new ComputerException($"{The(Named(element))} did not get the keyboard focus, so nothing was typed. Something in the window may cover it.");
            }
            if (at.Focus != null)
                MayWrite(call, at);
            return at;

            // It shows a moment after the program has taken it.
            bool Comes()
            {
                for (int look = 0; look < 10; look++)
                {
                    at = Aim(call, app, window);
                    if (!at.Answers)
                        throw new TimeoutException();
                    if (Has(call, at, element, given: true))
                        return true;
                    Pause(call);
                }
                return false;
            }
        }

        /// <summary>Whether <paramref name="element"/>, or a part of it, has the keyboard focus.</summary>
        /// <param name="given">Whether it was given it: a table keeps the focus for its cells, and does not tell which one has it. A page has it for
        /// nothing in it.</param>
        private bool Has(Call call, Aimed at, UiElement element, bool given)
        {
            if (at.Focus is { } focus && (focus.Handle.Equals(element.Handle) || IsIn(focus.Bounds, element.Bounds)
                || (given && element.Role == "cell" && focus.Role != "document" && IsIn(element.Bounds, focus.Bounds))))
                return true;
            return at.Answers && _desktop.Read(element.Handle, call.Cancel)?.Is(ElementState.Focused) == true;
        }

        private static bool IsIn(ScreenRect inner, ScreenRect outer) => !inner.IsEmpty && outer.Contains(inner.Center.X, inner.Center.Y)
            && inner.Width <= outer.Width && inner.Height <= outer.Height;

        /// <summary>Whether Enter may send it and Tab leaves it. In a table they go on to the next cell.</summary>
        private static bool IsForm(UiElement? element) => element?.Is(ElementState.Editable) == true && element.Role != "cell";

        /// <summary>Type a text as keystrokes where the focus is, its line breaks and tabs as the keys that make them.</summary>
        /// <param name="element">What has the focus; null when that is not known.</param>
        private void TypeKeys(Call call, DesktopApp app, string text, UiElement? element)
        {
            // Enter would send what a field holds so far. Shift+Enter does not, and in a longer text it is a new line as well.
            bool form = IsForm(element);
            text = text.ReplaceLineEndings("\n");
            for (int from = 0, to; from < text.Length; from = to + 1)
            {
                to = text.IndexOfAny(['\n', '\t'], from) is >= 0 and var key ? key : text.Length;
                if (to > from)
                    _desktop.TypeKeys(app, text[from..to], call.Cancel);
                if (to < text.Length)
                    Stroke(call, app, new KeyStroke(form ? KeyModifiers.Shift : KeyModifiers.None, text[to] == '\t' ? NamedKey.Tab : NamedKey.Enter));
                if (!form && to + 1 < text.Length)
                    element = AfterKey(call, app, element);
            }
        }

        /// <summary>What has the focus after a key that may have given it to another field or window, which shows a moment later.</summary>
        private UiElement? AfterKey(Call call, DesktopApp app, UiElement? before)
        {
            try
            {
                for (int look = 1; look <= 5; look++)
                {
                    Pause(call);
                    // One element is read much faster than the window, which the last look does in any case.
                    if (look < 5 && before != null && _desktop.Read(before.Handle, call.Cancel)?.Is(ElementState.Focused) == true)
                        continue;
                    DesktopApp now = Running(call).FirstOrDefault(one => one.Pid == app.Pid) ?? throw ComputerException.Displaced(app);
                    Use(call, now, now.Windows[0], looking: false);
                    UiElement? focused = Focused(call, now, now.Windows[0]);
                    if (focused == null)
                        MayWrite(call, Aim(call, now, now.Windows[0], front: false));
                    else if (ComputerPolicy.RefuseTyping(now, focused) is { } refusal)
                        throw new ComputerException(refusal);
                    else if (!focused.Handle.Equals(before?.Handle))
                        return focused;
                }
                return before;
            }
            catch (ComputerException ex)
            {
                throw new ComputerException("The text was typed up to a tab or line break and no further. " + ex.Message);
            }
        }

        private string PressKey(Call call)
        {
            KeyStroke stroke = KeyStroke.Parse(call.Required("key", emptyAllowed: true), _desktop.ShortcutModifier);
            if (ComputerPolicy.RefuseKey(stroke, _desktop.ShortcutModifier) is { } launcher)
                throw new ComputerException(launcher);
            (DesktopApp app, DesktopWindow window) = Target(call, looking: false);
            return Act(call, app, window, () =>
            {
                Aimed at = Aim(call, app, window);
                MayPress(call, at, stroke);
                Stroke(call, app, stroke);
                return $"Pressed {stroke}.";
            });
        }

        /// <summary>Stop unless the key may go where it would go now.</summary>
        private void MayPress(Call call, Aimed at, KeyStroke stroke)
        {
            if (at.Menu ? stroke.Key == NamedKey.Escape : stroke.Leaves && at.Gets?.Is(ElementState.Password) == true)
                return;
            if (ComputerPolicy.RefuseTyping(at.App, at.Gets) is { } refusal)
                // A shortcut could select what is in it, and copy that to where it can be read.
                throw new ComputerException(refusal + (at.Gets!.Is(ElementState.Password) ? " No key is pressed there but Enter, Tab and Escape." : ""));
            if (at.Menu && at.Focus is { Name: not null } entry && stroke.Key is NamedKey.Enter or NamedKey.Space)
                MayChoose(at, entry);
            else if (stroke.Writes || stroke.Confirms)
                MayWrite(call, at);
        }

        private void Stroke(Call call, DesktopApp app, KeyStroke stroke)
        {
            var modifiers = new Stack<KeyModifiers>(stroke.EachModifier().Reverse());
            void Next()
            {
                if (modifiers.TryPop(out KeyModifiers modifier))
                    Hold(call, () => _desktop.Key(app, new KeyStroke(modifier, NamedKey.None), true), Next,
                        () => _desktop.Key(app, new KeyStroke(modifier, NamedKey.None), false));
                else
                    Hold(call, () => _desktop.Key(app, stroke, true), () => { }, () => _desktop.Key(app, stroke, false));
            }
            Next();
        }

        private string Scroll(Call call)
        {
            string direction = call.Required("direction").ToLowerInvariant();
            int steps = (int)Math.Clamp(call.Number("amount") ?? DefaultScrollSteps, 1, MaxScrollSteps);
            (int right, int down) = direction switch
            {
                "up" => (0, -steps), "down" => (0, steps), "left" => (-steps, 0), "right" => (steps, 0),
                _ => throw new ComputerException($"There is no direction '{direction}': use up, down, left or right."),
            };
            DesktopApp app;
            DesktopWindow window;
            UiElement? element = null;
            if (call.String("ref") is { } reference)
                (app, window, element) = Target(call, reference, looking: true);
            else
                (app, window) = Target(call, looking: true);
            Describe(call, app, window);  // stops at the host's own page, and tells afterwards whether anything moved
            return Act(call, app, window, () =>
            {
                if (!window.Active)
                    (app, window) = ToFront(call, app, window, looking: true);
                (int X, int Y) point = element == null ? window.Bounds.Center : Middle(element, window);
                _desktop.MovePointer(point.X, point.Y);
                Reaches(call, app, window, point);
                _desktop.Wheel(right, down);
                return $"Scrolled {direction}{(element == null ? "" : " in " + Named(element))}.";
            });
        }

        private string Drag(Call call)
        {
            (DesktopApp app, DesktopWindow window, (int X, int Y) start) = End("start");
            (DesktopApp App, DesktopWindow Window, (int X, int Y) Point) end = End("end");
            return Act(call, app, window, () =>
            {
                Aimed at = Aim(call, app, window);
                Aimed to = end.Window.Handle.Equals(window.Handle) ? at : Aim(call, end.App, end.Window, front: false);
                MayPut(at, Under(at.Root, start));
                MayPut(to, Under(to.Root, end.Point));
                _desktop.MovePointer(start.X, start.Y);
                Reaches(call, app, window, start);
                Reaches(call, end.App, end.Window, end.Point);
                Hold(call, () => _desktop.Button(PointerButton.Left, true, 1), () =>
                {
                    const int Steps = 12;
                    for (int step = 1; step <= Steps; step++)
                    {
                        _desktop.MovePointer(start.X + (end.Point.X - start.X) * step / Steps, start.Y + (end.Point.Y - start.Y) * step / Steps);
                        if (call.Cancel.WaitHandle.WaitOne(20))
                            throw new OperationCanceledException(call.Cancel);
                    }
                }, () => _desktop.Button(PointerButton.Left, false, 1));
                return "Dragged.";
            });

            (DesktopApp, DesktopWindow, (int, int)) End(string which)
            {
                if (call.String(which + "Ref") is not { } reference)
                    return PicturePoint(call, call.Number(which + "X"), call.Number(which + "Y"));
                (DesktopApp on, DesktopWindow of, UiElement? element) = Target(call, reference, looking: false);
                return (on, of, element == null ? of.Bounds.Center : Middle(element, of));
            }
        }

        private static string Named(UiElement element)
        {
            string? name = SnapshotText.OneLine(element.Name) ?? (element.Role is "text" or "cell" ? SnapshotText.OneLine(element.Value) : null);
            return element.Role + (name == null ? "" : $" \"{(name.Length > 60 ? name[..60] + "..." : name)}\"");
        }

        private static string The(string text) => "The " + text;

        private static string The(DesktopApp app, DesktopWindow window) => SnapshotText.OneLine(window.Title) == null ? $"A window of {app.Name}" : The(Title(app, window));

        // ------------------------------------------------------------------ a call's arguments

        private sealed class Call(JsonElement arguments, string conversation, CancellationToken cancel)
        {
            public CancellationToken Cancel { get; } = cancel;

            public string ConversationName { get; } = conversation;

            /// <summary>What its conversation refers to; set when the call has its turn.</summary>
            public Conversation Conversation { get; set; } = null!;

            /// <summary>The program the call turned out to be about, for the log.</summary>
            public string? App { get; set; }

            private JsonElement Value(string name) =>
                arguments.ValueKind == JsonValueKind.Object && arguments.TryGetProperty(name, out JsonElement value) ? value : default;

            public string? String(string name)
            {
                JsonElement value = Value(name);
                string? text = value.ValueKind switch
                {
                    JsonValueKind.String => value.GetString(), JsonValueKind.Number => value.GetRawText(), _ => null,
                };
                return string.IsNullOrWhiteSpace(text) ? null : text;
            }

            public string Required(string name, bool emptyAllowed = false) =>
                Value(name) is { ValueKind: JsonValueKind.String } text && emptyAllowed ? text.GetString()!
                    : String(name) ?? throw new ComputerException($"'{name}' is missing.");

            public bool Flag(string name) => Value(name) is { } value
                && (value.ValueKind == JsonValueKind.True || (value.ValueKind == JsonValueKind.String && bool.TryParse(value.GetString(), out bool set) && set));

            public double? Number(string name) => Value(name) switch
            {
                { ValueKind: JsonValueKind.Number } number => number.GetDouble(),
                { ValueKind: JsonValueKind.String } text when double.TryParse(text.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed)
                    && !double.IsNaN(parsed) => parsed,
                _ => null,
            };
        }
    }
}
