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
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Sockets;
using System.Threading;
using TensorSharp.AgentHost.CodeExec;
using TensorSharp.AgentHost.Mcp;

namespace TensorSharp.AgentHost.Computer.Linux
{
    /// <summary>
    /// A desktop on X11: its windows from the window manager (EWMH), what they show from the accessibility bus
    /// (AT-SPI), pointer and keyboard through the XTEST extension, pictures from the X server.
    /// </summary>
    internal sealed class LinuxDesktop : IDesktop
    {
        private const byte ButtonPress = 4, ButtonRelease = 5, Motion = 6;

        // Without it, and without the accessibility bus in use when they start, Chromium and what is made with it
        // (Electron) tell nothing about their windows.
        private const string DescribeYourself = "--force-renderer-accessibility";

        private readonly DesktopEntries _entries = new();
        private X11Connection? _connection;
        private X11Keyboard? _keyboard;
        private byte _xtest;
        private AtSpi? _accessibility;

        // The buttons of the pointer that are down.
        private readonly HashSet<byte> _buttons = new();

        // Where each window was when the windows were last listed, whose it is, and when it was in the list for the first time.
        private readonly Dictionary<uint, ScreenRect> _places = new();
        private readonly Dictionary<uint, int> _clients = new();
        private readonly Dictionary<uint, long> _since = new();

        // The windows when they were last listed, the lowest one first.
        private uint[] _stack = [];

        public McpAccessNotice? Notice => null;

        public McpAccessNotice? PictureNotice => null;

        public void RequestAccess() { }

        public KeyModifiers ShortcutModifier => KeyModifiers.Control;

        /// <summary>Why this session's windows cannot be used; null when they can.</summary>
        public static string? Unavailable(Func<string, string?> environment) =>
            !string.IsNullOrEmpty(environment("WAYLAND_DISPLAY")) ? "this is a Wayland session, which does not let a program use the others; it works in an X11 session"
            : string.IsNullOrEmpty(environment("DISPLAY")) ? "there is no X11 desktop here (DISPLAY is not set)"
            : null;

        private X11Connection Display(CancellationToken cancellationToken)
        {
            if (_connection != null)
                return _connection;
            X11Connection connection = X11Connection.Open(Environment.GetEnvironmentVariable("DISPLAY")!, cancellationToken);
            _xtest = connection.Extension("XTEST", cancellationToken)
                ?? throw new ComputerException("This X server has no XTEST extension, so its pointer and keyboard cannot be used.");
            _keyboard = new X11Keyboard(connection, _xtest);
            return _connection = connection;
        }

        private AtSpi? Accessibility(CancellationToken cancellationToken)
        {
            if (_accessibility != null)
                return _accessibility;
            X11Connection x = Display(cancellationToken);
            string? advertised = X11Connection.Text(x.Ask(x.Property(x.Root, x.Atom("AT_SPI_BUS", cancellationToken)), cancellationToken));
            return _accessibility = AtSpi.Open(advertised?.TrimEnd('\0'), cancellationToken);
        }

        // The bus ends with the session, or when its service is started anew. What changes something is not tried again: it may have been done.
        private T? Accessible<T>(Func<AtSpi, T?> use, CancellationToken cancellationToken, bool changes = false)
        {
            for (int attempt = 0; ; attempt++)
            {
                try
                {
                    return Accessibility(cancellationToken) is { } bus ? use(bus) : default;
                }
                catch (Exception ex) when (ex is IOException or SocketException && attempt == 0 && !changes)
                {
                    _accessibility?.Dispose();
                    _accessibility = null;
                }
            }
        }

        public void Disconnect()
        {
            _accessibility?.Dispose();
            _connection?.Dispose();
            X11Keyboard? keyboard = _keyboard;
            (_accessibility, _connection, _keyboard) = (null, null, null);
            if (keyboard is not { Holds: true } && _buttons.Count == 0)
                return;
            // The server keeps down what a connection pressed that has broken. A new one can release it.
            try
            {
                Display(CancellationToken.None);
                if (keyboard != null)
                    _keyboard!.LetGoFor(keyboard);
                foreach (byte button in _buttons.ToArray())
                    Fake(ButtonRelease, button);
            }
            catch (Exception ex) when (ex is IOException or SocketException or TimeoutException or ComputerException)
            {
                _buttons.Clear();  // the display is gone, and its keyboard with it
            }
        }

        public void Dispose()
        {
            Disconnect();
            _connection?.Dispose();
            (_connection, _keyboard) = (null, null);
        }

        // ------------------------------------------------------------------ programs and windows

        public IReadOnlyList<DesktopApp> RunningApps(CancellationToken cancellationToken)
        {
            X11Connection x = Display(cancellationToken);
            uint Atom(string name) => x.Atom(name, cancellationToken);
            if (x.Keyboard(cancellationToken).Taken && (IsLocked(OnTop(cancellationToken)) || GnomeIsLocked(cancellationToken)))
                throw ComputerException.Locked();
            if (_keyboard!.ManyChanges)
            {
                // Until it has read the keyboard, windows that have closed are in its list, and their frames on the screen.
                x.AwaitManager(TimeSpan.FromSeconds(10), cancellationToken);
                _keyboard.ManyChanges = false;
            }
            XReply[] lists = x.AskAll(new[] { "_NET_CLIENT_LIST_STACKING", "_NET_CLIENT_LIST", "_NET_ACTIVE_WINDOW", "_NET_SUPPORTING_WM_CHECK" }
                .Select(name => x.Property(x.Root, Atom(name))).ToArray(), cancellationToken);
            if (X11Connection.Numbers(lists[3]).Length == 0)
                throw new ComputerException("No window manager that lists its windows (EWMH) runs on this display, so its programs cannot be told apart.");
            uint[] windows = X11Connection.Numbers(lists[0]) is { Length: > 0 } stacking ? stacking : X11Connection.Numbers(lists[1]);
            uint active = X11Connection.Numbers(lists[2]).FirstOrDefault();

            string[] properties = ["_NET_WM_NAME", "WM_NAME", "WM_CLASS", "_NET_WM_PID", "_NET_WM_WINDOW_TYPE", "_NET_WM_STATE", "_GTK_FRAME_EXTENTS"];
            const int Questions = 9;
            XReply[] answers = x.AskAll(windows.SelectMany(window => properties.Select(name => x.Property(window, Atom(name)))
                .Append(new XRequest(14).U32(window)).Append(new XRequest(40).U32(window, x.Root, 0))).ToArray(), cancellationToken);
            uint dock = Atom("_NET_WM_WINDOW_TYPE_DOCK"), desktop = Atom("_NET_WM_WINDOW_TYPE_DESKTOP"), hidden = Atom("_NET_WM_STATE_HIDDEN");
            Dictionary<uint, int> processes = Processes(windows, cancellationToken);

            _stack = windows;
            _places.Clear();
            _clients.Clear();
            foreach (uint closed in _since.Keys.Except(windows).ToArray())
                _since.Remove(closed);
            var found = new List<(int Pid, string[] Class, DesktopWindow Window)>();
            for (int i = windows.Length - 1; i >= 0; i--)
            {
                ReadOnlySpan<XReply> about = answers.AsSpan(i * Questions, Questions);
                if (!about[7].Ok || !about[8].Ok || X11Connection.Numbers(about[4]) is { Length: > 0 } types && (types[0] == dock || types[0] == desktop))
                    continue;
                var place = new ScreenRect(about[8].I16(12), about[8].I16(14), about[7].U16(16), about[7].U16(18));
                // The shadow a program draws around its own window is not part of what it shows.
                if (X11Connection.Numbers(about[6]) is [var left, var right, var top, var bottom])
                    place = new ScreenRect(place.X + (int)left, place.Y + (int)top, place.Width - (int)(left + right), place.Height - (int)(top + bottom));
                int pid = processes.TryGetValue(Client(windows[i]), out int process) ? process
                    : X11Connection.Numbers(about[3]) is [var own, ..] ? (int)own : -(int)(Client(windows[i]) >> 16);
                _places[windows[i]] = place;
                _since.TryAdd(windows[i], Environment.TickCount64);
                _clients[Client(windows[i])] = pid;
                found.Add((pid, Classes(about[2]), new DesktopWindow(windows[i], X11Connection.Text(about[0]) ?? X11Connection.Text(about[1]) ?? "", place,
                    windows[i] == active, X11Connection.Numbers(about[5]).Contains(hidden))));
            }
            // The list is from the top of the stack down. The active window counts as the front one even under a window that stays on top.
            return found.OrderByDescending(one => one.Window.Active).ThenBy(one => one.Window.Minimized).GroupBy(one => one.Pid)
                .Select(group => App(group.Key, group.SelectMany(one => one.Class).Distinct().ToArray(), group.Select(one => one.Window).ToArray())).ToArray();
        }

        private static string[] Classes(XReply property) => (X11Connection.Text(property) ?? "").Split('\0', StringSplitOptions.RemoveEmptyEntries);

        // The windows put on top of all without the window manager, each with its program, the highest one first: a menu, a note, a
        // launcher, or what locks the screen.
        private DesktopApp[] OnTop(CancellationToken cancellationToken)
        {
            X11Connection x = _connection!;
            // Compositors draw on a window of the server's own, and window managers have some at the edges of the screen.
            uint manager = X11Connection.Numbers(x.Ask(x.Property(x.Root, x.Atom("_NET_SUPPORTING_WM_CHECK", cancellationToken)), cancellationToken)).FirstOrDefault();
            uint[] windows = x.Unmanaged(cancellationToken).Where(one => Client(one) != 0 && Client(one) != Client(manager)).ToArray();
            Dictionary<uint, int> processes = Processes(windows, cancellationToken);
            uint name = x.Atom("WM_CLASS", cancellationToken);
            XReply[] about = x.AskAll(windows.SelectMany(window => new[] { x.Property(window, name), new XRequest(14).U32(window) }).ToArray(), cancellationToken);
            return windows.Select((window, i) => App(processes.GetValueOrDefault(Client(window)), Classes(about[i * 2]), [new DesktopWindow(window, "",
                about[i * 2 + 1] is { Ok: true } place ? new ScreenRect(place.I16(12), place.I16(14), place.U16(16), place.U16(18)) : default, true)])).ToArray();
        }

        // Something else, such as a note, may be over the window that locks the screen.
        internal static bool IsLocked(DesktopApp[] top) => top.Any(ComputerPolicy.IsLocker) || (top is [var first, ..] && ComputerPolicy.IsSystemDialog(first));

        public IReadOnlyList<(DesktopApp App, DesktopWindow Window)> Above(DesktopApp app, DesktopWindow window, ScreenRect area, CancellationToken cancellationToken)
        {
            IReadOnlyList<DesktopApp> apps = RunningApps(cancellationToken);
            uint[] higher = _stack.SkipWhile(one => one != (uint)window.Handle).Skip(1).ToArray();
            return OnTop(cancellationToken).Select(one => (App: one with { Windows = [] }, Window: one.Windows[0]))
                .Concat(apps.SelectMany(one => one.Windows.Where(over => !over.Minimized && higher.Contains((uint)over.Handle)).Select(over => (App: one, Window: over))))
                .Where(one => !one.Window.Bounds.Intersect(area).IsEmpty).ToArray();
        }

        // GNOME's lock takes the keyboard without a window of its own.
        private static bool GnomeIsLocked(CancellationToken cancellationToken)
        {
            const string Lock = "org.gnome.ScreenSaver", Bus = "org.freedesktop.DBus";
            try
            {
                using DBusConnection bus = DBusConnection.Session(cancellationToken);
                // Asked without being there, it would be started.
                return bus.Call(new DBusCall(Bus, "/org/freedesktop/DBus", Bus, "NameHasOwner", "s", body => body.String(Lock)),
                        TimeSpan.FromSeconds(1), cancellationToken).AsNumber() == 1
                    && bus.Call(new DBusCall(Lock, "/org/gnome/ScreenSaver", Lock, "GetActive"), TimeSpan.FromSeconds(1), cancellationToken).AsNumber() == 1;
            }
            catch (Exception ex) when (ex is IOException or SocketException or TimeoutException)
            {
                return false;
            }
        }

        // Every connection to the X server has its own range of numbers for what it makes.
        private uint Client(uint window) => window & ~_connection!.ResourceMask;

        // The processes the windows belong to, as the X server knows them: a program in a container gives another number itself.
        private Dictionary<uint, int> Processes(IEnumerable<uint> windows, CancellationToken cancellationToken)
        {
            var processes = new Dictionary<uint, int>();
            X11Connection x = _connection!;
            uint[] clients = windows.Select(Client).Distinct().ToArray();
            if (clients.Length == 0 || x.Extension("X-Resource", cancellationToken) is not { } resources)
                return processes;
            const uint LocalPid = 2;
            var request = new XRequest(resources, 4).U32((uint)clients.Length);
            foreach (uint client in clients)
                request.U32(client, LocalPid);
            XReply reply = x.Ask(request, cancellationToken);
            for (int i = 0, at = 32; reply.Ok && i < reply.U32(8); i++)
            {
                uint client = reply.U32(at), bytes = reply.U32(at + 8);
                if (bytes >= 4 && reply.U32(at + 12) is > 0 and var pid)
                    processes[client] = (int)pid;
                at += 12 + (int)bytes;
            }
            return processes;
        }

        private DesktopApp App(int pid, string[] classes, DesktopWindow[] windows)
        {
            string? program = null;
            try
            {
                program = pid > 0 ? Path.GetFileName(File.ResolveLinkTarget($"/proc/{pid}/exe", returnFinalTarget: false)?.FullName) : null;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                program = OfAnotherUser(pid);
            }
            string[] names = program == null ? classes : [.. classes, program];
            IReadOnlyList<DesktopEntry> entries = _entries.All();
            DesktopEntry? entry = entries.FirstOrDefault(one => Named(one.WindowClass))
                ?? entries.FirstOrDefault(one => Named(one.Id) || Named(one.Id[(one.Id.LastIndexOf('.') + 1)..]))
                ?? entries.Where(one => Named(one.Program)).MinBy(one => one.Arguments);
            string name = entry?.Name ?? classes.LastOrDefault() ?? program ?? SnapshotText.OneLine(windows[0].Title) ?? "unknown";
            return new DesktopApp(name, pid, entry == null ? names : [.. names, entry.Id, entry.Program, .. entry.Names], windows);

            bool Named(string? of) => of != null && names.Contains(of, StringComparer.OrdinalIgnoreCase);

            // Some programs that lock the screen run as another user, whose processes tell only what they are called.
            static string? OfAnotherUser(int process)
            {
                try
                {
                    return File.ReadAllText($"/proc/{process}/comm").TrimEnd('\n');
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    return null;  // it has just ended
                }
            }
        }

        public IReadOnlyList<InstalledApp> InstalledApps(CancellationToken cancellationToken) =>
            _entries.All().OrderBy(entry => entry.Arguments).Select(entry => new InstalledApp(entry.Name,
                [entry.Id, entry.Program, .. entry.WindowClass == null ? [] : new[] { entry.WindowClass }, .. entry.Names], entry, entry.Terminal, entry.FileManager)).ToArray();

        public void Open(InstalledApp app, string? file, CancellationToken cancellationToken)
        {
            // Qt asks only once, when a program starts, whether anything reads its windows.
            Accessible(bus => bus, cancellationToken);
            CloseMenus(cancellationToken);
            var entry = (DesktopEntry)app.Handle;
            List<string> command = entry.Command(file);
            if (DesktopEntries.Resolve(command[entry.ProgramIndex]) is not { } program)
                throw new ComputerException($"{app.Name} is in the menu, but its program '{command[entry.ProgramIndex]}' is not installed.");
            if (IsChromium(program))
                command.Insert(entry.ProgramIndex + 1, DescribeYourself);
            using var started = new ManualResetEventSlim();
            var request = new SpawnRequest
            {
                // The program gets a session of its own, so that it does not end with this process. What is left of
                // the shell's process group ends with the shell, which therefore stays until the program has left it.
                FileName = "/bin/sh",
                Arguments = ["-c", "setsid sh -c 'echo; exec \"$@\" >/dev/null 2>&1' sh \"$@\" </dev/null & read -r end", "sh", .. command],
                WorkingDirectory = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                Environment = Environment.GetEnvironmentVariables().Cast<DictionaryEntry>().ToDictionary(pair => (string)pair.Key, pair => (string?)pair.Value ?? ""),
                KeepStandardInputOpen = true,
                OnStdoutLine = _ => started.Set(),
            };
            if (!SpawnedProcess.TryStart(request, out SpawnedProcess? process, out string error))
                throw new ComputerException($"{app.Name} could not be started: {error}");
            using (process)
                started.Wait(5000, cancellationToken);
        }

        // Chromium, and the programs made with it, describe their windows only when they are told to at the start.
        private static bool IsChromium(string program)
        {
            string directory = Path.GetDirectoryName(program)!, name = Path.GetFileName(program);
            return new[] { directory, Path.GetDirectoryName(directory) ?? directory }.Any(place => File.Exists(Path.Combine(place, "chrome_100_percent.pak")))
                || new[] { "chromium", "google-chrome", "microsoft-edge", "brave", "vivaldi", "opera" }.Any(browser => name.StartsWith(browser, StringComparison.Ordinal));
        }

        public string? Unreadable(DesktopApp app)
        {
            if (_accessibility == null)
                return "this session has no accessibility bus, through which windows are read; the package at-spi2-core provides it";
            try
            {
                return app.Pid > 0 && File.ResolveLinkTarget($"/proc/{app.Pid}/exe", returnFinalTarget: false) is { } program && IsChromium(program.FullName)
                    ? $"{app.Name} describes its windows only when it is started with {DescribeYourself}, as open_app does; ask the user whether you may close it and open it again"
                    : null;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        }

        public bool Activate(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken)
        {
            const uint SubstructureRedirectAndNotify = 1 << 20 | 1 << 19, FromTaskbar = 2;
            X11Connection x = Display(cancellationToken);
            uint id = (uint)window.Handle, property = x.Atom("_NET_ACTIVE_WINDOW", cancellationToken);
            bool IsActive() => X11Connection.Numbers(x.Ask(x.Property(x.Root, property), cancellationToken)) is [var active, ..] && active == id;
            if (!IsActive())
                CloseMenus(cancellationToken);
            // As a taskbar asks: window managers do that without their rules against windows that push themselves to the front.
            x.SendMessage(x.Root, SubstructureRedirectAndNotify, id, property, FromTaskbar);
            for (var clock = Stopwatch.StartNew(); clock.ElapsedMilliseconds < 3000;)
            {
                if (IsActive())
                {
                    x.Ping(id, TimeSpan.FromMilliseconds(500), cancellationToken);
                    return true;
                }
                cancellationToken.WaitHandle.WaitOne(20);
            }
            return false;
        }

        // An open menu keeps the keyboard and the pointer to itself, even when a window of another program comes to the front. By
        // hand nobody gets there, because the click on that window closes the menu. Here Escape does, once for each submenu.
        private void CloseMenus(CancellationToken cancellationToken)
        {
            X11Connection x = Display(cancellationToken);
            var escape = new KeyStroke(KeyModifiers.None, NamedKey.Escape);
            object? menu = null;
            for (int closed = 0; closed < 8; closed++)
            {
                (uint focus, bool taken) = x.Keyboard(cancellationToken);
                if (!taken || OnTop(cancellationToken) is not [{ Windows: [var top] } app, ..] || top.Handle.Equals(menu)
                    || Client((uint)top.Handle) != Client(focus) || ComputerPolicy.Refusal(app, null, looking: false) != null)
                    return;
                menu = top.Handle;
                _keyboard!.Press(escape, CancellationToken.None);
                _keyboard.Release(escape, focus);
                for (var clock = Stopwatch.StartNew(); clock.ElapsedMilliseconds < 500 && x.Unmanaged(cancellationToken).Contains((uint)menu);)
                    cancellationToken.WaitHandle.WaitOne(20);
            }
        }

        // ------------------------------------------------------------------ reading and accessibility's own actions

        public UiElement? Read(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken) =>
            Accessible(bus => bus.Read(app.Pid, window, app.Windows, cancellationToken), cancellationToken);

        public UiElement? Read(object element, CancellationToken cancellationToken)
        {
            var target = (AtSpiObject)element;
            return _places.TryGetValue(target.Window, out ScreenRect place)
                ? Accessible(bus => bus.Read(target, place, cancellationToken), cancellationToken)
                : null;
        }

        public UiElement? Focused(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken) =>
            Accessible(bus => bus.Focused(app.Pid, window, app.Windows, cancellationToken), cancellationToken);

        // An action that opens a dialog keeps a GTK 3 program from answering accessibility for as long as the dialog is open.
        public bool PointerFirst => true;

        public bool Press(object element, CancellationToken cancellationToken) =>
            Accessible(bus => bus.Press((AtSpiObject)element, cancellationToken), cancellationToken, changes: true);

        public bool Focus(object element, CancellationToken cancellationToken) =>
            Accessible(bus => bus.Focus((AtSpiObject)element, cancellationToken), cancellationToken);

        public Insertion Insert(object element, string text, bool replace, CancellationToken cancellationToken) =>
            Accessible(bus => bus.Insert((AtSpiObject)element, text, replace, cancellationToken), cancellationToken, changes: true);

        // ------------------------------------------------------------------ pointer, keyboard, pictures

        public (int Pid, object? Window)? At(int pointX, int pointY)
        {
            X11Connection x = Display(CancellationToken.None);
            var path = new List<uint>();
            for (uint window = x.Root; window != 0 && path.Count < 32;)
            {
                XReply at = x.Ask(new XRequest(40).U32(x.Root, window).U16(pointX, pointY), CancellationToken.None);
                window = at.Ok ? at.U32(8) : 0;
                if (window != 0)
                    path.Add(window);
            }
            if (path.Count == 0)
                return null;
            // Window managers put a frame around a program's window, and some a window over it that takes no input.
            uint listed = path.FirstOrDefault(_places.ContainsKey);
            // Until GNOME's shows a new window, up to 0.3 s after it is listed, it gives a click there to the one below.
            if (listed != 0 && Environment.TickCount64 - _since[listed] < 500)
                return null;
            foreach (uint window in path)
                if (_clients.TryGetValue(Client(window), out int pid))
                    return (pid, listed == 0 ? null : listed);
            return (Processes([path[^1]], CancellationToken.None).Values.FirstOrDefault(-1), listed == 0 ? null : listed);
        }

        public void MovePointer(int pointX, int pointY)
        {
            X11Connection x = Display(CancellationToken.None);
            x.Tell(X11Keyboard.FakeInput(_xtest, Motion, 0, x.Root, pointX, pointY));
            x.Sync(CancellationToken.None);
        }

        public void Button(PointerButton button, bool down, int clicks) =>
            Fake(down ? ButtonPress : ButtonRelease, button switch { PointerButton.Middle => 2, PointerButton.Right => 3, _ => 1 });

        public void Wheel(int stepsRight, int stepsDown)
        {
            // The wheel is four more buttons.
            byte button = stepsDown < 0 ? (byte)4 : stepsDown > 0 ? (byte)5 : stepsRight < 0 ? (byte)6 : (byte)7;
            for (int step = 0; step < Math.Max(Math.Abs(stepsDown), Math.Abs(stepsRight)); step++)
            {
                Fake(ButtonPress, button);
                Fake(ButtonRelease, button);
                Thread.Sleep(10);  // Chromium makes one step of those that come together, and cuts a large one short
            }
        }

        private void Fake(byte type, byte detail)
        {
            X11Connection x = Display(CancellationToken.None);
            if (type == ButtonPress)
                _buttons.Add(detail);
            x.Tell(X11Keyboard.FakeInput(_xtest, type, detail, 0, 0, 0));
            x.Sync(CancellationToken.None);
            if (type == ButtonRelease)
                _buttons.Remove(detail);
        }

        public void Key(DesktopApp app, KeyStroke stroke, bool down)
        {
            Display(CancellationToken.None);
            if (down)
            {
                // Once a modifier is down, the window manager may have the keyboard, for its shortcuts.
                if (!_keyboard!.IsDown)
                    StillInFront(app, CancellationToken.None);
                _keyboard.Press(stroke, CancellationToken.None);
            }
            else
                _keyboard!.Release(stroke, (uint)app.Windows[0].Handle);
        }

        public void TypeKeys(DesktopApp app, string text, CancellationToken cancellationToken)
        {
            Display(cancellationToken);
            _keyboard!.Type(text, (uint)app.Windows[0].Handle, () => StillInFront(app, cancellationToken), cancellationToken);
        }

        // Keys go to whatever has the keyboard, and that may have changed a moment ago.
        private void StillInFront(DesktopApp app, CancellationToken cancellationToken)
        {
            uint own = Client((uint)app.Windows[0].Handle);
            (uint focus, bool taken) = _connection!.Keyboard(cancellationToken);
            if (Client(focus) != own)
                throw ComputerException.Displaced(app);
            if (!taken)
                return;
            // The program itself takes it for a menu of its own, which is on top then. Any other window there is another program's.
            DesktopApp[] top = OnTop(cancellationToken);
            if (IsLocked(top))
                throw ComputerException.Locked();
            if (top.Length == 0 || Client((uint)top[0].Windows[0].Handle) != own)
                throw ComputerException.Displaced(app, top.FirstOrDefault());
        }

        public (Picture Picture, ScreenRect Area) Capture(DesktopApp app, DesktopWindow window, ScreenRect area, CancellationToken cancellationToken)
        {
            X11Connection x = Display(cancellationToken);
            area = area.Intersect(x.Screen);
            if (area.IsEmpty)
                throw new ComputerException($"The window of {app.Name} is not on the screen.");
            const byte AllBitsOfEachPixel = 2;
            XReply image = x.Ask(new XRequest(73, AllBitsOfEachPixel).U32(x.Root).U16(area.X, area.Y, area.Width, area.Height).U32(uint.MaxValue), cancellationToken);
            if (!image.Ok)
                throw new ComputerException("The X server gave no picture of the screen.");
            return (Pixels(image.Data!.AsSpan(32), area.Width, area.Height, x.Pixels), area);
        }

        /// <summary>An image of the X server, whose colors are bit fields of 16, 24 or 32 bits, as a picture.</summary>
        internal static Picture Pixels(ReadOnlySpan<byte> data, int width, int height, (int BitsPerPixel, int RowAlignment, uint Red, uint Green, uint Blue) format)
        {
            int size = format.BitsPerPixel / 8, stride = (width * size + format.RowAlignment - 1) / format.RowAlignment * format.RowAlignment;
            var rgb = new byte[width * height * 3];
            (uint red, uint green, uint blue) = (format.Red, format.Green, format.Blue);
            for (int y = 0, to = 0; y < height; y++)
                for (int at = y * stride, end = at + width * size; at < end; at += size)
                {
                    uint pixel = 0;
                    for (int i = 0; i < size; i++)
                        pixel |= (uint)data[at + i] << (8 * i);
                    rgb[to++] = Level(pixel, red);
                    rgb[to++] = Level(pixel, green);
                    rgb[to++] = Level(pixel, blue);
                }
            return new Picture(width, height, rgb);
        }

        private static byte Level(uint pixel, uint mask)
        {
            int shift = System.Numerics.BitOperations.TrailingZeroCount(mask);
            uint value = (pixel & mask) >> shift, most = mask >> shift;
            return most == 255 ? (byte)value : (byte)(value * 255 / most);
        }
    }
}
