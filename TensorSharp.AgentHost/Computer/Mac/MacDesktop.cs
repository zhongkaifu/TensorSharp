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
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using TensorSharp.AgentHost.Mcp;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>
    /// The desktop of a Mac: its windows from the window server, what they show and do from the accessibility
    /// interface, pointer and keyboard as Quartz events. It needs nothing of AppKit, so it is the same in the server's
    /// process and in the Mac Catalyst app.
    /// </summary>
    internal sealed unsafe class MacDesktop : IDesktop
    {
        // Windows are on layers: programs' on 0 and a few above, then the Dock and the menu bar, menus on 101, dialogs of the system's
        // anywhere, and the pointer over all of them.
        private const int TopOfWindows = 19, MenuLayer = 101, PointerLayer = 2147483630;

        // How long programs may take to answer: for what they show, for which windows they have, and how long one that did not is left alone.
        private const double Patience = 3, ListPatience = 0.5;
        private static readonly TimeSpan Silence = TimeSpan.FromSeconds(10);

        // How long the user has to answer the question macOS asks when they have chosen to be asked first.
        private static readonly TimeSpan AnswerTime = TimeSpan.FromSeconds(30);

        /// <summary>A window as the window server lists it.</summary>
        private sealed record Listed(uint Number, int Pid, string Owner, string? Title, int Layer, ScreenRect Bounds)
        {
            public bool IsProgram => Layer is >= 0 and <= TopOfWindows;
        }

        private readonly MacEvents _events = new();

        // As the programs were last listed: their windows on the screen from the front to the back, and the elements of the
        // ones that could be asked.
        private Listed[] _screen = [];
        private Dictionary<uint, MacElement> _windows = new();

        private readonly Dictionary<int, DateTime> _silent = new();
        private readonly Dictionary<int, DateTime> _refused = new();
        private readonly HashSet<int> _told = new();
        private readonly List<MacElement> _enhanced = new();

        public MacDesktop() => MacElement.SetPatience(Patience);

        public McpAccessNotice? Notice => MacPermission.Notice;

        public McpAccessNotice? PictureNotice => MacPermission.PictureNotice;

        public void RequestAccess() => MacPermission.Ask();

        public KeyModifiers ShortcutModifier => KeyModifiers.Command;

        public void Disconnect() { }

        public void Dispose()
        {
            foreach (MacElement program in _enhanced)
                Try(() => program.Set("AXEnhancedUserInterface", false));
        }

        private static T? Try<T>(Func<T> ask)
        {
            try
            {
                return ask();
            }
            catch (Exception ex) when (ex is TimeoutException or AxRefusedException)
            {
                return default;
            }
        }

        // ------------------------------------------------------------------ programs and windows

        public IReadOnlyList<DesktopApp> RunningApps(CancellationToken cancellationToken)
        {
            RefuseLockedScreen();
            _screen = Screen();
            int front = MacNative.FrontProcess();
            int[] running = _screen.Where(window => window.IsProgram).Select(window => window.Pid).Distinct().ToArray();
            bool all = MacPermission.Allows(null);
            var windows = new Dictionary<uint, MacElement>();
            var apps = new List<DesktopApp>();
            foreach (int pid in running.OrderByDescending(pid => pid == front))
            {
                cancellationToken.ThrowIfCancellationRequested();
                MacPrograms.Bundle program = About(pid);
                // Of one that cannot be asked, what the window server knows.
                DesktopWindow[] own = (Ask(pid, program, all) ? Windows(pid, pid == front, windows) : null)
                    ?? _screen.Where(window => window.Pid == pid && window.IsProgram && window.Bounds is { Width: > 40, Height: > 40 })
                        .Select((window, i) => new DesktopWindow(window.Number, window.Title ?? "", window.Bounds, pid == front && i == 0)).ToArray();
                if (own.Length > 0)
                    apps.Add(new DesktopApp(program.Name, pid, program.Ids, own));
            }
            _windows = windows;
            return apps;
        }

        // Whether to ask a program for its windows. Where the user is asked for each program, a mere list must not make the system ask about all of them.
        private bool Ask(int pid, MacPrograms.Bundle program, bool all) => pid != Environment.ProcessId && (all || (MacPermission.IsPerProgram
            && program.Identifier != null && MacPermission.Allows(program.Identifier))) && !(_silent.TryGetValue(pid, out DateTime since) && DateTime.UtcNow - since < Silence);

        // Null when it does not say.
        private DesktopWindow[]? Windows(int pid, bool front, Dictionary<uint, MacElement> elements)
        {
            var found = new List<(DesktopWindow Window, int Order)>();
            try
            {
                MacElement program = MacElement.Application(pid);
                MacElement.SetPatience(ListPatience, program);
                MacElement? active = FocusedWindow(program);
                foreach (MacElement window in program.List("AXWindows", 0, 100).Cast<MacElement>())
                {
                    MacElement.SetPatience(ListPatience, window);
                    object?[] facts = window.Get("AXRole", "AXSubrole", "AXTitle", "AXPosition", "AXSize", "AXMinimized");
                    if (facts[0] is not "AXWindow" || facts[3] is not CGPoint at || facts[4] is not CGSize size)
                        continue;
                    string title = facts[2] as string ?? "";
                    bool minimized = facts[5] is true, focused = window.Equals(active);
                    ScreenRect bounds = new CGRect(at.X, at.Y, size.Width, size.Height).Rounded;
                    uint? number = window.WindowNumber ?? _screen.FirstOrDefault(one => one.Pid == pid && one.Bounds == bounds)?.Number;
                    int order = Array.FindIndex(_screen, one => one.Number == number);
                    // Not a window to work with: on another desktop, or a bubble of the program's own.
                    if (number is not { } known || (order < 0 && !minimized) || (facts[1] is "AXUnknown" && title.Length == 0 && !focused) || !elements.TryAdd(known, window))
                        continue;
                    MacElement.SetPatience(0, window);
                    found.Add((new DesktopWindow(known, title, bounds, front && focused, minimized), minimized ? int.MaxValue : focused ? -1 : order));
                }
                return found.OrderBy(one => one.Order).Select(one => one.Window).ToArray();
            }
            catch (TimeoutException)
            {
                _silent[pid] = DateTime.UtcNow;
                return null;
            }
            catch (AxRefusedException)
            {
                return null;
            }
        }

        // The window with the keyboard focus, which a sheet on it may have.
        private static MacElement? FocusedWindow(MacElement program)
        {
            object?[] about = program.Get("AXFocusedWindow", "AXMainWindow");
            var window = (about[0] ?? about[1]) as MacElement;
            for (int steps = 0; window != null && steps < 100 && window.Get("AXRole", "AXParent") is [string role and not "AXWindow", var parent]; steps++)
                window = role == "AXApplication" ? null : parent as MacElement;
            return window;
        }

        private static Listed[] Screen()
        {
            const uint OnScreenOnly = 1, WithoutDesktop = 1 << 4;
            var windows = MacNative.Take(MacNative.CGWindowListCopyWindowInfo(OnScreenOnly | WithoutDesktop, 0)) as object?[] ?? [];
            return windows.OfType<Dictionary<string, object?>>().Where(one => one.GetValueOrDefault("kCGWindowAlpha") is not 0.0).Select(one =>
            {
                double Number(string key, Dictionary<string, object?>? of = null) => (of ?? one).GetValueOrDefault(key) as double? ?? 0;
                var place = one.GetValueOrDefault("kCGWindowBounds") as Dictionary<string, object?> ?? [];
                return new Listed((uint)Number("kCGWindowNumber"), (int)Number("kCGWindowOwnerPID"), one.GetValueOrDefault("kCGWindowOwnerName") as string ?? "",
                    one.GetValueOrDefault("kCGWindowName") as string, (int)Number("kCGWindowLayer"),
                    new CGRect(Number("X", place), Number("Y", place), Number("Width", place), Number("Height", place)).Rounded);
            }).ToArray();
        }

        private static Dictionary<string, object?> Session() =>
            MacNative.Take(MacNative.CGSessionCopyCurrentDictionary()) as Dictionary<string, object?> ?? [];

        private static void RefuseLockedScreen()
        {
            Dictionary<string, object?> session = Session();
            if (session.GetValueOrDefault("CGSSessionScreenIsLocked") is true)
                throw ComputerException.Locked();
            if (session.GetValueOrDefault("kCGSSessionOnConsoleKey") is not true)
                throw new ComputerException("The screen does not show this user's desktop now. Ask the user to log in to it.");
        }

        private MacPrograms.Bundle About(int pid)
        {
            string? path = MacPrograms.PathOf(pid);
            string name = _screen.FirstOrDefault(window => window.Pid == pid)?.Owner is { Length: > 0 } owner ? owner : Path.GetFileName(path) ?? "A program";
            string[] names = path == null ? [name] : [name, Path.GetFileName(path)];
            return path != null && MacPrograms.BundleOf(path) is { } bundle && MacPrograms.About(bundle) is var about
                ? about with { Ids = about.Ids.Concat(names).Distinct().ToArray() } : new MacPrograms.Bundle(name, null, names);
        }

        private DesktopApp Program(int pid)
        {
            MacPrograms.Bundle about = About(pid);
            return new DesktopApp(about.Name, pid, about.Ids, []);
        }

        // What is only for the user may show itself in another program's window: the system's sheets to sign in and to pay.
        private string? Refusal(int pid) => ComputerPolicy.Refusal(Program(pid), null, looking: true);

        public IReadOnlyList<InstalledApp> InstalledApps(CancellationToken cancellationToken) => MacPrograms.Installed();

        public void Open(InstalledApp app, string? file, CancellationToken cancellationToken) => MacPrograms.Open((string)app.Handle, file, cancellationToken);

        public bool Activate(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken) => Using(app.Pid, () =>
        {
            MacElement program = MacElement.Application(app.Pid);
            MacElement? element = Element(app, window);
            if (window.Minimized)
                element?.Set("AXMinimized", false);
            element?.Perform("AXRaise");
            element?.Set("AXMain", true);
            program.Set("AXFrontmost", true);
            // Palettes stay over the other windows without the focus.
            bool palette = element?.Get("AXSubrole") is "AXFloatingWindow" or "AXSystemFloatingWindow", opened = false;
            for (var clock = Stopwatch.StartNew(); clock.ElapsedMilliseconds < 3000;)
            {
                bool front = MacNative.FrontProcess() == app.Pid;
                if (front && (element == null || palette || FocusedWindow(program) is not { } focused || focused.Equals(element)))
                    return true;
                // What a click in the Dock does is let through when a program's own request is not.
                if (!front && !opened && clock.ElapsedMilliseconds > 700 && MacPrograms.PathOf(app.Pid) is { } path && MacPrograms.BundleOf(path) is { } bundle)
                {
                    opened = true;
                    MacPrograms.Open(bundle, null, cancellationToken);
                }
                if (cancellationToken.WaitHandle.WaitOne(20))
                    throw new OperationCanceledException(cancellationToken);
            }
            return false;
        }, cancellationToken);

        // ------------------------------------------------------------------ the user's permission for each program

        /// <summary>
        /// Uses a program. When macOS refuses, that request has made it ask the user, if they have chosen to be asked: then
        /// their answer is waited for, and not asked for again, since each request brings the question back.
        /// </summary>
        private T Using<T>(int pid, Func<T> use, CancellationToken cancellationToken)
        {
            if (Refusal(pid) is { } reason)
                throw new ComputerException(reason);
            MacPrograms.Bundle program = About(pid);
            bool Allowed() => MacPermission.IsPerProgram && program.Identifier != null && MacPermission.Allows(program.Identifier);
            if (_refused.TryGetValue(pid, out DateTime refused) && DateTime.UtcNow - refused < TimeSpan.FromMinutes(1) && !Allowed())
                throw new ComputerException(MacPermission.Refusal(program.Name));
            try
            {
                T done = use();
                _silent.Remove(pid);
                return done;
            }
            catch (AxRefusedException)
            {
                for (var clock = Stopwatch.StartNew(); program.Identifier != null && MacPermission.IsPerProgram && clock.Elapsed < AnswerTime;)
                {
                    if (cancellationToken.WaitHandle.WaitOne(250))
                        throw new OperationCanceledException(cancellationToken);
                    if (!Allowed())
                        continue;
                    try
                    {
                        return use();
                    }
                    catch (AxRefusedException)
                    {
                        break;  // the part of it that was asked runs as a program of its own
                    }
                }
                _refused[pid] = DateTime.UtcNow;
                throw new ComputerException(MacPermission.Refusal(program.Name));
            }
        }

        // The elements of what is only for the user are left out of the window they are in.
        private Func<int, bool> Skips(int pid)
        {
            var known = new Dictionary<int, bool> { [pid] = false };
            return other => known.TryGetValue(other, out bool skips) ? skips : known[other] = Refusal(other) != null;
        }

        // The element of a window. One that was only listed by the window server is looked for now that it is to be used.
        private MacElement? Element(DesktopApp app, DesktopWindow window)
        {
            if (_windows.TryGetValue((uint)window.Handle, out MacElement? known))
                return known;
            foreach (MacElement one in MacElement.Application(app.Pid).List("AXWindows", 0, 100).Cast<MacElement>())
                if (one.WindowNumber is { } number ? number == (uint)window.Handle
                    : one.Get("AXPosition", "AXSize") is [CGPoint at, CGSize size] && new CGRect(at.X, at.Y, size.Width, size.Height).Rounded == window.Bounds)
                    // Its title may be the first sign that it is not to be used.
                    return ComputerPolicy.Refusal(app, window with { Title = one.Get("AXTitle") as string ?? "" }, looking: true) is { } refusal
                        ? throw new ComputerException(refusal) : _windows[(uint)window.Handle] = one;
            return null;
        }

        // ------------------------------------------------------------------ reading and accessibility's own actions

        public UiElement? Read(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken) => Using(app.Pid, () =>
        {
            if (Element(app, window) is not { } element)
                return null;
            MacElement program = MacElement.Application(app.Pid);
            UiElement? Look()
            {
                object?[] has = program.Get("AXMenuBar", "AXFocusedUIElement");
                return AxReader.Window(element, window.Bounds, has[0] as AxElement, has[1] as AxElement, Open(program, app.Pid), Skips(app.Pid), cancellationToken);
            }
            return _told.Add(app.Pid) && IsChromium(app.Pid) ? Awake(program, Look, cancellationToken) : Look();
        }, cancellationToken);

        // What is open over the program's windows: menus and lists have windows of their own that no list of its windows has.
        private MacElement[] Open(MacElement program, int pid) => _screen.Where(window => window.Pid == pid && window.Layer == MenuLayer && !window.Bounds.IsEmpty)
            .Select(window =>
            {
                MacElement? found = null;
                MacElement? next = MacElement.At(window.Bounds.Center.X, window.Bounds.Center.Y, program);
                for (int steps = 0; next != null && steps < 20 && next.Get("AXRole", "AXParent") is [string role and not ("AXWindow" or "AXApplication"), var parent]; steps++)
                {
                    found = next;
                    next = role == "AXMenu" ? null : parent as MacElement;
                }
                return found;
            }).OfType<MacElement>().Distinct().ToArray();

        /// <summary>
        /// Chromium, and the programs made with it, describe their pages only when something asks them to: Electron by an
        /// attribute of its own, a browser when it is asked for its role, and in older versions by the attribute a screen
        /// reader sets, which is taken back at the end because it has other effects.
        /// </summary>
        private UiElement? Awake(MacElement program, Func<UiElement?> look, CancellationToken cancellationToken)
        {
            program.Get("AXRole");
            program.Set("AXManualAccessibility", true);
            bool enhanced = false;
            for (var clock = Stopwatch.StartNew(); ;)
            {
                UiElement? window = look();
                if (window == null || HasPage(window) || clock.ElapsedMilliseconds > 3000)
                    return window;
                if (!enhanced && clock.ElapsedMilliseconds > 1000 && program.Get("AXEnhancedUserInterface") is false && program.Set("AXEnhancedUserInterface", true))
                    _enhanced.Add(program);
                enhanced |= clock.ElapsedMilliseconds > 1000;
                if (cancellationToken.WaitHandle.WaitOne(100))
                    throw new OperationCanceledException(cancellationToken);
            }

            static bool HasPage(UiElement element) => element.Role == "document" ? element.Children.Count > 0 : element.Children.Any(HasPage);
        }

        private static bool IsChromium(int pid)
        {
            try
            {
                return MacPrograms.PathOf(pid) is { } path && MacPrograms.BundleOf(path) is { } bundle && Directory.Exists(bundle + "/Contents/Frameworks")
                    && Directory.GetDirectories(bundle + "/Contents/Frameworks", "*.framework").Any(framework => File.Exists(framework + "/Resources/chrome_100_percent.pak"));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return false;
            }
        }

        public string? Unreadable(DesktopApp app) => null;

        public UiElement? Read(object element, CancellationToken cancellationToken) =>
            Using(((AxElement)element).Pid, () => AxReader.Element((AxElement)element, Skips(((AxElement)element).Pid), cancellationToken), cancellationToken);

        public UiElement? Focused(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken) => Using(app.Pid, () =>
        {
            var focused = MacElement.Application(app.Pid).Get("AXFocusedUIElement") as AxElement;
            // The system knows which program takes a password now, whatever that says of its field. And another one may take it in this one's window.
            if ((Session().GetValueOrDefault("kCGSSessionSecureInputPID") is double secure && (int)secure == app.Pid)
                || (focused != null && focused.Pid != app.Pid && Refusal(focused.Pid) != null))
                return new UiElement { Handle = app, Role = "textbox", State = ElementState.Password | ElementState.Focused };
            return focused != null && AxReader.Alone(focused, cancellationToken) is { Role: not "window" } element ? element : null;
        }, cancellationToken);

        // What elements offer themselves works in a window behind others too, and leaves the user's pointer where it is.
        public bool PointerFirst => false;

        public bool Press(object element, CancellationToken cancellationToken)
        {
            var target = (AxElement)element;
            return Using(target.Pid, () =>
            {
                // A menu opens only for the program in front.
                if (target.Get("AXRole") is "AXMenuBarItem" && MacNative.FrontProcess() != target.Pid)
                {
                    MacElement.Application(target.Pid).Set("AXFrontmost", true);
                    for (int waited = 0; MacNative.FrontProcess() != target.Pid && waited < 1000; waited += 20)
                        cancellationToken.WaitHandle.WaitOne(20);
                }
                return AxActions.Press(target);
            }, cancellationToken);
        }

        public bool Focus(object element, CancellationToken cancellationToken) =>
            Using(((AxElement)element).Pid, () => AxActions.Focus((AxElement)element, cancellationToken), cancellationToken);

        public Insertion Insert(object element, string text, bool replace, CancellationToken cancellationToken) =>
            Using(((AxElement)element).Pid, () => AxActions.Insert((AxElement)element, text, replace, cancellationToken), cancellationToken);

        // ------------------------------------------------------------------ pointer, keyboard, pictures

        public (int Pid, object? Window)? At(int x, int y)
        {
            Listed[] screen = Screen();
            // The host's own window is not asked: it would answer on this thread, which its code is not made for.
            if (screen.FirstOrDefault(one => (one.IsProgram || one.Layer == MenuLayer) && one.Bounds.Contains(x, y))?.Pid == Environment.ProcessId)
                return (Environment.ProcessId, null);
            // The accessibility interface looks through windows that let clicks through, but not into programs it may not use.
            if (Try(() => MacElement.At(x, y)) is { } element)
            {
                // A file dialog is another process's, in a window of the program that shows it.
                MacElement window = Try(() => element.Get("AXWindow")) as MacElement ?? element;
                return element.Pid != window.Pid && Refusal(element.Pid) != null ? (element.Pid, null) : (window.Pid, Listed(window.WindowNumber));
            }
            return screen.FirstOrDefault(one => one.Layer < PointerLayer && one.Bounds.Contains(x, y)) is { } top ? (top.Pid, Listed(top.Number)) : null;

            object? Listed(uint? number) => number is { } known && (_windows.ContainsKey(known) || _screen.Any(one => one.Number == known && one.IsProgram)) ? known : null;
        }

        public IReadOnlyList<(DesktopApp App, DesktopWindow Window)> Above(DesktopApp app, DesktopWindow window, ScreenRect area, CancellationToken cancellationToken)
        {
            DesktopApp[] apps = RunningApps(cancellationToken).ToArray();
            return _screen.TakeWhile(one => one.Number != (uint)window.Handle).Where(one => one.Layer < PointerLayer && !one.Bounds.Intersect(area).IsEmpty)
                .Select(one =>
                {
                    DesktopApp over = apps.FirstOrDefault(known => known.Pid == one.Pid) ?? Program(one.Pid);
                    return (over, over.Windows.FirstOrDefault(listed => (uint)listed.Handle == one.Number) ?? new DesktopWindow(one.Number, one.Title ?? "", one.Bounds, false));
                }).ToArray();
        }

        public void MovePointer(int x, int y) => _events.Move(x, y);

        public void Button(PointerButton button, bool down, int clicks) => _events.Button(button, down, clicks);

        public void Wheel(int stepsRight, int stepsDown) => _events.Wheel(stepsRight, stepsDown);

        public void Key(DesktopApp app, KeyStroke stroke, bool down)
        {
            if (down)
            {
                _events.Find(stroke);
                StillInFront(app);
            }
            _events.Key(stroke, down);
        }

        public void TypeKeys(DesktopApp app, string text, CancellationToken cancellationToken)
        {
            const int BetweenLooks = 8;
            int typed = 0;
            foreach (string character in MacEvents.Characters(text))
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (typed++ % BetweenLooks == 0)
                    StillInFront(app);
                _events.Type(character);
                Thread.Sleep(3);  // programs that take each key by itself keep up
            }
        }

        // Keys go to whatever has the keyboard, and that may have changed a moment ago.
        private void StillInFront(DesktopApp app)
        {
            Listed[] screen = Screen();
            if (screen.Select(window => window.Pid).Distinct().Where(pid => pid != app.Pid).Select(Program).FirstOrDefault(ComputerPolicy.IsSystemDialog) is { } dialog)
                throw new ComputerException(ComputerPolicy.Refusal(dialog, null, looking: true)!);
            if (MacNative.FrontProcess() is var front && front != 0 && front != app.Pid)
                throw ComputerException.Displaced(app, Program(front));
            if (WithKeyboard(screen) is { } other && other.Pid != app.Pid && ComputerPolicy.Refusal(other, null, looking: false) != null)
                throw ComputerException.Displaced(app, other);
        }

        // A launcher's panel takes the keyboard while the program behind it stays the front one. The system knows who has the keyboard,
        // but where it keeps the permission for each program, the question could make it ask the user about yet another one. There
        // such a panel counts as having the keyboard for as long as it shows.
        private DesktopApp? WithKeyboard(Listed[] screen) =>
            MacPermission.Allows(null) && Try(MacElement.WithKeyboard) is { } focused ? Program(focused.Pid)
            : screen.Where(window => window.Layer > 0 && window.Bounds.Height > 40).Select(window => Program(window.Pid)).FirstOrDefault(ComputerPolicy.RunsCommands);

        public (Picture Picture, ScreenRect Area) Capture(DesktopApp app, DesktopWindow window, ScreenRect area, CancellationToken cancellationToken)
        {
            ScreenRect screen = MacScreen.Whole, shown = area.Intersect(screen);
            return shown.IsEmpty ? throw new ComputerException(screen.IsEmpty ? "The display is off." : $"The window of {app.Name} is not on the screen.")
                : (MacScreen.Capture(shown, cancellationToken), shown);
        }
    }
}
