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
using System.Threading;
using TensorSharp.AgentHost.Mcp;

namespace TensorSharp.AgentHost.Computer
{
    /// <summary>A reason a tool could not do what it was asked, written for the model that asked.</summary>
    internal sealed class ComputerException : Exception
    {
        public ComputerException(string message) : base(message) { }

        /// <summary>For keys that would go into another program's window, which may be the user's or ask for a password.</summary>
        public static ComputerException Displaced(DesktopApp app, DesktopApp? by = null) =>
            new($"{by?.Name ?? "Another program"} came to the front in place of {app.Name}, so no more keys were sent. The user may be working; ask them, or try again.");

        public static ComputerException Locked() => new("The screen is locked, so its programs cannot be used. Ask the user to unlock it.");
    }

    /// <summary>A rectangle on the screen, in the coordinates the desktop's pointer uses.</summary>
    internal readonly record struct ScreenRect(int X, int Y, int Width, int Height)
    {
        public int Right => X + Width;

        public int Bottom => Y + Height;

        public bool IsEmpty => Width <= 0 || Height <= 0;

        public (int X, int Y) Center => (X + Width / 2, Y + Height / 2);

        public bool Contains(int x, int y) => x >= X && x < Right && y >= Y && y < Bottom;

        public ScreenRect Intersect(ScreenRect other)
        {
            int x = Math.Max(X, other.X), y = Math.Max(Y, other.Y);
            return new ScreenRect(x, y, Math.Min(Right, other.Right) - x, Math.Min(Bottom, other.Bottom) - y);
        }
    }

    [Flags]
    internal enum ElementState
    {
        None = 0,
        Disabled = 1 << 0,
        Focused = 1 << 1,
        Selected = 1 << 2,
        Checked = 1 << 3,
        Mixed = 1 << 4,
        Pressed = 1 << 5,
        Expanded = 1 << 6,
        Collapsed = 1 << 7,

        /// <summary>Text can be typed into it.</summary>
        Editable = 1 << 8,
        MultiLine = 1 << 9,

        /// <summary>A password field: what it holds is never read, and it is never filled.</summary>
        Password = 1 << 10,

        /// <summary>It takes the keyboard focus, a selection or a press: something a person would aim at.</summary>
        Reachable = 1 << 11,

        /// <summary>A terminal, the integrated ones of other programs included.</summary>
        Terminal = 1 << 12,

        /// <summary>In a menu or another thing that is open over its window, whose edges do not cut it off.</summary>
        Over = 1 << 13,

        /// <summary>The frame of a window or the menu bar of the screen, which are there even if the window tells nothing of itself.</summary>
        Frame = 1 << 14,
    }

    /// <summary>
    /// One element of a window as the platform's accessibility interface describes it. Only what is shown on
    /// the screen is read; <see cref="Role"/> is a WAI-ARIA name (<c>button</c>), with <c>generic</c> for a
    /// container that says nothing by itself.
    /// </summary>
    internal sealed record UiElement
    {
        /// <summary>The platform's handle. Two handles of the same element are equal.</summary>
        public required object Handle { get; init; }

        public required string Role { get; init; }

        public string? Name { get; init; }

        /// <summary>What a field, slider or label holds; the visible part of a long text.</summary>
        public string? Value { get; init; }

        /// <summary>Characters of the element's text before and after the part in <see cref="Value"/>.</summary>
        public int TextBefore { get; init; }

        public int TextAfter { get; init; }

        /// <summary>How many characters of a field's text are selected.</summary>
        public int SelectedText { get; init; }

        public ElementState State { get; init; }

        public ScreenRect Bounds { get; init; }

        /// <summary>The address of the page a document shows, when it is one.</summary>
        public string? Address { get; init; }

        public IReadOnlyList<UiElement> Children { get; init; } = Array.Empty<UiElement>();

        /// <summary>Children that were not read, because there are too many.</summary>
        public int Unread { get; init; }

        public bool Is(ElementState state) => (State & state) != 0;
    }

    /// <summary>A window of a program. Two values with the same <paramref name="Handle"/> are the same window.</summary>
    internal sealed record DesktopWindow(object Handle, string Title, ScreenRect Bounds, bool Active, bool Minimized = false);

    /// <summary>A running program.</summary>
    /// <param name="Name">The name to show for it.</param>
    /// <param name="Ids">
    /// Every other name it is known by: its bundle identifier, window class, executable, localized names. A tool
    /// call may use any of them, and <see cref="ComputerPolicy"/> tells programs apart by them.
    /// </param>
    /// <param name="Windows">Its windows, the frontmost first.</param>
    internal sealed record DesktopApp(string Name, int Pid, IReadOnlyList<string> Ids, IReadOnlyList<DesktopWindow> Windows);

    /// <summary>A program that can be opened.</summary>
    /// <param name="Handle">What the platform needs to open it.</param>
    /// <param name="Terminal">It runs in a terminal window.</param>
    /// <param name="FileManager">It shows folders, and gives a file to the program that is meant for it.</param>
    internal sealed record InstalledApp(string Name, IReadOnlyList<string> Ids, object Handle, bool Terminal = false, bool FileManager = false);

    internal enum PointerButton { Left, Right, Middle }

    /// <summary>What became of a text given to a field through accessibility.</summary>
    internal enum Insertion
    {
        /// <summary>The field did not take it: no more than its selection was removed.</summary>
        Refused,

        Done,

        /// <summary>The field accepted it and does not show it. It may still come, so it must not be given a second time.</summary>
        Unconfirmed,
    }

    /// <summary>
    /// A desktop the computer server can use. Its methods run one at a time, each on the calling thread, and
    /// throw <see cref="ComputerException"/> with a message for the model, or
    /// <see cref="OperationCanceledException"/>.
    /// </summary>
    internal interface IDesktop : IDisposable
    {
        /// <summary>What the person at this machine has to allow before anything works; null when nothing is missing.</summary>
        McpAccessNotice? Notice { get; }

        /// <summary>As <see cref="Notice"/>, for pictures of the screen.</summary>
        McpAccessNotice? PictureNotice { get; }

        /// <summary>Have the system ask the person for what is missing (it may show its own dialog).</summary>
        void RequestAccess();

        /// <summary>The modifier of this platform's usual shortcuts.</summary>
        KeyModifiers ShortcutModifier { get; }

        /// <summary>The programs that have a window, the one in front first.</summary>
        IReadOnlyList<DesktopApp> RunningApps(CancellationToken cancellationToken);

        IReadOnlyList<InstalledApp> InstalledApps(CancellationToken cancellationToken);

        /// <summary>Start <paramref name="app"/>, or hand it <paramref name="file"/> when it is running.</summary>
        void Open(InstalledApp app, string? file, CancellationToken cancellationToken);

        /// <summary>Bring a window to the front with the keyboard focus. False when the desktop does not let it.</summary>
        bool Activate(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken);

        /// <summary>
        /// What <paramref name="window"/> shows, with the menus and lists open over it; null when the program
        /// does not describe its windows.
        /// </summary>
        UiElement? Read(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken);

        /// <summary>Why a window of <paramref name="app"/> was described without anything in it, and what helps; null when that is not known.</summary>
        string? Unreadable(DesktopApp app);

        /// <summary>One element with what is in it, as it is now; null when it is gone.</summary>
        UiElement? Read(object element, CancellationToken cancellationToken);

        /// <summary>
        /// The element that has the keyboard focus in <paramref name="app"/>, whether it shows or is scrolled out of sight,
        /// without its content; null when unknown.
        /// </summary>
        UiElement? Focused(DesktopApp app, DesktopWindow window, CancellationToken cancellationToken);

        /// <summary>
        /// Whether a click is better made with the pointer than by <see cref="Press"/>, which then is for elements
        /// the pointer does not reach.
        /// </summary>
        bool PointerFirst { get; }

        /// <summary>Do what a click on the element does through accessibility. False when it offers no such action.</summary>
        bool Press(object element, CancellationToken cancellationToken);

        /// <summary>Give the element the keyboard focus. False when it does not take it.</summary>
        bool Focus(object element, CancellationToken cancellationToken);

        /// <summary>
        /// Put <paramref name="text"/> at the element's cursor, or in place of all it holds when
        /// <paramref name="replace"/>, through accessibility.
        /// </summary>
        Insertion Insert(object element, string text, bool replace, CancellationToken cancellationToken);

        /// <summary>
        /// What a click at this point would reach: a process, and its window when that is one of the listed ones, which
        /// an open menu is not. Null for the bare desktop, and for a window that has only just opened and is not shown yet.
        /// </summary>
        (int Pid, object? Window)? At(int x, int y);

        /// <summary>
        /// The windows that cover some of <paramref name="area"/>, a part of <paramref name="window"/>: all that lie above it,
        /// the program's own and those that no list of windows has included.
        /// </summary>
        IReadOnlyList<(DesktopApp App, DesktopWindow Window)> Above(DesktopApp app, DesktopWindow window, ScreenRect area, CancellationToken cancellationToken);

        void MovePointer(int x, int y);

        void Button(PointerButton button, bool down, int clicks);

        void Wheel(int stepsRight, int stepsDown);

        /// <summary>Press or release one key (a modifier, or a stroke's own key) for <paramref name="app"/>.</summary>
        void Key(DesktopApp app, KeyStroke stroke, bool down);

        /// <summary>
        /// Type <paramref name="text"/>, which has neither line breaks nor tabs, as keystrokes into the window that has the
        /// focus, for as long as that is one of <paramref name="app"/>.
        /// </summary>
        void TypeKeys(DesktopApp app, string text, CancellationToken cancellationToken);

        /// <summary>What the screen shows of <paramref name="area"/>, a part of <paramref name="window"/>, and the part of it that could be pictured.</summary>
        (Picture Picture, ScreenRect Area) Capture(DesktopApp app, DesktopWindow window, ScreenRect area, CancellationToken cancellationToken);

        /// <summary>Let go of every key, and give up the connections to the system's services, so that the next call makes new ones.</summary>
        void Disconnect();
    }
}
