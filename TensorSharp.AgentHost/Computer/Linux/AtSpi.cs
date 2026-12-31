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
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Sockets;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;

namespace TensorSharp.AgentHost.Computer.Linux
{
    /// <summary>An object on the accessibility bus, and the X window it was found in.</summary>
    internal sealed class AtSpiObject(string bus, string path, uint window) : IEquatable<AtSpiObject>
    {
        public string Bus { get; } = bus;

        public string Path { get; } = path;

        public uint Window { get; } = window;

        /// <summary>What the places the program gives for it are multiplied by to be the screen's.</summary>
        public double Scale { get; set; } = 1;

        /// <summary>That it is in a menu or a list which is open over the window.</summary>
        public bool IsOver { get; set; }

        /// <summary>That it is one of the entries of a menu, which may be a menu itself.</summary>
        public bool IsMenuEntry { get; set; }

        /// <summary>That what is around it says it is a password field, which its own role does not.</summary>
        public bool IsPassword { get; set; }

        public bool Equals(AtSpiObject? other) => other != null && other.Bus == Bus && other.Path == Path;

        public override bool Equals(object? obj) => Equals(obj as AtSpiObject);

        public override int GetHashCode() => HashCode.Combine(Bus, Path);
    }

    /// <summary>
    /// What the places each program gives are multiplied by to be the screen's. While a window changes its size, the program and
    /// the X server may each speak of another one, and a wrong factor would fit them best. So one that does not fit does not
    /// count, and one that fits takes the place of the program's last only when it fits a second time.
    /// </summary>
    internal sealed class Enlargement
    {
        // The factors desktops enlarge programs by. Most toolkits give places without it.
        private static readonly double[] Factors = [1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 3];

        // Some toolkits count in the frame the window manager gives a window, or the shadow it draws itself.
        private const int Frame = 64;

        private readonly Dictionary<string, (double Factor, double Fitted)> _programs = new(StringComparer.Ordinal);

        /// <param name="described">A window as its program describes it.</param>
        /// <param name="real">The same window as the X server has it.</param>
        /// <param name="placed">Whether the program knows where on the screen it is.</param>
        public double Of(string program, ScreenRect described, ScreenRect real, bool placed)
        {
            double best = Factors.MinBy(factor => Misfit(described, real, placed, factor));
            if (!_programs.TryGetValue(program, out var known))
                known = (1, best);
            if (Math.Abs(described.Width * best - real.Width) > Frame * best || Math.Abs(described.Height * best - real.Height) > Frame * best)
                return known.Factor;
            _programs[program] = known = (known.Fitted == best ? best : known.Factor, best);
            return known.Factor;
        }

        /// <summary>How far the two are apart, whatever the factor.</summary>
        public static double Misfit(ScreenRect described, ScreenRect real, bool placed) => Factors.Min(factor => Misfit(described, real, placed, factor));

        private static double Misfit(ScreenRect described, ScreenRect real, bool placed, double factor) =>
            Math.Abs(described.Width * factor - real.Width) + Math.Abs(described.Height * factor - real.Height)
            + (placed ? Math.Abs(described.X * factor - real.X) + Math.Abs(described.Y * factor - real.Y) : 0);
    }

    /// <summary>
    /// Reads and operates programs through AT-SPI, the accessibility interface of GTK, Qt, Chromium, Firefox,
    /// LibreOffice and most other toolkits, by its D-Bus calls. A window is read level by level, all questions
    /// about a level at once, and only as far as it is shown.
    /// </summary>
    internal sealed partial class AtSpi : IDisposable
    {
        private const string Accessible = "org.a11y.atspi.Accessible", Component = "org.a11y.atspi.Component", Text = "org.a11y.atspi.Text",
            EditableText = "org.a11y.atspi.EditableText", Value = "org.a11y.atspi.Value", Action = "org.a11y.atspi.Action",
            Table = "org.a11y.atspi.Table", Document = "org.a11y.atspi.Document", Application = "org.a11y.atspi.Application", Properties = "org.freedesktop.DBus.Properties",
            RootPath = "/org/a11y/atspi/accessible/root";

        /// <summary>How long a program may take for one round of answers before it counts as not answering.</summary>
        private static readonly TimeSpan Limit = TimeSpan.FromSeconds(4);

        /// <summary>How long the elements of one window may take, however many answers they need.</summary>
        private static readonly TimeSpan WholeLimit = TimeSpan.FromSeconds(8);

        // More children than anyone sees at once: a spreadsheet has millions. Most of the elements that are asked whether they show do not.
        private const int MaxChildren = 200;
        private const int MaxElements = 4000, MaxAsked = 20_000, MaxDepth = 200;

        // A text up to this long is read whole; of a longer one, only what shows.
        private const int WholeText = 600, MaxText = 6000;

        private readonly DBusConnection _bus;
        private readonly Enlargement _enlargement = new();
        private readonly Dictionary<string, int> _processes = new(StringComparer.Ordinal);
        private readonly Dictionary<string, Toolkit> _toolkits = new(StringComparer.Ordinal);

        // The ones that give places or take lengths in a way of their own.
        private enum Toolkit
        {
            Other,

            /// <summary>Gives places within the window: a program does not learn where on the screen it is.</summary>
            Gtk4,

            /// <summary>Gives the places on its pages in the screen's pixels, those of its other controls before they are enlarged.</summary>
            Chromium,

            /// <summary>Takes the length of a text in UTF-16 units, not in bytes.</summary>
            Qt,

            Gtk3,
        }

        internal AtSpi(DBusConnection bus) => _bus = bus;

        /// <summary>
        /// Connect to the accessibility bus of this session, and tell the session that something uses it: Qt and
        /// others describe their windows only then. Null when the session has none.
        /// </summary>
        /// <param name="advertised">The bus's address as the X server's root window names it, for a host outside of the session.</param>
        public static AtSpi? Open(string? advertised, CancellationToken cancellationToken)
        {
            string? address = null;
            try
            {
                using DBusConnection bus = DBusConnection.Session(cancellationToken);
                address = bus.Call(new DBusCall("org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus", "GetAddress"), Limit, cancellationToken).AsString();
                bus.Call(new DBusCall("org.a11y.Bus", "/org/a11y/bus", Properties, "Set", "ssv", body => body.String("org.a11y.Status").String("IsEnabled")
                    .Signature("b").Bool(true)), Limit, cancellationToken);
            }
            catch (Exception ex) when (ex is IOException or SocketException or TimeoutException)
            {
                // No session bus: the X server may still name the accessibility bus.
            }
            address = string.IsNullOrEmpty(address) ? advertised : address;
            if (string.IsNullOrEmpty(address))
                return null;
            try
            {
                return new AtSpi(DBusConnection.Open(address, cancellationToken));
            }
            catch (IOException)
            {
                return null;
            }
        }

        public void Dispose() => _bus.Dispose();

        // ------------------------------------------------------------------ programs and their windows

        /// <summary>The windows (and open menus and lists) the program <paramref name="pid"/> describes.</summary>
        private List<Node> TopLevels(int pid, uint window, out bool strangers, CancellationToken cancellationToken)
        {
            DBusReply registry = _bus.Call(Of("org.a11y.atspi.Registry", RootPath, Accessible, "GetChildren"), Limit, cancellationToken);
            List<AtSpiObject> programs = References(registry, new AtSpiObject("", "", window));
            // The bus itself says whose a connection is, so a program that does not answer holds up only itself.
            AtSpiObject[] unknown = programs.Where(program => !_processes.ContainsKey(program.Bus)).ToArray();
            DBusReply[] processes = _bus.CallAll(unknown.Select(program => new DBusCall("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                "GetConnectionUnixProcessID", "s", body => body.String(program.Bus))).ToArray(), Limit, cancellationToken);
            for (int i = 0; i < unknown.Length; i++)
                _processes[unknown[i].Bus] = (int)(processes[i].AsNumber() ?? 0);

            AtSpiObject[] mine = programs.Where(program => _processes[program.Bus] == pid).ToArray();
            // A program in a container speaks through a proxy, another process: then its window's title tells.
            strangers = mine.Length == 0;
            if (strangers)
                mine = programs.ToArray();
            AtSpiObject[] fresh = mine.Where(program => !_toolkits.ContainsKey(program.Bus)).ToArray();
            DBusReply[] toolkits = _bus.CallAll(fresh.SelectMany(program => new[] { Get(program, Application, "ToolkitName"), Get(program, Application, "Version") })
                .ToArray(), Limit, cancellationToken);
            for (int i = 0; i < fresh.Length; i++)
                _toolkits[fresh[i].Bus] = toolkits[i * 2].AsString() switch
                {
                    "GTK" when toolkits[i * 2 + 1].AsString()?.StartsWith('4') == true => Toolkit.Gtk4, "Chromium" => Toolkit.Chromium, "Qt" => Toolkit.Qt,
                    "gtk" => Toolkit.Gtk3, _ => Toolkit.Other,
                };
            DBusReply[] children = _bus.CallAll(mine.Select(program => Of(program, Accessible, "GetChildren")).ToArray(), Limit, cancellationToken);
            List<Node> tops = children.Zip(mine).SelectMany(pair => References(pair.First, pair.Second)).Select(child => new Node(child)).ToList();
            return Load(tops, all: false, cancellationToken);
        }

        /// <summary>What a window of a program shows; null when the program does not describe it.</summary>
        /// <param name="open">The program's windows, to tell its menus and pop-up lists from another of its windows.</param>
        public UiElement? Read(int pid, DesktopWindow window, IReadOnlyList<DesktopWindow> open, CancellationToken cancellationToken)
        {
            if (Tree(pid, window, open, cancellationToken) is not [var top, .. var popups] tree)
                return null;
            Details(tree, cancellationToken);
            UiElement root = Convert(top, window.Bounds, topLevel: true);
            return new UiElement
            {
                Handle = root.Handle, Role = root.Role, Name = root.Name, State = root.State, Bounds = window.Bounds,
                Children = [.. root.Children, .. popups.Select(popup => Convert(popup, window.Bounds, topLevel: false))],
            };
        }

        /// <summary>The element of a window that has the keyboard focus, without what is in it; null when none says so.</summary>
        public UiElement? Focused(int pid, DesktopWindow window, IReadOnlyList<DesktopWindow> open, CancellationToken cancellationToken)
        {
            if (Tree(pid, window, open, cancellationToken) is not [var top, ..] tree)
                return null;
            Node[] all = tree.SelectMany(All).ToArray();
            MarkPasswords(all);
            Node[] shown = all.Where(node => node.Is(State.Focused)).ToArray();
            Node? focused = Claiming(shown);
            // A container says it as well when what is in it has the focus, and that may be scrolled out of sight. In Chromium the
            // address and the frame around it go on saying it when the page has got it: then the page says it too, or something in it.
            bool chromium = _toolkits.GetValueOrDefault(top.Object.Bus) == Toolkit.Chromium;
            if (focused == null || (!focused.IsPassword && !shown.Any(node => node.IsPage || node.Page != null)
                && (chromium || RoleOf(focused, false) is "generic" or "canvas")))
            {
                (Node[] claims, bool whole) = Hidden(top, cancellationToken);
                if (Claiming(claims.Where(node => RoleOf(node, false) != "generic").ToArray()) is { } claiming && (whole || !chromium || claiming.IsPassword))
                    focused = claiming;
                else if (!whole || chromium)
                    return null;
            }
            if (focused == null)
                return null;
            focused.Children.Clear();
            Details([focused], cancellationToken);
            return Convert(focused, window.Bounds, topLevel: false);
        }

        // The list a browser opens under its address says it has the focus, although the keys go to the address.
        private static Node? Claiming(Node[] claims) =>
            claims.LastOrDefault(node => node.IsPassword) ?? claims.LastOrDefault(node => node.Is(State.Editable)) ?? claims.LastOrDefault();

        /// <summary>The elements of a window that say they have the focus, whether they show or not, and whether all of it could be searched.</summary>
        private (Node[] Claims, bool Whole) Hidden(Node top, CancellationToken cancellationToken)
        {
            var clock = Stopwatch.StartNew();
            var claims = new List<AtSpiObject>();
            var level = new List<AtSpiObject> { top.Object };
            int asked = 0;
            bool whole = true;
            for (int depth = 0; level.Count > 0; depth++)
            {
                if (depth == MaxDepth || (asked += level.Count) > MaxAsked || clock.Elapsed > WholeLimit)
                    return (Known(), false);
                DBusReply[] facts = _bus.CallAll(level.SelectMany(one => new[] { Of(one, Accessible, "GetState"), Get(one, Accessible, "ChildCount") }).ToArray(),
                    Limit, cancellationToken);
                claims.AddRange(level.Where((_, i) => (States(facts[i * 2]) >> State.Focused & 1) != 0));
                // A spreadsheet's millions of cells are not asked for.
                double[] counts = level.Select((_, i) => facts[i * 2 + 1].AsNumber() ?? 0).ToArray();
                whole &= counts.All(count => count <= MaxAsked);
                AtSpiObject[] parents = level.Where((_, i) => counts[i] is > 0 and <= MaxAsked).ToArray();
                level = _bus.CallAll(parents.Select(parent => Of(parent, Accessible, "GetChildren")).ToArray(), Limit, cancellationToken)
                    .Zip(parents).SelectMany(pair => References(pair.First, pair.Second)).ToList();
            }
            return (Known(), whole);

            Node[] Known() => Load(claims.Select(claim => new Node(claim)).ToList(), all: true, cancellationToken).ToArray();
        }

        // The window, then what is open over it: a menu or list belongs to no window the window manager knows.
        private List<Node>? Tree(int pid, DesktopWindow window, IReadOnlyList<DesktopWindow> open, CancellationToken cancellationToken)
        {
            List<Node> tops = TopLevels(pid, (uint)window.Handle, out bool strangers, cancellationToken);
            if (Closest(tops, window, sameTitle: strangers) is not { } top)
                return null;
            List<Node> tree = [top, .. tops.Where(one => one != top && !strangers && one.Role is 33 or 41 or 64 or 69 && !open.Any(other => SameTitle(one, other)))];
            double factor = _enlargement.Of(top.Object.Bus, top.Extents, window.Bounds, placed: !IsGtk4(top));
            foreach (Node one in tree)
                (one.Object.Scale, one.Object.IsOver) = (factor, one != top);
            Expand(tree, cancellationToken);
            return tree;
        }

        private static bool SameTitle(Node node, DesktopWindow window) => SnapshotText.OneLine(node.Name) == SnapshotText.OneLine(window.Title);

        // The description of a window: the one with its title, and among those the one nearest to its place.
        private Node? Closest(List<Node> tops, DesktopWindow window, bool sameTitle)
        {
            Node[] named = tops.Where(top => SameTitle(top, window)).ToArray();
            return (named.Length > 0 || sameTitle ? named : tops.Where(top => top.Role is 2 or 9 or 16 or 19 or 22 or 23 or 69))
                .OrderByDescending(top => top.Is(State.Active)).MinBy(top => Enlargement.Misfit(top.Extents, window.Bounds, placed: !IsGtk4(top)));
        }

        private bool IsGtk4(Node node) => _toolkits.GetValueOrDefault(node.Object.Bus) == Toolkit.Gtk4;

        /// <summary>One object with what is in it; null when it is gone.</summary>
        /// <param name="place">Where its window is.</param>
        public UiElement? Read(AtSpiObject element, ScreenRect place, CancellationToken cancellationToken)
        {
            List<Node> found = Load([new Node(element)], all: true, cancellationToken);
            if (found.Count == 0 || found[0].Is(State.Defunct))
                return null;
            Expand(found, cancellationToken);
            Details(found, cancellationToken);
            return Convert(found[0], place, topLevel: false);
        }

        // ------------------------------------------------------------------ reading

        private static class State
        {
            public const int Active = 1, Checked = 4, Defunct = 6, Editable = 7, Expandable = 9, Expanded = 10, Focusable = 11, Focused = 12,
                MultiLine = 17, Pressed = 20, Selectable = 22, Selected = 23, Sensitive = 24, Showing = 25, SingleLine = 26, Indeterminate = 32,
                Visible = 30, ReadOnly = 43;
        }

        private sealed class Node(AtSpiObject of)
        {
            public AtSpiObject Object { get; } = of;
            public ulong States;
            public uint Role;
            public string? Name, Description, Value, Address;
            public string[] Interfaces = [];
            public ScreenRect Extents;
            public int ChildCount, Unread, Length, Before, After, Selection;
            public bool IsTerminal;
            public List<Node> Children = [];

            /// <summary>The page it is on, and the part of the window in which it can be seen; empty when nothing limits it.</summary>
            public Node? Page;
            public ScreenRect Clip;

            /// <summary>Of a page or a scroll bar: whether it goes on above and below what shows.</summary>
            public bool Above, Below;

            public bool IsPage => Role is 82 or 92 or 93 or 94 or 95 or 96;

            public bool Is(int state) => (States >> state & 1) != 0;

            public bool Has(string face) => Array.IndexOf(Interfaces, face) >= 0;

            public bool IsPassword => Role == 40 || Object.IsPassword;

            public bool HoldsText => Has(AtSpi.Text) && !IsPassword && (Is(State.Editable) || Role is 61 or 79 or 77 or 76 or 60 or 52
                || (Children.Count == 0 && ((Role is 73 or 83 or 85 or 94) || string.IsNullOrWhiteSpace(Name))));
        }

        private static DBusCall Of(string bus, string path, string face, string member, string signature = "", Action<DBusWriter>? arguments = null) =>
            new(bus, path, face, member, signature, arguments);

        private static DBusCall Of(AtSpiObject target, string face, string member, string signature = "", Action<DBusWriter>? arguments = null) =>
            new(target.Bus, target.Path, face, member, signature, arguments);

        private static DBusCall Get(AtSpiObject target, string face, string property) =>
            Of(target, Properties, "Get", "ss", body => body.String(face).String(property));

        private static List<AtSpiObject> References(DBusReply reply, AtSpiObject parent)
        {
            var found = new List<AtSpiObject>();
            if (!reply.Ok || reply.Signature is not ("a(so)" or "(so)"))
                return found;
            DBusReader reader = reply.Read();
            if (reply.Signature == "(so)")
            {
                Add(ref reader);
                return found;
            }
            for (int end = reader.ArrayEnd(8); reader.Before(end);)
                Add(ref reader);
            return found;

            void Add(ref DBusReader from)
            {
                from.Align(8);
                string bus = from.String(), path = from.String();
                if (bus.Length > 0 && !path.EndsWith("/null", StringComparison.Ordinal))
                    found.Add(new AtSpiObject(bus, path, parent.Window) { Scale = parent.Scale, IsOver = parent.IsOver });
            }
        }

        // The basic facts of each node. Without `all`, the ones that do not show are dropped, before anything more is asked about them.
        private List<Node> Load(List<Node> nodes, bool all, CancellationToken cancellationToken)
        {
            DBusReply[] states = _bus.CallAll(nodes.Select(node => Of(node.Object, Accessible, "GetState")).ToArray(), Limit, cancellationToken);
            var kept = new List<Node>();
            for (int i = 0; i < nodes.Count; i++)
            {
                if (!states[i].Ok || states[i].Signature != "au")
                    continue;
                nodes[i].States = States(states[i]);
                if (all || nodes[i].Is(State.Showing))
                    kept.Add(nodes[i]);
            }
            DBusReply[] facts = _bus.CallAll(kept.SelectMany(node => new[]
            {
                Of(node.Object, Accessible, "GetRole"), Get(node.Object, Accessible, "Name"), Of(node.Object, Accessible, "GetInterfaces"),
                Of(node.Object, Component, "GetExtents", "u", body => body.UInt32(IsGtk4(node) ? 1u : 0u)), Get(node.Object, Accessible, "ChildCount"),
            }).ToArray(), Limit, cancellationToken);
            for (int i = 0; i < kept.Count; i++)
            {
                Node node = kept[i];
                node.Role = (uint)(facts[i * 5].AsNumber() ?? 0);
                node.Name = facts[i * 5 + 1].AsString();
                node.Interfaces = Strings(facts[i * 5 + 2]);
                node.Extents = Rectangle(facts[i * 5 + 3]);
                if (node.Role is 85 or 95 && _toolkits.GetValueOrDefault(node.Object.Bus) == Toolkit.Chromium)
                    node.Object.Scale = 1;
                node.ChildCount = (int)(facts[i * 5 + 4].AsNumber() ?? 0);
            }
            return kept;
        }

        private static ulong States(DBusReply reply)
        {
            if (reply.Signature != "au")
                return 0;
            DBusReader reader = reply.Read();
            int end = reader.ArrayEnd(4);
            return reader.Before(end) ? reader.UInt32() | (reader.Before(end) ? (ulong)reader.UInt32() << 32 : 0) : 0;
        }

        private static string[] Strings(DBusReply reply)
        {
            if (reply.Signature != "as")
                return [];
            var strings = new List<string>();
            DBusReader reader = reply.Read();
            for (int end = reader.ArrayEnd(4); reader.Before(end);)
                strings.Add(reader.String());
            return strings.ToArray();
        }

        private static ScreenRect Rectangle(DBusReply reply)
        {
            if (reply.Signature != "(iiii)")
                return default;
            DBusReader reader = reply.Read();
            var extents = new ScreenRect(reader.Int32(), reader.Int32(), reader.Int32(), reader.Int32());
            // What has no place says so with the smallest number there is.
            return extents.X < -100_000 || extents.Y < -100_000 ? default : extents;
        }

        private void Expand(List<Node> level, CancellationToken cancellationToken)
        {
            var clock = Stopwatch.StartNew();
            int shown = level.Count, all = level.Count;
            var edges = new List<(Node Page, AtSpiObject Child)>();
            for (int depth = 1; level.Count > 0; depth++)
            {
                var asked = new List<(Node Parent, DBusCall Call)>();
                foreach (Node node in level.Where(node => node.ChildCount > 0))
                {
                    if (depth >= MaxDepth || shown >= MaxElements || all + Math.Min(node.ChildCount, MaxChildren) > MaxAsked || clock.Elapsed > WholeLimit)
                    {
                        node.Unread = node.ChildCount;
                        continue;
                    }
                    if (node.ChildCount <= MaxChildren)
                        asked.Add((node, Of(node.Object, Accessible, "GetChildren")));
                    else
                        asked.AddRange(ShownCells(node, cancellationToken).Select(call => (node, call)));
                    all += Math.Min(node.ChildCount, MaxChildren);
                }
                DBusReply[] replies = _bus.CallAll(asked.Select(one => one.Call).ToArray(), Limit, cancellationToken);
                var children = new List<Node>();
                for (int i = 0; i < asked.Count; i++)
                    foreach (AtSpiObject child in References(replies[i], asked[i].Parent.Object))
                    {
                        Node parent = asked[i].Parent;
                        bool cuts = parent.IsPage || parent.Role is 49 or 68 || parent.Clip.IsEmpty;  // a page, a scroll pane, a viewport, the window
                        var node = new Node(child)
                        {
                            Page = parent.IsPage ? parent : parent.Page,
                            Clip = !cuts || parent.Extents.IsEmpty ? parent.Clip : parent.IsPage || parent.Clip.IsEmpty ? parent.Extents : parent.Extents.Intersect(parent.Clip),
                        };
                        child.IsOver |= parent.Role is 11 or 33 or 41;  // the list of a combo box, a menu
                        parent.Children.Add(node);
                        children.Add(node);
                    }
                // What a closed list has chosen does not show as an element, but it is what the list says.
                HashSet<Node> choices = level.Where(node => node.Role == 11).SelectMany(node => node.Children).ToHashSet();
                HashSet<Node> kept = Load(children.Where(node => !choices.Contains(node)).ToList(), all: false, cancellationToken)
                    .Concat(Load(choices.ToList(), all: true, cancellationToken)).ToHashSet();
                foreach (Node node in level)
                {
                    if ((node.IsPage ? node : node.Page) is { } page)
                        edges.AddRange(Edges(node.Children, kept).Select(child => (page, child.Object)));
                    // What comes after one that does not show does not either.
                    if (node.Children.Count > 0 && !kept.Contains(node.Children[^1]))
                        node.Unread = 0;
                    node.Children.RemoveAll(child => !kept.Contains(child));
                    if (node.Role == 11)
                        Choose(node, cancellationToken);
                }
                level = level.SelectMany(node => node.Children).ToList();
                shown += level.Count;
            }
            DBusReply[] places = _bus.CallAll(edges.Select(edge => Of(edge.Child, Component, "GetExtents", "u", body => body.UInt32(IsGtk4(edge.Page) ? 1u : 0u)))
                .ToArray(), Limit, cancellationToken);
            for (int i = 0; i < edges.Count; i++)
                if (Rectangle(places[i]) is { IsEmpty: false } place)
                {
                    edges[i].Page.Above |= place.Bottom <= edges[i].Page.Extents.Y;
                    edges[i].Page.Below |= place.Y >= edges[i].Page.Extents.Bottom;
                }
        }

        // The ones out of sight next to those that show.
        private static IEnumerable<Node> Edges(List<Node> children, HashSet<Node> kept)
        {
            int first = children.FindIndex(kept.Contains), last = children.FindLastIndex(kept.Contains);
            return new[] { first < 0 ? 0 : first - 1, last < 0 ? children.Count - 1 : last + 1 }.Where(at => at >= 0 && at < children.Count)
                .Select(at => children[at]).Where(child => child.Is(State.Visible));
        }

        // The chosen item of a combo box as its value; its list only when it is open.
        private void Choose(Node combo, CancellationToken cancellationToken)
        {
            foreach (Node child in combo.Children.ToArray())
            {
                if (child.Role is 31 or 33 or 98 or 65 or 41 && !child.Is(State.Showing))
                {
                    combo.Children.Remove(child);
                    if (child.ChildCount is > 0 and <= MaxChildren)
                    {
                        DBusReply items = _bus.Call(Of(child.Object, Accessible, "GetChildren"), Limit, cancellationToken);
                        combo.Value ??= Load(References(items, combo.Object).Select(item => new Node(item)).ToList(), all: true, cancellationToken)
                            .FirstOrDefault(item => item.Is(State.Selected))?.Name;
                    }
                }
                else if (!child.Is(State.Showing))
                    combo.Children.Remove(child);
            }
        }

        // The children of an element with very many: of a table the rows and columns that show, of anything else as many from the
        // first one that shows.
        private List<DBusCall> ShownCells(Node node, CancellationToken cancellationToken)
        {
            var calls = new List<DBusCall>();
            if (node.Has(Table) && !node.Extents.IsEmpty)
            {
                uint coordinates = IsGtk4(node) ? 1u : 0u;
                ScreenRect place = node.Extents;
                DBusReply[] corners = _bus.CallAll(new[] { (place.X + 2, place.Y + 2), (place.X + 2, place.Y + place.Height / 6), (place.Right - 3, place.Bottom - 3) }
                    .Select(point => Of(node.Object, Component, "GetAccessibleAtPoint", "iiu", body => body.Int32(point.Item1).Int32(point.Item2).UInt32(coordinates)))
                    .ToArray(), Limit, cancellationToken);
                (int Row, int Column)?[] cells = corners.Select(corner => References(corner, node.Object) is [{ } cell] ? Position(node, cell, cancellationToken) : null).ToArray();
                if ((cells[0] ?? cells[1]) is { } first)
                {
                    (int Row, int Column) last = cells[2] ?? (first.Row + 40, first.Column + 10);
                    calls.AddRange(Enumerable.Range(first.Column, Math.Clamp(last.Column - first.Column + 1, 1, 26))
                        .Select(column => Of(node.Object, Table, "GetColumnHeader", "i", body => body.Int32(column))));
                    // The upper corner is the titles' when there are any; between them and the second point rows are at least so high.
                    const int LeastRow = 14;
                    int top = Math.Max(0, first.Row - (cells[0] == null ? place.Height / 6 / LeastRow : 0));
                    for (int row = top; row <= Math.Min(last.Row, top + 120); row++)
                        for (int column = first.Column; column <= Math.Min(last.Column, first.Column + 25) && calls.Count < 1000; column++)
                        {
                            (int r, int c) = (row, column);
                            calls.Add(Of(node.Object, Table, "GetAccessibleAt", "ii", body => body.Int32(r).Int32(c)));
                        }
                }
            }
            if (calls.Count == 0)
            {
                int from = FirstShown(node, cancellationToken), count = Math.Min(MaxChildren, node.ChildCount - from);
                calls.AddRange(Enumerable.Range(from, count).Select(i => ChildAt(node, i)));
                node.Unread = node.ChildCount - from - count;
                if ((node.IsPage ? node : node.Page) is { } page)
                    page.Above |= from > 0;
            }
            return calls;
        }

        private static DBusCall ChildAt(Node node, int index) => Of(node.Object, Accessible, "GetChildAtIndex", "i", body => body.Int32(index));

        // Of the many paragraphs of a long page only some show, and they are one below the other.
        private int FirstShown(Node node, CancellationToken cancellationToken)
        {
            ScreenRect clip = node.IsPage || node.Clip.IsEmpty ? node.Extents : node.Clip;
            int low = 0, high = node.ChildCount;
            while (low < high && !clip.IsEmpty)
            {
                int middle = (low + high) / 2;
                ScreenRect place = References(_bus.Call(ChildAt(node, middle), Limit, cancellationToken), node.Object) is [{ } child]
                    ? Rectangle(_bus.Call(Of(child, Component, "GetExtents", "u", body => body.UInt32(IsGtk4(node) ? 1u : 0u)), Limit, cancellationToken)) : default;
                if (!place.IsEmpty && place.Bottom <= clip.Y)
                    low = middle + 1;
                else
                    high = middle;
            }
            return low == node.ChildCount ? 0 : low;
        }

        private (int Row, int Column)? Position(Node table, AtSpiObject cell, CancellationToken cancellationToken)
        {
            if (_bus.Call(Of(cell, Accessible, "GetIndexInParent"), Limit, cancellationToken).AsNumber() is not { } index || index < 0)
                return null;
            DBusReply[] place = _bus.CallAll(new[] { "GetRowAtIndex", "GetColumnAtIndex" }
                .Select(member => Of(table.Object, Table, member, "i", body => body.Int32((int)index))).ToArray(), Limit, cancellationToken);
            return place[0].AsNumber() is { } row && place[1].AsNumber() is { } column && row >= 0 && column >= 0 ? ((int)row, (int)column) : null;
        }

        private static IEnumerable<Node> All(Node node) => node.Children.SelectMany(All).Prepend(node);

        // Texts, values, and a hint for a control without a name.
        private void Details(List<Node> roots, CancellationToken cancellationToken)
        {
            Node[] all = roots.SelectMany(All).ToArray();
            Node[] texts = all.Where(node => node.HoldsText).ToArray();
            Node[] values = all.Where(node => node.Has(Value) && node.Role is 15 or 42 or 48 or 51 or 52 or 103).ToArray();
            Node[] pages = all.Where(node => node.IsPage && node.Has(Document)).ToArray(), fields = all.Where(node => node.Is(State.Editable)).ToArray();
            DBusReply[] attributes = _bus.CallAll([.. pages.Select(page => Of(page.Object, Document, "GetAttributes")), .. fields.Select(field => Of(field.Object, Accessible, "GetAttributes"))],
                Limit, cancellationToken);
            for (int i = 0; i < pages.Length; i++)
                pages[i].Address = Pairs(attributes[i]).FirstOrDefault(pair => pair.Name is "DocURL" or "URI").Value;
            // The terminal inside a program made with web technology (xterm.js, in code editors) is a text field to AT-SPI.
            for (int i = 0; i < fields.Length; i++)
                fields[i].IsTerminal = Pairs(attributes[pages.Length + i]).Any(pair => pair.Name == "class" && pair.Value.Contains("xterm", StringComparison.Ordinal));
            Node[] nameless = all.Where(node => string.IsNullOrWhiteSpace(node.Name) && RoleOf(node, false) is "button" or "link" or "checkbox" or "radio" or "switch"
                or "menuitem" or "menuitemcheckbox" or "menuitemradio" or "tab" or "combobox" or "textbox" or "spinbutton" or "slider" or "img").ToArray();
            DBusReply[] replies = _bus.CallAll(
            [
                .. texts.Select(node => Get(node.Object, Text, "CharacterCount")),
                .. values.SelectMany(node => new[] { "CurrentValue", "MinimumValue", "MaximumValue" }.Select(property => Get(node.Object, Value, property))),
                .. nameless.SelectMany(node => new[] { Get(node.Object, Accessible, "Description"), Of(node.Object, Accessible, "GetRelationSet") }),
            ], Limit, cancellationToken);
            for (int i = 0; i < texts.Length; i++)
                texts[i].Length = (int)(replies[i].AsNumber() ?? 0);
            for (int i = 0, at = texts.Length; i < values.Length; i++, at += 3)
                if (replies[at].AsNumber() is not { } number)
                    continue;
                else if (values[i].Role == 48)
                    (values[i].Above, values[i].Below) = values[i].Extents.Width > values[i].Extents.Height ? default
                        : (number > (replies[at + 1].AsNumber() ?? number), number < (replies[at + 2].AsNumber() ?? number));
                else
                    values[i].Value = Number(number) + (values[i].Role != 52 && replies[at + 1].AsNumber() is { } low && replies[at + 2].AsNumber() is { } high && high > low
                        ? $" ({Number(low)} to {Number(high)})" : "");
            var labels = new List<(Node Node, AtSpiObject Label)>();
            for (int i = 0, at = texts.Length + values.Length * 3; i < nameless.Length; i++, at += 2)
            {
                nameless[i].Description = replies[at].AsString();
                if (LabelledBy(replies[at + 1]) is { } label)
                    labels.Add((nameless[i], label));
            }
            replies = _bus.CallAll(labels.SelectMany(one => new[]
            {
                Get(one.Label, Accessible, "Name"), Of(one.Label, Text, "GetText", "ii", body => body.Int32(0).Int32(-1)),
            }).ToArray(), Limit, cancellationToken);
            for (int i = 0; i < labels.Count; i++)
                labels[i].Node.Name = replies[i * 2].AsString() is { Length: > 0 } name ? name : replies[i * 2 + 1].AsString();
            MarkPasswords(all);

            foreach (Node node in texts.Where(node => node.Length > 0 && node.Is(State.Focused)))
                if (_bus.Call(Of(node.Object, Text, "GetSelection", "i", body => body.Int32(0)), Limit, cancellationToken) is { Signature: "ii" } selection)
                {
                    DBusReader reader = selection.Read();
                    node.Selection = Math.Abs(reader.Int32() - reader.Int32());
                }
            ReadTexts(texts.Where(node => node.Length > 0 && !node.IsPassword).ToArray(), cancellationToken);
        }

        private static List<(string Name, string Value)> Pairs(DBusReply reply)
        {
            var pairs = new List<(string, string)>();
            if (reply.Signature != "a{ss}")
                return pairs;
            DBusReader reader = reply.Read();
            for (int end = reader.ArrayEnd(8); reader.Before(end);)
            {
                reader.Align(8);
                pairs.Add((reader.String(), reader.String()));
            }
            return pairs;
        }

        // GTK 4 tells of a password field only when a program uses its widget for that. An entry that was told to show
        // dots looks like any other and gives its text away, so there the label decides: its name, or the text before it.
        private void MarkPasswords(IEnumerable<Node> nodes)
        {
            string? before = null;
            foreach (Node node in nodes)
            {
                if (IsGtk4(node) && node.Is(State.Editable) && !node.Is(State.MultiLine) && AsksForPassword().IsMatch((string.IsNullOrWhiteSpace(node.Name) ? before : node.Name) ?? ""))
                    node.Object.IsPassword = true;
                if (node.Role is 29 or 116 && !string.IsNullOrWhiteSpace(node.Name))
                    before = node.Name;
            }
        }

        [GeneratedRegex(@"\b(password|passphrase|passcode|pin)\b|passwort|kennwort|mot de passe|contraseña|\bsenha\b|palavra-passe|wachtwoord|hasło|lösenord|пароль|密码|密碼|口令|パスワード|暗証番号|비밀번호|암호",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        internal static partial Regex AsksForPassword();

        // The label a relation set names: how GTK ties "Search for:" to the field beside it.
        private static AtSpiObject? LabelledBy(DBusReply relations)
        {
            const uint LabelledByRelation = 2;
            if (relations.Signature != "a(ua(so))")
                return null;
            DBusReader reader = relations.Read();
            for (int end = reader.ArrayEnd(8); reader.Before(end);)
            {
                reader.Align(8);
                uint type = reader.UInt32();
                for (int targets = reader.ArrayEnd(8); reader.Before(targets);)
                {
                    reader.Align(8);
                    var target = new AtSpiObject(reader.String(), reader.String(), 0);
                    if (type == LabelledByRelation)
                        return target;
                }
            }
            return null;
        }

        private static string Number(double value) => value.ToString("0.###", CultureInfo.InvariantCulture);

        // A short text whole; of a long one what shows, found by the characters in two corners.
        private void ReadTexts(Node[] texts, CancellationToken cancellationToken)
        {
            Node[] longer = texts.Where(node => node.Length > WholeText && !node.Extents.IsEmpty).ToArray();
            DBusReply[] corners = _bus.CallAll(longer.SelectMany(node => new[] { (node.Extents.X + 3, node.Extents.Y + 3), (node.Extents.Right - 3, node.Extents.Bottom - 3) }
                .Select(point => Of(node.Object, Text, "GetOffsetAtPoint", "iiu", body => body.Int32(point.Item1).Int32(point.Item2).UInt32(IsGtk4(node) ? 1u : 0u))))
                .ToArray(), Limit, cancellationToken);
            var ranges = texts.ToDictionary(node => node, node => (Start: 0, End: Math.Min(node.Length, MaxText)));
            for (int i = 0; i < longer.Length; i++)
            {
                int first = (int)(corners[i * 2].AsNumber() ?? -1), last = (int)(corners[i * 2 + 1].AsNumber() ?? -1);
                if (first < 0)
                    continue;
                if (last <= first)
                    last = longer[i].Length;  // the last line ends above the lower corner
                ranges[longer[i]] = (first, Math.Min(Math.Min(last + 1, longer[i].Length), first + MaxText));
            }
            DBusReply[] contents = _bus.CallAll(texts.Select(node => Of(node.Object, Text, "GetText", "ii",
                body => body.Int32(ranges[node].Start).Int32(ranges[node].End))).ToArray(), Limit, cancellationToken);
            for (int i = 0; i < texts.Length; i++)
                if (contents[i].AsString() is { } content)
                    (texts[i].Value, texts[i].Before, texts[i].After) = (content, ranges[texts[i]].Start, texts[i].Length - ranges[texts[i]].End);
        }

        // ------------------------------------------------------------------ as elements

        // AT-SPI's role numbers, which are the same in every version, as WAI-ARIA names.
        private static string RoleOf(Node node, bool topLevel) => node.Role switch
        {
            2 or 101 or 102 => topLevel ? "dialog" : "alert",
            6 or 18 => "canvas",
            7 => "checkbox",
            8 => "menuitemcheckbox",
            10 or 57 => "columnheader",
            11 => "combobox",
            13 or 26 or 27 or 100 or 80 => node.Is(State.Selectable) ? "option" : "img",
            15 or 51 => "slider",
            16 or 9 or 19 or 22 => "dialog",
            23 or 69 or 28 => topLevel ? "window" : "generic",
            29 or 116 or 1 => "text",
            31 => "list",
            98 => "listbox",
            32 => node.Is(State.Selectable) ? "option" : "listitem",
            33 => node.Object.IsMenuEntry && !string.IsNullOrWhiteSpace(node.Name) ? "menuitem" : "menu",
            41 => "menu",
            34 => "menubar",
            35 or 59 => "menuitem",
            37 => "tab",
            38 => "tablist",
            40 => "textbox",
            42 => "progressbar",
            43 or 62 or 129 => "button",
            44 => "radio",
            45 => "menuitemradio",
            47 or 58 => "rowheader",
            48 => "scrollbar",
            50 => "separator",
            52 => "spinbutton",
            54 => "status",
            55 => "table",
            56 => "cell",
            60 => "terminal",
            61 or 76 or 77 or 79 or 12 => node.Is(State.Editable) && !node.Is(State.ReadOnly) ? "textbox" : "text",
            63 => "toolbar",
            64 => "tooltip",
            65 => "tree",
            66 => "treegrid",
            73 => "paragraph",
            81 => "caption",
            82 or 92 or 93 or 94 or 95 or 96 => "document",
            83 => "heading",
            88 => "link",
            90 => "row",
            91 => "treeitem",
            103 => "meter",
            107 => "video",
            130 => "switch",
            _ => "generic",
        };

        private UiElement Convert(Node node, ScreenRect window, bool topLevel)
        {
            string role = RoleOf(node, topLevel);
            ElementState state = ElementState.None;
            void Set(int from, ElementState to) => state |= node.Is(from) ? to : ElementState.None;
            Set(State.Focused, ElementState.Focused);
            Set(State.Selected, ElementState.Selected);
            Set(State.Checked, node.Role == 62 ? ElementState.Pressed : ElementState.Checked);
            Set(State.Indeterminate, ElementState.Mixed);
            Set(State.Pressed, ElementState.Pressed);
            Set(State.Expanded, ElementState.Expanded);
            Set(State.MultiLine, ElementState.MultiLine);
            Set(State.Focusable, ElementState.Reachable);
            Set(State.Selectable, ElementState.Reachable);
            if (node.Is(State.Expandable) && !node.Is(State.Expanded))
                state |= ElementState.Collapsed;
            if (node.Is(State.Editable) && !node.Is(State.ReadOnly) && !node.IsPassword)
                state |= ElementState.Editable;
            if (node.IsPassword)
                state |= ElementState.Password;
            if (node.Role == 60 || node.IsTerminal)
                state |= ElementState.Terminal;
            if (node.Object.IsOver)
                state |= ElementState.Over;
            if (!node.Is(State.Sensitive) && role is "button" or "checkbox" or "radio" or "switch" or "menuitem" or "menuitemcheckbox" or "menuitemradio" or "textbox"
                or "combobox" or "spinbutton" or "slider" or "link" or "option")
                state |= ElementState.Disabled;
            ScreenRect place = node.Extents;
            double scale = node.Object.Scale;
            if (scale != 1)
                place = new ScreenRect((int)(place.X * scale), (int)(place.Y * scale), (int)(place.Width * scale), (int)(place.Height * scale));
            if (IsGtk4(node) && !place.IsEmpty)
                place = place with { X = place.X + window.X, Y = place.Y + window.Y };
            string? name = string.IsNullOrWhiteSpace(node.Name) ? node.Description : node.Name;
            // Qt gives the markup of a rich text label.
            if (name != null && name.Contains("</", StringComparison.Ordinal))
                name = Markup().Replace(name, "");
            UiElement? rest = SnapshotText.Rest(node.Above, node.Below, place);
            if (role == "scrollbar" && rest != null)
                return rest;
            foreach (Node child in node.Role is 33 or 34 or 41 ? node.Children : [])
                child.Object.IsMenuEntry = true;
            List<UiElement> children = node.Children.Select(child => Convert(child, window, topLevel: false)).ToList();
            if (rest != null)
                children.Add(rest);
            // Qt has a scroll bar in a box of its own. A text is there whole, or says itself how much of it is missing.
            if (role == "generic" && children is [var only] && SnapshotText.IsRest(only))
                return only;
            if (node.Is(State.MultiLine) || children.Any(child => child.Is(ElementState.MultiLine)))
                children.RemoveAll(SnapshotText.IsRest);
            return new UiElement
            {
                Handle = node.Object, Role = role, Name = name, Value = node.IsPassword ? null : node.Value, State = state, Bounds = place,
                TextBefore = node.Before, TextAfter = node.After, SelectedText = node.Selection, Unread = node.Unread, Children = children, Address = node.Address,
            };
        }

        [GeneratedRegex("</?[a-zA-Z][^<>]*>")]
        private static partial Regex Markup();

        // ------------------------------------------------------------------ operating

        // The names toolkits give the action a click performs, the most specific first.
        private static readonly string[] ClickActions = ["click", "press", "jump", "toggle", "check", "uncheck", "open", "showmenu", "activate"];

        /// <summary>Do the action of <paramref name="element"/> that a click on it does. False when it has none.</summary>
        public bool Press(AtSpiObject element, CancellationToken cancellationToken)
        {
            DBusReply reply = _bus.Call(Of(element, Action, "GetActions"), Limit, cancellationToken);
            if (reply.Signature != "a(sss)")
                return false;
            var actions = new List<string>();
            DBusReader reader = reply.Read();
            for (int end = reader.ArrayEnd(8); reader.Before(end);)
            {
                reader.Align(8);
                actions.Add(reader.String().Replace(" ", "").ToLowerInvariant());
                reader.String();
                reader.String();
            }
            int index = ClickActions.Select(name => actions.IndexOf(name)).FirstOrDefault(found => found >= 0, -1);
            return index >= 0 && Does(Of(element, Action, "DoAction", "i", body => body.Int32(index)), cancellationToken);
        }

        public bool Focus(AtSpiObject element, CancellationToken cancellationToken) => Does(Of(element, Component, "GrabFocus"), cancellationToken);

        // A program that opens a dialog in the middle of an action answers only when the dialog is closed: no answer means that it is at it.
        private bool Does(DBusCall call, CancellationToken cancellationToken)
        {
            try
            {
                return _bus.Call(call, TimeSpan.FromSeconds(1), cancellationToken).AsNumber() is 1;
            }
            catch (TimeoutException)
            {
                return true;
            }
        }

        /// <summary>Put <paramref name="text"/> at the cursor, in place of the selection, or in place of everything.</summary>
        public Insertion Insert(AtSpiObject element, string text, bool replace, CancellationToken cancellationToken)
        {
            List<Node> found = Load([new Node(element)], all: true, cancellationToken);
            if (found.Count == 0 || !found[0].Has(EditableText) || !found[0].Has(Text) || found[0].IsPassword)
                return Insertion.Refused;
            // Places in a text are the toolkit's own numbers: characters for most, UTF-16 units for Qt. That -1 is the end
            // is not true of all of them.
            int Number(string property) => (int)(_bus.Call(Get(element, Text, property), Limit, cancellationToken).AsNumber() ?? 0);
            string Content()
            {
                int end = Number("CharacterCount");
                return _bus.Call(Of(element, Text, "GetText", "ii", body => body.Int32(0).Int32(end)), Limit, cancellationToken).AsString() ?? "";
            }
            // GTK and Qt have changed the text when they answer. Another program may only have passed it on to where its page is kept.
            Insertion Seen(DBusReply reply, string old)
            {
                if (!reply.Ok || reply.AsNumber() is 0)
                    return Insertion.Refused;
                bool direct = _toolkits.GetValueOrDefault(element.Bus) is Toolkit.Gtk3 or Toolkit.Gtk4 or Toolkit.Qt;
                for (var clock = Stopwatch.StartNew(); Content() == old;)
                {
                    if (direct || clock.ElapsedMilliseconds > 3000)
                        return direct ? Insertion.Refused : Insertion.Unconfirmed;
                    if (cancellationToken.WaitHandle.WaitOne(50))
                        throw new OperationCanceledException(cancellationToken);
                }
                return Insertion.Done;
            }
            string before = Content();
            Insertion insertion = Insertion.Done;
            if (replace)
            {
                if (before != text)
                    insertion = Seen(_bus.Call(Of(element, EditableText, "SetTextContents", "s", body => body.String(text)), Limit, cancellationToken), before);
                if (insertion != Insertion.Done)
                    return insertion;
            }
            else
            {
                int at = Number("CaretOffset");
                DBusReply selection = _bus.Call(Of(element, Text, "GetSelection", "i", body => body.Int32(0)), Limit, cancellationToken);
                if (selection.Signature == "ii")
                {
                    DBusReader reader = selection.Read();
                    (int start, int end) = (reader.Int32(), reader.Int32());
                    if (start > end)
                        (start, end) = (end, start);
                    if (start >= 0 && end > start)
                    {
                        _bus.Call(Of(element, EditableText, "DeleteText", "ii", body => body.Int32(start).Int32(end)), Limit, cancellationToken);
                        at = start;
                        before = Content();
                    }
                }
                int length = Number("CharacterCount");
                int size = _toolkits.GetValueOrDefault(element.Bus) == Toolkit.Qt ? text.Length : Encoding.UTF8.GetByteCount(text);
                if (text.Length > 0)
                    insertion = Seen(_bus.Call(Of(element, EditableText, "InsertText", "isi", body => body.Int32(at).String(text).Int32(size)), Limit, cancellationToken), before);
                if (insertion == Insertion.Done)
                    _bus.Call(Of(element, Text, "SetCaretOffset", "i", body => body.Int32(at + Number("CharacterCount") - length)), Limit, cancellationToken);
                return insertion;
            }
            _bus.Call(Of(element, Text, "SetCaretOffset", "i", body => body.Int32(Number("CharacterCount"))), Limit, cancellationToken);
            return Insertion.Done;
        }
    }
}
