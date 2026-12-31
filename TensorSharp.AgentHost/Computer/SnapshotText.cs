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
using System.Globalization;
using System.Linq;
using System.Text;

namespace TensorSharp.AgentHost.Computer
{
    /// <summary>
    /// A window as text in the manner of Playwright's snapshots: one line per element, indented under what contains
    /// it, <c>- role "name" [state] [ref=e12]: value</c>. Containers that say nothing are left out, elements stand
    /// in reading order, and the text has a bound, because a local model reads one at every step: what does not fit
    /// is replaced by a line that says how much is missing and how to see it.
    /// </summary>
    internal sealed class SnapshotText
    {
        /// <summary>
        /// Characters a window's snapshot may have, about 2,000 tokens. Ordinary windows take 300 to 1,700 and a
        /// dense web page over a whole screen 4,000 to 5,500.
        /// </summary>
        public const int WindowLimit = 6000;

        /// <summary>Characters of the snapshot of one element, asked for by its ref.</summary>
        public const int ElementLimit = 12000;

        // How much of a long list or text is shown, tried in turn until the whole fits.
        private static readonly (int Rows, int Text, int Name)[] Levels = [(80, 2000, 200), (40, 800, 120), (20, 300, 80), (8, 120, 60)];

        private static readonly HashSet<string> Interactive = new(StringComparer.Ordinal)
        {
            "button", "checkbox", "radio", "switch", "combobox", "textbox", "spinbutton", "slider", "link", "menuitem", "menuitemcheckbox",
            "menuitemradio", "tab", "option", "treeitem", "canvas", "document", "terminal",
        };

        // Children of these are in an order already; elsewhere the position on the screen gives it.
        private static readonly HashSet<string> Ordered = new(StringComparer.Ordinal)
        {
            "document", "list", "listbox", "table", "grid", "treegrid", "tree", "row", "menu", "menubar", "tablist",
        };

        private sealed class Node
        {
            public required UiElement Element { get; init; }
            public string? Name { get; set; }
            public string? Value { get; init; }
            public List<Node> Children { get; set; } = new();
            public bool Collapsed { get; set; }
            public string Role => Element.Role;
            public bool IsText => Role == "text" && Children.Count == 0;
            public int Count => Children.Sum(child => 1 + child.Count);
            public bool HasFocus => Element.Is(ElementState.Focused) || Children.Any(child => child.HasFocus);
        }

        private readonly Func<UiElement, string> _refOf;
        private readonly bool _wholeWindow;
        private readonly long _area;
        private readonly StringBuilder _text = new();
        private (int Rows, int Text, int Name) _level;

        private SnapshotText(UiElement root, Func<UiElement, string> refOf, bool wholeWindow)
        {
            _refOf = refOf;
            _wholeWindow = wholeWindow;
            _area = Area(root);
        }

        /// <param name="refOf">Names an element that is written with a ref.</param>
        /// <param name="wholeWindow">Whether <paramref name="root"/> is a window, whose own line is left out, or one element asked for by its ref.</param>
        public static string Write(UiElement root, Func<UiElement, string> refOf, bool wholeWindow, int? limit = null)
        {
            var writer = new SnapshotText(root, refOf, wholeWindow);
            List<Node> nodes = wholeWindow
                ? Simplify(root.Children, root.Role, root.Bounds, root.Role == "document")
                : Simplify([root], "generic", root.Bounds, false);
            return writer.Fit(nodes, limit ?? (wholeWindow ? WindowLimit : ElementLimit));
        }

        // ------------------------------------------------------------------ what is worth a line

        private static List<Node> Simplify(IReadOnlyList<UiElement> elements, string parentRole, ScreenRect clip, bool document)
        {
            List<Node> nodes = (parentRole is "table" or "treegrid" or "grid" or "tree" ? Rows(elements)
                : document || Ordered.Contains(parentRole) ? elements : ReadingOrder(elements))
                .SelectMany(element => Simplify(element, clip, document)).ToList();
            // The label of a field that has its name from it.
            for (int i = nodes.Count - 1; i > 0; i--)
                if (nodes[i - 1].IsText && nodes[i].Name != null && OneLine(nodes[i - 1].Value) == nodes[i].Name)
                    nodes.RemoveAt(i - 1);
            return nodes;
        }

        private static IEnumerable<Node> Simplify(UiElement element, ScreenRect clip, bool document)
        {
            if (element.Role is "separator" or "scrollbar")
                return [];
            // Outside of what its container shows. Some containers have no size of their own, but their content does.
            if (!element.Bounds.IsEmpty && !clip.IsEmpty && element.Bounds.Intersect(clip).IsEmpty && element.Children.Count == 0
                && !element.Is(ElementState.Over))
                return [];
            ScreenRect inner = element.Role == "document" && !element.Bounds.IsEmpty && !clip.IsEmpty ? clip.Intersect(element.Bounds) : clip;
            document |= element.Role == "document";
            List<Node> children = Simplify(element.Children, element.Role, inner, document);

            string? name = OneLine(element.Name), value = Trimmed(element.Value);
            if (element.Role == "text")
            {
                string? text = value ?? name;
                if (children.Count > 0 && children.All(child => child.IsText))
                    children.Clear();
                if (children.Count > 0)
                    return children;
                return text == null ? [] : [new Node { Element = element, Value = text }];
            }
            // A label inside that repeats the name says nothing more.
            if (name != null)
                children.RemoveAll(child => child.IsText && name.Contains(OneLine(child.Value)!, StringComparison.OrdinalIgnoreCase));

            bool inline = element.Role is "paragraph" or "heading" or "link" or "button" or "listitem" or "option" or "menuitem" or "tab" or "cell"
                or "columnheader" or "rowheader" or "caption" or "status" or "alert" || (document && element.Role == "generic");
            if (inline && name == null && children.Any(child => child.IsText)
                && children.All(child => child.IsText || (child.Role == "img" && child.Children.Count == 0)))
            {
                children.RemoveAll(child => !child.IsText);
                string joined = OneLine(string.Join(document ? "" : " ", children.Select(child => child.Element.Value ?? child.Element.Name)))!;
                if (element.Role == "generic" && !element.Is(ElementState.Reachable))
                    return [new Node { Element = children[0].Element, Value = joined }];
                name = joined;
                children.Clear();
            }

            // The strokes between the links of a bar or a path.
            if (children.Any(child => !child.IsText) && element.Role is not ("cell" or "columnheader" or "rowheader"))
                children.RemoveAll(child => child.IsText && child.Value!.All(c => c is '|' or '·' or '•' or '»' or '›' or ',' or ' '));

            var node = new Node { Element = element, Name = name, Value = value == name ? null : value, Children = children };
            bool plain = !element.Is(ElementState.Reachable | ElementState.Editable) && value == null;
            if (name == null && value == null && children.Count == 0 && element.Unread == 0
                && (plain && element.Role is "generic" or "row" or "list" or "img" or "paragraph" or "listitem" or "toolbar" or "table" or "status"
                    || element.Role == "cell" || element.Is(ElementState.Disabled)))
                return [];
            if (element.Role == "generic" && children.Count > 0 && element.Unread == 0 && value == null
                && (name == null || children.Count == 1))
                return children;
            // A button around the button that does the work (GTK 4's menu buttons).
            if (children.Count == 1 && children[0].Role == element.Role && (name == null || children[0].Name == name) && value == null)
                return children;
            if (element.Role == "listitem" && name == null && value == null && plain && children.Count == 1)
                return children;
            // A cell of one thing is that thing, and one of an icon's name beside the same text is that text.
            if (element.Role == "cell" && name == null && value == null && children.Count > 0
                && (children.Count == 1 || children.All(child => child.Children.Count == 0 && child.Name != null && child.Name == children[0].Name)))
                return children.Take(1);
            return [node];
        }

        /// <summary>From the top down and from left to right; that there is more follows what shows.</summary>
        internal static IReadOnlyList<UiElement> ReadingOrder(IReadOnlyList<UiElement> elements) =>
            elements.Count < 2 ? elements : Lines(elements).SelectMany(line => line).OrderBy(IsRest).ToArray();

        // Some toolkits give a table's cells one after the other instead of its rows.
        private static IReadOnlyList<UiElement> Rows(IReadOnlyList<UiElement> elements)
        {
            if (elements.Count < 2 || !elements.All(element => element.Role is "cell" or "columnheader" or "rowheader"))
                return elements;
            const ElementState Shared = ElementState.Reachable | ElementState.Selected | ElementState.Focused | ElementState.Expanded | ElementState.Collapsed;
            return Lines(elements).Select(line => new UiElement
            {
                Handle = line[0].Handle, Role = "row", Bounds = line.Select(Place).Aggregate(Around), Children = line,
                State = line.Aggregate(ElementState.None, (state, cell) => state | cell.State) & Shared,
            }).ToArray();
        }

        // The elements that share most of their height with the first one of a line are on it.
        private static List<UiElement[]> Lines(IReadOnlyList<UiElement> elements)
        {
            var placed = new List<(UiElement Element, ScreenRect Place)>(elements.Count);
            foreach (UiElement element in elements)
                // One without a place stays where it is in the order.
                placed.Add((element, Place(element) is { IsEmpty: false } place ? place : placed.Count > 0 ? placed[^1].Place : default));
            var lines = new List<UiElement[]>();
            var line = new List<(UiElement Element, ScreenRect Place)>();
            foreach (var next in placed.OrderBy(one => one.Place.Y))
            {
                if (line.Count > 0)
                {
                    ScreenRect first = line[0].Place;
                    int shared = Math.Min(first.Bottom, next.Place.Bottom) - Math.Max(first.Y, next.Place.Y);
                    if (shared * 2 < Math.Min(first.Height, next.Place.Height))
                    {
                        lines.Add(line.OrderBy(one => one.Place.X).Select(one => one.Element).ToArray());
                        line.Clear();
                    }
                }
                line.Add(next);
            }
            lines.Add(line.OrderBy(one => one.Place.X).Select(one => one.Element).ToArray());
            return lines;
        }

        // Where an element shows something: containers reach under what lies over them.
        private static ScreenRect Place(UiElement element)
        {
            ScreenRect content = element.Children.Select(Place).Aggregate(default(ScreenRect), Around);
            ScreenRect shown = element.Bounds.IsEmpty ? content : content.Intersect(element.Bounds);
            return shown.IsEmpty ? element.Bounds : shown;
        }

        private static ScreenRect Around(ScreenRect one, ScreenRect other)
        {
            if (one.IsEmpty || other.IsEmpty)
                return one.IsEmpty ? other : one;
            int x = Math.Min(one.X, other.X), y = Math.Min(one.Y, other.Y);
            return new ScreenRect(x, y, Math.Max(one.Right, other.Right) - x, Math.Max(one.Bottom, other.Bottom) - y);
        }

        private static long Area(UiElement element) => element.Bounds.IsEmpty ? 0 : (long)element.Bounds.Width * element.Bounds.Height;

        // ------------------------------------------------------------------ within the bound

        private string Fit(List<Node> nodes, int limit)
        {
            foreach (var level in Levels)
            {
                _level = level;
                if (Render(nodes).Length <= limit)
                    return _text.ToString();
            }
            // Leave out whole parts: the smallest one that makes the rest fit, else the largest, never the one with the focus.
            while (_text.Length > limit)
            {
                int over = _text.Length - limit;
                var parts = Parts(nodes).Select(node => (Node: node, Size: Render([node]).Length)).Where(part => part.Size > 200)
                    .OrderBy(part => part.Size).ToList();
                if (parts.Count == 0)
                    break;
                Node chosen = parts.FirstOrDefault(part => part.Size > over + 120).Node ?? parts[^1].Node;
                chosen.Collapsed = true;
                Render(nodes);
            }
            return _text.Length <= limit ? _text.ToString() : Cut(_text.ToString(), limit);
        }

        // Many elements side by side, as on a crowded page: the first ones, and the lines around the focus, such as the
        // field for an answer under a long conversation.
        private static string Cut(string text, int limit)
        {
            const string Missing = "- (some are left out here: take a snapshot of one ref to see all of that part)\n";
            int After(int at) => text.IndexOf('\n', Math.Min(at, text.Length - 1)) is >= 0 and var end ? end + 1 : text.Length;
            int Before(int at) => at <= 0 ? 0 : text.LastIndexOf('\n', at) + 1;
            int first = Before(limit - Missing.Length), focus = text.LastIndexOf(" [focused]", StringComparison.Ordinal);
            if (focus < first)
                return text[..first] + Missing;
            int from = Before(focus - limit / 8), to = After(Math.Max(focus, from + limit / 4));
            return text[..Before(limit - 2 * Missing.Length - (to - from))] + Missing + text[from..to] + (to < text.Length ? Missing : "");
        }

        private static IEnumerable<Node> Parts(IEnumerable<Node> nodes) => nodes.Where(node => !node.Collapsed)
            .SelectMany(node => node.Children.Count > 0 && !node.HasFocus ? Parts(node.Children).Prepend(node) : Parts(node.Children));

        private StringBuilder Render(List<Node> nodes)
        {
            _text.Clear();
            WriteAll(nodes, null, 0);
            return _text;
        }

        private void WriteAll(List<Node> nodes, Node? parent, int depth)
        {
            for (int start = 0; start < nodes.Count;)
            {
                int end = start + 1;
                while (end < nodes.Count && nodes[end].Role == nodes[start].Role)
                    end++;
                int left = 0;
                for (int i = start; i < end; i++)
                {
                    if (i - start < _level.Rows || nodes[i].HasFocus || nodes[i].Element.Is(ElementState.Selected))
                        Write(nodes[i], depth);
                    else
                        left++;
                }
                if (left > 0)
                    More(parent, depth, Number(left) + " more");
                start = end;
            }
            if (parent is { Element.Unread: > 0 } && !parent.Collapsed)
                More(null, depth, Number(parent.Element.Unread) + " more");
        }

        // What the line about missing elements tells the reader to do: ask for the part they are in, if that shows more.
        private void More(Node? parent, int depth, string what) => _text.Append(' ', depth * 2).Append("- (").Append(what)
            .Append(parent == null || (!_wholeWindow && depth <= 1) ? "; scroll to see them)\n" : $"; snapshot ref {_refOf(parent.Element)} shows more)\n");

        private void Write(Node node, int depth)
        {
            UiElement element = node.Element;
            // A large part that takes the focus and says nothing about itself: an image, a map, the files of some file managers.
            bool drawn = (node.Role == "canvas" || node.Role == "generic" && node.Name == null) && node.Children.Count == 0 && node.Value == null
                && element.Is(ElementState.Reachable) && Area(element) * 10 >= _area && _area > 0;
            _text.Append(' ', depth * 2).Append("- ").Append(drawn ? "canvas" : node.Role);
            if (node.Name is { } name)
                _text.Append(" \"").Append(Shorten(name, _level.Name).Replace("\"", "\\\"")).Append('"');
            foreach (string state in States(element))
                _text.Append(" [").Append(state).Append(']');
            bool cutChildren = node.Collapsed || element.Unread > 0
                || node.Children.GroupBy(child => child.Role).Any(group => group.Count() > _level.Rows);
            string? value = element.Is(ElementState.Password) ? null : node.Value;
            bool cutValue = value != null && value.Length > _level.Text;
            if (cutChildren || cutValue || Interactive.Contains(node.Role) || element.Is(ElementState.Reachable | ElementState.Editable))
                _text.Append(" [ref=").Append(_refOf(element)).Append(']');

            if (node.Collapsed)
            {
                _text.Append(": (").Append(Number(node.Count)).Append(" elements; snapshot ref ").Append(_refOf(element)).Append(" shows them)\n");
                return;
            }
            // The cells of a row on its own line, as long as they are only text.
            if (node.Role == "row" && node.Children.Count > 0 && node.Children.All(cell => cell.Children.Count == 0
                && !cell.Element.Is(ElementState.Editable) && (cell.IsText || cell.Role is "cell" or "columnheader" or "rowheader")))
            {
                _text.Append(": ").AppendJoin(" | ", node.Children.Select(cell =>
                    Shorten(OneLine(cell.Value ?? cell.Name) ?? "", _level.Name))).Append('\n');
                return;
            }
            if (drawn)
            {
                _text.Append(": (only take_screenshot shows what is in it)\n");
                return;
            }
            WriteValue(element, value, cutValue, depth);
            WriteAll(node.Children, node, depth + 1);
        }

        private void WriteValue(UiElement element, string? value, bool cut, int depth)
        {
            if (value == null)
            {
                _text.Append('\n');
                return;
            }
            string shown = cut ? Start(value, _level.Text) : value;
            int before = element.TextBefore, after = element.TextAfter + (value.Length - shown.Length);
            string around = (before, after) switch
            {
                (0, 0) => "",
                (0, _) => $" ({Number(after)} more characters below)",
                (_, 0) => $" ({Number(before)} more characters above)",
                _ => $" ({Number(before)} more characters above, {Number(after)} below)",
            };
            // (Else a line that is added at the end would come after an empty one.)
            if (element.Role == "textbox" && after == 0 && element.Value!.EndsWith('\n')) around += " (its last line is empty)";
            _text.Append(':').Append(around);
            if (!shown.Contains('\n'))
            {
                _text.Append(' ').Append(shown).Append('\n');
                return;
            }
            _text.Append(" |\n");
            foreach (string line in shown.TrimEnd('\n').Split('\n'))
                _text.Append(' ', depth * 2 + 4).Append(line.TrimEnd('\r')).Append('\n');
        }

        private static IEnumerable<string> States(UiElement element)
        {
            if (element.Is(ElementState.Password)) yield return "password";
            if (element.Is(ElementState.Checked)) yield return "checked";
            if (element.Is(ElementState.Mixed)) yield return "checked=mixed";
            if (element.Is(ElementState.Pressed)) yield return "pressed";
            if (element.Is(ElementState.Selected)) yield return "selected";
            if (element.Is(ElementState.Expanded)) yield return "expanded";
            if (element.Is(ElementState.Collapsed) && element.Role is "row" or "treeitem") yield return "collapsed";
            if (element.Is(ElementState.Disabled)) yield return "disabled";
            if (element.Is(ElementState.Focused)) yield return "focused";
            if (element.SelectedText > 0) yield return $"{Number(element.SelectedText)} characters selected";
        }

        // ------------------------------------------------------------------ what is out of sight

        private sealed record RestMark(string Text);

        /// <summary>The line the platforms' readers add at the lower edge of a list or page that goes on out of sight; null when it does not.</summary>
        public static UiElement? Rest(bool above, bool below, ScreenRect of)
        {
            if (!above && !below)
                return null;
            string text = $"(more {(above && below ? "above and below" : above ? "above" : "below")}; scroll to see it)";
            return new UiElement { Handle = new RestMark(text), Role = "text", Value = text, Bounds = new ScreenRect(of.X, of.Bottom - 1, Math.Max(1, of.Width), 1) };
        }

        public static bool IsRest(UiElement element) => element.Handle is RestMark;

        // ------------------------------------------------------------------ words

        private static string Number(int count) => count.ToString("N0", CultureInfo.InvariantCulture);

        private static string Shorten(string text, int length) => text.Length <= length ? text : Start(text, length).TrimEnd() + "...";

        // The first characters, never half of one that takes two chars.
        private static string Start(string text, int length) => text[..(char.IsHighSurrogate(text[length - 1]) ? length - 1 : length)];

        private static string? Trimmed(string? text) => string.IsNullOrWhiteSpace(text) ? null
            : string.Concat(text.Trim('\r', '\n').Where(c => !IsPlaceholder(c))) is { Length: > 0 } rest ? rest : null;

        // What stands for an embedded object, and what an icon font draws a picture for.
        private static bool IsPlaceholder(char c) => c == '\uFFFC' || char.GetUnicodeCategory(c) == UnicodeCategory.PrivateUse;

        /// <summary>The text with every run of white space as one space; null when that leaves nothing.</summary>
        internal static string? OneLine(string? text)
        {
            if (string.IsNullOrWhiteSpace(text))
                return null;
            var line = new StringBuilder(text.Length);
            foreach (char c in text)
            {
                if (IsPlaceholder(c))
                    continue;
                if (!char.IsWhiteSpace(c))
                    line.Append(c);
                else if (line.Length > 0 && line[^1] != ' ')
                    line.Append(' ');
            }
            string result = line.ToString().TrimEnd();
            return result.Length == 0 ? null : result;
        }
    }
}
