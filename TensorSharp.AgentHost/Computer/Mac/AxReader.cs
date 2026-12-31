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
using System.Linq;
using System.Threading;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>
    /// Reads what a program shows from its <see cref="AxElement"/>s. Each question goes to the program and back, so an
    /// element is asked for all its facts at once, and one that is out of sight is not asked what is in it.
    /// </summary>
    internal sealed class AxReader
    {
        // More children than anyone sees at once: a table may have millions.
        private const int MaxChildren = 200;
        private const int MaxElements = 4000, MaxDepth = 200;

        // A text up to this long is read whole; of a longer one, only what shows.
        private const int WholeText = 600, MaxText = 6000;

        // After this, what has been read has to do.
        private static readonly TimeSpan Patience = TimeSpan.FromSeconds(4);

        private static readonly string[] Attributes =
        [
            "AXRole", "AXSubrole", "AXPosition", "AXSize", "AXTitle", "AXDescription", "AXEnabled", "AXFocused", "AXSelected", "AXExpanded", "AXDisclosing",
            "AXPlaceholderValue", "AXHelp", "AXNumberOfCharacters", "AXTitleUIElement", "AXMenuItemMarkChar", "AXMinValue", "AXMaxValue", "AXDOMClassList", "AXURL",
            "AXValue",
        ];

        private static readonly string[] WithoutValue = Attributes[..^1];

        // Parts of other elements that say nothing more, and the columns of tables, whose cells are in the rows as well.
        private static readonly HashSet<string> Skipped =
            ["AXScrollBar", "AXSplitter", "AXGrowArea", "AXRuler", "AXRulerMarker", "AXHandle", "AXValueIndicator", "AXMatte", "AXColumn", "AXApplication"];

        // What is in these is a part of how they are drawn, or in the menu they open.
        private static readonly HashSet<string> Leaves =
        [
            "AXStaticText", "AXTextField", "AXTextArea", "AXImage", "AXSlider", "AXPopUpButton", "AXMenuButton", "AXMenuItem", "AXMenuBarItem", "AXDisclosureTriangle",
            "AXProgressIndicator", "AXBusyIndicator", "AXLevelIndicator", "AXRelevanceIndicator", "AXColorWell", "AXDateTimeArea", "AXDateField", "AXTimeField", "AXHelpTag",
        ];

        // Of these, what is inside is read when they do not say themselves what they are.
        private static readonly HashSet<string> Labelled = ["AXButton", "AXLink", "AXCheckBox", "AXRadioButton"];

        // The buttons of a window's frame.
        private static readonly HashSet<string> FrameButtons = ["AXCloseButton", "AXMinimizeButton", "AXZoomButton", "AXFullScreenButton"];

        // The buttons that are known by what they do.
        private static readonly Dictionary<string, string> PartNames = new(StringComparer.Ordinal)
        {
            ["AXCloseButton"] = "Close window", ["AXMinimizeButton"] = "Minimize window", ["AXZoomButton"] = "Zoom window", ["AXFullScreenButton"] = "Full screen",
            ["AXIncrementArrow"] = "Increase", ["AXDecrementArrow"] = "Decrease",
        };

        /// <summary>Where an element is.</summary>
        /// <param name="Clip">The part of the screen in which it can be seen.</param>
        /// <param name="Over">In something that is open over the window, which does not cut it off.</param>
        private readonly record struct Place(string Parent, string? ParentKind, ScreenRect Clip, bool InRow = false, bool InDocument = false, bool Over = false);

        private readonly struct Facts(object?[] values)
        {
            public object? this[string attribute] => Array.IndexOf(Attributes, attribute) is var at && at < values.Length ? values[at] : null;

            public string? Words(string attribute) => this[attribute] is string text && !string.IsNullOrWhiteSpace(text) ? text : null;

            public double? Number(string attribute) => this[attribute] switch { double number => number, bool flag => flag ? 1 : 0, _ => null };

            public bool Is(string attribute) => Number(attribute) is { } number && number != 0;

            public ScreenRect Bounds => Rectangle(this["AXPosition"], this["AXSize"]);
        }

        private readonly CancellationToken _cancel;
        private readonly Func<int, bool> _skips;
        private readonly Stopwatch _clock = Stopwatch.StartNew();
        private int _left = MaxElements, _depth;
        private string? _title;
        private AxElement? _focus;

        // Whether what is being read goes on out of sight, and whether the row that is being read can be unfolded.
        private bool _above, _below, _folded;

        private AxReader(Func<int, bool> skips, CancellationToken cancellationToken) => (_skips, _cancel) = (skips, cancellationToken);

        /// <summary>What a window shows; null when it is gone.</summary>
        /// <param name="menuBar">The menu bar of its program.</param>
        /// <param name="focus">What has the keyboard in its program.</param>
        /// <param name="open">What the program has open over it: menus, and the lists of combo boxes.</param>
        /// <param name="skips">Whether the elements of a process are left out: a window may hold those of others.</param>
        public static UiElement? Window(AxElement window, ScreenRect bounds, AxElement? menuBar, AxElement? focus, IEnumerable<AxElement> open,
            Func<int, bool> skips, CancellationToken cancellationToken)
        {
            var reader = new AxReader(skips, cancellationToken) { _title = window.Get("AXTitle") as string, _focus = focus };
            if (reader.Read(window, new Place("", null, bounds)) is not { } root)
                return null;
            var parts = new List<UiElement>();
            // The first menu is the system's, not the program's.
            if (menuBar != null && reader.Read(menuBar, new Place("", null, default, Over: true)) is { } bar)
                parts.Add(bar with { State = bar.State | ElementState.Frame, Children = bar.Children.Skip(1).Select(entry => entry with { State = entry.State | ElementState.Frame }).ToArray() });
            parts.AddRange(root.Children);
            foreach (AxElement menu in open)
                if (reader.Read(menu, new Place("", null, default, Over: true)) is { } shown)
                    parts.Add(shown);
            return root with { Children = parts };
        }

        /// <summary>One element with what is in it, as it is now; null when it is gone.</summary>
        public static UiElement? Element(AxElement element, Func<int, bool> skips, CancellationToken cancellationToken)
        {
            // What shows of it depends on what it is in.
            var at = new Place("", null, default);
            AxElement? around = element.Get("AXParent") as AxElement;
            for (int steps = 0; around != null && steps < 200; steps++)
            {
                object?[] about = around.Get("AXRole", "AXSubrole", "AXPosition", "AXSize", "AXParent");
                if (about[0] is not string role || role == "AXApplication")
                    break;
                if (steps == 0)
                    at = at with { Parent = role, ParentKind = about[1] as string };
                bool own = HasOwnPlace(role), window = role == "AXWindow";
                if (own || window || role is "AXScrollArea" or "AXWebArea")
                    at = at with { Clip = Cut(Rectangle(about[2], about[3]), at.Clip) };
                at = at with { InRow = at.InRow || role == "AXRow", InDocument = at.InDocument || role == "AXWebArea", Over = own || role == "AXMenuBar" };
                if (own || window || at.Over)
                    break;
                around = about[4] as AxElement;
            }
            return new AxReader(skips, cancellationToken).Read(element, at, asked: true);
        }

        /// <summary>One element without what is in it; null when it is gone.</summary>
        public static UiElement? Alone(AxElement element, CancellationToken cancellationToken) =>
            new AxReader(_ => false, cancellationToken) { _left = 1 }.Read(element, new Place("", null, default), asked: true);

        private static bool HasOwnPlace(string role) => role is "AXMenu" or "AXSheet" or "AXPopover" or "AXDrawer";

        private static ScreenRect Rectangle(object? position, object? size) =>
            position is CGPoint at && size is CGSize extent ? new CGRect(at.X, at.Y, extent.Width, extent.Height).Rounded : default;

        // The part of a rectangle inside another; an empty one stands for no limit.
        private static ScreenRect Cut(ScreenRect place, ScreenRect clip) => clip == default ? place : place.IsEmpty ? clip : place.Intersect(clip);

        // ------------------------------------------------------------------ one element

        /// <param name="asked">It is the one asked for: then it counts when it is out of sight as well, without a place.</param>
        private UiElement? Read(AxElement element, Place at, bool asked = false)
        {
            _cancel.ThrowIfCancellationRequested();
            _left--;
            if (_skips(element.Pid))
                return null;
            // The text area of an editor or a log is in a scroll area and may hold megabytes: its length comes first.
            bool careful = at.Parent == "AXScrollArea";
            object?[] facts = element.Get(careful ? WithoutValue : Attributes);
            if (facts[0] is not string role || Skipped.Contains(role))
                return null;
            var about = new Facts(careful && role != "AXTextArea" ? [.. facts, element.Get("AXValue")] : facts);
            if (at.InRow && role == "AXDisclosureTriangle")
            {
                _folded |= !about.Is("AXValue");
                return null;
            }
            string? kind = about["AXSubrole"] as string;
            ScreenRect place = about.Bounds;
            if (HasOwnPlace(role))
                at = at with { Clip = place, Over = true };
            ScreenRect shown = Cut(place, at.Clip);
            // The menus of a program that has not been in front yet have no place, and can be opened all the same.
            if (place.IsEmpty ? Leaves.Contains(role) && role != "AXMenuBarItem" : shown.IsEmpty)
            {
                _above |= !place.IsEmpty && place.Bottom <= at.Clip.Y;
                _below |= !place.IsEmpty && place.Y >= at.Clip.Bottom;
                if (!asked)
                    return null;
            }

            // The cells of a table may all say that they have the focus while nothing has it.
            bool focused = about.Is("AXFocused") && (role != "AXCell" || asked || element.Equals(_focus)), password = kind == "AXSecureTextField";
            // An item of a collection, as files shown as icons are.
            bool item = role != "AXList" && at.ParentKind is "AXCollectionList" or "AXSectionList";
            string aria = item && role == "AXGroup" ? "option" : RoleOf(role, kind, at, focused);
            string? name = kind != null && PartNames.TryGetValue(kind, out string? part) ? part : about.Words("AXTitle") ?? about.Words("AXDescription");

            ElementState state = ElementState.None;
            void Mark(bool when, ElementState what) => state |= when ? what : ElementState.None;
            double? number = about.Number("AXValue");
            bool disabled = about.Number("AXEnabled") == 0, toggle = kind == "AXToggle";
            Mark(disabled && IsControl(aria), ElementState.Disabled);
            Mark(focused, ElementState.Focused);
            Mark(about.Is("AXSelected") || (aria == "tab" && number == 1), ElementState.Selected);
            Mark(toggle && number == 1, ElementState.Pressed);
            Mark(about["AXMenuItemMarkChar"] is string { Length: > 0 } || (number == 1 && aria is "checkbox" or "radio" or "switch"), ElementState.Checked);
            Mark(number == 2 && aria == "checkbox", ElementState.Mixed);
            Mark(about.Is("AXExpanded") || about.Is("AXDisclosing") || (role == "AXDisclosureTriangle" && number == 1), ElementState.Expanded);
            Mark(item || aria is "row" or "columnheader" or "option", ElementState.Reachable);
            Mark(at.Over, ElementState.Over);
            Mark(kind != null && FrameButtons.Contains(kind), ElementState.Frame);
            Mark(about["AXDOMClassList"] is object?[] classes && classes.OfType<string>().Any(one => one.Contains("xterm", StringComparison.Ordinal)), ElementState.Terminal);
            int selected = 0;
            if (role is "AXTextField" or "AXTextArea" or "AXComboBox" && aria != "text")
            {
                bool editable = !password && !disabled && (element.CanSet("AXValue") || element.CanSet("AXSelectedText"));
                Mark(password, ElementState.Password);
                Mark(editable, ElementState.Editable);
                Mark(role == "AXTextArea", ElementState.MultiLine);
                state |= ElementState.Reachable;
                if (role == "AXTextArea" && !editable && !disabled)
                    aria = "text";
                if (focused && !password && element.Get("AXSelectedTextRange") is CFRange range)
                    selected = (int)range.Length;
            }

            var children = new List<UiElement>();
            int unread = 0;
            if (!Leaves.Contains(role) && (name == null || !Labelled.Contains(role)))
            {
                (bool above, bool below) = (_above, _below);
                bool scrolls = role is "AXScrollArea" or "AXWebArea";
                if (scrolls)
                    (_above, _below) = (false, false);
                if (role == "AXRow")
                    _folded = false;
                _depth++;
                unread = _depth > MaxDepth ? element.Count("AXChildren") : ReadChildren(element, role, new Place(role, kind,
                    scrolls ? Cut(place, at.Clip) : at.Clip, at.InRow || aria is "row" or "option", at.InDocument || role == "AXWebArea", at.Over), children);
                _depth--;
                Mark(role == "AXRow" && _folded, ElementState.Collapsed);
                if (scrolls)
                {
                    AddRest(element, role, shown, children);
                    (_above, _below) = (above, below);
                }
            }

            if (name == null && IsControl(aria) && (children.Count == 0 || !Labelled.Contains(role)))
                name = Label(about["AXTitleUIElement"] as AxElement) ?? about.Words("AXPlaceholderValue") ?? about.Words("AXHelp") ?? (role == "AXColorWell" ? "Color" : null);
            (string? value, int before, int after) = password ? default : aria switch
            {
                "text" or "textbox" or "combobox" or "spinbutton" or "cell" or "option" => TextOf(element, about),
                "slider" or "progressbar" or "meter" => (Amount(about), 0, 0),
                _ => (children.Count == 0 && about["AXValue"] is string text && aria == "generic" ? text : null, 0, 0),
            };
            if (aria == "option" && name == null)
                (name, value) = (value, null);
            // A window's title is in the snapshot's first line.
            if (role == "AXStaticText" && at.Parent == "AXWindow" && value != null && value == _title)
                return null;
            return new UiElement
            {
                Handle = element, Role = aria, Name = name, Value = value, TextBefore = before, TextAfter = after, SelectedText = selected, State = state,
                Bounds = place.IsEmpty || shown.IsEmpty ? default : shown, Children = children, Unread = unread,
                Address = role == "AXWebArea" ? about["AXURL"] as string : null,
            };
        }

        private static bool IsControl(string aria) => aria is "button" or "checkbox" or "radio" or "switch" or "link" or "textbox" or "combobox" or "spinbutton"
            or "slider" or "tab" or "menuitem" or "menuitemcheckbox" or "img";

        // The element beside a control that says what it is for.
        private static string? Label(AxElement? of) => of?.Get("AXValue", "AXTitle", "AXDescription").OfType<string>().FirstOrDefault(text => !string.IsNullOrWhiteSpace(text));

        // The Mac's roles as WAI-ARIA names.
        private static string RoleOf(string role, string? kind, Place at, bool focused) => (role, kind) switch
        {
            (_, "AXTabButton") => "tab",
            (_, "AXSwitch") => "switch",
            (_, "AXToggle") => "button",
            (_, "AXSortButton") => "columnheader",
            (_, "AXApplicationAlert") => "alert",
            (_, "AXApplicationStatus") => "status",
            (_, "AXApplicationDialog" or "AXApplicationAlertDialog" or "AXDialog" or "AXSystemDialog") => "dialog",
            (_, "AXVideo") => "video",
            ("AXWindow", _) => "window",
            ("AXSheet" or "AXPopover" or "AXDrawer", _) => "dialog",
            ("AXButton" or "AXMenuButton" or "AXDisclosureTriangle" or "AXColorWell", _) => "button",
            ("AXPopUpButton" or "AXComboBox", _) => "combobox",
            ("AXCheckBox", _) => "checkbox",
            ("AXRadioButton", _) => "radio",
            ("AXLink", _) => "link",
            // The names in a list of files are fields that rename them.
            ("AXTextField", not "AXSecureTextField") when at.InRow && !at.InDocument && !focused => "text",
            ("AXTextField", not "AXSecureTextField") when at.Parent == "AXList" && !at.InDocument && !focused => "option",
            ("AXTextField" or "AXTextArea" or "AXDateTimeArea" or "AXDateField" or "AXTimeField", _) => "textbox",
            ("AXStaticText" or "AXListMarker", _) => "text",
            ("AXHeading", _) => "heading",
            ("AXImage", _) => "img",
            ("AXSlider", _) => "slider",
            ("AXIncrementor", _) => "spinbutton",
            ("AXProgressIndicator" or "AXBusyIndicator", _) => "progressbar",
            ("AXLevelIndicator" or "AXRelevanceIndicator", _) => "meter",
            ("AXWebArea", _) => "document",
            ("AXTable", _) => "table",
            ("AXGrid", _) => "grid",
            ("AXOutline", _) => "treegrid",
            ("AXRow", _) => "row",
            ("AXCell", _) => "cell",
            ("AXList", _) => "list",
            ("AXMenuBar", _) => "menubar",
            ("AXMenu", _) => "menu",
            ("AXMenuItem" or "AXMenuBarItem", _) => "menuitem",
            ("AXToolbar", _) => "toolbar",
            ("AXHelpTag", _) => "tooltip",
            _ => "generic",
        };

        private static string? Words(object? value) => value switch
        {
            string text => text,
            double number => Number(number),
            DateTime time => time.ToString("yyyy-MM-dd HH:mm", CultureInfo.InvariantCulture),
            _ => null,
        };

        private static string Number(double value) => value.ToString("0.###", CultureInfo.InvariantCulture);

        private static string? Amount(Facts about) => about.Number("AXValue") is not { } number ? about.Words("AXValue")
            : Number(number) + (about.Number("AXMinValue") is { } low && about.Number("AXMaxValue") is { } high && high > low ? $" ({Number(low)} to {Number(high)})" : "");

        // A short text whole, of a long one what shows.
        private static (string? Value, int Before, int After) TextOf(AxElement element, Facts about)
        {
            int length = (int)(about.Number("AXNumberOfCharacters") ?? 0);
            if (length > WholeText)
            {
                (nint start, nint count) = element.Get("AXVisibleCharacterRange") is CFRange { Length: > 0 } visible ? visible : new CFRange(0, MaxText);
                count = Math.Min(Math.Min(count, MaxText), length - start);
                if (count > 0 && element.Text((int)start, (int)count) is { } part)
                    return (part, (int)start, (int)(length - start - count));
            }
            string? whole = Words(about["AXValue"] ?? element.Get("AXValue"));
            if (about["AXRole"] is "AXTextField" or "AXComboBox" && whole?.Contains(Token) == true)
                whole = WithTokens(element, whole);
            return whole is { Length: > MaxText } ? (whole[..MaxText], 0, whole.Length - MaxText) : (whole, 0, 0);
        }

        // Stands in a field's text for each thing in it that is not text.
        private const char Token = '\uFFFC';

        // What a field was given as a whole, such as the people a message goes to, is a child of it that says what it is.
        private static string WithTokens(AxElement field, string text)
        {
            string[] typed = text.Split(Token);
            AxElement[] tokens = field.List("AXChildren", 0, Math.Min(typed.Length - 1, MaxChildren));
            return string.Join(", ", typed.SelectMany((part, i) => new[] { part, i < tokens.Length ? Label(tokens[i]) : null })
                .Where(part => !string.IsNullOrWhiteSpace(part)).Select(part => part!.Trim()));
        }

        // ------------------------------------------------------------------ what is in it

        /// <returns>How many children were not read.</returns>
        private int ReadChildren(AxElement element, string role, Place at, List<UiElement> into)
        {
            if (role is "AXTable" or "AXOutline" && element.List("AXVisibleRows", 0, MaxChildren) is { Length: > 0 } rows)
            {
                if (!at.InDocument && element.Get("AXHeader") is AxElement header && Read(header, at) is { Children.Count: > 0 } titles)
                    into.Add(titles with { Role = "row" });
                return Each(rows);
            }
            if (role == "AXList" && element.List("AXVisibleChildren", 0, MaxChildren) is { Length: > 0 } visible)
                return Each(visible);
            AxElement[] children = element.List("AXChildren", 0, MaxChildren + 1);
            if (children.Length <= MaxChildren)
                return Each(children);
            int count = element.Count("AXChildren"), from = FirstShown(element, count, at.Clip);
            children = element.List("AXChildren", from, MaxChildren);
            _above |= from > 0;
            int unread = Each(children);
            // What comes after one that is below the edge is below it as well.
            return _below ? unread : unread + count - from - children.Length;

            int Each(AxElement[] all)
            {
                for (int i = 0; i < all.Length; i++)
                {
                    if (_left <= 0 || _clock.Elapsed > Patience)
                        return all.Length - i;
                    if (Read(all[i], at) is { } child)
                        into.Add(child);
                }
                return 0;
            }
        }

        // Of the many paragraphs of a long page only some show, and they are one below the other.
        private static int FirstShown(AxElement parent, int count, ScreenRect clip)
        {
            int low = 0, high = count;
            while (low < high && clip != default)
            {
                int middle = (low + high) / 2;
                ScreenRect place = parent.List("AXChildren", middle, 1) is [var child] && child.Get("AXPosition", "AXSize") is [var position, var size]
                    ? Rectangle(position, size) : default;
                if (place.Bottom <= clip.Y || place.Right <= clip.X)
                    low = middle + 1;
                else
                    high = middle;
            }
            return low == count ? 0 : low;
        }

        // That a list or a page goes on where it is not seen.
        private void AddRest(AxElement element, string role, ScreenRect shown, List<UiElement> children)
        {
            // A text is there whole, or says itself how much of it is missing, and so does the page in a browser's scroll area.
            if (children.Any(child => child.Role == "document" || child.Is(ElementState.MultiLine)))
                return;
            (bool above, bool below) = role == "AXScrollArea" && element.Get("AXVerticalScrollBar") is AxElement bar
                    && bar.Get("AXEnabled", "AXValue") is [var enabled, double position]
                ? (enabled is not false && position > 0.005, enabled is not false && position < 0.995)
                : (_above, _below);
            if (SnapshotText.Rest(above, below, shown) is { } rest)
                children.Add(rest);
        }
    }
}
