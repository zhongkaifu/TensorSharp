// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using TensorSharp.AgentHost.Computer;

namespace InferenceWeb.Tests;

/// <summary>
/// The parts of the computer server that are the same on every desktop: how a window becomes text
/// (<see cref="SnapshotText"/>), the names of its elements, how keys are spelled, pictures, and what the tools leave
/// alone. What the server does with them is in <see cref="ComputerServerTests"/>.
/// </summary>
public sealed class ComputerSnapshotTests
{
    private static int _handles;

    internal static UiElement Element(string role, string? name = null, string? value = null, ElementState state = ElementState.None,
        (int X, int Y, int Width, int Height)? at = null, int before = 0, int after = 0, int selected = 0, int unread = 0, object? handle = null,
        params UiElement[] children) => new()
        {
            Handle = handle ?? $"{role}-{Interlocked.Increment(ref _handles)}", Role = role, Name = name, Value = value, State = state,
            Bounds = at is { } place ? new ScreenRect(place.X, place.Y, place.Width, place.Height) : default,
            TextBefore = before, TextAfter = after, SelectedText = selected, Unread = unread, Children = children,
        };

    private static UiElement Window(params UiElement[] children) => Element("window", "A window", at: (0, 0, 800, 600), children: children);

    private static string Write(UiElement root, bool wholeWindow = true, int? limit = null)
    {
        var numbers = new Dictionary<object, int>();
        return SnapshotText.Write(root, element => "e" + (numbers.TryAdd(element.Handle, numbers.Count + 1) ? numbers.Count : numbers[element.Handle]), wholeWindow, limit);
    }

    private static string Lines(params string[] lines) => string.Join('\n', lines) + "\n";

    // ---------------------------------------------------------------- a window as text

    [Fact]
    public void AWindowIsOneLinePerElementWithItsStateAndRef()
    {
        string text = Write(Window(
            Element("generic", children: Element("generic", children: Element("button", "Save", state: ElementState.Disabled | ElementState.Reachable))),
            Element("checkbox", "Wrap lines", state: ElementState.Checked | ElementState.Focused),
            Element("textbox", "Name", "Ada 陳 🙂", ElementState.Editable, selected: 3),
            Element("slider", "Volume", "30 (0 to 100)"),
            Element("text", value: "Two\nlines"),
            Element("separator"), Element("scrollbar", "Vertical")));
        Assert.Equal(Lines(
            "- button \"Save\" [disabled] [ref=e1]",
            "- checkbox \"Wrap lines\" [checked] [focused] [ref=e2]",
            "- textbox \"Name\" [3 characters selected] [ref=e3]: Ada 陳 🙂",
            "- slider \"Volume\" [ref=e4]: 30 (0 to 100)",
            "- text: |",
            "    Two",
            "    lines"), text);
    }

    [Fact]
    public void ContainersThatSayNothingAreLeftOutAndNamedOnesStay()
    {
        string text = Write(Window(
            Element("generic", children: Element("generic", "Details", children: [Element("text", value: "Size: 3"), Element("button", "More")])),
            Element("generic", "Around one thing", children: Element("button", "Only")),
            Element("generic"), Element("list"), Element("img"),
            Element("img", "Logo")));
        Assert.Equal(Lines(
            "- generic \"Details\"",
            "  - text: Size: 3",
            "  - button \"More\" [ref=e1]",
            "- button \"Only\" [ref=e2]",
            "- img \"Logo\""), text);
    }

    [Fact]
    public void AControlsLabelIsNotSaidTwice()
    {
        string text = Write(Window(
            Element("button", "OK", children: Element("text", value: "OK")),
            Element("button", children: [Element("img", "icon"), Element("text", value: "Cancel")]),
            Element("text", value: "Find:"), Element("textbox", "Find:", state: ElementState.Editable),
            // GTK 4 puts the button that does the work into one that has its name.
            Element("button", "Main Menu", children: Element("button", "Main Menu"))));
        Assert.Equal(Lines("- button \"OK\" [ref=e1]", "- button \"Cancel\" [ref=e2]", "- textbox \"Find:\" [ref=e3]", "- button \"Main Menu\" [ref=e4]"), text);
    }

    /// <summary>What is added to a text goes behind its line break, which its lines do not show.</summary>
    [Theory]
    [InlineData("Dear Ada,\nthe cake is ready.\n", ": (its last line is empty) |", true)]
    [InlineData("Dear Ada,\nthe cake is ready.", ": |", true)]
    [InlineData("Dear Ada,\n", ": (its last line is empty) Dear Ada,", false)]
    public void ATextThatEndsWithALineBreakSaysSo(string value, string said, bool lines)
        => Assert.Equal(Lines(["- textbox \"Letter\" [ref=e1]" + said, .. lines ? new[] { "    Dear Ada,", "    the cake is ready." } : []]),
            Write(Window(Element("textbox", "Letter", value, ElementState.Editable | ElementState.MultiLine))));

    [Fact]
    public void APasswordIsNeverWritten()
    {
        string text = Write(Window(Element("textbox", "Password", "hunter2", ElementState.Password | ElementState.Reachable)));
        Assert.Equal(Lines("- textbox \"Password\" [password] [ref=e1]"), text);
    }

    [Fact]
    public void ElementsStandInReadingOrderWhateverTheToolkitGives()
    {
        string text = Write(Window(
            Element("button", "bottom right", at: (400, 500, 80, 30)), Element("button", "bottom left", at: (10, 505, 80, 20)),
            Element("text", value: "without a place"),
            Element("button", "top", at: (10, 10, 80, 30))));
        // The one without a place stays with the one before it.
        Assert.Equal(new[] { "top", "bottom left", "without a place", "bottom right" }.Select(name => text.IndexOf(name, StringComparison.Ordinal)).Order(),
            new[] { "top", "bottom left", "without a place", "bottom right" }.Select(name => text.IndexOf(name, StringComparison.Ordinal)));
    }

    [Fact]
    public void OnlyWhatAWebPageShowsIsWritten()
    {
        string text = Write(Window(Element("document", "Page", state: ElementState.Reachable, at: (0, 100, 800, 500), children:
        [
            Element("heading", children: [Element("text", value: "Order", at: (10, 110, 50, 20)), Element("text", value: "ing", at: (60, 110, 50, 20))]),
            Element("link", "Home", at: (10, 150, 50, 20)), Element("text", value: " | ", at: (60, 150, 10, 20)), Element("link", "Orders", at: (80, 150, 50, 20)),
            Element("paragraph", children: Element("text", value: "Far below", at: (10, 5000, 100, 20)), at: (10, 5000, 100, 20)),
        ])));
        Assert.Equal(Lines("- document \"Page\" [ref=e1]", "  - heading \"Ordering\"", "  - link \"Home\" [ref=e2]", "  - link \"Orders\" [ref=e3]"), text);
    }

    [Fact]
    public void AnOpenMenuIsNotCutOffByItsWindow()
    {
        UiElement Entry(string name, int y, ElementState state) => Element("menuitem", name, state: ElementState.Reachable | state, at: (10, y, 200, 30));
        string text = Write(Window(Element("menu", "Edit", at: (10, 500, 200, 200), children:
            [Entry("Undo", 510, ElementState.Over), Entry("Preferences", 650, ElementState.Over)]), Entry("Out of sight", 650, ElementState.None)));
        Assert.Equal(Lines("- menu \"Edit\"", "  - menuitem \"Undo\" [ref=e1]", "  - menuitem \"Preferences\" [ref=e2]"), text);
    }

    [Fact]
    public void WhatGoesOnOutOfSightIsSaidAtItsEnd()
    {
        var place = new ScreenRect(0, 100, 400, 300);
        Assert.Null(SnapshotText.Rest(above: false, below: false, place));
        UiElement List(bool above, bool below) => Element("list", "Files", at: (0, 100, 400, 300), children:
            [SnapshotText.Rest(above, below, place)!, Element("listitem", "a.txt", at: (0, 110, 400, 20)), Element("listitem", "b.txt", at: (0, 130, 400, 20))]);
        // Where the toolkit puts it does not matter in a window's parts; a list keeps its order.
        Assert.Equal(Lines("- text: a.txt", "- text: (more below; scroll to see it)"),
            Write(Window(SnapshotText.Rest(false, true, place)!, Element("text", value: "a.txt", at: (0, 110, 400, 20)))));
        Assert.Contains("- text: (more above; scroll to see it)\n", Write(Window(List(true, false))));
        Assert.Contains("- text: (more above and below; scroll to see it)\n", Write(Window(List(true, true))));
        Assert.True(SnapshotText.IsRest(SnapshotText.Rest(true, true, place)!));
        Assert.False(SnapshotText.IsRest(Element("text", value: "(more below; scroll to see it)")));
    }

    [Fact]
    public void ARowThatIsFoldedSaysSo()
    {
        string text = Write(Window(Element("tree", children:
            [
                Element("treeitem", "Documents", state: ElementState.Reachable | ElementState.Collapsed),
                Element("treeitem", "Pictures", state: ElementState.Reachable | ElementState.Expanded),
            ]),
            // Of a list to choose from it goes without saying.
            Element("combobox", "Size", "Large", ElementState.Reachable | ElementState.Collapsed)));
        Assert.Equal(Lines("- tree", "  - treeitem \"Documents\" [collapsed] [ref=e1]", "  - treeitem \"Pictures\" [expanded] [ref=e2]",
            "- combobox \"Size\" [ref=e3]: Large"), text);
    }

    [Fact]
    public void ATableIsOneLinePerRow()
    {
        // GTK gives the cells one after the other, others rows with cells in them.
        UiElement Cell(string text, int row, int column) => Element("cell", text, state: ElementState.Reachable, at: (column * 100, 100 + row * 20, 100, 20));
        string cells = Write(Window(Element("table", state: ElementState.Reachable, children:
            [Cell("notes.txt", 0, 0), Cell("a letter", 1, 0), Cell("12 bytes", 0, 1), Cell("3 bytes", 1, 1)])));
        Assert.Equal(Lines("- table [ref=e1]", "  - row [ref=e2]: notes.txt | 12 bytes", "  - row [ref=e3]: a letter | 3 bytes"), cells);

        string rows = Write(Window(Element("table", children: [Element("row", children: [Element("cell", "Tea"), Element("cell", children: Element("text", value: "3.50"))]),
            Element("row", children: [Element("cell", "Cake"), Element("cell", children: Element("button", "Buy"))])])));
        Assert.Equal(Lines("- table", "  - row: Tea | 3.50", "  - row", "    - cell \"Cake\"", "    - button \"Buy\" [ref=e1]"), rows);
    }

    [Fact]
    public void ALargeAreaThatSaysNothingPointsToTheScreenshot()
    {
        string text = Write(Window(
            Element("generic", state: ElementState.Reachable, at: (0, 0, 800, 400)),
            // The display of a calculator, whose name is the number it shows.
            Element("generic", "42", state: ElementState.Reachable, at: (0, 400, 800, 100)),
            Element("generic", state: ElementState.Reachable, at: (0, 500, 20, 20), children: Element("button", "Zoom"))));
        Assert.Equal(Lines("- canvas [ref=e1]: (only take_screenshot shows what is in it)", "- generic \"42\" [ref=e2]", "- button \"Zoom\" [ref=e3]"), text);
    }

    [Fact]
    public void ALongTextSaysHowMuchOfItIsMissing()
    {
        string text = Write(Window(Element("textbox", value: "line 10\nline 11\n", state: ElementState.Editable | ElementState.MultiLine, before: 1200, after: 34567)));
        Assert.Equal(Lines("- textbox [ref=e1]: (1,200 more characters above, 34,567 below) |", "    line 10", "    line 11"), text);

        string whole = string.Concat(Enumerable.Repeat("0123456789", 500));
        string cut = Write(Window(Element("textbox", value: whole, state: ElementState.Editable)));
        Assert.StartsWith("- textbox [ref=e1]: (3,000 more characters below) 0123456789", cut, StringComparison.Ordinal);
        Assert.True(cut.Length < 2100, $"{cut.Length}");
    }

    [Fact]
    public void ABusyWindowKeepsToTheBoundAndSaysWhatIsMissing()
    {
        UiElement focused = Element("textbox", "Search", state: ElementState.Editable | ElementState.Focused);
        UiElement window = Window(
            Element("toolbar", children: Enumerable.Range(0, 30).Select(i => Element("button", $"Tool number {i}")).ToArray()),
            Element("list", "Messages", children: Enumerable.Range(0, 500).Select(i => Element("listitem", $"Message {i}: " + new string('x', 150))).ToArray()),
            Element("generic", "Side", children: [focused, .. Enumerable.Range(0, 40).Select(i => Element("link", $"Topic {i}"))]));
        string text = Write(window);
        Assert.InRange(text.Length, 1000, SnapshotText.WindowLimit);
        Assert.Contains("- textbox \"Search\" [focused]", text);
        Assert.Matches(@"- \((\d+|\d,\d+) more; snapshot ref e\d+ shows more\)", text);

        // Everything of a window that does not fit even then: whole parts are named instead, never the one with the focus.
        UiElement crowded = Window(Enumerable.Range(0, 12).Select(part => Element("generic", $"Part {part}", children:
            Enumerable.Range(0, 60).Select(i => Element(i % 2 == 0 ? "button" : "link", $"Control {part}/{i}", state: part == 5 && i == 3 ? ElementState.Focused : ElementState.None))
                .ToArray())).ToArray());
        string few = Write(crowded, limit: 2000);
        Assert.InRange(few.Length, 1000, 2000);
        Assert.Contains("Control 5/3\" [focused]", few);
        Assert.Matches(@"- generic ""Part \d+"" \[ref=e\d+\]: \(60 elements; snapshot ref e\d+ shows them\)", few);

        // A flat page: its first elements, and what is around the focus.
        UiElement page = Window(Element("document", "Chat", children: [.. Enumerable.Range(0, 400).Select(i => Element(i % 2 == 0 ? "button" : "link", $"Item {i}")),
            Element("textbox", "Message", state: ElementState.Editable | ElementState.Focused), Element("button", "Send")]));
        string both = Write(page, limit: 3000);
        Assert.InRange(both.Length, 2000, 3000);
        Assert.Contains("\"Item 0\"", both);
        Assert.Contains("- (some are left out here: take a snapshot of one ref to see all of that part)", both);
        Assert.EndsWith("  - textbox \"Message\" [focused] [ref=e402]\n  - button \"Send\" [ref=e403]\n", both, StringComparison.Ordinal);
    }

    [Fact]
    public void OneElementIsWrittenInMoreDetail()
    {
        UiElement list = Element("list", "Messages", children: Enumerable.Range(0, 100).Select(i => Element("listitem", $"Message {i} " + new string('y', 60))).ToArray());
        string inWindow = Write(Window(list, Element("text", value: new string('z', 3000))));
        string alone = Write(list, wholeWindow: false);
        Assert.StartsWith("- list \"Messages\"", alone, StringComparison.Ordinal);
        Assert.True(alone.Length > inWindow.Length, $"{alone.Length} {inWindow.Length}");
        Assert.InRange(alone.Length, 1, SnapshotText.ElementLimit);
        Assert.Contains("; scroll to see them)", alone);

        // What a toolkit did not even read is counted as well.
        Assert.Contains("- (1,000,000 more; scroll to see them)", Write(Element("table", unread: 1_000_000, children: Element("row", "first")), wholeWindow: false));
    }

    [Fact]
    public void NamesAreOneLineWithoutWhatIconFontsAndEmbeddedObjectsLeave()
    {
        Assert.Equal("a b", SnapshotText.OneLine(" a \n\t b￼ "));
        Assert.Null(SnapshotText.OneLine(" "));
        string text = Write(Window(Element("button", "He said \"no\"\nand left"), Element("link", "")));
        Assert.Equal(Lines("- button \"He said \\\"no\\\" and left\" [ref=e1]", "- link [ref=e2]"), text);
        // An emoji is not cut in half.
        string cut = Write(Window(Element("button", new string('a', 199) + "🙂🙂")));
        Assert.Contains(new string('a', 199) + "...\"", cut);
        Assert.DoesNotContain(cut, char.IsSurrogate);
    }

    // ---------------------------------------------------------------- refs

    [Fact]
    public void AnElementKeepsItsRefAndAGoneOneSaysWhatToDo()
    {
        var refs = new ElementRefs();
        var window = new DesktopWindow("w1", "One", default, true);
        var other = new DesktopWindow("w2", "Two", default, false);
        var app = new DesktopApp("Editor", 7, [], [window, other]);
        UiElement save = Element("button", "Save", handle: "save"), cancel = Element("button", "Cancel", handle: "cancel");
        Assert.Equal("e1", refs.Of(app, window, save));
        Assert.Equal("e2", refs.Of(app, window, cancel));
        Assert.Equal("e3", refs.Of(app, other));
        Assert.Equal("e1", refs.Of(app, window, Element("button", "Save as", handle: "save")));
        Assert.Equal("Save as", refs.Resolve("e1").Element!.Name);
        Assert.Equal("w2", refs.Resolve("[ref=e3]").Window.Handle);
        Assert.Null(refs.Resolve("3").Element);

        refs.Keep(window, new HashSet<object> { "save" });
        Assert.Contains("no longer there", Assert.Throws<ComputerException>(() => refs.Resolve("e2")).Message);
        // Its name is not given to anything else.
        Assert.Equal("e4", refs.Of(app, window, cancel));
        refs.KeepWindows(new HashSet<object> { "w2" });
        Assert.Contains("Take a new snapshot", Assert.Throws<ComputerException>(() => refs.Resolve("e1")).Message);
        Assert.Equal("w2", refs.Resolve("e3").Window.Handle);
        Assert.All(new[] { "e99", "save", "e0", "" }, unknown =>
            Assert.Contains("A ref looks like e12", Assert.Throws<ComputerException>(() => refs.Resolve(unknown)).Message));
    }

    // ---------------------------------------------------------------- keys

    [Theory]
    [InlineData("Enter", "Enter")]
    [InlineData("return", "Enter")]
    [InlineData("esc", "Escape")]
    [InlineData("a", "a")]
    [InlineData("A", "A")]
    [InlineData("陳", "陳")]
    [InlineData("+", "+")]
    [InlineData(" ", "Space")]
    [InlineData("ctrl+s", "ctrl+s")]
    [InlineData("Control+S", "ctrl+s")]
    [InlineData("ctrl++", "ctrl++")]
    [InlineData("Shift+Control+Tab", "ctrl+shift+Tab")]
    [InlineData("shift+a", "shift+A")]
    [InlineData("alt+F4", "alt+F4")]
    [InlineData("super+Left", "cmd+ArrowLeft")]
    [InlineData("ControlOrMeta+a", "ctrl+a")]
    [InlineData("cmd+c", "ctrl+c")]
    public void KeysAreReadAsPlaywrightSpellsThem(string text, string expected) =>
        Assert.Equal(expected, KeyStroke.Parse(text, KeyModifiers.Control).ToString());

    [Fact]
    public void OnAMacCommandIsCommand()
    {
        Assert.Equal("cmd+c", KeyStroke.Parse("cmd+c", KeyModifiers.Command).ToString());
        Assert.Equal("ctrl+c", KeyStroke.Parse("ctrl+c", KeyModifiers.Command).ToString());
        Assert.Equal("cmd+a", KeyStroke.Parse("ControlOrMeta+a", KeyModifiers.Command).ToString());
    }

    [Theory]
    [InlineData("hello", "To write text, use type")]
    [InlineData("ctrl", "only a modifier")]
    [InlineData("ctrl+shift", "only a modifier")]
    [InlineData("hyper+x", "is not a key")]
    [InlineData("", "is not a key")]
    [InlineData("\u0007", "is not a key")]
    public void WhatIsNoKeyIsExplained(string text, string expected) =>
        Assert.Contains(expected, Assert.Throws<ComputerException>(() => KeyStroke.Parse(text, KeyModifiers.Control)).Message);

    // ---------------------------------------------------------------- pictures

    [Fact]
    public void APictureIsScaledToItsBoundAndWrittenAsPng()
    {
        var pixels = new byte[400 * 200 * 3];
        for (int i = 0; i < pixels.Length; i += 3)
            pixels[i] = (byte)(i / 3 % 2 == 0 ? 200 : 100);  // columns that alternate between two reds
        var picture = new Picture(400, 200, pixels);
        Assert.Same(picture, picture.Fit(400 * 200, 400));

        Picture half = picture.Fit(200 * 100, 1000);
        Assert.Equal((200, 100), (half.Width, half.Height));
        Assert.All(half.Rgb.Chunk(3), pixel => Assert.Equal(new byte[] { 150, 0, 0 }, pixel));
        Assert.Equal((100, 50), (picture.Fit(1_000_000, 100).Width, picture.Fit(1_000_000, 100).Height));

        byte[] png = half.ToPng();
        // The end chunk is the same in every PNG, its checksum too.
        Assert.Equal(new byte[] { 0, 0, 0, 0, (byte)'I', (byte)'E', (byte)'N', (byte)'D', 0xAE, 0x42, 0x60, 0x82 }, png[^12..]);
        Picture read = Read(png);
        Assert.Equal((200, 100), (read.Width, read.Height));
        Assert.Equal(half.Rgb, read.Rgb);
    }

    /// <summary>The picture in a PNG as the tools write it: three bytes a pixel, every row as it is.</summary>
    internal static Picture Read(byte[] png)
    {
        Assert.Equal(new byte[] { 0x89, (byte)'P', (byte)'N', (byte)'G', 0x0D, 0x0A, 0x1A, 0x0A }, png[..8]);
        var chunks = new Dictionary<string, byte[]>();
        for (int at = 8; at < png.Length;)
        {
            int length = BinaryPrimitives.ReadInt32BigEndian(png.AsSpan(at));
            chunks[Encoding.ASCII.GetString(png, at + 4, 4)] = png[(at + 8)..(at + 8 + length)];
            at += length + 12;
        }
        Assert.Equal(new[] { "IHDR", "IDAT", "IEND" }, chunks.Keys);
        (int width, int height) = (BinaryPrimitives.ReadInt32BigEndian(chunks["IHDR"]), BinaryPrimitives.ReadInt32BigEndian(chunks["IHDR"].AsSpan(4)));
        using var data = new MemoryStream();
        using (var zlib = new ZLibStream(new MemoryStream(chunks["IDAT"]), CompressionMode.Decompress))
            zlib.CopyTo(data);
        byte[][] rows = data.ToArray().Chunk(1 + width * 3).ToArray();
        Assert.Equal((height, data.Length), (rows.Length, (long)height * (1 + width * 3)));
        Assert.All(rows, row => Assert.Equal(0, row[0]));
        return new Picture(width, height, rows.SelectMany(row => row[1..]).ToArray());
    }

    [Fact]
    public void APartOfAPictureIsBlackedOut()
    {
        // Three pixels for two points: one that shows some of the part and some of what is beside it goes too.
        var picture = new Picture(30, 15, Enumerable.Repeat((byte)200, 30 * 15 * 3).ToArray());
        picture.Cover(new ScreenRect(103, 52, 4, 3), new ScreenRect(100, 50, 20, 10));
        Assert.Equal(from y in Enumerable.Range(3, 5) from x in Enumerable.Range(4, 7) select (x, y),
            from y in Enumerable.Range(0, 15) from x in Enumerable.Range(0, 30) where picture.Rgb[(y * 30 + x) * 3] == 0 select (x, y));
        picture.Cover(new ScreenRect(118, 40, 50, 11), new ScreenRect(100, 50, 20, 10));  // as far as it shows
        Assert.Equal((0, 200), (picture.Rgb[29 * 3], picture.Rgb[(2 * 30 + 29) * 3]));
        picture.Cover(new ScreenRect(200, 200, 5, 5), new ScreenRect(100, 50, 20, 10));
        Assert.Equal(200, picture.Rgb[0]);
    }

    // ---------------------------------------------------------------- what the tools leave alone

    private static DesktopApp Program(string name, params string[] ids) => new(name, 4242, ids, [new DesktopWindow("w", "A window", default, true)]);

    [Theory]
    [InlineData("TensorAgent", "ai.tensorsharp.tensoragent", "the program you are part of")]
    [InlineData("SecurityAgent", "com.apple.SecurityAgent", "Only the user may answer it")]
    [InlineData("loginwindow", "com.apple.loginwindow", "Only the user may use it")]
    [InlineData("AuthorizationPromptService", "com.apple.tcc.AuthorizationPromptService", "Only the user may answer it")]
    [InlineData("Passwords", "com.apple.Passwords", "Only the user may use it")]
    [InlineData("PolicyKit", "polkit-gnome-authentication-agent-1", "Only the user may answer it")]
    [InlineData("pinentry", "pinentry-gtk-2", "Only the user may use it")]
    [InlineData("1Password", "com.1password.1password", "Only the user may use it")]
    [InlineData("Enpass", "enpass", "Only the user may use it")]
    [InlineData("Dashlane", "com.dashlane.Dashlane", "Only the user may use it")]
    [InlineData("LastPass", "com.lastpass.lastpassmacdesktop", "Only the user may use it")]
    [InlineData("NordPass", "com.nordpass.macos.NordPass", "Only the user may use it")]
    [InlineData("Proton Pass", "proton-pass", "Only the user may use it")]
    [InlineData("Strongbox", "com.markmcguill.strongbox.mac", "Only the user may use it")]
    [InlineData("Secrets", "org.gnome.World.Secrets", "Only the user may use it")]
    [InlineData("Passwords", "com.apple.Passwords.MenuBarExtra", "Only the user may use it")]
    [InlineData("budgie-screensaver", "budgie-screensaver", "Only the user may answer it")]
    [InlineData("dde-lock", "dde-lock", "Only the user may answer it")]
    public void SomeProgramsAreNotEvenLookedAt(string name, string id, string reason)
    {
        DesktopApp app = Program(name, id);
        Assert.Contains(reason, ComputerPolicy.Refusal(app, app.Windows[0], looking: true));
        Assert.Contains(reason, ComputerPolicy.Refusal(app, app.Windows[0], looking: false));
        Assert.Contains(reason, ComputerPolicy.Refusal(new InstalledApp(name, [id], "handle")));
    }

    /// <summary>Whether keys stay away from a program because of a dialog of the system's. Windows are owner:layer, from front to back: 11 is the program, 99 the dialog.</summary>
    [Theory]
    [InlineData("11:0 7:0", false)]
    [InlineData("11:0 99:0 7:0", false)]  // behind the program's window: nobody has answered it yet
    [InlineData("99:0 11:0 7:0", true)]
    [InlineData("7:0 99:0 11:0", true)]
    [InlineData("99:1000 11:0", true)]  // over all windows
    [InlineData("11:3 99:0 11:0", true)]  // between the program's palette and its window
    [InlineData("11:3 7:0 99:0", true)]  // a palette alone does not tell who has the keyboard
    public void ADialogOfTheSystemKeepsTheKeysAway_OnlyInFrontOfTheProgram(string windows, bool away)
    {
        static DesktopApp Of(int pid) => new(pid == 99 ? "universalAccessAuthWarn" : "Editor", pid, [pid == 99 ? "com.apple.universalAccessAuthWarn" : "editor"], []);
        var screen = windows.Split(' ').Select(window => window.Split(':')).Select(window => (Pid: int.Parse(window[0]), Layer: int.Parse(window[1])));
        Assert.Equal(away ? "universalAccessAuthWarn" : null, ComputerPolicy.DialogOver(Of(11), screen, Of)?.Name);
    }

    [Theory]
    [InlineData("Terminal", "com.apple.Terminal", "outside the sandbox")]
    [InlineData("Shortcuts", "com.apple.shortcuts", "outside the sandbox")]
    [InlineData("Siri", "com.apple.campo", "outside the sandbox")]
    [InlineData("XTerm", "xterm", "use the shell tool")]
    [InlineData("Konsole", "org.kde.konsole", "outside the sandbox")]
    [InlineData("mate-panel", "mate-panel", "outside the sandbox")]
    [InlineData("lxpanel", "lxpanel", "outside the sandbox")]
    [InlineData("budgie-run-dialog", "budgie-run-dialog", "outside the sandbox")]
    [InlineData("System Settings", "com.apple.systempreferences", "only the user changes anything there")]
    public void SomeProgramsAreOnlyLookedAt(string name, string id, string reason)
    {
        DesktopApp app = Program(name, id);
        Assert.Null(ComputerPolicy.Refusal(app, app.Windows[0], looking: true));
        Assert.Contains(reason, ComputerPolicy.Refusal(app, app.Windows[0], looking: false));
    }

    [Fact]
    public void TheHostItselfAndItsPageAreTheUsers()
    {
        var own = new DesktopApp("dotnet", Environment.ProcessId, [], [new DesktopWindow("w", "Anything", default, true)]);
        Assert.Contains("the program you are part of", ComputerPolicy.Refusal(own, own.Windows[0], looking: true));

        DesktopApp browser = Program("Firefox", "firefox");
        Assert.Contains("the page of the program you are part of",
            ComputerPolicy.Refusal(browser, new DesktopWindow("p", "TensorSharp Chat — Mozilla Firefox", default, true), looking: true));
        Assert.Null(ComputerPolicy.Refusal(browser, new DesktopWindow("q", "TensorSharp on GitHub — Mozilla Firefox", default, true), looking: false));
        // The page's title and the one the policy looks for are the same.
        string page = File.ReadAllText(Path.Combine(RepoRoot(), "TensorSharp.Server.Host", "wwwroot", "index.html"));
        Assert.Contains($"<title>{ComputerPolicy.HostPageTitle}</title>", page);
    }

    [Fact]
    public void NothingIsTypedIntoPasswordFieldsAndTerminals()
    {
        DesktopApp editor = Program("Code", "code");
        Assert.Null(ComputerPolicy.RefuseTyping(editor, null));
        Assert.Null(ComputerPolicy.RefuseTyping(editor, Element("textbox", state: ElementState.Editable)));
        Assert.Contains("Only the user types passwords", ComputerPolicy.RefuseTyping(editor, Element("textbox", state: ElementState.Password)));
        Assert.Contains("The terminal in Code", ComputerPolicy.RefuseTyping(editor, Element("textbox", state: ElementState.Editable | ElementState.Terminal)));
        Assert.Contains("outside the sandbox", ComputerPolicy.Refusal(new InstalledApp("htop", ["htop"], "handle", Terminal: true)));
        Assert.Null(ComputerPolicy.Refusal(new InstalledApp("Calculator", ["org.gnome.Calculator"], "handle")));
    }

    [Theory]
    [InlineData("alt+F2", false, "opens the dialog that runs commands")]
    [InlineData("alt+F2", true, null)]
    [InlineData("alt+F4", false, null)]
    [InlineData("cmd+space", true, "opens Spotlight")]
    [InlineData("ctrl+space", true, null)]
    [InlineData("cmd+space", false, null)]
    public void ProgramsAreNotStartedByShortcuts(string key, bool mac, string? reason)
    {
        KeyModifiers shortcut = mac ? KeyModifiers.Command : KeyModifiers.Control;
        string? refusal = ComputerPolicy.RefuseKey(KeyStroke.Parse(key, shortcut), shortcut);
        if (reason == null)
            Assert.Null(refusal);
        else
            Assert.Contains(reason, refusal);
    }

    [Theory]
    [InlineData("Paste", true)]
    [InlineData("Paste and match style", true)]
    [InlineData("Einfügen", true)]
    [InlineData("Coller", true)]
    [InlineData("Incolla", true)]
    [InlineData("粘贴", true)]
    [InlineData("貼り付け", true)]
    [InlineData("붙여넣기", true)]
    [InlineData("Вставить", true)]
    [InlineData("Copy", false)]
    [InlineData("Toothpaste", false)]
    [InlineData("Undo", false)]
    public void AnEntryThatPastesIsKnownByItsName(string name, bool pastes) => Assert.Equal(pastes, ComputerPolicy.Pastes().IsMatch(name));

    /// <summary>A folder that is deleted at the end, by its path without a link in it.</summary>
    private sealed class Folder : IDisposable
    {
        public string Root { get; } = HostPlaces.RealPath(Directory.CreateTempSubdirectory("ts-computer-files-").FullName);

        public string File(string name, string content = "Dear Ada", bool runs = false)
        {
            string path = Path.Combine(Root, name);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            System.IO.File.WriteAllText(path, content);
            if (runs && !OperatingSystem.IsWindows())
                System.IO.File.SetUnixFileMode(path, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
            return path;
        }

        public string Link(string name, string target)
        {
            string path = Path.Combine(Root, name);
            System.IO.File.CreateSymbolicLink(path, target);
            return path;
        }

        public void Dispose() => Directory.Delete(Root, recursive: true);
    }

    [Fact]
    public void OnlyDocumentsAreOpened()
    {
        using var folder = new Folder();
        InstalledApp editor = new("Editor", ["org.example.Editor"], "handle"), files = new("Files", ["org.example.Files"], "handle", FileManager: true),
            finder = new("Finder", ["com.apple.finder"], "handle");
        string? Refusal(string file, InstalledApp app) => ComputerPolicy.RefuseFile(file, app, new HostPlaces());
        void Opens(string file, InstalledApp? app = null) => Assert.Null(Refusal(file, app ?? editor));
        void Starts(string file, InstalledApp? app = null) => Assert.Contains("only open documents", Refusal(file, app ?? editor));

        string letter = folder.File("letter.txt");
        Opens(letter);
        Opens(folder.File("Makefile"));
        foreach (string name in new[] { "x.desktop", "Setup.PKG", "run.command", "run.sh", "run.terminal", "a.mpkg", "a.deb", "a.rpm", "a.flatpak", "a.AppImage", "a.jar" })
            Starts(folder.File(name));
        Directory.CreateDirectory(Path.Combine(folder.Root, "Calculator.app"));
        Starts(Path.Combine(folder.Root, "Calculator.app") + "/");
        folder.File("Calculator/Contents/MacOS/Calculator");
        Starts(Path.Combine(folder.Root, "Calculator"));  // the same one by another name

        // A file manager gives a file to whatever is meant for it, as a double click does.
        Opens(folder.Root, files);
        foreach (InstalledApp manager in new[] { files, finder })
            Assert.Equal($"{manager.Name} hands a file to whatever is meant for it, so it opens only folders here. Name the program that 'letter.txt' should open in.",
                Refusal(letter, manager));
        if (OperatingSystem.IsWindows())
            return;

        Starts(folder.File("setup", runs: true));
        Starts(folder.File("notes.txt", "#!/bin/sh\necho", runs: true));
        Starts(folder.File("photo.png", "\u007FELF...", runs: true));
        // Every file of a volume of another system has the bit, and one that is empty does nothing.
        Opens(folder.File("photo.jpg", "a photo", runs: true));
        Opens(folder.File("empty", "", runs: true));

        // What a link is called and what it leads to both count.
        Starts(folder.Link("plan.txt", Path.Combine(folder.Root, "x.desktop")));
        Starts(folder.Link("plan2.txt", "plan.txt"));
        Starts(folder.Link("plan3.txt", "setup"));
        Starts(folder.Link("letter.desktop", letter));
        Opens(folder.Link("letter2.txt", "letter.txt"));
        Opens(folder.Link("papers", folder.Root), files);
        Assert.Contains("opens only folders", Refusal(folder.Link("letter3.txt", letter), files));
    }

    [Fact]
    public void TheHostsSettingsAreKnownHoweverTheirPathIsWritten()
    {
        using var folder = new Folder();
        string settings = folder.File("home/.tensorsharp/mcp-servers.json"), letter = folder.File("home/letter.txt"), mine = folder.File("home/.tensorsharp/workspace/a.txt");
        string home = Path.Combine(folder.Root, "home"), servers = folder.File("servers.json");
        var own = new HostPlaces();
        own.AddFolder(Path.Combine(home, ".tensorsharp"), Path.Combine(home, ".tensorsharp", "workspace"));
        own.AddFolder(servers);
        Assert.All(new[] { settings, Path.Combine(home, ".tensorsharp"), Path.Combine(home, ".tensorsharp") + "/", home + "/.//.tensorsharp/x/../mcp-servers.json",
            home + "/.TensorSharp/MCP-servers.json", home + "/.tensorsharp/not-there-yet.json", servers }, path => Assert.True(own.Holds(path), path));
        Assert.All(new[] { letter, mine, home, home + "/.tensorsharp-notes/a.txt", servers + ".bak" }, path => Assert.False(own.Holds(path), path));
        Assert.Equal("'mcp-servers.json' belongs to the settings of the program you are part of, which are for the user only: ask them.",
            ComputerPolicy.RefuseFile(settings, new InstalledApp("Editor", [], "handle"), own));
        if (OperatingSystem.IsWindows())
            return;

        Assert.True(own.Holds(folder.Link("notes.txt", settings)));
        Assert.True(own.Holds(folder.Link("notes2.txt", "notes.txt")));
        Assert.True(own.Holds(Path.Combine(folder.Link("papers", "home/.tensorsharp"), "mcp-servers.json")));
        Assert.True(own.Holds(Path.Combine(folder.Link("deep", mine[..^6]), "..", "mcp-servers.json")));  // up from where the link leads
        Assert.False(own.Holds(folder.Link("letter2.txt", letter)));
        Assert.False(own.Holds(folder.Link("circle.txt", "circle.txt")));
        if (!OperatingSystem.IsMacOS())
            return;
        Assert.True(own.Holds("/System/Volumes/Data" + settings));
        Assert.True(own.Holds("/.vol/16777234/1234"));  // a file by its number, which could be any
    }

    [Fact]
    public void TheHostsPageIsKnownByItsAddress()
    {
        var own = new HostPlaces();
        own.AddPage("http://[::]:5000");
        own.AddPage("https://chat.example.com");
        Assert.All(new[]
        {
            "http://localhost:5000/", "http://LOCALHOST.:5000/api/mcp?x=1#top", "http://chat.localhost:5000", "http://127.0.0.1:5000/", "http://127.1.2.3:5000/",
            "http://2130706433:5000/", "http://[::1]:5000/", "http://[::ffff:127.0.0.1]:5000/", "http://ada@localhost:5000/", $"http://{Environment.MachineName}:5000/",
            "view-source:http://localhost:5000/", "blob:http://localhost:5000/5f3c", "https://localhost:5000/", "https://chat.example.com/",
        }, address => Assert.True(own.IsPage(address), address));
        Assert.All(new[] { null, "", "about:blank", "localhost:5000", "http://localhost:5001/", "http://localhost/", "https://example.com:5000/", "file:///home/ada/a.html" },
            address => Assert.False(own.IsPage(address), address));

        // So are the pages on which browsers show the passwords they keep.
        Assert.Contains("the page of the program you are part of", ComputerPolicy.RefusePage("Browser", "http://localhost:5000/", own));
        Assert.All(new[]
        {
            "chrome://password-manager/passwords", "chrome://settings/passwords", "edge://wallet/passwords", "edge://settings/autofill/passwords", "about:logins", "about:logins?filter=a",
        }, address => Assert.Contains("the passwords it keeps", ComputerPolicy.RefusePage("Browser", address, own)));
        Assert.All(new[] { null, "https://password-manager/", "https://example.com/settings/passwords", "chrome://settings/", "about:blank" },
            address => Assert.Null(ComputerPolicy.RefusePage("Browser", address, own)));

        // A page without a title of its own has its address for one.
        Assert.All(new[] { "localhost:5000/api/mcp - Chromium", "DevTools - 127.0.0.1:5000/", "view-source:localhost:5000 - Chromium", "http://localhost:5000/ — Mozilla Firefox" },
            title => Assert.True(own.IsNamedIn(title), title));
        Assert.All(new[] { "localhost - Chromium", "Meeting at 12:50 - Calendar", "localhost:5001 - Chromium", "Port 5000: open" }, title => Assert.False(own.IsNamedIn(title), title));
    }

    private static string RepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir != null && !File.Exists(Path.Combine(dir, "TensorSharp.slnx")))
            dir = Path.GetDirectoryName(dir);
        return dir ?? throw new InvalidOperationException("The repository root was not found above the test binaries.");
    }
}
