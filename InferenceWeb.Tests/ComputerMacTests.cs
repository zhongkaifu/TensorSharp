// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using System.Text;
using TensorSharp.AgentHost.Computer;
using TensorSharp.AgentHost.Computer.Mac;
using TensorSharp.AgentHost.Mcp;

namespace InferenceWeb.Tests;

/// <summary>
/// The computer server on a Mac as far as no permission is needed: how a program's elements become the window's
/// tree and how they are operated, on elements that are made up here; keys, names and pictures. No test touches the
/// desktop: none asks for a permission, posts an event, or reads or pictures a window.
/// </summary>
public sealed class ComputerMacTests
{
    /// <summary>An element that answers as macOS's do: null for what it does not have.</summary>
    private sealed class Fake : AxElement
    {
        private readonly ConcurrentDictionary<string, object?> _facts = new(StringComparer.Ordinal);
        private readonly HashSet<string> _settable = new(StringComparer.Ordinal);
        private readonly AxElement[] _children;

        public Fake(string role, (double X, double Y, double Width, double Height)? at = null, params AxElement[] children)
        {
            _children = children;
            Has("AXRole", role);
            if (at is { } place)
                Has("AXPosition", new CGPoint(place.X, place.Y)).Has("AXSize", new CGSize(place.Width, place.Height));
            foreach (Fake child in children.Cast<Fake>())
                child.Has("AXParent", this);
        }

        public Fake Has(string attribute, object? value)
        {
            _facts[attribute] = value;
            return this;
        }

        public Fake Takes(params string[] attributes)
        {
            _settable.UnionWith(attributes);
            return this;
        }

        /// <summary>Called instead of storing what is set.</summary>
        public Action<string, object>? OnSet { get; init; }

        public string[] Actions { get; init; } = [];

        public List<string> Done { get; } = [];

        public int Asked { get; private set; }

        public int Process { get; init; } = 7;

        public override int Pid => Process;

        public override object?[] Get(params string[] attributes)
        {
            Asked++;
            return attributes.Select(name => _facts.GetValueOrDefault(name)).ToArray();
        }

        private AxElement[] All(string attribute) => attribute == "AXChildren" ? _children : _facts.GetValueOrDefault(attribute) as AxElement[] ?? [];

        public override AxElement[] List(string attribute, int from, int count) => All(attribute).Skip(from).Take(count).ToArray();

        public override int Count(string attribute) => All(attribute).Length;

        public override string? Text(int from, int length) => (_facts.GetValueOrDefault("AXValue") as string)?.Substring(from, length);

        public override bool CanSet(string attribute) => _settable.Contains(attribute);

        public override bool Set(string attribute, object value)
        {
            if (!_settable.Contains(attribute))
                return false;
            Done.Add($"{attribute}={value}");
            if (OnSet != null)
                OnSet(attribute, value);
            else
                _facts[attribute] = value;
            return true;
        }

        public override bool Perform(string action)
        {
            Done.Add(action);
            return Actions.Contains(action);
        }
    }

    private static Fake Text(string text, double x = 10, double y = 40, double width = 100) => new Fake("AXStaticText", (x, y, width, 16)).Has("AXValue", text);

    private static Fake Window(params AxElement[] children) => new Fake("AXWindow", (0, 0, 800, 600), children).Has("AXTitle", "Letter");

    private static UiElement Read(Fake window, Fake? menuBar = null, params Fake[] open) =>
        AxReader.Window(window, new ScreenRect(0, 0, 800, 600), menuBar, null, open, _ => false, default)!;

    private static string Snapshot(UiElement root)
    {
        var refs = new Dictionary<object, string>();
        return SnapshotText.Write(root, element =>
        {
            refs.TryAdd(element.Handle, "e" + (refs.Count + 1));
            return refs[element.Handle];
        }, wholeWindow: true);
    }

    private static string Lines(params string[] lines) => string.Join('\n', lines) + "\n";

    private static IEnumerable<UiElement> All(UiElement element) => element.Children.SelectMany(All).Prepend(element);

    // ---------------------------------------------------------------- reading

    [Fact]
    public void AWindowIsReadWithTheProgramsMenus()
    {
        Fake save = new Fake("AXButton", (10, 100, 80, 24)).Has("AXTitle", "Save").Has("AXEnabled", false);
        Fake bar = new Fake("AXMenuBar", (0, -30, 1440, 24),
            new Fake("AXMenuBarItem", (0, -30, 40, 24)).Has("AXTitle", "Apple"), new Fake("AXMenuBarItem", (40, -30, 60, 24)).Has("AXTitle", "Editor"),
            new Fake("AXMenuBarItem", (100, -30, 40, 24)).Has("AXTitle", "File"));
        Fake window = Window(
            new Fake("AXButton", (4, 4, 14, 14)).Has("AXSubrole", "AXCloseButton"), Text("Letter", y: 4),
            new Fake("AXGroup", (0, 90, 800, 400), save,
                new Fake("AXPopUpButton", (100, 100, 120, 24)).Has("AXValue", "Helvetica").Has("AXTitleUIElement", Text("Font:")),
                new Fake("AXRadioButton", (10, 140, 80, 20)).Has("AXSubrole", "AXTabButton").Has("AXTitle", "General").Has("AXValue", 1.0),
                new Fake("AXSlider", (10, 170, 80, 20)).Has("AXDescription", "Size").Has("AXValue", 30.0).Has("AXMinValue", 0.0).Has("AXMaxValue", 100.0),
                new Fake("AXSplitter", (0, 200, 800, 4))));
        Assert.Equal(Lines(
            "- menubar",
            "  - menuitem \"Editor\" [ref=e1]",
            "  - menuitem \"File\" [ref=e2]",
            "- button \"Close window\" [ref=e3]",
            "- button \"Save\" [disabled] [ref=e4]",
            "- combobox \"Font:\" [ref=e5]: Helvetica",
            "- tab \"General\" [selected] [ref=e6]",
            "- slider \"Size\" [ref=e7]: 30 (0 to 100)"), Snapshot(Read(window, bar)));
        // The bar and the frame are there whatever the window tells of itself.
        Assert.Equal(["menubar", "menuitem", "menuitem", "button"], All(Read(window, bar)).Where(element => element.Is(ElementState.Frame)).Select(element => element.Role));
    }

    [Fact]
    public void APageTellsItsAddress()
    {
        Fake Page(string address, params AxElement[] children) => new Fake("AXWebArea", (0, 40, 800, 500), children).Has("AXURL", address);
        UiElement root = Read(Window(Page("https://example.com/", new Fake("AXGroup", (0, 40, 400, 200), Page("http://127.0.0.1:5000/", Text("Settings"))).Has("AXURL", "file:///a"))));
        Assert.Equal(["https://example.com/", "http://127.0.0.1:5000/"], All(root).Select(element => element.Address).OfType<string>());
    }

    /// <summary>A window of macOS may hold what another process draws: the panel that fills in passwords, for one.</summary>
    [Fact]
    public void WhatAProcessForTheUserOnlyShowsInAWindowIsLeftOut()
    {
        Fake panel = new Fake("AXGroup", (10, 100, 200, 100), Text("ada@example.com", y: 110)) { Process = 9 };
        Fake window = Window(Text("Sign in"), panel);
        UiElement? Read(Func<int, bool> skips) => AxReader.Window(window, new ScreenRect(0, 0, 800, 600), null, null, [], skips, default);
        Assert.Equal(Lines("- text: Sign in", "- text: ada@example.com"), Snapshot(Read(_ => false)!));
        Assert.Equal(Lines("- text: Sign in"), Snapshot(Read(pid => pid == 9)!));
        Assert.Null(AxReader.Element(panel, pid => pid == 9, default));
    }

    [Fact]
    public void ElementsWithoutEndAreReadAsFarAsIsUseful()
    {
        Fake deep = Text("The deepest");
        for (int level = 0; level < 1000; level++)
            deep = new Fake("AXGroup", (0, 40, 800, 500), deep);
        UiElement root = Read(Window(deep));
        Assert.DoesNotContain(All(root), element => element.Value == "The deepest");
        Assert.Equal(1, All(root).Sum(element => element.Unread));
    }

    [Fact]
    public void AProgramThatWasNotInFrontYetHasItsMenusToo()
    {
        Fake Menu(string title) => new Fake("AXMenuBarItem", (0, 33, 0, 0)).Has("AXTitle", title);
        Fake bar = new Fake("AXMenuBar", (0, 0, 1728, 33), Menu("Apple"), Menu("Editor"), Menu("File"));
        Assert.Equal(Lines("- menubar", "  - menuitem \"Editor\" [ref=e1]", "  - menuitem \"File\" [ref=e2]", "- text: Hello"),
            Snapshot(Read(Window(Text("Hello"), Text("Hidden", width: 0)), bar)));
    }

    [Fact]
    public void ACellHasTheFocusOnlyWhenItsProgramSaysSo()
    {
        Fake Cell(int x, AxElement inside) => new Fake("AXCell", (x, 100, 200, 20), inside).Has("AXFocused", true);
        Fake done = Cell(0, new Fake("AXCheckBox", (0, 100, 20, 20)).Has("AXValue", 0.0)), task = Cell(200, Text("Task", 200, 100));
        Fake window = Window(new Fake("AXTable", (0, 100, 400, 100)).Has("AXVisibleRows", new AxElement[] { new Fake("AXRow", (0, 100, 400, 20), done, task) }));
        UiElement[] Focused(AxElement? focus) =>
            All(AxReader.Window(window, new ScreenRect(0, 0, 800, 600), null, focus, [], _ => false, default)!).Where(element => element.Is(ElementState.Focused)).ToArray();
        Assert.Empty(Focused(null));
        Assert.Same(task, Focused(task).Single().Handle);
    }

    [Fact]
    public void AFieldSaysWhichTokensItHolds()
    {
        Fake Person(string name) => new Fake("AXTextField", (50, 40, 40, 16)).Has("AXSubrole", "AXTextAttachment").Has("AXValue", name);
        Fake to = new Fake("AXTextField", (50, 40, 200, 20), Person("Ann"), Person("Bob")).Has("AXDescription", "To");
        Assert.Equal(Lines("- textbox \"To\" [ref=e1]: Ann, Bob, ca"), Snapshot(Read(Window(to.Has("AXValue", "\uFFFC\uFFFCca")))));
        // In a longer text it is a picture, which has nothing to say.
        Assert.Equal(Lines("- text [ref=e1]: See here"), Snapshot(Read(Window(new Fake("AXTextArea", (50, 40, 200, 20), Person("Ann")).Has("AXValue", "See \uFFFChere")))));
    }

    [Fact]
    public void FilesHaveARefHoweverTheyAreShown()
    {
        Fake Icon(int x, string name) => new Fake("AXGroup", (x, 40, 80, 70), new Fake("AXImage", (x, 40, 40, 40)).Has("AXDescription", "folder"),
            new Fake("AXTextField", (x, 90, 80, 20)).Has("AXValue", name)).Has("AXSelected", name == "b.txt");
        Fake icons = new Fake("AXScrollArea", (0, 40, 400, 100), new Fake("AXList", (0, 40, 400, 2000),
            new Fake("AXList", (0, 40, 400, 2000), Icon(4, "a.txt"), Icon(100, "b.txt"), Icon(4, "c.txt").Has("AXPosition", new CGPoint(4, 900))).Has("AXSubrole", "AXSectionList"))
            .Has("AXSubrole", "AXCollectionList"));
        // A list that goes on to the edge starts further right than its scroll area, and still is above what is said of the rest.
        Assert.Equal(Lines("- list", "  - option \"a.txt\" [ref=e1]", "  - option \"b.txt\" [selected] [ref=e2]", "- text: (more below; scroll to see it)"), Snapshot(Read(Window(icons))));

        Fake Name(int y, string name) => new Fake("AXTextField", (30, y, 100, 24)).Has("AXValue", name).Has("AXSelected", name == "b.txt");
        Fake column = new Fake("AXBrowser", (0, 40, 400, 200), new Fake("AXScrollArea", (0, 40, 120, 200), new Fake("AXList", (0, 40, 120, 200), Name(44, "a.txt"), Name(68, "b.txt"))));
        Assert.Equal(Lines("- list", "  - option \"a.txt\" [ref=e1]", "  - option \"b.txt\" [selected] [ref=e2]"), Snapshot(Read(Window(column))));
    }

    [Fact]
    public void ControlsWithoutANameSayWhatTheyAre() => Assert.Equal(
        Lines("- button \"Color\" [ref=e1]", "- button [expanded] [ref=e2]"), Snapshot(Read(Window(
            new Fake("AXColorWell", (10, 40, 40, 20)).Has("AXValue", "rgb 1 0 0 1"), new Fake("AXDisclosureTriangle", (60, 40, 20, 20)).Has("AXValue", 1.0)))));

    [Fact]
    public void WhatIsScrolledOutOfSightIsLeftOutAndSaid()
    {
        Fake box = new Fake("AXCheckBox", (20, 110, 100, 20)).Has("AXTitle", "Wrap").Has("AXValue", 1.0);
        UiElement root = Read(Window(new Fake("AXScrollArea", (10, 100, 400, 200),
            Text("Above", y: 60), box, Text("Shown", y: 150), Text("Half", y: 290), Text("Below", y: 340))));
        Assert.Equal(Lines("- checkbox \"Wrap\" [checked] [ref=e1]", "- text: Shown", "- text: Half", "- text: (more above and below; scroll to see it)"), Snapshot(root));
        // A click goes to the part that shows.
        Assert.Equal(new ScreenRect(10, 290, 100, 10), All(root).Single(element => element.Value == "Half").Bounds);
        // Read again by itself, it is where it was.
        Assert.Equal(All(root).Single(element => element.Role == "checkbox").Bounds, AxReader.Element(box, _ => false, default)!.Bounds);
        // The scroll bar knows better than what is not there.
        Fake area = new Fake("AXScrollArea", (10, 100, 400, 200), Text("Shown", y: 150)).Has("AXVerticalScrollBar", new Fake("AXScrollBar").Has("AXValue", 0.4));
        Assert.Contains("(more above and below; scroll to see it)", Snapshot(Read(Window(area))));
    }

    [Fact]
    public void APasswordIsNotRead()
    {
        UiElement root = Read(Window(new Fake("AXTextField", (10, 100, 200, 24)).Has("AXSubrole", "AXSecureTextField").Has("AXTitle", "Password")
            .Has("AXValue", "secret").Has("AXFocused", true).Has("AXSelectedTextRange", new CFRange(0, 6)).Takes("AXValue", "AXSelectedText")));
        UiElement field = root.Children.Single();
        Assert.True(field.Is(ElementState.Password));
        Assert.False(field.Is(ElementState.Editable));
        Assert.Equal((null, 0), (field.Value, field.SelectedText));
        Assert.Equal(Lines("- textbox \"Password\" [password] [focused] [ref=e1]"), Snapshot(root));
    }

    [Fact]
    public void OfALongTextThePartThatShowsIsRead()
    {
        string text = string.Concat(Enumerable.Range(1, 1000).Select(line => $"Line {line:0000}\n"));
        Fake area = new Fake("AXTextArea", (10, 100, 400, 9000)).Has("AXValue", text).Has("AXNumberOfCharacters", (double)text.Length)
            .Has("AXVisibleCharacterRange", new CFRange(100, 30)).Takes("AXValue", "AXSelectedText");
        UiElement field = All(Read(Window(new Fake("AXScrollArea", (10, 100, 400, 200), area)))).Single(element => element.Role == "textbox");
        Assert.Equal(("Line 0011\nLine 0012\nLine 0013\n", 100, text.Length - 130), (field.Value, field.TextBefore, field.TextAfter));
        Assert.True(field.Is(ElementState.Editable) && field.Is(ElementState.MultiLine));
    }

    [Fact]
    public void AListOfFilesIsItsVisibleRows()
    {
        Fake Row(string name, int y, double? open) => new Fake("AXRow", (0, y, 400, 20), new Fake("AXCell", (0, y, 200, 20),
                [.. open is { } value ? new[] { new Fake("AXDisclosureTriangle", (0, y, 10, 10)).Has("AXValue", value) } : [],
                    new Fake("AXTextField", (20, y, 150, 16)).Has("AXValue", name).Takes("AXValue")]),
            new Fake("AXCell", (200, y, 200, 20), Text("4 KB", 210, y))).Has("AXDisclosing", open == 1).Has("AXSelected", name == "notes.txt");
        Fake Title(string title, int x) => new Fake("AXButton", (x, 100, 200, 20)).Has("AXSubrole", "AXSortButton").Has("AXTitle", title);
        Fake[] rows = [Row("Pictures", 120, 0), Row("Texts", 140, 1), Row("notes.txt", 160, null)];
        Fake list = new Fake("AXOutline", (0, 100, 400, 4000), Row("Never seen", 3000, null)).Has("AXVisibleRows", rows)
            .Has("AXHeader", new Fake("AXGroup", (0, 100, 400, 20), Title("Name", 0), Title("Size", 200)));
        Assert.Equal(Lines(
            "- treegrid",
            "  - row: Name | Size",
            "  - row [collapsed] [ref=e1]: Pictures | 4 KB",
            "  - row [expanded] [ref=e2]: Texts | 4 KB",
            "  - row [selected] [ref=e3]: notes.txt | 4 KB"), Snapshot(Read(Window(list))));
    }

    [Fact]
    public void OfALongPageOnlyWhatShowsIsAskedFor()
    {
        Fake[] paragraphs = Enumerable.Range(0, 5000).Select(i => Text($"Paragraph {i}", 20, 100 + (i - 3000) * 20)).ToArray();
        UiElement root = Read(Window(new Fake("AXScrollArea", (0, 100, 800, 400), new Fake("AXWebArea", (0, 100 - 60000, 800, 100000), paragraphs).Has("AXTitle", "Long page"))));
        UiElement[] shown = All(root).Where(element => element.Role == "text").ToArray();
        Assert.Equal("Paragraph 3000", shown[0].Value);
        Assert.Equal("Paragraph 3019", shown[19].Value);
        Assert.Equal(["(more above and below; scroll to see it)"], shown[20..].Select(element => element.Value));
        Assert.All(All(root), element => Assert.Equal(0, element.Unread));
        Assert.InRange(paragraphs.Sum(paragraph => paragraph.Asked), 20, 230);
    }

    [Fact]
    public void AMenuIsNotCutOffByTheWindowItIsOver()
    {
        Fake item = new Fake("AXMenuItem", (780, 700, 200, 20)).Has("AXTitle", "Rename").Has("AXMenuItemMarkChar", "✓");
        UiElement root = Read(Window(Text("Text")), null, new Fake("AXMenu", (780, 590, 200, 200), item));
        Assert.Equal(Lines("- text: Text", "- menu", "  - menuitem \"Rename\" [checked] [ref=e1]"), Snapshot(root));
        UiElement read = All(root).Single(element => element.Role == "menuitem");
        Assert.Equal((new ScreenRect(780, 700, 200, 20), true), (read.Bounds, read.Is(ElementState.Over)));
    }

    [Fact]
    public void ATerminalInAPageIsATerminal()
    {
        Fake typed = new Fake("AXTextArea", (10, 100, 5, 10)).Has("AXDOMClassList", new object?[] { "xterm-helper-textarea" }).Has("AXFocused", true).Takes("AXValue");
        Assert.True(AxReader.Alone(typed, default)!.Is(ElementState.Terminal));
    }

    [Fact]
    public void AnElementThatIsGoneIsNull()
    {
        Assert.Null(AxReader.Window(new Fake("AXWindow").Has("AXRole", null), default, null, null, [], _ => false, default));
        Assert.Null(AxReader.Element(new Fake("AXButton").Has("AXRole", null), _ => false, default));
    }

    // ---------------------------------------------------------------- operating

    private static Fake Field(string text, params string[] takes)
    {
        Fake field = null!;
        (int Start, int Length) selection = (text.Length, 0);
        return field = new Fake("AXTextField")
        {
            OnSet = (attribute, value) =>
            {
                string now = (string)field.Get("AXValue")!;
                switch (attribute)
                {
                    case "AXSelectedTextRange":
                        selection = ((int)((CFRange)value).Location, (int)((CFRange)value).Length);
                        break;
                    case "AXSelectedText":
                        field.Has("AXValue", now.Remove(selection.Start, selection.Length).Insert(selection.Start, (string)value));
                        break;
                    case "AXValue":
                        field.Has("AXValue", value);
                        break;
                }
            },
        }.Has("AXValue", text).Takes(takes);
    }

    [Fact]
    public void TextIsPutInAsIfItWereTyped()
    {
        Fake field = Field("Dear ", "AXSelectedText", "AXSelectedTextRange", "AXValue");
        Assert.Equal(Insertion.Done, AxActions.Insert(field, "陳 🙂", replace: false, default));
        Assert.Equal("Dear 陳 🙂", field.Get("AXValue"));
        Assert.Equal(Insertion.Done, AxActions.Insert(field, "Bye", replace: true, default));
        Assert.Equal("Bye", field.Get("AXValue"));
        Assert.DoesNotContain(field.Done, done => done.StartsWith("AXValue=", StringComparison.Ordinal));
        // What is there already needs no change to prove itself.
        int before = field.Done.Count;
        Assert.Equal(Insertion.Done, AxActions.Insert(field, "Bye", replace: true, default));
        Assert.Equal(before, field.Done.Count);
    }

    [Fact]
    public void AFieldThatTakesOnlyItsWholeTextGetsThat()
    {
        Fake field = Field("Dear ", "AXValue");
        Assert.Equal(Insertion.Done, AxActions.Insert(field, "Bye", replace: true, default));
        Assert.Equal("Bye", field.Get("AXValue"));
        // At the cursor it has to be typed.
        Assert.Equal(Insertion.Refused, AxActions.Insert(field, "!", replace: false, default));
        Assert.Equal("Bye", field.Get("AXValue"));
    }

    [Fact]
    public void ATextThatWasAcceptedIsWaitedForAndGivenOnce()
    {
        Fake late = null!;
        late = new Fake("AXTextField")
        {
            OnSet = (attribute, value) =>
            {
                if (attribute == "AXSelectedText")
                    Task.Delay(700).ContinueWith(_ => late.Has("AXValue", value));
            },
        }.Has("AXValue", "").Takes("AXValue", "AXSelectedText");
        Assert.Equal(Insertion.Done, AxActions.Insert(late, "tea", replace: true, default));
        Assert.Equal(["AXSelectedText=tea"], late.Done);

        // One that never shows it may have it all the same.
        Fake silent = new Fake("AXTextField") { OnSet = (_, _) => { } }.Has("AXValue", "").Takes("AXValue", "AXSelectedText");
        Assert.Equal(Insertion.Unconfirmed, AxActions.Insert(silent, "tea", replace: true, default));
        Assert.Equal(["AXSelectedText=tea"], silent.Done);
    }

    [Fact]
    public void APasswordIsNotFilledIn()
    {
        Fake field = Field("", "AXValue", "AXSelectedText").Has("AXSubrole", "AXSecureTextField");
        Assert.Equal(Insertion.Refused, AxActions.Insert(field, "secret", replace: true, default));
        Assert.Empty(field.Done);
    }

    [Fact]
    public void AnElementIsPressedOrOpensItsMenu()
    {
        Assert.True(AxActions.Press(new Fake("AXButton") { Actions = ["AXPress"] }));
        var menu = new Fake("AXMenuButton") { Actions = ["AXShowMenu"] };
        Assert.True(AxActions.Press(menu));
        Assert.Equal(["AXPress", "AXShowMenu"], menu.Done);
        // A context menu is not what a click on anything else does.
        Assert.False(AxActions.Press(new Fake("AXButton") { Actions = ["AXShowMenu"] }));
    }

    [Fact]
    public void TheFocusIsGivenOnlyToWhatTakesIt()
    {
        Assert.True(AxActions.Focus(new Fake("AXTextField").Takes("AXFocused"), default));
        Assert.False(AxActions.Focus(new Fake("AXTextField"), default));
        Assert.False(AxActions.Focus(new Fake("AXTextField") { OnSet = (_, _) => { } }.Takes("AXFocused"), default));
    }

    // ---------------------------------------------------------------- keys

    [Fact]
    public void TextIsTypedCharacterByCharacter()
    {
        Assert.Equal(["H", "i", " ", "你", "，", "🙂", "👩‍👩‍👧", "e\u0301", "."], MacEvents.Characters("Hi 你，🙂👩‍👩‍👧e\u0301."));
        // One with more marks than a key can write goes one after the other.
        string marks = "a" + new string('\u0301', MacEvents.MostPerKey) + "🙂";
        Assert.Equal(MacEvents.MostPerKey + 2, MacEvents.Characters(marks).Count());
        Assert.Equal(marks, string.Concat(MacEvents.Characters(marks)));
    }

    // What the keys of layouts of macOS write: alone, with Shift, with Command, with both.
    private static readonly Dictionary<string, string[]> Layouts = new()
    {
        ["American"] = [American, AmericanShifted, American, American],
        ["French"] = [French, FrenchShifted, French, FrenchShifted],
        ["German"] = ["""asdfhgyxcv bqwerzt123465 97ß80+ouüip ljäkö#,-nm.  <""", """ASDFHGYXCV°BQWERZT!"§$&% )/?(=*OUÜIP LJÄKÖ';_NM:  >""",
            """asdfhgyxcv^bqwerzt123465´97ß80+ouüip ljäkö#,-nm.  <""", """asdfhgyxcv°bqwerzt123465`97/80*ouüip ljäkö^;_nm:  >"""],
        ["Russian"] = ["""фыварпячсм>ийцукне123465=97-80ъщгхшз доэлжёб/тью  ]""", """ФЫВАРПЯЧСМ<ИЙЦУКНЕ!"№%,:+(._;)ЪЩГХШЗ ДОЭЛЖЁБ?ТЬЮ  [""",
            American, AmericanShifted],
        // The one of the Chinese input method.
        ["Pinyin"] = ["""asdfhgzxcv§bqweryt123465=97-80】ou【ip lj'k；、，/nm。  ·""", """ASDFHGZXCV±BQWERYT！@#¥ %+（& *）」OU「IP LJ"K：｜《？NM》  ～""",
            """asdfhgzxcv bqweryt123465=97-80]ou[ip lj'k;\,/nm.  `""", """ASDFHGZXCV BQWERYT!@#$^%+(&_*)}OU{IP LJ"K:|<?NM>  ~"""],
        ["Dvorak - QWERTY ⌘"] = ["""aoeudi;qjk§x',.pfy123465]97[80=rg/cl nh-ts\wzbmv  `""", """AOEUDI:QJK±X"<>PFY!@#$^%}(&{*)+RG?CL NH_TS|WZBMV  ~""",
            American, """asdfhgzxcv±bqweryt!@#$^%+(&_*)}ou{ip lj"k:|<?nm>  ~"""],
    };

    private const string American = """asdfhgzxcv§bqweryt123465=97-80]ou[ip lj'k;\,/nm.  `""", AmericanShifted = """ASDFHGZXCV±BQWERYT!@#$^%+(&_*)}OU{IP LJ"K:|<?NM>  ~""",
        French = """qsdfhgwxcv@bazeryt&é"'§(-çè)!à$ou ip ljùkm ;=n,:  <""", FrenchShifted = """QSDFHGWXCV#BAZERYT123465_97°80*OU IP LJ%KM£.+N?/  >""";

    [Theory]
    [InlineData("American", "cmd+s", 1, false)]
    [InlineData("American", "cmd+?", 44, true)]
    [InlineData("American", "ctrl++", 24, true)]
    [InlineData("American", "S", 1, true)]
    [InlineData("American", "shift+s", 1, true)]
    [InlineData("American", "shift+1", 18, false)]
    [InlineData("American", "é", null, false)]
    [InlineData("American", "🙂", null, false)]
    [InlineData("French", "cmd+a", 12, false)]  // where an American keyboard has cmd+q
    [InlineData("French", "cmd+z", 13, false)]  // and cmd+w
    [InlineData("French", "cmd+1", 18, true)]
    [InlineData("German", "cmd+z", 16, false)]
    [InlineData("German", "cmd+/", 26, true)]
    [InlineData("German", "cmd+[", null, false)]
    [InlineData("Russian", "cmd+s", 1, false)]
    [InlineData("Russian", "cmd+?", 44, true)]
    [InlineData("Russian", "ctrl+a", 0, false)]
    [InlineData("Russian", "cmd+:", 41, true)]
    [InlineData("Russian", "ы", 1, false)]
    [InlineData("Pinyin", "cmd+s", 1, false)]
    [InlineData("Pinyin", "cmd+?", 44, true)]
    [InlineData("Pinyin", "cmd++", 24, true)]
    [InlineData("Pinyin", "ctrl+[", 33, false)]
    [InlineData("Pinyin", "?", 44, true)]
    [InlineData("Pinyin", "，", 43, false)]
    [InlineData("Dvorak - QWERTY ⌘", "cmd+s", 1, false)]
    [InlineData("Dvorak - QWERTY ⌘", "cmd+?", 44, true)]
    [InlineData("Dvorak - QWERTY ⌘", "ctrl+s", 41, false)]
    public void AShortcutsKeyIsWhereTheLayoutInUseHasIt(string layout, string stroke, int? code, bool shift)
    {
        Assert.All(Layouts[layout], layer => Assert.Equal(51, layer.Length));
        Assert.Equal(code is { } at ? ((ushort)at, shift) : null, MacEvents.Locate(KeyStroke.Parse(stroke, KeyModifiers.Command), Layouts[layout]));
    }

    // ---------------------------------------------------------------- names

    [Theory]
    [InlineData("/Applications/Safari.app/Contents/MacOS/Safari", "/Applications/Safari.app")]
    [InlineData("/Applications/A.app/Contents/Frameworks/A Helper.app/Contents/MacOS/A Helper", "/Applications/A.app/Contents/Frameworks/A Helper.app")]
    [InlineData("/usr/local/bin/emacs", null)]
    public void AProgramIsTheApplicationItsExecutableIsIn(string executable, string? bundle) => Assert.Equal(bundle, MacPrograms.BundleOf(executable));

    [Theory]
    [InlineData("protection-override", "System & App Protection Override: add or switch on Term there, for all programs or for the ones to be used.")]
    [InlineData("device-control", "Device Control and Data Access: add or switch on Term there.")]
    [InlineData("accessibility", "Accessibility: add or switch on Term there.")]
    public void ThePermissionIsNamedAsTheSystemsVersionNamesIt(string page, string expected)
    {
        McpAccessNotice notice = MacPermission.ControlNotice(page, "Term");
        Assert.Equal((page, "Term"), (notice.Page, notice.Program));
        Assert.Contains("System Settings > Privacy & Security > " + expected, notice.Text);
    }

    [Theory]
    [InlineData("screen-audio-recording", "Screen & System Audio Recording")]
    [InlineData("screen-recording", "Screen Recording")]
    public void PicturesHaveAPageOfTheirOwn(string page, string expected) =>
        Assert.Contains($"in System Settings > Privacy & Security > {expected}, and", MacPermission.PicturesNotice(page, "Term").Text);

    // ---------------------------------------------------------------- macOS itself

    private sealed class MacFactAttribute : FactAttribute
    {
        public MacFactAttribute()
        {
            if (!OperatingSystem.IsMacOS())
                Skip = "Calls functions of macOS.";
        }
    }

    [MacFact]
    public void InstalledProgramsAreFoundWithTheirNames()
    {
        IReadOnlyList<InstalledApp> all = MacPrograms.Installed();
        InstalledApp finder = all.Single(app => app.Ids.Contains("com.apple.finder")), terminal = all.Single(app => app.Ids.Contains("com.apple.Terminal"));
        Assert.Equal("/System/Library/CoreServices/Finder.app", finder.Handle);
        Assert.Null(ComputerPolicy.Refusal(finder));
        Assert.Contains("runs what is typed into it", ComputerPolicy.Refusal(terminal));
    }

    [MacFact]
    public void WhatIsMissingIsSaidWithoutAnyQuestion()
    {
        // Whether this process has the permissions is the machine's affair.
        Assert.All(new[] { MacPermission.Notice, MacPermission.PictureNotice }.OfType<McpAccessNotice>(), notice => Assert.Contains("System Settings > Privacy & Security > ", notice.Text));
        Assert.Contains("TextEdit", MacPermission.Refusal("TextEdit"));
    }

    [MacFact]
    public async Task TheLayoutInUseIsKnownOnAnyThread()
    {
        string[]? layers = await Task.Run(MacEvents.Layers);
        Assert.Equal(4, layers?.Length);
        Assert.Equal("abcdefghijklmnopqrstuvwxyz", string.Concat(layers![2].Where(char.IsAsciiLetterLower).Order()));
    }

    [MacFact]
    public void AKeySaysOfWhatKindItIs_NotTheOneBeforeIt()
    {
        const ushort A = 0, ArrowLeft = 123, Delete = 117, Enter = 36;
        const ulong BesideTheLetters = 0x800000, OfTheNumberPad = 0x200000;
        var keys = new MacEvents();  // nothing is pressed
        Assert.Equal([0, BesideTheLetters | OfTheNumberPad, BesideTheLetters, 0, 0], new[] { A, ArrowLeft, Delete, Enter, A }.Select(keys.KindOf));
    }

    [MacFact]
    public unsafe void ABlockIsCalledAsAFrameworkCallsIt()
    {
        IntPtr array = MacNative.CreateArray(Enumerable.Range(0, 5).Select(i => MacNative.CreateString("item " + i)).ToArray());
        s_seen.Clear();
        SendBlock(array, sel_registerName("enumerateObjectsUsingBlock:"), MacScreen.CreateBlock(&Item, "v32@?0@8Q16^B24"u8, 77));
        Assert.Equal(Enumerable.Range(0, 5).Select(i => $"77 item {i} {i}"), s_seen);
    }

    private static readonly List<string> s_seen = [];

    [UnmanagedCallersOnly]
    private static unsafe void Item(MacScreen.Block* block, IntPtr item, IntPtr index) => s_seen.Add($"{block->Answer} {MacNative.Read(item)} {index}");

    [DllImport("/usr/lib/libobjc.A.dylib")] private static extern IntPtr sel_registerName(string name);
    [DllImport("/usr/lib/libobjc.A.dylib", EntryPoint = "objc_msgSend")] private static extern unsafe void SendBlock(IntPtr target, IntPtr selector, void* block);
}
