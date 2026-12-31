// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Collections.Concurrent;
using System.Net.Sockets;
using System.Text;
using TensorSharp.AgentHost.Computer;
using TensorSharp.AgentHost.Computer.Linux;

namespace InferenceWeb.Tests;

/// <summary>
/// What the computer server reads and writes on Linux that needs no desktop: menu entries, addresses, a D-Bus
/// message, the windows of a program on an accessibility bus of the test's own, the X server's pictures. The rest is
/// checked on a real X server by eng/agent-harness/computer/computer_e2e.py.
/// </summary>
public sealed class ComputerLinuxTests
{
    private static Func<string, string?> Env(params (string Name, string Value)[] values) => name => values.FirstOrDefault(v => v.Name == name).Value;

    [Fact]
    public void OnlyAnX11SessionCanBeUsed()
    {
        Assert.Null(LinuxDesktop.Unavailable(Env(("DISPLAY", ":0"))));
        Assert.Contains("Wayland session", LinuxDesktop.Unavailable(Env(("DISPLAY", ":0"), ("WAYLAND_DISPLAY", "wayland-0"))));
        Assert.Contains("DISPLAY is not set", LinuxDesktop.Unavailable(Env()));
    }

    [Theory]
    [InlineData(":0", "", 0, 0)]
    [InlineData(":77.1", "", 77, 1)]
    [InlineData("unix:3", "", 3, 0)]
    [InlineData("somehost/unix:3", "", 3, 0)]
    [InlineData("localhost:10.0", "localhost", 10, 0)]
    [InlineData("::1:4", "::1", 4, 0)]
    public void ADisplaysNameSaysWhereItIs(string display, string host, int number, int screen) =>
        Assert.Equal((host, number, screen), X11Connection.ParseDisplay(display));

    [Theory]
    [InlineData("")]
    [InlineData("0")]
    [InlineData(":x")]
    public void AnythingElseIsNoDisplay(string display) => Assert.Throws<IOException>(() => X11Connection.ParseDisplay(display));

    [Theory]
    [InlineData("unix:path=/run/user/1000/bus", "/run/user/1000/bus")]
    [InlineData("unix:guid=12,path=/tmp/a%20b", "/tmp/a b")]
    [InlineData("unix:abstract=/tmp/dbus-X,guid=1", "\0/tmp/dbus-X")]
    [InlineData("tcp:host=localhost,port=1", null)]
    public void ABusIsReachedByItsAddress(string address, string? path) => Assert.Equal(path, DBusConnection.UnixPath(address));

    [Fact]
    public void AMethodCallIsWrittenAsTheSpecificationSays()
    {
        byte[] message = DBusConnection.Message(new DBusCall("a.b", "/c", "d.e", "Get", "su", body => body.String("xyz").UInt32(258)), 7);
        byte[] header = [(byte)'l', 1, 0, 1, 12, 0, 0, 0, 7, 0, 0, 0];
        Assert.Equal(header, message[..12]);
        // Every header field starts at a multiple of 8, and so does the body.
        string text = Encoding.Latin1.GetString(message);
        Assert.Equal("\x01\x01o\0\x02\0\0\0/c\0", text[16..27]);
        Assert.Equal("\x02\x01s\0\x03\0\0\0d.e\0", text[32..44]);
        Assert.Equal("\x03\x01s\0\x03\0\0\0Get\0", text[48..60]);
        Assert.Equal("\x06\x01s\0\x03\0\0\0a.b\0", text[64..76]);
        Assert.Equal("\x08\x01g\0\x02su\0", text[80..88]);
        Assert.Equal(88 - 16, BitConverter.ToInt32(message, 12));
        Assert.Equal("\x03\0\0\0xyz\0\x02\x01\0\0", text[88..]);
    }

    [Fact]
    public void AMenuEntryIsReadWithItsNamesAndCommand()
    {
        DesktopEntry entry = DesktopEntry("""
            # a comment
            [Desktop Entry]
            Type=Application
            Name=Text Editor
            Name[de]=Texteditor
            Name[zh_CN]=文本编辑器
            Exec=env GTK_THEME=x "/opt/my editor/run" --new "say \\"hi\\"" %U
            StartupWMClass=my-editor

            [Desktop Action new-window]
            Name=New Window
            Exec=other
            """)!;
        Assert.Equal(("Text Editor", "my-editor", false), (entry.Name, entry.WindowClass, entry.Terminal));
        Assert.Equal(new[] { "Texteditor", "文本编辑器" }, entry.Names);
        Assert.Equal(("run", 2), (entry.Program, entry.ProgramIndex));
        Assert.Equal(new[] { "env", "GTK_THEME=x", "/opt/my editor/run", "--new", "say \"hi\"" }, entry.Command(null));
        Assert.Equal("/home/ada/a letter.txt", entry.Command("/home/ada/a letter.txt")[^1]);
        // An entry that takes no file gets it at the end.
        Assert.Equal(new[] { "calc", "50%", "/x.txt" }, DesktopEntry("[Desktop Entry]\nType=Application\nName=C\nExec=calc 50%% %i\n")!.Command("/x.txt"));
        Assert.True(DesktopEntry("[Desktop Entry]\nType=Application\nName=Top\nExec=htop\nTerminal=true\n")!.Terminal);
        Assert.False(entry.FileManager);
        // What opens a file as a double click on it does.
        foreach (string files in new[] { "Exec=thunar %F\nCategories=System;FileTools;FileManager;", "Exec=/usr/bin/exo-open --launch FileManager %u", "Exec=xdg-open .", "Exec=gio open ." })
            Assert.True(DesktopEntry("[Desktop Entry]\nType=Application\nName=Files\n" + files)!.FileManager);
        Assert.True(DesktopEntry("[Desktop Entry]\nType=Application\nName=F\nExec=files --rename %F\n")!.Arguments
            > DesktopEntry("[Desktop Entry]\nType=Application\nName=F\nExec=files %F\n")!.Arguments);
    }

    [Theory]
    [InlineData("Type=Link\nName=A page\nURL=https://example.com")]
    [InlineData("Type=Application\nName=Hidden\nExec=x\nNoDisplay=true")]
    [InlineData("Type=Application\nName=Removed\nExec=x\nHidden=true")]
    [InlineData("Type=Application\nName=No command")]
    [InlineData("Type=Application\nName=Not installed\nExec=x\nTryExec=ts-no-such-program")]
    [InlineData("Type=Application\nName=For KDE\nExec=x\nOnlyShowIn=KDE;")]
    [InlineData("Type=Application\nName=Not for GNOME\nExec=x\nNotShowIn=GNOME;")]
    public void WhatTheMenuDoesNotShowIsNoProgram(string lines) => Assert.Null(DesktopEntry("[Desktop Entry]\n" + lines));

    private static DesktopEntry? DesktopEntry(string text) => DesktopEntries.Parse("an.Entry", text.Split('\n'), "ubuntu:GNOME");

    [Theory]
    [InlineData("Password:", true)]
    [InlineData("Enter the passphrase for the key", true)]
    [InlineData("PIN", true)]
    [InlineData("Neues Passwort", true)]
    [InlineData("请输入密码", true)]
    [InlineData("新しいパスワード", true)]
    [InlineData("비밀번호 확인", true)]
    [InlineData("User name", false)]
    [InlineData("Shipping address", false)]
    [InlineData("Opinion", false)]
    public void AFieldOfGtk4IsForAPasswordWhenItsLabelSaysSo(string label, bool password) => Assert.Equal(password, AtSpi.AsksForPassword().IsMatch(label));

    [Fact]
    public void APlaceIsMultipliedByWhatFitsItsProgramAlsoWhileAWindowChangesItsSize()
    {
        var enlargement = new Enlargement();
        ScreenRect large = new(321, 180, 640, 480), small = new(321, 180, 500, 140);
        static ScreenRect Framed(ScreenRect window) => new(window.X - 1, window.Y - 20, window.Width + 2, window.Height + 25);  // as GTK 3 describes it
        // The program is ahead of the X server's answer, or behind it: 1.25 and 1 would fit best.
        Assert.Equal(1, enlargement.Of("gtk3", Framed(small), large, placed: true));
        Assert.Equal(1, enlargement.Of("gtk3", Framed(small), large, placed: true));
        Assert.Equal(1, enlargement.Of("gtk3", Framed(large), small, placed: true));
        Assert.Equal(1, enlargement.Of("gtk3", Framed(small), small, placed: true));

        ScreenRect Half(ScreenRect window) => new(0, 0, window.Width / 2, window.Height / 2);  // GTK 4 gives no place on the screen
        Assert.Equal(1, enlargement.Of("gtk4", Half(large), small, placed: false));
        Assert.Equal(2, enlargement.Of("gtk4", Half(large), large, placed: false));
        Assert.Equal(2, enlargement.Of("gtk4", Half(small), large, placed: false));

        // Qt rounds.
        Assert.Equal(1.25, enlargement.Of("qt", new ScreenRect(290, 156, 700, 500), new ScreenRect(362, 195, 875, 625), placed: true));
        // Enlarged while it runs: that has to show twice.
        Assert.Equal(1.25, enlargement.Of("qt", new ScreenRect(200, 100, 700, 500), new ScreenRect(400, 200, 1400, 1000), placed: true));
        Assert.Equal(2, enlargement.Of("qt", new ScreenRect(200, 100, 700, 500), new ScreenRect(400, 200, 1400, 1000), placed: true));
    }

    /// <summary>What locks the screen may have something above it, such as a note.</summary>
    [Fact]
    public void ALockedScreenIsRecognisedUnderOtherWindows()
    {
        static DesktopApp Program(string id) => new(id, 1, [id], [new DesktopWindow(1u, "", default, true)]);
        Assert.True(LinuxDesktop.IsLocked([Program("dunst"), Program("i3lock")]));
        Assert.True(LinuxDesktop.IsLocked([Program("polkit-gnome-authentication-agent-1")]));  // a dialog for the user only, on top
        Assert.False(LinuxDesktop.IsLocked([Program("mousepad"), Program("dunst")]));
        Assert.False(LinuxDesktop.IsLocked([]));
    }

    // ---------------------------------------------------------------- windows on an accessibility bus

    [UnixFact]
    public void WhatHasTheFocusIsFoundWhereItIsScrolledOutOfSight()
    {
        ScreenRect place = new(0, 0, 800, 600);
        static Part Field(uint role, string name, params int[] states) => new(role, name, new ScreenRect(100, 10, 200, 20), [Visible, Editable, .. states]);
        UiElement? Focused(string toolkit, params Part[] parts)
        {
            using var bus = new Bus(toolkit, new Part(23, "Shop", place, [Showing, Visible, 1], parts));
            using AtSpi reader = bus.Open();
            var window = new DesktopWindow(1u, "Shop", place, true);
            return reader.Focused(Bus.Pid, window, [window], CancellationToken.None);
        }

        Part text = new(29, "Far below", new ScreenRect(0, 300, 100, 20), [Showing, Visible]), password = Field(40, "Password", FocusedState), name = Field(79, "Name", FocusedState);
        Part Pane(uint role, params Part[] parts) => new(role, "Shop", place, [Showing, Visible], [.. parts, text]);
        Assert.True(Focused("gtk", Pane(49, password))!.Is(ElementState.Password));
        Assert.Equal("Name", Focused("Gecko", Pane(95, name))!.Name);
        Assert.Null(Focused("gtk", Pane(49)));

        // The address of a browser goes on saying that it has the focus when the page has got it.
        Part address = Field(79, "Address", Showing, FocusedState);
        Assert.True(Focused("Chromium", address, Pane(95, password))!.Is(ElementState.Password));
        Assert.Equal("Name", Focused("Chromium", address, Pane(95, name))!.Name);
        Assert.Equal("Address", Focused("Chromium", address, Pane(95))!.Name);
        // Then a page that is too large to be searched leaves it open.
        Part endless = Pane(95, new Part(55, "Numbers", place, [Showing, Visible], 1_000_000, i => new Part(56, "", default, [Visible])));
        Assert.Null(Focused("Chromium", address, endless));
        Assert.Equal("Address", Focused("gtk", address, endless)!.Name);
        Assert.Null(Focused("gtk", endless));
    }

    [UnixFact]
    public void AWindowWithoutEndIsReadAsFarAsIsUseful()
    {
        ScreenRect place = new(0, 0, 800, 600);
        foreach ((int children, int most) in new[] { (1, 200), (3, 12_000) })
        {
            Part Endless(int _) => new(39, "part", place, [Showing, Visible], children, Endless);
            using var bus = new Bus("gtk", Endless(0) with { Role = 23, Name = "Endless" });
            using AtSpi reader = bus.Open();
            var window = new DesktopWindow(1u, "Endless", place, true);
            UiElement[] all = All(reader.Read(Bus.Pid, window, [window], CancellationToken.None)!).ToArray();
            Assert.InRange(all.Length, 100, most);
            Assert.Contains(all, one => one.Unread == children);
            Assert.Null(reader.Focused(Bus.Pid, window, [window], CancellationToken.None));
        }

        static IEnumerable<UiElement> All(UiElement element) => element.Children.SelectMany(All).Prepend(element);
    }

    // The numbers of AT-SPI's states.
    private const int Editable = 7, FocusedState = 12, Showing = 25, Visible = 30;

    /// <summary>A part of a window, with AT-SPI's number of its role. What is in it is made when it is asked for.</summary>
    private sealed record Part(uint Role, string Name, ScreenRect Place, int[] States, int Count, Func<int, Part> Child)
    {
        public Part(uint role, string name, ScreenRect place, int[] states, params Part[] children) : this(role, name, place, states, children.Length, i => children[i]) { }
    }

    /// <summary>An accessibility bus with one program on it, which has one window.</summary>
    private sealed class Bus : IDisposable
    {
        public const int Pid = 4711;

        private readonly string _path = Path.Combine(Path.GetTempPath(), "ts-bus-" + Guid.NewGuid().ToString("N")[..8]);
        private readonly Socket _door = new(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        private readonly string _toolkit;
        private readonly Part _window;
        private readonly Task _work;

        public Bus(string toolkit, Part window)
        {
            (_toolkit, _window) = (toolkit, window);
            _door.Bind(new UnixDomainSocketEndPoint(_path));
            _door.Listen();
            _work = Task.Run(Serve);
        }

        public AtSpi Open() => new(DBusConnection.Open("unix:path=" + _path, CancellationToken.None));

        public void Dispose()
        {
            _door.Dispose();
            Assert.True(_work.Wait(TimeSpan.FromSeconds(10)));
            File.Delete(_path);
        }

        private void Serve()
        {
            using var stream = new NetworkStream(_door.Accept(), ownsSocket: true);
            using var input = new BufferedStream(stream, 1 << 16);
            // Answered beside the reading: many calls are sent before the first answer is read.
            using var answers = new BlockingCollection<byte[]>();
            Task writing = Task.Run(() =>
            {
                foreach (byte[] answer in answers.GetConsumingEnumerable())
                    stream.Write(answer);
            });
            Assert.StartsWith("\0AUTH EXTERNAL ", Line());
            answers.Add("OK 1234\r\n"u8.ToArray());
            Assert.Equal("BEGIN\r\n", Line());
            var head = new byte[16];
            while (input.ReadAtLeast(head, 16, throwOnEndOfStream: false) == 16)
            {
                int fields = 16 + BitConverter.ToInt32(head, 12);
                var rest = new byte[(fields + 7) / 8 * 8 + BitConverter.ToInt32(head, 4) - 16];
                input.ReadExactly(rest);
                answers.Add(Answer([.. head, .. rest], fields));
            }
            answers.CompleteAdding();
            writing.Wait();

            string Line()
            {
                var line = new StringBuilder();
                while (!line.ToString().EndsWith("\r\n", StringComparison.Ordinal))
                    line.Append((char)input.ReadByte());
                return line.ToString();
            }
        }

        private byte[] Answer(byte[] call, int fields)
        {
            var header = new DBusReader(call[..fields], "");
            header.Align(8);
            header.UInt32();
            header.UInt32();
            uint serial = header.UInt32();
            string path = "", member = "", destination = "";
            for (int end = header.ArrayEnd(8); header.Before(end); header.Align(8))
            {
                byte code = header.Byte();
                string value = header.SignatureValue() == "g" ? header.SignatureValue() : header.String();
                (path, member, destination) = (code == 1 ? value : path, code == 3 ? value : member, code == 6 ? value : destination);
            }
            var body = new DBusWriter();
            string signature = Write(body, destination, path, member, new DBusReader(call[((fields + 7) / 8 * 8)..], ""));
            // 2 is an answer, 3 an error; 5 is the field with the call it is for, 8 the one with the signature.
            DBusWriter message = new DBusWriter().Byte((byte)'l').Byte((byte)(signature.Length > 0 ? 2 : 3)).Byte(1).Byte(1).UInt32((uint)body.Length).UInt32(1).UInt32(0);
            message.Align(8).Byte(5).Signature("u").UInt32(serial);
            if (signature.Length > 0)
                message.Align(8).Byte(8).Signature("g").Signature(signature);
            message.SetUInt32(12, (uint)(message.Length - 16));
            message.Align(8).Add(body.ToArray());
            return message.ToArray();
        }

        // A part's path is its place in the window: /0 is the window, /0/2 the third thing in it.
        private string Write(DBusWriter body, string destination, string path, string member, DBusReader given)
        {
            if (member == "GetConnectionUnixProcessID")
                return Written(body.UInt32(Pid), "u");
            if (member == "GetChildren" && destination == "org.a11y.atspi.Registry")
                return References(["/program"]);
            if (path == "/program")
                return member == "GetChildren" ? References(["/0"])
                    : member == "Get" && given.String() != "" && given.String() == "ToolkitName" ? Written(body.Signature("s").String(_toolkit), "v") : "";
            if (!path.StartsWith("/0", StringComparison.Ordinal))
                return member == "Hello" ? Written(body.String(":1.1"), "s") : "";
            Part part = path.Split('/')[2..].Aggregate(_window, (within, index) => within.Child(int.Parse(index)));
            switch (member)
            {
                case "GetRole":
                    return Written(body.UInt32(part.Role), "u");
                case "GetState":
                    ulong states = part.States.Aggregate(0ul, (all, state) => all | 1ul << state);
                    return Written(body.UInt32(8).UInt32((uint)states).UInt32((uint)(states >> 32)), "au");
                case "GetExtents":
                    return Written(body.Int32(part.Place.X).Int32(part.Place.Y).Int32(part.Place.Width).Int32(part.Place.Height), "(iiii)");
                case "GetChildren":
                    return References(Enumerable.Range(0, part.Count).Select(i => $"{path}/{i}"));
                case "GetChildAtIndex":
                    return Written(body.String(":1.7").String($"{path}/{given.Int32()}"), "(so)");
                case "Get":
                    given.String();
                    return given.String() switch
                    {
                        "Name" => Written(body.Signature("s").String(part.Name), "v"), "ChildCount" => Written(body.Signature("i").Int32(part.Count), "v"), _ => "",
                    };
                default:
                    return "";
            }

            string References(IEnumerable<string> paths)
            {
                body.UInt32(0).Align(8);
                foreach (string one in paths)
                    body.Align(8).String(":1.7").String(one);
                body.SetUInt32(0, (uint)(body.Length - 8));
                return "a(so)";
            }

            static string Written(DBusWriter _, string signature) => signature;
        }
    }

    private sealed class UnixFactAttribute : FactAttribute
    {
        public UnixFactAttribute()
        {
            if (OperatingSystem.IsWindows())
                Skip = "D-Bus names the user as Unix does.";
        }
    }

    [Fact]
    public void APictureOfTheXServerIsReadWhateverItsPixelsAre()
    {
        // Two rows of one pixel: red with a little green, then blue.
        Picture deep = LinuxDesktop.Pixels([0x00, 0x10, 0xFF, 0x00, 0xFF, 0x00, 0x00, 0x00], 1, 2, (32, 4, 0xFF0000, 0xFF00, 0xFF));
        Assert.Equal(new byte[] { 255, 16, 0, 0, 0, 255 }, deep.Rgb);
        // 24 bits a pixel, rows filled up to 4 bytes.
        Picture packed = LinuxDesktop.Pixels([1, 2, 3, 0, 4, 5, 6, 0], 1, 2, (24, 4, 0xFF0000, 0xFF00, 0xFF));
        Assert.Equal(new byte[] { 3, 2, 1, 6, 5, 4 }, packed.Rgb);
        Picture sixteen = LinuxDesktop.Pixels([0x00, 0xF8, 0xE0, 0x07], 2, 1, (16, 4, 0xF800, 0x07E0, 0x001F));
        Assert.Equal(new byte[] { 255, 0, 0, 0, 255, 0 }, sixteen.Rgb);
    }
}
