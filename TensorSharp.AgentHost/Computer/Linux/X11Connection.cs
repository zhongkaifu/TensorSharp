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
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Sockets;
using System.Text;
using System.Threading;

namespace TensorSharp.AgentHost.Computer.Linux
{
    /// <summary>One request of the X11 protocol (little-endian), of the core protocol or an extension.</summary>
    internal sealed class XRequest(byte opcode, byte detail = 0)
    {
        private readonly List<byte> _bytes = [opcode, detail, 0, 0];

        public XRequest U8(params byte[] values)
        {
            _bytes.AddRange(values);
            return this;
        }

        public XRequest U16(params int[] values)
        {
            foreach (int value in values)
                _bytes.AddRange([(byte)value, (byte)(value >> 8)]);
            return this;
        }

        public XRequest U32(params uint[] values)
        {
            foreach (uint value in values)
                _bytes.AddRange([(byte)value, (byte)(value >> 8), (byte)(value >> 16), (byte)(value >> 24)]);
            return this;
        }

        public byte[] ToArray()
        {
            while (_bytes.Count % 4 != 0)
                _bytes.Add(0);
            _bytes[2] = (byte)(_bytes.Count / 4);
            _bytes[3] = (byte)(_bytes.Count / 4 >> 8);
            return _bytes.ToArray();
        }
    }

    /// <summary>A reply, by the offsets the protocol gives its fields.</summary>
    internal readonly record struct XReply(byte[]? Data)
    {
        /// <summary>False for a request that failed, such as one about a window that is gone.</summary>
        public bool Ok => Data != null;

        public byte U8(int at) => Data![at];

        public int U16(int at) => BinaryPrimitives.ReadUInt16LittleEndian(Data.AsSpan(at));

        public int I16(int at) => BinaryPrimitives.ReadInt16LittleEndian(Data.AsSpan(at));

        public uint U32(int at) => BinaryPrimitives.ReadUInt32LittleEndian(Data.AsSpan(at));
    }

    /// <summary>
    /// A client of an X server by the X11 protocol itself. Xlib would end this whole process when the server goes
    /// away, and cannot be waited on with a limit; the few requests a desktop needs are simple to make without it.
    /// </summary>
    internal sealed class X11Connection : IDisposable
    {
        private static readonly TimeSpan Limit = TimeSpan.FromSeconds(5);

        private readonly WireSocket _socket;
        private readonly Dictionary<string, uint> _atoms = new(StringComparer.Ordinal);
        private long _sequence;
        private uint _pings, _resources, _unseen;

        public uint Root { get; private set; }

        public ScreenRect Screen { get; private set; }

        /// <summary>The part of a window's number that its program chose; the rest tells which program's it is.</summary>
        public uint ResourceMask { get; private set; }

        public byte MinKeycode { get; private set; }

        public byte MaxKeycode { get; private set; }

        /// <summary>How the root window's pixels lie in memory.</summary>
        public (int BitsPerPixel, int RowAlignment, uint Red, uint Green, uint Blue) Pixels { get; private set; }

        private X11Connection(WireSocket socket) => _socket = socket;

        /// <summary>Connect to <paramref name="display"/> (<c>:0</c>, <c>localhost:10.0</c>) with the user's X authority.</summary>
        /// <exception cref="IOException">There is no server, or it does not accept this user.</exception>
        public static X11Connection Open(string display, CancellationToken cancellationToken)
        {
            (string host, int number, int screen) = ParseDisplay(display);
            string failure = "";
            foreach ((string name, byte[] data) in Cookies(number).Append(("", [])))
            {
                var connection = new X11Connection(Connect(host, number));
                try
                {
                    if (connection.SetUp(name, data, screen, cancellationToken) is not { } refused)
                        return connection;
                    failure = refused;
                    connection.Dispose();
                }
                catch (Exception ex) when (ex is TimeoutException or IOException or SocketException)
                {
                    connection.Dispose();
                    failure = ex.Message;
                }
            }
            throw new IOException($"the X server {display} did not accept the connection: {failure.Trim()}");
        }

        internal static (string Host, int Number, int Screen) ParseDisplay(string display)
        {
            int colon = display.LastIndexOf(':');
            string[] numbers = colon < 0 ? [] : display[(colon + 1)..].Split('.');
            if (numbers.Length == 0 || !int.TryParse(numbers[0], NumberStyles.None, CultureInfo.InvariantCulture, out int number))
                throw new IOException($"'{display}' is not the name of an X display");
            string host = display[..colon];
            return (host[(host.LastIndexOf('/') + 1)..] is "unix" ? "" : host, number,
                numbers.Length > 1 && int.TryParse(numbers[1], NumberStyles.None, CultureInfo.InvariantCulture, out int screen) ? screen : 0);
        }

        private static WireSocket Connect(string host, int number)
        {
            try
            {
                if (host.Length > 0)
                    return WireSocket.Tcp(host, 6000 + number);
                string path = "/tmp/.X11-unix/X" + number.ToString(CultureInfo.InvariantCulture);
                try
                {
                    return WireSocket.Unix(path);
                }
                catch (SocketException)
                {
                    return WireSocket.Unix("\0" + path);
                }
            }
            catch (SocketException ex)
            {
                throw new IOException($"there is no X server at {host}:{number} ({ex.Message})", ex);
            }
        }

        // The MIT-MAGIC-COOKIE-1 entries for the display in the user's X authority file, whose numbers are big-endian.
        private static List<(string, byte[])> Cookies(int display)
        {
            var cookies = new List<(string, byte[])>();
            string file = Environment.GetEnvironmentVariable("XAUTHORITY") is { Length: > 0 } named
                ? named
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".Xauthority");
            byte[] bytes;
            try
            {
                bytes = File.ReadAllBytes(file);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return cookies;
            }
            for (int at = 2; at < bytes.Length; at += 2)
            {
                string[] parts = new string[4];  // address, display number, the method's name, its data
                for (int part = 0; part < 4; part++)
                {
                    if (at + 2 > bytes.Length || at + 2 + BinaryPrimitives.ReadUInt16BigEndian(bytes.AsSpan(at)) is var end && end > bytes.Length)
                        return cookies;
                    parts[part] = Encoding.Latin1.GetString(bytes, at + 2, end - at - 2);
                    at = end;
                }
                if (parts[2] == "MIT-MAGIC-COOKIE-1" && (parts[1].Length == 0 || parts[1] == display.ToString(CultureInfo.InvariantCulture)))
                    cookies.Add((parts[2], Encoding.Latin1.GetBytes(parts[3])));
            }
            return cookies;
        }

        // The connection's first exchange. Returns why the server refused it; null when it did not.
        private string? SetUp(string authName, byte[] authData, int screen, CancellationToken cancellationToken)
        {
            byte[] name = Encoding.ASCII.GetBytes(authName);
            var hello = new List<byte> { (byte)'l', 0, 11, 0, 0, 0, (byte)name.Length, 0, (byte)authData.Length, 0, 0, 0 };
            foreach (byte[] text in new[] { name, authData })
            {
                hello.AddRange(text);
                hello.AddRange(new byte[(4 - text.Length % 4) % 4]);
            }
            _socket.Send(hello.ToArray());
            var clock = Stopwatch.StartNew();
            var head = new XReply(_socket.Take(8, clock, Limit, cancellationToken));
            var setup = new XReply(_socket.Take(head.U16(6) * 4, clock, Limit, cancellationToken));
            if (head.U8(0) != 1)
                return Encoding.UTF8.GetString(setup.Data!, 0, Math.Min((int)head.U8(1), setup.Data!.Length));

            (_resources, ResourceMask) = (setup.U32(4), setup.U32(8));
            int vendor = setup.U16(16), screens = setup.U8(20), formats = setup.U8(21);
            MinKeycode = setup.U8(26);
            MaxKeycode = setup.U8(27);
            int at = 32 + (vendor + 3) / 4 * 4;
            var pixels = new Dictionary<int, (int Bits, int Alignment)>();
            for (int i = 0; i < formats; i++, at += 8)
                pixels[setup.U8(at)] = (setup.U8(at + 1), setup.U8(at + 2) / 8);
            for (int i = 0; i < screens; i++)
            {
                bool wanted = i == Math.Min(screen, screens - 1);
                uint visual = setup.U32(at + 32);
                int depth = setup.U8(at + 38), depths = setup.U8(at + 39);
                if (wanted)
                {
                    Root = setup.U32(at);
                    Screen = new ScreenRect(0, 0, setup.U16(at + 20), setup.U16(at + 22));
                }
                at += 40;
                for (int d = 0; d < depths; d++)
                {
                    int visuals = setup.U16(at + 2);
                    at += 8;
                    for (int v = 0; v < visuals; v++, at += 24)
                        if (wanted && setup.U32(at) == visual)
                            Pixels = (pixels[depth].Bits, pixels[depth].Alignment, setup.U32(at + 8), setup.U32(at + 12), setup.U32(at + 16));
                }
            }
            return null;
        }

        // ------------------------------------------------------------------ requests

        /// <summary>Send a request that has no reply. A failure of it is not reported.</summary>
        public void Tell(XRequest request)
        {
            _socket.Send(request.ToArray());
            _sequence++;
        }

        public XReply Ask(XRequest request, CancellationToken cancellationToken) => AskAll([request], cancellationToken)[0];

        /// <summary>Send all <paramref name="requests"/>, each of which has a reply, and return the replies in the same order.</summary>
        public XReply[] AskAll(IReadOnlyList<XRequest> requests, CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var replies = new XReply[requests.Count];
            using (var batch = new MemoryStream())
            {
                foreach (XRequest request in requests)
                    batch.Write(request.ToArray());
                _socket.Send(batch.GetBuffer().AsSpan(0, (int)batch.Length));
            }
            long first = _sequence + 1;
            _sequence += requests.Count;
            var clock = Stopwatch.StartNew();
            for (int answered = 0; answered < requests.Count;)
            {
                byte[] packet = Receive(clock, Limit, cancellationToken);
                if (packet[0] > 1)
                    continue;  // an event
                // Sequence numbers are sent as their low 16 bits.
                int index = (ushort)(BinaryPrimitives.ReadUInt16LittleEndian(packet.AsSpan(2)) - (ushort)first);
                if (index >= requests.Count)
                    continue;  // the failure of an earlier request, or the late reply to one that was given up
                replies[index] = new XReply(packet[0] == 1 ? packet : null);
                answered++;
            }
            return replies;
        }

        private byte[] Receive(Stopwatch clock, TimeSpan limit, CancellationToken cancellationToken)
        {
            ReadOnlySpan<byte> head = _socket.Peek(32, clock, limit, cancellationToken);
            int length = 32 + ((head[0] & 0x7F) is 1 or 35 ? BinaryPrimitives.ReadInt32LittleEndian(head[4..]) * 4 : 0);
            return _socket.Take(length, clock, limit + Limit, cancellationToken);
        }

        /// <summary>
        /// Wait until the program of <paramref name="window"/> has taken all input sent to it before: it answers a
        /// window manager's ping in its turn. False when it has not after <paramref name="limit"/>.
        /// </summary>
        public bool Ping(uint window, TimeSpan limit, CancellationToken cancellationToken)
        {
            // The answer goes to the root window; GTK and Qt send it to listeners for different things.
            const uint EventMask = 0x800, StructureAndSubstructureNotify = 1 << 17 | 1 << 19;
            uint protocols = Atom("WM_PROTOCOLS", cancellationToken), ping = Atom("_NET_WM_PING", cancellationToken), number = ++_pings;
            // Only a program that says it answers pings gets one: others (xterm) take any such message for the order to close.
            if (!Numbers(Ask(Property(window, protocols), cancellationToken)).Contains(ping))
            {
                cancellationToken.WaitHandle.WaitOne(50);
                return true;
            }
            Tell(new XRequest(2).U32(Root, EventMask, StructureAndSubstructureNotify));
            try
            {
                SendMessage(window, 0, window, protocols, ping, number, window);
                var clock = Stopwatch.StartNew();
                while (true)
                {
                    var message = new XReply(Receive(clock, limit, cancellationToken));
                    if ((message.U8(0) & 0x7F) == 33 && message.U32(8) == protocols && message.U32(12) == ping && message.U32(16) == number)
                        return true;
                }
            }
            catch (TimeoutException)
            {
                return false;
            }
            finally
            {
                Tell(new XRequest(2).U32(Root, EventMask, 0));
            }
        }

        /// <summary>
        /// Wait until the window manager has done what came before, such as registering its shortcuts anew after a change
        /// of the keyboard: it tells the width of its frames in its turn. After <paramref name="limit"/> it is waited for no longer.
        /// </summary>
        public void AwaitManager(TimeSpan limit, CancellationToken cancellationToken)
        {
            const uint SubstructureRedirectAndNotify = 1 << 20 | 1 << 19;
            uint request = Atom("_NET_REQUEST_FRAME_EXTENTS", cancellationToken), width = Atom("_NET_FRAME_EXTENTS", cancellationToken);
            if (!Numbers(Ask(Property(Root, Atom("_NET_SUPPORTED", cancellationToken)), cancellationToken)).Contains(request))
                return;
            uint window = Unseen();
            Tell(new XRequest(19).U32(window, width));
            SendMessage(Root, SubstructureRedirectAndNotify, window, request);
            for (var clock = Stopwatch.StartNew(); clock.Elapsed < limit && Numbers(Ask(Property(window, width), cancellationToken)).Length == 0;)
                cancellationToken.WaitHandle.WaitOne(10);
        }

        // A window of this connection's own that is never shown.
        private uint Unseen()
        {
            if (_unseen == 0)
                Tell(new XRequest(1).U32(_unseen = _resources | 1, Root).U16(0, 0, 1, 1, 0, 1).U32(0, 0));
            return _unseen;
        }

        /// <summary>
        /// The window with the keyboard focus, and whether a program has taken the keyboard for itself (a grab): then all
        /// keys go there, whatever has the focus.
        /// </summary>
        public (uint Focus, bool Taken) Keyboard(CancellationToken cancellationToken)
        {
            // Asked by trying to take it for a window that cannot have it: the server looks for another program's grab first.
            const byte AlreadyGrabbed = 1, Asynchronous = 1;
            XReply[] answers = AskAll([new XRequest(43), new XRequest(31).U32(Unseen(), 0).U8(Asynchronous, Asynchronous, 0, 0)], cancellationToken);
            return (answers[0].U32(8), answers[1].Ok && answers[1].U8(1) == AlreadyGrabbed);
        }

        /// <summary>The windows on the screen that no window manager controls (menus, launchers, what locks the screen), the one on top first.</summary>
        public uint[] Unmanaged(CancellationToken cancellationToken)
        {
            const byte InputOutput = 1, Viewable = 2;
            XReply tree = Ask(new XRequest(15).U32(Root), cancellationToken);
            uint[] windows = Enumerable.Range(0, tree.U16(16)).Select(i => tree.U32(32 + 4 * i)).ToArray();
            XReply[] about = AskAll(windows.Select(window => new XRequest(3).U32(window)).ToArray(), cancellationToken);
            return windows.Where((_, i) => about[i].Ok && about[i].U16(12) == InputOutput && about[i].U8(26) == Viewable && about[i].U8(27) == 1).Reverse().ToArray();
        }

        /// <summary>Do something while the server does nothing for any other program: what it was asked is still true when it acts on it.</summary>
        public void Alone(Action action)
        {
            Tell(new XRequest(36));
            try
            {
                action();
            }
            finally
            {
                Tell(new XRequest(37));
            }
        }

        /// <summary>Wait until the server has done everything asked so far.</summary>
        public void Sync(CancellationToken cancellationToken) => Ask(new XRequest(43), cancellationToken);

        public uint Atom(string name, CancellationToken cancellationToken)
        {
            if (_atoms.TryGetValue(name, out uint atom))
                return atom;
            byte[] text = Encoding.ASCII.GetBytes(name);
            return _atoms[name] = Ask(new XRequest(16).U16(text.Length, 0).U8(text), cancellationToken).U32(8);
        }

        public XRequest Property(uint window, uint atom) => new XRequest(20).U32(window, atom, 0, 0, 64 * 1024);

        /// <summary>The 32-bit values of a property's reply; none when the window does not have it.</summary>
        public static uint[] Numbers(XReply property) => property.Ok && property.U8(1) == 32
            ? Enumerable.Range(0, (int)property.U32(16)).Select(i => property.U32(32 + 4 * i)).ToArray()
            : [];

        public static string? Text(XReply property) => property.Ok && property.U8(1) == 8 && property.U32(16) > 0
            ? Encoding.UTF8.GetString(property.Data!, 32, (int)property.U32(16))
            : null;

        /// <summary>The first byte of the extension's requests; null when the server does not have it.</summary>
        public byte? Extension(string name, CancellationToken cancellationToken)
        {
            byte[] text = Encoding.ASCII.GetBytes(name);
            XReply reply = Ask(new XRequest(98).U16(text.Length, 0).U8(text), cancellationToken);
            return reply.Ok && reply.U8(8) == 1 ? reply.U8(9) : null;
        }

        /// <summary>Send a client message about <paramref name="window"/> to <paramref name="destination"/>.</summary>
        public void SendMessage(uint destination, uint eventMask, uint window, uint type, params uint[] data) =>
            Tell(new XRequest(25).U32(destination, eventMask).U8(33, 32).U16(0).U32(window, type)
                .U32(Enumerable.Range(0, 5).Select(i => i < data.Length ? data[i] : 0).ToArray()));

        public void Dispose() => _socket.Dispose();
    }
}
