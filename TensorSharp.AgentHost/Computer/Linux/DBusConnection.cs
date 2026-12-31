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
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;

namespace TensorSharp.AgentHost.Computer.Linux
{
    /// <summary>The arguments of a D-Bus message, in its little-endian wire format with every value on its own boundary.</summary>
    internal sealed class DBusWriter
    {
        private readonly List<byte> _bytes = new();

        public int Length => _bytes.Count;

        public byte[] ToArray() => _bytes.ToArray();

        public DBusWriter Align(int boundary)
        {
            while (_bytes.Count % boundary != 0)
                _bytes.Add(0);
            return this;
        }

        public DBusWriter Byte(byte value)
        {
            _bytes.Add(value);
            return this;
        }

        public DBusWriter UInt32(uint value)
        {
            Align(4);
            Span<byte> number = stackalloc byte[4];
            BinaryPrimitives.WriteUInt32LittleEndian(number, value);
            _bytes.AddRange(number);
            return this;
        }

        public DBusWriter Int32(int value) => UInt32(unchecked((uint)value));

        public DBusWriter Bool(bool value) => UInt32(value ? 1u : 0u);

        /// <summary>A string or an object path.</summary>
        public DBusWriter String(string value)
        {
            byte[] text = Encoding.UTF8.GetBytes(value);
            UInt32((uint)text.Length);
            _bytes.AddRange(text);
            _bytes.Add(0);
            return this;
        }

        public DBusWriter Signature(string value)
        {
            _bytes.Add((byte)value.Length);
            _bytes.AddRange(Encoding.ASCII.GetBytes(value));
            _bytes.Add(0);
            return this;
        }

        internal void SetUInt32(int at, uint value)
        {
            for (int i = 0; i < 4; i++)
                _bytes[at + i] = (byte)(value >> (8 * i));
        }

        internal void Add(byte[] bytes) => _bytes.AddRange(bytes);
    }

    /// <summary>The body of a D-Bus reply, read value by value by a caller that knows its signature.</summary>
    internal struct DBusReader(byte[] body, string signature)
    {
        private int _at;

        public string Signature { get; } = signature;

        public void Align(int boundary) => _at = (_at + boundary - 1) / boundary * boundary;

        public byte Byte() => body[_at++];

        public uint UInt32()
        {
            Align(4);
            uint value = BinaryPrimitives.ReadUInt32LittleEndian(body.AsSpan(_at));
            _at += 4;
            return value;
        }

        public int Int32() => unchecked((int)UInt32());

        public bool Bool() => UInt32() != 0;

        public double Double()
        {
            Align(8);
            double value = BinaryPrimitives.ReadDoubleLittleEndian(body.AsSpan(_at));
            _at += 8;
            return value;
        }

        public string String()
        {
            int length = Int32();
            string value = Encoding.UTF8.GetString(body, _at, length);
            _at += length + 1;
            return value;
        }

        public string SignatureValue()
        {
            int length = body[_at];
            string value = Encoding.ASCII.GetString(body, _at + 1, length);
            _at += length + 2;
            return value;
        }

        /// <summary>The end of an array that starts here, whose elements lie on <paramref name="boundary"/>.</summary>
        public int ArrayEnd(int boundary)
        {
            int length = Int32();
            Align(boundary);
            return _at + length;
        }

        public bool Before(int end) => _at < end;
    }

    /// <summary>The answer to one call: its values, or the error's name.</summary>
    internal readonly record struct DBusReply(byte[]? Body, string Signature, string? Error)
    {
        public bool Ok => Body != null;

        public DBusReader Read() => new(Body!, Signature);

        /// <summary>The string of a reply that is one, or of a variant that holds one; null for anything else.</summary>
        public string? AsString()
        {
            if (Body == null)
                return null;
            DBusReader reader = Read();
            return Signature switch
            {
                "s" or "o" => reader.String(),
                "v" => reader.SignatureValue() is "s" ? reader.String() : null,
                _ => null,
            };
        }

        /// <summary>The number of a reply (or of a variant) that is one.</summary>
        public double? AsNumber()
        {
            if (Body == null)
                return null;
            DBusReader reader = Read();
            string type = Signature == "v" ? reader.SignatureValue() : Signature;
            return type switch { "i" => reader.Int32(), "u" => reader.UInt32(), "b" => reader.Bool() ? 1 : 0, "d" => reader.Double(), _ => null };
        }
    }

    internal readonly record struct DBusCall(string Destination, string Path, string Interface, string Member, string Signature = "",
        Action<DBusWriter>? Arguments = null);

    /// <summary>
    /// A client of a D-Bus bus, for calls only. Many calls go out at once and their answers are collected together:
    /// reading a window's accessibility tree takes some thousand small ones, which one at a time would be slow.
    /// </summary>
    internal sealed class DBusConnection : IDisposable
    {
        private const byte MethodCall = 1, MethodReturn = 2, ErrorReply = 3;
        private const int MaxMessage = 128 * 1024 * 1024;

        // What a bus and the programs on it answer without being flooded.
        private const int MaxPending = 400;

        private readonly WireSocket _socket;
        private uint _serial;

        [DllImport("libc")] private static extern uint geteuid();

        private DBusConnection(WireSocket socket) => _socket = socket;

        /// <summary>Connect to the first of <paramref name="addresses"/> (D-Bus's list, as in <c>unix:path=/run/user/1000/bus</c>) that answers.</summary>
        /// <exception cref="IOException">None does.</exception>
        public static DBusConnection Open(string addresses, CancellationToken cancellationToken)
        {
            Exception? failure = null;
            foreach (string address in addresses.Split(';', StringSplitOptions.RemoveEmptyEntries))
            {
                if (UnixPath(address) is not { } path)
                    continue;
                WireSocket? socket = null;
                try
                {
                    socket = WireSocket.Unix(path);
                    var bus = new DBusConnection(socket);
                    bus.Authenticate(cancellationToken);
                    return bus;
                }
                catch (Exception ex) when (ex is IOException or System.Net.Sockets.SocketException or TimeoutException)
                {
                    socket?.Dispose();
                    failure = ex;
                }
            }
            throw new IOException("no D-Bus bus at " + addresses, failure);
        }

        /// <summary>Connect to the bus of the user's session.</summary>
        /// <exception cref="IOException">There is none.</exception>
        public static DBusConnection Session(CancellationToken cancellationToken) =>
            Open(Environment.GetEnvironmentVariable("DBUS_SESSION_BUS_ADDRESS") is { Length: > 0 } given ? given
                : $"unix:path={Environment.GetEnvironmentVariable("XDG_RUNTIME_DIR")}/bus", cancellationToken);

        /// <summary>The socket a <c>unix:</c> address names (an abstract one with a leading zero character); null for another transport.</summary>
        internal static string? UnixPath(string address)
        {
            if (!address.StartsWith("unix:", StringComparison.Ordinal))
                return null;
            foreach (string pair in address[5..].Split(','))
            {
                int equals = pair.IndexOf('=');
                if (equals < 0)
                    continue;
                string value = Uri.UnescapeDataString(pair[(equals + 1)..]);
                if (pair.StartsWith("path=", StringComparison.Ordinal))
                    return value;
                if (pair.StartsWith("abstract=", StringComparison.Ordinal))
                    return "\0" + value;
            }
            return null;
        }

        private void Authenticate(CancellationToken cancellationToken)
        {
            string user = Convert.ToHexString(Encoding.ASCII.GetBytes(geteuid().ToString(System.Globalization.CultureInfo.InvariantCulture)));
            _socket.Send(Encoding.ASCII.GetBytes("\0AUTH EXTERNAL " + user.ToLowerInvariant() + "\r\n"));
            var clock = Stopwatch.StartNew();
            var line = new StringBuilder();
            while (!line.ToString().EndsWith("\r\n", StringComparison.Ordinal))
                line.Append((char)_socket.Take(1, clock, TimeSpan.FromSeconds(5), cancellationToken)[0]);
            if (!line.ToString().StartsWith("OK ", StringComparison.Ordinal))
                throw new IOException("the bus did not accept this user");
            _socket.Send("BEGIN\r\n"u8);
            Call(new DBusCall("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "Hello"), TimeSpan.FromSeconds(5), cancellationToken);
        }

        public DBusReply Call(DBusCall call, TimeSpan limit, CancellationToken cancellationToken) => CallAll([call], limit, cancellationToken)[0];

        /// <summary>Make all <paramref name="calls"/> and return their answers in the same order.</summary>
        /// <exception cref="TimeoutException">One of them was not answered within <paramref name="limit"/> of the one before.</exception>
        public DBusReply[] CallAll(IReadOnlyList<DBusCall> calls, TimeSpan limit, CancellationToken cancellationToken)
        {
            var replies = new DBusReply[calls.Count];
            for (int from = 0; from < calls.Count; from += MaxPending)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = Math.Min(MaxPending, calls.Count - from);
                uint first = _serial + 1;
                using (var batch = new MemoryStream())
                {
                    for (int i = 0; i < count; i++)
                        batch.Write(Message(calls[from + i], ++_serial));
                    _socket.Send(batch.GetBuffer().AsSpan(0, (int)batch.Length));
                }
                var clock = Stopwatch.StartNew();
                for (int answered = 0; answered < count;)
                {
                    (uint serial, DBusReply reply) = Receive(clock, limit, cancellationToken);
                    uint index = unchecked(serial - first);
                    if (index >= count)
                        continue;  // a signal, or the late answer to a call that was given up
                    replies[from + (int)index] = reply;
                    answered++;
                    clock.Restart();
                }
            }
            return replies;
        }

        internal static byte[] Message(DBusCall call, uint serial)
        {
            var body = new DBusWriter();
            call.Arguments?.Invoke(body);
            var message = new DBusWriter();
            message.Byte((byte)'l').Byte(MethodCall).Byte(0).Byte(1).UInt32((uint)body.Length).UInt32(serial).UInt32(0);
            const int FieldsLength = 12, Fields = 16;
            Field(1, "o", call.Path);
            Field(2, "s", call.Interface);
            Field(3, "s", call.Member);
            Field(6, "s", call.Destination);
            if (call.Signature.Length > 0)
                message.Align(8).Byte(8).Signature("g").Signature(call.Signature);
            message.SetUInt32(FieldsLength, (uint)(message.Length - Fields));
            message.Align(8).Add(body.ToArray());
            return message.ToArray();

            void Field(byte code, string type, string value) => message.Align(8).Byte(code).Signature(type).String(value);
        }

        // The next message: the call it answers (0 for one that answers none) and what it says.
        private (uint Serial, DBusReply Reply) Receive(Stopwatch clock, TimeSpan limit, CancellationToken cancellationToken)
        {
            ReadOnlySpan<byte> head = _socket.Peek(16, clock, limit, cancellationToken);
            if (head[0] != (byte)'l')
                throw new IOException("a D-Bus message in another byte order");
            byte kind = head[1];
            int body = BinaryPrimitives.ReadInt32LittleEndian(head[4..]), fields = BinaryPrimitives.ReadInt32LittleEndian(head[12..]);
            int start = 16 + (fields + 7) / 8 * 8;
            if (body < 0 || fields < 0 || (long)start + body > MaxMessage)
                throw new IOException("a malformed D-Bus message");
            byte[] message = _socket.Take(start + body, clock, limit, cancellationToken);
            if (kind is not (MethodReturn or ErrorReply))
                return (0, default);

            uint serial = 0;
            string signature = "", error = "";
            var reader = new DBusReader(message[..(16 + fields)], "");
            reader.UInt32();
            reader.UInt32();
            reader.UInt32();
            for (int end = reader.ArrayEnd(8); reader.Before(end); reader.Align(8))
            {
                byte code = reader.Byte();
                string type = reader.SignatureValue();
                switch (type)
                {
                    case "u":
                        uint number = reader.UInt32();
                        if (code == 5)
                            serial = number;
                        break;
                    case "g":
                        signature = reader.SignatureValue();
                        break;
                    default:
                        string text = reader.String();
                        if (code == 4)
                            error = text;
                        break;
                }
            }
            return (serial, kind == MethodReturn ? new DBusReply(message[start..], signature, null) : new DBusReply(null, "", error));
        }

        public void Dispose() => _socket.Dispose();
    }
}
