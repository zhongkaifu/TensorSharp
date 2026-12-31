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
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Threading;

namespace TensorSharp.AgentHost.Computer.Linux
{
    /// <summary>
    /// A stream socket that is read in whole pieces, each with a time limit and a cancellation. A piece that has
    /// not come in time stays in the buffer, so the stream can still be read afterwards.
    /// </summary>
    internal sealed class WireSocket : IDisposable
    {
        private readonly Socket _socket;
        private byte[] _buffer = new byte[64 * 1024];
        private int _start, _end;

        private WireSocket(Socket socket) => _socket = socket;

        /// <param name="path">A socket's path, or its abstract name with a leading zero character.</param>
        public static WireSocket Unix(string path)
        {
            var socket = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
            try
            {
                socket.Connect(new UnixDomainSocketEndPoint(path));
                return new WireSocket(socket);
            }
            catch
            {
                socket.Dispose();
                throw;
            }
        }

        public static WireSocket Tcp(string host, int port)
        {
            var socket = new Socket(SocketType.Stream, ProtocolType.Tcp) { NoDelay = true };
            try
            {
                socket.Connect(host, port);
                return new WireSocket(socket);
            }
            catch
            {
                socket.Dispose();
                throw;
            }
        }

        public void Send(ReadOnlySpan<byte> data)
        {
            while (data.Length > 0)
                data = data[_socket.Send(data)..];
        }

        /// <summary>Whether something can be read at once.</summary>
        public bool HasData => _end > _start || _socket.Available > 0;

        /// <summary>Wait until <paramref name="count"/> bytes are here, without taking them.</summary>
        /// <exception cref="TimeoutException">They did not come in time.</exception>
        /// <exception cref="IOException">The other side closed the connection.</exception>
        public ReadOnlySpan<byte> Peek(int count, Stopwatch clock, TimeSpan limit, CancellationToken cancellationToken)
        {
            while (_end - _start < count)
            {
                if (_buffer.Length - _start < count || _end == _buffer.Length)
                {
                    byte[] target = _buffer.Length < count ? new byte[Math.Max(count, _buffer.Length * 2)] : _buffer;
                    Buffer.BlockCopy(_buffer, _start, target, 0, _end - _start);
                    (_buffer, _end, _start) = (target, _end - _start, 0);
                }
                // Looked at in short steps, so that a cancellation is noticed at once.
                while (!_socket.Poll(20_000, SelectMode.SelectRead))
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (clock.Elapsed > limit)
                        throw new TimeoutException();
                }
                int read = _socket.Receive(_buffer, _end, _buffer.Length - _end, SocketFlags.None);
                if (read == 0)
                    throw new IOException("the connection was closed");
                _end += read;
            }
            return _buffer.AsSpan(_start, count);
        }

        public void Skip(int count) => _start += count;

        public byte[] Take(int count, Stopwatch clock, TimeSpan limit, CancellationToken cancellationToken)
        {
            byte[] piece = Peek(count, clock, limit, cancellationToken).ToArray();
            Skip(count);
            return piece;
        }

        public void Dispose() => _socket.Dispose();
    }
}
