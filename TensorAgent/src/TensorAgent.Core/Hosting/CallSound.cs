// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Net.WebSockets;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Threading.Channels;

namespace TensorAgent.Core.Hosting;

/// <summary>
/// The device's microphone and loudspeaker, for a page that its web view gives none: WebKit has no media capture in a Mac Catalyst app. Both are one
/// program's, so that the system can take what the loudspeaker plays out of what the microphone hears.
/// </summary>
public interface ICallDevice
{
    /// <summary>Why the microphone cannot be used, for the user to read, or null. The system may ask them first.</summary>
    Task<string?> RefusedAsync();

    /// <summary>Begins to listen.</summary>
    /// <param name="call">What the loudspeaker plays is taken out of the sound, and noise with it. Not for a recording of a voice, which that changes.</param>
    /// <param name="heard">Called with what is heard, as it comes: mono, <see cref="CallSound.Rate"/>.</param>
    /// <param name="lost">Called when the device is gone for good, with the reason.</param>
    ICallLine Open(bool call, Action<short[]> heard, Action<string> lost);
}

/// <summary>An open microphone, and the loudspeaker beside it.</summary>
public interface ICallLine : IDisposable
{
    /// <summary>Plays samples (mono, <see cref="CallSound.Rate"/>) after those before them.</summary>
    /// <param name="played">Called once they have been heard; also for what <see cref="Stop"/> has dropped, if that is simpler.</param>
    void Play(short[] samples, Action played);

    /// <summary>Falls silent at once: what waits is not played.</summary>
    void Stop();
}

/// <summary>
/// What a page and the device say to each other over a WebSocket (<c>/api/agent/sound</c>; the page's half is <c>ownLine()</c> in voice.js). Sound is
/// binary, PCM16 at <see cref="Rate"/>, both ways. The app says <c>{ listens }</c> once it does, <c>{ played }</c>, how many of the samples it was sent were
/// heard, and <c>{ error }</c>, after which it is over. On <c>{ clear: n }</c> it falls silent, answers <c>{ cleared: n, played }</c> and counts from nothing again.
/// </summary>
public static class CallSound
{
    public const int Rate = 24000;

    /// <summary>What was heard is known to so many samples (40 ms).</summary>
    private const int PieceSamples = Rate / 25;

    /// <summary>The longest message of a page: 20 s of sound.</summary>
    private const int MostBytes = 20 * Rate * sizeof(short);

    /// <summary>What was heard waits for a page that does not read; more than 30 s of it is dropped.</summary>
    private const int MostWaiting = 1500;

    /// <summary>Until either end closes <paramref name="socket"/>.</summary>
    /// <param name="call"><see cref="ICallDevice.Open"/>.</param>
    public static async Task TalkAsync(WebSocket socket, ICallDevice device, bool call, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(socket);
        ArgumentNullException.ThrowIfNull(device);
        var post = Channel.CreateUnbounded<(byte[] Bytes, WebSocketMessageType Type)>();
        using var over = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task writing = WriteAsync();
        try
        {
            if (await device.RefusedAsync().ConfigureAwait(false) is { } refusal)
                Tell(new { error = refusal });
            else
            {
                using ICallLine line = device.Open(call, Heard, reason => { Tell(new { error = reason }); post.Writer.TryComplete(); });
                Tell(new { listens = true });
                await ReadAsync(line).ConfigureAwait(false);
            }
        }
        catch (Exception ex) when (ex is InvalidOperationException or JsonException)
        {
            Tell(new { error = ex.Message });
        }
        catch (Exception ex) when (ex is OperationCanceledException or WebSocketException)
        {
            // The page is gone, or the app is closing.
        }
        finally
        {
            post.Writer.TryComplete();
            await writing.ConfigureAwait(false);
        }

        void Heard(short[] samples)
        {
            if (post.Reader.Count < MostWaiting) post.Writer.TryWrite((MemoryMarshal.AsBytes<short>(samples).ToArray(), WebSocketMessageType.Binary));
        }

        void Tell(object message) => post.Writer.TryWrite((JsonSerializer.SerializeToUtf8Bytes(message), WebSocketMessageType.Text));

        async Task WriteAsync()
        {
            try
            {
                await foreach ((byte[] bytes, WebSocketMessageType type) in post.Reader.ReadAllAsync(over.Token).ConfigureAwait(false))
                    await socket.SendAsync(bytes, type, endOfMessage: true, over.Token).ConfigureAwait(false);
                if (socket.State is WebSocketState.Open or WebSocketState.CloseReceived)
                    await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, over.Token).ConfigureAwait(false);
                // The page closes its half once it has read why.
                over.CancelAfter(TimeSpan.FromSeconds(1));
            }
            catch (Exception ex) when (ex is OperationCanceledException or WebSocketException or ObjectDisposedException)
            {
                over.Cancel();
            }
        }

        async Task ReadAsync(ICallLine line)
        {
            var gate = new object();
            long played = 0;
            int clears = 0;
            var buffer = new byte[16 * 1024];
            using var message = new MemoryStream();
            while (true)
            {
                ValueWebSocketReceiveResult got = await socket.ReceiveAsync(buffer.AsMemory(), over.Token).ConfigureAwait(false);
                if (got.MessageType == WebSocketMessageType.Close) return;
                message.Write(buffer, 0, got.Count);
                if (message.Length > MostBytes) throw new InvalidOperationException("The page has sent too much at once.");
                if (!got.EndOfMessage) continue;
                if (got.MessageType == WebSocketMessageType.Binary) Play(MemoryMarshal.Cast<byte, short>(message.GetBuffer().AsSpan(0, (int)message.Length)));
                else Clear(message.GetBuffer().AsMemory(0, (int)message.Length));
                message.SetLength(0);
            }

            void Play(ReadOnlySpan<short> samples)
            {
                int mine = clears;
                for (int at = 0; at < samples.Length; at += PieceSamples)
                {
                    short[] piece = samples.Slice(at, Math.Min(PieceSamples, samples.Length - at)).ToArray();
                    line.Play(piece, () =>
                    {
                        lock (gate)
                        {
                            if (mine != clears) return;
                            played += piece.Length;
                            Tell(new { played });
                        }
                    });
                }
            }

            void Clear(ReadOnlyMemory<byte> text)
            {
                using JsonDocument told = JsonDocument.Parse(text);
                if (!told.RootElement.TryGetProperty("clear", out JsonElement number)) return;
                long heard;
                lock (gate)
                {
                    clears++;
                    heard = played;
                    played = 0;
                }
                line.Stop();
                Tell(new { cleared = number.GetInt32(), played = heard });
            }
        }
    }
}
