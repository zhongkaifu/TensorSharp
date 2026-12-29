// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Buffers;
using System.Diagnostics;
using System.Diagnostics.CodeAnalysis;
using System.IO;
using System.Net.WebSockets;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Realtime;

namespace TensorSharp.Server.ProtocolAdapters;

/// <summary>
/// <c>GET /v1/realtime?model=...</c>: a live spoken conversation with the loaded model over a WebSocket, in OpenAI's Realtime
/// protocol (<see cref="OpenAIRealtimeProtocol"/>), so that its clients work with it: OpenAI's SDKs, and
/// Microsoft.Extensions.AI's <c>IRealtimeClient</c> over them.
/// </summary>
public sealed class OpenAIRealtimeAdapter
{
    /// <summary>OpenAI takes 15 MiB of audio in a message, which is a third more in base64.</summary>
    private const int LongestMessage = 24 << 20;

    /// <summary>A client that does not take a message for this long is gone.</summary>
    private static readonly TimeSpan s_patience = TimeSpan.FromSeconds(60);

    private const string Subprotocol = "realtime";

    private readonly ModelService _svc;
    private readonly ServerHostingOptions _options;
    private readonly ILogger _logger;
    private readonly CancellationToken _serverStops;

    /// <param name="lifetime">The server's: its conversations end when it stops, which would else wait for them.</param>
    public OpenAIRealtimeAdapter(ModelService svc, ServerHostingOptions options, ILoggerFactory loggerFactory, IHostApplicationLifetime? lifetime = null)
    {
        _svc = svc;
        _options = options;
        _logger = loggerFactory.CreateLogger("TensorSharp.Server.Realtime");
        _serverStops = lifetime?.ApplicationStopping ?? CancellationToken.None;
    }

    public async Task RealtimeAsync(HttpContext ctx)
    {
        if (!TryAccept(ctx, out int status, out string? code, out string? refusal))
        {
            _logger.LogWarning(LogEventIds.HttpRequestRejected, "/v1/realtime rejected: {Error}", refusal);
            ctx.Response.StatusCode = status;
            await ctx.Response.WriteAsJsonAsync(new { error = new { message = refusal, type = "invalid_request_error", code } }).ConfigureAwait(false);
            return;
        }

        var model = new HostedRealtimeModel(_svc, _options, _logger);
        var protocol = new OpenAIRealtimeProtocol(model, name => HostedModelGuard.MatchesHostedFileRequest(name, _svc.LoadedModelPath, allowBareModelId: true),
            _options.SamplingDefaultsFor(_svc.Model), _logger);
        bool transcribes = ctx.Request.Query["intent"] == "transcription" && model.Transcribes;
        using WebSocket socket = await ctx.WebSockets.AcceptWebSocketAsync(ctx.WebSockets.WebSocketRequestedProtocols.Contains(Subprotocol) ? Subprotocol : null).ConfigureAwait(false);
        await TalkAsync(socket, new RealtimeSession(model, protocol.Defaults(transcribes), _logger), protocol, ctx.RequestAborted).ConfigureAwait(false);
    }

    private bool TryAccept(HttpContext ctx, out int status, out string? code, [NotNullWhen(false)] out string? refusal)
    {
        (status, code, refusal) = (400, null, null);
        if (!ctx.WebSockets.IsWebSocketRequest)
            refusal = "/v1/realtime is a WebSocket: connect to it with ws:// or wss://.";
        else if (!IsFromHere(ctx.Request))
            (status, code, refusal) = (403, "origin_not_allowed", $"A page of {ctx.Request.Headers.Origin} may not talk to this server.");
        else if (_options.EmbeddingsEnabled)
            (code, refusal) = ("model_not_supported", "This server hosts an embedding model. Use /v1/embeddings or /api/embed.");
        // The protocol before its general availability had other names for almost everything.
        else if (ctx.Request.Headers["OpenAI-Beta"].ToString().Contains("realtime", StringComparison.OrdinalIgnoreCase))
            (code, refusal) = ("beta_api_shape_disabled", "The Realtime protocol's beta is not supported: use its general availability (no 'OpenAI-Beta: realtime=v1' header).");
        else if (!HostedModelGuard.TryEnsureHostedModelLoaded(_svc, ctx.Request.Query["model"].ToString() is { Length: > 0 } named ? named : Path.GetFileName(_options.StartupModelPath),
            _options.StartupModelPath, _options.StartupMmProjPath, _options.DefaultBackend, out string loadError))
            (status, code, refusal) = (404, "model_not_found", loadError);
        else if (!_svc.IsAudioEncoderLoaded)
            (code, refusal) = ("model_not_supported", TensorSharp.Models.Architecture.AudioInputSupport.UnsupportedReasonFor(_svc.Model)
                ?? $"{_svc.LoadedModelName} does not hear: a live conversation needs a model with its audio encoder loaded (Sophon-Realtime with its ear, LFM3-Omni or Gemma 4 with its mmproj).");
        return refusal == null;
    }

    /// <summary>A page may talk to the server it came from, and one on the server's own machine to it. A browser would let any other
    /// page open the WebSocket too: only the origin tells.</summary>
    private static bool IsFromHere(HttpRequest request)
    {
        string origin = request.Headers.Origin.ToString();
        if (origin.Length == 0) return true;
        return Uri.TryCreate(origin, UriKind.Absolute, out Uri? from) && (from.IsLoopback || string.Equals(from.Authority, request.Host.Value, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>Carry a session's two directions over <paramref name="socket"/> until either end closes it. The session is
    /// disposed.</summary>
    internal async Task TalkAsync(WebSocket socket, RealtimeSession session, OpenAIRealtimeProtocol protocol, CancellationToken cancellationToken)
    {
        var clock = Stopwatch.StartNew();
        _logger.LogInformation(LogEventIds.SessionCreated, "realtime session {SessionId} began with {Model}", session.Id, _svc?.LoadedModelName);
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        using CancellationTokenRegistration goodbye = _serverStops.Register(session.Leave);
        Task sending = SendAsync(socket, session, protocol, stop);
        string end = "the client left";
        try
        {
            end = await ReceiveAsync(socket, session, protocol, stop.Token).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is WebSocketException or OperationCanceledException or IOException)
        {
            if (!cancellationToken.IsCancellationRequested && sending.IsCompletedSuccessfully) end = "the session ended";
        }
        finally
        {
            await session.DisposeAsync().ConfigureAwait(false);
        }
        try
        {
            await sending.ConfigureAwait(false);
            if (socket.State is WebSocketState.Open or WebSocketState.CloseReceived)
            {
                using var patience = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, patience.Token).ConfigureAwait(false);
            }
        }
        catch (Exception ex) when (ex is WebSocketException or OperationCanceledException or IOException)
        {
            socket.Abort();
        }
        _logger.LogInformation(LogEventIds.SessionDisposed, "realtime session {SessionId} ended after {Seconds:F0} s: {End}", session.Id, clock.Elapsed.TotalSeconds, end);
    }

    private static async Task<string> ReceiveAsync(WebSocket socket, RealtimeSession session, OpenAIRealtimeProtocol protocol, CancellationToken cancellationToken)
    {
        var message = new ArrayBufferWriter<byte>(16 << 10);
        while (true)
        {
            ValueWebSocketReceiveResult part = await socket.ReceiveAsync(message.GetMemory(16 << 10), cancellationToken).ConfigureAwait(false);
            if (part.MessageType == WebSocketMessageType.Close) return "the client closed it";
            message.Advance(part.Count);
            if (message.WrittenCount > LongestMessage)
            {
                await socket.CloseOutputAsync(WebSocketCloseStatus.MessageTooBig, $"A message has at most {LongestMessage >> 20} MiB.", cancellationToken).ConfigureAwait(false);
                return "the client sent too long a message";
            }
            if (!part.EndOfMessage) continue;
            if (part.MessageType == WebSocketMessageType.Text) protocol.Take(session, message.WrittenMemory);
            else session.Refuse(new RealtimeRequestException("invalid_message", null, "Messages are JSON, in text frames."));
            await session.CaughtUpAsync().WaitAsync(cancellationToken).ConfigureAwait(false);
            if (message.Capacity > 1 << 20) message = new ArrayBufferWriter<byte>(16 << 10);
            else message.ResetWrittenCount();
        }
    }

    private static async Task SendAsync(WebSocket socket, RealtimeSession session, OpenAIRealtimeProtocol protocol, CancellationTokenSource stop)
    {
        try
        {
            using var patience = CancellationTokenSource.CreateLinkedTokenSource(stop.Token);
            await foreach (RealtimeEvent told in session.Events.ReadAllAsync(stop.Token).ConfigureAwait(false))
                foreach (byte[] message in protocol.Messages(told))
                {
                    patience.CancelAfter(s_patience);
                    await socket.SendAsync(message, WebSocketMessageType.Text, endOfMessage: true, patience.Token).ConfigureAwait(false);
                    patience.CancelAfter(Timeout.InfiniteTimeSpan);
                }
            // The session ended by itself (its model is gone), or because the client left.
            if (socket.State == WebSocketState.Open) await socket.CloseOutputAsync(WebSocketCloseStatus.EndpointUnavailable, "The session has ended.", stop.Token).ConfigureAwait(false);
            stop.CancelAfter(TimeSpan.FromSeconds(5));
        }
        catch
        {
            stop.Cancel();
            throw;
        }
    }
}
