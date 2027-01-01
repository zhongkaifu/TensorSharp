// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#nullable enable
using System;
using System.Buffers;
using System.Diagnostics;
using System.IO;
using System.Net.WebSockets;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Models.Architecture;
using TensorSharp.Server.Hosting;

namespace TensorSharp.Server.Realtime
{
    /// <summary>What a client asks for with its request for a WebSocket.</summary>
    /// <param name="Origin">The page's, or empty: a client that is no browser.</param>
    /// <param name="Host">The authority the request was sent to.</param>
    /// <param name="Beta">The <c>OpenAI-Beta</c> header.</param>
    /// <param name="Model">The model it names, or empty.</param>
    internal readonly record struct RealtimeRequest(bool IsWebSocket, string Origin, string Host, string Beta, string Model);

    /// <summary>Why a conversation is refused, as OpenAI's API says it.</summary>
    internal sealed record RealtimeRefusal(int Status, string? Code, string Message)
    {
        /// <summary>The body of the answer.</summary>
        public object Body => new { error = new { message = Message, type = "invalid_request_error", code = Code } };
    }

    /// <summary>
    /// A live spoken conversation with the loaded model over a WebSocket, in OpenAI's Realtime protocol (<see cref="OpenAIRealtimeProtocol"/>),
    /// so that its clients work with it: OpenAI's SDKs, Microsoft.Extensions.AI's <c>IRealtimeClient</c> over them, and the hosts' own pages.
    /// The host accepts the socket.
    /// </summary>
    internal sealed class RealtimeWebSocket
    {
        public const string Subprotocol = "realtime";

        /// <summary>OpenAI takes 15 MiB of audio in a message, which is a third more in base64.</summary>
        private const int LongestMessage = 24 << 20;

        /// <summary>A client that does not take a message for this long is gone.</summary>
        private static readonly TimeSpan s_patience = TimeSpan.FromSeconds(60);

        private readonly ModelService _service;
        private readonly ServerHostingOptions _options;
        private readonly ILogger _logger;
        private readonly Func<string, string?> _ready;
        private readonly CancellationToken _hostStops;

        /// <param name="ready">Sees to it that the model a client names (empty: none) is loaded, and returns why it is not, or null.</param>
        /// <param name="hostStops">The host's conversations end when it stops, which would else wait for them.</param>
        public RealtimeWebSocket(ModelService service, ServerHostingOptions options, ILogger logger, Func<string, string?> ready, CancellationToken hostStops = default)
        {
            _service = service;
            _options = options ?? throw new ArgumentNullException(nameof(options));
            _logger = logger ?? throw new ArgumentNullException(nameof(logger));
            _ready = ready ?? throw new ArgumentNullException(nameof(ready));
            _hostStops = hostStops;
        }

        /// <summary>Why the request is refused, or null.</summary>
        public RealtimeRefusal? Refuse(in RealtimeRequest request)
        {
            RealtimeRefusal? refusal = null;
            if (!request.IsWebSocket)
                refusal = new(400, null, "/v1/realtime is a WebSocket: connect to it with ws:// or wss://.");
            else if (!IsFromHere(request))
                refusal = new(403, "origin_not_allowed", $"A page of {request.Origin} may not talk to this server.");
            else if (_options.EmbeddingsEnabled)
                refusal = new(400, "model_not_supported", "This server hosts an embedding model. Use /v1/embeddings or /api/embed.");
            // The protocol before its general availability had other names for almost everything.
            else if (request.Beta.Contains("realtime", StringComparison.OrdinalIgnoreCase))
                refusal = new(400, "beta_api_shape_disabled", "The Realtime protocol's beta is not supported: use its general availability (no 'OpenAI-Beta: realtime=v1' header).");
            else if (_ready(request.Model) is { } missing)
                refusal = new(404, "model_not_found", missing);
            else if (!_service.IsAudioEncoderLoaded)
                refusal = new(400, "model_not_supported", AudioInputSupport.UnsupportedReasonFor(_service.Model)
                    ?? $"{_service.LoadedModelName} does not hear: a live conversation needs a model with its audio encoder loaded (Sophon-Realtime with its ear, LFM3-Omni or Gemma 4 with its mmproj).");
            if (refusal != null) _logger.LogWarning(LogEventIds.HttpRequestRejected, "/v1/realtime rejected: {Error}", refusal.Message);
            return refusal;
        }

        /// <summary>A page may talk to the server it came from, and one on the server's own machine to it. A browser would let any other
        /// page open the WebSocket too: only the origin tells.</summary>
        private static bool IsFromHere(in RealtimeRequest request)
            => request.Origin.Length == 0 || Uri.TryCreate(request.Origin, UriKind.Absolute, out Uri? from)
                && (from.IsLoopback || string.Equals(from.Authority, request.Host, StringComparison.OrdinalIgnoreCase));

        /// <summary>Hold a conversation with the loaded model over <paramref name="socket"/> until either end closes it.</summary>
        /// <param name="intent">"transcription" for a session that writes down what the user says.</param>
        public async Task TalkAsync(WebSocket socket, string? intent, CancellationToken cancellationToken)
        {
            var model = new HostedRealtimeModel(_service, _options, _logger);
            OpenAIRealtimeProtocol protocol;
            RealtimeSession session;
            try
            {
                protocol = new OpenAIRealtimeProtocol(model, name => HostedModelGuard.MatchesHostedFileRequest(name, _service.LoadedModelPath, allowBareModelId: true),
                    _options.SamplingDefaultsFor(_service.Model), _logger);
                session = new RealtimeSession(model, protocol.Defaults(transcribes: intent == "transcription" && model.Transcribes), _logger);
            }
            catch
            {
                await model.DisposeAsync().ConfigureAwait(false);   // (a session would)
                throw;
            }
            await TalkAsync(socket, session, protocol, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>Carry a session's two directions over <paramref name="socket"/> until either end closes it. The session is
        /// disposed.</summary>
        internal async Task TalkAsync(WebSocket socket, RealtimeSession session, OpenAIRealtimeProtocol protocol, CancellationToken cancellationToken)
        {
            var clock = Stopwatch.StartNew();
            _logger.LogInformation(LogEventIds.SessionCreated, "realtime session {SessionId} began with {Model}", session.Id, _service?.LoadedModelName);
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            using CancellationTokenRegistration goodbye = _hostStops.Register(session.Leave);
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
}
