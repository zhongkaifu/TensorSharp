// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.IO;
using System.Net.WebSockets;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Realtime;

namespace TensorSharp.Server.ProtocolAdapters;

/// <summary><c>GET /v1/realtime?model=...</c>: a live spoken conversation with the loaded model (<see cref="RealtimeWebSocket"/>).</summary>
public sealed class OpenAIRealtimeAdapter
{
    private readonly RealtimeWebSocket _conversations;

    /// <param name="lifetime">The server's: its conversations end when it stops.</param>
    public OpenAIRealtimeAdapter(ModelService svc, ServerHostingOptions options, ILoggerFactory loggerFactory, IHostApplicationLifetime? lifetime = null)
        => _conversations = new RealtimeWebSocket(svc, options, loggerFactory.CreateLogger("TensorSharp.Server.Realtime"),
            name => HostedModelGuard.TryEnsureHostedModelLoaded(svc, name.Length > 0 ? name : Path.GetFileName(options.StartupModelPath), options.StartupModelPath,
                options.StartupMmProjPath, options.DefaultBackend, out string error) ? null : error,
            lifetime?.ApplicationStopping ?? default);

    public async Task RealtimeAsync(HttpContext ctx)
    {
        HttpRequest request = ctx.Request;
        if (_conversations.Refuse(new RealtimeRequest(ctx.WebSockets.IsWebSocketRequest, request.Headers.Origin.ToString(), request.Host.Value ?? "",
            request.Headers["OpenAI-Beta"].ToString(), request.Query["model"].ToString())) is { } refusal)
        {
            ctx.Response.StatusCode = refusal.Status;
            await ctx.Response.WriteAsJsonAsync(refusal.Body).ConfigureAwait(false);
            return;
        }
        string? subprotocol = ctx.WebSockets.WebSocketRequestedProtocols.Contains(RealtimeWebSocket.Subprotocol) ? RealtimeWebSocket.Subprotocol : null;
        using WebSocket socket = await ctx.WebSockets.AcceptWebSocketAsync(subprotocol).ConfigureAwait(false);
        await _conversations.TalkAsync(socket, request.Query["intent"].ToString(), ctx.RequestAborted).ConfigureAwait(false);
    }
}
