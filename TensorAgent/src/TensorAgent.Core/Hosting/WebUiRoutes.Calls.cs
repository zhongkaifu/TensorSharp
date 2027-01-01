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
using System.Text.Json;
using TensorSharp.Server.Realtime;

namespace TensorAgent.Core.Hosting;

public static partial class WebUiRoutes
{
    /// <summary>
    /// What the page's calls need: <c>POST /api/voice/call</c>, how one is to be held in this chat; <c>GET /v1/realtime</c>, the live
    /// conversation itself over a WebSocket, in the protocol of the server's route of that name; <c>POST /api/chat/add</c>, which says more to
    /// the turn that is running, and puts the <c>message</c> that the chat has for it where it belongs once it is read;
    /// <c>POST /api/agent/transcript</c>, which keeps what is said between two turns or while one runs (the body of <c>/api/chat</c>); and
    /// <c>GET /api/agent/sound</c>, the device's microphone and loudspeaker (<see cref="CallSound"/>), with <c>raw=1</c> as they are.
    /// </summary>
    public static void MapCalls(this LoopbackServer server, AgentAppHost host)
    {
        ArgumentNullException.ThrowIfNull(server);
        ArgumentNullException.ThrowIfNull(host);

        server.MapPost("/api/voice/call", async (request, ct) =>
        {
            JsonElement body = await request.ReadJsonAsync(ct);
            // (With the token: a WebSocket is not sure to be given the page's cookie.)
            return await OkGuarded(() => host.Chat.DescribeCall(body, "/v1/realtime?token=" + server.Token));
        });
        server.MapPost("/api/chat/add", async (request, ct) =>
        {
            JsonElement body = await request.ReadJsonAsync(ct);
            JsonElement told = JsonSerializer.SerializeToElement(await Guarded(() => host.Chat.AddToTurnAsync(body, ct)), SseFraming.JsonOptions);
            if (told.GetProperty("read").ValueKind == JsonValueKind.True && body.TryGetProperty("message", out JsonElement message))
            {
                string session = body.GetProperty("sessionId").GetString()!;
                host.Recorder.Told(session, message, host.Turns.AskedOfKey(host.Recorder.ConversationFor(session)));
            }
            return LoopbackResponse.Json(told);
        });
        server.MapPost("/api/agent/transcript", async (request, ct) =>
        {
            JsonElement body = await request.ReadJsonAsync(ct);
            string? session = body.TryGetProperty("sessionId", out JsonElement id) ? id.GetString() : null;
            bool kept = session is { Length: > 0 } && host.Recorder.Keep(session, body);
            // What another app shared, and was typed on the call, is not offered to the page again.
            if (kept && body.TryGetProperty("shareIds", out JsonElement shares) && shares.ValueKind == JsonValueKind.Array)
                foreach (JsonElement share in shares.EnumerateArray())
                    host.Shares.Acknowledge(share.ToString());
            return LoopbackResponse.Json(new { kept });
        });
        server.MapGet("/api/agent/sound", (request, _) =>
        {
            if (host.CallDevice is not { } device)
                return Task.FromResult<LoopbackResponse?>(LoopbackResponse.NotFound());
            // (Its token is in the page's address alone; another page that had it may still not listen.)
            string origin = request.Raw.Headers["Origin"] ?? string.Empty;
            if (!request.Raw.IsWebSocketRequest || origin.Length > 0 && !string.Equals(origin, "http://" + request.Raw.Headers["Host"], StringComparison.OrdinalIgnoreCase))
                return Task.FromResult<LoopbackResponse?>(LoopbackResponse.Status(request.Raw.IsWebSocketRequest ? 403 : 400));
            bool raw = request.Query("raw") == "1";
            return Task.FromResult<LoopbackResponse?>(LoopbackResponse.Upgrade(null, async (socket, stop) =>
            {
                using var over = CancellationTokenSource.CreateLinkedTokenSource(stop, host.Leaving);
                await CallSound.TalkAsync(socket, device, call: !raw, over.Token);
            }));
        });
        server.MapGet("/v1/realtime", async (request, ct) =>
        {
            RealtimeWebSocket conversations = host.LiveConversations;
            string Header(string name) => request.Raw.Headers[name] ?? string.Empty;
            // Only what will become a conversation waits for the model.
            if (request.Raw.IsWebSocketRequest)
                await host.PrepareForACallAsync(ct);
            if (conversations.Refuse(new RealtimeRequest(request.Raw.IsWebSocketRequest, Header("Origin"), Header("Host"), Header("OpenAI-Beta"),
                request.Query("model") ?? string.Empty)) is { } refusal)
                return LoopbackResponse.Json(refusal.Body, refusal.Status);
            bool named = Header("Sec-WebSocket-Protocol").Split(',', StringSplitOptions.TrimEntries).Contains(RealtimeWebSocket.Subprotocol);
            string? intent = request.Query("intent");
            return LoopbackResponse.Upgrade(named ? RealtimeWebSocket.Subprotocol : null, async (WebSocket socket, CancellationToken stop) =>
            {
                using IDisposable call = host.BeginCall();
                await conversations.TalkAsync(socket, intent, stop);
            });
        });
    }
}
