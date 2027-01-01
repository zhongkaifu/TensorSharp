// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using TensorSharp.Server.ProtocolAdapters;

namespace TensorSharp.Server.Endpoints;

/// <summary>
/// Routes for the bundled Web UI: queue status, model state + reload, and
/// the SSE chat stream. Kept as pure routing - all behaviour lives in
/// <see cref="WebUiAdapter"/>.
/// </summary>
public static class WebUiEndpoints
{
    public static IEndpointRouteBuilder MapWebUiEndpoints(this IEndpointRouteBuilder endpoints)
    {
        // The Web UI polls this on a tight loop, so it is left out of ASP.NET Core's
        // http.server.request.duration metric as it is out of traces.
        endpoints.MapGet("/api/queue/status", (WebUiAdapter adapter) => adapter.GetQueueStatus())
            .DisableHttpMetrics();
        endpoints.MapGet("/api/models", (HttpContext ctx) => ctx.RequestServices.GetService<EmbeddingAdapter>()?.GetWebModels()
            ?? ctx.RequestServices.GetRequiredService<WebUiAdapter>().GetModels());
        endpoints.MapPost("/api/models/load",
            (HttpContext ctx, HttpRequest req, WebUiAdapter adapter) => adapter.LoadModelAsync(ctx, req));
        endpoints.MapPost("/api/voices",
            (HttpRequest req, WebUiAdapter adapter) => adapter.AddVoiceAsync(req));
        endpoints.MapDelete("/api/voices/{name}",
            (HttpRequest req, string name, WebUiAdapter adapter) => adapter.RemoveVoice(req, name));
        endpoints.MapPost("/api/chat/add",
            (HttpRequest req, WebUiAdapter adapter) => adapter.AddToTurnAsync(req));
        endpoints.MapPost("/api/voice/call",
            (HttpRequest req, WebUiAdapter adapter) => adapter.DescribeCallAsync(req));
        endpoints.MapPost("/api/chat",
            (HttpContext ctx, WebUiAdapter adapter) => adapter.ChatStreamAsync(ctx));
        return endpoints;
    }
}
