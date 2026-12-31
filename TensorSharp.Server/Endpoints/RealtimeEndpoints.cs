// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Realtime;

namespace TensorSharp.Server.Endpoints;

/// <summary>OpenAI's Realtime route: a live spoken conversation with a model that hears.</summary>
public static class RealtimeEndpoints
{
    /// <summary>What <see cref="MapRealtimeEndpoints"/>' route needs of the pipeline, before it: WebSockets, whose other end is
    /// asked now and then whether it is still there.</summary>
    public static IApplicationBuilder UseRealtimeWebSockets(this IApplicationBuilder app)
        => app.UseWebSockets(new WebSocketOptions { KeepAliveInterval = TimeSpan.FromSeconds(30), KeepAliveTimeout = TimeSpan.FromSeconds(60) });

    /// <summary>Maps the route, and deletes what conversations left that a killed host did not end.</summary>
    public static IEndpointRouteBuilder MapRealtimeEndpoints(this IEndpointRouteBuilder endpoints)
    {
        RealtimeSession.SweepOrphans(endpoints.ServiceProvider.GetRequiredService<ILoggerFactory>().CreateLogger("TensorSharp.Server.Realtime"));
        // Any method: a WebSocket is a GET over HTTP/1.1 and a CONNECT over HTTP/2, and the rest is told what this is.
        endpoints.Map("/v1/realtime", (HttpContext ctx, OpenAIRealtimeAdapter adapter) => adapter.RealtimeAsync(ctx))
            .DisableRequestTimeout();
        return endpoints;
    }
}
