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
using TensorSharp.Server.ProtocolAdapters;

namespace TensorSharp.Server.Endpoints;

/// <summary>
/// Routes for Anthropic's Messages API. <c>GET /v1/models</c> is shared with the OpenAI
/// surface and answers in Anthropic's shape for Anthropic clients (see
/// <see cref="OpenAIEndpoints"/>).
/// </summary>
public static class AnthropicEndpoints
{
    public static IEndpointRouteBuilder MapAnthropicEndpoints(this IEndpointRouteBuilder endpoints)
    {
        endpoints.MapPost("/v1/messages",
            (HttpContext ctx, AnthropicMessagesAdapter adapter) => adapter.MessagesAsync(ctx));
        endpoints.MapPost("/v1/messages/count_tokens",
            (HttpContext ctx, AnthropicMessagesAdapter adapter) => adapter.CountTokensAsync(ctx));
        return endpoints;
    }
}
