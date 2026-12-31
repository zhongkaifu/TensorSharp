// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Threading.Tasks;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;

namespace TensorSharp.Server.Hosting;

/// <summary>
/// Tells browsers to show nothing of this host inside another page. There, a click meant for that page could change the
/// host's settings: a user's, or one of the model that operates the browser through the <c>computer</c> server.
/// </summary>
public static class FrameRefusal
{
    public static IApplicationBuilder UseFrameRefusal(this IApplicationBuilder app) => app.Use(next => context =>
    {
        // Set last: an error response begins with no headers.
        context.Response.OnStarting(static response =>
        {
            IHeaderDictionary headers = ((HttpResponse)response).Headers;
            headers.ContentSecurityPolicy = "frame-ancestors 'none'";
            headers.XFrameOptions = "DENY";
            return Task.CompletedTask;
        }, context.Response);
        return next(context);
    });
}
