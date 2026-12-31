// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using TensorSharp.Chat.Studio;

namespace TensorSharp.Server.ProtocolAdapters;

/// <summary>What the two ways to change the user's voices have in common: OpenAI's routes (<see cref="AudioAdapter"/>) and the page's
/// (<see cref="WebUiAdapter"/>).</summary>
internal static class VoiceRequests
{
    /// <summary>Why <paramref name="req"/> may not change the voices, or null: a page of another site can have its visitor's browser send it here. The
    /// browser says so itself (a page cannot set <c>Sec-Fetch-Site</c>); behind a proxy this server may know neither the scheme nor the name it is called by.</summary>
    public static string? RefusalOf(HttpRequest req)
        => req.Headers["Sec-Fetch-Site"].ToString() == "same-origin" || StudioHostBoundary.AllowsOrigin(req.Headers.Origin.ToString(), req.Host.Value ?? string.Empty) ? null
            : "Voices are made and deleted from this server's own page, or by a program that is no web page.";

    /// <summary>The form of a request to make a voice, or why there is none.</summary>
    public static async Task<(IFormCollection? Form, int Status, string? Refusal)> ReadFormAsync(HttpRequest req)
    {
        if (RefusalOf(req) is { } refusal) return (null, 403, refusal);
        try
        {
            return (await req.ReadFormAsync(new FormOptions { MultipartBodyLengthLimit = ModelService.MaxVoiceRecordingBytes }, req.HttpContext.RequestAborted)
                .ConfigureAwait(false), 200, null);
        }
        catch (Exception ex) when (ex is InvalidDataException or IOException)
        {
            return (null, (ex as BadHttpRequestException)?.StatusCode ?? 400,
                $"The form could not be read: it is damaged, or its recording is larger than {ModelService.MaxVoiceRecordingBytes >> 20} MB.");
        }
    }
}
