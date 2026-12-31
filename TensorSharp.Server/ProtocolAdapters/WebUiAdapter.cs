// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.CodeExec;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Chat;
using TensorSharp.Knowledge;
using TensorSharp.Server.Endpoints;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.RequestParsers;
using TensorSharp.Server.StreamingWriters;

namespace TensorSharp.Server.ProtocolAdapters;

/// <summary>
/// The ASP.NET Core transport for the bundled Web UI:
/// <list type="bullet">
///   <item>queue status (<c>GET /api/queue/status</c>)</item>
///   <item>session lifecycle (<c>POST /api/sessions</c>, <c>DELETE /api/sessions/{id}</c>)</item>
///   <item>model state + reload (<c>GET /api/models</c>, <c>POST /api/models/load</c>)</item>
///   <item>file upload (<c>POST /api/upload</c>)</item>
///   <item>image edit and video generation, plain and streamed</item>
///   <item>SSE chat stream (<c>POST /api/chat</c>)</item>
/// </list>
///
/// Every handler is a thin shell over <see cref="WebUiChatService"/> in
/// TensorSharp.Chat: read the body out of the <see cref="HttpContext"/>, call the
/// service, and write what comes back — a JSON payload with its status, a
/// <see cref="WebUiRequestRejectedException"/> as status + JSON, or a stream of
/// frames as <c>data:</c> events. The behaviour, the payload shapes and the
/// frame order all live in the service so the in-process hosts share them; nothing
/// here may reshape a payload.
/// </summary>
public sealed class WebUiAdapter
{
    private readonly WebUiChatService _service;
    private readonly ModelService _svc;
    private readonly ServerHostingOptions _options;
    private readonly UploadStoragePolicy _uploads;
    private readonly ILoggerFactory _loggerFactory;

    public WebUiAdapter(
        ModelService svc,
        SessionManager sessions,
        ServerHostingOptions options,
        UploadStoragePolicy uploads,
        SkillRegistry skills,
        ICodeRunner codeRunner,
        SessionWorkspaceManager workspaces,
        CodeArtifactStore codeArtifacts,
        ILoggerFactory loggerFactory,
        KnowledgeStore? knowledge = null)
    {
        _service = new WebUiChatService(
            svc, sessions, options, uploads, skills, codeRunner, workspaces, codeArtifacts, loggerFactory,
            CodeArtifactEndpoints.RoutePrefix);
        if (knowledge != null) _service.Knowledge = knowledge;
        _svc = svc;
        _options = options;
        _uploads = uploads;
        _loggerFactory = loggerFactory;
    }

    /// <summary>
    /// The chat service behind this adapter, for a host that needs to drive a turn
    /// without an HTTP request — the startup prefix-cache warm-up is the only caller.
    /// Exposed rather than duplicated because the warm-up is only worth anything if it
    /// renders the SAME prompt a real request renders, and that is guaranteed by it
    /// being the same service, not by two code paths agreeing.
    /// </summary>
    public WebUiChatService Chat => _service;

    /// <summary>A refusal, exactly as the service shaped it: its status and its JSON body.</summary>
    private static IResult Rejected(WebUiRequestRejectedException ex) =>
        Results.Json(ex.Payload, statusCode: ex.StatusCode);

    // ---- Queue ------------------------------------------------------------

    public IResult GetQueueStatus() => Results.Json(_service.GetQueueStatus());

    // ---- Sessions ---------------------------------------------------------

    public IResult CreateSession() => Results.Json(_service.CreateSession());

    public async Task<IResult> DisposeSessionAsync(string id, HttpContext ctx)
    {
        try
        {
            return Results.Json(await _service.DisposeSessionAsync(id, ctx.RequestAborted).ConfigureAwait(false));
        }
        catch (WebUiRequestRejectedException ex)
        {
            return Rejected(ex);
        }
    }

    // ---- Models ----------------------------------------------------------

    public IResult GetModels() => Results.Json(_service.GetModels());

    public async Task<IResult> LoadModelAsync(HttpContext ctx, HttpRequest req)
    {
        var body = await JsonSerializer.DeserializeAsync<JsonElement>(req.Body).ConfigureAwait(false);
        try
        {
            return Results.Json(await _service.LoadModelAsync(body, ctx.RequestAborted).ConfigureAwait(false));
        }
        catch (WebUiRequestRejectedException ex)
        {
            return Rejected(ex);
        }
    }

    // ---- Upload ----------------------------------------------------------

    public async Task<IResult> UploadAsync(HttpRequest req)
    {
        var uploadLogger = _loggerFactory.CreateLogger("TensorSharp.Server.Upload");
        if (!req.HasFormContentType)
        {
            uploadLogger.LogWarning(LogEventIds.UploadRejected,
                "Upload rejected: missing multipart form data");
            return Results.Json(new { error = "Expected multipart form data" }, statusCode: 400);
        }

        try
        {
            RaiseUploadRequestBodyLimit(req.HttpContext, _uploads.MaxFileBytes);
            var form = await req.ReadFormAsync(new Microsoft.AspNetCore.Http.Features.FormOptions
            {
                MultipartBodyLengthLimit = ServerOptionsBuilder.ResolveUploadRequestBodyBytes(_uploads.MaxFileBytes),
            }, req.HttpContext.RequestAborted).ConfigureAwait(false);
            var files = form.Files.Select(file =>
                new WebUiUploadFile(file.FileName, file.Length, file.OpenReadStream)).ToArray();
            return Results.Json(await _service.UploadFilesAsync(files, req.HttpContext.RequestAborted).ConfigureAwait(false));
        }
        catch (WebUiRequestRejectedException ex)
        {
            return Rejected(ex);
        }
        catch (InvalidDataException ex)
        {
            uploadLogger.LogWarning(LogEventIds.UploadRejected, ex, "Upload rejected: invalid multipart form data");
            return Results.Json(new { error = "Invalid multipart form data or upload exceeds the request size limit." }, statusCode: 400);
        }
        catch (BadHttpRequestException ex)
        {
            return Results.Json(new { error = ex.StatusCode == 413 ? "Upload exceeds the request size limit." : "Invalid upload request." },
                statusCode: ex.StatusCode);
        }
    }

    /// <summary>
    /// Raise this request's body limit from the server-wide 500 MB to what the upload cap
    /// needs (<see cref="ServerOptionsBuilder.ResolveUploadRequestBodyBytes"/>). Only this
    /// route streams its file to disk, so only this route gets the larger limit; every JSON
    /// route keeps <see cref="ServerOptionsBuilder.DefaultMaxRequestBodyBytes"/>. Must run
    /// before the body is read. Returns true when the limit was raised.
    /// </summary>
    internal static bool RaiseUploadRequestBodyLimit(HttpContext context, long uploadMaxFileBytes)
    {
        var feature = context?.Features.Get<Microsoft.AspNetCore.Http.Features.IHttpMaxRequestBodySizeFeature>();
        if (feature == null || feature.IsReadOnly)
            return false;
        long limit = ServerOptionsBuilder.ResolveUploadRequestBodyBytes(uploadMaxFileBytes);
        // Null is "no limit"; never lower a limit something else already raised.
        if (feature.MaxRequestBodySize is not long current || current >= limit)
            return false;
        feature.MaxRequestBodySize = limit;
        return true;
    }

    // ---- Voices made from recordings -------------------------------------

    public async Task<IResult> AddVoiceAsync(HttpRequest req)
    {
        if (!req.HasFormContentType)
            return Results.Json(new { error = "Expected multipart form data" }, statusCode: 400);
        var (form, status, refusal) = await VoiceRequests.ReadFormAsync(req).ConfigureAwait(false);
        if (form == null) return Results.Json(new { error = refusal }, statusCode: status);
        var file = form.Files.GetFile("recording");
        try
        {
            return Results.Json(await _service.AddVoiceAsync(form["name"], form["consent"],
                file == null ? null : new WebUiUploadFile(file.FileName, file.Length, file.OpenReadStream), req.HttpContext.RequestAborted).ConfigureAwait(false));
        }
        catch (WebUiRequestRejectedException ex)
        {
            return Rejected(ex);
        }
    }

    public IResult RemoveVoice(HttpRequest req, string name)
    {
        if (VoiceRequests.RefusalOf(req) is { } refusal) return Results.Json(new { error = refusal }, statusCode: 403);
        try
        {
            return Results.Json(_service.RemoveVoice(name));
        }
        catch (WebUiRequestRejectedException ex)
        {
            return Rejected(ex);
        }
    }

    // ---- Calls -----------------------------------------------------------

    public Task<IResult> DescribeCallAsync(HttpRequest req) => AnswerAsync(req, body => Task.FromResult(_service.DescribeCall(body)));

    public Task<IResult> AddToTurnAsync(HttpRequest req) => AnswerAsync(req, body => _service.AddToTurnAsync(body, req.HttpContext.RequestAborted));

    private static async Task<IResult> AnswerAsync(HttpRequest req, Func<JsonElement, Task<object>> answer)
    {
        try
        {
            using JsonDocument body = await JsonDocument.ParseAsync(req.Body, cancellationToken: req.HttpContext.RequestAborted).ConfigureAwait(false);
            return Results.Json(await answer(body.RootElement).ConfigureAwait(false));
        }
        catch (JsonException)
        {
            return Results.Json(new { error = "Expected a JSON object." }, statusCode: 400);
        }
        catch (WebUiRequestRejectedException ex)
        {
            return Rejected(ex);
        }
    }

    // ---- Image editing (Qwen-Image-2.1) ----------------------------------

    /// <summary>
    /// <c>POST /api/image-edit</c> — multipart form with one or more <c>image</c> files and a
    /// <c>prompt</c> (plus optional <c>steps</c>, <c>cfg</c>, <c>seed</c>), or the same JSON
    /// the Web UI sends (<c>imagePaths</c> from <c>/api/upload</c>). Returns a downloadable
    /// URL to the generated PNG. An optional <c>mask</c> file (JSON: <c>maskPath</c>)
    /// selects editable pixels on the first image; <c>maskMode</c> is grayscale (default,
    /// white edits) or alpha (transparent edits).
    /// </summary>
    public async Task<IResult> ImageEditAsync(HttpRequest req)
    {
        try
        {
            // Refused before the body is read — a wrong model or a full upload
            // directory must not cost the client a multi-megabyte upload first.
            _service.EnsureImageEditAvailable();

            if (req.HasFormContentType)
            {
                var form = await req.ReadFormAsync(req.HttpContext.RequestAborted).ConfigureAwait(false);
                var edit = ParseImageEditForm(form, _uploads.MaxFileBytes);
                var imageBytesList = new List<byte[]>();
                foreach (var file in edit.Images)
                    imageBytesList.Add(await ReadImagePartAsync(file, req.HttpContext.RequestAborted).ConfigureAwait(false));
                byte[]? mask = edit.Mask == null ? null
                    : await ReadImagePartAsync(edit.Mask, req.HttpContext.RequestAborted).ConfigureAwait(false);
                return Results.Json(await _service.ImageEditAsync(
                    edit.Parameters, imageBytesList, mask, req.HttpContext.RequestAborted).ConfigureAwait(false));
            }

            // JSON: { imagePaths[] or imagePath (server paths from /api/upload), prompt, steps, cfg, seed } (Web UI).
            using var body = await JsonDocument.ParseAsync(req.Body, cancellationToken: req.HttpContext.RequestAborted).ConfigureAwait(false);
            return Results.Json(await _service.ImageEditAsync(body.RootElement, req.HttpContext.RequestAborted).ConfigureAwait(false));
        }
        catch (WebUiRequestRejectedException ex)
        {
            return Rejected(ex);
        }
        catch (JsonException ex) { return Results.Json(new { error = "Bad request: " + ex.Message }, statusCode: 400); }
        catch (InvalidDataException) { return Results.Json(new { error = "Invalid multipart form data or upload exceeds the request size limit." }, statusCode: 400); }
        catch (BadHttpRequestException ex) { return Results.Json(new { error = "Invalid image edit request." }, statusCode: ex.StatusCode); }
    }

    internal static (JsonElement Parameters, IReadOnlyList<IFormFile> Images, IFormFile? Mask) ParseImageEditForm(
        IFormCollection form, long maxFileBytes)
    {
        if (form.ContainsKey("maskForegroundMattePath") || form.Files.GetFiles("foregroundMatte").Count > 0)
            throw new WebUiRequestRejectedException(400, new { error = "Send maskForegroundMattePath via the JSON image-edit route." });
        var masks = form.Files.GetFiles("mask");
        if (masks.Count > 1)
            throw new WebUiRequestRejectedException(400, new { error = "Only one mask file is allowed; it applies to the first image." });
        var images = form.Files.Where(f => f.Name is "image" or "image[]").ToArray();
        // Retain legacy clients' arbitrary image field names, but a mask is never a reference image.
        if (images.Length == 0) images = form.Files.Where(f => f.Name != "mask").ToArray();
        if (images.Length == 0)
            throw new WebUiRequestRejectedException(400, new { error = "No image uploaded (field 'image')." });
        foreach (var file in images.Concat(masks))
            if (file.Length == 0 || file.Length > maxFileBytes)
                throw new WebUiRequestRejectedException(file.Length == 0 ? 400 : 413,
                    new { error = "Image or mask is empty or exceeds the upload size limit." });
        var fields = new Dictionary<string, object>();
        foreach (string name in new[] { "prompt", "negativePrompt", "maskMode" })
            if (form.TryGetValue(name, out var values))
            {
                if (values.Count != 1) throw new WebUiRequestRejectedException(400, new { error = $"{name} must have one value." });
                fields[name] = values[0]!;
            }
        foreach (string name in new[] { "steps", "cfg", "seed", "targetArea", "width", "height", "keepSourceSize", "referenceFloor", "reuseReferenceKv", "reuseTextEncoderKv", "maskInvert", "maskFeather", "maskCrop", "maskCropPadding", "maskPreserveSourceAlpha" })
            if (form.TryGetValue(name, out var values))
            {
                if (values.Count != 1) throw new WebUiRequestRejectedException(400, new { error = $"{name} must have one value." });
                try
                {
                    using var value = JsonDocument.Parse(values[0] ?? "");
                    fields[name] = value.RootElement.Clone();
                }
                catch (JsonException) { throw new WebUiRequestRejectedException(400, new { error = $"Invalid {name}. Use JSON numbers or true/false for boolean fields." }); }
            }
        if (form.ContainsKey("mask") || form.ContainsKey("maskPath"))
            throw new WebUiRequestRejectedException(400, new { error = "Upload mask as a file part named 'mask'." });
        JsonElement parameters = JsonSerializer.SerializeToElement(fields);
        WebUiChatService.ParseImageParameters(parameters);
        WebUiChatService.ValidateMaskPresence(parameters, masks.Count == 1);
        return (parameters, images, masks.SingleOrDefault());
    }

    private static async Task<byte[]> ReadImagePartAsync(IFormFile file, CancellationToken ct)
    {
        using var stream = new MemoryStream();
        await file.CopyToAsync(stream, ct).ConfigureAwait(false);
        return stream.ToArray();
    }

    /// <summary>Test seam kept on the adapter: the upload-root confinement of image references lives in the service.</summary>
    internal Task<string> ReadUploadedImagesAsync(JsonElement root, List<byte[]> images, CancellationToken ct) =>
        _service.ReadUploadedImagesAsync(root, images, ct);

    internal Task ReadUploadedMaskAsync(JsonElement root, TensorSharp.Models.QwenImage.QwenImageParams p, CancellationToken ct) =>
        _service.ReadUploadedMaskAsync(root, p, ct);

    /// <summary>
    /// <c>POST /api/image-edit/stream</c> — same JSON body as <see cref="ImageEditAsync"/> but
    /// streams Server-Sent Events so the Web UI can show live denoising progress.
    /// </summary>
    public async Task ImageEditStreamAsync(HttpContext ctx)
    {
        SseWriter.ApplyHeaders(ctx.Response);
        var ct = ctx.RequestAborted;

        // Same order as the plain route: model and quota are answered before the
        // body is read, as a { done, error } frame because the response has begun.
        try
        {
            _service.EnsureImageEditAvailable();
        }
        catch (WebUiRequestRejectedException ex)
        {
            await SseWriter.WriteEventAsync(ctx.Response, new { done = true, error = ex.Message }, ct).ConfigureAwait(false);
            return;
        }

        var (ok, body) = await ReadStreamBodyAsync(ctx).ConfigureAwait(false);
        if (!ok)
            return;
        await WriteFramesAsync(ctx, _service.ImageEditStreamAsync(body, ct), ct).ConfigureAwait(false);
    }

    /// <summary>Qwen-Image-2.1 JSON text-to-image endpoint; returns a PNG download URL.</summary>
    public async Task<IResult> ImageGenerateAsync(HttpRequest req)
    {
        try
        {
            _service.EnsureImageGenerationAvailable();
            using var body = await JsonDocument.ParseAsync(req.Body, cancellationToken: req.HttpContext.RequestAborted).ConfigureAwait(false);
            return Results.Json(await _service.ImageGenerateAsync(body.RootElement, req.HttpContext.RequestAborted).ConfigureAwait(false));
        }
        catch (WebUiRequestRejectedException ex) { return Rejected(ex); }
        catch (JsonException ex) { return Results.Json(new { error = "Bad request: " + ex.Message }, statusCode: 400); }
    }

    /// <summary>Text-to-image SSE with denoising progress and a final PNG download URL.</summary>
    public async Task ImageGenerateStreamAsync(HttpContext ctx)
    {
        SseWriter.ApplyHeaders(ctx.Response);
        var ct = ctx.RequestAborted;
        try { _service.EnsureImageGenerationAvailable(); }
        catch (WebUiRequestRejectedException ex)
        {
            await SseWriter.WriteEventAsync(ctx.Response, new { done = true, error = ex.Message }, ct).ConfigureAwait(false);
            return;
        }
        var (ok, body) = await ReadStreamBodyAsync(ctx).ConfigureAwait(false);
        if (ok) await WriteFramesAsync(ctx, _service.ImageGenerateStreamAsync(body, ct), ct).ConfigureAwait(false);
    }

    // ---- OpenAI image routes (any image model) ------------------------------

    /// <summary>
    /// <c>POST /v1/images/generations</c> — JSON <c>{ prompt, size?: "2048x2048", seed?, n?, response_format?: "url" |
    /// "b64_json", num_inference_steps?, guidance_scale?, negative_prompt? }</c> (<see cref="OpenAIImageRequest"/>), as
    /// SGLang serves it for MiniMax-H3-Image; answers <c>{ created, data: [{ url } | { b64_json }], output_format, size }</c>.
    /// The picture is made by the loaded image model through the same queue and checks as <c>/api/image-generate</c>.
    /// </summary>
    public async Task<IResult> OpenAIImageGenerationsAsync(HttpRequest req)
    {
        try
        {
            _service.EnsureImageGenerationAvailable();
            using var body = await JsonDocument.ParseAsync(req.Body, cancellationToken: req.HttpContext.RequestAborted).ConfigureAwait(false);
            OpenAIImageRequest request = OpenAIImageRequest.FromJson(body.RootElement);
            return await RunOpenAIImagesAsync(request, Array.Empty<byte[]>(), null, req.HttpContext.RequestAborted).ConfigureAwait(false);
        }
        catch (WebUiRequestRejectedException ex) { return OpenAIError(ex.StatusCode, ex.Message); }
        catch (JsonException ex) { return OpenAIError(400, "Bad request: " + ex.Message); }
    }

    /// <summary>
    /// <c>POST /v1/images/edits</c> — multipart: <c>image</c> parts (repeated; their order is <c>&lt;Picture 1&gt;</c>,
    /// <c>&lt;Picture 2&gt;</c>, ...), an optional <c>mask</c> part, and the fields of <see cref="OpenAIImageRequest"/>, as
    /// SGLang serves it (MiniMax's examples/edit.py). Answers as <see cref="OpenAIImageGenerationsAsync"/>; the edit runs
    /// through the same queue and checks as <c>/api/image-edit</c>.
    /// </summary>
    public async Task<IResult> OpenAIImageEditsAsync(HttpRequest req)
    {
        try
        {
            // Refused before the body is read, as /api/image-edit is: a wrong model costs no upload.
            _service.EnsureImageEditAvailable();
            if (!req.HasFormContentType)
                return OpenAIError(400, "/v1/images/edits takes multipart/form-data with one or more image parts.");
            var form = await req.ReadFormAsync(req.HttpContext.RequestAborted).ConfigureAwait(false);
            OpenAIImageRequest request = OpenAIImageRequest.FromForm(form);
            var (files, maskFile) = OpenAIImageRequest.FilesOf(form, _uploads.MaxFileBytes);
            var images = new List<byte[]>(files.Count);
            foreach (IFormFile file in files)
                images.Add(await ReadImagePartAsync(file, req.HttpContext.RequestAborted).ConfigureAwait(false));
            byte[]? mask = maskFile == null ? null : await ReadImagePartAsync(maskFile, req.HttpContext.RequestAborted).ConfigureAwait(false);
            return await RunOpenAIImagesAsync(request, images, mask, req.HttpContext.RequestAborted).ConfigureAwait(false);
        }
        catch (WebUiRequestRejectedException ex) { return OpenAIError(ex.StatusCode, ex.Message); }
        catch (InvalidDataException) { return OpenAIError(400, "Invalid multipart form data or upload exceeds the request size limit."); }
        catch (BadHttpRequestException ex) { return OpenAIError(ex.StatusCode, "Invalid image edit request."); }
    }

    /// <summary>The request's <see cref="OpenAIImageRequest.Count"/> pictures, one after another (picture i at seed + i).</summary>
    private async Task<IResult> RunOpenAIImagesAsync(OpenAIImageRequest request, IReadOnlyList<byte[]> images, byte[]? mask, CancellationToken ct)
    {
        var data = new List<object>(request.Count);
        string? size = null;
        for (int i = 0; i < request.Count; i++)
        {
            WebUiChatService.ImageRequestResult result =
                await _service.OpenAIImageAsync(request.ParametersFor(i), images, mask, ct).ConfigureAwait(false);
            size = $"{result.Width}x{result.Height}";
            data.Add(request.Base64
                ? new { b64_json = Convert.ToBase64String(await File.ReadAllBytesAsync(result.OutputPath, ct).ConfigureAwait(false)) }
                : new { url = result.Url });
        }
        return Results.Json(new
        {
            created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            data,
            output_format = "png",
            size,
        });
    }

    private static IResult OpenAIError(int status, string message) =>
        Results.Json(new { error = new { message, type = status >= 500 && status != 507 ? "server_error" : "invalid_request_error" } },
            statusCode: status);

    // ---- Text-to-video (Wan) ---------------------------------------------

    /// <summary>
    /// <c>POST /api/video-generate</c> — JSON <c>{ prompt, width?, height?, frames?, steps?,
    /// cfg?, seed?, fps?, flowShift?, negativePrompt? }</c>. Runs the loaded Wan text-to-video
    /// model and returns a downloadable URL to the generated MP4.
    /// </summary>
    public async Task<IResult> VideoGenerateAsync(HttpRequest req)
    {
        try
        {
            _service.EnsureVideoGenerationAvailable();
            using var body = await JsonDocument.ParseAsync(req.Body).ConfigureAwait(false);
            return Results.Json(await _service.VideoGenerateAsync(body.RootElement, req.HttpContext.RequestAborted).ConfigureAwait(false));
        }
        catch (WebUiRequestRejectedException ex)
        {
            return Rejected(ex);
        }
    }

    /// <summary>
    /// <c>POST /v1/videos/generations</c> — OpenAI-images-style envelope for Wan
    /// text-to-video: <c>{ prompt, size?: "832x480", frames?, steps?, cfg?, seed?,
    /// fps?, negative_prompt?, response_format?: "url"|"b64_json" }</c> returns
    /// <c>{ created, data: [{ url, b64_json? }], ... }</c>. The envelope is this
    /// route's own, so the checks are made here and only the generation is shared.
    /// </summary>
    public async Task<IResult> OpenAIVideoGenerationsAsync(HttpRequest req)
    {
        var logger = _loggerFactory.CreateLogger("TensorSharp.Server.VideoGenerate");
        if (_svc.Model is not TensorSharp.Models.Video.IVideoGenerationModel)
            return Results.BadRequest(new { error = new { message = "The loaded model is not a video-generation model.", type = "invalid_request_error" } });

        using var body = await JsonDocument.ParseAsync(req.Body).ConfigureAwait(false);
        var root = body.RootElement;
        string prompt = root.TryGetProperty("prompt", out var pr) ? pr.GetString() ?? "" : "";
        if (string.IsNullOrWhiteSpace(prompt))
            return Results.BadRequest(new { error = new { message = "prompt is required.", type = "invalid_request_error" } });

        var p = VideoGenerationParamsParser.Parse(root, _options, out string imgError);
        if (imgError != null)
            return Results.BadRequest(new { error = new { message = imgError, type = "invalid_request_error" } });

        if (!_uploads.HasQuotaHeadroom(out string oaiVideoQuotaError))
        {
            logger.LogWarning(LogEventIds.UploadRejected, "OpenAI video generation rejected: {Reason}", oaiVideoQuotaError);
            return Results.Json(new { error = new { message = oaiVideoQuotaError, type = "server_error" } }, statusCode: 507);
        }

        if (root.TryGetProperty("size", out var sz) && sz.ValueKind == JsonValueKind.String)
        {
            var parts = (sz.GetString() ?? "").Split('x');
            if (parts.Length == 2 && int.TryParse(parts[0], out int sw_) && int.TryParse(parts[1], out int sh_))
            {
                p.Width = sw_;
                p.Height = sh_;
            }
        }
        if (root.TryGetProperty("negative_prompt", out var np2) && np2.ValueKind == JsonValueKind.String)
            p.NegativePrompt = np2.GetString() ?? string.Empty;
        bool wantB64 = root.TryGetProperty("response_format", out var rf) &&
                       rf.ValueKind == JsonValueKind.String && rf.GetString() == "b64_json";

        VideoGenerationResult result;
        try
        {
            result = await _service.GenerateVideoAsync(prompt, p).ConfigureAwait(false);
        }
        catch (WebUiRequestRejectedException ex)
        {
            // The service's own refusals (no video model, keyframes this checkpoint cannot
            // take, no upload headroom) keep the status it chose.
            return Rejected(ex);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            // The model's explanation of what the request asked for and why this checkpoint
            // cannot do it (a step count, flow shift or sampler a plug-in's recipe contradicts,
            // guidance a distilled model refuses, a conditioning kind not implemented): the
            // caller's to fix, so a 400 in this route's envelope rather than a 500 that throws
            // the reason away. Cancellation is neither and propagates.
            logger.LogWarning(LogEventIds.UploadReceived, ex, "OpenAI video generation rejected");
            return Results.BadRequest(new { error = new { message = ex.Message, type = "invalid_request_error" } });
        }
        catch (InvalidOperationException ex)
        {
            // Mostly the server's own failure, not the request's: a native forward that failed
            // (out of device memory, say), a denoise that diverged, a model swapped or being
            // unloaded while the request waited. A 500 server_error keeps the reason and lets an
            // OpenAI client retry, which it does not do for a 400. (MiniMax-H3's refusal of a
            // mode its checkpoint lacks is this type too, and gets the same answer.)
            logger.LogError(LogEventIds.ChatFailed, ex, "OpenAI video generation failed");
            return Results.Json(new { error = new { message = ex.Message, type = "server_error" } }, statusCode: 500);
        }

        if (logger.IsEnabled(LogLevel.Information))
            logger.LogInformation(LogEventIds.UploadReceived,
                "OpenAI video generation done: {F} frames -> {Url} ({Sec:F1}s)",
                result.Frames, LogContent.Of(result.Url), result.ElapsedSeconds);
        string? b64 = wantB64 ? Convert.ToBase64String(await File.ReadAllBytesAsync(result.OutputPath).ConfigureAwait(false)) : null;
        return Results.Json(new
        {
            created = DateTimeOffset.UtcNow.ToUnixTimeSeconds(),
            data = new[] { new { url = result.Url, b64_json = b64 } },
            audio_url = result.AudioUrl,
            width = result.Width,
            height = result.Height,
            frames = result.Frames,
            fps = result.Fps,
            seed = result.Seed,
            codec = result.Codec,
            elapsed_seconds = result.ElapsedSeconds,
        });
    }

    /// <summary>
    /// <c>POST /api/video-generate/stream</c> — same JSON body as
    /// <see cref="VideoGenerateAsync"/> but streams SSE progress events so the Web UI
    /// can show live progress.
    /// </summary>
    public async Task VideoGenerateStreamAsync(HttpContext ctx)
    {
        SseWriter.ApplyHeaders(ctx.Response);
        var ct = ctx.RequestAborted;

        try
        {
            _service.EnsureVideoGenerationAvailable();
        }
        catch (WebUiRequestRejectedException ex)
        {
            await SseWriter.WriteEventAsync(ctx.Response, new { done = true, error = ex.Message }, ct).ConfigureAwait(false);
            return;
        }

        var (ok, body) = await ReadStreamBodyAsync(ctx).ConfigureAwait(false);
        if (!ok)
            return;
        await WriteFramesAsync(ctx, _service.VideoGenerateStreamAsync(body, ct), ct).ConfigureAwait(false);
    }

    /// <summary>Test seam kept on the adapter; the warning text lives in the service.</summary>
    internal static string BuildIncompletePdfImageWarning(int extractedPages, int totalPages) =>
        WebUiChatService.BuildIncompletePdfImageWarning(extractedPages, totalPages);

    // ---- Chat (SSE) -------------------------------------------------------

    public async Task ChatStreamAsync(HttpContext ctx)
    {
        var webUiLogger = _loggerFactory.CreateLogger("TensorSharp.Server.WebUI.Chat");
        var body = await JsonSerializer.DeserializeAsync<JsonElement>(ctx.Request.Body).ConfigureAwait(false);
        if (body.TryGetProperty("studio", out _) && (!TensorSharp.Server.Endpoints.StudioEndpoints.ConnectionAllowed(ctx)
            || !TensorSharp.Chat.Studio.StudioHostBoundary.AllowsMutation(
            ctx.Request.Headers["X-TensorSharp-Studio"].ToString(), ctx.Request.Headers.Origin.ToString(), ctx.Request.Scheme, ctx.Request.Host.Value ?? "")))
        {
            ctx.Response.StatusCode = 403;
            await ctx.Response.WriteAsJsonAsync(new { error = "Studio chat requires an allowed loopback connection (or explicit protected remote deployment), same-origin request, and X-TensorSharp-Studio: 1." });
            return;
        }
        using var generationCancel = CancellationTokenSource.CreateLinkedTokenSource(ctx.RequestAborted);

        await WriteChatFramesAsync(ctx, _service.ChatStreamAsync(body, generationCancel.Token),
            generationCancel, webUiLogger).ConfigureAwait(false);
    }

    internal static async Task WriteChatFramesAsync(HttpContext ctx, IAsyncEnumerable<object> source,
        CancellationTokenSource generationCancel, ILogger webUiLogger)
    {
        IAsyncEnumerator<object> frames = source
            .GetAsyncEnumerator(generationCancel.Token);
        await using (frames.ConfigureAwait(false))
        {

            // The service refuses a request from its first MoveNextAsync, before any
            // frame; that is the only point at which a status code can still be sent.
            bool hasFrame;
            try
            {
                hasFrame = await frames.MoveNextAsync().ConfigureAwait(false);
            }
            catch (WebUiRequestRejectedException ex)
            {
                ctx.Response.StatusCode = ex.StatusCode;
                await ctx.Response.WriteAsJsonAsync(ex.Payload).ConfigureAwait(false);
                return;
            }
            if (!hasFrame)
                return;

            SseWriter.ApplyHeaders(ctx.Response);
            bool disconnected = false;
            do
            {
                if (disconnected)
                    continue;
                try
                {
                    await SseWriter.WriteEventAsync(ctx.Response, frames.Current, ctx.RequestAborted).ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    // Drain after cancelling: abandoning the iterator here would skip
                    // the engine completion and partial transcript recording a steering
                    // prompt needs. Further frames are consumed without writing them.
                    disconnected = true;
                    generationCancel.Cancel();
                    if (webUiLogger.IsEnabled(LogLevel.Debug))
                        webUiLogger.LogDebug(LogEventIds.ChatAborted,
                            "Web UI chat stream write failed; dropping the remaining frames: {Reason}", ex.Message);
                }
            }
            while (await frames.MoveNextAsync().ConfigureAwait(false));
        }
    }

    // ---- helpers -----------------------------------------------------------

    /// <summary>
    /// The JSON body of a streaming route. A body that does not parse is answered
    /// with a <c>{ done, error: "Bad request: ..." }</c> frame — the response has
    /// already begun as an event stream, so a status code is no longer available.
    /// </summary>
    private static async Task<(bool Ok, JsonElement Body)> ReadStreamBodyAsync(HttpContext ctx)
    {
        try
        {
            using var doc = await JsonDocument.ParseAsync(ctx.Request.Body, cancellationToken: ctx.RequestAborted).ConfigureAwait(false);
            return (true, doc.RootElement.Clone());
        }
        catch (Exception ex)
        {
            await SseWriter.WriteEventAsync(ctx.Response, new { done = true, error = "Bad request: " + ex.Message }, ctx.RequestAborted).ConfigureAwait(false);
            return (false, default);
        }
    }

    private static async Task WriteFramesAsync(HttpContext ctx, IAsyncEnumerable<object> frames, CancellationToken ct)
    {
        try
        {
            await foreach (object frame in frames.WithCancellation(ct))
                await SseWriter.WriteEventAsync(ctx.Response, frame, ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            // Client disconnected; the service observes the same token and its worker unwinds.
        }
    }
}
