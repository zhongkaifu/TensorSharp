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
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace TensorSharp.Server.ResponseSerializers;

/// <summary>
/// Builders for Anthropic's Messages API shapes (<c>POST /v1/messages</c>): the
/// <c>message</c> object, its content blocks (<c>thinking</c>, <c>text</c>,
/// <c>tool_use</c>), the usage block, the typed stream events and the error envelope.
/// </summary>
internal static class AnthropicResponseFactory
{
    private const string Base62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    /// <summary>A message id in Anthropic's spelling (<c>msg_01</c> and 22 base-62 characters).</summary>
    public static string NewMessageId() => "msg_01" + RandomBase62(22);

    /// <summary>A tool-use id in Anthropic's spelling (<c>toolu_01</c> and 22 base-62 characters).</summary>
    public static string NewToolUseId() => "toolu_01" + RandomBase62(22);

    private static string RandomBase62(int length)
    {
        Span<byte> bytes = stackalloc byte[length];
        RandomNumberGenerator.Fill(bytes);
        var sb = new StringBuilder(length);
        foreach (byte b in bytes)
            sb.Append(Base62[b % Base62.Length]);
        return sb.ToString();
    }

    /// <summary>
    /// The <c>signature</c> of a thinking block. Claude's is an encrypted digest its API checks
    /// when the block is sent back; this server checks nothing, but clients (and SDK stream
    /// accumulators) expect a non-empty value, so it is the SHA-256 of the reasoning, base64.
    /// </summary>
    public static string ThinkingSignature(string thinking)
        => Convert.ToBase64String(SHA256.HashData(Encoding.UTF8.GetBytes(thinking ?? string.Empty)));

    // ---- Content blocks -----------------------------------------------------

    public static object TextBlock(string text) => new { type = "text", text = text ?? string.Empty };

    public static object ThinkingBlock(string thinking, string signature) => new
    {
        type = "thinking",
        thinking = thinking ?? string.Empty,
        signature,
    };

    public static object ToolUseBlock(string id, ToolCall call) => new
    {
        type = "tool_use",
        id,
        name = call.Name,
        input = ToolInput(call),
    };

    /// <summary>A call's arguments as a JSON object (<c>tool_use.input</c>).</summary>
    public static JsonElement ToolInput(ToolCall call)
    {
        using JsonDocument doc = JsonDocument.Parse(ToolCallArgumentsJson.Serialize(call.Arguments ?? new()));
        return doc.RootElement.Clone();
    }

    /// <summary>A call's arguments as the JSON text an <c>input_json_delta</c> carries.</summary>
    public static string ToolInputJson(ToolCall call) => ToolCallArgumentsJson.Serialize(call.Arguments ?? new());

    // ---- Message ------------------------------------------------------------

    /// <summary>The complete <c>message</c> object (a non-streamed reply, and <c>message_start</c>'s
    /// empty one).</summary>
    public static object Message(
        string id,
        string model,
        IReadOnlyList<object> content,
        string? stopReason,
        string? stopSequence,
        int promptTokens,
        int outputTokens,
        int cacheReadTokens) => new
        {
            id,
            type = "message",
            role = "assistant",
            model,
            content,
            stop_reason = stopReason,
            stop_sequence = stopSequence,
            usage = Usage(promptTokens, outputTokens, cacheReadTokens),
        };

    /// <summary>
    /// Anthropic's usage block. Its <c>input_tokens</c> are the prompt tokens NOT read from the
    /// cache: the prompt is <c>input_tokens + cache_creation_input_tokens +
    /// cache_read_input_tokens</c>. Tokens this server served from its prefix cache are
    /// <c>cache_read_input_tokens</c>; it never bills a cache write, so creation is 0.
    /// </summary>
    public static object Usage(int promptTokens, int outputTokens, int cacheReadTokens)
    {
        int cached = Math.Clamp(cacheReadTokens, 0, Math.Max(0, promptTokens));
        return new
        {
            input_tokens = Math.Max(0, promptTokens - cached),
            cache_creation_input_tokens = 0,
            cache_read_input_tokens = cached,
            output_tokens = Math.Max(0, outputTokens),
        };
    }

    // ---- Stream events ------------------------------------------------------

    public static object MessageStart(string id, string model) => new
    {
        type = "message_start",
        message = Message(id, model, Array.Empty<object>(), null, null, 0, 0, 0),
    };

    public static object Ping() => new { type = "ping" };

    public static object ContentBlockStart(int index, object block) => new
    {
        type = "content_block_start",
        index,
        content_block = block,
    };

    public static object TextDelta(int index, string text) => new
    {
        type = "content_block_delta",
        index,
        delta = new { type = "text_delta", text },
    };

    public static object ThinkingDelta(int index, string thinking) => new
    {
        type = "content_block_delta",
        index,
        delta = new { type = "thinking_delta", thinking },
    };

    public static object SignatureDelta(int index, string signature) => new
    {
        type = "content_block_delta",
        index,
        delta = new { type = "signature_delta", signature },
    };

    public static object InputJsonDelta(int index, string partialJson) => new
    {
        type = "content_block_delta",
        index,
        delta = new { type = "input_json_delta", partial_json = partialJson },
    };

    public static object ContentBlockStop(int index) => new { type = "content_block_stop", index };

    /// <summary><c>message_delta</c>: the stop reason and the whole usage (the prompt counts too:
    /// they are not known when <c>message_start</c> goes out, and SDK accumulators take them from here).</summary>
    public static object MessageDelta(string stopReason, string? stopSequence, int promptTokens, int outputTokens,
        int cacheReadTokens) => new
        {
            type = "message_delta",
            delta = new { stop_reason = stopReason, stop_sequence = stopSequence },
            usage = Usage(promptTokens, outputTokens, cacheReadTokens),
        };

    public static object MessageStop() => new { type = "message_stop" };

    // ---- Errors -------------------------------------------------------------

    /// <summary>Anthropic's error envelope: <c>{"type": "error", "error": {"type", "message"}}</c>.</summary>
    public static object Error(string type, string message) => new
    {
        type = "error",
        error = new { type, message },
    };

    /// <summary>The error <c>type</c> Anthropic's API gives an HTTP status.</summary>
    public static string ErrorType(int status) => status switch
    {
        400 or 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 or 529 => "overloaded_error",
        _ => status < 500 ? "invalid_request_error" : "api_error",
    };
}
