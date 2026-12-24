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
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using TensorSharp.Server.ProtocolAdapters;

namespace TensorSharp.Server.ResponseSerializers;

/// <summary>
/// Builders for the OpenAI-compatible chat-completions response shapes.
/// Splits the streaming and non-streaming forms into separate methods so
/// the wire protocol details (chunk vs full completion, optional usage
/// block, structured-output handling) live in one place.
/// </summary>
internal static class OpenAIResponseFactory
{
    private const string ChunkObject = "chat.completion.chunk";
    private const string CompletionObject = "chat.completion";

    public static string NewRequestId()
    {
        return $"chatcmpl-{Guid.NewGuid():N}"[..30];
    }

    public static object ContentChunk(string requestId, string model, string contentChunk) => new
    {
        id = requestId,
        @object = ChunkObject,
        created = UnixNow(),
        model,
        choices = new[]
        {
            new
            {
                index = 0,
                delta = new { role = (string?)null, content = contentChunk },
                finish_reason = (string?)null,
            },
        },
    };

    // Streaming delta carrying reasoning (the model's "analysis"/thinking
    // channel) as `reasoning_content` — the field OpenAI reasoning models and
    // llama.cpp (--jinja) use. Emitting these incrementally (rather than
    // buffering the whole analysis block) means the client's first streamed
    // token fires right after prefill, so time-to-first-token reflects real
    // prefill latency instead of the full reasoning decode.
    public static object ReasoningContentChunk(string requestId, string model, string reasoningChunk) => new
    {
        id = requestId,
        @object = ChunkObject,
        created = UnixNow(),
        model,
        choices = new[]
        {
            new
            {
                index = 0,
                delta = new { role = (string?)null, content = (string?)null, reasoning_content = reasoningChunk },
                finish_reason = (string?)null,
            },
        },
    };

    public static object StructuredContentChunk(string requestId, string model, string normalizedContent) => new
    {
        id = requestId,
        @object = ChunkObject,
        created = UnixNow(),
        model,
        choices = new[]
        {
            new
            {
                index = 0,
                delta = new { role = "assistant", content = normalizedContent },
                finish_reason = (string?)null,
            },
        },
    };

    public static object ToolCallsChunk(
        string requestId,
        string model,
        IReadOnlyList<ToolCall> toolCalls) => new
        {
            id = requestId,
            @object = ChunkObject,
            created = UnixNow(),
            model,
            choices = new[]
        {
            new
            {
                index = 0,
                delta = new { role = (string?)null, content = (string?)null, tool_calls = BuildStreamingToolCalls(toolCalls) },
                finish_reason = (string?)null,
            },
        },
        };

    /// <summary>
    /// Tool-call deltas as OpenAI streams them: a call opens with its <c>index</c>, <c>id</c>,
    /// <c>type</c> and <c>function.name</c> (and empty arguments), and a later delta for the same
    /// <c>index</c> carries only <c>function.arguments</c>. A whole call is both in one delta.
    /// </summary>
    internal static object ToolCallDeltasChunk(string requestId, string model, IReadOnlyList<StreamedToolCall> steps) => new
    {
        id = requestId,
        @object = ChunkObject,
        created = UnixNow(),
        model,
        choices = new[]
        {
            new
            {
                index = 0,
                delta = new { role = (string?)null, content = (string?)null, tool_calls = steps.Select(ToolCallDelta).ToArray() },
                finish_reason = (string?)null,
            },
        },
    };

    private static object ToolCallDelta(StreamedToolCall step) => step.Step switch
    {
        StreamedToolCallStep.Arguments => new
        {
            index = step.Index,
            function = new { arguments = ToolCallArgumentsJson.Serialize(step.Call!.Arguments) },
        },
        StreamedToolCallStep.Whole => new
        {
            index = step.Index,
            id = step.Id,
            type = "function",
            function = new { name = step.Name, arguments = ToolCallArgumentsJson.Serialize(step.Call!.Arguments) },
        },
        _ => new
        {
            index = step.Index,
            id = step.Id,
            type = "function",
            function = new { name = step.Name, arguments = string.Empty },
        },
    };

    public static object EndChunk(
        string requestId,
        string model,
        string finishReason,
        int promptTokens,
        int evalTokens,
        int kvCacheReusedTokens) => new
        {
            id = requestId,
            @object = ChunkObject,
            created = UnixNow(),
            model,
            choices = new[]
        {
            new
            {
                index = 0,
                delta = new { role = (string?)null, content = (string?)null },
                finish_reason = finishReason,
            },
        },
            usage = BuildUsage(promptTokens, evalTokens, kvCacheReusedTokens),
        };

    /// <summary>
    /// <paramref name="payload"/> (a stream's final chunk) with the generation's <c>timings</c>, the object llama.cpp's
    /// server and Magnitude attach for a request that sets <c>timings_per_token</c>; <paramref name="payload"/> itself
    /// when <paramref name="timings"/> is null (not asked for, or none measured).
    /// </summary>
    public static object WithTimings(object payload, GenerationTimings? timings)
    {
        if (timings == null)
            return payload;
        JsonObject chunk = payload as JsonObject ?? JsonSerializer.SerializeToNode(payload)!.AsObject();
        chunk["timings"] = Timings(timings);
        return chunk;
    }

    /// <summary>The <c>timings</c> object: llama.cpp's field names, rates as Magnitude computes them (the decode rate over
    /// the tokens after the first). <c>draft_n</c> and <c>draft_n_accepted</c> only when the request drafted.</summary>
    internal static JsonObject Timings(GenerationTimings t)
    {
        (double promptPerTokenMs, double promptPerSecond) = t.PromptRate;
        (double predictedPerTokenMs, double predictedPerSecond) = t.PredictedRate;
        var timings = new JsonObject
        {
            ["cache_n"] = t.CachedPromptTokens,
            ["prompt_n"] = t.PromptTokens,
            ["prompt_ms"] = t.PromptMs,
            ["prompt_per_token_ms"] = promptPerTokenMs,
            ["prompt_per_second"] = promptPerSecond,
            ["predicted_n"] = t.PredictedTokens,
            ["predicted_ms"] = t.PredictedMs,
            ["predicted_per_token_ms"] = predictedPerTokenMs,
            ["predicted_per_second"] = predictedPerSecond,
            ["time_to_first_token_ms"] = t.TimeToFirstTokenMs,
        };
        if (t.DraftTokens is long drafted)
        {
            timings["draft_n"] = drafted;
            timings["draft_n_accepted"] = t.AcceptedDraftTokens ?? 0;
        }
        return timings;
    }

    public static object ErrorContentChunk(string requestId, string model, string errorMessage) => new
    {
        id = requestId,
        @object = ChunkObject,
        model,
        created = UnixNow(),
        choices = new[]
        {
            new
            {
                index = 0,
                delta = new { content = $"Error: {errorMessage}" },
                finish_reason = "stop",
            },
        },
    };

    public static object Completion(
        string requestId,
        string model,
        object responseMessage,
        string finishReason,
        int promptTokens,
        int evalTokens,
        int kvCacheReusedTokens) => new
        {
            id = requestId,
            @object = CompletionObject,
            created = UnixNow(),
            model,
            choices = new object[]
        {
            new
            {
                index = 0,
                message = responseMessage,
                finish_reason = finishReason,
            },
        },
            usage = BuildUsage(promptTokens, evalTokens, kvCacheReusedTokens),
        };

    // A non-streamed reply carries the reasoning as `reasoning_content`, the field the streamed
    // deltas above use and that OpenAI-compatible clients (and llama.cpp, vLLM) read from a
    // complete message. `thinking` is the same text under the name this route used before,
    // kept for clients that already read it. Both are omitted when there is no reasoning.
    public static object ParsedAssistantMessage(
        string content,
        string? thinking,
        IReadOnlyList<ToolCall>? toolCalls)
    {
        return new
        {
            role = "assistant",
            content = content ?? "",
            reasoning_content = thinking,
            thinking,
            tool_calls = BuildToolCalls(toolCalls),
        };
    }

    /// <summary>A spoken reply's message (OpenAI's audio output): no <c>content</c>, its text being
    /// <c>audio.transcript</c>; the reasoning and tool calls as a text reply's. <paramref name="audio"/> is null when the
    /// reply has no content to speak (only tool calls).</summary>
    public static object SpokenAssistantMessage(string? thinking, IReadOnlyList<ToolCall>? toolCalls, object? audio) => new
    {
        role = "assistant",
        content = (string?)null,
        reasoning_content = thinking,
        thinking,
        tool_calls = BuildToolCalls(toolCalls),
        audio,
    };

    public static object PlainAssistantMessage(string content) => new
    {
        role = "assistant",
        content,
    };

    public static object StructuredAssistantMessage(string normalizedContent) => new
    {
        role = "assistant",
        content = normalizedContent,
    };

    public static string NewToolCallId() => $"call_{Guid.NewGuid():N}"[..24];

    private static IReadOnlyList<object>? BuildToolCalls(IReadOnlyList<ToolCall>? toolCalls)
    {
        if (toolCalls == null || toolCalls.Count == 0)
            return null;

        return toolCalls.Select(tc => (object)new
        {
            id = NewToolCallId(),
            type = "function",
            function = new { name = tc.Name, arguments = ToolCallArgumentsJson.Serialize(tc.Arguments) },
        }).ToArray();
    }

    // Streaming tool-call deltas carry an explicit `index` (the field OpenAI
    // SDKs use to stitch fragments of the same call together) which the
    // non-streaming message shape above omits.
    private static IReadOnlyList<object>? BuildStreamingToolCalls(IReadOnlyList<ToolCall> toolCalls)
    {
        if (toolCalls == null || toolCalls.Count == 0)
            return null;

        return toolCalls.Select(tc => (object)new
        {
            index = tc.Index,
            id = NewToolCallId(),
            type = "function",
            function = new { name = tc.Name, arguments = ToolCallArgumentsJson.Serialize(tc.Arguments) },
        }).ToArray();
    }

    private static long UnixNow() => DateTimeOffset.UtcNow.ToUnixTimeSeconds();

    /// <summary>
    /// Build the OpenAI <c>usage</c> block including the
    /// <c>prompt_tokens_details.cached_tokens</c> extension that callers use to
    /// reason about KV cache hit rates (matches the official OpenAI shape so
    /// SDKs that already parse <c>cached_tokens</c> work unchanged).
    /// </summary>
    private static object BuildUsage(int promptTokens, int evalTokens, int kvCacheReusedTokens) => new
    {
        prompt_tokens = promptTokens,
        completion_tokens = evalTokens,
        total_tokens = promptTokens + evalTokens,
        prompt_tokens_details = new
        {
            cached_tokens = kvCacheReusedTokens,
        },
    };
}
