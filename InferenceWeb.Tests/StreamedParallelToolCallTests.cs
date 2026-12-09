// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// An output parser's Add returns only the tool calls that piece completed. The streaming
// paths of /v1/responses and /api/chat kept the last such list instead of every one, so a
// reply with parallel calls lost all but the last when it was streamed (the non-streamed
// reply, and Chat Completions, kept them all).
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Responses;

namespace InferenceWeb.Tests;

public sealed class StreamedParallelToolCallTests : IDisposable
{
    private const string Tool =
        "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Current weather\"," +
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}";
    private const string FlatTool =
        "{\"type\":\"function\",\"name\":\"get_weather\",\"description\":\"Current weather\"," +
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}";

    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-parallel-calls-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;

    public StreamedParallelToolCallTests()
    {
        Directory.CreateDirectory(_root);
        _model = Path.Combine(_root, "probe.gguf");
        BackendFailureWarmupTests.WriteProbeGguf(_model);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Responses_ReturnsEveryParallelCall(bool stream)
    {
        string request = "{\"model\":\"probe\",\"input\":\"Weather in both cities?\",\"multi_agent\":false,"
            + "\"tools\":[" + FlatTool + "],\"stream\":" + (stream ? "true" : "false") + "}";
        string body = await Invoke(request, async (svc, options, ctx) =>
        {
            using var store = new InMemoryResponsesStore();
            await new OpenAIResponsesAdapter(svc, options, Uploads(), Registry(), null, Workspaces(),
                NullLoggerFactory.Instance, store).CreateResponseAsync(ctx);
        });

        JsonElement response;
        if (stream)
        {
            JsonElement completed = SseData(body).Last(d => d.GetProperty("type").GetString() == "response.completed");
            response = completed.GetProperty("response");
            int doneCalls = SseData(body).Count(d => d.GetProperty("type").GetString() == "response.output_item.done"
                && d.GetProperty("item").GetProperty("type").GetString() == "function_call");
            Assert.Equal(2, doneCalls);
        }
        else
            response = JsonDocument.Parse(body).RootElement;

        string[] cities = response.GetProperty("output").EnumerateArray()
            .Where(i => i.GetProperty("type").GetString() == "function_call")
            .Select(i => JsonDocument.Parse(i.GetProperty("arguments").GetString()!).RootElement.GetProperty("city").GetString()!)
            .ToArray();
        Assert.Equal(new[] { "Paris", "Rome" }, cities);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task OllamaChat_ReturnsEveryParallelCall(bool stream)
    {
        string request = "{\"model\":\"probe\",\"messages\":[{\"role\":\"user\",\"content\":\"Weather in both cities?\"}],"
            + "\"multi_agent\":false,\"tools\":[" + Tool + "],\"stream\":" + (stream ? "true" : "false") + "}";
        string body = await Invoke(request, (svc, options, ctx) =>
            new OllamaAdapter(svc, options, Uploads(), Registry(), null, Workspaces(), NullLoggerFactory.Instance).ChatAsync(ctx));

        var calls = new List<string>();
        foreach (string line in body.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            using JsonDocument doc = JsonDocument.Parse(line);
            if (doc.RootElement.TryGetProperty("message", out JsonElement message)
                && message.TryGetProperty("tool_calls", out JsonElement toolCalls) && toolCalls.ValueKind == JsonValueKind.Array)
                calls.AddRange(toolCalls.EnumerateArray().Select(c =>
                    c.GetProperty("function").GetProperty("arguments").GetProperty("city").GetString()!));
        }
        Assert.Equal(new[] { "Paris", "Rome" }, calls);
    }

    [Fact]
    public async Task ChatCompletions_StreamsEveryParallelCall()
    {
        string request = "{\"model\":\"probe\",\"messages\":[{\"role\":\"user\",\"content\":\"Weather in both cities?\"}],"
            + "\"multi_agent\":false,\"tools\":[" + Tool + "],\"stream\":true}";
        string body = await Invoke(request, (svc, options, ctx) =>
            new OpenAIChatAdapter(svc, options, Uploads(), Registry(), null, Workspaces(), NullLoggerFactory.Instance)
                .ChatCompletionsAsync(ctx));

        var arguments = new Dictionary<int, StringBuilder>();
        string? finish = null;
        foreach (JsonElement chunk in SseData(body))
        {
            if (!chunk.TryGetProperty("choices", out JsonElement choices) || choices.GetArrayLength() == 0)
                continue;
            JsonElement choice = choices[0];
            if (choice.TryGetProperty("finish_reason", out JsonElement f) && f.ValueKind == JsonValueKind.String)
                finish = f.GetString();
            if (!choice.GetProperty("delta").TryGetProperty("tool_calls", out JsonElement calls))
                continue;
            foreach (JsonElement call in calls.EnumerateArray())
            {
                int index = call.GetProperty("index").GetInt32();
                if (!arguments.TryGetValue(index, out StringBuilder? sb))
                    arguments[index] = sb = new StringBuilder();
                if (call.GetProperty("function").TryGetProperty("arguments", out JsonElement a))
                    sb.Append(a.GetString());
            }
        }
        Assert.Equal("tool_calls", finish);
        Assert.Equal(new[] { "Paris", "Rome" }, arguments.OrderBy(kv => kv.Key)
            .Select(kv => JsonDocument.Parse(kv.Value.ToString()).RootElement.GetProperty("city").GetString()));
    }

    private static List<JsonElement> SseData(string sse)
    {
        var data = new List<JsonElement>();
        foreach (string line in sse.Split('\n'))
        {
            if (!line.StartsWith("data: ", StringComparison.Ordinal) || line == "data: [DONE]")
                continue;
            using JsonDocument doc = JsonDocument.Parse(line.Substring(6));
            data.Add(doc.RootElement.Clone());
        }
        return data;
    }

    private async Task<string> Invoke(string request, Func<ModelService, ServerHostingOptions, HttpContext, Task> call)
    {
        var context = new DefaultHttpContext();
        context.Request.Body = new MemoryStream(Encoding.UTF8.GetBytes(request));
        context.Request.ContentType = "application/json";
        context.Response.Body = new MemoryStream();
        ServerHostingOptions options = ServerOptionsBuilder.Build(
            new[] { "--model", _model, "--backend", "cpu", "--max-tokens", "400", "--no-skills" }, _root);
        using (var service = new ModelService(NullLogger<ModelService>.Instance,
                   (path, _, _, _) => new AnthropicMessagesApiTests.ScriptModel(path)))
        {
            service.EngineHost.SchedulerConfigOverride = new SchedulerConfig
            {
                BlockSize = 16, NumBlocks = 2_048, MaxNumRunningSequences = 2,
                MaxNumBatchedTokens = 4_096, MaxPrefillChunkSize = 4_096, SoloPrefillChunkSize = 4_096,
                EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
            };
            service.LoadModel(_model, null, options.DefaultBackend);
            await call(service, options, context);
        }
        context.Response.Body.Position = 0;
        return await new StreamReader(context.Response.Body).ReadToEndAsync();
    }

    private static SkillRegistry Registry() => new(new SkillRegistryOptions { Roots = Array.Empty<string>() });

    private UploadStoragePolicy Uploads() => new(Path.Combine(_root, "uploads"));

    private SessionWorkspaceManager Workspaces() => new(Path.Combine(_root, "workspaces"));
}
