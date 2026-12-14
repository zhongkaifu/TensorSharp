// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// `timings_per_token` on /v1/chat/completions: llama.cpp's server and Magnitude attach the generation's timings to a
// streamed reply when a request sets it, and the engine-comparison harness reads their decode rate from
// `timings.predicted_per_second` (prefers it over its own stream window). TensorSharp sends the same object on the stream's
// final chunk, measured on the engine's clock the way Magnitude measures it; a request that does not set the field gets
// every chunk as before.
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.ResponseSerializers;

namespace InferenceWeb.Tests;

public sealed class OpenAITimingsWireTests : IDisposable
{
    private const string Answer = "The sum is 391, as asked.";

    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-timings-wire-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;

    public OpenAITimingsWireTests()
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
    [InlineData(true)]
    [InlineData(false)]
    public async Task Streaming_TimingsPerTokenPutsTheGenerationsTimingsOnTheFinalChunk(bool includeUsage)
    {
        List<JsonElement> chunks = SseData(await Chat("\"timings_per_token\":true", stream: true, includeUsage));

        List<JsonElement> timed = chunks.Where(c => c.TryGetProperty("timings", out _)).ToList();
        JsonElement final = Assert.Single(timed);
        Assert.Equal(chunks[^1].GetRawText(), final.GetRawText());
        Assert.Equal("stop", final.GetProperty("choices")[0].GetProperty("finish_reason").GetString());

        JsonElement usage = final.GetProperty("usage");
        JsonElement timings = final.GetProperty("timings");
        int completion = usage.GetProperty("completion_tokens").GetInt32();
        Assert.Equal(Answer.Length, completion);
        Assert.Equal(completion, timings.GetProperty("predicted_n").GetInt32());
        Assert.Equal(usage.GetProperty("prompt_tokens").GetInt32() - timings.GetProperty("cache_n").GetInt32(),
            timings.GetProperty("prompt_n").GetInt32());
        Assert.Equal(usage.GetProperty("prompt_tokens_details").GetProperty("cached_tokens").GetInt32(),
            timings.GetProperty("cache_n").GetInt32());

        double predictedMs = timings.GetProperty("predicted_ms").GetDouble();
        double promptMs = timings.GetProperty("prompt_ms").GetDouble();
        double ttft = timings.GetProperty("time_to_first_token_ms").GetDouble();
        Assert.True(predictedMs > 0, $"predicted_ms {predictedMs}");
        Assert.True(promptMs > 0, $"prompt_ms {promptMs}");
        // The time to first token runs from the request's start, the prompt from its first scheduled step.
        Assert.True(ttft >= promptMs, $"time_to_first_token_ms {ttft} < prompt_ms {promptMs}");
        // Magnitude's decode rate: the tokens after the first (the prompt's step makes the first) over the decode window.
        Assert.Equal((completion - 1) * 1000.0 / predictedMs, timings.GetProperty("predicted_per_second").GetDouble(), 6);
        Assert.Equal(predictedMs / (completion - 1), timings.GetProperty("predicted_per_token_ms").GetDouble(), 6);
        int promptN = timings.GetProperty("prompt_n").GetInt32();
        Assert.Equal(promptN * 1000.0 / promptMs, timings.GetProperty("prompt_per_second").GetDouble(), 6);
        // No drafting, no draft counters.
        Assert.False(timings.TryGetProperty("draft_n", out _));
        Assert.Equal(Answer, Content(chunks));
    }

    [Theory]
    [InlineData("")]
    [InlineData(",\"timings_per_token\":false")]
    [InlineData(",\"timings_per_token\":null")]
    public async Task Streaming_WithoutTimingsPerTokenNoChunkChanges(string field)
    {
        List<JsonElement> chunks = SseData(await Chat("\"max_tokens\":200" + field, stream: true, includeUsage: true));

        Assert.DoesNotContain(chunks, c => c.TryGetProperty("timings", out _));
        // The final chunk as it always was: finish_reason and usage.
        Assert.Equal(new[] { "id", "object", "created", "model", "choices", "usage" },
            chunks[^1].EnumerateObject().Select(p => p.Name).ToArray());
        Assert.Equal(Answer, Content(chunks));
    }

    [Fact]
    public async Task NonStreaming_TimingsPerTokenLeavesTheCompletionAsItWas()
    {
        using JsonDocument doc = JsonDocument.Parse(await Chat("\"timings_per_token\":true", stream: false, includeUsage: false));
        Assert.False(doc.RootElement.TryGetProperty("timings", out _));
        Assert.Equal(Answer, doc.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());
    }

    /// <summary>The object's rates, as Magnitude's timing_values computes them, and the draft counters only for a request
    /// that drafted.</summary>
    [Fact]
    public void TimingsObject_RatesAndDraftCounters()
    {
        var plain = new GenerationTimings(CachedPromptTokens: 100, PromptTokens: 900, PromptMs: 450, TimeToFirstTokenMs: 470,
            PredictedTokens: 8, PredictedMs: 70, DraftTokens: null, AcceptedDraftTokens: null);
        var json = OpenAIResponseFactory.Timings(plain);
        Assert.Equal(100, (int)json["cache_n"]!);
        Assert.Equal(900, (int)json["prompt_n"]!);
        Assert.Equal(0.5, (double)json["prompt_per_token_ms"]!, 9);
        Assert.Equal(2000, (double)json["prompt_per_second"]!, 9);
        Assert.Equal(8, (int)json["predicted_n"]!);
        Assert.Equal(10, (double)json["predicted_per_token_ms"]!, 9);
        Assert.Equal(100, (double)json["predicted_per_second"]!, 9);
        Assert.Equal(470, (double)json["time_to_first_token_ms"]!, 9);
        Assert.False(json.ContainsKey("draft_n"));

        // One token: no decode rate. Nothing computed for the prompt: no prompt rate.
        var one = plain with { PredictedTokens = 1, PredictedMs = 0, PromptTokens = 0 };
        var oneJson = OpenAIResponseFactory.Timings(one);
        Assert.Equal(0, (double)oneJson["predicted_per_second"]!);
        Assert.Equal(0, (double)oneJson["prompt_per_second"]!);

        var drafted = plain with { DraftTokens = 12, AcceptedDraftTokens = 9 };
        var draftedJson = OpenAIResponseFactory.Timings(drafted);
        Assert.Equal(12, (long)draftedJson["draft_n"]!);
        Assert.Equal(9, (long)draftedJson["draft_n_accepted"]!);

        object chunk = OpenAIResponseFactory.EndChunk("chatcmpl-x", "m", "stop", 10, 8, 0);
        Assert.Same(chunk, OpenAIResponseFactory.WithTimings(chunk, null));
    }

    // ---------------------------------------------------------------- surfaces

    private Task<string> Chat(string fields, bool stream, bool includeUsage)
    {
        string request = "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23?\"}],"
            + "\"think\":false,\"multi_agent\":false,\"stream\":" + (stream ? "true" : "false")
            + (includeUsage ? ",\"stream_options\":{\"include_usage\":true}" : "") + "," + fields + "}";
        return Invoke(request);
    }

    private static string Content(List<JsonElement> chunks)
    {
        var content = new StringBuilder();
        foreach (JsonElement data in chunks)
        {
            if (!data.TryGetProperty("choices", out JsonElement choices) || choices.GetArrayLength() == 0)
                continue;
            if (choices[0].GetProperty("delta").TryGetProperty("content", out JsonElement c) && c.ValueKind == JsonValueKind.String)
                content.Append(c.GetString());
        }
        return content.ToString();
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

    private async Task<string> Invoke(string request)
    {
        var context = new DefaultHttpContext();
        context.Request.Body = new MemoryStream(Encoding.UTF8.GetBytes(request));
        context.Request.ContentType = "application/json";
        context.Response.Body = new MemoryStream();
        ServerHostingOptions options = ServerOptionsBuilder.Build(
            new[] { "--model", _model, "--backend", "cpu", "--max-tokens", "400", "--no-skills" }, _root);
        using (var service = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => new AnswerScriptModel(path)))
        {
            service.EngineHost.SchedulerConfigOverride = new SchedulerConfig
            {
                BlockSize = 16, NumBlocks = 2_048, MaxNumRunningSequences = 2,
                MaxNumBatchedTokens = 4_096, MaxPrefillChunkSize = 4_096, SoloPrefillChunkSize = 4_096,
                EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
            };
            service.LoadModel(_model, null, options.DefaultBackend);
            await new OpenAIChatAdapter(service, options, new UploadStoragePolicy(Path.Combine(_root, "uploads")),
                new SkillRegistry(new SkillRegistryOptions { Roots = Array.Empty<string>() }), null,
                new SessionWorkspaceManager(Path.Combine(_root, "workspaces")), NullLoggerFactory.Instance).ChatCompletionsAsync(context);
        }
        context.Response.Body.Position = 0;
        return await new StreamReader(context.Response.Body).ReadToEndAsync();
    }

    // ---------------------------------------------------------------- the model

    /// <summary>A qwen35 model without a GGUF template that writes <see cref="Answer"/>, one character per token, after the
    /// generation prompt, then ends the sequence.</summary>
    private sealed class AnswerScriptModel : ModelBase
    {
        private const string AssistantMarker = "<|im_start|>assistant\n";
        private const string ThinkingOff = "<think>\n\n</think>\n\n";
        private readonly StringBuilder _seen = new();

        public AnswerScriptModel(string path) : base(path, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = "qwen35", VocabSize = 128, NumLayers = 1 };
            Tokenizer = new CharTokenizer();
            _maxContextLength = 32_768;
        }

        public override bool SupportsKVStateSnapshot => true;
        public override bool SupportsCrossSequenceKvReuse => false;
        public override string KVStateFingerprint => "timings-wire";
        public override long ComputeKVBlockByteSize(int tokenCount) => 4L * tokenCount;
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination) => true;
        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source) => true;

        protected override float[] ForwardCore(int[] tokens)
        {
            foreach (int token in tokens)
                _seen.Append((char)token);
            var logits = new float[128];
            logits[Next()] = 10;
            // A step that takes time, so the decode window is measurable.
            Thread.Sleep(1);
            return logits;
        }

        private int Next()
        {
            string seen = _seen.ToString();
            int start = seen.LastIndexOf(AssistantMarker, StringComparison.Ordinal);
            if (start < 0)
                return 1;
            start += AssistantMarker.Length;
            if (seen.AsSpan(start).StartsWith(ThinkingOff))
                start += ThinkingOff.Length;
            int at = seen.Length - start;
            return at < Answer.Length ? Answer[at] : 1;
        }

        protected override void ResetKVCacheCore() => _seen.Clear();
    }

    /// <summary>One token per character; token 1 ends the sequence.</summary>
    private sealed class CharTokenizer : ITokenizer
    {
        public string[] Vocab => Enumerable.Range(0, 128).Select(i => ((char)i).ToString()).ToArray();
        public int VocabSize => 128;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { 1 };
        public bool IsEos(int id) => id == 1;
        public int LookupToken(string token) => -1;
        public List<int> Encode(string text, bool addSpecial = true) => text.Select(c => c < 128 ? (int)c : '?').ToList();
        public string Decode(List<int> tokens) => new(tokens.Select(id => (char)id).ToArray());
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.Add((byte)token);
    }
}
