// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The Anthropic Messages API surface (POST /v1/messages, /v1/messages/count_tokens, and the
// Anthropic shape of GET /v1/models): the request parsers, and the adapter end to end against a
// scripted qwen35 model that reasons when its prompt opens the think block, calls a tool when the
// prompt offers one, and answers a tool result by quoting it. So a reply says which prompt the
// request rendered, without a real model.
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.RequestParsers;

namespace InferenceWeb.Tests;

public sealed class AnthropicMessagesApiTests : IDisposable
{
    private const string Reasoning = "Seventeen times twenty is 340, plus 51.";
    private const string Answer = "17 * 23 = 391.";
    private const string WeatherTool =
        "{\"name\":\"get_weather\",\"description\":\"Current weather\",\"input_schema\":{\"type\":\"object\"," +
        "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}";

    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-anthropic-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;

    public AnthropicMessagesApiTests()
    {
        Directory.CreateDirectory(Path.Combine(_root, "uploads"));
        _model = Path.Combine(_root, "probe.gguf");
        BackendFailureWarmupTests.WriteProbeGguf(_model);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ }
    }

    // ---------------------------------------------------------------- request parsing

    [Fact]
    public void Parse_SystemBlocksJoinIntoOneSystemMessage()
    {
        List<ChatMessage> messages = Parse("""[{"role":"user","content":"Hi"}]""",
            """[{"type":"text","text":"You are terse."},{"type":"text","text":"Answer in English.","cache_control":{"type":"ephemeral"}}]""");

        Assert.Equal(new[] { "system", "user" }, messages.Select(m => m.Role));
        Assert.Equal("You are terse.\nAnswer in English.", messages[0].Content);
        Assert.Equal("Hi", messages[1].Content);
    }

    [Fact]
    public void Parse_ToolUseAndToolResultBecomeACallAndItsToolMessage()
    {
        List<ChatMessage> messages = Parse("""
        [
          {"role":"user","content":"Weather in Paris?"},
          {"role":"assistant","content":[
            {"type":"thinking","thinking":"I should look it up.","signature":"sig"},
            {"type":"text","text":"Checking."},
            {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris","days":2}},
            {"type":"tool_use","id":"toolu_2","name":"get_weather","input":{"city":"Rome"}}]},
          {"role":"user","content":[
            {"type":"text","text":"Here you go."},
            {"type":"tool_result","tool_use_id":"toolu_1","content":"Sunny"},
            {"type":"tool_result","tool_use_id":"toolu_2","is_error":true,"content":[{"type":"text","text":"timeout"}]}]}
        ]
        """);

        Assert.Equal(new[] { "user", "assistant", "tool", "tool", "user" }, messages.Select(m => m.Role));
        ChatMessage assistant = messages[1];
        Assert.Equal("Checking.", assistant.Content);
        Assert.Equal("I should look it up.", assistant.Thinking);
        Assert.Equal(2, assistant.ToolCalls!.Count);
        Assert.Equal("toolu_1", assistant.ToolCalls[0].Id);
        Assert.Equal("get_weather", assistant.ToolCalls[0].Name);
        Assert.Equal("Paris", assistant.ToolCalls[0].Arguments["city"]?.ToString());
        Assert.Equal(1, assistant.ToolCalls[1].Index);

        // The results come first (the API requires them first in the turn), then the rest of the turn.
        Assert.Equal("toolu_1", messages[2].ToolCallId);
        Assert.Equal("Sunny", messages[2].Content);
        Assert.Equal("toolu_2", messages[3].ToolCallId);
        Assert.StartsWith("Error: ", messages[3].Content);
        Assert.Contains("timeout", messages[3].Content);
        Assert.Equal("Here you go.", messages[4].Content);
    }

    [Fact]
    public void Parse_ATurnOfOnlyToolResultsAddsNoEmptyUserMessage()
    {
        List<ChatMessage> messages = Parse("""
        [
          {"role":"user","content":"Go"},
          {"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"run","input":{}}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"ok"}]}
        ]
        """);

        Assert.Equal(new[] { "user", "assistant", "tool" }, messages.Select(m => m.Role));
    }

    [Fact]
    public void Parse_Base64ImageIsStoredAndBadBase64IsAClientError()
    {
        string png = Convert.ToBase64String(new byte[] { 0x89, 0x50, 0x4E, 0x47, 1, 2, 3, 4 });
        List<ChatMessage> messages = Parse("""
        [{"role":"user","content":[
          {"type":"image","source":{"type":"base64","media_type":"image/png","data":"PNG"}},
          {"type":"image","source":{"type":"url","url":"https://example.com/a.png"}},
          {"type":"text","text":"What is this?"}]}]
        """.Replace("PNG", png));

        ChatMessage user = Assert.Single(messages);
        string path = Assert.Single(user.ImagePaths!);
        Assert.True(File.Exists(path));
        Assert.Equal("What is this?", user.Content);

        var ex = Assert.Throws<JsonException>(() => Parse("""
            [{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"not base64!"}}]}]
            """));
        Assert.Contains("messages.0.content.0.source.data", ex.Message);
    }

    [Fact]
    public void Parse_TextDocumentIsReadIntoTheMessage()
    {
        List<ChatMessage> messages = Parse("""
        [{"role":"user","content":[
          {"type":"document","title":"Notes","source":{"type":"text","media_type":"text/plain","data":"The code is 4242."}},
          {"type":"text","text":"What is the code?"}]}]
        """);

        string content = Assert.Single(messages).Content!;
        Assert.Contains("Notes", content);
        Assert.Contains("The code is 4242.", content);
        Assert.EndsWith("What is the code?", content);
    }

    [Theory]
    [InlineData("""[{"role":"user"}]""", "messages.0.content")]
    [InlineData("""[{"role":"robot","content":"x"}]""", "messages.0.role")]
    [InlineData("""[{"role":"user","content":[{"type":"tool_use","id":"t","name":"n","input":{}}]}]""", "tool_use")]
    [InlineData("""[{"role":"assistant","content":[{"type":"tool_result","tool_use_id":"t","content":"x"}]}]""", "tool_result")]
    [InlineData("""[{"role":"user","content":[{"text":"no type"}]}]""", "messages.0.content.0.type")]
    public void Parse_MalformedMessagesAreClientErrors(string messages, string mentions)
    {
        var ex = Assert.Throws<JsonException>(() => Parse(messages));
        Assert.Contains(mentions, ex.Message);
    }

    [Fact]
    public void Parse_UnreadableBlocksAreSkipped()
    {
        List<ChatMessage> messages = Parse("""
        [{"role":"assistant","content":[{"type":"redacted_thinking","data":"xyz"},{"type":"text","text":"Hi"}]},
         {"role":"user","content":[{"type":"server_tool_use","id":"s","name":"web_search","input":{}},{"type":"text","text":"Thanks"}]}]
        """);

        Assert.Equal(new[] { "Hi", "Thanks" }, messages.Select(m => m.Content));
        Assert.All(messages, m => Assert.Null(m.Thinking));
    }

    [Fact]
    public void Tools_CustomToolsAreReadAndAnthropicServerToolsSkipped()
    {
        using JsonDocument doc = JsonDocument.Parse("{\"tools\":[" + WeatherTool + "," +
            "{\"type\":\"custom\",\"name\":\"lookup\",\"input_schema\":{\"type\":\"object\",\"properties\":{}}}," +
            "{\"type\":\"web_search_20250305\",\"name\":\"web_search\"}," +
            "{\"type\":\"bash_20250124\",\"name\":\"bash\"}]}");

        List<ToolFunction>? tools = ToolFunctionParser.ParseAnthropic(doc.RootElement, out List<string> skipped);

        Assert.Equal(new[] { "get_weather", "lookup" }, tools!.Select(t => t.Name));
        Assert.Equal("Current weather", tools[0].Description);
        Assert.Contains("city", tools[0].ParametersSchemaJson);
        Assert.Equal(new[] { "web_search", "bash" }, skipped);
    }

    [Fact]
    public void Sampling_ReadsAnthropicFieldsAndStopSequences()
    {
        using JsonDocument doc = JsonDocument.Parse(
            """{"temperature":0.2,"top_p":0.9,"top_k":7,"stop_sequences":["END","###"]}""");

        SamplingConfig config = SamplingConfigParser.ParseAnthropic(doc.RootElement, null);

        Assert.Equal(0.2f, config.Temperature, 3);
        Assert.Equal(0.9f, config.TopP, 3);
        Assert.Equal(7, config.TopK);
        Assert.Equal(new[] { "END", "###" }, config.StopSequences);
    }

    [Theory]
    [InlineData("max_tokens", false, null, "max_tokens")]
    [InlineData("max_tokens", true, null, "max_tokens")]
    [InlineData("thinking_budget", false, null, "max_tokens")]
    [InlineData("repetition", false, null, "max_tokens")]
    [InlineData("stop", true, null, "tool_use")]
    [InlineData("stop", false, null, "end_turn")]
    [InlineData("stop_sequence", false, "###", "stop_sequence")]
    [InlineData(null, false, null, "end_turn")]
    public void StopReason_MapsThePipelinesFinish(string? finish, bool tools, string? stop, string expected)
        => Assert.Equal(expected, FinishReasonMapper.ToAnthropicStopReason(finish, tools, stop));

    [Fact]
    public void StopSequenceStream_ReportsWhichSequenceMatched()
    {
        var stream = StopSequenceStream.For(new[] { "world", "lo w" })!;
        string sent = stream.Append("hel") + stream.Append("lo world");

        Assert.True(stream.Matched);
        Assert.Equal("lo w", stream.MatchedSequence); // the earliest match wins
        Assert.Equal("hel", sent);
    }

    // ---------------------------------------------------------------- POST /v1/messages

    [Fact]
    public async Task Messages_NonStreaming_ReturnsAMessageObject()
    {
        (int status, string body) = await Messages("\"stream\":false");

        Assert.Equal(200, status);
        using JsonDocument doc = JsonDocument.Parse(body);
        JsonElement root = doc.RootElement;
        Assert.StartsWith("msg_", root.GetProperty("id").GetString());
        Assert.Equal("message", root.GetProperty("type").GetString());
        Assert.Equal("assistant", root.GetProperty("role").GetString());
        Assert.Equal("probe", root.GetProperty("model").GetString());
        JsonElement block = Assert.Single(root.GetProperty("content").EnumerateArray());
        Assert.Equal("text", block.GetProperty("type").GetString());
        Assert.Equal(Answer, block.GetProperty("text").GetString());
        Assert.Equal("end_turn", root.GetProperty("stop_reason").GetString());
        Assert.Equal(JsonValueKind.Null, root.GetProperty("stop_sequence").ValueKind);
        JsonElement usage = root.GetProperty("usage");
        Assert.True(usage.GetProperty("input_tokens").GetInt32() > 0);
        Assert.Equal(Answer.Length, usage.GetProperty("output_tokens").GetInt32());
        Assert.Equal(0, usage.GetProperty("cache_read_input_tokens").GetInt32());
    }

    [Fact]
    public async Task Messages_ThinkingEnabled_ReturnsAThinkingBlockBeforeTheText()
    {
        (_, string body) = await Messages("\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":1024}");

        using JsonDocument doc = JsonDocument.Parse(body);
        JsonElement[] content = doc.RootElement.GetProperty("content").EnumerateArray().ToArray();
        Assert.Equal(2, content.Length);
        Assert.Equal("thinking", content[0].GetProperty("type").GetString());
        Assert.Equal(Reasoning, content[0].GetProperty("thinking").GetString());
        Assert.False(string.IsNullOrEmpty(content[0].GetProperty("signature").GetString()));
        Assert.Equal("text", content[1].GetProperty("type").GetString());
        Assert.Equal(Answer, content[1].GetProperty("text").GetString());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Messages_Streaming_SendsAnthropicsEventSequence(bool loop)
    {
        (int status, string body) = await Messages("\"stream\":true,\"thinking\":{\"type\":\"adaptive\"}", loop: loop);

        Assert.Equal(200, status);
        List<(string Name, JsonElement Data)> events = Events(body);
        string[] names = events.Select(e => e.Name).Where(n => n != "ping").ToArray();
        Assert.Equal("message_start", names[0]);
        Assert.Equal("message_stop", names[^1]);
        Assert.Equal("message_delta", names[^2]);
        Assert.All(events, e => Assert.Equal(e.Name, e.Data.GetProperty("type").GetString()));

        JsonElement start = events[0].Data.GetProperty("message");
        Assert.Equal("assistant", start.GetProperty("role").GetString());
        Assert.Empty(start.GetProperty("content").EnumerateArray());
        Assert.Equal(JsonValueKind.Null, start.GetProperty("stop_reason").ValueKind);

        // Block 0 is the thinking (deltas, then its signature), block 1 the text.
        var blocks = events.Where(e => e.Name == "content_block_start").Select(e => e.Data).ToArray();
        Assert.Equal(2, blocks.Length);
        Assert.Equal("thinking", blocks[0].GetProperty("content_block").GetProperty("type").GetString());
        Assert.Equal("text", blocks[1].GetProperty("content_block").GetProperty("type").GetString());
        // Streamed reasoning cannot take back the line break before </think> (the non-streamed block is trimmed).
        Assert.Equal(Reasoning, Deltas(events, 0, "thinking_delta", "thinking").TrimEnd());
        Assert.Equal(Answer, Deltas(events, 1, "text_delta", "text"));
        Assert.Single(events, e => e.Name == "content_block_delta"
            && e.Data.GetProperty("delta").GetProperty("type").GetString() == "signature_delta");
        Assert.Equal(2, events.Count(e => e.Name == "content_block_stop"));

        // Each block closes before the next opens.
        int stop0 = events.FindIndex(e => e.Name == "content_block_stop" && e.Data.GetProperty("index").GetInt32() == 0);
        int start1 = events.FindIndex(e => e.Name == "content_block_start" && e.Data.GetProperty("index").GetInt32() == 1);
        Assert.True(stop0 < start1);

        JsonElement delta = events[^2].Data;
        Assert.Equal("end_turn", delta.GetProperty("delta").GetProperty("stop_reason").GetString());
        Assert.True(delta.GetProperty("usage").GetProperty("output_tokens").GetInt32() > Answer.Length);
        Assert.True(delta.GetProperty("usage").GetProperty("input_tokens").GetInt32() > 0);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Messages_ToolCall_IsAToolUseBlock(bool stream)
    {
        (_, string body) = await Messages("\"stream\":" + (stream ? "true" : "false") + ",\"tools\":[" + WeatherTool + "]",
            question: "Weather in Paris?");

        if (!stream)
        {
            using JsonDocument doc = JsonDocument.Parse(body);
            Assert.Equal("tool_use", doc.RootElement.GetProperty("stop_reason").GetString());
            JsonElement call = Assert.Single(doc.RootElement.GetProperty("content").EnumerateArray(),
                b => b.GetProperty("type").GetString() == "tool_use");
            Assert.StartsWith("toolu_", call.GetProperty("id").GetString());
            Assert.Equal("get_weather", call.GetProperty("name").GetString());
            Assert.Equal("Paris", call.GetProperty("input").GetProperty("city").GetString());
            return;
        }

        List<(string Name, JsonElement Data)> events = Events(body);
        JsonElement started = Assert.Single(events, e => e.Name == "content_block_start"
            && e.Data.GetProperty("content_block").GetProperty("type").GetString() == "tool_use").Data;
        int index = started.GetProperty("index").GetInt32();
        Assert.Equal("get_weather", started.GetProperty("content_block").GetProperty("name").GetString());
        using JsonDocument input = JsonDocument.Parse(Deltas(events, index, "input_json_delta", "partial_json"));
        Assert.Equal("Paris", input.RootElement.GetProperty("city").GetString());
        Assert.Equal("tool_use", events.Single(e => e.Name == "message_delta").Data
            .GetProperty("delta").GetProperty("stop_reason").GetString());
    }

    [Theory]
    [InlineData(false, 2)]
    [InlineData(true, 2)]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    public async Task Messages_ParallelToolCalls_AreAllReturnedUnlessDisabled(bool stream, int expected)
    {
        string choice = expected == 1 ? ",\"tool_choice\":{\"type\":\"auto\",\"disable_parallel_tool_use\":true}" : "";
        (_, string body) = await Messages("\"stream\":" + (stream ? "true" : "false") + ",\"tools\":[" + WeatherTool + "]" + choice,
            question: "Weather in both cities?", maxTokens: 400);

        string[] cities;
        if (stream)
        {
            List<(string Name, JsonElement Data)> events = Events(body);
            cities = events.Where(e => e.Name == "content_block_start"
                    && e.Data.GetProperty("content_block").GetProperty("type").GetString() == "tool_use")
                .Select(e => JsonDocument.Parse(Deltas(events, e.Data.GetProperty("index").GetInt32(), "input_json_delta", "partial_json"))
                    .RootElement.GetProperty("city").GetString()!)
                .ToArray();
        }
        else
        {
            using JsonDocument doc = JsonDocument.Parse(body);
            cities = doc.RootElement.GetProperty("content").EnumerateArray()
                .Where(b => b.GetProperty("type").GetString() == "tool_use")
                .Select(b => b.GetProperty("input").GetProperty("city").GetString()!)
                .ToArray();
        }
        Assert.Equal(new[] { "Paris", "Rome" }.Take(expected), cities);
    }

    [Fact]
    public async Task Messages_ToolResultReachesTheModel()
    {
        const string messages = """
        [{"role":"user","content":"Weather in Paris?"},
         {"role":"assistant","content":[{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{"city":"Paris"}}]},
         {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_01","content":"Sunny, 21 C"}]}]
        """;
        (_, string body) = await Messages("\"tools\":[" + WeatherTool + "]", messagesJson: messages);

        using JsonDocument doc = JsonDocument.Parse(body);
        Assert.Equal("end_turn", doc.RootElement.GetProperty("stop_reason").GetString());
        Assert.Equal("Tool said: Sunny, 21 C", doc.RootElement.GetProperty("content")[0].GetProperty("text").GetString());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Messages_StopSequence_EndsTheTextAndIsReported(bool stream)
    {
        (_, string body) = await Messages("\"stream\":" + (stream ? "true" : "false") + ",\"stop_sequences\":[\"zzz\",\"391\"]");

        string text, stopReason, stopSequence;
        if (stream)
        {
            List<(string Name, JsonElement Data)> events = Events(body);
            text = Deltas(events, 0, "text_delta", "text");
            JsonElement delta = events.Single(e => e.Name == "message_delta").Data.GetProperty("delta");
            stopReason = delta.GetProperty("stop_reason").GetString()!;
            stopSequence = delta.GetProperty("stop_sequence").GetString()!;
        }
        else
        {
            using JsonDocument doc = JsonDocument.Parse(body);
            text = doc.RootElement.GetProperty("content")[0].GetProperty("text").GetString()!;
            stopReason = doc.RootElement.GetProperty("stop_reason").GetString()!;
            stopSequence = doc.RootElement.GetProperty("stop_sequence").GetString()!;
        }
        Assert.Equal("17 * 23 = ", text);
        Assert.Equal("stop_sequence", stopReason);
        Assert.Equal("391", stopSequence);
    }

    [Fact]
    public async Task Messages_MaxTokens_StopsWithMaxTokens()
    {
        (_, string body) = await Messages("\"max_tokens\":5", maxTokens: null);

        using JsonDocument doc = JsonDocument.Parse(body);
        Assert.Equal("max_tokens", doc.RootElement.GetProperty("stop_reason").GetString());
        Assert.Equal("17 * ", doc.RootElement.GetProperty("content")[0].GetProperty("text").GetString());
        Assert.Equal(5, doc.RootElement.GetProperty("usage").GetProperty("output_tokens").GetInt32());
    }

    [Theory]
    [InlineData("\"max_tokens\":0", 400, "invalid_request_error", "max_tokens")]
    [InlineData("\"max_tokens\":\"many\"", 400, "invalid_request_error", "max_tokens")]
    [InlineData("\"stop_sequences\":\"END\"", 400, "invalid_request_error", "stop_sequences")]
    [InlineData("\"thinking\":{\"type\":\"sometimes\"}", 400, "invalid_request_error", "thinking.type")]
    [InlineData("\"tool_choice\":{\"type\":\"tool\",\"name\":\"nope\"},\"tools\":[" + WeatherTool + "]", 400, "invalid_request_error", "nope")]
    [InlineData("\"tool_choice\":{\"type\":\"any\"}", 400, "invalid_request_error", "tool_choice")]
    public async Task Messages_InvalidFieldsAreAnthropicErrors(string fields, int status, string type, string mentions)
    {
        (int code, string body) = await Messages(fields, maxTokens: fields.StartsWith("\"max_tokens\"") ? null : 100);

        Assert.Equal(status, code);
        AssertError(body, type, mentions);
    }

    [Fact]
    public async Task Messages_AnotherModelNameIsNotFound()
    {
        (int code, string body) = await Messages("", model: "claude-sonnet-4-5");

        Assert.Equal(404, code);
        AssertError(body, "not_found_error", "claude-sonnet-4-5");
    }

    [Fact]
    public async Task Messages_AnAssistantPrefillIsRefused()
    {
        const string messages = """[{"role":"user","content":"Count to 3."},{"role":"assistant","content":"1, 2,"}]""";
        (int code, string body) = await Messages("", messagesJson: messages);

        Assert.Equal(400, code);
        AssertError(body, "invalid_request_error", "Prefilling");
    }

    [Fact]
    public async Task Messages_AnEmptyFinalAssistantMessageIsDropped()
    {
        const string messages = """[{"role":"user","content":"What is 17 * 23?"},{"role":"assistant","content":""}]""";
        (int code, string body) = await Messages("", messagesJson: messages);

        Assert.Equal(200, code);
        using JsonDocument doc = JsonDocument.Parse(body);
        Assert.Equal(Answer, doc.RootElement.GetProperty("content")[0].GetProperty("text").GetString());
    }

    [Fact]
    public async Task Messages_UnreadableBodyIsAnAnthropicError()
    {
        (int code, string body) = await Call("{ not json", a => a.MessagesAsync);

        Assert.Equal(400, code);
        AssertError(body, "invalid_request_error", "");
    }

    // ---------------------------------------------------------------- count_tokens

    [Fact]
    public async Task CountTokens_MatchesThePromptTheMessageIsCharged()
    {
        string request = Request("", maxTokens: null, tools: "[" + WeatherTool + "]");
        (int code, string counted) = await Call(request, a => a.CountTokensAsync);
        (_, string answered) = await Call(Request("\"tools\":[" + WeatherTool + "]"), a => a.MessagesAsync);

        Assert.Equal(200, code);
        using JsonDocument count = JsonDocument.Parse(counted);
        using JsonDocument message = JsonDocument.Parse(answered);
        int inputTokens = count.RootElement.GetProperty("input_tokens").GetInt32();
        Assert.True(inputTokens > 0);
        Assert.Equal(message.RootElement.GetProperty("usage").GetProperty("input_tokens").GetInt32(), inputTokens);
    }

    [Fact]
    public async Task CountTokens_RejectsMissingMessages()
    {
        (int code, string body) = await Call("{\"model\":\"probe\"}", a => a.CountTokensAsync);

        Assert.Equal(400, code);
        AssertError(body, "invalid_request_error", "messages");
    }

    // ---------------------------------------------------------------- models

    [Fact]
    public async Task Models_ListAndGetUseAnthropicsShape()
    {
        string list = await Result(a => a.ListModels());
        using JsonDocument doc = JsonDocument.Parse(list);
        JsonElement model = Assert.Single(doc.RootElement.GetProperty("data").EnumerateArray());
        Assert.Equal("model", model.GetProperty("type").GetString());
        Assert.Equal("probe", model.GetProperty("id").GetString());
        Assert.True(DateTimeOffset.TryParse(model.GetProperty("created_at").GetString(), out _));
        Assert.False(doc.RootElement.GetProperty("has_more").GetBoolean());
        Assert.Equal("probe", doc.RootElement.GetProperty("first_id").GetString());

        using JsonDocument one = JsonDocument.Parse(await Result(a => a.GetModel("probe.gguf")));
        Assert.Equal("probe", one.RootElement.GetProperty("id").GetString());

        using JsonDocument missing = JsonDocument.Parse(await Result(a => a.GetModel("claude-opus-4")));
        Assert.Equal("not_found_error", missing.RootElement.GetProperty("error").GetProperty("type").GetString());
    }

    [Fact]
    public void AnthropicRequests_AreRecognizedByTheirVersionHeader()
    {
        var ctx = new DefaultHttpContext();
        Assert.False(AnthropicMessagesAdapter.IsAnthropicRequest(ctx.Request));
        ctx.Request.Headers["anthropic-version"] = "2023-06-01";
        Assert.True(AnthropicMessagesAdapter.IsAnthropicRequest(ctx.Request));
    }

    // ---------------------------------------------------------------- helpers

    private List<ChatMessage> Parse(string messages, string? system = null)
    {
        using JsonDocument m = JsonDocument.Parse(messages);
        using JsonDocument? s = system == null ? null : JsonDocument.Parse(system);
        return ChatMessageParser.ParseAnthropic(m.RootElement, s?.RootElement ?? default, Uploads());
    }

    private static void AssertError(string body, string type, string mentions)
    {
        using JsonDocument doc = JsonDocument.Parse(body);
        Assert.Equal("error", doc.RootElement.GetProperty("type").GetString());
        JsonElement error = doc.RootElement.GetProperty("error");
        Assert.Equal(type, error.GetProperty("type").GetString());
        Assert.Contains(mentions, error.GetProperty("message").GetString());
    }

    private static string Request(string fields, string model = "probe", int? maxTokens = 100,
        string question = "What is 17 * 23?", string? messagesJson = null, bool loop = false, string? tools = null)
    {
        var sb = new StringBuilder("{\"model\":\"").Append(model).Append('"');
        if (maxTokens != null)
            sb.Append(",\"max_tokens\":").Append(maxTokens);
        sb.Append(",\"system\":\"You are a helpful assistant.\"");
        sb.Append(",\"messages\":").Append(messagesJson ?? "[{\"role\":\"user\",\"content\":" + JsonSerializer.Serialize(question) + "}]");
        if (tools != null)
            sb.Append(",\"tools\":").Append(tools);
        if (!loop)
            sb.Append(",\"multi_agent\":false");
        if (fields.Length > 0)
            sb.Append(',').Append(fields);
        return sb.Append('}').ToString();
    }

    private Task<(int Status, string Body)> Messages(string fields, string model = "probe", int? maxTokens = 100,
        string question = "What is 17 * 23?", string? messagesJson = null, bool loop = false)
        => Call(Request(fields, model, maxTokens, question, messagesJson, loop), a => a.MessagesAsync);

    private static List<(string Name, JsonElement Data)> Events(string sse)
    {
        var events = new List<(string, JsonElement)>();
        string? name = null;
        foreach (string line in sse.Split('\n'))
        {
            if (line.StartsWith("event: ", StringComparison.Ordinal))
                name = line.Substring(7);
            else if (line.StartsWith("data: ", StringComparison.Ordinal))
            {
                using JsonDocument doc = JsonDocument.Parse(line.Substring(6));
                events.Add((name ?? "", doc.RootElement.Clone()));
                name = null;
            }
        }
        return events;
    }

    private static string Deltas(List<(string Name, JsonElement Data)> events, int index, string type, string field)
    {
        var sb = new StringBuilder();
        foreach ((string name, JsonElement data) in events)
            if (name == "content_block_delta" && data.GetProperty("index").GetInt32() == index
                && data.GetProperty("delta").GetProperty("type").GetString() == type)
                sb.Append(data.GetProperty("delta").GetProperty(field).GetString());
        return sb.ToString();
    }

    private async Task<(int Status, string Body)> Call(string request, Func<AnthropicMessagesAdapter, Func<HttpContext, Task>> pick)
    {
        var context = new DefaultHttpContext();
        context.Request.Body = new MemoryStream(Encoding.UTF8.GetBytes(request));
        context.Request.ContentType = "application/json";
        context.Response.Body = new MemoryStream();
        await WithAdapter(adapter => pick(adapter)(context));
        context.Response.Body.Position = 0;
        return (context.Response.StatusCode, await new StreamReader(context.Response.Body).ReadToEndAsync());
    }

    private async Task<string> Result(Func<AnthropicMessagesAdapter, IResult> pick)
    {
        var context = new DefaultHttpContext
        {
            RequestServices = new ServiceCollection().AddLogging().BuildServiceProvider(),
        };
        context.Response.Body = new MemoryStream();
        await WithAdapter(adapter => pick(adapter).ExecuteAsync(context));
        context.Response.Body.Position = 0;
        return await new StreamReader(context.Response.Body).ReadToEndAsync();
    }

    private async Task WithAdapter(Func<AnthropicMessagesAdapter, Task> call)
    {
        ServerHostingOptions options = ServerOptionsBuilder.Build(
            new[] { "--model", _model, "--backend", "cpu", "--max-tokens", "400", "--no-skills" }, _root);
        using ModelService service = Service();
        service.LoadModel(_model, null, options.DefaultBackend);
        await call(new AnthropicMessagesAdapter(service, options, Uploads(), Registry(), null, Workspaces(),
            NullLoggerFactory.Instance));
    }

    private static ModelService Service()
    {
        var service = new ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => new ScriptModel(path));
        service.EngineHost.SchedulerConfigOverride = new SchedulerConfig
        {
            BlockSize = 16, NumBlocks = 2_048, MaxNumRunningSequences = 2,
            MaxNumBatchedTokens = 4_096, MaxPrefillChunkSize = 4_096, SoloPrefillChunkSize = 4_096,
            EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
        };
        return service;
    }

    private static SkillRegistry Registry() => new(new SkillRegistryOptions { Roots = Array.Empty<string>() });

    private UploadStoragePolicy Uploads() => new(Path.Combine(_root, "uploads"));

    private SessionWorkspaceManager Workspaces() => new(Path.Combine(_root, "workspaces"));

    // ---------------------------------------------------------------- the model

    /// <summary>
    /// A qwen35 model without a GGUF template (the family's own renderer renders the prompt)
    /// that writes one character per token after the generation prompt. Its reply depends on
    /// the prompt: a tool result is quoted back ("Tool said: ..."); an offered tool is called
    /// (twice, for Paris and Rome, when the question says "both"); otherwise it answers. When
    /// the prompt opened the think block it reasons first.
    /// </summary>
    internal sealed class ScriptModel : ModelBase
    {
        private const string AssistantMarker = "<|im_start|>assistant\n";
        private const string ThinkingOn = "<think>\n";
        private const string ThinkingOff = "<think>\n\n</think>\n\n";
        private readonly StringBuilder _seen = new();

        public ScriptModel(string path) : base(path, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = "qwen35", VocabSize = 128, NumLayers = 1 };
            Tokenizer = new CharTokenizer();
            _maxContextLength = 32_768;
        }

        public override bool SupportsKVStateSnapshot => true;
        public override bool SupportsCrossSequenceKvReuse => false;
        public override string KVStateFingerprint => "anthropic-messages-script";
        public override long ComputeKVBlockByteSize(int tokenCount) => 4L * tokenCount;
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination) => true;
        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source) => true;

        internal static string Call(string city) =>
            "<tool_call>\n<function=get_weather>\n<parameter=city>\n" + city + "\n</parameter>\n</function>\n</tool_call>";

        protected override float[] ForwardCore(int[] tokens)
        {
            foreach (int token in tokens)
                _seen.Append((char)token);
            var logits = new float[128];
            logits[Next()] = 10;
            return logits;
        }

        private static string Reply(string prompt)
        {
            const string Open = "<tool_response>\n", Close = "\n</tool_response>";
            int open = prompt.LastIndexOf(Open, StringComparison.Ordinal);
            if (open >= 0)
            {
                int from = open + Open.Length;
                int close = prompt.IndexOf(Close, from, StringComparison.Ordinal);
                return "Tool said: " + prompt.Substring(from, close - from).Trim();
            }
            if (prompt.Contains("<tools>", StringComparison.Ordinal) && prompt.Contains("get_weather", StringComparison.Ordinal))
                return prompt.Contains("both", StringComparison.Ordinal) ? Call("Paris") + "\n" + Call("Rome") : Call("Paris");
            return Answer;
        }

        private int Next()
        {
            string seen = _seen.ToString();
            int start = seen.LastIndexOf(AssistantMarker, StringComparison.Ordinal);
            if (start < 0)
                return 1;
            start += AssistantMarker.Length;
            string reply = Reply(seen.Substring(0, start));
            string script;
            if (seen.AsSpan(start).StartsWith(ThinkingOff))
            {
                start += ThinkingOff.Length;
                script = reply;
            }
            else if (seen.AsSpan(start).StartsWith(ThinkingOn))
            {
                start += ThinkingOn.Length;
                script = Reasoning + "\n</think>\n\n" + reply;
            }
            else
                return 1;
            int at = seen.Length - start;
            return at < script.Length ? script[at] : 1;
        }

        protected override void ResetKVCacheCore() => _seen.Clear();
    }

    /// <summary>One token per character; anything outside ASCII is read as '?'.</summary>
    internal sealed class CharTokenizer : ITokenizer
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
