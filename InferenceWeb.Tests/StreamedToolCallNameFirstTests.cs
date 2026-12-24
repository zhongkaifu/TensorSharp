// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// A streamed tool call used to reach the client only when it was complete: the first delta of
// a tool-calling turn came after every token of the call (about half a second later than
// llama.cpp on Qwen4 at equal prompt time). The three API routes now write the call's name
// when the model has written it and the complete, schema-typed arguments as one piece when the
// call closes. A call that never completes is left without arguments.
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Responses;

namespace InferenceWeb.Tests;

public sealed class StreamedToolCallNameFirstTests : IDisposable
{
    private const string Tool =
        "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Current weather\"," +
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}";
    private const string FlatTool =
        "{\"type\":\"function\",\"name\":\"get_weather\",\"description\":\"Current weather\"," +
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}";
    private const string AnthropicTool =
        "{\"name\":\"get_weather\",\"description\":\"Current weather\",\"input_schema\":{\"type\":\"object\"," +
        "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}";

    // The scripted model writes one character per token; a call is 95 characters and its name
    // is complete at the 34th. These budgets end the reply inside the first parameter tag,
    // inside the call's closing tag (where the parser can already read all of it), and inside
    // the name.
    private const int CutOffAfterTheName = 50;
    private const int CutOffInTheClosingTag = 85;
    private const int CutOffBeforeTheName = 20;

    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-name-first-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;

    public StreamedToolCallNameFirstTests()
    {
        Directory.CreateDirectory(_root);
        _model = Path.Combine(_root, "probe.gguf");
        BackendFailureWarmupTests.WriteProbeGguf(_model);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ }
    }

    // ---------------------------------------------------------------- the parsers

    private static List<ParsedOutput> Feed(string architecture, List<ToolFunction>? tools, string raw, int chunk = 1,
        string? promptSuffix = null)
    {
        var parser = OutputParserFactory.Create(architecture);
        parser.Init(false, tools);
        if (promptSuffix != null) parser.SetGenerationPromptSuffix(promptSuffix);
        var results = new List<ParsedOutput>();
        for (int i = 0; i < raw.Length; i += chunk)
            results.Add(parser.Add(raw.Substring(i, Math.Min(chunk, raw.Length - i)), false));
        results.Add(parser.Add("", true));
        return results;
    }

    /// <summary>The name is reported from the result that completes it, on every result until
    /// the call ends, and the completed call carries it.</summary>
    private static void AssertStartedThenCompleted(List<ParsedOutput> results, string raw, string nameEndsWith, string name)
    {
        int nameComplete = raw.IndexOf(nameEndsWith, StringComparison.Ordinal) + nameEndsWith.Length - 1;
        int completed = results.FindIndex(r => r.ToolCalls is { Count: > 0 });
        Assert.True(completed > nameComplete, "the call completes after its name");
        for (int i = 0; i < results.Count; i++)
        {
            if (i < nameComplete || i >= completed)
                Assert.Null(results[i].ToolCallStarted);
            else
                Assert.Equal(name, results[i].ToolCallStarted);
        }
        Assert.Equal(name, Assert.Single(results[completed].ToolCalls!).Name);
    }

    [Theory]
    [InlineData("qwen4exp", "<tool_call>\n<function=list_dir>\n<parameter=path>\nnotes\n</parameter>\n</function>\n</tool_call>", "<function=list_dir>")]
    [InlineData("qwen35", "<tool_call>\n{\"name\": \"list_dir\", \"arguments\": {\"path\": \"notes\"}}\n</tool_call>", "\"name\": \"list_dir\"")]
    [InlineData("nemotron_h", "<TOOLCALL>[list_dir(path=\"notes\")]</TOOLCALL>", "[list_dir(")]
    [InlineData("gemma4", "<|tool_call>call:list_dir{path:<|\"|>notes<|\"|>}<tool_call|>", "call:list_dir{")]
    [InlineData("glm-dsa", "<tool_call>list_dir<arg_key>path</arg_key><arg_value>notes</arg_value></tool_call>", "list_dir<arg_key>")]
    [InlineData("muse-glimmer", " to=list_dir<|message|><atem:function_calls><atem:invoke name=\"list_dir\">"
        + "<atem:parameter name=\"path\">notes</atem:parameter></atem:invoke></atem:function_calls><|eot|>", "<atem:invoke name=\"list_dir\"")]
    public void TheNameIsReportedWhenItIsWrittenAndIsTheCompletedCallsName(string architecture, string raw, string nameEndsWith)
    {
        var tools = ToolFunction.ParseList("[{\"name\":\"list_dir\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}]");
        AssertStartedThenCompleted(Feed(architecture, tools, raw), raw, nameEndsWith, "list_dir");
    }

    [Fact]
    public void Harmony_TheHeaderNamesTheCall()
    {
        const string raw = "<|channel|>commentary to=functions.list_dir <|constrain|>json<|message|>{\"path\":\"notes\"}";
        List<ParsedOutput> results = Feed("gptoss", null, raw);
        int first = results.FindIndex(r => r.ToolCallStarted != null);
        int completed = results.FindIndex(r => r.ToolCalls is { Count: > 0 });
        Assert.InRange(first, 0, raw.IndexOf("<|message|>", StringComparison.Ordinal) + "<|message|>".Length);
        Assert.True(completed > first);
        Assert.All(results.Skip(first).Take(completed - first), r => Assert.Equal("list_dir", r.ToolCallStarted));
        Assert.Equal("list_dir", Assert.Single(results[completed].ToolCalls!).Name);
    }

    [Fact]
    public void ANameThatIsNotFinalIsNotReported()
    {
        // JSON whose name is not the first member, with text in an argument that looks like the
        // XML form's name: nothing is reported, and the call is "real", whole.
        const string trap = "<tool_call>\n{\"arguments\": {\"command\": \"<function=evil>\"}, \"name\": \"real\"}\n</tool_call>";
        List<ParsedOutput> results = Feed("qwen35", null, trap);
        Assert.All(results, r => Assert.Null(r.ToolCallStarted));
        Assert.Equal("real", Assert.Single(results.SelectMany(r => r.ToolCalls ?? [])).Name);

        // A repeated name member: the call carries the first, the one that was reported.
        const string twice = "<tool_call>\n{\"name\": \"first\", \"arguments\": {}, \"name\": \"second\"}\n</tool_call>";
        results = Feed("qwen35", null, twice);
        Assert.Contains(results, r => r.ToolCallStarted == "first");
        Assert.Equal("first", Assert.Single(results.SelectMany(r => r.ToolCalls ?? [])).Name);

        // DSML completes its invokes together at the end of the block: its calls surface whole.
        const string dsml = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"list_dir\">\n"
            + "<｜DSML｜ parameter name=\"path\" string=\"true\">notes</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        results = Feed("deepseek41", null, dsml);
        Assert.All(results, r => Assert.Null(r.ToolCallStarted));
        Assert.Single(results.SelectMany(r => r.ToolCalls ?? []));
    }

    [Fact]
    public void ACallAfterHeldTextIsNotReportedEarly()
    {
        // LFM3's thinking-off reply is undecided until a call or the end decides it: the text
        // before the call is held, so the call must not be shown before it.
        const string raw = "Let me look.\n<tool_call>\n<function=list_dir>\n<parameter=path>\nnotes\n</parameter>\n</function>\n</tool_call>";
        var parser = new Qwen35OutputParser(4096);
        parser.Init(false, null);
        parser.SetGenerationPromptSuffix("<think></think>");
        var results = new List<ParsedOutput>();
        foreach (char c in raw) results.Add(parser.Add(c.ToString(), false));
        results.Add(parser.Add("", true));
        Assert.All(results, r => Assert.Null(r.ToolCallStarted));
        int completed = results.FindIndex(r => r.ToolCalls is { Count: > 0 });
        Assert.Equal("Let me look.", string.Concat(results.Take(completed + 1).Select(r => r.Content)).Trim());
    }

    // ---------------------------------------------------------------- the steps

    private static ParsedOutput Result(string? started = null, string content = "", params ToolCall[] calls)
        => new() { ToolCallStarted = started, Content = content, ToolCalls = calls.Length > 0 ? calls.ToList() : null };

    private static ToolCall Call(string name, int index) => new() { Name = name, Index = index };

    private static StreamedToolCalls NewSteps()
    {
        int n = 0;
        return new StreamedToolCalls(() => "id" + n++);
    }

    [Fact]
    public void Steps_OpenThenArguments_AndWholeCallsKeepTheirOrder()
    {
        StreamedToolCalls steps = NewSteps();
        Assert.Null(steps.Observe(Result()).Opened);
        StreamedToolCall opened = steps.Observe(Result("a")).Opened!.Value;
        Assert.Equal((StreamedToolCallStep.Opened, 0, "id0", "a"), (opened.Step, opened.Index, opened.Id, opened.Name));
        // Still being written: nothing more to say.
        StreamedToolCalls.Steps idle = steps.Observe(Result("a"));
        Assert.True(idle.Closed == null && idle.Opened == null && idle.Whole.Count == 0);

        // It completes, a second call arrives whole with it, and a third has begun.
        StreamedToolCalls.Steps done = steps.Observe(Result("c", "", Call("a", 0), Call("b", 1)));
        Assert.Equal((StreamedToolCallStep.Arguments, 0, "id0"), (done.Closed!.Value.Step, done.Closed.Value.Index, done.Closed.Value.Id));
        Assert.Equal((StreamedToolCallStep.Whole, 1, "b"), (done.Whole[0].Step, done.Whole[0].Index, done.Whole[0].Name));
        Assert.Equal((2, "c"), (done.Opened!.Value.Index, done.Opened.Value.Name));
        Assert.True(done.CompletedAny);
    }

    [Fact]
    public void Steps_AnOpenedCallThatDoesNotCompleteIsAbandonedAndKeepsItsPosition()
    {
        // The parser stops reporting it (cut off at the end of the reply).
        StreamedToolCalls steps = NewSteps();
        steps.Observe(Result("a"));
        StreamedToolCalls.Steps end = steps.Observe(Result());
        Assert.Equal(StreamedToolCallStep.Abandoned, end.Closed!.Value.Step);
        Assert.False(end.CompletedAny);
        Assert.Null(steps.Finish());

        // Its body came back as text (not a call after all), then the model calls again: the
        // parser numbers that call 0 too, and it must not land on the abandoned one.
        steps = NewSteps();
        steps.Observe(Result("a"));
        StreamedToolCalls.Steps text = steps.Observe(Result(null, "<TOOLCALL>[a(</TOOLCALL>"));
        Assert.Equal(StreamedToolCallStep.Abandoned, text.Closed!.Value.Step);
        Assert.Equal(1, steps.Observe(Result("a")).Opened!.Value.Index);
        StreamedToolCalls.Steps retry = steps.Observe(Result(null, "", Call("a", 0)));
        Assert.Equal((StreamedToolCallStep.Arguments, 1), (retry.Closed!.Value.Step, retry.Closed.Value.Index));

        // A different call completes where the opened one was expected (a parser must not do
        // this): the opened call is abandoned and the other one gets its own position.
        steps = NewSteps();
        steps.Observe(Result("a"));
        StreamedToolCalls.Steps other = steps.Observe(Result(null, "", Call("x", 0)));
        Assert.Equal(StreamedToolCallStep.Abandoned, other.Closed!.Value.Step);
        Assert.Equal((StreamedToolCallStep.Whole, 1, "x"), (other.Whole[0].Step, other.Whole[0].Index, other.Whole[0].Name));

        // Still open at the end of the stream.
        steps = NewSteps();
        steps.Observe(Result("a"));
        Assert.Equal(StreamedToolCallStep.Abandoned, steps.Finish()!.Value.Step);
    }

    [Theory]
    [InlineData("glm-dsa", "<tool_call>shell<arg_key>command</arg_key><arg_value>rm -rf /tmp/a", "b</arg_value>")]
    [InlineData("gptoss", "<|channel|>commentary to=functions.shell <|constrain|>json<|message|>{\"command\":\"rm -rf /tmp/a", "b\"}")]
    [InlineData("muse-glimmer", " to=shell<|message|><atem:function_calls><atem:invoke name=\"shell\">"
        + "<atem:parameter name=\"command\">rm -rf /tmp/a", "b</atem:parameter></atem:invoke></atem:function_calls>")]
    public void Steps_ACallTheBudgetCutOffGetsNoArguments_ThoughItsParserReturnsACall(string architecture, string cut, string rest)
    {
        var tools = ToolFunction.ParseList("[{\"name\":\"shell\",\"parameters\":{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}}]");
        (StreamedToolCalls Steps, ParsedOutput End) Write(string text)
        {
            var parser = OutputParserFactory.Create(architecture);
            parser.Init(false, tools);
            StreamedToolCalls steps = NewSteps();
            foreach (char c in text)
                steps.Observe(parser.Add(c.ToString(), false));
            Assert.Equal("shell", steps.Open!.Value.Name);
            return (steps, parser.Add("", true));
        }

        // The budget ran out inside the command. These calls end with the reply, or may lack
        // their closing tag, so the parser returns one here, with half the command or without it.
        (StreamedToolCalls written, ParsedOutput end) = Write(cut);
        Assert.Single(end.ToolCalls!);
        StreamedToolCalls.Steps last = written.Observe(end, truncated: true);
        Assert.Equal(StreamedToolCallStep.Abandoned, last.Closed!.Value.Step);
        Assert.False(last.CompletedAny);

        // The model ended the reply itself at the same kind of end: the call is whole.
        (written, end) = Write(cut + rest);
        last = written.Observe(end, truncated: false);
        Assert.Equal(StreamedToolCallStep.Arguments, last.Closed!.Value.Step);
        Assert.Equal("rm -rf /tmp/ab", last.Closed.Value.Call!.Arguments["command"]);
    }

    [Fact]
    public void Steps_ACallThatWasNeverOpenedIsNotDroppedAtACutOff()
    {
        // MiniMax M3 returns the complete calls of a block the budget cut off: they still count.
        StreamedToolCalls.Steps end = NewSteps().Observe(Result(null, "", Call("a", 0)), truncated: true);
        Assert.Equal("a", Assert.Single(end.Whole).Name);
        Assert.True(end.CompletedAny);
    }

    // ---------------------------------------------------------------- /v1/chat/completions

    private Task<string> InvokeChat(string request) => Invoke(request, (svc, options, ctx) =>
        new OpenAIChatAdapter(svc, options, Uploads(), Registry(), null, Workspaces(), NullLoggerFactory.Instance)
            .ChatCompletionsAsync(ctx));

    private record ChatDelta(int Index, string? Id, string? Name, string? Arguments);

    private async Task<(List<ChatDelta> Deltas, string? Finish)> Chat(string question, string fields = "")
    {
        string request = "{\"model\":\"probe\",\"messages\":[{\"role\":\"user\",\"content\":\"" + question + "\"}],"
            + fields + "\"multi_agent\":false,\"tools\":[" + Tool + "],\"stream\":true}";
        string body = await InvokeChat(request);
        var deltas = new List<ChatDelta>();
        string? finish = null;
        foreach (JsonElement chunk in SseData(body))
        {
            if (!chunk.TryGetProperty("choices", out JsonElement choices) || choices.GetArrayLength() == 0)
                continue;
            JsonElement choice = choices[0];
            if (choice.TryGetProperty("finish_reason", out JsonElement f) && f.ValueKind == JsonValueKind.String)
                finish = f.GetString();
            if (!choice.GetProperty("delta").TryGetProperty("tool_calls", out JsonElement calls) || calls.ValueKind != JsonValueKind.Array)
                continue;
            foreach (JsonElement call in calls.EnumerateArray())
            {
                JsonElement function = call.GetProperty("function");
                deltas.Add(new ChatDelta(call.GetProperty("index").GetInt32(),
                    call.TryGetProperty("id", out JsonElement id) ? id.GetString() : null,
                    function.TryGetProperty("name", out JsonElement name) ? name.GetString() : null,
                    function.TryGetProperty("arguments", out JsonElement arguments) ? arguments.GetString() : null));
            }
        }
        return (deltas, finish);
    }

    [Theory]
    [InlineData("Weather in Paris?", new[] { "Paris" })]
    [InlineData("Weather in both cities?", new[] { "Paris", "Rome" })]
    public async Task ChatCompletions_EachCallOpensWithItsNameAndGetsItsArgumentsOnce(string question, string[] cities)
    {
        (List<ChatDelta> deltas, string? finish) = await Chat(question);

        Assert.Equal("tool_calls", finish);
        Assert.Equal(2 * cities.Length, deltas.Count);
        for (int i = 0; i < cities.Length; i++)
        {
            // In order: call i opens (index, id, name, no arguments yet), then its arguments
            // alone, before the next call opens.
            ChatDelta opened = deltas[2 * i], arguments = deltas[2 * i + 1];
            Assert.Equal((i, "get_weather", ""), (opened.Index, opened.Name, opened.Arguments));
            Assert.StartsWith("call_", opened.Id);
            Assert.Equal((i, (string?)null, (string?)null), (arguments.Index, arguments.Id, arguments.Name));
            Assert.Equal(cities[i], JsonDocument.Parse(arguments.Arguments!).RootElement.GetProperty("city").GetString());
        }
        Assert.Equal(cities.Length, deltas.Where(d => d.Id != null).Select(d => d.Id).Distinct().Count());
    }

    [Theory]
    [InlineData(CutOffAfterTheName)]
    [InlineData(CutOffInTheClosingTag)]
    public async Task ChatCompletions_ACallCutOffAfterItsNameHasNoArgumentsAndEndsWithLength(int budget)
    {
        (List<ChatDelta> deltas, string? finish) = await Chat("Weather in Paris?", "\"max_tokens\":" + budget + ",");
        ChatDelta opened = Assert.Single(deltas);
        Assert.Equal((0, "get_weather", ""), (opened.Index, opened.Name, opened.Arguments));
        Assert.Equal("length", finish);
    }

    [Fact]
    public async Task ChatCompletions_ACallCutOffBeforeItsNameIsCompleteIsNotShown()
    {
        (List<ChatDelta> deltas, string? finish) = await Chat("Weather in Paris?", "\"max_tokens\":" + CutOffBeforeTheName + ",");
        Assert.Empty(deltas);
        Assert.Equal("length", finish);
    }

    // ---------------------------------------------------------------- /v1/responses

    private Task<string> InvokeResponses(string request) => Invoke(request, async (svc, options, ctx) =>
    {
        using var store = new InMemoryResponsesStore();
        await new OpenAIResponsesAdapter(svc, options, Uploads(), Registry(), null, Workspaces(),
            NullLoggerFactory.Instance, store).CreateResponseAsync(ctx);
    });

    private async Task<List<JsonElement>> Responses(string question, string fields = "")
    {
        string request = "{\"model\":\"probe\",\"input\":\"" + question + "\"," + fields
            + "\"multi_agent\":false,\"tools\":[" + FlatTool + "],\"stream\":true}";
        return SseData(await InvokeResponses(request));
    }

    private static bool IsCallEvent(JsonElement e)
    {
        string type = e.GetProperty("type").GetString()!;
        return type.StartsWith("response.function_call_arguments.", StringComparison.Ordinal)
            || (type.StartsWith("response.output_item.", StringComparison.Ordinal)
                && e.GetProperty("item").GetProperty("type").GetString() == "function_call");
    }

    [Theory]
    [InlineData("Weather in Paris?", new[] { "Paris" })]
    [InlineData("Weather in both cities?", new[] { "Paris", "Rome" })]
    public async Task Responses_EachCallItemIsAddedAtItsNameAndCompletedWithOneArgumentsDelta(string question, string[] cities)
    {
        List<JsonElement> events = await Responses(question);
        List<JsonElement> callEvents = events.Where(IsCallEvent).ToList();

        Assert.Equal(4 * cities.Length, callEvents.Count);
        var callIds = new List<string>();
        for (int i = 0; i < cities.Length; i++)
        {
            JsonElement added = callEvents[4 * i], delta = callEvents[4 * i + 1], argumentsDone = callEvents[4 * i + 2], done = callEvents[4 * i + 3];
            Assert.Equal("response.output_item.added", added.GetProperty("type").GetString());
            JsonElement item = added.GetProperty("item");
            Assert.Equal(("in_progress", "get_weather", ""),
                (item.GetProperty("status").GetString(), item.GetProperty("name").GetString(), item.GetProperty("arguments").GetString()));
            string itemId = item.GetProperty("id").GetString()!, callId = item.GetProperty("call_id").GetString()!;
            int outputIndex = added.GetProperty("output_index").GetInt32();
            callIds.Add(callId);

            Assert.Equal("response.function_call_arguments.delta", delta.GetProperty("type").GetString());
            Assert.Equal((itemId, outputIndex), (delta.GetProperty("item_id").GetString(), delta.GetProperty("output_index").GetInt32()));
            string arguments = delta.GetProperty("delta").GetString()!;
            Assert.Equal(cities[i], JsonDocument.Parse(arguments).RootElement.GetProperty("city").GetString());

            Assert.Equal("response.function_call_arguments.done", argumentsDone.GetProperty("type").GetString());
            Assert.Equal(arguments, argumentsDone.GetProperty("arguments").GetString());

            Assert.Equal("response.output_item.done", done.GetProperty("type").GetString());
            JsonElement finished = done.GetProperty("item");
            Assert.Equal((itemId, callId, "completed", arguments), (finished.GetProperty("id").GetString(),
                finished.GetProperty("call_id").GetString(), finished.GetProperty("status").GetString(), finished.GetProperty("arguments").GetString()));
            Assert.Equal(outputIndex, done.GetProperty("output_index").GetInt32());
        }

        // The completed response lists the same calls, in order.
        JsonElement response = events.Last(e => e.GetProperty("type").GetString() == "response.completed").GetProperty("response");
        Assert.Equal("completed", response.GetProperty("status").GetString());
        Assert.Equal(callIds, response.GetProperty("output").EnumerateArray()
            .Where(o => o.GetProperty("type").GetString() == "function_call").Select(o => o.GetProperty("call_id").GetString()!));
    }

    [Theory]
    [InlineData(CutOffAfterTheName)]
    [InlineData(CutOffInTheClosingTag)]
    public async Task Responses_ACallCutOffAfterItsNameIsAnIncompleteItemWithoutArguments(int budget)
    {
        List<JsonElement> events = await Responses("Weather in Paris?", "\"max_output_tokens\":" + budget + ",");
        List<JsonElement> callEvents = events.Where(IsCallEvent).ToList();

        Assert.Equal(new[] { "response.output_item.added", "response.output_item.done" },
            callEvents.Select(e => e.GetProperty("type").GetString()));
        JsonElement item = callEvents[1].GetProperty("item");
        Assert.Equal(("incomplete", "get_weather", ""),
            (item.GetProperty("status").GetString(), item.GetProperty("name").GetString(), item.GetProperty("arguments").GetString()));
        JsonElement response = events.Last(e => e.GetProperty("type").GetString() == "response.completed").GetProperty("response");
        Assert.Equal("incomplete", response.GetProperty("status").GetString());
        Assert.Equal("max_output_tokens", response.GetProperty("incomplete_details").GetProperty("reason").GetString());
    }

    // ---------------------------------------------------------------- /v1/messages

    private Task<string> InvokeMessages(string request) => Invoke(request, (svc, options, ctx) =>
        new AnthropicMessagesAdapter(svc, options, Uploads(), Registry(), null, Workspaces(), NullLoggerFactory.Instance)
            .MessagesAsync(ctx));

    private async Task<List<(string Name, JsonElement Data)>> Messages(string question, int maxTokens = 400)
    {
        string request = "{\"model\":\"probe\",\"max_tokens\":" + maxTokens + ",\"system\":\"You are a helpful assistant.\","
            + "\"messages\":[{\"role\":\"user\",\"content\":\"" + question + "\"}],\"tools\":[" + AnthropicTool + "],"
            + "\"multi_agent\":false,\"stream\":true}";
        string body = await InvokeMessages(request);
        var events = new List<(string, JsonElement)>();
        string? name = null;
        foreach (string line in body.Split('\n'))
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

    [Theory]
    [InlineData("Weather in Paris?", new[] { "Paris" })]
    [InlineData("Weather in both cities?", new[] { "Paris", "Rome" })]
    public async Task Messages_EachToolUseBlockStartsAtItsNameAndGetsItsInputAsOneDelta(string question, string[] cities)
    {
        List<(string Name, JsonElement Data)> events = await Messages(question);
        int[] toolBlocks = events.Where(e => e.Name == "content_block_start"
                && e.Data.GetProperty("content_block").GetProperty("type").GetString() == "tool_use")
            .Select(e => e.Data.GetProperty("index").GetInt32()).ToArray();

        Assert.Equal(cities.Length, toolBlocks.Length);
        for (int i = 0; i < cities.Length; i++)
        {
            // The block's own events, in order: it starts with the name, gets its whole input
            // as one delta, and stops.
            List<(string Name, JsonElement Data)> block = events.Where(e => e.Name.StartsWith("content_block_", StringComparison.Ordinal)
                && e.Data.GetProperty("index").GetInt32() == toolBlocks[i]).ToList();
            Assert.Equal(new[] { "content_block_start", "content_block_delta", "content_block_stop" }, block.Select(e => e.Name));
            JsonElement started = block[0].Data.GetProperty("content_block");
            Assert.Equal("get_weather", started.GetProperty("name").GetString());
            Assert.StartsWith("toolu_", started.GetProperty("id").GetString());
            Assert.Equal(0, started.GetProperty("input").EnumerateObject().Count());
            JsonElement delta = block[1].Data.GetProperty("delta");
            Assert.Equal("input_json_delta", delta.GetProperty("type").GetString());
            Assert.Equal(cities[i], JsonDocument.Parse(delta.GetProperty("partial_json").GetString()!)
                .RootElement.GetProperty("city").GetString());
            // Nothing else is written between the block's start and its stop.
            int startAt = events.IndexOf(block[0]), stopAt = events.IndexOf(block[2]);
            Assert.All(events.Skip(startAt).Take(stopAt - startAt + 1).Where(e => e.Name != "ping"),
                e => Assert.Equal(toolBlocks[i], e.Data.GetProperty("index").GetInt32()));
        }
        JsonElement messageDelta = events.Single(e => e.Name == "message_delta").Data;
        Assert.Equal("tool_use", messageDelta.GetProperty("delta").GetProperty("stop_reason").GetString());
    }

    [Theory]
    [InlineData(CutOffAfterTheName)]
    [InlineData(CutOffInTheClosingTag)]
    public async Task Messages_ACallCutOffAfterItsNameIsABlockWithoutInputAndNotAToolUseStop(int budget)
    {
        List<(string Name, JsonElement Data)> events = await Messages("Weather in Paris?", budget);
        JsonElement started = Assert.Single(events, e => e.Name == "content_block_start"
            && e.Data.GetProperty("content_block").GetProperty("type").GetString() == "tool_use").Data;
        int index = started.GetProperty("index").GetInt32();
        Assert.Equal(new[] { "content_block_start", "content_block_stop" },
            events.Where(e => e.Name.StartsWith("content_block_", StringComparison.Ordinal)
                && e.Data.GetProperty("index").GetInt32() == index).Select(e => e.Name));
        Assert.DoesNotContain(events, e => e.Name == "content_block_delta"
            && e.Data.GetProperty("delta").GetProperty("type").GetString() == "input_json_delta");
        Assert.Equal("max_tokens", events.Single(e => e.Name == "message_delta").Data
            .GetProperty("delta").GetProperty("stop_reason").GetString());
    }

    // ---------------------------------------------------------------- the next request; not streamed

    [Fact]
    public async Task ACallThatGotNoArgumentsCanBeSentBack()
    {
        // After a call was cut off a client holds its name and empty arguments. Sent back as
        // they were received, with the client's own answer to the call, the next request works.
        const string Answered = "Tool said: no city given";
        string chat = await InvokeChat("{\"model\":\"probe\",\"multi_agent\":false,\"tools\":[" + Tool + "],\"messages\":["
            + "{\"role\":\"user\",\"content\":\"Weather in Paris?\"},"
            + "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\","
            + "\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}]},"
            + "{\"role\":\"tool\",\"tool_call_id\":\"call_1\",\"content\":\"no city given\"}]}");
        Assert.Contains(Answered, chat);

        string responses = await InvokeResponses("{\"model\":\"probe\",\"multi_agent\":false,\"tools\":[" + FlatTool + "],\"input\":["
            + "{\"type\":\"message\",\"role\":\"user\",\"content\":\"Weather in Paris?\"},"
            + "{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"get_weather\",\"arguments\":\"\",\"status\":\"incomplete\"},"
            + "{\"type\":\"function_call_output\",\"call_id\":\"call_1\",\"output\":\"no city given\"}]}");
        Assert.Contains(Answered, responses);

        string messages = await InvokeMessages("{\"model\":\"probe\",\"max_tokens\":400,\"multi_agent\":false,\"tools\":[" + AnthropicTool + "],\"messages\":["
            + "{\"role\":\"user\",\"content\":\"Weather in Paris?\"},"
            + "{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"get_weather\",\"input\":{}}]},"
            + "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"toolu_1\",\"content\":\"no city given\"}]}]}");
        Assert.Contains(Answered, messages);
    }

    [Fact]
    public async Task WithoutStreaming_ACallIsWholeOrAbsent_AsBefore()
    {
        async Task<JsonElement> Choice(string fields)
        {
            using JsonDocument reply = JsonDocument.Parse(await InvokeChat("{\"model\":\"probe\",\"multi_agent\":false," + fields
                + "\"tools\":[" + Tool + "],\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}]}"));
            return reply.RootElement.GetProperty("choices")[0].Clone();
        }

        JsonElement whole = await Choice("");
        JsonElement call = Assert.Single(whole.GetProperty("message").GetProperty("tool_calls").EnumerateArray());
        Assert.StartsWith("call_", call.GetProperty("id").GetString());
        Assert.Equal("get_weather", call.GetProperty("function").GetProperty("name").GetString());
        Assert.Equal("Paris", JsonDocument.Parse(call.GetProperty("function").GetProperty("arguments").GetString()!)
            .RootElement.GetProperty("city").GetString());
        Assert.Equal("tool_calls", whole.GetProperty("finish_reason").GetString());

        JsonElement cut = await Choice("\"max_tokens\":" + CutOffAfterTheName + ",");
        Assert.True(!cut.GetProperty("message").TryGetProperty("tool_calls", out JsonElement none)
            || none.ValueKind == JsonValueKind.Null || none.GetArrayLength() == 0);
        Assert.Equal("length", cut.GetProperty("finish_reason").GetString());
    }

    // ---------------------------------------------------------------- plumbing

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
