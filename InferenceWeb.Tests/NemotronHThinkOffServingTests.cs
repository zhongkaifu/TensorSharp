// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// The thinking-off stray reasoning of Nemotron-H Reasoning-128K through every surface that
// serves it, end to end: a scripted nemotron_h model whose GGUF carries the Reasoning-128K
// template writes a logged reply one character per token, the real pipeline renders the
// prompt and announces its tail, and each surface (the OpenAI chat and Responses APIs, the
// Ollama API, and the Web UI with and without skills) is read the way its clients read it.
// The parser tests prove the parser; these prove each surface asks for it, primes it and
// applies what it says, so none of that wiring can be dropped without a failure here.
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Responses;

namespace InferenceWeb.Tests;

public sealed class NemotronHThinkOffServingTests : IDisposable
{
    // tokenizer.chat_template of nvidia_Nemotron-H-8B-Reasoning-128K, as far as detection reads it.
    private const string ReasoningTemplate =
        "{{ '<SPECIAL_10>System\n' }}{% for message in messages %}{{ '\n<SPECIAL_11>Assistant\n' }}{% endfor %}";

    private const string Answer =
        "The file 'notes.txt' has **7 lines**, as previously determined. No need to read it again since it hasn't changed.";

    /// <summary>A reply that asks no tool and has nothing to close, for the structured cases:
    /// a JSON value that quotes the block's tags and an empty call list.</summary>
    private const string TagsJson = "{\"tags\": [\"<think>\", \"</think>\", \"<TOOLCALL>[]</TOOLCALL>\"], \"count\": 3}";

    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-thinkoff-serving-" + Guid.NewGuid().ToString("N"));
    private readonly string _model;
    private readonly string _skills;

    public NemotronHThinkOffServingTests()
    {
        Directory.CreateDirectory(_root);
        _model = Path.Combine(_root, "probe.gguf");
        BackendFailureWarmupTests.WriteProbeGguf(_model);
        _skills = Path.Combine(_root, "skills");
        string notes = Path.Combine(_skills, "notes");
        Directory.CreateDirectory(notes);
        File.WriteAllText(Path.Combine(notes, "SKILL.md"), "---\nname: notes\ndescription: reads notes\n---\n\nRead them.\n");
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ }
    }

    // ---------------------------------------------------------------- stray reasoning, every surface

    // Every API surface twice: through the sub-agent root loop a request asks for with
    // "multi_agent": true, which parses the reply and hands the adapter separated pieces; and
    // with "multi_agent": false (an API request's default), where the adapter's own parser
    // reads the raw stream.

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task OpenAIChat_Streaming_SendsOnlyTheAnswerAsContent(bool loop)
    {
        string sse = await OpenAIChat(NemotronHLoggedReplies.ToolRoundWithAnswer, stream: true, loop);
        (string content, string reasoning) = OpenAIDeltas(sse);

        Assert.Equal(Answer, content.Trim());
        Assert.DoesNotContain("</think>", content);
        Assert.StartsWith("Okay, the user", reasoning);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task OpenAIChat_NonStreaming_ReturnsOnlyTheAnswer(bool loop)
    {
        using JsonDocument doc = JsonDocument.Parse(await OpenAIChat(NemotronHLoggedReplies.ToolRoundWithAnswer, stream: false, loop));
        JsonElement message = doc.RootElement.GetProperty("choices")[0].GetProperty("message");

        Assert.Equal(Answer, message.GetProperty("content").GetString()!.Trim());
        // The reasoning goes out as reasoning, as the stream sends it: dropped, a reply whose
        // answer max_tokens cut lost the result the reasoning had stated (LFM3, eng/lfm3/e2e).
        Assert.StartsWith("Okay, the user", message.GetProperty("reasoning_content").GetString());
    }

    [Fact]
    public async Task Ollama_NonStreaming_ReturnsTheStrayReasoningAsThinking()
    {
        string request = "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"How many lines?\"}],"
            + "\"think\":false,\"stream\":false,\"options\":{\"num_predict\":900}" + LoopField(false) + "}";
        string body = await Invoke(Service(NemotronHLoggedReplies.ToolRoundWithAnswer), request, Options(skills: false),
            (svc, options, ctx) => new OllamaAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                NullLoggerFactory.Instance).ChatAsync(ctx));
        using JsonDocument doc = JsonDocument.Parse(body);
        JsonElement message = doc.RootElement.GetProperty("message");
        Assert.Equal(Answer, message.GetProperty("content").GetString()!.Trim());
        Assert.StartsWith("Okay, the user", message.GetProperty("thinking").GetString());
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public async Task Ollama_ReturnsOnlyTheAnswer(bool stream, bool loop)
    {
        string request = "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"How many lines?\"}],"
            + "\"think\":false,\"stream\":" + (stream ? "true" : "false") + ",\"options\":{\"num_predict\":900}" + LoopField(loop) + "}";
        string body = await Invoke(Service(NemotronHLoggedReplies.ToolRoundWithAnswer), request, Options(skills: false),
            (svc, options, ctx) => new OllamaAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                NullLoggerFactory.Instance).ChatAsync(ctx));

        var content = new StringBuilder();
        foreach (string line in body.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            using JsonDocument doc = JsonDocument.Parse(line);
            if (doc.RootElement.TryGetProperty("message", out JsonElement message)
                && message.TryGetProperty("content", out JsonElement piece))
                content.Append(piece.GetString());
        }
        Assert.Equal(Answer, content.ToString().Trim());
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(false, false)]
    public async Task Responses_ReturnsOnlyTheAnswer(bool stream, bool loop)
    {
        string request = "{\"model\":\"probe.gguf\",\"input\":\"How many lines?\",\"max_output_tokens\":900,\"stream\":"
            + (stream ? "true" : "false") + LoopField(loop) + "}";
        string body = await Invoke(Service(NemotronHLoggedReplies.ToolRoundWithAnswer), request, Options(skills: false),
            async (svc, options, ctx) =>
            {
                using var store = new InMemoryResponsesStore();
                await new OpenAIResponsesAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                    NullLoggerFactory.Instance, store).CreateResponseAsync(ctx);
            });

        var text = new StringBuilder();
        if (stream)
        {
            foreach (JsonElement data in SseData(body))
                if (data.TryGetProperty("type", out JsonElement type) && type.GetString() == "response.output_text.delta")
                    text.Append(data.GetProperty("delta").GetString());
        }
        else
        {
            using JsonDocument doc = JsonDocument.Parse(body);
            foreach (JsonElement item in doc.RootElement.GetProperty("output").EnumerateArray())
                if (item.TryGetProperty("content", out JsonElement parts))
                    foreach (JsonElement part in parts.EnumerateArray())
                        text.Append(part.GetProperty("text").GetString());
        }
        Assert.Equal(Answer, text.ToString().Trim());
    }

    /// <summary>The request field that puts an API request on the sub-agent loop, or keeps it off.</summary>
    private static string LoopField(bool loop) => loop ? ",\"multi_agent\":true" : ",\"multi_agent\":false";

    /// <summary>
    /// The page can take text back, so it is shown the undecided reply at once and then,
    /// at the close: the reasoning, a <c>replace</c> with what is left of the answer (here
    /// nothing), and the answer. Without the parser it would read the reasoning and the tag
    /// as the answer; with a parser that cannot retract it would see nothing until the close.
    /// Through each path a page turn takes: the page's own parser (no skills, no
    /// sub-agents), the skills loop, and the sub-agent root, which is the default.
    /// </summary>
    [Theory]
    [InlineData(WebUiPath.Plain)]
    [InlineData(WebUiPath.Skills)]
    [InlineData(WebUiPath.Agents)]
    public async Task WebUi_ShowsTheReplyAtOnce_ThenTakesTheReasoningBack(WebUiPath path)
    {
        List<Frame> frames = await WebUi(NemotronHLoggedReplies.ToolRoundWithAnswer, path, think: false);

        AssertShownThenRetracted(frames);
    }

    public enum WebUiPath { Plain, Skills, Agents }

    /// <summary>
    /// The page's rescue for a turn that reasoned past its budget runs it again with
    /// thinking off, which is exactly when this template reasons past its closed block. The
    /// retry goes through the same loop as the turn, and takes text back like it. (On the
    /// page's own parser the rescue never runs today: that path counts every streamed
    /// piece, reasoning included, as output, so a turn that reasoned has "produced
    /// something" and is not retried.)
    /// </summary>
    [Fact]
    public async Task WebUi_TheThinkingOffRetry_AlsoTakesTheReasoningBack()
    {
        // Thinking on: the reasoning runs past three quarters of the 800-token allowance, so
        // the budget stops it with no answer and the page retries with thinking off, where
        // the whole reply fits.
        // Varied words: a repeated sentence would be ended by the repetition guard instead.
        string[] words = "the file has lines and each one counts so I check them again before I answer with a number".Split(' ');
        var rng = new Random(7);
        var reasoningText = new StringBuilder("Okay, the user wants the count.");
        while (reasoningText.Length < 640)
            reasoningText.Append(' ').Append(words[rng.Next(words.Length)]);
        string reasoning = reasoningText.Append('.').ToString();
        string script = reasoning.TrimEnd() + "\n</think>\n\n" + Answer + "\n";
        Assert.InRange(reasoning.Length, 601, 800 - (script.Length - reasoning.Length) - 1);

        List<Frame> frames = await WebUi(script, WebUiPath.Agents, think: true, maxTokens: 800);

        int retry = frames.FindIndex(f => f.Thinking?.Contains("answering directly instead", StringComparison.Ordinal) == true);
        Assert.True(retry >= 0, "the turn was not retried with thinking off: " + frames[^1].Json);
        AssertShownThenRetracted(frames.Skip(retry + 1).ToList());
    }

    private static void AssertShownThenRetracted(List<Frame> frames)
    {
        int replace = frames.FindIndex(f => f.Replace != null);
        int thinking = frames.FindIndex(f => f.Thinking?.StartsWith("Okay, the user", StringComparison.Ordinal) == true);
        Assert.True(replace > 0, "nothing was taken back");
        string shownBeforeTheClose = string.Concat(frames.Take(replace).Select(f => f.Token));
        Assert.StartsWith("Okay, the user", shownBeforeTheClose);
        Assert.True(thinking >= 0 && thinking < replace, "the reasoning did not arrive before the replace");
        Assert.Equal(string.Empty, frames[replace].Replace!.Trim());

        string shown = string.Empty;
        foreach (Frame frame in frames)
        {
            if (frame.Replace != null) shown = frame.Replace;
            if (frame.Token != null) shown += frame.Token;
        }
        Assert.Equal(Answer, shown.Trim());
    }

    // ---------------------------------------------------------------- structured output

    /// <summary>
    /// With thinking off, a <c>response_format</c> grammar shapes the reply from its first
    /// token, so it is the JSON and cannot be stray reasoning. Primed for it anyway, the
    /// parser took the <c>&lt;/think&gt;</c> inside a string value for a close and split
    /// the object in two: json_schema answered 422, json_object streamed its broken tail.
    /// No parser runs over it at all, as before the template needed one: unprimed, it
    /// would still drop the empty call list from the third string.
    /// </summary>
    [Theory]
    [InlineData("json_schema", true)]
    [InlineData("json_schema", false)]
    [InlineData("json_object", true)]
    [InlineData("json_object", false)]
    public async Task ResponseFormat_JsonThatQuotesTheTags_ArrivesWhole(string kind, bool stream)
    {
        string format = kind == "json_object"
            ? "{\"type\":\"json_object\"}"
            : "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"tags\",\"strict\":true,\"schema\":{\"type\":\"object\","
              + "\"properties\":{\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}},\"count\":{\"type\":\"integer\"}},"
              + "\"required\":[\"tags\",\"count\"],\"additionalProperties\":false}}}";
        string body = await OpenAIChat(TagsJson, stream, loop: true, "\"response_format\":" + format);

        string json;
        if (stream)
        {
            Assert.DoesNotContain("invalid_response_error", body);
            json = OpenAIDeltas(body).Content;
        }
        else
        {
            using JsonDocument doc = JsonDocument.Parse(body);
            json = doc.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
        }
        using JsonDocument parsed = JsonDocument.Parse(json);
        Assert.Equal(new[] { "<think>", "</think>", "<TOOLCALL>[]</TOOLCALL>" },
            parsed.RootElement.GetProperty("tags").EnumerateArray().Select(t => t.GetString()));
        Assert.Equal(3, parsed.RootElement.GetProperty("count").GetInt32());
    }

    private const string CountFormat = "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"count\",\"strict\":true,"
        + "\"schema\":{\"type\":\"object\",\"properties\":{\"count\":{\"type\":\"integer\"},\"unit\":{\"type\":\"string\"}},"
        + "\"required\":[\"count\",\"unit\"],\"additionalProperties\":false}}}";

    /// <summary>
    /// A json_schema reply its grammar shapes from the first token is sent as it is generated: many deltas, in the model's
    /// own spelling. It was held until complete, so its first text took as long as the whole reply. One that
    /// <c>max_tokens</c> cuts short ends its stream with the finish reason "length"; the whole reply to the same request
    /// is refused, as it cannot be parsed.
    /// </summary>
    [Theory]
    [InlineData(900)]
    [InlineData(20)]
    public async Task ASchemaReply_StreamsAsItIsGenerated(int maxTokens)
    {
        const string Json = "{\"count\": 7,\n \"unit\": \"pages\"}";
        string sse = await OpenAIChat(Json + "\n", stream: true, loop: false, CountFormat, maxTokens: maxTokens);

        List<string> deltas = SseData(sse).Select(d => At(d, "choices", 0, "delta", "content")).Where(t => t.Length > 0).ToList();
        Assert.Equal(maxTokens < Json.Length ? Json[..maxTokens] : Json, string.Concat(deltas));
        Assert.True(deltas.Count >= 10, $"{deltas.Count} content deltas: the reply was held");
        Assert.Contains("\"finish_reason\":\"" + (maxTokens < Json.Length ? "length" : "stop") + "\"", sse);

        string whole = await OpenAIChat(Json, stream: false, loop: false, CountFormat, maxTokens: maxTokens);
        if (maxTokens < Json.Length)
            Assert.Contains("invalid_response_error", whole);
        else
            Assert.Equal("{\"count\":7,\"unit\":\"pages\"}", At(JsonDocument.Parse(whole).RootElement, "choices", 0, "message", "content"));
    }

    /// <summary>
    /// With thinking on the grammar waits for the end of the reasoning, which the reply may never write: until then nothing
    /// holds the text to the schema, so it is collected and checked, and the client gets one valid document or an error,
    /// never a stream of something else.
    /// </summary>
    [Theory]
    [InlineData("I count.</think>{\"count\": 7, \"unit\": \"p\"}", 900, true)]
    [InlineData("I count.</think>{\"count\": 7, \"unit\": \"p\"}", 30, false)]
    [InlineData("I count, and it is {\"count\": \"seven\"}", 900, false)]
    public async Task ASchemaReplyAfterReasoning_IsCheckedBeforeItIsSent(string script, int maxTokens, bool conforms)
    {
        string body = await OpenAIChat(script, stream: true, loop: false, "\"think\":true," + CountFormat, maxTokens: maxTokens);

        if (!conforms)
        {
            Assert.Contains("invalid_response_error", body);
            Assert.DoesNotContain("data: ", body);
            return;
        }
        List<string> deltas = SseData(body).Select(d => At(d, "choices", 0, "delta", "content")).Where(t => t.Length > 0).ToList();
        Assert.Equal("{\"count\":7,\"unit\":\"p\"}", Assert.Single(deltas));
    }

    /// <summary>
    /// A schema that no grammar is made of (one that says too much of a value in a <c>oneOf</c>, which is not looked into with the request;
    /// definitions that chain thousands deep) is not refused, and its reply is checked when it has ended, streamed or not. With thinking on
    /// that request failed (HTTP 500), and that of a model that writes a header before every reply was held to begin with the document,
    /// thinking or not.
    /// </summary>
    [Theory]
    [InlineData(false, false, "{\"x\": null}", true)]
    [InlineData(false, false, "{\"x\": 7}", false)]
    [InlineData(true, false, "I count.</think>{\"x\": null}", true)]
    [InlineData(true, false, "I count.</think>{\"x\": 7}", false)]
    [InlineData(false, true, "<|message|>{\"x\": null}", true)]
    [InlineData(true, true, "<|channel|>final<|message|>{\"x\": null}", true)]
    [InlineData(false, true, "<|channel|>final<|message|>{\"x\": 7}", false)]
    public async Task ASchemaWithoutAGrammar_IsCheckedWhenTheReplyHasEnded(bool think, bool harmony, string script, bool conforms)
    {
        string schema = "{\"type\":\"object\",\"properties\":{\"x\":{\"anyOf\":[{\"type\":\"null\"},{\"type\":\"object\",\"properties\":{},\"required\":[],\"additionalProperties\":false,\"oneOf\":[{\"allOf\":["
            + "{\"properties\":{" + string.Join(",", Enumerable.Range(0, 200).Select(i => $"\"p{i}\":{{}}")) + "}},{\"oneOf\":[" + string.Join(",", Enumerable.Repeat("{}", 64)) + "]},"
            + string.Join(",", Enumerable.Repeat("{\"oneOf\":[{}]}", 60)) + "]}]}]}},\"required\":[\"x\"],\"additionalProperties\":false}";
        Assert.Contains("too large for a grammar", Assert.Throws<GrammarParseException>(() => Grammar.FromJsonSchema(schema)).Message);
        foreach (bool stream in new[] { false, true })
        {
            string body = await OpenAIChat(script, stream, loop: false, (think ? "\"think\":true," : "")
                + "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"much\",\"strict\":true,\"schema\":" + schema + "}}", harmony: harmony);
            if (!conforms)
            {
                Assert.Contains("invalid_response_error", body);
                Assert.DoesNotContain("data: ", body);
            }
            else if (stream)
                Assert.Equal("{\"x\":null}", Assert.Single(SseData(body).Select(d => At(d, "choices", 0, "delta", "content")).Where(t => t.Length > 0)));
            else
                Assert.Equal("{\"x\":null}", At(JsonDocument.Parse(body).RootElement, "choices", 0, "message", "content"));
        }
    }

    /// <summary>
    /// A stop string may end the reply inside the document, and its finish reason would say "stop" as for a whole one; and a schema whose
    /// root also allows null is one whose reply need not be an object, of which a stream of objects would send nothing, as if all were
    /// well. Such a reply is collected and checked: the client gets one valid document, or an error, and no part of anything else.
    /// </summary>
    [Theory]
    [InlineData("\"stop\":[\"pages\"]", false, 900, null)]
    [InlineData("\"stop\":[\"lines\"]", false, 900, "{\"count\":7,\"unit\":\"pages\"}")]
    [InlineData("\"stop\":[]", true, 20, null)]
    [InlineData("\"stop\":[]", true, 900, "{\"count\":7,\"unit\":\"pages\"}")]
    public async Task ASchemaReplyThatMayEndOtherwise_IsCheckedBeforeItIsSent(string stop, bool orNull, int maxTokens, string? sent)
    {
        const string Script = "{\"count\": 7, \"unit\": \"pages\"}";
        string format = !orNull ? CountFormat : CountFormat.Replace("\"schema\":{\"type\":\"object\"",
            "\"schema\":{\"$ref\":\"#/$defs/reply\",\"$defs\":{\"reply\":{\"type\":[\"object\",\"null\"]") + "}}";
        Assert.NotEqual(orNull, format == CountFormat);
        string body = await OpenAIChat(Script, stream: true, loop: false, stop + "," + format, maxTokens: maxTokens);

        if (sent == null)
        {
            Assert.Contains("invalid_response_error", body);
            Assert.DoesNotContain("data: ", body);
            return;
        }
        Assert.Equal(sent, Assert.Single(SseData(body).Select(d => At(d, "choices", 0, "delta", "content")).Where(t => t.Length > 0)));
        Assert.Contains("\"finish_reason\":\"stop\"", body);
        // (An object is all that such a schema's reply can be: a model that would say null is held to one.)
        if (orNull) Assert.StartsWith("{", At(JsonDocument.Parse(await OpenAIChat("null", stream: false, loop: false, format)).RootElement, "choices", 0, "message", "content"));
    }

    /// <summary>
    /// A grammar does not say everything that a reply is checked for: a list of lists has no end to it, and is read up to 256 levels deep.
    /// What was sent of such a reply cannot be taken back, but its stream ends with the error the whole reply is refused with, not with
    /// the finish reason of a complete one.
    /// </summary>
    [Fact]
    public async Task AStreamedSchemaReplyThatIsNotOfItsSchema_EndsWithAnError()
    {
        const string Lists = "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"lists\",\"strict\":true,\"schema\":{\"type\":\"object\","
            + "\"properties\":{\"of\":{\"$ref\":\"#/$defs/list\"}},\"required\":[\"of\"],\"additionalProperties\":false,"
            + "\"$defs\":{\"list\":{\"type\":\"array\",\"items\":{\"$ref\":\"#/$defs/list\"}}}}}}";
        static string Nested(int levels)
        {
            // (With spaces at irregular places: a text that repeats itself is ended as a loop.)
            string bits = string.Concat(Enumerable.Range(0, 99).Select(i => Convert.ToString(i, 2)))[..levels];
            return "{\"of\": " + bits.Replace("0", "[").Replace("1", "[ ") + bits.Replace("0", "]").Replace("1", "] ") + "}";
        }
        string json = Nested(260);
        string sse = await OpenAIChat(json, stream: true, loop: false, Lists);

        List<JsonElement> data = SseData(sse);
        Assert.Equal(json, string.Concat(data.Select(d => At(d, "choices", 0, "delta", "content"))));
        Assert.Equal("invalid_response_error", At(data[^1], "error", "type"));
        Assert.DoesNotContain("\"finish_reason\":\"stop\"", sse);
        Assert.EndsWith("data: [DONE]", sse.TrimEnd());
        Assert.Contains("invalid_response_error", await OpenAIChat(json, stream: false, loop: false, Lists));
        string taken = await OpenAIChat(Nested(250), stream: false, loop: false, Lists);
        Assert.Equal(Nested(250).Replace(" ", ""), At(JsonDocument.Parse(taken).RootElement, "choices", 0, "message", "content"));
    }

    /// <summary>
    /// GLM-5.3-Flash's prompt opens the reasoning block whatever the request asks, so with thinking off a reply that never closes the
    /// block is held to the reasoning's share of <c>max_tokens</c>. A reply held to a schema from its first token has no reasoning:
    /// it was counted as such all the same, and its document cut at three quarters of the limit.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ASchemaReplyOfAModelWhosePromptOpensTheBlock_IsNotCutAsReasoning(bool stream)
    {
        const int MaxTokens = 512, Budget = 384;
        string varied = string.Concat(Enumerable.Range(0, 140).Select(i => i.ToString("D3")));
        string json = "{\"count\": 7, \"unit\": \"" + varied + "\"}";
        Assert.InRange(json.Length, Budget + 1, MaxTokens - 1);
        string body = await OpenAIChat(json, stream, loop: false, CountFormat, maxTokens: MaxTokens, glm: true);
        Assert.Contains("\"finish_reason\":\"stop\"", body);
        Assert.Contains(varied, stream ? OpenAIDeltas(body).Content : At(JsonDocument.Parse(body).RootElement, "choices", 0, "message", "content"));

        // Without a schema the same model's reply that never closes the block is cut there.
        using JsonDocument cut = JsonDocument.Parse(await OpenAIChat("I count: " + varied + varied, stream: false, loop: false, maxTokens: MaxTokens,
            glm: true, msPerToken: 4));
        Assert.Equal("length", At(cut.RootElement, "choices", 0, "finish_reason"));
        // (Some more tokens may have been drawn before the cut reaches the engine.)
        Assert.InRange(cut.RootElement.GetProperty("usage").GetProperty("completion_tokens").GetInt32(), Budget, MaxTokens - 1);
    }

    [Fact]
    public void AReplyConstrainedFromItsFirstToken_IsNeverPrimedForStrayReasoning()
    {
        var unconstrained = new SamplingConfig();
        var allowList = new SamplingConfig { FirstTokenAllowList = new[] { (int)'{' } };
        Assert.False(OutputParserFactory.ConstrainsReplyStart(unconstrained));
        Assert.True(OutputParserFactory.ConstrainsReplyStart(allowList));

        Assert.True(ChatGenerationPipeline.AnnouncesGenerationSuffix("nemotron_h", ReasoningTemplate, "<think></think>", unconstrained));
        Assert.False(ChatGenerationPipeline.AnnouncesGenerationSuffix("nemotron_h", ReasoningTemplate, "<think></think>", allowList));
        Assert.True(OutputParserFactory.IsAlwaysRequired("nemotron_h", ReasoningTemplate, unconstrained));
        Assert.False(OutputParserFactory.IsAlwaysRequired("nemotron_h", ReasoningTemplate, allowList));
        // A family whose parser is always required keeps it, constrained or not.
        Assert.True(OutputParserFactory.IsAlwaysRequired("gemma4", null, allowList));
        // Gemma 4's open thought channel is announced whatever the sampler does.
        Assert.True(ChatGenerationPipeline.AnnouncesGenerationSuffix("gemma4", null, "<|channel>thought\n", allowList));
    }

    /// <summary>
    /// The pipeline makes the same call for every consumer: it announces the closed block
    /// to the parsers of an unconstrained reply, and not to those of a reply the sampler
    /// shapes from its first token, while the turn's record keeps the prompt's tail either
    /// way.
    /// </summary>
    [Theory]
    [InlineData("none")]
    [InlineData("grammar")]
    [InlineData("allow-list")]
    public async Task ThePipeline_AnnouncesTheClosedBlock_OnlyForAnUnconstrainedReply(string constraint)
    {
        using ModelService service = Service(TagsJson);
        service.LoadModel(_model, null, "cpu");
        ITokenizer tokenizer = service.Model.Tokenizer;
        SamplingConfig sampling = SamplingConfig.Greedy.Clone();
        if (constraint == "grammar")
            sampling.Grammar = TensorSharp.Runtime.Grammar.GrammarLibrary.NewConstraint(
                TensorSharp.Runtime.Grammar.GrammarLibrary.ForJsonObject(tokenizer), tokenizer);
        else if (constraint == "allow-list")
            sampling.FirstTokenAllowList = new[] { (int)'{' };

        var announced = new List<string>();
        var text = new StringBuilder();
        string? recorded = null;
        await foreach (ChatStreamUpdate update in service.ChatStreamWithSkillsAsync(
                           new List<ChatMessage> { new() { Role = "user", Content = "Which tags?" } }, 200,
                           CancellationToken.None, sampling, tools: null, enableThinking: false, skills: null))
        {
            if (update.Done)
                recorded = update.RawGenerationSuffix;
            else if (update.RawGenerationSuffix != null)
                announced.Add(update.RawGenerationSuffix);
            else
                text.Append(update.Piece);
        }

        Assert.Equal(TagsJson, text.ToString());
        Assert.Equal("<think></think>", recorded);
        Assert.Equal(constraint == "none" ? new[] { "<think></think>" } : Array.Empty<string>(), announced);
    }

    // ---------------------------------------------------------------- keep-alives while text is held

    /// <summary>
    /// An append-only stream holds an undecided reply until it is decided, and sends
    /// nothing while it does. At a few tokens a second that passed a proxy's idle timeout
    /// (nginx: 60 s) and the client got a 504. While text is held the stream now sends what
    /// its clients skip: an SSE comment, or an Ollama chunk with an empty message. Here a
    /// reply decoded at about 3 ms a token is held for about 1.5 s against a 60 ms interval.
    /// Through the adapters' own parsers and through the sub-agent root loop, which holds
    /// the text itself and hands the adapter an empty update for each piece it holds.
    /// </summary>
    [Theory]
    [InlineData("openai", false)]
    [InlineData("openai", true)]
    [InlineData("responses", false)]
    [InlineData("responses", true)]
    [InlineData("ollama", false)]
    [InlineData("ollama", true)]
    public async Task AHeldStream_SendsKeepAlivesUntilTheAnswer(string surface, bool loop)
    {
        TimeSpan interval = TimeSpan.FromMilliseconds(60);
        ModelService service = Service(NemotronHLoggedReplies.ToolRoundWithAnswer, msPerToken: 3);
        string selection = LoopField(loop);
        var lines = new List<string>();
        var content = new StringBuilder();
        int keepAlivesBeforeTheAnswer = 0;
        if (surface == "ollama")
        {
            string request = "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"How many lines?\"}],"
                + "\"think\":false,\"stream\":true,\"options\":{\"num_predict\":900}" + selection + "}";
            string body = await Invoke(service, request, Options(skills: false),
                (svc, options, ctx) => new OllamaAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                    NullLoggerFactory.Instance) { KeepAliveInterval = interval }.ChatAsync(ctx));
            foreach (string line in body.Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                using JsonDocument doc = JsonDocument.Parse(line);
                JsonElement root = doc.RootElement;
                string piece = root.TryGetProperty("message", out JsonElement m) && m.TryGetProperty("content", out JsonElement c)
                    ? c.GetString() ?? "" : "";
                bool empty = piece.Length == 0 && !root.GetProperty("done").GetBoolean()
                    && !(m.ValueKind == JsonValueKind.Object && m.TryGetProperty("thinking", out _));
                if (empty && content.Length == 0)
                    keepAlivesBeforeTheAnswer++;
                content.Append(piece);
            }
        }
        else
        {
            string request = surface == "openai"
                ? "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"How many lines?\"}],\"max_tokens\":900,\"stream\":true" + selection + "}"
                : "{\"model\":\"probe.gguf\",\"input\":\"How many lines?\",\"max_output_tokens\":900,\"stream\":true" + selection + "}";
            string body = await Invoke(service, request, Options(skills: false), surface == "openai"
                ? (svc, options, ctx) => new OpenAIChatAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                    NullLoggerFactory.Instance) { KeepAliveInterval = interval }.ChatCompletionsAsync(ctx)
                : async (svc, options, ctx) =>
                {
                    using var store = new InMemoryResponsesStore();
                    await new OpenAIResponsesAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                        NullLoggerFactory.Instance, store) { KeepAliveInterval = interval }.CreateResponseAsync(ctx);
                });
            foreach (string evt in body.Split("\n\n", StringSplitOptions.RemoveEmptyEntries))
            {
                if (evt == ": keep-alive")
                {
                    if (content.Length == 0)
                        keepAlivesBeforeTheAnswer++;
                    continue;
                }
                string? data = evt.Split('\n').FirstOrDefault(l => l.StartsWith("data: ", StringComparison.Ordinal))?.Substring(6);
                if (data == null || data == "[DONE]")
                    continue;
                using JsonDocument doc = JsonDocument.Parse(data);
                JsonElement root = doc.RootElement;
                if (surface == "openai" && root.TryGetProperty("choices", out JsonElement choices) && choices.GetArrayLength() > 0
                    && choices[0].GetProperty("delta").TryGetProperty("content", out JsonElement c) && c.ValueKind == JsonValueKind.String)
                    content.Append(c.GetString());
                if (surface == "responses" && root.TryGetProperty("type", out JsonElement type)
                    && type.GetString() == "response.output_text.delta")
                    content.Append(root.GetProperty("delta").GetString());
            }
        }

        Assert.Equal(Answer, content.ToString().Trim());
        Assert.True(keepAlivesBeforeTheAnswer >= 3, $"{keepAlivesBeforeTheAnswer} keep-alives before the answer");
    }

    // ---------------------------------------------------------------- LFM3: append-only streams are not held

    // As far as detection reads LFM3's template (ChatTemplate.IsLfm3ThinkingOffTemplate): thinking off closes the block.
    private const string Lfm3Template = "{{ '<|im_start|>assistant\n' }}{% if not enable_thinking %}{{ '<think></think>' }}{% endif %}";
    // A verbatim thinking-off reply of LFM3-1.7B-Q4_K_M (Lfm3ThinkingOffReasoningTests).
    private const string Lfm3StrayReply = "Brazil\nArgentina\nChile</think>Brazil\nArgentina\nChile";

    /// <summary>
    /// LFM3's append-only streams (OpenAI here; Ollama and Responses below) stream a thinking-off reply as it is generated,
    /// a stray close and all, as llama.cpp, vLLM and SGLang do: the text arrives in many deltas instead of one after the
    /// close. The non-streaming reply to the same request still returns the stray reasoning apart. Through the adapter's own
    /// parser and through the sub-agent root loop.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Lfm3_OpenAIStream_SendsTheReplyAsItIsGenerated(bool loop)
    {
        string sse = await OpenAIChat(Lfm3StrayReply, stream: true, loop, lfm3: true);
        (string content, string reasoning) = OpenAIDeltas(sse);
        Assert.Equal(Lfm3StrayReply, content);
        Assert.Empty(reasoning);
        int deltas = SseData(sse).Count(d => d.TryGetProperty("choices", out JsonElement c) && c.GetArrayLength() > 0
            && c[0].GetProperty("delta").TryGetProperty("content", out JsonElement t) && t.ValueKind == JsonValueKind.String
            && t.GetString()!.Length > 0);
        Assert.True(deltas >= 10, $"{deltas} content deltas: the reply was held");

        using JsonDocument doc = JsonDocument.Parse(await OpenAIChat(Lfm3StrayReply, stream: false, loop, lfm3: true));
        JsonElement message = doc.RootElement.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("Brazil\nArgentina\nChile", message.GetProperty("content").GetString()!.Trim());
        Assert.Equal("Brazil\nArgentina\nChile", message.GetProperty("reasoning_content").GetString()!.Trim());
    }

    [Fact]
    public async Task Lfm3_OllamaAndResponsesStreams_SendTheReplyAsItIsGenerated()
    {
        string request = "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"Name three.\"}],"
            + "\"think\":false,\"stream\":true,\"options\":{\"num_predict\":900}" + LoopField(false) + "}";
        string ndjson = await Invoke(Service(Lfm3StrayReply, lfm3: true), request, Options(skills: false),
            (svc, options, ctx) => new OllamaAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                NullLoggerFactory.Instance).ChatAsync(ctx));
        var pieces = new List<string>();
        foreach (string line in ndjson.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            using JsonDocument doc = JsonDocument.Parse(line);
            if (doc.RootElement.TryGetProperty("message", out JsonElement m) && m.TryGetProperty("content", out JsonElement c)
                && c.GetString() is { Length: > 0 } piece)
                pieces.Add(piece);
        }
        Assert.Equal(Lfm3StrayReply, string.Concat(pieces));
        Assert.True(pieces.Count >= 10, $"{pieces.Count} Ollama content chunks: the reply was held");

        string responses = "{\"model\":\"probe.gguf\",\"input\":\"Name three.\",\"max_output_tokens\":900,\"stream\":true"
            + LoopField(false) + "}";
        string sse = await Invoke(Service(Lfm3StrayReply, lfm3: true), responses, Options(skills: false),
            async (svc, options, ctx) =>
            {
                using var store = new InMemoryResponsesStore();
                await new OpenAIResponsesAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                    NullLoggerFactory.Instance, store).CreateResponseAsync(ctx);
            });
        var deltas = SseData(sse).Where(d => d.TryGetProperty("type", out JsonElement t) && t.GetString() == "response.output_text.delta")
            .Select(d => d.GetProperty("delta").GetString()).ToList();
        Assert.Equal(Lfm3StrayReply, string.Concat(deltas));
        Assert.True(deltas.Count >= 10, $"{deltas.Count} output_text deltas: the reply was held");
    }

    /// <summary>The Responses API's usage reports the reasoning the reply generated (it was always 0): the stray
    /// reasoning and its close, one character a token here; streamed or not, through the adapter or the root loop.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public async Task Lfm3_ResponsesUsage_CountsTheReasoningTokens(bool stream, bool loop)
    {
        string request = "{\"model\":\"probe.gguf\",\"input\":\"Name three.\",\"max_output_tokens\":900,\"stream\":"
            + (stream ? "true" : "false") + LoopField(loop) + "}";
        string body = await Invoke(Service(Lfm3StrayReply, lfm3: true), request, Options(skills: false),
            async (svc, options, ctx) =>
            {
                using var store = new InMemoryResponsesStore();
                await new OpenAIResponsesAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                    NullLoggerFactory.Instance, store).CreateResponseAsync(ctx);
            });
        JsonElement response = stream
            ? SseData(body).Last(d => d.TryGetProperty("type", out JsonElement t) && t.GetString() == "response.completed")
                .GetProperty("response")
            : JsonDocument.Parse(body).RootElement;
        JsonElement usage = response.GetProperty("usage");
        Assert.Equal("Brazil\nArgentina\nChile</think>".Length,
            usage.GetProperty("output_tokens_details").GetProperty("reasoning_tokens").GetInt32());
        Assert.True(usage.GetProperty("output_tokens").GetInt32() >= Lfm3StrayReply.Length);
    }

    /// <summary>
    /// A whole reply cut short by max_tokens after its stray close reads as its stream did, on every non-streaming
    /// surface, through the adapter's own parser and through the sub-agent root loop: the reasoning and the close stay in
    /// the content (the answer after them is incomplete, and LFM3 stated its result before the close in 5-7 of 200 GSM8K
    /// replies cut so), and none of it is counted as reasoning. The finished reply above keeps the reasoning apart.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Lfm3_AWholeReplyCutShort_ReadsAsItsStream(bool loop)
    {
        // "Brazil\nArgentina\nChile</think>Brazi": 35 one-character tokens, the close among them.
        const int cutAt = 35;
        string cut = Lfm3StrayReply[..cutAt];

        using (JsonDocument doc = JsonDocument.Parse(await OpenAIChat(Lfm3StrayReply, stream: false, loop, lfm3: true, maxTokens: cutAt)))
        {
            JsonElement choice = doc.RootElement.GetProperty("choices")[0];
            Assert.Equal("length", choice.GetProperty("finish_reason").GetString());
            JsonElement message = choice.GetProperty("message");
            Assert.Equal(cut, message.GetProperty("content").GetString());
            Assert.False(message.TryGetProperty("reasoning_content", out JsonElement r) && r.ValueKind == JsonValueKind.String
                && r.GetString()!.Length > 0, "the cut reply's reasoning was put apart");
        }

        string ollama = "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"Name three.\"}],"
            + "\"think\":false,\"stream\":false,\"options\":{\"num_predict\":" + cutAt + "}" + LoopField(loop) + "}";
        string ollamaBody = await Invoke(Service(Lfm3StrayReply, lfm3: true), ollama, Options(skills: false),
            (svc, options, ctx) => new OllamaAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                NullLoggerFactory.Instance).ChatAsync(ctx));
        using (JsonDocument doc = JsonDocument.Parse(ollamaBody))
        {
            Assert.Equal("length", doc.RootElement.GetProperty("done_reason").GetString());
            JsonElement message = doc.RootElement.GetProperty("message");
            Assert.Equal(cut, message.GetProperty("content").GetString());
            Assert.False(message.TryGetProperty("thinking", out JsonElement t) && t.ValueKind == JsonValueKind.String
                && t.GetString()!.Length > 0, "the cut reply's reasoning was put apart");
        }

        string responses = "{\"model\":\"probe.gguf\",\"input\":\"Name three.\",\"max_output_tokens\":" + cutAt
            + ",\"stream\":false" + LoopField(loop) + "}";
        string body = await Invoke(Service(Lfm3StrayReply, lfm3: true), responses, Options(skills: false),
            async (svc, options, ctx) =>
            {
                using var store = new InMemoryResponsesStore();
                await new OpenAIResponsesAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                    NullLoggerFactory.Instance, store).CreateResponseAsync(ctx);
            });
        using (JsonDocument doc = JsonDocument.Parse(body))
        {
            JsonElement response = doc.RootElement;
            Assert.Equal("incomplete", response.GetProperty("status").GetString());
            string text = string.Concat(response.GetProperty("output").EnumerateArray()
                .Where(item => item.GetProperty("type").GetString() == "message")
                .SelectMany(item => item.GetProperty("content").EnumerateArray())
                .Select(part => part.GetProperty("text").GetString()));
            Assert.Equal(cut, text);
            Assert.Equal(0, response.GetProperty("usage").GetProperty("output_tokens_details").GetProperty("reasoning_tokens").GetInt32());
        }
    }

    // ---------------------------------------------------------------- Muse Glimmer 1.5: the prompt closes the reasoning itself

    private const string MuseHeader = " to=user<|message|>";
    /// <summary>A thinking-off, tool-free prompt's end: the reasoning message opened and closed, then the answer's header.</summary>
    private const string MuseDirectAnswer = "<|start|>assistant to=self<|message|><|eom|><|start|>assistant" + MuseHeader;

    /// <summary>
    /// Every surface gives its client the reply as the answer, from its first character: no reasoning (not an empty block
    /// either) and nothing of the framing, whether the prompt wrote the header or, with the sub-agent tools declared, the
    /// model did.
    /// </summary>
    [Theory]
    [InlineData("chat", true, false)]
    [InlineData("chat", false, false)]
    [InlineData("chat", true, true)]
    [InlineData("chat", false, true)]
    [InlineData("responses", true, false)]
    [InlineData("responses", false, false)]
    [InlineData("responses", true, true)]
    [InlineData("messages", true, false)]
    [InlineData("messages", false, false)]
    [InlineData("messages", true, true)]
    [InlineData("ollama", true, false)]
    [InlineData("ollama", false, false)]
    [InlineData("ollama", true, true)]
    public async Task Muse15_AClientGetsTheAnswerAlone(string surface, bool stream, bool loop)
    {
        (string text, int pieces, string body) = await Muse(surface, stream, loop, Answer);

        Assert.Equal(Answer, text);
        Assert.DoesNotMatch("\"type\":\"(thinking|reasoning|response\\.reasoning[^\"]*)\"|\"(thinking|reasoning_content)\":\"", body);
        Assert.DoesNotMatch(@"to=(self|user)|<\||u003C\|", body);
        Assert.True(pieces >= (stream ? 10 : 1), $"{pieces} pieces: the reply was held");
        Assert.Contains((loop ? "<|eot|><|start|>assistant" + MuseHeader : "<|eot|>" + MuseDirectAnswer) + Answer, _muse!.Fed.ToString());
    }

    /// <summary>A structured reply is the object from its first token, whole and streamed.</summary>
    [Theory]
    [InlineData("json_object", true)]
    [InlineData("json_object", false)]
    [InlineData("json_schema", true)]
    [InlineData("json_schema", false)]
    public async Task Muse15_AStructuredReplyArrivesWhole(string kind, bool stream)
    {
        string format = kind == "json_object" ? "{\"type\":\"json_object\"}"
            : "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"count\",\"strict\":true,\"schema\":{\"type\":\"object\","
              + "\"properties\":{\"count\":{\"type\":\"integer\"}},\"required\":[\"count\"],\"additionalProperties\":false}}}";
        (string text, int pieces, string body) = await Muse("chat", stream, loop: false, "{\"count\":7}", "\"response_format\":" + format);

        Assert.Equal("{\"count\":7}", text);
        Assert.True(stream ? pieces >= 5 : pieces == 1, $"{pieces} pieces");
        Assert.DoesNotContain("reasoning_content\":\"", body);
        Assert.Contains(MuseDirectAnswer + "{\"count\":7}", _muse!.Fed.ToString());
    }

    /// <summary>The page gets the answer token by token, with nothing to take back and no thinking section, on each of its paths.</summary>
    [Theory]
    [InlineData(WebUiPath.Plain)]
    [InlineData(WebUiPath.Skills)]
    [InlineData(WebUiPath.Agents)]
    public async Task Muse15_ThePageShowsTheAnswerAlone(WebUiPath path)
    {
        List<Frame> frames = await WebUi(MuseHeader + Answer, path, think: false, muse: true);

        Assert.DoesNotContain(frames, f => f.Thinking != null || f.Replace != null);
        Assert.Equal(Answer, string.Concat(frames.Select(f => f.Token)));
        Assert.True(frames.Count(f => f.Token is { Length: > 0 }) >= 10, "the reply was held");
        Assert.Equal(path == WebUiPath.Plain, _muse!.Fed.ToString().Contains(MuseDirectAnswer + Answer, StringComparison.Ordinal));
    }

    /// <summary>A surface's answer to one question: the reply's text, in how many pieces it came, and the whole response.</summary>
    private async Task<(string Text, int Pieces, string Body)> Muse(string surface, bool stream, bool loop, string reply, string extra = "")
    {
        string request = "{\"model\":\"probe.gguf\",\"stream\":" + (stream ? "true" : "false") + LoopField(loop) + (extra.Length == 0 ? "" : "," + extra)
            + (surface == "responses" ? ",\"input\":\"How many lines?\",\"max_output_tokens\":900}"
                : ",\"messages\":[{\"role\":\"user\",\"content\":\"How many lines?\"}],"
                  + (surface == "ollama" ? "\"think\":false,\"options\":{\"num_predict\":900}}" : "\"max_tokens\":900}"));
        // The header is the reply's when the prompt did not write it: the script goes on from what the prompt ends with.
        string body = await Invoke(Service(MuseHeader + reply, muse: true), request, Options(skills: false), async (svc, options, ctx) =>
        {
            using var store = new InMemoryResponsesStore();
            await (surface switch
            {
                "chat" => new OpenAIChatAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(), NullLoggerFactory.Instance).ChatCompletionsAsync(ctx),
                "responses" => new OpenAIResponsesAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(), NullLoggerFactory.Instance, store).CreateResponseAsync(ctx),
                "messages" => new AnthropicMessagesAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(), NullLoggerFactory.Instance).MessagesAsync(ctx),
                _ => new OllamaAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(), NullLoggerFactory.Instance).ChatAsync(ctx),
            });
        });
        IEnumerable<JsonElement> parts = stream && surface != "ollama" ? SseData(body)
            : body.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(line => JsonDocument.Parse(line).RootElement);
        List<string> pieces = parts.Select(part => (surface, stream) switch
        {
            ("chat", true) => At(part, "choices", 0, "delta", "content"),
            ("chat", false) => At(part, "choices", 0, "message", "content"),
            ("responses", true) => At(part, "type") == "response.output_text.delta" ? At(part, "delta") : "",
            ("responses", false) => At(part, "output", 0, "content", 0, "text"),
            ("messages", true) => At(part, "delta", "text"),
            ("messages", false) => At(part, "content", 0, "text"),
            _ => At(part, "message", "content"),
        }).Where(piece => piece.Length > 0).ToList();
        return (string.Concat(pieces), pieces.Count, body);
    }

    /// <summary>The string at a path of property names and array indexes, or empty.</summary>
    private static string At(JsonElement element, params object[] path)
    {
        foreach (object step in path)
        {
            if (step is string name ? element.ValueKind != JsonValueKind.Object || !element.TryGetProperty(name, out element)
                : element.ValueKind != JsonValueKind.Array || element.GetArrayLength() <= (int)step)
                return "";
            if (step is int index)
                element = element[index];
        }
        return element.ValueKind == JsonValueKind.String ? element.GetString()! : "";
    }

    // ---------------------------------------------------------------- surfaces

    private Task<string> OpenAIChat(string script, bool stream, bool loop, string extra = "", bool lfm3 = false,
        int maxTokens = 900, bool glm = false, int msPerToken = 0, bool harmony = false)
    {
        string request = "{\"model\":\"probe.gguf\",\"messages\":[{\"role\":\"user\",\"content\":\"How many lines?\"}],"
            + "\"max_tokens\":" + maxTokens + ",\"stream\":" + (stream ? "true" : "false") + LoopField(loop)
            + (extra.Length == 0 ? "" : "," + extra) + "}";
        return Invoke(Service(script, msPerToken, lfm3: lfm3, glm: glm, harmony: harmony), request, Options(skills: false),
            (svc, options, ctx) => new OpenAIChatAdapter(svc, options, Uploads(), Registry(false), null, Workspaces(),
                NullLoggerFactory.Instance).ChatCompletionsAsync(ctx));
    }

    private async Task<List<Frame>> WebUi(string script, WebUiPath path, bool think, int maxTokens = 900, bool muse = false)
    {
        using ModelService service = Service(script, muse: muse);
        service.LoadModel(_model, null, "cpu");
        var sessions = new SessionManager();
        ChatSession session = sessions.CreateSession();
        bool skills = path == WebUiPath.Skills;
        var chat = new WebUiChatService(service, sessions, Options(skills), Uploads(), Registry(skills),
            codeRunner: null, Workspaces(), codeArtifacts: null, NullLoggerFactory.Instance);
        var request = new Dictionary<string, object>
        {
            ["sessionId"] = session.Id,
            ["messages"] = new[] { new { role = "user", content = "How many lines does notes.txt have?" } },
            ["think"] = think,
            ["maxTokens"] = maxTokens,
            ["skills"] = skills ? new[] { "notes" } : Array.Empty<string>(),
        };
        if (path != WebUiPath.Agents)
            request["multi_agent"] = false;
        JsonElement body = JsonSerializer.Deserialize<JsonElement>(JsonSerializer.Serialize(request));

        var frames = new List<Frame>();
        await foreach (object frame in chat.ChatStreamAsync(body, CancellationToken.None))
            frames.Add(Frame.Of(frame));
        Assert.DoesNotContain(frames, f => f.Error != null);
        return frames;
    }

    private sealed record Frame(string? Token, string? Thinking, string? Replace, string? Error, string Json)
    {
        public static Frame Of(object frame)
        {
            string json = JsonSerializer.Serialize(frame);
            using JsonDocument doc = JsonDocument.Parse(json);
            JsonElement root = doc.RootElement;
            return new Frame(Text(root, "token"), Text(root, "thinking"), Text(root, "replace"), Text(root, "error"), json);
        }

        private static string? Text(JsonElement root, string name)
            => root.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
    }

    private static (string Content, string Reasoning) OpenAIDeltas(string sse)
    {
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        foreach (JsonElement data in SseData(sse))
        {
            if (!data.TryGetProperty("choices", out JsonElement choices) || choices.GetArrayLength() == 0)
                continue;
            JsonElement delta = choices[0].GetProperty("delta");
            if (delta.TryGetProperty("content", out JsonElement c) && c.ValueKind == JsonValueKind.String)
                content.Append(c.GetString());
            if (delta.TryGetProperty("reasoning_content", out JsonElement r) && r.ValueKind == JsonValueKind.String)
                reasoning.Append(r.GetString());
        }
        return (content.ToString(), reasoning.ToString());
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

    private async Task<string> Invoke(ModelService service, string request, ServerHostingOptions options,
        Func<ModelService, ServerHostingOptions, HttpContext, Task> call)
    {
        var context = new DefaultHttpContext();
        context.Request.Body = new MemoryStream(Encoding.UTF8.GetBytes(request));
        context.Request.ContentType = "application/json";
        context.Response.Body = new MemoryStream();
        using (service)
        {
            // Loaded first, as the host loads it at startup: a request's plan is made from
            // the loaded model's family before the guard would load it.
            service.LoadModel(_model, null, options.DefaultBackend);
            await call(service, options, context);
        }
        context.Response.Body.Position = 0;
        return await new StreamReader(context.Response.Body).ReadToEndAsync();
    }

    private ScriptModel? _muse;

    private ModelService Service(string script, int msPerToken = 0, bool lfm3 = false, bool muse = false, bool glm = false, bool harmony = false)
    {
        var service = new ModelService(NullLogger<ModelService>.Instance,
            (path, _, _, _) => lfm3
                ? new ScriptModel(path, Lfm3Template, script, msPerToken, "lfm3", "<|im_start|>assistant\n")
                : muse ? _muse = new ScriptModel(path, MuseGlimmer15ProtocolTests.Template, script, msPerToken, "muse-glimmer-1.5", "<|start|>assistant")
                : glm ? new ScriptModel(path, null, script, msPerToken, "glm5next", "<|assistant|><think>")
                : harmony ? new ScriptModel(path, null, script, msPerToken, "gpt-oss", "<|start|>assistant")
                : new ScriptModel(path, ReasoningTemplate, script, msPerToken));
        service.EngineHost.SchedulerConfigOverride = new SchedulerConfig
        {
            BlockSize = 16, NumBlocks = 2_048, MaxNumRunningSequences = 2,
            MaxNumBatchedTokens = 4_096, MaxPrefillChunkSize = 4_096, SoloPrefillChunkSize = 4_096,
            EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
        };
        return service;
    }

    private ServerHostingOptions Options(bool skills)
    {
        var args = new List<string> { "--model", _model, "--backend", "cpu", "--max-tokens", "900" };
        if (skills) args.AddRange(new[] { "--skills-dir", _skills });
        else args.Add("--no-skills");
        return ServerOptionsBuilder.Build(args.ToArray(), _root);
    }

    private SkillRegistry Registry(bool skills)
        => new(new SkillRegistryOptions { Roots = skills ? new[] { _skills } : Array.Empty<string>() });

    private UploadStoragePolicy Uploads() => new(Path.Combine(_root, "uploads"));

    private SessionWorkspaceManager Workspaces() => new(Path.Combine(_root, "workspaces"));

    // ---------------------------------------------------------------- the model

    /// <summary>
    /// A nemotron_h model with the Reasoning-128K template that writes <c>script</c> one
    /// character per token after the generation prompt (the last assistant marker and the
    /// block the prompt opened or closed), then EOS. It finds where the reply starts in the
    /// tokens it has been fed, so it answers whatever prompt a surface renders.
    /// </summary>
    private sealed class ScriptModel : ModelBase
    {
        private readonly string AssistantMarker;
        private readonly string _script;
        private readonly StringBuilder _seen = new();

        /// <summary>Everything the model was ever given, prompts and replies.</summary>
        public StringBuilder Fed { get; } = new();

        private readonly int _msPerToken;

        public ScriptModel(string path, string? template, string script, int msPerToken, string architecture = "nemotron_h",
            string assistantMarker = "<SPECIAL_11>Assistant\n") : base(path, BackendType.Cpu)
        {
            _script = script;
            _msPerToken = msPerToken;
            AssistantMarker = assistantMarker;
            Config = new ModelConfig { Architecture = architecture, VocabSize = 128, NumLayers = 1, ChatTemplate = template };
            Tokenizer = new CharTokenizer();
            _maxContextLength = 32_768;
        }

        public override bool SupportsKVStateSnapshot => true;
        public override bool SupportsCrossSequenceKvReuse => false;
        public override string KVStateFingerprint => "nemotron-thinkoff-serving";
        public override long ComputeKVBlockByteSize(int tokenCount) => 4L * tokenCount;
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination) => true;
        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source) => true;

        protected override float[] ForwardCore(int[] tokens)
        {
            if (_msPerToken > 0 && tokens.Length == 1)
                Thread.Sleep(_msPerToken);
            foreach (int token in tokens)
            {
                _seen.Append((char)token);
                Fed.Append((char)token);
            }
            var logits = new float[128];
            logits[Next()] = 10;
            return logits;
        }

        private int Next()
        {
            string seen = _seen.ToString();
            int start = seen.LastIndexOf(AssistantMarker, StringComparison.Ordinal);
            if (start < 0)
                return 1;
            start += AssistantMarker.Length;
            if (seen.AsSpan(start).StartsWith("<think></think>"))
                start += "<think></think>".Length;
            else if (seen.AsSpan(start).StartsWith("<think>\n"))
                start += "<think>\n".Length;
            int at = seen.Length - start;
            return at < _script.Length ? _script[at] : 1;
        }

        protected override void ResetKVCacheCore() => _seen.Clear();
    }

    /// <summary>One token per character; anything outside ASCII is read as '?', which no
    /// script and no marker uses.</summary>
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
