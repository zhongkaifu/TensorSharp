// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Net;
using System.Net.Sockets;
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Realtime;

namespace InferenceWeb.Tests;

/// <summary>OpenAI's Realtime protocol (its general availability's shapes) over the live conversation's engine: what a client's
/// messages do, what is wrong with those that do nothing, and what the client is sent.</summary>
public sealed class OpenAIRealtimeProtocolTests
{
    private static OpenAIRealtimeProtocol Protocol(ScriptedRealtimeModel model)
        => new(model, name => name is "scripted" or "scripted.gguf", new SamplingDefaults(new SamplingConfig { Temperature = 0.6f, TopP = 0.95f, TopK = 20 }), NullLogger.Instance);

    /// <summary>A session as a client of the protocol has it.</summary>
    private sealed class Client : IAsyncDisposable
    {
        public Client(ScriptedRealtimeModel model = null, bool transcribes = false)
        {
            Model = model ?? new ScriptedRealtimeModel();
            Protocol = OpenAIRealtimeProtocolTests.Protocol(Model);
            Talk = new RealtimeTalk(Protocol.Defaults(transcribes), Model);
        }

        public ScriptedRealtimeModel Model { get; }

        public OpenAIRealtimeProtocol Protocol { get; }

        public RealtimeTalk Talk { get; }

        public ValueTask DisposeAsync() => Talk.DisposeAsync();

        public void Send(string json) => Protocol.Take(Talk.Session, Encoding.UTF8.GetBytes(json));

        /// <summary>Every message so far.</summary>
        public JsonElement[] Received() => Talk.Told.SelectMany(told => Protocol.Messages(told)).Select(message => JsonDocument.Parse(message).RootElement).ToArray();

        /// <summary>The messages that a request brings.</summary>
        public async Task<JsonElement[]> Ask(string json)
        {
            await Talk.Settle();
            int before = Talk.Told.Count;
            Send(json);
            await Talk.Settle();
            return Talk.Told.Skip(before).SelectMany(told => Protocol.Messages(told)).Select(message => JsonDocument.Parse(message).RootElement).ToArray();
        }

        /// <summary>The session after an update of it.</summary>
        public async Task<JsonElement> Update(string session)
        {
            JsonElement told = Assert.Single(await Ask($$"""{"type":"session.update","session":{{session}}}"""));
            Assert.Equal("session.updated", told.GetProperty("type").GetString());
            return told.GetProperty("session");
        }
    }

    private static void Same(string expected, JsonElement actual, params string[] without)
    {
        JsonNode have = JsonNode.Parse(actual.GetRawText());
        foreach (string name in without) Assert.True(have.AsObject().Remove(name), $"no '{name}' in {actual}");
        Assert.True(JsonNode.DeepEquals(JsonNode.Parse(expected), have), $"expected {expected}\nactual   {actual}");
    }

    // ================================================================ the session

    [Fact]
    public async Task ASessionBeginsWithWhatItsModelCanDo()
    {
        await using var plain = new Client();
        await plain.Talk.Settle();
        JsonElement created = Assert.Single(plain.Received());
        Assert.StartsWith("event_", created.GetProperty("event_id").GetString());
        Assert.StartsWith("sess_", created.GetProperty("session").GetProperty("id").GetString());
        Assert.Equal("session.created", created.GetProperty("type").GetString());
        Same("""
            {"type":"realtime","object":"realtime.session","model":"scripted","output_modalities":["audio"],"instructions":"","tools":[],"tool_choice":"auto",
             "parallel_tool_calls":true,"max_output_tokens":"inf","truncation":"auto","reasoning":null,"user_time":null,"tracing":null,"prompt":null,"include":null,
             "audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":null,"noise_reduction":null,
                               "turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":500,"idle_timeout_ms":null,"create_response":true,"interrupt_response":true}},
                      "output":{"format":{"type":"audio/pcm","rate":24000},"voice":"one","speed":1,"language":null,"temperature":null,"seed":null}}}
            """, created.GetProperty("session"), "id");

        await using var judging = new Client(new ScriptedRealtimeModel { TurnPolicy = ScriptedRealtimeModel.Judge });
        await judging.Talk.Settle();
        Same("""{"type":"semantic_vad","eagerness":"auto","create_response":true,"interrupt_response":true}""",
            Assert.Single(judging.Received()).GetProperty("session").GetProperty("audio").GetProperty("input").GetProperty("turn_detection"));

        await using var silent = new Client(new ScriptedRealtimeModel { Voices = Array.Empty<string>() });
        await silent.Talk.Settle();
        JsonElement session = Assert.Single(silent.Received()).GetProperty("session");
        Assert.Equal("text", Assert.Single(session.GetProperty("output_modalities").EnumerateArray()).GetString());
        Assert.Equal(JsonValueKind.Null, session.GetProperty("audio").GetProperty("output").ValueKind);
        JsonElement refused = Assert.Single(await silent.Ask("""{"type":"session.update","session":{"type":"realtime","output_modalities":["audio"]}}"""));
        Assert.Equal("session.output_modalities", refused.GetProperty("error").GetProperty("param").GetString());
    }

    [Fact]
    public async Task AnUpdateIsEchoedAsItHolds()
    {
        await using var client = new Client(new ScriptedRealtimeModel { TurnPolicy = ScriptedRealtimeModel.Judge });
        JsonElement session = await client.Update("""
            {"type":"realtime","model":"scripted","instructions":"Be brief.","output_modalities":["audio"],"max_output_tokens":128,"truncation":"disabled","parallel_tool_calls":false,
             "tools":[{"type":"function","name":"weather","description":"The weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],
             "tool_choice":{"type":"function","name":"weather"},"reasoning":{"effort":"low","instructions":"It is noon."},"user_time":"2026-12-31T12:00:00-08:00",
             "audio":{"input":{"format":{"type":"audio/pcmu"},"transcription":{"model":"whisper-1","language":"zh","prompt":"names"},
                               "turn_detection":{"type":"server_vad","threshold":0.7,"prefix_padding_ms":100,"silence_duration_ms":700,"create_response":false,"interrupt_response":false}},
                      "output":{"format":{"type":"audio/pcma"},"voice":"Two","speed":1.0,"language":"zh","temperature":0.5,"seed":7}}}
            """);
        Same("""
            {"type":"realtime","object":"realtime.session","model":"scripted","output_modalities":["audio"],"instructions":"Be brief.",
             "tools":[{"type":"function","name":"weather","description":"The weather of a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],
             "tool_choice":{"type":"function","name":"weather"},"parallel_tool_calls":false,"max_output_tokens":128,"truncation":"disabled","reasoning":{"instructions":"It is noon."},"user_time":"2026-12-31T12:00:00-08:00","tracing":null,"prompt":null,"include":null,
             "audio":{"input":{"format":{"type":"audio/pcmu"},"transcription":{"model":"scripted","language":"zh","prompt":null},"noise_reduction":null,
                               "turn_detection":{"type":"server_vad","threshold":0.7,"prefix_padding_ms":100,"silence_duration_ms":700,"idle_timeout_ms":null,"create_response":false,"interrupt_response":false}},
                      "output":{"format":{"type":"audio/pcma"},"voice":"two","speed":1,"language":"zh","temperature":0.5,"seed":7}}}
            """, session, "id");

        // What an update does not name stays.
        session = await client.Update("""{"type":"realtime","tools":null,"tool_choice":"none","audio":{"output":{"voice":"one"}},"max_output_tokens":"inf"}""");
        Assert.Equal(("Be brief.", 0, "none", "inf"), (session.GetProperty("instructions").GetString(), session.GetProperty("tools").GetArrayLength(),
            session.GetProperty("tool_choice").GetString(), session.GetProperty("max_output_tokens").GetString()));
        Assert.Equal("It is noon.", (await client.Update("""{"reasoning":{"effort":"high"}}""")).GetProperty("reasoning").GetProperty("instructions").GetString());
        client.Send("""{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Hello!"}]}}""");
        client.Send("""{"type":"response.create"}""");
        Assert.Equal("It is noon.", (await client.Model.NextReply()).Request.ReasoningInstructions);
        foreach (string none in new[] { "null", """{"instructions":null}""" })
            Assert.Equal(JsonValueKind.Null, (await client.Update($$"""{"reasoning":{{none}}}""")).GetProperty("reasoning").ValueKind);
        JsonElement audio = session.GetProperty("audio");
        Assert.Equal(("one", "audio/pcma"), (audio.GetProperty("output").GetProperty("voice").GetString(), audio.GetProperty("output").GetProperty("format").GetProperty("type").GetString()));
        Assert.Equal(700, audio.GetProperty("input").GetProperty("turn_detection").GetProperty("silence_duration_ms").GetInt32());

        // A form's empty field names no language.
        session = await client.Update("""{"type":"realtime","audio":{"input":{"transcription":{"language":""}},"output":{"language":" "}}}""");
        audio = session.GetProperty("audio");
        Assert.Equal((JsonValueKind.Null, JsonValueKind.Null), (audio.GetProperty("input").GetProperty("transcription").GetProperty("language").ValueKind,
            audio.GetProperty("output").GetProperty("language").ValueKind));

        // "auto" is the one the user speaks, until another is named.
        foreach ((string given, string told) in new[] { ("Auto", "auto"), ("zh", "zh"), ("auto", "auto"), ("", null) })
        {
            session = await client.Update("{\"type\":\"realtime\",\"audio\":{\"output\":{\"language\":\"" + given + "\"}}}");
            Assert.Equal(told, session.GetProperty("audio").GetProperty("output").GetProperty("language").GetString());
        }
    }

    [Theory]
    // The client asks for no silence of its own: the model is asked where it can tell.
    [InlineData("""{"type":"server_vad"}""", true, 0, true, 500, null, """{"type":"server_vad","threshold":0.5,"prefix_padding_ms":500,"silence_duration_ms":null,"idle_timeout_ms":null,"create_response":true,"interrupt_response":true}""")]
    [InlineData("""{"type":"server_vad"}""", false, 0, true, 500, null, """{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":500,"idle_timeout_ms":null,"create_response":true,"interrupt_response":true}""")]
    [InlineData("""{"type":"server_vad","silence_duration_ms":200,"threshold":null}""", true, 0, false, 200, null, """{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":200,"idle_timeout_ms":null,"create_response":true,"interrupt_response":true}""")]
    [InlineData("""{"type":"semantic_vad","eagerness":"low"}""", true, 8, true, 1000, "low", """{"type":"semantic_vad","eagerness":"low","create_response":true,"interrupt_response":true}""")]
    [InlineData("""{"type":"semantic_vad","eagerness":"medium","create_response":null}""", true, 4, true, 500, "medium", """{"type":"semantic_vad","eagerness":"medium","create_response":true,"interrupt_response":true}""")]
    [InlineData("""{"type":"semantic_vad","eagerness":"high","interrupt_response":false}""", false, 2, true, 300, "high", """{"type":"semantic_vad","eagerness":"high","create_response":true,"interrupt_response":false}""")]
    [InlineData("""{"type":"semantic_vad"}""", true, 0, true, 500, "auto", """{"type":"semantic_vad","eagerness":"auto","create_response":true,"interrupt_response":true}""")]
    [InlineData("null", true, 0, false, 0, null, "null")]
    public async Task TheEndOfATurnIsFoundAsTheClientAsks(string asked, bool judges, int longest, bool asksModel, int silence, string eagerness, string echoed)
    {
        await using var client = new Client(new ScriptedRealtimeModel { TurnPolicy = judges ? ScriptedRealtimeModel.Judge : null });
        JsonElement session = await client.Update($$$$"""{"type":"realtime","audio":{"input":{"turn_detection":{{{{asked}}}}}}}""");
        Same(echoed, session.GetProperty("audio").GetProperty("input").GetProperty("turn_detection"));
        RealtimeTurnDetection detection = client.Talk.Told.OfType<RealtimeSessionChanged>().Last().Options.TurnDetection;
        if (asked == "null")
        {
            Assert.Null(detection);
            return;
        }
        Assert.Equal((asksModel, TimeSpan.FromMilliseconds(silence), longest == 0 ? null : TimeSpan.FromSeconds(longest), eagerness),
            (detection.AsksModel, detection.Silence, detection.LongestSilence, detection.Eagerness));
    }

    [Fact]
    public async Task TheTextsSamplingIsTheHostsUnlessTheClientSays()
    {
        await using var client = new Client();
        await client.Talk.Speak(1.0);
        await client.Talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await client.Model.NextReply();
        Assert.Null(reply.Request.Sampling);
        await client.Update("""{"type":"realtime","temperature":0,"seed":3}""");
        await client.Update("""{"type":"realtime","top_p":0.5}""");
        SamplingConfig sampling = client.Talk.Told.OfType<RealtimeSessionChanged>().Last().Options.Sampling;
        Assert.Equal((0f, 0.5f, 20, 3), (sampling.Temperature, sampling.TopP, sampling.TopK, sampling.Seed));
    }

    [Fact]
    public async Task ATranscriptionSessionWritesDownAndSaysSo()
    {
        await using var client = new Client(transcribes: true);
        await client.Talk.Settle();
        JsonElement created = Assert.Single(client.Received()).GetProperty("session");
        Same("""
            {"type":"transcription","object":"realtime.transcription_session","include":null,
             "audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"transcription":{"model":"scripted","language":null,"prompt":null},"noise_reduction":null,
                               "turn_detection":{"type":"server_vad","threshold":0.5,"prefix_padding_ms":300,"silence_duration_ms":500,"idle_timeout_ms":null,"create_response":true,"interrupt_response":true}}}}
            """, created, "id");
        JsonElement session = await client.Update("""{"type":"transcription","audio":{"input":{"transcription":{"language":"en"}}}}""");
        Assert.Equal("en", session.GetProperty("audio").GetProperty("input").GetProperty("transcription").GetProperty("language").GetString());
        await client.Talk.Speak(1.0);
        await client.Talk.Pause(0.7);
        (await client.Model.NextClip()).Say("Hel", "lo.");
        await client.Talk.Next<RealtimeTranscriptDone>();
        JsonElement[] written = client.Received().Where(message => message.GetProperty("type").GetString().Contains("transcription.")).ToArray();
        Assert.Equal(3, written.Length);
        string item = written[0].GetProperty("item_id").GetString();
        Same($$"""{"type":"conversation.item.input_audio_transcription.delta","item_id":"{{item}}","content_index":0,"delta":"Hel"}""", written[0], "event_id");
        Assert.Equal(2, written[2].GetProperty("usage").GetProperty("seconds").GetInt32());   // 1.5 s: whole seconds are billed
        Same($$"""{"type":"conversation.item.input_audio_transcription.completed","item_id":"{{item}}","content_index":0,"transcript":"Hello."}""", written[2], "event_id", "usage");

        await using var listener = new Client(new ScriptedRealtimeModel { Transcribes = false });
        JsonElement refused = Assert.Single(await listener.Ask("""{"type":"session.update","session":{"type":"transcription"}}"""));
        Assert.Equal("session.type", refused.GetProperty("error").GetProperty("param").GetString());
    }

    // ================================================================ what a client sends wrongly

    [Theory]
    [InlineData("{", "invalid_json", null)]
    [InlineData("[]", "invalid_type", null)]
    [InlineData("""{"event_id":"mine"}""", "missing_required_parameter", "type")]
    [InlineData("""{"event_id":"mine","type":42}""", "invalid_value", "type")]
    [InlineData("""{"event_id":"mine","type":"input_audio_buffer.append2"}""", "invalid_value", "type")]
    [InlineData("""{"event_id":"mine","type":"session.update"}""", "missing_required_parameter", "session")]
    [InlineData("""{"event_id":"mine","type":"session.update","session":[]}""", "invalid_type", "session")]
    [InlineData("""{"event_id":"mine","type":"input_audio_buffer.append"}""", "missing_required_parameter", "audio")]
    [InlineData("""{"event_id":"mine","type":"input_audio_buffer.append","audio":"***"}""", "invalid_value", "audio")]
    [InlineData("""{"event_id":"mine","type":"input_audio_buffer.append","audio":"AAAA"}""", "invalid_value", "audio")]
    [InlineData("""{"event_id":"mine","type":"input_audio_buffer.commit"}""", "input_audio_buffer_commit_empty", null)]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create"}""", "missing_required_parameter", "item")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"message","content":[]}}""", "missing_required_parameter", "item.role")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"message","role":"tool","content":[]}}""", "invalid_value", "item.role")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"message","role":"user"}}""", "missing_required_parameter", "item.content")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text"}]}}""", "missing_required_parameter", "item.content[0].text")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"a"},{"type":"input_image","image_url":"data:"}]}}""", "unsupported_parameter", "item.content[1].type")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"message","role":"assistant","content":[{"type":"input_audio","audio":"AAA="}]}}""", "invalid_value", "item.content[0].type")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"function_call","name":"f","call_id":"c","arguments":"[1]"}}""", "invalid_value", "item.arguments")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"function_call_output","output":"x"}}""", "missing_required_parameter", "item.call_id")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"function_call_output","call_id":"none","output":"x"}}""", "invalid_tool_call_id", "item.call_id")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"mcp_call"}}""", "invalid_value", "item.type")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"id":"","role":"user","content":[]}}""", "invalid_value", "item.id")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.delete"}""", "missing_required_parameter", "item_id")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.delete","item_id":"none"}""", "item_delete_invalid_item_id", "item_id")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.truncate","item_id":"none","content_index":1,"audio_end_ms":5}""", "invalid_value", "content_index")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.truncate","item_id":"none","content_index":0,"audio_end_ms":-5}""", "invalid_value", "audio_end_ms")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.truncate","item_id":"none","content_index":0,"audio_end_ms":5}""", "item_truncate_invalid_item_id", "item_id")]
    [InlineData("""{"event_id":"mine","type":"response.cancel"}""", "response_cancel_not_active", null)]
    [InlineData("""{"event_id":"mine","type":"response.create"}""", "invalid_value", null)]
    [InlineData("""{"event_id":"mine","type":"response.create","response":{"modalities":["text"]}}""", "unknown_parameter", "response.modalities")]
    [InlineData("""{"event_id":"mine","type":"response.create","response":{"conversation":"other"}}""", "invalid_value", "response.conversation")]
    [InlineData("""{"event_id":"mine","type":"response.create","response":{"max_output_tokens":0}}""", "invalid_value", "response.max_output_tokens")]
    [InlineData("""{"event_id":"mine","type":"response.create","response":{"metadata":{"a":1}}}""", "invalid_value", "response.metadata.a")]
    [InlineData("""{"event_id":"mine","type":"response.create","response":{"prompt":{"id":"p"}}}""", "unsupported_parameter", "response.prompt")]
    [InlineData("""{"event_id":"mine","type":"response.create","response":{"tools":[],"tool_choice":"required"}}""", "invalid_value", "response.tool_choice")]
    [InlineData("""{"event_id":"mine","type":"response.create","response":{"input":[{"type":"item_reference","id":"none"}]}}""", "item_reference_invalid_item_id", "item_id")]
    // JSON can escape half of a character, which is no text.
    [InlineData("""{"event_id":"\ud800","type":"response.cancel"}""", "invalid_value", "event_id")]
    [InlineData("""{"event_id":"mine","type":"\ud800"}""", "invalid_value", "type")]
    [InlineData("""{"event_id":"mine","type":"response.cancel","ty\ud800pe":"x"}""", "invalid_value", null)]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"role":"user","content":[{"type":"input_text","text":"\udc00"}]}}""", "invalid_value", "item.content[0].text")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"function_call","name":"f","call_id":"c","arguments":"{\"a\":\"\\ud800\"}"}}""", "invalid_value", "item.arguments")]
    [InlineData("""{"event_id":"mine","type":"conversation.item.create","item":{"type":"function_call","name":"f","call_id":"c","arguments":"{\"\\ud800\":1}"}}""", "invalid_value", "item.arguments")]
    [InlineData("""{"event_id":"mine","type":"response.create","response":{"metadata":{"a\ud800":"b"}}}""", "invalid_value", null)]
    public async Task WhatIsWrongWithAMessageIsTold(string message, string code, string param)
    {
        await using var client = new Client();
        JsonElement told = Assert.Single(await client.Ask(message));
        Assert.Equal("error", told.GetProperty("type").GetString());
        JsonElement error = told.GetProperty("error");
        Assert.Equal((code, param), (error.GetProperty("code").GetString(), error.GetProperty("param").GetString()));
        Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
        Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
        Assert.Equal(message.Contains("mine") ? "mine" : null, error.GetProperty("event_id").GetString());
        // The session goes on.
        Assert.Equal("input_audio_buffer.cleared", Assert.Single(await client.Ask("""{"type":"input_audio_buffer.clear"}""")).GetProperty("type").GetString());
    }

    [Theory]
    [InlineData("""{"type":"other"}""", "invalid_value", "type")]
    [InlineData("""{"model":"gpt-realtime"}""", "invalid_value", "model")]
    [InlineData("""{"instructions":7}""", "invalid_value", "instructions")]
    [InlineData("""{"instructions":"\ud800"}""", "invalid_value", "instructions")]
    [InlineData("""{"reasoning":{"instructions":7}}""", "invalid_value", "reasoning.instructions")]
    [InlineData("""{"reasoning":"low"}""", "invalid_value", "reasoning")]
    [InlineData("""{"user_time":"noon"}""", "invalid_value", "user_time")]
    [InlineData("""{"user_time":"9999-12-31T23:59:59Z"}""", "invalid_value", "user_time")]
    [InlineData("""{"user_time":7}""", "invalid_value", "user_time")]
    [InlineData("""{"output_modalities":[]}""", "invalid_type", "output_modalities")]
    [InlineData("""{"output_modalities":["video"]}""", "invalid_value", "output_modalities[0]")]
    [InlineData("""{"modalities":["audio","text"]}""", "unknown_parameter", "modalities")]
    [InlineData("""{"voice":"one"}""", "unknown_parameter", "voice")]
    [InlineData("""{"turn_detection":{"type":"server_vad"}}""", "unknown_parameter", "turn_detection")]
    [InlineData("""{"input_audio_format":"pcm16"}""", "unknown_parameter", "input_audio_format")]
    [InlineData("""{"audio":{"output":{"voice":"three"}}}""", "invalid_value", "audio.output.voice")]
    [InlineData("""{"audio":{"output":{"speed":1.2}}}""", "unsupported_parameter", "audio.output.speed")]
    [InlineData("""{"audio":{"output":{"format":"pcm16"}}}""", "invalid_type", "audio.output.format")]
    [InlineData("""{"audio":{"input":{"format":{"type":"audio/pcm","rate":16000}}}}""", "invalid_value", "audio.input.format.rate")]
    [InlineData("""{"audio":{"input":{"format":{"type":"audio/opus"}}}}""", "invalid_value", "audio.input.format.type")]
    [InlineData("""{"audio":{"input":{"turn_detection":{"type":"loud_vad"}}}}""", "invalid_value", "audio.input.turn_detection.type")]
    [InlineData("""{"audio":{"input":{"turn_detection":{"type":"server_vad","threshold":2}}}}""", "invalid_value", "audio.input.turn_detection.threshold")]
    [InlineData("""{"audio":{"input":{"turn_detection":{"type":"server_vad","silence_duration_ms":0}}}}""", "invalid_value", "audio.input.turn_detection.silence_duration_ms")]
    [InlineData("""{"audio":{"input":{"turn_detection":{"type":"server_vad","idle_timeout_ms":5000}}}}""", "unsupported_parameter", "audio.input.turn_detection.idle_timeout_ms")]
    [InlineData("""{"audio":{"input":{"turn_detection":{"type":"semantic_vad","eagerness":"very"}}}}""", "invalid_value", "audio.input.turn_detection.eagerness")]
    [InlineData("""{"tools":[{"type":"mcp","server_label":"x"}]}""", "unsupported_parameter", "tools[0].type")]
    [InlineData("""{"tools":[{"type":"function"}]}""", "missing_required_parameter", "tools[0].name")]
    [InlineData("""{"tool_choice":"required"}""", "invalid_value", "tool_choice")]
    [InlineData("""{"tools":[{"type":"function","name":"f"}],"tool_choice":{"type":"function","name":"g"}}""", "invalid_value", "tool_choice")]
    [InlineData("""{"max_output_tokens":"many"}""", "invalid_value", "max_output_tokens")]
    [InlineData("""{"truncation":"some"}""", "invalid_value", "truncation")]
    [InlineData("""{"temperature":"hot"}""", "invalid_value", "temperature")]
    [InlineData("""{"top_k":1.5}""", "invalid_value", "top_k")]
    [InlineData("""{"prompt":{"id":"p"}}""", "unsupported_parameter", "prompt")]
    public async Task AnUpdateThatCannotBeChangesNothing(string session, string code, string param)
    {
        await using var client = new Client();
        // What comes with it is not taken either.
        string with = session.Contains("\"instructions\"") ? session : session.Insert(1, "\"instructions\":\"Sing.\",");
        JsonElement told = Assert.Single(await client.Ask($$"""{"type":"session.update","event_id":"mine","session":{{with}}}"""));
        JsonElement error = told.GetProperty("error");
        Assert.Equal((code, "session." + param, "mine"), (error.GetProperty("code").GetString(), error.GetProperty("param").GetString(), error.GetProperty("event_id").GetString()));
        Assert.Equal("", (await client.Update("{}")).GetProperty("instructions").GetString());
    }

    /// <summary>What JSON allows and no parser of a request expects is the request's fault, not the server's: half of a character in a
    /// function's words, or deep in its schema, which goes back to the client as it came.</summary>
    [Theory]
    [InlineData("""{"type":"function","name":"f","description":"\ud800"}""")]
    [InlineData("""{"type":"function","name":"f","parameters":{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string","description":"cut \ud83d"}}}}}}""")]
    [InlineData("""{"type":"function","name":"f","parameters":{"type":"object","$defs":{"\udc00":{}}}}""")]
    public async Task AnUpdateThatCannotBeReadIsRefused(string tool)
    {
        await using var client = new Client();
        JsonElement told = Assert.Single(await client.Ask($$$"""{"type":"session.update","event_id":"mine","session":{"tools":[{{{tool}}}]}}"""));
        JsonElement error = told.GetProperty("error");
        Assert.Equal(("invalid_request_error", "invalid_value", "mine"), (error.GetProperty("type").GetString(), error.GetProperty("code").GetString(), error.GetProperty("event_id").GetString()));
        Assert.Empty((await client.Update("{}")).GetProperty("tools").EnumerateArray());
    }

    [Fact]
    public async Task ANoteOfTheClientsThatIsNamedTwiceIsTheLast()
    {
        await using var client = new Client();
        client.Send("""{"type":"response.create","response":{"instructions":"Sing.","metadata":{"a":"1","a":"2","b":"3"}}}""");
        await client.Model.NextReply();
        Assert.Equal(new[] { ("a", "2"), ("b", "3") }, (await client.Talk.Next<RealtimeResponseCreated>()).Response.Metadata.Select(note => (note.Key, note.Value)));
    }

    // ================================================================ a conversation

    [Fact]
    public async Task ASpokenTurnIsToldInTheProtocolsWords()
    {
        await using var client = new Client();
        await client.Update("""{"type":"realtime","tools":[{"type":"function","name":"weather","parameters":{"type":"object","properties":{}}}]}""");
        int from = client.Talk.Told.Count;
        string sound = Convert.ToBase64String(client.Talk.Encoded(0.02, 0.3f)), quiet = Convert.ToBase64String(client.Talk.Encoded(0.02, 0));
        for (int i = 0; i < 85; i++)
        {
            client.Talk.Time.Advance(0.02);
            client.Send($$"""{"type":"input_audio_buffer.append","audio":"{{(i < 50 ? sound : quiet)}}"}""");
            await client.Talk.Settle();
        }
        ScriptedRealtimeModel.Reply reply = await client.Model.NextReply();
        reply.Say("明天有雨。").Speak(0.1).Call("weather", new() { ["city"] = "上海" }).End(prompt: 200, reused: 150, tokens: 12, frames: 2);
        await client.Talk.Next<RealtimeResponseDone>();

        JsonElement[] told = client.Talk.Told.Skip(from).SelectMany(e => client.Protocol.Messages(e)).Select(m => JsonDocument.Parse(m).RootElement).ToArray();
        Assert.Equal(new[]
        {
            "input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input_audio_buffer.committed", "conversation.item.added", "conversation.item.done",
            "response.created", "response.output_item.added", "conversation.item.added", "response.content_part.added", "response.output_audio_transcript.delta",
            "response.output_audio.delta", "response.output_item.added", "conversation.item.added", "response.function_call_arguments.delta",
            "response.function_call_arguments.done", "response.output_item.done", "conversation.item.done", "response.output_audio.done", "response.output_audio_transcript.done",
            "response.content_part.done", "response.output_item.done", "conversation.item.done", "response.done",
        }, told.Select(message => message.GetProperty("type").GetString()));
        Assert.Equal(told.Length, told.Select(message => message.GetProperty("event_id").GetString()).Distinct().Count());

        JsonElement Of(string type, int which = 0) => told.Where(message => message.GetProperty("type").GetString() == type).ElementAt(which);
        string user = Of("input_audio_buffer.speech_started").GetProperty("item_id").GetString(), response = Of("response.created").GetProperty("response").GetProperty("id").GetString(),
            message = Of("response.output_item.added").GetProperty("item").GetProperty("id").GetString(), call = Of("response.output_item.added", 1).GetProperty("item").GetProperty("id").GetString(),
            callId = Of("response.function_call_arguments.done").GetProperty("call_id").GetString(), conversation = Of("response.done").GetProperty("response").GetProperty("conversation_id").GetString();
        Assert.StartsWith("conv_", conversation);
        Same($$"""{"type":"input_audio_buffer.committed","previous_item_id":null,"item_id":"{{user}}"}""", Of("input_audio_buffer.committed"), "event_id");
        Same($$$"""{"type":"conversation.item.done","previous_item_id":null,"item":{"id":"{{{user}}}","object":"realtime.item","type":"message","status":"completed","role":"user","content":[{"type":"input_audio","transcript":null}]}}""",
            Of("conversation.item.done"), "event_id");
        Same($$$"""
            {"type":"response.created","response":{"object":"realtime.response","id":"{{{response}}}","status":"in_progress","status_details":null,"output":[],"conversation_id":"{{{conversation}}}",
             "output_modalities":["audio"],"max_output_tokens":"inf","audio":{"output":{"format":{"type":"audio/pcm","rate":24000},"voice":"one"}},"usage":null,"metadata":null}}
            """, Of("response.created"), "event_id");
        Same($$$"""{"type":"response.output_item.added","response_id":"{{{response}}}","output_index":0,"item":{"id":"{{{message}}}","object":"realtime.item","type":"message","status":"in_progress","role":"assistant","content":[]}}""",
            Of("response.output_item.added"), "event_id");
        Same($$$"""{"type":"response.content_part.added","response_id":"{{{response}}}","item_id":"{{{message}}}","output_index":0,"content_index":0,"part":{"type":"audio","transcript":""}}""",
            Of("response.content_part.added"), "event_id");
        Same($$"""{"type":"response.output_audio_transcript.delta","response_id":"{{response}}","item_id":"{{message}}","output_index":0,"content_index":0,"delta":"明天有雨。"}""",
            Of("response.output_audio_transcript.delta"), "event_id");
        Assert.Equal(4800, Convert.FromBase64String(Of("response.output_audio.delta").GetProperty("delta").GetString()).Length);
        Same($$"""{"type":"response.output_audio.delta","response_id":"{{response}}","item_id":"{{message}}","output_index":0,"content_index":0}""", Of("response.output_audio.delta"), "event_id", "delta");
        Same($$$"""{"type":"response.output_item.added","response_id":"{{{response}}}","output_index":1,"item":{"id":"{{{call}}}","object":"realtime.item","type":"function_call","status":"in_progress","name":"weather","call_id":"{{{callId}}}","arguments":""}}""",
            Of("response.output_item.added", 1), "event_id");
        Same($$"""{"type":"response.function_call_arguments.delta","response_id":"{{response}}","item_id":"{{call}}","output_index":1,"call_id":"{{callId}}","delta":"{\"city\":\"上海\"}"}""",
            Of("response.function_call_arguments.delta"), "event_id");
        Same($$"""{"type":"response.function_call_arguments.done","response_id":"{{response}}","item_id":"{{call}}","output_index":1,"call_id":"{{callId}}","name":"weather","arguments":"{\"city\":\"上海\"}"}""",
            Of("response.function_call_arguments.done"), "event_id");
        Same($$"""{"type":"response.output_audio.done","response_id":"{{response}}","item_id":"{{message}}","output_index":0,"content_index":0}""", Of("response.output_audio.done"), "event_id");
        Same($$"""{"type":"response.output_audio_transcript.done","response_id":"{{response}}","item_id":"{{message}}","output_index":0,"content_index":0,"transcript":"明天有雨。"}""",
            Of("response.output_audio_transcript.done"), "event_id");
        Same($$$"""{"type":"response.content_part.done","response_id":"{{{response}}}","item_id":"{{{message}}}","output_index":0,"content_index":0,"part":{"type":"audio","transcript":"明天有雨。"}}""",
            Of("response.content_part.done"), "event_id");
        string spoken = $$"""{"id":"{{message}}","object":"realtime.item","type":"message","status":"completed","role":"assistant","content":[{"type":"output_audio","transcript":"明天有雨。"}]}""";
        string called = $$"""{"id":"{{call}}","object":"realtime.item","type":"function_call","status":"completed","name":"weather","call_id":"{{callId}}","arguments":"{\"city\":\"上海\"}"}""";
        Same($$"""{"type":"response.output_item.done","response_id":"{{response}}","output_index":1,"item":{{called}}}""", Of("response.output_item.done"), "event_id");
        Same($$"""{"type":"response.output_item.done","response_id":"{{response}}","output_index":0,"item":{{spoken}}}""", Of("response.output_item.done", 1), "event_id");
        Same($$$"""
            {"type":"response.done","response":{"object":"realtime.response","id":"{{{response}}}","status":"completed","status_details":null,"output":[{{{spoken}}},{{{called}}}],"conversation_id":"{{{conversation}}}",
             "output_modalities":["audio"],"max_output_tokens":"inf","audio":{"output":{"format":{"type":"audio/pcm","rate":24000},"voice":"one"}},
             "usage":{"total_tokens":214,"input_tokens":200,"output_tokens":14,"input_token_details":{"cached_tokens":150},"output_token_details":{"text_tokens":12,"audio_tokens":2}},"metadata":null}}
            """, Of("response.done"), "event_id");
    }

    [Fact]
    public async Task ATypedConversationGoesThroughEveryRequest()
    {
        await using var client = new Client(new ScriptedRealtimeModel { Voices = Array.Empty<string>() });
        await client.Update("""{"audio":{"input":{"turn_detection":null}}}""");
        JsonElement[] added = await client.Ask("""{"type":"conversation.item.create","item":{"id":"hello","type":"message","role":"user","content":[{"type":"input_text","text":"Hello!"}]}}""");
        Same("""{"type":"conversation.item.added","previous_item_id":null,"item":{"id":"hello","object":"realtime.item","type":"message","status":"completed","role":"user","content":[{"type":"input_text","text":"Hello!"}]}}""",
            added[0], "event_id");
        Assert.Equal("conversation.item.done", added[1].GetProperty("type").GetString());

        client.Send("""{"type":"response.create","response":{"instructions":"Sing.","max_output_tokens":5,"metadata":{"topic":"a"},"output_modalities":["text"]}}""");
        ScriptedRealtimeModel.Reply reply = await client.Model.NextReply();
        Assert.Equal(new[] { "system: Sing.", "user: Hello!" }, reply.Heard);
        reply.Say("La la la la la").End("max_tokens", prompt: 10, reused: 0, tokens: 5);
        await client.Talk.Next<RealtimeResponseDone>();
        JsonElement done = client.Received().Last().GetProperty("response");
        Same("""{"type":"incomplete","reason":"max_output_tokens"}""", done.GetProperty("status_details"));
        Same("""{"topic":"a"}""", done.GetProperty("metadata"));
        Assert.Equal((5, JsonValueKind.Null), (done.GetProperty("max_output_tokens").GetInt32(), done.GetProperty("audio").ValueKind));
        Same("""[{"type":"output_text","text":"La la la la la"}]""", done.GetProperty("output")[0].GetProperty("content"));
        Assert.Contains(client.Received(), message => message.GetProperty("type").GetString() == "response.output_text.done" && message.GetProperty("text").GetString() == "La la la la la");

        client.Send("""{"type":"response.create"}""");
        await client.Model.NextReply();
        JsonElement[] cancelled = await client.Ask("""{"type":"response.cancel"}""");
        done = cancelled.Last().GetProperty("response");
        Assert.Equal("cancelled", done.GetProperty("status").GetString());
        Same("""{"type":"cancelled","reason":"client_cancelled"}""", done.GetProperty("status_details"));

        client.Send("""{"type":"response.create"}""");
        (await client.Model.NextReply()).Break(new InvalidOperationException("no memory"));
        await client.Talk.Next<RealtimeResponseDone>(e => e.Response.Status == RealtimeResponseStatus.Failed);
        Same("""{"type":"failed","error":{"type":"server_error","code":"server_error","message":"no memory"}}""", client.Received().Last().GetProperty("response").GetProperty("status_details"));

        Same("""{"type":"conversation.item.deleted","item_id":"hello"}""", Assert.Single(await client.Ask("""{"type":"conversation.item.delete","item_id":"hello"}""")), "event_id");
        // Text of the assistant's under the name Microsoft.Extensions.AI gives it.
        Same("""[{"type":"output_text","text":"Good day."}]""", (await client.Ask("""{"type":"conversation.item.create","item":{"id":"seed","type":"message","role":"assistant","content":[{"type":"input_text","text":"Good day."}]}}"""))[0]
            .GetProperty("item").GetProperty("content"));
        await client.Ask("""{"type":"conversation.item.delete","item_id":"seed"}""");
        // A call of the client's own, and the model's answer to it.
        await client.Ask("""{"type":"conversation.item.create","item":{"type":"function_call","call_id":"c1","name":"weather","arguments":"{\"city\":\"Bonn\"}"}}""");
        Same("""{"object":"realtime.item","type":"function_call_output","status":"completed","call_id":"c1","output":"sun"}""",
            (await client.Ask("""{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"c1","output":"sun"}}"""))[0].GetProperty("item"), "id");
        client.Send("""{"type":"response.create","response":{"conversation":"none","input":[{"type":"message","role":"system","content":[{"type":"input_text","text":"Rate it."}]},{"type":"message","role":"assistant","content":[{"type":"output_audio","transcript":"La"}]}]}}""");
        Assert.Equal(new[] { "system: Rate it.", "assistant: La" }, (await client.Model.NextReply()).Heard);
    }

    [Fact]
    public async Task ASpokenMessageIsHeardTruncatedAndComesBack()
    {
        await using var client = new Client();
        string sound = Convert.ToBase64String(client.Talk.Encoded(0.5, 0.3f));
        JsonElement item = (await client.Ask($$$"""{"type":"conversation.item.create","item":{"role":"user","content":[{"type":"input_audio","audio":"{{{sound}}}"}]}}"""))[0].GetProperty("item");
        Same("""[{"type":"input_audio","transcript":null}]""", item.GetProperty("content"));
        client.Send("""{"type":"response.create"}""");
        ScriptedRealtimeModel.Reply reply = await client.Model.NextReply();
        Assert.Equal(new[] { "user <0.5s>" }, reply.Heard);
        reply.Say("One, two, three, four.").Speak(2).End();
        string message = (await client.Talk.Next<RealtimeResponseDone>()).Response.Output.Single().Id;
        Same($$"""{"type":"conversation.item.truncated","item_id":"{{message}}","content_index":0,"audio_end_ms":1000}""",
            Assert.Single(await client.Ask($$"""{"type":"conversation.item.truncate","item_id":"{{message}}","content_index":0,"audio_end_ms":1000}""")), "event_id");
        JsonElement back = Assert.Single(await client.Ask($$"""{"type":"conversation.item.retrieve","item_id":"{{message}}"}"""));
        Assert.Equal("conversation.item.retrieved", back.GetProperty("type").GetString());
        JsonElement content = Assert.Single(back.GetProperty("item").GetProperty("content").EnumerateArray());
        Assert.Equal(("output_audio", 48000), (content.GetProperty("type").GetString(), Convert.FromBase64String(content.GetProperty("audio").GetString()).Length));
        Assert.StartsWith("One, two", content.GetProperty("transcript").GetString());
        Assert.DoesNotContain("four", content.GetProperty("transcript").GetString());
    }

    [Fact]
    public async Task APictureIsShownInADataUrl()
    {
        static string Show(string url, string id = "seen")
            => $$$"""{"type":"conversation.item.create","item":{"id":"{{{id}}}","type":"message","role":"user","content":[{"type":"input_image","image_url":"{{{url}}}","detail":"high"},{"type":"input_text","text":"What is it?"}]}}""";
        string picture = "data:image/png;base64," + Convert.ToBase64String(RealtimeTalk.Picture(64, 48));
        await using (var blind = new Client())
        {
            JsonElement refused = Assert.Single(await blind.Ask(Show(picture))).GetProperty("error");
            Assert.Equal(("unsupported_parameter", "item.content[0].type"), (refused.GetProperty("code").GetString(), refused.GetProperty("param").GetString()));
        }

        await using var client = new Client(new ScriptedRealtimeModel { Sees = true });
        await client.Update("""{"audio":{"input":{"turn_detection":null}}}""");
        foreach (string wrong in new[] { "https://example.com/cat.png", "data:text/plain;base64,YQ==", "data:image/png,YQ==", "data:image/png;base64", "data:image/png;base64,Y" })
        {
            JsonElement refused = Assert.Single(await client.Ask(Show(wrong))).GetProperty("error");
            Assert.Equal(("invalid_value", "item.content[0].image_url"), (refused.GetProperty("code").GetString(), refused.GetProperty("param").GetString()));
        }
        Same("""[{"type":"input_image"},{"type":"input_text","text":"What is it?"}]""", (await client.Ask(Show(picture)))[0].GetProperty("item").GetProperty("content"));
        Same($$"""[{"type":"input_image","image_url":"{{picture}}"},{"type":"input_text","text":"What is it?"}]""",
            Assert.Single(await client.Ask("""{"type":"conversation.item.retrieve","item_id":"seen"}""")).GetProperty("item").GetProperty("content"));
        client.Send("""{"type":"response.create"}""");
        Assert.Equal(new[] { "user [64x48]: What is it?" }, (await client.Model.NextReply()).Heard);
    }

    // ================================================================ over the socket

    private static async Task<(WebSocket Here, WebSocket There)> Connect()
    {
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        try
        {
            var there = new TcpClient();
            Task<TcpClient> accepting = listener.AcceptTcpClientAsync();
            await there.ConnectAsync(IPAddress.Loopback, ((IPEndPoint)listener.LocalEndpoint).Port);
            TcpClient here = await accepting;
            return (WebSocket.CreateFromStream(here.GetStream(), isServer: true, null, TimeSpan.Zero), WebSocket.CreateFromStream(there.GetStream(), isServer: false, null, TimeSpan.Zero));
        }
        finally
        {
            listener.Stop();
        }
    }

    private static async Task<(JsonElement Message, WebSocketCloseStatus? Closed)> Receive(WebSocket socket)
    {
        using var patience = new CancellationTokenSource(RealtimeTalk.Patience);
        var message = new MemoryStream();
        var buffer = new byte[4096];
        while (true)
        {
            WebSocketReceiveResult part = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), patience.Token);
            if (part.MessageType == WebSocketMessageType.Close) return (default, part.CloseStatus);
            Assert.Equal(WebSocketMessageType.Text, part.MessageType);
            message.Write(buffer, 0, part.Count);
            if (part.EndOfMessage) return (JsonDocument.Parse(message.ToArray()).RootElement, null);
        }
    }

    private static Task Send(WebSocket socket, string text, WebSocketMessageType type = WebSocketMessageType.Text)
        => socket.SendAsync(Encoding.UTF8.GetBytes(text), type, true, CancellationToken.None);

    private static (Task Talking, ScriptedRealtimeModel Model) Talk(WebSocket here)
    {
        var model = new ScriptedRealtimeModel();
        OpenAIRealtimeProtocol protocol = Protocol(model);
        var conversations = new RealtimeWebSocket(null, EmbeddingEndpointTests.Options(embeddings: false), NullLogger.Instance, _ => null);
        return (conversations.TalkAsync(here, new RealtimeSession(model, protocol.Defaults(false), NullLogger.Instance), protocol, CancellationToken.None), model);
    }

    [Fact]
    public async Task AConversationGoesOverTheSocketUntilTheClientClosesIt()
    {
        (WebSocket here, WebSocket there) = await Connect();
        (Task talking, ScriptedRealtimeModel model) = Talk(here);
        Assert.Equal("session.created", (await Receive(there)).Message.GetProperty("type").GetString());
        // A message may come in parts, and one that is no text is refused.
        byte[] update = Encoding.UTF8.GetBytes("""{"type":"session.update","session":{"type":"realtime","instructions":"简短"}}""");
        await there.SendAsync(update.AsMemory(0, 70), WebSocketMessageType.Text, false, CancellationToken.None);
        await there.SendAsync(update.AsMemory(70), WebSocketMessageType.Text, true, CancellationToken.None);
        Assert.Equal("简短", (await Receive(there)).Message.GetProperty("session").GetProperty("instructions").GetString());
        await Send(there, "{}", WebSocketMessageType.Binary);
        Assert.Equal("invalid_message", (await Receive(there)).Message.GetProperty("error").GetProperty("code").GetString());
        await Send(there, """{"type":"conversation.item.create","item":{"role":"user","content":[{"type":"input_text","text":"Hi"}]}}""");
        await Send(there, """{"type":"response.create"}""");
        ScriptedRealtimeModel.Reply reply = await model.NextReply();
        reply.Say("Hello.").Speak(1.0);
        string type;
        do type = (await Receive(there)).Message.GetProperty("type").GetString(); while (type != "response.output_audio.delta");

        await there.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, CancellationToken.None);
        while (true)
        {
            (JsonElement message, WebSocketCloseStatus? closed) = await Receive(there);
            if (closed == null) continue;
            Assert.Equal(WebSocketCloseStatus.NormalClosure, closed);
            break;
        }
        await talking.WaitAsync(RealtimeTalk.Patience);
        Assert.True(reply.Stop.IsCancellationRequested);
        Assert.True(model.Disposed);
    }

    [Fact]
    public async Task AClientThatIsGoneEndsItsSession()
    {
        (WebSocket here, WebSocket there) = await Connect();
        (Task talking, ScriptedRealtimeModel model) = Talk(here);
        await Receive(there);
        there.Abort();
        await talking.WaitAsync(RealtimeTalk.Patience);
        Assert.True(model.Disposed);
    }

    [Fact]
    public async Task TheClientIsToldWhenTheModelIsGone()
    {
        (WebSocket here, WebSocket there) = await Connect();
        (Task talking, ScriptedRealtimeModel model) = Talk(here);
        await Receive(there);
        await Send(there, """{"type":"conversation.item.create","item":{"role":"user","content":[{"type":"input_text","text":"Hi"}]}}""");
        await Send(there, """{"type":"response.create"}""");
        (await model.NextReply()).Break(new ModelUnloadedException());
        var types = new List<string>();
        WebSocketCloseStatus? closed;
        while (true)
        {
            (JsonElement message, closed) = await Receive(there);
            if (closed != null) break;
            types.Add(message.GetProperty("type").GetString());
        }
        Assert.Equal((WebSocketCloseStatus.EndpointUnavailable, "error"), (closed.Value, types[^1]));
        await there.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, CancellationToken.None);
        await talking.WaitAsync(RealtimeTalk.Patience);
        Assert.True(model.Disposed);
    }

    [Fact]
    public async Task AMessageThatIsTooLongClosesTheSocket()
    {
        (WebSocket here, WebSocket there) = await Connect();
        (Task talking, _) = Talk(here);
        await Receive(there);
        var part = new byte[1 << 20];
        Array.Fill(part, (byte)' ');
        try
        {
            for (int i = 0; i < 26; i++) await there.SendAsync(part, WebSocketMessageType.Text, false, CancellationToken.None);
        }
        catch (WebSocketException) { /* the other end has closed already */ }
        await talking.WaitAsync(RealtimeTalk.Patience);
        Assert.NotEqual(WebSocketState.Open, here.State);
    }
}
