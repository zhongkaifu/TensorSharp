// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
#nullable enable
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using TensorSharp.Models.Audio;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.RequestParsers;

namespace TensorSharp.Server.Realtime;

/// <summary>What a client of OpenAI's Realtime protocol sends.</summary>
internal sealed partial class OpenAIRealtimeProtocol
{
    /// <summary>The longest silence a client may have end a turn, and the most audio it may have put before one.</summary>
    private const int LongestSilenceMs = 60_000, LongestPrefixMs = 10_000;

    private const int LongestId = 128;

    private static readonly string[] s_clientEvents =
    {
        "session.update", "input_audio_buffer.append", "input_audio_buffer.commit", "input_audio_buffer.clear", "conversation.item.create",
        "conversation.item.retrieve", "conversation.item.truncate", "conversation.item.delete", "response.create", "response.cancel",
    };

    // The names the protocol had before its general availability, and what became of them.
    private static readonly Dictionary<string, string> s_renamed = new()
    {
        ["modalities"] = "output_modalities", ["voice"] = "audio.output.voice", ["speed"] = "audio.output.speed",
        ["input_audio_format"] = "audio.input.format", ["output_audio_format"] = "audio.output.format",
        ["input_audio_transcription"] = "audio.input.transcription", ["input_audio_noise_reduction"] = "audio.input.noise_reduction",
        ["turn_detection"] = "audio.input.turn_detection", ["max_response_output_tokens"] = "max_output_tokens",
    };

    // The text's sampling is TensorSharp's own addition: the protocol has none.
    private static readonly string[] s_sampling =
    {
        "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "repetition_penalty", "presence_penalty", "frequency_penalty", "repeat_last_n", "seed", "stop",
    };

    /// <summary>Do what a client's message asks. What is wrong with it is told in the session's events.</summary>
    public void Take(RealtimeSession session, ReadOnlyMemory<byte> message)
    {
        Field root;
        try
        {
            using JsonDocument document = JsonDocument.Parse(message);
            root = new Field(document.RootElement.Clone(), "");
        }
        catch (JsonException ex)
        {
            session.Refuse(new RealtimeRequestException("invalid_json", null, $"The message is not JSON: {ex.Message}"));
            return;
        }
        string? eventId = null;
        try
        {
            Readable(() =>
            {
                if (root.Object().Has("event_id", out Field id) && id.Value.ValueKind == JsonValueKind.String) eventId = id.Text();
                Do(session, root, eventId);
                return true;
            });
        }
        catch (RealtimeRequestException ex)
        {
            session.Refuse(ex, eventId);
        }
    }

    /// <summary>What <paramref name="read"/> makes of a client's message. JSON holds things that are no text, no number or no set of
    /// names (half of a character, the same name twice): they are refused like any other wrong value, and the conversation goes on.</summary>
    private static T Readable<T>(Func<T> read)
    {
        try
        {
            return read();
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException or FormatException or OverflowException or NotSupportedException)
        {
            throw new RealtimeRequestException("invalid_value", null, $"The message cannot be read: {ex.Message}");
        }
    }

    private void Do(RealtimeSession session, Field root, string? eventId)
    {
        string type = root.Required("type").OneOf(s_clientEvents);
        switch (type)
        {
            case "session.update":
                Field changed = root.Required("session").Object();
                session.Update(before => Readable(() => Changed(before, changed)), eventId);
                break;
            case "input_audio_buffer.append":
                session.AppendAudio(root.Required("audio").Bytes(), eventId);
                break;
            case "input_audio_buffer.commit":
                session.CommitAudio(eventId);
                break;
            case "input_audio_buffer.clear":
                session.ClearAudio(eventId);
                break;
            case "conversation.item.create":
                session.CreateItem(Item(root.Required("item")), root.Has("previous_item_id", out Field previous) ? previous.TextOrNull() : null, eventId);
                break;
            case "conversation.item.retrieve":
                session.RetrieveItem(root.Required("item_id").Text(), eventId);
                break;
            case "conversation.item.truncate":
                if (root.Has("content_index", out Field part)) part.Whole(0, 0);
                session.TruncateItem(root.Required("item_id").Text(), root.Required("audio_end_ms").Whole(0, int.MaxValue), eventId);
                break;
            case "conversation.item.delete":
                session.DeleteItem(root.Required("item_id").Text(), eventId);
                break;
            case "response.create":
                session.CreateResponse(root.Has("response", out Field response) && !response.IsNull ? Response(response.Object()) : null, eventId);
                break;
            case "response.cancel":
                session.CancelResponse(root.Has("response_id", out Field cancelled) ? cancelled.TextOrNull() : null, eventId);
                break;
        }
    }

    // ---- the session

    /// <summary>The options with what <paramref name="session"/> (a client's) names of them.</summary>
    internal RealtimeSessionOptions Changed(RealtimeSessionOptions options, Field session)
    {
        foreach ((string before, string now) in s_renamed)
            if (session.Has(before, out Field old))
                throw new RealtimeRequestException("unknown_parameter", old.Name, $"Unknown parameter: '{old.Name}'. In the Realtime protocol as it is now it is '{session.Name}.{now}'.");
        if (session.Has("type", out Field type)) options = options with { TranscribesOnly = type.OneOf("realtime", "transcription") == "transcription" };
        if (session.Has("model", out Field model) && model.TextOrNull() is { } named && !_isThisModel(named))
            throw new RealtimeRequestException("invalid_value", model.Name, $"The session's model is {_model.Name}: '{named}' cannot take its place.");
        if (session.Has("instructions", out Field instructions)) options = options with { Instructions = instructions.TextOrNull() };
        if (session.Has("output_modalities", out Field modalities)) options = options with { Speaks = Speaks(modalities) };
        if (session.Has("audio", out Field audio) && !audio.IsNull)
        {
            if (audio.Object().Has("input", out Field input) && !input.IsNull) options = WithInput(options, input.Object());
            if (audio.Has("output", out Field output) && !output.IsNull) options = WithOutput(options, output.Object());
        }
        if (session.Has("tools", out Field tools)) options = options with { Tools = Tools(tools, session) };
        if (session.Has("tool_choice", out Field choice)) options = options with { ToolChoice = ToolChoice(choice) };
        if (session.Has("parallel_tool_calls", out Field parallel)) options = options with { CallsInParallel = parallel.Flag() };
        if (session.Has("max_output_tokens", out Field limit)) options = options with { MaxOutputTokens = MaxOutputTokens(limit) };
        if (session.Has("truncation", out Field truncation) && !truncation.IsNull)
            options = options with { ForgetsOldTurns = truncation.Value.ValueKind == JsonValueKind.Object || truncation.OneOf("auto", "disabled") == "auto" };
        if (session.Has("prompt", out Field prompt) && !prompt.IsNull) throw prompt.NotHere("Stored prompts are OpenAI's: send the instructions themselves.");
        if (s_sampling.Any(name => session.Has(name, out _))) options = options with { Sampling = Sampling(options.Sampling, session) };
        if (session.Has("reasoning", out Field reasoning))
        {
            // TensorSharp's own: what a thought is told, where that is not to be the instructions.
            if (reasoning.IsNull || reasoning.Object().Has("instructions", out Field told) && told.IsNull) options = options with { ReasoningInstructions = null };
            else if (reasoning.Has("instructions", out told)) options = options with { ReasoningInstructions = told.Text() };
            if (!reasoning.IsNull) Ignore(reasoning, "effort", "summary");
        }
        // TensorSharp's own as well.
        if (session.Has("user_time", out Field time)) options = options with { UserTime = time.IsNull ? null : time.Time() };
        Ignore(session, "tracing", "include");

        // A choice among functions there are none of, once everything is known.
        if (options.ToolChoice is not ("auto" or "none")) RequireTool(options.ToolChoice, options.Tools, $"{session.Name}.tool_choice");
        if (options.Speaks && _model.Voices.Count == 0 && !options.TranscribesOnly)
            throw new RealtimeRequestException("invalid_value", $"{session.Name}.output_modalities", $"{_model.Name} does not speak: ask for [\"text\"].");
        if (!options.TranscribesOnly) return options;
        if (!_model.Transcribes) throw new RealtimeRequestException("invalid_value", $"{session.Name}.type", $"{_model.Name} does not write down what it hears: it has no transcription sessions.");
        return options with { Transcription = options.Transcription ?? new RealtimeTranscription() };
    }

    private RealtimeSessionOptions WithInput(RealtimeSessionOptions options, Field input)
    {
        if (input.Has("format", out Field format)) options = options with { InputEncoding = Encoding(format) };
        if (input.Has("transcription", out Field transcription))
            options = options with { Transcription = transcription.IsNull ? null : Transcription(transcription.Object()) };
        if (input.Has("turn_detection", out Field detection))
            options = options with { TurnDetection = detection.IsNull ? null : TurnDetection(options.TurnDetection, detection.Object()) };
        Ignore(input, "noise_reduction");
        return options;
    }

    private RealtimeSessionOptions WithOutput(RealtimeSessionOptions options, Field output)
    {
        if (output.Has("format", out Field format)) options = options with { OutputEncoding = Encoding(format) };
        if (output.Has("voice", out Field voice)) options = options with { Voice = Voice(voice) };
        if (output.Has("speed", out Field speed) && !speed.IsNull && speed.Number(0.25, 1.5) != 1) throw speed.NotHere("The model's speech has one speed: 1.");
        // TensorSharp's own: the language the conversation is in ("auto": the one the user speaks), and how the speech is sampled.
        if (output.Has("language", out Field language))
        {
            string? named = Language(language);
            bool follows = string.Equals(named, UsersLanguage, StringComparison.OrdinalIgnoreCase);
            options = options with { Language = follows ? null : named, FollowsUser = follows };
        }
        if (output.Has("temperature", out Field temperature)) options = options with { SpeechTemperature = temperature.IsNull ? null : (float)temperature.Number(0, 10) };
        if (output.Has("seed", out Field seed)) options = options with { SpeechSeed = seed.IsNull ? null : (uint)seed.Whole(0, int.MaxValue) };
        return options;
    }

    private RealtimeTranscription Transcription(Field given)
    {
        Ignore(given, "prompt", "delay", "keywords", "languages");
        return new RealtimeTranscription(given.Has("language", out Field language) ? Language(language) : null);
    }

    /// <summary>What stands for the language that the user has just spoken.</summary>
    private const string UsersLanguage = "auto";

    /// <summary>A language the client names. (A form's empty field names none.)</summary>
    private static string? Language(Field given) => given.TextOrNull() is { } code && !string.IsNullOrWhiteSpace(code) ? code : null;

    /// <summary>What a client names of how turns are detected; the rest stays where the kind is the same.</summary>
    private RealtimeTurnDetection TurnDetection(RealtimeTurnDetection? before, Field given)
    {
        bool semantic = given.Has("type", out Field type) ? type.OneOf("server_vad", "semantic_vad") == "semantic_vad" : before?.Eagerness != null;
        RealtimeTurnDetection detection = before != null && before.Eagerness != null == semantic ? before
            : new RealtimeTurnDetection { Eagerness = semantic ? "auto" : null, Silence = semantic ? Silence("auto") : new RealtimeTurnDetection().Silence };
        if (given.Has("create_response", out Field responds) && !responds.IsNull) detection = detection with { Responds = responds.Flag() };
        if (given.Has("interrupt_response", out Field interrupts) && !interrupts.IsNull) detection = detection with { Interrupts = interrupts.Flag() };
        if (semantic)
        {
            if (!given.Has("eagerness", out Field eagerness) || eagerness.IsNull) return detection;
            string how = eagerness.OneOf("low", "medium", "high", "auto");
            return detection with
            {
                Eagerness = how,
                LongestSilence = how switch { "low" => TimeSpan.FromSeconds(8), "medium" => TimeSpan.FromSeconds(4), "high" => TimeSpan.FromSeconds(2), _ => null },
                Silence = Silence(how),
            };
        }
        if (given.Has("idle_timeout_ms", out Field idle) && !idle.IsNull) throw idle.NotHere("The model does not speak up by itself after a silence.");
        if (given.Has("threshold", out Field threshold) && !threshold.IsNull) detection = detection with { Threshold = threshold.Number(0, 1) };
        if (given.Has("prefix_padding_ms", out Field prefix) && !prefix.IsNull) detection = detection with { Prefix = TimeSpan.FromMilliseconds(prefix.Whole(0, LongestPrefixMs)) };
        // A client that says how much silence ends a turn gets that. One that does not leaves it to the model where that can tell.
        if (given.Has("silence_duration_ms", out Field silence))
            detection = silence.IsNull ? detection with { AsksModel = true, Silence = new RealtimeTurnDetection().Silence }
                : detection with { AsksModel = false, Silence = TimeSpan.FromMilliseconds(silence.Whole(SpeechDetector.FrameSamples * 1000 / SpeechDetector.SampleRate, LongestSilenceMs)) };
        return detection;

        // For a model that cannot tell whether the user has finished: silence, longer for a client that is in less of a hurry.
        static TimeSpan Silence(string eagerness) => TimeSpan.FromMilliseconds(eagerness switch { "low" => 1000, "high" => 300, _ => 500 });
    }

    private static RealtimeAudioEncoding Encoding(Field format)
    {
        if (format.Value.ValueKind == JsonValueKind.String)
            throw new RealtimeRequestException("invalid_type", format.Name, $"Invalid type for '{format.Name}': expected an object such as {{\"type\": \"audio/pcm\", \"rate\": 24000}}.");
        switch (format.Object().Required("type").OneOf("audio/pcm", "audio/pcmu", "audio/pcma"))
        {
            case "audio/pcmu": return RealtimeAudioEncoding.MuLaw;
            case "audio/pcma": return RealtimeAudioEncoding.ALaw;
        }
        int rate = RealtimeAudioEncoding.Pcm16.SampleRate();
        if (format.Has("rate", out Field given) && !given.IsNull && given.Whole(1, int.MaxValue) != rate)
            throw new RealtimeRequestException("invalid_value", given.Name, $"Invalid value for '{given.Name}': audio/pcm is 16-bit little-endian mono at {rate} Hz.");
        return RealtimeAudioEncoding.Pcm16;
    }

    private string? Voice(Field given)
    {
        string? voice = given.Value.ValueKind == JsonValueKind.Object ? given.Required("id").Text() : given.TextOrNull();
        if (voice == null) return null;
        return _model.Voices.FirstOrDefault(known => known.Equals(voice.Trim(), StringComparison.OrdinalIgnoreCase))
            ?? throw new RealtimeRequestException("invalid_value", given.Name, $"Invalid value: '{voice}'. {_model.Name} has the voices: {string.Join(", ", _model.Voices)}.");
    }

    /// <summary>Speech always comes with its transcript, so "both" is speech.</summary>
    private static bool Speaks(Field modalities)
    {
        string[] asked = modalities.List().Select(one => one.OneOf("text", "audio")).ToArray();
        return asked.Length > 0 ? asked.Contains("audio") : throw modalities.Wrong("[\"audio\"] or [\"text\"]");
    }

    private IReadOnlyList<ToolFunction> Tools(Field tools, Field owner)
    {
        if (tools.IsNull) return Array.Empty<ToolFunction>();
        foreach (Field tool in tools.List())
        {
            string type = tool.Object().Has("type", out Field kind) ? kind.Text() : "function";
            if (type != "function") throw kind.NotHere($"The session offers the client's own functions to the model, no '{type}' tools.");
            tool.Required("name").Text();
            if (tool.Has("parameters", out Field schema)) RequireReadable(schema.Value);
        }
        return ToolFunctionParser.ParseOpenAIResponses(owner.Value) ?? (IReadOnlyList<ToolFunction>)Array.Empty<ToolFunction>();
    }

    private static string ToolChoice(Field choice)
    {
        if (choice.IsNull) return "auto";
        if (choice.Value.ValueKind == JsonValueKind.String) return choice.OneOf("auto", "none", "required");
        choice.Object().Required("type").OneOf("function");
        return NamedFunction + choice.Required("name").Text();
    }

    private static void RequireTool(string choice, IReadOnlyList<ToolFunction> tools, string name)
    {
        if (tools.Count == 0) throw new RealtimeRequestException("invalid_value", name, $"'{name}' asks for a function call, and there are no functions in 'tools'.");
        if (choice.StartsWith(NamedFunction, StringComparison.Ordinal) && !tools.Any(tool => tool.Name == choice[NamedFunction.Length..]))
            throw new RealtimeRequestException("invalid_value", name, $"The function '{choice[NamedFunction.Length..]}' is not among 'tools'.");
    }

    private static int? MaxOutputTokens(Field limit)
        => limit.IsNull ? null : limit.Value.ValueKind == JsonValueKind.String && limit.OneOf("inf") == "inf" ? int.MaxValue : limit.Whole(1, int.MaxValue - 1);

    private SamplingConfig Sampling(SamplingConfig? before, Field session)
    {
        foreach (string name in s_sampling)
        {
            if (name == "stop" || !session.Has(name, out Field given) || given.IsNull) continue;
            // What the parser would pass over in silence.
            bool whole = name is "top_k" or "repeat_last_n" or "seed";
            if (given.Value.ValueKind != JsonValueKind.Number || whole && !given.Value.TryGetInt32(out _)) throw given.Wrong(whole ? "an integer" : "a number");
        }
        SamplingDefaults defaults = _sampling;
        if (before != null) defaults = new SamplingDefaults(before, defaults.Pinned, defaults.Precedence);
        return SamplingConfigParser.ParseOpenAI(session.Value, defaults);
    }

    // ---- the conversation

    private RealtimeItem Item(Field item, bool mayRefer = false)
    {
        string type = item.Object().Has("type", out Field kind) ? kind.Text() : "message";
        string? id = item.Has("id", out Field named) ? named.TextOrNull() : null;
        if (id is { Length: 0 or > LongestId }) throw named.Wrong($"a string of 1 to {LongestId} characters");
        switch (type)
        {
            case "message":
                string role = item.Required("role").OneOf("user", "assistant", "system");
                return new RealtimeItem { Id = id, Role = role, Content = item.Required("content").List().Select(part => Content(part, role)).ToArray() };
            case "function_call":
                string arguments = item.Required("arguments").Text();
                if (!IsObject(arguments)) throw new RealtimeRequestException("invalid_value", $"{item.Name}.arguments", "A function call's arguments are a JSON object, as a string.");
                return new RealtimeItem
                {
                    Id = id, Kind = RealtimeItemKind.FunctionCall, Name = item.Required("name").Text(), Arguments = arguments,
                    CallId = item.Has("call_id", out Field call) && call.TextOrNull() is { } given ? given : $"call_{Guid.NewGuid():N}",
                };
            case "function_call_output":
                return new RealtimeItem { Id = id, Kind = RealtimeItemKind.FunctionCallOutput, CallId = item.Required("call_id").Text(), Output = item.Required("output").Text() };
            case "item_reference" when mayRefer:
                return new RealtimeItem { Id = item.Required("id").Text(), Kind = RealtimeItemKind.Reference };
            default:
                throw kind.Unknown("message", "function_call", "function_call_output");
        }
    }

    private RealtimeContent Content(Field part, string role)
    {
        Field type = part.Object().Required("type");
        if (role == "assistant")
        {
            // What the assistant said is read, not heard: the protocol gives its speech with its transcript. Microsoft.Extensions.AI
            // sends its text as "input_text", like everyone's.
            return type.OneOf("output_text", "output_audio", "input_text") == "output_audio"
                ? new RealtimeContent(RealtimeContentKind.OutputAudio) { Text = part.Required("transcript").Text() }
                : new RealtimeContent(RealtimeContentKind.OutputText) { Text = part.Required("text").Text() };
        }
        if (role == "system") type.OneOf("input_text");
        else if (type.Text() == "input_image") return Picture(part, type);
        return type.OneOf("input_text", "input_audio", "input_image") == "input_text"
            ? new RealtimeContent(RealtimeContentKind.InputText) { Text = part.Required("text").Text() }
            : new RealtimeContent(RealtimeContentKind.InputAudio) { Audio = part.Required("audio").Bytes(), Text = part.Has("transcript", out Field transcript) ? transcript.TextOrNull() : null };
    }

    /// <summary>A picture the user shows, in a data URL.</summary>
    private RealtimeContent Picture(Field part, Field type)
    {
        if (!_model.Sees) throw type.NotHere($"{_model.Name} does not see: the session takes speech and text, no pictures.");
        Ignore(part, "detail");
        Field given = part.Required("image_url");
        string url = given.Text();
        int comma = url.IndexOf(',');
        if (!url.StartsWith("data:image/", StringComparison.OrdinalIgnoreCase) || comma < 0 || !url.AsSpan(0, comma).EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
            throw given.Wrong("a data URL (data:image/png;base64,...): pictures are not fetched");
        try
        {
            return new RealtimeContent(RealtimeContentKind.InputImage) { Image = Convert.FromBase64String(url[(comma + 1)..]), ImageType = url["data:".Length..url.IndexOf(';')].ToLowerInvariant() };
        }
        catch (FormatException) { throw given.Wrong("base64 after the comma"); }
    }

    private RealtimeResponseOptions Response(Field response)
    {
        if (response.Has("modalities", out Field old)) throw new RealtimeRequestException("unknown_parameter", old.Name, $"Unknown parameter: '{old.Name}'. In the Realtime protocol as it is now it is '{response.Name}.output_modalities'.");
        if (response.Has("prompt", out Field prompt) && !prompt.IsNull) throw prompt.NotHere("Stored prompts are OpenAI's: send the instructions themselves.");
        Ignore(response, "reasoning", "parallel_tool_calls");
        var options = new RealtimeResponseOptions
        {
            InConversation = !response.Has("conversation", out Field conversation) || conversation.IsNull || conversation.OneOf("auto", "none") == "auto",
            Input = response.Has("input", out Field input) && !input.IsNull ? input.List().Select(item => Item(item, mayRefer: true)).ToArray() : null,
            Instructions = response.Has("instructions", out Field instructions) ? instructions.TextOrNull() : null,
            Speaks = response.Has("output_modalities", out Field modalities) && !modalities.IsNull ? Speaks(modalities) : null,
            Tools = response.Has("tools", out Field tools) && !tools.IsNull ? Tools(tools, response) : null,
            ToolChoice = response.Has("tool_choice", out Field choice) && !choice.IsNull ? ToolChoice(choice) : null,
            MaxOutputTokens = response.Has("max_output_tokens", out Field limit) ? MaxOutputTokens(limit) : null,
            Metadata = response.Has("metadata", out Field metadata) && !metadata.IsNull
                ? Metadata(metadata.Object()) : null,
        };
        if (options.Speaks == true && _model.Voices.Count == 0)
            throw new RealtimeRequestException("invalid_value", $"{response.Name}.output_modalities", $"{_model.Name} does not speak: ask for [\"text\"].");
        if (options is { Tools: { } offered, ToolChoice: not (null or "auto" or "none") }) RequireTool(options.ToolChoice, offered, $"{response.Name}.tool_choice");
        if (!response.Has("audio", out Field audio) || audio.IsNull || !audio.Object().Has("output", out Field output) || output.IsNull) return options;
        return options with
        {
            OutputEncoding = output.Object().Has("format", out Field format) && !format.IsNull ? Encoding(format) : null,
            Voice = output.Has("voice", out Field voice) ? Voice(voice) : null,
        };
    }

    private static Dictionary<string, string> Metadata(Field given)
    {
        var notes = new Dictionary<string, string>();
        foreach (JsonProperty pair in given.Value.EnumerateObject()) notes[pair.Name] = new Field(pair.Value, $"{given.Name}.{pair.Name}").Text();
        return notes;
    }

    /// <summary>Read every text in what is kept as JSON: the prompts and the events that have it will. One that cannot be read
    /// (<see cref="Readable"/>) would end every reply to come, or the conversation.</summary>
    private static void RequireReadable(JsonElement json) => JsonSerializer.SerializeToUtf8Bytes(json);

    private static bool IsObject(string json)
    {
        try
        {
            using JsonDocument document = JsonDocument.Parse(json);
            if (document.RootElement.ValueKind != JsonValueKind.Object) return false;
            RequireReadable(document.RootElement);
            return true;
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException)
        {
            return false;
        }
    }

    /// <summary>Say once, in the log, that a client set something that does nothing here.</summary>
    private void Ignore(Field owner, params string[] names)
    {
        foreach (string name in names)
            if (owner.Has(name, out Field given) && !given.IsNull && s_ignored.TryAdd(given.Name, 0))
                _logger.LogWarning(LogEventIds.RequestContentDropped, "/v1/realtime: '{Field}' does nothing here and is ignored", given.Name);
    }

    /// <summary>A value of a client's message, with the name the client knows it by ("" for the message itself).</summary>
    internal readonly record struct Field(JsonElement Value, string Name)
    {
        public bool IsNull => Value.ValueKind == JsonValueKind.Null;

        /// <summary>The object has the member, <c>null</c> or not.</summary>
        public bool Has(string member, out Field field)
        {
            bool has = Value.TryGetProperty(member, out JsonElement value);
            field = has ? new Field(value, Of(member)) : default;
            return has;
        }

        public Field Required(string member) => Object().Has(member, out Field field) && !field.IsNull ? field
            : throw new RealtimeRequestException("missing_required_parameter", Of(member), $"Missing required parameter: '{Of(member)}'.");

        public Field Object() => Value.ValueKind == JsonValueKind.Object ? this : throw Wrong("an object");

        public Field[] List()
        {
            if (Value.ValueKind != JsonValueKind.Array) throw Wrong("an array");
            string name = Name;
            return Value.EnumerateArray().Select((value, i) => new Field(value, $"{name}[{i}]")).ToArray();
        }

        public string Text()
        {
            if (Value.ValueKind != JsonValueKind.String) throw Wrong("a string");
            try { return Value.GetString()!; }
            catch (InvalidOperationException) { throw Wrong("a string of whole characters"); }
        }

        public string? TextOrNull() => IsNull ? null : Text();

        /// <summary>(One at the very end of the calendar could not go on.)</summary>
        public DateTimeOffset Time() => DateTimeOffset.TryParse(Text(), CultureInfo.InvariantCulture, DateTimeStyles.None, out DateTimeOffset time)
            && time.Year is > 1 and < 9999 ? time : throw Wrong("a date and time (ISO 8601)");

        public string OneOf(params string[] known) => Array.IndexOf(known, Text()) >= 0 ? Text() : throw Unknown(known);

        public bool Flag() => Value.ValueKind is JsonValueKind.True or JsonValueKind.False ? Value.GetBoolean() : throw Wrong("a boolean");

        public int Whole(int least, int most) => Value.ValueKind == JsonValueKind.Number && Value.TryGetInt32(out int value) && value >= least && value <= most ? value
            : throw Wrong(least == most ? $"{least}" : most >= int.MaxValue - 1 ? $"an integer of at least {least}" : $"an integer from {least} to {most}");

        public double Number(double least, double most) => Value.ValueKind == JsonValueKind.Number && Value.GetDouble() is double value && value >= least && value <= most ? value
            : throw Wrong(FormattableString.Invariant($"a number from {least} to {most}"));

        public byte[] Bytes()
        {
            Text();
            return Value.TryGetBytesFromBase64(out byte[]? bytes) ? bytes : throw Wrong("base64");
        }

        public RealtimeRequestException Wrong(string expected) => new(Value.ValueKind is JsonValueKind.Number or JsonValueKind.String ? "invalid_value" : "invalid_type", Name.Length > 0 ? Name : null,
            $"Invalid value for {(Name.Length > 0 ? $"'{Name}'" : "the message")}: expected {expected}.");

        public RealtimeRequestException Unknown(params string[] known)
            => new("invalid_value", Name, $"Invalid value: '{Text()}'. Supported values are: {string.Join(", ", known.Select(value => $"'{value}'"))}.");

        /// <summary>The protocol has it, and this server does not.</summary>
        public RealtimeRequestException NotHere(string why) => new("unsupported_parameter", Name, $"'{Name}' is not supported. {why}");

        private string Of(string member) => Name.Length == 0 ? member : $"{Name}.{member}";
    }
}
