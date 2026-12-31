// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Knowledge;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Lfm3;
using TensorSharp.Models.Lora;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Skills;

namespace InferenceWeb.Tests;

/// <summary>
/// A spoken chat completion with the client's tools (or reasoning) is the text completion with its content spoken: the
/// tool calls go out as a text completion's, the content as the audio transcript, and the speech of the content beside
/// them. Without a model: a loaded probe whose completion is scripted (the text before a call, then the call) and whose
/// TTS records what it says.
/// </summary>
public sealed class OpenAISpokenCompletionTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-openai-spoken-" + Guid.NewGuid().ToString("N"));

    public OpenAISpokenCompletionTests() => Directory.CreateDirectory(_root);

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch { /* best effort */ }
    }

    private sealed class OmniSpeaker : ISpeechOutputModel
    {
        /// <summary>Whether it was made for spoken conversations: it has a prompt of its own and says when the language changes.</summary>
        public bool Converses;
        public string SpokenReplySystemPrompt(string language) => Converses ? $"You are heard ({language ?? "any"})." : null;
        public string LanguageChangeNote(string language, bool instructed) => $"(The {language}.)";
        public bool HasSpeechOutput => true;
        public string SpeechOutputUnavailableReason => null;
        public IReadOnlyList<string> SpeechVoices => new[] { "female", "male" };
        public int SpeechSampleRate => 24000;
        public bool IsSpeechVoice(string voice) => Lfm3SpeechPrompt.IsVoice(voice);
        public List<int> SpeechSynthesisPrompt(string text, string language, string voice) => new() { 1 };
        public string SpeechReplyInstruction(SpeechReplyOptions options) => "";
        public int SpeechOpeningToken(SpeechReplyMode mode) => -1;
        public SpeechReplyPath SpeechReplyPathFor(string language)
            => Lfm3SpeechPrompt.SpeaksRepliesIn(language) ? SpeechReplyPath.Direct : SpeechReplyPath.Synthesized;
        public SpeechReplyDriver CreateSpeechDriver(IReadOnlyList<int> promptTokens, SpeechReplyOptions options) => throw new NotSupportedException();
    }

    private sealed class ProbeModel(string path) : ModelBase(path, BackendType.Cpu)
    {
        protected override float[] ForwardCore(int[] tokens) => [];
        protected override void ResetKVCacheCore() { }
    }

    private sealed class ToolCallingService : ModelService
    {
        public ToolCallingService() : base(NullLogger<ModelService>.Instance, (path, _, _, _) => new ProbeModel(path)) { }

        public readonly List<string> Said = new();
        public List<ToolFunction> Tools;
        public List<ChatMessage> Asked;
        public int DirectCalls;
        public override string Architecture => "lfm3";
        public override ISpeechOutputModel SpeechOutputModel { get; } = new OmniSpeaker();
        public bool Hears;
        public override bool IsAudioEncoderLoaded => Hears;
        public int Heard;

        internal override Task<string> LanguageOfSpeechAsync(string clipPath, CancellationToken cancellationToken)
        {
            Heard++;
            return Task.FromResult("en");
        }

        internal override async IAsyncEnumerable<ChatStreamUpdate> ChatStreamWithSkillsAsync(ChatSession session,
            List<ChatMessage> history, int maxTokens, [EnumeratorCancellation] CancellationToken cancellationToken,
            SamplingConfig samplingConfig, List<ToolFunction> tools, bool enableThinking, SkillRequestPlan skills,
            ILogger logger = null, int? thinkingTokenLimit = null, TextLoraAdapter lora = null)
        {
            Tools = tools;
            Asked = history;
            await Task.Yield();
            yield return ChatStreamUpdate.Parsed(string.Empty, "The user wants the weather.", null);
            yield return ChatStreamUpdate.Parsed("Let me check the weather", null, null);
            yield return ChatStreamUpdate.Parsed(string.Empty, null, new[]
            {
                new ToolCall { Name = "get_weather", Arguments = new Dictionary<string, object> { ["city"] = "Paris" } },
            });
            yield return new ChatStreamUpdate("", true, 50, 12, 40, 0, 0, 0, "tool_calls");
        }

        internal override async IAsyncEnumerable<ChatStreamUpdate> SpeechSynthesisStreamAsync(string text,
            SpeechSynthesisOptions options, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            lock (Said) Said.Add(text);
            await Task.Yield();
            yield return ChatStreamUpdate.AudioChunk(SpeechEndpointTests.Chunk(0), 24000);
            yield return new ChatStreamUpdate("", true, 3, 1, 0, 0, 0, 0, "eos") { SpeechFrames = new[] { new int[12] }, AudioSampleRate = 24000 };
        }

        internal override async IAsyncEnumerable<ChatStreamUpdate> ChatStreamWithSpeechAsync(List<ChatMessage> history, int maxTokens,
            [EnumeratorCancellation] CancellationToken cancellationToken, SamplingConfig samplingConfig, bool enableThinking,
            SpeechReplyOptions speech, TextLoraAdapter lora = null)
        {
            DirectCalls++;
            await Task.Yield();
            yield return new ChatStreamUpdate("", true, 1, 1, 0, 0, 0, 0, "eos");
        }
    }

    private Task<(ToolCallingService Service, DefaultHttpContext Context)> Chat(string extra)
        => Chat(new ToolCallingService(), "{\"role\":\"user\",\"content\":\"What is the weather in Paris?\"}", extra);

    private async Task<(ToolCallingService Service, DefaultHttpContext Context)> Chat(ToolCallingService service, string messages, string extra, KnowledgeStore knowledge = null)
    {
        string model = Path.Combine(_root, "hosted.gguf");
        if (!File.Exists(model)) BackendFailureWarmupTests.WriteProbeGguf(model);
        service.LoadModel(model, null, "cpu");
        var context = new DefaultHttpContext();
        context.Request.Body = new MemoryStream(Encoding.UTF8.GetBytes("{\"model\":\"hosted.gguf\",\"messages\":[" + messages +
            "],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," +
            "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}],\"modalities\":[\"text\",\"audio\"]" + extra + "}"));
        context.Request.ContentType = "application/json";
        context.Response.Body = new MemoryStream();
        var registry = new SkillRegistry(new SkillRegistryOptions { Roots = Array.Empty<string>() });
        var options = ServerOptionsBuilder.Build(new[] { "--model", model, "--no-skills" }, _root);
        await new OpenAIChatAdapter(service, options, new UploadStoragePolicy(Path.Combine(_root, "uploads")), registry,
            null, new SessionWorkspaceManager(Path.Combine(_root, "workspaces")), NullLoggerFactory.Instance, knowledge).ChatCompletionsAsync(context);
        return (service, context);
    }

    /// <summary>A model made for spoken conversations is asked under its own prompt, and told where the user has changed their language if
    /// the request names none. What the client says itself stays as it is.</summary>
    [Theory]
    [InlineData("", null, "明天呢？", "明天也是。", "You are heard (any).", "", "(The en.)")]
    [InlineData("", null, "", "Sunny as well.", "You are heard (any).", "(The en.)", "")]
    [InlineData("", "zh", "", "Sunny as well.", "You are heard (zh).", "", "")]
    [InlineData("{\"role\":\"system\",\"content\":\"Be brief.\"},", null, "", "Sunny as well.", "Be brief.", "", "")]
    public async Task AModelMadeForSpokenConversationsIsAskedAsSuch(string system, string language, string typed, string reply, string prompt, string second, string third)
    {
        using var service = new ToolCallingService { Hears = true };
        ((OmniSpeaker)service.SpeechOutputModel).Converses = true;
        string clip = "[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" + Convert.ToBase64String(SpokenClip()) + "\",\"format\":\"wav\"}}]";
        (_, DefaultHttpContext context) = await Chat(service, system + "{\"role\":\"user\",\"content\":\"巴黎天气怎么样？\"},{\"role\":\"assistant\",\"content\":\"今天是晴天。\"}," +
            "{\"role\":\"user\",\"content\":" + (typed.Length > 0 ? $"\"{typed}\"" : clip) + "},{\"role\":\"assistant\",\"content\":\"" + reply + "\"},{\"role\":\"user\",\"content\":" + clip + "}",
            language == null ? "" : $",\"audio\":{{\"language\":\"{language}\"}}");
        Assert.Equal(200, context.Response.StatusCode);
        Assert.Equal(new[] { ("system", prompt), ("user", "巴黎天气怎么样？"), ("assistant", "今天是晴天。"), ("user", typed + second), ("assistant", reply), ("user", third) },
            service.Asked.Select(message => (message.Role, message.Content)));
        Assert.Equal(prompt.EndsWith("(any).", StringComparison.Ordinal) ? 1 : 0, service.Heard);
    }

    /// <summary>A library is searched for the user's words, and what it holds is none of theirs.</summary>
    [Fact]
    public async Task ALibraryIsNotSearchedForTheNoteOfALanguage()
    {
        using var store = new KnowledgeStore(Path.Combine(_root, "library"), new BuiltInKnowledgeExtractor());
        KnowledgeCollection mine = await store.CreateCollectionAsync("mine");
        await store.ImportAsync(mine.Id, "staff.txt", new MemoryStream(Encoding.UTF8.GetBytes("At the desk the en office answers.")));
        using var service = new ToolCallingService { Hears = true };
        ((OmniSpeaker)service.SpeechOutputModel).Converses = true;
        (_, DefaultHttpContext context) = await Chat(service, "{\"role\":\"user\",\"content\":\"几个？\"},{\"role\":\"assistant\",\"content\":\"四个。\"},{\"role\":\"user\"," +
            "\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" + Convert.ToBase64String(SpokenClip()) + "\",\"format\":\"wav\"}}]}",
            $",\"knowledgeCollections\":[\"{mine.Id}\"]", store);
        Assert.Equal(200, context.Response.StatusCode);
        Assert.StartsWith("You are heard (any).", service.Asked[0].Content, StringComparison.Ordinal);
        string turn = service.Asked[^1].Content;
        Assert.StartsWith("Reference data", turn, StringComparison.Ordinal);
        Assert.EndsWith("End of reference data.\n\n(The en.)", turn, StringComparison.Ordinal);
        Assert.DoesNotContain("office", turn, StringComparison.Ordinal);
    }

    private static byte[] SpokenClip()
    {
        string path = Path.Combine(Path.GetTempPath(), $"ts-spoken-completion-{Guid.NewGuid():N}.wav");
        try
        {
            TensorSharp.Models.Video.WavWriter.Write(path, new[] { SophonSyntheticCompanion.Clip(0.5, 1) }, 16000);
            return File.ReadAllBytes(path);
        }
        finally { File.Delete(path); }
    }

    /// <summary>The listing names the routes a speaking model answers on: live conversations only where it hears too.</summary>
    [Theory]
    [InlineData(true, "/v1/realtime", "chat", "audio_output", "realtime")]
    [InlineData(false, null, "chat", "audio_output")]
    public void TheListingOfASpeakingModelNamesItsRoutes(bool hears, string realtime, params string[] capabilities)
    {
        string model = Path.Combine(_root, "hosted.gguf");
        if (!File.Exists(model)) BackendFailureWarmupTests.WriteProbeGguf(model);
        using var service = new ToolCallingService { Hears = hears };
        service.LoadModel(model, null, "cpu");
        var adapter = new OpenAIChatAdapter(service, ServerOptionsBuilder.Build(new[] { "--model", model, "--no-skills" }, _root),
            new UploadStoragePolicy(Path.Combine(_root, "uploads")), new SkillRegistry(new SkillRegistryOptions { Roots = Array.Empty<string>() }),
            null, new SessionWorkspaceManager(Path.Combine(_root, "workspaces")), NullLoggerFactory.Instance);

        JsonElement listed = JsonSerializer.SerializeToElement(((IValueHttpResult)adapter.ListModels()).Value).GetProperty("data")[0];

        Assert.Equal(capabilities, listed.GetProperty("capabilities").EnumerateArray().Select(c => c.GetString()));
        JsonElement audio = listed.GetProperty("audio");
        Assert.Equal(("/v1/audio/speech", realtime), (audio.GetProperty("speech_route").GetString(), audio.GetProperty("realtime_route").GetString()));
        Assert.Equal(service.SpeechOutputModel.SpeechVoices, audio.GetProperty("voices").EnumerateArray().Select(v => v.GetString()));
    }

    private static string Body(DefaultHttpContext context) => Encoding.UTF8.GetString(((MemoryStream)context.Response.Body).ToArray());

    [Fact]
    public async Task AStreamedSpokenCompletionWithToolsSendsTheCallsAndSpeaksTheContent()
    {
        var (service, context) = await Chat(",\"stream\":true,\"audio\":{\"voice\":\"female\",\"format\":\"pcm16\"}");
        Assert.Equal(200, context.Response.StatusCode);
        List<JsonElement> chunks = Body(context).Split('\n').Where(l => l.StartsWith("data: {", StringComparison.Ordinal))
            .Select(l => JsonSerializer.Deserialize<JsonElement>(l[6..])).ToList();
        JsonElement Delta(JsonElement c) => c.GetProperty("choices")[0].GetProperty("delta");
        bool Audio(JsonElement c, string key) => Delta(c).TryGetProperty("audio", out JsonElement a) && a.TryGetProperty(key, out _);

        // The text completion ran with the client's tool, and no driven reply.
        Assert.Equal(0, service.DirectCalls);
        Assert.Contains(service.Tools, t => t.Name == "get_weather");
        // id first; the content as the transcript; the reasoning and the call as a text completion's; the speech; expiry.
        Assert.True(Audio(chunks[0], "id"));
        Assert.Equal("Let me check the weather", string.Concat(chunks.Where(c => Audio(c, "transcript"))
            .Select(c => Delta(c).GetProperty("audio").GetProperty("transcript").GetString())));
        Assert.DoesNotContain(chunks, c => Delta(c).TryGetProperty("content", out JsonElement t) && t.ValueKind == JsonValueKind.String && t.GetString().Length > 0);
        Assert.Contains(chunks, c => Delta(c).TryGetProperty("reasoning_content", out _));
        int call = chunks.FindIndex(c => Delta(c).TryGetProperty("tool_calls", out _));
        Assert.True(call > 0);
        Assert.Equal("get_weather", Delta(chunks[call]).GetProperty("tool_calls")[0].GetProperty("function").GetProperty("name").GetString());
        JsonElement data = Assert.Single(chunks, c => Audio(c, "data"));
        Assert.Equal(Lfm3SpeechAudio.Pcm16(SpeechEndpointTests.Chunk(0)),
            Convert.FromBase64String(Delta(data).GetProperty("audio").GetProperty("data").GetString()));
        int expires = chunks.FindIndex(c => Audio(c, "expires_at"));
        Assert.True(expires > chunks.IndexOf(data));
        Assert.Equal("tool_calls", chunks[^1].GetProperty("choices")[0].GetProperty("finish_reason").GetString());
        // Spoken: the content, never the reasoning or the call.
        Assert.Equal(new[] { "Let me check the weather" }, service.Said);
    }

    [Fact]
    public async Task AWholeSpokenCompletionWithToolsCarriesTheCallsAndTheContentsAudio()
    {
        var (service, context) = await Chat(",\"audio\":{\"voice\":\"female\",\"format\":\"wav\"}");
        Assert.Equal(200, context.Response.StatusCode);
        JsonElement message = JsonSerializer.Deserialize<JsonElement>(Body(context)).GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("get_weather", message.GetProperty("tool_calls")[0].GetProperty("function").GetProperty("name").GetString());
        JsonElement audio = message.GetProperty("audio");
        Assert.Equal("Let me check the weather", audio.GetProperty("transcript").GetString());
        Assert.Equal(Lfm3SpeechAudio.Wav(SpeechEndpointTests.Chunk(0), 24000), Convert.FromBase64String(audio.GetProperty("data").GetString()));
        Assert.StartsWith("audio_", audio.GetProperty("id").GetString(), StringComparison.Ordinal);
        Assert.True(OpenAIChatAdapter.SpeechReplies.TryGet(audio.GetProperty("id").GetString(), out var entry));
        Assert.Null(entry.Turn);
        Assert.Equal(new[] { "Let me check the weather" }, service.Said);
    }
}
