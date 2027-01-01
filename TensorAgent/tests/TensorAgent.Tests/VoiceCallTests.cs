// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Net;
using System.Net.Http.Json;
using System.Net.WebSockets;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading.Channels;
using Microsoft.Extensions.Logging.Abstractions;
using TensorAgent.Core.Hosting;
using TensorAgent.Core.Sessions;
using TensorAgent.Core.Sharing;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Realtime;

namespace TensorAgent.Tests;

/// <summary>The host's side of the page's calls: the live conversation over the loopback server's socket, who gets one, what it keeps free of other
/// work, and that what was said is kept in the chat.</summary>
public sealed class VoiceCallTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "tensoragent-call-" + Guid.NewGuid().ToString("N"));

    public void Dispose() { try { Directory.Delete(_root, recursive: true); } catch { } }

    private sealed class ProbeModel(string path) : ModelBase(path, BackendType.Cpu)
    {
        protected override float[] ForwardCore(int[] tokens) => new float[8];
        protected override void ResetKVCacheCore() { }
    }

    private sealed class Speaker : ISpeechOutputModel
    {
        public string? SpokenReplySystemPrompt(string? language) => "You are on the phone.";
        public string? AssistantSystemPrompt => "You help.";
        public bool HasSpeechOutput => true;
        public string? SpeechOutputUnavailableReason => null;
        public IReadOnlyList<string> SpeechVoices => ["anna"];
        public int SpeechSampleRate => 24000;
        public bool IsSpeechVoice(string voice) => voice == "anna";
        public List<int> SpeechSynthesisPrompt(string text, string? language, string? voice) => [1];
        public string SpeechReplyInstruction(SpeechReplyOptions options) => "";
        public int SpeechOpeningToken(SpeechReplyMode mode) => -1;
        public SpeechReplyDriver CreateSpeechDriver(IReadOnlyList<int> promptTokens, SpeechReplyOptions options) => throw new NotSupportedException();
    }

    /// <summary>A model that hears and speaks, whose replies are written here, or never end.</summary>
    private sealed class CalledService(bool hears = true, bool endless = false) : ModelService(NullLogger<ModelService>.Instance, (path, _, _, _) => new ProbeModel(path))
    {
        public volatile bool Replying;
        public override string Architecture => "qwen35";
        public override bool IsAudioEncoderLoaded => hears;
        public override ISpeechOutputModel SpeechOutputModel { get; } = new Speaker();

        internal override async IAsyncEnumerable<ChatStreamUpdate> LiveReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens,
            SamplingConfig sampling, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            await Task.Yield();
            if (endless)
            {
                Replying = true;
                try { await Task.Delay(Timeout.Infinite, cancellationToken); }
                finally { Replying = false; }
            }
            yield return ChatStreamUpdate.Text("Good day.");
            yield return new ChatStreamUpdate("", true, 7, 3, 0, 0, 0, 0, "eos");
        }
    }

    private AgentAppHost Start(bool hears = true, bool endless = false)
    {
        var service = new CalledService(hears, endless);
        var host = new AgentAppHost(new AgentPaths(Path.Combine(_root, "data"), Path.Combine(_root, "cache")), modelService: service);
        string path = Path.Combine(_root, "probe.gguf");
        using (var writer = new BinaryWriter(File.Create(path)))
        {
            writer.Write(0x46554747u);
            writer.Write(3u);
            writer.Write(0UL);
            writer.Write(0UL);
            writer.Write(new byte[8]);
        }
        service.LoadModel(path, null!, "cpu");
        host.Server.Start();
        return host;
    }

    /// <summary>A client as the page is one: with the launch token's cookie.</summary>
    private static HttpClient Page(AgentAppHost host)
    {
        var cookies = new CookieContainer();
        cookies.Add(new Uri(host.Server.BaseUrl), new Cookie(LoopbackServer.TokenCookie, host.Server.Token));
        return new HttpClient(new HttpClientHandler { CookieContainer = cookies }) { BaseAddress = new Uri(host.Server.BaseUrl) };
    }

    private static async Task<JsonElement> Post(HttpClient http, string route, object body)
    {
        using HttpResponseMessage response = await http.PostAsJsonAsync(route, body);
        Assert.True(response.IsSuccessStatusCode, await response.Content.ReadAsStringAsync());
        return await response.Content.ReadFromJsonAsync<JsonElement>();
    }

    /// <summary>A microphone and a loudspeaker: what was opened, what is to be played, and how often it fell silent.</summary>
    private sealed class Device : ICallDevice, ICallLine
    {
        public string? Refusal;
        public bool? Call;
        public Action<short[]> Heard = null!;
        public Action<string> Lost = null!;
        public readonly Channel<(short[] Samples, Action Played)> Loudspeaker = Channel.CreateUnbounded<(short[], Action)>();
        public int Stops;
        public readonly TaskCompletionSource Closed = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public Task<string?> RefusedAsync() => Task.FromResult(Refusal);

        public ICallLine Open(bool call, Action<short[]> heard, Action<string> lost)
        {
            (Call, Heard, Lost) = (call, heard, lost);
            return this;
        }

        public void Play(short[] samples, Action played) => Assert.True(Loudspeaker.Writer.TryWrite((samples, played)));
        public void Stop() => Stops++;
        public void Dispose() => Closed.TrySetResult();
    }

    private static async Task<ClientWebSocket> Sound(AgentAppHost host, string more = "")
    {
        var socket = new ClientWebSocket();
        socket.Options.SetRequestHeader("Origin", host.Server.BaseUrl);
        await socket.ConnectAsync(new Uri(host.Server.BaseUrl.Replace("http", "ws", StringComparison.Ordinal) + host.SoundAddress + more), default);
        return socket;
    }

    private static async Task<JsonElement> Next(WebSocket socket)
    {
        using var patience = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        var message = new MemoryStream();
        byte[] piece = new byte[4096];
        WebSocketReceiveResult read;
        do
        {
            read = await socket.ReceiveAsync(piece, patience.Token);
            Assert.NotEqual(WebSocketMessageType.Close, read.MessageType);
            message.Write(piece, 0, read.Count);
        }
        while (!read.EndOfMessage);
        return JsonSerializer.Deserialize<JsonElement>(message.ToArray());
    }

    [Fact]
    public async Task APageHoldsACallOverTheLoopbackServer()
    {
        using AgentAppHost host = Start();
        var calls = new List<bool>();
        host.CallsChanged += calls.Add;
        using HttpClient http = Page(host);
        JsonElement call = await Post(http, "/api/voice/call", new { now = "2026-12-30T17:05:00+09:00" });
        Assert.Contains("ask_agent", call.GetProperty("session").GetProperty("instructions").GetString(), StringComparison.Ordinal);
        Assert.Equal(JsonValueKind.Object, call.GetProperty("agent").ValueKind);

        // A WebView may not send its cookie with a WebSocket: the address is enough.
        using var socket = new ClientWebSocket();
        socket.Options.AddSubProtocol("realtime");
        socket.Options.SetRequestHeader("Origin", host.Server.BaseUrl);
        await socket.ConnectAsync(new Uri(new Uri(host.Server.BaseUrl.Replace("http", "ws", StringComparison.Ordinal)), call.GetProperty("url").GetString()), default);
        Assert.Equal("realtime", socket.SubProtocol);
        Assert.Equal("session.created", (await Next(socket)).GetProperty("type").GetString());
        Assert.True(host.IsOnACall);

        async Task Send(string message) => await socket.SendAsync(Encoding.UTF8.GetBytes(message), WebSocketMessageType.Text, true, default);
        await Send($$"""{"type":"session.update","session":{{call.GetProperty("session").GetRawText()}}}""");
        await Send("""{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Hello"}]}}""");
        await Send("""{"type":"response.create","response":{"output_modalities":["text"]}}""");
        var types = new List<string>();
        string said = "";
        do
        {
            JsonElement message = await Next(socket);
            types.Add(message.GetProperty("type").GetString()!);
            Assert.False(types[^1] == "error", message.GetRawText());
            if (types[^1] == "response.output_text.delta") said += message.GetProperty("delta").GetString();
        }
        while (types[^1] != "response.done");
        Assert.Equal("Good day.", said);
        Assert.Contains("session.updated", types);

        await socket.CloseAsync(WebSocketCloseStatus.NormalClosure, null, default);
        for (int i = 0; i < 400 && calls.Count < 2; i++) await Task.Delay(25);
        Assert.False(host.IsOnACall);
        // (The device stays awake for as long.)
        Assert.Equal([true, false], calls);
    }

    /// <summary>An app that quits during a call ends it first: the reply in progress would hold the engine for as long as it is. And what calls begin with
    /// is not read once more after this one, on a model that is being released.</summary>
    [Fact]
    public async Task AnAppThatQuitsEndsItsCall()
    {
        AgentAppHost host = Start(endless: true);
        var service = (CalledService)host.ModelService;
        var device = new Device();
        host.CallDevice = device;
        // (The sound ends with the call and not with the server, which closes once the engine has left the model.)
        host.EngineHasWorkInFlight = () => service.Replying || !device.Closed.Task.IsCompleted;
        int read = 0;
        host.PrepareCalls = _ => { Interlocked.Increment(ref read); return Task.FromResult(true); };
        using HttpClient http = Page(host);
        JsonElement call = await Post(http, "/api/voice/call", new { });
        using var socket = new ClientWebSocket();
        socket.Options.SetRequestHeader("Origin", host.Server.BaseUrl);
        await socket.ConnectAsync(new Uri(new Uri(host.Server.BaseUrl.Replace("http", "ws", StringComparison.Ordinal)), call.GetProperty("url").GetString()), default);
        async Task Send(string message) => await socket.SendAsync(Encoding.UTF8.GetBytes(message), WebSocketMessageType.Text, true, default);
        await Send("""{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Hello"}]}}""");
        await Send("""{"type":"response.create","response":{"output_modalities":["text"]}}""");
        using ClientWebSocket sound = await Sound(host);
        Assert.True((await Next(sound)).GetProperty("listens").GetBoolean());
        for (int i = 0; i < 1200 && !service.Replying; i++) await Task.Delay(25);
        Assert.True(service.Replying);

        Assert.True(await Task.Run(() => host.ShutDownWithin(TimeSpan.FromSeconds(45))), "the call's reply or its sound went on");
        Assert.False(host.IsOnACall);
        await Task.Delay(2500);   // (a warm-up begins two seconds after it was started)
        Assert.Equal(0, read);
        long warmed = host.PrefixCacheWarmupsStarted;
        host.WarmThePrefixCache();
        Assert.Equal(warmed, host.PrefixCacheWarmupsStarted);
    }

    /// <summary>A call that begins while the model still reads what calls begin with stops that, for it needs the model itself. It is made up for once the
    /// user has hung up: the next call, and with what is kept on disk the first one after the next start, finds it read.</summary>
    [Fact]
    public async Task WhatACallCutShortIsReadAfterIt()
    {
        using AgentAppHost host = Start();
        int begun = 0, read = 0;
        host.WarmUpFrames = (_, _) => Frames();
        host.PrepareCalls = async token =>
        {
            if (Interlocked.Increment(ref begun) == 1) await Task.Delay(Timeout.Infinite, token);
            Interlocked.Increment(ref read);
            return true;
        };
        static async IAsyncEnumerable<object> Frames()
        {
            await Task.Yield();
            yield return new { done = true };
        }
        async Task Until(Func<bool> condition)
        {
            for (int i = 0; i < 800 && !condition(); i++) await Task.Delay(25);
            Assert.True(condition());
        }

        host.WarmThePrefixCache();
        await Until(() => begun == 1);
        await host.PrepareForACallAsync(default);
        using (host.BeginCall())
        {
            await Task.Delay(100);
            Assert.Equal((1, 0), (begun, read));
        }
        await Until(() => read == 1);
        Assert.Equal((2, 1), (begun, host.PrefixCacheWarmupsStarted));
        // Once is enough.
        host.BeginCall().Dispose();
        await Task.Delay(2500);
        Assert.Equal(2, begun);
    }

    /// <summary>What a GPU backend that died did to a call only its page was told: before the next call it is made again.</summary>
    [Fact]
    public async Task ACallAfterADeadBackendWaitsForANewOne()
    {
        using AgentAppHost host = Start();
        var causes = new List<string>();
        host.EnginePoisoned += causes.Add;
        await host.PrepareForACallAsync(default);
        Assert.Empty(causes);
        host.HasDeadBackend = () => true;
        await host.PrepareForACallAsync(default);
        Assert.Contains("earlier call", Assert.Single(causes), StringComparison.Ordinal);
        Assert.False(host.EngineNeedsReload);
    }

    /// <summary>Where the page's web view has no microphone the app's own is the page's: it hears what the device hears, and knows how much of what it gave
    /// to the loudspeaker was heard. What an interruption throws away counts for nothing, also if the device says later that it is done with it.</summary>
    [Fact]
    public async Task APageHearsAndSpeaksThroughTheAppsOwnDevice()
    {
        using AgentAppHost host = Start();
        Assert.Null(host.SoundAddress);
        var device = new Device();
        host.CallDevice = device;
        using ClientWebSocket socket = await Sound(host);
        Assert.True((await Next(socket)).GetProperty("listens").GetBoolean());
        Assert.True(device.Call);

        device.Heard([1, -2, 300]);
        var heard = new byte[64];
        WebSocketReceiveResult read = await socket.ReceiveAsync(heard, default);
        Assert.Equal((WebSocketMessageType.Binary, true, 6), (read.MessageType, read.EndOfMessage, read.Count));
        Assert.Equal(new short[] { 1, -2, 300 }, MemoryMarshal.Cast<byte, short>(heard.AsSpan(0, 6)).ToArray());

        async Task Play(int samples) => await socket.SendAsync(MemoryMarshal.AsBytes<short>(Enumerable.Repeat((short)5, samples).ToArray()).ToArray(), WebSocketMessageType.Binary, true, default);
        await Play(2400);
        var pieces = new List<(short[] Samples, Action Played)>();
        for (int i = 0; i < 3; i++) pieces.Add(await device.Loudspeaker.Reader.ReadAsync());
        Assert.Equal([960, 960, 480], pieces.Select(piece => piece.Samples.Length));
        pieces[0].Played();
        Assert.Equal(960, (await Next(socket)).GetProperty("played").GetInt32());
        pieces[1].Played();
        Assert.Equal(1920, (await Next(socket)).GetProperty("played").GetInt32());

        await socket.SendAsync("""{"clear":7}"""u8.ToArray(), WebSocketMessageType.Text, true, default);
        JsonElement cleared = await Next(socket);
        Assert.Equal((7, 1920, 1), (cleared.GetProperty("cleared").GetInt32(), cleared.GetProperty("played").GetInt32(), device.Stops));
        pieces[2].Played();
        await Play(100);
        (await device.Loudspeaker.Reader.ReadAsync()).Played();
        Assert.Equal(100, (await Next(socket)).GetProperty("played").GetInt32());

        Assert.False(device.Closed.Task.IsCompleted);
        await socket.CloseAsync(WebSocketCloseStatus.NormalClosure, null, default);
        await device.Closed.Task.WaitAsync(TimeSpan.FromSeconds(10));
    }

    [Fact]
    public async Task ADeviceThatCannotListenSaysWhy()
    {
        using AgentAppHost host = Start();
        var device = new Device { Refusal = "No microphone." };
        host.CallDevice = device;
        using (ClientWebSocket refused = await Sound(host))
        {
            Assert.Equal("No microphone.", (await Next(refused)).GetProperty("error").GetString());
            Assert.Equal(WebSocketMessageType.Close, (await refused.ReceiveAsync(new byte[16], default)).MessageType);
        }
        Assert.Null(device.Call);

        // One that is unplugged. (A recording of a voice hears it as it is.)
        device.Refusal = null;
        using ClientWebSocket socket = await Sound(host, "&raw=1");
        Assert.True((await Next(socket)).GetProperty("listens").GetBoolean());
        Assert.False(device.Call);
        device.Lost("It is gone.");
        Assert.Equal("It is gone.", (await Next(socket)).GetProperty("error").GetString());
        await socket.CloseAsync(WebSocketCloseStatus.NormalClosure, null, default);
        await device.Closed.Task.WaitAsync(TimeSpan.FromSeconds(10));
    }

    [Theory]
    [InlineData("/v1/realtime")]
    [InlineData("/api/agent/sound")]
    public async Task OnlyThePageOfThisLaunchIsLetIn(string route)
    {
        using AgentAppHost host = Start();
        var device = new Device();
        host.CallDevice = device;
        async Task<HttpStatusCode> Status(string query, string? origin = null)
        {
            using var socket = new ClientWebSocket();
            socket.Options.CollectHttpResponseDetails = true;
            if (origin != null) socket.Options.SetRequestHeader("Origin", origin);
            await Assert.ThrowsAsync<WebSocketException>(() => socket.ConnectAsync(new Uri(host.Server.BaseUrl.Replace("http", "ws", StringComparison.Ordinal) + route + query), default));
            return socket.HttpStatusCode;
        }
        Assert.Equal(HttpStatusCode.Forbidden, await Status(""));
        Assert.Equal(HttpStatusCode.Forbidden, await Status("?token=wrong"));
        Assert.Equal(HttpStatusCode.Forbidden, await Status("?token=" + host.Server.Token, "https://elsewhere.example"));
        Assert.False(host.IsOnACall);
        Assert.Null(device.Call);
        using HttpClient http = Page(host);
        Assert.Equal(HttpStatusCode.BadRequest, (await http.GetAsync(route)).StatusCode);
    }

    [Fact]
    public async Task AModelThatDoesNotHearTakesNoCall()
    {
        using AgentAppHost host = Start(hears: false);
        using HttpClient http = Page(host);
        using HttpResponseMessage refused = await http.PostAsJsonAsync("/api/voice/call", new { });
        Assert.Equal(HttpStatusCode.Conflict, refused.StatusCode);
        Assert.Contains("does not hear", await refused.Content.ReadAsStringAsync(), StringComparison.Ordinal);
        JsonElement models = await http.GetFromJsonAsync<JsonElement>("/api/models");
        Assert.False(models.GetProperty("calls").GetProperty("available").GetBoolean());
    }

    /// <summary>What is said between two turns is in no request: the page has it kept, and a chat that is opened again shows who said what.</summary>
    [Fact]
    public async Task WhatWasSaidIsKeptWithTheChat()
    {
        using AgentAppHost host = Start();
        using HttpClient http = Page(host);
        JsonElement session = await Post(http, "/api/sessions?conversation=new", new { });
        string id = session.GetProperty("sessionId").GetString()!, conversation = session.GetProperty("conversationId").GetString()!;
        object[] messages =
        [
            new { role = "user", content = "Hello there.", call = "said" },
            new { role = "assistant", content = "Hi! What can I do?", call = "said" },
            new { role = "user", content = "Read the headline.", call = "task" },
            new { role = "assistant", content = "It reads Example Domain." },
        ];
        Assert.True((await Post(http, "/api/agent/transcript", new { sessionId = id, messages })).GetProperty("kept").GetBoolean());
        Assert.Equal(["said", "said", "task", null], host.Conversations.Load(conversation)!.Messages.Select(message => message.Call));
        Assert.False((await Post(http, "/api/agent/transcript", new { sessionId = "none", messages })).GetProperty("kept").GetBoolean());
        // Nobody works there: the page asks anew.
        Assert.False((await Post(http, "/api/chat/add", new { sessionId = id, text = "And the date." })).GetProperty("read").GetBoolean());
        JsonElement again = await Post(http, "/api/sessions?conversation=" + conversation, new { });
        Assert.Equal(["said", "said", "task", null], again.GetProperty("messages").EnumerateArray()
            .Select(message => message.TryGetProperty("call", out JsonElement kind) ? kind.GetString() : null));
    }

    // ------------------------------------------------------------------------------------------------ what is said while the agent works

    private static readonly (string Role, string? Call, string Content) Asked = ("user", "task", "Read the headline."), Trains = ("user", "task", "And look for trains."),
        Waiting = ("user", "said", "Take your time."), Sure = ("assistant", "said", "I will."), Answer = ("assistant", null, "It reads Example Domain.");

    private static JsonElement Request(string session, params (string Role, string? Call, string Content)[] messages)
        => JsonSerializer.SerializeToElement(new { sessionId = session, messages = messages.Select(message => new { role = message.Role, content = message.Content, call = message.Call }) });

    private static (string Role, string? Call, string Content)[] Kept(ConversationStore conversations, string id)
        => conversations.Load(id)!.Messages.Select(message => (message.Role, message.Call, message.Content)).ToArray();

    private static async Task<(string Session, string Conversation)> Open(HttpClient http, string conversation = "new")
    {
        JsonElement opened = await Post(http, "/api/sessions?conversation=" + conversation, new { });
        return (opened.GetProperty("sessionId").GetString()!, opened.GetProperty("conversationId").GetString()!);
    }

    /// <summary>A turn of the agent, as a request of the page begins one. What this returns has it answer, and waits until it has.</summary>
    private static Func<Task> Work(AgentAppHost host, string session, string conversation, JsonElement request)
    {
        var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        host.Recorder.Record(session, request);
        string turn = host.Turns.Start(conversation, Frames, session, AskedMessage.Of(request));
        return async () =>
        {
            done.SetResult();
            for (int i = 0; i < 400 && host.Turns.StatusOfId(turn)!.IsRunning; i++) await Task.Delay(25);
        };

        async IAsyncEnumerable<object> Frames([EnumeratorCancellation] CancellationToken stop)
        {
            await done.Task.WaitAsync(stop);
            yield return new { token = Answer.Content };
            yield return new { done = true, sessionId = session };
        }
    }

    /// <summary>The answer stands behind what it answers, wherever the page is by then. What the page kept without knowing that answer takes nothing away, and
    /// a chat that is opened meanwhile stays as it was.</summary>
    [Fact]
    public async Task AnAnswerStandsBehindWhatItAnswers()
    {
        using AgentAppHost host = Start();
        using HttpClient http = Page(host);
        (string otherSession, string other) = await Open(http);
        host.Recorder.Record(otherSession, Request(otherSession, ("user", null, "Something else")));
        DateTimeOffset untouched = host.Conversations.Load(other)!.UpdatedAt;
        (string session, string conversation) = await Open(http);
        Func<Task> end = Work(host, session, conversation, Request(session, Asked));

        JsonElement said = Request(session, Asked, Waiting, Sure);
        Assert.True((await Post(http, "/api/agent/transcript", said)).GetProperty("kept").GetBoolean());
        Assert.Equal([Asked, Waiting, Sure], Kept(host.Conversations, conversation));
        JsonElement again = await Post(http, "/api/sessions?conversation=" + conversation, new { });
        Assert.Equal(0, again.GetProperty("unanswered").GetInt32());
        Assert.Equal(session, again.GetProperty("activeTurn").GetProperty("session").GetString());

        await Open(http, other);
        await end();
        Assert.Equal([Asked, Answer, Waiting, Sure], Kept(host.Conversations, conversation));
        await Post(http, "/api/agent/transcript", said);
        Assert.Equal([Asked, Answer, Waiting, Sure], Kept(host.Conversations, conversation));
        again = await Post(http, "/api/sessions?conversation=" + conversation, new { });
        Assert.Equal(JsonValueKind.Null, again.GetProperty("unanswered").ValueKind);
        Assert.Equal(untouched, host.Conversations.Load(other)!.UpdatedAt);
    }

    /// <summary>... and behind what the agent has read in the same turn, which stands where it was read: once, however often the page asks about it.</summary>
    [Fact]
    public async Task WhatTheAgentHasReadStandsBeforeItsAnswer()
    {
        using AgentAppHost host = Start();
        using HttpClient http = Page(host);
        (string session, string conversation) = await Open(http);
        Func<Task> end = Work(host, session, conversation, Request(session, Asked));
        (string, string?, string) late = ("user", "task", "And for flights.");
        await Post(http, "/api/agent/transcript", Request(session, Asked, Waiting, Trains, late));

        Task<JsonElement> Add((string Role, string? Call, string Content) message) => Post(http, "/api/chat/add", new
        {
            sessionId = session, id = message.Content, text = "They say: " + message.Content, message = new { role = message.Role, content = message.Content, call = message.Call },
        });
        using (var turn = await host.Sessions.GetSession(session).WebUiTurns.EnterAsync(false, default))
        {
            Task<JsonElement> adding = Add(Trains);
            IReadOnlyList<string> read = [];
            for (int i = 0; i < 400 && read.Count == 0; i++, await Task.Delay(25)) read = turn.Additions.Read();
            Assert.Equal(["They say: " + Trains.Content], read);
            Assert.True((await adding).GetProperty("read").GetBoolean());
            Assert.True((await Add(Trains)).GetProperty("read").GetBoolean());
        }
        Assert.Equal([Asked, Trains, Waiting, late], Kept(host.Conversations, conversation));
        Assert.False((await Add(late)).GetProperty("read").GetBoolean());
        await end();
        Assert.Equal([Asked, Trains, Answer, Waiting, late], Kept(host.Conversations, conversation));
    }

    /// <summary>What another app shared has been used once it was typed on a call, and not because something else was said meanwhile.</summary>
    [Fact]
    public async Task WhatWasSharedIsNotOfferedAgainOnceItWasTypedOnACall()
    {
        using AgentAppHost host = Start();
        using HttpClient http = Page(host);
        (string session, _) = await Open(http);
        Assert.True(host.Shares.Offer(new PendingShare("shared", "Trains.", [], [], "", NewChat: true, AutoSend: false)));
        await Post(http, "/api/agent/transcript", Request(session, Waiting));
        Assert.Equal(1, host.Shares.PendingCount);
        await Post(http, "/api/agent/transcript", new { sessionId = session, messages = new[] { new { role = "user", content = "Trains.", call = "said" } }, shareIds = new[] { "shared" } });
        Assert.Equal(0, host.Shares.PendingCount);
    }

    /// <summary>The agent is asked for a message that waited for it without what was said behind that, and the chat keeps both.</summary>
    [Fact]
    public void WhatWasSaidBehindARequestStaysThere()
    {
        var conversations = new ConversationStore(Path.Combine(_root, "chats"));
        var recorder = new ConversationRecorder(conversations);
        string id = recorder.Bind("session", "new").Id;
        recorder.Keep("session", Request("session", Asked, Answer, Trains, Waiting));
        recorder.Record("session", Request("session", Asked, Answer, Trains));
        Assert.Equal([Asked, Answer, Trains, Waiting], Kept(conversations, id));
        JsonElement asked = recorder.SteeringRequest("session", Request("session", Trains));
        Assert.Equal([Asked.Content, Answer.Content, Trains.Content], asked.GetProperty("messages").EnumerateArray().Select(message => message.GetProperty("content").GetString()));

        // The same words once more are another message, and what the voice said last is no answer that a new one could replace.
        recorder.Keep("session", Request("session", Asked, Answer, Asked, Waiting, Sure));
        recorder.Complete("session", "It has changed.", asked: AskedMessage.Of(Request("session", Asked, Answer, Asked)));
        recorder.Complete("session", "By the way.");
        Assert.Equal([Asked, Answer, Asked, ("assistant", null, "It has changed."), Waiting, Sure, ("assistant", null, "By the way.")], Kept(conversations, id));

        // A page that begins anew from an earlier message means that the rest is gone.
        recorder.Record("session", Request("session", Asked));
        Assert.Equal([Asked], Kept(conversations, id));
    }
}
