// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Net.WebSockets;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Endpoints;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Realtime;

namespace InferenceWeb.Tests;

/// <summary><c>/v1/realtime</c> over a real socket, as the server maps it: who may talk to it, with what, and a conversation.</summary>
public sealed class RealtimeEndpointTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("ts-realtime-endpoint-").FullName;

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private sealed class ProbeModel(string path) : ModelBase(path, BackendType.Cpu)
    {
        protected override float[] ForwardCore(int[] tokens) => new float[8];

        protected override void ResetKVCacheCore() { }
    }

    /// <summary>A hosted model whose replies are written here.</summary>
    private sealed class ScriptedService(string path, bool hears) : ModelService(NullLogger<ModelService>.Instance, (_, _, _, _) => new ProbeModel(path))
    {
        public List<ChatMessage> Heard;

        public override bool IsAudioEncoderLoaded => hears;

        internal override async IAsyncEnumerable<ChatStreamUpdate> LiveReplyStreamAsync(ChatSession session, RealtimeReplyRequest request, int maxTokens,
            SamplingConfig sampling, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            Heard = request.History;
            await Task.Yield();
            yield return ChatStreamUpdate.Text("Good ");
            yield return ChatStreamUpdate.Text("day.");
            yield return new ChatStreamUpdate("", true, 7, 3, 0, 0, 0, 0, "eos");
        }
    }

    private sealed class Host : IAsyncDisposable
    {
        private WebApplication _app;

        public ScriptedService Service { get; private set; }

        public Uri Address { get; private set; }

        public static async Task<Host> StartAsync(string root, bool hears = true, bool embeddings = false)
        {
            string path = Path.Combine(root, "probe.gguf");
            BackendFailureWarmupTests.WriteProbeGguf(path);
            var service = new ScriptedService(path, hears);
            service.LoadModel(path, null, "cpu");
            ServerHostingOptions options = embeddings ? EmbeddingEndpointTests.Options(embeddings: true)
                : ServerOptionsBuilder.Build(new[] { "--model", path, "--backend", "cpu", "--no-skills" }, root);
            WebApplicationBuilder builder = WebApplication.CreateBuilder(new WebApplicationOptions { EnvironmentName = "Production" });
            builder.Logging.ClearProviders();
            builder.WebHost.UseUrls("http://127.0.0.1:0");
            // As the server makes it: with its own lifetime.
            builder.Services.AddSingleton<ModelService>(service);
            builder.Services.AddSingleton(options);
            builder.Services.AddSingleton<OpenAIRealtimeAdapter>();
            var chat = new OpenAIChatAdapter(service, options, new UploadStoragePolicy(Path.Combine(root, "uploads")),
                new SkillRegistry(new SkillRegistryOptions { Roots = Array.Empty<string>() }), null,
                new SessionWorkspaceManager(Path.Combine(root, "workspaces")), NullLoggerFactory.Instance);
            WebApplication app = builder.Build();
            app.UseRealtimeWebSockets();
            app.MapRealtimeEndpoints();
            app.MapGet("/v1/models", () => chat.ListModels());
            await app.StartAsync();
            return new Host { _app = app, Service = service, Address = new Uri(app.Urls.First()) };
        }

        /// <summary>What the server answers a client that wants to talk, with <paramref name="headers"/>: a socket, or its refusal.</summary>
        public async Task<(ClientWebSocket Socket, int Status)> TryConnect(string query = "", params (string Name, string Value)[] headers)
        {
            var socket = new ClientWebSocket();
            socket.Options.CollectHttpResponseDetails = true;
            foreach ((string name, string value) in headers)
                if (name == "protocol") socket.Options.AddSubProtocol(value); else socket.Options.SetRequestHeader(name, value);
            using var patience = new CancellationTokenSource(TimeSpan.FromSeconds(30));
            try
            {
                await socket.ConnectAsync(new UriBuilder(Address) { Scheme = "ws", Path = "/v1/realtime", Query = query }.Uri, patience.Token);
            }
            catch (WebSocketException) when (socket.HttpStatusCode != 0)
            {
                socket.Dispose();
                return (null, (int)socket.HttpStatusCode);
            }
            return (socket, 101);
        }

        /// <summary>The server is told to stop.</summary>
        public Task StopAsync() => _app.StopAsync();

        public async ValueTask DisposeAsync()
        {
            await _app.DisposeAsync();
            Service.Dispose();
        }
    }

    [Fact]
    public async Task AConversationOverTheSocket()
    {
        await using Host host = await Host.StartAsync(_root);
        (ClientWebSocket socket, int status) = await host.TryConnect("model=probe", ("protocol", "realtime"), ("protocol", "openai-insecure-api-key.none"));
        Assert.Equal(101, status);
        using ClientWebSocket _ = socket;
        Assert.Equal("realtime", socket.SubProtocol);
        JsonElement created = await Next(socket);
        Assert.Equal("session.created", created.GetProperty("type").GetString());
        Assert.Equal("probe", Path.GetFileNameWithoutExtension(created.GetProperty("session").GetProperty("model").GetString()));

        await Send(socket, """{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Hello"}]}}""");
        await Send(socket, """{"type":"response.create","response":{"output_modalities":["text"]}}""");
        var types = new List<string>();
        var text = new StringBuilder();
        JsonElement message;
        do
        {
            message = await Next(socket);
            types.Add(message.GetProperty("type").GetString());
            if (types[^1] == "response.output_text.delta") text.Append(message.GetProperty("delta").GetString());
        } while (types[^1] != "response.done");
        Assert.Equal("Good day.", text.ToString());
        Assert.Equal("completed", message.GetProperty("response").GetProperty("status").GetString());
        Assert.Contains("conversation.item.added", types);
        Assert.Equal(new[] { "Hello" }, host.Service.Heard.Where(m => m.Role == "user").Select(m => m.Content));
        using var patience = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        await socket.CloseAsync(WebSocketCloseStatus.NormalClosure, null, patience.Token);
        Assert.Equal(WebSocketCloseStatus.NormalClosure, socket.CloseStatus);
    }

    /// <summary>A message that makes no sense brings an error, and the conversation goes on.</summary>
    [Fact]
    public async Task AMessageThatCannotBeReadDoesNotEndTheConversation()
    {
        await using Host host = await Host.StartAsync(_root);
        using ClientWebSocket socket = (await host.TryConnect()).Socket;
        await Next(socket);
        foreach (string message in new[] { "{", "7", """{"type":"\ud800"}""", """{"event_id":"\ud800","type":"response.cancel"}""", """{"type":"response.cancel","ty\ud800pe":"x"}""" })
        {
            await Send(socket, message);
            JsonElement told = await Next(socket);
            Assert.Equal("error", told.GetProperty("type").GetString());
            Assert.StartsWith("invalid_", told.GetProperty("error").GetProperty("code").GetString());
        }
        await Send(socket, """{"type":"input_audio_buffer.clear"}""");
        Assert.Equal("input_audio_buffer.cleared", (await Next(socket)).GetProperty("type").GetString());
    }

    /// <summary>A server that stops takes leave of its conversations. It would wait for them otherwise, and then cut them off.</summary>
    [Fact]
    public async Task AServerThatStopsClosesTheConversation()
    {
        await using Host host = await Host.StartAsync(_root);
        using ClientWebSocket socket = (await host.TryConnect()).Socket;
        await Next(socket);
        Task stopping = host.StopAsync();
        using var patience = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        WebSocketReceiveResult last = await socket.ReceiveAsync(new ArraySegment<byte>(new byte[16 << 10]), patience.Token);
        Assert.Equal((WebSocketMessageType.Close, WebSocketCloseStatus.EndpointUnavailable), (last.MessageType, last.CloseStatus));
        await socket.CloseOutputAsync(WebSocketCloseStatus.NormalClosure, null, patience.Token);
        await stopping;
    }

    /// <summary>A browser would let any page open the socket: one from elsewhere is turned away, one of the server's own machine is not.</summary>
    [Theory]
    [InlineData(null, 101)]
    [InlineData("http://localhost:3000", 101)]
    [InlineData("http://127.0.0.1:8080", 101)]
    [InlineData("https://example.com", 403)]
    [InlineData("null", 403)]
    public async Task WhosePagesMayTalk(string origin, int expected)
    {
        await using Host host = await Host.StartAsync(_root);
        (ClientWebSocket socket, int status) = await host.TryConnect("", origin == null ? Array.Empty<(string, string)>() : new[] { ("Origin", origin) });
        socket?.Dispose();
        Assert.Equal(expected, status);
    }

    [Fact]
    public async Task ItsOwnPagesMayTalk()
    {
        await using Host host = await Host.StartAsync(_root);
        // As a proxy in front of the server passes them on.
        (ClientWebSocket socket, int status) = await host.TryConnect("", ("Host", "speech.lan:5000"), ("Origin", "http://speech.lan:5000"));
        socket?.Dispose();
        Assert.Equal(101, status);
        (socket, status) = await host.TryConnect("", ("Host", "speech.lan:5000"), ("Origin", "http://speech.lan:5001"));
        socket?.Dispose();
        Assert.Equal(403, status);
    }

    [Theory]
    [InlineData("", 101)]
    [InlineData("model=probe", 101)]
    [InlineData("model=probe.gguf", 101)]
    [InlineData("model=gpt-realtime", 404)]
    public async Task TheModelIsTheHostedOne(string query, int expected)
    {
        await using Host host = await Host.StartAsync(_root);
        (ClientWebSocket socket, int status) = await host.TryConnect(query);
        socket?.Dispose();
        Assert.Equal(expected, status);
    }

    /// <summary>The list of models says which of them a client can talk to: one that hears, though it answers in text if it does not
    /// speak.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheListOfModelsTells(bool hears)
    {
        await using Host host = await Host.StartAsync(_root, hears);
        using var client = new HttpClient { BaseAddress = host.Address };
        JsonElement model = JsonDocument.Parse(await client.GetStringAsync("/v1/models")).RootElement.GetProperty("data")[0];
        Assert.Equal(hears, model.TryGetProperty("capabilities", out JsonElement capabilities));
        if (!hears) return;
        Assert.Equal(new[] { "chat", "realtime" }, capabilities.EnumerateArray().Select(c => c.GetString()));
        Assert.Equal("/v1/realtime", model.GetProperty("audio").GetProperty("realtime_route").GetString());
        Assert.Equal("""[["text"]]""", model.GetProperty("audio").GetProperty("modalities").GetRawText());
    }

    /// <summary>Gemma 4 hears once its audio tower is loaded, as LFM3-Omni and Sophon-Realtime do.</summary>
    [Fact]
    public void Gemma4HearsWithItsAudioTower()
    {
        var model = (Gemma4RuntimeModel)RuntimeHelpers.GetUninitializedObject(typeof(Gemma4RuntimeModel));
        GC.SuppressFinalize(model);
        Assert.False(AudioInputSupport.IsAudioEncoderLoaded(model));
        var tower = (Gemma4AudioEncoder)RuntimeHelpers.GetUninitializedObject(typeof(Gemma4AudioEncoder));
        GC.SuppressFinalize(tower);
        typeof(Gemma4RuntimeModel).GetProperty(nameof(Gemma4RuntimeModel.AudioEncoder))!.SetValue(model, tower);
        Assert.True(AudioInputSupport.IsAudioEncoderLoaded(model));
    }

    [Fact]
    public async Task TheBetaProtocolIsRefused()
    {
        await using Host host = await Host.StartAsync(_root);
        Assert.Equal(400, (await host.TryConnect("model=probe", ("OpenAI-Beta", "realtime=v1"))).Status);
    }

    [Theory]
    [InlineData(true, false, null, "is a WebSocket")]
    [InlineData(false, false, "13", "audio")]
    [InlineData(true, true, "13", "embedding model")]
    public async Task WhyNot(bool hears, bool embeddings, string websocketVersion, string reason)
    {
        await using Host host = await Host.StartAsync(_root, hears, embeddings);
        // The handshake by hand: a client's socket does not tell the refusal's body.
        using var client = new HttpClient { BaseAddress = host.Address };
        using var request = new HttpRequestMessage(HttpMethod.Get, "/v1/realtime?model=probe");
        if (websocketVersion != null)
        {
            request.Headers.Connection.Add("Upgrade");
            request.Headers.Upgrade.Add(new System.Net.Http.Headers.ProductHeaderValue("websocket"));
            request.Headers.Add("Sec-WebSocket-Version", websocketVersion);
            request.Headers.Add("Sec-WebSocket-Key", Convert.ToBase64String(new byte[16]));
        }
        using HttpResponseMessage response = await client.SendAsync(request);
        Assert.Equal(400, (int)response.StatusCode);
        JsonElement error = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.GetProperty("error");
        Assert.Contains(reason, error.GetProperty("message").GetString());
        Assert.Equal("invalid_request_error", error.GetProperty("type").GetString());
    }

    private static async Task Send(ClientWebSocket socket, string text)
    {
        using var patience = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        await socket.SendAsync(Encoding.UTF8.GetBytes(text), WebSocketMessageType.Text, true, patience.Token);
    }

    private static async Task<JsonElement> Next(ClientWebSocket socket)
    {
        using var patience = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        using var whole = new MemoryStream();
        byte[] buffer = new byte[16 << 10];
        while (true)
        {
            WebSocketReceiveResult part = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), patience.Token);
            Assert.Equal(WebSocketMessageType.Text, part.MessageType);
            whole.Write(buffer, 0, part.Count);
            if (part.EndOfMessage) return JsonDocument.Parse(whole.ToArray()).RootElement;
        }
    }
}
