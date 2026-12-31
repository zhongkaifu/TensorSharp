// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
#nullable enable
using System.Net;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.AgentHost;
using TensorSharp.AgentHost.CodeExec;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Cli;
using TensorSharp.Models.Architecture;
using TensorSharp.Models.Media;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Skills;

namespace InferenceWeb.Tests;

/// <summary>
/// A picture that a tool returns: where each family's prompt has it, which file stands for it, how many of them a prompt shows,
/// and its way from an MCP server to the prompt of the next round and of the next turn.
/// </summary>
public sealed class ToolResultPictureTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "ts-tool-pictures-test-" + Guid.NewGuid().ToString("N"));

    public ToolResultPictureTests() => Directory.CreateDirectory(_root);

    public void Dispose() => Directory.Delete(_root, recursive: true);

    // ---------------------------------------------------------------- the prompt

    private static string? Template(string? resource)
    {
        if (resource == null)
            return null;
        using Stream stream = typeof(ToolResultPictureTests).Assembly.GetManifestResourceStream("InferenceWeb.Tests.Fixtures." + resource)
            ?? throw new FileNotFoundException(resource);
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    }

    private static List<ChatMessage> Looked(params string[] pictures) =>
    [
        new() { Role = "user", Content = "Is it open?" },
        new() { Role = "assistant", ToolCalls = [new() { Id = "call_1", Name = "look", Arguments = new() }] },
        new() { Role = "tool", Content = "The window.", ToolCallId = "call_1", ImagePaths = pictures.Length == 0 ? null : [.. pictures] },
    ];

    private static string Render(string? resource, string architecture, List<ChatMessage> messages) =>
        ChatTemplate.RenderFromGgufTemplate(Template(resource)!, messages, architecture: architecture,
            tools: [new() { Name = "look", Description = "Looks.", Parameters = new() }]);

    /// <summary>The place is the one of the family's own template, or of its renderer when a GGUF has none.</summary>
    [Theory]
    [InlineData("qwen35", "Qwen35.chat_template.jinja", "<tool_response>\n<|vision_start|><|image_pad|><|vision_end|>The window.\n</tool_response>")]
    [InlineData("qwen35", null, "<tool_response>\n<|vision_start|><|image_pad|><|vision_end|>The window.\n</tool_response>")]
    [InlineData("qwen4exp", "Qwen4.chat_template.jinja", "<|im_start|>tool\n<|vision_start|><|image_pad|><|vision_end|>The window.")]
    [InlineData("gemma4", null, "<|turn>tool\n<|image>The window.<turn|>")]
    [InlineData("nemochonk", null, "[TOOL_RESULTS][IMG]The window.[/TOOL_RESULTS]")]
    [InlineData("minimax-m3", null, "<response>]<]image[>[The window.</response>")]
    [InlineData("inkling2", null, "<|content_image|><|unused_200054|><|end_message|><|message_tool|>look<|content_text|>The window.")]
    [InlineData("muse-spark", "MuseSpark.chat_template.jinja", "<tool_output name=\"look\">\n<|patch|>The window.\n</tool_output>")]
    [InlineData("muse-glimmer", "MuseGlimmer.chat_template.jinja", "<tool_output name=\"look\">\n<|patch|>The window.\n</tool_output>")]
    [InlineData("muse-glimmer-1.5", "MuseGlimmer.chat_template_1_5.jinja", "<tool_output name=\"look\">\n<|patch|>The window.\n</tool_output>")]
    [InlineData("lfm3", "Lfm3.omni_chat_template.jinja", "<tool_response>\n<|vision_start|><|image|><|vision_end|>The window.\n</tool_response>")]
    [InlineData("lfm3", null, "<tool_response>\n<|vision_start|><|image|><|vision_end|>The window.\n</tool_response>")]
    [InlineData("deepseek41", null, "<tool_result><｜deepseek_image｜>The window.</tool_result>")]
    public void APictureStandsWithTheResultOfItsTool(string architecture, string? template, string shown)
    {
        Assert.True(ChatTemplate.ShowsToolResultPictures(Template(template), architecture));
        string prompt = Render(template, architecture, Looked("window.png"));
        Assert.Contains(shown, prompt);
        Assert.DoesNotContain("window.png", prompt);
    }

    /// <summary>These see nothing, or their template drops what is not text: a picture would be encoded for nothing.</summary>
    [Theory]
    [InlineData("mistral3", null)]
    [InlineData("qwen3", null)]
    [InlineData("nemotron_h_omni", "Nemotron.chat_template_3_nano_omni.jinja")]
    [InlineData("some-other-model", null)]
    public void APromptWithoutAPlaceForItSaysSo(string architecture, string? template) =>
        Assert.False(ChatTemplate.ShowsToolResultPictures(Template(template), architecture));

    // ---------------------------------------------------------------- the file

    /// <summary>A PNG of a gradient, so that a scaled one can be told from a wrong one.</summary>
    private static byte[] Png(int width, int height, byte alpha = 255)
    {
        int channels = alpha == 255 ? 3 : 4;
        var pixels = new byte[width * height * channels];
        for (int y = 0, i = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                (pixels[i], pixels[i + 1], pixels[i + 2]) = ((byte)(255 * x / width), (byte)(255 * y / height), 40);
                if (channels == 4) pixels[i + 3] = alpha;
                i += channels;
            }
        return MediaCodecs.Image.EncodePng(pixels, width, height, channels);
    }

    private SeeingModel Model(int window = 32_768, bool sees = true, string architecture = "qwen35") =>
        new(ProbeGguf(), architecture, window) { Sees = sees };

    private string ProbeGguf()
    {
        string path = Path.Combine(_root, "probe.gguf");
        if (!File.Exists(path)) BackendFailureWarmupTests.WriteProbeGguf(path);
        return path;
    }

    [Fact]
    public void APictureIsKeptAsItCameUnlessItIsLarge()
    {
        using SeeingModel model = Model();
        string folder;
        using (var pictures = new ToolPictures(NullLogger.Instance))
        {
            byte[] screen = Png(1280, 800);
            string kept = pictures.Keep(screen, model, model.MaxContextLength)!;
            Assert.Equal(screen, File.ReadAllBytes(kept));
            Assert.Equal(kept, pictures.Keep(screen, model, model.MaxContextLength));
            folder = Path.GetDirectoryName(kept)!;
            if (!OperatingSystem.IsWindows())
                Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute, File.GetUnixFileMode(folder));

            byte[] scaled = File.ReadAllBytes(pictures.Keep(Png(3000, 2000), model, model.MaxContextLength)!);
            (int width, int height) = MediaCodecs.Image.ReadDimensions(scaled);
            Assert.InRange(width * height, ToolPictures.MostPixels * 0.99, ToolPictures.MostPixels);
            Assert.Equal(1.5, (double)width / height, 0.01);
            byte[] rgba = MediaCodecs.Image.DecodeRgba(scaled, out _, out _);
            int middle = 4 * (height / 2 * width + width / 2);
            Assert.InRange(rgba[middle], 124, 131);
            Assert.InRange(rgba[middle + 1], 124, 131);
            Assert.InRange(rgba[middle + 2], 38, 42);

            // What shows through a picture is a page's white, as in every image processor.
            rgba = MediaCodecs.Image.DecodeRgba(File.ReadAllBytes(pictures.Keep(Png(2000, 2000, alpha: 0), model, model.MaxContextLength)!), out _, out _);
            Assert.All(rgba[..64], value => Assert.Equal(255, value));
        }
        Assert.False(Directory.Exists(folder));
    }

    /// <summary>The system's temporary folder is open to the commands of every chat, and what one chat's tool has pictured is not for another.</summary>
    [Fact]
    public void ACommandOfAChatCannotOpenAKeptPicture()
    {
        using SeeingModel model = Model();
        using var pictures = new ToolPictures(NullLogger.Instance);
        byte[] screen = Png(64, 64);
        string kept = pictures.Keep(screen, model, model.MaxContextLength)!;
        Assert.False(Path.GetRelativePath(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), kept).StartsWith("..", StringComparison.Ordinal), kept);
        if (!OperatingSystem.IsMacOS())
            return;

        using var runner = new ShellRunner(new CodeExecOptions
        {
            Enabled = true, Sandbox = SkillSandboxMode.Required, ScratchDirectory = _root, Timeout = TimeSpan.FromSeconds(20), MaxAutoInstalls = 0,
        });
        Assert.True(runner.CanRun, runner.UnavailableReason);
        CodeExecResult result = runner.Run(new ShellRequest($"cat '{kept}' > copy; echo nothing > '{kept}'; ls '{Path.GetDirectoryName(kept)}'; wc -c copy"),
            new SessionWorkspaceManager(_root).GetOrCreate("chat"));
        Assert.Equal(3, result.Content.Split("Operation not permitted").Length - 1);
        Assert.Matches(@"\b0 copy", result.Content);
        Assert.Equal(screen, File.ReadAllBytes(kept));
    }

    [Fact]
    public void WhatAHostThatEndedHasLeftIsDeleted()
    {
        string name = "storage-test-" + Guid.NewGuid().ToString("N"), mine = PrivateStorage.CreateOwn(name, "own-"), all = Path.GetDirectoryName(mine)!;
        try
        {
            string left = Path.Combine(all, "own-left"), other = Path.Combine(all, "own-just-made");
            File.WriteAllText(Path.Combine(Directory.CreateDirectory(left).FullName, "a.png"), "");
            Directory.CreateDirectory(other);  // whose host has not signed it yet
            foreach (string folder in new[] { mine, left })
                Directory.SetLastWriteTimeUtc(folder, DateTime.UtcNow.AddHours(-1));
            PrivateStorage.Sweep(name);
            Assert.Equal(new[] { mine, other }.Order(StringComparer.Ordinal), Directory.GetDirectories(all).Order(StringComparer.Ordinal));
        }
        finally
        {
            Directory.Delete(all, recursive: true);
        }
        PrivateStorage.Sweep(name);  // nothing is there to be swept
        Assert.False(Directory.Exists(all));
    }

    [Fact]
    public void WhatTheModelCannotSeeIsNotKept()
    {
        byte[] picture = Png(64, 64);
        using var pictures = new ToolPictures(NullLogger.Instance);
        using SeeingModel model = Model();
        Assert.NotNull(pictures.Keep(picture, model, 32_768));
        Assert.Null(pictures.Keep(picture, model, 4_096));
        Assert.Null(pictures.Keep(picture, null, 32_768));
        using (SeeingModel blind = Model(sees: false)) Assert.Null(pictures.Keep(picture, blind, 32_768));
        using (SeeingModel other = Model(architecture: "mistral3")) Assert.Null(pictures.Keep(picture, other, 32_768));

        Assert.Null(pictures.Keep(Png(16, 64), model, 32_768));
        Assert.Null(pictures.Keep(Png(3000, 40), model, 32_768));
        Assert.Null(pictures.Keep(picture[..(picture.Length / 2)], model, 32_768));
        Assert.Null(pictures.Keep(Encoding.UTF8.GetBytes("<svg/>"), model, 32_768));
    }

    [Fact]
    public void TheOldestFilesMakeRoomForNewOnes()
    {
        byte[][] each = [Png(64, 64), Png(64, 65), Png(64, 66)];
        using SeeingModel model = Model();
        using var pictures = new ToolPictures(NullLogger.Instance, mostBytes: each[1].Length + each[2].Length + 10);
        string[] kept = [.. each.Select(picture => pictures.Keep(picture, model, 32_768)!)];
        Assert.Equal([false, true, true], kept.Select(File.Exists));
        // The one that a tool returned again is not the oldest.
        Assert.Equal(kept[1], pictures.Keep(each[1], model, 32_768));
        Assert.Equal(kept[0], pictures.Keep(each[0], model, 32_768));
        Assert.Equal([true, true, false], kept.Select(File.Exists));
    }

    // ---------------------------------------------------------------- how many

    [Theory]
    [InlineData(4_096, 0)]
    [InlineData(8_192, 1)]
    [InlineData(16_384, 3)]
    [InlineData(32_768, 6)]
    [InlineData(131_072, 16)]
    [InlineData(1_048_576, 16)]
    public void AWindowShowsSoManyPicturesOfTools(int tokens, int most) => Assert.Equal(most, ToolPictures.MostIn(tokens));

    [Fact]
    public void OlderPicturesLeaveAPromptSeveralAtATime()
    {
        using SeeingModel model = Model();
        using var pictures = new ToolPictures(NullLogger.Instance);
        List<ChatMessage> history = [new() { Role = "user", Content = "Look.", ImagePaths = ["/uploads/mine.png"] }];
        // A client's own tool: its picture is part of the request.
        history.Add(new() { Role = "tool", Content = "theirs", ImagePaths = ["/uploads/theirs.png"] });
        for (int i = 0; i < 12; i++)
            history.Add(new() { Role = "tool", Content = "look " + i, ImagePaths = [pictures.Keep(Png(64, 64 + i), model, 32_768)!] });

        int Noted(int count, int most)
        {
            List<ChatMessage> before = history[..(2 + count)], held = ToolPictures.Hold(before, most);
            Assert.Equal(["/uploads/mine.png"], held[0].ImagePaths);
            Assert.Equal(["/uploads/theirs.png"], held[1].ImagePaths);
            int noted = held.Skip(2).TakeWhile(message => message.ImagePaths == null).Count();
            Assert.All(held.Skip(2).Take(noted).Select((message, i) => (message, i)), one =>
                Assert.Equal("[an earlier image is no longer shown]\n\nlook " + one.i, one.message.Content));
            Assert.Equal(before.Skip(2 + noted), held.Skip(2 + noted));
            // What a chat holds stays as it is: another model may show more of it.
            Assert.All(before.Skip(2), message => Assert.NotNull(message.ImagePaths));
            if (noted == 0) Assert.Same(before, held);
            return noted;
        }
        Assert.Equal([0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 6, 6, 6], Enumerable.Range(0, 13).Select(count => Noted(count, most: 6)));
        Assert.Equal([0, 0, 1, 2, 3], Enumerable.Range(0, 5).Select(count => Noted(count, most: 1)));
        Assert.Equal(12, Noted(12, most: 0));

        // One whose file is gone is noted wherever it stands.
        File.Delete(history[4].ImagePaths![0]);
        List<ChatMessage> gone = ToolPictures.Hold(history[..6], most: 6);
        Assert.Equal([true, true, false, true], gone.Skip(2).Select(message => message.ImagePaths != null));
        Assert.StartsWith("[an earlier image is no longer shown]", gone[4].Content);
    }

    // ---------------------------------------------------------------- the way of a picture

    /// <summary>An MCP server in the test process with one tool, <c>look</c>, that answers with <see cref="Content"/>.</summary>
    private sealed class Camera : HttpMessageHandler
    {
        public required JsonArray Content { get; init; }

        public static JsonObject Picture(byte[] png) =>
            new() { ["type"] = "image", ["mimeType"] = "image/png", ["data"] = Convert.ToBase64String(png) };

        public static JsonObject Text(string text) => new() { ["type"] = "text", ["text"] = text };

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            if (request.Method != HttpMethod.Post)
                return new(HttpStatusCode.OK);
            JsonNode message = JsonNode.Parse(await request.Content!.ReadAsStringAsync(cancellationToken))!;
            if (message["id"] is not { } id)
                return new(HttpStatusCode.Accepted);
            JsonNode result = (string?)message["method"] switch
            {
                "initialize" => JsonNode.Parse("""{"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"serverInfo":{"name":"camera","version":"1"}}""")!,
                "tools/list" => JsonNode.Parse("""{"tools":[{"name":"look","description":"Looks.","inputSchema":{"type":"object","properties":{}}}]}""")!,
                _ => new JsonObject { ["content"] = Content.DeepClone() },
            };
            string body = new JsonObject { ["jsonrpc"] = "2.0", ["id"] = id.DeepClone(), ["result"] = result }.ToJsonString();
            return new(HttpStatusCode.OK) { Content = new StringContent(body, Encoding.UTF8, "application/json") };
        }

        public Task<McpToolHost> Start() => McpToolHost.StartAsync(
            McpConfig.Parse("""{"mcpServers":{"camera":{"url":"http://localhost:9/mcp"}}}""", "test.json"), httpHandler: this);
    }

    private static readonly ToolCall Look = new() { Name = "mcp__camera__look", Arguments = new() };

    [Fact]
    public async Task TheFirstPictureOfAResultIsTheOneToShow()
    {
        byte[] first = Png(64, 64), second = Png(64, 96);
        await using McpToolHost host = await new Camera { Content = [Camera.Text("Two views."), Camera.Picture(first), Camera.Picture(second)] }.Start();
        var workspace = new SessionWorkspace(Path.Combine(_root, "workspace"), "chat");
        var offered = new List<byte[]>();
        string Kept(byte[] picture) { offered.Add(picture); return "/pictures/" + offered.Count; }

        SkillToolResult seen = SkillTools.Execute(Look, new SkillToolContext([]) { Mcp = host, Workspace = workspace, KeepPicture = Kept });
        Assert.Equal("/pictures/1", seen.Picture);
        Assert.Equal(first, Assert.Single(offered));
        // Both are files of the chat as before: the model may want to work with them.
        Assert.Equal(2, seen.Content.Split("saved as mcp/").Length - 1);

        SkillToolResult without = SkillTools.Execute(Look, new SkillToolContext([]) { Mcp = host, KeepPicture = Kept });
        Assert.Equal("/pictures/2", without.Picture);
        Assert.StartsWith($"Two views.\n[image (image/png, {first.Length} bytes)]\n[the tool succeeded and returned an image", without.Content);

        // A picture that cannot be shown leaves the text it always had.
        SkillToolResult blind = SkillTools.Execute(Look, new SkillToolContext([]) { Mcp = host });
        Assert.Null(blind.Picture);
        Assert.Equal(blind.Content, SkillTools.Execute(Look, new SkillToolContext([]) { Mcp = host, KeepPicture = _ => null }).Content);
        Assert.Equal(2, blind.Content.Split("the tool succeeded and returned an image").Length - 1);
    }

    /// <summary>The loop of <see cref="SkillsChatClient"/> and of the sub-agents.</summary>
    [Fact]
    public async Task TheAgentLoopGivesThePictureToTheNextRound()
    {
        await using McpToolHost host = await new Camera { Content = [Camera.Text("The window."), Camera.Picture(Png(64, 64))] }.Start();
        foreach (bool rendered in new[] { true, false })
        {
            var rounds = new List<List<ChatMessage>>();
            await SkillAgentLoop.RunAsync([new() { Role = "user", Content = "Is it open?" }], null,
                new SkillToolContext([]) { Mcp = host, KeepPicture = _ => "/pictures/window" },
                (messages, _, _) =>
                {
                    rounds.Add([.. messages]);
                    return Task.FromResult(new SkillTurnOutput(rounds.Count == 1
                        ? new ParsedOutput { ToolCalls = [Look] }
                        : new ParsedOutput { Content = "It is open." }));
                },
                new SkillAgentLoopOptions { ToolResultsAreRendered = rendered });
            ChatMessage result = rounds[1][^1];
            Assert.Equal(rendered ? "tool" : "user", result.Role);
            Assert.Contains("The window.", result.Content);
            if (rendered) Assert.Equal(["/pictures/window"], result.ImagePaths);
            else Assert.Null(result.ImagePaths);
        }
    }

    private const string CallsLook = "<tool_call>\n<function=mcp__camera__look>\n</function>\n</tool_call>";
    private const string Pad = "<|image_pad|>";

    private ModelService Service(Func<SeeingModel> create, out Func<SeeingModel> loaded)
    {
        SeeingModel? model = null;
        var service = new ModelService(NullLogger<ModelService>.Instance, (_, _, _, _) => model = create());
        service.LoadModel(ProbeGguf(), null, "cpu");
        service.EngineHost.SchedulerConfigOverride = new SchedulerConfig
        {
            BlockSize = 16, NumBlocks = 4_096, MaxNumRunningSequences = 2, MaxNumBatchedTokens = 32_768, MaxPrefillChunkSize = 32_768,
            SoloPrefillChunkSize = 32_768, EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
        };
        loaded = () => model!;
        return service;
    }

    private SkillRequestPlan Plan(McpToolHost host)
    {
        ServerHostingOptions options = ServerOptionsBuilder.Build(["--no-skills", "--no-multi-agent"], _root);
        options.AttachMcp(host);
        return SkillRequestPlan.Create(null!, null, null, null, "qwen35", 32_768, options, out _);
    }

    private static async Task<string> Answer(ModelService service, ChatSession session, List<ChatMessage> history, SkillRequestPlan plan)
    {
        var text = new StringBuilder();
        await foreach (ChatStreamUpdate update in service.ChatStreamWithSkillsAsync(
            session, history, 200, default, SamplingConfig.Greedy, null, false, plan))
            text.Append(update.Piece);
        return text.ToString();
    }

    /// <summary>From the server's answer to what the model reads: in the next round, and in the user's next turn, for which the
    /// page sends only what the user saw.</summary>
    [Fact]
    public async Task AModelThatSeesGetsAToolsPictureInThisTurnAndTheNext()
    {
        byte[] window = Png(640, 400);
        await using McpToolHost host = await new Camera { Content = [Camera.Text("The window."), Camera.Picture(window)] }.Start();
        using ModelService service = Service(() => Model(), out Func<SeeingModel> model);
        model().Replies = [CallsLook, "It is open.", "Yes, it is."];
        using var session = new ChatSession("chat");
        List<ChatMessage> history = [new() { Role = "user", Content = "Is it open?" }];

        Assert.EndsWith("It is open.", await Answer(service, session, history, Plan(host)));
        history.AddRange([new() { Role = "assistant", Content = "It is open." }, new() { Role = "user", Content = "Sure?" }]);
        Assert.EndsWith("Yes, it is.", await Answer(service, session, history, Plan(host)));

        List<string> prompts = model().Prompts;
        Assert.Equal(3, prompts.Count);
        string rows = new('.', SeeingModel.TokensPerImage);
        Assert.DoesNotContain(rows, prompts[0]);
        Assert.Contains($"<tool_response>\n<|vision_start|>{rows}<|vision_end|>The window.\n[image (image/png, {window.Length / 1024.0:0.#} KB)]\n</tool_response>", prompts[1]);
        Assert.Equal(1, prompts[1].Split(rows).Length - 1);
        // Each prompt goes on from the one before, so that what the cache holds of it is used.
        Assert.StartsWith(prompts[0] + CallsLook, prompts[1]);
        Assert.StartsWith(prompts[1] + "It is open.", prompts[2]);

        string file = Assert.Single(Assert.Single(model().Prepared, message => message.Role == "tool").ImagePaths!);
        Assert.Equal(window, File.ReadAllBytes(file));
        service.Dispose();
        Assert.False(Directory.Exists(Path.GetDirectoryName(file)));
    }

    /// <summary>What a tool of this host keeps for a chat is there in the chat's next turn, and in no other chat.</summary>
    [Fact]
    public async Task AToolIsToldWhichChatCallsIt()
    {
        await using McpToolHost host = await new Camera { Content = [Camera.Text("The window.")] }.Start();
        using ModelService service = Service(() => Model(), out Func<SeeingModel> model);
        model().Replies = ["One.", "Two.", "Three."];
        async Task<string> Called(ChatSession session)
        {
            SkillRequestPlan plan = Plan(host);
            await Answer(service, session, [new() { Role = "user", Content = "Is it open?" }], plan);
            return plan.ToolContext.Conversation;
        }
        using ChatSession one = new("one"), other = new("other");
        string first = await Called(one);
        Assert.Equal(first, await Called(one));
        Assert.NotEqual(first, await Called(other));
        // A host that says nothing about it gives each request its own.
        Assert.NotEqual(new SkillToolContext([]).Conversation, new SkillToolContext([]).Conversation);
    }

    [Fact]
    public async Task AModelThatDoesNotSeeReadsTheResultsText()
    {
        await using McpToolHost host = await new Camera { Content = [Camera.Text("The window."), Camera.Picture(Png(64, 64))] }.Start();
        using ModelService service = Service(() => Model(sees: false), out Func<SeeingModel> model);
        model().Replies = [CallsLook, "I cannot see."];
        using var session = new ChatSession("chat");

        Assert.EndsWith("I cannot see.", await Answer(service, session, [new() { Role = "user", Content = "Is it open?" }], Plan(host)));
        Assert.Contains("<tool_response>\nThe window.\n[the tool succeeded and returned an image (image/png, ", model().Prompts[1]);
        Assert.DoesNotContain("vision_start", model().Prompts[1]);
    }

    /// <summary>The CLI's chat has a loop of its own.</summary>
    [Fact]
    public async Task TheInteractiveCliShowsAToolsPictureToo()
    {
        byte[] window = Png(640, 400);
        await using McpToolHost host = await new Camera { Content = [Camera.Text("The window."), Camera.Picture(window)] }.Start();
        using SeeingModel model = Model();
        model.Replies = [CallsLook, "It is open.", "Yes, it is."];
        var session = new InteractiveSession(model, ProbeGguf(), BackendType.Cpu, null, new GgufPromptRenderer(), SamplingConfig.Greedy, null,
            enableThinking: false, maxTokens: 200, NullLogger.Instance) { PrefixCacheEnabled = false, Mcp = host };
        TextWriter console = Console.Out;
        using var output = new StringWriter();
        Console.SetOut(output);
        try { session.RunWithInput(new StringReader("Is it open?\nSure?\n/exit\n"), allowSteering: false); }
        finally { Console.SetOut(console); }

        Assert.DoesNotContain("[error]", output.ToString());
        Assert.Contains("It is open.", output.ToString());
        Assert.Equal(3, model.Prompts.Count);
        string rows = new('.', SeeingModel.TokensPerImage);
        Assert.Contains($"<tool_response>\n<|vision_start|>{rows}<|vision_end|>The window.\n[image (image/png, ", model.Prompts[1]);
        Assert.StartsWith(model.Prompts[0] + CallsLook, model.Prompts[1]);
        Assert.StartsWith(model.Prompts[1] + "It is open.", model.Prompts[2]);
        string file = Assert.Single(Assert.Single(model.Prepared, message => message.Role == "tool").ImagePaths!);
        Assert.False(Directory.Exists(Path.GetDirectoryName(file)));
    }

    /// <summary>A picture that costs more than the window has: the turn goes on without it.</summary>
    [Fact]
    public async Task APictureThatDoesNotFitGivesWayBeforeTheTurnDoes()
    {
        await using McpToolHost host = await new Camera { Content = [Camera.Text("The window."), Camera.Picture(Png(64, 64))] }.Start();
        int window = SeeingModel.TokensPerImage + 200;
        using ModelService service = Service(() => Model(window), out Func<SeeingModel> model);
        model().Replies = [CallsLook, "It is open."];
        using var session = new ChatSession("chat");

        Assert.EndsWith("It is open.", await Answer(service, session, [new() { Role = "user", Content = "Is it open?" }], Plan(host)));
        Assert.Contains("<tool_response>\n[an earlier image is no longer shown]\n\nThe window.\n[image (image/png, ", model().Prompts[1]);
        Assert.InRange(model().Prompts[1].Length, 1, window);
    }

    /// <summary>
    /// A model of a family whose template has a place for a tool's picture. Its encoder turns each picture into
    /// <see cref="TokensPerImage"/> tokens where the placeholder is, and it answers with <see cref="Replies"/>, one a request,
    /// one character a token.
    /// </summary>
    private sealed class SeeingModel : ModelBase, IMultimodalPromptExpander, IVisionCapableModel
    {
        public const int TokensPerImage = 6_000;
        private int _written;
        private bool _fresh = true;

        public SeeingModel(string path, string architecture, int window) : base(path, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = architecture, VocabSize = 128, NumLayers = 1 };
            Tokenizer = new AsciiTokenizer();
            _maxContextLength = window;
        }

        public bool Sees { get; init; } = true;
        public string[] Replies { get; set; } = [];
        /// <summary>The prompt of each request as the model got it.</summary>
        public List<string> Prompts { get; } = [];
        /// <summary>The conversation whose pictures were last encoded.</summary>
        public List<ChatMessage> Prepared { get; private set; } = [];

        public bool IsVisionEncoderLoaded => Sees;
        public void LoadVisionEncoder(string mmProjPath) => throw new NotSupportedException();
        public void SetVisionEmbeddings(Tensor embeddings, int position) => embeddings?.Dispose();

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(
            IMultimodalPromptContext context, List<ChatMessage> history, List<int> tokens)
        {
            Prepared = [.. history];
            string prompt = Tokenizer.Decode(tokens);
            Assert.Equal(history.Sum(message => message.ImagePaths?.Count ?? 0), prompt.Split(Pad).Length - 1);
            return Tokenizer.Encode(prompt.Replace(Pad, new string('.', TokensPerImage)));
        }

        public override bool SupportsKVStateSnapshot => true;
        public override bool SupportsCrossSequenceKvReuse => false;
        public override string KVStateFingerprint => "tool-pictures";
        public override long ComputeKVBlockByteSize(int tokenCount) => 4L * tokenCount;
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination) => true;
        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source) => true;

        protected override float[] ForwardCore(int[] tokens)
        {
            if (_fresh)
                Prompts.Add("");
            string reply = Replies[Prompts.Count - 1], text = Tokenizer.Decode([.. tokens]);
            // A prompt may come in several pieces; after it, each token of the reply does.
            if (_fresh || text != reply[(_written - 1).._written])
            {
                Prompts[^1] += text;
                _written = 0;
            }
            _fresh = false;
            var logits = new float[128];
            logits[_written < reply.Length ? reply[_written++] : 1] = 10;
            return logits;
        }

        protected override void ResetKVCacheCore() => _fresh = true;
    }

    private sealed class AsciiTokenizer : ITokenizer
    {
        public string[] Vocab => [.. Enumerable.Range(0, 128).Select(i => ((char)i).ToString())];
        public int VocabSize => 128;
        public int BosTokenId => -1;
        public int[] EosTokenIds => [1];
        public bool IsEos(int id) => id == 1;
        public int LookupToken(string token) => -1;
        public List<int> Encode(string text, bool addSpecial = true) => [.. text.Select(c => c < 128 ? (int)c : '?')];
        public string Decode(List<int> tokens) => new([.. tokens.Select(id => (char)id)]);
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.Add((byte)token);
    }
}
