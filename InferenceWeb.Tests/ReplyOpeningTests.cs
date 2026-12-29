// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

namespace InferenceWeb.Tests;

/// <summary>
/// <see cref="ChatProtocol.ReplyOpensUnseen"/>: the formats whose replies begin with tokens that no client sees, for which the scheduler
/// ends no step of prompts early.
/// </summary>
public class ReplyOpeningTests
{
    [Fact]
    public void RepliesOpenUnseen_WhereTheModelWritesAHeader()
    {
        string[] Opening(bool thinking) => ChatProtocolRegistry.All.Where(protocol => protocol.ReplyOpensUnseen(thinking, null)).Select(protocol => protocol.Id).Order().ToArray();
        string[] always = { "harmony", "inkling2", "muse-glimmer", "muse-glimmer-1.5", "muse-spark" };
        Assert.Equal(always, Opening(thinking: false));
        Assert.Equal(always.Concat(new[] { "gemma4", "lfm3", "mistral5", "qwen3" }).Order(), Opening(thinking: true));
    }

    /// <summary>The header each of them opens with really shows nothing, and the text behind it does.</summary>
    [Theory]
    [InlineData("gpt-oss", false, "<|channel|>analysis<|message|>")]
    [InlineData("inkling2", false, "<|message_model|><|content_text|>")]
    [InlineData("muse-spark", false, " to=self<|message|>")]
    [InlineData("muse-glimmer", true, " to=self<|message|>")]
    [InlineData("muse-glimmer-1.5", true, " to=self<|message|>")]
    [InlineData("gemma4", true, "<|channel>thought\n")]
    [InlineData("lfm3", true, "<think>")]
    [InlineData("nemochonk", true, "[THINK]")]
    [InlineData("qwen3", true, "<think>\n")]
    public void TheHeaderShowsNothing(string architecture, bool thinking, string header)
    {
        Assert.True(ChatProtocolRegistry.For(architecture)!.ReplyOpensUnseen(thinking, null));
        IOutputParser parser = OutputParserFactory.Create(architecture);
        parser.Init(thinking, null);
        ParsedOutput opening = parser.Add(header, false);
        Assert.True(string.IsNullOrEmpty(opening.Content) && string.IsNullOrEmpty(opening.Thinking), $"shown: {opening.Content}{opening.Thinking}");
        ParsedOutput text = parser.Add("Twelve words follow, and none of them is a tag or its beginning. ", false), end = parser.Add(string.Empty, true);
        Assert.Contains("Twelve words", text.Content + text.Thinking + end.Content + end.Thinking);
    }

    /// <summary>A direct answer's prompt ends with the header: the first token is its first text.</summary>
    [Fact]
    public void APromptThatWroteTheHeaderLeavesTextToOpenWith()
    {
        foreach (string architecture in new[] { "muse-glimmer", "muse-glimmer-1.5", "muse-spark" })
        {
            ChatProtocol protocol = ChatProtocolRegistry.For(architecture)!;
            Assert.False(protocol.ReplyOpensUnseen(enableThinking: false, protocol.DirectAnswerGenerationSuffix));
        }
    }

    /// <summary>The chat pipeline tells the scheduler, by the model, by what the prompt wrote and by whether the request reasons.</summary>
    [Theory]
    [InlineData("probe", "a question", false, false)]
    [InlineData("muse-glimmer", "a question<|start|>assistant", true, true)]
    [InlineData("muse-glimmer", "a question<|start|>assistant to=user<|message|>", false, false)]
    [InlineData("gemma4", "a question", true, true)]
    [InlineData("gemma4", "a question", false, false)]
    public async Task ThePipelineTellsTheScheduler(string architecture, string prompt, bool thinking, bool unseen)
    {
        string path = Path.Combine(Path.GetTempPath(), $"ts-opening-{Guid.NewGuid():N}.gguf");
        BackendFailureWarmupTests.WriteProbeGguf(path);
        try
        {
            using var lifecycle = new ModelLifecycleService(NullLogger.Instance, (file, backend, tp, draft) => new LetterModel(file, architecture));
            lifecycle.LoadModel(path, null, "cpu");
            using var host = new InferenceEngineHost(lifecycle, NullLogger.Instance)
            {
                SchedulerConfigOverride = new SchedulerConfig
                {
                    BlockSize = 2, NumBlocks = 128, MaxNumRunningSequences = 2, MaxNumBatchedTokens = 64, MaxPrefillChunkSize = 64, SoloPrefillChunkSize = 64,
                    EnablePrefixCaching = false, Speculation = SpeculationOptions.Disabled,
                },
            };
            var told = new List<bool>();
            host.TryGetEngine().ScheduledForTests = step => told.AddRange(step.ScheduledWork.Select(work => work.Sequence.AnswerOpensUnseen));
            var pipeline = new ChatGenerationPipeline(lifecycle, host, new KVCachePromptRenderer(new Fixed(prompt)), new InferenceTelemetry(NullLogger.Instance), NullLogger.Instance);
            using var session = new ChatSession();
            await foreach (var _ in pipeline.ChatStreamWithMetricsAsync(session, new List<ChatMessage> { new() { Role = "user", Content = "a question" } }, 4,
                CancellationToken.None, SamplingConfig.Greedy, enableThinking: thinking)) { }
            Assert.NotEmpty(told);
            Assert.All(told, said => Assert.Equal(unseen, said));
        }
        finally { File.Delete(path); }
    }

    private sealed class Fixed(string prompt) : IPromptRenderer
    {
        public string Render(string template, List<ChatMessage> messages, bool addGenerationPrompt = true, string architecture = null, List<ToolFunction> tools = null,
            bool enableThinking = false) => prompt;
    }

    /// <summary>Answers "xxxx".</summary>
    private sealed class LetterModel : ModelBase
    {
        public LetterModel(string path, string architecture) : base(path, BackendType.Cpu)
        {
            Config = new ModelConfig { Architecture = architecture, VocabSize = 128, NumLayers = 1 };
            Tokenizer = new Letters();
        }

        public override bool SupportsKVStateSnapshot => true;
        public override bool SupportsCrossSequenceKvReuse => false;
        public override string KVStateFingerprint => "letters";
        public override long ComputeKVBlockByteSize(int tokenCount) => 4L * tokenCount;
        public override bool TryExtractKVBlock(int start, int count, Span<byte> destination) => true;
        public override bool TryInjectKVBlock(int start, int count, ReadOnlySpan<byte> source) => true;
        protected override float[] ForwardCore(int[] tokens) => Enumerable.Range(0, 128).Select(id => id == 'x' ? 10f : 0f).ToArray();
        protected override void ResetKVCacheCore() { }
    }

    private sealed class Letters : ITokenizer
    {
        public string[] Vocab => Enumerable.Range(0, 128).Select(i => ((char)i).ToString()).ToArray();
        public int VocabSize => 128;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { 1 };
        public bool IsEos(int id) => id == 1;
        public int LookupToken(string token) => -1;
        public List<int> Encode(string text, bool addSpecial = true) => text.Select(c => (int)c).ToList();
        public string Decode(List<int> tokens) => new(tokens.Select(id => (char)id).ToArray());
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.Add((byte)token);
    }
}
