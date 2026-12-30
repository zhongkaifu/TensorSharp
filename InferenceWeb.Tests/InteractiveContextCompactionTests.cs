// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.AgentHost.Skills;
using TensorSharp;
using TensorSharp.Cli;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Models.Audio;
using TensorSharp.Server;

namespace InferenceWeb.Tests;

/// <summary>
/// The CLI's interactive chat with a conversation that outgrows the window. Before
/// <c>--context-compaction</c> reached the CLI, every such turn failed with a context-length
/// error until <c>/reset</c>; now it is summarized (or trimmed), as the server does.
/// </summary>
public sealed class InteractiveContextCompactionTests : IDisposable
{
    // A window of 4,096 with replies of 300 tokens: about 330 tokens an exchange, so the
    // conversation outgrows the 3,584-token prompt budget (512 reserved for the reply) at
    // its eleventh turn, and a summary request still fits the window directly.
    private const int Window = 4096;
    private const int ReplyLength = 300;
    private const int MaxTokens = 512;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"ts-cli-compact-{Guid.NewGuid():N}.gguf");

    public InteractiveContextCompactionTests() => BackendFailureWarmupTests.WriteProbeGguf(_path);
    public void Dispose() => File.Delete(_path);

    private static string Turn(int n) => $"Turn {n}: remember the code word WORD{n} ?";

    private static string[] Turns(int count) => Enumerable.Range(1, count).Select(Turn).ToArray();

    [Fact]
    public void Summarize_KeepsTheConversationGoingWithASummaryOfItsOldestTurns()
    {
        using var model = new ReplyModel(_path);
        var renders = new List<List<ChatMessage>>();
        List<int> before = Run(Session(model, renders, ContextCompactionMode.Summarize), model, Turns(14));

        // Every turn got its reply, and at least one turn also had a summary written.
        Assert.Equal(14, before.Count);
        Assert.True(model.Replies > 14, $"replies {model.Replies}: no summary was generated");
        // A summary request is the conversation with the compaction prompt as the last user turn.
        Assert.Contains(renders, r => r[^1].Content == ContextCompactionText.CompactionPrompt);
        // The last turn's prompt carries the summary in place of the oldest turns, the user's
        // earlier words inside it, and the newest turns verbatim.
        List<ChatMessage> last = TurnPrompt(renders, 14);
        string summaryTurn = last.First(m => m.Role == "user").Content;
        Assert.StartsWith(ContextCompactionText.SummaryPrefix, summaryTurn);
        Assert.Contains(Turn(1), summaryTurn);
        Assert.DoesNotContain(last, m => m.Content == Turn(1));
        Assert.Contains(last, m => m.Content == Turn(13));
        Assert.True(Tokens(last) <= Window - MaxTokens, $"the last prompt is {Tokens(last)} tokens");
    }

    [Fact]
    public void Summarize_ReusesTheSummaryOnTheNextTurnRatherThanWritingItAgain()
    {
        using var model = new ReplyModel(_path);
        var renders = new List<List<ChatMessage>>();
        List<int> before = Run(Session(model, renders, ContextCompactionMode.Summarize), model, Turns(14));
        before.Add(model.Replies);

        // The first turn that generated more than its own reply wrote the summary; the turn
        // after it reuses that summary and generates only its reply.
        int first = Enumerable.Range(0, 14).First(t => before[t + 1] - before[t] > 1);
        Assert.True(first + 1 < 14, "the conversation never outgrew the window");
        Assert.Equal(1, before[first + 2] - before[first + 1]);
        string Summary(int turn) => TurnPrompt(renders, turn).First(m => m.Role == "user").Content;
        Assert.StartsWith(ContextCompactionText.SummaryPrefix, Summary(first + 1));
        Assert.Equal(Summary(first + 1), Summary(first + 2));
    }

    [Fact]
    public void Summarize_WhenTheSystemPromptLeavesNoRoom_WritesNoSummaryItWouldLoseAgain()
    {
        // A 2,900-token system prompt in the 3,584-token budget: a summary beside it would be removed
        // by the drop step at once, so writing one every turn would only cost a generation a turn.
        using var model = new ReplyModel(_path);
        var renders = new List<List<ChatMessage>>();
        var session = Session(model, renders, ContextCompactionMode.Summarize);
        session.SetInitialSystemPrompt("POLICY " + new string('p', 2_900));

        Run(session, model, Turns(8));

        Assert.Equal(8, model.Replies);
        Assert.DoesNotContain(renders, r => r[^1].Content == ContextCompactionText.CompactionPrompt);
        List<ChatMessage> last = TurnPrompt(renders, 8);
        Assert.DoesNotContain(last, m => m.Content == Turn(1));
        Assert.True(Tokens(last) <= Window - MaxTokens, $"the last prompt is {Tokens(last)} tokens");
    }

    /// <summary>A model made for spoken conversations has a prompt of its own in place of the skills, for as long as the user gives none
    /// and asks for no skill.</summary>
    [Fact]
    public void AModelMadeForSpokenConversationsHasItsOwnPromptInPlaceOfSkills()
    {
        string skills = Directory.CreateTempSubdirectory("interactive-skills-").FullName;
        try
        {
            Directory.CreateDirectory(Path.Combine(skills, "sums"));
            File.WriteAllText(Path.Combine(skills, "sums", "SKILL.md"), "---\nname: sums\ndescription: Adds.\n---\n\n# Sums\n");
            using var model = new SpokenModel(_path);
            var renders = new List<List<ChatMessage>>();
            var toolsOf = new Dictionary<string, int>();
            Run(Session(model, renders, ContextCompactionMode.Drop, new SkillRegistry(new SkillRegistryOptions { Roots = [skills] }), toolsOf), model,
                Turn(1), "/system Be brief.", Turn(2), "/system", Turn(3), "/skill sums", Turn(4), "/skill sums", Turn(5));

            string System(int turn) => Assert.Single(TurnPrompt(renders, turn), message => message.Role == "system").Content;
            foreach (int turn in new[] { 1, 3, 5 })
            {
                Assert.Equal("You are heard.", System(turn));
                Assert.Equal(0, toolsOf[Turn(turn)]);
            }
            foreach (int turn in new[] { 2, 4 })
            {
                Assert.Contains("## Agent skills", System(turn), StringComparison.Ordinal);
                Assert.True(toolsOf[Turn(turn)] > 0);
            }
            Assert.StartsWith("Be brief.\n\n", System(2), StringComparison.Ordinal);
            Assert.DoesNotContain("You are heard.", System(4), StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(skills, recursive: true);
        }
    }

    /// <summary>One that can use the skills has them, behind its name, and its whole prompt where there are none.</summary>
    [Fact]
    public void OneThatCallsToolsHasTheSkillsBehindItsName()
    {
        string skills = Directory.CreateTempSubdirectory("interactive-skills-").FullName;
        try
        {
            Directory.CreateDirectory(Path.Combine(skills, "sums"));
            File.WriteAllText(Path.Combine(skills, "sums", "SKILL.md"), "---\nname: sums\ndescription: Adds.\n---\n\n# Sums\n");
            using var model = new SpokenModel(_path) { AssistantSystemPrompt = "You are Someone." };
            var renders = new List<List<ChatMessage>>();
            var toolsOf = new Dictionary<string, int>();
            Run(Session(model, renders, ContextCompactionMode.Drop, new SkillRegistry(new SkillRegistryOptions { Roots = [skills] }), toolsOf), model,
                Turn(1), "/system Be brief.", Turn(2), "/system", "/skill sums", Turn(3));

            string System(int turn) => Assert.Single(TurnPrompt(renders, turn), message => message.Role == "system").Content;
            foreach ((int turn, string begins) in new[] { (1, "You are Someone.\n\n"), (2, "Be brief.\n\n"), (3, "You are Someone.\n\n") })
            {
                Assert.StartsWith(begins, System(turn), StringComparison.Ordinal);
                Assert.Contains("## Agent skills", System(turn), StringComparison.Ordinal);
                Assert.True(toolsOf[Turn(turn)] > 0);
            }

            renders.Clear();
            Run(Session(model, renders, ContextCompactionMode.Drop), model, Turn(1));
            Assert.Equal(new[] { "You are heard.", Turn(1) }, TurnPrompt(renders, 1).Select(message => message.Content));
        }
        finally
        {
            Directory.Delete(skills, recursive: true);
        }
    }

    /// <summary>The model hears with a projector that <c>/mmproj</c> loads, and has that prompt from the next conversation on.</summary>
    [Fact]
    public void AnEarLoadedLaterBringsThatPromptWithIt()
    {
        using var early = new SpokenModel(_path) { Deaf = true };
        var renders = new List<List<ChatMessage>>();
        Run(Session(early, renders, ContextCompactionMode.Drop), early, $"/mmproj {_path}", Turn(1));
        Assert.Equal(new[] { "You are heard.", Turn(1) }, TurnPrompt(renders, 1).Select(message => message.Content));

        using var late = new SpokenModel(_path) { Deaf = true };
        renders.Clear();
        Run(Session(late, renders, ContextCompactionMode.Drop), late, Turn(1), $"/mmproj {_path}", Turn(2), "/reset", Turn(3));
        foreach (int turn in new[] { 1, 2 }) Assert.DoesNotContain(TurnPrompt(renders, turn), message => message.Role == "system");
        Assert.Equal(new[] { "You are heard.", Turn(3) }, TurnPrompt(renders, 3).Select(message => message.Content));
    }

    [Fact]
    public void Drop_RemovesTheOldestTurnsWithoutAskingForASummary()
    {
        using var model = new ReplyModel(_path);
        var renders = new List<List<ChatMessage>>();
        Run(Session(model, renders, ContextCompactionMode.Drop), model, Turns(14));

        Assert.Equal(14, model.Replies);
        Assert.DoesNotContain(renders, r => r.Any(m => m.Content?.Contains(ContextCompactionText.CompactionPrompt) == true));
        List<ChatMessage> last = TurnPrompt(renders, 14);
        Assert.DoesNotContain(last, m => m.Content == Turn(1));
        Assert.DoesNotContain(last, m => m.Content?.StartsWith(ContextCompactionText.SummaryPrefix) == true);
        Assert.Contains(last, m => m.Content == Turn(13));
        Assert.True(Tokens(last) <= Window - MaxTokens, $"the last prompt is {Tokens(last)} tokens");
    }

    [Fact]
    public void Compact_ReplacesTheHistoryWithASummaryAndKeepsTheLatestExchange()
    {
        using var model = new ReplyModel(_path);
        var renders = new List<List<ChatMessage>>();
        Run(Session(model, renders, ContextCompactionMode.Drop), model, Turn(1), Turn(2), "/compact", "/compact", Turn(3));

        // Two turns, one summary (a second /compact has only that summary to summarize), one more turn.
        Assert.Equal(4, model.Replies);
        List<ChatMessage> third = TurnPrompt(renders, 3);
        Assert.StartsWith(ContextCompactionText.SummaryPrefix, third[0].Content);
        // The summary keeps the user's earlier words; the latest exchange stays a turn of its own.
        Assert.Contains(Turn(1), third[0].Content);
        Assert.Contains(third, m => m.Content == Turn(2));
        Assert.DoesNotContain(third, m => m.Content == Turn(1));
    }

    [Fact]
    public void Compact_WithNothingToCompact_LeavesTheConversationAlone()
    {
        using var model = new ReplyModel(_path);
        var renders = new List<List<ChatMessage>>();
        Run(Session(model, renders, ContextCompactionMode.Summarize), model, "/compact", Turn(1), "/compact", Turn(2));

        // A conversation of one exchange has no older part to summarize.
        Assert.Equal(2, model.Replies);
        Assert.Equal(Turn(1), TurnPrompt(renders, 2)[0].Content);
    }

    private static InteractiveSession Session(ReplyModel model, List<List<ChatMessage>> renders, ContextCompactionMode mode, SkillRegistry skills = null,
        Dictionary<string, int> toolsOf = null)
    {
        SamplingConfig sampling = SamplingConfig.Greedy;
        sampling.StopRepetition = false;   // the fake replies in one repeated token
        return new(model, model.FilePath, BackendType.Cpu, null, new RecordingRenderer(renders, toolsOf), sampling,
            null, enableThinking: false, maxTokens: MaxTokens, NullLogger.Instance, skillRegistry: skills)
        {
            PrefixCacheEnabled = false,
            ContextCompaction = new ContextCompactionOptions { Mode = mode },
        };
    }

    /// <summary>Runs <paramref name="lines"/> through the session, one complete turn at a time,
    /// and returns the replies the model had generated before each line that was a turn.</summary>
    private static List<int> Run(InteractiveSession session, ReplyModel model, params string[] lines)
    {
        var before = new List<int>();
        var queue = new Queue<string>(lines.Append("/exit"));
        session.RunWithInput(() =>
        {
            string line = queue.Dequeue();
            if (!line.StartsWith('/'))
                before.Add(model.Replies);
            return Task.FromResult(line);
        }, allowSteering: false);
        return before;
    }

    /// <summary>The prompt the turn that asked <see cref="Turn"/>(<paramref name="n"/>) was generated from.</summary>
    private static List<ChatMessage> TurnPrompt(List<List<ChatMessage>> renders, int n)
    {
        lock (renders)
            return renders.Last(r => r.Count > 0 && r[^1].Content == Turn(n));
    }

    private static int Tokens(List<ChatMessage> messages) => RecordingRenderer.Text(messages).Length;

    /// <summary>The conversation's text after a fixed header; every render is recorded, and by its last message how many tools it had.</summary>
    private sealed class RecordingRenderer(List<List<ChatMessage>> renders, Dictionary<string, int> toolsOf = null) : IPromptRenderer
    {
        public static string Text(List<ChatMessage> messages) =>
            "abcdefgh" + string.Join("\n", messages.Select(m => m.Content));

        public string Render(string template, List<ChatMessage> messages, bool addGenerationPrompt = true,
            string architecture = null, List<ToolFunction> tools = null, bool enableThinking = false)
        {
            lock (renders)
            {
                renders.Add(messages.Select(m => new ChatMessage { Role = m.Role, Content = m.Content }).ToList());
                if (toolsOf != null) toolsOf[messages[^1].Content] = tools?.Count ?? 0;
            }
            return Text(messages);
        }
    }

    /// <summary>Answers every prompt with <see cref="ReplyLength"/> o's and an end of turn, and
    /// counts the answers it finished.</summary>
    private class ReplyModel : ModelBase
    {
        private int _replies;
        private int _run;

        public ReplyModel(string path, string architecture = "probe") : base(path, BackendType.Cpu)
        {
            FilePath = path;
            Config = new ModelConfig { Architecture = architecture, VocabSize = 128, NumLayers = 1 };
            Tokenizer = new CharacterTokenizer();
            _maxContextLength = Window;
        }

        public string FilePath { get; }
        public int Replies => Volatile.Read(ref _replies);

        protected override float[] ForwardCore(int[] tokens)
        {
            // One token of 'o' is a step of the reply; anything else is a prompt.
            _run = tokens.Length == 1 && tokens[0] == 'o' ? _run + 1 : 0;
            var logits = new float[128];
            if (_run >= ReplyLength - 1)
            {
                logits[1] = 10;
                Interlocked.Increment(ref _replies);
            }
            else
            {
                logits['o'] = 10;
            }
            return logits;
        }

        protected override void ResetKVCacheCore() { }
    }

    /// <summary>One made for spoken conversations, with a prompt for them, of a family that can be given tools.</summary>
    private sealed class SpokenModel(string path) : ReplyModel(path, "qwen3"), ISpeechOutputModel, IAudioEncoderLoader
    {
        /// <summary>Its ear is not loaded.</summary>
        public bool Deaf { get; set; }
        public void LoadAudioEncoder(string mmProjPath) => Deaf = false;
        public string SpokenReplySystemPrompt(string language) => Deaf ? null : "You are heard.";
        /// <summary>What it has before skills and tools, or null: it calls none.</summary>
        public string AssistantSystemPrompt { get; init; }
        public bool HasSpeechOutput => true;
        public string SpeechOutputUnavailableReason => null;
        public IReadOnlyList<string> SpeechVoices => ["one"];
        public int SpeechSampleRate => 24000;
        public bool IsSpeechVoice(string voice) => voice == "one";
        public List<int> SpeechSynthesisPrompt(string text, string language, string voice) => [];
        public string SpeechReplyInstruction(SpeechReplyOptions options) => "";
        public int SpeechOpeningToken(SpeechReplyMode mode) => -1;
        public SpeechReplyDriver CreateSpeechDriver(IReadOnlyList<int> promptTokens, SpeechReplyOptions options) => throw new NotSupportedException();
    }

    private sealed class CharacterTokenizer : ITokenizer
    {
        public string[] Vocab => Enumerable.Range(0, 128).Select(i => ((char)i).ToString()).ToArray();
        public int VocabSize => 128;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { 1 };
        public bool IsEos(int id) => id == 1;
        public int LookupToken(string token) => token.Length == 1 ? token[0] : -1;
        public List<int> Encode(string text, bool addSpecial = true) => text.Select(c => c < 128 ? c : '?').Select(c => (int)c).ToList();
        public string Decode(List<int> tokens) => new(tokens.Select(id => (char)id).ToArray());
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.AddRange(Encoding.UTF8.GetBytes(((char)token).ToString()));
    }
}
