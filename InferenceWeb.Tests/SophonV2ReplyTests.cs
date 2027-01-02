// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Concurrent;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.Extensions.Logging;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Sophon;
using TensorSharp.Models.Media;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;
using TensorSharp.Server;
using TensorSharp.Server.Realtime;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// A live conversation with Sophon-Realtime v2 on the engine, at toy sizes: a reply that is thought about while it is spoken, the question
/// about the user's turn within the same conversation, and what of all that is read only once.
/// </summary>
public sealed partial class SophonV2ReplyTests(SophonV2SyntheticCompanion files, ITestOutputHelper output) : IClassFixture<SophonV2SyntheticCompanion>, IDisposable
{
    private readonly string _clips = Directory.CreateTempSubdirectory("ts-sophon-v2-reply-").FullName;
    private readonly Log _log = new();

    public void Dispose()
    {
        foreach (string line in _log.Lines.Where(line => line.StartsWith("speech.", StringComparison.Ordinal))) output.WriteLine(line);
        Directory.Delete(_clips, recursive: true);
    }

    private const int MostSaid = 60;

    /// <summary>The toy's thoughts would never end by themselves, nor would its replies. Whether it finds something to think about is chance: of what it answers so much is enough.
    /// </summary>
    /// <param name="waits">Every clause states something: none is said before the thought is whole, however long that takes here. (Else a reply of so few words may be over before.)</param>
    private sealed class Thinker(string path, BackendType backend, Func<string, string> heard, double enough, bool waits) : Qwen35RuntimeModel(path, backend), ISpokenThoughtModel
    {
        SpokenThoughtPolicy ISpokenThoughtModel.SpokenThought => Sophon.Ear == null ? null : SophonThoughts.Policy with
        {
            MostThought = 40, ConclusionTokens = 6, ClauseTokens = 24, MostClauses = 4, MostCharacters = MostSaid, HoldSeconds = waits ? 120 : 0.5, EndSeconds = 0.5,
            Heard = heard ?? SophonThoughts.Policy.Heard,
            Judgement = SophonThoughts.Policy.Judgement with { Least = enough },
            Conclusion = waits ? _ => 0 : SophonThoughts.Policy.Conclusion,
        };

        /// <summary>How often somebody was about to encode something.</summary>
        public int Encodes;

        public override object MediaPreparationLock
        {
            get { Interlocked.Increment(ref Encodes); return base.MediaPreparationLock; }
        }
    }

    /// <summary>What the host notes about each request, by its kind: "speaks", "thinks", "turn", "reads ahead", ...</summary>
    private sealed partial class Log : ILogger<ModelService>
    {
        private readonly ConcurrentQueue<string> _lines = new();
        private int _cleared;

        public IEnumerable<string> Lines => _lines;

        public IDisposable BeginScope<TState>(TState state) where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        void ILogger.Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception exception, Func<TState, Exception, string> formatter)
            => _lines.Enqueue(formatter(state, exception));

        /// <summary>The prompts of the requests of a kind so far, and how much of each was not read again.</summary>
        public (int Prompt, int Reused)[] Requests(string kind) => _lines.Skip(_cleared).Select(line => Request().Match(line)).Where(match => match.Success && match.Groups[1].Value == kind)
            .Select(match => (int.Parse(match.Groups[2].Value), int.Parse(match.Groups[3].Value))).ToArray();

        public void Clear() => _cleared = _lines.Count;

        [GeneratedRegex(@"^speech\.(?:request )?(.+?) promptTokens=(\d+) reusedTokens=(\d+)")]
        private static partial Regex Request();
    }

    private const double Always = 0, Never = 2;

    private (ModelService Service, HostedRealtimeModel Model) Host(BackendType backend = BackendType.Cpu, Func<string, string> heard = null, double thinks = Always, bool waits = false)
    {
        var service = new ModelService(_log, (path, _, _, _) => new Thinker(path, backend, heard, thinks, waits));
        service.LoadModel(files.Thinker, files.Ear, "cpu");
        Assert.True(service.HasSpeechOutput, service.SpeechOutputModel?.SpeechOutputUnavailableReason);
        return (service, new HostedRealtimeModel(service, EmbeddingEndpointTests.Options(embeddings: false), _log));
    }

    private ChatMessage Spoken(double seconds, int seed)
    {
        string path = Path.Combine(_clips, $"{seed}-{seconds}.wav");
        if (!File.Exists(path)) WavWriter.Write(path, new[] { SophonSyntheticCompanion.Clip(seconds, seed) }, 16000);
        return new ChatMessage { Role = "user", Content = "", AudioPaths = new List<string> { path } };
    }

    private static async Task<(string Words, int Samples, ChatStreamUpdate End)> Hear(HostedRealtimeModel model, RealtimeReplyRequest request)
    {
        using var patience = new CancellationTokenSource(TimeSpan.FromMinutes(3));
        var words = new StringBuilder();
        int samples = 0;
        ChatStreamUpdate? end = null;
        await foreach (ChatStreamUpdate update in model.ReplyAsync(request, patience.Token))
        {
            Assert.Null(end);
            words.Append(update.Piece);
            samples += update.Audio?.Length ?? 0;
            if (update.Done) end = update;
        }
        Assert.NotNull(end);
        return (words.ToString(), samples, end.Value);
    }

    [Fact]
    public async Task AReplyIsThoughtAboutWhileItIsSpoken()
    {
        (ModelService service, HostedRealtimeModel model) = Host(waits: true);
        using (service)
        await using (model)
        {
            Assert.True(model.ReadsAhead);
            Assert.True(model.TurnPolicy.AsksWithReply);
            Assert.False(model.HearsItsReplies);
            Assert.Equal(new[] { "chelsie" }, model.Voices);
            var history = new List<ChatMessage>();

            // Before the user says anything the two system messages are read.
            await model.ReadAheadAsync(new RealtimeReplyRequest { History = history, Speaks = true }, CancellationToken.None);
            (int Prompt, int Reused)[] ahead = _log.Requests("reads ahead");
            Assert.Equal(2, ahead.Length);
            Assert.All(_log.Lines.Where(line => line.StartsWith("speech.request reads ahead", StringComparison.Ordinal)), line => Assert.Contains(" tokens=0 ", line));
            _log.Clear();

            history.Add(Spoken(11.2, 1));
            var request = new RealtimeReplyRequest { History = history, Speaks = true };
            Task<SpokenTurnState> judging = model.JudgeTurnAsync(history[^1].AudioPaths[0], null, null, request, CancellationToken.None);
            (string words, int samples, ChatStreamUpdate end) = await Hear(model, request);
            SpokenTurnState state = await judging;
            Assert.Equal(1, state.Finished + state.Unfinished, 4);
            Assert.InRange(state.Finished, 0.0001f, 0.9999f);
            Assert.NotEqual("", words.Trim());
            Assert.True(samples > 0 && samples % SophonCodecDecoder.SamplesPerFrame == 0);
            Assert.Equal(40, end.ReasoningTokens);

            // Those were there, and the user's speech was read once for the clauses and the question together.
            int opening = 1 + "user\n".Length, rows = 70, system = ahead.Min(read => read.Prompt) - 1 - opening;
            (int Prompt, int Reused)[] heard = _log.Requests("speaks").Concat(_log.Requests("speaks on")).Concat(_log.Requests("turn")).Append(Assert.Single(_log.Requests("judges"))).ToArray();
            Assert.True(heard.Length > 2);
            Assert.All(heard.Concat(_log.Requests("thinks")), read => Assert.True(read.Reused >= system, $"{read} of {system}"));
            Assert.Equal(heard.Length - 1, heard.Count(read => read.Reused >= system + opening + rows));
            _log.Clear();

            // The next turn follows the conversation that was read when the reply was over.
            history.Add(new ChatMessage { Role = "assistant", Content = words });
            await model.ReadAheadAsync(new RealtimeReplyRequest { History = history, Speaks = true }, CancellationToken.None);
            (int Prompt, int Reused)[] conversation = _log.Requests("reads ahead");
            Assert.All(conversation, read => Assert.True(read.Reused >= system + opening + rows, $"{read} of {system}"));
            _log.Clear();
            history.Add(Spoken(0.8, 2));
            await Hear(model, new RealtimeReplyRequest { History = history, Speaks = true });
            foreach (string kind in new[] { "speaks", "speaks on", "thinks" })
                Assert.All(_log.Requests(kind), read => Assert.Contains(conversation, earlier => read.Reused >= earlier.Prompt - 1 && read.Prompt > earlier.Prompt));
        }
    }

    /// <summary>Whether there is anything to think about the model says itself, once its reply has begun. If there is not, there is no thought, and the rest of the reply is written
    /// in one go.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task WhatIsOnlyToldIsNotThoughtAbout(bool speaks)
    {
        (ModelService service, HostedRealtimeModel model) = Host(thinks: Never);
        using (service)
        await using (model)
        {
            var history = new List<ChatMessage> { Spoken(1.6, 9) };
            var request = new RealtimeReplyRequest { History = history, Speaks = speaks, MaxTokens = MostSaid };
            await model.ReadAheadAsync(new RealtimeReplyRequest { History = [], Speaks = speaks }, CancellationToken.None);
            (string words, int samples, ChatStreamUpdate end) = await Hear(model, request);
            Assert.NotEqual("", words.Trim());
            Assert.Equal((speaks, 0), (samples > 0, end.ReasoningTokens));
            Assert.Empty(_log.Requests("thinks"));
            // (The user's speech is read once.)
            (int Prompt, int Reused)[] replied = _log.Requests("speaks").Concat(_log.Requests("speaks on")).ToArray();
            int asked = Assert.Single(_log.Requests("judges")).Reused;
            Assert.All(replied, read => Assert.InRange(asked, Math.Max(read.Reused, read.Prompt - 60), read.Prompt));
            Assert.InRange(_log.Requests("speaks").Length + _log.Requests("speaks on").Length, 1, 3);
            if (speaks) Assert.Contains(_log.Lines, line => line.Contains(" workedOut=0.", StringComparison.Ordinal) && line.Contains(" thoughtTokens=0 ", StringComparison.Ordinal));
        }
    }

    /// <summary>The thought reads what the user has said beside the sound of it. Each turn is written down once, for the client too, and stays so.</summary>
    [Fact]
    public async Task AThoughtReadsWhatTheUserHasSaid()
    {
        var read = new ConcurrentQueue<string>();
        (ModelService service, HostedRealtimeModel model) = Host(heard: words =>
        {
            read.Enqueue(words);
            return "(said)";
        }, waits: true);
        using (service)
        await using (model)
        {
            async Task<string> Transcript(ChatMessage turn)
            {
                var words = new StringBuilder();
                await foreach (string piece in model.TranscribeAsync(turn.AudioPaths[0], new RealtimeTranscription("en"), CancellationToken.None)) words.Append(piece);
                return words.ToString().Trim();
            }
            var (history, said) = (new List<ChatMessage>(), new List<string>());
            int before = 0;
            for (int turn = 0; turn < 3; turn++)
            {
                _log.Clear();
                history.Add(Spoken(1.6, 20 + turn));
                // (Whichever wants the words first.)
                Task<string> transcript = turn == 1 ? Transcript(history[^1]) : null;
                (string words, _, _) = await Hear(model, new RealtimeReplyRequest { History = history, Speaks = true });
                said.Add(await (transcript ?? Transcript(history[^1])));
                history.Add(new ChatMessage { Role = "assistant", Content = words });
                int prompt = Assert.Single(_log.Requests("thinks")).Prompt;
                await model.ReadAheadAsync(new RealtimeReplyRequest { History = history, Speaks = true }, CancellationToken.None);
                Assert.Single(_log.Requests("heard"));
                Assert.NotEqual("", said[^1]);
                Assert.Equal(said.Concat(said).Order(StringComparer.Ordinal), read.Order(StringComparer.Ordinal));
                read.Clear();
                // What was read ahead of a turn stays as it was.
                Assert.All(_log.Requests("thinks"), request => Assert.True(request.Reused >= before, $"{request}, {before} read ahead"));
                before = _log.Requests("reads ahead").Max(request => request.Prompt) - 1;
                Assert.True(before > prompt);
            }
        }
    }

    /// <summary>A picture the user shows is there for the thought and for every clause of the reply, and it is read once: by what is read ahead of
    /// the question about it, and not again for the turns that follow.</summary>
    [Fact]
    public async Task AReplyIsAboutAPictureToo()
    {
        const int Side = 256, Rows = (Side / 32) * (Side / 32);
        ChatMessage Shown(int seed)
        {
            string path = Path.Combine(_clips, $"{seed}.png");
            byte[] picture = Enumerable.Range(0, 3 * Side * Side).Select(i => (byte)(i / 3 % Side * seed + i / 3 / Side * (i % 3))).ToArray();
            File.WriteAllBytes(path, MediaCodecs.Image.EncodePng(picture, Side, Side, 3));
            return new ChatMessage { Role = "user", Content = "", ImagePaths = new List<string> { path } };
        }
        (ModelService service, HostedRealtimeModel model) = Host();
        using (service)
        await using (model)
        {
            Assert.True(model.Sees);
            await model.ReadAheadAsync(new RealtimeReplyRequest { History = new List<ChatMessage>(), Speaks = true }, CancellationToken.None);
            var said = new List<string>();
            foreach (int seed in new[] { 1, 5 })
            {
                var history = new List<ChatMessage> { Shown(seed) };
                await model.ReadAheadAsync(new RealtimeReplyRequest { History = history, Speaks = true }, CancellationToken.None);
                (int Prompt, int Reused)[] ahead = _log.Requests("reads ahead").TakeLast(2).ToArray();
                Assert.All(ahead, read => Assert.InRange(read.Prompt - read.Reused, Rows, Rows + 40));
                int least = ahead.Min(read => read.Prompt) - 1;
                for (int turn = 0; turn < 2; turn++)
                {
                    _log.Clear();
                    ChatMessage spoken = Spoken(1.6, 10 + turn);
                    if (!RealtimeSession.JoinShown(history, spoken)) history.Add(spoken);
                    var request = new RealtimeReplyRequest { History = history, Speaks = true };
                    await model.JudgeTurnAsync(spoken.AudioPaths[0], null, null, request, CancellationToken.None);
                    (string words, int samples, _) = await Hear(model, request);
                    Assert.True(samples > 0);
                    foreach (string kind in new[] { "turn", "thinks", "speaks", "speaks on" })
                        Assert.All(_log.Requests(kind), read => Assert.True(read.Reused >= least, $"{kind}: {read}, {least} read ahead"));
                    history.Add(new ChatMessage { Role = "assistant", Content = words });
                    said.Add(words);
                }
            }
            // (The toy's words depend on what it was shown.)
            Assert.NotEqual(said[0], said[2]);
        }
    }

    /// <summary>How long a reply may be that is read, its client says: only a listener has enough at some time.</summary>
    [Fact]
    public async Task ATextReplyIsAsLongAsItsClientAllows()
    {
        (ModelService service, HostedRealtimeModel model) = Host();
        using (service)
        await using (model)
        {
            (_, int samples, ChatStreamUpdate end) = await Hear(model, new RealtimeReplyRequest { History = [Spoken(1.6, 8)], MaxTokens = 2 * MostSaid });
            Assert.Equal((2 * MostSaid, 0, "max_tokens"), (end.EvalTokens, samples, end.FinishReason));
        }
    }

    /// <summary>A reply that may call functions is written from a conversation that begins with them, the question about the user's turn stands in
    /// one that does not, and it may want to think: all of that is read before the turn comes, the first one's functions too.</summary>
    [Fact]
    public async Task AConversationWithFunctionsIsReadAhead()
    {
        (ModelService service, HostedRealtimeModel model) = Host();
        using (service)
        await using (model)
        {
            var functions = new List<ToolFunction> { new() { Name = "set_light", Description = "Turn the light in a room on or off." } };
            var history = new List<ChatMessage>();
            var request = new RealtimeReplyRequest { History = history, Tools = functions, Speaks = true, MaxTokens = 16 };
            for (int turn = 0; turn < 2; turn++)
            {
                _log.Clear();
                await model.ReadAheadAsync(request, CancellationToken.None);
                (int Prompt, int Reused)[] ahead = _log.Requests("reads ahead");
                Assert.Equal(3, ahead.Select(read => read.Prompt).Distinct().Count());
                Assert.All(ahead, read => Assert.True(turn == 0 || read.Reused > 0, $"{read}"));

                history.Add(Spoken(1.6, 6 + turn));
                await model.JudgeTurnAsync(history[^1].AudioPaths[0], null, null, request, CancellationToken.None);
                int asked = Assert.Single(_log.Requests("turn")).Reused;
                (string words, _, ChatStreamUpdate end) = await Hear(model, request);
                // (The third is the thought's, which the toy never asks for.)
                Assert.True(end.KvCacheReusedTokens > asked + 100, $"{end.KvCacheReusedTokens} and {asked} tokens");
                Assert.All(new[] { asked, end.KvCacheReusedTokens }, reused => Assert.Contains(ahead, read => read.Prompt - 1 == reused));
                // The user went on speaking: a reply to all of it starts from the same place.
                history[^1] = Spoken(2.4, 6 + turn);
                (words, _, ChatStreamUpdate again) = await Hear(model, request);
                Assert.Equal(end.KvCacheReusedTokens, again.KvCacheReusedTokens);
                history.Add(new ChatMessage { Role = "assistant", Content = words });
            }
        }
    }

    /// <summary>What is read for the turns to come stands behind what the user waits for now, and before the requests of others.</summary>
    [Fact]
    public async Task WhatIsReadAheadGivesWayToAReply()
    {
        (ModelService service, HostedRealtimeModel model) = Host();
        using (service)
        await using (model)
        {
            var ranks = new ConcurrentDictionary<string, int>();
            service.EngineHost.TryGetEngine().ScheduledForTests = step =>
            {
                foreach (ScheduledSequenceWork work in step.ScheduledWork) ranks[Regex.Replace(work.Sequence.RequestId, "-[0-9a-f]+$", "")] = work.Sequence.Priority;
            };
            var request = new RealtimeReplyRequest { History = [Spoken(1.6, 9)], Speaks = true };
            await model.ReadAheadAsync(request, CancellationToken.None);
            await model.JudgeTurnAsync(request.History[0].AudioPaths[0], null, null, request, CancellationToken.None);
            await model.LanguageOfTurnAsync(request.History[0].AudioPaths[0], CancellationToken.None);
            await Hear(model, request);
            Assert.True(ranks.Remove("reads-ahead", out int ahead));
            Assert.True(ahead > 0);
            // So does what is written down while the user still speaks.
            var words = new List<int>();
            foreach (bool ends in new[] { false, true })
            {
                Assert.True(model.WritesAlong);
                await foreach (string _ in model.WriteAlong(Spoken(1.6, ends ? 10 : 11).AudioPaths[0], null, new RealtimeTranscription(), null, ends).ReadAsync(CancellationToken.None)) { }
                Assert.True(ranks.Remove("heard", out int rank));
                words.Add(rank);
            }
            Assert.Equal(ahead, words[0]);
            Assert.True(words[1] > ahead);
            Assert.Superset(new HashSet<string> { "turn", "language", "speaks", "thinks" }, ranks.Keys.ToHashSet());
            Assert.All(ranks, rank => Assert.True(rank.Value > ahead, rank.ToString()));
        }
    }

    private static readonly string CallRules = string.Concat(Enumerable.Range(1, 60).Select(rule => $"{rule}. Say it in a sentence.\n"));

    /// <summary>A call whose instructions say when it began, those for its thought too.</summary>
    private static RealtimeReplyRequest CallAt(string time) => new()
    {
        History = [new ChatMessage { Role = "system", Content = CallRules + "The call began at " + time }],
        ReasoningInstructions = "The call began at " + time,
        Tools = [new ToolFunction { Name = "ask_agent", Description = "Have the agent of the chat do something for the user.", Parameters = [] }],
        Speaks = true,
    };

    /// <summary>How much each call found of what it begins with, for the request that speaks, the one that calls functions and the one that thinks: their
    /// prompts are as long in every call.</summary>
    private (int Prompt, int[] Reused)[] CallsRead()
        => _log.Requests("reads ahead").GroupBy(read => read.Prompt).Select(line => (line.Key, line.Select(read => read.Reused).ToArray())).ToArray();

    /// <summary>The instructions of calls end in when each began. All after the second start from where the first two parted, or all after what was
    /// read before them as one of two.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task WhatTheInstructionsOfCallsHaveInCommonIsReadOnce(bool isPrepared)
    {
        (ModelService service, HostedRealtimeModel first) = Host();
        using (service)
        await using (first)
        {
            bool another = isPrepared;
            foreach (string time in Enumerable.Range(9, 9).Select(hour => $"{hour:00}:10"))
            {
                await using var call = new HostedRealtimeModel(service, EmbeddingEndpointTests.Options(embeddings: false), _log);
                await call.ReadAheadAsync(CallAt(time), another ? CallAt("08:00") : null, CancellationToken.None);
                another = false;
            }
            (int Prompt, int[] Reused)[] lines = CallsRead();
            Assert.Equal(3, lines.Length);
            Assert.All(lines, line =>
            {
                Assert.Equal(9, line.Reused.Length);
                Assert.InRange(line.Reused[0], 0, line.Prompt / 2);
                Assert.All(line.Reused.Skip(isPrepared ? 1 : 2), reused => Assert.InRange(reused, line.Prompt - 100, line.Prompt - 1));
            });
        }
    }

    /// <summary>What calls begin with has its files from when they were prepared: the first one after a restart reads only what is its own. The files are
    /// not in the way of the chats'.</summary>
    [Fact]
    public async Task WhatTheInstructionsOfCallsHaveInCommonOutlivesTheHost()
    {
        string kept = Path.Combine(_clips, "prefixes");
        foreach (bool restarted in new[] { false, true })
        {
            _log.Clear();
            var store = new PrefixCheckpointFileStore(kept);
            (ModelService service, HostedRealtimeModel model) = Host();
            using (service)
            await using (model)
            {
                service.EngineHost.PrefixCheckpointStore = store;
                await model.ReadAheadAsync(CallAt(restarted ? "23:50" : "09:10"), restarted ? null : CallAt("08:00"), CancellationToken.None);
                service.EngineHost.TryGetEngine().FlushPrefixCheckpointSaves();
            }
            Assert.Equal(PrefixCheckpointFileStore.MaxFilesPerModel + PrefixCheckpointFileStore.LiveFilesPerModel, store.MaxFiles);
            Assert.Equal(3, Directory.GetFiles(kept, "*.ckpt").Length);
            (int Prompt, int[] Reused)[] lines = CallsRead();
            Assert.Equal(3, lines.Length);
            Assert.All(lines, line => Assert.InRange(Assert.Single(line.Reused), restarted ? line.Prompt - 100 : 0, restarted ? line.Prompt - 1 : line.Prompt / 2));
        }
    }

    /// <summary>An app that has left the screen may not use the GPU, not for the encoder either, and goes on when it is back.</summary>
    [Fact]
    public async Task NothingIsEncodedWhileTheDeviceIsAway()
    {
        (ModelService service, HostedRealtimeModel model) = Host();
        using (service)
        await using (model)
        {
            var (thinker, gate) = ((Thinker)service.Model, new ComputeGate());
            Assert.NotNull(service.EngineHost.TryGetEngine());
            service.EngineHost.ComputeGate = gate;
            var request = new RealtimeReplyRequest { History = [Spoken(3.2, 1)], Speaks = true };
            gate.Close();
            int before = thinker.Encodes;
            Task judging = model.JudgeTurnAsync(request.History[0].AudioPaths[0], null, null, request, CancellationToken.None), hearing = Hear(model, request),
                reading = model.ReadAheadAsync(request, CancellationToken.None);
            await Task.Delay(300);
            Assert.Equal(before, thinker.Encodes);
            gate.Open();
            await Task.WhenAll(judging, hearing, reading).WaitAsync(TimeSpan.FromMinutes(2));
            Assert.InRange(thinker.Encodes, before + 3, int.MaxValue);
        }
    }

    [Fact]
    public async Task WhatAClosedSessionLeftIsGivenUp()
    {
        (ModelService service, HostedRealtimeModel first) = Host();
        using (service)
        {
            await using var second = new HostedRealtimeModel(service, EmbeddingEndpointTests.Options(embeddings: false), _log);
            var history = new List<ChatMessage>();
            foreach (HostedRealtimeModel model in new[] { first, second })
            {
                history = [Spoken(3.2, model == first ? 3 : 4)];
                (string words, _, _) = await Hear(model, new RealtimeReplyRequest { History = history, Speaks = true });
                history.Add(new ChatMessage { Role = "assistant", Content = words });
                await model.ReadAheadAsync(new RealtimeReplyRequest { History = history, Speaks = true }, CancellationToken.None);
            }
            InferenceEngine engine = service.EngineHost.TryGetEngine();
            await engine.WhenStepSettledAsync();
            PrefixTree tree = engine.RadixCache.Tree;
            int[] Left() => tree.PayloadKeys.Select(key => tree.TryGetNodeByKey(key, out RadixNode node) ? node.ScopeIx : 0).Where(scope => scope != 0)
                .GroupBy(scope => scope).Select(states => states.Count()).ToArray();
            // (The requests that speak and those that think have a scope each.)
            Assert.Equal(4, Left().Length);

            await first.DisposeAsync();
            await engine.WhenStepSettledAsync();
            Assert.Equal(2, Left().Length);

            // The other one goes on from where it was, and what they share is there for the next.
            (int Prompt, int Reused)[] conversation = _log.Requests("reads ahead").TakeLast(2).ToArray();
            _log.Clear();
            history.Add(Spoken(0.8, 5));
            await Hear(second, new RealtimeReplyRequest { History = history, Speaks = true });
            Assert.All(_log.Requests("speaks").Concat(_log.Requests("thinks")), read => Assert.Contains(conversation, earlier => read.Reused >= earlier.Prompt - 1));
            _log.Clear();
            await using var third = new HostedRealtimeModel(service, EmbeddingEndpointTests.Options(embeddings: false), _log);
            await third.ReadAheadAsync(new RealtimeReplyRequest { History = new List<ChatMessage>(), Speaks = true }, CancellationToken.None);
            Assert.All(_log.Requests("reads ahead"), read => Assert.Equal(read.Prompt - 1 - (1 + "user\n".Length), read.Reused));
        }
    }
}
