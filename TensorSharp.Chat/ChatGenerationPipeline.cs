// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Engine-backed implementation. Submits each chat / generate request to the
// shared <see cref="TensorSharp.Runtime.Scheduling.InferenceEngine"/>, then
// streams tokens off the returned <see cref="InferenceRequestHandle"/>. The
// engine owns all KV-state lifecycle; sessions in this layer are pure
// history-tracking containers used by the prompt renderer to reuse raw
// assistant tokens across turns.
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Globalization;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Agents;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime.Grammar;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Telemetry;

namespace TensorSharp.Server
{
    /// <summary>A single streaming update from the DiffusionGemma denoising pipeline.
    /// Previews are intermediate best-guess canvases (whole-text "replace" semantics); the final
    /// update carries the trimmed answer; the done update carries metrics.</summary>
    /// <param name="Text">The CONTENT channel of the canvas: the denoised text after
    /// the family's output parser has removed channel markers and the thought block.</param>
    /// <param name="Thinking">The thought block of the canvas, only when the request
    /// asked for reasoning; otherwise null.</param>
    internal readonly record struct DiffusionStreamUpdate(
        string Text, bool IsPreview, bool Done, int Step, int TotalSteps,
        int PromptTokens, int EvalTokens, long TotalNs, string? Thinking = null);

    /// <summary>A single streaming update from the autoregressive chat / generate pipeline.
    /// Ordinary updates carry only <see cref="Piece"/> (the text decoded since the last
    /// update); the one terminal update (<see cref="Done"/> = <c>true</c>) carries the token
    /// counts, the timings, and the reason generation stopped.</summary>
    /// <remarks>
    /// This was an 8-tuple until <see cref="FinishReason"/> needed a home. A named type earns
    /// its keep here because most consumers want two or three members out of nine, and a row of
    /// positional <c>_</c> discards had stopped documenting which ones.
    /// </remarks>
    /// <param name="Piece">Text decoded since the previous update; empty on the terminal update.</param>
    /// <param name="Done">True for the single terminal update that carries the metrics below.</param>
    /// <param name="PromptTokens">Prompt tokens evaluated. Terminal update only.</param>
    /// <param name="EvalTokens">Tokens generated. Terminal update only.</param>
    /// <param name="KvCacheReusedTokens">Prompt tokens served from the prefix cache. Terminal update only.</param>
    /// <param name="TotalNs">Wall-clock nanoseconds for the whole request. Terminal update only.</param>
    /// <param name="PromptNs">Nanoseconds spent in prompt forwards, excluding rendering, media encoding and scheduler waiting. Terminal update only.</param>
    /// <param name="EvalNs">Nanoseconds spent in decode forwards, including speculative draft/verify/replay. Shared batch time is apportioned per sequence. Terminal update only.</param>
    /// <param name="FinishReason">Why generation stopped — <c>max_tokens</c>, <c>stop_sequence</c>,
    /// <c>cancelled</c>, or whatever the engine reported (<c>eos</c>, <c>aborted</c>, <c>error</c>).
    /// Null on non-terminal updates. This is the pipeline's own vocabulary, NOT any protocol's:
    /// adapters must translate it through
    /// <see cref="TensorSharp.Server.ProtocolAdapters.FinishReasonMapper"/> rather than putting it
    /// on the wire raw.</param>
    public readonly record struct ChatStreamUpdate(
        string Piece,
        bool Done,
        int PromptTokens,
        int EvalTokens,
        int KvCacheReusedTokens,
        long TotalNs,
        long PromptNs,
        long EvalNs,
        string FinishReason)
    {
        /// <summary>An ordinary (non-terminal) update carrying just newly decoded text.</summary>
        public static ChatStreamUpdate Text(string piece) => new(piece, false, 0, 0, 0, 0, 0, 0, null);

        /// <summary>
        /// Speech of a spoken reply (<see cref="ChatTurnContext.Speech"/>) decoded since the last update: mono float PCM at
        /// <see cref="AudioSampleRate"/>, in order with the text pieces (an interleaved reply's text is the speech's
        /// transcript). Null on every other update; an adapter that predates it sees an empty text update.
        /// </summary>
        public float[] Audio { get; init; }

        /// <summary>The rate of <see cref="Audio"/> (and of a spoken reply's terminal update), or 0.</summary>
        public int AudioSampleRate { get; init; }

        /// <summary>A spoken reply's speech frames (the codes of each, in order), on its TERMINAL update only: what stores
        /// the reply's audio for a later turn.</summary>
        public IReadOnlyList<int[]> SpeechFrames { get; init; }

        /// <summary>A spoken reply as a later turn splices it back (terminal update of a reply that spoke, else null).</summary>
        public SpokenTurnRecord SpokenTurn { get; init; }

        /// <summary>These are all its words, unless it turns out that it has only announced what it was to say: what waited for more of them waits no longer. An update without any, which the terminal one follows.</summary>
        internal bool EndsWords { get; init; }

        /// <summary>A piece of a spoken reply's speech.</summary>
        public static ChatStreamUpdate AudioChunk(float[] samples, int sampleRate) =>
            new(string.Empty, false, 0, 0, 0, 0, 0, 0, null) { Audio = samples, AudioSampleRate = sampleRate };

        /// <summary>
        /// True on a terminal update whose own stream has ALREADY told the user, in the
        /// answer, that generation was stopped for repeating itself.
        ///
        /// <para>
        /// The skills loop says it with the repeated text quoted, which is the better
        /// sentence; an adapter that adds its own plain note on top prints the same fact
        /// twice. Set by the producer that wrote the note, read by every UI that would
        /// otherwise add one.
        /// </para>
        /// </summary>
        public bool RepetitionExplained { get; init; }

        /// <summary>
        /// The token ids this round actually generated. Set on the TERMINAL update only,
        /// and null everywhere else.
        ///
        /// <para>
        /// It exists for the skills/code tool loop, which runs several generations inside
        /// one request and re-renders the transcript before each. Re-rendering an assistant
        /// round from its PARSED pieces does not reproduce the tokens that were generated:
        /// the turn header, the channel markers and the tool-call markup are re-derived by
        /// the chat template, and the render diverges from the live KV cache at exactly the
        /// point that round began. The engine rewinds only a handful of trailing tokens, so
        /// every round after the first re-prefilled the whole conversation - measured on
        /// gemma-4-12B at 0% reuse and ~7s to first token per round, against 99.9% and
        /// ~0.3s on the one round where the render happened to line up.
        /// </para>
        /// <para>
        /// <c>SkillAgentLoop</c> - the CLI's copy of the same loop - has always recorded
        /// this; the server's copy had no way to, because the terminal update did not carry
        /// it. Two copies of one algorithm is exactly the shape that lets one of them
        /// quietly lose a property the other has.
        /// </para>
        /// </summary>
        public IReadOnlyList<int> RawOutputTokens { get; init; }

        /// <summary>The generation's timings as the engine served it (llama.cpp's and Magnitude's <c>timings</c>).
        /// Terminal update of one engine generation only; null elsewhere (a loop of several generations, a cancelled
        /// one).</summary>
        public GenerationTimings Timings { get; init; }

        /// <summary>How many of the generated tokens were reasoning (<see cref="ReasoningTokenCount"/>), for OpenAI's
        /// <c>reasoning_tokens</c>. Terminal update only; a loop of several generations reports the sum.</summary>
        public int ReasoningTokens { get; init; }

        /// <summary>The caller's stop string that ended the turn, when <see cref="FinishReason"/> is
        /// <c>stop_sequence</c> because one matched (Anthropic's <c>stop_sequence</c>). Terminal update only; null
        /// otherwise, and when the turn ended at a family's own tool-call turn end.</summary>
        public string StopSequence { get; init; }

        /// <summary>
        /// Exact whitespace at the end of the prompt that preceded
        /// <see cref="RawOutputTokens"/>. The skills loop and tracked session history
        /// retain it so later renders can reproduce each raw-token boundary exactly.
        /// Empty is a valid, known boundary; null means the boundary is unknown (a client-provided turn).
        /// </summary>
        public string? RawPromptTrailingWhitespace { get; init; }

        /// <summary>
        /// What the generation prompt ended with when <see cref="RawOutputTokens"/> were
        /// produced (see <see cref="ChatMessage.RawGenerationSuffix"/>). The skills
        /// loops rebuild each tool round from this update, so without it a round's
        /// framing would be replayed as whatever the NEXT request's mode is.
        /// An open Gemma thought channel, and the reasoning block of a template whose
        /// thinking-off replies may reason anyway
        /// (<see cref="ChatProtocol.ThinkingOffReplyMayReason"/>), are also sent in an
        /// empty non-terminal update before generation, so streaming parsers know their
        /// initial state.
        /// </summary>
        public string? RawGenerationSuffix { get; init; }

        /// <summary>
        /// Reasoning text decoded since the last update, already separated from
        /// <see cref="Piece"/>. Only meaningful when <see cref="IsParsed"/> is true.
        /// </summary>
        public string ThinkingPiece { get; init; }

        /// <summary>
        /// Answer text that earlier updates carried in <see cref="Piece"/> and that proved
        /// to be reasoning (<see cref="ParsedOutput.RetractedContent"/>): the consumer removes
        /// it from the end of the answer before it applies this update, whose
        /// <see cref="ThinkingPiece"/> already holds it. Only a producer told that its
        /// consumer can take text back sets it (<c>SkillRequestPlan.ClientRetractsAnswerText</c>).
        /// </summary>
        public string RetractedPiece { get; init; }

        /// <summary>
        /// Tool calls the CALLER must service, already extracted. Only meaningful when
        /// <see cref="IsParsed"/> is true. Skill tools never appear here — those are
        /// answered in process and never reach a client.
        /// </summary>
        public IReadOnlyList<ToolCall> ParsedToolCalls { get; init; }

        /// <summary>
        /// True when this update has ALREADY been through an output parser, so
        /// <see cref="Piece"/> holds content only, <see cref="ThinkingPiece"/> holds
        /// reasoning, and <see cref="ParsedToolCalls"/> holds whatever the caller must
        /// service. An adapter that sees this must NOT run its own parser over the
        /// update.
        ///
        /// <para>
        /// Only the Agent Skills path sets it. That path has to parse anyway — it is
        /// looking for <c>skills_read</c> calls to answer itself — and once it has, the
        /// tool markup must not be forwarded, because the adapter's own parser would
        /// turn it back into a tool call the client cannot service. Handing over the
        /// already-separated pieces is what lets a skills request stream token by token
        /// instead of buffering the whole answer to check it afterwards.
        /// </para>
        /// </summary>
        public bool IsParsed { get; init; }

        /// <summary>One already-parsed delta: content, reasoning, or caller tool calls.</summary>
        public static ChatStreamUpdate Parsed(
            string content, string thinking, IReadOnlyList<ToolCall> toolCalls) =>
            Parsed(content, thinking, toolCalls, retracted: null);

        /// <summary>One already-parsed delta that also takes back earlier content (see
        /// <see cref="RetractedPiece"/>). A separate overload, not an optional parameter, so
        /// code built against the three-argument form keeps binding to it.</summary>
        public static ChatStreamUpdate Parsed(
            string content, string thinking, IReadOnlyList<ToolCall> toolCalls, string retracted) =>
            new(content ?? string.Empty, false, 0, 0, 0, 0, 0, 0, null)
            {
                ThinkingPiece = thinking,
                ParsedToolCalls = toolCalls,
                IsParsed = true,
                RetractedPiece = string.IsNullOrEmpty(retracted) ? null : retracted,
            };

        /// <summary>
        /// Which stage of an in-process tool call this update reports: <c>writing</c>
        /// while the model is generating the call, <c>running</c> while the host
        /// executes it, <c>finished</c> when execution returned. Null on every other
        /// update. Carried so a UI can show live progress through the two long silent
        /// stretches — a shell call can be a whole heredoc, and executing it can take
        /// minutes — where previously nothing streamed at all.
        /// </summary>
        public string ToolProgressPhase { get; init; }

        /// <summary>The tool being written or run, when known ("shell").</summary>
        public string ToolProgressName { get; init; }

        /// <summary>New tool-call body text (the <c>writing</c> phase), or null.</summary>
        public string ToolProgressPiece { get; init; }

        /// <summary>Seconds the execution has been running (the <c>running</c> and
        /// <c>finished</c> phases).</summary>
        public double ToolProgressSeconds { get; init; }

        /// <summary>
        /// One human-readable line saying WHAT is being run — a shell call's command
        /// ("pip install pandas", its first line, cut at 60 characters), a skills_run
        /// script and its arguments ("scripts/extract.py 2400"), a skills_read file
        /// ("pdf/SKILL.md"), an apply_patch envelope's size ("812 chars") — so the user
        /// watching the progress knows more
        /// than the tool's name. Null when there is nothing beyond the name to say.
        /// </summary>
        public string ToolProgressDetail { get; init; }

        /// <summary>A tool-progress event. Piece stays empty and IsParsed is set, so an
        /// adapter that predates the field treats it as a no-op update.</summary>
        public static ChatStreamUpdate ToolProgress(
            string phase, string name, string piece = null, double seconds = 0, string detail = null) =>
            new(string.Empty, false, 0, 0, 0, 0, 0, 0, null)
            {
                IsParsed = true,
                ToolProgressPhase = phase,
                ToolProgressName = name,
                ToolProgressPiece = piece,
                ToolProgressSeconds = seconds,
                ToolProgressDetail = detail,
            };
    }

    /// <summary>
    /// State one client turn carries across the generations it runs: the skills/code
    /// tool loop calls the pipeline once per round, and every round must run in the cache
    /// scope the first one resolved (on a shared session that scope is proved from the
    /// history, and round two's history ends in the loop's own rounds).
    /// </summary>
    internal sealed class ChatTurnContext
    {
        /// <summary>Optional host budget for brief retrieval planning. Does not reduce answer tokens
        /// or override an explicitly configured TS_THINKING_BUDGET.</summary>
        public int? ThinkingTokenLimit { get; set; }

        /// <summary>The engine cache scope (<see cref="SequenceState.CacheScope"/>), set by
        /// the first generation of the turn.</summary>
        public string CacheScope { get; set; }

        /// <summary>Governing prompts that this request's agent tree can render.
        /// Only exact matches within the current public prefix become checkpoint
        /// boundaries; this never grants another agent access to private history.</summary>
        public IReadOnlyList<MultiAgentPromptProfile> PublicPrefixCandidates { get; set; }

        /// <summary>The shared prefix (length and hash) the turn last logged, so a tool loop
        /// logs it once and again only if a round's differs.</summary>
        public string LoggedSharedPrefix { get; set; }

        /// <summary>Each upload's path to the name the code tools stage it under, when the
        /// request offers them (<c>WebUiChatService.StagedNamesBySource</c>); null otherwise.
        /// An earlier picture that no longer fits the window is named in its note by this name
        /// -- the one the message's own "(Attached as file ...)" note gives -- not by the
        /// user's display name, which two photos can share.</summary>
        public IReadOnlyDictionary<string, string> StagedAttachmentNames { get; set; }

        /// <summary>The reply speaks (a model with speech output, <see cref="TensorSharp.Models.Audio.ISpeechOutputModel"/>): its
        /// mode, voice and speech sampling. Null for a text reply.</summary>
        public TensorSharp.Models.Audio.SpeechReplyOptions Speech { get; set; }

        /// <summary>Words the reply has said already, from which it goes on (a live conversation's, cut short by a sound that
        /// turned out to be none of a turn's): they follow the prompt, and the reply is what comes after them. Null for a reply
        /// from its beginning.</summary>
        public string ReplyPrefix { get; set; }

        /// <summary>It does not end before something has come after them: a word, or a call.</summary>
        public bool MustGoOn { get; set; }

        /// <summary>A request of a live conversation: a reply is begun before it is sure that the user has said it all, and stops where they
        /// speak over it. That one is dropped is no trouble to log as such.</summary>
        public bool IsLive { get; set; }

        /// <summary>Somebody waits for this many first tokens (<see cref="SequenceState.UrgentTokens"/>).</summary>
        public int UrgentTokens { get; set; }

        /// <summary>Or for the next one, whenever this says so (<see cref="SequenceState.IsWaitedFor"/>).</summary>
        public Func<bool> IsWaitedFor { get; set; }

        /// <summary>The LoRA adapter the request resolved (<c>ModelService.TryResolveLora</c>),
        /// or null for the base model. Every generation of the turn, including skill-loop
        /// rounds and sub-agents, runs with it; it never affects another request.</summary>
        public TextLoraAdapter Adapter { get; set; }

        /// <summary>The <c>gen_ai.operation.name</c> of the turn's generation spans and metrics:
        /// <see cref="TelemetryAttributes.OperationChat"/> unless the caller is not a chat
        /// (Ollama's <c>/api/generate</c> is a <see cref="TelemetryAttributes.OperationTextCompletion"/>).
        /// Telemetry only; it changes nothing about how the turn is generated.</summary>
        public string? OperationName { get; set; } = TelemetryAttributes.OperationChat;

        /// <summary>This generation writes a context summary (ChatGenerationPipeline.ContextSummary.cs):
        /// it is never itself compacted by summary.</summary>
        public bool IsContextCompaction { get; set; }
    }

    internal sealed partial class ChatGenerationPipeline : IDisposable
    {
        private readonly ModelLifecycleService _lifecycle;
        private readonly InferenceEngineHost _engineHost;
        private readonly KVCachePromptRenderer _kvCacheRenderer;
        private readonly InferenceTelemetry _telemetry;
        private readonly ILogger _logger;

        // DiffusionGemma's continuous-batching scheduler (the diffusion analog of the AR InferenceEngine).
        // Created lazily and rebound when the loaded model changes; disposed on model swap / shutdown.
        private readonly object _diffSchedLock = new();
        private DiffusionBatchScheduler _diffScheduler;
        private DiffusionGemmaModel _diffSchedModel;
        // Max canvases denoised together. Each extra concurrent request adds ~one canvas's worth of
        // activation memory, so on a memory-tight box (e.g. 24 GB running a 16.8 GB model) 2 is the safe
        // default; raise via DIFFUSION_MAX_BATCH when there's GPU headroom for more aggregate throughput.
        private static readonly int DiffusionMaxBatch =
            int.TryParse(Environment.GetEnvironmentVariable("DIFFUSION_MAX_BATCH"), out int mb) && mb > 0 ? mb : 2;

        public ChatGenerationPipeline(
            ModelLifecycleService lifecycle,
            InferenceEngineHost engineHost,
            KVCachePromptRenderer kvCacheRenderer,
            InferenceTelemetry telemetry,
            ILogger logger)
        {
            _lifecycle = lifecycle ?? throw new ArgumentNullException(nameof(lifecycle));
            _engineHost = engineHost ?? throw new ArgumentNullException(nameof(engineHost));
            _kvCacheRenderer = kvCacheRenderer ?? throw new ArgumentNullException(nameof(kvCacheRenderer));
            _telemetry = telemetry ?? throw new ArgumentNullException(nameof(telemetry));
            _logger = logger ?? Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance;
            ToolPictures = new ToolPictures(_logger);
        }

        /// <summary>The pictures that tools returned in this host's chats.</summary>
        internal ToolPictures ToolPictures { get; }

        public async IAsyncEnumerable<string> ChatStreamAsync(
            ChatSession session,
            List<ChatMessage> history,
            int maxTokens,
            [EnumeratorCancellation] CancellationToken cancellationToken,
            SamplingConfig samplingConfig = null,
            List<ToolFunction> tools = null,
            bool enableThinking = false)
        {
            await foreach (var update in
                ChatStreamWithMetricsAsync(session, history, maxTokens, cancellationToken, samplingConfig, tools, enableThinking))
            {
                if ((_lifecycle.Model?.Tokenizer).UnmarkedReply(update.Piece) is { Length: > 0 } piece)
                    yield return piece;
            }
        }

        public async IAsyncEnumerable<ChatStreamUpdate>
            ChatStreamWithMetricsAsync(
                ChatSession session,
                List<ChatMessage> history,
                int maxTokens,
                [EnumeratorCancellation] CancellationToken cancellationToken,
                SamplingConfig samplingConfig = null,
                List<ToolFunction> tools = null,
                bool enableThinking = false,
                ChatTurnContext turnContext = null)
        {
            // One chat span and one set of request metrics per generation, and every exit has
            // to report its outcome exactly once. An iterator cannot put a catch around a
            // yield, so the generation runs in ChatStreamCoreAsync and this thin wrapper drives
            // it: whatever the body throws (a refusal before submission, an engine error out of
            // the token loop, a stopped turn) leaves through the MoveNextAsync below, and a
            // consumer that stops reading ends up in the finally. The body records usage and
            // the engine's phases in its own finally, which runs before either.
            using GenAiRequestTelemetry requestTelemetry = StartGenerationTelemetry(
                turnContext?.OperationName, maxTokens, samplingConfig);
            IAsyncEnumerator<ChatStreamUpdate> updates = ChatStreamCoreAsync(
                session, history, maxTokens, cancellationToken, samplingConfig, tools, enableThinking,
                turnContext, requestTelemetry).GetAsyncEnumerator();
            bool terminal = false;
            bool threw = false;
            try
            {
                while (true)
                {
                    try
                    {
                        if (!await updates.MoveNextAsync().ConfigureAwait(false))
                            break;
                    }
                    catch (Exception ex)
                    {
                        threw = true;
                        RecordGenerationFailure(requestTelemetry, ex);
                        throw;
                    }
                    ChatStreamUpdate update = updates.Current;
                    terminal |= update.Done;
                    yield return update;
                }
            }
            finally
            {
                // Over before its terminal update and without an error: the consumer stopped
                // reading (a client that went away, a caller that had what it needed).
                if (!terminal && !threw)
                    requestTelemetry.MarkCancelled();
                await updates.DisposeAsync().ConfigureAwait(false);
            }
        }

        private async IAsyncEnumerable<ChatStreamUpdate>
            ChatStreamCoreAsync(
                ChatSession session,
                List<ChatMessage> history,
                int maxTokens,
                [EnumeratorCancellation] CancellationToken cancellationToken,
                SamplingConfig samplingConfig,
                List<ToolFunction> tools,
                bool enableThinking,
                ChatTurnContext turnContext,
                GenAiRequestTelemetry requestTelemetry)
        {
            session ??= new ChatSession("__svc_intrinsic__", sharedAcrossConversations: true);
            TagConversation(requestTelemetry, session);
            // Which load this request runs on, read BEFORE the model: an unload advances it
            // first, so a request that still sees the old model never files its tokens as
            // the next model's (see ConversationTranscriptStore.Augment).
            long loadEpoch = _lifecycle.LoadEpoch;
            var model = _lifecycle.Model
                ?? throw new InvalidOperationException("No model is loaded.");

            // Validate the original history before compaction or media preparation
            // can remove an attachment and accidentally turn it into text-only input.
            string audioError = UnsupportedAudioInputError(model.Config.Architecture, history,
                AudioInputSupport.IsAudioEncoderLoaded(model));
            if (audioError != null)
                throw new InvalidOperationException(audioError);

            // A spoken reply: the model must speak now, and its system prompt says how (voice, mode).
            TensorSharp.Models.Audio.SpeechReplyOptions speech = turnContext?.Speech;
            var speaker = speech != null ? model as TensorSharp.Models.Audio.ISpeechOutputModel : null;
            if (speech != null)
            {
                if (speaker is not { HasSpeechOutput: true })
                    throw new NotSupportedException(speaker?.SpeechOutputUnavailableReason
                        ?? $"The loaded model ({model.Config.Architecture}) has no speech output.");
                history = WithSpeechInstruction(history, speaker.SpeechReplyInstruction(speech));
            }

            // DiffusionGemma does not use the autoregressive continuous-batching engine; it generates a
            // whole block via iterative denoising. Drive it here and surface only the final answer to the
            // append-only protocols (OpenAI/Ollama/non-streaming). The Web UI uses DiffusionChatStreamAsync
            // directly for a live denoising preview.
            if (model is DiffusionGemmaModel)
            {
                // Denoising runs outside the engine, where no adapter is ever selected: a
                // LoRA request would silently get the base model's answer.
                if (turnContext?.Adapter != null)
                    throw new NotSupportedException(
                        "The loaded model generates by block diffusion, which does not apply LoRA adapters.");
                // The core, not the public DiffusionChatStreamAsync: this generation already has
                // its span, and the denoising reports into it.
                await foreach (var u in DiffusionChatStreamCoreAsync(session, history, maxTokens, cancellationToken, enableThinking,
                    samplingConfig, requestTelemetry).ConfigureAwait(false))
                {
                    if (u.Done)
                    {
                        // Denoising has no token budget to exhaust: the sampler runs its
                        // planned blocks and stops, so the only two outcomes are a natural
                        // finish and a client abort.
                        yield return new ChatStreamUpdate("", true, u.PromptTokens, u.EvalTokens, 0,
                            u.TotalNs, 0, u.TotalNs,
                            cancellationToken.IsCancellationRequested ? "cancelled" : "stop");
                    }
                    else if (!u.IsPreview && (u.Text.Length > 0 || !string.IsNullOrEmpty(u.Thinking)))
                    {
                        // The denoised text has already been through the family's output
                        // parser (channel markers and the thought block are gone), so it
                        // is handed over pre-separated; an adapter must not parse it again.
                        yield return ChatStreamUpdate.Parsed(u.Text, u.Thinking, null);
                    }
                }
                yield break;
            }

            // Total latency includes preparation and scheduler waiting. Prompt and
            // decode compute times come from the worker's actual forward phases;
            // timing channel reads would charge all prefill to decode and include
            // client backpressure in the reported token generation speed.
            var totalSw = Stopwatch.StartNew();
            // The time to first token (GenerationTimings) is counted from here, on the clock the engine stamps tokens with.
            DateTime requestStartUtc = DateTime.UtcNow;
            var engine = _engineHost.TryGetEngine();
            if (engine == null)
            {
                // No engine is built on a model being unloaded (InferenceEngineHost).
                if (model.IsRetiring)
                    throw new ModelUnloadedException();
                throw new InvalidOperationException(
                    "Continuous-batching engine is unavailable for this model. "
                    + (TensorSharp.Runtime.Scheduling.EngineServability.RefusalReason(model) ?? "The engine host is disposed."));
            }
            // Until this request is submitted, an idle engine holds the step that would start the requests already submitted
            // (at most a few milliseconds), so requests sent together prefill together (InferenceEngine.BeginPreparation).
            using var preparing = new PreparationHold(engine, turnContext?.IsLive == true);
            var enginePoolStats = engine.PoolStats;
            long engineCapacityLong = (long)enginePoolStats.totalBlocks * enginePoolStats.blockSize;
            int engineContextLimit = (int)Math.Min(int.MaxValue, engineCapacityLong);
            int contextLimit = model.MaxContextLength;
            if (engineContextLimit > 0 && (contextLimit <= 0 || engineContextLimit < contextLimit))
                contextLimit = engineContextLimit;

            // prompt.render runs from here (after the engine lookup, which can build the
            // engine) to the SequenceState constructor, which stamps SubmittedAt: history
            // preparation, the template render, tokenizing, compaction and the media encode.
            // It is built afterwards from the two times (RecordPromptRender), so an untraced
            // request pays one clock read and no span has to be closed on each of the throws
            // in between.
            DateTime renderStartUtc = DateTime.UtcNow;
            // The media encode inside it, for its prompt.media child; null for a text-only prompt.
            MediaPreparationRecord mediaPreparation = null;

            string arch = model.Config.Architecture;
            // A prompt fact carried on the sampling config (see SamplingConfig.ReasoningEffort).
            string reasoningEffort = samplingConfig?.ReasoningEffort;
            var preparedHistory = ChatHistoryPreparer.PrepareHistoryForInference(history, arch, _logger);
            TranscriptAugmentation augmentation;
            lock (session.HistoryLock)
                augmentation = session.Transcripts.Augment(preparedHistory, loadEpoch);
            List<ChatMessage> renderHistory = ToolPictures.Hold(augmentation.History, ToolPictures.MostIn(contextLimit));
            // Which conversation's cached state this request may continue past the
            // public prefix: the session's own (Web UI chat), or the one the history
            // just proved it continues (stateless APIs), or a fresh one.
            turnContext ??= new ChatTurnContext();
            turnContext.CacheScope ??= session.ResolveCacheScope(augmentation.InheritedScope);
            string cacheScope = turnContext.CacheScope;
            bool preserveAttachedDocuments = HasTextFileAttachments(renderHistory);

            using var chatScope = _telemetry.BeginInferenceScope(
                session, _lifecycle.LoadedModelName, _lifecycle.LoadedBackend, "chat.stream");
            _telemetry.LogChatStarted(arch, maxTokens, enableThinking, tools, preparedHistory, samplingConfig);

            // Pre-allocate the request id so the multimodal injector can
            // bucket per-request prepared embeddings. Without this, two
            // concurrent multimodal requests would share the same injector
            // state, and either get their image embeddings consumed by the
            // wrong sequence's Forward() call or vanish entirely (because
            // the engine's per-sequence Forward path never queues from a
            // shared bucket).
            string requestId = $"chat-{Guid.NewGuid():N}";
            requestTelemetry.SetTag(TelemetryAttributes.SequenceId, requestId);
            bool injectorBucketCreated = false;
            // What the finally below reports for this generation. Every exit runs through it
            // (completion, a stopped turn, an engine error out of the token loop, a consumer
            // that stopped reading), so usage and the engine phases are recorded once, for
            // however far the request got.
            SequenceState seq = null;
            TensorSharp.Models.Audio.SpeechReplyDriver speechDriver = null;
            string speechPromptSuffix = null;
            int speechOpening = -1;
            bool submitted = false;
            InferenceCompletion completion = null;
            List<int> generatedTokens = null;
            string finishReason = null;
            int promptTokenCount = 0;
            int kvCacheReusedTokens = 0;
            bool wasCancelled = false;
            // When the engine's channel and completion were read: finishReason is final. Unset
            // when the engine failed or the consumer stopped reading first. The end of decode
            // the finally reports is the completion's FinishedAt; this is only its fallback.
            DateTime? generationEndUtc = null;
            // The reply's reasoning tokens (ReasoningTokenCount), once its turn is parsed; 0 before then.
            int reasoningTokens = 0;
            try
            {

            int effectiveMaxTokens;
            List<int> explicitBreakpoints = null;
            IReadOnlyList<PromptMediaSpan> mediaSpans = null;
            string generationPromptTrailingWhitespace;
            List<int> inputTokens = _kvCacheRenderer.RenderToTokens(
                model.Tokenizer, model.Config.ChatTemplate, renderHistory, arch,
                addGenerationPrompt: true, out explicitBreakpoints,
                out generationPromptTrailingWhitespace,
                tools: tools, enableThinking: enableThinking, reasoningEffort: reasoningEffort);

            // A raw token suffix keeps the newest tool result, but it also cuts off
            // leading system/developer instructions. Compact complete message ranges
            // before either text or multimodal preparation so both paths preserve the
            // skill/edit contract, latest user task, and newest repair round.
            int requestedReserve = contextLimit > 1
                ? HistoryCompactionReserve(maxTokens, contextLimit)
                : 0;
            int targetPromptLimit = contextLimit > 1
                ? contextLimit - requestedReserve
                : 0;

            int CountPromptTokens(List<ChatMessage> candidate) =>
                _kvCacheRenderer.RenderToTokens(
                    model.Tokenizer, model.Config.ChatTemplate, candidate, arch,
                    addGenerationPrompt: true, tools: tools,
                    enableThinking: enableThinking, reasoningEffort: reasoningEffort).Count;

            // Codex's local compaction first: an over-budget conversation gets a handoff summary of
            // its oldest part (ChatGenerationPipeline.ContextSummary.cs). The drop compaction below
            // then only acts when a summary could not be written or the protected part alone overflows.
            if (!preserveAttachedDocuments)
            {
                int CountPlainTokens(List<ChatMessage> candidate) =>
                    _kvCacheRenderer.RenderToTokens(
                        model.Tokenizer, model.Config.ChatTemplate, candidate, arch,
                        addGenerationPrompt: true, tools: null, enableThinking: false).Count;
                List<ChatMessage> summarized = await TrySummarizeForContextAsync(
                    model, session, renderHistory, inputTokens.Count, contextLimit, maxTokens,
                    CountPromptTokens, CountPlainTokens, tools, enableThinking, samplingConfig, turnContext,
                    preparing, cancellationToken).ConfigureAwait(false);
                if (summarized != null)
                {
                    ThrowIfUnloaded(model, cancellationToken);
                    renderHistory = summarized;
                    inputTokens = _kvCacheRenderer.RenderToTokens(
                        model.Tokenizer, model.Config.ChatTemplate, renderHistory, arch,
                        addGenerationPrompt: true, out explicitBreakpoints,
                        out generationPromptTrailingWhitespace,
                        tools: tools, enableThinking: enableThinking, reasoningEffort: reasoningEffort);
                }
            }

            ContextHistoryWindow window = CompactHistoryForContextBudget(
                renderHistory,
                inputTokens.Count,
                contextLimit,
                maxTokens,
                preserveAttachedDocuments,
                CountPromptTokens);
            if (window.RemovedMessages > 0)
            {
                renderHistory = window.History;
                inputTokens = _kvCacheRenderer.RenderToTokens(
                    model.Tokenizer, model.Config.ChatTemplate, renderHistory, arch,
                    addGenerationPrompt: true, out explicitBreakpoints,
                    out generationPromptTrailingWhitespace,
                    tools: tools, enableThinking: enableThinking, reasoningEffort: reasoningEffort);
                _logger.LogWarning(LogEventIds.PromptTruncated,
                    "prompt.history_compacted from {OriginalTokens} to {KeptTokens} tokens by removing {RemovedMessages} old messages (contextLimit={ContextLimit}, protectedTokens={ProtectedTokens}, historyReserve={HistoryReserve} of a preferred {PreferredReserve} for a requested reply of {RequestedTokens}, sessionId={SessionId}); leading instructions, latest user task, and newest repair round were preserved",
                    window.OriginalPromptTokens, inputTokens.Count, window.RemovedMessages,
                    contextLimit, window.ProtectedTokens, contextLimit - window.PromptLimit, requestedReserve,
                    maxTokens, session?.Id ?? "(none)");
            }

            // Rendering can take a while on a long chat, and a switch can unload the model
            // meanwhile: stop here, the way the rest of preparation stops (see PrepareMediaPrompt).
            ThrowIfUnloaded(model, cancellationToken);

            bool hasMultimodal = RequiresMultimodalPreparation(renderHistory);
            if (hasMultimodal)
            {
                // Projectors are optional at the hosting layer so a multimodal model
                // can legitimately be loaded for text alone. An image request is not
                // legitimate in that state: sending the placeholder through ordinary
                // text inference produces a confident answer about pixels the model
                // never received. WebUiChatService rejects this before streaming;
                // this invariant protects every other caller of the shared pipeline.
                if (HasImageAttachments(renderHistory) && !model.HasVisionEncoder())
                {
                    throw new InvalidOperationException(
                        "Image input cannot be processed because the loaded model has no active vision encoder. " +
                        "Load the matching image projector and retry.");
                }

                // Multimodal prompt preparation drives the vision/audio
                // encoder, which runs many GGML ops on the backend. Take
                // the model-wide GPU compute lock so we don't race the
                // engine's worker (which is doing the same thing for
                // batched forward) - concurrent GGML on Metal/CUDA from
                // two threads aborts the process via
                // ggml_metal_synchronize. The injector keeps preparation state
                // local to each request's execution flow because another encoder
                // can enter during the cooperative yields below.
                //
                // The encoder forward is long (image 100ms–2s, audio
                // similar, video longer), so to keep concurrent in-flight
                // decode requests from freezing we COOPERATIVELY YIELD
                // the lock between encoder blocks. Each Gemma 4 vision /
                // audio encoder calls ModelBase.YieldGpuComputeLock at
                // its per-block boundary, which releases this lock, lets
                // a waiting engine-worker thread run one ExecuteStep
                // (~50–200ms of inference progress), then re-acquires.
                // The encoder pays a few percent overhead per yield in
                // exchange for in-flight decodes staying responsive.
                //
                // Other models' encoders (Qwen3.5 vision, Mistral 3
                // vision, etc.) currently DON'T yield — they still hold
                // the lock for the full encode. Adding YieldGpuComputeLock
                // calls to their per-layer/per-block loops is the same
                // ~3-line change as for Gemma 4 and recommended.
                //
                // Registered while waiting, so the engine worker lets this request
                // in at its next step boundary instead of re-taking the lock.
                //
                // A model whose encoder has a device stream of its own names a separate lock
                // (ModelBase.MediaPreparationLock): preparation then runs beside engine steps.
                await MayEncodeAsync(model, cancellationToken).ConfigureAwait(false);
                object preparationLock = model.MediaPreparationLock;
                mediaPreparation = MediaPreparationRecord.Begin(renderHistory);
                GpuLockWaiters.Enter(preparationLock);
                lock (preparationLock)
                {
                    GpuLockWaiters.Exit(preparationLock);
                    mediaPreparation.LockedUtc = DateTime.UtcNow;
                    var unexpandedTokens = inputTokens;
                    // ClearPreparedPromptState is safe when preparation fails
                    // before creating a bucket. Arm cleanup first so partial
                    // image/audio preparation cannot leak tensors on overflow
                    // or any other exception before engine submission.
                    injectorBucketCreated = true;
                    inputTokens = PrepareMediaPrompt(model, cancellationToken, renderHistory, inputTokens, requestId, cacheScope);
                    mediaPreparation.Preparations++;

                    // Media placeholders expand only after the encoder runs. If that
                    // expansion consumed the reply reserve, earlier images and recordings
                    // give way first -- each replaced by a note in its own message, so the
                    // turn's words and the answer about it stay -- and only then complete
                    // old turns (CompactMediaHistoryForContext). Every candidate is measured
                    // by preparing it, which the encoder's content-keyed cache answers for
                    // whatever media it keeps. This prevents the final token fallback from
                    // slicing off system instructions merely because an image added
                    // thousands of tokens.
                    if (!preserveAttachedDocuments && targetPromptLimit > 0
                        && inputTokens.Count > targetPromptLimit)
                    {
                        List<ChatMessage> prepared = renderHistory;
                        List<int> preparedUnexpanded = unexpandedTokens;
                        List<int> preparedExpanded = inputTokens;
                        List<int> preparedBreakpoints = explicitBreakpoints;
                        string preparedTrailingWhitespace = generationPromptTrailingWhitespace;
                        int Prepare(List<ChatMessage> candidate)
                        {
                            model.MultimodalInjector.ClearPreparedPromptState(requestId);
                            preparedUnexpanded = _kvCacheRenderer.RenderToTokens(
                                model.Tokenizer, model.Config.ChatTemplate, candidate, arch,
                                addGenerationPrompt: true, out preparedBreakpoints,
                                out preparedTrailingWhitespace,
                                tools: tools, enableThinking: enableThinking, reasoningEffort: reasoningEffort);
                            preparedExpanded = PrepareMediaPrompt(model, cancellationToken,
                                candidate, preparedUnexpanded, requestId, cacheScope);
                            mediaPreparation.Preparations++;
                            prepared = candidate;
                            return preparedExpanded.Count;
                        }

                        MediaHistoryWindow Fit(List<ChatMessage> candidate, int unexpanded, int expanded) => CompactMediaHistoryForContext(
                            candidate, unexpanded, expanded, contextLimit, maxTokens, CountPromptTokens, Prepare,
                            turnContext.StagedAttachmentNames);
                        MediaHistoryWindow mediaWindow = Fit(renderHistory, unexpandedTokens.Count, inputTokens.Count);
                        if (mediaWindow.FinalPromptTokens >= contextLimit)
                        {
                            // Not even the newest round fits: the pictures of its tools go before the turn does.
                            List<ChatMessage> described = ToolPictures.Hold(renderHistory, most: 0);
                            if (!ReferenceEquals(described, renderHistory))
                            {
                                int expanded = Prepare(described);
                                mediaWindow = Fit(described, preparedUnexpanded.Count, expanded);
                                mediaWindow = mediaWindow with
                                {
                                    OriginalPromptTokens = inputTokens.Count,
                                    ElidedMedia = mediaWindow.ElidedMedia + described.Except(renderHistory).Count(),
                                };
                            }
                        }
                        if (!ReferenceEquals(mediaWindow.History, prepared))
                            Prepare(mediaWindow.History);
                        renderHistory = prepared;
                        unexpandedTokens = preparedUnexpanded;
                        inputTokens = preparedExpanded;
                        explicitBreakpoints = preparedBreakpoints;
                        generationPromptTrailingWhitespace = preparedTrailingWhitespace;

                        if (mediaWindow.ElidedMedia > 0 || mediaWindow.RemovedMessages > 0)
                        {
                            _logger.LogWarning(LogEventIds.PromptTruncated,
                                "prompt.multimodal_history_compacted from {OriginalTokens} to {KeptTokens} tokens by replacing {ElidedMedia} earlier images, videos or recordings with a note and removing {RemovedMessages} old messages (contextLimit={ContextLimit}, protectedTokens={ProtectedTokens}, historyReserve={HistoryReserve} of a preferred {PreferredReserve} for a requested reply of {RequestedTokens}, sessionId={SessionId})",
                                mediaWindow.OriginalPromptTokens,
                                inputTokens.Count,
                                mediaWindow.ElidedMedia,
                                mediaWindow.RemovedMessages,
                                contextLimit,
                                mediaWindow.ProtectedTokens,
                                contextLimit - mediaWindow.PromptLimit,
                                requestedReserve,
                                maxTokens,
                                session?.Id ?? "(none)");
                        }
                    }

                    // ProcessPromptTokens expands each single placeholder token
                    // (<|image_pad|>, the audio equivalent) into the encoded
                    // media span. Markers in the byte-identical token prefix are
                    // still exact; later offsets cannot be mapped safely and are
                    // removed while retaining explicit-cache mode.
                    RetainCacheBreakpointsInUnchangedPrefix(
                        unexpandedTokens, inputTokens, explicitBreakpoints);
                    inputTokens = TruncatePromptToContext(
                        session, inputTokens, maxTokens, out effectiveMaxTokens, requestId,
                        preserveAllInput: true,
                        executionContextLimit: engineContextLimit,
                        explicitBreakpoints: explicitBreakpoints,
                        preservedInputKind: preserveAttachedDocuments ? "document and media input" : "media input",
                        forModel: model);

                    // Where each image/audio span landed and what it is, after any trim:
                    // the engine compares these positionally when it reuses a prefix.
                    mediaSpans = model.MultimodalInjector.GetPreparedMediaSpans(requestId);
                    mediaPreparation.Finish(mediaSpans);
                }
            }
            else
            {
                inputTokens = TruncatePromptToContext(
                    session, inputTokens, maxTokens, out effectiveMaxTokens, null,
                    preserveAllInput: preserveAttachedDocuments,
                    executionContextLimit: engineContextLimit, explicitBreakpoints: explicitBreakpoints,
                    forModel: model);
            }

            // A spoken reply opens its forced mode and is driven slot by slot (text tokens and speech frames).
            if (speaker != null)
            {
                int opening = speaker.SpeechOpeningToken(speech.Mode);
                // How a later turn splices this reply back: the prompt's own framing, then the opening token and the output.
                speechPromptSuffix = RecordedGenerationSuffix(model.Tokenizer, inputTokens, arch, enableThinking,
                    model.Config.ChatTemplate);
                speechOpening = opening;
                if (opening >= 0)
                {
                    inputTokens = new List<int>(inputTokens) { opening };
                    effectiveMaxTokens = Math.Max(1, effectiveMaxTokens - 1);
                }
                speechDriver = speaker.CreateSpeechDriver(inputTokens, speech);
            }

            // What the generation prompt itself ends with is read from the prompt without the words the reply goes on from.
            string recordedSuffix = RecordedGenerationSuffix(model.Tokenizer, inputTokens, arch, enableThinking,
                model.Config.ChatTemplate);
            bool goesOn = !string.IsNullOrEmpty(turnContext.ReplyPrefix);
            if (goesOn)
            {
                inputTokens = new List<int>(inputTokens);
                inputTokens.AddRange(model.Tokenizer.Encode(turnContext.ReplyPrefix, addSpecial: false));
                effectiveMaxTokens = ClampGenerationReserve(effectiveMaxTokens, inputTokens.Count, contextLimit);
            }

            promptTokenCount = inputTokens.Count;
            if (requestTelemetry.IsRecording && effectiveMaxTokens != maxTokens)
                requestTelemetry.SetTag(EffectiveMaxTokensAttribute, effectiveMaxTokens);
            // The history the prompt was rendered from, after compaction: what the model saw.
            if (CapturesContent(requestTelemetry))
                CaptureInputMessages(requestTelemetry, renderHistory);
            var cfg = samplingConfig ?? SamplingConfig.Default;
            // A family whose prompt opens the block with thinking off too is budgeted as if asked.
            bool budgetThinking = ReasonsWhetherAsked(arch, enableThinking, model.Config.ChatTemplate);
            // A request with no output limit (none of its own, none on the host) has no thinking budget either: its limit is
            // the context window, and a budget of three quarters of that is no budget a turn should be held to.
            bool openEnded = TensorSharp.Server.Hosting.ServerHostingOptions.IsUnbounded(maxTokens);
            int thinkingBudget = ThinkingBudgetFor(effectiveMaxTokens, budgetThinking, turnContext.ThinkingTokenLimit, openEnded);
            // A named level on a model whose prompt does not read it caps the reasoning instead
            // (ReasoningEffortControl.Budget). Only a request that asked to think: an explicit
            // think:false is given low (ReasoningEffort.ForRequest) for GPT-OSS's sake, which
            // must not cap a family that reasons whether asked. A request naming no level is
            // not looked at: it runs exactly as before the levels existed.
            if (enableThinking && budgetThinking && reasoningEffort != null)
                thinkingBudget = ReasoningEffortSupport.ApplyCap(thinkingBudget,
                    ReasoningEffortSupport.For(model).ThinkingCapFor(reasoningEffort), effectiveMaxTokens);
            // With thinking off only a family whose model opens its channel itself is
            // given a (small) cap; WithThinkingBudget ignores it for every other family.
            int channelBudget = budgetThinking ? thinkingBudget : UnrequestedThinkingBudgetFor(effectiveMaxTokens);
            cfg = WithThinkingBudget(cfg, model.Tokenizer, arch, channelBudget, out bool samplingEndsThinking,
                budgetThinking, inputTokens, recordedSuffix, tools?.Count > 0);
            cfg = WithToolCallGrammar(cfg, model.Tokenizer, arch, model.Config.ChatTemplate, tools, enableThinking, _logger);
            // A reply held to a form from its first token has no reasoning to budget, whatever block its prompt opens. Read
            // before anything is generated: a delayed grammar turns active with its trigger.
            bool startsInForm = OutputParserFactory.ConstrainsReplyStart(cfg);

            // Where the prompt every conversation on this host shares ends, so the
            // engine can checkpoint its state there once and start the next new chat
            // from a copy (see SequenceState.SharedPrefixTokens).
            int sharedPrefixTokens = ComputeSharedPrefixTokens(
                model, renderHistory, inputTokens, arch, tools, enableThinking, reasoningEffort);
            IReadOnlyList<int> publicCheckpointBoundaries = ComputePublicCheckpointBoundaries(
                model, inputTokens, sharedPrefixTokens, turnContext.PublicPrefixCandidates,
                arch, enableThinking, reasoningEffort);
            // With no agent tree to plan for: where this prefix leaves another conversation's.
            int relatedPrefixTokens = publicCheckpointBoundaries.Count > 0 ? 0
                : ComputeRelatedPrefixTokens(model, inputTokens, sharedPrefixTokens);
            LogSharedPrefix(turnContext, session, requestId, inputTokens, sharedPrefixTokens,
                relatedPrefixTokens > 0 ? [relatedPrefixTokens] : publicCheckpointBoundaries);

            seq = new SequenceState(
                requestId: requestId,
                promptTokens: inputTokens,
                maxNewTokens: effectiveMaxTokens,
                blockSize: enginePoolStats.blockSize,
                samplingConfig: cfg,
                userTag: session,
                mediaSpans: mediaSpans,
                cacheBreakpoints: explicitBreakpoints,
                sharedPrefixTokens: sharedPrefixTokens,
                cacheScope: cacheScope,
                publicCheckpointBoundaries: publicCheckpointBoundaries,
                adapter: turnContext.Adapter,
                relatedPrefixTokens: relatedPrefixTokens)
            {
                StepDriver = speechDriver ?? (ISequenceStepDriver)(turnContext.MustGoOn ? new NotOverYet(model.Tokenizer) : null),
                // Without reasoning the reply is rendered back verbatim, so the next turn
                // resumes from this request's end state rather than its prompt tail.
                PromptTailCheckpointOptional = !budgetThinking,
                // No limit of its own and none on the host: its K/V is reserved as it generates.
                OpenEndedGeneration = openEnded,
                QuestionTokens = QuestionTokensOf(model.Tokenizer, renderHistory, inputTokens),
                AnswerOpensUnseen = ChatProtocolRegistry.For(arch)?.ReplyOpensUnseen(enableThinking, recordedSuffix) == true,
                SuppressedTokens = NeverClosesAgain(model, model.Tokenizer, inputTokens),
                IsLive = turnContext.IsLive,
                // (A user who goes on speaking has their reply begun again, from what was before their words.)
                KeptPrefixTokens = turnContext.IsLive && mediaSpans is { Count: > 0 } ? mediaSpans[^1].Start : 0,
                Priority = turnContext.IsLive ? LivePriority : 0,
                UrgentTokens = turnContext.UrgentTokens,
                IsWaitedFor = turnContext.IsWaitedFor,
            };
            RecordPromptRender(requestTelemetry, renderStartUtc, seq.SubmittedAt, mediaPreparation);
            // Lets the engine link its optional per-step spans to this request. Never a parent
            // there: the engine's thread serves every request.
            seq.TelemetryContext = requestTelemetry.Context;

            bool announceSuffix = AnnouncesGenerationSuffix(arch, model.Config.ChatTemplate, recordedSuffix, cfg);
            if (announceSuffix)
                yield return ChatStreamUpdate.Text(string.Empty) with { RawGenerationSuffix = recordedSuffix };

            InferenceRequestHandle handle;
            try
            {
                handle = engine.SubmitRequest(seq, cancellationToken);
            }
            catch (ObjectDisposedException ex) when (model.IsRetiring || cancellationToken.IsCancellationRequested)
            {
                // The engine was torn down while this request was still preparing (an image
                // encode runs before submission). A switch that stopped the turn ends it the
                // way a stopped turn ends; a request nobody stopped is told what happened.
                if (cancellationToken.IsCancellationRequested)
                    throw new OperationCanceledException(ex.Message, ex, cancellationToken);
                throw new ModelUnloadedException(ex);
            }
            submitted = true;
            preparing.Dispose();
            generatedTokens = new List<int>();
            var rawBytes = new List<byte>();
            int prevValidLen = 0;
            // String stop sequences: a matched one is not sent, and text that could begin
            // one is held back until the next piece settles it (StopSequenceStream). Only
            // the rare request that configures them pays for it. The common path decodes
            // just the newly-completed bytes per token (below) instead of re-decoding the
            // whole buffer every step (O(n^2)).
            StopSequenceStream stopSequences = StopSequenceStream.For(cfg.StopSequences);
            finishReason = "max_tokens";

            // A family whose model writes the tool's result itself after its call ends the
            // turn at its first complete call (ChatProtocol.ToolCallEndsTurn).
            ToolCallTurnEnd toolCallTurnEnd = ToolCallTurnEnd.For(arch, model.Config.ChatTemplate, enableThinking, tools,
                announceSuffix ? recordedSuffix : null);

            // The thinking budget. A reasoning model can spend an ENTIRE token
            // allowance inside its thinking channel and emit no answer at all: observed
            // on the algorithmic-art skill, where 8000 tokens — 100% of them thinking —
            // produced an empty response after 888 seconds, reported to the caller as a
            // bare `truncated: true` with nothing to read. Capping thinking turns that
            // silent write-off into a fast, explained stop. Families declaring a
            // trained budget-end token close reasoning in the sampler instead,
            // leaving the remaining allowance available for an answer.
            //
            // Tag-based protocols close with </think>. Message-channel protocols
            // opt into their own parser below so visible answer/tool tokens cannot
            // accidentally consume the reasoning budget.
            int parsedThinkingBudget = budgetThinking ? thinkingBudget
                : turnContext.ThinkingTokenLimit.HasValue ? channelBudget : 0;
            ThinkingBudgetChannelCounter thinkingChannels = parsedThinkingBudget > 0 && !samplingEndsThinking
                && ChatProtocolRegistry.For(arch)?.ThinkingBudgetUsesOutputParser == true
                ? new ThinkingBudgetChannelCounter(arch, enableThinking, tools, recordedSuffix) : null;
            StringBuilder thinkingScan = thinkingBudget > 0 && !samplingEndsThinking && thinkingChannels == null && !startsInForm
                ? new StringBuilder() : null;
            bool thinkingClosed = false;
            int thinkingTokens = 0;
            bool selfStopped = false;   // this layer aborted the request (stop sequence, thinking budget)
            long timeToFirstTokenMs = 0;
            bool firstTokenSampled = false;

            // Stream tokens off the engine handle, doing UTF-8-valid piece
            // accumulation and stop-sequence detection in this layer.
            //
            // A Stop (the token cancelling while this awaits the next token) used to
            // leave this method through the exception, past the transcript update
            // below - so the stopped turn's raw tokens were never recorded, the next
            // turn re-rendered the half answer from text, and the live cache (which
            // holds every token the engine forwarded, a step or two past what was
            // streamed) no longer matched it. On a model that can rewind a few
            // tokens that mostly went unnoticed; on one that cannot (Qwen 3.5) every
            // Stop cost a full re-prefill on the following turn. The cancellation is
            // observed here instead, the engine's own token list is taken as the
            // record, and the exception is re-raised after the transcript is written.
            // Read WITHOUT the token: the handle registered it at submission, so a
            // Stop aborts the request in the engine, which completes this channel and
            // ends the loop on its own - no exception, and nothing yielded inside a
            // try/catch (which an iterator cannot do).
            OperationCanceledException stopped = null;
            await foreach (var nextToken in handle.Tokens.ReadAllAsync().ConfigureAwait(false))
            {
                if (cancellationToken.IsCancellationRequested)
                {
                    wasCancelled = true;
                    finishReason = "cancelled";
                    engine.Abort(handle);
                    break;
                }

                generatedTokens.Add(nextToken);
                // A spoken reply's frame placeholder arrives once the frame's audio is queued; its control tokens
                // (<|text_end|>, the speech switches) are schedule, not transcript.
                if (speechDriver != null)
                {
                    if (nextToken == speechDriver.FrameToken)
                    {
                        float[] samples = speechDriver.TakeAudio();
                        if (!firstTokenSampled)
                        {
                            firstTokenSampled = true;
                            timeToFirstTokenMs = (long)totalSw.Elapsed.TotalMilliseconds;
                        }
                        if (samples.Length > 0)
                            yield return ChatStreamUpdate.AudioChunk(samples, speechDriver.SampleRate);
                        continue;
                    }
                    if (speechDriver.IsControlToken(nextToken))
                        continue;
                }
                // An ignore_eos request runs past its end-of-sequence tokens (SamplingConfig.IgnoreEos):
                // they count as generated tokens, but their marker text (<|im_end|>) is not answer text,
                // as vLLM and SGLang leave it out of theirs.
                if (!(cfg.IgnoreEos && model.Tokenizer.IsEos(nextToken)))
                    model.Tokenizer.AppendReplyTokenBytes(nextToken, rawBytes, first: rawBytes.Count == 0);
                int validLen = FindValidUtf8Length(rawBytes);
                // Decode only the bytes that completed a UTF-8 boundary since the
                // last token. The prior valid prefix already ended on a character
                // boundary, so this byte slice yields exactly the new characters —
                // identical to substring-ing a full re-decode, but O(new bytes)
                // rather than O(total bytes) per token (and no whole-buffer copy).
                string piece = "";
                if (validLen > prevValidLen)
                {
                    ReadOnlySpan<byte> newBytes = CollectionsMarshal.AsSpan(rawBytes)
                        .Slice(prevValidLen, validLen - prevValidLen);
                    piece = Encoding.UTF8.GetString(newBytes);
                    prevValidLen = validLen;
                }

                if (!firstTokenSampled)
                {
                    firstTokenSampled = true;
                    timeToFirstTokenMs = (long)totalSw.Elapsed.TotalMilliseconds;
                }

                bool stopRequested = false;
                string send = piece;
                if (stopSequences != null)
                {
                    send = stopSequences.Append(piece);
                    if (stopSequences.Matched)
                    {
                        stopRequested = true;
                        finishReason = "stop_sequence";
                    }
                }

                if (toolCallTurnEnd != null && toolCallTurnEnd.Observe(piece))
                {
                    stopRequested = true;
                    finishReason = "stop_sequence";
                }

                if ((cfg.MessageThinkingBudget != null && cfg.Grammar?.IsActive != true
                        && seq.MessageThinkingBudgetExhaustedAt(generatedTokens.Count))
                    || thinkingChannels?.Observe(piece, parsedThinkingBudget) == true)
                {
                    stopRequested = true;
                    finishReason = "thinking_budget";
                }
                else if (thinkingScan != null && !thinkingClosed)
                {
                    if (piece.Length > 0)
                        thinkingScan.Append(piece);
                    thinkingTokens++;

                    // Only the tail can contain the marker, and the marker is short.
                    if (thinkingScan.Length > 64)
                        thinkingScan.Remove(0, thinkingScan.Length - 64);

                    if (thinkingScan.ToString().Contains("</think>", StringComparison.Ordinal))
                    {
                        thinkingClosed = true;
                    }
                    else if (thinkingTokens >= thinkingBudget)
                    {
                        // Stop now rather than at the full budget: the answer would be
                        // empty either way, and this way it costs a fraction of the time
                        // and says what happened.
                        stopRequested = true;
                        finishReason = "thinking_budget";
                    }
                }

                // Another of this layer's stops ends the turn here: what was held back for a
                // stop sequence can no longer become one.
                if (stopRequested && stopSequences is { Matched: false })
                    send += stopSequences.Flush();

                if (send.Length > 0)
                    yield return ChatStreamUpdate.Text(send);

                if (stopRequested)
                {
                    engine.Abort(handle);
                    selfStopped = true;
                    break;
                }
            }
            if (cancellationToken.IsCancellationRequested && finishReason != "stop_sequence" && finishReason != "thinking_budget")
            {
                wasCancelled = true;
                finishReason = "cancelled";
                stopped = new OperationCanceledException(cancellationToken);
            }

            // The engine ended the turn (end of sequence, token limit) with text held back for a
            // stop sequence that never came: it is part of the reply.
            if (stopSequences != null && !wasCancelled)
            {
                string rest = stopSequences.Flush();
                if (rest.Length > 0)
                    yield return ChatStreamUpdate.Text(rest);
            }

            // A spoken reply's last speech: what the codec held back when the reply ended (or was cut at its limit).
            if (speechDriver != null && !wasCancelled)
            {
                // The token stream ended with the request: the engine calls the driver no more.
                speechDriver.Complete();
                float[] tail = speechDriver.TakeAudio();
                if (tail.Length > 0)
                    yield return ChatStreamUpdate.AudioChunk(tail, speechDriver.SampleRate);
            }

            try
            {
                // The reply's end, which the engine can reach a step before it has finished with the request: the forward of
                // the token that ended it, which only the state a later turn adopts needs (InferenceEngine.StreamAhead).
                // That turn's request is admitted after that step.
                completion = await handle.StreamCompletion.ConfigureAwait(false);
                kvCacheReusedTokens = completion.PrefixCacheReusedTokens;
                if (!wasCancelled && finishReason == "max_tokens")
                {
                    finishReason = completion.FinishReason ?? finishReason;
                }
            }
            catch (OperationCanceledException)
            {
                wasCancelled = true;
                finishReason = "cancelled";
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Engine submission failed for session {SessionId}", session.Id);
                throw;
            }
            // The engine has finished with this request and finishReason is final. Taken here
            // rather than in the finally, which runs only once the consumer has read the
            // terminal update below.
            generationEndUtc = DateTime.UtcNow;

            if (wasCancelled || selfStopped)
            {
                // The engine may have forwarded a step or two past the last token that
                // was streamed before the abort landed. Those tokens are in the live
                // cache, so the transcript records them too; otherwise the next
                // render diverges from the cache at the end of this answer. The user
                // never saw their text and the streamed answer stays as it was.
                // This layer's own stops abort the same way: a Qwen turn cut at its
                // thinking budget recorded only what was streamed, and the next turn,
                // which cannot rewind the extra tokens, reused only the previous prompt
                // or nothing (local Qwen3.5-9B: 39 of 502 and 0 of 3052 tokens).
                IReadOnlyList<int> forwarded = seq.OutputTokens;
                for (int i = generatedTokens.Count; i < forwarded.Count; i++)
                    generatedTokens.Add(forwarded[i]);
            }

            // What the client was sent: a matched stop sequence and anything decoded after it are not.
            string assistantText = stopSequences is { Matched: true }
                ? stopSequences.SentText
                : Encoding.UTF8.GetString(rawBytes.ToArray());
            totalSw.Stop();

            EmittedAssistantTurn emittedTurn = BuildEmittedTurn(arch, assistantText, enableThinking, tools,
                // Parsers are primed with the prompt's tail exactly when this
                // pipeline announced it (above); mirror that, or the recorded content
                // would differ from what the adapters parsed.
                announceSuffix ? recordedSuffix : null,
                wasCancelled,
                replyWasCut: ProtocolAdapters.FinishReasonMapper.IsTruncated(finishReason));
            // The reasoning, the answer and its tool calls as their own parts, as the client got them apart.
            if (CapturesContent(requestTelemetry))
                CaptureOutputMessage(requestTelemetry, emittedTurn.Content, emittedTurn.Thinking, emittedTurn.ToolCalls);

            // A turn the model ended itself with reasoning and nothing else is not a
            // finished answer: Qwen3.8-27B NVFP4 ended 3 of 53 Aider turns on a stop token
            // in the middle of a reasoning loop, and an OpenAI client took the empty `stop`
            // as the reply (issue #338). Where the family's reasoning has a trained close
            // the sampler closes it instead (ThinkingTokenBudget.CloseOnStop); a turn that
            // still ends this way is reported as the reasoning overrun it is, which the
            // protocols send as `length` and the Web UI answers with its thinking-off retry.
            if (!wasCancelled && !selfStopped && finishReason == "eos" && IsAnswerlessReasoning(emittedTurn))
            {
                _logger.LogWarning(LogEventIds.ChatCompleted,
                    "chat.reasoning-without-answer sessionId={SessionId}: the model ended the turn after "
                    + "{Tokens} tokens of reasoning and no answer; reporting it as thinking_budget",
                    session?.Id ?? "(none)", generatedTokens.Count);
                finishReason = "thinking_budget";
            }

            // Read only when the reply reasoned at all: most replies pay nothing for it. A
            // reply cut short is counted as a whole API reply of it reads (ChatStreamCollector.ParseWhole).
            reasoningTokens = speechDriver != null || string.IsNullOrEmpty(emittedTurn.Thinking) ? 0
                : ReasoningTokenCount.Count(arch, model.Tokenizer, generatedTokens, enableThinking, tools,
                    announceSuffix ? recordedSuffix : null,
                    replyWasCut: ProtocolAdapters.FinishReasonMapper.IsTruncated(finishReason));

            // Record this turn for the next request of the same conversation: the raw
            // tokens the cache holds, and what the client was sent for them - the next
            // request's assistant message must match that to get the tokens back.
            RecordGeneratedTurn(session, preparedHistory, cacheScope,
                new ChatMessage
                {
                    Role = "assistant",
                    Content = assistantText,
                    // A spoken reply's output holds a placeholder for each speech frame, whose input was the frame's row,
                    // not that token's embedding: the next turn re-renders its transcript instead of splicing them. So it
                    // does a reply that went on from words, whose tokens are only its second part.
                    RawOutputTokens = speechDriver != null || goesOn ? null : generatedTokens,
                    RawPromptTrailingWhitespace = generationPromptTrailingWhitespace,
                    RawGenerationSuffix = recordedSuffix,
                },
                emittedTurn,
                loadEpoch);

            if (stopped != null)
            {
                // Exactly the exception the caller has always seen for a stopped turn,
                // now raised AFTER the transcript knows what the cache holds.
                _telemetry.LogChatFinished(
                    true, generatedTokens.Count, promptTokenCount, kvCacheReusedTokens,
                    promptTokenCount > 0 ? 100.0 * kvCacheReusedTokens / promptTokenCount : 0.0,
                    timeToFirstTokenMs, totalSw.Elapsed.TotalMilliseconds, 0, finishReason, model.Tokenizer.UnmarkedReply(assistantText),
                    reasoningTokens, seq.Reasoning?.ClosedBy, turnContext.IsLive);
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(stopped).Throw();
            }

            long promptNs = InferenceTelemetry.ToNanos(completion?.PrefillElapsedTicks ?? 0);
            long evalNs = InferenceTelemetry.ToNanos(completion?.DecodeElapsedTicks ?? 0);
            double evalSeconds = evalNs / 1_000_000_000.0;
            double tokensPerSecond = (evalSeconds > 0 && generatedTokens.Count > 0)
                ? generatedTokens.Count / evalSeconds
                : 0;
            double kvCacheReusePercent = promptTokenCount > 0
                ? 100.0 * kvCacheReusedTokens / promptTokenCount
                : 0.0;

            _telemetry.LogChatFinished(
                wasCancelled, generatedTokens.Count, promptTokenCount, kvCacheReusedTokens,
                kvCacheReusePercent, timeToFirstTokenMs, totalSw.Elapsed.TotalMilliseconds,
                tokensPerSecond, finishReason, model.Tokenizer.UnmarkedReply(assistantText), reasoningTokens, seq.Reasoning?.ClosedBy, turnContext.IsLive);

            long totalNs = InferenceTelemetry.ToNanos(totalSw.ElapsedTicks);
            yield return new ChatStreamUpdate("", true, promptTokenCount, generatedTokens.Count,
                                             kvCacheReusedTokens, totalNs, promptNs, evalNs, finishReason)
            {
                // Carried so the skills loop can splice this round back verbatim on its
                // next render instead of re-tokenizing it. See RawOutputTokens.
                RawOutputTokens = speechDriver != null || goesOn ? null : generatedTokens,
                Timings = wasCancelled ? null
                    : GenerationTimings.Of(completion, seq, requestStartUtc, promptTokenCount, kvCacheReusedTokens, generatedTokens.Count),
                ReasoningTokens = reasoningTokens,
                // Which of the caller's stop strings ended the turn (a family's own turn end at its
                // first tool call reports stop_sequence too, and names none).
                StopSequence = finishReason == "stop_sequence" ? stopSequences?.MatchedSequence : null,
                RawPromptTrailingWhitespace = generationPromptTrailingWhitespace,
                RawGenerationSuffix = recordedSuffix,
                SpeechFrames = speechDriver?.FrameCodes,
                AudioSampleRate = speechDriver?.SampleRate ?? 0,
                // A spoken reply, for a later turn to splice back with its frames' rows (ChatMessage.SpeechFrames).
                SpokenTurn = speechDriver == null || wasCancelled ? null : new SpokenTurnRecord(
                    speechOpening >= 0 ? new List<int>(generatedTokens.Count + 1) { speechOpening }.Concat(generatedTokens).ToList()
                        : new List<int>(generatedTokens),
                    speechDriver.FedFrameCodes, generationPromptTrailingWhitespace, speechPromptSuffix),
            };
            }
            finally
            {
                // The engine is done with a spoken reply's driver (its request ended): its codec stream goes back.
                speechDriver?.Dispose();
                if (injectorBucketCreated)
                {
                    // Drop the per-request prepared-embedding bucket so it
                    // doesn't leak across requests. Runs on the happy path,
                    // on cancellation, on early-stop, and on iterator
                    // abandonment (the async iterator's Dispose runs the
                    // finally block).
                    model.MultimodalInjector.ClearPreparedPromptState(requestId);
                }

                if (seq == null)
                {
                    // Preparation threw (the prompt did not fit, the model was unloaded): its
                    // span still shows how long it ran first. The error is on the chat span.
                    RecordPromptRender(requestTelemetry, renderStartUtc, DateTime.UtcNow, mediaPreparation);
                }
                else if (submitted)
                {
                    // The end of decode is when the engine finished the request, not when this
                    // thread had drained its tokens: that waits on the client reading them.
                    DateTime endUtc = completion?.FinishedAt ?? generationEndUtc ?? DateTime.UtcNow;
                    requestTelemetry.RecordEnginePhases(seq.SubmittedAt, seq.FirstScheduledAt, seq.FirstTokenAt, endUtc,
                        completion?.PrefillElapsedTicks ?? 0, completion?.DecodeElapsedTicks ?? 0, seq.PreemptionCount);
                    // An engine error or an abandoned stream has no finish reason; the one
                    // set before the token loop is only a default.
                    requestTelemetry.RecordUsage(promptTokenCount, generatedTokens?.Count ?? 0, kvCacheReusedTokens,
                        generationEndUtc.HasValue ? finishReason : null, seq.FirstTokenAt, endUtc);
                    requestTelemetry.RecordThroughput(promptTokenCount, kvCacheReusedTokens, generatedTokens?.Count ?? 0,
                        seq.FirstScheduledAt, seq.FirstTokenAt, endUtc);
                    // Reasoning the prompt left open starts with the reply's first token, which the engine
                    // stamps when it streams it, a step before it commits it.
                    ReasoningPhase reasoning = seq.Reasoning;
                    DateTime? reasoningStart = reasoning?.OpenAtStart == true && reasoning.StartedAt != null
                        ? seq.FirstTokenAt ?? reasoning.StartedAt
                        : reasoning?.StartedAt;
                    requestTelemetry.RecordReasoning(enableThinking, reasoningTokens, generatedTokens?.Count ?? 0,
                        reasoning?.ClosedBy, reasoning?.TokenLimit, reasoningStart, reasoning?.EndedAt, endUtc);
                }
                if (wasCancelled)
                    requestTelemetry.MarkCancelled();
            }
        }

        /// <summary>
        /// Speech synthesis on the engine by a model that speaks (<see cref="TensorSharp.Models.Audio.ISpeechOutputModel"/>):
        /// its TTS prompt of <paramref name="text"/> is one request driven slot by slot, which batches with every other
        /// request; the reply ends at the end of its speech (or <see cref="TensorSharp.Models.Audio.SpeechSynthesisOptions.MaxFrames"/>,
        /// default 512 frames). Updates carry each frame's PCM as it is decoded, then the codec's tail, then a terminal
        /// update (prompt tokens, frames, timings, the finish reason).
        /// </summary>
        public IAsyncEnumerable<ChatStreamUpdate> SpeechSynthesisStreamAsync(string text,
            TensorSharp.Models.Audio.SpeechSynthesisOptions options, CancellationToken cancellationToken)
            => SpeechSynthesisStreamAsync(text, options, isWaitedFor: null, cancellationToken);

        /// <param name="isWaitedFor">Of a live conversation's reply (<see cref="LivePriority"/>): whether its listener waits for the speech
        /// (<see cref="SequenceState.IsWaitedFor"/>). Else null.</param>
        private async IAsyncEnumerable<ChatStreamUpdate> SpeechSynthesisStreamAsync(string text,
            TensorSharp.Models.Audio.SpeechSynthesisOptions options, Func<bool> isWaitedFor, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(text);
            options ??= new TensorSharp.Models.Audio.SpeechSynthesisOptions();
            var model = _lifecycle.Model ?? throw new InvalidOperationException("No model is loaded.");
            if (model is not TensorSharp.Models.Audio.ISpeechOutputModel { HasSpeechOutput: true } speaker)
                throw new NotSupportedException((model as TensorSharp.Models.Audio.ISpeechOutputModel)?.SpeechOutputUnavailableReason
                    ?? $"The loaded model ({model.Config.Architecture}) has no speech output.");
            if (options.MaxFrames < 1) throw new ArgumentOutOfRangeException(nameof(options), "max_frames must be at least 1.");
            if (speaker.SpeechReplyPathFor(options.Language) == TensorSharp.Models.Audio.SpeechReplyPath.Streamed)
            {
                await foreach (ChatStreamUpdate update in SpeakTextAsync(speaker, text, options, cancellationToken).ConfigureAwait(false))
                    yield return update;
                yield break;
            }
            var engine = _engineHost.TryGetEngine();
            if (engine == null)
            {
                if (model.IsRetiring) throw new ModelUnloadedException();
                throw new InvalidOperationException("The continuous-batching engine is unavailable for this model.");
            }
            int maxFrames = options.MaxFrames ?? 512;
            var totalSw = Stopwatch.StartNew();
            List<int> prompt = speaker.SpeechSynthesisPrompt(text, options.Language, options.Voice);
            using TensorSharp.Models.Audio.SpeechReplyDriver driver = speaker.CreateSpeechDriver(prompt, new TensorSharp.Models.Audio.SpeechReplyOptions
            {
                Mode = TensorSharp.Models.Audio.SpeechReplyMode.Text,
                Voice = options.Voice,
                Language = options.Language,
                Seed = options.Seed,
                Temperature = options.Temperature,
                Synthesis = true,
            });
            // No prefix caching: a TTS prompt is a few dozen tokens, and a checkpoint of its state (a slot copy) would only
            // add to the time to the first audio.
            var seq = new SequenceState($"tts-{Guid.NewGuid():N}", prompt, maxFrames, engine.PoolStats.blockSize, SamplingConfig.Greedy,
                cacheBreakpoints: Array.Empty<int>())
            {
                StepDriver = driver,
                Priority = isWaitedFor != null ? LivePriority : 0,
                IsWaitedFor = isWaitedFor,
            };
            InferenceRequestHandle handle;
            try
            {
                handle = engine.SubmitRequest(seq, cancellationToken);
            }
            catch (ObjectDisposedException ex) when (model.IsRetiring || cancellationToken.IsCancellationRequested)
            {
                if (cancellationToken.IsCancellationRequested) throw new OperationCanceledException(ex.Message, ex, cancellationToken);
                throw new ModelUnloadedException(ex);
            }
            int frames = 0;
            bool ended = false;
            InferenceCompletion completion;
            try
            {
                await foreach (int token in handle.Tokens.ReadAllAsync().ConfigureAwait(false))
                {
                    if (cancellationToken.IsCancellationRequested) break;
                    if (token != driver.FrameToken) continue;
                    frames++;
                    float[] samples = driver.TakeAudio();
                    if (samples.Length > 0) yield return ChatStreamUpdate.AudioChunk(samples, driver.SampleRate);
                }
                cancellationToken.ThrowIfCancellationRequested();
                completion = await handle.Completion.ConfigureAwait(false);
                ended = true;
            }
            finally
            {
                // A consumer that stopped reading (a client gone) or a cancellation stops the request in the engine.
                if (!ended) engine.Abort(handle);
            }
            driver.Complete();
            float[] tail = driver.TakeAudio();
            if (tail.Length > 0) yield return ChatStreamUpdate.AudioChunk(tail, driver.SampleRate);
            totalSw.Stop();
            _logger.LogInformation(LogEventIds.ChatCompleted,
                "speech.synthesis id={RequestId} promptTokens={PromptTokens} frames={Frames} audioSeconds={Seconds:F2} " +
                "firstAudioMs={FirstAudioMs:F0} totalMs={TotalMs:F0} finish={Finish}",
                seq.RequestId, prompt.Count, driver.Frames, driver.SamplesQueued / (double)driver.SampleRate,
                driver.FirstAudioAt.HasValue ? (driver.FirstAudioAt.Value - seq.SubmittedAt).TotalMilliseconds : -1,
                totalSw.Elapsed.TotalMilliseconds, completion.FinishReason);
            yield return new ChatStreamUpdate("", true, prompt.Count, frames, completion.PrefixCacheReusedTokens,
                InferenceTelemetry.ToNanos(totalSw.ElapsedTicks), InferenceTelemetry.ToNanos(completion.PrefillElapsedTicks),
                InferenceTelemetry.ToNanos(completion.DecodeElapsedTicks), completion.FinishReason ?? "eos")
            {
                SpeechFrames = driver.FrameCodes,
                AudioSampleRate = driver.SampleRate,
            };
        }

        /// <summary>Speech synthesis by a model with a speech decoder beside it
        /// (<see cref="TensorSharp.Models.Audio.SpeechReplyPath.Streamed"/>): the whole text at once, to its end (or
        /// <see cref="TensorSharp.Models.Audio.SpeechSynthesisOptions.MaxFrames"/>). No engine request, so no prompt.</summary>
        private async IAsyncEnumerable<ChatStreamUpdate> SpeakTextAsync(TensorSharp.Models.Audio.ISpeechOutputModel speaker, string text,
            TensorSharp.Models.Audio.SpeechSynthesisOptions options, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var clock = Stopwatch.StartNew();
            double firstAudioMs = -1;
            long samples = 0;
            using TensorSharp.Models.Audio.ISpokenText speech = speaker.SpeakText(new TensorSharp.Models.Audio.SpeechReplyOptions
            {
                Voice = options.Voice, Language = options.Language, Seed = options.Seed, Temperature = options.Temperature,
                MaxFrames = options.MaxFrames, Synthesis = true,
            });
            speech.Append(text);
            speech.Complete();
            await foreach (float[] chunk in speech.Audio.ReadAllAsync(cancellationToken).ConfigureAwait(false))
            {
                if (firstAudioMs < 0) firstAudioMs = clock.Elapsed.TotalMilliseconds;
                samples += chunk.Length;
                yield return ChatStreamUpdate.AudioChunk(chunk, speech.SampleRate);
            }
            IReadOnlyList<int[]> frames = speech.Frames;
            string finish = frames.Count >= options.MaxFrames ? "max_tokens" : "eos";
            _logger.LogInformation(LogEventIds.ChatCompleted,
                "speech.synthesis frames={Frames} audioSeconds={Seconds:F2} firstAudioMs={FirstAudioMs:F0} totalMs={TotalMs:F0} finish={Finish}",
                frames.Count, samples / (double)speech.SampleRate, firstAudioMs, clock.Elapsed.TotalMilliseconds, finish);
            yield return new ChatStreamUpdate("", true, 0, frames.Count, 0, InferenceTelemetry.ToNanos(clock.ElapsedTicks), 0,
                InferenceTelemetry.ToNanos(clock.ElapsedTicks), finish)
            {
                SpeechFrames = frames,
                AudioSampleRate = speech.SampleRate,
            };
        }

        /// <summary>
        /// The history with a spoken reply's instruction (<see cref="TensorSharp.Models.Audio.ISpeechOutputModel.SpeechReplyInstruction"/>)
        /// at the end of its system message, which is added when there is none (the HF card: "append the corresponding
        /// instructions to the end of your system prompt"). The caller's list is not changed.
        /// </summary>
        internal static List<ChatMessage> WithSpeechInstruction(List<ChatMessage> history, string instruction)
        {
            if (string.IsNullOrEmpty(instruction) || history == null) return history;
            var result = new List<ChatMessage>(history);
            int system = result.FindIndex(m => m.Role == "system");
            if (system < 0)
            {
                result.Insert(0, new ChatMessage { Role = "system", Content = instruction });
                return result;
            }
            ChatMessage copy = result[system].WithRole("system");
            string content = copy.Content ?? string.Empty;
            // Cache breakpoints index the original text: the appended line comes after every one of them.
            copy.Content = content.Length == 0 ? instruction : content.EndsWith('\n') ? content + instruction : content + "\n" + instruction;
            result[system] = copy;
            return result;
        }

        // Span attributes of this file that TelemetryAttributes does not name. Spans only.
        /// <summary>The reply budget once the prompt was fitted to the context, when that is
        /// less than <c>gen_ai.request.max_tokens</c>.</summary>
        private const string EffectiveMaxTokensAttribute = "tensorsharp.request.effective_max_tokens";
        private const string DiffusionBlockAttribute = "tensorsharp.diffusion.block";
        private const string DiffusionStepAttribute = "tensorsharp.diffusion.step";
        private const string DiffusionTotalStepsAttribute = "tensorsharp.diffusion.total_steps";

        // error.type of a generation refused for a reason the caller can act on.
        private const string RefusedContextOverflow = "context_overflow";
        private const string RefusedModelUnloaded = "model_unloaded";

        // Captured prompt and output text (content capture only) is cut to this many characters
        // per attribute, so a long conversation does not build a megabyte attribute on every
        // round; backends cap attribute sizes well below that anyway.
        private const int MaxCapturedContentChars = 64 * 1024;

        /// <summary>
        /// Start one generation's span and request metrics, for the loaded model and backend
        /// (read here, as the body reads the model). <paramref name="operation"/> is the turn's
        /// <see cref="ChatTurnContext.OperationName"/>.
        /// </summary>
        private GenAiRequestTelemetry StartGenerationTelemetry(string? operation, int maxTokens, SamplingConfig samplingConfig)
        {
            GenAiRequestTelemetry requestTelemetry = GenAiRequestTelemetry.Start(
                operation ?? TelemetryAttributes.OperationChat,
                GenAiRequestTelemetry.ModelNameFromPath(_lifecycle.LoadedModelPath),
                _lifecycle.LoadedBackend);
            // The host's own startup request, so dashboards can leave it out. Set before
            // anything is recorded: the origin is on this request's metrics too.
            if (Hosting.PrefixCacheWarmup.IsRunningHere)
                requestTelemetry.SetOrigin(TelemetryAttributes.OriginPrefixCacheWarmup);
            if (requestTelemetry.IsRecording)
            {
                // The budget is the maxTokens argument; SamplingConfig.MaxTokens is not read
                // on this path. What the context left of it is EffectiveMaxTokensAttribute.
                SamplingConfig sampling = samplingConfig ?? SamplingConfig.Default;
                requestTelemetry.SetSampling(maxTokens, sampling.Temperature, sampling.TopP, sampling.TopK, sampling.Seed);
            }
            return requestTelemetry;
        }

        /// <summary>
        /// The outcome of a generation that threw. A prompt that does not fit the context and
        /// a model unloaded under the request are refusals the caller can act on (shorten the
        /// prompt, send it again), not server faults; a cancellation counts as cancelled
        /// (<see cref="GenAiRequestTelemetry.MarkFailed"/>); anything else failed.
        /// </summary>
        private static void RecordGenerationFailure(GenAiRequestTelemetry requestTelemetry, Exception exception)
        {
            switch (exception)
            {
                case PromptContextOverflowException:
                    requestTelemetry.MarkRefused(RefusedContextOverflow);
                    break;
                case ModelUnloadedException:
                    requestTelemetry.MarkRefused(RefusedModelUnloaded);
                    break;
                default:
                    requestTelemetry.MarkFailed(exception);
                    break;
            }
        }

        /// <summary>
        /// <c>gen_ai.conversation.id</c> for a session that is one conversation (a Web UI chat).
        /// A shared session (the stateless APIs, a one-shot generate) stands for many, and its
        /// constant id would group unrelated requests as one conversation.
        /// </summary>
        private static void TagConversation(GenAiRequestTelemetry requestTelemetry, ChatSession session)
        {
            if (!session.SharedAcrossConversations)
                requestTelemetry.SetTag(TelemetryAttributes.GenAiConversationId, session.Id);
        }

        /// <summary>
        /// <c>prompt.render</c> under the chat span, from <paramref name="startUtc"/> to
        /// <paramref name="endUtc"/>, built after the fact, with <c>prompt.media</c> under it
        /// when the prompt's media were prepared (<paramref name="media"/>). Nothing when the
        /// request is not recorded.
        /// </summary>
        private static void RecordPromptRender(GenAiRequestTelemetry requestTelemetry, DateTime startUtc, DateTime endUtc,
            MediaPreparationRecord media = null)
        {
            if (requestTelemetry.Activity is not { } parent)
                return;
            Activity? span = TensorSharpTelemetry.Inference.StartActivity(
                "prompt.render", ActivityKind.Internal, parent.Context,
                startTime: TensorSharpTelemetry.ToUtcOffset(startUtc));
            if (span is null)
                return;
            if (endUtc < startUtc)
                endUtc = startUtc;
            if (media != null)
                media.Record(span, startUtc, endUtc);
            span.SetEndTime(TensorSharpTelemetry.ToUtcOffset(endUtc).UtcDateTime);
            span.Stop();
        }

        /// <summary>
        /// A request's media preparation, for <c>prompt.media</c>: the wait for the media preparation
        /// lock, the encoder and the placement of its output in the prompt (and any re-preparation when
        /// the prompt was over its budget), what the history carried and what the prompt ended up with.
        /// Its times are kept, not a span: <c>prompt.render</c>, its parent, is built after the fact.
        /// </summary>
        internal sealed class MediaPreparationRecord
        {
            public DateTime StartUtc { get; private init; }
            public DateTime? LockedUtc { get; set; }
            public DateTime? EndUtc { get; private set; }
            public int Preparations { get; set; }
            public int Images { get; private init; }
            public int VideoFrames { get; private init; }
            public int Videos { get; private init; }
            public int AudioClips { get; private init; }
            public int Spans { get; private set; } = -1;
            public int Tokens { get; private set; }

            /// <summary>Start now, counting the media <paramref name="history"/> carries: a video message's
            /// timed frames (<see cref="ChatMessage.ImageTimestamps"/>) are frames, its untimed ones and every
            /// other message's are still images.</summary>
            public static MediaPreparationRecord Begin(List<ChatMessage> history)
            {
                int images = 0, frames = 0, videos = 0, audio = 0;
                foreach (ChatMessage message in history ?? new List<ChatMessage>())
                {
                    if (message == null) continue;
                    if (message.ImagePaths is { } paths)
                    {
                        for (int i = 0; i < paths.Count; i++)
                        {
                            bool timed = message.IsVideo
                                && (message.ImageTimestamps == null || (i < message.ImageTimestamps.Count && message.ImageTimestamps[i] != null));
                            if (timed) frames++;
                            else images++;
                        }
                    }
                    videos += message.VideoFilePaths?.Count ?? 0;
                    audio += message.AudioPaths?.Count ?? 0;
                }
                return new MediaPreparationRecord
                {
                    StartUtc = DateTime.UtcNow, Images = images, VideoFrames = frames, Videos = videos, AudioClips = audio,
                };
            }

            /// <summary>The media are in the prompt, at <paramref name="spans"/>.</summary>
            public void Finish(IReadOnlyList<PromptMediaSpan> spans)
            {
                EndUtc = DateTime.UtcNow;
                Spans = spans?.Count ?? 0;
                Tokens = 0;
                if (spans != null)
                    foreach (PromptMediaSpan s in spans)
                        Tokens += s.End - s.Start;
            }

            /// <summary><c>prompt.media</c> under <paramref name="render"/>, inside its
            /// <paramref name="renderStartUtc"/> to <paramref name="renderEndUtc"/>. A preparation that
            /// threw or was stopped ends with the render, without spans or tokens.</summary>
            public void Record(Activity render, DateTime renderStartUtc, DateTime renderEndUtc)
            {
                DateTime start = StartUtc < renderStartUtc ? renderStartUtc : StartUtc;
                DateTime end = EndUtc is { } finished && finished < renderEndUtc ? finished : renderEndUtc;
                if (end < start) end = start;
                Activity? span = TensorSharpTelemetry.Inference.StartActivity(
                    "prompt.media", ActivityKind.Internal, render.Context,
                    startTime: TensorSharpTelemetry.ToUtcOffset(start));
                if (span is null)
                    return;
                if (span.IsAllDataRequested)
                {
                    if (Images > 0) span.SetTag(TelemetryAttributes.MediaImages, Images);
                    if (VideoFrames > 0) span.SetTag(TelemetryAttributes.MediaVideoFrames, VideoFrames);
                    if (Videos > 0) span.SetTag(TelemetryAttributes.MediaVideos, Videos);
                    if (AudioClips > 0) span.SetTag(TelemetryAttributes.MediaAudio, AudioClips);
                    if (LockedUtc is { } locked)
                        span.SetTag(TelemetryAttributes.MediaLockWaitMs, Math.Round((locked - StartUtc).TotalMilliseconds, 1));
                    if (Spans >= 0)
                    {
                        span.SetTag(TelemetryAttributes.MediaSpans, Spans);
                        span.SetTag(TelemetryAttributes.MediaTokens, Tokens);
                    }
                    if (Preparations > 1) span.SetTag(TelemetryAttributes.MediaPreparations, Preparations);
                }
                span.SetEndTime(TensorSharpTelemetry.ToUtcOffset(end).UtcDateTime);
                span.Stop();
            }
        }

        /// <summary>End a request's <c>diffusion.denoise</c> span; null-safe.</summary>
        private static void EndDenoise(Activity? denoise, int previews)
        {
            if (denoise is null)
                return;
            if (denoise.IsAllDataRequested)
                denoise.SetTag(TelemetryAttributes.DiffusionPreviews, previews);
            denoise.Stop();
        }

        /// <summary>Whether message text goes on this request's span: the span is recorded
        /// and content capture is on. The cheap check first.</summary>
        private static bool CapturesContent(GenAiRequestTelemetry requestTelemetry) =>
            requestTelemetry.IsRecording && TensorSharpTelemetry.CaptureMessageContent;

        // Separate methods so the closure each factory needs is allocated only when content is
        // captured: a lambda over a local makes the compiler allocate its closure on entry to
        // that local's scope, whether or not the lambda ever runs.
        private static void CaptureInputMessages(GenAiRequestTelemetry requestTelemetry, List<ChatMessage> messages) =>
            requestTelemetry.SetInputMessages(() => CapturedMessagesJson(messages, null));

        private static void CaptureOutputMessage(GenAiRequestTelemetry requestTelemetry, string content,
            string reasoning, IReadOnlyList<ToolCall> toolCalls = null) =>
            requestTelemetry.SetOutputMessages(() => CapturedOutputJson(content, reasoning, toolCalls));

        /// <summary>
        /// <c>gen_ai.output.messages</c> for a reply as its output parser separated it: one assistant message
        /// whose parts are the reasoning (a <c>reasoning</c> part, the conventions' <c>ReasoningPart</c>), the
        /// answer's text and its tool calls, in that order. It used to be the raw text in one <c>text</c> part,
        /// so a reasoning model's thinking, its close and the answer read as one answer. The answer keeps up to
        /// <see cref="MaxCapturedContentChars"/> characters and the reasoning what is left of them, each cut at
        /// its end; null when it cannot be built.
        /// </summary>
        internal static string? CapturedOutputJson(string? content, string? reasoning, IReadOnlyList<ToolCall>? toolCalls)
        {
            try
            {
                content ??= string.Empty;
                if (content.Length > MaxCapturedContentChars)
                    content = HeadOf(content, MaxCapturedContentChars) + "…";
                int left = Math.Max(0, MaxCapturedContentChars - content.Length);
                if (reasoning is { Length: > 0 } && reasoning.Length > left)
                    reasoning = left > 0 ? HeadOf(reasoning, left) + "…" : "…";
                var buffer = new ArrayBufferWriter<byte>();
                using (var writer = new Utf8JsonWriter(buffer,
                    new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }))
                {
                    writer.WriteStartArray();
                    WriteCapturedMessage(writer, "assistant", content, toolCalls, null, reasoning);
                    writer.WriteEndArray();
                }
                return Encoding.UTF8.GetString(buffer.WrittenSpan);
            }
            catch (Exception)
            {
                return null;
            }
        }

        /// <summary>
        /// <c>gen_ai.input.messages</c> (<paramref name="messages"/>) or <c>gen_ai.output.messages</c>
        /// (<paramref name="assistantText"/>) in the shape of the OpenTelemetry GenAI conventions'
        /// message schemas (<c>gen-ai-input-messages.json</c>, <c>gen-ai-output-messages.json</c>):
        /// <c>[{"role":…,"parts":[{"type":"text","content":…}]}]</c>. An assistant message's tool
        /// calls are <c>tool_call</c> parts, and a <c>tool</c> message is one
        /// <c>tool_call_response</c> part. Viewers that read the conventions (the Application
        /// Insights agent view, for one) show nothing for a message without <c>parts</c>.
        /// At most <see cref="MaxCapturedContentChars"/> characters of message text: past that, a
        /// history keeps its newest messages and the end of the oldest one kept, an answer its
        /// beginning. Null when it cannot be built (text with a broken surrogate pair, say):
        /// telemetry never fails a request.
        /// </summary>
        internal static string? CapturedMessagesJson(IReadOnlyList<ChatMessage>? messages, string? assistantText)
        {
            try
            {
                var buffer = new ArrayBufferWriter<byte>();
                using (var writer = new Utf8JsonWriter(buffer,
                    new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }))
                {
                    writer.WriteStartArray();
                    if (messages != null)
                    {
                        int budget = MaxCapturedContentChars;
                        int first = messages.Count;
                        while (first > 0 && budget > 0)
                            budget -= messages[--first]?.Content?.Length ?? 0;
                        for (int i = first; i < messages.Count; i++)
                        {
                            if (messages[i] is not { } message)
                                continue;
                            string content = message.Content ?? string.Empty;
                            // A negative budget left: the oldest message kept fits only in part.
                            if (i == first && budget < 0)
                                content = "…" + TailOf(content, content.Length + budget);
                            WriteCapturedMessage(writer, message.Role, content, message.ToolCalls, message.ToolCallId);
                        }
                    }
                    if (assistantText != null)
                    {
                        WriteCapturedMessage(writer, "assistant", assistantText.Length > MaxCapturedContentChars
                            ? HeadOf(assistantText, MaxCapturedContentChars) + "…"
                            : assistantText, null, null);
                    }
                    writer.WriteEndArray();
                }
                return Encoding.UTF8.GetString(buffer.WrittenSpan);
            }
            catch (Exception)
            {
                return null;
            }
        }

        private static void WriteCapturedMessage(Utf8JsonWriter writer, string role, string content,
            IReadOnlyList<ToolCall>? toolCalls, string? toolCallId, string? reasoning = null)
        {
            writer.WriteStartObject();
            writer.WriteString("role", role ?? string.Empty);
            writer.WriteStartArray("parts");
            if (!string.IsNullOrEmpty(reasoning))
            {
                writer.WriteStartObject();
                writer.WriteString("type", "reasoning");
                writer.WriteString("content", reasoning);
                writer.WriteEndObject();
            }
            if (string.Equals(role, "tool", StringComparison.OrdinalIgnoreCase))
            {
                writer.WriteStartObject();
                writer.WriteString("type", "tool_call_response");
                if (!string.IsNullOrEmpty(toolCallId))
                    writer.WriteString("id", toolCallId);
                writer.WriteString("response", content);
                writer.WriteEndObject();
            }
            else
            {
                // An assistant turn that only called tools has no text; any other message keeps
                // its (possibly empty) text part, so it still shows as a message.
                if (content.Length > 0 || toolCalls is not { Count: > 0 })
                {
                    writer.WriteStartObject();
                    writer.WriteString("type", "text");
                    writer.WriteString("content", content);
                    writer.WriteEndObject();
                }
                if (toolCalls != null)
                {
                    foreach (ToolCall call in toolCalls)
                    {
                        if (call is null)
                            continue;
                        writer.WriteStartObject();
                        writer.WriteString("type", "tool_call");
                        if (!string.IsNullOrEmpty(call.Id))
                            writer.WriteString("id", call.Id);
                        writer.WriteString("name", call.Name ?? string.Empty);
                        writer.WritePropertyName("arguments");
                        writer.WriteRawValue(CapturedToolArguments(call));
                        writer.WriteEndObject();
                    }
                }
            }
            writer.WriteEndArray();
            writer.WriteEndObject();
        }

        // A tool call's arguments as the JSON object the model produced; arguments that do not
        // serialize (an unexpected value type) become {} rather than lose the whole attribute.
        private static string CapturedToolArguments(ToolCall call)
        {
            try
            {
                return JsonSerializer.Serialize(call.Arguments ?? new Dictionary<string, object?>());
            }
            catch (Exception)
            {
                return "{}";
            }
        }

        // Cut text without splitting a surrogate pair, which the JSON writer refuses.
        private static string HeadOf(string text, int length)
        {
            if (length > 0 && char.IsHighSurrogate(text[length - 1]))
                length--;
            return text[..length];
        }

        private static string TailOf(string text, int length)
        {
            int start = text.Length - length;
            if (start > 0 && start < text.Length && char.IsLowSurrogate(text[start]))
                start++;
            return text[start..];
        }

        /// <summary>
        /// Drives a DiffusionGemma chat turn via the EntropyBound denoising sampler and yields rich
        /// streaming updates: a live preview after every denoising step (the current best-guess canvas,
        /// "replace" semantics), then the final trimmed answer, then a done update with metrics.
        /// The sampler runs on a background thread under <see cref="ModelBase.GpuComputeLock"/> and pushes
        /// updates through a channel so the request thread can stream them without blocking.
        /// </summary>
        /// <param name="enableThinking">Whether the caller wants the thought block. DiffusionGemma
        /// writes Gemma 4's channel syntax and its raw canvas used to be delivered verbatim, so every
        /// OpenAI answer opened with the literal <c>&lt;|channel&gt;thought</c> marker; the family's
        /// output parser now separates the channels, and the thought is dropped unless asked for.</param>
        public async IAsyncEnumerable<DiffusionStreamUpdate> DiffusionChatStreamAsync(
            ChatSession session,
            List<ChatMessage> history,
            int maxTokens,
            [EnumeratorCancellation] CancellationToken cancellationToken,
            bool enableThinking = false,
            SamplingConfig samplingConfig = null)
        {
            // The Web UI's way in, so it gets the chat span and request metrics here; the other
            // protocols reach DiffusionChatStreamCoreAsync from ChatStreamCoreAsync, inside the
            // span ChatStreamWithMetricsAsync opened. Same wrapper shape, for the same reason.
            using GenAiRequestTelemetry requestTelemetry = StartGenerationTelemetry(null, maxTokens, samplingConfig);
            IAsyncEnumerator<DiffusionStreamUpdate> updates = DiffusionChatStreamCoreAsync(
                session, history, maxTokens, cancellationToken, enableThinking, samplingConfig,
                requestTelemetry).GetAsyncEnumerator();
            bool terminal = false;
            bool threw = false;
            try
            {
                while (true)
                {
                    try
                    {
                        if (!await updates.MoveNextAsync().ConfigureAwait(false))
                            break;
                    }
                    catch (Exception ex)
                    {
                        threw = true;
                        RecordGenerationFailure(requestTelemetry, ex);
                        throw;
                    }
                    DiffusionStreamUpdate update = updates.Current;
                    terminal |= update.Done;
                    yield return update;
                }
            }
            finally
            {
                if (!terminal && !threw)
                    requestTelemetry.MarkCancelled();
                await updates.DisposeAsync().ConfigureAwait(false);
            }
        }

        private async IAsyncEnumerable<DiffusionStreamUpdate> DiffusionChatStreamCoreAsync(
            ChatSession session,
            List<ChatMessage> history,
            int maxTokens,
            [EnumeratorCancellation] CancellationToken cancellationToken,
            bool enableThinking,
            SamplingConfig samplingConfig,
            GenAiRequestTelemetry requestTelemetry)
        {
            session ??= new ChatSession("__svc_intrinsic__", sharedAcrossConversations: true);
            TagConversation(requestTelemetry, session);
            long loadEpoch = _lifecycle.LoadEpoch;   // before the model; see ChatStreamWithMetricsAsync
            var model = (DiffusionGemmaModel)(_lifecycle.Model
                ?? throw new InvalidOperationException("No model is loaded."));
            string arch = model.Config.Architecture;

            DateTime renderStartUtc = DateTime.UtcNow;   // prompt.render; see ChatStreamCoreAsync
            var preparedHistory = ChatHistoryPreparer.PrepareHistoryForInference(history, arch, _logger);
            // Read under the session lock so a parallel request's record can't race it.
            List<ChatMessage> renderHistory;
            lock (session.HistoryLock)
                renderHistory = session.Transcripts.Augment(preparedHistory, loadEpoch).History;
            bool preserveAttachedDocuments = HasTextFileAttachments(renderHistory);

            using var chatScope = _telemetry.BeginInferenceScope(
                session, _lifecycle.LoadedModelName, _lifecycle.LoadedBackend, "diffusion.chat.stream");

            var promptSw = Stopwatch.StartNew();
            List<int> inputTokens = _kvCacheRenderer.RenderToTokens(
                model.Tokenizer, model.Config.ChatTemplate, renderHistory, arch,
                addGenerationPrompt: true, out _,
                out string generationPromptTrailingWhitespace,
                tools: null, enableThinking: false);

            // Media preparation for the block-diffusion path. The autoregressive branch
            // does this inside its own engine submission (see the hasMultimodal block
            // above); a diffusion turn never reaches that code, so an uploaded image
            // used to leave the rendered <|image> markers in the prompt with no
            // embeddings behind them. Preparation must happen BEFORE truncation so the
            // expanded span is what gets measured against the context, and the spans
            // registered here are what the scheduler queues into SetVisionEmbeddings.
            // Images are the only expandable media here: the diffusion-gemma protocol
            // declares an image placeholder and deliberately no audio one, because this
            // checkpoint has no audio tower (AudioInputSupport refuses audio outright).
            bool hasImageMedia = HasImageAttachments(renderHistory);
            string mediaRequestId = hasImageMedia
                ? $"diffusion-{Guid.NewGuid():N}"
                : null;
            if (hasImageMedia)
            {
                // Same invariant as the AR path: placeholders that reach generation
                // unexpanded produce a confident answer about pixels the model never
                // received. The hosts refuse first; this protects every other caller.
                if (!model.HasVisionEncoder())
                {
                    throw new InvalidOperationException(
                        "Image input cannot be processed because the loaded model has no active vision encoder. " +
                        "Load the matching image projector and retry.");
                }

                // The vision tower runs many GGML ops; take the model-wide compute lock
                // so it cannot race the scheduler's denoising worker. As a registered turn,
                // the scheduler hands it over before its next forward rather than after its
                // whole block.
                DiffusionComputeTurns turns = model.ComputeTurns;
                turns.Enter(cancellationToken);
                try
                {
                    inputTokens = PrepareMediaPrompt(model, cancellationToken,
                        renderHistory, inputTokens, mediaRequestId);
                }
                finally { turns.Exit(); }
            }

            inputTokens = TruncatePromptToContext(
                session, inputTokens, maxTokens, out _, mediaRequestId,
                preserveAllInput: preserveAttachedDocuments || hasImageMedia,
                preservedInputKind: hasImageMedia
                    ? (preserveAttachedDocuments ? "document and media input" : "media input")
                    : "document",
                forModel: model);
            int promptTokenCount = inputTokens.Count;
            // The publisher template may leave a thought channel open at the end of the
            // prompt; the parser then has to start inside it, exactly as it does for
            // Gemma 4's autoregressive turns.
            string generationSuffix = RecordedGenerationSuffix(model.Tokenizer, inputTokens, arch, enableThinking: false,
                model.Config.ChatTemplate);
            promptSw.Stop();
            RecordPromptRender(requestTelemetry, renderStartUtc, DateTime.UtcNow);
            if (CapturesContent(requestTelemetry))
                CaptureInputMessages(requestTelemetry, renderHistory);

            // Read by the finally below, which every exit of the denoising runs through.
            Activity? denoise = null;
            int previews = 0;
            bool firstOutputSeen = false;
            bool submitted = false;
            List<int> generated = null;
            string finishReason = null;
            try
            {
                var ebParams = CreateDiffusionParameters(maxTokens, model.CanvasLength, samplingConfig);

                // Submit to the shared continuous-batching scheduler. Several concurrent requests are denoised
                // together in one batched forward per step (one background thread owns the GPU lock), so a second
                // parallel request streams immediately instead of waiting for the first to finish.
                var scheduler = GetDiffusionScheduler(model);
                // One span per request, from submission to its result, with an event per
                // preview. Not a span per denoising step: a scheduler step is shared by every
                // request in its batch. Held here and parented on the chat span explicitly,
                // since after a yield Activity.Current is whatever the consumer's is.
                denoise = requestTelemetry.StartChild("diffusion.denoise");
                var handle = scheduler.Submit(inputTokens.ToArray(), ebParams, cancellationToken, mediaRequestId);
                submitted = true;

                var totalSw = Stopwatch.StartNew();

                // Stream previews as they arrive (cancellation surfaces as OperationCanceledException, which the
                // adapter catches and finalizes).
                await foreach (var preview in handle.Previews.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                {
                    string previewText = DecodeDiffusionPreview(model, preview.Tokens);
                    var (previewContent, previewThinking) =
                        SeparateDiffusionChannels(arch, previewText, enableThinking, generationSuffix);
                    previews++;
                    // The first canvas with any text is this path's first output; denoising
                    // has no first sampled token to time instead.
                    if (!firstOutputSeen && (previewContent.Length > 0 || !string.IsNullOrEmpty(previewThinking)))
                    {
                        firstOutputSeen = true;
                        requestTelemetry.RecordTimeToFirstToken(DateTime.UtcNow - requestTelemetry.StartedAtUtc);
                    }
                    if (denoise is { IsAllDataRequested: true })
                    {
                        denoise.AddEvent(new ActivityEvent("preview", tags: new ActivityTagsCollection
                        {
                            { DiffusionBlockAttribute, preview.Block },
                            { DiffusionStepAttribute, preview.Step + 1 },
                            { DiffusionTotalStepsAttribute, preview.TotalSteps },
                        }));
                    }
                    yield return new DiffusionStreamUpdate(
                        previewContent, IsPreview: true, Done: false, preview.Step + 1, preview.TotalSteps, 0, 0, 0,
                        previewThinking);
                }

                generated = await handle.Completion.ConfigureAwait(false);
                totalSw.Stop();
                EndDenoise(denoise, previews);
                denoise = null;

                generated ??= new List<int>();
                string finalText = model.Tokenizer.Decode(generated);
                // The tracked history keeps the raw text beside the raw tokens; the caller
                // gets the channels separated.
                var (finalContent, finalThinking) =
                    SeparateDiffusionChannels(arch, finalText, enableThinking, generationSuffix);
                finishReason = cancellationToken.IsCancellationRequested ? "cancelled" : "stop";
                if (CapturesContent(requestTelemetry))
                    CaptureOutputMessage(requestTelemetry, finalContent, finalThinking);

                RecordGeneratedTurn(session, preparedHistory, cacheScope: null,
                    new ChatMessage
                    {
                        Role = "assistant",
                        Content = finalText,
                        RawOutputTokens = generated,
                        RawPromptTrailingWhitespace = generationPromptTrailingWhitespace,
                    },
                    new EmittedAssistantTurn(finalContent, null, finalThinking, finalText,
                        cancellationToken.IsCancellationRequested),
                    loadEpoch);

                long totalNs = InferenceTelemetry.ToNanos(totalSw.ElapsedTicks);
                _telemetry.LogChatFinished(
                    cancellationToken.IsCancellationRequested, generated.Count, promptTokenCount, 0, 0.0,
                    0, totalSw.Elapsed.TotalMilliseconds,
                    totalSw.Elapsed.TotalSeconds > 0 ? generated.Count / totalSw.Elapsed.TotalSeconds : 0,
                    cancellationToken.IsCancellationRequested ? "cancelled" : "stop", finalText);

                // Final answer (replaces the last preview), then the terminal metrics update.
                yield return new DiffusionStreamUpdate(finalContent, IsPreview: false, Done: false, 0, 0, 0, 0, 0,
                    finalThinking);
                yield return new DiffusionStreamUpdate("", IsPreview: false, Done: true, 0, 0,
                    promptTokenCount, generated.Count, totalNs);
            }
            finally
            {
                // The scheduler holds the prepared spans only until it has queued them
                // into the model; release the request bucket (and the cloned embedding
                // tensors it pins) whether the turn completed, faulted or was abandoned.
                if (mediaRequestId != null)
                    model.MultimodalInjector.ClearPreparedPromptState(mediaRequestId);

                // Still open when the denoising faulted, was stopped or was abandoned.
                EndDenoise(denoise, previews);
                if (submitted)
                {
                    // No first-token time: a canvas is written all at once, so time per output
                    // token would mean nothing. The first preview was timed above instead.
                    requestTelemetry.RecordUsage(promptTokenCount, generated?.Count ?? 0, 0, finishReason,
                        firstTokenAtUtc: null);
                }
                if (finishReason == "cancelled")
                    requestTelemetry.MarkCancelled();
            }
        }

        /// <summary>
        /// Run the family's output parser over one whole denoised canvas. A diffusion
        /// canvas is re-decoded from scratch at every step rather than appended to, so
        /// each call gets a fresh parser primed with the prompt's open channel, if any.
        /// Returns the content and, only when reasoning was requested, the thought
        /// block (null otherwise: the adapters treat null as "no reasoning to report").
        /// </summary>
        internal static (string Content, string? Thinking) SeparateDiffusionChannels(
            string arch, string rawText, bool enableThinking, string? generationSuffix)
        {
            if (string.IsNullOrEmpty(rawText))
                return (string.Empty, null);
            IOutputParser parser = OutputParserFactory.Create(arch);
            // Always let the parser RECORD the thought block, whatever the caller asked for:
            // the flag only decides whether the parser keeps that text or discards it, and a
            // discarded block cannot be distinguished from a turn that said nothing. What the
            // caller asked for is applied below, once there is something to decide with.
            parser.Init(true, null);
            parser.SetGenerationPromptSuffix(generationSuffix);
            ParsedOutput parsed = parser.Add(rawText, true);
            string content = parsed.Content ?? string.Empty;
            // A diffusion turn has no tool loop, so a call the model wrote anyway is
            // shown as text rather than dropped on the floor.
            if (content.Length == 0 && !string.IsNullOrEmpty(parsed.ToolCallText))
                content = parsed.ToolCallText;
            string? thinking = enableThinking && !string.IsNullOrEmpty(parsed.Thinking) ? parsed.Thinking : null;
            // The same argument as the tool call above, for the case that actually happens.
            // This checkpoint often answers inside the thought block and never writes the
            // closing <channel|>; the whole reply is then classified as thinking, and with
            // reasoning off the turn came back EMPTY. Measured on diffusiongemma-26B-A4B-it
            // Q4_K_M: 3 of 6 one-line questions returned nothing at all. A canvas is written
            // once and finished - an unterminated block is not a truncated thought, it is the
            // answer with a marker missing - so surface it rather than return silence.
            if (content.Length == 0 && !string.IsNullOrEmpty(parsed.Thinking))
            {
                content = parsed.Thinking;
                thinking = null;   // it is the answer now; do not report the same text twice
            }
            return (content, thinking);
        }

        /// <summary>Get the diffusion batch scheduler bound to the currently-loaded model, (re)creating it
        /// when the model changes. The scheduler owns a single GPU-compute worker thread.</summary>
        private DiffusionBatchScheduler GetDiffusionScheduler(DiffusionGemmaModel model)
        {
            lock (_diffSchedLock)
            {
                if (_diffScheduler != null && ReferenceEquals(_diffSchedModel, model))
                    return _diffScheduler;
                _diffScheduler?.Dispose();
                _diffScheduler = new DiffusionBatchScheduler(model, _logger, DiffusionMaxBatch);
                _diffSchedModel = model;
                _logger.LogInformation("DiffusionGemma batch scheduler constructed (maxBatch={MaxBatch})", DiffusionMaxBatch);
                return _diffScheduler;
            }
        }

        /// <summary>Tear down the diffusion scheduler (joins its worker thread). Called on model swap and
        /// shutdown so the worker doesn't outlive / race the model it references.</summary>
        public void ResetDiffusionScheduler()
        {
            lock (_diffSchedLock)
            {
                _diffScheduler?.Dispose();
                _diffScheduler = null;
                _diffSchedModel = null;
            }
        }

        public void Dispose()
        {
            ResetDiffusionScheduler();
            ToolPictures.Dispose();
        }

        // Default number of denoising steps for server-driven generation (adaptive stop usually
        // terminates earlier). Overridable via the DIFFUSION_STEPS environment variable.
        private static readonly int DiffusionMaxSteps =
            int.TryParse(Environment.GetEnvironmentVariable("DIFFUSION_STEPS"), out int s) && s > 0 ? s : 48;

        /// <summary>Preserve the request's seed through the separate diffusion sampler.
        /// Negative/omitted seeds keep the ordinary nondeterministic sampling policy.</summary>
        internal static DiffusionEbParams CreateDiffusionParameters(int maxTokens, int canvasLength, SamplingConfig samplingConfig)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(canvasLength);
            return new DiffusionEbParams
            {
                MaxDenoisingSteps = DiffusionMaxSteps,
                Seed = samplingConfig is { Seed: >= 0 } ? samplingConfig.Seed : Random.Shared.Next(),
                MaxBlocks = (int)((Math.Max(1, maxTokens) + (long)canvasLength - 1) / canvasLength),
            };
        }

        /// <summary>Decode a denoising preview canvas for display, trimmed at the first end-of-sequence
        /// token so the live view reads cleanly as it converges.</summary>
        private static string DecodeDiffusionPreview(DiffusionGemmaModel model, int[] tokens)
        {
            int cut = tokens.Length;
            for (int i = 0; i < tokens.Length; i++)
            {
                if (model.Tokenizer.IsEos(tokens[i])) { cut = i; break; }
            }
            var slice = new List<int>(cut);
            for (int i = 0; i < cut; i++) slice.Add(tokens[i]);
            try { return model.Tokenizer.Decode(slice); }
            catch { return string.Empty; }
        }

        /// <summary>
        /// The media half of prompt preparation (the vision/audio encode, on the request's
        /// thread). A model switch that stops the request during it unloads the model, and
        /// the encode stops at its next block (ModelBase.BeginRetirement); a request the
        /// switch cancelled ends as stopped rather than as an error.
        /// </summary>
        private static void ThrowIfUnloaded(ModelBase model, CancellationToken cancellationToken)
        {
            if (!model.IsRetiring)
                return;
            cancellationToken.ThrowIfCancellationRequested();
            throw new ModelUnloadedException();
        }

        private static List<int> PrepareMediaPrompt(
            ModelBase model, CancellationToken cancellationToken,
            List<ChatMessage> history, List<int> inputTokens, string requestId, string cacheScope = null)
        {
            try
            {
                return model.MultimodalInjector.ProcessPromptTokens(history, inputTokens, requestId, cacheScope, cancellationToken);
            }
            catch (ModelUnloadedException ex) when (cancellationToken.IsCancellationRequested)
            {
                throw new OperationCanceledException(ex.Message, ex, cancellationToken);
            }
            // Media the decoders refuse (undecodable bytes, a format nothing on this host reads, a decode that timed out)
            // is the request's fault: a client error that names the attachment, not a server failure.
            catch (Exception ex) when (TensorSharp.Models.Media.MediaInputException.IsDecodeFailure(ex))
            {
                throw TensorSharp.Models.Media.MediaInputException.From(ex, MediaPaths(history));
            }
        }

        private static IEnumerable<string> MediaPaths(List<ChatMessage> history)
        {
            foreach (ChatMessage message in history)
            {
                if (message.ImagePaths != null) foreach (string p in message.ImagePaths) yield return p;
                if (message.AudioPaths != null) foreach (string p in message.AudioPaths) yield return p;
                if (message.VideoFilePaths != null) foreach (string p in message.VideoFilePaths) yield return p;
            }
        }

        /// <summary>
        /// Whether every parser of this turn is told what the prompt ended with before the
        /// first piece: a prompt that opened the answer
        /// (<see cref="ChatProtocol.DirectAnswerGenerationSuffix"/>, or the header it ends with),
        /// a Gemma 4 prompt that opened the thought channel, or any tail of a
        /// template whose thinking-off replies may reason past a closed block
        /// (<see cref="ChatProtocol.ThinkingOffReplyMayReason"/>), where the tail rather than
        /// the request's flag says whether the block is open. Not the latter when
        /// <paramref name="sampling"/> constrains the reply from its first token
        /// (<see cref="OutputParserFactory.ConstrainsReplyStart"/>): a thinking-off
        /// <c>response_format</c> reply is the JSON, and parsed as possible reasoning a
        /// <c>&lt;/think&gt;</c> inside one of its strings split it in two.
        /// </summary>
        internal static bool AnnouncesGenerationSuffix(string arch, string chatTemplate, string recordedSuffix,
            SamplingConfig sampling = null)
        {
            if (string.IsNullOrEmpty(recordedSuffix))
                return false;
            if (ChatProtocolRegistry.For(arch)?.DirectAnswerGenerationSuffix?.EndsWith(recordedSuffix, StringComparison.Ordinal) == true)
                return true;
            if (arch == "gemma4")
                return recordedSuffix.EndsWith("<|channel>thought\n", StringComparison.Ordinal);
            return OutputParserFactory.ThinkingOffReplyMayReason(arch, chatTemplate, sampling);
        }

        private static void RecordGeneratedTurn(
            ChatSession session, List<ChatMessage> preparedHistory,
            string cacheScope, ChatMessage generated, EmittedAssistantTurn emitted, long loadEpoch)
        {
            lock (session.HistoryLock)
                session.Transcripts.Record(preparedHistory, generated, emitted, cacheScope, loadEpoch);
        }

        /// <summary>
        /// What a client received for <paramref name="rawText"/>: the family's output
        /// parser run over it the way the protocol adapters and the Web UI run it
        /// (thinking mode, tools, the prompt's open channel), plus the raw text for a
        /// client that runs no parser. When reasoning was told apart with thinking off, the
        /// content an append-only stream sent instead (<see cref="EmittedAssistantTurn.StreamedContent"/>:
        /// LFM3 streams such a reply as generated, and returns a whole reply cut short the
        /// same way). A call a cut-off reply (<paramref name="replyWasCut"/>) ended in was not
        /// sent as one. A parser failure leaves the raw text as content.
        /// </summary>
        internal static EmittedAssistantTurn BuildEmittedTurn(
            string arch, string rawText, bool enableThinking, List<ToolFunction> tools,
            string generationSuffix, bool cancelled, bool replyWasCut = false)
        {
            rawText ??= string.Empty;
            try
            {
                ParsedOutput parsed = ProtocolAdapters.ChatStreamCollector.ParseWhole(
                    arch, rawText, enableThinking, tools, generationSuffix, asStreamed: false);
                if (replyWasCut)
                    parsed.DropCutOffCalls();
                string streamedContent = null, streamedThinking = null;
                if (!enableThinking && !string.IsNullOrEmpty(parsed.Thinking))
                {
                    ParsedOutput streamed = ProtocolAdapters.ChatStreamCollector.ParseWhole(
                        arch, rawText, enableThinking, tools, generationSuffix, asStreamed: true);
                    if (!string.Equals(streamed.Content ?? string.Empty, parsed.Content ?? string.Empty, StringComparison.Ordinal))
                    {
                        streamedContent = streamed.Content ?? string.Empty;
                        streamedThinking = streamed.Thinking ?? string.Empty;
                    }
                }
                return new EmittedAssistantTurn(parsed.Content ?? string.Empty, parsed.ToolCalls,
                    parsed.Thinking, rawText, cancelled) { StreamedContent = streamedContent, StreamedThinking = streamedThinking };
            }
            catch (Exception)
            {
                return new EmittedAssistantTurn(rawText, null, null, rawText, cancelled);
            }
        }

        /// <summary>Reasoning with no answer and no tool call: what a client receives as an
        /// empty reply.</summary>
        internal static bool IsAnswerlessReasoning(EmittedAssistantTurn turn)
            => !string.IsNullOrWhiteSpace(turn.Thinking) && string.IsNullOrWhiteSpace(turn.Content)
                && (turn.ToolCalls == null || turn.ToolCalls.Count == 0);

        /// <summary>Below this many shared tokens a checkpoint is not worth its copy.</summary>
        internal const int MinSharedPrefixTokens = 64;

        // The rendered token run of the last few distinct shared prefixes, so a turn
        // does not re-tokenize thousands of tokens of system prompt to find where its
        // own prompt stops sharing them. Keyed by everything the render depends on.
        private sealed class SharedPrefixRenderCache
        {
            internal readonly object Gate = new();
            internal readonly Dictionary<string, List<int>> Renders = new(StringComparer.Ordinal);
            internal readonly Queue<string> Order = new();
        }

        // Token ids belong to one tokenizer. A reload may use the same architecture
        // and system text with a different vocabulary or template; old tokenizers and
        // their cached renders can be collected when their model is released.
        private readonly ConditionalWeakTable<ITokenizer, SharedPrefixRenderCache> _sharedPrefixRenders = new();

        /// <summary>
        /// How many leading tokens of <paramref name="promptTokens"/> are the prefix
        /// every conversation shares: the leading system/developer messages plus the
        /// tool declarations, rendered on their own and matched against the prompt.
        /// A family whose template opens with a fixed preamble
        /// (<see cref="ChatProtocol.SharesTemplatePreamble"/>) shares that preamble
        /// even without either. Zero when there is no such prefix, when it is too
        /// short to be worth a checkpoint, or when anything about working it out
        /// fails — the engine then simply takes no checkpoint, which is what it did
        /// before this existed.
        /// </summary>
        internal int ComputeSharedPrefixTokens(
            ModelBase model, List<ChatMessage> history, List<int> promptTokens,
            string arch, List<ToolFunction> tools, bool enableThinking, string reasoningEffort = null)
        {
            try
            {
                if (model?.Tokenizer == null || history == null || promptTokens == null)
                    return 0;
                var protocol = ChatProtocolRegistry.For(arch);
                // Only a family that renders the level has a prefix that depends on it.
                if (protocol?.RendersReasoningEffort != true)
                    reasoningEffort = null;
                int leading = 0;
                while (leading < history.Count
                    && (history[leading].Role == "system" || history[leading].Role == "developer"))
                    leading++;
                bool hasTools = tools is { Count: > 0 };
                if (leading == 0 && !hasTools && protocol?.SharesTemplatePreamble != true)
                    return 0;
                // Media in the leading messages would make the prefix depend on the
                // attachment, which the checkpoint deliberately ignores.
                for (int i = 0; i < leading; i++)
                    if (ChatHistoryPreparer.HasMultimodalContent(history[i]))
                        return 0;

                // A parameter's type, description, enum and required status all affect
                // rendering even when the tool name and parameter count are unchanged.
                // The original schema is also rendered by DeepSeek, but is JsonIgnore
                // on ToolFunction, so include it explicitly.
                var parameterSchemas = new string[tools?.Count ?? 0];
                for (int i = 0; i < parameterSchemas.Length; i++)
                    parameterSchemas[i] = tools[i].ParametersSchemaJson;
                string key = JsonSerializer.Serialize(new
                {
                    arch, enableThinking, reasoningEffort, template = model.Config.ChatTemplate,
                    messages = history.GetRange(0, leading), tools, parameterSchemas,
                });
                SharedPrefixRenderCache cache = _sharedPrefixRenders.GetValue(model.Tokenizer,
                    static _ => new SharedPrefixRenderCache());

                List<int> prefixTokens;
                lock (cache.Gate)
                    cache.Renders.TryGetValue(key, out prefixTokens);
                if (prefixTokens == null)
                {
                    prefixTokens = _kvCacheRenderer.RenderToTokens(
                        model.Tokenizer, model.Config.ChatTemplate, history.GetRange(0, leading), arch,
                        addGenerationPrompt: false, tools: tools, enableThinking: enableThinking, reasoningEffort: reasoningEffort);
                    lock (cache.Gate)
                    {
                        if (cache.Renders.TryAdd(key, prefixTokens))
                        {
                            cache.Order.Enqueue(key);
                            while (cache.Order.Count > 8)
                                cache.Renders.Remove(cache.Order.Dequeue());
                        }
                    }
                }

                int lcp = 0;
                int limit = Math.Min(prefixTokens.Count, promptTokens.Count - 1);
                while (lcp < limit && prefixTokens[lcp] == promptTokens[lcp])
                    lcp++;
                return lcp >= MinSharedPrefixTokens ? lcp : 0;
            }
            catch (Exception ex)
            {
                _logger.LogDebug(ex, "shared prefix could not be measured; no checkpoint for this turn");
                return 0;
            }
        }

        /// <summary>
        /// Say, once per turn (and again if a later round's differs), how long the prefix
        /// this request declared shared is and a short hash of its tokens. Two requests
        /// that should share it -- the startup warm-up and the first chat after it --
        /// must log the same pair; a different hash names drift that otherwise shows only
        /// as a reuse of 0 several lines later (an attachment's name in a tool
        /// declaration was one).
        /// </summary>
        private void LogSharedPrefix(ChatTurnContext turnContext, ChatSession session, string requestId,
            List<int> promptTokens, int sharedPrefixTokens, IReadOnlyList<int> publicCheckpointBoundaries)
        {
            string hash = SharedPrefixHash(promptTokens, sharedPrefixTokens);
            string logged = sharedPrefixTokens + ":" + hash;
            if (string.Equals(turnContext.LoggedSharedPrefix, logged, StringComparison.Ordinal))
                return;
            turnContext.LoggedSharedPrefix = logged;
            _logger.LogInformation(LogEventIds.KvCacheReusePlan,
                "prompt.shared_prefix tokens={SharedPrefixTokens} hash={SharedPrefixHash} boundaries={Boundaries} "
                + "of {PromptTokens} prompt tokens (requestId={EngineRequestId}, sessionId={SessionId})",
                sharedPrefixTokens, hash, string.Join(",", publicCheckpointBoundaries), promptTokens.Count,
                requestId, session?.Id ?? "(none)");
        }

        /// <summary>The first eight hex digits of a SHA-256 over the first
        /// <paramref name="count"/> token ids, or "-" for an empty prefix.</summary>
        internal static string SharedPrefixHash(IReadOnlyList<int> tokens, int count)
        {
            count = Math.Min(count, tokens?.Count ?? 0);
            if (count <= 0)
                return "-";
            byte[] bytes = new byte[count * sizeof(int)];
            for (int i = 0; i < count; i++)
                System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * sizeof(int)), tokens[i]);
            return Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes), 0, 4).ToLowerInvariant();
        }

        /// <summary>Find one public ancestor shared by all prompt profiles in an
        /// agent tree. Recurrent models must capture their state at that exact
        /// boundary while the parent prefills; a later snapshot cannot be trimmed
        /// backwards. One ancestor plus the complete public prefix fits the default
        /// two-checkpoint budget without an intermediate profile evicting it.</summary>
        internal IReadOnlyList<int> ComputePublicCheckpointBoundaries(
            ModelBase model, List<int> promptTokens, int sharedPrefixTokens,
            IReadOnlyList<MultiAgentPromptProfile> candidates, string arch,
            bool enableThinking, string reasoningEffort = null)
        {
            if (sharedPrefixTokens < MinSharedPrefixTokens || candidates is not { Count: > 0 })
                return Array.Empty<int>();

            int common = sharedPrefixTokens;
            foreach (MultiAgentPromptProfile candidate in candidates)
            {
                // ComputeSharedPrefixTokens renders only leading governing messages,
                // rejects media, and caches by tokenizer, template, full tool schema
                // and reasoning settings. The current public length is an independent
                // upper bound: neither a task nor a private transcript can be exposed.
                int matching = ComputeSharedPrefixTokens(model,
                    new List<ChatMessage>(candidate.Messages), promptTokens, arch,
                    new List<ToolFunction>(candidate.Tools), enableThinking, reasoningEffort);
                common = Math.Min(common, matching);
                if (common < MinSharedPrefixTokens) return Array.Empty<int>();
            }
            return common < sharedPrefixTokens ? new[] { common } : Array.Empty<int>();
        }

        /// <summary>What a request brings is encoded before the engine sees it: like the engine's steps, that waits until the host has the device
        /// (<see cref="ModelBase.ComputeGate"/>).</summary>
        private static Task MayEncodeAsync(ModelBase model, CancellationToken cancellationToken) => model.ComputeGate?.WaitAsync(cancellationToken) ?? Task.CompletedTask;

        /// <summary>
        /// How many leading tokens of this request's shared prefix the shared prefix of another recent request has too, where
        /// the two part before their ends: conversations whose system texts differ (a date, a working directory, another task)
        /// behind the same tool declarations, or a template that puts the tools first. A recurrent model resumes only where a
        /// checkpoint of its state is, so the request that finds such a point takes one there and the next conversation of the
        /// kind starts from it. The longest one, down to a multiple of <see cref="SequenceState.RelatedPrefixStep"/>; 0 where
        /// there is none of <see cref="SequenceState.MinRelatedPrefixTokens"/> tokens. Both runs hold governing messages and tool
        /// declarations only, and what is shared is a prefix of each. (The first of several such requests that arrive at once has
        /// nothing to compare its prefix with: the scheduler finds it, SequenceState.LearnPublicBoundary.)
        /// </summary>
        internal int ComputeRelatedPrefixTokens(ModelBase model, List<int> promptTokens, int sharedPrefixTokens)
        {
            if (sharedPrefixTokens <= SequenceState.MinRelatedPrefixTokens || model?.Tokenizer == null
                || !_sharedPrefixRenders.TryGetValue(model.Tokenizer, out SharedPrefixRenderCache cache))
                return 0;
            List<int>[] recent;
            lock (cache.Gate)
                recent = cache.Renders.Values.ToArray();
            return recent.Select(other => SequenceState.RelatedPrefix(promptTokens, other, sharedPrefixTokens)).DefaultIfEmpty().Max();
        }

        /// <summary>
        /// The framing this turn's generation prompt actually ended with, for the
        /// transcript to remember beside the raw tokens.
        ///
        /// <para>
        /// The family declares one suffix per thinking mode, but not every prompt ends
        /// on it: a Gemma 4 round that continues after a tool result ends on the
        /// result's closing marker and the model writes straight on, with no empty
        /// thought block in between. Recording the family's suffix for that round put a
        /// block into the re-render that the cache never held, and the next turn
        /// re-prefilled the conversation from that point. So what is recorded is what
        /// the rendered prompt's tail shows — the suffix when it is there, an explicit
        /// "nothing" when it is not — and the renderer trusts that over its default.
        /// </para>
        /// <para>
        /// Nor does every prompt end on the REQUESTED mode's suffix. Nemotron-H
        /// Reasoning-128K's system prompt can carry <c>{'reasoning': True|False}</c>, which
        /// overrides the request's flag in the template, so the other mode's suffix is
        /// checked too: recording nothing for a think-off request whose prompt opened the
        /// block parsed its whole reasoning as the answer and left the re-render one block
        /// short of the cache.
        /// </para>
        /// </summary>
        internal static string RecordedGenerationSuffix(
            ITokenizer tokenizer, List<int> promptTokens, string arch, bool enableThinking, string chatTemplate = null)
        {
            string suffix = KVCachePromptRenderer.GetAssistantGenerationSuffix(arch, enableThinking, chatTemplate);
            ChatProtocol protocol = ChatProtocolRegistry.For(arch);
            string directAnswerSuffix = protocol?.DirectAnswerGenerationSuffix;
            // DiffusionGemma renders through the same channel-priming template family.
            bool gemma = arch == "gemma4" || arch == "diffusion-gemma" || arch == "diffusion_gemma";
            if ((!gemma && string.IsNullOrEmpty(suffix) && string.IsNullOrEmpty(directAnswerSuffix))
                || promptTokens == null || promptTokens.Count == 0 || tokenizer == null)
                return string.Empty;
            try
            {
                int take = Math.Min(promptTokens.Count, 64);
                string tail = tokenizer.Decode(promptTokens.GetRange(promptTokens.Count - take, take));
                if (!string.IsNullOrEmpty(directAnswerSuffix))
                {
                    if (tail.EndsWith(directAnswerSuffix, StringComparison.Ordinal))
                        return directAnswerSuffix;
                    // A template that opens the answer itself writes only the last header.
                    string anchor = protocol.TemplateAssistantHeaderAnchor;
                    int header = string.IsNullOrEmpty(anchor) ? -1 : directAnswerSuffix.LastIndexOf(anchor, StringComparison.Ordinal);
                    if (header >= 0 && tail.EndsWith(directAnswerSuffix[header..], StringComparison.Ordinal))
                        return directAnswerSuffix[(header + anchor.Length)..];
                }
                if (gemma)
                {
                    // A publisher template may prime a channel, and older tracked
                    // turns may contain our former empty-channel prefix. Preserve
                    // the actual boundary without imposing it on ordinary turns.
                    const string closedChannel = "<|channel>thought\n<channel|>";
                    const string openChannel = "<|channel>thought\n";
                    if (tail.TrimEnd().EndsWith(closedChannel, StringComparison.Ordinal))
                        return closedChannel;
                    if (tail.EndsWith(openChannel, StringComparison.Ordinal))
                        return openChannel;
                    return string.Empty;
                }
                if (!string.IsNullOrEmpty(suffix) && EndsWithFraming(tail, suffix))
                    return suffix;
                string otherSuffix = KVCachePromptRenderer.GetAssistantGenerationSuffix(arch, !enableThinking, chatTemplate);
                if (!string.IsNullOrEmpty(otherSuffix) && EndsWithFraming(tail, otherSuffix))
                    return otherSuffix;
                return string.Empty;
            }
            catch (Exception)
            {
                // A tokenizer that cannot decode a lone control token: fall back to the
                // family's declared suffix, which is what was recorded before.
                return suffix;
            }
        }

        private const string EndOfAttachedFile = "[End of file]";

        /// <summary>
        /// <see cref="SequenceState.QuestionTokens"/> of a prompt: the fewest tokens at its end that hold the end of the last file
        /// attached to the last message, so the user's words about it and what the template writes after them. Null where no file is
        /// marked, as in a text a client pastes into its message; 0 where the prompt does not end with the user's words.
        /// </summary>
        internal static int? QuestionTokensOf(ITokenizer tokenizer, IReadOnlyList<ChatMessage> history, List<int> promptTokens)
        {
            if (history is not { Count: > 0 } || !string.Equals(history[^1]?.Role, "user", StringComparison.OrdinalIgnoreCase)) return 0;
            if (history[^1].Content?.Contains(EndOfAttachedFile, StringComparison.Ordinal) != true) return null;
            bool Holds(int tokens) => tokenizer.Decode(promptTokens.GetRange(promptTokens.Count - tokens, tokens))
                .Contains(EndOfAttachedFile, StringComparison.Ordinal);
            try
            {
                int without = 0, with = Math.Min(64, promptTokens.Count);
                while (!Holds(with))
                {
                    if (with == promptTokens.Count) return null;
                    (without, with) = (with, Math.Min(promptTokens.Count, 2 * with));
                }
                while (with - without > 1)
                {
                    int middle = (without + with) / 2;
                    if (Holds(middle)) with = middle; else without = middle;
                }
                return with;
            }
            catch (Exception ex) when (ex is ArgumentException or IndexOutOfRangeException or KeyNotFoundException)
            {
                // A stand-in for a picture that this tokenizer cannot write. The cache then assumes a question's usual length.
                return null;
            }
        }

        private static bool EndsWithFraming(string tail, string suffix)
        {
            if (tail.EndsWith(suffix, StringComparison.Ordinal))
                return true;
            // Every Jinja render is TrimEnd()ed, and only some families put the
            // trailing newline back (Gemma 4, Qwen 3.5). For the rest (such as
            // Qwen3.8-Flash-Next) the prompt ends on `</think>` without the
            // suffix's `\n\n`. The framing is still there, so it is the framing that
            // is recorded; the exact boundary whitespace travels separately as
            // RawPromptTrailingWhitespace and is restored by the renderer.
            string trimmedSuffix = suffix.TrimEnd();
            return trimmedSuffix.Length > 0 && tail.TrimEnd().EndsWith(trimmedSuffix, StringComparison.Ordinal);
        }

        public async IAsyncEnumerable<ChatStreamUpdate>
            GenerateStreamAsync(
                ChatSession session,
                string prompt,
                List<string> imagePaths,
                int maxTokens,
                [EnumeratorCancellation] CancellationToken cancellationToken,
                SamplingConfig samplingConfig = null)
        {
            // Generate uses the same engine path as chat - it just wraps the
            // prompt in a single-message history and skips multi-turn history
            // tracking. We do NOT record a session transcript here because
            // GenerateStreamAsync is the non-conversational endpoint used by
            // Ollama's /api/generate.
            var oneShot = new List<ChatMessage>
            {
                new ChatMessage { Role = "user", Content = prompt, ImagePaths = imagePaths }
            };
            var freshSession = new ChatSession("__generate_intrinsic__", sharedAcrossConversations: true);
            await foreach (var item in ChatStreamWithMetricsAsync(
                freshSession, oneShot, maxTokens, cancellationToken, samplingConfig,
                // The same generation as a chat, reported as the text completion it is.
                turnContext: new ChatTurnContext { OperationName = TelemetryAttributes.OperationTextCompletion }))
            {
                yield return item with { Piece = (_lifecycle.Model?.Tokenizer).UnmarkedReply(item.Piece) };   // sent as it was generated, not parsed
            }
        }

        /// <param name="ProtectedTokens">What the kept part costs on its own -- the
        /// instructions, the latest request and its rounds -- when the compactor had to
        /// measure it, else 0.</param>
        /// <param name="PromptLimit">The prompt budget the result was fitted to; the window
        /// minus it is the reply reserve that was protected.</param>
        /// <param name="RemovedTurnMessages">How many of <paramref name="RemovedMessages"/>
        /// were in COMPLETED turns; the rest were older rounds of the active request.</param>
        internal readonly record struct ContextHistoryWindow(
            List<ChatMessage> History,
            int OriginalPromptTokens,
            int FinalPromptTokens,
            int RemovedMessages,
            int ProtectedTokens = 0,
            int PromptLimit = 0,
            int RemovedTurnMessages = 0);

        /// <summary>
        /// How much of the window the compactor sets aside for the reply BEFORE it
        /// starts removing history: the requested reply length, but never more than a
        /// quarter of the window (a 1,024-token floor where the window allows).
        ///
        /// <para>
        /// The reply length is a ceiling the user chose for the answer, not a claim on
        /// the conversation. Honouring it literally here meant that a limit at or above
        /// the window -- the largest rung the phone's settings offer, inside a 32k
        /// window -- left the prompt one token of room, and the compactor removed the
        /// whole conversation on every tool round but the instructions, the latest
        /// request and the newest round: observed on a phone as an agent that fetched
        /// the same page eight times because each round had forgotten the last. What
        /// the reply actually gets is decided AFTER compaction by
        /// <see cref="ClampGenerationReserve"/>: everything the kept prompt leaves,
        /// which in a short conversation is still the whole window.
        /// </para>
        /// </summary>
        internal static int HistoryCompactionReserve(int requestedGenerationTokens, int contextLimit)
        {
            if (contextLimit <= 1)
                return Math.Max(1, requestedGenerationTokens);
            int cap = Math.Max(1024, contextLimit / 4);
            return Math.Clamp(Math.Min(requestedGenerationTokens, cap), 1, contextLimit - 1);
        }

        /// <summary>The least reply a completed turn may be kept at the expense of.</summary>
        internal const int MinimumSharedReplyReserve = 1024;

        /// <summary>
        /// The reserve while deciding which COMPLETED turns to keep, given what the
        /// protected prompt -- the instructions plus the latest request and its rounds --
        /// already takes: the preferred reserve, unless that prompt leaves less than twice
        /// it free. Then completed turns and the reply share what is left, the reply never
        /// below <c>min(requested, 1024)</c>.
        ///
        /// <para>
        /// The fixed reserve made a small window all-or-nothing. TensorAgent's shared
        /// prompt is ~6.2k tokens on Gemma 4 E2B and ~7.2k on Qwen; in an 8,192 window the
        /// preferred reserve (2,048) left a 6,144-token prompt budget that the
        /// instructions and the new question alone exceeded, so EVERY follow-up removed
        /// every earlier turn -- the photo and the answer about it included -- and the
        /// model was asked "what colour is the text in it?" about nothing (live: "What
        /// specific one-word information about..."). With protected 6,200: free 1,991,
        /// reserve max(995, 1,024) = 1,024, budget 7,168, and a 600-token image turn stays.
        /// A 32,768 window with the same prompt leaves 25,567 free, so nothing changes there.
        /// </para>
        /// </summary>
        internal static int HistoryCompactionReserve(int requestedGenerationTokens, int contextLimit, int protectedTokens)
        {
            int preferred = HistoryCompactionReserve(requestedGenerationTokens, contextLimit);
            if (contextLimit <= 1 || protectedTokens <= 0)
                return preferred;
            int free = contextLimit - 1 - protectedTokens;
            if (free >= 2 * preferred)
                return preferred;
            int floor = Math.Max(1, Math.Min(requestedGenerationTokens, MinimumSharedReplyReserve));
            return Math.Min(preferred, Math.Max(free / 2, floor));
        }

        /// <summary>The prompt budget <see cref="HistoryCompactionReserve(int, int, int)"/> leaves.</summary>
        internal static int AdaptivePromptLimit(int contextLimit, int requestedGenerationTokens, int protectedTokens) =>
            contextLimit - HistoryCompactionReserve(requestedGenerationTokens, contextLimit, protectedTokens);

        /// <summary>
        /// Apply the same context/reply budget policy used by live generation before
        /// adopting a message-boundary compaction result. The protected minimum may
        /// exceed the preferred reply reserve, but it must still fit the hard prompt
        /// ceiling so the caller never swaps one silent truncation for another.
        /// </summary>
        internal static ContextHistoryWindow CompactHistoryForContextBudget(
            List<ChatMessage> history,
            int originalPromptTokens,
            int contextLimit,
            int requestedGenerationTokens,
            bool preserveAllInput,
            Func<List<ChatMessage>, int> countPromptTokens)
        {
            if (history == null)
                throw new ArgumentNullException(nameof(history));
            if (countPromptTokens == null)
                throw new ArgumentNullException(nameof(countPromptTokens));
            if (preserveAllInput || contextLimit <= 1)
            {
                return new ContextHistoryWindow(
                    history, originalPromptTokens, originalPromptTokens, RemovedMessages: 0);
            }

            int reserve = HistoryCompactionReserve(requestedGenerationTokens, contextLimit);
            int promptLimit = contextLimit - reserve;
            ContextHistoryWindow window = CompactHistoryForContext(
                history, originalPromptTokens, promptLimit, countPromptTokens,
                protectedTokens => AdaptivePromptLimit(contextLimit, requestedGenerationTokens, protectedTokens));
            int hardPromptLimit = contextLimit - 1;
            if (window.FinalPromptTokens > hardPromptLimit)
            {
                // A raw suffix slice would make the request fit by silently deleting
                // the very policy/task/diagnostic this compactor promises to protect.
                // Make the overflow actionable instead. Callers may start a fresh turn
                // or shorten the newest result, but they must never generate under a
                // context whose higher-priority instructions were cut away.
                throw new PromptContextOverflowException(
                    $"The protected prompt requires {window.FinalPromptTokens} tokens after old conversation "
                    + $"turns are removed, which exceeds the model's {contextLimit}-token context window. "
                    + "Start a new chat or shorten the latest request/tool result; it cannot be safely truncated.");
            }

            return window.RemovedMessages > 0
                ? window
                : new ContextHistoryWindow(
                    history, originalPromptTokens, originalPromptTokens, RemovedMessages: 0,
                    window.ProtectedTokens, window.PromptLimit);
        }

        /// <summary>
        /// Remove complete old conversation/tool rounds until a rendered prompt fits,
        /// without mutating the caller's list. Every system/developer message, the latest
        /// real user task, and newest assistant/tool repair round are never candidates.
        /// Token counts come from the real renderer supplied by the caller, so chat-template
        /// framing, tool declarations and cached raw output are included.
        /// </summary>
        /// <param name="completedTurnPromptLimit">
        /// Optional: the prompt budget for keeping COMPLETED turns, given the tokens of the
        /// protected prompt (every completed turn removed, the active request kept) --
        /// <see cref="AdaptivePromptLimit"/>. It is never stricter than
        /// <paramref name="promptTokenLimit"/>, and it buys completed turns only: the
        /// active request's own older rounds are first fitted to the preferred budget,
        /// so a tool loop never keeps them at the expense of its reply.
        /// </param>
        /// <param name="protectedPromptTokenLimit">
        /// Optional: the preferred budget for the protected prompt alone, when it is not
        /// <paramref name="promptTokenLimit"/> (0: the same). A multimodal caller counts
        /// media unexpanded and takes each candidate's expansion off its limit, and that
        /// expansion includes the pictures of completed turns, which the protected prompt
        /// does not have.
        /// </param>
        internal static ContextHistoryWindow CompactHistoryForContext(
            List<ChatMessage> history,
            int originalPromptTokens,
            int promptTokenLimit,
            Func<List<ChatMessage>, int> countPromptTokens,
            Func<int, int> completedTurnPromptLimit = null,
            int protectedPromptTokenLimit = 0)
        {
            if (history == null)
                throw new ArgumentNullException(nameof(history));
            if (countPromptTokens == null)
                throw new ArgumentNullException(nameof(countPromptTokens));
            if (promptTokenLimit <= 0 || originalPromptTokens <= promptTokenLimit || history.Count < 2)
            {
                return new ContextHistoryWindow(
                    history, originalPromptTokens, originalPromptTokens, RemovedMessages: 0,
                    PromptLimit: promptTokenLimit);
            }

            int instructionCount = 0;
            while (instructionCount < history.Count && IsInstructionRole(history[instructionCount]?.Role))
                instructionCount++;

            // SkillChatLoop uses role=user for tool results on families whose templates
            // cannot render role=tool. Those messages have a stable host-authored prefix;
            // skip them when locating the actual request that the repair still answers.
            int latestUser = -1;
            for (int i = history.Count - 1; i >= instructionCount; i--)
            {
                if (IsGenuineUserMessage(history, i))
                {
                    latestUser = i;
                    break;
                }
            }

            // With no ordinary user message, retaining the newest message is the safest
            // analogue: it may be a one-shot prompt or a host-authored continuation.
            int anchor = latestUser >= 0 ? latestUser : history.Count - 1;
            var removable = new List<(int Start, int End)>();

            // Completed turns before the latest request. A turn begins at a real user
            // message and includes its assistant/tool traffic up to the next request.
            int start = instructionCount;
            while (start < anchor)
            {
                int end = start + 1;
                while (end < anchor &&
                       !IsGenuineUserMessage(history, end))
                {
                    end++;
                }
                removable.Add((start, end));
                start = end;
            }
            int completedRanges = removable.Count;

            // Within the active request, each assistant generation plus the tool results
            // it requested is one repair round. Retain the newest round (normally the
            // failing command and its diagnostic), and discard older rounds first.
            var activeRounds = new List<(int Start, int End)>();
            start = anchor + 1;
            if (start < history.Count)
            {
                int roundStart = start;
                for (int i = start + 1; i < history.Count; i++)
                {
                    if (IsAssistantRole(history[i]?.Role))
                    {
                        activeRounds.Add((roundStart, i));
                        roundStart = i;
                    }
                }
                activeRounds.Add((roundStart, history.Count));
            }
            for (int i = 0; i + 1 < activeRounds.Count; i++)
                removable.Add(activeRounds[i]);

            if (removable.Count == 0)
            {
                return new ContextHistoryWindow(
                    history, originalPromptTokens, originalPromptTokens, RemovedMessages: 0);
            }

            // The messages the first `n` completed turns lose (an instruction inside one stays).
            var turnMessages = new int[completedRanges + 1];
            for (int range = 0; range < completedRanges; range++)
            {
                int count = 0;
                for (int i = removable[range].Start; i < removable[range].End; i++)
                {
                    if (!IsInstructionRole(history[i]?.Role))
                        count++;
                }
                turnMessages[range + 1] = turnMessages[range] + count;
            }

            // The candidate without the first `completedCount` completed turns and the first
            // `roundCount` older rounds of the active request, oldest first in each.
            List<ChatMessage> BuildCandidate(int completedCount, int roundCount, out int removedMessages)
            {
                var removed = new bool[history.Count];
                removedMessages = 0;
                for (int range = 0; range < removable.Count; range++)
                {
                    if (range < completedRanges ? range >= completedCount : range - completedRanges >= roundCount)
                        continue;
                    (int rangeStart, int rangeEnd) = removable[range];
                    for (int i = rangeStart; i < rangeEnd; i++)
                    {
                        // System and developer instructions are authoritative wherever
                        // they occur. APIs may interleave a policy update between user
                        // turns; treating only the leading block as protected silently
                        // weakens that policy exactly when the context is under stress.
                        if (!removed[i] && !IsInstructionRole(history[i]?.Role))
                        {
                            removed[i] = true;
                            removedMessages++;
                        }
                    }
                }

                var candidate = new List<ChatMessage>(history.Count - removedMessages);
                for (int i = 0; i < history.Count; i++)
                {
                    if (!removed[i])
                        candidate.Add(history[i]);
                }
                return candidate;
            }

            // Rendering and tokenizing the whole prompt once per old turn makes this
            // path quadratic for long chat histories. Removing additional complete
            // ranges cannot add prompt content, so find the smallest fitting prefix of
            // ranges with a bounded binary search. The all-ranges measurement also
            // covers the protected minimum that may still exceed the preferred reserve.
            int maximumRanges = removable.Count;
            int olderRounds = maximumRanges - completedRanges;
            List<ChatMessage> maximum = BuildCandidate(completedRanges, olderRounds, out int maximumRemoved);
            int maximumTokens = countPromptTokens(maximum);

            // Completed turns may share the reply's room when the protected prompt leaves
            // little of it (HistoryCompactionReserve(int, int, int)). Protected here is every
            // completed turn removed and the active request kept -- its older rounds held to
            // the PREFERRED budget first, the oldest removed until they fit -- so the extra
            // room buys completed turns only. Deciding the completed turns on the rounds as
            // they were, and falling back to removing in order when those did not fit, took
            // the earlier conversation with the old rounds from the third round of every
            // tool loop on a phone, whose shared prompt alone is past the preferred budget:
            // the image turn kept on rounds one and two was gone on round three.
            if (completedTurnPromptLimit != null && completedRanges > 0)
            {
                int requestLimit = protectedPromptTokenLimit > 0 ? protectedPromptTokenLimit : promptTokenLimit;
                int roundsRemoved = olderRounds;
                List<ChatMessage> requestOnly = maximum;
                int requestOnlyTokens = maximumTokens;
                int requestOnlyRemoved = maximumRemoved;
                if (olderRounds > 0 && maximumTokens <= requestLimit)
                {
                    List<ChatMessage> allRounds = BuildCandidate(completedRanges, 0, out int allRoundsRemoved);
                    int allRoundsTokens = countPromptTokens(allRounds);
                    if (allRoundsTokens <= requestLimit)
                    {
                        roundsRemoved = 0;
                        requestOnly = allRounds;
                        requestOnlyTokens = allRoundsTokens;
                        requestOnlyRemoved = allRoundsRemoved;
                    }
                    else
                    {
                        // The fewest oldest rounds whose removal fits; all of them is known to.
                        int low = 1, high = olderRounds - 1;
                        while (low <= high)
                        {
                            int middle = low + ((high - low) / 2);
                            List<ChatMessage> candidate = BuildCandidate(completedRanges, middle, out int candidateRemoved);
                            int candidateTokens = countPromptTokens(candidate);
                            if (candidateTokens <= requestLimit)
                            {
                                roundsRemoved = middle;
                                requestOnly = candidate;
                                requestOnlyTokens = candidateTokens;
                                requestOnlyRemoved = candidateRemoved;
                                high = middle - 1;
                            }
                            else
                            {
                                low = middle + 1;
                            }
                        }
                    }
                }

                int limit = Math.Max(promptTokenLimit, completedTurnPromptLimit(requestOnlyTokens));
                if (roundsRemoved == 0 && originalPromptTokens <= limit)
                {
                    return new ContextHistoryWindow(
                        history, originalPromptTokens, originalPromptTokens, RemovedMessages: 0,
                        requestOnlyTokens, limit);
                }
                if (requestOnlyTokens > limit)
                {
                    return new ContextHistoryWindow(
                        requestOnly, originalPromptTokens, requestOnlyTokens, requestOnlyRemoved,
                        requestOnlyTokens, limit, turnMessages[completedRanges]);
                }
                // The fewest oldest completed turns whose removal fits beside those rounds'
                // (every completed turn with the rounds still there was measured above).
                return SmallestFitting(roundsRemoved > 0 ? 0 : 1, completedRanges - 1,
                    count => count, count => (BuildCandidate(count, roundsRemoved, out int dropped), dropped),
                    requestOnly, requestOnlyTokens, requestOnlyRemoved, limit, requestOnlyTokens);
            }

            if (maximumTokens > promptTokenLimit || maximumRanges == 1)
            {
                return new ContextHistoryWindow(
                    maximum, originalPromptTokens, maximumTokens, maximumRemoved,
                    maximumTokens, promptTokenLimit, turnMessages[completedRanges]);
            }
            return SmallestFitting(1, maximumRanges - 1, count => Math.Min(count, completedRanges),
                count => (BuildCandidate(Math.Min(count, completedRanges), Math.Max(0, count - completedRanges),
                    out int dropped), dropped),
                maximum, maximumTokens, maximumRemoved, promptTokenLimit, maximumTokens);

            // The fewest ranges in [low, high] whose removal fits `limit`, as `build` removes
            // them (`completedOf` of them completed turns); the fallback, which removes one
            // more than `high`, is known to fit.
            ContextHistoryWindow SmallestFitting(int low, int high, Func<int, int> completedOf,
                Func<int, (List<ChatMessage> Candidate, int Removed)> build,
                List<ChatMessage> fallback, int fallbackTokens, int fallbackRemoved, int limit, int protectedTokens)
            {
                List<ChatMessage> compacted = fallback;
                int finalTokens = fallbackTokens;
                int removedMessages = fallbackRemoved;
                int removedRanges = high + 1;
                while (low <= high)
                {
                    int middle = low + ((high - low) / 2);
                    (List<ChatMessage> candidate, int candidateRemoved) = build(middle);
                    int candidateTokens = countPromptTokens(candidate);
                    if (candidateTokens <= limit)
                    {
                        compacted = candidate;
                        finalTokens = candidateTokens;
                        removedMessages = candidateRemoved;
                        removedRanges = middle;
                        high = middle - 1;
                    }
                    else
                    {
                        low = middle + 1;
                    }
                }

                return new ContextHistoryWindow(
                    compacted, originalPromptTokens, finalTokens, removedMessages, protectedTokens, limit,
                    turnMessages[completedOf(removedRanges)]);
            }
        }

        private static bool IsInstructionRole(string role) =>
            string.Equals(role, "system", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(role, "developer", StringComparison.OrdinalIgnoreCase);

        private static bool IsUserRole(string role) =>
            string.Equals(role, "user", StringComparison.OrdinalIgnoreCase);

        private static bool IsAssistantRole(string role) =>
            string.Equals(role, "assistant", StringComparison.OrdinalIgnoreCase);

        private static bool IsGenuineUserMessage(IReadOnlyList<ChatMessage> history, int index) =>
            history != null
            && index >= 0
            && index < history.Count
            && IsUserRole(history[index]?.Role)
            && history[index] is not HostContinuationMessage
            && !IsSyntheticToolResult(history, index);

        private static bool IsSyntheticToolResult(IReadOnlyList<ChatMessage> history, int index)
        {
            if (history == null || index < 0 || index >= history.Count ||
                !HasSyntheticToolResultPrefix(history[index]?.Content))
                return false;

            // Some model templates cannot render role=tool, so SkillChatLoop frames
            // host results as user messages. A prefix alone is not structural evidence:
            // a real user is allowed to begin a request with the same words. Real loop
            // results follow an assistant message that contains the parsed calls; skip
            // sibling result messages from the same call batch while finding it.
            for (int previous = index - 1; previous >= 0; previous--)
            {
                ChatMessage message = history[previous];
                if (IsUserRole(message?.Role) && HasSyntheticToolResultPrefix(message?.Content))
                    continue;

                return IsAssistantRole(message?.Role) && message.ToolCalls is { Count: > 0 };
            }

            return false;
        }

        private static bool HasSyntheticToolResultPrefix(string content)
        {
            if (string.IsNullOrEmpty(content))
                return false;
            return content.StartsWith(
                       "Result of the skill lookup you requested:", StringComparison.Ordinal) ||
                   (content.StartsWith("Result of your ", StringComparison.Ordinal) &&
                    content.IndexOf(" call:", StringComparison.Ordinal) >= 0);
        }

        /// <summary>Trim ordinary conversation history so the prompt plus
        /// generation reserve fits inside the model context. Attached text
        /// documents opt out: silently dropping their leading pages would
        /// produce a deceptively incomplete answer, so a real overflow is
        /// reported instead. Multimodal callers can likewise preserve the complete
        /// prepared input rather than drop leading instructions.</summary>
        public List<int> TruncatePromptToContext(
            ChatSession session,
            List<int> inputTokens,
            int maxTokens,
            out int effectiveMaxTokens,
            string requestId = null,
            bool preserveAllInput = false,
            int executionContextLimit = 0,
            List<int> explicitBreakpoints = null,
            string preservedInputKind = "document",
            ModelBase forModel = null)
        {
            // The request's own model when the caller has it: a switch can unpublish the
            // loaded model while this request prepares, and the request then ends where its
            // cancellation is looked at (SubmitRequest), not here.
            var model = forModel ?? _lifecycle.Model ?? throw new ModelUnloadedException();
            int maxCtx = model.MaxContextLength;
            if (executionContextLimit > 0 && (maxCtx <= 0 || executionContextLimit < maxCtx))
                maxCtx = executionContextLimit;
            int inputCount = inputTokens?.Count ?? 0;

            // Shrink the reserve to the room the prompt leaves. The clamped
            // value is what the engine reserves, so it flows back to the caller
            // for maxNewTokens.
            effectiveMaxTokens = ClampGenerationReserve(maxTokens, inputCount, maxCtx);

            RejectAttachedDocumentOverflow(
                inputCount, effectiveMaxTokens, maxCtx, preserveAllInput, preservedInputKind);
            if (maxCtx <= 0 || inputTokens == null || (long)inputCount + effectiveMaxTokens <= maxCtx)
                return inputTokens;

            int available = maxCtx - effectiveMaxTokens;
            if (available < 1)
            {
                throw new PromptContextOverflowException(
                    $"Prompt ({inputTokens.Count} tokens) exceeds the model's context limit ({maxCtx} tokens). " +
                    "Please shorten the input or reduce attached file size.");
            }

            int trimStart = inputTokens.Count - available;
            trimStart = model.MultimodalInjector.ClampTrimStart(trimStart, requestId);
            int kept = inputTokens.Count - trimStart;
            if (kept < 1)
            {
                throw new PromptContextOverflowException(
                    $"Prompt ({inputTokens.Count} tokens) exceeds the model's context limit ({maxCtx} tokens). " +
                    "Please shorten the input or reduce attached file size.");
            }

            _logger.LogWarning(LogEventIds.PromptTruncated,
                "prompt.truncated from {OriginalTokens} to {KeptTokens} tokens (contextLimit={ContextLimit}, generationReserve={MaxTokens}, sessionId={SessionId})",
                inputTokens.Count, kept, maxCtx, effectiveMaxTokens, session?.Id ?? "(none)");
            model.MultimodalInjector.TrimPreparedPrompt(trimStart, requestId);
            // Recorded turns are NOT cleared here. They are keyed by the history that
            // preceded each turn and spliced only where a later request reproduces it, so
            // dropping this prompt's head invalidates none of them; clearing a shared
            // session's store would also have wiped every other conversation's turns.

            // Dropping the first trimStart tokens renumbers everything that
            // survives, so the breakpoints have to move with it (in place - the
            // caller holds this list and passes it on to the sequence). A
            // breakpoint at or before the cut marked a prefix that no longer
            // exists in the prompt at all and is discarded; if that empties the
            // list the request remains in explicit cache-none mode rather than
            // silently widening the boundary to the whole truncated prompt.
            if (explicitBreakpoints != null && explicitBreakpoints.Count > 0)
            {
                for (int i = explicitBreakpoints.Count - 1; i >= 0; i--)
                {
                    if (explicitBreakpoints[i] <= trimStart)
                        explicitBreakpoints.RemoveAt(i);
                    else
                        explicitBreakpoints[i] -= trimStart;
                }
            }

            return inputTokens.GetRange(trimStart, kept);
        }

        /// <summary>Keep only explicit cache boundaries whose token prefix is
        /// unchanged by multimodal placeholder expansion. An empty, non-null
        /// list is intentional: it means the request explicitly caches no
        /// blocks, rather than falling back to implicit cache-all behavior.</summary>
        internal static void RetainCacheBreakpointsInUnchangedPrefix(
            IReadOnlyList<int> beforeExpansion,
            IReadOnlyList<int> afterExpansion,
            List<int> explicitBreakpoints)
        {
            if (explicitBreakpoints == null) return;

            int beforeCount = beforeExpansion?.Count ?? 0;
            int afterCount = afterExpansion?.Count ?? 0;
            int common = Math.Min(beforeCount, afterCount);
            int unchangedPrefix = 0;
            while (unchangedPrefix < common
                && beforeExpansion![unchangedPrefix] == afterExpansion![unchangedPrefix])
            {
                unchangedPrefix++;
            }

            for (int i = explicitBreakpoints.Count - 1; i >= 0; i--)
            {
                if (explicitBreakpoints[i] > unchangedPrefix)
                    explicitBreakpoints.RemoveAt(i);
            }
        }

        /// <summary>
        /// Clamp a generation reserve to the context room the prompt leaves, so
        /// a large default reserve on a small-context model still admits a short
        /// prompt. The reserve is only ever shrunk, never below 1, and never
        /// when the context length is unknown. A prompt that alone overflows the
        /// context is left for the caller's trim/reject logic.
        /// </summary>
        internal static int ClampGenerationReserve(int requestedReserve, int promptTokenCount, int contextLimit)
        {
            if (contextLimit <= 0)
                return requestedReserve;

            int room = Math.Max(1, contextLimit - promptTokenCount);
            return Math.Min(requestedReserve, room);
        }

        internal static void RejectAttachedDocumentOverflow(
            int promptTokens,
            int maxTokens,
            int modelContextLimit,
            bool preserveAllInput,
            string preservedInputKind = "document")
        {
            if (!preserveAllInput || modelContextLimit <= 0 ||
                (long)promptTokens + maxTokens <= modelContextLimit)
            {
                return;
            }

            if (promptTokens >= modelContextLimit)
            {
                string attachmentGuidance = string.Equals(
                    preservedInputKind, "document", StringComparison.Ordinal)
                    ? "For a large CSV or table, enable code execution so the agent can analyze the complete file with tools; for other documents, attach a shorter document or configure a larger effective context limit."
                    : "Attach less media content or configure a larger effective context limit.";
                throw new PromptContextOverflowException(
                    $"The complete attached {preservedInputKind} makes this prompt require {promptTokens} tokens, " +
                    $"which exceeds the effective model/engine context limit of {modelContextLimit} tokens. No " +
                    $"{preservedInputKind} content was truncated. The maxTokens/reply-length setting controls only " +
                    "generated output and cannot enlarge the context window. " + attachmentGuidance);
            }

            throw new PromptContextOverflowException(
                $"The prompt containing the complete attached {preservedInputKind} requires {promptTokens} prompt " +
                $"tokens plus a {maxTokens}-token generation reserve, but the current model/engine " +
                $"configuration allows {modelContextLimit} context tokens. No {preservedInputKind} content was " +
                "truncated. Reduce the reply length, attach a shorter document, or use a model configured " +
                "for more context.");
        }

        internal static bool HasTextFileAttachments(List<ChatMessage> history)
        {
            if (history == null)
                return false;

            foreach (ChatMessage message in history)
            {
                if (message?.TextFilePaths != null && message.TextFilePaths.Count > 0)
                    return true;

                // API clients may inline /api/upload's textContent without also
                // echoing textFilePaths. Recognize the documented envelopes so
                // those documents receive the same no-silent-truncation contract
                // as the bundled Web UI.
                string content = message?.Content;
                if (!string.IsNullOrEmpty(content) &&
                    content.IndexOf("[End of file]", StringComparison.OrdinalIgnoreCase) >= 0 &&
                    (content.IndexOf("[File:", StringComparison.OrdinalIgnoreCase) >= 0 ||
                     content.IndexOf("[Attached file:", StringComparison.OrdinalIgnoreCase) >= 0))
                {
                    return true;
                }
            }

            return false;
        }

        internal const string DeepSeek41AudioInputError = AudioInputSupport.DeepSeek41Message;

        /// <summary>
        /// The refusal an architecture gives audio input, or null when it can consume
        /// audio (or is not a family the table knows): <see cref="AudioInputSupport"/>,
        /// which every entry point that accepts audio consults before writing an
        /// upload or rendering a prompt (the OpenAI chat and Responses parsers, the
        /// Web UI, this pipeline and the CLI). <paramref name="audioEncoderLoaded"/>
        /// is whether the loaded model carries its optional audio tower (Nemotron-H).
        /// </summary>
        internal static string AudioInputErrorFor(string architecture, bool audioEncoderLoaded = false)
            => AudioInputSupport.UnsupportedReasonFor(architecture, audioEncoderLoaded);

        internal static string UnsupportedAudioInputError(string architecture, List<ChatMessage> history,
            bool audioEncoderLoaded = false)
        {
            string error = AudioInputErrorFor(architecture, audioEncoderLoaded);
            if (error == null || history == null)
                return null;
            foreach (ChatMessage message in history)
                if (message?.AudioPaths is { Count: > 0 })
                    return error;
            return null;
        }

        private static bool RequiresMultimodalPreparation(List<ChatMessage> history)
        {
            if (history == null) return false;
            foreach (var m in history)
            {
                if (m == null) continue;
                if (m.ImagePaths != null && m.ImagePaths.Count > 0) return true;
                if (m.AudioPaths != null && m.AudioPaths.Count > 0) return true;
                if (m.VideoFilePaths != null && m.VideoFilePaths.Count > 0) return true;
                // A past spoken reply: its frames' rows go in through the expander.
                if (m.SpeechFrames != null && m.SpeechFrames.Count > 0) return true;
            }
            return false;
        }

        internal static bool HasImageAttachments(List<ChatMessage> history)
        {
            if (history == null) return false;
            foreach (ChatMessage message in history)
            {
                if (message?.ImagePaths is { Count: > 0 } || message?.VideoFilePaths is { Count: > 0 })
                    return true;
            }
            return false;
        }

        /// <param name="OriginalPromptTokens">The prepared prompt before compaction, media expanded.</param>
        /// <param name="FinalPromptTokens">The prepared prompt after it, media expanded.</param>
        /// <param name="ElidedMedia">Earlier images, videos and recordings that became a note.</param>
        /// <param name="RemovedMessages">Messages of completed turns removed whole.</param>
        /// <param name="ProtectedTokens">The protected prompt, media expanded (0 when unmeasured).</param>
        /// <param name="PromptLimit">The prompt budget the result was fitted to, media expanded.</param>
        internal readonly record struct MediaHistoryWindow(
            List<ChatMessage> History,
            int OriginalPromptTokens,
            int FinalPromptTokens,
            int ElidedMedia,
            int RemovedMessages,
            int ProtectedTokens,
            int PromptLimit);

        /// <summary>
        /// Fit a prepared multimodal prompt whose media expansion overflowed the preferred
        /// reply reserve: the reply shares room with completed turns as in the text pass
        /// (<see cref="AdaptivePromptLimit"/>), then the OLDEST earlier pictures and
        /// recordings, one at a time, each become a note in its message
        /// (<see cref="ChatHistoryPreparer.WithMediaReplacedByNote"/>), as few as fit, and
        /// only when every earlier picture and recording is gone are complete old turns
        /// removed. The latest request's own media is never touched.
        ///
        /// <para>
        /// One at a time, in conversation order (<see cref="EarlierMediaItems"/>): a message
        /// with three photos loses its first and keeps the other two when that is enough. A
        /// video is one item -- its frames are one recording, and half a video is not a
        /// smaller video. What goes is always the shortest leading run of that order that
        /// fits, so the same conversation and window give the same prompt on every turn, and
        /// an earlier item is never kept while a later one is noted.
        /// </para>
        ///
        /// <para>
        /// Removing whole turns first lost the words with the pixels: in an image chat
        /// the photo is in the first user message, so the first follow-up that overflowed
        /// dropped the question about it AND the model's answer, and the next one was
        /// answered about nothing. The answer is usually what the conversation needs from
        /// an old image; a note keeps it and tells the model the picture is no longer
        /// shown, rather than letting it describe pixels it cannot see.
        /// </para>
        /// <para>
        /// Exact, not estimated: <paramref name="countExpandedPromptTokens"/> prepares a
        /// candidate (the encoder's cache answers for media already encoded), and the
        /// protected prompt is charged only the expansion of the media it keeps -- measured
        /// on the candidate with every earlier item elided, when the decision depends on
        /// it (a prompt that fits as it is does not). Because removed turns then hold
        /// no media, their removal changes the expansion by nothing, which is why no
        /// second recovery pass is needed. Pure apart from the two counters, so the policy
        /// is tested without an encoder.
        /// </para>
        /// </summary>
        /// <param name="countPromptTokens">The rendered prompt, media unexpanded.</param>
        /// <param name="countExpandedPromptTokens">The prepared prompt, media expanded.</param>
        /// <param name="stagedNames">Each upload to the name the code tools stage it under, when
        /// the request offers them (<see cref="ChatTurnContext.StagedAttachmentNames"/>): the
        /// notes name a file the way the conversation's own attachment notes do.</param>
        internal static MediaHistoryWindow CompactMediaHistoryForContext(
            List<ChatMessage> history,
            int unexpandedPromptTokens,
            int expandedPromptTokens,
            int contextLimit,
            int requestedGenerationTokens,
            Func<List<ChatMessage>, int> countPromptTokens,
            Func<List<ChatMessage>, int> countExpandedPromptTokens,
            IReadOnlyDictionary<string, string> stagedNames = null)
        {
            if (history == null)
                throw new ArgumentNullException(nameof(history));
            if (countPromptTokens == null)
                throw new ArgumentNullException(nameof(countPromptTokens));
            if (countExpandedPromptTokens == null)
                throw new ArgumentNullException(nameof(countExpandedPromptTokens));

            int preferredLimit = contextLimit > 1
                ? contextLimit - HistoryCompactionReserve(requestedGenerationTokens, contextLimit)
                : 0;
            var unchanged = new MediaHistoryWindow(history, expandedPromptTokens, expandedPromptTokens,
                ElidedMedia: 0, RemovedMessages: 0, ProtectedTokens: 0, preferredLimit);
            if (preferredLimit <= 0 || expandedPromptTokens <= preferredLimit)
                return unchanged;

            var counted = new List<(List<ChatMessage> Messages, int Tokens)>();
            List<EarlierMedia> earlier = EarlierMediaItems(history);
            Candidate asIs = new(history, unexpandedPromptTokens, expandedPromptTokens);
            // The expansion the protected prompt keeps: all of it when nothing earlier can
            // go, none when only earlier messages carry media, else that of the candidate
            // with every earlier item elided -- measured only when it matters (below).
            int protectedOverhead = earlier.Count == 0 ? asIs.Overhead : 0;
            Candidate? allElided = null;
            if (earlier.Count > 0 && HasMediaOutside(history, earlier))
            {
                // Measuring it prepares another prompt, and then this one again: two renders
                // and two media preparations on every image turn of a phone, whose shared
                // prompt alone is past the preferred budget. It lies between none and all of
                // this prompt's expansion, and a prompt that fits at both ends fits at every
                // point between: a larger protected prompt leaves the reply less room and
                // completed turns more (AdaptivePromptLimit), and holds the active request's
                // older rounds to less. So an image turn that fits as it is prepares nothing.
                protectedOverhead = 0;
                ContextHistoryWindow least = Fit(asIs);
                protectedOverhead = asIs.Overhead;
                ContextHistoryWindow most = Fit(asIs);
                if (least.RemovedMessages == 0 && most.RemovedMessages == 0)
                    return unchanged with { PromptLimit = least.PromptLimit + asIs.Overhead };
                allElided = Measure(ElideEarlierMedia(history, earlier, earlier.Count, stagedNames));
                protectedOverhead = allElided.Value.Overhead;
            }

            // Whether a candidate keeps every completed turn is what decides; older rounds of
            // the active request go by the preferred budget alone (CompactHistoryForContext),
            // the same with or without earlier pictures, which are in completed turns.
            ContextHistoryWindow window = Fit(asIs);
            if (window.RemovedTurnMessages == 0)
                return Kept(asIs, window, elidedItems: 0);

            Candidate removalBase = asIs;
            int elided = 0;
            if (earlier.Count > 0)
            {
                Candidate all = allElided ?? Measure(ElideEarlierMedia(history, earlier, earlier.Count, stagedNames));
                ContextHistoryWindow allWindow = Fit(all);
                if (allWindow.RemovedTurnMessages == 0)
                {
                    // The fewest oldest items whose removal makes every turn fit.
                    Candidate best = all;
                    ContextHistoryWindow bestWindow = allWindow;
                    int bestCount = earlier.Count;
                    int low = 1, high = earlier.Count - 1;
                    while (low <= high)
                    {
                        int middle = low + ((high - low) / 2);
                        Candidate candidate = Measure(ElideEarlierMedia(history, earlier, middle, stagedNames));
                        ContextHistoryWindow candidateWindow = Fit(candidate);
                        if (candidateWindow.RemovedTurnMessages == 0)
                        {
                            best = candidate;
                            bestWindow = candidateWindow;
                            bestCount = middle;
                            high = middle - 1;
                        }
                        else
                        {
                            low = middle + 1;
                        }
                    }
                    return Kept(best, bestWindow, bestCount);
                }
                removalBase = all;
                window = allWindow;
                elided = earlier.Count;
            }

            // Removed turns hold no media now, so the expansion of what is kept is exact.
            int finalExpanded = window.FinalPromptTokens + removalBase.Overhead;
            if (finalExpanded > contextLimit - 1)
                return unchanged;   // not even the protected prompt fits: reported with the complete input
            return new MediaHistoryWindow(window.History, expandedPromptTokens, finalExpanded, elided,
                window.RemovedMessages, Expanded(window.ProtectedTokens), window.PromptLimit + removalBase.Overhead);

            Candidate Measure(List<ChatMessage> candidate) =>
                new(candidate, Count(candidate), countExpandedPromptTokens(candidate));

            // A candidate that keeps every completed turn, less any older rounds `fitted` let go.
            MediaHistoryWindow Kept(Candidate candidate, ContextHistoryWindow fitted, int elidedItems) =>
                new(fitted.RemovedMessages == 0 ? candidate.History : fitted.History, expandedPromptTokens,
                    fitted.RemovedMessages == 0 ? candidate.Expanded : fitted.FinalPromptTokens + candidate.Overhead,
                    elidedItems, fitted.RemovedMessages, Expanded(fitted.ProtectedTokens), fitted.PromptLimit + candidate.Overhead);

            // Completed turns fitted with the reply sharing the room the protected prompt
            // (its own media expanded) leaves; counts stay unexpanded, so every limit is the
            // expanded one less the expansion of what it is compared with: a candidate's
            // own, or the protected prompt's.
            ContextHistoryWindow Fit(Candidate candidate) =>
                CompactHistoryForContext(candidate.History, candidate.Unexpanded,
                    Math.Max(1, preferredLimit - candidate.Overhead), Count,
                    protectedTokens => AdaptivePromptLimit(contextLimit, requestedGenerationTokens,
                        protectedTokens + protectedOverhead) - candidate.Overhead,
                    Math.Max(1, preferredLimit - protectedOverhead));

            // A candidate is often counted for more than one budget (both ends above, and
            // each fit measures its protected prompt): each is rendered once. Compaction
            // never edits a message, so the same messages in the same order are the same prompt.
            int Count(List<ChatMessage> candidate)
            {
                foreach ((List<ChatMessage> messages, int tokens) in counted)
                {
                    if (SameMessages(messages, candidate))
                        return tokens;
                }
                int count = countPromptTokens(candidate);
                counted.Add((candidate, count));
                return count;
            }

            static bool SameMessages(List<ChatMessage> a, List<ChatMessage> b)
            {
                if (a.Count != b.Count)
                    return false;
                for (int i = 0; i < a.Count; i++)
                {
                    if (!ReferenceEquals(a[i], b[i]))
                        return false;
                }
                return true;
            }

            int Expanded(int protectedTokens) => protectedTokens > 0 ? protectedTokens + protectedOverhead : 0;
        }

        private readonly record struct Candidate(List<ChatMessage> History, int Unexpanded, int Expanded)
        {
            internal int Overhead => Math.Max(0, Expanded - Unexpanded);
        }

        /// <summary>One earlier picture, video or recording that can give way to a note: the
        /// message it is in, and how many of that message's images (a video's frames, all of
        /// them) and recordings it is.</summary>
        internal readonly record struct EarlierMedia(int Message, int Images, int Audio);

        /// <summary>
        /// The images, videos and recordings of completed turns -- before the latest genuine
        /// user request, instructions excluded -- oldest first: message by message, and in a
        /// message its images in order, then its recordings. The latest request's media and
        /// any instruction's are not among them.
        /// </summary>
        internal static List<EarlierMedia> EarlierMediaItems(List<ChatMessage> history)
        {
            var items = new List<EarlierMedia>();
            if (history == null)
                return items;
            int latestUser = -1;
            for (int i = history.Count - 1; i >= 0; i--)
            {
                if (IsGenuineUserMessage(history, i))
                {
                    latestUser = i;
                    break;
                }
            }
            for (int i = 0; i < latestUser; i++)
            {
                ChatMessage message = history[i];
                if (IsInstructionRole(message?.Role) || !ChatHistoryPreparer.HasMultimodalContent(message))
                    continue;
                int images = message.ImagePaths?.Count ?? 0;
                if (message.IsVideo && (images > 0 || message.VideoFilePaths is { Count: > 0 }))
                    items.Add(new EarlierMedia(i, Math.Max(1, images), 0));
                else
                    for (int k = 0; k < images; k++)
                        items.Add(new EarlierMedia(i, 1, 0));
                for (int k = 0; k < (message.AudioPaths?.Count ?? 0); k++)
                    items.Add(new EarlierMedia(i, 0, 1));
            }
            return items;
        }

        /// <summary>The history with the first <paramref name="count"/> of
        /// <paramref name="earlier"/> replaced by a note. The caller's list is not changed.</summary>
        internal static List<ChatMessage> ElideEarlierMedia(List<ChatMessage> history, List<EarlierMedia> earlier, int count,
            IReadOnlyDictionary<string, string> stagedNames = null)
        {
            var elided = new List<ChatMessage>(history);
            count = Math.Min(count, earlier.Count);
            for (int k = 0; k < count;)
            {
                // A message's items are adjacent and in its own order, so the first `count`
                // cover a leading run of its images and of its recordings.
                int message = earlier[k].Message, images = 0, audio = 0;
                for (; k < count && earlier[k].Message == message; k++)
                {
                    images += earlier[k].Images;
                    audio += earlier[k].Audio;
                }
                elided[message] = ChatHistoryPreparer.WithMediaReplacedByNote(history[message], images, audio, stagedNames);
            }
            return elided;
        }

        private static bool HasMediaOutside(List<ChatMessage> history, List<EarlierMedia> earlier)
        {
            for (int i = 0; i < history.Count; i++)
            {
                if (!earlier.Exists(item => item.Message == i) && ChatHistoryPreparer.HasMultimodalContent(history[i]))
                    return true;
            }
            return false;
        }

        /// <summary>True when the thinking budget applies to this request: thinking was asked
        /// for, or the family's prompt opens the block regardless (GLM-5.3-Flash), or this
        /// checkpoint's <paramref name="chatTemplate"/> does (Qwen3's Thinking releases).</summary>
        internal static bool ReasonsWhetherAsked(string architecture, bool enableThinking, string chatTemplate = null)
            => enableThinking || ChatProtocolRegistry.For(architecture)?.ReasonsUnasked(chatTemplate) == true;

        /// <summary>
        /// Find the length of the longest prefix of the byte buffer that forms valid UTF-8.
        /// Strips any trailing incomplete multi-byte sequence.
        /// </summary>
        /// <summary>
        /// How many tokens of THINKING a turn may spend before it is stopped, or 0 for
        /// no cap.
        ///
        /// <para>
        /// Default: three quarters of the turn's allowance. Families supporting a
        /// trained budget-end token continue with the remaining answer allowance;
        /// other families retain the existing explained hard stop.
        /// The shape of the failure this prevents is not "the model thought a bit
        /// too long" — it is "the model thought until there was nothing left and returned
        /// an empty string", which reads to a user as the server being broken. A model
        /// that closes its thinking before the cap never notices this exists.
        /// </para>
        /// <para>
        /// TS_THINKING_BUDGET overrides: a token count, or 0 to disable the cap entirely
        /// for a deployment that would rather have long reasoning than a guaranteed answer.
        /// </para>
        /// <para>
        /// An <paramref name="openEnded"/> turn (no output limit from the request or the host: the context window bounds it)
        /// has no such budget, only <paramref name="turnLimit"/> where the request names one (an Anthropic
        /// <c>thinking.budget_tokens</c>) and TS_THINKING_BUDGET. Three quarters of the old 20,000-token default capped
        /// Qwen4-35B-A3B's thinking at 15,000 tokens where llama.cpp has no limit; the repetition guard and the reasoning loop
        /// detector still end a reasoning block that loops.
        /// </para>
        /// </summary>
        internal static int ThinkingBudgetFor(int maxTokens, bool enableThinking, int? turnLimit = null, bool openEnded = false)
        {
            if (!enableThinking || maxTokens <= 0)
                return 0;

            string configured = Environment.GetEnvironmentVariable("TS_THINKING_BUDGET");
            if (!string.IsNullOrWhiteSpace(configured)
                && int.TryParse(configured, NumberStyles.Integer, CultureInfo.InvariantCulture, out int explicitBudget))
            {
                return explicitBudget > 0 ? explicitBudget : 0;
            }

            if (openEnded)
                return turnLimit is > 0 ? turnLimit.Value : 0;

            // Small allowances are left alone: capping a 200-token turn at 150 would fire
            // on ordinary short reasoning.
            if (maxTokens < 512)
                return 0;

            int budget = (int)(maxTokens * 0.75);
            return turnLimit is > 0 ? Math.Min(budget, turnLimit.Value) : budget;
        }

        /// <summary>
        /// Cap for a reasoning channel the model opens although the request turned
        /// thinking OFF (families declaring <see cref="ChatProtocol.ThinkingBudgetOpenToken"/>).
        /// That channel never reaches the client, so every token in it is latency nobody
        /// asked for, and a model that stays in it until <c>max_tokens</c> returns an empty
        /// answer - Gemma 4 E4B did exactly that on the final turn of a tool workflow
        /// (256 tokens of thought, content empty). A short, closed thought still lets it
        /// answer: measured on E4B (Metal, Q8_0) the channel closed at the first line break
        /// past 16, 32, 48 or 64 tokens was followed by the correct result every time,
        /// while closing at exactly 16 or 64 tokens - mid-sentence - produced leaked
        /// reasoning and a tool call. A quarter of the allowance, at most 64 tokens;
        /// <c>TS_THINKING_BUDGET=0</c> disables it together with the thinking cap.
        /// </summary>
        internal static int UnrequestedThinkingBudgetFor(int maxTokens)
        {
            if (maxTokens <= 0)
                return 0;
            string configured = Environment.GetEnvironmentVariable("TS_THINKING_BUDGET");
            if (!string.IsNullOrWhiteSpace(configured)
                && int.TryParse(configured, NumberStyles.Integer, CultureInfo.InvariantCulture, out int explicitBudget)
                && explicitBudget <= 0)
                return 0;
            return Math.Clamp(maxTokens / 4, 1, MaxUnrequestedThinkingTokens);
        }

        internal const int MaxUnrequestedThinkingTokens = 64;

        /// <summary>
        /// Holds a reply that may call <paramref name="tools"/> to a call it opens (<see cref="QwenXmlToolGrammar.OnDemand"/>,
        /// <see cref="Mistral5ToolGrammar.OnDemand"/>), where the family's calls have such a grammar. Qwen4 ends some replies
        /// inside their call, with nothing wrong but the choice between two close tokens, and the call was lost; Mistral 5
        /// makes several calls where the request allows one. Every route and every round of the host's own
        /// tool loop comes through here with the tools its prompt shows. A grammar the caller installed (a required or a
        /// named tool, a response format) stands.
        /// </summary>
        internal static SamplingConfig WithToolCallGrammar(SamplingConfig config, ITokenizer tokenizer, string architecture,
            string template, List<ToolFunction> tools, bool thinking, ILogger logger)
        {
            if (config.Grammar != null || tools is not { Count: > 0 } || tokenizer == null)
                return config;
            bool qwenXml = QwenXmlToolGrammar.AppliesTo(architecture, template);
            if (!qwenXml && !Mistral5ToolGrammar.AppliesTo(architecture))
                return config;
            SamplingConfig result = config.Clone();   // the caller's may serve other requests
            void Declined(string reason) => logger.LogWarning(LogEventIds.RequestContentDropped,
                "Tool calls are not held to their schemas for a request with {Tools} tools, and a call the model breaks off is lost: {Reason}",
                tools.Count, reason);
            result.Grammar = qwenXml ? QwenXmlToolGrammar.OnDemand(tools, tokenizer, thinking, config.ParallelToolCalls, Declined)
                : Mistral5ToolGrammar.OnDemand(tools, tokenizer, config.ParallelToolCalls, Declined);
            return result;
        }

        internal static SamplingConfig WithThinkingBudget(SamplingConfig config, ITokenizer tokenizer,
            string architecture, int tokenBudget, out bool installed,
            bool enableThinking = true, IReadOnlyList<int> promptTokens = null, string generationSuffix = null,
            bool toolsAvailable = false)
        {
            installed = false;
            var protocol = ChatProtocolRegistry.For(architecture);
            string transition = toolsAvailable ? protocol?.ThinkingBudgetToolTransitionText
                : protocol?.ThinkingBudgetTransitionText;
            if (transition != null && tokenBudget > 0
                && tokenizer != null && config.Grammar?.IsActive != true)
            {
                // Do not treat literal spellings as protocol tokens. Unsupported or
                // EOS framing retains the existing parser-based hard-stop fallback.
                if (TryTokenizeThinkingTransition(tokenizer, transition, out var ids))
                {
                    SamplingConfig messageConfig = config.Clone();
                    messageConfig.Grammar = config.Grammar?.Fork();
                    messageConfig.ThinkingBudget = null;
                    messageConfig.MessageThinkingBudget = new MessageThinkingTokenBudget(tokenBudget, tokenizer,
                        architecture, generationSuffix, ids);
                    installed = true;
                    return messageConfig;
                }
            }
            string end = protocol?.ThinkingBudgetEndToken;
            if (end == null || tokenizer == null || config.Grammar?.IsActive == true)
                return config;
            int id = TrainedSingleToken(tokenizer, end);
            if (id < 0)
                return config;

            int openId = -1;
            bool openAtStart = true;
            bool suppressUnopenedEnd = false;
            if (protocol.ThinkingBudgetOpenToken != null)
            {
                openId = TrainedSingleToken(tokenizer, protocol.ThinkingBudgetOpenToken);
                if (openId < 0 || openId == id)
                    return config;
                openAtStart = PromptLeavesChannelOpen(promptTokens, openId, id);
                suppressUnopenedEnd = !enableThinking && !openAtStart
                    && PromptEndsWith(tokenizer, promptTokens, protocol.SuppressUnopenedThinkingEndAfter);
            }
            else if (!enableThinking)
            {
                // A family whose channel only the prompt opens has nothing to cap when
                // thinking is off: its prompt closed the channel, and the reply is the answer.
                return config;
            }

            // A requested channel with no cap (TS_THINKING_BUDGET=0, a reply under 512
            // tokens) still gets the policy, with no limit: it is what lets a loop or a stop
            // inside the reasoning close the channel instead of ending the turn answerless.
            if (tokenBudget <= 0 && !suppressUnopenedEnd && !enableThinking)
                return config;
            // The caller's config can be shared by requests. Only this request
            // gets the immutable budget policy and an independent grammar position.
            // OpenAI creates a fresh constraint, but direct ModelService callers
            // may reuse one delayed-grammar config across concurrent requests.
            SamplingConfig result = config.Clone();
            result.Grammar = config.Grammar?.Fork();
            result.MessageThinkingBudget = null;
            // A channel the request did not ask for closes at a line break (see
            // ThinkingTokenBudget.CloseAtBoundary); a requested one keeps its exact budget.
            Func<int, bool> boundary = enableThinking ? null : EndsLine(tokenizer);
            result.ThinkingBudget = new ThinkingTokenBudget(tokenBudget > 0 ? tokenBudget : int.MaxValue, id,
                closeOnRepetition: true, openTokenId: openId, openAtStart: openAtStart,
                suppressUnopenedEnd: suppressUnopenedEnd, closeAtBoundary: boundary,
                closingTokenIds: enableThinking ? ClosingTextTokens(tokenizer, protocol.ThinkingBudgetClosingText, id) : null,
                closeOnStop: tokenizer.IsEos);
            installed = true;
            return result;
        }

        private static bool TryTokenizeThinkingTransition(ITokenizer tokenizer, string transition, out List<int> ids)
        {
            ids = null;
            try
            {
                int end = TrainedSingleToken(tokenizer, "<|eom|>");
                int start = TrainedSingleToken(tokenizer, "<|start|>");
                int message = TrainedSingleToken(tokenizer, "<|message|>");
                if (end < 0 || start < 0 || message < 0) return false;
                var encoded = tokenizer.Encode(transition, addSpecial: false);
                if (encoded == null || encoded.Count is < 3 or > 128
                    || encoded[0] != end || encoded[1] != start
                    || (transition.EndsWith("<|message|>", StringComparison.Ordinal) && encoded[^1] != message)
                    || encoded.Any(id => id < 0 || id >= tokenizer.VocabSize || tokenizer.IsEos(id))
                    || !string.Equals(tokenizer.Decode(encoded), transition, StringComparison.Ordinal)) return false;
                ids = encoded;
                return true;
            }
            catch (Exception error) when (error is not OutOfMemoryException and not StackOverflowException) { return false; }
        }

        private static Func<int, bool> EndsLine(ITokenizer tokenizer) => token =>
        {
            try
            {
                return tokenizer.Decode(new List<int> { token }).EndsWith('\n');
            }
            catch (Exception)
            {
                return false;
            }
        };

        /// <summary>The family's hand-over text as plain tokens, or null (a bare close) when
        /// it has none or a token would not be ordinary output.</summary>
        private static int[] ClosingTextTokens(ITokenizer tokenizer, string text, int endId)
        {
            if (string.IsNullOrEmpty(text))
                return null;
            List<int> ids;
            try { ids = tokenizer.Encode(text, addSpecial: false); }
            catch (Exception) { return null; }
            if (ids == null || ids.Count == 0)
                return null;
            foreach (int t in ids)
                if (t < 0 || t >= tokenizer.VocabSize || t == endId || tokenizer.IsEos(t))
                    return null;
            return ids.ToArray();
        }

        /// <summary>
        /// The close of the reasoning, for a reply whose prompt has closed it, on a model that reasons while it speaks; null otherwise. Such a
        /// model writes a reply from inside its reasoning as well, and at times took an ordinary one for that: it gave the answer, closed the
        /// reasoning and gave the answer again (2 of 135 replies of Sophon-Realtime v2 to a chat with a host's tools), and who listens has heard
        /// the first by then.
        /// </summary>
        internal static IReadOnlyList<int> NeverClosesAgain(object model, ITokenizer tokenizer, IReadOnlyList<int> promptTokens)
        {
            if ((model as TensorSharp.Models.Audio.ISpokenThoughtModel)?.SpokenThought is not { Opening: { } opening, ClosingToken: { } closing }) return null;
            int open = TrainedSingleToken(tokenizer, opening.Trim()), close = TrainedSingleToken(tokenizer, closing);
            // (The template puts a line break after it, a host at times the first words of the reply.)
            for (int i = promptTokens.Count - 1; close >= 0 && i >= Math.Max(0, promptTokens.Count - 64) && promptTokens[i] != open; i--)
                if (promptTokens[i] == close) return new[] { close };
            return null;
        }

        internal static int TrainedSingleToken(ITokenizer tokenizer, string text)
        {
            int id = tokenizer.LookupToken(text);
            return id < 0 || id >= tokenizer.VocabSize || tokenizer.Vocab[id] != text || tokenizer.IsEos(id) ? -1 : id;
        }

        /// <summary>The prompt's tail opens a channel it does not close (Gemma 4 primes
        /// <c>&lt;|channel&gt;thought\n</c> after a tool result with thinking on).</summary>
        internal static bool PromptLeavesChannelOpen(IReadOnlyList<int> promptTokens, int openId, int endId)
        {
            if (promptTokens == null)
                return false;
            int stop = Math.Max(0, promptTokens.Count - 64);
            for (int i = promptTokens.Count - 1; i >= stop; i--)
            {
                if (promptTokens[i] == endId) return false;
                if (promptTokens[i] == openId) return true;
            }
            return false;
        }

        private static bool PromptEndsWith(ITokenizer tokenizer, IReadOnlyList<int> promptTokens, IReadOnlyList<string> markers)
        {
            if (markers == null || promptTokens == null || promptTokens.Count == 0)
                return false;
            try
            {
                int take = Math.Min(promptTokens.Count, 16);
                var tail = new List<int>(take);
                for (int i = promptTokens.Count - take; i < promptTokens.Count; i++)
                    tail.Add(promptTokens[i]);
                string text = tokenizer.Decode(tail).TrimEnd();
                return markers.Any(marker => text.EndsWith(marker, StringComparison.Ordinal));
            }
            catch (Exception)
            {
                return false;
            }
        }

        private static int FindValidUtf8Length(List<byte> bytes)
        {
            int len = bytes.Count;
            if (len == 0) return 0;

            for (int i = 1; i <= Math.Min(4, len); i++)
            {
                byte b = bytes[len - i];
                if ((b & 0x80) == 0) return len;
                if ((b & 0xE0) == 0xC0) return (i >= 2) ? len : len - i;
                if ((b & 0xF0) == 0xE0) return (i >= 3) ? len : len - i;
                if ((b & 0xF8) == 0xF0) return (i >= 4) ? len : len - i;
                if ((b & 0xC0) == 0x80) continue;
                return len;
            }
            return len;
        }
    }
}
