// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Agents;
using TensorSharp.AgentHost.CodeExec;
using TensorSharp.AgentHost.Skills;
using TensorSharp.AgentHost.Knowledge;
using TensorSharp.Knowledge;
using TensorSharp.Runtime.Telemetry;
using TensorSharp.Server.Knowledge;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Realtime;
using TensorSharp.Server.RequestParsers;
using TensorSharp.Server.ResponseSerializers;
using TensorSharp.Server.Responses;
using TensorSharp.Server.Skills;

namespace TensorSharp.Chat
{
    /// <summary>
    /// What one video generation produced: the download URLs the Web UI shows, the
    /// file on disk (so a transport that wants to inline the bytes can read it) and
    /// the geometry the reply reports. <see cref="AudioMuxed"/> is true when the
    /// soundtrack is also inside the MP4, not only in the sidecar at <see cref="AudioUrl"/>.
    /// </summary>
    public sealed record VideoGenerationResult(
        string Url,
        string AudioUrl,
        string OutputPath,
        int Width,
        int Height,
        int Frames,
        int Fps,
        long Seed,
        string Codec,
        double ElapsedSeconds,
        bool AudioMuxed = false,
        string LastFramePath = null);

    /// <summary>
    /// The Web UI's request handlers with the transport taken out: queue status,
    /// session lifecycle, model state and reload, file upload, Qwen-Image-2.1 image
    /// generation and editing, video generation, and the chat stream — every reply
    /// is the JSON payload object the browser expects (built with
    /// <see cref="WebUiSseEvents"/> where it is a stream frame), every refusal is a
    /// <see cref="WebUiRequestRejectedException"/> carrying the status code, and every
    /// stream is an <see cref="IAsyncEnumerable{T}"/> of frames.
    ///
    /// <para>
    /// This exists so that TensorSharp.Server (ASP.NET Core: <c>HttpContext</c> in,
    /// SSE out), an in-process loopback server inside an app, and a native view model
    /// drive ONE implementation of the contract instead of three drifting copies. The
    /// ASP.NET adapter that used to hold this code is now a few lines per route: read
    /// the body, call here, write status + JSON or <c>data:</c> frames. The wire
    /// contract — property names, frame order, status codes — is unchanged.
    /// </para>
    /// <para>
    /// The service owns NO state of its own beyond the two static locks that
    /// serialise image edits and video generations against models that are not
    /// thread-safe; everything else is injected, so one instance serves every request
    /// and is trivially faked in tests. A host that offers no code execution passes
    /// null for the runner, the workspace manager and the artifact store, and the
    /// skills plan simply never offers the shell tool.
    /// </para>
    /// </summary>
    public sealed partial class WebUiChatService
    {
        /// <summary>
        /// Route prefix baked into the download URLs of files a shell command or a skill
        /// script produced (<c>skill_step.files[].url</c>). The Server's artifact route
        /// uses the same string; a host that serves artifacts elsewhere passes its own.
        /// </summary>
        public const string DefaultArtifactUriPrefix = "/api/code/artifacts";

        // A share is prepared on a phone before the model sees it. Reading hundreds of
        // PDF pages (or materialising a very large scanned PDF for page-image recovery)
        // is neither useful for one prompt nor safe under iOS memory pressure.
        private const int SharedPdfMaxPages = 32;
        private const long SharedScannedPdfMaxBytes = 32L * 1024 * 1024;

        private readonly ModelService _svc;
        private readonly SessionManager _sessions;
        private readonly ServerHostingOptions _options;
        private readonly UploadStoragePolicy _uploads;
        private readonly SkillRegistry _skills;
        private readonly ICodeRunner _codeRunner;
        private readonly SessionWorkspaceManager _workspaces;
        private readonly CodeArtifactStore _codeArtifacts;
        private readonly ILoggerFactory _loggerFactory;
        private readonly string _artifactUriPrefix;
        private readonly Func<IReadOnlyList<ChatMessage>, IReadOnlyList<string>?, SkillRegistry, WebUiSkillRoute?>? _skillRouter;
        // UploadAsync's public response intentionally stays the Web UI's existing
        // anonymous JSON shape. This side table adds transactional ownership without
        // changing that wire contract, so a multi-file share can roll back files it
        // already uploaded when a later one hits a transient quota/I/O failure.
        private readonly ConditionalWeakTable<object, StoredUploadState> _storedUploads = new();

        private sealed class StoredUploadState
        {
            public StoredUploadState(IEnumerable<StoredUploadFile> files) => Files = files.ToList();
            public List<StoredUploadFile> Files { get; }
        }

        private sealed class StoredUploadFile
        {
            public StoredUploadFile(string path, long accountedBytes)
            {
                Path = path;
                AccountedBytes = accountedBytes;
            }
            public string Path { get; }
            public long AccountedBytes { get; }
            public bool Released { get; set; }
        }

        /// <summary>
        /// Construct the generic Web UI service without host-specific intent routing.
        /// Keep this exact signature for already-compiled TensorSharp.Chat consumers;
        /// optional parameters provide source compatibility, not binary compatibility.
        /// </summary>
        public WebUiChatService(
            ModelService svc,
            SessionManager sessions,
            ServerHostingOptions options,
            UploadStoragePolicy uploads,
            SkillRegistry skills,
            ICodeRunner? codeRunner,
            SessionWorkspaceManager? workspaces,
            CodeArtifactStore? codeArtifacts,
            ILoggerFactory loggerFactory,
            string artifactUriPrefix = DefaultArtifactUriPrefix)
            : this(
                svc, sessions, options, uploads, skills, codeRunner, workspaces,
                codeArtifacts, loggerFactory, artifactUriPrefix, skillRouter: null)
        {
        }

        /// <summary>Construct a host service with an explicit narrow intent router.</summary>
        public WebUiChatService(
            ModelService svc,
            SessionManager sessions,
            ServerHostingOptions options,
            UploadStoragePolicy uploads,
            SkillRegistry skills,
            ICodeRunner? codeRunner,
            SessionWorkspaceManager? workspaces,
            CodeArtifactStore? codeArtifacts,
            ILoggerFactory loggerFactory,
            string artifactUriPrefix,
            Func<IReadOnlyList<ChatMessage>, IReadOnlyList<string>?, SkillRegistry, WebUiSkillRoute?>? skillRouter)
        {
            _svc = svc ?? throw new ArgumentNullException(nameof(svc));
            _sessions = sessions ?? throw new ArgumentNullException(nameof(sessions));
            _options = options ?? throw new ArgumentNullException(nameof(options));
            _uploads = uploads ?? throw new ArgumentNullException(nameof(uploads));
            _skills = skills ?? throw new ArgumentNullException(nameof(skills));
            _codeRunner = codeRunner;
            _workspaces = workspaces;
            _codeArtifacts = codeArtifacts;
            _loggerFactory = loggerFactory ?? throw new ArgumentNullException(nameof(loggerFactory));
            _artifactUriPrefix = string.IsNullOrWhiteSpace(artifactUriPrefix) ? DefaultArtifactUriPrefix : artifactUriPrefix;
            _skillRouter = skillRouter;
            // Read only when metrics are collected, so a request pays nothing for them. A server
            // has one service; a later instance (a test) takes the owner name over, and the
            // registrations last as long as the process.
            TensorSharpMetrics.RegisterMediaGenerationCounter(MediaMetricsOwner, () => _media.Active);
            TensorSharpMetrics.RegisterVideoQueueCounter(MediaMetricsOwner, () => Volatile.Read(ref _videoGenWaiting));
        }

        /// <summary>
        /// Raised once per accepted <see cref="ChatStreamAsync"/> request — after every
        /// preflight rejection has passed and before the first frame — with the session
        /// the turn runs in and the request body as received. A host that persists
        /// conversations (the iOS app keeps its transcripts server-side, because the
        /// Web UI page itself holds history only in memory) records the turn here.
        /// Never raised for a rejected request. An exception thrown by the handler
        /// fails the request; the host owns that decision.
        /// </summary>
        public Action<string, JsonElement> OnChatRequest { get; set; }

        /// <summary>Optional personal library. Each request must explicitly select collections before retrieval or tools can access it.</summary>
        public KnowledgeStore Knowledge { get; set; }

        /// <summary>
        /// Optional host-owned lease acquired near the start of a chat request, before
        /// attachment paths or bytes are read, and disposed when that request ends or is
        /// refused. TensorAgent uses it to make sending a durable shared draft atomic
        /// with explicitly discarding that draft. A callback may throw a
        /// <see cref="WebUiRequestRejectedException"/> to reject a stale/racing request.
        /// </summary>
        public Func<JsonElement, IDisposable> AcquireChatRequestLease { get; set; }

        /// <summary>
        /// The session's persistent execution workspace, or null when the feature is
        /// off or the session is the shared default (stateless API clients all pass
        /// through that one, and they must not see each other's files).
        /// </summary>
        private SessionWorkspace WorkspaceFor(ChatSession session) =>
            _workspaces != null && session != null
            && !string.Equals(session.Id, SessionManager.DefaultSessionId, StringComparison.Ordinal)
                ? _workspaces.GetOrCreate(session.Id)
                : null;

        /// <summary>
        /// How a skill script's output files become downloadable: captured into the
        /// same artifact store the shell tool uses, under a fresh run id.
        /// </summary>
        private WorkspaceFileCapture ScriptFileCapture()
        {
            if (_codeArtifacts == null)
                return null;

            string prefix = _artifactUriPrefix.TrimEnd('/');
            return (workDirectory, exclude) =>
            {
                string runId = Guid.NewGuid().ToString("N");
                IReadOnlyList<CodeArtifact> kept = _codeArtifacts.Capture(
                    runId, workDirectory,
                    (id, relative, _) => CodeArtifactStore.UrlFor(prefix, id, relative),
                    out _, exclude);
                return kept.Select(a => new SkillProducedFile(a.Path, a.Bytes, a.Pointer)).ToList();
            };
        }

        // ---- Queue ------------------------------------------------------------

        /// <summary>
        /// <c>GET /api/queue/status</c>. Real concurrency lives in the per-model
        /// inference engine; its live counters are peeked without side effects
        /// (nothing here may construct the engine), so before a model is loaded or a
        /// request has run everything reads idle.
        /// </summary>
        public object GetQueueStatus()
        {
            _svc.EngineHost.TryGetLiveStats(out int processing, out int waiting, out long totalCompleted);

            return new
            {
                busy = processing > 0,
                // Number of requests currently being generated concurrently.
                processing,
                // Requests admitted to the engine but still waiting for a batch slot.
                pending_requests = waiting,
                // Requests the loaded model's engine has completed.
                total_processed = totalCompleted,
            };
        }

        // ---- Sessions ---------------------------------------------------------

        /// <summary><c>POST /api/sessions</c> — <c>{ sessionId, createdAt }</c>.</summary>
        public object CreateSession()
        {
            var sessionsLogger = _loggerFactory.CreateLogger("TensorSharp.Server.Sessions");
            var session = _sessions.CreateSession();
            sessionsLogger.LogInformation(LogEventIds.SessionCreated,
                "Created session via /api/sessions: {SessionId}", session.Id);
            return new
            {
                sessionId = session.Id,
                createdAt = session.CreatedAt.ToString("o"),
            };
        }

        /// <summary>
        /// Bind session <paramref name="sessionId"/> to the host's saved conversation
        /// <paramref name="conversationKey"/>, so every session opened for that
        /// conversation continues its cached prompt state (one cache scope per
        /// conversation instead of per session). For a host that owns conversation
        /// identity and serves one user, such as TensorAgent. The session continues the
        /// transcripts of a live session already bound to that conversation (the chat as it was
        /// before it was reopened), so the history it is sent renders as the tokens that state
        /// holds. Returns false for an unknown session or the shared default session.
        /// </summary>
        public bool BindSessionConversation(string sessionId, string conversationKey)
        {
            if (string.IsNullOrEmpty(sessionId)
                || string.Equals(sessionId, SessionManager.DefaultSessionId, StringComparison.Ordinal))
                return false;
            ChatSession session = _sessions.GetSession(sessionId);
            if (session == null || session.SharedAcrossConversations)
                return false;
            ChatSession sameConversation = null;
            if (!string.IsNullOrEmpty(conversationKey))
            {
                foreach (string id in _sessions.SessionIds)
                {
                    if (string.Equals(id, sessionId, StringComparison.Ordinal)) continue;
                    if (_sessions.GetSession(id) is { SharedAcrossConversations: false, IsDisposed: false } other
                        && string.Equals(other.ConversationKey, conversationKey, StringComparison.Ordinal))
                    {
                        sameConversation = other;
                        break;
                    }
                }
            }
            session.BindConversation(conversationKey, sameConversation);
            return true;
        }

        /// <summary>
        /// <c>DELETE /api/sessions/{id}</c> — <c>{ ok = true, sessionId }</c>; 400 for
        /// the default session, 404 for an unknown one. Releases the session's
        /// execution workspace — its files, installed packages, everything its runs
        /// accumulated — which lives exactly as long as the session.
        /// </summary>
        public Task<object> DisposeSessionAsync(string id, CancellationToken cancellationToken)
        {
            var sessionsLogger = _loggerFactory.CreateLogger("TensorSharp.Server.Sessions");
            if (string.Equals(id, SessionManager.DefaultSessionId, StringComparison.Ordinal))
            {
                sessionsLogger.LogWarning(LogEventIds.SessionRemoved,
                    "Refused to dispose default session via API: {SessionId}", id);
                throw new WebUiRequestRejectedException(400, new { ok = false, error = "Cannot dispose the default session." });
            }

            var removed = _sessions.TryRemove(id);
            if (removed == null)
            {
                sessionsLogger.LogWarning(LogEventIds.SessionRemoved,
                    "Session not found for disposal: {SessionId}", id);
                throw new WebUiRequestRejectedException(404, new { ok = false, error = $"Session '{id}' not found." });
            }

            _workspaces?.Release(id);

            // In-flight KV state is owned by the engine; disposing the session only
            // clears tracked chat history, so there is nothing to wait for.
            _svc.DisposeSession(removed);
            sessionsLogger.LogInformation(LogEventIds.SessionDisposed,
                "Disposed session via /api/sessions: {SessionId}", id);
            return Task.FromResult<object>(new { ok = true, sessionId = id });
        }

        // ---- Models ----------------------------------------------------------

        /// <summary><c>GET /api/models</c> — hosted files by NAME only (never host paths), what is loaded, and the capability blocks the UI keys its controls on.</summary>
        public object GetModels()
        {
            var files = string.IsNullOrWhiteSpace(_options.StartupModelPath)
                ? new List<string>()
                : new List<string> { Path.GetFileName(_options.StartupModelPath) };
            var mmProjFiles = string.IsNullOrWhiteSpace(_options.StartupMmProjPath)
                ? new List<string>()
                : new List<string> { Path.GetFileName(_options.StartupMmProjPath) };
            // What the loaded model does with attached pictures, when it is a video model.
            // The Web UI cannot work this out for itself and the answer changes what a
            // request should even contain: the same three images are three REFERENCES on
            // Ref2VA and an illegal request on FL2VA, which takes a first frame and a last
            // frame and nothing else. Null for every non-video model, so the UI can test
            // one field instead of pattern-matching an architecture string.
            object video = null;
            if (_svc.Model is TensorSharp.Models.Ltx25.Ltx25Model ltx)
            {
                try { _ = ltx.TryLoadIngredientsAdapterIfPresent(); }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    _loggerFactory.CreateLogger("TensorSharp.Server.Video").LogError(e,
                        "Could not attach the LTX Ingredients adapter discovered beside the loaded checkpoint.");
                }
            }
            if (_svc.Model is TensorSharp.Models.Video.IVideoGenerationModel videoModel)
            {
                video = new
                {
                    family = videoModel.VideoModelFamily,
                    supportsTextToVideo = videoModel.SupportsTextToVideo,
                    supportsAudio = videoModel.SupportsAudio,
                    supportsImageConditioning = videoModel.SupportsImageConditioning,
                    supportsEndImageConditioning = videoModel.SupportsEndImageConditioning,
                    supportsKeyframeConditioning = videoModel.SupportsKeyframeConditioning,
                    defaultPreviewFrames = videoModel.DefaultPreviewFrames,
                    frameCountMultiple = videoModel.FrameCountMultiple,
                    frameCountOffset = videoModel.FrameCountOffset,
                    defaultOutputWidth = _options.DefaultVideoWidth > 0 ? _options.DefaultVideoWidth : videoModel.DefaultOutputWidth,
                    defaultOutputHeight = _options.DefaultVideoHeight > 0 ? _options.DefaultVideoHeight : videoModel.DefaultOutputHeight,
                    resolutionMultiple = videoModel.ResolutionMultiple,
                    defaultPreviewFps = videoModel is TensorSharp.Models.MiniMaxH3.MiniMaxH3Model
                        ? videoModel.DefaultPreviewFps
                        : _options.DefaultVideoFps > 0 ? _options.DefaultVideoFps : videoModel.DefaultPreviewFps,
                    configuredFrames = _options.DefaultVideoFrames,
                    supportsReferenceConditioning = videoModel.SupportsReferenceConditioning,
                    minimumReferenceFrames = videoModel.MinimumReferenceFrames,
                    maxReferenceImages = videoModel.MaxReferenceImages,
                };
            }

            // What the loaded model does with pictures, when it is an image model (Qwen-Image-2.1, MiniMax-H3-Image): that
            // a message makes a picture rather than an answer, whether it edits, whether an edit takes a selection (a
            // mask), and the smallest area it makes pictures at (0 for none). Null for every other model, like video, so a
            // page tests one field rather than an architecture name.
            object image = _svc.Model is TensorSharp.Models.QwenImage.IImageGenerationModel imageModel
                ? new
                {
                    family = imageModel.ImageModelFamily,
                    supportsEdit = imageModel.SupportsImageEdit,
                    supportsMask = imageModel.SupportsImageEdit && imageModel.SupportsEditMask,
                    minimumArea = imageModel.MinimumGenerationArea,
                    // The referenceFloor values an edit may send (null: the model takes none).
                    referenceFloor = imageModel.ReferenceFloorRange is { } floor ? new { min = floor.Min, max = floor.Max } : null,
                    // Whether an edit may send reuseReferenceKv (the approximate reuse of its pictures' keys and values).
                    reuseReferenceKv = imageModel.ReusesReferenceKv,
                    // Whether an edit may send reuseTextEncoderKv (the approximate reuse of an earlier edit's text-encoder
                    // keys and values for the same pictures).
                    reuseTextEncoderKv = imageModel.ReusesTextEncoderKv,
                }
                : null;

            // What the loaded model does with sound, when it is an audio model (Whisper, Kokoro,
            // ACE-Step): the /v1/audio route it serves and what a request can name. Null for
            // every other model, like video.
            object audio = _svc.Model switch
            {
                TensorSharp.Models.Audio.ISpeechRecognitionModel asr => new
                {
                    kind = "transcription",
                    family = asr.SpeechModelFamily,
                    route = "/v1/audio/transcriptions",
                    languages = asr.Languages,
                },
                // A language model that speaks (LFM3-Omni) is a speech model only with its speech decoder loaded.
                TensorSharp.Models.Audio.ISpeechSynthesisModel { SpeechSynthesisAvailable: true } tts => new
                {
                    kind = "speech",
                    family = tts.SpeechModelFamily,
                    route = "/v1/audio/speech",
                    voices = tts.Voices,
                    sampleRate = tts.OutputSampleRate,
                },
                TensorSharp.Models.Audio.IMusicGenerationModel music => (object)new
                {
                    kind = "music",
                    family = music.MusicModelFamily,
                    route = "/v1/audio/music",
                    sampleRate = music.OutputSampleRate,
                },
                _ => null,
            };

            return new
            {
                models = files,
                mmProjModels = mmProjFiles,
                loaded = _svc.LoadedModelName,
                loadedMmProj = _svc.LoadedMmProjName,
                // A projector path is only configuration; this is the runtime
                // capability after the model has actually loaded and accepted it.
                // Phone clients use it to keep an image in the composer instead of
                // sending image-pad tokens to a text-only load of a vision model.
                visionReady = _svc.Model?.HasVisionEncoder() ?? false,
                // Separate architecture capability from current readiness. A false
                // visionReady on Qwen/Gemma means "install/enable the projector"; on
                // an inherently text-only model it means images may only be passed as
                // staged files to host-owned tools.
                acceptsVisionProjector =
                    _svc.Model is TensorSharp.Models.Architecture.IVisionCapableModel,
                loadedBackend = _svc.LoadedBackend,
                defaultBackend = _options.DefaultBackend,
                supportedBackends = _options.SupportedBackends,
                architecture = _svc.Architecture,
                // The effective input + output window of the loaded engine. This is
                // intentionally separate from the model artifact's own window and
                // from defaultMaxTokens, which is only the requested number of NEW
                // reply tokens and cannot enlarge either one.
                contextTokens = _svc.ContextTokens,
                modelContextTokens = _svc.ModelContextTokens,
                defaultMaxTokens = _options.DefaultMaxTokens,
                video,
                image,
                audio,
                // Whether a chat reply can be spoken (/api/chat's `speech`): the pages offer the
                // option only when `available`, and `reason` says why not (a model that does not
                // speak, or LFM3-Omni without the projector that carries its speech decoder).
                speechOutput = SpeechOutputCapability(),
                // Whether the page can call the model (DescribeCall), and the chat's agent works for it then.
                calls = CallCapability(),
                // A model of spoken conversations (Sophon-Realtime): a recording sent without words is what
                // the user says, and the pages put no question about it beside it.
                spokenTurns = _svc.IsLoaded && _svc.SpokenTurnModel != null,
                // The reasoning-effort levels the loaded model offers (ReasoningEffortSupport), for the
                // pages' effort pickers; null when a level changes nothing on it.
                reasoningEffort = ReasoningEffortCapability(),
                // Null when this build serves no skills at all, so the UI can hide the
                // whole control by testing one field rather than discovering it after a
                // failed /api/skills fetch. An older UI ignores the extra member.
                skills = _options.SkillsEnabled
                    ? new
                    {
                        enabled = true,
                        installable = _skills.CanInstall,
                        allowScripts = _options.SkillsAllowScripts,
                        count = _skills.Skills.Count,
                    }
                    : null,
            };
        }

        /// <summary>
        /// <c>/api/models</c>' <c>reasoningEffort</c>: <c>{ control, levels, default, thinkingTokens }</c> for the loaded
        /// model, or null when a level changes nothing on it. <c>control</c> is <c>template</c> (the prompt carries the
        /// level) or <c>budget</c> (the level caps the reasoning; <c>thinkingTokens</c> gives the caps, high has none);
        /// <c>levels</c> are lowest first; <c>default</c> is the level a request that names none runs at, null when the
        /// model then chooses for itself.
        /// </summary>
        internal object ReasoningEffortCapability()
        {
            ReasoningEffortSupport support = _svc.IsLoaded
                ? ReasoningEffortSupport.For(_svc.Model) : ReasoningEffortSupport.NoLevels;
            if (support.Control == ReasoningEffortControl.None)
                return null;
            bool budget = support.Control == ReasoningEffortControl.Budget;
            return new
            {
                control = budget ? "budget" : "template",
                levels = support.Levels,
                @default = support.DefaultLevel,
                thinkingTokens = budget
                    ? new Dictionary<string, int>
                    {
                        [ReasoningEffort.Low] = ReasoningEffortSupport.LowThinkingTokens,
                        [ReasoningEffort.Medium] = ReasoningEffortSupport.MediumThinkingTokens,
                    }
                    : null,
            };
        }

        /// <summary><c>/api/models</c>' <c>speechOutput</c>: <c>{ available, voices, reason }</c> for the loaded model
        /// (voices with the default first; reason null when available).</summary>
        internal object SpeechOutputCapability()
        {
            TensorSharp.Models.Audio.ISpeechOutputModel speaker = _svc.IsLoaded ? _svc.SpeechOutputModel : null;
            string reason = _svc.IsLoaded
                ? WebUiSpeechRequest.UnavailableReason(speaker, _svc.Architecture)
                : "No model loaded";
            return new
            {
                available = reason == null,
                voices = reason == null ? speaker.SpeechVoices : (IReadOnlyList<string>)Array.Empty<string>(),
                reason,
                // Voices made from recordings: whether one can be made now, how long the recording is to be, and those that were.
                cloning = _svc.IsLoaded && _svc.VoiceCloningUnavailableReason == null ? new
                {
                    leastSeconds = _svc.VoiceSampleSeconds.Least,
                    mostSeconds = _svc.VoiceSampleSeconds.Most,
                    voices = _svc.ClonedVoices.Select(v => v.Name).ToArray(),
                } : null,
            };
        }

        /// <summary>
        /// <c>POST /api/voices</c> (a form: <c>name</c>, <c>consent</c> = <c>true</c> and the file <c>recording</c>) — a voice made from a recording;
        /// answers <c>{ name, speechOutput }</c>, the latter as in <c>/api/models</c>. 400 <c>{ error }</c> for what cannot be one.
        /// </summary>
        public async Task<object> AddVoiceAsync(string? name, string? consent, WebUiUploadFile? recording, CancellationToken cancellationToken)
        {
            if (recording == null) throw new WebUiRequestRejectedException(400, new { error = "Send the recording as the form's file 'recording'." });
            try
            {
                await using Stream content = recording.OpenReadStream();
                ClonedVoice voice = await _svc.AddVoiceAsync(name, consent, recording.FileName, content, cancellationToken).ConfigureAwait(false);
                return new { name = voice.Name, speechOutput = SpeechOutputCapability() };
            }
            catch (Exception ex) when (VoiceFailure(ex) is { } failure)
            {
                throw failure;
            }
        }

        /// <summary><c>DELETE /api/voices/{name}</c> — forget a voice made from a recording; answers <c>{ speechOutput }</c>, 404 where there is none.</summary>
        public object RemoveVoice(string name)
        {
            try
            {
                if (_svc.RemoveVoice(name)) return new { speechOutput = SpeechOutputCapability() };
            }
            catch (Exception ex) when (VoiceFailure(ex) is { } failure)
            {
                throw failure;
            }
            throw new WebUiRequestRejectedException(404, new { error = $"There is no voice called '{name}' that was made from a recording." });
        }

        /// <summary>Why the voices could not be changed, for the page to show; null for what is no such reason.</summary>
        private WebUiRequestRejectedException VoiceFailure(Exception ex)
        {
            if (TensorSharp.Runtime.Scheduling.DeviceMemoryRefusal.TryDescribe(ex, out string refusal))
                return new WebUiRequestRejectedException(507, new { error = refusal });
            int status = ex switch
            {
                ArgumentException or NotSupportedException => 400,
                ModelUnloadedException => 503,
                InvalidOperationException or IOException or UnauthorizedAccessException => 500,
                _ => 0,
            };
            if (status == 500) _loggerFactory.CreateLogger("TensorSharp.Server.WebUI.Voices").LogError(ex, "The voices could not be changed");
            return status == 0 ? null : new WebUiRequestRejectedException(status, new { error = ex.Message });
        }

        /// <summary>
        /// <c>POST /api/models/load</c> — <c>{ model, backend?, mmproj? }</c>. The model
        /// must be the hosted one (the guard resolves the file name against the startup
        /// path, so a client never needs a host path); 400 <c>{ ok = false, error }</c>
        /// for a refused request, 500 with the same shape when the load itself fails. A load
        /// the model refuses (see <see cref="ModelLoadRefusal"/>) adds <c>refused = true</c>
        /// and <c>loadedModel</c>: the previous model when it was restored, null for none.
        /// </summary>
        public Task<object> LoadModelAsync(JsonElement body, CancellationToken cancellationToken)
        {
            var modelLoadLogger = _loggerFactory.CreateLogger("TensorSharp.Server.WebUI.ModelLoad");
            string modelName = body.GetProperty("model").GetString();
            string requestedBackend = body.TryGetProperty("backend", out var b) ? b.GetString() : null;
            string mmproj = body.TryGetProperty("mmproj", out var m) ? m.GetString() : null;

            modelLoadLogger.LogInformation(LogEventIds.ModelLoadStarted,
                "Web UI model load request: model={Model} backend={Backend} mmproj={MmProj}",
                modelName, requestedBackend ?? "(default)", mmproj ?? "(none)");

            if (!BackendSelector.TryResolveSupportedBackend(_options, requestedBackend, out string backend, out string backendError))
            {
                modelLoadLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "Web UI model load rejected: {Reason}", backendError);
                throw new WebUiRequestRejectedException(400, new { ok = false, error = backendError });
            }

            if (!HostedModelGuard.TryResolveHostedModelRequest(modelName, _options.StartupModelPath, out string modelPath, out string modelError))
            {
                modelLoadLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "Web UI model load rejected: {Reason}", modelError);
                throw new WebUiRequestRejectedException(400, new { ok = false, error = modelError });
            }

            if (!HostedModelGuard.TryValidateHostedMmProjRequest(mmproj, _options.StartupMmProjPath, out string mmProjError))
            {
                modelLoadLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "Web UI mmproj validation failed: {Reason}", mmProjError);
                throw new WebUiRequestRejectedException(400, new { ok = false, error = mmProjError });
            }

            try
            {
                _svc.LoadModel(modelPath, _options.StartupMmProjPath, backend);
                _svc.EngineHost.PrepareSpeculation();
                return Task.FromResult<object>(new
                {
                    ok = true,
                    model = _svc.LoadedModelName,
                    loadedMmProj = _svc.LoadedMmProjName,
                    architecture = _svc.Architecture,
                });
            }
            catch (Exception ex) when (ModelLoadRefusal.TryDescribe(ex, out string refusal))
            {
                // Refused (not enough VRAM, an unsupported dtype or --tp layout, a bad
                // file): the lifecycle already logged the reason, restored the previous
                // model if there was one, and the server keeps serving. Say which model
                // is loaded now, null for none, so a client does not have to guess.
                modelLoadLogger.LogWarning(LogEventIds.ModelLoadFailed,
                    "Web UI model load refused: model={Model} backend={Backend}: {Reason}; loaded now: {Loaded}",
                    modelName, backend, refusal, _svc.LoadedModelName ?? "(none)");
                throw new WebUiRequestRejectedException(500, new
                {
                    ok = false,
                    error = refusal,
                    refused = true,
                    loadedModel = _svc.LoadedModelName,
                });
            }
            catch (Exception ex)
            {
                modelLoadLogger.LogError(LogEventIds.ModelLoadFailed, ex,
                    "Web UI model load failed: model={Model} backend={Backend}", modelName, backend);
                throw new WebUiRequestRejectedException(500, new { ok = false, error = ex.Message });
            }
        }

        // ---- Upload ----------------------------------------------------------

        /// <summary>Maximum number of file parts in one multipart upload.</summary>
        public const int MaxUploadFiles = 32;

        internal long MaxUploadBatchBytes => _uploads.MaxBatchBytes;

        /// <summary>
        /// Validate and store all parts in order. One part preserves the established
        /// single-file reply; multiple parts return { ok, files }. A failed batch
        /// rolls back successful parts and returns unused storage reservations.
        /// </summary>
        public async Task<object> UploadFilesAsync(
            IReadOnlyList<WebUiUploadFile> files, CancellationToken cancellationToken)
        {
            ArgumentNullException.ThrowIfNull(files);
            cancellationToken.ThrowIfCancellationRequested();
            if (files.Count == 0)
                throw new WebUiRequestRejectedException(400, new { error = "No file uploaded" });
            if (files.Count > MaxUploadFiles)
                throw new WebUiRequestRejectedException(400, new { error = $"At most {MaxUploadFiles} files can be uploaded in one request." });

            // Snapshot the descriptors before validation: callers must not be able to
            // change metadata after admission or while an earlier stream is copied.
            WebUiUploadFile[] parts = files.ToArray();
            var lengths = new long[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                WebUiUploadFile part = parts[i];
                if (part?.OpenReadStream == null)
                    throw new ArgumentException("Every upload must provide a stream factory.", nameof(files));
                ClassifyUpload(part.FileName);
                lengths[i] = part.Length;
            }
            if (!_uploads.TryReserveClientBatchWrite(lengths, out long remainingReservation, out string error, out int statusCode))
                throw new WebUiRequestRejectedException(statusCode, new { error });

            var replies = new List<object>(parts.Length);
            try
            {
                foreach (WebUiUploadFile part in parts)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    await using Stream content = part.OpenReadStream()
                        ?? throw new InvalidOperationException("The upload stream factory returned null.");
                    // UploadCoreAsync owns this reservation from this point onward,
                    // including returning it when copying or decoding fails.
                    remainingReservation -= part.Length;
                    replies.Add(await UploadCoreAsync(content, part.FileName, part.Length,
                        cancellationToken, null, null, reservationHeld: true).ConfigureAwait(false));
                }
                cancellationToken.ThrowIfCancellationRequested();
                return replies.Count == 1 ? replies[0] : new { ok = true, files = replies };
            }
            catch
            {
                _uploads.Release(remainingReservation);
                foreach (object reply in replies)
                    DiscardUpload(reply);
                throw;
            }
        }

        private (string Extension, string MediaType) ClassifyUpload(string originalFileName)
        {
            string ext = Path.GetExtension(originalFileName ?? string.Empty).ToLowerInvariant();
            string mediaType = UploadContentPolicy.Classify(ext);
            if (mediaType == "unknown")
            {
                _loggerFactory.CreateLogger("TensorSharp.Server.Upload").LogWarning(LogEventIds.UploadRejected,
                    "Upload rejected: unsupported extension {Extension} (name={FileName})",
                    ext.Length == 0 ? "(none)" : ext, LogContent.Of(originalFileName));
                throw new WebUiRequestRejectedException(400, new
                {
                    error = ext.Length == 0
                        ? "Files without an extension are not supported. Upload an image, video, audio, PDF, or plain-text/code file."
                        : $"Unsupported file type '{ext}'. Upload an image, video, audio, PDF, or plain-text/code file.",
                });
            }
            return (ext, mediaType);
        }

        /// <summary>
        /// <c>POST /api/upload</c>, once the transport has found the file part: the
        /// bytes, the client's file name (only its extension and its echo in the reply
        /// are used) and the declared length, which is reserved against the upload
        /// budget BEFORE a byte is written so a full disk fails in milliseconds rather
        /// than after a long upload.
        ///
        /// <para>
        /// The reply shape depends on what the file is: an image (HEIC/HEIF gain a PNG
        /// <c>previewUrl</c> and a full-resolution <c>editUrl</c> because browsers
        /// cannot render them), a video (frames are
        /// extracted next to it, named after its GUID, so the Web UI can reference them
        /// by bare name), a text file (full content, never truncated, except CSV tables,
        /// which stay file-backed), or a PDF (its text layer; a scanned PDF falls back
        /// to page images for a vision model, or says exactly why it cannot be read).
        /// Rejections are 413/507 (budget), 400
        /// (unsupported extension, unreadable video/PDF).
        /// </para>
        /// </summary>
        public Task<object> UploadAsync(
            Stream content,
            string originalFileName,
            long length,
            CancellationToken cancellationToken) =>
            UploadAsync(content, originalFileName, length, cancellationToken, null, null);

        /// <summary>
        /// Share-import variant: a deterministic storage family bounds crash retries,
        /// and text can be kept to a phone-safe inline excerpt while the full file
        /// remains staged for file tools.
        /// </summary>
        public Task<object> UploadAsync(
            Stream content,
            string originalFileName,
            long length,
            CancellationToken cancellationToken,
            string stableStorageKey,
            int? maxInlineTextChars) =>
            UploadCoreAsync(content, originalFileName, length, cancellationToken,
                stableStorageKey, maxInlineTextChars, reservationHeld: false);

        private async Task<object> UploadCoreAsync(
            Stream content,
            string originalFileName,
            long length,
            CancellationToken cancellationToken,
            string stableStorageKey,
            int? maxInlineTextChars,
            bool reservationHeld)
        {
            if (content == null) throw new ArgumentNullException(nameof(content));
            var uploadLogger = _loggerFactory.CreateLogger("TensorSharp.Server.Upload");

            (string ext, string mediaType) = ClassifyUpload(originalFileName);

            if (stableStorageKey != null && !IsStorageKey(stableStorageKey))
                throw new ArgumentException("A stable upload storage key must be 32 lowercase hexadecimal characters.", nameof(stableStorageKey));
            if (maxInlineTextChars is < 1)
                throw new ArgumentOutOfRangeException(nameof(maxInlineTextChars));

            string storageKey = stableStorageKey ?? Guid.NewGuid().ToString("N");
            string safeFileName = storageKey + ext;
            // A share envelope can be recovered after a process crash. Give each of its
            // files a deterministic 32-hex family so retry replaces the old primary,
            // previews and frames instead of consuming another copy's worth of storage.
            if (stableStorageKey != null && !DeleteAccountedUploadFamily(storageKey))
                throw new IOException("An earlier staged copy of this shared file is still in use.");

            if (!reservationHeld && !_uploads.TryReserveClientWrite(length, out string limitError, out int limitStatus))
            {
                uploadLogger.LogWarning(LogEventIds.UploadRejected,
                    "Upload rejected: {Reason} (name={FileName} bytes={Length})", limitError, LogContent.Of(originalFileName), length);
                throw new WebUiRequestRejectedException(limitStatus, new { error = limitError });
            }

            string savePath = Path.Combine(_options.UploadDirectory, safeFileName);
            string uploadUrl = BuildUploadUrl(safeFileName);

            try
            {
                await using var stream = new FileStream(savePath, FileMode.CreateNew, FileAccess.Write,
                    FileShare.None, bufferSize: 65536, useAsync: true);
                await CopyUploadAsync(content, stream, length, cancellationToken).ConfigureAwait(false);
            }
            catch
            {
                _uploads.Release(length);
                try { File.Delete(savePath); } catch { /* best effort */ }
                throw;
            }

            var storedFiles = new List<StoredUploadFile> { new(savePath, length) };
            try
            {

            // Include the full saved path and the classified media type so this entry
            // is self-sufficient for tracing back from the per-turn chat log
            // (which records each attachment by its saved path).
            uploadLogger.LogInformation(LogEventIds.UploadReceived,
                "Upload received: name={FileName} ext={Extension} mediaType={MediaType} bytes={Length} savedAs={SavedFile} savedPath={SavedPath}",
                LogContent.Of(originalFileName), ext, mediaType, length, LogContent.Of(safeFileName), LogContent.Of(savePath));

            if (mediaType == "video")
            {
                // Frames go into the upload directory, named after this upload's GUID, for
                // the same reason the saved video does: the Web UI refers to an attachment
                // by its bare file name, and that name is resolved against the upload root
                // (ChatMessageParser.ResolveAttachmentPaths) and served as /uploads/<name>.
                // Frames written anywhere else resolve to nothing at chat time and 404 as
                // thumbnails, and the GUID keeps two clips from both claiming frame_0001.png.
                List<string> frames;
                TensorSharp.Models.Media.VideoInfo videoInfo;
                try
                {
                    videoInfo = TensorSharp.Models.Media.MediaCodecs.Video.Probe(savePath);
                    frames = await Task.Run(() => MediaHelper.ExtractVideoFrames(
                        savePath, _options.UploadDirectory,
                        Path.GetFileNameWithoutExtension(safeFileName)));
                }
                catch (Exception ex)
                {
                    uploadLogger.LogWarning(LogEventIds.UploadRejected,
                        "Video frame extraction failed: name={FileName} savedPath={SavedPath} error={Error}",
                        LogContent.Of(originalFileName), LogContent.Of(savePath), LogContent.Of(ex.Message));
                    throw new WebUiRequestRejectedException(400, new { ok = false, error = "Could not read the video: " + ex.Message });
                }

                _uploads.RecordFiles(frames);
                TrackDerivedFiles(storedFiles, frames);
                return TrackUpload(new
                {
                    ok = true,
                    file = safeFileName,
                    url = uploadUrl,
                    mediaType,
                    fileName = originalFileName,
                    width = videoInfo.Width,
                    height = videoInfo.Height,
                    frames = frames.Select(f => Path.GetFileName(f)).ToList(),
                    frameUrls = frames.Select(f => BuildUploadUrl(Path.GetFileName(f))).ToList(),
                }, storedFiles);
            }

            if (mediaType == "text")
            {
                // A CSV is structured data and can tokenize far more densely than its
                // byte size suggests. Sending its full body back through the browser
                // makes every later chat request and saved transcript carry the table
                // again, before the server can replace it with a tool-backed reference.
                // Keep the complete upload on disk and make the wire contract explicit;
                // ordinary prose/code files retain the established inline contract.
                if (string.Equals(ext, ".csv", StringComparison.OrdinalIgnoreCase))
                {
                    return TrackUpload(new
                    {
                        ok = true,
                        file = safeFileName,
                        url = uploadUrl,
                        mediaType,
                        fileName = originalFileName,
                        fileBacked = true,
                        truncated = false,
                        truncateLimit = (int?)null,
                        truncateUnit = (string)null,
                        modelContextLimit = _svc.Model?.MaxContextLength,
                        originalTokenCount = (int?)null,
                        returnedTokenCount = (int?)null,
                    }, storedFiles);
                }

                string textContent;
                bool truncated;
                if (maxInlineTextChars is int textLimit)
                {
                    (textContent, truncated) = await ReadBoundedTextAsync(
                        savePath, textLimit, cancellationToken).ConfigureAwait(false);
                }
                else
                {
                    textContent = TextUploadHelper.PreserveFullText(
                        await File.ReadAllTextAsync(savePath, cancellationToken));
                    truncated = false;
                }

                return TrackUpload(new
                {
                    ok = true,
                    file = safeFileName,
                    url = uploadUrl,
                    mediaType,
                    fileName = originalFileName,
                    textContent,
                    truncated,
                    truncateLimit = truncated ? maxInlineTextChars : null,
                    truncateUnit = truncated ? "characters" : null,
                    modelContextLimit = _svc.Model?.MaxContextLength,
                    originalTokenCount = (int?)null,
                    returnedTokenCount = (int?)null,
                }, storedFiles);
            }

            if (mediaType == "pdf")
            {
                // PDFs are a document modality. First try the cheap text path: extract the
                // text layer and hand it back with the same contract as a plain-text upload,
                // so the Web UI inlines it into the message and the normal prefill path runs
                // it. A scanned / image-only PDF has no text layer, so we fall back to
                // recovering its page images and letting a vision model read them (mirroring
                // the video -> frames path) — or, if no vision model is loaded, we tell the
                // user exactly why the document can't be read instead of silently dropping it.
                int configuredPdfPages = ResolvePdfMaxPages();
                int pdfPageLimit = maxInlineTextChars.HasValue
                    ? configuredPdfPages > 0
                        ? Math.Min(configuredPdfPages, SharedPdfMaxPages)
                        : SharedPdfMaxPages
                    : configuredPdfPages;
                PdfTextResult pdf;
                try
                {
                    pdf = await Task.Run(() => PdfTextExtractor.ExtractFromFile(
                        savePath,
                        pdfPageLimit,
                        password: null,
                        maxTextCharacters: maxInlineTextChars ?? 0));
                }
                catch (Exception ex)
                {
                    uploadLogger.LogWarning(LogEventIds.UploadRejected,
                        "PDF text extraction failed: name={FileName} savedPath={SavedPath} error={Error}",
                        LogContent.Of(originalFileName), LogContent.Of(savePath), LogContent.Of(ex.Message));
                    throw new WebUiRequestRejectedException(400, new { ok = false, error = "Could not read the PDF: " + ex.Message });
                }

                if (!pdf.LooksTextless)
                {
                    string textContent = TextUploadHelper.PreserveFullText(pdf.Text);
                    bool allPagesExtracted = pdf.ExtractedPageCount == pdf.PageCount;
                    bool textTruncated = pdf.TextTruncated;
                    if (maxInlineTextChars is int pdfTextLimit)
                    {
                        (textContent, bool bounded) = BoundInlineText(
                            textContent, pdfTextLimit, alreadyTruncated: pdf.TextTruncated);
                        textTruncated |= bounded;
                    }

                    if (allPagesExtracted)
                    {
                        uploadLogger.LogInformation(LogEventIds.UploadReceived,
                            "PDF text extracted without upload truncation: name={FileName} pages={Pages} extractedPages={ExtractedPages} chars={Chars}",
                            LogContent.Of(originalFileName), pdf.PageCount, pdf.ExtractedPageCount, textContent.Length);
                    }
                    else
                    {
                        uploadLogger.LogWarning(LogEventIds.UploadReceived,
                            "PDF text extraction did not read every page: name={FileName} pages={Pages} extractedPages={ExtractedPages} chars={Chars}",
                            LogContent.Of(originalFileName), pdf.PageCount, pdf.ExtractedPageCount, textContent.Length);
                    }

                    return TrackUpload(new
                    {
                        ok = true,
                        file = safeFileName,
                        url = uploadUrl,
                        mediaType,
                        fileName = originalFileName,
                        renderedAsImages = false,
                        pageCount = pdf.PageCount,
                        extractedPageCount = pdf.ExtractedPageCount,
                        textContent,
                        truncated = textTruncated,
                        complete = allPagesExtracted && !textTruncated,
                        warning = textTruncated
                            ? allPagesExtracted
                                ? "Only a bounded excerpt of the PDF text is inline; the complete PDF remains attached."
                                : $"Only {pdf.ExtractedPageCount} of {pdf.PageCount} PDF pages and a bounded text excerpt could be included; the complete PDF remains attached."
                            : allPagesExtracted
                                ? null
                                : $"Only {pdf.ExtractedPageCount} of {pdf.PageCount} PDF pages could be read. The extracted pages were not token-truncated.",
                        truncateLimit = textTruncated ? maxInlineTextChars : null,
                        truncateUnit = textTruncated ? "characters" : null,
                        modelContextLimit = _svc.Model?.MaxContextLength,
                        originalTokenCount = (int?)null,
                        returnedTokenCount = (int?)null,
                    }, storedFiles);
                }

                // Scanned / image-only PDF (no selectable text layer).
                // PdfPageImageExtractor opens a byte array. Keep that path
                // available for ordinary desktop uploads, but refuse an oversized shared
                // scan before it can duplicate the whole file in a phone process.
                if (maxInlineTextChars.HasValue && length > SharedScannedPdfMaxBytes)
                {
                    throw new WebUiRequestRejectedException(413, new
                    {
                        error = $"This scanned PDF is too large to render safely on this phone " +
                            $"({length / (1024.0 * 1024):0.#} MB; limit {SharedScannedPdfMaxBytes / (1024 * 1024)} MB). " +
                            "Share a smaller PDF or split it into parts.",
                    });
                }

                // A configured/projector filename is not proof that this model accepted
                // it (a mismatched GGUF can otherwise make a scanned PDF look usable).
                bool visionLoaded = _svc.Model?.HasVisionEncoder() ?? false;
                if (!visionLoaded)
                {
                    uploadLogger.LogWarning(LogEventIds.UploadReceived,
                        "PDF has no text layer and no vision model is loaded: name={FileName} pages={Pages}",
                        LogContent.Of(originalFileName), pdf.PageCount);
                    return TrackUpload(new
                    {
                        ok = true,
                        file = safeFileName,
                        url = uploadUrl,
                        mediaType,
                        fileName = originalFileName,
                        renderedAsImages = false,
                        needsVision = true,
                        pageCount = pdf.PageCount,
                        textContent = "",
                        warning = $"\"{originalFileName}\" has no selectable text — it looks scanned or image-only. " +
                                  "To analyze it, run the server with a vision-capable model and its projector " +
                                  "(--mmproj <projector.gguf|vision.safetensors>).",
                    }, storedFiles);
                }

                PdfImageResult pdfImages;
                try
                {
                    pdfImages = await Task.Run(() => PdfPageImageExtractor.ExtractPageImages(
                        savePath, _options.UploadDirectory, pdfPageLimit,
                        Path.GetFileNameWithoutExtension(safeFileName)));
                }
                catch (Exception ex)
                {
                    uploadLogger.LogWarning(LogEventIds.UploadRejected,
                        "PDF page-image extraction failed: name={FileName} savedPath={SavedPath} error={Error}",
                        LogContent.Of(originalFileName), LogContent.Of(savePath), LogContent.Of(ex.Message));
                    throw new WebUiRequestRejectedException(400, new { ok = false, error = "Could not read the PDF: " + ex.Message });
                }

                _uploads.RecordFiles(pdfImages.ImagePaths);
                TrackDerivedFiles(storedFiles, pdfImages.ImagePaths);

                if (pdfImages.ImagePaths.Count == 0)
                {
                    uploadLogger.LogWarning(LogEventIds.UploadReceived,
                        "PDF yielded neither text nor images: name={FileName} pages={Pages}", LogContent.Of(originalFileName), pdf.PageCount);
                    return TrackUpload(new
                    {
                        ok = true,
                        file = safeFileName,
                        url = uploadUrl,
                        mediaType,
                        fileName = originalFileName,
                        renderedAsImages = false,
                        pageCount = pdf.PageCount,
                        textContent = "",
                        warning = $"Could not extract any text or images from \"{originalFileName}\".",
                    }, storedFiles);
                }

                var framePaths = pdfImages.ImagePaths.ToList();
                var frameNames = framePaths.Select(Path.GetFileName).ToList();
                var frameUrls = frameNames.Select(BuildUploadUrl).ToList();
                bool allPagesRendered = pdfImages.ExtractedPageCount == pdfImages.PageCount;
                string incompleteWarning = BuildIncompletePdfImageWarning(
                    pdfImages.ExtractedPageCount, pdfImages.PageCount);

                if (allPagesRendered)
                {
                    uploadLogger.LogInformation(LogEventIds.UploadReceived,
                        "PDF rendered as page images: name={FileName} pages={Pages} images={Images} complete=true",
                        LogContent.Of(originalFileName), pdf.PageCount, framePaths.Count);
                }
                else
                {
                    uploadLogger.LogWarning(LogEventIds.UploadReceived,
                        "PDF page-image extraction was incomplete: name={FileName} pages={Pages} images={Images}",
                        LogContent.Of(originalFileName), pdf.PageCount, framePaths.Count);
                }

                return TrackUpload(new
                {
                    ok = true,
                    file = safeFileName,
                    url = uploadUrl,
                    mediaType,
                    fileName = originalFileName,
                    renderedAsImages = true,
                    pageCount = pdf.PageCount,
                    extractedPageCount = pdfImages.ExtractedPageCount,
                    complete = allPagesRendered,
                    warning = incompleteWarning,
                    frames = frameNames,
                    frameUrls,
                    note = $"This PDF has no selectable text; {framePaths.Count} page image(s) were attached for the vision model to read.",
                }, storedFiles);
            }

            // HEIC/HEIF images (e.g. iPhone photos): the server-side pipelines decode them
            // fine (Magick.NET), but no mainstream browser renders them in <img> — and the
            // default static-file content-type provider doesn't even serve the extension —
            // so the chat bubble showed a blank/broken preview. Convert a lightweight PNG
            // preview at upload time. Masks must use a separate full-resolution PNG:
            // the preview can be smaller than the original the pipeline consumes.
            if (mediaType == "image" && ext is ".heic" or ".heif")
            {
                string previewName = Path.GetFileNameWithoutExtension(safeFileName) + "-preview.png";
                string previewPath = Path.Combine(_options.UploadDirectory, previewName);
                string editName = Path.GetFileNameWithoutExtension(safeFileName) + "-edit.png";
                string editPath = Path.Combine(_options.UploadDirectory, editName);
                string editSourceName = null;
                int width = 0, height = 0;
                try
                {
                    await Task.Run(() =>
                    {
                        var img = TensorSharp.Models.QwenImage.ImageIO.Load(savePath, preserveAlpha: true);
                        width = img.Width;
                        height = img.Height;
                        const long previewArea = 768L * 768;   // plenty for the ~300 px bubble preview
                        bool resizePreview = (long)img.Width * img.Height > previewArea;
                        var preview = resizePreview
                            ? TensorSharp.Models.QwenImage.ImageIO.ResizeToArea(img, previewArea, multiple: 1)
                            : img;
                        TensorSharp.Models.QwenImage.ImageIO.SavePng(previewPath, preview);
                        // Reuse the full decode already needed for the thumbnail.
                        // Small photos can use that same PNG without another file.
                        if (resizePreview) TensorSharp.Models.QwenImage.ImageIO.SavePng(editPath, img);
                        editSourceName = resizePreview ? editName : previewName;
                    }, cancellationToken);
                    cancellationToken.ThrowIfCancellationRequested();
                }
                catch (OperationCanceledException) { throw; }
                catch (Exception ex)
                {
                    uploadLogger.LogWarning(LogEventIds.UploadReceived,
                        "HEIC browser image conversion failed for {FileName}: {Error}",
                        LogContent.Of(originalFileName), LogContent.Of(ex.Message));
                    // Conversion is optional for upload, but a failed/partial PNG
                    // must never be used as a differently sized editing canvas.
                    foreach (string derivedPath in new[] { previewPath, editPath })
                    {
                        try { File.Delete(derivedPath); } catch { /* best effort */ }
                    }
                    return TrackUpload(new
                    {
                        ok = true, file = safeFileName, url = uploadUrl, mediaType, fileName = originalFileName,
                        editUnavailableReason = "A full-resolution image for area selection could not be prepared. Reattach this photo as PNG or JPEG.",
                    }, storedFiles);
                }
                _uploads.RecordFile(previewPath);
                TrackDerivedFiles(storedFiles, new[] { previewPath });
                if (editSourceName == editName)
                {
                    _uploads.RecordFile(editPath);
                    TrackDerivedFiles(storedFiles, new[] { editPath });
                }
                return TrackUpload(new
                {
                    ok = true,
                    file = safeFileName,
                    url = uploadUrl,
                    previewUrl = BuildUploadUrl(previewName),
                    editUrl = editSourceName == null ? null : BuildUploadUrl(editSourceName),
                    editUnavailableReason = (string)null,
                    mediaType,
                    fileName = originalFileName,
                    width,
                    height,
                }, storedFiles);
            }

            return TrackUpload(
                new { ok = true, file = safeFileName, url = uploadUrl, mediaType, fileName = originalFileName },
                storedFiles);
            }
            catch
            {
                // UploadAsync is transactional even when decoding/extraction fails
                // after the primary file was copied. Delete accounted files and any
                // partially-created family members before propagating the refusal.
                DiscardStoredFiles(new StoredUploadState(storedFiles));
                DeleteUnaccountedUploadFamily(safeFileName);
                throw;
            }
        }

        private static async Task CopyUploadAsync(Stream content, Stream destination, long length, CancellationToken ct)
        {
            byte[] buffer = System.Buffers.ArrayPool<byte>.Shared.Rent(65536);
            try
            {
                long copied = 0;
                int read;
                while ((read = await content.ReadAsync(buffer.AsMemory(0, buffer.Length), ct).ConfigureAwait(false)) != 0)
                {
                    if (read > length - copied)
                        throw new WebUiRequestRejectedException(400, new { error = "Uploaded content does not match its declared length." });
                    await destination.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
                    copied += read;
                }
                if (copied != length)
                    throw new WebUiRequestRejectedException(400, new { error = "Uploaded content does not match its declared length." });
            }
            finally
            {
                System.Buffers.ArrayPool<byte>.Shared.Return(buffer);
            }
        }

        /// <summary>
        /// Roll back a successful <see cref="UploadAsync"/> response. Used by the share
        /// importer when a later file fails transiently, so retrying the durable
        /// envelope neither duplicates files nor consumes the upload quota twice.
        /// </summary>
        public bool DiscardUpload(object uploadResponse)
        {
            if (uploadResponse == null || !_storedUploads.TryGetValue(uploadResponse, out StoredUploadState state))
                return false;
            bool discarded = DiscardStoredFiles(state);
            if (discarded)
                _storedUploads.Remove(uploadResponse);
            return discarded;
        }

        private object TrackUpload(object response, IEnumerable<StoredUploadFile> files)
        {
            _storedUploads.Add(response, new StoredUploadState(files));
            return response;
        }

        private static bool IsStorageKey(string value) =>
            value.Length == 32 && value.All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f');

        private bool DeleteAccountedUploadFamily(string stem)
        {
            bool complete = true;
            try
            {
                foreach (string path in Directory.EnumerateFiles(_options.UploadDirectory, stem + "*"))
                {
                    try
                    {
                        var info = new FileInfo(path);
                        long bytes = info.Exists ? info.Length : 0;
                        info.Delete();
                        if (bytes > 0)
                            _uploads.Release(bytes);
                    }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                    {
                        complete = false;
                    }
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                complete = false;
            }
            return complete;
        }

        private static async Task<(string Text, bool Truncated)> ReadBoundedTextAsync(
            string path, int maxChars, CancellationToken cancellationToken)
        {
            // One extra character proves truncation without ever materialising the rest
            // of a potentially 128 MB shared document in managed memory.
            using var reader = new StreamReader(path, detectEncodingFromByteOrderMarks: true);
            var chars = new char[maxChars + 1];
            int read = 0;
            while (read < chars.Length)
            {
                int count = await reader.ReadAsync(chars.AsMemory(read, chars.Length - read), cancellationToken)
                    .ConfigureAwait(false);
                if (count == 0)
                    break;
                read += count;
            }
            bool truncated = read > maxChars;
            string text = new(chars, 0, Math.Min(read, maxChars));
            return BoundInlineText(text, maxChars, alreadyTruncated: truncated);
        }

        private static (string Text, bool Truncated) BoundInlineText(
            string text, int maxChars, bool alreadyTruncated = false)
        {
            text ??= string.Empty;
            if (!alreadyTruncated && text.Length <= maxChars)
                return (TextUploadHelper.PreserveFullText(text), false);
            const string marker = "\n\n[Shared file excerpt shortened here; the complete file remains attached.]\n\n";
            if (maxChars <= marker.Length)
            {
                int cut = Math.Min(maxChars, text.Length);
                if (cut > 0 && cut < text.Length && char.IsHighSurrogate(text[cut - 1]))
                    cut--;
                return (TextUploadHelper.PreserveFullText(text[..cut]), true);
            }
            int budget = Math.Max(0, maxChars - marker.Length);

            // The extractor stopped as soon as it filled its aggregate budget, so its
            // string is a head excerpt rather than the full source. Do not present the
            // end of that head as though it were the document's real tail.
            if (alreadyTruncated)
            {
                int cut = Math.Min(budget, text.Length);
                if (cut > 0 && cut < text.Length && char.IsHighSurrogate(text[cut - 1]))
                    cut--;
                return (TextUploadHelper.PreserveFullText(text[..cut] + marker), true);
            }

            int head = budget * 2 / 3;
            int tail = budget - head;
            if (head > 0 && head < text.Length && char.IsHighSurrogate(text[head - 1]))
                head--;
            int tailStart = text.Length - tail;
            if (tailStart > 0 && tailStart < text.Length && char.IsLowSurrogate(text[tailStart]))
                tailStart++;
            string bounded = text[..head] + marker + text[tailStart..];
            return (TextUploadHelper.PreserveFullText(bounded), true);
        }

        private static void TrackDerivedFiles(List<StoredUploadFile> destination, IEnumerable<string> paths)
        {
            foreach (string path in paths)
            {
                try
                {
                    var info = new FileInfo(path);
                    if (info.Exists)
                        destination.Add(new StoredUploadFile(path, info.Length));
                }
                catch (IOException)
                {
                    // RecordFiles uses the same FileInfo rule. A file that vanished is
                    // neither in its quota tally nor something rollback can delete.
                }
            }
        }

        private bool DiscardStoredFiles(StoredUploadState state)
        {
            bool complete = true;
            lock (state)
            {
                foreach (StoredUploadFile file in state.Files)
                {
                    if (file.Released)
                        continue;
                    try
                    {
                        if (File.Exists(file.Path))
                        {
                            File.Delete(file.Path);
                            _uploads.Release(file.AccountedBytes);
                        }
                        // Missing means a normal TTL cleanup already removed and
                        // released it; never subtract the same bytes twice.
                        file.Released = true;
                    }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                    {
                        complete = false;
                    }
                }
            }
            return complete;
        }

        private void DeleteUnaccountedUploadFamily(string storedFileName)
        {
            string stem = Path.GetFileNameWithoutExtension(storedFileName);
            if (stem.Length != 32 || stem.Any(c => !Uri.IsHexDigit(c)))
                return;
            try
            {
                foreach (string path in Directory.EnumerateFiles(_options.UploadDirectory, stem + "*"))
                {
                    try { File.Delete(path); }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
            }
        }

        // ---- Image generation and editing (Qwen-Image-2.1) ------------------

        // The model is not thread-safe; edit requests are serialised process-wide.
        private static readonly object _imageEditLock = new();

        // Picture requests run one at a time, first in first out, on the image queue's compute thread, holding
        // _imageEditLock while they run (a Qwen-Image intent question takes it too). A request cancelled while it waits
        // leaves the queue without running; a running one stops at its next step. docs/design/diffusion-runtime.md 3.5.
        private static readonly TensorSharp.Runtime.Scheduling.Diffusion.DiffusionJobQueue _imageQueue =
            new(new TensorSharp.Runtime.Scheduling.Diffusion.DiffusionJobQueueOptions { Name = "image", ComputeLock = _imageEditLock });

        /// <summary>A finished picture request: its upload URL, the PNG's path, its size and how long it took.</summary>
        public sealed record ImageRequestResult(string Url, string OutputPath, int Width, int Height, double ElapsedSeconds)
        {
            /// <summary>The JSON image routes' answer.</summary>
            internal object ToJson() => new { ok = true, url = Url, width = Width, height = Height, elapsedSeconds = ElapsedSeconds };
        }

        /// <summary>
        /// The two refusals every image-edit route starts with, in order: 400 when the
        /// loaded model is not Qwen-Image-2.1, 507 when the upload directory has no
        /// room for the result PNG (checked BEFORE the slow diffusion runs, not after).
        /// Exposed so a transport can refuse before it reads a multipart body; the edit
        /// methods repeat the checks, so calling it first is optional.
        /// </summary>
        public void EnsureImageEditAvailable()
        {
            RequireImageEditModel();
            EnsureImageEditHeadroom(_loggerFactory.CreateLogger("TensorSharp.Server.ImageEdit"), "Image edit rejected: {Reason}");
        }

        /// <summary>
        /// Whether the loaded model makes pictures rather than text: a host that serves
        /// both through one chat route (TensorAgent) decides with this which service a
        /// turn goes to.
        /// </summary>
        public bool LoadedModelMakesImages => _svc.Model is TensorSharp.Models.QwenImage.IImageGenerationModel;

        /// <summary>The loaded image model's declared floor (<see cref="TensorSharp.Models.QwenImage.IImageGenerationModel.MinimumGenerationArea"/>),
        /// or 0: no image model, or one without a floor.</summary>
        public long LoadedImageModelMinimumArea =>
            _svc.Model is TensorSharp.Models.QwenImage.IImageGenerationModel image ? image.MinimumGenerationArea : 0;

        /// <summary>The reference floors the loaded image model's edits take
        /// (<see cref="TensorSharp.Models.QwenImage.IImageGenerationModel.ReferenceFloorRange"/>), or null.</summary>
        public (int Min, int Max)? LoadedImageModelReferenceFloorRange =>
            _svc.Model is TensorSharp.Models.QwenImage.IImageGenerationModel image ? image.ReferenceFloorRange : null;

        /// <summary>The host's authoritative persistent Studio service, shared by chat tools and manual editing.</summary>
        public TensorSharp.Studio.StudioService Studio { get; set; }

        /// <summary>Whether the loaded model makes video clips (see <see cref="LoadedModelMakesImages"/>).</summary>
        public bool LoadedModelMakesVideo => LoadedVideoModel != null;

        /// <summary>
        /// The loaded model when it makes video clips, otherwise null: what it can be given
        /// (keyframes or references, how many, with sound or not) decides how a host turns
        /// a chat message into a <see cref="VideoGenerateStreamAsync(JsonElement, IReadOnlyList{LoraSpec}, CancellationToken)"/> request.
        /// </summary>
        public TensorSharp.Models.Video.IVideoGenerationModel LoadedVideoModel =>
            _svc.Model as TensorSharp.Models.Video.IVideoGenerationModel;

        /// <summary>
        /// Whether a picture or a clip is being made, or is waiting for the model, right now.
        ///
        /// <para>That work runs on worker threads of its own, out of sight of the text
        /// engine whose counters a host asks before it unloads a model. Unloading under a
        /// running generation frees weights a GPU graph is still reading, so a host that
        /// can switch models has to ask this as well. A job counts from the moment it is
        /// accepted, while it waits behind another, until its worker has left the model.</para>
        /// </summary>
        public bool IsGeneratingMedia => _media.Active > 0;

        // The picture and clip jobs: counted from acceptance until their worker leaves the model, each run in a
        // MediaJobTurn (a use of the model and its GPU lock), whichever driver orders them (MediaJobs.cs).
        private readonly MediaJobs _media = new();

        /// <summary>
        /// Ask the loaded image model's own Qwen3-VL-8B which of <paramref name="options"/> fits
        /// the question in <paramref name="system"/> and <paramref name="user"/>
        /// (<see cref="TensorSharp.Models.QwenImage21.QwenImage21DiffusionModel.ChooseAnswer"/>): a host that plans
        /// an image turn from the whole conversation asks it what the newest message wants done.
        /// The options are their texts; the model letters them and asks for a letter itself.
        ///
        /// <para>Null when the loaded model is not Qwen-Image-2.1, when it is being unloaded,
        /// or when it cannot score the question (no GGML backend, an encoder-only text-encoder
        /// GGUF, a question over <see cref="TensorSharp.Models.QwenImage21.QwenImage21DiffusionModel.MaxQuestionTokens"/>);
        /// the caller decides without it. Cancellation and engine failures propagate.</para>
        ///
        /// <para>It is a media job, counted BEFORE the model is read: a host's model switch asks
        /// <see cref="IsGeneratingMedia"/> before it unloads, so a model read first could be
        /// disposed in between. It also holds a use of the model
        /// (<see cref="TensorSharp.Models.ModelBase.TryEnterUse"/>), which an unload waits for,
        /// and it waits for and holds the lock picture requests take, because the model is not
        /// thread-safe and its encoder must not overlap a picture's. A model that started to be
        /// unloaded while the question waited for that lock is not asked.</para>
        /// </summary>
        public async Task<TensorSharp.Models.QwenImage.ImageIntentChoice?> ChooseWithImageModelAsync(
            string system, string user, IReadOnlyList<string> options, CancellationToken cancellationToken)
        {
            var logger = _loggerFactory.CreateLogger("TensorSharp.Server.ImageEdit");
            TensorSharp.Models.QwenImage.ImageIntentChoice? choice;
            long elapsedMs;
            bool retired;
            MediaJobs.Ticket job = _media.Accept();
            try
            {
                if (_svc.Model is not TensorSharp.Models.QwenImage21.QwenImage21DiffusionModel model)
                    return null;
                retired = !model.TryEnterUse();
                if (retired)
                {
                    choice = null;
                    elapsedMs = 0;
                }
                else
                {
                    try
                    {
                        (choice, elapsedMs, retired) = await Task.Run(() =>
                        {
                            lock (_imageEditLock)
                            {
                                cancellationToken.ThrowIfCancellationRequested();
                                // A switch that began while this waited behind a picture is waiting
                                // for this use to end; it is not kept waiting for a question.
                                if (model.IsRetiring)
                                    return ((TensorSharp.Models.QwenImage.ImageIntentChoice?)null, 0L, true);
                                // Timed inside the lock: a wait behind a picture is not the scorer's cost.
                                var scoring = Stopwatch.StartNew();
                                var result = model.ChooseAnswer(system, user, options, cancellationToken);
                                return (result, scoring.ElapsedMilliseconds, false);
                            }
                        }, cancellationToken);
                    }
                    finally
                    {
                        model.ExitUse();
                    }
                }
            }
            finally
            {
                // The awaited worker has left the model (a cancelled request that never started
                // one has nothing to wait for), so the job is over either way.
                job.Dispose();
            }
            if (choice == null)
            {
                logger.LogInformation(LogEventIds.UploadReceived, retired
                    ? "Image turn plan not scored: the image model is being unloaded; the host decides without it"
                    : "Image turn plan not scored: the image model's Qwen3-VL cannot answer this question; the host decides without it");
                return null;
            }
            logger.LogInformation(LogEventIds.UploadReceived,
                "Image turn plan scored by the image model's Qwen3-VL in {Ms} ms over {Tokens} tokens: {Probabilities}",
                elapsedMs, choice.PromptTokens,
                string.Join(", ", choice.Probabilities.Select((p, i) =>
                    string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{i}={p:F2}"))));
            return choice;
        }

        // Every loadable QwenImage21DiffusionModel is a Qwen-Image-2.1 model: earlier Qwen-Image
        // checkpoints are refused at load, so the model type is the whole check.
        private const string NotAnImageModelError = "The loaded model is not a Qwen-Image-2.1 model.";
        private const string NotAGenerationModelError =
            "Text-to-image generation requires an image model (Qwen-Image-2.1 or MiniMax-H3-Image).";

        private TensorSharp.Models.QwenImage.IImageGenerationModel RequireImageEditModel()
        {
            if (_svc.Model is not TensorSharp.Models.QwenImage.IImageGenerationModel { SupportsImageEdit: true } editModel)
                throw new WebUiRequestRejectedException(400, new { error = NotAnImageModelError });
            return editModel;
        }

        private void EnsureImageEditHeadroom(ILogger logger, string rejectionTemplate)
        {
            // Fail before the (slow) diffusion runs, not after: the result PNG
            // has nowhere to go once the upload quota is exhausted.
            if (!_uploads.HasQuotaHeadroom(out string editQuotaError))
            {
                logger.LogWarning(LogEventIds.UploadRejected, rejectionTemplate, editQuotaError);
                throw new WebUiRequestRejectedException(507, new { error = editQuotaError });
            }
        }

        /// <summary>
        /// <c>POST /api/image-edit</c> with a JSON body: <c>{ imagePaths[] | imagePath,
        /// prompt, steps?, cfg?, seed?, targetArea?, keepSourceSize?, referenceFloor?, reuseReferenceKv?, reuseTextEncoderKv?, maskPath?, maskMode?,
        /// maskInvert?, maskFeather?, maskCrop?, maskCropPadding? }</c> where the paths are the
        /// bare server file names <c>/api/upload</c> returned. Runs the loaded Qwen-Image-2.1
        /// model and returns <c>{ ok, url, width, height, elapsedSeconds }</c>. With
        /// multiple images the first drives the output geometry and the prompt can
        /// reference them as "Picture 1", "Picture 2", ... in upload order. A mask applies
        /// only to the first image and retains its original canvas and unselected pixels;
        /// <c>keepSourceSize</c> returns the first image's exact size without one; <c>referenceFloor</c> (MiniMax-H3-Image)
        /// lowers the short side the images are scaled up to before the encoders read them; <c>reuseReferenceKv</c>
        /// (MiniMax-H3-Image, approximate) computes the images' keys and values at the first step only; <c>reuseTextEncoderKv</c>
        /// (MiniMax-H3-Image, approximate) lets the text encoder reuse an earlier edit's keys and values for the same pictures
        /// where they do not give a fresh encode's bits (on ggml_metal the exact reuse runs without it).
        /// </summary>
        public Task<object> ImageEditAsync(JsonElement body, CancellationToken cancellationToken) =>
            ImageRequestAsync(body, generate: false, null, cancellationToken);

        /// <summary>
        /// An edit made with exactly the LoRA plug-ins <paramref name="loras"/>; see
        /// <see cref="ImageEditStreamAsync(JsonElement, IReadOnlyList{LoraSpec}, CancellationToken)"/>.
        /// A set that cannot be applied is a 500 with the reason, and the previous set stays.
        /// </summary>
        public Task<object> ImageEditAsync(JsonElement body, IReadOnlyList<LoraSpec> loras, CancellationToken cancellationToken) =>
            ImageRequestAsync(body, generate: false, loras ?? throw new ArgumentNullException(nameof(loras)), cancellationToken);

        /// <summary>Text-to-image generation with a Qwen-Image-2.1 model.</summary>
        public Task<object> ImageGenerateAsync(JsonElement body, CancellationToken cancellationToken) =>
            ImageRequestAsync(body, generate: true, null, cancellationToken);

        public void EnsureImageGenerationAvailable()
        {
            RequireImageGenerationModel();
            EnsureImageEditHeadroom(_loggerFactory.CreateLogger("TensorSharp.Server.ImageEdit"), "Image generation rejected: {Reason}");
        }

        private TensorSharp.Models.QwenImage.IImageGenerationModel RequireImageGenerationModel()
        {
            if (_svc.Model is not TensorSharp.Models.QwenImage.IImageGenerationModel model)
                throw new WebUiRequestRejectedException(400, new { error = NotAGenerationModelError });
            return model;
        }

        // Shared by plain and streaming routes so size, sampling and negative-prompt
        // settings cannot silently disappear when a client switches transport.
        internal static TensorSharp.Models.QwenImage.QwenImageParams ParseImageParameters(JsonElement body)
        {
            if (body.ValueKind != JsonValueKind.Object)
                throw new WebUiRequestRejectedException(400, new { error = "Expected a JSON object." });
            var p = new TensorSharp.Models.QwenImage.QwenImageParams();
            try
            {
                if (body.TryGetProperty("steps", out var steps)) p.Steps = steps.GetInt32();
                if (body.TryGetProperty("cfg", out var cfg)) p.CfgScale = cfg.GetSingle();
                if (body.TryGetProperty("seed", out var seed)) p.Seed = seed.GetInt64();
                if (body.TryGetProperty("width", out var width)) p.Width = width.GetInt32();
                if (body.TryGetProperty("height", out var height)) p.Height = height.GetInt32();
                p.TargetArea = body.TryGetProperty("targetArea", out var area)
                    ? area.GetInt64() : p.ResolveTargetArea();
                if (body.TryGetProperty("negativePrompt", out var negative)) p.NegativePrompt = negative.GetString() ?? " ";
                if (body.TryGetProperty("keepSourceSize", out var keep)) p.KeepSourceSize = keep.GetBoolean();
                if (body.TryGetProperty("referenceFloor", out var floor) && floor.ValueKind != JsonValueKind.Null)
                    p.ReferenceFloor = floor.GetInt32();
                if (body.TryGetProperty("reuseReferenceKv", out var reuse) && reuse.ValueKind != JsonValueKind.Null)
                    p.ReuseReferenceKv = reuse.GetBoolean();
                if (body.TryGetProperty("reuseTextEncoderKv", out var reuseText) && reuseText.ValueKind != JsonValueKind.Null)
                    p.ReuseTextEncoderKv = reuseText.GetBoolean();
                if (body.TryGetProperty("maskMode", out var mode))
                    p.MaskMode = mode.GetString()?.ToLowerInvariant() switch
                    {
                        "grayscale" => TensorSharp.Models.QwenImage.QwenImageMaskMode.Grayscale,
                        "alpha" => TensorSharp.Models.QwenImage.QwenImageMaskMode.Alpha,
                        _ => throw new WebUiRequestRejectedException(400, new { error = "maskMode must be grayscale (white edits) or alpha (transparent edits)." }),
                    };
                if (body.TryGetProperty("maskInvert", out var invert)) p.MaskInvert = invert.GetBoolean();
                if (body.TryGetProperty("maskFeather", out var feather)) p.MaskFeather = feather.GetInt32();
                if (body.TryGetProperty("maskCrop", out var crop)) p.MaskCrop = crop.GetBoolean();
                if (body.TryGetProperty("maskCropPadding", out var padding)) p.MaskCropPadding = padding.GetInt32();
                if (body.TryGetProperty("maskPreserveSourceAlpha", out var preserve)) p.PreserveSourceAlpha = preserve.GetBoolean();
                if (body.TryGetProperty("maskForegroundMattePath", out var matte)
                    && (matte.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(matte.GetString()) || p.PreserveSourceAlpha))
                    throw new WebUiRequestRejectedException(400, new { error = "maskForegroundMattePath must be an uploaded file name and cannot be combined with maskPreserveSourceAlpha." });
            }
            catch (Exception ex) when (ex is InvalidOperationException or FormatException or OverflowException)
            {
                throw new WebUiRequestRejectedException(400, new { error = "Invalid image-generation parameters: " + ex.Message });
            }
            ValidateImageParameters(p);
            return p;
        }

        private static void ValidateImageParameters(TensorSharp.Models.QwenImage.QwenImageParams p)
        {
            if (p.Steps < 0 || !float.IsFinite(p.CfgScale) || p.CfgScale < 0 || p.TargetArea <= 0)
                throw new WebUiRequestRejectedException(400, new { error = "steps and cfg must be nonnegative; targetArea must be positive." });
            if (p.MaskFeather is < 0 or > 1024 || p.MaskCropPadding is < 0 or > 16384)
                throw new WebUiRequestRejectedException(400, new { error = "maskFeather must be between 0 and 1024; maskCropPadding must be between 0 and 16384 source pixels." });
            const int alignment = 32;
            if (p.Width < 0 || p.Height < 0 || (p.Width == 0) != (p.Height == 0)
                || p.Width % alignment != 0 || p.Height % alignment != 0)
                throw new WebUiRequestRejectedException(400, new { error = $"width and height must both be zero (automatic) or positive multiples of {alignment}." });
            // Both choose the output size; the pipeline refuses the pair as well.
            if (p.KeepSourceSize && (p.Width != 0 || p.Height != 0))
                throw new WebUiRequestRejectedException(400, new { error = "keepSourceSize returns the first image's own size; it cannot be combined with width/height." });
        }

        internal static string ParseImagePrompt(JsonElement body, bool generate)
        {
            if (body.ValueKind != JsonValueKind.Object)
                throw new WebUiRequestRejectedException(400, new { error = "Expected a JSON object." });
            if (body.TryGetProperty("prompt", out var value) && value.ValueKind != JsonValueKind.String)
                throw new WebUiRequestRejectedException(400, new { error = "prompt must be a string." });
            string prompt = value.ValueKind == JsonValueKind.String ? value.GetString() : "";
            if (generate && string.IsNullOrWhiteSpace(prompt))
                throw new WebUiRequestRejectedException(400, new { error = "Text-to-image generation requires a nonempty prompt." });
            if (generate && HasMaskFields(body))
                throw new WebUiRequestRejectedException(400, new { error = "Masks require an input image and /api/image-edit." });
            if (generate && body.TryGetProperty("keepSourceSize", out var keep) && keep.ValueKind == JsonValueKind.True)
                throw new WebUiRequestRejectedException(400, new { error = "keepSourceSize requires an input image and /api/image-edit." });
            if (generate && body.TryGetProperty("referenceFloor", out var floor) && floor.ValueKind != JsonValueKind.Null)
                throw new WebUiRequestRejectedException(400, new { error = "referenceFloor sets the size of reference images' copies; it requires an input image and /api/image-edit." });
            if (generate && body.TryGetProperty("reuseReferenceKv", out var reuse) && reuse.ValueKind == JsonValueKind.True)
                throw new WebUiRequestRejectedException(400, new { error = "reuseReferenceKv keeps an edit's reference images; it requires an input image and /api/image-edit." });
            if (generate && body.TryGetProperty("reuseTextEncoderKv", out var reuseText) && reuseText.ValueKind == JsonValueKind.True)
                throw new WebUiRequestRejectedException(400, new { error = "reuseTextEncoderKv keeps an edit's pictures' text-encoder rows; it requires an input image and /api/image-edit." });
            if (generate && ((body.TryGetProperty("imagePaths", out var images)
                    && images.ValueKind != JsonValueKind.Null
                    && (images.ValueKind != JsonValueKind.Array || images.GetArrayLength() > 0))
                || (body.TryGetProperty("imagePath", out var image) && image.ValueKind != JsonValueKind.Null
                    && (image.ValueKind != JsonValueKind.String || !string.IsNullOrWhiteSpace(image.GetString())))))
                throw new WebUiRequestRejectedException(400, new { error = "Use /api/image-edit for requests with reference images." });
            return prompt;
        }

        private async Task<object> ImageRequestAsync(
            JsonElement body, bool generate, IReadOnlyList<LoraSpec> loras, CancellationToken cancellationToken) =>
            (await TraceImageRequestAsync(generate, image => ImageRequestCoreAsync(body, generate, loras, image, cancellationToken))).ToJson();

        /// <summary>
        /// A picture for the OpenAI image routes (<c>/v1/images/generations</c>, <c>/v1/images/edits</c>): the image
        /// routes' JSON <paramref name="parameters"/> (ParseImageParameters' fields and <c>prompt</c>), with
        /// <paramref name="images"/> (in <c>&lt;Picture n&gt;</c> order) and <paramref name="mask"/> for an edit, through the
        /// same validation, queue and worker as <c>/api/image-generate</c> and <c>/api/image-edit</c>.
        /// </summary>
        public Task<ImageRequestResult> OpenAIImageAsync(
            JsonElement parameters, IReadOnlyList<byte[]> images, byte[]? mask, CancellationToken cancellationToken)
        {
            bool generate = images is not { Count: > 0 };
            return TraceImageRequestAsync(generate, async image =>
            {
                var logger = _loggerFactory.CreateLogger("TensorSharp.Server.ImageEdit");
                var model = generate ? RequireImageGenerationModel() : RequireImageEditModel();
                EnsureImageEditHeadroom(logger, "Image request rejected: {Reason}");
                var p = ParseImageParameters(parameters);
                string prompt = ParseImagePrompt(parameters, generate);
                ValidateMaskPresence(parameters, mask != null);
                if (mask != null)
                {
                    if (generate) throw new WebUiRequestRejectedException(400, new { error = "A mask requires an input image." });
                    p.Mask = DecodeRequestImage(mask, "mask");
                    p.MaskMode = OpenAIMaskMode(p.Mask);
                }
                return await RunImageEditAsync(model, prompt, p, generate ? new List<byte[]>() : images.ToList(), logger, generate,
                    null, image, cancellationToken);
            });
        }

        private async Task<ImageRequestResult> ImageRequestCoreAsync(
            JsonElement body, bool generate, IReadOnlyList<LoraSpec> loras,
            TensorSharp.Models.QwenImage.ImageGenerationTelemetry image, CancellationToken cancellationToken)
        {
            var logger = _loggerFactory.CreateLogger("TensorSharp.Server.ImageEdit");
            var model = generate ? RequireImageGenerationModel() : RequireImageEditModel();
            EnsureImageEditHeadroom(logger, "Image request rejected: {Reason}");
            var p = ParseImageParameters(body);
            string prompt = ParseImagePrompt(body, generate);
            var images = new List<byte[]>();
            if (!generate)
            {
                string error = await ReadUploadedImagesAsync(body, images, cancellationToken);
                if (error != null) throw new WebUiRequestRejectedException(400, new { error });
                await ReadUploadedMaskAsync(body, p, cancellationToken);
            }
            return await RunImageEditAsync(model, prompt, p, images, logger, generate, loras, image, cancellationToken);
        }

        /// <summary>The multipart edit route uses the same validation and worker as JSON.</summary>
        public async Task<object> ImageEditAsync(
            JsonElement parameters, IReadOnlyList<byte[]> images, byte[]? mask, CancellationToken cancellationToken) =>
            (await TraceImageRequestAsync(generate: false, image => ImageEditCoreAsync(parameters, images, mask, image, cancellationToken))).ToJson();

        private async Task<ImageRequestResult> ImageEditCoreAsync(
            JsonElement parameters, IReadOnlyList<byte[]> images, byte[]? mask,
            TensorSharp.Models.QwenImage.ImageGenerationTelemetry image, CancellationToken cancellationToken)
        {
            ArgumentNullException.ThrowIfNull(images);
            if (images.Count == 0)
                throw new WebUiRequestRejectedException(400, new { error = "No image uploaded (field 'image')." });
            var logger = _loggerFactory.CreateLogger("TensorSharp.Server.ImageEdit");
            var model = RequireImageEditModel();
            EnsureImageEditHeadroom(logger, "Image edit rejected: {Reason}");
            var p = ParseImageParameters(parameters);
            string prompt = ParseImagePrompt(parameters, generate: false);
            ValidateMaskPresence(parameters, mask != null);
            if (mask != null) p.Mask = DecodeRequestImage(mask, "mask");
            return await RunImageEditAsync(model, prompt, p, images.ToList(), logger, false, null, image, cancellationToken);
        }

        /// <summary>Compatibility overload for callers supplying decoded multipart fields.</summary>
        public async Task<object> ImageEditAsync(
            string prompt, int steps, float cfg, long seed, long targetArea, IReadOnlyList<byte[]> images, CancellationToken cancellationToken,
            int width = 0, int height = 0, string negativePrompt = null) =>
            (await TraceImageRequestAsync(generate: false, image => ImageEditCoreAsync(
                prompt, steps, cfg, seed, targetArea, images, cancellationToken, width, height, negativePrompt, image))).ToJson();

        private async Task<ImageRequestResult> ImageEditCoreAsync(
            string prompt, int steps, float cfg, long seed, long targetArea, IReadOnlyList<byte[]> images, CancellationToken cancellationToken,
            int width, int height, string negativePrompt, TensorSharp.Models.QwenImage.ImageGenerationTelemetry image)
        {
            if (images == null) throw new ArgumentNullException(nameof(images));
            if (images.Count == 0) throw new WebUiRequestRejectedException(400, new { error = "No image uploaded (field 'image')." });
            var logger = _loggerFactory.CreateLogger("TensorSharp.Server.ImageEdit");
            var model = RequireImageEditModel();
            EnsureImageEditHeadroom(logger, "Image edit rejected: {Reason}");
            var p = new TensorSharp.Models.QwenImage.QwenImageParams
            {
                Steps = steps, CfgScale = cfg, Seed = seed, Width = width, Height = height,
                TargetArea = targetArea, NegativePrompt = negativePrompt ?? " ",
            };
            p.TargetArea = p.ResolveTargetArea();
            ValidateImageParameters(p);
            return await RunImageEditAsync(model, prompt ?? "", p, images.ToList(), logger, false, null, image, cancellationToken);
        }

        /// <summary>
        /// Swap <paramref name="loras"/> into <paramref name="model"/> unless it already carries
        /// that set; null means the caller does not choose plug-ins. Called inside the lock its
        /// requests take (<see cref="_imageEditLock"/> for pictures, the model's
        /// <see cref="ModelBase.GpuComputeLock"/> for clips), so the picture or clip that follows
        /// is made with the set it was asked with, whatever the request it waited behind used.
        /// The model records a set as <see cref="LoraCliFlags.Resolve"/> expands it (a plug-in
        /// manifest becomes its weights and config), so a set given in another form is compared
        /// in that one: compared as given, it reloaded on every picture. <paramref name="what"/>
        /// names the request in the log ("Image request", "Video request").
        /// </summary>
        private static void ApplyLoras(
            ILoraPluginHost model, IReadOnlyList<LoraSpec> loras, ILogger logger, string what)
        {
            if (loras == null || model.LoraSpecs.SequenceEqual(loras))
                return;
            var swap = Stopwatch.StartNew();
            try
            {
                if (model.LoraSpecs.SequenceEqual(LoraCliFlags.Resolve(loras)))
                    return;
                model.SetLoras(loras);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                throw new LoraApplyException("The LoRA plug-ins could not be applied: " + ex.Message, ex);
            }
            logger.LogInformation(LogEventIds.UploadReceived, "{Request}: LoRA plug-ins {Loras} applied in {Seconds:F2}s",
                what, loras.Count == 0 ? "(none)" : string.Join(", ", loras.Select(l => Path.GetFileName(l.Path) + "@" + l.Scale)),
                swap.Elapsed.TotalSeconds);
        }

        /// <summary>
        /// <see cref="ApplyLoras"/> for a clip: null leaves the model's plug-ins as they are; a
        /// model that takes plug-ins (<see cref="ILoraPluginHost"/>) is given exactly
        /// <paramref name="loras"/>, an empty list removing them; a model that takes none refuses
        /// a non-empty set rather than making the clip without it.
        /// </summary>
        private static void ApplyVideoLoras(
            TensorSharp.Models.Video.IVideoGenerationModel model, IReadOnlyList<LoraSpec> loras, ILogger logger)
        {
            if (loras == null)
                return;
            if (model is ILoraPluginHost host)
                ApplyLoras(host, loras, logger, "Video request");
            else if (loras.Count > 0)
                throw new LoraApplyException($"{model.VideoModelFamily} takes no LoRA plug-ins.", null);
        }

        /// <summary>
        /// Refuse to run a job admitted for another sampling recipe. A host that admits a job
        /// against the recipe the model advertised (Studio binds its
        /// <see cref="TensorSharp.Models.Video.VideoSamplingContract.Id"/>) passes that id; the
        /// model's plug-ins may have changed since, and the steps the job was planned with belong
        /// to the old recipe. Null means the caller bound none. Checked after the plug-ins are
        /// applied, under the lock the generation runs in, so nothing can change it in between.
        /// </summary>
        private static void CheckSamplingRecipe(TensorSharp.Models.Video.IVideoGenerationModel model, string expected,
            TensorSharp.Models.Video.VideoClipTelemetry clip = null)
        {
            if (expected == null)
                return;
            string actual = model.SamplingContract?.Id ?? TensorSharp.Models.Video.VideoSamplingContract.NativeId;
            if (!string.Equals(actual, expected, StringComparison.Ordinal))
            {
                clip?.MarkRefused(VideoRefusedSamplingRecipe);
                throw new InvalidOperationException(
                    $"The video model's sampling recipe is {actual}; this job was admitted for {expected}. Refresh and retry.");
            }
        }

        /// <summary>A plug-in set the model refused, or a set for a model that takes none; the
        /// model keeps the set it had.</summary>
        private sealed class LoraApplyException(string message, Exception inner) : InvalidOperationException(message, inner);

        /// <summary><see cref="ApplyLoras"/> for a picture: a model that takes no plug-ins
        /// refuses a non-empty set rather than making the picture without it.</summary>
        private static void ApplyImageLoras(
            TensorSharp.Models.QwenImage.IImageGenerationModel model, IReadOnlyList<LoraSpec> loras, ILogger logger)
        {
            if (loras == null)
                return;
            if (model is ILoraPluginHost host)
                ApplyLoras(host, loras, logger, "Image request");
            else if (loras.Count > 0)
                throw new LoraApplyException($"{model.ImageModelFamily} takes no LoRA plug-ins.", null);
        }

        /// <summary>
        /// A picture's turn on <paramref name="model"/> (<see cref="MediaJobTurn"/>), entered on the image queue's thread
        /// once <paramref name="job"/> runs, as a clip's is under the video lock: refused when the request's model was
        /// switched, or is being unloaded, while it waited; otherwise held, a use of the model and its GPU lock, until the
        /// picture is saved, so an unload waits for it. Its checkpoint is the queue job's.
        /// </summary>
        private MediaJobTurn EnterImageTurn(TensorSharp.Models.QwenImage.IImageGenerationModel model,
            TensorSharp.Runtime.Scheduling.Diffusion.DiffusionJobContext job, TensorSharp.Models.QwenImage.ImageGenerationTelemetry telemetry) =>
            MediaJobTurn.Enter((ModelBase)model, MediaJobKind.Image, () => ReferenceEquals(model, _svc.Model), job.Cancellation,
                refused: telemetry.MarkRefused, cancelled: telemetry.MarkCancelled, checkpoint: job.Checkpoint);

        private async Task<ImageRequestResult> RunImageEditAsync(
            TensorSharp.Models.QwenImage.IImageGenerationModel model,
            string prompt, TensorSharp.Models.QwenImage.QwenImageParams p, List<byte[]> imageBytesList, ILogger logger,
            bool generate, IReadOnlyList<LoraSpec> loras,
            TensorSharp.Models.QwenImage.ImageGenerationTelemetry telemetry, CancellationToken cancellationToken)
        {
            ArgumentNullException.ThrowIfNull(telemetry);
            string outName = $"{(generate ? "generated" : "edit")}-{Guid.NewGuid():N}.png";
            string outPath = Path.Combine(_options.UploadDirectory, outName);
            logger.LogInformation(LogEventIds.UploadReceived,
                "Image request: prompt='{Prompt}' steps={Steps} cfg={Cfg} images={Count} bytes={Bytes}",
                LogContent.Of(prompt), p.Steps, p.CfgScale, imageBytesList.Count, imageBytesList.Sum(b => (long)b.Length));
            telemetry.SetRequest(prompt, p, imageBytesList.Count);
            var sw = Stopwatch.StartNew();
            int w, h;
            MediaJobs.Ticket accepted = _media.Accept();
            try
            {
                (w, h) = await _imageQueue.Submit(job =>
                {
                    // The model this request found, alive and held (as a clip holds its model) until the PNG is saved.
                    using MediaJobTurn turn = EnterImageTurn(model, job, telemetry);
                    var inputs = imageBytesList.ConvertAll(bytes => DecodeRequestImage(bytes, "image"));
                    ValidateImageMaskGeometry(p, inputs);
                    ApplyImageLoras(model, loras, logger);
                    turn.ThrowIfRetiring();
                    // The job's cancellation (the request's, or the queue's) reaches the runtime, which stops at the next
                    // phase, step or VAE tile row.
                    p.CancellationToken = turn.Cancellation;
                    p.OnStep = (_, total, _) =>
                    {
                        // Between steps: the request's cancellation, and a turn for compute work waiting on the model.
                        turn.Checkpoint();
                        telemetry.RecordStep(total);
                    };
                    var output = generate ? model.GenerateImage(prompt, p) : model.EditImage(prompt, inputs, p);
                    TensorSharp.Models.QwenImage.ImageIO.SavePng(outPath, output);
                    telemetry.SetResult(output.Width, output.Height);
                    return (output.Width, output.Height);
                }, null, cancellationToken).Completion;
            }
            catch (MediaModelUnavailableException ex)
            {
                // Switched or being unloaded while the request waited its turn: nothing ran. 503, the server's to fix by
                // loading a model; a client retries once one is.
                logger.LogWarning(LogEventIds.UploadReceived, "Image request refused: {Reason}", ex.Message);
                throw new WebUiRequestRejectedException(503, new { error = ex.Message });
            }
            catch (ArgumentException ex) when (ex is not ArgumentNullException)
            {
                // The pipeline refuses request settings before any encoder or DiT work: a step
                // count a LoRA recipe has no schedule for, a size off the 32-pixel grid. The
                // client's to fix, so a 400 with the reason rather than a 500.
                logger.LogWarning(LogEventIds.UploadReceived, "Image request rejected: {Reason}", ex.Message);
                throw new WebUiRequestRejectedException(400, new { error = ex.Message });
            }
            catch (LoraApplyException ex)
            {
                logger.LogError(LogEventIds.ChatFailed, ex, "Image request failed");
                throw new WebUiRequestRejectedException(500, new { error = ex.Message });
            }
            catch (RequestRefusedException ex)
            {
                // Refused before any phase ran: the device cannot hold the request (a smaller size or quantization can be
                // served). 507, the server's own capacity, with the reason; the model stays loaded and serves the next one.
                logger.LogWarning(LogEventIds.UploadReceived, "Image request refused: {Reason}", ex.Message);
                throw new WebUiRequestRejectedException(507, new { error = ex.Message });
            }
            finally
            {
                // The awaited worker has left the model (a cancelled request that never
                // started one has nothing to wait for), so the job is over either way.
                accepted.Dispose();
            }
            sw.Stop();
            _uploads.RecordFile(outPath);
            string url = BuildUploadUrl(outName);
            logger.LogInformation(LogEventIds.UploadReceived,
                "Image request done: {W}x{H} -> {Url} ({Sec:F1}s)", w, h, LogContent.Of(url), sw.Elapsed.TotalSeconds);
            return new ImageRequestResult(url, outPath, w, h, sw.Elapsed.TotalSeconds);
        }

        /// <summary>
        /// Read the referenced upload(s) from a JSON edit request into <paramref name="images"/>:
        /// <c>imagePaths</c> (array, multi-image) or <c>imagePath</c> (single). References
        /// are the bare server filenames returned by <c>/api/upload</c>; absolute paths from older
        /// clients are accepted when they resolve inside the upload directory. Returns an error
        /// message, or null on success.
        /// </summary>
        internal async Task<string> ReadUploadedImagesAsync(JsonElement root, List<byte[]> images, CancellationToken ct)
        {
            var paths = new List<string>();
            if (root.TryGetProperty("imagePaths", out var ips))
            {
                if (ips.ValueKind != JsonValueKind.Array)
                    return "imagePaths must be an array of uploaded file names.";
                foreach (var el in ips.EnumerateArray())
                {
                    if (el.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(el.GetString()))
                        paths.Add(el.GetString());
                    else return "imagePaths must contain nonempty uploaded file names.";
                }
            }
            if (paths.Count == 0 && root.TryGetProperty("imagePath", out var ip))
            {
                if (ip.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(ip.GetString()))
                    return "imagePath must reference a previously uploaded file.";
                paths.Add(ip.GetString());
            }
            if (paths.Count == 0)
                return "imagePath (or imagePaths) must reference a previously uploaded file.";

            foreach (var path in paths)
            {
                if (!UploadFileReference.TryResolve(_options.UploadDirectory, path, out string full) || !File.Exists(full))
                    return "imagePath must reference a previously uploaded file.";
                images.Add(await File.ReadAllBytesAsync(full, ct));
            }
            return null;
        }

        private static bool HasMaskFields(JsonElement body) =>
            body.TryGetProperty("maskPath", out _) || body.TryGetProperty("maskMode", out _)
            || body.TryGetProperty("maskInvert", out _) || body.TryGetProperty("maskFeather", out _)
            || body.TryGetProperty("maskCrop", out _) || body.TryGetProperty("maskCropPadding", out _)
            || body.TryGetProperty("maskPreserveSourceAlpha", out _) || body.TryGetProperty("maskForegroundMattePath", out _);

        internal static void ValidateMaskPresence(JsonElement body, bool hasMask)
        {
            if (!hasMask && HasMaskFields(body))
                throw new WebUiRequestRejectedException(400, new { error = "Mask options require maskPath (JSON) or a mask file (multipart)." });
        }

        internal async Task ReadUploadedMaskAsync(JsonElement body, TensorSharp.Models.QwenImage.QwenImageParams p, CancellationToken ct)
        {
            bool hasMask = body.TryGetProperty("maskPath", out var maskPath);
            ValidateMaskPresence(body, hasMask);
            if (!hasMask) return;
            p.Mask = await DecodeUploadedMaskAsync(maskPath, "maskPath", "mask", ct);
            if (body.TryGetProperty("maskForegroundMattePath", out var mattePath))
                p.ForegroundMatte = await DecodeUploadedMaskAsync(mattePath, "maskForegroundMattePath", "foreground matte", ct);
        }

        private async Task<TensorSharp.Models.QwenImage.RgbImage> DecodeUploadedMaskAsync(JsonElement path, string field,
            string kind, CancellationToken ct)
        {
            if (path.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(path.GetString())
                || !UploadFileReference.TryResolve(_options.UploadDirectory, path.GetString(), out string full)
                || !File.Exists(full))
                throw new WebUiRequestRejectedException(400, new { error = $"{field} must reference a previously uploaded file." });
            var info = new FileInfo(full);
            if (info.Length == 0 || info.Length > _uploads.MaxFileBytes)
                throw new WebUiRequestRejectedException(400, new { error = kind == "mask" ? "Mask is empty or exceeds the upload size limit." : "Foreground matte is empty or exceeds the upload size limit." });
            return DecodeRequestImage(await File.ReadAllBytesAsync(full, ct), kind);
        }

        /// <summary>
        /// How <c>/v1/images/edits</c> reads its <c>mask</c>: OpenAI's convention, where the fully transparent pixels are the
        /// ones edited (alpha mode), for a mask with any pixel that is not opaque; a mask with no alpha, or an opaque one,
        /// is read as the image routes' default, white edits and black keeps (grayscale).
        /// </summary>
        internal static TensorSharp.Models.QwenImage.QwenImageMaskMode OpenAIMaskMode(TensorSharp.Models.QwenImage.RgbImage mask)
        {
            ArgumentNullException.ThrowIfNull(mask);
            return mask.Alpha != null && Array.Exists(mask.Alpha, a => a < 1f)
                ? TensorSharp.Models.QwenImage.QwenImageMaskMode.Alpha
                : TensorSharp.Models.QwenImage.QwenImageMaskMode.Grayscale;
        }

        private static TensorSharp.Models.QwenImage.RgbImage DecodeRequestImage(byte[] bytes, string field)
        {
            try { return TensorSharp.Models.QwenImage.ImageIO.Decode(bytes, preserveAlpha: true); }
            catch (Exception ex) when (ex is not OutOfMemoryException and not OperationCanceledException)
            { throw new WebUiRequestRejectedException(400, new { error = $"Cannot decode {field} image: {ex.Message}" }); }
        }

        private static void ValidateImageMaskGeometry(TensorSharp.Models.QwenImage.QwenImageParams p,
            IReadOnlyList<TensorSharp.Models.QwenImage.RgbImage> images)
        {
            if (p.Mask == null) return;
            if (images.Count == 0)
                throw new ArgumentException("A mask requires a first reference image to edit.");
            var source = images[0];
            // Match the runtime's geometry check before a per-request adapter selection
            // mutates the model. The pipeline still owns mask preparation and pooling.
            if (source.Width <= 0 || source.Height <= 0 || p.Mask.Width != source.Width || p.Mask.Height != source.Height)
                throw new ArgumentException("The mask must have exactly the same width and height as the first reference image.");
            if (p.ForegroundMatte is { } matte && (source.Width != matte.Width || source.Height != matte.Height))
                throw new ArgumentException("The foreground matte must match the source canvas.");
        }

        // A live denoising frame surfaced from the edit worker to the stream: a progress tick
        // (Png == null) or a decoded preview image; the terminal frame carries the final result.
        private sealed class EditFrame
        {
            public int Step, Total, Width, Height;
            public byte[] Png;        // preview PNG bytes (null = progress-only tick)
            public bool Final;        // true on the terminal frame
            public string Url;        // final image URL (Final only)
            public double Seconds;    // total elapsed (Final only)
            public string Error;      // set if the edit threw
        }

        /// <summary>
        /// <c>POST /api/image-edit/stream</c> — same JSON body as
        /// <see cref="ImageEditAsync(JsonElement, CancellationToken)"/> but a stream of
        /// frames so the Web UI can show live denoising progress: an
        /// <c>{ imageEdit, step, total, image?, width, height }</c> frame per step (with a
        /// decoded snapshot on throttled steps) and a final
        /// <c>{ done, url, width, height, elapsedSeconds }</c>. Refusals are
        /// <c>{ done, error }</c> frames, never exceptions: the original route had
        /// already started its response by then, and the page treats both alike.
        /// </summary>
        public IAsyncEnumerable<object> ImageEditStreamAsync(JsonElement body, CancellationToken cancellationToken) =>
            ImageRequestStreamAsync(body, false, null, cancellationToken);

        public IAsyncEnumerable<object> ImageGenerateStreamAsync(JsonElement body, CancellationToken cancellationToken) =>
            ImageRequestStreamAsync(body, true, null, cancellationToken);

        /// <summary>
        /// An edit made with exactly the LoRA plug-ins <paramref name="loras"/> (an empty list
        /// means none), for a host that chooses them per picture rather than at startup
        /// (<c>--lora</c>). The set is swapped in under the same lock as the run, so a picture
        /// that waited behind another is made with the set it was asked with, and an unchanged
        /// set costs nothing. Pass absolute paths: specs are compared as the model records them
        /// (<see cref="TensorSharp.Models.QwenImage21.QwenImage21DiffusionModel.LoraSpecs"/>). A set that
        /// cannot be applied ends the stream with the reason, and the previous set stays.
        /// </summary>
        public IAsyncEnumerable<object> ImageEditStreamAsync(JsonElement body, IReadOnlyList<LoraSpec> loras, CancellationToken cancellationToken) =>
            ImageRequestStreamAsync(body, false, loras ?? throw new ArgumentNullException(nameof(loras)), cancellationToken);

        /// <summary>A picture from words with exactly the LoRA plug-ins <paramref name="loras"/>;
        /// see <see cref="ImageEditStreamAsync(JsonElement, IReadOnlyList{LoraSpec}, CancellationToken)"/>.</summary>
        public IAsyncEnumerable<object> ImageGenerateStreamAsync(JsonElement body, IReadOnlyList<LoraSpec> loras, CancellationToken cancellationToken) =>
            ImageRequestStreamAsync(body, true, loras ?? throw new ArgumentNullException(nameof(loras)), cancellationToken);

        private async IAsyncEnumerable<object> ImageRequestStreamAsync(
            JsonElement body, bool generate, IReadOnlyList<LoraSpec> loras,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var logger = _loggerFactory.CreateLogger("TensorSharp.Server.ImageEdit");
            var ct = cancellationToken;
            // Held in a local (an iterator's ambient activity does not survive a yield). Ended
            // here for a refusal, before its frame, and by the worker once that starts: a
            // consumer that stops reading disposes this iterator without waiting for the picture.
            var imageTelemetry = StartImageRequest(generate);

            if (_svc.Model is not TensorSharp.Models.QwenImage.IImageGenerationModel editModel
                || (!generate && !editModel.SupportsImageEdit))
            {
                imageTelemetry.MarkRefused(ImageRefusedNotImageModel);
                imageTelemetry.Dispose();
                yield return new { done = true, error = generate ? NotAGenerationModelError : NotAnImageModelError };
                yield break;
            }

            if (!_uploads.HasQuotaHeadroom(out string editStreamQuotaError))
            {
                logger.LogWarning(LogEventIds.UploadRejected, "Image edit (stream) rejected: {Reason}", editStreamQuotaError);
                imageTelemetry.MarkRefused(MediaRefusedUploadQuota);
                imageTelemetry.Dispose();
                yield return new { done = true, error = editStreamQuotaError };
                yield break;
            }

            string prompt = null;
            TensorSharp.Models.QwenImage.QwenImageParams p = null;
            var imageBytesList = new List<byte[]>();
            string parseError = null;
            bool cancelledWhileReading = false;
            try
            {
                p = ParseImageParameters(body);
                prompt = ParseImagePrompt(body, generate);
                if (!generate)
                {
                    parseError = await ReadUploadedImagesAsync(body, imageBytesList, ct);
                    if (parseError == null) await ReadUploadedMaskAsync(body, p, ct);
                }
            }
            catch (WebUiRequestRejectedException ex) { parseError = ex.Message; }
            // The client went away while its uploads were read: a cancellation, not a bad request.
            catch (OperationCanceledException) when (ct.IsCancellationRequested) { cancelledWhileReading = true; }
            catch (Exception ex) { parseError = "Bad request: " + ex.Message; }
            if (cancelledWhileReading)
            {
                imageTelemetry.MarkCancelled();
                imageTelemetry.Dispose();
                yield break;
            }
            if (parseError != null)
            {
                imageTelemetry.MarkRefused(MediaRefusedInvalidRequest);
                imageTelemetry.Dispose();
                yield return new { done = true, error = parseError };
                yield break;
            }

            string outName = $"{(generate ? "generated" : "edit")}-{Guid.NewGuid():N}.png";
            string outPath = Path.Combine(_options.UploadDirectory, outName);
            logger.LogInformation(LogEventIds.UploadReceived,
                "Image edit (stream): prompt='{Prompt}' steps={Steps} cfg={Cfg} images={Count} bytes={Bytes}",
                LogContent.Of(prompt), p.Steps, p.CfgScale, imageBytesList.Count, imageBytesList.Sum(b => (long)b.Length));
            imageTelemetry.SetRequest(prompt, p, imageBytesList.Count);

            // The edit worker pushes frames into this channel; the stream drains it. The callback
            // never blocks on the consumer (unbounded TryWrite) so it can't stall the denoise.
            var channel = Channel.CreateUnbounded<EditFrame>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
            // steps == 0 means "auto": the pipeline resolves the real count itself (40 for
            // Qwen-Image-2.1, 8 for Turbo, a LoRA recipe's own count), so request the full preview budget and let the pipeline's
            // interval math fit it to the resolved steps. Clamping against the raw 0 here
            // disabled previews entirely for auto-step requests (the Web UI default).
            int previewCount = p.Steps > 0 ? Math.Clamp(p.Steps - 1, 0, 8) : 8;

            MediaJobs.Ticket accepted = _media.Accept();
            var editTask = Task.Run(async () =>
            {
                var sw = Stopwatch.StartNew();
                try
                {
                    // The model is not thread-safe: the request waits its turn in the image queue (shared with ImageEditAsync).
                    await _imageQueue.Submit(job =>
                    {
                        // The model this request found, alive and held until the PNG is saved (as in RunImageEditAsync).
                        using MediaJobTurn turn = EnterImageTurn(editModel, job, imageTelemetry);
                        var inputs = imageBytesList.ConvertAll(bytes => DecodeRequestImage(bytes, "image"));
                        job.Cancellation.ThrowIfCancellationRequested();
                        ValidateImageMaskGeometry(p, inputs);
                        ApplyImageLoras(editModel, loras, logger);
                        turn.ThrowIfRetiring();
                        p.PreviewCount = previewCount;
                        p.CancellationToken = turn.Cancellation;
                        p.OnStep = (step, total, preview) =>
                            {
                                turn.Checkpoint();
                                imageTelemetry.RecordStep(total);
                                // Preview encoding is best-effort: a failure here must degrade to a
                                // plain progress tick (like the pipeline's own preview-decode guard),
                                // not abort a nearly-finished edit.
                                byte[] png = null;
                                if (preview != null)
                                {
                                    try { png = TensorSharp.Models.QwenImage.ImageIO.EncodePng(preview); }
                                    catch (Exception ex) { logger.LogWarning(LogEventIds.ChatFailed, ex, "Preview PNG encode failed; sending progress tick only"); }
                                }
                                channel.Writer.TryWrite(new EditFrame
                                {
                                    Step = step, Total = total, Png = png,
                                    Width = png != null ? preview.Width : 0, Height = png != null ? preview.Height : 0,
                                });
                            };
                        var output = generate ? editModel.GenerateImage(prompt, p) : editModel.EditImage(prompt, inputs, p);
                        TensorSharp.Models.QwenImage.ImageIO.SavePng(outPath, output);
                        _uploads.RecordFile(outPath);
                        imageTelemetry.SetResult(output.Width, output.Height);
                        channel.Writer.TryWrite(new EditFrame
                        {
                            Final = true, Url = BuildUploadUrl(outName),
                            Width = output.Width, Height = output.Height, Seconds = sw.Elapsed.TotalSeconds,
                        });
                        return true;
                    }, null, ct).Completion;
                }
                catch (OperationCanceledException)
                {
                    imageTelemetry.MarkCancelled();
                    channel.Writer.TryWrite(new EditFrame { Final = true, Error = "cancelled" });
                }
                catch (MediaModelUnavailableException ex)
                {
                    // Switched or being unloaded while the request waited: refused (and marked so) before anything ran.
                    logger.LogWarning(LogEventIds.UploadReceived, "Image edit (stream) refused: {Reason}", ex.Message);
                    channel.Writer.TryWrite(new EditFrame { Final = true, Error = ex.Message });
                }
                catch (Exception ex)
                {
                    MarkImageEnded(imageTelemetry, ex);
                    logger.LogError(LogEventIds.ChatFailed, ex, "Image edit (stream) failed");
                    channel.Writer.TryWrite(new EditFrame { Final = true, Error = ex.Message });
                }
                finally
                {
                    accepted.Dispose();
                    imageTelemetry.Dispose();
                    channel.Writer.Complete();
                }
            }, CancellationToken.None);

            // Frames are yielded outside the try below because an iterator may not yield
            // from inside a try that has a catch; only the wait on the channel is guarded.
            while (true)
            {
                EditFrame f;
                try
                {
                    if (!await channel.Reader.WaitToReadAsync(ct))
                        break;
                    if (!channel.Reader.TryRead(out f))
                        continue;
                }
                catch (OperationCanceledException)
                {
                    // Consumer disconnected; the worker observes ct via OnStep and unwinds.
                    break;
                }

                if (f.Final)
                {
                    if (f.Error == "cancelled") break;
                    if (f.Error != null)
                        yield return new { done = true, error = f.Error };
                    else
                        yield return new { done = true, url = f.Url, width = f.Width, height = f.Height, elapsedSeconds = f.Seconds };
                    logger.LogInformation(LogEventIds.UploadReceived,
                        "Image edit (stream) done: {W}x{H} -> {Url} ({Sec:F1}s)", f.Width, f.Height, LogContent.Of(f.Url), f.Seconds);
                }
                else
                {
                    string image = f.Png != null ? "data:image/png;base64," + Convert.ToBase64String(f.Png) : null;
                    if (generate)
                        yield return new { imageGenerate = true, step = f.Step, total = f.Total, image, width = f.Width, height = f.Height };
                    else
                        yield return new { imageEdit = true, step = f.Step, total = f.Total, image, width = f.Width, height = f.Height };
                }
            }

            // Drain the worker so its lock/VRAM is released before the next request (it finishes
            // promptly once cancellation is seen). Swallow — any error was already streamed.
            try { await editTask; } catch { /* already reported */ }
        }

        // ---- Text-to-video (Wan) ---------------------------------------------

        // The model is not thread-safe; generations are serialised process-wide.
        private static readonly object _videoGenLock = new();

        private sealed class VideoFrame
        {
            public int Step, Total;
            public bool Final;
            public string Url;
            // Sidecar WAV for models that generate an audio track jointly with the video,
            // and whether the same track also went inside the MP4.
            public string AudioUrl;
            public bool AudioMuxed;
            public int Width, Height, Frames, Fps;
            public long Seed;
            public string Codec;
            public double Seconds;
            public string Error;
            // Live progress detail (see VideoGenerationProgress): which phase is running, how long
            // it has been running and the projected time left. A 720p/121-frame pass
            // is minutes long, so without these the UI has nothing to show between steps.
            public string Phase, Detail;
            public double Elapsed, Eta = -1;
        }

        /// <summary>
        /// The 400 every video route starts with when the loaded model cannot generate
        /// video. Exposed so a transport can refuse before it reads a body; the video
        /// methods repeat the check, so calling it first is optional.
        /// </summary>
        public void EnsureVideoGenerationAvailable() => RequireVideoModel();

        /// <summary>Fresh copies keep Studio's capability resolution from changing chat request defaults.</summary>
        internal TensorSharp.Models.Video.VideoGenerationParams VideoDefaults => VideoGenerationParamsParser.CreateDefaults(_options);

        private TensorSharp.Models.Video.IVideoGenerationModel RequireVideoModel()
        {
            if (_svc.Model is not TensorSharp.Models.Video.IVideoGenerationModel videoModel)
                throw new WebUiRequestRejectedException(400, new { error = "The loaded model is not a video-generation model." });
            return videoModel;
        }

        /// <summary>
        /// <c>POST /api/video-generate</c> — JSON <c>{ prompt, width?, height?, frames?, steps?,
        /// cfg?, seed?, fps?, flowShift?, negativePrompt?, videoMode?, imagePath?, ... }</c>. Runs the
        /// loaded Wan / MiniMax-H3 model and returns <c>{ ok, url, audioUrl, width, height,
        /// frames, fps, seed, codec, elapsedSeconds }</c>. A request the model can explain
        /// (wrong checkpoint for the mode, a mode without its inputs) is a 400 carrying
        /// that explanation, not a 500. The non-streaming generation runs to completion;
        /// cancellation is honoured by <see cref="VideoGenerateStreamAsync(JsonElement, CancellationToken)"/>.
        /// </summary>
        public Task<object> VideoGenerateAsync(JsonElement body, CancellationToken cancellationToken) =>
            VideoGenerateAsync(body, null, cancellationToken);

        /// <summary>
        /// <see cref="VideoGenerateAsync(JsonElement, CancellationToken)"/> made with exactly the
        /// LoRA plug-ins <paramref name="loras"/> (an empty list removes the model's; null leaves
        /// them as they are). The set is applied under the lock the clip runs in, so the clip is
        /// made with it whatever the request it waited behind used. A set that cannot be applied
        /// is a 500 with the reason, as for pictures, and the previous set stays; a request that
        /// contradicts the plug-in's sampling recipe is a 400 with the model's explanation.
        /// </summary>
        public async Task<object> VideoGenerateAsync(JsonElement body, IReadOnlyList<LoraSpec> loras, CancellationToken cancellationToken)
        {
            var logger = _loggerFactory.CreateLogger("TensorSharp.Server.VideoGenerate");
            if (LoadedVideoModel == null)
                RecordVideoRefusal(VideoRefusedNotVideoModel);
            var videoModel = RequireVideoModel();

            string prompt = body.TryGetProperty("prompt", out var pr) ? pr.GetString() ?? "" : "";
            if (string.IsNullOrWhiteSpace(prompt))
            {
                RecordVideoRefusal(MediaRefusedInvalidRequest);
                throw new WebUiRequestRejectedException(400, new { error = "prompt is required." });
            }
            var p = VideoGenerationParamsParser.Parse(body, _options, out string imgError);
            imgError ??= VideoImageConditionsError(videoModel, p);
            if (imgError != null)
            {
                RecordVideoRefusal(MediaRefusedInvalidRequest, p);
                throw new WebUiRequestRejectedException(400, new { error = imgError });
            }
            if (TensorSharp.Models.WanVideo.VideoIO.Mp4ExportUnavailableReason() is string exportError)
            {
                logger.LogWarning(LogEventIds.VideoGenerateRejected, "Video generate rejected: {Reason}", exportError);
                RecordVideoRefusal(VideoRefusedExportUnavailable, p);
                throw VideoExportUnavailable(exportError);
            }

            if (!_uploads.HasQuotaHeadroom(out string videoQuotaError))
            {
                logger.LogWarning(LogEventIds.VideoGenerateRejected, "Video generate rejected: {Reason}", videoQuotaError);
                RecordVideoRefusal(MediaRefusedUploadQuota, p);
                throw new WebUiRequestRejectedException(507, new { error = videoQuotaError });
            }

            logger.LogInformation(LogEventIds.VideoGenerateStarted,
                "Video generate: prompt='{Prompt}' {W}x{H}x{F} steps={Steps} i2v={I2V}",
                LogContent.Of(prompt), p.Width, p.Height, p.Frames, p.Steps, p.ImageBytes != null);

            VideoGenerationResult result;
            try
            {
                result = await GenerateVideoCoreAsync(videoModel, prompt, p, loras, expectedSamplingRecipe: null);
            }
            catch (LoraApplyException ex)
            {
                logger.LogError(LogEventIds.ChatFailed, ex, "Video generate failed");
                throw new WebUiRequestRejectedException(500, new { error = ex.Message });
            }
            catch (Exception ex) when (IsVideoRequestRejection(ex))
            {
                // These carry the model's own explanation of what the request asked for
                // and why this checkpoint cannot do it — which checkpoint to load, which
                // flag to drop. Swallowing them into a generic 500 would throw away the
                // only thing that tells the caller how to fix it.
                logger.LogWarning(LogEventIds.VideoGenerateRejected, ex, "Video generate rejected");
                throw new WebUiRequestRejectedException(400, new { error = ex.Message });
            }

            logger.LogInformation(LogEventIds.VideoGenerateCompleted,
                "Video generate done: {F} frames -> {Url} ({Sec:F1}s)", result.Frames, LogContent.Of(result.Url), result.ElapsedSeconds);
            return new
            {
                ok = true, url = result.Url, audioUrl = result.AudioUrl, audioMuxed = result.AudioMuxed,
                width = result.Width, height = result.Height,
                frames = result.Frames, fps = result.Fps,
                seed = result.Seed, codec = result.Codec,
                elapsedSeconds = result.ElapsedSeconds,
            };
        }

        /// <summary>
        /// The generation itself, for a transport with its own envelope (the Server's
        /// OpenAI-shaped <c>/v1/videos/generations</c>): the loaded model must be a
        /// video model (400 otherwise) and the upload directory must have headroom
        /// (507); the model's own rejections propagate unwrapped so the caller can shape them.
        /// </summary>
        public Task<VideoGenerationResult> GenerateVideoAsync(string prompt, TensorSharp.Models.Video.VideoGenerationParams parameters, TensorSharp.Models.Video.IVideoGenerationModel expectedModel = null) =>
            GenerateVideoAsync(prompt, parameters, expectedModel, null, null);

        /// <summary>
        /// <see cref="GenerateVideoAsync(string, TensorSharp.Models.Video.VideoGenerationParams, TensorSharp.Models.Video.IVideoGenerationModel)"/>
        /// made with exactly the LoRA plug-ins <paramref name="loras"/> (an empty list removes the
        /// model's; null leaves them as they are), for a job admitted against the sampling recipe
        /// <paramref name="expectedSamplingRecipe"/> (a
        /// <see cref="TensorSharp.Models.Video.VideoSamplingContract.Id"/>; null binds none). The
        /// set is applied and the recipe checked under the lock the clip runs in; a set the model
        /// refuses, or a recipe that is no longer the model's, throws
        /// <see cref="InvalidOperationException"/> before anything is generated.
        /// <paramref name="lastFramePath"/>, when given, also receives the clip's last frame as a
        /// lossless PNG of the pixels the video was encoded from (Video Studio continues a chain on it).
        /// </summary>
        public Task<VideoGenerationResult> GenerateVideoAsync(
            string prompt, TensorSharp.Models.Video.VideoGenerationParams parameters,
            TensorSharp.Models.Video.IVideoGenerationModel expectedModel,
            IReadOnlyList<LoraSpec> loras, string expectedSamplingRecipe, string lastFramePath = null)
        {
            if (parameters == null) throw new ArgumentNullException(nameof(parameters));
            if (LoadedVideoModel == null)
                RecordVideoRefusal(VideoRefusedNotVideoModel, parameters);
            var videoModel = RequireVideoModel();
            if (expectedModel != null && !ReferenceEquals(expectedModel, videoModel))
            {
                RecordVideoRefusal(VideoRefusedModelChanged, parameters);
                throw new InvalidOperationException("The selected video model changed before generation began.");
            }
            string conditioningError = VideoImageConditionsError(videoModel, parameters);
            if (conditioningError != null)
            {
                RecordVideoRefusal(MediaRefusedInvalidRequest, parameters);
                throw new WebUiRequestRejectedException(400, new { error = conditioningError });
            }
            if (TensorSharp.Models.WanVideo.VideoIO.Mp4ExportUnavailableReason() is string exportError)
            {
                RecordVideoRefusal(VideoRefusedExportUnavailable, parameters);
                throw VideoExportUnavailable(exportError);
            }
            if (!_uploads.HasQuotaHeadroom(out string quotaError))
            {
                RecordVideoRefusal(MediaRefusedUploadQuota, parameters);
                throw new WebUiRequestRejectedException(507, new { error = quotaError });
            }
            return GenerateVideoCoreAsync(videoModel, prompt ?? "", parameters, loras, expectedSamplingRecipe, lastFramePath);
        }

        /// <summary>
        /// Run <paramref name="generate"/> on <paramref name="videoModel"/> under the guard every
        /// clip takes, the plain and the streamed path alike. Generations are serialised
        /// (<see cref="_videoGenLock"/>, the video path's own driver); inside it the clip runs in
        /// the turn every media job takes (<see cref="MediaJobTurn"/>, shared with the pictures):
        /// a request that waited behind another must still find its model loaded, so a model
        /// switched or unloaded meanwhile is refused rather than used, and the clip holds a use of
        /// the model (<see cref="ModelBase.TryEnterUse"/>), which an unload waits for, and its
        /// <see cref="ModelBase.GpuComputeLock"/>, which the unload takes to dispose: the plug-ins,
        /// the recipe check, the generation and the save all run with the model alive. An unload
        /// that began while the plug-ins were being applied (a MiniMax-H3 adapter takes seconds to
        /// pack) is checked for again before the clip, so it is not kept waiting for a whole
        /// generation. <paramref name="generate"/> gets the turn: its cancellation for the model,
        /// and its checkpoint for the step reports.
        /// </summary>
        private T RunVideoGeneration<T>(
            TensorSharp.Models.Video.IVideoGenerationModel videoModel, IReadOnlyList<LoraSpec> loras,
            string expectedSamplingRecipe, ILogger logger, TensorSharp.Models.Video.VideoClipTelemetry clip,
            CancellationToken cancellationToken, Func<MediaJobTurn, T> generate)
        {
            // The wait for the lock is the clip's video.queue span, built once the lock is held
            // (nothing runs during a Monitor wait to record it), and the queue gauge. The wait
            // cannot be cancelled, so a request stopped while it waits stays counted until then.
            DateTime queuedUtc = DateTime.UtcNow;
            Interlocked.Increment(ref _videoGenWaiting);
            lock (_videoGenLock)
            {
                Interlocked.Decrement(ref _videoGenWaiting);
                clip?.AddChild(VideoQueueSpanName, queuedUtc, DateTime.UtcNow);
                // A request stopped while it waited behind another does not start; one whose model
                // was switched or is being unloaded meanwhile is refused.
                using MediaJobTurn turn = MediaJobTurn.Enter((ModelBase)videoModel, MediaJobKind.Video,
                    () => ReferenceEquals(videoModel, _svc.Model), cancellationToken,
                    refused: code => clip?.MarkRefused(code), cancelled: () => clip?.MarkCancelled());
                ApplyVideoLorasTraced(videoModel, loras, logger, clip);
                turn.ThrowIfRetiring();
                CheckSamplingRecipe(videoModel, expectedSamplingRecipe, clip);
                try
                {
                    return generate(turn);
                }
                catch (Exception ex)
                {
                    // The generation helper marks the model's own failure; this also
                    // covers the export, the last frame and a stop after the model returned.
                    clip?.MarkFailed(ex);
                    throw;
                }
            }
        }

        private async Task<VideoGenerationResult> GenerateVideoCoreAsync(
            TensorSharp.Models.Video.IVideoGenerationModel videoModel, string prompt, TensorSharp.Models.Video.VideoGenerationParams p,
            IReadOnlyList<LoraSpec> loras, string expectedSamplingRecipe, string lastFramePath = null)
        {
            var logger = _loggerFactory.CreateLogger("TensorSharp.Server.VideoGenerate");
            string outName = $"video-{Guid.NewGuid():N}.mp4";
            string outPath = Path.Combine(_options.UploadDirectory, outName);

            // The clip, from before its wait for the video lock until the MP4 and last frame are
            // saved. Started inside this async method so it is current here and on the worker,
            // never in the caller's flow; everything under it takes it as an explicit parent.
            var clip = StartVideoClip(p, prompt);
            var sw = Stopwatch.StartNew();
            MediaJobs.Ticket accepted = _media.Accept();
            (TensorSharp.Models.WanVideo.GeneratedVideo video, string codec, bool audioMuxed) result;
            try
            {
                result = await Task.Run(() => RunVideoGeneration(
                    videoModel, loras, expectedSamplingRecipe, logger, clip, p.CancellationToken, _ =>
                    {
                        // The caller's token (a Studio job's, a host's request's) is the turn's: the model has it already.
                        var video = TensorSharp.Models.Video.VideoGenerationTelemetry.Generate(videoModel, prompt, p, clip, logger);
                        p.CancellationToken.ThrowIfCancellationRequested();
                        string codec = SaveVideoMp4(clip, outPath, video, out bool audioMuxed);
                        if (lastFramePath != null)
                        {
                            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(lastFramePath)));
                            TensorSharp.Models.QwenImage.ImageIO.SavePng(lastFramePath, video.Frames[^1]);
                        }
                        return (video, codec, audioMuxed);
                    }));
            }
            finally
            {
                accepted.Dispose();
                clip.Dispose();
            }
            sw.Stop();
            _uploads.RecordFile(outPath);

            string url = BuildUploadUrl(outName);
            string audioUrl = SaveAudioSidecar(result.video.Audio, outName);
            return new VideoGenerationResult(
                url, audioUrl, outPath,
                result.video.Frames[0].Width, result.video.Frames[0].Height,
                result.video.Frames.Length, result.video.Fps, result.video.Seed, result.codec,
                sw.Elapsed.TotalSeconds, result.audioMuxed, lastFramePath);
        }

        // A generation request the loaded model can explain rather than an internal
        // failure: the wrong checkpoint for the requested mode, a mode without its
        // inputs, or a conditioning kind this build does not implement yet.
        private static bool IsVideoRequestRejection(Exception ex) =>
            ex is ArgumentException or InvalidOperationException or NotSupportedException;

        /// <summary>A 503 for a clip this machine could not save: no encoder can write an MP4
        /// (no FFmpeg, and no OpenCV, as on Windows on Arm). It is refused before generation,
        /// which can take minutes, rather than failing after it.</summary>
        private static WebUiRequestRejectedException VideoExportUnavailable(string reason) =>
            new(503, new { code = "video_export_unavailable", error = reason });

        private static string VideoImageConditionsError(
            TensorSharp.Models.Video.IVideoGenerationModel model,
            TensorSharp.Models.Video.VideoGenerationParams parameters)
        {
            if (parameters.ImageConditions is not { Count: > 0 }) return null;
            if (!model.SupportsKeyframeConditioning)
                return "The loaded video model does not accept image keyframes at arbitrary frame positions.";
            if (model.MaxReferenceImages > 0 && parameters.ImageConditions.Count > model.MaxReferenceImages)
                return $"The loaded video model accepts up to {model.MaxReferenceImages} image keyframes.";
            return null;
        }

        // Models that generate audio jointly with the video hand back a track alongside
        // the frames. It is always written as a sidecar WAV, which writes everywhere and
        // which a client can play or mux as it likes. Where the platform's encoder can
        // also put the track inside the MP4 (AVAssetWriter on Apple) it does that as well,
        // and the reply says so. Desktop FFmpeg also muxes the generated track.
        private string SaveAudioSidecar(TensorSharp.Models.Video.GeneratedVideoAudio audio, string videoName)
        {
            if (audio is not { ChannelCount: > 0, SampleCount: > 0 }) return null;
            string name = Path.ChangeExtension(videoName, ".wav");
            string path = Path.Combine(_options.UploadDirectory, name);
            TensorSharp.Models.Video.WavWriter.Write(path, audio.Channels, audio.SampleRate);
            _uploads.RecordFile(path);
            return BuildUploadUrl(name);
        }

        /// <summary>
        /// <c>POST /api/video-generate/stream</c> — same JSON body as
        /// <see cref="VideoGenerateAsync(JsonElement, CancellationToken)"/> but a stream of progress frames
        /// (<c>{ videoGen, step, total, phase, detail, elapsedSeconds, etaSeconds }</c> per
        /// denoising step and heartbeat, then <c>{ done, url, ... }</c>) so the Web UI
        /// can show live progress. Refusals are <c>{ done, error }</c> frames.
        /// </summary>
        public IAsyncEnumerable<object> VideoGenerateStreamAsync(JsonElement body, CancellationToken cancellationToken) =>
            VideoGenerateStreamAsync(body, null, cancellationToken);

        /// <summary>
        /// <see cref="VideoGenerateStreamAsync(JsonElement, CancellationToken)"/> made with exactly
        /// the LoRA plug-ins <paramref name="loras"/> (an empty list removes the model's; null
        /// leaves them as they are). The set is applied under the lock the clip runs in; a set
        /// that cannot be applied, like every other refusal, ends the stream with a
        /// <c>{ done, error }</c> frame, and the previous set stays.
        /// </summary>
        public async IAsyncEnumerable<object> VideoGenerateStreamAsync(
            JsonElement body, IReadOnlyList<LoraSpec> loras,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var logger = _loggerFactory.CreateLogger("TensorSharp.Server.VideoGenerate");
            var ct = cancellationToken;

            // A refusal is a {done, error} frame on HTTP 200, so it is recorded here explicitly.
            if (_svc.Model is not TensorSharp.Models.Video.IVideoGenerationModel videoModel)
            {
                RecordVideoRefusal(VideoRefusedNotVideoModel);
                yield return new { done = true, error = "The loaded model is not a video-generation model." };
                yield break;
            }

            string prompt = null;
            TensorSharp.Models.Video.VideoGenerationParams p = null;
            string parseError = null;
            try
            {
                prompt = body.TryGetProperty("prompt", out var pr) ? pr.GetString() ?? "" : "";
                p = VideoGenerationParamsParser.Parse(body, _options, out string imgError);
                if (imgError != null)
                    parseError = imgError;
                else if (VideoImageConditionsError(videoModel, p) is string conditioningError)
                    parseError = conditioningError;
                else if (string.IsNullOrWhiteSpace(prompt))
                    parseError = "prompt is required.";
            }
            catch (Exception ex)
            {
                parseError = "Bad request: " + ex.Message;
            }
            if (parseError != null)
            {
                RecordVideoRefusal(MediaRefusedInvalidRequest, p);
                yield return new { done = true, error = parseError };
                yield break;
            }

            if (TensorSharp.Models.WanVideo.VideoIO.Mp4ExportUnavailableReason() is string exportError)
            {
                logger.LogWarning(LogEventIds.VideoGenerateRejected, "Video generate (stream) rejected: {Reason}", exportError);
                RecordVideoRefusal(VideoRefusedExportUnavailable, p);
                yield return new { done = true, error = exportError };
                yield break;
            }

            if (!_uploads.HasQuotaHeadroom(out string videoStreamQuotaError))
            {
                logger.LogWarning(LogEventIds.VideoGenerateRejected, "Video generate (stream) rejected: {Reason}", videoStreamQuotaError);
                RecordVideoRefusal(MediaRefusedUploadQuota, p);
                yield return new { done = true, error = videoStreamQuotaError };
                yield break;
            }

            string outName = $"video-{Guid.NewGuid():N}.mp4";
            string outPath = Path.Combine(_options.UploadDirectory, outName);
            logger.LogInformation(LogEventIds.VideoGenerateStarted,
                "Video generate (stream): prompt='{Prompt}' {W}x{H}x{F}", LogContent.Of(prompt), p.Width, p.Height, p.Frames);

            // SingleWriter is false: the heartbeat below fires OnProgress from a timer
            // thread while the generation thread is blocked inside a DiT pass, so two
            // threads publish into this channel.
            var channel = Channel.CreateUnbounded<VideoFrame>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = false });

            // Held in a local (an iterator's ambient activity does not survive a yield) and
            // ended by the worker: a consumer that stops reading disposes this iterator without
            // waiting for the clip, which runs on until it sees the cancellation.
            var clip = StartVideoClip(p, prompt);
            MediaJobs.Ticket accepted = _media.Accept();
            var genTask = Task.Run(() =>
            {
                var sw = Stopwatch.StartNew();
                try
                {
                    // The same guard as the plain path: the model this request found, alive and
                    // held for the whole clip, with the request's plug-ins applied.
                    RunVideoGeneration(videoModel, loras, expectedSamplingRecipe: null, logger, clip, ct, turn =>
                    {
                        // The request's cancellation reaches the model (LTX and MiniMax-H3 hand it to the runtime, which
                        // stops at its next phase or step), and every step report is a place to stop as well.
                        p.CancellationToken = turn.Cancellation;
                        int generatingThread = Environment.CurrentManagedThreadId;
                        p.OnStep = (step, total) =>
                        {
                            turn.Checkpoint();
                            channel.Writer.TryWrite(new VideoFrame { Step = step, Total = total });
                        };
                        // Heartbeats and phase transitions. A phase report made on the
                        // generating thread is also a safe place to stop - before the text
                        // encoder, between VAE tiles, before the soundtrack - which keeps a
                        // Stop from waiting out a whole decode. A heartbeat arrives from a
                        // timer thread mid-pass, where an exception would take the process
                        // down, so those only report and OnStep owns the rest.
                        p.OnProgress = prog =>
                        {
                            if (Environment.CurrentManagedThreadId == generatingThread)
                                turn.Checkpoint();
                            channel.Writer.TryWrite(new VideoFrame
                            {
                                Step = prog.Step, Total = prog.TotalSteps, Phase = prog.Phase,
                                Detail = prog.Detail, Elapsed = prog.ElapsedSeconds, Eta = prog.EtaSeconds,
                            });
                        };
                        var video = TensorSharp.Models.Video.VideoGenerationTelemetry.Generate(videoModel, prompt, p, clip, logger);
                        ct.ThrowIfCancellationRequested();
                        string codec = SaveVideoMp4(clip, outPath, video, out bool audioMuxed);
                        _uploads.RecordFile(outPath);
                        channel.Writer.TryWrite(new VideoFrame
                        {
                            Final = true, Url = BuildUploadUrl(outName),
                            AudioUrl = SaveAudioSidecar(video.Audio, outName), AudioMuxed = audioMuxed,
                            Width = video.Frames[0].Width, Height = video.Frames[0].Height,
                            Frames = video.Frames.Length, Fps = video.Fps, Seed = video.Seed,
                            Codec = codec, Seconds = sw.Elapsed.TotalSeconds,
                        });
                        return true;
                    });
                }
                catch (OperationCanceledException)
                {
                    channel.Writer.TryWrite(new VideoFrame { Final = true, Error = "cancelled" });
                }
                catch (Exception ex)
                {
                    logger.LogError(LogEventIds.ChatFailed, ex, "Video generate (stream) failed");
                    channel.Writer.TryWrite(new VideoFrame { Final = true, Error = ex.Message });
                }
                finally
                {
                    // How the clip ended was marked inside RunVideoGeneration, which can tell a
                    // refusal from a failure; the catches above leave it as it was marked.
                    accepted.Dispose();
                    clip.Dispose();
                    channel.Writer.Complete();
                }
            }, CancellationToken.None);

            while (true)
            {
                VideoFrame f;
                try
                {
                    if (!await channel.Reader.WaitToReadAsync(ct))
                        break;
                    if (!channel.Reader.TryRead(out f))
                        continue;
                }
                catch (OperationCanceledException)
                {
                    // Consumer went away; the worker sees ct and stops.
                    break;
                }

                if (f.Final)
                {
                    if (f.Error == "cancelled") break;
                    if (f.Error != null)
                        yield return new { done = true, error = f.Error };
                    else
                        yield return new
                        {
                            done = true, url = f.Url, audioUrl = f.AudioUrl, audioMuxed = f.AudioMuxed,
                            width = f.Width, height = f.Height,
                            frames = f.Frames, fps = f.Fps, seed = f.Seed, codec = f.Codec,
                            elapsedSeconds = f.Seconds,
                        };
                    logger.LogInformation(LogEventIds.VideoGenerateCompleted,
                        "Video generate (stream) done: {F} frames -> {Url} ({Sec:F1}s)", f.Frames, LogContent.Of(f.Url), f.Seconds);
                }
                else
                {
                    yield return new
                    {
                        videoGen = true, step = f.Step, total = f.Total,
                        phase = f.Phase, detail = f.Detail,
                        elapsedSeconds = f.Elapsed, etaSeconds = f.Eta,
                    };
                }
            }
            await genTask;
        }

        // ---- Media telemetry -------------------------------------------------

        // Owner name of this service's media gauges (tensorsharp.media.generations.active,
        // tensorsharp.video.queue.waiting).
        private const string MediaMetricsOwner = "webui";

        // Short stable codes for a request refused before its picture or clip was made: the
        // error.type of its span and duration metric. Never the message, which can quote an
        // uploaded file's name.
        private const string MediaRefusedInvalidRequest = "invalid_request";
        private const string MediaRefusedUploadQuota = "upload_quota_exceeded";
        private const string MediaRefusedPayloadTooLarge = "payload_too_large";
        private const string ImageRefusedNotImageModel = "not_an_image_model";
        private const string VideoRefusedNotVideoModel = "not_a_video_model";
        // A picture's or clip's model switched or unloading under it: MediaJobTurn's codes, shared by both.
        private const string VideoRefusedModelChanged = MediaJobTurn.RefusedModelChanged;
        private const string VideoRefusedSamplingRecipe = "sampling_recipe_mismatch";
        private const string VideoRefusedExportUnavailable = "video_export_unavailable";

        private const string VideoQueueSpanName = "video.queue";
        private const string LoraApplySpanName = "lora.apply";
        private const string VideoExportSpanName = "video.export";

        // Clips waiting for _videoGenLock. Static like the lock, which serialises clips process-wide.
        private static int _videoGenWaiting;

        /// <summary>
        /// Start the <c>generate_video</c> span and duration metric of one clip
        /// (<see cref="TensorSharp.Models.Video.VideoClipTelemetry"/>), named after the loaded file
        /// as chat spans are, without its directory. It is a child of whatever is current: the
        /// HTTP request, or the Studio job that called <see cref="GenerateVideoAsync(string, TensorSharp.Models.Video.VideoGenerationParams, TensorSharp.Models.Video.IVideoGenerationModel)"/>.
        /// </summary>
        private TensorSharp.Models.Video.VideoClipTelemetry StartVideoClip(
            TensorSharp.Models.Video.VideoGenerationParams parameters, string prompt) =>
            TensorSharp.Models.Video.VideoClipTelemetry.Start(
                GenAiRequestTelemetry.ModelNameFromPath(_svc.LoadedModelPath), _svc.LoadedBackend, parameters, prompt);

        /// <summary>
        /// Record a clip refused before it was queued: a <c>generate_video</c> span of its own with
        /// outcome <c>refused</c> and <paramref name="errorType"/>, and its duration sample. It is
        /// started here rather than at the top of the route because the span and the metric carry
        /// the request's mode, which is known only once its parameters are read
        /// (<paramref name="parameters"/>; null when they were not). Started and ended on the
        /// calling thread, so it leaves the current activity as it found it.
        /// </summary>
        private void RecordVideoRefusal(string errorType, TensorSharp.Models.Video.VideoGenerationParams parameters = null)
        {
            using var clip = StartVideoClip(parameters, prompt: null);
            clip.MarkRefused(errorType);
        }

        /// <summary>
        /// <see cref="ApplyVideoLoras"/> for <paramref name="clip"/>: a <c>lora.apply</c> span when the
        /// request chose plug-ins for a model that takes them (an H3 adapter takes seconds to pack;
        /// the HTTP routes choose none and run with the load-time set, so on the server the span is
        /// a Studio job's), the plug-in count the clip runs with, and a failure marked on both.
        /// </summary>
        private static void ApplyVideoLorasTraced(
            TensorSharp.Models.Video.IVideoGenerationModel model, IReadOnlyList<LoraSpec> loras, ILogger logger,
            TensorSharp.Models.Video.VideoClipTelemetry clip)
        {
            using Activity span = loras != null && model is ILoraPluginHost ? clip?.StartChild(LoraApplySpanName) : null;
            if (span is { IsAllDataRequested: true })
                span.SetTag(TelemetryAttributes.LoraCount, loras.Count);
            try
            {
                ApplyVideoLoras(model, loras, logger);
            }
            catch (Exception ex)
            {
                FailSpan(span, ex);
                clip?.MarkFailed(ex);
                throw;
            }
            if (clip?.Activity is { IsAllDataRequested: true } && model is ILoraPluginHost host)
                clip.SetTag(TelemetryAttributes.VideoLoraCount, host.LoraSpecs.Count);
        }

        /// <summary>
        /// <c>VideoIO.SaveMp4</c> as the clip's <c>video.export</c> span, with the codec the
        /// platform's encoder chose, whether the soundtrack went inside, and the file's size.
        /// </summary>
        private static string SaveVideoMp4(
            TensorSharp.Models.Video.VideoClipTelemetry clip, string outPath,
            TensorSharp.Models.WanVideo.GeneratedVideo video, out bool audioMuxed)
        {
            using Activity span = clip?.StartChild(VideoExportSpanName);
            try
            {
                string codec = TensorSharp.Models.WanVideo.VideoIO.SaveMp4(
                    outPath, video.Frames, video.Fps, video.Audio, out audioMuxed);
                if (span is { IsAllDataRequested: true })
                {
                    span.SetTag(TelemetryAttributes.VideoCodec, codec);
                    span.SetTag(TelemetryAttributes.VideoAudioMuxed, audioMuxed);
                    try { span.SetTag(TelemetryAttributes.VideoBytes, new FileInfo(outPath).Length); }
                    catch (Exception) { /* the size is optional; the clip is saved */ }
                }
                return codec;
            }
            catch (Exception ex)
            {
                FailSpan(span, ex);
                throw;
            }
        }

        /// <summary>
        /// Record on a child span how <paramref name="exception"/> ended it: its type, never its
        /// message (which can quote an upload's path or the prompt). A cancellation is not an error.
        /// </summary>
        private static void FailSpan(Activity span, Exception exception)
        {
            if (span == null)
                return;
            if (exception is OperationCanceledException)
            {
                if (span.IsAllDataRequested)
                    span.SetTag(TelemetryAttributes.Outcome, TelemetryAttributes.OutcomeCancelled);
                return;
            }
            span.SetStatus(ActivityStatusCode.Error, exception.GetType().Name);
            if (span.IsAllDataRequested)
            {
                span.SetTag(TelemetryAttributes.Outcome, TelemetryAttributes.OutcomeFailed);
                span.SetTag(TelemetryAttributes.ErrorType, exception.GetType().FullName ?? exception.GetType().Name);
            }
        }

        private TensorSharp.Models.QwenImage.ImageGenerationTelemetry StartImageRequest(bool generate) =>
            TensorSharp.Models.QwenImage.ImageGenerationTelemetry.Start(
                GenAiRequestTelemetry.ModelNameFromPath(_svc.LoadedModelPath), _svc.LoadedBackend, generate);

        /// <summary>
        /// Run one picture request that answers once under its
        /// <see cref="TensorSharp.Models.QwenImage.ImageGenerationTelemetry"/>, so a refusal anywhere
        /// in its validation is recorded, as well as a failure or a cancellation. Async, so the span
        /// is current only inside the request and never in the caller's flow.
        /// </summary>
        private async Task<T> TraceImageRequestAsync<T>(
            bool generate, Func<TensorSharp.Models.QwenImage.ImageGenerationTelemetry, Task<T>> run)
        {
            using var image = StartImageRequest(generate);
            try
            {
                return await run(image);
            }
            catch (Exception ex)
            {
                MarkImageEnded(image, ex);
                throw;
            }
        }

        /// <summary>
        /// Mark how <paramref name="exception"/> ended a picture request, by the rules the routes
        /// answer with: a <see cref="WebUiRequestRejectedException"/> is a refusal unless it is a
        /// 5xx other than 507 (no room for the result), and an <see cref="ArgumentException"/> is
        /// the pipeline refusing the settings, which the plain route answers with a 400.
        /// </summary>
        private static void MarkImageEnded(TensorSharp.Models.QwenImage.ImageGenerationTelemetry image, Exception exception)
        {
            switch (exception)
            {
                case WebUiRequestRejectedException rejected when ImageRefusalCode(rejected) is string code:
                    image.MarkRefused(code);
                    break;
                case ArgumentException and not ArgumentNullException:
                    image.MarkRefused(MediaRefusedInvalidRequest);
                    break;
                default:
                    image.MarkFailed(exception);
                    break;
            }
        }

        private static string ImageRefusalCode(WebUiRequestRejectedException rejected)
        {
            if (rejected.Message is NotAnImageModelError or NotAGenerationModelError)
                return ImageRefusedNotImageModel;
            return rejected.StatusCode switch
            {
                507 => MediaRefusedUploadQuota,
                413 => MediaRefusedPayloadTooLarge,
                >= 400 and < 500 => MediaRefusedInvalidRequest,
                _ => null,
            };
        }

        // ---- Helpers ---------------------------------------------------------

        private static string BuildUploadUrl(string fileName)
        {
            return "/uploads/" + Uri.EscapeDataString(fileName);
        }

        internal static string BuildIncompletePdfImageWarning(int extractedPages, int totalPages)
        {
            if (totalPages <= 0 || extractedPages >= totalPages)
                return null;

            return $"Only {extractedPages} of {totalPages} PDF pages could be extracted as images. " +
                "The missing pages will not be sent to the model. If TS_PDF_MAX_PAGES is set, " +
                "unset or increase it; otherwise repair or convert the PDF.";
        }

        /// <summary>
        /// Optional cap on the number of PDF pages read during upload, from the
        /// <c>TS_PDF_MAX_PAGES</c> environment variable. Returns <c>0</c> (all pages)
        /// when unset or invalid. Extracted text is otherwise preserved in full.
        /// </summary>
        private static int ResolvePdfMaxPages()
        {
            string raw = Environment.GetEnvironmentVariable("TS_PDF_MAX_PAGES");
            if (!string.IsNullOrWhiteSpace(raw) && int.TryParse(raw, out int v) && v > 0)
                return v;
            return 0;
        }

        // ---- Chat -------------------------------------------------------------

        /// <summary>
        /// <c>POST /api/chat</c> as a stream of Web UI frames (see <see cref="WebUiSseEvents"/>).
        ///
        /// <para>
        /// The five preflight refusals — model/backend named in the body (400), an unknown
        /// or disposed session (404), no model loaded (400), an attachment path outside the
        /// upload directory (400), an unknown skill (400) — are thrown as
        /// <see cref="WebUiRequestRejectedException"/> from the first <c>MoveNextAsync</c>,
        /// before any frame, so the transport can still answer with a status code. After
        /// that, exactly one <c>done</c> frame ends every stream: generation failures
        /// surface as <c>done.error</c>, a consumer that goes away as <c>done.aborted</c>.
        /// </para>
        /// <para>
        /// Frame order per update: any <c>skill_step</c> lookups the disclosure loop has
        /// performed since the previous update, then that update's own
        /// <c>thinking</c> / <c>token</c> / <c>tool_calls</c> / <c>tool_progress</c>.
        /// A turn that reasoned itself out of an answer (truncated with no content, thinking
        /// on) is retried ONCE with thinking off; a turn that still produced nothing gets a
        /// visible placeholder answer rather than an empty bubble.
        /// </para>
        /// </summary>
        public async IAsyncEnumerable<object> ChatStreamAsync(
            JsonElement body,
            [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            var webUiLogger = _loggerFactory.CreateLogger("TensorSharp.Server.WebUI.Chat");

            string requestedModel = body.TryGetProperty("model", out var modelEl) ? modelEl.GetString() : null;
            string requestedBackend = body.TryGetProperty("backend", out var beEl) ? beEl.GetString() : null;
            bool newChat = body.TryGetProperty("newChat", out var ncProp) && ncProp.GetBoolean();
            string requestedSessionId = body.TryGetProperty("sessionId", out var sidEl) ? sidEl.GetString() : null;

            if (!WebUiChatPolicy.TryValidateChatRequest(requestedModel, requestedBackend, out string selectionError))
            {
                webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/api/chat rejected: {Reason} (requestedModel={Model}, requestedBackend={Backend})",
                    selectionError, requestedModel ?? "(none)", requestedBackend ?? "(none)");
                throw new WebUiRequestRejectedException(400, new { error = selectionError });
            }

            ChatSession chatSession;
            if (!string.IsNullOrWhiteSpace(requestedSessionId))
            {
                chatSession = _sessions.GetSession(requestedSessionId);
                if (chatSession == null || chatSession.IsDisposed)
                {
                    webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                        "/api/chat rejected: session '{SessionId}' not found or disposed", requestedSessionId);
                    throw new WebUiRequestRejectedException(404,
                        new { error = $"Session '{requestedSessionId}' not found or has been disposed." });
                }
            }
            else
            {
                chatSession = _sessions.DefaultSession;
            }

            bool replaceActive = body.TryGetProperty("replaceActive", out var replaceProp)
                && replaceProp.ValueKind == JsonValueKind.True;
            if (replaceActive && chatSession.SharedAcrossConversations)
                throw new WebUiRequestRejectedException(400,
                    new { error = "replaceActive requires a dedicated sessionId." });

            // A steering prompt may arrive before the closed HTTP connection's abort
            // reaches the server. Cancel locally and wait for the preceding producer's
            // transcript and tool cleanup before preparing the replacement prompt.
            using WebUiTurnCoordinator.Lease turnLease = chatSession.SharedAcrossConversations
                ? null : await chatSession.WebUiTurns.EnterAsync(replaceActive, cancellationToken,
                    again: body.TryGetProperty(SameTurn, out JsonElement same) && same.ValueKind == JsonValueKind.True);
            cancellationToken = turnLease?.Token ?? cancellationToken;
            cancellationToken.ThrowIfCancellationRequested();
            if (chatSession.IsDisposed)
                throw new WebUiRequestRejectedException(404,
                    new { error = $"Session '{chatSession.Id}' not found or has been disposed." });

            // Acquired before any attachment path is resolved or file is staged. A host
            // can therefore arbitrate a shared draft's Send-versus-Discard race without
            // either winner observing bytes the other has just deleted. `using` spans
            // every later preflight and the full async iteration, so refusals/cancellation
            // cannot strand host ownership.
            using IDisposable requestLease = AcquireChatRequestLease?.Invoke(body);

            if (newChat)
            {
                webUiLogger.LogInformation(LogEventIds.SessionReset,
                    "/api/chat newChat=true; resetting session {SessionId}", chatSession.Id);
                _svc.ResetSession(chatSession);
                // A new chat starts from a clean desk: the old conversation's files and
                // installs belong to the old conversation.
                if (!string.Equals(chatSession.Id, SessionManager.DefaultSessionId, StringComparison.Ordinal))
                    _workspaces?.Release(chatSession.Id);
            }

            if (!_svc.IsLoaded)
                throw new WebUiRequestRejectedException(400, new { error = "No model loaded" });

            if (body.TryGetProperty("studio", out _) && (LoadedModelMakesVideo || LoadedModelMakesImages || _svc.IsDiffusionModel))
                throw new WebUiRequestRejectedException(400, new { error = "Studio conversation requires a text planning model. Select a chat model explicitly; the video model remains a generation model." });

            // A spoken reply (`speech`), settled before anything is prepared: a model that
            // cannot speak is refused with its own reason, never answered in text instead.
            WebUiSpeechRequest speech = WebUiSpeechRequest.Parse(body, out string speechError);
            if (speechError != null)
            {
                webUiLogger.LogWarning(LogEventIds.HttpRequestRejected, "/api/chat rejected: {Reason}", speechError);
                throw new WebUiRequestRejectedException(400, new { error = speechError });
            }
            if (speech?.Refusal(_svc.SpeechOutputModel, _svc.Architecture) is { } speechRefusal)
            {
                webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/api/chat rejected: spoken reply unavailable: {Reason} (model={Model})",
                    speechRefusal, _svc.LoadedModelName ?? "(none)");
                throw new WebUiRequestRejectedException(400, new { code = "speech_unavailable", error = speechRefusal });
            }

            var messagesEl = body.GetProperty("messages");
            int maxTokens = _options.ResolveMaxTokens(
                SamplingConfigParser.ReadRequestedMaxTokens(body, "maxTokens", "max_tokens"));

            var samplingConfig = SamplingConfigParser.ParseWebUi(body, _options.SamplingDefaultsFor(_svc.Model));
            bool uiThink = body.TryGetProperty("think", out var uiThinkProp) && uiThinkProp.GetBoolean();
            // Same rule as the HTTP APIs (an explicit think:false renders GPT-OSS at
            // low effort), so the startup warm-up - which goes through this surface with
            // both think values - prepares the prefixes real requests will ask for.
            if (!ReasoningEffortParser.TryParse(body, out string reasoningEffort, out string reasoningEffortError))
                throw new WebUiRequestRejectedException(400, new { error = reasoningEffortError });
            samplingConfig.ReasoningEffort = reasoningEffort;
            List<ToolFunction> uiTools = null;
            if (body.TryGetProperty("tools", out var uiToolsEl) && uiToolsEl.ValueKind == JsonValueKind.Array)
                uiTools = ToolFunctionParser.ParseOllama(body);

            var messages = ChatMessageParser.ParseWebUi(messagesEl);
            // An earlier spoken reply sent back with its audioId renders as generation decoded it.
            SpliceSpokenTurns(messagesEl, messages, webUiLogger);
            KnowledgeToolScope knowledge = KnowledgeRequestContext.Parse(body, Knowledge, _svc.ContextTokens,
                _svc.CreateKnowledgeReranker());
            string audioInputError = ChatGenerationPipeline.UnsupportedAudioInputError(_svc.Architecture, messages,
                _svc.IsAudioEncoderLoaded);
            if (audioInputError != null)
                throw new WebUiRequestRejectedException(400, new { error = audioInputError });
            var requestedSkills = SkillSelectionParser.Parse(body);
            bool? requestedDiscovery = SkillSelectionParser.ParseDiscovery(body);
            WebUiSkillRoute inferredSkillRoute = null;

            // TensorSharp's generic Web UI has no opinion about prompt intent. A host
            // may opt into one narrow deterministic route for a workflow it owns. An
            // explicit discovery=false remains an opt-out, just like an explicit skill
            // selection remains scoped by the router itself.
            if (_skillRouter != null
                && MayInferSkillRoute(_options.SkillsEnabled, requestedDiscovery, uiTools))
            {
                inferredSkillRoute = _skillRouter(messages, requestedSkills, _skills);
                if (inferredSkillRoute?.Skills is { Count: > 0 })
                    requestedSkills = inferredSkillRoute.Skills.ToList();
            }

            string attachmentError = ChatMessageParser.ResolveAttachmentPaths(messages, _options.UploadDirectory);
            if (attachmentError != null)
            {
                webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/api/chat rejected: attachment path outside upload directory");
                throw new WebUiRequestRejectedException(400, new { error = attachmentError });
            }
            string userRequest = SkillToolContext.LatestUserText(messages);
            messages = VoiceCall.ForAgent(messagesEl, messages);

            bool hasImageInputs = messages.Any(
                message => message?.ImagePaths is { Count: > 0 });
            bool visionReady = _svc.Model?.HasVisionEncoder() ?? false;
            bool acceptsProjector =
                _svc.Model is TensorSharp.Models.Architecture.IVisionCapableModel;

            // A Qwen/Gemma model without its optional mmproj still renders image
            // placeholders, but it cannot replace them with embeddings. Letting that
            // reach generation produces a fluent hallucination about an image the
            // model never saw. Refuse before the first stream frame so every Web UI
            // gets an actionable HTTP error and OnChatRequest cannot persist a turn
            // that never had a valid input. This remains a hard refusal even when file
            // tools are enabled: a projector-capable checkpoint was explicitly chosen
            // for vision, and silently changing its input contract would hide a broken
            // model installation.
            //
            // An inherently text-only model is different. It may legitimately be asked
            // to transform an image FILE (for example, put a photo into a PDF) through
            // a host-owned tool. That case is decided after the tool plan and staging
            // below; the image channel is removed before generation, so the model is
            // never allowed to pretend that it saw pixels directly.
            //
            // A diffusion checkpoint is not automatically blind: DiffusionGemma carries
            // the gemma4v tower, so once a projector is loaded `visionReady` is true and
            // the image goes through the denoising path like any other input. The
            // IsDiffusionModel arm below stays only to keep a diffusion family that
            // declares NO vision capability from falling into the staged-file branch,
            // which has no tool loop to read the file back.
            if (hasImageInputs && !visionReady &&
                (acceptsProjector || _svc.IsDiffusionModel))
            {
                RejectImageInput(webUiLogger, acceptsProjector);
            }

            // DiffusionGemma streams a live "denoising preview" (whole-message replace per step)
            // rather than appended tokens, so it has its own loop.
            if (_svc.IsDiffusionModel)
            {
                try
                {
                    // Diffusion models expose no file/code tool loop. Reconstruct the
                    // former inline CSV shape so they either see the complete small
                    // table or reject it for context, never answer about unseen rows.
                    messages = ChatHistoryPreparer.RestoreUnstagedFileBackedCsvAttachments(messages);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                        "/api/chat could not read a file-backed CSV: {Error}", LogContent.Of(ex.Message));
                    throw new WebUiRequestRejectedException(400, new
                    {
                        error = "The attached CSV could not be read from upload storage. Upload it again and retry.",
                    });
                }
                messages = await KnowledgeRequestContext.PrepareAsync(messages, knowledge, toolsAvailable: false, cancellationToken);
                OnChatRequest?.Invoke(chatSession.Id, body);
                await foreach (object frame in ChatStreamDiffusionAsync(chatSession, messages, maxTokens, uiThink, webUiLogger, cancellationToken, samplingConfig, knowledge))
                    yield return frame;
                yield break;
            }

            // A spoken turn is this request's text turn (its reasoning, skills, tools and knowledge, every round) with its
            // answer spoken as it is written. Its WAV goes to the uploads like a generated picture: a full directory fails
            // now, not after the reply was spoken.
            if (speech != null && !_uploads.HasQuotaHeadroom(out string speechQuotaError))
            {
                webUiLogger.LogWarning(LogEventIds.UploadRejected,
                    "/api/chat spoken reply refused: {Error}", speechQuotaError);
                throw new WebUiRequestRejectedException(507, new { error = speechQuotaError });
            }

            // Resolved AFTER attachment paths so nothing about that check changes, and
            // before the parser gate because the built-in skill tools turn it on.
            IReadOnlyList<CodeInputFile> sourceCodeInputFiles = CollectCodeInputFiles(messages);
            IReadOnlyList<CodeInputFile> codeInputFiles = ReadableCodeInputFiles(sourceCodeInputFiles);
            SessionWorkspace workspace = WorkspaceFor(chatSession);
            // Stateless callers use the shared default chat session, never its files.
            // Keep one private workspace alive across this request's tool/agent rounds,
            // matching the other protocol adapters; iteration disposal releases it.
            using RequestWorkspaceLease workspaceLease = workspace == null
                ? RequestWorkspaceLease.Acquire(_workspaces, _codeRunner, _svc.Architecture)
                : null;
            workspace ??= workspaceLease?.Workspace;

            // A model made for spoken conversations was tuned with a prompt of its own, which the pages do not give it. Behind the
            // skills and tools alone, 6,000 tokens of English, Sophon-Realtime-4B-Flash answered every second Chinese question in
            // English and gave another model's name as its own. With the prompt it does neither, but it calls no tool either, so it
            // gets the prompt in their place, unless the chat asks for some or holds a file that only a tool can open. The 29B needs
            // only its name before them, and has the prompt where the host has none to offer. The same for spoken and typed turns, as
            // everything here.
            bool wantsTools = SkillRequestPlan.ClientRequestsSkills(requestedSkills, requestedDiscovery)
                || _options.DefaultSkills.Count > 0 || uiTools is { Count: > 0 } || body.TryGetProperty("studio", out _)
                || codeInputFiles.Any(file => UploadContentPolicy.Classify(Path.GetExtension(file.SourcePath)) is "document" or "image");
            List<ChatMessage> sent = messages;
            string spokenPrompt = ChatGenerationPipeline.SpokenSystemPrompt(sent, _svc.SpeechOutputModel, speech?.Language);
            string assistantPrompt = spokenPrompt == null ? null : _svc.SpeechOutputModel.AssistantSystemPrompt;
            IReadOnlyList<string> unknownSkills = Array.Empty<string>();
            var skillPlan = spokenPrompt != null && assistantPrompt == null && !wantsTools ? null : SkillRequestPlan.Create(
                _skills, requestedSkills, requestedDiscovery, uiTools,
                _svc.Architecture, _svc.ContextTokens, _options, out unknownSkills, codeRunner: _codeRunner,
                codeInputFiles: codeInputFiles,
                workspace: workspace,
                captureProducedFiles: ScriptFileCapture(),
                logger: webUiLogger,
                multiAgent: SkillSelectionParser.ParseMultiAgent(body),
                mcpServers: SkillSelectionParser.ParseMcpServers(body), knowledge: knowledge,
                studio: TensorSharp.Chat.Studio.StudioChatScope.Create(Studio, _svc, body, _options.UploadDirectory));
            if (skillPlan != null || wantsTools) spokenPrompt = null;
            if (spokenPrompt != null) messages = ChatGenerationPipeline.AsSpokenConversation(sent, _svc.SpeechOutputModel, speech?.Language);
            else if (assistantPrompt != null) messages = ChatGenerationPipeline.WithSystemPrompt(sent, assistantPrompt);

            if (unknownSkills.Count > 0)
            {
                webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/api/chat rejected: unknown skills {Unknown}", string.Join(",", unknownSkills));
                throw new WebUiRequestRejectedException(400, new
                {
                    error = $"No skill called '{unknownSkills[0]}' is installed.",
                });
            }

            // This is the first point at which the loaded model's tool channel and the
            // host's script runner are both known. Reject before staging attachments or
            // starting generation so an impossible route is cheap and actionable.
            if (inferredSkillRoute != null)
            {
                string routedCapabilityError = RoutedWorkflowPreflightError(
                    inferredSkillRoute, skillPlan, _options);
                if (routedCapabilityError != null)
                {
                    webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                        "/api/chat rejected: routed workflow capability unavailable: {Reason}",
                        routedCapabilityError);
                    throw new WebUiRequestRejectedException(503, new
                    {
                        code = inferredSkillRoute.RequiresNetwork && !_options.SkillsAllowNetwork
                            ? "network_disabled"
                            : "routed_workflow_unavailable",
                        error = routedCapabilityError,
                    });
                }
            }

            // CSV is structured data, not prose. Replace the browser's huge inline copy
            // only after the complete upload is demonstrably readable in this request's
            // persistent workspace. Building the plan first also lets us distinguish a
            // host-owned reader from a caller tool that merely shadows the same name.
            IReadOnlyDictionary<string, string> stagedFiles =
                new Dictionary<string, string>(StringComparer.Ordinal);
            if (skillPlan?.ToolContext?.Workspace is { } csvWorkspace && skillPlan.ToolsOffered)
            {
                bool hostCanReadStagedFile = HasHostOwnedFileReader(skillPlan);

                if (hostCanReadStagedFile)
                {
                    IReadOnlySet<string> stagedFileNames;
                    using (csvWorkspace.BeginOperation())
                        stagedFileNames = CodeInputFileStager.Stage(codeInputFiles, csvWorkspace);

                    var bySource = new Dictionary<string, string>(StringComparer.Ordinal);
                    for (int i = 0; i < codeInputFiles.Count; i++)
                    {
                        CodeInputFile input = codeInputFiles[i];
                        bool wasStaged = stagedFileNames.Contains(input.Name);
                        if (wasStaged &&
                            !string.IsNullOrEmpty(input.SourcePath) &&
                            !bySource.ContainsKey(input.SourcePath))
                        {
                            bySource.Add(input.SourcePath, input.Name);
                        }

                        // HEIC/HEIF inputs may have been converted to a readable PNG.
                        // The messages still point at the original upload, so retain an
                        // alias from that source path to the staged, converted name. It
                        // also lets the safety gate below prove that every visual input
                        // really is available to the host tool before removing it from
                        // the model's image channel.
                        if (wasStaged &&
                            i < sourceCodeInputFiles.Count &&
                            !string.IsNullOrEmpty(sourceCodeInputFiles[i].SourcePath) &&
                            !bySource.ContainsKey(sourceCodeInputFiles[i].SourcePath))
                        {
                            bySource.Add(sourceCodeInputFiles[i].SourcePath, input.Name);
                        }
                    }
                    stagedFiles = bySource;
                }
            }

            // Text-only checkpoints may carry a user-attached image solely as a file a
            // host tool can open. Require proof that every image path was staged (not
            // merely that a similarly named client tool was declared), then remove the
            // visual input before it reaches ChatGenerationPipeline's vision guard.
            // Missing attachments, derived video/PDF frames, shadowed tools and staging
            // failures all remain honest 400s rather than becoming hallucinated vision.
            if (hasImageInputs && !visionReady && !acceptsProjector)
            {
                if (!TryUseImagesAsStagedFiles(messages, stagedFiles))
                    RejectImageInput(webUiLogger, acceptsProjector: false);

                webUiLogger.LogInformation(LogEventIds.SkillSelected,
                    "/api/chat supplied image attachments to a text-only model as staged files " +
                    "(model={Model}, files={FileCount})",
                    _svc.LoadedModelName ?? "(none)", stagedFiles.Count);
            }

            messages = ChatHistoryPreparer.UseFileBackedCsvAttachments(messages, stagedFiles);

            // The metadata-only upload contract is an optimisation, never permission
            // to hide the table from the model. If this model/request cannot expose a
            // readable workspace, rebuild the former full-inline shape on the server.
            // Small CSVs therefore retain their old no-tools behaviour; large ones hit
            // the attached-document context check with an accurate explanation instead
            // of producing a plausible answer about data the model never received.
            try
            {
                messages = ChatHistoryPreparer.RestoreUnstagedFileBackedCsvAttachments(messages);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                    "/api/chat could not read a file-backed CSV: {Error}", LogContent.Of(ex.Message));
                throw new WebUiRequestRejectedException(400, new
                {
                    error = "The attached CSV could not be read from upload storage. Upload it again and retry.",
                });
            }

            // The names the code tools stage each attachment under, on the message that
            // attached it: the tool declarations no longer carry them (they are inside
            // the prefix every conversation shares). Only when this request offers the
            // runner that stages them, and on this inference copy only -- the persisted
            // conversation is the request body, which never sees the note. The plan
            // carries the same names to the pipeline, whose note for an earlier picture
            // that no longer fits must name the file the way this note does.
            if (skillPlan?.ToolContext?.CodeRunner != null)
            {
                IReadOnlyDictionary<string, string> stagedNames = StagedNamesBySource(sourceCodeInputFiles);
                messages = ChatHistoryPreparer.AnnotateAttachmentNames(messages, stagedNames);
                skillPlan.StagedAttachmentNames = stagedNames;
            }

            // A host-routed deliverable is complete only when the loop can prove the
            // file a tool reported is the same immutable artifact its URL downloads.
            // Snapshot after attachments have been staged: an attached deck already
            // exists at this point and must not masquerade as current-turn output after
            // a model merely touches it. Ordinary and explicitly selected skill
            // requests have no required artifact and retain their existing behavior.
            if (inferredSkillRoute?.ArtifactRequirement != null)
            {
                if (skillPlan is not { ToolsOffered: true }
                    || workspace == null
                    || _codeArtifacts == null
                    || uiTools is { Count: > 0 }
                    || !WorkspaceArtifactCompletionRequirement.TryCreate(
                        inferredSkillRoute.ArtifactRequirement,
                        workspace,
                        _codeArtifacts,
                        _artifactUriPrefix,
                        out WorkspaceArtifactCompletionRequirement completionRequirement))
                {
                    webUiLogger.LogWarning(LogEventIds.HttpRequestRejected,
                        "/api/chat rejected: routed artifact workflow is unavailable");
                    throw new WebUiRequestRejectedException(503, new
                    {
                        code = "routed_workflow_unavailable",
                        error = "This routed PowerPoint workflow requires host tools, a private session workspace, "
                            + "and durable artifact downloads. Start a named chat session on a host with code "
                            + "execution enabled, without caller-owned tools, and retry.",
                    });
                }

                skillPlan.CompletionRequirement = completionRequirement;
            }

            if (skillPlan != null)
            {
                // Both pages take shown text back through a whole-answer `replace`.
                skillPlan.ClientRetractsAnswerText = true;
                skillPlan.Additions = turnLease?.Additions;
                skillPlan.ToolContext.UserRequest = userRequest;
                messages = skillPlan.Apply(messages);
                if (!string.IsNullOrWhiteSpace(inferredSkillRoute?.Instructions))
                    messages = SkillPrompt.Apply(messages, inferredSkillRoute.Instructions);
                uiTools = skillPlan.Tools;
                webUiLogger.LogInformation(LogEventIds.SkillSelected,
                    "/api/chat skills: session={SessionId} selected={Selected} announced={Announced} inlined={Inlined} catalog={Catalog} tools={ToolsOffered}",
                    chatSession.Id, skillPlan.DescribeSelection(), skillPlan.Prompt.Deferred.Count,
                    skillPlan.Prompt.Inlined.Count,
                    skillPlan.Prompt.Catalog.Count, skillPlan.ToolsOffered);
            }

            // Keep the actual task without eager evidence for a possible thinking
            // recovery; the loop will replay the evidence it really collected once.
            var messagesBeforeKnowledge = messages;
            messages = await KnowledgeRequestContext.PrepareAsync(messages, knowledge,
                toolsAvailable: skillPlan?.ToolsOffered == true, cancellationToken,
                candidate => _svc.KnowledgePromptFits(candidate, maxTokens, uiTools, uiThink));

            // Every refusal is behind us: this request is going to stream.
            OnChatRequest?.Invoke(chatSession.Id, body);

            if (spokenPrompt != null)
                messages = await ChatGenerationPipeline.WithLanguageNoteAsync(messages, sent, _svc.SpeechOutputModel, speech?.Language, _svc.LanguageOfSpeechAsync,
                    webUiLogger, cancellationToken);

            var sw = Stopwatch.StartNew();
            int tokenCount = 0;
            // A spoken turn's speech (null for a text turn): fed from the answer frames, its audio interleaved with them.
            // Every spoken turn is this text turn, in every language: its prompt is the text turn's (no speech line, the
            // same system prompt and tools, earlier spoken replies as their text), so switching Speak replies on or off
            // in a conversation keeps reusing its cached prefix. (LFM3-Omni's own interleaved replies put the speech
            // instruction in the system prompt, which forked every switch from the first tokens.)
            using WebUiSpokenTurn spoken = speech == null ? null : NewSpokenTurn(speech, messages, webUiLogger, chatSession, cancellationToken);
            // A spoken turn's generation runs on its own token too: a consumer that stops reading while the next update is
            // still on its way (it was being sent audio) stops the generation before its enumerator is disposed.
            using CancellationTokenSource spokenStop = spoken == null ? null : CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            CancellationToken generationToken = spokenStop?.Token ?? cancellationToken;
            // How many of the plan's invocations have already been streamed to the
            // browser. The loop appends to that list as it runs, and every update we
            // receive is a chance to flush whatever is new — which is what turns a
            // multi-second skill lookup into visible progress rather than a hang.
            int reportedInvocations = 0;
            bool reportedVerifiedArtifact = false;
            bool alwaysNeedsParsing = OutputParserFactory.IsAlwaysRequired(_svc.Architecture, _svc.ChatTemplate);
            bool useUiParser = uiThink || (uiTools != null && uiTools.Count > 0) || alwaysNeedsParsing;

            IOutputParser uiParser = null;
            if (useUiParser)
            {
                uiParser = OutputParserFactory.Create(_svc.Architecture);
                uiParser.Init(uiThink, uiTools);
                uiParser.AcceptRetractions();
            }

            bool aborted = false;
            string inferenceError = null;
            // Captured from the metrics tuple's done item so the final frame can
            // report how much of this turn's prompt was served from the prior turn's
            // KV cache. Defaults to zero in case the stream is aborted before
            // generation finishes.
            int turnPromptTokens = 0;
            int turnKvReusedTokens = 0;
            // What the engine generated this turn and how long it spent decoding it. The
            // skills loop's terminal update already sums its rounds; the retry below adds
            // its own. The `done` frame reports these, not tokenCount (see
            // WebUiTurnStats), because tokenCount never sees a tool-using turn's reasoning
            // or tool calls while the turn's seconds include all of them.
            long turnEvalTokens = 0;
            long turnEvalNs = 0;
            // Whether the answer was cut off by the token budget. The UI renders this
            // as a "response was truncated" hint, so a user staring at a sentence that
            // stops mid-word knows to raise max tokens rather than blame the model.
            bool turnTruncated = false;
            string turnFinishReason = null;
            bool turnRepetitionExplained = false;
            // The ANSWER text the page shows for this turn, as opposed to thinking or a
            // tool call: every token frame adds to it, every replace sets it. tokenCount
            // cannot say whether there is one: it counts every streamed piece, so a turn
            // that ran a skill and then stopped without writing anything has a healthy
            // tokenCount and nothing a user can read. Kept whole across rounds and the
            // retry, because a retraction is sent as the whole answer without it.
            var visibleAnswer = new StringBuilder();
            // Set when the skills loop hands over already-separated pieces. uiParser is
            // bypassed for those, so it must not be flushed at the end either — it holds
            // no state, and the loop's own parser already did its final flush.
            bool sawParsedUpdate = false;

            // The generation is pulled by hand rather than with `await foreach` because an
            // iterator may not yield from inside a try that has a catch: only the pull is
            // guarded, and the frames for each update are yielded outside it.
            IAsyncEnumerator<ChatStreamUpdate> stream = _svc
                .ChatStreamWithSkillsAsync(chatSession, messages, maxTokens, generationToken, samplingConfig,
                    uiTools, uiThink, skillPlan, webUiLogger, thinkingTokenLimit: knowledge != null ? 512
                        : uiThink && reasoningEffort == null ? _options.ThinkingLimit : null)
                .GetAsyncEnumerator(generationToken);
            // A pull still in flight when a consumer stops reading during a spoken turn's audio frames: the generation's
            // enumerator may only be disposed once it has completed.
            Task<bool> pendingPull = null;
            try
            {
                while (true)
                {
                    ChatStreamUpdate update;
                    // A spoken turn sends its audio while the next update is on its way (a sentence spoken during a
                    // tool's run, or while the model writes the call).
                    ValueTask<bool> next = PullNext(stream);
                    if (spoken != null)
                    {
                        if (!next.IsCompleted)
                            next = new ValueTask<bool>(pendingPull = next.AsTask());
                        foreach (object audioFrame in spoken.TakeAudioFrames())
                            yield return audioFrame;
                        if (pendingPull != null)
                        {
                            await foreach (object audioFrame in spoken.AudioFramesUntil(pendingPull))
                                yield return audioFrame;
                            pendingPull = null;
                        }
                    }
                    try
                    {
                        if (!await next)
                            break;
                        update = stream.Current;
                    }
                    catch (OperationCanceledException)
                    {
                        aborted = true;
                        webUiLogger.LogWarning(LogEventIds.ChatAborted,
                            "Web UI chat aborted by client (sessionId={SessionId}, partialTokens={PartialTokens})",
                            chatSession.Id, tokenCount);
                        break;
                    }
                    catch (Exception ex)
                    {
                        webUiLogger.LogError(LogEventIds.ChatFailed, ex,
                            "Web UI chat failed (sessionId={SessionId}, partialTokens={PartialTokens})",
                            chatSession.Id, tokenCount);
                        inferenceError = ex.Message;
                        break;
                    }

                    // Keep the established skill_step -> tool_progress:finished pairing:
                    // the phone UI uses that adjacency to render one durable trace line.
                    // Guarded steps are streamed too, but DrainSkillTrace removes their
                    // provisional files. Once the loop proves one artifact, it travels in
                    // a separate one-shot frame and can safely be rendered/persisted.
                    var trace = DrainSkillTrace(skillPlan, reportedInvocations);
                    reportedInvocations = trace.Reported;
                    foreach (SkillToolInvocation invocation in trace.Pending)
                        yield return WebUiSseEvents.SkillStep(invocation);
                    if (TakeVerifiedArtifact(skillPlan, ref reportedVerifiedArtifact)
                        is { } verifiedArtifact)
                    {
                        yield return WebUiSseEvents.VerifiedArtifact(verifiedArtifact);
                    }

                    if (update.Done)
                    {
                        turnPromptTokens = update.PromptTokens;
                        turnKvReusedTokens = update.KvCacheReusedTokens;
                        turnEvalTokens += update.EvalTokens;
                        turnEvalNs += update.EvalNs;
                        turnTruncated = FinishReasonMapper.IsTruncated(update.FinishReason);
                        turnFinishReason = update.FinishReason;
                        turnRepetitionExplained = update.RepetitionExplained;
                        continue;
                    }

                    if (!update.Done && update.RawGenerationSuffix != null)
                    {
                        uiParser?.SetGenerationPromptSuffix(update.RawGenerationSuffix);
                        if (string.IsNullOrEmpty(update.Piece)) continue;
                    }

                    if (update.IsParsed)
                    {
                        sawParsedUpdate = true;
                        // The skills loop already parsed this round and is handing over
                        // the separated pieces (see SkillChatLoop). Running our own
                        // parser over them would be parsing parsed text. Its content
                        // counts exactly as the non-loop parser branch below counts it;
                        // otherwise a successful tool-assisted answer is followed by the
                        // false "ended this turn without writing an answer" placeholder.
                        if (HasParsedAnswerContent(update))
                            tokenCount++;
                        foreach (object frame in AnswerFrames(
                            visibleAnswer, update.Piece, update.ThinkingPiece, update.RetractedPiece, spoken))
                            yield return frame;
                        if (update.ParsedToolCalls is { Count: > 0 } || update.ToolProgressPhase != null)
                            spoken?.EndOfRound();
                        if (update.ParsedToolCalls is { Count: > 0 })
                            yield return WebUiSseEvents.ToolCalls(update.ParsedToolCalls);
                        if (update.ToolProgressPhase != null)
                            yield return WebUiSseEvents.ToolProgress(
                                update.ToolProgressPhase, update.ToolProgressName,
                                update.ToolProgressPiece, update.ToolProgressSeconds,
                                update.ToolProgressDetail,
                                update.ToolProgressPhase is "running" or "finished" && update.ToolProgressName == MultiAgentTools.Wait
                                    ? skillPlan?.Agents?.GetProgress() : null);
                        continue;
                    }

                    string piece = update.Piece;
                    if (string.IsNullOrEmpty(piece))
                        continue;

                    tokenCount++;
                    if (uiParser != null)
                    {
                        var parsed = uiParser.Add(piece, false);
                        foreach (object frame in AnswerFrames(
                            visibleAnswer, parsed.Content, parsed.Thinking, parsed.RetractedContent, spoken))
                            yield return frame;
                        if (parsed.ToolCalls != null)
                        {
                            spoken?.EndOfRound();
                            yield return WebUiSseEvents.ToolCalls(parsed.ToolCalls);
                        }
                    }
                    else
                    {
                        // Unparsed text is answer text too. Without this every reply of
                        // a model that needs no parser ended with the "ended this turn
                        // without writing an answer" note, which the page then sent back
                        // as part of the assistant's message on the next turn.
                        foreach (object frame in AnswerFrames(visibleAnswer, piece, null, null, spoken))
                            yield return frame;
                    }
                }
            }
            finally
            {
                await SettlePull(pendingPull, spokenStop);
                await stream.DisposeAsync();
            }

            // The remedy for a turn that reasoned itself out of an answer: run it once
            // more with thinking OFF, so the model must write content from its first
            // token. Only when the first attempt produced literally nothing — a partial
            // answer is the model's to finish, and re-rolling it would discard work the
            // user can already see. One retry only; a second would double the cost of a
            // request that is simply too big for its budget.
            //
            // Gated on the thinking-budget stop specifically, NOT on truncation in
            // general. The retry is expensive: flipping thinking off re-renders the
            // conversation from the first system block (the shipped Qwen chat template
            // puts its reasoning-effort paragraph there), so the whole prompt diverges
            // at token 3 and re-prefills — 160 s on a 36k-token conversation, measured
            // 2026-09-10. Paying that is defensible when the model really did reason
            // past its budget. It is not defensible for a plain max_tokens stop, which
            // is what the startup prefix warm-up looks like: it asks for ONE token with
            // thinking on, gets `max_tokens` with no content, and used to trigger a
            // second engine request plus a warning blaming the model for a limit the
            // operator set. `repetition` is likewise not a reasoning overrun — the
            // engine's guard already ends and explains those turns.
            bool reasonedPastItsBudget = string.Equals(
                turnFinishReason, FinishReasonMapper.PipelineThinkingBudget, StringComparison.Ordinal);
            if (reasonedPastItsBudget && IsNullOrWhiteSpace(visibleAnswer) && !aborted && inferenceError == null
                && (uiThink || knowledge != null))
            {
                // Raw reasoning pieces, whitespace, and retracted text are not an
                // answer. Only the final visible content can suppress recovery.
                tokenCount = 0;
                webUiLogger.LogWarning(LogEventIds.ChatCompleted,
                    "chat.retry-without-thinking sessionId={SessionId}: the turn spent its whole "
                    + "token budget reasoning and produced no answer; retrying with thinking off.",
                    chatSession.Id);

                yield return WebUiSseEvents.Thinking(
                    "\n[the reasoning ran past this turn's budget - answering directly instead]\n");

                var retryParser = useUiParser ? OutputParserFactory.Create(_svc.Architecture) : null;
                retryParser?.Init(false, uiTools);
                retryParser?.AcceptRetractions();
                bool retryCompleted = false;
                bool retrySawParsedUpdate = false;
                var retryMessages = PrepareKnowledgeThinkingRetry(messagesBeforeKnowledge, messages, knowledge, skillPlan);
                IAsyncEnumerator<ChatStreamUpdate> retry = _svc
                    .ChatStreamWithSkillsAsync(chatSession, retryMessages, maxTokens, generationToken,
                        samplingConfig, uiTools, false, skillPlan, webUiLogger,
                        thinkingTokenLimit: knowledge == null ? null : 512)
                    .GetAsyncEnumerator(generationToken);
                Task<bool> pendingRetryPull = null;
                try
                {
                    while (true)
                    {
                        ChatStreamUpdate update;
                        ValueTask<bool> next = PullNext(retry);
                        if (spoken != null)
                        {
                            if (!next.IsCompleted)
                                next = new ValueTask<bool>(pendingRetryPull = next.AsTask());
                            foreach (object audioFrame in spoken.TakeAudioFrames())
                                yield return audioFrame;
                            if (pendingRetryPull != null)
                            {
                                await foreach (object audioFrame in spoken.AudioFramesUntil(pendingRetryPull))
                                    yield return audioFrame;
                                pendingRetryPull = null;
                            }
                        }
                        try
                        {
                            if (!await next)
                            {
                                retryCompleted = true;
                                break;
                            }
                            update = retry.Current;
                        }
                        catch (OperationCanceledException)
                        {
                            aborted = true;
                            break;
                        }
                        catch (Exception ex)
                        {
                            // The retry is a rescue, not a contract: its failure must not replace
                            // the original turn's explanation with a new error.
                            webUiLogger.LogWarning(LogEventIds.ChatFailed, ex,
                                "chat.retry-without-thinking failed sessionId={SessionId}", chatSession.Id);
                            break;
                        }

                        if (update.Done)
                        {
                            turnPromptTokens = update.PromptTokens;
                            turnKvReusedTokens = update.KvCacheReusedTokens;
                            turnEvalTokens += update.EvalTokens;
                            turnEvalNs += update.EvalNs;
                            turnTruncated = FinishReasonMapper.IsTruncated(update.FinishReason);
                            turnFinishReason = update.FinishReason;
                            turnRepetitionExplained = update.RepetitionExplained;
                            continue;
                        }
                        retrySawParsedUpdate |= update.IsParsed;
                        update = ParseRetryUpdate(update, retryParser);
                        // Only the separated answer counts as retry content; a
                        // prompt-opened thought channel can exist with thinking off.
                        if (!string.IsNullOrEmpty(update.Piece))
                            tokenCount++;
                        foreach (object frame in AnswerFrames(
                            visibleAnswer, update.Piece, update.ThinkingPiece, update.RetractedPiece, spoken))
                            yield return frame;
                        if (update.ParsedToolCalls is { Count: > 0 } || update.ToolProgressPhase != null)
                            spoken?.EndOfRound();
                        if (update.ParsedToolCalls is { Count: > 0 })
                            yield return WebUiSseEvents.ToolCalls(update.ParsedToolCalls);
                        if (update.ToolProgressPhase != null)
                            yield return WebUiSseEvents.ToolProgress(
                                update.ToolProgressPhase, update.ToolProgressName,
                                update.ToolProgressPiece, update.ToolProgressSeconds,
                                update.ToolProgressDetail,
                                update.ToolProgressPhase is "running" or "finished" && update.ToolProgressName == MultiAgentTools.Wait
                                    ? skillPlan?.Agents?.GetProgress() : null);
                    }
                }
                finally
                {
                    await SettlePull(pendingRetryPull, spokenStop);
                    await retry.DisposeAsync();
                }

                if (retryCompleted)
                {
                    uiParser = retryParser;
                    sawParsedUpdate = retrySawParsedUpdate;
                }
            }

            IOutputParser finalParser = sawParsedUpdate ? null : uiParser;
            SpokenReplyAudio spokenAudio = null;
            if (spoken != null)
            {
                // The parser's last text is answer text the turn speaks too, so it is flushed here, before the speech is
                // told the text has ended.
                if (finalParser != null && !aborted)
                {
                    var finalParsed = finalParser.Add("", true);
                    foreach (object frame in AnswerFrames(
                        visibleAnswer, finalParsed.Content, finalParsed.Thinking, finalParsed.RetractedContent, spoken))
                        yield return frame;
                    if (finalParsed.ToolCalls != null)
                        yield return WebUiSseEvents.ToolCalls(finalParsed.ToolCalls);
                }
                finalParser = null;
                if (aborted || inferenceError != null) spoken.Speaker.Cancel();
                else spoken.Speaker.Complete();
                await foreach (object audioFrame in spoken.AudioFramesUntil(spoken.Speaker.Completion))
                    yield return audioFrame;
                foreach (object audioFrame in spoken.TakeAudioFrames())
                    yield return audioFrame;
                string speechFailure = SpeechFailure(spoken.Speaker.Completion);
                if (speechFailure != null)
                {
                    // The text turn is whole; only its speech stopped. Said once, with the engine's reason.
                    webUiLogger.LogWarning(LogEventIds.ChatFailed,
                        "/api/chat spoken turn's speech failed (sessionId={SessionId}, piecesSpoken={Pieces}): {Error}",
                        chatSession.Id, spoken.Speaker.Pieces, LogContent.Of(speechFailure));
                    yield return WebUiSseEvents.Notice("speech_failed",
                        "The reply's speech stopped, so only part of it was spoken: " + speechFailure, speechFailure);
                }
                if (!aborted && inferenceError == null)
                {
                    spokenAudio = SaveSpokenReply(spoken.Pcm, spoken.SampleRate, webUiLogger, out object notSaved);
                    if (notSaved != null) yield return notSaved;
                }
            }

            List<object> finalFrames = FinalFrames(finalParser, aborted, inferenceError, chatSession, sw, tokenCount,
                turnPromptTokens, turnKvReusedTokens, turnTruncated, visibleAnswer, turnFinishReason,
                turnRepetitionExplained, turnEvalTokens, turnEvalNs, knowledge, spoken: spokenAudio).ToList();
            if (spokenAudio != null)
            {
                // A text turn (no generation record): the next turn renders it as its text, which the session's transcript
                // store matches to the tokens it generated, tool rounds included.
                SpeechReplies.Add(visibleAnswer.ToString(), spoken.Speaker.Frames, spokenAudio.AudioId, turn: null,
                    _svc.LifecycleService.LoadEpoch);
                webUiLogger.LogInformation(LogEventIds.ChatCompleted,
                    "/api/chat spoken turn done: session={SessionId} audio={AudioId} language={Language} pieces={Pieces} "
                    + "seconds={Seconds} firstAudioMs={FirstAudioMs:F0} totalMs={TotalMs:F0} toolSteps={ToolSteps} "
                    + "transcriptChars={Chars} promptTokens={Prompt} kvReused={Reused} finish={Finish} spoken=\"{Spoken}\"",
                    chatSession.Id, spokenAudio.AudioId, spoken.Language ?? "(default)", spoken.Speaker.Pieces,
                    spokenAudio.Seconds ?? 0, spoken.Speaker.FirstAudioMs, sw.Elapsed.TotalMilliseconds, reportedInvocations,
                    visibleAnswer.Length, turnPromptTokens, turnKvReusedTokens, turnFinishReason ?? "(none)",
                    LogContent.Of(string.Join(" | ", spoken.Speaker.Spoken)));
                // When each piece was cut, started, first heard and done (ms from the speech's start): a reply whose speech
                // fell behind its playback shows here as a piece that started late or ran slower than its audio.
                webUiLogger.LogInformation(LogEventIds.ChatCompleted,
                    "/api/chat spoken turn pieces: session={SessionId} maxLead={MaxLead} heldMs={HeldMs:F0} {Pieces}",
                    chatSession.Id, spoken.Speaker.MaxLeadSeconds?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "none",
                    spoken.Speaker.HeldMs, string.Join("; ", spoken.Speaker.Timings));
            }
            foreach (object frame in finalFrames)
                yield return frame;
        }

        /// <summary><paramref name="stream"/>'s next update, its error (thrown at once by an enumerator that is not an async
        /// iterator) carried in the task.</summary>
        private static ValueTask<bool> PullNext(IAsyncEnumerator<ChatStreamUpdate> stream)
        {
            try { return stream.MoveNextAsync(); }
            catch (Exception ex) { return ValueTask.FromException<bool>(ex); }
        }

        /// <summary>Stops and waits for a pull a consumer left in flight (the consumer is gone; the outcome is not reported).</summary>
        private static async Task SettlePull(Task<bool> pull, CancellationTokenSource stop)
        {
            if (pull is not { IsCompleted: false }) return;
            try { stop?.Cancel(); } catch (ObjectDisposedException) { /* already done */ }
            try { await pull.ConfigureAwait(false); } catch { /* the consumer is gone */ }
        }

        /// <summary>Why a finished speech failed, or null (spoken whole, or stopped with its turn).</summary>
        internal static string SpeechFailure(Task speech)
        {
            if (!speech.IsFaulted) return null;
            Exception error = speech.Exception?.GetBaseException();
            return error is OperationCanceledException ? null : error?.Message ?? "unknown error";
        }

        /// <summary>
        /// The speech of a spoken turn made from its text: the language is the request's, else the one the user writes in;
        /// each piece is spoken by the model's TTS prompt in the language it is written in, in the turn's voice.
        /// </summary>
        private WebUiSpokenTurn NewSpokenTurn(WebUiSpeechRequest speech, List<ChatMessage> messages, ILogger webUiLogger,
            ChatSession chatSession, CancellationToken cancellationToken)
        {
            TensorSharp.Models.Audio.ISpeechOutputModel speaker = _svc.SpeechOutputModel;
            TensorSharp.Models.Audio.SpeechReplyOptions options = speech.OptionsFor(speaker);
            string language = ChatGenerationPipeline.SpokenReplyLanguage(speaker, options, messages);
            webUiLogger.LogInformation(LogEventIds.ChatStarted,
                "/api/chat spoken turn from its text: session={SessionId} voice={Voice} language={Language}",
                chatSession.Id, options.Voice ?? "(default)", language ?? "(default)");
            ReplySpeaker replySpeaker = ReplySpeaker.For(speaker, options, language, _svc.SpeechSynthesisStreamAsync, cancellationToken, SpeechMaxLeadSeconds);
            return new WebUiSpokenTurn(replySpeaker, language);
        }

        /// <summary>
        /// How far ahead of its playback a spoken web turn's speech may run while the text is still being written
        /// (<see cref="ReplySpeaker.MaxLeadSeconds"/>): <see cref="ReplySpeaker.DefaultMaxLeadSeconds"/>. Speech and text
        /// share the engine, and speech made far ahead of the listener only slowed the text; null (a test seam) speaks every
        /// piece as soon as it is cut.
        /// </summary>
        internal double? SpeechMaxLeadSeconds { get; set; } = ReplySpeaker.DefaultMaxLeadSeconds;

        /// <summary>
        /// A finished spoken turn's audio: the whole of it as one WAV under the uploads (named by when it was spoken, the name
        /// a download keeps, and unguessable like every generated upload: the name is all that guards an /uploads URL) and a
        /// new audio id. No speech, no file; a file that cannot be written is a <c>speech_not_saved</c> notice.
        /// </summary>
        private SpokenReplyAudio SaveSpokenReply(List<float> pcm, int sampleRate, ILogger webUiLogger, out object notSaved)
        {
            notSaved = null;
            string url = null;
            double? seconds = null;
            if (pcm.Count > 0)
            {
                if (sampleRate <= 0) sampleRate = _svc.SpeechOutputModel?.SpeechSampleRate ?? 24000;
                string name = $"speech-{DateTime.Now:yyyyMMdd-HHmmss}-{Guid.NewGuid():N}.wav";
                string path = Path.Combine(_options.UploadDirectory, name);
                try
                {
                    Directory.CreateDirectory(_options.UploadDirectory);
                    File.WriteAllBytes(path, TensorSharp.Models.Lfm3.Lfm3SpeechAudio.Wav(pcm.ToArray(), sampleRate));
                    _uploads.RecordFile(path);
                    url = BuildUploadUrl(name);
                    seconds = Math.Round(pcm.Count / (double)sampleRate, 3);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    webUiLogger.LogWarning(LogEventIds.UploadRejected,
                        "/api/chat spoken reply's audio could not be written: {Error}", LogContent.Of(ex.Message));
                    notSaved = WebUiSseEvents.Notice("speech_not_saved",
                        "The reply's audio could not be saved, so it cannot be replayed: " + ex.Message);
                }
            }
            return new SpokenReplyAudio(SpeechReplyStore.NewId(), url, seconds);
        }

        // ---- Spoken replies (LFM3-Omni) -------------------------------------------

        /// <summary>The web chat's spoken replies by audio id (a spoken turn's <c>done.audioId</c>): what splices a spoken
        /// turn sent back on its assistant message (<see cref="SpliceSpokenTurns"/>). In memory, an hour each.</summary>
        internal SpeechReplyStore SpeechReplies { get; } = new();

        private int _unknownSpokenTurnWarned;

        /// <summary>What a finished spoken turn reports on its <c>done</c> frame: its audio id, and the WAV of its speech
        /// under the uploads (null when the reply had no speech or its file could not be written).</summary>
        internal sealed record SpokenReplyAudio(string AudioId, string Url, double? Seconds);

        /// <summary>
        /// Splice every assistant message that carries an <c>audioId</c> of this service's spoken replies as generation
        /// decoded it (its tokens, one placeholder a speech frame with that frame's row: <see cref="SpokenTurnRecord"/>),
        /// so the prompt holds exactly the sequence the cache holds and the next turn reuses its prefix. A message whose
        /// text is not the reply's transcript renders as its text. An id this process does not know (an hour old, from
        /// before a restart, from another model load) renders as its transcript too, and the log says so once.
        /// </summary>
        internal void SpliceSpokenTurns(JsonElement messagesEl, List<ChatMessage> messages, ILogger logger)
        {
            if (messagesEl.ValueKind != JsonValueKind.Array || messages == null) return;
            long epoch = _svc.LifecycleService.LoadEpoch;
            int index = 0;
            foreach (JsonElement element in messagesEl.EnumerateArray())
            {
                if (index >= messages.Count) break;
                ChatMessage message = messages[index++];
                if (message?.Role != "assistant" || element.ValueKind != JsonValueKind.Object
                    || !element.TryGetProperty("audioId", out JsonElement idElement) || idElement.ValueKind != JsonValueKind.String
                    || idElement.GetString() is not { Length: > 0 } id)
                    continue;
                bool known = SpeechReplies.TryGet(id, out SpeechReplyStore.Entry entry) && entry.Epoch == epoch;
                if (known && entry.Turn == null)
                {
                    // A reply spoken from its text (SpeechReplyPath.Synthesized) is a text turn: it renders as its text, which
                    // the session's transcript store matches to the tokens it generated.
                    logger.LogDebug(LogEventIds.KvCacheReusePlan, "spoken turn {AudioId} was spoken from its text: renders as it", id);
                    continue;
                }
                if (!known)
                {
                    if (Interlocked.Exchange(ref _unknownSpokenTurnWarned, 1) == 0)
                        logger.LogWarning(LogEventIds.KvCacheReusePlan,
                            "spoken turn {AudioId} is not known to this process (a spoken turn is kept for {Hours} h, in memory, "
                            + "for the model load that made it): it renders as its transcript, so a later turn does not reuse "
                            + "the prompt cache past it. Said once; later ones are logged at debug.",
                            id, SpeechReplyStore.Lifetime.TotalHours);
                    else
                        logger.LogDebug(LogEventIds.KvCacheReusePlan, "spoken turn {AudioId} unknown: renders as its transcript", id);
                    continue;
                }
                if (!string.Equals(entry.Transcript, message.Content, StringComparison.Ordinal))
                {
                    logger.LogInformation(LogEventIds.KvCacheReusePlan,
                        "spoken turn {AudioId} came back with other text than it spoke: it renders as that text", id);
                    continue;
                }
                entry.Turn.ApplyTo(message);
            }
        }

        // ---- Chat for DiffusionGemma: live denoising preview -------------------

        private async IAsyncEnumerable<object> ChatStreamDiffusionAsync(
            ChatSession chatSession, List<ChatMessage> messages, int maxTokens, bool think, ILogger webUiLogger,
            [EnumeratorCancellation] CancellationToken cancellationToken, SamplingConfig samplingConfig, KnowledgeToolScope knowledge = null)
        {
            var sw = Stopwatch.StartNew();
            bool aborted = false;
            string inferenceError = null;
            int finalTokenCount = 0;
            int turnPromptTokens = 0;
            var visibleAnswer = new StringBuilder();

            // The canvas text arrives with its channels already separated (the thought
            // block is dropped unless the request asked for it), so the replace frames
            // show the answer rather than Gemma's raw channel markup.
            IAsyncEnumerator<DiffusionStreamUpdate> stream = _svc
                .DiffusionChatStreamAsync(chatSession, messages, maxTokens, cancellationToken, think, samplingConfig)
                .GetAsyncEnumerator(cancellationToken);
            try
            {
                while (true)
                {
                    DiffusionStreamUpdate u;
                    try
                    {
                        if (!await stream.MoveNextAsync())
                            break;
                        u = stream.Current;
                    }
                    catch (OperationCanceledException)
                    {
                        aborted = true;
                        webUiLogger.LogWarning(LogEventIds.ChatAborted,
                            "Web UI diffusion chat aborted by client (sessionId={SessionId})", chatSession.Id);
                        break;
                    }
                    catch (Exception ex)
                    {
                        webUiLogger.LogError(LogEventIds.ChatFailed, ex,
                            "Web UI diffusion chat failed (sessionId={SessionId})", chatSession.Id);
                        inferenceError = ex.Message;
                        break;
                    }

                    if (u.Done)
                    {
                        finalTokenCount = u.EvalTokens;
                        turnPromptTokens = u.PromptTokens;
                        continue;
                    }
                    // Both intermediate previews and the final answer use whole-message replace.
                    visibleAnswer.Clear().Append(u.Text);
                    yield return WebUiSseEvents.Replace(u.Text, u.Step, u.TotalSteps, u.IsPreview);
                }
            }
            finally
            {
                await stream.DisposeAsync();
            }

            if (!aborted && inferenceError == null)
                foreach (object frame in KnowledgeCitationFrames(visibleAnswer, knowledge))
                    yield return frame;
            sw.Stop();
            double tokPerSec = finalTokenCount > 0 ? finalTokenCount / sw.Elapsed.TotalSeconds : 0;
            yield return WebUiSseEvents.Done(finalTokenCount, sw.Elapsed.TotalSeconds, tokPerSec, aborted, inferenceError,
                chatSession.Id, turnPromptTokens, 0);
        }

        /// <summary>
        /// Refuse image input, saying WHY and naming the one flag that fixes it.
        ///
        /// <para>The two cases are genuinely different and must not share wording. A
        /// projector-capable checkpoint (Gemma 4, Qwen-VL, DiffusionGemma, …) is merely
        /// loaded without its tower, and <c>--mmproj</c> fixes it — for the Gemma 4
        /// family that flag now takes an mmproj GGUF <em>or</em> a HuggingFace
        /// <c>.safetensors</c> vision shard, which is the only form published for
        /// diffusiongemma-26B-A4B-it. A model with no vision path at all cannot be
        /// fixed by any file, so it is told about the staged-file route instead.</para>
        /// </summary>
        private void RejectImageInput(ILogger logger, bool acceptsProjector)
        {
            string error = acceptsProjector
                ? "This model is loaded without its image projector. Restart with " +
                  "--mmproj <projector.gguf|vision.safetensors> pointing at the matching vision tower, then retry."
                : "The loaded model cannot directly analyze this image. Load a vision-capable model and its image projector. File-conversion workflows also require an uploaded attachment and a host file tool.";
            logger.LogWarning(LogEventIds.HttpRequestRejected,
                "/api/chat rejected: image input was supplied but vision is not ready " +
                "(model={Model}, architecture={Architecture}, mmproj={MmProj})",
                _svc.LoadedModelName ?? "(none)", _svc.Architecture ?? "(unknown)",
                _svc.LoadedMmProjName ?? "(none)");
            throw new WebUiRequestRejectedException(400, new
            {
                code = "vision_not_ready",
                error,
            });
        }

        /// <summary>
        /// True only when one of the declared file readers is implemented by this host.
        /// A caller tool with the same name deliberately does not count: TensorAgent
        /// cannot stage private files and then assume an external caller will read them.
        /// </summary>
        internal static bool HasHostOwnedFileReader(SkillRequestPlan plan)
        {
            if (plan?.ToolsOffered != true || plan.ToolContext?.Workspace == null)
                return false;

            return plan.Tools.Any(tool =>
                (string.Equals(tool?.Name, SkillToolNames.ReadFile, StringComparison.Ordinal) ||
                 string.Equals(tool?.Name, SkillToolNames.Shell, StringComparison.Ordinal) ||
                 (plan.ToolContext.ScriptRunner != null &&
                  string.Equals(tool?.Name, SkillTools.RunToolName, StringComparison.Ordinal))) &&
                !plan.ClientTools.Any(client => string.Equals(
                    client?.Name, tool?.Name, StringComparison.OrdinalIgnoreCase)));
        }

        /// <summary>
        /// Host inference must remain an optional convenience. An operator-level skills
        /// opt-out, a request-level discovery opt-out, or caller-owned tools leaves the
        /// request on its established path instead of turning a valid request into a
        /// routed-workflow 503 later in preflight.
        /// </summary>
        internal static bool MayInferSkillRoute(
            bool skillsEnabled,
            bool? requestedDiscovery,
            IReadOnlyCollection<ToolFunction> clientTools) =>
            skillsEnabled
            && requestedDiscovery != false
            && clientTools is not { Count: > 0 };

        /// <summary>
        /// Refuse a deterministic routed workflow before generation when its required
        /// execution channel is not usable. Network remains deny-by-default: a route
        /// can require the permission, but this check never grants or mutates it.
        /// </summary>
        internal static string RoutedWorkflowPreflightError(
            WebUiSkillRoute route,
            SkillRequestPlan plan,
            ServerHostingOptions options)
        {
            if (route == null || options == null)
                return null;

            var unavailable = new List<string>();
            bool requiresSkillRuns = route.ArtifactRequirement?.RequiredRuns is { Count: > 0 };

            if (requiresSkillRuns)
            {
                if (!options.SkillsAllowScripts)
                {
                    unavailable.Add(
                        "the host-owned skills_run tool is disabled; enable skill-script/code execution in host settings");
                }
                else
                {
                    bool hostRunDeclared = plan is { ToolsOffered: true }
                        && plan.ToolContext?.ScriptRunner != null
                        && plan.Tools.Any(tool => string.Equals(
                            tool?.Name, SkillTools.RunToolName, StringComparison.Ordinal))
                        && !plan.ClientTools.Any(tool => string.Equals(
                            tool?.Name, SkillTools.RunToolName, StringComparison.OrdinalIgnoreCase));
                    if (!hostRunDeclared)
                    {
                        unavailable.Add(
                            "the host-owned skills_run tool is unavailable; use a tool-capable chat model and a host that supports skill scripts");
                    }
                    else if (plan.ToolContext.ScriptRunner is SkillScriptRunner runner && !runner.CanRun)
                    {
                        unavailable.Add(
                            "skills_run is configured but its required safety sandbox is unavailable; "
                            + "configure a script backend that confines filesystem writes and network access");
                    }
                }
            }

            if (route.RequiresNetwork && !options.SkillsAllowNetwork)
            {
                unavailable.Add(
                    "network access is disabled by the user (network access for skill scripts is disabled); "
                    + "enable it in host settings for the web-research step");
            }

            return unavailable.Count == 0
                ? null
                : "This routed workflow cannot start: " + string.Join("; ", unavailable) + ". Then retry.";
        }

        /// <summary>
        /// Downgrade visual inputs to ordinary file attachments for a text-only model,
        /// but only after every referenced image is known to exist in the host tool's
        /// workspace. Validation is a separate pass so a failure never half-mutates
        /// historical messages.
        /// </summary>
        internal static bool TryUseImagesAsStagedFiles(
            List<ChatMessage> messages,
            IReadOnlyDictionary<string, string> stagedFiles)
        {
            if (messages == null || stagedFiles == null)
                return false;

            bool foundImage = false;
            foreach (ChatMessage message in messages)
            {
                if (message?.ImagePaths == null)
                    continue;

                foreach (string imagePath in message.ImagePaths)
                {
                    foundImage = true;
                    if (string.IsNullOrEmpty(imagePath) ||
                        !stagedFiles.ContainsKey(imagePath))
                    {
                        return false;
                    }
                }
            }

            if (!foundImage)
                return false;

            foreach (ChatMessage message in messages)
            {
                if (message?.ImagePaths is { Count: > 0 })
                    message.ImagePaths = null;
            }
            return true;
        }

        /// <summary>
        /// Everything the user attached to this conversation, as files a <c>shell</c>
        /// command may open by name.
        ///
        /// <para>
        /// A text upload's CONTENT is already inlined into the message, but content in
        /// the prompt is not a file on disk: asked to "convert this md file", a model with
        /// only the inline copy re-types it into its program, abridged. Staging the actual
        /// file under the name the user knows it by lets the code read all of it.
        /// </para>
        /// <para>
        /// It is every attachment and not only the text ones, which is the fix for the
        /// failure that reads as the model being stupid: "turn this photo into a PDF" put
        /// a picture in front of a vision model and NO file in front of its interpreter,
        /// so the turn was spent guessing at paths that were never going to exist. An
        /// image, a sound and a clip are files the same way a document is.
        /// </para>
        /// <para>
        /// The paths were resolved (and confined to the upload root) by
        /// <see cref="ChatMessageParser.ResolveAttachmentPaths"/> before this runs.
        /// </para>
        /// <para>
        /// Every upload gets a name of its own, decided by its FIRST appearance and by
        /// nothing after it. A second file with a name already given -- two photos pasted
        /// on a phone are both "image.png" -- is staged as "image-2.png" rather than
        /// dropped, which used to leave the program opening the first photo when the
        /// user meant the second (and refused a text-only model the second image
        /// outright, because it was never staged). The first file keeps its name, so a
        /// later attachment can never change which bytes a name means, and the names of
        /// message i depend on messages 0..i only: the conversation re-renders them
        /// byte for byte on every later turn (see
        /// <see cref="ChatHistoryPreparer.AnnotateAttachmentNames"/>). The suffix has no
        /// spaces or brackets, which a shell command written by a model gets wrong.
        /// A HEIC/HEIF photo reserves the PNG name <see cref="ReadableCodeInputFiles"/>
        /// will stage it under as well, so the converted copy cannot collide with a
        /// real PNG of that name either.
        /// </para>
        /// <para>
        /// What this does not see is the workspace. A session's persistent workspace also
        /// holds what the model wrote, and a name given here can be one of those -- an
        /// "image-2.png" the model saved on an earlier turn, as much as a "report.pdf" --
        /// and staging then replaces the model's file with the upload
        /// (<c>CodeInputFileStager</c> keeps a workspace copy only when it is at least as
        /// new as the upload). The names are not steered around such files because they
        /// must follow from the messages alone: a name that depended on the workspace
        /// would change whenever the workspace did -- a file written, a sweep -- and with
        /// it every later rendering of the message that attached it. Avoiding the
        /// collision needs a record, kept with the workspace, of the names already given.
        /// </para>
        /// </summary>
        internal static IReadOnlyList<CodeInputFile> CollectCodeInputFiles(List<ChatMessage> messages)
        {
            List<CodeInputFile> files = null;
            // Case-insensitively, like the filesystems the workspace lives on.
            var taken = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var sources = new HashSet<string>(StringComparer.Ordinal);

            foreach (ChatMessage message in messages ?? new List<ChatMessage>())
            {
                List<string> paths = message?.AttachmentPaths ?? message?.TextFilePaths;
                if (paths == null)
                    continue;
                List<string> names = message.AttachmentPaths != null
                    ? message.AttachmentNames
                    : message.TextFileNames;

                for (int i = 0; i < paths.Count; i++)
                {
                    string path = paths[i];
                    // The same upload attached again (or sent again with the history) is
                    // the same file under the name it was first given.
                    if (string.IsNullOrEmpty(path) || !sources.Add(path))
                        continue;

                    // Same order as the paths; the stored name stands in when the client
                    // did not send display names. Staged under the form the prompt quotes
                    // it in, so the note naming it names this file.
                    string name = ChatHistoryPreparer.ProseSafeFileName(
                        names != null && i < names.Count && !string.IsNullOrWhiteSpace(names[i])
                            ? Path.GetFileName(names[i])
                            : Path.GetFileName(path));
                    if (name.Length == 0)
                        continue;

                    string distinct = name;
                    for (int n = 2; IsTaken(distinct, path); n++)
                        distinct = Path.GetFileNameWithoutExtension(name) + "-" + n + Path.GetExtension(name);
                    taken.Add(distinct);
                    taken.Add(ReadableName(distinct, path));

                    (files ??= new List<CodeInputFile>()).Add(new CodeInputFile(distinct, path));
                }
            }

            return files ?? (IReadOnlyList<CodeInputFile>)Array.Empty<CodeInputFile>();

            bool IsTaken(string candidate, string source) =>
                taken.Contains(candidate) || taken.Contains(ReadableName(candidate, source));
        }

        /// <summary>
        /// Each upload's path, as the messages reference it, to the name the code tools
        /// stage it under: its <see cref="CollectCodeInputFiles"/> name, with a HEIC photo
        /// named by the PNG <see cref="ReadableCodeInputFiles"/> stages for it. Derived from
        /// the collected list alone -- never from this turn's conversion or staging, which
        /// stage under the same name whatever happens -- so a message is named the same way
        /// on every turn that renders it.
        /// </summary>
        internal static IReadOnlyDictionary<string, string> StagedNamesBySource(IReadOnlyList<CodeInputFile> collected)
        {
            var names = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (CodeInputFile file in collected ?? Array.Empty<CodeInputFile>())
            {
                if (!string.IsNullOrEmpty(file.SourcePath))
                    names.TryAdd(file.SourcePath, ReadableName(file.Name, file.SourcePath));
            }
            return names;
        }

        /// <summary>The name <see cref="ReadableCodeInputFiles"/> stages a file under: a format
        /// Pillow cannot open is named as the PNG it is converted to.</summary>
        private static string ReadableName(string name, string sourcePath) =>
            UnreadableByPillow.Contains(Path.GetExtension(sourcePath ?? string.Empty))
                ? Path.GetFileNameWithoutExtension(name) + ".png"
                : name;

        /// <summary>Image formats the bundled Pillow has no decoder for.</summary>
        private static readonly HashSet<string> UnreadableByPillow =
            new(StringComparer.OrdinalIgnoreCase) { ".heic", ".heif" };

        /// <summary>
        /// The same list, with every attachment the interpreter could not open replaced
        /// by one it can.
        ///
        /// <para>
        /// This is about one file type and one device: an iPhone photo is HEIC, the app
        /// decodes it everywhere (Apple's own image codec) and the bundled Pillow decodes
        /// it nowhere — there is no pure-Python HEIF decoder to stage. So "make a PDF of
        /// this photo" staged a file, named it to the model, and then failed inside
        /// Pillow on a format nothing in the message said anything about. The conversion
        /// is done once per upload, at full resolution (this is the copy a document is
        /// built from, not the thumbnail in the bubble), and cached beside the original.
        /// </para>
        /// <para>
        /// A conversion that fails stages the original bytes, still under the PNG name: the
        /// model then gets Pillow's own error, which is a better outcome than an attachment
        /// that silently disappears from the working directory. The name is not changed
        /// back to .heic because the conversation already named the file -- on every turn,
        /// from the file lists alone (<see cref="StagedNamesBySource"/>) -- and a name that
        /// followed this turn's decode would rewrite an earlier message's note, and point
        /// the model at a file the workspace does not have.
        /// </para>
        /// </summary>
        private IReadOnlyList<CodeInputFile> ReadableCodeInputFiles(IReadOnlyList<CodeInputFile> files)
        {
            if (files.Count == 0)
                return files;

            List<CodeInputFile> converted = null;
            for (int i = 0; i < files.Count; i++)
            {
                CodeInputFile file = files[i];
                if (!UnreadableByPillow.Contains(Path.GetExtension(file.SourcePath ?? string.Empty)))
                {
                    converted?.Add(file);
                    continue;
                }

                converted ??= new List<CodeInputFile>(files.Take(i));
                converted.Add(new CodeInputFile(
                    ReadableName(file.Name, file.SourcePath),
                    TryRenderPng(file.SourcePath, out string png) ? png : file.SourcePath));
            }

            return converted ?? files;
        }

        private bool TryRenderPng(string source, out string png)
        {
            png = Path.Combine(
                _options.UploadDirectory,
                Path.GetFileNameWithoutExtension(source) + "-decoded.png");
            try
            {
                if (File.Exists(png))
                    return true;
                TensorSharp.Models.QwenImage.ImageIO.SavePng(
                    png, TensorSharp.Models.QwenImage.ImageIO.Load(source));
                _uploads.RecordFile(png);
                return true;
            }
            catch (Exception ex)
            {
                _loggerFactory.CreateLogger("TensorSharp.Server.Upload").LogWarning(
                    LogEventIds.UploadReceived,
                    "Could not decode {Source} for the interpreter: {Error}; the original bytes are staged under the PNG name instead",
                    LogContent.Of(source), LogContent.Of(ex.Message));
                try { if (File.Exists(png)) File.Delete(png); } catch { /* best effort */ }
                return false;
            }
        }

        /// <summary>
        /// True when an update already parsed by <see cref="SkillChatLoop"/> contains
        /// user-visible answer text. Thinking and tool-progress-only updates do not
        /// satisfy the empty-answer guard.
        /// </summary>
        internal static bool HasParsedAnswerContent(ChatStreamUpdate update) =>
            update.IsParsed && !string.IsNullOrEmpty(update.Piece);

        private static bool IsNullOrWhiteSpace(StringBuilder text)
        {
            for (int i = 0; i < text.Length; i++)
                if (!char.IsWhiteSpace(text[i]))
                    return false;
            return true;
        }

        /// <summary>Separates raw retry output while preserving already-parsed skill updates.</summary>
        internal static ChatStreamUpdate ParseRetryUpdate(ChatStreamUpdate update, IOutputParser parser)
        {
            if (update.Done || update.IsParsed)
                return update;

            if (update.RawGenerationSuffix != null)
                parser?.SetGenerationPromptSuffix(update.RawGenerationSuffix);
            if (parser == null)
                return update;

            var parsed = parser.Add(update.Piece ?? string.Empty, false);
            return ChatStreamUpdate.Parsed(parsed.Content, parsed.Thinking, parsed.ToolCalls, parsed.RetractedContent);
        }

        /// <summary>
        /// The frames for one separated piece of the answer, keeping
        /// <paramref name="visibleAnswer"/> equal to what a page has shown for the turn.
        /// Text taken back (<see cref="ParsedOutput.RetractedContent"/>) goes as its
        /// reasoning first and then as a whole-answer <c>replace</c>, before any new
        /// content. Two frames, because the hosts' transcript readers take one of
        /// <c>token</c>, <c>replace</c> and <c>thinking</c> from a frame; a relative
        /// "remove this" key would also be one more key every reader has to learn, and
        /// a reader that missed it would keep the reasoning in the answer it sends back.
        /// A spoken turn's speech (<paramref name="spoken"/>) is told the same: the answer text, and what is taken back;
        /// reasoning never reaches it.
        /// </summary>
        internal static IEnumerable<object> AnswerFrames(
            StringBuilder visibleAnswer, string content, string thinking, string retracted, WebUiSpokenTurn spoken = null)
        {
            if (!string.IsNullOrEmpty(thinking))
                yield return WebUiSseEvents.Thinking(thinking);
            if (!string.IsNullOrEmpty(retracted) && visibleAnswer.Length >= retracted.Length
                && visibleAnswer.ToString(visibleAnswer.Length - retracted.Length, retracted.Length) == retracted)
            {
                visibleAnswer.Length -= retracted.Length;
                spoken?.Retract(retracted);
                yield return WebUiSseEvents.Replace(visibleAnswer.ToString());
            }
            if (!string.IsNullOrEmpty(content))
            {
                visibleAnswer.Append(content);
                spoken?.Say(content);
                yield return WebUiSseEvents.Token(content);
            }
        }

        /// <summary>
        /// The skill lookups the disclosure loop has performed since the last call, to be
        /// streamed as their own <c>skill_step</c> frames.
        ///
        /// <para>
        /// The loop deliberately does not forward an intermediate round's tokens - they
        /// carry the tool-call markup - so without this the user would watch a blank
        /// composer for as long as the model spends reading files. These frames are what
        /// they see instead: "read pdf / references/api.md".
        /// </para>
        /// </summary>
        /// <returns>The pending invocations and the new watermark, to pass back on the next call.</returns>
        internal static (SkillToolInvocation[] Pending, int Reported) DrainSkillTrace(
            SkillRequestPlan plan,
            int reported)
        {
            if (plan == null)
                return (Array.Empty<SkillToolInvocation>(), reported);

            lock (plan.Invocations)
            {
                if (plan.Invocations.Count <= reported)
                    return (Array.Empty<SkillToolInvocation>(), reported);
                SkillToolInvocation[] pending = plan.Invocations
                    .GetRange(reported, plan.Invocations.Count - reported)
                    .ToArray();

                if (plan.CompletionRequirement != null)
                {
                    for (int index = 0; index < pending.Length; index++)
                        pending[index] = pending[index] with
                        {
                            Files = Array.Empty<SkillProducedFile>(),
                        };
                }

                return (pending, plan.Invocations.Count);
            }
        }

        internal static SkillProducedFile? TakeVerifiedArtifact(
            SkillRequestPlan plan,
            ref bool reported)
        {
            if (reported || plan?.VerifiedArtifact is not { } artifact)
                return null;
            reported = true;
            return artifact;
        }

        internal static IEnumerable<object> FinalFrames(
            IOutputParser uiParser, bool aborted, string inferenceError,
            ChatSession chatSession, Stopwatch sw, int tokenCount, int turnPromptTokens, int turnKvReusedTokens,
            bool truncated, StringBuilder visibleAnswer, string finishReason = null,
            bool repetitionExplained = false, long evalTokens = 0, long evalNs = 0, KnowledgeToolScope knowledge = null,
            SpokenReplyAudio spoken = null)
        {
            if (uiParser != null && !aborted)
            {
                // The parser's final flush is answer text like any other, and the check
                // below is a few lines away: a turn whose whole answer arrived here would
                // otherwise be told, immediately underneath it, that it never wrote one.
                var finalParsed = uiParser.Add("", true);
                foreach (object frame in AnswerFrames(
                    visibleAnswer, finalParsed.Content, finalParsed.Thinking, finalParsed.RetractedContent))
                    yield return frame;
                if (finalParsed.ToolCalls != null)
                    yield return WebUiSseEvents.ToolCalls(finalParsed.ToolCalls);
            }

            if (!aborted && inferenceError == null)
                foreach (object frame in KnowledgeCitationFrames(visibleAnswer, knowledge))
                    yield return frame;

            // The silence a user actually hits: the turn ran a skill
            // or a tool, streamed plenty of tokens doing it, and then ended without writing
            // an answer. tokenCount is healthy, truncated is false, and the page shows the
            // step that ran followed by nothing at all -- "I do not know what was
            // happening". Say that the turn ended, so the absence is legible. Whatever was
            // shown and then taken back as reasoning does not count, nor does a bare line
            // break: a reply that reasoned, closed the block and wrote an empty call list
            // left nothing else.
            if (!aborted && inferenceError == null && !truncated && tokenCount > 0
                && IsNullOrWhiteSpace(visibleAnswer))
            {
                yield return WebUiSseEvents.Token(
                    "_(The model ended this turn without writing an answer. Any tool or skill"
                    + " above did run -- its output is in the step detail -- but nothing was"
                    + " written after it. Ask it to summarise the result, or try again.)_");
            }

            // A turn the engine ended for repeating itself is the one truncation that IS
            // worth a sentence in the transcript: the user has just watched the same
            // phrase scroll by for a while and the alternative reading -- that the model
            // meant it -- is worse than a note. The skill loop says the same thing with
            // the repeated text quoted; this is the plain-chat path, which has no tools
            // to retry with.
            if (!aborted && inferenceError == null && !repetitionExplained
                && FinishReasonMapper.IsRepetition(finishReason))
            {
                yield return WebUiSseEvents.Token(
                    "\n\n_(The model's output started repeating itself and was stopped."
                    + " Ask it to try a different approach, or rephrase the request.)_");
            }

            // A turn truncated before it wrote anything used to explain itself here, in
            // the answer, as a paragraph about token budgets and thinking channels. It
            // read as the model's reply and it was not one -- the user asked a question
            // and got a lecture about settings. The `done` frame already carries both
            // `truncated` and the token count, so the page can say so in its own chrome
            // if it ever should; the transcript is not the place for it.

            sw.Stop();
            var (generated, tokPerSec) = WebUiTurnStats.Summarize(evalTokens, evalNs, tokenCount, sw.Elapsed.TotalSeconds);
            // `truncated` is the page's "truncated (max tokens reached)" chip, and a
            // repetition stop is not that: the budget was nowhere near spent. The
            // protocols still call it a length stop (FinishReasonMapper.IsTruncated), which
            // is what stops a client dispatching a half-written tool call; the chip is a
            // sentence shown to a person and it would be a false one.
            bool truncatedChip = truncated && !FinishReasonMapper.IsRepetition(finishReason);
            if (spoken != null)
            {
                yield return WebUiSseEvents.DoneSpoken(generated, sw.Elapsed.TotalSeconds, tokPerSec, aborted, inferenceError,
                    chatSession.Id, turnPromptTokens, turnKvReusedTokens, truncatedChip, spoken.AudioId, spoken.Url, spoken.Seconds);
                yield break;
            }
            yield return WebUiSseEvents.Done(generated, sw.Elapsed.TotalSeconds, tokPerSec, aborted, inferenceError, chatSession.Id,
                turnPromptTokens, turnKvReusedTokens, truncatedChip);
        }

        internal static List<ChatMessage> PrepareKnowledgeThinkingRetry(List<ChatMessage> originalMessages,
            List<ChatMessage> preparedMessages, KnowledgeToolScope knowledge, SkillRequestPlan plan)
        {
            if (knowledge == null || plan?.ToolsOffered != true) return preparedMessages;
            // A fresh loop cannot assume that previous tool-result messages remain
            // in its history. Replay its bounded evidence and disable new retrieval
            // before generation instead of starting the same search cycle again.
            (plan.ToolContext.KnowledgeRetrieval ?? knowledge.Retrieval).RequestSynthesis();
            plan.KnowledgeAnswerRecovery = plan.CompletionRequirement == null;
            return SkillPrompt.Apply(originalMessages, KnowledgeTools.Guidance);
        }

        internal static IEnumerable<object> KnowledgeCitationFrames(StringBuilder visibleAnswer, KnowledgeToolScope knowledge)
        {
            if (knowledge == null) yield break;
            var normalized = KnowledgeTools.NormalizeCitationUrls(visibleAnswer.ToString(), knowledge);
            if (normalized.RepairCount > 0)
            {
                visibleAnswer.Clear().Append(normalized.Text);
                yield return WebUiSseEvents.Replace(normalized.Text);
                yield return new { knowledgeCitationRepairs = normalized.RepairCount };
            }
            // Emit a replacement snapshot, including an empty one, only once the
            // final parser flush and any URL repairs have settled the visible answer.
            yield return new { knowledgeSources = KnowledgeCitations.UsedSources(normalized.Text, knowledge)
                .Select(KnowledgeTools.DescribeSource).ToArray() };
        }
    }
}
