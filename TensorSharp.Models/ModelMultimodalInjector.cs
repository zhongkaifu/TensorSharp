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
using System.IO;
using System.Threading;
using TensorSharp;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models
{
    /// <summary>
    /// The multimodal machinery every architecture shares: the embedding caches (by media content, bounded by bytes,
    /// least-recently-used eviction that never takes an entry still in use), the per-request buckets of prepared spans,
    /// the per-request M-RoPE position tables, prefix clamping, trimming, slicing, queueing and the request lifecycle.
    ///
    /// <para>It knows no family. A model's own prompt format - its placeholder tokens, what each expands into, how its
    /// tower is driven, which positions its rows take - is the model's <see cref="IMultimodalPromptExpander"/>, which
    /// runs against this class only through <see cref="IMultimodalPromptContext"/>; loading towers and receiving rows go
    /// through the capability interfaces (<see cref="IVisionCapableModel"/>, <see cref="IAudioCapableModel"/>,
    /// <see cref="IMRoPEPositionSink"/>). A new multimodal family therefore adds its expander and edits nothing here
    /// (<c>MultimodalInjectorFamilyBoundaryTests</c> holds this file to that).</para>
    /// </summary>
    internal sealed class ModelMultimodalInjector : IMultimodalInjector, IMultimodalPromptContext, IDisposable
    {
        private readonly ModelBase _model;
        private readonly Dictionary<string, CachedEmbedding> _visionCache = new(StringComparer.OrdinalIgnoreCase);
        private readonly Dictionary<string, CachedEmbedding> _videoFrameCache = new(StringComparer.OrdinalIgnoreCase);
        private readonly Dictionary<string, CachedEmbedding> _audioCache = new(StringComparer.OrdinalIgnoreCase);

        // Per-request buckets. "" is the default bucket used by direct
        // single-threaded callers (for example InteractiveSession);
        // engine-path callers pass a unique requestId so concurrent requests
        // don't clobber each other's prepared embeddings. Mutations are guarded
        // by _bucketLock because the engine's per-seq Forward (driven by the
        // worker thread inside BatchExecutor) can race the request-thread's
        // ProcessPromptTokens for a different request.
        private readonly object _bucketLock = new();
        private readonly Dictionary<string, List<PreparedEmbeddingSpan>> _visionByRequest = new();
        private readonly Dictionary<string, List<PreparedEmbeddingSpan>> _audioByRequest = new();

        // Per-request flat [T0,H0,W0, T1,H1,W1, ...] position table for
        // interleaved MRoPE-using models. Populated by the family's expansion
        // (IMultimodalPromptContext.SetMRoPEPositions) when an image is in the
        // prompt, then sliced and pushed to the model
        // alongside vision-embedding queueing so prefill RoPE can apply the
        // right per-axis positions to the right rotary dims. Null/missing entry
        // means the request is text-only and standard scalar RoPE is fine.
        private readonly Dictionary<string, int[]> _mropePositionsByRequest = new();

        // Encoders yield GpuComputeLock between blocks. Another request can
        // prepare its prompt during that yield, so a shared "current request"
        // would attach the first encoder's result to the second request. Keep
        // this synchronous expansion's context local to its execution flow.
        private readonly AsyncLocal<PreparationContext> _preparation = new();
        private sealed record PreparationContext(string RequestId,
            List<PreparedEmbeddingSpan> Vision, List<PreparedEmbeddingSpan> Audio)
        {
            // Embeddings this preparation obtained that are not yet in a bucket: an
            // encoder may yield the GPU lock between two images, and another request's
            // insert must not evict (and dispose) the first image's tensor meanwhile.
            public List<CachedEmbedding> Pinned { get; } = new();

            // The device room this request's encoders ask for.
            public MediaRoomRequest Room { get; init; }
        }

        // The embedding cache is keyed by media CONTENT (MediaContentId), so an API
        // client resending the same base64 image each turn encodes it once. It is bounded
        // by bytes and evicted least-recently-used; an entry a prepared prompt still
        // references is never evicted. TS_MM_EMBEDDING_CACHE_MB overrides the default,
        // which scales with host memory (see ResolveEmbeddingCacheBudgetBytes).
        private static readonly long EmbeddingCacheBudgetBytes = ResolveEmbeddingCacheBudgetBytes(
            Environment.GetEnvironmentVariable("TS_MM_EMBEDDING_CACHE_MB"),
            GC.GetGCMemoryInfo().TotalAvailableMemoryBytes);
        private long _embeddingCacheBytes;
        private long _embeddingUseClock;

        private const long MinEmbeddingCacheBudgetBytes = 512L << 20;
        private const long MaxEmbeddingCacheBudgetBytes = 4L << 30;

        /// <summary>
        /// Every image a prompt carries is looked up here, including those its reused
        /// KV prefix already covers. Concurrent agents that resend a window of
        /// screenshots each turn cycle through the cache, and once their combined
        /// windows exceed it, least-recently-used eviction misses on every image: four
        /// lanes of seven 1008-token Qwen screenshots (20.6 MB each) overran the old
        /// fixed 512 MB and re-encoded all 28 every turn. The default is 1/64 of host
        /// memory within [512 MB, 4 GB].
        /// </summary>
        internal static long ResolveEmbeddingCacheBudgetBytes(string setting, long availableMemoryBytes)
        {
            if (long.TryParse(setting, out long mb) && mb > 0)
                return mb * 1024L * 1024L;
            return Math.Clamp(availableMemoryBytes / 64, MinEmbeddingCacheBudgetBytes, MaxEmbeddingCacheBudgetBytes);
        }
        private List<PreparedEmbeddingSpan> _preparedVisionEmbeddings =>
            _preparation.Value?.Vision ?? GetOrCreateBucket(_visionByRequest, "");
        private List<PreparedEmbeddingSpan> _preparedAudioEmbeddings =>
            _preparation.Value?.Audio ?? GetOrCreateBucket(_audioByRequest, "");
        private string _currentRequestId => _preparation.Value?.RequestId ?? "";

        private sealed class CachedEmbedding : IMediaEmbedding, IDisposable
        {
            public CachedEmbedding(
                string fullPath,
                long fileSize,
                long lastWriteUtcTicks,
                Tensor embeddings,
                int tokenCount,
                int gridHeight = 0,
                int gridWidth = 0)
                : this(fullPath, fileSize, lastWriteUtcTicks, embeddings, tokenCount, gridHeight, gridWidth, 0, 0)
            {
            }

            public CachedEmbedding(
                string fullPath,
                long fileSize,
                long lastWriteUtcTicks,
                Tensor embeddings,
                int tokenCount,
                int gridHeight,
                int gridWidth,
                long secondFileSize,
                long secondLastWriteUtcTicks)
            {
                FullPath = fullPath;
                FileSize = fileSize;
                LastWriteUtcTicks = lastWriteUtcTicks;
                Embeddings = embeddings;
                TokenCount = tokenCount;
                GridHeight = gridHeight;
                GridWidth = gridWidth;
                SecondFileSize = secondFileSize;
                SecondLastWriteUtcTicks = secondLastWriteUtcTicks;
            }

            public string FullPath { get; }
            /// <summary>What the embedding encodes, by content: the cache key and the
            /// identity the engine compares for prompt reuse (PromptMediaSpan).</summary>
            public string ContentId { get; set; }
            public long LastUsed { get; set; }
            public int PreparationPins { get; set; }
            public long Bytes => Embeddings == null
                ? 0
                : TensorDimensionHelpers.ElementCount(Embeddings.Sizes) * Embeddings.ElementType.Size();
            public long FileSize { get; }
            public long LastWriteUtcTicks { get; }
            public Tensor Embeddings { get; }
            public int TokenCount { get; }
            public int GridHeight { get; }
            public int GridWidth { get; }
            public long SecondFileSize { get; }
            public long SecondLastWriteUtcTicks { get; }

            public bool Matches(long fileSize, long lastWriteUtcTicks) =>
                FileSize == fileSize && LastWriteUtcTicks == lastWriteUtcTicks;

            public bool MatchesPair(long firstSize, long firstTicks, long secondSize, long secondTicks) =>
                Matches(firstSize, firstTicks) && SecondFileSize == secondSize && SecondLastWriteUtcTicks == secondTicks;

            public void Dispose()
            {
                Embeddings?.Dispose();
            }
        }

        private sealed class PreparedEmbeddingSpan
        {
            public PreparedEmbeddingSpan(
                CachedEmbedding cacheEntry,
                int insertPosition,
                int promptTokenStart,
                int promptTokenEndExclusive)
            {
                CacheEntry = cacheEntry;
                InsertPosition = insertPosition;
                PromptTokenStart = promptTokenStart;
                PromptTokenEndExclusive = promptTokenEndExclusive;
            }

            public CachedEmbedding CacheEntry { get; }
            public int InsertPosition { get; set; }
            public int PromptTokenStart { get; set; }
            public int PromptTokenEndExclusive { get; set; }
            public int EndPosition => InsertPosition + CacheEntry.TokenCount;
        }

        public ModelMultimodalInjector(ModelBase model)
        {
            _model = model;
        }

        private static string NormalizeRequestId(string requestId) => requestId ?? "";

        private List<PreparedEmbeddingSpan> GetOrCreateBucket(
            Dictionary<string, List<PreparedEmbeddingSpan>> buckets, string requestId)
        {
            lock (_bucketLock)
            {
                if (!buckets.TryGetValue(requestId, out var list))
                {
                    list = new List<PreparedEmbeddingSpan>();
                    buckets[requestId] = list;
                }
                return list;
            }
        }

        public void LoadProjectors(string mmProjPath)
        {
            if (string.IsNullOrWhiteSpace(mmProjPath))
                return;

            if (_model is IVisionCapableModel sees)
                using (TensorSharp.Runtime.StartupTimeline.Begin("vision tower"))
                    sees.LoadVisionEncoder(mmProjPath);

            // A vision shard is not handed to the audio loaders (IAudioEncoderLoader.ReadsProjector).
            var hears = _model as IAudioEncoderLoader;
            if (hears != null ? hears.ReadsProjector(mmProjPath) : !IsSafetensorsProjector(mmProjPath))
            {
                if (hears != null)
                    using (TensorSharp.Runtime.StartupTimeline.Begin("audio encoder"))
                        hears.LoadAudioEncoder(mmProjPath);
                // A speaking LLM's speech decoder lives in its mmproj too (LFM3-Omni's a.gen.*).
                if (_model is TensorSharp.Models.Audio.ISpeechOutputLoader speaks)
                    using (TensorSharp.Runtime.StartupTimeline.Begin("speech decoder"))
                        speaks.LoadSpeechOutput(mmProjPath);
            }
        }

        /// <summary>Whether a projector path is a HuggingFace safetensors shard rather
        /// than an mmproj GGUF; see <c>Gemma4VisionTower.IsSafetensorsProjector</c>,
        /// which dispatches on the same extension and then validates the header.</summary>
        private static bool IsSafetensorsProjector(string path)
            => !string.IsNullOrEmpty(path)
               && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);

        public List<int> ProcessPromptTokens(List<ChatMessage> history, List<int> inputTokens, string requestId = null)
            => ProcessPromptTokens(history, inputTokens, requestId, cacheScope: null, CancellationToken.None);

        public List<int> ProcessPromptTokens(List<ChatMessage> history, List<int> inputTokens, string requestId, string cacheScope,
            CancellationToken cancellationToken)
        {
            // An encode is a use of the model the engine does not see: registered so an
            // unload waits for it (or stops it at its next yield) instead of freeing the
            // encoder's weights under it. See ModelBase.BeginRetirement.
            if (!_model.TryEnterUse())
                throw new ModelUnloadedException();
            try
            {
                using var room = new MediaRoomRequest(requestId, cacheScope, cancellationToken);
                return ProcessPromptTokensCore(history, inputTokens, requestId, room);
            }
            finally
            {
                _model.ExitUse();
            }
        }

        /// <summary>
        /// The family's expansion, its encoders' runs included. An encoder the device has no memory for gets room from the model
        /// (<see cref="ModelBase.MakeRoomForMedia"/>: idle state given back, then a running request's end waited for) and the
        /// expansion runs again: what it encoded before comes from the media caches. It ends with the media encoded or with the
        /// model's refusal, which the hosts answer with. One place for every family's pictures, clips and recordings.
        /// </summary>
        private List<int> Expand(IMultimodalPromptExpander expander, PreparationContext current, List<ChatMessage> history, List<int> inputTokens)
        {
            while (true)
            {
                try
                {
                    return current.Room.Encode(_model, () => expander.ExpandMultimodalPrompt(this, history, inputTokens));
                }
                catch (Exception ex) when (DeviceMemoryFailure.Is(ex))
                {
                    current.Room.Failed(ex);
                }
                _model.MakeRoomForMedia(current.Room);
                current.Vision.Clear();
                current.Audio.Clear();
            }
        }

        /// <summary>Before an encoder runs on media no cache holds.</summary>
        private void EnsureRoomForEncoder()
        {
            if (_preparation.Value?.Room is { } room) _model.EnsureRoomForEncoder(room);
        }

        private List<int> ProcessPromptTokensCore(List<ChatMessage> history, List<int> inputTokens, string requestId, MediaRoomRequest room)
        {
            string key = NormalizeRequestId(requestId);
            var previous = _preparation.Value;
            var current = new PreparationContext(key,
                GetOrCreateBucket(_visionByRequest, key), GetOrCreateBucket(_audioByRequest, key)) { Room = room };
            _preparation.Value = current;
            try
            {
                current.Vision.Clear();
                current.Audio.Clear();
                if (history == null || history.Count == 0 || inputTokens == null || inputTokens.Count == 0)
                    return inputTokens;
                if (_model is IMultimodalPromptExpander expander)
                    return Expand(expander, current, history, inputTokens);

                // A model that declares it can SEE but names no expander leaves its
                // image placeholders in the prompt as ordinary text and never queues a
                // single embedding — the model then answers fluently about pixels it
                // never received. Half-wiring a family is a build-time mistake, so say
                // so instead of hallucinating.
                if (_model is IVisionCapableModel { IsVisionEncoderLoaded: true }
                    && HasImagePaths(history))
                {
                    throw new InvalidOperationException(
                        $"'{_model.GetType().Name}' has a vision encoder loaded but declares no " +
                        "IMultimodalPromptExpander, so its image placeholders cannot be expanded. " +
                        "Implement ExpandMultimodalPrompt for this architecture.");
                }
                return inputTokens;
            }
            finally
            {
                foreach (CachedEmbedding pinned in current.Pinned)
                    pinned.PreparationPins--;
                current.Pinned.Clear();
                _preparation.Value = previous;
            }
        }

        /// <summary>Tests: <paramref name="prepare"/> registers <paramref name="requestId"/>'s spans as a family's expander
        /// would (<see cref="IMultimodalPromptContext.StoreEmbedding"/>, AddVisionSpan, AddAudioSpan), in the request's
        /// preparation scope and without a tower: the engine then slices and queues them as it does a real prompt's.</summary>
        internal void PrepareForTests(string requestId, Action<IMultimodalPromptContext> prepare)
        {
            ArgumentNullException.ThrowIfNull(prepare);
            string key = NormalizeRequestId(requestId);
            var previous = _preparation.Value;
            var current = new PreparationContext(key,
                GetOrCreateBucket(_visionByRequest, key), GetOrCreateBucket(_audioByRequest, key));
            _preparation.Value = current;
            try
            {
                current.Vision.Clear();
                current.Audio.Clear();
                prepare(this);
            }
            finally
            {
                foreach (CachedEmbedding pinned in current.Pinned)
                    pinned.PreparationPins--;
                current.Pinned.Clear();
                _preparation.Value = previous;
            }
        }

        public IReadOnlyList<PromptMediaSpan> GetPreparedMediaSpans(string requestId)
        {
            string key = NormalizeRequestId(requestId);
            var spans = new List<PromptMediaSpan>();
            lock (_bucketLock)
            {
                if (_visionByRequest.TryGetValue(key, out var vision))
                    foreach (var span in vision)
                        spans.Add(ToMediaSpan(span));
                if (_audioByRequest.TryGetValue(key, out var audio))
                    foreach (var span in audio)
                        spans.Add(ToMediaSpan(span));
            }
            spans.Sort((a, b) => a.Start.CompareTo(b.Start));
            return spans;
        }

        private static PromptMediaSpan ToMediaSpan(PreparedEmbeddingSpan span)
            => new(span.PromptTokenStart, span.PromptTokenEndExclusive,
                span.CacheEntry.ContentId ?? "path:" + span.CacheEntry.FullPath);

        public int ClampReusablePrefix(int reusablePrefixTokenCount, string requestId = null)
        {
            string key = NormalizeRequestId(requestId);
            var visionBucket = GetOrCreateBucket(_visionByRequest, key);
            var audioBucket = GetOrCreateBucket(_audioByRequest, key);
            int clamped = ClampReusablePrefix(reusablePrefixTokenCount, visionBucket);
            clamped = ClampReusablePrefix(clamped, audioBucket);
            return clamped;
        }

        public int ClampTrimStart(int trimStartTokenCount, string requestId = null)
        {
            string key = NormalizeRequestId(requestId);
            var visionBucket = GetOrCreateBucket(_visionByRequest, key);
            var audioBucket = GetOrCreateBucket(_audioByRequest, key);
            int clamped = ClampTrimStart(trimStartTokenCount, visionBucket);
            clamped = ClampTrimStart(clamped, audioBucket);
            return clamped;
        }

        public void TrimPreparedPrompt(int trimStartTokenCount, string requestId = null)
        {
            string key = NormalizeRequestId(requestId);
            TrimPreparedPrompt(GetOrCreateBucket(_visionByRequest, key), trimStartTokenCount);
            TrimPreparedPrompt(GetOrCreateBucket(_audioByRequest, key), trimStartTokenCount);
        }

        public bool QueuePromptEmbeddings(int reusablePrefixTokenCount, string requestId = null)
        {
            string key = NormalizeRequestId(requestId);
            var visionBucket = GetOrCreateBucket(_visionByRequest, key);
            var audioBucket = GetOrCreateBucket(_audioByRequest, key);
            bool queued = QueuePreparedVisionEmbeddings(visionBucket, reusablePrefixTokenCount);
            queued |= QueuePreparedAudioEmbeddings(audioBucket, reusablePrefixTokenCount);
            return queued;
        }

        /// <summary>
        /// Hand this request's prepared image spans to <paramref name="sink"/> instead of to the model.
        ///
        /// <para>This is what makes concurrent image requests safe: a caller that owns per-request
        /// state (the diffusion scheduler owns one <c>DiffusionSeqState</c> per sequence) routes the
        /// spans onto that state, so two requests in flight cannot overwrite one another. The sink
        /// takes ownership of each tensor it is handed.</para>
        /// </summary>
        public bool QueuePromptEmbeddings(int reusablePrefixTokenCount, string requestId,
            Action<Tensor, int> sink)
        {
            ArgumentNullException.ThrowIfNull(sink);
            string key = NormalizeRequestId(requestId);
            var visionBucket = GetOrCreateBucket(_visionByRequest, key);

            bool queued = false;
            foreach (var span in visionBucket)
            {
                if (span.EndPosition <= reusablePrefixTokenCount)
                    continue;
                sink(CloneTensor(span.CacheEntry.Embeddings), span.InsertPosition - reusablePrefixTokenCount);
                queued = true;
            }
            return queued;
        }

        public bool QueuePromptEmbeddingsForSlice(int promptStartToken, int tokenCount, string requestId = null)
        {
            if (tokenCount <= 0)
                return false;
            if (promptStartToken < 0)
                throw new ArgumentOutOfRangeException(nameof(promptStartToken));

            long promptEndToken = (long)promptStartToken + tokenCount;
            if (promptEndToken > int.MaxValue)
                promptEndToken = int.MaxValue;

            string key = NormalizeRequestId(requestId);
            var visionBucket = GetOrCreateBucket(_visionByRequest, key);
            var audioBucket = GetOrCreateBucket(_audioByRequest, key);
            bool queued = QueuePreparedVisionEmbeddingsForSlice(visionBucket, promptStartToken, (int)promptEndToken);
            queued |= QueuePreparedAudioEmbeddingsForSlice(audioBucket, promptStartToken, (int)promptEndToken);

            // Also push the matching slice of MRoPE positions onto the model
            // so the upcoming Forward call can apply interleaved per-axis
            // rotations to image-region rotary dims. Text-only requests skip
            // this (TryGet returns null) and the model uses scalar positions.
            int[] mropeSlice = TryGetMRoPEPositionsForSlice(requestId, promptStartToken, tokenCount);
            if (mropeSlice != null && _model is IMRoPEPositionSink mrope)
            {
                mrope.SetMRoPEPositions(mropeSlice);
                queued = true;
            }
            return queued;
        }

        /// <summary>Store the flat (T,H,W) position table for a request. Length
        /// must equal 3 * promptTokenCount. Pass null to clear.</summary>
        internal void SetMRoPEPositions(string requestId, int[] flatThw)
        {
            string key = NormalizeRequestId(requestId);
            lock (_bucketLock)
            {
                if (flatThw == null) _mropePositionsByRequest.Remove(key);
                else _mropePositionsByRequest[key] = flatThw;
            }
        }

        /// <summary>The MRoPE positions of the request's rows [promptStartToken, promptStartToken + tokenCount), one
        /// for each of them: the prompt's from its table, and past the prompt's end, where a request that gave its
        /// slot back computes the tokens of its reply again, or one goes on from a shared prompt
        /// (<see cref="SharePreparedPrompt"/>), those decode gives them (index + <see cref="PositionDelta"/>).
        /// Returns null if the request has no MRoPE positions (text-only request).</summary>
        internal int[] TryGetMRoPEPositionsForSlice(string requestId, int promptStartToken, int tokenCount)
        {
            if (tokenCount <= 0) return null;
            string key = NormalizeRequestId(requestId);
            int[] full;
            lock (_bucketLock)
            {
                if (!_mropePositionsByRequest.TryGetValue(key, out full) || full == null)
                    return null;
            }
            int total = full.Length / 3;
            if (total == 0) return null;
            int len = Math.Clamp(total - promptStartToken, 0, tokenCount);
            int[] slice = new int[checked(tokenCount * 3)];
            if (len > 0) Buffer.BlockCopy(full, promptStartToken * 3 * sizeof(int), slice, 0, len * 3 * sizeof(int));
            if (len < tokenCount)
            {
                int delta = PositionDelta(full);
                for (int row = len; row < tokenCount; row++)
                    slice.AsSpan(3 * row, 3).Fill(checked(promptStartToken + row + delta));
            }
            return slice;
        }

        /// <summary>The M-RoPE position delta of a request whose prompt has a position
        /// table: the largest axis of its last row, plus one, minus the prompt length -
        /// HF / SGLang <c>mrope_position_delta</c>. Every token past the prompt sits at
        /// its KV index plus this. False for a text-only request (delta 0).</summary>
        internal bool TryGetMRoPEPositionDelta(string requestId, out int delta)
        {
            delta = 0;
            string key = NormalizeRequestId(requestId);
            int[] full;
            lock (_bucketLock)
            {
                if (!_mropePositionsByRequest.TryGetValue(key, out full) || full == null)
                    return false;
            }
            if (full.Length < 3)
                return false;
            delta = PositionDelta(full);
            return true;
        }

        private static int PositionDelta(int[] full)
        {
            // The next scalar position is one past the largest axis of the last row (HF's
            // llm_positions.max() + 1 - len(input_ids)): arithmetic of the table itself,
            // whichever model's expansion built it.
            int rows = full.Length / 3, last = 3 * (rows - 1);
            int max = Math.Max(full[last], Math.Max(full[last + 1], full[last + 2]));
            return checked(max + 1 - rows);
        }

        public bool HasPendingEmbeddings(string requestId)
        {
            string key = NormalizeRequestId(requestId);
            lock (_bucketLock)
            {
                if (_visionByRequest.TryGetValue(key, out var vision) && vision.Count > 0)
                    return true;
                if (_audioByRequest.TryGetValue(key, out var audio) && audio.Count > 0)
                    return true;
                return false;
            }
        }

        /// <summary>Nothing is encoded and no lock of the device's is taken: requests that branch from one prompt cost no more than their
        /// tokens.</summary>
        public void SharePreparedPrompt(string prepared, string requestId)
        {
            string from = NormalizeRequestId(prepared), to = NormalizeRequestId(requestId);
            ArgumentException.ThrowIfNullOrEmpty(from, nameof(prepared));
            ArgumentException.ThrowIfNullOrEmpty(to, nameof(requestId));
            if (from == to) throw new ArgumentException("A request shares another's prompt, not its own.", nameof(requestId));
            lock (_bucketLock)
            {
                // (What follows the shared prompt is text: its positions go on from the table's end, see TryGetMRoPEPositionsForSlice.)
                if (_mropePositionsByRequest.TryGetValue(from, out int[] positions)) _mropePositionsByRequest[to] = positions;
                if (_visionByRequest.TryGetValue(from, out var vision)) _visionByRequest[to] = new List<PreparedEmbeddingSpan>(vision);
                if (_audioByRequest.TryGetValue(from, out var audio)) _audioByRequest[to] = new List<PreparedEmbeddingSpan>(audio);
            }
        }

        public void ClearPreparedPromptState(string requestId)
        {
            string key = NormalizeRequestId(requestId);
            lock (_bucketLock)
            {
                if (_visionByRequest.TryGetValue(key, out var vision))
                    vision.Clear();
                if (_audioByRequest.TryGetValue(key, out var audio))
                    audio.Clear();
                _mropePositionsByRequest.Remove(key);
                if (key.Length > 0)
                {
                    // Drop the buckets entirely so a finished request doesn't leak
                    // dictionary entries. The default bucket ("") stays around.
                    _visionByRequest.Remove(key);
                    _audioByRequest.Remove(key);
                }
            }
        }

        // ------------------------------------------------------------------ the families' view (IMultimodalPromptContext)
        //
        // A family's expansion reaches the machinery below only through these members: every one forwards to the same
        // private operation its code called while it lived in this class, so a prompt expands to the same tokens, spans,
        // positions and cache entries as before.

        IMediaEmbedding IMultimodalPromptContext.GetOrCreateEmbedding(
            MediaCacheKind kind, string path, Func<string, EncodedMedia> encode)
        {
            ArgumentNullException.ThrowIfNull(encode);
            return GetOrCreateCachedEmbedding(CacheOf(kind), path, fullPath =>
            {
                EncodedMedia media = encode(fullPath);
                return CreateCachedEmbedding(fullPath, media.Embeddings, media.GridHeight, media.GridWidth);
            });
        }

        IReadOnlyList<IMediaEmbedding> IMultimodalPromptContext.GetOrCreatePairEmbeddings(MediaCacheKind kind,
            IReadOnlyList<MediaPairSource> pairs, Func<IReadOnlyList<int>, IReadOnlyList<EncodedMedia>> encodeMissing)
        {
            ArgumentNullException.ThrowIfNull(pairs);
            ArgumentNullException.ThrowIfNull(encodeMissing);
            return GetOrCreatePairEmbeddings(CacheOf(kind), pairs, encodeMissing);
        }

        IMediaEmbedding IMultimodalPromptContext.FindEmbedding(MediaCacheKind kind, string key)
            => CacheOf(kind).TryGetValue(key, out CachedEmbedding cached) ? cached : null;

        void IMultimodalPromptContext.Retain(IMediaEmbedding embedding) => TouchAndPin(EntryOf(embedding));

        IMediaEmbedding IMultimodalPromptContext.StoreEmbedding(
            MediaCacheKind kind, string key, string sourcePath, Tensor embeddings)
        {
            ArgumentNullException.ThrowIfNull(key);
            Dictionary<string, CachedEmbedding> cache = CacheOf(kind);
            CachedEmbedding entry = CreateCachedEmbedding(sourcePath, embeddings);
            entry.ContentId = key;
            AddCachedEmbedding(cache, key, entry);
            return entry;
        }

        void IMultimodalPromptContext.AddVisionSpan(
            IMediaEmbedding embedding, int insertPosition, int promptTokenStart, int promptTokenEndExclusive)
            => _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(
                EntryOf(embedding), insertPosition, promptTokenStart, promptTokenEndExclusive));

        void IMultimodalPromptContext.AddAudioSpan(
            IMediaEmbedding embedding, int insertPosition, int promptTokenStart, int promptTokenEndExclusive)
            => _preparedAudioEmbeddings.Add(new PreparedEmbeddingSpan(
                EntryOf(embedding), insertPosition, promptTokenStart, promptTokenEndExclusive));

        // Stashed for the request being prepared, so QueuePromptEmbeddingsForSlice can push
        // the right slice into the model just before each Forward call.
        void IMultimodalPromptContext.SetMRoPEPositions(int[] flatThw) => SetMRoPEPositions(_currentRequestId, flatThw);

        private Dictionary<string, CachedEmbedding> CacheOf(MediaCacheKind kind) => kind switch
        {
            MediaCacheKind.Image => _visionCache,
            MediaCacheKind.VideoFrame => _videoFrameCache,
            MediaCacheKind.Audio => _audioCache,
            _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown media cache."),
        };

        /// <summary>The cache entry behind a handle this injector handed out.</summary>
        private static CachedEmbedding EntryOf(IMediaEmbedding embedding)
        {
            ArgumentNullException.ThrowIfNull(embedding);
            return embedding as CachedEmbedding
                ?? throw new ArgumentException("The embedding did not come from the injector's media caches.", nameof(embedding));
        }

        /// <summary>
        /// The entries of <paramref name="pairs"/>, in order: each is cached under its pair's key with both files' size and
        /// write time (taken before encoding), so a path-identified pair is current only while neither file changed. The
        /// pairs not cached yet (or stale) are encoded by one call of <paramref name="encodeMissing"/>, which can stack
        /// several per tower graph where the backend can.
        /// </summary>
        private List<CachedEmbedding> GetOrCreatePairEmbeddings(
            Dictionary<string, CachedEmbedding> cache,
            IReadOnlyList<MediaPairSource> pairs,
            Func<IReadOnlyList<int>, IReadOnlyList<EncodedMedia>> encodeMissing)
        {
            var result = new CachedEmbedding[pairs.Count];
            var misses = new List<(int Index, string Key, long FirstSize, long FirstTicks, long SecondSize, long SecondTicks)>();
            for (int i = 0; i < pairs.Count; i++)
            {
                string key = pairs[i].Key;
                GetMediaVersion(pairs[i].FirstPath, out long firstSize, out long firstTicks);
                GetMediaVersion(pairs[i].SecondPath, out long secondSize, out long secondTicks);
                if (cache.TryGetValue(key, out var cached) &&
                    (cached.ContentId != null && !key.Contains("path:", StringComparison.Ordinal)
                        || cached.MatchesPair(firstSize, firstTicks, secondSize, secondTicks)))
                {
                    TouchAndPin(cached);
                    result[i] = cached;
                    continue;
                }
                if (cached != null)
                    RemoveCachedEmbedding(cache, key, cached);
                misses.Add((i, key, firstSize, firstTicks, secondSize, secondTicks));
            }
            if (misses.Count == 0)
                return new List<CachedEmbedding>(result);

            EnsureRoomForEncoder();
            IReadOnlyList<EncodedMedia> encoded = encodeMissing(misses.ConvertAll(m => m.Index));
            if (encoded == null || encoded.Count != misses.Count)
                throw new InvalidOperationException(
                    $"The media encoder returned {encoded?.Count ?? 0} embedding(s) for {misses.Count} missing pair(s).");
            for (int m = 0; m < misses.Count; m++)
            {
                var miss = misses[m];
                EncodedMedia media = encoded[m];
                var fresh = new CachedEmbedding(miss.Key, miss.FirstSize, miss.FirstTicks, media.Embeddings,
                    (int)media.Embeddings.Sizes[0], media.GridHeight, media.GridWidth, miss.SecondSize, miss.SecondTicks)
                {
                    ContentId = miss.Key,
                };
                if (!miss.Key.Contains("path:", StringComparison.Ordinal)
                    && TryTakeRacedEntry(cache, miss.Key, fresh, out CachedEmbedding raced))
                {
                    result[miss.Index] = raced;
                    continue;
                }
                AddCachedEmbedding(cache, miss.Key, fresh);
                result[miss.Index] = fresh;
            }
            return new List<CachedEmbedding>(result);
        }

        private CachedEmbedding GetOrCreateCachedEmbedding(
            Dictionary<string, CachedEmbedding> cache,
            string path,
            Func<string, CachedEmbedding> factory)
        {
            string fullPath = MediaPrompt.NormalizePath(path);
            GetMediaVersion(fullPath, out long fileSize, out long lastWriteUtcTicks);

            // Keyed by what the file CONTAINS, namespaced by the cache (image, video
            // frame, audio: each is encoded differently). A file that cannot be hashed
            // keeps the old path identity, still guarded by its size and write time.
            string contentHash = MediaContentId.OfFile(fullPath);
            string kind = ReferenceEquals(cache, _audioCache) ? "aud"
                : ReferenceEquals(cache, _videoFrameCache) ? "vf" : "img";
            string key = contentHash != null ? kind + ":" + contentHash : kind + ":path:" + fullPath;

            if (cache.TryGetValue(key, out var cached)
                && (contentHash != null || cached.Matches(fileSize, lastWriteUtcTicks)))
            {
                TouchAndPin(cached);
                return cached;
            }

            if (cached != null)
                RemoveCachedEmbedding(cache, key, cached);
            EnsureRoomForEncoder();
            CachedEmbedding fresh = factory(fullPath);
            if (contentHash != null && TryTakeRacedEntry(cache, key, fresh, out CachedEmbedding raced))
                return raced;
            fresh.ContentId = key;
            AddCachedEmbedding(cache, key, fresh);
            return fresh;
        }

        /// <summary>
        /// Every encoder yields the GPU compute lock between blocks, so another preparation
        /// carrying the same media can encode and cache it while this one is still encoding.
        /// Keep that entry (it may already be in a prepared prompt) and drop this copy;
        /// overwriting it lost the entry without disposing it or releasing its bytes.
        /// </summary>
        private bool TryTakeRacedEntry(
            Dictionary<string, CachedEmbedding> cache, string key, CachedEmbedding fresh, out CachedEmbedding raced)
        {
            if (!cache.TryGetValue(key, out raced))
                return false;
            fresh.Dispose();
            TouchAndPin(raced);
            return true;
        }

        private void TouchAndPin(CachedEmbedding entry)
        {
            entry.LastUsed = ++_embeddingUseClock;
            PreparationContext context = _preparation.Value;
            if (context != null)
            {
                entry.PreparationPins++;
                context.Pinned.Add(entry);
            }
        }

        private void AddCachedEmbedding(Dictionary<string, CachedEmbedding> cache, string key, CachedEmbedding entry)
        {
            // A path-identified entry that went stale while this one was encoding: release
            // its bytes (and its tensor, unless a prepared prompt still uses it).
            if (cache.TryGetValue(key, out CachedEmbedding displaced) && !ReferenceEquals(displaced, entry))
                RemoveCachedEmbedding(cache, key, displaced);
            cache[key] = entry;
            _embeddingCacheBytes += entry.Bytes;
            TouchAndPin(entry);
            EvictEmbeddingsBeyondBudget();
        }

        private void RemoveCachedEmbedding(Dictionary<string, CachedEmbedding> cache, string key, CachedEmbedding entry)
        {
            cache.Remove(key);
            _embeddingCacheBytes -= entry.Bytes;
            if (!IsEmbeddingInUse(entry))
                entry.Dispose();
        }

        /// <summary>Evict least-recently-used embeddings until the cache fits its byte
        /// budget, skipping any a prepared prompt (or a preparation in progress) still
        /// references. Callers hold the model's GPU compute lock, as every encoder does.</summary>
        private void EvictEmbeddingsBeyondBudget()
        {
            while (_embeddingCacheBytes > EmbeddingCacheBudgetBytes)
            {
                Dictionary<string, CachedEmbedding> victimCache = null;
                string victimKey = null;
                CachedEmbedding victim = null;
                foreach (var cache in new[] { _visionCache, _videoFrameCache, _audioCache })
                {
                    foreach (var pair in cache)
                    {
                        if (victim != null && pair.Value.LastUsed >= victim.LastUsed)
                            continue;
                        if (IsEmbeddingInUse(pair.Value))
                            continue;
                        victimCache = cache;
                        victimKey = pair.Key;
                        victim = pair.Value;
                    }
                }
                if (victim == null)
                    return;   // everything left is in use; the budget is exceeded for now
                victimCache.Remove(victimKey);
                _embeddingCacheBytes -= victim.Bytes;
                victim.Dispose();
            }
        }

        private bool IsEmbeddingInUse(CachedEmbedding entry)
        {
            if (entry.PreparationPins > 0)
                return true;
            lock (_bucketLock)
            {
                foreach (var bucket in _visionByRequest.Values)
                    foreach (var span in bucket)
                        if (ReferenceEquals(span.CacheEntry, entry))
                            return true;
                foreach (var bucket in _audioByRequest.Values)
                    foreach (var span in bucket)
                        if (ReferenceEquals(span.CacheEntry, entry))
                            return true;
            }
            return false;
        }

        private static CachedEmbedding CreateCachedEmbedding(string fullPath, Tensor embeddings, int gridHeight = 0, int gridWidth = 0)
        {
            GetMediaVersion(fullPath, out long fileSize, out long lastWriteUtcTicks);
            return new CachedEmbedding(
                fullPath,
                fileSize,
                lastWriteUtcTicks,
                embeddings,
                (int)embeddings.Sizes[0],
                gridHeight,
                gridWidth);
        }

        private bool QueuePreparedVisionEmbeddings(List<PreparedEmbeddingSpan> bucket, int reusablePrefixTokenCount)
        {
            if (bucket.Count == 0 || _model is not IVisionCapableModel sink)
                return false;

            bool queued = false;
            foreach (var span in bucket)
            {
                if (span.EndPosition <= reusablePrefixTokenCount)
                    continue;

                sink.SetVisionEmbeddings(CloneTensor(span.CacheEntry.Embeddings),
                    span.InsertPosition - reusablePrefixTokenCount);
                queued = true;
            }

            return queued;
        }

        private bool QueuePreparedAudioEmbeddings(List<PreparedEmbeddingSpan> bucket, int reusablePrefixTokenCount)
        {
            if (bucket.Count == 0 || _model is not IAudioCapableModel sink)
                return false;

            bool queued = false;
            foreach (var span in bucket)
            {
                if (span.EndPosition <= reusablePrefixTokenCount)
                    continue;

                sink.SetAudioEmbeddings(CloneTensor(span.CacheEntry.Embeddings),
                    span.InsertPosition - reusablePrefixTokenCount);
                queued = true;
            }

            return queued;
        }

        private bool QueuePreparedVisionEmbeddingsForSlice(List<PreparedEmbeddingSpan> bucket, int promptStartToken, int promptEndToken)
        {
            if (bucket.Count == 0 || _model is not IVisionCapableModel sink)
                return false;

            bool queued = false;
            foreach (var span in bucket)
            {
                if (!TryCloneOverlappingEmbeddingRows(span, promptStartToken, promptEndToken,
                        out Tensor embeddings, out int insertPosition))
                    continue;

                sink.SetVisionEmbeddings(embeddings, insertPosition);
                queued = true;
            }

            return queued;
        }

        private bool QueuePreparedAudioEmbeddingsForSlice(List<PreparedEmbeddingSpan> bucket, int promptStartToken, int promptEndToken)
        {
            if (bucket.Count == 0 || _model is not IAudioCapableModel sink)
                return false;

            bool queued = false;
            foreach (var span in bucket)
            {
                if (!TryCloneOverlappingEmbeddingRows(span, promptStartToken, promptEndToken,
                        out Tensor embeddings, out int insertPosition))
                    continue;

                sink.SetAudioEmbeddings(embeddings, insertPosition);
                queued = true;
            }

            return queued;
        }

        private static int ClampReusablePrefix(int prefixTokenCount, List<PreparedEmbeddingSpan> spans)
        {
            if (prefixTokenCount <= 0 || spans.Count == 0)
                return prefixTokenCount;

            int clamped = prefixTokenCount;
            foreach (var span in spans)
            {
                if (clamped > span.InsertPosition && clamped < span.EndPosition)
                    clamped = Math.Min(clamped, span.InsertPosition);
            }

            return clamped;
        }

        private static int ClampTrimStart(int trimStartTokenCount, List<PreparedEmbeddingSpan> spans)
        {
            if (trimStartTokenCount <= 0 || spans.Count == 0)
                return trimStartTokenCount;

            int clamped = trimStartTokenCount;
            foreach (var span in spans)
            {
                if (clamped > span.PromptTokenStart && clamped < span.PromptTokenEndExclusive)
                    clamped = Math.Max(clamped, span.PromptTokenEndExclusive);
            }

            return clamped;
        }

        private static void TrimPreparedPrompt(List<PreparedEmbeddingSpan> spans, int trimStartTokenCount)
        {
            if (trimStartTokenCount <= 0 || spans.Count == 0)
                return;

            for (int i = spans.Count - 1; i >= 0; i--)
            {
                PreparedEmbeddingSpan span = spans[i];
                if (span.PromptTokenEndExclusive <= trimStartTokenCount)
                {
                    spans.RemoveAt(i);
                    continue;
                }

                span.InsertPosition -= trimStartTokenCount;
                span.PromptTokenStart -= trimStartTokenCount;
                span.PromptTokenEndExclusive -= trimStartTokenCount;
            }
        }

        private void ClearAllPreparedPromptState()
        {
            lock (_bucketLock)
            {
                foreach (var bucket in _visionByRequest.Values) bucket.Clear();
                foreach (var bucket in _audioByRequest.Values) bucket.Clear();
            }
        }

        private static void GetMediaVersion(string fullPath, out long fileSize, out long lastWriteUtcTicks)
        {
            if (File.Exists(fullPath))
            {
                var fileInfo = new FileInfo(fullPath);
                fileSize = fileInfo.Length;
                lastWriteUtcTicks = fileInfo.LastWriteTimeUtc.Ticks;
                return;
            }

            fileSize = -1;
            lastWriteUtcTicks = 0;
        }

        private static Tensor CloneTensor(Tensor source)
        {
            var clone = new Tensor(source.Allocator, source.ElementType, source.Sizes);
            Ops.Copy(clone, source);
            return clone;
        }

        private static bool TryCloneOverlappingEmbeddingRows(
            PreparedEmbeddingSpan span,
            int promptStartToken,
            int promptEndToken,
            out Tensor embeddings,
            out int insertPosition)
        {
            embeddings = null;
            insertPosition = 0;

            int overlapStart = Math.Max(promptStartToken, span.InsertPosition);
            int overlapEnd = Math.Min(promptEndToken, span.EndPosition);
            if (overlapStart >= overlapEnd)
                return false;

            int sourceStart = overlapStart - span.InsertPosition;
            int rowCount = overlapEnd - overlapStart;
            insertPosition = overlapStart - promptStartToken;
            embeddings = CloneTensorRows(span.CacheEntry.Embeddings, sourceStart, rowCount);
            return true;
        }

        private static Tensor CloneTensorRows(Tensor source, int startRow, int rowCount)
        {
            if (startRow == 0 && rowCount == source.Sizes[0])
                return CloneTensor(source);

            using var rows = source.Narrow(0, startRow, rowCount);
            var clone = new Tensor(source.Allocator, source.ElementType, rows.Sizes);
            Ops.Copy(clone, rows);
            return clone;
        }

        private static bool HasImagePaths(List<ChatMessage> history)
        {
            if (history == null)
                return false;
            foreach (var message in history)
                if (message?.ImagePaths is { Count: > 0 })
                    return true;
            return false;
        }

        public void Dispose()
        {
            ClearAllPreparedPromptState();

            _embeddingCacheBytes = 0;
            foreach (var cached in _visionCache.Values)
                cached.Dispose();
            _visionCache.Clear();

            foreach (var cached in _videoFrameCache.Values)
                cached.Dispose();
            _videoFrameCache.Clear();

            foreach (var cached in _audioCache.Values)
                cached.Dispose();
            _audioCache.Clear();
        }
    }
}
