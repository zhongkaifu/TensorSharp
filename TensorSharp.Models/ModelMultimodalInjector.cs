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
    internal sealed partial class ModelMultimodalInjector : IMultimodalInjector, IDisposable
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
        // interleaved MRoPE-using models (Qwen3.5). Populated by Process*History
        // when an image is in the prompt, then sliced and pushed to the model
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

        private sealed class CachedEmbedding : IDisposable
        {
            public CachedEmbedding(
                string fullPath,
                long fileSize,
                long lastWriteUtcTicks,
                Tensor embeddings,
                int tokenCount,
                int extra0 = 0,
                int extra1 = 0)
                : this(fullPath, fileSize, lastWriteUtcTicks, embeddings, tokenCount, extra0, extra1, 0, 0)
            {
            }

            public CachedEmbedding(
                string fullPath,
                long fileSize,
                long lastWriteUtcTicks,
                Tensor embeddings,
                int tokenCount,
                int extra0,
                int extra1,
                long secondFileSize,
                long secondLastWriteUtcTicks)
            {
                FullPath = fullPath;
                FileSize = fileSize;
                LastWriteUtcTicks = lastWriteUtcTicks;
                Embeddings = embeddings;
                TokenCount = tokenCount;
                Extra0 = extra0;
                Extra1 = extra1;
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
            public int Extra0 { get; }
            public int Extra1 { get; }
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

            (_model as IVisionCapableModel)?.LoadVisionEncoder(mmProjPath);

            // A HuggingFace `.safetensors` vision shard is a vision tower and nothing
            // else: only an mmproj GGUF ever carries an audio tower beside the image
            // one. Handing the shard to the audio loader made it open the file as a
            // GGUF, which threw on the magic bytes and failed the whole projector load
            // for a family that merely also KNOWS how to read audio (Gemma 4).
            if (!IsSafetensorsProjector(mmProjPath))
            {
                (_model as IAudioEncoderLoader)?.LoadAudioEncoder(mmProjPath);
                // A speaking LLM's speech decoder lives in its mmproj too (LFM3-Omni's a.gen.*).
                (_model as TensorSharp.Models.Audio.ISpeechOutputLoader)?.LoadSpeechOutput(mmProjPath);
            }
        }

        /// <summary>Whether a projector path is a HuggingFace safetensors shard rather
        /// than an mmproj GGUF; see <c>Gemma4VisionEncoder.IsSafetensorsProjector</c>,
        /// which dispatches on the same extension and then validates the header.</summary>
        private static bool IsSafetensorsProjector(string path)
            => !string.IsNullOrEmpty(path)
               && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);

        public List<int> ProcessPromptTokens(List<ChatMessage> history, List<int> inputTokens, string requestId = null)
        {
            // An encode is a use of the model the engine does not see: registered so an
            // unload waits for it (or stops it at its next yield) instead of freeing the
            // encoder's weights under it. See ModelBase.BeginRetirement.
            if (!_model.TryEnterUse())
                throw new ModelUnloadedException();
            try
            {
                return ProcessPromptTokensCore(history, inputTokens, requestId);
            }
            finally
            {
                _model.ExitUse();
            }
        }

        private List<int> ProcessPromptTokensCore(List<ChatMessage> history, List<int> inputTokens, string requestId)
        {
            string key = NormalizeRequestId(requestId);
            var previous = _preparation.Value;
            var current = new PreparationContext(key,
                GetOrCreateBucket(_visionByRequest, key), GetOrCreateBucket(_audioByRequest, key));
            _preparation.Value = current;
            try
            {
                current.Vision.Clear();
                current.Audio.Clear();
                if (history == null || history.Count == 0 || inputTokens == null || inputTokens.Count == 0)
                    return inputTokens;
                if (_model is IMultimodalPromptExpander expander)
                    return expander.ExpandMultimodalPrompt(this, history, inputTokens);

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

        /// <summary>Slice the request's MRoPE position table for the prompt range
        /// [promptStartToken, promptStartToken + tokenCount). Returns null if the
        /// request has no MRoPE positions (text-only request).</summary>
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
            if (promptStartToken >= total) return null;
            int end = Math.Min(promptStartToken + tokenCount, total);
            int len = end - promptStartToken;
            if (len <= 0) return null;
            int[] slice = new int[len * 3];
            Buffer.BlockCopy(full, promptStartToken * 3 * sizeof(int), slice, 0, len * 3 * sizeof(int));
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
            int rows = full.Length / 3;
            if (rows <= 0)
                return false;
            delta = Qwen35RopePositions.DeltaAfterRows(full, rows, rows);
            return true;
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

        /// <summary>Gemma 4's image, video and audio spans for a model holding these towers.</summary>
        internal List<int> ProcessGemma4History(Gemma4VisionEncoder visionEncoder, Gemma4AudioEncoder audioEncoder,
            List<ChatMessage> history, List<int> inputTokens)
            => ProcessGemma4MediaHistory(visionEncoder, audioEncoder, history, inputTokens);

        /// <summary>
        /// The image half of <see cref="ProcessGemma4History"/> for a Gemma-4-family
        /// model that carries the same gemma4v tower and the same media vocabulary but
        /// no audio tower at all — DiffusionGemma, whose checkpoint has no
        /// <c>audio_config</c> and no audio weights upstream (the <c>&lt;|audio&gt;</c>
        /// ids it inherits have nothing behind them, and
        /// <see cref="Architecture.AudioInputSupport"/> refuses audio for it rather
        /// than letting a clip be silently dropped).
        ///
        /// <para>Deliberately the SAME expander, not a fork: the token layout
        /// (<c>&lt;|image&gt;</c> expanded to [BOI] + N soft rows + [EOI]), the
        /// <see cref="Gemma4ImageProcessor"/> preprocessing and the per-image soft-token
        /// count — which is the encoder's own output row count, never a constant — are
        /// identical. Only the audio branch differs, and it differs by being absent.</para>
        /// </summary>
        internal List<int> ProcessGemma4VisionHistory(
            Gemma4VisionEncoder visionEncoder, List<ChatMessage> history, List<int> inputTokens)
            => ProcessGemma4MediaHistory(visionEncoder, audioEncoder: null, history, inputTokens);

        private List<int> ProcessGemma4MediaHistory(
            Gemma4VisionEncoder visionEncoder,
            Gemma4AudioEncoder audioEncoder,
            List<ChatMessage> history,
            List<int> inputTokens)
        {
            int imageStartId = _model.Tokenizer.LookupToken("<|image>");
            int imageEndId = _model.Tokenizer.LookupToken("<image|>");
            if (imageStartId < 0) imageStartId = 255999;
            if (imageEndId < 0) imageEndId = 256000;

            int audioStartId = _model.Tokenizer.LookupToken("<|audio>");
            int audioEndId = _model.Tokenizer.LookupToken("<audio|>");

            // The gemma4uv unified embedder declares its own image_mean / image_std
            // (mean=0, std=1 -> [0,1]); the gemma4v SigLIP path keeps the
            // [-1,1] normalization.
            // gemma4v sizes exactly as the reference processor does (scale to the soft-token
            // budget, floor to a multiple of patch*pooling, bicubic stretch-to-fill) -- verified
            // against a numpy transcription of it. gemma4uv keeps the no-upscale + letterbox
            // sizing it was measured on; see the referenceSizing docs for why they differ.
            var imageProcessor = visionEncoder != null
                ? (visionEncoder.IsUnified
                    ? new Gemma4ImageProcessor(imageMean: visionEncoder.ImageMean,
                        imageStd: visionEncoder.ImageStd)
                    : new Gemma4ImageProcessor(referenceSizing: true))
                : null;
            var videoProcessor = visionEncoder != null
                ? new Gemma4ImageProcessor(minTokens: Gemma4ImageProcessor.VideoSoftTokens,
                    maxTokens: Gemma4ImageProcessor.VideoSoftTokens,
                    imageMean: visionEncoder.IsUnified ? visionEncoder.ImageMean : null,
                    imageStd: visionEncoder.IsUnified ? visionEncoder.ImageStd : null)
                : null;
            int searchFrom = 0;

            foreach (var message in history)
            {
                if (message.ImagePaths != null && visionEncoder != null)
                {
                    for (int imageIndex = 0; imageIndex < message.ImagePaths.Count; ++imageIndex)
                    {
                        string imagePath = message.ImagePaths[imageIndex];
                        bool videoFrame = message.IsVideo && (message.ImageTimestamps?.Count != message.ImagePaths.Count
                            || message.ImageTimestamps[imageIndex].HasValue);
                        CachedEmbedding cached = GetOrCreateGemma4VisionEmbedding(visionEncoder,
                            videoFrame ? videoProcessor : imageProcessor, imagePath, videoFrame);
                        int tokenPosition = FindTokenPosition(inputTokens, imageStartId, searchFrom);

                        if (tokenPosition >= 0)
                        {
                            inputTokens = ExpandSingleTokenPlaceholder(inputTokens, tokenPosition, imageStartId, cached.TokenCount, imageEndId);
                            _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(
                                cached,
                                tokenPosition + 1,
                                tokenPosition,
                                tokenPosition + cached.TokenCount + 2));
                            searchFrom = tokenPosition + cached.TokenCount + 2;
                        }
                    }
                }

                if (message.AudioPaths != null && audioEncoder != null && audioStartId >= 0 && audioEndId >= 0)
                {
                    foreach (var audioPath in message.AudioPaths)
                    {
                        CachedEmbedding cached = GetOrCreateGemma4AudioEmbedding(audioEncoder, audioPath);
                        int tokenPosition = FindTokenPosition(inputTokens, audioStartId, searchFrom);

                        if (tokenPosition >= 0)
                        {
                            inputTokens = ExpandSingleTokenPlaceholder(inputTokens, tokenPosition, audioStartId, cached.TokenCount, audioEndId);
                            _preparedAudioEmbeddings.Add(new PreparedEmbeddingSpan(
                                cached,
                                tokenPosition + 1,
                                tokenPosition,
                                tokenPosition + cached.TokenCount + 2));
                            searchFrom = tokenPosition + cached.TokenCount + 2;
                        }
                    }
                }
            }

            return inputTokens;
        }

        /// <summary>
        /// Muse-Glimmer renders an image part as a single &lt;|patch|&gt; token. Each one is
        /// expanded in place to [&lt;|image_start|&gt;, N filler rows, &lt;|image_end|&gt;] where N is
        /// the encoder's merged-patch count for that image; the filler rows are overwritten
        /// by the projected vision embeddings before the layer loop. This mirrors llama.cpp's
        /// mtmd chunking for PROJECTOR_TYPE_MUSE_GLIMMER (img_beg "&lt;|image_start|&gt;",
        /// img_end "&lt;|image_end|&gt;"). Muse Spark publishes the same vision tower and
        /// image-token contract, so image caching and placeholder expansion are shared by
        /// both models (<see cref="IMuseGlimmerVisionTower"/>).
        /// </summary>
        internal List<int> ProcessMuseGlimmerHistory(IMuseGlimmerVisionTower encoder, List<ChatMessage> history, List<int> inputTokens)
        {
            if (encoder == null)
                return inputTokens;

            int patchId = _model.Tokenizer.LookupToken("<|patch|>");
            int imageStartId = _model.Tokenizer.LookupToken("<|image_start|>");
            int imageEndId = _model.Tokenizer.LookupToken("<|image_end|>");
            if (patchId < 0 || imageStartId < 0 || imageEndId < 0)
                return inputTokens;

            int searchFrom = 0;

            foreach (var message in history)
            {
                if (message.ImagePaths == null)
                    continue;

                foreach (var imagePath in message.ImagePaths)
                {
                    CachedEmbedding cached = GetOrCreateMuseGlimmerVisionEmbedding(encoder, imagePath);
                    int tokenPosition = FindTokenPosition(inputTokens, patchId, searchFrom);
                    if (tokenPosition < 0)
                        continue;

                    inputTokens = ExpandSingleTokenPlaceholder(
                        inputTokens, tokenPosition, imageStartId, cached.TokenCount, imageEndId);
                    _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(
                        cached,
                        tokenPosition + 1,
                        tokenPosition,
                        tokenPosition + cached.TokenCount + 2));
                    searchFrom = tokenPosition + cached.TokenCount + 2;
                }
            }

            return inputTokens;
        }

        /// <summary>An image's rows: decoded and stretched off the model's GPU lock (host work), encoded under it with the
        /// lock yielded between the tower's parts.</summary>
        private CachedEmbedding GetOrCreateMuseGlimmerVisionEmbedding(IMuseGlimmerVisionTower encoder, string imagePath)
        {
            return GetOrCreateCachedEmbedding(_visionCache, imagePath, fullPath =>
            {
                MuseGlimmerImageProcessor processor = encoder.ImageProcessor;
                var (pixels, imageWidth, imageHeight) = _model.RunOutsideGpuComputeLock(() => processor.ProcessImage(fullPath));
                Tensor embeddings = encoder.Encode(pixels, imageWidth, imageHeight, _model.YieldGpuComputeLock);
                return CreateCachedEmbedding(fullPath, embeddings);
            });
        }

        /// <summary>
        /// Inkling 2's template renders an image as its own message block,
        /// <c>&lt;|message_user|&gt;&lt;|content_image|&gt;&lt;|unused_200054|&gt;&lt;|end_message|&gt;</c>. Each image token
        /// is widened in place to the image's N filler rows, which the tower's rows overwrite before the first layer: the
        /// block then holds <c>&lt;|content_image|&gt;</c>, the rows and <c>&lt;|end_message|&gt;</c>, llama.cpp's mtmd layout
        /// for PROJECTOR_TYPE_INKLING2V (img_beg <c>&lt;|content_image|&gt;</c>, no img_end). The images are taken in the
        /// order the template renders them, message by message.
        /// </summary>
        internal List<int> ProcessInkling2History(Inkling2VisionTower tower, List<ChatMessage> history, List<int> inputTokens)
        {
            if (tower == null || history == null)
                return inputTokens;

            int imageId = _model.Tokenizer.LookupToken(ChatTemplate.Inkling2ImageToken);
            if (imageId < 0)
                return inputTokens;

            int searchFrom = 0;
            foreach (var message in history)
            {
                if (message?.ImagePaths == null)
                    continue;

                foreach (var imagePath in message.ImagePaths)
                {
                    CachedEmbedding cached = GetOrCreateInkling2VisionEmbedding(tower, imagePath);
                    int tokenPosition = FindTokenPosition(inputTokens, imageId, searchFrom);
                    if (tokenPosition < 0)
                        continue;

                    int count = cached.TokenCount;
                    var expanded = new List<int>(inputTokens.Count + count - 1);
                    for (int i = 0; i < tokenPosition; i++)
                        expanded.Add(inputTokens[i]);
                    for (int i = 0; i < count; i++)
                        expanded.Add(0);
                    for (int i = tokenPosition + 1; i < inputTokens.Count; i++)
                        expanded.Add(inputTokens[i]);
                    inputTokens = expanded;
                    _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(
                        cached,
                        tokenPosition,
                        tokenPosition,
                        tokenPosition + count));
                    searchFrom = tokenPosition + count;
                }
            }

            return inputTokens;
        }

        /// <summary>An image's rows: decoded and padded off the model's GPU lock (host work), encoded under it with the lock
        /// yielded between the tower's parts.</summary>
        private CachedEmbedding GetOrCreateInkling2VisionEmbedding(Inkling2VisionTower tower, string imagePath)
        {
            return GetOrCreateCachedEmbedding(_visionCache, imagePath, fullPath =>
            {
                Inkling2ImageProcessor processor = tower.ImageProcessor;
                var (pixels, imageWidth, imageHeight) = _model.RunOutsideGpuComputeLock(() => processor.ProcessImage(fullPath));
                Tensor embeddings = tower.Encode(pixels, imageWidth, imageHeight, _model.YieldGpuComputeLock);
                return CreateCachedEmbedding(fullPath, embeddings);
            });
        }

        /// <summary>
        /// Shared Qwen-VL-family prompt processing: Qwen3.5-VL and Qwen3.8-Flash-Next
        /// use the same qwen3vl_merger tower, image-pad expansion and (T,H,W) IMRoPE
        /// position assignment.
        ///
        /// <para>A still image is one <c>&lt;|image_pad|&gt;</c> span. A sampled video
        /// (frames with source times, see <see cref="QwenVideoFrames"/>) is one
        /// <c>&lt;|video_pad|&gt;</c> span per temporal pair of frames: the pair is
        /// merged by the tower's two temporal conv slices, and its span is positioned
        /// like an image at the running position of that pair, so consecutive pairs
        /// carry increasing temporal coordinates and the timestamp text between them
        /// advances the stream. That is the Qwen3-VL <c>get_rope_index</c> rule, which
        /// splits a video grid into per-pair (t = 1) entries.</para>
        /// </summary>
        internal List<int> ProcessQwenVLHistory(Qwen35VisionEncoder encoder, List<ChatMessage> history, List<int> inputTokens)
        {
            var layouts = new List<(ChatMessage Message, List<QwenVideoFrames.Item> Items)>();
            bool anyVideo = false;
            if (history != null)
            {
                foreach (var message in history)
                {
                    if (message?.ImagePaths == null || message.ImagePaths.Count == 0)
                        continue;
                    var items = QwenVideoFrames.Layout(message);
                    if (items.Count == 0)
                        continue;
                    layouts.Add((message, items));
                    foreach (var item in items)
                        anyVideo |= item.IsVideo;
                }
            }
            if (layouts.Count == 0)
                return inputTokens;

            // Returning the unexpanded <|image_pad|> token here makes the language
            // model answer anyway, but it is answering about pixels it never received.
            // Keep this invariant next to Qwen's expansion as a final line of defence
            // even though the shared chat pipeline rejects the request first.
            if (encoder == null)
            {
                throw new InvalidOperationException(
                    "Qwen image input requires a loaded vision projector; no vision encoder is active.");
            }

            int imagePadId = _model.Tokenizer.LookupToken(QwenVideoFrames.ImagePad);
            if (imagePadId < 0)
            {
                throw new InvalidOperationException(
                    "Qwen image input could not be expanded because the tokenizer has no <|image_pad|> token.");
            }
            int videoPadId = anyVideo ? _model.Tokenizer.LookupToken(QwenVideoFrames.VideoPad) : -1;
            if (anyVideo && videoPadId < 0)
            {
                throw new InvalidOperationException(
                    "Qwen video input could not be expanded because the tokenizer has no <|video_pad|> token.");
            }
            if (anyVideo && encoder.TemporalPatchSize != QwenVideoFrames.TemporalPatchSize)
            {
                throw new NotSupportedException(
                    $"Qwen video input merges frames in pairs, but this vision projector's temporal patch size is " +
                    $"{encoder.TemporalPatchSize} (no v.patch_embd.weight.1 slice); it cannot encode a video.");
            }

            var processor = new Qwen35ImageProcessor(encoder.PatchSize, encoder.SpatialMergeSize);
            var cachedEmbeddings = new List<CachedEmbedding>();
            var spans = new List<QwenVLVisionSpan>();
            foreach (var (message, items) in layouts)
            {
                foreach (var item in items)
                {
                    if (!item.IsVideo)
                    {
                        var cached = GetOrCreateQwenVLVisionEmbedding(encoder, processor, message.ImagePaths[item.ImageIndex]);
                        cachedEmbeddings.Add(cached);
                        spans.Add(new QwenVLVisionSpan(imagePadId, cached.TokenCount, cached.Extra0, cached.Extra1));
                        continue;
                    }

                    // One clip is resized as a whole: the Qwen3-VL video processor fits
                    // the padded frame count against a total-pixel budget, and every
                    // pair of the clip shares that size (its frames come from one file).
                    var groups = item.Groups!;
                    string firstFrame = message.ImagePaths[groups[0].First];
                    var (width, height) = Qwen35ImageProcessor.ReadImageDimensions(firstFrame);
                    var (resizedH, resizedW) = processor.SmartResizeVideo(
                        groups.Count * QwenVideoFrames.TemporalPatchSize, height, width);
                    foreach (var cached in GetOrCreateQwenVLVideoEmbeddings(encoder, processor, message, groups, resizedH, resizedW))
                    {
                        cachedEmbeddings.Add(cached);
                        spans.Add(new QwenVLVisionSpan(videoPadId, cached.TokenCount, cached.Extra0, cached.Extra1));
                    }
                }
            }

            var padIds = new HashSet<int> { imagePadId };
            if (videoPadId >= 0) padIds.Add(videoPadId);
            var (expanded, thw, starts) = LayoutQwenVLPrompt(inputTokens, spans, padIds);
            for (int i = 0; i < spans.Count; i++)
            {
                if (starts[i] < 0)
                    continue;
                _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(
                    cachedEmbeddings[i], starts[i], starts[i], starts[i] + spans[i].TokenCount));
            }

            // Stash on the injector so QueuePromptEmbeddingsForSlice can push
            // the right slice into the model just before each Forward call.
            string key = NormalizeRequestId(_currentRequestId);
            lock (_bucketLock)
            {
                _mropePositionsByRequest[key] = thw;
            }

            return expanded;
        }

        /// <summary>One vision span of a Qwen-VL prompt, in prompt order: which pad token
        /// it expands, how many merged tokens it holds and its merged (H, W) grid.</summary>
        internal readonly record struct QwenVLVisionSpan(int PadTokenId, int TokenCount, int MergedHeight, int MergedWidth);

        /// <summary>
        /// Expand each vision placeholder of a Qwen-VL prompt to its span's token count
        /// and build the per-token (T,H,W) M-RoPE position table for the expanded
        /// prompt. vLLM / HF Qwen3-VL (<c>get_rope_index</c>) assign positions like this:
        /// <list type="bullet">
        /// <item>text tokens get (k, k, k) where k is the running scalar position;</item>
        /// <item>a vision span whose merged grid is H x W gets, at grid cell (h, w),
        /// (base, base + h, base + w) where base is the running position at its start;
        /// after the span the running position resumes at base + max(H, W), so the
        /// following text never aliases a span position. A still image is one such
        /// span; each temporal pair of a video is one, so consecutive pairs, separated
        /// by their timestamp text, get increasing temporal ids.</item>
        /// </list>
        /// Returns the expanded tokens, the flat [3 * count] position table and each
        /// span's start index in the expanded prompt (-1 for a span the prompt never
        /// rendered a placeholder for). A placeholder of the wrong kind for the next
        /// span throws: an image where the attachments say video, or the reverse, means
        /// the prompt and the attachment list disagree and injecting would put pixels
        /// under the wrong tokens.
        /// </summary>
        internal static (List<int> Tokens, int[] Positions, int[] SpanStarts) LayoutQwenVLPrompt(
            List<int> inputTokens, IReadOnlyList<QwenVLVisionSpan> spans, IReadOnlySet<int> padTokenIds)
        {
            ArgumentNullException.ThrowIfNull(inputTokens);
            ArgumentNullException.ThrowIfNull(spans);
            ArgumentNullException.ThrowIfNull(padTokenIds);

            var expanded = new List<int>(inputTokens.Count + 1024);
            var positions = new List<int>(3 * (inputTokens.Count + 1024));
            var starts = new int[spans.Count];
            Array.Fill(starts, -1);
            int spanIdx = 0;
            int textPos = 0;

            foreach (int token in inputTokens)
            {
                if (padTokenIds.Contains(token) && spanIdx < spans.Count)
                {
                    var span = spans[spanIdx];
                    if (span.PadTokenId != token)
                    {
                        throw new InvalidOperationException(
                            $"Qwen-VL prompt placeholder {spanIdx} is token {token} but attachment {spanIdx} expands " +
                            $"token {span.PadTokenId}: the rendered prompt and the message attachments disagree " +
                            "about which spans are images and which are video pairs.");
                    }
                    if (span.TokenCount <= 0)
                        throw new InvalidOperationException($"Qwen-VL vision span {spanIdx} has no tokens.");

                    starts[spanIdx] = expanded.Count;
                    int mergedH = span.MergedHeight;
                    int mergedW = span.MergedWidth;
                    if (mergedH * mergedW != span.TokenCount)
                    {
                        Console.WriteLine($"[qwen-vl-mrope] span {spanIdx} grid {mergedH}x{mergedW}={mergedH * mergedW} " +
                                          $"!= token count {span.TokenCount}; falling back to text-only positions");
                        for (int t = 0; t < span.TokenCount; t++)
                        {
                            expanded.Add(token);
                            positions.Add(textPos); positions.Add(textPos); positions.Add(textPos);
                            textPos++;
                        }
                    }
                    else
                    {
                        int spanBase = textPos;
                        for (int h = 0; h < mergedH; h++)
                        {
                            for (int w = 0; w < mergedW; w++)
                            {
                                expanded.Add(token);
                                positions.Add(spanBase);        // T axis: constant within one span
                                positions.Add(spanBase + h);    // H axis
                                positions.Add(spanBase + w);    // W axis
                            }
                        }
                        // After the span, the running scalar jumps past its max H/W so
                        // subsequent text tokens don't alias span positions.
                        textPos = spanBase + Math.Max(mergedH, mergedW);
                    }
                    spanIdx++;
                    continue;
                }

                // Text, or a placeholder beyond the attachment list (left as it is, the
                // way ExpandImageTokens always has).
                expanded.Add(token);
                positions.Add(textPos); positions.Add(textPos); positions.Add(textPos);
                textPos++;
            }

            if (spanIdx < spans.Count)
            {
                Console.WriteLine($"Warning: the prompt renders {spanIdx} Qwen-VL vision placeholder(s) for " +
                                  $"{spans.Count} attachment span(s); the remaining span(s) are not injected.");
            }

            return (expanded, positions.ToArray(), starts);
        }

        internal List<int> ProcessMistral3History(Mistral3Model model, List<ChatMessage> history, List<int> inputTokens)
        {
            if (model.VisionEncoder == null)
                return inputTokens;

            var imagePaths = GetImagePathsInPromptOrder(history);
            if (imagePaths.Count == 0)
                return inputTokens;

            var processor = new Mistral3ImageProcessor(
                model.VisionEncoder.ImageSize,
                model.VisionEncoder.PatchSize);

            int searchFrom = 0;
            foreach (var imagePath in imagePaths)
            {
                CachedEmbedding cached = GetOrCreateMistral3VisionEmbedding(model, processor, imagePath);
                int numRows = cached.Extra0;
                int numCols = cached.Extra1;

                int tokenPosition = FindTokenPosition(inputTokens, Mistral3ImageProcessor.ImgTokenId, searchFrom);
                if (tokenPosition < 0)
                    continue;

                var expanded = new List<int>(inputTokens.Count + numRows * numCols + numRows);
                for (int i = 0; i < tokenPosition; i++)
                    expanded.Add(inputTokens[i]);

                for (int row = 0; row < numRows; row++)
                {
                    for (int col = 0; col < numCols; col++)
                        expanded.Add(Mistral3ImageProcessor.ImgTokenId);

                    expanded.Add(row == numRows - 1
                        ? Mistral3ImageProcessor.ImgEndTokenId
                        : Mistral3ImageProcessor.ImgBreakTokenId);
                }

                for (int i = tokenPosition + 1; i < inputTokens.Count; i++)
                    expanded.Add(inputTokens[i]);

                _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(
                    cached,
                    tokenPosition,
                    tokenPosition,
                    tokenPosition + numRows * numCols + numRows));

                inputTokens = expanded;
                searchFrom = tokenPosition + numRows * numCols + numRows;
            }

            return inputTokens;
        }

        internal List<int> ProcessNemotronHistory(NemotronRuntimeModel model, List<ChatMessage> history, List<int> inputTokens)
        {
            if (!history.Exists(message => message.ImagePaths?.Count > 0 || message.AudioPaths?.Count > 0))
                return inputTokens;
            // Audio without a loaded tower is a refusal, not a warning: a request
            // that carried on would hand the model an unfilled <so_embedding>
            // placeholder - a silent downgrade the request-level gates (OpenAI /
            // Responses parsers, Web UI, CLI) already refuse through
            // AudioInputSupport; this is the last line for callers that bypass them.
            if (model.AudioEncoder == null && history.Exists(message => message?.AudioPaths is { Count: > 0 }))
                throw new NotSupportedException(NemotronRuntimeModel.AudioInputUnsupportedMessage);
            int imageTokenId = _model.Tokenizer.LookupToken("<image>");
            int imageStartId = _model.Tokenizer.LookupToken("<img>");
            int imageEndId = _model.Tokenizer.LookupToken("</img>");
            if (imageTokenId < 0) imageTokenId = 18;
            if (imageStartId < 0) imageStartId = 19;
            if (imageEndId < 0) imageEndId = 20;
            int audioTokenId = _model.Tokenizer.LookupToken("<so_embedding>");
            int audioStartId = _model.Tokenizer.LookupToken("<so_start>");
            int audioEndId = _model.Tokenizer.LookupToken("<so_end>");
            var placements = PlanNemotronMedia(history, inputTokens, imageTokenId, audioTokenId);
            int added = 0;
            foreach (var placement in placements)
            {
                if (placement.Audio && (audioStartId < 0 || audioEndId < 0))
                    throw new NotSupportedException("Nemotron audio requires the <so_start> and <so_end> sentinel tokens, which this tokenizer does not define.");
                if (!placement.Audio && model.VisionEncoder == null)
                    throw new NotSupportedException("Nemotron image input requires a vision projector.");
                CachedEmbedding cached = placement.Audio
                    ? GetOrCreateCachedEmbedding(_audioCache, placement.Path, fullPath =>
                    {
                        float[] samples = NemotronAudioPreprocessor.DecodeAudioFile(fullPath);
                        var (mel, frames, validFrames) = NemotronAudioPreprocessor.ComputeParakeetMelSpectrogram(samples);
                        return CreateCachedEmbedding(fullPath, model.AudioEncoder.Encode(mel, frames, validFrames));
                    })
                    : GetOrCreateNemotronVisionEmbedding(model, placement.Path);
                int position = checked(placement.Position + added);
                inputTokens = ExpandSingleTokenPlaceholder(inputTokens, position,
                    placement.Audio ? audioStartId : imageStartId, cached.TokenCount,
                    placement.Audio ? audioEndId : imageEndId);
                if (placement.Audio)
                    for (int i = 0; i < cached.TokenCount; i++) inputTokens[position + 1 + i] = audioTokenId;
                var span = new PreparedEmbeddingSpan(cached, position + 1, position, position + cached.TokenCount + 2);
                (placement.Audio ? _preparedAudioEmbeddings : _preparedVisionEmbeddings).Add(span);
                added = checked(added + cached.TokenCount + 1);
            }
            return inputTokens;
        }

        // Plan against the original tokens before expanding either modality. A
        // manually placed audio marker may precede an image in the same turn.
        // Independent cursors retain per-modality attachment order; sorting the
        // positions makes every recorded insertion offset valid after expansion.
        internal static IReadOnlyList<(int Position, bool Audio, string Path)> PlanNemotronMedia(
            List<ChatMessage> history, List<int> tokens, int imageTokenId, int audioTokenId)
        {
            var result = new List<(int Position, bool Audio, string Path)>();
            int imageFrom = 0, audioFrom = 0;
            foreach (var message in history)
            {
                foreach (bool audio in new[] { false, true })
                {
                    var paths = audio ? message.AudioPaths : message.ImagePaths;
                    if (paths == null) continue;
                    foreach (string path in paths)
                    {
                        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("Nemotron media paths must not be empty.");
                        int marker = audio ? audioTokenId : imageTokenId;
                        int position = marker < 0 ? -1 : FindTokenPosition(tokens, marker, audio ? audioFrom : imageFrom);
                        if (position < 0) throw new InvalidOperationException("Nemotron media attachment has no matching prompt placeholder.");
                        result.Add((position, audio, path));
                        if (audio) audioFrom = position + 1; else imageFrom = position + 1;
                    }
                }
            }
            result.Sort((a, b) => a.Position.CompareTo(b.Position));
            return result;
        }

        private CachedEmbedding GetOrCreateNemotronVisionEmbedding(NemotronRuntimeModel model, string imagePath)
        {
            return GetOrCreateCachedEmbedding(_visionCache, imagePath, fullPath =>
            {
                var processor = model.ImageProcessor;
                var tiles = processor.ProcessImage(fullPath);
                if (tiles.Count == 0)
                    throw new InvalidOperationException($"Image '{fullPath}' produced zero vision tiles.");

                // Encode each tile and concatenate into a single [totalTokens, hidden] tensor
                // so a single PreparedEmbeddingSpan covers the whole image.
                var tileEmbeddings = new Tensor[tiles.Count];
                int totalTokens = 0;
                int hidden = 0;
                try
                {
                    for (int i = 0; i < tiles.Count; i++)
                    {
                        var tile = tiles[i];
                        tileEmbeddings[i] = model.VisionEncoder.Encode(tile.Pixels, tile.Width, tile.Height);
                        totalTokens += (int)tileEmbeddings[i].Sizes[0];
                        if (i == 0)
                            hidden = (int)tileEmbeddings[i].Sizes[1];
                    }

                    var concatenated = new Tensor(tileEmbeddings[0].Allocator, DType.Float32, totalTokens, hidden);
                    int offset = 0;
                    for (int i = 0; i < tileEmbeddings.Length; i++)
                    {
                        int rows = (int)tileEmbeddings[i].Sizes[0];
                        using var slice = concatenated.Narrow(0, offset, rows);
                        Ops.Copy(slice, tileEmbeddings[i]);
                        offset += rows;
                    }

                    return CreateCachedEmbedding(fullPath, concatenated);
                }
                finally
                {
                    foreach (var t in tileEmbeddings) t?.Dispose();
                }
            });
        }

        private CachedEmbedding GetOrCreateGemma4VisionEmbedding(
            Gemma4VisionEncoder encoder,
            Gemma4ImageProcessor processor,
            string imagePath, bool videoFrame)
        {
            return GetOrCreateCachedEmbedding(videoFrame ? _videoFrameCache : _visionCache, imagePath, fullPath =>
            {
                var (pixels, imageWidth, imageHeight) = processor.ProcessImage(fullPath);
                Tensor embeddings = encoder.Encode(pixels, imageWidth, imageHeight);
                return CreateCachedEmbedding(fullPath, embeddings);
            });
        }

        private CachedEmbedding GetOrCreateGemma4AudioEmbedding(Gemma4AudioEncoder audioEncoder, string audioPath)
        {
            return GetOrCreateCachedEmbedding(_audioCache, audioPath, fullPath =>
            {
                float[] samples = Gemma4AudioPreprocessor.DecodeAudioFile(fullPath);

                // Gemma 4 "unified" models (projector_type "gemma4ua", e.g.
                // gemma-4-12b) are encoder-free: the raw waveform is chunked into
                // 640-sample frames and projected directly, with no mel
                // spectrogram or conformer encoder.
                if (audioEncoder.IsEncoderFree)
                {
                    Tensor rawEmbeddings = audioEncoder.EncodeRawWaveform(samples);
                    return CreateCachedEmbedding(fullPath, rawEmbeddings);
                }

                if (samples.Length % 128 != 0)
                {
                    int padded = samples.Length + (128 - samples.Length % 128);
                    Array.Resize(ref samples, padded);
                }

                var (melData, numFrames) = Gemma4AudioPreprocessor.ComputeMelSpectrogram(samples);
                if (melData == null || numFrames == 0)
                    throw new InvalidOperationException($"Audio file '{fullPath}' did not produce a valid mel spectrogram.");

                Tensor embeddings = audioEncoder.Encode(melData, numFrames);
                return CreateCachedEmbedding(fullPath, embeddings);
            });
        }

        private CachedEmbedding GetOrCreateQwenVLVisionEmbedding(
            Qwen35VisionEncoder encoder,
            Qwen35ImageProcessor processor,
            string imagePath)
        {
            return GetOrCreateCachedEmbedding(_visionCache, imagePath, fullPath =>
            {
                var (pixels, resizedHeight, resizedWidth) = processor.ProcessImage(fullPath);
                Tensor embeddings = encoder.Encode(pixels, resizedHeight, resizedWidth);
                int mergedH = resizedHeight / processor.PatchSize / processor.MergeSize;
                int mergedW = resizedWidth / processor.PatchSize / processor.MergeSize;
                return CreateCachedEmbedding(fullPath, embeddings, mergedH, mergedW);
            });
        }

        /// <summary>
        /// The embeddings of a clip's temporal pairs of video frames, in pair order. Each is
        /// cached under both frame paths and the clip's resized size (the size depends on the
        /// whole clip, so the same two frames in a longer clip are a different entry). Both
        /// frames are resized to the clip size; a pair that repeats the clip's last frame
        /// encodes that frame twice, as the Qwen-VL processor pads an odd clip. The pairs
        /// not cached yet are decoded in parallel and encoded together
        /// (<see cref="Qwen35VisionEncoder.EncodeVideoPairs"/>), which stacks several per
        /// tower graph where the backend can.
        /// </summary>
        private List<CachedEmbedding> GetOrCreateQwenVLVideoEmbeddings(
            Qwen35VisionEncoder encoder,
            Qwen35ImageProcessor processor,
            ChatMessage message,
            IReadOnlyList<QwenVideoFrames.Group> groups,
            int resizedHeight,
            int resizedWidth)
        {
            var result = new CachedEmbedding[groups.Count];
            var misses = new List<(int Index, string Key, string First, string Second,
                long FirstSize, long FirstTicks, long SecondSize, long SecondTicks)>();
            for (int i = 0; i < groups.Count; i++)
            {
                string first = NormalizePath(message.ImagePaths[groups[i].First]);
                string second = NormalizePath(message.ImagePaths[groups[i].Second]);
                string firstId = MediaContentId.OfFile(first) ?? "path:" + first;
                string secondId = MediaContentId.OfFile(second) ?? "path:" + second;
                string key = "vid2:" + firstId + ":" + secondId + ":" + resizedHeight + "x" + resizedWidth;
                GetMediaVersion(first, out long firstSize, out long firstTicks);
                GetMediaVersion(second, out long secondSize, out long secondTicks);
                if (_videoFrameCache.TryGetValue(key, out var cached) &&
                    (cached.ContentId != null && !key.Contains("path:", StringComparison.Ordinal)
                        || cached.MatchesPair(firstSize, firstTicks, secondSize, secondTicks)))
                {
                    TouchAndPin(cached);
                    result[i] = cached;
                    continue;
                }
                if (cached != null)
                    RemoveCachedEmbedding(_videoFrameCache, key, cached);
                misses.Add((i, key, first, second, firstSize, firstTicks, secondSize, secondTicks));
            }
            if (misses.Count == 0)
                return new List<CachedEmbedding>(result);

            var paths = new List<string>();
            var slots = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var miss in misses)
                foreach (string path in new[] { miss.First, miss.Second })
                    if (slots.TryAdd(path, paths.Count))
                        paths.Add(path);
            var pixels = new float[paths.Count][];
            System.Threading.Tasks.Parallel.For(0, paths.Count,
                k => pixels[k] = processor.ProcessImage(paths[k], resizedHeight, resizedWidth));

            Tensor[] embeddings = encoder.EncodeVideoPairs(
                misses.ConvertAll(m => pixels[slots[m.First]]), misses.ConvertAll(m => pixels[slots[m.Second]]),
                resizedHeight, resizedWidth);
            int mergedH = resizedHeight / processor.PatchSize / processor.MergeSize;
            int mergedW = resizedWidth / processor.PatchSize / processor.MergeSize;
            for (int m = 0; m < misses.Count; m++)
            {
                var miss = misses[m];
                var fresh = new CachedEmbedding(miss.Key, miss.FirstSize, miss.FirstTicks, embeddings[m],
                    (int)embeddings[m].Sizes[0], mergedH, mergedW, miss.SecondSize, miss.SecondTicks) { ContentId = miss.Key };
                if (!miss.Key.Contains("path:", StringComparison.Ordinal)
                    && TryTakeRacedEntry(_videoFrameCache, miss.Key, fresh, out CachedEmbedding raced))
                {
                    result[miss.Index] = raced;
                    continue;
                }
                AddCachedEmbedding(_videoFrameCache, miss.Key, fresh);
                result[miss.Index] = fresh;
            }
            return new List<CachedEmbedding>(result);
        }

        /// <summary>
        /// GLM-5.3-Flash (glm5next) prompt processing: expand each <c>&lt;|image|&gt;</c>
        /// placeholder to the image's merged-patch token count and record the
        /// embedding spans. The text tower is NoPE, so unlike the Qwen-VL family
        /// no MRoPE position table is built - image tokens occupy ordinary
        /// sequential positions.
        /// </summary>
        internal List<int> ProcessGlmNextHistory(GlmDsaModel model, List<ChatMessage> history, List<int> inputTokens)
        {
            var encoder = model.VisionEncoder;
            if (encoder == null)
                return inputTokens;

            var imagePaths = GetImagePathsInPromptOrder(history);
            if (imagePaths.Count == 0)
                return inputTokens;

            int imageId = _model.Tokenizer.LookupToken("<|image|>");
            if (imageId < 0)
                return inputTokens;

            var processor = new GlmNextImageProcessor(encoder.PatchSize, encoder.SpatialMergeSize);
            var cachedEmbeddings = new CachedEmbedding[imagePaths.Count];
            var tokenCounts = new int[imagePaths.Count];
            for (int i = 0; i < imagePaths.Count; i++)
            {
                cachedEmbeddings[i] = GetOrCreateGlmNextVisionEmbedding(encoder, processor, imagePaths[i]);
                tokenCounts[i] = cachedEmbeddings[i].TokenCount;
            }

            inputTokens = ChatTemplate.ExpandImageTokens(inputTokens, imageId, tokenCounts);

            int searchFrom = 0;
            for (int i = 0; i < imagePaths.Count; i++)
            {
                int start = FindTokenPosition(inputTokens, imageId, searchFrom);
                if (start < 0)
                    break;
                _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(
                    cachedEmbeddings[i], start, start, start + tokenCounts[i]));
                searchFrom = start + tokenCounts[i];
            }

            return inputTokens;
        }

        internal List<int> ProcessDeepSeek41History(DeepSeek41Model model, List<ChatMessage> history, List<int> inputTokens)
        {
            var imagePaths = GetImagePathsInPromptOrder(history);
            if (imagePaths.Count == 0)
                return inputTokens;
            if (!model.IsVisionEncoderLoaded)
                throw new InvalidOperationException("Image input requires a V4.1 vision companion: --mmproj with the prepared deepseek41.vision.gguf or llama.cpp's deepseek41v mmproj.");

            int imageId = model.ImageTokenId;
            int placeholders = 0;
            foreach (int token in inputTokens)
                if (token == imageId) placeholders++;
            if (placeholders != imagePaths.Count)
                throw new InvalidOperationException($"V4.1 prompt has {placeholders} image placeholders for {imagePaths.Count} attachments.");

            var cached = new CachedEmbedding[imagePaths.Count];
            var counts = new int[imagePaths.Count];
            for (int i = 0; i < imagePaths.Count; i++)
            {
                cached[i] = GetOrCreateCachedEmbedding(_visionCache, imagePaths[i], fullPath =>
                    CreateCachedEmbedding(fullPath, model.EncodeImage(fullPath)));
                counts[i] = cached[i].TokenCount;
            }
            inputTokens = ChatTemplate.ExpandImageTokens(inputTokens, imageId, counts);
            int searchFrom = 0;
            for (int i = 0; i < cached.Length; i++)
            {
                int start = FindTokenPosition(inputTokens, imageId, searchFrom);
                if (start < 0)
                    throw new InvalidOperationException("Expanded V4.1 image span is missing from the prompt.");
                _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(cached[i], start, start, start + counts[i]));
                searchFrom = start + counts[i];
            }
            return inputTokens;
        }

        private CachedEmbedding GetOrCreateGlmNextVisionEmbedding(
            GlmNextVisionEncoder encoder,
            GlmNextImageProcessor processor,
            string imagePath)
        {
            return GetOrCreateCachedEmbedding(_visionCache, imagePath, fullPath =>
            {
                var (pixels, canvasH, canvasW) = processor.ProcessImage(fullPath);
                Tensor embeddings = encoder.Encode(pixels, canvasH, canvasW);
                int mergedH = canvasH / processor.PatchSize / processor.MergeSize;
                int mergedW = canvasW / processor.PatchSize / processor.MergeSize;
                return CreateCachedEmbedding(fullPath, embeddings, mergedH, mergedW);
            });
        }

        internal const string MiniMaxM3ImageToken = "]<]image[>[";
        internal const string MiniMaxM3ImageStartToken = "]<]start of image[>[";
        internal const string MiniMaxM3ImageEndToken = "]<]end of image[>[";

        /// <summary>
        /// MiniMax-M3.1: the chat template renders one <c>]&lt;]image[&gt;[</c> per image, and
        /// HF's processor (like llama.cpp's mtmd) turns each into
        /// <c>]&lt;]start of image[&gt;[</c> + N x <c>]&lt;]image[&gt;[</c> + <c>]&lt;]end of image[&gt;[</c>,
        /// N = the tower's output rows. The text tower uses plain 1-D positions, so the
        /// image rows occupy ordinary sequential positions and the span is registered at
        /// the absolute prompt index of its first <c>]&lt;]image[&gt;[</c> row; the wrapper
        /// tokens keep their own embeddings.
        /// </summary>
        internal List<int> ProcessMiniMaxM3History(MiniMaxM3VisionEncoder encoder, List<ChatMessage> history, List<int> inputTokens)
        {
            var imagePaths = GetImagePathsInPromptOrder(history);
            if (imagePaths.Count == 0)
                return inputTokens;
            if (encoder == null)
                throw new InvalidOperationException(
                    "Image input requires the MiniMax-M3.1 vision projector: pass --mmproj with the minimax_m3 mmproj GGUF.");

            int imageId = _model.Tokenizer.LookupToken(MiniMaxM3ImageToken);
            int startId = _model.Tokenizer.LookupToken(MiniMaxM3ImageStartToken);
            int endId = _model.Tokenizer.LookupToken(MiniMaxM3ImageEndToken);
            if (imageId < 0 || startId < 0 || endId < 0)
                throw new InvalidOperationException("The MiniMax-M3.1 tokenizer lacks its image placeholder tokens.");

            int placeholders = 0;
            foreach (int token in inputTokens)
                if (token == imageId) placeholders++;
            if (placeholders != imagePaths.Count)
                throw new InvalidOperationException(
                    $"MiniMax-M3.1 prompt has {placeholders} image placeholders for {imagePaths.Count} attachments.");

            var processor = new MiniMaxM3ImageProcessor(encoder.PatchSize, encoder.SpatialMergeSize);
            var cached = new CachedEmbedding[imagePaths.Count];
            var counts = new int[imagePaths.Count];
            for (int i = 0; i < imagePaths.Count; i++)
            {
                cached[i] = GetOrCreateCachedEmbedding(_visionCache, imagePaths[i], fullPath =>
                {
                    MiniMaxM3ImagePatches image = processor.ProcessImage(fullPath);
                    Tensor embeddings = encoder.Encode(image);
                    return CreateCachedEmbedding(fullPath, embeddings,
                        image.GridH / image.MergeSize, image.GridW / image.MergeSize);
                });
                counts[i] = cached[i].TokenCount;
            }

            List<int> expanded = ExpandMiniMaxM3ImageTokens(inputTokens, imageId, startId, endId, counts, out int[] firstRows);
            // The rows go in at the first ]<]image[>[; the prompt extent covers both
            // wrappers, so a context trim never keeps one wrapper without its image.
            for (int i = 0; i < cached.Length; i++)
                _preparedVisionEmbeddings.Add(new PreparedEmbeddingSpan(
                    cached[i], firstRows[i], firstRows[i] - 1, firstRows[i] + counts[i] + 1));
            return expanded;
        }

        /// <summary>
        /// Expand the i-th <paramref name="imageId"/> placeholder into
        /// <paramref name="startId"/> + counts[i] x <paramref name="imageId"/> + <paramref name="endId"/>
        /// and report the index of its first image row in <paramref name="firstRows"/>.
        /// A placeholder the prompt already brackets with the start/end tokens keeps
        /// those and gains none, so rendering either form yields one wrapper.
        /// </summary>
        internal static List<int> ExpandMiniMaxM3ImageTokens(List<int> tokens, int imageId, int startId, int endId,
            int[] counts, out int[] firstRows)
        {
            ArgumentNullException.ThrowIfNull(tokens);
            ArgumentNullException.ThrowIfNull(counts);
            long extra = 0;
            foreach (int c in counts)
            {
                if (c <= 0)
                    throw new ArgumentOutOfRangeException(nameof(counts), "Every image needs at least one row.");
                extra += c + 1;
            }
            var result = new List<int>(checked((int)(tokens.Count + extra)));
            firstRows = new int[counts.Length];
            int image = 0;
            for (int i = 0; i < tokens.Count; i++)
            {
                int token = tokens[i];
                if (token != imageId)
                {
                    result.Add(token);
                    continue;
                }
                if (image >= counts.Length)
                    throw new InvalidOperationException(
                        $"The prompt has more image placeholders than the {counts.Length} encoded image(s).");
                if (i == 0 || tokens[i - 1] != startId)
                    result.Add(startId);
                firstRows[image] = result.Count;
                for (int r = 0; r < counts[image]; r++)
                    result.Add(imageId);
                if (i + 1 >= tokens.Count || tokens[i + 1] != endId)
                    result.Add(endId);
                image++;
            }
            if (image != counts.Length)
                throw new InvalidOperationException(
                    $"The prompt has {image} image placeholders for {counts.Length} encoded image(s).");
            return result;
        }

        /// <summary>
        /// The prompt carries each image as rows of <c>[IMG]</c> separated by
        /// <c>[IMG_BREAK]</c> and closed by <c>[IMG_END]</c>, but the encoder returns only
        /// the <paramref name="rows"/> x <paramref name="cols"/> patch embeddings. The span
        /// is injected row-for-row from its first position, so the embedding has to be laid
        /// out exactly like the tokens: each row of patches followed by the break (or, for
        /// the last row, end) marker's own token embedding - what llama.cpp's Pixtral graph
        /// builds from <c>v.token_embd.img_break</c>. Before this the 391 patch rows of a
        /// 23x17 image were copied contiguously over a 408-token span: every row after the
        /// first slid one position further onto the markers, and the last 17 positions kept
        /// the plain <c>[IMG]</c>/<c>[IMG_BREAK]</c> text embeddings.
        /// </summary>
        internal static unsafe Tensor LayOutMistral3ImageRows(Tensor patches, Tensor markers, int rows, int cols)
        {
            int dim = (int)patches.Sizes[1];
            if (patches.Sizes[0] != (long)rows * cols)
                throw new InvalidOperationException($"Mistral 3 image encoder returned {patches.Sizes[0]} patch rows for a {cols}x{rows} grid.");
            if (markers.Sizes[0] != 2 || markers.Sizes[1] != dim)
                throw new InvalidOperationException("Mistral 3 image layout needs the [IMG_BREAK] and [IMG_END] token embeddings.");

            float[] patchData = patches.GetElementsAsFloat((int)patches.ElementCount());
            float[] markerData = markers.GetElementsAsFloat((int)markers.ElementCount());
            var laid = new float[(long)rows * (cols + 1) * dim];
            for (int r = 0; r < rows; r++)
            {
                int dstRow = r * (cols + 1);
                Array.Copy(patchData, (long)r * cols * dim, laid, (long)dstRow * dim, (long)cols * dim);
                int marker = r == rows - 1 ? 1 : 0;
                Array.Copy(markerData, (long)marker * dim, laid, (long)(dstRow + cols) * dim, dim);
            }

            var result = new Tensor(patches.Allocator, DType.Float32, rows * (cols + 1), dim);
            result.SetElementsAsFloat(laid);
            return result;
        }

        private CachedEmbedding GetOrCreateMistral3VisionEmbedding(
            Mistral3Model model,
            Mistral3ImageProcessor processor,
            string imagePath)
        {
            return GetOrCreateCachedEmbedding(_visionCache, imagePath, fullPath =>
            {
                var (pixels, imageWidth, imageHeight) = processor.ProcessImage(fullPath);
                int numRows = imageHeight / model.VisionEncoder.PatchSize / model.VisionEncoder.SpatialMergeSize;
                int numCols = imageWidth / model.VisionEncoder.PatchSize / model.VisionEncoder.SpatialMergeSize;
                using Tensor patches = model.VisionEncoder.Encode(pixels, imageWidth, imageHeight);
                using Tensor markers = model.EmbedTokensForMultimodal(new[]
                {
                    Mistral3ImageProcessor.ImgBreakTokenId, Mistral3ImageProcessor.ImgEndTokenId,
                });
                Tensor embeddings = LayOutMistral3ImageRows(patches, markers, numRows, numCols);
                return CreateCachedEmbedding(fullPath, embeddings, numRows, numCols);
            });
        }

        private CachedEmbedding GetOrCreateCachedEmbedding(
            Dictionary<string, CachedEmbedding> cache,
            string path,
            Func<string, CachedEmbedding> factory)
        {
            string fullPath = NormalizePath(path);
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

        private static CachedEmbedding CreateCachedEmbedding(string fullPath, Tensor embeddings, int extra0 = 0, int extra1 = 0)
        {
            GetMediaVersion(fullPath, out long fileSize, out long lastWriteUtcTicks);
            return new CachedEmbedding(
                fullPath,
                fileSize,
                lastWriteUtcTicks,
                embeddings,
                (int)embeddings.Sizes[0],
                extra0,
                extra1);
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

        private static string NormalizePath(string path)
        {
            if (string.IsNullOrWhiteSpace(path))
                return path ?? string.Empty;

            return Path.GetFullPath(path);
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

        private static List<string> GetImagePathsInPromptOrder(List<ChatMessage> history)
        {
            var imagePaths = new List<string>();
            if (history == null)
                return imagePaths;

            foreach (var message in history)
            {
                if (message.ImagePaths == null)
                    continue;

                foreach (var path in message.ImagePaths)
                {
                    if (!string.IsNullOrEmpty(path))
                        imagePaths.Add(path);
                }
            }

            return imagePaths;
        }

        private static List<int> ExpandSingleTokenPlaceholder(
            List<int> inputTokens, int tokenPosition, int startTokenId, int expandedTokenCount, int endTokenId)
        {
            var expanded = new List<int>(inputTokens.Count + expandedTokenCount + 1);
            for (int i = 0; i < tokenPosition; i++)
                expanded.Add(inputTokens[i]);
            expanded.Add(startTokenId);
            for (int i = 0; i < expandedTokenCount; i++)
                expanded.Add(0);
            expanded.Add(endTokenId);
            for (int i = tokenPosition + 1; i < inputTokens.Count; i++)
                expanded.Add(inputTokens[i]);
            return expanded;
        }

        private static int FindTokenPosition(List<int> tokens, int tokenId, int searchFrom)
        {
            for (int i = Math.Max(0, searchFrom); i < tokens.Count; i++)
            {
                if (tokens[i] == tokenId)
                    return i;
            }

            return -1;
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
