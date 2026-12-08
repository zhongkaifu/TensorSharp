// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;

using TensorSharp.Runtime;

namespace TensorSharp.Models.Architecture
{
    /// <summary>
    /// Which of the injector's embedding caches an entry lives in. Each is encoded differently (a still image, a frame of
    /// a video, an audio clip), so the same file is a different entry in each: the kind namespaces the cache key, and an
    /// entry of one kind never answers a lookup of another.
    /// </summary>
    public enum MediaCacheKind
    {
        /// <summary>A still image's rows.</summary>
        Image,

        /// <summary>A video frame's rows, or the rows of a group of frames encoded together.</summary>
        VideoFrame,

        /// <summary>An audio clip's rows, or rows that enter the audio stream (a soundtrack piece, replayed speech).</summary>
        Audio,
    }

    /// <summary>
    /// What a family's encoder produced for one media item: its rows (<c>[tokens, hidden]</c>, owned by the cache from
    /// then on) and, when the family lays the prompt out by grid, the merged patch grid those rows form (rows of patches
    /// = <see cref="GridHeight"/>, patches per row = <see cref="GridWidth"/>; zero when the family records none). The row
    /// count of <see cref="Embeddings"/> is the entry's token count.
    /// </summary>
    public readonly record struct EncodedMedia(Tensor Embeddings, int GridHeight = 0, int GridWidth = 0);

    /// <summary>
    /// A cached embedding as a family sees it: how many prompt tokens its rows fill and the grid the family recorded when
    /// it encoded them. The rows themselves stay with the injector, which hands them to the model per forward pass; a
    /// family only places them, by registering a span (<see cref="IMultimodalPromptContext.AddVisionSpan"/>,
    /// <see cref="IMultimodalPromptContext.AddAudioSpan"/>).
    /// </summary>
    public interface IMediaEmbedding
    {
        /// <summary>The number of rows, which is the number of prompt tokens the rows replace.</summary>
        int TokenCount { get; }

        /// <summary>The merged grid's rows (<see cref="EncodedMedia.GridHeight"/>), or zero.</summary>
        int GridHeight { get; }

        /// <summary>The merged grid's columns (<see cref="EncodedMedia.GridWidth"/>), or zero.</summary>
        int GridWidth { get; }
    }

    /// <summary>
    /// One entry encoded from a PAIR of source files (two video frames merged by one temporal patch), under a key the family
    /// derives from both. The key carries a <c>path:</c> component when either file could not be identified by its
    /// content; such an entry stays valid only while both files keep the size and write time they had when it was encoded.
    /// Both paths are full paths (<see cref="Path.GetFullPath(string)"/>).
    /// </summary>
    public readonly record struct MediaPairSource(string Key, string FirstPath, string SecondPath);

    /// <summary>
    /// The injector's shared machinery, as a family's prompt expansion uses it (<see cref="IMultimodalPromptExpander"/>).
    ///
    /// <para>The injector owns everything that is the same for every architecture: the embedding caches (keyed by media
    /// content, bounded by bytes, evicted least-recently-used, never evicting an entry a prepared prompt or a preparation
    /// in progress still references), the per-request buckets of prepared spans, the per-request M-RoPE position tables,
    /// prefix clamping, trimming, slicing and queueing, and the request lifecycle. A family owns its prompt format: which
    /// tokens are placeholders, what each expands into, how its tower is driven and which positions its rows take. This
    /// interface is the whole of what the second needs from the first, so a new family implements its expansion against it
    /// and edits none of the machinery.</para>
    ///
    /// <para>Every call acts on the preparation in progress (the request whose prompt
    /// <see cref="IMultimodalInjector.ProcessPromptTokens"/> is expanding on this execution flow): the spans and the
    /// position table are that request's, and every entry a get returns is pinned until that preparation ends, so an
    /// encoder that yields the GPU lock between two images cannot have the first evicted by another request's insert.
    /// Callers hold the model's GPU compute lock, as every encoder does.</para>
    /// </summary>
    public interface IMultimodalPromptContext
    {
        /// <summary>
        /// The cached rows of the media file at <paramref name="path"/>, encoded by <paramref name="encode"/> (given the
        /// full path) when the cache does not hold them. Keyed by what the file contains, namespaced by
        /// <paramref name="kind"/>; a file that cannot be hashed keeps a path identity guarded by its size and write time.
        /// When another preparation cached the same content while this one was encoding, its entry wins and these rows are
        /// disposed.
        /// </summary>
        IMediaEmbedding GetOrCreateEmbedding(MediaCacheKind kind, string path, Func<string, EncodedMedia> encode);

        /// <summary>
        /// The cached rows of each pair in <paramref name="pairs"/>, in order. The pairs the cache does not hold (or holds
        /// stale) are encoded together by ONE call of <paramref name="encodeMissing"/>, given their indices into
        /// <paramref name="pairs"/> and returning their rows in that order, so a family can batch them through its tower.
        /// </summary>
        IReadOnlyList<IMediaEmbedding> GetOrCreatePairEmbeddings(MediaCacheKind kind, IReadOnlyList<MediaPairSource> pairs,
            Func<IReadOnlyList<int>, IReadOnlyList<EncodedMedia>> encodeMissing);

        /// <summary>The entry a family stored under an explicit key (<see cref="StoreEmbedding"/>), or null. A lookup alone
        /// neither marks the entry used nor pins it: a family that keeps it calls <see cref="Retain"/>, so one that needs a
        /// whole group of entries can find them all before it keeps any.</summary>
        IMediaEmbedding FindEmbedding(MediaCacheKind kind, string key);

        /// <summary>Mark an entry <see cref="FindEmbedding"/> returned as used now and pin it until this preparation ends, as
        /// every get does for the entries it returns.</summary>
        void Retain(IMediaEmbedding embedding);

        /// <summary>Cache <paramref name="embeddings"/> (now owned by the cache) under an explicit key, which is also the
        /// entry's content identity, recording the size and write time of <paramref name="sourcePath"/> (none when it names
        /// no file). Returns the entry, pinned for this preparation.</summary>
        IMediaEmbedding StoreEmbedding(MediaCacheKind kind, string key, string sourcePath, Tensor embeddings);

        /// <summary>
        /// Register a span of image (or video) rows for this request's prompt. The rows go in at prompt index
        /// <paramref name="insertPosition"/>; [<paramref name="promptTokenStart"/>, <paramref name="promptTokenEndExclusive"/>)
        /// is the span's whole extent in the prompt, wrapper tokens included, which prefix reuse and context trims never cut.
        /// </summary>
        void AddVisionSpan(IMediaEmbedding embedding, int insertPosition, int promptTokenStart, int promptTokenEndExclusive);

        /// <summary>Register a span of audio rows for this request's prompt, as <see cref="AddVisionSpan"/>.</summary>
        void AddAudioSpan(IMediaEmbedding embedding, int insertPosition, int promptTokenStart, int promptTokenEndExclusive);

        /// <summary>Store this request's flat (T, H, W) M-RoPE position table: one row per token of the expanded prompt,
        /// length 3 x its token count. The injector slices it per forward batch for an <see cref="IMRoPEPositionSink"/>
        /// model.</summary>
        void SetMRoPEPositions(int[] flatThw);
    }

    /// <summary>Token and path helpers the families' prompt expansions share.</summary>
    internal static class MediaPrompt
    {
        /// <summary>The index of the first <paramref name="tokenId"/> at or after <paramref name="searchFrom"/>, or -1.</summary>
        internal static int FindTokenPosition(List<int> tokens, int tokenId, int searchFrom)
        {
            for (int i = Math.Max(0, searchFrom); i < tokens.Count; i++)
            {
                if (tokens[i] == tokenId)
                    return i;
            }

            return -1;
        }

        /// <summary>Replace the token at <paramref name="tokenPosition"/> with <paramref name="startTokenId"/>,
        /// <paramref name="expandedTokenCount"/> filler rows (token 0, overwritten by the media rows) and
        /// <paramref name="endTokenId"/>.</summary>
        internal static List<int> ExpandSingleTokenPlaceholder(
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

        /// <summary>Every non-empty image path of <paramref name="history"/>, in prompt order.</summary>
        internal static List<string> GetImagePathsInPromptOrder(List<ChatMessage> history)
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

        /// <summary>The full path the caches identify a media file by (a blank path is kept as it is).</summary>
        internal static string NormalizePath(string path)
        {
            if (string.IsNullOrWhiteSpace(path))
                return path ?? string.Empty;

            return Path.GetFullPath(path);
        }
    }
}
