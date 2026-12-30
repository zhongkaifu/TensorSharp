// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using System.Threading;

using TensorSharp.Models.Architecture;
using TensorSharp.Models.Sophon;

namespace TensorSharp.Models
{
    /// <summary>
    /// Qwen 3.8 as the thinker of Sophon-Realtime v2 (DuplexJev-27B, GGUF <c>qwen35</c>): <see cref="SophonRealtime"/>. A clip's rows are
    /// text positions like any other, so they need no (T, H, W) table. Every other model of the family takes text and pictures.
    /// </summary>
    public partial class Qwen35RuntimeModel : ISophonThinker
    {
        private SophonRealtime _sophon;

        /// <inheritdoc/>
        public SophonRealtime Sophon => LazyInitializer.EnsureInitialized(ref _sophon, () => new SophonRealtime(this, SophonRelease.V2,
            () => _allocator, _backend, LayerSplitDegree, AddMediaWarmUp, _gguf.GetString("general.name")));

        // The family's other projector is its picture encoder, which knows nothing of sound.
        bool IAudioEncoderLoader.ReadsProjector(string mmProjPath) => SophonCompanion.IsCompanion(mmProjPath);

        void IAudioCapableModel.SetAudioEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition);

        /// <summary>A clip's rows are. (A picture's come with a position table, which the runtime sees.)</summary>
        protected override bool MediaRowsShareSteps => true;

        /// <summary>
        /// Only the thinker's: a spoken reply is made of many short prompts, and the first sound waits for them. On an M5 Pro (ggml_metal, Q4_K_M)
        /// 24 rows take 155 ms instead of 169, 128 rows 258 instead of 333, 836 rows 1.44 s instead of 2.14. Text after such prompts is as likely as
        /// after exact ones, over 3,072 tokens each: perplexity 8.988 and 8.985 in English and 9.907 and 9.910 in Chinese after 383 tokens, 8.237 and
        /// 8.230 after 767; the likeliest token is the same at 99.5 % and more. The family's other models were not measured.
        /// </summary>
        protected override bool RoundsPromptRows => !PromptRoundingDisabledForTests && IsDuplexJev;

        /// <summary>Tests: prompts run every product as it is stored.</summary>
        internal bool PromptRoundingDisabledForTests { get; set; }

        private bool IsDuplexJev => _isDuplexJev ??= _gguf.GetStringArray("general.tags")?.Contains("duplexjev", StringComparer.OrdinalIgnoreCase) == true;
        private bool? _isDuplexJev;
    }
}
