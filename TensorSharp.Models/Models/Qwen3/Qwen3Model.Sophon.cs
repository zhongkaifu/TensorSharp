// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using System.Threading;

using TensorSharp.Models.Architecture;
using TensorSharp.Models.Sophon;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>Qwen3 as the thinker of Sophon-Realtime-4B-Flash (<see cref="SophonRealtime"/>). Every other Qwen3 is a text model.</summary>
    public partial class Qwen3Model : ISophonThinker, IMultimodalPromptExpander
    {
        private SophonRealtime _sophon;

        /// <inheritdoc/>
        public SophonRealtime Sophon => LazyInitializer.EnsureInitialized(ref _sophon, () => new SophonRealtime(this, SophonRelease.Flash,
            () => _allocator, _backend, LayerSplitDegree, AddMediaWarmUp, _gguf.GetString("general.name")));

        // A Qwen3 model has no other projector: a file that is not Sophon's is refused, with the reason.
        bool IAudioEncoderLoader.ReadsProjector(string mmProjPath) => true;

        void IAudioCapableModel.SetAudioEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition);

        /// <summary>A clip's rows are text positions like any other.</summary>
        protected override bool MediaRowsShareSteps => true;

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(
            IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
            => Sophon.Expand(context, history, inputTokens);
    }
}
