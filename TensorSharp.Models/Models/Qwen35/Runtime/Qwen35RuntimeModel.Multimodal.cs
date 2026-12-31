// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Models.Architecture;
using TensorSharp.Models.Sophon;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// Qwen 3.5's multimodal contract on the runtime: the Qwen-VL tower, the family's image-pad
    /// expansion (<see cref="QwenVLMultimodalPrompt"/>), and its (T, H, W) position tables, which
    /// the runtime rotates with the family's interleaved M-RoPE sections (images and their media
    /// rows are the runtime's generic path).
    /// </summary>
    public partial class Qwen35RuntimeModel : IVisionCapableModel, IMRoPEPositionSink, IMultimodalPromptExpander
    {
        private int[] _ropeSections;

        protected override int[] RotarySections => _ropeSections;

        public QwenVLVisionTower VisionEncoder { get; private set; }

        bool IVisionCapableModel.IsVisionEncoderLoaded => VisionEncoder != null;

        public void LoadVisionEncoder(string mmProjPath)
        {
            VisionEncoder?.Dispose();
            VisionEncoder = null;
            // Sophon-Realtime's picture encoder is a file of its own beside its ear. Without it the model hears and does not see.
            SophonCompanion companion = SophonCompanion.IsCompanion(mmProjPath) ? SophonCompanion.Locate(mmProjPath) : null;
            if (companion is { PicturesPath: null }) return;
            QwenVLVisionTower tower = companion == null ? new QwenVLVisionTower(mmProjPath, _allocator, _backend)
                : QwenVLVisionTower.FromView(companion.OpenPictures(), _allocator, _backend);
            if (companion != null && tower.ProjectionDim != Config.HiddenSize)
            {
                int width = tower.ProjectionDim;
                tower.Dispose();
                throw new NotSupportedException($"'{companion.PicturesPath}' feeds a thinker of width {width}; this one has {Config.HiddenSize}.");
            }
            tower.SetHostModel(this);
            VisionEncoder = tower;
            // Its blank encode (the weights' upload, the kernels): now, or after the host is ready where it defers them.
            AddMediaWarmUp(() => { if (ReferenceEquals(VisionEncoder, tower)) tower.WarmUp(); });
        }

        public void SetVisionEmbeddings(Tensor embeddings, int insertPosition) => QueueMedia(embeddings, insertPosition);

        void IMRoPEPositionSink.SetMRoPEPositions(int[] flatThw) => StagePositionTable(flatThw);

        List<int> IMultimodalPromptExpander.ExpandMultimodalPrompt(
            IMultimodalPromptContext context, List<ChatMessage> history, List<int> inputTokens)
        {
            if (!SophonRealtime.HasClips(history)) return QwenVLMultimodalPrompt.ProcessQwenVLHistory(context, this, VisionEncoder, history, inputTokens);
            // A clip's rows stand at text positions, so the pictures' table counts them as the tokens they are by then. Where they stand is known once the
            // pictures have been given their room.
            List<int> heard = Sophon.Expand(context, history, inputTokens, out List<IMediaEmbedding> clips);
            List<int> expanded = QwenVLMultimodalPrompt.ProcessQwenVLHistory(context, this, VisionEncoder, history, heard);
            Sophon.AddClips(context, expanded, clips);
            return expanded;
        }

        public override void Dispose()
        {
            _sophon?.Dispose();
            VisionEncoder?.Dispose();
            VisionEncoder = null;
            base.Dispose();
            // Its mapped weights were the draft layer's: released with the model's weights above.
            _separateDraftHead?.Dispose();
            _separateDraftHead = null;
        }
    }
}
