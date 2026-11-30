// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.Video;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>A generated video: decoded frames plus the intended playback rate.</summary>
    public sealed class GeneratedVideo
    {
        public RgbImage[] Frames { get; init; }
        public int Fps { get; init; }
        public long Seed { get; init; }

        /// <summary>The decoded audio track, on models that generate audio jointly with
        /// the video (MiniMax-H3, LTX 2.5). Null for video-only models such as Wan.</summary>
        public GeneratedVideoAudio Audio { get; init; }
    }
}
