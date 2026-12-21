// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Muse-Glimmer 1.5's prompt layout of stills and video clips.
    ///
    /// <para>The template writes one <c>&lt;|patch|&gt;</c> an image and one <c>&lt;|video|&gt;</c> a clip. transformers'
    /// <c>MuseGlimmerProcessor.replace_video_token</c> (llama.cpp's mtmd writes the same) then puts a clip as
    /// <c>&lt;|vid_start|&gt;Time: 0.0s[rows]&lt;|vid_frame_separator|&gt;Time: 1.0s[rows]...&lt;|vid_end|&gt;</c>: one group of
    /// rows for each temporal patch (two sampled frames), labelled with its FIRST frame's time.</para>
    ///
    /// <para>Which frames form a clip, and which two share a temporal patch, is <see cref="QwenVideoFrames.Layout"/>'s rule:
    /// a run of frames with strictly increasing <see cref="ChatMessage.ImageTimestamps"/> is a clip, frames without a source
    /// time are stills, and two frames are merged only when they are as close as the 2 fps the tower was trained on; a sparser
    /// frame fills its own temporal patch, as the processor completes an odd clip.</para>
    /// </summary>
    public static class MuseVideoFrames
    {
        public const string ImagePlaceholder = "<|patch|>";
        public const string VideoPlaceholder = "<|video|>";
        public const string VideoStart = "<|vid_start|>";
        public const string VideoEnd = "<|vid_end|>";
        public const string FrameSeparator = "<|vid_frame_separator|>";

        /// <summary>The template's content-part type (<c>image</c> or <c>video</c>) of each still and clip of
        /// <paramref name="message"/>, in prompt order.</summary>
        public static IEnumerable<string> TypedParts(ChatMessage message)
        {
            foreach (QwenVideoFrames.Item item in QwenVideoFrames.Layout(message))
                yield return item.IsVideo ? "video" : "image";
        }

        /// <summary>
        /// A group's label: Python's <c>f"Time: {t:.1f}s"</c> of its first frame's time. Both languages round the double's exact
        /// value, but a tie goes to the even digit in Python ("0.2" for 0.25) and away from zero in .NET ("0.3"). A double is
        /// exactly halfway between two tenths only at .25 and .75, so only .25 differs. The label is prompt text: one other
        /// digit is another token.
        /// </summary>
        public static string TimeLabel(double seconds)
        {
            double whole = Math.Floor(seconds);
            double shown = seconds - whole == 0.25 ? whole + 0.2 : seconds;
            return "Time: " + shown.ToString("F1", CultureInfo.InvariantCulture) + "s";
        }
    }
}
