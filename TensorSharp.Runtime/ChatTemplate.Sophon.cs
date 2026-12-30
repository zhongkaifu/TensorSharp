// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Text;

namespace TensorSharp.Runtime
{
    public static partial class ChatTemplate
    {
        /// <summary>Where Sophon-Realtime hears a clip: one token of its thinkers' vocabularies, which the multimodal expander replaces with the
        /// ear's rows.</summary>
        public const string SophonAudioPlaceholder = "<|audio|>";

        /// <summary>
        /// One <see cref="SophonAudioPlaceholder"/> per clip of <paramref name="msg"/> before its text, as the project's
        /// server places them: each on its own line when text follows, and none for a clip whose place the text itself names
        /// ("The user said: &lt;|audio|&gt;").
        /// </summary>
        public static void AppendSophonAudioPlaceholders(ChatMessage msg, StringBuilder sb)
        {
            int clips = msg.AudioPaths?.Count ?? 0;
            string text = msg.Content ?? string.Empty;
            for (int at = 0; clips > 0 && (at = text.IndexOf(SophonAudioPlaceholder, at, StringComparison.Ordinal)) >= 0; at += SophonAudioPlaceholder.Length)
                clips--;
            for (int i = 0; i < clips; i++)
            {
                if (i > 0) sb.Append('\n');
                sb.Append(SophonAudioPlaceholder);
            }
            if (clips > 0 && text.Length > 0) sb.Append('\n');
        }
    }
}
