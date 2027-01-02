// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading.Channels;

namespace TensorSharp.Models.Audio
{
    /// <summary>
    /// A text being spoken while it is written, by a model whose speech decoder reads the text as it comes
    /// (<see cref="SpeechReplyPath.Streamed"/>, <see cref="ISpeechOutputModel.SpeakText"/>). The writer appends the text to
    /// speak and completes it; the speech comes out on <see cref="Audio"/> as it is made. No call waits for the speech, so the
    /// writer never does. Disposing it stops the speech.
    /// </summary>
    public interface ISpokenText : IDisposable
    {
        /// <summary>The rate of <see cref="Audio"/>'s samples.</summary>
        int SampleRate { get; }

        /// <summary>The speech's mono samples, in order. Completed when the text has been spoken to its end or the speech was
        /// stopped, with the error where one ended it.</summary>
        ChannelReader<float[]> Audio { get; }

        /// <summary>More text to speak.</summary>
        void Append(string text);

        /// <summary>Take back <paramref name="text"/>, the end of what was appended: what has not been spoken of it is
        /// dropped.</summary>
        void Retract(string text);

        /// <summary>Nothing follows for a while (a tool call does): what is here is spoken to its end now.</summary>
        void EndPassage();

        /// <summary>What comes next is held back until something is known, and goes on behind what is here: speech that would stand still before it says its words to their
        /// end first.</summary>
        void Hold() { }

        /// <summary>The text is complete.</summary>
        void Complete();

        /// <summary>All that can be said of the text so far has been made into speech: it waits for more of it, or is over.</summary>
        bool IsWaiting { get; }

        /// <summary>The codes of the frames made so far, in order.</summary>
        IReadOnlyList<int[]> Frames { get; }
    }
}
