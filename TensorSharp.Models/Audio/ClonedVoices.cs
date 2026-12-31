// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;

using TensorSharp.Models.Video;

namespace TensorSharp.Models.Audio
{
    /// <summary>
    /// A model that speaks with the voice of a recording (Sophon-Realtime). It makes a vector of the recording, which is all that a host
    /// keeps of a voice, and speaks with the voices it is given beside its own (<see cref="ISpeechOutputModel.SpeechVoices"/> has them all).
    /// </summary>
    public interface IVoiceCloningModel
    {
        /// <summary>This load can (else <see cref="VoiceCloningUnavailableReason"/> says why not).</summary>
        bool ClonesVoices { get; }

        /// <summary>Why <see cref="ClonesVoices"/> is false, or null.</summary>
        string VoiceCloningUnavailableReason { get; }

        /// <summary>What a voice's vector is one of: only a model with the same name for it speaks with the vector.</summary>
        string VoiceFormat { get; }

        /// <summary>The seconds of speech that a voice is made from: a shorter recording is refused, of a longer one the start is taken.</summary>
        (double Least, double Most) VoiceSampleSeconds { get; }

        /// <summary>The voice in <paramref name="speech"/>, of any rate and channel count.</summary>
        float[] VoiceOf(DecodedAudio speech);

        /// <summary>The voices to speak with beside the model's own, by name, in place of those of an earlier call. One with the name of the
        /// model's own voice, or with a vector the model does not read, is left out.</summary>
        void SetClonedVoices(IReadOnlyDictionary<string, float[]> voices);
    }
}
