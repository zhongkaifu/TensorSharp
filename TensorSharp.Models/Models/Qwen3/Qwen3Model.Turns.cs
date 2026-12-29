// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using TensorSharp.Models.Audio;
using TensorSharp.Models.Sophon;

namespace TensorSharp.Models
{
    /// <summary>
    /// Sophon-Realtime in a live conversation: the thinker hears the user's speech so far and says whether they have finished
    /// (<see cref="SophonTurns"/>).
    /// </summary>
    public partial class Qwen3Model : ISpokenTurnModel
    {
        private int[][] _optionLetters;

        public bool JudgesSpokenTurns => Ear != null;

        public SpokenTurnPolicy SpokenTurnPolicy => SophonTurns.Policy;

        public SpokenTurnQuestion AskAboutSpokenTurn(string language, string lastReply)
            => SophonTurns.Question(SophonCodes.LanguageCode(language), lastReply, _optionLetters ??= SpokenTurnQuestion.LetterTokens(Tokenizer));

        public bool HearsItsOwnReplies => Ear != null;

        public string InterruptedReplyMark => SophonTurns.Interrupted;
    }
}
