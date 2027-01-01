// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Models.Architecture;
using TensorSharp.Models.Audio;

namespace TensorSharp.Models.Sophon
{
    /// <summary>
    /// What a release of Sophon-Realtime does its own way with the parts all of them have (an ear, a thinker, a talker and its codec): the
    /// words its thinker was tuned with, when it is asked about a turn, where the talker's voices and vocabulary are, and whether it
    /// reasons while it speaks.
    /// </summary>
    public sealed record SophonRelease
    {
        private SophonRelease() { }

        /// <summary>Sophon-Realtime-4B-Flash: a Qwen3 thinker of 4B.</summary>
        public static SophonRelease Flash { get; } = new()
        {
            Repository = "adventists-ai/Sophon-Realtime-4B-Flash-MLX",
            BesideTheEar = "talker/ and voices/",
            WithoutEar = AudioInputSupport.Qwen3Message,
            Turns = SophonTurns.Policy,
            HearsItsOwnReplies = true,
            System = SophonPrompts.System,
            Tools = SophonPrompts.Tools,
            LanguageChange = SophonPrompts.LanguageChange,
        };

        /// <summary>Sophon-Realtime v2 29B: DuplexJev-27B, a Qwen3.8 thinker that reasons while it speaks.</summary>
        public static SophonRelease V2 { get; } = new()
        {
            Repository = "adventists-ai/Sophon-Realtime-v2-29B-MLX",
            BesideTheEar = "talker/ (of adventists-ai/Sophon-Realtime-v2-29B)",
            WithoutEar = AudioInputSupport.Qwen35Message,
            Turns = SophonTurns.PolicyV2,
            TurnQuestionLanguage = "zh",
            System = _ => SophonPrompts.WrittenV2,
            Assistant = SophonPrompts.AssistantV2,
            // (Under its own prompt it follows its user by itself.)
            LanguageChange = (language, instructed) => instructed ? SophonPrompts.LanguageChange(language, instructed) : null,
            WriteDown = SophonPrompts.WriteDownV2,
            // The voices are rows of the talker's codes, trained for the release. (It has two more, which its server does not offer: they
            // come out garbled.)
            Voices = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase) { ["chelsie"] = 3067, ["chelsie_en"] = 3067, ["chelsie_zh"] = 3068 },
            TalkerHasItsOwnVocabulary = true,
            Segments = SophonSegments.V2,
            Thought = SophonThoughts.Policy,
        };

        /// <summary>Where the files beside the thinker are published.</summary>
        internal string Repository { get; private init; }

        /// <summary>What lies beside the ear where the model speaks.</summary>
        internal string BesideTheEar { get; private init; }

        /// <summary>What a thinker says to a clip without its ear.</summary>
        internal string WithoutEar { get; private init; }

        internal SpokenTurnPolicy Turns { get; private init; }

        /// <summary>The language the question about a turn is asked in whatever the conversation's is, or null: that.</summary>
        internal string TurnQuestionLanguage { get; private init; }

        internal bool HearsItsOwnReplies { get; private init; }

        /// <summary>The system prompt of a conversation in a language (null: nobody named one), what it adds where the replies may call
        /// functions, and what stands beside the turn in which a user changed to another (<see cref="ISpeechOutputModel.LanguageChangeNote"/>): null for
        /// nothing.</summary>
        internal Func<string, string> System { get; private init; } = _ => null;

        internal Func<string, string> Tools { get; private init; } = _ => null;

        /// <summary>Who the model is, for a chat with a host's skills and tools, or null: it calls none of them.</summary>
        internal string Assistant { get; private init; }

        internal Func<string, bool, string> LanguageChange { get; private init; } = (_, _) => null;

        /// <summary>The system prompt under which the thinker writes down a clip instead of answering it, or null: a quarter of the words it
        /// writes are not the speaker's (the 4B's).</summary>
        internal string WriteDown { get; private init; }

        /// <summary>The voices that are rows of the talker's table of codes; none for a release that ships them as files.</summary>
        internal IReadOnlyDictionary<string, int> Voices { get; private init; } = new Dictionary<string, int>();

        /// <summary>How much text its talker says in one go.</summary>
        internal SophonSegments Segments { get; private init; } = SophonSegments.Flash;

        /// <summary>The talker reads other tokens than the thinker writes.</summary>
        internal bool TalkerHasItsOwnVocabulary { get; private init; }

        /// <summary>How the thinker reasons while it speaks, or null: it does not.</summary>
        internal SpokenThoughtPolicy Thought { get; private init; }
    }
}
