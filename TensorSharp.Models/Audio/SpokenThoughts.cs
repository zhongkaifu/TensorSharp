// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Models.Audio
{
    /// <summary>
    /// A model that reasons while it speaks (Sophon-Realtime v2 was trained to). One set of weights does both at once: a request thinks about
    /// the user's turn, and others write the reply clause by clause, each from as much of the thought as there is by then. A spoken reply
    /// so begins at once, and what it concludes comes from the whole thought.
    /// </summary>
    public interface ISpokenThoughtModel
    {
        /// <summary>How it is run, or null: this checkpoint does not reason while it speaks.</summary>
        SpokenThoughtPolicy SpokenThought { get; }
    }

    /// <summary>The words, the budgets and the clock of a model's spoken thoughts (<see cref="ISpokenThoughtModel"/>).</summary>
    public sealed record SpokenThoughtPolicy
    {
        // ---- what the thinking request reads

        /// <summary>The system message of the request that thinks: the conversation's own is for the one that speaks.</summary>
        public string Facts { get; init; }

        /// <summary>The most tokens a thought has.</summary>
        public int MostThought { get; init; }

        /// <summary>What a thought that ran out of its budget is made to go on with, so that it concludes; the most tokens it does so in; and what
        /// it concludes where nothing comes.</summary>
        public string OutOfBudget { get; init; }

        public int ConclusionTokens { get; init; }

        public string NoConclusion { get; init; }

        // ---- what the speaking requests read

        /// <summary>What opens the reasoning of a reply and what closes it, and the control token in the latter: the thought is over where the
        /// thinking request writes that.</summary>
        public string Opening { get; init; }

        public string Closing { get; init; }

        public string ClosingToken { get; init; }

        /// <summary>What stands before the thought in the reasoning of the reply, and after one that is not complete.</summary>
        public string Level { get; init; }

        public string Unfinished { get; init; }

        /// <summary>The most tokens of a clause, and of one that goes on from a filler.</summary>
        public int ClauseTokens { get; init; }

        public int FillerTokens { get; init; }

        /// <summary>A reply ends after so many clauses or characters.</summary>
        public int MostClauses { get; init; }

        public int MostCharacters { get; init; }

        /// <summary>Where the first clause of a text ends, or -1: it does not yet. And where what goes on from a filler does.</summary>
        public Func<string, int> ClauseEnd { get; init; }

        public Func<string, int> FillerEnd { get; init; }

        /// <summary>Where a text states what only the whole thought can tell (a verdict, a number), or -1.</summary>
        public Func<string, int> Conclusion { get; init; }

        /// <summary>How much of a clause that is still being written, and has stated no such thing, can be said: not its last word, which may go on,
        /// nor words with which a conclusion may begin; and nothing of one that has hardly begun.</summary>
        public Func<string, int> Sayable { get; init; }

        /// <summary>The words that buy time while the thought goes on, in the order they are used, in a language (a code).</summary>
        public Func<string, IReadOnlyList<string>> Fillers { get; init; }

        /// <summary>Whether such words, with what the model made of them, say that more is to come. After an invitation to the user the reply may be over.</summary>
        public Func<string, bool> Promises { get; init; }

        /// <summary>What a listener who has heard nothing for <see cref="SilenceSeconds"/> is told while a conclusion waits, each once, in a language.</summary>
        public Func<string, IReadOnlyList<string>> StillThinking { get; init; }

        /// <summary>What is said before a function is called.</summary>
        public Func<string, string> CallNotice { get; init; }

        // ---- the clock, in seconds of speech that is still to be played

        /// <summary>The next clause is written once no more than this is left ...</summary>
        public double LeadSeconds { get; init; }

        /// <summary>A thought is waited for in silence until so little is left; then the reply buys time aloud.</summary>
        public double QuietSeconds { get; init; }

        /// <summary>How long a conclusion waits for the thought once the fillers are used up: until that has got so many tokens further, but no
        /// longer than so many seconds. What is concluded from half a thought is a guess.</summary>
        public int HoldTokens { get; init; }

        public double HoldSeconds { get; init; }

        public double SilenceSeconds { get; init; }

        /// <summary>How long the end of a reply that owes no conclusion waits for the thought.</summary>
        public double EndSeconds { get; init; }

        /// <summary>Whether the speech is ended after this text, and another begun for what follows: a talker says little of a sentence before it
        /// knows where that ends.</summary>
        public Func<string, bool> EndsPassage { get; init; }

        /// <summary>About how long a text takes to say.</summary>
        public Func<string, double> SecondsOf { get; init; }
    }
}
