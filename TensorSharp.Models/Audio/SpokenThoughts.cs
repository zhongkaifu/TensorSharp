// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Runtime;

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

    /// <summary>A question that a model answers itself about the conversation: its reasoning begins with <paramref name="Question"/>, and its next token answers.</summary>
    /// <param name="Yes">What it answers where it is so ...</param>
    /// <param name="No">... and where it is not.</param>
    /// <param name="Least">The least probability of the former, of both together, with which it is taken to be.</param>
    public sealed record SpokenJudgement(string Question, string Yes, string No, double Least);

    /// <summary>The words, the budgets and the clock of a model's spoken thoughts (<see cref="ISpokenThoughtModel"/>).</summary>
    public sealed record SpokenThoughtPolicy
    {
        /// <summary>How the model is asked whether what the user wants has to be worked out, or only told: then nothing that the reply states waits for a thought. Null: every
        /// turn is thought about, or in a conversation with functions every one whose reply gives cause to.</summary>
        public SpokenJudgement Judgement { get; init; }

        /// <summary>How the model is asked about the words of a whole reply that could have called functions and has not: whether they only announce what it was to tell, explain
        /// or do ("I'll tell you a story about a fox."). Such a reply goes on from there. Null for words that are no such thing, and in a policy that has none to ask.</summary>
        public Func<string, SpokenJudgement> OnlyAnnounces { get; init; }

        // ---- what the thinking request reads

        /// <summary>The system message of the request that thinks: the model's own prompt is for the one that speaks. What a client has told the model of the
        /// conversation follows it.</summary>
        public string Facts { get; init; }

        /// <summary>How the words of a spoken turn, as the model has written them down, stand beside its sound there, or null: the request only hears it.
        /// A model that is about to reason with a number mishears it more easily than one that only writes it down.</summary>
        public Func<string, string> Heard { get; init; }

        /// <summary>The most tokens a thought has.</summary>
        public int MostThought { get; init; }

        /// <summary>What a thought that ran out of its budget is made to go on with, so that it concludes; the most tokens it does so in; and what
        /// it concludes where nothing comes.</summary>
        public string OutOfBudget { get; init; }

        public int ConclusionTokens { get; init; }

        public string NoConclusion { get; init; }

        // ---- what the speaking requests read

        /// <summary>The system prompt of a conversation whose replies are thought about while they are spoken, where it has none of its own
        /// (<see cref="ISpeechOutputModel.SpokenReplySystemPrompt"/> is that of others).</summary>
        public string SystemPrompt { get; init; }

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

        /// <summary>The words with which the model's prompt has it begin a conclusion, and what somebody who speaks a language (a code) says for them, or null.
        /// They tell a conclusion from the words before it in whatever language the reply is, and so the prompt has them in one: whose reply is in another
        /// hears its own (<c>我来算一下。So the answer is 391.</c>).</summary>
        public string Concludes { get; init; }

        public Func<string, string> ConcludesIn { get; init; }

        /// <summary>Those words in all languages. A reply that says them, though its model has not asked to think about it, has worked something out: it is thought about
        /// before it does, however short the question was.</summary>
        public IReadOnlyList<string> Answers { get; init; } = [];

        /// <summary>How much of a reply's first words says that it now works the answer out ("I'll work that out."), with the mark after them; 0: they do not. What follows is
        /// a function's call, or it is thought about: a model that reads in its earlier replies what came after such words goes on without either.</summary>
        public Func<string, int> SaysItThinks { get; init; }

        /// <summary>A reply as its model reads it later: without <see cref="StillThinking"/>, which it would else say of its own accord, and of no thought.</summary>
        public Func<string, string> Remembered { get; init; }

        /// <summary>Where a text states what only the whole thought can tell (a verdict, a number), or -1.</summary>
        public Func<string, int> Conclusion { get; init; }

        /// <summary>How much of a clause that is still being written, and has stated no such thing, can be said: not its last word, which may go on,
        /// nor words with which a conclusion may begin; and nothing of one that has hardly begun.</summary>
        public Func<string, int> Sayable { get; init; }

        /// <summary>The words that buy time while the thought goes on, in the order they are used, in a language (a code); null for one that it has none in
        /// (it has them in English).</summary>
        public Func<string, IReadOnlyList<string>> Fillers { get; init; }

        /// <summary>Whether such words, with what the model made of them, say that more is to come. After an invitation to the user the reply may be over.</summary>
        public Func<string, bool> Promises { get; init; }

        /// <summary>What a listener who has heard nothing for <see cref="SilenceSeconds"/> is told while a conclusion waits, one after the other, in a language.
        /// Once all of it has been told it begins again, after twice as long a silence each time.</summary>
        public Func<string, IReadOnlyList<string>> StillThinking { get; init; }

        /// <summary>What is said before a function is called.</summary>
        public Func<string, string> CallNotice { get; init; }

        /// <summary>What a reply that may call a client's functions finds among them: with it the model says that it has something to think about. Such a
        /// reply is written without a thought until then, and is thought about from there on. Nobody else hears of it. Null: it is never thought about.</summary>
        public ToolFunction ThinkFunction { get; init; }

        /// <summary>What instructions that tell the model when to call its other functions say of that one, or null.</summary>
        public string ThinkRule { get; init; }

        /// <summary>A reply that goes on for more than this after its first sentence, in seconds of speech, and has called nothing explains something: it is
        /// thought about from there on too. (Ahead of a call a model says a sentence.)</summary>
        public double UnthoughtSeconds { get; init; }

        /// <summary>What takes a user at least so long to ask, is no matter of knowing: a reply to it that states what it concludes in its first sentence, and has
        /// called nothing, is thought about before that is said.</summary>
        public double LongTurnSeconds { get; init; }

        /// <summary>How much of a reply's first words says what it is about to do ("I'll put the three files in it"): no number in that is a conclusion. 0: none of
        /// them.</summary>
        public Func<string, int> Announces { get; init; }

        /// <summary>Whether a text puts numbers together ("327 times 48"), whose result it states next: a reply is thought about before it does, however short the
        /// question was. Null: its end may begin such a thing.</summary>
        public Func<string, bool?> WorksOut { get; init; }

        /// <summary>Whether a text states a number or a day of the week. An answer that does so in its first sentence may have worked it out without a word of that, however short the
        /// question was: its model is asked (<see cref="Judgement"/>) before the number is said. Null: its end may begin one.</summary>
        public Func<string, bool?> StatesNumber { get; init; }

        /// <summary>So sure the model has to be (<see cref="SpokenJudgement.Least"/>) for such a number to wait for a thought: most of them are right.</summary>
        public double LeastForNumber { get; init; }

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
