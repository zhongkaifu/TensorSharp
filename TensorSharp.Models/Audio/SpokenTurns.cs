// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models.Audio
{
    /// <summary>
    /// A model that takes part in a live spoken conversation: from what it hears it judges whether its user has finished
    /// speaking, so a host need not wait for a fixed silence (Sophon-Realtime was trained to). The question is a prompt of its
    /// own about the user's speech so far; its answer is read from the first token's logits.
    /// </summary>
    public interface ISpokenTurnModel
    {
        /// <summary>The model can be asked now (its audio encoder is loaded).</summary>
        bool JudgesSpokenTurns { get; }

        /// <summary>When to ask, and what to make of the answers.</summary>
        SpokenTurnPolicy SpokenTurnPolicy { get; }

        /// <summary>The question about a clip of the user's speech, after the assistant said <paramref name="lastReply"/>
        /// (null or empty: nothing yet), in <paramref name="language"/> (a code; null: the model's default).</summary>
        SpokenTurnQuestion AskAboutSpokenTurn(string language, string lastReply);

        /// <summary>In a later turn's prompt the model hears its own spoken replies again, as audio, rather than reading them.</summary>
        bool HearsItsOwnReplies { get; }

        /// <summary>What a reply that the user cut short ends with in a later turn's prompt.</summary>
        string InterruptedReplyMark { get; }
    }

    /// <summary>How likely each state of the user's turn is (they add up to 1).</summary>
    public readonly record struct SpokenTurnState(float Finished, float Unfinished, float Backchannel, float Hesitating);

    /// <summary>When a host asks a model about the user's turn while the user is silent, and what the answers mean.</summary>
    public sealed record SpokenTurnPolicy
    {
        /// <summary>The questions: after so much silence, and how likely the turn must then be finished to be taken as such.</summary>
        public IReadOnlyList<SpokenTurnCheck> Checks { get; init; } = Array.Empty<SpokenTurnCheck>();

        /// <summary>After this much silence the turn is over whatever the model says.</summary>
        public double LongestSilenceSeconds { get; init; } = 2.0;

        /// <summary>A short utterance over the assistant's speech that is at least this likely a back-channel, and likelier that
        /// than a finished turn, does not take the turn: the reply it cut goes on.</summary>
        public float Backchannel { get; init; } = 0.5f;

        /// <summary>The conversation the model was tuned with: this many turns at most (0: no limit) ...</summary>
        public int HistoryTurns { get; init; }

        /// <summary>... and this much of the user's speech in them (0: no limit).</summary>
        public double HistorySpeechSeconds { get; init; }
    }

    /// <summary>One question of <see cref="SpokenTurnPolicy.Checks"/>.</summary>
    public readonly record struct SpokenTurnCheck(double SilenceSeconds, float Finished);

    /// <summary>A multiple-choice question about the user's turn: one user message whose text holds the clip's placeholder, answered
    /// by a letter.</summary>
    public sealed class SpokenTurnQuestion
    {
        private readonly IReadOnlyList<int[]> _letters;
        private readonly IReadOnlyList<int> _states;

        /// <param name="text">The user message.</param>
        /// <param name="letters">The tokens that spell each option's letter, in the order the options are listed.</param>
        /// <param name="states">What each option says: 0 finished, 1 unfinished, 2 back-channel, 3 hesitating.</param>
        public SpokenTurnQuestion(string text, IReadOnlyList<int[]> letters, IReadOnlyList<int> states)
        {
            Text = text ?? throw new ArgumentNullException(nameof(text));
            _letters = letters ?? throw new ArgumentNullException(nameof(letters));
            _states = states ?? throw new ArgumentNullException(nameof(states));
            if (letters.Count != 4 || states.Count != 4) throw new ArgumentException("one letter for each of the four states", nameof(letters));
        }

        /// <summary>The user message that asks.</summary>
        public string Text { get; }

        /// <summary>The answer in the prompt's last logits: the letters' probabilities among themselves.</summary>
        public SpokenTurnState Read(ReadOnlySpan<float> logits)
        {
            Span<double> best = stackalloc double[4];
            double top = double.NegativeInfinity, sum = 0;
            for (int option = 0; option < 4; option++)
            {
                float most = float.NegativeInfinity;
                foreach (int token in _letters[option]) most = Math.Max(most, logits[token]);
                best[_states[option]] = most;
                top = Math.Max(top, most);
            }
            foreach (ref double value in best)
            {
                value = Math.Exp(value - top);
                sum += value;
            }
            return new SpokenTurnState((float)(best[0] / sum), (float)(best[1] / sum), (float)(best[2] / sum), (float)(best[3] / sum));
        }

        /// <summary>The tokens of <paramref name="tokenizer"/> that spell each of the letters A to D, whatever white space is
        /// around it.</summary>
        public static int[][] LetterTokens(ITokenizer tokenizer)
        {
            ArgumentNullException.ThrowIfNull(tokenizer);
            var found = new List<int>[4];
            for (int i = 0; i < found.Length; i++) found[i] = new List<int>();
            var bytes = new List<byte>();
            for (int token = 0; token < tokenizer.VocabSize; token++)
            {
                // A letter with a little white space: longer spellings cannot be one.
                if (tokenizer.Vocab[token] is not { Length: > 0 and <= 8 }) continue;
                bytes.Clear();
                tokenizer.AppendTokenBytes(token, bytes);
                int letter = -1, letters = 0;
                foreach (byte b in bytes)
                {
                    if (b is (byte)' ' or (byte)'\t' or (byte)'\n' or (byte)'\r') continue;
                    letters++;
                    letter = b - 'A';
                }
                if (letters == 1 && letter is >= 0 and < 4) found[letter].Add(token);
            }
            var tokens = new int[4][];
            for (int i = 0; i < tokens.Length; i++)
            {
                if (found[i].Count == 0) throw new NotSupportedException($"the vocabulary has no token for the letter {(char)('A' + i)}");
                tokens[i] = found[i].ToArray();
            }
            return tokens;
        }
    }

    /// <summary>The step driver of a request that only asks: it reads the answer from the prompt's last logits and ends the
    /// request there, before anything is decoded.</summary>
    public sealed class SpokenTurnDriver : ISequenceStepDriver
    {
        private readonly SpokenTurnQuestion _question;

        public SpokenTurnDriver(SpokenTurnQuestion question) => _question = question ?? throw new ArgumentNullException(nameof(question));

        /// <summary>The answer, once the request has ended; null before.</summary>
        public SpokenTurnState? Answer { get; private set; }

        public bool NextNeedsLogits => Answer == null;

        public bool NextNeedsHidden => false;

        public DriverSlot Next(float[] logits, float[] hidden, Func<int> drawToken)
        {
            Answer ??= _question.Read(logits);
            return DriverSlot.Stop();
        }

        public void Dispose()
        {
        }
    }
}
