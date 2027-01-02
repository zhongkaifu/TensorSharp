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
    /// <summary>What a model wrote down of a clip of speech, and how likely those words were to it (the natural logarithm).</summary>
    public readonly record struct SpeechWriting(string Words, double LogLikelihood);

    /// <summary>One token of what a model writes down of a clip of speech, the text that it completes, and how likely it was to the model (0 to 1).</summary>
    public readonly record struct WrittenToken(int Token, string Text, double Probability);

    /// <summary>
    /// The step driver of a request that writes down a clip of speech for a caller that asks for it in several ways at once and keeps
    /// the likeliest words. It takes the likeliest token at each step and adds up how likely they were: a sum that only falls, so
    /// that a request ends as soon as one that is done was likelier.
    /// </summary>
    public sealed class SpeechWritingDriver : ISequenceStepDriver
    {
        /// <summary>The requests about one clip. The engine drives them all on its thread.</summary>
        public sealed class Contest
        {
            internal double Best = double.NegativeInfinity;

            /// <param name="margin">Words that are this much less likely than others are still written to their end.</param>
            public Contest(double margin) => Margin = margin;

            internal double Margin { get; }
        }

        private readonly Contest _contest;
        private readonly Predicate<int> _ends;
        private readonly Action<int, double> _written;
        private readonly List<int> _tokens = new();
        private bool _over;

        /// <param name="ends">The tokens that end what the model writes.</param>
        /// <param name="written">Is told each token and how likely it was (0 to 1), on the engine's thread, or null.</param>
        public SpeechWritingDriver(Contest contest, Predicate<int> ends, Action<int, double> written = null)
        {
            _contest = contest ?? throw new ArgumentNullException(nameof(contest));
            _ends = ends ?? throw new ArgumentNullException(nameof(ends));
            _written = written;
        }

        /// <summary>What was written, without the token that ended it.</summary>
        public List<int> Tokens => _tokens;

        /// <summary>How likely it was, its end with it.</summary>
        public double LogLikelihood { get; private set; }

        /// <summary>The model wrote to its end, rather than to the request's or until another one was likelier.</summary>
        public bool IsWhole { get; private set; }

        public bool NextNeedsLogits => !_over;

        public bool NextNeedsHidden => false;

        public DriverSlot Next(float[] logits, float[] hidden, Func<int> drawToken)
        {
            if (_over) return DriverSlot.Stop();
            float largest = float.NegativeInfinity;
            foreach (float value in logits) largest = Math.Max(largest, value);
            double all = Math.Log(TokenSampler.SumOfExp(logits, largest));
            int token = drawToken();
            double likely = logits[token] - largest - all;
            LogLikelihood += likely;
            if (_ends(token))
            {
                _over = IsWhole = true;
                _contest.Best = Math.Max(_contest.Best, LogLikelihood);
                return DriverSlot.Stop();
            }
            _tokens.Add(token);
            _written?.Invoke(token, Math.Exp(likely));
            if (LogLikelihood + _contest.Margin < _contest.Best)
            {
                _over = true;
                return DriverSlot.Stop();
            }
            return DriverSlot.Text(token);
        }

        public void Dispose() => _over = true;
    }
}
