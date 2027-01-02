// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models.Audio;

namespace TensorSharp.Server.Realtime
{
    /// <summary>What the user says in a clip, as far as it has been written down (<see cref="IRealtimeModel.WriteAlong"/>).</summary>
    internal interface ISpokenWords
    {
        /// <summary>It was written down from its beginning, rather than from where an earlier one of the same turn had come to.</summary>
        bool IsWhole { get; }

        /// <summary>It as it comes, from the turn's beginning.</summary>
        IAsyncEnumerable<string> ReadAsync(CancellationToken cancellationToken);

        /// <summary>Its beginning as it will stay, if the clip is one of a turn that goes on.</summary>
        string Certain { get; }

        /// <summary>... and how much of it that is, from 0 to 1.</summary>
        double Share { get; }

        /// <summary>Nobody wants any more of it.</summary>
        void Stop();
    }

    /// <summary>
    /// What is said in a clip, as it is being written down. Of a turn that goes on this is done again and again, each time of more of it: what is certain of it stays as
    /// it is, and the next goes on from there.
    /// </summary>
    internal sealed class SpokenWords : ISpokenWords
    {
        /// <summary>A token stays that is so likely, or that two in a row have in common where it is so likely in the second, or that this many have, however likely: the model wavers
        /// between two words that sound alike, or between a comma and none, and what follows would wait for it until the user has ended. (Of 146 recorded questions that
        /// were written down anew after every 0.6 s more of them, 7 had another word in the end, 8 a number in another writing, and 8 another mark or capital. With all that two in a
        /// row had in common, however likely, 12 had another word. Without the last rule it was 4, but of every fifth turn of 4 s or more the larger part had to wait.)</summary>
        internal const double Sure = 0.8, SureTwice = 0.6;
        internal const int Often = 3;

        private readonly List<WrittenToken> _tokens = new();

        /// <summary>The tokens of the one before it, each with the number of those in a row that had it there, and all before it.</summary>
        private readonly (int Token, int Times)[] _before = Array.Empty<(int, int)>();

        private readonly StringBuilder _text = new();
        private readonly CancellationTokenSource _stop = new();
        private TaskCompletionSource _more = new(TaskCreationOptions.RunContinuationsAsynchronously);

        /// <param name="language">The language the model is told it is in, or null.</param>
        /// <param name="earlier">What was written down of the same turn before, which is stopped, or null.</param>
        /// <param name="write">Writes down what the clip says after some tokens.</param>
        public SpokenWords(string? language, SpokenWords? earlier, CancellationToken ending,
            Func<IReadOnlyList<int>, CancellationToken, IAsyncEnumerable<WrittenToken>> write)
        {
            Language = language;
            CancellationToken stopped = _stop.Token;
            if (earlier != null)
            {
                bool whole = earlier.Words.IsCompletedSuccessfully;
                earlier.Stop();
                lock (earlier._tokens)
                {
                    int certain = earlier.Stays();
                    _tokens.AddRange(earlier._tokens.Take(certain));
                    // (One that was stopped before it came to anything else says no more than the one before it.)
                    _before = !whole && certain == earlier._tokens.Count ? earlier._before : earlier._tokens.Zip(earlier.Times(), (token, times) => (token.Token, times)).ToArray();
                }
                foreach (WrittenToken token in _tokens) _text.Append(token.Text);
            }
            int[] begins = _tokens.Select(token => token.Token).ToArray();
            IsWhole = begins.Length == 0;
            // (A conversation has many of these.)
            CancellationTokenRegistration ends = ending.Register(Stop);
            Words = Task.Run(async () =>
            {
                try
                {
                    await foreach (WrittenToken token in write(begins, stopped).ConfigureAwait(false)) Add(token);
                }
                finally { ends.Unregister(); }
                lock (_tokens) return _text.ToString().Trim();
            });
            // (Perhaps nobody asks for it.)
            _ = Words.ContinueWith(static failed => failed.Exception, CancellationToken.None, TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }

        public string? Language { get; }

        /// <summary>All of it.</summary>
        public Task<string> Words { get; }

        public bool IsWhole { get; }

        public string Certain
        {
            get { lock (_tokens) return string.Concat(_tokens.Take(Stays()).Select(token => token.Text)); }
        }

        public double Share
        {
            get { lock (_tokens) return _tokens.Count == 0 ? 0 : Stays() / (double)_tokens.Count; }
        }

        public void Stop() => _stop.Cancel();

        /// <summary>How many of its tokens stay: as many from its beginning as the model is sure of. The last one may be half a word, and stays only where the one before it
        /// has the same. They end with a whole word: a mark there may only stand for the end of the clip, and a character may take more than one token.</summary>
        private int Stays()
        {
            int n = 0;
            foreach (int times in Times())
            {
                double likely = _tokens[n].Probability;
                if (!(times > 1 && likely >= SureTwice) && !(n < _tokens.Count - 1 && (likely >= Sure || times >= Often))) break;
                n++;
            }
            while (n > 0 && (!_tokens[n - 1].Text.Any(char.IsLetterOrDigit) || n < _tokens.Count && IsOneWord(_tokens[n - 1].Text, _tokens[n].Text))) n--;
            return n;
        }

        /// <summary>For each of its tokens, how many in a row had it there, and all before it, this one counted.</summary>
        private IEnumerable<int> Times()
        {
            bool again = true;
            for (int i = 0; i < _tokens.Count; i++)
            {
                again &= i < _before.Length && _tokens[i].Token == _before[i].Token;
                yield return again ? _before[i].Times + 1 : 1;
            }
        }

        /// <summary>A word goes on from one token to the next (one without text is a part of a character). The writings that set no words apart come after all others in
        /// Unicode, but for the Korean one.</summary>
        private static bool IsOneWord(string token, string next) => IsWithin(token[^1]) && (next.Length == 0 || IsWithin(next[0]));

        private static bool IsWithin(char c) => c is < '\u2e80' or >= '\uac00' and <= '\ud7a3'
            && (char.IsLetterOrDigit(c) || c is '\'' or '\u2019' || char.GetUnicodeCategory(c) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark);

        private void Add(WrittenToken token)
        {
            TaskCompletionSource more;
            lock (_tokens)
            {
                _tokens.Add(token);
                _text.Append(token.Text);
                (more, _more) = (_more, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
            }
            more.SetResult();
        }

        /// <summary>It as it comes, from its beginning.</summary>
        public async IAsyncEnumerable<string> ReadAsync([EnumeratorCancellation] CancellationToken cancellationToken)
        {
            for (int read = 0; ;)
            {
                bool whole = Words.IsCompleted;     // (before the look at what there is)
                string piece;
                Task more;
                lock (_tokens) (piece, more) = (_text.ToString(read, _text.Length - read), _more.Task);
                read += piece.Length;
                if (piece.Length > 0) yield return piece;
                else if (!whole) await Task.WhenAny(more, Words).WaitAsync(cancellationToken).ConfigureAwait(false);
                else
                {
                    await Words.ConfigureAwait(false);
                    yield break;
                }
            }
        }
    }
}
