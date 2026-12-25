// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Models
{
    /// <summary>
    /// A part of a vocabulary that a block drafter's head scores in place of all of it: the token ids [0, <see cref="Leading"/>)
    /// and [<see cref="TrailingFrom"/>, vocabulary). A family declares the parts its tokenizer's scripts fall into
    /// (<see cref="StandardDecoderModel.BlockDraftVocabularies"/>). The part's rows of the head, in id order, are the program's
    /// scores: row <c>r</c> stands for token <see cref="TokenAt"/>(r).
    /// </summary>
    /// <param name="Leading">Token ids [0, Leading) are in the part.</param>
    /// <param name="TrailingFrom">So are the ids from TrailingFrom up to the end of the vocabulary (its control tokens).</param>
    public readonly record struct DraftVocabularyPart(int Leading, int TrailingFrom)
    {
        public bool Holds(int token) => (uint)token < (uint)Leading || token >= TrailingFrom;

        /// <summary>Whether every one of <paramref name="tokens"/> is in the part.</summary>
        public bool Holds(ReadOnlySpan<int> tokens)
        {
            foreach (int token in tokens)
                if (!Holds(token)) return false;
            return true;
        }

        /// <summary>The part's rows of a head of <paramref name="vocabulary"/> tokens.</summary>
        public int Rows(int vocabulary) => Leading + (vocabulary - TrailingFrom);

        /// <summary>The token row <paramref name="row"/> of the part scores.</summary>
        public int TokenAt(int row) => row < Leading ? row : TrailingFrom + (row - Leading);

        /// <summary>Two runs of rows that leave some of <paramref name="vocabulary"/> out: what a head can skip.</summary>
        internal bool IsPartOf(int vocabulary) => Leading > 0 && Leading < TrailingFrom && TrailingFrom < vocabulary;
    }
}
