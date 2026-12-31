// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// The random numbers of one draw of a reply, one for every token id: a function of the seed, the number of the draw and the id alone.
    /// The draw takes the token whose log weight plus noise is the largest, which takes each token with exactly its share of the weights
    /// (the Gumbel-max rule: the noise is Gumbel distributed). Whoever knows the noise and about the weights therefore knows most draws before
    /// they are made: a drafter proposes under the noise of the draws its tokens will meet (<see cref="Speculative.DraftLattice.Under"/>), and
    /// is accepted where its distribution and the model's agree instead of where the model leaves no choice. What is drawn does not
    /// depend on it: the same seed gives the same reply with a drafter and without one.
    /// </summary>
    internal readonly struct DrawNoise
    {
        private const ulong Step = 0x9E3779B97F4A7C15;
        private readonly ulong _key;

        /// <param name="seed">The reply's.</param>
        /// <param name="draw">The number of the draw, counted from the reply's first.</param>
        public DrawNoise(ulong seed, long draw) => _key = Mix(seed + (ulong)draw * Step);

        /// <summary>The noise of token <paramref name="id"/>.</summary>
        public double Of(int id) => Gumbel(Mix(_key + ((ulong)(uint)id + 1) * Step));

        /// <summary>The noise of the tokens that a draw does not weigh one by one, together (<see cref="TokenSampler"/>).</summary>
        public double OfTheRest => Gumbel(Mix(_key));

        /// <summary>Where among them the draw falls, from 0 to 1.</summary>
        public double PlaceInTheRest => (Mix(~_key) >> 11) * (1.0 / (1UL << 53));

        /// <summary>SplitMix64's output function (Steele, Lea and Flood, 2014): of a counter it makes numbers that pass the usual tests.</summary>
        internal static ulong Mix(ulong z)
        {
            z += Step;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB;
            return z ^ (z >> 31);
        }

        // -log(-log u) with u the middle of one of 2^52 equal parts of 0 to 1: every one is a double below 1, so the noise is finite
        // (at most 36.8: what weighs less than e^-36.8 of the best token is not drawn, which is one draw in 10^16).
        internal static double Gumbel(ulong bits) => -Math.Log(-Math.Log(((bits >> 12) + 0.5) * (1.0 / (1UL << 52))));
    }

    /// <summary>The noise of the draws a sampler makes next, for a drafter that proposes their tokens, and the temperature they are made at.</summary>
    public readonly struct NextDraws
    {
        private readonly ulong _seed;
        private readonly long _first;

        internal NextDraws(ulong seed, long first, float temperature) => (_seed, _first, Temperature) = (seed, first, temperature);

        /// <summary>Above 0; 0 for draws without noise (greedy ones, or none known).</summary>
        public float Temperature { get; }

        /// <summary>Whether there is noise to propose under.</summary>
        public bool AreSampled => Temperature > 0f;

        /// <summary>The noise of the draw <paramref name="ahead"/> draws after the next one.</summary>
        internal DrawNoise After(int ahead) => new(_seed, _first + ahead);
    }
}
