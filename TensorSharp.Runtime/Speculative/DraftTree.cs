// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>
    /// What a block drafter's pass knows of its block, not only the chain it would propose: every position's candidates, each
    /// one's own score, and what it scores after each candidate of the position before. A candidate's chance after a given
    /// predecessor is the softmax of the two over its position. <see cref="DraftTree"/> grows proposals out of it.
    /// </summary>
    public sealed class DraftLattice
    {
        private readonly int[] _candidates;
        private readonly float[] _unary;
        private readonly float[]? _first, _transitions;
        // Under the noise of a reply's draws (Under): each candidate's, [positions x width], and what a score counts for.
        private readonly float[]? _noise;
        private readonly float _scoreWeight;

        /// <param name="positions">The block's positions; position 0 follows the anchor.</param>
        /// <param name="width">Candidates a position.</param>
        /// <param name="candidates">Their tokens, [positions x width].</param>
        /// <param name="unary">Their own scores, [positions x width].</param>
        /// <param name="first">What each candidate of position 0 scores after the anchor, [width]; null: nothing.</param>
        /// <param name="transitions">What each candidate of the later positions scores after each one before it,
        /// [positions - 1, predecessor, candidate]; null: the positions are independent of each other.</param>
        public DraftLattice(int positions, int width, int[] candidates, float[] unary, float[]? first, float[]? transitions)
        {
            ArgumentNullException.ThrowIfNull(candidates);
            ArgumentNullException.ThrowIfNull(unary);
            if (positions < 1 || width < 1 || candidates.Length < positions * width || unary.Length < positions * width
                || first != null && first.Length < width || transitions != null && transitions.Length < (positions - 1) * width * width)
                throw new ArgumentException($"A lattice of {positions} x {width} candidates does not fit its arrays.");
            (Positions, Width) = (positions, width);
            (_candidates, _unary, _first, _transitions) = (candidates, unary, first, transitions);
        }

        private DraftLattice(DraftLattice of, float[] noise, float scoreWeight)
            : this(of.Positions, of.Width, of._candidates, of._unary, of._first, of._transitions)
            => (_noise, _scoreWeight) = (noise, scoreWeight);

        /// <summary>The block's positions.</summary>
        public int Positions { get; }

        /// <summary>Candidates a position.</summary>
        public int Width { get; }

        /// <summary>The token of candidate <paramref name="index"/> of <paramref name="position"/>.</summary>
        public int Token(int position, int index) => _candidates[position * Width + index];

        /// <summary>Every candidate's chance at <paramref name="position"/>, after candidate <paramref name="previous"/> of the
        /// position before it (position 0 follows the anchor, whatever <paramref name="previous"/> says).</summary>
        public void Chances(int position, int previous, Span<float> into)
        {
            int k = Width;
            ReadOnlySpan<float> own = _unary.AsSpan(position * k, k);
            ReadOnlySpan<float> after = position == 0
                ? _first == null ? default : _first.AsSpan(0, k)
                : _transitions == null ? default : _transitions.AsSpan(((position - 1) * k + previous) * k, k);
            float top = float.NegativeInfinity;
            for (int c = 0; c < k; c++)
            {
                float score = own[c] + (after.IsEmpty ? 0f : after[c]);
                if (_noise != null) score = score * _scoreWeight + _noise[position * k + c];
                into[c] = score;
                if (score > top) top = score;
            }
            double sum = 0;
            for (int c = 0; c < k; c++)
            {
                into[c] = MathF.Exp(into[c] - top);
                sum += into[c];
            }
            for (int c = 0; c < k; c++) into[c] = (float)(into[c] / sum);
        }

        // What a score at the draws' temperature and the noise of its token count for (Under), from the draws of 24 replies of Mistral 5,
        // Muse-Glimmer 1.5 and Qwen4 with their DFlash2 drafters: the likeliest pairs were 1.08 and 0.37, 0.70 and 0.44, 0.69 and 0.31.
        private const float ScoreWeight = 0.85f, NoiseWeight = 0.4f;

        /// <summary>
        /// The lattice under the reply's next <paramref name="draws"/>. A draw takes the token whose log weight plus noise is the largest
        /// (<see cref="DrawNoise"/>), so a drafter with the target's own distribution would know the token that will be drawn, and one that
        /// is near it guesses better with the noise than without: a candidate's chance is the softmax of its score at the draws' temperature
        /// and of its noise, by <paramref name="scoreWeight"/> and <paramref name="noiseWeight"/>. Itself where the draws are greedy.
        /// </summary>
        public DraftLattice Under(in NextDraws draws, float scoreWeight = ScoreWeight, float noiseWeight = NoiseWeight)
        {
            if (!draws.AreSampled) return this;
            var noise = new float[Positions * Width];
            for (int e = 0; e < Positions; e++)
            {
                DrawNoise draw = draws.After(e);
                for (int i = e * Width; i < (e + 1) * Width; i++) noise[i] = noiseWeight * (float)draw.Of(_candidates[i]);
            }
            return new DraftLattice(this, noise, scoreWeight / draws.Temperature);
        }

        /// <summary>The first largest of <paramref name="chances"/>, as the drafter's own walk picks.</summary>
        internal static int Best(ReadOnlySpan<float> chances)
        {
            int best = 0;
            for (int c = 1; c < chances.Length; c++)
                if (chances[c] > chances[best]) best = c;
            return best;
        }

        /// <summary>The chain the drafter itself proposes: at each position the likeliest candidate after the one before it, with
        /// that chance. Fills both spans' first positions and returns how many.</summary>
        public int Chain(Span<int> tokens, Span<float> confidence)
        {
            int n = Math.Min(Positions, Math.Min(tokens.Length, confidence.Length));
            Span<float> chances = Width <= 64 ? stackalloc float[Width] : new float[Width];
            int at = 0;
            for (int e = 0; e < n; e++)
            {
                Chances(e, at, chances);
                at = Best(chances);
                tokens[e] = Token(e, at);
                confidence[e] = chances[at];
            }
            return n;
        }
    }

    /// <summary>
    /// Proposals that branch: rows of one verify window, each following the anchor (row 0) or another proposal. A chain bets the
    /// window on one continuation; where its next token is in doubt, the second candidate of an early position is likelier to be
    /// reached than the chain's sixth. The tree takes the rows likeliest to be reached, whichever they follow, and the target
    /// computes each from its own ancestors alone (the window's rows that are no ancestor of a row are masked from it), so every
    /// token is still drawn from a row of the target that saw exactly the text before it.
    ///
    /// Grown likeliest first (<see cref="Grow"/>): the rows of any smaller window are the first of a larger one, and a window's
    /// expected accepted tokens are the sum of its rows' chances to be reached, which is what the measured-cost policy weighs
    /// against the window's price. <see cref="Keep"/> then cuts it to the window and puts its main chain first: from the anchor on
    /// the likeliest child of each, in the rows right after it, where a chain's drafts are. A reply that follows the main chain
    /// leaves the target's cache as a chain's verify does.
    /// </summary>
    public sealed class DraftTree
    {
        /// <summary>The most proposals after one row: a fifth candidate is hardly ever among the likeliest rows.</summary>
        public const int Children = 4;

        private struct Node
        {
            public int Token, Parent, Depth, Rank;
            public float Confidence;
            public double Reach;
        }

        private readonly List<Node> _nodes = new();
        private readonly PriorityQueue<(Node Node, int Candidate), (double, int)> _open = new();
        private int[] _row = Array.Empty<int>();

        /// <summary>The proposals; the first is verified in row 1.</summary>
        public int Count => _nodes.Count;

        /// <summary>The proposal's token.</summary>
        public int Token(int node) => _nodes[node].Token;

        /// <summary>The row the proposal follows: 0 the anchor, i + 1 proposal i.</summary>
        public int Parent(int node) => _nodes[node].Parent;

        /// <summary>How many tokens after the anchor the proposal stands: 1 for one that follows it.</summary>
        public int Depth(int node) => _nodes[node].Depth;

        /// <summary>Its place among the candidates after its parent, the likeliest 0.</summary>
        public int Rank(int node) => _nodes[node].Rank;

        /// <summary>The drafter's own chance for it after its parent.</summary>
        public float Confidence(int node) => _nodes[node].Confidence;

        /// <summary>The chance that the reply gets to it, as it was estimated when the tree grew.</summary>
        public double Reach(int node) => _nodes[node].Reach;

        /// <summary>Whether some proposal does not follow the row before it.</summary>
        public bool Branches
        {
            get
            {
                for (int i = 0; i < _nodes.Count; i++)
                    if (_nodes[i].Parent != i) return true;
                return false;
            }
        }

        public void Clear() => _nodes.Clear();

        /// <summary>
        /// Grows the tree of the <paramref name="count"/> proposals likeliest to be reached, none deeper than
        /// <paramref name="depth"/> tokens after the anchor. <paramref name="chance"/> is the measured chance that a proposal is
        /// accepted once its parent was: by the drafter's own chance, the depth (from 1) and the rank. Equal chances go in the
        /// order they were met, so one lattice always makes one tree.
        /// </summary>
        public void Grow(DraftLattice lattice, int count, int depth, Func<float, int, int, double> chance)
        {
            ArgumentNullException.ThrowIfNull(lattice);
            ArgumentNullException.ThrowIfNull(chance);
            _nodes.Clear();
            _open.Clear();
            int k = lattice.Width, deepest = Math.Min(depth, lattice.Positions), met = 0;
            float[] chances = new float[k];
            Open(parent: 0, above: 0, previous: 0, reach: 1.0);
            while (_nodes.Count < count && _open.TryDequeue(out (Node Node, int Candidate) next, out _))
            {
                _nodes.Add(next.Node);
                Open(_nodes.Count, next.Node.Depth, next.Candidate, next.Node.Reach);
            }

            // The likeliest candidates after a row, each with its chance to be reached.
            void Open(int parent, int above, int previous, double reach)
            {
                if (above >= deepest) return;
                lattice.Chances(above, previous, chances);
                for (int rank = 0; rank < Children && rank < k; rank++)
                {
                    int best = DraftLattice.Best(chances);
                    float own = chances[best];
                    if (own < 0) break;
                    chances[best] = -1f;   // taken
                    double p = reach * Math.Clamp(chance(own, above + 1, rank), 0.0, 1.0);
                    _open.Enqueue((new Node
                    {
                        Token = lattice.Token(above, best), Parent = parent, Depth = above + 1, Rank = rank, Confidence = own, Reach = p,
                    }, best), (-p, met++));
                }
            }
        }

        /// <summary>A chain of <paramref name="tokens"/> (tests, and a proposal that has no lattice in a step of trees).</summary>
        internal void SetChain(IReadOnlyList<int> tokens)
        {
            _nodes.Clear();
            for (int i = 0; i < tokens.Count; i++)
                _nodes.Add(new Node { Token = tokens[i], Parent = i, Depth = i + 1, Confidence = float.NaN, Reach = 1.0 });
        }

        /// <summary>Adds a proposal of <paramref name="token"/> after row <paramref name="parent"/> (tests).</summary>
        internal int Add(int token, int parent, float confidence = 0.5f, int rank = 0)
        {
            if ((uint)parent > (uint)_nodes.Count) throw new ArgumentOutOfRangeException(nameof(parent));
            _nodes.Add(new Node
            {
                Token = token, Parent = parent, Depth = parent == 0 ? 1 : _nodes[parent - 1].Depth + 1, Rank = rank, Confidence = confidence, Reach = 1.0,
            });
            return _nodes.Count;
        }

        /// <summary>Cuts the tree, as it grew, to its first <paramref name="count"/> proposals and orders them for the window: the
        /// main chain in the rows right after the anchor, the others behind it, each still behind what it follows.</summary>
        public void Keep(int count)
        {
            if (count < _nodes.Count) _nodes.RemoveRange(Math.Max(0, count), _nodes.Count - Math.Max(0, count));
            int n = _nodes.Count;
            if (n == 0) return;
            if (_row.Length < n + 1) _row = new int[n + 1];
            Array.Fill(_row, 0, 0, n + 1);
            // The first proposal that grew after a row is its likeliest child.
            int placed = 0;
            for (int i = 0, end = 0; i < n; i++)
                if (_nodes[i].Parent == end)
                {
                    end = i + 1;
                    _row[end] = ++placed;
                }
            if (placed == n) return;
            for (int i = 0; i < n; i++)
                if (_row[i + 1] == 0) _row[i + 1] = ++placed;
            var ordered = new Node[n];
            for (int i = 0; i < n; i++)
            {
                Node node = _nodes[i];
                node.Parent = node.Parent == 0 ? 0 : _row[node.Parent];
                ordered[_row[i + 1] - 1] = node;
            }
            _nodes.Clear();
            _nodes.AddRange(ordered);
        }

        /// <summary>Takes out every proposal <paramref name="stays"/> refuses, with all that follow it; what stays keeps its order.</summary>
        public void Prune(Func<int, bool> stays)
        {
            ArgumentNullException.ThrowIfNull(stays);
            int n = _nodes.Count;
            if (_row.Length < n + 1) _row = new int[n + 1];
            _row[0] = 0;
            bool all = true;
            int placed = 0;
            for (int i = 0; i < n; i++)
            {
                int parent = _nodes[i].Parent;
                bool kept = (parent == 0 || _row[parent] > 0) && stays(i);
                _row[i + 1] = kept ? ++placed : -1;
                all &= kept;
            }
            if (all) return;
            int to = 0;
            for (int i = 0; i < n; i++)
            {
                if (_row[i + 1] < 0) continue;
                Node node = _nodes[i];
                if (node.Parent != 0) node.Parent = _row[node.Parent];
                _nodes[to++] = node;
            }
            _nodes.RemoveRange(to, n - to);
        }

        /// <summary>The row of the proposal of <paramref name="token"/> after <paramref name="row"/>, or -1.</summary>
        public int Follow(int row, int token)
        {
            for (int i = row; i < _nodes.Count; i++)   // (a proposal stands behind what it follows)
                if (_nodes[i].Parent == row && _nodes[i].Token == token) return i + 1;
            return -1;
        }

        /// <summary>The tokens from the first after the anchor to proposal <paramref name="node"/>.</summary>
        public int[] PathTo(int node)
        {
            var tokens = new int[_nodes[node].Depth];
            for (int at = node + 1; at > 0; at = _nodes[at - 1].Parent) tokens[_nodes[at - 1].Depth - 1] = _nodes[at - 1].Token;
            return tokens;
        }
    }
}
