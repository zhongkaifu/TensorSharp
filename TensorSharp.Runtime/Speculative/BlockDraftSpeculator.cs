// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Collections.Generic;

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>
    /// Block speculation through a semi-autoregressive drafter that proposes a
    /// WHOLE window in one pass, with a confidence head scoring each position:
    /// DeepSeek V4's DSpark, Muse-Glimmer's DFlash (block diffusion). One
    /// drafter pass per decode step instead of K, which is what makes a large
    /// drafter affordable next to a sparse-MoE trunk.
    ///
    /// The gate is CUMULATIVE rather than per-position, and that is not a
    /// detail: draft position i only pays off when the whole prefix before it
    /// is also accepted, so the PRODUCT of the per-position acceptance
    /// probabilities is the expected value of adding it, and
    /// <see cref="MinDraftProb"/> is the point where that value stops covering
    /// the extra verify row. Per-position gating - what the reference runtimes
    /// do - keeps positions whose prefix has already gone unlikely.
    /// </summary>
    public sealed class BlockDraftSpeculator : ISpeculator
    {
        /// <summary>
        /// Default gate for a BLOCK drafter. It thresholds a different quantity to
        /// <see cref="DraftHeadSpeculator.DefaultGate"/>:
        /// different quantity: the CUMULATIVE prefix probability (the product of
        /// the confidence head's per-position estimates), which decays with every
        /// position. 0.35 is the break-even point where an extra verify row stops
        /// paying for itself on a sparse-MoE trunk; a per-token-sized 0.75 here
        /// truncates almost every block to nothing.
        /// </summary>
        public const float DefaultGate = 0.35f;

        private readonly IDraftHead _head;
        internal IDraftHead HeadIdentity => _head;
        private readonly int[] _blockTokens;
        private readonly float[] _blockConf;

        public BlockDraftSpeculator(IDraftHead head, int blockSize, int maxDraftTokens)
        {
            _head = head ?? throw new ArgumentNullException(nameof(head));
            if (blockSize < 1)
                throw new ArgumentOutOfRangeException(nameof(blockSize));
            if (maxDraftTokens < 1)
                throw new ArgumentOutOfRangeException(nameof(maxDraftTokens));
            BlockSize = blockSize;
            // A block drafter's window can never exceed the block it was trained
            // to emit.
            MaxDraftTokens = Math.Min(maxDraftTokens, blockSize);
            _blockTokens = new int[blockSize];
            _blockConf = new float[blockSize];
        }

        /// <summary>Tokens the drafter was trained to emit per pass.</summary>
        public int BlockSize { get; }

        public string Name => SpeculatorRegistry.Block;

        /// <summary>
        /// A block drafter reads its own sliding KV ring, which is refilled by the
        /// freshly forwarded suffix and by every token the trunk commits, so an adopted
        /// prefix costs it a shorter drafting context for the first block or two and
        /// nothing after that. Refusing to arm here is what made DFlash look useless
        /// from a chat's second turn onward.
        /// </summary>
        public bool CanArmAfterPrefixReuse => true;

        public string Describe() => $"block({BlockSize})";

        public int MaxDraftTokens { get; }

        public float MinDraftProb { get; set; } = DefaultGate;

        public float DefaultMinDraftProb => DefaultGate;

        public bool NeedsHiddenState => true;

        public bool HandlesOwnPrefill => _head.DraftSelfCatchUp;

        public int PrefillContextRows => _head.DraftContextRows;

        /// <summary>The ring a block drafter attends over is the prompt's feature rows: drafted from a plain prefill,
        /// the first answer had only its own tokens as context (Qwen3.8-Flash-Next DFlash2 on ggml_metal: a 24-token
        /// short-chat answer decoded at 13 tok/s, with most steps plain).</summary>
        public bool ConditionsOnPrompt => true;

        public bool TryTakeHeldCarry(int position, float[] carry) => _head.TryTakeHeldCarry(position, carry);

        public int Propose(in DraftContext ctx, List<int> draftOut)
        {
            int[] tokens = _blockTokens;
            float[] conf = _blockConf;
            // A head whose block fits the verify window (IDraftHead.DraftBlockFitsWindow) drafts only what a window can verify:
            // a causal block this step's cap, one that attends both ways the window every step takes (the gate below keeps
            // what this step can verify). The head sizes its block off the buffers.
            int w = !_head.DraftBlockFitsWindow ? 0 : _head.DraftBlockIsCausal ? ctx.MaxTokens : MaxDraftTokens;
            if (ctx.MaxTokens > 0 && w > 0 && w < _blockTokens.Length)
            {
                _narrowTokens ??= new int[_blockTokens.Length][];
                _narrowConf ??= new float[_blockTokens.Length][];
                tokens = _narrowTokens[w] ??= new int[w];
                conf = _narrowConf[w] ??= new float[w];
            }
            int n = DraftBlock(ctx, tokens, conf);
            return SelectDrafts(tokens, conf, n, ctx.MaxTokens, draftOut);
        }

        /// <summary>One pass of the head, as wide as the buffers: its own chain or, for a reply that samples, the chain under the noise of the
        /// draws that will meet it (<see cref="DraftContext.Draws"/>) where the head hands over its lattice.</summary>
        private int DraftBlock(in DraftContext ctx, int[] tokens, float[] conf)
        {
            DraftLattice? lattice = ctx.Draws.AreSampled
                ? _head.DraftBlockLattice(ctx.LastToken, ctx.CarryHidden, ctx.Position, tokens.Length)?.Under(ctx.Draws) : null;
            return lattice?.Chain(tokens, conf) ?? _head.DraftBlock(ctx.LastToken, ctx.CarryHidden, ctx.Position, tokens, conf);
        }

        private int[][]? _narrowTokens;
        private float[][]? _narrowConf;

        /// <summary>The whole block: what one pass makes.</summary>
        public int ScoredDraftCapacity => BlockSize;

        /// <summary>Whether the head drafts a block as wide as it is asked for (<see cref="IDraftHead.DraftBlockFitsWindow"/>),
        /// so that the width asked for changes what the pass costs.</summary>
        public bool DraftsToWindow => _head.DraftBlockFitsWindow;

        /// <summary>
        /// The block before the gate, each proposal with its confidence. A head whose block fits the verify window
        /// (<see cref="IDraftHead.DraftBlockFitsWindow"/>) drafts <see cref="DraftContext.MaxTokens"/> wide, the width the
        /// caller planned for this step; any other drafts its whole block and hands over the first of it.
        /// </summary>
        public int ProposeScored(in DraftContext ctx, List<int> draftOut, List<float> confidenceOut)
        {
            int[] tokens = _blockTokens;
            float[] conf = _blockConf;
            int w = _head.DraftBlockFitsWindow ? ctx.MaxTokens : 0;
            if (w > 0 && w < _blockTokens.Length)
            {
                _narrowTokens ??= new int[_blockTokens.Length][];
                _narrowConf ??= new float[_blockTokens.Length][];
                tokens = _narrowTokens[w] ??= new int[w];
                conf = _narrowConf[w] ??= new float[w];
            }
            int n = Math.Min(DraftBlock(ctx, tokens, conf), tokens.Length);
            return TakeScored(tokens, conf, n, ctx.MaxTokens, draftOut, confidenceOut);
        }

        /// <summary>
        /// What the block's pass knows of its positions (<see cref="IDraftHead.DraftBlockLattice"/>), for a tree of proposals: as many
        /// as <see cref="DraftContext.MaxTokens"/> where the head's block fits its window, else the whole block, under the noise of the
        /// draws that will meet them (<see cref="DraftContext.Draws"/>). Null, with nothing drafted, where the head makes chains only.
        /// </summary>
        public DraftLattice? ProposeLattice(in DraftContext ctx)
            => _head.DraftBlockLattice(ctx.LastToken, ctx.CarryHidden, ctx.Position,
                _head.DraftBlockFitsWindow ? Math.Min(ctx.MaxTokens, BlockSize) : BlockSize)?.Under(ctx.Draws);

        /// <summary>One drafted block's first <paramref name="maxTokens"/> proposals and their confidences, ungated: shared
        /// by <see cref="ProposeScored"/> and blocks drafted for several sequences at once.</summary>
        public int TakeScored(int[] blockTokens, float[] blockConf, int n, int maxTokens, List<int> draftOut, List<float> confidenceOut)
        {
            _lastBlock = blockTokens;
            _lastBlockCount = Math.Min(n, blockTokens.Length);
            int limit = Math.Min(_lastBlockCount, maxTokens);
            for (int i = 0; i < limit; i++)
            {
                draftOut.Add(blockTokens[i]);
                confidenceOut.Add(blockConf[i]);
            }
            return limit;
        }

        /// <summary>The cumulative-confidence gate over one drafted block: keeps the
        /// longest prefix (at most <paramref name="maxTokens"/>) whose product of
        /// confidences stays at or above <see cref="MinDraftProb"/>. Shared by
        /// <see cref="Propose"/> and drafts made for several sequences at once.</summary>
        public int SelectDrafts(int[] blockTokens, float[] blockConf, int n, int maxTokens, List<int> draftOut)
        {
            _lastBlock = blockTokens;
            _lastBlockCount = Math.Min(n, blockTokens.Length);
            double cumulative = 1.0;
            int limit = Math.Min(n, maxTokens);
            for (int i = 0; i < limit; i++)
            {
                cumulative *= blockConf[i];
                if (cumulative < MinDraftProb)
                    break;
                draftOut.Add(blockTokens[i]);
            }
            return draftOut.Count;
        }

        // The block the gate last read (SelectDrafts): its proposals past the gate are the lookahead a verify row class pads with.
        private int[]? _lastBlock;
        private int _lastBlockCount;

        /// <summary>Forgets the last drafted block: a step that drafts nothing (no carry, no room) has no lookahead.</summary>
        public void ForgetLastBlock()
        {
            _lastBlock = null;
            _lastBlockCount = 0;
        }

        /// <summary>
        /// Appends the last drafted block's proposals past those in <paramref name="drafts"/> (which hold its gated prefix), up
        /// to <paramref name="maxTokens"/> in all: the lookahead a verify window padded to its row class verifies for nothing
        /// more (Magnitude's lookahead tail, DraftDefinition::extended_max_proposals), or, from an empty list, the block's first
        /// proposals the gate cut. Returns how many it appended; none when <paramref name="drafts"/> is not the start of that
        /// block or no block was drafted since <see cref="ForgetLastBlock"/>.
        /// </summary>
        public int AppendLookahead(List<int> drafts, int maxTokens)
        {
            int[]? block = _lastBlock;
            int had = drafts.Count;
            if (block == null || had > _lastBlockCount)
                return 0;
            for (int i = 0; i < had; i++)
                if (drafts[i] != block[i])
                    return 0;
            int limit = Math.Min(maxTokens, _lastBlockCount);
            for (int i = had; i < limit; i++)
                drafts.Add(block[i]);
            return drafts.Count - had;
        }

        public void Commit(int[] tokens, float[]? hRows, int startPos)
            => _head.DraftCatchUp(tokens, hRows, startPos);

        public void Reset() { }

        public void Dispose() { }
    }
}
