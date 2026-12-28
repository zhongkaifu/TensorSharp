// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Graph;

namespace TensorSharp.Models
{
    /// <summary>
    /// The part of the vocabulary a DFlash / DFlash2 block is drafted from.
    ///
    /// A drafter scores its proposals with the target's head, which is often the largest single product of a draft: Qwen4-35B-A3B's
    /// (Q6_K, 248,320 rows, 417 MB) took 1.6 of a block's 3.5 ms on an M5 Pro, bounded by the memory it reads. Most of those rows
    /// are other scripts than the text's. So a family declares the parts its vocabulary falls into, and a request drafts from the
    /// narrowest one that holds the last <see cref="DraftTextWindow"/> tokens of its text, its anchor among them, or from the
    /// whole vocabulary when none does. The verify scores every token whatever the draft proposed, so the answers are the ones
    /// they were; a token outside the part is never proposed, and once the target chose one, the request drafts from the wider
    /// part until the window has passed over it. (Splash drafts its Qwen targets this way: DFlashDraft::proposesFrom.)
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>The parts of the vocabulary a block drafter may propose from in place of all of it, the narrowest first, each
        /// holding the one before. Default: none.</summary>
        protected virtual ReadOnlySpan<DraftVocabularyPart> BlockDraftVocabularies => default;

        /// <summary>Tests: other parts than the family's, on every backend.</summary>
        internal DraftVocabularyPart[] BlockDraftVocabulariesForTests { get; set; }

        /// <summary>The tokens of a request's text that choose its part: as many as it takes for a word of another script to have
        /// passed.</summary>
        private const int DraftTextWindow = 64;

        /// <summary>
        /// The parts this drafter's programs take, or none: a DFlash or DFlash2 head over the target's rows as they are (a Markov
        /// head adds a bias over the whole vocabulary, a padded head has rows past it), on the backends where it was measured or
        /// is their oracle (ggml_metal and ggml_cpu).
        /// </summary>
        private ReadOnlySpan<DraftVocabularyPart> DraftVocabularyParts()
        {
            ReadOnlySpan<DraftVocabularyPart> parts = BlockDraftVocabulariesForTests ?? BlockDraftVocabularies;
            if (parts.IsEmpty || !HasDFlash || (BlockDraftVocabulariesForTests == null && _backend is not (BackendType.GgmlMetal or BackendType.GgmlCpu)))
                return default;
            DFlashConfig cfg = DFlashSettings;
            if (cfg.MarkovRank > 0 || cfg.FamilyBlocks || cfg.IsDSpine || !_mesh.IsSingleDevice || StepAdapter != null
                || DFlashTargetHeadRows() != Config.VocabSize)
                return default;
            foreach (DraftVocabularyPart part in parts)
                if (!part.IsPartOf(Config.VocabSize) || part.Rows(Config.VocabSize) < (cfg.HasSelector ? cfg.SelectorTopK : 1)) return default;
            return parts;
        }

        public int DraftTextTokens => DraftVocabularyParts().IsEmpty ? 0 : DraftTextWindow;

        public void NoteDraftText(ReadOnlySpan<int> lastTokens)
        {
            DFlashDraftPart = DraftPartFor(lastTokens);
            DraftTextsForTests?.Add(lastTokens.ToArray());
        }

        /// <summary>Tests: every text the runtime noted (<see cref="NoteDraftText"/>), in order.</summary>
        internal List<int[]> DraftTextsForTests { get; set; }

        /// <summary>Blocks whose head scored a part of the vocabulary (tests check it ran).</summary>
        internal int DraftPartBlocks { get; private set; }

        /// <summary>The narrowest part that holds <paramref name="text"/>, or -1: the whole vocabulary.</summary>
        internal int DraftPartFor(ReadOnlySpan<int> text)
        {
            ReadOnlySpan<DraftVocabularyPart> parts = DraftVocabularyParts();
            for (int p = 0; p < parts.Length; p++)
                if (parts[p].Holds(text)) return p;
            return -1;
        }

        /// <summary>The part the bound request's next block scores.</summary>
        private int BoundDraftPart() => ProgramDraftPart(DFlashDraftPart);

        internal int BoundDraftPartForTests => BoundDraftPart();

        /// <summary><paramref name="part"/> as a program takes it: the whole vocabulary (-1) where this drafter takes no parts now
        /// (a request adapter's step).</summary>
        private int ProgramDraftPart(int part) => part >= 0 && part < DraftVocabularyParts().Length ? part : -1;

        /// <summary>The part a program over blocks that want <paramref name="part"/> and <paramref name="other"/> scores: the wider.</summary>
        private static int WiderDraftPart(int part, int other) => part < 0 || other < 0 ? -1 : Math.Max(part, other);

        /// <summary>A program's key says which part it scores (nothing for the whole vocabulary).</summary>
        private static string DraftPartShape(int part) => part < 0 ? "" : ":v" + part;

        /// <summary>Tokens the head scores in a program over <paramref name="part"/>.</summary>
        private int DraftPartRows(int part) => part < 0 ? Config.VocabSize : DraftVocabularyParts()[part].Rows(Config.VocabSize);

        /// <summary>Each part's tokens as F32 values [rows, 1] (<see cref="_dflashTokenIds"/> holds the whole vocabulary's) and as
        /// the I32 rows of the selector's codebooks.</summary>
        private (Tensor Ids, int[] Rows)[] _draftPartTokens;

        private (Tensor Ids, int[] Rows) DraftPartTokens(int part)
        {
            ReadOnlySpan<DraftVocabularyPart> parts = DraftVocabularyParts();
            if (_draftPartTokens == null || _draftPartTokens.Length < parts.Length) Array.Resize(ref _draftPartTokens, parts.Length);
            ref (Tensor Ids, int[] Rows) tokens = ref _draftPartTokens[part];
            if (tokens.Ids == null)
            {
                int[] rows = new int[parts[part].Rows(Config.VocabSize)];
                var ids = new float[rows.Length];
                for (int r = 0; r < rows.Length; r++) ids[r] = rows[r] = parts[part].TokenAt(r);
                tokens = (CreateFloatTensor(ids, rows.Length, 1), rows);
            }
            return tokens;
        }

        private void ReleaseDraftPartTokens()
        {
            if (_draftPartTokens != null)
                foreach ((Tensor ids, _) in _draftPartTokens)
                {
                    if (ids == null) continue;
                    InvalidateTensorDeviceCache(ids);
                    ids.Dispose();
                }
            _draftPartTokens = null;
        }

        /// <summary>The head's scores of the part's tokens over <paramref name="rows"/>: the products of its two runs of the head's
        /// rows, joined in id order.</summary>
        private int EmitDraftPartLogits(GraphStep step, int rows, int part)
        {
            DraftVocabularyPart p = DraftVocabularyParts()[part];
            int leading = step.MatMulRows(DFlashTargetOutputWeightName, 0, p.Leading, rows, alone: true);
            int trailing = step.MatMulRows(DFlashTargetOutputWeightName, p.TrailingFrom, Config.VocabSize - p.TrailingFrom, rows, alone: true);
            return step.Op(GraphOp.Concat, [leading, trailing], [0]);
        }

        /// <summary>The tokens (I32 [<paramref name="count"/>]) that the scored rows <paramref name="scored"/> stand for: the
        /// rows of the selector's codebooks.</summary>
        private int EmitDraftPartTokenRows(GraphStep step, int scored, long count, int part)
        {
            if (part < 0) return scored;
            int[] rows = DraftPartTokens(part).Rows;
            return step.Reshape(step.Op(GraphOp.GetRows, step.Reshape(step.ConstantInputI32(rows, rows.Length), 1, rows.Length), scored), count);
        }
    }
}
