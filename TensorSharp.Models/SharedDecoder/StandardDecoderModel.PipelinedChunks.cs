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
    // How many rows a pipelined prompt's chunks take where the model is a mixture of many routed experts
    // (StandardDecoderModel.PipelinedPrompt.cs runs them).
    public abstract partial class StandardDecoderModel
    {
        /// <summary>
        /// The part of a mixture's prompt step that does not depend on its rows (every routed expert's weights read once a layer,
        /// the launches, the graph's build on the host), written as the rows that take as long. It alone decides how such a model's
        /// prompts pipeline over ggml_cuda stages: into how many chunks (<see cref="PipelinedChunkCount"/>), from how many rows on,
        /// and which of several prompts of a step do (<see cref="LeastPipelinedRows"/>).
        /// <para>Measured on two A40s (--layer-split 2, 2026-12-24), first token in s, means of three. Qwen4-35B-A3B (256 experts a
        /// layer, 8 a row) at 0.5K / 1K / 2K / 4K / 8K / 32K: one card 0.180 / 0.276 / 0.491 / 0.883 / 1.74 / 8.08; 256-row chunks
        /// 0.243 / 0.417 / 0.780 / 1.45 / 2.78 / 11.99; 1,024 0.173 / 0.319 / 0.509 / 0.833 / 1.57 / 7.11; 2,048 0.178 / 0.271 /
        /// 0.527 / 0.781 / 1.36 / 6.18; this rule 0.177 / 0.273 / 0.535 / 0.800 / 1.39 / 5.97, and the last of four 8K prompts at
        /// once 7.0 (one card 7.3, 256 rows 11.6). A wavefront at 8K took 83 / 114 / 170 / 263 ms for 256 / 512 / 1,024 / 2,048 rows.
        /// Nemotron 3.5 Lightning (128 experts, 6 a row) at 8K / 32K: 256 rows 1.87 / 7.91, 1,024 1.02 / 4.35, 2,048 0.91 / 3.90, a
        /// fixed part of 690 rows. Gemma 4 26B-A4B (128, 8 a row), whose rings take 512 rows a step: 256 rows 1.65 / 7.15, 512
        /// 1.24 / 5.49.</para>
        /// </summary>
        internal const int ExpertStepFixedRows = 700;

        /// <summary>The most rows of such a chunk: as many as the startup warm-up's prompt has, which runs as one step through the
        /// stages and so leaves every stage's compute arena sized for them (<see cref="PipelinesPrompt"/>); only a longer window
        /// grows it after that.</summary>
        internal const int MaxExpertChunkRows = 2048;

        /// <summary>Tests: (<see cref="ExpertStepFixedRows"/>, <see cref="MaxExpertChunkRows"/>) for a small model on any backend.</summary>
        internal (int FixedRows, int MaxRows)? ExpertChunkCostForTests { get; set; }

        /// <summary>Whether this model's pipelined chunks follow <see cref="ExpertStepFixedRows"/>: a mixture of many routed experts
        /// (<see cref="RowsReadTheirOwnExperts"/>) whose experts are all on its ggml_cuda stages, in one process, where neither the
        /// family (<see cref="PipelinedPromptChunkRows"/>) nor <c>TS_PIPELINED_CHUNK</c> says otherwise. Other placements were not
        /// measured and keep the runtime's 256 rows.</summary>
        private bool ChunksByExpertCost => _mesh is { Stages: > 1 } && (ExpertChunkCostForTests != null
            || (_backend == BackendType.GgmlCuda && !PipelinedChunkChosen && !IsMultiNodePipeline && RowsReadTheirOwnExperts && !ServesExpertsFromHost
                && PipelinedPromptChunkRows(PipelinedSoloStepTokens) <= 0));

        /// <summary>
        /// The chunks of a prompt of <paramref name="rows"/> rows over <paramref name="stages"/> stages that take the least time:
        /// k chunks take k + stages - 1 wavefronts, each a stage's share of a step of rows / k rows, in proportion to
        /// <paramref name="fixedRows"/> + rows / k. One chunk is the prompt as one step through the stages.
        /// </summary>
        internal static int PipelinedChunkCount(int rows, int stages, int fixedRows)
        {
            double Time(int chunks) => (chunks + stages - 1.0) * (fixedRows + (double)rows / chunks);
            int count = 1;
            while (count < rows && Time(count + 1) < Time(count)) count++;
            return count;
        }

        /// <summary>
        /// The rows of a mixture's pipelined chunks (<see cref="PipelinedChunkRows"/>): <paramref name="rows"/> cut evenly into
        /// <see cref="PipelinedChunkCount"/> chunks, or into as many more as keep a chunk within <see cref="MaxExpertChunkRows"/>,
        /// what the sliding-window rings take a step, what a step of the family may carry at the prompt's end
        /// (<see cref="FamilyPromptStepTokens"/>: its memory grows with the window) and what every stage's device has room for.
        /// All of <paramref name="rows"/> where one step through the stages is the faster way and memory is not short
        /// (<see cref="HasRoomToSpare"/>).
        /// </summary>
        private int ExpertPromptChunkRows(int rows, int end)
        {
            (int fixedRows, int most) = ExpertChunkCostForTests ?? (ExpertStepFixedRows, MaxExpertChunkRows);
            int chunks = PipelinedChunkCount(rows, _mesh.Stages, fixedRows);
            if (chunks == 1)
            {
                if (rows <= _maxSequenceStepRows && (rows <= LeastNarrowedChunk || HasRoomToSpare(rows))) return rows;
                chunks = 2;
            }
            most = Math.Min(most, _maxSequenceStepRows);
            if (FamilyPromptStepTokens(Math.Max(0, end - most), most) is > 0 and int family) most = Math.Min(most, family);
            if (PromptRowsWithinRoom(most, sequences: 1) is int fit && fit < most)
                most = Math.Max(Math.Min(most, MinMemoryPromptStepRows), fit / MinMemoryPromptStepRows * MinMemoryPromptStepRows);
            chunks = Math.Max(chunks, (rows + most - 1) / most);
            return (rows + chunks - 1) / chunks;
        }

        /// <summary>Whether every stage's device has room for twice a prompt step of <paramref name="rows"/> rows, by what the steps so far
        /// taught (<see cref="PromptRowsWithinRoom"/>). Where one has not, prompts go pipelined even where one step is the faster
        /// way: a step that passes the stages one after another and finds no memory on a later one cannot go on narrower, because the
        /// stages before it have run its rows; a wavefront can (<see cref="FinishInNarrowerChunks"/>).</summary>
        private bool HasRoomToSpare(int rows) => PromptRowsWithinRoom((int)Math.Min(2L * rows, int.MaxValue), sequences: 1) == int.MaxValue;

        /// <summary>The fewest rows with which one of a step's prompts pipelines, in chunks of <paramref name="chunk"/> rows: a chunk
        /// of its own costs a wavefront, <see cref="ExpertStepFixedRows"/> and its rows on one stage, where in the step the other
        /// rows of the step share it costs its rows on every stage. Other models' prompts pipeline from one whole chunk on.</summary>
        private protected virtual int LeastPipelinedRows(int chunk)
            => ChunksByExpertCost
                ? Math.Min(chunk, (ExpertChunkCostForTests?.FixedRows ?? ExpertStepFixedRows) / (_mesh.Stages - 1)) : chunk;

        /// <summary>Tests: <see cref="PipelinedChunkRows"/>.</summary>
        internal int PipelinedChunkRowsForTests(int rows, int end) => PipelinedChunkRows(rows, end);

        /// <summary>Whether a mixture's prompt teaches what a row's compute takes on each stage's device, which bounds its wide
        /// chunks (<see cref="ExpertPromptChunkRows"/>): the startup warm-up's one step and every pipelined prompt, whose chunks run
        /// past the steps that teach it otherwise (<see cref="LearnPromptRowBytes"/>).</summary>
        private bool ChunksTeachPromptRows => ChunksByExpertCost && BoundsReplayGraphsByDeviceRoom && GraphCacheDeviceMemoryForTests == null;

        // ---------------------------------------------------------------- a wavefront that finds no device memory

        /// <summary>What the rest of a pipelined prompt takes after a wavefront found no device memory: at most <see cref="Rows"/> rows
        /// a chunk, and whether idle conversations were already given up for it (<see cref="FreeGraphMemory"/>, the last resort).</summary>
        private sealed class NarrowedChunks
        {
            public int? Rows;
            public bool GaveUpIdle;
        }

        /// <summary>A chunk between two stages of a pipelined prompt, on the host: the stage it waits for, its tokens from position
        /// <paramref name="Start"/> of its slot (the active fields where null), and the rows and carry the stage before made.</summary>
        private sealed record StrandedChunk(int Stage, int[] Tokens, int Start, Slot Bound, float[] Hidden, float[] Carry);

        /// <summary>Pipelined prompts whose chunks a wavefront without device memory narrowed (tests and diagnostics).</summary>
        internal int PipelinedPromptsNarrowed { get; private set; }

        /// <summary>Tests: whether the wavefront from a stage on, with these rows a stage, finds no device memory.</summary>
        internal Func<int, int[], bool> WavefrontAllocationFailureForTests { get; set; }

        /// <summary>Tests: the fewest rows a chunk is narrowed to, in place of a prompt step's (<see cref="MinMemoryPromptStepRows"/>).</summary>
        internal int? LeastNarrowedChunkForTests { get; set; }

        private int LeastNarrowedChunk => LeastNarrowedChunkForTests ?? MinMemoryPromptStepRows;

        /// <summary>Whether a pipelined prompt whose chunk of <paramref name="chunk"/> rows found no device memory goes on: narrower, or
        /// once more as it is after the last idle memory was freed. Not over nodes (their stages wait for the chunks they agreed
        /// on), nor where a stage hands on values of a whole chunk (<see cref="HandsStageExtra"/>) or a row replay cuts a chunk's
        /// rows (<see cref="RowReplay"/>), nor with experts on the host, whose staging allocates in the middle of a stage's graph.</summary>
        private bool MayNarrowChunks(int chunk, NarrowedChunks narrowed)
            => !IsMultiNodePipeline && !_rankGraphs && !HandsStageExtra && !RowReplay.Active && !AnyExpertLayerOffloaded()
                && (chunk > LeastNarrowedChunk || narrowed?.GaveUpIdle != true);

        /// <summary>
        /// The chunks between the stages where wavefront <paramref name="wavefront"/> (stages first .. last) found no device memory,
        /// the furthest on first: each stage takes a sequence's rows in their order. A wavefront allocates every stage's graph before
        /// any computes, so nothing of it ran and each of these chunks is exactly what the stage before it handed on. Null where one
        /// is not a chunk's rows.
        /// </summary>
        private List<StrandedChunk> StrandedChunks(IReadOnlyList<PipelinedPrompt> prompts, List<(int Prompt, int From)> pieceOf, int wavefront,
            int first, int last, int chunk, Tensor[] inputs, Tensor[] carries, Tensor[] onDevice, Tensor[] onDeviceCarry,
            float[][] handed, float[][] handedCarry)
        {
            var stranded = new List<StrandedChunk>();
            for (int s = last; s >= Math.Max(1, first); s--)
            {
                (int p, int from) = pieceOf[wavefront - s];
                PipelinedPrompt prompt = prompts[p];
                int rows = Math.Min(chunk, prompt.Count - from);
                float[] hidden = OnHost(inputs[s - first] ?? onDevice[s - 1], handed[s - 1]);
                float[] carry = OnHost(carries[s - first] ?? onDeviceCarry[s - 1], handedCarry[s - 1]);
                if (hidden == null || hidden.Length != (long)rows * StreamWidth
                    || (carry != null && carry.Length != (long)rows * StageCarryWidth)) return null;
                stranded.Add(new StrandedChunk(s, prompt.Tokens.AsSpan(from, rows).ToArray(), prompt.BaseStart + from, prompt.Bound, hidden, carry));
            }
            return stranded;

            static float[] OnHost(Tensor held, float[] copy)
                => held != null ? held.GetElementsAsFloat(checked((int)held.ElementCount())) : copy;
        }

        /// <summary>
        /// The rest of a pipelined prompt after a wavefront found no device memory (<paramref name="shortage"/>), in chunks the devices
        /// have room for: the chunks between the stages through the stages they still miss, then the ones no stage has begun
        /// (from <paramref name="untouched"/> on) as a pipeline of their own. No row runs twice on a stage, so recurrent states and
        /// caches are those of the prompt cut at these places. A wide chunk whose compute did not fit had failed its request.
        /// </summary>
        private void FinishInNarrowerChunks(IReadOnlyList<PipelinedPrompt> prompts, List<(int Prompt, int From)> pieceOf, int untouched, int chunk,
            List<StrandedChunk> stranded, string shortage, NarrowedChunks narrowed)
        {
            NarrowChunks(narrowed, chunk, shortage);
            using (GraphExecutor.EnterRun(new GraphRunContext(Drafting: false, StepSequences: 1)))   // (as the wavefronts')
                foreach (StrandedChunk between in stranded) RunThroughRemainingStages(between, narrowed);
            if (untouched >= pieceOf.Count) return;
            (int p, int from) = pieceOf[untouched];
            PipelinedPrompt cut = prompts[p];
            var rest = new List<PipelinedPrompt>
            {
                new(cut.Tokens.AsSpan(from, cut.Count - from).ToArray(), cut.Count - from, cut.BaseStart + from, cut.Bound),
            };
            for (int q = p + 1; q < prompts.Count; q++) rest.Add(prompts[q]);
            RunPipelinedChunks(rest, narrowed);
        }

        /// <summary>Memory for the rest of a prompt whose chunk of <paramref name="chunk"/> rows found none: what the steps can do without
        /// is freed, and the chunks take half the rows, or fewer where what the failed one asked for says so.</summary>
        private void NarrowChunks(NarrowedChunks narrowed, int chunk, string shortage)
        {
            LearnPromptRowBytesFromFailure(shortage, chunk);
            ReleaseSettledWindowBuffers();
            int least = LeastNarrowedChunk;
            if (chunk > least)
            {
                FreeGraphMemory();
                int half = Math.Max(least, chunk / 2);
                narrowed.Rows = Math.Max(least, Math.Min(half, PromptRowsWithinRoom(half, sequences: 1)));
            }
            else
            {
                FreeGraphMemory(last: true);
                narrowed.GaveUpIdle = true;
                narrowed.Rows ??= chunk;
            }
            PipelinedPromptsNarrowed++;
            Console.Error.WriteLine($"[{Config.Architecture}] a pipelined prompt chunk of {chunk} rows found no device memory; the prompt goes on in chunks of {narrowed.Rows} rows.");
        }

        /// <summary>A chunk that waits for <see cref="StrandedChunk.Stage"/> through that stage and the ones after it, at most
        /// <see cref="NarrowedChunks.Rows"/> rows a step, one stage at a time.</summary>
        private void RunThroughRemainingStages(StrandedChunk chunk, NarrowedChunks narrowed)
        {
            for (int at = 0; at < chunk.Tokens.Length;)
            {
                int rows = Math.Min(narrowed.Rows ?? chunk.Tokens.Length, chunk.Tokens.Length - at);
                StrandedChunk next;
                try
                {
                    next = RunStageOnHostRows(new StrandedChunk(chunk.Stage, chunk.Tokens.AsSpan(at, rows).ToArray(), chunk.Start + at, chunk.Bound,
                        chunk.Hidden.AsSpan(at * StreamWidth, rows * StreamWidth).ToArray(),
                        chunk.Carry?.AsSpan(at * StageCarryWidth, rows * StageCarryWidth).ToArray()));
                }
                catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex) && MayNarrowChunks(rows, narrowed))
                {
                    NarrowChunks(narrowed, rows, ex.Message);
                    continue;
                }
                at += rows;
                if (next != null) RunThroughRemainingStages(next, narrowed);
            }
        }

        /// <summary>One stage's step over a chunk's rows from the host, as a wavefront runs it (<see cref="RunPipelinedChunks"/>); returns
        /// the rows for the next stage, or null after the last.</summary>
        private StrandedChunk RunStageOnHostRows(StrandedChunk chunk)
        {
            int s = chunk.Stage, rows = chunk.Tokens.Length;
            bool last = s == _mesh.Stages - 1;
            var slots = new[] { chunk.Bound ?? SnapshotActiveFields() };
            int[] starts = { chunk.Start }, counts = { rows };
            (int from, int to) = StageLayers(s);
            Tensor movedRows = null, movedCarry = null, movedExtra = null;
            EnterStage(s);
            try
            {
                StepTokens = chunk.Tokens;
                using Tensor input = CreateFloatTensor(chunk.Hidden, rows, StreamWidth);
                CountHostHandOff(input);
                using Tensor carry = chunk.Carry == null ? null : CreateFloatTensor(chunk.Carry, rows, StageCarryWidth);
                if (carry != null) CountHostHandOff(carry);
                var request = new GraphRequest { LastRowLogits = false, PromptChunks = MarksPromptChunks(true, counts) };
                PrepareWrites(slots, starts);
                using var step = new GraphStep(this, rows, slots, new[] { 0 }, counts, starts, false, false, record: true);
                StepOutputs outputs = EmitStep(step, input, request, from, to, last, carry);
                using CachedGraph plan = step.Build(replayable: false, reorder: false);
                GraphBuilds++;
                RunWavefront(new[] { step }, new[] { plan }, s);
                GraphRuns++;
                CountDeviceRoutes(plan, outputs);
                HandOverDeviceRoutes(plan, outputs, starts, counts);
                if (last) return null;
                (movedRows, movedCarry, movedExtra, _) = HandOffStageAll(s, rows);
                return new StrandedChunk(s + 1, chunk.Tokens, chunk.Start, chunk.Bound,
                    movedRows != null ? movedRows.GetElementsAsFloat(checked((int)movedRows.ElementCount())) : (float[])plan.Outputs[outputs.Hidden].Clone(),
                    movedCarry != null ? movedCarry.GetElementsAsFloat(checked((int)movedCarry.ElementCount()))
                        : movedRows == null && outputs.CarryAt > 0 ? (float[])plan.Outputs[outputs.CarryAt - 1].Clone() : null);
            }
            finally
            {
                movedRows?.Dispose();
                movedCarry?.Dispose();
                movedExtra?.Dispose();
                ReleaseHandedRows();
                EnterStage(0);
            }
        }
    }
}
