// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Tests: a long prompt over local whole-layer stages runs pipelined on the tensor executors too (their
        /// plans run in lockstep: one after another on the managed executor), so the wavefronts' bits can be held to the
        /// stages' one chunk after another.</summary>
        internal bool PipelinedPromptForTests { get; set; }

        /// <summary>Tests: prompts over local whole-layer stages run one chunk after another even where they would pipeline.</summary>
        internal bool PipelinedPromptDisabledForTests { get; set; }

        /// <summary><c>TS_PIPELINED_PROMPT=0</c>: prompts over whole-layer stages run one chunk after another (an A/B switch).</summary>
        private static readonly bool PipelinedPromptEnabled = Environment.GetEnvironmentVariable("TS_PIPELINED_PROMPT") != "0";

        private bool _pipelinedNoted;

        /// <summary>Wavefronts the pipelined prompts ran (a test seam: 0 when every prompt ran chunk after chunk).</summary>
        internal int PipelinedWavefronts { get; private set; }

        /// <summary>The rows of pipelined prompts whose first stage has run, over the model's life.</summary>
        private long _pipelinedRowsBegun;

        /// <summary>
        /// Whether the plain prompt rows [0, <paramref name="count"/>) of a refill run pipelined over the whole-layer stages
        /// (<see cref="TryRunPipelinedPrompt"/>): local stages on one executor that runs several devices' plans together (the
        /// GGML executors: their staged chunks otherwise run one device at a time, each run waiting for every device), a plain
        /// prompt (no media, no position table, no draft or DFlash ring following it, no step adapter), experts on the host in
        /// one stage at most and on ggml_cuda only (its ranked run of whole-layer stages runs that stage's host-expert pauses on
        /// the stage's own thread while the other devices work: DeepSeek V4.1 over four A40s with <c>--n-cpu-moe 2</c>, a 4K
        /// prompt in 6.5 s one stage after another and 5.4 s pipelined, against the legacy engine's 5.7 s), and two chunks at
        /// least. Direct CUDA's stages pipeline too (its tensor executor's runs return with their device work queued). A node of
        /// a multi-node pipeline as graphs pipelines over every node's stages where every node can (<see cref="_nodesPipelinePrompts"/>).
        /// The rows end at position <paramref name="end"/> (<see cref="PipelinedChunkRows"/>). The startup warm-up of a model whose
        /// chunks follow its experts' cost (<see cref="ChunksByExpertCost"/>) runs as one step, so each stage's compute arena is
        /// sized for the widest chunk before the first request.
        /// </summary>
        private bool PipelinesPrompt(int count, int end = 0)
        {
            if (!PipelinedPromptEnabled || PipelinedPromptDisabledForTests || _mesh == null || _rankGraphs || _mesh.TensorParallel > 1) return false;
            // A node of a multi-node pipeline: what only a node knows (its executor, its host experts) was voted at load, so every
            // node decides alike from what the driver mirrors to them all (the step's rows, media, adapter).
            if (IsMultiNodePipeline ? !_nodesPipelinePrompts : _mesh.Stages < 2) return false;
            if (HasPendingMedia || _pendingPositionTable != null || _followPlainPrompt) return false;
            if (StepAdapter != null) return false;
            if (!IsMultiNodePipeline && !StagesPipelineHostExperts()) return false;
            if (_inWarmup && ChunksByExpertCost) return false;
            int chunk = PipelinedChunkRows(count, end);
            if (count <= chunk || chunk > _maxSequenceStepRows) return false;
            if (GraphExecutor is not { } executor || GraphUnsupportedReason() != null) return false;
            bool ggml = executor is IRankedGraphExecutor && _backend is BackendType.GgmlCuda or BackendType.GgmlVulkan;
            bool cuda = _backend == BackendType.Cuda && executor is TensorGraphExecutor && !IsMultiNodePipeline;
            return ggml || cuda || (PipelinedPromptForTests && executor is TensorGraphExecutor);
        }

        /// <summary>Whether a plain prompt of <paramref name="rows"/> rows would run pipelined over this model's whole-layer stages
        /// (a family's warm-up sized to the steps its prompts take).</summary>
        private protected bool PromptPipelines(int rows) => PipelinesPrompt(rows);

        /// <summary>Whether this process's stages run a prompt's chunks pipelined with their host experts: none, or on ggml_cuda
        /// in one stage at most (<see cref="PipelinesPrompt"/>).</summary>
        private bool StagesPipelineHostExperts()
            => !AnyExpertLayerOffloaded() || (_backend == BackendType.GgmlCuda && StagesWithOffloadedExperts() <= 1);

        /// <summary>
        /// Whether every node of this multi-node pipeline as graphs runs long plain prompts pipelined over all the nodes' stages
        /// (<see cref="RunPipelinedChunks"/>: each node its own stages' wavefronts, the chunks crossing the network as they leave
        /// its last stage), voted at load (<see cref="AgreeOnNodePipelinedPrompts"/>): a node whose stages could not, and nodes
        /// that disagree on <c>TS_PIPELINED_PROMPT</c> / <c>TS_PIPELINED_CHUNK</c>, run every prompt step whole through the
        /// nodes, as before. The nodes must take the same chunks, or they wait on hand-offs of other sizes.
        /// </summary>
        private bool _nodesPipelinePrompts;

        /// <summary>
        /// Once, at load, on every node of a multi-node pipeline (each node constructs its model): what only a node knows of
        /// whether it can pipeline a prompt - its stages run as graphs on one device each, on a GGML executor that runs a
        /// wavefront's stages together (or the managed executor, where a test asks: <see cref="PipelinedPromptForTests"/>), with
        /// their host experts in one stage at most - and its pipelining switches, voted over the nodes. Direct CUDA's chunks
        /// follow each process's device room (CudaPipelinedChunkRows), so its nodes keep whole steps.
        /// </summary>
        private void AgreeOnNodePipelinedPrompts()
        {
            _nodesPipelinePrompts = false;
            if (!IsMultiNodePipeline || LayerSplitGroup is not INestedTensorParallelGroup nested) return;
            IGraphExecutor executor = GraphExecutor;
            bool here = PipelinedPromptEnabled && _mesh != null && !_rankGraphs && _mesh.TensorParallel == 1 && RunsNodeGraphs
                && StagesPipelineHostExperts()
                && ((executor is IRankedGraphExecutor && _backend is BackendType.GgmlCuda or BackendType.GgmlVulkan)
                    || (executor is TensorGraphExecutor && _backend != BackendType.Cuda));
            bool agreed = NodesAgree(nested, LayerSplitGroup.NodeCount,
                $"pipelined prompts|{here}|{PipelinedChunkChosen}|{PipelinedChunkTokensDefault}", withModel: false);
            _nodesPipelinePrompts = here && agreed;
        }

        /// <summary>The whole-layer stages holding a layer whose routed experts run on the host.</summary>
        private int StagesWithOffloadedExperts()
        {
            int stages = 0;
            for (int s = 0; s < _mesh.Stages; s++)
            {
                (int from, int to) = StageLayers(s);
                for (int l = from; l < to; l++)
                    if (_moeLayer[l] && IsExpertLayerOffloaded(l)) { stages++; break; }
            }
            return stages;
        }

        /// <summary>Whether any layer's routed experts run on the host (a stage's graph then pauses for them).</summary>
        private protected bool AnyExpertLayerOffloaded()
        {
            if (!_anyMoe) return false;
            for (int l = 0; l < TotalLayers; l++)
                if (_moeLayer[l] && IsExpertLayerOffloaded(l)) return true;
            return false;
        }

        /// <summary>
        /// The prompt rows <paramref name="tokens"/>[0, <paramref name="count"/>) of the active sequence over the whole-layer
        /// stages as a pipeline of chunks: wavefront t runs stage s on chunk t - s, every stage of a wavefront submitted together
        /// (<see cref="RunWavefront"/>), so stage s + 1 works on chunk k while stage s works on chunk k + 1. Each stage's step is the one the chunk's sequential step emits
        /// (its layers, caches and states, the chunk's tokens, positions and start): a stage reads only its own layers' caches,
        /// and the rows it hands on are the previous wavefront's output of the stage before it, so the result is the chunks'
        /// one after another, bit for bit. Two stages take max(stage) a wavefront where one chunk after another took their sum
        /// (Qwen3.5-9B Q8_0 on two RTX 2000 Ada: an 8K refill at 1,893 tok/s over two GGML stages against 1,924 on one GPU,
        /// 2,911 pipelined in 2,048-row chunks and 3,348 in 512-row ones; direct CUDA's refill chunks, whose runs return with
        /// their device work queued, had overlapped across chunks: 2,794).
        /// </summary>
        private void TryRunPipelinedPrompt(int[] tokens, int count)
        {
            SettlePendingVerify();
            int baseStart = _cacheSeqLen;
            EnsureCacheCapacity(checked(baseStart + count));
            RunPipelinedChunks(tokens, count, baseStart, bound: null);
            _cacheDeviceDirty = true;
            _cacheSeqLen = baseStart + count;
        }

        /// <summary>Requests' prompt chunks that ran pipelined over the stages (<see cref="TryForwardSlotPromptPipelined"/>; a test seam).</summary>
        internal int PipelinedSlotPrompts { get; private set; }

        /// <summary>Steps of several requests' prompts that ran pipelined over the stages (<see cref="TryForwardSlotPromptPipelined"/>;
        /// a test seam).</summary>
        internal int PipelinedMultiPromptSteps { get; private set; }

        /// <summary>
        /// A step's plain prompt chunks over local whole-layer stages as one pipeline (<see cref="RunPipelinedChunks"/>'s
        /// wavefronts): each chunk of at least <see cref="LeastPipelinedRows"/> rows (a piece, or fewer where a mixture's step costs
        /// say so) but its last row, split as a lone request's
        /// is (pieces of <see cref="PipelinedChunkRows"/> rows from its start, one sequence a piece), the pieces of every such chunk in the step one after
        /// another; then one step of those chunks' last rows beside the step's other rows (decode rows of requests already
        /// answering, prompt chunks shorter than a piece, a prompt a draft layer or DFlash ring follows) for the logits. A pipelined
        /// chunk's rows are then computed by the steps its request takes alone. A lone request's step (the engine's solo prefill:
        /// the prompt, up to SchedulerConfig.SoloPrefillChunkSize tokens, as one step) had pipelined so already (as one step, each
        /// stage had waited for the whole step to pass the stage before it: Qwen3.5-9B Q8_0 over two GGML stages, a 5,131-token
        /// chat prompt in 3.07 s against 1.86 s in 256-row chunks and 3.04 s on one GPU); several requests' prompts in one step
        /// (where the scheduler gives concurrent prompts parts of one step) had run as one step through the stages one
        /// after another (DeepSeek V4.1 over four A40s, eight ~3.3K-token prompts at once, 512 rows each a step: 346 tok/s of
        /// prompt against the legacy's 485). A shorter chunk stays in the logits step: pieces narrower than the
        /// placement's chosen chunk cost about a chunk's time each where the products are bound by reading their weights (direct
        /// CUDA's 2,048-row chunks of other families). False (nothing run) where the step does not pipeline
        /// (<see cref="PipelinesPrompt"/> over the pipelined rows, rows handed in or out, drafter features).
        /// </summary>
        private bool TryForwardSlotPromptPipelined(IReadOnlyList<string> requestIds, IReadOnlyList<int[]> chunks, int[] starts, float[][] outLogits,
            float[][] features, SlotRowIO rowIO)
        {
            int n = requestIds.Count;
            if (n == 0 || chunks.Count != n || starts.Length != n || outLogits.Length != n || rowIO != null) return false;
            if (features != null && Array.Exists(features, f => f != null)) return false;
            // The pieces those prompts would take together (each chunk of two rows at least, not followed), so the step's pipelined
            // prompts take PipelinedChunkRows of their rows (RunPipelinedChunks).
            int candidateRows = 0, end = 0;
            for (int i = 0; i < n; i++)
                if (chunks[i] is { Length: >= 2 } c && _followPromptRequests?.ContainsKey(requestIds[i]) != true)
                {
                    candidateRows += c.Length - 1;
                    end = Math.Max(end, starts[i] + c.Length - 1);
                }
            // (A decode step stops here: the rule below reads every device's free memory.)
            if (candidateRows == 0) return false;
            int least = LeastPipelinedRows(PipelinedChunkRows(candidateRows, end)), pipelinedRows = 0, prompts = 0;
            if (ChunksByExpertCost && !HasRoomToSpare(candidateRows)) least = Math.Min(least, LeastNarrowedChunk);
            var pipelined = new bool[n];
            for (int i = 0; i < n; i++)
            {
                if (chunks[i] is not { Length: > 0 } c) return false;
                if (c.Length < Math.Max(2, least) || _followPromptRequests?.ContainsKey(requestIds[i]) == true) continue;
                pipelined[i] = true;
                pipelinedRows += c.Length - 1;
                prompts++;
            }
            if (prompts == 0 || !PipelinesPrompt(pipelinedRows, end)) return false;
            if (!SupportsPerSequenceFusedForward || _slots == null) return false;
            RestorePrimaryCache();
            var slots = new Slot[n];
            for (int i = 0; i < n; i++)
            {
                if (!_slots.TryGetValue(requestIds[i], out slots[i]) || slots[i].K == null || slots[i].Length != starts[i]) return false;
                for (int o = 0; o < i; o++)
                    if (ReferenceEquals(slots[o], slots[i])) return false;
            }
            var pieces = new List<PipelinedPrompt>(prompts);
            for (int i = 0; i < n; i++)
            {
                if (!pipelined[i]) continue;
                int required = checked(starts[i] + chunks[i].Length);
                EnsureSlotCapacity(slots[i], required, wanted: WantedCells(requestIds[i], required));
                pieces.Add(new PipelinedPrompt(chunks[i], chunks[i].Length - 1, starts[i], slots[i]));
            }
            long before = _pipelinedRowsBegun;
            try { RunPipelinedChunks(pieces); }
            catch (Exception) when (_pipelinedRowsBegun > before)
            {
                // The rows that ran, the prompts in their order: may they run again from each prompt's start?
                long ran = _pipelinedRowsBegun - before;
                foreach (PipelinedPrompt piece in pieces)
                {
                    int rows = (int)Math.Min(piece.Count, ran);
                    ran -= rows;
                    piece.Bound.StatesAhead |= !MayRunRowsAgain(piece.BaseStart, piece.BaseStart + rows);
                }
                throw;
            }
            var rest = new int[n][];
            var restStarts = new int[n];
            for (int i = 0; i < n; i++)
            {
                int[] chunk = chunks[i];
                if (!pipelined[i])
                {
                    rest[i] = chunk;
                    restStarts[i] = starts[i];
                    continue;
                }
                rest[i] = new[] { chunk[^1] };
                restStarts[i] = starts[i] + chunk.Length - 1;
                slots[i].DeviceDirty = true;
                slots[i].Length = restStarts[i];
            }
            PipelinedSlotPrompts += prompts;
            if (prompts > 1) PipelinedMultiPromptSteps++;
            // Each pipelined slot continues at its last row's position, so the step passes every check the whole step did.
            if (!TryForwardSlots(requestIds, rest, restStarts, outLogits, features, rowIO))
                throw new InvalidOperationException($"{Config.Architecture}: the pipelined prompts' last rows declined after their chunks ran.");
            return true;
        }

        /// <summary>A prompt's rows [0, <see cref="Count"/>) of <see cref="Tokens"/> for <see cref="RunPipelinedChunks"/>, at positions
        /// from <see cref="BaseStart"/>, of a request's slot (<see cref="Bound"/>) or of the active fields (null).</summary>
        private readonly record struct PipelinedPrompt(int[] Tokens, int Count, int BaseStart, Slot Bound);

        private void RunPipelinedChunks(int[] tokens, int count, int baseStart, Slot bound)
            => RunPipelinedChunks(new[] { new PipelinedPrompt(tokens, count, baseStart, bound) });

        /// <summary>
        /// <see cref="TryRunPipelinedPrompt"/>'s wavefronts over each prompt's rows [0, Count) at positions from its BaseStart: of
        /// the active fields (Bound null, the one prompt: their rotary delta settled chunk by chunk, BeginRotaryPositions) or of a
        /// request's slot (its own delta), capacity ensured by the caller, which sets the lengths and the device-written flags once
        /// every wavefront ran. Each prompt is pieces of <see cref="PipelinedChunkRows"/> (of all the prompts' rows) rows from its start, the prompts' pieces
        /// one after another a pipeline (a stage takes them in that order, so each prompt's pieces in theirs).
        /// <para>On a node of a multi-node pipeline the stages are this node's, in its own wavefronts: its first stage takes each
        /// chunk from the previous node (unless it embeds), its last stage hands each chunk on to the next node as the wavefront
        /// that ran it ends (unless it runs the head), the chunks in order. The previous node hands chunk k on as its wavefront
        /// k + (its stages - 1) ends and this node takes it in its wavefront k, so every node's stages work on their chunks at once,
        /// as one process's do, the network between two nodes' stages a hand-off at each wavefront's end (NodePipeline's protocol,
        /// a chunk's rows a hand-off). A chunk's steps are the ones the chunk after chunk would take on one process.</para>
        /// </summary>
        private void RunPipelinedChunks(IReadOnlyList<PipelinedPrompt> prompts, NarrowedChunks narrowed = null)
        {
            int total = 0, end = 0;
            foreach (PipelinedPrompt prompt in prompts)
            {
                total += prompt.Count;
                end = Math.Max(end, prompt.BaseStart + prompt.Count);
            }
            int chunk = narrowed?.Rows ?? PipelinedChunkRows(total, end), stages = _mesh.Stages;
            // A node of a multi-node pipeline (NodePipeline): its first stage's chunks come from the previous node, and its last
            // stage's go to the next one, where another node runs the head.
            bool receives = ReceivesNodeStage, sends = SendsNodeStage;
            var pieceOf = new List<(int Prompt, int From)>();
            for (int p = 0; p < prompts.Count; p++)
                for (int from = 0; from < prompts[p].Count; from += chunk) pieceOf.Add((p, from));
            int chunks = pieceOf.Count;
            if (!_pipelinedNoted)
            {
                _pipelinedNoted = true;
                Console.WriteLine($"  {Config.Architecture}: long prompts pipeline over the {stages} whole-layer stages" +
                    (IsMultiNodePipeline ? $" of this node and the other nodes' stages" : "") +
                    $" in chunks ({chunk} rows for this one; TS_PIPELINED_CHUNK sets them; TS_PIPELINED_PROMPT=0 runs them one after another).");
            }
            PrepareHeadLayout();
            MarkDrafterWeights();
            RoomForRecordings();
            // One sequence's prompt, no drafter: the run context of every stage's steps, restored when the prompt ends.
            GraphRunScope runScope = GraphExecutor.EnterRun(new GraphRunContext(Drafting: false, StepSequences: 1));
            // The rows (and the family's carry) each stage handed on in the last wavefront, for the stage after it: on the next
            // stage's device where the executors hand them over there (HandOffStageAll), else as the host's copies.
            var handed = new float[stages][];
            var handedCarry = new float[stages][];
            // A family's values of the stage's chunk for the stages after it (EmitStageExtra: DeepSeek V4.1's KV-source rows for
            // the later stages' mirrors), on the host, as TryRunStagedGraphStep hands them on.
            var handedExtra = new float[stages][];
            var onDevice = new Tensor[stages];
            var onDeviceCarry = new Tensor[stages];
            var onDeviceExtra = new Tensor[stages];
            var extraLayouts = new object[stages];
            long arenas = ChunksTeachPromptRows ? StepArenaBytesMost() : -1;
            // Where the wavefronts' time goes (TS_SCHED_STEP_LOG=1): the devices wait while the host traces and builds the next one's
            // graphs, hands its rows on and frees the last one's.
            long began = StepPhaseLog ? Stopwatch.GetTimestamp() : 0, lap = began, traceTicks = 0, buildTicks = 0, runTicks = 0, handTicks = 0, freeTicks = 0;
            void Lap(ref long ticks)
            {
                if (!StepPhaseLog) return;
                long now = Stopwatch.GetTimestamp();
                ticks += now - lap;
                lap = now;
            }
            // A wavefront that found no device memory ran nothing (every stage's graph is allocated before any computes): the first
            // chunk no stage ran, and the chunks between the stages.
            string shortage = null;
            int untouched = 0;
            List<StrandedChunk> stranded = null;
            _forwardSw.Start();
            try
            {
                for (int t = 0; t < chunks + stages - 1 && shortage == null; t++)
                {
                    int first = Math.Max(0, t - chunks + 1), last = Math.Min(stages - 1, t);
                    int n = last - first + 1;
                    var steps = new GraphStep[n];
                    var plans = new CachedGraph[n];
                    var outputs = new StepOutputs[n];
                    var inputs = new Tensor[n];
                    var carries = new Tensor[n];
                    var extras = new Tensor[n];
                    var starts = new int[n][];
                    var counts = new int[n][];
                    var handedRows = new int[n];
                    try
                    {
                        for (int i = 0; i < n; i++)
                        {
                            int s = first + i;
                            (int p, int from0) = pieceOf[t - s];
                            (int[] tokens, int count, int baseStart, Slot bound) = prompts[p];
                            int rows = Math.Min(chunk, count - from0), start = baseStart + from0;
                            int chunkRows = rows, chunkStart = start;
                            int[] chunkTokens = tokens.AsSpan(from0, rows).ToArray();
                            Slot slot = bound ?? SnapshotActiveFields();
                            var slots = new[] { slot };
                            (int from, int to) = StageLayers(s);
                            // A row replay (RowReplay) over the stages, as TryRunStagedGraphStep's: the chunk's plan within its call
                            // (the pipelined prompt); the stage holding the replay layer cuts the chunk's rows, a later one runs the
                            // kept rows only, an earlier one every row.
                            handedRows[i] = rows;
                            _stageReplay = null;
                            if (PlanStagedRowReplay(slots, new[] { rows }, new[] { start },
                                    new GraphRequest { LastRowLogits = false, PromptChunks = MarksPromptChunks(true, new[] { rows }) }, media: false) is { } plan)
                            {
                                if (to > RowReplay.Layer)
                                {
                                    bool cuts = from <= RowReplay.Layer;
                                    _stageReplay = (plan.Starts, cuts ? plan.Keep : null);
                                    int keep = plan.Keep[0];
                                    if (cuts) handedRows[i] = keep;
                                    else if (keep < rows)
                                    {
                                        chunkTokens = chunkTokens[(rows - keep)..];
                                        start += rows - keep;
                                        rows = handedRows[i] = keep;
                                    }
                                }
                                else
                                    _stageReplay = (plan.Starts, null);
                            }
                            EnterStage(s);
                            float[] receivedExtra = null;
                            if (s == 0)
                            {
                                // (The chunk's own rows: a node after the replay layer runs the kept rows of them.)
                                if (bound == null) BeginRotaryPositions(chunkStart, chunkRows);
                                if (receives)
                                {
                                    // The previous node's hand-off of this chunk (its last stage ran it in an earlier wavefront).
                                    StepTokens = chunkTokens;
                                    (inputs[i], carries[i], receivedExtra) = ReceiveNodeRows(rows);
                                }
                                else
                                {
                                    long t0 = Stopwatch.GetTimestamp();
                                    inputs[i] = EmbedStep(chunkTokens);
                                    _embTicks += Stopwatch.GetTimestamp() - t0;
                                }
                            }
                            else if (onDevice[s - 1] != null)
                            {
                                StepTokens = chunkTokens;
                                inputs[i] = onDevice[s - 1];
                                carries[i] = onDeviceCarry[s - 1];
                                extras[i] = onDeviceExtra[s - 1];
                                onDevice[s - 1] = onDeviceCarry[s - 1] = onDeviceExtra[s - 1] = null;
                            }
                            else
                            {
                                StepTokens = chunkTokens;
                                inputs[i] = CreateFloatTensor(handed[s - 1], rows, StreamWidth);
                                CountHostHandOff(inputs[i]);
                                if (handedCarry[s - 1] != null)
                                {
                                    carries[i] = CreateFloatTensor(handedCarry[s - 1], rows, StageCarryWidth);
                                    CountHostHandOff(carries[i]);
                                }
                            }
                            starts[i] = new[] { start };
                            counts[i] = new[] { rows };
                            var request = new GraphRequest { LastRowLogits = false, PromptChunks = MarksPromptChunks(true, counts[i]) };
                            PrepareWrites(slots, starts[i]);
                            steps[i] = new GraphStep(this, rows, slots, new[] { 0 }, counts[i], starts[i], false, false, record: true);
                            outputs[i] = EmitStep(steps[i], inputs[i], request, from, to, s == stages - 1 && !sends, carries[i],
                                s > 0 && extras[i] == null ? handedExtra[s - 1] : receivedExtra, extras[i], s > 0 ? extraLayouts[s - 1] : null);
                            _stageReplay = null;
                            Lap(ref traceTicks);
                            plans[i] = steps[i].Build(replayable: false, reorder: false);
                            GraphBuilds++;
                            Lap(ref buildTicks);
                        }
                        int begun = t < chunks ? Math.Min(chunk, prompts[pieceOf[t].Prompt].Count - pieceOf[t].From) : 0;
                        _pipelinedRowsBegun += begun;
                        try { RunWavefront(steps, plans, first); }
                        catch (Exception ex) when (!MayHaveRunInPart(ex))
                        {
                            _pipelinedRowsBegun -= begun;
                            throw;
                        }
                        Lap(ref runTicks);
                        GraphRuns += n;
                        PipelinedWavefronts++;
                        for (int i = 0; i < n; i++)
                        {
                            EnterStage(first + i);
                            CountDeviceRoutes(plans[i], outputs[i]);
                            HandOverDeviceRoutes(plans[i], outputs[i], starts[i], counts[i]);
                        }
                        // The hand-offs from the last stage down: a device hand-off orders the next stage's stream after the rows
                        // it takes, so stage s + 1's hand-off, made after stage s's, would order stage s + 2's next chunk after
                        // stage s's chunk too (direct CUDA over four A40s, a 512-token prompt in 256-row chunks: the third GPU
                        // waited 62 ms for the first GPU's second chunk, its own input long ready).
                        for (int i = n - 1; i >= 0; i--)
                        {
                            int s = first + i;
                            EnterStage(s);
                            if (s == stages - 1)
                            {
                                // This node's last stage hands its chunk on to the next node (it does not run the head).
                                if (sends)
                                    SendNodeStage(plans[i].Outputs[outputs[i].Hidden], outputs[i].CarryAt > 0 ? plans[i].Outputs[outputs[i].CarryAt - 1] : null,
                                        outputs[i].ExtraAt > 0 ? plans[i].Outputs[outputs[i].ExtraAt - 1] : null, handedRows[i]);
                                continue;
                            }
                            bool extraKept = _handed != null && s < _handed.Length && _handed[s].Extra != null;
                            handedExtra[s] = outputs[i].ExtraAt > 0 && !extraKept ? (float[])plans[i].Outputs[outputs[i].ExtraAt - 1].Clone() : null;
                            (onDevice[s], onDeviceCarry[s], onDeviceExtra[s], extraLayouts[s]) = HandOffStageAll(s, handedRows[i]);
                            if (onDevice[s] != null) continue;
                            onDeviceExtra[s]?.Dispose();
                            onDeviceExtra[s] = null;
                            handed[s] = (float[])plans[i].Outputs[outputs[i].Hidden].Clone();
                            handedCarry[s] = outputs[i].CarryAt > 0 ? (float[])plans[i].Outputs[outputs[i].CarryAt - 1].Clone() : null;
                        }
                    }
                    catch (InvalidOperationException ex) when (IsGraphAllocationFailure(ex) && MayNarrowChunks(chunk, narrowed))
                    {
                        stranded = StrandedChunks(prompts, pieceOf, t, first, last, chunk, inputs, carries, onDevice, onDeviceCarry, handed, handedCarry);
                        if (stranded == null) throw;
                        shortage = ex.Message;
                        untouched = Math.Min(t, chunks);
                    }
                    finally
                    {
                        Lap(ref handTicks);
                        for (int i = 0; i < n; i++)
                        {
                            steps[i]?.Dispose();
                            plans[i]?.Dispose();
                            inputs[i]?.Dispose();
                            carries[i]?.Dispose();
                            extras[i]?.Dispose();
                        }
                        Lap(ref freeTicks);
                    }
                }
                if (arenas >= 0 && shortage == null) LearnPromptRowBytes(arenas, Math.Min(chunk, total));
                if (StepPhaseLog && shortage == null)
                {
                    static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
                    Console.Error.WriteLine($"[graph] pipelined rows={total} prompts={prompts.Count} chunks={chunks} chunk={chunk} stages={stages} " +
                        $"trace={Ms(traceTicks):F1} build={Ms(buildTicks):F1} run={Ms(runTicks):F1} handoff={Ms(handTicks):F1} " +
                        $"dispose={Ms(freeTicks):F1} total={Ms(Stopwatch.GetTimestamp() - began):F1} ms");
                }
            }
            finally
            {
                _stageReplay = null;
                _forwardSw.Stop();
                runScope.Dispose();
                for (int s = 0; s < stages; s++)
                {
                    onDevice[s]?.Dispose();
                    onDeviceCarry[s]?.Dispose();
                    onDeviceExtra[s]?.Dispose();
                }
                ReleaseHandedRows();
                EnterStage(0);
            }
            if (shortage != null) FinishInNarrowerChunks(prompts, pieceOf, untouched, chunk, stranded, shortage, narrowed ?? new NarrowedChunks());
        }

        /// <summary>One wavefront's plans, the stages first .. first + n - 1: the GGML executor queues every device's graph
        /// before it waits for any (<see cref="IRankedGraphExecutor.RunRanked"/>); the tensor executors run them one after
        /// another, the last stage first: a direct-CUDA run returns with its device work queued unless it reads rows back. Its
        /// stages keep their rows on their devices for the next (HandOffStage), so no stage's run waits for its device; where
        /// rows pass through the host, each earlier stage runs while the later ones' work is queued (the first stage first,
        /// the second had started only once the first's rows were back).</summary>
        private void RunWavefrontPlans(GraphStep[] steps, CachedGraph[] plans, int first)
        {
            string error = null;
            bool ok = true;
            if (WavefrontAllocationFailureForTests?.Invoke(first, Array.ConvertAll(steps, step => step.Rows)) == true)
                throw new InvalidOperationException($"{Config.Architecture} pipelined prompt wavefront failed: failed to allocate the graph's compute memory (injected).");
            if (plans.Length == 1 || GraphExecutor is not IRankedGraphExecutor ranked || GraphExecutor is TensorGraphExecutor)
            {
                for (int i = plans.Length - 1; i >= 0 && ok; i--)
                {
                    EnterStage(first + i);
                    ok = steps[i].Run(plans[i].Plan);
                    if (!ok) error = $"stage {first + i}: {plans[i].Plan.LastError}";
                }
            }
            else
            {
                var runInputs = Array.ConvertAll(steps, step => step.RunInputs());
                var compiled = Array.ConvertAll(plans, p => p.Plan);
                // A stage's rows the next stage takes on its device stay there (as GraphStep.Run keeps them for one plan).
                var kept = new IGraphStageOutputs[steps.Length];
                for (int i = 0; i < steps.Length; i++)
                    if (steps[i].HandOffOutputs != null && compiled[i] is IGraphStageOutputs so && compiled[i] is not IGraphTensorOutputs)
                        (kept[i] = so).DeviceOutputs = KeptOutputs(steps[i].HandOffOutputs);
                EnterStage(first);
                long started = Stopwatch.GetTimestamp();
                try { ok = ranked.RunRanked(compiled, runInputs, exactSums: false, out error); }
                finally
                {
                    foreach (IGraphStageOutputs so in kept)
                        if (so != null) so.DeviceOutputs = null;
                }
                long ticks = Stopwatch.GetTimestamp() - started;
                for (int i = 0; i < steps.Length; i++) steps[i].CountRun(compiled[i], ticks / steps.Length, kept[i] != null ? steps[i].HandOffOutputs : null);
                if (ok)
                    for (int i = 0; i < steps.Length; i++)
                    {
                        if (kept[i] == null) continue;
                        EnterStage(first + i);
                        int[] h = steps[i].HandOffOutputs;
                        KeepHandedRows(kept[i].TakeOutput(h[0]), HandOffAt(h, 1) is int c and >= 0 ? kept[i].TakeOutput(c) : null,
                            HandOffAt(h, 2) is int x and >= 0 ? kept[i].TakeOutput(x) : null, steps[i].StageExtraLayout);
                    }
            }
            if (!ok)
                throw new InvalidOperationException($"{Config.Architecture} pipelined prompt wavefront (stages {first}-{first + plans.Length - 1}) failed: {error}");
        }

        /// <summary><see cref="RunWavefrontPlans"/>, whose rows count as written (<see cref="NoteRowsWritten"/>) unless nothing ran.</summary>
        private void RunWavefront(GraphStep[] steps, CachedGraph[] plans, int first)
        {
            bool ran = true;
            try { RunWavefrontPlans(steps, plans, first); }
            catch (Exception ex) when (!MayHaveRunInPart(ex)) { ran = false; throw; }
            finally
            {
                if (ran)
                    foreach (GraphStep step in steps) NoteRowsWritten(step.Slots, step.Starts, step.Counts);
            }
        }
    }
}
