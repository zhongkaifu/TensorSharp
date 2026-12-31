// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;

namespace TensorSharp.Graph
{
    /// <summary>What a backend's executor does beyond running a program.</summary>
    public sealed record GraphCapabilities
    {
        /// <summary>Its kernels read row-contiguous strided views directly (no contiguous copies needed).</summary>
        public bool StridedViews { get; init; }
        /// <summary>A prompt chunk's packed projection is one product whose row blocks its element-wise ops read where they lie
        /// (strided views, no copies), as decode rows' is; otherwise a chunk takes each block as its own product, so each is
        /// contiguous.</summary>
        public bool PackedProductBlocks { get; init; }
        /// <summary>A prompt chunk's attention copies none of its packed projection's blocks: its query/key prep runs as its ops
        /// over the blocks (the executor has no kernel for <see cref="GraphFusion.AttentionPrep"/>, whose ops begin with copies of
        /// q, k and v), and the sigmoid of a gated output reads the gate's block where it lies (ggml-metal's unary ops take
        /// row-contiguous strided rows; ggml-cuda's and ggml-vulkan's do not).</summary>
        public bool PromptBlocksInPlace { get; init; }
        /// <summary>An op may write its result in place inside a state leaf (<see cref="GraphNodeKind.Alias"/>).</summary>
        public bool InPlaceStateAlias { get; init; }
        /// <summary>A sliding-window attention over a capacity window or a ring (<see cref="GraphOp.FlashAttnExt"/> ip[3]: its band)
        /// reads its mask on the device as the selection it is, every run: the band's floor moves with each position, so a
        /// recorded decode step replays the band of the position it runs at (a mask classified from its host values would
        /// replay the recorded position's floor). Only for windows this executor attends that way
        /// (<see cref="IGraphExecutor.AttendsCapacityWindows"/>).</summary>
        public bool BandMasksOnDevice { get; init; }

        /// <summary>A verify window's recurrence writes only its rows' outputs and saves its scan inputs (a gated delta rule
        /// with destination leaf 6), the live state read and left as it was: the commit steps the kept rows on it again, in
        /// place (the direct engines' verify scan and replay). Elsewhere the window keeps a state after every row.</summary>
        public bool WindowStateInPlace { get; init; }
        /// <summary>The widest verify window that runs so (<see cref="WindowStateInPlace"/>), which is also the room a slot keeps for
        /// the saved inputs: a wider one keeps a state after every row.</summary>
        public int WindowStateRows { get; init; } = 8;
        /// <summary>The widest verify window for which it serves <see cref="GraphFusion.DeltaNetStep"/>, a gated delta-net layer's
        /// whole mixer as one operation, for the windows of one sequence or of several at once, as it does for the rows of decoding
        /// sequences; 0 where it has no such operation. A family emits the region, and the windows' in-projection as one packed
        /// product, only up to it.</summary>
        public int DeltaNetStepRows { get; init; }
        /// <summary>It serves <see cref="GraphFusion.DeltaProduct"/> and <see cref="GraphFusion.DeltaProductCommit"/> for verify windows whose
        /// proposals branch, at the cost of a chain's.</summary>
        public bool BranchingDeltaProducts { get; init; }
        /// <summary>The most rows a sequence may have in a step for which it serves <see cref="GraphFusion.StepAttention"/>, a layer's
        /// attention over dense F16 caches as one operation for every sequence of the step, and <see cref="GraphFusion.BatchedQsaKeys"/>,
        /// <see cref="GraphFusion.RingStepAttention"/> and <see cref="GraphFusion.RingKeys"/> for as many rows; 0 where it has no such
        /// operation.</summary>
        public int StepAttentionRows { get; init; }
        /// <summary>The most rows a step may have, all sequences' together, for which the experts of a layer with their routing are one
        /// operation of kernels made for few rows; 0 where it has no such operation, and a step's cost then follows its rows.</summary>
        public int StepExpertRows { get; init; }
        /// <summary>A verify window's delta-net regions (prep, gated norm) read their inputs where a packed in-projection put
        /// them, a packed row apart: the window takes the projection as one product, as decode rows do, instead of a product
        /// per row block.</summary>
        public bool WindowRegionsReadPackedRows { get; init; }
        /// <summary>Several sequences' query/key prep and cache writes run as one attention prep region
        /// (GraphFusion.AttentionPrep with each further sequence's caches and write rows) in one kernel; a family emits that
        /// region only for such an executor, and elsewhere each sequence's rows take the ops a step of several sequences
        /// always emitted.</summary>
        public bool SequencePrepRegions { get; init; }
        /// <summary>Its recorded steps bind a slot's buffers: a request that runs in a new slot relocates or records them again
        /// (tens of milliseconds a step shape), so a finished request is retained as a copy and its slot serves the next.</summary>
        public bool SlotBoundRecordings { get; init; }
        /// <summary>Its plans move from one request's caches and states to another's (<see cref="IRelocatableGraphPlan"/>).</summary>
        public bool RelocatesPlans { get; init; }
        /// <summary>Reordering independent work pays off (and is safe) on this device.</summary>
        public bool ConcurrencyReorder { get; init; }
        /// <summary>The bucket a decode step's padded attention window grows by (a window's programs replay).</summary>
        public int DecodeWindowRows { get; init; } = 256;
        /// <summary>The same for a step with more rows of a sequence than a replayed one has (a prompt chunk's window,
        /// <see cref="PaddedCacheAttention"/>): its program is built for it, so the window need only be what the attention asks for.
        /// 0: <see cref="DecodeWindowRows"/>.</summary>
        public int ChunkWindowRows { get; init; }
        /// <summary>Consecutive runs of a verify plan needed to warm its native capture, when prewarming is requested.</summary>
        public int VerifyCaptureWarmupPasses { get; init; } = 1;
        /// <summary>The widest verify window of one sequence whose rows it computes as closely as a decode step's: a copy of the
        /// sequence's context may take one that wide. Past the drafters' windows a step may count as a prompt chunk, whose products
        /// are coarser (the direct CUDA executor's NVFP4 products quantize a chunk's activations to four bits, not eight).</summary>
        public int VerifyWindowRows { get; init; } = 16;
        /// <summary>Prompt chunks write K/V by row index (no copy into a strided cache view).</summary>
        public bool IndexedCacheWrites { get; init; }
        /// <summary>A prompt chunk that attends its own fresh K/V rows takes them as the permuted views of its projections: it
        /// writes them into the caches by index from those views, and its attention (and the concatenation with the cached
        /// prefix) reads them where they lie, instead of contiguous copies of every chunk's K and V first. For executors whose
        /// set_rows, concat and flash attention read rows at any strides (ggml-cpu).</summary>
        public bool FreshRowViews { get; init; }
        /// <summary>A prompt chunk over an F16 or block-quantized K/V cache is written by row index and attends the
        /// cache's window padded to <see cref="ChunkWindowRows"/>, as decode does, instead of its own fresh F32 rows:
        /// the device's fast attention needs reduced-precision K/V in whole windows. An F32 cache keeps the fresh rows
        /// (exact, and no faster that way).</summary>
        public bool PaddedCacheAttention { get; init; }
        /// <summary>K/V caches may be block-quantized (Q8_0, Q4_0): views and writes address their blocks.</summary>
        public bool QuantizedKvCache { get; init; }
        /// <summary>It runs <see cref="GraphOp.MoeHostExperts"/>: routed experts computed from host memory at a
        /// pause in the program.</summary>
        public bool HostExperts { get; init; }

        /// <summary>A decode step's <see cref="GraphOp.MoeHostExperts"/> stays on the device's stream (the host answers a
        /// doorbell while the device waits), so a step with host experts can be recorded and replayed.</summary>
        public bool RecordsHostExperts { get; init; }

        /// <summary>The executor's kernels take a family's fusion regions at any row count, decode rows too (a family marks
        /// some regions for prompt chunks only, where the backends that fuse them had prompt-width kernels).</summary>
        public bool RegionsAtAnyWidth { get; init; }
        /// <summary>A compiled plan is worth keeping to run again (a replayable program is cached and
        /// looked up by its signature); otherwise every step is recorded and compiled once.</summary>
        public bool Replays { get; init; } = true;
        /// <summary>Its products of several rows may take their F32 operands in F16, where a value past 65504 is infinite
        /// (ggml-vulkan's matrix-matrix kernels on a device with F16 arithmetic; an F32 operand request is refused there). A
        /// family's product of rows that are not normalized (a residual stream, a sum of streams, a gated MLP's intermediate)
        /// then takes a row past an L2 norm of 4096 scaled down to it and scales the result back (StandardDecoderModel.HalfSafeRows).</summary>
        public bool HalfOperandProducts { get; init; }
        /// <summary>Leaves are bound by their host bytes (GGML's device caches are keyed by host
        /// address); otherwise by the leaf's object (<see cref="GraphNode.Handle"/>), and a leaf's
        /// <see cref="GraphNode.Data"/> is only an identity.</summary>
        public bool BindsHostPointers { get; init; }
        /// <summary>A leaf bound by its host bytes is computed on through a copy in the device's own memory, moved to and from
        /// the host by syncs; false where the device computes in memory the host reads too: the host bytes themselves (the CPU;
        /// weights on Metal), or for a state on Metal a copy of them in a shared buffer.</summary>
        public bool SeparateDeviceCopies { get; init; }
        /// <summary><see cref="GraphOp.ByteLookup"/> expands packed bytes on the device in an ordinary single-device graph.</summary>
        public bool DeviceByteLookup { get; init; }
        /// <summary>Supports an IQ4_NL input leaf consumed by GetRows with FP32 output and a width divisible by 256.</summary>
        public bool DeviceIq4NlLookup { get; init; }
        /// <summary>A program may end in each row's greedy token (a top-1 over the logits, a tie to the lower id), read
        /// back as its F32 value: a greedy verify then reads an id a row instead of the vocabulary's logits. The head is
        /// <see cref="GraphOp.TopK"/> with Ip { 1, 1 } (k 1, greedy) read through a <see cref="GraphOp.Cont"/> as one float a
        /// row; an executor lowers it to whatever gives exactly those ids (GGML: each row's top candidates on the device,
        /// the lowest id of the largest taken on the host, a row whose candidates all tie read in full).</summary>
        public bool GreedyIdOutputs { get; init; }
        /// <summary>A greedy head (<see cref="GreedyIdOutputs"/>) costs no more in a program that pauses for experts on the host.
        /// False where it then sorts whole rows of logits (ggml_metal: TensorSharp's top-k runs in graphs without pauses).</summary>
        public bool GreedyIdsBesideHostExperts { get; init; }
        /// <summary>The draft chain can read its top candidates and their logits without a host scan of the full vocabulary.</summary>
        public bool DeviceDraftTopK { get; init; }
        /// <summary>The executor has kernels of its own for the products of <see cref="GraphProgram.TokenInt8Activations"/> on this
        /// device: a verify window's rows, to 16, stream the weights once, as one row does.</summary>
        public bool TokenInt8Products { get; init; }
        /// <summary>A greedy head (<see cref="GreedyIdOutputs"/>) may take a second source, an F32 [vocab] mask of -0 (kept) and
        /// -inf (suppressed) added to every row before the pick: the ids are then the host argmax over the logits with the
        /// suppressed tokens' set to -inf, as TokenSampler sets them.</summary>
        public bool GreedyIdSuppression { get; init; }
        /// <summary>An F16 causal mask input may arrive as its pattern (a <see cref="CausalMaskInput"/> as the input's handle,
        /// no host bytes): the executor classifies it from the pattern and makes its values only for an op that reads them.
        /// The pattern can describe token keys or keys over completed token blocks.
        /// The shared runtime gives prompt chunks' masks so (more rows than a verify window: never replayed, advanced or
        /// recorded); decode rows and verify windows keep their host values, which their advances move on.</summary>
        public bool StructuralCausalMasks { get; init; }
        /// <summary>Serves <see cref="GraphFusion.InklingAttention"/> regions (a relative-bias attention whose keys are
        /// found from the positions: no mask, no distance index) as one kernel.</summary>
        public bool RelativeBiasAttention { get; init; }
        /// <summary>Runs a gated delta-net layer's decode step over several sequences, each on its own window and state, as one
        /// dispatch (<see cref="GraphFusion.DeltaNetStep"/>, <see cref="DeltaNetStepRows"/>) or two
        /// (<see cref="GraphFusion.DeltaNetDecodeConvs"/> and <see cref="GraphFusion.DeltaNetDecodeScans"/>). A family emits the
        /// batched form only where this holds: as ops it costs more than its per-sequence form.</summary>
        public bool BatchedDeltaNetDecode { get; init; }
        /// <summary>The batched decode attention and K/V stores (<see cref="IGraphExecutor.TakesBatchedDenseDecodeAttention"/>,
        /// <see cref="IGraphExecutor.TakesBatchedDecodeKvStores"/>) also take sliding windows, rings past their first lap, and
        /// the caches KV-shared layers attend: any window of cells under its mask.</summary>
        public bool BatchedDecodeSlidingWindows { get; init; }
        /// <summary>Serves <see cref="GraphFusion.SequenceRowWrites"/> and <see cref="GraphFusion.SequenceRowReads"/> regions (each
        /// sequence's rows into and out of a cache of its own) as one dispatch each, so what a family computes from them runs once
        /// over every sequence's rows. A family emits them only where this holds: as ops they cost more than its per-sequence
        /// form.</summary>
        public bool SequenceCacheRows { get; init; }
        /// <summary>Runs <see cref="GraphFusion.DeltaNetPrefillScans"/> over ragged FP32 GDN states.</summary>
        public bool BatchedDeltaNetPrefill { get; init; }
        /// <summary>Prefill scans can return all score rows for a single contiguous gated normalization.</summary>
        public bool FlatDeltaNetPrefill { get; init; }
        /// <summary>One-shot prompt graphs can run <see cref="GraphFusion.PrefillCausalConvSilu"/>
        /// directly on the activation rows and the preceding history.</summary>
        public bool PrefillCausalConvSilu { get; init; }

        /// <summary>Fuse a leading group of 128-wide L2 norms into one-shot causal convolution.</summary>
        public bool PrefillCausalConvL2Norm { get; init; }

        /// <summary>Read a recurrent prompt's four Q8_0 projections from one packed product.</summary>
        public bool PackedDeltaNetPrefillProjection { get; init; }
        /// <summary>Read every sequence's recurrent projections from one packed product over a prompt batch.</summary>
        public bool PackedRaggedDeltaNetPrefillProjection { get; init; }
        /// <summary>One-shot QSA prefill can pass its selected cell list directly to the attention kernel.</summary>
        public bool SparsePrefillSelectedCells { get; init; }
        /// <summary>The prefill indexer can read a strided view of complete F16 key pools in cache order.</summary>
        public bool StridedPrefillIndexKeys { get; init; }
        /// <summary>A QSA verify can score F16 pooled keys in place with a strided view of the index cache.</summary>
        public bool StridedVerifyIndexKeys { get; init; }
        /// <summary>A one-row QSA decode can give its selected cache rows to indexed flash attention.</summary>
        public bool SparseDecodeSelectedCells { get; init; }
        /// <summary>Runs <see cref="GraphFusion.PrefillRowJoin"/> as a single dispatch.</summary>
        public bool PrefillRowJoin { get; init; }
        /// <summary>One-shot prompt graphs can return exact greedy IDs for their final rows.</summary>
        public bool GreedyPromptIds { get; init; }
    }

    /// <summary>A stable identity for a storage object, for program signatures of executors that bind
    /// leaves by object (taking a device storage's host pointer would sync it).</summary>
    public static class GraphIdentity
    {
        private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<object, object> s_ids = new();
        private static long s_next = 1L << 40;

        public static IntPtr Of(object storage, long offset = 0)
        {
            object id = s_ids.GetValue(storage, _ => System.Threading.Interlocked.Increment(ref s_next));
            return new IntPtr(((long)id << 8) + offset);
        }
    }

    /// <summary>
    /// A backend's graph executor: the plugin through which every model runs. It compiles a
    /// backend-neutral <see cref="GraphProgram"/> into a plan for its devices and keeps the
    /// leaves' bytes coherent between the host and the device.
    /// </summary>
    public interface IGraphExecutor
    {
        GraphCapabilities Capabilities { get; }

        /// <summary>Compile <paramref name="program"/>; throws <see cref="NotSupportedException"/> when it
        /// uses something this backend cannot run.</summary>
        IGraphPlan Compile(GraphProgram program);

        /// <summary>The newest bytes of a state leaf at <paramref name="data"/> are copied back to the host.</summary>
        void SyncToHost(IntPtr data, long bytes);

        /// <summary>What runs and commits left queued for the device has run when this returns (nothing to do where they wait).</summary>
        void FinishQueuedWork() { }

        /// <summary>The host bytes at <paramref name="data"/> changed (or are being freed): drop device copies.</summary>
        /// <remarks>An executor that <see cref="GraphCapabilities.BindsHostPointers"/> keys the device copy of a weight or
        /// state leaf by the address and size of its host bytes alone, and keeps it after the plan is gone. A caller that
        /// frees, re-pins or rewrites such bytes calls this first. Otherwise the next bytes of the same size at that
        /// address bind the old copy and compute with the old values, with no error. Those bytes can be an array pinned
        /// again where the GC reused the address, or a recycled pool block.</remarks>
        void Invalidate(IntPtr data);

        /// <summary>A weight the model reads only through its products (an untied LM head, never gathered by rows), by its
        /// cache key: the executor may keep it in a layout only its own products read. False where it keeps the weight as it
        /// is.</summary>
        bool KeepForProductsOnly(IntPtr weightKey) => false;

        /// <summary>A weight only a drafter reads: its products make proposals a verify checks, in whichever step they run, so
        /// they may take the kernels a <see cref="Drafting"/> step's products take there too (the trunk's prompt step that writes
        /// a block drafter's ring). False where the executor runs them as any other weight's (it reads nothing of the weight:
        /// a weight's device cache key is made on first use by the executors that key on it).</summary>
        bool MarkDrafterWeight(IGraphWeight weight) => false;

        /// <summary>Make <paramref name="weights"/> resident on the device now, through the backend's bulk uploader, so the first
        /// program that binds them (as weight leaves of the same host bytes) uploads nothing: a component's load (a diffusion
        /// denoiser's weights before its first step). Returns how many were copied now; 0 where the executor binds weights as
        /// its programs reach them (it keeps no device copies, or reads host memory in place).</summary>
        int Preload(IReadOnlyList<IGraphWeight> weights, string tag) => 0;

        /// <summary><see cref="Preload"/> for the projections of a wide-token program (<see cref="GraphProgram.WideTokenProducts"/>;
        /// <paramref name="profile"/> its family's tuning, or null for the backend's defaults): the executor may make them
        /// resident in the form its wide products read instead of as stored. With <c>--diffusion-products int8</c> the GGML
        /// executor makes each weight's rotated INT8 rows here, once, and keeps them in the stored weight's place.</summary>
        int PreloadWide(IReadOnlyList<IGraphWeight> weights, string tag, GraphWideTokenProfile? profile) => Preload(weights, tag);

        /// <summary>The device bytes <paramref name="weight"/> takes when it is made resident as a wide-token program's
        /// projection (<see cref="PreloadWide"/>): its stored bytes, or those of the form the executor holds it in (the GGML
        /// executor's rotated INT8 rows with <c>--diffusion-products int8</c>: a byte a value and a peak a row). What a
        /// residency plan counts for it.</summary>
        long WideWeightBytes(IGraphWeight weight, GraphWideTokenProfile? profile) => weight.Bytes;

        /// <summary>Run <paramref name="weight"/>'s product over zero rows once for each count in <paramref name="rows"/>, the
        /// results discarded, so whatever a product of that many rows loads at its first launch (a library's kernels the driver
        /// loads lazily) is loaded before a request's step runs it. False where the executor does nothing.</summary>
        bool WarmProducts(IGraphWeight weight, IReadOnlyList<int> rows) => false;

        /// <summary>Which of its own kernels the executor found, as a step asked for them, that the device does not run, a bit for each
        /// kind: that step fails, and the programs compiled after it are without them. 0 while there are none.</summary>
        int KernelsLeftOut => 0;

        /// <summary>Load, on the calling thread, the kernel code this executor's first steps would otherwise load on their way
        /// (modules it loads at first use): a model's load runs it on a thread of each device's own while its weights go resident.
        /// <paramref name="experts"/>: the model has routed experts. Nothing where the executor loads nothing lazily.</summary>
        void PreloadKernels(bool experts) { }

        /// <summary>Minimum retained state-leaf size for a draft chain with an exact device embedding lookup.
        /// Zero when the executor cannot retain the chain between plans or match the host lookup.</summary>
        int DraftChainStateMinimumBytes(int embeddingFormat, long embeddingWidth) => 0;

        /// <summary>Whether decode rows and short chunks over a K/V cache of <paramref name="kvFormat"/> with
        /// <paramref name="headDim"/>-wide heads may attend their slot's whole capacity as their padded window: the executor's
        /// kernels then compute, from the rows' written length (read on the device when the step is recorded), what the window
        /// of <see cref="GraphCapabilities.DecodeWindowRows"/>-row buckets around that length computes, bit for bit - so one
        /// recorded step of a width serves every position of its slot. False where a window's width shapes the arithmetic.</summary>
        bool AttendsCapacityWindows(int headDim, int kvFormat) => false;

        /// <summary>A scope in which a one-shot step's run hands the host nothing back returns with its device work queued, so
        /// the host traces and builds the next step while the device runs this one (a prompt's steps of one sequence, as
        /// llama.cpp's scheduler overlaps a prompt's ubatches): the work is waited for before anything reads, releases or
        /// rewrites what it touches, and when the scope ends. Null where every run completes before it returns.</summary>
        IDisposable? OverlapSteps() => null;

        /// <summary>Whether to overlap a shared expert's unscaled BF16 SwiGLU with its routed experts during decode.
        /// A model can qualify for the backend's legacy opt-in.</summary>
        bool TakesSharedExpertDecodeOverlap(int rows, long hidden, long feedForward, bool legacyEligible) => false;

        /// <summary>Whether the executor overlaps an unscaled shared expert of the given weight format.</summary>
        bool TakesSharedExpertDecodeOverlap(int rows, long hidden, long feedForward, bool legacyEligible, int weightFormat)
            => weightFormat == GraphFormat.BF16 && TakesSharedExpertDecodeOverlap(rows, hidden, feedForward, legacyEligible);

        /// <summary>Expands selected embedding rows from their stored format to F32 inside a prompt graph.</summary>
        bool TakesPackedPromptEmbedding(int format, long width) => false;

        /// <summary>Whether the executor takes a hyper-connection read over one decode row per sequence.</summary>
        bool TakesDecodeHyperConnectionRead(int rows, int hidden, int streams, int lowRank) => false;

        /// <summary>Whether a decode hyper-connection scatter prepares normalization and injection for its next read.</summary>
        bool TakesDecodeHyperConnectionScatter(int rows, int hidden, int streams) => false;

        /// <summary>Whether a prompt hyper-connection scatter can prepare its next F32 grouped normalization.</summary>
        bool TakesPrefillHyperConnectionNorm(int rows, int hidden, int streams) => false;

        /// <summary>Whether a model's whole-forward graphs may hold their K/V caches in <paramref name="kvFormat"/> (a
        /// <see cref="GraphFormat"/>) with <paramref name="keyDim"/>-wide keys and <paramref name="valueDim"/>-wide values: F32 and
        /// F16 always, the block-quantized Q8_0 and Q4_0 where every view and write addresses their blocks
        /// (<see cref="GraphCapabilities.QuantizedKvCache"/>). An executor whose attention kernels and row writes read and write a
        /// block format without the generic views of it (direct CUDA's q8_0) says so here.</summary>
        bool TakesKvCacheFormat(int kvFormat, int keyDim, int valueDim)
            => kvFormat is GraphFormat.F32 or GraphFormat.F16
               || (kvFormat is GraphFormat.Q8_0 or GraphFormat.Q4_0 && Capabilities.QuantizedKvCache);

        /// <summary>Batch a linear cache update for one row per sequence. The keys and values have their own
        /// state and a write index per sequence.</summary>
        bool TakesBatchedDecodeKvStores(int sequences, int keyDim, int valueDim, int kvHeads, int kvFormat) => false;

        /// <summary>Batch plain masked flash attention for one query row per sequence, without an attention sink.</summary>
        bool TakesBatchedDenseDecodeAttention(int sequences, int keyDim, int valueDim, int heads, int kvHeads, int kvFormat) => false;

        /// <summary>Whether it runs <see cref="GraphFusion.StepAttention"/> (<see cref="GraphCapabilities.StepAttentionRows"/>) over heads of
        /// this shape. Each row then ends at its own cell, and the region's window may be the whole cache at no cost.</summary>
        bool TakesStepAttention(int headDim, int heads, int kvHeads) => false;

        /// <summary>Whether such a region may also select the cells its rows see (<see cref="GraphFusion.SelectedStepAttention"/>), by index
        /// keys of this width, so many queries a row and blocks of so many cells.</summary>
        bool TakesStepSelection(int indexDim, int queries, int block) => false;

        /// <summary>Host work to run while the device runs the next recorded step: after its launch, before anything waits for
        /// its outputs (a recorded step leaves the host idle for its whole run). False where the executor runs no recorded
        /// steps to hide it behind: the caller then does the work itself, or not at all.</summary>
        bool RunWhileNextRecordedStepRuns(Action work) => false;

        /// <summary>The steps run now are a drafter's: its proposals are verified, not trusted, so its products need not be
        /// row-invariant (a verify window's rows a plain decode step's bit for bit) and may take faster kernels whose last
        /// bits vary. Set around a draft step's runs, its recordings' included.</summary>
        bool Drafting { get => false; set { } }

        /// <summary>A decode-shaped step forwards one token per live request. An executor may choose a whole-forward
        /// replay if it can retain the program's exact state bindings.</summary>
        bool BatchedTokenDecode { get => false; set { } }

        /// <summary>The sequences of the steps run now (0: not said). Set around a step's runs, its recordings' included: an
        /// executor whose row-invariant products cost more past a few rows keeps them for the rows of one sequence's window
        /// (several sequences' rows past them take its multi-row products, as they did before).</summary>
        int StepSequences { get => 0; set { } }

        /// <summary>The run attributes in effect as one value.</summary>
        GraphRunContext RunContext => new(Drafting, StepSequences) { BatchedTokenDecode = BatchedTokenDecode };

        /// <summary>Runs the steps of the returned scope under <paramref name="context"/> and restores the context before it when
        /// the scope ends (D07: an explicit, immutable run context instead of each caller setting and restoring the
        /// executor's attributes).</summary>
        GraphRunScope EnterRun(GraphRunContext context)
        {
            GraphRunContext previous = RunContext;
            Drafting = context.Drafting;
            StepSequences = context.StepSequences;
            BatchedTokenDecode = context.BatchedTokenDecode;
            return new GraphRunScope(this, previous);
        }
    }

    /// <summary>The attributes of the steps an executor runs now (D07): whether they are a drafter's
    /// (<see cref="IGraphExecutor.Drafting"/>) and how many sequences they carry (<see cref="IGraphExecutor.StepSequences"/>,
    /// 0: not said). Immutable; entered for a scope with <see cref="IGraphExecutor.EnterRun"/>.</summary>
    public readonly record struct GraphRunContext(bool Drafting, int StepSequences)
    {
        public bool BatchedTokenDecode { get; init; }
    }

    /// <summary>The scope of a <see cref="GraphRunContext"/> (<see cref="IGraphExecutor.EnterRun"/>): disposing it restores the
    /// context that was in effect before.</summary>
    public readonly struct GraphRunScope : IDisposable
    {
        private readonly IGraphExecutor? _executor;
        private readonly GraphRunContext _previous;

        internal GraphRunScope(IGraphExecutor executor, GraphRunContext previous)
        {
            _executor = executor;
            _previous = previous;
        }

        public void Dispose()
        {
            if (_executor == null) return;
            _executor.Drafting = _previous.Drafting;
            _executor.StepSequences = _previous.StepSequences;
            _executor.BatchedTokenDecode = _previous.BatchedTokenDecode;
        }
    }

    /// <summary>A compiled program. Outputs are the plan's arrays, rewritten by each run.</summary>
    public interface IGraphPlan : IDisposable
    {
        float[][] Outputs { get; }

        /// <summary>Run with <paramref name="inputs"/>' values (node, host bytes, byte count); false with
        /// <see cref="LastError"/> set on failure.</summary>
        bool Run(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes);

        /// <summary>As <see cref="Run(ReadOnlySpan{int}, ReadOnlySpan{IntPtr}, ReadOnlySpan{long})"/>, with an
        /// optional object per input (a <see cref="Tensor"/> an executor binding objects reads directly).</summary>
        bool Run(ReadOnlySpan<int> inputs, ReadOnlySpan<IntPtr> data, ReadOnlySpan<long> bytes, ReadOnlySpan<object> handles)
            => Run(inputs, data, bytes);

        /// <summary>Run a program without inputs or outputs, on state that lives on the device (a recurrent state's commit): an
        /// executor may return with its work queued, and the next plan then runs behind it without a wait (ggml_metal). Host code
        /// that reads or writes such state asks its storage first (<see cref="Storage.EnsureHostReadable"/>), as after any run. A
        /// failure on the device may only surface with the next run.</summary>
        bool RunQueued() => Run(ReadOnlySpan<int>.Empty, ReadOnlySpan<IntPtr>.Empty, ReadOnlySpan<long>.Empty);

        /// <summary>Leaf <paramref name="node"/> is bound to device memory that outlives a run.</summary>
        bool IsLeafResident(int node);

        string LastError { get; }
    }

    /// <summary>Receives a program's entries as they are recorded (node index -1 for entries that are
    /// not nodes), and each input leaf's per-run value right after the leaf.</summary>
    public interface IGraphSink
    {
        void Entry(int node, in GraphNode entry);
        void InputData(int node, IntPtr data, long bytes, object handle);
    }

    /// <summary>
    /// A program that runs as it is recorded: its nodes are evaluated as they arrive (the emitting code
    /// runs inside <see cref="Execute"/>, on the backend's thread), and <see cref="IGraphPlan.Run"/>
    /// then only reads the outputs. For executors whose plans would not replay anyway, so recording
    /// overlaps the device's work instead of preceding it.
    /// </summary>
    public interface IGraphStream : IGraphSink, IGraphPlan
    {
        bool Execute(Func<bool> body);
    }

    /// <summary>An executor that can also run programs as they are recorded.</summary>
    public interface IStreamingGraphExecutor : IGraphExecutor
    {
        /// <summary>A stream for one step. <paramref name="template"/>, when given, is a recorded program of
        /// the same kind: the stream releases each node's tensors after its last reader (it checks that the
        /// step matches the template node by node, and keeps everything to the end where it does not).</summary>
        IGraphStream OpenStream(GraphProgram? template = null);
    }

    /// <summary>One rank's inputs for <see cref="IRankedGraphExecutor.RunRanked"/>: the input nodes with their per-run
    /// host bytes and byte counts.</summary>
    /// <summary>A plan run's inputs: each input node's host bytes and, for executors that bind tensors by object, its handle
    /// (null where the step bound none).</summary>
    public readonly record struct GraphRunInputs(int[] Nodes, IntPtr[] Data, long[] Bytes, object[]? Handles = null);

    /// <summary>
    /// An executor whose compiled plans of one tensor-parallel step run together: plan r, compiled on rank r, runs
    /// with its inputs while every rank pauses at each <see cref="GraphOp.AllReduce"/> to sum the partial in place
    /// (on the devices where the backend has a collective), then continues: one executor compiles every rank's plan (GGML).
    /// The tensor executors compile each rank's plan on its own executor and run them so (TensorGraphExecutor.RunRanked).
    /// </summary>
    public interface IRankedGraphExecutor : IGraphExecutor
    {
        /// <summary>Whether steps over groups of <paramref name="ranks"/> devices can run here: the executor's devices split into
        /// <paramref name="groups"/> such groups in device order (a hybrid placement's whole-layer stages; one: tensor
        /// parallelism over every device), and their collective is up.</summary>
        bool RunsRanks(int ranks, int groups = 1);

        /// <summary>Whether the ranks' all-reduces within a group of <paramref name="ranks"/> devices (of <paramref name="groups"/>)
        /// go through host memory (ggml-vulkan's collective, a CUDA group whose NCCL / peer path is not usable, or a stage's
        /// devices inside a larger group). Each step then pays a host round trip a reduction, so the runtime takes wider prompt
        /// steps there (<c>StandardDecoderModel.RingStepRowsForPlacement</c>).</summary>
        bool RanksSumOnHost(int ranks, int groups = 1);

        /// <summary>Compile <paramref name="program"/> for device <paramref name="rank"/> of the executor's devices.</summary>
        IGraphPlan CompileForRank(GraphProgram program, int rank);

        /// <summary>Run every rank's plan together; false with <paramref name="error"/> on failure. The plans are one group's,
        /// in rank order, compiled for consecutive devices. <paramref name="exactSums"/>: sum the partials in F32 whatever the
        /// transport would round (a fast transport may carry large sums in BF16).</summary>
        bool RunRanked(IGraphPlan[] plans, GraphRunInputs[] inputs, bool exactSums, out string error);

        /// <summary>
        /// <see cref="RunRanked(IGraphPlan[], GraphRunInputs[], bool, out string)"/> for one node of a multi-node tensor-parallel
        /// group: each boundary's partial, once this node's ranks are summed (a gathered exchange's other nodes' shares zeros), is
        /// summed over the nodes by <paramref name="crossNode"/> (in place, count floats) before every local rank takes it. An
        /// executor that cannot reduce across nodes refuses (the default).
        /// </summary>
        bool RunRanked(IGraphPlan[] plans, GraphRunInputs[] inputs, bool exactSums, Action<float[], int> crossNode, out string error)
        {
            if (crossNode == null) return RunRanked(plans, inputs, exactSums, out error);
            error = $"{GetType().Name} reduces no ranks across nodes";
            return false;
        }

        /// <summary>Whether this executor reduces its ranks across nodes (the reducer overload of RunRanked).</summary>
        bool RunsRanksAcrossNodes => false;
    }

    /// <summary>A plan that can leave a whole-layer stage's rows on its device for the next stage (<see cref="DeviceOutputs"/>,
    /// then <see cref="TakeOutput"/> of those, which an <see cref="IGraphStageHandoff"/> hands over). The GGML plans are only
    /// this: every other output of theirs is read back to the host.</summary>
    public interface IGraphStageOutputs
    {
        /// <summary>Output <paramref name="index"/> of the last run (the caller owns it).</summary>
        Tensor TakeOutput(int index);

        /// <summary>
        /// The outputs the next runs keep on the device while <see cref="KeepTensors"/> is false, each taken after a run with
        /// <see cref="TakeOutput"/>; the others are read back to the host as usual (null: none). A whole-layer stage's rows go
        /// to the next stage's device this way while its diagnostic captures and routes still reach the host: a run that reads
        /// nothing else back returns with its device work queued instead of waiting for it. An output kept and not taken
        /// before the next run is released then.
        /// </summary>
        int[]? DeviceOutputs
        {
            get => null;
            set { if (value != null) throw new NotSupportedException($"{GetType().Name} reads every output back to the host."); }
        }
    }

    /// <summary>A plan whose outputs can stay on the device: set <see cref="KeepTensors"/> before a run and
    /// take each output as a tensor after it (no host copy, no wait for the device).</summary>
    public interface IGraphTensorOutputs : IGraphStageOutputs
    {
        bool KeepTensors { get; set; }
    }

    /// <summary>How a stage's rows reached the next stage's device (<see cref="IGraphStageHandoff.HandOff"/>).</summary>
    public enum GraphHandOffPath : byte
    {
        /// <summary>Not handed over on the devices: the caller reads the rows back to the host.</summary>
        None,
        /// <summary>A copy within one memory (both stages on one device, or the host memory a managed executor computes in).</summary>
        SameDevice,
        /// <summary>A peer copy between the two devices, ordered on their streams (no host wait).</summary>
        Peer,
        /// <summary>Through a reused page-locked host buffer, ordered on the two devices' streams (no host wait): devices
        /// without verified peer access.</summary>
        HostStaged,
    }

    /// <summary>
    /// An executor whose results can go to another device without the host reading them: a layer split's stage hands its
    /// rows to the next stage's device as a tensor (no managed array, no host wait where the devices order the copy).
    /// </summary>
    public interface IGraphStageHandoff
    {
        /// <summary>Whether rows this executor's runs keep on its device can be handed to <paramref name="target"/>'s device.</summary>
        bool HandsOffTo(IAllocator target);

        /// <summary>A copy of <paramref name="rows"/> (a contiguous F32 tensor this executor's run kept) on <paramref name="target"/>
        /// (the caller owns it), ordered after the work that wrote <paramref name="rows"/> and before anything later that reuses
        /// <paramref name="rows"/>' memory: the caller may release <paramref name="rows"/> as soon as this returns. Null where
        /// <see cref="HandsOffTo"/> is false. <paramref name="path"/> says how it moved.</summary>
        Tensor? HandOff(Tensor rows, IAllocator target, out GraphHandOffPath path);
    }

    /// <summary>
    /// What an executor's runs actually ran, summed since the last <see cref="IGraphPathCensus.TakePathCounts"/>: which weight
    /// products took a device kernel and which ran on the host, why, over how many rows, and what that moved and waited for;
    /// beside them the routed experts a placement keeps on the host on purpose (not a fallback). Plain counters a run adds to,
    /// read only by censuses (StandardDecoderModel.StepCensus), never by anything the runtime decides.
    /// </summary>
    public struct GraphPathCounts
    {
        /// <summary>Weight products the runs' ops took (MulMat over a weight, a routed expert's, a LoRA linear's parts), on
        /// any path.</summary>
        public long Products;
        /// <summary>Products multiplied on the host CPU (TensorGraphExecutor.HostProduct): the activations read back, the
        /// managed kernels, the result written up. Unexpected on an executor with a device kernel for every format it runs.</summary>
        public long HostProducts;
        /// <summary>The bytes those host products moved across: their rows down and their results up.</summary>
        public long HostProductBytes;
        /// <summary>The fewest and most rows a host product took (both 0: none ran).</summary>
        public long HostProductRowsMin, HostProductRowsMax;
        /// <summary>Ops a backend ran element by element on the host for want of a device kernel (direct CUDA's CPU fallback).</summary>
        public long HostOpFallbacks;
        /// <summary>Host waits for the device those fallbacks caused (each reads its operands back first).</summary>
        public long HostSyncs;
        /// <summary>Why the last host product or op fallback ran (null: none ran).</summary>
        public string? LastFallback;
        /// <summary>Routed-expert ops (<see cref="GraphOp.MoeHostExperts"/>) whose experts outside the device's tier the host
        /// computes because the placement keeps them in host memory (--moe-offload, the expert tiers), and their rows: asked
        /// for, so counted apart from the fallbacks above.</summary>
        public long HostExpertOps, HostExpertRows;

        /// <summary>Add <paramref name="later"/> (the counts of a later period) to these.</summary>
        public void Add(in GraphPathCounts later)
        {
            if (later.HostProducts > 0)
            {
                HostProductRowsMin = HostProducts == 0 ? later.HostProductRowsMin : Math.Min(HostProductRowsMin, later.HostProductRowsMin);
                HostProductRowsMax = Math.Max(HostProductRowsMax, later.HostProductRowsMax);
            }
            Products += later.Products;
            HostProducts += later.HostProducts;
            HostProductBytes += later.HostProductBytes;
            HostOpFallbacks += later.HostOpFallbacks;
            HostSyncs += later.HostSyncs;
            if (later.LastFallback != null) LastFallback = later.LastFallback;
            HostExpertOps += later.HostExpertOps;
            HostExpertRows += later.HostExpertRows;
        }

        /// <summary>Whether anything ran on the host that the placement did not ask for.</summary>
        public readonly bool AnyFallback => HostProducts > 0 || HostOpFallbacks > 0;
    }

    /// <summary>An executor that reports what its runs ran (<see cref="GraphPathCounts"/>).</summary>
    public interface IGraphPathCensus
    {
        /// <summary>The counts since the last call; the executor counts afresh from here.</summary>
        GraphPathCounts TakePathCounts();
    }

    /// <summary>
    /// What one run of a plan evaluates and moves, for censuses of steps (eng/lfm3/Lfm3Probe batch): the executor's nodes, those
    /// that run a kernel (not a view, reshape, permute or transpose), and the leaves besides the inputs that every run copies to
    /// the device and back (ggml: states and weights placed in the graph's compute memory) with their bytes.
    /// </summary>
    /// <param name="ComputeBytes">The device bytes the plan keeps for its intermediates between runs (a replayable GGML graph's own
    /// compute allocator; 0 where unknown): the decoder's graph cache bounds its device memory by them.</param>
    public readonly record struct GraphPlanCensus(long Nodes, long Kernels, long LeafUploads, long LeafUploadBytes, long LeafDownloads,
        long LeafDownloadBytes, long ComputeBytes = 0);

    /// <summary>A plan that reports its <see cref="GraphPlanCensus"/>. Read by censuses, and its compute bytes by the decoder's graph
    /// cache (nothing else the runtime decides).</summary>
    public interface IGraphPlanCensus
    {
        /// <summary>One run's census, or null where the plan does not know it yet (a graph built on its first run).</summary>
        GraphPlanCensus? Census { get; }
    }

    /// <summary>
    /// A compiled plan that can move to other states: the caches and recurrent states of a program that is the same but for them
    /// (<see cref="GraphProgramBuilder.StructuralSignature"/>), another request's, without being recorded and compiled again.
    /// </summary>
    public interface IRelocatableGraphPlan : IGraphPlan
    {
        /// <summary>
        /// Bind the plan's state leaves to <paramref name="states"/>: those of the other program in the order it declares them, each
        /// the size and at the offset of its counterpart. The next runs compute what a plan compiled from that program would.
        /// False, with the plan as it was, where the executor or a state refuses. The states it was bound to may be gone by then
        /// (it does not read them), as long as it does not run before it has moved.
        /// </summary>
        bool TryRelocate(IReadOnlyList<Tensor> states);
    }

    /// <summary>Executor plugins, by the allocator type of the backend they serve.</summary>
    public static class GraphExecutors
    {
        private static readonly ConcurrentDictionary<Type, Func<IAllocator, IGraphExecutor>> s_factories = new();

        /// <summary>Register the executor of backends whose allocators are <paramref name="allocatorType"/>
        /// (a backend assembly calls this from its module initializer).</summary>
        public static void Register(Type allocatorType, Func<IAllocator, IGraphExecutor> factory)
            => s_factories[allocatorType ?? throw new ArgumentNullException(nameof(allocatorType))] =
                factory ?? throw new ArgumentNullException(nameof(factory));

        /// <summary>The executor for <paramref name="allocator"/>'s backend, or null when none is registered.</summary>
        public static IGraphExecutor? For(IAllocator? allocator)
        {
            if (allocator == null) return null;
            for (Type? t = allocator.GetType(); t != null; t = t.BaseType)
                if (s_factories.TryGetValue(t, out Func<IAllocator, IGraphExecutor>? factory))
                    return factory(allocator);
            return null;
        }
    }
}
