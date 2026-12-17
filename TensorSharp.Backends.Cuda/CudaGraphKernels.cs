// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Launchers for the graph executor's kernels (native/kernels/tensorsharp_graph_kernels.cu, compiled to
// tensorsharp_graph_kernels.ptx): the program ops with no generic tensor-op equivalent, with ggml's
// semantics.
using System;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    internal sealed unsafe class CudaGraphKernels : CudaPrefillModule
    {
        public const string PtxFileName = "tensorsharp_graph_kernels.ptx";
        public const string CapsKernelName = "ts_graph_caps";

        /// <summary>TS_GRAPH_KERNELS_VERSION in tensorsharp_graph_kernels.cu. Bump both for changes to the
        /// required kernel interface. Optional kernels are probed by name.</summary>
        public const int CurrentVersion = 43;

        private readonly IntPtr _gatedDeltaNet, _gatedDeltaNetRows4, _gatedDeltaNetScan4, _gatedDeltaNetScan4Kda, _gdnCommit, _softplus, _sqrt, _topk, _topkWide, _argmaxPart, _argmaxMerge, _topkFewPart, _topkFewMerge, _getRows, _getRowsF16, _setRows, _lightningIndexer, _topkMask, _maskCells, _sumRows, _smallMatvec, _countRoutes, _binaryBcast, _hcNorm, _hcPartials, _hcPostPartials, _hcApply, _scaleSilu, _hcGateMix, _hcScatter, _f16ToF32, _f32ToF16, _routeSplit, _waitAdd, _stageCopy, _ssmConv, _ssmScan, _deltaNetPrep, _deltaNetPrepTiled, _gatedRmsNorm, _addRmsNorm, _addRmsNormReg, _sigmoidGate, _repackQ6kTiled, _ropeStrided, _sharedGate, _qsaScores, _qsaSelect, _qsaAttention, _qsaStorePool, _attnPrep, _ringAttn64, _ringAttn128, _ringAttnCombine, _setRowsQ8, _q8ToF32, _dflashConv, _geluErf, _q8WeightToF32;
        private readonly IntPtr[] _gemmQ6kTiled = new IntPtr[4];
        private readonly int[] _smemQ6kTiled = new int[4];
        private readonly IntPtr[] _gemmQ4k = new IntPtr[4];
        private readonly IntPtr[] _gemmQ6k = new IntPtr[4];
        private readonly IntPtr _setRowsHeads;
        private readonly IntPtr _moeWeightedReduce, _moeWeightedReduceIndexed;
        private readonly IntPtr _gdnScanSeqs, _gdnScanSeqsKda;
        private readonly IntPtr _deltaNetPrepSeqs, _gatedRmsNormSeqs, _cacheRowsSeqs, _deltaNetPrepSeqs2, _attnPrepSeqs;
        private readonly IntPtr _gdn8, _gdn8Scan, _gdn8ScanKda, _gdn8ScanSeqs, _gdn8ScanSeqsKda, _gdn8Commit;
        private readonly IntPtr _ringAttnLanes64, _ringAttnLanes128;
        private readonly IntPtr _qsaPairAttention, _qsaCoalescedAttention, _qsaSelect512, _qsaTiledScores, _qsaWideTiledScores;
        private readonly IntPtr _hcScatterNorm;
        private readonly IntPtr _byteLookup;
        private readonly IntPtr _poolKeysSoftmaxGated4, _l2Norm, _kdaDecay, _maskCellsZero;
        private readonly IntPtr[] _groupedQ8Rows = new IntPtr[4];
        private readonly IntPtr _sinkAttnListedF16, _sinkAttnListedF32;
        private readonly IntPtr _rowsNarrowC1, _rowsNarrowC1P, _rowsNarrowC4, _rowsNarrowC4P, _rowsWholeC1, _rowsWholeC1P, _rowsWholeC4,
            _rowsWholeC4P, _rowsTiledR2C16, _rowsTiledR2C32, _rowsPairsR4C16, _rowsFinish;
        private readonly int _multiprocessors;

        private CudaGraphKernels(CudaModule module) : base(module, CapsKernelName, CurrentVersion)
        {
            if (!IsCurrent) return;
            _gatedDeltaNet = module.GetFunction("ts_graph_gated_delta_net_f32");
            _gatedDeltaNetRows4 = module.GetFunction("ts_graph_gated_delta_net_rows4_f32");
            _gatedDeltaNetScan4 = module.GetFunction("ts_graph_gated_delta_net_scan4_f32");
            _gatedDeltaNetScan4Kda = module.GetFunction("ts_graph_gated_delta_net_scan4_kda_f32");
            try
            {
                _gdnScanSeqs = module.GetFunction("ts_graph_gated_delta_net_scan4_seqs_f32");
                _gdnScanSeqsKda = module.GetFunction("ts_graph_gated_delta_net_scan4_seqs_kda_f32");
            }
            catch (CudaException ex) when (ex.ErrorCode == 500)
            {
                _gdnScanSeqs = _gdnScanSeqsKda = IntPtr.Zero;
            }
            try
            {
                _deltaNetPrepSeqs = module.GetFunction("ts_graph_deltanet_prep_seqs_f32");
                _gatedRmsNormSeqs = module.GetFunction("ts_graph_gated_rms_norm_seqs_f32");
                _cacheRowsSeqs = module.GetFunction("ts_graph_cache_rows_seqs_f16");
            }
            catch (CudaException ex) when (ex.ErrorCode == 500)
            {
                _deltaNetPrepSeqs = _gatedRmsNormSeqs = _cacheRowsSeqs = IntPtr.Zero;
            }
            try
            {
                _deltaNetPrepSeqs2 = module.GetFunction("ts_graph_deltanet_prep_seqs2_f32");
                _attnPrepSeqs = module.GetFunction("ts_graph_attn_prep_seqs_f32");
            }
            catch (CudaException ex) when (ex.ErrorCode == 500)
            {
                _deltaNetPrepSeqs2 = _attnPrepSeqs = IntPtr.Zero;
            }
            try
            {
                _gdn8 = module.GetFunction("ts_graph_gdn8_f32");
                _gdn8Scan = module.GetFunction("ts_graph_gdn8_scan_f32");
                _gdn8ScanKda = module.GetFunction("ts_graph_gdn8_scan_kda_f32");
                _gdn8ScanSeqs = module.GetFunction("ts_graph_gdn8_scan_seqs_f32");
                _gdn8ScanSeqsKda = module.GetFunction("ts_graph_gdn8_scan_seqs_kda_f32");
                _gdn8Commit = module.GetFunction("ts_graph_gdn8_commit_f32");
            }
            catch (CudaException ex) when (ex.ErrorCode == 500)
            {
                _gdn8 = _gdn8Scan = _gdn8ScanKda = _gdn8ScanSeqs = _gdn8ScanSeqsKda = _gdn8Commit = IntPtr.Zero;
            }
            _gdnCommit = module.GetFunction("ts_graph_gdn_commit_f32");
            _softplus = module.GetFunction("ts_graph_softplus_f32");
            _sqrt = module.GetFunction("ts_graph_sqrt_f32");
            _topk = module.GetFunction("ts_graph_topk_f32");
            _topkWide = module.GetFunction("ts_graph_topk_wide_f32");
            _argmaxPart = module.GetFunction("ts_graph_argmax_part_f32");
            _argmaxMerge = module.GetFunction("ts_graph_argmax_merge");
            _topkFewPart = module.GetFunction("ts_graph_topk_few_part_f32");
            _topkFewMerge = module.GetFunction("ts_graph_topk_few_merge");
            _getRows = module.GetFunction("ts_graph_get_rows_f32");
            _getRowsF16 = module.GetFunction("ts_graph_get_rows_f16");
            try { _byteLookup = module.GetFunction("ts_graph_byte_lookup_f32"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _byteLookup = IntPtr.Zero; }
            try { _poolKeysSoftmaxGated4 = module.GetFunction("ts_graph_pool_keys_softmax_gated4_f32"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _poolKeysSoftmaxGated4 = IntPtr.Zero; }
            try { _l2Norm = module.GetFunction("ts_graph_l2_norm_f32"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _l2Norm = IntPtr.Zero; }
            try { _kdaDecay = module.GetFunction("ts_graph_kda_decay_f32"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _kdaDecay = IntPtr.Zero; }
            try { _maskCellsZero = module.GetFunction("ts_graph_mask_cells_zero"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _maskCellsZero = IntPtr.Zero; }
            try
            {
                _groupedQ8Rows[0] = module.GetFunction("ts_graph_grouped_q8_rows1_f32");
                _groupedQ8Rows[1] = module.GetFunction("ts_graph_grouped_q8_rows4_f32");
                _groupedQ8Rows[2] = module.GetFunction("ts_graph_grouped_q8_rows8_f32");
                _groupedQ8Rows[3] = module.GetFunction("ts_graph_grouped_q8_rows16_f32");
            }
            catch (CudaException ex) when (ex.ErrorCode == 500) { Array.Clear(_groupedQ8Rows); }
            _setRows = module.GetFunction("ts_graph_set_rows_f32");
            try { _setRowsHeads = module.GetFunction("ts_graph_set_rows_heads_f32"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _setRowsHeads = IntPtr.Zero; }
            _lightningIndexer = module.GetFunction("ts_graph_lightning_indexer_f32");
            _topkMask = module.GetFunction("ts_graph_topk_mask_f32");
            _maskCells = module.GetFunction("ts_graph_mask_cells");
            try
            {
                _sinkAttnListedF16 = module.GetFunction("ts_graph_sink_attn_listed_f16");
                _sinkAttnListedF32 = module.GetFunction("ts_graph_sink_attn_listed_f32");
            }
            catch (CudaException ex) when (ex.ErrorCode == 500)
            {
                _sinkAttnListedF16 = _sinkAttnListedF32 = IntPtr.Zero;
            }
            try
            {
                _rowsNarrowC1 = module.GetFunction("ts_graph_rows_narrow_c1");
                _rowsNarrowC1P = module.GetFunction("ts_graph_rows_narrow_c1p");
                _rowsNarrowC4 = module.GetFunction("ts_graph_rows_narrow_c4");
                _rowsNarrowC4P = module.GetFunction("ts_graph_rows_narrow_c4p");
                _rowsWholeC1 = module.GetFunction("ts_graph_rows_whole_c1");
                _rowsWholeC1P = module.GetFunction("ts_graph_rows_whole_c1p");
                _rowsWholeC4 = module.GetFunction("ts_graph_rows_whole_c4");
                _rowsWholeC4P = module.GetFunction("ts_graph_rows_whole_c4p");
                _rowsTiledR2C16 = module.GetFunction("ts_graph_rows_tiled_r2c16");
                _rowsTiledR2C32 = module.GetFunction("ts_graph_rows_tiled_r2c32");
                _rowsPairsR4C16 = module.GetFunction("ts_graph_rows_pairs_r4c16");
                _rowsFinish = module.GetFunction("ts_graph_rows_finish");
            }
            catch (CudaException ex) when (ex.ErrorCode == 500)
            {
                _rowsFinish = IntPtr.Zero;
            }
            _sumRows = module.GetFunction("ts_graph_sum_rows_f32");
            _smallMatvec = module.GetFunction("ts_graph_small_matvec_f32");
            _countRoutes = module.GetFunction("ts_graph_count_routes");
            _binaryBcast = module.GetFunction("ts_graph_binary_bcast_f32");
            try { _moeWeightedReduce = module.GetFunction("ts_graph_moe_weighted_reduce_f32"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _moeWeightedReduce = IntPtr.Zero; }
            try { _moeWeightedReduceIndexed = module.GetFunction("ts_graph_moe_weighted_reduce_indexed_f32"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _moeWeightedReduceIndexed = IntPtr.Zero; }
            _hcNorm = module.GetFunction("ts_graph_hc_norm_f32");
            _hcPartials = module.GetFunction("ts_graph_hc_partials_f32");
            _hcPostPartials = module.GetFunction("ts_graph_hc_post_partials_f32");
            _ropeStrided = module.GetFunction("ts_graph_rope_ex_strided_f32");
            _sharedGate = module.GetFunction("ts_graph_shared_gate_add_f32");
            _hcApply = module.GetFunction("ts_graph_hc_apply_f32");
            _scaleSilu = module.GetFunction("ts_graph_scale_silu_f32");
            _hcGateMix = module.GetFunction("ts_graph_hc_gate_mix_f32");
            _hcScatter = module.GetFunction("ts_graph_hc_scatter_f32");
            _f16ToF32 = module.GetFunction("ts_graph_f16_to_f32");
            _f32ToF16 = module.GetFunction("ts_graph_f32_to_f16");
            _routeSplit = module.GetFunction("ts_graph_moe_route_split");
            _waitAdd = module.GetFunction("ts_graph_moe_wait_add");
            _stageCopy = module.GetFunction("ts_graph_moe_stage_copy");
            CudaDriverApi.cuFuncSetAttribute(_topk, 8 /* MAX_DYNAMIC_SHARED_SIZE_BYTES */, TopKMaxColumns * 4).ThrowOnError();
            _ssmConv = module.GetFunction("ts_graph_ssm_conv_f32");
            _ssmScan = module.GetFunction("ts_graph_ssm_scan_f32");
            _deltaNetPrep = module.GetFunction("ts_graph_deltanet_prep_f32");
            _deltaNetPrepTiled = module.GetFunction("ts_graph_deltanet_prep_tiled_f32");
            _sigmoidGate = module.GetFunction("ts_graph_sigmoid_gate_f32");
            _gatedRmsNorm = module.GetFunction("ts_graph_gated_rms_norm_f32");
            _addRmsNorm = module.GetFunction("ts_graph_add_rms_norm_f32");
            _addRmsNormReg = module.GetFunction("ts_graph_add_rms_norm_reg_f32");
            _repackQ6kTiled = module.GetFunction("ts_graph_repack_q6k_tiled");
            _qsaStorePool = module.GetFunction("ts_graph_qsa_store_pool_f32");
            _attnPrep = module.GetFunction("ts_graph_attn_prep_f32");
            _setRowsQ8 = module.GetFunction("ts_graph_set_rows_q8_0");
            _q8ToF32 = module.GetFunction("ts_graph_q8_0_to_f32");
            _dflashConv = module.GetFunction("ts_graph_dflash_conv_f32");
            _geluErf = module.GetFunction("ts_graph_gelu_erf_f32");
            _q8WeightToF32 = module.GetFunction("ts_graph_q8_0_weight_to_f32");
            // The tiled head's products stream with cp.async into the int8 tensor cores: only an image with their sm_80 bodies.
            if (ArchGuardedKernelsUsable)
            {
                for (int i = 0; i < 4; i++)
                    _gemmQ6kTiled[i] = module.GetFunction($"ts_graph_gemm_q6kt_{1 << i}");
                CudaDriverApi.cuMemAlloc(out IntPtr probe, new UIntPtr(16)).ThrowOnError();
                try
                {
                    IntPtr p = probe;
                    void** args = stackalloc void*[] { &p };
                    CudaDriverApi.cuLaunchKernel(module.GetFunction("ts_graph_gemm_q6kt_smem_bytes"), 1, 1, 1, 1, 1, 1, 0, IntPtr.Zero, (IntPtr)args,
                        IntPtr.Zero).ThrowOnError();
                    int* host = stackalloc int[4];
                    CudaDriverApi.cuMemcpyDtoH((IntPtr)host, probe, new UIntPtr(16)).ThrowOnError();
                    for (int i = 0; i < 4; i++)
                    {
                        _smemQ6kTiled[i] = host[i];
                        CudaDriverApi.cuFuncSetAttribute(_gemmQ6kTiled[i], 8 /* MAX_DYNAMIC_SHARED_SIZE_BYTES */, host[i]).ThrowOnError();
                    }
                }
                finally
                {
                    CudaDriverApi.cuMemFree(probe);
                }
                TakesTiledQ6kHeads = true;
                for (int i = 0; i < 4; i++)
                    _gemmQ4k[i] = module.GetFunction($"ts_graph_gemm_q4k_{1 << i}");
                CudaDriverApi.cuCtxGetDevice(out int device).ThrowOnError();
                CudaDriverApi.cuDeviceGetAttribute(out _multiprocessors, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, device).ThrowOnError();
                TakesQ4kMma = true;
                // A drafter's Q6_K products on the int8 tensor cores (an image built before them has no such entries).
                try
                {
                    for (int i = 0; i < 4; i++)
                        _gemmQ6k[i] = module.GetFunction($"ts_graph_gemm_q6k_{1 << i}");
                    TakesQ6kMma = true;
                }
                catch (CudaException ex) when (ex.ErrorCode == 500)
                {
                    TakesQ6kMma = false;
                }
                // A QSA region's kernels: its prompt attention runs on the tensor cores, and its decode rows on the flash
                // kernels (sm_80 as well).
                _qsaScores = module.GetFunction("ts_graph_qsa_scores_f32");
                _qsaSelect = module.GetFunction("ts_graph_qsa_select_i32");
                _qsaAttention = module.GetFunction("ts_graph_qsa_attn_mma_f16_d256");
                TakesQsaAttention = true;
                try { _qsaPairAttention = module.GetFunction("ts_graph_qsa_attn_pair_f16_d256"); }
                catch (CudaException ex) when (ex.ErrorCode == 500) { _qsaPairAttention = IntPtr.Zero; }
                CudaDriverApi.cuDeviceGetAttribute(out int computeMajor, CudaDriverApi.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device).ThrowOnError();
                if (computeMajor == 12)
                {
                    try { _qsaCoalescedAttention = module.GetFunction("ts_graph_qsa_attn_coalesced_f16_d256"); }
                    catch (CudaException ex) when (ex.ErrorCode == 500) { _qsaCoalescedAttention = IntPtr.Zero; }
                    try { _qsaWideTiledScores = module.GetFunction("ts_graph_qsa_scores_wide_tiled_f32"); }
                    catch (CudaException ex) when (ex.ErrorCode == 500) { _qsaWideTiledScores = IntPtr.Zero; }
                    try { _hcScatterNorm = module.GetFunction("ts_graph_hc_scatter_norm_f32"); }
                    catch (CudaException ex) when (ex.ErrorCode == 500) { _hcScatterNorm = IntPtr.Zero; }
                }
                try { _qsaSelect512 = module.GetFunction("ts_graph_qsa_select_512_i32"); }
                catch (CudaException ex) when (ex.ErrorCode == 500) { _qsaSelect512 = IntPtr.Zero; }
                try { _qsaTiledScores = module.GetFunction("ts_graph_qsa_scores_tiled_f32"); }
                catch (CudaException ex) when (ex.ErrorCode == 500) { _qsaTiledScores = IntPtr.Zero; }
                // A block drafter's ring attention on the tensor cores (sm_80 as well).
                _ringAttn64 = module.GetFunction("ts_graph_ring_attn_f16_d64");
                _ringAttn128 = module.GetFunction("ts_graph_ring_attn_f16_d128");
                _ringAttnCombine = module.GetFunction("ts_graph_ring_attn_combine_f32");
                TakesRingAttention = true;
                try
                {
                    _ringAttnLanes64 = module.GetFunction("ts_graph_ring_attn_lanes_f16_d64");
                    _ringAttnLanes128 = module.GetFunction("ts_graph_ring_attn_lanes_f16_d128");
                }
                catch (CudaException ex) when (ex.ErrorCode == 500)
                {
                    _ringAttnLanes64 = _ringAttnLanes128 = IntPtr.Zero;
                }
            }
        }

        /// <summary>Threads of <see cref="LaunchQsaStorePool"/>'s blocks: the norm's (ts_rmsnorm_f32 runs 256), whose sums it repeats.</summary>
        public const int QsaStorePoolThreads = 256;

        /// <summary>A QSA layer's indexer keys for one sequence's <paramref name="rows"/> rows (GraphFusion.QsaKeys; see the kernel's
        /// contract): raw [rows][d] F32 into the [raw | pooled] F16 rows of <paramref name="cache"/> at the rows' KV indices
        /// <paramref name="positions"/>, and each block a row completes pooled with the norm weight <paramref name="w"/> [d] and
        /// rotated at <paramref name="table"/>'s position (<paramref name="n"/> of them, the blocks the ops pool).</summary>
        public void LaunchQsaStorePool(IntPtr raw, IntPtr cache, IntPtr positions, IntPtr w, IntPtr table, int d, int ratio, int rows,
            bool shortChunk, int n, float eps, float invRatio, int ropeDim, int mode, int ctx, float freqBase, float freqScale, float extFactor,
            float attnFactor, float betaFast, float betaSlow, IntPtr stream)
        {
            int shortRows = shortChunk ? 1 : 0;
            void** args = stackalloc void*[] { &raw, &cache, &positions, &w, &table, &d, &ratio, &rows, &shortRows, &n, &eps, &invRatio, &ropeDim,
                &mode, &ctx, &freqBase, &freqScale, &extFactor, &attnFactor, &betaFast, &betaSlow };
            CudaDriverApi.cuLaunchKernel(_qsaStorePool, (uint)rows, 1, 1, QsaStorePoolThreads, 1, 1, (uint)(d * 4), stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Warps of <see cref="LaunchAttentionPrep"/>'s blocks, a unit (a row's head) each.</summary>
        public const int AttentionPrepWarps = 8;

        /// <summary>
        /// An attention layer's query/key prep and K/V cache writes for one sequence's <paramref name="rows"/> rows (GraphFusion.AttentionPrep;
        /// see the kernel's contract), a warp per query, key and value head of each row: q [rows][heads][d], k [rows][kvHeads][d] and
        /// v [rows][kvHeads][dv] (F32, each head's values contiguous, rows and heads the given strides apart, in floats) normed with
        /// <paramref name="qNorm"/> / <paramref name="kNorm"/> [d] and rotated at <paramref name="positions"/> [rows]; the queries into
        /// <paramref name="output"/> (rows <paramref name="outRow"/> and heads <paramref name="outHead"/> floats apart), the keys and
        /// values into the head-first caches [kvHeads][cap][d] and [kvHeads][cap][dv] (<paramref name="cacheFormat"/>: <see cref="CacheF32"/>,
        /// <see cref="CacheF16"/>, or <see cref="CacheQ8_0"/>'s rows of d / 32 * 34 bytes, d and dv multiples of 32) at the KV indices
        /// <paramref name="cells"/> [rows].
        /// </summary>
        public void LaunchAttentionPrep(IntPtr q, long qRow, long qHead, IntPtr k, long kRow, long kHead, IntPtr v, long vRow, long vHead,
            IntPtr qNorm, IntPtr kNorm, IntPtr output, long outRow, long outHead, IntPtr kCache, IntPtr vCache, int cacheFormat, int cap,
            IntPtr positions, IntPtr cells, int rows, int heads, int kvHeads, int d, int dv, float eps, int ropeDim, int mode, int ctx,
            float freqBase, float freqScale, float extFactor, float attnFactor, float betaFast, float betaSlow, IntPtr stream)
        {
            if (cacheFormat is not (CacheF32 or CacheF16 or CacheQ8_0) || (cacheFormat == CacheQ8_0 && (d % 32 != 0 || dv % 32 != 0)))
                throw new ArgumentOutOfRangeException(nameof(cacheFormat), $"attention prep into cache format {cacheFormat} of {d} / {dv} values a row");
            int half = cacheFormat;
            long units = (long)rows * (heads + 2L * kvHeads);
            if (units < 1 || (units + AttentionPrepWarps - 1) / AttentionPrepWarps > int.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(rows), $"attention prep of {rows} rows of {heads} + 2 x {kvHeads} heads");
            void** args = stackalloc void*[] { &q, &qRow, &qHead, &k, &kRow, &kHead, &v, &vRow, &vHead, &qNorm, &kNorm, &output, &outRow, &outHead,
                &kCache, &vCache, &half, &cap, &positions, &cells, &rows, &heads, &kvHeads, &d, &dv, &eps, &ropeDim, &mode, &ctx, &freqBase,
                &freqScale, &extFactor, &attnFactor, &betaFast, &betaSlow };
            CudaDriverApi.cuLaunchKernel(_attnPrep, (uint)((units + AttentionPrepWarps - 1) / AttentionPrepWarps), 1, 1, AttentionPrepWarps * 32, 1, 1,
                (uint)(AttentionPrepWarps * d * sizeof(float)), stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Sequences <see cref="LaunchAttentionPrepSequences"/> takes in one launch (TS_GRAPH_ATTN_PREP_SEQS).</summary>
        public const int AttentionPrepSequences = 16;

        /// <summary>Whether this image runs <see cref="LaunchAttentionPrepSequences"/>.</summary>
        public bool TakesAttentionPrepSequences => _attnPrepSeqs != IntPtr.Zero;

        /// <summary>The argument of ts_graph_attn_prep_seqs_f32, byte for byte (struct ts_graph_attn_prep_seqs): each sequence's K
        /// and V caches (head-first; a q8_0 cache's block bytes), its rows' KV indices and its caches' cells.</summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        public struct AttentionPrepSequencesArgs
        {
            public fixed long KCache[AttentionPrepSequences];
            public fixed long VCache[AttentionPrepSequences];
            public fixed long Cells[AttentionPrepSequences];
            public fixed int Cap[AttentionPrepSequences];
        }

        /// <summary><see cref="LaunchAttentionPrep"/> over several sequences' rows (<paramref name="rowsPerSequence"/> each, every
        /// sequence's keys and values into its own caches at its own cells, per <paramref name="args"/>), the queries as rows of
        /// heads: every value and cache row is that kernel's.</summary>
        public void LaunchAttentionPrepSequences(AttentionPrepSequencesArgs args, int rowsPerSequence, IntPtr q, long qRow, long qHead, IntPtr k,
            long kRow, long kHead, IntPtr v, long vRow, long vHead, IntPtr qNorm, IntPtr kNorm, IntPtr output, long outRow, long outHead,
            int cacheFormat, IntPtr positions, int rows, int heads, int kvHeads, int d, int dv, float eps, int ropeDim, int mode, int ctx,
            float freqBase, float freqScale, float extFactor, float attnFactor, float betaFast, float betaSlow, IntPtr stream)
        {
            if (cacheFormat is not (CacheF32 or CacheF16 or CacheQ8_0) || (cacheFormat == CacheQ8_0 && (d % 32 != 0 || dv % 32 != 0)))
                throw new ArgumentOutOfRangeException(nameof(cacheFormat), $"attention prep into cache format {cacheFormat} of {d} / {dv} values a row");
            long units = (long)rows * (heads + 2L * kvHeads);
            if (units < 1 || rowsPerSequence < 1 || rows % rowsPerSequence != 0 || rows / rowsPerSequence > AttentionPrepSequences
                || (units + AttentionPrepWarps - 1) / AttentionPrepWarps > int.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(rows), $"attention prep of {rows} rows ({rowsPerSequence} a sequence)");
            int half = cacheFormat;
            AttentionPrepSequencesArgs* p = &args;
            void** argv = stackalloc void*[] { p, &rowsPerSequence, &q, &qRow, &qHead, &k, &kRow, &kHead, &v, &vRow, &vHead, &qNorm, &kNorm, &output,
                &outRow, &outHead, &half, &positions, &rows, &heads, &kvHeads, &d, &dv, &eps, &ropeDim, &mode, &ctx, &freqBase, &freqScale,
                &extFactor, &attnFactor, &betaFast, &betaSlow };
            CudaDriverApi.cuLaunchKernel(_attnPrepSeqs, (uint)((units + AttentionPrepWarps - 1) / AttentionPrepWarps), 1, 1, AttentionPrepWarps * 32, 1, 1,
                (uint)(AttentionPrepWarps * d * sizeof(float)), stream, (IntPtr)argv, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Whether this image runs a QSA region's kernels (<see cref="LaunchQsaScores"/>, <see cref="LaunchQsaSelect"/>
        /// and <see cref="LaunchQsaAttention"/>, whose sm_80 body is in it).</summary>
        public bool TakesQsaAttention { get; }

        /// <summary>Whether this architecture and loaded image have the paired-query prompt kernel.</summary>
        public bool TakesQsaPairAttention => _qsaPairAttention != IntPtr.Zero;

        /// <summary>Whether this SM12x image provides coalesced K/V staging for independent prompt rows.</summary>
        public bool TakesQsaCoalescedAttention => _qsaCoalescedAttention != IntPtr.Zero;

        /// <summary>Whether the loaded image has the exact wide-prompt selector.</summary>
        public bool TakesQsaExactTopK => _qsaSelect512 != IntPtr.Zero;

        /// <summary>Whether the loaded image has the tiled FP32 prefill scorer.</summary>
        public bool TakesQsaTiledScores => _qsaTiledScores != IntPtr.Zero;

        internal bool TakesQsaWideTiledScores => _qsaWideTiledScores != IntPtr.Zero;

        /// <summary>The head width <see cref="LaunchQsaAttention"/> takes, and the query heads of a KV head (the rows of its
        /// 16-row mma tile).</summary>
        public const int QsaAttentionHeadDim = 256, QsaAttentionMaxGroup = 16;

        /// <summary>Most cells a row of <see cref="LaunchQsaSelect"/> lists: its picks' whole blocks and its tail block's cells.</summary>
        public static int QsaCellStride(int picks, int ratio) => picks * ratio + ratio - 1;

        /// <summary>A QSA region's block scores (see the kernel's contract): q [rows][heads][d] F32 (d &lt;= 256), the indexer
        /// cache's rows <paramref name="cachePitch"/> halves apart with each block's pooled key at offset d of its last member's
        /// row (F16), the rows' KV indices; out [rows][pools], -inf where a row cannot see the block.</summary>
        public void LaunchQsaScores(IntPtr q, IntPtr cache, long cachePitch, IntPtr positions, IntPtr output, float weight, int d, int heads,
            int rows, int pools, int ratio, IntPtr stream)
        {
            void** args = stackalloc void*[] { &q, &cache, &cachePitch, &positions, &output, &weight, &d, &heads, &pools, &ratio };
            CudaDriverApi.cuLaunchKernel(_qsaScores, (uint)((pools + 7) / 8), (uint)rows, 1, 256, 1, 1, (uint)(heads * d * 4), stream,
                (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Reuse FP32 query rows and their F16 pooled keys across a prefill tile. Each score keeps
        /// the legacy scorer's accumulation order and row visibility.</summary>
        public bool TryLaunchQsaTiledScores(IntPtr q, IntPtr cache, long cachePitch, IntPtr positions, IntPtr output, float weight,
            int d, int heads, int rows, int pools, int ratio, IntPtr stream)
            => TryLaunchQsaTiledScores(q, cache, cachePitch, positions, output, weight, d, heads, rows, pools, ratio, stream, wideTiles: true);

        internal bool TryLaunchQsaTiledScores(IntPtr q, IntPtr cache, long cachePitch, IntPtr positions, IntPtr output, float weight,
            int d, int heads, int rows, int pools, int ratio, IntPtr stream, bool wideTiles)
        {
            if (!TakesQsaTiledScores || d != 128 || heads != 4 || rows < 32 || pools < 512 || ratio != 4)
                return false;
            bool wide = wideTiles && TakesQsaWideTiledScores && rows >= 256 && pools >= 4096;
            int keysPerTile = wide ? 64 : 32;
            void** args = stackalloc void*[] { &q, &cache, &cachePitch, &positions, &output, &weight, &pools, &ratio, &rows };
            CudaDriverApi.cuLaunchKernel(wide ? _qsaWideTiledScores : _qsaTiledScores, (uint)((pools - 1) / keysPerTile + 1), (uint)((rows - 1) / 4 + 1), 1,
                256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
            return true;
        }

        /// <summary>A QSA region's selection from its scores [rows][pools]: each row's attended cells, ascending, into
        /// cells [rows][<paramref name="cellStride"/>] (at least <see cref="QsaCellStride"/>) and their number into count [rows].</summary>
        public void LaunchQsaSelect(IntPtr scores, IntPtr positions, IntPtr cells, IntPtr count, int rows, int pools, int ratio, int picks,
            int cellStride, IntPtr stream)
        {
            void** args = stackalloc void*[] { &scores, &positions, &cells, &count, &pools, &ratio, &picks, &cellStride };
            CudaDriverApi.cuLaunchKernel(_qsaSelect, (uint)rows, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Run the exact coarse/refined TopK and cell expansion for wide prompts of 512 four-cell picks.</summary>
        public bool TryLaunchQsaExactTopK(IntPtr scores, IntPtr positions, IntPtr cells, IntPtr count, int rows, int pools, int window,
            int ratio, int picks, int cellStride, IntPtr stream)
        {
            if (!TakesQsaExactTopK || ratio != 4 || picks != 512 || rows < 256 || pools < 4096 || (long)rows * pools < 16 * 1024 * 1024)
                return false;
            void** args = stackalloc void*[] { &scores, &positions, &cells, &count, &pools, &window, &cellStride };
            CudaDriverApi.cuLaunchKernel(_qsaSelect512, (uint)rows, 1, 1, 512, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
            return true;
        }

        /// <summary>A QSA region's prompt rows over their selected cells on the tensor cores: q [rows][heads][256] F32 (16-byte
        /// aligned), the head-first F16 caches k, v [kvHeads][cap][256], the cells and counts <see cref="LaunchQsaSelect"/>
        /// wrote; out [rows][heads][256] F32. heads / kvHeads &lt;= <see cref="QsaAttentionMaxGroup"/>.</summary>
        public void LaunchQsaAttention(IntPtr q, IntPtr k, IntPtr v, IntPtr cells, IntPtr count, IntPtr output, int cap, int rows, int heads,
            int kvHeads, float scale, int cellStride, IntPtr stream)
            => LaunchQsaAttention(q, k, v, cells, count, output, cap, rows, heads, kvHeads, scale, cellStride, stream, coalesced: false);

        internal void LaunchQsaAttention(IntPtr q, IntPtr k, IntPtr v, IntPtr cells, IntPtr count, IntPtr output, int cap, int rows, int heads,
            int kvHeads, float scale, int cellStride, IntPtr stream, bool coalesced)
        {
            IntPtr kernel = coalesced && TakesQsaCoalescedAttention ? _qsaCoalescedAttention : _qsaAttention;
            void** args = stackalloc void*[] { &q, &k, &v, &cells, &count, &output, &cap, &heads, &kvHeads, &scale, &cellStride };
            CudaDriverApi.cuLaunchKernel(kernel, (uint)kvHeads, (uint)rows, 1, 128, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Attend pairs of prompt rows with eight query heads per KV head. The sorted cell lists hold complete
        /// four-cell blocks followed by their causal tail. Both rows keep their own softmax and output.</summary>
        public bool TryLaunchQsaPairAttention(IntPtr q, IntPtr k, IntPtr v, IntPtr cells, IntPtr count, IntPtr output, int cap,
            int rows, int heads, int kvHeads, float scale, int cellStride, int ratio, IntPtr stream)
        {
            if (!TakesQsaPairAttention || ratio != 4 || rows < 2 || kvHeads < 1 || heads != 8L * kvHeads)
                return false;
            void** args = stackalloc void*[] { &q, &k, &v, &cells, &count, &output, &cap, &heads, &kvHeads, &scale, &cellStride, &rows };
            CudaDriverApi.cuLaunchKernel(_qsaPairAttention, (uint)kvHeads, (uint)((rows - 1) / 2 + 1), 1, 128, 1, 1, 0, stream,
                (IntPtr)args, IntPtr.Zero).ThrowOnError();
            return true;
        }

        /// <summary>Whether this image runs <see cref="LaunchRingAttention"/> (its sm_80 bodies are in it).</summary>
        public bool TakesRingAttention { get; }

        /// <summary>Keys a block of <see cref="LaunchRingAttention"/> takes (the direct engine's draft attention chunk).</summary>
        public const int RingAttentionChunk = 256;

        /// <summary>The head widths <see cref="LaunchRingAttention"/> takes.</summary>
        public static bool RingAttentionTakes(int d) => d is 64 or 128;

        /// <summary>Floats of <see cref="LaunchRingAttention"/>'s partials: [rows][heads][key ranges][d + 2].</summary>
        public static long RingAttentionPartialFloats(int rows, int heads, int keys, int d)
            => (long)rows * heads * ((keys + RingAttentionChunk - 1) / RingAttentionChunk) * (d + 2);

        /// <summary>
        /// A block drafter's attention over its KV ring on the tensor cores (the direct engine's ts_q35_df_attn_f16, see the
        /// kernel's contract): <paramref name="rows"/> block rows' queries (F32, row p head h at q + p * qRow + h * qHead floats)
        /// over every slot of the F32 ring k, v [kvHeads][keys][d] (16-byte aligned) under the additive mask [rows][keys] (rows
        /// <paramref name="maskRow"/> elements apart, F16 or F32); out [rows][heads][d] F32. F16 operands, F32 scores and sums;
        /// the key ranges merged in order, the same sums every run. <paramref name="partial"/> holds
        /// <see cref="RingAttentionPartialFloats"/> floats.
        /// </summary>
        public void LaunchRingAttention(IntPtr q, long qRow, long qHead, IntPtr k, IntPtr v, int keys, IntPtr mask, bool maskHalf, long maskRow,
            int rows, int heads, int kvHeads, int d, float scale, IntPtr partial, IntPtr output, IntPtr stream)
        {
            if (!TakesRingAttention || !RingAttentionTakes(d) || kvHeads < 1 || heads % kvHeads != 0 || rows < 1 || keys < 1)
                throw new ArgumentOutOfRangeException(nameof(d), $"ring attention over {keys} keys of {rows} rows, {heads} / {kvHeads} heads of {d}");
            int chunk = RingAttentionChunk, splits = (keys + chunk - 1) / chunk, half = maskHalf ? 1 : 0;
            int groupRows = rows * (heads / kvHeads);
            void** args = stackalloc void*[] { &q, &qRow, &qHead, &k, &v, &keys, &mask, &half, &maskRow, &rows, &heads, &kvHeads, &scale, &chunk,
                &splits, &partial };
            CudaDriverApi.cuLaunchKernel(d == 64 ? _ringAttn64 : _ringAttn128, (uint)splits, (uint)kvHeads, (uint)((groupRows + 63) / 64), 128, 1, 1, 0,
                stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
            void** combine = stackalloc void*[] { &partial, &splits, &d, &output };
            CudaDriverApi.cuLaunchKernel(_ringAttnCombine, (uint)(rows * heads), 1, 1, (uint)d, 1, 1, 0, stream, (IntPtr)combine, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Lanes <see cref="LaunchRingAttentionLanes"/> takes in one launch (TS_GRAPH_RING_LANES).</summary>
        public const int RingAttentionLanesMax = 16;

        /// <summary>Whether this image runs <see cref="LaunchRingAttentionLanes"/>.</summary>
        public bool TakesRingAttentionLanes => _ringAttnLanes128 != IntPtr.Zero;

        /// <summary>The argument of ts_graph_ring_attn_lanes_f16_d*, byte for byte (struct ts_graph_ring_lanes): each lane's queries,
        /// ring K and V, and mask.</summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        public struct RingAttentionLanesArgs
        {
            public fixed long Q[RingAttentionLanesMax];
            public fixed long K[RingAttentionLanesMax];
            public fixed long V[RingAttentionLanesMax];
            public fixed long Mask[RingAttentionLanesMax];
        }

        /// <summary><see cref="LaunchRingAttention"/> for <paramref name="lanes"/> lanes of the same shape in one launch (and one
        /// combine): lane j's queries, ring and mask in <paramref name="args"/>, its partials and rows after lane j - 1's in
        /// <paramref name="partial"/> (<see cref="RingAttentionPartialFloats"/> floats a lane) and <paramref name="output"/>
        /// ([lanes * rows][heads][d]). Each lane's values are its own launch's.</summary>
        public void LaunchRingAttentionLanes(RingAttentionLanesArgs args, int lanes, long qRow, long qHead, int keys, bool maskHalf, long maskRow,
            int rows, int heads, int kvHeads, int d, float scale, IntPtr partial, IntPtr output, IntPtr stream)
        {
            if (!TakesRingAttentionLanes || !RingAttentionTakes(d) || lanes < 1 || lanes > RingAttentionLanesMax || kvHeads < 1
                || heads % kvHeads != 0 || rows < 1 || keys < 1)
                throw new ArgumentOutOfRangeException(nameof(lanes), $"{lanes} lanes' ring attention over {keys} keys of {rows} rows, {heads} / {kvHeads} heads of {d}");
            int chunk = RingAttentionChunk, splits = (keys + chunk - 1) / chunk, half = maskHalf ? 1 : 0;
            int tiles = (rows * (heads / kvHeads) + 63) / 64;
            RingAttentionLanesArgs* p = &args;
            void** a = stackalloc void*[] { p, &qRow, &qHead, &keys, &half, &maskRow, &rows, &heads, &kvHeads, &scale, &chunk, &splits, &tiles, &partial };
            CudaDriverApi.cuLaunchKernel(d == 64 ? _ringAttnLanes64 : _ringAttnLanes128, (uint)splits, (uint)kvHeads, (uint)(lanes * tiles), 128, 1, 1, 0,
                stream, (IntPtr)a, IntPtr.Zero).ThrowOnError();
            void** combine = stackalloc void*[] { &partial, &splits, &d, &output };
            CudaDriverApi.cuLaunchKernel(_ringAttnCombine, (uint)(lanes * rows * heads), 1, 1, (uint)d, 1, 1, 0, stream, (IntPtr)combine, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Weight rows of a tile of the tiled Q6_K head layout, and rows of activations one product takes at most.</summary>
        public const int Q6kTileRows = 64, Q6kTiledMaxRows = 64;

        /// <summary>Whether this image runs <see cref="LaunchGemmQ6kTiled"/> (its sm_80 bodies are in it).</summary>
        public bool TakesTiledQ6kHeads { get; }

        /// <summary>Whether this image runs <see cref="LaunchGemmQ4k"/> (its sm_80 bodies are in it).</summary>
        public bool TakesQ4kMma { get; }

        /// <summary>Activation rows <see cref="LaunchGemmQ4k"/> takes in one launch.</summary>
        public const int Q4kMmaMaxRows = 64;

        /// <summary>Whether this image runs <see cref="LaunchGemmQ6k"/> (its sm_80 bodies are in it).</summary>
        public bool TakesQ6kMma { get; }

        /// <summary>Blocks a multiprocessor a drafter product's K splits aim for (<see cref="LaunchGemmQ4k"/>, <see cref="LaunchGemmQ6k"/>):
        /// a Qwen3.8-27B DFlash2 drafter's gate and up (272 row tiles each) had run unsplit at 3.3 blocks a multiprocessor of an RTX
        /// PRO 4500, 175 us each, where the direct engine's fused gate|up (544 tiles) took 283.</summary>
        internal const int DrafterProductWaves = 4;

        /// <summary>y [n][outDim] = xq [n] W^T for a Q4_K weight (rows <paramref name="rowBytes"/> apart, k a multiple of 256)
        /// on the int8 tensor cores, the direct engines' drafter product: <paramref name="xq"/> int8 [n][k] and
        /// <paramref name="xd"/> [n][k / 32] (the split q8_1 rows). K splits until the row tiles fill the device
        /// <see cref="DrafterProductWaves"/> times over (at least four superblocks a split), their shares added atomically: the
        /// last bits vary from run to run.</summary>
        public void LaunchGemmQ4k(IntPtr w, long rowBytes, int outDim, int k, IntPtr xq, IntPtr xd, int n, IntPtr y, IntPtr stream)
        {
            uint tiles = (uint)((outDim + 63) / 64);
            int superblocks = k / 256, splits = 1;
            while (tiles * splits < DrafterProductWaves * _multiprocessors && splits * 4 <= superblocks)
                splits *= 2;
            if (splits > 1)
                CudaDriverApi.cuMemsetD32Async(y, 0, new UIntPtr((ulong)n * (ulong)outDim), stream).ThrowOnError();
            IntPtr a4 = IntPtr.Zero, a5 = IntPtr.Zero, a7 = IntPtr.Zero;
            int rows = 0;
            void** args = stackalloc void*[] { &w, &rowBytes, &outDim, &k, &a4, &a5, &rows, &a7 };
            for (int r0 = 0; r0 < n; r0 += Q4kMmaMaxRows)
            {
                rows = Math.Min(Q4kMmaMaxRows, n - r0);
                int i = rows <= 8 ? 0 : rows <= 16 ? 1 : rows <= 32 ? 2 : 3;
                a4 = xq + (nint)((long)r0 * k);
                a5 = xd + (nint)((long)r0 * (k / 32) * 4);
                a7 = y + (nint)((long)r0 * outDim * 4);
                CudaDriverApi.cuLaunchKernel(_gemmQ4k[i], tiles, (uint)splits, 1, 128, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
            }
        }

        /// <summary><see cref="LaunchGemmQ4k"/> for a Q6_K weight (rows <paramref name="rowBytes"/> apart, k a multiple of 256): the
        /// direct engines' drafter product for its Q6_K matrices, with the same K splits and the same rows a launch.</summary>
        public void LaunchGemmQ6k(IntPtr w, long rowBytes, int outDim, int k, IntPtr xq, IntPtr xd, int n, IntPtr y, IntPtr stream)
        {
            uint tiles = (uint)((outDim + 63) / 64);
            int superblocks = k / 256, splits = 1;
            while (tiles * splits < DrafterProductWaves * _multiprocessors && splits * 4 <= superblocks)
                splits *= 2;
            if (splits > 1)
                CudaDriverApi.cuMemsetD32Async(y, 0, new UIntPtr((ulong)n * (ulong)outDim), stream).ThrowOnError();
            IntPtr a4 = IntPtr.Zero, a5 = IntPtr.Zero, a7 = IntPtr.Zero;
            int rows = 0;
            void** args = stackalloc void*[] { &w, &rowBytes, &outDim, &k, &a4, &a5, &rows, &a7 };
            for (int r0 = 0; r0 < n; r0 += Q4kMmaMaxRows)
            {
                rows = Math.Min(Q4kMmaMaxRows, n - r0);
                int i = rows <= 8 ? 0 : rows <= 16 ? 1 : rows <= 32 ? 2 : 3;
                a4 = xq + (nint)((long)r0 * k);
                a5 = xd + (nint)((long)r0 * (k / 32) * 4);
                a7 = y + (nint)((long)r0 * outDim * 4);
                CudaDriverApi.cuLaunchKernel(_gemmQ6k[i], tiles, (uint)splits, 1, 128, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
            }
        }

        /// <summary>A Q6_K matrix's stored rows [rows][srcRowBytes] (rows rowBase .. of the head) into the tiled layout at
        /// <paramref name="dst"/> (the head's base); rows of whole 64-row tiles land on the same bytes they came from.</summary>
        public void LaunchRepackQ6kTiled(IntPtr src, long srcRowBytes, int rows, int k, int rowBase, IntPtr dst, IntPtr stream)
        {
            void** args = stackalloc void*[] { &src, &srcRowBytes, &rows, &k, &rowBase, &dst };
            long threads = (long)rows * (k / 256);
            CudaDriverApi.cuLaunchKernel(_repackQ6kTiled, (uint)((threads + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>y [n][outDim] = xq [n] W^T for a tiled Q6_K head: <paramref name="xq"/> int8 [n][k] and <paramref name="xd"/>
        /// [n][k / 32] (the split q8_1 rows). Up to 64 rows a launch on the int8 tensor cores, the narrowest of 8 / 16 / 32 / 64
        /// that holds them; a row's logits are the same in any of them.</summary>
        public void LaunchGemmQ6kTiled(IntPtr w, int outDim, int k, IntPtr xq, IntPtr xd, int n, IntPtr y, IntPtr stream)
        {
            IntPtr a3 = IntPtr.Zero, a4 = IntPtr.Zero, a6 = IntPtr.Zero;
            int rows = 0;
            void** args = stackalloc void*[] { &w, &outDim, &k, &a3, &a4, &rows, &a6 };
            for (int r0 = 0; r0 < n; r0 += Q6kTiledMaxRows)
            {
                rows = Math.Min(Q6kTiledMaxRows, n - r0);
                int i = rows <= 8 ? 0 : rows <= 16 ? 1 : rows <= 32 ? 2 : 3;
                a3 = xq + (nint)((long)r0 * k);
                a4 = xd + (nint)((long)r0 * (k / 32) * 4);
                a6 = y + (nint)((long)r0 * outDim * 4);
                CudaDriverApi.cuLaunchKernel(_gemmQ6kTiled[i], (uint)((outDim + Q6kTileRows - 1) / Q6kTileRows), 1, 1, 128, 1, 1, (uint)_smemQ6kTiled[i],
                    stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
            }
        }

        /// <summary>The current module, or false with the reason it cannot be used (requires a current context).</summary>
        public static bool TryCreate(out CudaGraphKernels kernels, out string reason)
            => TryCreate(PtxFileName, m => new CudaGraphKernels(m), out kernels, out reason);

        /// <summary>ggml_gated_delta_net over contiguous F32 device buffers (see the kernel's contract);
        /// <paramref name="s"/> % 32 == 0 and <= 256.</summary>
        public void LaunchGatedDeltaNet(IntPtr q, IntPtr k, IntPtr v, IntPtr g, IntPtr beta, IntPtr state, IntPtr output,
            int s, int heads, int keyHeads, int tokens, int sequences, int slots, bool perKeyDecay, IntPtr stream, IntPtr saved = default,
            IntPtr inputs = default, int inputRows = 0)
        {
            int kda = perKeyDecay ? 1 : 0;
            void** args = stackalloc void*[] { &q, &k, &v, &g, &beta, &state, &output, &s, &heads, &keyHeads, &tokens, &sequences, &slots, &kda,
                &saved, &inputs, &inputRows };
            if (TakesGdn8For(s))
            {
                CudaDriverApi.cuLaunchKernel(_gdn8, (uint)(sequences * heads), (uint)((s + 15) / 16), 1, 128, 1, 1, 0, stream,
                    (IntPtr)args, IntPtr.Zero).ThrowOnError();
                return;
            }
            CudaDriverApi.cuLaunchKernel(_gatedDeltaNet, (uint)(sequences * heads), (uint)((s + 3) / 4), 1, 128, 1, 1, 0, stream,
                (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Whether every gated delta rule this image runs (<see cref="LaunchGatedDeltaNet"/>, <see cref="LaunchGatedDeltaNetRows4"/>,
        /// <see cref="LaunchGatedDeltaNetScanSequences"/>, <see cref="LaunchGdnCommit"/>) takes the eight-lane row sums
        /// (ts_graph_gdn8_*, the direct engine's layout); otherwise the 32-lane ones. One arithmetic for all of them, so a verify
        /// window's rows and a commit's re-step are the decode rows' bits.</summary>
        public bool TakesGdn8 => _gdn8 != IntPtr.Zero;

        /// <summary>Whether a head width of <paramref name="s"/> takes the eight-lane sums (64 or 128: S / 8 keys a lane stay in
        /// registers); every other width keeps the 32-lane ones, in every kernel alike.</summary>
        public bool TakesGdn8For(int s) => TakesGdn8 && (s == 64 || s == 128);

        /// <summary><see cref="LaunchGatedDeltaNet"/> with four state rows a warp (a prompt chunk reads each token's q and k
        /// once for four rows); the same results. With <paramref name="saved"/> ([heads, s, s], one sequence) the state before
        /// the rows is written there as it is read; with <paramref name="inputs"/> (<see cref="GatedDeltaNetInputFloats"/>) the
        /// rows' q, k, v, gates and betas in planar regions of <paramref name="inputRows"/> tokens, for a later re-step. The
        /// state may be the output's state part (one slot, one sequence). A scan of the rows' outputs alone (no slot, no saved
        /// state: a verify window) runs ts_graph_gated_delta_net_scan4_f32, which reads each token's inputs a token ahead (the
        /// same bits).</summary>
        public void LaunchGatedDeltaNetRows4(IntPtr q, IntPtr k, IntPtr v, IntPtr g, IntPtr beta, IntPtr state, IntPtr output,
            int s, int heads, int keyHeads, int tokens, int sequences, int slots, bool perKeyDecay, IntPtr stream, IntPtr saved = default,
            IntPtr inputs = default, int inputRows = 0)
        {
            int kda = perKeyDecay ? 1 : 0;
            bool eight = TakesGdn8For(s);
            if (slots == 0 && saved == IntPtr.Zero)
            {
                void** sargs = stackalloc void*[] { &q, &k, &v, &g, &beta, &state, &output, &s, &heads, &keyHeads, &tokens, &sequences,
                    &inputs, &inputRows };
                IntPtr scan = eight ? (perKeyDecay ? _gdn8ScanKda : _gdn8Scan) : perKeyDecay ? _gatedDeltaNetScan4Kda : _gatedDeltaNetScan4;
                CudaDriverApi.cuLaunchKernel(scan, (uint)(sequences * heads),
                    (uint)((s + 15) / 16), 1, 128, 1, 1, 0, stream, (IntPtr)sargs, IntPtr.Zero).ThrowOnError();
                return;
            }
            void** args = stackalloc void*[] { &q, &k, &v, &g, &beta, &state, &output, &s, &heads, &keyHeads, &tokens, &sequences, &slots, &kda,
                &saved, &inputs, &inputRows };
            CudaDriverApi.cuLaunchKernel(eight ? _gdn8 : _gatedDeltaNetRows4, (uint)(sequences * heads), (uint)((s + 15) / 16), 1, 128, 1, 1, 0, stream,
                (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Layers <see cref="LaunchGdnCommit"/> takes in one launch (TS_GRAPH_GDN_COMMIT_LAYERS).</summary>
        public const int GdnCommitLayers = 32;

        /// <summary>
        /// The argument of ts_graph_gdn_commit_f32, byte for byte (struct ts_graph_gdn_commit, 1,440 bytes): each layer's state
        /// source, output, saved scan inputs, conv history (at its first column) and conv window, its rows to step (0: the
        /// source's state copied; below 0: the state stays), then the shapes every layer shares.
        /// </summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        public struct GdnCommitArgs
        {
            public fixed long State[GdnCommitLayers];
            public fixed long Out[GdnCommitLayers];
            public fixed long Inputs[GdnCommitLayers];
            public fixed long ConvFrom[GdnCommitLayers];
            public fixed long ConvTo[GdnCommitLayers];
            public fixed int Steps[GdnCommitLayers];
            public int Layers, S, Heads, KeyHeads, SaveRows, ConvRows, Channels, ConvPitch;
        }

        /// <summary>
        /// A verify window's commit over <see cref="GdnCommitArgs.Layers"/> (at most <see cref="GdnCommitLayers"/>) gated delta-net
        /// layers in one launch (GraphFusion.DeltaNetCommit; see the kernel's contract): a layer with rows to step re-steps them
        /// from its saved inputs and state on ts_graph_gated_delta_net_rows4_f32's body (the one-row kernel's bits too), its
        /// outputs and state written to its output; every layer's conv window taken from its history.
        /// </summary>
        public void LaunchGdnCommit(GdnCommitArgs args, IntPtr stream)
        {
            if (args.Layers < 1 || args.Layers > GdnCommitLayers || args.S % 32 != 0 || args.S > 256)
                throw new ArgumentOutOfRangeException(nameof(args), $"{args.Layers} layers of S {args.S}");
            // The driver copies the argument's bytes when the launch is made (or recorded).
            GdnCommitArgs* p = &args;
            void** a = stackalloc void*[] { p };
            CudaDriverApi.cuLaunchKernel(TakesGdn8For(args.S) ? _gdn8Commit : _gdnCommit, (uint)args.Heads, (uint)((args.S + 15) / 16), (uint)args.Layers, 128,
                1, 1, 0, stream, (IntPtr)a, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Sequences <see cref="LaunchGatedDeltaNetScanSequences"/> takes in one launch (TS_GRAPH_GDN_SEQS).</summary>
        public const int GdnScanSequences = 16;

        /// <summary>Whether this image runs <see cref="LaunchGatedDeltaNetScanSequences"/>.</summary>
        public bool TakesGdnScanSequences => _gdnScanSeqs != IntPtr.Zero;

        /// <summary>The argument of ts_graph_gated_delta_net_scan4_seqs_f32, byte for byte (struct ts_graph_gdn_seqs): each
        /// sequence's q, k, v, gates, betas, state, output and saved inputs.</summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        public struct GdnScanSequencesArgs
        {
            public fixed long Q[GdnScanSequences];
            public fixed long K[GdnScanSequences];
            public fixed long V[GdnScanSequences];
            public fixed long G[GdnScanSequences];
            public fixed long Beta[GdnScanSequences];
            public fixed long State[GdnScanSequences];
            public fixed long Out[GdnScanSequences];
            public fixed long Save[GdnScanSequences];
        }

        /// <summary><see cref="LaunchGatedDeltaNetRows4"/>'s verify-window scan (no slot, no saved state, the rows' inputs saved)
        /// of <paramref name="sequences"/> sequences in one launch, each over its own buffers of <paramref name="tokens"/>
        /// tokens (its pointers in <paramref name="args"/>): each sequence's values are its own launch's.</summary>
        public void LaunchGatedDeltaNetScanSequences(GdnScanSequencesArgs args, int sequences, int s, int heads, int keyHeads, int tokens,
            bool perKeyDecay, int inputRows, IntPtr stream)
        {
            if (sequences < 1 || sequences > GdnScanSequences || s % 32 != 0 || s > 256)
                throw new ArgumentOutOfRangeException(nameof(sequences), $"{sequences} sequences of S {s}");
            GdnScanSequencesArgs* p = &args;
            void** a = stackalloc void*[] { p, &s, &heads, &keyHeads, &tokens, &inputRows };
            IntPtr scan = TakesGdn8For(s) ? (perKeyDecay ? _gdn8ScanSeqsKda : _gdn8ScanSeqs) : perKeyDecay ? _gdnScanSeqsKda : _gdnScanSeqs;
            CudaDriverApi.cuLaunchKernel(scan, (uint)heads, (uint)((s + 15) / 16), (uint)sequences, 128, 1, 1, 0,
                stream, (IntPtr)a, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Floats of a recurrence's saved inputs for <paramref name="rows"/> tokens: q and k [rows, keyHeads, s], v
        /// [rows, heads, s], the gates [rows, heads, s or 1] and betas [rows, heads], each a region of its own.</summary>
        public static long GatedDeltaNetInputFloats(int rows, int s, int heads, int keyHeads, bool perKeyDecay)
            => (long)rows * (2L * keyHeads * s + (long)heads * s + (long)heads * (perKeyDecay ? s : 1) + heads);

        /// <summary>ggml_softplus over <paramref name="n"/> contiguous floats.</summary>
        public void LaunchSoftplus(IntPtr x, IntPtr y, long n, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &y, &n };
            CudaDriverApi.cuLaunchKernel(_softplus, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Widest row <see cref="LaunchTopK"/> takes.</summary>
        public const int TopKMaxColumns = 4096;

        /// <summary>ggml_top_k over <paramref name="rows"/> contiguous rows of <paramref name="cols"/> floats: ids [rows, k],
        /// largest first, a tie going to the lower index.</summary>
        public void LaunchTopK(IntPtr x, IntPtr ids, int rows, int cols, int k, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &ids, &cols, &k };
            CudaDriverApi.cuLaunchKernel(_topk, (uint)rows, 1, 1, 256, 1, 1, (uint)(cols * 4), stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Most picks <see cref="LaunchTopKWide"/> takes.</summary>
        public const int TopKWideMaxPicks = 2048;

        /// <summary>ggml_top_k for many picks or wide rows (radix-selected, then sorted): the order and ties of
        /// <see cref="LaunchTopK"/>; <paramref name="k"/> &lt;= <see cref="TopKWideMaxPicks"/>.</summary>
        public void LaunchTopKWide(IntPtr x, IntPtr ids, int rows, int cols, int k, IntPtr stream)
        {
            int n2 = 1;
            while (n2 < k) n2 <<= 1;
            void** args = stackalloc void*[] { &x, &ids, &cols, &k, &n2 };
            CudaDriverApi.cuLaunchKernel(_topkWide, (uint)rows, 1, 1, 1024, 1, 1, (uint)(n2 * 8), stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Columns each block of <see cref="LaunchArgmax"/>'s first stage takes.</summary>
        public const int ArgmaxSlice = 4096;

        /// <summary>Bytes of the slices' picks <see cref="LaunchArgmax"/> needs for <paramref name="rows"/> rows.</summary>
        public static long ArgmaxPartBytes(int rows, int cols) => (long)rows * ((cols + ArgmaxSlice - 1) / ArgmaxSlice) * 8;

        /// <summary><see cref="LaunchTopKWide"/> at k = 1 (the same pick: the largest value, a tie to the lower index), over
        /// every SM: the slices' picks into <paramref name="part"/> (<see cref="ArgmaxPartBytes"/>), then a merge a row.</summary>
        public void LaunchArgmax(IntPtr x, IntPtr ids, IntPtr part, int rows, int cols, IntPtr stream)
        {
            int slice = ArgmaxSlice, slices = (cols + slice - 1) / slice;
            void** args = stackalloc void*[] { &x, &part, &cols, &slice };
            CudaDriverApi.cuLaunchKernel(_argmaxPart, (uint)slices, (uint)rows, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
            void** margs = stackalloc void*[] { &part, &ids, &slices };
            CudaDriverApi.cuLaunchKernel(_argmaxMerge, (uint)rows, 1, 1, 32, 1, 1, 0, stream, (IntPtr)margs, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Most picks <see cref="LaunchTopKFew"/> takes.</summary>
        public const int TopKFewMaxPicks = 16;

        /// <summary>Bytes of the slices' picks <see cref="LaunchTopKFew"/> needs.</summary>
        public static long TopKFewPartBytes(int rows, int cols, int k) => ArgmaxPartBytes(rows, cols) * k;

        /// <summary><see cref="LaunchTopKWide"/> for a few picks (<paramref name="k"/> &lt;= <see cref="TopKFewMaxPicks"/>), over every
        /// SM: each slice's k largest into <paramref name="part"/> (<see cref="TopKFewPartBytes"/>), then a merge a row. The same
        /// picks in the same order.</summary>
        public void LaunchTopKFew(IntPtr x, IntPtr ids, IntPtr part, int rows, int cols, int k, IntPtr stream)
        {
            int slice = ArgmaxSlice, slices = (cols + slice - 1) / slice, picks = slices * k;
            void** args = stackalloc void*[] { &x, &part, &cols, &slice, &k };
            CudaDriverApi.cuLaunchKernel(_topkFewPart, (uint)slices, (uint)rows, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
            void** margs = stackalloc void*[] { &part, &ids, &picks, &k };
            CudaDriverApi.cuLaunchKernel(_topkFewMerge, (uint)rows, 1, 1, 256, 1, 1, 0, stream, (IntPtr)margs, IntPtr.Zero).ThrowOnError();
        }

        internal bool TakesByteLookup => _byteLookup != IntPtr.Zero;

        internal void LaunchByteLookup(IntPtr packed, IntPtr table, IntPtr output, int count, IntPtr stream)
        {
            const int threads = 256;
            void** args = stackalloc void*[] { &packed, &table, &output, &count };
            CudaDriverApi.cuLaunchKernel(_byteLookup, (uint)((count - 1) / threads + 1), 1, 1, threads, 1, 1, 0, stream,
                (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ggml_get_rows into F32 rows by device int32 ids: src [batches, rowsPerBatch, rowLen] (F32, or F16 when
        /// <paramref name="half"/>) with rows <paramref name="rowPitch"/> elements apart, ids [batches, n].</summary>
        public void LaunchGetRows(IntPtr src, IntPtr ids, IntPtr output, int rowLen, int n, int rowsPerBatch, int batches, long rowPitch,
            bool half, IntPtr stream)
        {
            void** args = stackalloc void*[] { &src, &ids, &output, &rowLen, &n, &rowsPerBatch, &rowPitch };
            CudaDriverApi.cuLaunchKernel(half ? _getRowsF16 : _getRows, (uint)(n * batches), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The cache formats <see cref="LaunchAttentionPrep"/> writes (TS_GRAPH_CACHE_* in the kernel).</summary>
        public const int CacheF32 = 0, CacheF16 = 1, CacheQ8_0 = 2;

        /// <summary>
        /// ggml_set_rows into a q8_0 cache, and the F32 -> q8_0 copy of rows: for each of <paramref name="heads"/> heads, dst row
        /// ids[i] (first + i where <paramref name="ids"/> is zero, first re-read from a recorded step's dynamic block
        /// <paramref name="dyn"/> on every replay where it is given; rows <paramref name="dstRowBytes"/> and heads
        /// <paramref name="dstHeadBytes"/> bytes apart, <paramref name="dstRows"/> of them) takes F32 src row i of
        /// <paramref name="width"/> values (rows <paramref name="srcRow"/> and heads <paramref name="srcHead"/> floats apart), quantized
        /// as ggml's quantize_row_q8_0 - the bytes <see cref="LaunchAttentionPrep"/> writes for the same values.
        /// </summary>
        public void LaunchSetRowsQ8(IntPtr src, long srcRow, long srcHead, IntPtr ids, int first, IntPtr dst, long dstRowBytes, long dstHeadBytes,
            int dstRows, int width, int count, int heads, IntPtr stream, IntPtr dyn = default)
        {
            if (width < 32 || width % 32 != 0 || count < 1 || heads < 1 || heads > ushort.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(width), $"q8_0 rows: {count} rows of {heads} heads of {width} values");
            void** args = stackalloc void*[] { &src, &srcRow, &srcHead, &ids, &first, &dyn, &dst, &dstRowBytes, &dstHeadBytes, &dstRows, &width };
            uint warps = (uint)Math.Min(8, width / 32);
            CudaDriverApi.cuLaunchKernel(_setRowsQ8, (uint)count, (uint)heads, 1, 32 * warps, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>q8_0 rows [0, <paramref name="rows"/>) of <paramref name="heads"/> heads (rows <paramref name="rowBytes"/> and heads
        /// <paramref name="headBytes"/> bytes apart) as F32 [heads][rows][width]: RN_F16(code * d) widened, the values the flash
        /// kernels' tiles hold.</summary>
        public void LaunchQ8ToF32(IntPtr src, long rowBytes, long headBytes, IntPtr dst, int rows, int heads, int width, IntPtr stream)
        {
            if (width < 32 || width % 32 != 0 || rows < 1 || heads < 1 || heads > ushort.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(width), $"q8_0 to F32: {rows} rows of {heads} heads of {width} values");
            void** args = stackalloc void*[] { &src, &rowBytes, &headBytes, &dst, &rows, &width };
            CudaDriverApi.cuLaunchKernel(_q8ToF32, (uint)rows, (uint)heads, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ggml_set_rows by device int32 ids: dst row ids[i] (F32, or F16 when <paramref name="half"/>; rows
        /// <paramref name="dstPitch"/> elements apart) takes contiguous F32 src row i.</summary>
        public void LaunchSetRows(IntPtr src, IntPtr ids, IntPtr dst, int count, int rowLen, long dstPitch, int dstRows, bool half, IntPtr stream)
        {
            int h = half ? 1 : 0;
            void** args = stackalloc void*[] { &src, &ids, &dst, &rowLen, &dstPitch, &dstRows, &h };
            CudaDriverApi.cuLaunchKernel(_setRows, (uint)count, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Whether this image runs <see cref="LaunchSetRowsHeads"/>.</summary>
        public bool TakesSetRowsHeads => _setRowsHeads != IntPtr.Zero;

        /// <summary><see cref="LaunchSetRows"/> into each of <paramref name="heads"/> heads' blocks (<paramref name="dstHead"/> elements
        /// apart; src heads <paramref name="srcHead"/> floats apart) in one launch: the same rows into each head's block.</summary>
        public void LaunchSetRowsHeads(IntPtr src, long srcHead, IntPtr ids, IntPtr dst, long dstHead, int heads, int count, int rowLen,
            long dstPitch, int dstRows, bool half, IntPtr stream)
        {
            int h = half ? 1 : 0;
            void** args = stackalloc void*[] { &src, &srcHead, &ids, &dst, &dstHead, &rowLen, &dstPitch, &dstRows, &h };
            CudaDriverApi.cuLaunchKernel(_setRowsHeads, (uint)count, (uint)heads, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The members a pool of <see cref="LaunchSoftmaxGatedPoolKeys"/> has (GLM-5.3 Flash's kpool).</summary>
        public const int SoftmaxGatedPoolRatio = 4;

        /// <summary>Whether the loaded image has <see cref="LaunchSoftmaxGatedPoolKeys"/>'s kernel.</summary>
        public bool TakesSoftmaxGatedPoolKeys => _poolKeysSoftmaxGated4 != IntPtr.Zero;

        /// <summary>GLM-5.3 Flash's pool keys at selection (GraphFusion.SoftmaxGatedPoolKeys): keys [pools][d] F32, pool b's
        /// channel c the sum over its four members m of key_m[c] * softmax_m(gate_m[c] + ape[m][c]), the members' [key | gate]
        /// read from <paramref name="cache"/>'s rows (F16 where <paramref name="half"/>, else F32; <paramref name="rowWidth"/>
        /// values apart) named by <paramref name="members"/> [pools * 4] (I32); ape [4][d] F32.</summary>
        public void LaunchSoftmaxGatedPoolKeys(IntPtr cache, IntPtr members, IntPtr ape, IntPtr keys, int d, int pools, long rowWidth, bool half,
            IntPtr stream)
        {
            int h = half ? 1 : 0;
            long total = (long)pools * d;
            void** args = stackalloc void*[] { &cache, &members, &ape, &keys, &d, &pools, &rowWidth, &h };
            CudaDriverApi.cuLaunchKernel(_poolKeysSoftmaxGated4, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Most q floats (heads * d) a row of <see cref="LaunchLightningIndexer"/> holds; d &lt;= 256.</summary>
        public const int LightningIndexerMaxQ = 12 * 1024;

        /// <summary>ggml_lightning_indexer over F32: q [rows, heads, d], keys [n, d], w [rows, heads], mask [maskRows, n];
        /// out [rows, n].</summary>
        public void LaunchLightningIndexer(IntPtr q, IntPtr keys, IntPtr w, IntPtr mask, IntPtr output, int d, int heads, int n, int rows,
            int maskRows, IntPtr stream)
        {
            void** args = stackalloc void*[] { &q, &keys, &w, &mask, &output, &d, &heads, &n, &maskRows };
            CudaDriverApi.cuLaunchKernel(_lightningIndexer, (uint)((n + 7) / 8), (uint)rows, 1, 256, 1, 1, (uint)(heads * d * 4), stream,
                (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The cells each of <paramref name="rows"/> F32 mask rows of <paramref name="n"/> keeps (above -inf), in
        /// order: cells [rows, n], count [rows].</summary>
        public void LaunchMaskCells(IntPtr mask, IntPtr cells, IntPtr count, int rows, int n, IntPtr stream)
        {
            void** args = stackalloc void*[] { &mask, &cells, &count, &n };
            CudaDriverApi.cuLaunchKernel(_maskCells, (uint)rows, 1, 1, 1024, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Whether the module has <see cref="LaunchMaskCellsZero"/>.</summary>
        public bool TakesMaskCellsZero => _maskCellsZero != IntPtr.Zero;

        /// <summary><see cref="LaunchMaskCells"/> for <see cref="LaunchSinkAttentionListed"/>: each count has its sign bit set
        /// where every kept cell's mask value is zero, so the attention reads none of them (the same values).</summary>
        public void LaunchMaskCellsZero(IntPtr mask, IntPtr cells, IntPtr count, int rows, int n, IntPtr stream)
        {
            void** args = stackalloc void*[] { &mask, &cells, &count, &n };
            CudaDriverApi.cuLaunchKernel(_maskCellsZero, (uint)rows, 1, 1, 1024, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Whether the module has the exact-rows product (<see cref="LaunchRowsProduct"/>).</summary>
        public bool TakesRowsProduct => _rowsFinish != IntPtr.Zero;

        /// <summary>Inputs a part of the exact-rows product's reduction takes (TS_ROWS_PART; the GGML backend's TSG_ROWS_PRODUCT_PART).</summary>
        public const long RowsProductPart = 2048;

        /// <summary>Floats <see cref="LaunchRowsProduct"/>'s output needs for <paramref name="n"/> outputs of <paramref name="c"/>
        /// columns over <paramref name="k"/> inputs: the product, and where several parts are summed apart, each part's sums after it.</summary>
        public static long RowsProductFloats(long k, long n, long c)
        {
            long parts = (k + RowsProductPart - 1) / RowsProductPart;
            bool whole = c <= 4 && parts > 1 && parts <= 16;
            return n * c * (parts > 1 && !whole ? parts + 1 : 1);
        }

        /// <summary>
        /// GraphOp.MulMat at GraphProductPrecision.ExactRows: out [c, n] = x [c, k] times w [n, k]^T (w F32 (type 0), F16 (1) or
        /// BF16 (30), rows <paramref name="wRow"/> bytes apart), every output reduced in one order fixed by k whatever the column
        /// count (the GGML backend's TSG_GRAPH_ROWS_PRODUCT kernels and launch choices, so the same bits): a warp a row and part
        /// for up to 4 columns (the parts in one launch where 2 to 16), else tiles of 16 or 32 columns; parts' sums in order.
        /// <paramref name="output"/> holds <see cref="RowsProductFloats"/> floats.
        /// </summary>
        public void LaunchRowsProduct(IntPtr w, long wRow, int type, IntPtr x, IntPtr output, long k, long n, long c, IntPtr stream)
        {
            long part = RowsProductPart, parts = (k + part - 1) / part;
            if (n == 0 || c == 0) return;
            IntPtr target = parts > 1 ? output + (nint)(n * c * sizeof(float)) : output;
            long stride = n * c;
            bool pairs = k % 2 == 0 && wRow % 8 == 0 && ((long)w & 7) == 0 && ((long)x & 7) == 0;
            if (c <= 4)
            {
                bool one = c == 1;
                if (parts > 1 && parts <= 16)
                {
                    IntPtr f = one ? (pairs ? _rowsWholeC1P : _rowsWholeC1) : (pairs ? _rowsWholeC4P : _rowsWholeC4);
                    void** wa = stackalloc void*[] { &w, &wRow, &type, &x, &output, &k, &n, &c, &part };
                    CudaDriverApi.cuLaunchKernel(f, (uint)n, 1, 1, (uint)(32 * parts), 1, 1, 0, stream, (IntPtr)wa, IntPtr.Zero).ThrowOnError();
                    return;
                }
                IntPtr g = one ? (pairs ? _rowsNarrowC1P : _rowsNarrowC1) : (pairs ? _rowsNarrowC4P : _rowsNarrowC4);
                void** na = stackalloc void*[] { &w, &wRow, &type, &x, &target, &k, &n, &c, &part, &stride };
                CudaDriverApi.cuLaunchKernel(g, (uint)((n + 3) / 4), 1, (uint)parts, 128, 1, 1, 0, stream, (IntPtr)na, IntPtr.Zero).ThrowOnError();
            }
            else
            {
                void** ta = stackalloc void*[] { &w, &wRow, &type, &x, &target, &k, &n, &c, &part, &stride };
                if (pairs)
                    CudaDriverApi.cuLaunchKernel(_rowsPairsR4C16, (uint)((n + 31) / 32), (uint)((c + 15) / 16), (uint)parts, 256, 1, 1, 0, stream,
                        (IntPtr)ta, IntPtr.Zero).ThrowOnError();
                else if (c <= 16)
                    CudaDriverApi.cuLaunchKernel(_rowsTiledR2C16, (uint)((n + 15) / 16), (uint)((c + 15) / 16), (uint)parts, 256, 1, 1, 0, stream,
                        (IntPtr)ta, IntPtr.Zero).ThrowOnError();
                else
                    CudaDriverApi.cuLaunchKernel(_rowsTiledR2C32, (uint)((n + 15) / 16), (uint)((c + 31) / 32), (uint)parts, 256, 1, 1, 0, stream,
                        (IntPtr)ta, IntPtr.Zero).ThrowOnError();
            }
            if (parts > 1)
            {
                long count = n * c;
                void** fa = stackalloc void*[] { &output, &count, &parts };
                CudaDriverApi.cuLaunchKernel(_rowsFinish, (uint)((count + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)fa, IntPtr.Zero).ThrowOnError();
            }
        }

        /// <summary>Whether the module has the sink attention over listed keys (<see cref="LaunchSinkAttentionListed"/>).</summary>
        public bool TakesSinkAttentionListed => _sinkAttnListedF16 != IntPtr.Zero;

        /// <summary>The most rows a <see cref="LaunchSinkAttentionListed"/> launch takes (its grid's y extent).</summary>
        public const int SinkAttentionListedMaxRows = 65535;

        /// <summary>
        /// Attention with a sink logit per head over one shared K / V head's listed keys (<see cref="LaunchMaskCells"/>'s cells and
        /// count of each row), each key's mask value added: q [rows, heads, d] at <paramref name="qRow"/> / <paramref name="qHead"/>
        /// floats apart, k and v rows (F16 when <paramref name="half"/>, else F32) <paramref name="kPitch"/> / <paramref name="vPitch"/>
        /// elements apart, mask [rows, nkv], out [rows, heads, d]. d a multiple of 32, at most 512. Null <paramref name="cells"/>: a
        /// row's keys are cells 0 .. count - 1; null <paramref name="mask"/>, or a row's count with its sign bit set
        /// (<see cref="LaunchMaskCellsZero"/>): every listed key's mask is 0 (nothing added, no mask value read).
        /// </summary>
        public void LaunchSinkAttentionListed(IntPtr q, IntPtr k, IntPtr v, IntPtr mask, IntPtr cells, IntPtr count, IntPtr sinks, IntPtr output,
            int rows, int heads, int d, int nkv, long qRow, long qHead, long kPitch, long vPitch, float scale, bool half, IntPtr stream)
        {
            void** args = stackalloc void*[] { &q, &k, &v, &mask, &cells, &count, &sinks, &output, &heads, &d, &nkv, &qRow, &qHead, &kPitch, &vPitch, &scale };
            CudaDriverApi.cuLaunchKernel(half ? _sinkAttnListedF16 : _sinkAttnListedF32, (uint)heads, (uint)rows, 1, 256, 1, 1, 0, stream,
                (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ggml_top_k_mask over F32 (see the kernel's contract); <paramref name="score"/>, <paramref name="blocks"/>
        /// and <paramref name="extra"/> may be zero.</summary>
        public void LaunchTopKMask(IntPtr mask, IntPtr picks, IntPtr score, IntPtr blocks, IntPtr extra, IntPtr output, int rows, int nkv,
            int maskRows, int top, int nPick, int cells, int nBlocks, int nExtra, IntPtr stream)
        {
            void** args = stackalloc void*[] { &mask, &picks, &score, &blocks, &extra, &output, &nkv, &maskRows, &top, &nPick, &cells, &nBlocks, &nExtra };
            CudaDriverApi.cuLaunchKernel(_topkMask, (uint)rows, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Convert <paramref name="n"/> contiguous elements between F16 and F32 (<paramref name="toHalf"/>: F32 to F16).</summary>
        public void LaunchConvert(IntPtr x, IntPtr y, long n, bool toHalf, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &y, &n };
            CudaDriverApi.cuLaunchKernel(toHalf ? _f32ToF16 : _f16ToF32, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>A layer's routes split between the device (its tier: <paramref name="onDevice"/>[e] == 1, and up to
        /// <paramref name="gpuMisses"/> distinct experts the host holds where the device can read them: onDevice[e] == 2) and the host
        /// (less each route at <paramref name="tailRank"/> or lower to an expert the device tier does not hold, staged or not:
        /// the route-tail skip, decided for each route alone, 0 off), for
        /// <paramref name="rows"/> rows of <paramref name="perRow"/> routes, each counted in <paramref name="counts"/> (per expert):
        /// the device's into <paramref name="devSel"/> (-1 for a host route); when any route is the host's, the input and
        /// routes published to <paramref name="box"/> and its counter advanced (<paramref name="missDev"/> says which).</summary>
        public void LaunchMoeRouteSplit(IntPtr x, IntPtr sel, IntPtr selW, IntPtr onDevice, int n, int rows, int perRow, int layer,
            int tailRank, IntPtr devSel, IntPtr counts, CudaHostExpertMailbox box, IntPtr missDev, IntPtr stream, in MoeStaging staging = default)
        {
            IntPtr xOut = box.XDev, idsOut = box.IdsDev, wOut = box.WDev, hdr = box.HeaderDev, seq = box.SeqDev;
            int gpuMisses = staging.Capacity;
            IntPtr tg = staging.Gate, tu = staging.Up, td = staging.Down, list = staging.List, count = staging.Count;
            ulong slots = (ulong)staging.Slots.ToInt64();
            long stride = staging.Stride, offUp = staging.OffUp, offDown = staging.OffDown;
            void** args = stackalloc void*[] { &x, &sel, &selW, &onDevice, &n, &rows, &perRow, &layer, &tailRank, &devSel, &counts, &xOut, &idsOut, &wOut,
                &hdr, &seq, &missDev, &gpuMisses, &tg, &tu, &td, &slots, &stride, &offUp, &offDown, &list, &count };
            CudaDriverApi.cuLaunchKernel(_routeSplit, 1, 1, 1, 1024, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>A layer's staging of host experts for its device kernels (<see cref="LaunchMoeRouteSplit"/>): the tables
        /// the split points at the slots and their resting entries (Src*), the slots, and the plan (List, Count). Capacity 0:
        /// the host computes every miss.</summary>
        public readonly struct MoeStaging
        {
            public int Capacity { get; init; }
            public IntPtr Gate { get; init; }
            public IntPtr Up { get; init; }
            public IntPtr Down { get; init; }
            public IntPtr SrcGate { get; init; }
            public IntPtr SrcUp { get; init; }
            public IntPtr SrcDown { get; init; }
            /// <summary>The tables' resting entries the wait restores (where they differ from the copy's sources: the host
            /// experts rest at a zeroed expert while their bytes stay mapped), else zero (the sources).</summary>
            public IntPtr HomeGate { get; init; }
            public IntPtr HomeUp { get; init; }
            public IntPtr HomeDown { get; init; }
            public IntPtr Slots { get; init; }
            public long Stride { get; init; }
            public long OffUp { get; init; }
            public long OffDown { get; init; }
            public long BytesGate { get; init; }
            public long BytesUp { get; init; }
            public long BytesDown { get; init; }
            public IntPtr List { get; init; }
            public IntPtr Count { get; init; }
        }

        /// <summary>The staged experts' bytes into their slots over the link (<see cref="MoeStaging"/>).</summary>
        public void LaunchMoeStageCopy(in MoeStaging staging, IntPtr stream)
        {
            const int chunks = 16;
            IntPtr list = staging.List, count = staging.Count, sg = staging.SrcGate, su = staging.SrcUp, sd = staging.SrcDown, slots = staging.Slots;
            long bg = staging.BytesGate, bu = staging.BytesUp, bd = staging.BytesDown, stride = staging.Stride, offUp = staging.OffUp, offDown = staging.OffDown;
            int c = chunks;
            void** args = stackalloc void*[] { &list, &count, &sg, &su, &sd, &bg, &bu, &bd, &slots, &stride, &offUp, &offDown, &c };
            CudaDriverApi.cuLaunchKernel(_stageCopy, (uint)(staging.Capacity * chunks), 3, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Wait for the host's answer to the layer's doorbell (when one rang) and add its sum into
        /// <paramref name="dst"/> (<paramref name="n"/> floats); with a staging, its experts' table entries restored first.</summary>
        public void LaunchMoeWaitAdd(CudaHostExpertMailbox box, IntPtr dst, int n, IntPtr missDev, IntPtr stream, in MoeStaging staging = default)
        {
            IntPtr flag = box.FlagDev, seq = box.SeqDev, count = box.CountDev, outDev = box.OutDev;
            IntPtr list = staging.Capacity > 0 ? staging.List : IntPtr.Zero, staged = staging.Count;
            IntPtr tg = staging.Gate, tu = staging.Up, td = staging.Down;
            IntPtr sg = staging.HomeGate != IntPtr.Zero ? staging.HomeGate : staging.SrcGate;
            IntPtr su = staging.HomeUp != IntPtr.Zero ? staging.HomeUp : staging.SrcUp;
            IntPtr sd = staging.HomeDown != IntPtr.Zero ? staging.HomeDown : staging.SrcDown;
            void** args = stackalloc void*[] { &flag, &seq, &count, &outDev, &dst, &n, &missDev, &list, &staged, &tg, &tu, &td, &sg, &su, &sd };
            CudaDriverApi.cuLaunchKernel(_waitAdd, (uint)Math.Min(16, Math.Max(1, (n + 255) / 256)), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The hyper-connection read's grouped norm: each of <paramref name="rows"/> x <paramref name="hc"/> streams
        /// of <paramref name="n"/> RMS-normed, times the [hc * n] gammas. With <paramref name="injW"/> (the injection weights
        /// [hc, hc * n] as F32, hc at most 8) each stream's slice of the normed row is also dotted with every row's slice into
        /// <paramref name="injPart"/> [rows * hc, hc], which <see cref="LaunchHcGateMix"/> sums into the injection logits.</summary>
        public void LaunchHcNorm(IntPtr x, IntPtr gamma, IntPtr y, int rows, int n, int hc, float eps, IntPtr stream, IntPtr yq = default,
            IntPtr injW = default, IntPtr injPart = default)
        {
            void** args = stackalloc void*[] { &x, &gamma, &y, &n, &hc, &eps, &yq, &injW, &injPart };
            // Few streams (a decode or verify step): wide blocks; a prompt chunk's many streams fill the device at 256.
            uint threads = rows * hc < 64 ? 1024u : 256u;
            CudaDriverApi.cuLaunchKernel(_hcNorm, (uint)(rows * hc), 1, 1, threads, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        internal bool TakesHcScatterNorm => _hcScatterNorm != IntPtr.Zero;

        /// <summary>The prompt-width scatter and grouped norm with their F32 outputs and optional injection partials.</summary>
        public void LaunchHcScatterNorm(IntPtr streamIn, IntPtr block, IntPtr inject, IntPtr output, IntPtr gamma, IntPtr norm,
            IntPtr injW, IntPtr injPart, int rows, float eps, IntPtr stream)
        {
            void** args = stackalloc void*[] { &streamIn, &block, &inject, &gamma, &output, &norm, &injW, &injPart, &eps };
            CudaDriverApi.cuLaunchKernel(_hcScatterNorm, (uint)(rows * 4), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Slices of 256 values <see cref="LaunchHcPartials"/> and <see cref="LaunchHcApply"/> split a stream into, and the
        /// floats each slice's partials take.</summary>
        public const int HcSlice = 256, HcPartialFloats = 9;

        /// <summary>The decode-size grouped norm's first pass (<paramref name="n"/> % <see cref="HcSlice"/> == 0, hc at most 8):
        /// per row and slice of 256 values, the sum of squares and, with <paramref name="injW"/>, the injection weights' partial
        /// dots of x * gamma, into <paramref name="partials"/> [rows, hc * n / 256, <see cref="HcPartialFloats"/>].</summary>
        public void LaunchHcPartials(IntPtr x, IntPtr gamma, IntPtr injW, IntPtr partials, int rows, int n, int hc, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &gamma, &injW, &partials, &n, &hc };
            CudaDriverApi.cuLaunchKernel(_hcPartials, (uint)(hc * n / HcSlice), (uint)rows, 1, HcSlice, 1, 1, 0, stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The second pass: <paramref name="y"/> the normed streams (and <paramref name="yq"/> their q8_1 copy unless
        /// zero) from <see cref="LaunchHcPartials"/>' partials; with <paramref name="inject"/> also the injection logits [rows, hc].</summary>
        public void LaunchHcApply(IntPtr x, IntPtr gamma, IntPtr partials, IntPtr y, IntPtr yq, IntPtr inject, int rows, int n, int hc,
            float eps, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &gamma, &partials, &y, &yq, &inject, &n, &hc, &eps };
            CudaDriverApi.cuLaunchKernel(_hcApply, (uint)(hc * n / HcSlice), (uint)rows, 1, HcSlice, 1, 1, 0, stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>y = silu(x * scale) over <paramref name="n"/> contiguous floats; with <paramref name="yq"/> (n a multiple of
        /// 32) y also as q8_1, as <see cref="CudaKernels"/>' row quantizer writes it.</summary>
        public void LaunchScaleSilu(IntPtr x, IntPtr y, long n, float scale, IntPtr stream, IntPtr yq = default)
        {
            void** args = stackalloc void*[] { &x, &y, &n, &scale, &yq };
            CudaDriverApi.cuLaunchKernel(_scaleSilu, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The read's mix: each row's streams' mean of xn * sigmoid(gates); with <paramref name="outq"/> (n a multiple
        /// of 32) also as q8_1. With <paramref name="injPart"/> (<see cref="LaunchHcNorm"/>'s) also the injection logits
        /// <paramref name="inject"/> [rows, hc], each the sum of its row's streams' partial dots in stream order.</summary>
        public void LaunchHcGateMix(IntPtr xn, IntPtr gates, IntPtr output, int rows, int n, int hc, IntPtr stream, IntPtr outq = default,
            IntPtr injPart = default, IntPtr inject = default)
        {
            void** args = stackalloc void*[] { &xn, &gates, &output, &rows, &n, &hc, &outq, &injPart, &inject };
            long total = (long)rows * n;
            CudaDriverApi.cuLaunchKernel(_hcGateMix, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The scatter: each stream plus the block output weighted by 2 * sigmoid(inject / hc).</summary>
        /// <summary>A block's scatter into <paramref name="output"/> (<see cref="LaunchHcScatter"/>'s arithmetic) and the next
        /// read's first pass over the scattered streams (<see cref="LaunchHcPartials"/>' arithmetic) in one launch.</summary>
        public void LaunchHcPostPartials(IntPtr streamIn, IntPtr block, IntPtr inject, IntPtr output, IntPtr gamma, IntPtr injW,
            IntPtr partials, int rows, int n, int hc, IntPtr stream)
        {
            void** args = stackalloc void*[] { &streamIn, &block, &inject, &output, &gamma, &injW, &partials, &n, &hc };
            CudaDriverApi.cuLaunchKernel(_hcPostPartials, (uint)(hc * n / HcSlice), (uint)rows, 1, HcSlice, 1, 1, 0, stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ts_rope_ex_f32's rotary over a strided source (row r head r % heads of token r / heads, at token and head
        /// strides in floats) into contiguous rows: the rotated values that kernel writes.</summary>
        public void LaunchRopeExStrided(IntPtr input, long tokenStride, long headStride, int heads, IntPtr positions, IntPtr output, int rows,
            int cols, int ropeDim, int mode, bool positionsAreInt32, int ctx, float freqBase, float freqScale, float extFactor, float attnFactor,
            float betaFast, float betaSlow, IntPtr stream)
        {
            int ints = positionsAreInt32 ? 1 : 0, add = 0;
            void** args = stackalloc void*[] { &input, &tokenStride, &headStride, &heads, &positions, &output, &rows, &cols, &ropeDim, &mode, &ints,
                &ctx, &freqBase, &freqScale, &extFactor, &attnFactor, &betaFast, &betaSlow, &add };
            long work = Math.Max((long)rows * (Math.Min(ropeDim, cols) / 2), (long)rows * cols);
            CudaDriverApi.cuLaunchKernel(_ropeStrided, (uint)((work + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        public void LaunchHcScatter(IntPtr streamIn, IntPtr block, IntPtr inject, IntPtr output, int rows, int n, int hc, IntPtr stream)
        {
            void** args = stackalloc void*[] { &streamIn, &block, &inject, &output, &rows, &n, &hc };
            long total = (long)rows * hc * n;
            CudaDriverApi.cuLaunchKernel(_hcScatter, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The most rows <see cref="LaunchGroupedQ8Rows"/> takes (a verify window's).</summary>
        public const int GroupedQ8MaxRows = 16;

        /// <summary>Whether the loaded image has <see cref="LaunchGroupedQ8Rows"/>'s kernels.</summary>
        public bool TakesGroupedQ8Rows => _groupedQ8Rows[3] != IntPtr.Zero;

        /// <summary>A Q8_0 weight in <paramref name="groups"/> groups of <paramref name="n"/> rows of <paramref name="k"/> values
        /// (k % 128 == 0) times each group's <paramref name="rows"/> rows of x [groups][rows][k] F32 (at most
        /// <see cref="GroupedQ8MaxRows"/>), the weight dequantized exactly and the activations F32: y [groups][rows][n].</summary>
        public void LaunchGroupedQ8Rows(IntPtr w, IntPtr x, IntPtr y, int k, int n, int groups, int rows, IntPtr stream)
        {
            if (rows < 1 || rows > GroupedQ8MaxRows || k % 128 != 0)
                throw new ArgumentOutOfRangeException(nameof(rows), $"a grouped Q8_0 product of {rows} rows of {k} values");
            IntPtr fn = _groupedQ8Rows[rows == 1 ? 0 : rows <= 4 ? 1 : rows <= 8 ? 2 : 3];
            void** args = stackalloc void*[] { &w, &x, &y, &k, &n, &rows };
            CudaDriverApi.cuLaunchKernel(fn, (uint)((n + 7) / 8), (uint)groups, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Whether the loaded image has <see cref="LaunchKdaDecay"/>'s kernel.</summary>
        public bool TakesKdaDecay => _kdaDecay != IntPtr.Zero;

        /// <summary>GLM-5.3 Flash's KDA log decay (GraphFusion.KdaDecay): y = lb * sigmoid(-((f + dt) * a)), f and y
        /// [rows][heads * d] (<paramref name="n"/> values), dt [heads * d], a [heads]; the ops' arithmetic.</summary>
        public void LaunchKdaDecay(IntPtr f, IntPtr dt, IntPtr a, IntPtr y, int d, int heads, long n, float lb, IntPtr stream)
        {
            void** args = stackalloc void*[] { &f, &dt, &a, &y, &d, &heads, &n, &lb };
            CudaDriverApi.cuLaunchKernel(_kdaDecay, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Whether the loaded image has <see cref="LaunchL2Norm"/>'s kernel.</summary>
        public bool TakesL2Norm => _l2Norm != IntPtr.Zero;

        /// <summary>ggml_l2_norm over <paramref name="rows"/> contiguous rows of <paramref name="cols"/> floats in one launch, the
        /// ops' arithmetic (squares, ts_graph_sum_rows_f32's sum, the square root, the clamp to eps, the division).</summary>
        public void LaunchL2Norm(IntPtr x, IntPtr y, int rows, int cols, float eps, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &y, &cols, &eps };
            CudaDriverApi.cuLaunchKernel(_l2Norm, (uint)rows, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ggml_sum_rows over <paramref name="rows"/> contiguous rows of <paramref name="cols"/> floats.</summary>
        public void LaunchSumRows(IntPtr x, IntPtr y, int rows, int cols, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &y, &cols };
            CudaDriverApi.cuLaunchKernel(_sumRows, (uint)rows, 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>y [rows, outs] = x [rows, k] (rows <paramref name="xPitch"/> floats apart) times the F32 weight
        /// [outs, k] transposed, one block an output and eight rows; for products with few outputs and rows.</summary>
        /// <summary>moe + shared * sigmoid(x . w) per row (GraphFusion.SharedExpertGate), the dot summed as
        /// <see cref="LaunchSmallMatvec"/> sums it.</summary>
        public void LaunchSharedGateAdd(IntPtr moe, IntPtr shared, IntPtr x, IntPtr w, IntPtr output, int rows, int k, long xPitch, int n, IntPtr stream)
        {
            void** args = stackalloc void*[] { &moe, &shared, &x, &w, &output, &rows, &k, &xPitch, &n };
            uint threads = (uint)Math.Clamp(((k + 3) / 4 + 31) / 32 * 32, 32, 1024);
            CudaDriverApi.cuLaunchKernel(_sharedGate, 1, (uint)((rows + 7) / 8), 1, threads, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        public void LaunchSmallMatvec(IntPtr x, IntPtr w, IntPtr y, int rows, int k, int outs, long xPitch, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &w, &y, &rows, &k, &outs, &xPitch };
            // Threads across k: a float4 each, up to 1024.
            uint threads = (uint)Math.Clamp(((k + 3) / 4 + 31) / 32 * 32, 32, 1024);
            CudaDriverApi.cuLaunchKernel(_smallMatvec, (uint)outs, (uint)((rows + 7) / 8), 1, threads, 1, 1, 0, stream, (IntPtr)args,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>counts[ids[i]] += 1 for the <paramref name="n"/> route ids in [0, <paramref name="experts"/>).</summary>
        public void LaunchCountRoutes(IntPtr ids, int n, IntPtr counts, int experts, IntPtr stream)
        {
            void** args = stackalloc void*[] { &ids, &n, &counts, &experts };
            CudaDriverApi.cuLaunchKernel(_countRoutes, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>out = a op b over a's <paramref name="na"/> extents (ne0 first), b repeating where its
        /// <paramref name="nb"/> extent is 1; op 0 add, 1 sub, 2 mul, 3 div; contiguous F32.</summary>
        public void LaunchBinaryBroadcast(IntPtr a, IntPtr b, IntPtr output, long[] na, long[] nb, int op, IntPtr stream)
        {
            long n = na[0] * na[1] * na[2] * na[3];
            long a0 = na[0], a1 = na[1], a2 = na[2], b0 = nb[0], b1 = nb[1], b2 = nb[2], b3 = nb[3];
            void** args = stackalloc void*[] { &a, &b, &output, &n, &a0, &a1, &a2, &b0, &b1, &b2, &b3, &op };
            CudaDriverApi.cuLaunchKernel(_binaryBcast, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        public bool TakesMoeWeightedReduce => _moeWeightedReduce != IntPtr.Zero;
        public bool TakesIndexedMoeWeightedReduce => TakesMoeWeightedReduce && _moeWeightedReduceIndexed != IntPtr.Zero;

        public void LaunchMoeWeightedReduce(IntPtr down, IntPtr weights, IntPtr scales, IntPtr output, int width, int routes,
            int rows, IntPtr stream)
        {
            const uint threads = 256;
            void** args = stackalloc void*[] { &down, &weights, &scales, &output, &width, &routes, &rows };
            CudaDriverApi.cuLaunchKernel(_moeWeightedReduce, (uint)(width - 1) / threads + 1, (uint)Math.Min(rows, 65535),
                1, threads, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        public void LaunchIndexedMoeWeightedReduce(IntPtr down, IntPtr order, IntPtr weights, IntPtr scales, IntPtr output,
            int width, int routes, int rows, IntPtr stream)
        {
            const uint threads = 256;
            void** args = stackalloc void*[] { &down, &order, &weights, &scales, &output, &width, &routes, &rows };
            CudaDriverApi.cuLaunchKernel(_moeWeightedReduceIndexed, (uint)(width - 1) / threads + 1, (uint)Math.Min(rows, 65535),
                1, threads, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ggml_sqrt over <paramref name="n"/> contiguous floats.</summary>
        public void LaunchSqrt(IntPtr x, IntPtr y, long n, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &y, &n };
            CudaDriverApi.cuLaunchKernel(_sqrt, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ggml_gelu_erf over <paramref name="n"/> contiguous floats.</summary>
        public void LaunchGeluErf(IntPtr x, IntPtr y, long n, IntPtr stream)
        {
            void** args = stackalloc void*[] { &x, &y, &n };
            CudaDriverApi.cuLaunchKernel(_geluErf, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The <paramref name="blocks"/> blocks of a q8_0 weight (34 bytes each) as F32 values (32 each), code * d in F32
        /// as ggml's dequantize_row_q8_0 computes them.</summary>
        public void LaunchQ8WeightToF32(IntPtr src, IntPtr dst, long blocks, IntPtr stream)
        {
            void** args = stackalloc void*[] { &src, &dst, &blocks };
            CudaDriverApi.cuLaunchKernel(_q8WeightToF32, (uint)((blocks + 7) / 8), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ggml_ssm_conv: x [n_s, channels, length] (time innermost), w [channels, width] (contiguous):
        /// out [n_s, length - width + 1, channels].</summary>
        public void LaunchSsmConv(IntPtr x, IntPtr w, IntPtr output, int channels, int length, int width, int sequences, IntPtr stream)
        {
            int nt = length - width + 1;
            long total = (long)sequences * nt * channels;
            void** args = stackalloc void*[] { &x, &w, &output, &channels, &length, &width, &nt, &sequences };
            CudaDriverApi.cuLaunchKernel(_ssmConv, (uint)((total + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>ggml_ssm_scan for Mamba-2 over contiguous F32 buffers (see the kernel's contract): y then
        /// <paramref name="keep"/> state slots into <paramref name="output"/>.</summary>
        public void LaunchSsmScan(IntPtr s, IntPtr x, IntPtr dt, IntPtr a, IntPtr b, IntPtr c, IntPtr ids, IntPtr output,
            int heads, int headDim, int groups, int stateSize, int tokens, int sequences, int keep, IntPtr stream)
        {
            void** args = stackalloc void*[] { &s, &x, &dt, &a, &b, &c, &ids, &output, &heads, &headDim, &groups, &stateSize, &tokens, &sequences, &keep };
            uint rows = (uint)(((long)heads * headDim + 3) / 4);
            CudaDriverApi.cuLaunchKernel(_ssmScan, rows, (uint)sequences, 1, 128, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Tokens a block of the tiled DeltaNet prep takes (TS_GRAPH_PREP_TILE).</summary>
        internal const int DeltaNetPrepTile = 32;

        /// <summary>
        /// GraphFusion.DeltaNetPrep over contiguous F32 buffers (see the kernel's contract). A prompt chunk (a tile of rows or
        /// more, heads of up to 256, a conv of up to 4 taps) runs on the tiled kernel, the same values bit for bit: its conv
        /// inputs read once and conv_in written along time (the per-row kernel wrote it a float per channel row).
        /// </summary>
        public void LaunchDeltaNetPrep(IntPtr window, IntPtr qkv, IntPtr convW, IntPtr alpha, IntPtr beta, IntPtr dt, IntPtr a,
            IntPtr convIn, IntPtr q, IntPtr k, IntPtr v, IntPtr g, IntPtr betaOut,
            int channels, int convRows, int width, int d, int kHeads, int vHeads, int rows, float eps, long qkvPitch, long alphaBetaPitch,
            IntPtr stream)
            => LaunchDeltaNetPrep(window, qkv, convW, alpha, beta, dt, a, convIn, q, k, v, g, betaOut, channels, convRows, width, d, kHeads,
                vHeads, rows, eps, qkvPitch, alphaBetaPitch, stream, TakesTiledDeltaNetPrep(convRows, width, d, rows));

        /// <summary>Whether <see cref="LaunchDeltaNetPrep(IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr,
        /// IntPtr, IntPtr, IntPtr, int, int, int, int, int, int, int, float, long, long, IntPtr)"/> takes the tiled kernel.</summary>
        internal static bool TakesTiledDeltaNetPrep(int convRows, int width, int d, int rows)
            => rows >= DeltaNetPrepTile && convRows == width - 1 && width <= 4 && d % 32 == 0 && d <= 256;

        /// <summary>The per-row kernel, or the tiled one (<paramref name="tiled"/>; tests compare the two).</summary>
        internal void LaunchDeltaNetPrep(IntPtr window, IntPtr qkv, IntPtr convW, IntPtr alpha, IntPtr beta, IntPtr dt, IntPtr a,
            IntPtr convIn, IntPtr q, IntPtr k, IntPtr v, IntPtr g, IntPtr betaOut,
            int channels, int convRows, int width, int d, int kHeads, int vHeads, int rows, float eps, long qkvPitch, long alphaBetaPitch,
            IntPtr stream, bool tiled)
        {
            void** args = stackalloc void*[]
            {
                &window, &qkv, &convW, &alpha, &beta, &dt, &a, &convIn, &q, &k, &v, &g, &betaOut,
                &channels, &convRows, &width, &d, &kHeads, &vHeads, &rows, &eps, &qkvPitch, &alphaBetaPitch,
            };
            if (tiled)
            {
                uint smem = (uint)(((DeltaNetPrepTile + width - 1) * (d + 1) + DeltaNetPrepTile * d / 32) * sizeof(float));
                CudaDriverApi.cuLaunchKernel(_deltaNetPrepTiled, (uint)(2 * kHeads + vHeads), (uint)((rows + DeltaNetPrepTile - 1) / DeltaNetPrepTile),
                    1, (uint)d, 1, 1, smem, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
                return;
            }
            CudaDriverApi.cuLaunchKernel(_deltaNetPrep, (uint)(2 * kHeads + vHeads), (uint)rows, 1, (uint)d, 1, 1, 0, stream,
                (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>GraphFusion.DFlashConv: DFlash2's grouped dynamic convolution of <paramref name="rows"/> rows of
        /// <paramref name="hidden"/> channels (x, taps [rows][<paramref name="stride"/>] and base [2][width][hidden] contiguous)
        /// into <paramref name="output"/> [rows][hidden], with the region's ops' roundings.</summary>
        public void LaunchDFlashConv(IntPtr x, IntPtr taps, IntPtr kernel, IntPtr output, int rows, int hidden, int width, int group,
            int groups, int side, long stride, IntPtr stream)
        {
            long n = (long)rows * hidden;
            void** args = stackalloc void*[] { &x, &taps, &kernel, &output, &rows, &hidden, &width, &group, &groups, &side, &stride };
            CudaDriverApi.cuLaunchKernel(_dflashConv, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>GraphFusion.SigmoidGate: output = attn * sigmoid(gate) over <paramref name="rows"/> x <paramref name="heads"/>
        /// x <paramref name="d"/> (attn and output contiguous), gate's heads <paramref name="gateHead"/> floats and its rows
        /// <paramref name="gateRow"/> floats apart.</summary>
        public void LaunchSigmoidGate(IntPtr attn, IntPtr gate, IntPtr output, long rows, int heads, int d, long gateRow, long gateHead,
            IntPtr stream, IntPtr outputQ81 = default)
        {
            long n = rows * heads * d;
            if (outputQ81 != IntPtr.Zero && n % 32 != 0) throw new ArgumentException("a q8_1 copy needs whole 32-value blocks");
            void** args = stackalloc void*[] { &attn, &gate, &output, &heads, &d, &gateRow, &gateHead, &n, &outputQ81 };
            CudaDriverApi.cuLaunchKernel(_sigmoidGate, (uint)((n + 255) / 256), 1, 1, 256, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>sum = a + b and normed = rms_norm(sum) * w over <paramref name="rows"/> contiguous rows of
        /// <paramref name="cols"/>, one pass. <paramref name="b"/> zero: the sum is a (a norm with the same reduction, so the
        /// same bits as a's add); <paramref name="sum"/> zero: not written.</summary>
        public void LaunchAddRmsNorm(IntPtr a, IntPtr b, IntPtr w, IntPtr sum, IntPtr normed, int rows, int cols, float eps, IntPtr stream)
        {
            void** args = stackalloc void*[] { &a, &b, &w, &sum, &normed, &cols, &eps };
            // Rows of up to 8,192 values hold the row in registers, every load issued up front (the same bits).
            IntPtr kernel = cols <= AddRmsNormRegisterCols && !AddRmsNormLoopForTests ? _addRmsNormReg : _addRmsNorm;
            CudaDriverApi.cuLaunchKernel(kernel, (uint)rows, 1, 1, 512, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The widest rows ts_graph_add_rms_norm_reg_f32 holds in registers (16 values a thread of 512).</summary>
        public const int AddRmsNormRegisterCols = 16 * 512;

        /// <summary>Tests: <see cref="LaunchAddRmsNorm"/> runs the loop kernel for every width (the register kernel's
        /// reference).</summary>
        internal bool AddRmsNormLoopForTests { get; set; }

        /// <summary>GraphFusion.GatedRmsNorm over <paramref name="rows"/> rows of <paramref name="d"/> (head r % heads of token
        /// r / heads); z's tokens are <paramref name="zPitch"/> floats apart.</summary>
        public void LaunchGatedRmsNorm(IntPtr y, IntPtr z, IntPtr w, IntPtr output, int rows, int d, float eps, int heads, long zPitch,
            IntPtr stream, bool sigmoidGate = false, IntPtr outputQ81 = default)
        {
            int gate = sigmoidGate ? 1 : 0;
            void** args = stackalloc void*[] { &y, &z, &w, &output, &d, &eps, &heads, &zPitch, &gate, &outputQ81 };
            CudaDriverApi.cuLaunchKernel(_gatedRmsNorm, (uint)rows, 1, 1, (uint)d, 1, 1, 0, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Sequences <see cref="LaunchDeltaNetPrepSequences"/> and <see cref="LaunchGatedRmsNormSequences"/> take in one
        /// launch (TS_GRAPH_PREP_SEQS).</summary>
        public const int PrepSequences = 16;

        /// <summary>Whether this image runs <see cref="LaunchDeltaNetPrepSequences"/> and <see cref="LaunchGatedRmsNormSequences"/>.</summary>
        public bool TakesPrepSequences => _deltaNetPrepSeqs != IntPtr.Zero && _gatedRmsNormSeqs != IntPtr.Zero;

        /// <summary>The argument of ts_graph_deltanet_prep_seqs_f32, byte for byte (struct ts_graph_prep_seqs): each sequence's
        /// conv window, qkv, alpha and beta rows, and where its conv input goes.</summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        public struct PrepSequencesArgs
        {
            public fixed long Window[PrepSequences];
            public fixed long Qkv[PrepSequences];
            public fixed long Alpha[PrepSequences];
            public fixed long Beta[PrepSequences];
            public fixed long ConvIn[PrepSequences];
        }

        /// <summary><see cref="LaunchDeltaNetPrep(IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr, IntPtr,
        /// IntPtr, IntPtr, IntPtr, int, int, int, int, int, int, int, float, long, long, IntPtr)"/>'s per-row kernel over
        /// <paramref name="sequences"/> sequences of <paramref name="rows"/> rows each in one launch (their pointers in
        /// <paramref name="args"/>; their q, k, v, g and beta rows one sequence after another in the shared outputs): each
        /// sequence's values are its own launch's.</summary>
        public void LaunchDeltaNetPrepSequences(PrepSequencesArgs args, int sequences, IntPtr convW, IntPtr dt, IntPtr a,
            IntPtr q, IntPtr k, IntPtr v, IntPtr g, IntPtr betaOut, int channels, int convRows, int width, int d, int kHeads, int vHeads,
            int rows, float eps, long qkvPitch, long alphaBetaPitch, IntPtr stream)
        {
            if (sequences < 1 || sequences > PrepSequences || d % 32 != 0 || d > 1024)
                throw new ArgumentOutOfRangeException(nameof(sequences), $"{sequences} sequences of head width {d}");
            PrepSequencesArgs* p = &args;
            void** argv = stackalloc void*[]
            {
                p, &convW, &dt, &a, &q, &k, &v, &g, &betaOut, &channels, &convRows, &width, &d, &kHeads, &vHeads, &rows, &eps,
                &qkvPitch, &alphaBetaPitch,
            };
            CudaDriverApi.cuLaunchKernel(_deltaNetPrepSeqs, (uint)(2 * kHeads + vHeads), (uint)rows, (uint)sequences, (uint)d, 1, 1, 0,
                stream, (IntPtr)argv, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Entries <see cref="LaunchCacheRowsSequences"/> takes in one launch (TS_GRAPH_CACHE_ROWS_SEQS).</summary>
        public const int CacheRowsSequences = 32;

        /// <summary>Whether this image runs <see cref="LaunchCacheRowsSequences"/>.</summary>
        public bool TakesCacheRowsSequences => _cacheRowsSeqs != IntPtr.Zero;

        /// <summary>The argument of ts_graph_cache_rows_seqs_f16, byte for byte (struct ts_graph_cache_rows_seqs): each entry's
        /// rows, cache, dynamic block (or 0), head and row strides (floats), first row and cells.</summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        public struct CacheRowsSequencesArgs
        {
            public fixed long Src[CacheRowsSequences];
            public fixed long Cache[CacheRowsSequences];
            public fixed long Dyn[CacheRowsSequences];
            public fixed long HeadStride[CacheRowsSequences];
            public fixed long RowStride[CacheRowsSequences];
            public fixed int First[CacheRowsSequences];
            public fixed int Cells[CacheRowsSequences];
        }

        /// <summary>ts_copy_head_first_to_cache_f16 for <paramref name="entries"/> entries in one launch (several sequences' K and V
        /// rows into their F16 caches, each read where it lies): every cache row is that kernel's bits.</summary>
        public void LaunchCacheRowsSequences(CacheRowsSequencesArgs args, int entries, int heads, int count, int headDim, bool circular,
            IntPtr stream)
        {
            if (entries < 1 || entries > CacheRowsSequences)
                throw new ArgumentOutOfRangeException(nameof(entries), $"{entries} cache writes");
            int wrap = circular ? 1 : 0;
            CacheRowsSequencesArgs* p = &args;
            void** argv = stackalloc void*[] { p, &heads, &count, &headDim, &wrap };
            long total = (long)heads * count * headDim;
            CudaDriverApi.cuLaunchKernel(_cacheRowsSeqs, (uint)((total + 255) / 256), (uint)entries, 1, 256, 1, 1, 0, stream, (IntPtr)argv,
                IntPtr.Zero).ThrowOnError();
        }

        /// <summary>Rows and conv taps <see cref="LaunchDeltaNetPrepSequences2"/> takes (TS_GRAPH_PREP2_ROWS, TS_GRAPH_PREP2_WIDTH).</summary>
        public const int PrepSequences2Rows = 16, PrepSequences2Width = 8;

        /// <summary>Whether this image runs <see cref="LaunchDeltaNetPrepSequences2"/>.</summary>
        public bool TakesPrepSequences2 => _deltaNetPrepSeqs2 != IntPtr.Zero;

        /// <summary>The argument of ts_graph_deltanet_prep_seqs2_f32, byte for byte (struct ts_graph_prep2_seqs): each sequence's
        /// conv window, qkv, alpha and beta rows, its conv history, and where its q, k, v, g and beta go.</summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        public struct PrepSequences2Args
        {
            public fixed long Window[PrepSequences];
            public fixed long Qkv[PrepSequences];
            public fixed long Alpha[PrepSequences];
            public fixed long Beta[PrepSequences];
            public fixed long ConvIn[PrepSequences];
            public fixed long Q[PrepSequences];
            public fixed long K[PrepSequences];
            public fixed long V[PrepSequences];
            public fixed long G[PrepSequences];
            public fixed long BetaOut[PrepSequences];
        }

        /// <summary><see cref="LaunchDeltaNetPrepSequences"/>' values (ts_graph_deltanet_prep_f32's), a block a head and sequence
        /// over all its rows: the conv history written in one coalesced pass, the outputs at each sequence's own pointers.</summary>
        public void LaunchDeltaNetPrepSequences2(PrepSequences2Args args, int sequences, IntPtr convW, IntPtr dt, IntPtr a,
            int channels, int convRows, int width, int d, int kHeads, int vHeads, int rows, float eps, long qkvPitch, long alphaBetaPitch,
            IntPtr stream)
        {
            if (sequences < 1 || sequences > PrepSequences || d % 32 != 0 || d > 256 || rows < 1 || rows > PrepSequences2Rows
                || width > PrepSequences2Width || convRows != width - 1)
                throw new ArgumentOutOfRangeException(nameof(sequences), $"{sequences} sequences of {rows} rows, head width {d}, {width} taps");
            PrepSequences2Args* p = &args;
            void** argv = stackalloc void*[]
            {
                p, &convW, &dt, &a, &channels, &convRows, &width, &d, &kHeads, &vHeads, &rows, &eps, &qkvPitch, &alphaBetaPitch,
            };
            uint smem = (uint)((long)d * (convRows + rows) * sizeof(float));
            CudaDriverApi.cuLaunchKernel(_deltaNetPrepSeqs2, (uint)(2 * kHeads + vHeads), (uint)sequences, 1, (uint)d, 1, 1, smem,
                stream, (IntPtr)argv, IntPtr.Zero).ThrowOnError();
        }

        /// <summary>The argument of ts_graph_gated_rms_norm_seqs_f32 (struct ts_graph_gated_norm_seqs): each sequence's y and z.</summary>
        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        public struct GatedNormSequencesArgs
        {
            public fixed long Y[PrepSequences];
            public fixed long Z[PrepSequences];
        }

        /// <summary><see cref="LaunchGatedRmsNorm"/> (without the q8_1 copy) over <paramref name="sequences"/> sequences of
        /// <paramref name="rowsPerSequence"/> rows each in one launch, their outputs one after another in
        /// <paramref name="output"/>: each row's values are its own launch's.</summary>
        public void LaunchGatedRmsNormSequences(GatedNormSequencesArgs args, int sequences, IntPtr w, IntPtr output, int rowsPerSequence,
            int d, float eps, int heads, long zPitch, bool sigmoidGate, IntPtr stream)
        {
            if (sequences < 1 || sequences > PrepSequences || d % 32 != 0 || d > 1024)
                throw new ArgumentOutOfRangeException(nameof(sequences), $"{sequences} sequences of width {d}");
            int gate = sigmoidGate ? 1 : 0;
            GatedNormSequencesArgs* p = &args;
            void** argv = stackalloc void*[] { p, &w, &output, &d, &eps, &heads, &zPitch, &gate, &rowsPerSequence };
            CudaDriverApi.cuLaunchKernel(_gatedRmsNormSeqs, (uint)rowsPerSequence, (uint)sequences, 1, (uint)d, 1, 1, 0, stream,
                (IntPtr)argv, IntPtr.Zero).ThrowOnError();
        }
    }
}
