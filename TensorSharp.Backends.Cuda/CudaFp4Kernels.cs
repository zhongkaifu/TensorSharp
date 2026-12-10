// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using TensorSharp.Cuda.Interop;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// NVFP4 products of the direct-CUDA backend's quantized matmul on GPUs whose image carries the block-scaled FP4
    /// tensor cores (tensorsharp_fp4_kernels: an sm_120a / sm_121a build). A resident NVFP4 matrix is kept as two planes,
    /// codes [rows][k/2] then UE4M3 scales [rows][k/16] (<see cref="Repack"/>): up to 16 rows run the q8 matvec, more the
    /// FP4 GEMMs (split over K for few rows, TMA-fed for prompt rows).
    /// </summary>
    internal sealed unsafe partial class CudaFp4Kernels : CudaPrefillModule
    {
        public const string PtxFileName = "tensorsharp_fp4_kernels.ptx";
        public const string CapsKernelName = "ts_fp4_caps";

        /// <summary>TS_FP4_VERSION in tensorsharp_fp4_kernels.cu. Bump both for changes to the required
        /// interface. The grouped kernels are probed by name.</summary>
        public const int CurrentVersion = 10;

        /// <summary>K values one GEMM stage takes: a planar matrix's row width must be a multiple of it.</summary>
        public const int StageK = 256;

        /// <summary>Weight rows one GEMM tile takes.</summary>
        public const int TileRows = 128;

        /// <summary>Activation rows the q8 matvec takes (a decode step's and every verify window's: each row's sums a one-row
        /// call's, so a window's rows are the decode rows bit for bit); more run on the FP4 GEMMs, whose activations are
        /// quantized to NVFP4 (9-16 row windows of Qwen3.8-27B had taken them, their rows rounding far from the decode rows').</summary>
        public const int GemvMaxRows = 16;

        /// <summary>Rows the q8 matvec takes in a step of several sequences: their rows past it run on the FP4 GEMMs, as
        /// before the matvec took 16. Several sequences' windows past 16 rows round apart from their decode rows on the GEMMs
        /// anyway, and the matvec at 9-16 rows cost four Qwen3.8-27B DFlash2 conversations at once 15% of their decode
        /// (23.6 against 27.7 tok/s each on an RTX PRO 4000): one sequence's window of 9-16 rows keeps it.</summary>
        public const int MultiSequenceGemvRows = 8;

        /// <summary>Fewest activation rows the TMA-fed GEMM takes.</summary>
        public const int TmaMinRows = 65;
        public const int TmaWideMinRows = 768;
        public const int TmaOperandBytes = 2 * 128;

        /// <summary>Widest activation row the NVFP4 quantizer stages in shared memory.</summary>
        public const int MaxQuantRowFloats = 20 * 1024;

        private const int Block = 256;
        private const int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;

        private readonly IntPtr _gemm32SwiGlu, _gemm64SwiGlu;
        private readonly IntPtr _expertTma128, _expertTma256;
        private readonly IntPtr _expertGemm32, _expertGemm64;
        private readonly IntPtr _expertGemvIndexed;
        private readonly IntPtr _repack, _quantQ81, _quantNvfp4, _quantSwiGlu, _addRmsNorm, _gemm32, _gemm64, _gemm128, _tma256, _tma128, _tma256SwiGlu,
            _tma128SwiGlu, _getRows, _gemmW4A8, _quantQ81F16, _gemmW4A8Tma;
        private readonly IntPtr[] _gemv = new IntPtr[GemvMaxRows + 1];
        private readonly int[] _gemvRows = new int[GemvMaxRows + 1];
        private readonly int _smem32, _smem64, _smem128, _smemTma256, _smemTma128, _smemW4A8Tma;

        private CudaFp4Kernels(CudaModule module) : base(module, CapsKernelName, CurrentVersion)
        {
            if (!IsCurrent) return;
            // The largest probe is the matvec's rows-per-warp table, one entry for 0 .. GemvMaxRows.
            int* host = stackalloc int[GemvMaxRows + 1];
            RunProbe(module.GetFunction("ts_fp4_mma_caps"), host, 1);
            HasTensorCores = host[0] == 1;
            if (!HasTensorCores) return;
            CudaDriverApi.cuCtxGetDevice(out int device).ThrowOnError();
            CudaDriverApi.cuDeviceGetAttribute(out int sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, device).ThrowOnError();
            MultiprocessorCount = sms;
            _repack = module.GetFunction("ts_fp4_repack_nvfp4");
            _quantQ81 = module.GetFunction("ts_fp4_quantize_q81_f32");
            _quantNvfp4 = module.GetFunction("ts_fp4_quantize_nvfp4_f32");
            _quantSwiGlu = module.GetFunction("ts_fp4_quantize_swiglu_nvfp4_f32");
            _addRmsNorm = module.GetFunction("ts_fp4_add_rmsnorm_nvfp4_f32");
            _gemm32 = module.GetFunction("ts_fp4_gemm_w4a4_32");
            _gemm64 = module.GetFunction("ts_fp4_gemm_w4a4_64");
            _gemm128 = module.GetFunction("ts_fp4_gemm_w4a4_128");
            _tma256 = module.GetFunction("ts_fp4_gemm_w4a4_tma256");
            _tma128 = module.GetFunction("ts_fp4_gemm_w4a4_tma128");
            try { _expertTma128 = module.GetFunction("ts_fp4_experts_w4a4_tma128"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _expertTma128 = IntPtr.Zero; }
            try { _expertTma256 = module.GetFunction("ts_fp4_experts_w4a4_tma256"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _expertTma256 = IntPtr.Zero; }
            try { _expertGemm32 = module.GetFunction("ts_fp4_experts_w4a4_32"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _expertGemm32 = IntPtr.Zero; }
            try { _expertGemm64 = module.GetFunction("ts_fp4_experts_w4a4_64"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _expertGemm64 = IntPtr.Zero; }
            try { _expertGemvIndexed = module.GetFunction("ts_fp4_experts_gemv_indexed"); }
            catch (CudaException ex) when (ex.ErrorCode == 500) { _expertGemvIndexed = IntPtr.Zero; }
            _tma256SwiGlu = module.GetFunction("ts_fp4_gemm_w4a4_tma256_swiglu");
            _tma128SwiGlu = module.GetFunction("ts_fp4_gemm_w4a4_tma128_swiglu");
            _gemm32SwiGlu = module.GetFunction("ts_fp4_gemm_w4a4_32_swiglu");
            _gemm64SwiGlu = module.GetFunction("ts_fp4_gemm_w4a4_64_swiglu");
            _getRows = module.GetFunction("ts_fp4_get_rows_f32");
            _gemmW4A8 = module.GetFunction("ts_fp4_gemm_w4a8");
            _quantQ81F16 = module.GetFunction("ts_fp4_quantize_q81_f16");
            _gemmW4A8Tma = module.GetFunction("ts_fp4_gemm_w4a8_tma");
            for (int n = 1; n <= GemvMaxRows; n++)
                _gemv[n] = module.GetFunction($"ts_fp4_gemv_nvfp4_{n}");
            RunProbe(module.GetFunction("ts_fp4_gemv_rows_per_warp"), host, GemvMaxRows + 1);
            for (int n = 1; n <= GemvMaxRows; n++)
                _gemvRows[n] = host[n];
            RunProbe(module.GetFunction("ts_fp4_gemm_smem_bytes"), host, 3);
            (_smem32, _smem64, _smem128) = (host[0], host[1], host[2]);
            RunProbe(module.GetFunction("ts_fp4_gemm_tma_smem_bytes"), host, 2);
            (_smemTma256, _smemTma128) = (host[0], host[1]);
            RunProbe(module.GetFunction("ts_fp4_gemm_w4a8_tma_smem_bytes"), host, 1);
            _smemW4A8Tma = host[0];
            CudaDriverApi.cuFuncSetAttribute(_quantNvfp4, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, MaxQuantRowFloats * 4).ThrowOnError();
            CudaDriverApi.cuFuncSetAttribute(_quantSwiGlu, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, MaxQuantRowFloats * 4).ThrowOnError();
            CudaDriverApi.cuFuncSetAttribute(_addRmsNorm, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, MaxQuantRowFloats * 4).ThrowOnError();
            foreach (var (fn, smem) in new[] { (_gemm32, _smem32), (_gemm64, _smem64), (_gemm128, _smem128), (_tma256, _smemTma256), (_tma128, _smemTma128),
                         (_tma256SwiGlu, _smemTma256), (_tma128SwiGlu, _smemTma128), (_gemm32SwiGlu, _smem32), (_gemm64SwiGlu, _smem64),
                         (_gemmW4A8Tma, _smemW4A8Tma) })
                CudaDriverApi.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem).ThrowOnError();
            if (HasGroupedTma)
            {
                CudaDriverApi.cuFuncSetAttribute(_expertTma128, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _smemTma128).ThrowOnError();
                CudaDriverApi.cuFuncSetAttribute(_expertTma256, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _smemTma256).ThrowOnError();
            }
            if (HasGroupedShortGemm)
            {
                CudaDriverApi.cuFuncSetAttribute(_expertGemm32, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _smem32).ThrowOnError();
                CudaDriverApi.cuFuncSetAttribute(_expertGemm64, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, _smem64).ThrowOnError();
            }
            InitializeDevicePrefill(module);
        }

        /// <summary>Whether the loaded image carries the FP4 tensor-core bodies (an sm_120a / sm_121a image).</summary>
        public bool HasTensorCores { get; }
        public bool HasGroupedTma => _expertTma128 != IntPtr.Zero && _expertTma256 != IntPtr.Zero;
        public bool HasGroupedShortGemm => _expertGemm32 != IntPtr.Zero && _expertGemm64 != IntPtr.Zero;
        public bool HasIndexedExpertGemv => _expertGemvIndexed != IntPtr.Zero;

        public int MultiprocessorCount { get; }

        /// <summary>The module for the current context, or false with the reason it cannot run the products.</summary>
        public static bool TryCreate(out CudaFp4Kernels kernels, out string reason)
        {
            if (!TryCreate(PtxFileName, m => new CudaFp4Kernels(m), out kernels, out reason))
                return false;
            if (kernels.HasTensorCores)
                return true;
            reason = "the loaded tensorsharp_fp4_kernels image has no FP4 tensor-core code for this GPU (an sm_120a / sm_121a build carries it)";
            kernels.Dispose();
            kernels = null;
            return false;
        }

        /// <summary>Whether an NVFP4 matrix of <paramref name="k"/>-wide rows is kept as planes (and runs here).</summary>
        public static bool TakesWidth(long k) => k > 0 && k % StageK == 0 && k <= MaxQuantRowFloats;

        private static void RunProbe(IntPtr fn, int* host, int count)
        {
            CudaDriverApi.cuMemAlloc(out IntPtr probe, new UIntPtr((ulong)count * 4)).ThrowOnError();
            try
            {
                // A probe writes only the entries it defines (ts_fp4_gemv_rows_per_warp leaves entry 0), and the copy back reads
                // them all: start from zeros, in the launch's stream, so that copy reads no uninitialized device memory.
                CudaDriverApi.cuMemsetD8Async(probe, 0, new UIntPtr((ulong)count * 4), IntPtr.Zero).ThrowOnError();
                IntPtr p = probe;
                void** args = stackalloc void*[] { &p };
                CudaDriverApi.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, IntPtr.Zero, (IntPtr)args, IntPtr.Zero).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoH((IntPtr)host, probe, new UIntPtr((ulong)count * 4)).ThrowOnError();
            }
            finally
            {
                CudaDriverApi.cuMemFree(probe);
            }
        }

        private static void Launch(IntPtr fn, uint gx, uint gy, uint gz, int block, int smem, IntPtr stream, void** args)
            => CudaDriverApi.cuLaunchKernel(fn, gx, gy, gz, (uint)block, 1, 1, (uint)smem, stream, (IntPtr)args, IntPtr.Zero).ThrowOnError();

        private static uint CeilDiv(long n, long d) => (uint)Math.Max(1, (n + d - 1) / d);

        /// <summary>The scale plane of a planar matrix of <paramref name="rows"/> x <paramref name="k"/>.</summary>
        public static IntPtr ScalePlane(IntPtr planes, long rows, long k) => planes + (nint)(rows * k / 2);

        /// <summary>ggml block_nvfp4 rows [rows][k / 64 x 36 bytes] at <paramref name="blocks"/> to the planes at
        /// <paramref name="planes"/> (codes, then scales; the same bytes).</summary>
        public void Repack(IntPtr blocks, IntPtr planes, int rows, int k, IntPtr stream)
        {
            IntPtr a0 = blocks, a2 = planes, a3 = ScalePlane(planes, rows, k);
            long a1 = (long)(k / 64) * 36;
            int a4 = rows, a5 = k, a6 = 0, a7 = 1, a8 = 0;
            void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8 };
            Launch(_repack, CeilDiv((long)rows * (k / 64), Block), 1, 1, Block, 0, stream, args);
        }

        /// <summary>Scratch bytes of the matvec's q8 activations (int8 values, then one F32 scale per 32).</summary>
        public static long GemvScratchBytes(int rows, int k) => (long)rows * k + (long)rows * (k / 32) * 4;

        /// <summary>y[rows, outDim] = x[rows, k] W^T for 1..<see cref="GemvMaxRows"/> rows: x quantized to q8 (a scale per 32
        /// values) in <paramref name="scratch"/>, then the planar matvec. Each row computes alike whatever the row count.</summary>
        public void Gemv(IntPtr planes, int outDim, int k, IntPtr x, int rows, IntPtr scratch, IntPtr y, IntPtr stream)
        {
            IntPtr xq = scratch, xd = scratch + (nint)((long)rows * k);
            {
                IntPtr a0 = x, a1 = xq, a2 = xd; int a3 = k, a4 = rows;
                void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4 };
                Launch(_quantQ81, CeilDiv((long)rows * (k / 32) * 32, Block), 1, 1, Block, 0, stream, args);
            }
            {
                IntPtr a0 = planes, a1 = ScalePlane(planes, outDim, k), a4 = xq, a5 = xd, a7 = y;
                int a2 = outDim, a3 = k; float a6 = 1.0f;
                void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7 };
                Launch(_gemv[rows], CeilDiv(outDim, 4 * _gemvRows[rows]), 1, 1, 128, 0, stream, args);
            }
        }

        /// <summary>Run the ordinary Q8 activation quantizer and the same GEMV per route. The expert and activation row
        /// for each route are chosen on the device. All possible per-expert counts must take GEMV in the ordinary path.</summary>
        public void IndexedExpertGemv(IntPtr planes, IntPtr ids, IntPtr x, IntPtr scratch, IntPtr y, int outDim, int k,
            int experts, int rows, int routes, int xRowsPerToken, IntPtr stream)
        {
            int inputRows = rows * xRowsPerToken;
            IntPtr xq = scratch, xd = scratch + (nint)((long)inputRows * k);
            void** quantize = stackalloc void*[] { &x, &xq, &xd, &k, &inputRows };
            Launch(_quantQ81, CeilDiv((long)inputRows * (k / 32) * 32, Block), 1, 1, Block, 0, stream, quantize);
            void** product = stackalloc void*[] { &planes, &ids, &xq, &xd, &y, &outDim, &k, &experts, &routes, &xRowsPerToken };
            Launch(_expertGemvIndexed, CeilDiv(outDim, 4), (uint)(rows * routes), 1, 128, 0, stream, product);
        }

        /// <summary>Rows of the int8 W4A8 GEMM's tiles (<see cref="GemmW4A8"/> where TMA cannot take the matrix), activation and
        /// weight rows alike.</summary>
        public const int W4A8TileRows = 64;

        /// <summary>Token and weight rows of the TMA-fed W4A8 GEMM's tiles.</summary>
        public const int W4A8TmaTileRows = 128;

        /// <summary>Scratch bytes of <see cref="GemmW4A8"/>'s q8_1 activations: F16 integers (or int8 where TMA cannot take the
        /// matrix), then one F32 scale per 32 values.</summary>
        public static long W4A8ScratchBytes(int rows, int k) => (long)rows * k * 2 + (long)rows * (k / 32) * 4;

        /// <summary>Fewest activation rows the TMA-fed W4A8 GEMM takes: below it the int8 GEMM's 64-row tiles are as fast or
        /// faster (RTX PRO 4500, 5120 -> 17408: 0.146 against 0.162 ms at 17 rows, 0.155 against 0.164 at 32; 0.185 against
        /// 0.167 at 64, 0.297 against 0.172 at 100).</summary>
        public const int W4A8TmaMinRows = 49;

        /// <summary>Whether the TMA-fed W4A8 GEMM takes the product: at least <see cref="W4A8TmaMinRows"/> rows, the scale
        /// plane's rows 16-byte multiples (k a multiple of 256), whole 16-row groups of weights, and 16-byte aligned planes and
        /// scratch.</summary>
        public static bool TakesW4A8Tma(int rows, int outDim, int k, IntPtr planes, IntPtr scratch)
            => rows >= W4A8TmaMinRows && k % 256 == 0 && outDim % 16 == 0
               && ((planes | ScalePlane(planes, outDim, k) | scratch) & 15) == 0;

        /// <summary>
        /// y[rows, outDim] = x[rows, k] W^T for a planar NVFP4 matrix with 8-bit activations, for any number of rows: x quantized
        /// to q8_1 into <paramref name="scratch"/> (<see cref="W4A8ScratchBytes"/> of <paramref name="rows"/>), then multiplied
        /// with the matvec's quantities: each 16-value block's sum of activation integers times E2M1 values, scaled by its UE4M3
        /// scale, then by the 32-value activation scale; only the order of the F32 sums differs.
        /// <list type="bullet">
        /// <item>Where TMA takes the matrix (<see cref="TakesW4A8Tma"/>): the integers as F16 and each weight as q * UE4M3 in F16
        /// (both exact), on the F16 tensor cores, TMA-fed and warp-specialized, 128 x 128 a CTA.</item>
        /// <item>Otherwise: on the int8 tensor cores (E2M1 as int8 at twice its value, its halved UE4M3 scale), 64 x 64 a
        /// CTA.</item>
        /// </list>
        /// k a multiple of <see cref="StageK"/> (<see cref="TakesWidth"/>).
        /// </summary>
        public void GemmW4A8(IntPtr planes, int outDim, int k, IntPtr x, int rows, IntPtr scratch, IntPtr y, IntPtr stream)
        {
            bool tma = TakesW4A8Tma(rows, outDim, k, planes, scratch);
            long valueBytes = (long)rows * k * (tma ? 2 : 1);
            IntPtr xq = scratch, xd = scratch + (nint)valueBytes;
            {
                IntPtr a0 = x, a1 = xq, a2 = xd; int a3 = k, a4 = rows;
                void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4 };
                Launch(tma ? _quantQ81F16 : _quantQ81, CeilDiv((long)rows * (k / 32) * 32, Block), 1, 1, Block, 0, stream, args);
            }
            if (tma)
            {
                // CUtensorMap is 128 bytes and 64-byte aligned: the F16 activations in 64-value (128-byte) boxes with the
                // 128-byte swizzle, their F32 scales in 16-byte boxes (one tile's four), the weight codes in 64-byte boxes
                // with the 64-byte swizzle and their scales in 16-byte boxes (two tiles' sixteen), as the W4A4 GEMM reads them.
                byte* raw = stackalloc byte[4 * 128 + 64];
                byte* maps = (byte*)(((nint)raw + 63) & ~(nint)63);
                EncodeTma(maps, xq, (long)k * 2, rows, 128, W4A8TmaTileRows, 3);
                EncodeTma(maps + 128, xd, (long)(k / 32) * 4, rows, 16, W4A8TmaTileRows, 0);
                EncodeTma(maps + 256, planes, k / 2, outDim, 64, W4A8TmaTileRows, 2);
                EncodeTma(maps + 384, ScalePlane(planes, outDim, k), k / 16, outDim, 16, W4A8TmaTileRows, 0);
                IntPtr a5 = y;
                int a1 = outDim, a2 = k, a3 = rows; float a4 = 1.0f;
                void** args = stackalloc void*[] { maps, &a1, &a2, &a3, &a4, &a5 };
                Launch(_gemmW4A8Tma, CeilDiv(rows, W4A8TmaTileRows), CeilDiv(outDim, W4A8TmaTileRows), 1, 384, _smemW4A8Tma, stream, args);
                return;
            }
            {
                IntPtr a0 = planes, a1 = ScalePlane(planes, outDim, k), a4 = xq, a5 = xd, a8 = y;
                int a2 = outDim, a3 = k, a6 = rows; float a7 = 1.0f;
                void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8 };
                Launch(_gemmW4A8, CeilDiv(outDim, W4A8TileRows), CeilDiv(rows, W4A8TileRows), 1, 128, 0, stream, args);
            }
        }

        /// <summary>Activation code bytes, scale bytes and row-scale bytes of <paramref name="rows"/> NVFP4 rows.</summary>
        public static (long Codes, long Scales, long RowScales) ActivationBytes(long rows, long k)
            => (rows * k / 2, rows * k / 16, rows * 4);

        /// <summary>F32 rows [rows][k] to NVFP4 planes (codes [rows][k/2], scales [rows][k/16]) and per-row scales.</summary>
        public void Quantize(IntPtr x, IntPtr codes, IntPtr scales, IntPtr rowScale, int k, int rows, IntPtr stream)
        {
            IntPtr a0 = x, a1 = codes, a2 = scales, a3 = rowScale; int a4 = k;
            void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4 };
            Launch(_quantNvfp4, (uint)rows, 1, 1, 512, k * 4, stream, args);
        }

        /// <summary>NVFP4 planes of silu(gate) * up for fused gate|up rows [rows][2k] (gate first): the planes
        /// <see cref="Quantize"/> makes of that activation, which is never stored as F32.</summary>
        public void QuantizeSwiGlu(IntPtr gateUp, IntPtr codes, IntPtr scales, IntPtr rowScale, int k, int rows, IntPtr stream)
        {
            IntPtr a0 = gateUp, a1 = codes, a2 = scales, a3 = rowScale; int a4 = k;
            void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4 };
            Launch(_quantSwiGlu, (uint)rows, 1, 1, 512, k * 4, stream, args);
        }

        /// <summary>
        /// The residual add and weighted RMSNorm of <paramref name="rows"/> rows of <paramref name="k"/> (<see cref="TakesWidth"/>)
        /// with the next product's NVFP4 quantization: v = a + b (<paramref name="b"/> zero: v = a), n = v * rsqrt(mean(v^2)
        /// + eps) * w; v to <paramref name="sum"/>, n to <paramref name="normed"/>, and n's planes (<see cref="Quantize"/>'s
        /// of n) to <paramref name="codes"/>, <paramref name="scales"/> and <paramref name="rowScale"/>, each where it is not
        /// zero. v and n are the graph kernels' add-and-norm values to the bit.
        /// </summary>
        public void AddRmsNormQuantize(IntPtr a, IntPtr b, IntPtr w, float eps, IntPtr sum, IntPtr normed, IntPtr codes, IntPtr scales,
            IntPtr rowScale, int k, int rows, IntPtr stream)
        {
            IntPtr a0 = a, a1 = b, a2 = w, a4 = sum, a5 = normed, a6 = codes, a7 = scales, a8 = rowScale;
            float a3 = eps; int a9 = k;
            void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9 };
            Launch(_addRmsNorm, (uint)rows, 1, 1, 512, k * 4, stream, args);
        }

        /// <summary>Whether <paramref name="m"/> rows of a product run on the TMA-fed GEMM (16-byte aligned planes).</summary>
        public static bool TakesTma(int m, int outDim, int k, IntPtr planes, IntPtr xCodes, IntPtr xScales)
            => m >= TmaMinRows && k % 128 == 0 && outDim % 16 == 0
               && ((planes | ScalePlane(planes, outDim, k) | xCodes | xScales) & 15) == 0;

        /// <summary>
        /// Split-K factor of a cp.async GEMM (1 for the 128-column tiles): K is split as far as the CTAs still fit one wave
        /// (a second, partly filled wave costs more than the extra splits save), at most <paramref name="maxSplits"/>.
        /// </summary>
        public int Splits(int outDim, int k, int m, int maxSplits)
        {
            int bn = TileColumns(m);
            if (bn == 128) return 1;
            int tilesX = (outDim + TileRows - 1) / TileRows, tilesY = (m + bn - 1) / bn;
            int stages = k / StageK, splits = 1;
            while (tilesX * tilesY * splits * 2 <= MultiprocessorCount && splits * 2 <= stages / 2 && splits * 2 <= maxSplits)
                splits *= 2;
            return splits;
        }

        /// <summary>Output tiles of a cp.async GEMM (the split-K counters it needs).</summary>
        public static int Tiles(int outDim, int m)
        {
            int bn = TileColumns(m);
            return ((outDim + TileRows - 1) / TileRows) * ((m + bn - 1) / bn);
        }

        private static int TileColumns(int m) => m <= 32 ? 32 : m <= 64 ? 64 : 128;

        /// <summary>
        /// y[m, outDim] = alpha * rowScale * (x W^T) on the cp.async GEMM. With <paramref name="splits"/> &gt; 1,
        /// <paramref name="partial"/> holds splits * m * outDim floats and <paramref name="counters"/> one zeroed int per
        /// output tile (the last CTA of a tile resets its counter).
        /// </summary>
        public void Gemm(IntPtr planes, int outDim, int k, IntPtr xCodes, IntPtr xScales, IntPtr rowScale, int m, float alpha,
            IntPtr y, IntPtr partial, IntPtr counters, int splits, IntPtr stream)
        {
            int bn = TileColumns(m);
            int tilesX = (outDim + TileRows - 1) / TileRows, tilesY = (m + bn - 1) / bn;
            IntPtr a0 = planes, a1 = ScalePlane(planes, outDim, k), a4 = xCodes, a5 = xScales, a6 = rowScale, a9 = y, a10 = partial, a11 = counters;
            int a2 = outDim, a3 = k, a7 = m; float a8 = alpha;
            void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10, &a11 };
            var (fn, smem) = bn == 32 ? (_gemm32, _smem32) : bn == 64 ? (_gemm64, _smem64) : (_gemm128, _smem128);
            // The 128-column kernel walks activation tiles fastest (weight tiles shared in L2).
            if (bn == 128)
                Launch(fn, (uint)tilesY, (uint)tilesX, 1, 256, smem, stream, args);
            else
                Launch(fn, (uint)tilesX, (uint)tilesY, (uint)splits, 256, smem, stream, args);
        }

        /// <summary>Whether <see cref="GemmSwiGlu"/> takes <paramref name="m"/> rows of a fused gate|up matrix of
        /// <paramref name="outDim"/> rows: the cp.async GEMM's 32- and 64-column tiles (up to 64 rows, below the TMA GEMM) and ff
        /// a multiple of 64.</summary>
        public static bool TakesSwiGlu(int m, int outDim) => m >= 1 && m <= 64 && outDim % 128 == 0;

        /// <summary>
        /// y[m, ff] = silu(gate) * up for a fused gate|up matrix of <paramref name="outDim"/> = 2 ff rows (the gate rows first) on
        /// the cp.async GEMM (<see cref="TakesSwiGlu"/>), each CTA over 64 gate rows and their 64 up rows: every gate and up value
        /// is the one <see cref="Gemm"/> stores for its row with the same <paramref name="splits"/> (pass
        /// <see cref="Splits"/>' choice for the [m, 2 ff] product), so y is what a SwiGLU over that product computes, its bytes
        /// never written and read again. <paramref name="partial"/> and <paramref name="counters"/> as <see cref="Gemm"/>'s for
        /// that product.
        /// </summary>
        public void GemmSwiGlu(IntPtr planes, int outDim, int k, IntPtr xCodes, IntPtr xScales, IntPtr rowScale, int m, float alpha,
            IntPtr y, IntPtr partial, IntPtr counters, int splits, IntPtr stream)
        {
            if (!TakesSwiGlu(m, outDim))
                throw new ArgumentOutOfRangeException(nameof(m), $"{m} rows of a {outDim}-row gate|up matrix");
            int bn = TileColumns(m);
            int tilesX = outDim / 2 / 64, tilesY = (m + bn - 1) / bn;
            IntPtr a0 = planes, a1 = ScalePlane(planes, outDim, k), a4 = xCodes, a5 = xScales, a6 = rowScale, a9 = y, a10 = partial, a11 = counters;
            int a2 = outDim, a3 = k, a7 = m; float a8 = alpha;
            void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10, &a11 };
            var (fn, smem) = bn == 32 ? (_gemm32SwiGlu, _smem32) : (_gemm64SwiGlu, _smem64);
            Launch(fn, (uint)tilesX, (uint)tilesY, (uint)splits, 256, smem, stream, args);
        }

        /// <summary>y[m, outDim] = alpha * rowScale * (x W^T) on the TMA-fed GEMM (<see cref="TakesTma"/>): the products and
        /// summation order of <see cref="Gemm"/> unsplit. Token tiles of 256 rows from 768 rows, else 128.</summary>
        public void GemmTma(IntPtr planes, int outDim, int k, IntPtr xCodes, IntPtr xScales, IntPtr rowScale, int m, float alpha,
            IntPtr y, IntPtr stream)
            => LaunchTma(planes, outDim, k, xCodes, xScales, rowScale, m, alpha, y, swiGlu: false, stream);

        /// <summary>Whether <see cref="GemmTmaSwiGlu"/> takes <paramref name="m"/> rows of a fused gate|up matrix of
        /// <paramref name="outDim"/> rows (ff gate rows, then ff up rows): <see cref="TakesTma"/>, and ff a multiple of 64.</summary>
        public static bool TakesTmaSwiGlu(int m, int outDim, int k, IntPtr planes, IntPtr xCodes, IntPtr xScales)
            => outDim % 128 == 0 && TakesTma(m, outDim, k, planes, xCodes, xScales);

        /// <summary>
        /// y[m, ff] = silu(gate) * up for a fused gate|up matrix of <paramref name="outDim"/> = 2 ff rows (the gate rows first)
        /// on the TMA-fed GEMM (<see cref="TakesTmaSwiGlu"/>): gate and up are the values <see cref="GemmTma"/> stores for
        /// those rows, so the activation is the one a SwiGLU over its [m, 2 ff] result computes, without that result's
        /// bytes written and read again.
        /// </summary>
        public void GemmTmaSwiGlu(IntPtr planes, int outDim, int k, IntPtr xCodes, IntPtr xScales, IntPtr rowScale, int m, float alpha,
            IntPtr y, IntPtr stream)
            => LaunchTma(planes, outDim, k, xCodes, xScales, rowScale, m, alpha, y, swiGlu: true, stream);

        private void LaunchTma(IntPtr planes, int outDim, int k, IntPtr xCodes, IntPtr xScales, IntPtr rowScale, int m, float alpha,
            IntPtr y, bool swiGlu, IntPtr stream)
        {
            int bm = m >= TmaWideMinRows ? 256 : 128;
            // A CTA's weight rows: 128, or 64 gate rows and their 64 up rows (two boxes each).
            uint weightBox = swiGlu ? 64u : 128u;
            // CUtensorMap is 128 bytes and 64-byte aligned: xCodes, xScales, wCodes, wScales (codes in 64-byte boxes with
            // the 64-byte swizzle, scales in 16-byte boxes).
            byte* raw = stackalloc byte[4 * 128 + 64];
            byte* maps = (byte*)(((nint)raw + 63) & ~(nint)63);
            EncodeTma(maps, xCodes, k / 2, m, 64, (uint)bm, 2);
            EncodeTma(maps + 128, xScales, k / 16, m, 16, (uint)bm, 0);
            EncodeTma(maps + 256, planes, k / 2, outDim, 64, weightBox, 2);
            EncodeTma(maps + 384, ScalePlane(planes, outDim, k), k / 16, outDim, 16, weightBox, 0);
            IntPtr a3 = rowScale, a6 = y;
            int a1 = outDim, a2 = k, a4 = m; float a5 = alpha;
            void** args = stackalloc void*[] { maps, &a1, &a2, &a3, &a4, &a5, &a6 };
            IntPtr fn = bm == 256 ? (swiGlu ? _tma256SwiGlu : _tma256) : (swiGlu ? _tma128SwiGlu : _tma128);
            uint weightTiles = swiGlu ? (uint)(outDim / 128) : (uint)((outDim + 127) / 128);
            Launch(fn, (uint)((m + bm - 1) / bm), weightTiles, 1, bm == 256 ? 384 : 288, bm == 256 ? _smemTma256 : _smemTma128, stream, args);
        }

        /// <summary>Two TMA descriptors per selected expert, consumed by both grouped tile widths.</summary>
        public static byte[] EncodeExpertWeights(ReadOnlySpan<IntPtr> weights, int outDim, int k)
        {
            var result = new byte[weights.Length * TmaOperandBytes];
            byte* raw = stackalloc byte[TmaOperandBytes + 64];
            byte* maps = (byte*)(((nint)raw + 63) & ~(nint)63);
            for (int expert = 0; expert < weights.Length; expert++)
            {
                EncodeTma(maps, weights[expert], k / 2, outDim, 64, 128, 2);
                EncodeTma(maps + 128, ScalePlane(weights[expert], outDim, k), k / 16, outDim, 16, 128, 0);
                new ReadOnlySpan<byte>(maps, TmaOperandBytes).CopyTo(result.AsSpan(expert * TmaOperandBytes));
            }
            return result;
        }

        /// <summary>Run the TMA GEMM over tiles of resident experts with shared activation planes. Each tile
        /// names a weight-descriptor pair and the first and exclusive end token of its run.</summary>
        public void GroupedGemmTma(IntPtr weights, IntPtr tiles, int tileCount, int tileRows, int outDim, int k, IntPtr xCodes,
            IntPtr xScales, IntPtr rowScale, int rows, IntPtr y, IntPtr stream)
        {
            if (tileCount == 0) return;
            byte* raw = stackalloc byte[TmaOperandBytes + 64];
            byte* maps = (byte*)(((nint)raw + 63) & ~(nint)63);
            EncodeTma(maps, xCodes, k / 2, rows, 64, (uint)tileRows, 2);
            EncodeTma(maps + 128, xScales, k / 16, rows, 16, (uint)tileRows, 0);
            void** args = stackalloc void*[] { maps, &weights, &tiles, &outDim, &k, &rowScale, &y };
            bool wide = tileRows == 256;
            Launch(wide ? _expertTma256 : _expertTma128, (uint)tileCount, CeilDiv(outDim, TileRows), 1,
                wide ? 384 : 288, wide ? _smemTma256 : _smemTma128, stream, args);
        }

        /// <summary>Run one activation tile per expert. Each expert uses the same split as its individual GEMM.</summary>
        internal void GroupedShortGemm(IntPtr descriptors, int experts, int tileColumns, int outDim, int k, IntPtr xCodes,
            IntPtr xScales, IntPtr rowScale, IntPtr y, IntPtr partial, IntPtr counters, int splits, IntPtr stream)
        {
            void** args = stackalloc void*[] { &descriptors, &outDim, &k, &xCodes, &xScales, &rowScale, &y, &partial, &counters };
            bool wide = tileColumns == 64;
            Launch(wide ? _expertGemm64 : _expertGemm32, CeilDiv(outDim, TileRows), (uint)experts, (uint)splits,
                Block, wide ? _smem64 : _smem32, stream, args);
        }

        private static void EncodeTma(byte* map, IntPtr address, long columns, long rows, uint boxColumns, uint boxRows, int swizzle)
        {
            ulong* dims = stackalloc ulong[2] { (ulong)columns, (ulong)rows };
            ulong* strides = stackalloc ulong[1] { (ulong)columns };
            uint* box = stackalloc uint[2] { boxColumns, boxRows };
            uint* elementStrides = stackalloc uint[2] { 1, 1 };
            CudaDriverApi.cuTensorMapEncodeTiled(map, 0, 2, address, dims, strides, box, elementStrides, 0, swizzle, 0, 0).ThrowOnError();
        }

        /// <summary>Rows <paramref name="indices"/> (int32, or F32 when <paramref name="floatIndices"/>) of a planar matrix of
        /// <paramref name="rows"/> x <paramref name="k"/> as F32 rows.</summary>
        public void GetRows(IntPtr planes, int rows, int k, IntPtr indices, bool floatIndices, int count, IntPtr output, IntPtr stream)
        {
            IntPtr a0 = planes, a3 = indices, a5 = output;
            int a1 = rows, a2 = k, a4 = floatIndices ? 1 : 0;
            void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5 };
            Launch(_getRows, (uint)count, 1, 1, Block, 0, stream, args);
        }
    }
}
