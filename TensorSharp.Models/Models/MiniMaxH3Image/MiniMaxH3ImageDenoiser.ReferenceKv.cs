// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The opt-in, APPROXIMATE reuse of an edit's reference (and optionally text) keys and values across denoising steps.
//
// MiniMax-H3-Image's attention is bidirectional over the whole packed sequence [text | references | target] with no mask,
// so the reference and text rows' hidden states change every step with the target they attend: nothing of them can be
// kept exactly (unlike Qwen-Image-2.1, whose prefix never attends the target: QwenImage21Denoiser's exact prefix cache).
// Sol-H3 (arXiv 2609.35110), vLLM-Omni's reference_kv_cache.py and the ncnn port's "rough modes" all approximate it: a
// step that refreshes the cache runs the whole sequence and stores the kept rows' keys and values of every block (F16,
// as the attention reads them); the steps after it compute only the remaining rows, which attend the stored keys and
// values beside their own. A refresh interval of 0 refreshes at the first step only.
//
// Mode by step (Extract: the whole sequence plus the stores, Cached: the remaining rows only):
//   interval 0:  E C C C C C      interval 2:  E C E C E C
// An Extract step computes exactly what the default step computes (its stores are side outputs), so the first step is the
// default's bit for bit; every Cached step is an approximation. The default (no reuse) is the program it always was.
//
// A request opts in with DenoiseStepInputs.ReuseReferenceKv (CLI --reuse-reference-kv, request field reuseReferenceKv) and
// gets OptIn: the references kept, stored once. The other variants (the text kept too, a refresh interval) stay internal
// policies the tests run; docs/models/minimax-h3-image.md (Reference KV reuse) has the measurements that chose OptIn.
using System;
using System.Collections.Generic;
using System.Threading;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models.Graph;
using TensorSharp.Models.MiniMaxH3;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Runtime;

namespace TensorSharp.Models.MiniMaxH3Image
{
    /// <summary>Which rows of an edit's packed sequence the approximate key/value reuse keeps across steps.</summary>
    internal enum ReferenceKvRows
    {
        /// <summary>No reuse: every step computes every row (the default).</summary>
        None = 0,
        /// <summary>The reference images' rows (Sol-H3's and vLLM-Omni's choice); the text rows are computed every step.</summary>
        References = 1,
        /// <summary>The text and the reference rows (ncnn's "text + references"); a cached step computes the target alone.</summary>
        TextAndReferences = 2,
    }

    /// <summary>The approximate key/value reuse a request asks for: what is kept, and how often it is recomputed
    /// (<see cref="RefreshInterval"/> 0: once, at the first step; n: at every step whose index is a multiple of n).</summary>
    internal readonly record struct ReferenceKvPolicy(ReferenceKvRows Rows, int RefreshInterval)
    {
        public static ReferenceKvPolicy Off => default;

        public bool Enabled => Rows != ReferenceKvRows.None;

        /// <summary>Whether step <paramref name="index"/> recomputes the kept rows (an Extract step).</summary>
        public bool Refreshes(int index) => index == 0 || (RefreshInterval > 0 && index % RefreshInterval == 0);

        public override string ToString() =>
            !Enabled ? "off"
            : (Rows == ReferenceKvRows.References ? "references" : "text+references")
              + (RefreshInterval > 0 ? $", refreshed every {RefreshInterval} steps" : ", computed at the first step only");
    }

    /// <summary>A graph emitter with state leaves over host blocks: the reuse's stored keys and values.</summary>
    internal sealed class MiniMaxH3ImageEmitter : GraphEmitter
    {
        public MiniMaxH3ImageEmitter(IGraphExecutor executor, bool record, bool floatProducts) : base(executor, record, floatProducts) { }

        /// <summary>A state leaf over <paramref name="bytes"/> of host memory at <paramref name="data"/>: the program reads and
        /// writes the device copy the executor keeps of it.</summary>
        public int State(int format, ReadOnlySpan<long> ne, IntPtr data, long bytes) => Leaf(GraphLeafRole.State, format, ne, data, bytes);
    }

    public sealed partial class MiniMaxH3ImageDenoiser
    {
        /// <summary>Which program a step ran.</summary>
        internal enum ReuseMode
        {
            /// <summary>The whole sequence, nothing stored (the default, or a declined reuse).</summary>
            Full,
            /// <summary>The whole sequence, storing the kept rows' keys and values of every block.</summary>
            Extract,
            /// <summary>The remaining rows alone, attending the stored keys and values beside their own.</summary>
            Cached,
        }

        // A request holds one cache (the model is guidance-free); the bound protects a caller that never finishes a request.
        private const int MaxReuseCaches = 2;

        /// <summary>
        /// The reuse a request gets with <see cref="DenoiseStepInputs.ReuseReferenceKv"/>: the references kept, computed at
        /// the first step only (docs/models/minimax-h3-image.md, Reference KV reuse: the measured choice among the variants this
        /// file implements). Keeping the text too freezes rows the AdaLN modulates at the step's own timestep, at the first
        /// step's: in a three-picture edit the cat lost its face; the references are modulated at a fixed 0.999.
        /// </summary>
        internal static readonly ReferenceKvPolicy OptIn = new(ReferenceKvRows.References, 0);

        /// <summary>The reuse of a step whose request does not ask for it: none, unless a test sets a variant here.</summary>
        internal ReferenceKvPolicy ReferenceKv { get; set; } = ReferenceKvPolicy.Off;

        /// <summary>The policy of a request that asks for the reuse (<paramref name="requested"/>) or not.</summary>
        private ReferenceKvPolicy PolicyFor(bool requested) => requested ? OptIn : ReferenceKv;

        /// <summary>The program the last single-device step ran (a test seam).</summary>
        internal ReuseMode LastReuseMode { get; private set; }

        /// <summary>Pad a cached step's keys and chunk its queries as on ggml-metal on any backend (a test seam).</summary>
        internal bool PadKeysForTest { get; set; }

        /// <summary>The memory a reuse cache may take half of (a test seam; null: the device's free memory).</summary>
        internal Func<long> FreeMemory { get; set; }

        /// <summary>Bytes the live reuse caches hold on the device (a test seam).</summary>
        internal long ReuseCacheBytes
        {
            get
            {
                lock (_gate)
                {
                    long bytes = 0;
                    foreach (ReuseCache c in _reuseCaches) if (!c.Declined) bytes += c.Bytes;
                    return bytes;
                }
            }
        }

        /// <summary>The live reuse caches (a test seam).</summary>
        internal int ReuseCacheCount
        {
            get { lock (_gate) return _reuseCaches.Count; }
        }

        private readonly List<ReuseCache> _reuseCaches = new();
        private long _reuseUses;
        private bool _reuseRefusalLogged;

        /// <summary>One request's stored keys and values of the kept rows, per block [head dim, rows, heads] F16 (V divided by
        /// the attention's power-of-two scale, as the attention reads it), and what a cached step of it emits.</summary>
        private sealed class ReuseCache
        {
            public ConditioningSet Conditioning;
            public IReadOnlyList<LatentRef> References;
            public ReferenceKvPolicy Policy;
            public int Tokens;                       // the packed sequence's rows
            public int First, Count;                 // the kept rows [First, First + Count)
            public int Before;                       // computed rows ahead of the kept ones (the text, when it is computed)
            public int Rows;                         // rows a cached step computes
            public bool Declined, Filled, Logged;
            public long Bytes, Used;
            public IntPtr[] Keys, Values;            // host blocks [block] (the executor keeps their device copies)
            public float[] Cos, Sin, SinSigned;      // a cached step's rotary tables, its rows'
            public GraphSegment[] Segments;          // a cached step's modulation segments
            public ushort[] Mask;                    // ggml-metal: the padded keys' F16 mask [PaddedKeys, Chunk], or null
            public int PaddedKeys, Chunk;
        }

        /// <summary>A step's reuse: its program and the cache it stores into or reads.</summary>
        private sealed record ReuseStep(ReuseMode Mode, ReuseCache Cache);

        /// <summary>The stores the reuse keeps for <paramref name="workload"/> (0 without it): F16 keys and values of every block
        /// for the references' patch rows, and with <see cref="ReferenceKvRows.TextAndReferences"/> the text rows
        /// (<see cref="RowsOf"/>'s estimate of them: the pictures' vision blocks and the prompt).</summary>
        private long ReuseCacheBytesFor(DiffusionWorkload workload)
        {
            ReferenceKvPolicy policy = PolicyFor(workload.ReuseReferenceKv);
            if (!policy.Enabled || workload.References is not { Count: > 0 } || ReuseRefusal() != null) return 0;
            long rows = 0;
            foreach (LatentShape r in workload.References) rows += (long)(r.Height / 2) * (r.Width / 2);
            if (policy.Rows == ReferenceKvRows.TextAndReferences)
                rows = RowsOf(workload) - (long)(workload.Target.Height / 2) * (workload.Target.Width / 2);
            MiniMaxH3Config c = _w.Config;
            return 2L * c.AttentionInnerDim * 2 * _w.Blocks.Length * rows;
        }

        /// <summary>Why this denoiser cannot reuse keys and values, or null: GGML executors on one device only (the stores are
        /// state leaves over host blocks with device copies; a tensor executor, a split and a tensor-parallel group would each
        /// need their own form).</summary>
        private string ReuseRefusal()
        {
            if (_ranks != null) return "a tensor-parallel denoiser (--tp) computes every row";
            if (_stages != null) return "a denoiser split over devices (--layer-split) computes every row";
            if (!_executor.Capabilities.BindsHostPointers || _tensorAllocator != null)
                return $"--backend {Architecture.BackendNames.OptionName(Backend)} computes every row (the reuse runs on the GGML backends)";
            return null;
        }

        /// <summary>The step's reuse under <paramref name="policy"/>, or null for the default program: an Extract step where the
        /// policy refreshes (or nothing is stored yet), else a Cached one. A declined cache (memory) or a refused backend runs
        /// the default program, saying so once.</summary>
        private ReuseStep ReuseFor(ReferenceKvPolicy policy, DenoiseStepInputs inputs, MiniMaxH3PackedLayout layout)
        {
            if (!policy.Enabled || inputs.References is not { Count: > 0 }) return null;
            if (ReuseRefusal() is string refusal)
            {
                if (!_reuseRefusalLogged)
                {
                    _reuseRefusalLogged = true;
                    Console.Error.WriteLine($"[h3-image] reference KV reuse declined: {refusal}; every step computes the whole sequence.");
                }
                return null;
            }
            ReuseCache cache = ReuseCacheFor(policy, inputs.Conditioning, inputs.References, layout);
            if (cache.Declined) return null;
            ReuseMode mode = !cache.Filled || policy.Refreshes(inputs.Step.Index) ? ReuseMode.Extract : ReuseMode.Cached;
            return new ReuseStep(mode, cache);
        }

        private ReuseCache ReuseCacheFor(ReferenceKvPolicy policy, ConditioningSet conditioning, IReadOnlyList<LatentRef> references,
            MiniMaxH3PackedLayout layout)
        {
            ReuseCache cache = _reuseCaches.Find(c => ReferenceEquals(c.Conditioning, conditioning) && SameReferences(c.References, references));
            if (cache != null && (cache.Policy != policy || cache.Tokens != layout.TokenCount))
            {
                ReleaseReuseCache(cache);
                cache = null;
            }
            if (cache == null)
            {
                while (_reuseCaches.Count >= MaxReuseCaches)
                {
                    ReuseCache oldest = _reuseCaches[0];
                    foreach (ReuseCache c in _reuseCaches) if (c.Used < oldest.Used) oldest = c;
                    ReleaseReuseCache(oldest);
                }
                cache = CreateReuseCache(policy, conditioning, references, layout);
                _reuseCaches.Add(cache);
            }
            cache.Used = ++_reuseUses;
            return cache;
        }

        private static bool SameReferences(IReadOnlyList<LatentRef> a, IReadOnlyList<LatentRef> b)
        {
            if (a.Count != b.Count) return false;
            for (int i = 0; i < a.Count; i++) if (!ReferenceEquals(a[i], b[i])) return false;
            return true;
        }

        /// <summary>A cache for <paramref name="layout"/>'s kept rows, or a declined one when the stores would take more than half
        /// of the device's free memory (the step's compute buffer still has to fit beside them).</summary>
        private ReuseCache CreateReuseCache(ReferenceKvPolicy policy, ConditioningSet conditioning, IReadOnlyList<LatentRef> references,
            MiniMaxH3PackedLayout layout)
        {
            MiniMaxH3Config c = _w.Config;
            int text = 0, refRows = 0;
            foreach (MiniMaxH3SequenceSegment g in layout.Segments)
            {
                if (g.Kind == MiniMaxH3SegmentKind.Text) text += g.End - g.Start;
                else if (g.Kind == MiniMaxH3SegmentKind.ConditionVideo) refRows += g.End - g.Start;
            }
            if (layout.VideoSpan.End != layout.TokenCount || layout.VideoSpan.Start != text + refRows)
                throw new ArgumentException("the layout does not pack [text | references | target]");
            bool withText = policy.Rows == ReferenceKvRows.TextAndReferences;
            var cache = new ReuseCache
            {
                Conditioning = conditioning,
                References = references,
                Policy = policy,
                Tokens = layout.TokenCount,
                First = withText ? 0 : text,
                Count = withText ? text + refRows : refRows,
                Before = withText ? 0 : text,
            };
            cache.Rows = layout.TokenCount - cache.Count;
            long layerBytes = (long)c.AttentionHeadDim * cache.Count * c.NumAttentionHeads * 2;
            cache.Bytes = 2 * layerBytes * _w.Blocks.Length;
            long free = FreeMemory != null ? FreeMemory()
                : GgmlBasicOps.TryGetDeviceMemoryInfo(out long f, out long total) && total > 0 ? f : -1;
            if (free >= 0 && cache.Bytes > free / 2)
            {
                cache.Declined = true;
                Console.Error.WriteLine(
                    $"[h3-image] reference KV reuse declined: {cache.Count} kept rows need {cache.Bytes / (1024.0 * 1024.0):F1} MiB of F16 keys " +
                    $"and values, the device reports {free / (1024.0 * 1024.0):F1} MiB free (the stores may use half); every step of this " +
                    "request computes the whole sequence.");
                return cache;
            }
            cache.Keys = new IntPtr[_w.Blocks.Length];
            cache.Values = new IntPtr[_w.Blocks.Length];
            try
            {
                for (int i = 0; i < cache.Keys.Length; i++)
                {
                    cache.Keys[i] = QuantizedWeight.AllocateBuffer(layerBytes);
                    cache.Values[i] = QuantizedWeight.AllocateBuffer(layerBytes);
                }
            }
            catch
            {
                FreeReuseBlocks(cache);
                throw;
            }
            // Where the backend keeps device copies (ggml-metal, ggml-cuda), the stores' copies are made now, cleared on the
            // device: the first binding then uploads nothing (an upload of the untouched host blocks cost ~0.3 s a GB on the
            // A40), and a device that cannot hold them declines here instead of failing a step.
            if (Backend != BackendType.GgmlCpu)
            {
                var keys = new IntPtr[2 * cache.Keys.Length];
                var sizes = new long[keys.Length];
                for (int i = 0; i < cache.Keys.Length; i++)
                {
                    (keys[2 * i], keys[2 * i + 1]) = (cache.Keys[i], cache.Values[i]);
                    sizes[2 * i] = sizes[2 * i + 1] = layerBytes;
                }
                if (!GgmlBasicOps.ZeroDeviceCopies(keys, sizes))
                {
                    foreach (IntPtr k in keys) _executor.Invalidate(k);
                    FreeReuseBlocks(cache);
                    cache.Declined = true;
                    Console.Error.WriteLine(
                        $"[h3-image] reference KV reuse declined: the device could not hold {cache.Bytes / (1024.0 * 1024.0):F1} MiB of F16 keys " +
                        $"and values for {cache.Count} kept rows; every step of this request computes the whole sequence.");
                    return cache;
                }
            }
            PrepareCachedStep(cache, layout);
            return cache;
        }

        /// <summary>What a cached step of <paramref name="cache"/> binds beside the step's own values: its rows' rotary tables and
        /// modulation segments (the layout's, without the kept rows), and on ggml-metal the mask of keys padded to a multiple of
        /// 64 (ggml_ops_metal_flash_pad.h: what puts the attention on the Metal 4 tensor-API kernel), the queries in chunks.</summary>
        private void PrepareCachedStep(ReuseCache cache, MiniMaxH3PackedLayout layout)
        {
            int rot = _w.Config.RopeRotaryDim;
            int keptEnd = cache.First + cache.Count;
            (float[] cos, float[] sin) = Rope(layout.Positions);
            float[] signed = _rope.SinSigned;
            cache.Cos = new float[(long)rot * cache.Rows];
            cache.Sin = new float[(long)rot * cache.Rows];
            cache.SinSigned = new float[(long)rot * cache.Rows];
            // The computed rows: [0, First) then [First + Count, Tokens), in order.
            long before = (long)rot * cache.First, after = (long)rot * (cache.Tokens - keptEnd);
            foreach (float[][] t in new[] { new[] { cos, cache.Cos }, new[] { sin, cache.Sin }, new[] { signed, cache.SinSigned } })
            {
                Array.Copy(t[0], 0, t[1], 0, before);
                Array.Copy(t[0], (long)rot * keptEnd, t[1], before, after);
            }
            var segments = new List<GraphSegment>();
            foreach (GraphSegment s in Segments(layout))
            {
                // Each span lies inside the text, a reference or the target; a kept one goes, a later one moves up.
                if (s.End <= cache.First) segments.Add(s);
                else if (s.Start >= keptEnd) segments.Add(new GraphSegment(s.Start - cache.Count, s.End - cache.Count, s.Column));
                else if (s.Start < cache.First || s.End > keptEnd)
                    throw new InvalidOperationException("a modulation span crosses the kept rows' edge");
            }
            cache.Segments = segments.ToArray();
            if ((Backend == BackendType.GgmlMetal || PadKeysForTest) && cache.Tokens % MetalKeyBlock != 0)
            {
                int heads = _w.Config.NumAttentionHeads;
                cache.PaddedKeys = (cache.Tokens + MetalKeyBlock - 1) / MetalKeyBlock * MetalKeyBlock;
                cache.Chunk = MetalQueryChunk(cache.Rows, heads);
                cache.Mask = new ushort[(long)cache.PaddedKeys * cache.Chunk];
                for (int q = 0; q < cache.Chunk; q++)
                    for (int k = cache.Tokens; k < cache.PaddedKeys; k++) cache.Mask[(long)q * cache.PaddedKeys + k] = 0xFBFF;   // -65504
            }
        }

        /// <summary>ggml-metal's tensor-API attention takes keys in blocks of this many (OP_FLASH_ATTN_EXT_TENSOR_NCPSG).</summary>
        private const int MetalKeyBlock = 64;

        /// <summary>Query rows a chunk (tsg_metal_flash_query_chunk): 64, doubled until every head's chunks fit one Metal grid
        /// dimension.</summary>
        internal static int MetalQueryChunk(int rows, int heads)
        {
            int chunk = 64;
            while ((long)((rows + chunk - 1) / chunk) * heads > 65535) chunk *= 2;
            return chunk;
        }

        private void FreeReuseBlocks(ReuseCache cache)
        {
            if (cache.Keys == null) return;
            for (int i = 0; i < cache.Keys.Length; i++)
            {
                if (cache.Keys[i] != IntPtr.Zero) QuantizedWeight.FreeBuffer(cache.Keys[i]);
                if (cache.Values[i] != IntPtr.Zero) QuantizedWeight.FreeBuffer(cache.Values[i]);
            }
            cache.Keys = cache.Values = null;
        }

        private void ReleaseReuseCache(ReuseCache cache)
        {
            _reuseCaches.Remove(cache);
            if (cache.Keys == null) return;
            // The plan binds the stores' device copies by their host addresses, which a later cache may reuse.
            DropPlans();
            for (int i = 0; i < cache.Keys.Length; i++)
            {
                _executor.Invalidate(cache.Keys[i]);
                _executor.Invalidate(cache.Values[i]);
            }
            FreeReuseBlocks(cache);
        }

        private void ReleaseReuseCaches()
        {
            foreach (ReuseCache c in _reuseCaches.ToArray()) ReleaseReuseCache(c);
        }

        /// <summary>After a step ran: an Extract step's cache now holds its rows; the first time it says what the request
        /// reuses.</summary>
        private void NoteReuse(ReuseStep reuse, int stepIndex, int steps)
        {
            LastReuseMode = reuse?.Mode ?? ReuseMode.Full;
            if (reuse == null) return;
            ReuseCache cache = reuse.Cache;
            if (reuse.Mode == ReuseMode.Extract) cache.Filled = true;
            if (cache.Logged) return;
            cache.Logged = true;
            int cached = 0;
            for (int i = 0; i < steps; i++) if (!cache.Policy.Refreshes(i)) cached++;
            Console.WriteLine($"  [h3-image] reference KV reuse (approximate): {cache.Policy}; {cache.Count} of {cache.Tokens} rows kept, " +
                              $"{cache.Bytes / (1024.0 * 1024.0):F1} MiB F16; {cached} of {steps} steps compute {cache.Rows} rows" +
                              (cache.Mask != null ? $" (keys padded to {cache.PaddedKeys}, queries in chunks of {cache.Chunk})" : ""));
        }

        // ---- emission

        /// <summary>The state leaf of block <paramref name="block"/>'s stored keys or values [head dim, kept rows, heads] F16.</summary>
        private int ReuseLeaf(GraphEmitter e, ReuseCache cache, int block, bool key)
        {
            MiniMaxH3Config c = _w.Config;
            var emitter = e as MiniMaxH3ImageEmitter
                ?? throw new InvalidOperationException("a reuse step is emitted with MiniMax-H3-Image's emitter");
            long bytes = (long)c.AttentionHeadDim * cache.Count * c.NumAttentionHeads * 2;
            return emitter.State(GraphFormat.F16, stackalloc long[] { c.AttentionHeadDim, cache.Count, c.NumAttentionHeads },
                key ? cache.Keys[block] : cache.Values[block], bytes);
        }

        /// <summary>
        /// An Extract step's stores for block <paramref name="block"/>: the kept rows' keys as the attention reads them (RMS-normed
        /// with the block's k norm and rotated by their tables) and their values divided by <paramref name="vScale"/>, each
        /// permuted to [head dim, rows, heads] and narrowed to F16 into the block's state leaves. They are computed beside the
        /// step's own attention (which a backend may serve as one fused region), from the same qkv product, so the step's
        /// velocity is the default's.
        /// </summary>
        private void EmitReuseStores(GraphEmitter e, ReuseCache cache, int block, int qkv, int kNorm, int cos, int sinSigned, float vScale)
        {
            MiniMaxH3Config c = _w.Config;
            GraphProgramBuilder b = e.Builder;
            int hd = c.AttentionHeadDim, heads = c.NumAttentionHeads, inner = c.AttentionInnerDim, rot = c.RopeRotaryDim;
            long row = 3L * inner * 4;
            int Kept(int third) => b.Op(GraphOp.View, stackalloc[] { qkv },
                stackalloc long[] { 3, hd, heads, cache.Count, 1, hd * 4L, row, 0, (long)third * inner * 4 + cache.First * row });
            int k = b.Op(GraphOp.RmsNorm, stackalloc[] { Kept(1) }, default, stackalloc[] { c.NormEps });
            if (kNorm >= 0) k = b.Op(GraphOp.Mul, k, kNorm);
            int TableRows(int table) => b.Op(GraphOp.View, stackalloc[] { table },
                stackalloc long[] { 2, rot, cache.Count, 1, 1, rot * 4L, 0, 0, (long)cache.First * rot * 4 });
            k = GraphDitRegions.TableRope(b, k, TableRows(cos), TableRows(sinSigned), hd, heads, cache.Count, rot);
            Span<long> permute = stackalloc long[] { 0, 2, 1, 3 };
            // The copy narrows to F16 as it permutes to [hd, rows, heads] (the attention's cast of the same floats).
            e.Effect(b.Op(GraphOp.Cpy, b.Op(GraphOp.Permute, stackalloc[] { k }, permute), ReuseLeaf(e, cache, block, key: true)));
            int values = Kept(2);
            if (vScale != 1f) values = b.Op(GraphOp.Scale, stackalloc[] { b.Op(GraphOp.Cont, values) }, default, stackalloc[] { 1f / vScale });
            e.Effect(b.Op(GraphOp.Cpy, b.Op(GraphOp.Permute, stackalloc[] { values }, permute), ReuseLeaf(e, cache, block, key: false)));
        }

        /// <summary>
        /// A cached step's attention for block <paramref name="block"/>: the computed rows' q and k RMS-normed and rotated
        /// (<see cref="GraphDitRegions.TableRopeQkNorm"/>), their keys and values narrowed as the default step narrows them,
        /// and the keys of the whole sequence in its order (the computed rows ahead of the kept ones, the stored ones, the rest)
        /// for ggml's flash attention at F32 accumulation; V divided by <paramref name="vScale"/> before and the result
        /// multiplied by it after, as the default step's attention does. On ggml-metal the keys are padded to a multiple of 64
        /// and masked and the queries go in chunks sharing the mask (the default step's h3_attend does the same there).
        /// Returns the merged heads [inner, rows].
        /// </summary>
        private int EmitCachedAttention(GraphEmitter e, ReuseCache cache, int block, int qkv, int qNorm, int kNorm, int cos, int sinSigned,
            int mask, float scale, float vScale)
        {
            MiniMaxH3Config c = _w.Config;
            GraphProgramBuilder b = e.Builder;
            int hd = c.AttentionHeadDim, heads = c.NumAttentionHeads, inner = c.AttentionInnerDim, rot = c.RopeRotaryDim;
            int rows = cache.Rows;
            long qkvRow = 3L * inner * 4;
            int Third(int i) => b.Op(GraphOp.View, stackalloc[] { qkv },
                stackalloc long[] { 3, hd, heads, rows, 1, hd * 4L, qkvRow, 0, (long)i * inner * 4 });
            var (qr, kr) = GraphDitRegions.TableRopeQkNorm(b, Third(0), Third(1), qNorm, kNorm, cos, sinSigned, hd, heads, rows, rot, c.NormEps);
            Span<long> permute = stackalloc long[] { 0, 2, 1, 3 };
            int pad = cache.Mask != null ? cache.PaddedKeys - cache.Tokens : 0;
            // Computed rows [start, start + count) as [hd, count (+ padding), heads] F16: the rotated keys (kr, contiguous
            // [hd, heads, rows]) or the values (the qkv product's third, its rows qkvRow apart) divided by the V scale.
            int Slice(bool value, int start, int count, int padding)
            {
                long rowBytes = value ? qkvRow : (long)hd * heads * 4;
                long offset = (value ? 2L * inner * 4 : 0) + start * rowBytes;
                int p = b.Op(GraphOp.View, stackalloc[] { value ? qkv : kr },
                    stackalloc long[] { 3, hd, heads, count, 1, hd * 4L, rowBytes, 0, offset });
                // Zero rows after the last (h3_attend_padded pads the [hd, heads, rows] view the same way); a pad or a copy
                // makes the values contiguous for their scale.
                if (padding > 0) p = b.Op(GraphOp.Pad, stackalloc[] { p }, stackalloc long[] { 0, 0, padding, 0 });
                if (value && vScale != 1f)
                    p = b.Op(GraphOp.Scale, stackalloc[] { padding > 0 ? p : b.Op(GraphOp.Cont, p) }, default, stackalloc[] { 1f / vScale });
                int permuted = b.Op(GraphOp.Permute, stackalloc[] { p }, stackalloc long[] { 0, 2, 1, 3 });
                return b.Op(GraphOp.Cast, stackalloc[] { permuted }, stackalloc long[] { GraphFormat.F16 });
            }
            // The whole sequence's keys or values in its order: the computed rows ahead of the kept ones (the text when it is
            // computed), the stored rows, the rest (and the padding).
            int Joined(bool value)
            {
                int joined = ReuseLeaf(e, cache, block, key: !value);
                if (cache.Before > 0)
                    joined = b.Op(GraphOp.Concat, stackalloc[] { Slice(value, 0, cache.Before, 0), joined }, stackalloc long[] { 1 });
                return b.Op(GraphOp.Concat, stackalloc[] { joined, Slice(value, cache.Before, rows - cache.Before, pad) }, stackalloc long[] { 1 });
            }
            int kAll = Joined(value: false), vAll = Joined(value: true);
            int merged;
            if (mask >= 0)
            {
                // Queries [hd, rows, heads] padded to whole chunks, chunk c of head h as head c + chunks * h (ggml's broadcast
                // sends it to K/V head h), one [padded keys, chunk] mask for all (tsg_metal_flash_attn_chunked).
                int chunk = cache.Chunk;
                long chunks = (rows + chunk - 1L) / chunk;
                int q = b.Op(GraphOp.Pad, stackalloc[] { b.Op(GraphOp.Permute, stackalloc[] { qr }, permute) },
                    stackalloc long[] { 0, chunks * chunk - rows, 0, 0 });
                q = b.Op(GraphOp.Reshape, stackalloc[] { q }, stackalloc long[] { hd, chunk, chunks * heads });
                int fa = b.Op(GraphOp.FlashAttnExt, stackalloc[] { q, kAll, vAll, mask }, stackalloc long[] { GraphDitRegions.PrecisionF32 },
                    stackalloc[] { scale, 0f, 0f });
                // [hd, chunks * heads, chunk] = [hd, chunks, heads, chunk]: token c * chunk + j at (c, j).
                int tokens = b.Op(GraphOp.Cont, b.Op(GraphOp.Permute, stackalloc[] {
                    b.Op(GraphOp.Reshape, stackalloc[] { fa }, stackalloc long[] { hd, chunks, heads, chunk }) }, stackalloc long[] { 0, 3, 1, 2 }));
                merged = b.Op(GraphOp.View, stackalloc[] { tokens },
                    stackalloc long[] { 2, (long)hd * heads, rows, 1, 1, (long)hd * heads * 4, 0, 0, 0 });
            }
            else
            {
                int q = b.Op(GraphOp.Cont, b.Op(GraphOp.Permute, stackalloc[] { qr }, permute));
                int fa = b.Op(GraphOp.FlashAttnExt, stackalloc[] { q, kAll, vAll }, stackalloc long[] { GraphDitRegions.PrecisionF32 },
                    stackalloc[] { scale, 0f, 0f });
                merged = b.Op(GraphOp.Reshape, stackalloc[] { fa }, stackalloc long[] { (long)hd * heads, rows });
            }
            return vScale == 1f ? merged : b.Op(GraphOp.Scale, stackalloc[] { merged }, default, stackalloc[] { vScale });
        }
    }
}
