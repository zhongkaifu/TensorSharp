// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

using TensorSharp.Graph;

namespace TensorSharp.Models.Graph
{
    /// <summary>
    /// A non-decoder network (a vision tower, an audio encoder, a depthformer, a codec decoder) run as one graph program per
    /// call on the executor plugin of its weights' allocator (GGML metal/cuda/cpu/vulkan, the managed CPU, MLX, direct CUDA).
    /// <para>
    /// <see cref="Run(Action{NetworkBuilder})"/> takes an emission callback that writes the call with a
    /// <see cref="NetworkBuilder"/> (weights by name, per-run inputs, layer helpers, outputs). The callback runs every call
    /// (it is cheap: no native work) and must emit the same program for the same input shape: a program is compiled once per
    /// distinct signature (ops, parameters, extents, bound weights and states - in practice the input shape) and replayed with
    /// the new inputs while it stays in the cache (<see cref="MaxCachedPlans"/>, least recently used out). An executor
    /// whose plans do not replay (MLX) compiles every call, which there costs a walk over the program.
    /// </para>
    /// <para>
    /// Nothing falls back silently: a program the executor cannot run throws <see cref="NotSupportedException"/> naming the op
    /// at compile, a failed run throws <see cref="InvalidOperationException"/> with the executor's error. Runs are serialized
    /// per instance.
    /// </para>
    /// </summary>
    public sealed class NetworkGraph : IDisposable
    {
        private readonly object _sync = new();
        private readonly Dictionary<(ulong, ulong), IGraphPlan> _plans = new();
        private readonly LinkedList<(ulong, ulong)> _lru = new();
        private bool _disposed;
        private static bool s_hostOutputsNoted;

        /// <param name="weights">The network's weights; their allocator picks the executor.</param>
        /// <param name="name">A name for messages (the network's role: "lfm3 vision tower").</param>
        public NetworkGraph(NetworkWeights weights, string name = null) : this(weights, null, name) { }

        /// <param name="weights">The network's weights.</param>
        /// <param name="executor">The executor to run on in place of the one registered for the weights' allocator (null: that
        /// one): a stage's own device executor, or a reference executor in a test.</param>
        /// <param name="name">A name for messages.</param>
        public NetworkGraph(NetworkWeights weights, IGraphExecutor executor, string name)
        {
            Weights = weights ?? throw new ArgumentNullException(nameof(weights));
            Name = name ?? "network";
            Executor = executor ?? GraphExecutors.For(weights.Allocator)
                ?? throw new NotSupportedException($"{Name}: no graph executor is registered for {weights.Allocator.GetType().Name} " +
                    "(its backend assembly registers one when it loads)");
            AttentionHalfKv = Executor is TensorSharp.GGML.GgmlGraphExecutor;
        }

        public NetworkWeights Weights { get; }

        public string Name { get; }

        /// <summary>The executor plugin of the weights' allocator.</summary>
        public IGraphExecutor Executor { get; }

        /// <summary>Compiled programs kept for replay (distinct input shapes; a replayable GGML program keeps its own compute
        /// memory). 0 compiles every call.</summary>
        public int MaxCachedPlans
        {
            get => _maxCachedPlans;
            set
            {
                if (value < 0) throw new ArgumentOutOfRangeException(nameof(value));
                lock (_sync)
                {
                    _maxCachedPlans = value;
                    Trim();
                }
            }
        }

        private int _maxCachedPlans = 4;

        /// <summary>Let the backend reorder independent work for concurrency (ggml-metal's graph optimizer) in cached
        /// programs.</summary>
        public bool Reorder { get; set; }

        /// <summary>
        /// <see cref="NetworkBuilder.Attention"/> rounds keys and values to F16 before the attention kernel (llama.cpp's mtmd
        /// encoders do). Default: on GGML's executors, whose flash attention over F16 K/V took 46 ms where F32 took 98 (six
        /// 16/8-head layers over 4096 rows, ggml-metal, M5 Pro); off elsewhere (the tensor executors attend F32 rows and cast
        /// to F32 only).
        /// </summary>
        public bool AttentionHalfKv { get; set; }

        /// <summary>
        /// <see cref="NetworkBuilder.LayerNorm"/> emits its ops as a <see cref="GraphFusion.RowNorm"/> region, which the tensor
        /// executors serve with their backend's layer-norm kernel (the weight and bias in the same pass) where they otherwise
        /// run a mean, a subtraction, an RMS norm, a multiply and an add. GGML runs the ops either way. Default off; set it before
        /// the first run (it is part of the programs' signatures).
        /// </summary>
        public bool RowNormRegions { get; set; }

        /// <summary>The accumulation precision <see cref="NetworkBuilder.Attention"/> asks of its flash attention
        /// (<see cref="GraphAttentionPrecision"/>; GGML reads it, the tensor executors compute their own way). Default
        /// <see cref="GraphAttentionPrecision.F32Accumulation"/>.</summary>
        public long AttentionPrecision { get; set; } = GraphAttentionPrecision.F32Accumulation;

        /// <summary>
        /// <see cref="NetworkBuilder.Attention"/> as two products around a masked softmax (q k^T, softmax, then the values), all
        /// in F32, where it is otherwise one flash-attention op: llama.cpp's mtmd graphs with flash attention off (its LFM3
        /// speech projector), for a network whose attention is a few rows over a few dozen keys. Default off.
        /// </summary>
        public bool AttentionByProducts { get; set; }

        /// <summary>The source precision of <see cref="AttentionByProducts"/>' two products (<see cref="GraphProductPrecision"/>;
        /// 0: the backend's own). <see cref="GraphProductPrecision.F32Operands"/> keeps their operands F32 with F32 sums
        /// (ggml_cuda: TensorSharp's exact F32 product, where ggml-cuda's own multiplies at TF32). Default 0.</summary>
        public long AttentionProductOperands { get; set; }

        /// <summary>
        /// The network's block-format products keep their activations in F32 (<see cref="GraphProgram.FloatProducts"/>): on an
        /// executor whose products would round them (direct CUDA's int8 and F16 kernels, the managed executor's integer dot) the
        /// weight's values are multiplied in F32. Default off; a network held to an F32 oracle sets it before its first run.
        /// </summary>
        public bool FloatProducts
        {
            get => _floatProducts;
            set
            {
                lock (_sync)
                {
                    if (_floatProducts == value) return;
                    _floatProducts = value;
                    foreach (IGraphPlan plan in _plans.Values) plan.Dispose();
                    _plans.Clear();
                    _lru.Clear();
                }
            }
        }

        private bool _floatProducts;

        /// <summary>
        /// The network's products have thousands of rows (a vision tower's whole image; <see cref="GraphProgram.WideTokenProducts"/>):
        /// an executor may take the wide-GEMM routes it keeps for that. Set it before the first run (it is part of the programs'
        /// signatures), and only on an executor whose routes the family measured: on ggml_cuda it also selects the
        /// diffusion transformers' product and attention routes.
        /// </summary>
        public bool WideTokenProducts { get; set; }

        /// <summary>Programs compiled (cache misses).</summary>
        public int Builds { get; private set; }

        /// <summary>Runs that replayed a cached program.</summary>
        public int Replays { get; private set; }

        /// <summary>Runs.</summary>
        public int Runs { get; private set; }

        /// <summary>Nodes of the last run's program.</summary>
        public int LastNodeCount { get; private set; }

        public int CachedPlans
        {
            get { lock (_sync) return _plans.Count; }
        }

        /// <summary>
        /// Emit the call with <paramref name="emit"/> and run it; returns the outputs' F32 values in the order
        /// <see cref="NetworkBuilder.Output"/> declared them. The arrays of a cached program are rewritten by its next run: copy
        /// what must outlive the next call of this network (or <see cref="Carry"/> it over calls that may come in between).
        /// </summary>
        public float[][] Run(Action<NetworkBuilder> emit) => RunCore(emit, keepTensors: false, out _);

        /// <summary>
        /// As <see cref="Run(Action{NetworkBuilder})"/>, the outputs as tensors on the weights' allocator (the caller owns them):
        /// where the executor keeps outputs on its device (the tensor executors), as they lie; elsewhere (GGML, whose outputs are
        /// read back into host arrays) a copy of the host values, which another program then reads as an input.
        /// </summary>
        public Tensor[] RunToTensors(Action<NetworkBuilder> emit)
        {
            float[][] host = RunCore(emit, keepTensors: true, out Tensor[] kept);
            if (kept != null) return kept;
            if (!s_hostOutputsNoted)
            {
                s_hostOutputsNoted = true;
                Console.WriteLine($"  {Name}: {Executor.GetType().Name} returns graph outputs through host arrays; device tensors of them are copies.");
            }
            var tensors = new Tensor[host.Length];
            for (int i = 0; i < host.Length; i++)
            {
                tensors[i] = new Tensor(Weights.Allocator, DType.Float32, host[i].LongLength);
                tensors[i].SetElementsAsFloat(host[i]);
            }
            return tensors;
        }

        private float[][] RunCore(Action<NetworkBuilder> emit, bool keepTensors, out Tensor[] kept)
        {
            ArgumentNullException.ThrowIfNull(emit);
            lock (_sync)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                bool holdsPrograms = _plans.Count > 0, noMemory = false;
                kept = null;
                string error = null;
                try
                {
                    if (TryRun(emit, keepTensors, out float[][] outputs, out kept, out error)) return outputs;
                    noMemory = holdsPrograms && DeviceMemoryFailure.Is(error);
                }
                catch (Exception ex) when (holdsPrograms && DeviceMemoryFailure.Is(ex))
                {
                    noMemory = true;
                }
                // The compute memory this network's own programs keep for other input shapes is the first to go.
                if (noMemory)
                {
                    ClearCache();
                    if (TryRun(emit, keepTensors, out float[][] outputs, out kept, out error)) return outputs;
                }
                throw new InvalidOperationException($"{Name}: the graph run failed on {Executor.GetType().Name}: {error}");
            }
        }

        /// <summary>Tests: a run's failure in the executor's words, or null (the run goes to the executor).</summary>
        internal Func<string> RunFailureForTests { get; set; }

        /// <summary>Values of this network's last run that their caller still reads after others may have called it: the program's
        /// own array, or the copy a run made before it rewrote that array.</summary>
        internal sealed class CarriedOutput
        {
            internal float[] Values;
        }

        private readonly List<CarriedOutput> _carried = new();

        /// <summary>Times a run copied carried values aside: only where it was about to rewrite them.</summary>
        internal int CarriedCopies { get; private set; }

        /// <summary>Keep <paramref name="output"/>'s values over the calls that may come until <see cref="Take"/>.</summary>
        internal CarriedOutput Carry(float[] output)
        {
            ArgumentNullException.ThrowIfNull(output);
            var carried = new CarriedOutput { Values = output };
            lock (_sync) _carried.Add(carried);
            return carried;
        }

        /// <summary>The values <see cref="Carry"/> kept, for the caller's next call.</summary>
        internal float[] Take(CarriedOutput carried)
        {
            lock (_sync) _carried.Remove(carried);
            return carried.Values;
        }

        /// <summary>One run; false with the executor's error where it failed. A program whose run failed is not kept: a graph the
        /// backend had no memory for is half built, and would be built into again.</summary>
        private bool TryRun(Action<NetworkBuilder> emit, bool keepTensors, out float[][] outputs, out Tensor[] kept, out string error)
        {
            outputs = null;
            kept = null;
            error = null;
            bool cache = Executor.Capabilities.Replays && MaxCachedPlans > 0;
            NetworkBuilder step = null;
            IGraphPlan plan = null;
            bool owned = false, ran = false;
            (ulong, ulong) signature = default;
            try
            {
                if (cache && _plans.Count > 0)
                {
                    // A signature pass: nothing recorded but the hash and this call's inputs.
                    step = new NetworkBuilder(this, record: false);
                    emit(step);
                    if (_plans.TryGetValue(step.Signature, out plan))
                    {
                        _lru.Remove(step.Signature);
                        _lru.AddFirst(step.Signature);
                        Replays++;
                    }
                    else
                    {
                        step.Dispose();
                        step = null;
                    }
                }
                if (plan == null)
                {
                    step = new NetworkBuilder(this, record: true);
                    emit(step);
                    if (step.OutputCount == 0) throw new InvalidOperationException($"{Name}: the emitted program declares no output");
                    GraphProgram program = step.ToProgram(replayable: cache, reorder: cache && Reorder);
                    plan = Executor.Compile(program);
                    Builds++;
                    if (cache)
                    {
                        _plans[step.Signature] = plan;
                        _lru.AddFirst(step.Signature);
                        Trim();
                    }
                    else
                    {
                        owned = true;
                    }
                }
                signature = step.Signature;
                LastNodeCount = step.NodeCount;
                var keep = keepTensors ? plan as IGraphTensorOutputs : null;
                if (plan is IGraphTensorOutputs tensors) tensors.KeepTensors = keep != null;
                // A tower's weights are placed by its first run: media preparation makes their room before the first of them goes.
                MediaRoomRequest.Encoding?.Places(step.UnplacedWeightBytes());
                foreach (CarriedOutput carried in _carried)
                {
                    if (plan.Outputs == null || Array.IndexOf(plan.Outputs, carried.Values) < 0) continue;
                    carried.Values = (float[])carried.Values.Clone();
                    CarriedCopies++;
                }
                error = RunFailureForTests?.Invoke();
                if (error != null || !step.Run(plan))
                {
                    error ??= plan.LastError;
                    return false;
                }
                ran = true;
                Runs++;
                if (keep != null)
                {
                    kept = new Tensor[plan.Outputs.Length];
                    for (int i = 0; i < kept.Length; i++) kept[i] = keep.TakeOutput(i);
                }
                outputs = plan.Outputs;
                return true;
            }
            finally
            {
                step?.Dispose();
                if (owned) plan?.Dispose();
                else if (plan != null && !ran && _plans.Remove(signature))
                {
                    _lru.Remove(signature);
                    plan.Dispose();
                }
            }
        }

        /// <summary>The least recently run programs past <see cref="MaxCachedPlans"/> out.</summary>
        private void Trim()
        {
            while (_lru.Count > _maxCachedPlans)
            {
                var evict = _lru.Last.Value;
                _lru.RemoveLast();
                if (_plans.Remove(evict, out IGraphPlan old)) old.Dispose();
            }
        }

        /// <summary>Drop every cached program (and the compute memory GGML programs keep).</summary>
        public void ClearCache()
        {
            lock (_sync)
            {
                foreach (IGraphPlan plan in _plans.Values) plan.Dispose();
                _plans.Clear();
                _lru.Clear();
            }
        }

        /// <summary>Disposes the cached programs; the weights stay the caller's.</summary>
        public void Dispose()
        {
            lock (_sync)
            {
                if (_disposed) return;
                _disposed = true;
                foreach (IGraphPlan plan in _plans.Values) plan.Dispose();
                _plans.Clear();
                _lru.Clear();
            }
        }
    }
}
