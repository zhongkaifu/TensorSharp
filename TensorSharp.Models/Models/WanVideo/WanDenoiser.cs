// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Wan's denoiser on the diffusion runtime: one prediction is one GraphProgram (the patch and text embeddings, the time MLP, the
// blocks and the modulated head), emitted through GraphEmitter and run by the backend's executor - the GGML graph executor on
// ggml_cuda, ggml_metal, ggml_vulkan and ggml_cpu, the tensor executors on cuda and cpu. On GGML the program is the graph of
// the retired native forward (TSGgml_WanDitForward) node for node; on the tensor executors it is the retired direct DiT's
// (WanDirectDiT) op order, its norms, modulation, gated residuals and attention served as regions on the direct kernels. A
// step runs the conditional prediction and, under classifier-free guidance, the unconditional one on the same plan (a cached
// guidance delta can stand in for it), and an A14B checkpoint pair switches from its high-noise to its low-noise expert at
// the request's boundary, the first expert's device memory going first.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Graph;
using TensorSharp.Models.Graph;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Runtime;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>What one step of Wan's denoiser reads beside the sampler's state (the family's layout).</summary>
    internal sealed class WanStepLayout
    {
        /// <summary>The denoiser's input tokens [InTok, Seq]: the sampler's state, with the conditioning frame or channels of an
        /// image-to-video clip in place.</summary>
        public required float[] Input { get; init; }
        public required int Seq { get; init; }
        public required WanRope Rope { get; init; }
        public required float Timestep { get; init; }

        /// <summary>Tokens [0, Seq0) are modulated at <see cref="Timestep0"/> (TI2V image-to-video: the clean first frame at t = 0);
        /// 0 for one timestep.</summary>
        public int Seq0 { get; init; }
        public float Timestep0 { get; init; }

        /// <summary>The checkpoint that predicts: 0 the high-noise expert (or the only one), 1 the low-noise expert.</summary>
        public int Expert { get; init; }

        /// <summary>Classifier-free guidance runs this clip (at <see cref="Guidance"/> this step).</summary>
        public bool Guided { get; init; }
        public float Guidance { get; init; }

        /// <summary>The unconditional prediction runs this step; otherwise the cached delta <see cref="Delta"/> stands in.</summary>
        public bool Unconditional { get; init; } = true;

        /// <summary>The guidance delta v_cond - v_uncond the cache keeps (written where the unconditional pass runs), or null.</summary>
        public float[] Delta { get; init; }

        /// <summary>Hears each prediction of the step as it starts ("cond pass", "uncond pass"): the host's progress line.</summary>
        public Action<string> OnPass { get; init; }
    }

    /// <summary>
    /// The Wan DiT as an <see cref="IDenoiser"/>: one checkpoint, or the A14B pair (the high-noise expert above the request's
    /// boundary, the low-noise one below). Making it parses the GGUFs' shapes and reads their small tensors; the first step of a
    /// geometry compiles its program, which every later prediction of that geometry (both guidance passes, every step) replays
    /// with new inputs.
    /// </summary>
    public sealed class WanDenoiser : IDenoiser
    {
        private readonly WanTransformer[] _experts;
        private readonly object _gate = new();
        private int _active = -1;
        private bool _disposed;

        /// <param name="experts">The checkpoint's GGUF, or the A14B high-noise expert's then the low-noise one's (mapped by the
        /// model; not owned).</param>
        /// <param name="allocator">The model's device on the tensor executors (<see cref="BackendType.Cuda"/>,
        /// <see cref="BackendType.Cpu"/>); unused on GGML.</param>
        internal WanDenoiser(IReadOnlyList<GgufFile> experts, BackendType backend, IAllocator allocator)
        {
            ArgumentNullException.ThrowIfNull(experts);
            if (experts.Count is < 1 or > 2) throw new ArgumentException("Wan denoises with one checkpoint or the A14B expert pair.", nameof(experts));
            _experts = new WanTransformer[experts.Count];
            try
            {
                for (int i = 0; i < experts.Count; i++)
                    _experts[i] = new WanTransformer(experts[i], backend, allocator, i == 0 && experts.Count == 2 ? "high-noise" : i == 1 ? "low-noise" : null);
            }
            catch
            {
                foreach (WanTransformer t in _experts) t?.Dispose();
                throw;
            }
            Backend = backend;
        }

        public BackendType Backend { get; }

        /// <summary>The first (or only) checkpoint's shapes.</summary>
        internal WanDenoiserWeights Weights => _experts[0].Weights;

        internal int ExpertCount => _experts.Length;

        /// <summary>Programs compiled so far (the rest of the predictions replayed one).</summary>
        internal int Compiles { get { int n = 0; foreach (WanTransformer t in _experts) n += t.Compiles; return n; } }

        /// <summary>The last step's seconds in the conditional and unconditional predictions (0 when it ran none).</summary>
        internal (double Cond, double Uncond) LastPassSeconds { get; private set; }

        /// <summary>Predictions run in the denoising so far, and their seconds.</summary>
        internal (int Passes, double Seconds) PassTotals { get; private set; }

        public DenoiserCaps Caps { get; } = new();

        /// <summary>One expert's weights at a time are on the device (the first goes before the second loads).</summary>
        public long WeightBytes
        {
            get
            {
                long most = 0;
                foreach (WanTransformer t in _experts) most = Math.Max(most, t.Weights.Bytes);
                return most + (AdapterBytes?.Invoke() ?? 0);
            }
        }

        /// <summary>The device bytes of the LoRA factors the steps bind, for residency.</summary>
        internal Func<long> AdapterBytes { get; set; }

        /// <summary>A lower bound of a step's activations: about eight [seq, dim] F32 planes live at once (the residual stream, a
        /// modulated copy, q, k and v, the attention and a projection), and the feed-forward's chunk.</summary>
        public long WorkingBytes(DiffusionWorkload workload)
        {
            WanDenoiserWeights w = _experts[0].Weights;
            long seq = (long)workload.Target.Frames * (workload.Target.Height / 2) * (workload.Target.Width / 2);
            return 8L * seq * w.Dim * sizeof(float) + Math.Min(seq * w.Ff * sizeof(float), WanTransformer.FfnChunkBytes);
        }

        /// <summary>The denoiser's device memory goes after every denoising phase, as the retired pipeline released the DiT before
        /// the decode and at the end of every request.</summary>
        public bool ReleaseAfterPhase => true;

        public StepOutput Step(DenoiseStepInputs inputs, AdapterSet adapters, CancellationToken cancellationToken)
        {
            ArgumentNullException.ThrowIfNull(inputs);
            var l = inputs.Layout.FamilyLayout as WanStepLayout
                ?? throw new ArgumentException("the layout was not made by Wan's family", nameof(inputs));
            WanLoraSet lora = LoraOf(adapters);
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if ((uint)l.Expert >= (uint)_experts.Length) throw new ArgumentException($"Wan's denoiser has no expert {l.Expert}.", nameof(inputs));
                if (_active >= 0 && _active != l.Expert)
                {
                    // The one switch of an A14B clip: the first expert's weights and plans go before the second's load.
                    _experts[_active].ReleaseDevice();
                    Console.WriteLine($"  [wan] switching to the {(l.Expert == 1 ? "low" : "high")}-noise expert at t={l.Timestep:F1}");
                }
                _active = l.Expert;
                WanTransformer expert = _experts[l.Expert];
                WanLoraSet.Bound bound = lora?.For(l.Expert, expert.Weights, expert.F16Factors);
                cancellationToken.ThrowIfCancellationRequested();
                l.OnPass?.Invoke("cond pass");
                var clock = Stopwatch.StartNew();
                float[] v = expert.Predict(l.Input, inputs.Conditioning.Hidden, l.Timestep, l.Rope, l.Seq, l.Seq0, l.Timestep0, bound);
                double cond = clock.Elapsed.TotalSeconds, uncond = 0;
                int passes = 1;
                if (l.Guided)
                {
                    float g = l.Guidance;
                    float[] delta = l.Delta;
                    if (l.Unconditional)
                    {
                        var negative = inputs.Conditioning.FamilyState as float[]
                            ?? throw new ArgumentException("a guided Wan step reads the negative prompt's conditioning", nameof(inputs));
                        cancellationToken.ThrowIfCancellationRequested();
                        l.OnPass?.Invoke("uncond pass");
                        clock.Restart();
                        float[] vNeg = expert.Predict(l.Input, negative, l.Timestep, l.Rope, l.Seq, l.Seq0, l.Timestep0, bound);
                        uncond = clock.Elapsed.TotalSeconds;
                        passes++;
                        // v = v_cond + (cfg - 1) d with d = v_cond - v_uncond, kept for the steps the cache serves.
                        if (delta != null)
                            for (long j = 0; j < v.LongLength; j++) delta[j] = v[j] - vNeg[j];
                        for (long j = 0; j < v.LongLength; j++) v[j] = vNeg[j] + g * (v[j] - vNeg[j]);
                    }
                    else
                    {
                        if (delta == null) throw new ArgumentException("a step without its unconditional pass reads the cached delta", nameof(inputs));
                        for (long j = 0; j < v.LongLength; j++) v[j] = v[j] + (g - 1f) * delta[j];
                    }
                }
                LastPassSeconds = (cond, uncond);
                PassTotals = (PassTotals.Passes + passes, PassTotals.Seconds + cond + uncond);
                return new StepOutput(v);
            }
        }

        /// <summary>The loaded LoRA set a request's adapters carry (each adapter's payload is the one set the model loaded), or
        /// null for none.</summary>
        private static WanLoraSet LoraOf(AdapterSet adapters)
        {
            if (adapters is null or { IsEmpty: true }) return null;
            var set = adapters.Adapters[0].Payload as WanLoraSet
                ?? throw new ArgumentException($"LoRA {adapters.Adapters[0].Name} was not loaded by Wan's LoRA loader.", nameof(adapters));
            foreach (DiffusionAdapter a in adapters.Adapters)
                if (!ReferenceEquals(a.Payload, set))
                    throw new ArgumentException("A clip's LoRA adapters are one loaded set: the adapters carry different sets.", nameof(adapters));
            return set;
        }

        public void FinishRequest()
        {
            lock (_gate)
            {
                _active = -1;
                PassTotals = default;
            }
        }

        public void ReleaseWorkspace()
        {
            lock (_gate)
                foreach (WanTransformer t in _experts) t.ReleaseWorkspace();
        }

        public void ReleaseDevice()
        {
            lock (_gate)
            {
                if (_disposed) return;
                foreach (WanTransformer t in _experts) t.ReleaseDevice();
            }
        }

        /// <summary>Drop the device copies and plans that bind <paramref name="lora"/>'s factors (the model calls it before it
        /// disposes a set it replaces).</summary>
        internal void ReleaseLora(WanLoraSet lora)
        {
            lock (_gate)
            {
                if (_disposed) return;
                foreach (WanTransformer t in _experts) t.ReleaseLora(lora);
            }
        }

        public void Dispose()
        {
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                foreach (WanTransformer t in _experts) t.Dispose();
            }
        }
    }

    /// <summary>One Wan DiT checkpoint's predictions on its backend's executor (<see cref="WanDenoiser"/> holds one or two).</summary>
    internal sealed partial class WanTransformer : IDisposable
    {
        /// <summary>The feed-forward's token chunk budget: the [ff, rows] intermediate of one chunk stays under it (the retired
        /// graph's default).</summary>
        internal const long FfnChunkBytes = 256L << 20;

        private readonly WanDenoiserWeights _w;
        private readonly IGraphExecutor _executor;
        private readonly bool _ownsExecutor;
        private readonly IAllocator _tensorAllocator;   // the tensor executors bind vectors as tensors on it; null on GGML
        private readonly string _name;
        private readonly Dictionary<IntPtr, Tensor> _vectorTensors = new();
        private readonly Dictionary<(long, long, long, int), bool> _flashSupport = new();
        private IGraphPlan _plan;
        private (ulong, ulong) _planSignature;
        private bool _preloaded;
        private WanLoraSet.Bound _boundLora;

        internal WanTransformer(GgufFile gguf, BackendType backend, IAllocator allocator, string name)
        {
            _name = name;
            _w = new WanDenoiserWeights(gguf);
            try
            {
                switch (backend)
                {
                    case BackendType.GgmlCuda: _executor = GgmlGraphExecutor.For(GgmlBackendType.Cuda); break;
                    case BackendType.GgmlMetal: _executor = GgmlGraphExecutor.For(GgmlBackendType.Metal); break;
                    case BackendType.GgmlVulkan: _executor = GgmlGraphExecutor.For(GgmlBackendType.Vulkan); break;
                    case BackendType.GgmlCpu: _executor = GgmlGraphExecutor.For(GgmlBackendType.Cpu); break;
                    case BackendType.Cuda:
                        _executor = new CudaGraphExecutor(allocator as CudaAllocator
                            ?? throw new ArgumentException("Wan's cuda denoiser runs on a CUDA allocator.", nameof(allocator)))
                        { DirectProducts = true, ResidentDirectProducts = true, ServesWideDitRegions = true };
                        (_tensorAllocator, _ownsExecutor) = (allocator, true);
                        break;
                    case BackendType.Cpu:
                        _executor = new ManagedGraphExecutor(allocator ?? throw new ArgumentNullException(nameof(allocator)))
                        { DirectProducts = true, ServesWideDitRegions = true };
                        (_tensorAllocator, _ownsExecutor) = (allocator, true);
                        break;
                    default:
                        throw new NotSupportedException($"Wan's denoiser runs on ggml_cuda, ggml_metal, ggml_vulkan, ggml_cpu, cuda or cpu, not {backend}.");
                }
                Console.WriteLine($"  Wan DiT{(name != null ? $" ({name})" : "")}: {_w.Layers} blocks, dim={_w.Dim}, heads={_w.Heads}, " +
                                  $"ffn={_w.Ff}, in={_w.InDim}, graph programs on {(OnTensorExecutor ? "the tensor executor" : "the GGML graph executor")}");
            }
            catch
            {
                _w.Dispose();
                throw;
            }
        }

        internal WanDenoiserWeights Weights => _w;

        /// <summary>Whether the steps run on a tensor executor (the retired direct DiT's kernels and products).</summary>
        internal bool OnTensorExecutor => _tensorAllocator != null;

        /// <summary>LoRA factors are bound in F16 on the GGML GPU backends (half the device bytes; F32 on ggml_cpu and the tensor
        /// executors, whose products keep them exact).</summary>
        internal bool F16Factors => _executor is GgmlGraphExecutor { Backend: not GgmlBackendType.Cpu };

        /// <summary>The executor the steps run on (tests).</summary>
        internal IGraphExecutor Executor => _executor;

        internal int Compiles { get; private set; }

        /// <summary>The plan the last prediction ran (a test seam).</summary>
        internal IGraphPlan LastPlan => _plan;

        /// <summary>
        /// One prediction: patchified latent tokens [InTok, seq] in, the velocity [OutTok, seq] out in the input layout (a new
        /// array). <paramref name="context"/> is the zero-padded UMT5 conditioning [4096, 512]; tokens [0, <paramref name="seq0"/>)
        /// are modulated at <paramref name="timestep0"/> where it is above 0 and below seq.
        /// </summary>
        internal float[] Predict(float[] tokens, float[] context, float timestep, WanRope rope, int seq, int seq0, float timestep0,
            WanLoraSet.Bound lora)
        {
            ArgumentNullException.ThrowIfNull(tokens);
            ArgumentNullException.ThrowIfNull(context);
            ArgumentNullException.ThrowIfNull(rope);
            if (tokens.LongLength != (long)_w.InTok * seq)
                throw new ArgumentException($"{seq} Wan tokens hold {(long)_w.InTok * seq} values, not {tokens.LongLength}.", nameof(tokens));
            if (context.LongLength != (long)WanLayout.TextDim * WanLayout.TextLen)
                throw new ArgumentException("Wan's conditioning is 512 rows of 4096.", nameof(context));
            if (rope.Cos.LongLength != (long)WanLayout.HeadDim * seq)
                throw new ArgumentException("The rotary tables do not cover the step's tokens.", nameof(rope));
            BindLora(lora);
            int s0 = seq0 > 0 && seq0 < seq ? seq0 : 0;
            var tsin = new float[WanLayout.FreqDim];
            WanLayout.FillSinusoid(tsin, timestep);
            float[] tsin0 = null;
            if (s0 > 0)
            {
                tsin0 = new float[WanLayout.FreqDim];
                WanLayout.FillSinusoid(tsin0, timestep0);
            }
            Preload();
            if (_live != null && _live.Matches(rope, seq, s0, lora))
            {
                // The tensor executors' later predictions of a geometry rerun the trace that ran its first one: the same program
                // (the geometry, rotary tables and LoRA binding are its shape), only the step's values written again into the
                // arrays the trace binds - as LTX's denoiser reruns its step. A trace a pass costs host time the device waits for.
                _live.Write(tokens, context, tsin, tsin0);
                if (!_live.Emitter.Run(_plan))
                {
                    string error = _plan.LastError;
                    DropPlan();
                    throw new InvalidOperationException("Wan denoiser step failed: " + error);
                }
            }
            else
            {
                // On the tensor executors the trace binds device tensors of its own (a later prediction uploads its tokens and
                // conditioning there; the rotary tables stay for the request) and arrays of its own for the timestep features;
                // the GGML executor binds the caller's arrays (it traces every prediction).
                bool keep = _tensorAllocator != null;
                _live?.Dispose();
                _live = null;
                var s = new StepValues
                {
                    Tokens = tokens, Context = context, TSin = tsin, TSin0 = tsin0, Cos = rope.Cos, Sin = rope.Sin, Seq = seq, Seq0 = s0,
                    Lora = lora,
                };
                if (keep)
                {
                    s.TokensT = Upload(tokens, seq, _w.InTok);
                    s.ContextT = Upload(context, WanLayout.TextLen, WanLayout.TextDim);
                    s.CosT = Upload(rope.Cos, seq, WanLayout.HeadDim);
                    s.SinT = Upload(rope.Sin, seq, WanLayout.HeadDim);
                }
                // With a cached plan, the program's signature first (a hash-only trace that runs it); another geometry records the
                // program and compiles it, the old plan's memory released first: one emission, not two.
                GraphEmitter runner = null;
                try
                {
                    if (_plan != null)
                    {
                        var trace = new GraphEmitter(_executor, record: false);
                        Emit(trace, s);
                        if (_planSignature == trace.Signature) runner = trace;
                        else trace.Dispose();
                    }
                    if (runner == null)
                    {
                        _plan?.Dispose();
                        _plan = null;
                        var clock = Stopwatch.StartNew();
                        var recorded = new GraphEmitter(_executor, record: true);
                        runner = recorded;
                        Emit(recorded, s);
                        double emitted = clock.Elapsed.TotalSeconds;
                        _plan = recorded.Compile(replayable: true);
                        _planSignature = recorded.Signature;
                        Compiles++;
                        Console.WriteLine($"  [wan] step program for {seq} tokens{(s0 > 0 ? $" ({s0} at t0)" : "")}: emitted in {emitted:F2}s, " +
                                          $"compiled in {clock.Elapsed.TotalSeconds - emitted:F2}s");
                    }
                    if (!runner.Run(_plan))
                        throw new InvalidOperationException("Wan denoiser step failed: " + _plan.LastError);
                    if (keep)
                    {
                        _live = new LiveStep(runner, s, rope);
                        runner = null;
                    }
                }
                finally
                {
                    runner?.Dispose();
                    if (keep && _live == null) LiveStep.DisposeTensors(s);
                }
            }
            var v = new float[(long)_w.OutTok * seq];
            WanLayout.ReorderHeadOutput(_plan.Outputs[0], v, seq, _w.OutDim);
            return v;
        }

        /// <summary>Make the matrices resident now (the GGML executor's bulk uploader); the first prediction does it otherwise.</summary>
        private void Preload()
        {
            if (_preloaded) return;
            if (_executor.Capabilities.BindsHostPointers)
            {
                var matrices = new List<IGraphWeight>();
                foreach (WanWeight w in _w.All) if (!w.Vector) matrices.Add(w);
                _executor.Preload(matrices, "wan/denoiser" + (_name != null ? "/" + _name : ""));
            }
            _preloaded = true;
        }

        /// <summary>Bind <paramref name="lora"/> for the predictions that follow: another set than the cached plan's drops the plan
        /// and the previous set's device copies first.</summary>
        private void BindLora(WanLoraSet.Bound lora)
        {
            if (ReferenceEquals(lora, _boundLora)) return;
            DropPlan();
            if (_boundLora != null) ReleaseFactors(_boundLora);
            _boundLora = lora;
        }

        private void ReleaseFactors(WanLoraSet.Bound lora)
        {
            foreach (IntPtr p in lora.Pointers()) ReleaseCopy(p);
        }

        /// <summary>Forget <paramref name="lora"/>'s factors if they are bound (their device copies and the plan).</summary>
        internal void ReleaseLora(WanLoraSet lora)
        {
            if (_boundLora == null || !ReferenceEquals(_boundLora.Set, lora)) return;
            DropPlan();
            ReleaseFactors(_boundLora);
            _boundLora = null;
        }

        private void DropPlan()
        {
            _live?.Dispose();
            _live = null;
            _plan?.Dispose();
            _plan = null;
        }

        /// <summary>The trace that ran the cached plan last on a tensor executor (its inputs bound to arrays of its own), and what
        /// shaped it: a prediction with the same rotary tables, geometry and LoRA binding writes its values there and reruns it.</summary>
        private LiveStep _live;

        private sealed class LiveStep : IDisposable
        {
            private readonly StepValues _values;
            private readonly WanRope _rope;

            public LiveStep(GraphEmitter emitter, StepValues values, WanRope rope)
            {
                Emitter = emitter;
                _values = values;
                _rope = rope;
            }

            public GraphEmitter Emitter { get; }

            public bool Matches(WanRope rope, int seq, int seq0, WanLoraSet.Bound lora) =>
                ReferenceEquals(rope, _rope) && seq == _values.Seq && seq0 == _values.Seq0 && ReferenceEquals(lora, _values.Lora);

            /// <summary>The prediction's tokens and conditioning, uploaded into the device tensors the trace binds, and its timestep
            /// features into the arrays it binds.</summary>
            public void Write(float[] tokens, float[] context, float[] tsin, float[] tsin0)
            {
                _values.TokensT.SetElementsAsFloat(tokens);
                _values.ContextT.SetElementsAsFloat(context);
                Array.Copy(tsin, _values.TSin, _values.TSin.Length);
                if (_values.TSin0 != null) Array.Copy(tsin0, _values.TSin0, _values.TSin0.Length);
            }

            public void Dispose()
            {
                Emitter.Dispose();
                DisposeTensors(_values);
            }

            public static void DisposeTensors(StepValues values)
            {
                values.TokensT?.Dispose();
                values.ContextT?.Dispose();
                values.CosT?.Dispose();
                values.SinT?.Dispose();
                (values.TokensT, values.ContextT, values.CosT, values.SinT) = (null, null, null, null);
            }
        }

        /// <summary>A device tensor [rows, cols] of the tensor executor holding <paramref name="values"/>.</summary>
        private Tensor Upload(float[] values, long rows, long cols)
        {
            var t = new Tensor(_tensorAllocator, DType.Float32, rows, cols);
            try { t.SetElementsAsFloat(values); }
            catch { t.Dispose(); throw; }
            return t;
        }

        /// <summary>Drop the device copy of the host bytes at <paramref name="data"/>: the GGML executor's by those bytes, a tensor
        /// executor's in its backend's resident-weight cache (and the vector tensor made of them).</summary>
        private void ReleaseCopy(IntPtr data)
        {
            if (data == IntPtr.Zero) return;
            if (_vectorTensors.Remove(data, out Tensor t)) t.Dispose();
            DeviceResidency.ReleaseWeightCopies(_tensorAllocator, data, data, _executor);
        }

        internal void ReleaseWorkspace()
        {
            DropPlan();
            if (_tensorAllocator != null) DeviceResidency.ReleaseWorkspaces(_executor);
        }

        /// <summary>Drop the weights' device copies and the plan; the mapping stays, so the next prediction uploads from memory.</summary>
        internal void ReleaseDevice()
        {
            DropPlan();
            foreach (WanWeight w in _w.All) ReleaseCopy(w.Data);
            if (_boundLora != null) ReleaseFactors(_boundLora);
            if (_tensorAllocator != null)
            {
                DeviceResidency.ReleaseWorkspaces(_executor);
                DeviceResidency.Synchronize(_tensorAllocator);
                DeviceResidency.TrimPool(_tensorAllocator);
            }
            _preloaded = false;
        }

        public void Dispose()
        {
            ReleaseDevice();
            _boundLora = null;
            foreach (Tensor t in _vectorTensors.Values) t.Dispose();
            _vectorTensors.Clear();
            if (_ownsExecutor) (_executor as IDisposable)?.Dispose();
            _w.Dispose();
        }
    }
}
