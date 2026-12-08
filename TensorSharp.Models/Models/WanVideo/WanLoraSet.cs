// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Wan LoRA plug-ins, applied unmerged: each adapted projection runs w x + b + up (down x), with every plug-in's strength x alpha /
// rank folded into its up factor in F32. The published Wan LoRAs (lightx2v's distillations, Kijai's extractions, musubi-tuner and
// diffusers trainings) come in four key spellings, all read here: ComfyUI's (diffusion_model.blocks.0.self_attn.q.lora_down /
// lora_up, an optional .alpha), PEFT's (lora_A / lora_B), kohya's (lora_unet_blocks_0_self_attn_q) and diffusers' module names
// (blocks.0.attn1.to_q, ffn.net.0.proj, condition_embedder.*, proj_out). Bias and norm differences (.diff_b, .diff on a vector)
// are added to the checkpoint's F32 vectors exactly. Several plug-ins on one projection are one update whose ranks are stacked.
// An A14B plug-in whose file or folder name says high_noise or low_noise adapts that expert alone; any other adapts every
// expert it fits.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;
using System.Threading;
using TensorSharp.Graph;
using TensorSharp.Models.SharedDiffusion;
using TensorSharp.Runtime;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>A loaded set of Wan LoRA plug-ins (one <see cref="AdapterSet"/>): their low-rank updates and vector differences,
    /// bound per expert and factor format on first use.</summary>
    public sealed class WanLoraSet : IDisposable
    {
        /// <summary>A block's adapted projections.</summary>
        public enum Projection { SelfQ, SelfK, SelfV, SelfO, CrossQ, CrossK, CrossV, CrossO, Ffn0, Ffn2 }

        internal const int ProjectionCount = 10;

        private static readonly string[] ProjectionNames =
            { "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.o", "ffn.0", "ffn.2" };

        /// <summary>The modules outside the blocks a plug-in may adapt.</summary>
        private static readonly string[] GlobalModules =
            { "patch_embedding", "text_embedding.0", "text_embedding.2", "time_embedding.0", "time_embedding.2", "time_projection.1", "head.head" };

        private static long s_generation;

        /// <summary>One projection's low-rank update: down [in, rank] and up [rank, out] (the strengths folded in), F32 or F16.</summary>
        internal sealed class Factors
        {
            public required WanWeight Down { get; init; }
            public required WanWeight Up { get; init; }
            public int Rank => (int)Down.Ne1;
        }

        /// <summary>One plug-in's terms for one module (F32, before folding): the stacked downs [rank, in] row-major as published,
        /// the ups [out, rank], and a vector difference.</summary>
        internal sealed class Term
        {
            public readonly List<(float[] Down, float[] Up, int Rank, long In, long Out, float Scale)> Updates = new();
            public float[] Difference;   // a bias or vector difference (summed over the plug-ins)
        }

        /// <summary>A plug-in's terms by module, and the experts it adapts (null: every expert).</summary>
        internal sealed record Plugin(string Path, float Strength, int? Expert, Dictionary<string, Term> Modules, int DistilledSteps);

        private readonly List<Plugin> _plugins;
        private readonly Dictionary<(int Expert, bool F16), Bound> _bound = new();
        private readonly object _gate = new();
        private bool _disposed;

        /// <summary>The plug-ins, as the hosts resolved them.</summary>
        public IReadOnlyList<LoraSpec> Specs { get; }

        /// <summary>The adapters a clip binds: one per plug-in, each carrying this set as its payload.</summary>
        public AdapterSet AdapterSet { get; }

        /// <summary>The step count a step-distillation plug-in advertises in its file or folder name (Turbo, Lightning, lightx2v,
        /// "4steps", ...): the clip's default steps, with guidance off. 0 for none.</summary>
        public int DistilledSteps { get; }

        private WanLoraSet(IReadOnlyList<LoraSpec> specs, List<Plugin> plugins)
        {
            Specs = specs;
            _plugins = plugins;
            DistilledSteps = plugins.Select(p => p.DistilledSteps).DefaultIfEmpty(0).Max();
            AdapterSet = new AdapterSet(plugins.Select(p => new DiffusionAdapter { Name = System.IO.Path.GetFileName(p.Path), Scale = p.Strength, Payload = this }));
        }

        /// <summary>
        /// Read <paramref name="specs"/> (resolved: absolute weights paths, an optional strength) for a Wan checkpoint whose DiTs
        /// are <paramref name="experts"/> (one, or the A14B high-noise then low-noise pair). Every key must name a module the
        /// checkpoint has, with its shapes: anything else is refused, naming the plug-in and the key.
        /// </summary>
        internal static WanLoraSet Load(IReadOnlyList<LoraSpec> specs, IReadOnlyList<WanDenoiserWeights> experts)
        {
            ArgumentNullException.ThrowIfNull(specs);
            ArgumentNullException.ThrowIfNull(experts);
            if (specs.Count == 0) throw new ArgumentException("A LoRA set holds at least one plug-in.", nameof(specs));
            var plugins = new List<Plugin>();
            foreach (LoraSpec spec in specs)
            {
                // A wan-lora config's declarations win; bare weights are read by their file or folder name. The strength is the
                // spec's (--lora-scale), else the config's "scale", else 1, as for the other families' plug-ins.
                WanLoraConfig config = WanLoraConfig.Of(spec);
                float strength = spec.Scale ?? config?.Scale ?? 1f;
                if (!float.IsFinite(strength)) throw new ArgumentException($"LoRA {spec.Path}'s strength must be finite.");
                int? expert = experts.Count == 2 ? config?.Expert ?? ExpertOf(spec.Path) : null;
                if (config?.Expert != null && experts.Count != 2)
                    throw new ArgumentException($"LoRA {System.IO.Path.GetFileName(spec.Path)} adapts an A14B expert; this Wan checkpoint has one DiT.");
                plugins.Add(new Plugin(spec.Path, strength, expert, Read(spec.Path, strength, experts, expert), StepsOf(spec, config)));
            }
            return new WanLoraSet(specs, plugins);
        }

        /// <summary>The steps a step-distillation plug-in samples with by default: its <c>wan-lora</c> config's
        /// <c>sampling.steps</c>, else a distillation its file or folder name advertises; 0 for any other plug-in.</summary>
        internal static int StepsOf(LoraSpec spec, WanLoraConfig config) =>
            config is { Steps: > 0 } ? config.Steps
            : WanVideoModel.ParseDistilledSteps(System.IO.Path.GetFileName(spec.Path)) is int named and > 0
                ? named : WanVideoModel.ParseDistilledSteps(System.IO.Path.GetFileName(System.IO.Path.GetDirectoryName(spec.Path) ?? ""));

        /// <summary>The expert an A14B plug-in adapts by its file or folder name (0 high noise, 1 low noise), or null for both.</summary>
        internal static int? ExpertOf(string path)
        {
            string file = System.IO.Path.GetFileName(path), folder = System.IO.Path.GetFileName(System.IO.Path.GetDirectoryName(path) ?? "");
            foreach (string name in new[] { file, folder })
            {
                string n = name.ToLowerInvariant().Replace("_", "").Replace("-", "");
                bool high = n.Contains("highnoise") || Regex.IsMatch(name, @"(^|[_\-. ])HIGH([_\-. ]|$)");
                bool low = n.Contains("lownoise") || Regex.IsMatch(name, @"(^|[_\-. ])LOW([_\-. ]|$)");
                if (high != low) return high ? 0 : 1;
            }
            return null;
        }

        // ---------------------------------------------------------------- reading a plug-in

        /// <summary>The checkpoint module a key names, its tensor role (lora_down, lora_up, alpha, diff, diff_b), or null for a key
        /// no Wan plug-in spelling has.</summary>
        internal static (string Module, string Role)? ParseKey(string key)
        {
            string k = key;
            foreach (string prefix in new[] { "model.diffusion_model.", "diffusion_model.", "transformer.", "base_model.model.", "unet." })
                if (k.StartsWith(prefix, StringComparison.Ordinal)) { k = k[prefix.Length..]; break; }
            string role;
            if (k.StartsWith("lora_unet_", StringComparison.Ordinal))
            {
                // kohya: lora_unet_blocks_0_self_attn_q.lora_down.weight
                int dot = k.IndexOf('.');
                if (dot < 0) return null;
                string module = KohyaModule(k["lora_unet_".Length..dot]);
                role = RoleOf(k[(dot + 1)..]);
                return module == null || role == null ? null : (module, role);
            }
            foreach (string suffix in new[] { ".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight", ".lora_A.default.weight",
                         ".lora_B.default.weight", ".alpha", ".diff_b", ".diff" })
                if (k.EndsWith(suffix, StringComparison.Ordinal))
                {
                    role = RoleOf(suffix[1..]);
                    string module = Diffusers(k[..^suffix.Length]);
                    return (module, role);
                }
            return null;
        }

        private static string RoleOf(string suffix) => suffix switch
        {
            "lora_down.weight" or "lora_A.weight" or "lora_A.default.weight" => "down",
            "lora_up.weight" or "lora_B.weight" or "lora_B.default.weight" => "up",
            "alpha" => "alpha",
            "diff_b" => "diff_b",
            "diff" => "diff",
            _ => null,
        };

        /// <summary>A diffusers module name in Wan's own (ComfyUI's) spelling; Wan's own pass through.</summary>
        private static string Diffusers(string m)
        {
            var block = Regex.Match(m, @"^blocks\.(\d+)\.(.+)$");
            if (block.Success)
            {
                string rest = block.Groups[2].Value switch
                {
                    "attn1.to_q" => "self_attn.q", "attn1.to_k" => "self_attn.k", "attn1.to_v" => "self_attn.v", "attn1.to_out.0" => "self_attn.o",
                    "attn2.to_q" => "cross_attn.q", "attn2.to_k" => "cross_attn.k", "attn2.to_v" => "cross_attn.v", "attn2.to_out.0" => "cross_attn.o",
                    "attn1.norm_q" => "self_attn.norm_q", "attn1.norm_k" => "self_attn.norm_k",
                    "attn2.norm_q" => "cross_attn.norm_q", "attn2.norm_k" => "cross_attn.norm_k",
                    "ffn.net.0.proj" => "ffn.0", "ffn.net.2" => "ffn.2", "norm2" => "norm3", "scale_shift_table" => "modulation",
                    string same => same,
                };
                return $"blocks.{block.Groups[1].Value}.{rest}";
            }
            return m switch
            {
                "condition_embedder.text_embedder.linear_1" => "text_embedding.0",
                "condition_embedder.text_embedder.linear_2" => "text_embedding.2",
                "condition_embedder.time_embedder.linear_1" => "time_embedding.0",
                "condition_embedder.time_embedder.linear_2" => "time_embedding.2",
                "condition_embedder.time_proj" => "time_projection.1",
                "proj_out" => "head.head",
                "scale_shift_table" => "head.modulation",
                _ => m,
            };
        }

        /// <summary>A kohya module name (dots written as underscores) in Wan's spelling, or null.</summary>
        private static string KohyaModule(string m)
        {
            var block = Regex.Match(m, @"^blocks_(\d+)_(self_attn|cross_attn)_(q|k|v|o|norm_q|norm_k)$");
            if (block.Success) return $"blocks.{block.Groups[1].Value}.{block.Groups[2].Value}.{block.Groups[3].Value}";
            block = Regex.Match(m, @"^blocks_(\d+)_ffn_(0|2)$");
            if (block.Success) return $"blocks.{block.Groups[1].Value}.ffn.{block.Groups[2].Value}";
            block = Regex.Match(m, @"^blocks_(\d+)_(norm3|modulation)$");
            if (block.Success) return $"blocks.{block.Groups[1].Value}.{block.Groups[2].Value}";
            return m switch
            {
                "patch_embedding" => "patch_embedding",
                "text_embedding_0" => "text_embedding.0", "text_embedding_2" => "text_embedding.2",
                "time_embedding_0" => "time_embedding.0", "time_embedding_2" => "time_embedding.2",
                "time_projection_1" => "time_projection.1", "head_head" => "head.head",
                _ => null,
            };
        }

        /// <summary>One plug-in's terms, checked against the experts it adapts.</summary>
        private static Dictionary<string, Term> Read(string path, float strength, IReadOnlyList<WanDenoiserWeights> experts, int? expert)
        {
            using var file = new SafetensorsFile(path);
            var byModule = new Dictionary<string, Dictionary<string, SafetensorTensorInfo>>(StringComparer.Ordinal);
            foreach (var (name, info) in file.Tensors)
            {
                var parsed = ParseKey(name)
                    ?? throw new InvalidDataException($"LoRA {System.IO.Path.GetFileName(path)}: '{name}' is not a Wan LoRA key " +
                        "(lora_down / lora_up, lora_A / lora_B, alpha, diff or diff_b of a Wan DiT module).");
                if (!byModule.TryGetValue(parsed.Module, out var roles)) byModule[parsed.Module] = roles = new(StringComparer.Ordinal);
                roles[parsed.Role] = info;
            }
            WanDenoiserWeights shape = experts[expert ?? 0];
            var terms = new Dictionary<string, Term>(StringComparer.Ordinal);
            string fileName = System.IO.Path.GetFileName(path);
            foreach (var (module, roles) in byModule)
            {
                var term = new Term();
                if (roles.TryGetValue("down", out var downInfo) || roles.ContainsKey("up"))
                {
                    if (downInfo == null || !roles.TryGetValue("up", out var upInfo))
                        throw new InvalidDataException($"LoRA {fileName}: {module} has only one of its two low-rank factors.");
                    WanLinear target = LinearOf(shape, module)
                        ?? throw new InvalidDataException($"LoRA {fileName}: {module} is not a projection of this Wan checkpoint.");
                    if (downInfo.Shape.Length != 2 || upInfo.Shape.Length != 2)
                        throw new InvalidDataException($"LoRA {fileName}: {module}'s factors are not matrices (a convolution LoRA is not supported).");
                    int rank = (int)downInfo.Shape[0];
                    long @in = downInfo.Shape[1], @out = upInfo.Shape[0];
                    if (upInfo.Shape[1] != rank || @in != target.Weight.Ne0 || @out != target.Weight.Ne1)
                        throw new InvalidDataException($"LoRA {fileName}: {module}'s factors [{rank}, {@in}] and [{@out}, {upInfo.Shape[1]}] do " +
                            $"not fit the checkpoint's [{target.Weight.Ne1}, {target.Weight.Ne0}] projection (a LoRA for another Wan model?).");
                    float alpha = roles.TryGetValue("alpha", out var alphaInfo) ? Scalar(file, alphaInfo) : rank;
                    term.Updates.Add((file.ReadFloat32(downInfo.Name), file.ReadFloat32(upInfo.Name), rank, @in, @out, strength * alpha / rank));
                }
                if (roles.TryGetValue("diff_b", out var diffB))
                {
                    WanWeight bias = BiasOf(shape, module)
                        ?? throw new InvalidDataException($"LoRA {fileName}: {module} has no bias in this Wan checkpoint for its diff_b.");
                    term.Difference = Scaled(file.ReadFloat32(diffB.Name), strength, bias.Ne0, fileName, module + ".diff_b");
                    terms[BiasName(module)] = new Term { Difference = term.Difference };
                    term.Difference = null;
                }
                if (roles.TryGetValue("diff", out var diff))
                {
                    string vectorName = VectorName(module);
                    if (vectorName == null || !shape.TryGetVector(vectorName, out WanWeight vector))
                        throw new InvalidDataException($"LoRA {fileName}: {module}.diff is a full-weight difference, which Wan's LoRA support " +
                            "does not apply (only low-rank updates, biases and norm or modulation vectors).");
                    terms[vectorName] = new Term { Difference = Scaled(file.ReadFloat32(diff.Name), strength, vector.Ne0, fileName, module + ".diff") };
                }
                if (term.Updates.Count > 0) terms[module] = term;
            }
            foreach (int e in expert is int only ? new[] { only } : Enumerable.Range(0, experts.Count))
                foreach (string module in terms.Keys)
                    if (LinearOf(experts[e], module) == null && !experts[e].TryGetVector(module, out _))
                        throw new InvalidDataException($"LoRA {fileName}: the {(e == 0 ? "high" : "low")}-noise expert has no {module}.");
            return terms;
        }

        private static float[] Scaled(float[] values, float strength, long expected, string file, string what)
        {
            if (values.LongLength != expected) throw new InvalidDataException($"LoRA {file}: {what} holds {values.LongLength} values, not {expected}.");
            if (strength != 1f) for (long i = 0; i < values.LongLength; i++) values[i] *= strength;
            return values;
        }

        private static float Scalar(SafetensorsFile file, SafetensorTensorInfo info)
        {
            byte[] raw = file.ReadRawBytes(info.Name);
            return info.Dtype switch
            {
                SafetensorDtype.I64 => BitConverter.ToInt64(raw, 0),
                SafetensorDtype.I32 => BitConverter.ToInt32(raw, 0),
                _ => file.ReadFloat32(info.Name)[0],
            };
        }

        /// <summary>The checkpoint vector a module's .diff names ("blocks.0.norm3" is norm3.weight), or null for a projection.</summary>
        private static string VectorName(string module)
        {
            if (Regex.IsMatch(module, @"^blocks\.\d+\.(self_attn|cross_attn)\.norm_[qk]$") || Regex.IsMatch(module, @"^blocks\.\d+\.norm3$"))
                return module + ".weight";
            if (Regex.IsMatch(module, @"^blocks\.\d+\.modulation$") || module == "head.modulation") return module;
            return null;
        }

        /// <summary>The checkpoint bias a module's diff_b names.</summary>
        private static string BiasName(string module) => module + ".bias";

        private static WanLinear LinearOf(WanDenoiserWeights w, string module)
        {
            var block = Regex.Match(module, @"^blocks\.(\d+)\.(.+)$");
            if (block.Success)
            {
                int b = int.Parse(block.Groups[1].Value);
                if (b >= w.Blocks.Length) return null;
                int p = Array.IndexOf(ProjectionNames, block.Groups[2].Value);
                return p < 0 ? null : LinearOf(w.Blocks[b], (Projection)p);
            }
            return module switch
            {
                "patch_embedding" => w.Patch, "text_embedding.0" => w.Text0, "text_embedding.2" => w.Text2,
                "time_embedding.0" => w.Time0, "time_embedding.2" => w.Time2, "time_projection.1" => w.TimeProjection,
                "head.head" => w.Head, _ => null,
            };
        }

        private static WanLinear LinearOf(WanBlock b, Projection p) => p switch
        {
            Projection.SelfQ => b.SelfQ, Projection.SelfK => b.SelfK, Projection.SelfV => b.SelfV, Projection.SelfO => b.SelfO,
            Projection.CrossQ => b.CrossQ, Projection.CrossK => b.CrossK, Projection.CrossV => b.CrossV, Projection.CrossO => b.CrossO,
            Projection.Ffn0 => b.Ffn0, _ => b.Ffn2,
        };

        private static WanWeight BiasOf(WanDenoiserWeights w, string module)
        {
            if (module == "blocks" || !module.Contains('.')) return LinearOf(w, module)?.Bias;
            var norm3 = Regex.Match(module, @"^blocks\.(\d+)\.norm3$");
            if (norm3.Success)
            {
                int b = int.Parse(norm3.Groups[1].Value);
                return b < w.Blocks.Length ? w.Blocks[b].Norm3B : null;
            }
            return LinearOf(w, module)?.Bias;
        }

        // ---------------------------------------------------------------- binding

        /// <summary>
        /// The set's updates for expert <paramref name="expert"/> of a checkpoint whose weights are <paramref name="w"/>, as a program
        /// binds them: each adapted projection's factors (every plug-in's ranks stacked, strengths folded into up), F16 where
        /// <paramref name="f16"/> and no value overflows it, else F32; each changed vector a copy of the checkpoint's with the
        /// differences added. Made once an expert and format, freed with the set; null when no plug-in adapts the expert.
        /// </summary>
        internal Bound For(int expert, WanDenoiserWeights w, bool f16)
        {
            lock (_gate)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_bound.TryGetValue((expert, f16), out Bound known)) return known;
                var plugins = _plugins.Where(p => p.Expert == null || p.Expert == expert).ToList();
                Bound made = plugins.Count == 0 ? null : new Bound(this, Interlocked.Increment(ref s_generation), plugins, w, f16);
                _bound[(expert, f16)] = made;
                return made;
            }
        }

        /// <summary>The device bytes the bound factors take (an estimate before binding: the F32 factors).</summary>
        internal long FactorBytes()
        {
            long bytes = 0;
            foreach (Plugin p in _plugins)
                foreach (Term t in p.Modules.Values)
                    foreach (var u in t.Updates) bytes += (u.In + u.Out) * u.Rank * sizeof(float);
            return bytes;
        }

        /// <summary>Every host address the bound factors and vectors live at (the device copies are keyed by them).</summary>
        internal IEnumerable<IntPtr> Pointers()
        {
            lock (_gate)
                return _bound.Values.Where(b => b != null).SelectMany(b => b.Pointers()).ToList();
        }

        public void Dispose()
        {
            lock (_gate)
            {
                if (_disposed) return;
                _disposed = true;
                foreach (Bound b in _bound.Values) b?.Free();
                _bound.Clear();
            }
        }

        /// <summary>One expert's updates in one factor format (see <see cref="For"/>).</summary>
        internal sealed class Bound
        {
            private readonly Factors[] _blocks;
            private readonly Dictionary<string, Factors> _global = new(StringComparer.Ordinal);
            private readonly Dictionary<IntPtr, WanWeight> _vectors = new();
            private readonly List<IntPtr> _owned = new();

            internal Bound(WanLoraSet set, long generation, List<Plugin> plugins, WanDenoiserWeights w, bool f16)
            {
                Set = set;
                Generation = generation;
                _blocks = new Factors[w.Blocks.Length * ProjectionCount];
                var modules = new SortedSet<string>(plugins.SelectMany(p => p.Modules.Keys), StringComparer.Ordinal).ToArray();
                try
                {
                    // Each module's factors on their own: stacked, scaled and narrowed in parallel (an A14B expert's 400
                    // projections at rank 64 are 300M values), then stored in module order.
                    var made = new (Factors Factors, WanWeight Vector, IntPtr VectorOf)[modules.Length];
                    System.Threading.Tasks.Parallel.For(0, modules.Length, i =>
                    {
                        string module = modules[i];
                        var updates = plugins.Where(p => p.Modules.TryGetValue(module, out Term t) && t.Updates.Count > 0)
                            .SelectMany(p => p.Modules[module].Updates).ToList();
                        var differences = plugins.Where(p => p.Modules.TryGetValue(module, out Term t) && t.Difference != null)
                            .Select(p => p.Modules[module].Difference).ToList();
                        if (updates.Count > 0) made[i].Factors = Stack(updates, f16);
                        if (differences.Count > 0)
                        {
                            WanWeight baseVector = w.TryGetVector(module, out WanWeight v) ? v
                                : throw new InvalidDataException($"Wan LoRA: the checkpoint has no vector {module}.");
                            float[] values = w.VectorValues(baseVector);
                            foreach (float[] d in differences)
                                for (long j = 0; j < values.LongLength; j++) values[j] += d[j];
                            made[i].Vector = new WanWeight(GraphFormat.F32, values.LongLength, 1, Copy(values), values.LongLength * sizeof(float), Vector: true);
                            made[i].VectorOf = baseVector.Data;
                        }
                    });
                    for (int i = 0; i < modules.Length; i++)
                    {
                        if (made[i].Factors is { } f)
                        {
                            var block = Regex.Match(modules[i], @"^blocks\.(\d+)\.(.+)$");
                            if (block.Success)
                                _blocks[int.Parse(block.Groups[1].Value) * ProjectionCount + Array.IndexOf(ProjectionNames, block.Groups[2].Value)] = f;
                            else _global[modules[i]] = f;
                        }
                        if (made[i].Vector is { } vector) _vectors[made[i].VectorOf] = vector;
                    }
                }
                catch (AggregateException e) when (e.InnerExceptions.Count == 1)
                {
                    Free();
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(e.InnerExceptions[0]).Throw();
                    throw;
                }
                catch
                {
                    Free();
                    throw;
                }
            }

            public WanLoraSet Set { get; }

            /// <summary>Unique to this binding: a plan that binds it carries it in its signature.</summary>
            public long Generation { get; }

            public Factors Block(int block, Projection p) => _blocks[block * ProjectionCount + (int)p];

            public Factors Global(string module) => _global.TryGetValue(module, out Factors f) ? f : null;

            /// <summary>The changed copy of <paramref name="vector"/>, or null where no plug-in changes it.</summary>
            public WanWeight VectorFor(WanWeight vector) => _vectors.TryGetValue(vector.Data, out WanWeight v) ? v : null;

            public IEnumerable<IntPtr> Pointers() => _owned;

            /// <summary>The updates of one projection as one: the downs stacked along the rank [in, R], the ups beside each other
            /// [R, out] with each plug-in's strength x alpha / rank folded in (F32), then F16 where asked and every value fits.</summary>
            private Factors Stack(List<(float[] Down, float[] Up, int Rank, long In, long Out, float Scale)> updates, bool f16)
            {
                long @in = updates[0].In, @out = updates[0].Out;
                int rank = updates.Sum(u => u.Rank);
                // ggml's [in, R] down: R rows of `in` values, the published down's rows one after another.
                var down = new float[@in * rank];
                var up = new float[(long)rank * @out];
                int r0 = 0;
                foreach (var u in updates)
                {
                    Array.Copy(u.Down, 0, down, (long)r0 * @in, (long)u.Rank * @in);
                    // ggml's [R, out] up: out rows of R values; the published up is [out, rank] row-major.
                    for (long o = 0; o < @out; o++)
                        for (int r = 0; r < u.Rank; r++)
                            up[o * rank + r0 + r] = u.Up[o * u.Rank + r] * u.Scale;
                    r0 += u.Rank;
                }
                bool half = f16 && Fits(down) && Fits(up);
                return new Factors
                {
                    Down = Factor(down, @in, rank, half),
                    Up = Factor(up, rank, @out, half),
                };
            }

            /// <summary>Every value narrows to a finite half: none is NaN and none rounds past half's largest (65504; 65520 and
            /// above round to infinity).</summary>
            private static bool Fits(float[] values)
            {
                if (values.Length == 0) return true;
                float most = System.Numerics.Tensors.TensorPrimitives.MaxMagnitude(values);
                return !float.IsNaN(most) && Math.Abs(most) < 65520f;
            }

            private WanWeight Factor(float[] values, long ne0, long ne1, bool half)
            {
                if (!half) return new WanWeight(GraphFormat.F32, ne0, ne1, Copy(values), values.LongLength * sizeof(float));
                // The vectorized IEEE narrowing (round to nearest even), straight into the factor's own memory.
                IntPtr p = Own(values.LongLength * 2);
                unsafe
                {
                    System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(values, new Span<System.Half>((void*)p, values.Length));
                }
                return new WanWeight(GraphFormat.F16, ne0, ne1, p, values.LongLength * 2);
            }

            private IntPtr Copy(float[] values)
            {
                IntPtr p = Own(values.LongLength * sizeof(float));
                Marshal.Copy(values, 0, p, values.Length);
                return p;
            }

            /// <summary>Unmanaged memory the binding owns (several modules are made at once).</summary>
            private IntPtr Own(long bytes)
            {
                IntPtr p = Marshal.AllocHGlobal((IntPtr)bytes);
                lock (_owned) _owned.Add(p);
                return p;
            }

            internal void Free()
            {
                lock (_owned)
                {
                    foreach (IntPtr p in _owned) Marshal.FreeHGlobal(p);
                    _owned.Clear();
                }
                _vectors.Clear();
            }
        }
    }
}
