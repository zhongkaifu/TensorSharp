// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Models.Graph;
using TensorSharp.Models.Sophon;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// An encoder that runs a large input in parts gives its model's GPU lock away between them (ModelBase.YieldGpuComputeLock),
/// and the request that takes the lock there may encode an input of its own on the same encoder: the server prepares media under
/// that lock. Neither request waits for the other for good, and neither gets anything of the other's input. Eight pictures sent
/// to Muse-Glimmer 1.5 at one moment hung the server: one request held the GPU lock and waited for the tower's own lock, the
/// other held the tower's lock and waited for the GPU lock.
/// </summary>
public sealed class SplitEncodeTests(ITestOutputHelper output) : IDisposable
{
    /// <summary>For how long nothing may move at all, neither a pause nor an end, before a test counts as hung: these inputs take
    /// milliseconds, but on a machine with more work than cores ggml-cpu's threads take seconds for one.</summary>
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    private readonly string _dir = Directory.CreateTempSubdirectory("ts-split-encode-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    /// <summary>How an encoder that gives the GPU lock away keeps two requests' inputs apart.</summary>
    private enum Rule
    {
        /// <summary>Its programs pass their activations on through SplitEncode.Pause: no lock held meanwhile, the values kept.</summary>
        Pauses,
        /// <summary>It has no lock of its own, and carries tensors that this encode allocated.</summary>
        NoLock,
        /// <summary>It takes its lock only where it is free, and otherwise runs on programs and states of this encode's own.</summary>
        OwnStates,
        /// <summary>Its parts share nothing: it takes its lock for one at a time, and copies the part's rows out under it.</summary>
        PartByPart,
    }

    /// <summary>
    /// Every encoder that gives the GPU lock away, by the class that does it (the encoder itself, or the family's code that hands
    /// it the callback). A new one goes here, and into <see cref="Build"/> where it splits.
    /// </summary>
    private static readonly Dictionary<string, (string Encoder, Rule Rule)[]> Yielding = new()
    {
        ["QwenVLVisionTower"] = [("QwenVLVisionTower", Rule.Pauses)],                    // Qwen 3 VL to 4, GLM-5.3 Flash, MiniMax-H3
        ["Gemma4VisionTower"] = [("Gemma4VisionTower", Rule.Pauses)],                    // Gemma 4, DiffusionGemma
        ["MuseGlimmerMultimodalPrompt"] = [("MuseGlimmerVisionTower", Rule.Pauses)],     // Muse Glimmer 1.0 and 1.5, Muse Spark
        ["Inkling2MultimodalPrompt"] = [("Inkling2VisionTower", Rule.Pauses)],
        ["NemoChonkMultimodalPrompt"] = [("PixtralVisionTower", Rule.Pauses)],           // Mistral 5
        ["Lfm3RuntimeModel"] = [("Lfm3VisionEncoder", Rule.Pauses), ("Lfm3AudioEncoder", Rule.OwnStates)],
        ["Gemma4AudioEncoder"] = [("Gemma4AudioEncoder", Rule.NoLock)],
        ["Mistral3VisionEncoder"] = [("Mistral3VisionEncoder", Rule.NoLock)],
        ["MiniMaxM3VisionEncoder"] = [("MiniMaxM3VisionEncoder", Rule.NoLock)],
        ["NemotronVisionEncoder"] = [("NemotronVisionEncoder", Rule.NoLock)],
        ["NemotronAudioEncoder"] = [("NemotronAudioEncoder", Rule.NoLock)],
        ["SophonRealtime"] = [("SophonEar", Rule.PartByPart)],
    };

    /// <summary>The encoders <see cref="Build"/> makes from synthetic weights. (The audio encoders of Gemma 4 and LFM3 have no
    /// synthetic companion file; their classes are checked by <see cref="EveryEncoderThatGivesTheLockAwayKeepsARule"/>.)</summary>
    public static TheoryData<string, BackendType> Encoders()
    {
        var data = new TheoryData<string, BackendType>();
        foreach (string encoder in new[] { "QwenVLVisionTower", "Gemma4VisionTower", "MuseGlimmerVisionTower", "MuseGlimmerVisionTower, a frame pair",
            "Inkling2VisionTower", "PixtralVisionTower", "Lfm3VisionEncoder", "Mistral3VisionEncoder", "MiniMaxM3VisionEncoder", "NemotronVisionEncoder",
            "NemotronAudioEncoder", "SophonEar" })
        {
            data.Add(encoder, BackendType.Cpu);
            data.Add(encoder, TestGates.PinnedGgmlBackend);
        }
        return data;
    }

    /// <summary>While one request's input pauses between two parts, another request takes the GPU lock and encodes an input of
    /// the same size on the same encoder, whole. The encoder holds no lock of its own at any pause (the other request would wait
    /// for it, and the first one for the GPU lock), and each request gets bit for bit the rows its input gives alone.</summary>
    [Theory]
    [MemberData(nameof(Encoders))]
    public void AnotherRequestsInputBetweenTheParts(string encoder, BackendType backend)
    {
        var lane = new MuseGlimmerVisionTowerTests.Lane(backend);
        var model = new LockOwner(Path.Combine(_dir, "model.gguf"));
        (Func<int, float[]> encode, IDisposable owner) = Build(encoder, lane, model);
        float[] firstAlone = Locked(() => encode(1)), secondAlone = Locked(() => encode(2));
        Assert.NotEqual(firstAlone, secondAlone);
        var graph = owner.GetType().GetProperty("Graph")?.GetValue(owner) as NetworkGraph;
        Assert.True((graph?.CarriedCopies ?? 0) == 0, $"{encoder} on {backend}: an input that no other request met was copied at its pauses");

        float[] first = null, second = null;
        Exception failed = null;
        long moved = 0;
        int inputs = 0;
        bool otherRuns = false;
        var held = new HashSet<string>();
        model.GpuLockYieldedForTests = () =>
        {
            Interlocked.Increment(ref moved);
            lock (held) held.UnionWith(LocksHeld(owner));
            // The other request comes in at every pause of the first (not at its own pauses), whatever part it stopped after.
            if (otherRuns || held.Count > 0) return;
            otherRuns = true;
            Thread other = Start(() => second = Locked(() => encode(2)));
            Assert.True(Ends(other), "the other request waits for good");
            inputs++;
            otherRuns = false;
        };
        Thread one = Start(() => first = Locked(() => encode(1)));
        // (What hangs is left behind on its background thread, with the encoder.)
        Assert.True(Ends(one), $"{encoder} on {backend}: a request that gave the GPU lock away between two parts, and another one that took it, wait for each other");
        Assert.True(held.Count == 0, $"{encoder} gives the GPU lock away while it holds {string.Join(", ", held)}: another request takes the GPU lock and waits for that one");
        Assert.Null(failed);
        Assert.True(inputs > 0, $"{encoder} never gave the GPU lock away");
        output.WriteLine($"{encoder} on {backend}: {inputs} pause(s), an input of another request in each");
        Assert.True(secondAlone.AsSpan().SequenceEqual(second), $"{encoder} on {backend}: the other request's rows are not those of its input alone");
        Assert.True(firstAlone.AsSpan().SequenceEqual(first), $"{encoder} on {backend}: the first request's rows are not those of its input alone");
        model.GpuLockYieldedForTests = null;
        owner.Dispose();
        model.Dispose();
        lane.Dispose();

        // As the server prepares a request's media.
        T Locked<T>(Func<T> work)
        {
            lock (model.GpuComputeLock) return work();
        }

        Thread Start(Action work)
        {
            var thread = new Thread(() =>
            {
                try { work(); }
                catch (Exception e) { failed ??= e; }
            }) { IsBackground = true };
            thread.Start();
            return thread;
        }

        bool Ends(Thread thread)
        {
            for (long seen = -1; !thread.Join(Limit);)
                if (seen == (seen = Interlocked.Read(ref moved))) return false;
            return true;
        }
    }

    /// <summary>The locks the calling thread has among <paramref name="encoder"/> and the library's objects its fields lead to.</summary>
    private static List<string> LocksHeld(object encoder)
    {
        var held = new List<string>();
        var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
        var open = new Stack<(object Value, string Path)>([(encoder, encoder.GetType().Name)]);
        while (open.TryPop(out (object Value, string Path) at))
        {
            if (!seen.Add(at.Value)) continue;
            if (at.Value is Lock l ? l.IsHeldByCurrentThread : Monitor.IsEntered(at.Value)) held.Add(at.Path);
            for (Type type = at.Value.GetType(); type?.Namespace?.StartsWith("TensorSharp", StringComparison.Ordinal) == true; type = type.BaseType)
                foreach (FieldInfo field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
                    if (!field.FieldType.IsValueType && !field.FieldType.IsPointer && field.GetValue(at.Value) is { } value)
                        open.Push((value, $"{at.Path}.{field.Name}"));
        }
        return held;
    }

    private (Func<int, float[]> Encode, IDisposable Owner) Build(string encoder, MuseGlimmerVisionTowerTests.Lane lane, ModelBase model)
    {
        string path = Path.Combine(_dir, "encoder.gguf");
        switch (encoder)
        {
            case "QwenVLVisionTower":
            {
                QwenVLSyntheticMmprojBuilder.Write(path, new QwenVLSyntheticMmprojBuilder.Spec
                {
                    ImageSize = 64, Hidden = 64, Intermediate = 96, Heads = 4, Blocks = 4, ProjectionDim = 32, DeepStack = new[] { 0, 2 },
                });
                var tower = new QwenVLVisionTower(path, lane.Allocator, lane.Backend) { YieldPatches = 1 };
                tower.SetHostModel(model);
                return (i => Values(tower.Encode(Noise(3 * 64 * 96, i), 64, 96)), tower);
            }
            case "Gemma4VisionTower":
            {
                Gemma4SyntheticMmprojBuilder.Write(path, new Gemma4SyntheticMmprojBuilder.Spec { Blocks = 4 });
                var tower = new Gemma4VisionTower(path, lane.Allocator) { YieldPatches = 1 };
                tower.SetHostModel(model);
                return (i => Values(tower.Encode(Noise(3 * 24 * 16, i), 24, 16)), tower);
            }
            case "MuseGlimmerVisionTower":
            case "MuseGlimmerVisionTower, a frame pair":
            {
                const int w = 8 * MuseGlimmerVisionSynthetic.Patch, h = 4 * MuseGlimmerVisionSynthetic.Patch;
                bool pair = encoder != "MuseGlimmerVisionTower";
                MuseGlimmerVisionSynthetic.Write(path, products: SyntheticGguf.GgmlType.F32, kernels: MuseGlimmerVisionSynthetic.PatchKernels.Release15);
                MuseGlimmerVisionTower tower = MuseGlimmerVisionTowerTests.Tower(lane, path);
                tower.YieldPatches = 1;
                return (i => tower.EncodeToHost(Noise(3 * w * h, i), w, h, out _, model.YieldGpuComputeLock, pair ? Noise(3 * w * h, i + 10) : null), tower);
            }
            case "Inkling2VisionTower":
            {
                const int w = 8 * Inkling2VisionSynthetic.Patch, h = 6 * Inkling2VisionSynthetic.Patch;
                Inkling2VisionSynthetic.Write(path);
                var tower = new Inkling2VisionTower(path, lane.Allocator, lane.Backend) { YieldPatches = 1 };
                return (i => tower.EncodeToHost(Noise(3 * w * h, i), w, h, out _, model.YieldGpuComputeLock), tower);
            }
            case "PixtralVisionTower":
            {
                PixtralVisionSynthetic.Small.Write(path);
                var tower = new PixtralVisionTower(path, lane.Allocator, lane.Backend) { YieldPatches = 1 };
                return (i => Values(tower.Encode(Noise(3 * 48 * 32, i), 48, 32, model.YieldGpuComputeLock)), tower);
            }
            case "Lfm3VisionEncoder":
            {
                Lfm3SyntheticMmproj.Write(path);
                var tower = new Lfm3VisionEncoder(path, lane.Allocator, lane.Backend) { YieldPatches = 1 };
                return (i => tower.EncodeFrame(Lfm3VisionSynthetic.Image(64, 64, (uint)i), model.YieldGpuComputeLock).Rows, tower);
            }
            case "Mistral3VisionEncoder":
            {
                Mistral3VisionProjectorLayoutTests.WriteProjector(path);
                var tower = new Mistral3VisionEncoder(path, lane.Allocator);
                tower.SetHostModel(model);
                return (i => Values(tower.Encode(Noise(3 * 16 * 8, i), 16, 8)), tower);
            }
            case "MiniMaxM3VisionEncoder":
            {
                File.Move(MiniMaxM3VisionEncoderTests.WriteMmproj(), path);
                var tower = new MiniMaxM3VisionEncoder(path, lane.Allocator);
                tower.SetHostModel(model);
                return (i => Values(tower.EncodePatches(Noise(4 * 6 * tower.PatchDim, i), 4, 6)), tower);
            }
            case "NemotronVisionEncoder":
            {
                new NemotronSyntheticMmprojBuilder().Write(path);
                var tower = new NemotronVisionEncoder(path, lane.Allocator);
                tower.SetHostModel(model);
                int side = tower.ImageSize;
                return (i => Values(tower.Encode(Noise(tower.NumChannels * side * side, i), side, side)), tower);
            }
            case "NemotronAudioEncoder":
            {
                using JsonDocument json = NemotronAudioEncoderTests.ReadReference(8);
                NemotronAudioEncoderTests.WriteCompanion(path, json.RootElement.GetProperty("fixtures")[0], bf16: false, melBins: 8);
                var audio = new NemotronAudioEncoder(path, lane.Allocator, null);
                audio.SetHostModel(model);
                return (i => Values(audio.Encode(Noise(32 * 8, i), 32, 32)), audio);
            }
            case "SophonEar":
            {
                // Nine parts: a clip is heard in pieces of 30 s, and those in blocks of 8 s.
                using var files = new SophonSyntheticCompanion();
                using GgufFile file = SophonCompanion.Locate(files.Ear).OpenEar();
                SophonEar ear = SophonEar.Load(file, lane.Allocator, lane.Backend);
                ear.KnowsBlocks = false;
                return (i => ear.Encode(SophonSyntheticCompanion.Clip(62, i), model.YieldGpuComputeLock), ear);
            }
            default: throw new ArgumentOutOfRangeException(nameof(encoder), encoder, null);
        }
    }

    /// <summary>
    /// The case that hung, whole: eight requests with a picture each start at one moment, prepare their pictures on threads of
    /// their own under the model's GPU lock, as the server does, and one engine answers them. The lock is given away between the
    /// parts of every picture for long enough that another request takes it.
    /// </summary>
    [Theory]
    [MemberData(nameof(Backends))]
    public async Task EightRequestsWithAPictureEachAtOneMoment(BackendType backend)
    {
        const int requests = 8, reply = 4;
        string text = Path.Combine(_dir, "glimmer.gguf"), projector = Path.Combine(_dir, "glimmer-mmproj.gguf");
        new MuseGlimmerSyntheticModelBuilder
        {
            BlockCount = 4, SlidingWindow = 64, LogitScale = 0.19612f, Softcap = 20f, HeadScale = 3f, BlockOutputScale = 0.004f, ImageTokens = true,
        }.Write(text);
        MuseGlimmerVisionSynthetic.Write(projector, projection: MuseGlimmerSyntheticModelBuilder.Hidden, kernels: MuseGlimmerVisionSynthetic.PatchKernels.Release15);
        var model = (MuseGlimmerRuntimeModel)MuseGlimmerArchitecture.CreateRuntimeModel(text, backend);
        model.LoadVisionEncoder(projector);
        model.VisionTower.YieldPatches = 16;
        long moved = 0;
        model.GpuLockYieldedForTests = () =>
        {
            Interlocked.Increment(ref moved);
            Thread.Sleep(5);
        };
        var engine = new InferenceEngine(model, new SchedulerConfig
        {
            MaxNumBatchedTokens = 512, MaxNumRunningSequences = requests, NumBlocks = 512, BlockSize = 16, EnablePrefixCaching = false, StopRepetition = false,
        }, NullLogger.Instance);
        using var start = new Barrier(requests);
        string[] pictures = Enumerable.Range(0, requests).Select(Picture).ToArray();
        Task<int>[] served = Enumerable.Range(0, requests)
            .Select(i => Task.Factory.StartNew(() => Serve(i), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default).Unwrap()).ToArray();
        Task all = Task.WhenAll(served);
        // (What hangs is left behind, with its model and engine: disposing them would wait for the locks that are not given back.)
        for (long seen = -1; await Task.WhenAny(all, Task.Delay(Limit)) != all;)
            Assert.True(seen != (seen = Interlocked.Read(ref moved)), $"{served.Count(s => !s.IsCompleted)} of {requests} requests with a picture never end on {backend}");
        await all;
        Assert.All(served, s => Assert.Equal(reply, s.Result));
        Assert.True(model.VisionTower.LastParts > 1, "no picture was split");
        engine.Dispose();
        model.Dispose();

        async Task<int> Serve(int i)
        {
            string id = "picture-" + i;
            var history = new List<ChatMessage> { new() { Role = "user", Content = "Describe.", ImagePaths = new() { pictures[i] } } };
            List<int> prompt = [3, 4, 5, model.Tokenizer.LookupToken("<|patch|>"), 6, 7];
            start.SignalAndWait();
            GpuLockWaiters.Enter(model.GpuComputeLock);
            lock (model.GpuComputeLock)
            {
                GpuLockWaiters.Exit(model.GpuComputeLock);
                prompt = model.MultimodalInjector.ProcessPromptTokens(history, prompt, id);
            }
            try
            {
                var spans = model.MultimodalInjector.GetPreparedMediaSpans(id);
                Assert.True(Assert.Single(spans).End - spans[0].Start > 1, "the picture was not expanded");
                var request = new SequenceState(id, prompt, reply, 16, SamplingConfig.Greedy, mediaSpans: spans);
                await engine.SubmitRequest(request).Completion;
                Interlocked.Increment(ref moved);
                return request.OutputTokens.Count;
            }
            finally
            {
                model.MultimodalInjector.ClearPreparedPromptState(id);
            }
        }
    }

    public static TheoryData<BackendType> Backends() => new() { BackendType.Cpu, TestGates.PinnedGgmlBackend };

    /// <summary>A 168 x 112 picture of its own for every <paramref name="seed"/>: 96 patches.</summary>
    private string Picture(int seed)
    {
        const int width = 168, height = 112;
        var rgb = new byte[width * height * 3];
        new Random(seed).NextBytes(rgb);
        string path = Path.Combine(_dir, $"picture-{seed}.png");
        using var image = new ImageMagick.MagickImage(rgb, new ImageMagick.PixelReadSettings(width, height, ImageMagick.StorageType.Char, "RGB"));
        image.Write(path, ImageMagick.MagickFormat.Png);
        return path;
    }

    /// <summary>
    /// Every class of the model library that gives the GPU lock away is known here, and its encoder keeps the rule named for it:
    /// it pauses through SplitEncode.Pause (and is among <see cref="Encoders"/>), or it takes no lock at all, or it only takes
    /// one that is free, or it takes one for a part at a time (and is among them too). A new encoder, or a lock added to one of
    /// these, is noticed.
    /// </summary>
    [Fact]
    public void EveryEncoderThatGivesTheLockAwayKeepsARule()
    {
        MethodInfo yield = typeof(ModelBase).GetMethod(nameof(ModelBase.YieldGpuComputeLock));
        MethodInfo pause = typeof(SplitEncode).GetMethod(nameof(SplitEncode.Pause));
        var uses = new Dictionary<string, HashSet<MethodBase>>();
        foreach (Type type in typeof(ModelBase).Assembly.GetTypes())
        {
            Type outer = type;
            while (outer.DeclaringType != null) outer = outer.DeclaringType;   // (closures and state machines count for their class)
            if (!uses.TryGetValue(outer.Name, out HashSet<MethodBase> used)) uses[outer.Name] = used = new();
            foreach (MethodBase method in type.GetMembers(BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic
                | BindingFlags.DeclaredOnly).OfType<MethodBase>())
                used.UnionWith(Used(method));
        }

        Assert.Equal(Yielding.Keys.Order(), uses.Where(u => u.Value.Contains(yield)).Select(u => u.Key).Order());
        (string Encoder, Rule Rule)[] encoders = Yielding.Values.SelectMany(e => e).ToArray();
        Assert.Equal(encoders.Where(e => e.Rule == Rule.Pauses).Select(e => e.Encoder).Order(), uses.Where(u => u.Value.Contains(pause)).Select(u => u.Key).Order());
        string[] run = Encoders().Select(row => ((string)row[0]).Split(',')[0]).Distinct().ToArray();
        foreach ((string encoder, Rule rule) in encoders)
        {
            bool waits = Locks(nameof(Monitor.Enter)) || Locks(nameof(Lock.EnterScope)), tries = Locks(nameof(Monitor.TryEnter));
            output.WriteLine($"{encoder}: {rule}{(waits ? ", waits for a lock" : "")}{(tries ? ", tries one" : "")}{(run.Contains(encoder) ? "" : " (not run here)")}");
            if (rule is Rule.Pauses or Rule.PartByPart) Assert.Contains(encoder, run);
            if (rule == Rule.NoLock) Assert.False(waits || tries, $"{encoder} takes a lock now: it must not hold it while it gives the GPU lock away (SplitEncode.Pause)");
            if (rule == Rule.OwnStates) Assert.True(tries, $"{encoder} no longer tries its lock before it takes states of its own");

            bool Locks(string how) => uses[encoder].Any(m => (m.DeclaringType == typeof(Monitor) || m.DeclaringType == typeof(Lock)) && m.Name == how);
        }
    }

    private static readonly Dictionary<short, OpCode> s_opCodes = typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static)
        .Select(f => (OpCode)f.GetValue(null)).ToDictionary(o => o.Value);

    /// <summary>The methods <paramref name="method"/>'s code calls or makes a delegate of.</summary>
    private static IEnumerable<MethodBase> Used(MethodBase method)
    {
        byte[] il = method.GetMethodBody()?.GetILAsByteArray();
        for (int i = 0; il != null && i < il.Length;)
        {
            short value = il[i++];
            if (value == 0xFE) value = (short)(0xFE00 | il[i++]);
            OpCode code = s_opCodes[value];
            int at = i;
            i += code.OperandType switch
            {
                OperandType.InlineNone => 0,
                OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
                OperandType.InlineVar => 2,
                OperandType.InlineI8 or OperandType.InlineR => 8,
                OperandType.InlineSwitch => 4 + 4 * BitConverter.ToInt32(il, at),
                _ => 4,
            };
            if (code.OperandType != OperandType.InlineMethod) continue;
            MethodBase used = method.Module.ResolveMethod(BitConverter.ToInt32(il, at),
                method.DeclaringType.IsGenericType ? method.DeclaringType.GetGenericArguments() : null,
                method.IsGenericMethod ? method.GetGenericArguments() : null);
            if (used != null) yield return used;
        }
    }

    private static float[] Values(Tensor rows)
    {
        using (rows)
        {
            using Tensor contiguous = rows.IsContiguous() ? null : Ops.NewContiguous(rows);
            return (contiguous ?? rows).GetElementsAsFloat((int)rows.ElementCount());
        }
    }

    /// <summary>An input of its own for every <paramref name="seed"/>, in [-1, 1].</summary>
    private static float[] Noise(int count, int seed)
    {
        var random = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
    }

    /// <summary>A model whose GPU lock the encoders give away; it has no weights.</summary>
    private sealed class LockOwner(string path) : ModelBase(Empty(path), BackendType.Cpu)
    {
        private static string Empty(string path)
        {
            using var file = new BinaryWriter(File.Create(path));
            file.Write(0x46554747u);   // "GGUF", version 3, no tensors, no metadata
            file.Write(3u);
            file.Write(new byte[24]);
            return path;
        }

        protected override float[] ForwardCore(int[] tokens) => Array.Empty<float>();

        protected override void ResetKVCacheCore() { }
    }
}
