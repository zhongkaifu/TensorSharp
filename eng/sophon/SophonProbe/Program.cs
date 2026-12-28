// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Sophon-Realtime validation probe (TensorSharp side of eng/sophon's comparisons with the project's own code; outputs
// belong in ignored artifacts/):
//   ear    EAR BACKEND OUTDIR WAV... [--reps N]
//                                        each 16 kHz clip's rows as the thinker takes them, written as OUTDIR/NAME.rows.f32
//                                        (raw F32, [rows][width]) and its mel as NAME.mel.f32, with the encode's times
// BACKEND: ggml_metal | ggml_cpu | cpu | mlx | ggml_cuda | ggml_vulkan | cuda
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Backends;
using TensorSharp.Models.Sophon;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length < 1) return Usage();
switch (args[0])
{
    case "ear" when args.Length >= 5:
        return Ear(args[1], Backend(args[2]), args[3], args.Skip(4).ToArray());
    default:
        return Usage();
}

static BackendType Backend(string name) => name switch
{
    "ggml_metal" => BackendType.GgmlMetal, "ggml_cpu" => BackendType.GgmlCpu, "cpu" => BackendType.Cpu, "mlx" => BackendType.Mlx,
    "ggml_cuda" => BackendType.GgmlCuda, "ggml_vulkan" => BackendType.GgmlVulkan, "cuda" => BackendType.Cuda,
    _ => throw new ArgumentException("unknown backend " + name),
};

static int Usage()
{
    Console.Error.WriteLine("usage: SophonProbe ear EAR BACKEND OUTDIR WAV... [--reps N]");
    return 2;
}

static int Option(ref string[] args, string name, int fallback)
{
    int at = Array.IndexOf(args, name);
    if (at < 0) return fallback;
    int value = int.Parse(args[at + 1]);
    args = args.Where((_, i) => i != at && i != at + 1).ToArray();
    return value;
}

static void WriteFloats(string path, ReadOnlySpan<float> values)
{
    using var f = File.Create(path);
    f.Write(MemoryMarshal.AsBytes(values));
}

static int Ear(string earPath, BackendType backend, string outDir, string[] wavs)
{
    int reps = Option(ref wavs, "--reps", 5);
    Directory.CreateDirectory(outDir);
    BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
    SophonCompanion companion = SophonCompanion.Locate(earPath);
    var load = Stopwatch.StartNew();
    using GgufFile file = companion.OpenEar();
    using SophonEar ear = SophonEar.Load(file, session.Allocator, backend);
    Console.WriteLine($"ear: {ear.LayerCount} layers of {ear.Width}, {ear.Heads} heads, rows of {ear.OutputWidth}; loaded in {load.Elapsed.TotalMilliseconds:F0} ms");
    foreach (string wav in wavs)
    {
        float[] samples = AudioIO.Decode(wav, SophonEar.SampleRate, 1).Channels[0];
        string name = Path.GetFileNameWithoutExtension(wav);
        float[] mel = SophonEar.Features(samples, out int frames);
        WriteFloats(Path.Combine(outDir, name + ".mel.f32"), mel);
        float[] rows = ear.EncodeFeatures(mel, frames);
        WriteFloats(Path.Combine(outDir, name + ".rows.f32"), rows);
        var times = new List<double>();
        var melTimes = new List<double>();
        for (int i = 0; i < reps; i++)
        {
            var sw = Stopwatch.StartNew();
            mel = SophonEar.Features(samples, out frames);
            melTimes.Add(sw.Elapsed.TotalMilliseconds);
            sw.Restart();
            ear.EncodeFeatures(mel, frames);
            times.Add(sw.Elapsed.TotalMilliseconds);
        }
        times.Sort();
        melTimes.Sort();
        Console.WriteLine($"{name}: {samples.Length} samples, {frames} frames, {rows.Length / ear.OutputWidth} rows (counted {SophonEar.RowsOf(samples.Length)}); " +
            (reps > 0 ? $"mel {melTimes[reps / 2]:F1} ms, encode median {times[reps / 2]:F1} ms (min {times[0]:F1}, max {times[^1]:F1})" : ""));
    }
    ear.Dispose();
    session.Release();
    return 0;
}
