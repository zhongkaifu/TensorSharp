// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Sophon-Realtime validation probe (TensorSharp side of eng/sophon's comparisons with the project's own code; outputs
// belong in ignored artifacts/):
//   ear    EAR BACKEND OUTDIR WAV... [--reps N]
//                                        each 16 kHz clip's rows as the thinker takes them, written as OUTDIR/NAME.rows.f32
//                                        (raw F32, [rows][width]) and its mel as NAME.mel.f32, with the encode's times
//   codec  EAR BACKEND REFDIR NAME... [--chunk N] [--f16] [--reps N]
//                                        the codec found from EAR over REFDIR/NAME.codes.npy (I32 [frames][16]): at once and N
//                                        frames a call, against the project's own samples in NAME.wav.npy
//   predictor EAR BACKEND REFDIR NAME... [--batch N] [--q8] [--noise SEED]
//                                        the talker's code predictor over REFDIR/NAME.hidden.npy and the captured first codes, N
//                                        frames a call: how many greedy codes are the project's (NAME.codes.npy), and the times
//   talker EAR BACKEND REFDIR NAME... [--batch N] [--q8]
//                                        the talker's decoder over the captured prompts and codes (teacher forced), N copies of the
//                                        reply a step: its hidden rows and logits against NAME.hidden.npy and NAME.logits.npy, how
//                                        often its greedy choice of the first code is the captured one's, and the times
//   speak  THINKER EAR BACKEND CASES.json [--ref REFDIR] [--wavs DIR] [--temperature T] [--seed N] [--batch N] [--staggered]
//          [--dribble MS] [--bf16] [--out DIR]
//                                        texts spoken by the talker, the code predictor and the codec together, as a reply is
//                                        (SophonSpeaker; THINKER gives the tokenizer): greedily (T 0, the default) against the
//                                        project's codes in REFDIR/NAME.codes.npy and samples in DIR/NAME.wav.npy, N copies at a
//                                        time (each must be the same), the text whole or a token every MS milliseconds;
//                                        with the time to the first samples and the speed. --out writes NAME.wav and the
//                                        manifest eng/lfm3/speech-whisper.py scores. CASES: [{"name", "text", "lang", "voice"}]
//   turns  THINKER EAR BACKEND REF.json WAVDIR [--reps N]
//                                        whether the user has finished speaking, asked on the engine as a live conversation asks it,
//                                        over the clips WAVDIR/NAME.wav cut where REF.json says, against the project's own answers
//                                        there: [{"name", "lang", "samples", "said", "p": [finished, unfinished, back-channel,
//                                        hesitating]}]; how many decisions differ at each threshold it is used with, and the times
//   context THINKER EAR BACKEND CONTEXTS.json CLIPDIR [--only NAME,...] [--new N] [--force REF.json] [--out OUT.json]
//                                        whole conversations {NAME: [{"role", "content", "audios": [path]}]} (a clip is looked up
//                                        by its file name in CLIPDIR) answered greedily by the thinker, with the probabilities of the
//                                        first token; --force follows the reply tokens of REF.json (what `reference.py context`
//                                        wrote for them) and prints how likely each was here and there, and the largest difference.
//                                        Sophon-Realtime v2's conversations (`reference.py thoughts`) are {"messages", "opening",
//                                        "follow"}: the model thinks, and its turn begins with "opening"; how often its first choice is
//                                        the reference's is told as well
//   hear   MODEL MMPROJ BACKEND WAVDIR|WAV... [--every SECONDS] [--out OUT.json]
//                                        a model that writes down what it hears (LFM3-Omni): the likeliest words in each clip, whose
//                                        language is not told, what it writes without asking for one, and the times of both
//   voice  EAR BACKEND OUTDIR WAV... [--reps N]
//                                        the voice in each recording, as the talker takes it: the features and the
//                                        vector, as OUTDIR/NAME.voicemel.f32 and NAME.voice.f32, with the times; against `reference.py
//                                        voice`'s where OUTDIR has them (NAME.voicemel.npy, NAME.voice.npy)
//   picture EAR BACKEND OUTDIR IMAGE... [--reps N]
//                                        each picture's rows as the thinker of Sophon-Realtime v2 takes them, as OUTDIR/NAME.seen.f32, with
//                                        the times; against `reference.py picture`'s where OUTDIR has them (NAME.pixels.npy, NAME.seen.npy)
// BACKEND: ggml_metal | ggml_cpu | cpu | mlx | ggml_cuda | ggml_vulkan | cuda
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Backends;
using TensorSharp.Models.Lfm3;
using TensorSharp.Models.Sophon;
using TensorSharp.Models.Video;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Realtime;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length < 1) return Usage();
// Metal's device asserts at the program's end that none of its buffers is left, and ggml keeps some to use again.
AppDomain.CurrentDomain.ProcessExit += (_, _) => { if (TensorSharp.GGML.GgmlBasicOps.IsNativeLibraryLoaded) TensorSharp.GGML.GgmlBasicOps.Shutdown(); };
switch (args[0])
{
    case "ear" when args.Length >= 5:
        return Ear(args[1], Backend(args[2]), args[3], args.Skip(4).ToArray());
    case "codec" when args.Length >= 5:
        return Codec(args[1], Backend(args[2]), args[3], args.Skip(4).ToArray());
    case "predictor" when args.Length >= 5:
        return Predictor(args[1], Backend(args[2]), args[3], args.Skip(4).ToArray());
    case "talker" when args.Length >= 5:
        return Talker(args[1], Backend(args[2]), args[3], args.Skip(4).ToArray());
    case "speak" when args.Length >= 5:
        return Speak(args[1], args[2], Backend(args[3]), args[4], args.Skip(5).ToArray());
    case "turns" when args.Length >= 6:
        return Turns(args[1], args[2], args[3], args[4], args[5], args.Skip(6).ToArray());
    case "context" when args.Length >= 6:
        return Context(args[1], args[2], args[3], args[4], args[5], args.Skip(6).ToArray());
    case "hear" when args.Length >= 5:
        return Hear(args[1], args[2], args[3], args.Skip(4).ToArray());
    case "picture" when args.Length >= 5:
        return Picture(args[1], Backend(args[2]), args[3], args.Skip(4).ToArray());
    case "voice" when args.Length >= 5:
        return Voice(args[1], Backend(args[2]), args[3], args.Skip(4).ToArray());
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
    Console.Error.WriteLine("usage: SophonProbe ear EAR BACKEND OUTDIR WAV... [--reps N]\n       SophonProbe codec EAR BACKEND REFDIR NAME... [--chunk N] [--f16] [--reps N]\n" +
        "       SophonProbe predictor EAR BACKEND REFDIR NAME... [--batch N] [--q8] [--noise SEED]\n" +
        "       SophonProbe talker EAR BACKEND REFDIR NAME... [--batch N] [--q8]\n" +
        "       SophonProbe speak THINKER EAR BACKEND CASES.json [--ref REFDIR] [--wavs DIR] [--temperature T] [--seed N] [--batch N] [--staggered] [--dribble MS] [--bf16] [--out DIR]\n" +
        "       SophonProbe turns THINKER EAR BACKEND REF.json WAVDIR [--reps N]\n" +
        "       SophonProbe context THINKER EAR BACKEND CONTEXTS.json CLIPDIR [--only NAME,...] [--new N] [--force REF.json] [--out OUT.json]\n" +
        "       SophonProbe hear MODEL MMPROJ BACKEND WAVDIR|WAV... [--every SECONDS] [--out OUT.json]\n" +
        "       SophonProbe voice EAR BACKEND OUTDIR WAV... [--reps N]\n       SophonProbe picture EAR BACKEND OUTDIR IMAGE... [--reps N]");
    return 2;
}

static int Option(ref string[] args, string name, int fallback) => Text(ref args, name) is { } value ? int.Parse(value) : fallback;

static string? Text(ref string[] args, string name)
{
    int at = Array.IndexOf(args, name);
    if (at < 0) return null;
    string value = args[at + 1];
    args = args.Where((_, i) => i != at && i != at + 1).ToArray();
    return value;
}

static bool Flag(ref string[] args, string name)
{
    int at = Array.IndexOf(args, name);
    if (at >= 0) args = args.Where((_, i) => i != at).ToArray();
    return at >= 0;
}

/// The values of a little-endian .npy of T, C order.
static T[] ReadNpy<T>(string path, string type) where T : struct
{
    byte[] file = File.ReadAllBytes(path);
    int data = file[6] >= 2 ? 12 + BitConverter.ToInt32(file, 8) : 10 + BitConverter.ToUInt16(file, 8);
    string header = System.Text.Encoding.ASCII.GetString(file, 0, data);
    if (!header.Contains($"'{type}'") || header.Contains("'fortran_order': True")) throw new InvalidDataException($"{path}: {header}");
    return MemoryMarshal.Cast<byte, T>(file.AsSpan(data)).ToArray();
}

/// Signal over difference in decibels, and the largest difference.
static string Against(ReadOnlySpan<float> reference, ReadOnlySpan<float> values)
{
    if (reference.Length != values.Length) return $"LENGTH {values.Length} != {reference.Length}";
    double signal = 0, noise = 0, most = 0;
    for (int i = 0; i < reference.Length; i++)
    {
        double d = (double)values[i] - reference[i];
        signal += (double)reference[i] * reference[i];
        noise += d * d;
        most = Math.Max(most, Math.Abs(d));
    }
    return $"SNR {10 * Math.Log10(signal / Math.Max(noise, 1e-30)):F1} dB, max |d| {most:E2}";
}

static string Median(List<double> times)
{
    times.Sort();
    return times.Count == 0 ? "-" : $"{times[times.Count / 2]:F2} ms (min {times[0]:F2}, p95 {times[(int)(times.Count * 0.95)]:F2})";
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
    ear.KnowsBlocks = false;   // (every run is measured)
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

static int Picture(string earPath, BackendType backend, string outDir, string[] images)
{
    int reps = Option(ref images, "--reps", 3);
    Directory.CreateDirectory(outDir);
    BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
    SophonCompanion companion = SophonCompanion.Locate(earPath);
    var load = Stopwatch.StartNew();
    QwenVLVisionTower tower = companion.PicturesPath == null ? throw new FileNotFoundException("no vision/visual.safetensors beside the ear")
        : QwenVLVisionTower.FromView(companion.OpenPictures(), session.Allocator, backend);
    Console.WriteLine($"picture encoder loaded in {load.Elapsed.TotalMilliseconds:F0} ms");
    var processor = new Qwen35ImageProcessor(tower.PatchSize, tower.SpatialMergeSize);
    foreach (string image in images)
    {
        string name = Path.GetFileNameWithoutExtension(image), at = Path.Combine(outDir, name);
        (float[] pixels, int height, int width) = processor.ProcessImage(image);
        float[] rows;
        using (Tensor seen = tower.Encode(pixels, height, width)) rows = seen.GetElementsAsFloat((int)seen.ElementCount());
        WriteFloats(at + ".seen.f32", rows);
        var times = new List<double>();
        for (int i = 0; i < reps; i++)
        {
            var sw = Stopwatch.StartNew();
            using Tensor seen = tower.Encode(pixels, height, width);
            seen.GetElementsAsFloat(1);
            times.Add(sw.Elapsed.TotalMilliseconds);
        }
        string against = "";
        if (File.Exists(at + ".seen.npy"))
        {
            against = $"; pixels {Against(ReadNpy<float>(at + ".pixels.npy", "<f4"), pixels)}; rows {Against(ReadNpy<float>(at + ".seen.npy", "<f4"), rows)}";
        }
        Console.WriteLine($"{name}: {width}x{height}, {rows.Length / tower.ProjectionDim} rows, {Median(times)}{against}");
    }
    tower.Dispose();
    session.Release();
    return 0;
}

static int Voice(string earPath, BackendType backend, string outDir, string[] wavs)
{
    int reps = Option(ref wavs, "--reps", 3);
    Directory.CreateDirectory(outDir);
    BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
    using GgufFile file = SophonCompanion.Locate(earPath).OpenTalker();
    var load = Stopwatch.StartNew();
    SophonVoiceEncoder encoder = SophonVoiceEncoder.Load(file, session.Allocator, backend);
    Console.WriteLine($"voice encoder loaded in {load.Elapsed.TotalMilliseconds:F0} ms");
    foreach (string wav in wavs)
    {
        string name = Path.GetFileNameWithoutExtension(wav), at = Path.Combine(outDir, name);
        float[] samples = Lfm3AudioPreprocessor.ToMono(AudioIO.Decode(wav), SophonVoiceEncoder.SampleRate);
        samples = samples[..Math.Min(samples.Length, (int)(SophonRealtime.MostSampleSeconds * SophonVoiceEncoder.SampleRate))];
        float[] mel = SophonVoiceEncoder.Features(samples, out int frames), voice = encoder.Encode(samples);
        WriteFloats(at + ".voicemel.f32", mel);
        WriteFloats(at + ".voice.f32", voice);
        var times = new List<double>();
        for (int i = 0; i < reps; i++)
        {
            var sw = Stopwatch.StartNew();
            encoder.Encode(samples);
            times.Add(sw.Elapsed.TotalMilliseconds);
        }
        string against = "";
        if (File.Exists(at + ".voice.npy"))
        {
            against = $"; features {Against(ReadNpy<float>(at + ".voicemel.npy", "<f4"), mel)}; voice {Against(ReadNpy<float>(at + ".voice.npy", "<f4"), voice)}";
        }
        Console.WriteLine($"{name}: {samples.Length} samples, {frames} frames, {Median(times)}{against}");
    }
    encoder.Dispose();
    session.Release();
    return 0;
}

static int Codec(string earPath, BackendType backend, string reference, string[] names)
{
    int chunk = Option(ref names, "--chunk", 1), reps = Option(ref names, "--reps", 2);
    bool half = Flag(ref names, "--f16");
    const int Codes = SophonCodecDecoder.Codebooks;
    BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
    var load = Stopwatch.StartNew();
    using GgufFile file = SophonCompanion.Locate(earPath).OpenCodec();
    SophonCodecDecoder codec = SophonCodecDecoder.Load(file, session.Allocator, backend, half);
    Console.WriteLine($"codec: {codec.Layers} layers, rates {string.Join("x", codec.Rates)}, {codec.Weights.BoundBytes / 1048576.0:F0} MiB; loaded in {load.Elapsed.TotalMilliseconds:F0} ms");
    foreach (string name in names)
    {
        int[] codes = ReadNpy<int>(Path.Combine(reference, name + ".codes.npy"), "<i4");
        float[] expected = ReadNpy<float>(Path.Combine(reference, name + ".wav.npy"), "<f4");
        SophonCodecStream stream = codec.Rent();
        var whole = new List<float>();
        stream.Decode(codes, whole);
        codec.Return(stream);
        Console.WriteLine($"{name}: {codes.Length / Codes} frames at once: {Against(expected, CollectionsMarshal.AsSpan(whole))}");
        var times = new List<double>();
        var pieces = new List<float>();
        for (int r = 0; r < reps; r++)
        {
            stream = codec.Rent();
            pieces.Clear();
            for (int at = 0; at < codes.Length; at += chunk * Codes)
            {
                var sw = Stopwatch.StartNew();
                stream.Decode(codes.AsSpan(at, Math.Min(chunk * Codes, codes.Length - at)), pieces);
                if (r > 0) times.Add(sw.Elapsed.TotalMilliseconds);
            }
            if (r == reps - 1)
                Console.WriteLine($"{name}: {chunk} a call: {Against(expected, CollectionsMarshal.AsSpan(pieces))}; {Median(times)} a call, " +
                    $"{stream.Graph.LastNodeCount} nodes, {stream.Graph.Builds} builds, {stream.Graph.Replays} replays");
            codec.Return(stream);
        }
    }
    codec.Dispose();
    session.Release();
    return 0;
}

static int Predictor(string earPath, BackendType backend, string reference, string[] names)
{
    int batch = Option(ref names, "--batch", 1), seed = Option(ref names, "--noise", -1);
    bool q8 = Flag(ref names, "--q8");
    const int Steps = SophonCodePredictor.Steps;
    BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
    var load = Stopwatch.StartNew();
    using GgufFile file = SophonCompanion.Locate(earPath).OpenTalker();
    SophonCodePredictor predictor = SophonCodePredictor.Load(file, session.Allocator, backend, q8);
    Console.WriteLine($"code predictor: {predictor.Weights.BoundBytes / 1048576.0:F0} MiB; loaded in {load.Elapsed.TotalMilliseconds:F0} ms");
    foreach (string name in names)
    {
        int[] codes = ReadNpy<int>(Path.Combine(reference, name + ".codes.npy"), "<i4");
        float[] hidden = ReadNpy<float>(Path.Combine(reference, name + ".hidden.npy"), "<f4");
        int frames = codes.Length / 16, width = predictor.HiddenSize, same = 0, whole = 0, total = 0;
        // The captured logits (the first 16 frames'): each step's error while the frame's codes still agree.
        float[] expected = ReadNpy<float>(Path.Combine(reference, name + ".plogits.npy"), "<f4");
        double worst = 0;
        for (int f = 0; f < Math.Min(16, frames); f++)
        {
            var made = new int[Steps];
            var logits = new float[Steps][];
            predictor.Predict(hidden.AsSpan(f * width, width).ToArray(), new[] { codes[f * 16] }, 1, null, made, logits);
            for (int s = 0; s < Steps && (s == 0 || made[s - 1] == codes[f * 16 + s]); s++)
            {
                double most = 0;
                for (int i = 0; i < 2048; i++) most = Math.Max(most, Math.Abs(logits[s][i] - expected[(f * Steps + s) * 2048 + i]));
                worst = Math.Max(worst, most);
                if (f == 0 && s < 3) Console.WriteLine($"  frame 0 step {s}: code {made[s]} (the project's {codes[1 + s]}), logits within {most:E2}");
            }
        }
        Console.WriteLine($"{name}: logits within {worst:E2} of the project's");
        var times = new List<double>();
        var random = seed >= 0 ? new Random(seed) : null;
        for (int at = 0; at + batch <= frames; at += batch)
        {
            var first = new int[batch];
            for (int i = 0; i < batch; i++) first[i] = codes[(at + i) * 16];
            float[]? noise = random == null ? null : new float[batch * SophonCodePredictor.NoisePerFrame];
            if (noise != null) for (int i = 0; i < noise.Length; i++) noise[i] = 0.7f * (float)-Math.Log(-Math.Log(1 - random!.NextDouble() * (1 - 1e-12)));
            var made = new int[batch * Steps];
            var sw = Stopwatch.StartNew();
            predictor.Predict(hidden.AsSpan(at * width, batch * width).ToArray(), first, batch, noise, made);
            times.Add(sw.Elapsed.TotalMilliseconds);
            for (int i = 0; i < batch; i++)
            {
                int equal = 0;
                for (int c = 0; c < Steps; c++) equal += made[i * Steps + c] == codes[(at + i) * 16 + 1 + c] ? 1 : 0;
                same += equal;
                whole += equal == Steps ? 1 : 0;
                total++;
            }
        }
        times.RemoveAt(0);
        Console.WriteLine($"{name}: {total} frames, {batch} a call: {same}/{total * Steps} codes ({100.0 * same / (total * Steps):F1}%) and {whole} whole frames as the project's; " +
            $"{Median(times)} a call, {predictor.Graph.LastNodeCount} nodes, {predictor.Graph.Builds} builds");
    }
    predictor.Dispose();
    session.Release();
    return 0;
}

/// A voice's row for a language: a file's (the 4B), or one of the talker's codes (the 29B).
static float[] VoiceRow(SophonCompanion companion, SophonCodePredictor predictor, string voice, string language, int width)
{
    if (companion.Voices.ContainsKey($"{voice}_{language}")) return companion.ReadVoice($"{voice}_{language}", width);
    var row = new float[width];
    predictor.AddFirst(SophonRelease.V2.Voices[voice], row);
    return row;
}

static int Talker(string earPath, BackendType backend, string reference, string[] names)
{
    int batch = Option(ref names, "--batch", 1);
    bool q8 = Flag(ref names, "--q8");
    BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
    SophonCompanion companion = SophonCompanion.Locate(earPath);
    var load = Stopwatch.StartNew();
    SophonTalkerModel talker = ModelBase.ConstructOnSession(session, () => new SophonTalkerModel(companion.TalkerPath, companion.OpenTalker(), backend, q8), new object());
    using GgufFile file = companion.OpenTalker();
    using SophonTextRows text = SophonTextRows.Load(file, session.Allocator, backend);
    SophonCodePredictor predictor = SophonCodePredictor.Load(file, session.Allocator, backend, q8);
    Console.WriteLine($"talker: loaded in {load.Elapsed.TotalMilliseconds:F0} ms");
    int width = talker.Config.HiddenSize, vocab = talker.Config.VocabSize;
    foreach (string name in names)
    {
        using var info = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(Path.Combine(reference, name + ".json")));
        int[] ids = info.RootElement.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
        int[] codes = ReadNpy<int>(Path.Combine(reference, name + ".codes.npy"), "<i4");
        float[] prompt = ReadNpy<float>(Path.Combine(reference, name + ".prompt.npy"), "<f4"), expectedHidden = ReadNpy<float>(Path.Combine(reference, name + ".hidden.npy"), "<f4"),
            expectedLogits = ReadNpy<float>(Path.Combine(reference, name + ".logits.npy"), "<f4");
        float[][] rows = text.Rows(ids.Append(SophonCodes.TextEos).Append(SophonCodes.TextPad).ToArray());
        string voice = info.RootElement.TryGetProperty("voice", out var v) ? v.GetString()! : "chelsie", language = info.RootElement.GetProperty("lang").GetString()!;
        var speaker = new SophonSpeaker(talker, text, predictor, null, null, new object());
        Console.WriteLine($"{name}: the prompt: {Against(prompt, speaker.Prompt(rows[0], l => VoiceRow(companion, predictor, voice, l, width), language))}");
        string[] requests = Enumerable.Range(0, batch).Select(i => $"{name}-{i}").ToArray();
        var hidden = requests.Select(_ => new float[width]).ToArray();
        var logits = new float[batch][];
        int frames = codes.Length / 16, position = prompt.Length / width;
        var prefill = new List<double>();
        for (int r = 0; r < batch; r++)
        {
            var sw = Stopwatch.StartNew();
            talker.EnsureSequenceSlot(requests[r], position + frames);
            logits[r] = talker.Prefill(requests[r], prompt, hidden[r]);
            prefill.Add(sw.Elapsed.TotalMilliseconds);
        }
        var times = new List<double>();
        double worstHidden = 1, worstLogits = 0, sumHidden = 0;
        int same = 0, compared = 0;
        var seen = new List<int>();
        var greedy = new TokenSampler(SophonCodes.Sampling(0f, 0));
        for (int f = 0; f < frames; f++)
        {
            for (int r = 0; r < batch; r++)
            {
                double dot = 0, a = 0, b = 0;
                for (int i = 0; i < width; i++) { double x = hidden[r][i], y = expectedHidden[f * width + i]; dot += x * y; a += x * x; b += y * y; }
                double cosine = dot / Math.Sqrt(a * b);
                worstHidden = Math.Min(worstHidden, cosine);
                sumHidden += cosine;
                if (f < expectedLogits.Length / vocab)
                    for (int i = 1; i < 2048; i++) worstLogits = Math.Max(worstLogits, Math.Abs(logits[r][i] - expectedLogits[f * vocab + i]));
                compared++;
                SophonCodes.Allow(logits[r], f, mayEnd: f >= ids.Length - 1);
                same += greedy.Sample(logits[r], seen) == codes[f * 16] ? 1 : 0;
            }
            seen.Add(codes[f * 16]);
            var row = (float[])rows[Math.Min(f + 1, ids.Length + 1)].Clone();
            predictor.AddFrame(codes.AsSpan(f * 16, 16), row);
            var made = new float[batch][];
            var sw = Stopwatch.StartNew();
            if (!talker.TryForwardUnifiedRows(requests, requests.Select(_ => new[] { 0 }).ToArray(), requests.Select(_ => position + f).ToArray(),
                    requests.Select(_ => row).ToArray(), requests.Select(_ => true).ToArray(), made, hidden))
                throw new InvalidOperationException("the talker declined a step");
            times.Add(sw.Elapsed.TotalMilliseconds);
            logits = made;
        }
        foreach (string request in requests) talker.OnSequenceReleased(request);
        times.RemoveRange(0, Math.Min(2, times.Count));
        Console.WriteLine($"{name}: {frames} frames x {batch}: hidden rows' cosine {sumHidden / compared:F6} (least {worstHidden:F6}), logits within {worstLogits:E2}, " +
            $"{same}/{compared} first codes as the project's; prompt {Median(prefill)}, {Median(times)} a step");
    }
    talker.Dispose();
    predictor.Dispose();
    session.Release();
    return 0;
}

static int Speak(string thinker, string earPath, BackendType backend, string casesPath, string[] options)
{
    string? reference = Text(ref options, "--ref"), wavs = Text(ref options, "--wavs"), outDir = Text(ref options, "--out");
    float temperature = float.Parse(Text(ref options, "--temperature") ?? "0");
    int batch = Option(ref options, "--batch", 1), seed = Option(ref options, "--seed", 1), dribble = Option(ref options, "--dribble", 0);
    bool staggered = Flag(ref options, "--staggered"), bf16 = Flag(ref options, "--bf16");
    if (options.Length > 0) return Usage();
    if (outDir != null) Directory.CreateDirectory(outDir);
    BackendSession session = BackendSessions.Create(BackendSessionRequest.Single(backend));
    SophonCompanion companion = SophonCompanion.Locate(earPath);
    ITokenizer tokenizer;
    bool second = companion.VocabularyPath != null;   // (the 29B's talker has a vocabulary of its own)
    if (second) tokenizer = BpeVocabularyFiles.Read(companion.VocabularyPath!, companion.MergesPath!);
    else using (var gguf = new GgufFile(thinker)) tokenizer = ModelBase.CreateTokenizerFromGguf(gguf);
    var gpu = new object();
    var load = Stopwatch.StartNew();
    using GgufFile file = companion.OpenTalker();
    SophonTalkerModel talker = ModelBase.ConstructOnSession(session, () => new SophonTalkerModel(companion.TalkerPath, companion.OpenTalker(), backend, asQ8: !bf16), gpu);
    SophonCodecDecoder codec;
    using (GgufFile codecFile = companion.OpenCodec()) codec = SophonCodecDecoder.Load(codecFile, session.Allocator, backend, asF16: backend != BackendType.Cpu);
    SophonCodePredictor predictor = SophonCodePredictor.Load(file, session.Allocator, backend, asQ8: false);
    var speaker = new SophonSpeaker(talker, SophonTextRows.Load(file, session.Allocator, backend), predictor, codec, tokenizer, gpu,
        segments: (second ? SophonRelease.V2 : SophonRelease.Flash).Segments);
    int width = talker.Config.HiddenSize;
    double loaded = load.Elapsed.TotalMilliseconds;
    load.Restart();
    lock (gpu) speaker.WarmUp(l => VoiceRow(companion, predictor, "chelsie", l, width));
    Console.WriteLine($"speaker: loaded in {loaded:F0} ms, warmed up in {load.Elapsed.TotalMilliseconds:F0} ms");
    bool good = true;
    var manifest = new List<string>();
    using var cases = System.Text.Json.JsonDocument.Parse(File.ReadAllBytes(casesPath));
    foreach (var c in cases.RootElement.EnumerateArray())
    {
        string name = c.GetProperty("name").GetString()!, text = c.GetProperty("text").GetString()!, language = c.GetProperty("lang").GetString()!;
        string voice = c.TryGetProperty("voice", out var v) ? v.GetString()! : "chelsie";
        var clock = Stopwatch.StartNew();
        long rounds = speaker.Rounds;
        var replies = Enumerable.Range(0, batch).Select(i => Task.Factory.StartNew(() =>
        {
            if (staggered) Thread.Sleep(170 * i);
            double began = clock.Elapsed.TotalMilliseconds, first = 0;
            using ISpokenText reply = speaker.Speak(new SophonSpeaker.Style
            {
                Voice = l => { lock (gpu) return VoiceRow(companion, predictor, voice, l, width); }, Language = language, Temperature = temperature, Seed = seed,
            });
            if (dribble == 0) reply.Append(text);
            else
                _ = Task.Run(() =>
                {
                    List<int> ids = tokenizer.Encode(text, addSpecial: false);
                    for (int n = 1, given = 0; n <= ids.Count; n++)
                    {
                        Thread.Sleep(dribble);
                        string whole = tokenizer.Decode(ids.GetRange(0, n));
                        if (whole.EndsWith('\uFFFD')) continue;
                        reply.Append(whole[given..]);
                        given = whole.Length;
                    }
                    reply.Complete();
                });
            if (dribble == 0) reply.Complete();
            var samples = new List<float>();
            while (reply.Audio.WaitToReadAsync().AsTask().GetAwaiter().GetResult())
                while (reply.Audio.TryRead(out float[]? chunk))
                {
                    if (samples.Count == 0) first = clock.Elapsed.TotalMilliseconds - began;
                    samples.AddRange(chunk);
                }
            return (Frames: reply.Frames, Samples: samples.ToArray(), First: first, Total: clock.Elapsed.TotalMilliseconds - began);
        }, TaskCreationOptions.LongRunning)).ToArray();
        Task.WaitAll(replies);
        double wall = clock.Elapsed.TotalSeconds;
        var made = replies[0].Result;
        double seconds = made.Samples.Length / (double)SophonCodecDecoder.SampleRate;
        string line = $"{name}: {made.Frames.Count} frames, {seconds:F2} s of speech, first samples after {string.Join("/", replies.Select(r => r.Result.First.ToString("F0")))} ms, " +
            $"{batch * seconds / wall:F1}x real time, {speaker.Rounds - rounds} rounds";
        int alike = replies.Count(r => r.Result.Frames.Count == made.Frames.Count && r.Result.Frames.Zip(made.Frames).All(f => f.First.AsSpan().SequenceEqual(f.Second)));
        if (batch > 1) line += $"; {alike}/{batch} alike";
        if (reference != null)
        {
            int[] codes = ReadNpy<int>(Path.Combine(reference, name + ".codes.npy"), "<i4");
            int[] mine = made.Frames.SelectMany(f => f).ToArray();
            int prefix = 0, frames = Math.Min(mine.Length, codes.Length) / 16;
            while (prefix < frames && mine.AsSpan(prefix * 16, 16).SequenceEqual(codes.AsSpan(prefix * 16, 16))) prefix++;
            bool same = mine.AsSpan().SequenceEqual(codes);
            line += same ? "; the project's codes" : $"; DIFFERS from the project's codes at frame {prefix} (it has {codes.Length / 16})";
            good &= same;
            if (same && wavs != null) line += ", samples " + Against(ReadNpy<float>(Path.Combine(wavs, name + ".wav.npy"), "<f4"), made.Samples);
        }
        good &= alike == batch;
        Console.WriteLine(line);
        if (outDir == null) continue;
        File.WriteAllBytes(Path.Combine(outDir, name + ".wav"), Lfm3SpeechAudio.Wav(made.Samples, SophonCodecDecoder.SampleRate));
        manifest.Add($"{name}\t{language}\t{name}.wav\t{text}");
    }
    if (outDir != null) File.WriteAllLines(Path.Combine(outDir, "manifest.tsv"), manifest);
    lock (gpu) speaker.Dispose();
    session.Release();
    return reference == null || good ? 0 : 1;
}

static int Context(string thinkerPath, string earPath, string backend, string contextsPath, string clips, string[] options)
{
    int limit = Option(ref options, "--new", 48);
    string? only = Text(ref options, "--only"), force = Text(ref options, "--force"), save = Text(ref options, "--out");
    if (options.Length > 0) return Usage();
    using var service = new ModelService();
    service.LoadModel(thinkerPath, earPath, backend);
    ModelBase model = service.Model;
    TensorSharp.Runtime.Scheduling.InferenceEngine engine = service.EngineHost.TryGetEngine();
    var renderer = new KVCachePromptRenderer(new GgufPromptRenderer());
    using var contexts = System.Text.Json.JsonDocument.Parse(File.ReadAllText(contextsPath));
    using var reference = force == null ? null : System.Text.Json.JsonDocument.Parse(File.ReadAllText(force));
    var saved = new Dictionary<string, object>();
    int tokens = 0, choices = 0, alike = 0, bests = 0;
    double surprise = 0, their = 0, apart = 0;
    foreach (System.Text.Json.JsonProperty context in contexts.RootElement.EnumerateObject())
    {
        if (only != null && !only.Split(',').Contains(context.Name)) continue;
        var messages = new List<ChatMessage>();
        bool thinks = context.Value.ValueKind == System.Text.Json.JsonValueKind.Object;
        foreach (System.Text.Json.JsonElement m in (thinks ? context.Value.GetProperty("messages") : context.Value).EnumerateArray())
        {
            var message = new ChatMessage { Role = m.GetProperty("role").GetString()!, Content = m.GetProperty("content").GetString() ?? "" };
            if (m.TryGetProperty("audios", out System.Text.Json.JsonElement audios) && audios.GetArrayLength() > 0)
                message.AudioPaths = audios.EnumerateArray().Select(a => Path.Combine(clips, Path.GetFileName(a.GetString()!))).ToList();
            messages.Add(message);
        }
        int[]? followed = null, best = null;
        double[]? theirs = null;
        if (reference != null && reference.RootElement.TryGetProperty(context.Name, out System.Text.Json.JsonElement known))
        {
            followed = known.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32()).ToArray();
            theirs = known.GetProperty("p").EnumerateArray().Select(i => i.GetDouble()).ToArray();
            if (known.TryGetProperty("best", out System.Text.Json.JsonElement choice)) best = choice.EnumerateArray().Select(i => i.GetInt32()).ToArray();
        }
        else if (thinks && reference != null) continue;
        string id = "context-" + context.Name;
        List<int> prompt = renderer.RenderToTokens(model.Tokenizer, model.Config.ChatTemplate, messages, model.Config.Architecture,
            addGenerationPrompt: true, tools: null, enableThinking: thinks);
        lock (model.GpuComputeLock)
            prompt = model.MultimodalInjector.ProcessPromptTokens(messages, prompt, id, null, default);
        int asked = prompt.Count;
        if (thinks && context.Value.GetProperty("opening").GetString() is { Length: > 0 } opening) prompt = prompt.Concat(model.Tokenizer.Encode(opening, addSpecial: false)).ToList();
        if (thinks && reference != null && reference.RootElement.GetProperty(context.Name).GetProperty("prompt_tokens").GetInt32() is int expected && expected != asked)
            Console.WriteLine($"{context.Name}: {asked} PROMPT TOKENS HERE, {expected} THERE");
        int most = followed?.Length ?? limit;
        using var driver = new FollowingDriver(followed, most, model.Tokenizer.EosTokenIds);
        var sequence = new TensorSharp.Runtime.Scheduling.SequenceState(id, prompt, most + 1, engine.PoolStats.blockSize, SamplingConfig.Greedy,
            mediaSpans: model.MultimodalInjector.GetPreparedMediaSpans(id), cacheBreakpoints: Array.Empty<int>()) { StepDriver = driver };
        engine.SubmitRequest(sequence, default).Completion.GetAwaiter().GetResult();
        model.MultimodalInjector.ClearPreparedPromptState(id);
        string text = model.Tokenizer.Decode(driver.Tokens);
        if (best != null)
        {
            int same = driver.Choices.Zip(best).Count(pair => pair.First == pair.Second);
            (alike, bests, apart) = (alike + same, bests + best.Length, apart + driver.P.Zip(theirs!).Sum(pair => Math.Abs(pair.First - pair.Second)));
            Console.WriteLine($"{context.Name}: {prompt.Count} prompt tokens, {best.Length} followed, first choices alike {same}, " +
                $"{driver.P.Average(p => -Math.Log(p)):F4} a token (there {theirs!.Average(p => -Math.Log(p)):F4})");
        }
        else Console.WriteLine($"{context.Name}: {prompt.Count} prompt tokens; first token {string.Join("  ", driver.First.Select(t => $"{model.Tokenizer.Decode(new List<int> { t.Token })} {t.P:F4}"))}");
        if (best == null) Console.WriteLine($"    {(followed == null ? "says" : "follows")} {text}");
        if (theirs != null && best == null)
        {
            int count = Math.Min(theirs.Length, driver.P.Count);
            double worst = Enumerable.Range(0, count).Select(i => Math.Abs(theirs[i] - driver.P[i])).DefaultIfEmpty(0).Max();
            Console.WriteLine($"    here/there {string.Join("  ", Enumerable.Range(0, count).Select(i => $"{model.Tokenizer.Decode(new List<int> { driver.Tokens[i] })} {driver.P[i]:F3}/{theirs[i]:F3}"))}\n    largest difference {worst:F4}");
        }
        saved[context.Name] = new { prompt_tokens = prompt.Count, ids = driver.Tokens, p = driver.P, end = driver.End, first_choices = driver.FirstChoices, top = driver.First.Select(t => new object[] { t.Token, t.P }), text };
        if (theirs == null) continue;
        tokens += driver.Tokens.Count;
        choices += driver.FirstChoices;
        surprise += driver.P.Sum(p => -Math.Log(p));
        their += theirs.Sum(p => -Math.Log(p));
    }
    if (tokens > 0)
        Console.WriteLine($"{saved.Count} contexts, {tokens} tokens followed: {100.0 * choices / tokens:F1}% are the first choice here; negative log-likelihood {surprise / tokens:F4} a token (there {their / tokens:F4})");
    if (bests > 0) Console.WriteLine($"{100.0 * alike / bests:F2}% of the first choices are the reference's; a token's probability differs by {apart / bests:F4} on average");
    if (save != null) File.WriteAllText(save, System.Text.Json.JsonSerializer.Serialize(saved));
    return 0;
}

/// What each clip says, written down as a live conversation has it where no one names the language; the time beside the model's
/// one try without a language.
static int Hear(string modelPath, string mmprojPath, string backend, string[] wavs)
{
    string? save = Text(ref wavs, "--out");
    double every = double.Parse(Text(ref wavs, "--every") ?? "0");
    wavs = wavs.SelectMany(wav => Directory.Exists(wav) ? Directory.GetFiles(wav, "*.wav").Order(StringComparer.Ordinal) : (IEnumerable<string>)new[] { wav }).ToArray();
    using var service = new ModelService();
    service.LoadModel(modelPath, mmprojPath, backend);
    var speaker = service.SpeechOutputModel;
    List<double> together = new(), alone = new();
    var saved = new Dictionary<string, object>();
    if (every > 0)
    {
        // As a live conversation has it: after the clip's first second and then after every so many more, from the words on that are certain.
        string part = Path.Combine(Path.GetTempPath(), $"hear-{Environment.ProcessId}.wav");
        int alike = 0, otherwise = 0;
        List<double> left = new(), share = new();
        foreach (string wav in wavs)
        {
            byte[] file = File.ReadAllBytes(wav);
            int data = file.AsSpan().IndexOf("data"u8) + 8, rate = BitConverter.ToInt32(file, 24), written = 0;
            double seconds = (file.Length - data) / 2.0 / rate;
            var parts = new List<object>();
            SpokenWords? words = null;
            string told = "";
            var clock = new Stopwatch();
            for (int k = 1; ; k++)
            {
                double end = Math.Min(Math.Max(1, every) + (k - 1) * every, seconds);
                byte[] cut = file[..(data + 2 * (int)(end * rate))];
                BitConverter.TryWriteBytes(cut.AsSpan(4), cut.Length - 8);
                BitConverter.TryWriteBytes(cut.AsSpan(data - 4), cut.Length - data);
                File.WriteAllBytes(part, cut);
                clock.Restart();
                written = 0;
                words = new SpokenWords(null, words, default, (begins, stop) => Counted(service.WriteDownSpeechAsync(part, null, begins, 64 + (int)(20 * end), stop)));
                words.Words.GetAwaiter().GetResult();
                parts.Add(new { end, ms = clock.Elapsed.TotalMilliseconds, written, words = words.Words.Result, certain = words.Certain });
                if (end >= seconds) break;
                if (words.Certain.StartsWith(told, StringComparison.Ordinal)) told = words.Certain;
            }
            together.Add(clock.Elapsed.TotalMilliseconds);
            left.Add(written);
            clock.Restart();
            string once = string.Concat(service.WriteDownSpeechAsync(wav, null, null, 64 + (int)(20 * seconds), default).ToBlockingEnumerable().Select(token => token.Text)).Trim();
            alone.Add(clock.Elapsed.TotalMilliseconds);
            string along = words!.Words.Result, name = Path.GetFileNameWithoutExtension(wav);
            if (along == once) alike++;
            if (!once.StartsWith(told, StringComparison.Ordinal)) otherwise++;
            share.Add(told.Length / (double)Math.Max(1, once.Length));
            Console.WriteLine($"{name}: {along}{(along == once ? "" : "; at once: " + once)}; told before its end: {told}");
            saved[wav] = new { seconds, along, once, told, parts };

            async IAsyncEnumerable<WrittenToken> Counted(IAsyncEnumerable<WrittenToken> tokens)
            {
                await foreach (WrittenToken token in tokens)
                {
                    written++;
                    yield return token;
                }
            }
        }
        File.Delete(part);
        Console.WriteLine($"{wavs.Length} clips: {alike} with the words of the whole clip at once; the last time {Median(together)} for {Median(left)} tokens, at once {Median(alone)}; "
            + $"{otherwise} of which something else was told before their end, {100 * share.Order().ElementAt(share.Count / 2):F0}% of the words (median)");
        if (save != null) File.WriteAllText(save, System.Text.Json.JsonSerializer.Serialize(saved));
        return 0;
    }
    foreach (string wav in wavs)
    {
        int tokens = 64 + (int)(new FileInfo(wav).Length / 2000);
        var clock = Stopwatch.StartNew();
        IReadOnlyList<SpeechWriting> heard = service.HearSpeechAsync(wav, 1, tokens, default).GetAwaiter().GetResult();
        together.Add(clock.Elapsed.TotalMilliseconds);
        clock.Restart();
        string unnamed = string.Concat(service.WriteDownSpeechAsync(wav, null, null, tokens, default).ToBlockingEnumerable().Select(written => written.Text)).Trim();
        alone.Add(clock.Elapsed.TotalMilliseconds);
        string name = Path.GetFileNameWithoutExtension(wav), language = speaker?.SpeechLanguageOf(heard[0].Words, null) ?? "-";
        Console.WriteLine($"{name}: {language} {heard[0].Words} ({heard[0].LogLikelihood:F2}){(unnamed == heard[0].Words ? "" : "; without a language " + unnamed)}");
        saved[name] = new { language, words = heard.Select(words => new { words.Words, words.LogLikelihood }), unnamed };
    }
    Console.WriteLine($"{wavs.Length} clips: {Median(together)} each, {Median(alone)} without a language and nothing else");
    if (save != null) File.WriteAllText(save, System.Text.Json.JsonSerializer.Serialize(saved));
    return 0;
}

static int Turns(string thinkerPath, string earPath, string backend, string referencePath, string clips, string[] options)
{
    int reps = Option(ref options, "--reps", 1);
    if (options.Length > 0) return Usage();
    string work = Directory.CreateTempSubdirectory("sophon-turns-").FullName;
    try
    {
        using var service = new ModelService();
        service.LoadModel(thinkerPath, earPath, backend);
        using var reference = System.Text.Json.JsonDocument.Parse(File.ReadAllText(referencePath));
        var samples = new Dictionary<string, float[]>();
        var times = new List<double>();
        var answers = new List<(string Name, double Ours, double Theirs, double OursBack, double TheirsBack)>();
        double worst = 0, total = 0;
        foreach (System.Text.Json.JsonElement row in reference.RootElement.EnumerateArray())
        {
            string name = row.GetProperty("name").GetString()!, language = row.GetProperty("lang").GetString()!, said = row.GetProperty("said").GetString()!;
            int count = row.GetProperty("samples").GetInt32();
            if (!samples.TryGetValue(name, out float[]? all))
                samples[name] = all = Lfm3AudioPreprocessor.LoadAudio(Path.Combine(clips, name + ".wav"));
            // The project's server is sent 16-bit samples, cut off rather than rounded, with 0.2 s of silence after the speech.
            var clip = new float[count + 3200];
            for (int i = 0; i < count; i++) clip[i] = (int)(Math.Clamp(all[i], -1f, 1f) * 32767f) / 32767f;
            double[] theirs = row.GetProperty("p").EnumerateArray().Select(p => p.GetDouble()).ToArray();
            SpokenTurnState state = default;
            int before = times.Count;
            for (int rep = 0; rep < reps; rep++)
            {
                string path = Path.Combine(work, $"{answers.Count}-{rep}.wav");
                File.WriteAllBytes(path, Lfm3SpeechAudio.Wav(clip, SophonEar.SampleRate));
                long start = Stopwatch.GetTimestamp();
                state = service.JudgeSpokenTurnAsync(path, language, said, default).GetAwaiter().GetResult();
                times.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds);
            }
            double[] ours = { state.Finished, state.Unfinished, state.Backchannel, state.Hesitating };
            double difference = Enumerable.Range(0, 4).Max(i => Math.Abs(ours[i] - theirs[i]));
            worst = Math.Max(worst, difference);
            total += difference;
            answers.Add((name, ours[0], theirs[0], ours[2], theirs[2]));
            Console.WriteLine($"{name,-12} {count / 16000.0,5:F2}s said={(said.Length > 0 ? 1 : 0)} finished {ours[0]:F3} ({theirs[0]:F3}) back-channel {ours[2]:F3} ({theirs[2]:F3}) " +
                $"{string.Join("/", times.Skip(before).Select(t => t.ToString("F0")))} ms{(difference > 0.1 ? $"  differs by {difference:F2}" : "")}");
        }
        times.Sort();
        Console.WriteLine($"{answers.Count} questions: largest difference {worst:F3}, mean {total / answers.Count:F4}; " +
            $"{times[times.Count / 2]:F0} ms median, {times[(int)(times.Count * 0.9)]:F0} ms p90, {times[0]:F0} ms least");
        foreach (SpokenTurnCheck check in TensorSharp.Models.Sophon.SophonTurns.Policy.Checks)
            Console.WriteLine($"finished >= {check.Finished:F2}: ours {answers.Count(a => a.Ours >= check.Finished)}, theirs {answers.Count(a => a.Theirs >= check.Finished)}, " +
                $"different {answers.Count(a => a.Ours >= check.Finished != a.Theirs >= check.Finished)}");
        Console.WriteLine($"back-channel >= 0.50: ours {answers.Count(a => a.OursBack >= 0.5)}, theirs {answers.Count(a => a.TheirsBack >= 0.5)}, " +
            $"different {answers.Count(a => a.OursBack >= 0.5 != a.TheirsBack >= 0.5)}");
        return 0;
    }
    finally
    {
        Directory.Delete(work, recursive: true);
    }
}

/// <summary>Decodes a prompt's reply greedily, or along known tokens, and keeps how likely each token was.</summary>
sealed class FollowingDriver(int[]? followed, int limit, int[] ends) : TensorSharp.Runtime.Scheduling.ISequenceStepDriver
{
    public List<int> Tokens { get; } = new();
    public List<double> P { get; } = new();

    /// <summary>How likely the end was where it ended by itself.</summary>
    public double End { get; private set; } = 1;

    /// <summary>How many of the tokens were the likeliest.</summary>
    public int FirstChoices { get; private set; }

    /// <summary>The likeliest token at each place.</summary>
    public List<int> Choices { get; } = new();

    public (int Token, double P)[] First { get; private set; } = Array.Empty<(int, double)>();
    public bool NextNeedsLogits => true;
    public bool NextNeedsHidden => false;

    public TensorSharp.Runtime.Scheduling.DriverSlot Next(float[]? logits, float[]? hidden, Func<int> drawToken)
    {
        double most = logits!.Max(), sum = logits!.Sum(v => Math.Exp(v - most));
        double Likely(int token) => Math.Exp(logits![token] - most) / sum;
        if (Tokens.Count == 0)
            First = Enumerable.Range(0, logits!.Length).OrderByDescending(i => logits![i]).Take(8).Select(i => (i, Likely(i))).ToArray();
        if (Tokens.Count >= (followed?.Length ?? limit)) return TensorSharp.Runtime.Scheduling.DriverSlot.Stop();
        int likeliest = Array.IndexOf(logits!, logits!.Max()), next = followed != null ? followed[Tokens.Count] : likeliest;
        if (followed == null && ends.Contains(next))
        {
            End = Likely(next);
            return TensorSharp.Runtime.Scheduling.DriverSlot.Stop();
        }
        Tokens.Add(next);
        Choices.Add(likeliest);
        if (next == likeliest) FirstChoices++;
        P.Add(Likely(next));
        return TensorSharp.Runtime.Scheduling.DriverSlot.Text(next);
    }

    public void Dispose()
    {
    }
}
