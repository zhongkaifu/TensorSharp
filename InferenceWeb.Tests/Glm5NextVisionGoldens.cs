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
using System.Text.Json;
using System.Text.Json.Nodes;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using Xunit;
using Frozen = InferenceWeb.Tests.MuseGlimmerGoldens.Frozen;

namespace InferenceWeb.Tests;

/// <summary>
/// The legacy GLM-5.3 Flash model's image path on synthetic fixtures, frozen per lane in stage S7 of the unified-runtime migration
/// (docs/design/glm53flash-unified.md section 7.4) before the runtime family takes images: one file per lane under
/// Fixtures/Glm5Next/LegacyVisionGoldens, beside S0's text goldens (<see cref="Glm5NextGoldens"/>).
/// <list type="bullet">
/// <item><b>Fixtures</b>, written in process and held to the SHA-256 the outputs were frozen from: two GLM-OCR mmprojs
/// (<see cref="QwenVLSyntheticMmprojBuilder.WriteGlmOcr"/>: 2 blocks of 256 wide, four 64-wide heads (the real tower's head width),
/// a clamped SwiGLU of 512 that the activations reach (clamp 3), the GLM4V merger to rows of 256): <c>glmocr</c> with its
/// matrices and kernels BF16 as the published mmproj-BF16, <c>glmocr-f32</c> the same values in F32; and S0's text fixtures
/// with GLM-5.3 Flash's image tokens in the vocabulary (<c>g5n-vis</c> Q8_0, <c>g5n-vis-f32</c> F32; ids 253-255 are
/// <c>&lt;|begin_of_image|&gt;</c>, <c>&lt;|image|&gt;</c>, <c>&lt;|end_of_image|&gt;</c>).</item>
/// <item><b>Images</b>: deterministic channel-first normalized pixels (the processor's output; GlmNextImageProcessor is shared
/// host code that stays): 112 x 168 (a 8 x 12 patch grid, 24 rows) and 196 x 84 (14 x 6, 21 rows).</item>
/// <item><b>Cases</b>: each tower's rows for both images (<c>{tower}/tower</c>: the legacy encoder's managed path on
/// <c>cpu</c>, its one-graph blocks and op-by-op merger on the GGML lanes); and image answers on each text fixture with its
/// tower (<c>g5n-vis-f32</c> with <c>glmocr-f32</c>, <c>g5n-vis</c> with <c>glmocr</c>): <c>image</c> (one span in one
/// prompt, then 8 greedy steps: dense throughout), <c>two-images</c> (two spans, 72 rows: the last rows select past the 67-cell
/// budget) and <c>later-call</c> (a 40-token call, then a call carrying a span at its sixth row).</item>
/// </list>
/// The legacy's managed text path drops image rows ("glm5next vision requires the native executor"), so its answers are frozen
/// on the GGML lanes only; the runtime's managed and MLX answers are held to the frozen ggml_cpu lane (new lanes).
/// </summary>
internal static class Glm5NextVisionGoldens
{
    internal const string ResourcePrefix = "InferenceWeb.Tests.Fixtures.Glm5Next.LegacyVisionGoldens.";

    // ---------------------------------------------------------------- fixtures

    internal static readonly string[] Towers = { "glmocr", "glmocr-f32" };
    internal static readonly string[] TextFixtures = { "g5n-vis", "g5n-vis-f32" };

    internal const int BeginOfImage = GlmDsaSyntheticModelBuilder.Glm5NextBeginOfImage;
    internal const int ImageToken = GlmDsaSyntheticModelBuilder.Glm5NextImage;
    internal const int EndOfImage = GlmDsaSyntheticModelBuilder.Glm5NextEndOfImage;

    /// <summary>The tower spec of each mmproj fixture.</summary>
    internal static QwenVLSyntheticMmprojBuilder.GlmOcrSpec TowerSpec(string tower) => tower switch
    {
        "glmocr" => new QwenVLSyntheticMmprojBuilder.GlmOcrSpec { BF16 = true },
        "glmocr-f32" => new QwenVLSyntheticMmprojBuilder.GlmOcrSpec(),
        _ => throw new ArgumentOutOfRangeException(nameof(tower)),
    };

    internal static string WriteTower(string tower, string dir)
    {
        Directory.CreateDirectory(dir);
        return QwenVLSyntheticMmprojBuilder.WriteGlmOcr(Path.Combine(dir, tower + ".gguf"), TowerSpec(tower));
    }

    internal static string WriteText(string fixture, string dir)
    {
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, fixture + ".gguf");
        return fixture switch
        {
            "g5n-vis" => GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(path, Glm5NextGoldens.ContextLength, Glm5NextGoldens.IndexerTopK,
                imageTokens: true),
            "g5n-vis-f32" => GlmDsaSyntheticModelBuilder.WriteGlm5NextCudaFixture(path, Glm5NextGoldens.ContextLength, Glm5NextGoldens.IndexerTopK,
                float32Matrices: true, imageTokens: true),
            _ => throw new ArgumentOutOfRangeException(nameof(fixture)),
        };
    }

    /// <summary>The tower an answer case's text fixture reads (F32 with F32, the published formats together).</summary>
    internal static string TowerOf(string textFixture) => textFixture.EndsWith("-f32", StringComparison.Ordinal) ? "glmocr-f32" : "glmocr";

    /// <summary>The text model a tower case loads its tower beside (the tower's format's).</summary>
    internal static string TextOf(string tower) => tower == "glmocr-f32" ? "g5n-vis-f32" : "g5n-vis";

    // ---------------------------------------------------------------- images

    /// <summary>A synthetic image: its canvas size (multiples of patch x merge = 28) and the seed of its pixels.</summary>
    internal sealed record Picture(string Name, int Height, int Width, int Seed)
    {
        /// <summary>Merged rows the tower makes of it.</summary>
        public int Tokens => Height / 28 * (Width / 28);

        /// <summary>Channel-first values in the CLIP-normalized range ([-1.8, 2.1]), smooth with some texture.</summary>
        public float[] Pixels()
        {
            var data = new float[3 * Height * Width];
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < Height; y++)
                    for (int x = 0; x < Width; x++)
                    {
                        double v = Math.Sin(0.071 * Seed * (x + 1) + 0.013 * y * (c + 1)) + 0.6 * Math.Cos(0.11 * (y + Seed) - 0.05 * x * (c + 2))
                                   + 0.25 * Math.Sin(0.9 * (x * 7 + y * 3 + c * 11 + Seed));
                        data[((long)c * Height + y) * Width + x] = (float)(0.15 + 0.95 * v);
                    }
            return data;
        }
    }

    internal static readonly Picture Wide = new("wide", 112, 168, 1);
    internal static readonly Picture Tall = new("tall", 196, 84, 2);
    internal static readonly Picture[] Pictures = { Wide, Tall };

    // ---------------------------------------------------------------- cases

    /// <summary>What a script drives: the text model and the tower's encode; without <paramref name="QueueImages"/> an answer
    /// script queues nothing (the placeholders' own embeddings: the text-only answer of the same tokens).</summary>
    internal sealed record Arm(ModelBase Model, Func<float[], int, int, Tensor> Encode, bool QueueImages = true);

    /// <summary>A script's outputs (tower rows, or the logits of every call) and, for an answer case, the tokens it fed after
    /// the prompt.</summary>
    internal sealed record Result(List<float[]> Outputs, int[] Tokens = null);

    /// <summary>A frozen case: the tower and text fixtures it reads, whether the legacy serves it on a backend, and its script
    /// (<c>forced</c>: the tokens to feed after the prompt instead of our argmax, the teacher-forced form; null: greedy).</summary>
    internal sealed record CaseSpec(string Name, string Tower, string Text, bool IsTower, Func<BackendType, bool> LegacyRunsOn,
        Func<Arm, int[], Result> Script);

    /// <summary>The legacy encoder runs on every lane it has (its managed loop on cpu); its images reach the text model on the
    /// native executor only.</summary>
    private static bool LegacyTower(BackendType backend) => backend is BackendType.Cpu or BackendType.GgmlCpu or BackendType.GgmlMetal
        or BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.Cuda;

    private static bool LegacyAnswers(BackendType backend) => backend is BackendType.GgmlCpu or BackendType.GgmlMetal
        or BackendType.GgmlCuda or BackendType.GgmlVulkan or BackendType.Cuda;

    /// <summary>The lanes the legacy encodes a tower fixture on. The legacy loads its encoder beside the paired text weights, and
    /// the direct-CUDA engine refuses the F32 text fixture (below), so the F32 tower has no case on that lane either; the runtime's
    /// direct-CUDA F32 tower is held to the frozen ggml_cpu lane (the Q8_0 pair's BF16 tower keeps its own: the legacy encoded it
    /// on the managed CPU path there).</summary>
    private static Func<BackendType, bool> TowerOn(string tower) =>
        tower.EndsWith("-f32", StringComparison.Ordinal) ? b => LegacyTower(b) && b != BackendType.Cuda : LegacyTower;

    /// <summary>The lanes the legacy answers a text fixture's images on. The direct-CUDA engine decodes quantized expert matrices
    /// only (it refuses the F32 fixture's F32 experts by name, as S0-VM found for the text goldens), so the F32 text fixture has
    /// no answer case on that lane; the runtime's direct-CUDA answers there are held to the frozen ggml_cpu lane (the lanes the
    /// legacy never had).</summary>
    private static Func<BackendType, bool> AnswersOf(string textFixture) =>
        textFixture.EndsWith("-f32", StringComparison.Ordinal) ? b => LegacyAnswers(b) && b != BackendType.Cuda : LegacyAnswers;

    internal static readonly CaseSpec[] Cases =
        Towers.Select(t => new CaseSpec($"{t}/tower", t, TextOf(t), true, TowerOn(t), (arm, _) => TowerScript(arm)))
        .Concat(TextFixtures.SelectMany(f => new CaseSpec[]
        {
            new($"{f}/image", TowerOf(f), f, false, AnswersOf(f), ImageScript),
            new($"{f}/two-images", TowerOf(f), f, false, AnswersOf(f), TwoImagesScript),
            new($"{f}/later-call", TowerOf(f), f, false, AnswersOf(f), LaterCallScript),
        })).ToArray();

    internal static CaseSpec Spec(string name) => Cases.Single(c => c.Name == name);

    internal const int GreedySteps = 8;

    /// <summary>Text token ids below the image tokens (xorshift).</summary>
    internal static int[] TextTokens(int count, uint seed)
    {
        var ids = new int[count];
        uint state = seed;
        for (int i = 0; i < count; i++)
        {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            ids[i] = (int)(state % BeginOfImage);
        }
        return ids;
    }

    private static float[] Rows(Tensor t)
    {
        try { return t.GetElementsAsFloat(checked((int)t.ElementCount())); }
        finally { t.Dispose(); }
    }

    private static Result TowerScript(Arm arm)
    {
        var outputs = new List<float[]>();
        foreach (Picture p in Pictures)
        {
            float[] rows = Rows(arm.Encode(p.Pixels(), p.Height, p.Width));
            Assert.Equal(p.Tokens * (rows.Length / p.Tokens), rows.Length);
            outputs.Add(rows);
        }
        return new Result(outputs);
    }

    /// <summary>[text..., BOI, IMG x rows, EOI] with the span's first row at the returned offset.</summary>
    private static int AppendSpan(List<int> tokens, Picture p)
    {
        tokens.Add(BeginOfImage);
        int at = tokens.Count;
        tokens.AddRange(Enumerable.Repeat(ImageToken, p.Tokens));
        tokens.Add(EndOfImage);
        return at;
    }

    /// <summary>Queues the image's rows (the arm's tower) for the next forward at <paramref name="row"/> of it.</summary>
    private static void Queue(Arm arm, Picture p, int row)
    {
        if (!arm.QueueImages) return;
        Tensor rows = arm.Encode(p.Pixels(), p.Height, p.Width);
        Assert.Equal(arm.Model.Config.HiddenSize, (int)rows.Sizes[1]);
        Assert.Equal(p.Tokens, (int)rows.Sizes[0]);
        ((IVisionCapableModel)arm.Model).SetVisionEmbeddings(rows, row);
    }

    /// <summary>The prompt's logits, then <see cref="GreedySteps"/> steps feeding <paramref name="forced"/> or our argmax.</summary>
    private static Result Decode(ModelBase model, float[] last, List<float[]> outputs, int[] forced)
    {
        var fed = new int[GreedySteps];
        for (int i = 0; i < GreedySteps; i++)
        {
            fed[i] = forced?[i] ?? Glm5NextGoldens.ArgMax(last);
            last = (float[])model.Forward(new[] { fed[i] }).Clone();
            outputs.Add(last);
        }
        return new Result(outputs, fed);
    }

    private static Result ImageScript(Arm arm, int[] forced)
    {
        var tokens = new List<int>(TextTokens(20, 0x3C6EF372u));
        int at = AppendSpan(tokens, Wide);
        tokens.AddRange(TextTokens(10, 0xA54FF53Au));
        arm.Model.ResetKVCache();
        Queue(arm, Wide, at);
        float[] last = (float[])arm.Model.Forward(tokens.ToArray()).Clone();
        return Decode(arm.Model, last, new List<float[]> { last }, forced);
    }

    private static Result TwoImagesScript(Arm arm, int[] forced)
    {
        var tokens = new List<int>(TextTokens(12, 0x510E527Fu));
        int first = AppendSpan(tokens, Wide);
        tokens.AddRange(TextTokens(6, 0x9B05688Cu));
        int second = AppendSpan(tokens, Tall);
        tokens.AddRange(TextTokens(5, 0x1F83D9ABu));
        arm.Model.ResetKVCache();
        Queue(arm, Wide, first);
        Queue(arm, Tall, second);
        float[] last = (float[])arm.Model.Forward(tokens.ToArray()).Clone();
        return Decode(arm.Model, last, new List<float[]> { last }, forced);
    }

    private static Result LaterCallScript(Arm arm, int[] forced)
    {
        arm.Model.ResetKVCache();
        var outputs = new List<float[]> { (float[])arm.Model.Forward(TextTokens(40, 0x5BE0CD19u)).Clone() };
        var tokens = new List<int>(TextTokens(5, 0xCBBB9D5Du));
        int at = AppendSpan(tokens, Tall);
        tokens.AddRange(TextTokens(3, 0x629A292Au));
        Queue(arm, Tall, at);
        float[] last = (float[])arm.Model.Forward(tokens.ToArray()).Clone();
        outputs.Add(last);
        return Decode(arm.Model, last, outputs, forced);
    }

    // ---------------------------------------------------------------- the store

    /// <summary>A frozen case on one lane: the fixtures it ran on, its outputs and the tokens it fed.</summary>
    internal sealed record Case(string Lane, string TowerSha256, string TextSha256, Frozen[] Outputs, int[] Tokens);

    internal static JsonObject CaseJson(string towerSha, string textSha, Result result) => new()
    {
        ["towerSha256"] = towerSha,
        ["textSha256"] = textSha,
        ["tokens"] = result.Tokens == null ? null : new JsonArray(result.Tokens.Select(t => (JsonNode)t).ToArray()),
        ["outputs"] = new JsonArray(result.Outputs.Select(o => (JsonNode)Frozen.Of(o).ToJson()).ToArray()),
    };

    private static readonly Lazy<Dictionary<string, Dictionary<string, Case>>> s_lanes = new(Load);

    private static Dictionary<string, Dictionary<string, Case>> Load()
    {
        var lanes = new Dictionary<string, Dictionary<string, Case>>(StringComparer.Ordinal);
        var asm = typeof(Glm5NextVisionGoldens).Assembly;
        foreach (string name in asm.GetManifestResourceNames().Where(n => n.StartsWith(ResourcePrefix, StringComparison.Ordinal)))
        {
            using Stream s = asm.GetManifestResourceStream(name)!;
            using JsonDocument doc = JsonDocument.Parse(s);
            string lane = doc.RootElement.GetProperty("lane").GetString();
            var cases = new Dictionary<string, Case>(StringComparer.Ordinal);
            foreach (JsonProperty c in doc.RootElement.GetProperty("cases").EnumerateObject())
            {
                JsonElement v = c.Value;
                int[] tokens = v.TryGetProperty("tokens", out JsonElement tk) && tk.ValueKind == JsonValueKind.Array
                    ? tk.EnumerateArray().Select(x => x.GetInt32()).ToArray() : null;
                cases[c.Name] = new Case(lane, v.GetProperty("towerSha256").GetString(), v.GetProperty("textSha256").GetString(),
                    v.GetProperty("outputs").EnumerateArray().Select(Frozen.FromJson).ToArray(), tokens);
            }
            lanes[lane] = cases;
        }
        return lanes;
    }

    internal static IReadOnlyCollection<string> Lanes => s_lanes.Value.Keys;

    internal static IReadOnlyDictionary<string, Case> CasesOf(string lane) => s_lanes.Value[lane];

    /// <summary>The frozen case of this lane, or (a lane never frozen here) the same backend's elsewhere; null when the backend
    /// was never frozen. Never another backend's: a new lane names the lane it is held to.</summary>
    internal static Case Find(string caseName, string lane)
    {
        var all = s_lanes.Value;
        if (all.TryGetValue(lane, out var mine) && mine.TryGetValue(caseName, out Case exact)) return exact;
        string[] parts = lane.Split('|');
        foreach (var (key, cases) in all.Where(kv => kv.Key.Split('|')[0] == parts[0])
                     .OrderBy(kv => kv.Key.Split('|').ElementAtOrDefault(1) == parts.ElementAtOrDefault(1) ? 0 : 1)
                     .ThenBy(kv => kv.Key, StringComparer.Ordinal))
            if (cases.TryGetValue(caseName, out Case c)) return c;
        return null;
    }

    /// <summary>The names a lane must hold: every case its backend's legacy serves.</summary>
    internal static IEnumerable<string> RequiredNames(BackendType backend) => Cases.Where(c => c.LegacyRunsOn(backend)).Select(c => c.Name);

    // ---------------------------------------------------------------- row comparisons

    /// <summary>Per merged row (each <paramref name="width"/> values) the cosine of <paramref name="got"/> with
    /// <paramref name="want"/>.</summary>
    internal static double[] RowCosines(float[] want, float[] got, int width)
    {
        Assert.Equal(want.Length, got.Length);
        var cos = new double[want.Length / width];
        for (int r = 0; r < cos.Length; r++)
        {
            double dot = 0, a = 0, b = 0;
            for (int i = r * width; i < (r + 1) * width; i++)
            {
                dot += (double)want[i] * got[i];
                a += (double)want[i] * want[i];
                b += (double)got[i] * got[i];
            }
            cos[r] = a == 0 || b == 0 ? (a == b ? 1 : 0) : dot / Math.Sqrt(a * b);
        }
        return cos;
    }

    /// <summary>Summed 1 - cos over every row of every image of a tower case, the smallest cosine and the worst relative L2 of
    /// an image's rows.</summary>
    internal static (double Summed, double MinCos, double WorstRelL2) TowerDistance(IReadOnlyList<float[]> want, IReadOnlyList<float[]> got, int width)
    {
        Assert.Equal(want.Count, got.Count);
        double summed = 0, min = 1, l2 = 0;
        for (int i = 0; i < want.Count; i++)
        {
            foreach (double c in RowCosines(want[i], got[i], width))
            {
                summed += 1 - c;
                min = Math.Min(min, c);
            }
            l2 = Math.Max(l2, MuseGlimmerGoldens.Distance(want[i], got[i]).RelL2);
        }
        return (summed, min, l2);
    }
}
