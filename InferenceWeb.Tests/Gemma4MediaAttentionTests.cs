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
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using Xunit;
using Xunit.Abstractions;

namespace InferenceWeb.Tests;

/// <summary>
/// The masks Gemma 4's media rows attend under, against the publisher's reference (transformers): the reference's own
/// mask functions, run by <c>eng/gemma4-media-mask-reference.py</c> over sequences of text, image, video-frame and audio
/// rows, give the expectations (Fixtures/Gemma4/MediaAttention/reference-masks.json; nothing in them is transcribed).
/// <list type="bullet">
/// <item><c>null</c>: <c>Gemma4Model.forward</c> with <c>use_bidirectional_attention = None</c> (E2B, E4B: the checkpoints
/// with per-layer input embeddings): causal on every layer. TensorSharp's E2B/E4B masks.</item>
/// <item><c>vision</c>: with <c>"vision"</c> (12B, 26B-A4B, 31B): on the sliding-window layers an image's rows also read the
/// later rows of their own image, inside the window; the full-attention layers stay causal. Each image and each video
/// frame is a block of its own; audio rows are causal. The runtime's <c>SlidingLayers</c> masks (DiffusionGemma's), held
/// to the reference here on the 26B-A4B layout through the tests' policy seam: Gemma 4's own 12B, 26B-A4B and 31B keep
/// TensorSharp's earlier masks (every media row of a forward for every other, on every layer), which the last tests pin.</item>
/// </list>
/// The synthetic E2B/E4B layout (<see cref="Gemma4DenseSyntheticModelBuilder"/>) and 26B-A4B layout
/// (<see cref="Gemma4MoeSyntheticModelBuilder"/>) are written with the reference cases' windows, so that every layer's mask
/// of a real forward is compared cell by cell; the logits then show the same masks from outside (the same rows queued as
/// an image's and as an audio clip's answer apart exactly where a block is opened).
/// </summary>
public sealed class Gemma4MediaAttentionTests : IDisposable
{
    private const string ReferenceResource = "InferenceWeb.Tests.Fixtures.Gemma4.MediaAttention.reference-masks.json";
    private const ushort Open = 0, Closed = 0xFC00;   // F16 0 and -inf

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "ts-gemma4-media-" + Guid.NewGuid().ToString("N"));
    private readonly ITestOutputHelper _output;

    public Gemma4MediaAttentionTests(ITestOutputHelper output)
    {
        _output = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { }
    }

    // ---------------------------------------------------------------- the reference

    /// <summary>One reference case: its rows' kinds (T text, I image, V video frame, A audio) and, by window, policy and
    /// layer kind, the mask rows ('1': the row reads the key).</summary>
    private sealed record Reference(string Name, string Layout, Dictionary<int, Dictionary<string, Dictionary<string, string[]>>> Windows)
    {
        public string[] Mask(int window, string policy, bool sliding) => Windows[window][policy][sliding ? "sliding" : "full"];
    }

    private static readonly Lazy<List<Reference>> s_reference = new(() =>
    {
        using Stream s = typeof(Gemma4MediaAttentionTests).Assembly.GetManifestResourceStream(ReferenceResource)
            ?? throw new FileNotFoundException("no reference masks embedded", ReferenceResource);
        using JsonDocument doc = JsonDocument.Parse(s);
        var cases = new List<Reference>();
        foreach (JsonElement c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            var windows = new Dictionary<int, Dictionary<string, Dictionary<string, string[]>>>();
            foreach (JsonProperty w in c.GetProperty("windows").EnumerateObject())
                windows[int.Parse(w.Name)] = w.Value.EnumerateObject().ToDictionary(
                    policy => policy.Name,
                    policy => policy.Value.EnumerateObject().ToDictionary(
                        kind => kind.Name, kind => kind.Value.EnumerateArray().Select(r => r.GetString()).ToArray()));
            cases.Add(new Reference(c.GetProperty("name").GetString(), c.GetProperty("layout").GetString(), windows));
        }
        return cases;
    });

    private static Reference Case(string name) => s_reference.Value.Single(c => c.Name == name);

    private static readonly int[] Windows = { 6, 32 };

    // ---------------------------------------------------------------- the fixtures

    /// <summary>The E2B/E4B layout (per-layer embeddings, KV sharing) or the 26B-A4B layout, with <paramref name="window"/>-key
    /// sliding windows.</summary>
    private string Fixture(bool perLayerEmbeddings, int window)
    {
        string path = Path.Combine(_dir, $"{(perLayerEmbeddings ? "e" : "a4b")}-w{window}.gguf");
        if (File.Exists(path)) return path;
        return perLayerEmbeddings
            ? new Gemma4DenseSyntheticModelBuilder { Window = window }.Write(path)
            : new Gemma4MoeSyntheticModelBuilder { SlidingWindow = window }.Write(path);
    }

    private static Gemma4RuntimeModel Create(string path, BackendType backend) => new(path, backend, 1, null, 1);

    /// <summary>The layout's model under the reference's policy for it: the E2B/E4B layout's own (causal), the 26B-A4B
    /// layout under the "vision" masks (<c>SlidingLayers</c>, through the tests' seam: its checkpoint's own policy is
    /// TensorSharp's earlier masks, see <see cref="TheOtherCheckpointsKeepTheirEarlierMasks"/>).</summary>
    private Gemma4RuntimeModel CreateReference(bool perLayerEmbeddings, int window, BackendType backend)
    {
        Gemma4RuntimeModel model = Create(Fixture(perLayerEmbeddings, window), backend);
        if (!perLayerEmbeddings) model.MediaRowAttentionOverrideForTests = StandardDecoderModel.MediaAttention.SlidingLayers;
        return model;
    }

    /// <summary>What row <paramref name="q"/> of the case reads under the reference's policy <paramref name="policy"/>.</summary>
    private static Func<bool, StandardDecoderModel.AttentionMaskTrace, int, string> ReferenceRows(Reference c, int window, string policy)
        => (sliding, _, q) => c.Mask(window, policy, sliding)[q];

    /// <summary>What row <paramref name="q"/> reads under TensorSharp's earlier masks: the causal pattern of the layer kind
    /// (the reference's <c>null</c> rows), and, for a media row, every media row of its step.</summary>
    private static Func<bool, StandardDecoderModel.AttentionMaskTrace, int, string> JointRows(Reference c, int window)
        => (sliding, step, q) =>
        {
            char[] row = c.Mask(window, "null", sliding)[q].ToCharArray();
            if (c.Layout[q] != 'T')
                for (int k = step.RowStart; k < step.RowStart + step.Rows; k++)
                    if (c.Layout[k] != 'T') row[k] = '1';
            return new string(row);
        };

    private static BackendType BackendOf(string executor) => executor switch
    {
        "ggml" => TestGates.PinnedGgmlBackend,
        "mlx" => BackendType.Mlx,
        _ => BackendType.Cpu,
    };

    /// <summary>The prompt of a layout: a token a text row, the pad token (0, as the prompt expander writes) a media row.</summary>
    private static int[] Tokens(string layout) => layout.Select((kind, i) => kind == 'T' ? 3 + (i * 7 + 5) % 120 : 0).ToArray();

    /// <summary>Row <paramref name="row"/>'s media values (the same whatever forward carries the row).</summary>
    private static float[] MediaRow(int row, int hidden)
    {
        var random = new Random(1000 + row);
        var values = new float[hidden];
        for (int i = 0; i < hidden; i++) values[i] = (float)(random.NextDouble() * 2 - 1);
        return values;
    }

    /// <summary>Forward rows [<paramref name="from"/>, <paramref name="to"/>) of <paramref name="layout"/>, each run of media rows
    /// queued as its tower would queue it (images and frames as vision rows, audio as audio rows); the last row's logits.</summary>
    private static float[] Forward(Gemma4RuntimeModel model, string layout, int from, int to)
    {
        int hidden = model.Config.HiddenSize;
        for (int i = from; i < to; i++)
        {
            char kind = layout[i];
            if (kind == 'T') continue;
            int end = i + 1;
            while (end < to && layout[end] == kind) end++;
            var rows = new Tensor(model.DirectAllocatorForTelemetry, DType.Float32, end - i, hidden);
            rows.SetElementsAsFloat(Enumerable.Range(i, end - i).SelectMany(r => MediaRow(r, hidden)).ToArray());
            if (kind == 'A') model.SetAudioEmbeddings(rows, i - from);
            else model.SetVisionEmbeddings(rows, i - from);
            i = end - 1;
        }
        return (float[])model.Forward(Tokens(layout)[from..to]).Clone();
    }

    /// <summary>The whole layout in the forwards the cuts make (none: one forward); the last forward's logits.</summary>
    private static float[] Run(Gemma4RuntimeModel model, string layout, params int[] cuts)
    {
        model.ResetKVCache();
        float[] last = null;
        int start = 0;
        foreach (int end in cuts.Append(layout.Length))
        {
            last = Forward(model, layout, start, end);
            start = end;
        }
        return last;
    }

    // ---------------------------------------------------------------- the checkpoint's policy

    /// <summary>The published configs give <c>use_bidirectional_attention = null</c> to the checkpoints with per-layer input
    /// embeddings (E2B, E4B) and <c>"vision"</c> to the others (12B, 26B-A4B, 31B); a GGUF keeps the per-layer embeddings'
    /// width, not the key. The first attend causally, as the reference; the others keep TensorSharp's earlier masks. A
    /// cache's rows are told apart by the masks they were made under (an E2B/E4B cache of a build that opened them is not
    /// reused; the others' are).</summary>
    [Fact]
    public void TheCheckpointDecidesHowImageRowsAttend()
    {
        using (var e = Create(Fixture(perLayerEmbeddings: true, 32), BackendType.Cpu))
        {
            Assert.Equal(StandardDecoderModel.MediaAttention.Causal, e.MediaRowAttentionForTests);
            Assert.Contains("|img=Causal", e.KVStateFingerprint);
        }
        using (var a4b = Create(Fixture(perLayerEmbeddings: false, 32), BackendType.Cpu))
        {
            Assert.Equal(StandardDecoderModel.MediaAttention.EveryLayerJointly, a4b.MediaRowAttentionForTests);
            // The earlier masks, on the grid their steps are cut on: rows a build cached where its scheduler's steps
            // happened to end (the rows of a step read one another) are not these, and are not continued either.
            Assert.Contains($"|img=Joint{StandardDecoderModel.RingStepRows}", a4b.KVStateFingerprint);
        }
    }

    /// <summary>A prefix file that an earlier build saved is not read, under either policy. Its identity is this build's
    /// without the term that names the masks, and each of the three places that carry the identity refuses it alone: the
    /// file's name, the header the store compares and the payload the model compares. (Such a file holds no media row in any
    /// case: only the prompt before its first media span is ever saved, see RadixHolderEngineTests.)</summary>
    [Theory]
    [InlineData(true)]    // E2B, E4B
    [InlineData(false)]   // 12B, 26B-A4B, 31B
    public void APrefixFileOfAnEarlierBuildIsNotRead(bool perLayerEmbeddings)
    {
        int[] tokens = Enumerable.Range(0, 40).Select(i => 3 + i % 20).ToArray();
        using Gemma4RuntimeModel model = Create(Fixture(perLayerEmbeddings, 32), BackendType.Cpu);
        var slots = (IBatchedPagedModel)model;
        slots.BindSequenceCache("a");
        model.Forward(tokens);
        Assert.True(slots.TryCheckpointActiveCache("shared"));
        slots.RestorePrimaryCache();
        using var exported = new MemoryStream();
        Assert.True(slots.TryExportRetainedCache("shared", exported));

        string identity = model.GetPrefixCacheCapabilities().NamespaceFingerprint;
        string earlier = Regex.Replace(identity, @"\|img=[^|]*", "");
        Assert.NotEqual(identity, earlier);
        byte[] file = exported.ToArray(), old = WithIdentity(file, identity, earlier);
        Assert.True(slots.TryImportRetainedCache("own", new MemoryStream(file)), "the model refused its own file");
        Assert.False(slots.TryImportRetainedCache("old", new MemoryStream(old)), "an earlier build's payload was read");

        var store = new PrefixCheckpointFileStore(Path.Combine(_dir, "prefix"), "weights");
        Assert.True(store.Save(earlier, tokens, payload => payload.Write(old)));
        Assert.False(store.TryOpen(identity, tokens, out _), "an earlier build's file was found");
        string path = store.PathFor(identity, tokens);
        File.Move(store.PathFor(earlier, tokens), path);
        Assert.False(store.TryOpen(identity, tokens, out _), "an earlier build's file was opened under this build's name");
        Assert.False(File.Exists(path), "a file of another identity was kept under this build's name");
    }

    /// <summary>A checkpoint payload with the identity it carries (after the magic and the format) replaced.</summary>
    private static byte[] WithIdentity(byte[] payload, string from, string to)
    {
        using var reader = new BinaryReader(new MemoryStream(payload), Encoding.UTF8);
        byte[] head = reader.ReadBytes(2 * sizeof(int));
        Assert.Equal(from, reader.ReadString());
        using var changed = new MemoryStream();
        using var writer = new BinaryWriter(changed, Encoding.UTF8);
        writer.Write(head);
        writer.Write(to);
        writer.Write(reader.ReadBytes(payload.Length));
        writer.Flush();
        return changed.ToArray();
    }

    /// <summary>What a checkpoint's masks ask of everything that cuts its prompts into forwards (the scheduler's prefill
    /// steps, replays, the prefix a request continues from): nothing where image rows are causal; an image's span in one
    /// forward under the reference's "vision" masks; the media rows of one window of the ring step's grid in one forward
    /// under the earlier masks.</summary>
    [Fact]
    public void TheCheckpointDeclaresItsGroups()
    {
        using (var e = Create(Fixture(perLayerEmbeddings: true, 32), BackendType.Cpu))
            Assert.Equal(MediaStepPolicy.Any, e.MediaStepPolicy);
        using (var a4b = Create(Fixture(perLayerEmbeddings: false, 32), BackendType.Cpu))
        {
            Assert.Equal(StandardDecoderModel.RingStepRows, a4b.MediaJointRows);
            Assert.Equal(MediaStepPolicy.JointWindows(StandardDecoderModel.RingStepRows), a4b.MediaStepPolicy);
            Assert.Equal(a4b.MediaStepPolicy, ((IModelArchitecture)a4b).MediaStepPolicy);
            Assert.Equal(a4b.MediaStepPolicy, a4b.GetPrefixCacheCapabilities().MediaSteps);
            a4b.MediaRowAttentionOverrideForTests = StandardDecoderModel.MediaAttention.SlidingLayers;
            Assert.Equal(MediaStepPolicy.WholeSpans, a4b.MediaStepPolicy);
            a4b.MediaRowAttentionOverrideForTests = StandardDecoderModel.MediaAttention.Causal;
            Assert.Equal(MediaStepPolicy.Any, a4b.MediaStepPolicy);
        }
        StandardDecoderModel.RingGeometryForTests.Value = (8, 8);
        try
        {
            using var small = Create(Fixture(perLayerEmbeddings: false, 6), BackendType.Cpu);
            Assert.Equal(MediaStepPolicy.JointWindows(8), small.MediaStepPolicy);
        }
        finally
        {
            StandardDecoderModel.RingGeometryForTests.Value = null;
        }
    }

    // ---------------------------------------------------------------- every layer's mask

    /// <summary>
    /// Every layer's mask of a prompt forward that carries the case's media is the reference's for the layer's kind and the
    /// checkpoint's policy, cell by cell: each key the reference lets a row read is among the keys the layer attends and
    /// open, every other cell is closed. Every reference case, both windows, both layouts.
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void EveryLayersMaskIsTheReferences(string executor) => AssertMasks(BackendOf(executor));

    [MlxFact]
    public void EveryLayersMaskIsTheReferencesOnMlx() => AssertMasks(BackendType.Mlx);

    private void AssertMasks(BackendType backend)
    {
        int compared = 0;
        foreach (bool perLayerEmbeddings in new[] { true, false })
            foreach (int window in Windows)
            {
                using var model = CreateReference(perLayerEmbeddings, window, backend);
                model.DecodeAdvanceDisabled = true;   // every step traced: a kept step moved on emits no mask to observe
                string policy = perLayerEmbeddings ? "null" : "vision";
                foreach (Reference c in s_reference.Value)
                {
                    model.ResetKVCache();
                    var traces = model.AttentionMasksForTests = new();
                    Forward(model, c.Layout, 0, c.Layout.Length);
                    model.AttentionMasksForTests = null;
                    compared += AssertTraces(model, traces, c, rowStart: 0, $"{backend} {c.Name} window {window} {policy}", ReferenceRows(c, window, policy));
                }
            }
        _output.WriteLine($"{backend}: {compared} layer masks are the reference's");
    }

    /// <summary>
    /// A forward that continues a cached prefix (a later turn's image, or the next image of a prompt forwarded in pieces)
    /// reads under the reference's rows for its positions: its own blocks open, an earlier forward's media rows are reached
    /// as the reference reaches them from outside their block (causally, inside the window).
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void AContinuingForwardsMasksAreTheReferenceRows(string executor) => AssertContinuingMasks(BackendOf(executor));

    [MlxFact]
    public void AContinuingForwardsMasksAreTheReferenceRowsOnMlx() => AssertContinuingMasks(BackendType.Mlx);

    private void AssertContinuingMasks(BackendType backend)
    {
        // (case, the first forward's rows): cuts between blocks only, as the runtime cuts (a block is never split).
        (string Name, int Cut)[] cuts =
        {
            ("long-prefix", 40),               // 40 text rows, then two images
            ("long-prefix", 48),               // the first image and its marker, then the second
            ("two-images", 7),                 // one image a forward
            ("video-frames", 6),               // the first frame, then two more
            ("audio-and-image", 7),            // the audio clip, then the image
            ("image-past-the-window", 1),      // an image longer than the window after one cached row
        };
        int compared = 0;
        foreach (bool perLayerEmbeddings in new[] { true, false })
            foreach (int window in Windows)
            {
                using var model = CreateReference(perLayerEmbeddings, window, backend);
                model.DecodeAdvanceDisabled = true;
                string policy = perLayerEmbeddings ? "null" : "vision";
                foreach ((string name, int cut) in cuts)
                {
                    Reference c = Case(name);
                    Assert.True(cut == 0 || c.Layout[cut - 1] == 'T' || c.Layout[cut] == 'T', $"{name}: the cut at {cut} splits a block");
                    model.ResetKVCache();
                    Forward(model, c.Layout, 0, cut);
                    var traces = model.AttentionMasksForTests = new();
                    Forward(model, c.Layout, cut, c.Layout.Length);
                    model.AttentionMasksForTests = null;
                    compared += AssertTraces(model, traces, c, rowStart: cut, $"{backend} {name} from row {cut} window {window} {policy}", ReferenceRows(c, window, policy));
                }
            }
        _output.WriteLine($"{backend}: {compared} layer masks of continuing forwards are the reference's rows");
    }

    /// <summary>Hold the traced masks of one forward (rows from <paramref name="rowStart"/> to the layout's end, in one step
    /// or in the steps a ring's rows make) to the reference; returns how many were compared.</summary>
    private static int AssertTraces(Gemma4RuntimeModel model, List<StandardDecoderModel.AttentionMaskTrace> traces, Reference c,
        int rowStart, string label, Func<bool, StandardDecoderModel.AttentionMaskTrace, int, string> expectedRow)
    {
        int total = c.Layout.Length, layers = model.Config.NumLayers;
        // Every layer that keeps a cache of its own attends every row of the forward (a KV-shared layer's rows may be pruned
        // to the last). A step may be traced more than once (a signature pass before its recording, a step traced again
        // without a kept graph): every trace is held to the reference below.
        foreach (int layer in Enumerable.Range(0, layers).Where(l => model.KvSourceForTests(l) == l))
        {
            var covered = new bool[total];
            foreach (StandardDecoderModel.AttentionMaskTrace t in traces.Where(t => t.Layer == layer))
                for (int q = t.RowStart; q < t.RowStart + t.Rows; q++) covered[q] = true;
            for (int q = 0; q < total; q++)
                Assert.True(covered[q] == (q >= rowStart), $"{label}: layer {layer} {(covered[q] ? "attends" : "does not attend")} row {q}");
        }
        foreach (StandardDecoderModel.AttentionMaskTrace t in traces)
        {
            bool sliding = model.IsLocalLayerForTests(t.Layer);
            string at = $"{label} layer {t.Layer} ({(sliding ? "sliding" : "full")})";
            Assert.Equal(0, t.Sequence);
            if (t.Values == null)
            {
                // A causal pattern the executor makes itself: only where the expected rows are causal.
                for (int q = t.RowStart; q < t.RowStart + t.Rows; q++)
                {
                    string causal = expectedRow(sliding, t, q);
                    for (int k = 0; k < total; k++)
                        Assert.True((causal[k] == '1') == (k <= q), $"{at}: a structural causal mask where row {q} must {(causal[k] == '1' ? "read" : "not read")} key {k}");
                }
                continue;
            }
            Assert.True(t.Values.Length >= t.Keys * t.Rows, $"{at}: {t.Values.Length} values for {t.Keys} x {t.Rows}");
            for (int q = 0; q < t.Rows; q++)
            {
                var read = new bool[total];
                for (int j = 0; j < t.Keys; j++)
                {
                    ushort cell = t.Values[q * t.Keys + j];
                    Assert.True(cell is Open or Closed, $"{at}: row {t.RowStart + q} column {j} holds {cell:X4}");
                    int position = PositionOf(t, j);
                    if (position < 0 || position >= total)
                    {
                        Assert.True(cell == Closed, $"{at}: row {t.RowStart + q} reads column {j}, which holds no row of the sequence");
                        continue;
                    }
                    Assert.False(read[position] && cell == Open, $"{at}: position {position} twice among the keys");
                    read[position] = cell == Open;
                }
                string expected = expectedRow(sliding, t, t.RowStart + q);
                var got = new string(read.Select(r => r ? '1' : '0').ToArray());
                Assert.True(expected == got, $"{at}: row {t.RowStart + q} reads\n  {got}\nexpected\n  {expected}\n  {c.Layout}");
            }
        }
        return traces.Count;
    }

    /// <summary>The position key column <paramref name="j"/> of a traced mask holds (-1: none): its window's
    /// <c>FirstPosition + j</c>, or a ring's cell j, which holds the latest position up to the forward's last row that falls
    /// in it.</summary>
    private static int PositionOf(StandardDecoderModel.AttentionMaskTrace t, int j)
    {
        if (t.Ring == 0) return t.FirstPosition + j;
        int last = t.RowStart + t.Rows - 1;
        int position = last - ((last - j) % t.Ring + t.Ring) % t.Ring;
        return position;
    }

    // ---------------------------------------------------------------- forwards a ring takes in steps

    /// <summary>
    /// A forward of more rows than a sliding-window ring holds beside its window runs in steps, and a block's rows read each
    /// other within their step only: a step that would end inside a block ends before it, so every block still reads as
    /// the reference's (small rings: 8 rows a step, 16 cells, lapped by every case). Where the masks are causal the steps
    /// are the plain ones. (A block of more rows than a step carries can only be split: its parts are blocks of their own.)
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void ABlockStaysInOneRingStep(string executor) => AssertRingSteps(BackendOf(executor));

    [MlxFact]
    public void ABlockStaysInOneRingStepOnMlx() => AssertRingSteps(BackendType.Mlx);

    private void AssertRingSteps(BackendType backend)
    {
        const int window = 6, stepRows = 8;
        int compared = 0, moved = 0;
        StandardDecoderModel.RingGeometryForTests.Value = (stepRows, stepRows);
        try
        {
            foreach (bool perLayerEmbeddings in new[] { true, false })
            {
                using var model = CreateReference(perLayerEmbeddings, window, backend);
                model.DecodeAdvanceDisabled = true;
                Assert.Equal(stepRows, model.MaxSequenceStepRows);
                // The scheduler lets prompts share such steps where that is faster: on a discrete GPU, and with routed experts on Metal.
                bool shared = backend is BackendType.Cuda or BackendType.GgmlCuda
                    || backend == BackendType.GgmlVulkan && !GgmlBasicOps.IsActiveDeviceIntegrated()
                    || backend == BackendType.GgmlMetal && !perLayerEmbeddings;
                Assert.Equal(shared ? stepRows : int.MaxValue, model.SequenceRoundRows);
                string policy = perLayerEmbeddings ? "null" : "vision";
                foreach (Reference c in s_reference.Value)
                {
                    // The longest block of the case: one of more rows than a step is split, whatever the masks.
                    int longest = c.Layout.Split('T', 'A').Max(run => run.Length);
                    if (!perLayerEmbeddings && longest > stepRows) continue;
                    model.ResetKVCache();
                    var traces = model.AttentionMasksForTests = new();
                    Forward(model, c.Layout, 0, c.Layout.Length);
                    model.AttentionMasksForTests = null;
                    string label = $"{backend} {c.Name} window {window} {policy}, {stepRows} rows a step";
                    compared += AssertTraces(model, traces, c, rowStart: 0, label, ReferenceRows(c, window, policy));
                    int[] starts = traces.Select(t => t.RowStart).Distinct().OrderBy(x => x).ToArray();
                    Assert.True(starts.Length == 1 == (c.Layout.Length <= stepRows), $"{label}: steps at {string.Join(", ", starts)}");
                    foreach (int start in starts.Skip(1))
                    {
                        bool splits = c.Layout[start - 1] is 'I' or 'V' && c.Layout[start] is 'I' or 'V';
                        Assert.False(!perLayerEmbeddings && splits, $"{label}: the step at row {start} splits a block");
                        if (start % stepRows != 0 && !perLayerEmbeddings) moved++;
                    }
                    if (perLayerEmbeddings)   // causal masks: the plain steps
                        Assert.Equal(Enumerable.Range(0, (c.Layout.Length + stepRows - 1) / stepRows).Select(i => i * stepRows), starts);
                }
            }
        }
        finally
        {
            StandardDecoderModel.RingGeometryForTests.Value = null;
        }
        Assert.True(moved > 0, "no case's block met a step's end: the cases do not show the rule");
        _output.WriteLine($"{backend}: {compared} layer masks of forwards in ring steps are the reference's ({moved} steps ended before a block)");
    }

    /// <summary>The rows of a forward's piece (<see cref="StandardDecoderModel.PieceRows"/>): as many as a step carries, fewer
    /// where the piece would end inside a block, and the step's rows again where a block alone is longer.</summary>
    [Fact]
    public void APieceEndsBeforeTheBlockItWouldSplit()
    {
        static bool[] Vision(string layout) => layout.Select(kind => kind is 'I' or 'V').ToArray();
        Assert.Equal(8, StandardDecoderModel.PieceRows(null, 0, 8));                         // no vision rows
        Assert.Equal(8, StandardDecoderModel.PieceRows(Vision("TTTTTTTTTTTT"), 0, 8));
        Assert.Equal(5, StandardDecoderModel.PieceRows(Vision("TTTTTIIIIIIT"), 0, 8));       // ends before the block it would split
        Assert.Equal(7, StandardDecoderModel.PieceRows(Vision("TTTTTIIIIIIT"), 5, 7));       // the forward's last rows
        Assert.Equal(8, StandardDecoderModel.PieceRows(Vision("IIIIIIIITTTT"), 0, 8));       // the block ends with the piece
        Assert.Equal(8, StandardDecoderModel.PieceRows(Vision("TTIIIIIITIII"), 0, 8));       // ends at a marker row between two blocks
        Assert.Equal(8, StandardDecoderModel.PieceRows(Vision("TTIIIIITIIII"), 0, 9));       // one row into the second block: before it
        Assert.Equal(8, StandardDecoderModel.PieceRows(Vision("IIIIIIIIIIII"), 0, 8));       // a block of more rows than a step: split
        Assert.Equal(4, StandardDecoderModel.PieceRows(Vision("IIIIIIIIIIII"), 8, 4));
        Assert.Equal(2, StandardDecoderModel.PieceRows(Vision("TTTTIIVVVVVT"), 2, 8));       // touching image and frame rows: one block
    }

    // ---------------------------------------------------------------- kept decode steps

    /// <summary>
    /// The forward that carries media rows is traced for itself: a kept decode step of its width, moved on to its positions,
    /// would run with another forward's stream input (which rows are media) and masks (which cells its blocks open). Steps of
    /// one width, text and media in turn, answer the same with kept steps moved on (the default) and with every step traced.
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void AMediaForwardIsNeverAKeptStepMovedOn(string executor) => AssertKeptSteps(BackendOf(executor));

    [MlxFact]
    public void AMediaForwardIsNeverAKeptStepMovedOnOnMlx() => AssertKeptSteps(BackendType.Mlx);

    private void AssertKeptSteps(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        bool cpu = backend is BackendType.Cpu or BackendType.GgmlCpu;
        double noise = cpu ? RowCountRounding.GemmaFixtureNoise : 3e-2;
        const string layout = "TTTTTT" + "TIIIIT" + "TTTTTT" + "TAAAAT" + "TTTTTT" + "TIIIIT";   // six steps of six rows
        foreach (bool perLayerEmbeddings in new[] { true, false })
        {
            List<float[]> Steps(bool advance)
            {
                using var model = Create(Fixture(perLayerEmbeddings, 32), backend);
                model.DecodeAdvanceDisabled = !advance;
                model.ResetKVCache();
                var rows = new List<float[]>();
                for (int at = 0; at < layout.Length; at += 6) rows.Add(Forward(model, layout, at, at + 6));
                return rows;
            }
            List<float[]> moved = Steps(advance: true), traced = Steps(advance: false);
            for (int i = 0; i < traced.Count; i++)
            {
                double rel = RelL2(moved[i], traced[i]);
                _output.WriteLine($"{backend} {(perLayerEmbeddings ? "E" : "A4B")} layout step {i}: relL2 {rel:E3}");
                Assert.True(rel <= noise, $"{backend} {(perLayerEmbeddings ? "E" : "A4B")} layout: step {i} answers {rel:E3} from the traced step");
            }
        }
    }

    // ---------------------------------------------------------------- the overlay alone

    /// <summary>
    /// The cells the runtime opens over a layer's causal mask: the reference's causal mask of the layer kind with the
    /// policy's cells opened is the reference's mask of the policy (<c>Causal</c>: nothing opened; <c>SlidingLayers</c>: the
    /// "vision" masks). Also over a window of the keys only (a sliding layer's forward attends the cached rows its band
    /// reaches and its own).
    /// </summary>
    [Fact]
    public void OpenedBlocksGiveTheReferencesMasks()
    {
        (string Policy, StandardDecoderModel.MediaAttention Attention)[] policies =
        {
            ("null", StandardDecoderModel.MediaAttention.Causal), ("vision", StandardDecoderModel.MediaAttention.SlidingLayers),
        };
        int compared = 0;
        foreach (Reference c in s_reference.Value)
            foreach (int window in Windows)
                foreach ((string policy, StandardDecoderModel.MediaAttention attention) in policies)
                    foreach (bool sliding in new[] { false, true })
                        foreach (int offset in new[] { 0, 2 })
                        {
                            int n = c.Layout.Length, width = n - offset;
                            string[] causal = c.Mask(window, "null", sliding), expected = c.Mask(window, policy, sliding);
                            var mask = new ushort[width * n];
                            for (int q = 0; q < n; q++)
                                for (int k = offset; k < n; k++) mask[q * width + k - offset] = causal[q][k] == '1' ? Open : Closed;
                            bool[] vision = c.Layout.Select(kind => kind is 'I' or 'V').ToArray();
                            StandardDecoderModel.OpenMediaRowsForTests(mask, width, start: 0, n, vision, attention, fullAttention: !sliding, p => p - offset);
                            for (int q = 0; q < n; q++)
                                for (int k = offset; k < n; k++)
                                    Assert.True((mask[q * width + k - offset] == Open) == (expected[q][k] == '1'),
                                        $"{c.Name} window {window} {policy} {(sliding ? "sliding" : "full")} offset {offset}: row {q} key {k}");
                            compared++;
                        }
        _output.WriteLine($"{compared} opened masks are the reference's");
    }

    // ---------------------------------------------------------------- the logits

    /// <summary>
    /// The masks from outside, in the logits. The same media rows queued as an image's and as an audio clip's differ in
    /// their masks alone (the same forward, the same step, the same kernels: no row-count rounding between the two runs):
    /// <list type="bullet">
    /// <item>on the 26B-A4B layout under the "vision" masks the answers differ, since an image's rows read their block's
    /// later rows and an audio clip's do not (an executor that dropped the opened cells would answer the same): 0.49
    /// relL2 on the managed backend, ggml-cpu, ggml-metal and MLX;</item>
    /// <item>on the E2B/E4B layout they are the same answer: no row is opened.</item>
    /// </list>
    /// And each image is a block of its own: the 26B-A4B layout's prompt cut between its two images answers as the whole
    /// prompt, to the fixtures' row-count rounding (0 to 3.1e-3 measured: the managed backend on ARM64 and x64, ggml-cpu on
    /// ARM64, Metal, MLX, ggml-cuda), where a cut inside an image, whose earlier rows then no longer read its later ones,
    /// answers 4.7e-2 to 5.3e-2 away on all of them.
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void AnImagesRowsReadTheirBlockInTheLogits(string executor) => AssertLogits(BackendOf(executor));

    [MlxFact]
    public void AnImagesRowsReadTheirBlockInTheLogitsOnMlx() => AssertLogits(BackendType.Mlx);

    private void AssertLogits(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        bool cpu = backend is BackendType.Cpu or BackendType.GgmlCpu;
        // The fixtures' row-count noise (RowCountRounding; a GPU's 3e-2 as Gemma4RuntimeTests.ChunkedPrefillMatchesOneChunk).
        double noise = cpu ? RowCountRounding.GemmaFixtureNoise : 3e-2;
        //                     0         1         2
        //                     012345678901234567890123
        const string images = "TTTIIIIIIIITTIIIIIIIITTT";   // two 8-row images
        string clips = images.Replace('I', 'A');             // the same rows as two audio clips
        const int window = 32;

        using (var e = Create(Fixture(perLayerEmbeddings: true, window), backend))
        {
            double rel = RelL2(Run(e, images), Run(e, clips));
            _output.WriteLine($"{backend} E layout, image rows against the same rows as audio: relL2 {rel:E3}");
            Assert.True(rel <= (cpu ? 0 : 1e-5), $"{backend} E layout: image rows answer {rel:E3} from the same rows as audio (both attend causally)");
        }

        using (var a4b = CreateReference(perLayerEmbeddings: false, window, backend))
        {
            float[] whole = Run(a4b, images);
            double opened = RelL2(whole, Run(a4b, clips));
            _output.WriteLine($"{backend} A4B layout, image rows against the same rows as audio: relL2 {opened:E3}");
            Assert.True(opened > RowCountRounding.GemmaFixtureNoise,
                $"{backend} A4B layout: image rows answer as the same rows as audio ({opened:E3}): they do not read their block's later rows");

            foreach (int cut in new[] { 11, 12, 13 })   // around the marker rows between the images
            {
                double rel = RelL2(Run(a4b, images, cut), whole);
                _output.WriteLine($"{backend} A4B layout, cut between the images at {cut}: relL2 {rel:E3}");
                Assert.True(rel <= noise, $"{backend} A4B layout: the prompt cut between its images at row {cut} answers {rel:E3} from the whole prompt (each image is a block of its own)");
            }
        }
    }

    // ---------------------------------------------------------------- the checkpoints that keep their earlier masks

    /// <summary>
    /// Gemma 4's 12B, 26B-A4B and 31B (no per-layer embeddings) attend as they did: every media row of a forward, audio
    /// rows too, reads every other media row of that forward on every layer, whatever a sliding layer's window, and a
    /// forward the rings take in steps is cut at the steps' plain ends (the rows of one step read each other). No
    /// reference's mask: the expectation is the causal mask of the layer kind with those cells opened.
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void TheOtherCheckpointsKeepTheirEarlierMasks(string executor) => AssertEarlierMasks(BackendOf(executor));

    [MlxFact]
    public void TheOtherCheckpointsKeepTheirEarlierMasksOnMlx() => AssertEarlierMasks(BackendType.Mlx);

    private void AssertEarlierMasks(BackendType backend)
    {
        int compared = 0;
        foreach (int window in Windows)
        {
            using var model = Create(Fixture(perLayerEmbeddings: false, window), backend);
            model.DecodeAdvanceDisabled = true;
            foreach (Reference c in s_reference.Value)
            {
                model.ResetKVCache();
                var traces = model.AttentionMasksForTests = new();
                Forward(model, c.Layout, 0, c.Layout.Length);
                model.AttentionMasksForTests = null;
                compared += AssertTraces(model, traces, c, rowStart: 0, $"{backend} {c.Name} window {window} earlier masks", JointRows(c, window));
            }
        }
        const int ringWindow = 6, stepRows = 8;
        StandardDecoderModel.RingGeometryForTests.Value = (stepRows, stepRows);
        try
        {
            using var model = Create(Fixture(perLayerEmbeddings: false, ringWindow), backend);
            model.DecodeAdvanceDisabled = true;
            foreach (Reference c in s_reference.Value)
            {
                model.ResetKVCache();
                var traces = model.AttentionMasksForTests = new();
                Forward(model, c.Layout, 0, c.Layout.Length);
                model.AttentionMasksForTests = null;
                string label = $"{backend} {c.Name} window {ringWindow} earlier masks, {stepRows} rows a step";
                compared += AssertTraces(model, traces, c, rowStart: 0, label, JointRows(c, ringWindow));
                Assert.Equal(Enumerable.Range(0, (c.Layout.Length + stepRows - 1) / stepRows).Select(i => i * stepRows),
                    traces.Select(t => t.RowStart).Distinct().OrderBy(x => x));
            }
        }
        finally
        {
            StandardDecoderModel.RingGeometryForTests.Value = null;
        }
        _output.WriteLine($"{backend}: {compared} layer masks are the earlier ones");
    }

    // ---------------------------------------------------------------- the earlier masks' steps lie on a grid

    /// <summary>
    /// Under the earlier masks every media row of a step reads the others, so which rows share a step is part of the answer.
    /// A forward that carries media is cut on a grid of the ring step's rows over ABSOLUTE positions, wherever it starts: the
    /// same rows share a step when the whole prompt comes in one forward (a lone request) and when earlier forwards took its
    /// first rows (a request prefilled in steps beside others, a prefix reused from the cache). The grid's lines are where a
    /// forward from position 0 was always cut; before, a forward from row 3 was cut at rows 11 and 19. A forward without
    /// media keeps the plain steps.
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void TheEarlierMasksStepsLieOnAGrid(string executor) => AssertGridSteps(BackendOf(executor));

    [MlxFact]
    public void TheEarlierMasksStepsLieOnAGridOnMlx() => AssertGridSteps(BackendType.Mlx);

    private void AssertGridSteps(BackendType backend)
    {
        const int window = 6, stepRows = 8;
        int compared = 0, offGrid = 0;
        StandardDecoderModel.RingGeometryForTests.Value = (stepRows, stepRows);
        try
        {
            using var model = Create(Fixture(perLayerEmbeddings: false, window), backend);
            model.DecodeAdvanceDisabled = true;
            Assert.Equal(stepRows, model.MaxSequenceStepRows);
            Assert.Equal(MediaStepPolicy.JointWindows(stepRows), model.MediaStepPolicy);
            foreach (Reference c in s_reference.Value)
                foreach (int first in new[] { 1, 3, 5, 8, 11 })   // the rows earlier forwards took
                {
                    int total = c.Layout.Length;
                    if (first >= total) continue;
                    model.ResetKVCache();
                    Forward(model, c.Layout, 0, first);
                    var traces = model.AttentionMasksForTests = new();
                    Forward(model, c.Layout, first, total);
                    model.AttentionMasksForTests = null;
                    string label = $"{backend} {c.Name} from row {first}, {stepRows} rows a step";
                    compared += AssertTraces(model, traces, c, rowStart: first, label, JointRows(c, window));
                    bool media = c.Layout[first..].Any(kind => kind != 'T');
                    IEnumerable<int> expected = media
                        ? new[] { first }.Concat(Enumerable.Range(1, total / stepRows).Select(i => i * stepRows).Where(line => line > first && line < total))
                        : Enumerable.Range(0, (total - first + stepRows - 1) / stepRows).Select(i => first + i * stepRows);
                    Assert.Equal(expected, traces.Select(t => t.RowStart).Distinct().OrderBy(x => x));
                    if (media && first % stepRows != 0 && total > (first / stepRows + 1) * stepRows) offGrid++;
                }
        }
        finally
        {
            StandardDecoderModel.RingGeometryForTests.Value = null;
        }
        Assert.True(offGrid > 0, "no forward started off the grid and crossed a line of it: the cases do not show the rule");
        _output.WriteLine($"{backend}: {compared} layer masks of forwards from rows off the grid; {offGrid} forwards were cut on the grid's lines");
    }

    /// <summary>
    /// The answer of a prompt cut into forwards where the planner cuts it (<see cref="MediaStepPlanner.StepTokens"/> under the
    /// model's policy, the steps a scheduler would take with an 8-token cap) is the whole prompt's, to the fixtures'
    /// row-count noise; cut on the grid's lines alone, where the forwards are the whole prompt's own steps, it is the whole
    /// prompt's bit for bit on the CPU backends. A cut inside a group, as the cap made before, answers elsewhere: the rows
    /// before it never read the media rows after it.
    /// </summary>
    [Theory]
    [InlineData("managed")]
    [InlineData("ggml")]
    public void APromptCutWhereThePlannerCutsAnswersAsTheWholePrompt(string executor) => AssertPlannedCuts(BackendOf(executor));

    [MlxFact]
    public void APromptCutWhereThePlannerCutsAnswersAsTheWholePromptOnMlx() => AssertPlannedCuts(BackendType.Mlx);

    private void AssertPlannedCuts(BackendType backend)
    {
        KvCacheDtypeConfig.RestoreForTests(KvCacheDtype.F32, true);
        bool cpu = backend is BackendType.Cpu or BackendType.GgmlCpu;
        double noise = RowCountRounding.GemmaFloatFixtureNoise(backend);
        //                     0         1         2         3
        //                     012345678901234567890123456789012345678
        const string layout = "TTTIIIIIIIITTIIIIIIIITTIIIIIIIITTTTTTTT";   // three 8-row images in 39 rows (the last step takes 8)
        // (A 32-key window: the question's rows read the images on the sliding layers too. Float weights, and attention that
        // weighs in the answer: with the quantized fixture a cut inside a group moves the logits by 6e-3 to 9.5e-3, which its
        // own rounding by row count comes near.)
        const int window = 32, stepRows = 16, cap = 8;
        var spans = new[] { new PromptMediaSpan(3, 11, "a"), new PromptMediaSpan(13, 21, "b"), new PromptMediaSpan(23, 31, "c") };
        StandardDecoderModel.RingGeometryForTests.Value = (stepRows, stepRows);
        try
        {
            using var model = Create(new Gemma4MoeSyntheticModelBuilder
            {
                SlidingWindow = window, FloatWeights = true, EmbeddingScale = 0.05f, AttentionPostNorm = 1f,
            }.Write(Path.Combine(_dir, "a4b-float.gguf")), backend);
            MediaStepPolicy policy = model.MediaStepPolicy;
            Assert.Equal(MediaStepPolicy.JointWindows(stepRows), policy);

            var planned = new List<int>();
            for (int at = 0; at < layout.Length;)
            {
                at += MediaStepPlanner.StepTokens(spans, policy, at, Math.Min(cap, layout.Length - at), layout.Length, out int needed);
                Assert.Equal(0, needed);
                if (at < layout.Length) planned.Add(at);
            }
            // [0, 3) the text before the first group, then a group a step: rows 3-15 and 16-30 (the grid line lies inside
            // the second image), then the text.
            Assert.Equal(new[] { 3, 16, 31 }, planned);

            float[] whole = Run(model, layout);
            double plannedRel = RelL2(Run(model, layout, planned.ToArray()), whole);
            double linesRel = RelL2(Run(model, layout, 16, 32), whole);
            double insideRel = RelL2(Run(model, layout, 8, 16, 24, 32), whole);   // the cap's own cuts
            _output.WriteLine($"{backend}: against the whole prompt, relL2 {plannedRel:E3} cut where the planner cuts, " +
                $"{linesRel:E3} cut on the grid's lines, {insideRel:E3} cut every {cap} rows");
            Assert.True(plannedRel <= noise, $"{backend}: the prompt cut where the planner cuts it answers {plannedRel:E3} from the whole prompt");
            Assert.True(linesRel <= (cpu ? 0 : noise), $"{backend}: the prompt cut on the grid's lines answers {linesRel:E3} from the whole prompt (the same steps)");
            Assert.True(insideRel > noise, $"{backend}: the prompt cut inside its groups answers as the whole prompt ({insideRel:E3}): the case does not show the defect");
        }
        finally
        {
            StandardDecoderModel.RingGeometryForTests.Value = null;
        }
    }

    /// <summary>An image of more rows than a prompt step carries cannot be read whole under the reference's masks (its rows
    /// read their block within a step): the forward is refused with what does not fit, not cut inside the image.</summary>
    [Fact]
    public void AnImageOfMoreRowsThanAStepIsRefused()
    {
        const string layout = "TTIIIIIIIIIIIITT";   // a 12-row image, 8 rows a step
        StandardDecoderModel.RingGeometryForTests.Value = (8, 8);
        try
        {
            using var model = CreateReference(perLayerEmbeddings: false, 6, BackendType.Cpu);
            model.ResetKVCache();
            var error = Assert.Throws<NotSupportedException>(() => Forward(model, layout, 0, layout.Length));
            Assert.Contains("12 rows", error.Message);
            Assert.Contains("8 rows", error.Message);
            // A step that holds it runs it.
            model.ResetKVCache();
            Assert.NotNull(Run(model, "TTIIIIIITT"));
        }
        finally
        {
            StandardDecoderModel.RingGeometryForTests.Value = null;
        }
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }
}
