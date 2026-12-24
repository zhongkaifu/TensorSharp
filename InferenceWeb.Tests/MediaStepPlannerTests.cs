// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp.Runtime.Paged;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace InferenceWeb.Tests;

/// <summary>
/// Where a prompt with media may be cut into forwards (<see cref="MediaStepPolicy"/>, <see cref="MediaStepPlanner"/>), and
/// the scheduler's prefill steps under it: a model whose media rows read rows after them declares the groups those rows
/// form, and no step ends inside one, for a lone request (one large step) and for one prefilled beside a decoding request
/// (the 256-token cap) alike. Before, the cap cut an image where it fell: the rows before the cut were computed without the
/// rows after it, so a request answered differently on a busy server (Gemma 4 26B-A4B: 118 of 120 image and video
/// questions alone, 113 beside a decoding stream). Text-only prompts and models with causal media rows keep their plans.
/// No model runs here: the plans are the scheduler's own.
/// </summary>
public class MediaStepPlannerTests
{
    private const int BlockSize = 16;

    /// <summary>Gemma 4's layout of a prompt with <paramref name="images"/> 256-token images: 14 text tokens, then each
    /// image's 258 tokens (its markers around its 256 rows) with 2 text tokens between, and a 65-token question.</summary>
    private static (PromptMediaSpan[] Spans, int Prompt) Images(int images)
    {
        var spans = new PromptMediaSpan[images];
        for (int i = 0; i < images; i++)
            spans[i] = new PromptMediaSpan(14 + 260 * i, 14 + 260 * i + 258, "image-" + i);
        return (spans, spans[^1].End + 65);
    }

    private static readonly MediaStepPolicy Windows512 = MediaStepPolicy.JointWindows(512);

    // ---------------------------------------------------------------- the groups

    [Fact]
    public void ASpanIsAGroupUnderWholeSpans()
    {
        var (spans, _) = Images(2);   // [14, 272) and [274, 532)
        Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, MediaStepPolicy.WholeSpans, 14, out _, out _));    // at its start
        Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, MediaStepPolicy.WholeSpans, 272, out _, out _));   // at its end
        Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, MediaStepPolicy.WholeSpans, 273, out _, out _));   // between the images
        Assert.True(MediaStepPlanner.TryGetSplitGroup(spans, MediaStepPolicy.WholeSpans, 15, out int a, out int b));
        Assert.Equal((14, 272), (a, b));
        Assert.True(MediaStepPlanner.TryGetSplitGroup(spans, MediaStepPolicy.WholeSpans, 531, out a, out b));
        Assert.Equal((274, 532), (a, b));
    }

    [Fact]
    public void AWindowsMediaRowsAreAGroupUnderJointWindows()
    {
        var (spans, _) = Images(3);   // [14, 272), [274, 532), [534, 792): windows [0, 512), [512, 1024)
        // Window 0 holds the first image and the second up to the grid line: one group, text between the images included.
        Assert.True(MediaStepPlanner.TryGetSplitGroup(spans, Windows512, 256, out int a, out int b));
        Assert.Equal((14, 512), (a, b));
        Assert.True(MediaStepPlanner.TryGetSplitGroup(spans, Windows512, 273, out a, out b));
        Assert.Equal((14, 512), (a, b));
        // The grid line splits no group although it lies inside the second image: its rows on either side are in two steps
        // of a lone request's forward too.
        Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, Windows512, 512, out _, out _));
        // Window 1: the second image's last rows through the third's.
        Assert.True(MediaStepPlanner.TryGetSplitGroup(spans, Windows512, 600, out a, out b));
        Assert.Equal((512, 792), (a, b));
        Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, Windows512, 792, out _, out _));
        Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, Windows512, 800, out _, out _));   // text after the last image
        Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, Windows512, 10, out _, out _));    // text before the first
    }

    [Fact]
    public void NoPolicyAndNoMediaHaveNoGroup()
    {
        var (spans, _) = Images(2);
        Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, MediaStepPolicy.Any, 100, out _, out _));
        Assert.False(MediaStepPlanner.TryGetSplitGroup(Array.Empty<PromptMediaSpan>(), Windows512, 100, out _, out _));
        Assert.False(MediaStepPlanner.TryGetSplitGroup(null, MediaStepPolicy.WholeSpans, 100, out _, out _));
        Assert.Equal(256, MediaStepPlanner.StepTokens(spans, MediaStepPolicy.Any, 0, 256, 4096, out int needed));
        Assert.Equal(0, needed);
        Assert.True(MediaStepPolicy.Any.CutsAnywhere);
        Assert.False(Windows512.CutsAnywhere);
        Assert.Throws<ArgumentOutOfRangeException>(() => MediaStepPolicy.JointWindows(0));
    }

    // ---------------------------------------------------------------- one step's size

    [Fact]
    public void AStepEndsInsideNoGroup()
    {
        var (spans, _) = Images(2);
        MediaStepPolicy whole = MediaStepPolicy.WholeSpans;
        // 14 text tokens before the image (few): the step runs on through the image.
        Assert.Equal(272, MediaStepPlanner.StepTokens(spans, whole, 0, 256, 4096, out int needed));
        Assert.Equal(0, needed);
        // It ends between the images, at an image's end, or in text: as asked.
        Assert.Equal(273, MediaStepPlanner.StepTokens(spans, whole, 0, 273, 4096, out _));
        Assert.Equal(272, MediaStepPlanner.StepTokens(spans, whole, 0, 272, 4096, out _));
        Assert.Equal(8, MediaStepPlanner.StepTokens(spans, whole, 0, 8, 4096, out _));
        // A step that starts at the image takes it whole, whatever it asked for.
        Assert.Equal(258, MediaStepPlanner.StepTokens(spans, whole, 14, 1, 4096, out _));
        // One that starts inside it (a state rewound there) takes the rest.
        Assert.Equal(172, MediaStepPlanner.StepTokens(spans, whole, 100, 16, 4096, out _));
    }

    [Fact]
    public void ManyTokensBeforeAGroupEndTheStepAtItsStart()
    {
        var spans = new[] { new PromptMediaSpan(200, 458, "image") };
        // 200 text tokens lie before the image: they are a step of their own, and the next takes the image.
        Assert.Equal(200, MediaStepPlanner.StepTokens(spans, MediaStepPolicy.WholeSpans, 0, 256, 4096, out _));
        Assert.Equal(258, MediaStepPlanner.StepTokens(spans, MediaStepPolicy.WholeSpans, 200, 256, 4096, out _));
        // Few before it, but the step has no room for the image: it ends at the image's start as well.
        var near = new[] { new PromptMediaSpan(14, 272, "image") };
        Assert.Equal(14, MediaStepPlanner.StepTokens(near, MediaStepPolicy.WholeSpans, 0, 256, 260, out int needed));
        Assert.Equal(0, needed);
    }

    [Fact]
    public void AGroupThatDoesNotFitIsNeverCut()
    {
        var spans = new[] { new PromptMediaSpan(100, 1000, "long clip") };
        Assert.Equal(0, MediaStepPlanner.StepTokens(spans, MediaStepPolicy.WholeSpans, 100, 256, 256, out int needed));
        Assert.Equal(900, needed);
        Assert.Equal(900, MediaStepPlanner.StepTokens(spans, MediaStepPolicy.WholeSpans, 100, 256, 900, out needed));
        Assert.Equal(0, needed);
        // On a grid the same clip is a group a window, [100, 512) and [512, 1000): none is longer than a window.
        Assert.Equal(412, MediaStepPlanner.StepTokens(spans, Windows512, 100, 256, 4096, out _));   // [100, 512)
        Assert.Equal(488, MediaStepPlanner.StepTokens(spans, Windows512, 512, 256, 4096, out _));   // [512, 1000)
    }

    // ---------------------------------------------------------------- the prefix a request continues from

    [Fact]
    public void AReusedPrefixEndsInsideNoGroup()
    {
        var (spans, _) = Images(3);
        // Between two images of one window: the first image's cached rows were computed with the rows after the cut.
        Assert.Equal(14, MediaStepPlanner.ClampReusablePrefix(spans, Windows512, 273));
        Assert.Equal(512, MediaStepPlanner.ClampReusablePrefix(spans, Windows512, 600));
        Assert.Equal(512, MediaStepPlanner.ClampReusablePrefix(spans, Windows512, 512));   // a grid line
        Assert.Equal(900, MediaStepPlanner.ClampReusablePrefix(spans, Windows512, 900));   // past the window's media
        Assert.Equal(10, MediaStepPlanner.ClampReusablePrefix(spans, Windows512, 10));
        // Under whole spans a prefix between two images stands (the span check of every reuse path already keeps it out
        // of an image).
        Assert.Equal(273, MediaStepPlanner.ClampReusablePrefix(spans, MediaStepPolicy.WholeSpans, 273));
        Assert.Equal(274, MediaStepPlanner.ClampReusablePrefix(spans, MediaStepPolicy.WholeSpans, 300));
        Assert.Equal(273, MediaStepPlanner.ClampReusablePrefix(spans, MediaStepPolicy.Any, 273));

        // The reuse paths' check: the same images on both sides, a prefix that matches through the first.
        Assert.Equal(272, PromptMediaSpans.ClampReusablePrefix(272, spans, spans));
        Assert.Equal(14, PromptMediaSpans.ClampReusablePrefix(272, spans, spans, groups: Windows512));
        // The cached side's groups count too: the cache held a second image in the window, the new prompt holds none.
        var one = new[] { spans[0] };
        Assert.Equal(272, PromptMediaSpans.ClampReusablePrefix(272, one, one, groups: Windows512));
        Assert.Equal(14, PromptMediaSpans.ClampReusablePrefix(272, one, spans, groups: Windows512));

        // A grid line inside an image ends no group: a prefix may end there although it lies inside the image's span.
        Assert.Equal(512, PromptMediaSpans.ClampReusablePrefix(512, spans, spans, groups: Windows512));
        Assert.Equal(512, PromptMediaSpans.ClampReusablePrefix(600, spans, spans, groups: Windows512));
        Assert.Equal(274, PromptMediaSpans.ClampReusablePrefix(512, spans, spans));

        // The prefix tree's clamp of a resumed length (the request's spans as its records).
        MediaSpanRecord[] records = MediaStepPlanner.CacheSpans(spans, Windows512)
            .Select(s => MediaSpanRecord.FromContentId(s.Start, s.End, s.ContentId)).ToArray();
        Assert.Equal(14, MediaStepPlanner.ClampReusablePrefix(records, Windows512, 273));
        Assert.Equal(512, MediaStepPlanner.ClampReusablePrefix(records, Windows512, 700));
        var request = new MatchRequest(KeyRope.FromKeys(new long[1000], new KeyChunkPool()), 1000, 1, 0, 999, records,
            ExpectedRoute.Primary, true);
        var causal = new ResumabilityRules(PrefixCache.Tk.Caps(reuseAcrossMedia: true), BlockSize, batchedPagedEnabled: false);
        var joint = new ResumabilityRules(PrefixCache.Tk.Caps(reuseAcrossMedia: true) with { MediaSteps = Windows512 }, BlockSize,
            batchedPagedEnabled: false);
        // (The tree takes a length where its clamp leaves it: what the clamp gives must stand.)
        for (int x = 0; x < 1000; x++)
        {
            int length = joint.ClampLength(x, request);
            Assert.Equal(length, joint.ClampLength(length, request));
        }
        Assert.Equal(273, causal.ClampLength(273, request));
        ClampReasons reasons = ClampReasons.None;
        Assert.Equal(14, joint.ClampLength(273, request, ref reasons));
        Assert.Equal(ClampReasons.Media, reasons);
        Assert.Equal(534, causal.ClampLength(600, request));   // inside the third image: its start
        Assert.Equal(512, joint.ClampLength(600, request));    // which lies inside the second window's group: the grid line
        Assert.Equal(900, joint.ClampLength(900, request));
    }

    /// <summary>The K/V rows of an image that reads the media after it in its window are not told by the image alone: the
    /// caches name it, window by window, with the media after it there. The same image is the same cached rows in two
    /// prompts exactly where the media to the end of its window are the same.</summary>
    [Fact]
    public void AnImageIsCachedUnderTheMediaItsRowsRead()
    {
        var (spans, _) = Images(3);   // [14, 272), [274, 532), [534, 792)
        Assert.Same(spans, MediaStepPlanner.CacheSpans(spans, MediaStepPolicy.Any));
        Assert.Same(spans, MediaStepPlanner.CacheSpans(spans, MediaStepPolicy.WholeSpans));
        Assert.Empty(MediaStepPlanner.CacheSpans(null, Windows512));

        IReadOnlyList<PromptMediaSpan> three = MediaStepPlanner.CacheSpans(spans, Windows512);
        Assert.Equal(new[] { (14, 272), (274, 512), (512, 532), (534, 792) }, three.Select(s => (s.Start, s.End)));
        Assert.Equal(4, three.Select(s => s.ContentId).Distinct().Count());
        Assert.Equal("image-2", three[3].ContentId);   // nothing after it in its window: its own content
        Assert.Equal(three, MediaStepPlanner.CacheSpans(Enumerable.Reverse(spans).ToArray(), Windows512));

        // Without the third image the second's last rows read less (they share its window); the rows of the first window
        // read the same media as before.
        IReadOnlyList<PromptMediaSpan> two = MediaStepPlanner.CacheSpans(spans[..2], Windows512);
        Assert.Equal(three.Take(2), two.Take(2));
        Assert.NotEqual(three[2], two[2]);
        // Without the second either, the first image's rows are others too.
        IReadOnlyList<PromptMediaSpan> one = MediaStepPlanner.CacheSpans(spans[..1], Windows512);
        Assert.Equal(spans[0], Assert.Single(one));
        Assert.NotEqual(two[0], one[0]);
        // Media BEFORE an image are part of the prefix it is cached after: they do not rename it.
        Assert.Equal(three.Skip(3), MediaStepPlanner.CacheSpans(spans[2..], Windows512));

        // The reuse check: a cache that went on with another image stops a prompt that did not where the first differing
        // rows start, for the prompt with fewer images and for the one with more.
        Assert.Equal(14, PromptMediaSpans.ClampReusablePrefix(1000, spans[..1], spans, groups: Windows512));
        Assert.Equal(14, PromptMediaSpans.ClampReusablePrefix(1000, spans, spans[..1], groups: Windows512));
        Assert.Equal(512, PromptMediaSpans.ClampReusablePrefix(1000, spans[..2], spans, groups: Windows512));
        Assert.Equal(512, PromptMediaSpans.ClampReusablePrefix(1000, spans, spans[..2], groups: Windows512));
        var other = new[] { spans[0], spans[1] with { ContentId = "another image" } };
        Assert.Equal(14, PromptMediaSpans.ClampReusablePrefix(1000, other, spans[..2], groups: Windows512));
        Assert.Equal(274, PromptMediaSpans.ClampReusablePrefix(1000, other, spans[..2]));   // causal rows: the images before it stand
    }

    // ---------------------------------------------------------------- the scheduler's plans

    private static SchedulerConfig Config(int batched = 4096, int chunk = 256, int mixed = 0, int blocks = 2048) => new()
    {
        MaxNumBatchedTokens = batched,
        MaxNumRunningSequences = 8,
        MaxPrefillChunkSize = chunk,
        MixedStepPrefillBudget = mixed,
        NumBlocks = blocks,
        BlockSize = BlockSize,
        EnablePrefixCaching = false,
    };

    private static ContinuousBatchScheduler Scheduler(SchedulerConfig cfg, MediaStepPolicy? policy)
    {
        var sched = new ContinuousBatchScheduler(cfg, new BlockPool(cfg.NumBlocks, BlockSize, 1024), NullLogger.Instance);
        if (policy is { } p) sched.SetMediaStepPolicy(() => p);
        return sched;
    }

    private static SequenceState Sequence(string id, int prompt, PromptMediaSpan[]? spans = null, int maxNew = 4)
        => new(id, Enumerable.Range(1, prompt).ToList(), maxNew, BlockSize, SamplingConfig.Greedy, mediaSpans: spans);

    /// <summary>A request that has finished its prompt and decodes: the others' prompts are then prefilled beside it.</summary>
    private static SequenceState AddDecoder(ContinuousBatchScheduler sched, string id = "decoder")
    {
        var decoder = Sequence(id, 4, maxNew: 1000);
        sched.Submit(decoder);
        Run(sched, sched.Schedule(), null);
        Assert.Equal(4, decoder.NumComputedTokens);
        return decoder;
    }

    /// <summary>What adopting a cached prefix leaves: the request holds the prefix's blocks and has computed its tokens.</summary>
    private static void Continue(ContinuousBatchScheduler sched, SequenceState seq, int reused)
    {
        foreach (var block in sched.Pool.AllocateNew((reused + BlockSize - 1) / BlockSize)!)
            seq.BlockTable.AppendBlock(block);
        seq.AdvanceComputedTokens(reused);
    }

    /// <summary>What the executor does with a step: every work's tokens are computed (a decode work's token drawn first).
    /// <paramref name="steps"/> takes each prefill work as (request, first position, tokens).</summary>
    private static void Run(ContinuousBatchScheduler sched, SchedulerOutput output, List<(string Id, int Start, int Tokens)>? steps)
    {
        foreach (var work in output.ScheduledWork)
        {
            if (work.IsPrefill) steps?.Add((work.Sequence.RequestId, work.Sequence.NumComputedTokens, work.NumScheduledTokens));
            else work.Sequence.AppendOutputToken(1);
            work.Sequence.AdvanceComputedTokens(work.NumScheduledTokens);
        }
    }

    /// <summary>The prefill steps of <paramref name="prompts"/> (submitted together), until their prompts are computed.</summary>
    private static List<(string Id, int Start, int Tokens)> Plan(ContinuousBatchScheduler sched, params SequenceState[] prompts)
    {
        foreach (var seq in prompts) sched.Submit(seq);
        var steps = new List<(string, int, int)>();
        for (int guard = 0; guard < 100_000 && prompts.Any(seq => seq.NumComputedTokens < seq.PromptTokens.Count); guard++)
            Run(sched, sched.Schedule(), steps);
        Assert.All(prompts, seq => Assert.True(seq.NumComputedTokens >= seq.PromptTokens.Count, $"{seq.RequestId} did not finish its prompt"));
        return steps;
    }

    private static (int Start, int Tokens)[] Of(List<(string Id, int Start, int Tokens)> steps, string id = "media")
        => steps.Where(s => s.Id == id).Select(s => (s.Start, s.Tokens)).ToArray();

    private static void AssertNoGroupIsCut(IEnumerable<(int Start, int Tokens)> steps, PromptMediaSpan[] spans, MediaStepPolicy policy)
    {
        foreach (var (start, tokens) in steps)
            Assert.False(MediaStepPlanner.TryGetSplitGroup(spans, policy, start + tokens, out int a, out int b),
                $"the step [{start}, {start + tokens}) ends inside the group [{a}, {b})");
    }

    /// <summary>The measured case: one 256-token image in a 337-token prompt. Alone it is one step. Beside a decoding
    /// request the 256-token cap ended the first step 15 rows before the image's end; now that step takes the image whole
    /// (its 14 text tokens first), under either kind of group.</summary>
    [Fact]
    public void AnImageBesideADecodingRequestIsOneStep()
    {
        var (spans, prompt) = Images(1);
        foreach (MediaStepPolicy policy in new[] { MediaStepPolicy.WholeSpans, Windows512 })
        {
            var alone = Scheduler(Config(), policy);
            Assert.Equal(new[] { (0, prompt) }, Of(Plan(alone, Sequence("media", prompt, spans))));

            var busy = Scheduler(Config(), policy);
            AddDecoder(busy);
            var steps = Of(Plan(busy, Sequence("media", prompt, spans)));
            Assert.Equal(new[] { (0, 272), (272, 65) }, steps);
            AssertNoGroupIsCut(steps, spans, policy);
        }

        // What it was (and is for a model whose media rows are causal): the cap, inside the image.
        var causal = Scheduler(Config(), MediaStepPolicy.Any);
        AddDecoder(causal);
        Assert.Equal(new[] { (0, 256), (256, 81) }, Of(Plan(causal, Sequence("media", prompt, spans))));
    }

    /// <summary>Six frames (the measured video questions, 1,637 tokens): the steps beside a decoding request are the grid's
    /// windows under joint windows, which is where the model cuts the lone request's one step, and an image each under whole
    /// spans.</summary>
    [Fact]
    public void FramesBesideADecodingRequestKeepTheirGroups()
    {
        var (spans, prompt) = Images(6);
        Assert.Equal(1637, prompt);

        var alone = Scheduler(Config(), Windows512);
        Assert.Equal(new[] { (0, 1637) }, Of(Plan(alone, Sequence("media", prompt, spans))));

        var busy = Scheduler(Config(), Windows512);
        AddDecoder(busy);
        var steps = Of(Plan(busy, Sequence("media", prompt, spans)));
        Assert.Equal(new[] { (0, 512), (512, 512), (1024, 512), (1536, 101) }, steps);
        AssertNoGroupIsCut(steps, spans, Windows512);

        var blocks = Scheduler(Config(), MediaStepPolicy.WholeSpans);
        AddDecoder(blocks);
        steps = Of(Plan(blocks, Sequence("media", prompt, spans)));
        Assert.Equal(new[] { (0, 272), (272, 260), (532, 260), (792, 260), (1052, 260), (1312, 260), (1572, 65) }, steps);
        AssertNoGroupIsCut(steps, spans, MediaStepPolicy.WholeSpans);
    }

    /// <summary>Text-only prompts keep the plan they had, whatever the model's policy; so does a media prompt of a model
    /// whose media rows are causal.</summary>
    [Fact]
    public void TextOnlyAndCausalPlansAreUnchanged()
    {
        var (spans, mediaPrompt) = Images(6);
        foreach (int prompt in new[] { 7, 256, 300, 1637, 5000 })
            foreach (bool beside in new[] { false, true })
            {
                var plans = new List<(int, int)[]>();
                foreach (MediaStepPolicy? policy in new MediaStepPolicy?[] { null, MediaStepPolicy.Any, MediaStepPolicy.WholeSpans, Windows512 })
                {
                    var sched = Scheduler(Config(), policy);
                    if (beside) AddDecoder(sched);
                    plans.Add(Of(Plan(sched, Sequence("media", prompt))));
                }
                Assert.All(plans, plan => Assert.Equal(plans[0], plan));
            }

        foreach (bool beside in new[] { false, true })
        {
            var before = Scheduler(Config(), null);
            var causal = Scheduler(Config(), MediaStepPolicy.Any);
            if (beside)
            {
                AddDecoder(before);
                AddDecoder(causal);
            }
            Assert.Equal(Of(Plan(before, Sequence("media", mediaPrompt, spans))), Of(Plan(causal, Sequence("media", mediaPrompt, spans))));
        }
    }

    /// <summary>A span longer than what a step carries is one step all the same: longer than the cap beside decode steps, and
    /// longer than the step's token budget (TS_SCHED_MAX_BATCHED_TOKENS). The budget chooses a step's size; a span cut to it
    /// would be read wrong. The request is not refused, and the decoding one keeps its token in every step.</summary>
    [Theory]
    [InlineData(1024)]   // a whole step holds the clip
    [InlineData(512)]
    [InlineData(64)]
    public void ASpanLongerThanAStepIsOneStep(int budget)
    {
        var spans = new[] { new PromptMediaSpan(100, 1000, "long clip") };
        foreach (bool beside in new[] { false, true })
            foreach (MediaStepPolicy policy in new[] { MediaStepPolicy.WholeSpans, Windows512 })
            {
                var sched = Scheduler(Config(batched: budget), policy);
                if (beside) AddDecoder(sched);
                var media = Sequence("media", 1100, spans);
                sched.Submit(media);
                var ran = new List<(string Id, int Start, int Tokens)>();
                for (int guard = 0; guard < 200 && media.NumComputedTokens < 1100; guard++)
                {
                    SchedulerOutput output = sched.Schedule();
                    if (beside) Assert.Contains(output.ScheduledWork, work => !work.IsPrefill && work.Sequence.RequestId == "decoder");
                    Run(sched, output, ran);
                }
                Assert.Equal(1100, media.NumComputedTokens);
                var steps = Of(ran);
                AssertNoGroupIsCut(steps, spans, policy);
                // The clip is one step, or one a window of the grid; the text around it keeps to the budget.
                foreach (var (from, tokens) in steps)
                    if (from < 100 || from >= 1000) Assert.True(tokens <= budget, $"a text step of {tokens} tokens, budget {budget}");
                if (beside || budget == 64)
                    Assert.Equal(policy == Windows512 ? new[] { (100, 412), (512, 488) } : new[] { (100, 900) },
                        steps.Where(step => step.Start >= 100 && step.Start < 1000));
            }
    }

    /// <summary>A group larger than what a step has left behind other prompt work waits for the next step and goes first
    /// there; it is not cut to the room that was left.</summary>
    [Theory]
    [InlineData(1024)]
    [InlineData(512)]   // a clip is longer than any step's budget: still one clip a step
    public void AGroupWaitsForAStepWithRoom(int budget)
    {
        var spans = new[] { new PromptMediaSpan(0, 900, "long clip") };
        var sched = Scheduler(Config(batched: budget), MediaStepPolicy.WholeSpans);
        AddDecoder(sched);
        var steps = Plan(sched, Sequence("first", 964, spans), Sequence("second", 964, spans));
        // One clip a step: the second request's waits while the first's takes the step.
        Assert.Equal(new[] { (0, 900), (900, 64) }, Of(steps, "first"));
        Assert.Equal(new[] { (0, 900), (900, 64) }, Of(steps, "second"));
        Assert.True(steps.FindIndex(s => s.Id == "second") > steps.FindIndex(s => s.Id == "first"));
    }

    /// <summary>The mixed-step bound on prompt tokens (TS_SCHED_MIXED_PREFILL_TOKENS) holds whole groups: a group larger
    /// than it is the step's only prompt work, not a piece of it.</summary>
    [Fact]
    public void TheMixedStepBoundDoesNotCutAGroup()
    {
        var (spans, prompt) = Images(2);
        var sched = Scheduler(Config(mixed: 128, chunk: 128), Windows512);
        AddDecoder(sched);
        var steps = Of(Plan(sched, Sequence("media", prompt, spans)));
        AssertNoGroupIsCut(steps, spans, Windows512);
        Assert.Equal(new[] { (0, 14), (14, 498), (512, 85) }, steps);
    }

    /// <summary>The canonical chunk (prompts computed in the same chunks alone and beside others) keeps groups whole too,
    /// and is still the same plan alone and beside a decoding request.</summary>
    [Fact]
    public void TheCanonicalChunkKeepsGroupsWhole()
    {
        var (spans, prompt) = Images(3);
        var plans = new List<(int, int)[]>();
        foreach (bool beside in new[] { false, true })
        {
            var sched = Scheduler(Config(), Windows512);
            sched.SetCanonicalPrefillChunk(256);
            if (beside) AddDecoder(sched);
            plans.Add(Of(Plan(sched, Sequence("media", prompt, spans))));
            AssertNoGroupIsCut(plans[^1], spans, Windows512);
        }
        Assert.Equal(plans[0], plans[1]);
        Assert.Equal((0, 512), plans[0][0]);
    }

    /// <summary>A request that continues a cached prefix starts in the middle of its prompt: its steps from there keep
    /// the groups whole, and one that starts inside a group (a state rewound there) takes the group's rest in one step.</summary>
    [Fact]
    public void AContinuedPromptKeepsItsGroups()
    {
        var (spans, prompt) = Images(6);
        foreach (int reused in new[] { 14, 512, 1024, 1536, 1600 })   // ends the reuse check allows (AReusedPrefixEndsInsideNoGroup)
        {
            Assert.Equal(reused, MediaStepPlanner.ClampReusablePrefix(spans, Windows512, reused));
            var sched = Scheduler(Config(), Windows512);
            AddDecoder(sched);
            var media = Sequence("media", prompt, spans);
            Continue(sched, media, reused);
            var steps = Of(Plan(sched, media));
            Assert.Equal(reused, steps[0].Start);
            AssertNoGroupIsCut(steps, spans, Windows512);
        }

        var inside = Scheduler(Config(), Windows512);
        AddDecoder(inside);
        var rewound = Sequence("media", prompt, spans);
        Continue(inside, rewound, 300);
        Assert.Equal((300, 212), Of(Plan(inside, rewound))[0]);   // the rest of [14, 512)
    }

    /// <summary>A request preempted in the middle of its prompt (an older request needed its blocks) prefills again when it
    /// is admitted again: the same groups, whole.</summary>
    [Fact]
    public void APreemptedPromptKeepsItsGroups()
    {
        var (spans, prompt) = Images(6);
        // 107 blocks: the decoder's 4 and the media prompt's 103, so the decoder's growth takes the prompt's blocks back.
        var cfg = Config(batched: 1024, blocks: 107);
        var sched = Scheduler(cfg, Windows512);
        var decoder = Sequence("decoder", 63, maxNew: 1600);
        sched.Submit(decoder);
        Run(sched, sched.Schedule(), null);
        var media = Sequence("media", prompt, spans);
        sched.Submit(media);

        var steps = new List<(string Id, int Start, int Tokens)>();
        bool preempted = false;
        for (int guard = 0; guard < 2000 && !preempted; guard++)
        {
            var output = sched.Schedule();
            preempted = output.PreemptedRequestIds.Contains("media");
            Run(sched, output, steps);
        }
        Assert.True(preempted, "the decoder's growth never took the prompt's blocks: the case does not show a preemption");
        Assert.Equal(0, media.NumComputedTokens);
        Assert.NotEmpty(Of(steps));
        AssertNoGroupIsCut(Of(steps), spans, Windows512);

        // The decoder ends and another request arrives: the prompt is admitted again, from its start, and prefills beside
        // the newcomer (its first step with the newcomer's prompt, the rest beside its decode steps).
        sched.NotifyStop(decoder, SequenceStatus.FinishedStopped, "stop", new SchedulerOutput());
        sched.Submit(Sequence("second decoder", 4, maxNew: 1000));
        var again = new List<(string Id, int Start, int Tokens)>();
        for (int guard = 0; guard < 2000 && media.NumComputedTokens < prompt; guard++)
            Run(sched, sched.Schedule(), again);
        Assert.Equal(new[] { (0, 512), (512, 512), (1024, 512), (1536, 101) }, Of(again));
        AssertNoGroupIsCut(Of(again), spans, Windows512);
    }
}
