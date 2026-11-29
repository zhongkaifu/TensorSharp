// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Diagnostics.Metrics;
using System.Linq;
using TensorSharp.Runtime.Telemetry;

namespace InferenceWeb.Tests.Telemetry;

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class TelemetryGlobalStateCollection
{
    /// <summary>Tests that change process-wide telemetry switches or the environment.</summary>
    public const string Name = "Telemetry global state";
}

/// <summary>
/// One generation's span tree and metrics, observed through a real ActivityListener and
/// MeterListener. Each test uses its own model name, because other tests running in
/// parallel may record on the same sources.
/// </summary>
[Collection(TelemetryGlobalStateCollection.Name)]
public sealed class GenAiRequestTelemetryTests : IDisposable
{
    private readonly ConcurrentQueue<Activity> _stopped = new();
    private readonly ConcurrentQueue<(string Instrument, double Value, Dictionary<string, object?> Tags)> _measurements = new();
    private readonly ActivityListener _activities;
    private readonly MeterListener _meters;

    public GenAiRequestTelemetryTests()
    {
        _activities = new ActivityListener
        {
            ShouldListenTo = s => s.Name.StartsWith(TensorSharpTelemetry.NamePrefix, StringComparison.Ordinal),
            Sample = (ref ActivityCreationOptions<ActivityContext> _) => ActivitySamplingResult.AllDataAndRecorded,
            ActivityStopped = a => _stopped.Enqueue(a),
        };
        ActivitySource.AddActivityListener(_activities);

        _meters = new MeterListener
        {
            InstrumentPublished = (instrument, listener) =>
            {
                if (instrument.Meter.Name == TensorSharpTelemetry.MeterName)
                    listener.EnableMeasurementEvents(instrument);
            },
        };
        _meters.SetMeasurementEventCallback<double>((i, v, tags, _) => Record(i, v, tags));
        _meters.SetMeasurementEventCallback<long>((i, v, tags, _) => Record(i, v, tags));
        _meters.SetMeasurementEventCallback<int>((i, v, tags, _) => Record(i, v, tags));
        _meters.Start();
    }

    private void Record(Instrument instrument, double value, ReadOnlySpan<KeyValuePair<string, object?>> tags)
    {
        var map = new Dictionary<string, object?>(StringComparer.Ordinal);
        foreach (var tag in tags) map[tag.Key] = tag.Value;
        _measurements.Enqueue((instrument.Name, value, map));
    }

    public void Dispose()
    {
        _activities.Dispose();
        _meters.Dispose();
        TensorSharpTelemetry.ConfigureCaptureMessageContent(null);
    }

    private static void Near(TimeSpan expected, TimeSpan actual) =>
        Assert.InRange(Math.Abs((expected - actual).TotalMilliseconds), 0, 1.0);

    private static void Near(DateTime expected, DateTime actual) =>
        Assert.InRange(Math.Abs((expected - actual).TotalMilliseconds), 0, 1.0);

    private List<(string Instrument, double Value, Dictionary<string, object?> Tags)> Measurements(string model, string instrument) =>
        _measurements.Where(m => m.Instrument == instrument && Equals(m.Tags.GetValueOrDefault(TelemetryAttributes.GenAiRequestModel), model)).ToList();

    private static string NewModel() => "test-model-" + Guid.NewGuid().ToString("N")[..8];

    [Fact]
    public void FloatSamplingValuesGoOnTheSpanAsTheyWereWritten()
    {
        string model = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, "ggml_cuda"))
            telemetry.SetSampling(512, 0.7f, 0.8f, 20, 1);

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        // Widened, 0.7f is 0.699999988079071 and 0.8f 0.800000011920929.
        Assert.Equal(0.7, chat.GetTagItem(TelemetryAttributes.GenAiRequestTemperature));
        Assert.Equal(0.8, chat.GetTagItem(TelemetryAttributes.GenAiRequestTopP));
        Assert.Equal(20, chat.GetTagItem(TelemetryAttributes.GenAiRequestTopK));
        Assert.Equal(1L, chat.GetTagItem(TelemetryAttributes.GenAiRequestSeed));
    }

    [Theory]
    [InlineData(0.7f, 0.7)]
    [InlineData(1f, 1.0)]
    [InlineData(0f, 0.0)]
    [InlineData(0.95f, 0.95)]
    [InlineData(0.123456789f, 0.12345679)]
    public void AsWrittenIsTheFloatsShortestDecimal(float value, double expected) =>
        Assert.Equal(expected, GenAiRequestTelemetry.AsWritten(value));

    [Fact]
    public void ACompletedChatHasItsSpanPhasesUsageAndMetrics()
    {
        string model = NewModel();
        string? previousProtocol = TelemetryContext.Protocol;
        TelemetryContext.Protocol = "openai";
        DateTime submitted, scheduled, first, end;
        try
        {
            using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, "ggml_cuda"))
            {
                telemetry.SetSampling(256, 0.7, 0.9, 40);
                submitted = telemetry.StartedAtUtc.AddMilliseconds(5);
                scheduled = submitted.AddMilliseconds(20);
                first = scheduled.AddMilliseconds(100);
                end = first.AddMilliseconds(900);
                telemetry.RecordEnginePhases(submitted, scheduled, first, end,
                    prefillTicks: Stopwatch.Frequency / 10, decodeTicks: Stopwatch.Frequency / 2);
                telemetry.RecordUsage(inputTokens: 120, outputTokens: 10, cachedTokens: 100, "stop", first, end);
            }
        }
        finally
        {
            TelemetryContext.Protocol = previousProtocol;
        }

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal(ActivityKind.Internal, chat.Kind);
        Assert.Equal("chat", chat.GetTagItem(TelemetryAttributes.GenAiOperationName));
        Assert.Equal("openai", chat.GetTagItem(TelemetryAttributes.Protocol));
        Assert.Equal(256, chat.GetTagItem(TelemetryAttributes.GenAiRequestMaxTokens));
        Assert.Equal(120, chat.GetTagItem(TelemetryAttributes.GenAiUsageInputTokens));
        Assert.Equal(10, chat.GetTagItem(TelemetryAttributes.GenAiUsageOutputTokens));
        Assert.Equal(100, chat.GetTagItem(TelemetryAttributes.GenAiUsageCacheReadInputTokens));
        Assert.Equal(TelemetryAttributes.OutcomeCompleted, chat.GetTagItem(TelemetryAttributes.Outcome));

        var children = _stopped.Where(a => a.ParentSpanId == chat.SpanId).ToDictionary(a => a.DisplayName);
        Assert.Equal(new[] { "inference.decode", "inference.prefill", "inference.queue" }, children.Keys.OrderBy(k => k));
        Near(submitted, children["inference.queue"].StartTimeUtc);
        Near(scheduled - submitted, children["inference.queue"].Duration);
        Near(first - scheduled, children["inference.prefill"].Duration);
        Near(end - first, children["inference.decode"].Duration);
        Assert.Equal(100.0, (double)children["inference.prefill"].GetTagItem(TelemetryAttributes.ComputePrefillMs)!, 1);

        var duration = Assert.Single(Measurements(model, "gen_ai.server.request.duration"));
        Assert.Equal(TelemetryAttributes.OutcomeCompleted, duration.Tags[TelemetryAttributes.Outcome]);
        Assert.False(duration.Tags.ContainsKey(TelemetryAttributes.ErrorType));
        Assert.Single(Measurements(model, "gen_ai.server.time_to_first_token"));
        var tpot = Assert.Single(Measurements(model, "gen_ai.server.time_per_output_token"));
        Assert.Equal(0.1, tpot.Value, 3); // 900 ms over the 9 tokens after the first
        var tokens = Measurements(model, "tensorsharp.tokens");
        Assert.Equal(120, tokens.Single(t => Equals(t.Tags[TelemetryAttributes.TokenType], "input")).Value);
        Assert.Equal(10, tokens.Single(t => Equals(t.Tags[TelemetryAttributes.TokenType], "output")).Value);
        Assert.Equal(100, Assert.Single(Measurements(model, "tensorsharp.tokens.cache_read")).Value);
    }

    [Fact]
    public void AReplyThatReasonedHasItsReasoningAndAnswerUnderDecode()
    {
        string model = NewModel();
        DateTime first, closed, end;
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, "ggml_cuda"))
        {
            DateTime scheduled = telemetry.StartedAtUtc.AddMilliseconds(10);
            first = scheduled.AddMilliseconds(100);
            closed = first.AddMilliseconds(600);
            end = closed.AddMilliseconds(200);
            telemetry.RecordEnginePhases(scheduled, scheduled, first, end);
            telemetry.RecordUsage(inputTokens: 50, outputTokens: 40, cachedTokens: 0, "stop", first, end);
            telemetry.RecordReasoning(requested: true, reasoningTokens: 30, outputTokens: 40,
                TelemetryAttributes.ReasoningClosedByBudget, tokenLimit: 28, first, closed, end);
        }

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal(true, chat.GetTagItem(TelemetryAttributes.ReasoningRequested));
        Assert.Equal(30, chat.GetTagItem(TelemetryAttributes.GenAiUsageReasoningOutputTokens));
        Assert.Equal("budget", chat.GetTagItem(TelemetryAttributes.ReasoningClosedBy));
        Assert.Equal(28, chat.GetTagItem(TelemetryAttributes.ReasoningTokenLimit));
        Assert.Equal(600.0, (double)chat.GetTagItem(TelemetryAttributes.ReasoningDurationMs)!, 1);
        Assert.Equal((closed - chat.StartTimeUtc).TotalMilliseconds,
            (double)chat.GetTagItem(TelemetryAttributes.TimeToAnswerMs)!, 0);

        var decode = Assert.Single(_stopped, a => a.ParentSpanId == chat.SpanId && a.DisplayName == "inference.decode");
        var phases = _stopped.Where(a => a.ParentSpanId == decode.SpanId).ToDictionary(a => a.DisplayName);
        Assert.Equal(new[] { "inference.answer", "inference.reasoning" }, phases.Keys.OrderBy(k => k));
        Activity reasoning = phases["inference.reasoning"], answer = phases["inference.answer"];
        Near(first, reasoning.StartTimeUtc);
        Near(closed - first, reasoning.Duration);
        Near(closed, answer.StartTimeUtc);
        Near(end - closed, answer.Duration);
        Assert.Equal(30, reasoning.GetTagItem(TelemetryAttributes.GenAiUsageReasoningOutputTokens));
        Assert.Equal("budget", reasoning.GetTagItem(TelemetryAttributes.ReasoningClosedBy));
        Assert.Equal(28, reasoning.GetTagItem(TelemetryAttributes.ReasoningTokenLimit));
        Assert.Equal(10, answer.GetTagItem(TelemetryAttributes.AnswerOutputTokens));

        Assert.Equal(30, Assert.Single(Measurements(model, "tensorsharp.tokens.reasoning")).Value);
        var requests = Assert.Single(Measurements(model, "tensorsharp.reasoning.requests"));
        Assert.Equal("budget", requests.Tags[TelemetryAttributes.ReasoningClosedBy]);
        var duration = Assert.Single(Measurements(model, "tensorsharp.reasoning.duration"));
        Assert.Equal(0.6, duration.Value, 3);
        Assert.Equal("budget", duration.Tags[TelemetryAttributes.ReasoningClosedBy]);
    }

    [Fact]
    public void ReasoningStillOpenAtTheEndRunsToTheEndWithNoAnswerPhase()
    {
        string model = NewModel();
        DateTime first, end;
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, "ggml_cuda"))
        {
            DateTime scheduled = telemetry.StartedAtUtc.AddMilliseconds(10);
            first = scheduled.AddMilliseconds(100);
            end = first.AddMilliseconds(500);
            telemetry.RecordEnginePhases(scheduled, scheduled, first, end);
            telemetry.RecordReasoning(requested: true, reasoningTokens: 64, outputTokens: 64,
                TelemetryAttributes.ReasoningClosedByUnclosed, tokenLimit: null, first, endUtc: null, end);
        }

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal("unclosed", chat.GetTagItem(TelemetryAttributes.ReasoningClosedBy));
        Assert.Null(chat.GetTagItem(TelemetryAttributes.TimeToAnswerMs));
        Assert.Null(chat.GetTagItem(TelemetryAttributes.ReasoningDurationMs));
        Assert.Null(chat.GetTagItem(TelemetryAttributes.ReasoningTokenLimit));
        var decode = Assert.Single(_stopped, a => a.ParentSpanId == chat.SpanId && a.DisplayName == "inference.decode");
        var reasoning = Assert.Single(_stopped, a => a.ParentSpanId == decode.SpanId);
        Assert.Equal("inference.reasoning", reasoning.DisplayName);
        Near(end - first, reasoning.Duration);
        Assert.Equal("unclosed", Assert.Single(Measurements(model, "tensorsharp.reasoning.requests")).Tags[TelemetryAttributes.ReasoningClosedBy]);
        Assert.Empty(Measurements(model, "tensorsharp.reasoning.duration"));
    }

    [Fact]
    public void AReplyThatDidNotReasonRecordsOnlyWhetherReasoningWasAsked()
    {
        string model = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, "ggml_cuda"))
        {
            DateTime scheduled = telemetry.StartedAtUtc.AddMilliseconds(10);
            DateTime first = scheduled.AddMilliseconds(100), end = first.AddMilliseconds(100);
            telemetry.RecordEnginePhases(scheduled, scheduled, first, end);
            telemetry.RecordReasoning(requested: false, reasoningTokens: 0, outputTokens: 12, null, null, null, null, end);
        }

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal(false, chat.GetTagItem(TelemetryAttributes.ReasoningRequested));
        Assert.Null(chat.GetTagItem(TelemetryAttributes.GenAiUsageReasoningOutputTokens));
        Assert.Null(chat.GetTagItem(TelemetryAttributes.ReasoningClosedBy));
        Assert.DoesNotContain(_stopped, a => a.DisplayName is "inference.reasoning" or "inference.answer"
            && a.TraceId == chat.TraceId);
        Assert.Empty(Measurements(model, "tensorsharp.tokens.reasoning"));
        Assert.Empty(Measurements(model, "tensorsharp.reasoning.requests"));
    }

    [Fact]
    public void APreemptedSequenceNeverGetsANegativePrefill()
    {
        string model = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, null))
        {
            DateTime submitted = DateTime.UtcNow;
            // First token before the (re-)admission timestamp: the split is unknowable.
            telemetry.RecordEnginePhases(submitted, submitted.AddMilliseconds(500), submitted.AddMilliseconds(200),
                submitted.AddMilliseconds(900), preemptions: 2);
        }

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal(2, chat.GetTagItem(TelemetryAttributes.Preemptions));
        var children = _stopped.Where(a => a.ParentSpanId == chat.SpanId).Select(a => a.DisplayName).ToList();
        Assert.Equal(new[] { "inference.queue" }, children);
    }

    [Fact]
    public void APhaseNeverStartsBeforeItsParent()
    {
        string model = NewModel();
        DateTime early = DateTime.UtcNow.AddMilliseconds(-50); // e.g. SubmittedAt stamped before the span started
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, null))
            telemetry.RecordEnginePhases(early, null, null, DateTime.UtcNow.AddMilliseconds(10));

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        var queue = Assert.Single(_stopped, a => a.ParentSpanId == chat.SpanId);
        Assert.True(queue.StartTimeUtc >= chat.StartTimeUtc, $"queue starts {queue.StartTimeUtc:O}, parent {chat.StartTimeUtc:O}");
    }

    [Fact]
    public void ARequestAbortedBeforeSchedulingHasOnlyAQueueSpan()
    {
        string model = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, null))
        {
            telemetry.RecordEnginePhases(DateTime.UtcNow, null, null, DateTime.UtcNow.AddMilliseconds(30));
            telemetry.MarkCancelled();
        }

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal(TelemetryAttributes.OutcomeCancelled, chat.GetTagItem(TelemetryAttributes.Outcome));
        Assert.Equal(new[] { "inference.queue" }, _stopped.Where(a => a.ParentSpanId == chat.SpanId).Select(a => a.DisplayName));
    }

    [Fact]
    public void TheSpanCarriesTheRequestsOwnPrefillAndDecodeRates()
    {
        string model = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, null))
        {
            DateTime scheduled = telemetry.StartedAtUtc.AddMilliseconds(10);
            DateTime first = scheduled.AddMilliseconds(500);
            DateTime end = first.AddSeconds(2);
            // 3,000 prompt tokens, 1,000 cached: 2,000 prefilled in half a second; 41 tokens out,
            // 40 after the first in two seconds.
            telemetry.RecordThroughput(inputTokens: 3000, cachedTokens: 1000, outputTokens: 41, scheduled, first, end);
        }
        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal(2000, chat.GetTagItem(TelemetryAttributes.UncachedPromptTokens));
        Assert.Equal(4000.0, (double)chat.GetTagItem(TelemetryAttributes.PrefillTokensPerSecond)!, 1);
        Assert.Equal(20.0, (double)chat.GetTagItem(TelemetryAttributes.DecodeTokensPerSecond)!, 1);

        // A fully cached prompt has no prefill rate, and one token out has no decode rate.
        string cached = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, cached, null))
        {
            DateTime first = telemetry.StartedAtUtc.AddMilliseconds(30);
            telemetry.RecordThroughput(inputTokens: 500, cachedTokens: 600, outputTokens: 1, telemetry.StartedAtUtc, first, first.AddMilliseconds(5));
        }
        var hit = Assert.Single(_stopped, a => a.DisplayName == $"chat {cached}");
        Assert.Equal(0, hit.GetTagItem(TelemetryAttributes.UncachedPromptTokens));
        Assert.Null(hit.GetTagItem(TelemetryAttributes.PrefillTokensPerSecond));
        Assert.Null(hit.GetTagItem(TelemetryAttributes.DecodeTokensPerSecond));

        // Without a first token there are no rates at all.
        string failed = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, failed, null))
            telemetry.RecordThroughput(100, 0, 0, telemetry.StartedAtUtc, null, telemetry.StartedAtUtc.AddSeconds(1));
        var none = Assert.Single(_stopped, a => a.DisplayName == $"chat {failed}");
        Assert.Equal(100, none.GetTagItem(TelemetryAttributes.UncachedPromptTokens));
        Assert.Null(none.GetTagItem(TelemetryAttributes.PrefillTokensPerSecond));
        Assert.Null(none.GetTagItem(TelemetryAttributes.DecodeTokensPerSecond));
    }

    [Fact]
    public void FailureRecordsTheTypeNeverTheMessageAndTimingIsOnlyForSuccess()
    {
        string model = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, null))
        {
            telemetry.RecordUsage(10, 3, 0, null, telemetry.StartedAtUtc.AddMilliseconds(50));
            telemetry.MarkFailed(new InvalidOperationException("the prompt said: my secret"));
        }

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal(ActivityStatusCode.Error, chat.Status);
        Assert.Equal("InvalidOperationException", chat.StatusDescription);
        Assert.Equal("System.InvalidOperationException", chat.GetTagItem(TelemetryAttributes.ErrorType));
        Assert.DoesNotContain(chat.TagObjects, t => t.Value is string s && s.Contains("secret", StringComparison.Ordinal));

        var duration = Assert.Single(Measurements(model, "gen_ai.server.request.duration"));
        Assert.Equal("System.InvalidOperationException", duration.Tags[TelemetryAttributes.ErrorType]);
        Assert.Empty(Measurements(model, "gen_ai.server.time_to_first_token"));
        Assert.Empty(Measurements(model, "gen_ai.server.time_per_output_token"));
        // Tokens were still processed.
        Assert.Equal(2, Measurements(model, "tensorsharp.tokens").Count);
    }

    [Fact]
    public void CancellationIsNotAFailure()
    {
        string model = NewModel();
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, null))
            telemetry.MarkFailed(new OperationCanceledException());

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.NotEqual(ActivityStatusCode.Error, chat.Status);
        Assert.Equal(TelemetryAttributes.OutcomeCancelled, chat.GetTagItem(TelemetryAttributes.Outcome));
    }

    [Fact]
    public void DisposeRecordsTheDurationOnce()
    {
        string model = NewModel();
        var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationEmbeddings, model, null);
        telemetry.Dispose();
        telemetry.Dispose();
        Assert.Single(Measurements(model, "gen_ai.server.request.duration"));
    }

    [Fact]
    public void ContentReachesTheSpanOnlyWithCaptureOn()
    {
        string model = NewModel();
        int built = 0;
        TensorSharpTelemetry.ConfigureCaptureMessageContent(false);
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, null))
            telemetry.SetInputMessages(() => { built++; return "[]"; });
        Assert.Equal(0, built);
        Assert.Null(Assert.Single(_stopped, a => a.DisplayName == $"chat {model}").GetTagItem(TelemetryAttributes.GenAiInputMessages));

        string model2 = NewModel();
        TensorSharpTelemetry.ConfigureCaptureMessageContent(true);
        using (var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model2, null))
            telemetry.SetInputMessages(() => "[{\"role\":\"user\",\"content\":\"hi\"}]");
        Assert.NotNull(Assert.Single(_stopped, a => a.DisplayName == $"chat {model2}").GetTagItem(TelemetryAttributes.GenAiInputMessages));
    }

    [Fact]
    public void InternalCallsAndRoundsAreMarked()
    {
        string model = NewModel();
        string? previousOrigin = TelemetryContext.Origin;
        int? previousRound = TelemetryContext.Round;
        try
        {
            TelemetryContext.Origin = "knowledge-rerank";
            TelemetryContext.Round = 3;
            using var telemetry = GenAiRequestTelemetry.Start(TelemetryAttributes.OperationChat, model, null);
        }
        finally
        {
            TelemetryContext.Origin = previousOrigin;
            TelemetryContext.Round = previousRound;
        }

        var chat = Assert.Single(_stopped, a => a.DisplayName == $"chat {model}");
        Assert.Equal("knowledge-rerank", chat.GetTagItem(TelemetryAttributes.Origin));
        Assert.Equal(true, chat.GetTagItem(TelemetryAttributes.Internal));
        Assert.Equal(3, chat.GetTagItem(TelemetryAttributes.Round));
        Assert.Equal("knowledge-rerank", Assert.Single(Measurements(model, "gen_ai.server.request.duration")).Tags[TelemetryAttributes.Origin]);
    }

    [Fact]
    public void ModelNamesNeverCarryAPath()
    {
        // Whatever OS the test runs on: a Windows path read on Linux, where '\' is not a
        // separator, must not keep its directories either.
        Assert.Equal("Qwen3.5-9B-Q8_0", GenAiRequestTelemetry.ModelNameFromPath(@"C:\models\Qwen3.5-9B-Q8_0.gguf"));
        Assert.Equal("Qwen3.5-9B-Q8_0", GenAiRequestTelemetry.ModelNameFromPath(@"\\server\share\users\me\Qwen3.5-9B-Q8_0.gguf"));
        Assert.Equal("gemma", GenAiRequestTelemetry.ModelNameFromPath("/srv/models/gemma.gguf"));
        Assert.Equal("gemma", GenAiRequestTelemetry.ModelNameFromPath(@"C:/models\mixed/gemma.gguf"));
        Assert.Equal("unknown", GenAiRequestTelemetry.ModelNameFromPath("  "));
        Assert.Equal("unknown", GenAiRequestTelemetry.ModelNameFromPath(@"C:\models\"));
    }
}

/// <summary>Without a listener nothing is created, so a child can never become a stray root.</summary>
public class GenAiRequestTelemetryWithoutListenerTests
{
    [Fact]
    public void NothingIsRecordedWithoutAListener()
    {
        // A source nobody listens to: use a dedicated name so a listener from another test
        // (which only subscribes to TensorSharp.*) cannot interfere.
        using var source = new ActivitySource("Unlistened." + Guid.NewGuid().ToString("N"));
        Assert.Null(source.StartActivity("x"));
    }
}
