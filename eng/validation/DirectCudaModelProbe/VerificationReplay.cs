// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using TensorSharp;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;

internal static class VerificationReplay
{
    private sealed record Window(int[] Tokens, int Kept);

    internal static void Run(ModelBase model, BackendType backend, Dictionary<string, string> options, int prefill,
        int maxContext, double loadMs, string output)
    {
        if (model is not IUnifiedBatchModel { SupportsUnifiedBatching: true } unified || model is not IBatchedSpeculativeTarget verify)
            throw new NotSupportedException("This model does not expose unified verification.");

        int Integer(string name, int fallback)
            => int.Parse(options.GetValueOrDefault(name, fallback.ToString(CultureInfo.InvariantCulture)), CultureInfo.InvariantCulture);
        int measured = Integer("verify-steps", 64), warm = Integer("verify-warm-steps", 8), chunk = Integer("prefill-chunk", 4096);
        int keep = Integer("verify-keep", 1);
        int[] widths = options["verify-widths"].Split(',').Select(value => int.Parse(value, CultureInfo.InvariantCulture)).ToArray();
        if (measured < 1 || warm < 0 || chunk < 1 || keep < 0
            || widths.Any(width => width < Math.Max(1, keep) || width > verify.BatchedSpecWindow(1)))
            throw new ArgumentException("Invalid verification schedule or unsupported window width.");

        string text = options.TryGetValue("verify-prompt-file", out string? path) ? File.ReadAllText(path)
            : "Build a hash map of city names. Preserve insertion order in the output and handle duplicate entries. "
            + "The weather on Monday was clear; on Tuesday the ferry was delayed. Return the completed analysis. ";
        int[] source = model.Tokenizer.Encode(text, addSpecial: true).ToArray();
        if (source.Length == 0) throw new InvalidOperationException("The prompt tokenizes to no tokens.");
        int[] prompt = new int[prefill];
        for (int i = 0; i < prompt.Length; i++) prompt[i] = source[i % source.Length];

        var runs = new List<object>();
        foreach (int width in widths)
        {
            var windows = new Window[checked(warm + measured)];
            int committed = 0;
            for (int step = 0; step < windows.Length; step++)
            {
                int kept = keep > 0 ? keep : (step % 3) switch { 0 => 1, 1 => (width + 1) / 2, _ => width };
                var tokens = new int[width];
                for (int row = 0; row < width; row++)
                    tokens[row] = source[(committed + row + (row < kept ? 0 : 17 + step)) % source.Length];
                windows[step] = new Window(tokens, kept);
                committed = checked(committed + kept);
            }
            int reservation = checked(prefill + committed + width + 1);
            if (reservation > maxContext) throw new ArgumentException("Verification schedule exceeds max-context.");

            string request = "fixed-verify";
            string[] ids = [request];
            var starts = new int[1];
            var keeps = new int[1];
            var last = new float[1][];
            var drawn = new int[width];
            var verifyMs = new double[windows.Length];
            var commitMs = new double[windows.Length];
            using var draws = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            int position = 0;
            if (unified.EnsureSequenceSlot(request, reservation) != 0)
                throw new InvalidOperationException("The benchmark expected an empty slot.");
            try
            {
                for (int start = 0; start < prompt.Length; start += chunk)
                {
                    if (options.ContainsKey("draft-model") && model is IDraftHead follower)
                        follower.FollowPlainPrompt(request, prompt.Length);
                    starts[0] = start;
                    int[] tokens = prompt.AsSpan(start, Math.Min(chunk, prompt.Length - start)).ToArray();
                    if (!unified.TryForwardUnified(ids, [tokens], starts, last))
                        throw new InvalidOperationException($"Unified prefill declined at {start}.");
                }
                position = prompt.Length;
                verify.BindDraftState(request);
                for (int step = 0; step < windows.Length; step++)
                {
                    Window window = windows[step];
                    starts[0] = position;
                    keeps[0] = window.Kept;
                    long started = Stopwatch.GetTimestamp();
                    long verified;
                    using (verify.BeginBatchedSpeculation())
                    {
                        if (!verify.TryBatchedSpecVerify(ids, starts, width, window.Tokens, drawn, null))
                            throw new InvalidOperationException($"Verification width {width} declined at {position}.");
                        verified = Stopwatch.GetTimestamp();
                        verify.CommitBatchedSpecVerify(ids, starts, keeps);
                    }
                    long ended = Stopwatch.GetTimestamp();
                    verifyMs[step] = Stopwatch.GetElapsedTime(started, verified).TotalMilliseconds;
                    commitMs[step] = Stopwatch.GetElapsedTime(verified, ended).TotalMilliseconds;
                    draws.AppendData(MemoryMarshal.AsBytes(drawn.AsSpan()));
                    position += window.Kept;
                }

                long free = 0, total = 0;
                bool hasMemory = backend == BackendType.GgmlCuda && GgmlBasicOps.TryGetDeviceMemoryInfo(out free, out total);
                starts[0] = position;
                var continuation = new float[model.Config.VocabSize];
                using (verify.BeginBatchedSpeculation())
                {
                    if (!verify.TryBatchedSpecVerifyLogits(ids, starts, 1, [source[committed % source.Length]], continuation, null))
                        throw new InvalidOperationException("Continuation verification declined.");
                    keeps[0] = 1;
                    verify.CommitBatchedSpecVerify(ids, starts, keeps);
                }
                runs.Add(new
                {
                    width, warm_steps = warm, measured_steps = measured, keeps = windows.Select(window => window.Kept),
                    proposals_sha256 = Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(windows))),
                    predictions_sha256 = Convert.ToHexString(draws.GetHashAndReset()),
                    continuation_logits_sha256 = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(continuation.AsSpan()))),
                    continuation_argmax = Array.IndexOf(continuation, continuation.Max()),
                    verify_ms = verifyMs, commit_ms = commitMs,
                    warm_verify_ms_per_row = Median(verifyMs, warm) / width, warm_commit_median_ms = Median(commitMs, warm),
                    cuda_used_bytes_after_windows = hasMemory ? (long?)(total - free) : null,
                });
            }
            finally
            {
                verify.ReleaseDraftState(request);
                unified.ReleaseSequenceState(request);
            }
        }
        var report = new
        {
            scope = "Fixed target tokens and accepted prefix lengths. Wall time excludes proposing and HTTP. The first steps are retained separately as warm-up data.",
            backend = backend.ToString(), architecture = model.Config.Architecture, prefill, prefill_chunk = chunk, model_load_ms = loadMs,
            prompt_sha256 = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(prompt.AsSpan()))), runs,
        };
        File.WriteAllText(output, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }) + Environment.NewLine);
        Console.WriteLine("report=" + output);
    }

    private static double Median(double[] values, int start)
    {
        double[] sorted = values[start..];
        Array.Sort(sorted);
        return (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
    }
}
