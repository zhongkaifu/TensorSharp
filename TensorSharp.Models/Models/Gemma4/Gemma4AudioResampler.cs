// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;

namespace TensorSharp.Models;

/// <summary>Time-aligned, bandlimited PCM resampling for the Gemma audio frontend.</summary>
internal static class Gemma4AudioResampler
{
    // The Hann-windowed sinc algorithm follows torchaudio's polyphase resampler.
    // A wider filter than its six-crossing default suppresses aliases near the
    // destination Nyquist frequency. Original 16 kHz inputs are left unchanged.
    internal const int FilterWidth = 64;
    internal const double Rolloff = .99;
    private sealed record Kernel(int First, float[] Weights);
    private sealed record Plan(int Original, int Target, double Base, double Support, Kernel[] Kernels);
    private static readonly object CacheLock = new();
    private static readonly Dictionary<(int, int), Plan> Cache = new();

    internal static float[] Resample(float[] samples, int originalRate, int targetRate)
    {
        ArgumentNullException.ThrowIfNull(samples);
        if (originalRate <= 0 || targetRate <= 0) throw new ArgumentOutOfRangeException(nameof(originalRate));
        foreach (float value in samples)
            if (!float.IsFinite(value)) throw new InvalidDataException("Audio contains a non-finite sample.");
        if (originalRate == targetRate || samples.Length == 0) return samples;
        int length = checked((int)(((long)samples.Length * targetRate + originalRate - 1) / originalRate));
        Plan plan = GetPlan(originalRate, targetRate);
        var result = new float[length];
        for (int index = 0; index < length; ++index)
        {
            int phase = index % plan.Target;
            long block = (long)(index / plan.Target) * plan.Original;
            double sum = 0;
            if (plan.Kernels != null)
            {
                Kernel kernel = plan.Kernels[phase];
                long start = block + kernel.First;
                int first = (int)Math.Max(0, -start);
                int last = (int)Math.Min(kernel.Weights.Length, samples.LongLength - start);
                for (int k = first; k < last; ++k) sum += (double)samples[start + k] * kernel.Weights[k];
            }
            else
            {
                // Unusual coprime rates must not create unbounded phase caches.
                // Evaluate only the available input support, including for tiny
                // waveforms and very large declared source rates.
                double fraction = (float)phase / plan.Target;
                double center = block + fraction * plan.Original;
                int first = (int)Math.Max(0, Math.Ceiling(center - plan.Support));
                int last = (int)Math.Min(samples.LongLength - 1, Math.Floor(center + plan.Support));
                for (int source = first; source <= last; ++source)
                    sum += (double)samples[source] * Weight((source - block) / (double)plan.Original - fraction, plan);
            }
            result[index] = (float)sum;
        }
        return result;
    }

    /// <summary>
    /// The same resampling of audio that comes piece by piece: what it returns, one piece after the other, is bit for bit what
    /// <see cref="Resample"/> makes of the whole. A sample comes out as soon as every input sample that weighs into it is there,
    /// so the output stays behind the input by the filter's support (4 ms from 24 to 16 kHz).
    /// </summary>
    internal sealed class Stream
    {
        private readonly Plan _plan;    // null: the rates are equal
        private float[] _kept = new float[4096];
        private int _count;
        private long _start, _next;     // the input sample at _kept[0], the next output sample

        internal Stream(int originalRate, int targetRate)
        {
            if (originalRate <= 0 || targetRate <= 0) throw new ArgumentOutOfRangeException(nameof(originalRate));
            if (originalRate == targetRate) return;
            _plan = GetPlan(originalRate, targetRate);
            if (_plan.Kernels == null) throw new NotSupportedException($"no filter is kept for resampling {originalRate} Hz to {targetRate} Hz");
        }

        /// <summary>The output samples that <paramref name="samples"/> complete; with <paramref name="last"/>, all that remain.</summary>
        internal float[] Add(ReadOnlySpan<float> samples, bool last = false)
        {
            if (_plan == null) return samples.ToArray();
            if (_count + samples.Length > _kept.Length) Array.Resize(ref _kept, Math.Max(2 * _kept.Length, _count + samples.Length));
            samples.CopyTo(_kept.AsSpan(_count));
            _count += samples.Length;
            long end = _start + _count, length = (end * _plan.Target + _plan.Original - 1) / _plan.Original;
            var result = new List<float>((int)((long)samples.Length * _plan.Target / _plan.Original) + 2);
            while (true)
            {
                Kernel kernel = _plan.Kernels[(int)(_next % _plan.Target)];
                long from = _next / _plan.Target * _plan.Original + kernel.First;
                if (last ? _next >= length : from + kernel.Weights.Length > end)
                {
                    int done = (int)(Math.Clamp(from, _start, end) - _start);
                    _kept.AsSpan(done, _count - done).CopyTo(_kept);
                    _start += done;
                    _count -= done;
                    return result.ToArray();
                }
                double sum = 0;
                int first = (int)Math.Max(0, -from), past = (int)Math.Min(kernel.Weights.Length, end - from);
                for (int k = first; k < past; ++k) sum += (double)_kept[from - _start + k] * kernel.Weights[k];
                result.Add((float)sum);
                ++_next;
            }
        }
    }

    private static Plan GetPlan(int originalRate, int targetRate)
    {
        lock (CacheLock) if (Cache.TryGetValue((originalRate, targetRate), out var cached)) return cached;
        int a = originalRate, b = targetRate;
        while (b != 0) { int remainder = a % b; a = b; b = remainder; }
        int original = originalRate / a, target = targetRate / a;
        double baseFrequency = Math.Min(original, target) * Rolloff;
        double support = FilterWidth * original / baseFrequency;
        bool cacheable = target <= 2048 && support <= 4096 && target * (2 * support + 3) <= 1_048_576;
        var kernels = cacheable ? new Kernel[target] : null;
        var plan = new Plan(original, target, baseFrequency, support, kernels);
        if (!cacheable) return plan;
        for (int phase = 0; phase < target; ++phase)
        {
            // torchaudio's phase grid is float32 before its float64 kernel
            // construction. Retain that rounding for independent comparisons.
            double fraction = (float)phase / target;
            int first = (int)Math.Ceiling(fraction * original - support);
            int last = (int)Math.Floor(fraction * original + support);
            var weights = new float[last - first + 1];
            for (int k = 0; k < weights.Length; ++k) weights[k] = Weight((first + k) / (double)original - fraction, plan);
            kernels[phase] = new Kernel(first, weights);
        }
        lock (CacheLock)
        {
            if (Cache.TryGetValue((originalRate, targetRate), out var cached)) return cached;
            if (Cache.Count == 8)
            {
                using var keys = Cache.Keys.GetEnumerator(); keys.MoveNext(); Cache.Remove(keys.Current);
            }
            Cache.Add((originalRate, targetRate), plan);
        }
        return plan;
    }

    private static float Weight(double position, Plan plan)
    {
        double t = position * plan.Base;
        if (Math.Abs(t) >= FilterWidth) return 0;
        double window = Math.Cos(t * Math.PI / FilterWidth / 2);
        double angle = t * Math.PI;
        return (float)((angle == 0 ? 1 : Math.Sin(angle) / angle) * window * window * plan.Base / plan.Original);
    }
}
