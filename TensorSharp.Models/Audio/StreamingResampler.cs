// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;

namespace TensorSharp.Models.Audio
{
    /// <summary>Mono audio brought to another rate while it streams, by the filter the models' audio files go through: the pieces
    /// together are, bit for bit, what the whole recording becomes.</summary>
    public sealed class StreamingResampler
    {
        private readonly Gemma4AudioResampler.Stream _stream;

        public StreamingResampler(int fromRate, int toRate) => _stream = new Gemma4AudioResampler.Stream(fromRate, toRate);

        /// <summary>The samples that <paramref name="samples"/> complete; with <paramref name="last"/>, all that remain.</summary>
        public float[] Add(ReadOnlySpan<float> samples, bool last = false) => _stream.Add(samples, last);
    }
}
