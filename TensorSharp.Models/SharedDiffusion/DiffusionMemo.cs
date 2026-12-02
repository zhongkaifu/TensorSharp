// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// Work an edit repeats from one request to the next: the same picture's VAE posterior, the same prompt and pictures'
// conditioning, the same picture's vision-tower output. Each is a pure function of its input bytes and the component's
// weights, so a request that presents the same bytes gets the bytes the encode would have made, and the output is unchanged
// bit for bit. A multi-turn chat or a retry with another seed, mask or strength presents the same pictures again (the
// TensorAgent app, the Web UI and the OpenAI edit route all do). ComfyUI gets the same reuse from its node cache,
// stable-diffusion.cpp from a conditioning LRU, ncnn's H3-Image port from an on-disk cache of text features and posteriors.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using TensorSharp.Models.QwenImage;

namespace TensorSharp.Models.SharedDiffusion
{
    /// <summary>SHA-256 content keys of the inputs a memo is keyed on.</summary>
    internal static class ContentKey
    {
        /// <summary>A picture's key: its size, its RGB floats and its alpha (or that it has none), byte for byte.</summary>
        public static string Of(RgbImage image)
        {
            ArgumentNullException.ThrowIfNull(image);
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            Span<int> head = stackalloc int[3] { image.Width, image.Height, image.Alpha != null ? 1 : 0 };
            sha.AppendData(MemoryMarshal.AsBytes(head));
            sha.AppendData(MemoryMarshal.AsBytes(image.Pixels.AsSpan()));
            if (image.Alpha != null) sha.AppendData(MemoryMarshal.AsBytes(image.Alpha.AsSpan()));
            return Convert.ToHexString(sha.GetHashAndReset());
        }

        /// <summary>A prompt and its pictures' keys, in order (a picture's place changes its label and its positions).</summary>
        public static string Of(string prompt, IReadOnlyList<string> pictures)
        {
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            byte[] text = Encoding.UTF8.GetBytes(prompt ?? string.Empty);
            Span<int> head = stackalloc int[2] { text.Length, pictures?.Count ?? 0 };
            sha.AppendData(MemoryMarshal.AsBytes(head));
            sha.AppendData(text);
            if (pictures != null)
                foreach (string p in pictures) sha.AppendData(Encoding.ASCII.GetBytes(p));
            return Convert.ToHexString(sha.GetHashAndReset());
        }
    }

    /// <summary>
    /// A least-recently-used memo bounded by entries and bytes. Values go in and come out as the caller's own copies (the
    /// <paramref name="copy"/> function), so no consumer can change what a later request reads. Thread-safe.
    /// </summary>
    internal sealed class LruMemo<TValue> where TValue : class
    {
        private readonly int _capacity;
        private readonly long _maxBytes;
        private readonly Func<TValue, long> _size;
        private readonly Func<TValue, TValue> _copy;
        private readonly Dictionary<string, LinkedListNode<(string Key, TValue Value, long Bytes)>> _index = new(StringComparer.Ordinal);
        private readonly LinkedList<(string Key, TValue Value, long Bytes)> _order = new();
        private readonly object _gate = new();
        private long _bytes;

        public LruMemo(int capacity, long maxBytes, Func<TValue, long> size, Func<TValue, TValue> copy)
        {
            if (capacity < 0) throw new ArgumentOutOfRangeException(nameof(capacity));
            _capacity = capacity;
            _maxBytes = maxBytes;
            _size = size ?? throw new ArgumentNullException(nameof(size));
            _copy = copy ?? throw new ArgumentNullException(nameof(copy));
        }

        public int Count { get { lock (_gate) return _order.Count; } }
        public long Bytes { get { lock (_gate) return _bytes; } }
        public long Hits { get; private set; }
        public long Misses { get; private set; }

        /// <summary>A copy of the value under <paramref name="key"/>, which becomes the most recent.</summary>
        public bool TryGet(string key, out TValue value)
        {
            lock (_gate)
            {
                if (key != null && _index.TryGetValue(key, out var node))
                {
                    _order.Remove(node);
                    _order.AddFirst(node);
                    Hits++;
                    value = _copy(node.Value.Value);
                    return true;
                }
                Misses++;
                value = null;
                return false;
            }
        }

        /// <summary>Keep a copy of <paramref name="value"/>; the least recent entries go while the bounds are passed. A value
        /// larger than the byte bound alone is not kept.</summary>
        public void Add(string key, TValue value)
        {
            if (key == null || value == null || _capacity == 0) return;
            long bytes = _size(value);
            if (bytes > _maxBytes) return;
            TValue kept = _copy(value);
            lock (_gate)
            {
                if (_index.TryGetValue(key, out var old)) Drop(old);
                _index[key] = _order.AddFirst((key, kept, bytes));
                _bytes += bytes;
                while (_order.Count > _capacity || _bytes > _maxBytes) Drop(_order.Last);
            }
        }

        public void Clear()
        {
            lock (_gate)
            {
                _index.Clear();
                _order.Clear();
                _bytes = 0;
            }
        }

        private void Drop(LinkedListNode<(string Key, TValue Value, long Bytes)> node)
        {
            _order.Remove(node);
            _index.Remove(node.Value.Key);
            _bytes -= node.Value.Bytes;
        }
    }
}
