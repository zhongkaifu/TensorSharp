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
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;

namespace TensorSharp.Runtime.Grammar
{
    /// <summary>
    /// The values that were used last, by their keys: <paramref name="most"/> of them, or as many as take
    /// <paramref name="mostBytes"/> with their keys; the last one always. A value may grow while it is kept
    /// (<paramref name="size"/> is asked at every use). Callers lock.
    /// </summary>
    internal sealed class LastUsed<T>(int most, long mostBytes, Func<T, long> size)
    {
        private readonly Dictionary<string, (T Value, long Use)> _kept = new(StringComparer.Ordinal);
        private long _uses;

        public int Count => _kept.Count;

        public bool TryGet(string key, [MaybeNullWhen(false)] out T value)
        {
            bool known = _kept.TryGetValue(key, out var found);
            value = found.Value;
            if (known) Add(key, found.Value);
            return known;
        }

        public void Add(string key, T value)
        {
            _kept[key] = (value, ++_uses);
            while (_kept.Count > 1 && (_kept.Count > most || _kept.Sum(one => 2L * one.Key.Length + size(one.Value.Value)) > mostBytes))
                _kept.Remove(_kept.MinBy(one => one.Value.Use).Key);
        }
    }
}
