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
using System.Globalization;
using System.Text.Json;

namespace TensorSharp.Runtime
{
    /// <summary>What the references of a JSON Schema lead to: <c>"$ref": "#/$defs/node"</c>, a JSON Pointer (RFC 6901) into the same document.</summary>
    internal sealed class JsonReferences(JsonElement root)
    {
        private readonly Dictionary<string, Place?> _targets = new(StringComparer.Ordinal);
        private readonly Place _root = new(root);

        public JsonElement Root => _root.Value;

        /// <summary>The target of a reference; false where the document has none.</summary>
        public bool TryResolve(string reference, out JsonElement target)
        {
            if (!_targets.TryGetValue(reference, out Place? place))
                _targets[reference] = place = Find(reference);
            target = place == null ? default : place.Value;
            return place != null;
        }

        private Place? Find(string reference)
        {
            if (reference != "#" && !reference.StartsWith("#/", StringComparison.Ordinal)) return null;
            Place? place = _root;
            foreach (string step in reference.Length == 1 ? [] : reference[2..].Split('/'))
                // (A reference is a URI, in which "List<int>" is "List%3Cint%3E". Not every writer of schemas encodes it.)
                if ((place = place.Member(Unescaped(step)) ?? place.Member(Unescaped(Uri.UnescapeDataString(step)))) == null) return null;
            return place;
        }

        private static string Unescaped(string step) => step.Replace("~1", "/", StringComparison.Ordinal).Replace("~0", "~", StringComparison.Ordinal);

        /// <summary>A value of the document. Once a reference has passed it its members are kept by name: a <see cref="JsonElement"/> looks
        /// through all of them each time, and a schema may have a hundred thousand definitions.</summary>
        private sealed class Place(JsonElement value)
        {
            private Dictionary<string, Place>? _members;

            public JsonElement Value => value;

            public Place? Member(string name)
            {
                if (_members == null)
                {
                    _members = new(StringComparer.Ordinal);
                    if (value.ValueKind == JsonValueKind.Object)
                        foreach (JsonProperty member in value.EnumerateObject())
                            _members[member.Name] = new(member.Value);
                    else if (value.ValueKind == JsonValueKind.Array)
                        foreach (JsonElement item in value.EnumerateArray())
                            _members[_members.Count.ToString(CultureInfo.InvariantCulture)] = new(item);
                }
                return _members.GetValueOrDefault(name);
            }
        }
    }
}
