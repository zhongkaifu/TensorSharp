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
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;

namespace TensorSharp.Runtime.Grammar
{
    /// <summary>
    /// Process-wide cache of compiled grammars and their warmed token-mask
    /// caches, keyed by grammar source and tokenizer.
    /// </summary>
    /// <remarks>
    /// Compiling a schema is cheap unless it has large patterns; warming its
    /// masks is not. The first visit to a permissive state — "inside a JSON
    /// string", where almost the whole vocabulary is legal — walks the entire
    /// token trie. That cost is per <i>state</i>, not per request, so it must be
    /// paid once per (grammar, model) and then shared, otherwise every request
    /// re-pays it and structured output looks slow for no reason. Entries are
    /// held weakly against the tokenizer so they die with the model.
    /// </remarks>
    public static class GrammarLibrary
    {
        private sealed class PerTokenizer
        {
            public readonly Dictionary<string, GrammarMaskCache> ByGrammarSource = new(StringComparer.Ordinal);
            public readonly Dictionary<string, GrammarMaskCache> BySchema = new(StringComparer.Ordinal);
            public readonly Dictionary<string, (Task<GrammarMaskCache?> Grammar, long Used)> OnDemand = new(StringComparer.Ordinal);
            public long Uses;
        }

        /// <summary>Most grammars <see cref="OnDemand"/> keeps for a tokenizer.</summary>
        internal const int MaxOnDemand = 64;

        private static readonly ConditionalWeakTable<ITokenizer, PerTokenizer> Cache = new();

        /// <summary>
        /// Get the shared mask cache for <paramref name="gbnf"/> under
        /// <paramref name="tokenizer"/>, compiling and caching on first use.
        /// </summary>
        public static GrammarMaskCache ForGbnf(string gbnf, ITokenizer tokenizer,
            IReadOnlyCollection<int>? allowedControlTokens = null)
        {
            if (gbnf == null) throw new ArgumentNullException(nameof(gbnf));
            if (tokenizer == null) throw new ArgumentNullException(nameof(tokenizer));

            PerTokenizer per = Cache.GetValue(tokenizer, _ => new PerTokenizer());
            string cacheKey = allowedControlTokens is { Count: > 0 }
                ? string.Join(",", allowedControlTokens.Distinct().OrderBy(i => i)) + "\n" + gbnf : gbnf;
            lock (per)
            {
                if (per.ByGrammarSource.TryGetValue(cacheKey, out GrammarMaskCache? hit))
                    return hit;
                var grammar = Grammar.Parse(gbnf);
                var built = new GrammarMaskCache(grammar, GrammarTokenVocabulary.ForTokenizer(tokenizer, allowedControlTokens));
                per.ByGrammarSource[cacheKey] = built;
                return built;
            }
        }

        /// <summary>
        /// The shared cache of a grammar the reply may never need (<see cref="GrammarConstraint.OnDemand"/>), made on a
        /// worker so that no request waits for it, and kept under <paramref name="key"/> for the requests after it: an
        /// agent sends the same tools with every turn. <paramref name="make"/> gives the GBNF and the control tokens it may
        /// match. Where it throws, <paramref name="failed"/> is told once and the answer kept is null: no grammar. The
        /// least recently used entry past <see cref="MaxOnDemand"/> is dropped; requests that hold it keep it.
        /// </summary>
        internal static Task<GrammarMaskCache?> OnDemand(string key, ITokenizer tokenizer,
            Func<(string Gbnf, IReadOnlyCollection<int> AllowedControlTokens)> make, Action<Exception> failed)
        {
            PerTokenizer per = Cache.GetValue(tokenizer, _ => new PerTokenizer());
            lock (per.OnDemand)
            {
                long now = ++per.Uses;
                if (per.OnDemand.TryGetValue(key, out var known))
                {
                    per.OnDemand[key] = (known.Grammar, now);
                    return known.Grammar;
                }
                if (per.OnDemand.Count >= MaxOnDemand)
                    per.OnDemand.Remove(per.OnDemand.MinBy(entry => entry.Value.Used).Key);
                Task<GrammarMaskCache?> grammar = Task.Run(() =>
                {
                    try
                    {
                        var (gbnf, allowed) = make();
                        return new GrammarMaskCache(Grammar.Parse(gbnf), GrammarTokenVocabulary.ForTokenizer(tokenizer, allowed));
                    }
                    catch (Exception ex)
                    {
                        failed(ex);
                        return null;
                    }
                });
                per.OnDemand[key] = (grammar, now);
                return grammar;
            }
        }

        /// <summary>
        /// Shared mask cache for a JSON Schema. A null or empty schema yields the
        /// any-JSON-value grammar, which is what <c>response_format:
        /// {"type":"json_object"}</c> means when no schema is supplied.
        /// </summary>
        public static GrammarMaskCache ForJsonSchema(string? schemaJson, ITokenizer tokenizer)
        {
            PerTokenizer per = Cache.GetValue(tokenizer, _ => new PerTokenizer());
            string schema = schemaJson ?? "";
            lock (per)
                if (per.BySchema.TryGetValue(schema, out GrammarMaskCache? hit)) return hit;
            GrammarMaskCache made = ForGbnf(JsonSchemaGrammarCompiler.Compile(schemaJson), tokenizer);
            lock (per) per.BySchema[schema] = made;
            return made;
        }

        /// <summary>Shared mask cache for "any single JSON object".</summary>
        public static GrammarMaskCache ForJsonObject(ITokenizer tokenizer) =>
            ForGbnf(JsonSchemaGrammarCompiler.JsonObjectGrammar, tokenizer);

        /// <summary>
        /// Create a fresh per-request constraint over a shared cache. Every
        /// sequence needs its own, because the constraint carries the live parse
        /// position.
        /// </summary>
        public static GrammarConstraint NewConstraint(GrammarMaskCache cache, ITokenizer tokenizer) =>
            new GrammarConstraint(cache, tokenizer);
    }
}
