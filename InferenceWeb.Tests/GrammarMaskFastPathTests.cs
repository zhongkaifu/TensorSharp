using System.Text;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Grammar;

namespace InferenceWeb.Tests;

/// <summary>
/// The structured-output fast paths: the flat pre-order trie walk with transitions memoized by code-point class, the
/// greedy draw that checks one token instead of building the mask (<see cref="GrammarConstraint.KeepsLogit"/>), and the
/// mask prefetch of a sampled draw. Each is checked against an independent oracle (the matcher's own per-byte methods,
/// or <see cref="GrammarConstraint.ApplyMask"/> followed by a plain draw), not against itself.
/// </summary>
public class GrammarMaskFastPathTests
{
    /// <summary>A byte-level vocabulary: id 0 is EOS, id 1 a control token; every other id is its bytes.</summary>
    private sealed class ByteVocab : ITokenizer, ISpecialTokenVocabulary
    {
        private readonly byte[][] _bytes;
        public ByteVocab(IEnumerable<byte[]> pieces)
        {
            _bytes = new[] { Array.Empty<byte>(), Encoding.UTF8.GetBytes("<|ctl|>") }.Concat(pieces).ToArray();
            Vocab = _bytes.Select(b => Encoding.UTF8.GetString(b)).ToArray();
        }
        public string[] Vocab { get; }
        public int VocabSize => _bytes.Length;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { 0 };
        public IReadOnlyCollection<int> SpecialTokenIds => new[] { 0, 1 };
        public List<int> Encode(string text, bool addSpecial = true) => throw new NotSupportedException();
        public string Decode(List<int> ids) => Encoding.UTF8.GetString(ids.SelectMany(id => _bytes[id]).ToArray());
        public void AppendTokenBytes(int tokenId, List<byte> buffer) => buffer.AddRange(_bytes[tokenId]);
        public bool IsEos(int tokenId) => tokenId == 0;
        public int LookupToken(string tokenStr) => Array.IndexOf(Vocab, tokenStr);
        public byte[] Bytes(int id) => _bytes[id];
    }

    /// <summary>Some 2,500 tokens: JSON punctuation and literals, words, digits, whitespace runs, escapes, two-, three-
    /// and four-byte characters whole and split into single bytes, invalid bytes, and pieces that repeat (aliases).</summary>
    private static ByteVocab MakeVocab()
    {
        var rng = new Random(20261213);
        string[] atoms = { "{", "}", "[", "]", "\"", ":", ",", " ", "\n", "  ", "\t", "\\", "\\\"", "\\n", "\\u00e9", "true",
            "false", "null", "0", "1", "7", "42", "-", ".", "e", "+", "name", "Mars", "diameter", "_km", "has", "moons",
            "é", "ü", "中", "文", "🚀", "😀", "a", "b", "Z", "x", "\u0001", "\u007f", "/", "'" };
        var pieces = new List<byte[]>();
        foreach (string atom in atoms) pieces.Add(Encoding.UTF8.GetBytes(atom));
        for (int b = 0x80; b <= 0xFF; b++) pieces.Add(new[] { (byte)b });   // byte fallback, valid or not
        while (pieces.Count < 2500)
        {
            int parts = 1 + rng.Next(4);
            var piece = new List<byte>();
            for (int p = 0; p < parts; p++) piece.AddRange(Encoding.UTF8.GetBytes(atoms[rng.Next(atoms.Length)]));
            byte[] bytes = piece.ToArray();
            // A character's leading or trailing bytes alone: a token may end or begin mid-character.
            if (rng.Next(6) == 0 && bytes.Length > 1) bytes = rng.Next(2) == 0 ? bytes[..^1] : bytes[1..];
            pieces.Add(bytes);
        }
        return new ByteVocab(pieces);
    }

    private static readonly string[] Documents =
    {
        "{\n  \"name\": \"Mars\",\n  \"diameter_km\": 6779,\n  \"has_moons\": true\n}",
        "{\"中文\": [1, -2.5e+3, null, false, {\"🚀\": \"é\\u00e9\\n\"}], \"x\": \"\"}",
        "{ \"a\" : [ ] , \"b\":{}}",
    };

    /// <summary>States reached by feeding each document byte by byte (mid-character prefixes included).</summary>
    private static IEnumerable<byte[]> Prefixes()
    {
        foreach (string document in Documents)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(document);
            for (int length = 0; length <= bytes.Length; length++) yield return bytes[..length];
        }
    }

    private static bool Bit(ulong[] mask, int id) => (mask[id >> 6] & (1UL << (id & 63))) != 0;

    /// <summary>Whether a mask admits <paramref name="bytes"/> from (state, partial), straight from the matcher: every
    /// byte must decode, a completed character must leave the state alive, an incomplete one must stay completable.</summary>
    private static bool OracleAdmits(GrammarMatcher matcher, GrammarState state, PartialUtf8 partial, byte[] bytes)
    {
        if (bytes.Length == 0) return false;
        foreach (byte b in bytes)
        {
            if (!GrammarMatcher.TryFeedByte(ref partial, b, out uint codePoint, out bool complete)) return false;
            if (complete)
            {
                state = matcher.AcceptCodePoint(state, codePoint);
                if (state.IsDead) return false;
            }
            else if (!matcher.AcceptsPartial(state, partial)) return false;
        }
        return true;
    }

    [Fact]
    public void FlatTrieWalkMatchesThePerTokenOracleOnEveryState()
    {
        var vocab = MakeVocab();
        var grammar = Grammar.JsonObject();
        var oracle = new GrammarMatcher(grammar);
        var cache = new GrammarMaskCache(grammar, GrammarTokenVocabulary.ForTokenizer(vocab));
        int states = 0, admitted = 0;
        foreach (byte[] prefix in Prefixes())
        {
            var constraint = GrammarLibrary.NewConstraint(cache, vocab);
            constraint.AcceptBytes(prefix);
            if (constraint.IsDead) continue;
            var (state, partial) = constraint.Snapshot();
            ulong[] mask = constraint.CurrentMask();
            states++;
            for (int id = 0; id < vocab.VocabSize; id++)
            {
                bool expected = id > 1 && OracleAdmits(oracle, state, partial, vocab.Bytes(id));
                admitted += expected ? 1 : 0;
                if (Bit(mask, id) != expected)
                    Assert.Fail($"prefix {Convert.ToHexString(prefix)}: token {id} ({Convert.ToHexString(vocab.Bytes(id))}) mask {Bit(mask, id)}, oracle {expected}");
            }
        }
        Assert.True(states > 150, $"{states} states");
        Assert.True(admitted > 10_000, $"{admitted} admissions");
    }

    [Fact]
    public void TransitionsByCodePointClassEqualTheMatchersOwnOnEveryCodePoint()
    {
        // Ranges, negated sets, literals across planes and a dot: class bounds in every form MatchChar reads.
        var grammar = Grammar.Parse(
            "root ::= [a-zA-Z_] body\n" +
            "body ::= ([^\"\\\\\\x00-\\x1F] | \"é\" | [\\u4E00-\\u9FFF] | [^a-c] | \"\\U0001F680\")* tail\n" +
            "tail ::= . [0-9]");
        var oracle = new GrammarMatcher(grammar);
        var cache = new GrammarMaskCache(grammar, GrammarTokenVocabulary.ForTokenizer(MakeVocab()));
        var states = new List<GrammarState> { cache.InitialState };
        states.Add(cache.Advance(cache.InitialState, 'q'));
        states.Add(cache.Advance(states[1], 0x4E2D));
        states.Add(cache.Advance(states[2], 'b'));
        var codePoints = new List<uint>();
        for (uint c = 0; c < 0x3000; c++) codePoints.Add(c);
        for (uint c = 0x3000; c <= 0x10FFFF; c += 97) if (c < 0xD800 || c > 0xDFFF) codePoints.Add(c);
        codePoints.AddRange(new uint[] { 0x4DFF, 0x4E00, 0x9FFF, 0xA000, 0xE9, 0x1F67F, 0x1F680, 0x1F681, 0x10FFFF });
        foreach (GrammarState state in states)
            foreach (uint c in codePoints)
                Assert.True(oracle.AcceptCodePoint(state, c).Equals(cache.Advance(state, c)), $"U+{c:X} from a state of {state.GetHashCode()}");
    }

    [Fact]
    public void KeepsLogitAgreesWithApplyMaskColdAndWarm()
    {
        var vocab = MakeVocab();
        var grammar = Grammar.JsonObject();
        var vocabulary = GrammarTokenVocabulary.ForTokenizer(vocab);
        int length = vocab.VocabSize + 3;   // a padded head: the mask leaves the tail alone
        var logits = new float[length];
        for (int i = 0; i < length; i++) logits[i] = i % 7 - 3.5f;
        int prefixes = 0;
        foreach (byte[] prefix in Prefixes())
        {
            if (prefixes++ % 3 != 0) continue;
            // A fresh cache: no mask cached, so KeepsLogit answers from the token's bytes.
            var cold = GrammarLibrary.NewConstraint(new GrammarMaskCache(grammar, vocabulary), vocab);
            cold.AcceptBytes(prefix);
            if (cold.IsDead) continue;
            foreach (bool allowEos in new[] { false, true })
            {
                var masked = (float[])logits.Clone();
                var reference = GrammarLibrary.NewConstraint(new GrammarMaskCache(grammar, vocabulary), vocab);
                reference.AcceptBytes(prefix);
                reference.ApplyMask(masked, allowEos);
                for (int id = -1; id <= length; id++)
                {
                    bool expected = id >= 0 && id < length && masked[id] == logits[id];
                    Assert.True(expected == cold.KeepsLogit(id, length, allowEos),
                        $"cold, prefix {Convert.ToHexString(prefix)}, eos {allowEos}: token {id} expected {expected}");
                }
                cold.CurrentMask();   // now cached: the warm answer reads the mask
                for (int id = 0; id < length; id++)
                    Assert.Equal(masked[id] == logits[id], cold.KeepsLogit(id, length, allowEos));
            }
        }
        // A dormant grammar answers from its delayed mask.
        var dormant = GrammarLibrary.NewConstraint(new GrammarMaskCache(grammar, vocabulary), vocab);
        dormant.ActivateAfter("Mars", skipLeadingWhitespace: true);
        var dormantMasked = (float[])logits.Clone();
        dormant.ApplyMask(dormantMasked, allowEos: false);
        for (int id = 0; id < length; id++)
            Assert.Equal(dormantMasked[id] == logits[id], dormant.KeepsLogit(id, length, allowEos: false));
    }

    [Fact]
    public void ADrawUnderAGrammarIsTheMaskedDraw_AndAGreedyOneSkipsTheMaskWhenItCan()
    {
        var vocab = MakeVocab();
        var grammar = Grammar.JsonObject();
        var vocabulary = GrammarTokenVocabulary.ForTokenizer(vocab);
        var rng = new Random(7);
        int length = vocab.VocabSize + 2;
        var configs = new[]
        {
            new SamplingConfig { Temperature = 0f, RepetitionPenalty = 1f },
            new SamplingConfig { Temperature = 0f, RepetitionPenalty = 1.3f, PresencePenalty = 0.5f, FrequencyPenalty = 0.25f },
            new SamplingConfig { Temperature = 0.8f, TopK = 5, RepetitionPenalty = 1f, Seed = 11 },
        };
        int kept = 0, masked = 0, prefixes = 0;
        foreach (byte[] prefix in Prefixes())
        {
            if (prefixes++ % 2 != 0) continue;
            foreach (SamplingConfig template in configs)
            for (int trial = 0; trial < 4; trial++)
            {
                var logits = new float[length];
                for (int i = 0; i < length; i++) logits[i] = (float)Math.Round(rng.NextDouble() * 8 - 4, 1);   // ties
                if (trial == 1) logits[0] = float.NaN;                                                          // a leading NaN
                if (trial == 2) logits[rng.Next(length)] = float.PositiveInfinity;
                if (trial == 3) for (int i = 0; i < length; i += 2) logits[i] = float.NegativeInfinity;
                var history = Enumerable.Range(0, 6).Select(_ => rng.Next(2, vocab.VocabSize)).ToList();

                var constraint = GrammarLibrary.NewConstraint(new GrammarMaskCache(grammar, vocabulary), vocab);
                constraint.AcceptBytes(prefix);
                if (constraint.IsDead) continue;
                var config = template.Clone();
                config.Grammar = constraint;
                var sampler = new TokenSampler(config);
                var row = (float[])logits.Clone();
                int drawn = sampler.Sample(row, history);

                // The draw as it was: mask the row, then the same sampler's draw without a grammar.
                var reference = GrammarLibrary.NewConstraint(new GrammarMaskCache(grammar, vocabulary), vocab);
                reference.AcceptBytes(prefix);
                var referenceRow = (float[])logits.Clone();
                reference.ApplyMask(referenceRow, reference.IsComplete);
                var plain = template.Clone();
                int expected = new TokenSampler(plain).Sample(referenceRow, history);
                Assert.True(expected == drawn, $"prefix {Convert.ToHexString(prefix)} trial {trial}: drew {drawn}, masked draw {expected}");

                // And drawn where the row lies between others (a verify's): the same, and theirs stay as they are.
                float[] rows = [.. logits, .. logits, .. logits];
                Assert.Equal(expected, new TokenSampler(config).SampleRow(rows.AsSpan(length, length), history));
                Assert.Equal(row, rows[length..(2 * length)]);
                Assert.Equal(logits, rows[..length]);
                Assert.Equal(logits, rows[(2 * length)..]);

                kept += sampler.GrammarGreedyKept;
                masked += sampler.GrammarGreedyMasked;
                if (sampler.GrammarGreedyKept == 1)
                    Assert.True(row.AsSpan().SequenceEqual(logits), "a kept draw leaves the logits unmasked");
            }
        }
        Assert.True(kept > 20 && masked > 20, $"kept {kept}, masked {masked}: both paths ran");
    }

    [Fact]
    public void SampledDrawPrefetchesTheNextMaskAndGreedyDoesNot()
    {
        var vocab = MakeVocab();
        var grammar = Grammar.JsonObject();
        var vocabulary = GrammarTokenVocabulary.ForTokenizer(vocab);
        var cache = new GrammarMaskCache(grammar, vocabulary);

        var greedy = GrammarLibrary.NewConstraint(cache, vocab);
        _ = new TokenSampler(new SamplingConfig { Temperature = 0f, Grammar = greedy });
        Assert.False(greedy.PrefetchMasks);

        var sampled = GrammarLibrary.NewConstraint(cache, vocab);
        _ = new TokenSampler(new SamplingConfig { Temperature = 0.8f, Grammar = sampled });
        Assert.True(sampled.PrefetchMasks);
        int open = vocab.LookupToken("{"), quote = vocab.LookupToken("\"");
        sampled.Accept(open);
        sampled.Accept(quote);   // inside a key: a walk of nearly the whole trie
        var (state, partial) = sampled.Snapshot();
        var deadline = DateTime.UtcNow.AddSeconds(30);
        while (cache.TryGetCachedMask(state, partial) == null && DateTime.UtcNow < deadline)
            Thread.Sleep(5);
        ulong[]? prefetched = cache.TryGetCachedMask(state, partial);
        Assert.NotNull(prefetched);

        var fresh = GrammarLibrary.NewConstraint(new GrammarMaskCache(grammar, vocabulary), vocab);
        fresh.Accept(open);
        fresh.Accept(quote);
        Assert.Equal(fresh.CurrentMask(), prefetched);
        Assert.Same(prefetched, sampled.CurrentMask());
    }
}
