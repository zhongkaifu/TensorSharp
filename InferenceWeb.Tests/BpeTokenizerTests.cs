// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp.Models;

namespace InferenceWeb.Tests;

public class BpeTokenizerTests
{
    [Fact]
    public void Encode_RepeatedPiecesKeepBoundaryMergesAndReturnedListsIndependent()
    {
        string[] vocabulary = ["a", "b", "c", "ab", "abc", "<bos>", "<eos>"];
        var tokenizer = new BpeTokenizer(vocabulary, [1, 1, 1, 1, 1, 3, 3],
            ["a b", "ab c"], 5, [6], addBos: true, addEos: true);
        Assert.Equal(new[] { 3 }, tokenizer.Encode("ab", addSpecial: false));
        Assert.Equal(new[] { 2 }, tokenizer.Encode("c", addSpecial: false));
        // Previously encoded substrings are not tokenization boundaries.
        Assert.Equal(new[] { 4 }, tokenizer.Encode("abc", addSpecial: false));
        var mutated = tokenizer.Encode("abc");
        mutated[1] = -100;
        mutated.Clear();
        Assert.Equal(new[] { 5, 4, 6 }, tokenizer.Encode("abc"));
        Assert.Equal(new[] { 4 }, tokenizer.Encode("abc", addSpecial: false));
    }

    [Fact]
    public void Encode_ConcurrentRequestsKeepEachVocabularyAndSpecialFlags()
    {
        var first = new BpeTokenizer(["a", "b", "ab", "<eos>"], [1, 1, 1, 3],
            ["a b"], -1, [3], addBos: false, addEos: true);
        var second = new BpeTokenizer(["ab", "b", "a", "<eos>"], [1, 1, 1, 3],
            ["a b"], -1, [3], addBos: false, addEos: true);
        Parallel.For(0, 256, iteration =>
        {
            bool special = iteration % 2 == 0;
            Assert.Equal(special ? new[] { 2, 3, 2, 3 } : new[] { 2, 3, 2 },
                first.Encode("ab<eos>ab", special));
            Assert.Equal(special ? new[] { 0, 3, 0, 3 } : new[] { 0, 3, 0 },
                second.Encode("ab<eos>ab", special));
        });
    }

    [Fact]
    public void Encode_ManyDistinctPiecesAndLongUncachedPiecesKeepExactIds()
    {
        string[] vocabulary = Enumerable.Range('a', 26).Select(c => ((char)c).ToString()).ToArray();
        var tokenizer = new BpeTokenizer(vocabulary, new int[26], [], -1, [], false, false);
        for (int i = 0; i < 20000; i++)
        {
            int value = i;
            string word = "a";
            for (int j = 0; j < 4; j++) { word += (char)('a' + value % 26); value /= 26; }
            Assert.Equal(word.Select(c => c - 'a'), tokenizer.Encode(word, false));
        }
        string longPiece = new('a', 1024);
        Assert.Equal(Enumerable.Repeat(0, 1024), tokenizer.Encode(longPiece, false));
        Assert.Equal(new[] { 0, 1, 2 }, tokenizer.Encode("abc", false));
    }

    [Fact]
    public void Encode_SpecialTokenOverlapKeepsVocabularyOrder()
    {
        var tokenizer = new BpeTokenizer(["ab", "abc", "c"], [3, 3, 1], [], -1, [], false, false);
        // The shorter control marker is declared first; optimization must not
        // silently switch to longest-match semantics for overlapping markers.
        Assert.Equal(new[] { 0, 2, 0 }, tokenizer.Encode("abcab", false));
        Assert.Equal(new[] { 0, 2, 0 }, tokenizer.Encode("abcab", false));
    }

    [Fact]
    public void Encode_DiscardsStaleCandidateAfterNeighborMerge()
    {
        // Initial candidates for "xabc":
        //   a+b  rank 0 (wins first)
        //   x+a  rank 1 (becomes stale when a changes to ab)
        // The first merge creates ab+c at rank 2 and x+ab at rank 3. The stale
        // rank-1 entry must not merge x+ab ahead of the valid rank-2 candidate.
        string[] vocab = { "x", "a", "b", "c", "ab", "xa", "abc", "xab" };
        string[] merges = { "a b", "x a", "ab c", "x ab" };
        var tokenizer = new BpeTokenizer(
            vocab,
            new int[vocab.Length],
            merges,
            bosTokenId: -1,
            eosTokenIds: Array.Empty<int>(),
            addBos: false,
            addEos: false);

        List<int> ids = tokenizer.Encode("xabc", addSpecial: false);

        Assert.Equal(new[] { 0, 6 }, ids);
        Assert.Equal("xabc", tokenizer.Decode(ids));
    }

    /// <summary>
    /// The tokenizer's merges against their definition, for random vocabularies: the adjacent pair with the lowest rank merges
    /// first, the leftmost among equals, until no pair does. With merges listed twice, merges whose result is no token, merges
    /// of a symbol that is no token itself, symbols no token spells, and unpaired surrogates (each read as U+FFFD).
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Merges_FollowTheirDefinitionForRandomVocabularies(bool codePoints)
    {
        var random = new Random(1223);
        for (int round = 0; round < 300; round++)
        {
            string[] symbols = codePoints ? ["a", "b", "c", "\u2581", "é", "你", "🙂", "\uFFFD"] : ["a", "b", "c", "Ġ", "é", "x", "\uFFFD", "Ċ"];
            var vocab = symbols.Where(_ => random.Next(6) != 0).ToList();
            var known = symbols.ToList();
            var merges = new List<string>();
            for (int i = random.Next(1, 40); i > 0; i--)
            {
                string left = known[random.Next(known.Count)], right = known[random.Next(known.Count)];
                merges.Insert(random.Next(4) == 0 ? random.Next(merges.Count + 1) : merges.Count, left + " " + right);
                if (random.Next(7) == 0 || vocab.Contains(left + right)) continue;
                vocab.Add(left + right);
                known.Add(left + right);
            }
            if (merges.Count > 3) merges.Add(merges[random.Next(merges.Count)]);
            merges.Add("a  b");
            var tokens = vocab.Select((text, id) => (text, id)).ToDictionary(t => t.text, t => t.id);
            var merger = new BpeMerger(tokens, vocab.Count, merges.ToArray());
            for (int sample = 0; sample < 8; sample++)
            {
                var text = new System.Text.StringBuilder();
                for (int i = random.Next(1, 60); i > 0; i--)
                    text.Append(random.Next(25) == 0 ? "\uD83D" : symbols[random.Next(symbols.Length - 1)]);
                var ids = new List<int>();
                merger.Encode(text.ToString(), codePoints, ids, (symbol, to) => to.AddRange(symbol.Select(unit => -(int)unit)));
                Assert.Equal(MergeByDefinition(text.ToString(), codePoints, tokens, merges), ids);
            }
        }
    }

    private static List<int> MergeByDefinition(string text, bool codePoints, Dictionary<string, int> tokens, List<string> merges)
    {
        List<string> symbols = codePoints ? text.EnumerateRunes().Select(rune => rune.ToString()).ToList() : text.Select(unit => unit.ToString()).ToList();
        while (true)
        {
            int best = -1, at = -1;
            for (int i = 0; i + 1 < symbols.Count; i++)
            {
                int rank = tokens.ContainsKey(symbols[i] + symbols[i + 1]) ? merges.IndexOf(symbols[i] + " " + symbols[i + 1]) : -1;
                if (rank >= 0 && (best < 0 || rank < best)) (best, at) = (rank, i);
            }
            if (at < 0) break;
            symbols[at] += symbols[at + 1];
            symbols.RemoveAt(at + 1);
        }
        return symbols.SelectMany(symbol => tokens.TryGetValue(symbol, out int id) ? [id] : symbol.Select(unit => -(int)unit)).ToList();
    }

    [Fact]
    public void Encode_RequeuesChangedPairAtItsCurrentRank()
    {
        // With no competing ab+c merge, the stale x+a candidate is discarded
        // and the newly queued x+ab candidate is still applied at rank 2.
        string[] vocab = { "x", "a", "b", "ab", "xa", "xab" };
        string[] merges = { "a b", "x a", "x ab" };
        var tokenizer = new BpeTokenizer(
            vocab,
            new int[vocab.Length],
            merges,
            bosTokenId: -1,
            eosTokenIds: Array.Empty<int>(),
            addBos: false,
            addEos: false);

        Assert.Equal(new[] { 5 }, tokenizer.Encode("xab", addSpecial: false));
    }

    [Fact]
    public void Encode_Qwen35KeepsCombiningMarksWithLetters()
    {
        // UTF-8 byte-level normalization maps U+0301 to the two vocab chars
        // U+00CC U+0123. Qwen3.5 pre-tokenizes "a + combining acute" as one
        // piece and the following punctuation as another piece.
        const string letterWithMark = "a\u00CC\u0123";
        const string markWithBang = "\u00CC\u0123!";
        string[] vocab = { "a", letterWithMark, "!", markWithBang };
        var qwen35 = new BpeTokenizer(
            vocab,
            new int[vocab.Length],
            Array.Empty<string>(),
            bosTokenId: -1,
            eosTokenIds: Array.Empty<int>(),
            addBos: false,
            addEos: false,
            preTokenizerType: "qwen35");

        Assert.Equal(new[] { 1, 2 }, qwen35.Encode("a\u0301!", addSpecial: false));
    }

    [Fact]
    public void Encode_Qwen35CombiningMarkRuleDoesNotChangeDefaultTokenizer()
    {
        // The legacy/default Qwen2-style expression ends the letter piece before
        // the mark, so the same mark remains in the punctuation run. Keeping this
        // assertion separate guards the architecture-specific dispatch.
        const string letterWithMark = "a\u00CC\u0123";
        const string markWithBang = "\u00CC\u0123!";
        string[] vocab = { "a", letterWithMark, "!", markWithBang };
        var defaultTokenizer = new BpeTokenizer(
            vocab,
            new int[vocab.Length],
            Array.Empty<string>(),
            bosTokenId: -1,
            eosTokenIds: Array.Empty<int>(),
            addBos: false,
            addEos: false);

        Assert.Equal(new[] { 0, 3 }, defaultTokenizer.Encode("a\u0301!", addSpecial: false));
    }

    /// <summary>Mistral 5's Tekken (llama.cpp's LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3) takes a run of digits in threes from its right end, where Tekken takes
    /// each digit alone. Whole pieces are tokens here.</summary>
    [Theory]
    [InlineData("7", "7")]
    [InlineData("12", "12")]
    [InlineData("123", "123")]
    [InlineData("1234", "1|234")]
    [InlineData("12345", "12|345")]
    [InlineData("123456", "123|456")]
    [InlineData("1234567", "1|234|567")]
    [InlineData("a12345b", "a|12|345|b")]
    [InlineData("12.3456", "12|.|3|456")]
    [InlineData("1234 12345", "1|234|\u0120|12|345")]
    public void Encode_Mistral5TakesDigitsInThreesFromTheRight(string text, string pieces)
    {
        string[] vocab = ["\u0120", ".", "a", "b", "1", "2", "3", "4", "5", "6", "7", "12", "123", "234", "345", "456", "567"];
        BpeTokenizer Make(string type) => new(vocab, new int[vocab.Length], [], bosTokenId: -1, eosTokenIds: [], addBos: false, addEos: false, preTokenizerType: type);
        Assert.Equal(pieces.Split('|'), Make("tekken-num3").Encode(text, addSpecial: false).Select(id => vocab[id]));
        Assert.Equal(text.Replace(' ', '\u0120').Select(c => c.ToString()), Make("tekken").Encode(text, addSpecial: false).Select(id => vocab[id]));
    }

    /// <summary>The digits' split against the published regex, which looks ahead to the end of a run for each of its pieces.</summary>
    [Fact]
    public void SplitForBpe_Mistral5CountsDigitsOffAsThePublishedRegex()
    {
        var published = new System.Text.RegularExpressions.Regex(@"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|[^\p{N}]+");
        foreach (string type in new[] { "tekken-num3", "raon" })
        {
            var tokenizer = new BpeTokenizer(["a"], [1], [], -1, [], false, false, preTokenizerType: type);
            string[] Digits(string text) => tokenizer.SplitForBpe(text).Where(piece => piece.Any(char.IsNumber)).ToArray();
            for (int length = 1; length <= 20; length++)
            {
                string digits = string.Concat(Enumerable.Range(0, length).Select(i => "0123456789½٣"[(i * 7 + length) % 12]));
                Assert.Equal(published.Matches(digits).Select(m => m.Value), Digits(digits));
                Assert.Equal(Digits(digits).Concat(Digits(digits)), Digits(digits + "a" + digits));
            }
            // Digits outside the Basic Multilingual Plane are two characters each, and count once.
            Assert.Equal(new[] { "𝟏", "𝟐𝟑𝟒" }, tokenizer.SplitForBpe("𝟏𝟐𝟑𝟒"));
            Assert.Equal(33_334, tokenizer.SplitForBpe(new string('7', 100_000)).Count);
        }
    }

    /// <summary>A control token's text with the mark inside is text, and the mark is no part of it.</summary>
    [Fact]
    public void Encode_ReadsAMarkedControlTokenAsText()
    {
        string[] vocab = ["[", "]", "I", "x", "[I]"];
        var tokenizer = new BpeTokenizer(vocab, [1, 1, 1, 1, 3], [], -1, [], false, false, preTokenizerType: "tekken-num3");
        Assert.Equal(new[] { 4, 3, 0, 2, 1, 3, 4 }, tokenizer.Encode($"[I]x[{BpeTokenizer.QuotedMark}I]x[I]", addSpecial: false));
    }

    /// <summary>In a vocabulary whose format quotes nothing, the mark is a character like any other.</summary>
    [Fact]
    public void Encode_KeepsTheMarkOfAnotherVocabulary()
    {
        string[] vocab = ["x", "\u00EF", "\u00B7", "\u0132"];   // EF B7 90 as GPT-2 writes its bytes
        List<int> Encode(string type) => new BpeTokenizer(vocab, [1, 1, 1, 1], [], -1, [], false, false, preTokenizerType: type).Encode($"x{BpeTokenizer.QuotedMark}x", addSpecial: false);
        Assert.Equal(new[] { 0, 1, 2, 3, 0 }, Encode("gpt-4o"));
        Assert.Equal(new[] { 0, 0 }, Encode("tekken-num3"));
    }

    [Fact]
    public void Encode_Gemma4UsesRankedBpeOverRawUnicodeAndEscapedSpaces()
    {
        string[] vocab =
        {
            "<bos>", "h", "e", "l", "o", "\u2581", "w", "r", "d", "你",
            "he", "hel", "hell", "hello",
            "\u2581w", "\u2581wo", "\u2581wor", "\u2581worl", "\u2581world",
        };
        string[] merges =
        {
            "h e", "he l", "hel l", "hell o",
            "\u2581 w", "\u2581w o", "\u2581wo r", "\u2581wor l", "\u2581worl d",
        };
        var tokenizer = new BpeTokenizer(
            vocab,
            new[] { 3 }.Concat(Enumerable.Repeat(1, vocab.Length - 1)).ToArray(),
            merges,
            bosTokenId: 0,
            eosTokenIds: Array.Empty<int>(),
            addBos: true,
            addEos: false,
            preTokenizerType: "gemma4");

        List<int> ids = tokenizer.Encode("hello world你", addSpecial: false);

        Assert.Equal(new[] { 13, 18, 9 }, ids);
        Assert.Equal("hello world你", tokenizer.Decode(ids));
        Assert.Equal(0, tokenizer.Encode("hello", addSpecial: true)[0]);
    }

    [Fact]
    public void Encode_Gemma4PreservesKnownNewlineRuns()
    {
        string[] vocab = { "\n", "\n\n" };
        var tokenizer = new BpeTokenizer(
            vocab,
            new[] { 1, 1 },
            Array.Empty<string>(),
            bosTokenId: -1,
            eosTokenIds: Array.Empty<int>(),
            addBos: false,
            addEos: false,
            preTokenizerType: "gemma4");

        Assert.Equal(new[] { 1 }, tokenizer.Encode("\n\n", addSpecial: false));
    }

    [Fact]
    public void Encode_Gemma4FallsBackToRawUtf8ByteTokens()
    {
        string[] vocab = { "<0xF0>", "<0x9F>", "<0x99>", "<0x82>" };
        var tokenizer = new BpeTokenizer(
            vocab,
            new[] { 6, 6, 6, 6 },
            Array.Empty<string>(),
            bosTokenId: -1,
            eosTokenIds: Array.Empty<int>(),
            addBos: false,
            addEos: false,
            preTokenizerType: "gemma4");

        List<int> ids = tokenizer.Encode("🙂", addSpecial: false);

        Assert.Equal(new[] { 0, 1, 2, 3 }, ids);
        Assert.Equal("🙂", tokenizer.Decode(ids));
    }

    [Fact]
    public void ResolveAddBosToken_ForcesGemma4BosWithoutTemplateMarker()
    {
        Assert.True(ModelBase.ResolveAddBosToken(
            addBosFromMetadata: false,
            bosTokenId: 2,
            chatTemplate: "",
            tokenizerModel: "gemma4"));
    }

    [Theory]
    [InlineData("llama", true)]
    [InlineData("t5", true)]
    [InlineData("gemma4", false)]
    [InlineData("gpt2", false)]
    public void UsesSentencePieceTokenizer_DispatchesProductionTokenizerFamily(
        string tokenizerModel,
        bool expected)
    {
        Assert.Equal(expected, ModelBase.UsesSentencePieceTokenizer(tokenizerModel));
    }

    [Fact]
    public void ResolveEogTokenIds_IncludesBothQwenControlEndings()
    {
        string[] vocab = { "ordinary", "<|endoftext|>", "<|im_end|>", "extra" };

        int[] eos = ModelBase.ResolveEogTokenIds(vocab, eosId: 2, extraEosIds: new[] { 3 });

        Assert.Equal(new[] { 1, 2, 3 }, eos);
        var tokenizer = new BpeTokenizer(
            vocab,
            new[] { 1, 3, 3, 3 },
            Array.Empty<string>(),
            bosTokenId: -1,
            eosTokenIds: eos,
            addBos: false,
            addEos: false);
        Assert.True(tokenizer.IsEos(1));
        Assert.True(tokenizer.IsEos(2));
        Assert.False(tokenizer.IsEos(0));
    }

    [Fact]
    public void ResolveEogTokenIds_UsesOnlyDeclaredEndOfTurnId()
    {
        string[] vocab = Enumerable.Range(0, 107).Select(i => $"token-{i}").ToArray();

        Assert.Equal(
            new[] { 1 },
            ModelBase.ResolveEogTokenIds(vocab, eosId: 1));
        Assert.Equal(
            new[] { 1, 106 },
            ModelBase.ResolveEogTokenIds(vocab, eosId: 1, declaredEotId: 106));
    }

    [Fact]
    public void ResolveEogTokenIds_FoldsDeclaredEndOfMessageId()
    {
        // GLM-5.x: eos <|endoftext|>, eot <|user|>, eom <|observation|>. llama.cpp stops
        // on all three; without the eom id the model wrote its own tool results.
        string[] vocab = { "a", "<|endoftext|>", "<|user|>", "<|observation|>" };
        Assert.Equal(
            new[] { 1, 2, 3 },
            ModelBase.ResolveEogTokenIds(vocab, eosId: 1, declaredEotId: 2, declaredEomId: 3));
        Assert.Equal(
            new[] { 1, 2 },
            ModelBase.ResolveEogTokenIds(vocab, eosId: 1, declaredEotId: 2));
    }

    [Fact]
    public void ResolveEogTokenIds_TreatsQwenFimControlsAsEndOfGeneration()
    {
        // Qwen 3.5-family GGUFs declare only <|im_end|> as eos_token_id, but llama.cpp
        // also stops on the FIM padding/repository/separator controls they carry.
        string[] vocab = { "ordinary", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>" };

        Assert.Equal(new[] { 1, 2, 3, 4 }, ModelBase.ResolveEogTokenIds(vocab, eosId: 1));
    }

    [Fact]
    public void Encode_ParsesNormalTypedEogMarkerAsSpecialToken()
    {
        string[] vocab = { "a", "b", "<|tool_response>" };
        var tokenizer = new BpeTokenizer(
            vocab,
            new[] { 1, 1, 1 },
            Array.Empty<string>(),
            bosTokenId: -1,
            eosTokenIds: new[] { 2 },
            addBos: false,
            addEos: false,
            preTokenizerType: "gemma4");

        Assert.Equal(
            new[] { 0, 2, 1 },
            tokenizer.Encode("a<|tool_response>b", addSpecial: false));
    }

    [Fact]
    public void Encode_ParsesNormalTypedEogMarkerForDefaultBpeTokenizer()
    {
        // EOG-token promotion is a llama.cpp vocabulary rule, not specific to
        // Gemma 4's SPM-style pre-tokenizer.
        string[] vocab = { "a", "b", "<|im_end|>" };
        var tokenizer = new BpeTokenizer(
            vocab,
            new[] { 1, 1, 1 },
            Array.Empty<string>(),
            bosTokenId: -1,
            eosTokenIds: new[] { 2 },
            addBos: false,
            addEos: false);

        Assert.Equal(
            new[] { 0, 2, 1 },
            tokenizer.Encode("a<|im_end|>b", addSpecial: false));
    }

    [Fact]
    public void ResolveEogTokenIds_AppliesLlamaHarmonyAndGemmaWorkarounds()
    {
        string[] harmony = { "<|return|>", "<|call|>", "<|end|>", "ordinary" };
        Assert.Equal(new[] { 0, 1 }, ModelBase.ResolveEogTokenIds(harmony, eosId: 2));

        string[] solar = { "<|calls|>", "<|flush|>", "<|end|>", "ordinary" };
        Assert.Equal(new[] { 0, 1 }, ModelBase.ResolveEogTokenIds(solar, eosId: 2));

        string[] gemma = { "<|tool_response>", "</s>", "<eos>", "ordinary" };
        Assert.Equal(new[] { 0, 2 }, ModelBase.ResolveEogTokenIds(gemma, eosId: 1));
    }
}
