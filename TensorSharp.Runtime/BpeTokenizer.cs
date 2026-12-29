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
using System.Globalization;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Optional capability for tokenizers that know which of their ids are
    /// control / special tokens rather than literal text.
    /// </summary>
    /// <remarks>
    /// Grammar-constrained decoding needs this: a control token such as
    /// <c>&lt;|im_start|&gt;</c> has a printable spelling, so a grammar that
    /// admits ordinary characters (any JSON string, say) would happily accept it
    /// as if the model had typed those angle brackets. Excluding them from the
    /// vocabulary trie keeps constraint decisions about *text*.
    /// Implemented by the real tokenizers; test doubles need not.
    /// </remarks>
    public interface ISpecialTokenVocabulary
    {
        /// <summary>Ids that are control/special markers, not literal text.</summary>
        IReadOnlyCollection<int> SpecialTokenIds { get; }

        /// <summary>Whether the model's format tells a special token from text that spells it, in what the model reads
        /// (<see cref="BpeTokenizer.QuotedMark"/>) and in what it writes (<see cref="ReplyText"/>). False where a spelled
        /// one becomes the token.</summary>
        bool TellsSpecialTokensFromText => false;
    }

    public interface ITokenizer
    {
        string[] Vocab { get; }
        int BosTokenId { get; }
        int[] EosTokenIds { get; }
        int VocabSize { get; }
        List<int> Encode(string text, bool addSpecial = true);
        string Decode(List<int> ids);
        void AppendTokenBytes(int tokenId, List<byte> buffer);
        bool IsEos(int tokenId);
        int LookupToken(string tokenStr);
    }

    public class BpeTokenizer : ITokenizer, ISpecialTokenVocabulary
    {
        private int[]? _specialTokenIds;

        /// <inheritdoc/>
        public IReadOnlyCollection<int> SpecialTokenIds =>
            _specialTokenIds ??= BuildSpecialTokenIds();

        private int[] BuildSpecialTokenIds()
        {
            var ids = new List<int>(_specialTokens.Count);
            foreach (string s in _specialTokens)
                if (_vocabLookup.TryGetValue(s, out int id)) ids.Add(id);
            foreach (int id in _eosTokenIds) ids.Add(id);
            return ids.Distinct().ToArray();
        }

        private readonly string[] _vocab;
        private readonly Dictionary<string, int> _vocabLookup;
        private readonly Task<BpeMerger> _merger;
        private readonly List<string> _specialTokens;
        private readonly Regex[] _pretokenizerPasses;
        private readonly bool _digitsFromTheRight;

        /// <summary>
        /// Stands inside a control token's text where a prompt quotes it ("[\uFDD0INST]"): <see cref="Encode"/> then reads the quote as text, and
        /// drops the mark. For renderers whose format encodes the caller's text without control tokens (Mistral 5's). U+FDD0 is a noncharacter,
        /// which Unicode sets aside for a program's own use. In a reply's text it stands in front of a control token (<see cref="ReplyText"/>).
        /// </summary>
        public const char QuotedMark = '\uFDD0';

        /// <inheritdoc/>
        public bool TellsSpecialTokensFromText { get; }
        private readonly int _bosTokenId;
        private readonly int[] _eosTokenIds;
        private readonly bool _addBos;
        private readonly bool _addEos;
        private readonly bool _spmStyleBpe;
        private readonly bool _normalizeNfc;

        // A BPE piece is independent only AFTER the pre-tokenizer has split the
        // complete text. Caching whole messages or arbitrary prefixes would change
        // merges at their boundaries. Agent prompts repeat thousands of these
        // pieces (instructions, tool schemas and history) on every request.
        // Values never escape this tokenizer; Encode copies ids into its own list.
        private readonly ConcurrentDictionary<string, int[]> _pieceCache = new(StringComparer.Ordinal);
        private readonly Queue<string> _pieceCacheOrder = new();
        private readonly object _pieceCacheGate = new();
        private int _pieceCacheBytes;
        private const int MaxCachedPieceLength = 256;
        private const int MaxCachedPieces = 16384;
        private const int MaxPieceCacheBytes = 4 * 1024 * 1024;

        public string[] Vocab => _vocab;
        public int BosTokenId => _bosTokenId;
        public int[] EosTokenIds => _eosTokenIds;
        public int VocabSize => _vocab.Length;

        /// <param name="normalizeNfc">The GGUF's <c>tokenizer.ggml.normalizer.nfc</c>: put every
        /// text fragment into Unicode NFC before it is pre-tokenized, as the HF tokenizer's
        /// <c>{"type": "NFC"}</c> normalizer and llama.cpp do (MiniMax-M2/M3). Without it a
        /// decomposed "e&#x301;", a Hangul jamo run or an Angstrom sign reach the model as ids
        /// it never saw for that text.</param>
        public BpeTokenizer(string[] vocab, int[] tokenTypes, string[] merges,
            int bosTokenId, int[] eosTokenIds, bool addBos, bool addEos,
            string? preTokenizerType = null, bool normalizeNfc = false)
        {
            _vocab = vocab;
            _bosTokenId = bosTokenId;
            _eosTokenIds = eosTokenIds;
            _addBos = addBos;
            _addEos = addEos;
            _normalizeNfc = normalizeNfc;
            _spmStyleBpe = string.Equals(
                preTokenizerType, "gemma4", StringComparison.OrdinalIgnoreCase);

            _vocabLookup = new Dictionary<string, int>(vocab.Length, StringComparer.Ordinal);
            for (int i = 0; i < vocab.Length; i++)
                _vocabLookup[vocab[i]] = i;

            _merger = BpeMerger.Start(_vocabLookup, vocab.Length, merges);

            const int TOKEN_TYPE_CONTROL = 3;
            const int TOKEN_TYPE_USER_DEFINED = 4;
            var eogIds = new HashSet<int>(eosTokenIds);
            _specialTokens = new List<string>();
            for (int i = 0; i < vocab.Length; i++)
            {
                if ((tokenTypes != null && i < tokenTypes.Length &&
                     (tokenTypes[i] == TOKEN_TYPE_CONTROL ||
                      tokenTypes[i] == TOKEN_TYPE_USER_DEFINED)) ||
                    eogIds.Contains(i))
                {
                    _specialTokens.Add(vocab[i]);
                }
            }

            string pattern = ResolvePreTokenizerPattern(preTokenizerType);

            _pretokenizerPasses = preTokenizerType is "joyai-llm" or "deepseek-v3" or "hunyuan-dense"
                ? new[]
                {
                    new Regex(@"\p{N}{1,3}", RegexOptions.Compiled),
                    new Regex(@"[一-龥぀-ゟ゠-ヿ]+", RegexOptions.Compiled),
                    new Regex(pattern, RegexOptions.Compiled),
                }
                : new[] { new Regex(pattern, RegexOptions.Compiled) };
            _digitsFromTheRight = preTokenizerType is "tekken-num3" or "raon";
            TellsSpecialTokensFromText = preTokenizerType is "tekken-num3";
        }

        /// <summary>
        /// The pre-tokenizer split regex for a given <c>tokenizer.ggml.pre</c> value,
        /// mirroring llama.cpp's <c>LLAMA_VOCAB_PRE_TYPE_*</c> table. Extracted from the
        /// constructor so the mapping can be unit-tested without a vocabulary.
        /// </summary>
        internal static string ResolvePreTokenizerPattern(string? preTokenizerType)
        {
            return preTokenizerType switch
            {
                // llama.cpp maps tokenizer.ggml.pre in {gpt-4o, llama4, kanana2, talkie}
                // to the same LLAMA_VOCAB_PRE_TYPE_GPT4O regex (llama-vocab.cpp:2293-2299).
                // Without "llama4" here these vocabs fell through to the default
                // pattern, whose \p{N} splits every digit individually - so "17"
                // tokenized as '1','7' instead of the single "17" token and every
                // numeric prompt diverged from llama.cpp.
                // MiniMax-M2/M3 ("minimax-m2", LLAMA_VOCAB_PRE_TYPE_MINIMAX_M2) share the arm:
                // their tokenizer.json Split regex is this exact string.
                // Inkling 2 ("inkling2") is GPT-4o's too, without a BOS token (llama-vocab.cpp).
                "gpt-4o" or "llama4" or "kanana2" or "talkie" or "minimax-m2" or "inkling2" =>
                    @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|" +
                    @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|" +
                    @"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                // GLM-4 / GLM-5.x (llama.cpp LLAMA_VOCAB_PRE_TYPE_CHATGLM4, selected by
                // tokenizer.ggml.pre "glm4" or "chatglm-bpe"). The default below splits
                // every digit, so "INV-472" reached GLM-5.3-Flash as digits it was never
                // trained on and it quoted it back as "INV-4472".
                "glm4" or "chatglm-bpe" =>
                    @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                // LiquidAI LFM2 / LFM3 (tokenizer.ggml.pre "lfm2"): llama.cpp's LLAMA_VOCAB_PRE_TYPE_LLAMA3 regex
                // (llama-vocab.cpp, the "adapted" form with case-sensitive contraction alternatives) and
                // ignore_merges, which Encode applies to every vocabulary (a piece in the vocabulary is one token).
                // The default below splits every digit; LLAMA3 keeps runs of up to three, so "2026" is "202" + "6".
                "lfm2" =>
                    @"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                "tekken" =>
                    @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|" +
                    @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|" +
                    @"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                // Mistral 5 (llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3): Tekken with digits in threes from the right
                // ("12345" is "12" + "345"), which SplitForBpe counts off: the published regex looks ahead to the end of the
                // run for every piece, a second for 80,000 digits.
                "tekken-num3" =>
                    @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|" +
                    @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|" +
                    @"\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                // Qwen3.5 keeps Unicode combining marks attached to letters and
                // excludes them from the punctuation run. This matches llama.cpp's
                // tokenizer.ggml.pre == "qwen35" pre-tokenizer exactly.
                "qwen35" or "qwen4" =>
                    @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                // DeepSeek V3/V4 family pre-tokenizer (llama.cpp DEEPSEEK3_LLM /
                // JOYAI_LLM). Numbers and CJK are isolated in preceding passes.
                // Combining these into one alternation changes boundaries at mixed
                // CJK/Latin text and can incorrectly attach whitespace to CJK.
                "joyai-llm" or "deepseek-v3" or "hunyuan-dense" =>
                    @"[!""#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|" +
                    @"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|" +
                    @" ?[\p{P}\p{S}]+[\r\n]*|" +
                    @"\s*[\r\n]+|\s+(?!\S)|\s+",
                // Gemma 4 uses BPE merge ranks, but with SentencePiece-style
                // whitespace escaping and raw UTF-8 code points rather than
                // GPT-2's byte-to-Unicode alphabet.  Merges run across the
                // complete text, splitting only at newline runs.
                "gemma4" =>
                    @"[^\n]+|[\n]+",
                // GPT-2's own pattern (llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT2), which Whisper's
                // tokenizer keeps: whole digit runs, one optional leading space per piece.
                "whisper" =>
                    @"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
                // KRAFTON Raon-1 (llama.cpp LLAMA_VOCAB_PRE_TYPE_RAON): tokenizer.json's Split regex as published. Runs of
                // CJK and of other letters (with their marks) are separate pieces, a single space joins letter runs ("hello
                // world" is one piece), and digits group in threes from the right ("12345" is "12" + "345": see "tekken-num3").
                "raon" =>
                    @" ?[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+|" +
                    @" ?(?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\p{L})\p{M}*)+(?: (?:(?:(?![\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff])\p{L})\p{M}*)+)*|" +
                    @"\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                _ =>
                    @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            };
        }

        public List<int> Encode(string text, bool addSpecial = true)
        {
            var fragments = new List<(string text, List<int>? ids)>();
            fragments.Add((text, null));

            foreach (var special in _specialTokens)
            {
                // Most control tokens are absent. Checking the original text once
                // avoids rebuilding/scanning every fragment left by earlier markers.
                // The remaining passes keep vocabulary-order overlap precedence.
                if (!text.Contains(special, StringComparison.Ordinal)) continue;
                int id = _vocabLookup.TryGetValue(special, out var sid) ? sid : -1;
                if (id < 0) continue;

                var newFragments = new List<(string text, List<int>? ids)>();
                foreach (var frag in fragments)
                {
                    if (frag.ids != null)
                    {
                        newFragments.Add(frag);
                        continue;
                    }

                    int startIdx = 0;
                    while (true)
                    {
                        int idx = frag.text.IndexOf(special, startIdx, StringComparison.Ordinal);
                        if (idx < 0)
                        {
                            if (startIdx < frag.text.Length)
                                newFragments.Add((frag.text.Substring(startIdx), null));
                            break;
                        }

                        if (idx > startIdx)
                            newFragments.Add((frag.text.Substring(startIdx, idx - startIdx), null));
                        newFragments.Add((special, new List<int> { id }));
                        startIdx = idx + special.Length;
                    }
                }
                fragments = newFragments;
            }

            var ids = new List<int>();
            bool quotes = TellsSpecialTokensFromText && text.Contains(QuotedMark);
            foreach (var frag in fragments)
            {
                if (frag.ids != null)
                {
                    ids.AddRange(frag.ids);
                    continue;
                }

                // Special tokens are matched on the raw text first: their HF added-token
                // entries are normalized=false, and llama.cpp normalizes each remaining
                // fragment, not the whole prompt.
                string fragmentText = quotes ? frag.text.Replace(QuotedMark.ToString(), "", StringComparison.Ordinal) : frag.text;
                if (_normalizeNfc) fragmentText = NormalizeNfc(fragmentText);
                foreach (string split in SplitForBpe(fragmentText))
                {
                    if (_pieceCache.TryGetValue(split, out int[]? cached))
                    {
                        ids.AddRange(cached);
                        continue;
                    }

                    int first = ids.Count;
                    if (_spmStyleBpe)
                    {
                        string spmNormalized = split.Replace(" ", "\u2581", StringComparison.Ordinal);

                        // llama.cpp preserves a complete newline run when the
                        // vocabulary contains it.  Otherwise normal BPE merging
                        // starts from Unicode code points.
                        if (!spmNormalized.AsSpan().ContainsAnyExcept('\n') &&
                            _vocabLookup.TryGetValue(spmNormalized, out int newlineId))
                            ids.Add(newlineId);
                        else
                            _merger.GetAwaiter().GetResult().Encode(spmNormalized, codePoints: true, ids, ByteFallback);
                    }
                    else
                    {
                        string normalized = NormalizeSplit(split);
                        if (_vocabLookup.TryGetValue(normalized, out int directId))
                            ids.Add(directId);
                        else
                            _merger.GetAwaiter().GetResult().Encode(normalized, codePoints: false, ids, unknown: null);
                    }
                    CachePiece(split, CollectionsMarshal.AsSpan(ids)[first..]);
                }
            }

            if (addSpecial)
            {
                if (_addBos)
                    ids.Insert(0, _bosTokenId);
                if (_addEos && _eosTokenIds.Length > 0)
                    ids.Add(_eosTokenIds[0]);
            }

            return ids;
        }

        private void CachePiece(string text, ReadOnlySpan<int> ids)
        {
            // Do not retain long one-off payloads, including base64 and image text.
            if (text.Length > MaxCachedPieceLength) return;
            int bytes = text.Length * sizeof(char) + ids.Length * sizeof(int);
            if (bytes > MaxPieceCacheBytes) return;
            lock (_pieceCacheGate)
            {
                if (_pieceCache.ContainsKey(text)) return;
                while (_pieceCacheOrder.Count >= MaxCachedPieces
                    || _pieceCacheBytes + bytes > MaxPieceCacheBytes)
                {
                    string oldest = _pieceCacheOrder.Dequeue();
                    if (_pieceCache.TryRemove(oldest, out int[]? removed))
                        _pieceCacheBytes -= oldest.Length * sizeof(char) + removed.Length * sizeof(int);
                }
                _pieceCache[text] = ids.ToArray();
                _pieceCacheOrder.Enqueue(text);
                _pieceCacheBytes += bytes;
            }
        }

        /// <summary>
        /// Unicode NFC of one text fragment, with llama.cpp's ASCII fast path (ASCII is
        /// already NFC). Text that is not well-formed UTF-16 - a lone surrogate - is kept
        /// as is, the same choice llama.cpp makes for malformed UTF-8.
        /// </summary>
        internal static string NormalizeNfc(string text)
        {
            if (!text.AsSpan().ContainsAnyExceptInRange('\0', '\u007f'))
                return text;
            try
            {
                return text.Normalize(NormalizationForm.FormC);
            }
            catch (ArgumentException)
            {
                return text;
            }
        }

        /// <summary>
        /// Apply isolated split passes without dropping unmatched text. .NET regex
        /// Unicode categories classify UTF-16 code units, unlike the code-point
        /// categories in the reference tokenizers. Match a category-equivalent BMP
        /// projection for supplementary characters, then recover original spans.
        /// The common BMP-only path uses the original string without projection.
        /// </summary>
        internal IReadOnlyList<string> SplitForBpe(string text)
        {
            string matchText = text;
            List<int>? offsets = null;
            if (text.AsSpan().IndexOfAnyInRange('\uD800', '\uDFFF') >= 0)
            {
                var projected = new StringBuilder(text.Length);
                offsets = new List<int>(text.Length + 1);
                int sourceOffset = 0;
                foreach (Rune rune in text.EnumerateRunes())
                {
                    offsets.Add(sourceOffset);
                    projected.Append(rune.IsBmp ? (char)rune.Value : CategoryRepresentative(Rune.GetUnicodeCategory(rune)));
                    sourceOffset += rune.Utf16SequenceLength;
                }
                offsets.Add(text.Length);
                matchText = projected.ToString();
            }

            var ranges = new List<(int Start, int Length)> { (0, matchText.Length) };
            foreach (Regex pass in _pretokenizerPasses)
            {
                var next = new List<(int Start, int Length)>();
                foreach (var range in ranges)
                {
                    int position = 0;
                    foreach (var match in pass.EnumerateMatches(matchText.AsSpan(range.Start, range.Length)))
                    {
                        if (match.Index > position) next.Add((range.Start + position, match.Index - position));
                        if (match.Length > 0) next.Add((range.Start + match.Index, match.Length));
                        position = match.Index + match.Length;
                    }
                    if (position < range.Length) next.Add((range.Start + position, range.Length - position));
                }
                ranges = next;
            }

            var splits = new List<string>(ranges.Count);
            void Add(int from, int to)
            {
                int start = offsets == null ? from : offsets[from], end = offsets == null ? to : offsets[to];
                splits.Add(text.Substring(start, end - start));
            }
            foreach (var range in ranges)
            {
                int from = range.Start, end = range.Start + range.Length;
                if (_digitsFromTheRight && char.IsNumber(matchText[from]))
                    for (; end - from > 3; from += (end - from - 1) % 3 + 1)
                        Add(from, from + (end - from - 1) % 3 + 1);
                Add(from, end);
            }
            return splits;
        }

        // Representatives avoid ASCII and the explicit CJK/kana ranges used by
        // pre-tokenizers; only the Unicode category of a supplementary rune should
        // affect their generic letter, number, punctuation and symbol branches.
        private static char CategoryRepresentative(UnicodeCategory category) => category switch
        {
            UnicodeCategory.UppercaseLetter => 'Ω',
            UnicodeCategory.LowercaseLetter => 'α',
            UnicodeCategory.TitlecaseLetter => 'ǅ',
            UnicodeCategory.ModifierLetter => 'ʰ',
            UnicodeCategory.OtherLetter => 'ꀀ',
            UnicodeCategory.NonSpacingMark => '\u0301',
            UnicodeCategory.SpacingCombiningMark => '\u0903',
            UnicodeCategory.EnclosingMark => '\u0488',
            UnicodeCategory.DecimalDigitNumber => '٠',
            UnicodeCategory.LetterNumber => 'Ⅻ',
            UnicodeCategory.OtherNumber => '²',
            UnicodeCategory.ConnectorPunctuation => '‿',
            UnicodeCategory.DashPunctuation => '‐',
            UnicodeCategory.OpenPunctuation => '❨',
            UnicodeCategory.ClosePunctuation => '❩',
            UnicodeCategory.InitialQuotePunctuation => '‘',
            UnicodeCategory.FinalQuotePunctuation => '’',
            UnicodeCategory.OtherPunctuation => '※',
            UnicodeCategory.MathSymbol => '∑',
            UnicodeCategory.CurrencySymbol => '¢',
            UnicodeCategory.ModifierSymbol => '˂',
            UnicodeCategory.OtherSymbol => '♥',
            UnicodeCategory.Format => '\u200B',
            UnicodeCategory.PrivateUse => '\uE000',
            _ => '\u0378',
        };

        private string NormalizeSplit(string split)
        {
            var sb = new StringBuilder();
            foreach (byte b in Encoding.UTF8.GetBytes(split))
            {
                char r = (char)b;
                if (r == 0x00ad)
                    r = (char)0x0143;
                else if (r <= 0x0020)
                    r = (char)(r + 0x0100);
                else if (r >= 0x007f && r <= 0x00a0)
                    r = (char)(r + 0x00a2);
                sb.Append(r);
            }
            return sb.ToString();
        }

        private void ByteFallback(string text, List<int> ids)
        {
            foreach (byte b in Encoding.UTF8.GetBytes(text))
            {
                string byteToken = $"<0x{b:X2}>";
                if (_vocabLookup.TryGetValue(byteToken, out int id))
                    ids.Add(id);
            }
        }

        public void AppendTokenBytes(int tokenId, List<byte> buffer)
        {
            string token = _vocab[tokenId];

            if (_spmStyleBpe)
            {
                if (token.Length == 6 &&
                    token.StartsWith("<0x", StringComparison.Ordinal) &&
                    token.EndsWith(">", StringComparison.Ordinal) &&
                    byte.TryParse(
                        token.Substring(3, 2),
                        System.Globalization.NumberStyles.HexNumber,
                        null,
                        out byte byteValue))
                {
                    buffer.Add(byteValue);
                    return;
                }

                token = token.Replace("\u2581", " ", StringComparison.Ordinal);
                buffer.AddRange(Encoding.UTF8.GetBytes(token));
                return;
            }

            foreach (char r in token)
            {
                if (r == 0x0100) continue;
                if (r > 0x0100 && r <= 0x0120) { buffer.Add((byte)(r - 0x0100)); continue; }
                if (r >= 0x0121 && r <= 0x0142) { buffer.Add((byte)(r - 0x00A2)); continue; }
                if (r == 0x0143) { buffer.Add(0xAD); continue; }
                if (r == 0x2581) { buffer.Add(0x20); continue; }
                if (r < 0x100) { buffer.Add((byte)r); continue; }
                foreach (byte b in Encoding.UTF8.GetBytes(new[] { r }))
                    buffer.Add(b);
            }
        }

        public string Decode(List<int> ids)
        {
            var bytes = new List<byte>();
            foreach (int id in ids)
                AppendTokenBytes(id, bytes);
            return Encoding.UTF8.GetString(bytes.ToArray());
        }

        public bool IsEos(int tokenId) => _eosTokenIds.Contains(tokenId);

        /// <summary>
        /// Look up a token string (e.g. "&lt;|image_pad|&gt;") and return its token ID, or -1 if not found.
        /// </summary>
        public int LookupToken(string tokenStr)
        {
            return _vocabLookup.TryGetValue(tokenStr, out int id) ? id : -1;
        }
    }
}
