// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

using TensorSharp.Models.Lfm3;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Scheduling;

namespace TensorSharp.Models.Audio
{
    /// <summary>The language of a conversation's words, where they tell it for certain. A model that is told a wrong one answers in it.</summary>
    public static partial class SpokenLanguage
    {
        /// <summary>The first word of an English reply mostly tells it.</summary>
        private const int WordsThatTell = 3;

        /// <summary>A Japanese reply may begin with two characters that Chinese has too.</summary>
        private const int CharactersThatTell = 4;

        // Common English words that are none in German, French, Spanish, Italian or Portuguese.
        private static readonly HashSet<string> s_english = new(StringComparer.OrdinalIgnoreCase)
        {
            "the", "you", "your", "it", "that", "this", "these", "those", "what", "which", "who", "how", "when", "where", "why", "are", "were", "have", "can",
            "could", "would", "should", "with", "from", "my", "our", "they", "their", "she", "of", "and", "about", "there", "here", "some", "please", "tell", "let",
            "sorry", "sure", "yes", "hello", "thanks", "thank", "good", "great", "well", "does", "did", "is", "need", "want", "know", "give", "many", "much",
            "any", "every", "old", "one", "two", "today", "tomorrow",
        };

        // Common words of those five that are none in English.
        private static readonly HashSet<string> s_others = new(StringComparer.OrdinalIgnoreCase)
        {
            "der", "das", "und", "ist", "nicht", "ein", "eine", "einen", "ich", "sie", "wir", "mit", "zu", "auf", "es", "gibt", "sind", "haben", "kann", "wie", "oder",
            "auch", "noch", "uhr", "le", "la", "les", "un", "une", "est", "et", "il", "elle", "vous", "nous", "je", "du", "des", "que", "qui", "dans", "avec", "pas", "sont",
            "ce", "cette", "de", "el", "los", "las", "por", "para", "con", "una", "del", "hay", "tiene", "como", "muy", "os", "um", "uma", "em", "tem", "ele", "ela", "lo",
            "gli", "di", "che", "sono", "della", "ci", "ho", "si", "non", "nel", "questo",
        };

        [GeneratedRegex(@"[A-Za-zÀ-ɏ]+")]
        private static partial Regex LatinWord();

        /// <summary>The last word, and an "I" before it: the word may go on, and tells what that is.</summary>
        [GeneratedRegex(@"(\bI\s+)?[A-Za-zÀ-ɏ]*\z")]
        private static partial Regex Unfinished();

        /// <summary>An "I" that is not the article of an Italian plural (<c>I gatti</c>).</summary>
        [GeneratedRegex(@"\bI\b(?!\s+\p{L}+i\b)")]
        private static partial Regex EnglishI();

        /// <summary>A sound tag of the model's (<c>[laughter]</c>, <c>&lt;strong&gt;</c>), or its beginning.</summary>
        [GeneratedRegex(@"\[[^\]]*\]?|<[^>]*>?")]
        private static partial Regex Tag();

        /// <summary>The code of the language <paramref name="text"/> is in, or null: its script's (<see cref="Lfm3SpeechPrompt.LanguageOfText"/>), or
        /// English where a common English word is in it. Other Latin letters do not tell.</summary>
        public static string Of(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return null;
            return Lfm3SpeechPrompt.LanguageOfText(text)
                ?? (EnglishI().IsMatch(text) || LatinWord().Matches(text).Any(word => s_english.Contains(word.Value)) ? "en" : null);
        }

        /// <summary>Whether <paramref name="text"/>, in Latin letters, is in another language than English for all it tells: one with accents, or with a common word of
        /// German, French, Spanish, Italian or Portuguese. An English word in it counts for more.</summary>
        public static bool IsAnother(string text)
            => Of(text) != "en" && (text.Any(c => c is >= 'À' and <= 'ɏ' and not ('×' or '÷'))
                || LatinWord().Matches(text).Any(word => s_others.Contains(word.Value) && word.ValueSpan.ContainsAnyInRange('a', 'z')));

        /// <summary>Of what somebody said, the newest first, the first words that tell their language, else the first of all, or null.</summary>
        public static string Telling(IEnumerable<string> said)
        {
            string newest = null;
            foreach (string words in said)
            {
                if (Of(words) != null) return words;
                if (!string.IsNullOrWhiteSpace(words)) newest ??= words;
            }
            return newest;
        }

        /// <summary>The language of a reply that begins with <paramref name="text"/> (null: not told), and whether more of it would not tell more.</summary>
        /// <param name="whole">The reply is no longer than that.</param>
        public static (string Language, bool Settled) OfOpening(string text, bool whole)
        {
            string said = Tag().Replace(text, " ");
            if (whole) return (Of(said), true);
            said = Unfinished().Replace(said, "", 1);
            string language = Of(said);
            if (language == "zh" && said.Count(c => c is >= '一' and <= '鿿') < CharactersThatTell) return (null, false);
            return (language, language != null || LatinWord().Count(said) >= WordsThatTell);
        }
    }

    /// <summary>
    /// The step driver of a request that finds out the language of a spoken turn: the one the model would answer it in if it were all of the conversation.
    /// It takes the likeliest tokens of that reply and ends as soon as they tell, or will not.
    /// </summary>
    public sealed class SpokenLanguageDriver : ISequenceStepDriver
    {
        /// <summary>The most tokens the request takes: a sound tag and a few words.</summary>
        public const int MostTokens = 16;

        private readonly ITokenizer _tokenizer;
        private readonly List<byte> _said = new();
        private bool _over;

        public SpokenLanguageDriver(ITokenizer tokenizer) => _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));

        /// <summary>The language (a code), once the request has ended; null: it is not told.</summary>
        public string Language { get; private set; }

        public bool NextNeedsLogits => !_over;

        public bool NextNeedsHidden => false;

        public DriverSlot Next(float[] logits, float[] hidden, Func<int> drawToken)
        {
            if (_over) return DriverSlot.Stop();
            int token = drawToken();
            bool ends = _tokenizer.IsEos(token);
            if (!ends) _tokenizer.AppendTokenBytes(token, _said);
            (Language, _over) = SpokenLanguage.OfOpening(Encoding.UTF8.GetString(CollectionsMarshal.AsSpan(_said)), ends);
            return _over ? DriverSlot.Stop() : DriverSlot.Text(token);
        }

        public void Dispose() => _over = true;
    }
}
