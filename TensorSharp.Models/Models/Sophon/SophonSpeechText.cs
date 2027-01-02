// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using TensorSharp.Models.Audio;

namespace TensorSharp.Models.Sophon
{
    /// <summary>How long a segment of speech gets before it ends by itself.</summary>
    /// <param name="Seek">From here on it ends at the next of <paramref name="Ends"/>, or of <paramref name="SpacedEnds"/> with a space
    /// after it ("3.5" is no sentence end): seconds of speech, estimated, or characters.</param>
    /// <param name="Force">From here on at any clause end near, or where it is.</param>
    /// <param name="Soon">Where it is to end soon (<see cref="SophonSpeechText.EndsSoonFrom"/>): with a clause, once it has this many seconds of speech, estimated.</param>
    internal sealed record SophonSegments(double Seek, double Force, bool InCharacters, string Ends, string SpacedEnds, double Soon)
    {
        /// <summary>A talker whose speech degrades after about a minute. (How it speaks clause by clause was not measured: where it is behind, it ends one only where it would break
        /// off within a word, <see cref="SophonSpeechText.EndBeforeWait"/>.)</summary>
        public static readonly SophonSegments Flash = new(25, 40, false, "。！？!?；;…\n", ".", double.PositiveInfinity);

        /// <summary>One that skips the end of a text much longer than this, or cuts it. Clause by clause it speaks as well as in one piece: in half an hour of each, 5,620
        /// words, the 27B heard 0.7% and 0.4% otherwise than written, and 0.3% of both apart from a made-up name and from how it writes numbers. They took as long. A segment
        /// that ends between two words adds a pause of 0.2 s there.</summary>
        public static readonly SophonSegments V2 = new(150, 300, true, "，。！？!?；;…\n", ",.", 1.2);
    }

    /// <summary>
    /// What the talker reads of a reply while the thinker writes it: the tokens of the text to speak, handed out as soon as no
    /// later text can change them, in segments. A segment is one context of the talker: it loses its way in a long one
    /// (<see cref="SophonSegments"/>), so a long text is cut, and a passage (<see cref="EndPassage"/>: nothing follows for a while) ends one too.
    /// <para>
    /// The rules are the project's (its thinker-to-talker step and segmenter). They look at the text only, never at how much of
    /// it has been spoken, so a reply is spoken the same however fast its text comes: but for <see cref="EndBeforeWait"/> and <see cref="EndsSoonFrom"/>, where it would
    /// stand still.
    /// </para>
    /// Not thread safe: the speaker's worker owns it.
    /// </summary>
    internal sealed class SophonSpeechText
    {
        private const int ForceReach = 12;

        /// <summary>A segment has no more tokens than this (a text of marks alone takes no time by the estimate).</summary>
        private const int MostTokens = 600;

        /// <summary>Marks that close what is before them: the talker does not begin with one where a segment ended before it.</summary>
        private const string Closing = "，。、！？；：…”’）」』】》,.!?;:)]}";

        /// <summary>A word that begins with a capital and has no more letters may be cut short by its point ("Dr.", "Prof.").</summary>
        private const int LongestAbbreviation = 4;

        /// <summary>An aside in brackets longer than this is text.</summary>
        private const int LongestTag = 40;

        private const string ClauseEnds = "，,、：:.";

        /// <summary>Marks that end a clause wherever they are, and those that do in some texts.</summary>
        private const string SureEnds = "，。！？!?；;：…\n", LikelyEnds = "、,:.";

        private readonly Func<string, List<int>> _encode;
        private readonly Func<List<int>, string> _decode;
        private readonly SophonSegments _segments;
        private readonly SpokenNumbers _numbers;
        private readonly bool _isJapanese;
        private readonly Dictionary<int, string> _pieces = new();
        private readonly List<Passage> _passages = new() { new Passage() };
        private readonly List<int> _tokens = new();
        private bool _complete, _changed, _goesOn;
        private int _soon = int.MaxValue;

        private sealed class Passage
        {
            public readonly StringBuilder Text = new();
            public bool Ended;

            /// <summary>What is spoken of it, once it has ended.</summary>
            public string Speakable;

            /// <summary>Characters of its speakable text that earlier segments spoke.</summary>
            public int Spoken;

            /// <summary>A segment has ended within it.</summary>
            public bool IsCut;
        }

        /// <param name="language">The language the text is meant to be in, or null.</param>
        public SophonSpeechText(Func<string, List<int>> encode, Func<List<int>, string> decode, SophonSegments segments = null, string language = null)
        {
            _encode = encode;
            _decode = decode;
            _segments = segments ?? SophonSegments.Flash;
            _numbers = new SpokenNumbers(language);
            _isJapanese = language == "ja";
        }

        /// <summary>The segment's tokens that no later text can change.</summary>
        public IReadOnlyList<int> Tokens => _tokens;

        /// <summary><see cref="Tokens"/> is the whole segment.</summary>
        public bool SegmentEnded { get; private set; }

        /// <summary>What the segments before this one said of the same text, where they ended for <see cref="EndsSoonFrom"/> or <see cref="EndBeforeWait"/>: this one goes on in their
        /// language, though it may begin with a name in other letters ("OpenAI的文档也写得很清楚"), or in Japanese with kanji alone.</summary>
        public string Before { get; private set; } = "";

        /// <summary>
        /// The segment is to end with the first clause that ends at this token or after it, counted from 1 (<see cref="int.MaxValue"/>: as it does by itself). The talker reads a token a
        /// frame but takes about three frames to say it: as long as the text is being written it can do no more than keep up. Once it has all of a segment it waits
        /// for nothing, and gets ahead of its listener. Tokens before this one the talker has read; later ones it may have been given, and they go back.
        /// </summary>
        public int EndsSoonFrom
        {
            get => _soon;
            set
            {
                _changed |= value != int.MaxValue && _soon == int.MaxValue;
                _soon = value;
            }
        }

        /// <summary>The segment is the last one: the text is complete and nothing follows it.</summary>
        public bool Finished => SegmentEnded && _complete && _passages.Count == 0;

        // ================================================================ the writer's side

        public void Append(string text)
        {
            if (string.IsNullOrEmpty(text) || _complete) return;
            if (_passages.Count == 0 || _passages[^1].Ended) _passages.Add(new Passage());
            _passages[^1].Text.Append(text);
            _changed = true;
        }

        /// <summary>Nothing follows for a while: what is here is spoken to its end, and later text starts a new segment.</summary>
        public void EndPassage()
        {
            if (_passages.Count == 0 || _passages[^1].Text.Length == 0) return;
            _passages[^1].Ended = true;
            _changed = true;
        }

        public void Complete()
        {
            if (_passages.Count > 0) _passages[^1].Ended = true;
            _complete = true;
            _changed = true;
        }

        /// <summary>Take back <paramref name="text"/>, the end of what was appended. What the talker already took of it is spoken
        /// as it stands; the rest of the passage goes with it.</summary>
        public void Retract(string text)
        {
            if (string.IsNullOrEmpty(text) || _passages.Count == 0 || _passages[^1].Ended) return;
            Passage last = _passages[^1];
            string kept = last.Text.ToString();
            kept = kept.EndsWith(text, StringComparison.Ordinal) ? kept[..^text.Length] : "";
            last.Text.Clear().Append(kept);
            _changed = true;
            if (_passages.Count > 1) return;
            if (SegmentEnded || _tokens.Count == 0)
            {
                // Between two segments: the text goes on behind the last one, or anew where that had taken more than is kept.
                if (Words(kept, final: true).Length >= last.Spoken) return;
                last.Text.Clear();
                (last.Spoken, last.IsCut) = (0, false);
                return;
            }
            List<int> ids = TokensOf(last, out _);
            if (ids.Count > _tokens.Count || HoldsNumber(kept)) return;
            last.Text.Clear();
            (last.Spoken, last.IsCut) = (0, false);
            SegmentEnded = true;
        }

        // ================================================================ the talker's side

        /// <summary>Take in what the writer has added.</summary>
        public void Update()
        {
            if (!_changed || SegmentEnded) return;
            _changed = false;
            while (_passages.Count > 0)
            {
                Passage passage = _passages[0];
                List<int> ids = TokensOf(passage, out string speakable);
                if (passage.Ended && _tokens.Count == 0 && !HasSomethingToSay(speakable)) ids.Clear();
                int stable = passage.Ended ? ids.Count : Math.Max(0, ids.Count - 1);
                // (A character that takes more than one token is handed out whole: what follows it may still change the way it is taken apart.)
                while (!passage.Ended && stable > _tokens.Count && _decode(ids.GetRange(0, stable)).EndsWith('\uFFFD')) stable--;
                (int count, bool ended, bool soon) = Segment(_segments, ids, stable, passage.Ended, Piece, _soon);
                for (int i = _tokens.Count; i < count; i++) _tokens.Add(ids[i]);
                if (!ended) return;
                if (count < _tokens.Count) _tokens.RemoveRange(count, _tokens.Count - count);
                passage.Spoken += _decode(ids.GetRange(0, Math.Min(count, ids.Count))).Length;
                (passage.IsCut, _goesOn) = (true, soon);
                if (passage.Ended && count >= ids.Count) _passages.RemoveAt(0);
                if (_tokens.Count == 0) Before = "";
                if (_tokens.Count > 0)
                {
                    SegmentEnded = true;
                    return;
                }
            }
            if (_complete) SegmentEnded = true;
        }

        /// <summary>
        /// The talker has nothing left to say, and what comes next takes a while: the words before that are a segment, spoken to their end. Else the voice would break off within the
        /// last of them ("apples ($1.20 each) and pears"). That is so where an aside, code or a table is being written, which it does not say.
        /// </summary>
        /// <param name="wait">What else it may be that is waited for.</param>
        /// <param name="read">So many tokens the talker has read: they stay.</param>
        public void EndBeforeWait(Wait wait = Wait.ForAside, int read = 0)
        {
            if (SegmentEnded || _tokens.Count == 0 || _passages.Count != 1 || _passages[0].Ended) return;
            Passage passage = _passages[0];
            string text = passage.Text.ToString();
            bool isSaid = Speakable(text + "a", final: false).Length > Speakable(text, final: false).Length, isNumber = HoldsNumber(text, out bool isOwnWord);
            if (isNumber ? wait < Wait.ForNumber || !isOwnWord : isSaid && wait < Wait.ForWords) return;
            List<int> ids = TokensOf(passage, out _);
            int count = isSaid && !isNumber && wait == Wait.ForWords ? WholeWords(ids, read) : ids.Count;
            // (What a tag is around stays together, where the talker has not read into it.)
            if (count > 0 && IsWithinSpan(_decode(ids.GetRange(0, count))) && WholeWords(ids, read) is > 0 and int outside) count = outside;
            // (The space behind the last word says that it is whole, and nothing else.)
            while (count > Math.Max(1, read) && string.IsNullOrWhiteSpace(Piece(ids[count - 1]))) count--;
            if (count == 0) return;
            if (count < _tokens.Count) _tokens.RemoveRange(count, _tokens.Count - count);
            for (int i = _tokens.Count; i < count; i++) _tokens.Add(ids[i]);
            passage.Spoken += _decode(ids.GetRange(0, count)).Length;
            passage.IsCut = SegmentEnded = _goesOn = true;
        }

        /// <summary>What a voice waits for that has said all it has.</summary>
        public enum Wait
        {
            /// <summary>What is not said.</summary>
            ForAside,

            /// <summary>... or a number, whose words are known once it is whole ("So the answer is ... three hundred ninety-one.").</summary>
            ForNumber,

            /// <summary>... or words, of which the last one that is here may not be whole.</summary>
            ForWords,

            /// <summary>... or anything: the writer holds it back, behind a whole word.</summary>
            ForWriter,
        }

        /// <summary>As many of <paramref name="ids"/> as are whole words, and no fewer than <paramref name="read"/>; 0 where there is no such place.</summary>
        private int WholeWords(List<int> ids, int read)
        {
            string text = _decode(ids);
            bool isJapanese = _isJapanese || (Before + text).Any(IsKana);
            for (int count = ids.Count; count >= Math.Max(1, read); count--)
            {
                // (A character may take more than one token: part of one is none of the text's.)
                string before = _decode(ids.GetRange(0, count));
                if (before.Length > 0 && text.StartsWith(before, StringComparison.Ordinal) && IsBetweenWords(text, before.Length, isJapanese) && !IsWithinSpan(before)) return count;
            }
            return 0;
        }

        /// <summary>
        /// Speech may pause at this place: a word ends there that does not go on with what comes. In a writing that sets its words apart that is beside a space (the marks in
        /// "openai.com", "T-shirt" and "p.m." are parts of a word), or behind a mark that closes something while nothing has come after it. Chinese may pause wherever a token
        /// ends; Japanese where its hiragana do, for what follows them begins a word, but for お茶 and ご飯.
        /// (Where nothing has come behind "U." it may go on as "U.S.")
        /// </summary>
        private static bool IsBetweenWords(string text, int at, bool isJapanese)
        {
            char last = text[at - 1], next = at < text.Length ? text[at] : '\0';
            if (last == '\uFFFD' || next == '\uFFFD') return false;
            if (char.IsWhiteSpace(last) || char.IsWhiteSpace(next)) return true;
            if (IsSetApart(last) && (next == '\0' || IsSetApart(next)))
                return next == '\0' && Closing.Contains(last) && last != '’' && (last != '.' || WordBeforePoint(text).Length > 1);
            return !isJapanese || !char.IsLetter(last) || next != '\0' && IsHiragana(last) && !IsHiragana(next) && last is not ('お' or 'ご');
        }

        /// <summary>A character of a writing that sets its words apart. (All come before the Chinese ones in Unicode, but for those of Korean.)</summary>
        private static bool IsSetApart(char c) => c is < '\u2e80' or >= '\uac00' and <= '\ud7a3';

        private static bool IsHiragana(char c) => c is >= '\u3040' and <= '\u309f';

        private static bool IsKana(char c) => c is >= '\u3040' and <= '\u30ff';

        /// <summary>A tag of <paramref name="text"/> that the talker knows is still open.</summary>
        private static bool IsWithinSpan(string text)
            => text.Contains('<') && s_spans.Any(span => text.LastIndexOf($"<{span}>", StringComparison.Ordinal) > text.LastIndexOf($"</{span}>", StringComparison.Ordinal));

        /// <summary>Go on to the segment after the one that ended.</summary>
        public void NextSegment()
        {
            Before = _goesOn ? Before + _decode(_tokens) : "";
            _goesOn = false;
            _tokens.Clear();
            _soon = int.MaxValue;
            SegmentEnded = false;
            _changed = true;
            Update();
        }

        /// <summary>The tokens of what is still to be spoken of <paramref name="passage"/>, those handed out first.</summary>
        private List<int> TokensOf(Passage passage, out string speakable)
        {
            speakable = passage.Speakable ?? Words(passage.Text.ToString(), passage.Ended);
            if (passage.Ended) passage.Speakable = speakable;
            int from = Math.Min(passage.Spoken, speakable.Length);
            while (from < speakable.Length && (char.IsWhiteSpace(speakable[from]) || passage.IsCut && Closes(speakable, from, passage.Ended))) from++;
            // The characters a segment starts after are spoken for: its tokens' text is counted from here.
            if (_tokens.Count == 0) passage.Spoken = from;
            speakable = speakable[from..];
            List<int> ids = speakable.Length == 0 ? new List<int>() : _encode(speakable);
            if (ids.Count >= _tokens.Count && ids.Take(_tokens.Count).SequenceEqual(_tokens)) return ids;
            // The text came in pieces that are not the tokenizer's ("cl", "early"): what was handed out stands, and the rest
            // of the text follows it.
            int spoken = _decode(_tokens).Length;
            ids = new List<int>(_tokens);
            if (speakable.Length > spoken) ids.AddRange(_encode(speakable[spoken..]));
            return ids;
        }

        /// <summary>A mark closes what was said before it. A point may begin a word instead (".NET"), which the next character tells.</summary>
        private static bool Closes(string text, int at, bool isWhole)
            => Closing.Contains(text[at]) && (text[at] is not ('.' or '’') || (at + 1 < text.Length ? !char.IsAsciiLetterOrDigit(text[at + 1]) : isWhole));

        /// <summary>
        /// What the talker is given of <paramref name="text"/>: its speakable part with the numbers in words (<see cref="SpokenNumbers"/>). After digits it often
        /// talks on: "15减7等于8。" got 7 to 10 s of more speech in a quarter of its voices, "12 minus 5 plus 8 is 15." in one of sixteen; none of 560 did with the same numbers
        /// in words.
        /// </summary>
        private string Words(string text, bool final) => BpeTokenizer.NormalizeNfc(_numbers.Read(Speakable(text, final), final));

        /// <summary>The text ends with a number that waits for what follows it.</summary>
        private bool HoldsNumber(string text) => HoldsNumber(text, out _);

        /// <param name="isOwnWord">It is no part of the word before it, as in "GPT-4" and 第3.</param>
        private bool HoldsNumber(string text, out bool isOwnWord)
        {
            string before = _numbers.Read(Speakable(text, final: false), final: false, out bool holds);
            isOwnWord = before.Length == 0 || before[^1] is var last && last != '第' && (char.IsWhiteSpace(last) || !char.IsAscii(last) || ",.:;!?>".Contains(last));
            return holds;
        }

        private static bool HasSomethingToSay(string text) => text.Any(char.IsLetterOrDigit);

        private string Piece(int token)
        {
            if (_pieces.TryGetValue(token, out string piece)) return piece;
            return _pieces[token] = _decode(new List<int> { token });
        }

        // ================================================================ segments

        /// <summary>
        /// How many of <paramref name="ids"/> (the first <paramref name="stable"/> of them settled; all, where
        /// <paramref name="final"/>) are known to be the segment's, and whether it ends there, be it only because it is to end
        /// <paramref name="soon"/>. A segment whose end depends on tokens that are not here yet hands out none past the first place it could
        /// end at.
        /// </summary>
        /// <param name="soon">From this token on, counted from 1, it ends with its first clause (<see cref="SophonSegments.Soon"/>).</param>
        internal static (int Count, bool Ended, bool Soon) Segment(SophonSegments segments, IReadOnlyList<int> ids, int stable, bool final, Func<int, string> piece, int soon = int.MaxValue)
        {
            var clock = new Clock();
            int characters = 0;
            for (int j = 0; j < stable; j++)
            {
                string text = piece(ids[j]);
                characters += text.Length;
                double seconds = clock.Add(text), length = segments.InCharacters ? characters : seconds;
                bool last = j + 1 >= stable;
                if (j + 1 >= MostTokens && !(last && final)) return (j + 1, true, false);
                // (A token is settled once another follows it.)
                if (j + 1 >= soon && !final && seconds >= segments.Soon && j + 1 < ids.Count && EndsClause(ids, j, piece)) return (j + 1, true, true);
                if (length < segments.Seek) continue;
                if (last && final) break;
                if (EndsIn(text, segments.Ends)) return (j + 1, true, false);
                if (last) return (j + 1, false, false);
                if (EndsIn(text, segments.SpacedEnds) && piece(ids[j + 1]) is { Length: > 0 } next && char.IsWhiteSpace(next[0])) return (j + 1, true, false);
                if (length < segments.Force) continue;
                int reach = Math.Min(stable, j + ForceReach);
                for (int k = j; k < reach; k++)
                    if (EndsIn(piece(ids[k]), ClauseEnds)) return (k + 1, true, false);
                return (j + 1, reach == j + ForceReach || final, false);
            }
            return (stable, final, false);
        }

        /// <summary>A clause ends with token <paramref name="at"/>, and what follows is spoken as well behind a pause: nothing ends in the middle of a number, or of "Dr. Lee". (A
        /// 、 stands between the words of a Chinese list, but for a comma in Japanese.)</summary>
        private static bool EndsClause(IReadOnlyList<int> ids, int at, Func<int, string> piece)
        {
            string token = piece(ids[at]), next = piece(ids[at + 1]);
            bool isSure = EndsIn(token, SureEnds);
            if (!isSure && !EndsIn(token, LikelyEnds)) return false;
            string text = string.Concat(ids.Take(at + 1).Select(piece)).TrimEnd(' ');
            if (IsWithinSpan(text)) return false;
            if (isSure) return true;
            if (text[^1] == '、') return text.Any(IsKana);
            if (next.Length == 0 || !char.IsWhiteSpace(next[0])) return false;
            return text[^1] != '.' || EndsSentence(text, ids.Skip(at + 1).Select(id => piece(id).TrimStart()).FirstOrDefault(rest => rest.Length > 0));
        }

        /// <summary>The point that <paramref name="text"/> ends with, with a space behind it, ends a sentence. Not so in "e.g. this", "the U.S. today", "J. Smith" and "Prof. Lee": where
        /// what follows begins small, or is not known yet, and behind a word with a point in it, of one letter, or short and with a capital.</summary>
        private static bool EndsSentence(string text, string follows)
        {
            string word = WordBeforePoint(text);
            if (follows == null || char.IsLower(follows[0]) || word.Length == 0 || word.Contains('.')) return false;
            return word.Length > (char.IsUpper(word[0]) ? LongestAbbreviation : char.IsLower(word[0]) ? 1 : 0);
        }

        private static string WordBeforePoint(string text)
            => text[(text.AsSpan().TrimEnd('.').LastIndexOfAny(' ', '\n') + 1)..].TrimEnd('.').TrimStart('(', '"', '“', '\'', '‘');

        private static bool EndsIn(string piece, string marks)
        {
            string p = piece.TrimEnd(' ');
            return p.Length > 0 && marks.Contains(p[^1]);
        }

        /// <summary>How long a text takes to say, roughly: 0.22 s a CJK character, 0.4 s any other word.</summary>
        internal struct Clock
        {
            private int _characters, _words;
            private bool _inWord, _wordSounds;

            public double Add(string piece)
            {
                foreach (char c in piece)
                {
                    bool cjk = c is >= '぀' and <= '鿿' or >= '가' and <= '힯';
                    if (cjk || char.IsWhiteSpace(c))
                    {
                        if (cjk) _characters++;
                        if (_inWord && _wordSounds) _words++;
                        _inWord = _wordSounds = false;
                    }
                    else
                    {
                        _inWord = true;
                        _wordSounds |= char.IsLetterOrDigit(c);
                    }
                }
                return _characters * 0.22 + (_words + (_inWord && _wordSounds ? 1 : 0)) * 0.4;
            }
        }

        // ================================================================ speakable text

        private static readonly HashSet<string> s_sounds = new(StringComparer.Ordinal) { "[laughter]", "[breath]", "[sigh]", "[cough]", "[quick_breath]" };

        private static readonly HashSet<string> s_spans = new(StringComparer.Ordinal) { "laughter", "strong" };

        /// <summary>
        /// What is spoken of <paramref name="text"/>: the sound tags the talker knows stay (<c>[laughter]</c>,
        /// <c>&lt;strong&gt;</c>, ...), other short asides in brackets and the markdown marks go, and so do fenced code and table
        /// rows. Without <paramref name="final"/>, what later text could still change (an open bracket) is held back, so the
        /// result only ever grows.
        /// </summary>
        internal static string Speakable(string text, bool final)
        {
            ReadOnlySpan<char> rest = WithoutBlocks(text, final);
            var said = new StringBuilder(rest.Length);
            var open = new List<string>();
            while (rest.Length > 0)
            {
                int at = rest.IndexOfAny(s_marks);
                if (at != 0)
                {
                    Say(at < 0 ? rest : rest[..at], said, open);
                    if (at < 0) break;
                    rest = rest[at..];
                }
                if (rest[0] == '*')
                {
                    int marks = rest.IndexOfAnyExcept('*') is > 0 and var n ? n : rest.Length;
                    ReadOnlySpan<char> behind = rest[marks..];
                    if (marks == 1 && behind.Trim(' ').IsEmpty && !final) break;
                    // 12 * 4 and 12*4 are sums.
                    bool spaced = said.Length > 1 && said[^1] == ' ';
                    if (marks == 1 && said.Length > (spaced ? 1 : 0) && char.IsAsciiDigit(said[spaced ? ^2 : ^1]) && (spaced ? behind is [' ', >= '0' and <= '9', ..] : behind is [>= '0' and <= '9', ..]))
                        Say("×", said, open);
                    rest = behind;
                    continue;
                }
                char close = rest[0] switch { '[' => ']', '<' => '>', '(' => ')', '（' => '）', '【' => '】', _ => '\0' };
                int end = close == '\0' ? -1 : rest[..Math.Min(rest.Length, LongestTag + 1)].IndexOf(close);
                if (end < 0)
                {
                    if (close != '\0' && rest.Length <= LongestTag)
                    {
                        if (final) Say(WithoutOpenAside(rest.ToString()), said, open);
                        break;
                    }
                    // A mark, or a bracket too far from its end for a tag or an aside: the text after it is spoken.
                    rest = rest[1..];
                    continue;
                }
                if (IsAreaCode(rest[1..end]))
                {
                    // (415) 555-2671 is 415-555-2671.
                    ReadOnlySpan<char> number = rest[(end + 1)..].TrimStart(' ');
                    if (number.IsEmpty && !final) break;
                    if (!number.IsEmpty && char.IsAsciiDigit(number[0])) Say(string.Concat(rest[1..end], "-"), said, open);
                    rest = number.IsEmpty || !char.IsAsciiDigit(number[0]) ? rest[(end + 1)..] : number;
                    continue;
                }
                if (rest[0] is '[' or '<') Tag(rest[..(end + 1)].ToString(), said, open);
                rest = rest[(end + 1)..];
            }
            return Closed(said, open, final);
        }

        private static bool IsAreaCode(ReadOnlySpan<char> aside) => !aside.ContainsAnyExceptInRange('0', '9') && (aside.Length == 3 || aside.Length == 4 && aside[0] == '0');

        private static readonly System.Buffers.SearchValues<char> s_marks = System.Buffers.SearchValues.Create("[<(（【*#`");

        /// <summary>The end of a text without what follows a bracket its last line leaves open.</summary>
        private static string WithoutOpenAside(string rest)
        {
            int line = rest.Length > 1 ? rest.LastIndexOf('\n', rest.Length - 2) + 1 : 0;
            int at = rest.AsSpan(line).IndexOfAny("[<(（【");
            return at < 0 ? rest : rest[..(line + at)] + (rest[^1] == '\n' ? "\n" : "");
        }

        private static string Closed(StringBuilder said, List<string> open, bool final)
        {
            for (int i = open.Count - 1; final && i >= 0; i--) said.Append("</").Append(open[i]).Append('>');
            return said.ToString();
        }

        private static void Tag(string tag, StringBuilder said, List<string> open)
        {
            if (s_sounds.Contains(tag))
            {
                said.Append(tag);
                return;
            }
            bool closes = tag.StartsWith("</", StringComparison.Ordinal);
            if (tag[0] != '<') return;
            string name = tag[(closes ? 2 : 1)..^1];
            if (!s_spans.Contains(name) || closes != open.Contains(name)) return;
            if (closes) open.Remove(name);
            else open.Add(name);
            said.Append(tag);
        }

        private static void Say(ReadOnlySpan<char> spoken, StringBuilder said, List<string> open)
        {
            string text = spoken.ToString().Replace("→", ", so ").Replace("⇒", ", so ").Replace("≥", " at least ").Replace("≤", " at most ");
            // An emphasis lasts to the end of its clause at most.
            int mark = open.Contains("strong") ? text.AsSpan().IndexOfAny("，。！？、,.!?;；:：") : -1;
            if (mark >= 0)
            {
                said.Append(text, 0, mark).Append("</strong>");
                open.Remove("strong");
                text = text[mark..];
            }
            said.Append(text);
        }

        /// <summary>The lines outside fenced code that are not table rows. A last line that may still turn out to open such a block
        /// waits for the rest of it.</summary>
        private static string WithoutBlocks(string text, bool final)
        {
            var kept = new StringBuilder(text.Length);
            int fence = 0;
            for (int at = 0; at < text.Length;)
            {
                int end = text.IndexOf('\n', at);
                bool whole = end >= 0;
                ReadOnlySpan<char> line = text.AsSpan(at, (whole ? end + 1 : text.Length) - at), head = Content(line, inBlock: fence > 0);
                at += line.Length;
                int ticks = head.IndexOfAnyExcept('`');
                if (ticks < 0) ticks = head.Length;
                ReadOnlySpan<char> after = head[ticks..];
                if (fence > 0)
                {
                    if (ticks >= fence && after.IsWhiteSpace()) fence = 0;
                    continue;
                }
                // (Between backticks on one line it is a piece of code in the text, whose words are spoken.)
                bool opens = ticks >= 3 && !after.Contains('`');
                if (!whole && !final && (opens || ticks < 3 && after.IsEmpty || MayBecomeMark(head))) break;
                if (opens) fence = ticks;
                else if (!line.TrimStart().StartsWith("|")) kept.Append(line);
            }
            return kept.ToString();
        }

        /// <summary>A line without its indent and the quote and list marks before its text, behind which a block may open; one
        /// closes behind quote marks alone.</summary>
        private static ReadOnlySpan<char> Content(ReadOnlySpan<char> line, bool inBlock)
        {
            while (true)
            {
                line = line.TrimStart();
                int mark = MarkLength(line);
                if (mark == 0 || mark == line.Length || !char.IsWhiteSpace(line[mark]) || inBlock && line[0] != '>') return line;
                line = line[mark..];
            }
        }

        /// <summary>The length of the quote or list mark a line begins with (<c>&gt;</c>, <c>-</c>, <c>*</c>, <c>+</c>, <c>1.</c>,
        /// <c>1)</c>), or 0.</summary>
        private static int MarkLength(ReadOnlySpan<char> line)
        {
            if (line.IsEmpty) return 0;
            if (line[0] is '>' or '-' or '*' or '+') return 1;
            int digits = line.IndexOfAnyExceptInRange('0', '9');
            return digits is > 0 and < 10 && line[digits] is '.' or ')' ? digits + 1 : 0;
        }

        /// <summary>The line so far is such a mark, or digits that may become one.</summary>
        private static bool MayBecomeMark(ReadOnlySpan<char> line)
            => MarkLength(line) == line.Length || line.Length < 10 && !line.ContainsAnyExceptInRange('0', '9');
    }
}
