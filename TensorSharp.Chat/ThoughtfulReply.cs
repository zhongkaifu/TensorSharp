// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// A spoken reply that its model thinks about while it speaks (Sophon-Realtime v2, SpokenThoughtPolicy): when which clause is written, from how
// much of the thought, and what is said while the thought goes on. The order and most numbers are those of the project's own server, which buys
// more time in words, though: it says a few whenever its reply is at its end before the thought is, and often says a sentence or its conclusion
// again after them. It also waits less for what a reply concludes.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models.Audio;

namespace TensorSharp.Server
{
    /// <summary>A thought as far as it has come.</summary>
    /// <param name="Text">Its text, without the white space around it.</param>
    /// <param name="Tokens">What the thinking request wrote of that, token by token: a request that reads the same tokens starts from what
    /// the one before it computed.</param>
    /// <param name="Rest">The text after those tokens: the last one has white space in it too, or there are none.</param>
    /// <param name="IsWhole">Nothing more comes.</param>
    internal sealed record SpokenThought(string Text, IReadOnlyList<int> Tokens, string Rest, bool IsWhole)
    {
        public static readonly SpokenThought None = new("", Array.Empty<int>(), "", false);
    }

    /// <summary>A thought in the making. The request that thinks adds to it; the reply looks at it whenever it writes a clause.</summary>
    internal sealed class SpokenThinking
    {
        private readonly object _gate = new();
        private readonly List<int> _tokens = new();
        private readonly List<(int Tokens, int Characters)> _cuts = new() { (0, 0) };
        private readonly StringBuilder _text = new();
        private volatile bool _begun, _whole;
        private volatile int _count;

        public bool IsWhole => _whole;

        /// <summary>It is known whether there is anything to think about.</summary>
        public bool IsDecided => _begun || _whole;

        /// <summary>There is not: it was over before it began.</summary>
        public bool IsNeedless => _whole && !_begun;

        /// <summary>There is something to think about.</summary>
        public void Begin() => _begun = true;

        /// <summary>How many tokens there are.</summary>
        public int Count => _count;

        public SpokenThought Now
        {
            get
            {
                lock (_gate)
                {
                    string text = _text.ToString();
                    int end = text.AsSpan().TrimEnd().Length, begin = Math.Min(end, text.Length - text.AsSpan().TrimStart().Length);
                    // From the token the text begins with to the last one that ends within it.
                    int first = _cuts.FindIndex(cut => cut.Characters == begin), last = _cuts.FindLastIndex(cut => cut.Characters <= end);
                    if (first < 0 || last <= first) return new SpokenThought(text[begin..end], Array.Empty<int>(), text[begin..end], _whole);
                    (int from, int to) = (_cuts[first].Tokens, _cuts[last].Tokens);
                    return new SpokenThought(text[begin..end], _tokens.GetRange(from, to - from), text[_cuts[last].Characters..end], _whole);
                }
            }
        }

        /// <summary>The next token, and the text it completes: "" where it ends inside a character.</summary>
        public void Add(int token, string text)
        {
            lock (_gate)
            {
                if (_whole) return;
                _begun = true;
                _tokens.Add(token);
                _count++;
                if (text.Length == 0) return;
                _text.Append(text);
                _cuts.Add((_tokens.Count, _text.Length));
            }
        }

        /// <summary>It is over, or, with <paramref name="words"/>, goes on with them to its end.</summary>
        public void End(string words = null)
        {
            lock (_gate)
            {
                if (_whole) return;
                if (!string.IsNullOrEmpty(words))
                {
                    // No request wrote those: they have no tokens, and the whole is read from its text.
                    string thought = _text.ToString().Trim() + words;
                    _text.Clear().Append(thought);
                    _tokens.Clear();
                    _cuts.RemoveRange(1, _cuts.Count - 1);
                }
                _whole = true;
            }
        }
    }

    /// <summary>What a request wrote of a reply: some words, how many tokens they are, and whether the model ended the reply after them.</summary>
    /// <param name="Calls">It ended there because it would call a function, which such a request cannot.</param>
    internal readonly record struct WrittenWords(string Text, int Tokens, bool Ended, bool Calls = false);

    /// <summary>The requests a thoughtful reply is made of.</summary>
    internal interface IThoughtfulWriter
    {
        /// <summary>Begin to think about the user's turn, unless the model finds nothing there to think about (<see cref="SpokenThinking.IsNeedless"/>).</summary>
        SpokenThinking Think();

        /// <summary>Write how the reply goes on after <paramref name="said"/>, knowing <paramref name="thought"/>, as it comes: to its end, or for as
        /// long as someone reads it. The last words say that the model ended it; without that, <paramref name="mostTokens"/> did.</summary>
        /// <param name="mustGoOn">The reply is not over yet: the model may not end it right away.</param>
        IAsyncEnumerable<WrittenWords> WriteAsync(SpokenThought thought, string said, bool mustGoOn, int mostTokens, CancellationToken cancellationToken);
    }

    /// <summary>What speaks the reply, as far as its writer needs to know.</summary>
    internal interface IReplyVoice
    {
        /// <summary>So much of its speech has been made and is not heard yet, or all that can be made of the words so far.</summary>
        bool IsAhead(double seconds);

        /// <summary>For how long the listener would go on hearing speech if what has been said were spoken to its end and nothing more came: exactly
        /// where all of it has been made, else about.</summary>
        double SecondsToHear { get; }

        /// <summary>For how long the listener has heard nothing, and has nothing to hear.</summary>
        double SilentSeconds { get; }

        /// <summary>Nothing follows for a while: what has been said is spoken to its end.</summary>
        void EndPassage();
    }

    /// <summary>Time, as a reply's writer sees it.</summary>
    internal class ReplyClock
    {
        private readonly long _began = Stopwatch.GetTimestamp();

        public virtual double Seconds => Stopwatch.GetElapsedTime(_began).TotalSeconds;

        public virtual Task DelayAsync(double seconds, CancellationToken cancellationToken) => Task.Delay(TimeSpan.FromSeconds(seconds), cancellationToken);
    }

    /// <summary>A reply's speech as its listener hears it: played as it comes, or, where it was begun before the user's turn was known to be
    /// over, from then on.</summary>
    internal sealed class ReplyVoice : IReplyVoice
    {
        private readonly object _gate = new();
        private readonly Func<bool> _isWaiting;
        private readonly Action _endPassage;
        private readonly Func<string, double> _secondsOf;
        private readonly ReplyClock _clock;
        private bool _held, _open;
        private double _made, _toMake, _heardAt;

        /// <param name="isWaiting">What speaks has made all it can of the words so far.</param>
        /// <param name="endPassage">Has it speak those to their end.</param>
        /// <param name="secondsOf">About how long words take to say.</param>
        /// <param name="released">Ends when the listener is given the speech.</param>
        public ReplyVoice(Func<bool> isWaiting, Action endPassage, Func<string, double> secondsOf, Task released, ReplyClock clock)
        {
            _isWaiting = isWaiting ?? throw new ArgumentNullException(nameof(isWaiting));
            _endPassage = endPassage ?? throw new ArgumentNullException(nameof(endPassage));
            _secondsOf = secondsOf ?? throw new ArgumentNullException(nameof(secondsOf));
            _clock = clock ?? throw new ArgumentNullException(nameof(clock));
            _held = released is { IsCompleted: false };
            if (_held) _ = released.ContinueWith(_ => Release(), CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
        }

        /// <summary>It has been given these words.</summary>
        public void Say(string words)
        {
            lock (_gate)
            {
                _toMake = Math.Max(0, _toMake) + _secondsOf(words);
                _open = true;
            }
        }

        /// <summary>So much more speech has been made.</summary>
        public void Add(double seconds)
        {
            lock (_gate)
            {
                _made += seconds;
                _toMake -= seconds;
                if (!_held) Play(seconds);
            }
        }

        private void Release()
        {
            lock (_gate)
            {
                _held = false;
                if (_made > 0) Play(_made);
            }
        }

        private void Play(double seconds) => _heardAt = Math.Max(_heardAt, _clock.Seconds) + seconds;

        public bool IsAhead(double seconds)
        {
            bool waits = _isWaiting();
            lock (_gate) return _made > 0 && (waits || Ready >= seconds);
        }

        private double Ready => _held ? _made : Math.Max(0, _heardAt - _clock.Seconds);

        public double SecondsToHear
        {
            get
            {
                bool waits = _isWaiting();
                lock (_gate)
                {
                    // What waits for more words has made little of a passage that is not over.
                    if (waits && !_open) _toMake = 0;
                    return Ready + Math.Max(0, _toMake);
                }
            }
        }

        public double SilentSeconds
        {
            get
            {
                if (SecondsToHear > 0) return 0;
                lock (_gate) return Math.Max(0, _clock.Seconds - _heardAt);
            }
        }

        public void EndPassage()
        {
            _endPassage();
            lock (_gate) _open = false;
        }
    }

    /// <summary>
    /// Writes a spoken reply clause by clause while its model thinks. The first clause is written before there is a thought, and is said while it is
    /// written: the listener waits for it. While the thought goes on, the next one is written only when the listener is about to run out of
    /// speech, so that it knows as much of the thought as it can. What states what only the whole thought can tell is not said: the
    /// reply waits, first in silence for as long as speech is left, then with a few words that buy time, then in silence again. Once the
    /// thought is whole the rest is written in one go; so it is where the model has found nothing to think about.
    /// </summary>
    internal sealed partial class ThoughtfulReply
    {
        private const double Poll = 0.02;

        /// <summary>A thought that has come this far (in tokens) will take long: its listener is told that the reply thinks.</summary>
        private const int LongThought = 128;

        /// <summary>However slow the device is, no clause is written earlier than this before it is needed: from too little of the thought.</summary>
        private const double MostLead = 3;

        /// <summary>Whether there is anything to think about is waited for, for at most as long, before the reply says that it thinks.</summary>
        private const double MostUndecided = 2;

        /// <summary>The thinking waits until so much speech is ready, for at most as long: both want the device then, and its prompt takes a while in
        /// which no speech is made.</summary>
        private const double Ahead = 0.3;

        /// <summary>A reply that is long enough still says so many characters to the end of its sentence.</summary>
        private const int RestOfSentence = 400;

        private readonly SpokenThoughtPolicy _policy;
        private readonly IThoughtfulWriter _writer;
        private readonly IReplyVoice _voice;
        private readonly ReplyClock _clock;
        private readonly Task _released;
        private readonly Func<string, string> _languageOf;
        private readonly Func<CancellationToken, Task<string>> _likely;
        private readonly int _mostTokens;
        private readonly bool _isSpeaking, _wantsTime, _mayCall;
        private SpokenThinking _thinking;
        private double _writing;
        private bool _passageIsOpen, _hasAsked, _wouldCall, _answeredAgain, _isApart;
        private string _asked, _written;
        private int _passageFrom, _openings, _stills;
        private IReadOnlyList<string> _stillThinking = [];

        /// <param name="said">What the reply has said already and goes on from.</param>
        /// <param name="released">Ends once the user's turn is known to be over: only then does anyone hear the reply.</param>
        /// <param name="languageOf">The language (a code) that a text shows it is in, or null.</param>
        /// <param name="likelyLanguage">Finds out the language of a reply that does not show it yet: asked for once, if at all.</param>
        /// <param name="isSpeaking">The voice is saying the last of <paramref name="said"/>: that the reply thinks.</param>
        /// <param name="wantsTime">The model has asked for time to think before it answers: the reply begins with saying so, in the language of the user's
        /// turn. What it would write before there is any thought is a guess.</param>
        /// <param name="mayCall">Where it would call a function after its thought, it stops (<see cref="WantsToCall"/>): someone else goes on.</param>
        public ThoughtfulReply(SpokenThoughtPolicy policy, IThoughtfulWriter writer, IReplyVoice voice, string said, Task released,
            Func<string, string> languageOf, Func<CancellationToken, Task<string>> likelyLanguage, int mostTokens, ReplyClock clock = null, bool isSpeaking = false,
            bool wantsTime = false, bool mayCall = false)
        {
            _policy = policy ?? throw new ArgumentNullException(nameof(policy));
            _writer = writer ?? throw new ArgumentNullException(nameof(writer));
            _voice = voice ?? throw new ArgumentNullException(nameof(voice));
            _released = released ?? Task.CompletedTask;
            _languageOf = languageOf ?? (_ => null);
            _likely = likelyLanguage ?? (_ => Task.FromResult<string>(null));
            _mostTokens = mostTokens;
            _isSpeaking = isSpeaking;
            _wantsTime = wantsTime;
            _mayCall = mayCall;
            _clock = clock ?? new ReplyClock();
            Said = _written = said ?? "";
            _passageFrom = Said.Length;
            // (Whoever said that may not have ended it: then its last word waits for the next one, and who waits for its end waits for good.)
            _passageIsOpen = isSpeaking;
        }

        /// <summary>All that the reply has said, <c>said</c> first.</summary>
        public string Said { get; private set; }

        /// <summary>What its model has written of that.</summary>
        public string Written => _written;

        /// <summary>The tokens written of it, what was not said among them.</summary>
        public int Tokens { get; private set; }

        /// <summary>It stopped before its end: at the most tokens, clauses or characters.</summary>
        public bool WasCut { get; private set; }

        public int Clauses { get; private set; }

        /// <summary>Words that bought time, clauses that were not said, and for how long the reply waited for its thought in silence that the
        /// listener may have heard.</summary>
        public int Fillers { get; private set; }

        public int Unsaid { get; private set; }

        public double HeldSeconds { get; private set; }

        public int ThoughtTokens => _thinking?.Count ?? 0;

        /// <summary>The thought, once it was begun.</summary>
        public SpokenThought Thought => _thinking?.Now ?? SpokenThought.None;

        /// <summary>When the thought was whole, on the reply's clock, or null.</summary>
        public double? WholeAt { get; private set; }

        /// <summary>It has been thought about, and would call a function now.</summary>
        public bool WantsToCall { get; private set; }

        /// <summary>It has said nothing since the thought was whole, and no more before that than that it thinks: if there is nothing else to come,
        /// <see cref="GoOnAsync"/> is what it says.</summary>
        public bool OwesAnswer { get; private set; }

        /// <summary>The next clause is asked for when so much speech is left: it takes about as long as the ones before it did.</summary>
        private double Lead => Math.Max(_policy.LeadSeconds, Math.Min(MostLead, 1.25 * _writing + 0.2));

        /// <summary>The reply's words, as they are to be spoken. What a consumer gets it has given to the voice when it asks for more.</summary>
        public async IAsyncEnumerable<string> WriteAsync([EnumeratorCancellation] CancellationToken cancellationToken)
        {
            int ends = 0, silences = 0;
            bool held = false, spoken = _isSpeaking, concluded = false, buysTime = false, boughtTime = _isSpeaking;
            // Where the model has asked for time to think, or has just said that it does, silence is no answer.
            bool MayEnd() => concluded || !(boughtTime || _wantsTime || _isSpeaking);
            // (There is speech to listen to already: what follows is written from as much of the thought as there is when that ends.)
            if (_isSpeaking) Think();
            else if (_wantsTime && await LanguageOfAsync("", cancellationToken).ConfigureAwait(false) is { } language)
            {
                await foreach (string words in WantTimeAsync(language, cancellationToken).ConfigureAwait(false)) yield return words;
                spoken = boughtTime = true;
                // (Heard at once: a talker that knows of nothing more to say waits for nothing.)
                EndPassage();
                await UntilAsync(() => _voice.IsAhead(Ahead), Ahead, cancellationToken).ConfigureAwait(false);
                Think();
            }
            for (int i = 0; i < _policy.MostClauses && !WasCut; i++)
            {
                if (spoken) await UntilNeededAsync(cancellationToken).ConfigureAwait(false);
                SpokenThought thought = _thinking?.Now ?? SpokenThought.None;
                if (thought.IsWhole)
                {
                    WholeAt ??= _clock.Seconds;
                    // A reply that says nothing, or stops after it has said that it is thinking (of its own accord, or while it waited), is none.
                    bool mustGoOn = boughtTime || _isApart || Said.Trim().Length == 0;
                    int before = Said.Length;
                    await foreach (string words in WriteOnAsync(thought, mustGoOn: false, cancellationToken).ConfigureAwait(false)) yield return words;
                    OwesAnswer = mustGoOn && Said.Length == before && !WasCut && !_answeredAgain;
                    WantsToCall = _mayCall && _wouldCall;
                    if (OwesAnswer && !WantsToCall)
                        await foreach (string words in GoOnAsync(cancellationToken).ConfigureAwait(false)) yield return words;
                    yield break;
                }

                string clause;
                int said = 0;       // so much of the clause already is
                bool ended = false, isFiller = false, again = false;
                if (buysTime)
                {
                    buysTime = false;
                    clause = await BuyTimeAsync(thought, Said, cancellationToken).ConfigureAwait(false);
                    if (clause == null)
                    {
                        await HoldAsync(_policy.EndSeconds, cancellationToken).ConfigureAwait(false);
                        continue;
                    }
                    isFiller = true;
                }
                else if (spoken)
                {
                    (clause, ended) = await ClauseAsync(thought, _written, _policy.ClauseEnd, _policy.ClauseTokens, cancellationToken).ConfigureAwait(false);
                    // One that says a whole clause again knows nothing new before its thought does: a listener would hear it again and again. Nor does one that says of its own
                    // accord that it is still thinking.
                    if (again = !concluded && (_policy.ClauseEnd(clause + " ") > 0 && WasSaid(clause) || _stillThinking.Any(words => Plain(words) == Plain(clause))))
                    {
                        Unsaid++;
                        clause = "";
                    }
                }
                else
                {
                    var first = new ClauseAsItComes(_policy.ClauseEnd, _policy.ClauseTokens, maySayAll: held);
                    await foreach (string words in SayAsItComesAsync(first, thought, cancellationToken).ConfigureAwait(false)) yield return words;
                    (clause, said, ended) = (first.Text, first.Said, first.Ended);
                }
                bool concludes = _policy.Conclusion(clause) >= 0;
                if (concludes) Think();
                if (said > 0)
                {
                    clause = clause[said..];
                    Clauses++;
                    spoken = true;
                    boughtTime = false;
                }
                else if (string.IsNullOrWhiteSpace(clause))
                {
                    Think();
                    if (!spoken && silences++ < 3)
                    {
                        // Nothing to say to begin with is no answer: once the turn is known to be over, the thought says more.
                        int known = _thinking.Count;
                        await UntilAsync(() => _released.IsCompleted, double.PositiveInfinity, cancellationToken).ConfigureAwait(false);
                        await UntilAsync(() => _thinking.IsWhole || _thinking.Count > known, 1.5, cancellationToken).ConfigureAwait(false);
                        continue;
                    }
                    if (!_thinking.IsWhole)
                    {
                        if (again || !MayEnd()) await foreach (string words in OweAsync(cancellationToken).ConfigureAwait(false)) yield return words;
                        else if (ends >= 2) yield break;
                        else await HoldAsync(_policy.EndSeconds, cancellationToken).ConfigureAwait(false);
                        ends = 2;
                    }
                    continue;
                }

                if (!held && concludes)
                {
                    // It is about to conclude what it has not thought through.
                    await QuietlyAsync(cancellationToken).ConfigureAwait(false);
                    if (!_thinking.IsNeedless) Unsaid++;
                    if (_thinking.IsWhole) continue;
                    // (Time is not bought twice in a row.)
                    string shows = Said + clause;
                    clause = boughtTime ? null : await BuyTimeAsync(_thinking.Now, shows, cancellationToken).ConfigureAwait(false);
                    bool isSayable = clause != null && _policy.Conclusion(clause) < 0;
                    if (clause != null && !isSayable) Unsaid++;
                    if (!isSayable && !spoken)
                    {
                        // Nobody waits in silence for a reply to begin. (The answer to a sum is all there is to say, and "Let me add 20 to 16.50" holds it as well.)
                        string notice = _policy.CallNotice(await LanguageOfAsync(shows, cancellationToken).ConfigureAwait(false) ?? "en");
                        Fillers++;
                        Clauses++;
                        spoken = boughtTime = true;
                        yield return Say(notice);
                        // (Heard at once: a talker that knows of nothing more to say waits for nothing.)
                        EndPassage();
                        continue;
                    }
                    if (clause == null)
                    {
                        held = true;
                        await foreach (string words in OweAsync(cancellationToken).ConfigureAwait(false)) yield return words;
                        continue;
                    }
                    if (!isSayable) continue;
                    (ended, concludes, isFiller, said) = (false, false, true, 0);
                }

                concluded |= concludes;
                if (clause.Length > 0)
                {
                    if (said == 0) Clauses++;
                    spoken = true;
                    boughtTime = isFiller && _policy.Promises(clause);
                    yield return Say(clause);
                }
                EndPassageAfterSentence();
                if (_thinking == null)
                {
                    await UntilAsync(() => _voice.IsAhead(Ahead), Ahead, cancellationToken).ConfigureAwait(false);
                    Think();
                }

                if (Said.Length > _policy.MostCharacters) break;
                if (!ended) continue;
                if (ends >= 2 && !_thinking.IsWhole && MayEnd()) yield break;
                // It has said all it knows, and the thought goes on.
                await QuietlyAsync(cancellationToken).ConfigureAwait(false);
                if (_thinking.IsNeedless) yield break;
                if (_thinking.IsWhole)
                {
                    ends = 2;
                    continue;
                }
                // Most replies are over then: they wait for the thought to agree. Only one that has not concluded, and whose thought is a long one,
                // says that it goes on.
                bool waits = ++ends > 1 || concluded || boughtTime;
                await HoldAsync(_policy.EndSeconds, cancellationToken, orElse: waits ? null : () => _thinking.Count >= LongThought).ConfigureAwait(false);
                buysTime = !waits && !_thinking.IsWhole;
            }
            WasCut = true;
        }

        /// <summary>What a reply says that owes an answer (<see cref="OwesAnswer"/>): the model may not end it right away, and where it only says again what it has said it is
        /// made to conclude.</summary>
        public async IAsyncEnumerable<string> GoOnAsync([EnumeratorCancellation] CancellationToken cancellationToken)
        {
            OwesAnswer = false;
            int before = Said.Length;
            await foreach (string words in WriteOnAsync(_thinking.Now, mustGoOn: true, cancellationToken).ConfigureAwait(false)) yield return words;
            if (Said.Length > before || WasCut || _answeredAgain) yield break;
            string language = await LanguageOfAsync(Said, cancellationToken).ConfigureAwait(false);
            if ((language == null ? null : _policy.ConcludesIn?.Invoke(language)) is not { } conclusion && (conclusion = _policy.Concludes) == null) yield break;
            _isApart = true;
            yield return Say(conclusion);
            await foreach (string words in WriteOnAsync(_thinking.Now, mustGoOn: true, cancellationToken).ConfigureAwait(false)) yield return words;
        }

        private void Think() => _thinking ??= _writer.Think();

        private async Task<string> LanguageOfAsync(string text, CancellationToken cancellationToken)
        {
            if (_languageOf(text) is { } shown) return shown;
            if (!_hasAsked) (_asked, _hasAsked) = (await _likely(cancellationToken).ConfigureAwait(false), true);
            return _asked;
        }

        /// <summary>The reply says these words. What a listener was told while it waited, its model does not hear of: having read "I need a little longer" it ends there, or says
        /// so again.</summary>
        /// <returns>The words, apart from those before them.</returns>
        private string Say(string words, bool isTold = false)
        {
            if (!isTold) _written += words;
            // (Chinese has no space there.)
            if (_isApart && words.Length > 0 && Said.Length > 0 && char.IsAscii(words[0]) && char.IsAscii(Said[^1]) && !char.IsWhiteSpace(words[0]) && !char.IsWhiteSpace(Said[^1]))
                words = " " + words;
            _isApart = isTold;
            Said += words;
            _passageIsOpen = true;
            return words;
        }

        private void EndPassage()
        {
            if (!_passageIsOpen) return;
            _passageIsOpen = false;
            _passageFrom = Said.Length;
            _voice.EndPassage();
        }

        private void EndPassageAfterSentence()
        {
            if (_passageIsOpen && _policy.EndsPassage(Said[_passageFrom..])) EndPassage();
        }

        /// <summary>A clause that is said while it is written, to where <paramref name="end"/> says that the text ends.</summary>
        /// <param name="maySayAll">What states what only the whole thought can tell as well. Else it ends before that.</param>
        private sealed class ClauseAsItComes(Func<string, int> end, int mostTokens, bool maySayAll)
        {
            public string Text = "";
            public int Said;
            public bool Ended;

            public Func<string, int> End => end;
            public int MostTokens => mostTokens;
            public bool MaySayAll => maySayAll;
        }

        private async IAsyncEnumerable<string> SayAsItComesAsync(ClauseAsItComes clause, SpokenThought thought, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            double began = _clock.Seconds;
            await foreach (WrittenWords written in _writer.WriteAsync(thought, _written, mustGoOn: false, Most(clause.MostTokens), cancellationToken).ConfigureAwait(false))
            {
                bool whole = Add(written, clause.End, ref clause.Text, ref clause.Ended);
                if (!clause.MaySayAll && _policy.Conclusion(clause.Text) >= 0) break;
                int sayable = whole || clause.Ended ? clause.Text.Length : _policy.Sayable(clause.Text);
                if (sayable > clause.Said && !string.IsNullOrWhiteSpace(clause.Text))
                {
                    string words = clause.Text[clause.Said..sayable];
                    clause.Said = sayable;
                    yield return Say(words);
                }
                if (whole) break;
            }
            Wrote(began);
        }

        /// <summary>What a reply begins with whose model wants time to think: the first of the policy's openings, at once, and what the model makes of it; or, in a
        /// language that it has none in, what is said before a function is called.</summary>
        private async IAsyncEnumerable<string> WantTimeAsync(string language, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            Fillers++;
            Clauses++;
            IReadOnlyList<string> openings = _policy.Fillers(language);
            string opening = openings == null ? _policy.CallNotice(language) : openings[_openings++].TrimStart();
            yield return Say(opening);
            if (openings == null) yield break;
            var rest = new ClauseAsItComes(_policy.FillerEnd, _policy.FillerTokens, maySayAll: false);
            await foreach (string words in SayAsItComesAsync(rest, SpokenThought.None, cancellationToken).ConfigureAwait(false)) yield return words;
        }

        /// <summary>A clause: to where <paramref name="end"/> says that the text ends, and whether the model ended the reply there.</summary>
        private async Task<(string Text, bool Ended)> ClauseAsync(SpokenThought thought, string said, Func<string, int> end, int mostTokens, CancellationToken cancellationToken)
        {
            string clause = "";
            bool ended = false;
            double began = _clock.Seconds;
            await foreach (WrittenWords written in _writer.WriteAsync(thought, said, mustGoOn: false, Most(mostTokens), cancellationToken).ConfigureAwait(false))
                if (Add(written, end, ref clause, ref ended)) break;
            Wrote(began);
            return (clause, ended);
        }

        private int Most(int tokens) => Math.Min(tokens, _mostTokens - Tokens);

        /// <summary>More of a clause. True: that is all of it.</summary>
        private bool Add(WrittenWords written, Func<string, int> end, ref string clause, ref bool ended)
        {
            Tokens += written.Tokens;
            clause += written.Text;
            ended = written.Ended;
            if (written.Text.Length == 0 || end(clause) is not (> 0 and int at)) return false;
            clause = clause[..at];
            return true;
        }

        /// <summary>A clause has been written: how long that takes.</summary>
        private void Wrote(double began)
        {
            double seconds = _clock.Seconds - began;
            _writing = Math.Max(seconds, 0.7 * _writing + 0.3 * seconds);
            WasCut = Tokens >= _mostTokens;
        }

        /// <summary>A few words that say that the reply is still thinking: one of the policy's openings, each used once, and what the model makes of it. Null:
        /// there is none left that does not say again what has been said.</summary>
        /// <param name="shows">What shows the language they are to be in.</param>
        private async Task<string> BuyTimeAsync(SpokenThought thought, string shows, CancellationToken cancellationToken)
        {
            IReadOnlyList<string> openings = _policy.Fillers(await LanguageOfAsync(shows, cancellationToken).ConfigureAwait(false)) ?? _policy.Fillers("en");
            while (_openings < openings.Count)
            {
                string opening = openings[_openings++];
                string words = (await ClauseAsync(thought, _written + opening, _policy.FillerEnd, _policy.FillerTokens, cancellationToken).ConfigureAwait(false)).Text;
                if (!string.IsNullOrWhiteSpace(words) && !WasSaid(words))
                {
                    Fillers++;
                    return opening + words;
                }
                Unsaid++;
            }
            return null;
        }

        /// <summary>A text's words alone, each after a space.</summary>
        private static string Plain(string text)
        {
            var plain = new StringBuilder(" ");
            foreach (char c in text)
                if (char.IsLetterOrDigit(c)) plain.Append(char.ToLowerInvariant(c));
                else if (char.IsWhiteSpace(c) && plain[^1] != ' ') plain.Append(' ');
            return plain.ToString().TrimEnd();
        }

        /// <summary>
        /// The words that a reply goes on with, without the sentences it has said already: one that gave its answer before it was thought about often has
        /// nothing else to say, and a listener would hear it twice. Words that may become such a sentence wait.
        /// </summary>
        /// <param name="languageOf">Of a reply that has said what it concludes: the language (a code) that a text shows it is in. In another one than the reply's
        /// those words are its thought's, which tells the same.</param>
        internal sealed partial class NotAgain(string said, Func<string, string> languageOf = null)
        {
            private const int LettersThatTell = 8;

            private readonly List<string> _sentences = SentenceEnd().Split(said ?? "").Select(Plain).Where(sentence => sentence.Length > 0).ToList();
            private readonly string _language = languageOf?.Invoke(said ?? "");
            private string _waiting = "";
            private bool _isNew;

            /// <summary>Nothing new comes any more.</summary>
            public bool IsOver { get; private set; }

            /// <summary>It has left out a sentence, and nothing new has come.</summary>
            public bool HasOnlyRepeated { get; private set; }

            /// <summary>What is new now that these words have come as well.</summary>
            public string Add(string words)
            {
                if (_isNew) return words;
                if (IsOver) return "";
                string before = _waiting;
                if (IsHowOneBegins(Plain(_waiting += words))) return "";
                if (!GoesOn(before, words) && _sentences.Contains(Plain(before)))
                {
                    // (What stood between it and the next one stays.)
                    _waiting = before[before.TrimEnd().Length..];
                    HasOnlyRepeated = true;
                    return Add(words);
                }
                if (_language != null && _waiting.Count(char.IsLetter) < LettersThatTell) return "";
                _isNew = !(IsOver = IsInAnotherLanguage());
                HasOnlyRepeated &= !_isNew;
                return _isNew ? _waiting : "";
            }

            /// <summary>What is new of the words that wait, once none comes any more.</summary>
            public string End()
            {
                if (_isNew || IsOver || string.IsNullOrWhiteSpace(_waiting)) return "";
                bool repeats = _sentences.Contains(Plain(_waiting));
                HasOnlyRepeated |= repeats;
                if (repeats || (IsOver = IsInAnotherLanguage())) return "";
                HasOnlyRepeated = false;
                return _waiting;
            }

            /// <summary>These words are still of the sentence before them: "It is 391", "It is 39.5" and "It is 39 days" are not "It is 39" said again.</summary>
            private static bool GoesOn(string before, string words)
            {
                int last = before.Length - 1;
                while (last >= 0 && !char.IsLetterOrDigit(before[last])) last--;
                return last >= 0 && OneSentence().IsMatch(before[last..] + words);
            }

            private bool IsInAnotherLanguage() => _language != null && languageOf(_waiting) is { } other && other != _language;

            private bool IsHowOneBegins(string words) => words.Length == 0 || _sentences.Exists(sentence => sentence.StartsWith(words, StringComparison.Ordinal));

            [GeneratedRegex(@"(?<=[.!?])(?=\s)|(?<=[。！？])|\n")]
            private static partial Regex SentenceEnd();

            [GeneratedRegex(@"^(?:.[ \t]*[\p{L}\p{N}]|\d[.,:/]\d)")]
            private static partial Regex OneSentence();
        }

        /// <summary>The reply has said these words before, whatever stood around them.</summary>
        private bool WasSaid(string words)
        {
            string these = Plain(words);
            if (these.Length < 2) return false;
            // (Chinese has no space where a word begins.)
            return Plain(Said).Contains(char.IsAscii(these[1]) ? these : these[1..], StringComparison.Ordinal);
        }

        /// <summary>The whole rest of the reply.</summary>
        private async IAsyncEnumerable<string> WriteOnAsync(SpokenThought thought, bool mustGoOn, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            bool ended = false, concluded = _policy.Conclusion(Said) >= 0;
            NotAgain again = mustGoOn || concluded ? new NotAgain(Said, mustGoOn && concluded ? _languageOf : null) : null;
            await foreach (WrittenWords written in _writer.WriteAsync(thought, _written, mustGoOn, Most(_policy.MostCharacters), cancellationToken).ConfigureAwait(false))
            {
                Tokens += written.Tokens;
                ended |= written.Ended;
                _wouldCall |= written.Calls;
                string words = again?.Add(written.Text) ?? written.Text;
                if (again is { IsOver: true })
                {
                    ended = true;
                    break;
                }
                if (words.Length == 0) continue;
                // ("3." may still become "3.5", and a quotation has its closing mark after the stop.)
                char next = words[0];
                if (char.IsWhiteSpace(next) || char.IsLetterOrDigit(next) && !char.IsAscii(next)) EndPassageAfterSentence();
                if (Said.Length > _policy.MostCharacters + (_passageIsOpen ? RestOfSentence : 0)) break;
                yield return Say(words);
            }
            WasCut = !ended;
            if (again?.End() is { Length: > 0 } last) yield return Say(last);
            _answeredAgain = concluded && (again.HasOnlyRepeated || again.IsOver);
        }

        // ================================================================ waiting

        private async Task UntilAsync(Func<bool> over, double atMost, CancellationToken cancellationToken)
        {
            double began = _clock.Seconds;
            while (!over() && _clock.Seconds - began < atMost) await _clock.DelayAsync(Poll, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>Until the listener needs more words soon, or the thought is whole.</summary>
        private async Task UntilNeededAsync(CancellationToken cancellationToken)
        {
            // (Without anything to think about the reply goes on at once: as one passage.)
            await UntilAsync(() => _thinking.IsDecided || _voice.SecondsToHear <= Lead, double.PositiveInfinity, cancellationToken).ConfigureAwait(false);
            if (_thinking.IsWhole || _voice.SecondsToHear <= Lead) return;
            // What has been said must last until then: it is spoken to its end.
            EndPassage();
            await UntilAsync(() => _thinking.IsWhole || _voice.SecondsToHear <= Lead, double.PositiveInfinity, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>Wait for the thought while there is speech to hear.</summary>
        private async Task QuietlyAsync(CancellationToken cancellationToken)
        {
            Think();
            await UntilAsync(() => _thinking.IsDecided, MostUndecided, cancellationToken).ConfigureAwait(false);
            if (_thinking.IsWhole) return;
            EndPassage();
            await UntilAsync(() => _thinking.IsWhole || _voice.SecondsToHear <= _policy.QuietSeconds, double.PositiveInfinity, cancellationToken).ConfigureAwait(false);
        }

        /// <summary>Wait for the thought because the reply owes what it concludes. The words tell a listener who hears nothing for long that it still
        /// does.</summary>
        private async IAsyncEnumerable<string> OweAsync([EnumeratorCancellation] CancellationToken cancellationToken)
        {
            Think();
            int from = _thinking.Count;
            double began = _clock.Seconds;
            double Left() => _policy.HoldSeconds - (_clock.Seconds - began);
            bool IsOver() => _thinking.IsWhole || _thinking.Count - from >= _policy.HoldTokens || Left() <= 0;
            IReadOnlyList<string> told = _stillThinking = _policy.StillThinking(await LanguageOfAsync(Said, cancellationToken).ConfigureAwait(false));
            // (A wait before this one may have ended in silence.)
            double silent = _voice.SilentSeconds;
            while (true)
            {
                double silence = _policy.SilenceSeconds * (_stills < told.Count ? 1 : 2) - silent;
                await HoldAsync(Math.Min(Math.Max(0, silence) + _voice.SecondsToHear, Left()), cancellationToken, orElse: IsOver).ConfigureAwait(false);
                if (IsOver()) yield break;
                yield return Say(told[_stills++ % told.Count], isTold: true);
                silent = 0;
            }
        }

        /// <summary>Wait for the thought although the listener may hear nothing.</summary>
        private async Task HoldAsync(double atMost, CancellationToken cancellationToken, Func<bool> orElse = null)
        {
            Think();
            EndPassage();
            double began = _clock.Seconds;
            await UntilAsync(() => _thinking.IsWhole || orElse?.Invoke() == true, atMost, cancellationToken).ConfigureAwait(false);
            HeldSeconds += _clock.Seconds - began;
        }
    }
}
