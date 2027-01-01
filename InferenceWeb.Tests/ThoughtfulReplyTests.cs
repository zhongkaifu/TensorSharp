// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// The loop that writes a spoken reply while its model thinks (ThoughtfulReply), against a scripted model on a clock of its own: which clause is
// asked for when, from how much of the thought, and what is said while the thought goes on.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models.Audio;
using TensorSharp.Models.Sophon;
using TensorSharp.Server;
using Xunit;

namespace InferenceWeb.Tests
{
    public class ThoughtfulReplyTests
    {
        private static readonly SpokenThoughtPolicy s_policy = SophonThoughts.Policy;

        /// <summary>Time passes only where the reply waits or a request works.</summary>
        private sealed class Clock : ReplyClock
        {
            private readonly List<(double At, Action Do)> _plans = new();
            private double _now;

            public override double Seconds => _now;

            public void At(double seconds, Action act) => _plans.Add((seconds, act));

            public void Pass(double seconds)
            {
                double until = _now + seconds;
                while (_plans.Where(plan => plan.At <= until).OrderBy(plan => plan.At).Cast<(double At, Action Do)?>().FirstOrDefault() is { } next)
                {
                    _plans.Remove(next);
                    _now = Math.Max(_now, next.At);
                    next.Do();
                }
                _now = until;
            }

            public override Task DelayAsync(double seconds, CancellationToken cancellationToken)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_now > 300) throw new TimeoutException("The reply waits for something that does not come.");
                Pass(seconds);
                return Task.CompletedTask;
            }
        }

        /// <summary>A model whose clauses and thought are written down beforehand.</summary>
        private sealed class Model : IThoughtfulWriter
        {
            public readonly Clock Clock = new();
            public readonly Queue<(string Text, bool Ended)> Clauses = new();
            public readonly Queue<string> Rests = new();
            public readonly List<(double At, string Kind, string Thought, bool Whole, string Said)> Asked = new();
            public readonly List<(double At, string What)> Voiced = new();

            /// <summary>How often the reply had somebody find out its language.</summary>
            public int LanguageAsked { get; set; }
            public readonly SpokenThinking Thinking = new();
            public double ClauseSeconds = 0.4;
            public double? ThoughtBegan;

            /// <summary>The thought's words, and when each comes, in seconds after it was begun.</summary>
            public (double After, string Text)[] Thought = { };
            public double WholeAfter = double.PositiveInfinity;

            /// <summary>When it is known whether there is anything to think about, in seconds after it was asked, and that there is not.</summary>
            public double DecidedAfter;
            public bool Needless;

            public SpokenThinking Think()
            {
                Assert.Null(ThoughtBegan);
                double now = Clock.Seconds;
                ThoughtBegan = now;
                int token = 100;
                Action decided = Needless ? () => Thinking.End() : Thinking.Begin;
                if (DecidedAfter > 0) Clock.At(now + DecidedAfter, decided);
                else decided();
                foreach ((double after, string text) in Thought) Clock.At(now + after, () => Thinking.Add(token++, text));
                if (WholeAfter < double.PositiveInfinity) Clock.At(now + WholeAfter, () => Thinking.End());
                return Thinking;
            }

            /// <summary>The pieces of what comes next ("one| two") at once, or so many seconds apart.</summary>
            public double PieceSeconds;

            /// <summary>So many clauses more, no two alike.</summary>
            public void GoOnAndOn(int clauses)
            {
                for (int i = 0; i < clauses; i++) Clauses.Enqueue(($" and so we look at side {(char)('A' + i / 26)}{(char)('A' + i % 26)} of it,", false));
            }

            /// <summary>What every clause is once those are used up.</summary>
            public string Else;

            public async IAsyncEnumerable<WrittenWords> WriteAsync(SpokenThought thought, string said, bool mustGoOn, int mostTokens,
                [EnumeratorCancellation] CancellationToken cancellationToken)
            {
                Asked.Add((Clock.Seconds, !thought.IsWhole ? "clause" : mustGoOn ? "goes on" : "rest", thought.Text, thought.IsWhole, said));
                Clock.Pass(ClauseSeconds);
                await Task.CompletedTask;
                (string text, bool ended) = thought.IsWhole ? (Rests.Dequeue(), true) : Clauses.Count == 0 && Else != null ? (Else, Else.Length == 0) : Clauses.Dequeue();
                bool calls = text.EndsWith(Call, StringComparison.Ordinal);
                if (calls) text = text[..^Call.Length];
                string[] pieces = text.Split('|', StringSplitOptions.RemoveEmptyEntries);
                for (int i = 0; i < pieces.Length; i++)
                {
                    if (i > 0) Clock.Pass(PieceSeconds);
                    yield return new WrittenWords(pieces[i], thought.IsWhole || pieces.Length > 1 ? 1 : Math.Min(mostTokens, 10), false);
                }
                if (ended) yield return new WrittenWords("", 0, true, calls);
            }

            /// <summary>At the end of what comes next: the model would call a function there.</summary>
            public const string Call = "<call>";
        }

        private static ThoughtfulReply Reply(Model model, out ReplyVoice voice, string said = null, Task released = null, int mostTokens = 1000, string likely = "en",
            bool isSpeaking = false, bool wantsTime = false, bool mayCall = false)
        {
            voice = new ReplyVoice(() => true, () => model.Voiced.Add((model.Clock.Seconds, "|")), s_policy.SecondsOf, released, model.Clock);
            return new ThoughtfulReply(s_policy, model, voice, said, released, text => text.Any(c => c > 0x2E80) ? "zh" : text.Any(char.IsLetter) ? "en" : null,
                _ => { model.LanguageAsked++; return Task.FromResult(likely); }, mostTokens, model.Clock, isSpeaking, wantsTime, mayCall);
        }

        /// <summary>For how long the listener of a reply that was spoken so heard nothing between two of its words.</summary>
        private static double LongestSilence(Model model)
        {
            double longest = 0, heard = double.PositiveInfinity;
            foreach ((double at, string what) in model.Voiced.Where(voiced => voiced.What != "|"))
            {
                longest = Math.Max(longest, at - heard);
                heard = Math.Max(at, heard < double.PositiveInfinity ? heard : 0) + s_policy.SecondsOf(what);
            }
            return longest;
        }

        /// <summary>The reply, spoken at once: a listener hears each word as long as it takes to say.</summary>
        private static string Speak(Model model, ThoughtfulReply reply, ReplyVoice voice)
        {
            async Task<string> All()
            {
                string all = "";
                await foreach (string words in reply.WriteAsync(CancellationToken.None))
                {
                    all += words;
                    model.Voiced.Add((model.Clock.Seconds, words));
                    voice.Say(words);
                    voice.Add(s_policy.SecondsOf(words));
                }
                return all;
            }

            return All().WaitAsync(TimeSpan.FromSeconds(60)).GetAwaiter().GetResult();
        }

        [Fact]
        public void TheFirstClauseWaitsForNoThought()
        {
            var model = new Model { Thought = new[] { (0.5, "She"), (1.0, " has"), (1.5, " three") }, WholeAfter = 1.6 };
            model.Clauses.Enqueue(("That is an interesting question about apples, and", false));
            model.Rests.Enqueue(" she has| three.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);

            // The clause ends at its mark; what the model wrote after it is not said.
            Assert.Equal("That is an interesting question about apples, she has three.", Speak(model, reply, voice));

            Assert.Equal(("clause", "", false, ""), (model.Asked[0].Kind, model.Asked[0].Thought, model.Asked[0].Whole, model.Asked[0].Said));
            Assert.Equal(0, model.Asked[0].At);
            // The thinking begins once the first sound is made.
            Assert.InRange(model.ThoughtBegan!.Value, 0.4, 0.45);
            Assert.Equal(("rest", "She has three", true), (model.Asked[1].Kind, model.Asked[1].Thought, model.Asked[1].Whole));
            Assert.Equal(2, model.Asked.Count);
            Assert.Equal(3, reply.ThoughtTokens);
            Assert.False(reply.WasCut);
        }

        /// <summary>Where the model finds nothing to think about, a reply is written in one go: no number in it waits, nothing says that it thinks, and its speech is one passage. It goes
        /// on once that is known.</summary>
        [Theory]
        [InlineData(0.15)]
        [InlineData(0.6)]
        public void WhatIsOnlyToldWaitsForNoThought(double decided)
        {
            var model = new Model { Needless = true, DecidedAfter = decided };
            model.Clauses.Enqueue(("The history| of Beijing| goes back| some| 700,000| years,", false));
            model.Rests.Enqueue(" some 700,000 years.| It was the capital| for 700 years.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Assert.Equal("The history of Beijing goes back some 700,000 years. It was the capital for 700 years.", Speak(model, reply, voice));
            Assert.Equal(["clause", "rest"], model.Asked.Select(asked => asked.Kind));
            Assert.InRange(model.Asked[1].At, model.ThoughtBegan!.Value + decided, model.ThoughtBegan!.Value + decided + 0.05);
            Assert.Equal((0, 0, 0, 0.0), (reply.Fillers, reply.Unsaid, reply.ThoughtTokens, reply.HeldSeconds));
            Assert.DoesNotContain(model.Voiced.TakeWhile(voiced => !voiced.What.EndsWith("years.")), voiced => voiced.What == "|");
            Assert.Equal(0, LongestSilence(model), 2);

            // With its first word as well.
            model = new Model { Needless = true, DecidedAfter = decided };
            model.Clauses.Enqueue(("8 planets.", true));
            model.Rests.Enqueue("8| planets.");
            Assert.Equal("8 planets.", Speak(model, Reply(model, out voice), voice));

            // One that its model has ended is over then: it is not asked whether there is more to say.
            model = new Model { Needless = true, DecidedAfter = decided };
            model.Clauses.Enqueue(("My favorite color is a deep and quiet blue.", true));
            Assert.Equal("My favorite color is a deep and quiet blue.", Speak(model, Reply(model, out voice), voice));
            Assert.Single(model.Asked);
        }

        /// <summary>Whether there is anything to think about is not waited for for long: a listener hears that the reply thinks, if there is.</summary>
        [Fact]
        public void AReplyThatConcludesAtOnceSaysThatItThinksOnceThatIsKnown()
        {
            var model = new Model { DecidedAfter = 0.3, Thought = new[] { (1.0, "327"), (2.0, " times 48"), (3.5, " is 15696") }, WholeAfter = 4, Else = "" };
            model.Clauses.Enqueue(("15,000 or so.", true));
            model.Clauses.Enqueue((" work that out.", false));
            model.Rests.Enqueue(" So the answer is 15,696.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Assert.Equal(" Let me work that out. So the answer is 15,696.", Speak(model, reply, voice));
            Assert.InRange(model.Voiced[0].At, model.ThoughtBegan!.Value + 0.3, model.ThoughtBegan!.Value + 0.3 + model.ClauseSeconds + 0.1);
            Assert.Equal((1, 1), (reply.Fillers, reply.Unsaid));

            // (It hangs: then it is as if there were.)
            model = new Model { DecidedAfter = 5, Thought = new[] { (5.5, "327") }, WholeAfter = 6, Else = "" };
            model.Clauses.Enqueue(("15,000 or so.", true));
            model.Clauses.Enqueue((" work that out.", false));
            model.Rests.Enqueue(" So the answer is 15,696.");
            Assert.StartsWith(" Let me work that out.", Speak(model, Reply(model, out voice), voice));
            Assert.InRange(model.Voiced[0].At, 2, 3);
        }

        /// <summary>The answer to a sum is all there is to say, and what the model makes of the words that gain time holds it too, or is nothing. A listener hears
        /// at least that it takes a moment, and not silence until the thought is over.</summary>
        [Theory]
        [InlineData("$36.50.", " add 20 to 16.50 now.", "en", "One moment. So the answer is $36.50.", 2)]
        [InlineData("$36.50.", "", "en", "One moment. So the answer is $36.50.", 1)]
        [InlineData("36.5", "算出36.5。", "zh", "好的，稍等。答案是36.5。", 2)]
        [InlineData("36.5", "36.5.", null, "One moment. The answer is 36.5.", 2)]
        public void AReplyIsNotSilentWhereWhatGainsTimeHoldsTheAnswer(string answer, string goesOn, string likely, string said, int fillers)
        {
            var model = new Model { DecidedAfter = 0.2, Thought = new[] { (1.0, "20"), (3.0, " and 16.50") }, WholeAfter = 4.5, Else = answer };
            model.Clauses.Enqueue((answer, true));
            model.Clauses.Enqueue((goesOn, false));
            if (goesOn.Length == 0) model.Clauses.Enqueue((goesOn, false));
            model.Rests.Enqueue(said[(said.IndexOfAny(['.', '。']) + 1)..]);
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, likely: likely);
            Assert.Equal(said, Speak(model, reply, voice));
            Assert.InRange(model.Voiced[0].At, model.ThoughtBegan!.Value + 0.2, model.ThoughtBegan!.Value + 0.2 + 2 * model.ClauseSeconds + 0.1);
            Assert.Equal("|", model.Voiced[1].What);
            Assert.Equal(fillers, reply.Fillers);
            Assert.InRange(LongestSilence(model), 0, s_policy.SilenceSeconds);
        }

        /// <summary>Nor does its model hear of what the listener was told: it took "I need a little longer" for the end of the reply. Where it says nothing new all the same,
        /// it is made to conclude: a question does not stay without its answer.</summary>
        [Theory]
        [InlineData("en", "Let me work that out.\n\n", "", " Let me work that out.", " Friday.",
            "Let me work that out.\n\n I'm still thinking. Bear with me. I need a little longer. So the answer is Friday.")]
        [InlineData("en", "Let me work that out.", "\n\nSo the answer is Friday.", null, null,
            "Let me work that out. I'm still thinking. Bear with me. I need a little longer.\n\nSo the answer is Friday.")]
        [InlineData("en", "Let me work that out.\n\n", "It is a Friday.", null, null,
            "Let me work that out.\n\n I'm still thinking. Bear with me. I need a little longer. It is a Friday.")]
        [InlineData("zh", "让我算一下。", "", "让我算一下。", "星期五。", "让我算一下。我还在想。请再等一下。还需要一点时间。所以答案是星期五。")]
        public void AQuestionDoesNotStayWithoutItsAnswer(string language, string says, string first, string goesOn, string concludes, string said)
        {
            var model = new Model { Thought = Enumerable.Range(1, 300).Select(i => (i * 0.07, " so")).ToArray(), WholeAfter = 21, Else = language == "zh" ? "是17，" : " it is 17," };
            foreach (string rest in new[] { first, goesOn, concludes }) if (rest != null) model.Rests.Enqueue(rest);
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, says, likely: language, isSpeaking: true);
            Assert.Equal(said, says + Speak(model, reply, voice));
            Assert.Equal(said, reply.Said);
            Assert.All(model.Asked, asked => Assert.DoesNotContain(language == "zh" ? "还" : "longer", asked.Said));
            Assert.Empty(model.Rests);
        }

        /// <summary>What a reply has told its listener while it waited, its model writes again of its own accord. That is no answer: the reply is not over before it has given
        /// one.</summary>
        [Fact]
        public void ThatItIsStillThinkingIsNoAnswer()
        {
            var model = new Model { Thought = Enumerable.Range(1, 1500).Select(i => (i * 0.03, " so")).ToArray(), WholeAfter = 46, Else = "我还在想。" };
            model.Clauses.Enqueue(("这个问题要先看两边各有多少，", false));
            model.Clauses.Enqueue(("左边一共有17个人，", false));
            model.Clauses.Enqueue(("数一数两边的人。", false));
            model.Clauses.Enqueue(("所以答案是17。", false));
            model.Rests.Enqueue("所以答案是19。");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, likely: "zh");
            string said = Speak(model, reply, voice);
            Assert.EndsWith("所以答案是19。", said);
            Assert.DoesNotContain("17", said);
            Assert.InRange(reply.WholeAt!.Value, 46, 50);
        }

        /// <summary>Nor is it a reply's last word, whatever it said before that: one that owes no answer by then still says what it concludes.</summary>
        [Fact]
        public void ThatItIsStillThinkingIsNotItsLastWord()
        {
            var model = new Model { Thought = Enumerable.Range(1, 1500).Select(i => (i * 0.03, " so")).ToArray(), WholeAfter = 16, Else = "" };
            model.Clauses.Enqueue((" Tom is the tallest of them all.", false));
            model.Rests.Enqueue("");
            model.Rests.Enqueue(" So the answer is Tom.");
            const string first = "I'll work that out.";
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, said: first, isSpeaking: true);
            voice.Say(first);
            voice.Add(1.5);
            Assert.Matches(@"^ Tom is the tallest of them all\.( [^.]+\.)* So the answer is Tom\.$", Speak(model, reply, voice));
            Assert.Contains("thinking", reply.Said);
            Assert.DoesNotContain("thinking", reply.Written);
            Assert.Empty(model.Rests);
        }

        /// <summary>A sentence that only begins as one that was said is another.</summary>
        [Theory]
        [InlineData("So the answer is 39.", "So the answer is 3|9|1.", "So the answer is 391.")]
        [InlineData("So the answer is 39.", "So the answer is 3|9|.| No more.", " No more.")]
        [InlineData("答案是39。", "答案是3|9|个。", "答案是39个。")]
        [InlineData("答案是39。", "答案是3|9|。|对。", "对。")]
        [InlineData("It is a cat.", "It is a cat| indeed.", "It is a cat indeed.")]
        [InlineData("It is 39.", "It is 39|.|5.", "It is 39.5.")]
        [InlineData("It is 39.", "It is 39.|\n\n|5 more.", "\n\n5 more.")]
        public void OnlyAWholeSentenceIsSaidAgain(string said, string goesOn, string isNew)
        {
            var again = new ThoughtfulReply.NotAgain(said);
            Assert.Equal(isNew, string.Concat(goesOn.Split('|').Select(again.Add)) + again.End());
        }

        /// <summary>A reply that has just said that it thinks does so at once. It says no such thing again, and nothing of what it would have concluded
        /// before it knew.</summary>
        [Fact]
        public void AReplyThatHasSaidThatItThinksGoesOnFromTheThought()
        {
            var model = new Model { Thought = new[] { (0.5, "327"), (1.0, " times 48"), (3.5, " is 15696") }, WholeAfter = 4 };
            model.Clauses.Enqueue(("Three hundred and twenty-seven times fifty,", false));
            model.Clauses.Enqueue((" so the answer is 375.", false));
            model.Rests.Enqueue(" less twice that, is 15696.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, said: "Let me think about that for a moment.", isSpeaking: true);
            voice.Say("Let me think about that for a moment.");
            voice.Add(2.4);
            Assert.Equal(" less twice that, is 15696.", Speak(model, reply, voice));
            Assert.Equal(0, model.ThoughtBegan);
            // (The speech that is there is heard first: the clause knows as much of the thought as there is then.)
            Assert.Equal(("clause", "327 times 48", "Let me think about that for a moment."), (model.Asked[0].Kind, model.Asked[0].Thought, model.Asked[0].Said));
            Assert.InRange(model.Asked[0].At, 1.0, 1.4);
            Assert.Equal(0, reply.Fillers);
            Assert.Equal("rest", model.Asked[^1].Kind);
        }

        /// <summary>A reply that has said no more than that it thinks is not over before it has answered, however long the thought is and however often the
        /// model has nothing to say yet. Its listener hears from it again and again.</summary>
        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void AReplyThatHasOnlySaidThatItThinksOwesItsAnswer(bool hasSaidSo)
        {
            var model = new Model { Thought = Enumerable.Range(1, 1500).Select(i => (i * 0.03, " so")).ToArray(), WholeAfter = 46, Else = "" };
            model.Rests.Enqueue(" No, you end up elsewhere.");
            string first = "I'll work out where you end up after those moves.";
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, said: hasSaidSo ? first : null, isSpeaking: hasSaidSo, wantsTime: !hasSaidSo);
            if (hasSaidSo)
            {
                voice.Say(first);
                voice.Add(3);
            }
            Assert.Equal((hasSaidSo ? "" : "Let me") + " I'm still thinking. Bear with me. I need a little longer. I'm still thinking. Bear with me. No, you end up elsewhere.",
                Speak(model, reply, voice));
            Assert.InRange(LongestSilence(model), 9, 2 * s_policy.SilenceSeconds + 1);
            Assert.InRange(model.Asked.Count(asked => asked.Kind == "clause"), 3, 6);
            Assert.False(reply.WasCut);

            // The model gave a whole sentence and has not concluded: the thought has the last word as well.
            model = new Model { Thought = Enumerable.Range(1, 1500).Select(i => (i * 0.03, " so")).ToArray(), WholeAfter = 46, Else = "" };
            model.Clauses.Enqueue((" The way back is as long as the way out was.", true));
            model.Rests.Enqueue(" So you do.");
            reply = Reply(model, out voice, said: first, isSpeaking: true);
            Assert.EndsWith(" So you do.", Speak(model, reply, voice));
        }

        /// <summary>The talker says a word once it knows the next one. One that waits for more of what was said before the reply began to think is told that nothing
        /// follows: it would stand still in the middle of a word until the thought is whole, and the reply would wait for the end of that word.</summary>
        [Theory]
        [InlineData("我来算一下。", "我还在想。请再等一下。还需要一点时间。")]
        [InlineData("让我算一下具体时长，看看还剩多少。", "我还在想。请再等一下。还需要一点时间。")]
        [InlineData("I'll work out where you end up after those moves.", " I'm still thinking. Bear with me. I need a little longer.")]
        public void WhatWasSaidBeforeTheThoughtIsSaidToItsEnd(string said, string waits)
        {
            var model = new Model { Thought = Enumerable.Range(1, 1500).Select(i => (i * 0.03, " so")).ToArray(), WholeAfter = 46, Else = "" };
            model.Rests.Enqueue(" 4.");
            double inAll = s_policy.SecondsOf(said), first = 0.2;
            bool isOver = false;
            ReplyVoice voice = null;
            voice = new ReplyVoice(() => true, () =>
            {
                if (!isOver) voice.Add(inAll - first);
                isOver = true;
            }, s_policy.SecondsOf, null, model.Clock);
            var reply = new ThoughtfulReply(s_policy, model, voice, said, null, text => text.Any(c => c > 0x2E80) ? "zh" : "en", _ => Task.FromResult("en"), 1000, model.Clock, isSpeaking: true);
            voice.Say(said);
            voice.Add(first);
            Assert.StartsWith(waits, Speak(model, reply, voice));
            Assert.EndsWith(" 4.", model.Voiced[^1].What);
            Assert.True(isOver);
            Assert.InRange(LongestSilence(model), 9, 2 * s_policy.SilenceSeconds + 1);
            // After the silence that a listener is let wait, not after the thought.
            Assert.InRange(model.Voiced[0].At, s_policy.SilenceSeconds, s_policy.SilenceSeconds + inAll + 2);
        }

        /// <summary>A clause that says again what the reply has said is not said again, however often the model writes it: the reply waits for its thought, and
        /// says so.</summary>
        [Fact]
        public void AReplyThatGoesInCirclesWaitsForItsThought()
        {
            var model = new Model { Thought = Enumerable.Range(1, 1000).Select(i => (i * 0.03, " so")).ToArray(), WholeAfter = 32, Else = " The premises don't link cousins to classmates." };
            model.Clauses.Enqueue(("Let's break down this argument step by step.", false));
            model.Rests.Enqueue(" So the answer is invalid.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Assert.Equal("Let's break down this argument step by step. The premises don't link cousins to classmates. I'm still thinking. Bear with me. I need a little longer. So the answer is invalid.",
                Speak(model, reply, voice));
            Assert.InRange(model.Asked.Count(asked => asked.Kind == "clause"), 3, 6);
            Assert.True(reply.Unsaid >= 1);

            // One that ends on it as well.
            model = new Model { Thought = model.Thought, WholeAfter = 32 };
            foreach (bool ends in new[] { false, true, true, true, true, true }) model.Clauses.Enqueue((" The premises don't link cousins to classmates.", ends));
            model.Rests.Enqueue(" So the answer is invalid.");
            Assert.EndsWith("classmates. I'm still thinking. Bear with me. I need a little longer. So the answer is invalid.", Speak(model, Reply(model, out voice), voice));
        }

        /// <summary>A model may answer and then ask for time to think. If its thought comes to the same it has nothing to add, and what it says when it has to
        /// is its answer again: nobody hears that twice. Whatever is new is said.</summary>
        [Theory]
        [InlineData(" There| are three| files in that folder|.", "")]
        [InlineData("|There are three files in that folder.| They| are empty.", " They are empty.")]
        [InlineData(" There| are| four files in that folder.", " There are four files in that folder.")]
        [InlineData(" There| are.", " There are.")]
        [InlineData(" Three.", " Three.")]
        public void AnAnswerIsNotGivenTwice(string goesOn, string heard)
        {
            var model = new Model { Thought = new[] { (0.2, "Three") }, WholeAfter = 0.4, Else = "" };
            model.Rests.Enqueue("");
            model.Rests.Enqueue(goesOn);
            const string said = "Let me look. There are three files in that folder.";
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, said: said, isSpeaking: true);
            voice.Say(said);
            voice.Add(3);
            Assert.Equal(heard, Speak(model, reply, voice));
            Assert.Equal(("goes on", false), (model.Asked[^1].Kind, reply.WasCut));
        }

        /// <summary>One that would give its answer again of its own accord is not made to go on: that was the answer to its thought.</summary>
        [Theory]
        [InlineData("I'll work that out for you. So the answer is 391.", "\nSo the| answer is 391.", "", 1)]
        [InlineData("I'll work that out for you. So the answer is 391.", " So the answer is 391.| It is| odd.", " It is odd.", 1)]
        [InlineData("I'll work that out for you. So the answer is 381.", " Sorry,| the answer is 391.", " Sorry, the answer is 391.", 1)]
        [InlineData("我来算一下。所以答案是391。", "所以|答案是391。", "", 1)]
        [InlineData("我来算一下。数字5的英文是", "five|.", "five.", 1)]
        // It has not answered: then it says so again, or something new when it has to.
        [InlineData("I'll work that out for you.", " I'll work that| out for you.", " I'll work that out for you.", 1)]
        [InlineData("I'll work that out for you.", "", " So the answer is 391.", 2)]
        public void AnAnswerThatTheThoughtComesToIsNotGivenAgain(string said, string goesOn, string heard, int asked)
        {
            var model = new Model { Thought = new[] { (0.2, "391") }, WholeAfter = 0.4, Else = "" };
            model.Rests.Enqueue(goesOn);
            model.Rests.Enqueue(" So the answer is 391.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, said: said, isSpeaking: true);
            voice.Say(said);
            voice.Add(3);
            Assert.Equal(heard, Speak(model, reply, voice));
            Assert.Equal((asked, false), (2 - model.Rests.Count, reply.WasCut));
        }

        /// <summary>Made to go on after its answer, a reply may go on with its thought, which is often in another language.</summary>
        [Theory]
        [InlineData("让我数一下，清单里一共有四个东西。", "\n\nThe| list| has four| items: milk and bread.", "")]
        [InlineData("让我数一下，清单里一共有四个东西。", " Four|.", "")]
        [InlineData("让我数一下，清单里一共有四个东西。", " 有牛奶|和面包。", " 有牛奶和面包。")]
        [InlineData("让我数一下，清单里一共有四个东西。", " 用|的是| Python。", " 用的是 Python。")]
        [InlineData("Let me count. There are four of them.", " 一共|有四个东西，牛奶和面包。", "")]
        // It has not answered yet: then it does in any.
        [InlineData("让我想想。", " The| list| has four| items.", " The list has four items.")]
        public void AnAnswerIsNotGivenAgainInAnotherLanguage(string said, string goesOn, string heard)
        {
            var model = new Model { Thought = new[] { (0.2, "Four") }, WholeAfter = 0.4, Else = "" };
            model.Rests.Enqueue("");
            model.Rests.Enqueue(goesOn);
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, said: said, isSpeaking: true);
            voice.Say(said);
            voice.Add(3);
            Assert.Equal(heard, Speak(model, reply, voice));
            Assert.Equal(("goes on", false), (model.Asked[^1].Kind, reply.WasCut));
        }

        /// <summary>Where the model would call a function it has nothing more to say. Once it has thought, a reply that may call one is told apart: someone else goes
        /// on, or, if nothing comes of that, the reply does with what it owes.</summary>
        [Fact]
        public void AReplyThatWouldCallAFunctionAfterItsThoughtSaysSo()
        {
            Model Thinks() => new() { Thought = new[] { (0.2, "Ask") }, WholeAfter = 2, Else = Model.Call };
            Model model = Thinks();
            model.Rests.Enqueue(Model.Call);
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, likely: "zh", wantsTime: true, mayCall: true);
            Assert.Equal("让我", Speak(model, reply, voice));
            Assert.True(reply is { WantsToCall: true, OwesAnswer: true, WasCut: false });
            model.Rests.Enqueue("想好了。");
            async Task<string> GoesOn()
            {
                string all = "";
                await foreach (string words in reply.GoOnAsync(CancellationToken.None)) all += words;
                return all;
            }
            Assert.Equal("想好了。", GoesOn().GetAwaiter().GetResult());
            Assert.Equal(("goes on", "让我"), (model.Asked[^1].Kind, model.Asked[^1].Said));
            Assert.False(reply.OwesAnswer);

            // It has answered, and wants something done.
            model = Thinks();
            model.Rests.Enqueue(" That makes two days.|" + Model.Call);
            reply = Reply(model, out voice, wantsTime: true, mayCall: true);
            Assert.EndsWith(" That makes two days.", Speak(model, reply, voice));
            Assert.True(reply is { WantsToCall: true, OwesAnswer: false });

            // Nobody else goes on: it must say something itself.
            model = Thinks();
            model.Rests.Enqueue(Model.Call);
            model.Rests.Enqueue(" It is two days.");
            reply = Reply(model, out voice, wantsTime: true);
            Assert.EndsWith(" It is two days.", Speak(model, reply, voice));
            Assert.False(reply.WantsToCall);
        }

        /// <summary>A reply whose model has asked for time says so at once, in the user's language, and goes on with what the model makes of that. It guesses
        /// nothing before there is a thought.</summary>
        [Fact]
        public void AReplyWhoseModelWantsTimeSaysSoAtOnce()
        {
            var model = new Model { Thought = new[] { (0.5, "327"), (1.0, "乘以48"), (3.5, "是15696") }, WholeAfter = 4, PieceSeconds = 0.1 };
            model.Clauses.Enqueue(("算一下|，|先", false));
            model.Clauses.Enqueue(("等于375。", false));
            model.Rests.Enqueue("等于|15696。");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, likely: "zh", wantsTime: true);
            Assert.Equal("让我算一下，等于15696。", Speak(model, reply, voice));
            Assert.Equal((0, "让我"), model.Voiced[0]);
            Assert.Equal(("clause", "", "让我"), (model.Asked[0].Kind, model.Asked[0].Thought, model.Asked[0].Said));
            Assert.Equal((1, 1, 1), (reply.Fillers, reply.Unsaid, model.LanguageAsked));
            Assert.Equal("rest", model.Asked[^1].Kind);
        }

        /// <summary>In a language that has no such openings it is a sentence that says so. Where the language is not known, the model writes the first clause.</summary>
        [Theory]
        [InlineData("fr", "Un instant, s'il vous plaît. Cela fait 12.")]
        [InlineData(null, "C'est une belle question sur les pommes, Cela fait 12.")]
        public void AReplyWhoseModelWantsTimeSaysSoInTheUsersLanguage(string likely, string said)
        {
            var model = new Model { Thought = new[] { (0.1, "12") }, WholeAfter = 0.2 };
            if (likely == null) model.Clauses.Enqueue(("C'est une belle question sur les pommes,", false));
            model.Rests.Enqueue(" Cela fait 12.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, likely: likely, wantsTime: true);
            Assert.Equal(said, Speak(model, reply, voice));
            Assert.Equal(likely == null ? 0 : 1, reply.Fillers);
        }

        /// <summary>The listener waits for the first clause, so it is said while it is written: from its third word on, and not the last word there is,
        /// which may go on.</summary>
        [Fact]
        public void TheFirstClauseIsSaidAsItIsWritten()
        {
            var model = new Model { ClauseSeconds = 0.1, PieceSeconds = 0.1, Thought = new[] { (0.2, "Rain") }, WholeAfter = 0.5 };
            model.Clauses.Enqueue(("I| can|'t| check| live| weather|, so| I can|not tell|, and| that", false));
            model.Rests.Enqueue(" which is it.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Assert.Equal("I can't check live weather, so I cannot tell, which is it.", Speak(model, reply, voice));
            (double At, string What)[] voiced = model.Voiced.Where(said => said.What != "|").ToArray();
            Assert.Equal(new[] { "I can't check", " live", " weather,", " so I", " cannot", " tell," }, voiced.Take(6).Select(said => said.What));
            Assert.Equal(new[] { 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 }, voiced.Take(6).Select(said => Math.Round(said.At, 2)));
            Assert.Equal((1, 0), (reply.Clauses, reply.Unsaid));
            // It is thought about once the whole clause is written.
            Assert.InRange(model.ThoughtBegan!.Value, voiced[5].At, voiced[5].At + 0.05);
        }

        /// <summary>A conclusion within it is not said, nor the words it begins with; what comes before that is, if it is a few words.</summary>
        [Theory]
        [InlineData("Well|, this argument| is| de|duct|ively valid", "Well, this argument", "The words say")]
        [InlineData("I think| the| answer| is| that", "I think the", "They")]
        [InlineData("The answer| is| that", "", "They")]
        [InlineData("There are| seven of them", "", "Count")]
        [InlineData("我想这个论证| 是|成立的", "我想这个论证", "想")]
        public void AConclusionInTheFirstClauseIsNotSaid(string clause, string said, string thought)
        {
            var model = new Model { PieceSeconds = 0.05, Thought = new[] { (0.2, thought) }, WholeAfter = 2, Else = " look at it again," };
            model.Clauses.Enqueue((clause, false));
            model.Rests.Enqueue(" it is not.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            string all = Speak(model, reply, voice);
            Assert.StartsWith(said, all);
            Assert.EndsWith(" it is not.", all);
            Assert.DoesNotContain(clause.Replace("|", "")[said.Length..].Trim(), all);
            Assert.True(reply.Unsaid > 0);
            // What was said is spoken to its end before the silence.
            if (said.Length > 0) Assert.Equal(said, string.Concat(model.Voiced.Select(one => one.What).TakeWhile(what => what != "|")));
        }

        [Fact]
        public void TheNextClauseIsAskedForWhenTheListenerSoonNeedsIt()
        {
            var model = new Model { Thought = Enumerable.Range(1, 100).Select(i => (i * 0.1, " so")).ToArray(), WholeAfter = 60 };
            string first = "That is an interesting question about apples and about oranges,", second = " which many people ask themselves on a rainy afternoon,";
            model.Clauses.Enqueue((first, false));
            model.Clauses.Enqueue((second, false));
            model.GoOnAndOn(40);
            model.Rests.Enqueue(" and that is it.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Speak(model, reply, voice);

            double heard = 0.4 + s_policy.SecondsOf(first);
            Assert.InRange(model.Asked[1].At, heard - s_policy.LeadSeconds - 0.03, heard - s_policy.LeadSeconds + 0.03);
            // From all of the thought there is by then, a word every 0.1 s.
            int words = model.Asked[1].Thought.Split(' ').Length;
            Assert.InRange(words, (int)((model.Asked[1].At - model.ThoughtBegan!.Value) / 0.1) - 1, (int)((model.Asked[1].At - model.ThoughtBegan.Value) / 0.1) + 1);
            // Nobody ever waits for a word.
            double end = 0;
            foreach ((double at, string what) in model.Voiced.Where(voiced => voiced.What != "|"))
            {
                Assert.True(end == 0 || at <= end, $"\"{what}\" comes {at - end:F2} s late");
                end = Math.Max(end, at) + s_policy.SecondsOf(what);
            }
        }

        [Fact]
        public void ASlowDeviceAsksEarlier()
        {
            var model = new Model { ClauseSeconds = 1.6, Thought = new[] { (0.1, "Hm") }, WholeAfter = 30 };
            string first = "That is an interesting question about apples and about oranges and about every other fruit there is,";
            model.Clauses.Enqueue((first, false));
            for (int i = 0; i < 40; i++) model.Clauses.Enqueue((" and so we look at it from every side of the whole wide world,", false));
            model.Rests.Enqueue(" and that is it.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Speak(model, reply, voice);

            double heard = 1.6 + s_policy.SecondsOf(first);
            Assert.InRange(heard - model.Asked[1].At, 1.25 * 1.6 + 0.2 - 0.03, 1.25 * 1.6 + 0.2 + 0.03);
        }

        [Fact]
        public void AConclusionIsNotSaidBeforeTheThoughtIsWhole()
        {
            var model = new Model { Thought = new[] { (0.2, "Count"), (3.0, " again") }, WholeAfter = 4.4 };
            string first = "Let us count the apples in the basket together,";
            model.Clauses.Enqueue((first, false));
            model.Clauses.Enqueue((" and there are seven of them in the basket,", false));
            model.Clauses.Enqueue((" think about that for a moment,", false));       // what the model makes of the filler
            for (int i = 0; i < 9; i++) model.Clauses.Enqueue((" the answer is seven,", false));
            model.Rests.Enqueue(" there are eight.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);

            Assert.Equal(first + " Let me think about that for a moment, there are eight.", Speak(model, reply, voice));
            Assert.Equal((1, 2), (reply.Fillers, reply.Unsaid));
            // The time is bought only once a silence would be heard, and from what the thought has come to since.
            (double at, _, string thought, _, _) = model.Asked.Single(asked => asked.Said == first + " Let me");
            Assert.InRange(0.4 + s_policy.SecondsOf(first) - at, s_policy.QuietSeconds - 0.03, s_policy.QuietSeconds + 0.03);
            Assert.Equal("Count", thought);
        }

        /// <summary>What is concluded from half a thought is a guess: it is said only where the thought is stuck or has no end, and whoever hears nothing
        /// for long is told that the reply goes on.</summary>
        [Theory]
        [InlineData(0, 30, " I'm still thinking. Bear with me. I need a little longer. I'm still thinking.")]
        [InlineData(0.04, 16, " I'm still thinking. Bear with me.")]
        [InlineData(0.01, 4, "")]
        public void AConclusionThatNoThoughtComesForIsSaidInTheEnd(double pace, double held, string told)
        {
            var model = new Model
            {
                Thought = pace == 0 ? new[] { (0.2, "Count") } : Enumerable.Range(1, 5000).Select(i => (i * pace, " so")).ToArray(), WholeAfter = 100,
            };
            model.Clauses.Enqueue(("Let us count the apples in the basket together,", false));
            model.Clauses.Enqueue((" and there are seven of them in the basket,", false));
            model.Clauses.Enqueue((" think.", false));
            for (int i = 0; i < 3; i++) model.Clauses.Enqueue((" and there are seven of them in the basket,", false));
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, mostTokens: 60);
            // Time is not bought twice in a row: the second wait is a silent one.
            Assert.StartsWith($"Let us count the apples in the basket together, Let me think.{told} and there are seven of them in the basket,", Speak(model, reply, voice));
            Assert.Equal(1, reply.Fillers);
            Assert.InRange(reply.HeldSeconds, held - 0.1, held + 0.1);
        }

        /// <summary>The thought that such a wait is for comes: nothing is guessed, and the rest is written from all of it.</summary>
        [Fact]
        public void AConclusionWaitsForALongThought()
        {
            var model = new Model { Thought = Enumerable.Range(1, 300).Select(i => (i * 0.07, "数")).ToArray(), WholeAfter = 21 };
            model.Clauses.Enqueue(("让我们一起数一数篮子里的苹果，", false));
            model.Clauses.Enqueue(("一共有七个苹果，", false));
            model.Clauses.Enqueue(("再看一遍。", false));
            model.Clauses.Enqueue(("一共有七个苹果，", false));
            model.Rests.Enqueue("一共八个。");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, likely: "zh");
            Assert.Equal("让我们一起数一数篮子里的苹果， 让我再看一遍。我还在想。请再等一下。一共八个。", Speak(model, reply, voice));
            Assert.Equal((1, 2), (reply.Fillers, reply.Unsaid));
        }

        /// <summary>Words that buy time are other words each time, and none that the reply has said already.</summary>
        [Fact]
        public void TimeIsNotBoughtWithWhatHasBeenSaid()
        {
            var model = new Model { Thought = new[] { (0.2, "Count") }, WholeAfter = 6 };
            model.Clauses.Enqueue(("Let me count the apples in there,", false));
            model.Clauses.Enqueue((" there are seven of them in the basket,", false));
            model.Clauses.Enqueue((" COUNT the apples.", false));
            model.Clauses.Enqueue((" look into the basket.", false));
            model.Clauses.Enqueue((" It is quite big and has a handle,", false));
            for (int i = 0; i < 9; i++) model.Clauses.Enqueue((" there are seven of them in the basket,", false));
            model.Rests.Enqueue(" and it holds eight.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            string all = Speak(model, reply, voice);
            Assert.True(all.StartsWith("Let me count the apples in there, Hold on, let me look into the basket. It is quite big and has a handle,", StringComparison.Ordinal), all);
            Assert.Equal(1, reply.Fillers);

            // The two ways to say so are used up: it waits.
            model = new Model { Thought = new[] { (0.2, "数") }, WholeAfter = 2.5 };
            model.Clauses.Enqueue(("让我数一数篮子里的苹果，", false));
            model.Clauses.Enqueue(("一共有七个苹果，", false));
            for (int i = 0; i < 2; i++) model.Clauses.Enqueue(("数一数。", false));
            model.Rests.Enqueue("一共八个。");
            reply = Reply(model, out voice, likely: "zh");
            Assert.Equal("让我数一数篮子里的苹果，一共八个。", Speak(model, reply, voice));
            Assert.Equal((0, 3), (reply.Fillers, reply.Unsaid));
        }

        [Fact]
        public void AWholeThoughtIsWrittenInOneGo()
        {
            var model = new Model { Thought = new[] { (0.0, "Easy") }, WholeAfter = 0.01 };
            model.Clauses.Enqueue(("Let us count the apples in the basket together,", false));
            model.Rests.Enqueue(" there| are| eight.| And| that| is all.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Assert.Equal("Let us count the apples in the basket together, there are eight. And that is all.", Speak(model, reply, voice));
            Assert.Equal(new[] { "clause", "rest" }, model.Asked.Select(asked => asked.Kind));
            Assert.Equal(1, reply.Clauses);
        }

        [Fact]
        public void AReplyThatIsOverBeforeItsThoughtWaitsAndLooksAgain()
        {
            var model = new Model { Thought = new[] { (0.2, "Yes") }, WholeAfter = 0.5 };
            model.Clauses.Enqueue(("Of course I can do that for you, gladly.", true));
            model.Rests.Enqueue("");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            // The clause ends at its comma: the model has not ended it there.
            Assert.Equal("Of course I can do that for you,", Speak(model, reply, voice));

            model = new Model { Thought = new[] { (0.05, "Yes") }, WholeAfter = 0.1 };
            model.Clauses.Enqueue(("Of course I can", true));
            model.Rests.Enqueue(" indeed.");
            reply = Reply(model, out voice);
            Assert.Equal("Of course I can indeed.", Speak(model, reply, voice));
            Assert.Equal(new[] { "clause", "rest" }, model.Asked.Select(asked => asked.Kind));
            Assert.True(model.Asked[1].Whole);
        }

        /// <summary>A reply that has said all it knows waits for its thought: in silence for a short one, whose end seldom adds anything; only one
        /// that has not concluded says that it goes on thinking, once the thought has become a long one.</summary>
        [Fact]
        public void AReplyThatIsOverLongBeforeItsThoughtBuysTimeOnceAndThenWaits()
        {
            var model = new Model { Thought = Enumerable.Range(1, 60).Select(i => (i * 0.05, " so")).ToArray(), WholeAfter = 3.5 };
            model.Clauses.Enqueue(("That could be", true));
            model.Rests.Enqueue(" done.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Assert.Equal("That could be done.", Speak(model, reply, voice));
            Assert.Equal(0, reply.Fillers);
            Assert.InRange(reply.HeldSeconds, 1, 3.5);

            (double, string)[] endless = Enumerable.Range(1, 1000).Select(i => (i * 0.05, " so")).ToArray();
            model = new Model { Thought = endless, WholeAfter = 60 };
            model.Clauses.Enqueue(("That could be", true));
            model.Clauses.Enqueue((" think.", true));
            model.Clauses.Enqueue((" It could be", true));
            model.Clauses.Enqueue(("", true));
            ThoughtfulReply waits = Reply(model, out voice);
            Assert.Equal("That could be Let me think. It could be", Speak(model, waits, voice));
            Assert.Equal(1, waits.Fillers);
            (double at, _, string thought, _, _) = model.Asked.Single(asked => asked.Said == "That could be Let me");
            Assert.InRange(thought.Split(' ').Length, 128, 130);

            // One that has concluded in the end waits in silence, as if it were over.
            model = new Model { Thought = endless, WholeAfter = 60 };
            model.Clauses.Enqueue(("That could be told by the colour of the whole basket,", false));
            model.Clauses.Enqueue((" and so the answer is no.", false));
            model.Clauses.Enqueue((" think.", false));
            for (int i = 0; i < 2; i++) model.Clauses.Enqueue((" So the answer is no.", true));
            for (int i = 0; i < 2; i++) model.Clauses.Enqueue(("", true));
            ThoughtfulReply concluded = Reply(model, out voice);
            Assert.Equal("That could be told by the colour of the whole basket, Let me think. I'm still thinking. Bear with me. I need a little longer. So the answer is no.",
                Speak(model, concluded, voice));
        }

        [Fact]
        public void AReplyThatStopsAfterItBoughtTimeGoesOn()
        {
            var model = new Model { Thought = new[] { (0.2, "Hm") }, WholeAfter = 2 };
            model.Clauses.Enqueue(("Let us count the apples in the basket,", false));
            model.Clauses.Enqueue((" there are seven of them in it,", false));
            model.Clauses.Enqueue((" think.", true));
            model.Rests.Enqueue("");
            model.Rests.Enqueue(" There are eight.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Assert.Equal("Let us count the apples in the basket, Let me think. There are eight.", Speak(model, reply, voice));
            Assert.Equal(new[] { "rest", "goes on" }, model.Asked.Select(asked => asked.Kind).TakeLast(2));

            // One that has said something ends where the model ends it.
            model = new Model { Thought = new[] { (0.2, "Hm") }, WholeAfter = 0.5 };
            model.Clauses.Enqueue(("You are very welcome, any time,", false));
            model.Rests.Enqueue("");
            reply = Reply(model, out voice);
            Assert.Equal("You are very welcome, any time,", Speak(model, reply, voice));

            // So does one that has asked for something instead of buying time.
            model = new Model { Thought = Enumerable.Range(1, 200).Select(i => (i * 0.03, " so")).ToArray(), WholeAfter = 7 };
            model.Clauses.Enqueue(("I cannot see a clock from here.", true));
            model.Clauses.Enqueue((" know where you are.", true));
            model.Clauses.Enqueue(("", true));
            model.Rests.Enqueue("");
            reply = Reply(model, out voice);
            Assert.Equal("I cannot see a clock from here. Let me know where you are.", Speak(model, reply, voice));
            Assert.Equal("rest", model.Asked[^1].Kind);
            Assert.Equal(1, reply.Fillers);
        }

        [Fact]
        public void NothingToSayWaitsForTheTurnToBeOverAndForAThought()
        {
            var released = new TaskCompletionSource();
            var model = new Model { Thought = new[] { (0.2, "They"), (3.0, " ask") }, WholeAfter = 9 };
            model.Clock.At(2.0, () => released.SetResult());
            model.Clauses.Enqueue(("", true));
            model.Clauses.Enqueue(("Well, what a question that is for a morning,", false));
            model.GoOnAndOn(40);
            model.Rests.Enqueue(" and that is it.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, released: released.Task);
            Assert.StartsWith("Well, what a question that is for a morning,", Speak(model, reply, voice));
            Assert.InRange(model.Asked[1].At, 2.0, 2.05);
            Assert.Equal("They", model.Asked[1].Thought);
        }

        [Fact]
        public void AReplyBegunBeforeTheTurnIsOverWaitsForItWithTheNextClause()
        {
            var released = new TaskCompletionSource();
            var model = new Model { Thought = new[] { (0.2, "They") }, WholeAfter = 40 };
            model.Clock.At(10, () => released.SetResult());
            string first = "That is an interesting question about apples,";
            model.Clauses.Enqueue((first, false));
            model.GoOnAndOn(40);
            model.Rests.Enqueue(" and that is it.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, released: released.Task);
            Speak(model, reply, voice);
            Assert.InRange(model.Asked[1].At, 10 + s_policy.SecondsOf(first) - s_policy.LeadSeconds - 0.03, 10 + s_policy.SecondsOf(first) - s_policy.LeadSeconds + 0.03);
        }

        [Fact]
        public void TheMostTokensCutIt()
        {
            var model = new Model { Thought = new[] { (0.2, "Hm") }, WholeAfter = 100 };
            model.GoOnAndOn(9);
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, mostTokens: 25);
            Speak(model, reply, voice);
            Assert.True(reply.WasCut);
            Assert.Equal(25, reply.Tokens);
            Assert.Equal(3, reply.Clauses);
        }

        /// <summary>A reply that is long enough ends its sentence, unless that goes on and on.</summary>
        [Theory]
        [InlineData(true, " and from that one.|")]
        [InlineData(false, " and from that one,|")]
        public void ALongReplyIsCutAfterASentence(bool ends, string half)
        {
            var model = new Model { Thought = new[] { (0.0, "Easy") }, WholeAfter = 0.01 };
            model.Clauses.Enqueue(("Let us measure the table in the room,", false));
            model.Rests.Enqueue(string.Concat(Enumerable.Repeat(" and so we have looked at it from this side,|" + half, 80)));
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, mostTokens: int.MaxValue);
            string said = Speak(model, reply, voice);
            Assert.True(reply.WasCut);
            Assert.InRange(said.Length, s_policy.MostCharacters + 1, s_policy.MostCharacters + 500);
            Assert.Equal(ends, said.EndsWith("that one.", StringComparison.Ordinal));
            Assert.Equal(ends, said.Length < s_policy.MostCharacters + 100);
        }

        [Fact]
        public void AReplyOfTooManyClausesIsCut()
        {
            var model = new Model { Thought = new[] { (0.2, "Hm") } };
            model.GoOnAndOn(200);
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, mostTokens: int.MaxValue);
            Speak(model, reply, voice);
            Assert.True(reply.WasCut);
            Assert.InRange(reply.Said.Length, 1000, s_policy.MostCharacters + 100);
        }

        [Fact]
        public void ChineseBuysTimeInChinese()
        {
            var model = new Model { Thought = new[] { (0.2, "数") }, WholeAfter = 9 };
            model.Clauses.Enqueue(("我们一起来数一数篮子里面的苹果，", false));
            model.Clauses.Enqueue(("篮子里面一共有七个红色的苹果，", false));
            model.Clauses.Enqueue(("再仔细想一想。", false));
            for (int i = 0; i < 20; i++) model.Clauses.Enqueue(("答案是七个，不是八个苹果，", false));
            model.Rests.Enqueue("一共是八个。");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, likely: null);
            Assert.StartsWith("我们一起来数一数篮子里面的苹果， 让我再仔细想一想。", Speak(model, reply, voice));
            Assert.Equal(0, model.LanguageAsked);
        }

        /// <summary>One that begins with a number, which it may not say yet, shows no language: somebody is asked for it, once.</summary>
        [Fact]
        public void AReplyThatBeginsWithANumberBuysTimeInTheUsersLanguage()
        {
            var model = new Model { Thought = new[] { (0.2, "数") }, WholeAfter = 6 };
            model.Clauses.Enqueue(("327", false));
            model.Clauses.Enqueue(("算一下。", false));
            for (int i = 0; i < 40; i++) model.Clauses.Enqueue(("15个，", false));
            model.Rests.Enqueue("一共是八个。");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, likely: "zh");
            Assert.StartsWith(" 让我算一下。", Speak(model, reply, voice));
            Assert.Equal(1, model.LanguageAsked);
        }

        [Fact]
        public void WhatIsSaidIsSpokenToItsEndBeforeAWaitAndAfterASentence()
        {
            var model = new Model { Thought = new[] { (0.2, "Hm") }, WholeAfter = 30 };
            string first = "That is an interesting question about apples and about oranges and about every fruit,";
            model.Clauses.Enqueue((first, false));
            model.Clauses.Enqueue((" and we look at it from every side.", false));
            model.GoOnAndOn(40);
            model.Rests.Enqueue(" and that is it.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Speak(model, reply, voice);
            string[] what = model.Voiced.Select(voiced => voiced.What).ToArray();
            Assert.Equal(new[] { first, "|", " and we look at it from every side.", "|" }, what.Take(4));
            Assert.Equal(0.4 + 0.02, model.Voiced[1].At, 1);
            Assert.DoesNotContain("||", string.Concat(what));

            // A clause that lasts no longer than the next one takes to write is not cut off from it.
            model = new Model { ClauseSeconds = 2, Thought = new[] { (0.2, "Hm") }, WholeAfter = 6 };
            model.Clauses.Enqueue(("So, let us look at it,", false));
            model.Clauses.Enqueue((" from this side and then from the other,", false));
            model.GoOnAndOn(9);
            model.Rests.Enqueue(" and that is it.");
            reply = Reply(model, out voice);
            Speak(model, reply, voice);
            Assert.Equal(new[] { "So, let us look at it,", " from this side and then from the other," }, model.Voiced.Select(voiced => voiced.What).Take(2));
        }

        [Fact]
        public void ARestIsSpokenSentenceBySentence()
        {
            var model = new Model { Thought = new[] { (0.0, "Easy") }, WholeAfter = 0.01 };
            model.Clauses.Enqueue(("Let us measure the table in the room,", false));
            model.Rests.Enqueue(" it is| 3|.|5| metres long|.| No|.| It is not| all that long|.|”| said Dr|.| Smith|.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice);
            Speak(model, reply, voice);
            // "3." is no end, and fewer than six words are no passage: a talker cannot tell how to say those.
            Assert.Equal("Let us measure the table in the room,| it is 3.5 metres long. No.| It is not all that long.”| said Dr. Smith.",
                string.Concat(model.Voiced.Select(voiced => voiced.What)));
        }

        // ================================================================ the listener's clock

        [Fact]
        public void SpeechIsHeardAsItComesOrFromTheRelease()
        {
            var clock = new Clock();
            bool waiting = true;
            var voice = new ReplyVoice(() => waiting, () => { }, _ => 5, null, clock);
            Assert.False(voice.IsAhead(0));
            Assert.Equal(0, voice.SecondsToHear);
            clock.Pass(3);
            voice.Say("some words");
            waiting = false;
            Assert.Equal(5, voice.SecondsToHear, 6);
            voice.Add(2);
            clock.Pass(1);
            // Two seconds of it are made, and about five it will be, also where the talker waits for more words to go on.
            Assert.Equal(4, voice.SecondsToHear, 6);
            Assert.Equal((true, false), (voice.IsAhead(0.9), voice.IsAhead(1.1)));
            waiting = true;
            Assert.Equal(4, voice.SecondsToHear, 6);
            Assert.True(voice.IsAhead(1.1));
            voice.EndPassage();
            Assert.Equal(1, voice.SecondsToHear, 6);
            clock.Pass(3);
            Assert.Equal(0, voice.SecondsToHear, 6);
            voice.Add(2);
            Assert.Equal(2, voice.SecondsToHear, 6);

            var released = new TaskCompletionSource();
            voice = new ReplyVoice(() => true, () => { }, _ => 5, released.Task, clock);
            voice.Say("some words");
            voice.EndPassage();
            voice.Add(2);
            clock.Pass(9);
            voice.Add(1);
            Assert.Equal(3, voice.SecondsToHear, 6);
            released.SetResult();
            clock.Pass(1);
            Assert.Equal((2.0, 0.0), (Math.Round(voice.SecondsToHear, 6), voice.SilentSeconds));
            clock.Pass(6);
            Assert.Equal((0.0, 4.0), (voice.SecondsToHear, Math.Round(voice.SilentSeconds, 6)));
            // What is to be said is no silence any more.
            voice.Say("some words");
            Assert.Equal((5.0, 0.0), (voice.SecondsToHear, voice.SilentSeconds));
        }

        // ================================================================ the thought

        [Fact]
        public void AThoughtIsReadByItsOwnTokens()
        {
            var thinking = new SpokenThinking();
            Assert.Equal((0, "", ""), (thinking.Now.Tokens.Count, thinking.Now.Text, thinking.Now.Rest));
            thinking.Add(1, "Two");
            thinking.Add(2, " and");
            thinking.Add(3, " two");
            Assert.Equal(("Two and two", "", false), (thinking.Now.Text, thinking.Now.Rest, thinking.Now.IsWhole));
            Assert.Equal(new[] { 1, 2, 3 }, thinking.Now.Tokens);

            // White space at the end is none of it yet, and one token has both.
            thinking.Add(4, ".\n\n");
            Assert.Equal(("Two and two.", "."), (thinking.Now.Text, thinking.Now.Rest));
            Assert.Equal(new[] { 1, 2, 3 }, thinking.Now.Tokens);
            // A token that ends inside a character has no text of its own; the two go together.
            thinking.Add(5, "");
            Assert.Equal("Two and two.", thinking.Now.Text);
            thinking.Add(6, "四");
            Assert.Equal(("Two and two.\n\n四", ""), (thinking.Now.Text, thinking.Now.Rest));
            Assert.Equal(new[] { 1, 2, 3, 4, 5, 6 }, thinking.Now.Tokens);
            Assert.Equal(6, thinking.Count);
            thinking.End();
            Assert.True(thinking.Now.IsWhole);
            Assert.Equal(new[] { 1, 2, 3, 4, 5, 6 }, thinking.Now.Tokens);
        }

        [Fact]
        public void AThoughtThatBeginsWithWhiteSpaceHasItsTokensAfterIt()
        {
            var thinking = new SpokenThinking();
            thinking.Add(1, "\n");
            thinking.Add(2, "So");
            thinking.Add(3, " it is");
            Assert.Equal(new[] { 2, 3 }, thinking.Now.Tokens);
            Assert.Equal("So it is", thinking.Now.Text);

            thinking = new SpokenThinking();
            thinking.Add(1, " So");
            thinking.Add(2, " it is");
            Assert.Empty(thinking.Now.Tokens);
            Assert.Equal("So it is", thinking.Now.Rest);
        }

        [Fact]
        public void AThoughtThatIsMadeToEndIsReadFromItsText()
        {
            var thinking = new SpokenThinking();
            thinking.Add(1, "Two");
            thinking.Add(2, " and ");
            thinking.End("\n\nThe answer is: 4");
            Assert.Equal("Two and\n\nThe answer is: 4", thinking.Now.Text);
            Assert.Equal(thinking.Now.Text, thinking.Now.Rest);
            Assert.Empty(thinking.Now.Tokens);
            Assert.True(thinking.Now.IsWhole);
            Assert.Equal(2, thinking.Count);
            thinking.Add(3, "more");
            Assert.Equal("Two and\n\nThe answer is: 4", thinking.Now.Text);
        }
    }
}
