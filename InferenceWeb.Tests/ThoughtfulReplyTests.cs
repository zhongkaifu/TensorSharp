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
            public readonly SpokenThinking Thinking = new();
            public double ClauseSeconds = 0.4;
            public double? ThoughtBegan;

            /// <summary>The thought's words, and when each comes, in seconds after it was begun.</summary>
            public (double After, string Text)[] Thought = { };
            public double WholeAfter = double.PositiveInfinity;

            public SpokenThinking Think()
            {
                Assert.Null(ThoughtBegan);
                double now = Clock.Seconds;
                ThoughtBegan = now;
                int token = 100;
                foreach ((double after, string text) in Thought) Clock.At(now + after, () => Thinking.Add(token++, text));
                if (WholeAfter < double.PositiveInfinity) Clock.At(now + WholeAfter, () => Thinking.End());
                return Thinking;
            }

            /// <summary>The pieces of what comes next ("one| two") at once, or so many seconds apart.</summary>
            public double PieceSeconds;

            /// <summary>What every clause is once those are used up.</summary>
            public string Else;

            public async IAsyncEnumerable<WrittenWords> WriteAsync(SpokenThought thought, string said, bool mustGoOn, int mostTokens,
                [EnumeratorCancellation] CancellationToken cancellationToken)
            {
                Asked.Add((Clock.Seconds, !thought.IsWhole ? "clause" : mustGoOn ? "goes on" : "rest", thought.Text, thought.IsWhole, said));
                Clock.Pass(ClauseSeconds);
                await Task.CompletedTask;
                (string text, bool ended) = thought.IsWhole ? (Rests.Dequeue(), true) : Clauses.Count == 0 && Else != null ? (Else, false) : Clauses.Dequeue();
                string[] pieces = text.Split('|', StringSplitOptions.RemoveEmptyEntries);
                for (int i = 0; i < pieces.Length; i++)
                {
                    if (i > 0) Clock.Pass(PieceSeconds);
                    yield return new WrittenWords(pieces[i], thought.IsWhole || pieces.Length > 1 ? 1 : Math.Min(mostTokens, 10), false);
                }
                if (ended) yield return new WrittenWords("", 0, true);
            }
        }

        private static ThoughtfulReply Reply(Model model, out ReplyVoice voice, string said = null, Task released = null, int mostTokens = 1000, string likely = "en")
        {
            voice = new ReplyVoice(() => true, () => model.Voiced.Add((model.Clock.Seconds, "|")), s_policy.SecondsOf, released, model.Clock);
            return new ThoughtfulReply(s_policy, model, voice, said, released, text => text.Any(c => c > 0x2E80) ? "zh" : text.Any(char.IsLetter) ? "en" : null, likely, mostTokens,
                model.Clock);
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
            for (int i = 0; i < 40; i++) model.Clauses.Enqueue((" and so we look at it from every side,", false));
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
        [InlineData(0, 30, " I'm still thinking. Bear with me.")]
        [InlineData(0.04, 16, " I'm still thinking.")]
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
            Assert.Equal("让我们一起数一数篮子里的苹果， 让我再看一遍。我还在想。一共八个。", Speak(model, reply, voice));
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
            Assert.Equal("That could be told by the colour of the whole basket, Let me think. I'm still thinking. Bear with me. So the answer is no.",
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
            model.Clauses.Enqueue(("Well, what a question that is for a Monday,", false));
            for (int i = 0; i < 40; i++) model.Clauses.Enqueue((" and so we look at it from every side,", false));
            model.Rests.Enqueue(" and that is it.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, released: released.Task);
            Assert.StartsWith("Well, what a question that is for a Monday,", Speak(model, reply, voice));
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
            for (int i = 0; i < 40; i++) model.Clauses.Enqueue((" and so we look at it from every side,", false));
            model.Rests.Enqueue(" and that is it.");
            ThoughtfulReply reply = Reply(model, out ReplyVoice voice, released: released.Task);
            Speak(model, reply, voice);
            Assert.InRange(model.Asked[1].At, 10 + s_policy.SecondsOf(first) - s_policy.LeadSeconds - 0.03, 10 + s_policy.SecondsOf(first) - s_policy.LeadSeconds + 0.03);
        }

        [Fact]
        public void TheMostTokensCutIt()
        {
            var model = new Model { Thought = new[] { (0.2, "Hm") }, WholeAfter = 100 };
            for (int i = 0; i < 9; i++) model.Clauses.Enqueue(("and so we look at it from every side,", false));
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
            var model = new Model { Thought = new[] { (0.2, "Hm") }, Else = " and so we look at it," };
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
        }

        [Fact]
        public void WhatIsSaidIsSpokenToItsEndBeforeAWaitAndAfterASentence()
        {
            var model = new Model { Thought = new[] { (0.2, "Hm") }, WholeAfter = 30 };
            string first = "That is an interesting question about apples and about oranges and about every fruit,";
            model.Clauses.Enqueue((first, false));
            model.Clauses.Enqueue((" and we look at it from every side.", false));
            for (int i = 0; i < 40; i++) model.Clauses.Enqueue((" and so we look at it from every side,", false));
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
            for (int i = 0; i < 9; i++) model.Clauses.Enqueue((" and so we look at it from every side,", false));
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
            Assert.Equal(2, voice.SecondsToHear, 6);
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
