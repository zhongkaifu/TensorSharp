// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Text.Json;
using System.Text;
using TensorSharp.Models;
using TensorSharp.Models.Audio;
using TensorSharp.Runtime;
using TensorSharp.Server.Realtime;

namespace InferenceWeb.Tests;

/// <summary>
/// The engine of a live conversation without a model or a wire: the user's audio comes in as it is recorded, the model's answers
/// are the test's, and what the client is told is compared. Times are those of the audio; nothing sleeps.
/// </summary>
public sealed class RealtimeSessionTests
{
    private const string Counting = "One, two, three, four, five, six, seven, eight.";

    // What a turn of the user's is told as, and what a spoken reply is.
    private static readonly string[] s_turn = { "SpeechStarted", "SpeechStopped", "AudioCommitted", "ItemAdded", "ItemDone" };

    private static readonly string[] s_spoken =
    {
        "ResponseCreated", "OutputItemAdded", "ItemAdded", "PartAdded", "TextDelta", "AudioDelta", "AudioDone", "TextDone", "PartDone", "OutputItemDone", "ItemDone",
        "ResponseDone",
    };

    private static RealtimeTalk Judged(RealtimeSessionOptions options = null, bool hears = false)
        => new(options, new ScriptedRealtimeModel { TurnPolicy = ScriptedRealtimeModel.Judge, HearsItsReplies = hears });

    private static RealtimeSessionOptions Manual => new() { TurnDetection = null };

    private static RealtimeItem Typed(string text, string id = null)
        => new() { Id = id, Role = "user", Content = new[] { new RealtimeContent(RealtimeContentKind.InputText) { Text = text } } };

    private static string TextOf(RealtimeResponse response) => response.Output.Single(item => item.Kind == RealtimeItemKind.Message).Content.Single().Text;

    // ================================================================ what stays on the disk

    /// <summary>The clips of a call go with it, and where its host was killed, when a host starts the next time. Not those of a host that is running, whatever its version.</summary>
    [Fact]
    public async Task WhatWasSaidDoesNotStayOnTheDisk()
    {
        static string Left(string owner, int days = 0)
        {
            string directory = Directory.CreateTempSubdirectory("tensorsharp-realtime-").FullName;
            File.WriteAllText(Path.Combine(directory, "1.wav"), "a word");
            if (owner != null) File.WriteAllText(Path.Combine(directory, ".owner"), owner);
            Directory.SetLastWriteTimeUtc(directory, DateTime.UtcNow.AddDays(-days));
            return directory;
        }
        static HashSet<string> Directories() => Directory.GetDirectories(Path.GetTempPath(), "tensorsharp-realtime-*").ToHashSet();

        string killed = Left(owner: $"{Environment.ProcessId}\n{DateTime.UtcNow.AddDays(-3).Ticks}\n"), old = Left(owner: null, days: 2), young = Left(owner: null);
        try
        {
            HashSet<string> before = Directories();
            string running;
            await using (var talk = new RealtimeTalk())
            {
                await talk.Pause(0.5);
                await talk.Speak(1.0);
                await talk.Pause(0.7);
                await talk.Model.NextReply();
                running = Assert.Single(Directories().Except(before), directory => File.Exists(Path.Combine(directory, "1.wav")));
                TensorSharp.Server.Realtime.RealtimeSession.SweepOrphans(Microsoft.Extensions.Logging.Abstractions.NullLogger.Instance);
                Assert.True(File.Exists(Path.Combine(running, "1.wav")));
            }
            Assert.False(Directory.Exists(running));
            Assert.False(Directory.Exists(killed));
            Assert.False(Directory.Exists(old));
            Assert.True(Directory.Exists(young));
        }
        finally
        {
            foreach (string directory in new[] { killed, old, young }) if (Directory.Exists(directory)) Directory.Delete(directory, recursive: true);
        }
    }

    // ================================================================ a turn and its answer

    [Fact]
    public async Task ATurnThatSilenceEndsIsAnswered()
    {
        await using var talk = new RealtimeTalk();
        await talk.Pause(0.5);
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Hello ").Speak(0.5).Say("there. ").Speak(0.5).End(prompt: 120, reused: 50, tokens: 9, frames: 13);
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;

        Assert.Equal(new[] { "SessionChanged" }.Concat(s_turn).Concat(new[]
        {
            "ResponseCreated", "OutputItemAdded", "ItemAdded", "PartAdded", "TextDelta", "AudioDelta", "TextDelta", "AudioDelta", "AudioDone", "TextDone",
            "PartDone", "OutputItemDone", "ItemDone", "ResponseDone",
        }), talk.Kinds());

        // The turn has 0.4 s from before the speech was known for it, and ends with the silence that ended it.
        var started = talk.Told.OfType<RealtimeSpeechStarted>().Single();
        var stopped = talk.Told.OfType<RealtimeSpeechStopped>().Single();
        Assert.InRange(started.AudioStartMs, 180, 240);
        Assert.InRange(stopped.AudioEndMs, 1980, 2040);
        Assert.Equal(new[] { "user <1.4s>" }, reply.Heard);

        // One id for the turn from its first sound on, and one for the reply's message.
        string question = started.ItemId;
        Assert.Equal(question, stopped.ItemId);
        Assert.Equal((null, question), Assert.Single(talk.Told.OfType<RealtimeAudioCommitted>().Select(e => (e.PreviousItemId, e.ItemId))));
        RealtimeItemAdded[] added = talk.Told.OfType<RealtimeItemAdded>().ToArray();
        Assert.Equal(new[] { (null, question, "user"), (question, added[1].Item.Id, "assistant") }, added.Select(e => (e.PreviousItemId, e.Item.Id, e.Item.Role)));
        Assert.Equal(RealtimeItemStatus.InProgress, added[1].Item.Status);
        Assert.Empty(added[1].Item.Content);

        Assert.Equal(new[] { "Hello", " there." }, talk.Told.OfType<RealtimeTextDelta>().Select(e => e.Delta));
        Assert.All(talk.Told.OfType<RealtimeTextDelta>(), e => Assert.True(e.Speech));
        Assert.Equal("Hello there.", talk.Told.OfType<RealtimeTextDone>().Single().Text);
        Assert.Equal(24000 * 2, talk.Told.OfType<RealtimeAudioDelta>().Sum(e => e.Audio.Length));
        Assert.All(talk.Told.OfType<RealtimeAudioDelta>(), e => Assert.Equal((done.Id, 0, added[1].Item.Id), (e.ResponseId, e.OutputIndex, e.ItemId)));

        Assert.Equal(RealtimeResponseStatus.Completed, done.Status);
        Assert.Equal(new RealtimeUsage(120, 50, 9, 13), done.Usage);
        Assert.Equal("one", done.Voice);
        Assert.NotNull(done.ConversationId);
        RealtimeItem message = Assert.Single(done.Output);
        Assert.Equal((RealtimeItemStatus.Completed, "Hello there."), (message.Status, message.Content.Single().Text));
        Assert.Equal(RealtimeContentKind.OutputAudio, message.Content.Single().Kind);
        Assert.False(talk.Model.AskedForReply);
        Assert.False(talk.Model.AskedAboutTurn);
    }

    [Fact]
    public async Task TheNextTurnIsAnsweredFromTheWholeConversation()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Instructions = "Be brief.", Voice = "two", MaxOutputTokens = 50 });
        RealtimeResponse first = await talk.Exchange("Four seasons.", spoken: 0.5);
        Assert.Equal(("two", 50), (first.Voice, first.MaxOutputTokens));
        talk.Wait(5);
        await talk.Speak(0.6);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        // The microphone was off between the turns: the second turn's audio begins with the end of the pause before.
        Assert.Equal(new[] { "system: Be brief.", "user <1.1s>", "assistant: Four seasons.", "user <0.9s>" }, reply.Heard);
        Assert.True(reply.Request.Speaks);
        Assert.Equal(("two", 50, null, "en", null), (reply.Request.Voice, reply.Request.MaxTokens, reply.Request.Language, reply.Request.LikelyLanguage, reply.Request.Said));
        Assert.Equal("Four seasons.", reply.Request.LastReply);
    }

    [Fact]
    public async Task AModelThatHearsItsRepliesIsGivenTheirSound()
    {
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { HearsItsReplies = true });
        await talk.Exchange("Four seasons.", spoken: 1.5);
        talk.Wait(5);
        await talk.Speak(0.6);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal(new[] { "user <1.1s>", "assistant <1.5s>", "user <0.9s>" }, reply.Heard);
        // Its words, which that does not show.
        Assert.Equal("Four seasons.", reply.Request.LastReply);
    }

    /// <summary>A short reply seldom tells which language the conversation is in.</summary>
    [Fact]
    public async Task TheLastReplyIsTheOneThatTellsTheLanguage()
    {
        await using var talk = new RealtimeTalk(Manual);
        foreach (string said in new[] { "You have four seasons.", "Paris.", "四个。", "Seven." })
        {
            talk.Session.CreateItem(Typed("And?"));
            talk.Session.CreateResponse(null);
            ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
            Assert.Equal(said switch { "Paris." or "四个。" => "You have four seasons.", "Seven." => "四个。", _ => null }, reply.Request.LastReply);
            reply.Say(said).End();
            await talk.Next<RealtimeResponseDone>();
        }
    }

    [Fact]
    public async Task ATextSessionIsAnsweredInText()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Speaks = false });
        RealtimeResponse done = await talk.Exchange("  Four seasons.");
        Assert.Equal(new[] { "SessionChanged" }.Concat(s_turn).Concat(new[]
        {
            "ResponseCreated", "OutputItemAdded", "ItemAdded", "PartAdded", "TextDelta", "TextDone", "PartDone", "OutputItemDone", "ItemDone", "ResponseDone",
        }), talk.Kinds());
        Assert.Equal((RealtimeContentKind.OutputText, "Four seasons."), (done.Output.Single().Content.Single().Kind, TextOf(done)));
        Assert.Null(done.Voice);
        Assert.All(talk.Told.OfType<RealtimeTextDelta>(), e => Assert.False(e.Speech));
    }

    [Fact]
    public async Task AReplyThatTheTokenLimitEndsIsIncomplete()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        (await talk.Model.NextReply()).Say("Once upon a").End("max_tokens");
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal((RealtimeResponseStatus.Incomplete, RealtimeItemStatus.Incomplete), (done.Status, done.Output.Single().Status));
        Assert.NotNull(done.Usage);
    }

    [Fact]
    public async Task AReplyThatBreaksIsToldAsFailedAndTheConversationGoesOn()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        (await talk.Model.NextReply()).Say("Once upon").Break(new InvalidOperationException("no more memory"));
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal((RealtimeResponseStatus.Failed, "no more memory"), (done.Status, done.Error));
        Assert.Equal("Once upon", TextOf(done));
        Assert.Null(done.Usage);
        talk.Wait(5);
        Assert.Equal(RealtimeResponseStatus.Completed, (await talk.Exchange("Again.")).Status);

        // What an exception of the server's own says is not for the client.
        talk.Wait(5);
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        (await talk.Model.NextReply()).Break(new IOException("/home/me/secret"));
        done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal(RealtimeResponseStatus.Failed, done.Status);
        Assert.DoesNotContain("secret", done.Error);
    }

    // ================================================================ a reply begun ahead of the end

    [Fact]
    public async Task AReplyBegunInAPauseThatIsNotTheEndIsNeverTold()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(0.8);
        await talk.Pause(0.2);
        ScriptedRealtimeModel.Reply early = await talk.Model.NextReply();
        early.Say("Too early.").Speak(0.3);
        await talk.Speak(0.8);
        Assert.True(early.Stop.IsCancellationRequested);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal(new[] { "user <1.9s>" }, reply.Heard);
        reply.Say("Now.").Speak(0.3).End();
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal("Now.", TextOf(done));
        Assert.Equal(new[] { "SessionChanged" }.Concat(s_turn).Concat(s_spoken), talk.Kinds());
    }

    [Fact]
    public async Task WhatWasMadeAheadIsToldOnceTheTurnIsOver()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(0.8);
        await talk.Pause(0.2);
        (await talk.Model.NextReply()).Say("All said.").Speak(0.3).End();
        await talk.Pause(0.2);
        Assert.Equal(new[] { "SessionChanged", "SpeechStarted" }, talk.Kinds());
        await talk.Pause(0.3);
        Assert.Equal("All said.", TextOf((await talk.Next<RealtimeResponseDone>()).Response));
        Assert.Equal(new[] { "SessionChanged" }.Concat(s_turn).Concat(s_spoken), talk.Kinds());
        Assert.False(talk.Model.AskedForReply);
    }

    /// <summary>Whether or not a reply begun in a pause has already been made when the user goes on: its sound is kept no longer.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AReplyThatIsDroppedLeavesNoClip(bool made)
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(0.8);
        await talk.Pause(0.2);
        ScriptedRealtimeModel.Reply early = await talk.Model.NextReply();
        string clip = early.Request.History.Single().AudioPaths.Single();
        Assert.True(File.Exists(clip));
        early.Say("Too early.");
        if (made)
        {
            early.End();
            await early.Taken();
        }
        await talk.Speak(0.4);
        await early.Taken();
        await talk.Settle();
        Assert.False(File.Exists(clip));
        Assert.Equal(new[] { clip }, talk.Model.Forgotten);
        await talk.Pause(0.7);
        (await talk.Model.NextReply()).Say("Now.").End();
        await talk.Next<RealtimeResponseDone>();
        Assert.Single(talk.Model.Forgotten);
    }

    [Fact]
    public async Task ABurstOfNoiseIsNoTurnAndAShortWordGetsItsReplyWhenItIsOver()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(0.06);
        await talk.Pause(1.0);
        Assert.Equal(new[] { "SessionChanged" }, talk.Kinds());
        // Too short to begin a reply before the turn is over.
        await talk.Speak(0.2);
        await talk.Pause(0.4);
        Assert.False(talk.Model.AskedForReply);
        await talk.Pause(0.2);
        await talk.Next<RealtimeSpeechStopped>();
        await talk.Model.NextReply();
    }

    // ================================================================ the model judges the turn

    [Fact]
    public async Task TheModelSaysWhenTheTurnIsOver()
    {
        await using RealtimeTalk talk = Judged();
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Question first = await talk.Model.NextQuestion();
        Assert.Equal((null, null), (first.LastReply, first.Language));
        Assert.InRange(first.Seconds, 1.18, 1.24);
        first.Answer(0.5f);
        await talk.Noted("is finished with P=0.50");
        Assert.Empty(talk.Told.OfType<RealtimeSpeechStopped>());
        await talk.Pause(0.2);
        ScriptedRealtimeModel.Question second = await talk.Model.NextQuestion();
        Assert.InRange(second.Seconds, 1.38, 1.44);
        // Not enough for the first question, but for this one.
        second.Answer(0.7f);
        Assert.InRange((await talk.Next<RealtimeSpeechStopped>()).AudioEndMs, 1400, 1480);
        (await talk.Model.NextReply()).Say("A joke, then.").End();
        await talk.Next<RealtimeResponseDone>();

        talk.Wait(5);
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Question third = await talk.Model.NextQuestion();
        Assert.Equal(("A joke, then.", "en"), (third.LastReply, third.Language));
    }

    /// <summary>Who speaks in several sentences pauses after a whole one, and goes on: however sure the model is, more silence must tell.</summary>
    [Fact]
    public async Task ALongTurnIsOverOnlyAfterMoreSilence()
    {
        double lasted = 0;
        SpokenTurnPolicy policy = ScriptedRealtimeModel.Judge with { LeastSilence = (seconds, _) => (lasted = seconds) >= 1.95 ? 0.7 : 0 };
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { TurnPolicy = policy });
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.95f);
        await talk.Next<RealtimeSpeechStopped>();
        await talk.Settle();
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.True(reply.Request.Released.IsCompleted);
        Assert.InRange(lasted, 0.98, 1.02);
        reply.Say("Yes.").End();
        await talk.Next<RealtimeResponseDone>();

        talk.Wait(5);
        await talk.Speak(2.0);
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Reply early = await talk.Model.NextReply();
        early.Say("Too early.").Speak(0.3);
        (await talk.Model.NextQuestion()).Answer(0.95f);
        await talk.Noted("is finished with P=0.95");
        await talk.Pause(0.2);
        Assert.Single(talk.Told.OfType<RealtimeSpeechStopped>());
        Assert.False(early.Request.Released.IsCompleted);
        Assert.InRange(lasted, 1.98, 2.02);
        // The user goes on: nobody has heard a word, and the next pause is judged anew.
        await talk.Speak(0.5);
        Assert.True(early.Stop.IsCancellationRequested);
        await talk.Pause(0.26);
        reply = await talk.Model.NextReply();
        reply.Say("Now.").Speak(0.3).End();
        (await talk.Model.NextQuestion()).Answer(0.94f);
        await talk.Noted("is finished with P=0.94");
        Assert.False(reply.Request.Released.IsCompleted);
        await talk.Pause(0.5);
        Assert.Equal(2, talk.Told.OfType<RealtimeSpeechStopped>().Count());
        Assert.True(reply.Request.Released.IsCompleted);
        Assert.Equal("Now.", TextOf((await talk.Next<RealtimeResponseDone>()).Response));
        // Nothing was asked while the end was only waited for.
        Assert.False(talk.Model.AskedAboutTurn);

        // An answer that comes later than that ends it at once.
        talk.Wait(5);
        await talk.Speak(2.0);
        await talk.Pause(0.8);
        ScriptedRealtimeModel.Reply late = await talk.Model.NextReply();
        (await talk.Model.NextQuestion()).Answer(0.95f);
        await talk.Noted("is finished with P=0.95");
        await talk.Next<RealtimeSpeechStopped>();
        Assert.True(late.Request.Released.IsCompleted);
    }

    private static RealtimeTalk AskedWithReply() => new(model: new ScriptedRealtimeModel { TurnPolicy = ScriptedRealtimeModel.Judge with { AsksWithReply = true } });

    /// <summary>A model that reads the conversation once for the question and the reply is asked as soon as the reply is begun. Its answer counts from
    /// the first check on.</summary>
    [Fact]
    public async Task TheFirstQuestionComesWithTheReply()
    {
        await using RealtimeTalk talk = AskedWithReply();
        await talk.Speak(1.0);
        await talk.Pause(0.14);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        ScriptedRealtimeModel.Question question = await talk.Model.NextQuestion();
        Assert.Same(reply.Request, question.Within);
        Assert.InRange(question.Seconds, 1.08, 1.16);
        question.Answer(0.95f);
        await talk.Noted("is finished with P=0.95");
        Assert.Empty(talk.Told.OfType<RealtimeSpeechStopped>());
        Assert.False(reply.Request.Released.IsCompleted);
        await talk.Pause(0.1);
        Assert.InRange(talk.Told.OfType<RealtimeSpeechStopped>().Single().AudioEndMs, 1180, 1240);
        Assert.True(reply.Request.Released.IsCompleted);
        reply.Say("Yes.").End();
        await talk.Next<RealtimeResponseDone>();
        Assert.False(talk.Model.AskedAboutTurn);
        // The next turn's stands in the conversation that has this one.
        talk.Wait(5);
        await talk.Speak(1.0);
        await talk.Pause(0.14);
        question = await talk.Model.NextQuestion();
        Assert.Equal(new[] { "user", "assistant", "user" }, question.Within.History.Select(message => message.Role));
    }

    /// <summary>What the model was not sure enough of for the first check is enough for a later one; meanwhile it is asked again about more of the
    /// silence, unless its answers take long.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AnAnswerCountsForTheRestOfThePause(bool slowly)
    {
        await using RealtimeTalk talk = AskedWithReply();
        await talk.Speak(1.0);
        await talk.Pause(0.14);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        ScriptedRealtimeModel.Question question = await talk.Model.NextQuestion();
        if (slowly) await talk.Pause(0.26);
        question.Answer(0.4f);
        await talk.Noted("is finished with P=0.40");
        await talk.Pause(slowly ? 0.1 : 0.32);
        Assert.Empty(talk.Told.OfType<RealtimeSpeechStopped>());
        if (slowly)
        {
            Assert.False(talk.Model.AskedAboutTurn);
        }
        else
        {
            // Two checks have passed: one question about all of the silence, within the same conversation. It is no surer.
            question = await talk.Model.NextQuestion();
            Assert.InRange(question.Seconds, 1.38, 1.5);
            Assert.Same(reply.Request, question.Within);
            question.Answer(0.35f);
            await talk.Noted("is finished with P=0.35");
            Assert.False(talk.Model.AskedAboutTurn);
        }
        await talk.Pause(0.4);
        Assert.InRange(talk.Told.OfType<RealtimeSpeechStopped>().Single().AudioEndMs, 1780, 1840);
        Assert.True(reply.Request.Released.IsCompleted);
        Assert.False(reply.Stop.IsCancellationRequested);
        // A new pause begins without an answer.
        reply.Say("Yes.").End();
        await talk.Next<RealtimeResponseDone>();
        talk.Wait(5);
        await talk.Speak(1.0);
        await talk.Pause(0.14);
        (await talk.Model.NextQuestion()).Answer(0.4f);
        await talk.Noted("is finished with P=0.40");
        await talk.Speak(0.5);
        await talk.Pause(0.14);
        question = await talk.Model.NextQuestion();
        await talk.Pause(0.9);
        Assert.Single(talk.Told.OfType<RealtimeSpeechStopped>());
        Assert.False(question.Stop.IsCancellationRequested);
    }

    /// <summary>What may only be a hum along to the reply it cut is asked about in the longer question, which can say so.</summary>
    [Fact]
    public async Task WhatMayBeAHumIsAskedAboutByItself()
    {
        await using RealtimeTalk talk = AskedWithReply();
        await talk.Speak(1.0);
        await talk.Pause(0.14);
        (await talk.Model.NextQuestion()).Answer(0.95f);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        await talk.Noted("is finished with P=0.95");
        await talk.Pause(0.16);
        reply.Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(2.54);
        await talk.Speak(0.36);
        await talk.Pause(0.16);
        await talk.Model.NextReply();
        Assert.False(talk.Model.AskedAboutTurn);
        await talk.Pause(0.1);
        ScriptedRealtimeModel.Question question = await talk.Model.NextQuestion();
        Assert.Null(question.Within);
        question.Answer(0.1f, backchannel: 0.8f);
        await talk.Noted("only hummed");
        // Who goes on for longer than anybody hums has a turn like any other.
        ScriptedRealtimeModel.Reply rest = await talk.Model.NextReply();
        rest.Say(", five.").Speak(3);
        await talk.Next<RealtimeAudioDelta>(e => e.ResponseId != null);
        await talk.Pause(1.0);
        await talk.Speak(1.6);
        await talk.Pause(0.14);
        Assert.NotNull((await talk.Model.NextQuestion()).Within);
    }

    /// <summary>What the next turn follows is read before it comes: the prompt, then the conversation after each reply, as the user heard it.</summary>
    [Fact]
    public async Task TheConversationIsReadAheadOfTheNextTurn()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Instructions = "Be brief." }, new ScriptedRealtimeModel { ReadsAhead = true });
        Assert.Equal(new[] { "system: Be brief." }, await talk.ReadAhead());
        talk.Session.Update(options => options with { Voice = "two" });
        talk.Session.Update(options => options with { Instructions = "Be kind." });
        Assert.Equal(new[] { "system: Be kind." }, await talk.ReadAhead());
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.False(talk.Model.AskedToReadAhead);
        reply.Say(Counting).Speak(4).End();
        await talk.Next<RealtimeResponseDone>();
        Assert.Equal(new[] { "system: Be kind.", "user <1.1s>", "assistant: " + Counting }, await talk.Model.NextReadAhead());
        await talk.Pause(2.54);
        await talk.Speak(0.8);
        Assert.Equal(new[] { "system: Be kind.", "user <1.1s>", "assistant: One, two, three, four, five [cut]" }, await talk.Model.NextReadAhead());
        // The client knows better what of it was heard.
        string cut = talk.Told.OfType<RealtimeItemAdded>().Last(e => e.Item.Role == "assistant").Item.Id;
        talk.Session.TruncateItem(cut, 1500);
        Assert.Equal(new[] { "system: Be kind.", "user <1.1s>", "assistant: One, two, three, [cut]" }, await talk.Model.NextReadAhead());
        talk.Session.TruncateItem(cut, 1500);
        await talk.Session.CaughtUpAsync();
        Assert.False(talk.Model.AskedToReadAhead);
        await talk.Pause(0.6);
        Assert.Equal(4, (await talk.Model.NextReply()).Heard.Length);
        Assert.False(talk.Model.AskedToReadAhead);
    }

    [Fact]
    public async Task WhatCouldNotBeReadAheadIsReadTheNextTime()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Instructions = "Be brief." }, new ScriptedRealtimeModel { ReadsAhead = true, FailsToReadAhead = true });
        Assert.Equal(new[] { "system: Be brief." }, await talk.ReadAhead());
        await talk.Noted("could not be read ahead");
        talk.Model.FailsToReadAhead = false;
        talk.Session.Update(options => options with { Voice = "two" });
        Assert.Equal(new[] { "system: Be brief." }, await talk.ReadAhead());
        talk.Session.Update(options => options with { Voice = "one" });
        await talk.Settle();
        talk.Wait(0.5);
        await talk.Settle();
        Assert.False(talk.Model.AskedToReadAhead);
    }

    /// <summary>A client begins with its options, and the items of an earlier conversation: that is read, and nothing that it tells better a moment later.</summary>
    [Fact]
    public async Task WhatAClientBeginsWithIsReadInOneGo()
    {
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { ReadsAhead = true });
        await talk.Settle();
        talk.Wait(0.4);
        talk.Session.Update(options => options with { Instructions = "Be kind." });
        await talk.Settle();
        for (int i = 0; i < 3; i++)
        {
            talk.Wait(0.09);
            talk.Session.CreateItem(Typed($"Hello {i}"));
            await talk.Settle();
            Assert.False(talk.Model.AskedToReadAhead);
        }
        talk.Wait(0.1);
        Assert.Equal(new[] { "system: Be kind.", "user: Hello 0", "user: Hello 1", "user: Hello 2" }, await talk.Model.NextReadAhead());
        // Who speaks sooner is waited for no longer.
        talk.Session.Update(options => options with { Instructions = "Be brief." });
        await talk.Settle();
        talk.Session.AppendAudio(talk.Encoded(0.3, 0.3f));
        Assert.Equal("system: Be brief.", (await talk.Model.NextReadAhead())[0]);
        await talk.Settle();
        talk.Wait(0.5);
        await talk.Settle();
        Assert.False(talk.Model.AskedToReadAhead);
    }

    [Fact]
    public async Task SpeakingOnWithdrawsTheQuestion()
    {
        await using RealtimeTalk talk = Judged();
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Question first = await talk.Model.NextQuestion();
        await talk.Speak(0.5);
        Assert.True(first.Stop.IsCancellationRequested);
        // The next pause has its own questions, from the first on.
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Question second = await talk.Model.NextQuestion();
        Assert.InRange(second.Seconds, 1.9, 2.0);
        second.Answer(0.95f);
        await talk.Next<RealtimeSpeechStopped>();
        Assert.Single(talk.Told.OfType<RealtimeSpeechStarted>());
    }

    [Fact]
    public async Task SilenceEndsATurnThatTheModelTakesForUnfinishedOrCannotJudge()
    {
        await using RealtimeTalk talk = Judged();
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.1f);
        await talk.Noted("is finished with P=0.10");
        await talk.Pause(0.2);
        (await talk.Model.NextQuestion()).Answered.SetException(new InvalidOperationException("the ear is off"));
        await talk.Noted("could not be asked about the user's turn: the ear is off");
        await talk.Pause(0.4);
        (await talk.Model.NextQuestion()).Answer(0.2f);
        await talk.Noted("is finished with P=0.20");
        await talk.Pause(0.24);
        Assert.Empty(talk.Told.OfType<RealtimeSpeechStopped>());
        await talk.Pause(0.2);
        Assert.InRange(talk.Told.OfType<RealtimeSpeechStopped>().Single().AudioEndMs, 2180, 2260);
    }

    /// <summary>Who went on after a pause that had seemed the end of their turn pauses so long again: it must be a longer one the next time.</summary>
    [Fact]
    public async Task APauseThatWasNotTheEndMakesTheNextOneLonger()
    {
        double mistaken = -1;
        SpokenTurnPolicy policy = ScriptedRealtimeModel.Judge with { LeastSilence = (_, pause) => 1.5 * (mistaken = pause) };
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { TurnPolicy = policy });
        async Task Finish(float sure, double pause, int turns)
        {
            await talk.Pause(0.26);
            (await talk.Model.NextQuestion()).Answer(sure);
            await talk.Noted($"is finished with P={sure:F2}");
            await talk.Pause(pause - 0.26);
            Assert.Equal(turns, talk.Told.OfType<RealtimeSpeechStopped>().Count());
        }
        await talk.Speak(1.0);
        await Finish(0.95f, 0.5, turns: 1);
        Assert.Equal(0, mistaken);
        await talk.Speak(1.0);
        await Finish(0.96f, 0.7, turns: 1);
        Assert.InRange(mistaken, 0.48, 0.52);
        // It is over now. A third part counts from the longest pause, and an answered turn's pauses do not count for the next.
        await talk.Pause(0.1);
        await talk.Settle();
        Assert.Equal(2, talk.Told.OfType<RealtimeSpeechStopped>().Count());
        await talk.Speak(1.0);
        await Finish(0.97f, 1.0, turns: 2);
        Assert.InRange(mistaken, 0.78, 0.82);
        await talk.Pause(0.24);
        await talk.Settle();
        Assert.Equal(3, talk.Told.OfType<RealtimeSpeechStopped>().Count());
        for (int part = 1; part < 3; part++) await talk.Model.NextReply();
        (await talk.Model.NextReply()).Say("I see.").Speak(0.3).End();
        await talk.Next<RealtimeResponseDone>(done => done.Response.Status == RealtimeResponseStatus.Completed);
        talk.Wait(5);
        await talk.Speak(1.0);
        await Finish(0.98f, 0.3, turns: 4);
        Assert.Equal(0, mistaken);
        // Who speaks to the reply, however soon, has not paused.
        (await talk.Model.NextReply()).Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(1.0);
        await talk.Speak(1.0);
        await Finish(0.99f, 0.3, turns: 5);
        Assert.Equal(0, mistaken);
        Assert.StartsWith("user <2.", Assert.Single((await talk.Model.NextReply()).Heard.Skip(2)));
    }

    [Fact]
    public async Task AFileSentAtOnceWaitsForTheModelsAnswers()
    {
        await using RealtimeTalk talk = Judged();
        talk.Session.AppendAudio(new[] { (1.0, 0.3f), (0.6, 0f), (1.0, 0.3f), (1.5, 0f) }.SelectMany(part => talk.Encoded(part.Item1, part.Item2)).ToArray());
        ScriptedRealtimeModel.Question first = await talk.Model.NextQuestion();
        await talk.Settle();
        Assert.InRange(first.Seconds, 1.18, 1.22);
        // The rest has come, and is not listened to before the answer.
        Assert.Equal(new[] { "SessionChanged", "SpeechStarted" }, talk.Kinds());
        ScriptedRealtimeModel.Reply early = await talk.Model.NextReply();
        first.Answer(0.95f);
        Assert.InRange((await talk.Next<RealtimeSpeechStopped>()).AudioEndMs, 1180, 1220);
        // The user goes on 0.4 s later in their audio: it was one turn, and the reply to its first part is void.
        RealtimeResponse void_ = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal((RealtimeResponseStatus.Cancelled, true), (void_.Status, void_.UserSpoke));
        Assert.True(early.Stop.IsCancellationRequested);
        ScriptedRealtimeModel.Question second = await talk.Model.NextQuestion();
        Assert.InRange(second.Seconds, 2.6, 2.8);
        second.Answer(0.95f);
        await talk.Next<RealtimeSpeechStopped>();
        Assert.Equal(new[] { "user <2.6s>" }, (await talk.Model.NextReply()).Heard);
    }

    /// <summary>What the network held back and then gives at once was recorded as it came: the conversation stays a live one.</summary>
    [Fact]
    public async Task AudioThatComesLateIsStillLive()
    {
        await using RealtimeTalk talk = Judged();
        await talk.Pause(0.5);
        talk.Wait(2);
        talk.Session.AppendAudio(talk.Encoded(2, 0));
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Question question = await talk.Model.NextQuestion();
        // The user is listened to while the model thinks about the pause.
        await talk.Speak(0.5);
        Assert.True(question.Stop.IsCancellationRequested);
    }

    /// <summary>A client that first sends what it recorded while it connected, and keeps to the clock from then on, is a live one
    /// soon.</summary>
    [Fact]
    public async Task AudioSentAtOnceDoesNotCountForGood()
    {
        await using RealtimeTalk talk = Judged();
        talk.Session.AppendAudio(talk.Encoded(1.5, 0));
        await talk.Pause(5);
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Question question = await talk.Model.NextQuestion();
        await talk.Speak(0.5);
        Assert.True(question.Stop.IsCancellationRequested);
    }

    [Fact]
    public async Task APlainSilenceIsTheClientsToAskFor()
    {
        await using RealtimeTalk talk = Judged(new RealtimeSessionOptions
        {
            TurnDetection = new RealtimeTurnDetection { AsksModel = false, Silence = TimeSpan.FromSeconds(0.9), Prefix = TimeSpan.Zero },
        });
        await talk.Pause(0.5);
        await talk.Speak(1.0);
        await talk.Pause(0.8);
        Assert.Empty(talk.Told.OfType<RealtimeSpeechStopped>());
        await talk.Pause(0.2);
        Assert.InRange(talk.Told.OfType<RealtimeSpeechStopped>().Single().AudioEndMs, 2380, 2440);
        Assert.InRange(talk.Told.OfType<RealtimeSpeechStarted>().Single().AudioStartMs, 480, 520);
        Assert.False(talk.Model.AskedAboutTurn);
    }

    // ================================================================ the user speaks over a reply

    [Fact]
    public async Task TheUserStopsAReplyAndOnlyWhatTheyHeardWasSaid()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(2.54);
        await talk.Speak(0.8);
        Assert.True(reply.Stop.IsCancellationRequested);
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal((RealtimeResponseStatus.Cancelled, true, null), (done.Status, done.UserSpoke, done.Usage));
        Assert.Equal((RealtimeItemStatus.Incomplete, Counting), (done.Output.Single().Status, TextOf(done)));

        // 2.4 of about 5.4 seconds: up to "four".
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply next = await talk.Model.NextReply();
        Assert.Equal("assistant: One, two, three, four [cut]", next.Heard[1]);
        Assert.Equal(3, next.Heard.Length);
        // The stop is told before the item of the turn that caused it.
        string[] kinds = talk.Kinds();
        Assert.True(Array.IndexOf(kinds, "ResponseDone") > Array.LastIndexOf(kinds, "SpeechStarted"));
    }

    [Fact]
    public async Task AReplyMadeWholeStillPlaysAndIsCutWhereTheUserSpoke()
    {
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { HearsItsReplies = true });
        await talk.Exchange(Counting, spoken: 4);
        await talk.Pause(2.54);
        await talk.Speak(0.8);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply next = await talk.Model.NextReply();
        Assert.Equal("assistant <2.4s>", next.Heard[1]);
        // It was told as completed, and stays so: only the model's view of it changes.
        Assert.Equal(RealtimeResponseStatus.Completed, talk.Told.OfType<RealtimeResponseDone>().Single().Response.Status);
    }

    [Fact]
    public async Task AReplyHeardToItsEndStays()
    {
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { HearsItsReplies = true });
        await talk.Exchange(Counting, spoken: 2);
        await talk.Pause(3);
        await talk.Speak(0.8);
        await talk.Pause(0.6);
        Assert.Equal("assistant <2.0s>", (await talk.Model.NextReply()).Heard[1]);
    }

    /// <summary>A reply's speech can end in silence. A user who speaks then has heard all it said.</summary>
    [Fact]
    public async Task AReplyIsHeardOnceItsLastSoundIs()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        (await talk.Model.NextReply()).Say(Counting).Speak(2).Speak(4, level: 0).End();
        await talk.Next<RealtimeResponseDone>();
        await talk.Pause(2.5);
        await talk.Speak(0.8);
        await talk.Pause(0.6);
        Assert.Equal("assistant: " + Counting, (await talk.Model.NextReply()).Heard[1]);
    }

    /// <summary>A user who speaks within two seconds of a reply's start was usually still in their turn - unless the reply was short
    /// and they have heard it: then they answer it.</summary>
    [Fact]
    public async Task AShortReplyHeardToItsEndIsAnsweredByTheNextTurn()
    {
        await using var talk = new RealtimeTalk();
        await talk.Exchange("Yes?", spoken: 0.5);
        await talk.Pause(0.8);
        await talk.Speak(0.8);
        await talk.Pause(0.6);
        string[] heard = (await talk.Model.NextReply()).Heard;
        Assert.Equal(3, heard.Length);
        Assert.Equal("assistant: Yes?", heard[1]);
    }

    [Fact]
    public async Task AUserWhoGoesOnBeforeTheReplyIsHeardIsStillInTheirTurn()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply early = await talk.Model.NextReply();
        early.Say("Well");
        await talk.Next<RealtimeTextDelta>();
        await talk.Speak(0.8);
        Assert.Equal((RealtimeResponseStatus.Cancelled, true), ((await talk.Next<RealtimeResponseDone>()).Response is var r ? (r.Status, r.UserSpoke) : default));
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        // Both parts as one turn, and nothing of the reply to the first.
        Assert.Equal(new[] { "user <2.1s>" }, reply.Heard);
        reply.Say("I see.").End();
        await talk.Next<RealtimeResponseDone>();
        talk.Wait(5);
        await talk.Speak(0.6);
        await talk.Pause(0.6);
        Assert.Equal(new[] { "user <2.1s>", "assistant: I see.", "user <0.8s>" }, (await talk.Model.NextReply()).Heard);
    }

    [Fact]
    public async Task AReplyThatMayNotBeInterruptedGoesOnAndTheTurnIsAnsweredAfterIt()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { TurnDetection = new RealtimeTurnDetection { Interrupts = false } });
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(1);
        await talk.Speak(0.8);
        await talk.Pause(0.6);
        Assert.False(reply.Stop.IsCancellationRequested);
        Assert.False(talk.Model.AskedForReply);
        reply.End();
        Assert.Equal(RealtimeResponseStatus.Completed, (await talk.Next<RealtimeResponseDone>()).Response.Status);
        Assert.Equal("assistant: " + Counting, (await talk.Model.NextReply()).Heard[1]);
    }

    [Fact]
    public async Task AHumDoesNotTakeTheTurnAndTheReplyGoesOn()
    {
        await using RealtimeTalk talk = Judged();
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.95f);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(2.54);
        await talk.Speak(0.3);
        Assert.True(reply.Stop.IsCancellationRequested);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.1f, backchannel: 0.8f);
        await talk.Noted("only hummed");

        ScriptedRealtimeModel.Reply rest = await talk.Model.NextReply();
        while (rest.Request.Said == null) rest = await talk.Model.NextReply();        // the one begun in the pause of the hum
        Assert.Equal("One, two, three, four", rest.Request.Said);
        Assert.Equal(new[] { "user <1.1s>" }, rest.Heard);
        rest.Say(", five.").Speak(1).End();
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>(e => e.Response.Status == RealtimeResponseStatus.Completed)).Response;
        Assert.Equal(", five.", TextOf(done));

        // To the model it was one reply, and the hum was nothing.
        talk.Wait(5);
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Question question = await talk.Model.NextQuestion();
        Assert.Equal("One, two, three, four, five.", question.LastReply);
        Assert.Equal(new[] { "user <1.1s>", "assistant: One, two, three, four, five." }, (await talk.Model.NextReply()).Heard[..2]);
    }

    /// <summary>A reply that was to go on after a hum may never have a word: what was heard of it before was said all the same.</summary>
    [Fact]
    public async Task WhatWasHeardStaysWhenTheReplyDoesNotGoOnAfterAHum()
    {
        await using RealtimeTalk talk = Judged();
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.95f);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(2.54);
        // Two hums, one after the other: the second before the reply has gone on.
        for (int hum = 0; hum < 2; hum++)
        {
            await talk.Speak(0.3);
            await talk.Pause(0.26);
            (await talk.Model.NextQuestion()).Answer(0.1f, backchannel: 0.8f);
            await talk.Noted("only hummed");
            do reply = await talk.Model.NextReply(); while (reply.Request.Said == null);
            Assert.Equal("One, two, three, four", reply.Request.Said);
            Assert.Equal(new[] { "user <1.1s>" }, reply.Heard);
        }
        await talk.Speak(1.0);
        Assert.True(reply.Stop.IsCancellationRequested);
        await talk.Pause(0.26);
        ScriptedRealtimeModel.Question question = await talk.Model.NextQuestion();
        Assert.Equal("One, two, three, four", question.LastReply);
        reply = await talk.Model.NextReply();
        Assert.Equal(new[] { "user <1.1s>", "assistant: One, two, three, four [cut]" }, reply.Heard[..2]);
        Assert.Equal(3, reply.Heard.Length);
    }

    /// <summary>... nor may it be possible any more: the client has deleted an item that it was to answer.</summary>
    [Fact]
    public async Task WhatWasHeardStaysWhenTheReplyCannotGoOnAfterAHum()
    {
        await using RealtimeTalk talk = Judged();
        talk.Session.CreateItem(Typed("Count.", "note"));
        talk.Session.CreateResponse(new RealtimeResponseOptions { Input = new[] { new RealtimeItem { Kind = RealtimeItemKind.Reference, Id = "note" } } }, "mine");
        (await talk.Model.NextReply()).Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        talk.Session.DeleteItem("note");
        await talk.Pause(2.54);
        await talk.Speak(0.3);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.1f, backchannel: 0.8f);
        await talk.Noted("only hummed");
        Assert.Equal("item_reference_invalid_item_id", Assert.Single(talk.Told.OfType<RealtimeError>()).Code);
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        Assert.Equal("One, two, three, four", (await talk.Model.NextQuestion()).LastReply);
        ScriptedRealtimeModel.Reply reply;
        do reply = await talk.Model.NextReply(); while (reply.Stop.IsCancellationRequested);     // the one begun in the pause of the hum
        Assert.Equal(new[] { "assistant: One, two, three, four [cut]" }, reply.Heard[..^1]);
    }

    /// <summary>The user goes on in their turn, and the client says how much was heard of the reply to its first part: that is void
    /// all the same, and what the model said last is still what it said before.</summary>
    [Fact]
    public async Task AVoidReplyIsNotTheLast()
    {
        await using RealtimeTalk talk = Judged();
        foreach (string answer in new[] { "First.", Counting })
        {
            await talk.Speak(1.0);
            await talk.Pause(0.26);
            (await talk.Model.NextQuestion()).Answer(0.95f);
            ScriptedRealtimeModel.Reply reply = (await talk.Model.NextReply()).Say(answer).Speak(4);
            await talk.Next<RealtimeAudioDelta>();
            if (answer == Counting) break;
            reply.End();
            await talk.Next<RealtimeResponseDone>();
            talk.Wait(5);
        }
        await talk.Pause(1.3);
        await talk.Speak(0.5);
        Assert.True((await talk.Next<RealtimeResponseDone>()).Response is { Status: RealtimeResponseStatus.Cancelled, UserSpoke: true });
        talk.Session.TruncateItem(talk.Told.OfType<RealtimeItemAdded>().Last(e => e.Item.Role == "assistant").Item.Id, 1000);
        await talk.Pause(0.26);
        Assert.Equal("First.", (await talk.Model.NextQuestion()).LastReply);
        Assert.Single(talk.Told.OfType<RealtimeItemTruncated>());
    }

    /// <summary>What cancels the loudspeaker's echo has yet to learn the room when a conversation's first reply is told, and lets some of it through: the reply
    /// does not break itself off, and no turn is made of that. Later it does not happen.</summary>
    [Fact]
    public async Task AConversationsFirstWordsDoNotInterruptThemselves()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(0.5);
        await talk.Speak(0.7);
        await talk.Pause(1.1);
        Assert.False(reply.Stop.IsCancellationRequested);
        Assert.Single(talk.Told.OfType<RealtimeSpeechStarted>());
        // They have been heard for two seconds: from now on a sound is somebody else's.
        await talk.Speak(0.12);
        Assert.Equal(2, talk.Told.OfType<RealtimeSpeechStarted>().Count());
        Assert.True((await talk.Next<RealtimeResponseDone>()).Response.UserSpoke);
    }

    [Fact]
    public async Task WhoGoesOnOverAConversationsFirstWordsIsHeardFromTheirFirst()
    {
        await using var talk = new RealtimeTalk();
        await talk.Exchange(Counting, spoken: 4);
        await talk.Pause(1.9);
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        string[] heard = (await talk.Model.NextReply()).Heard;
        // What they heard of the reply ends where they began to speak, and their turn has the 0.3 s before that, as any other.
        Assert.Equal(new[] { "assistant: One, two, three, four [cut]", "user <1.4s>" }, heard[1..]);
    }

    /// <summary>Nobody speaks without a pause: a word has one before each t and k.</summary>
    [Fact]
    public async Task SoIsWhoPausesBetweenTheSyllables()
    {
        await using var talk = new RealtimeTalk();
        await talk.Exchange(Counting, spoken: 4);
        await talk.Pause(1.9);
        for (int i = 0; i < 5; i++)
        {
            await talk.Speak(0.2);
            await talk.Pause(0.08);
        }
        await talk.Pause(0.52);
        string[] heard = (await talk.Model.NextReply()).Heard;
        Assert.Equal(new[] { "assistant: One, two, three, four [cut]", "user <1.7s>" }, heard[1..]);
    }

    /// <summary>A short answer to a conversation's first words, which were short, too.</summary>
    [Fact]
    public async Task AShortWordAfterAConversationsFirstWordsIsATurn()
    {
        await using var talk = new RealtimeTalk();
        await talk.Exchange("Yes?", spoken: 0.7);
        await talk.Pause(1.0);
        await talk.Speak(0.3);
        await talk.Pause(0.6);
        string[] heard = (await talk.Model.NextReply()).Heard;
        Assert.Equal(new[] { "assistant: Yes?", "user <0.7s>" }, heard[1..]);
    }

    /// <summary>The user goes on in their turn, and the client then throws that audio away: the reply to the turn's first part was the
    /// model's last word after all.</summary>
    [Fact]
    public async Task AReplyComesBackWithTheTurnThatWasToGoOn()
    {
        await using RealtimeTalk talk = Judged();
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.95f);
        (await talk.Model.NextReply()).Say(Counting).Speak(4);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(1.3);
        await talk.Speak(0.9);
        Assert.True((await talk.Next<RealtimeResponseDone>()).Response.UserSpoke);
        talk.Session.ClearAudio();
        talk.Wait(5);
        await talk.Speak(0.6);
        await talk.Pause(0.26);
        Assert.Equal("One, two", (await talk.Model.NextQuestion()).LastReply);
        Assert.Equal(new[] { "user <1.1s>", "assistant: One, two [cut]" }, (await talk.Model.NextReply()).Heard[..2]);
    }

    /// <summary>The client plays a reply once it has played the one before: only then is any of it heard.</summary>
    [Fact]
    public async Task AReplyIsHeardAfterTheOneBeforeIt()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Tools = new[] { new ToolFunction { Name = "weather" } } });
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        (await talk.Model.NextReply()).Say("One moment.").Speak(2).Call("weather").End();
        await talk.Next<RealtimeResponseDone>();
        talk.Session.CreateItem(new RealtimeItem { Kind = RealtimeItemKind.FunctionCallOutput, CallId = talk.Told.OfType<RealtimeArguments>().Single().Call.CallId, Output = "rain" });
        talk.Session.CreateResponse(null);
        (await talk.Model.NextReply()).Say(Counting).Speak(4).End();
        await talk.Next<RealtimeResponseDone>();
        await talk.Pause(2 + 2.54);
        await talk.Speak(0.8);
        await talk.Pause(0.6);
        // 2.4 of its 4 seconds; 4.4 have gone by since it came.
        Assert.Equal("assistant: One, two, three, four, five [cut]", (await talk.Model.NextReply()).Heard[^2]);
    }

    /// <summary>The client still plays a reply and has the next one already when the user speaks: they have heard a part of the first,
    /// and nothing of the second.</summary>
    [Fact]
    public async Task TheUserStopsEveryReplyTheClientHas()
    {
        await using RealtimeTalk talk = Judged();
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.95f);
        (await talk.Model.NextReply()).Say(Counting).Speak(4).End();
        await talk.Next<RealtimeResponseDone>();
        talk.Session.CreateItem(Typed("And then?"));
        talk.Session.CreateResponse(null);
        (await talk.Model.NextReply()).Say("Nine, ten.").Speak(2).End();
        await talk.Next<RealtimeResponseDone>();
        await talk.Pause(2.54);
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        Assert.Equal("One, two, three, four, five", (await talk.Model.NextQuestion()).LastReply);
        Assert.Equal(new[] { "user <1.1s>", "assistant: One, two, three, four, five [cut]", "user: And then?" }, (await talk.Model.NextReply()).Heard[..^1]);
    }

    /// <summary>A reply that was cut before any of it was heard is not what the model said last.</summary>
    [Fact]
    public async Task AReplyNobodyHeardIsNotTheLast()
    {
        await using RealtimeTalk talk = Judged(new RealtimeSessionOptions { Tools = new[] { new ToolFunction { Name = "weather" } } });
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        (await talk.Model.NextQuestion()).Answer(0.95f);
        (await talk.Model.NextReply()).Say("Let me check.").Speak(1).Call("weather").End();
        await talk.Next<RealtimeResponseDone>();
        await talk.Pause(1.5);
        talk.Session.CreateItem(new RealtimeItem { Kind = RealtimeItemKind.FunctionCallOutput, CallId = talk.Told.OfType<RealtimeArguments>().Single().Call.CallId, Output = "rain" });
        talk.Session.CreateResponse(null);
        (await talk.Model.NextReply()).Say("It rains.");
        await talk.Next<RealtimeTextDelta>();
        await talk.Speak(1.0);
        await talk.Pause(0.26);
        Assert.Equal("Let me check.", (await talk.Model.NextQuestion()).LastReply);
    }

    /// <summary>A reply that may not be interrupted can have its first word when the user has already said more: it answers what came
    /// before that, and stands there.</summary>
    [Fact]
    public async Task AReplyStandsAfterWhatItAnswers()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions
        {
            Tools = new[] { new ToolFunction { Name = "weather" } }, TurnDetection = new RealtimeTurnDetection { Interrupts = false },
        });
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        await talk.Speak(0.8);
        await talk.Pause(0.6);
        string[] asked = talk.Told.OfType<RealtimeAudioCommitted>().Select(e => e.ItemId).ToArray();
        Assert.Equal(2, asked.Length);
        reply.Say("One moment.").Speak(0.2).Call("weather").End();
        await talk.Next<RealtimeResponseDone>();
        RealtimeItemAdded[] said = talk.Told.OfType<RealtimeItemAdded>().Where(e => e.Item.Role != "user").ToArray();
        Assert.Equal(new[] { asked[0], said[0].Item.Id }, said.Select(e => e.PreviousItemId));
        string[] heard = (await talk.Model.NextReply()).Heard;
        Assert.Equal("assistant: One moment. calls weather()", heard[1]);
        Assert.StartsWith("user <", heard[2]);
        Assert.Equal(3, heard.Length);
    }

    // ================================================================ functions

    [Fact]
    public async Task AFunctionIsToldAtOnceAndItsResultIsAnsweredWhenTheReplyIsOver()
    {
        var weather = new ToolFunction { Name = "weather" };
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Tools = new[] { weather } });
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal(("weather", "auto"), (reply.Request.Tools.Single().Name, reply.Request.ToolChoice));
        reply.Say("One moment.").Speak(0.5).Call("weather", new() { ["city"] = "上海", ["days"] = 2 });
        RealtimeOutputItemDone called = await talk.Next<RealtimeOutputItemDone>();
        Assert.Equal((1, RealtimeItemKind.FunctionCall, "weather", RealtimeItemStatus.Completed), (called.OutputIndex, called.Item.Kind, called.Item.Name, called.Item.Status));
        Assert.Equal("""{"city":"上海","days":2}""", called.Item.Arguments);
        Assert.Equal(called.Item.CallId, talk.Told.OfType<RealtimeArguments>().Single().Call.CallId);

        // The client answers at once, before the words before the call are spoken: it waits for them.
        talk.Session.CreateItem(new RealtimeItem { Kind = RealtimeItemKind.FunctionCallOutput, CallId = called.Item.CallId, Output = "rain" });
        talk.Session.CreateResponse(null);
        await talk.Settle();
        Assert.False(talk.Model.AskedForReply);
        Assert.Empty(talk.Told.OfType<RealtimeError>());
        reply.Speak(0.5).End();
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal(new[] { RealtimeItemKind.Message, RealtimeItemKind.FunctionCall }, done.Output.Select(item => item.Kind));
        ScriptedRealtimeModel.Reply answer = await talk.Model.NextReply();
        Assert.Equal(new[] { "user <1.1s>", "assistant: One moment. calls weather(city=上海, days=2)", "tool: rain" }, answer.Heard);
        answer.Say("It rains.").End();
        Assert.Equal("It rains.", TextOf((await talk.Next<RealtimeResponseDone>()).Response));
    }

    /// <summary>The functions are read before the user speaks. What one returns comes at once: nothing is read between a call and the answer.</summary>
    [Fact]
    public async Task AConversationWithFunctionsIsReadAheadToo()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions(), new ScriptedRealtimeModel { ReadsAhead = true });
        Assert.Empty(await talk.ReadAhead());
        talk.Session.Update(options => options with { Tools = new[] { new ToolFunction { Name = "weather" } } });
        Assert.Empty(await talk.ReadAhead());
        talk.Session.Update(options => options with { Tools = new[] { new ToolFunction { Name = "time" } } });
        Assert.Empty(await talk.ReadAhead());
        talk.Session.Update(options => options with { Tools = new[] { new ToolFunction { Name = "time", ParametersSchemaJson = "{\"type\": \"object\"}" } } });
        Assert.Empty(await talk.ReadAhead());
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        (await talk.Model.NextReply()).Say("One moment.").Speak(0.5).Call("time", new()).End();
        RealtimeOutputItemDone called = await talk.Next<RealtimeOutputItemDone>(e => e.Item.Kind == RealtimeItemKind.FunctionCall);
        await talk.Next<RealtimeResponseDone>();
        await talk.Settle();
        Assert.False(talk.Model.AskedToReadAhead);
        talk.Session.CreateItem(new RealtimeItem { Kind = RealtimeItemKind.FunctionCallOutput, CallId = called.Item.CallId, Output = "noon" });
        talk.Session.CreateResponse(null);
        (await talk.Model.NextReply()).Say("It is noon.").Speak(0.5).End();
        await talk.Next<RealtimeResponseDone>();
        Assert.Equal(new[] { "user <1.1s>", "assistant: One moment. calls time()", "tool: noon", "assistant: It is noon." }, await talk.Model.NextReadAhead());
    }

    /// <summary>A client that asks for a reply with each function's result gets one, to all of them.</summary>
    [Fact]
    public async Task SeveralResultsHaveOneAnswer()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Tools = new[] { new ToolFunction { Name = "weather" }, new ToolFunction { Name = "time" } } });
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("One moment.").Speak(0.5).Call("weather").Call("time");
        foreach (string output in new[] { "rain", "noon" })
        {
            RealtimeArguments called = await talk.Next<RealtimeArguments>();
            talk.Session.CreateItem(new RealtimeItem { Kind = RealtimeItemKind.FunctionCallOutput, CallId = called.Call.CallId, Output = output });
            talk.Session.CreateResponse(null);
        }
        await talk.Settle();
        reply.End();
        await talk.Next<RealtimeResponseDone>();
        ScriptedRealtimeModel.Reply answer = await talk.Model.NextReply();
        Assert.Equal(new[] { "assistant: One moment. calls weather() calls time()", "tool: rain", "tool: noon" }, answer.Heard[1..]);
        answer.Say("It rains at noon.").End();
        await talk.Next<RealtimeResponseDone>();
        await talk.Settle();
        Assert.Equal(2, talk.Told.OfType<RealtimeResponseCreated>().Count());
        Assert.Empty(talk.Told.OfType<RealtimeError>());
    }

    /// <summary>The client deletes an item that a response still waiting was to answer: that one is refused, and the user gets
    /// their answer.</summary>
    [Fact]
    public async Task AResponseThatCannotBeMadeIsInNobodysWay()
    {
        await using var talk = new RealtimeTalk();
        talk.Session.CreateItem(Typed("Mind the gap.", "note"));
        await talk.Speak(1.0);
        talk.Session.CreateResponse(new RealtimeResponseOptions { Input = new[] { new RealtimeItem { Kind = RealtimeItemKind.Reference, Id = "note" } } }, "mine");
        talk.Session.DeleteItem("note");
        await talk.Pause(0.6);
        Assert.StartsWith("user <1.", Assert.Single((await talk.Model.NextReply()).Heard));
        RealtimeError refused = Assert.Single(talk.Told.OfType<RealtimeError>());
        Assert.Equal(("item_reference_invalid_item_id", "mine"), (refused.Code, refused.ClientEventId));
    }

    [Fact]
    public async Task OnlySoManyResponsesWait()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Tools = new[] { new ToolFunction { Name = "weather" } } });
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        (await talk.Model.NextReply()).Call("weather");
        await talk.Next<RealtimeArguments>();
        for (int i = 0; i < 20; i++) talk.Session.CreateResponse(new RealtimeResponseOptions { Instructions = $"{i}" }, $"event_{i}");
        await talk.Settle();
        Assert.Equal(new[] { 16, 17, 18, 19 }.Select(i => ("too_many_responses", $"event_{i}")), talk.Told.OfType<RealtimeError>().Select(e => (e.Code, e.ClientEventId)));
    }

    [Fact]
    public async Task AResultThatWaitsWhileTheUserSpeaksIsAnsweredWithTheirTurn()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Tools = new[] { new ToolFunction { Name = "weather" } } });
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        (await talk.Model.NextReply()).Call("weather").End();
        string call = (await talk.Next<RealtimeOutputItemDone>()).Item.CallId;
        await talk.Next<RealtimeResponseDone>();
        talk.Wait(3);
        await talk.Speak(0.8);
        talk.Session.CreateItem(new RealtimeItem { Kind = RealtimeItemKind.FunctionCallOutput, CallId = call, Output = "rain" });
        talk.Session.CreateResponse(null);
        await talk.Settle();
        Assert.False(talk.Model.AskedForReply);
        await talk.Pause(0.6);
        // One reply, to both.
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal(new[] { "user <1.1s>", "assistant calls weather()", "tool: rain" }, reply.Heard[..3]);
        Assert.StartsWith("user <", reply.Heard[3]);
        reply.Say("Rain.").End();
        await talk.Next<RealtimeResponseDone>();
        await talk.Settle();
        Assert.False(talk.Model.AskedForReply);
    }

    [Fact]
    public async Task ACallOfNoFunctionIsNotTold()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Tools = new[] { new ToolFunction { Name = "weather" } } });
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Updates.Writer.TryWrite(TensorSharp.Server.ChatStreamUpdate.Parsed("", "", new[] { new ToolCall { Name = "weather", ParseError = "no JSON" } }));
        reply.Say("Hm.").End();
        Assert.Equal(RealtimeItemKind.Message, Assert.Single((await talk.Next<RealtimeResponseDone>()).Response.Output).Kind);
        // The next request is not one that a function's result asked for.
        talk.Session.CreateItem(new RealtimeItem { Kind = RealtimeItemKind.FunctionCallOutput, CallId = "call_1", Output = "rain" });
        Assert.Equal("invalid_tool_call_id", (await talk.Next<RealtimeError>()).Code);
    }

    // ================================================================ the client says when

    [Fact]
    public async Task TheClientCommitsTheAudioAndAsksForTheReply()
    {
        await using var talk = new RealtimeTalk(Manual);
        talk.Session.CommitAudio("event_1");
        RealtimeError empty = await talk.Next<RealtimeError>();
        Assert.Equal(("input_audio_buffer_commit_empty", "event_1", false), (empty.Code, empty.ClientEventId, empty.Server));
        await talk.Pause(0.2);
        await talk.Speak(1.0);
        await talk.Pause(1.0);
        talk.Session.CommitAudio();
        await talk.Settle();
        Assert.False(talk.Model.AskedForReply);
        Assert.Equal(new[] { "SessionChanged", "Error", "AudioCommitted", "ItemAdded", "ItemDone" }, talk.Kinds());
        talk.Session.CreateResponse(null);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal(new[] { "user <2.2s>" }, reply.Heard);
        reply.Say("Yes.").Speak(0.2).End();
        await talk.Next<RealtimeResponseDone>();
        Assert.Equal(s_spoken, talk.Kinds()[5..]);
    }

    [Fact]
    public async Task AClearedBufferIsEmpty()
    {
        await using var talk = new RealtimeTalk(Manual);
        await talk.Speak(1.0);
        talk.Session.ClearAudio();
        talk.Session.CommitAudio();
        await talk.Settle();
        Assert.Equal(new[] { "SessionChanged", "AudioCleared", "Error" }, talk.Kinds());

        // An open turn is forgotten with its audio.
        await using var live = new RealtimeTalk();
        await live.Speak(1.0);
        await live.Pause(0.2);
        ScriptedRealtimeModel.Reply early = await live.Model.NextReply();
        live.Session.ClearAudio();
        await live.Pause(1.0);
        Assert.Equal(new[] { "SessionChanged", "SpeechStarted", "AudioCleared" }, live.Kinds());
        Assert.True(early.Stop.IsCancellationRequested);
    }

    [Fact]
    public async Task ACommitInTheMiddleOfATurnEndsIt()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { TurnDetection = new RealtimeTurnDetection { Responds = false } });
        await talk.Speak(1.0);
        talk.Session.CommitAudio();
        await talk.Pause(1.0);
        Assert.Equal(new[] { "SessionChanged" }.Concat(s_turn), talk.Kinds());
        // The session finds the turns, and leaves the replies to the client.
        await talk.Speak(1.0);
        await talk.Pause(1.0);
        Assert.Equal(2, talk.Told.OfType<RealtimeAudioCommitted>().Count());
        Assert.False(talk.Model.AskedForReply);
        talk.Session.CreateResponse(null);
        Assert.Equal(2, (await talk.Model.NextReply()).Heard.Length);
    }

    [Fact]
    public async Task OneResponseAtATimeIsMadeInTheConversation()
    {
        await using var talk = new RealtimeTalk(Manual);
        talk.Session.CreateResponse(null, "event_0");
        RealtimeError nothing = await talk.Next<RealtimeError>();
        Assert.Equal(("invalid_value", "event_0"), (nothing.Code, nothing.ClientEventId));

        talk.Session.CreateItem(Typed("Hello!"));
        talk.Session.CreateResponse(new RealtimeResponseOptions { Speaks = false, Instructions = "Sing.", Metadata = new Dictionary<string, string> { ["a"] = "b" }, MaxOutputTokens = 9 });
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal(new[] { "system: Sing.", "user: Hello!" }, reply.Heard);
        Assert.Equal((false, 9), (reply.Request.Speaks, reply.Request.MaxTokens));
        RealtimeResponse created = (await talk.Next<RealtimeResponseCreated>()).Response;
        Assert.Equal((RealtimeResponseStatus.InProgress, "b", 9), (created.Status, created.Metadata["a"], created.MaxOutputTokens));
        talk.Session.CreateResponse(null, "event_1");
        RealtimeError busy = await talk.Next<RealtimeError>();
        Assert.Equal(("conversation_already_has_active_response", "event_1"), (busy.Code, busy.ClientEventId));
        Assert.Contains(created.Id, busy.Message);

        reply.Say("La la");
        await talk.Next<RealtimeTextDelta>();
        talk.Session.CancelResponse(created.Id);
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal((RealtimeResponseStatus.Cancelled, false, "La la"), (done.Status, done.UserSpoke, TextOf(done)));
        Assert.True(reply.Stop.IsCancellationRequested);
        talk.Session.CancelResponse(null, "event_2");
        Assert.Equal(("response_cancel_not_active", "event_2"), (await talk.Next<RealtimeError>()) is var e ? (e.Code, e.ClientEventId) : default);

        // A text that was read as it came was read.
        talk.Session.CreateResponse(null);
        Assert.Equal(new[] { "user: Hello!", "assistant: La la [cut]" }, (await talk.Model.NextReply()).Heard);
    }

    [Fact]
    public async Task ResponsesOutsideTheConversationAreMadeBesideIt()
    {
        await using var talk = new RealtimeTalk(Manual);
        talk.Session.CreateItem(Typed("Hello!", "item_hello"));
        talk.Session.CreateResponse(null);
        ScriptedRealtimeModel.Reply answer = await talk.Model.NextReply();
        talk.Session.CreateResponse(new RealtimeResponseOptions
        {
            InConversation = false, Speaks = false, Instructions = "Classify.", Input = new[] { new RealtimeItem { Id = "item_hello", Kind = RealtimeItemKind.Reference }, Typed("Which topic?") },
        });
        ScriptedRealtimeModel.Reply beside = await talk.Model.NextReply();
        Assert.Equal(new[] { "system: Classify.", "user: Hello!", "user: Which topic?" }, beside.Heard);
        beside.Say("Greeting").End();
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Null(done.ConversationId);
        Assert.Equal("Greeting", TextOf(done));
        // Its item is no item of the conversation.
        Assert.DoesNotContain(talk.Told.OfType<RealtimeItemAdded>(), e => e.Item.Id == done.Output.Single().Id);
        answer.Say("Hi!").End();
        Assert.Equal("Hi!", TextOf((await talk.Next<RealtimeResponseDone>()).Response));

        for (int i = 0; i < 5; i++) talk.Session.CreateResponse(new RealtimeResponseOptions { InConversation = false }, $"event_{i}");
        Assert.Equal(("too_many_responses", "event_4"), (await talk.Next<RealtimeError>()) is var e ? (e.Code, e.ClientEventId) : default);
        ScriptedRealtimeModel.Reply one = await talk.Model.NextReply();
        Assert.Equal(new[] { "user: Hello!", "assistant: Hi!" }, one.Heard);
        Assert.Equal("Hi!", one.Request.LastReply);
        talk.Session.CreateResponse(new RealtimeResponseOptions { Input = new[] { new RealtimeItem { Id = "item_none", Kind = RealtimeItemKind.Reference } } });
        Assert.Equal("item_reference_invalid_item_id", (await talk.Next<RealtimeError>()).Code);
    }

    // ================================================================ the conversation's items

    [Fact]
    public async Task ItemsAreInsertedRetrievedAndDeleted()
    {
        await using var talk = new RealtimeTalk(Manual);
        talk.Session.CreateItem(Typed("second", "b"));
        talk.Session.CreateItem(Typed("first", "a"), "root");
        talk.Session.CreateItem(Typed("fourth", "d"));
        talk.Session.CreateItem(Typed("third", "c"), "b");
        talk.Session.CreateItem(new RealtimeItem { Id = "s", Role = "system", Content = new[] { new RealtimeContent(RealtimeContentKind.InputText) { Text = "Note." } } });
        await talk.Settle();
        Assert.Equal(new[] { (null, "b"), (null, "a"), ("b", "d"), ("b", "c"), ("d", "s") }, talk.Told.OfType<RealtimeItemAdded>().Select(e => (e.PreviousItemId, e.Item.Id)));

        talk.Session.CreateItem(Typed("again", "a"), eventId: "x1");
        talk.Session.CreateItem(Typed("where", "e"), "nowhere", "x2");
        talk.Session.DeleteItem("nowhere", "x3");
        talk.Session.RetrieveItem("nowhere", "x4");
        await talk.Settle();
        Assert.Equal(new[]
        {
            ("item_create_invalid_item_id", "x1"), ("item_create_invalid_item_id", "x2"), ("item_delete_invalid_item_id", "x3"), ("item_retrieve_invalid_item_id", "x4"),
        }, talk.Told.OfType<RealtimeError>().Select(e => (e.Code, e.ClientEventId)));

        talk.Session.DeleteItem("c");
        talk.Session.RetrieveItem("a");
        await talk.Settle();
        Assert.Equal("c", talk.Told.OfType<RealtimeItemDeleted>().Single().ItemId);
        Assert.Equal("first", talk.Told.OfType<RealtimeItemRetrieved>().Single().Read().Content.Single().Text);
        talk.Session.CreateResponse(null);
        Assert.Equal(new[] { "user: first", "user: second", "user: fourth", "system: Note." }, (await talk.Model.NextReply()).Heard);
    }

    [Fact]
    public async Task ASpokenItemComesBackWithItsSound()
    {
        await using var talk = new RealtimeTalk(Manual);
        byte[] sound = talk.Encoded(1.0, 0.3f);
        talk.Session.CreateItem(new RealtimeItem
        {
            Id = "heard", Role = "user", Content = new[] { new RealtimeContent(RealtimeContentKind.InputAudio) { Audio = sound }, new RealtimeContent(RealtimeContentKind.InputText) { Text = "What is it?" } },
        });
        talk.Session.RetrieveItem("heard");
        RealtimeItem item = (await talk.Next<RealtimeItemRetrieved>()).Read();
        Assert.Null(talk.Told.OfType<RealtimeItemAdded>().Single().Item.Content[0].Audio);
        Assert.Equal(sound.Length, item.Content[0].Audio.Length);
        // Through the model's rate and back: the same tone, a little filtered.
        float[] there = RealtimeAudio.Decode(RealtimeAudioEncoding.Pcm16, item.Content[0].Audio), here = RealtimeAudio.Decode(RealtimeAudioEncoding.Pcm16, sound);
        Assert.All(Enumerable.Range(2000, here.Length - 4000), i => Assert.InRange(there[i] - here[i], -0.01f, 0.01f));
        talk.Session.CreateResponse(null);
        Assert.Equal(new[] { "user <1.0s>: What is it?" }, (await talk.Model.NextReply()).Heard);
    }

    private static RealtimeItem Shown(byte[] picture, string id, string words = null, string role = "user")
    {
        var content = new List<RealtimeContent> { new(RealtimeContentKind.InputImage) { Image = picture, ImageType = "image/png" } };
        if (words != null) content.Add(new RealtimeContent(RealtimeContentKind.InputText) { Text = words });
        return new RealtimeItem { Id = id, Role = role, Content = content.ToArray() };
    }

    /// <summary>A picture is read when it comes, and seen with what the user says next: spoken, typed or in the same message.</summary>
    [Fact]
    public async Task APictureIsSeenWithWhatTheUserSaysNext()
    {
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { Sees = true, ReadsAhead = true });
        byte[] picture = RealtimeTalk.Picture(64, 48);
        Assert.Empty(await talk.ReadAhead());
        talk.Session.CreateItem(Shown(picture, "one"));
        Assert.Equal(new[] { "user [64x48]" }, await talk.Model.NextReadAhead());
        await talk.Speak(1.0);
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal(new[] { "user [64x48] <1.1s>" }, reply.Heard);
        reply.Say("A cat.").End();
        await talk.Next<RealtimeResponseDone>();
        Assert.Equal(new[] { "user [64x48] <1.1s>", "assistant: A cat." }, await talk.Model.NextReadAhead());

        talk.Session.CreateItem(Shown(RealtimeTalk.Picture(40, 40), "two"));
        talk.Session.CreateItem(Shown(RealtimeTalk.Picture(50, 40), "three"));
        talk.Session.CreateItem(Typed("And these?", "four"));
        talk.Session.CreateItem(Shown(RealtimeTalk.Picture(60, 40), "five", "And this?"));
        talk.Session.CreateItem(Shown(RealtimeTalk.Picture(70, 40), "six"));
        talk.Session.CreateResponse(null);
        Assert.Equal(new[] { "user [64x48] <1.1s>", "assistant: A cat.", "user [40x40] [50x40]: And these?", "user [60x40]: And this?", "user [70x40]" },
            (await talk.Model.NextReply()).Heard);

        talk.Session.RetrieveItem("one");
        RealtimeContent back = (await talk.Next<RealtimeItemRetrieved>()).Read().Content.Single();
        Assert.Equal((RealtimeContentKind.InputImage, "image/png"), (back.Kind, back.ImageType));
        Assert.Equal(picture, back.Image);
        Assert.All(talk.Told.OfType<RealtimeItemAdded>().SelectMany(e => e.Item.Content), part => Assert.Null(part.Image));
    }

    /// <summary>A picture that the model cannot see is refused when it comes: every reply after it would fail.</summary>
    [Fact]
    public async Task APictureThatCannotBeSeenIsRefused()
    {
        byte[] whole = RealtimeTalk.Picture(64, 48);
        await using (var blind = new RealtimeTalk(Manual))
        {
            blind.Session.CreateItem(Shown(whole, "one"));
            Assert.Contains("does not see", (await blind.Next<RealtimeError>()).Message);
        }

        await using var talk = new RealtimeTalk(Manual, new ScriptedRealtimeModel { Sees = true });
        talk.Session.CreateItem(Typed("Look.", "typed"));
        foreach (byte[] broken in new[] { Array.Empty<byte>(), Encoding.ASCII.GetBytes("no picture"), whole[..(whole.Length / 2)], RealtimeTalk.Picture(64, 31) })
        {
            talk.Session.CreateItem(Shown(broken, "broken"));
            RealtimeError refused = await talk.Next<RealtimeError>();
            Assert.Equal(("invalid_value", "item.content"), (refused.Code, refused.Param));
        }
        talk.Session.CreateItem(Shown(whole, "broken"));
        talk.Session.CreateResponse(null);
        Assert.Equal(new[] { "user: Look.", "user [64x48]" }, (await talk.Model.NextReply()).Heard);
    }

    /// <summary>The sound of an item is read when the client is told of it, one at a time, however often it asks; and once the session
    /// is over there is none.</summary>
    [Fact]
    public async Task ASoundIsReadWhenItIsTold()
    {
        var talk = new RealtimeTalk(Manual);
        talk.Session.CreateItem(new RealtimeItem { Id = "heard", Role = "user", Content = new[] { new RealtimeContent(RealtimeContentKind.InputAudio) { Audio = talk.Encoded(1.0, 0.3f) } } });
        for (int i = 0; i < 3; i++) talk.Session.RetrieveItem("heard");
        await talk.Session.CaughtUpAsync();
        await talk.Settle();
        RealtimeItemRetrieved[] asked = talk.Told.OfType<RealtimeItemRetrieved>().ToArray();
        Assert.Equal(3, asked.Length);
        byte[] first = asked[0].Read().Content.Single().Audio;
        Assert.NotSame(first, asked[1].Read().Content.Single().Audio);
        Assert.Equal(first, asked[1].Read().Content.Single().Audio);
        await talk.DisposeAsync();
        RealtimeItem late = asked[2].Read();
        Assert.Equal(("heard", null), (late.Id, late.Content.Single().Audio));
        await talk.Session.CaughtUpAsync();
    }

    [Fact]
    public async Task TheClientSaysHowMuchOfAReplyWasHeard()
    {
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { HearsItsReplies = true });
        RealtimeResponse done = await talk.Exchange(Counting, spoken: 4);
        string message = done.Output.Single().Id, user = talk.Told.OfType<RealtimeItemAdded>().First().Item.Id;
        talk.Session.TruncateItem(message, 4500, "x1");
        talk.Session.TruncateItem(message, -1, "x2");
        talk.Session.TruncateItem(user, 100, "x3");
        talk.Session.TruncateItem(message, 1500);
        talk.Session.RetrieveItem(message);
        RealtimeItem item = (await talk.Next<RealtimeItemRetrieved>()).Read();
        Assert.Equal(new[] { ("invalid_value", "x1"), ("invalid_value", "x2"), ("item_truncate_invalid_item_id", "x3") },
            talk.Told.OfType<RealtimeError>().Select(e => (e.Code, e.ClientEventId)));
        Assert.Equal((message, 1500), talk.Told.OfType<RealtimeItemTruncated>().Single() is var t ? (t.ItemId, t.AudioEndMs) : default);
        // 1.5 of 4 seconds, by the length of the words.
        Assert.Equal("One, two, three,", item.Content.Single().Text);
        Assert.Equal(1.5 * 48000, item.Content.Single().Audio.Length);
        talk.Wait(5);
        await talk.Speak(0.6);
        await talk.Pause(0.7);
        Assert.Equal("assistant <1.5s>", (await talk.Model.NextReply()).Heard[1]);
    }

    [Fact]
    public async Task OldTurnsLeaveTheModelsView()
    {
        await using RealtimeTalk talk = Judged();
        for (int i = 1; i <= 5; i++)
        {
            await talk.Speak(1.0);
            await talk.Pause(0.26);
            (await talk.Model.NextQuestion()).Answer(0.95f);
            ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
            // Three turns before the present one are what the model was tuned with; in the fourth's place two are left.
            Assert.Equal(new[] { 1, 3, 5, 7, 5 }[i - 1], reply.Heard.Length);
            if (i == 5) Assert.Equal("assistant: Reply 3.", reply.Heard[1]);
            reply.Say($"Reply {i}.").End();
            await talk.Next<RealtimeResponseDone>();
            talk.Wait(5);
        }
        // They are still there for a client that names them.
        string old = talk.Told.OfType<RealtimeItemAdded>().First().Item.Id;
        talk.Session.CreateResponse(new RealtimeResponseOptions { InConversation = false, Input = new[] { new RealtimeItem { Id = old, Kind = RealtimeItemKind.Reference } } });
        ScriptedRealtimeModel.Reply beside = await talk.Model.NextReply();
        Assert.Equal(new[] { "user <1.1s>" }, beside.Heard);
        // What was said last in the conversation is no part of that.
        Assert.Null(beside.Request.LastReply);

        await using RealtimeTalk whole = Judged(new RealtimeSessionOptions { ForgetsOldTurns = false });
        for (int i = 1; i <= 5; i++)
        {
            whole.Session.CreateItem(Typed($"Question {i}"));
            whole.Session.CreateResponse(null);
            ScriptedRealtimeModel.Reply reply = await whole.Model.NextReply();
            Assert.Equal(2 * i - 1, reply.Heard.Length);
            reply.Say("Yes.").End();
            await whole.Next<RealtimeResponseDone>();
        }
    }

    /// <summary>Pictures shown without a word are no turns: they stay as long as what the user said about them.</summary>
    [Fact]
    public async Task PicturesLeaveTheModelsViewWithTheTurnTheyWereShownFor()
    {
        await using RealtimeTalk talk = Seeing();
        for (int i = 1; i <= 5; i++)
        {
            talk.Session.CreateItem(Shown(RealtimeTalk.Picture(40 + i, 40), null));
            talk.Session.CreateItem(Shown(RealtimeTalk.Picture(40 + i, 41), null));
            talk.Session.CreateItem(Typed($"Question {i}"));
            // Three turns at most, this one among them, and in the fourth's place two.
            int seen = new[] { 1, 2, 3, 2, 3 }[i - 1];
            Assert.Equal(Enumerable.Range(i + 1 - seen, seen).Select(n => $"user [{40 + n}x40] [{40 + n}x41]: Question {n}"), await Questions(talk));
        }
    }

    [Fact]
    public async Task PicturesWithoutQuestionsLeaveTheModelsViewToo()
    {
        await using RealtimeTalk talk = Seeing();
        for (int i = 1; i <= 5; i++)
        {
            // Each is a turn once it was answered.
            talk.Session.CreateItem(Shown(RealtimeTalk.Picture(40 + i, 40), null));
            Assert.Equal(new[] { 1, 2, 3, 4, 3 }[i - 1], (await Questions(talk)).Length);
        }

        // One every second: the last four are for the question, and each before them counts as a turn.
        await using RealtimeTalk film = Seeing();
        for (int i = 1; i <= 40; i++) film.Session.CreateItem(Shown(RealtimeTalk.Picture(40 + i, 40), null));
        film.Session.CreateItem(Typed("What was that?"));
        Assert.Equal(new[] { "user [76x40] [77x40] [78x40] [79x40] [80x40]: What was that?" }, await Questions(film));
    }

    private static RealtimeTalk Seeing() => new(Manual, new ScriptedRealtimeModel { TurnPolicy = ScriptedRealtimeModel.Judge, Sees = true });

    /// <summary>What of the user's the model sees when it is asked to reply, which it does.</summary>
    private static async Task<string[]> Questions(RealtimeTalk talk)
    {
        talk.Session.CreateResponse(null);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Yes.").End();
        await talk.Next<RealtimeResponseDone>();
        return reply.Heard.Where(line => line.StartsWith("user", StringComparison.Ordinal)).ToArray();
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task AConversationThatTakesMostOfTheWindowLosesItsOlderHalf(bool forgets)
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { ForgetsOldTurns = forgets }, new ScriptedRealtimeModel { Window = 1000 });
        talk.Session.CreateItem(new RealtimeItem { Role = "system", Content = new[] { new RealtimeContent(RealtimeContentKind.InputText) { Text = "Be brief." } } });
        // What each reply read and wrote: past 600 with the fourth, and then again only with the seventh.
        int[] tokens = { 200, 400, 600, 700, 500, 600, 650, 300 };
        int[] turns = forgets ? new[] { 1, 2, 3, 4, 3, 4, 5, 3 } : new[] { 1, 2, 3, 4, 5, 6, 7, 8 };
        for (int i = 0; i < tokens.Length; i++)
        {
            talk.Session.CreateItem(Typed($"Question {i + 1}"));
            talk.Session.CreateResponse(null);
            ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
            Assert.Equal(turns[i], reply.Heard.Count(line => line.StartsWith("user", StringComparison.Ordinal)));
            Assert.Equal("system: Be brief.", reply.Heard[0]);
            Assert.Equal($"user: Question {i + 2 - turns[i]}", reply.Heard[1]);
            reply.Say("Yes.").End(prompt: tokens[i] - 30, tokens: 30);
            await talk.Next<RealtimeResponseDone>();
        }
    }

    // ================================================================ what the user said, written down

    [Fact]
    public async Task WhatTheUserSaidIsWrittenDownBesideTheReply()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Transcription = new RealtimeTranscription("zh") });
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal("zh", reply.Request.Language);
        reply.Say("I hear you.");
        await talk.Next<RealtimeTextDelta>();
        // The reply goes before it, until it is well ahead of the user.
        reply.Speak(0.5);
        await talk.Next<RealtimeAudioDelta>();
        talk.Wait(0.2);
        reply.Speak(0.6);
        await talk.Next<RealtimeAudioDelta>();
        Assert.False(talk.Model.AskedToWriteDown);
        reply.Speak(0.2);
        ScriptedRealtimeModel.Clip clip = await talk.Model.NextClip();
        Assert.Equal("zh", clip.Options.Language);
        Assert.InRange(clip.Seconds, 1.05, 1.15);
        clip.Say(" 你好", "吗？");
        RealtimeTranscriptDone written = await talk.Next<RealtimeTranscriptDone>();
        string question = talk.Told.OfType<RealtimeSpeechStarted>().Single().ItemId;
        Assert.Equal((question, "你好吗？"), (written.ItemId, written.Transcript));
        Assert.Equal(new[] { " 你好", "吗？" }, talk.Told.OfType<RealtimeTranscriptDelta>().Where(e => e.ItemId == question).Select(e => e.Delta));
        talk.Session.RetrieveItem(question);
        Assert.Equal("你好吗？", (await talk.Next<RealtimeItemRetrieved>()).Read().Content.Single().Text);
        reply.End();
        await talk.Next<RealtimeResponseDone>();
        // The transcript is the client's: the model still hears the user.
        talk.Wait(5);
        await talk.Speak(0.6);
        await talk.Pause(0.7);
        Assert.Equal("user <1.1s>", (await talk.Model.NextReply()).Heard[0]);
    }

    /// <summary>Where the client had nothing more to play in the middle of a word the voice broke off: the log tells how often, and for how long. Where the voice pauses on one side of that
    /// it did not, nor in so short a time that nobody hears it.</summary>
    [Theory]
    [InlineData(0.3f, 0.3f, 0.3, true)]
    [InlineData(0.3f, 0.3f, 0.03, false)]
    [InlineData(0f, 0.3f, 0.3, false)]
    [InlineData(0.3f, 0f, 0.3, false)]
    public async Task AVoiceThatBreaksOffWithinAWordIsNoted(float before, float after, double late, bool breaksOff)
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(0.8);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Well, that is a long story.");
        reply.Speak(0.5);
        reply.Speak(0.1, before);
        for (int i = 0; i < 2; i++) await talk.Next<RealtimeAudioDelta>();
        talk.Wait(0.6 + late);
        reply.Speak(0.5, after);
        reply.End();
        await talk.Next<RealtimeResponseDone>();
        Assert.Equal(breaksOff, talk.Log.Any(line => line.Contains("the voice broke off within a word 1 times in 1.1s, for 0.30s in all", StringComparison.Ordinal)));
        Assert.Equal(breaksOff, talk.Log.Any(line => line.Contains("broke off", StringComparison.Ordinal)));
    }

    /// <summary>A voice that stood still in between is heard later: the user who cuts in has heard what was played by then.</summary>
    [Fact]
    public async Task WhoCutsInHasHeardWhatWasPlayed()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(0.8);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Let me think. It is the one on the left, next to the door.");
        reply.Speak(1);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(4);
        reply.Speak(3);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Pause(1.8);
        await talk.Speak(0.4);
        string noted = await talk.Noted("the user spoke ");
        double heard = double.Parse(noted.Split("the user spoke ")[1].Split('s')[0], System.Globalization.CultureInfo.InvariantCulture);
        Assert.InRange(heard, 2.3, 2.9);
        Assert.EndsWith("into 4.0s of a reply", noted, StringComparison.Ordinal);
    }

    /// <summary>A reply that is spoken no faster than it is heard, or stands still while the model thinks, does not keep the user's words back for good; one
    /// that calls a function is not waited for at all.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task WhatTheUserSaidDoesNotWaitForASlowReply(bool calls)
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Transcription = new RealtimeTranscription() });
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Let me see.");
        reply.Speak(0.5);
        await talk.Next<RealtimeAudioDelta>();
        // (The session tells the speech before it notes when that began.)
        await talk.Settle();
        talk.Wait(0.8);
        await talk.Settle();
        Assert.False(talk.Model.AskedToWriteDown);
        if (calls) reply.Call("look");
        else talk.Wait(RealtimeSession.StandsStill.TotalSeconds);
        (await talk.Model.NextClip()).Say("What is that?");
        Assert.Equal("What is that?", (await talk.Next<RealtimeTranscriptDone>()).Transcript);
        reply.End();
        await talk.Next<RealtimeResponseDone>();
    }

    /// <summary>On a machine that speaks no faster than it is heard the voice would break off if the user's words were written down at the same time, and a pause of its own is over sooner than that
    /// is done. So they wait, but not for longer than a while: sooner where the model writes nothing down before the turn is over. Once the client has all of them, better ones come when the
    /// voice stands still by itself.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ASlowVoiceDoesNotBreakOffForTheUsersWords(bool along)
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Transcription = new RealtimeTranscription() }, new ScriptedRealtimeModel { WritesAlong = along });
        double within = RealtimeSession.WritesWithin.TotalSeconds / (along ? 1 : 2);
        await talk.Speak(1.2);
        if (along)
        {
            talk.Model.NextWords().Write("What is");
            await talk.Noted("written down until 1");
        }
        await talk.Speak(0.2);
        await talk.Pause(1.0);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Well, that is a long story, ");
        reply.Speak(0.1);
        await talk.Next<RealtimeAudioDelta>();
        await GoesOn(1.0);
        await GoesOn(0.2, 0);
        Assert.False(IsAsked());
        await GoesOn(within - 1.4);
        Assert.False(IsAsked());
        await GoesOn(0.3);
        for (int i = 0; i < 1000 && !IsAsked(); i++) await Task.Delay(10);
        Assert.True(IsAsked());
        if (!along) return;

        talk.Model.NextWords().Write("What is that?");
        await talk.Noted("written down to its end");
        await GoesOn(2 * within);
        Assert.False(talk.Model.AskedToWriteDown);
        Assert.Equal("What is| that?", Deltas(talk));
        talk.Wait(0.1 + RealtimeSession.StandsStill.TotalSeconds);
        (await talk.Model.NextClip()).Say("What is that?");
        Assert.Equal("What is that?", (await talk.Next<RealtimeTranscriptDone>()).Transcript);

        bool IsAsked() => talk.Model.AskedToWriteDown || talk.Model.WrittenAlong.Any();

        async Task GoesOn(double seconds, float level = 0.3f)
        {
            for (int i = (int)Math.Round(seconds / 0.1); i > 0; i--)
            {
                reply.Speak(0.1, level);
                await talk.Next<RealtimeAudioDelta>();
                talk.Wait(0.1);
                await talk.Settle();
            }
        }
    }

    /// <summary>Where what is left of them could not be written down, the client has not got all of them: then they wait no longer than where the model writes nothing down before the
    /// turn is over, though the voice never stands still.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task WhatCouldNotBeWrittenIsWrittenAnew(bool fails)
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(1.2);
        talk.Model.NextWords().Write("What is");
        await talk.Noted("written down until 1");
        await talk.Speak(0.2);
        await talk.Pause(1.0);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Well, that is a long story, ");
        bool isAsked = false;
        for (double at = 0; at < 3 * RealtimeSession.WritesWithin.TotalSeconds && !isAsked; at += 0.1)
        {
            reply.Speak(0.1);
            await talk.Next<RealtimeAudioDelta>();
            await talk.Settle();
            if (talk.Model.WrittenAlong.TryDequeue(out ScriptedRealtimeModel.Words rest))
            {
                Assert.True(rest.Ends);
                if (fails) rest.Stop();
                else rest.Write("What is that?");
                await talk.Noted("written down to its end");
            }
            talk.Wait(0.1);
            await talk.Settle();
            isAsked = talk.Model.AskedToWriteDown;
        }
        Assert.Equal(fails, isAsked);
    }

    private static RealtimeTalk WritesAlong(RealtimeSessionOptions options = null)
        => new((options ?? new RealtimeSessionOptions()) with { Transcription = new RealtimeTranscription() }, new ScriptedRealtimeModel { WritesAlong = true });

    private static string Deltas(RealtimeTalk talk) => string.Join('|', talk.Told.OfType<RealtimeTranscriptDelta>().Select(told => told.Delta));

    /// <summary>What the user says is written down again and again while they speak, each time from what is certain of it on, and that the client is told at once. What is
    /// left of it follows right after the reply's first sound, and once that is well ahead of them, all of it is written down from the whole turn.</summary>
    [Fact]
    public async Task TheUsersWordsAreToldWhileTheySpeak()
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(0.9);
        Assert.Empty(talk.Model.WrittenAlong);
        await talk.Speak(0.3);
        ScriptedRealtimeModel.Words first = talk.Model.NextWords();
        Assert.Null(first.Earlier);
        Assert.InRange(first.Seconds, 1.0, 1.3);
        first.Write("", "Could you open.");
        await talk.Noted("written down until 1");
        await talk.Speak(0.3);
        Assert.Empty(talk.Model.WrittenAlong);
        Assert.Equal("", Deltas(talk));
        await talk.Speak(0.4);
        ScriptedRealtimeModel.Words second = talk.Model.NextWords();
        Assert.Same(first, second.Earlier);
        Assert.InRange(second.Seconds, first.Seconds + 0.6, first.Seconds + 0.7);
        Assert.False(File.Exists(first.Path));
        Assert.Contains(first.Path, talk.Model.Forgotten);

        second.Write("Could you open", "Could you open the brow.");
        string turn = talk.Told.OfType<RealtimeSpeechStarted>().Single().ItemId;
        Assert.Equal(turn, (await talk.Next<RealtimeTranscriptDelta>()).ItemId);
        Assert.Equal("Could you open", Deltas(talk));
        Assert.DoesNotContain(talk.Told, told => told is RealtimeSpeechStopped or RealtimeItemAdded);

        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Of course.");
        reply.Speak(0.2);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Settle();
        Assert.Empty(talk.Model.WrittenAlong);
        reply.Speak(0.2);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Settle();
        ScriptedRealtimeModel.Words rest = talk.Model.NextWords();
        Assert.Same(second, rest.Earlier);
        Assert.False(File.Exists(second.Path));
        Assert.Equal((false, false, true), (first.Ends, second.Ends, rest.Ends));
        rest.Write("Could you open the door", "Could you open the door for me.");
        await talk.Next<RealtimeTranscriptDelta>();
        Assert.Equal("Could you open| the door for me.", Deltas(talk));
        Assert.False(talk.Model.AskedToWriteDown);

        reply.Speak(0.8);
        ScriptedRealtimeModel.Clip clip = await talk.Model.NextClip();
        Assert.Equal(rest.Path, clip.Path);
        clip.Say("Could you open the", " door for me.", " Please.");
        RealtimeTranscriptDone done = await talk.Next<RealtimeTranscriptDone>();
        Assert.Equal((turn, "Could you open the door for me. Please."), (done.ItemId, done.Transcript));
        Assert.Equal("Could you open| the door for me.| Please.", Deltas(talk));
        Assert.Empty(talk.Model.WrittenAlong);
        reply.End();
        await talk.Next<RealtimeResponseDone>();
    }

    /// <summary>The whole turn may read otherwise than its parts did: that is told in the end, and nothing that would not fit what was told before.</summary>
    [Fact]
    public async Task WhatWasToldOfTheUsersWordsIsPutRightInTheEnd()
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(1.2);
        talk.Model.NextWords().Write("");
        await talk.Noted("written down until 1");
        await talk.Speak(1.1);
        talk.Model.NextWords().Write("Read an");
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Of course.");
        reply.Speak(1.5);
        talk.Session.AppendAudio(talk.Encoded(0.02, 0));
        await talk.Next<RealtimeAudioDelta>();
        await talk.Settle();
        // The reply is well ahead, but one is written after the other.
        Assert.False(talk.Model.AskedToWriteDown);
        talk.Model.NextWords().Write("Read an email", "Read an email.");
        await talk.Next<RealtimeTranscriptDelta>();
        reply.Speak(0.2);
        ScriptedRealtimeModel.Clip clip = await talk.Model.NextClip();
        clip.Say("Write an", " email.");
        RealtimeTranscriptDone done = await talk.Next<RealtimeTranscriptDone>();
        Assert.Equal("Write an email.", done.Transcript);
        Assert.Equal("Read an| email.", Deltas(talk));
        talk.Session.RetrieveItem(done.ItemId);
        Assert.Equal("Write an email.", (await talk.Next<RealtimeItemRetrieved>()).Read().Content.Single().Text);
    }

    /// <summary>A short turn is little to write down: that is done at once, and only once. A long one of which nothing is known yet waits.</summary>
    [Fact]
    public async Task AShortTurnIsWrittenDownRightAfterTheFirstSound()
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(0.6);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Empty(talk.Model.WrittenAlong);
        reply.Say("Well, ");
        reply.Speak(0.4);
        ScriptedRealtimeModel.Clip clip = await talk.Model.NextClip();
        ScriptedRealtimeModel.Words all = talk.Model.NextWords();
        Assert.Equal((clip.Path, true), (all.Path, all.IsWhole));
        clip.Say("Why", " not?");
        Assert.Equal("Why not?", (await talk.Next<RealtimeTranscriptDone>()).Transcript);
        all.Write("", "Why not?");
        await talk.Noted("written down to its end");
        Assert.Equal("Why| not?", Deltas(talk));

        await using RealtimeTalk recorded = WritesAlong();
        recorded.Session.AppendAudio(recorded.Encoded(RealtimeSession.LittleToWrite + 1, 0.3f));
        recorded.Session.AppendAudio(recorded.Encoded(1, 0));
        reply = await recorded.Model.NextReply();
        reply.Say("Well, ");
        reply.Speak(0.4);
        await recorded.Next<RealtimeAudioDelta>();
        await recorded.Settle();
        Assert.False(recorded.Model.AskedToWriteDown);
        reply.Speak(0.7);
        await recorded.Model.NextClip();
        Assert.Empty(recorded.Model.WrittenAlong);
    }

    /// <summary>What is left of a long turn may be most of it: as long as the reply is only a little ahead, that waits too.</summary>
    [Theory]
    [InlineData("Could you open the door for me, please, I have", true)]
    [InlineData("Could", false)]
    public async Task WhatIsLeftIsWrittenDownBesideTheFirstWordsOnlyWhereItIsLittle(string certain, bool isLittle)
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(1.2);
        talk.Model.NextWords().Write("");
        await talk.Noted("written down until 1");
        await talk.Speak(RealtimeSession.LittleToWrite);
        talk.Model.NextWords().Write(certain, "Could you open the door for me, please, I have my hands");
        await talk.Next<RealtimeTranscriptDelta>();
        await talk.Pause(0.7);
        talk.Model.WrittenAlong.Clear();
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        reply.Say("Of course, ");
        reply.Speak(0.5);
        await talk.Next<RealtimeAudioDelta>();
        await talk.Settle();
        Assert.Equal(isLittle, talk.Model.WrittenAlong.Any());
        Assert.False(talk.Model.AskedToWriteDown);
        reply.Speak(1);
        if (isLittle) talk.Model.NextWords().Write("", "Could you open the door for me, please, I have my hands full.");
        else await talk.Model.NextClip();
    }

    /// <summary>A user who only paused goes on: so does the writing. In the pause the model has their reply to begin.</summary>
    [Fact]
    public async Task APauseDoesNotBeginTheWritingAnew()
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(1.2);
        ScriptedRealtimeModel.Words first = talk.Model.NextWords();
        first.Write("");
        await talk.Noted("written down until 1");
        await talk.Pause(0.3);
        await talk.Model.NextReply();
        Assert.Empty(talk.Model.WrittenAlong);
        await talk.Speak(0.9);
        ScriptedRealtimeModel.Words next = talk.Model.NextWords();
        Assert.Same(first, next.Earlier);
        next.Write("Well");
        Assert.Equal("Well", (await talk.Next<RealtimeTranscriptDelta>()).Delta);
    }

    /// <summary>A machine that needs long for it does it less often: it may have the agent's work to do as well.</summary>
    [Fact]
    public async Task WritingAlongLeavesTimeForOthers()
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(1.2);
        ScriptedRealtimeModel.Words first = talk.Model.NextWords();
        await talk.Speak(1.5);
        Assert.Empty(talk.Model.WrittenAlong);
        first.Write("");
        await talk.Noted("written down until 1");
        await talk.Speak(0.6);
        Assert.Empty(talk.Model.WrittenAlong);
        await talk.Speak(0.4);
        Assert.InRange(talk.Model.NextWords().Seconds - first.Seconds, 2.2, 2.65);
    }

    /// <summary>Nothing is written down along with the user that they have recorded before, that a reply runs beside, that the client does not want, or that the model would
    /// have to begin anew each time; nor while the model still reads the conversation, for the reply waits for that.</summary>
    [Fact]
    public async Task WordsAreWrittenAlongOnlyWhileTheModelIsFree()
    {
        await using (RealtimeTalk talk = WritesAlong())
        {
            talk.Session.AppendAudio(talk.Encoded(3, 0.3f));
            await talk.Settle();
            Assert.Empty(talk.Model.WrittenAlong);
        }
        await using (RealtimeTalk talk = WritesAlong(new RealtimeSessionOptions { TurnDetection = new RealtimeTurnDetection { Interrupts = false } }))
        {
            await talk.Speak(0.6);
            await talk.Pause(0.7);
            (await talk.Model.NextReply()).Say("Well, ");
            await talk.Next<RealtimeTextDelta>();
            await talk.Speak(3);
            Assert.Empty(talk.Model.WrittenAlong);
        }
        var read = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        await using (var talk = new RealtimeTalk(new RealtimeSessionOptions { Transcription = new RealtimeTranscription() },
            new ScriptedRealtimeModel { WritesAlong = true, ReadsAhead = true, HasRead = read }))
        {
            await talk.ReadAhead();
            await talk.Speak(3);
            Assert.Empty(talk.Model.WrittenAlong);
        }
        await using (var talk = new RealtimeTalk(new RealtimeSessionOptions(), new ScriptedRealtimeModel { WritesAlong = true }))
        {
            await talk.Speak(3);
            await talk.Pause(0.7);
            await talk.Model.NextReply();
            Assert.Empty(talk.Model.WrittenAlong);
        }
        await using (var talk = new RealtimeTalk(new RealtimeSessionOptions { Transcription = new RealtimeTranscription() }))
        {
            await talk.Speak(3);
            Assert.Empty(talk.Model.WrittenAlong);
        }
    }

    /// <summary>The client takes back what it has sent: nothing more is wanted of its words.</summary>
    [Fact]
    public async Task WhatIsClearedIsNotWrittenDown()
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(1.2);
        ScriptedRealtimeModel.Words words = talk.Model.NextWords();
        words.Begin("Could you");
        talk.Session.ClearAudio();
        await talk.Next<RealtimeAudioCleared>();
        Assert.True(words.IsStopped);
        Assert.Contains(words.Path, talk.Model.Forgotten);
        Assert.False(File.Exists(words.Path));
        await talk.Noted("written down until 1");
        Assert.Equal("", Deltas(talk));
    }

    /// <summary>... or wants none of them any more.</summary>
    [Fact]
    public async Task WordsThatAreNotWantedAnyMoreAreNotTold()
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(1.2);
        ScriptedRealtimeModel.Words words = talk.Model.NextWords();
        words.Begin("Could you");
        talk.Session.Update(options => options with { Transcription = null });
        await talk.Pause(0.7);
        await talk.Next<RealtimeAudioCommitted>();
        Assert.True(words.IsStopped);
        await talk.Noted("written down until 1");
        Assert.Equal("", Deltas(talk));
    }

    /// <summary>The rest of a turn and all of it may be written down at the same time. Where the second fails, the first tells no more.</summary>
    [Fact]
    public async Task NoWordsAreToldAfterAFailure()
    {
        await using RealtimeTalk talk = WritesAlong();
        await talk.Speak(1.2);
        talk.Model.NextWords().Write("Could you");
        await talk.Next<RealtimeTranscriptDelta>();
        await talk.Pause(0.7);
        (await talk.Model.NextReply()).Call("look");
        ScriptedRealtimeModel.Clip clip = await talk.Model.NextClip();
        ScriptedRealtimeModel.Words rest = talk.Model.NextWords();
        clip.Pieces.Writer.Complete(new InvalidOperationException("no memory is left"));
        await talk.Next<RealtimeTranscriptFailed>();
        rest.Write("", "Could you open the door?");
        await talk.Noted("written down to its end");
        Assert.Equal("Could you", Deltas(talk));
    }

    [Fact]
    public async Task ATranscriptThatFailsIsToldForItsItem()
    {
        await using var talk = new RealtimeTalk(Manual with { Transcription = new RealtimeTranscription() });
        await talk.Speak(0.5);
        talk.Session.CommitAudio();
        (await talk.Model.NextClip()).Pieces.Writer.Complete(new NotSupportedException("it only listens"));
        RealtimeTranscriptFailed failed = await talk.Next<RealtimeTranscriptFailed>();
        Assert.Equal(("transcription_not_supported", "it only listens"), (failed.Code, failed.Message));
        Assert.Equal(talk.Told.OfType<RealtimeItemAdded>().Single().Item.Id, failed.ItemId);
    }

    [Fact]
    public async Task ASessionThatOnlyWritesDownGivesNoReplies()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { TranscribesOnly = true, Transcription = new RealtimeTranscription() });
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        (await talk.Model.NextClip()).Say("Hello.");
        Assert.Equal("Hello.", (await talk.Next<RealtimeTranscriptDone>()).Transcript);
        Assert.False(talk.Model.AskedForReply);
        talk.Session.CreateResponse(null);
        Assert.Equal("invalid_value", (await talk.Next<RealtimeError>()).Code);
    }

    // ================================================================ the session itself

    [Fact]
    public async Task AnUpdateHoldsFromTheNextReplyOnAndARefusedOneChangesNothing()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Instructions = "Be brief." });
        await talk.Speak(1.0);
        await talk.Pause(0.2);
        ScriptedRealtimeModel.Reply early = await talk.Model.NextReply();
        talk.Session.Update(options => options with { Instructions = "Sing." });
        talk.Session.Update(_ => throw new RealtimeRequestException("invalid_value", "session.voice", "No such voice."), "x");
        await talk.Settle();
        Assert.True(early.Stop.IsCancellationRequested);
        Assert.Equal(("session.voice", "x"), talk.Told.OfType<RealtimeError>().Single() is var e ? (e.Param, e.ClientEventId) : default);
        RealtimeSessionChanged[] changed = talk.Told.OfType<RealtimeSessionChanged>().ToArray();
        Assert.Equal(new[] { (true, "Be brief."), (false, "Sing.") }, changed.Select(c => (c.Created, c.Options.Instructions)));
        Assert.Single(changed.Select(c => c.SessionId).Distinct());
        await talk.Pause(0.5);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal("system: Sing.", reply.Heard[0]);
    }

    [Fact]
    public async Task ATurnIsNotLostWhenDetectionIsTurnedOff()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(1.0);
        talk.Session.Update(options => options with { TurnDetection = null });
        await talk.Pause(1.0);
        Assert.Empty(talk.Told.OfType<RealtimeSpeechStopped>());
        talk.Session.CommitAudio();
        talk.Session.CreateResponse(null);
        Assert.Equal(new[] { "user <2.0s>" }, (await talk.Model.NextReply()).Heard);
    }

    /// <summary>What the client has not committed when it leaves the turns to the session is part of them.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TheBufferIsListenedToOnceDetectionIsTurnedOn(bool commits)
    {
        await using var talk = new RealtimeTalk(Manual);
        await talk.Speak(1.0);
        Assert.Equal(new[] { "SessionChanged" }, talk.Kinds());
        talk.Session.Update(options => options with { TurnDetection = new RealtimeTurnDetection() });
        await talk.Settle();
        Assert.Equal(new[] { "SessionChanged", "SpeechStarted" }, talk.Kinds());
        if (commits) talk.Session.CommitAudio();
        else await talk.Pause(0.7);
        await talk.Settle();
        Assert.Equal(new[] { "SessionChanged" }.Concat(s_turn), talk.Kinds()[..6]);
        if (commits) talk.Session.CreateResponse(null);
        // A turn that a silence ends has little of it.
        Assert.Equal(commits ? "user <1.0s>" : "user <1.1s>", Assert.Single((await talk.Model.NextReply()).Heard));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task EveryEncodingCarriesTheConversation(int which)
    {
        var encoding = (RealtimeAudioEncoding)which;
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { InputEncoding = encoding, OutputEncoding = encoding });
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        Assert.Equal(new[] { "user <1.1s>" }, reply.Heard);
        reply.Say("Yes.").Speak(0.25).Speak(0.25).End();
        RealtimeResponse done = (await talk.Next<RealtimeResponseDone>()).Response;
        Assert.Equal(encoding, done.OutputEncoding);
        byte[] sound = talk.Told.OfType<RealtimeAudioDelta>().SelectMany(e => e.Audio).ToArray();
        Assert.Equal(encoding == RealtimeAudioEncoding.Pcm16 ? 24000 : 4000, sound.Length);
        float[] samples = RealtimeAudio.Decode(encoding, sound), tone = RealtimeTalk.Tone(0.5, encoding.SampleRate(), 0.3f);
        // The two pieces meet where the tone has gone through 50 whole waves.
        Assert.All(Enumerable.Range(400, samples.Length - 800), i => Assert.InRange(samples[i] - tone[i], -0.03f, 0.03f));
    }

    [Fact]
    public async Task ABufferThatIsFullTakesNoMore()
    {
        await using var talk = new RealtimeTalk(Manual with { InputEncoding = RealtimeAudioEncoding.MuLaw });
        byte[] minute = talk.Encoded(60, 0);
        for (int i = 0; i < 11; i++) talk.Session.AppendAudio(minute, $"x{i}");
        RealtimeError full = await talk.Next<RealtimeError>();
        Assert.Equal(("input_audio_buffer_full", "x10"), (full.Code, full.ClientEventId));
        talk.Session.ClearAudio();
        talk.Session.AppendAudio(minute);
        await talk.Settle();
        Assert.Single(talk.Told.OfType<RealtimeError>());
    }

    /// <summary>Who takes requests from far away can wait for each before it takes the next: a client that sends them faster than they
    /// are done must not fill the memory.</summary>
    [Fact]
    public async Task ARequestCanBeWaitedFor()
    {
        await using var talk = new RealtimeTalk(Manual);
        using var busy = new ManualResetEventSlim();
        talk.Session.Update(options =>
        {
            Assert.True(busy.Wait(RealtimeTalk.Patience));
            return options with { Instructions = "Sing." };
        });
        Task done = talk.Session.CaughtUpAsync();
        await Task.Delay(20);
        Assert.False(done.IsCompleted);
        busy.Set();
        await done.WaitAsync(RealtimeTalk.Patience);
        await talk.Settle();
        Assert.Equal("Sing.", talk.Told.OfType<RealtimeSessionChanged>().Last().Options.Instructions);
    }

    [Fact]
    public async Task TheSessionEndsWhenItsModelIsGone()
    {
        var talk = new RealtimeTalk();
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        (await talk.Model.NextReply()).Say("Once").Break(new ModelUnloadedException());
        await talk.Ended();
        RealtimeError gone = Assert.Single(talk.Told.OfType<RealtimeError>());
        Assert.Equal(("model_unloaded", true), (gone.Code, gone.Server));
        await talk.DisposeAsync();
        Assert.True(talk.Model.Disposed);
    }

    /// <summary>A model that needs to know the user's language is asked for it while they speak, once a turn: the reply has the answer with it.</summary>
    [Fact]
    public async Task TheUsersLanguageIsAskedWhileTheyGoOn()
    {
        await using var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { WantsLanguage = true });
        await talk.Speak(1.0);
        Assert.False(talk.Model.AskedForLanguage);
        await talk.Speak(1.0);
        ScriptedRealtimeModel.LanguageQuestion question = await talk.Model.NextLanguageQuestion();
        Assert.InRange(question.Seconds, RealtimeSession.LanguageSpeech, RealtimeSession.LanguageSpeech + 0.65);
        Assert.Empty(question.Conversation.History);
        Assert.True(File.Exists(question.Clip));
        await talk.Pause(0.3);
        await talk.Speak(2.0);
        question.Told.SetResult("zh");
        await talk.Pause(0.6);
        ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
        while (reply.Stop.IsCancellationRequested) reply = await talk.Model.NextReply();   // (the one begun in the pause)
        Assert.Equal("zh", await reply.Request.TurnLanguage);
        Assert.InRange(reply.Request.TurnSeconds, 4.3, 5.2);
        Assert.False(talk.Model.AskedForLanguage);
        reply.Say("好的。").End();
        await talk.Next<RealtimeResponseDone>();
        // Nothing is left of what was asked.
        using var patience = new CancellationTokenSource(RealtimeTalk.Patience);
        while (File.Exists(question.Clip)) await Task.Delay(5, patience.Token);
        Assert.Contains(question.Clip, talk.Model.Forgotten);

        // Too short a turn: the reply finds out by itself.
        talk.Wait(5);
        await talk.Speak(0.8);
        await talk.Pause(0.6);
        reply = await talk.Model.NextReply();
        Assert.Null(reply.Request.TurnLanguage);
        Assert.False(talk.Model.AskedForLanguage);
        reply.Say("Yes").End();
        await talk.Next<RealtimeResponseDone>();

        // It cannot be found out: that is the reply's to deal with, and no error.
        talk.Wait(5);
        await talk.Speak(1.6);
        question = await talk.Model.NextLanguageQuestion();
        Assert.Equal(new[] { "user", "assistant", "user", "assistant" }, question.Conversation.History.Select(message => message.Role));
        question.Told.SetException(new InvalidOperationException("no memory"));
        await talk.Pause(0.6);
        reply = await talk.Model.NextReply();
        await Assert.ThrowsAsync<InvalidOperationException>(() => reply.Request.TurnLanguage);
        reply.Say("Well");
        await talk.Next<RealtimeTextDelta>();

        // Who goes on is still in that turn, and speaks its language.
        await talk.Speak(1.6);
        Assert.False(talk.Model.AskedForLanguage);
        Assert.Empty(talk.Told.OfType<RealtimeError>());
    }

    /// <summary>The instructions tell when a conversation began. What time it is later stands beside what the user says, where a minute has passed, and stays there.</summary>
    [Fact]
    public async Task TheModelReadsWhatTimeItIsByNow()
    {
        await using var talk = new RealtimeTalk(new RealtimeSessionOptions { Instructions = "It is 23:57.", UserTime = new DateTimeOffset(2026, 12, 31, 23, 57, 10, TimeSpan.FromHours(-8)) });
        async Task<string[]> Asked(double passed)
        {
            talk.Wait(passed);
            await talk.Speak(0.8);
            await talk.Pause(0.7);
            ScriptedRealtimeModel.Reply reply = await talk.Model.NextReply();
            reply.Say("Yes.").End();
            await talk.Next<RealtimeResponseDone>();
            Assert.All(reply.Request.History, message => Assert.True(message.Role != "user" || message.AudioPaths is { Count: 1 } == (message.Content?.StartsWith('W') != true)));
            return reply.Request.History.Where(message => message.Role == "user").Select(message => message.Content).ToArray();
        }
        Assert.Equal(new[] { "" }, await Asked(0));
        Assert.Equal(new[] { "", "" }, await Asked(30));
        Assert.Equal(new[] { "", "", "(23:58)" }, await Asked(40));
        Assert.Equal(new[] { "", "", "(23:58)", "" }, await Asked(20));
        // What is typed has it below. A picture without a word has none, nor does what the user says about it lose its own.
        talk.Wait(100);
        talk.Session.CreateItem(new RealtimeItem { Role = "user", Content = new[] { new RealtimeContent(RealtimeContentKind.InputText) { Text = "What time is it?" } } });
        Assert.Equal(new[] { "", "", "(23:58)", "", "What time is it?\n(2027-01-01 00:00)", "" }, await Asked(1));
        // Another clock, or none.
        talk.Session.Update(options => options with { UserTime = null });
        Assert.DoesNotContain(await Asked(100), said => said.Contains('('));
    }

    /// <summary>A model whose replies do not depend on it is asked once a turn at most, and one that gives none not at all.</summary>
    [Fact]
    public async Task ALanguageThatNobodyNeedsIsNotAsked()
    {
        await using var talk = new RealtimeTalk();
        await talk.Speak(2.0);
        await talk.Pause(0.6);
        Assert.Null(await (await talk.Model.NextReply()).Request.TurnLanguage);
        await using var written = new RealtimeTalk(new RealtimeSessionOptions { TranscribesOnly = true, Transcription = new RealtimeTranscription() }, new ScriptedRealtimeModel { WantsLanguage = true });
        await written.Speak(2.0);
        await written.Pause(0.6);
        await written.Model.NextClip();
        Assert.False(written.Model.AskedForLanguage);
    }

    [Fact]
    public async Task ASessionLeavesNothingBehind()
    {
        var talk = new RealtimeTalk(model: new ScriptedRealtimeModel { HearsItsReplies = true });
        await talk.Exchange(Counting, spoken: 1);
        talk.Wait(5);
        await talk.Speak(1.0);
        await talk.Pause(0.7);
        ScriptedRealtimeModel.Reply open = await talk.Model.NextReply();
        string directory = Path.GetDirectoryName(open.Request.History[0].AudioPaths.Single());
        Assert.StartsWith("tensorsharp-realtime-", Path.GetFileName(directory));
        Assert.NotEmpty(Directory.GetFiles(directory));
        if (!OperatingSystem.IsWindows())
            Assert.Equal(UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute, File.GetUnixFileMode(directory));
        await talk.DisposeAsync();
        Assert.True(open.Stop.IsCancellationRequested);
        Assert.True(talk.Model.Disposed);
        Assert.False(Directory.Exists(directory));
        await talk.Ended();
        // Nothing can be asked of it any more, and nothing breaks.
        talk.Session.CreateResponse(null);
        talk.Session.AppendAudio(new byte[2]);
    }

    [Fact]
    public async Task AClientsOwnCallAndItsResultAreTheModelsToRead()
    {
        await using var talk = new RealtimeTalk(Manual);
        talk.Session.CreateItem(new RealtimeItem { Id = "f", Kind = RealtimeItemKind.FunctionCall, CallId = "call_1", Name = "weather", Arguments = JsonSerializer.Serialize(new { city = "Bonn" }) });
        talk.Session.CreateItem(new RealtimeItem { Kind = RealtimeItemKind.FunctionCallOutput, CallId = "call_1", Output = "sun" });
        talk.Session.CreateItem(Typed("And tomorrow?"));
        talk.Session.CreateResponse(null);
        Assert.Equal(new[] { "assistant calls weather(city=Bonn)", "tool: sun", "user: And tomorrow?" }, (await talk.Model.NextReply()).Heard);
    }
}
