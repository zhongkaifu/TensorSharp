// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Models.Audio;

namespace TensorSharp.Server.Realtime
{
    /// <summary>What a live conversation needs of the model it talks to (<see cref="HostedRealtimeModel"/> on the host's engine;
    /// tests have their own). Its calls may run at the same time.</summary>
    internal interface IRealtimeModel : IAsyncDisposable
    {
        string Name { get; }

        /// <summary>The voices, the default first; none where the model does not speak.</summary>
        IReadOnlyList<string> Voices { get; }

        /// <summary>The rate of the speech in a reply's updates.</summary>
        int SpeechRate { get; }

        /// <summary>The most tokens a conversation and the reply to it have between them, or 0: not known.</summary>
        int Window { get; }

        /// <summary>When to ask <see cref="JudgeTurnAsync"/> and what the answers mean, or null: the model cannot tell.</summary>
        SpokenTurnPolicy? TurnPolicy { get; }

        /// <summary>The model can write down what it hears (<see cref="TranscribeAsync"/>).</summary>
        bool Transcribes { get; }

        /// <summary>The model sees the pictures that the user shows it.</summary>
        bool Sees => false;

        /// <summary>In a later turn the model hears its own replies again, as audio, rather than reading them.</summary>
        bool HearsItsReplies { get; }

        /// <summary>What a reply that was cut short ends with in a later turn.</summary>
        string InterruptedReplyMark { get; }

        /// <summary>The language (a code) that <paramref name="text"/> shows it is written in, or null.</summary>
        string? LanguageOf(string? text);

        /// <summary>A reply comes sooner where the conversation before the user's turn has been read by then.</summary>
        bool ReadsAhead { get; }

        /// <summary>Read a conversation that the user's next turn will follow, while nobody waits for it.</summary>
        Task ReadAheadAsync(RealtimeReplyRequest conversation, CancellationToken cancellationToken);

        /// <summary>The reply to the user's next turn in a conversation depends on the language they speak: <see cref="LanguageOfTurnAsync"/> is asked while
        /// they do.</summary>
        bool NeedsLanguageAfter(RealtimeReplyRequest conversation) => false;

        /// <summary>The language (a code) in which the user speaks, from how they began, or null: that tells none.</summary>
        Task<string?> LanguageOfTurnAsync(string clip, CancellationToken cancellationToken) => Task.FromResult<string?>(null);

        /// <summary>Whether the user has finished speaking, from their speech so far.</summary>
        /// <param name="within">A reply that has been begun to that speech, or to all but the last of its silence, where the model is to be asked
        /// within its conversation (<see cref="SpokenTurnPolicy.AsksWithReply"/>); null: the question stands by itself.</param>
        Task<SpokenTurnState> JudgeTurnAsync(string clip, string? language, string? lastReply, RealtimeReplyRequest? within, CancellationToken cancellationToken);

        /// <summary>A reply as it is made: its text (<see cref="ChatStreamUpdate.Piece"/>), its speech, its function calls
        /// (<see cref="ChatStreamUpdate.ParsedToolCalls"/>), and last the terminal update.</summary>
        IAsyncEnumerable<ChatStreamUpdate> ReplyAsync(RealtimeReplyRequest request, CancellationToken cancellationToken);

        /// <summary>What the user says in a clip, as it is written down (<see cref="NotSupportedException"/> where the model does not
        /// do that).</summary>
        IAsyncEnumerable<string> TranscribeAsync(string clip, RealtimeTranscription options, CancellationToken cancellationToken);

        /// <summary>It can be written down while they say it: the model goes on from the words it has already (<see cref="WriteAlong"/>).</summary>
        bool WritesAlong => false;

        /// <summary>Begin to write down a clip of a turn that may go on, for a client that shows the user's words as they speak. What is known of them already is kept,
        /// where <see cref="TranscribeAsync"/> writes all of them down from the whole turn.</summary>
        /// <param name="earlier">What this has returned for less of the same turn, which is done with now, or null.</param>
        /// <param name="likely">The language (a code) the conversation has been in so far, or null.</param>
        /// <param name="ends">The turn is over with this clip. (Before that the model does first what anybody waits for.)</param>
        ISpokenWords WriteAlong(string clip, ISpokenWords? earlier, RealtimeTranscription options, string? likely, bool ends) => throw new NotSupportedException();

        /// <summary>The clip of a reply that was never given is about to go: nothing more is wanted of it.</summary>
        void Forget(string clip) { }
    }

    /// <summary>One reply asked of a model.</summary>
    internal sealed record RealtimeReplyRequest
    {
        /// <summary>The conversation, the system prompt first where the client gave one.</summary>
        public List<ChatMessage> History { get; init; }

        /// <summary>What the client has told the model itself since the conversation began, where that is not in <see cref="History"/>, or null.</summary>
        public string? Added { get; init; }

        /// <summary>What a thought about the reply is told beside what was said in the conversation (<see cref="RealtimeSessionOptions.ReasoningInstructions"/>), or
        /// null: the client has not named that.</summary>
        public string? ReasoningInstructions { get; init; }

        /// <summary>What the model said last in the conversation whose words tell their language (<see cref="TensorSharp.Models.Audio.SpokenLanguage.Telling"/>),
        /// or null: nothing yet. (The conversation may have only the sound of that.)</summary>
        public string? LastReply { get; init; }

        /// <summary>What was said in a clip of the conversation, as the model writes it down ("": nothing), or null: nobody writes it down. For a thought
        /// about the user's turn (<see cref="TensorSharp.Models.Audio.SpokenThoughtPolicy.Heard"/>).</summary>
        public Func<string, Task<string>>? WordsOf { get; init; }

        /// <summary>How long the user spoke in the turn that is answered, or 0: they did not.</summary>
        public double TurnSeconds { get; init; }

        /// <summary>The language of that turn as it was told from how it began (<see cref="IRealtimeModel.LanguageOfTurnAsync"/>), or null: nobody
        /// asked.</summary>
        public Task<string?>? TurnLanguage { get; init; }

        /// <summary>Words the reply has already said: it goes on from them (null: a reply from its beginning).</summary>
        public string? Said { get; init; }

        /// <summary>Ends once the reply is given to the user, who until then may turn out not to have finished speaking.</summary>
        public Task Released { get; init; } = Task.CompletedTask;

        /// <summary>The reply is spoken; else it is text.</summary>
        public bool Speaks { get; init; }

        public string? Voice { get; init; }

        /// <summary>The language the client named, or null.</summary>
        public string? Language { get; init; }

        /// <summary>The reply is to be in the language the user has just spoken (<see cref="RealtimeSessionOptions.FollowsUser"/>).</summary>
        public bool FollowsUser { get; init; }

        /// <summary>The language (a code) that is spoken in a clip of the conversation, or null: nothing tells it. Null for a caller that does not keep it: it is
        /// asked for whenever it is needed.</summary>
        public Func<string, CancellationToken, Task<string?>>? LanguageOf { get; init; }

        /// <summary>The language the conversation has been in so far, or null: a guess where the client named none.</summary>
        public string? LikelyLanguage { get; init; }

        public List<ToolFunction>? Tools { get; init; }

        /// <summary>"auto", "required" or "function:NAME".</summary>
        public string? ToolChoice { get; init; }

        public bool CallsInParallel { get; init; } = true;

        /// <summary>The most tokens, or null for the model's default.</summary>
        public int? MaxTokens { get; init; }

        public SamplingConfig? Sampling { get; init; }

        public float? SpeechTemperature { get; init; }

        public uint? SpeechSeed { get; init; }
    }
}
