// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;

namespace TensorSharp.Server.Realtime
{
    /// <summary>What a live conversation's client may set, and change while it goes on. Immutable: an update is a new one.</summary>
    internal sealed record RealtimeSessionOptions
    {
        /// <summary>The conversation only writes down what the user says: no replies.</summary>
        public bool TranscribesOnly { get; init; }

        /// <summary>The system prompt; null for the model's own (<see cref="TensorSharp.Models.Audio.ISpeechOutputModel.SpokenReplySystemPrompt"/>).</summary>
        public string? Instructions { get; init; }

        /// <summary>What the model is told where it thinks about a reply while it speaks (<see cref="TensorSharp.Models.Audio.ISpokenThoughtModel"/>), if that is
        /// not to be <see cref="Instructions"/>: how to speak and when to call which function only leads a thought astray, but it has to know what day it is.</summary>
        public string? ReasoningInstructions { get; init; }

        /// <summary>What the user's clock shows, or null: the client does not say. The model then reads the time beside what the user says, where a minute has passed
        /// since it was told last: its instructions tell only when a conversation began.</summary>
        public DateTimeOffset? UserTime { get; init; }

        /// <summary>Replies are speech with its transcript; else text.</summary>
        public bool Speaks { get; init; } = true;

        public RealtimeAudioEncoding InputEncoding { get; init; }

        public RealtimeAudioEncoding OutputEncoding { get; init; }

        /// <summary>One of the model's voices; null for its first.</summary>
        public string? Voice { get; init; }

        /// <summary>The conversation's language (a code). Null: the one the model last replied in.</summary>
        public string? Language { get; init; }

        /// <summary>Each reply is to be in the language the user has just spoken: the model is told where they change theirs, for it goes on in the one of the
        /// conversation. (Under its own prompt, without <see cref="Instructions"/>, it is told anyway.)</summary>
        public bool FollowsUser { get; init; }

        /// <summary>Write down what the user says; null for not.</summary>
        public RealtimeTranscription? Transcription { get; init; }

        /// <summary>How the end of the user's turn is found; null when the client says when (it commits the audio and asks for the
        /// response itself).</summary>
        public RealtimeTurnDetection? TurnDetection { get; init; } = new();

        public IReadOnlyList<ToolFunction> Tools { get; init; } = Array.Empty<ToolFunction>();

        /// <summary>"auto", "none", "required" or a function's name after "function:".</summary>
        public string ToolChoice { get; init; } = "auto";

        /// <summary>A reply may call more than one function.</summary>
        public bool CallsInParallel { get; init; } = true;

        /// <summary>The most tokens a response may have; null for the model's default.</summary>
        public int? MaxOutputTokens { get; init; }

        /// <summary>Old turns leave the model's view when they are many; false keeps them all.</summary>
        public bool ForgetsOldTurns { get; init; } = true;

        /// <summary>The text's sampling; null for the host's defaults.</summary>
        public SamplingConfig? Sampling { get; init; }

        /// <summary>The speech's temperature and seed; null for the model's default and a random one.</summary>
        public float? SpeechTemperature { get; init; }

        public uint? SpeechSeed { get; init; }
    }

    /// <summary>Writing down what the user says.</summary>
    /// <param name="Language">The language spoken (a code), or null.</param>
    internal sealed record RealtimeTranscription(string? Language = null);

    /// <summary>How the end of the user's turn is found while they stream their microphone.</summary>
    internal sealed record RealtimeTurnDetection
    {
        /// <summary>The model is asked whether the user has finished, where it can tell (<see cref="TensorSharp.Models.Audio.ISpokenTurnModel"/>);
        /// else, and with false, the turn ends after <see cref="Silence"/>.</summary>
        public bool AsksModel { get; init; } = true;

        /// <summary>How loud speech must be (<see cref="SpeechDetector.Threshold"/>).</summary>
        public double Threshold { get; init; } = 0.5;

        /// <summary>How much audio from before the speech belongs to it; null for the model's default.</summary>
        public TimeSpan? Prefix { get; init; }

        /// <summary>The silence that ends a turn whose end the model is not asked about.</summary>
        public TimeSpan Silence { get; init; } = TimeSpan.FromMilliseconds(500);

        /// <summary>The silence that ends a turn whatever the model says; null for the model's own.</summary>
        public TimeSpan? LongestSilence { get; init; }

        /// <summary>The end of a turn starts a response.</summary>
        public bool Responds { get; init; } = true;

        /// <summary>The user's speech stops the response that is being given.</summary>
        public bool Interrupts { get; init; } = true;

        /// <summary>How soon the client wants the turn taken for over by what the user says ("low", "medium", "high", "auto"),
        /// from which it chose the rest; null where it asked for silence.</summary>
        public string? Eagerness { get; init; }
    }

    /// <summary>What a client asks one response to be; what it leaves out is the session's.</summary>
    internal sealed record RealtimeResponseOptions
    {
        /// <summary>The response becomes part of the conversation.</summary>
        public bool InConversation { get; init; } = true;

        /// <summary>What the response answers instead of the conversation: items of its own and of the conversation (an item with only
        /// an id); null for the conversation.</summary>
        public IReadOnlyList<RealtimeItem>? Input { get; init; }

        public string? Instructions { get; init; }

        public bool? Speaks { get; init; }

        public RealtimeAudioEncoding? OutputEncoding { get; init; }

        public string? Voice { get; init; }

        public IReadOnlyList<ToolFunction>? Tools { get; init; }

        public string? ToolChoice { get; init; }

        /// <summary>The most tokens; null for the session's, <see cref="int.MaxValue"/> for no limit.</summary>
        public int? MaxOutputTokens { get; init; }

        /// <summary>The client's own notes, given back with the response.</summary>
        public IReadOnlyDictionary<string, string>? Metadata { get; init; }
    }

    /// <summary>A client's request that cannot be done, as the client is told.</summary>
    internal sealed class RealtimeRequestException : Exception
    {
        public RealtimeRequestException(string code, string? param, string message) : base(message)
        {
            Code = code;
            Param = param;
        }

        /// <summary>A short machine-readable reason (<c>invalid_value</c>, <c>item_not_found</c>, ...).</summary>
        public string Code { get; }

        /// <summary>The field at fault, or null.</summary>
        public string? Param { get; }
    }
}
