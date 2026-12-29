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
    /// <summary>What a live conversation tells its client, in order. A protocol gives each its wire form.</summary>
    internal abstract record RealtimeEvent;

    /// <summary>The session as it is now: at its start, and after each update.</summary>
    internal sealed record RealtimeSessionChanged(bool Created, string SessionId, RealtimeSessionOptions Options) : RealtimeEvent;

    /// <summary>A client's request that could not be done (<paramref name="ClientEventId"/> names it), or a failure of the host's.</summary>
    internal sealed record RealtimeError(bool Server, string Code, string? Param, string Message, string? ClientEventId) : RealtimeEvent;

    // ---- the user's audio; times are in the session's audio, from its first sample

    internal sealed record RealtimeSpeechStarted(long AudioStartMs, string ItemId) : RealtimeEvent;

    internal sealed record RealtimeSpeechStopped(long AudioEndMs, string ItemId) : RealtimeEvent;

    internal sealed record RealtimeAudioCommitted(string? PreviousItemId, string ItemId) : RealtimeEvent;

    internal sealed record RealtimeAudioCleared : RealtimeEvent;

    // ---- the conversation

    internal sealed record RealtimeItemAdded(string? PreviousItemId, RealtimeItem Item) : RealtimeEvent;

    internal sealed record RealtimeItemDone(string? PreviousItemId, RealtimeItem Item) : RealtimeEvent;

    /// <summary>An item the client asked for. <paramref name="Read"/> gives it with its sound, which is read only when it is told: a
    /// client can ask for more of it than it takes.</summary>
    internal sealed record RealtimeItemRetrieved(Func<RealtimeItem> Read) : RealtimeEvent;

    internal sealed record RealtimeItemDeleted(string ItemId) : RealtimeEvent;

    internal sealed record RealtimeItemTruncated(string ItemId, int AudioEndMs) : RealtimeEvent;

    internal sealed record RealtimeTranscriptDelta(string ItemId, string Delta) : RealtimeEvent;

    internal sealed record RealtimeTranscriptDone(string ItemId, string Transcript, double AudioSeconds) : RealtimeEvent;

    internal sealed record RealtimeTranscriptFailed(string ItemId, string Code, string Message) : RealtimeEvent;

    // ---- a response

    internal sealed record RealtimeResponseCreated(RealtimeResponse Response) : RealtimeEvent;

    internal sealed record RealtimeResponseDone(RealtimeResponse Response) : RealtimeEvent;

    internal sealed record RealtimeOutputItemAdded(string ResponseId, int OutputIndex, RealtimeItem Item) : RealtimeEvent;

    internal sealed record RealtimeOutputItemDone(string ResponseId, int OutputIndex, RealtimeItem Item) : RealtimeEvent;

    /// <summary>The message of a response has its one content part: text, or speech with its transcript.</summary>
    internal sealed record RealtimePartAdded(string ResponseId, int OutputIndex, string ItemId, bool Speech) : RealtimeEvent;

    internal sealed record RealtimePartDone(string ResponseId, int OutputIndex, string ItemId, bool Speech, string Text) : RealtimeEvent;

    /// <summary>More of the message's text, which is the speech's transcript where it is spoken.</summary>
    internal sealed record RealtimeTextDelta(string ResponseId, int OutputIndex, string ItemId, bool Speech, string Delta) : RealtimeEvent;

    internal sealed record RealtimeTextDone(string ResponseId, int OutputIndex, string ItemId, bool Speech, string Text) : RealtimeEvent;

    /// <summary>More of the message's speech, in the response's encoding.</summary>
    internal sealed record RealtimeAudioDelta(string ResponseId, int OutputIndex, string ItemId, byte[] Audio) : RealtimeEvent;

    internal sealed record RealtimeAudioDone(string ResponseId, int OutputIndex, string ItemId) : RealtimeEvent;

    /// <summary>A function call's arguments, whole.</summary>
    internal sealed record RealtimeArguments(string ResponseId, int OutputIndex, RealtimeItem Call) : RealtimeEvent;

    internal enum RealtimeResponseStatus
    {
        InProgress,
        Completed,
        /// <summary>Stopped by the user's speech or by the client.</summary>
        Cancelled,
        /// <summary>The token limit ended it.</summary>
        Incomplete,
        Failed,
    }

    /// <summary>A response as it stands.</summary>
    internal sealed record RealtimeResponse
    {
        public string Id { get; init; }

        /// <summary>The conversation it belongs to, or null for none.</summary>
        public string? ConversationId { get; init; }

        public RealtimeResponseStatus Status { get; init; }

        /// <summary>A cancelled one's: the user spoke (else the client asked).</summary>
        public bool UserSpoke { get; init; }

        /// <summary>A failed one's reason.</summary>
        public string? Error { get; init; }

        public IReadOnlyList<RealtimeItem> Output { get; init; } = Array.Empty<RealtimeItem>();

        public bool Speaks { get; init; }

        public string? Voice { get; init; }

        public RealtimeAudioEncoding OutputEncoding { get; init; }

        public int? MaxOutputTokens { get; init; }

        public IReadOnlyDictionary<string, string>? Metadata { get; init; }

        /// <summary>What it took; null while it goes on, and where the end was not reached.</summary>
        public RealtimeUsage? Usage { get; init; }
    }

    /// <summary>What a response took: speech counts by its frames. <paramref name="CachedTokens"/> of the input were computed before.</summary>
    internal sealed record RealtimeUsage(int InputTokens, int CachedTokens, int OutputTextTokens, int OutputAudioTokens);
}
