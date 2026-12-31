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
    internal enum RealtimeItemKind
    {
        Message,
        FunctionCall,
        FunctionCallOutput,
        /// <summary>The id of an item the conversation already has (only in what a response is asked to answer).</summary>
        Reference,
    }

    internal enum RealtimeItemStatus
    {
        InProgress,
        Completed,
        /// <summary>Cut short: by the user, the client or the token limit.</summary>
        Incomplete,
    }

    /// <summary>One entry of a live conversation as its client sees it. Immutable: an entry that changes is a new one with the same
    /// id.</summary>
    internal sealed record RealtimeItem
    {
        public string? Id { get; init; }

        public RealtimeItemKind Kind { get; init; }

        public RealtimeItemStatus Status { get; init; } = RealtimeItemStatus.Completed;

        /// <summary>A message's: "user", "assistant" or "system".</summary>
        public string? Role { get; init; }

        /// <summary>A message's.</summary>
        public IReadOnlyList<RealtimeContent> Content { get; init; } = Array.Empty<RealtimeContent>();

        /// <summary>A function call's and its output's.</summary>
        public string? CallId { get; init; }

        /// <summary>A function call's.</summary>
        public string? Name { get; init; }

        /// <summary>A function call's: a JSON object.</summary>
        public string? Arguments { get; init; }

        /// <summary>A function call output's.</summary>
        public string? Output { get; init; }
    }

    internal enum RealtimeContentKind
    {
        InputText,
        InputAudio,
        InputImage,
        OutputText,
        OutputAudio,
    }

    /// <summary>One part of a message.</summary>
    internal sealed record RealtimeContent(RealtimeContentKind Kind)
    {
        /// <summary>A text part's text, an audio part's transcript (null while there is none).</summary>
        public string? Text { get; init; }

        /// <summary>An audio part's sound in the session's encoding, where the client sent it or asked for it; else null.</summary>
        public byte[]? Audio { get; init; }

        /// <summary>A picture's file, where the client sent it or asked for it; else null.</summary>
        public byte[]? Image { get; init; }

        /// <summary>What the client calls the picture's type ("image/png").</summary>
        public string? ImageType { get; init; }
    }
}
