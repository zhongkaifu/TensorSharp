// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using TensorSharp.Runtime;

namespace TensorSharp.Server.ProtocolAdapters
{
    /// <summary>What a stream writes for a tool call.</summary>
    internal enum StreamedToolCallStep
    {
        /// <summary>The call's index, id and name: the model has written the name and is
        /// writing the arguments.</summary>
        Opened,
        /// <summary>The complete arguments of a call that was opened.</summary>
        Arguments,
        /// <summary>A call that was opened and will get no arguments: cut off, unreadable, or
        /// not a call after all. Nothing a client could run was written for it.</summary>
        Abandoned,
        /// <summary>A whole call, name and arguments together, that was never opened.</summary>
        Whole,
    }

    /// <summary>One step of <see cref="StreamedToolCalls"/>. <see cref="Call"/> is set for
    /// <see cref="StreamedToolCallStep.Arguments"/> and <see cref="StreamedToolCallStep.Whole"/>.</summary>
    internal readonly record struct StreamedToolCall(StreamedToolCallStep Step, int Index, string Id, string Name, ToolCall? Call);

    /// <summary>
    /// Turns an output parser's results into the tool-call steps of one streamed reply, so that
    /// a call's name reaches the client when the model has written it and not when the whole
    /// call is complete. A parser returns a call only at its closing tag; before this, the
    /// first delta of a tool-calling turn came after every token of the call had been generated
    /// (about half a second later than llama.cpp on Qwen4 at equal prompt time), and a client
    /// could not show which tool was being called.
    ///
    /// <para>
    /// The arguments are not streamed: they are typed from the complete body
    /// (<see cref="ToolArgumentTyping"/>) and written once, as one piece. Only
    /// <see cref="ParsedOutput.ToolCallStarted"/> opens a call, the name a parser promises the
    /// completed call will carry; a parser that reports none has its calls written whole, as
    /// before. An opened call that never completes is left without arguments: there is nothing
    /// a client could run, and the reply's finish reason is not "tool calls" on its account.
    /// </para>
    /// <para>
    /// Within one parser result the order on the wire is: what became of the call that was
    /// open (<see cref="Steps.Closed"/>), the result's text, its other complete calls
    /// (<see cref="Steps.Whole"/>), then a call the model has begun (<see cref="Steps.Opened"/>).
    /// </para>
    /// </summary>
    internal sealed class StreamedToolCalls
    {
        /// <summary>The steps of one parser result.</summary>
        internal readonly struct Steps
        {
            internal Steps(StreamedToolCall? closed, IReadOnlyList<StreamedToolCall> whole, StreamedToolCall? opened)
                => (Closed, Whole, Opened) = (closed, whole, opened);

            /// <summary>The call that was open before this result, if it ended here:
            /// <see cref="StreamedToolCallStep.Arguments"/> or <see cref="StreamedToolCallStep.Abandoned"/>.</summary>
            internal StreamedToolCall? Closed { get; }

            /// <summary>Complete calls that were never opened.</summary>
            internal IReadOnlyList<StreamedToolCall> Whole { get; }

            /// <summary>A call the model has begun to write.</summary>
            internal StreamedToolCall? Opened { get; }

            /// <summary>Whether a call was completed by this result (a client now has one to run).</summary>
            internal bool CompletedAny => Closed is { Step: StreamedToolCallStep.Arguments } || Whole.Count > 0;
        }

        private readonly Func<string> _newId;
        // The next free position on the wire. A parser numbers the calls it completes; a call
        // that was opened and abandoned keeps its position, so later calls move past it.
        private int _nextIndex;
        private StreamedToolCall? _open;

        internal StreamedToolCalls(Func<string> newId) => _newId = newId;

        /// <summary>The call that is open, if any.</summary>
        internal StreamedToolCall? Open => _open;

        /// <param name="parsed">What the parser returned.</param>
        /// <param name="truncated">This is the end of a reply that was cut off
        /// (<see cref="FinishReasonMapper.IsTruncated"/>). A call that is still open then was
        /// not finished, whatever the parser made of it: the calls of some families end with
        /// the reply itself (Harmony, Muse ATEM) or may lack their closing tag (GLM), so their
        /// parsers read what was written as the whole call, and a command cut in half would
        /// reach the client as one it can run.</param>
        internal Steps Observe(ParsedOutput parsed, bool truncated = false)
        {
            IReadOnlyList<ToolCall> calls = parsed.ToolCalls ?? (IReadOnlyList<ToolCall>)Array.Empty<ToolCall>();
            StreamedToolCall? closed = null;
            int first = 0;
            if (_open is { } open)
            {
                if (truncated)
                {
                    // Everything returned with it was read from its unfinished body.
                    closed = open with { Step = StreamedToolCallStep.Abandoned };
                    first = calls.Count;
                    _open = null;
                }
                else if (calls.Count > 0 && string.Equals(calls[0].Name, open.Name, StringComparison.Ordinal))
                {
                    closed = open with { Step = StreamedToolCallStep.Arguments, Call = calls[0] };
                    first = 1;
                    _open = null;
                }
                // The parser reports an open call on every result and returns no text while it
                // is being written: anything else means the call ended without completing.
                else if (calls.Count > 0 || !string.IsNullOrEmpty(parsed.Content) || !string.IsNullOrEmpty(parsed.Thinking)
                    || !string.Equals(parsed.ToolCallStarted, open.Name, StringComparison.Ordinal))
                {
                    closed = open with { Step = StreamedToolCallStep.Abandoned };
                    _open = null;
                }
            }

            List<StreamedToolCall>? whole = null;
            for (int i = first; i < calls.Count; i++)
            {
                int index = Math.Max(calls[i].Index, _nextIndex);
                _nextIndex = index + 1;
                (whole ??= new List<StreamedToolCall>()).Add(
                    new StreamedToolCall(StreamedToolCallStep.Whole, index, _newId(), calls[i].Name, calls[i]));
            }

            StreamedToolCall? opened = null;
            if (_open == null && !string.IsNullOrEmpty(parsed.ToolCallStarted))
            {
                _open = opened = new StreamedToolCall(StreamedToolCallStep.Opened, _nextIndex++, _newId(), parsed.ToolCallStarted, null);
            }
            return new Steps(closed, whole ?? (IReadOnlyList<StreamedToolCall>)Array.Empty<StreamedToolCall>(), opened);
        }

        /// <summary>The end of the reply: a call still open was cut off.</summary>
        internal StreamedToolCall? Finish()
        {
            if (_open is not { } open)
                return null;
            _open = null;
            return open with { Step = StreamedToolCallStep.Abandoned };
        }

        /// <summary>The stream had to end the open call itself (other content must be written
        /// where its arguments would go).</summary>
        internal void Abandon() => _open = null;
    }
}
