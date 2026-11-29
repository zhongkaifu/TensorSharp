// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using TensorSharp.Runtime.Telemetry;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// Where a request's reasoning began and ended in its committed output, and what ended it, for its
    /// telemetry. The engine feeds it every committed token (<see cref="Observe"/>), in the step that
    /// commits it, and notes the closes it asks the sampler for (<see cref="NoteCloseRequested"/>). Only
    /// the first reasoning channel is followed: a model that opens its own channel (Gemma 4) may open
    /// another later in the same reply, and that one is part of the answer phase here.
    ///
    /// <para>
    /// <see cref="ClosedBy"/> says what ended the reasoning (the
    /// <see cref="TelemetryAttributes"/> <c>ReasoningClosedBy*</c> values):
    /// </para>
    /// <list type="bullet">
    /// <item><c>model</c>: the model closed it.</item>
    /// <item><c>budget</c>: the thinking budget forced the close (<see cref="ThinkingTokenBudget.TokenLimit"/>).</item>
    /// <item><c>stop</c>: a stop token drawn inside the reasoning became a close (<see cref="ThinkingTokenBudget.CloseOnStop"/>).</item>
    /// <item><c>repetition</c>: the repetition guard saw the reasoning repeat itself exactly, and closed it.</item>
    /// <item><c>loop</c>: the reasoning settled into a templated loop (<see cref="ReasoningLoopDetector"/>), and was closed.</item>
    /// <item><c>unclosed</c>: the request ended with the reasoning still open (a length stop, a cancel).</item>
    /// </list>
    /// <para>
    /// A forced close writes the protocol's hand-over text first (<see cref="ThinkingTokenBudget.ClosingTokenIds"/>).
    /// The budget is told apart from the other forced closes by where that text starts, and a model that
    /// writes the same text itself (Qwen's thinking-budget recipe is in its training) closed it itself
    /// unless the engine had asked for a close. Read the times and the cause once the request has
    /// finished; the engine thread writes them while it runs.
    /// </para>
    /// </summary>
    public sealed class ReasoningPhase
    {
        private readonly ThinkingTokenBudget? _tags;
        private readonly MessageThinkingTokenBudget? _messages;
        private bool _open;
        private int _channelStart;
        private string? _closedBy;
        private string? _requested;

        private ReasoningPhase(ThinkingTokenBudget? tags, MessageThinkingTokenBudget? messages)
        {
            _tags = tags;
            _messages = messages;
            _open = tags?.OpenAtStart ?? true;
        }

        /// <summary>The tracker for a request sampled with <paramref name="config"/>, or null when it has
        /// no reasoning channel a budget follows (most non-reasoning families, thinking off).</summary>
        public static ReasoningPhase? For(SamplingConfig? config)
        {
            if (config?.MessageThinkingBudget is { } messages)
                return new ReasoningPhase(null, messages);
            if (config?.ThinkingBudget is { } tags)
                return new ReasoningPhase(tags, null);
            return null;
        }

        /// <summary>When the reasoning's first token was committed (its open token, for a model that opens its own channel).</summary>
        public DateTime? StartedAt { get; private set; }

        /// <summary>The prompt left the reasoning open, so it starts with the reply's first token (whose time the
        /// engine stamps when it streams it, a step before it commits it). A reasoning message starts after the
        /// header the model writes for it.</summary>
        public bool OpenAtStart => _tags?.OpenAtStart ?? false;

        /// <summary>When the token that closed the reasoning was committed; null while it is open.</summary>
        public DateTime? EndedAt { get; private set; }

        /// <summary>The output index of the token that closed the reasoning, or -1.</summary>
        public int EndIndex { get; private set; } = -1;

        /// <summary>Reasoning tokens the budget allows (<see cref="ThinkingTokenBudget.TokenLimit"/>), or null for no cap.</summary>
        public int? TokenLimit
        {
            get
            {
                int limit = _tags?.TokenLimit ?? _messages?.TokenLimit ?? int.MaxValue;
                return limit == int.MaxValue ? null : limit;
            }
        }

        /// <summary>What ended the reasoning (see the class remarks); <c>unclosed</c> while it is still open,
        /// and null when no reasoning was seen.</summary>
        public string? ClosedBy => _closedBy ?? (StartedAt != null ? TelemetryAttributes.ReasoningClosedByUnclosed : null);

        /// <summary>The engine asked the sampler to close the reasoning, for <paramref name="cause"/>
        /// (<c>stop</c>, <c>repetition</c> or <c>loop</c>). The first request is the one recorded.</summary>
        internal void NoteCloseRequested(string cause)
        {
            if (_closedBy == null)
                _requested ??= cause;
        }

        /// <summary>
        /// One committed output token (<paramref name="index"/> in the output), at <paramref name="now"/>.
        /// <paramref name="output"/> is the committed output, for the text before a close. A protocol whose
        /// reasoning is a message of its own (<see cref="MessageThinkingTokenBudget"/>) is followed through
        /// <paramref name="sampler"/>, which already tracks that channel.
        /// </summary>
        internal void Observe(IList<int> output, int index, int token, DateTime now, TokenSampler? sampler)
        {
            if (_closedBy != null)
                return;
            if (_messages != null)
            {
                ObserveMessage(output, index, now, sampler);
                return;
            }
            ThinkingTokenBudget tags = _tags!;
            if (!_open)
            {
                if (tags.OpenTokenId >= 0 && token == tags.OpenTokenId)
                {
                    _open = true;
                    _channelStart = index + 1;
                    StartedAt ??= now;
                }
                return;
            }
            StartedAt ??= now;
            if (token != tags.EndTokenId)
                return;
            _open = false;
            EndedAt = now;
            EndIndex = index;
            _closedBy = CloseCause(output, index, tags);
        }

        private string CloseCause(IList<int> output, int index, ThinkingTokenBudget tags)
        {
            IReadOnlyList<int> text = tags.ClosingTokenIds;
            bool handedOver = index - text.Count >= _channelStart;
            for (int i = 0; handedOver && i < text.Count; i++)
                handedOver = output[index - text.Count + i] == text[i];
            // A bare close (no hand-over text) is forced exactly where the budget runs out (or at the
            // line break after it); a close with text, where that text starts.
            if (text.Count > 0 && !handedOver)
                return TelemetryAttributes.ReasoningClosedByModel;
            long inChannel = index - text.Count - _channelStart;
            if (tags.TokenLimit != int.MaxValue && inChannel >= tags.TokenLimit)
                return TelemetryAttributes.ReasoningClosedByBudget;
            return _requested ?? TelemetryAttributes.ReasoningClosedByModel;
        }

        private void ObserveMessage(IList<int> output, int index, DateTime now, TokenSampler? sampler)
        {
            // The sampler's tracker parses the reasoning message out of the output it is given; asked
            // with the output up to this token, it says whether the reasoning is open after it. The model
            // writes the message's header first, so the reasoning starts where it first is.
            if (sampler == null || index + 1 < output.Count)
                return;
            bool open = sampler.InOpenReasoning(output);
            if (StartedAt == null)
            {
                if (open) StartedAt = now;
                return;
            }
            if (open)
                return;
            EndedAt = now;
            EndIndex = index;
            // The reasoning message closes on the transition's first token; a forced one is then under way.
            _closedBy = sampler.ReasoningTransitionForced
                ? _requested ?? TelemetryAttributes.ReasoningClosedByBudget
                : TelemetryAttributes.ReasoningClosedByModel;
        }
    }
}
