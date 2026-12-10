// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Telemetry;

namespace TensorSharp.Server
{
    /// <summary>
    /// Context compaction by summary — OpenAI Codex's local compaction (codex-rs/core/src/compact.rs),
    /// adapted to a server that most clients drive statelessly.
    ///
    /// <para>
    /// <b>What it replaces.</b> A conversation whose prompt outgrew the window used to lose its oldest
    /// turns and tool rounds outright (<see cref="CompactHistoryForContext"/>): the model went on with
    /// no record that they had happened — the decisions made, the files written, the user's stated
    /// preferences — and on a long agent task it repeated work it had already done. Codex instead asks
    /// the model for a handoff summary of what it is about to lose and carries that summary forward.
    /// </para>
    /// <para>
    /// <b>What is the same as Codex.</b> The compaction prompt and the summary prefix are Codex's,
    /// verbatim; the summary is installed as a user turn; the request that writes it is the conversation
    /// itself followed by the prompt as the last user turn; a later compaction summarises the earlier
    /// summary along with what followed it; the user's own earlier words are kept verbatim within a
    /// budget (Codex's 20,000 tokens, bounded here by an eighth of the prompt budget), head and tail
    /// when one is too long; and compaction runs before a turn and between the tool rounds of one.
    /// </para>
    /// <para>
    /// <b>What differs, and why.</b> (1) The newest messages stay verbatim — the latest request and its
    /// newest tool round always, and as many earlier messages as fit half of the prompt budget — rather
    /// than only user messages: a tool result has to follow the call that asked for it for a chat
    /// template to render it, and the small windows local models run in leave the summary less to work
    /// with than Codex's 272k. (2) The summary is remembered by the content of the messages it covers
    /// (<see cref="ContextSummaryCache"/>), because a stateless client sends its whole original history
    /// with every request: the next request of the conversation finds the same summary and renders the
    /// same prompt prefix, which keeps the KV prefix cache warm and writes no second summary until the
    /// conversation overflows again. (3) The summary request keeps the conversation's tool declarations
    /// and cache scope (Codex sends none) so its prefill reuses the conversation's cached prefix; a
    /// request that cannot fit, or carries media, or produces no text reads a transcript instead, folded
    /// chunk by chunk, rather than dropping its oldest items as Codex does on overflow.
    /// </para>
    /// </summary>
    internal sealed partial class ChatGenerationPipeline
    {
        /// <summary>The operator's choice (<c>--context-compaction</c>).</summary>
        internal ContextCompactionOptions ContextCompaction { get; set; } = ContextCompactionOptions.Default;

        private readonly ContextSummaryCache _contextSummaries = new();

        /// <summary>The summaries written so far (tests).</summary>
        internal ContextSummaryCache ContextSummaries => _contextSummaries;

        /// <summary>What a new summary aims to leave the prompt at, as a share of the prompt budget, so the
        /// conversation has room to grow for a while before it compacts again.</summary>
        internal const double SummaryTargetFraction = 0.5;

        /// <summary>The longest summary asked for. Codex sets no cap; a local model in a small window
        /// needs one so the summary cannot take the room it was written to make.</summary>
        internal static int SummaryTokenBudget(int contextLimit) => Math.Clamp(contextLimit / 10, 256, 2048);

        /// <summary>Thinking a summary request may spend on a family that reasons first.</summary>
        internal const int SummaryThinkingAllowance = 1024;

        /// <summary>Characters of the user's earlier messages kept verbatim: Codex's 20,000 tokens
        /// (<c>COMPACT_USER_MESSAGE_MAX_TOKENS</c>), never more than an eighth of the prompt budget,
        /// at Codex's four bytes a token.</summary>
        internal static int RetainedUserCharBudget(int promptLimit) => 4 * Math.Min(20_000, Math.Max(0, promptLimit / 8));

        /// <summary>The longest single message a transcript carries; the middle of a longer one is cut.</summary>
        internal const int TranscriptMessageMaxChars = 16_000;

        /// <summary>
        /// Where a conversation can be cut for a summary: after its leading instructions, at the start of a
        /// turn (a genuine user request) or of a tool round (an assistant generation), never past the
        /// start of the active request's newest round.
        /// </summary>
        /// <param name="InstructionCount">Leading system/developer messages; never summarised.</param>
        /// <param name="ProtectedStart">The newest round's first message; the last possible boundary.</param>
        /// <param name="Boundaries">Candidate boundaries, ascending.</param>
        /// <param name="Keys"><c>Keys[k]</c> names <c>history[InstructionCount .. InstructionCount + k)</c>.</param>
        internal sealed record ContextSummaryLayout(
            int InstructionCount,
            int ProtectedStart,
            IReadOnlyList<int> Boundaries,
            string[] Keys)
        {
            /// <summary>The key of the prefix a summary at <paramref name="boundary"/> covers.</summary>
            internal string KeyFor(int boundary) => Keys[boundary - InstructionCount];
        }

        /// <summary>A history with a summary in place of what it covers.</summary>
        /// <param name="History">The prompt history.</param>
        /// <param name="TailOffset">Where the boundary message landed in <paramref name="History"/>.</param>
        internal readonly record struct AppliedContextSummary(List<ChatMessage> History, int TailOffset);

        /// <summary>The boundaries of <paramref name="history"/>, or null when nothing can be summarised.</summary>
        internal static ContextSummaryLayout? AnalyzeForSummary(IReadOnlyList<ChatMessage> history)
        {
            if (history == null || history.Count < 2)
                return null;
            int instructionCount = 0;
            while (instructionCount < history.Count && IsInstructionRole(history[instructionCount]?.Role))
                instructionCount++;

            int latestUser = -1;
            for (int i = history.Count - 1; i >= instructionCount; i--)
            {
                if (IsGenuineUserMessage(history, i))
                {
                    latestUser = i;
                    break;
                }
            }

            // The newest round of the active request is never summarised: it is normally the call the
            // model is waiting on and its result. With no round yet, the request itself is the limit.
            int floor = latestUser >= 0 ? latestUser : instructionCount;
            int protectedStart = latestUser >= 0 ? latestUser : history.Count - 1;
            for (int i = history.Count - 1; i > floor; i--)
            {
                if (IsAssistantRole(history[i]?.Role))
                {
                    protectedStart = i;
                    break;
                }
            }

            var boundaries = new List<int>();
            for (int b = instructionCount + 1; b <= protectedStart && b < history.Count; b++)
            {
                if (history[b] is ContextSummaryMessage or ContextSummaryAcknowledgement)
                    continue;
                if (IsGenuineUserMessage(history, b) || IsAssistantRole(history[b]?.Role))
                    boundaries.Add(b);
            }
            if (boundaries.Count == 0)
                return null;
            return new ContextSummaryLayout(instructionCount, protectedStart, boundaries,
                ContextHistoryKeys.PrefixKeys(history, instructionCount));
        }

        /// <summary>
        /// <paramref name="history"/> with <paramref name="summary"/> in place of
        /// <c>history[InstructionCount .. boundary)</c>: the leading instructions (and any instruction the
        /// covered part held), the summary turn with the user's retained words, an acknowledgement when the
        /// next message is a user turn, the request the kept part belongs to when the cut falls inside a
        /// turn, then everything from the boundary on. A pure function of its arguments, so the same
        /// summary at the same boundary renders the same prompt on every request.
        /// </summary>
        internal static AppliedContextSummary ApplySummary(IReadOnlyList<ChatMessage> history,
            ContextSummaryLayout layout, int boundary, string summary, int retainedUserChars)
        {
            int start = layout.InstructionCount;
            var result = new List<ChatMessage>(history.Count - boundary + start + 4);
            for (int i = 0; i < start; i++)
                result.Add(history[i]);
            // An instruction inside the covered part is policy, not conversation: it stays.
            for (int i = start; i < boundary; i++)
            {
                if (IsInstructionRole(history[i]?.Role))
                    result.Add(history[i]);
            }

            // When the cut falls inside a turn, that turn's request is shown again verbatim so the kept
            // rounds still answer something.
            int turnUser = -1;
            if (!IsGenuineUserMessage(history, boundary))
            {
                for (int i = boundary - 1; i >= start; i--)
                {
                    if (IsGenuineUserMessage(history, i))
                    {
                        turnUser = i;
                        break;
                    }
                }
            }

            // Codex keeps the user's earlier messages, newest first until the budget is spent, then puts
            // them back in order; a message that does not fit whole keeps its head and tail.
            var retained = new List<string>();
            int remaining = Math.Max(0, retainedUserChars);
            for (int i = boundary - 1; i >= start && remaining > 0; i--)
            {
                if (i == turnUser || !IsGenuineUserMessage(history, i))
                    continue;
                string text = (history[i].Content ?? string.Empty).Trim();
                if (text.Length == 0)
                    continue;
                if (text.Length > remaining)
                    text = ContextCompactionText.TruncateMiddle(text, remaining);
                retained.Add(text);
                remaining -= text.Length;
            }
            retained.Reverse();

            result.Add(new ContextSummaryMessage
            {
                Role = "user",
                Content = ContextCompactionText.SummaryTurn(summary, retained),
            });
            ChatMessage next = turnUser >= 0 ? history[turnUser] : history[boundary];
            if (IsUserRole(next?.Role))
            {
                result.Add(new ContextSummaryAcknowledgement
                {
                    Role = "assistant",
                    Content = ContextCompactionText.Acknowledgement,
                });
            }
            if (turnUser >= 0)
                result.Add(history[turnUser]);
            int tailOffset = result.Count;
            for (int i = boundary; i < history.Count; i++)
                result.Add(history[i]);
            return new AppliedContextSummary(result, tailOffset);
        }

        /// <summary>The newest boundary with a finished summary, or -1.</summary>
        internal static int FindSummarizedBoundary(ContextSummaryLayout layout, ContextSummaryCache cache, out string summary)
        {
            for (int k = layout.Boundaries.Count - 1; k >= 0; k--)
            {
                int boundary = layout.Boundaries[k];
                if (cache.TryGetCompleted(layout.KeyFor(boundary), out summary))
                    return boundary;
            }
            summary = string.Empty;
            return -1;
        }

        /// <summary>
        /// The earliest boundary past <paramref name="after"/> whose compacted prompt, with a summary of
        /// <paramref name="summaryTokens"/>, fits <paramref name="targetTokens"/>; the last boundary when
        /// none does; -1 when there is no boundary past <paramref name="after"/>. Binary search: the
        /// prompt shrinks as the boundary moves on.
        /// </summary>
        internal static int ChooseSummaryBoundary(IReadOnlyList<ChatMessage> history, ContextSummaryLayout layout,
            int after, int targetTokens, int summaryTokens, int retainedUserChars, Func<List<ChatMessage>, int> countPromptTokens)
        {
            var candidates = layout.Boundaries.Where(b => b > after).ToList();
            if (candidates.Count == 0)
                return -1;
            int lo = 0, hi = candidates.Count - 1, best = -1;
            while (lo <= hi)
            {
                int mid = lo + (hi - lo) / 2;
                List<ChatMessage> candidate = ApplySummary(history, layout, candidates[mid], string.Empty, retainedUserChars).History;
                if (countPromptTokens(candidate) + summaryTokens <= targetTokens)
                {
                    best = mid;
                    hi = mid - 1;
                }
                else
                {
                    lo = mid + 1;
                }
            }
            return candidates[best >= 0 ? best : candidates.Count - 1];
        }

        /// <summary>The result of <see cref="SummarizeHistoryForContextAsync"/>.</summary>
        /// <param name="History">The prompt history with the summary in place, or null when nothing changed.</param>
        /// <param name="Boundary">The original index the summary reaches.</param>
        /// <param name="Written">True when this request wrote (or waited for) a new summary; false when it reused one.</param>
        internal readonly record struct ContextSummaryOutcome(List<ChatMessage>? History, int Boundary, bool Written, int SummaryChars);

        /// <summary>Runs one generation that must produce a summary and returns its text.</summary>
        internal delegate Task<string> ContextSummaryWriter(
            List<ChatMessage> messages, List<ToolFunction>? tools, bool enableThinking, int maxTokens, CancellationToken cancellationToken);

        /// <summary>
        /// Bring an over-budget history back inside <paramref name="promptLimit"/> with a summary: reuse the
        /// newest summary this conversation already has when that is enough, else write one covering as
        /// much more as it takes to reach <see cref="SummaryTargetFraction"/> of the budget. Returns a null
        /// history when the prompt already fits or there is nothing to summarise; the caller's drop
        /// compaction then does what it always did.
        /// </summary>
        internal static async Task<ContextSummaryOutcome> SummarizeHistoryForContextAsync(
            List<ChatMessage> history,
            int promptTokens,
            int contextLimit,
            int promptLimit,
            Func<List<ChatMessage>, int> countPromptTokens,
            Func<List<ChatMessage>, int> countPlainTokens,
            List<ToolFunction>? tools,
            bool enableThinking,
            bool reasonsRegardless,
            ContextSummaryCache cache,
            ContextSummaryWriter write,
            CancellationToken cancellationToken,
            Func<List<ChatMessage>, bool>? keepsSummary = null)
        {
            if (promptLimit <= 0 || promptTokens <= promptLimit)
                return default;
            ContextSummaryLayout? layout = AnalyzeForSummary(history);
            if (layout == null)
                return default;
            int summaryTokens = SummaryTokenBudget(contextLimit);
            int retainedChars = RetainedCharsFor(history, layout, promptLimit, summaryTokens, countPromptTokens);

            int previous = FindSummarizedBoundary(layout, cache, out string previousSummary);
            List<ChatMessage>? reused = null;
            if (previous >= 0)
            {
                reused = ApplySummary(history, layout, previous, previousSummary, retainedChars).History;
                if (countPromptTokens(reused) <= promptLimit)
                    return new ContextSummaryOutcome(reused, previous, Written: false, previousSummary.Length);
            }

            int target = Math.Max(1, (int)(promptLimit * SummaryTargetFraction));
            int boundary = ChooseSummaryBoundary(history, layout, previous, target, summaryTokens, retainedChars, countPromptTokens);
            if (boundary < 0)
            {
                return reused != null
                    ? new ContextSummaryOutcome(reused, previous, Written: false, previousSummary.Length)
                    : default;
            }

            // A summary the drop compaction that follows would remove again (the instructions and the latest
            // request leave it no room) costs a generation on every turn and keeps nothing: measured on a
            // 1,950-token CLI prompt in a 2,048 window, each turn wrote one and lost it. Ask first, with a
            // stand-in of the summary's full budget.
            if (keepsSummary != null && !keepsSummary(
                    ApplySummary(history, layout, boundary, SummaryStandIn(summaryTokens), retainedChars).History))
                return default;

            string summary = await cache.GetOrWriteAsync(layout.KeyFor(boundary), () => WriteSummaryAsync(
                history, layout, previous, previousSummary, boundary, contextLimit, summaryTokens, retainedChars,
                countPromptTokens, countPlainTokens, tools, enableThinking, reasonsRegardless, write, cancellationToken),
                cancellationToken).ConfigureAwait(false);
            List<ChatMessage> compacted = ApplySummary(history, layout, boundary, summary, retainedChars).History;
            return new ContextSummaryOutcome(compacted, boundary, Written: true, summary.Length);
        }

        /// <summary>
        /// The budget for the user's own earlier words inside the summary turn: Codex's
        /// (<see cref="RetainedUserCharBudget"/>), unless the part no compaction can remove (the
        /// instructions and the latest request with its rounds) leaves less room than that beside the
        /// summary; then half of that room. A phone's shared prompt can be 6-7k tokens of an 8k window,
        /// and words kept there would push the summary itself out. Depends only on parts every turn of a
        /// conversation renders alike, so a reused summary renders the same prompt again.
        /// </summary>
        internal static int RetainedCharsFor(IReadOnlyList<ChatMessage> history, ContextSummaryLayout layout,
            int promptLimit, int summaryTokens, Func<List<ChatMessage>, int> countPromptTokens)
        {
            int budget = RetainedUserCharBudget(promptLimit);
            if (layout.InstructionCount == 0)
                return budget;
            // With an empty user turn after them: some templates refuse a conversation of instructions alone.
            var instructions = new List<ChatMessage>(layout.InstructionCount + 1);
            for (int i = 0; i < layout.InstructionCount; i++)
                instructions.Add(history[i]);
            instructions.Add(new ChatMessage { Role = "user", Content = string.Empty });
            int instructionTokens = countPromptTokens(instructions);
            long room = (long)promptLimit - instructionTokens - summaryTokens;
            return (int)Math.Clamp(room * 2, 0, budget);   // half the room, at about four characters a token
        }

        /// <summary>Text the size of a whole summary, for measuring a prompt before the summary exists.</summary>
        internal static string SummaryStandIn(int summaryTokens) =>
            string.Join(' ', Enumerable.Repeat("x", Math.Max(1, summaryTokens)));

        /// <summary>
        /// Whether <see cref="CompactHistoryForContextBudget"/> keeps a summary in <paramref name="candidate"/>:
        /// the check <see cref="SummarizeHistoryForContextAsync"/> makes before it writes one.
        /// </summary>
        internal static bool DropCompactionKeepsSummary(List<ChatMessage> candidate, int contextLimit,
            int requestedGenerationTokens, Func<List<ChatMessage>, int> countPromptTokens)
        {
            try
            {
                ContextHistoryWindow window = CompactHistoryForContextBudget(candidate, countPromptTokens(candidate),
                    contextLimit, requestedGenerationTokens, preserveAllInput: false, countPromptTokens);
                return window.History.Any(m => m is ContextSummaryMessage);
            }
            catch (PromptContextOverflowException)
            {
                return false;
            }
        }

        /// <summary>
        /// Summarize everything before the active request's newest round, whatever the prompt's size: a
        /// compaction the user asked for (the CLI's <c>/compact</c>, Codex's command of the same name). The
        /// user's retained words get the budget <paramref name="promptLimit"/> gives them. Returns a null
        /// history when that part holds nothing to summarize: only the request the kept round answers
        /// (shown again anyway) or an earlier summary.
        /// </summary>
        internal static async Task<ContextSummaryOutcome> SummarizeHistoryNowAsync(
            List<ChatMessage> history,
            int contextLimit,
            int promptLimit,
            Func<List<ChatMessage>, int> countPromptTokens,
            Func<List<ChatMessage>, int> countPlainTokens,
            List<ToolFunction>? tools,
            bool enableThinking,
            bool reasonsRegardless,
            ContextSummaryCache cache,
            ContextSummaryWriter write,
            CancellationToken cancellationToken)
        {
            ContextSummaryLayout? layout = AnalyzeForSummary(history);
            if (layout == null)
                return default;
            int boundary = layout.Boundaries[^1];
            if (!CoversConversation(history, layout, boundary))
                return default;
            int summaryTokens = SummaryTokenBudget(contextLimit);
            int retainedChars = RetainedCharsFor(history, layout, promptLimit, summaryTokens, countPromptTokens);

            int previous = FindSummarizedBoundary(layout, cache, out string previousSummary);
            if (previous == boundary)
            {
                List<ChatMessage> reused = ApplySummary(history, layout, previous, previousSummary, retainedChars).History;
                return new ContextSummaryOutcome(reused, previous, Written: false, previousSummary.Length);
            }
            string summary = await cache.GetOrWriteAsync(layout.KeyFor(boundary), () => WriteSummaryAsync(
                history, layout, previous, previousSummary, boundary, contextLimit, summaryTokens, retainedChars,
                countPromptTokens, countPlainTokens, tools, enableThinking, reasonsRegardless, write, cancellationToken),
                cancellationToken).ConfigureAwait(false);
            List<ChatMessage> compacted = ApplySummary(history, layout, boundary, summary, retainedChars).History;
            return new ContextSummaryOutcome(compacted, boundary, Written: true, summary.Length);
        }

        /// <summary>
        /// Whether <c>history[InstructionCount .. boundary)</c> holds conversation a summary would replace:
        /// a message that is not an instruction, not an earlier summary or its acknowledgement, and not the
        /// request that <see cref="ApplySummary"/> shows again because the kept round answers it.
        /// </summary>
        private static bool CoversConversation(IReadOnlyList<ChatMessage> history, ContextSummaryLayout layout, int boundary)
        {
            int turnUser = -1;
            if (!IsGenuineUserMessage(history, boundary))
            {
                for (int i = boundary - 1; i >= layout.InstructionCount; i--)
                {
                    if (IsGenuineUserMessage(history, i))
                    {
                        turnUser = i;
                        break;
                    }
                }
            }
            for (int i = layout.InstructionCount; i < boundary; i++)
            {
                if (i == turnUser || IsInstructionRole(history[i]?.Role)
                    || history[i] is ContextSummaryMessage or ContextSummaryAcknowledgement)
                    continue;
                return true;
            }
            return false;
        }

        /// <summary>
        /// Write the summary of <c>history[InstructionCount .. boundary)</c>. First as Codex does: the
        /// conversation as the model last saw it (with the earlier summary in place) up to the boundary,
        /// then the compaction prompt as the last user turn — with the conversation's tools and thinking
        /// switch, so the prefill reuses its cached prefix. When that request cannot fit the window,
        /// carries media, or yields no text, a transcript of the same messages is summarised instead, a
        /// chunk at a time, each fold carrying the summary so far.
        /// </summary>
        private static async Task<string> WriteSummaryAsync(
            List<ChatMessage> history, ContextSummaryLayout layout, int previous, string previousSummary, int boundary,
            int contextLimit, int summaryTokens, int retainedChars,
            Func<List<ChatMessage>, int> countPromptTokens, Func<List<ChatMessage>, int> countPlainTokens,
            List<ToolFunction>? tools, bool enableThinking, bool reasonsRegardless,
            ContextSummaryWriter write, CancellationToken cancellationToken)
        {
            List<ChatMessage> source;
            int cut;
            if (previous >= 0)
            {
                AppliedContextSummary applied = ApplySummary(history, layout, previous, previousSummary, retainedChars);
                source = applied.History;
                cut = applied.TailOffset + (boundary - previous);
            }
            else
            {
                source = history;
                cut = boundary;
            }

            List<ChatMessage> request = WithCompactionPrompt(source.Take(cut).ToList());
            bool thinks = enableThinking || reasonsRegardless;
            int allowance = thinks ? SummaryThinkingAllowance : 0;
            if (!request.Any(HasMediaAttachments)
                && countPromptTokens(request) + summaryTokens + allowance <= contextLimit - 1)
            {
                string direct = await write(request, tools, enableThinking, summaryTokens + allowance, cancellationToken)
                    .ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(direct))
                    return direct.Trim();
            }

            // A transcript: the earlier summary carried in front, then the covered messages it does not
            // already cover, folded into the summary one window-sized chunk at a time.
            int from = previous >= 0 ? previous : layout.InstructionCount;
            var entries = new List<string>();
            for (int i = from; i < boundary; i++)
            {
                if (IsInstructionRole(history[i]?.Role))
                    continue;
                entries.Add(TranscriptEntry(history[i]));
            }
            string? carried = previous >= 0 ? previousSummary : null;
            int plainAllowance = reasonsRegardless ? SummaryThinkingAllowance : 0;
            int chunkLimit = contextLimit - 1 - summaryTokens - plainAllowance;
            int index = 0;
            while (index < entries.Count)
            {
                cancellationToken.ThrowIfCancellationRequested();
                // The carried summary and the prompt alone must leave room for some of the transcript.
                if (countPlainTokens(TranscriptRequest(carried, TranscriptFloor)) > chunkLimit)
                    throw new InvalidOperationException(
                        $"The {contextLimit}-token window leaves no room to fold the conversation into a summary.");
                var chunk = new StringBuilder();
                int taken = 0;
                while (index + taken < entries.Count)
                {
                    string entry = entries[index + taken];
                    int before = chunk.Length;
                    if (chunk.Length > 0)
                        chunk.Append("\n\n");
                    chunk.Append(entry);
                    if (countPlainTokens(TranscriptRequest(carried, chunk.ToString())) <= chunkLimit)
                    {
                        taken++;
                        continue;
                    }
                    chunk.Length = before;
                    if (taken == 0)
                    {
                        // One message larger than a whole chunk: its head and tail, shortened until it fits
                        // (or until the truncation marker stops it shrinking; then the floor, which fits).
                        string single = entry;
                        while (countPlainTokens(TranscriptRequest(carried, single)) > chunkLimit)
                        {
                            string shorter = ContextCompactionText.TruncateMiddle(single, single.Length * 3 / 4);
                            if (shorter.Length >= single.Length)
                            {
                                single = TranscriptFloor;
                                break;
                            }
                            single = shorter;
                        }
                        chunk.Append(single);
                        taken = 1;
                    }
                    break;
                }
                index += taken;
                string folded = await write(TranscriptRequest(carried, chunk.ToString()), null, false,
                    summaryTokens + plainAllowance, cancellationToken).ConfigureAwait(false);
                if (!string.IsNullOrWhiteSpace(folded))
                    carried = folded.Trim();
            }
            if (string.IsNullOrWhiteSpace(carried))
                throw new InvalidOperationException("The model produced no summary of the conversation.");
            return carried!;
        }

        /// <summary>What stands for a message too long for any chunk once shortening stops helping.</summary>
        private const string TranscriptFloor = "[a message too long to include]";

        private static List<ChatMessage> TranscriptRequest(string? carried, string transcript) =>
            new() { new ChatMessage { Role = "user", Content = ContextCompactionText.TranscriptRequest(carried, transcript) } };

        /// <summary>
        /// The compaction prompt as the request's last user turn. When the request already ends on a user
        /// turn the prompt joins it, so a template that requires alternating roles still renders it.
        /// </summary>
        internal static List<ChatMessage> WithCompactionPrompt(List<ChatMessage> request)
        {
            if (request.Count > 0 && IsUserRole(request[^1]?.Role))
            {
                ChatMessage last = request[^1];
                request[^1] = new HostContinuationMessage
                {
                    Role = "user",
                    Content = (last.Content ?? string.Empty).TrimEnd() + "\n\n" + ContextCompactionText.CompactionPrompt,
                };
                return request;
            }
            request.Add(new HostContinuationMessage { Role = "user", Content = ContextCompactionText.CompactionPrompt });
            return request;
        }

        /// <summary>One message of a transcript: who spoke, what they said, the calls they made, and a note
        /// for each attachment (a transcript carries no pixels or audio).</summary>
        internal static string TranscriptEntry(ChatMessage message)
        {
            string role = message?.Role?.ToLowerInvariant() switch
            {
                "assistant" => "assistant",
                "tool" => "tool result",
                "user" when message is ContextSummaryMessage => "earlier summary",
                "user" when message is HostContinuationMessage => "host",
                var other => other ?? "message",
            };
            var text = new StringBuilder("[").Append(role).Append("]: ");
            text.Append(ContextCompactionText.TruncateMiddle((message?.Content ?? string.Empty).Trim(), TranscriptMessageMaxChars));
            if (message?.ToolCalls is { Count: > 0 } calls)
            {
                foreach (ToolCall call in calls)
                    text.Append("\n[tool call]: ").Append(ContextCompactionText.TruncateMiddle(call.ToString(), 2_000));
            }
            int images = message?.ImagePaths?.Count ?? 0;
            int audio = message?.AudioPaths?.Count ?? 0;
            int video = message?.VideoFilePaths?.Count ?? 0;
            int files = message?.TextFilePaths?.Count ?? 0;
            if (images > 0) text.Append("\n[").Append(images).Append(" image(s) attached]");
            if (audio > 0) text.Append("\n[").Append(audio).Append(" audio clip(s) attached]");
            if (video > 0) text.Append("\n[").Append(video).Append(" video(s) attached]");
            if (files > 0) text.Append("\n[").Append(files).Append(" file(s) attached]");
            return text.ToString();
        }

        private static bool HasMediaAttachments(ChatMessage message) =>
            message != null && ((message.ImagePaths?.Count ?? 0) > 0 || (message.AudioPaths?.Count ?? 0) > 0
                || (message.VideoFilePaths?.Count ?? 0) > 0 || message.IsVideo);

        /// <summary>
        /// One summary generation on the loaded model: a fresh session (the conversation's transcripts are
        /// not touched), the conversation's cache scope (its cached prefix is reused), no grammar, no stop
        /// sequences, and compaction itself switched off. Returns the reply's content; reasoning and any
        /// tool call are discarded.
        /// </summary>
        private async Task<string> GenerateContextSummaryAsync(
            string architecture, List<ChatMessage> messages, List<ToolFunction>? tools, bool enableThinking, int maxTokens,
            string cacheScope, SamplingConfig? sampling, CancellationToken cancellationToken)
        {
            SamplingConfig config = SummarySampling(sampling);

            using var session = new ChatSession("__context_compaction__", sharedAcrossConversations: true);
            var turn = new ChatTurnContext
            {
                CacheScope = cacheScope,
                OperationName = TelemetryAttributes.OperationContextCompaction,
                IsContextCompaction = true,
                ThinkingTokenLimit = enableThinking ? SummaryThinkingAllowance : null,
            };
            IOutputParser parser = OutputParserFactory.Create(architecture);
            parser.Init(enableThinking, tools);
            var content = new StringBuilder();
            void Append(ParsedOutput? delta)
            {
                if (delta != null && !string.IsNullOrEmpty(delta.Content))
                    content.Append(delta.Content);
            }
            await foreach (ChatStreamUpdate update in ChatStreamWithMetricsAsync(
                session, messages, maxTokens, cancellationToken, config, tools, enableThinking, turn).ConfigureAwait(false))
            {
                if (update.Done)
                    continue;
                if (update.RawGenerationSuffix != null)
                    parser.SetGenerationPromptSuffix(update.RawGenerationSuffix);
                if (update.IsParsed)
                    content.Append(update.Piece ?? string.Empty);
                else if (!string.IsNullOrEmpty(update.Piece))
                    Append(parser.Add(update.Piece, false));
            }
            Append(parser.Add(string.Empty, true));
            return content.ToString();
        }

        /// <summary>
        /// The conversation's sampling for a summary, without what constrains the conversation's own
        /// replies: a grammar, stop sequences, a first-token allow list, an EOS override, a length and
        /// thinking budgets.
        /// </summary>
        internal static SamplingConfig SummarySampling(SamplingConfig? sampling)
        {
            SamplingConfig config = sampling?.Clone() ?? new SamplingConfig();
            config.Grammar = null;
            config.StopSequences = null;
            config.FirstTokenAllowList = null;
            config.IgnoreEos = false;
            config.MaxTokens = 0;
            config.ThinkingBudget = null;
            config.MessageThinkingBudget = null;
            return config;
        }

        /// <summary>
        /// The pipeline's step: when <see cref="ContextCompaction"/> summarises and the prompt is over
        /// budget, returns the summarised history (null otherwise). The engine's preparation hold is let go
        /// while a summary is written, since that is itself a request the engine must admit.
        /// </summary>
        private async Task<List<ChatMessage>?> TrySummarizeForContextAsync(
            ModelBase model, ChatSession session, List<ChatMessage> history, int promptTokens, int contextLimit, int maxTokens,
            Func<List<ChatMessage>, int> countPromptTokens, Func<List<ChatMessage>, int> countPlainTokens,
            List<ToolFunction>? tools, bool enableThinking, SamplingConfig? sampling, ChatTurnContext turnContext,
            PreparationHold preparing, CancellationToken cancellationToken)
        {
            if (ContextCompaction.Mode != ContextCompactionMode.Summarize || turnContext.IsContextCompaction || contextLimit <= 1)
                return null;
            int promptLimit = contextLimit - HistoryCompactionReserve(maxTokens, contextLimit);
            if (promptTokens <= promptLimit)
                return null;

            string architecture = model.Config.Architecture;
            var stopwatch = Stopwatch.StartNew();
            ContextSummaryOutcome outcome;
            try
            {
                preparing.Release();
                outcome = await SummarizeHistoryForContextAsync(
                    history, promptTokens, contextLimit, promptLimit, countPromptTokens, countPlainTokens,
                    tools, enableThinking, ReasonsWhetherAsked(architecture, false), _contextSummaries,
                    (messages, requestTools, thinking, budget, ct) => GenerateContextSummaryAsync(
                        architecture, messages, requestTools, thinking, budget, turnContext.CacheScope, sampling, ct),
                    cancellationToken,
                    candidate => DropCompactionKeepsSummary(candidate, contextLimit, maxTokens, countPromptTokens)).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException && !cancellationToken.IsCancellationRequested
                && ex is not ModelUnloadedException)
            {
                // Not silent: the drop compaction that follows loses these turns with no record, and the
                // operator must be able to see that it happened and why.
                _logger.LogWarning(LogEventIds.PromptHistorySummarized, ex,
                    "prompt.history_summary_failed ({Error}); removing old messages instead (contextLimit={ContextLimit}, promptTokens={PromptTokens}, sessionId={SessionId})",
                    ex.Message, contextLimit, promptTokens, session?.Id ?? "(none)");
                return null;
            }
            finally
            {
                preparing.Resume();
            }

            if (outcome.History == null)
                return null;
            _logger.LogInformation(LogEventIds.PromptHistorySummarized,
                "prompt.history_summarized {Action} a summary of {CoveredMessages} messages ({SummaryChars} chars) in {ElapsedMs} ms (contextLimit={ContextLimit}, promptTokens={PromptTokens}, promptLimit={PromptLimit}, messages {Before} -> {After}, sessionId={SessionId})",
                outcome.Written ? "wrote" : "reused", outcome.Boundary, outcome.SummaryChars,
                stopwatch.ElapsedMilliseconds, contextLimit, promptTokens, promptLimit, history.Count, outcome.History.Count,
                session?.Id ?? "(none)");
            return outcome.History;
        }

        /// <summary>
        /// The engine's preparation hold (<see cref="InferenceEngine.BeginPreparation"/>) as something that
        /// can be let go and taken again: a summary written in the middle of preparing a request is itself
        /// a request the engine has to start.
        /// </summary>
        internal sealed class PreparationHold : IDisposable
        {
            private readonly InferenceEngine _engine;
            private IDisposable? _scope;

            internal PreparationHold(InferenceEngine engine)
            {
                _engine = engine;
                _scope = engine.BeginPreparation();
            }

            internal void Release()
            {
                _scope?.Dispose();
                _scope = null;
            }

            internal void Resume() => _scope ??= _engine.BeginPreparation();

            public void Dispose() => Release();
        }
    }
}
