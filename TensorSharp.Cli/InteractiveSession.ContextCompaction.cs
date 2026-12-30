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
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Logging;
using TensorSharp.Server;

namespace TensorSharp.Cli
{
    internal sealed partial class InteractiveSession
    {
        // The summaries this session wrote, by the conversation prefix they replace: the next turn of
        // the same conversation gets the same summary (and the same prompt prefix) without writing it
        // again. The server keeps one per model in the same way (ChatGenerationPipeline).
        private readonly ContextSummaryCache _contextSummaries = new();

        /// <summary>
        /// What a turn does with a conversation that has outgrown the context window
        /// (<c>--context-compaction</c> / <c>TS_CONTEXT_COMPACTION</c>): summarize its oldest part, as
        /// the server does, or remove it. Before either existed here, such a turn failed until
        /// <c>/reset</c>.
        /// </summary>
        internal ContextCompactionOptions ContextCompaction { get; init; } = ContextCompactionOptions.Default;

        /// <summary>
        /// <paramref name="renderHistory"/> brought inside the window, the server's way
        /// (<c>ChatGenerationPipeline</c>): first a handoff summary of the oldest part (summarize mode),
        /// then, if that was not enough or could not be written, the oldest complete turns removed. The
        /// session's own history is left as it is: the summary is cached by the prefix it replaces, so
        /// the next turn renders the same prompt again, and <c>/save</c> still writes every turn.
        /// </summary>
        private List<ChatMessage> FitHistoryToContext(List<ChatMessage> renderHistory, CancellationToken cancellationToken)
        {
            int contextLimit = _model.MaxContextLength;
            if (contextLimit <= 1 || renderHistory.Count < 2)
                return renderHistory;
            int promptTokens = CountPromptTokens(renderHistory);
            int promptLimit = contextLimit - ChatGenerationPipeline.HistoryCompactionReserve(_maxTokens, contextLimit);
            if (promptTokens <= promptLimit)
                return renderHistory;

            List<ChatMessage> fitted = renderHistory;
            if (ContextCompaction.Mode == ContextCompactionMode.Summarize)
            {
                try
                {
                    ChatGenerationPipeline.ContextSummaryOutcome outcome = Summarize(
                        renderHistory, promptTokens, contextLimit, promptLimit, cancellationToken);
                    if (outcome.History != null)
                    {
                        fitted = outcome.History;
                        promptTokens = CountPromptTokens(fitted);
                        if (outcome.Written)
                            Console.WriteLine($"[context: the oldest part of the conversation was summarized ({outcome.SummaryChars} chars) "
                                + $"to fit the {contextLimit}-token window]");
                    }
                }
                catch (Exception ex) when (ex is not OperationCanceledException && !cancellationToken.IsCancellationRequested)
                {
                    Console.WriteLine($"[context: no summary could be written ({ex.Message}); removing old messages instead]");
                    _log.LogWarning(LogEventIds.PromptHistorySummarized, ex,
                        "interactive.history_summary_failed ({Error}); removing old messages instead", ex.Message);
                }
            }

            ChatGenerationPipeline.ContextHistoryWindow window = ChatGenerationPipeline.CompactHistoryForContextBudget(
                fitted, promptTokens, contextLimit, _maxTokens, preserveAllInput: false, CountPromptTokens);
            if (window.RemovedMessages > 0)
            {
                Console.WriteLine($"[context: {window.RemovedMessages} old messages removed to fit the {contextLimit}-token window]");
                _log.LogWarning(LogEventIds.PromptTruncated,
                    "interactive.history_compacted from {OriginalTokens} to {KeptTokens} tokens by removing {RemovedMessages} old messages",
                    window.OriginalPromptTokens, window.FinalPromptTokens, window.RemovedMessages);
                return window.History;
            }
            return fitted;
        }

        /// <summary>
        /// <c>/compact</c>: summarize the conversation now, keeping the latest exchange verbatim (and the
        /// user's earlier words inside the summary, as the automatic step does), and continue from that.
        /// Codex's command of the same name. Unlike the automatic step this replaces the session's history:
        /// the summary is what the conversation is from here on.
        /// </summary>
        /// <summary>The running <c>/compact</c>'s cancellation: Ctrl+C stops it rather than the session.</summary>
        private CancellationTokenSource _compaction;

        /// <summary>Stop a running <c>/compact</c>; false when none is running.</summary>
        private bool CancelCompaction()
        {
            CancellationTokenSource compaction = Volatile.Read(ref _compaction);
            if (compaction == null)
                return false;
            try { compaction.Cancel(); }
            catch (ObjectDisposedException) { return false; }
            return true;
        }

        private void CompactNow()
        {
            List<ChatMessage> rendered = BuildRenderHistoryForContinuation();
            int contextLimit = _model.MaxContextLength > 1 ? _model.MaxContextLength : int.MaxValue;
            int promptLimit = contextLimit == int.MaxValue
                ? int.MaxValue
                : contextLimit - ChatGenerationPipeline.HistoryCompactionReserve(_maxTokens, contextLimit);
            int before = CountPromptTokens(rendered);
            ChatGenerationPipeline.ContextSummaryOutcome outcome;
            using var compaction = new CancellationTokenSource();
            Volatile.Write(ref _compaction, compaction);
            try
            {
                string arch = _model.Config.Architecture;
                outcome = ChatGenerationPipeline.SummarizeHistoryNowAsync(
                    rendered, contextLimit, promptLimit, CountPromptTokens, CountPlainTokens, _tools, _enableThinking,
                    ChatGenerationPipeline.ReasonsWhetherAsked(arch, false, _model.Config.ChatTemplate), _contextSummaries, WriteSummary,
                    compaction.Token).GetAwaiter().GetResult();
            }
            catch (OperationCanceledException) when (compaction.IsCancellationRequested)
            {
                Console.WriteLine();
                Console.WriteLine("Compaction cancelled; the conversation is unchanged.");
                return;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                Console.WriteLine($"Could not compact the conversation: {ex.Message}");
                return;
            }
            finally
            {
                Volatile.Write(ref _compaction, null);
            }
            if (outcome.History == null)
            {
                Console.WriteLine("Nothing to compact: the conversation is only its latest exchange.");
                return;
            }
            int instructions = 0;
            while (instructions < outcome.History.Count && outcome.History[instructions].Role is "system" or "developer")
                instructions++;
            _history.Clear();
            _history.AddRange(outcome.History.Skip(instructions));
            int after = CountPromptTokens(BuildRenderHistoryForContinuation());
            Console.WriteLine($"Compacted: {before} -> {after} prompt tokens (summary of {outcome.SummaryChars} chars).");
            _log.LogInformation(LogEventIds.PromptHistorySummarized,
                "interactive.compact {Before} -> {After} prompt tokens, summary {SummaryChars} chars", before, after, outcome.SummaryChars);
        }

        private ChatGenerationPipeline.ContextSummaryOutcome Summarize(
            List<ChatMessage> history, int promptTokens, int contextLimit, int promptLimit, CancellationToken cancellationToken)
        {
            string arch = _model.Config.Architecture;
            return ChatGenerationPipeline.SummarizeHistoryForContextAsync(
                history, promptTokens, contextLimit, promptLimit, CountPromptTokens, CountPlainTokens,
                _tools, _enableThinking, ChatGenerationPipeline.ReasonsWhetherAsked(arch, false, _model.Config.ChatTemplate), _contextSummaries,
                WriteSummary, cancellationToken,
                candidate => ChatGenerationPipeline.DropCompactionKeepsSummary(candidate, contextLimit, _maxTokens, CountPromptTokens))
                .GetAwaiter().GetResult();
        }

        private int CountPromptTokens(List<ChatMessage> messages) =>
            _renderer.RenderToTokens(_model.Tokenizer, _model.Config.ChatTemplate, messages, _model.Config.Architecture,
                addGenerationPrompt: true, tools: _tools, enableThinking: _enableThinking).Count;

        private int CountPlainTokens(List<ChatMessage> messages) =>
            _renderer.RenderToTokens(_model.Tokenizer, _model.Config.ChatTemplate, messages, _model.Config.Architecture,
                addGenerationPrompt: true, tools: null, enableThinking: false).Count;

        /// <summary>
        /// One generation of a summary, through the session's engine (so its prefill reuses the
        /// conversation's cached prefix) and not shown: the reply's content, reasoning and any tool call
        /// left out.
        /// </summary>
        private Task<string> WriteSummary(List<ChatMessage> messages, List<ToolFunction> tools, bool enableThinking,
            int maxTokens, CancellationToken cancellationToken)
        {
            string arch = _model.Config.Architecture;
            List<int> prompt = _renderer.RenderToTokens(_model.Tokenizer, _model.Config.ChatTemplate, messages, arch,
                addGenerationPrompt: true, out _, out _, tools: tools, enableThinking: enableThinking);
            bool budgetThinking = ChatGenerationPipeline.ReasonsWhetherAsked(arch, enableThinking, _model.Config.ChatTemplate);
            SamplingConfig sampling = ChatGenerationPipeline.WithThinkingBudget(
                ChatGenerationPipeline.SummarySampling(_samplingConfig), _model.Tokenizer, arch,
                budgetThinking
                    ? Math.Min(ChatGenerationPipeline.SummaryThinkingAllowance, Math.Max(1, maxTokens - 1))
                    : ChatGenerationPipeline.UnrequestedThinkingBudgetFor(maxTokens),
                out _, budgetThinking, prompt);
            CliInferenceSession.Result result = Inference.Generate(prompt, maxTokens, sampling,
                cancellationToken: cancellationToken, requestId: $"cli-compact-{Guid.NewGuid():N}",
                enablePrefixCache: PrefixCacheEnabled,
                sharedPrefixTokens: CliSharedPrefix.MatchingLength(_sharedPrefix, prompt));
            var bytes = new List<byte>();
            foreach (int token in result.Tokens)
                _model.Tokenizer.AppendReplyTokenBytes(token, bytes, first: bytes.Count == 0);
            string text = Encoding.UTF8.GetString(bytes.ToArray());
            IOutputParser parser = CliOutputParser.Create(arch, enableThinking, tools,
                CliOutputParser.PromptTail(arch, _model.Config.ChatTemplate, _model.Tokenizer, prompt));
            var content = new StringBuilder();
            ParsedOutput parsed = parser.Add(text, false);
            content.Append(parsed?.Content);
            content.Append(parser.Add(string.Empty, true)?.Content);
            return Task.FromResult(content.ToString());
        }
    }
}
