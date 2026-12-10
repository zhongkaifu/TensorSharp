// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
//
// The compaction prompt and the summary prefix below are OpenAI Codex's
// (codex-rs/prompts/templates/compact/prompt.md and summary_prefix.md,
// https://github.com/openai/codex, Apache-2.0), used verbatim.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;

namespace TensorSharp.Server
{
    /// <summary>What the host does with a conversation that has outgrown the model's context window.</summary>
    public enum ContextCompactionMode
    {
        /// <summary>
        /// Codex's local compaction: the model writes a handoff summary of the oldest part of the
        /// conversation, and the prompt carries that summary in place of it. The newest messages, the
        /// latest request and its newest tool round stay verbatim. The default.
        /// </summary>
        Summarize,

        /// <summary>Remove the oldest complete turns and tool rounds, with no record of them.</summary>
        Drop,
    }

    /// <summary>The operator's choice of <see cref="ContextCompactionMode"/>: <c>--context-compaction</c>.</summary>
    public sealed class ContextCompactionOptions
    {
        /// <summary>The server and CLI flag.</summary>
        public const string Flag = "--context-compaction";

        /// <summary>The environment variable read when the flag is absent.</summary>
        public const string EnvVar = "TS_CONTEXT_COMPACTION";

        /// <summary>The values <see cref="Flag"/> takes, as the usage pages spell them.</summary>
        public const string Values = "summarize|drop";

        /// <summary>Summarize, the default.</summary>
        public static ContextCompactionOptions Default { get; } = new();

        /// <summary>How an overflowing conversation is brought back inside the window.</summary>
        public ContextCompactionMode Mode { get; init; } = ContextCompactionMode.Summarize;

        /// <summary>Read a mode as the flag and the variable spell it (case-insensitive).</summary>
        public static bool TryParseMode(string? value, out ContextCompactionMode mode)
        {
            switch (value?.Trim().ToLowerInvariant())
            {
                case "summarize":
                    mode = ContextCompactionMode.Summarize;
                    return true;
                case "drop":
                    mode = ContextCompactionMode.Drop;
                    return true;
                default:
                    mode = ContextCompactionMode.Summarize;
                    return false;
            }
        }

        /// <summary>
        /// The flag's value when one was given, else the variable's, else the default. An invalid value
        /// from either is an error naming where it came from, never a silent default.
        /// </summary>
        public static ContextCompactionOptions Resolve(string? flagValue, string? environmentValue)
        {
            if (flagValue != null)
            {
                if (!TryParseMode(flagValue, out ContextCompactionMode fromFlag))
                    throw new ArgumentException(
                        $"Invalid value for {Flag}: '{flagValue}'. Expected {Values}.");
                return new ContextCompactionOptions { Mode = fromFlag };
            }
            if (!string.IsNullOrWhiteSpace(environmentValue))
            {
                if (!TryParseMode(environmentValue, out ContextCompactionMode fromEnv))
                    throw new ArgumentException(
                        $"Invalid value for {EnvVar}: '{environmentValue}'. Expected {Values}.");
                return new ContextCompactionOptions { Mode = fromEnv };
            }
            return Default;
        }

        /// <summary><see cref="Resolve(string?, string?)"/> with the variable read from the process environment.</summary>
        public static ContextCompactionOptions FromEnvironment(string? flagValue = null) =>
            Resolve(flagValue, Environment.GetEnvironmentVariable(EnvVar));
    }

    /// <summary>
    /// The handoff summary a compaction put in place of the messages it covers. A user turn, as Codex
    /// installs it (<c>CompactionSummary</c>), and never a genuine request: the compactor and the turn
    /// detection treat it as host text.
    /// </summary>
    internal sealed class ContextSummaryMessage : HostContinuationMessage
    {
    }

    /// <summary>
    /// The assistant turn the host writes after a summary when the next kept message is a user turn, so a
    /// chat template that requires alternating roles still renders the compacted conversation.
    /// </summary>
    internal sealed class ContextSummaryAcknowledgement : ChatMessage
    {
    }

    /// <summary>The fixed texts of a compaction.</summary>
    internal static class ContextCompactionText
    {
        /// <summary>Codex's <c>SUMMARIZATION_PROMPT</c>, the last user turn of a compaction request.</summary>
        internal const string CompactionPrompt =
            "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.\n"
            + "\n"
            + "Include:\n"
            + "- Current progress and key decisions made\n"
            + "- Important context, constraints, or user preferences\n"
            + "- What remains to be done (clear next steps)\n"
            + "- Any critical data, examples, or references needed to continue\n"
            + "\n"
            + "Be concise, structured, and focused on helping the next LLM seamlessly continue the work.";

        /// <summary>Codex's <c>SUMMARY_PREFIX</c>: the bridge in front of every installed summary.</summary>
        internal const string SummaryPrefix =
            "Another language model started to solve this problem and produced a summary of its thinking process. "
            + "You also have access to the state of the tools that were used by that language model. Use this to build "
            + "on the work that has already been done and avoid duplicating work. Here is the summary produced by the "
            + "other language model, use the information in this summary to assist with your own analysis:";

        /// <summary>Codex's text for a compaction that produced nothing.</summary>
        internal const string NoSummary = "(no summary available)";

        /// <summary>The host's reply after a summary (<see cref="ContextSummaryAcknowledgement"/>).</summary>
        internal const string Acknowledgement = "Understood. I will continue from the summary above.";

        /// <summary>Heads the user's own earlier words, kept verbatim inside the summary turn.</summary>
        internal const string RetainedUserMessagesHeader =
            "The user's earlier messages, verbatim (oldest first; long ones are shortened in the middle):";

        /// <summary>The user turn of a summary request that reads a transcript rather than the conversation.</summary>
        internal static string TranscriptRequest(string? earlierSummary, string transcript)
        {
            var text = new StringBuilder();
            if (!string.IsNullOrWhiteSpace(earlierSummary))
            {
                text.Append("A summary of the conversation before the excerpt below:\n<summary>\n")
                    .Append(earlierSummary.Trim())
                    .Append("\n</summary>\n\n");
            }
            text.Append("The conversation so far, as a transcript:\n<transcript>\n")
                .Append(transcript)
                .Append("\n</transcript>\n\n")
                .Append(CompactionPrompt);
            return text.ToString();
        }

        /// <summary>The text of an installed summary turn: Codex's prefix, the summary, and the user's
        /// retained words when there are any.</summary>
        internal static string SummaryTurn(string summary, IReadOnlyList<string>? retainedUserMessages)
        {
            var text = new StringBuilder(SummaryPrefix).Append('\n')
                .Append(string.IsNullOrWhiteSpace(summary) ? NoSummary : summary.Trim());
            if (retainedUserMessages is { Count: > 0 })
            {
                text.Append("\n\n").Append(RetainedUserMessagesHeader);
                foreach (string message in retainedUserMessages)
                    text.Append("\n<user_message>\n").Append(message).Append("\n</user_message>");
            }
            return text.ToString();
        }

        /// <summary>
        /// Keep the head and the tail of <paramref name="text"/>, half the budget each, with Codex's
        /// <c>…N chars truncated…</c> marker between them (utils/string truncate_middle). A text within the
        /// budget is returned as it is.
        /// </summary>
        internal static string TruncateMiddle(string text, int maxChars)
        {
            if (text == null)
                return string.Empty;
            if (maxChars <= 0 || text.Length <= maxChars)
                return text;
            int head = maxChars / 2;
            int tail = maxChars - head;
            // Do not split a surrogate pair at either cut: the text goes straight into a prompt.
            if (head > 0 && char.IsHighSurrogate(text[head - 1]))
                head--;
            int tailStart = text.Length - tail;
            if (tailStart < text.Length && char.IsLowSurrogate(text[tailStart]))
                tailStart++;
            int removed = tailStart - head;
            return text.Substring(0, head)
                + "…" + removed.ToString(CultureInfo.InvariantCulture) + " chars truncated…"
                + text.Substring(tailStart);
        }
    }

    /// <summary>
    /// Content keys for the prefixes of a conversation, so a summary written for one request is found
    /// again in the next request of the same conversation even though a stateless client sends the
    /// whole original history every time.
    /// </summary>
    internal static class ContextHistoryKeys
    {
        /// <summary>
        /// <c>keys[k]</c> names <c>history[start .. start + k)</c>: a chain of SHA-256 over each message's
        /// canonical form, seeded with the leading instructions <c>history[0 .. start)</c> the summary was
        /// written under, so every prefix costs one hash and two conversations share a key only when they
        /// share those instructions and every message of that prefix: a summary is never shown to a
        /// conversation that does not already hold everything it was written from.
        /// </summary>
        internal static string[] PrefixKeys(IReadOnlyList<ChatMessage> history, int start)
        {
            ArgumentNullException.ThrowIfNull(history);
            start = Math.Clamp(start, 0, history.Count);
            var keys = new string[history.Count - start + 1];
            keys[0] = string.Empty;
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            for (int i = 0; i < start; i++)
            {
                hash.AppendData(Encoding.UTF8.GetBytes(Canonical(history[i])));
                hash.AppendData(new byte[] { 0x1d });
            }
            byte[] state = hash.GetHashAndReset();
            for (int i = start; i < history.Count; i++)
            {
                hash.AppendData(state);
                hash.AppendData(Encoding.UTF8.GetBytes(Canonical(history[i])));
                state = hash.GetHashAndReset();
                keys[i - start + 1] = Convert.ToHexString(state);
            }
            return keys;
        }

        /// <summary>
        /// What identifies a message for this purpose: its role, its text with line endings and outer
        /// whitespace normalised (clients do not echo an assistant turn back byte for byte), its tool
        /// calls and call id, and how many attachments it carries. Not its reasoning, which many clients
        /// drop from earlier turns, and not file paths, which a client may re-upload under a new name.
        /// </summary>
        internal static string Canonical(ChatMessage message)
        {
            if (message == null)
                return "\u0000";
            var text = new StringBuilder();
            text.Append(message.Role?.Trim().ToLowerInvariant()).Append('\u001f')
                .Append(Normalize(message.Content)).Append('\u001f')
                .Append(message.ToolCallId).Append('\u001f');
            if (message.ToolCalls != null)
            {
                foreach (ToolCall call in message.ToolCalls)
                {
                    string args;
                    try
                    {
                        args = call.Arguments == null ? "{}" : JsonSerializer.Serialize(call.Arguments);
                    }
                    catch (NotSupportedException)
                    {
                        args = call.Arguments?.Count.ToString(CultureInfo.InvariantCulture) ?? "0";
                    }
                    text.Append(call.Name).Append('(').Append(args).Append(')').Append('\u001e');
                }
            }
            text.Append('\u001f')
                .Append(message.ImagePaths?.Count ?? 0).Append(',')
                .Append(message.AudioPaths?.Count ?? 0).Append(',')
                .Append(message.VideoFilePaths?.Count ?? 0).Append(',')
                .Append(message.TextFilePaths?.Count ?? 0);
            return text.ToString();
        }

        private static string Normalize(string? content) =>
            (content ?? string.Empty).Replace("\r\n", "\n", StringComparison.Ordinal).Trim();
    }

    /// <summary>
    /// The summaries this host has written, by the content key of the conversation prefix each covers.
    /// Bounded, least recently used first out. A summary is generated once however many requests need it
    /// at the same time: the second waits for the first.
    /// </summary>
    internal sealed class ContextSummaryCache
    {
        /// <summary>How many summaries are kept. A summary is a few kilobytes.</summary>
        internal const int DefaultCapacity = 512;

        private sealed class Entry
        {
            public required Lazy<Task<string>> Summary { get; init; }
            public long Used { get; set; }
        }

        private readonly object _gate = new();
        private readonly Dictionary<string, Entry> _entries = new(StringComparer.Ordinal);
        private readonly int _capacity;
        private long _clock;

        internal ContextSummaryCache(int capacity = DefaultCapacity) => _capacity = Math.Max(1, capacity);

        /// <summary>How many summaries are held (finished or being written).</summary>
        internal int Count
        {
            get { lock (_gate) return _entries.Count; }
        }

        /// <summary>The finished summary for <paramref name="key"/>, if there is one.</summary>
        internal bool TryGetCompleted(string key, out string summary)
        {
            lock (_gate)
            {
                if (key != null && _entries.TryGetValue(key, out Entry? entry)
                    && entry.Summary.IsValueCreated && entry.Summary.Value.IsCompletedSuccessfully)
                {
                    entry.Used = ++_clock;
                    summary = entry.Summary.Value.Result;
                    return true;
                }
            }
            summary = string.Empty;
            return false;
        }

        /// <summary>
        /// The summary for <paramref name="key"/>: the one already written or being written, else the one
        /// <paramref name="write"/> starts now. A write that fails is forgotten, so the next request tries
        /// again rather than inheriting the failure. A request waiting on another request's write stops
        /// waiting when its own <paramref name="cancellationToken"/> fires, leaving that write running, and
        /// writes the summary itself when that write was cancelled (its client left): one request's
        /// cancellation is never another's failure.
        /// </summary>
        internal async Task<string> GetOrWriteAsync(string key, Func<Task<string>> write,
            CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(key);
            ArgumentNullException.ThrowIfNull(write);
            while (true)
            {
                Entry entry;
                lock (_gate)
                {
                    if (!_entries.TryGetValue(key, out entry!))
                    {
                        entry = new Entry { Summary = new Lazy<Task<string>>(write), Used = ++_clock };
                        _entries[key] = entry;
                        Evict();
                    }
                    else
                    {
                        entry.Used = ++_clock;
                    }
                }
                Task<string> task = entry.Summary.Value;
                try
                {
                    return await task.WaitAsync(cancellationToken).ConfigureAwait(false);
                }
                catch when (task.IsCompleted && !task.IsCompletedSuccessfully)
                {
                    lock (_gate)
                    {
                        if (_entries.TryGetValue(key, out Entry? current) && ReferenceEquals(current, entry))
                            _entries.Remove(key);
                    }
                    if (task.IsCanceled && !cancellationToken.IsCancellationRequested)
                        continue;
                    throw;
                }
            }
        }

        private void Evict()
        {
            while (_entries.Count > _capacity)
            {
                string? oldest = null;
                long oldestUse = long.MaxValue;
                foreach (KeyValuePair<string, Entry> pair in _entries)
                {
                    // An entry still being written is never the one evicted: its writer is waiting on it.
                    if (pair.Value.Summary.IsValueCreated && !pair.Value.Summary.Value.IsCompleted)
                        continue;
                    if (pair.Value.Used < oldestUse)
                    {
                        oldestUse = pair.Value.Used;
                        oldest = pair.Key;
                    }
                }
                if (oldest == null)
                    return;
                _entries.Remove(oldest);
            }
        }
    }
}
