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
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using TensorSharp.AgentHost.Knowledge;

namespace TensorSharp.Server
{
    /// <summary>
    /// What the server sent the client for one generated assistant turn: the content,
    /// tool calls and reasoning its output parser separated out of the raw text, plus the
    /// raw text itself (what a client that runs no parser received).
    /// </summary>
    internal sealed record EmittedAssistantTurn(
        string Content,
        IReadOnlyList<ToolCall> ToolCalls,
        string Thinking,
        string RawText,
        bool Cancelled)
    {
        /// <summary>
        /// The content an append-only API stream of this turn sent, when it differs from
        /// <see cref="Content"/>; null otherwise. LFM3 streams a thinking-off reply that
        /// reasons past the closed block as generated (<see cref="IOutputParser.StreamWithoutHolding"/>),
        /// and returns a whole reply cut short the same way, while a retracting page and a
        /// whole reply the model finished get the reasoning apart: the client's next request
        /// sends back either form, the stream's prose before a tool call included.
        /// </summary>
        public string StreamedContent { get; init; }

        /// <summary>
        /// The reasoning that went out apart with <see cref="StreamedContent"/> (empty when the
        /// stream sent all of it as content; a tool-loop transcript prefixes the earlier rounds'
        /// reasoning, which the client got apart). A client that got the stream form sends back
        /// this reasoning or none, not the reasoning <see cref="Thinking"/> kept apart from
        /// <see cref="Content"/>. Null when <see cref="StreamedContent"/> is.
        /// </summary>
        public string StreamedThinking { get; init; }
    }

    /// <summary>The render history <see cref="ConversationTranscriptStore.Augment"/> built,
    /// and the conversation it proved the request continues (null when none).</summary>
    internal readonly record struct TranscriptAugmentation(
        List<ChatMessage> History,
        string InheritedScope,
        int SplicedTurns);

    /// <summary>
    /// The raw output tokens of assistant turns this server generated, kept so the next
    /// request of the same conversation renders exactly the tokens the model's cache
    /// holds (Qwen 3.5's re-render of its own answer is not token-identical to what it
    /// generated, so without them every turn re-prefills its history).
    ///
    /// <para>
    /// It replaced one <c>TrackedHistory</c> list per session. That list was the bug:
    /// every OpenAI Chat, Responses and Ollama request shared one session, as did every
    /// Web UI request without a sessionId, and the splice replaced a client's assistant
    /// message with the tracked raw tokens WITHOUT comparing content. A client whose
    /// history said the assistant answered "Zeppelin" was rendered with another client's
    /// "Quintessence" and answered with it; a Tokyo tool call was rendered as another
    /// conversation's Paris call. And because the last request to finish overwrote the
    /// list, concurrent conversations kept destroying each other's reuse.
    /// </para>
    /// <para>
    /// Now each generated turn is its own record, keyed by the content-hash chain of the
    /// client-visible history that preceded it (roles, content, tool calls and media by
    /// content), so concurrent conversations never overwrite each other. A record is
    /// spliced only when the client's assistant message equals what the server EMITTED
    /// for those tokens (the parsed content and tool calls, or the raw text), compared
    /// preserving whitespace: an assistant message a client wrote or edited renders from
    /// its own text. Matching a record is also the possession proof that the request
    /// continues that record's conversation, which is how a stateless API request
    /// inherits its conversation's cache scope.
    /// </para>
    /// <para>Thread-safe; bounded by record count and raw-token total (LRU).</para>
    /// </summary>
    internal sealed class ConversationTranscriptStore
    {
        /// <summary>Distinct conversations allowed to share one chain position (the same
        /// history followed by different answers, or the same answer in two scopes).</summary>
        private const int MaxRecordsPerChain = 4;

        private sealed class TurnRecord
        {
            public List<ChatMessage> Replacement;   // the generated message(s), raw tokens attached
            public EmittedAssistantTurn Emitted;
            public string FinalThinking;   // the final round, before tool-loop reasoning is combined
            public string FinalStreamedThinking;   // the same for the stream form (Emitted.StreamedThinking)
            public string Scope;
            public long Tokens;
            // Which load of the model produced these tokens (ModelLifecycleService.LoadEpoch).
            public long Epoch;
        }

        private sealed class ChainEntry
        {
            public string Key;
            public readonly List<TurnRecord> Records = new();   // newest first
            public LinkedListNode<ChainEntry> Node;
        }

        private readonly object _lock = new();
        private readonly Dictionary<string, ChainEntry> _chains = new(StringComparer.Ordinal);
        private readonly LinkedList<ChainEntry> _lru = new();   // most recent at the tail
        private readonly int _maxChains;
        private readonly long _maxTokens;
        private long _tokens;

        public ConversationTranscriptStore(int maxChains, long maxTokens)
        {
            _maxChains = Math.Max(1, maxChains);
            _maxTokens = Math.Max(1, maxTokens);
        }

        /// <summary>Number of chain positions holding at least one recorded turn.</summary>
        public int Count
        {
            get { lock (_lock) return _chains.Count; }
        }

        public void Clear()
        {
            lock (_lock)
            {
                _chains.Clear();
                _lru.Clear();
                _tokens = 0;
            }
        }

        /// <summary>
        /// Rebuild <paramref name="incoming"/> so each assistant turn this server generated
        /// - and the client sent back unchanged - renders from its recorded raw tokens.
        /// A turn that ran the in-process tool loop is recorded as its whole transcript
        /// (assistant round, tool result, ..., final round) and expands in place of the one
        /// clean assistant message the client sends for it. Messages that already carry
        /// raw tokens (the tool loop's own rounds) are left as they are.
        /// </summary>
        /// <param name="epoch">The model load the request will run on. Only records made under
        /// the same load are spliced: raw token ids are the vocabulary of the model that
        /// generated them, and after a model switch the same chat (the app keeps it open)
        /// used to hand model A's ids to model B. In range they are a garbled history the
        /// user cannot see; past B's vocabulary they index beyond its embedding table.</param>
        public TranscriptAugmentation Augment(IReadOnlyList<ChatMessage> incoming, long epoch = 0)
        {
            if (incoming == null)
                return new TranscriptAugmentation(null, null, 0);

            var result = new List<ChatMessage>(incoming.Count);
            int visibleEnd = VisibleEnd(incoming);
            byte[] chain = new byte[32];
            string inheritedScope = null;
            int spliced = 0;
            int lastAssistant = -1;
            for (int i = 0; i < visibleEnd; i++)
                if (incoming[i].Role == "assistant")
                    lastAssistant = i;

            lock (_lock)
            {
                for (int i = 0; i < incoming.Count; i++)
                {
                    ChatMessage src = incoming[i];
                    if (i >= visibleEnd || src.Role != "assistant" || src.RawOutputTokens is { Count: > 0 })
                    {
                        result.Add(src);
                        if (i < visibleEnd)
                            chain = Advance(chain, src);
                        continue;
                    }

                    TurnRecord match = null;
                    bool ownerAmbiguous = false;
                    if (_chains.TryGetValue(Convert.ToHexString(chain), out ChainEntry entry))
                    {
                        foreach (TurnRecord candidate in entry.Records)
                        {
                            if (candidate.Epoch != epoch || !EmittedMatches(src, candidate))
                                continue;
                            if (match == null)
                            {
                                match = candidate;   // newest: its tokens are spliced
                            }
                            else if (!string.Equals(candidate.Scope, match.Scope, StringComparison.Ordinal))
                            {
                                ownerAmbiguous = true;
                                break;
                            }
                        }
                        if (match != null)
                            Touch(entry);
                    }
                    // Two conversations were sent the same answer after the same history
                    // (a greedy reply to a common opening): the content proves no more
                    // than that, so the request continues NEITHER one's cache scope.
                    // Picking one let anyone who reproduced an opening move the next
                    // turns of the conversation that had it first into their own scope.
                    string matchScope = ownerAmbiguous ? null : match?.Scope;

                    string nextRole = i + 1 < incoming.Count ? incoming[i + 1].Role : null;
                    if (match == null || (match.Replacement.Count > 1 && nextRole == "tool"))
                    {
                        // A client that sends its own tool messages after this one carries
                        // the transcript itself; expanding would insert the rounds twice.
                        result.Add(src);
                    }
                    else if (match.Replacement.Count == 1)
                    {
                        result.Add(SpliceOnto(src, match.Replacement[0]));
                        spliced++;
                        if (i == lastAssistant)
                            inheritedScope = matchScope;
                    }
                    else
                    {
                        var expanded = new List<ChatMessage>(match.Replacement.Count);
                        foreach (ChatMessage m in match.Replacement)
                            expanded.Add(CloneShallow(m));
                        PreserveCollapsedCacheMarkers(src, expanded);
                        result.AddRange(expanded);
                        spliced++;
                        if (i == lastAssistant)
                            inheritedScope = matchScope;
                    }

                    // The chain continues over what the CLIENT sent, so the next turn's
                    // key is computable from its request alone.
                    chain = Advance(chain, src);
                }
            }

            return new TranscriptAugmentation(result, inheritedScope, spliced);
        }

        /// <summary>
        /// Record the turn just generated after <paramref name="history"/> (the request's
        /// history as prepared, before any splice): <paramref name="generated"/> carries the
        /// raw tokens, <paramref name="emitted"/> what the client was sent for them. When
        /// the history ends with the in-process tool loop's own rounds, the record is that
        /// whole transcript, keyed by the client-visible history before it. Earlier records
        /// of other conversations are never touched (not even one with the same answer); a
        /// newer record of the same scope at the same position replaces the older one (a
        /// retry or regenerate).
        /// </summary>
        public void Record(
            IReadOnlyList<ChatMessage> history,
            ChatMessage generated,
            EmittedAssistantTurn emitted,
            string scope,
            long epoch = 0)
        {
            if (generated?.RawOutputTokens is not { Count: > 0 } || emitted == null)
                return;
            string finalThinking = emitted.Thinking;
            string finalStreamedThinking = emitted.StreamedThinking;
            history ??= Array.Empty<ChatMessage>();
            int visibleEnd = VisibleEnd(history);

            byte[] chain = new byte[32];
            for (int i = 0; i < visibleEnd; i++)
                chain = Advance(chain, history[i]);
            string key = Convert.ToHexString(chain);

            var replacement = new List<ChatMessage>(history.Count - visibleEnd + 1);
            var emittedContent = new StringBuilder();
            var emittedThinking = new StringBuilder();
            long tokens = generated.RawOutputTokens.Count;
            for (int i = visibleEnd; i < history.Count; i++)
            {
                ChatMessage internalMessage = CloneShallow(history[i]);
                replacement.Add(internalMessage);
                if (internalMessage.Role == "assistant")
                {
                    emittedContent.Append(internalMessage.Content);
                    emittedThinking.Append(internalMessage.Thinking);
                    tokens += internalMessage.RawOutputTokens?.Count ?? 0;
                }
                else
                {
                    // A tool result has no raw tokens but is held all the same, and can
                    // be far larger than the answer (a file the loop read): charge it,
                    // at about four characters a token, or the budget bounds nothing.
                    tokens += ((long)(internalMessage.Content?.Length ?? 0) + 3) / 4;
                }
            }
            replacement.Add(generated);
            if (visibleEnd < history.Count)
            {
                // The loop streamed every round's content AND reasoning to the client, so
                // both are compared over all rounds.
                string earlierRounds = emittedContent.ToString();
                string earlierThinking = emittedThinking.ToString();
                emittedContent.Append(emitted.Content);
                emittedThinking.Append(emitted.Thinking);
                emitted = emitted with
                {
                    Content = emittedContent.ToString(),
                    Thinking = emittedThinking.Length == 0 ? null : emittedThinking.ToString(),
                    RawText = null,
                    StreamedContent = emitted.StreamedContent == null ? null : earlierRounds + emitted.StreamedContent,
                    StreamedThinking = emitted.StreamedContent == null ? null : earlierThinking + emitted.StreamedThinking,
                };
            }

            var record = new TurnRecord
            {
                Replacement = replacement, Emitted = emitted, FinalThinking = finalThinking,
                FinalStreamedThinking = finalStreamedThinking, Scope = scope, Tokens = tokens, Epoch = epoch,
            };
            lock (_lock)
            {
                if (!_chains.TryGetValue(key, out ChainEntry entry))
                {
                    entry = new ChainEntry { Key = key };
                    entry.Node = _lru.AddLast(entry);
                    _chains[key] = entry;
                }
                else
                {
                    Touch(entry);
                }

                for (int r = entry.Records.Count - 1; r >= 0; r--)
                {
                    TurnRecord old = entry.Records[r];
                    // Only this conversation's own earlier record (a retry or regenerate).
                    // Another conversation's record stays even when its answer reads the
                    // same: dropping it made that conversation's next turn continue this
                    // one's scope.
                    if (string.Equals(old.Scope, scope, StringComparison.Ordinal))
                    {
                        _tokens -= old.Tokens;
                        entry.Records.RemoveAt(r);
                    }
                }
                entry.Records.Insert(0, record);
                _tokens += record.Tokens;
                while (entry.Records.Count > MaxRecordsPerChain)
                {
                    _tokens -= entry.Records[^1].Tokens;
                    entry.Records.RemoveAt(entry.Records.Count - 1);
                }

                // Oldest conversation positions go first; the one just written stays.
                while ((_chains.Count > _maxChains || _tokens > _maxTokens) && _lru.First != entry.Node)
                {
                    ChainEntry victim = _lru.First.Value;
                    _lru.RemoveFirst();
                    _chains.Remove(victim.Key);
                    foreach (TurnRecord gone in victim.Records)
                        _tokens -= gone.Tokens;
                }
            }
        }

        private void Touch(ChainEntry entry)
        {
            _lru.Remove(entry.Node);
            _lru.AddLast(entry.Node);
        }

        /// <summary>Where the client-visible history ends: the first message carrying raw
        /// tokens starts the in-process tool loop's own rounds, which no client sent. A spoken
        /// reply the client sent back by its audio id carries the raw tokens it is spliced from
        /// (<see cref="ChatMessage.SpeechFrames"/>) and is the client's own turn.</summary>
        private static int VisibleEnd(IReadOnlyList<ChatMessage> history)
        {
            for (int i = 0; i < history.Count; i++)
                if (history[i].RawOutputTokens is { Count: > 0 } && history[i].SpeechFrames is not { Count: > 0 })
                    return i;
            return history.Count;
        }

        // ---- content-hash chain --------------------------------------------------

        private static byte[] Advance(byte[] chain, ChatMessage message)
        {
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            sha.AppendData(chain);
            Append(sha, message.Role);
            Append(sha, message.Content);
            if (message.ToolCalls != null)
            {
                foreach (ToolCall call in message.ToolCalls)
                {
                    Append(sha, "tc");
                    Append(sha, call.Name);
                    Append(sha, CanonicalArguments(call.Arguments));
                }
            }
            AppendMedia(sha, "img", message.ImagePaths);
            AppendMedia(sha, "aud", message.AudioPaths);
            // Attached files too, by content: a file-backed upload (a CSV the tool loop
            // reads from the workspace) is not in Content, and a recorded transcript's
            // tool results were computed from those bytes. Two conversations that send
            // the same words with different files are different conversations.
            AppendMedia(sha, "txt", message.TextFilePaths);
            AppendMedia(sha, "att", message.AttachmentPaths);
            if (message.IsVideo)
                Append(sha, "video");
            if (message.ImageTimestamps != null)
                foreach (double? t in message.ImageTimestamps)
                    Append(sha, t?.ToString("R", System.Globalization.CultureInfo.InvariantCulture) ?? "-");
            return sha.GetHashAndReset();
        }

        private static void AppendMedia(IncrementalHash sha, string kind, List<string> paths)
        {
            if (paths == null) return;
            foreach (string path in paths)
            {
                Append(sha, kind);
                // By content: a resent base64 image is the same image whatever file it
                // was stored under this time.
                Append(sha, MediaContentId.OfFile(path) ?? "path:" + path);
            }
        }

        private static void Append(IncrementalHash sha, string value)
        {
            byte[] bytes = Encoding.UTF8.GetBytes(value ?? string.Empty);
            Span<byte> length = stackalloc byte[4];
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(length, value == null ? -1 : bytes.Length);
            sha.AppendData(length);
            sha.AppendData(bytes);
        }

        // ---- emitted-form comparison --------------------------------------------

        private const string ThinkOpenTag = "<think>", ThinkCloseTag = "</think>";

        private static bool EmittedMatches(ChatMessage client, TurnRecord record)
        {
            EmittedAssistantTurn emitted = record.Emitted;
            if (!ToolCallsEqual(client.ToolCalls, emitted.ToolCalls))
                return false;
            // Whitespace can change code, quoted strings and ordinary words. A
            // formatting change may forfeit reuse; it must not restore different text.
            // Reasoning compares without its surrounding whitespace. The stream sends it with the
            // newline the model writes before </think> (Qwen: "...\n</think>"), while the parser
            // records it trimmed, so a client that replays exactly what it streamed (pi does)
            // never matched: every round of its tool loop re-prefilled everything after the
            // shared prefix (Qwen3.8-27B, 3.8K of 5.4K prompt tokens reused instead of 5.3K).
            // That whitespace is the template's framing, not reasoning text, and the splice
            // restores the exact generated tokens; any difference inside the reasoning still
            // refuses the match.
            string clientThinking = (client.Thinking ?? string.Empty).Trim();
            // A tool-loop transcript records every round's reasoning; a client may send back
            // all of it or only the complete final round, not an arbitrary suffix.
            bool ThinkingMatches(string all, string finalRound) =>
                clientThinking.Length == 0
                || string.Equals(clientThinking, (all ?? string.Empty).Trim(), StringComparison.Ordinal)
                || (record.Replacement.Count > 1
                    && string.Equals(clientThinking, (finalRound ?? string.Empty).Trim(), StringComparison.Ordinal));

            string clientContent = client.Content ?? string.Empty;
            if (ThinkingMatches(emitted.Thinking, record.FinalThinking)
                && (ContentMatches(clientContent, emitted.Content ?? string.Empty, emitted, record)
                    || (emitted.RawText != null
                        && string.Equals(clientContent, emitted.RawText, StringComparison.Ordinal))))
                return true;
            // The reasoning sent back inside the reply, in the tags the templates render past reasoning in
            // ("<think>T</think>C": a client that keeps a streamed reply as one text, as an Ollama chat client that
            // shows the thinking inline does): this turn when T is its reasoning (trimmed, as above) and C its
            // content. Without this such a client's next turn proved no lineage and re-prefilled the whole
            // conversation on every shared-runtime family (GLM-5.3 Flash on the A40: 0 of 2,142 prompt tokens
            // reused, where its legacy engine, which keeps one native slot per conversation, reused 2,126).
            if (client.Thinking is null or "" && clientContent.StartsWith(ThinkOpenTag, StringComparison.Ordinal))
            {
                int close = clientContent.IndexOf(ThinkCloseTag, ThinkOpenTag.Length, StringComparison.Ordinal);
                if (close >= 0)
                {
                    string taggedThinking = clientContent.Substring(ThinkOpenTag.Length, close - ThinkOpenTag.Length).Trim();
                    string taggedContent = clientContent.Substring(close + ThinkCloseTag.Length);
                    bool reasoningMatches = string.Equals(taggedThinking, (emitted.Thinking ?? string.Empty).Trim(), StringComparison.Ordinal)
                        || (record.Replacement.Count > 1
                            && string.Equals(taggedThinking, (record.FinalThinking ?? string.Empty).Trim(), StringComparison.Ordinal));
                    if (reasoningMatches && ContentMatches(taggedContent, emitted.Content ?? string.Empty, emitted, record))
                        return true;
                }
            }
            // What an append-only stream sent (LFM3: a thinking-off reply that reasoned past the
            // closed block, as generated, and a whole reply cut short the same way) when the parse
            // above kept the reasoning apart: a client sends back whichever it got, each form with
            // its own reasoning. The stream form went out with the earlier rounds' reasoning of a
            // tool loop and none of the stray reasoning it carries as content; the split form's
            // reasoning beside it would be that text twice.
            return emitted.StreamedContent != null
                && ThinkingMatches(emitted.StreamedThinking, record.FinalStreamedThinking)
                && ContentMatches(clientContent, emitted.StreamedContent, emitted, record);
        }

        /// <summary>Whether the client's assistant content is <paramref name="emittedContent"/>,
        /// one form of what this turn sent it.</summary>
        private static bool ContentMatches(string clientContent, string emittedContent,
            EmittedAssistantTurn emitted, TurnRecord record)
        {
            if (string.Equals(clientContent, emittedContent, StringComparison.Ordinal))
                return true;
            // Parallel tool calls: the stream sends the newline between two calls as a content
            // delta, the parser records no content, and the client echoes the newline back.
            // Whitespace beside tool calls is not text, and the splice restores exactly the
            // generated tokens (newline included); without this the next turn lost its
            // conversation scope and re-prefilled everything after the shared prefix.
            if (emitted.ToolCalls is { Count: > 0 } && string.IsNullOrWhiteSpace(clientContent)
                && string.IsNullOrWhiteSpace(emittedContent))
                return true;
            // Prose before the calls ("I'll list the directory first.\n\n<tool_call>..."): the stream
            // sends the blank line that separates them (and the newline between parallel calls) as
            // content, the parser records the prose without it. Only the whitespace before the calls
            // differs, so it is this turn; without this every such round re-prefilled everything after
            // the shared prefix (agent loops on Qwen3.8: 0.27 s TTFT per round instead of 0.03 s).
            if (emitted.ToolCalls is { Count: > 0 }
                && string.Equals(clientContent.TrimEnd(), emittedContent.TrimEnd(), StringComparison.Ordinal))
                return true;

            // A stopped turn: the client kept what streamed before the stop, which can be
            // a few characters short of what the parser flushes at the end.
            if (emitted.Cancelled && clientContent.Length > 0
                && emittedContent.StartsWith(clientContent, StringComparison.Ordinal)
                && emittedContent.Length - clientContent.Length <= 64
                && clientContent.Length * 2 >= emittedContent.Length)
                return true;

            // A tool-loop transcript: the loop may append its own note after the model's
            // last round ("\n\n" + a verified artifact link, a repetition notice). The
            // generated part must be all there; the host's note is not model output.
            if (record.Replacement.Count > 1 && emittedContent.Length > 0
                && clientContent.StartsWith(emittedContent, StringComparison.Ordinal))
                return HostNoteFollows(clientContent, emittedContent.Length);

            return false;
        }

        /// <summary>After the exact emitted prefix of <paramref name="prefixLength"/>
        /// characters, the rest begins with a blank line.</summary>
        private static bool HostNoteFollows(string content, int prefixLength)
        {
            int newlines = 0;
            for (int i = prefixLength; i < content.Length && char.IsWhiteSpace(content[i]); i++)
                if (content[i] == '\n')
                    newlines++;
            return newlines >= 2;
        }

        private static bool ToolCallsEqual(IReadOnlyList<ToolCall> a, IReadOnlyList<ToolCall> b)
        {
            int ca = a?.Count ?? 0, cb = b?.Count ?? 0;
            if (ca != cb) return false;
            for (int i = 0; i < ca; i++)
            {
                if (!string.Equals(a[i].Name, b[i].Name, StringComparison.Ordinal))
                    return false;
                if (!string.Equals(CanonicalArguments(a[i].Arguments), CanonicalArguments(b[i].Arguments), StringComparison.Ordinal))
                    return false;
            }
            return true;
        }

        /// <summary>Tool arguments as JSON with object keys sorted, preserving exact
        /// numeric spellings rather than conflating values through floating point.</summary>
        internal static string CanonicalArguments(Dictionary<string, object> arguments)
        {
            if (arguments == null || arguments.Count == 0)
                return "{}";
            try
            {
                using var doc = JsonDocument.Parse(JsonSerializer.Serialize(arguments));
                var sb = new StringBuilder();
                WriteCanonical(doc.RootElement, sb);
                return sb.ToString();
            }
            catch (Exception ex) when (ex is JsonException or NotSupportedException)
            {
                return JsonSerializer.Serialize(arguments);
            }
        }

        private static void WriteCanonical(JsonElement element, StringBuilder sb)
        {
            switch (element.ValueKind)
            {
                case JsonValueKind.Object:
                    var props = new List<JsonProperty>();
                    foreach (JsonProperty p in element.EnumerateObject())
                        props.Add(p);
                    props.Sort((x, y) => string.CompareOrdinal(x.Name, y.Name));
                    sb.Append('{');
                    for (int i = 0; i < props.Count; i++)
                    {
                        if (i > 0) sb.Append(',');
                        sb.Append(JsonSerializer.Serialize(props[i].Name)).Append(':');
                        WriteCanonical(props[i].Value, sb);
                    }
                    sb.Append('}');
                    break;
                case JsonValueKind.Array:
                    sb.Append('[');
                    int n = 0;
                    foreach (JsonElement item in element.EnumerateArray())
                    {
                        if (n++ > 0) sb.Append(',');
                        WriteCanonical(item, sb);
                    }
                    sb.Append(']');
                    break;
                case JsonValueKind.Number:
                    // Keep the exact JSON number: a Double round-trip aliases distinct
                    // large integers/decimals and can replay the wrong tool argument.
                    // Different spellings may safely miss rather than lose precision.
                    sb.Append(element.GetRawText());
                    break;
                default:
                    sb.Append(element.GetRawText());
                    break;
            }
        }

        // ---- splice / expansion ---------------------------------------------------

        private static ChatMessage SpliceOnto(ChatMessage src, ChatMessage recorded) => new()
        {
            Role = src.Role,
            Content = src.Content,
            ImagePaths = src.ImagePaths,
            ImageTimestamps = src.ImageTimestamps,
            AudioPaths = src.AudioPaths,
            TextFilePaths = src.TextFilePaths,
            TextFileNames = src.TextFileNames,
            HasFileBackedTextAttachments = src.HasFileBackedTextAttachments,
            AttachmentPaths = src.AttachmentPaths,
            AttachmentNames = src.AttachmentNames,
            IsVideo = src.IsVideo,
            ToolCalls = src.ToolCalls,
            ToolCallId = src.ToolCallId,
            Thinking = src.Thinking,
            RawOutputTokens = recorded.RawOutputTokens,
            RawPromptTrailingWhitespace = recorded.RawPromptTrailingWhitespace,
            RawGenerationSuffix = recorded.RawGenerationSuffix,
            // The frames go with the raw tokens they fill.
            SpeechFrames = recorded.SpeechFrames,
            CacheControl = src.CacheControl,
            ContentCacheBreakpoints = src.ContentCacheBreakpoints,
        };

        /// <summary>Map cache markers from a client-visible assistant message onto the
        /// recorded assistant/tool transcript that replaces it. A message-level marker
        /// belongs after the whole expansion. Content offsets are mapped over the
        /// intermediate rounds' content; an offset that reaches the final raw round marks
        /// its start conservatively, because parser-stripped thinking text makes the exact
        /// offset unknowable.</summary>
        private static void PreserveCollapsedCacheMarkers(ChatMessage source, List<ChatMessage> expanded)
        {
            if (expanded.Count == 0) return;

            int lastAssistant = expanded.FindLastIndex(m => m.Role == "assistant");
            if (lastAssistant < 0) return;

            if (source.CacheControl != null)
            {
                expanded[lastAssistant].CacheControl = new CacheControlMarker
                {
                    Type = source.CacheControl.Type,
                };
            }

            if (source.ContentCacheBreakpoints == null || source.ContentCacheBreakpoints.Count == 0)
                return;

            foreach (int rawOffset in source.ContentCacheBreakpoints)
            {
                int remaining = Math.Max(0, rawOffset);
                bool mapped = false;
                for (int i = 0; i < lastAssistant; i++)
                {
                    if (expanded[i].Role != "assistant") continue;
                    int length = expanded[i].Content?.Length ?? 0;
                    if (remaining <= length)
                    {
                        AddMappedContentCacheBreakpoint(expanded[i], remaining);
                        mapped = true;
                        break;
                    }
                    remaining -= length;
                }

                if (!mapped)
                    AddMappedContentCacheBreakpoint(expanded[lastAssistant], 0);
            }
        }

        private static void AddMappedContentCacheBreakpoint(ChatMessage message, int offset)
        {
            message.AddContentCacheBreakpoint(offset);
            message.ContentCacheBreakpoints.Sort();
        }

        internal static ChatMessage CloneShallow(ChatMessage src)
        {
            ChatMessage copy = src switch
            {
                KnowledgeEvidenceReplayMessage => new KnowledgeEvidenceReplayMessage(),
                KnowledgeToolResultMessage => new KnowledgeToolResultMessage(),
                HostContinuationMessage => new HostContinuationMessage(),
                _ => new ChatMessage(),
            };
            copy.Role = src.Role;
            copy.Content = src.Content;
            copy.ImagePaths = src.ImagePaths;
            copy.ImageTimestamps = src.ImageTimestamps;
            copy.AudioPaths = src.AudioPaths;
            copy.TextFilePaths = src.TextFilePaths;
            copy.TextFileNames = src.TextFileNames;
            copy.HasFileBackedTextAttachments = src.HasFileBackedTextAttachments;
            copy.AttachmentPaths = src.AttachmentPaths;
            copy.AttachmentNames = src.AttachmentNames;
            copy.IsVideo = src.IsVideo;
            copy.VideoFilePaths = src.VideoFilePaths;
            copy.ToolCalls = src.ToolCalls;
            copy.ToolCallId = src.ToolCallId;
            copy.Thinking = src.Thinking;
            copy.RawOutputTokens = src.RawOutputTokens;
            copy.RawPromptTrailingWhitespace = src.RawPromptTrailingWhitespace;
            copy.RawGenerationSuffix = src.RawGenerationSuffix;
            copy.SpeechFrames = src.SpeechFrames;
            copy.CacheControl = src.CacheControl != null
                ? new CacheControlMarker { Type = src.CacheControl.Type }
                : null;
            copy.ContentCacheBreakpoints = src.ContentCacheBreakpoints != null
                ? new List<int>(src.ContentCacheBreakpoints)
                : null;
            return copy;
        }
    }
}
