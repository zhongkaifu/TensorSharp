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
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using TensorSharp.Server.Hosting;
using UglyToad.PdfPig;
using UglyToad.PdfPig.DocumentLayoutAnalysis.TextExtractor;

namespace TensorSharp.Server.RequestParsers
{
    internal static partial class ChatMessageParser
    {
        /// <summary>More pages than this in one PDF <c>document</c> block is a 400: its text would not fit any
        /// context this server hosts, and reading it would hold the request thread for long.</summary>
        internal const int MaxAnthropicPdfPages = 1000;

        /// <summary>
        /// Parse Anthropic's Messages API <c>system</c> and <c>messages</c> into the shared shape.
        ///
        /// <para>
        /// <c>system</c> is a string or an array of <c>text</c> blocks, and becomes one system
        /// message. Each message's <c>content</c> is a string or an array of blocks:
        /// </para>
        /// <list type="bullet">
        /// <item><c>text</c> — the message's text (blocks joined by a line break, as OpenAI
        ///   content parts are); a block's <c>cache_control</c> is a prompt-cache breakpoint
        ///   where that block ends.</item>
        /// <item><c>image</c> — <c>source</c> <c>base64</c> is stored as an attachment; a
        ///   <c>url</c> or <c>file</c> source is not fetched, and is dropped with a warning, as
        ///   the OpenAI routes drop remote images.</item>
        /// <item><c>document</c> — plain text (<c>text</c> or <c>content</c> sources) and
        ///   base64 PDF (its text) are put in the message, after the document's title and context.</item>
        /// <item><c>tool_use</c> (assistant) — a call the assistant made: its id, name and
        ///   <c>input</c> object.</item>
        /// <item><c>tool_result</c> (user) — a <c>role: "tool"</c> message answering
        ///   <c>tool_use_id</c>, placed before the rest of the user turn (the API requires the
        ///   results to come first); an image a result carries goes to the user turn after it,
        ///   which every template can show. <c>is_error</c> results read "Error: ...".</item>
        /// <item><c>thinking</c> (assistant) — the turn's reasoning. <c>redacted_thinking</c>
        ///   and Anthropic's server-tool blocks have nothing a local model can read, and are
        ///   skipped with a warning.</item>
        /// </list>
        /// <para>
        /// A malformed message or block is a <see cref="JsonException"/> (HTTP 400), as the
        /// API answers it.
        /// </para>
        /// </summary>
        public static List<ChatMessage> ParseAnthropic(JsonElement messagesEl, JsonElement systemEl,
            UploadStoragePolicy uploads, ILogger logger = null)
        {
            if (messagesEl.ValueKind != JsonValueKind.Array)
                throw new JsonException("messages: must be an array.");

            var messages = new List<ChatMessage>();
            var skipped = new Dictionary<string, int>(StringComparer.Ordinal);
            int droppedImages = 0;

            ChatMessage system = ParseAnthropicSystem(systemEl);
            if (system != null)
                messages.Add(system);

            int index = 0;
            foreach (JsonElement msgEl in messagesEl.EnumerateArray())
            {
                string where = $"messages.{index}";
                if (msgEl.ValueKind != JsonValueKind.Object)
                    throw new JsonException($"{where}: must be an object.");
                if (!msgEl.TryGetProperty("role", out JsonElement roleEl) || roleEl.ValueKind != JsonValueKind.String)
                    throw new JsonException($"{where}.role: Field required.");
                string role = roleEl.GetString();
                if (role is not ("user" or "assistant" or "system"))
                    throw new JsonException($"{where}.role: Input should be 'user' or 'assistant'.");
                if (!msgEl.TryGetProperty("content", out JsonElement contentEl))
                    throw new JsonException($"{where}.content: Field required.");

                if (contentEl.ValueKind == JsonValueKind.String)
                {
                    messages.Add(new ChatMessage { Role = role, Content = contentEl.GetString() ?? string.Empty });
                    index++;
                    continue;
                }
                if (contentEl.ValueKind != JsonValueKind.Array)
                    throw new JsonException($"{where}.content: must be a string or an array of content blocks.");

                var msg = new ChatMessage { Role = role };
                var text = new AnthropicText(msg);
                var toolMessages = new List<ChatMessage>();
                List<string> resultImages = null;
                int blockIndex = 0;
                foreach (JsonElement block in contentEl.EnumerateArray())
                {
                    string at = $"{where}.content.{blockIndex++}";
                    if (block.ValueKind != JsonValueKind.Object
                        || !block.TryGetProperty("type", out JsonElement typeEl) || typeEl.ValueKind != JsonValueKind.String)
                        throw new JsonException($"{at}.type: Field required.");
                    string type = typeEl.GetString();
                    switch (type)
                    {
                        case "text":
                            text.Add(RequiredString(block, "text", at), CacheControlParser.TryParse(block, out _));
                            break;
                        case "image":
                            if (TryReadAnthropicImage(block, at, uploads) is { } imagePath)
                                (msg.ImagePaths ??= new List<string>()).Add(imagePath);
                            else
                                droppedImages++;
                            break;
                        case "document":
                            if (ReadAnthropicDocument(block, at) is { } document)
                                text.Add(document, CacheControlParser.TryParse(block, out _));
                            else
                                Count(skipped, "document (url/file source)");
                            break;
                        case "search_result":
                            text.Add(ReadAnthropicSearchResult(block, at), CacheControlParser.TryParse(block, out _));
                            break;
                        case "tool_use":
                            if (role != "assistant")
                                throw new JsonException($"{at}: tool_use blocks belong to assistant messages.");
                            (msg.ToolCalls ??= new List<ToolCall>()).Add(ReadAnthropicToolUse(block, at, msg.ToolCalls.Count));
                            break;
                        case "tool_result":
                            if (role != "user")
                                throw new JsonException($"{at}: tool_result blocks belong to user messages.");
                            toolMessages.Add(ReadAnthropicToolResult(block, at, uploads, ref resultImages, ref droppedImages));
                            break;
                        case "thinking":
                            if (role == "assistant" && block.TryGetProperty("thinking", out JsonElement thought)
                                && thought.ValueKind == JsonValueKind.String && thought.GetString() is { Length: > 0 } reasoning)
                                msg.Thinking = msg.Thinking == null ? reasoning : msg.Thinking + "\n" + reasoning;
                            break;
                        default:
                            // redacted_thinking (encrypted for Claude), and Anthropic's own server tools
                            // (server_tool_use, web_search_tool_result, ...) and container blocks.
                            Count(skipped, type);
                            break;
                    }
                }

                msg.Content = text.Joined;
                // The results first, then whatever else the user turn says (and the pictures the results showed).
                messages.AddRange(toolMessages);
                if (resultImages != null)
                    msg.ImagePaths = resultImages.Concat(msg.ImagePaths ?? Enumerable.Empty<string>()).ToList();
                bool hasUserPart = msg.Content.Length > 0 || msg.ImagePaths is { Count: > 0 } || msg.ToolCalls is { Count: > 0 }
                    || !string.IsNullOrEmpty(msg.Thinking);
                if (toolMessages.Count == 0 || hasUserPart)
                    messages.Add(msg);
                index++;
            }

            if (skipped.Count > 0)
            {
                logger?.LogWarning(LogEventIds.RequestContentDropped,
                    "/v1/messages: skipped {Count} content block(s) a local model cannot read (types: {Types}); " +
                    "the model answers without them.",
                    skipped.Values.Sum(), string.Join(", ", skipped.Select(kv => kv.Key + " x" + kv.Value)));
            }
            if (droppedImages > 0)
            {
                logger?.LogWarning(LogEventIds.RequestContentDropped,
                    "/v1/messages: discarded {Count} image block(s): only base64 sources are supported (url and file " +
                    "sources are not fetched). The model answers without seeing those images.",
                    droppedImages);
            }
            return messages;
        }

        /// <summary>The <c>system</c> prompt as one message, or null when there is none.</summary>
        private static ChatMessage ParseAnthropicSystem(JsonElement systemEl)
        {
            if (systemEl.ValueKind is JsonValueKind.Undefined or JsonValueKind.Null)
                return null;
            var system = new ChatMessage { Role = "system" };
            if (systemEl.ValueKind == JsonValueKind.String)
            {
                system.Content = systemEl.GetString() ?? string.Empty;
                return system.Content.Length > 0 ? system : null;
            }
            if (systemEl.ValueKind != JsonValueKind.Array)
                throw new JsonException("system: must be a string or an array of text blocks.");

            var text = new AnthropicText(system);
            int i = 0;
            foreach (JsonElement block in systemEl.EnumerateArray())
            {
                string at = $"system.{i++}";
                if (block.ValueKind != JsonValueKind.Object
                    || !block.TryGetProperty("type", out JsonElement type) || type.ValueKind != JsonValueKind.String
                    || type.GetString() != "text")
                    throw new JsonException($"{at}.type: system blocks must be text blocks.");
                text.Add(RequiredString(block, "text", at), CacheControlParser.TryParse(block, out _));
            }
            system.Content = text.Joined;
            return system.Content.Length > 0 ? system : null;
        }

        /// <summary>
        /// Joins a message's text blocks as the OpenAI parser joins content parts (a line break
        /// between them), recording each block's cache breakpoint at the offset where it ends.
        /// </summary>
        private sealed class AnthropicText(ChatMessage message)
        {
            private readonly StringBuilder _text = new();
            private int _parts;

            public void Add(string text, bool cacheBreakpoint)
            {
                if (_parts++ > 0)
                    _text.Append('\n');
                _text.Append(text);
                if (cacheBreakpoint)
                    message.AddContentCacheBreakpoint(_text.Length);
            }

            public string Joined => _text.ToString();
        }

        private static string RequiredString(JsonElement block, string field, string at)
        {
            if (!block.TryGetProperty(field, out JsonElement value) || value.ValueKind != JsonValueKind.String)
                throw new JsonException($"{at}.{field}: Field required.");
            return value.GetString() ?? string.Empty;
        }

        /// <summary>The stored path of a base64 image block, or null for a source this server
        /// does not fetch (url, file).</summary>
        private static string TryReadAnthropicImage(JsonElement block, string at, UploadStoragePolicy uploads)
        {
            if (!block.TryGetProperty("source", out JsonElement source) || source.ValueKind != JsonValueKind.Object)
                throw new JsonException($"{at}.source: Field required.");
            string type = source.TryGetProperty("type", out JsonElement t) && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
            if (type != "base64")
            {
                if (type is "url" or "file")
                    return null;
                throw new JsonException($"{at}.source.type: Input should be 'base64', 'url' or 'file'.");
            }
            string data = RequiredString(source, "data", $"{at}.source");
            try
            {
                return WriteBase64Image(data, uploads);
            }
            catch (JsonException ex)
            {
                throw new JsonException($"{at}.source.data: {ex.Message}", ex);
            }
        }

        /// <summary>
        /// A document block's text, after its title and context; null for a url or file source.
        /// </summary>
        private static string ReadAnthropicDocument(JsonElement block, string at)
        {
            if (!block.TryGetProperty("source", out JsonElement source) || source.ValueKind != JsonValueKind.Object)
                throw new JsonException($"{at}.source: Field required.");
            string type = source.TryGetProperty("type", out JsonElement t) && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
            string body;
            switch (type)
            {
                case "text":
                    body = RequiredString(source, "data", $"{at}.source");
                    break;
                case "content":
                    if (!source.TryGetProperty("content", out JsonElement content))
                        throw new JsonException($"{at}.source.content: Field required.");
                    body = content.ValueKind == JsonValueKind.String ? content.GetString() ?? string.Empty
                        : string.Join("\n", BlockTexts(content, $"{at}.source.content"));
                    break;
                case "base64":
                    string mediaType = source.TryGetProperty("media_type", out JsonElement mt) && mt.ValueKind == JsonValueKind.String
                        ? mt.GetString() : null;
                    string data = RequiredString(source, "data", $"{at}.source");
                    byte[] bytes;
                    try { bytes = Convert.FromBase64String(data); }
                    catch (FormatException) { throw new JsonException($"{at}.source.data: The document data is not valid base64."); }
                    if (string.Equals(mediaType, "application/pdf", StringComparison.OrdinalIgnoreCase))
                        body = PdfText(bytes, at);
                    else if (mediaType != null && mediaType.StartsWith("text/", StringComparison.OrdinalIgnoreCase))
                        body = Encoding.UTF8.GetString(bytes);
                    else
                        throw new JsonException($"{at}.source.media_type: base64 documents must be application/pdf or text/*.");
                    break;
                case "url":
                case "file":
                    return null;
                default:
                    throw new JsonException($"{at}.source.type: Input should be 'base64', 'text', 'content', 'url' or 'file'.");
            }

            var sb = new StringBuilder();
            if (block.TryGetProperty("title", out JsonElement title) && title.ValueKind == JsonValueKind.String
                && !string.IsNullOrWhiteSpace(title.GetString()))
                sb.Append("Document: ").Append(title.GetString()).Append('\n');
            if (block.TryGetProperty("context", out JsonElement context) && context.ValueKind == JsonValueKind.String
                && !string.IsNullOrWhiteSpace(context.GetString()))
                sb.Append(context.GetString()).Append('\n');
            if (sb.Length > 0)
                sb.Append('\n');
            sb.Append(body);
            return sb.ToString();
        }

        /// <summary>The text of a PDF, page by page in reading order. A scanned page without a
        /// text layer contributes nothing.</summary>
        private static string PdfText(byte[] bytes, string at)
        {
            try
            {
                using var document = PdfDocument.Open(bytes);
                if (document.NumberOfPages > MaxAnthropicPdfPages)
                    throw new JsonException($"{at}: the PDF has {document.NumberOfPages} pages; at most {MaxAnthropicPdfPages} are read.");
                var pages = new List<string>(document.NumberOfPages);
                for (int page = 1; page <= document.NumberOfPages; page++)
                {
                    string text = ContentOrderTextExtractor.GetText(document.GetPage(page), true);
                    if (!string.IsNullOrWhiteSpace(text))
                        pages.Add(text.Trim());
                }
                return string.Join("\n\n", pages);
            }
            catch (JsonException)
            {
                throw;
            }
            catch (Exception ex)
            {
                throw new JsonException($"{at}.source.data: The PDF could not be read ({ex.GetType().Name}).");
            }
        }

        private static string ReadAnthropicSearchResult(JsonElement block, string at)
        {
            var sb = new StringBuilder();
            if (block.TryGetProperty("title", out JsonElement title) && title.ValueKind == JsonValueKind.String)
                sb.Append(title.GetString()).Append('\n');
            if (block.TryGetProperty("source", out JsonElement source) && source.ValueKind == JsonValueKind.String)
                sb.Append("Source: ").Append(source.GetString()).Append('\n');
            if (block.TryGetProperty("content", out JsonElement content))
                sb.Append(string.Join("\n", BlockTexts(content, $"{at}.content")));
            return sb.ToString();
        }

        /// <summary>The <c>text</c> of each text block in <paramref name="blocks"/> (other block kinds have none).</summary>
        private static IEnumerable<string> BlockTexts(JsonElement blocks, string at)
        {
            if (blocks.ValueKind != JsonValueKind.Array)
                throw new JsonException($"{at}: must be an array of content blocks.");
            foreach (JsonElement block in blocks.EnumerateArray())
            {
                if (block.ValueKind == JsonValueKind.Object && block.TryGetProperty("type", out JsonElement type)
                    && type.ValueKind == JsonValueKind.String && type.GetString() == "text"
                    && block.TryGetProperty("text", out JsonElement text) && text.ValueKind == JsonValueKind.String)
                    yield return text.GetString();
            }
        }

        private static ToolCall ReadAnthropicToolUse(JsonElement block, string at, int index)
        {
            string id = RequiredString(block, "id", at);
            string name = RequiredString(block, "name", at);
            Dictionary<string, object> arguments = new();
            if (block.TryGetProperty("input", out JsonElement input) && input.ValueKind != JsonValueKind.Null)
            {
                if (input.ValueKind != JsonValueKind.Object)
                    throw new JsonException($"{at}.input: Input should be a valid dictionary.");
                arguments = JsonSerializer.Deserialize<Dictionary<string, object>>(input.GetRawText()) ?? new();
            }
            return new ToolCall { Id = id, Name = name, Arguments = arguments, Index = index };
        }

        /// <summary>A <c>tool_result</c> block as a tool message. Its images are stored and added to
        /// <paramref name="images"/> for the user turn that follows.</summary>
        private static ChatMessage ReadAnthropicToolResult(JsonElement block, string at, UploadStoragePolicy uploads,
            ref List<string> images, ref int droppedImages)
        {
            var result = new ChatMessage { Role = "tool", ToolCallId = RequiredString(block, "tool_use_id", at) };
            if (CacheControlParser.TryParse(block, out var marker))
                result.CacheControl = marker;

            string content = string.Empty;
            if (block.TryGetProperty("content", out JsonElement contentEl) && contentEl.ValueKind != JsonValueKind.Null)
            {
                if (contentEl.ValueKind == JsonValueKind.String)
                    content = contentEl.GetString() ?? string.Empty;
                else if (contentEl.ValueKind == JsonValueKind.Array)
                {
                    var parts = new List<string>();
                    int i = 0;
                    foreach (JsonElement part in contentEl.EnumerateArray())
                    {
                        string partAt = $"{at}.content.{i++}";
                        string type = part.ValueKind == JsonValueKind.Object && part.TryGetProperty("type", out JsonElement t)
                            && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
                        switch (type)
                        {
                            case "text":
                                parts.Add(RequiredString(part, "text", partAt));
                                break;
                            case "image":
                                if (TryReadAnthropicImage(part, partAt, uploads) is { } path)
                                    (images ??= new List<string>()).Add(path);
                                else
                                    droppedImages++;
                                break;
                            case "document":
                                if (ReadAnthropicDocument(part, partAt) is { } document)
                                    parts.Add(document);
                                break;
                            case "search_result":
                                parts.Add(ReadAnthropicSearchResult(part, partAt));
                                break;
                            default:
                                throw new JsonException($"{partAt}.type: Input should be 'text', 'image', 'document' or 'search_result'.");
                        }
                    }
                    content = string.Join("\n", parts);
                }
                else
                    throw new JsonException($"{at}.content: must be a string or an array of content blocks.");
            }

            bool isError = block.TryGetProperty("is_error", out JsonElement err) && err.ValueKind == JsonValueKind.True;
            result.Content = isError ? "Error: " + content : content;
            return result;
        }

        private static void Count(Dictionary<string, int> counts, string key)
        {
            counts.TryGetValue(key, out int seen);
            counts[key] = seen + 1;
        }
    }
}
