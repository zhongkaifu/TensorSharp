// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Mistral 5's replies: <c>[THINK]</c>reasoning<c>[/THINK]</c>, the answer, and any number of calls,
    /// <c>[TOOL_CALLS]name[ARGS]{json}</c>, each ended by the end of its JSON object, the next call or the end of the reply. The model opens
    /// its reasoning itself.
    /// <para>
    /// <see cref="BpeTokenizer.QuotedMark"/> in front of a mark says that the model wrote the control token and not its text
    /// (<see cref="ReplyText"/>); in a reply that says so of its tokens (<see cref="ReplyText.TellingMark"/>), marks that lack it are text
    /// wherever they stand. In any other text every spelled mark counts, but for the exceptions below.
    /// </para>
    /// </summary>
    public sealed class Mistral5OutputParser : IOutputParser
    {
        private enum State { Text, Thinking, Name, Arguments }

        // What may end a run of text; a partial one at the end of a piece is held back. The reasoning stands in front of the answer, so its marks
        // are text behind the beginning of one (an answer about this format quotes them), and the opening one is text within the reasoning.
        private static readonly string[] Tags = { ChatTemplate.Mistral5ThinkOpen, ChatTemplate.Mistral5ThinkClose, ChatTemplate.Mistral5ToolCalls };
        private static readonly string[] TagsOfReasoning = Tags[1..], TagsOfAnswer = Tags[2..];
        private const char Mark = BpeTokenizer.QuotedMark;
        private static readonly string[] TokenTags = Tags.Select(tag => Mark + tag).ToArray();

        private readonly StringBuilder _buffer = new();
        private readonly StringBuilder _arguments = new();
        private readonly ToolArgumentTyper _argumentTyper = new();
        private State _state;
        private State _before;      // the text or reasoning that the marker of a call stands in
        private string _name = "";
        private HashSet<string> _declared = new();
        private int _callIndex;
        private bool _afterCall;   // no text since the last call: blanks between calls are not part of the answer
        private bool _answering;   // the answer has more than blanks, since the last call
        private bool _tokensMarked;   // the reply tells its control tokens from text
        // Where the arguments' JSON stands: open brackets, inside a string, after a backslash.
        private int _depth;
        private bool _inString, _escaped;

        public bool HasThinkingSupport => true;
        public bool HasToolSupport => true;
        public bool AlwaysRequired => true;

        /// <summary>True while the model reasons.</summary>
        public bool IsThinkingChannelOpen => _state == State.Thinking;

        public void Init(bool enableThinking, List<ToolFunction>? tools)
        {
            _buffer.Clear();
            _arguments.Clear();
            _state = State.Text;
            _name = "";
            _callIndex = 0;
            _afterCall = _answering = _tokensMarked = false;
            _declared = (tools ?? new()).Select(tool => tool.Name).ToHashSet(StringComparer.Ordinal);
            _argumentTyper.Reset(tools);
        }

        public ParsedOutput Add(string text, bool done)
        {
            _tokensMarked |= text.Contains(ReplyText.TellingMark);
            _buffer.Append(_tokensMarked ? text.Replace(ReplyText.TellingMark.ToString(), "", StringComparison.Ordinal) : text);
            var content = new StringBuilder();
            var thinking = new StringBuilder();
            var toolText = new StringBuilder();
            var calls = new List<ToolCall>();
            var unreadable = new List<ToolCall>();
            while (Step(done, content, thinking, toolText, calls, unreadable)) { }

            var result = new ParsedOutput { Content = content.ToString(), Thinking = thinking.ToString(), ToolCallText = toolText.ToString() };
            if (_state == State.Arguments) result.ToolCallName = _name;
            if (calls.Count > 0) result.ToolCalls = calls;
            if (unreadable.Count > 0) result.UnreadableToolCalls = unreadable;
            return result;
        }

        /// <summary>Takes the next part off the buffer; false when what is left needs more text.</summary>
        private bool Step(bool done, StringBuilder content, StringBuilder thinking, StringBuilder toolText, List<ToolCall> calls, List<ToolCall> unreadable)
        {
            string buf = _buffer.ToString();
            switch (_state)
            {
                case State.Text:
                case State.Thinking:
                {
                    string[] tags = _tokensMarked ? TokenTags : TagsOf(buf);
                    int at = FirstTag(buf, tags, out string tag), end = at >= 0 ? at : done ? buf.Length : buf.Length - HeldBack(buf, tags);
                    string shown = ReplyText.Unmarked(buf[..end]);
                    if (_afterCall) shown = shown.TrimStart();
                    _afterCall &= shown.Length == 0;
                    (_state == State.Thinking ? thinking : content).Append(shown);
                    Keep(buf[(end + tag.Length)..]);
                    if (at < 0) return false;
                    _before = _state;
                    _state = tag.EndsWith(ChatTemplate.Mistral5ThinkOpen, StringComparison.Ordinal) ? State.Thinking
                        : tag.EndsWith(ChatTemplate.Mistral5ToolCalls, StringComparison.Ordinal) ? State.Name : State.Text;
                    return true;
                }
                case State.Name:
                {
                    int end = buf.AsSpan().IndexOfAny('[', Mark);
                    string name = (end >= 0 ? buf[..end] : buf).Trim(), rest = end >= 0 ? buf[end..].TrimStart(Mark) : "";
                    // Earlier Mistral formats write an id between the name and the arguments.
                    int args = Begins(rest, ChatTemplate.Mistral5CallId) ? rest.IndexOf('[', 1) : 0;
                    string header = args >= 0 ? rest[args..] : "";
                    if (MayBeName(name) && name.Length > 0 && Begins(header, ChatTemplate.Mistral5Args))
                    {
                        _name = name;
                        Keep(header[ChatTemplate.Mistral5Args.Length..]);
                        _arguments.Clear();
                        (_depth, _inString, _escaped) = (0, false, false);
                        _state = State.Arguments;
                        return true;
                    }
                    if (MayBeName(name) && (Begins(ChatTemplate.Mistral5Args, header) || Begins(ChatTemplate.Mistral5CallId, rest)))
                    {
                        if (!done) return false;
                        if (name.Length > 0) Close(name, "", endOfReply: true, calls, unreadable);   // the reply broke off in the call's name
                        _buffer.Clear();
                        _state = State.Text;
                        return false;
                    }
                    // No call, but a marker that the text quotes.
                    _state = _before;
                    (_state == State.Thinking ? thinking : content).Append(ChatTemplate.Mistral5ToolCalls);
                    _afterCall = false;
                    _answering |= _state == State.Text;
                    return true;
                }
                default:
                {
                    int end = EndOfArguments(buf, done, out bool closed);
                    string part = ReplyText.Unmarked(buf[..end]);
                    _arguments.Append(part);
                    toolText.Append(part);
                    Keep(buf[end..]);
                    if (!closed && !done) return false;
                    Close(_name, _arguments.ToString(), endOfReply: !closed, calls, unreadable);
                    _state = State.Text;
                    return closed;
                }
            }
        }

        /// <summary>How much of <paramref name="buf"/> is arguments: up to the end of the JSON object, or a tag outside its strings
        /// (<paramref name="closed"/>), or what may be the beginning of one.</summary>
        private int EndOfArguments(string buf, bool done, out bool closed)
        {
            closed = false;
            for (int i = 0; i < buf.Length; i++)
            {
                char c = buf[i];
                if (_inString)
                {
                    if (_escaped) _escaped = false;
                    else if (c == '\\') _escaped = true;
                    else if (c == '"') _inString = false;
                    continue;
                }
                if (c is '[' or Mark)
                {
                    foreach (string tag in c == Mark ? TokenTags : Tags)
                    {
                        if (string.CompareOrdinal(buf, i, tag, 0, tag.Length) == 0)
                        {
                            closed = true;   // the tag is the next state's
                            return i;
                        }
                        if (!done && buf.Length - i < tag.Length && string.CompareOrdinal(buf, i, tag, 0, buf.Length - i) == 0) return i;
                    }
                }
                if (c == '"') _inString = true;
                else if (c is '{' or '[') _depth++;
                else if (c is '}' or ']' && --_depth <= 0)
                {
                    closed = true;
                    return i + 1;
                }
            }
            return buf.Length;
        }

        private void Close(string name, string body, bool endOfReply, List<ToolCall> calls, List<ToolCall> unreadable)
        {
            if (name.Length == 0) return;
            var arguments = new Dictionary<string, object?>();
            string? problem = null;
            try
            {
                using JsonDocument? doc = string.IsNullOrWhiteSpace(body) ? null : JsonText.Parse(body.Trim());
                if (doc != null && doc.RootElement.ValueKind != JsonValueKind.Object) problem = "its arguments are not a JSON object.";
                else if (doc != null)
                    foreach (JsonProperty p in doc.RootElement.EnumerateObject()) arguments[p.Name] = _argumentTyper.TypeJson(name, p.Name, p.Value);
            }
            catch (JsonException error)
            {
                problem = $"its arguments are not valid JSON ({error.Message}).";
            }
            ToolCall call = problem == null ? new ToolCall { Name = name, Arguments = arguments }
                : ToolCall.Unreadable(name, 0, problem, "with all of its arguments as one JSON object.");
            (_afterCall, _answering) = (true, false);
            call.Index = _callIndex++;
            call.EndedWithReply = endOfReply;
            (problem == null ? calls : unreadable).Add(call);
        }

        /// <summary>Whether what stands behind a call's marker may be the name of a function, or the beginning of one.</summary>
        private bool MayBeName(string name) => name.Length == 0 || _declared.Any(known => Begins(known, name))
            || (name.Length <= 128 && (char.IsLetterOrDigit(name[0]) || name[0] == '_') && name.All(c => char.IsLetterOrDigit(c) || "_-.:/".Contains(c)));

        private static bool Begins(string text, string start) => text.StartsWith(start, StringComparison.Ordinal);

        private void Keep(string rest) => _buffer.Clear().Append(rest);

        /// <summary>The tags that may end the text or reasoning at the beginning of <paramref name="buf"/>.</summary>
        private string[] TagsOf(string buf)
        {
            if (_state == State.Thinking) return TagsOfReasoning;
            string text = buf.TrimStart();
            _answering |= text.Length > 0 && !Tags.Any(tag => Begins(tag, text) || Begins(text, tag));
            return _answering ? TagsOfAnswer : Tags;
        }

        private static int FirstTag(string buf, string[] tags, out string tag)
        {
            (int best, tag) = (-1, "");
            foreach (string t in tags)
                if (buf.IndexOf(t, StringComparison.Ordinal) is >= 0 and int at && (best < 0 || at < best)) (best, tag) = (at, t);
            return best;
        }

        /// <summary>The longest end of <paramref name="buf"/> that one of the tags may begin with.</summary>
        private static int HeldBack(string buf, string[] tags)
            => tags.Max(tag => Enumerable.Range(0, Math.Min(tag.Length, buf.Length + 1)).Last(n => buf.EndsWith(tag[..n], StringComparison.Ordinal)));
    }
}
