// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace TensorSharp.Runtime.Grammar;

public enum QwenXmlToolChoice { Required, Named, Auto }

/// <summary>
/// The tool calls of families that write Qwen3-Coder XML (LFM3, Qwen4), as an immutable recipe;
/// every generation gets its own constraint. <c>tool_choice</c> <c>required</c> or a named function
/// shapes the whole reply:
/// <code>
/// root    := ws BLOCK (ws BLOCK)* ws          (one BLOCK for a named choice or without parallel_tool_calls)
/// BLOCK   := &lt;tool_call&gt; ws CALL ws &lt;/tool_call&gt;
/// CALL    := &lt;function=NAME&gt; MEMBERS ws &lt;/function&gt;
/// MEMBERS := required parameters in schema order, then optional ones in any order
/// PARAM   := ws &lt;parameter=KEY&gt; VALUE &lt;/parameter&gt;
/// VALUE   := raw text without &lt;/parameter&gt; (a schema that may be a string; the
///            framing newlines are the parser's) | a listed enum value | ws JSON ws
/// </code>
/// It arms after <c>&lt;/think&gt;</c> when the request reasons (a thinking budget closes the
/// block too) and at the first token otherwise, where the prompt itself closed the block.
/// <para>
/// <c>auto</c> leaves the reply free until the model opens a call (<see cref="OnDemand"/>), and then holds
/// it to that call, as llama.cpp's server does: the model cannot end its turn inside it. What follows is
/// another call or the end of the turn. The grammar is wider than the one above wherever a reply that
/// works without it would be refused (<see cref="Rules.Call"/>).
/// </para>
/// <c>none</c> leaves the tools out of the prompt, and the reply unconstrained.
/// </summary>
public sealed class QwenXmlToolGrammar : IToolCallGrammar
{
    public const string CallOpen = "<tool_call>";
    public const string CallClose = "</tool_call>";
    private const string FunctionOpen = "<function=";
    private const string FunctionClose = "</function>";
    private const string ParameterOpen = "<parameter=";
    private const string ParameterClose = "</parameter>";
    private const string ReasoningEnd = "</think>";

    public string Source { get; }
    public QwenXmlToolChoice Choice { get; }

    private QwenXmlToolGrammar(string source, QwenXmlToolChoice choice) => (Source, Choice) = (source, choice);

    /// <summary>Whether a model writes this form, as its tested template teaches it. Qwen4 and Flash Next
    /// share an architecture: Flash Next and the earlier Qwen families are left alone.</summary>
    public static bool AppliesTo(string? architecture, string? template)
        => ChatProtocolRegistry.For(architecture)?.Id switch
        {
            "lfm3" => true,
            "qwen4exp" => ChatTemplate.IsQwen4Template(template),
            _ => false,
        };

    public GrammarConstraint NewConstraint(ITokenizer tokenizer, bool thinking)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        GrammarMaskCache grammar = GrammarLibrary.ForGbnf(Source, tokenizer, CallTags(tokenizer));
        if (Choice == QwenXmlToolChoice.Auto)
            return GrammarConstraint.OnDemand(Task.FromResult<GrammarMaskCache?>(grammar), tokenizer, CallMarkers(thinking));
        var constraint = GrammarLibrary.NewConstraint(grammar, tokenizer);
        if (thinking) constraint.ActivateAfter(ReasoningEnd);
        return constraint;
    }

    /// <summary>
    /// The constraint of a reply that may call <paramref name="tools"/> (<c>tool_choice</c> <c>auto</c>). Its grammar is
    /// made on a worker, once for the requests that declare the same tools, so the first token does not wait for it.
    /// Tools it cannot be written for leave the reply unconstrained, and <paramref name="declined"/> hears why.
    /// </summary>
    public static GrammarConstraint OnDemand(IReadOnlyList<ToolFunction> tools, ITokenizer tokenizer, bool thinking,
        bool parallelToolCalls, Action<string> declined)
    {
        ArgumentNullException.ThrowIfNull(tools);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ToolFunction[] declared = tools.ToArray();
        var key = new StringBuilder(parallelToolCalls ? "qwen-xml auto" : "qwen-xml auto, one call");
        foreach (ToolFunction tool in declared)
        {
            string schema = ParameterSchema(tool);
            key.Append('\n').Append(tool.Name?.Length ?? 0).Append(':').Append(tool.Name)
                .Append(DeclaresParameters(tool) ? ' ' : '?').Append(schema.Length).Append(':').Append(schema);
        }
        var grammar = GrammarLibrary.OnDemand(key.ToString(), tokenizer,
            () => (Compile(declared, QwenXmlToolChoice.Auto, null, parallelToolCalls).Source, CallTags(tokenizer)),
            ex => declined(ex.Message));
        return GrammarConstraint.OnDemand(grammar, tokenizer, CallMarkers(thinking));
    }

    /// <summary>What the model writes before a call's grammar takes over. A tag in its reasoning opens none.</summary>
    private static string[] CallMarkers(bool thinking) => thinking ? new[] { ReasoningEnd, CallOpen } : new[] { CallOpen };

    /// <summary>The call tags are USER_DEFINED tokens in the vocabularies that have them, which the grammar trie leaves
    /// out unless they are allowed by name; spelled out in plain tokens they match the same text.</summary>
    private static List<int> CallTags(ITokenizer tokenizer)
    {
        var allowed = new List<int>();
        foreach (string tag in new[] { CallOpen, CallClose, FunctionOpen, FunctionClose, ParameterOpen, ParameterClose })
        {
            int id = tokenizer.LookupToken(tag);
            if (id >= 0) allowed.Add(id);
        }
        return allowed;
    }

    public static QwenXmlToolGrammar Compile(IReadOnlyList<ToolFunction> tools, QwenXmlToolChoice choice,
        string? namedTool = null, bool parallelToolCalls = true)
    {
        if (tools == null || tools.Count == 0) throw Unsupported("tool_choice requires at least one declared function");
        if (choice == QwenXmlToolChoice.Auto) return new(AutoSource(tools, parallelToolCalls), choice);
        if (tools.Count > 64) throw Unsupported("at most 64 functions are supported by the tool-call grammar");
        var rules = new Rules();
        var names = new HashSet<string>(StringComparer.Ordinal);
        var calls = new List<string>();
        foreach (ToolFunction tool in tools)
        {
            ValidateName(tool.Name, "function");
            if (!names.Add(tool.Name)) throw Unsupported($"duplicate function name '{tool.Name}'");
            if (choice == QwenXmlToolChoice.Named && tool.Name != namedTool) continue;
            using JsonDocument document = JsonDocument.Parse(ParameterSchema(tool));
            JsonElement root = document.RootElement;
            string members = rules.Members(root, root);
            string call = rules.Next("call");
            rules.Add(call, Literal(FunctionOpen + tool.Name + ">") + " " + members + " ws " + Literal(FunctionClose));
            calls.Add(call);
        }
        if (calls.Count == 0) throw Unsupported($"tool_choice names undeclared function '{namedTool}'");
        rules.Add("call", string.Join(" | ", calls));
        rules.Add("block", Literal(CallOpen) + " ws call ws " + Literal(CallClose));
        // A named choice is one call to that function, as OpenAI and vLLM serve it: with thinking
        // on, LFM3 forced to a function it did not want wrote the same call twice.
        bool several = parallelToolCalls && choice != QwenXmlToolChoice.Named;
        rules.Add("root", "ws block" + (several ? " (ws block)*" : "") + " ws");
        return new(rules.Emit(), choice);
    }

    /// <summary>
    /// What may follow a <c>&lt;tool_call&gt;</c> the model wrote on its own (the marker itself is not part of it):
    /// <code>
    /// root  := gap (&lt;function= NAME&gt; PARAMETERS &lt;/function&gt; close | aside)
    /// close := gap (&lt;/tool_call&gt; gap (end | &lt;tool_call&gt; root) | aside)      (no further call without parallel calls)
    /// </code>
    /// <c>aside</c> is any text that does not begin with a tag, and lets the reply go: a tag that is only mentioned, or
    /// a call written as JSON, stays what it is without a grammar.
    /// </summary>
    private static string AutoSource(IReadOnlyList<ToolFunction> tools, bool parallelToolCalls)
    {
        var rules = new Rules();
        rules.AddReplyRules();
        var calls = new List<string>();
        int states = MaxParameterStates;
        foreach (ToolFunction tool in tools)
        {
            ValidateName(tool.Name, "function");
            using JsonDocument document = JsonDocument.Parse(ParameterSchema(tool));
            calls.Add(Literal(tool.Name + ">") + " " + rules.Call(document.RootElement, DeclaresParameters(tool), ref states));
        }
        rules.Add("root", "gap (" + Literal(FunctionOpen) + " (" + string.Join(" | ", calls) + ") | aside)");
        rules.Add("close", "gap (" + Literal(CallClose) + " gap" + (parallelToolCalls ? " (\"\" | " + Literal(CallOpen) + " root)" : "") + " | aside)");
        return rules.Emit();
    }

    /// <summary>Most (missing required parameters, next parameter) pairs an auto grammar spells out over all its functions;
    /// a function past them takes its parameters in any order without a check that the required ones are there.</summary>
    private const int MaxParameterStates = 8192;

    /// <summary>A function that declares nothing about its parameters says nothing about what it takes either.</summary>
    private static bool DeclaresParameters(ToolFunction tool) => tool.ParametersSchemaJson != null || tool.Parameters is { Count: > 0 };

    /// <summary>The client's schema when it sent one, else the flattened parameters.</summary>
    private static string ParameterSchema(ToolFunction tool)
    {
        if (tool.ParametersSchemaJson != null) return tool.ParametersSchemaJson;
        var properties = new Dictionary<string, object>();
        foreach (var (name, parameter) in tool.Parameters ?? new())
        {
            var schema = new Dictionary<string, object> { ["type"] = string.IsNullOrEmpty(parameter.Type) ? "string" : parameter.Type };
            if (parameter.Enum is { Count: > 0 } && (string)schema["type"] == "string") schema["enum"] = parameter.Enum;
            properties[name] = schema;
        }
        return JsonSerializer.Serialize(new { type = "object", properties, required = tool.Required ?? new() });
    }

    private static NotSupportedException Unsupported(string detail)
        => new("Unsupported tool schema/policy for the Qwen-XML tool-call grammar: " + detail + ".");

    private static void ValidateName(string name, string kind)
    {
        if (string.IsNullOrEmpty(name) || name.Length > 128 || name.Any(c => char.IsControl(c) || char.IsWhiteSpace(c) || c is '<' or '>'))
            throw Unsupported($"{kind} names must be nonempty and contain no whitespace, angle brackets or control characters");
    }

    /// <summary>A GBNF literal: the characters themselves but for what its syntax escapes.</summary>
    private static string Literal(string value)
    {
        var literal = new StringBuilder(value.Length + 2).Append('"');
        foreach (char c in value)
            _ = c switch
            {
                '"' or '\\' => literal.Append('\\').Append(c),
                '\n' => literal.Append("\\n"),
                '\r' => literal.Append("\\r"),
                '\t' => literal.Append("\\t"),
                < ' ' or '\x7F' => literal.Append("\\x").Append(((int)c).ToString("X2", CultureInfo.InvariantCulture)),
                _ => literal.Append(c),
            };
        return literal.Append('"').ToString();
    }

    private sealed class Rules
    {
        private readonly Dictionary<string, string> _rules = new(StringComparer.Ordinal);
        private int _next;
        private string? _raw;

        public Rules()
        {
            foreach (string line in JsonSchemaGrammarCompiler.JsonValueGrammar.Split('\n'))
            {
                int separator = line.IndexOf("::=", StringComparison.Ordinal);
                if (separator < 0) continue;
                string name = line[..separator].Trim();
                if (name != "root") Add(name, line[(separator + 3)..].Trim());
            }
            Add("integer", "\"-\"? (\"0\" | [1-9] [0-9]*)");
        }

        public string Next(string prefix) => prefix + "-" + _next++;
        public void Add(string name, string body) => _rules[name] = body;
        public string Emit() => string.Join("\n", _rules.Select(p => p.Key + " ::= " + p.Value)) + "\n";

        /// <summary>A function's parameters: required ones in schema order, then any number of
        /// optional ones in any order (llama.cpp's members_of).</summary>
        public string Members(JsonElement schema, JsonElement root)
        {
            if (schema.ValueKind != JsonValueKind.Object
                || !schema.TryGetProperty("properties", out JsonElement properties) || properties.ValueKind != JsonValueKind.Object)
                return "\"\"";
            var required = new HashSet<string>(StringComparer.Ordinal);
            if (schema.TryGetProperty("required", out JsonElement list) && list.ValueKind == JsonValueKind.Array)
                foreach (JsonElement name in list.EnumerateArray())
                    if (name.ValueKind == JsonValueKind.String) required.Add(name.GetString()!);
            var mandatory = new List<string>();
            var optional = new List<string>();
            foreach (JsonProperty property in properties.EnumerateObject())
            {
                ValidateName(property.Name, "parameter");
                string parameter = Next("param");
                Add(parameter, Literal(ParameterOpen + property.Name + ">") + " " + Value(Resolve(property.Value, root, 0), root)
                    + " " + Literal(ParameterClose));
                (required.Contains(property.Name) ? mandatory : optional).Add(parameter);
            }
            string body = string.Join(" ", mandatory.Select(p => "ws " + p));
            if (optional.Count > 0)
                body += (body.Length > 0 ? " " : "") + "(ws (" + string.Join(" | ", optional) + "))*";
            if (body.Length == 0) return "\"\"";
            string rule = Next("members");
            Add(rule, body);
            return rule;
        }

        // ---- The reply of an auto choice (AutoSource) ----
        //
        // Every rule below ends in the rule that follows it, so a rule that stops without one ends the reply there: "any"
        // lets the model write, and stop, as it likes.

        /// <summary>Required parameters a function's states keep apart (2^n of them).</summary>
        private const int MaxTrackedRequired = 5;

        /// <summary>Values of an enum that are spelled out; a longer list is left to the client.</summary>
        private const int MaxEnumValues = 256;

        /// <summary>
        /// The parameters of a function, in any order, to its close: the name of the rule that starts them. A state is
        /// the set of required parameters still missing, and the close waits for the last of them. An undeclared name is
        /// taken where the schema allows further ones, a text value may be anything up to <c>&lt;/parameter&gt;</c>, a
        /// number, a boolean, null, an array and an object are JSON (with Python's spellings of the literals, which the
        /// template itself writes), and null is taken for any optional parameter.
        /// </summary>
        public string Call(JsonElement schema, bool declared, ref int states)
        {
            JsonElement properties = default;
            bool named = declared && schema.ValueKind == JsonValueKind.Object
                && schema.TryGetProperty("properties", out properties) && properties.ValueKind == JsonValueKind.Object;
            bool open = !named || schema.TryGetProperty("patternProperties", out _)
                || (schema.TryGetProperty("additionalProperties", out JsonElement more) && more.ValueKind is JsonValueKind.True or JsonValueKind.Object);
            HashSet<string> required = RequiredNames(schema);
            var parameters = new List<(string Name, string Value, bool Text, int Bit)>();
            var tracked = new List<string>();
            if (named)
                foreach (JsonProperty property in properties.EnumerateObject())
                {
                    if (property.Name.Length == 0 || property.Name.Any(c => char.IsControl(c) || c is '<' or '>'))
                        throw Unsupported("parameter names must be nonempty and contain no angle brackets or control characters");
                    bool needed = required.Contains(property.Name);
                    string value = Next("value");
                    Add(value, ReplyValue(property.Value, schema, needed, out bool text) + " " + Literal(ParameterClose));
                    parameters.Add((property.Name, value, text, needed ? tracked.Count : -1));
                    if (needed) tracked.Add(property.Name);
                }
            int choices = parameters.Count + (open ? 1 : 0), bits = tracked.Count;
            if (bits > MaxTrackedRequired || choices << bits > states) bits = 0;
            states -= choices << bits;

            string call = Next("call");
            string State(int missing, bool afterText) => call + "-" + missing + (afterText ? "t" : "");
            for (int missing = 0; missing < 1 << bits; missing++)
            {
                var next = new List<string>();
                foreach (var (name, value, text, bit) in parameters)
                {
                    int left = missing;
                    if (bit >= 0 && bits > 0)
                    {
                        if ((missing & (1 << bit)) == 0) continue;   // written already
                        left &= ~(1 << bit);
                    }
                    next.Add(Literal(name + ">") + " " + value + " " + State(left, text));
                }
                if (open) next.Add("[^<>\\x00-\\x1F]+ \">\" " + Raw() + " " + Literal(ParameterClose) + " " + State(missing, true));
                var body = new List<string>();
                if (next.Count > 0) body.Add(Literal(ParameterOpen) + " (" + string.Join(" | ", next) + ")");
                if (missing == 0) body.Add(Literal(FunctionClose) + " close");
                Add(State(missing, false), "gap (" + string.Join(" | ", body) + ")");
                Add(State(missing, true), State(missing, false) + " | " + (missing == 0 ? "over" : "over-short"));
            }
            return State((1 << bits) - 1, false);
        }

        private static HashSet<string> RequiredNames(JsonElement schema)
        {
            var required = new HashSet<string>(StringComparer.Ordinal);
            if (schema.ValueKind == JsonValueKind.Object && schema.TryGetProperty("required", out JsonElement list) && list.ValueKind == JsonValueKind.Array)
                foreach (JsonElement name in list.EnumerateArray())
                    if (name.ValueKind == JsonValueKind.String) required.Add(name.GetString()!);
            return required;
        }

        /// <summary>A value of an auto choice's call, without its close tag; <paramref name="text"/> when it may be any text.</summary>
        private string ReplyValue(JsonElement declared, JsonElement root, bool required, out bool text)
        {
            text = false;
            JsonElement? schema = ToolArgumentSchema.Resolve(declared, root, 0);
            HashSet<string> types = ToolArgumentSchema.Types(declared, root, 0);
            bool nullable = !required || types.Contains("null")
                || (schema is { } s && s.TryGetProperty("nullable", out JsonElement flag) && flag.ValueKind == JsonValueKind.True);
            if (schema is { } listed && listed.TryGetProperty("enum", out JsonElement values)
                && values.ValueKind == JsonValueKind.Array && values.GetArrayLength() is > 0 and <= MaxEnumValues)
                return "line (" + string.Join(" | ", values.EnumerateArray().SelectMany(value => value.ValueKind switch
                {
                    // The parser keeps a string value's text and reads the others as JSON or Python writes them.
                    JsonValueKind.String => new[] { Literal(value.GetString()!) },
                    JsonValueKind.True => new[] { "\"true\"", "\"True\"" },
                    JsonValueKind.False => new[] { "\"false\"", "\"False\"" },
                    JsonValueKind.Null => new[] { "\"null\"", "\"None\"" },
                    _ => new[] { Literal(value.GetRawText()) },
                }).Concat(nullable ? new[] { "\"null\"", "\"None\"" } : Array.Empty<string>()).Distinct()) + ") line";
            var kinds = new List<string>();
            foreach (string type in types)
                switch (type)
                {
                    case "integer": kinds.Add("j-integer"); break;
                    case "number": kinds.Add("j-number"); break;
                    case "boolean": kinds.Add("\"true\" | \"false\" | \"True\" | \"False\""); break;
                    case "object": kinds.Add("j-object"); break;
                    case "array": kinds.Add("j-array"); break;
                    case "null": break;
                    default: text = true; break;   // a string, or a type the schema language does not have
                }
            text |= kinds.Count == 0 && !types.Contains("null");
            if (text) return Raw();
            if (nullable) kinds.Add("\"null\" | \"None\"");
            return "gap (" + string.Join(" | ", kinds) + ") gap";
        }

        /// <summary>The rules an auto choice's calls share.</summary>
        public void AddReplyRules()
        {
            Add("gap", "[ \\t\\r\\n]{0,20}");
            Add("line", "\"\" | \"\\n\" | \"\\r\\n\"");
            Add("any", ".*");
            Add("aside", "[^< \\t\\r\\n] any");
            // JSON as models write it: any indentation (the bound only ends a run of blanks) and numbers of any length.
            Add("j-ws", "[ \\t\\r\\n]{0,200}");
            Add("j-value", "j-object | j-array | j-string | j-number | \"true\" | \"false\" | \"null\"");
            Add("j-object", "\"{\" j-ws (j-pair (j-ws \",\" j-ws j-pair)* j-ws)? \"}\"");
            Add("j-pair", "j-string j-ws \":\" j-ws j-value");
            Add("j-array", "\"[\" j-ws (j-value (j-ws \",\" j-ws j-value)* j-ws)? \"]\"");
            Add("j-string", "\"\\\"\" j-char* \"\\\"\"");
            Add("j-char", "[^\"\\\\\\x00-\\x1F] | \"\\\\\" ([\"\\\\bfnrt/] | \"u\" [0-9a-fA-F]{4})");
            Add("j-integer", "\"-\"? (\"0\" | [1-9] [0-9]*)");
            Add("j-number", "j-integer (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?");
            // A text value whose </parameter> was part of it: the parser ends the value there, finds text where a tag
            // belongs and reports a call it cannot read. The grammar lets such a reply go (what it would close instead is
            // the call with half its value), but not one that ends, or that goes on to </tool_call> or to another call
            // without </function>. While a required parameter is missing no close tag begins at all: its first token would
            // leave nothing to go on with.
            Add("over", "j-ws ([^< \\t\\r\\n] any | \"<\" (over-open | \"/\" ([^ft] any | \"f\" over-f0)))");
            Add("over-short", "j-ws ([^< \\t\\r\\n] any | \"<\" over-open)");
            Add("over-open", "[^/fpt] any | \"f\" over-n0 | \"p\" over-p0 | \"t\" over-t0");
            Leaves("over-n", FunctionOpen[2..]);
            Leaves("over-p", ParameterOpen[2..]);
            Leaves("over-t", CallOpen[2..]);
            Leaves("over-f", FunctionClose[3..]);
        }

        /// <summary>Text that leaves <paramref name="tag"/> at some character, and is free from there.</summary>
        private void Leaves(string prefix, string tag)
        {
            for (int i = 0; i < tag.Length; i++)
                Add(prefix + i, "[^" + tag[i] + "] any" + (i + 1 < tag.Length ? " | " + Literal(tag[i].ToString()) + " " + prefix + (i + 1) : ""));
        }

        private string Value(JsonElement s, JsonElement root)
        {
            if (s.ValueKind != JsonValueKind.Object) return Raw();
            if (s.TryGetProperty("enum", out JsonElement values) && values.ValueKind == JsonValueKind.Array && values.GetArrayLength() > 0)
            {
                // The parser keeps a string value's text and JSON-parses anything else, so
                // strings are written bare and other literals as JSON.
                var alternatives = values.EnumerateArray().Select(v => v.ValueKind == JsonValueKind.String
                    ? Literal(v.GetString()!) : Literal(v.GetRawText())).Distinct().ToList();
                return "\"\\n\"? (" + string.Join(" | ", alternatives) + ") \"\\n\"?";
            }
            string type = Type(s);
            return type switch
            {
                "integer" => "ws integer ws",
                "number" => "ws number ws",
                "boolean" => "ws boolean ws",
                "null" => "ws null ws",
                "object" or "array" => "ws value ws",
                _ => Raw(),   // string, a union with string, or no type at all
            };
        }

        /// <summary>Raw text up to the parameter's close (the parser reads a declared string
        /// as text, so it may hold newlines, quotes and markup other than that close).</summary>
        private string Raw()
        {
            if (_raw == null)
            {
                _raw = "raw";
                ForbiddenText(_raw, ParameterClose);
            }
            return _raw;
        }

        private static JsonElement Resolve(JsonElement schema, JsonElement root, int depth)
        {
            if (schema.ValueKind != JsonValueKind.Object || !schema.TryGetProperty("$ref", out JsonElement reference))
                return schema;
            if (depth > 16) throw Unsupported("recursive $ref schemas are not supported");
            string path = reference.ValueKind == JsonValueKind.String ? reference.GetString()! : "";
            if (!path.StartsWith("#/", StringComparison.Ordinal)) throw Unsupported($"$ref '{path}' is not a local reference");
            JsonElement target = root;
            foreach (string segment in path[2..].Split('/'))
            {
                string key = segment.Replace("~1", "/", StringComparison.Ordinal).Replace("~0", "~", StringComparison.Ordinal);
                if (target.ValueKind != JsonValueKind.Object || !target.TryGetProperty(key, out target))
                    throw Unsupported($"$ref '{path}' does not resolve");
            }
            return Resolve(target, root, depth + 1);
        }

        private static string Type(JsonElement s)
        {
            if (s.TryGetProperty("type", out JsonElement type))
            {
                if (type.ValueKind == JsonValueKind.String) return type.GetString()!;
                if (type.ValueKind == JsonValueKind.Array)
                {
                    string[] names = type.EnumerateArray().Where(t => t.ValueKind == JsonValueKind.String)
                        .Select(t => t.GetString()!).Where(t => t != "null").Distinct().ToArray();
                    return names.Length == 1 ? names[0] : "string";
                }
            }
            if (s.TryGetProperty("properties", out _)) return "object";
            if (s.TryGetProperty("items", out _)) return "array";
            return "string";
        }

        // A small DFA over the characters of the forbidden word: any text that never contains
        // it (llama.cpp's until(close), which the parser mirrors).
        private void ForbiddenText(string prefix, string forbidden)
        {
            var states = new List<string> { "" };
            for (int i = 1; i < forbidden.Length; ++i) states.Add(forbidden[..i]);
            char[] alphabet = forbidden.Distinct().OrderBy(c => c).ToArray();
            string excluded = new(alphabet.SelectMany(c => c is '\\' or ']' or '[' or '^' or '-' ? new[] { '\\', c } : new[] { c }).ToArray());
            for (int i = 0; i < states.Count; ++i)
            {
                var alternatives = new List<string> { "\"\"", "[^" + excluded + "] " + prefix + "-0" };
                foreach (char c in alphabet)
                {
                    string next = states[i] + c;
                    if (next.EndsWith(forbidden, StringComparison.Ordinal)) continue;
                    int longest = Enumerable.Range(0, states.Count).Where(k => next.EndsWith(states[k], StringComparison.Ordinal))
                        .OrderByDescending(k => states[k].Length).First();
                    alternatives.Add(Literal(c.ToString(CultureInfo.InvariantCulture)) + " " + prefix + "-" + longest);
                }
                Add(prefix + "-" + i, string.Join(" | ", alternatives));
            }
            Add(prefix, prefix + "-0");
        }
    }
}
