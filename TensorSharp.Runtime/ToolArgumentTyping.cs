// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// Reads a tool's declared parameters schema: the JSON Schema a client sends, with local
    /// <c>$ref</c>, type unions, <c>enum</c>, <c>const</c> and <c>anyOf</c> / <c>oneOf</c> /
    /// <c>allOf</c>. Shared by every output parser that types a tool call's arguments and by the
    /// tool-call grammars, so a schema reads the same way wherever it is used.
    /// </summary>
    internal static class ToolArgumentSchema
    {
        internal const int MaxDepth = 64;
        private const int MaxSchemaVisits = 4096;

        /// <summary>
        /// Caps the TOTAL work of one schema walk. Tool schemas come from the client and may share or
        /// cycle <c>$ref</c> targets; a depth cap alone still lets a union of two refs to the same
        /// target fan out 2^MaxDepth calls (a hung request thread), and a cycle through a union with
        /// no depth guard overflows the stack (a dead process). An exhausted walk answers "no
        /// information", the same as a schema that says nothing.
        /// </summary>
        private sealed class SchemaWalk
        {
            private int _remaining = MaxSchemaVisits;

            internal bool Visit() => --_remaining >= 0;
        }

        /// <summary>The tool's declared parameters schema; a flat declaration (no JSON Schema
        /// object) is rebuilt from its parsed parameter types.</summary>
        internal static JsonElement? ParameterSchema(ToolFunction tool)
        {
            string json;
            if (tool.ParametersSchemaJson != null)
                json = tool.ParametersSchemaJson;
            else if (tool.Parameters is { Count: > 0 })
            {
                var properties = new Dictionary<string, object>();
                foreach (var parameter in tool.Parameters)
                    properties[parameter.Key] = string.IsNullOrEmpty(parameter.Value.Type)
                        ? new Dictionary<string, object>()
                        : new Dictionary<string, object> { ["type"] = parameter.Value.Type };
                json = JsonSerializer.Serialize(new Dictionary<string, object>
                {
                    ["type"] = "object",
                    ["properties"] = properties,
                });
            }
            else
                return null;
            try
            {
                using JsonDocument document = JsonDocument.Parse(json);
                return document.RootElement.ValueKind == JsonValueKind.Object ? document.RootElement.Clone() : null;
            }
            catch (JsonException)
            {
                return null;
            }
        }

        /// <summary>The same as the text that a tool-call grammar is compiled from: the client's schema as it sent it, else one of the
        /// flattened parameters, with those that a call has to have.</summary>
        internal static string ParameterSchemaText(ToolFunction tool)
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

        /// <summary>A local <c>$ref</c> (<c>#/$defs/X</c>, <c>#/definitions/X</c>) resolved
        /// against the parameters schema.</summary>
        internal static JsonElement? Resolve(JsonElement schema, JsonElement? root, int depth)
        {
            if (depth > MaxDepth || schema.ValueKind != JsonValueKind.Object)
                return schema.ValueKind == JsonValueKind.Object ? schema : null;
            if (!schema.TryGetProperty("$ref", out JsonElement reference) || reference.ValueKind != JsonValueKind.String
                || root == null)
                return schema;
            string path = reference.GetString() ?? "";
            if (!path.StartsWith("#/", StringComparison.Ordinal))
                return null;
            JsonElement target = root.Value;
            foreach (string segment in path.Substring(2).Split('/'))
            {
                string key = segment.Replace("~1", "/", StringComparison.Ordinal).Replace("~0", "~", StringComparison.Ordinal);
                if (target.ValueKind != JsonValueKind.Object || !target.TryGetProperty(key, out target))
                    return null;
            }
            return Resolve(target, root, depth + 1);
        }

        /// <summary>The schema and the parts of its <c>allOf</c>, theirs included: a value has to be
        /// valid against every one of them. The schema itself comes first; none when it is no schema.</summary>
        private static List<JsonElement> Parts(JsonElement schema, JsonElement? root, int depth, SchemaWalk walk)
        {
            var parts = new List<JsonElement>();
            Collect(schema, depth);
            return parts;

            void Collect(JsonElement part, int at)
            {
                if (at > MaxDepth || !walk.Visit() || Resolve(part, root, at) is not { } s)
                    return;
                parts.Add(s);
                if (s.TryGetProperty("allOf", out JsonElement all) && all.ValueKind == JsonValueKind.Array)
                    foreach (JsonElement inner in all.EnumerateArray())
                        Collect(inner, at + 1);
            }
        }

        /// <summary>The schema of the member <paramref name="name"/> of an object schema: its
        /// declared property, else the schema of its additional properties.</summary>
        internal static JsonElement? SchemaProperty(JsonElement? schema, string name, JsonElement? root)
        {
            if (schema == null)
                return null;
            JsonElement? others = null;
            foreach (JsonElement s in Parts(schema.Value, root, 0, new SchemaWalk()))
            {
                if (s.TryGetProperty("properties", out JsonElement properties)
                    && properties.ValueKind == JsonValueKind.Object
                    && properties.TryGetProperty(name, out JsonElement property))
                    return Resolve(property, root, 0);
                if (others == null && s.TryGetProperty("additionalProperties", out JsonElement additional)
                    && additional.ValueKind == JsonValueKind.Object)
                    others = additional;
            }
            return others == null ? null : Resolve(others.Value, root, 0);
        }

        /// <summary>The schema of the items of an array schema (<see cref="ContainerSchema(JsonElement, JsonElement?, bool)"/>).</summary>
        internal static JsonElement? ItemSchema(JsonElement? container, JsonElement? root)
        {
            if (container != null)
                foreach (JsonElement s in Parts(container.Value, root, 0, new SchemaWalk()))
                    if (s.TryGetProperty("items", out JsonElement items) && items.ValueKind == JsonValueKind.Object)
                        return Resolve(items, root, 0);
            return null;
        }

        /// <summary>llama.cpp's <c>common_chat_schema::may_be_string</c>.</summary>
        internal static bool MayBeString(JsonElement schema, JsonElement? root, int depth)
            => MayBeString(schema, root, depth, new SchemaWalk());

        private static bool MayBeString(JsonElement schema, JsonElement? root, int depth, SchemaWalk walk)
        {
            if (!walk.Visit())
                return false;
            JsonElement? resolved = Resolve(schema, root, depth);
            if (resolved == null || depth > MaxDepth)
                return false;
            JsonElement s = resolved.Value;
            if (s.TryGetProperty("const", out JsonElement constant))
                return constant.ValueKind == JsonValueKind.String;
            if (s.TryGetProperty("enum", out JsonElement values) && values.ValueKind == JsonValueKind.Array)
                return values.EnumerateArray().Any(v => v.ValueKind == JsonValueKind.String);
            foreach (string union in new[] { "anyOf", "oneOf" })
                if (s.TryGetProperty(union, out JsonElement alternatives) && alternatives.ValueKind == JsonValueKind.Array)
                    return alternatives.EnumerateArray().Any(a => MayBeString(a, root, depth + 1, walk));
            if (s.TryGetProperty("allOf", out JsonElement all) && all.ValueKind == JsonValueKind.Array)
            {
                bool any = false;
                foreach (JsonElement part in all.EnumerateArray())
                {
                    if (Types(part, root, depth + 1, walk).Count == 0)
                        continue;
                    if (!MayBeString(part, root, depth + 1, walk))
                        return false;
                    any = true;
                }
                // The schema's own type applies too, and alone where no part names one.
                if (any && !s.TryGetProperty("type", out _))
                    return true;
            }
            if (s.TryGetProperty("type", out JsonElement type))
            {
                if (type.ValueKind == JsonValueKind.String)
                    return type.GetString() == "string";
                if (type.ValueKind == JsonValueKind.Array)
                    return type.EnumerateArray().Any(t => t.ValueKind == JsonValueKind.String && t.GetString() == "string");
            }
            return false;
        }

        /// <summary>vLLM's <c>extract_types_from_schema</c>, without its string default (an empty set
        /// means the schema says nothing about the type) and with <c>allOf</c> read as what all of its
        /// parts allow: vLLM adds their types up, so a part that narrows <c>string | integer</c> to
        /// <c>integer</c> would leave the value a string.</summary>
        internal static HashSet<string> Types(JsonElement schema, JsonElement? root, int depth)
            => Types(schema, root, depth, new SchemaWalk());

        private static HashSet<string> Types(JsonElement schema, JsonElement? root, int depth, SchemaWalk walk)
        {
            var types = new HashSet<string>(StringComparer.Ordinal);
            if (!walk.Visit())
                return types;
            JsonElement? resolved = Resolve(schema, root, depth);
            if (resolved == null || depth > MaxDepth)
                return types;
            JsonElement s = resolved.Value;
            if (s.TryGetProperty("type", out JsonElement type))
            {
                if (type.ValueKind == JsonValueKind.String)
                    types.Add(type.GetString()!);
                else if (type.ValueKind == JsonValueKind.Array)
                    foreach (JsonElement t in type.EnumerateArray())
                        if (t.ValueKind == JsonValueKind.String)
                            types.Add(t.GetString()!);
            }
            if (s.TryGetProperty("enum", out JsonElement values) && values.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement v in values.EnumerateArray())
                {
                    types.Add(v.ValueKind switch
                    {
                        JsonValueKind.Null => "null",
                        JsonValueKind.True or JsonValueKind.False => "boolean",
                        JsonValueKind.Number => v.TryGetInt64(out _) ? "integer" : "number",
                        JsonValueKind.String => "string",
                        JsonValueKind.Array => "array",
                        _ => "object",
                    });
                }
            }
            if (s.TryGetProperty("const", out JsonElement constant))
                types.Add(constant.ValueKind switch
                {
                    JsonValueKind.Null => "null",
                    JsonValueKind.True or JsonValueKind.False => "boolean",
                    JsonValueKind.Number => "number",
                    JsonValueKind.String => "string",
                    JsonValueKind.Array => "array",
                    _ => "object",
                });
            foreach (string union in new[] { "anyOf", "oneOf" })
                if (s.TryGetProperty(union, out JsonElement alternatives) && alternatives.ValueKind == JsonValueKind.Array)
                    foreach (JsonElement alternative in alternatives.EnumerateArray())
                        types.UnionWith(Types(alternative, root, depth + 1, walk));
            if (s.TryGetProperty("allOf", out JsonElement all) && all.ValueKind == JsonValueKind.Array)
                foreach (JsonElement part in all.EnumerateArray())
                {
                    HashSet<string> allowed = Types(part, root, depth + 1, walk);
                    if (allowed.Count == 0)
                        continue;
                    types = types.Count == 0 ? allowed : Common(types, allowed);
                    if (types.Count == 0)
                        return types;   // parts that no value fits
                }
            if (types.Count == 0)
            {
                if (s.TryGetProperty("items", out _)) types.Add("array");
                else if (s.TryGetProperty("properties", out _) || s.TryGetProperty("additionalProperties", out _)) types.Add("object");
            }
            return types;
        }

        /// <summary>The types that two sets both allow, under the names they were declared by. Every
        /// integer is a number.</summary>
        private static HashSet<string> Common(HashSet<string> first, HashSet<string> second)
        {
            var common = new HashSet<string>(StringComparer.Ordinal);
            common.UnionWith(first.Where(name => Allows(second, name)));
            common.UnionWith(second.Where(name => Allows(first, name)));
            return common;

            static bool Allows(HashSet<string> types, string name)
            {
                string type = TypeName(name);
                return types.Any(t => TypeName(t) is string other && (other == type || (other == "number" && type == "integer")));
            }
        }

        /// <summary>A declared type in JSON Schema's name. Clients also send the names in upper case
        /// (Gemini's declarations) and by their Python names.</summary>
        internal static string TypeName(string declared)
        {
            string lower = declared.Trim().ToLowerInvariant();
            return lower switch
            {
                "str" or "text" => "string",
                "int" or "long" => "integer",
                "float" or "double" or "decimal" => "number",
                "bool" => "boolean",
                "dict" or "map" => "object",
                "list" or "tuple" => "array",
                "none" or "nil" => "null",
                _ => lower,
            };
        }

        /// <summary>The values a schema lists (<c>enum</c>, <c>const</c>), its own and those of
        /// its <c>anyOf</c> / <c>oneOf</c> alternatives and <c>allOf</c> parts.</summary>
        internal static List<JsonElement> Members(JsonElement schema, JsonElement? root)
        {
            var members = new List<JsonElement>();
            Members(schema, root, 0, new SchemaWalk(), members);
            return members;
        }

        private static void Members(JsonElement schema, JsonElement? root, int depth, SchemaWalk walk, List<JsonElement> into)
        {
            foreach (JsonElement s in Parts(schema, root, depth, walk))
            {
                if (s.TryGetProperty("enum", out JsonElement values) && values.ValueKind == JsonValueKind.Array)
                    into.AddRange(values.EnumerateArray());
                if (s.TryGetProperty("const", out JsonElement constant))
                    into.Add(constant);
                foreach (string union in new[] { "anyOf", "oneOf" })
                    if (s.TryGetProperty(union, out JsonElement alternatives) && alternatives.ValueKind == JsonValueKind.Array)
                        foreach (JsonElement alternative in alternatives.EnumerateArray())
                            Members(alternative, root, depth + 1, walk, into);
            }
        }

        /// <summary>vLLM's <c>_container_schema</c>: the first array or object alternative. Of an
        /// <c>allOf</c> with such a part it is the whole, as every part describes the value
        /// (<see cref="SchemaProperty"/> and <see cref="ItemSchema"/> look through them).</summary>
        internal static JsonElement? ContainerSchema(JsonElement schema, JsonElement? root, out bool isArray)
            => ContainerSchema(schema, root, 0, new SchemaWalk(), null, out isArray);

        /// <summary>The first alternative that describes an array (<paramref name="array"/>) or
        /// an object: the schema of a value already known to be one.</summary>
        internal static JsonElement? ContainerSchema(JsonElement schema, JsonElement? root, bool array)
            => ContainerSchema(schema, root, 0, new SchemaWalk(), array, out _);

        private static JsonElement? ContainerSchema(JsonElement schema, JsonElement? root, int depth, SchemaWalk walk,
            bool? array, out bool isArray)
        {
            isArray = false;
            List<JsonElement> parts = Parts(schema, root, depth, walk);
            if (array != false && parts.Exists(IsArraySchema))
            {
                isArray = true;
                return parts[0];
            }
            if (array != true && parts.Exists(IsObjectSchema))
                return parts[0];
            foreach (JsonElement s in parts)
                foreach (string union in new[] { "anyOf", "oneOf" })
                {
                    if (!s.TryGetProperty(union, out JsonElement alternatives) || alternatives.ValueKind != JsonValueKind.Array)
                        continue;
                    foreach (JsonElement alternative in alternatives.EnumerateArray())
                    {
                        JsonElement? found = ContainerSchema(alternative, root, depth + 1, walk, array, out isArray);
                        if (found != null)
                            return found;
                    }
                }
            return null;
        }

        internal static bool IsArraySchema(JsonElement s)
            => HasType(s, "array") || (!s.TryGetProperty("type", out _) && s.TryGetProperty("items", out _));

        private static bool IsObjectSchema(JsonElement s)
            => HasType(s, "object") || (!s.TryGetProperty("type", out _)
                && (s.TryGetProperty("properties", out _) || s.TryGetProperty("additionalProperties", out _)));

        internal static bool HasType(JsonElement s, string name)
        {
            if (!s.TryGetProperty("type", out JsonElement type))
                return false;
            if (type.ValueKind == JsonValueKind.String)
                return type.GetString() == name;
            return type.ValueKind == JsonValueKind.Array
                && type.EnumerateArray().Any(t => t.ValueKind == JsonValueKind.String && t.GetString() == name);
        }
    }

    /// <summary>How a parameter's schema reads a value the model wrote as plain text.</summary>
    internal enum ToolTextTyping
    {
        /// <summary>The schema says nothing usable (no schema, no type, or text that is not a
        /// value of the declared type): the parser keeps its own reading of the text.</summary>
        Untyped,
        /// <summary>The argument is the text itself, a string. The parser applies its format's
        /// own framing rule (which line breaks belong to the markup).</summary>
        Text,
        /// <summary>The argument is the typed value returned with this answer.</summary>
        Value,
    }

    /// <summary>
    /// Types a tool call's arguments by the request's declared parameter schemas, the same way
    /// for every model family. A model writes values in its template's spelling
    /// (<c>&lt;parameter=recursive&gt;True</c>, <c>{id:12345}</c>, <c>"count": "5"</c>), and a
    /// parser that guesses the JSON type from the text alone passes <c>"True"</c> where the tool
    /// declares a boolean and <c>12345</c> where it declares a string: calls a strict client
    /// refuses. llama.cpp reads the same templates by schema (a parameter that may be a string is
    /// the raw text, anything else a JSON value) and constrains the sampler to it; vLLM's Qwen
    /// parsers convert by declared type. The rules for a value written as plain text:
    /// <list type="number">
    /// <item>A value the schema lists (<c>enum</c>, <c>const</c>) is that value.</item>
    /// <item>Where a string is allowed, the text is the string, verbatim: <c>null</c>,
    ///   <c>true</c> and <c>12</c> are text there, as the templates write a scalar and a string
    ///   the same way (llama.cpp's rule). The one exception is what the templates do write as
    ///   JSON: a well-formed array or object, where the schema also allows that container, is
    ///   the container, its members typed by the nested schemas.</item>
    /// <item>Where no string is allowed, the spellings models actually write are read as the
    ///   declared type: <c>null</c> / <c>None</c>, booleans in any case, a number (also with a
    ///   leading <c>+</c> or inside quotes), a JSON or Python list or dict.</item>
    /// <item>Text that is not a value of the declared type is left to the parser's own reading,
    ///   so it reaches the tool as the model wrote it; nothing is dropped.</item>
    /// </list>
    /// A value the model wrote with an explicit type (the JSON, Python and DSML call forms)
    /// keeps it when the schema allows that type, and is otherwise converted by the same rules: a
    /// string that spells the declared type becomes it, and a scalar or container where only a
    /// string is declared becomes its text.
    /// </summary>
    internal static class ToolArgumentTyping
    {
        // What int() and float() accept: an optional sign, a bare leading or trailing point, an exponent.
        private static readonly Regex Number = new(@"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$", RegexOptions.CultureInvariant);

        /// <summary>Type a value written as plain text (a format with no type syntax of its own).</summary>
        internal static ToolTextTyping TypeText(string text, JsonElement schema, JsonElement? root, out object? value)
            => TypeText(text, schema, root, out value, unquote: true);

        private static ToolTextTyping TypeText(string text, JsonElement schema, JsonElement? root, out object? value, bool unquote)
        {
            value = null;
            HashSet<string> types = DeclaredTypes(schema, root);
            if (types.Count == 0)
                return ToolTextTyping.Untyped;
            bool allowsString = types.Contains("string");
            bool array = types.Contains("array"), map = types.Contains("object");
            List<JsonElement> members = ToolArgumentSchema.Members(schema, root);
            // One part of an allOf may list what another rules out.
            members.RemoveAll(member => !Allows(types, member));
            // The common case, and the one with large values (file contents, commands): nothing to read.
            if (allowsString && !array && !map && members.Count == 0)
                return ToolTextTyping.Text;

            string t = text.Trim();
            if (members.Count > 0)
            {
                foreach (JsonElement member in members)
                {
                    if (member.ValueKind == JsonValueKind.String && string.Equals(member.GetString(), t, StringComparison.Ordinal))
                    {
                        value = t;
                        return ToolTextTyping.Value;
                    }
                }
                if (TryParseJson(t, out JsonElement literal) && literal.ValueKind != JsonValueKind.String)
                {
                    foreach (JsonElement member in members)
                    {
                        if (member.ValueKind != JsonValueKind.String && JsonElement.DeepEquals(member, literal))
                        {
                            value = ChatMlOutputParser.JsonElementToObject(member);
                            return ToolTextTyping.Value;
                        }
                    }
                }
            }

            if (t.Length > 0 && ((t[0] == '{' && map) || (t[0] == '[' && array)) && TryParseJson(t, out JsonElement container))
            {
                value = TypeJson(container, schema, root, 0);
                return ToolTextTyping.Value;
            }
            if (allowsString)
                return ToolTextTyping.Text;

            // No string is allowed from here on, so the text can only be a spelling of the declared type.
            if (types.Contains("null")
                && (t.Equals("null", StringComparison.OrdinalIgnoreCase) || t.Equals("none", StringComparison.OrdinalIgnoreCase)))
                return ToolTextTyping.Value;
            if (unquote && TryUnquote(t, out string inner))
                return TypeText(inner, schema, root, out value, unquote: false) == ToolTextTyping.Value
                    ? ToolTextTyping.Value : ToolTextTyping.Untyped;
            if (types.Contains("boolean")
                && (t.Equals("true", StringComparison.OrdinalIgnoreCase) || t.Equals("false", StringComparison.OrdinalIgnoreCase)))
            {
                value = t.Equals("true", StringComparison.OrdinalIgnoreCase);
                return ToolTextTyping.Value;
            }
            bool number = types.Contains("number");
            if ((number || types.Contains("integer")) && Number.IsMatch(t) && TryNumber(t.TrimStart('+'), number, out value))
                return ToolTextTyping.Value;
            if ((array || map) && t.Length > 0 && (t[0] == '[' || t[0] == '(' || t[0] == '{')
                && PythonicToolCalls.TryParseLiteral(t, out object? python)
                && ((array && python is List<object?>) || (map && python is Dictionary<string, object?>)))
            {
                value = TypeValue(python, schema, root, 0);
                return ToolTextTyping.Value;
            }
            return ToolTextTyping.Untyped;
        }

        /// <summary>
        /// Type a value the model wrote as JSON. A kind the schema allows is kept (members and
        /// items typed by their own schemas); a string that spells the declared type becomes it;
        /// a scalar or container where only a string is declared becomes its text; anything else
        /// is passed as written.
        /// </summary>
        internal static object? TypeJson(JsonElement value, JsonElement? schema, JsonElement? root, int depth)
        {
            if (schema == null || depth > ToolArgumentSchema.MaxDepth)
                return ChatMlOutputParser.JsonElementToObject(value);
            HashSet<string> types = DeclaredTypes(schema.Value, root);
            if (types.Count == 0)
                return ChatMlOutputParser.JsonElementToObject(value);
            bool allowsString = types.Contains("string");
            switch (value.ValueKind)
            {
                case JsonValueKind.Object when types.Contains("object"):
                {
                    JsonElement? container = ToolArgumentSchema.ContainerSchema(schema.Value, root, array: false);
                    var members = new Dictionary<string, object?>();
                    foreach (JsonProperty member in value.EnumerateObject())
                        members[member.Name] = TypeJson(member.Value,
                            ToolArgumentSchema.SchemaProperty(container, member.Name, root), root, depth + 1);
                    return members;
                }
                case JsonValueKind.Array when types.Contains("array"):
                {
                    JsonElement? items = ItemSchema(schema.Value, root);
                    var list = new List<object?>();
                    foreach (JsonElement element in value.EnumerateArray())
                        list.Add(TypeJson(element, items, root, depth + 1));
                    return list;
                }
                case JsonValueKind.String:
                {
                    string text = value.GetString() ?? string.Empty;
                    if (allowsString)
                        return text;
                    return TypeText(text, schema.Value, root, out object? typed) == ToolTextTyping.Value ? typed : text;
                }
                case JsonValueKind.Number:
                    if (types.Contains("number") || (types.Contains("integer") && TryNumber(value.GetRawText(), false, out _)))
                        return ChatMlOutputParser.JsonElementToObject(value);
                    break;
                case JsonValueKind.True:
                case JsonValueKind.False:
                    if (types.Contains("boolean"))
                        return value.ValueKind == JsonValueKind.True;
                    break;
                case JsonValueKind.Null:
                    return null;
            }
            // A kind the schema does not allow. Where it declares a string, this is that string's text.
            return allowsString ? value.GetRawText() : ChatMlOutputParser.JsonElementToObject(value);
        }

        /// <summary>
        /// <see cref="TypeJson"/> for a value already read into objects (a Python literal, a
        /// value the model marked as a string). A value of an allowed kind is returned as it is,
        /// containers typed in place.
        /// </summary>
        internal static object? TypeValue(object? value, JsonElement? schema, JsonElement? root, int depth)
        {
            if (schema == null || depth > ToolArgumentSchema.MaxDepth)
                return value;
            HashSet<string> types = DeclaredTypes(schema.Value, root);
            if (types.Count == 0)
                return value;
            bool allowsString = types.Contains("string");
            switch (value)
            {
                case null:
                    return null;
                case string text:
                    if (allowsString)
                        return text;
                    return TypeText(text, schema.Value, root, out object? typed) == ToolTextTyping.Value ? typed : text;
                case bool flag:
                    if (types.Contains("boolean"))
                        return value;
                    return allowsString ? (flag ? "true" : "false") : value;
                case long or int or double or float or decimal:
                {
                    string digits = ((IFormattable)value).ToString(null, CultureInfo.InvariantCulture);
                    if (types.Contains("number") || (types.Contains("integer") && TryNumber(digits, false, out _)))
                        return value;
                    return allowsString ? digits : value;
                }
                case Dictionary<string, object?> members when types.Contains("object"):
                {
                    JsonElement? container = ToolArgumentSchema.ContainerSchema(schema.Value, root, array: false);
                    foreach (string name in members.Keys.ToArray())
                        members[name] = TypeValue(members[name],
                            ToolArgumentSchema.SchemaProperty(container, name, root), root, depth + 1);
                    return members;
                }
                case List<object?> list when types.Contains("array"):
                {
                    JsonElement? items = ItemSchema(schema.Value, root);
                    for (int i = 0; i < list.Count; i++)
                        list[i] = TypeValue(list[i], items, root, depth + 1);
                    return list;
                }
                case Dictionary<string, object?> or List<object?> when allowsString:
                    try
                    {
                        return JsonSerializer.Serialize(value);
                    }
                    catch (Exception ex) when (ex is JsonException or NotSupportedException or InvalidOperationException or ArgumentException)
                    {
                        // Not writable as JSON (a non-finite number, a graph too deep): as the model wrote it.
                        return value;
                    }
                default:
                    return value;
            }
        }

        /// <summary>The schema of an array's items, from the alternative that describes an array.</summary>
        private static JsonElement? ItemSchema(JsonElement schema, JsonElement? root)
        {
            return ToolArgumentSchema.ItemSchema(ToolArgumentSchema.ContainerSchema(schema, root, array: true), root);
        }

        /// <summary>The types a schema allows, in JSON Schema's names.</summary>
        private static HashSet<string> DeclaredTypes(JsonElement schema, JsonElement? root)
            => ToolArgumentSchema.Types(schema, root, 0).Select(ToolArgumentSchema.TypeName).ToHashSet(StringComparer.Ordinal);

        private static bool Allows(HashSet<string> types, JsonElement value) => value.ValueKind switch
        {
            JsonValueKind.String => types.Contains("string"),
            JsonValueKind.True or JsonValueKind.False => types.Contains("boolean"),
            JsonValueKind.Number => types.Contains("number") || (types.Contains("integer") && value.TryGetInt64(out _)),
            JsonValueKind.Null => types.Contains("null"),
            JsonValueKind.Array => types.Contains("array"),
            _ => types.Contains("object"),
        };

        private static bool TryNumber(string text, bool allowsFraction, out object? value)
        {
            value = null;
            if (long.TryParse(text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long whole))
            {
                value = whole;
                return true;
            }
            if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double real) || !double.IsFinite(real))
                return false;
            if (allowsFraction)
            {
                value = real;
                return true;
            }
            // An integer written with a fraction or an exponent (5.0, 1e3) is still that integer.
            if (real != Math.Floor(real) || Math.Abs(real) >= 9.2e18)
                return false;
            value = (long)real;
            return true;
        }

        private static bool TryParseJson(string text, out JsonElement value)
        {
            value = default;
            if (text.Length == 0)
                return false;
            try
            {
                using JsonDocument document = JsonText.Parse(text);
                value = document.RootElement.Clone();
                return true;
            }
            catch (JsonException)
            {
                return false;
            }
        }

        /// <summary>The text of a value written inside quotes (<c>"5"</c>, <c>'5'</c>).</summary>
        private static bool TryUnquote(string text, out string inner)
        {
            inner = string.Empty;
            if (text.Length < 2 || text[0] != text[^1] || (text[0] != '"' && text[0] != '\''))
                return false;
            if (text[0] == '"' && TryParseJson(text, out JsonElement literal) && literal.ValueKind == JsonValueKind.String)
            {
                inner = literal.GetString() ?? string.Empty;
                return true;
            }
            if (PythonicToolCalls.TryParseLiteral(text, out object? python) && python is string s)
            {
                inner = s;
                return true;
            }
            return false;
        }
    }

    /// <summary>
    /// The declared tools of one request, for typing the arguments of the calls the model
    /// writes (<see cref="ToolArgumentTyping"/>). A parser resets it in <c>Init</c>; schemas are
    /// parsed when a call first names their tool, since a request declares dozens of tools and
    /// calls one or two.
    /// </summary>
    internal sealed class ToolArgumentTyper
    {
        private readonly Dictionary<string, ToolFunction> _tools = new(StringComparer.Ordinal);
        private readonly Dictionary<string, JsonElement?> _schemas = new(StringComparer.Ordinal);

        internal ToolArgumentTyper() { }

        internal ToolArgumentTyper(IEnumerable<ToolFunction>? tools) => Reset(tools);

        internal void Reset(IEnumerable<ToolFunction>? tools)
        {
            _tools.Clear();
            _schemas.Clear();
            if (tools == null)
                return;
            foreach (ToolFunction tool in tools)
                if (tool != null && !string.IsNullOrEmpty(tool.Name))
                    _tools.TryAdd(tool.Name, tool);
        }

        /// <summary>The tool's parameters schema, which every local <c>$ref</c> in it resolves
        /// against. Null for a tool the request did not declare or declared without parameters.</summary>
        internal JsonElement? Schema(string tool)
        {
            if (_schemas.TryGetValue(tool, out JsonElement? known))
                return known;
            JsonElement? schema = _tools.TryGetValue(tool, out ToolFunction? declared)
                ? ToolArgumentSchema.ParameterSchema(declared) : null;
            _schemas[tool] = schema;
            return schema;
        }

        private JsonElement? Parameter(string tool, string parameter, out JsonElement? root)
        {
            root = Schema(tool);
            return ToolArgumentSchema.SchemaProperty(root, parameter, root);
        }

        /// <summary>A value written as plain text.</summary>
        internal ToolTextTyping TypeText(string tool, string parameter, string text, out object? value)
        {
            value = null;
            JsonElement? schema = Parameter(tool, parameter, out JsonElement? root);
            return schema == null ? ToolTextTyping.Untyped : ToolArgumentTyping.TypeText(text, schema.Value, root, out value);
        }

        /// <summary>A value written as JSON.</summary>
        internal object? TypeJson(string tool, string parameter, JsonElement value)
            => ToolArgumentTyping.TypeJson(value, Parameter(tool, parameter, out JsonElement? root), root, 0);

        /// <summary>A value the model marked as a string: kept where a string is allowed, and
        /// read as the declared type where it spells one.</summary>
        internal object? TypeString(string tool, string parameter, string text)
            => ToolArgumentTyping.TypeValue(text, Parameter(tool, parameter, out JsonElement? root), root, 0);

        /// <summary>Arguments already read into objects (a Python call), typed in place.</summary>
        internal void TypeArguments(string tool, Dictionary<string, object?> arguments)
        {
            JsonElement? root = Schema(tool);
            if (root == null || arguments.Count == 0)
                return;
            foreach (string name in arguments.Keys.ToArray())
            {
                JsonElement? schema = ToolArgumentSchema.SchemaProperty(root, name, root);
                if (schema != null)
                    arguments[name] = ToolArgumentTyping.TypeValue(arguments[name], schema, root, 0);
            }
        }
    }
}
