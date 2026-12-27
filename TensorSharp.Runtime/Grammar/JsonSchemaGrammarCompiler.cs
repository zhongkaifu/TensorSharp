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
using System.Globalization;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json;

namespace TensorSharp.Runtime.Grammar
{
    /// <summary>
    /// Compiles a JSON Schema into GBNF, following the same strategy as
    /// llama.cpp's <c>json-schema-to-grammar</c> so the two engines constrain
    /// identically.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The governing rule is <b>never reject a valid document</b>. A grammar
    /// that is too tight makes generation impossible — the sampler runs out of
    /// legal tokens mid-string and the request fails — whereas one that is too
    /// loose merely lets through something a post-hoc validator can still catch.
    /// So every keyword this compiler does not model is <i>relaxed</i> to the
    /// unconstrained form of its type rather than approximated. What is enforced:
    /// </para>
    /// <list type="bullet">
    /// <item><c>type</c> (single or union), <c>enum</c>, <c>const</c></item>
    /// <item><c>properties</c>, <c>required</c>, <c>additionalProperties</c></item>
    /// <item><c>items</c>, <c>prefixItems</c>, <c>minItems</c>, <c>maxItems</c></item>
    /// <item><c>anyOf</c>, <c>oneOf</c>, and the <c>allOf</c> of an object, whose members may be made of others</item>
    /// <item><c>$ref</c> into <c>$defs</c>/<c>definitions</c> (including recursive schemas)</item>
    /// <item><c>minLength</c>/<c>maxLength</c>, <c>pattern</c> (regex subset), and the
    ///       <c>date</c>/<c>time</c>/<c>date-time</c>/<c>uuid</c> formats</item>
    /// <item><c>minimum</c>/<c>maximum</c> on integers, and sign-only bounds on numbers</item>
    /// </list>
    /// <para>
    /// Not modelled (deliberately relaxed): <c>patternProperties</c>,
    /// <c>uniqueItems</c>, <c>multipleOf</c>, <c>not</c>, <c>if</c>/<c>then</c>/<c>else</c>,
    /// <c>dependentSchemas</c>, and exclusive numeric bounds on non-integers.
    /// </para>
    /// </remarks>
    public static class JsonSchemaGrammarCompiler
    {
        /// <summary>Grammar for a single well-formed JSON object of any shape.
        /// A string character excludes the raw control characters (U+0000-U+001F,
        /// U+007F) that RFC 8259 requires to be escaped - the same class llama.cpp's
        /// json.gbnf uses. Without it a model could put a literal newline inside a
        /// string and the "constrained" output would not parse. The escape of half a
        /// surrogate pair goes on to the other half: no text can hold one alone.
        /// A number ends somewhere, for a model that does not find its end, but not
        /// before a 128-bit integer does or the digits of a decimal.</summary>
        public const string JsonObjectGrammar = @"
root   ::= object
value  ::= object | array | string | number | boolean | null
object ::= ""{"" ws ( string "":"" ws value ("","" ws string "":"" ws value)* )? ""}"" ws
array  ::= ""["" ws ( value ("","" ws value)* )? ""]"" ws
string ::= ""\"""" char* ""\"""" ws
char   ::= [^""\\\x7F\x00-\x1F] | ""\\"" ([""\\bfnrt/] | ""u"" unit)
unit   ::= [0-9a-cA-CefEF] [0-9a-fA-F]{3} | [dD] ([0-7] [0-9a-fA-F]{2} | [89abAB] [0-9a-fA-F]{2} ""\\u"" [dD] [c-fC-F] [0-9a-fA-F]{2})
number ::= ""-""? ([0-9] | [1-9] [0-9]{0,38}) (""."" [0-9]{1,28})? ([eE] [-+]? [0-9]{1,3})? ws
boolean::= (""true"" | ""false"") ws
null   ::= ""null"" ws
ws     ::= [ \t\n]{0,20}
";

        /// <summary>Grammar for any JSON value (object, array or scalar).</summary>
        public const string JsonValueGrammar = @"
root   ::= value
value  ::= object | array | string | number | boolean | null
object ::= ""{"" ws ( string "":"" ws value ("","" ws string "":"" ws value)* )? ""}"" ws
array  ::= ""["" ws ( value ("","" ws value)* )? ""]"" ws
string ::= ""\"""" char* ""\"""" ws
char   ::= [^""\\\x7F\x00-\x1F] | ""\\"" ([""\\bfnrt/] | ""u"" unit)
unit   ::= [0-9a-cA-CefEF] [0-9a-fA-F]{3} | [dD] ([0-7] [0-9a-fA-F]{2} | [89abAB] [0-9a-fA-F]{2} ""\\u"" [dD] [c-fC-F] [0-9a-fA-F]{2})
number ::= ""-""? ([0-9] | [1-9] [0-9]{0,38}) (""."" [0-9]{1,28})? ([eE] [-+]? [0-9]{1,3})? ws
boolean::= (""true"" | ""false"") ws
null   ::= ""null"" ws
ws     ::= [ \t\n]{0,20}
";

        /// <summary>
        /// Compile <paramref name="schemaJson"/> to GBNF. A null or empty schema,
        /// or one with no constraints, yields the any-JSON-value grammar.
        /// </summary>
        public static string Compile(string? schemaJson)
        {
            if (string.IsNullOrWhiteSpace(schemaJson))
                return JsonValueGrammar;

            JsonDocument doc;
            try
            {
                doc = JsonDocument.Parse(schemaJson);
            }
            catch (JsonException ex)
            {
                throw new GrammarParseException($"response_format schema is not valid JSON: {ex.Message}");
            }

            using (doc)
            {
                try
                {
                    var ctx = new CompileContext(doc.RootElement);
                    return ctx.Emit(ctx.VisitDocument());
                }
                catch (InsufficientExecutionStackException)
                {
                    throw new GrammarParseException("response_format schema refers or nests too deep for a grammar");
                }
            }
        }

        // Patterns already reported as unenforceable. A schema is recompiled per
        // request, so without the latch the same pattern would warn every time.
        // No logger reaches this static compiler; Console.Error is the channel.
        private static readonly HashSet<string> UnenforceablePatternsReported = new(StringComparer.Ordinal);

        private static void WarnPatternNotEnforced(string pattern, string? reason)
        {
            lock (UnenforceablePatternsReported)
            {
                if (!UnenforceablePatternsReported.Add(pattern)) return;
            }
            Console.Error.WriteLine(
                $"[JsonSchemaGrammarCompiler] Schema pattern '{pattern}' uses constructs constrained decoding " +
                $"cannot enforce ({reason ?? "unsupported construct"}); this string is generated without the " +
                "pattern constraint (validate it after generation) — the rest of the schema is still enforced. " +
                "Reported once per pattern.");
        }

        private sealed class CompileContext
        {
            private readonly JsonElement _documentRoot;
            private readonly Dictionary<string, string> _rules = new(StringComparer.Ordinal);
            private readonly Dictionary<string, string> _visited = new(StringComparer.Ordinal);
            private readonly HashSet<string> _emitted = new(StringComparer.Ordinal);
            private readonly Dictionary<string, string?> _patternRules = new(StringComparer.Ordinal);
            private int _counter;

            /// <summary>The most copies that one count, and all of a schema's together with its patterns, are written out to.
            /// Small counts have some of their own: five long texts leave the list of three behind them its length.</summary>
            private const int MostCopiesOfOne = 100_000, MostCopies = 500_000, SmallCount = 1_000, MostCopiesOfSmallOnes = 400_000;
            private const int MostPatternAlternatives = 150_000;
            private readonly RegexToGbnf.Effort _patternEffort = new();
            private int _copies;

            /// <summary>The most characters that a schema's rules, and the parts of an <c>allOf</c> on the way to them, may come to.
            /// A schema of 4,900 properties comes to 600,000; definitions that refer to one another several times in every member
            /// would never end.</summary>
            private const int MostText = 16_000_000;
            private int _text;

            private void Spend(int characters)
            {
                if (characters > MostText - _text)
                    throw new GrammarParseException("response_format schema is too large for a grammar");
                _text += characters;
            }

            private int CopiesLeft =>
                Math.Max(MostCopies - _copies, Math.Clamp(MostCopies + MostCopiesOfSmallOnes - _copies, 0, SmallCount));

            public CompileContext(JsonElement documentRoot) => _documentRoot = documentRoot;

            /// <summary>The rule of the document: of what its schema refers to, where it is a reference. Whatever that allows, a reply that is
            /// no object is refused, so an object is all that is offered.</summary>
            public string VisitDocument() =>
                Visit(TryDescribed(_documentRoot, out JsonElement schema) ? schema : _documentRoot, "root", ["object"]);

            public string Emit(string rootRule)
            {
                var sb = new StringBuilder();
                // Emit `root ::= <rule>` as an alias rather than inlining the
                // rule's body under the name "root". Inlining drops the original
                // name, and a recursive schema ($defs/node whose child is a node)
                // still references it -- leaving a dangling non-terminal that
                // parses fine but can never be entered.
                if (rootRule != "root")
                    sb.Append("root ::= ").AppendLine(rootRule);
                foreach (var kv in _rules)
                    sb.Append(kv.Key).Append(" ::= ").AppendLine(kv.Value);
                return sb.ToString();
            }

            private string AddRule(string name, string body)
            {
                Spend(name.Length + body.Length);
                string unique = name;
                while (_rules.ContainsKey(unique) && _rules[unique] != body)
                    unique = $"{name}-{_counter++}";
                _rules[unique] = body;
                return unique;
            }

            /// <summary>The part of a rule's name that comes from the schema: a name holds those of all that it lies in, so of a
            /// long one the beginning.</summary>
            private static string Sanitize(string name)
            {
                var sb = new StringBuilder();
                foreach (char c in name.AsSpan(0, Math.Min(name.Length, 64)))
                    sb.Append(char.IsLetterOrDigit(c) || c == '-' ? c : '-');
                string s = sb.ToString().Trim('-');
                if (s.Length == 0) s = "x";
                if (char.IsDigit(s[0])) s = "r" + s;
                return s.ToLowerInvariant();
            }

            /// <summary>Add the shared JSON primitives on first use.</summary>
            private string Primitive(string name)
            {
                if (_emitted.Add(name))
                {
                    switch (name)
                    {
                        case "ws":
                            _rules["ws"] = "[ \\t\\n]{0,20}";
                            break;
                        case "string":
                            Primitive("ws");
                            Primitive("char");
                            _rules["string"] = "\"\\\"\" char* \"\\\"\" ws";
                            break;
                        case "char":
                            _rules["char"] = "[^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\bfnrt/] | \"u\" unit)";
                            _rules["unit"] = "[0-9a-cA-CefEF] [0-9a-fA-F]{3} | [dD] ([0-7] [0-9a-fA-F]{2} | " +
                                "[89abAB] [0-9a-fA-F]{2} \"\\\\u\" [dD] [c-fC-F] [0-9a-fA-F]{2})";
                            break;
                        case "digits":
                            _rules["digits"] = "[0-9] | [1-9] [0-9]{0,38}";
                            break;
                        case "fraction":
                            _rules["fraction"] = "(\".\" [0-9]{1,28})? ([eE] [-+]? [0-9]{1,3})?";
                            break;
                        case "integer" or "integer-from-0":
                            _rules[name] = $"{(name == "integer" ? "\"-\"? " : "")}{Primitive("digits")} {Primitive("ws")}";
                            break;
                        case "number" or "number-from-0":
                            _rules[name] = $"{(name == "number" ? "\"-\"? " : "")}{Primitive("digits")} {Primitive("fraction")} {Primitive("ws")}";
                            break;
                        case "date":
                            Text("[0-9]{4} \"-\" [0-9]{2} \"-\" [0-9]{2}");
                            break;
                        case "time":
                            // RFC 3339 asks for the offset, but a time of day seldom has one, and not every validator takes it.
                            Text("[0-9]{2} \":\" [0-9]{2} \":\" [0-9]{2} (\".\" [0-9]{1,9})? " +
                                 "(\"Z\" | [+\\-] [0-9]{2} \":\" [0-9]{2})?");
                            break;
                        case "date-time":
                            Text("[0-9]{4} \"-\" [0-9]{2} \"-\" [0-9]{2} \"T\" " +
                                 "[0-9]{2} \":\" [0-9]{2} \":\" [0-9]{2} (\".\" [0-9]{1,9})? " +
                                 "(\"Z\" | [+\\-] [0-9]{2} \":\" [0-9]{2})");
                            break;
                        case "uuid":
                            Text("[0-9a-fA-F]{8} \"-\" [0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{4} \"-\" " +
                                 "[0-9a-fA-F]{4} \"-\" [0-9a-fA-F]{12}");
                            break;
                        case "boolean":
                            Primitive("ws");
                            _rules["boolean"] = "(\"true\" | \"false\") ws";
                            break;
                        case "null":
                            Primitive("ws");
                            _rules["null"] = "\"null\" ws";
                            break;
                        case "value":
                            Primitive("object-any");
                            Primitive("array-any");
                            Primitive("string");
                            Primitive("number");
                            Primitive("boolean");
                            Primitive("null");
                            _rules["value"] = "object-any | array-any | string | number | boolean | null";
                            break;
                        case "object-any":
                            Primitive("ws");
                            Primitive("string");
                            Primitive("value");
                            _rules["object-any"] =
                                "\"{\" ws ( string \":\" ws value (\",\" ws string \":\" ws value)* )? \"}\" ws";
                            break;
                        case "array-any":
                            Primitive("ws");
                            Primitive("value");
                            _rules["array-any"] = "\"[\" ws ( value (\",\" ws value)* )? \"]\" ws";
                            break;
                    }
                }
                return name;

                void Text(string content) => _rules[name] = $"\"\\\"\" {content} \"\\\"\" {Primitive("ws")}";
            }

            /// <summary>Compile <paramref name="schema"/>, returning the rule name that matches it.</summary>
            /// <param name="around">The types that the schema around it names: a part of that one often names none.</param>
            public string Visit(JsonElement schema, string name, string[]? around = null)
            {
                RuntimeHelpers.EnsureSufficientExecutionStack();   // (thousands of definitions, each a reference to the next)
                if (schema.ValueKind == JsonValueKind.True || schema.ValueKind == JsonValueKind.Undefined)
                    return Primitive("value");
                if (schema.ValueKind == JsonValueKind.False)
                {
                    // Matches nothing. Represent as an unsatisfiable rule so the
                    // caller fails fast rather than silently accepting anything.
                    return AddRule(Sanitize(name), "\"\\u0000\"");
                }
                if (schema.ValueKind != JsonValueKind.Object)
                    return Primitive("value");

                if (schema.TryGetProperty("$ref", out JsonElement refEl) && refEl.ValueKind == JsonValueKind.String)
                    return VisitRef(refEl.GetString()!);

                string[]? types = TypesOf(schema, around);
                if (TryVisitListed([schema], name, types, out string rule) || TryVisitCombinator(schema, name, types, out rule))
                    return rule;

                // No type keyword: infer from the shape-bearing keywords, else
                // accept any value.
                types ??= Has("properties", "required", "additionalProperties") ? ["object"] : Has("items", "prefixItems") ? ["array"] : null;
                if (types == null)
                    return Primitive("value");
                if (types is [string type])
                    return VisitTyped(schema, type, name);
                return AddRule(Sanitize(name), string.Join(" | ", types.Select(type => VisitTyped(schema, type, $"{name}-{type}"))));

                bool Has(params string[] keywords) => keywords.Any(keyword => schema.TryGetProperty(keyword, out _));
            }

            /// <summary>
            /// The rule of a schema that is made of others: of its alternatives (<c>anyOf</c>, <c>oneOf</c>), or of what those and its parts
            /// (<c>allOf</c>) say of a value together. An object that is closed around properties of its own (every checked schema's is) is
            /// compiled from them: the others only narrow what they describe, which <see cref="StructuredOutputValidator"/> does not
            /// check either. Of an <c>anyOf</c> beside them that check takes the variants, and where these have properties so does this.
            /// </summary>
            private bool TryVisitCombinator(JsonElement schema, string name, string[]? types, out string rule)
            {
                rule = string.Empty;
                bool closed = IsClosed(schema);
                List<JsonElement> parts = closed ? new() : Members(schema, "allOf"), variants = Members(schema, "anyOf");
                if (closed && !variants.Exists(variant => TryDescribed(variant, out variant) && HasProperties(variant)))
                    return false;
                if (variants.Count == 0)
                    variants = Members(schema, "oneOf");
                // (A variant of another type than the schema is none: null of a document, which is an object.)
                List<JsonElement> possible = variants.FindAll(variant => MayBe(variant, types));
                if (possible.Count > 0)
                    variants = possible;

                if (parts.Count > 0)
                {
                    // (Several patterns of one string, which VisitString takes together.)
                    if (types?.Contains("string") == true && parts.TrueForAll(part => IsOnlyPattern(part, types)))
                        return false;
                    // A part by itself keeps the rule of what it refers to, which may be the schema that this one lies in.
                    if (parts.Count == 1 && variants.Count == 0 && !HasProperties(schema) && Members(schema, "required").Count == 0 &&
                        !IsBounded(schema, types))
                    {
                        rule = Visit(parts[0], name, types);
                        return true;
                    }
                    if (TryVisitListed(parts, name, types, out rule))
                        return true;
                }
                if (!closed && (parts.Count > 0 || (variants.Count > 0 && HasProperties(schema))) &&
                    TryVisitObject(new() { schema }, name, out rule))
                    return true;
                if (variants.Count > 0)
                {
                    // oneOf is compiled as anyOf: enforcing "exactly one"
                    // needs negation, which a CFG cannot express. Being
                    // permissive here is the safe direction.
                    rule = AddRule(Sanitize(name), string.Join(" | ", variants.Select((variant, i) => Visit(variant, $"{name}-{i}", types))));
                    return true;
                }
                // What is no object is compiled from one of its descriptions, any of which allows all that they allow together.
                if (parts.Count == 0 || IsBounded(schema, types))
                    return false;
                rule = VisitNarrowest(parts, name, types);
                return true;
            }

            /// <summary>
            /// The rule of a value that at least one of <paramref name="schemas"/> lists (<c>enum</c>, <c>const</c>): of the values that are in
            /// every list and of the types of every schema, as OpenAPI's nullable strings list null beside the type "string", and as what
            /// extends a definition lists one of its values. Where that leaves none, of all of the first list.
            /// </summary>
            private bool TryVisitListed(List<JsonElement> schemas, string name, string[]? around, out string rule)
            {
                List<JsonElement>? first = null, valid = null;
                var types = new List<string[]?>();
                foreach (JsonElement one in schemas)
                {
                    if (!TryDescribed(one, out JsonElement schema) || schema.ValueKind != JsonValueKind.Object) continue;
                    types.Add(TypesOf(schema, around));
                    foreach (List<JsonElement> list in new[] { schema.TryGetProperty("const", out JsonElement value) ? new() { value } : new(), Members(schema, "enum") })
                    {
                        if (list.Count == 0) continue;
                        HashSet<string>? texts = first == null ? null : list.Select(TextOf).ToHashSet(StringComparer.Ordinal);
                        valid = texts == null ? list : valid!.FindAll(known => known.ValueKind is JsonValueKind.Object or JsonValueKind.Array || texts.Contains(TextOf(known)));
                        first ??= list;
                    }
                }
                rule = string.Empty;
                if (first == null) return false;
                valid = valid!.FindAll(known => types.TrueForAll(allowed => IsOf(known, allowed)));
                rule = AddRule(Sanitize(name), $"({string.Join(" | ", (valid.Count > 0 ? valid : first).Select(LiteralOf))}) {Primitive("ws")}");
                return true;

                // (1 and 1.0 are one value.)
                static string TextOf(JsonElement value) =>
                    value.ValueKind == JsonValueKind.Number ? value.GetDouble().ToString("R", CultureInfo.InvariantCulture) : JsonText.Of(value);
            }

            /// <summary>Of several schemas of one value the rule of that which says the most, with the types that all of them allow.</summary>
            private string VisitNarrowest(List<JsonElement> schemas, string name, string[]? around)
            {
                foreach (JsonElement one in schemas)
                    if (TryDescribed(one, out JsonElement schema) && schema.ValueKind == JsonValueKind.Object)
                        around = TypesOf(schema, around);
                return Visit(schemas.OrderByDescending(Says).First(), name, around);

                int Says(JsonElement schema) => !TryDescribed(schema, out schema) || schema.ValueKind != JsonValueKind.Object ? 0
                    : schema.EnumerateObject().Max(keyword => (int?)(IsAnnotation(keyword.Name) ? 0 : keyword.Name == "type" ? 1 : 2)) ?? 0;
            }

            /// <summary>The members of a keyword that is a list.</summary>
            private static List<JsonElement> Members(JsonElement schema, string keyword) =>
                schema.TryGetProperty(keyword, out JsonElement list) && list.ValueKind == JsonValueKind.Array ? list.EnumerateArray().ToList() : new();

            private static bool HasProperties(JsonElement schema) => schema.ValueKind == JsonValueKind.Object &&
                schema.TryGetProperty("properties", out JsonElement own) && own.ValueKind == JsonValueKind.Object && own.EnumerateObject().Any();

            /// <summary>Whether an object has the properties that this schema names, and no others.</summary>
            private static bool IsClosed(JsonElement schema) => HasProperties(schema) &&
                schema.TryGetProperty("additionalProperties", out JsonElement others) && others.ValueKind == JsonValueKind.False;

            /// <summary>Whether a schema of a known type says more of its values than that.</summary>
            private static bool IsBounded(JsonElement schema, string[]? types) => types != null && schema.EnumerateObject().Any(keyword =>
                keyword.Name is "pattern" or "format" or "minLength" or "maxLength" or "items" or "prefixItems" or "minItems" or "maxItems"
                    or "minimum" or "maximum" or "exclusiveMinimum" or "exclusiveMaximum");

            private static bool IsAnnotation(string keyword) =>
                keyword is "title" or "description" or "default" or "examples" or "deprecated" or "readOnly" or "writeOnly" or "$comment";

            /// <summary>What several schemas say of one object: its properties, in the order in which they come up, and which of them it has to have.</summary>
            private sealed class ObjectParts
            {
                public OrderedDictionary<string, PropertyParts> Properties { get; init; } = new(StringComparer.Ordinal);
                public HashSet<string> Required { get; init; } = new(StringComparer.Ordinal);
                public ObjectParts Copy() => new() { Properties = new(Properties, StringComparer.Ordinal), Required = new(Required, StringComparer.Ordinal) };
            }

            /// <summary>The different schemas of one property by their text, and its rule once there is one: alternatives share what they have in common.</summary>
            private sealed class PropertyParts(OrderedDictionary<string, JsonElement> schemas)
            {
                public readonly OrderedDictionary<string, JsonElement> Schemas = schemas;
                public string? Rule;
            }

            /// <summary>The most alternatives that the unions within an <c>allOf</c> are multiplied out to.</summary>
            private const int MostAlternatives = 64;

            /// <summary>
            /// The rule of an object that every one of <paramref name="schemas"/> describes; false where they describe none. Where what they
            /// say cannot be written out it is any object: one with the properties of some would leave out those of the others.
            /// </summary>
            private bool TryVisitObject(List<JsonElement> schemas, string name, out string rule)
            {
                var objects = new List<ObjectParts> { new() };
                if (schemas.TrueForAll(schema => TryAddTo(ref objects, schema, 0)) && objects.Exists(parts => parts.Properties.Count > 0))
                {
                    rule = AddRule(Sanitize(name), string.Join(" | ", objects.Select(parts => parts.Properties.Count == 0 ? Primitive("object-any") :
                        BuildObjectRule(parts.Properties.Select(property => (property.Key,
                            property.Value.Rule ??= VisitAll(property.Value.Schemas, $"{Sanitize(name)}-{Sanitize(property.Key)}"),
                            parts.Required.Contains(property.Key))).ToList(), name))));
                    return true;
                }
                rule = "object-any";
                return schemas.Exists(schema => IsObject(schema, 0)) && Primitive(rule) == rule;
            }

            /// <summary>The rule of a value that all of <paramref name="schemas"/> describe, with their texts.</summary>
            private string VisitAll(OrderedDictionary<string, JsonElement> schemas, string name)
            {
                RuntimeHelpers.EnsureSufficientExecutionStack();
                List<JsonElement> all = schemas.Values.ToList();
                return all.Count == 1 ? Visit(all[0], name) : VisitOnce(string.Join('\n', schemas.Keys), "all-" + Sanitize(name), inner =>
                    TryVisitListed(all, inner, null, out string rule) || TryVisitObject(all, inner, out rule) ? rule : VisitNarrowest(all, inner, null));
            }

            /// <summary>Whether a value of this schema can only be an object.</summary>
            private bool IsObject(JsonElement schema, int depth)
            {
                Spend(32);
                return depth <= 32 && TryDescribed(schema, out schema) && schema.ValueKind == JsonValueKind.Object &&
                    (TypesOf(schema, null) is ["object"] || HasProperties(schema) || Members(schema, "allOf").Exists(part => IsObject(part, depth + 1)) ||
                     Members(schema, "anyOf").Concat(Members(schema, "oneOf")).ToList() is { Count: > 0 } variants &&
                        variants.TrueForAll(variant => IsObject(variant, depth + 1)));
            }

            /// <summary>
            /// Adds to every one of <paramref name="objects"/> what <paramref name="schema"/> says: its own properties, those of its <c>allOf</c>
            /// (a definition that is built on another, and that one on a third), and for each member of a union an object of its own. False
            /// where that is not all it says: of something that is no object, or without an end.
            /// </summary>
            private bool TryAddTo(ref List<ObjectParts> objects, JsonElement schema, int depth)
            {
                Spend(32);
                if (depth > 32 || !TryDescribed(schema, out schema)) return false;
                if (schema.ValueKind != JsonValueKind.Object) return schema.ValueKind == JsonValueKind.True;
                if (TypesOf(schema, null)?.Contains("object") == false) return false;
                bool closed = IsClosed(schema);
                foreach (JsonProperty keyword in schema.EnumerateObject())
                    switch (keyword.Name)
                    {
                        case "enum" or "const" or "pattern" or "items" or "prefixItems":
                            return false;
                        case "properties" when keyword.Value.ValueKind == JsonValueKind.Object:
                            foreach (JsonProperty property in keyword.Value.EnumerateObject())
                            {
                                string text = property.Value.GetRawText();
                                Spend(text.Length + 32 * objects.Count);
                                foreach (ObjectParts parts in objects)
                                {
                                    var known = parts.Properties.GetValueOrDefault(property.Name)?.Schemas;
                                    if (known?.ContainsKey(text) == true) continue;
                                    parts.Properties[property.Name] = new(new(known ?? new()) { [text] = property.Value });
                                }
                            }
                            break;
                        case "required":
                            foreach (JsonElement required in Members(schema, "required").Where(required => required.ValueKind == JsonValueKind.String))
                                objects.ForEach(parts => parts.Required.Add(required.GetString()!));
                            break;
                        case "allOf" when !closed:
                            foreach (JsonElement part in Members(schema, "allOf"))
                                if (!TryAddTo(ref objects, part, depth + 1)) return false;
                            break;
                        case "anyOf" or "oneOf" when !closed && Members(schema, keyword.Name) is { Count: > 0 } variants:
                            var alternatives = new List<ObjectParts>();
                            foreach (JsonElement variant in variants)
                            {
                                Spend(32 * objects.Sum(parts => parts.Properties.Count));
                                List<ObjectParts> these = objects.ConvertAll(parts => parts.Copy());
                                if (!TryAddTo(ref these, variant, depth + 1) || alternatives.Count + these.Count > MostAlternatives) return false;
                                alternatives.AddRange(these);
                            }
                            objects = alternatives;
                            break;
                    }
                return true;
            }

            /// <summary>What a schema that is a reference refers to, however many times over; false where that is nothing.</summary>
            private bool TryDescribed(JsonElement schema, out JsonElement described)
            {
                described = schema;
                for (int hops = 0; described.ValueKind == JsonValueKind.Object && described.TryGetProperty("$ref", out JsonElement reference)
                    && reference.ValueKind == JsonValueKind.String; hops++)
                    if (hops == 32 || !TryResolveRef(reference.GetString()!, out described)) return false;
                return true;
            }

            private string VisitRef(string reference)
            {
                if (!TryResolveRef(reference, out JsonElement target))
                    return Primitive("value");
                // (Under a name of its own: a definition may be called "String" or "Value", as rules here are.)
                return VisitOnce(reference, "def-" + Sanitize(reference.Substring(reference.LastIndexOf('/') + 1)), name => Visit(target, name));
            }

            /// <summary>The rule of a schema that may lie in itself, by what stands for that schema: a reference, or its text.</summary>
            private string VisitOnce(string key, string name, Func<string, string> visit)
            {
                if (_visited.TryGetValue(key, out string? known))
                    return known;

                // Reserve the rule name BEFORE recursing so a self-referential
                // schema ($defs/node with a child of the same type) terminates:
                // the nested $ref hits _visited and emits this name instead of
                // descending forever.
                Spend(key.Length);
                while (_rules.ContainsKey(name))
                    name = $"{name}-{_counter++}";
                _visited[key] = name;
                _rules[name] = Primitive("value");     // placeholder, replaced below

                // The definition compiles to its own rule and this one aliases
                // it, so the name stays a stable target for recursive references.
                string body = visit(name + "-def");
                _rules[name] = body == name ? Primitive("value") : body;
                return name;
            }

            private bool TryResolveRef(string reference, out JsonElement target)
            {
                target = default;
                if (!reference.StartsWith("#", StringComparison.Ordinal)) return false;
                JsonElement cur = _documentRoot;
                foreach (string rawPart in reference.TrimStart('#').Split('/', StringSplitOptions.RemoveEmptyEntries))
                {
                    string part = rawPart.Replace("~1", "/").Replace("~0", "~");
                    if (cur.ValueKind != JsonValueKind.Object || !cur.TryGetProperty(part, out cur))
                        return false;
                }
                target = cur;
                return true;
            }

            private static bool IsOf(JsonElement value, string[]? types)
            {
                return types == null || types.Any(type => type switch
                {
                    "string" => value.ValueKind == JsonValueKind.String,
                    "number" => value.ValueKind == JsonValueKind.Number,
                    "integer" => value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out double number) && number == Math.Floor(number),
                    "boolean" => value.ValueKind is JsonValueKind.True or JsonValueKind.False,
                    "null" => value.ValueKind == JsonValueKind.Null,
                    "object" => value.ValueKind == JsonValueKind.Object,
                    "array" => value.ValueKind == JsonValueKind.Array,
                    _ => true,
                });
            }

            /// <summary>The types of a schema's values: those that it names, of them the ones that the schema around it allows too, or
            /// where it names none those of that one. Null for any.</summary>
            private static string[]? TypesOf(JsonElement schema, string[]? around)
            {
                string[] own = OwnTypesOf(schema), both = InBoth(own, around);
                return own.Length == 0 ? around : both.Length == 0 ? own : both;
            }

            private static string[] OwnTypesOf(JsonElement schema) =>
                !schema.TryGetProperty("type", out JsonElement type) ? []
                    : type.ValueKind == JsonValueKind.String ? [type.GetString()!]
                    : type.ValueKind != JsonValueKind.Array ? []
                    : type.EnumerateArray().Where(one => one.ValueKind == JsonValueKind.String).Select(one => one.GetString()!).Distinct().ToArray();

            /// <summary>Those of <paramref name="own"/> that <paramref name="around"/> allows. (An integer is a number, too.)</summary>
            private static string[] InBoth(string[] own, string[]? around) =>
                around == null ? own : own.Select(one => around.Contains(one) ? one
                    : (one == "integer" && around.Contains("number")) || (one == "number" && around.Contains("integer")) ? "integer" : null).OfType<string>().ToArray();

            /// <summary>Whether a schema names no type, or one of <paramref name="types"/>.</summary>
            private bool MayBe(JsonElement schema, string[]? types) =>
                !TryDescribed(schema, out schema) || schema.ValueKind != JsonValueKind.Object || OwnTypesOf(schema) is not { Length: > 0 } own || InBoth(own, types).Length > 0;

            private string VisitTyped(JsonElement schema, string type, string name)
            {
                switch (type)
                {
                    case "object": return VisitObject(schema, name);
                    case "array": return VisitArray(schema, name);
                    case "string": return VisitString(schema, name);
                    case "integer": return VisitNumeric(schema, name, integer: true);
                    case "number": return VisitNumeric(schema, name, integer: false);
                    case "boolean": return Primitive("boolean");
                    case "null": return Primitive("null");
                    default: return Primitive("value");
                }
            }

            private string VisitObject(JsonElement schema, string name)
            {
                var props = new List<(string Name, string Rule, bool Required)>();
                var required = new HashSet<string>(StringComparer.Ordinal);
                if (schema.TryGetProperty("required", out JsonElement req) &&
                    req.ValueKind == JsonValueKind.Array)
                {
                    foreach (JsonElement e in req.EnumerateArray())
                        if (e.ValueKind == JsonValueKind.String) required.Add(e.GetString()!);
                }
                if (schema.TryGetProperty("properties", out JsonElement propsEl) &&
                    propsEl.ValueKind == JsonValueKind.Object)
                {
                    foreach (JsonProperty p in propsEl.EnumerateObject())
                        props.Add((p.Name, Visit(p.Value, $"{Sanitize(name)}-{Sanitize(p.Name)}"), required.Contains(p.Name)));
                }
                if (props.Count > 0) return BuildObjectRule(props, name);

                return schema.TryGetProperty("additionalProperties", out JsonElement ap) && ap.ValueKind == JsonValueKind.False
                    ? AddRule(Sanitize(name), "\"{\" ws \"}\" ws") : Primitive("object-any");
            }

            /// <summary>
            /// Emit an object rule: the required properties and then any of the
            /// optional ones, each in the order of the schema. Fixing the order is
            /// what makes the grammar a clean CFG — permuting n keys would need n!
            /// alternates. Additional ones are not generated.
            /// </summary>
            private string BuildObjectRule(List<(string Name, string Rule, bool Required)> props, string name)
            {
                Primitive("ws");
                // The key terminal must include its JSON quotes, so serialize the
                // name to JSON first and *then* quote it as a GBNF literal.
                static string KeyValue((string Name, string Rule, bool Required) property) =>
                    $"{GbnfPropertyName(property.Name)} ws \":\" ws {property.Rule}";

                // more_k ::= ("," ws kv_k)? more_k+1: a comma never comes without the pair behind it, and before the first pair
                // of all, whichever optional one that is, there is none.
                string more = "";
                var first = new List<string>();
                foreach (string pair in props.Where(p => !p.Required).Select(KeyValue).Reverse())
                {
                    first.Add($"{pair} {more}");
                    more = AddRule(Sanitize(name) + "-more", $"(\",\" ws {pair})? {more}");
                }
                string pairs = props.Exists(p => p.Required) ? $"{string.Join(" \",\" ws ", props.Where(p => p.Required).Select(KeyValue))} {more}"
                    : $"({string.Join(" | ", first)})?";
                return AddRule(Sanitize(name), $"\"{{\" ws {pairs} \"}}\" ws");
            }

            private string VisitArray(JsonElement schema, string name)
            {
                Primitive("ws");
                string baseName = Sanitize(name);

                if (schema.TryGetProperty("prefixItems", out JsonElement prefix) &&
                    prefix.ValueKind == JsonValueKind.Array && prefix.GetArrayLength() > 0)
                {
                    var parts = new List<string>();
                    int i = 0;
                    foreach (JsonElement sub in prefix.EnumerateArray())
                        parts.Add(Visit(sub, $"{baseName}-{i++}"));
                    string tuple = string.Join(" \",\" ws ", parts);
                    // (`items` describes what follows them.)
                    int most = ReadInt(schema, "maxItems", -1);
                    if (most < 0 || most > i)
                    {
                        (int least, most) = Counted(ReadInt(schema, "minItems", 0) - i, most < 0 ? -1 : most - i);
                        if (schema.TryGetProperty("items", out JsonElement further) && further.ValueKind != JsonValueKind.False)
                            tuple += $" (\",\" ws {Visit(further, baseName + "-item")}){{{least},{(most < 0 ? "" : most)}}}";
                    }
                    return AddRule(baseName, $"\"[\" ws {tuple} \"]\" ws");
                }

                string itemRule = schema.TryGetProperty("items", out JsonElement items)
                    ? Visit(items, baseName + "-item")
                    : Primitive("value");

                (int min, int max) = Counted(ReadInt(schema, "minItems", 0), ReadInt(schema, "maxItems", -1));

                string body;
                if (min <= 0 && max < 0)
                    body = $"\"[\" ws ({itemRule} (\",\" ws {itemRule})*)? \"]\" ws";
                else if (max < 0)
                    body = $"\"[\" ws {itemRule} (\",\" ws {itemRule}){{{Math.Max(0, min - 1)},}} \"]\" ws";
                else if (max == 0)
                    body = "\"[\" ws \"]\" ws";
                else
                {
                    int lo = Math.Max(0, min - 1);
                    int hi = max - 1;
                    string rest = $"(\",\" ws {itemRule}){{{lo},{hi}}}";
                    body = min <= 0
                        ? $"\"[\" ws ({itemRule} {rest})? \"]\" ws"
                        : $"\"[\" ws {itemRule} {rest} \"]\" ws";
                }
                return AddRule(baseName, body);
            }

            private string VisitString(JsonElement schema, string name)
            {
                Primitive("ws");
                Primitive("char");
                string baseName = Sanitize(name);

                int min = ReadInt(schema, "minLength", 0);
                int max = ReadInt(schema, "maxLength", -1);

                // A pattern before a format: every validator checks the one, not every one the other.
                if (VisitPatterns(schema, min, max) is string matching)
                    return AddRule(baseName, $"\"\\\"\" {matching} \"\\\"\" ws");

                if (schema.TryGetProperty("format", out JsonElement format) && format.ValueKind == JsonValueKind.String &&
                    format.GetString() is "date" or "time" or "date-time" or "uuid")
                    return Primitive(format.GetString()!);

                (min, max) = Counted(min, max);
                if (min <= 0 && max < 0)
                    return Primitive("string");

                string rep = max < 0 ? $"{{{min},}}" : $"{{{min},{max}}}";
                return AddRule(baseName, $"\"\\\"\" char{rep} \"\\\"\" ws");
            }

            /// <summary>
            /// The rule of the text that a string's patterns match, within its length: of its <c>pattern</c> and of those in its
            /// <c>allOf</c>, which is how zod writes several. Null for a string without one, or without one that has a grammar.
            /// </summary>
            private string? VisitPatterns(JsonElement schema, int min, int max)
            {
                IEnumerable<JsonElement> parts = new[] { schema };
                if (schema.TryGetProperty("allOf", out JsonElement all) && all.ValueKind == JsonValueKind.Array)
                    parts = parts.Concat(all.EnumerateArray());
                List<string> texts = parts.Where(IsPattern).Select(part => part.GetProperty("pattern").GetString()!).ToList();
                if (texts.Count == 0) return null;

                string key = $"{min} {max} {JsonSerializer.Serialize(texts)}";
                if (_patternRules.TryGetValue(key, out string? known)) return known;
                var patterns = new List<RegexToGbnf.Node>();
                foreach (string text in texts)
                {
                    if (RegexToGbnf.Parse(text, out string? why) is { } pattern) patterns.Add(pattern);
                    else WarnPatternNotEnforced(text, why);
                }
                string? rule = null;
                if (patterns.Count > 0)
                {
                    string name = $"pattern_{_patternRules.Count}";   // (no name of the schema's has an underscore here)
                    int most = Math.Min(MostPatternAlternatives, CopiesLeft);
                    // Lengths beside a pattern multiply its states: where that is too many the pattern stands alone.
                    List<(string Name, string Body)>? rules = RegexToGbnf.Rules(patterns, min, max, name, most, _patternEffort, out string? reason);
                    if (rules == null && (min > 0 || max >= 0))
                        rules = RegexToGbnf.Rules(patterns, 0, -1, name, most, _patternEffort, out reason);
                    if (rules == null)
                    {
                        foreach (string text in texts) WarnPatternNotEnforced(text, reason);
                    }
                    else
                    {
                        foreach ((string part, string body) in rules) _rules[part] = body;
                        _copies += rules.Count;
                        rule = name + "_0";
                    }
                }
                return _patternRules[key] = rule;
            }

            private static bool IsPattern(JsonElement schema) =>
                schema.ValueKind == JsonValueKind.Object && schema.TryGetProperty("pattern", out JsonElement pattern) &&
                pattern.ValueKind == JsonValueKind.String;

            /// <summary>Whether a part of a string's <c>allOf</c> says nothing but its pattern, and nothing of a type that the string has besides.</summary>
            private static bool IsOnlyPattern(JsonElement part, string[] types) => IsPattern(part) && part.EnumerateObject().All(keyword =>
                keyword.Name == "pattern" || IsAnnotation(keyword.Name) || (keyword.Name == "type" && types.All(TypesOf(part, null)!.Contains)));

            /// <summary>
            /// A count as the grammar enforces it. Every copy is a rule, and a schema may ask for two billion
            /// (<c>"maxLength": 2147483647</c>): a maximum that no reply comes near is none, and a minimum ends there.
            /// </summary>
            private (int Min, int Max) Counted(int min, int max)
            {
                int most = Math.Min(MostCopiesOfOne, CopiesLeft);
                if (max > most) max = -1;
                min = Math.Clamp(min, 0, most);
                _copies += Math.Max(Math.Max(min, max), 0);
                return (min, max);
            }

            private string VisitNumeric(JsonElement schema, string name, bool integer)
            {
                double least = ReadDouble(schema, "minimum") ?? double.NegativeInfinity, above = ReadDouble(schema, "exclusiveMinimum") ?? double.NegativeInfinity;
                double most = ReadDouble(schema, "maximum") ?? double.PositiveInfinity, below = ReadDouble(schema, "exclusiveMaximum") ?? double.PositiveInfinity;
                if (integer)
                {
                    least = Math.Max(Math.Ceiling(least), Math.Floor(above) + 1);
                    most = Math.Min(Math.Floor(most), Math.Ceiling(below) - 1);
                    if (least >= long.MinValue && most <= long.MaxValue && least <= most && most - least <= 1_000_000)
                        return AddRule(Sanitize(name), $"{IntegerRangeGrammar.Build((long)least, (long)most)} {Primitive("ws")}");
                }

                // Only the sign is expressible without a full range grammar.
                return Primitive((integer ? "integer" : "number") + (least >= 0 || above >= 0 ? "-from-0" : ""));
            }

            private static int ReadInt(JsonElement schema, string key, int fallback) =>
                schema.TryGetProperty(key, out JsonElement e) &&
                e.ValueKind == JsonValueKind.Number && e.TryGetInt32(out int v) ? v : fallback;

            private static double? ReadDouble(JsonElement schema, string key) =>
                schema.TryGetProperty(key, out JsonElement e) &&
                e.ValueKind == JsonValueKind.Number && e.TryGetDouble(out double v) ? v : (double?)null;

            /// <summary>Render a JSON value as a GBNF literal matching exactly it: objects and arrays in their compact form.</summary>
            private static string LiteralOf(JsonElement value) => Grammar.Literal(JsonText.Of(value));

            /// <summary>Quote a property name as a JSON string terminal.</summary>
            private static string GbnfPropertyName(string propertyName) =>
                Grammar.Literal(JsonText.Of(propertyName));
        }
    }

    /// <summary>
    /// Emits a GBNF alternation matching exactly the integers in
    /// <c>[min, max]</c>. Used for bounded <c>integer</c> schemas, where a plain
    /// digit rule would let the model emit an out-of-range value.
    /// </summary>
    internal static class IntegerRangeGrammar
    {
        public static string Build(long min, long max)
        {
            // Small ranges are cheapest and clearest as a literal alternation;
            // this is also the only form that is exactly right at the boundaries.
            const int MaxEnumerated = 512;
            if (max - min + 1 <= MaxEnumerated)
            {
                var parts = new List<string>();
                for (long v = min; ; v++)   // (the highest of all numbers has none after it)
                {
                    parts.Add("\"" + v.ToString(CultureInfo.InvariantCulture) + "\"");
                    if (v == max) break;
                }
                return "(" + string.Join(" | ", parts) + ")";
            }

            // Wider ranges: constrain the digit count and sign, which bounds the
            // magnitude without enumerating. Deliberately a superset at the
            // extremes rather than a subset -- see the compiler's contract.
            int digits = Math.Max(Digits(min), Digits(max));
            string sign = min < 0 ? "\"-\"? " : string.Empty;
            return digits <= 1
                ? $"({sign}[0-9])"
                : $"({sign}([0-9] | [1-9] [0-9]{{0,{digits - 1}}}))";

            static int Digits(long v) => v.ToString(CultureInfo.InvariantCulture).TrimStart('-').Length;
        }
    }
}
