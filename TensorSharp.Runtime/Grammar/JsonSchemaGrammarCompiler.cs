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
    /// <item><c>anyOf</c>, <c>oneOf</c> and <c>allOf</c>, whose members may be made of others</item>
    /// <item><c>$ref</c> into <c>$defs</c>/<c>definitions</c> (including recursive schemas)</item>
    /// <item><c>minLength</c>/<c>maxLength</c>, <c>pattern</c> (regex subset), and the
    ///       <c>date</c>/<c>time</c>/<c>date-time</c>/<c>uuid</c> formats</item>
    /// <item><c>minimum</c>/<c>maximum</c> on integers, exclusive ones too, and sign-only bounds on numbers</item>
    /// </list>
    /// <para>
    /// Not modelled (deliberately relaxed): <c>patternProperties</c>,
    /// <c>uniqueItems</c>, <c>multipleOf</c>, <c>not</c>, <c>if</c>/<c>then</c>/<c>else</c>,
    /// <c>dependentSchemas</c>, and numeric bounds on non-integers.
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

        /// <summary>The rules of JSON as models write it in a call that they open themselves (<c>j-value</c>, <c>j-object</c>, ...): any
        /// indentation (the bound only ends a run of blanks), and numbers of any length.</summary>
        internal const string WrittenJsonRules = @"j-ws ::= [ \t\r\n]{0,200}
j-value ::= j-object | j-array | j-string | j-number | ""true"" | ""false"" | ""null""
j-object ::= ""{"" j-ws (j-pair (j-ws "","" j-ws j-pair)* j-ws)? ""}""
j-pair ::= j-string j-ws "":"" j-ws j-value
j-array ::= ""["" j-ws (j-value (j-ws "","" j-ws j-value)* j-ws)? ""]""
j-string ::= ""\"""" j-char* ""\""""
j-char ::= [^""\\\x00-\x1F] | ""\\"" ([""\\bfnrt/] | ""u"" unit)
j-integer ::= ""-""? (""0"" | [1-9] [0-9]*)
j-number ::= j-integer (""."" [0-9]+)? ([eE] [-+]? [0-9]+)?
unit ::= [0-9a-cA-CefEF] [0-9a-fA-F]{3} | [dD] ([0-7] [0-9a-fA-F]{2} | [89abAB] [0-9a-fA-F]{2} ""\\u"" [dD] [c-fC-F] [0-9a-fA-F]{2})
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
            private readonly JsonReferences _references;
            private readonly Dictionary<string, string> _rules = new(StringComparer.Ordinal);
            private readonly Dictionary<string, string> _visited = new(StringComparer.Ordinal);
            private readonly HashSet<string> _begun = new(StringComparer.Ordinal);
            private readonly Dictionary<(string Reference, bool Infer), string[]?> _types = new();
            private readonly HashSet<string> _emitted = new(StringComparer.Ordinal);
            private readonly Dictionary<string, string?> _patternRules = new(StringComparer.Ordinal);
            private int _counter;

            /// <summary>The most copies that one count, and all of a schema's together with its patterns, are written out to.
            /// Small counts have some of their own: five long texts leave the list of three behind them its length.</summary>
            private const int MostCopiesOfOne = 100_000, MostCopies = 500_000, SmallCount = 1_000, MostCopiesOfSmallOnes = 400_000;
            private const int MostPatternAlternatives = 150_000;
            private readonly RegexToGbnf.Effort _patternEffort = new();
            private int _copies;

            /// <summary>The most characters that a schema's rules, and all that is looked at on the way to them, may come to.
            /// A schema of 4,900 properties comes to 400,000; definitions that refer to one another several times in every member
            /// would never end.</summary>
            private const int MostText = 16_000_000;
            private long _text;

            private void Spend(long characters)
            {
                if ((_text += characters) > MostText)
                    throw new GrammarParseException("response_format schema is too large for a grammar");
            }

            private int CopiesLeft =>
                Math.Max(MostCopies - _copies, Math.Clamp(MostCopies + MostCopiesOfSmallOnes - _copies, 0, SmallCount));

            public CompileContext(JsonElement documentRoot) => _references = new(documentRoot);

            /// <summary>The rule of the document. One that may be an object is offered as nothing else, and so is one whose schema leaves no value:
            /// a reply that is none is refused.</summary>
            public string VisitDocument() =>
                AllTypesOf(_references.Root, infer: false) is [] ? Primitive("object-any") : Visit(_references.Root, "document", ["object"]);

            public string Emit(string rootRule)
            {
                // `root` is an alias: a schema that lies in itself refers to its rule by name.
                var sb = new StringBuilder("root ::= ").AppendLine(rootRule);
                foreach (var kv in _rules)
                    sb.Append(kv.Key).Append(" ::= ").AppendLine(kv.Value);
                return sb.ToString();
            }

            private string AddRule(string name, string body)
            {
                Spend(name.Length + body.Length);
                string unique = name;
                // (What stands in the rule of a schema that is still being compiled is not its own.)
                while (_rules.TryGetValue(unique, out string? other) && (other != body || _begun.Contains(unique)))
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
                if (schema.ValueKind == JsonValueKind.False)
                {
                    // Matches nothing. Represent as an unsatisfiable rule so the
                    // caller fails fast rather than silently accepting anything.
                    return AddRule(Sanitize(name), "\"\\u0000\"");
                }
                if (schema.ValueKind != JsonValueKind.Object)
                    return OfTypes(around, name, (type, name) => VisitTyped([], type, name));
                if (ReferenceOf(schema) is string reference)
                    return VisitRef(reference, around, name);
                // An object that is closed around properties of its own (every checked schema's is) is compiled from them: the
                // others only narrow what they describe, which StructuredOutputValidator does not check either.
                return !IsClosed(schema) && (Members(schema, "allOf").Count > 0 || Statements(schema) > 1)
                    ? VisitTogether([schema], name, around) : VisitAlone(schema, name, around);
            }

            /// <summary>The rule of a schema that says one thing of its values: which they are, what alternatives they have, or how those of its
            /// type look.</summary>
            private string VisitAlone(JsonElement schema, string name, string[]? around)
            {
                string[]? types = TypesOf(schema, around);
                if (TryVisitListed([schema], name, types, out string rule)) return rule;
                if (VariantsOf(schema).Count > 0) return VisitVariants(schema, name, types);
                // No type keyword: infer from the shape-bearing keywords, else
                // accept any value.
                return OfTypes(types ?? InferredTypesOf(schema), name, (type, name) => VisitTyped([schema], type, name));
            }

            /// <summary>
            /// The rule of a value that every one of <paramref name="schemas"/> describes, type by type: an object has the properties that any of them
            /// names and a list their items, each as all of them describe it, and a text or a number keeps the bounds of all. Where only one
            /// says anything the rule is its own, which may be that of the definition that this one lies in. (What is put together may lie in
            /// itself without a reference that says so: it goes by its text.)
            /// </summary>
            private string VisitTogether(List<JsonElement> schemas, string name, string[]? around) =>
                VisitOnce($"{string.Join(' ', around ?? [])}\n{string.Join('\n', schemas.Select(schema => schema.GetRawText()))}", Sanitize(name),
                    name => PutTogether(schemas, name, around));

            private string PutTogether(List<JsonElement> schemas, string name, string[]? around)
            {
                string[]? types = Within(AllTypes(infer: false), around) ?? AllTypes(infer: true);
                var parts = new OrderedDictionary<string, (JsonElement Schema, JsonElement Described)>(StringComparer.Ordinal);
                if (!schemas.TrueForAll(schema => TryGather(schema, parts, 0)))
                    return OfTypes(types, name, (type, name) => VisitTyped([], type, name));

                List<(JsonElement Schema, JsonElement Described)> saying = parts.Values.Where(part => Statements(part.Described) > 0).ToList();
                List<JsonElement> described = saying.ConvertAll(part => part.Described);
                if (TryVisitListed(described, name, types, out string rule)) return rule;
                if (saying is [(JsonElement one, JsonElement alone)] && Statements(alone) == 1)
                    return ReferenceOf(one) is string reference ? VisitRef(reference, types, name) : VisitAlone(alone, name, types);
                return OfTypes(types, name, (type, name) => type == "object" ? VisitObjects(schemas, name) : VisitTyped(described, type, name));

                string[]? AllTypes(bool infer) => schemas.Select(schema => AllTypesOf(schema, infer)).Aggregate((string[]?)null, Both);
            }

            /// <summary>The rule of a value of one of <paramref name="types"/>; of any, where these are not known.</summary>
            private string OfTypes(string[]? types, string name, Func<string, string, string> visit) =>
                types is null or [] ? Primitive("value") : types is [string only] ? visit(only, name)
                    : AddRule(Sanitize(name), string.Join(" | ", types.Select(type => visit(type, $"{name}-{type}"))));

            /// <summary>The rule of a schema's alternatives. <c>oneOf</c> is compiled as <c>anyOf</c>: enforcing "exactly one" needs negation, which a
            /// CFG cannot express. Being permissive here is the safe direction.</summary>
            private string VisitVariants(JsonElement schema, string name, string[]? types)
            {
                List<JsonElement> variants = VariantsOf(schema);
                // (A variant of another type than the schema is none: null of a document, which is an object.)
                List<JsonElement> possible = variants.FindAll(variant => Both(AllTypesOf(variant, infer: false), types) is not []);
                if (possible.Count > 0)
                    variants = possible;
                return AddRule(Sanitize(name), string.Join(" | ", variants.Select((variant, i) => Visit(variant, $"{name}-{i}", types))));
            }

            /// <summary>The alternatives that a schema's rule is made of. Beside the properties of a closed object that is an <c>anyOf</c> whose
            /// variants have some of their own: the check of the reply takes those, too.</summary>
            private List<JsonElement> VariantsOf(JsonElement schema)
            {
                List<JsonElement> variants = Members(schema, "anyOf");
                if (IsClosed(schema))
                    return variants.Exists(variant => TryDescribed(variant, out variant) && HasProperties(variant)) ? variants : new();
                return variants.Count > 0 ? variants : Members(schema, "oneOf");
            }

            /// <summary>
            /// The rule of a value that at least one of <paramref name="schemas"/> lists (<c>enum</c>, <c>const</c>): of the values that are in
            /// every list and of <paramref name="types"/>, as OpenAPI's nullable strings list null beside the type "string", and as what
            /// extends a definition lists one of its values. Where that leaves none, of all of the first list.
            /// </summary>
            private bool TryVisitListed(List<JsonElement> schemas, string name, string[]? types, out string rule)
            {
                List<JsonElement>? first = null, valid = null;
                foreach (JsonElement schema in schemas)
                    foreach (List<JsonElement> list in new[] { schema.TryGetProperty("const", out JsonElement value) ? new() { value } : new(), Members(schema, "enum") })
                    {
                        if (list.Count == 0) continue;
                        Spend(list.Count + (valid?.Count ?? 0));
                        HashSet<string>? texts = first == null ? null : list.Select(TextOf).ToHashSet(StringComparer.Ordinal);
                        valid = texts == null ? list : valid!.FindAll(known => known.ValueKind is JsonValueKind.Object or JsonValueKind.Array || texts.Contains(TextOf(known)));
                        first ??= list;
                    }
                rule = string.Empty;
                if (first == null) return false;
                valid = valid!.FindAll(known => IsOf(known, types));
                rule = AddRule(Sanitize(name), $"({string.Join(" | ", (valid.Count > 0 ? valid : first).Select(LiteralOf))}) {Primitive("ws")}");
                return true;

                // (1 and 1.0 are one value.)
                static string TextOf(JsonElement value) =>
                    value.ValueKind == JsonValueKind.Number ? JsonText.ValueOf(value) : JsonText.Of(value);
            }

            /// <summary>Adds the schemas that hold together where this one does: what it refers to, and the parts of its <c>allOf</c>. False where
            /// that goes on without an end. (A property's schemas, and definitions that build on one another, name the same part several times.)</summary>
            private bool TryGather(JsonElement schema, OrderedDictionary<string, (JsonElement Schema, JsonElement Described)> parts, int depth)
            {
                Spend(32);
                if (depth > MostParts) return false;
                if (!TryDescribed(schema, out JsonElement described) || described.ValueKind != JsonValueKind.Object) return true;
                string text = described.GetRawText();
                Spend(text.Length);
                return !parts.TryAdd(text, (schema, described)) || IsClosed(described) ||
                    Members(described, "allOf").TrueForAll(part => TryGather(part, parts, depth + 1));
            }

            /// <summary>How many things a schema says of its values besides their types: what its own keywords say is one, and each keyword
            /// that offers alternatives, or properties for some values only, says another.</summary>
            private static int Statements(JsonElement schema)
            {
                if (IsClosed(schema)) return 1;
                bool own = false, conditional = false, any = false, one = false;
                foreach (JsonProperty keyword in schema.EnumerateObject())
                    switch (keyword.Name)
                    {
                        case "properties":
                            own |= HasProperties(schema);
                            break;
                        case "required":
                            own |= Members(schema, "required").Count > 0;
                            break;
                        case "additionalProperties":
                            own |= keyword.Value.ValueKind == JsonValueKind.False;
                            break;
                        case "enum" or "const" or "items" or "prefixItems" or "minItems" or "maxItems" or "minLength" or "maxLength" or "pattern" or "format"
                            or "minimum" or "maximum" or "exclusiveMinimum" or "exclusiveMaximum":
                            own = true;
                            break;
                        case "anyOf":
                            any = Members(schema, "anyOf").Count > 0;
                            break;
                        case "oneOf":
                            one = Members(schema, "oneOf").Count > 0;
                            break;
                        case "then" or "else" or "dependentSchemas":
                            conditional = true;
                            break;
                    }
                return new[] { own, conditional, any, one }.Count(says => says);
            }

            /// <summary>The members of a keyword that is a list.</summary>
            private static List<JsonElement> Members(JsonElement schema, string keyword) =>
                schema.TryGetProperty(keyword, out JsonElement list) && list.ValueKind == JsonValueKind.Array ? list.EnumerateArray().ToList() : new();

            private static bool HasProperties(JsonElement schema) => schema.ValueKind == JsonValueKind.Object &&
                schema.TryGetProperty("properties", out JsonElement own) && own.ValueKind == JsonValueKind.Object && own.EnumerateObject().Any();

            /// <summary>Whether an object has the properties that this schema names, and no others.</summary>
            private static bool IsClosed(JsonElement schema) => HasProperties(schema) &&
                schema.TryGetProperty("additionalProperties", out JsonElement others) && others.ValueKind == JsonValueKind.False;

            /// <summary>What several schemas say of one object: its properties, in the order in which they come up, which of them it has to
            /// have, the names of those that it has for some values only (<c>then</c>, <c>else</c>, <c>dependentSchemas</c>), and whether it has
            /// no others.</summary>
            private sealed class ObjectParts
            {
                public OrderedDictionary<string, PropertyParts> Properties { get; init; } = new(StringComparer.Ordinal);
                public HashSet<string> Required { get; init; } = new(StringComparer.Ordinal);
                public HashSet<string> Conditional { get; init; } = new(StringComparer.Ordinal);
                public bool Closed { get; set; }
                public int Size => 32 * Properties.Count + Required.Count + Conditional.Count;
                public ObjectParts Copy() => new()
                {
                    Properties = new(Properties, StringComparer.Ordinal), Required = new(Required, StringComparer.Ordinal), Conditional = new(Conditional, StringComparer.Ordinal),
                    Closed = Closed,
                };
            }

            /// <summary>The different schemas of one property by their text, and its rule once there is one: alternatives share what they have in common.</summary>
            private sealed class PropertyParts(OrderedDictionary<string, JsonElement> schemas)
            {
                public readonly OrderedDictionary<string, JsonElement> Schemas = schemas;
                public string? Rule;
            }

            /// <summary>The most alternatives that the unions of an object are multiplied out to, and how deep its parts are followed.</summary>
            private const int MostAlternatives = 64, MostParts = 32;

            /// <summary>
            /// The rule of an object that every one of <paramref name="schemas"/> describes. Where what they say cannot be written out it is any
            /// object: one with the properties of some would leave out those of the others.
            /// </summary>
            private string VisitObjects(List<JsonElement> schemas, string name)
            {
                var objects = new List<ObjectParts> { new() };
                if (!schemas.TrueForAll(schema => TryAddTo(ref objects, schema, 0)) || objects.Count == 0)
                    return Primitive("object-any");
                return AddRule(Sanitize(name), string.Join(" | ", objects.Select(RuleOf).Distinct()));

                string RuleOf(ObjectParts parts)
                {
                    if (parts.Properties.Count == 0) return AnyObject(parts.Closed, name);
                    List<(string Name, string Rule, bool Required)> properties = parts.Properties.Select(property => (property.Key,
                        property.Value.Rule ??= VisitAll(property.Value.Schemas, $"{Sanitize(name)}-{Sanitize(property.Key)}"), parts.Required.Contains(property.Key))).ToList();
                    properties.AddRange(Undescribed(parts.Required, required: true));
                    properties.AddRange(Undescribed(parts.Conditional.Except(parts.Required), required: false));
                    return BuildObjectRule(properties, name);

                    IEnumerable<(string, string, bool)> Undescribed(IEnumerable<string> names, bool required) =>
                        names.Where(one => !parts.Properties.ContainsKey(one)).Select(one => (one, Primitive("value"), required));
                }
            }

            /// <summary>The rule of a value that all of <paramref name="schemas"/> describe, with their texts. One has one rule for all that extend
            /// the same definition.</summary>
            private string VisitAll(OrderedDictionary<string, JsonElement> schemas, string name) =>
                schemas.Count > 1 ? VisitTogether(schemas.Values.ToList(), name, null)
                    : VisitOnce(schemas.GetAt(0).Key, Sanitize(name), name => Visit(schemas.GetAt(0).Value, name));

            /// <summary>
            /// Adds to every one of <paramref name="objects"/> what <paramref name="schema"/> says of an object: its own properties, those of its
            /// <c>allOf</c> (a definition that is built on another, and that one on a third), and for each member of a union an object of its own;
            /// for one that allows none, none. False where that is not all it says, or has no end.
            /// </summary>
            private bool TryAddTo(ref List<ObjectParts> objects, JsonElement schema, int depth)
            {
                Spend(32);
                if (depth > MostParts || !TryDescribed(schema, out schema)) return false;
                if (schema.ValueKind != JsonValueKind.Object) return schema.ValueKind == JsonValueKind.True;
                if ((TypesOf(schema, null) ?? InferredTypesOf(schema))?.Contains("object") == false)
                {
                    objects = new();
                    return true;
                }
                bool closed = IsClosed(schema);
                foreach (JsonProperty keyword in schema.EnumerateObject())
                    switch (keyword.Name)
                    {
                        case "enum" or "const":
                            return false;
                        case "properties" when keyword.Value.ValueKind == JsonValueKind.Object:
                            foreach (JsonProperty property in keyword.Value.EnumerateObject())
                            {
                                string text = property.Value.GetRawText();
                                foreach (ObjectParts parts in objects)
                                {
                                    var known = parts.Properties.GetValueOrDefault(property.Name)?.Schemas;
                                    Spend(text.Length / objects.Count + 32L * (1 + (known?.Count ?? 0)));
                                    if (known?.ContainsKey(text) == true) continue;
                                    parts.Properties[property.Name] = new(new(known ?? new()) { [text] = property.Value });
                                }
                            }
                            break;
                        case "additionalProperties" when keyword.Value.ValueKind == JsonValueKind.False:
                            foreach (ObjectParts parts in objects) parts.Closed = true;
                            break;
                        case "required":
                            foreach (JsonElement required in Members(schema, "required").Where(required => required.ValueKind == JsonValueKind.String))
                                foreach (ObjectParts parts in objects)
                                {
                                    Spend(1);
                                    parts.Required.Add(required.GetString()!);
                                }
                            break;
                        case "allOf" when !closed:
                            foreach (JsonElement part in Members(schema, "allOf"))
                                if (!TryAddTo(ref objects, part, depth + 1)) return false;
                            break;
                        case "anyOf" or "oneOf" when !closed && Members(schema, keyword.Name) is { Count: > 0 } variants:
                            var alternatives = new List<ObjectParts>();
                            foreach (JsonElement variant in variants)
                            {
                                Spend(32 + objects.Sum(parts => (long)parts.Size));
                                List<ObjectParts> these = objects.ConvertAll(parts => parts.Copy());
                                if (!TryAddTo(ref these, variant, depth + 1) || alternatives.Count + these.Count > MostAlternatives) return false;
                                alternatives.AddRange(these);
                            }
                            objects = alternatives;
                            break;
                        case "then" or "else" when !closed:
                            AddConditional(objects, keyword.Value);
                            break;
                        case "dependentSchemas" when !closed && keyword.Value.ValueKind == JsonValueKind.Object:
                            foreach (JsonProperty dependent in keyword.Value.EnumerateObject())
                                AddConditional(objects, dependent.Value);
                            break;
                    }
                return true;
            }

            /// <summary>The names of the properties of which a schema speaks that holds for some objects only. When it does is not modelled, so an
            /// object may have them, with any value.</summary>
            private void AddConditional(List<ObjectParts> objects, JsonElement schema)
            {
                if (!TryDescribed(schema, out schema) || schema.ValueKind != JsonValueKind.Object) return;
                IEnumerable<string> names = Members(schema, "required").Where(name => name.ValueKind == JsonValueKind.String).Select(name => name.GetString()!);
                if (HasProperties(schema)) names = names.Concat(schema.GetProperty("properties").EnumerateObject().Select(property => property.Name));
                foreach (string name in names)
                    foreach (ObjectParts parts in objects)
                    {
                        Spend(1);
                        parts.Conditional.Add(name);
                    }
            }

            private static string? ReferenceOf(JsonElement schema) =>
                schema.ValueKind == JsonValueKind.Object && schema.TryGetProperty("$ref", out JsonElement reference) && reference.ValueKind == JsonValueKind.String
                    ? reference.GetString() : null;

            /// <summary>What a schema that is a reference refers to, however many times over; false where that is nothing.</summary>
            private bool TryDescribed(JsonElement schema, out JsonElement described)
            {
                described = schema;
                for (int hops = 0; ReferenceOf(described) is string reference; hops++)
                    if (hops == 32 || !_references.TryResolve(reference, out described)) return false;
                return true;
            }

            private string VisitRef(string reference, string[]? around, string name)
            {
                if (!_references.TryResolve(reference, out JsonElement target))
                    return OfTypes(around, name, (type, name) => VisitTyped([], type, name));
                // The types around a reference hold for the definition, too. One that allows no others has one rule for all.
                bool narrower = around != null && !(AllTypesOf(target, infer: false) is { } own && InBoth(own, around).SequenceEqual(own));
                // (Under a name of its own: a definition may be called "String" or "Value", as rules here are.)
                return VisitOnce(narrower ? $"{reference} {string.Join(' ', around!)}" : reference, "def-" + Sanitize(reference.Substring(reference.LastIndexOf('/') + 1)),
                    name => Visit(target, name, narrower ? around : null));
            }

            /// <summary>The rule of a schema that may lie in itself, by what stands for that schema: a reference, or its text.</summary>
            private string VisitOnce(string key, string name, Func<string, string> visit)
            {
                Spend(key.Length);
                if (_visited.TryGetValue(key, out string? known))
                    return known;

                // Reserve the rule name BEFORE recursing so a self-referential
                // schema ($defs/node with a child of the same type) terminates:
                // the nested $ref hits _visited and emits this name instead of
                // descending forever.
                while (_rules.ContainsKey(name))
                    name = $"{name}-{_counter++}";
                _visited[key] = name;
                _rules[name] = Primitive("value");     // placeholder, replaced below
                _begun.Add(name);

                // The definition compiles to its own rule and this one aliases
                // it, so the name stays a stable target for recursive references.
                string body = visit(name + "-def");
                _rules[name] = body == name ? Primitive("value") : body;
                _begun.Remove(name);
                return name;
            }

            private static bool IsOf(JsonElement value, string[]? types)
            {
                return types == null || types.Any(type => type switch
                {
                    "string" => value.ValueKind == JsonValueKind.String,
                    "number" => value.ValueKind == JsonValueKind.Number,
                    "integer" => value.ValueKind == JsonValueKind.Number && JsonText.IsWhole(value),
                    "boolean" => value.ValueKind is JsonValueKind.True or JsonValueKind.False,
                    "null" => value.ValueKind == JsonValueKind.Null,
                    "object" => value.ValueKind == JsonValueKind.Object,
                    "array" => value.ValueKind == JsonValueKind.Array,
                    _ => true,
                });
            }

            /// <summary>The types of a schema's values: those that it names, of them the ones that the schema around it allows too, or
            /// where it names none those of that one. Null for any.</summary>
            private static string[]? TypesOf(JsonElement schema, string[]? around) => Within(OwnTypesOf(schema), around);

            private static string[]? Within(string[]? own, string[]? around) =>
                own is null or [] ? around : InBoth(own, around) is { Length: > 0 } both ? both : own;

            /// <summary>The types that a schema names; none where one of them is no type of JSON.</summary>
            private static string[] OwnTypesOf(JsonElement schema)
            {
                if (!schema.TryGetProperty("type", out JsonElement type)) return [];
                List<JsonElement> named = type.ValueKind == JsonValueKind.String ? new() { type } : Members(schema, "type");
                return named.TrueForAll(one => one.ValueKind == JsonValueKind.String &&
                    one.GetString() is "object" or "array" or "string" or "integer" or "number" or "boolean" or "null")
                    ? named.Select(one => one.GetString()!).Distinct().ToArray() : [];
            }

            /// <summary>The types that a schema which names none speaks of; null for any.</summary>
            private static string[]? InferredTypesOf(JsonElement schema)
            {
                if (Has("properties", "required", "additionalProperties")) return ["object"];
                if (Has("items", "prefixItems")) return ["array"];
                return ListedTypesOf(schema);

                bool Has(params string[] keywords) => keywords.Any(keyword => schema.TryGetProperty(keyword, out _));
            }

            /// <summary>The types of the values that a schema lists; null where it lists none.</summary>
            private static string[]? ListedTypesOf(JsonElement schema)
            {
                List<JsonElement> listed = Members(schema, "enum");
                if (schema.TryGetProperty("const", out JsonElement only)) listed.Add(only);
                return listed.Count == 0 ? null : listed.Select(value => value.ValueKind switch
                {
                    JsonValueKind.String => "string",
                    JsonValueKind.Number => "number",
                    JsonValueKind.True or JsonValueKind.False => "boolean",
                    JsonValueKind.Object => "object",
                    JsonValueKind.Array => "array",
                    _ => "null",
                }).Distinct().ToArray();
            }

            /// <summary>
            /// The types that a value of this schema may have by all that it says: its lists, its parts, and at least one of its alternatives.
            /// Null for any, which includes a schema that names none unless what it speaks of counts (<paramref name="infer"/>).
            /// </summary>
            private string[]? AllTypesOf(JsonElement schema, bool infer)
            {
                RuntimeHelpers.EnsureSufficientExecutionStack();
                Spend(32);
                if (ReferenceOf(schema) is string reference)
                {
                    if (_types.TryGetValue((reference, infer), out string[]? known)) return known;
                    _types[(reference, infer)] = null;   // (of what leads back to itself nothing is known)
                    return _types[(reference, infer)] = _references.TryResolve(reference, out JsonElement target) ? AllTypesOf(target, infer) : null;
                }
                if (schema.ValueKind != JsonValueKind.Object) return null;
                string[]? types = Both(TypesOf(schema, null) ?? (infer ? InferredTypesOf(schema) : null), ListedTypesOf(schema));
                if (IsClosed(schema)) return types;
                foreach (JsonElement part in Members(schema, "allOf"))
                    types = Both(types, AllTypesOf(part, infer));
                foreach (string union in new[] { "anyOf", "oneOf" })
                    if (Members(schema, union) is { Count: > 0 } variants)
                    {
                        List<string[]?> each = variants.ConvertAll(variant => AllTypesOf(variant, infer));
                        if (!each.Contains(null)) types = Both(types, each.SelectMany(some => some!).Distinct().ToArray());
                    }
                return types;
            }

            /// <summary>The types that two schemas allow together; null for any.</summary>
            private static string[]? Both(string[]? one, string[]? other) => one == null ? other : InBoth(one, other);

            /// <summary>Those of <paramref name="own"/> that <paramref name="around"/> allows. (An integer is a number, too.)</summary>
            private static string[] InBoth(string[] own, string[]? around) =>
                around == null ? own : own.Select(one => around.Contains(one) ? one
                    : (one == "integer" && around.Contains("number")) || (one == "number" && around.Contains("integer")) ? "integer" : null).OfType<string>().Distinct().ToArray();

            /// <summary>The rule of a value of one type, of which every one of <paramref name="schemas"/> says something (none does where nothing more is known).</summary>
            private string VisitTyped(List<JsonElement> schemas, string type, string name)
            {
                // What the alternatives of one of them say of a text or a number is the most that a rule can be made of.
                JsonElement union = type is "string" or "integer" or "number" ? schemas.Find(schema => VariantsOf(schema).Count > 0) : default;
                if (union.ValueKind == JsonValueKind.Object) return VisitVariants(union, name, [type]);
                switch (type)
                {
                    case "object": return schemas is [JsonElement schema] ? VisitObject(schema, name) : Primitive("object-any");
                    case "array": return VisitArray(schemas, name);
                    case "string": return VisitString(schemas, name);
                    case "integer": return VisitNumeric(schemas, integer: true);
                    case "number": return VisitNumeric(schemas, integer: false);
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
                if (props.Count > 0)
                {
                    if (!IsClosed(schema))   // (one that it has to have, though nothing says what it is)
                        props.AddRange(required.Except(props.Select(p => p.Name)).Select(p => (p, Primitive("value"), true)));
                    return BuildObjectRule(props, name);
                }

                return AnyObject(schema.TryGetProperty("additionalProperties", out JsonElement others) && others.ValueKind == JsonValueKind.False, name);
            }

            /// <summary>The rule of an object of whose properties nothing is known, but whether it may have any.</summary>
            private string AnyObject(bool closed, string name) => closed ? AddRule(Sanitize(name), $"\"{{\" {Primitive("ws")} \"}}\" ws") : Primitive("object-any");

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

            private string VisitArray(List<JsonElement> schemas, string name)
            {
                Primitive("ws");
                string baseName = Sanitize(name);
                (int least, int most) = CountsOf(schemas, "minItems", "maxItems");

                // What the items are is said once for all of them, by one schema or by several, or else by one of them only.
                List<JsonElement> unions = schemas.FindAll(schema => VariantsOf(schema).Exists(variant => DescribesItems(variant, 0)));
                List<JsonElement> tuples = schemas.FindAll(schema => Members(schema, "prefixItems").Count > 0);
                if (unions.Count + tuples.Count > 0 && schemas.Count(schema => unions.Contains(schema) || DescribesItems(schema, 0)) > 1)
                    return Primitive("array-any");
                if (unions is [JsonElement union])
                    return VisitVariants(union, name, ["array"]);
                if (tuples is [JsonElement tuple])
                    return VisitTuple(tuple, baseName, schemas.Exists(schema => schema.TryGetProperty("minItems", out _)) ? least : -1, most);

                var items = new OrderedDictionary<string, JsonElement>(StringComparer.Ordinal);
                foreach (JsonElement schema in schemas)
                    if (schema.TryGetProperty("items", out JsonElement item))
                    {
                        string text = item.GetRawText();
                        Spend(text.Length);
                        items[text] = item;
                    }
                string itemRule = items.Count == 0 ? Primitive("value")
                    : items.Count == 1 ? Visit(items.GetAt(0).Value, baseName + "-item") : VisitAll(items, baseName + "-item");

                (int min, int max) = Counted(least, most);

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

            /// <summary>
            /// The rule of a list whose first items have schemas of their own (<c>prefixItems</c>); <c>items</c> describes what follows them. It has
            /// all of them unless a <c>minItems</c> says otherwise (<paramref name="least"/> is negative where nothing does): by the letter it may
            /// have fewer, which few writers of a schema think of.
            /// </summary>
            private string VisitTuple(JsonElement schema, string name, int least, int most)
            {
                List<JsonElement> first = Members(schema, "prefixItems");
                int count = most < 0 ? first.Count : Math.Min(first.Count, most);
                string rest = "";
                if (most < 0 || most > count)
                {
                    (int few, int many) = Counted(least - count, most < 0 ? -1 : most - count);
                    string? further = !schema.TryGetProperty("items", out JsonElement items) ? few > 0 ? Primitive("value") : null
                        : items.ValueKind == JsonValueKind.False ? null : Visit(items, name + "-item");
                    if (further != null) rest = $"(\",\" ws {further}){{{few},{(many < 0 ? "" : many)}}}";
                }
                for (int i = count - 1; i >= 0; i--)
                {
                    string item = $"{(i > 0 ? "\",\" ws " : "")}{Visit(first[i], $"{name}-{i}")} {rest}";
                    rest = least < 0 || i < least ? item : $"({item})?";
                }
                return AddRule(name, $"\"[\" ws {rest} \"]\" ws");
            }

            /// <summary>Whether a schema, a part of it or one of its alternatives says what the items of a list are.</summary>
            private bool DescribesItems(JsonElement schema, int depth)
            {
                Spend(32);
                if (depth > MostParts) return true;
                return TryDescribed(schema, out schema) && schema.ValueKind == JsonValueKind.Object &&
                    (schema.TryGetProperty("items", out _) || schema.TryGetProperty("prefixItems", out _) ||
                        new[] { "allOf", "anyOf", "oneOf" }.Any(keyword => Members(schema, keyword).Exists(part => DescribesItems(part, depth + 1))));
            }

            private string VisitString(List<JsonElement> schemas, string name)
            {
                Primitive("ws");
                Primitive("char");
                string baseName = Sanitize(name);

                (int min, int max) = CountsOf(schemas, "minLength", "maxLength");

                // A pattern before a format: every validator checks the one, not every one the other.
                if (VisitPatterns(schemas, min, max) is string matching)
                    return AddRule(baseName, $"\"\\\"\" {matching} \"\\\"\" ws");

                foreach (JsonElement schema in schemas)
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
            /// The rule of the text that the patterns of all <paramref name="schemas"/> match, within its length (zod writes several patterns
            /// of one string as an <c>allOf</c>). Null for a string without one, or without one that has a grammar.
            /// </summary>
            private string? VisitPatterns(List<JsonElement> schemas, int min, int max)
            {
                List<string> texts = schemas.Where(schema => schema.TryGetProperty("pattern", out JsonElement pattern) && pattern.ValueKind == JsonValueKind.String)
                    .Select(schema => schema.GetProperty("pattern").GetString()!).Distinct(StringComparer.Ordinal).ToList();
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

            /// <summary>The bounds of a count that keeps those of all <paramref name="schemas"/>; none where nothing does.</summary>
            private static (int Min, int Max) CountsOf(List<JsonElement> schemas, string least, string most)
            {
                int min = 0, max = -1;
                foreach (JsonElement schema in schemas)
                {
                    min = Math.Max(min, ReadInt(schema, least, 0));
                    int one = ReadInt(schema, most, -1);
                    if (one >= 0 && (max < 0 || one < max)) max = one;
                }
                return max >= 0 && min > max ? (0, -1) : (min, max);
            }

            /// <summary>The rule of a number that keeps the bounds of all <paramref name="schemas"/>: an integer exactly, another its sign.</summary>
            private string VisitNumeric(List<JsonElement> schemas, bool integer)
            {
                Int128? least = null, most = null;
                foreach (JsonElement schema in schemas)
                {
                    if (ReadDecimal(schema, "minimum") is decimal minimum) AtLeast((Int128)(integer ? Math.Ceiling(minimum) : Math.Floor(minimum)));
                    if (ReadDecimal(schema, "exclusiveMinimum") is decimal above) AtLeast((Int128)Math.Floor(above) + (integer ? 1 : 0));
                    if (ReadDecimal(schema, "maximum") is decimal maximum) AtMost((Int128)Math.Floor(maximum));
                    if (ReadDecimal(schema, "exclusiveMaximum") is decimal below) AtMost((Int128)Math.Ceiling(below) - 1);
                }
                // Only the sign of what is no integer is expressible without a full range grammar.
                if (!integer || least > most || (least ?? 0) == 0 && most == null)
                    return Primitive((integer ? "integer" : "number") + (least >= 0 ? "-from-0" : ""));

                string name = $"integer_{least}_{most}";   // (no name of the schema's has an underscore here)
                if (!_rules.ContainsKey(name))
                {
                    string body = $"{IntegerRangeGrammar.Build(least, most)} {Primitive("ws")}";
                    Spend(body.Length);
                    _rules[name] = body;
                }
                return name;

                void AtLeast(Int128 bound) => least = least > bound ? least : bound;
                void AtMost(Int128 bound) => most = most < bound ? most : bound;
            }

            private static int ReadInt(JsonElement schema, string key, int fallback) =>
                schema.TryGetProperty(key, out JsonElement e) &&
                e.ValueKind == JsonValueKind.Number && e.TryGetInt32(out int v) ? v : fallback;

            private static decimal? ReadDecimal(JsonElement schema, string key) =>
                schema.TryGetProperty(key, out JsonElement e) &&
                e.ValueKind == JsonValueKind.Number && e.TryGetDecimal(out decimal v) ? v : null;

            /// <summary>Render a JSON value as a GBNF literal matching exactly it: objects and arrays in their compact form.</summary>
            private static string LiteralOf(JsonElement value) => Grammar.Literal(JsonText.Of(value));

            /// <summary>Quote a property name as a JSON string terminal.</summary>
            private static string GbnfPropertyName(string propertyName) =>
                Grammar.Literal(JsonText.Of(propertyName));
        }
    }

    /// <summary>
    /// Emits a GBNF alternation matching exactly the integers within bounds,
    /// where a plain digit rule would let the model emit an out-of-range value
    /// that nothing checks afterwards. An open end has the digits that any
    /// integer has here.
    /// </summary>
    internal static class IntegerRangeGrammar
    {
        private const int MostDigits = 39;

        public static string Build(Int128? least, Int128? most)
        {
            var ways = new List<string>();
            if (least == null || least < 0)
                Add("\"-\" ", most < 0 ? -most.Value : 1, least == null ? null : -least.Value);
            if (most == null || most >= 0)
                Add("", least > 0 ? least.Value : 0, most);
            return $"({string.Join(" | ", ways)})";

            // Those with as many digits as the lowest, those with as many as the highest, and all between.
            void Add(string sign, Int128 low, Int128? high)
            {
                string from = low.ToString(CultureInfo.InvariantCulture), to = high?.ToString(CultureInfo.InvariantCulture) ?? new string('9', MostDigits);
                if (from.Length == to.Length)
                {
                    ways.Add(sign + Digits(from, to));
                    return;
                }
                ways.Add(sign + Digits(from, new string('9', from.Length)));
                if (to.Length - from.Length > 1) ways.Add($"{sign}[1-9] [0-9]{{{from.Length},{to.Length - 2}}}");
                ways.Add(sign + Digits("1" + new string('0', to.Length - 1), to));
            }
        }

        /// <summary>The numbers from <paramref name="low"/> to <paramref name="high"/>, which have the same number of digits.</summary>
        private static string Digits(string low, string high)
        {
            if (low.Length == 0) return "";
            string zeros = new('0', low.Length - 1), nines = new('9', low.Length - 1);
            if (low[1..] == zeros && high[1..] == nines)
                return $"[{low[0]}-{high[0]}]" + (nines.Length > 0 ? $" [0-9]{{{nines.Length}}}" : "");
            if (low[0] == high[0]) return $"\"{low[0]}\" {Digits(low[1..], high[1..])}";
            // Those that begin as the lowest does, those that begin as the highest does, and all between.
            var ways = new List<string> { $"\"{low[0]}\" {Digits(low[1..], nines)}", $"\"{high[0]}\" {Digits(zeros, high[1..])}" };
            if (high[0] - low[0] > 1) ways.Add(Digits((char)(low[0] + 1) + zeros, (char)(high[0] - 1) + nines));
            return $"({string.Join(" | ", ways)})";
        }
    }
}
