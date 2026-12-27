using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Grammar;

namespace InferenceWeb.Tests;

/// <summary>
/// Covers grammar-constrained decoding end to end: the GBNF parser, the
/// pushdown matcher, the JSON Schema compiler, and the token-mask layer that
/// makes it fast.
/// </summary>
public class GrammarConstrainedDecodingTests
{
    // ---- helpers ---------------------------------------------------------

    /// <summary>
    /// A tokenizer whose vocabulary is a fixed set of text pieces, so mask
    /// expectations can be written by hand. Includes multi-character pieces and
    /// a multi-byte character, because those are where a naive implementation
    /// breaks.
    /// </summary>
    private sealed class PieceTokenizer : ITokenizer, ISpecialTokenVocabulary
    {
        private readonly string[] _pieces;
        public PieceTokenizer(params string[] pieces)
        {
            // Index 0 is reserved as EOS so masking has something to re-open.
            _pieces = new[] { "<eos>" }.Concat(pieces).ToArray();
        }
        public string[] Vocab => _pieces;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { 0 };
        public int VocabSize => _pieces.Length;

        /// <summary>
        /// EOS plus anything spelled like a chat-control marker, mirroring what
        /// a real tokenizer reports from its GGUF token types.
        /// </summary>
        public IReadOnlyCollection<int> SpecialTokenIds =>
            Enumerable.Range(0, _pieces.Length)
                      .Where(i => i == 0 || _pieces[i].StartsWith("<|", StringComparison.Ordinal))
                      .ToArray();
        public List<int> Encode(string text, bool addSpecial = true) => new();
        public string Decode(List<int> ids) => string.Concat(ids.Select(i => _pieces[i]));
        public void AppendTokenBytes(int tokenId, List<byte> buffer)
        {
            if (tokenId == 0) return;               // EOS carries no text
            buffer.AddRange(Encoding.UTF8.GetBytes(_pieces[tokenId]));
        }
        public bool IsEos(int tokenId) => tokenId == 0;
        public int LookupToken(string tokenStr) => Array.IndexOf(_pieces, tokenStr);
    }

    /// <summary>Feed text through a grammar; report acceptance and completeness.</summary>
    private static (bool Accepted, bool Complete) Feed(Grammar g, string text)
    {
        var m = new GrammarMatcher(g);
        var state = m.InitialState;
        var partial = PartialUtf8.Empty;
        state = m.AcceptBytes(state, Encoding.UTF8.GetBytes(text), ref partial);
        bool accepted = !state.IsDead && partial.Remaining == 0;
        return (accepted, accepted && state.CanTerminate);
    }

    /// <summary>The grammar of an object whose one property <c>v</c> has <paramref name="schema"/>.</summary>
    private static Grammar WithValue(string schema, string definitions = "{}") => Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"v\":"
        + schema + "},\"required\":[\"v\"],\"additionalProperties\":false,\"definitions\":" + definitions + "}");

    private static bool Allows(GrammarConstraint c, int tokenId)
    {
        ulong[] mask = c.CurrentMask();
        return (mask[tokenId >> 6] & (1UL << (tokenId & 63))) != 0;
    }

    // ---- GBNF parser -----------------------------------------------------

    [Fact]
    public void ParsesLiteralsClassesAndRanges()
    {
        var g = Grammar.Parse("root ::= \"a\" [b-d] [xyz]");
        Assert.True(Feed(g, "acy").Complete);
        Assert.False(Feed(g, "aey").Accepted);
        Assert.False(Feed(g, "acw").Accepted);
    }

    [Fact]
    public void ParsesNegatedCharacterClass()
    {
        var g = Grammar.Parse("root ::= [^abc]");
        Assert.True(Feed(g, "z").Complete);
        Assert.False(Feed(g, "b").Accepted);
    }

    [Theory]
    [InlineData("root ::= \"x\"*", "", true)]
    [InlineData("root ::= \"x\"*", "xxx", true)]
    [InlineData("root ::= \"x\"+", "", false)]
    [InlineData("root ::= \"x\"+", "x", true)]
    [InlineData("root ::= \"x\"?", "", true)]
    [InlineData("root ::= \"x\"?", "xx", false)]
    [InlineData("root ::= \"x\"{2,3}", "x", false)]
    [InlineData("root ::= \"x\"{2,3}", "xx", true)]
    [InlineData("root ::= \"x\"{2,3}", "xxx", true)]
    [InlineData("root ::= \"x\"{2,3}", "xxxx", false)]
    public void HandlesRepetitionOperators(string gbnf, string input, bool complete)
    {
        Assert.Equal(complete, Feed(Grammar.Parse(gbnf), input).Complete);
    }

    [Fact]
    public void RejectsLeftRecursionInsteadOfHanging()
    {
        // Left recursion would make the eager non-terminal expansion loop
        // forever, so it must be refused at parse time with a clear message.
        var ex = Assert.Throws<GrammarParseException>(() =>
            Grammar.Parse("root ::= root \"a\" | \"b\""));
        Assert.Contains("left-recursive", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void RequiresARootRule()
    {
        Assert.Throws<GrammarParseException>(() => Grammar.Parse("other ::= \"a\""));
    }

    // ---- JSON grammar ----------------------------------------------------

    [Theory]
    [InlineData("{}", true)]
    [InlineData("{\"a\": 1}", true)]
    [InlineData("{\"a\": [1, 2, {\"b\": null}]}", true)]
    [InlineData("{\"a\": \"x\\ny\"}", true)]
    // RFC 8259: control characters inside a string MUST be escaped. A raw newline
    // or tab is exactly what a model emits when it pastes source code into a
    // string value, and it made "constrained" output unparseable.
    [InlineData("{\"a\": \"x\ny\"}", false)]
    [InlineData("{\"a\": \"x\ty\"}", false)]
    [InlineData("{\"a\": \"x\u007Fy\"}", false)]
    [InlineData("{\"a\": \"x\\ty\"}", true)]
    [InlineData("{\"a\": -1.5e10}", true)]
    [InlineData("{\"a\": 1,}", false)]
    [InlineData("{a: 1}", false)]
    [InlineData("{'a': 1}", false)]
    [InlineData("{\"a\": 01}", false)]
    public void JsonObjectGrammarMatchesJsonSyntax(string text, bool valid)
    {
        Assert.Equal(valid, Feed(Grammar.JsonObject(), text).Complete);
    }

    [Theory]
    [InlineData("{\"name\": \"x\ny\"}", false)]      // raw newline inside a schema-typed string
    [InlineData("{\"name\": \"x\\ny\"}", true)]
    public void CompiledSchemaStringRejectsRawControlCharacters(string text, bool valid)
    {
        // The exclusion lives in three hand-copied rules; the compiled schema's is
        // the one every tool-call schema actually uses.
        var grammar = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"}},\"required\":[\"name\"]}");
        Assert.Equal(valid, Feed(grammar, text).Complete);
    }

    /// <summary>JSON allows the escape of half a surrogate pair, and no text can hold one: that of a first half goes on to the second.</summary>
    [Theory]
    [InlineData("\\ud83d\\ude00", true)]
    [InlineData("a\\uD83D\\uDE00\\n", true)]
    [InlineData("\\ud7ff\\ue000", true)]
    [InlineData("\\ud83d", false)]
    [InlineData("\\ud83dx", false)]
    [InlineData("\\ud83d\\n", false)]
    [InlineData("\\ud83d\\ud83d\\ude00", false)]
    [InlineData("\\ude00", false)]
    public void AnEscapedCharacter_IsAWholeOne(string text, bool taken)
    {
        string document = "{\"v\": \"" + text + "\"}";
        foreach (Grammar g in new[] { Grammar.JsonObject(), Grammar.FromJsonSchema(null), WithValue("{}"), WithValue("{\"type\":\"string\"}"), WithValue("{\"type\":\"string\",\"minLength\":1}") })
            Assert.Equal(taken, Feed(g, document).Complete);
    }

    [Fact]
    public void JsonGrammarHandlesMultiByteCharacters()
    {
        // The matcher works in code points but tokens arrive as bytes; a
        // multi-byte character must survive being split.
        Assert.True(Feed(Grammar.JsonObject(), "{\"k\": \"héllo 世界 🎉\"}").Complete);
    }

    [Fact]
    public void IncompleteJsonIsAcceptedButNotComplete()
    {
        var (accepted, complete) = Feed(Grammar.JsonObject(), "{\"a\": ");
        Assert.True(accepted);      // still a viable prefix
        Assert.False(complete);     // but generation may not stop here
    }

    // ---- JSON Schema compiler -------------------------------------------

    private const string PersonSchema = """
        {
          "type": "object",
          "properties": {
            "name": { "type": "string" },
            "age":  { "type": "integer" },
            "tags": { "type": "array", "items": { "type": "string" } }
          },
          "required": ["name", "age"]
        }
        """;

    [Theory]
    [InlineData("{\"name\": \"a\", \"age\": 3}", true)]
    [InlineData("{\"name\": \"a\", \"age\": 3, \"tags\": [\"x\"]}", true)]
    [InlineData("{\"name\": \"a\"}", false)]                       // missing required
    [InlineData("{\"age\": 3, \"name\": \"a\"}", false)]           // declared order is fixed
    [InlineData("{\"name\": \"a\", \"age\": \"3\"}", false)]       // wrong type
    [InlineData("{\"name\": \"a\", \"age\": 3, \"x\": 1}", false)] // undeclared property
    public void SchemaCompilerEnforcesShape(string json, bool valid)
    {
        Assert.Equal(valid, Feed(Grammar.FromJsonSchema(PersonSchema), json).Complete);
    }

    [Fact]
    public void SchemaCompilerHandlesEnumAndConst()
    {
        var g = Grammar.FromJsonSchema(
            """{"type":"object","properties":{"c":{"enum":["red","green"]},"k":{"const":7}},"required":["c","k"]}""");
        Assert.True(Feed(g, "{\"c\": \"red\", \"k\": 7}").Complete);
        Assert.False(Feed(g, "{\"c\": \"blue\", \"k\": 7}").Accepted);
        Assert.False(Feed(g, "{\"c\": \"red\", \"k\": 8}").Accepted);
    }

    /// <summary>
    /// The values of an <c>enum</c> and the names of properties are written as they are. .NET's writer puts anything but plain Latin
    /// letters by its number, and that alone was offered: a model that would have said \u6b63 chose among digits.
    /// </summary>
    [Theory]
    [InlineData("\u6b63\u9762", "\"\u6b63\u9762\"")]
    [InlineData("don't", "\"don't\"")]
    [InlineData("R&D <a+b>", "\"R&D <a+b>\"")]
    [InlineData("😀 caf\u00e9", "\"😀 caf\u00e9\"")]
    [InlineData("\"C:\\temp\"\n", "\"\\\"C:\\\\temp\\\"\\n\"")]
    [InlineData("a\u0001\u007f/", "\"a\\u0001\u007f/\"")]
    public void ANameOrAValue_IsWrittenAsItIs(string text, string json)
    {
        string schema = JsonSerializer.Serialize(text);   // (the request may write it by its numbers)
        var value = Grammar.FromJsonSchema("{\"enum\":[\"other\"," + schema + "]}");
        Assert.True(Feed(value, json).Complete);
        Assert.True(Feed(value, "\"other\"").Complete);
        Assert.True(Feed(Grammar.FromJsonSchema("{\"const\":[1.50,{\"a\":" + schema + "}]}"), "[1.50,{\"a\":" + json + "}]").Complete);
        var name = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{" + schema + ":{\"type\":\"integer\"}},\"required\":[" + schema + "],\"additionalProperties\":false}");
        Assert.True(Feed(name, "{" + json + ": 1}").Complete);
        Assert.Equal(text, JsonDocument.Parse(json).RootElement.GetString());
    }

    /// <summary>Of a rule of several alternatives the root is one like any other: its first was the only one that a text could begin.</summary>
    [Fact]
    public void TheRoot_HasAllOfItsAlternatives()
    {
        var g = Grammar.Parse("root ::= \"a\" x | \"b\" | x \"c\" | \"\"\nx ::= \"d\" | \"e\"");
        foreach (string text in new[] { "ad", "ae", "b", "dc", "ec", "" }) Assert.True(Feed(g, text).Complete, text);
        foreach (string text in new[] { "a", "d", "bc", "c" }) Assert.False(Feed(g, text).Complete, text);
        var either = Grammar.FromJsonSchema("{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"string\"},{\"type\":\"null\"}]}");
        foreach (string text in new[] { "7", "\"seven\"", "null" }) Assert.True(Feed(either, text).Complete, text);
        Assert.False(Feed(either, "true").Accepted);
    }

    /// <summary>A reply is an object, whatever else the schema of the document allows: any other is refused at its end.</summary>
    [Theory]
    [InlineData("[\"object\",\"null\"]")]
    [InlineData("[\"null\",\"object\"]")]
    public void ADocumentThatMayBeNull_IsWrittenAsAnObject(string types)
    {
        string schema = "{\"type\":" + types + ",\"properties\":{\"x\":{\"type\":" + types + ",\"properties\":{},\"required\":[],\"additionalProperties\":false}},\"required\":[\"x\"],\"additionalProperties\":false}";
        StructuredOutputSchemaValidationResult validation = StructuredOutputValidator.ValidateSchema(StructuredOutputFormat.JsonSchema("s", schema));
        Assert.True(validation.IsValid, validation.ErrorMessage);
        var g = Grammar.FromJsonSchema(schema);
        Assert.False(Feed(g, "null").Accepted);
        Assert.True(Feed(g, "{\"x\": null}").Complete);
        Assert.True(Feed(g, "{\"x\": {}}").Complete);
    }

    /// <summary>So it is where the root refers to a definition, or lists its values.</summary>
    [Theory]
    [InlineData("""{"$ref":"#/$defs/r","$defs":{"r":{"type":["object","null"],"properties":{"x":{"type":"null"}},"required":["x"],"additionalProperties":false}}}""")]
    [InlineData("""{"$ref":"#/$defs/r","$defs":{"r":{"anyOf":[{"$ref":"#/$defs/o"},{"type":"null"}]},"o":{"type":"object","properties":{"x":{"type":"null"}},"required":["x"],"additionalProperties":false}}}""")]
    [InlineData("""{"type":["object","null"],"enum":[null,{"x":null}],"properties":{"x":{"type":"null"}},"required":["x"],"additionalProperties":false}""")]
    public void WhateverTheRootAllows_AnObjectIsWritten(string schema)
    {
        var g = Grammar.FromJsonSchema(schema);
        Assert.False(Feed(g, "null").Accepted);
        Assert.True(Feed(g, "{\"x\":null}").Complete);
    }

    [Fact]
    public void SchemaCompilerHandlesRecursiveRefs()
    {
        var g = Grammar.FromJsonSchema("""
            {
              "$defs": { "node": { "type": "object",
                  "properties": { "v": {"type":"integer"}, "next": {"$ref":"#/$defs/node"} },
                  "required": ["v"] } },
              "$ref": "#/$defs/node"
            }
            """);
        Assert.True(Feed(g, "{\"v\":1}").Complete);
        Assert.True(Feed(g, "{\"v\":1,\"next\":{\"v\":2,\"next\":{\"v\":3}}}").Complete);
    }

    [Fact]
    public void SchemaCompilerHandlesAnyOf()
    {
        var g = Grammar.FromJsonSchema(
            """{"type":"object","properties":{"v":{"anyOf":[{"type":"integer"},{"type":"string"}]}},"required":["v"]}""");
        Assert.True(Feed(g, "{\"v\": 5}").Complete);
        Assert.True(Feed(g, "{\"v\": \"five\"}").Complete);
        Assert.False(Feed(g, "{\"v\": true}").Accepted);
    }

    /// <summary>
    /// <c>oneOf</c> and <c>allOf</c> beside an object's own properties narrow them, and the validator of the reply reads the
    /// properties alone: the grammar must not be made of the combinator in their place, or every document it lets through is refused.
    /// </summary>
    [Theory]
    [InlineData("oneOf", "[{\"type\":\"object\",\"properties\":{\"c\":{\"type\":\"integer\"}},\"required\":[\"c\"],\"additionalProperties\":false}]")]
    [InlineData("allOf", "[{\"type\":\"object\",\"properties\":{\"c\":{\"type\":\"integer\"}},\"required\":[\"c\"],\"additionalProperties\":false}]")]
    [InlineData("oneOf", "[{\"required\":[\"a\"]},{\"required\":[\"b\"]}]")]
    [InlineData("allOf", "[{\"required\":[\"a\"]}]")]
    public void ACombinatorBesideProperties_DoesNotReplaceThem(string combinator, string members)
    {
        var g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},"
            + "\"b\":{\"type\":\"string\"}},\"required\":[\"a\",\"b\"],\"additionalProperties\":false,\"" + combinator + "\":" + members
            + "}},\"required\":[\"x\"],\"additionalProperties\":false}");
        Assert.True(Feed(g, "{\"x\": {\"a\": 1, \"b\": \"x\"}}").Complete);
        Assert.False(Feed(g, "{\"x\": {\"c\": 1}}").Accepted);
    }

    /// <summary>Of an <c>anyOf</c> the validator of the reply takes a variant and passes over the properties beside it, closed ones too: so
    /// does the grammar.</summary>
    [Theory]
    [InlineData("""{"kind":"text","value":"a"}""", true)]
    [InlineData("""{"kind":"count","value":3}""", true)]
    [InlineData("""{"kind":"text","value":3}""", false)]
    [InlineData("""{"kind":"other","value":3}""", false)]
    public void AnAnyOfBesideClosedProperties_IsTheObject(string document, bool taken)
    {
        static string Closed(string kind, string value) => "\"type\":\"object\",\"properties\":{\"kind\":{\"type\":\"string\"" + kind + "},\"value\":{\"type\":"
            + value + "}},\"required\":[\"kind\",\"value\"],\"additionalProperties\":false";
        Grammar g = WithValue("{" + Closed("", "[\"string\",\"integer\"]") + ",\"anyOf\":[{" + Closed(",\"const\":\"text\"", "\"string\"") + "},{"
            + Closed(",\"const\":\"count\"", "\"integer\"") + "}]}");
        Assert.Equal(taken, Feed(g, "{\"v\":" + document + "}").Complete);
    }

    private const string Animals = """
        {"Animal":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]},
         "Dog":{"allOf":[{"$ref":"#/definitions/Animal"},{"type":"object","properties":{"breed":{"type":"string"}},"required":["breed"]}]}}
        """;

    /// <summary>
    /// An object that several schemas describe together has the properties of all of them, each once and as all of them describe it. Of what
    /// extends an extension those of the first were missing, beside a base those of an <c>anyOf</c>, and a property that two of them name was
    /// written twice.
    /// </summary>
    [Theory]
    [InlineData("""{"allOf":[{"$ref":"#/definitions/Dog"},{"type":"object","properties":{"owner":{"type":"string"}},"required":["owner"]}]}""",
        """{"name":"Rex","breed":"Lab","owner":"Ann"}""", """{"owner":"Ann"}""")]
    [InlineData("""{"allOf":[{"$ref":"#/definitions/Animal"},{"anyOf":[{"type":"object","properties":{"wings":{"type":"integer"}},"required":["wings"]},{"type":"object","properties":{"legs":{"type":"integer"}},"required":["legs"]}]}]}""",
        """{"name":"Rex","legs":4}""", """{"name":"Rex"}""")]
    [InlineData("""{"allOf":[{"$ref":"#/definitions/Dog"},{"type":"object","properties":{"breed":{"const":"Lab"}},"required":["breed"]}]}""",
        """{"name":"Rex","breed":"Lab"}""", """{"name":"Rex","breed":"Pug"}""")]
    [InlineData("""{"allOf":[{"type":"object","properties":{"breed":{"const":"Lab"}},"required":["breed"]},{"$ref":"#/definitions/Dog"}]}""",
        """{"breed":"Lab","name":"Rex"}""", """{"breed":"Pug","name":"Rex"}""")]
    [InlineData("""{"allOf":[{"$ref":"#/definitions/Animal"},{"type":"object","properties":{"name":{"type":"string","enum":["Rex","Ann"]}}},{"type":"object","properties":{"name":{"enum":["Ann","Bob"]}}}]}""",
        """{"name":"Ann"}""", """{"name":"Rex"}""")]
    [InlineData("""{"allOf":[{"$ref":"#/definitions/Dog"},{"type":"object","properties":{"breed":{"const":"Lab"}},"required":["breed"]}]}""",
        """{"name":"Rex","breed":"Lab"}""", """{"name":"Rex","breed":"Lab","breed":"Lab"}""")]
    [InlineData("""{"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"oneOf":[{"properties":{"wings":{"type":"integer"}},"required":["wings"]},{"properties":{"legs":{"type":"integer"}},"required":["legs"]}]}""",
        """{"name":"Rex","wings":2}""", """{"wings":2}""")]
    public void SeveralDescriptionsOfOneObject_HoldTogether(string schema, string taken, string refused)
    {
        Grammar g = WithValue(schema, Animals);
        Assert.True(Feed(g, "{\"v\":" + taken + "}").Complete);
        Assert.False(Feed(g, "{\"v\":" + refused + "}").Complete);
    }

    /// <summary>What several schemas say of a value that is no object holds together as far as a grammar can say it: the values that are in
    /// all lists, the types that all allow, and besides what the one says that says the most.</summary>
    [Theory]
    [InlineData("""{"allOf":[{"enum":["a","b"]},{"enum":["b","c"]}]}""", "\"b\"", "\"a\"")]
    [InlineData("""{"allOf":[{"enum":["a","b"]},{"enum":["b","c"]}]}""", "\"b\"", "\"c\"")]
    [InlineData("""{"allOf":[{"type":["string","integer"]},{"type":["integer","null"]}]}""", "3", "\"a\"")]
    [InlineData("""{"allOf":[{"type":["string","integer"]},{"type":["integer","null"]}]}""", "3", "null")]
    [InlineData("""{"allOf":[{"description":"a code","type":"string"},{"maxLength":3}]}""", "\"abc\"", "\"abcd\"")]
    [InlineData("""{"allOf":[{"description":"a code","type":"string"},{"maxLength":3}]}""", "\"abc\"", "[1]")]
    public void SeveralDescriptionsOfOneValue_HoldTogether(string schema, string taken, string refused)
    {
        Grammar g = WithValue(schema);
        Assert.True(Feed(g, "{\"v\":" + taken + "}").Complete);
        Assert.False(Feed(g, "{\"v\":" + refused + "}").Complete);
    }

    /// <summary>A type holds for the parts of its schema, which seldom name one: of a string that has one of two patterns any value was
    /// taken.</summary>
    [Theory]
    [InlineData("""{"type":"string","anyOf":[{"pattern":"^a"},{"pattern":"^b"}]}""", "\"bc\"", "5")]
    [InlineData("""{"type":"string","anyOf":[{"pattern":"^a"},{"pattern":"^b"}]}""", "\"ab\"", "\"c\"")]
    [InlineData("""{"type":"string","allOf":[{"minLength":3},{"pattern":"^a"}]}""", "\"abc\"", "{\"x\":1}")]
    [InlineData("""{"type":["string","null"],"oneOf":[{"maxLength":2},{"pattern":"^abc$"}]}""", "null", "7")]
    [InlineData("""{"type":"integer","anyOf":[{"minimum":0,"maximum":3},{"type":"number","minimum":10,"maximum":12}]}""", "11", "2.5")]
    [InlineData("""{"type":["string","null"],"anyOf":[{"type":"integer"},{"type":"string","maxLength":2},{"type":"null"}]}""", "null", "7")]
    public void AType_HoldsForThePartsOfItsSchema(string schema, string taken, string refused)
    {
        Grammar g = WithValue(schema);
        Assert.True(Feed(g, "{\"v\":" + taken + "}").Complete);
        Assert.False(Feed(g, "{\"v\":" + refused + "}").Complete);
    }

    /// <summary>
    /// A number has the digits that it needs, those of a 128-bit integer and of a decimal: after 16 a longer one was ended, and the reply
    /// went on as if that were the number. One that would never end is still ended.
    /// </summary>
    [Theory]
    [InlineData("integer", "1234567890123456789", true)]
    [InlineData("integer", "-9223372036854775808", true)]
    [InlineData("integer", "340282366920938463463374607431768211455", true)]
    [InlineData("integer", "1000000000000000000000000000000000000000", false)]
    [InlineData("integer", "012", false)]
    [InlineData("integer", "1.5", false)]
    [InlineData("number", "1234567890123456789.25", true)]
    [InlineData("number", "-0.1234567890123456789012345678", true)]
    [InlineData("number", "0.12345678901234567890123456789", false)]
    [InlineData("number", "1.5e-300", true)]
    [InlineData("number", "1e1000", false)]
    public void ANumber_KeepsItsDigits(string type, string number, bool taken)
    {
        string document = "{\"v\":" + number + "}";
        Assert.Equal(taken, Feed(WithValue("{\"type\":\"" + type + "\"}"), document).Complete);
        Assert.Equal(taken && number[0] != '-', Feed(WithValue("{\"type\":\"" + type + "\",\"minimum\":0}"), document).Complete);
        if (type == "number")
            foreach (Grammar any in new[] { Grammar.JsonObject(), Grammar.FromJsonSchema(null), WithValue("{}") })
                Assert.Equal(taken, Feed(any, document).Complete);
    }

    /// <summary>A bound of an integer may lie between two of them.</summary>
    [Theory]
    [InlineData("\"minimum\":0.5,\"maximum\":3.5", 1, 3)]
    [InlineData("\"exclusiveMinimum\":0,\"exclusiveMaximum\":3.5", 1, 3)]
    [InlineData("\"exclusiveMinimum\":0,\"exclusiveMaximum\":4", 1, 3)]
    [InlineData("\"minimum\":-1.5,\"maximum\":-0.5", -1, -1)]
    [InlineData("\"exclusiveMinimum\":2.5,\"exclusiveMaximum\":5.5", 3, 5)]
    public void ABoundOfAnInteger_NeedNotBeOne(string bounds, int first, int last)
    {
        Grammar g = WithValue("{\"type\":\"integer\"," + bounds + "}");
        for (int n = -6; n <= 6; n++)
            Assert.Equal(n >= first && n <= last, Feed(g, "{\"v\":" + n + "}").Complete);
    }

    /// <summary>
    /// The times that .NET, Python and Go write have seven, six and nine digits after the second: with more than six the grammar had the
    /// model leave some out.
    /// </summary>
    [Theory]
    [InlineData("date-time", "2026-12-27T09:30:00.1234567Z", true)]
    [InlineData("date-time", "2026-12-27T09:30:00.123456789+01:00", true)]
    [InlineData("date-time", "2026-12-27T09:30:00.1234567890Z", false)]
    [InlineData("time", "09:30:00.123456789", true)]
    public void ATime_KeepsItsDigits(string format, string time, bool taken) =>
        Assert.Equal(taken, Feed(WithValue("{\"type\":\"string\",\"format\":\"" + format + "\"}"), "{\"v\":\"" + time + "\"}").Complete);

    /// <summary>Any of the optional properties may be there, in the order of the schema and behind the required ones: after the first that was
    /// left out no other could follow.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnyOfTheOptionalProperties_MayBeThere(bool oneIsRequired)
    {
        string[] names = oneIsRequired ? ["b", "a", "c", "d"] : ["a", "b", "c", "d"];
        Grammar g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"integer\"},\"c\":{\"type\":\"integer\"},"
            + "\"d\":{\"type\":\"integer\"}},\"required\":[" + (oneIsRequired ? "\"b\"" : "") + "],\"additionalProperties\":false}");
        for (int set = 0; set < 16; set++)
        {
            string[] some = names.Where((_, i) => (set >> i & 1) != 0).ToArray();
            string Document(IEnumerable<string> of) => "{" + string.Join(",", of.Select(name => $"\"{name}\":1")) + "}";
            Assert.Equal(!oneIsRequired || some.Contains("b"), Feed(g, Document(some)).Complete);
            if (some.Length > 1) Assert.False(Feed(g, Document(some.AsEnumerable().Reverse())).Complete);
        }
    }

    /// <summary>
    /// Of an <c>enum</c> the grammar offers the values its <c>type</c> allows: a nullable string of an OpenAPI schema lists null
    /// beside a type that rules it out, and a reply that chose it was no document of the schema. Where the type rules out every value the
    /// list alone is kept, since a grammar must offer something.
    /// </summary>
    [Theory]
    [InlineData("\"string\"", "\"a\"", true)]
    [InlineData("\"string\"", "null", false)]
    [InlineData("\"string\"", "3", false)]
    [InlineData("[\"string\",\"null\"]", "null", true)]
    [InlineData("[\"string\",\"null\"]", "3", false)]
    [InlineData("\"integer\"", "3", true)]
    [InlineData("\"integer\"", "2.5", false)]
    [InlineData("\"number\"", "2.5", true)]
    [InlineData("\"boolean\"", "\"a\"", true)]
    public void AnEnumOffersWhatItsTypeAllows(string type, string value, bool offered)
    {
        var g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"x\":{\"type\":" + type
            + ",\"enum\":[\"a\",null,3,2.5]}},\"required\":[\"x\"],\"additionalProperties\":false}");
        Assert.Equal(offered, Feed(g, "{\"x\": " + value + "}").Complete);
    }

    [Fact]
    public void SchemaCompilerBoundsIntegerRanges()
    {
        var g = Grammar.FromJsonSchema(
            """{"type":"object","properties":{"n":{"type":"integer","minimum":1,"maximum":5}},"required":["n"]}""");
        Assert.True(Feed(g, "{\"n\": 1}").Complete);
        Assert.True(Feed(g, "{\"n\": 5}").Complete);
        Assert.False(Feed(g, "{\"n\": 6}").Accepted);
        Assert.False(Feed(g, "{\"n\": 0}").Accepted);
    }

    [Fact]
    public void SchemaCompilerAppliesStringPatterns()
    {
        var g = Grammar.FromJsonSchema(
            """{"type":"object","properties":{"id":{"type":"string","pattern":"^[A-Z]{2}-[0-9]+$"}},"required":["id"]}""");
        Assert.True(Feed(g, "{\"id\": \"AB-9\"}").Complete);
        Assert.True(Feed(g, "{\"id\": \"AB-1234\"}").Complete);
        Assert.False(Feed(g, "{\"id\": \"ab-9\"}").Accepted);
        Assert.False(Feed(g, "{\"id\": \"ABC-9\"}").Accepted);
    }

    /// <summary>
    /// Inside a character class a dash and a caret are written with a backslash: by the formats with a time zone, and for each pattern that
    /// has one there. The parser knew neither, and one such string left its whole schema without a grammar.
    /// </summary>
    [Theory]
    [InlineData("\"format\":\"date-time\"", "2026-12-27T08:15:30.25+01:00", "2026-12-27 08:15:30Z")]
    [InlineData("\"format\":\"date-time\"", "2026-12-27T08:15:30-08:00", "2026-12-27T08:15:30^08:00")]
    [InlineData("\"format\":\"time\"", "08:15:30-05:00", "08:15")]
    [InlineData("\"format\":\"time\"", "08:15:30", "8:15:30")]
    [InlineData("\"format\":\"date\"", "2026-12-27", "27.12.2026")]
    [InlineData("\"format\":\"uuid\"", "0f8fad5b-d9cb-469f-a165-70867728950e", "0f8fad5bd9cb469fa16570867728950e")]
    [InlineData("\"pattern\":\"^[a-z0-9-]+$\"", "a-row-of-4", "a_row")]
    [InlineData("\"pattern\":\"^[\\\\w.-]+@[\\\\w-]+\\\\.[a-z]{2,}$\"", "a.b-c@d-e.org", "a^b@d.org")]
    [InlineData("\"pattern\":\"^[a\\\\-c]{3}$\"", "a-c", "abc")]
    [InlineData("\"pattern\":\"^[+^]x$\"", "^x", "-x")]
    public void AClassWithADashOrACaret_KeepsTheGrammarOfItsSchema(string keyword, string good, string bad)
    {
        var g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"},\"s\":{\"type\":\"string\"," + keyword
            + "}},\"required\":[\"n\",\"s\"],\"additionalProperties\":false}");
        Assert.True(Feed(g, "{\"n\": 1, \"s\": \"" + good + "\"}").Complete);
        Assert.False(Feed(g, "{\"n\": 1, \"s\": \"" + bad + "\"}").Complete);
        Assert.False(Feed(g, "{\"n\": \"1\"").Accepted);
    }

    /// <summary>
    /// Every copy of a counted part is a rule of the grammar. The highest count that a schema may have, which some programs write for "no
    /// limit", took all of the machine's memory: a maximum that no reply comes near is none, and a minimum ends where no reply does.
    /// </summary>
    [Theory]
    [InlineData("\"type\":\"string\",\"minLength\":1,\"maxLength\":2147483647", "\"a\"", "\"\"")]
    [InlineData("\"type\":\"string\",\"pattern\":\"^.{1,2147483647}$\"", "\"a\"", "\"\"")]
    [InlineData("\"type\":\"string\",\"pattern\":\"^a\",\"maxLength\":2147483647", "\"ab\"", "\"b\"")]
    [InlineData("\"type\":\"array\",\"items\":{\"type\":\"null\"},\"minItems\":1,\"maxItems\":2147483647", "[null, null]", "[]")]
    [InlineData("\"type\":\"string\",\"minLength\":2147483647", null, "\"a\"")]
    [InlineData("\"type\":\"array\",\"minItems\":2147483647", null, "[1]")]
    [InlineData("\"type\":\"integer\",\"minimum\":9223372036854775807,\"maximum\":9223372036854775807", "9223372036854775807", "7")]
    [InlineData("\"type\":\"integer\",\"minimum\":-9223372036854775808,\"maximum\":-9223372036854774000", "-9223372036854775000", "\"7\"")]
    public void TheHighestCounts_HaveAGrammar(string keywords, string? good, string bad)
    {
        var g = Grammar.FromJsonSchema("{" + keywords + "}");
        Assert.InRange(g.ElementCount, 1, 1_000_000);
        if (good != null) Assert.True(Feed(g, good).Complete);
        Assert.False(Feed(g, bad).Complete);
    }

    /// <summary>Nor do many counts together, or those of a grammar that a request brings.</summary>
    [Fact]
    public void CountsBeyondWhatAGrammarHolds_AreRefusedOrLeftOut()
    {
        var g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{"
            + string.Join(",", Enumerable.Range(0, 200).Select(i => $"\"p{i}\":{{\"type\":\"string\",\"maxLength\":{90_000 + i}}}")) + "}}");
        Assert.InRange(g.RuleCount, 1, 1_000_000);
        Assert.Throws<GrammarParseException>(() => Grammar.Parse("root ::= [a-z]{1,2000000000}"));
        Assert.Throws<GrammarParseException>(() => Grammar.Parse("root ::= [a-z]{99999999999}"));
        Assert.Throws<GrammarParseException>(() => Grammar.Parse("root ::= " + string.Join(" ", Enumerable.Repeat("[a-z]{0,90000}", 30))));
    }

    /// <summary>Long texts may use up what the counts of a schema have together. A short list behind them is still a short list, and a short
    /// pattern is held.</summary>
    [Fact]
    public void AShortList_KeepsItsLengthBehindLongTexts()
    {
        const int Texts = 8;
        var g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{"
            + string.Concat(Enumerable.Range(0, Texts).Select(i => $"\"t{i}\":{{\"type\":\"string\",\"maxLength\":100000}},"))
            + "\"list\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":3},\"code\":{\"type\":\"string\",\"pattern\":\"^[A-Z]{3}$\"}},\"required\":["
            + string.Concat(Enumerable.Range(0, Texts).Select(i => $"\"t{i}\",")) + "\"list\",\"code\"],\"additionalProperties\":false}");
        Assert.InRange(g.ElementCount, 1, 3_000_000);
        string texts = "{" + string.Concat(Enumerable.Range(0, Texts).Select(i => $"\"t{i}\": \"a\", "));
        Assert.True(Feed(g, texts + "\"list\": [1, 2, 3], \"code\": \"ABC\"}").Complete);
        Assert.False(Feed(g, texts + "\"list\": [1, 2, 3, 4").Accepted);
        Assert.False(Feed(g, texts + "\"list\": []").Accepted);
        Assert.False(Feed(g, texts + "\"list\": [1], \"code\": \"AB\"").Accepted);
    }

    /// <summary>A definition may have the name of one of the grammar's own rules, which took its place wherever the schema has any value,
    /// any string and so on.</summary>
    [Theory]
    [InlineData("Value")]
    [InlineData("String")]
    [InlineData("Number")]
    [InlineData("null")]
    [InlineData("Char")]
    [InlineData("ws")]
    [InlineData("Object-any")]
    [InlineData("array_any")]
    [InlineData("root")]
    [InlineData("def-x")]
    public void ADefinition_MayHaveTheNameOfARule(string name)
    {
        var g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"any\":{},\"d\":{\"$ref\":\"#/$defs/" + name + "\"},\"n\":{\"type\":\"number\"},"
            + "\"s\":{\"type\":\"string\"},\"e\":{\"$ref\":\"#/$defs/x\"},\"z\":{\"type\":\"null\"}},\"required\":[\"any\",\"d\",\"n\",\"s\",\"e\",\"z\"],"
            + "\"additionalProperties\":false,\"$defs\":{\"" + name + "\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":3},\"x\":{\"type\":\"boolean\"}}}");
        const string Any = "{\"any\": {\"a\": [1.5, \"b\", null, {}]}, \"d\": ";
        const string Rest = ", \"n\": 2.5, \"s\": \"text\", \"e\": true, \"z\": null}";
        Assert.True(Feed(g, Any + "2" + Rest).Complete);
        Assert.False(Feed(g, Any + "4").Accepted);
        Assert.False(Feed(g, Any + "\"").Accepted);
    }

    /// <summary>The digits of a number are copies, too. All numbers of a schema share those of one: thousands of them beside the highest
    /// counts came to more than the parser of the grammar reads.</summary>
    [Fact]
    public void ManyNumbersBesideTheHighestCounts_HaveAGrammar()
    {
        IEnumerable<string> properties = Enumerable.Range(0, 5).Select(i => $"\"text{i}\":{{\"type\":\"string\",\"maxLength\":100000}}")
            .Concat(Enumerable.Range(0, 400).Select(i => $"\"word{i}\":{{\"type\":\"string\",\"maxLength\":1000}}"))
            .Concat(Enumerable.Range(0, 4000).Select(i => $"\"n{i}\":{{\"type\":\"{(i % 2 == 0 ? "number" : "integer")}\"}}"));
        Grammar g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{" + string.Join(",", properties) + "},\"required\":[],\"additionalProperties\":false}");
        Assert.True(Feed(g, "{\"word7\":\"a\",\"n0\":-1.5e3,\"n3999\":12}").Complete);
        Assert.False(Feed(g, "{\"n3999\":1.").Accepted);
    }

    /// <summary>
    /// Definitions that name each other in every property several times over have more to write than any machine: such a schema has no
    /// grammar, and says so at once. A few levels of them have one, with each property once.
    /// </summary>
    [Theory]
    [InlineData(3, true)]
    [InlineData(9, false)]
    public void DefinitionsThatMultiply_HaveAGrammarWithinBounds(int levels, bool compiles)
    {
        static string List(int count, Func<int, string> one) => string.Join(",", Enumerable.Range(0, count).Select(one));
        string Together(int level) => "{\"allOf\":[" + List(5, _ => $"{{\"$ref\":\"#/definitions/d{level}\"}}") + "]}";
        string definitions = "{" + List(levels, level => $"\"d{level}\":{{\"type\":\"object\",\"properties\":{{"
            + List(5, i => $"\"p{i}\":{(level == levels - 1 ? "{\"type\":\"null\"}" : Together(level + 1))}")
            + "},\"required\":[" + List(5, i => $"\"p{i}\"") + "]}") + "}";
        if (!compiles)
        {
            Assert.Contains("too large for a grammar", Assert.Throws<GrammarParseException>(() => WithValue(Together(0), definitions)).Message);
            return;
        }
        string Value(int level) => level == levels ? "null" : "{" + List(5, i => $"\"p{i}\":" + Value(level + 1)) + "}";
        Assert.True(Feed(WithValue(Together(0), definitions), "{\"v\":" + Value(0) + "}").Complete);
    }

    /// <summary>The name of a rule holds those of the properties that it lies in. A name as long as a schema may be, above thousands of
    /// others, was written once for each of them: 900 million characters.</summary>
    [Fact]
    public void ALongNameAboveManyProperties_IsNotWrittenForEachOfThem()
    {
        string name = new('x', 90_000);
        Grammar g = WithValue("{\"type\":\"object\",\"properties\":{\"" + name + "\":{\"type\":\"object\",\"properties\":{"
            + string.Join(",", Enumerable.Range(0, 2000).Select(i => $"\"p{i}\":{{\"enum\":[{i}]}}")) + "},\"required\":[]}},\"required\":[\"" + name + "\"]}");
        Assert.True(Feed(g, "{\"v\":{\"" + name + "\":{\"p3\":3,\"p1999\":1999}}}").Complete);
        Assert.False(Feed(g, "{\"v\":{\"" + name + "\":{\"p3\":4").Accepted);
    }

    /// <summary>Names of definitions that differ only in what a rule's name cannot have are two rules.</summary>
    [Fact]
    public void DefinitionsWhoseNamesLookAlike_StayTwo()
    {
        var g = Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"a\":{\"$ref\":\"#/$defs/My Item\"},\"b\":{\"$ref\":\"#/$defs/my_item\"},"
            + "\"c\":{\"$ref\":\"#/$defs/My Item\"}},\"required\":[\"a\",\"b\",\"c\"],\"additionalProperties\":false,"
            + "\"$defs\":{\"My Item\":{\"type\":\"integer\"},\"my_item\":{\"type\":\"boolean\"}}}");
        Assert.True(Feed(g, "{\"a\": 1, \"b\": true, \"c\": 2}").Complete);
        Assert.False(Feed(g, "{\"a\": true").Accepted);
        Assert.False(Feed(g, "{\"a\": 1, \"b\": 1").Accepted);
    }

    /// <summary>A text that a grammar takes in several ways stands once at each place of it: here every character doubled the ways.</summary>
    [Fact]
    public void AnAmbiguousGrammar_HasEachPlaceOnce()
    {
        var matcher = new GrammarMatcher(Grammar.Parse("root ::= (x | y)*\nx ::= \"a\"\ny ::= \"a\" | \"b\""));
        GrammarState state = matcher.InitialState;
        for (int i = 0; i < 16; i++) state = matcher.AcceptCodePoint(state, 'a');
        Assert.InRange(state.Stacks.Tops.Length, 1, 4);
        Assert.True(state.CanTerminate);
    }

    /// <summary>
    /// The two kinds of node of an expression both begin with their left side, which is a node again: which of the two it is shows only
    /// behind it. The ways to read what lies open doubled at each level, to 16,000 at fourteen; they share what they have in common, and a
    /// level costs the same however deep it lies.
    /// </summary>
    [Fact]
    public void AlternativesThatBeginAlike_CostTheSameAtEachLevel()
    {
        static string Node(string op) => "{\"type\":\"object\",\"properties\":{\"left\":{\"anyOf\":[{\"$ref\":\"#/definitions/node\"},{\"type\":\"integer\"}]},"
            + "\"op\":{\"const\":\"" + op + "\"},\"right\":{\"type\":\"integer\"}},\"required\":[\"left\",\"op\",\"right\"],\"additionalProperties\":false}";
        var matcher = new GrammarMatcher(WithValue("{\"$ref\":\"#/definitions/node\"}", "{\"node\":{\"anyOf\":[" + Node("+") + "," + Node("-") + "]}}"));
        GrammarState state = matcher.InitialState;
        void Follow(string text)
        {
            foreach (char c in text)
            {
                state = matcher.AcceptCodePoint(state, c);
                Assert.InRange(state.Size, 1, 4_000);
            }
        }
        Follow("{\"v\":");
        for (int level = 0; level < 300; level++) Follow("{\"left\":");
        Follow("1");
        for (int level = 0; level < 300; level++) Follow(",\"op\":\"" + "+-"[level % 2] + "\",\"right\":2}");
        Assert.False(state.IsDead);
        Assert.False(state.CanTerminate);
        Follow("}");
        Assert.True(state.CanTerminate);
    }

    /// <summary>Two ways to read a text may differ in every level that lies open, thousands of them: they are put together, and compared,
    /// without a call for each on the stack.</summary>
    [Fact]
    public void WaysThatDifferInEveryLevel_NeedNoStackOfTheirOwn()
    {
        const int Levels = 3_000;
        var matcher = new GrammarMatcher(Grammar.Parse("root ::= s | t\ns ::= \"(\" s \")\" | \"(\" u\nt ::= \"(\" t \"]\" | \"(\" u\nu ::= \"(\" u | \"a\""));
        GrammarState? first = null, second = null;
        bool same = false;
        var thread = new Thread(() =>
        {
            GrammarState Follow() => Enumerable.Repeat('(', Levels).Aggregate(matcher.InitialState, (state, c) => matcher.AcceptCodePoint(state, c));
            (first, second) = (Follow(), Follow());
            same = first.Equals(second);
        }, maxStackSize: 1 << 18);
        thread.Start();
        thread.Join();
        Assert.True(same);
        Assert.NotSame(first, second);
        // (The levels made for a state count as its own, which is what the memory of the masks is kept within.)
        Assert.InRange(first!.Size, 100L * Levels, 1_000L * Levels);
        GrammarState ended = matcher.AcceptCodePoint(first!, 'a');
        Assert.True(ended.CanTerminate);
        foreach (char close in ")]")
        {
            GrammarState state = ended;
            for (int level = 0; level < Levels - 1; level++) state = matcher.AcceptCodePoint(state, close);
            Assert.True(state.CanTerminate);
            Assert.True(matcher.AcceptCodePoint(state, close).IsDead);
        }
        Assert.True(matcher.AcceptCodePoint(matcher.AcceptCodePoint(ended, ')'), ']').IsDead);
    }

    /// <summary>Two texts that leave the same open are at one state, whatever they said before: its mask and its transitions are made once.</summary>
    [Fact]
    public void TextsThatLeaveTheSameOpen_ReachOneState()
    {
        var cache = new GrammarMaskCache(Grammar.JsonObject(), GrammarTokenVocabulary.ForTokenizer(new PieceTokenizer("a", "{")));
        GrammarState At(string text) => text.Aggregate(cache.InitialState, (state, c) => cache.Advance(state, c));
        GrammarState state = At("{\"a\":[{\"b\":1},[");
        foreach (string other in new[] { "{\"cc\":[[],[", "{ \"d\" : [ 1, {\"e\":[2]},\"f\", [" }) Assert.Same(state, At(other));
        foreach (string other in new[] { "{\"a\":[", "{\"a\":[[[", "{\"a\":[{\"b\":[", "{\"a\":[{\"b\":1},[1" })
        {
            Assert.NotEqual(state, At(other));
            Assert.False(At(other).IsDead);
        }
        // (States are found by their hash, which is of all that lies open: of what comes next alone, those of a list at any depth would have one.)
        Assert.InRange(Enumerable.Range(1, 200).Select(depth => At("{\"a\":" + new string('[', depth)).GetHashCode()).Distinct().Count(), 190, 200);
    }

    /// <summary>The texts of small grammars, as found by writing out their rules: those the matcher takes to their end, and no others.</summary>
    [Fact]
    public void AMatcher_TakesWhatTheRulesOfItsGrammarWrite()
    {
        const int Longest = 5;
        var random = new Random(11);
        var texts = new List<string> { "" };
        for (int i = 0; texts[i].Length < Longest; i++) texts.AddRange([texts[i] + "a", texts[i] + "b"]);
        int grammars = 0, rich = 0;
        for (int n = 0; n < 4000; n++)
        {
            // rules, of alternatives, of items: letters and rules
            var rules = new List<List<List<string>>>();
            int count = random.Next(1, 5);
            for (int rule = 0; rule < count; rule++)
                rules.Add(Enumerable.Range(0, random.Next(1, 4)).Select(_ => Enumerable.Range(0, random.Next(0, 5))
                    .Select(_ => random.Next(2) == 0 ? "ab"[random.Next(2)].ToString() : "r" + random.Next(count)).ToList()).ToList());
            string text = "root ::= r0\n" + string.Join("\n", rules.Select((alternatives, rule) => $"r{rule} ::= " + string.Join(" | ",
                alternatives.Select(items => items.Count == 0 ? "\"\"" : string.Join(" ", items.Select(item => item[0] == 'r' ? item : $"\"{item}\""))))));
            Grammar grammar;
            try { grammar = Grammar.Parse(text); }
            catch (GrammarParseException) { continue; }   // (a rule that begins with itself)

            var written = rules.Select(_ => new HashSet<string>()).ToArray();
            for (bool more = true; more;)
            {
                more = false;
                for (int rule = 0; rule < count; rule++)
                    foreach (List<string> items in rules[rule])
                    {
                        List<string> begun = [""];
                        foreach (string item in items)
                            begun = begun.SelectMany(_ => item[0] == 'r' ? written[item[1] - '0'] : [item], (head, tail) => head + tail).Where(t => t.Length <= Longest).Distinct().ToList();
                        foreach (string t in begun) more |= written[rule].Add(t);
                    }
            }
            foreach (string t in texts)
            {
                (bool accepted, bool complete) = Feed(grammar, t);
                Assert.True(complete == written[0].Contains(t), $"'{t}' of\n{text}");
                Assert.True(accepted || !written[0].Any(whole => whole.StartsWith(t, StringComparison.Ordinal)), $"'{t}' is a beginning of\n{text}");
            }
            grammars++;
            if (written[0].Count > 4) rich++;
        }
        Assert.True(grammars > 1000 && rich > 100, $"{grammars} grammars, {rich} of them with more than four texts");
    }

    [Fact]
    public void UnsupportedPatternRelaxesRatherThanRejecting()
    {
        // A pattern we cannot model must widen to an ordinary string. Emitting
        // an approximate grammar could make valid output unreachable, which is
        // the one failure constrained decoding must never have.
        var g = Grammar.FromJsonSchema(
            """{"type":"object","properties":{"s":{"type":"string","pattern":"(?<=a)b"}},"required":["s"]}""");
        Assert.True(Feed(g, "{\"s\": \"anything at all\"}").Complete);
    }

    [Fact]
    public void EmptySchemaAcceptsAnyJsonValue()
    {
        var g = Grammar.FromJsonSchema(null);
        Assert.True(Feed(g, "{\"a\":1}").Complete);
        Assert.True(Feed(g, "[1,2]").Complete);
        Assert.True(Feed(g, "\"text\"").Complete);
        Assert.True(Feed(g, "42").Complete);
    }

    [Fact]
    public void MalformedSchemaIsReportedNotSwallowed()
    {
        Assert.Throws<GrammarParseException>(() => Grammar.FromJsonSchema("{ not json"));
    }

    // ---- token masking ---------------------------------------------------

    [Fact]
    public void MaskAllowsOnlyTokensTheGrammarCanAccept()
    {
        var tok = new PieceTokenizer("{", "}", "\"", "a", "b", ":", ",", " ", "1", "[");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);

        // At the start only an object may open.
        Assert.True(Allows(c, tok.LookupToken("{")));
        Assert.False(Allows(c, tok.LookupToken("}")));
        Assert.False(Allows(c, tok.LookupToken("a")));
        Assert.False(Allows(c, tok.LookupToken("[")));

        c.Accept(tok.LookupToken("{"));
        // After '{' either a key opens or the object closes.
        Assert.True(Allows(c, tok.LookupToken("\"")));
        Assert.True(Allows(c, tok.LookupToken("}")));
        Assert.False(Allows(c, tok.LookupToken(",")));
        Assert.False(Allows(c, tok.LookupToken("1")));
    }

    [Fact]
    public void MaskMatchesBruteForcePerTokenEvaluation()
    {
        // The trie walk is an optimisation of "test every token"; it must agree
        // with that reference exactly, including for multi-character pieces.
        var tok = new PieceTokenizer(
            "{", "}", "[", "]", "\"", ":", ",", " ", "\n",
            "a", "ab", "abc", "1", "12", "true", "false", "null",
            "\"a\"", "{\"", "\":", "é", "世界");

        var grammar = Grammar.JsonObject();
        var matcher = new GrammarMatcher(grammar);

        foreach (string prefix in new[] { "", "{", "{\"", "{\"a", "{\"a\":", "{\"a\": 1", "{\"a\": [" })
        {
            var c = new GrammarConstraint(grammar, tok);
            c.AcceptBytes(Encoding.UTF8.GetBytes(prefix));
            ulong[] fast = c.CurrentMask();

            for (int id = 1; id < tok.VocabSize; id++)
            {
                var bytes = new List<byte>();
                tok.AppendTokenBytes(id, bytes);
                bool expected = Feed(grammar, prefix + Encoding.UTF8.GetString(bytes.ToArray())).Accepted;
                bool actual = (fast[id >> 6] & (1UL << (id & 63))) != 0;
                Assert.True(expected == actual,
                    $"prefix '{prefix}' token '{tok.Vocab[id]}': brute force says {expected}, mask says {actual}");
            }
        }
    }

    [Fact]
    public void SpecialTokensAreNeverUnmaskedAsText()
    {
        // A control token has a printable spelling; a permissive grammar must
        // not accept it as if the model had typed those characters.
        var tok = new PieceTokenizer("{", "}", "\"", "a", "<|im_start|>");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);
        c.AcceptBytes(Encoding.UTF8.GetBytes("{\""));
        Assert.False(Allows(c, tok.LookupToken("<|im_start|>")));
        Assert.True(Allows(c, tok.LookupToken("a")));
    }

    [Fact]
    public void ApplyMaskRemovesIllegalTokensFromLogits()
    {
        var tok = new PieceTokenizer("{", "}", "\"", "a", ":", "1");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);

        var logits = new float[tok.VocabSize];
        for (int i = 0; i < logits.Length; i++) logits[i] = 1.0f;
        c.ApplyMask(logits, allowEos: false);

        Assert.True(float.IsNegativeInfinity(logits[tok.LookupToken("}")]));
        Assert.True(float.IsNegativeInfinity(logits[tok.LookupToken("a")]));
        Assert.False(float.IsNegativeInfinity(logits[tok.LookupToken("{")]));
    }

    [Fact]
    public void EosIsMaskedUntilTheGrammarMayTerminate()
    {
        var tok = new PieceTokenizer("{", "}", "\"", "a");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);

        var logits = new float[tok.VocabSize];
        Array.Fill(logits, 1.0f);
        c.ApplyMask(logits, allowEos: c.IsComplete);
        Assert.False(c.IsComplete);
        Assert.True(float.IsNegativeInfinity(logits[0]));   // EOS suppressed mid-object

        c.Accept(tok.LookupToken("{"));
        c.Accept(tok.LookupToken("}"));
        Assert.True(c.IsComplete);

        Array.Fill(logits, 1.0f);
        c.ApplyMask(logits, allowEos: c.IsComplete);
        Assert.Equal(1.0f, logits[0]);                      // and restored, unmodified
    }

    [Fact]
    public void ApplyMaskPreservesTheModelsOwnEosScore()
    {
        // Whether to stop is the model's call once the grammar permits it; the
        // mask must not overwrite that logit with a constant.
        var tok = new PieceTokenizer("{", "}", "\"", "a");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);
        c.Accept(tok.LookupToken("{"));
        c.Accept(tok.LookupToken("}"));

        var logits = new float[tok.VocabSize];
        Array.Fill(logits, 0.5f);
        logits[0] = -3.25f;
        c.ApplyMask(logits, allowEos: true);
        Assert.Equal(-3.25f, logits[0]);
    }

    [Fact]
    public void SnapshotAndRestoreRewindTheParser()
    {
        // Speculative decoding accepts drafts provisionally and may reject them.
        var tok = new PieceTokenizer("{", "}", "\"", "a", ":");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);
        c.Accept(tok.LookupToken("{"));

        // ':' discriminates the two states: illegal right after '{', but legal
        // once inside a key, where it is just another string character. ('}'
        // would not discriminate — it is legal in both, closing the object in
        // one and appearing literally in the string in the other.)
        var snapshot = c.Snapshot();
        Assert.False(Allows(c, tok.LookupToken(":")));

        c.Accept(tok.LookupToken("\""));
        Assert.True(Allows(c, tok.LookupToken(":")));    // inside a key now

        c.Restore(snapshot);
        Assert.False(Allows(c, tok.LookupToken(":")));   // back to just after '{'
    }

    // ---- sampler integration --------------------------------------------

    [Fact]
    public void SamplerCannotSelectAnIllegalTokenEvenWhenItScoresHighest()
    {
        var tok = new PieceTokenizer("{", "}", "\"", "a", ":", "1");
        var config = SamplingConfig.Greedy;
        config.Grammar = new GrammarConstraint(Grammar.JsonObject(), tok);

        var sampler = new TokenSampler(config);
        var logits = new float[tok.VocabSize];
        Array.Fill(logits, 0f);
        logits[tok.LookupToken("a")] = 100f;   // model desperately wants 'a'

        int chosen = sampler.Sample(logits, new List<int>());
        Assert.Equal(tok.LookupToken("{"), chosen);
    }

    [Fact]
    public void ConstrainedGreedyDecodeProducesParseableJson()
    {
        // Drive a full decode with logits that always favour an illegal token,
        // and confirm the grammar alone still yields valid JSON.
        var tok = new PieceTokenizer("{", "}", "[", "]", "\"", ":", ",", " ", "a", "b", "1", "2");
        var config = SamplingConfig.Greedy;
        var constraint = new GrammarConstraint(Grammar.JsonObject(), tok);
        config.Grammar = constraint;
        var sampler = new TokenSampler(config);

        var produced = new List<int>();
        var rng = new Random(7);
        for (int step = 0; step < 200 && !constraint.IsComplete; step++)
        {
            var logits = new float[tok.VocabSize];
            for (int i = 0; i < logits.Length; i++) logits[i] = (float)rng.NextDouble();
            int id = sampler.Sample(logits, produced);
            Assert.NotEqual(0, id);                       // EOS is masked until complete
            produced.Add(id);
            constraint.Accept(id);
            Assert.False(constraint.IsDead);
        }

        Assert.True(constraint.IsComplete, "decode did not reach a complete JSON value");
        string text = tok.Decode(produced);
        using var doc = JsonDocument.Parse(text);          // must parse
        Assert.Equal(JsonValueKind.Object, doc.RootElement.ValueKind);
    }

    [Fact]
    public void ConstrainedDecodeSatisfiesTheSchemaItWasGiven()
    {
        // Same idea, but against a schema: the emitted document must validate.
        var tok = new PieceTokenizer(
            "{", "}", "\"", ":", ",", " ", "name", "age", "1", "2", "3", "x", "y");
        var grammar = Grammar.FromJsonSchema(
            """{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}""");

        var constraint = new GrammarConstraint(grammar, tok);
        var config = SamplingConfig.Greedy;
        config.Grammar = constraint;
        var sampler = new TokenSampler(config);

        var produced = new List<int>();
        var rng = new Random(11);
        for (int step = 0; step < 400 && !constraint.IsComplete; step++)
        {
            var logits = new float[tok.VocabSize];
            for (int i = 0; i < logits.Length; i++) logits[i] = (float)rng.NextDouble();
            int id = sampler.Sample(logits, produced);
            produced.Add(id);
            constraint.Accept(id);
        }

        Assert.True(constraint.IsComplete);
        using var doc = JsonDocument.Parse(tok.Decode(produced));
        Assert.Equal(JsonValueKind.String, doc.RootElement.GetProperty("name").ValueKind);
        Assert.Equal(JsonValueKind.Number, doc.RootElement.GetProperty("age").ValueKind);
    }

    [Fact]
    public void TopKSelectionStaysFastWhenMostLogitsAreEqual()
    {
        // Regression: top-k used a last-element-pivot quickselect partitioned
        // with '>=', which degrades to O(n^2) when scores tie -- every element
        // lands on one side and the range shrinks by one per pass. Masking makes
        // ~all of a large vocabulary -inf, which is exactly that input, and a
        // single token took minutes. Must stay linear-ish.
        const int Vocab = 200_000;
        var logits = new float[Vocab];
        Array.Fill(logits, float.NegativeInfinity);
        logits[12345] = 3.0f;
        logits[54321] = 2.0f;
        logits[99999] = 1.0f;

        var config = new SamplingConfig { Temperature = 1.0f, TopK = 40, TopP = 1.0f, MinP = 0f, RepetitionPenalty = 1.0f, Seed = 3 };
        var sampler = new TokenSampler(config);

        var sw = System.Diagnostics.Stopwatch.StartNew();
        int chosen = sampler.Sample(logits, new List<int>());
        sw.Stop();

        Assert.True(sw.ElapsedMilliseconds < 2000,
            $"top-k over {Vocab} tied logits took {sw.ElapsedMilliseconds} ms");
        Assert.Contains(chosen, new[] { 12345, 54321, 99999 });
    }

    [Fact]
    public void TopKReturnsTheHighestScoringTokensInOrder()
    {
        // The heap replaced a quickselect; it must still select the true top-k,
        // ordered by score descending.
        var rng = new Random(5);
        var logits = new float[5000];
        for (int i = 0; i < logits.Length; i++) logits[i] = (float)rng.NextDouble() * 10f;

        var expected = Enumerable.Range(0, logits.Length)
            .OrderByDescending(i => logits[i]).ThenBy(i => i)
            .Take(40).ToArray();

        var config = new SamplingConfig { Temperature = 1.0f, TopK = 40, TopP = 1.0f, MinP = 0f, RepetitionPenalty = 1.0f, Seed = 1 };
        // Sample many times; every draw must come from the true top-k set.
        var sampler = new TokenSampler(config);
        var allowed = new HashSet<int>(expected);
        for (int trial = 0; trial < 200; trial++)
        {
            var copy = (float[])logits.Clone();
            Assert.Contains(sampler.Sample(copy, new List<int>()), allowed);
        }
    }

    // ---- caching ---------------------------------------------------------

    [Fact]
    public void GrammarLibraryReusesCompiledGrammarsPerTokenizer()
    {
        var tok = new PieceTokenizer("{", "}", "\"", "a");
        var a = GrammarLibrary.ForJsonObject(tok);
        var b = GrammarLibrary.ForJsonObject(tok);
        Assert.Same(a, b);

        // Warming the masks is the expensive part; two requests must share it.
        var c1 = GrammarLibrary.NewConstraint(a, tok);
        var c2 = GrammarLibrary.NewConstraint(b, tok);
        Assert.Same(c1.CurrentMask(), c2.CurrentMask());
        Assert.NotSame(c1, c2);
    }

    /// <summary>
    /// A client may send another schema with every request, and each kept its grammar and masks as long as the model was loaded: seven
    /// megabytes a schema. Those that were not used for the longest go; one in use is the same for all of its requests.
    /// </summary>
    [Fact]
    public void GrammarLibrary_KeepsTheSchemasUsedLast()
    {
        var tok = new PieceTokenizer("{", "}", "\"", "a", ":", " ", "1");
        static string Schema(int i) => $"{{\"type\":\"object\",\"properties\":{{\"p{i}\":{{\"type\":\"integer\"}}}},\"required\":[\"p{i}\"],\"additionalProperties\":false}}";
        GrammarMaskCache used = GrammarLibrary.ForJsonSchema(Schema(0), tok), once = GrammarLibrary.ForJsonSchema(Schema(1), tok);
        for (int i = 2; i < 3 * GrammarLibrary.MostKept; i++)
        {
            _ = GrammarLibrary.ForJsonSchema(Schema(i), tok);
            Assert.Same(used, GrammarLibrary.ForJsonSchema(Schema(0), tok));
        }
        GrammarMaskCache again = GrammarLibrary.ForJsonSchema(Schema(1), tok);
        Assert.NotSame(once, again);
        // Who holds one goes on with it.
        Assert.Equal(GrammarLibrary.NewConstraint(once, tok).CurrentMask(), GrammarLibrary.NewConstraint(again, tok).CurrentMask());
    }

    [Fact]
    public void WhatWasUsedLast_StaysWithinItsNumberAndItsSize()
    {
        var kept = new LastUsed<int[]>(3, 1000, value => 8 * value[0]);
        bool Has(string key) => kept.TryGet(key, out _);
        for (int i = 0; i < 4; i++) kept.Add("k" + i, [1]);
        Assert.Equal(3, kept.Count);
        Assert.False(Has("k0"));
        Assert.True(Has("k1"));      // (used, and so newer than k2)
        kept.Add("k4", [1]);
        Assert.False(Has("k2"));
        Assert.True(Has("k1") && Has("k3"));
        kept.Add("large", [100]);    // 800 of the 1000, with 24 of the others and the keys
        Assert.Equal(3, kept.Count);
        int[] grows = [1];
        kept.Add("grows", grows);
        Assert.True(Has("large"));
        grows[0] = 50;               // what a kept value takes now counts, not what it took at first
        Assert.True(Has("grows"));
        Assert.Equal(1, kept.Count);
        kept.Add("too large", [1000]);
        Assert.True(Has("too large"));
        Assert.Equal(1, kept.Count);
    }

    /// <summary>
    /// A reply through a counted pattern stands in another state at each character. What a grammar keeps of them is bounded, and dropping
    /// it all changes nothing: not for a reply that is in the middle, nor for one that begins.
    /// </summary>
    [Fact]
    public void AMaskCacheThatDropsWhatItKept_GivesTheSameMasks()
    {
        const int Limit = 40_000;
        var tok = new PieceTokenizer("{", "}", "\"", "a", "ab", "bcd", "é", "1", "\\", "t", "\"}", "😀", "正面");
        Grammar grammar = Grammar.FromJsonSchema("{\"type\":\"string\",\"pattern\":\"^(a|b|é).{10,400}[^a]$\"}");
        var large = new GrammarMaskCache(grammar, GrammarTokenVocabulary.ForTokenizer(tok));
        var small = new GrammarMaskCache(grammar, GrammarTokenVocabulary.ForTokenizer(tok), Limit);
        long whole = small.Size;
        object[] first = OfTheBeginning(large), firstOfSmall = OfTheBeginning(small);
        GrammarConstraint[] pair = [GrammarLibrary.NewConstraint(large, tok), GrammarLibrary.NewConstraint(small, tok)];
        GrammarConstraint? behind = null, behindToo = null;
        string text = "\"" + string.Concat(Enumerable.Repeat("abcdé\\t1a", 30)) + "b\"";
        for (int i = 0; i < text.Length; i++)
        {
            Assert.Equal(pair[0].CurrentMask(), pair[1].CurrentMask());
            Assert.InRange(small.Size - whole, 0, Limit);
            if (i == 20) (behind, behindToo) = (pair[0].Fork(), pair[1].Fork());
            byte[] bytes = System.Text.Encoding.UTF8.GetBytes(text[i].ToString());
            foreach (GrammarConstraint one in pair) one.AcceptBytes(bytes);
        }
        Assert.All(pair, one => Assert.True(one.IsComplete && !one.IsDead));
        Assert.True(large.Size - whole > 10 * Limit, $"{large.Size - whole} bytes were kept without the limit");
        Assert.Equal(behind!.CurrentMask(), behindToo!.CurrentMask());
        Assert.Equal(GrammarLibrary.NewConstraint(large, tok).CurrentMask(), GrammarLibrary.NewConstraint(small, tok).CurrentMask());
        // The small one has nothing left, of any kind, of what it kept first.
        Assert.All(first.Zip(OfTheBeginning(large)), kept => Assert.Same(kept.First, kept.Second));
        Assert.All(firstOfSmall.Zip(OfTheBeginning(small)), kept => Assert.NotSame(kept.First, kept.Second));

        object[] OfTheBeginning(GrammarMaskCache cache)
        {
            GrammarState start = cache.InitialState, inside = cache.Advance(start, '"');
            PartialUtf8 half = PartialUtf8.Empty;
            Assert.True(GrammarMatcher.TryFeedByte(ref half, 0xC3, out _, out _));
            return
            [
                inside, cache.GetMask(start), cache.GetMask(inside, half), cache.GetLeadingWhitespaceMask(start),
                cache.GetDelayedMask(start, PartialUtf8.Empty, new GrammarByteTriggers(["{a"]), 0, 0, tok),
            ];
        }
    }

    /// <summary>A mask cache counts the states that it keeps, and what is memoized on them.</summary>
    [Fact]
    public void AMaskCache_CountsItsStates()
    {
        var tok = new PieceTokenizer("a", "\"");
        var cache = new GrammarMaskCache(Grammar.FromJsonSchema("{\"type\":\"string\",\"minLength\":50}"), GrammarTokenVocabulary.ForTokenizer(tok));
        long before = cache.Size, states = 0;
        GrammarState state = cache.InitialState;
        foreach (char c in "\"" + new string('a', 40))
        {
            state = cache.Advance(state, c);
            states += state.Size + 8L * cache.Matcher.ClassCount;
        }
        Assert.Equal(states, cache.Size - before);
    }

    [Fact]
    public void SeparateConstraintsDoNotShareParseState()
    {
        var tok = new PieceTokenizer("{", "}", "\"", "a");
        var cache = GrammarLibrary.ForJsonObject(tok);
        var c1 = GrammarLibrary.NewConstraint(cache, tok);
        var c2 = GrammarLibrary.NewConstraint(cache, tok);

        c1.Accept(tok.LookupToken("{"));
        Assert.True(Allows(c1, tok.LookupToken("}")));    // c1 is inside the object
        Assert.False(Allows(c2, tok.LookupToken("}")));   // c2 has not started
    }

    [Fact]
    public void VocabularyTrieIsBuiltOncePerTokenizer()
    {
        var tok = new PieceTokenizer("{", "}", "a");
        Assert.Same(GrammarTokenVocabulary.ForTokenizer(tok), GrammarTokenVocabulary.ForTokenizer(tok));
    }

    // ---- lazy activation (reasoning-channel models) ----------------------

    /// <summary>
    /// GPT-OSS opens every reply with a harmony channel header and reasons in
    /// the analysis channel first. A grammar armed from token 0 forbids that
    /// header, and the model — pushed into JSON with no reasoning behind it —
    /// fills the schema with placeholders. The constraint therefore stays
    /// dormant until the final channel's header has been generated.
    /// </summary>
    [Fact]
    public void LazyConstraintMasksNothingBeforeItsTrigger()
    {
        var tok = new PieceTokenizer("<|channel|>", "analysis", "final", "<|message|>", "{", "}", "\"", "a", "The");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);
        c.ActivateAfter("final<|message|>");

        Assert.False(c.IsActive);
        // The channel header and prose are not JSON, and must not be blocked.
        var logits = new float[tok.VocabSize];
        c.ApplyMask(logits, allowEos: false);
        Assert.All(logits, v => Assert.False(float.IsNegativeInfinity(v)));

        c.Accept(tok.LookupToken("<|channel|>"));
        c.Accept(tok.LookupToken("analysis"));
        c.Accept(tok.LookupToken("<|message|>"));
        c.Accept(tok.LookupToken("The"));
        Assert.False(c.IsActive);
    }

    [Fact]
    public void DeepSeek41ThinkingJson_ActivatesOnlyAfterCompleteFragmentedThinkingClose()
    {
        var tokenizer = new PieceTokenizer("Reasoning", "</th", "ink>", "{", "}", "\"", "answer");
        var constraint = new GrammarConstraint(Grammar.JsonObject(), tokenizer);
        constraint.ActivateAfter(OutputParserFactory.GrammarActivationTrigger("deepseek41", true));
        constraint.Accept(tokenizer.LookupToken("Reasoning"));
        constraint.Accept(tokenizer.LookupToken("</th"));
        Assert.False(constraint.IsActive);
        var logits = new float[tokenizer.VocabSize];
        constraint.ApplyMask(logits, allowEos: false);
        Assert.All(logits, value => Assert.False(float.IsNegativeInfinity(value)));
        constraint.Accept(tokenizer.LookupToken("ink>"));
        Assert.True(constraint.IsActive);
        Assert.True(Allows(constraint, tokenizer.LookupToken("{")));
        Assert.False(Allows(constraint, tokenizer.LookupToken("Reasoning")));
    }

    [Fact]
    public void LazyConstraintEnforcesAfterItsTrigger()
    {
        var tok = new PieceTokenizer("<|channel|>", "analysis", "final", "<|message|>", "{", "}", "\"", "a", "The");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);
        c.ActivateAfter("final<|message|>");

        c.Accept(tok.LookupToken("<|channel|>"));
        c.Accept(tok.LookupToken("analysis"));
        c.Accept(tok.LookupToken("<|message|>"));
        c.Accept(tok.LookupToken("The"));
        c.Accept(tok.LookupToken("<|channel|>"));
        c.Accept(tok.LookupToken("final"));
        c.Accept(tok.LookupToken("<|message|>"));

        Assert.True(c.IsActive);
        // The prelude was not fed to the grammar: the parser is still at the
        // start of the object, so only "{" is legal.
        Assert.True(Allows(c, tok.LookupToken("{")));
        Assert.False(Allows(c, tok.LookupToken("The")));

        var logits = new float[tok.VocabSize];
        for (int i = 0; i < logits.Length; i++) logits[i] = 1.0f;
        c.ApplyMask(logits, allowEos: false);
        Assert.True(float.IsNegativeInfinity(logits[tok.LookupToken("The")]));
        Assert.False(float.IsNegativeInfinity(logits[tok.LookupToken("{")]));
    }

    [Fact]
    public void ConstraintWithoutATriggerEnforcesImmediately()
    {
        var tok = new PieceTokenizer("{", "}", "a");
        var c = new GrammarConstraint(Grammar.JsonObject(), tok);
        Assert.True(c.IsActive);
        Assert.False(Allows(c, tok.LookupToken("a")));
    }

    // ------------------------------------------------------------------
    // Input that nests without end
    // ------------------------------------------------------------------

    /// <summary>What nests, or refers, thousands of levels deep. The first is a schema, with the depth in a place that is not looked into
    /// when the request's schema is checked.</summary>
    public enum Endless { References, Groups, Rules }

    /// <summary>
    /// The compiler of a schema and the parser of a grammar go down such input by calls of their own. They ran out of stack, which ends the
    /// process and every request in it; they say that there is no grammar for it.
    /// </summary>
    [Theory]
    [InlineData(Endless.References)]
    [InlineData(Endless.Groups)]
    [InlineData(Endless.Rules)]
    public void WhatNestsWithoutEnd_IsNoGrammar(Endless input)
    {
        const int Levels = 20_000;
        static string All(Func<int, string> one, string separator) => string.Join(separator, Enumerable.Range(0, Levels).Select(one));
        Action read = input switch
        {
            Endless.References => () => Grammar.FromJsonSchema("{\"type\":\"object\",\"properties\":{\"x\":{\"oneOf\":[{\"$ref\":\"#/definitions/d0\"}]}},"
                + "\"required\":[\"x\"],\"additionalProperties\":false,\"definitions\":{"
                + All(i => $"\"d{i}\":{{\"$ref\":\"#/definitions/d{i + 1}\"}}", ",") + $",\"d{Levels}\":{{\"type\":\"null\"}}}}}}"),
            Endless.Groups => () => Grammar.Parse("root ::= " + new string('(', Levels) + "\"a\"" + new string(')', Levels) + "\n"),
            _ => () => Grammar.Parse("root ::= r0\n" + All(i => $"r{i} ::= r{i + 1}", "\n") + $"\nr{Levels} ::= \"a\"\n"),
        };
        Exception? thrown = null;
        // (A stack of a known size, about that of a server's threads.)
        var thread = new Thread(() => thrown = Record.Exception(read), maxStackSize: 1 << 20);
        thread.Start();
        thread.Join();
        Assert.Contains("too deep", Assert.IsType<GrammarParseException>(thrown).Message);
    }

    /// <summary>The optional properties of an object do not nest, however many there are: each lay in the one before it.</summary>
    [Fact]
    public void ThousandsOfOptionalProperties_HaveAGrammar()
    {
        const int Count = 20_000;
        Grammar? g = null;
        var thread = new Thread(() => g = WithValue("{\"oneOf\":[{\"type\":\"object\",\"properties\":{"
            + string.Join(",", Enumerable.Range(0, Count).Select(i => $"\"p{i}\":{{\"type\":\"null\"}}")) + "}}]}"), maxStackSize: 1 << 20);
        thread.Start();
        thread.Join();
        foreach (string value in new[] { "{}", "{\"p19999\":null}", "{\"p0\":null,\"p7\":null,\"p19999\":null}" })
            Assert.True(Feed(g!, "{\"v\":" + value + "}").Complete, value);
        Assert.False(Feed(g!, "{\"v\":{\"p7\":null,\"p0\":").Accepted);
    }

    /// <summary>A tuple's grammar and the check of the reply agree: what the grammar writes is a document of its schema.</summary>
    [Theory]
    [InlineData("[3, \"a\"]")]
    [InlineData("[3, \"a\", true, false]")]
    public void WhatTheGrammarOfATupleWrites_IsADocumentOfItsSchema(string tuple)
    {
        const string Schema = "{\"type\":\"object\",\"properties\":{\"t\":{\"type\":\"array\",\"prefixItems\":[{\"type\":\"integer\"},{\"type\":\"string\"}],"
            + "\"items\":{\"type\":\"boolean\"}}},\"required\":[\"t\"],\"additionalProperties\":false}";
        string document = "{\"t\": " + tuple + "}";
        Assert.True(Feed(Grammar.FromJsonSchema(Schema), document).Complete);
        Assert.False(Feed(Grammar.FromJsonSchema(Schema), "{\"t\": [3, \"a\", \"b\"]}").Accepted);
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput(document, StructuredOutputFormat.JsonSchema("s", Schema));
        Assert.True(reply.IsValid, reply.ErrorMessage);
    }
}
