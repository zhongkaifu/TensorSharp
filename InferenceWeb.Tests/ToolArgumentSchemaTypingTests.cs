using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// A tool call's arguments are typed by the request's declared schema, for every family's
/// parser. Found by an agent benchmark: Qwen4-35B-A3B writes
/// <c>&lt;parameter=recursive&gt;True</c> (its template renders a boolean with Python's
/// <c>str</c>), TensorSharp passed <c>"recursive":"True"</c> and the tool refused the call;
/// llama.cpp and Splash type by schema and emitted <c>true</c>.
/// </summary>
public class ToolArgumentSchemaTypingTests
{
    private static readonly JsonSerializerOptions Relaxed = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    private static string Json(object? value) => JsonSerializer.Serialize(value, Relaxed);

    /// <summary>One tool <paramref name="name"/> whose parameters are <paramref name="properties"/>.</summary>
    private static List<ToolFunction> Tool(string name, string properties, string? defs = null)
        => ToolFunction.ParseList("[{\"type\":\"function\",\"function\":{\"name\":\"" + name + "\",\"parameters\":"
            + "{\"type\":\"object\",\"properties\":" + properties + (defs == null ? "" : ",\"$defs\":" + defs) + "}}}]");

    private static ToolArgumentTyper Typer(string schema, string? defs = null)
        => new(Tool("f", "{\"p\":" + schema + "}", defs));

    // The agent suite's tool: a string and a boolean.
    private static List<ToolFunction> ListDir()
        => Tool("list_dir", """{"path":{"type":"string"},"recursive":{"type":"boolean"},"limit":{"type":"integer"}}""");

    private static (List<ToolCall> Calls, string Content) Parse(string architecture, List<ToolFunction>? tools, string raw,
        int chunk = int.MaxValue, bool thinking = false)
    {
        var parser = OutputParserFactory.Create(architecture);
        parser.Init(thinking, tools);
        var calls = new List<ToolCall>();
        var content = new StringBuilder();
        void Collect(ParsedOutput delta)
        {
            content.Append(delta.Content);
            if (delta.ToolCalls != null) calls.AddRange(delta.ToolCalls);
        }
        for (int i = 0; i < raw.Length; i += Math.Min(chunk, raw.Length))
            Collect(parser.Add(raw.Substring(i, Math.Min(chunk, raw.Length - i)), false));
        Collect(parser.Add("", true));
        return (calls, content.ToString());
    }

    // ---------------------------------------------------------------- the rules

    [Theory]
    // boolean: any case, framing line breaks, quotes
    [InlineData("""{"type":"boolean"}""", "True", "true")]
    [InlineData("""{"type":"boolean"}""", "FALSE", "false")]
    [InlineData("""{"type":"boolean"}""", "\ntrue\n", "true")]
    [InlineData("""{"type":"boolean"}""", "\"true\"", "true")]
    // integer and number: JSON numbers, a leading plus, quotes, an integer written as 5.0
    [InlineData("""{"type":"integer"}""", "5", "5")]
    [InlineData("""{"type":"integer"}""", "-3", "-3")]
    [InlineData("""{"type":"integer"}""", "+7", "7")]
    [InlineData("""{"type":"integer"}""", "\"5\"", "5")]
    [InlineData("""{"type":"integer"}""", "'5'", "5")]
    [InlineData("""{"type":"integer"}""", "5.0", "5")]
    [InlineData("""{"type":"integer"}""", "1e3", "1000")]
    [InlineData("""{"type":"number"}""", "3.14", "3.14")]
    [InlineData("""{"type":"number"}""", "2", "2")]
    [InlineData("""{"type":"number"}""", ".5", "0.5")]
    [InlineData("""{"type":"number"}""", "-0.5", "-0.5")]
    // nullable, where no string is allowed: null, in Python's spelling too
    [InlineData("""{"type":["integer","null"]}""", "null", "null")]
    [InlineData("""{"type":["integer","null"]}""", "None", "null")]
    [InlineData("""{"type":["integer","null"]}""", "NULL", "null")]
    [InlineData("""{"anyOf":[{"type":"boolean"},{"type":"null"}]}""", "None", "null")]
    [InlineData("""{"type":"null"}""", "null", "null")]
    // containers: JSON, or Python literals where no string is allowed
    [InlineData("""{"type":"array","items":{"type":"string"}}""", "[\"a\",\"b\"]", "[\"a\",\"b\"]")]
    [InlineData("""{"type":"array","items":{"type":"string"}}""", "['a', 'b']", "[\"a\",\"b\"]")]
    [InlineData("""{"type":"array","items":{"type":"integer"}}""", "(1, 2)", "[1,2]")]
    [InlineData("""{"type":"object","properties":{"deep":{"type":"boolean"},"n":{"type":"integer"}}}""",
        "{'deep': True, 'n': '5'}", "{\"deep\":true,\"n\":5}")]
    // nested schemas type the members of a container
    [InlineData("""{"type":"array","items":{"type":"object","properties":{"done":{"type":"boolean"},"title":{"type":"string"}}}}""",
        "[{\"done\":\"True\",\"title\":7}]", "[{\"done\":true,\"title\":\"7\"}]")]
    // enum and const: the listed value, in its listed type
    [InlineData("""{"enum":["1","2"]}""", "1", "\"1\"")]
    [InlineData("""{"enum":[1,2]}""", "2", "2")]
    [InlineData("""{"type":"string","enum":["asc","desc"]}""", " asc \n", "\"asc\"")]
    [InlineData("""{"const":5}""", "5", "5")]
    [InlineData("""{"oneOf":[{"const":"a"},{"const":"b"}]}""", "a", "\"a\"")]
    // unions with a string: only a well-formed container the schema also allows is not text
    [InlineData("""{"anyOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]}""", "[\"a\"]", "[\"a\"]")]
    [InlineData("""{"type":["string","object"]}""", "{\"a\": 1}", "{\"a\":1}")]
    [InlineData("""{"enum":[1,"auto"]}""", "1", "1")]
    // allOf: what all of its parts allow, and the schema's own type; a part that names no type says nothing
    [InlineData("""{"allOf":[{"type":["string","integer"]},{"type":"integer"}]}""", "5", "5")]
    [InlineData("""{"type":["string","number"],"allOf":[{"type":"integer"}]}""", "5", "5")]
    [InlineData("""{"allOf":[{"type":"number"},{"type":"integer"}]}""", "5.0", "5")]
    [InlineData("""{"allOf":[{"type":["STRING","INTEGER","NULL"]},{"type":["int","none"]}]}""", "5", "5")]
    [InlineData("""{"allOf":[{"type":"boolean"},{"description":"walk into folders"}]}""", "True", "true")]
    [InlineData("""{"allOf":[{"anyOf":[{"type":"string"},{"type":"integer"}]},{"oneOf":[{"type":"integer"},{"type":"null"}]}]}""", "7", "7")]
    [InlineData("""{"allOf":[{"enum":["asc","desc"]}],"default":"asc"}""", " asc \n", "\"asc\"")]
    [InlineData("""{"allOf":[{"enum":[1,"auto"]}]}""", "1", "1")]
    [InlineData("""{"allOf":[{"enum":["1",1]},{"type":"integer"}]}""", "1", "1")]
    [InlineData("""{"allOf":[{"type":"object","properties":{"deep":{"type":"boolean"}}},{"properties":{"n":{"type":"integer"}}}]}""",
        "{'deep': True, 'n': '5'}", "{\"deep\":true,\"n\":5}")]
    [InlineData("""{"allOf":[{"type":"array"},{"items":{"type":"integer"}}]}""", "['1', 2]", "[1,2]")]
    // type names as clients also send them
    [InlineData("""{"type":"BOOLEAN"}""", "True", "true")]
    [InlineData("""{"type":"bool"}""", "False", "false")]
    [InlineData("""{"type":"INTEGER"}""", "5", "5")]
    public void TextBecomesTheDeclaredType(string schema, string text, string expected)
    {
        Assert.Equal(ToolTextTyping.Value, Typer(schema).TypeText("f", "p", text, out object? value));
        Assert.Equal(expected, Json(value));
    }

    [Fact]
    public void ReferencedSchemaIsResolved()
    {
        var typer = Typer("""{"$ref":"#/$defs/Flag"}""", """{"Flag":{"type":"boolean"}}""");
        Assert.Equal(ToolTextTyping.Value, typer.TypeText("f", "p", "True", out object? value));
        Assert.Equal(true, value);
    }

    /// <summary>A model field with a description, as Pydantic wrote it until 2.9: the reference alone in an allOf.</summary>
    [Fact]
    public void AReferenceInsideAnAllOfTypesTheMembers()
    {
        var typer = Typer("""{"allOf":[{"$ref":"#/$defs/Options"}],"description":"How to list"}""",
            """{"Options":{"type":"object","properties":{"deep":{"type":"boolean"},"depths":{"allOf":[{"$ref":"#/$defs/Depths"}]}}},"Depths":{"type":"array","items":{"type":"integer"}}}""");
        Assert.Equal(ToolTextTyping.Value, typer.TypeText("f", "p", """{"deep": "True", "depths": ["1", 2]}""", out object? value));
        Assert.Equal("""{"deep":true,"depths":[1,2]}""", Json(value));
    }

    [Theory]
    // a declared string is the text, whatever it looks like
    [InlineData("""{"type":"string"}""", "123")]
    [InlineData("""{"type":"string"}""", "true")]
    [InlineData("""{"type":"string"}""", "null")]
    [InlineData("""{"type":"string"}""", "[1,2]")]
    [InlineData("""{"type":"string"}""", "{\"a\":1}")]
    [InlineData("""{"type":"string"}""", "    indented")]
    [InlineData("""{"type":"STRING"}""", "123")]
    // unions with a string: a scalar is written like a string, so it is the string (llama.cpp's rule)
    [InlineData("""{"type":["string","null"]}""", "null")]
    [InlineData("""{"type":["string","null"]}""", "None")]
    [InlineData("""{"type":["string","null"]}""", "123")]
    [InlineData("""{"anyOf":[{"type":"string"},{"type":"null"}]}""", "null")]
    [InlineData("""{"anyOf":[{"type":"string"},{"type":"null"}]}""", "007")]
    [InlineData("""{"anyOf":[{"type":"integer"},{"type":"string"}]}""", "12")]
    [InlineData("""{"type":["string","boolean"]}""", "true")]
    [InlineData("""{"type":["string","array"]}""", "{\"a\": 1}")]
    [InlineData("""{"anyOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]}""", "a.txt")]
    [InlineData("""{"anyOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]}""", "[not json")]
    [InlineData("""{"anyOf":[{"type":"integer"},{"type":"string"}]}""", "12a")]
    [InlineData("""{"type":["string","boolean"]}""", "True")]
    [InlineData("""{"enum":["asc","desc"]}""", "other")]
    [InlineData("""{"allOf":[{"type":["string","integer"]},{"type":["string","null"]}]}""", "5")]
    [InlineData("""{"type":"string","allOf":[{"minLength":1}]}""", "123")]
    public void TextStaysTextWhereAStringIsAllowed(string schema, string text)
    {
        Assert.Equal(ToolTextTyping.Text, Typer(schema).TypeText("f", "p", text, out object? value));
        Assert.Null(value);
    }

    [Theory]
    // a schema that says nothing about the type
    [InlineData("{}", "True")]
    [InlineData("""{"description":"anything"}""", "5")]
    // text that is not a value of the declared type: the parser's own reading passes it on
    [InlineData("""{"type":"boolean"}""", "yes")]
    [InlineData("""{"type":"boolean"}""", "1")]
    [InlineData("""{"type":"integer"}""", "abc")]
    [InlineData("""{"type":"integer"}""", "5.5")]
    [InlineData("""{"type":"integer"}""", "")]
    [InlineData("""{"type":"array","items":{"type":"string"}}""", "a, b")]
    [InlineData("""{"type":"array","items":{"type":"string"}}""", "{\"a\":1}")]
    [InlineData("""{"type":"object"}""", "[1]")]
    // parts that no value fits
    [InlineData("""{"allOf":[{"type":"string"},{"type":"integer"}]}""", "5")]
    [InlineData("""{"allOf":[{"type":"boolean"},{"type":"integer"},{"type":"string"}]}""", "5")]
    public void TextTheSchemaCannotTypeIsLeftToTheParser(string schema, string text)
    {
        Assert.Equal(ToolTextTyping.Untyped, Typer(schema).TypeText("f", "p", text, out _));
    }

    [Fact]
    public void UndeclaredToolsAndParametersAreUntyped()
    {
        var typer = Typer("""{"type":"boolean"}""");
        Assert.Equal(ToolTextTyping.Untyped, typer.TypeText("other", "p", "True", out _));
        Assert.Equal(ToolTextTyping.Untyped, typer.TypeText("f", "q", "True", out _));
        Assert.Equal(ToolTextTyping.Untyped, new ToolArgumentTyper().TypeText("f", "p", "True", out _));
        // A flat declaration (no JSON Schema object) types by its parameter types.
        var flat = new ToolArgumentTyper([new ToolFunction { Name = "f", Parameters = new() { ["p"] = new() { Type = "boolean" }, ["q"] = new() } }]);
        Assert.Equal(ToolTextTyping.Value, flat.TypeText("f", "p", "True", out object? value));
        Assert.Equal(true, value);
        Assert.Equal(ToolTextTyping.Untyped, flat.TypeText("f", "q", "True", out _));
    }

    [Theory]
    // a kind the schema allows is kept
    [InlineData("""{"type":"boolean"}""", "true", "true")]
    [InlineData("""{"type":"integer"}""", "5", "5")]
    [InlineData("""{"type":"string"}""", "\"5\"", "\"5\"")]
    [InlineData("""{"type":["string","null"]}""", "null", "null")]
    [InlineData("""{"type":["string","null"]}""", "\"null\"", "\"null\"")]
    // a string that spells the declared type becomes it
    [InlineData("""{"type":"boolean"}""", "\"True\"", "true")]
    [InlineData("""{"type":"integer"}""", "\"5\"", "5")]
    [InlineData("""{"type":"number"}""", "\"2.5\"", "2.5")]
    [InlineData("""{"type":["integer","null"]}""", "\"None\"", "null")]
    [InlineData("""{"type":"array","items":{"type":"integer"}}""", "\"[1, 2]\"", "[1,2]")]
    [InlineData("""{"type":"array","items":{"type":"integer"}}""", "[\"1\",\"2\"]", "[1,2]")]
    [InlineData("""{"type":"object","properties":{"deep":{"type":"boolean"}}}""", "\"{\\\"deep\\\": \\\"true\\\"}\"", "{\"deep\":true}")]
    [InlineData("""{"allOf":[{"type":["string","integer"]},{"type":"integer"}]}""", "\"5\"", "5")]
    // a scalar or container where only a string is declared becomes its text, as written
    [InlineData("""{"type":"string"}""", "12345", "\"12345\"")]
    [InlineData("""{"type":"string"}""", "1.50", "\"1.50\"")]
    [InlineData("""{"type":"string"}""", "true", "\"true\"")]
    [InlineData("""{"type":"string"}""", "{\"a\": 1}", "\"{\\\"a\\\": 1}\"")]
    // anything else is passed as the model wrote it
    [InlineData("""{"type":"boolean"}""", "\"no\"", "\"no\"")]
    [InlineData("""{"type":"boolean"}""", "1", "1")]
    [InlineData("""{"type":"integer"}""", "5.5", "5.5")]
    [InlineData("""{"type":"integer"}""", "\"abc\"", "\"abc\"")]
    [InlineData("""{"type":"integer"}""", "null", "null")]
    [InlineData("""{"type":"array","items":{"type":"string"}}""", "\"a.txt\"", "\"a.txt\"")]
    [InlineData("{}", "\"True\"", "\"True\"")]
    public void JsonValueIsTypedByTheDeclaredSchema(string schema, string json, string expected)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        Assert.Equal(expected, Json(Typer(schema).TypeJson("f", "p", document.RootElement)));
    }

    [Fact]
    public void RecursiveAndSharedReferencesStayBounded()
    {
        // A cycle through a union and a fan-out of refs to one target: answered, not hung.
        var typer = Typer("""{"$ref":"#/$defs/A"}""",
            """{"A":{"anyOf":[{"$ref":"#/$defs/A"},{"$ref":"#/$defs/A"},{"type":"boolean"}]}}""");
        Assert.Equal(ToolTextTyping.Value, typer.TypeText("f", "p", "True", out object? value));
        Assert.Equal(true, value);
        typer = Typer("""{"$ref":"#/$defs/A"}""",
            """{"A":{"allOf":[{"$ref":"#/$defs/A"},{"$ref":"#/$defs/A"},{"type":"object","properties":{"n":{"type":"integer"}}}]}}""");
        Assert.Equal(ToolTextTyping.Value, typer.TypeText("f", "p", """{"n": "1", "m": 2}""", out value));
        var deep = new StringBuilder();
        for (int i = 0; i < 200; i++) deep.Append('[');
        Assert.Equal(ToolTextTyping.Untyped, Typer("""{"type":"array"}""").TypeText("f", "p", deep.ToString(), out _));
    }

    // ---------------------------------------------------------------- Qwen XML (Qwen 3.5, Flash Next, Qwen4, LFM3)

    private const string QwenListDir = "<tool_call>\n<function=list_dir>\n<parameter=path>\nnotes\n</parameter>\n"
        + "<parameter=recursive>\nTrue\n</parameter>\n</function>\n</tool_call>";

    [Theory]
    [InlineData("qwen4exp", 1)]
    [InlineData("qwen4exp", 2)]
    [InlineData("qwen4exp", 7)]
    [InlineData("qwen4exp", 1024)]
    [InlineData("qwen35", 3)]
    [InlineData("lfm3", 5)]
    [InlineData("nemotron_h", 4)]
    public void QwenXml_BenchmarkCallIsABooleanAcrossChunkBoundaries(string architecture, int chunk)
    {
        var call = Assert.Single(Parse(architecture, ListDir(), QwenListDir, chunk).Calls);
        Assert.Equal("list_dir", call.Name);
        Assert.Equal("{\"path\":\"notes\",\"recursive\":true}", Json(call.Arguments));
    }

    [Fact]
    public void QwenXml_WithoutASchemaTheOldReadingStays()
    {
        const string raw = "<tool_call>\n<function=probe>\n<parameter=a>\nTrue\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n"
            + "<parameter=c>\n5\n</parameter>\n<parameter=d>\n2026-08-01\n</parameter>\n<parameter=e>\n[1, 2]\n</parameter>\n</function>\n</tool_call>";
        const string guessed = "{\"a\":\"True\",\"b\":true,\"c\":5,\"d\":\"2026-08-01\",\"e\":[1,2]}";
        // No tools, an undeclared tool, and a declared tool whose schema does not name the parameters.
        Assert.Equal(guessed, Json(Assert.Single(Parse("qwen4exp", null, raw).Calls).Arguments));
        Assert.Equal(guessed, Json(Assert.Single(Parse("qwen4exp", ListDir(), raw).Calls).Arguments));
        Assert.Equal(guessed, Json(Assert.Single(Parse("qwen4exp", Tool("probe", "{\"z\":{\"type\":\"string\"}}"), raw).Calls).Arguments));
    }

    [Fact]
    public void QwenXml_AStringThatLooksLikeAnotherTypeStaysAString()
    {
        // The other direction of the guess: digits, true and a JSON list written for string
        // parameters, in the schema shapes that have no top-level "type":"string".
        var tools = Tool("probe", """
            {"id":{"anyOf":[{"type":"string"},{"type":"null"}]},
             "zip":{"$ref":"#/$defs/Zip"},
             "mode":{"enum":["1","2","auto"]},
             "flag":{"type":"string"},
             "body":{"type":"string"},
             "count":{"type":"integer"},
             "tags":{"type":"array","items":{"type":"string"}},
             "after":{"type":["string","null"]},
             "depth":{"type":["integer","null"]}}
            """, """{"Zip":{"type":"string"}}""");
        const string raw = "<tool_call>\n<function=probe>\n<parameter=id>\n12345\n</parameter>\n<parameter=zip>\n02139\n</parameter>\n"
            + "<parameter=mode>\n1\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n"
            + "<parameter=body>\n  [1, 2]\n\n</parameter>\n<parameter=count>\n\"3\"\n</parameter>\n"
            + "<parameter=tags>\n['a', 'b']\n</parameter>\n<parameter=after>\nnull\n</parameter>\n"
            + "<parameter=depth>\nNone\n</parameter>\n</function>\n</tool_call>";
        var arguments = Assert.Single(Parse("qwen4exp", tools, raw).Calls).Arguments;
        Assert.Equal("{\"id\":\"12345\",\"zip\":\"02139\",\"mode\":\"1\",\"flag\":\"true\",\"body\":\"  [1, 2]\\n\","
            + "\"count\":3,\"tags\":[\"a\",\"b\"],\"after\":\"null\",\"depth\":null}", Json(arguments));
    }

    [Fact]
    public void QwenXml_AValueTheSchemaCannotTypeIsPassedOnAsWritten()
    {
        const string raw = "<tool_call>\n<function=list_dir>\n<parameter=recursive>\nmaybe\n</parameter>\n"
            + "<parameter=limit>\nten\n</parameter>\n</function>\n</tool_call>";
        Assert.Equal("{\"recursive\":\"maybe\",\"limit\":\"ten\"}", Json(Assert.Single(Parse("qwen4exp", ListDir(), raw).Calls).Arguments));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(9)]
    [InlineData(4096)]
    public void HermesJson_MistypedValuesAreTypedByTheSchema(int chunk)
    {
        const string raw = "<tool_call>\n{\"name\": \"list_dir\", \"arguments\": {\"path\": 7, \"recursive\": \"True\", \"limit\": \"20\"}}\n</tool_call>";
        Assert.Equal("{\"path\":\"7\",\"recursive\":true,\"limit\":20}", Json(Assert.Single(Parse("qwen35", ListDir(), raw, chunk).Calls).Arguments));
        // The OpenAI wire form, arguments as a JSON string.
        const string wire = "<tool_call>\n{\"name\": \"list_dir\", \"arguments\": \"{\\\"recursive\\\": \\\"false\\\"}\"}\n</tool_call>";
        Assert.Equal("{\"recursive\":false}", Json(Assert.Single(Parse("qwen35", ListDir(), wire, chunk).Calls).Arguments));
        // Without a schema the JSON is passed on as it is.
        Assert.Equal("{\"path\":7,\"recursive\":\"True\",\"limit\":\"20\"}", Json(Assert.Single(Parse("qwen35", null, raw, chunk).Calls).Arguments));
    }

    [Fact]
    public void PythonCallList_IsTypedByTheSchema()
    {
        const string raw = "<TOOLCALL>[list_dir(path=7, recursive=\"True\", limit=\"20\")]</TOOLCALL>";
        Assert.Equal("{\"path\":\"7\",\"recursive\":true,\"limit\":20}", Json(Assert.Single(Parse("nemotron_h", ListDir(), raw).Calls).Arguments));
        // Python's own literals were always typed.
        const string literal = "<TOOLCALL>[list_dir(\"notes\", True)]</TOOLCALL>";
        Assert.Equal("{\"path\":\"notes\",\"recursive\":true}", Json(Assert.Single(Parse("nemotron_h", ListDir(), literal).Calls).Arguments));
    }

    // ---------------------------------------------------------------- Gemma 4

    [Theory]
    [InlineData(1)]
    [InlineData(6)]
    [InlineData(4096)]
    public void Gemma4_BareValuesAreTypedByTheSchema(int chunk)
    {
        var tools = Tool("probe", """{"id":{"type":"string"},"deep":{"type":"boolean"},"count":{"type":"integer"},"name":{"type":"string"},"ids":{"type":"array","items":{"type":"string"}}}""");
        const string raw = "<|tool_call>call:probe{id:12345,deep:True,count:<|\"|>5<|\"|>,name:<|\"|>true<|\"|>,ids:[1, INV-2]}<tool_call|>";
        Assert.Equal("{\"id\":\"12345\",\"deep\":true,\"count\":5,\"name\":\"true\",\"ids\":[\"1\",\"INV-2\"]}",
            Json(Assert.Single(Parse("gemma4", tools, raw, chunk).Calls).Arguments));
        // Without a schema: a JSON-looking bare value is JSON, anything else a string.
        Assert.Equal("{\"id\":12345,\"deep\":\"True\",\"count\":\"5\",\"name\":\"true\",\"ids\":[1,\"INV-2\"]}",
            Json(Assert.Single(Parse("gemma4", null, raw, chunk).Calls).Arguments));
    }

    // ---------------------------------------------------------------- GLM

    [Theory]
    [InlineData("glm-dsa", 1)]
    [InlineData("glm-dsa", 8)]
    [InlineData("glm5next", 4096)]
    public void Glm_ValuesAreTypedByTheSchema(string architecture, int chunk)
    {
        var tools = Tool("probe", """{"year":{"type":"string"},"deep":{"type":"boolean"},"count":{"type":"integer"},"text":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}}}""");
        const string body = "<tool_call>probe<arg_key>year</arg_key><arg_value>2026</arg_value>"
            + "<arg_key>deep</arg_key><arg_value>True</arg_value><arg_key>count</arg_key><arg_value>\"3\"</arg_value>"
            + "<arg_key>text</arg_key><arg_value>    return x\n</arg_value>"
            + "<arg_key>tags</arg_key><arg_value>[\"a\", \"b\"]</arg_value></tool_call>";
        string raw = architecture == "glm5next" ? "</think>" + body : body;
        // A declared string is the exact text between the tags, indentation included.
        Assert.Equal("{\"year\":\"2026\",\"deep\":true,\"count\":3,\"text\":\"    return x\\n\",\"tags\":[\"a\",\"b\"]}",
            Json(Assert.Single(Parse(architecture, tools, raw, chunk).Calls).Arguments));
        Assert.Equal("{\"year\":2026,\"deep\":\"True\",\"count\":\"3\",\"text\":\"return x\",\"tags\":[\"a\",\"b\"]}",
            Json(Assert.Single(Parse(architecture, null, raw, chunk).Calls).Arguments));
    }

    // ---------------------------------------------------------------- Muse (ATEM)

    [Theory]
    [InlineData("muse-glimmer", 1)]
    [InlineData("muse-spark", 11)]
    public void Atem_ValuesAreTypedByTheSchema(string architecture, int chunk)
    {
        var tools = Tool("probe", """{"id":{"anyOf":[{"type":"string"},{"type":"null"}]},"deep":{"type":"boolean"},"count":{"type":"integer"},"note":{"type":"string"}}""");
        const string raw = " to=probe<|message|><atem:function_calls><atem:invoke name=\"probe\">"
            + "<atem:parameter name=\"id\">123</atem:parameter><atem:parameter name=\"deep\">True</atem:parameter>"
            + "<atem:parameter name=\"count\">\"4\"</atem:parameter><atem:parameter name=\"note\">null</atem:parameter>"
            + "</atem:invoke></atem:function_calls><|eot|>";
        Assert.Equal("{\"id\":\"123\",\"deep\":true,\"count\":4,\"note\":\"null\"}",
            Json(Assert.Single(Parse(architecture, tools, raw, chunk).Calls).Arguments));
        Assert.Equal("{\"id\":123,\"deep\":\"True\",\"count\":\"4\",\"note\":null}",
            Json(Assert.Single(Parse(architecture, null, raw, chunk).Calls).Arguments));
    }

    // ---------------------------------------------------------------- DeepSeek (DSML)

    [Theory]
    [InlineData(1)]
    [InlineData(13)]
    [InlineData(4096)]
    public void Dsml_TheSchemaSettlesWhatTheStringMarkGotWrong(int chunk)
    {
        const string raw = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"list_dir\">\n"
            + "<｜DSML｜ parameter name=\"path\" string=\"false\">7</｜DSML｜ parameter>\n"
            + "<｜DSML｜ parameter name=\"recursive\" string=\"false\">True</｜DSML｜ parameter>\n"
            + "<｜DSML｜ parameter name=\"limit\" string=\"true\">20</｜DSML｜ parameter>\n"
            + "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        Assert.Equal("{\"path\":\"7\",\"recursive\":true,\"limit\":20}",
            Json(Assert.Single(Parse("deepseek41", ListDir(), raw, chunk).Calls).Arguments));
        // Without a schema a value marked JSON that is not JSON is still no call.
        Assert.Empty(Parse("deepseek41", null, raw, chunk).Calls);
        Assert.False(DeepSeek41OutputParser.TryParseParameters(
            "<｜DSML｜ parameter name=\"recursive\" string=\"false\">True</｜DSML｜ parameter>", out _));
        // A marked string stays one where the schema allows a string.
        Assert.True(DeepSeek41OutputParser.TryParseParameters(
            "<｜DSML｜ parameter name=\"path\" string=\"true\">123</｜DSML｜ parameter>", out var arguments,
            new ToolArgumentTyper(ListDir()), "list_dir"));
        Assert.Equal("123", arguments["path"]);
    }

    // ---------------------------------------------------------------- Harmony, Inkling 2 (JSON bodies)

    [Theory]
    [InlineData(1)]
    [InlineData(10)]
    [InlineData(4096)]
    public void Harmony_MistypedJsonIsTypedByTheSchema(int chunk)
    {
        const string raw = "<|channel|>commentary to=functions.list_dir <|constrain|>json<|message|>"
            + "{\"path\":7,\"recursive\":\"True\",\"limit\":\"20\"}";
        Assert.Equal("{\"path\":\"7\",\"recursive\":true,\"limit\":20}",
            Json(Assert.Single(Parse("gptoss", ListDir(), raw, chunk).Calls).Arguments));
        Assert.Equal("{\"path\":7,\"recursive\":\"True\",\"limit\":\"20\"}",
            Json(Assert.Single(Parse("gptoss", null, raw, chunk).Calls).Arguments));
    }

    [Fact]
    public void Inkling2_MistypedJsonIsTypedByTheSchema()
    {
        const string body = "{\"name\":\"list_dir\",\"args\":{\"path\":7,\"recursive\":\"True\",\"limit\":\"20\"}}";
        var typed = Inkling2OutputParser.BuildCall("list_dir", body, new ToolArgumentTyper(ListDir()));
        Assert.Equal("{\"path\":\"7\",\"recursive\":true,\"limit\":20}", Json(typed!.Arguments));
        Assert.Equal("{\"path\":7,\"recursive\":\"True\",\"limit\":\"20\"}", Json(Inkling2OutputParser.BuildCall("list_dir", body)!.Arguments));
    }

    // ---------------------------------------------------------------- history

    [Fact]
    public void ATypedBooleanRendersBackAsTheModelWroteIt()
    {
        // Qwen's template writes a scalar argument with Python's str(): the boolean the parser
        // now returns renders as the "True" the model generated, so the next turn's prompt
        // repeats the reply token for token (and the KV prefix is reused).
        var call = Assert.Single(Parse("qwen4exp", ListDir(), QwenListDir).Calls);
        List<ChatMessage> messages = [new() { Role = "assistant", ToolCalls = [call] }];
        const string template = "{% for name, value in messages[0].tool_calls[0].function.arguments|items %}"
            + "{% set value = value | tojson if value is mapping or (value is sequence and value is not string) else value | string %}"
            + "<parameter={{ name }}>\n{{ value }}\n</parameter>\n{% endfor %}";
        Assert.Equal("<parameter=path>\nnotes\n</parameter>\n<parameter=recursive>\nTrue\n</parameter>",
            ChatTemplate.RenderFromGgufTemplate(template, messages, architecture: "tool-argument-typing-test"));
    }
}
