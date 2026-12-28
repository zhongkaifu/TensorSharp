using System.Text;
using System.Text.Json;
using TensorSharp.Server.StreamingWriters;

namespace InferenceWeb.Tests;

public class StructuredOutputTests
{
    [Fact]
    public void PromptInjection_KeepsLeadingMessageMarkerAtOriginalContentBoundary()
    {
        const string stablePreamble = "Stable prefix.";
        var message = new ChatMessage
        {
            Role = "system",
            Content = stablePreamble + "   ",
            CacheControl = new CacheControlMarker(),
            ContentCacheBreakpoints = new List<int> { 6 },
        };

        ChatMessage injected = StructuredOutputPrompt.Apply(
            new List<ChatMessage> { message }, StructuredOutputFormat.JsonObject())[0];

        Assert.Null(injected.CacheControl);
        Assert.Equal(new[] { 6, stablePreamble.Length }, injected.ContentCacheBreakpoints);
        Assert.StartsWith(stablePreamble + "\n\n", injected.Content, StringComparison.Ordinal);
        Assert.NotNull(message.CacheControl);
    }

    [Fact]
    public void PromptInjection_ClampsTrailingWhitespaceMarkersBeforeInstruction()
    {
        const string stablePreamble = "Stable prefix.";
        string contentWithWhitespace = stablePreamble + " \t  ";
        var message = new ChatMessage
        {
            Role = "developer",
            Content = contentWithWhitespace,
            CacheControl = new CacheControlMarker(),
            ContentCacheBreakpoints = new List<int>
            {
                contentWithWhitespace.Length,
                3,
                stablePreamble.Length + 1,
                3,
            },
        };

        ChatMessage injected = StructuredOutputPrompt.Apply(
            new List<ChatMessage> { message }, StructuredOutputFormat.JsonObject())[0];

        Assert.Equal(new[] { 3, stablePreamble.Length }, injected.ContentCacheBreakpoints);
        Assert.Null(injected.CacheControl);
        Assert.Equal(
            new[] { contentWithWhitespace.Length, 3, stablePreamble.Length + 1, 3 },
            message.ContentCacheBreakpoints);
    }

    [Fact]
    public void PromptClone_PreservesCacheMarkersAndConversationMetadata()
    {
        var message = new ChatMessage
        {
            Role = "assistant",
            Content = "earlier answer",
            RawOutputTokens = new List<int> { 11, 12 },
            RawPromptTrailingWhitespace = "\n",
            CacheControl = new CacheControlMarker { Type = "ephemeral" },
            ContentCacheBreakpoints = new List<int> { 4 },
            TextFilePaths = new List<string> { "/tmp/input.txt" },
            TextFileNames = new List<string> { "input.txt" },
            ToolCallId = "call-1",
        };

        List<ChatMessage> result = StructuredOutputPrompt.Apply(
            new List<ChatMessage> { message }, StructuredOutputFormat.JsonObject());

        ChatMessage clone = result[1];
        Assert.NotSame(message, clone);
        Assert.Equal(new[] { 11, 12 }, clone.RawOutputTokens);
        Assert.Equal("\n", clone.RawPromptTrailingWhitespace);
        Assert.Equal(new[] { 4 }, clone.ContentCacheBreakpoints);
        Assert.Equal("ephemeral", clone.CacheControl?.Type);
        Assert.Equal(new[] { "/tmp/input.txt" }, clone.TextFilePaths);
        Assert.Equal(new[] { "input.txt" }, clone.TextFileNames);
        Assert.Equal("call-1", clone.ToolCallId);
    }

    // Stream a model output in many small fragments through the json_object
    // streaming filter and return the concatenation actually sent to the client.
    private static string FeedInChunks(string modelOutput, int chunkSize = 3)
    {
        var filter = new StreamingJsonObjectFilter();
        var sb = new StringBuilder();
        for (int i = 0; i < modelOutput.Length; i += chunkSize)
            sb.Append(filter.Feed(modelOutput.Substring(i, System.Math.Min(chunkSize, modelOutput.Length - i))));
        return sb.ToString();
    }

    [Fact]
    public void StreamingJsonFilterStripsCodeFencesAndTrailingTags()
    {
        // Exactly the messy shape observed live (markdown fence + a leaked
        // Gemma channel tag after the object).
        string raw = "```json\n{\n  \"name\": \"Mars\",\n  \"diameter_km\": 6779,\n  \"has_moons\": true\n}\n```<channel|>";
        string streamed = FeedInChunks(raw);

        using var doc = JsonDocument.Parse(streamed); // must be valid JSON
        Assert.Equal("Mars", doc.RootElement.GetProperty("name").GetString());
        Assert.DoesNotContain("```", streamed, System.StringComparison.Ordinal);
        Assert.DoesNotContain("channel", streamed, System.StringComparison.Ordinal);
    }

    [Fact]
    public void StreamingJsonFilterKeepsBracesInsideStrings()
    {
        string raw = "prefix {\"text\": \"a } b { c\", \"n\": 1} trailing";
        string streamed = FeedInChunks(raw, chunkSize: 1);

        using var doc = JsonDocument.Parse(streamed);
        Assert.Equal("a } b { c", doc.RootElement.GetProperty("text").GetString());
        Assert.Equal("""{"text": "a } b { c", "n": 1}""", streamed);
    }

    [Fact]
    public void StreamingJsonFilterStopsAtFirstBalancedObject()
    {
        var filter = new StreamingJsonObjectFilter();
        string emitted = filter.Feed("{\"a\":1}{\"b\":2}");
        Assert.Equal("""{"a":1}""", emitted);
        Assert.True(filter.Done);
        Assert.Equal("", filter.Feed("more text")); // nothing after close
    }


    /// <summary>
    /// The generation-prompt logic of the Qwen 3.5 GGUF template, verbatim: the
    /// closed empty block when thinking is explicitly off, the open one otherwise.
    /// </summary>
    private const string Qwen35GenerationPromptTemplate =
        "{%- for message in messages %}" +
        "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}" +
        "{%- endfor %}" +
        "{%- if add_generation_prompt %}" +
        "{{- '<|im_start|>assistant\\n' }}" +
        "{%- if enable_thinking is defined and enable_thinking is false %}" +
        "{{- '<think>\\n\\n</think>\\n\\n' }}" +
        "{%- else %}" +
        "{{- '<think>\\n' }}" +
        "{%- endif %}" +
        "{%- endif %}";

    [Fact]
    public void Qwen35ThinkingOffRendersTheShippedTemplatesClosedBlock()
    {
        // The template tests `enable_thinking is defined and enable_thinking is
        // false`. With the flag left undefined when false, the ELSE branch rendered
        // thinking ON for a request that asked for it off — which is why the hardcoded
        // renderer used to be substituted, with a prompt that differed from the
        // template's from the first tool declaration on.
        var turn = new List<ChatMessage>
        {
            new() { Role = "user", Content = "What is the tallest mountain in the world?" }
        };
        string off = ChatTemplate.RenderFromGgufTemplate(
            Qwen35GenerationPromptTemplate, turn, addGenerationPrompt: true, architecture: "qwen35", enableThinking: false);
        string on = ChatTemplate.RenderFromGgufTemplate(
            Qwen35GenerationPromptTemplate, turn, addGenerationPrompt: true, architecture: "qwen35", enableThinking: true);

        Assert.EndsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n", off, StringComparison.Ordinal);
        Assert.EndsWith("<|im_start|>assistant\n<think>\n", on, StringComparison.Ordinal);
        // Everything before the generation prompt is one and the same prompt, so the
        // KV cache serves both modes of the same conversation.
        Assert.Equal(
            off[..off.IndexOf("<|im_start|>assistant", StringComparison.Ordinal)],
            on[..on.IndexOf("<|im_start|>assistant", StringComparison.Ordinal)]);
    }

    [Fact]
    public void Qwen35HardcodedRendererPrintsToolsExactlyAsTheTemplatesToJsonDoes()
    {
        // The hardcoded renderer is the fallback for a GGUF without a template. It
        // used to pretty-print the tool declarations where the template prints them
        // compact, so the two could never share a cached prefix.
        var tools = new List<ToolFunction>
        {
            new()
            {
                Name = "shell",
                Description = "Run a command.",
                Parameters = new Dictionary<string, ToolParameter>
                {
                    ["command"] = new() { Type = "string", Description = "The command line." },
                    ["timeout"] = new() { Type = "integer", Description = "Seconds." },
                },
                Required = new List<string> { "command" },
            },
        };
        // The user text is rendered too, or the dropped-user-message guard abandons
        // the template for the hardcoded renderer and this would compare it to itself.
        const string toolsTemplate =
            "{%- for m in messages %}{{ m.content }}{%- endfor %}{{ '|SEP|' }}{%- for tool in tools %}{{ tool | tojson }}{%- endfor %}";
        string rendered = ChatTemplate.RenderFromGgufTemplate(
            toolsTemplate,
            new List<ChatMessage> { new() { Role = "user", Content = "x" } },
            addGenerationPrompt: false, architecture: null, tools: tools, enableThinking: false);
        string fromTemplate = rendered[(rendered.IndexOf("|SEP|", StringComparison.Ordinal) + 5)..];
        string hardcoded = ChatTemplate.RenderQwen35(
            new List<ChatMessage> { new() { Role = "user", Content = "x" } },
            addGenerationPrompt: true, enableThinking: false, tools: tools);

        // The hardcoded renderer opens its own system turn for the tools and prints
        // each declaration on its own line; the text of the declaration is the point.
        Assert.Contains("<tools>\n" + fromTemplate + "\n</tools>", hardcoded, StringComparison.Ordinal);
        Assert.StartsWith("{\"type\": \"function\", \"function\": {\"name\": \"shell\"", fromTemplate, StringComparison.Ordinal);
    }

    [Fact]
    public void ParserAcceptsDocumentedChatCompletionsJsonSchemaShape()
    {
        using var body = JsonDocument.Parse("""
        {
          "response_format": {
            "type": "json_schema",
            "json_schema": {
              "name": "research_paper_extraction",
              "strict": true,
              "schema": {
                "type": "object",
                "properties": {
                  "title": { "type": "string" }
                },
                "required": ["title"],
                "additionalProperties": false
              }
            }
          }
        }
        """);

        bool ok = OpenAIResponseFormatParser.TryParse(body.RootElement, out var format, out var error);

        Assert.True(ok);
        Assert.Null(error);
        Assert.NotNull(format);
        Assert.Equal(StructuredOutputKind.JsonSchema, format!.Kind);
        Assert.Equal("research_paper_extraction", format.Name);
        Assert.True(format.Strict);
    }

    [Fact]
    public void JsonSchemaValidationRejectsRootAnyOfAndMissingRequired()
    {
        var format = StructuredOutputFormat.JsonSchema("bad_schema", """
        {
          "anyOf": [
            {
              "type": "object",
              "properties": {
                "answer": { "type": "string" }
              },
              "required": [],
              "additionalProperties": false
            }
          ]
        }
        """);

        var validation = StructuredOutputValidator.ValidateSchema(format);

        Assert.False(validation.IsValid);
        Assert.Contains(validation.Errors, e => e.Contains("root schema", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(validation.Errors, e => e.Contains("required", StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>Whether every reply of a schema is an object, which a stream of one can carry.</summary>
    [Theory]
    [InlineData("""{"type":"object"}""", true)]
    [InlineData("""{"$ref":"#/$defs/item","$defs":{"item":{"type":"object"}}}""", true)]
    [InlineData("""{"type":["object","null"]}""", false)]
    [InlineData("""{"type":["object"]}""", false)]   // (valid, but read as any list of types)
    [InlineData("""{"$ref":"#/$defs/item","$defs":{"item":{"type":["null","object"]}}}""", false)]
    [InlineData("""{"$ref":"#/$defs/none"}""", false)]
    [InlineData("""{"$ref":"#"}""", false)]
    [InlineData("""{"$ref":5}""", false)]
    [InlineData("""{"properties":{}}""", false)]
    [InlineData("""{"type":"array"}""", false)]
    [InlineData("""true""", false)]
    [InlineData("""{"type":""", false)]
    public void ASchemaThatAllowsOnlyObjectsIsKnown(string schema, bool only)
        => Assert.Equal(only, StructuredOutputValidator.AllowsOnlyObjects(StructuredOutputFormat.JsonSchema("s", schema)));

    [Fact]
    public void JsonSchemaValidationRequiresStrictAndAdditionalPropertiesFalse()
    {
        var format = StructuredOutputFormat.JsonSchema("weather", """
        {
          "type": "object",
          "properties": {
            "city": { "type": "string" }
          },
          "required": ["city"]
        }
        """, strict: false);

        var validation = StructuredOutputValidator.ValidateSchema(format);

        Assert.False(validation.IsValid);
        Assert.Contains(validation.Errors, e => e.Contains("strict", StringComparison.OrdinalIgnoreCase));
        Assert.Contains(validation.Errors, e => e.Contains("additionalProperties", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void JsonObjectNormalizationExtractsCodeFencedJson()
    {
        var normalized = StructuredOutputValidator.NormalizeOutput("""
        Here you go:

        ```json
        {
          "answer": 5
        }
        ```
        """, StructuredOutputFormat.JsonObject());

        Assert.True(normalized.IsValid, normalized.ErrorMessage);
        Assert.Equal("""{"answer":5}""", normalized.NormalizedContent);
    }

    [Fact]
    public void JsonSchemaNormalizationDropsExtrasFillsNullableFieldsAndPreservesSchemaOrder()
    {
        var format = StructuredOutputFormat.JsonSchema("result", """
        {
          "type": "object",
          "properties": {
            "answer": { "type": "string" },
            "optional_note": { "type": ["string", "null"] },
            "done": { "type": "boolean" }
          },
          "required": ["answer", "optional_note", "done"],
          "additionalProperties": false
        }
        """);

        var normalized = StructuredOutputValidator.NormalizeOutput("""
        {
          "done": true,
          "extra": "remove me",
          "answer": "ok"
        }
        """, format);

        Assert.True(normalized.IsValid, normalized.ErrorMessage);
        Assert.Equal("""{"answer":"ok","optional_note":null,"done":true}""", normalized.NormalizedContent);
    }

    [Fact]
    public void JsonSchemaNormalizationSupportsDefsAndAnyOf()
    {
        var format = StructuredOutputFormat.JsonSchema("container", """
        {
          "type": "object",
          "properties": {
            "item": {
              "anyOf": [
                { "$ref": "#/$defs/person" },
                {
                  "type": "object",
                  "properties": {
                    "city": { "type": "string" }
                  },
                  "required": ["city"],
                  "additionalProperties": false
                }
              ]
            }
          },
          "$defs": {
            "person": {
              "type": "object",
              "properties": {
                "name": { "type": "string" },
                "age": { "type": "integer" }
              },
              "required": ["name", "age"],
              "additionalProperties": false
            }
          },
          "required": ["item"],
          "additionalProperties": false
        }
        """);

        var normalized = StructuredOutputValidator.NormalizeOutput("""
        {
          "item": {
            "age": 30,
            "name": "Ada",
            "ignored": true
          }
        }
        """, format);

        Assert.True(normalized.IsValid, normalized.ErrorMessage);
        Assert.Equal("""{"item":{"name":"Ada","age":30}}""", normalized.NormalizedContent);
    }

    /// <summary>Bounds with nothing between them are refused with the request, wherever they stand. No grammar can be written for them, so
    /// the reply was held to the types alone.</summary>
    [Theory]
    [InlineData("\"type\":\"string\",\"minLength\":4,\"maxLength\":2", false)]
    [InlineData("\"type\":\"string\",\"minLength\":2,\"maxLength\":2", true)]
    [InlineData("\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":3,\"maxItems\":1", false)]
    [InlineData("\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":0,\"maxItems\":0", true)]
    [InlineData("\"type\":\"number\",\"minimum\":1.5,\"maximum\":1.25", false)]
    [InlineData("\"type\":\"integer\",\"minimum\":-3,\"maximum\":-2", true)]
    public void BoundsWithNothingBetweenThem_AreRefused(string keywords, bool taken)
    {
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", "{\"type\":\"object\",\"properties\":{\"x\":{\"anyOf\":[{\"type\":\"null\"},{"
            + keywords + "}]}},\"required\":[\"x\"],\"additionalProperties\":false}");
        StructuredOutputSchemaValidationResult validation = StructuredOutputValidator.ValidateSchema(format);
        Assert.Equal(taken, validation.IsValid);
        if (!taken) Assert.Contains("is greater than", Assert.Single(validation.Errors), StringComparison.Ordinal);
    }

    /// <summary>
    /// A reference that leads back to itself with no value between describes nothing. Following it to hold a reply against the
    /// schema never ended: the stack ran out, which ends the process and every request in it. Such a schema is refused with
    /// the request.
    /// </summary>
    [Theory]
    [InlineData("""{"$ref":"#"}""")]
    [InlineData("""{"$ref":"#/$defs/a","$defs":{"a":{"$ref":"#/$defs/a"}}}""")]
    [InlineData("""{"type":"object","properties":{"x":{"$ref":"#/$defs/a"}},"required":["x"],"additionalProperties":false,"$defs":{"a":{"$ref":"#/$defs/a"}}}""")]
    [InlineData("""{"type":"object","properties":{"x":{"$ref":"#/$defs/a"}},"required":["x"],"additionalProperties":false,"$defs":{"a":{"anyOf":[{"$ref":"#/$defs/b"},{"type":"null"}]},"b":{"anyOf":[{"$ref":"#/$defs/a"},{"type":"string"}]}}}""")]
    [InlineData("""{"type":"object","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false,"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}}}""")]
    public void ASchemaThatRefersToItselfWithNoValueBetween_IsRefused(string schema)
    {
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", schema);
        StructuredOutputSchemaValidationResult validation = StructuredOutputValidator.ValidateSchema(format);
        Assert.False(validation.IsValid);
        Assert.Contains(validation.Errors, e => e.Contains("leads back to itself", StringComparison.Ordinal));
        Assert.False(StructuredOutputValidator.NormalizeOutput("""{"x":null}""", format).IsValid);
    }

    /// <summary>A schema that refers to itself through a property or an item is a recursive one, a tree or a list: it is taken,
    /// and replies are held against it at every level.</summary>
    [Fact]
    public void ARecursiveSchema_IsTaken_AndHoldsAtEveryLevel()
    {
        StructuredOutputFormat tree = StructuredOutputFormat.JsonSchema("tree", """
        {
          "type": "object",
          "properties": {
            "name": { "type": "string" },
            "children": { "type": "array", "items": { "$ref": "#" } }
          },
          "required": ["name", "children"],
          "additionalProperties": false,
          "$defs": { "self": { "$ref": "#" } }
        }
        """);
        Assert.True(StructuredOutputValidator.ValidateSchema(tree).IsValid, StructuredOutputValidator.ValidateSchema(tree).ErrorMessage);
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput(
            """{"name":"a","children":[{"children":[],"name":"b"},{"name":"c","children":[{"name":"d","children":[],"note":1}]}]}""", tree);
        Assert.True(reply.IsValid, reply.ErrorMessage);
        Assert.Equal("""{"name":"a","children":[{"name":"b","children":[]},{"name":"c","children":[{"name":"d","children":[]}]}]}""",
            reply.NormalizedContent);
        Assert.False(StructuredOutputValidator.NormalizeOutput("""{"name":"a","children":[{"name":"b","children":[{"name":5,"children":[]}]}]}""", tree).IsValid);

        StructuredOutputFormat list = StructuredOutputFormat.JsonSchema("list", """
        {
          "type": "object",
          "properties": { "head": { "$ref": "#/$defs/cell" } },
          "required": ["head"],
          "additionalProperties": false,
          "$defs": {
            "cell": {
              "type": "object",
              "properties": {
                "value": { "type": "integer" },
                "next": { "anyOf": [{ "$ref": "#/$defs/cell" }, { "type": "null" }] }
              },
              "required": ["value", "next"],
              "additionalProperties": false
            }
          }
        }
        """);
        Assert.True(StructuredOutputValidator.ValidateSchema(list).IsValid, StructuredOutputValidator.ValidateSchema(list).ErrorMessage);
        reply = StructuredOutputValidator.NormalizeOutput("""{"head":{"value":1,"next":{"value":2,"extra":true}}}""", list);
        Assert.True(reply.IsValid, reply.ErrorMessage);
        Assert.Equal("""{"head":{"value":1,"next":{"value":2,"next":null}}}""", reply.NormalizedContent);
    }

    /// <summary>A checked reply is the text that the model wrote, not its characters' numbers: a client shows it, and sends it back with
    /// the next turn.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ACheckedReply_KeepsItsCharacters(bool schema)
    {
        const string Reply = "{\"mood\":\"正面 😀 R&D　don't \\\"x\\\" \\\\ \\n\",\"n\":1.50}";
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput(Reply.Replace("正", "\\u6b63").Replace(",", " , "), schema
            ? StructuredOutputFormat.JsonSchema("s", "{\"type\":\"object\",\"properties\":{\"mood\":{\"type\":\"string\"},\"n\":{\"type\":\"number\"}},\"required\":[\"mood\",\"n\"],\"additionalProperties\":false}")
            : StructuredOutputFormat.JsonObject());
        Assert.True(reply.IsValid, reply.ErrorMessage);
        Assert.Equal(Reply, reply.NormalizedContent);
    }

    /// <summary>
    /// Of the variants that take a value the one counts that takes it as it is. The first made up a null that only it has, or left out a
    /// field that only a later one knows. Where all of them change the value it is the one that leaves out the least, then that which fills
    /// in the least.
    /// </summary>
    [Theory]
    [InlineData("""{"a":"x"}""", """{"a":"x"}""")]
    [InlineData("""{"a":"x","b":5}""", """{"a":"x","b":5}""")]
    [InlineData("""{"a":"x","c":1,"n":null,"m":null}""", """{"a":"x","c":1,"n":null,"m":null}""")]
    [InlineData("""{"a":"x","c":1}""", """{"a":"x","c":1,"n":null,"m":null}""")]
    [InlineData("""{"a":"x","b":5,"z":0}""", """{"a":"x","b":5}""")]
    [InlineData("""{"a":"x","z":0}""", """{"a":"x"}""")]
    [InlineData("""{"c":1}""", null)]
    public void OfSeveralVariants_TheOneThatFitsBestIsTaken(string value, string? kept)
    {
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", """
        {
          "type": "object",
          "properties": { "v": { "type": "array", "items": { "anyOf": [
            { "type": "object", "properties": { "a": { "type": "string" }, "c": { "type": ["integer", "null"] }, "n": { "type": ["string", "null"] }, "m": { "type": "null" } },
              "required": ["a", "c", "n", "m"], "additionalProperties": false },
            { "type": "object", "properties": { "a": { "type": "string" } }, "required": ["a"], "additionalProperties": false },
            { "type": "object", "properties": { "a": { "type": "string" }, "b": { "type": "integer" } }, "required": ["a", "b"], "additionalProperties": false }
          ] } } },
          "required": ["v"],
          "additionalProperties": false
        }
        """);
        Assert.True(StructuredOutputValidator.ValidateSchema(format).IsValid, StructuredOutputValidator.ValidateSchema(format).ErrorMessage);
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput("{\"v\":[{\"a\":\"\"}," + value + "]}", format);
        Assert.Equal(kept != null, reply.IsValid);
        if (kept != null) Assert.Equal("{\"v\":[{\"a\":\"\"}," + kept + "]}", reply.NormalizedContent);
    }

    private const string A = """{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}""";
    private const string AB = """{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"}},"required":["a","b"],"additionalProperties":false}""";
    private const string AC = """{"type":"object","properties":{"a":{"type":"integer"},"c":{"type":"null"}},"required":["a","c"],"additionalProperties":false}""";
    private const string AD = """{"type":"object","properties":{"a":{"type":"integer"},"d":{"type":"null"}},"required":["a","d"],"additionalProperties":false}""";

    /// <summary>What is left out or filled in counts for the value wherever it lies in it, and of two variants that change as much the first is
    /// taken. A value that the schema lists is the one that is made, null where the type allows it, and what a definition allows to be null is
    /// filled in.</summary>
    [Theory]
    [InlineData("{\"anyOf\":[" + A + "," + AB + "]}", """{"a":1,"b":2}""", """{"a":1,"b":2}""")]
    [InlineData("{\"anyOf\":[{\"type\":\"array\",\"items\":" + A + "},{\"type\":\"array\",\"items\":" + AB + "}]}", """[{"a":1,"b":2}]""", """[{"a":1,"b":2}]""")]
    [InlineData("{\"anyOf\":[{\"type\":\"object\",\"properties\":{\"o\":" + A + "},\"required\":[\"o\"],\"additionalProperties\":false},"
        + "{\"type\":\"object\",\"properties\":{\"o\":" + AB + "},\"required\":[\"o\"],\"additionalProperties\":false}]}", """{"o":{"a":1,"b":2}}""", """{"o":{"a":1,"b":2}}""")]
    [InlineData("{\"anyOf\":[" + AC + "," + AD + "]}", """{"a":1}""", """{"a":1,"c":null}""")]
    [InlineData("""{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false,"enum":[{"a":1},{"a":2}]}""", """{"a":1,"z":0}""", """{"a":1}""")]
    [InlineData("""{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false,"enum":[{"a":1},{"a":2}]}""", """{"a":3}""", null)]
    [InlineData("""{"type":["string","null"],"enum":["x","y"]}""", "null", "null")]
    [InlineData("""{"type":["string","null"],"enum":["x","y"]}""", "\"z\"", null)]
    [InlineData("""{"type":"object","properties":{"m":{"$ref":"#/$defs/maybe"}},"required":["m"],"additionalProperties":false}""", "{}", """{"m":null}""")]
    [InlineData("""{"type":"object","properties":{"m":{"$ref":"#/$defs/one"}},"required":["m"],"additionalProperties":false}""", "{}", null)]
    public void WhatIsChanged_CountsWhereverItLies(string schema, string value, string? kept)
    {
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", "{\"type\":\"object\",\"properties\":{\"v\":" + schema
            + "},\"required\":[\"v\"],\"additionalProperties\":false,\"$defs\":{\"maybe\":{\"type\":[\"string\",\"null\"]},\"one\":{\"type\":\"string\"}}}");
        Assert.True(StructuredOutputValidator.ValidateSchema(format).IsValid, StructuredOutputValidator.ValidateSchema(format).ErrorMessage);
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput("{\"v\":" + value + "}", format);
        Assert.Equal((kept != null, kept == null ? null : "{\"v\":" + kept + "}"), (reply.IsValid, reply.IsValid ? reply.NormalizedContent : null));
    }

    /// <summary>Where a variant takes a value with something of it left out, a better one is sought among the others, but not until no time is left
    /// for the rest of the reply.</summary>
    [Fact]
    public void ABetterVariant_IsNotSoughtWithoutEnd()
    {
        static string With(string items, string more, string required) => "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"array\",\"items\":" + items + "}" + more
            + "},\"required\":[" + required + "],\"additionalProperties\":false}";
        string slow = "{\"anyOf\":[" + string.Concat(Enumerable.Repeat("{\"type\":\"integer\"},", 5_000)) + "{\"type\":\"string\"}]}";
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", "{\"type\":\"object\",\"properties\":{\"v\":{\"anyOf\":[" + With("{\"type\":\"string\"}", "", "\"x\"") + ","
            + With(slow, ",\"z\":{\"type\":\"integer\"}", "\"x\",\"z\"") + "]},\"n\":{\"type\":\"integer\"}},\"required\":[\"v\",\"n\"],\"additionalProperties\":false}");
        Assert.True(StructuredOutputValidator.ValidateSchema(format).IsValid, StructuredOutputValidator.ValidateSchema(format).ErrorMessage);
        static string Texts(int count) => "{\"v\":{\"x\":[" + string.Join(",", Enumerable.Repeat("\"a\"", count)) + "]";
        foreach ((int texts, bool sought) in new[] { (10, true), (10_000, false) })
        {
            StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput(Texts(texts) + ",\"z\":1},\"n\":2}", format);
            Assert.Equal((true, Texts(texts) + (sought ? ",\"z\":1" : "") + "},\"n\":2}"), (reply.IsValid, reply.NormalizedContent));
        }
    }

    /// <summary>
    /// What a <c>oneOf</c>, an <c>allOf</c> or a list of values says of an object that has no properties of its own is not checked, and so
    /// nothing of the object is left out: {} was all that came back of it. One that is described as having none has none.
    /// </summary>
    [Theory]
    [InlineData("\"oneOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":[\"a\"],\"additionalProperties\":false}],", true)]
    [InlineData("\"properties\":{},\"allOf\":[{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":[\"a\"],\"additionalProperties\":false}],", true)]
    [InlineData("\"enum\":[{\"a\":\"x\"},{\"a\":\"y\"}],", true)]
    [InlineData("\"const\":{\"a\":\"x\"},", true)]
    [InlineData("\"properties\":{},", false)]
    [InlineData("", false)]
    public void AnObjectWithoutPropertiesOfItsOwn_IsKeptWhereItIsDescribedElsewhere(string keywords, bool kept)
    {
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", "{\"type\":\"object\",\"properties\":{\"v\":{\"type\":\"object\"," + keywords
            + "\"required\":[],\"additionalProperties\":false}},\"required\":[\"v\"],\"additionalProperties\":false}");
        Assert.True(StructuredOutputValidator.ValidateSchema(format).IsValid, StructuredOutputValidator.ValidateSchema(format).ErrorMessage);
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput("{\"v\":{\"a\":\"x\"}}", format);
        Assert.True(reply.IsValid, reply.ErrorMessage);
        Assert.Equal(kept ? "{\"v\":{\"a\":\"x\"}}" : "{\"v\":{}}", reply.NormalizedContent);
    }

    /// <summary>A number comes back as the one that was written. Of <c>["integer", "number"]</c> the first refused 1.5 and made 1e300 the
    /// highest integer of 64 bits, as did an integer with more digits than those hold. One with a fraction is no integer, however small a
    /// part of it that is: 9007199254740992.5 went through as one, the fraction with it.</summary>
    [Theory]
    [InlineData("[\"integer\",\"number\"]", "1.5", "1.5")]
    [InlineData("[\"integer\",\"number\"]", "1e300", "1e300")]
    [InlineData("[\"number\",\"null\"]", "12345678901234567890.5", "12345678901234567890.5")]
    [InlineData("\"integer\"", "340282366920938463463374607431768211455", "340282366920938463463374607431768211455")]
    [InlineData("\"integer\"", "-1e20", "-1e20")]
    [InlineData("\"integer\"", "7.0", "7")]
    [InlineData("\"integer\"", "6.9999999999999", "7")]
    [InlineData("\"integer\"", "70e-1", "7")]
    [InlineData("\"integer\"", "0.0e5", "0")]
    [InlineData("\"integer\"", "9007199254740993.0", "9007199254740993")]
    [InlineData("\"integer\"", "-9223372036854775806.0", "-9223372036854775806")]
    [InlineData("\"integer\"", "12345678901234567890.0", "12345678901234567890.0")]
    [InlineData("\"integer\"", "123456789012345678901234567890120e-1", "123456789012345678901234567890120e-1")]
    [InlineData("\"integer\"", "1e400", "1e400")]
    [InlineData("\"integer\"", "1.5", null)]
    [InlineData("\"integer\"", "4503599627370497.25", null)]
    [InlineData("\"integer\"", "9007199254740992.5", null)]
    [InlineData("\"integer\"", "-9007199254740992.5", null)]
    [InlineData("\"integer\"", "12345678901234567890123456789012.5", null)]
    [InlineData("\"integer\"", "123456789012345678901234567890125e-1", null)]
    public void ANumber_StaysTheOneThatWasWritten(string type, string number, string? kept)
    {
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", "{\"type\":\"object\",\"properties\":{\"v\":{\"type\":" + type
            + "}},\"required\":[\"v\"],\"additionalProperties\":false}");
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput("{\"v\":" + number + "}", format);
        Assert.Equal((kept != null, kept == null ? "" : "{\"v\":" + kept + "}"), (reply.IsValid, reply.NormalizedContent));
    }

    /// <summary>
    /// The reply is the first object of its text, whole. Of one that was cut off, or that cannot be read, an object that lies within it
    /// was taken for the reply, and of a list its last cell. Half of a surrogate pair, which JSON can write and no text can hold, is no
    /// reason: it reads as an unknown character.
    /// </summary>
    [Theory]
    [InlineData("""{"name":"a","next":{"name":"b","next":null}""", null)]
    [InlineData("""{"name":"a",,"next":{"name":"b","next":null}}""", null)]
    [InlineData("""Of the set {x} it is {"name":"a","next":null}, not {"name":"b","next":null}.""", """{"name":"a","next":null}""")]
    [InlineData("""A { opens it: {"name":"a","next":null}""", """{"name":"a","next":null}""")]
    [InlineData("""{"name":} {"name":"a","next":{"name":"b","next":null}}""", """{"name":"a","next":{"name":"b","next":null}}""")]
    [InlineData("""{"name":"a\ud800","next":{"name":"b","next":null}}""", "{\"name\":\"a\ufffd\",\"next\":{\"name\":\"b\",\"next\":null}}")]
    [InlineData("""{"name":"Write ```{}``` there","next":""", null)]
    [InlineData("""It is {"name":"Write ```{}``` there","next":null}.""", """{"name":"Write ```{}``` there","next":null}""")]
    [InlineData("""Not {"name":"a","next":null} but ```json {"name":"b","next":null}``` it is.""", """{"name":"b","next":null}""")]
    [InlineData("""It is {"name":"a","next":null} or ```json {"name":"b","next":{"name":"c","next":null}""", null)]
    [InlineData("""```json {"name":"a","next":null}``` or ```json {"name":"b","next":null}```""", """{"name":"a","next":null}""")]
    public void APartOfTheReply_IsNotTheReply(string text, string? read)
    {
        StructuredOutputFormat list = StructuredOutputFormat.JsonSchema("s",
            """{"type":"object","properties":{"name":{"type":"string"},"next":{"anyOf":[{"$ref":"#"},{"type":"null"}]}},"required":["name","next"],"additionalProperties":false}""");
        foreach (StructuredOutputFormat format in new[] { list, StructuredOutputFormat.JsonObject() })
        {
            StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput(text, format);
            Assert.Equal((read != null, read ?? ""), (reply.IsValid, reply.NormalizedContent));
        }
    }

    /// <summary>What a model wrote is read with whole characters: <see cref="JsonElement.GetString"/> throws at half of a surrogate pair.</summary>
    [Theory]
    [InlineData("\\ud83d\\ude00", "\ud83d\ude00")]
    [InlineData("\\uD83Dx\\n", "\ufffdx\n")]
    [InlineData("x\\ude00", "x\ufffd")]
    [InlineData("\\ud83d\\ud83d\\ude00", "\ufffd\ud83d\ude00")]
    [InlineData("\\\\ud83d", "\\ud83d")]
    [InlineData("\\\\\\ud83d", "\\\ufffd")]
    [InlineData("\\u00e9\\ud7ff\\ue000", "\u00e9\ud7ff\ue000")]
    public void HalfOfASurrogatePair_ReadsAsAnUnknownCharacter(string written, string read)
    {
        using JsonDocument document = JsonText.Parse("{\"" + written + "\":[\"" + written + "\"]}");
        JsonProperty property = Assert.Single(document.RootElement.EnumerateObject());
        Assert.Equal((read, read), (property.Name, property.Value[0].GetString()));
        Assert.ThrowsAny<JsonException>(() => JsonText.Parse("\"" + written + "\\ud83"));
    }

    /// <summary>The errors of a schema are a message to a person: sixteen lines, of a schema whose every name is a hundred thousand
    /// characters long as of any other. Each repeated the names on the way to it.</summary>
    [Theory]
    [InlineData("x", 2, 6)]
    [InlineData("x", 1000, 16)]
    [InlineData("\ud83d\ude00", 2, 6)]
    [InlineData("\ud83d\ude00x", 2, 6)]
    public void TheErrorsOfASchema_AreShort(string part, int properties, int errors)
    {
        // (Of each property its type and that it is not required, of both objects the name of their one.)
        string name = string.Concat(Enumerable.Repeat(part, 100_000 / part.Length));
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s",
            "{\"type\":\"object\",\"properties\":{\"" + name + "\":{\"type\":\"object\",\"properties\":{"
            + string.Join(",", Enumerable.Range(0, properties).Select(i => $"\"p{i}\":{{\"type\":\"text\"}}")) + "},\"required\":[\"" + name + "\"],\"additionalProperties\":false}},"
            + "\"required\":[],\"additionalProperties\":false}");
        long before = GC.GetAllocatedBytesForCurrentThread();
        StructuredOutputSchemaValidationResult validation = StructuredOutputValidator.ValidateSchema(format);
        // (Written out for each of the thousand below it, the name comes to 200 MB.)
        Assert.InRange(GC.GetAllocatedBytesForCurrentThread() - before, 0, 50_000_000);
        Assert.Equal(errors, validation.Errors.Count);
        Assert.All(validation.Errors, error => Assert.InRange(error.Length, 1, 1_001));
        Assert.All(validation.Errors, error => Assert.DoesNotContain(error.EnumerateRunes(), rune => rune == Rune.ReplacementChar));
        Assert.Contains(validation.Errors, error => error.Contains("p0: unsupported type `text`", StringComparison.Ordinal));
    }

    /// <summary>What is no schema in a schema is an error of the request, not an exception.</summary>
    [Theory]
    [InlineData("true", "must be a JSON object")]
    [InlineData("""{"$ref":5}""", "must be a non-empty string")]
    [InlineData("""{"type":"array","prefixItems":{"type":"string"},"items":{"type":"string"}}""", "`prefixItems` must be an array")]
    [InlineData("""{"type":"array","prefixItems":[{"type":"text"}],"items":{"type":"string"}}""", "unsupported type `text`")]
    [InlineData("""{"type":"string","enum":["\ud800"]}""", "cannot be read")]
    [InlineData("""{"type":"object","properties":{"\ud800":{"type":"string"}},"required":[],"additionalProperties":false}""", "cannot be read")]
    public void AMalformedPartOfASchema_IsAnErrorOfTheRequest(string property, string error)
    {
        StructuredOutputSchemaValidationResult validation = StructuredOutputValidator.ValidateSchema(StructuredOutputFormat.JsonSchema("s",
            """{"type":"object","properties":{"x":""" + property + """},"required":["x"],"additionalProperties":false}"""));
        Assert.False(validation.IsValid);
        Assert.Contains(validation.Errors, e => e.Contains(error, StringComparison.Ordinal));
    }

    /// <summary>
    /// Definitions that each refer to many others unfold into more schemas than any machine visits, and each item of a list may be held
    /// against as many variants as a schema can have: both kept a request's thread busy without end. The first is refused with the
    /// request, the second with the reply.
    /// </summary>
    [Fact]
    public void ASchemaThatUnfoldsWithoutEnd_IsRefused_InBoundedTime()
    {
        const int references = 300;
        string Refer(string definition) => "{\"anyOf\":[" + string.Join(",", Enumerable.Repeat("{\"$ref\":\"#/$defs/" + definition + "\"}", references)) + "]}";
        StructuredOutputFormat wide = StructuredOutputFormat.JsonSchema("wide",
            "{\"type\":\"object\",\"properties\":{\"x\":" + Refer("a") + "},\"required\":[\"x\"],\"additionalProperties\":false,\"$defs\":{\"a\":"
            + Refer("b") + ",\"b\":" + Refer("c") + ",\"c\":{\"type\":\"string\"}}}");
        var time = System.Diagnostics.Stopwatch.StartNew();
        StructuredOutputSchemaValidationResult validation = StructuredOutputValidator.ValidateSchema(wide);
        Assert.False(validation.IsValid);
        Assert.Contains(validation.Errors, e => e.Contains("at most 100000 schemas", StringComparison.Ordinal));

        StructuredOutputFormat many = StructuredOutputFormat.JsonSchema("many", "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"array\",\"items\":{\"anyOf\":["
            + string.Join(",", Enumerable.Repeat("{\"type\":\"integer\"}", 90_000)) + ",{\"type\":\"string\"}]}}},\"required\":[\"x\"],\"additionalProperties\":false}");
        Assert.True(StructuredOutputValidator.ValidateSchema(many).IsValid, StructuredOutputValidator.ValidateSchema(many).ErrorMessage);
        StructuredOutputNormalizationResult Texts(int count) => StructuredOutputValidator.NormalizeOutput("{\"x\":[" + string.Join(",", Enumerable.Repeat("\"a\"", count)) + "]}", many);
        Assert.True(Texts(3).IsValid, Texts(3).ErrorMessage);
        Assert.Contains("too many attempts", Texts(100_000).ErrorMessage);
        Assert.True(time.Elapsed < TimeSpan.FromSeconds(60), $"took {time.Elapsed.TotalSeconds:F0} s");
    }

    /// <summary>The walk ends with the first enum value too many, however often a definition that lists them is referred to: they were counted
    /// each time, and compared with the limit once the walk was over.</summary>
    [Fact]
    public void AnEnumReferredToManyTimes_IsRefusedAtOnce()
    {
        string Refer(string definition) => "{\"anyOf\":[" + string.Join(",", Enumerable.Repeat("{\"$ref\":\"#/$defs/" + definition + "\"}", 300)) + "]}";
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s",
            "{\"type\":\"object\",\"properties\":{\"x\":" + Refer("a") + "},\"required\":[\"x\"],\"additionalProperties\":false,\"$defs\":{\"a\":"
            + Refer("b") + ",\"b\":{\"type\":\"integer\",\"enum\":[" + string.Join(",", Enumerable.Range(0, 100_000)) + "]}}}");
        var time = System.Diagnostics.Stopwatch.StartNew();
        StructuredOutputSchemaValidationResult validation = StructuredOutputValidator.ValidateSchema(format);
        Assert.Contains("at most 1000 enum values", Assert.Single(validation.Errors));
        Assert.True(time.Elapsed < TimeSpan.FromSeconds(20), $"took {time.Elapsed.TotalSeconds:F0} s");
    }

    /// <summary>The first items of a tuple are held against <c>prefixItems</c> and those after them against <c>items</c>. Held against
    /// <c>items</c> alone, the very document the grammar of such a schema writes was refused.</summary>
    [Theory]
    [InlineData("[7,\"a\"]", true)]
    [InlineData("[7]", true)]
    [InlineData("[7,\"a\",true,false]", true)]
    [InlineData("[\"a\",7]", false)]
    [InlineData("[7,\"a\",\"b\"]", false)]
    public void ATuple_IsHeldAgainstTheSchemasOfItsItems(string tuple, bool conforms)
    {
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", """
        {
          "type": "object",
          "properties": {
            "t": { "type": "array", "prefixItems": [{ "type": "integer" }, { "$ref": "#/$defs/name" }], "items": { "type": "boolean" } }
          },
          "required": ["t"],
          "additionalProperties": false,
          "$defs": { "name": { "type": "string" } }
        }
        """);
        Assert.True(StructuredOutputValidator.ValidateSchema(format).IsValid, StructuredOutputValidator.ValidateSchema(format).ErrorMessage);
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput("{\"t\":" + tuple + "}", format);
        Assert.Equal(conforms, reply.IsValid);
        if (conforms) Assert.Equal("{\"t\":" + tuple + "}", reply.NormalizedContent);
    }

    /// <summary>
    /// A reply of a schema that refers to itself is read as deep as it goes, up to 256 levels. A list of 50 cells had passed for one of
    /// more than 128 levels, for each reference and each variant had counted as one; and past the 64 levels of the JSON reader's own
    /// limit a document was none, or the end of it that has no more was taken for the whole.
    /// </summary>
    [Theory]
    [InlineData(50, true)]
    [InlineData(250, true)]
    [InlineData(300, false)]
    public void ADeepReply_IsReadToItsEnd(int cells, bool read)
    {
        StructuredOutputFormat list = StructuredOutputFormat.JsonSchema("list", """
        {
          "type": "object",
          "properties": { "head": { "$ref": "#/$defs/cell" } },
          "required": ["head"],
          "additionalProperties": false,
          "$defs": {
            "cell": {
              "type": "object",
              "properties": {
                "value": { "type": "integer" },
                "next": { "anyOf": [{ "$ref": "#/$defs/cell" }, { "type": "null" }] }
              },
              "required": ["value", "next"],
              "additionalProperties": false
            }
          }
        }
        """);
        string document = "{\"head\":" + string.Concat(Enumerable.Range(0, cells).Select(i => "{\"value\":" + i + ",\"next\":")) + "null" + new string('}', cells + 1);
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput(document, list);
        Assert.Equal((read, read ? document : ""), (reply.IsValid, reply.NormalizedContent));
        if (!read) return;
        reply = StructuredOutputValidator.NormalizeOutput(document, StructuredOutputFormat.JsonObject());
        Assert.Equal((true, document), (reply.IsValid, reply.NormalizedContent));
    }

    /// <summary>
    /// Variants that differ only at the end of a value are held against it at each level of a nested reply, and each of them against all that
    /// lies below: the work doubled with a level, and from 18 of them on the reply was refused, or came back without what the shorter
    /// variant does not name. What a definition makes of a part of the reply is worked out once.
    /// </summary>
    [Theory]
    [InlineData("\"kind\":{\"const\":\"a\"}", "\"kind\":{\"const\":\"b\"}", "\"kind\":\"b\"")]
    [InlineData("\"name\":{\"type\":\"string\"}", "\"name\":{\"type\":\"string\"},\"size\":{\"type\":\"integer\"}", "\"name\":\"n\",\"size\":3")]
    public void VariantsThatDifferAtTheEnd_AreHeldOnceAgainstEachLevel(string first, string second, string written)
    {
        const string Any = "{\"anyOf\":[{\"$ref\":\"#/$defs/a\"},{\"$ref\":\"#/$defs/b\"},{\"type\":\"null\"}]}";
        static string Node(string properties) => "{\"type\":\"object\",\"properties\":{\"next\":" + Any + "," + properties + "},\"required\":[\"next\","
            + string.Join(",", JsonDocument.Parse("{" + properties + "}").RootElement.EnumerateObject().Select(property => $"\"{property.Name}\"")) + "],\"additionalProperties\":false}";
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", "{\"type\":\"object\",\"properties\":{\"x\":" + Any
            + "},\"required\":[\"x\"],\"additionalProperties\":false,\"$defs\":{\"a\":" + Node(first) + ",\"b\":" + Node(second) + "}}");
        Assert.True(StructuredOutputValidator.ValidateSchema(format).IsValid, StructuredOutputValidator.ValidateSchema(format).ErrorMessage);
        const int Levels = 200;
        string document = "{\"x\":" + string.Concat(Enumerable.Repeat("{\"next\":", Levels)) + "null" + string.Concat(Enumerable.Repeat("," + written + "}", Levels)) + "}";
        var time = System.Diagnostics.Stopwatch.StartNew();
        StructuredOutputNormalizationResult reply = StructuredOutputValidator.NormalizeOutput(document, format);
        Assert.Equal((true, document), (reply.IsValid, reply.NormalizedContent));
        Assert.True(time.Elapsed < TimeSpan.FromSeconds(20), $"took {time.Elapsed.TotalSeconds:F0} s");
    }

    /// <summary>An object is held to a schema that names properties and no type, as the grammar holds it. It was passed on unread.</summary>
    [Theory]
    [InlineData("{\"a\":\"x\"}", true)]
    [InlineData("{\"a\":5}", false)]
    [InlineData("{}", false)]
    public void AnObject_IsHeldToASchemaWithoutAType(string value, bool conforms)
    {
        StructuredOutputFormat format = StructuredOutputFormat.JsonSchema("s", """
        {"type":"object","properties":{"v":{"properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}},"required":["v"],"additionalProperties":false}
        """);
        Assert.True(StructuredOutputValidator.ValidateSchema(format).IsValid, StructuredOutputValidator.ValidateSchema(format).ErrorMessage);
        Assert.Equal(conforms, StructuredOutputValidator.NormalizeOutput("{\"v\":" + value + "}", format).IsValid);
    }

    /// <summary>The search for the object of a reply reads its text once, whatever it is full of. That for a code block began anew at each of
    /// its marks and went over all white space behind them: half a minute for six thousand line ends.</summary>
    [Theory]
    [InlineData("```json", "\n", 200_000)]
    [InlineData("", "```", 100_000)]
    [InlineData("", "```json\n{", 50_000)]
    [InlineData("", "{\"", 100_000)]
    [InlineData("", "{\"a\":1,,}", 50_000)]
    [InlineData("", "{ ", 100_000)]
    public void AReplyWithoutAnObject_IsReadOnce(string first, string again, int times)
    {
        string text = first + string.Concat(Enumerable.Repeat(again, times));
        var time = System.Diagnostics.Stopwatch.StartNew();
        Assert.False(StructuredOutputValidator.NormalizeOutput(text, StructuredOutputFormat.JsonObject()).IsValid);
        Assert.True(time.Elapsed < TimeSpan.FromSeconds(20), $"took {time.Elapsed.TotalSeconds:F0} s");
    }
}
