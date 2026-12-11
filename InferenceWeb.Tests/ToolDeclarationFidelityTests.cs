// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// What the model is told about a tool, and what becomes of a call it cannot have meant. Both
/// came out of the MCP catalog's end-to-end check: the memory server's <c>create_entities</c> takes
/// an array of objects, the model was shown only <c>"type": "array"</c>, and Gemma 4 sent the wrong
/// fields eight times; Qwen3.8 wrote the array's bracket after its <c>&lt;/parameter&gt;</c> and the
/// turn came back empty.
/// </summary>
public sealed class ToolDeclarationFidelityTests
{
    // The memory server's create_entities, as @modelcontextprotocol/server-memory 2.2.3 lists it.
    private const string CreateEntitiesSchema =
        "{\"type\":\"object\",\"properties\":{\"entities\":{\"type\":\"array\",\"items\":{\"type\":\"object\","
        + "\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"The name of the entity\"},"
        + "\"entityType\":{\"type\":\"string\",\"description\":\"The type of the entity\"},"
        + "\"observations\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},"
        + "\"required\":[\"name\",\"entityType\",\"observations\"]},"
        + "\"description\":\"The entities to create\"}},\"required\":[\"entities\"]}";

    private static ToolFunction Tool(string name, string schema) =>
        ToolFunction.ParseList("{\"name\":\"" + name + "\",\"description\":\"d\",\"parameters\":" + schema + "}")[0];

    [Fact]
    public void ANestedParameterIsDeclaredWithItsWholeSchema()
    {
        string prompt = ChatTemplate.RenderQwen35(
            new List<ChatMessage> { new() { Role = "user", Content = "hi" } },
            tools: new List<ToolFunction> { Tool("mcp__memory__create_entities", CreateEntitiesSchema) });
        Assert.Contains("entityType", prompt, StringComparison.Ordinal);
        Assert.Contains("observations", prompt, StringComparison.Ordinal);
        Assert.Contains("\"items\"", prompt, StringComparison.Ordinal);
    }

    [Fact]
    public void AFlatToolIsDeclaredExactlyAsBefore()
    {
        const string flat = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\",\"description\":\"City\"},"
            + "\"unit\":{\"type\":\"string\",\"enum\":[\"c\",\"f\"]}},\"required\":[\"city\"]}";
        ToolFunction withSchema = Tool("weather", flat);
        Assert.NotNull(withSchema.ParametersSchemaJson);
        Assert.Null(ChatTemplate.RichPropertySchemas(withSchema));
        ToolFunction withoutSchema = Tool("weather", flat);
        withoutSchema.ParametersSchemaJson = null;
        var messages = new List<ChatMessage> { new() { Role = "user", Content = "hi" } };
        Assert.Equal(
            ChatTemplate.RenderQwen35(messages, tools: new List<ToolFunction> { withoutSchema }),
            ChatTemplate.RenderQwen35(messages, tools: new List<ToolFunction> { withSchema }));
    }

    [Fact]
    public void AnUnreadableCallIsReportedWithWhy_NotDropped()
    {
        var parser = new Qwen35OutputParser();
        parser.Init(false, new List<ToolFunction> { Tool("mcp__memory__create_entities", CreateEntitiesSchema) });
        ParsedOutput output = parser.Add(
            "<tool_call>\n<function=mcp__memory__create_entities>\n<parameter=entities>\n"
            + "[{\"name\": \"Pixel\", \"entityType\": \"Cat\", \"observations\": [\"A Siamese cat\"]}\n"
            + "</parameter>\n]\n</parameter>\n</function>\n</tool_call>", done: true);

        Assert.Null(output.ToolCalls);
        ToolCall unreadable = Assert.Single(output.UnreadableToolCalls!);
        Assert.Equal("mcp__memory__create_entities", unreadable.Name);
        Assert.Empty(unreadable.Arguments);
        Assert.Contains("entities", unreadable.ParseError, StringComparison.Ordinal);
        Assert.Contains("</parameter>", unreadable.ParseError, StringComparison.Ordinal);
        Assert.Contains("Write the whole call again", unreadable.ParseError, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>")]
    [InlineData("<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n</tool_call>")]
    public void AReadableCallIsNotReported(string reply)
    {
        var parser = new Qwen35OutputParser();
        parser.Init(false, new List<ToolFunction> { new() { Name = "read" } });
        ParsedOutput output = parser.Add(reply, done: true);
        Assert.Single(output.ToolCalls!);
        Assert.Null(output.UnreadableToolCalls);
    }

    [Theory]
    [InlineData("<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}\n</tool_call>", "not valid JSON")]
    [InlineData("<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</tool_call>", "no closing </function>")]
    public void WhatWentWrongIsNamed(string reply, string expected)
    {
        var parser = new Qwen35OutputParser();
        parser.Init(false, new List<ToolFunction> { new() { Name = "read" } });
        ParsedOutput output = parser.Add(reply, done: true);
        Assert.Contains(expected, Assert.Single(output.UnreadableToolCalls!).ParseError, StringComparison.Ordinal);
    }

    [Fact]
    public void AnUnreadableCallIsNeverAClientsToRun()
    {
        var call = new ToolCall { Name = "lookup", ParseError = "could not be read" };
        SkillTools.Partition(new[] { call }, new[] { new ToolFunction { Name = "lookup" } },
            out var ours, out var theirs, out var unknown);
        Assert.Empty(ours);
        Assert.Empty(theirs);
        Assert.Same(call, Assert.Single(unknown));
    }
}
