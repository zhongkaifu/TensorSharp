// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Text;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>Qwen3 opens its reasoning block itself (its prompt ends at the assistant's header), and Sophon-Realtime, built on it,
/// answers at once: what does not begin with the block is the answer.</summary>
public sealed class Qwen3OutputParserTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(1024)]
    public void AReplyThatReasonsIsSplit(int piece)
        => Assert.Equal(("The user greets me.", "Hello!", ""), Parse("<think>\nThe user greets me.\n</think>\n\nHello!", thinking: true, piece));

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(1024)]
    public void AReplyThatDoesNotReasonIsTheAnswer(int piece)
    {
        Assert.Equal(("", "你好，我听得见。", ""), Parse("你好，我听得见。", thinking: true, piece));
        Assert.Equal(("", "[laughter]好的 <strong>真的</strong>。", ""), Parse("[laughter]好的 <strong>真的</strong>。", thinking: true, piece));
        // It begins as the block's mark does.
        Assert.Equal(("", "<thin ice> is dangerous", ""), Parse("<thin ice> is dangerous", thinking: true, piece));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(1024)]
    public void WithThinkingOffTheAnswerFollowsThePromptsEmptyBlock(int piece)
        => Assert.Equal(("", "Hello!", ""), Parse("Hello!", thinking: false, piece));

    [Theory]
    [InlineData(1, true)]
    [InlineData(4, true)]
    [InlineData(1024, true)]
    [InlineData(1, false)]
    [InlineData(1024, false)]
    public void ItsCallsAreRead(int piece, bool thinking)
    {
        const string call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"上海\"}}\n</tool_call>";
        Assert.Equal(("", "我查一下。", "get_weather(city=上海)"), Parse("我查一下。\n" + call, thinking, piece));
        if (thinking) Assert.Equal(("Look it up.", "", "get_weather(city=上海)"), Parse("<think>\nLook it up.\n</think>\n\n" + call, thinking, piece));
    }

    private static (string Thinking, string Content, string Calls) Parse(string reply, bool thinking, int piece)
    {
        IOutputParser parser = OutputParserFactory.Create("qwen3");
        Assert.IsType<Qwen3OutputParser>(parser);
        parser.Init(thinking, new List<ToolFunction> { new() { Name = "get_weather" } });
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        var calls = new List<string>();
        for (int at = 0; at <= reply.Length; at += piece)
        {
            ParsedOutput delta = parser.Add(at < reply.Length ? reply.Substring(at, Math.Min(piece, reply.Length - at)) : "", at + piece > reply.Length);
            content.Append(delta.Content);
            reasoning.Append(delta.Thinking);
            foreach (ToolCall call in delta.ToolCalls ?? new List<ToolCall>())
                calls.Add($"{call.Name}({string.Join(", ", call.Arguments.Select(a => $"{a.Key}={a.Value}"))})");
        }
        return (reasoning.ToString().Trim(), content.ToString().Trim(), string.Join("; ", calls));
    }
}
