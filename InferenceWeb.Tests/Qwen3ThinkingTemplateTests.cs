// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Text;
using TensorSharp.Runtime;
using TensorSharp.Server;

namespace InferenceWeb.Tests;

/// <summary>
/// Qwen3's checkpoints share an architecture name and frame a reply differently: the hybrid ones leave the block to the model with
/// thinking on and close it with thinking off, the Instruct ones know none, and the Thinking ones open it in every prompt, so that
/// a reply begins inside its reasoning and only closes it.
/// </summary>
public sealed class Qwen3ThinkingTemplateTests
{
    private const string Turns = "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{%- endfor %}\n";

    /// <summary>The generation prompts of the published templates (Qwen3-4B, Qwen3-4B-Instruct-2507, Qwen3-4B-Thinking-2507), and that
    /// of a fine-tune whose template opens the block with thinking on.</summary>
    private static readonly Dictionary<string, string> Templates = new()
    {
        ["hybrid"] = Turns + "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is false %}\n"
            + "        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}",
        ["instruct"] = Turns + "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n{%- endif %}",
        ["thinking"] = Turns + "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n<think>\\n' }}\n{%- endif %}",
        ["fine-tune"] = Turns + "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is false %}\n"
            + "        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- else %}\n        {{- '<think>\\n' }}\n    {%- endif %}\n{%- endif %}",
    };

    private const string Open = "<think>\n", Closed = "<think>\n\n</think>\n\n";

    private static readonly ITokenizer Characters = new AnthropicMessagesApiTests.CharTokenizer();

    private static List<int> Render(string template, List<ChatMessage> messages, bool thinking) => new KVCachePromptRenderer(new GgufPromptRenderer())
        .RenderToTokens(Characters, Templates[template], messages, "qwen3", addGenerationPrompt: true, enableThinking: thinking);

    [Theory]
    [InlineData("hybrid", true, "")]
    [InlineData("hybrid", false, Closed)]
    [InlineData("instruct", true, "")]
    [InlineData("instruct", false, "")]
    [InlineData("thinking", true, Open)]
    [InlineData("thinking", false, Open)]
    [InlineData("fine-tune", true, Open)]
    [InlineData("fine-tune", false, Closed)]
    public void WhatThePromptWroteOfTheReplyIsKnown(string template, bool thinking, string written)
    {
        List<int> prompt = Render(template, new() { new() { Role = "user", Content = "Hi" } }, thinking);
        Assert.Equal("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n" + written, Characters.Decode(prompt));
        string recorded = ChatGenerationPipeline.RecordedGenerationSuffix(Characters, prompt, "qwen3", thinking, Templates[template]);
        Assert.Equal(written, recorded);

        // The parsers hear of a block the prompt opened; a reply held to a form from its first token has none.
        bool opened = written == Open;
        Assert.True(!opened || ChatGenerationPipeline.AnnouncesGenerationSuffix("qwen3", Templates[template], recorded));
        var form = new SamplingConfig { FirstTokenAllowList = new int[] { '{' } };
        Assert.False(ChatGenerationPipeline.AnnouncesGenerationSuffix("qwen3", Templates[template], recorded, form));
        if (opened) Assert.True(OutputParserFactory.IsAlwaysRequired("qwen3", Templates[template]));
        Assert.Equal(thinking || template == "thinking", ChatGenerationPipeline.ReasonsWhetherAsked("qwen3", thinking, Templates[template]));
    }

    [Theory]
    [InlineData("hybrid", false)]
    [InlineData("instruct", false)]
    [InlineData("thinking", true)]
    [InlineData("fine-tune", true)]
    public void OnlyATemplateThatOpensABlockNeedsTheParser(string template, bool needed)
    {
        Assert.Equal(needed, OutputParserFactory.IsAlwaysRequired("qwen3", Templates[template]));
        Assert.False(OutputParserFactory.IsAlwaysRequired("qwen3", null));
        Assert.Equal(needed, TensorSharp.Cli.CliOutputParser.PromptTail("qwen3", Templates[template], Characters, Characters.Encode("Hi")) != null);
    }

    [Theory]
    [InlineData(true, 1)]
    [InlineData(true, 3)]
    [InlineData(true, 1024)]
    [InlineData(false, 1)]
    [InlineData(false, 1024)]
    public void AReplyThatBeginsInItsReasoningIsSplit(bool thinking, int piece)
    {
        Assert.Equal(("The user greets me.", "Hello!"), Parse("The user greets me.\n</think>\n\nHello!", thinking, Open, piece));
        // One that opens the block again, and one that never closes it.
        Assert.Equal(("The user greets me.", "Hello!"), Parse("<think>\nThe user greets me.\n</think>\n\nHello!", thinking, Open, piece));
        Assert.Equal(("The user greets me and", ""), Parse("The user greets me and", thinking, Open, piece));
        // Behind any other prompt what does not begin with the block is the answer.
        Assert.Equal(("", "Hello!"), Parse("Hello!", thinking, Closed, piece));
        Assert.Equal(("", "Hello!"), Parse("Hello!", thinking, null, piece));
    }

    private static (string Thinking, string Content) Parse(string reply, bool thinking, string written, int piece)
    {
        IOutputParser parser = OutputParserFactory.Create("qwen3");
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        for (int turn = 0; turn < 2; turn++)   // (a parser starts anew with each reply)
        {
            parser.Init(thinking, null);
            parser.SetGenerationPromptSuffix(turn == 0 ? Open : written);
            content.Clear();
            reasoning.Clear();
            for (int at = 0; at <= reply.Length; at += piece)
            {
                ParsedOutput delta = parser.Add(at < reply.Length ? reply.Substring(at, Math.Min(piece, reply.Length - at)) : "", at + piece > reply.Length);
                content.Append(delta.Content);
                reasoning.Append(delta.Thinking);
            }
        }
        return (reasoning.ToString().Trim(), content.ToString().Trim());
    }

    /// <summary>The next turn's prompt holds the last one's, its block and its tokens as they were: the conversation is not read again.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALaterTurnRendersTheReplyWithTheBlockItsPromptOpened(bool thinking)
    {
        const string reply = "They greet me.\n</think>\n\nHello!";
        var history = new List<ChatMessage> { new() { Role = "user", Content = "Hi" } };
        string first = Characters.Decode(Render("thinking", history, thinking));
        history.Add(new() { Role = "assistant", Content = "Hello!", Thinking = "They greet me.", RawOutputTokens = Characters.Encode(reply), RawGenerationSuffix = Open, RawPromptTrailingWhitespace = "\n" });
        history.Add(new() { Role = "user", Content = "Again" });
        Assert.Equal(first + reply + "<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n<think>\n", Characters.Decode(Render("thinking", history, thinking)));
    }

    /// <summary>The block the prompt opened is held to the reasoning's budget from the reply's first token.</summary>
    [Fact]
    public void TheBudgetCountsFromThePromptsBlock()
    {
        var tokenizer = new BlockTokenizer();
        foreach (bool opened in new[] { true, false })
        {
            SamplingConfig config = ChatGenerationPipeline.WithThinkingBudget(SamplingConfig.Greedy, tokenizer, "qwen3", 64, out bool installed,
                enableThinking: true, promptTokens: opened ? new[] { 5, 6, BlockTokenizer.OpenId, 7 } : new[] { 5, 6, 7 });
            Assert.True(installed);
            Assert.Equal(opened, config.ThinkingBudget.OpenAtStart);
        }
    }

    private sealed class BlockTokenizer : ITokenizer
    {
        public const int OpenId = 2;
        public string[] Vocab { get; } = { "<|im_end|>", "</think>", "<think>", "a", "b", "c", "d", "\n" };
        public int VocabSize => Vocab.Length;
        public int BosTokenId => -1;
        public int[] EosTokenIds => new[] { 0 };
        public bool IsEos(int id) => id == 0;
        public int LookupToken(string token) => Array.IndexOf(Vocab, token);
        public List<int> Encode(string text, bool addSpecial = true) => text.Select(c => 3 + c % 4).ToList();
        public string Decode(List<int> tokens) => string.Concat(tokens.Select(id => Vocab[id]));
        public void AppendTokenBytes(int token, List<byte> bytes) => bytes.AddRange(Encoding.UTF8.GetBytes(Vocab[token]));
    }
}
