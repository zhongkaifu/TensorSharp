using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using TensorSharp;
using TensorSharp.Runtime.Grammar;

namespace InferenceWeb.Tests;

/// <summary>
/// response_format with thinking on Qwen 3.5 / 3.6 / 3.8 (<c>qwen35</c>). The thinking-on
/// generation prompt ends in an open <c>&lt;think&gt;\n</c> block, so a JSON grammar armed
/// from the first token made the model write its JSON inside the thinking block, and the
/// turn ended there with no answer. The grammar now waits for the model's <c>&lt;/think&gt;</c>.
/// </summary>
public class Qwen35ThinkingJsonTests
{
    private const string Arch = "qwen35";

    [Fact]
    public void ThinkingOn_GrammarLeavesTheReasoningFreeAndArmsAtThinkClose()
    {
        // 1 = </think> as a control token, as in the 3.5 / 3.6 / 3.8 vocabularies.
        var tokens = new PiecesTokenizer("</think>", "Weigh it.", "\n", "\n\n", "{", "\"ok\"", ":", "true", "}", "Sure");
        tokens.Special = [0, 1];
        GrammarConstraint constraint = GrammarLibrary.NewConstraint(GrammarLibrary.ForJsonObject(tokens), tokens);
        string? trigger = OutputParserFactory.GrammarActivationTrigger(Arch, enableThinking: true);
        Assert.Equal("</think>", trigger);
        constraint.ActivateAfter(trigger!, skipLeadingWhitespace: true);
        IOutputParser parser = Parser(thinking: true);

        var thinking = new StringBuilder();
        var content = new StringBuilder();
        foreach (int id in new[] { 2, 3, 1, 4, 5, 6, 7, 8, 9 })
        {
            if (!constraint.IsActive)
            {
                // Dormant: prose and JSON alike are the model's own reasoning.
                Assert.True(Allowed(constraint, 10));
                Assert.True(Allowed(constraint, 5));
            }
            Assert.True(Allowed(constraint, id), $"token {tokens.Vocab[id]} masked");
            constraint.Accept(id);
            if (id == 1)
            {
                Assert.True(constraint.IsActive);
                Assert.False(Allowed(constraint, 10));
            }
            Append(parser.Add(tokens.Vocab[id], false), thinking, content);
        }
        Append(parser.Add("", true), thinking, content);

        Assert.True(constraint.IsComplete && !constraint.IsDead);
        Assert.Equal("Weigh it.", thinking.ToString().Trim());
        Assert.Equal("{\"ok\":true}", content.ToString().Trim());
    }

    [Fact]
    public void ThinkingOff_GrammarEnforcesFromTheFirstToken()
    {
        var tokens = new PiecesTokenizer("</think>", "{", "\"ok\"", ":", "true", "}", "Sure");
        tokens.Special = [0, 1];
        GrammarConstraint constraint = GrammarLibrary.NewConstraint(GrammarLibrary.ForJsonObject(tokens), tokens);
        Assert.Null(OutputParserFactory.GrammarActivationTrigger(Arch, enableThinking: false));
        IOutputParser parser = Parser(thinking: false);

        Assert.False(Allowed(constraint, 6));
        var thinking = new StringBuilder();
        var content = new StringBuilder();
        foreach (int id in new[] { 2, 3, 4, 5, 6 })
        {
            Assert.True(Allowed(constraint, id), $"token {tokens.Vocab[id]} masked");
            constraint.Accept(id);
            Append(parser.Add(tokens.Vocab[id], false), thinking, content);
        }
        Append(parser.Add("", true), thinking, content);

        Assert.True(constraint.IsComplete && !constraint.IsDead);
        Assert.Empty(thinking.ToString().Trim());
        Assert.Equal("{\"ok\":true}", content.ToString().Trim());
    }

    private static IOutputParser Parser(bool thinking)
    {
        IOutputParser parser = OutputParserFactory.Create(Arch);
        parser.Init(thinking, null);
        parser.SetGenerationPromptSuffix(KVCachePromptRenderer.GetAssistantGenerationSuffix(Arch, thinking));
        return parser;
    }

    private static void Append(ParsedOutput output, StringBuilder thinking, StringBuilder content)
    {
        thinking.Append(output.Thinking);
        content.Append(output.Content);
    }

    private static bool Allowed(GrammarConstraint constraint, int id)
        => (constraint.CurrentMask()[id >> 6] & (1UL << (id & 63))) != 0;

    private sealed class PiecesTokenizer : ITokenizer, ISpecialTokenVocabulary
    {
        public int[] Special = [0];
        public PiecesTokenizer(params string[] pieces) => Vocab = new[] { "<|im_end|>" }.Concat(pieces).ToArray();
        public string[] Vocab { get; }
        public int BosTokenId => -1;
        public int[] EosTokenIds => [0];
        public int VocabSize => Vocab.Length;
        public IReadOnlyCollection<int> SpecialTokenIds => Special;
        public List<int> Encode(string text, bool addSpecial = true) => [LookupToken(text)];
        public string Decode(List<int> ids) => string.Concat(ids.Select(id => Vocab[id]));
        public void AppendTokenBytes(int tokenId, List<byte> bytes) => bytes.AddRange(Encoding.UTF8.GetBytes(Vocab[tokenId]));
        public bool IsEos(int tokenId) => tokenId == 0;
        public int LookupToken(string token) => Array.IndexOf(Vocab, token);
    }
}
