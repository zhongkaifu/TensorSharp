// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

#nullable enable
using System.Text;
using System.Text.Json;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;

namespace InferenceWeb.Tests;

/// <summary>
/// The reasoning-effort levels each family offers (<see cref="ReasoningEffortSupport"/>): read from the template a
/// model ships, with levels that render the same prompt merged, and the cap a level puts on a model whose prompt does
/// not read it.
/// </summary>
public sealed class ReasoningEffortSupportTests
{
    private static readonly List<ChatMessage> Ask = new() { new() { Role = "user", Content = "Hi" } };

    [Fact]
    public void GptOss_OffersItsThreeTrainedLevels_AtMediumByDefault()
    {
        ReasoningEffortSupport support = ReasoningEffortSupport.Describe("gpt-oss", null, null);
        Assert.Equal(ReasoningEffortControl.Template, support.Control);
        // xhigh renders Harmony's high, so it is not a level of its own.
        Assert.Equal(new[] { "low", "medium", "high" }, support.Levels);
        Assert.Equal("medium", support.DefaultLevel);
    }

    [Fact]
    public void Qwen4_OffersLowHighAndXHigh_AtHighByDefault()
    {
        ReasoningEffortSupport support = ReasoningEffortSupport.Describe("qwen4exp", Resource("Qwen4.chat_template.jinja"), null);
        Assert.Equal(ReasoningEffortControl.Template, support.Control);
        // Its template reads medium as high; the level is named as the template names it.
        Assert.Equal(new[] { "low", "high", "xhigh" }, support.Levels);
        Assert.Equal("high", support.DefaultLevel);
    }

    [Fact]
    public void Glm5Next_OffersLowHighAndMax_AndRendersXHighAsMax()
    {
        ReasoningEffortSupport support = ReasoningEffortSupport.Describe("glm5next", null, null);
        Assert.Equal(ReasoningEffortControl.Template, support.Control);
        // Max is the template's default and its highest level; medium also renders it.
        Assert.Equal(new[] { "low", "high", "xhigh" }, support.Levels);
        Assert.Equal("xhigh", support.DefaultLevel);
        Assert.Contains("Reasoning Effort: Max", ChatTemplate.RenderFromGgufTemplate(null!, Ask,
            architecture: "glm5next", enableThinking: true, reasoningEffort: "xhigh"), StringComparison.Ordinal);
        Assert.Contains("Reasoning Effort: High", ChatTemplate.RenderFromGgufTemplate(null!, Ask,
            architecture: "glm5next", enableThinking: true, reasoningEffort: "high"), StringComparison.Ordinal);
        Assert.Contains("Reasoning Effort: Max", ChatTemplate.RenderFromGgufTemplate(null!, Ask,
            architecture: "glm5next", enableThinking: true, reasoningEffort: "medium"), StringComparison.Ordinal);
    }

    [Fact]
    public void Inkling2_OffersFourLevels_AtHighByDefault()
    {
        ReasoningEffortSupport support = ReasoningEffortSupport.Describe("inkling2", null, null);
        Assert.Equal(ReasoningEffortControl.Template, support.Control);
        Assert.Equal(new[] { "low", "medium", "high", "xhigh" }, support.Levels);
        Assert.Equal("high", support.DefaultLevel);
    }

    [Fact]
    public void MiniMaxM3_LetsTheModelChooseWhenNoLevelIsNamed()
    {
        ReasoningEffortSupport support = ReasoningEffortSupport.Describe("minimax-m3", null, null);
        Assert.Equal(ReasoningEffortControl.Template, support.Control);
        Assert.Equal(new[] { "low", "medium", "high" }, support.Levels);
        // Without a level the prompt carries no <effort> tag at all, which is none of the levels.
        Assert.Null(support.DefaultLevel);
    }

    [Fact]
    public void MuseGlimmer_OffersTheLevelsItsTemplateReads()
    {
        ReasoningEffortSupport support = ReasoningEffortSupport.Describe(
            "muse-glimmer", Resource("MuseGlimmer.chat_template.jinja"), null);
        Assert.Equal(ReasoningEffortControl.Template, support.Control);
        Assert.Equal(new[] { "low", "medium", "high" }, support.Levels);
        Assert.Equal("high", support.DefaultLevel);
    }

    [Fact]
    public void Qwen35_IgnoresTheLevelInItsPrompt_SoALevelCapsTheReasoning()
    {
        string template = Resource("Qwen35.chat_template.jinja");
        // Same prompt at every level: Qwen 3.5 / 3.6 templates do not read reasoning_effort, although the qwen35 family
        // declares that it renders one (Qwen3.8-27B's template, the same architecture, does).
        foreach (string level in ReasoningEffort.Levels)
            Assert.Equal(ChatTemplate.RenderFromGgufTemplate(template, Ask, architecture: "qwen35", enableThinking: true),
                ChatTemplate.RenderFromGgufTemplate(template, Ask, architecture: "qwen35", enableThinking: true, reasoningEffort: level));

        ReasoningEffortSupport support = ReasoningEffortSupport.Describe("qwen35", template, new VocabTokenizer("</think>"));
        Assert.Equal(ReasoningEffortControl.Budget, support.Control);
        Assert.Equal(new[] { "low", "medium", "high" }, support.Levels);
        Assert.Equal("high", support.DefaultLevel);
    }

    [Fact]
    public void ABudgetNeedsTheTrainedEndToken()
    {
        string template = Resource("Qwen35.chat_template.jinja");
        Assert.Same(ReasoningEffortSupport.NoLevels, ReasoningEffortSupport.Describe("qwen35", template, null));
        // `</think>` spelled in pieces is not the token the model was trained to close with.
        Assert.Same(ReasoningEffortSupport.NoLevels,
            ReasoningEffortSupport.Describe("qwen35", template, new VocabTokenizer("</", "think", ">")));
    }

    [Fact]
    public void Gemma4_ClosesItsThoughtChannel_SoALevelCapsTheReasoning()
    {
        ReasoningEffortSupport support = ReasoningEffortSupport.Describe("gemma4", null, new VocabTokenizer("<|channel>", "<channel|>"));
        Assert.Equal(ReasoningEffortControl.Budget, support.Control);
        Assert.Equal("high", support.DefaultLevel);
    }

    [Fact]
    public void AModelWithoutAKnownFamily_OffersNoLevels()
    {
        Assert.Same(ReasoningEffortSupport.NoLevels, ReasoningEffortSupport.Describe("llama", null, new VocabTokenizer("</think>")));
        Assert.Same(ReasoningEffortSupport.NoLevels, ReasoningEffortSupport.For(null));
    }

    [Fact]
    public void OnlyABudgetModel_IsCapped_ByLowAndMedium()
    {
        ReasoningEffortSupport budget = ReasoningEffortSupport.Describe("qwen35", Resource("Qwen35.chat_template.jinja"),
            new VocabTokenizer("</think>"));
        Assert.Equal(ReasoningEffortSupport.LowThinkingTokens, budget.ThinkingCapFor("low"));
        Assert.Equal(ReasoningEffortSupport.LowThinkingTokens, budget.ThinkingCapFor(" LOW "));
        Assert.Equal(ReasoningEffortSupport.MediumThinkingTokens, budget.ThinkingCapFor("medium"));
        Assert.Equal(0, budget.ThinkingCapFor("high"));
        Assert.Equal(0, budget.ThinkingCapFor("xhigh"));
        Assert.Equal(0, budget.ThinkingCapFor(null));
        Assert.Equal(0, budget.ThinkingCapFor("bogus"));

        ReasoningEffortSupport template = ReasoningEffortSupport.Describe("gpt-oss", null, null);
        Assert.Equal(0, template.ThinkingCapFor("low"));
        Assert.Equal(0, ReasoningEffortSupport.NoLevels.ThinkingCapFor("low"));
    }

    [Theory]
    // The lower of the turn's cap and the level's.
    [InlineData(6000, 1024, 8000, 1024)]
    [InlineData(500, 1024, 8000, 500)]
    // No level cap: the turn's stays.
    [InlineData(6000, 0, 8000, 6000)]
    [InlineData(0, 0, 8000, 0)]
    // A turn without a cap of its own (TS_THINKING_BUDGET=0) takes the level's...
    [InlineData(0, 4096, 20000, 4096)]
    // ...unless it is not below the whole allowance, where it could never fire.
    [InlineData(0, 1024, 900, 0)]
    [InlineData(0, 1024, 1024, 0)]
    public void ALevelTightensTheTurnsCap(int turn, int level, int maxTokens, int expected)
        => Assert.Equal(expected, ReasoningEffortSupport.ApplyCap(turn, level, maxTokens));

    [Fact]
    public void TheWarmUpRendersTheHostsLevel_OnlyWithThinkingOn()
    {
        JsonElement on = PrefixCacheWarmup.BuildRequest("warm", think: true, reasoningEffort: "low");
        Assert.Equal("low", on.GetProperty("reasoning_effort").GetString());
        JsonElement off = PrefixCacheWarmup.BuildRequest("warm", think: false, reasoningEffort: "low");
        Assert.False(off.TryGetProperty("reasoning_effort", out _));
        JsonElement none = PrefixCacheWarmup.BuildRequest("warm", think: true);
        Assert.False(none.TryGetProperty("reasoning_effort", out _));
    }

    private static string Resource(string name)
    {
        using Stream stream = typeof(ReasoningEffortSupportTests).Assembly.GetManifestResourceStream(
            "InferenceWeb.Tests.Fixtures." + name)!;
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    }

    /// <summary>A vocabulary of the given pieces (after a filler token at id 0), each one token.</summary>
    private sealed class VocabTokenizer : ITokenizer
    {
        private readonly string[] _vocab;

        public VocabTokenizer(params string[] pieces) => _vocab = new[] { "<unk>" }.Concat(pieces).ToArray();

        public string[] Vocab => _vocab;
        public int BosTokenId => -1;
        public int[] EosTokenIds => Array.Empty<int>();
        public int VocabSize => _vocab.Length;
        public List<int> Encode(string text, bool addSpecial = true) => new() { LookupToken(text) };
        public string Decode(List<int> ids) => string.Concat(ids.Select(id => _vocab[id]));
        public void AppendTokenBytes(int tokenId, List<byte> buffer) => buffer.AddRange(Encoding.UTF8.GetBytes(_vocab[tokenId]));
        public bool IsEos(int tokenId) => false;
        public int LookupToken(string tokenStr) => Array.IndexOf(_vocab, tokenStr);
    }
}
