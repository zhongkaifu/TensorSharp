// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp.AgentHost.Skills;
using TensorSharp.Chat;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// DiffusionGemma denoises whole canvases written in Gemma 4's channel syntax. It had
/// no chat protocol, so the raw canvas - <c>&lt;|channel&gt;thought</c> marker and all -
/// was the OpenAI answer (38/39 JSON checks failed in the release campaign). No real
/// model here: these pin the protocol entry and the channel separation the pipeline
/// applies to every preview and to the final text.
/// </summary>
public class DiffusionGemmaProtocolTests
{
    [Fact]
    public void BothArchitectureSpellings_ShareAMandatoryGemma4Parser()
    {
        var protocol = ChatProtocolRegistry.For("diffusion-gemma");
        Assert.NotNull(protocol);
        Assert.Same(protocol, ChatProtocolRegistry.For("diffusion_gemma"));
        Assert.True(protocol!.OutputParserAlwaysRequired);
        Assert.True(OutputParserFactory.IsAlwaysRequired("diffusion-gemma"));
        Assert.IsType<Gemma4OutputParser>(OutputParserFactory.Create("diffusion-gemma"));
        // The GGUF template keeps rendering the prompt.
        Assert.Null(protocol.Render);
        Assert.Null(protocol.PreferOwnRenderer);
    }

    [Fact]
    public void RegisteringTheParser_DoesNotMakeTheFamilyToolCapable()
    {
        // Before this entry existed the passthrough parser kept ToolsRendered false,
        // so --code-exec and skills discovery never offered a diffusion request the
        // shell / skills_read tools (the denoising pipeline renders with tools: null
        // and refuses client tools). Gemma4OutputParser CAN read a call back, so the
        // protocol has to say explicitly that declarations never reach the prompt,
        // or every adapter starts leasing a workspace and running the skills loop
        // over a model that was never told about the tools.
        Assert.False(ChatProtocolRegistry.For("diffusion-gemma")!.RendersToolDeclarations);
        Assert.False(SkillCapabilities.For("diffusion-gemma").ToolsRendered);
        Assert.False(SkillCapabilities.For("diffusion_gemma").ToolsRendered);
    }

    [Fact]
    public void OpenedThoughtChannel_IsDroppedUnlessRequested()
    {
        const string raw = "<|channel>thought\nLet me add.<channel|>{\n  \"answer\": 42\n}";

        var (content, thinking) = ChatGenerationPipeline.SeparateDiffusionChannels(
            "diffusion-gemma", raw, enableThinking: false, generationSuffix: null);
        Assert.Equal("{\n  \"answer\": 42\n}", content);
        Assert.Null(thinking);

        (content, thinking) = ChatGenerationPipeline.SeparateDiffusionChannels(
            "diffusion-gemma", raw, enableThinking: true, generationSuffix: null);
        Assert.Equal("{\n  \"answer\": 42\n}", content);
        Assert.Equal("Let me add.", thinking);
    }

    [Fact]
    public void StrayChannelClose_AndPromptPrimedChannel_AreNotContent()
    {
        // The Mac campaign's shape: the model closes a channel the prompt opened.
        var (content, _) = ChatGenerationPipeline.SeparateDiffusionChannels(
            "diffusion-gemma", "<channel|>{\"tag\": \"x\"}", enableThinking: false, generationSuffix: null);
        Assert.Equal("{\"tag\": \"x\"}", content);

        // With the primer known, the text before the close is the thought.
        var (primedContent, primedThinking) = ChatGenerationPipeline.SeparateDiffusionChannels(
            "diffusion-gemma", "17 + 25 = 42<channel|>{\"answer\": 42}", enableThinking: true,
            generationSuffix: "<|channel>thought\n");
        Assert.Equal("{\"answer\": 42}", primedContent);
        Assert.Equal("17 + 25 = 42", primedThinking);
    }

    /// <summary>
    /// Canvases diffusiongemma-26B-A4B-it Q4_K_M wrote on the Mac (ggml_metal and MLX, greedy,
    /// reasoning off): the model re-emits the channel NAME before the channel it opens or
    /// closes. The closing shapes were already split; the opening one returned
    /// "thoughtThe capital of Australia is Canberra..." as the answer.
    /// </summary>
    [Theory]
    [InlineData("thought\n<|channel>thought\n<channel|>The capital of Australia is Canberra.")]
    [InlineData("thought\nthought\n<channel|>The capital of Australia is Canberra.")]
    [InlineData("thought\n<channel|>The capital of Australia is Canberra.")]
    [InlineData("<channel|>The capital of Australia is Canberra.")]
    public void AChannelNameBeforeItsMarker_IsNotContent(string raw)
    {
        foreach (bool thinking in new[] { false, true })
        {
            var (content, reasoning) = ChatGenerationPipeline.SeparateDiffusionChannels(
                "diffusion-gemma", raw, enableThinking: thinking, generationSuffix: null);
            Assert.Equal("The capital of Australia is Canberra.", content);
            Assert.Null(reasoning);
        }
    }

    [Fact]
    public void AnAnswerThatStartsWithTheWordThought_IsKept()
    {
        Assert.Equal("thought experiments help.",
            ChatGenerationPipeline.SeparateDiffusionChannels(
                "diffusion-gemma", "thought experiments help.", enableThinking: false, generationSuffix: null).Content);
        // Text before an opened channel that is more than the bare name stays content.
        Assert.Equal("A thought",
            ChatGenerationPipeline.SeparateDiffusionChannels(
                "diffusion-gemma", "A thought\n<|channel>thought\nhm<channel|>", enableThinking: false,
                generationSuffix: null).Content);
    }

    [Fact]
    public void PlainText_AndEmptyCanvas_PassThrough()
    {
        Assert.Equal(("Hello! How can I help you today?", (string?)null),
            ChatGenerationPipeline.SeparateDiffusionChannels(
                "diffusion-gemma", "Hello! How can I help you today?", enableThinking: false, generationSuffix: null));
        Assert.Equal((string.Empty, (string?)null),
            ChatGenerationPipeline.SeparateDiffusionChannels("diffusion-gemma", "", false, null));
    }

    /// <summary>
    /// The checkpoint often answers inside the thought block and never writes the closing
    /// <c>&lt;channel|&gt;</c>. Classifying that as thinking and honouring "reasoning off"
    /// returned an EMPTY message: measured 3 of 6 one-line questions on
    /// diffusiongemma-26B-A4B-it Q4_K_M (ggml_cuda, A5000). A canvas is written once and
    /// finished, so an unterminated block is the answer with a marker missing, not a
    /// truncated thought - the turn must not come back silent.
    /// </summary>
    [Fact]
    public void AnUnterminatedThoughtBlock_IsTheAnswer_NotSilence()
    {
        const string raw = "<|channel>thought\nThe capital of France is Paris.";

        var (content, thinking) = ChatGenerationPipeline.SeparateDiffusionChannels(
            "diffusion-gemma", raw, enableThinking: false, generationSuffix: null);
        Assert.Equal("The capital of France is Paris.", content);
        Assert.Null(thinking);

        // Reasoning on: the same text is still the answer, and is not reported twice.
        (content, thinking) = ChatGenerationPipeline.SeparateDiffusionChannels(
            "diffusion-gemma", raw, enableThinking: true, generationSuffix: null);
        Assert.Equal("The capital of France is Paris.", content);
        Assert.Null(thinking);

        // A CLOSED block still splits the usual way - the fallback must not swallow content.
        (content, thinking) = ChatGenerationPipeline.SeparateDiffusionChannels(
            "diffusion-gemma", "<|channel>thought\nLet me think.<channel|>Paris.",
            enableThinking: true, generationSuffix: null);
        Assert.Equal("Paris.", content);
        Assert.Equal("Let me think.", thinking);
    }

    [Fact]
    public void ASpontaneousToolCall_SurfacesAsText_BecauseNothingCanServiceIt()
    {
        var (content, _) = ChatGenerationPipeline.SeparateDiffusionChannels(
            "diffusion-gemma", "<|tool_call>call:probe{}<tool_call|>", enableThinking: false, generationSuffix: null);
        Assert.Equal("call:probe{}", content);
    }
}
