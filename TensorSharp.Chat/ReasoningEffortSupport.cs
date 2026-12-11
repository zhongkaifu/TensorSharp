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
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using TensorSharp.Models;
using TensorSharp.Runtime;

namespace TensorSharp.Server
{
    /// <summary>How a loaded model carries out a reasoning-effort level (<see cref="ReasoningEffortSupport"/>).</summary>
    public enum ReasoningEffortControl
    {
        /// <summary>A level changes nothing: the prompt does not read it, and the model has no trained token that
        /// closes its reasoning early.</summary>
        None,

        /// <summary>The chat template renders the level as a line the model was trained on (GPT-OSS's
        /// <c>Reasoning:</c>, Qwen3.8-27B's and Qwen4's effort paragraph, GLM-5.3 Flash's
        /// <c>Reasoning Effort:</c>, Inkling 2's, Muse's and MiniMax-M3's), so the model itself reasons less or
        /// more.</summary>
        Template,

        /// <summary>The prompt does not read the level, but the model closes its reasoning with one trained token
        /// (Qwen 3.5 / 3.6's <c>&lt;/think&gt;</c>, Gemma 4's <c>&lt;channel|&gt;</c>, ...). A level is then a cap on
        /// the reasoning tokens: at the cap the family's hand-over text and that token close the block, and the
        /// answer follows. <see cref="ReasoningEffort.High"/>, the default, adds no cap.</summary>
        Budget,
    }

    /// <summary>
    /// The reasoning-effort levels a loaded model offers and how it honors them: what the Web UI's, the CLI's and
    /// TensorAgent's effort pickers list, and what a request's <see cref="SamplingConfig.ReasoningEffort"/> does on
    /// this model.
    ///
    /// <para>
    /// The levels come from the model's own chat template, not from a table per family: the probe renders a
    /// one-message conversation at each of <see cref="ReasoningEffort.Levels"/> and keeps the levels whose prompts
    /// differ. A family can ship templates that read the level and templates that do not (Qwen3.8-27B's reads it,
    /// Qwen 3.5 / 3.6's of the same architecture ignore it), and an operator's <c>--chat-template-file</c> is
    /// rendered as given; a list kept by hand would offer levels that change nothing on some of them.
    /// </para>
    /// <para>
    /// Levels that render the same prompt are one level. It is named by the member the template names itself: a
    /// level the family's mapping (<see cref="ChatProtocol.TemplateReasoningEffort"/>, or
    /// <see cref="ReasoningEffort.Collapse"/>) passes through unchanged, the highest of those; when every member
    /// is mapped onto another value, the highest member. So GPT-OSS offers low / medium / high (xhigh renders as
    /// high), Qwen4 low / high / xhigh (medium renders as high), GLM-5.3 Flash low / high / xhigh (its Max).
    /// </para>
    /// </summary>
    public sealed class ReasoningEffortSupport
    {
        /// <summary>The reasoning cap <see cref="ReasoningEffort.Low"/> puts on a <see cref="ReasoningEffortControl.Budget"/> model.</summary>
        public const int LowThinkingTokens = 1024;

        /// <summary>The reasoning cap <see cref="ReasoningEffort.Medium"/> puts on a <see cref="ReasoningEffortControl.Budget"/> model.</summary>
        public const int MediumThinkingTokens = 4096;

        /// <summary>A model on which a level changes nothing.</summary>
        public static readonly ReasoningEffortSupport NoLevels = new(ReasoningEffortControl.None, Array.Empty<string>(), null);

        private static readonly string[] BudgetLevels = { ReasoningEffort.Low, ReasoningEffort.Medium, ReasoningEffort.High };
        private static readonly ConditionalWeakTable<ModelBase, ReasoningEffortSupport> ByModel = new();

        private ReasoningEffortSupport(ReasoningEffortControl control, IReadOnlyList<string> levels, string? defaultLevel)
        {
            Control = control;
            Levels = levels;
            DefaultLevel = defaultLevel;
        }

        /// <summary>How a level is carried out on this model.</summary>
        public ReasoningEffortControl Control { get; }

        /// <summary>The levels to offer, lowest first, spelled as <see cref="ReasoningEffort"/> names them; empty for
        /// <see cref="ReasoningEffortControl.None"/>.</summary>
        public IReadOnlyList<string> Levels { get; }

        /// <summary>The level a request that names none runs at, or null when its prompt is none of the
        /// <see cref="Levels"/> (MiniMax-M3 without a level lets the model choose).</summary>
        public string? DefaultLevel { get; }

        /// <summary>The probe's verdict for <paramref name="model"/>, computed once per loaded model.</summary>
        public static ReasoningEffortSupport For(ModelBase? model)
        {
            if (model?.Config == null)
                return NoLevels;
            return ByModel.GetValue(model, m => Describe(m.Config.Architecture, m.Config.ChatTemplate, m.Tokenizer));
        }

        /// <summary>
        /// The reasoning cap a request's level puts on this model, or 0 for none: only a
        /// <see cref="ReasoningEffortControl.Budget"/> model is capped, at <see cref="LowThinkingTokens"/> for low and
        /// <see cref="MediumThinkingTokens"/> for medium. High, xhigh, an absent level and an unknown one add no cap.
        /// </summary>
        public int ThinkingCapFor(string? level)
        {
            if (Control != ReasoningEffortControl.Budget || !ReasoningEffort.TryNormalize(level, out string? known))
                return 0;
            return known switch
            {
                ReasoningEffort.Low => LowThinkingTokens,
                ReasoningEffort.Medium => MediumThinkingTokens,
                _ => 0,
            };
        }

        /// <summary>
        /// A turn's reasoning cap with the request's level applied: the lower of the two. A turn without a cap of
        /// its own (an operator's <c>TS_THINKING_BUDGET=0</c>) takes the level's, unless the level's is not below
        /// the turn's whole allowance, where it could never fire (a reply under 512 tokens is not capped either).
        /// </summary>
        public static int ApplyCap(int thinkingBudget, int effortCap, int maxTokens)
        {
            if (effortCap <= 0)
                return thinkingBudget;
            if (thinkingBudget > 0)
                return Math.Min(thinkingBudget, effortCap);
            return effortCap < maxTokens ? effortCap : 0;
        }

        /// <summary>The probe (see the class remarks). Never throws: a template that cannot be rendered offers no
        /// levels.</summary>
        public static ReasoningEffortSupport Describe(string? architecture, string? template, ITokenizer? tokenizer)
        {
            ChatProtocol? protocol = ChatProtocolRegistry.For(architecture);
            string? unnamed = Render(template, architecture, thinking: true, level: null);
            if (unnamed == null)
                return NoLevels;

            // Levels that render the same prompt, in the order of their lowest member.
            var groups = new List<(string Prompt, List<string> Members)>();
            foreach (string level in ReasoningEffort.Levels)
            {
                string? prompt = Render(template, architecture, thinking: true, level);
                if (prompt == null)
                    continue;
                int at = groups.FindIndex(g => string.Equals(g.Prompt, prompt, StringComparison.Ordinal));
                if (at < 0)
                    groups.Add((prompt, new List<string> { level }));
                else
                    groups[at].Members.Add(level);
            }

            if (groups.Count >= 2)
            {
                var levels = new List<string>(groups.Count);
                string? defaultLevel = null;
                foreach ((string prompt, List<string> members) in groups)
                {
                    string name = NameOf(members, protocol, template);
                    levels.Add(name);
                    if (string.Equals(prompt, unnamed, StringComparison.Ordinal))
                        defaultLevel = name;
                }
                levels.Sort((a, b) => Rank(a).CompareTo(Rank(b)));
                return new ReasoningEffortSupport(ReasoningEffortControl.Template, levels, defaultLevel);
            }

            // The prompt ignores the level. A model that reasons and closes its reasoning with one trained token can
            // still honor it, as a cap.
            bool reasons = protocol?.PromptAlwaysOpensThinking == true
                || !string.Equals(Render(template, architecture, thinking: false, level: null), unnamed, StringComparison.Ordinal);
            if (reasons && protocol?.ThinkingBudgetEndToken is string end && tokenizer != null
                && ChatGenerationPipeline.TrainedSingleToken(tokenizer, end) >= 0)
                return new ReasoningEffortSupport(ReasoningEffortControl.Budget, BudgetLevels, ReasoningEffort.High);
            return NoLevels;
        }

        /// <summary>A group's name: the highest member the family's mapping leaves as it is, else the highest member.</summary>
        private static string NameOf(List<string> members, ChatProtocol? protocol, string? template)
        {
            string? native = null, highest = null;
            foreach (string level in members)
            {
                if (highest == null || Rank(level) > Rank(highest))
                    highest = level;
                if (string.Equals(TemplateLevel(protocol, level, template), level, StringComparison.OrdinalIgnoreCase)
                    && (native == null || Rank(level) > Rank(native)))
                    native = level;
            }
            return native ?? highest!;
        }

        /// <summary>The value a family's template reads for <paramref name="level"/> with thinking on, as
        /// <see cref="ChatTemplate.RenderFromGgufTemplate"/> maps it.</summary>
        private static string? TemplateLevel(ChatProtocol? protocol, string level, string? template)
        {
            if (protocol?.TemplateReasoningEffort != null)
                return protocol.TemplateReasoningEffort(level, true, template);
            return protocol?.RendersXHighEffort == true ? level : ReasoningEffort.Collapse(level);
        }

        private static int Rank(string level) => Array.IndexOf(ReasoningEffort.Levels, level);

        private static string? Render(string? template, string? architecture, bool thinking, string? level)
        {
            try
            {
                var messages = new List<ChatMessage>
                {
                    new() { Role = "system", Content = "You are a helpful assistant." },
                    new() { Role = "user", Content = "Hello." },
                };
                return ChatTemplate.RenderFromGgufTemplate(template ?? string.Empty, messages, addGenerationPrompt: true,
                    architecture, tools: null, enableThinking: thinking, reasoningEffort: level);
            }
            catch (Exception error) when (error is not OutOfMemoryException and not StackOverflowException)
            {
                return null;
            }
        }
    }
}
