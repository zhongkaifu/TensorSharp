// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Collections.Generic;

namespace TensorSharp.Cli
{
    /// <summary>Initializes parsers for CLI paths that generate without the chat pipeline.</summary>
    internal static class CliOutputParser
    {
        internal static IOutputParser Create(string architecture, bool enableThinking,
            List<ToolFunction> tools, string promptTail)
        {
            var parser = OutputParserFactory.Create(architecture);
            parser.Init(enableThinking, tools);
            parser.SetGenerationPromptSuffix(promptTail);
            return parser;
        }

        /// <summary>
        /// The prompt's tail, for a family whose parsers start where the prompt left off
        /// rather than where the request's flag says; null for every other family. A Gemma 4
        /// tool-result prompt may already open thought even with --think off, a template
        /// whose thinking-off replies may reason anyway
        /// (<see cref="ChatProtocol.ThinkingOffReplyMayReason"/>) is told whether its block
        /// is open, and a Muse prompt may have opened the answer
        /// (<see cref="ChatProtocol.DirectAnswerGenerationSuffix"/>), whose parser otherwise
        /// waits for a header. Only the actual tail is inspected: a family default cannot identify that
        /// state, and decoding a long prompt again would add needless work. The same tail
        /// primes the turn's <see cref="ToolCallTurnEnd"/>, which must parse as the printed
        /// output does.
        /// </summary>
        internal static string PromptTail(string architecture, string chatTemplate,
            ITokenizer tokenizer, List<int> promptTokens)
        {
            bool readsTail = OutputParserFactory.Create(architecture) is Gemma4OutputParser
                || ChatProtocolRegistry.For(architecture)?.DirectAnswerGenerationSuffix != null
                || OutputParserFactory.ThinkingOffReplyMayReason(architecture, chatTemplate);
            if (!readsTail || tokenizer == null || promptTokens == null || promptTokens.Count == 0)
                return null;
            int count = Math.Min(promptTokens.Count, 64);
            return tokenizer.Decode(promptTokens.GetRange(promptTokens.Count - count, count));
        }

        /// <summary>
        /// What the turn's prompt ended with, for the history to keep beside the turn's raw tokens
        /// (<see cref="ChatMessage.RawGenerationSuffix"/>) as the server's transcripts do: the next
        /// prompt puts it back in front of them.
        /// </summary>
        internal static string GenerationSuffix(ModelBase model, List<int> promptTokens, bool enableThinking)
            => TensorSharp.Server.ChatGenerationPipeline.RecordedGenerationSuffix(model.Tokenizer, promptTokens,
                model.Config.Architecture, enableThinking, model.Config.ChatTemplate);
    }
}
