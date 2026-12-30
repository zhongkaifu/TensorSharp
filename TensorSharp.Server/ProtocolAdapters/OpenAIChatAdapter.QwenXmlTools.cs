// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Text.Json;
using TensorSharp.Runtime.Grammar;

namespace TensorSharp.Server.ProtocolAdapters;

public sealed partial class OpenAIChatAdapter
{
    /// <summary>
    /// <c>tool_choice</c> <c>required</c> or a named function on LFM3 and Qwen4: the reply must be
    /// well-formed Qwen3-Coder XML calls to the client's functions (only the named one), from
    /// the first token with thinking off and after <c>&lt;/think&gt;</c> with it on. Without
    /// this the model answered a named choice with a call to another function, or with prose
    /// (eng/lfm3/e2e); llama.cpp does not enforce a named choice for this template either.
    /// <c>auto</c> is armed for every route where the reply is generated
    /// (<see cref="ChatGenerationPipeline.WithToolCallGrammar"/>), and <c>none</c> stays unconstrained.
    /// <see cref="ValidateClientToolChoice"/> has already checked the choice against the declared functions.
    /// </summary>
    internal static QwenXmlToolGrammar? PrepareQwenXmlToolGrammar(JsonElement body,
        List<ToolFunction>? clientTools, StructuredOutputFormat? responseFormat)
    {
        if (ReadForcedChoice(body, responseFormat) is not { } choice)
            return null;
        var plan = QwenXmlToolGrammar.Compile(clientTools ?? [],
            choice.Function == null ? QwenXmlToolChoice.Required : QwenXmlToolChoice.Named, choice.Function, choice.Parallel);
        _ = Grammar.Parse(plan.Source); // Reject unsupported recipes before any SSE headers or inference.
        return plan;
    }
}
