// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Collections.Generic;
using System.Text.Json;
using TensorSharp.Runtime.Grammar;

namespace TensorSharp.Server.ProtocolAdapters;

public sealed partial class OpenAIChatAdapter
{
    /// <summary>
    /// <c>tool_choice</c> <c>required</c> or a named function on Mistral 5: what follows the reply's <c>[/THINK]</c> must be calls of the
    /// client's functions (one, of the named one), with arguments of their schemas. Without this the model answered both choices with
    /// prose where the question needed no tool. <c>auto</c> is armed for every route where the reply is generated
    /// (<see cref="ChatGenerationPipeline.WithToolCallGrammar"/>), and <c>none</c> stays unconstrained.
    /// </summary>
    internal static Mistral5ToolGrammar? PrepareMistral5ToolGrammar(JsonElement body, List<ToolFunction>? clientTools, StructuredOutputFormat? responseFormat)
    {
        if (ReadForcedChoice(body, responseFormat) is not { } choice)
            return null;
        var plan = Mistral5ToolGrammar.Compile(clientTools ?? [],
            choice.Function == null ? Mistral5ToolChoice.Required : Mistral5ToolChoice.Named, choice.Function, choice.Parallel);
        _ = Grammar.Parse(plan.Source); // Reject unsupported recipes before any SSE headers or inference.
        return plan;
    }
}
