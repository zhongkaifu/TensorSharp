// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace TensorSharp.Runtime.Grammar;

public enum Mistral5ToolChoice { Required, Named, Auto }

/// <summary>
/// Mistral 5's tool calls as an immutable recipe; every generation gets its own constraint. <c>tool_choice</c> <c>required</c> or a named
/// function shapes all of the reply behind its reasoning:
/// <code>
/// root := CALL CALL*                               (one CALL for a named choice or without parallel_tool_calls)
/// CALL := [TOOL_CALLS] NAME [ARGS] ARGUMENTS       (a JSON object of the function's schema)
/// </code>
/// It arms at <c>[/THINK]</c>: the model opens its replies with <c>[THINK]</c> itself, whatever its effort, and a thinking budget closes the
/// block with the same token. A reply that begins with anything else, as the rest of a begun answer may, begins with the call.
/// <para>
/// <c>auto</c> leaves the reply free until the model writes the control token <c>[TOOL_CALLS]</c> (<see cref="OnDemand"/>). From there the
/// turn is calls of declared functions, each with one whole JSON object: a call cannot break off, name a function that there is not, or
/// be followed by another one without parallel calls. Which arguments it has, and in which order, stays the model's choice, so that a call
/// that works without the grammar is the same with it.
/// </para>
/// <c>none</c> leaves the tools out of the prompt, and the reply unconstrained.
/// <para>
/// The marks are the control tokens. Text that spells one opens no call (<see cref="Mistral5OutputParser"/>), so it does not pass for one here.
/// </para>
/// </summary>
public sealed class Mistral5ToolGrammar : IToolCallGrammar
{
    private const int MostFunctions = 64;

    public string Source { get; }
    public Mistral5ToolChoice Choice { get; }

    private Mistral5ToolGrammar(string source, Mistral5ToolChoice choice) => (Source, Choice) = (source, choice);

    /// <summary>Whether a model writes its calls in this form.</summary>
    public static bool AppliesTo(string? architecture) => ChatProtocolRegistry.For(architecture)?.Id == "mistral5";

    /// <param name="thinking">Not read: a reply reasons with thinking turned off, too (at low effort).</param>
    public GrammarConstraint NewConstraint(ITokenizer tokenizer, bool thinking)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        GrammarMaskCache grammar = GrammarLibrary.ForGbnf(SourceFor(tokenizer), tokenizer, Markers(tokenizer));
        if (Choice == Mistral5ToolChoice.Auto)
            return GrammarConstraint.OnDemand(Task.FromResult<GrammarMaskCache?>(grammar), tokenizer, tokenizer.LookupToken(ChatTemplate.Mistral5ToolCalls));
        GrammarConstraint constraint = GrammarLibrary.NewConstraint(grammar, tokenizer);
        constraint.ActivateAfter(ChatTemplate.Mistral5ThinkClose, skipLeadingWhitespace: false, ChatTemplate.Mistral5ThinkOpen);
        return constraint;
    }

    /// <summary>
    /// The constraint of a reply that may call <paramref name="tools"/> (<c>tool_choice</c> <c>auto</c>). Its grammar is made on a worker, once
    /// for the requests that declare the same functions. Tools it cannot be written for leave the reply unconstrained, and
    /// <paramref name="declined"/> hears why.
    /// </summary>
    public static GrammarConstraint OnDemand(IReadOnlyList<ToolFunction> tools, ITokenizer tokenizer, bool parallelToolCalls, Action<string> declined)
    {
        ArgumentNullException.ThrowIfNull(tools);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ToolFunction[] declared = tools.ToArray();
        var key = new StringBuilder(parallelToolCalls ? "mistral5 auto" : "mistral5 auto, one call");
        foreach (ToolFunction tool in declared) key.Append('\n').Append(tool.Name?.Length ?? 0).Append(':').Append(tool.Name);
        Task<GrammarMaskCache?> grammar = GrammarLibrary.OnDemand(key.ToString(), tokenizer,
            () => (Compile(declared, Mistral5ToolChoice.Auto, null, parallelToolCalls).SourceFor(tokenizer), Markers(tokenizer)), ex => declined(ex.Message));
        return GrammarConstraint.OnDemand(grammar, tokenizer, tokenizer.LookupToken(ChatTemplate.Mistral5ToolCalls));
    }

    private string SourceFor(ITokenizer tokenizer)
        => tokenizer is ISpecialTokenVocabulary { TellsSpecialTokensFromText: true } ? Source : Grammar.ControlTokensAsText(Source);

    /// <summary>The control tokens of a call, which a grammar's vocabulary leaves out unless they are allowed by name.</summary>
    private static List<int> Markers(ITokenizer tokenizer)
        => new[] { ChatTemplate.Mistral5ToolCalls, ChatTemplate.Mistral5Args }.Select(tokenizer.LookupToken).Where(id => id >= 0).ToList();

    public static Mistral5ToolGrammar Compile(IReadOnlyList<ToolFunction> tools, Mistral5ToolChoice choice, string? namedTool = null,
        bool parallelToolCalls = true)
    {
        if (tools == null || tools.Count == 0) throw Unsupported("tool_choice requires at least one declared function");
        bool auto = choice == Mistral5ToolChoice.Auto;
        if (!auto && tools.Count > MostFunctions) throw Unsupported($"at most {MostFunctions} functions are supported by the tool-call grammar");
        var names = new HashSet<string>(StringComparer.Ordinal);
        var calls = new List<string>();
        var rules = new StringBuilder();
        foreach (ToolFunction tool in tools)
        {
            if (string.IsNullOrEmpty(tool.Name) || tool.Name.Length > 128 || tool.Name.Any(c => char.IsControl(c) || char.IsWhiteSpace(c) || c is '[' or ']'))
                throw Unsupported("function names must be nonempty and contain no whitespace, square brackets or control characters");
            if (!names.Add(tool.Name) && !auto) throw Unsupported($"duplicate function name '{tool.Name}'");
            if (choice == Mistral5ToolChoice.Named && tool.Name != namedTool) continue;
            string arguments = "j-ws j-object j-ws";
            if (!auto)
            {
                string prefix = $"f{calls.Count}-";
                rules.AppendLine(Grammar.WithPrefix(Arguments(tool), prefix));
                arguments = prefix + "root";
            }
            calls.Add($"{Grammar.Literal(tool.Name)} {Grammar.ControlToken(ChatTemplate.Mistral5Args)} {arguments}");
        }
        if (calls.Count == 0) throw Unsupported($"tool_choice names undeclared function '{namedTool}'");
        if (auto) rules.AppendLine(JsonSchemaGrammarCompiler.WrittenJsonRules);
        rules.Append("call ::= ").AppendLine(string.Join(" | ", calls));
        // A named choice is one call to that function, as OpenAI and vLLM serve it.
        string marker = Grammar.ControlToken(ChatTemplate.Mistral5ToolCalls);
        string more = parallelToolCalls && choice != Mistral5ToolChoice.Named ? $" ({marker} call)*" : "";
        return new($"root ::= {(auto ? "" : marker + " ")}call{more}\n{rules}", choice);
    }

    /// <summary>The grammar of a function's arguments. One whose schema lists no properties and allows no others takes none.</summary>
    private static string Arguments(ToolFunction tool)
    {
        string schema = tool.ParametersSchemaJson == null && tool.Parameters is not { Count: > 0 } ? "{\"type\":\"object\"}"
            : ToolArgumentSchema.ParameterSchemaText(tool);
        try
        {
            using (JsonDocument document = JsonDocument.Parse(schema))
            {
                JsonElement root = document.RootElement;
                if (root.ValueKind != JsonValueKind.Object) throw Unsupported($"the parameters of '{tool.Name}' are no JSON Schema object");
                if (root.TryGetProperty("properties", out JsonElement properties) && properties.ValueKind == JsonValueKind.Object
                    && !properties.EnumerateObject().Any() && root.EnumerateObject().All(keyword => keyword.Name is "type" or "properties" or "description" or "title" or "$schema"
                        || (keyword.Name == "required" && keyword.Value.ValueKind == JsonValueKind.Array && keyword.Value.GetArrayLength() == 0)))
                    schema = "{\"type\":\"object\",\"additionalProperties\":false}";
            }
            return JsonSchemaGrammarCompiler.Compile(schema);
        }
        catch (Exception ex) when (ex is GrammarParseException or JsonException)
        {
            throw Unsupported($"the parameters of '{tool.Name}': {ex.Message.TrimEnd('.')}");
        }
    }

    private static NotSupportedException Unsupported(string detail) => new("Unsupported tool schema/policy for the Mistral 5 tool-call grammar: " + detail + ".");
}
