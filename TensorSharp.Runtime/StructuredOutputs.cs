// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Generic;
using System.Diagnostics.CodeAnalysis;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace TensorSharp.Runtime
{
    public enum StructuredOutputKind
    {
        JsonObject,
        JsonSchema
    }

    public sealed class StructuredOutputFormat
    {
        private StructuredOutputFormat(StructuredOutputKind kind, string? name = null,
            string? schemaJson = null, bool strict = false, string? description = null)
        {
            Kind = kind;
            Name = name;
            SchemaJson = schemaJson;
            Strict = strict;
            Description = description;
        }

        public StructuredOutputKind Kind { get; }
        public string? Name { get; }
        public string? SchemaJson { get; }
        public bool Strict { get; }
        public string? Description { get; }

        public static StructuredOutputFormat JsonObject()
            => new(StructuredOutputKind.JsonObject);

        public static StructuredOutputFormat JsonSchema(string? name, string? schemaJson,
            bool strict = true, string? description = null)
            => new(StructuredOutputKind.JsonSchema, name, schemaJson, strict, description);
    }

    public static class StructuredOutputPrompt
    {
        public static List<ChatMessage> Apply(List<ChatMessage> messages, StructuredOutputFormat?format)
        {
            if (format == null)
                return messages;

            var result = new List<ChatMessage>(messages?.Count + 1 ?? 1);
            string instruction = BuildInstruction(format);

            if (messages != null && messages.Count > 0 &&
                (messages[0].Role == "system" || messages[0].Role == "developer"))
            {
                var first = CloneMessage(messages[0])!;
                string originalContent = string.IsNullOrWhiteSpace(first.Content)
                    ? string.Empty
                    : first.Content!.TrimEnd();
                // A marker in removed trailing whitespace must not migrate into
                // the separator or the structured-output instruction appended below.
                ClampContentCacheBreakpoints(first, originalContent.Length);
                if (first.CacheControl != null)
                {
                    // The message marker originally ended before the injected
                    // structured-output instruction. Keep that exact boundary
                    // as a content-part marker instead of moving it to the new end.
                    first.AddContentCacheBreakpoint(originalContent.Length);
                    first.CacheControl = null;
                }
                first.Content = originalContent.Length == 0
                    ? instruction
                    : originalContent + "\n\n" + instruction;
                result.Add(first);

                for (int i = 1; i < messages.Count; i++)
                    result.Add(CloneMessage(messages[i])!);
                return result;
            }

            result.Add(new ChatMessage { Role = "system", Content = instruction });
            if (messages != null)
            {
                foreach (var msg in messages)
                    result.Add(CloneMessage(msg)!);
            }
            return result;
        }

        private static void ClampContentCacheBreakpoints(ChatMessage message, int contentLength)
        {
            List<int>? breakpoints = message.ContentCacheBreakpoints;
            if (breakpoints == null)
                return;

            for (int i = 0; i < breakpoints.Count; i++)
                breakpoints[i] = System.Math.Clamp(breakpoints[i], 0, contentLength);

            breakpoints.Sort();
            int writeIndex = 0;
            for (int readIndex = 0; readIndex < breakpoints.Count; readIndex++)
            {
                if (writeIndex == 0 || breakpoints[readIndex] != breakpoints[writeIndex - 1])
                    breakpoints[writeIndex++] = breakpoints[readIndex];
            }

            if (writeIndex < breakpoints.Count)
                breakpoints.RemoveRange(writeIndex, breakpoints.Count - writeIndex);
        }

        public static string BuildInstruction(StructuredOutputFormat format)
        {
            if (format == null)
                return "";

            if (format.Kind == StructuredOutputKind.JsonObject)
            {
                return "You must answer with valid JSON. Return exactly one JSON object and nothing else. " +
                       "Do not include Markdown code fences, explanations, or extra text before or after the JSON.";
            }

            var sb = new StringBuilder();
            sb.Append("You must answer with valid JSON that matches the provided JSON Schema exactly. ");
            sb.Append("Return exactly one JSON object and nothing else. ");
            sb.Append("Do not include Markdown code fences, explanations, or extra text before or after the JSON.");
            sb.Append("\n\nStructured output schema name: ");
            sb.Append(format.Name);

            if (!string.IsNullOrWhiteSpace(format.Description))
            {
                sb.Append("\nSchema description: ");
                sb.Append(format.Description.Trim());
            }

            sb.Append("\nRules:");
            sb.Append("\n- Include every required property.");
            sb.Append("\n- Do not add properties that are not defined in the schema.");
            sb.Append("\n- Use `null` only when the schema allows it.");
            sb.Append("\n- Keep property order aligned with the schema.");
            sb.Append("\n\nJSON Schema:");
            sb.Append("\n");
            sb.Append(format.SchemaJson);
            return sb.ToString();
        }

        private static ChatMessage? CloneMessage(ChatMessage msg)
        {
            if (msg == null)
                return null;

            return new ChatMessage
            {
                Role = msg.Role,
                Content = msg.Content,
                ImagePaths = msg.ImagePaths != null ? new List<string>(msg.ImagePaths) : null,
                ImageTimestamps = msg.ImageTimestamps != null ? new List<double?>(msg.ImageTimestamps) : null,
                AudioPaths = msg.AudioPaths != null ? new List<string>(msg.AudioPaths) : null,
                TextFilePaths = msg.TextFilePaths != null ? new List<string>(msg.TextFilePaths) : null,
                TextFileNames = msg.TextFileNames != null ? new List<string>(msg.TextFileNames) : null,
                HasFileBackedTextAttachments = msg.HasFileBackedTextAttachments,
                AttachmentPaths = msg.AttachmentPaths != null ? new List<string>(msg.AttachmentPaths) : null,
                AttachmentNames = msg.AttachmentNames != null ? new List<string>(msg.AttachmentNames) : null,
                IsVideo = msg.IsVideo,
                VideoFilePaths = msg.VideoFilePaths != null ? new List<string>(msg.VideoFilePaths) : null,
                ToolCalls = msg.ToolCalls != null ? new List<ToolCall>(msg.ToolCalls) : null,
                ToolCallId = msg.ToolCallId,
                Thinking = msg.Thinking,
                RawOutputTokens = msg.RawOutputTokens != null ? new List<int>(msg.RawOutputTokens) : null,
                SpeechFrames = msg.SpeechFrames,
                RawPromptTrailingWhitespace = msg.RawPromptTrailingWhitespace,
                CacheControl = msg.CacheControl != null
                    ? new CacheControlMarker { Type = msg.CacheControl.Type }
                    : null,
                ContentCacheBreakpoints = msg.ContentCacheBreakpoints != null
                    ? new List<int>(msg.ContentCacheBreakpoints)
                    : null,
            };
        }
    }

    public sealed class StructuredOutputSchemaValidationResult
    {
        public bool IsValid { get; init; }
        public List<string> Errors { get; init; } = new();

        public string? ErrorMessage
            => Errors.Count == 0 ? null : string.Join("; ", Errors);
    }

    public sealed class StructuredOutputNormalizationResult
    {
        public bool IsValid { get; init; }
        public string NormalizedContent { get; init; } = string.Empty;
        public List<string> Errors { get; init; } = new();

        public string? ErrorMessage
            => Errors.Count == 0 ? null : string.Join("; ", Errors);
    }

    public static class StructuredOutputValidator
    {
        private static readonly HashSet<string> SupportedPrimitiveTypes = new(StringComparer.Ordinal)
        {
            "string", "number", "integer", "boolean", "object", "array", "null"
        };

        /// <summary>
        /// Schema keywords a request is rejected for using.
        /// </summary>
        /// <remarks>
        /// This list used to also contain <c>allOf</c>, <c>minLength</c>,
        /// <c>maxLength</c>, <c>pattern</c>, <c>format</c>, <c>minimum</c>,
        /// <c>maximum</c>, <c>minItems</c> and <c>maxItems</c> — not because they
        /// are meaningless, but because nothing enforced them when structured
        /// output was prompt-plus-repair. The grammar compiler now compiles each
        /// of them into the decoder's constraint, so rejecting them would refuse
        /// requests the engine can honour.
        /// <para>
        /// What remains is what a context-free grammar genuinely cannot express:
        /// negation and conditionals (<c>not</c>, <c>if</c>/<c>then</c>/<c>else</c>,
        /// <c>dependentSchemas</c>, <c>dependentRequired</c>), arithmetic
        /// divisibility (<c>multipleOf</c>), and per-key pattern dispatch
        /// (<c>patternProperties</c>). These are refused up front rather than
        /// silently ignored, so a caller is never told a constraint was applied
        /// when it was not.
        /// </para>
        /// </remarks>
        private static readonly HashSet<string> UnsupportedKeywords = new(StringComparer.Ordinal)
        {
            "not", "dependentRequired", "dependentSchemas", "if", "then", "else",
            "multipleOf", "patternProperties"
        };

        private const int MaxSchemaProperties = 5_000;

        /// <summary>How many schemas a validation visits, a definition once for each time it is referred to: definitions that
        /// each refer to several others, a few levels deep, unfold into more than any machine visits.</summary>
        private const int MaxSchemaNodes = 100_000;

        /// <summary>How many times a reply's values are held against a schema: as many as the schema has variants for each. Beside a variant
        /// that fits, another that fits better is looked for only at first.</summary>
        private const int MaxNormalizationSteps = 3_000_000, MaxStepsToABetterVariant = 1_000_000;
        private const long PropertyLeftOut = 1L << 32;

        private const int MaxSchemaEnumValues = 1_000, MaxSchemaCharacters = 120_000, MaxSchemaErrors = 16;

        /// <summary>How deep a reply is read. The reader's own 64 levels are a list of as many cells, and the grammar of a schema that
        /// refers to itself ends nowhere.</summary>
        private const int MaxReplyDepth = 256;

        private static readonly JsonDocumentOptions ReplyReading = new() { MaxDepth = MaxReplyDepth };

        public static StructuredOutputSchemaValidationResult ValidateSchema(StructuredOutputFormat format)
        {
            var result = new StructuredOutputSchemaValidationResult();
            if (format == null || format.Kind == StructuredOutputKind.JsonObject)
                return new StructuredOutputSchemaValidationResult { IsValid = true };

            bool missingCriticalField = false;
            if (string.IsNullOrWhiteSpace(format.Name))
            {
                result.Errors.Add("response_format.json_schema.name is required.");
                missingCriticalField = true;
            }
            if (string.IsNullOrWhiteSpace(format.SchemaJson))
            {
                result.Errors.Add("response_format.json_schema.schema is required.");
                missingCriticalField = true;
            }
            if (!format.Strict)
                result.Errors.Add("response_format.json_schema.strict must be true.");

            if (missingCriticalField)
                return result;

            JsonDocument schemaDoc;
            try
            {
                schemaDoc = JsonDocument.Parse(format.SchemaJson ?? "");
            }
            catch (Exception ex)
            {
                result.Errors.Add("response_format.json_schema.schema is not valid JSON: " + ex.Message);
                return result;
            }

            using (schemaDoc)
            {
                var root = schemaDoc.RootElement;
                if (root.ValueKind != JsonValueKind.Object)
                {
                    result.Errors.Add("Structured outputs require the schema root to be a JSON object.");
                    return result;
                }

                try
                {
                    ValidateSchemaTree(root, result.Errors);
                }
                catch (InvalidOperationException ex)
                {
                    // Half of a surrogate pair in a name or a string: it parses as JSON, but no text can be read from it.
                    result.Errors.Add("response_format.json_schema.schema cannot be read: " + ex.Message);
                }
            }

            return new StructuredOutputSchemaValidationResult
            {
                IsValid = result.Errors.Count == 0,
                Errors = result.Errors
            };
        }

        private static void ValidateSchemaTree(JsonElement root, List<string> errors)
        {
            if (root.TryGetProperty("anyOf", out _))
                errors.Add("Structured outputs do not allow `anyOf` at the root schema.");

            var ctx = new SchemaValidationContext(root, errors);
            if (!SchemaAllowsObject(root, ctx.References))
                errors.Add("Structured outputs require the schema root to describe a JSON object.");

            ValidateSchemaNode(root, "$", 1, 0, true, ctx);

            if (ctx.TotalPropertyCount > MaxSchemaProperties)
                errors.Add($"Structured outputs allow at most {MaxSchemaProperties} object properties across the schema.");
            if (ctx.Nodes > MaxSchemaNodes)
                errors.Add($"Structured outputs allow at most {MaxSchemaNodes} schemas, counting a definition each time it is referred to.");
            if (ctx.TotalEnumValues > MaxSchemaEnumValues)
                errors.Add($"Structured outputs allow at most {MaxSchemaEnumValues} enum values across the schema.");
            if (ctx.TotalStringBytes > MaxSchemaCharacters)
                errors.Add($"Structured outputs allow at most {MaxSchemaCharacters} total characters across names, enum values, and const values.");
        }

        public static StructuredOutputNormalizationResult NormalizeOutput(string rawOutput, StructuredOutputFormat? format)
        {
            if (format == null)
            {
                return new StructuredOutputNormalizationResult
                {
                    IsValid = true,
                    NormalizedContent = rawOutput ?? ""
                };
            }

            if (string.IsNullOrWhiteSpace(rawOutput))
            {
                return new StructuredOutputNormalizationResult
                {
                    Errors = new List<string> { "The model returned an empty response." }
                };
            }

            if (format.Kind == StructuredOutputKind.JsonObject)
                return NormalizeJsonObject(rawOutput);

            var schemaValidation = ValidateSchema(format);
            if (!schemaValidation.IsValid)
            {
                return new StructuredOutputNormalizationResult
                {
                    Errors = new List<string>(schemaValidation.Errors)
                };
            }

            if (!TryExtractJsonObject(rawOutput, out JsonDocument? reply))
                return NoObject();

            using (reply)
            {
                try
                {
                    using var schemaDoc = JsonDocument.Parse(format.SchemaJson ?? "");
                    var ctx = new NormalizationContext(reply.RootElement, schemaDoc.RootElement);
                    return FitTo(reply.RootElement, schemaDoc.RootElement, ctx, "$") is { } fit
                        ? new StructuredOutputNormalizationResult { IsValid = true, NormalizedContent = fit.WriteTo(new()).ToString() }
                        : new StructuredOutputNormalizationResult { Errors = ctx.Errors };
                }
                catch (Exception ex)
                {
                    return new StructuredOutputNormalizationResult
                    {
                        Errors = new List<string> { "The model response could not be held against the schema: " + ex.Message }
                    };
                }
            }
        }

        private static StructuredOutputNormalizationResult NormalizeJsonObject(string rawOutput)
        {
            if (!TryExtractJsonObject(rawOutput, out JsonDocument? reply))
                return NoObject();

            using (reply)
                return new StructuredOutputNormalizationResult { IsValid = true, NormalizedContent = JsonText.Of(reply.RootElement) };
        }

        private static StructuredOutputNormalizationResult NoObject() =>
            new() { Errors = new List<string> { "The model response did not contain a valid JSON object." } };

        /// <param name="level">How many properties and items deep the value lies that the schema describes. A reference met again
        /// at the level it was followed at describes nothing but itself, and following it never ends; met again deeper it is a
        /// recursive schema (the children of a tree's node), whose target is being validated already.</param>
        private static void ValidateSchemaNode(JsonElement schema, string path, int depth, int level,
            bool isRoot, SchemaValidationContext ctx)
        {
            if (ctx.Errors.Count >= MaxSchemaErrors || ctx.TotalPropertyCount > MaxSchemaProperties || ctx.TotalEnumValues > MaxSchemaEnumValues
                || ctx.TotalStringBytes > MaxSchemaCharacters || ++ctx.Nodes > MaxSchemaNodes)
                return;

            if (depth > 10)
            {
                ctx.Report($"Schema nesting exceeds the supported depth of 10 at {path}.");
                return;
            }

            if (schema.ValueKind != JsonValueKind.Object)
            {
                ctx.Report($"{path}: a schema must be a JSON object.");
                return;
            }

            RegisterUnsupportedKeywords(schema, path, ctx);
            RegisterEnumAndConstStats(schema, path, ctx);
            RegisterContradictoryBounds(schema, path, ctx);

            if (schema.TryGetProperty("$ref", out var refEl))
            {
                string? refPath = RefPath(refEl);
                if (!TryResolveRef(ctx.References, refPath, out JsonElement target, out string? refError))
                {
                    ctx.Report($"{path}: {refError}");
                    return;
                }

                if (ctx.ActiveRefs.TryGetValue(refPath!, out int followedAt))
                {
                    if (followedAt == level)
                        ctx.Report($"{path}: `$ref` `{refPath}` leads back to itself without describing a value.");
                    return;
                }

                ctx.ActiveRefs.Add(refPath!, level);
                ValidateSchemaNode(target, At(path, $"->$ref({refPath})"), depth + 1, level, false, ctx);
                ctx.ActiveRefs.Remove(refPath!);
                return;
            }

            if (schema.TryGetProperty("anyOf", out var anyOfEl))
            {
                if (isRoot)
                    ctx.Report("Structured outputs do not allow `anyOf` at the root schema.");

                if (anyOfEl.ValueKind != JsonValueKind.Array || anyOfEl.GetArrayLength() == 0)
                {
                    ctx.Report($"{path}: `anyOf` must be a non-empty array.");
                    return;
                }

                int idx = 0;
                foreach (var variant in anyOfEl.EnumerateArray())
                {
                    ValidateSchemaNode(variant, At(path, $".anyOf[{idx}]"), depth + 1, level, false, ctx);
                    idx++;
                }
            }

            var types = ReadTypeList(schema, path, ctx);
            bool objectLike = SchemaIsObjectLike(schema);
            bool arrayLike = schema.TryGetProperty("items", out _) || types.Contains("array");

            if (objectLike)
            {
                if (!schema.TryGetProperty("additionalProperties", out var apEl) ||
                    apEl.ValueKind != JsonValueKind.False)
                {
                    ctx.Report($"{path}: `additionalProperties: false` is required for every object schema.");
                }

                var propertyNames = new HashSet<string>(StringComparer.Ordinal);
                if (schema.TryGetProperty("properties", out var propsEl))
                {
                    if (propsEl.ValueKind != JsonValueKind.Object)
                    {
                        ctx.Report($"{path}: `properties` must be an object.");
                    }
                    else
                    {
                        foreach (var prop in propsEl.EnumerateObject())
                        {
                            propertyNames.Add(prop.Name);
                            ctx.TotalPropertyCount++;
                            ctx.TotalStringBytes += prop.Name.Length;
                            ValidateSchemaNode(prop.Value, At(path, $".properties.{prop.Name}"), depth + 1, level + 1, false, ctx);
                        }
                    }
                }

                if (!schema.TryGetProperty("required", out var requiredEl) || requiredEl.ValueKind != JsonValueKind.Array)
                {
                    ctx.Report($"{path}: `required` must be an array listing every property.");
                }
                else
                {
                    var requiredNames = new HashSet<string>(StringComparer.Ordinal);
                    foreach (var item in requiredEl.EnumerateArray())
                    {
                        if (item.ValueKind == JsonValueKind.String && item.GetString() is string reqName)
                            requiredNames.Add(reqName);
                    }

                    foreach (var propName in propertyNames)
                    {
                        if (!requiredNames.Contains(propName))
                            ctx.Report($"{path}: property `{propName}` must be listed in `required`.");
                    }

                    foreach (var reqName in requiredNames)
                    {
                        if (!propertyNames.Contains(reqName))
                            ctx.Report($"{path}: `required` contains unknown property `{reqName}`.");
                    }
                }
            }

            if (arrayLike)
            {
                if (!schema.TryGetProperty("items", out var itemsEl))
                    ctx.Report($"{path}: array schemas must define `items`.");
                else
                    ValidateSchemaNode(itemsEl, At(path, ".items"), depth + 1, level + 1, false, ctx);

                if (schema.TryGetProperty("prefixItems", out var prefixEl))
                {
                    if (prefixEl.ValueKind != JsonValueKind.Array)
                        ctx.Report($"{path}: `prefixItems` must be an array.");
                    else
                    {
                        int idx = 0;
                        foreach (var item in prefixEl.EnumerateArray())
                            ValidateSchemaNode(item, At(path, $".prefixItems[{idx++}]"), depth + 1, level + 1, false, ctx);
                    }
                }
            }

            if (schema.TryGetProperty("$defs", out var defsEl))
            {
                if (defsEl.ValueKind != JsonValueKind.Object)
                {
                    ctx.Report($"{path}: `$defs` must be an object.");
                }
                else
                {
                    foreach (var def in defsEl.EnumerateObject())
                    {
                        ctx.TotalStringBytes += def.Name.Length;
                        // A definition describes no value of this schema: a level of its own.
                        ValidateSchemaNode(def.Value, At(path, $".$defs.{def.Name}"), depth + 1, level + 1, false, ctx);
                    }
                }
            }
        }

        /// <summary>The path one step further.</summary>
        private static string At(string path, string step) => Shortened(path + Shortened(step, 200), 400);

        /// <summary>A long text by its ends: a name may have a hundred thousand characters, and lie above as many values.</summary>
        private static string Shortened(string text, int most)
        {
            if (text.Length <= most) return text;
            // (Not between the two halves of a character.)
            int head = most / 2, tail = text.Length - most / 2;
            if (char.IsHighSurrogate(text[head - 1])) head--;
            if (char.IsLowSurrogate(text[tail])) tail++;
            return $"{text[..head]}…{text[tail..]}";
        }

        private static void RegisterUnsupportedKeywords(JsonElement schema, string path, SchemaValidationContext ctx)
        {
            foreach (var prop in schema.EnumerateObject())
            {
                if (UnsupportedKeywords.Contains(prop.Name))
                    ctx.Report($"{path}: `{prop.Name}` is not supported by structured outputs.");
            }
        }

        private static void RegisterEnumAndConstStats(JsonElement schema, string path, SchemaValidationContext ctx)
        {
            if (schema.TryGetProperty("enum", out var enumEl))
            {
                if (enumEl.ValueKind != JsonValueKind.Array)
                {
                    ctx.Report($"{path}: `enum` must be an array.");
                    return;
                }

                foreach (var item in enumEl.EnumerateArray())
                {
                    if (++ctx.TotalEnumValues > MaxSchemaEnumValues)
                        return;
                    if (item.ValueKind == JsonValueKind.String)
                        ctx.TotalStringBytes += item.GetString()?.Length ?? 0;
                }
            }

            if (schema.TryGetProperty("const", out var constEl) && constEl.ValueKind == JsonValueKind.String)
                ctx.TotalStringBytes += constEl.GetString()?.Length ?? 0;
        }

        private static readonly (string Least, string Most)[] BoundPairs =
            [("minLength", "maxLength"), ("minItems", "maxItems"), ("minimum", "maximum")];

        /// <summary>Nothing lies between such bounds: no reply keeps both, and no grammar can be written for them.</summary>
        private static void RegisterContradictoryBounds(JsonElement schema, string path, SchemaValidationContext ctx)
        {
            foreach ((string least, string most) in BoundPairs)
                if (Bound(least) is double low && Bound(most) is double high && low > high)
                    ctx.Report($"{path}: `{least}` is greater than `{most}`.");

            double? Bound(string keyword) => schema.TryGetProperty(keyword, out var bound) && bound.ValueKind == JsonValueKind.Number
                && bound.TryGetDouble(out double value) ? value : null;
        }

        private static HashSet<string> ReadTypeList(JsonElement schema, string path, SchemaValidationContext ctx)
        {
            var types = new HashSet<string>(StringComparer.Ordinal);
            if (!schema.TryGetProperty("type", out var typeEl))
                return types;

            if (typeEl.ValueKind == JsonValueKind.String)
            {
                string typeName = typeEl.GetString() ?? "";
                if (SupportedPrimitiveTypes.Contains(typeName))
                    types.Add(typeName);
                else
                    ctx.Report($"{path}: unsupported type `{typeName}`.");
                return types;
            }

            if (typeEl.ValueKind == JsonValueKind.Array)
            {
                foreach (var item in typeEl.EnumerateArray())
                {
                    if (item.ValueKind != JsonValueKind.String)
                    {
                        ctx.Report($"{path}: `type` arrays may only contain strings.");
                        continue;
                    }

                    string typeName = item.GetString() ?? "";
                    if (SupportedPrimitiveTypes.Contains(typeName))
                        types.Add(typeName);
                    else
                        ctx.Report($"{path}: unsupported type `{typeName}`.");
                }
                return types;
            }

            ctx.Report($"{path}: `type` must be a string or array of strings.");
            return types;
        }

        /// <summary>
        /// What the check makes of a value of the reply: that value, or an object or a list put together of what it makes of others. Nothing
        /// changes it once it is made, for the variants of an <c>anyOf</c> have it in common; it is written when all has been read.
        /// </summary>
        /// <param name="Changes">What is changed: one for each null that is filled in, and for each property that is left out more than
        /// any number of those.</param>
        private sealed record Fit(long Changes, JsonElement Value, OrderedDictionary<string, Fit>? Members = null, List<Fit>? Items = null)
        {
            public StringBuilder WriteTo(StringBuilder text)
            {
                string between = "";
                if (Members != null)
                {
                    text.Append('{');
                    foreach ((string name, Fit value) in Members)
                    {
                        value.WriteTo(JsonText.Write(text.Append(between), name).Append(':'));
                        between = ",";
                    }
                    return text.Append('}');
                }
                if (Items == null) return JsonText.Write(text, Value);
                text.Append('[');
                foreach (Fit item in Items)
                {
                    item.WriteTo(text.Append(between));
                    between = ",";
                }
                return text.Append(']');
            }
        }

        private const string TooManyAttempts = "the response takes too many attempts to match the variants of the schema.";

        private static readonly Fit FilledIn = new(1, JsonSerializer.SerializeToElement<object?>(null));

        /// <summary>What is made of a value by the schema that describes it; null where it does not fit. Why it does not goes to the errors
        /// with the <paramref name="path"/> to it, which is null where nobody asks: of one variant among several.</summary>
        private static Fit? FitTo(JsonElement value, JsonElement schema, NormalizationContext ctx, string? path)
        {
            if (!RuntimeHelpers.TryEnsureSufficientExecutionStack())
                return ctx.Refuse(path, "the response is nested too deep.");
            if (++ctx.Steps > ctx.MaxSteps)
                return ctx.Refuse(path, TooManyAttempts);

            if (schema.TryGetProperty("$ref", out var refEl))
            {
                string? refPath = RefPath(refEl);
                if (!TryResolveRef(ctx.References, refPath, out JsonElement target, out string? refError))
                    return ctx.Refuse(path, refError);
                if (path != null)
                    return FitTo(value, target, ctx, path);

                // Every variant that has a value of this definition asks for the same: of a tree whose nodes may be of eight kinds eight
                // times at each of its levels.
                (int, string) asked = (ctx.PlaceOf(value), refPath!);
                if (!ctx.Fits.TryGetValue(asked, out Fit? known))
                {
                    known = FitTo(value, target, ctx, null);
                    if (ctx.Steps <= ctx.MaxSteps) ctx.Fits[asked] = known;   // (or it was not looked at to its end)
                }
                return known;
            }

            if (schema.TryGetProperty("anyOf", out var anyOfEl))
            {
                // The first variant that takes the value as it is, or else the one that leaves out the least of it, and fills in the least.
                Fit? best = null;
                int maxSteps = ctx.MaxSteps;
                foreach (var variant in anyOfEl.EnumerateArray())
                {
                    if (FitTo(value, variant, ctx, null) is { } fit && (best == null || fit.Changes < best.Changes))
                        best = fit;
                    if (best?.Changes == 0)
                        break;
                    if (best != null)
                        ctx.MaxSteps = Math.Min(maxSteps, MaxStepsToABetterVariant);
                }
                ctx.MaxSteps = maxSteps;
                return best ?? ctx.Refuse(path, ctx.Steps > maxSteps ? TooManyAttempts : "value did not match any schema in `anyOf`.");
            }

            List<string> types = NamedTypes(schema);
            if (value.ValueKind == JsonValueKind.Null && types.Contains("null"))
                return new Fit(0, value);

            Fit? made = value.ValueKind == JsonValueKind.Object && SchemaIsObjectLike(schema) ? FitObject(value, schema, ctx, path)
                : value.ValueKind == JsonValueKind.Array && (types.Contains("array") || schema.TryGetProperty("items", out _)) ? FitArray(value, schema, ctx, path)
                : FitPrimitive(value, types, ctx, path);
            return made == null || IsListed(made, schema) ? made : ctx.Refuse(path, "value is not among those that the schema lists.");
        }

        private static Fit? FitObject(JsonElement value, JsonElement schema, NormalizationContext ctx, string? path)
        {
            // (What these say of an object without properties of its own is not checked, so nothing of it is left out.)
            bool described = schema.TryGetProperty("properties", out var propsEl) && propsEl.ValueKind == JsonValueKind.Object
                && propsEl.EnumerateObject().Any();
            if (!described && new[] { "oneOf", "allOf", "enum", "const" }.Any(keyword => schema.TryGetProperty(keyword, out _)))
                return new Fit(0, value);

            var members = new OrderedDictionary<string, Fit>(StringComparer.Ordinal);
            long changes = value.GetPropertyCount() * PropertyLeftOut;
            foreach (var prop in described ? propsEl.EnumerateObject() : default)
            {
                if (value.TryGetProperty(prop.Name, out var childValue))
                {
                    if (FitTo(childValue, prop.Value, ctx, path == null ? null : At(path, "." + prop.Name)) is not { } child)
                        return null;
                    members[prop.Name] = child;
                    changes += child.Changes - PropertyLeftOut;
                }
                else if (AllowsNull(prop.Value, ctx))
                {
                    members[prop.Name] = FilledIn;
                    changes += FilledIn.Changes;
                }
                else
                {
                    return ctx.Refuse(path, $"missing required property `{prop.Name}`.");
                }
            }
            return new Fit(changes, value, Members: members);
        }

        private static Fit? FitArray(JsonElement value, JsonElement schema, NormalizationContext ctx, string? path)
        {
            if (!schema.TryGetProperty("items", out var itemsEl))
                return new Fit(0, value);

            // (`items` describes what follows the ones of `prefixItems`.)
            int described = schema.TryGetProperty("prefixItems", out var prefixEl) && prefixEl.ValueKind == JsonValueKind.Array
                ? prefixEl.GetArrayLength() : 0;
            var items = new List<Fit>();
            long changes = 0;
            foreach (var item in value.EnumerateArray())
            {
                if (FitTo(item, items.Count < described ? prefixEl[items.Count] : itemsEl, ctx, path == null ? null : At(path, $"[{items.Count}]")) is not { } child)
                    return null;
                items.Add(child);
                changes += child.Changes;
            }
            return new Fit(changes, value, Items: items);
        }

        private static Fit? FitPrimitive(JsonElement value, List<string> types, NormalizationContext ctx, string? path)
        {
            if (types.Count == 0 || types.Contains(TypeOf(value)))
                return new Fit(0, value);
            if (value.ValueKind != JsonValueKind.Number || !types.Contains("integer"))
                return ctx.Refuse(path, $"expected {string.Join(" or ", types)}, not {TypeOf(value)}.");
            if (value.TryGetInt64(out _))
                return new Fit(0, value);
            // (What rounding left of one, 6.9999999999999, is that one. A decimal has the digits for that; a double has no room for the fraction
            // of 9007199254740992.5.)
            if (value.TryGetDecimal(out decimal number) && Math.Abs(number) < long.MaxValue && Math.Abs(number - Math.Round(number)) < 1e-9m)
                return new Fit(0, JsonSerializer.SerializeToElement((long)Math.Round(number)));
            return JsonText.IsWhole(value) ? new Fit(0, value) : ctx.Refuse(path, "expected an integer.");
        }

        private static string TypeOf(JsonElement value) => value.ValueKind switch
        {
            JsonValueKind.String => "string",
            JsonValueKind.Number => "number",
            JsonValueKind.True or JsonValueKind.False => "boolean",
            JsonValueKind.Object => "object",
            JsonValueKind.Array => "array",
            _ => "null",
        };

        /// <summary>The types that a schema names; none where it leaves them open.</summary>
        private static List<string> NamedTypes(JsonElement schema) =>
            !schema.TryGetProperty("type", out var typeEl) ? new() : typeEl.ValueKind != JsonValueKind.Array ? new() { typeEl.GetString() ?? "" }
                : typeEl.EnumerateArray().Select(item => item.GetString() ?? "").ToList();

        /// <summary>Whether what was made of a value is one of those that the schema lists, if it lists any. (Null is, where its type is allowed.)</summary>
        private static bool IsListed(Fit made, JsonElement schema)
        {
            bool one = schema.TryGetProperty("const", out var constEl), some = schema.TryGetProperty("enum", out var enumEl);
            if (made.Value.ValueKind == JsonValueKind.Null || (!one && !some))
                return true;
            JsonElement value = made.Changes == 0 ? made.Value : JsonElement.Parse(made.WriteTo(new()).ToString(), ReplyReading);
            return (!one || JsonElement.DeepEquals(value, constEl)) && (!some || enumEl.EnumerateArray().Any(listed => JsonElement.DeepEquals(value, listed)));
        }

        /// <summary>Whether every reply a <c>json_schema</c> format allows is a JSON object: its root names no other type
        /// (<c>["object", "null"]</c> is valid, too).</summary>
        public static bool AllowsOnlyObjects(StructuredOutputFormat format)
        {
            ArgumentNullException.ThrowIfNull(format);
            if (format.Kind != StructuredOutputKind.JsonSchema || string.IsNullOrWhiteSpace(format.SchemaJson)) return false;
            try
            {
                using JsonDocument document = JsonDocument.Parse(format.SchemaJson);
                JsonElement schema = document.RootElement;
                return TryFollowRefs(new(schema), ref schema) && schema.TryGetProperty("type", out var type)
                    && type.ValueKind == JsonValueKind.String && type.GetString() == "object";
            }
            catch (Exception ex) when (ex is JsonException or InvalidOperationException)
            {
                return false;
            }
        }

        /// <summary>From a schema that is a reference to the one that describes the value; false where there is none: the target
        /// is missing or no schema, or the references never end.</summary>
        private static bool TryFollowRefs(JsonReferences references, ref JsonElement schema)
        {
            for (int hops = 0; schema.ValueKind == JsonValueKind.Object && schema.TryGetProperty("$ref", out var refEl); hops++)
                if (hops == 10 || !TryResolveRef(references, RefPath(refEl), out schema, out _))
                    return false;
            return schema.ValueKind == JsonValueKind.Object;
        }

        private static string? RefPath(JsonElement reference)
            => reference.ValueKind == JsonValueKind.String ? reference.GetString() : null;

        private static bool SchemaAllowsObject(JsonElement schema, JsonReferences references)
        {
            if (!TryFollowRefs(references, ref schema))
                return false;

            if (schema.TryGetProperty("type", out var typeEl))
            {
                if (typeEl.ValueKind == JsonValueKind.String)
                    return string.Equals(typeEl.GetString(), "object", StringComparison.Ordinal);

                if (typeEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (var item in typeEl.EnumerateArray())
                    {
                        if (item.ValueKind == JsonValueKind.String &&
                            string.Equals(item.GetString(), "object", StringComparison.Ordinal))
                            return true;
                    }
                }
            }

            return schema.TryGetProperty("properties", out _)
                || schema.TryGetProperty("additionalProperties", out _);
        }

        private static bool SchemaIsObjectLike(JsonElement schema)
        {
            return schema.TryGetProperty("properties", out _)
                || schema.TryGetProperty("additionalProperties", out _)
                || (schema.TryGetProperty("type", out var typeEl) &&
                    ((typeEl.ValueKind == JsonValueKind.String && typeEl.GetString() == "object") ||
                     (typeEl.ValueKind == JsonValueKind.Array && ArrayContainsType(typeEl, "object"))));
        }

        /// <summary>For a validated schema: its references and variants end (<see cref="ValidateSchemaNode"/>).</summary>
        private static bool AllowsNull(JsonElement schema, NormalizationContext ctx)
        {
            if (schema.TryGetProperty("$ref", out var refEl))
            {
                string refPath = RefPath(refEl) ?? "";
                if (!ctx.AllowNull.TryGetValue(refPath, out bool known))
                    ctx.AllowNull[refPath] = known = TryResolveRef(ctx.References, refPath, out JsonElement target, out _) && AllowsNull(target, ctx);
                return known;
            }

            return schema.TryGetProperty("type", out _) ? NamedTypes(schema).Contains("null")
                : schema.TryGetProperty("anyOf", out var anyOfEl) && anyOfEl.EnumerateArray().Any(variant => AllowsNull(variant, ctx));
        }

        private static bool ArrayContainsType(JsonElement typeArray, string expected)
        {
            foreach (var item in typeArray.EnumerateArray())
            {
                if (item.ValueKind == JsonValueKind.String &&
                    string.Equals(item.GetString(), expected, StringComparison.Ordinal))
                    return true;
            }
            return false;
        }

        private static bool TryResolveRef(JsonReferences references, string? refPath,
            out JsonElement target, [NotNullWhen(false)] out string? error)
        {
            target = default;
            error = string.IsNullOrWhiteSpace(refPath) ? "`$ref` must be a non-empty string."
                : refPath != "#" && !refPath.StartsWith("#/", StringComparison.Ordinal) ? $"Only local refs are supported, but received `{refPath}`."
                : !references.TryResolve(refPath, out target) ? $"Could not resolve `$ref` path `{refPath}`."
                : null;
            return error == null;
        }

        /// <summary>The object that a text is, or that it holds: the first that a code block begins with, or else the first of all. What lies
        /// within one that cannot be read, or that was cut off, is not the reply.</summary>
        private static bool TryExtractJsonObject(string rawOutput, [NotNullWhen(true)] out JsonDocument? document)
        {
            string text = rawOutput.Trim();
            if (TryParseObject(text, out document))
                return true;

            int block = -1;   // where what a code block holds begins
            for (int i = 0; i < text.Length;)
            {
                if (text.AsSpan(i).StartsWith("```"))
                {
                    i += 3;
                    if (text.AsSpan(i).StartsWith("json", StringComparison.OrdinalIgnoreCase))
                        i += 4;
                    while (i < text.Length && char.IsWhiteSpace(text[i]))
                        i++;
                    block = i;
                }
                // (A brace of the text, as in "the set {x}", begins no object.)
                else if (text[i] != '{' || text.AsSpan(i + 1).TrimStart() is not ['"' or '}', ..])
                {
                    i++;
                }
                else if (!TryReadBalancedObject(text, i, out string? candidate))
                {
                    if (i == block)
                    {
                        document?.Dispose();
                        document = null;
                    }
                    break;
                }
                else
                {
                    if ((document == null || i == block) && TryParseObject(candidate, out JsonDocument? read))
                    {
                        document?.Dispose();
                        document = read;
                        if (i == block)
                            break;
                    }
                    i += candidate.Length;
                }
            }
            return document != null;
        }

        private static bool TryParseObject(string text, [NotNullWhen(true)] out JsonDocument? document)
        {
            document = null;
            if (!text.StartsWith('{'))
                return false;
            try
            {
                document = JsonText.Parse(text, ReplyReading);
                return true;
            }
            catch (Exception ex) when (ex is JsonException or ArgumentException)
            {
                return false;
            }
        }

        private static bool TryReadBalancedObject(string text, int startIndex, [NotNullWhen(true)] out string? json)
        {
            json = null;
            bool inString = false;
            bool escaping = false;
            int depth = 0;

            for (int i = startIndex; i < text.Length; i++)
            {
                char ch = text[i];
                if (escaping)
                {
                    escaping = false;
                    continue;
                }

                if (ch == '\\' && inString)
                {
                    escaping = true;
                    continue;
                }

                if (ch == '"')
                {
                    inString = !inString;
                    continue;
                }

                if (inString)
                    continue;

                if (ch == '{')
                    depth++;
                else if (ch == '}')
                    depth--;

                if (depth == 0)
                {
                    json = text.Substring(startIndex, i - startIndex + 1);
                    return true;
                }
            }

            return false;
        }

        private sealed class SchemaValidationContext(JsonElement rootSchema, List<string> errors)
        {
            public JsonReferences References { get; } = new(rootSchema);
            public List<string> Errors { get; } = errors;

            public void Report(string error)
            {
                if (Errors.Count < MaxSchemaErrors)
                    Errors.Add(Shortened(error, 1_000));
            }

            /// <summary>The references being followed, with the level each was followed at.</summary>
            public Dictionary<string, int> ActiveRefs { get; } = new(StringComparer.Ordinal);
            public int Nodes { get; set; }
            public int TotalPropertyCount { get; set; }
            public int TotalEnumValues { get; set; }
            public int TotalStringBytes { get; set; }
        }

        private sealed class NormalizationContext(JsonElement reply, JsonElement rootSchema)
        {
            public JsonReferences References { get; } = new(rootSchema);
            public List<string> Errors { get; } = new();
            public int Steps { get; set; }
            public int MaxSteps { get; set; } = MaxNormalizationSteps;

            /// <summary>What was made of the values that lie within a variant, by where they are and what refers to the definition.</summary>
            public Dictionary<(int Place, string Reference), Fit?> Fits { get; } = new();

            /// <summary>Whether the definitions that properties left out refer to allow null.</summary>
            public Dictionary<string, bool> AllowNull { get; } = new(StringComparer.Ordinal);

            /// <summary>Where the text of a value begins in the reply's, which is where no other does.</summary>
            public int PlaceOf(JsonElement value)
            {
                JsonMarshal.GetRawUtf8Value(reply).Overlaps(JsonMarshal.GetRawUtf8Value(value), out int place);
                return place;
            }

            public Fit? Refuse(string? path, string why)
            {
                if (path != null) Errors.Add(Shortened($"{path}: {why}", 1_000));
                return null;
            }
        }
    }
}
