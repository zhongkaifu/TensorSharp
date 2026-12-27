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
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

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

        /// <summary>How many times a reply's values are held against a schema. A reply takes a few times its number of values; the
        /// variants of nested <c>anyOf</c>s that differ late in the value are tried again at each of its levels. Beside a variant
        /// that fits, another that fits better is looked for only at first.</summary>
        private const int MaxNormalizationSteps = 3_000_000, MaxStepsToABetterVariant = 1_000_000;
        private const long PropertyLeftOut = 1L << 32;

        private const int MaxSchemaEnumValues = 1_000, MaxSchemaCharacters = 120_000, MaxSchemaErrors = 16;

        /// <summary>How deep a reply is read. The reader's own 64 levels are a list of as many cells, and the grammar of a schema that
        /// refers to itself ends nowhere.</summary>
        private const int MaxReplyDepth = 256;

        private static readonly JsonDocumentOptions ReplyReading = new() { MaxDepth = MaxReplyDepth };
        private static readonly JsonSerializerOptions ReplyWriting = new() { MaxDepth = MaxReplyDepth };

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

            if (!SchemaAllowsObject(root, root))
                errors.Add("Structured outputs require the schema root to describe a JSON object.");

            var ctx = new SchemaValidationContext(root, errors);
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

            if (!TryExtractJsonObject(rawOutput, out string? candidateJson, out string? extractError))
            {
                return new StructuredOutputNormalizationResult
                {
                    Errors = new List<string> { extractError }
                };
            }

            try
            {
                using var valueDoc = JsonDocument.Parse(candidateJson, ReplyReading);
                using var schemaDoc = JsonDocument.Parse(format.SchemaJson ?? "");

                var errors = new List<string>();
                if (!TryNormalizeValue(valueDoc.RootElement, schemaDoc.RootElement, new NormalizationContext(schemaDoc.RootElement),
                    "$", errors, out JsonNode? normalizedNode))
                {
                    return new StructuredOutputNormalizationResult { Errors = errors };
                }

                if (normalizedNode is not JsonObject)
                {
                    return new StructuredOutputNormalizationResult
                    {
                        Errors = new List<string> { "Structured outputs require a JSON object response." }
                    };
                }

                return new StructuredOutputNormalizationResult
                {
                    IsValid = true,
                    NormalizedContent = JsonText.Of(JsonSerializer.SerializeToElement(normalizedNode, ReplyWriting))
                };
            }
            catch (Exception ex)
            {
                return new StructuredOutputNormalizationResult
                {
                    Errors = new List<string> { "The model response could not be parsed as JSON: " + ex.Message }
                };
            }
        }

        private static StructuredOutputNormalizationResult NormalizeJsonObject(string rawOutput)
        {
            if (!TryExtractJsonObject(rawOutput, out string? candidateJson, out string? extractError))
            {
                return new StructuredOutputNormalizationResult
                {
                    Errors = new List<string> { extractError }
                };
            }

            try
            {
                using var doc = JsonDocument.Parse(candidateJson, ReplyReading);
                if (doc.RootElement.ValueKind != JsonValueKind.Object)
                {
                    return new StructuredOutputNormalizationResult
                    {
                        Errors = new List<string> { "response_format.type=json_object requires the model to return a JSON object." }
                    };
                }

                return new StructuredOutputNormalizationResult
                {
                    IsValid = true,
                    NormalizedContent = JsonText.Of(doc.RootElement)
                };
            }
            catch (Exception ex)
            {
                return new StructuredOutputNormalizationResult
                {
                    Errors = new List<string> { "The model response could not be parsed as JSON: " + ex.Message }
                };
            }
        }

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
                if (!TryResolveRef(ctx.RootSchema, refPath, out JsonElement target, out string? refError))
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

        private static bool TryNormalizeValue(JsonElement value, JsonElement schema, NormalizationContext ctx,
            string path, List<string> errors, out JsonNode? normalized)
        {
            normalized = null;
            if (!RuntimeHelpers.TryEnsureSufficientExecutionStack())
            {
                errors.Add($"{path}: the response is nested too deep.");
                return false;
            }
            if (++ctx.Steps > ctx.MaxSteps)
            {
                errors.Add($"{path}: the response takes too many attempts to match the variants of the schema.");
                return false;
            }

            if (schema.TryGetProperty("$ref", out var refEl))
            {
                string? refPath = RefPath(refEl);
                if (!TryResolveRef(ctx.RootSchema, refPath, out JsonElement target, out string? refError))
                {
                    errors.Add($"{path}: {refError}");
                    return false;
                }
                return TryNormalizeValue(value, target, ctx, path, errors, out normalized);
            }

            if (schema.TryGetProperty("anyOf", out var anyOfEl))
            {
                // The first variant that takes the value as it is, or else the one that leaves out the least of it, and fills in the least.
                long before = ctx.Changes, least = long.MaxValue;
                int maxSteps = ctx.MaxSteps;
                foreach (var variant in anyOfEl.EnumerateArray())
                {
                    ctx.Changes = before;
                    if (TryNormalizeValue(value, variant, ctx, path, new List<string>(), out JsonNode? fitting) && ctx.Changes - before < least)
                        (normalized, least) = (fitting, ctx.Changes - before);
                    if (least == 0)
                        break;
                    if (least < long.MaxValue)
                        ctx.MaxSteps = Math.Min(maxSteps, MaxStepsToABetterVariant);
                }
                ctx.MaxSteps = maxSteps;
                if (least < long.MaxValue)
                {
                    ctx.Changes = before + least;
                    return true;
                }

                errors.Add($"{path}: value did not match any schema in `anyOf`.");
                return false;
            }

            var typeCtx = new SchemaValidationContext(ctx.RootSchema, new List<string>());
            var types = ReadTypeList(schema, path, typeCtx);

            if (types.Contains("null") && value.ValueKind == JsonValueKind.Null)
            {
                normalized = null;
                return true;
            }

            if (SchemaMatchesObject(value, schema, ctx, path, errors, out normalized))
                return CheckEnumAndConst(schema, normalized, errors, path, allowNullFallback: true);

            if (SchemaMatchesArray(value, schema, ctx, path, errors, out normalized))
                return CheckEnumAndConst(schema, normalized, errors, path, allowNullFallback: true);

            if (TryNormalizePrimitive(value, types, path, errors, out normalized))
                return CheckEnumAndConst(schema, normalized, errors, path, allowNullFallback: true);

            if (typeCtx.Errors.Count > 0)
                errors.AddRange(typeCtx.Errors);
            return false;
        }

        private static bool SchemaMatchesObject(JsonElement value, JsonElement schema, NormalizationContext ctx,
            string path, List<string> errors, out JsonNode? normalized)
        {
            normalized = null;
            if (!SchemaIsObjectLike(schema))
                return false;

            if (value.ValueKind != JsonValueKind.Object)
            {
                errors.Add($"{path}: expected an object.");
                return false;
            }

            // (What these say of an object without properties of its own is not checked, so nothing of it is left out.)
            bool described = schema.TryGetProperty("properties", out var propsEl) && propsEl.ValueKind == JsonValueKind.Object
                && propsEl.EnumerateObject().Any();
            if (!described && new[] { "oneOf", "allOf", "enum", "const" }.Any(keyword => schema.TryGetProperty(keyword, out _)))
            {
                normalized = NodeOf(value);
                return true;
            }

            var result = new JsonObject();
            ctx.Changes += value.GetPropertyCount() * PropertyLeftOut;
            foreach (var prop in described ? propsEl.EnumerateObject() : default)
            {
                if (value.TryGetProperty(prop.Name, out var childValue))
                {
                    if (!TryNormalizeValue(childValue, prop.Value, ctx, At(path, "." + prop.Name), errors, out JsonNode? childNode))
                        return false;
                    result[prop.Name] = childNode;
                    ctx.Changes -= PropertyLeftOut;
                }
                else if (AllowsNull(prop.Value, ctx.RootSchema))
                {
                    result[prop.Name] = null;
                    ctx.Changes++;
                }
                else
                {
                    errors.Add($"{path}: missing required property `{prop.Name}`.");
                    return false;
                }
            }

            normalized = result;
            return true;
        }

        private static bool SchemaMatchesArray(JsonElement value, JsonElement schema, NormalizationContext ctx,
            string path, List<string> errors, out JsonNode? normalized)
        {
            normalized = null;
            bool arrayLike = schema.TryGetProperty("items", out _)
                || (schema.TryGetProperty("type", out var typeEl) &&
                    ((typeEl.ValueKind == JsonValueKind.String && typeEl.GetString() == "array") ||
                     (typeEl.ValueKind == JsonValueKind.Array && ArrayContainsType(typeEl, "array"))));
            if (!arrayLike)
                return false;

            if (value.ValueKind != JsonValueKind.Array)
            {
                errors.Add($"{path}: expected an array.");
                return false;
            }

            if (!schema.TryGetProperty("items", out var itemsEl))
            {
                normalized = NodeOf(value);
                return true;
            }

            // (`items` describes what follows the ones of `prefixItems`.)
            int described = schema.TryGetProperty("prefixItems", out var prefixEl) && prefixEl.ValueKind == JsonValueKind.Array
                ? prefixEl.GetArrayLength() : 0;
            var result = new JsonArray();
            int index = 0;
            foreach (var item in value.EnumerateArray())
            {
                if (!TryNormalizeValue(item, index < described ? prefixEl[index] : itemsEl, ctx, At(path, $"[{index}]"), errors, out JsonNode? childNode))
                    return false;
                result.Add(childNode);
                index++;
            }

            normalized = result;
            return true;
        }

        private static JsonNode? NodeOf(JsonElement value) => JsonNode.Parse(value.GetRawText(), documentOptions: ReplyReading);

        private static bool TryNormalizePrimitive(JsonElement value, HashSet<string> types,
            string path, List<string> errors, out JsonNode? normalized)
        {
            normalized = null;

            if (types.Count == 0)
            {
                if (value.ValueKind == JsonValueKind.Null)
                    return true;
                normalized = NodeOf(value);
                return normalized != null;
            }

            if (types.Contains("string") && value.ValueKind == JsonValueKind.String)
            {
                normalized = JsonValue.Create(value.GetString());
                return true;
            }

            if (types.Contains("boolean") &&
                (value.ValueKind == JsonValueKind.True || value.ValueKind == JsonValueKind.False))
            {
                normalized = JsonValue.Create(value.GetBoolean());
                return true;
            }

            if (types.Contains("number") && value.ValueKind == JsonValueKind.Number)
            {
                normalized = NodeOf(value);
                return normalized != null;
            }

            if (types.Contains("integer") && value.ValueKind == JsonValueKind.Number)
            {
                if (value.TryGetInt64(out long asInt))
                {
                    normalized = JsonValue.Create(asInt);
                    return true;
                }

                if (value.TryGetDouble(out double asDouble) && Math.Abs(asDouble - Math.Round(asDouble)) < 1e-9)
                {
                    // (Beyond 2^53 a double is not the number that was written.)
                    normalized = Math.Abs(asDouble) < 1L << 53 ? JsonValue.Create((long)Math.Round(asDouble)) : NodeOf(value);
                    return true;
                }

                errors.Add($"{path}: expected an integer.");
                return false;
            }

            if (types.Contains("null") && value.ValueKind == JsonValueKind.Null)
            {
                normalized = null;
                return true;
            }

            errors.Add($"{path}: value does not match the schema type.");
            return false;
        }

        private static bool CheckEnumAndConst(JsonElement schema, JsonNode? normalized,
            List<string> errors, string path, bool allowNullFallback)
        {
            if (normalized == null && allowNullFallback)
                return true;

            if (schema.TryGetProperty("const", out var constEl))
            {
                JsonNode? constNode = JsonNode.Parse(constEl.GetRawText());
                if (!JsonNode.DeepEquals(normalized, constNode))
                {
                    errors.Add($"{path}: value does not match the schema const.");
                    return false;
                }
            }

            if (schema.TryGetProperty("enum", out var enumEl))
            {
                bool matched = false;
                foreach (var enumValue in enumEl.EnumerateArray())
                {
                    JsonNode? enumNode = JsonNode.Parse(enumValue.GetRawText());
                    if (JsonNode.DeepEquals(normalized, enumNode))
                    {
                        matched = true;
                        break;
                    }
                }

                if (!matched)
                {
                    errors.Add($"{path}: value is not in the schema enum.");
                    return false;
                }
            }

            return true;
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
                return TryFollowRefs(document.RootElement, ref schema) && schema.TryGetProperty("type", out var type)
                    && type.ValueKind == JsonValueKind.String && type.GetString() == "object";
            }
            catch (Exception ex) when (ex is JsonException or InvalidOperationException)
            {
                return false;
            }
        }

        /// <summary>From a schema that is a reference to the one that describes the value; false where there is none: the target
        /// is missing or no schema, or the references never end.</summary>
        private static bool TryFollowRefs(JsonElement rootSchema, ref JsonElement schema)
        {
            for (int hops = 0; schema.ValueKind == JsonValueKind.Object && schema.TryGetProperty("$ref", out var refEl); hops++)
                if (hops == 10 || !TryResolveRef(rootSchema, RefPath(refEl), out schema, out _))
                    return false;
            return schema.ValueKind == JsonValueKind.Object;
        }

        private static string? RefPath(JsonElement reference)
            => reference.ValueKind == JsonValueKind.String ? reference.GetString() : null;

        private static bool SchemaAllowsObject(JsonElement schema, JsonElement rootSchema)
        {
            if (!TryFollowRefs(rootSchema, ref schema))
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
        private static bool AllowsNull(JsonElement schema, JsonElement rootSchema)
        {
            if (!TryFollowRefs(rootSchema, ref schema))
                return false;

            if (schema.TryGetProperty("type", out var typeEl))
            {
                if (typeEl.ValueKind == JsonValueKind.String)
                    return typeEl.GetString() == "null";
                if (typeEl.ValueKind == JsonValueKind.Array)
                    return ArrayContainsType(typeEl, "null");
            }

            if (schema.TryGetProperty("anyOf", out var anyOfEl))
            {
                foreach (var variant in anyOfEl.EnumerateArray())
                {
                    if (AllowsNull(variant, rootSchema))
                        return true;
                }
            }

            return false;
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

        private static bool TryResolveRef(JsonElement rootSchema, string? refPath,
            out JsonElement target, [NotNullWhen(false)] out string? error)
        {
            target = default;
            error = null;

            if (string.IsNullOrWhiteSpace(refPath))
            {
                error = "`$ref` must be a non-empty string.";
                return false;
            }

            if (refPath == "#")
            {
                target = rootSchema;
                return true;
            }

            if (!refPath.StartsWith("#/", StringComparison.Ordinal))
            {
                error = $"Only local refs are supported, but received `{refPath}`.";
                return false;
            }

            JsonElement current = rootSchema;
            string[] segments = refPath.Substring(2).Split('/');
            foreach (var rawSegment in segments)
            {
                string segment = rawSegment.Replace("~1", "/").Replace("~0", "~");
                if (current.ValueKind != JsonValueKind.Object || !current.TryGetProperty(segment, out current))
                {
                    error = $"Could not resolve `$ref` path `{refPath}`.";
                    return false;
                }
            }

            target = current;
            return true;
        }

        private static bool TryExtractJsonObject(string rawOutput, [NotNullWhen(true)] out string? json, [NotNullWhen(false)] out string? error)
        {
            error = null;

            string trimmed = rawOutput.Trim();
            if (TryParseCandidate(trimmed, out json))
                return true;

            var fenceMatches = Regex.Matches(trimmed, "```(?:json)?\\s*(.*?)\\s*```",
                RegexOptions.IgnoreCase | RegexOptions.Singleline);
            foreach (Match match in fenceMatches)
            {
                if (match.Groups.Count > 1 && TryParseCandidate(match.Groups[1].Value.Trim(), out json))
                    return true;
            }

            // The first object in the text around it. What lies within one that cannot be read, or that was cut off, is not the reply.
            for (int i = trimmed.IndexOf('{'); i >= 0; i = trimmed.IndexOf('{', i))
            {
                // (A brace of the text, as in "the set {x}", begins no object.)
                if (trimmed.AsSpan(i + 1).TrimStart() is not ['"' or '}', ..])
                    i++;
                else if (!TryReadBalancedObject(trimmed, i, out string? candidate))
                    break;
                else if (TryParseCandidate(candidate, out json))
                    return true;
                else
                    i += candidate.Length;
            }

            error = "The model response did not contain a valid JSON object.";
            return false;
        }

        private static bool TryParseCandidate(string candidate, [NotNullWhen(true)] out string? json)
        {
            json = null;
            if (string.IsNullOrWhiteSpace(candidate))
                return false;

            try
            {
                using var doc = JsonText.Parse(candidate, ReplyReading);
                if (doc.RootElement.ValueKind != JsonValueKind.Object)
                    return false;
                json = JsonSerializer.Serialize(doc.RootElement, ReplyWriting);
                return true;
            }
            catch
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

        private sealed class SchemaValidationContext
        {
            public SchemaValidationContext(JsonElement rootSchema, List<string> errors)
            {
                RootSchema = rootSchema;
                Errors = errors;
            }

            public JsonElement RootSchema { get; }
            public List<string> Errors { get; }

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

        private sealed class NormalizationContext(JsonElement rootSchema)
        {
            public JsonElement RootSchema { get; } = rootSchema;
            public int Steps { get; set; }
            public int MaxSteps { get; set; } = MaxNormalizationSteps;

            /// <summary>What was changed of the reply so far: one for each null that was filled in, and for each property that was left
            /// out more than any number of those.</summary>
            public long Changes { get; set; }
        }
    }
}
