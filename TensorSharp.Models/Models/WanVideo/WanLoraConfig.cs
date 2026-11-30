// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Text.Json;
using TensorSharp.Runtime;

namespace TensorSharp.Models.WanVideo
{
    /// <summary>
    /// A <c>wan-lora</c> plug-in config (config/lora/wan-*.json): its weights, and what it may declare beside them - the step
    /// count a step-distillation adapter samples with by default (<c>"sampling": { "steps": N }</c>, guidance then off), the
    /// A14B expert it adapts (<c>"expert": "high" | "low"</c>) and its strength (<c>"scale"</c>, which an explicit
    /// <c>--lora-scale</c> overrides). Bare weights declare none of these; their file or folder name may say the first two.
    /// </summary>
    public sealed record WanLoraConfig(string WeightsFileName, int Steps, int? Expert, float? Scale = null)
    {
        private static readonly JsonDocumentOptions Options = new() { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true };

        /// <summary>Read a <c>wan-lora</c> config; anything else is refused naming the file.</summary>
        public static WanLoraConfig Load(string path)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path), Options);
            JsonElement root = doc.RootElement;
            if (!root.TryGetProperty("type", out JsonElement type) || type.GetString() != LoraCliFlags.WanPluginType)
                throw new ArgumentException($"{path} is not a {LoraCliFlags.WanPluginType} plug-in config.");
            string weights = root.TryGetProperty("weights", out JsonElement w)
                ? (w.ValueKind == JsonValueKind.String ? w.GetString() : w.TryGetProperty("path", out JsonElement p) ? p.GetString() : null)
                : null;
            if (string.IsNullOrWhiteSpace(weights)) throw new ArgumentException($"{path}: a {LoraCliFlags.WanPluginType} config names its \"weights\".");
            int steps = 0;
            if (root.TryGetProperty("sampling", out JsonElement sampling) && sampling.TryGetProperty("steps", out JsonElement s))
            {
                if (s.ValueKind != JsonValueKind.Number || !s.TryGetInt32(out steps) || steps < 1 || steps > 100)
                    throw new ArgumentException($"{path}: \"sampling.steps\" must be a whole number from 1 to 100.");
            }
            int? expert = null;
            if (root.TryGetProperty("expert", out JsonElement e))
                expert = e.GetString() switch
                {
                    "high" => 0,
                    "low" => 1,
                    _ => throw new ArgumentException($"{path}: \"expert\" is \"high\" or \"low\" (the A14B expert the plug-in adapts)."),
                };
            float? scale = null;
            if (root.TryGetProperty("scale", out JsonElement sc))
            {
                if (sc.ValueKind != JsonValueKind.Number || !sc.TryGetSingle(out float value) || !float.IsFinite(value))
                    throw new ArgumentException($"{path}: \"scale\" must be a finite number.");
                scale = value;
            }
            return new WanLoraConfig(Path.GetFileName(weights), steps, expert, scale);
        }

        /// <summary>The config <paramref name="spec"/> resolved to (its <see cref="LoraSpec.ConfigPath"/>), or null for bare weights.</summary>
        internal static WanLoraConfig Of(LoraSpec spec)
        {
            string config = spec.ConfigPath;
            if (config == null || !config.EndsWith(".json", StringComparison.OrdinalIgnoreCase) || !File.Exists(config)) return null;
            using (var doc = JsonDocument.Parse(File.ReadAllText(config), Options))
                if (!doc.RootElement.TryGetProperty("type", out JsonElement type) || type.GetString() != LoraCliFlags.WanPluginType)
                    return null;
            return Load(config);
        }
    }
}
