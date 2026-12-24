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
using System.Globalization;

namespace TensorSharp.Runtime.Speculative
{
    /// <summary>
    /// The operator's speculative-decoding request, resolved once and passed
    /// down: whether to speculate, with which algorithm, how wide a window and
    /// what confidence gate. Hosts (CLI, server) build one of these; nothing
    /// below reads the environment again.
    /// </summary>
    public sealed record SpeculationOptions
    {
        /// <summary>Speculative decoding requested. Default OFF - a per-token
        /// head is resident in every checkpoint that ships one, so engaging by
        /// its mere presence would silently change what a plain run does.
        /// CLI: <c>--spec</c>; env: <c>TS_SPEC</c>.</summary>
        public bool Enabled { get; init; }

        /// <summary>
        /// True when the operator supplied the enable variable and its resolved
        /// value is off. This is distinct from the default-off state: a separate
        /// block-drafter GGUF normally counts as an opt-in by its presence, but an
        /// explicit <c>--no-spec</c> / <c>TS_SPEC=0</c> must veto that convenience.
        /// </summary>
        public bool ExplicitlyDisabled { get; init; }

        /// <summary>Which algorithm to use; see <see cref="SpeculatorRegistry"/>.
        /// Default <see cref="SpeculatorRegistry.Auto"/> = "whatever drafter the
        /// checkpoint carries". CLI: <c>--spec-type</c>; env:
        /// <c>TS_SPEC_TYPE</c>.</summary>
        public string SpeculatorName { get; init; } = SpeculatorRegistry.Auto;

        /// <summary>Maximum tokens drafted per speculative step (llama.cpp
        /// n_max). CLI: <c>--spec-draft</c>; env: <c>TS_SPEC_DRAFT</c>.</summary>
        public int MaxDraftTokens { get; init; } = DefaultMaxDraftTokens;

        /// <summary>
        /// True when the operator actually asked for <see cref="MaxDraftTokens"/>,
        /// rather than inheriting the default. A model whose trunk makes a wide
        /// window expensive can narrow the DEFAULT
        /// (<see cref="ISpeculativeTarget.SpecPreferredDraftWindow"/>); it must not
        /// silently override a number the operator typed.
        /// </summary>
        public bool MaxDraftTokensExplicit { get; init; }

        /// <summary>
        /// Confidence gate, or null to let the algorithm pick its own
        /// (<see cref="ISpeculator.DefaultMinDraftProb"/>). The gates threshold
        /// DIFFERENT quantities per algorithm, so one shared default cannot
        /// serve them all - leave this unset unless the operator asked for a
        /// specific value. CLI: <c>--spec-pmin</c>; env: <c>TS_SPEC_PMIN</c>.
        /// </summary>
        public float? MinDraftProb { get; init; }

        /// <summary>
        /// Tests: the cost governor measures nothing and never parks the drafter (TS_SPEC_ADAPTIVE=0 without the process
        /// environment), so an engine test's drafts do not depend on how long its steps took on the machine. No host sets it.
        /// </summary>
        internal bool GovernorDisabledForTests { get; init; }

        /// <summary>Tests: no prompt-lookup proposals beside the drafter (a fixture whose stream repeats would be served
        /// by them alone).</summary>
        internal bool LookupDisabledForTests { get; init; }

        /// <summary>
        /// TS_SPEC_TRUNK_WINDOW=1: under the cost table, offer every sequence of a step of several the trunk's own verify
        /// window in place of its share of a routed-expert model's fixed row budget, the table's time bounding it. Off by
        /// default: the table prices a steady step at a short context, and where windows then widen and change from step
        /// to step the steps cost more than it says (ggml_cuda runs a verify 4 to 6 ms dearer after a step of another
        /// shape), which measured slower than the budget on Qwen4-35B-A3B at 4 and 8 requests (A40) and at 4 (M5 Pro).
        /// </summary>
        public bool OfferTrunkWindow { get; init; }

        /// <summary>Default draft window: 8. A confidence gate stops drafting at
        /// the first low-confidence token, so a longer window only extends
        /// confident streaks - measured 1.21x vs 1.08x (window 4) on
        /// Qwen3.6-35B-A3B ggml_cpu at unchanged 86% acceptance; neutral on 27B
        /// ggml_cuda.</summary>
        public const int DefaultMaxDraftTokens = 8;

        /// <summary>
        /// Largest accepted draft window. Bounded because the window is not
        /// free on either side of the boundary: the draft/verify buffers are
        /// <c>(N+1) x vocab</c> floats (on a 155k-token vocabulary, 40 MB at 64),
        /// and the glm-dsa native loader ignores anything above this when it
        /// sizes its graph cache from the same variable - so a larger window
        /// would decode through a cache too small for the graph shapes it
        /// produces, rebuilding one every step.
        /// </summary>
        public const int MaxAllowedDraftTokens = 64;

        /// <summary>Speculation off.</summary>
        public static SpeculationOptions Disabled => new();

        /// <summary>
        /// Whether this speculation drafts with a learned drafter of <paramref name="kind"/>: it is on, and its algorithm runs
        /// on such a drafter (<see cref="SpeculatorRegistry.Auto"/> on whatever the checkpoint carries,
        /// <see cref="SpeculatorRegistry.DraftHead"/> on a per-token head, <see cref="SpeculatorRegistry.Block"/> on a block
        /// drafter, a registered algorithm that needs learned weights on either); weight-free n-gram drafts with none.
        /// <para>
        /// The load-time question (docs/design/glm53flash-unified.md D25): a family whose checkpoint carries its own drafter (a
        /// NextN / MTP block) loads it, its weights and its rows in every slot, only when this holds, so a run that never drafts
        /// with it does not pay for it. The hosts hand the operator's speculation to the loader
        /// (<c>ModelCreateContext.Speculation</c>); a family reads it there.
        /// </para>
        /// </summary>
        public bool DraftsWith(DraftHeadKind kind)
        {
            if (!Enabled || kind == DraftHeadKind.None)
                return false;
            string name = string.IsNullOrWhiteSpace(SpeculatorName) ? SpeculatorRegistry.Auto : SpeculatorName.Trim();
            if (string.Equals(name, SpeculatorRegistry.Auto, StringComparison.OrdinalIgnoreCase))
                return true;
            if (string.Equals(name, SpeculatorRegistry.DraftHead, StringComparison.OrdinalIgnoreCase))
                return kind == DraftHeadKind.PerToken;
            if (string.Equals(name, SpeculatorRegistry.Block, StringComparison.OrdinalIgnoreCase))
                return kind == DraftHeadKind.Block;
            return SpeculatorRegistry.RequiresDraftHead(name);
        }

        /// <summary>
        /// Read the <c>TS_SPEC_*</c> environment (the glm-dsa native loader reads
        /// <c>TS_SPEC_DRAFT</c> from C++ as well, to size its graph cache).
        /// </summary>
        /// <exception cref="ArgumentException">A removed variable is set
        /// (<see cref="SpeculationEnvVars.RejectRemoved"/>).</exception>
        public static SpeculationOptions FromEnvironment()
        {
            SpeculationEnvVars.RejectRemoved();
            return FromVariables(Environment.GetEnvironmentVariable);
        }

        /// <summary>
        /// The options the <c>TS_SPEC_*</c> variables stand for, each read through <paramref name="read"/> (null: unset), by
        /// <see cref="FromEnvironment"/>'s rules; removed names are not checked. With
        /// <see cref="SpeculativeCliFlags.Parse"/>, what a command line resolves to without the process environment.
        /// </summary>
        public static SpeculationOptions FromVariables(Func<string, string?> read)
        {
            ArgumentNullException.ThrowIfNull(read);
            string? enabledRaw = ReadString(read, SpeculationEnvVars.Enabled);
            int maxDraftTokens = ReadDraftTokens(read, SpeculationEnvVars.Draft, out bool maxDraftTokensExplicit);
            return new SpeculationOptions
            {
                Enabled = ReadBool(enabledRaw, false),
                ExplicitlyDisabled = enabledRaw != null && !ReadBool(enabledRaw, false),
                SpeculatorName = ReadString(read, SpeculationEnvVars.Type) ?? SpeculatorRegistry.Auto,
                MaxDraftTokens = maxDraftTokens,
                // An invalid env value is ignored rather than becoming an
                // explicit request for the fallback window.
                MaxDraftTokensExplicit = maxDraftTokensExplicit,
                OfferTrunkWindow = Environment.GetEnvironmentVariable("TS_SPEC_TRUNK_WINDOW") == "1",
                MinDraftProb = ReadFloatOrNull(read, SpeculationEnvVars.PMin),
            };
        }

        private static string? ReadString(Func<string, string?> read, string name)
        {
            string? raw = read(name);
            return string.IsNullOrWhiteSpace(raw) ? null : raw.Trim();
        }

        private static bool ReadBool(string? raw, bool fallback)
        {
            if (raw == null)
                return fallback;
            return raw is "1" or "true" or "TRUE" or "True" or "yes" or "on";
        }

        private static int ReadDraftTokens(Func<string, string?> read, string name, out bool explicitlyConfigured)
        {
            string? raw = ReadString(read, name);
            if (raw != null
                && int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v)
                && v >= 1
                && v <= MaxAllowedDraftTokens)
            {
                explicitlyConfigured = true;
                return v;
            }

            explicitlyConfigured = false;
            return DefaultMaxDraftTokens;
        }

        private static float? ReadFloatOrNull(Func<string, string?> read, string name)
        {
            // Zero is a real value, not "unset": --spec-pmin 0 means "never gate a
            // draft on confidence", which the removed --spec-draft-conf-min spelling
            // could express and its survivor must keep expressing.
            string? raw = ReadString(read, name);
            return raw != null
                   && float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out float v)
                   && float.IsFinite(v)
                   && v >= 0f && v <= 1f
                ? v
                : null;
        }
    }

    /// <summary>
    /// The environment-variable contract. Named constants rather than string
    /// literals because these are read from THREE languages/layers - managed
    /// hosts, the model loaders, and the glm-dsa native C++ loader (which reads
    /// <see cref="Draft"/>) - and a typo in one of them shows up only as
    /// speculation silently not engaging.
    /// </summary>
    public static class SpeculationEnvVars
    {
        /// <summary>Preferred: <c>1</c>/<c>0</c>, set by <c>--spec</c> / <c>--no-spec</c>.</summary>
        public const string Enabled = "TS_SPEC";

        /// <summary>Algorithm name (see <see cref="SpeculatorRegistry"/>).</summary>
        public const string Type = "TS_SPEC_TYPE";

        /// <summary>Maximum tokens drafted per speculative step.</summary>
        public const string Draft = "TS_SPEC_DRAFT";

        /// <summary>Draft-confidence gate.</summary>
        public const string PMin = "TS_SPEC_PMIN";

        /// <summary>Separate draft-head GGUF for architectures that ship one.</summary>
        public const string DraftModel = "TS_SPEC_DRAFT_MODEL";

        /// <summary>
        /// Names that used to be read beside the ones above, mapped to their
        /// replacement. One name per setting: a removed one is an error rather
        /// than a silent no-op, since "speculation quietly off" is exactly how a
        /// stale deployment would otherwise fail.
        /// </summary>
        public static readonly (string Name, string Survivor)[] RemovedNames =
        {
            ("TS_MTP_SPEC", Enabled),
            ("TS_MTP_DRAFT", Draft),
            ("TS_MTP_PMIN", PMin),
            ("TS_MTP_DRAFT_MODEL", DraftModel),
            // The per-family drafter paths: --draft-model reaches every model factory.
            ("TS_DSV4_DSPARK", DraftModel),
            ("TS_QWEN35_DFLASH", DraftModel),
            ("TS_MUSE_GLIMMER_DFLASH", DraftModel),
            ("TS_NEMOTRON_DFLASH", DraftModel),
        };

        /// <summary>Throw when a removed variable is set, naming its replacement.</summary>
        /// <exception cref="ArgumentException">A removed variable is set.</exception>
        public static void RejectRemoved()
        {
            foreach ((string name, string survivor) in RemovedNames)
            {
                if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable(name)))
                    throw new ArgumentException($"{name} was removed; set {survivor} instead.");
            }
        }
    }
}
