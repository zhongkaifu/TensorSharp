// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Globalization;
using TensorAgent.Core.Catalog;
using TensorAgent.Core.Settings;
using TensorSharp.Runtime.Speculative;

namespace TensorAgent.Core.Hosting;

/// <summary>
/// Speculative decoding for the model the app is about to use.
///
/// <para>
/// A draft head guesses a few tokens ahead and the trunk verifies them in ONE
/// batched forward; an n-gram drafter does the same with no weights at all, from
/// the tokens the conversation already holds. The target verifies the draft and
/// rolls back on a wrong guess. Batched verification can change arithmetic and
/// token choices. The engine's cost governor parks drafting while it measures as
/// a loss. Measured on the Mac (ggml_metal, greedy, plain → speculative): Gemma 4
/// E4B with its draft head 46 → 92 tok/s; Qwen 3.5-9B with n-gram 31 → 86 tok/s
/// on an answer that quotes a file, and break-even on prose (Gemma 4 E2B 81.5 →
/// 80.9). Agent turns quote files, tool results and their own earlier answers,
/// which is where a lookup drafter pays.
/// </para>
/// <para>
/// The catalog lists the draft head as an optional companion file, and it used
/// to be downloaded by nothing and attached by nothing. Now it is fetched with
/// the other optional files and handed to the engine the same way the CLI's
/// <c>--draft-model</c> is, through the environment the loader reads. The
/// algorithm is chosen AFTER the load: <c>auto</c> only when a draft head really
/// attached (<c>auto</c> with no head declines outright), n-gram otherwise.
/// </para>
/// <para>
/// Everything here goes through the environment because that is the seam
/// <c>SchedulerConfig.FromEnvironment</c> and <c>SpeculativeDraftHeadLoader</c>
/// already read, and they read it when the engine is constructed - after this.
/// A developer's own <c>TS_SPEC</c> / <c>TS_SPEC_TYPE</c> in the launch
/// environment wins over the setting, exactly like the prefill chunk does.
/// </para>
/// </summary>
public static class SpeculationPolicy
{
    public const string EnabledVariable = SpeculationEnvVars.Enabled;
    public const string TypeVariable = SpeculationEnvVars.Type;
    public const string DraftModelVariable = SpeculationEnvVars.DraftModel;
    public const string DraftTokensVariable = SpeculationEnvVars.Draft;
    public const string MinDraftProbVariable = SpeculationEnvVars.PMin;

    // What the process was launched with, recorded before the app writes anything.
    // An explicit static constructor: a field initializer alone runs at the first
    // static-field ACCESS, which inside PrepareLoad comes after the policy's own
    // write of TS_SPEC, so it recorded that write as the launch environment.
    private static string? LaunchEnabled;
    private static string? LaunchType;
    private static string? LaunchDraftTokens;
    private static string? LaunchMinDraftProb;

    static SpeculationPolicy()
    {
        LaunchEnabled = Environment.GetEnvironmentVariable(EnabledVariable);
        LaunchType = Environment.GetEnvironmentVariable(TypeVariable);
        LaunchDraftTokens = Environment.GetEnvironmentVariable(DraftTokensVariable);
        LaunchMinDraftProb = Environment.GetEnvironmentVariable(MinDraftProbVariable);
    }

    /// <summary>Pin what counts as the launch environment - for a test process, whose
    /// first touch of this type may come after another test set the variables.</summary>
    internal static void UseLaunchEnvironment(string? enabled, string? type,
        string? draftTokens = null, string? minDraftProb = null)
    {
        LaunchEnabled = enabled;
        LaunchType = type;
        LaunchDraftTokens = draftTokens;
        LaunchMinDraftProb = minDraftProb;
    }

    /// <summary>
    /// Before the load: name the draft head the loader should attach (or clear a
    /// stale one from the previous model) and switch speculation on or off per the
    /// setting. Returns a one-line account for the log.
    /// </summary>
    public static string PrepareLoad(AppSettings? settings, string? draftHeadPath)
        => PrepareLoad(settings, draftHeadPath, LaunchEnabled);

    internal static string PrepareLoad(AppSettings? settings, string? draftHeadPath, string? launchEnabled)
    {
        bool enabled = settings?.SpeculativeDecoding ?? true;
        Environment.SetEnvironmentVariable(DraftModelVariable,
            string.IsNullOrWhiteSpace(draftHeadPath) ? null : draftHeadPath);
        string source;
        if (string.IsNullOrWhiteSpace(launchEnabled))
        {
            Environment.SetEnvironmentVariable(EnabledVariable, enabled ? "1" : "0");
            // Provisionally the weight-free algorithm, because it is the one that
            // needs no draft head; ChooseAlgorithm upgrades it once a head has really
            // attached. It does not serve every model: n-gram still needs a target
            // that can verify a draft window in one pass (not Mistral 3).
            // On those
            // the engine's capability report and execution plan log the reason and
            // every reply decodes plainly -- a no-op, not an error.
            if (string.IsNullOrWhiteSpace(LaunchType))
                Environment.SetEnvironmentVariable(TypeVariable, SpeculatorRegistry.NGram);
            source = enabled ? "on (setting)" : "off (setting)";
        }
        else
        {
            source = $"{EnabledVariable}={launchEnabled} from the launch environment";
        }
        return $"speculative decoding {source}; draft head {(draftHeadPath is { Length: > 0 } ? Path.GetFileName(draftHeadPath) : "none")}";
    }

    /// <summary>
    /// Whether the load speculates with a draft head: only one the catalog ships, and
    /// only when it really attached.
    ///
    /// <para>
    /// A downloaded catalog head is an explicit optional companion. Some have measured
    /// speedups (Gemma 4 E4B 46 → 92 tok/s); experimental additions do not imply a
    /// performance win on every backend. The engine also attaches heads it finds inside
    /// the weights file: Qwen3.8 27B's GGUF carries a NextN/MTP layer,
    /// and with it the app decoded SLOWER in every turn shape. MEASURED in the Mac app
    /// (ggml_metal, M5 Pro, plain → speculative, ~7k-token prompts): with that head
    /// prose 0.83x, quoting the prompt 0.93x, quoting its own answer 0.89x; with n-gram
    /// 0.93x, 1.76x and 1.90x. A 4-token verify of the dense trunk costs about twice a
    /// plain token there, more than 64% acceptance buys back.
    /// </para>
    /// </summary>
    /// <param name="catalogDraftHeadPath">The entry's downloaded draft head, or null.</param>
    /// <param name="headAttached">Whether the loaded model reports a usable draft head.</param>
    public static bool SpeculatesWithDraftHead(string? catalogDraftHeadPath, bool headAttached)
        => !string.IsNullOrWhiteSpace(catalogDraftHeadPath) && headAttached;

    /// <summary>
    /// After the load, before the engine is built: <c>auto</c> when a draft head is
    /// attached, n-gram otherwise. Returns the algorithm name that will apply.
    /// </summary>
    public static string ChooseAlgorithm(bool draftHeadAttached)
        => ChooseAlgorithm(draftHeadAttached, LaunchType);

    internal static string ChooseAlgorithm(bool draftHeadAttached, string? launchType)
    {
        if (!string.IsNullOrWhiteSpace(launchType))
            return launchType.Trim();
        string algorithm = draftHeadAttached ? SpeculatorRegistry.Auto : SpeculatorRegistry.NGram;
        Environment.SetEnvironmentVariable(TypeVariable, algorithm);
        return algorithm;
    }

    /// <summary>
    /// After <see cref="ChooseAlgorithm(bool)"/>, before the engine reads the environment: the
    /// entry's measured draft window and confidence gate while its own draft file speculates on the
    /// backend they were measured on, and the engine's defaults otherwise. Otherwise means CLEARED, so one model's tuning never
    /// carries over to the next model or to n-gram. A value from the launch environment
    /// wins, as <c>TS_SPEC</c> does. Returns a short account for the log.
    /// </summary>
    /// <param name="tuning">The entry's <see cref="CatalogModel.DraftTuning"/>.</param>
    /// <param name="backend">The backend that runs the model, by its canonical name.</param>
    /// <param name="catalogDraftSpeculates">The catalog's draft file attached and the algorithm
    /// is <c>auto</c>, the configuration the tuning was measured in.</param>
    public static string ApplyDraftTuning(CatalogDraftTuning? tuning, string? backend, bool catalogDraftSpeculates)
        => ApplyDraftTuning(tuning, backend, catalogDraftSpeculates, LaunchDraftTokens, LaunchMinDraftProb);

    internal static string ApplyDraftTuning(CatalogDraftTuning? tuning, string? backend, bool catalogDraftSpeculates,
        string? launchDraftTokens, string? launchMinDraftProb)
    {
        CatalogDraftTuning? applied = catalogDraftSpeculates && string.Equals(tuning?.Backend, backend, StringComparison.OrdinalIgnoreCase)
            ? tuning : null;
        if (string.IsNullOrWhiteSpace(launchDraftTokens))
            Environment.SetEnvironmentVariable(DraftTokensVariable,
                applied?.MaxDraftTokens.ToString(CultureInfo.InvariantCulture));
        if (string.IsNullOrWhiteSpace(launchMinDraftProb))
            Environment.SetEnvironmentVariable(MinDraftProbVariable,
                applied?.MinDraftProb.ToString(CultureInfo.InvariantCulture));
        string draft = Environment.GetEnvironmentVariable(DraftTokensVariable) ?? "default";
        string pmin = Environment.GetEnvironmentVariable(MinDraftProbVariable) ?? "default";
        return $"draft window {draft}, confidence gate {pmin}";
    }
}
