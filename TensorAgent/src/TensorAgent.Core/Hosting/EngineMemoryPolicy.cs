using System;
using TensorAgent.Core.Catalog;
using TensorAgent.Core.Settings;
using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorAgent.Core.Hosting;

/// <summary>
/// Configures the logical context window separately from the initial KV allocation.
/// Standard decoder models can grow their cache on demand; native executors that
/// size buffers from the full window retain the device defaults.
/// </summary>
public static class EngineMemoryPolicy
{
    /// <summary>The engine reads this at model construction (ModelBase.ResolveConfiguredContextLength).</summary>
    public const string MaxContextVariable = "MAX_CONTEXT";

    /// <summary>Read by KvCacheDtypeConfig.ConfigureFromEnvironment().</summary>
    public const string KvCacheDtypeVariable = "KV_CACHE_DTYPE";

    /// <summary>
    /// What the engine keeps beyond the one cache a turn is using, and how much of the
    /// window it commits before a request says what it needs. Each is an engine knob
    /// (<c>ExecutionOptions</c>) with a desktop default written for a machine with
    /// memory to spare; these are the phone's values, and every one is a measured
    /// number, not a guess.
    ///
    /// <para>
    /// The jetsam reports the phone kept tell the whole story. Every kill was a
    /// system-wide page shortage with 7.5-10 GB of the 12 GB wired while TensorAgent's
    /// own footprint was 2.3-5.6 GB: the weights are wired by Metal outside the
    /// footprint (see <see cref="ProcessMemory"/>), so the app has roughly 12 GB minus
    /// the weights minus ~3 GB of kernel and system to live in -- about 3.5 GB for a
    /// 5 GB model -- and the K/V cache is paid TWICE in it, host copy and Metal mirror.
    /// The phone's settings had the reply length at 262,144 tokens, so every request
    /// reserved the entire 32k window for its holder; the engine then kept up to four
    /// finished conversations' holders and parked up to 64 more, every one sized to
    /// the whole window, and the primary cache the engine loads with (also the whole
    /// window) sat idle behind them once the per-request path took over.
    /// </para>
    ///
    /// <para>
    /// The values: a cache starts at 2,048 tokens and grows as the conversation does
    /// (four doublings to reach 32k, each a copy of what is resident -- measured under
    /// a second in total on the phone); a request pre-reserves at most 1,024 tokens of
    /// reply beyond its prompt and grows on demand past that; one finished
    /// conversation stays resident for the follow-up turn (the shared-prefix
    /// checkpoint, kept separately, is what makes a NEW chat fast); and nothing is
    /// parked. Measured on the Mac with the phone's settings and the research-then-
    /// pptx prompt that was killing the app, 27 tool rounds to a 29k-token context:
    /// the host held 3.7 GB before, and the reduction is reported by the bench
    /// (benchmarks/TensorAgentTtftBench --scenarios agentic).
    /// </para>
    /// </summary>
    public const string KvInitialTokensVariable = "TS_KV_INITIAL_TOKENS";
    public const string KvGenerationReserveMaxVariable = "TS_KV_GENERATION_RESERVE_MAX";
    public const string KvHolderPoolMaxVariable = "TS_KV_HOLDER_POOL_MAX";
    public const string RetainedFusedCacheMaxVariable = "TS_RETAINED_FUSED_CACHE_MAX";

    /// <summary>Who starts from what a chat computed. Everybody, unless the variable says otherwise: the app has one user, so a
    /// document read in one chat need not be read again in the next. (A server keeps its conversations apart by default, where
    /// how soon an answer starts would tell one user what another has sent.)</summary>
    public const string PrefixCacheIsolationVariable = PrefixCacheIsolationOption.EnvironmentVariable;

    public const int KvInitialTokens = 2048;
    public const int KvGenerationReserveMax = 1024;
    public const int KvHolderPoolMax = 0;
    public const int RetainedFusedCacheMax = 1;

    /// <summary>
    /// How many states of finished turns the engine keeps for later ones (<see cref="RetainedFusedCacheMaxVariable"/>) under the lean
    /// budget: a phone one; a desktop as many as a sixteenth of its memory holds of a <see cref="KeptStateTokens"/>-token
    /// conversation, at most <see cref="KeptStatesMax"/>. A chat leaves two or three, so with one, a chat gone back to was read
    /// again from its start and a document read in one chat was of no use to the next. A model that needs gigabytes a
    /// conversation (Qwen3.8 27B) still keeps one. Where macOS has no memory to spare the engine drops the oldest whatever this
    /// says (<c>PrefixCacheCoordinator.RelieveHostMemoryDeficit</c>).
    /// </summary>
    /// <param name="deviceMemoryGB">The machine's memory; 0: the least the entry is offered on.</param>
    public static int KeptStates(CatalogModel model, DeviceClass device, int deviceMemoryGB = 0)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (device != DeviceClass.Desktop || model.KvBytesPerToken <= 0) return RetainedFusedCacheMax;
        double budget = Math.Max(deviceMemoryGB, model.MinDeviceMemoryGB) * 1e9 / 16;
        return (int)Math.Clamp(budget / ((double)model.KvBytesPerToken * KeptStateTokens), RetainedFusedCacheMax, KeptStatesMax);
    }

    public const int KeptStatesMax = 8;
    /// <summary>The agent's shared prompt (7.2K tokens) and somewhat more of a conversation or a document.</summary>
    public const int KeptStateTokens = 16_384;

    /// <summary>
    /// The K/V cache precisions the Settings screen offers, widest first.
    ///
    /// <para>
    /// The spellings are the engine's own (<c>KvCacheDtypeConfig.TryParse</c>), so what
    /// is stored in the settings file is what the environment variable carries and what
    /// the catalog entries are written in — one vocabulary, not three that have to be
    /// translated between.
    /// </para>
    /// </summary>
    public static readonly string[] KvCacheDtypes = { "f16", "q8_0", "q4_0" };

    /// <summary>
    /// The cache precision this load should ask for.
    ///
    /// <para>
    /// The user's setting wins, because it is the one the user can see. The catalog
    /// entry is the fallback for a settings file written before the setting existed, or
    /// carrying a value this build does not know — an unrecognised string must not
    /// reach the engine, where an unparseable value is silently ignored and leaves
    /// whatever the PREVIOUS model set still in force.
    /// </para>
    /// <para>
    /// An entry that keeps its own format (<see cref="CatalogModel.KeepsKvCacheDtype"/>) is
    /// the exception, and the Settings screen says that some models ignore the choice.
    /// </para>
    /// <para>
    /// Asking is all this does. A family that cannot read a block-quantized cache
    /// refuses it during model construction and substitutes f16
    /// (<c>ModelBase.RefuseUnsupportedBlockQuantizedKvCache</c>), which is why a global
    /// q4_0 is safe to default to.
    /// </para>
    /// </summary>
    public static string ResolveKvCacheDtype(CatalogModel model, AppSettings? settings)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (model.KeepsKvCacheDtype)
            return model.KvCacheDtype;
        string? chosen = settings?.KvCacheDtype?.Trim();
        if (!string.IsNullOrEmpty(chosen))
        {
            foreach (string known in KvCacheDtypes)
            {
                if (string.Equals(known, chosen, StringComparison.OrdinalIgnoreCase))
                    return known;
            }
        }
        return model.KvCacheDtype;
    }

    /// <summary>Default logical window for a new load, not the initial KV allocation.</summary>
    public static int DefaultContextLength(CatalogModel model, DeviceClass device)
    {
        ArgumentNullException.ThrowIfNull(model);
        // GLM and DeepSeek native executors size long-lived storage from the
        // configured window. They cannot assume the full checkpoint window fits
        // merely because a standard decoder can grow its buffers lazily.
        if (UsesGrowableContext(model) && model.DeclaredContextLength is int declared)
            return declared;
        return DeviceContextBudget(model, device);
    }

    private static int DeviceContextBudget(CatalogModel model, DeviceClass device) =>
        device == DeviceClass.Desktop ? model.DesktopContextLength : model.ContextLength;

    private static bool UsesGrowableContext(CatalogModel model) =>
        model.ContextLength > 0 && model.Family is
            CatalogFamily.Qwen4 or CatalogFamily.Qwen35 or CatalogFamily.Qwen36 or CatalogFamily.Qwen38
            or CatalogFamily.Qwen38FlashNext or CatalogFamily.Gemma4 or CatalogFamily.DiffusionGemma
            or CatalogFamily.GptOss or CatalogFamily.Bonsai or CatalogFamily.MuseGlimmer
            or CatalogFamily.Nemotron or CatalogFamily.Mistral3 or CatalogFamily.Mistral5 or CatalogFamily.HunyuanDense
            or CatalogFamily.Lfm3 or CatalogFamily.SophonRealtime;

    /// <summary>Apply the context and the independent KV memory policy before model construction.</summary>
    /// <param name="deviceMemoryGB">See <see cref="KeptStates"/>.</param>
    public static int Apply(CatalogModel model, AppSettings? settings, DeviceClass device = DeviceClass.Phone, int deviceMemoryGB = 0)
    {
        ArgumentNullException.ThrowIfNull(model);

        int context = settings?.ContextLength is int chosen && chosen > 0
            ? Math.Min(chosen, model.DeclaredContextLength ?? chosen)
            : DefaultContextLength(model, device);

        if (context > 0)
            Environment.SetEnvironmentVariable(MaxContextVariable, context.ToString());
        else
            Environment.SetEnvironmentVariable(MaxContextVariable, null);

        string dtype = ResolveKvCacheDtype(model, settings);
        Environment.SetEnvironmentVariable(
            KvCacheDtypeVariable,
            string.IsNullOrWhiteSpace(dtype) ? null : dtype);

        // Managed-to-managed, and read when the model is constructed, which is after
        // this. The static config is what the model layer consults for the cache dtype;
        // without this call the variable above would be as inert as it was before.
        TensorSharp.Models.KvCacheDtypeConfig.ConfigureFromEnvironment();

        // What the engine may keep besides the cache in use, and how much it commits
        // ahead of a request. Read by the engine on every step and by the model at
        // construction, so setting them here -- before the load, on every load -- is
        // enough. Clear them on loads that use the ordinary desktop memory budget so
        // a previous model's lean policy cannot outlive it.
        // Standard decoders would otherwise interpret explicit MAX_CONTEXT as an
        // instruction to allocate the entire window at load, even on desktop.
        bool lean = device == DeviceClass.Phone || model.LeanCaches
            || (UsesGrowableContext(model) && context > DeviceContextBudget(model, device));
        Environment.SetEnvironmentVariable(KvInitialTokensVariable, lean ? KvInitialTokens.ToString() : null);
        Environment.SetEnvironmentVariable(KvGenerationReserveMaxVariable, lean ? KvGenerationReserveMax.ToString() : null);
        Environment.SetEnvironmentVariable(KvHolderPoolMaxVariable, lean ? KvHolderPoolMax.ToString() : null);
        int kept = KeptStates(model, device, deviceMemoryGB);
        Environment.SetEnvironmentVariable(RetainedFusedCacheMaxVariable, lean ? kept.ToString() : null);
        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(PrefixCacheIsolationVariable)))
            Environment.SetEnvironmentVariable(PrefixCacheIsolationVariable, PrefixCacheIsolationOption.Name(IsolationMode.Shared));

        Console.WriteLine(
            $"TensorAgent: engine budget for {model.Id} -- context {(context > 0 ? context.ToString() : "from GGUF")}, " +
            $"KV cache {(string.IsNullOrWhiteSpace(dtype) ? "auto" : dtype)}"
            + (string.Equals(dtype, model.KvCacheDtype, StringComparison.OrdinalIgnoreCase)
                ? string.Empty
                : $" (setting; this entry asks for {model.KvCacheDtype})")
            + (lean
                ? $"; caches start at {KvInitialTokens} tokens, pre-reserve at most {KvGenerationReserveMax} of reply, "
                  + $"at most {kept} state(s) of finished turns kept, {KvHolderPoolMax} parked"
                : "; desktop budget: the engine's defaults size the caches and what is kept for reuse"));

        return context;
    }
}
