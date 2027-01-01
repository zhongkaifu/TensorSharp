// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using Microsoft.AspNetCore.Http.Features;
using TensorSharp.GGML;
using TensorSharp.Runtime.Logging;
using TensorSharp.AgentHost.CodeExec;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Endpoints;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Logging;
using TensorSharp.Server.ProtocolAdapters;
using TensorSharp.Server.Responses;
using TensorSharp.Runtime.Redis;
using TensorSharp.Server.Host.Hosting;
using TensorSharp.Models;
using TensorSharp.Models.Embeddings;
using TensorSharp.Knowledge;
using TensorSharp.Server.Knowledge;
using TensorSharp.Telemetry;
using OpenTelemetry.Metrics;
using OpenTelemetry.Trace;

// First: the methods this build's first start with these arguments compiled are compiled again on a background thread from
// here on, ahead of the code below that uses them; without a record yet, this start makes it (StartupJitProfile).
StartupJitProfile.Start("server", args);
// The start-up timeline's first phase: everything before this line (the runtime's start, this assembly's load).
StartupTimeline.Lap("runtime start");
Console.OutputEncoding = System.Text.Encoding.UTF8;

// Merge in options from a --config <file.json> before anything reads argv.
// File-derived tokens are spliced in ahead of the real command line, and a
// single-valued option the command line (or a later file) sets is dropped from
// the earlier file before it is resolved or downloaded, so the command line wins
// whatever an option reader does with repeats (every option pass below is
// last-one-wins as well). The --config flag itself is stripped here. The LoRA
// preflight sees the expansion first, so a plug-in the model refuses, or a
// --video-steps a plug-in's recipe contradicts, stops startup before any of the
// configuration's files is downloaded.
try
{
    args = ConfigFileArgs.Expand(args, preview => LoraHostPreflight.CheckPreview(preview, LoraHost.Server));
}
// IOException covers a referenced file that is missing (FileNotFoundException) and one
// that could not be downloaded from any of its URLs.
catch (Exception ex) when (ex is ArgumentException or IOException or NotSupportedException)
{
    Console.Error.WriteLine("Configuration error: " + ex.Message);
    Environment.ExitCode = HostExitCodes.ConfigurationError;
    return;
}

StartupTimeline.Lap("host: configuration files read");
bool showSarah = Array.Exists(args, a => a == "--xzf");
ConsoleBanner.Print(showSarah);

// Informational invocations print and exit before the web host is built. A
// bare `TensorSharp.Server.Host` shows the usage page instead of silently starting
// a model-less server. Passing another option can still start a status-only
// process, but inference requires --model at startup.
if (args.Length == 0 || ServerUsage.IsHelpRequested(args))
{
    ServerUsage.PrintUsage(Console.Out);
    return;
}

if (ServerUsage.IsListGpusRequested(args))
{
    ServerUsage.PrintVulkanGpus(Console.Out);
    return;
}

string baseDirectory = AppContext.BaseDirectory;

// Parsed BEFORE the server's own options and removed from the argument list, because
// ServerOptionsBuilder.ParseArgs rejects any flag it does not recognise — a deliberate
// guard against typos that would otherwise be ignored. Feature-owned flags therefore have
// to be consumed first rather than handed to it.
//
// Running code the MODEL wrote is its own decision, separate from skills: a skill's
// script is a file an operator put on disk and can read first, this is not.
// The retired spellings are checked against the ORIGINAL line, because Parse consumes
// what it recognises and a retired flag is by definition not recognised.
string[] originalArgs = (string[])args.Clone();
CodeExecOptions codeExecOptions;
List<string> remainingArgs;
try
{
    codeExecOptions = CodeExecOptions.Parse(args, out List<string> parsedRemaining);
    remainingArgs = parsedRemaining;
}
catch (ArgumentException ex)
{
    Console.Error.WriteLine("Configuration error: " + ex.Message);
    Environment.ExitCode = HostExitCodes.ConfigurationError;
    return;
}
codeExecOptions.ApplyEnvironment();

// Consume them, exactly as the config-file expansion above rewrites `args`. A dozen
// helpers downstream each re-parse the array, and every one of them would reject an
// unrecognised flag; filtering once here is what keeps that guard useful for real typos.
args = remainingArgs.ToArray();

// --otel-endpoint is the one telemetry flag (so a --config file can name the collector); it
// only sets OTEL_EXPORTER_OTLP_ENDPOINT and is consumed here for the same reason as the
// code-execution flags above: ServerOptionsBuilder rejects any flag it does not recognise.
try
{
    args = TelemetryCliFlags.Consume(args, out string? otelEndpoint);
    TelemetryCliFlags.ApplyToEnvironment(otelEndpoint);
}
catch (ArgumentException ex)
{
    Console.Error.WriteLine("Configuration error: " + ex.Message);
    Environment.ExitCode = HostExitCodes.ConfigurationError;
    return;
}

ServerHostingOptions hostingOptions;
try
{
    // Removed flag spellings (e.g. --mtp-spec) would otherwise die in the
    // unknown-option trap with no pointer; reject them first so the error names
    // the surviving spelling. Then let Build validate everything else.
    TensorSharp.Runtime.Speculative.SpeculativeCliFlags.RejectRemoved(args);
    // Options whose feature was removed outright (--qwen-image-lora, --offload-cpu:
    // the retired Qwen-Image-Edit-2511 pipeline) have no survivor; the error says
    // why they went and what to do instead. Checked against the ORIGINAL line, like
    // the code-execution family below.
    TensorSharp.Runtime.RemovedCliFlags.RejectRemoved(originalArgs);
    // Removed environment variables likewise: nothing reads them any more. The
    // speculation family keeps its own list, whose entries name their survivor.
    TensorSharp.Runtime.RemovedCliFlags.RejectRemovedEnvironment();
    TensorSharp.Runtime.Speculative.SpeculationEnvVars.RejectRemoved();
    // Same reason, for the code-execution family: --code-exec-languages could not be
    // enforced once the tool surface became a shell (a shell reaches every interpreter
    // on PATH), so it is refused by name with the reason rather than being silently
    // ignored. --code-exec-packages is NOT retired: the host performs installs itself,
    // so it still restricts them, and CodeExecOptions.Parse consumed it above.
    if (CodeExecOptions.RejectRemoved(originalArgs) is { } removedCodeExecFlag)
        throw new ArgumentException(removedCodeExecFlag);
    hostingOptions = ServerOptionsBuilder.Build(args, baseDirectory);
}
catch (ArgumentException ex)
{
    // A configuration mistake is the operator's to fix; a stack trace buries
    // the one line they need.
    Console.Error.WriteLine("Configuration error: " + ex.Message);
    Environment.ExitCode = HostExitCodes.ConfigurationError;
    return;
}
StartupTimeline.Lap("host: options parsed");
codeExecOptions.ArtifactUriPrefix = CodeArtifactEndpoints.RoutePrefix;
codeExecOptions.ScratchDirectory ??= Path.Combine(baseDirectory, "code-scratch");
// --code-exec-unconfined used to be refused here outright, "available on
// TensorSharp.Cli only". That was not a policy so much as a platform outage.
//
// The reasoning was sound for a server reachable from elsewhere, but it was applied
// unconditionally, and on Windows there IS no confining sandbox to fall back to: the
// job object bounds a process tree and cannot restrict a single file or socket, so
// ShellRunner.CanRun was false forever and --code-exec was a flag that did nothing at
// all. An operator running the server on their own desktop had no way to say yes,
// while --skills-allow-exec — which lets the model run any script in any installed
// skill with this process's privileges, the same class of decision — was accepted on
// the same command line with a warning. One of the two had to move, and refusing the
// weaker one while permitting the stronger was the wrong way round.
//
// So it is accepted and said plainly. Other agents' Windows mechanisms and setup
// requirements differ; this decision describes TensorSharp's CURRENT job-object
// backend only. What is not relaxed is the reporting: the startup warning states the
// gap and ShellRunner repeats it in every tool result.
if (codeExecOptions.Enabled && codeExecOptions.Unconfined)
{
    Console.Error.WriteLine(
        $"{CodeExecOptions.UnconfinedFlag} is set: commands this model writes may fall back to this "
        + "process's privileges — full filesystem access and network — when confinement is unavailable "
        + "(every run on Windows). That is a decision about "
        + "the machine this server runs on, so do not leave it on for a server others can reach.");
}
if (codeExecOptions.Enabled && codeExecOptions.AllowNetwork)
{
    Console.Error.WriteLine(
        $"{CodeExecOptions.AllowNetworkFlag} is set: commands this model writes have unrestricted "
        + "IP network access (subject to the host OS and firewall), including LAN/loopback services and "
        + "listening sockets. Remote content can contain prompt injections, and generated code can send "
        + "workspace or other host-readable data away. Package/install-domain allow-lists constrain only "
        + "the host installer, not direct downloads by a command. On macOS, a deliberately detached child "
        + "may outlive its request; tool results report that gap. Enable this only for users and tasks you trust.");
}

// --list-skills answers "what does this deployment have?" without starting the
// host or loading a model, and prints the LOAD ERRORS too — a skill whose
// SKILL.md will not parse is otherwise simply absent from every listing, which
// is the hardest kind of problem for its author to diagnose.
if (SkillHostOptions.Parse(args).ListOnly)
{
    var listing = new SkillRegistry(new SkillRegistryOptions
    {
        Roots = hostingOptions.SkillDirectories,
        InstallDirectory = hostingOptions.SkillsEnabled
            ? Path.Combine(baseDirectory, SkillHostOptions.DefaultDirectoryName)
            : null,
    });
    ServerUsage.PrintSkills(Console.Out, listing, hostingOptions.SkillsEnabled);
    return;
}

LogLevel resolvedLogLevel = LoggingSetup.ResolveMinimumLevel();
string? configuredBackendInput = ServerOptionsBuilder.ReadConfiguredBackendInput(args);
bool redisFlagsApplied, continuousBatchingFlagApplied, specFlagsApplied, qwenImageFlagsApplied,
    kvCacheDtypeFlagApplied, maxContextFlagApplied, moeCpuOffloadFlagsApplied, gpuDeviceFlagApplied, tensorParallelFlagsApplied,
    promptAttentionFlagApplied, diffusionProductsFlagApplied;
TensorSharp.Runtime.Scheduling.PrefixCache.IsolationMode prefixCacheIsolation;
TensorSharp.Distributed.ModelParallelismOptions parallelism;
TensorSharp.Models.DiffusionLoadOptions diffusionOptions;
TensorSharp.Runtime.Speculative.SpeculationOptions speculationOptions;
try
{
    ServerOptionsBuilder.ApplyPrefixCacheCliFlag(args);
    // Settle who starts from what a conversation computed (--prefix-cache-isolation, else TS_PREFIX_CACHE_ISOLATION, else
    // everyone) in the variable, which the engine and the chat sessions read. An unknown value stops the server here.
    prefixCacheIsolation = ServerOptionsBuilder.ApplyPrefixCacheIsolation(args);
    // Translate --redis-url into TS_RESPONSES_STORE_REDIS_URL, which backs the Responses
    // API store with Redis.
    redisFlagsApplied = ServerOptionsBuilder.ApplyRedisCliFlags(args);
    // Translate --continuous-batching / --no-continuous-batching into
    // TS_SCHED_DISABLE_BATCHED, which gates BatchExecutor's batched path. Must run
    // before InferenceEngine constructs its BatchExecutor.
    continuousBatchingFlagApplied = ServerOptionsBuilder.ApplyContinuousBatchingCliFlag(args);
    // Translate --spec / --spec-draft / --spec-pmin / --draft-model into the env vars
    // read by SchedulerConfig.FromEnvironment when the engine is constructed.
    specFlagsApplied = ServerOptionsBuilder.ApplySpeculativeCliFlags(args);
    // ... and, resolved once from them (with the environment beneath), handed to every model load: a checkpoint's own drafter
    // (a NextN / MTP block) loads only when this speculation drafts with it (D25), so a server that never drafts with it does
    // not pay for its weights and its rows in every slot. The engine reads the same variables when it is built.
    speculationOptions = TensorSharp.Runtime.Speculative.SpeculationOptions.FromEnvironment();
    // Resolve the diffusion load options once (D04: model-instance scope, like the placement below): the Qwen-Image-2.1
    // companions (--qwen-image-vae / --qwen-image-vl / --qwen-image-mmproj), --qwen-image-variant, the video companions,
    // the image default size (--width / --height) and --lora / --lora-scale / --lora-config, after the LoRA preflight has
    // checked them against the startup model and --video-steps; each flag, else its variable, else the default. The model
    // service hands them to every load; nothing is published into the environment for a model to read back. The
    // preflight's warnings about inherited plug-ins are dropped: the model lifecycle says them when it loads.
    diffusionOptions = ServerOptionsBuilder.ResolveDiffusionLoadOptions(args,
        hostingOptions.DefaultVideoSteps, hostingOptions.StartupModelPath, envWarnings: null, out var diffusionFlags);
    qwenImageFlagsApplied = diffusionFlags.Count > 0;
    // Translate --kv-cache-dtype into the process-wide KvCacheDtypeConfig (or honor
    // the KV_CACHE_DTYPE env var) so block-quantized / half-precision KV caches are
    // selectable on the server, mirroring the CLI. The fused native decode path used
    // by the scheduler is the one that supports block-quantized (q8_0 / q4_0) caches.
    // Must run before the startup model is loaded so InitKVCache sees the choice.
    TensorSharp.Models.KvCacheDtypeConfig.ConfigureFromEnvironment();
    kvCacheDtypeFlagApplied = ServerOptionsBuilder.ApplyKvCacheDtypeCliFlag(args);
    // --nvfp4-prompt-activations: captured by every model made from here on.
    ServerOptionsBuilder.ApplyNvfp4PromptActivationsCliFlag(args);
    // --prompt-products: likewise.
    ServerOptionsBuilder.ApplyPromptProductsCliFlag(args);
    // Translate --max-context into MAX_CONTEXT, the context window every model loader reads (the flag wins over an
    // inherited value). Must run before the startup model is loaded.
    maxContextFlagApplied = ServerOptionsBuilder.ApplyMaxContextCliFlag(args);
    // Translate --n-cpu-moe / --cpu-moe into MoeCpuOffloadConfig (or honor the
    // TS_N_CPU_MOE / TS_CPU_MOE env vars). Must run before the startup model is
    // loaded: weight residency is decided while preparing the quantized weights.
    TensorSharp.Models.MoeCpuOffloadConfig.ConfigureFromEnvironment();
    moeCpuOffloadFlagsApplied = ServerOptionsBuilder.ApplyMoeCpuOffloadCliFlags(args);
    // Translate --gpu-device into TS_GGML_VULKAN_DEVICE so multi-GPU hosts can pick
    // which Vulkan device the ggml_vulkan backend initializes on. Must run before
    // the startup model is loaded (the device is fixed at first backend init).
    gpuDeviceFlagApplied = ServerOptionsBuilder.ApplyGpuDeviceCliFlag(args);
    // Translate --prompt-attention into TS_PROMPT_ATTENTION, which the CUDA executor reads when the model loads
    // (and refuse an unknown inherited value now, before a model loads).
    promptAttentionFlagApplied = ServerOptionsBuilder.ApplyPromptAttentionCliFlag(args);
    // Translate --diffusion-products into TS_DIFFUSION_PRODUCTS, which the native CUDA products read (still published: the
    // native library reads the variable), and claim it for the process (D04: process scope).
    diffusionProductsFlagApplied = ServerOptionsBuilder.ApplyDiffusionProductsCliFlag(args);
    // Resolve --tp / --layer-split and the distributed options once (flags, then the environment, then the
    // defaults: D04). The model service hands the placement to every load and the distributed group factory
    // reads the same options; nothing is published into the environment for them to read back.
    parallelism = ServerOptionsBuilder.ResolveModelParallelism(args);
    tensorParallelFlagsApplied = parallelism.HasCliOverrides;
}
catch (Exception ex) when (ex is ArgumentException or IOException)
{
    // A malformed value (--kv-cache-dtype, --spec-draft, --n-cpu-moe ...), a missing
    // --draft-model, companion or LoRA file, an undownloadable plug-in: the operator's
    // to fix, reported like Build's errors. These appliers used to run outside any
    // handler, so each of them aborted the process with a stack trace instead.
    Console.Error.WriteLine("Configuration error: " + ex.Message);
    Environment.ExitCode = HostExitCodes.ConfigurationError;
    return;
}

// OpenTelemetry is off unless an OTLP endpoint, APPLICATIONINSIGHTS_CONNECTION_STRING or
// TENSORSHARP_OTEL=1 asks for it (TelemetryOptions has every rule). The resource reports the
// placement resolved above.
TelemetryOptions telemetryOptions;
try
{
    telemetryOptions = TelemetryOptions.FromEnvironment(TelemetryHost.Server);
    telemetryOptions.TensorParallelNodeId = parallelism.Placement.DistributedNodeId;
    if (parallelism.HasCliOverrides || parallelism.Placement.TpDegree > 1)
        telemetryOptions.TensorParallelDegree = parallelism.Placement.TpDegree;
}
catch (ArgumentException ex)
{
    Console.Error.WriteLine("Configuration error: " + ex.Message);
    Environment.ExitCode = HostExitCodes.ConfigurationError;
    return;
}

StartupTimeline.Lap("host: options applied");
var builder = WebApplication.CreateBuilder(args);
LoggingSetup.Configure(builder.Logging, hostingOptions, resolvedLogLevel);
builder.Services.AddTensorSharpTelemetry(builder.Logging, telemetryOptions,
    tracing => tracing.AddAspNetCoreInstrumentation(o => { o.Filter = ServerTelemetry.ShouldTrace; o.EnrichWithHttpRequest = ServerTelemetry.Enrich; }),
    metrics => metrics.AddAspNetCoreInstrumentation());

// Every route keeps the 500 MB request-body limit: the JSON endpoints buffer the whole
// body, so raising it for them only raises what one request can pin in memory. The
// multipart /api/upload route, which streams the file to disk, raises its own limit to
// the --upload-max-mb cap per request (WebUiAdapter.RaiseUploadRequestBodyLimit), so a
// larger per-file cap is no longer accepted, logged and then refused by Kestrel before
// the upload policy saw the file.
long uploadRequestBodyBytes = ServerOptionsBuilder.ResolveUploadRequestBodyBytes(hostingOptions.UploadMaxFileBytes);

builder.WebHost.ConfigureKestrel(options =>
{
    options.Limits.MaxRequestBodySize = ServerOptionsBuilder.DefaultMaxRequestBodyBytes;
});

builder.Services.Configure<FormOptions>(options =>
{
    options.MultipartBodyLengthLimit = uploadRequestBodyBytes;
});

builder.Services.AddSingleton(hostingOptions);
// Constructed eagerly: the constructor scans the upload directory once so the
// quota tally starts from what is already on disk.
var uploadPolicy = new UploadStoragePolicy(
    hostingOptions.UploadDirectory,
    hostingOptions.UploadMaxFileBytes,
    hostingOptions.UploadQuotaBytes,
    hostingOptions.UploadTtl);
builder.Services.AddSingleton(uploadPolicy);
if (hostingOptions.UploadTtl.HasValue)
    builder.Services.AddHostedService<UploadCleanupService>();
// Agent Skills, constructed eagerly for the same reason as the upload policy: the
// constructor walks the configured roots once, so the on-disk state seeds the
// in-memory index and the first chat request never pays for the scan.
//
// Uploads land in ONE dedicated directory next to the binary, never in a root the
// operator named with --skills-dir. That separation is what makes DELETE safe: a
// skill discovered under an operator root is refused by SkillRegistry.Remove, so
// pointing --skills-dir at a checkout of somebody's skills repository cannot turn
// the management API - or the delete button in the Web UI - into a way to erase it.
// The registry scans the install directory first, so an uploaded fix shadows a stale
// copy of the same name in a read-only root rather than being shadowed by it.
var skillRegistry = new SkillRegistry(
    new SkillRegistryOptions
    {
        Roots = hostingOptions.SkillDirectories,
        InstallDirectory = hostingOptions.SkillsEnabled
            ? Path.Combine(baseDirectory, SkillHostOptions.DefaultDirectoryName)
            : null,
    });
builder.Services.AddSingleton(skillRegistry);
builder.Services.AddSingleton<SkillsAdapter>();

// Where a command's output files are kept so a user can download them.
//
// Deliberately NOT the scratch directory the run itself used: that one is deleted the
// moment the call returns, which is right for an interpreter and its installed packages
// and wrong for the PDF the user asked the model to produce. Registered as null when the
// feature is off, so the download route can answer "not enabled" rather than 404 and
// leave the caller guessing.
CodeArtifactStore? codeArtifactStore = codeExecOptions.Enabled
    ? new CodeArtifactStore(
        codeExecOptions.ArtifactDirectory
            ?? Path.Combine(baseDirectory, "code-artifacts"),
        new CodeArtifactLimits())
    : null;
builder.Services.AddSingleton(_ => codeArtifactStore!);

// One persistent execution workspace per chat session: the files, installed packages
// and working directory that the shell tool and skill scripts share for the length of a
// conversation — generate.pptx in one step, validate it in the next. Registered null
// when code execution is off. A restart orphans every session, so old workspaces are
// swept at startup rather than leaked.
SessionWorkspaceManager? workspaceManager = codeExecOptions.Enabled
    ? new SessionWorkspaceManager(codeExecOptions.ScratchDirectory!)
    : null;
workspaceManager?.SweepOrphans();
builder.Services.AddSingleton(_ => workspaceManager!);

// The thing that answers a shell call. Registered as null when the feature is off, so
// every adapter can take it unconditionally and SkillRequestPlan simply does not offer
// the tool — rather than each adapter having to know whether the feature exists.
// Built lazily so the runner gets a real logger: its codeexec.ran line (shell, exit
// code, sandbox, elapsed) is the one place a failed run is diagnosable after the fact.
builder.Services.AddSingleton<ICodeRunner>(sp => codeExecOptions.Enabled
    ? new CodeRunnerAdapter(
        new ShellRunner(
            codeExecOptions,
            sp.GetRequiredService<ILoggerFactory>().CreateLogger("TensorSharp.Server.Host.CodeExec"),
            codeArtifactStore),
        codeExecOptions)
    : null!);
// The model service comes from TensorSharp.Chat, which does not reference
// TensorSharp.Distributed (it must stay linkable by hosts with no CUDA and no
// peers), so multi-node tensor parallelism is handed in here: the factory reads
// the TENSORSHARP_TP_* variables --tp / --tp-node-id / --tp-peers set above and
// returns null for the ordinary single-node case.
builder.Services.AddSingleton(sp => new ModelService(sp.GetRequiredService<ILogger<ModelService>>())
{
    Placement = parallelism.Placement,
    // The diffusion load options resolved above, handed to every load (the model's snapshot).
    Diffusion = diffusionOptions,
    // The speculation resolved above: a checkpoint's own draft head loads only when it is drafted with.
    Speculation = speculationOptions,
    TensorParallelGroupFactory = backend => DistributedTensorParallel.CreateGroup(backend, parallelism),
    // The voices the user made from recordings (POST /v1/audio/voices, the Web UI).
    VoiceLibrary = VoiceLibrary.Load(VoiceLibrary.DefaultPath, sp.GetRequiredService<ILogger<VoiceLibrary>>()),
    // Inline Jev image input lands in the same governed upload directory as chat
    // attachments, so --upload-max-mb, --upload-quota-mb and --upload-ttl-hours cover it.
    MediaStorage = uploadPolicy,
    // --chat-template-file replaces the --model file's GGUF template at every load of it.
    ChatTemplateOverride = hostingOptions.ChatTemplate is { } chatTemplate && hostingOptions.StartupModelPath is { } startupModel
        ? (chatTemplate, startupModel)
        : null,
    // --context-compaction: summarize (default) or drop what no longer fits the window.
    ContextCompaction = hostingOptions.ContextCompaction,
});
builder.Services.AddSingleton<SessionManager>();
// Explicit opt-in for this unauthenticated standalone host. Remote deployments must
// put the whole library API behind their trusted authentication/authorization boundary.
string? knowledgeDirectory = Environment.GetEnvironmentVariable("TS_KNOWLEDGE_DIRECTORY");
if (!string.IsNullOrWhiteSpace(knowledgeDirectory))
    builder.Services.AddSingleton<KnowledgeStore>(sp => KnowledgeRuntime.CreateStore(
        knowledgeDirectory, sp.GetRequiredService<ModelService>()));
if (hostingOptions.EmbeddingsEnabled)
{
    // An explicit --backend this machine does not have. The chat path refuses the same
    // request at its startup load (one line, exit 2); this one used to leave through an
    // unhandled exception from the registration below, stack trace and all, so it is
    // resolved first and reported the same way.
    if (!EmbeddingHosting.TryResolveBackend(hostingOptions, configuredBackendInput, out _, out string? embeddingBackendError))
    {
        // Idempotent, and a no-op when the backend probes initialised nothing.
        GgmlShutdown.ShutdownIfLoaded();
        Console.Error.WriteLine(ModelLoadRefusal.FormatErrorLine(embeddingBackendError));
        Environment.ExitCode = HostExitCodes.ModelLoadRefused;
        return;
    }
    builder.Services.AddTensorSharpEmbeddings(hostingOptions, configuredBackendInput);
}
// Engine is owned by ModelService now (so its lifecycle is tied to the
// loaded model). Re-export it as a DI service for adapters that wish to
// submit requests directly.
builder.Services.AddSingleton<InferenceEngineHost>(sp =>
    sp.GetRequiredService<ModelService>().EngineHost);

// Demote the high-frequency status-polling endpoints to Debug so the
// default Information-level log isn't dominated by their request entries.
// Set TENSORSHARP_LOG_LEVEL=Debug to see them when troubleshooting.
builder.Services.AddTensorSharpRequestLogging(options =>
{
    options.LowNoisePaths.Add("/api/queue/status");
});

// One adapter per protocol; instances are stateless and free to share between requests.
builder.Services.AddSingleton<WebUiAdapter>();
builder.Services.AddVideoStudio(Environment.GetEnvironmentVariable("TS_STUDIO_DIRECTORY")
    ?? Path.Combine(baseDirectory, "studio-projects"));
builder.Services.AddSingleton<OllamaAdapter>();
builder.Services.AddSingleton<OpenAIChatAdapter>();
builder.Services.AddSingleton<AnthropicMessagesAdapter>();
builder.Services.AddSingleton<AudioAdapter>();
builder.Services.AddSingleton<OpenAIRealtimeAdapter>();
// Responses API store: use Redis when TS_RESPONSES_STORE_REDIS_URL is set,
// otherwise fall back to the bounded in-memory cache.
string? responsesRedisUrl = Environment.GetEnvironmentVariable("TS_RESPONSES_STORE_REDIS_URL")?.Trim();
if (!string.IsNullOrEmpty(responsesRedisUrl))
{
    builder.Services.AddSingleton<IResponsesStore>(sp =>
    {
        var logger = sp.GetRequiredService<ILoggerFactory>().CreateLogger("TensorSharp.Server.Host.Responses.RedisResponsesStore");
        var redis = new RedisConnection(responsesRedisUrl, logger);
        return new RedisResponsesStore(redis, logger);
    });
}
else
{
    builder.Services.AddSingleton<IResponsesStore, InMemoryResponsesStore>();
}
builder.Services.AddSingleton<OpenAIResponsesAdapter>();
// The text-LoRA directory confines POST /v1/loras (and the startup load below) to the
// adapter files the operator put there. Not registered without --loras-dir / TS_LORAS_DIR,
// and then POST /v1/loras answers 403.
if (hostingOptions.LoraDirectory != null)
    builder.Services.AddSingleton(new LoraAdapterDirectory(hostingOptions.LoraDirectory));

WebRootSetup.Resolve(builder.Environment, baseDirectory);

StartupTimeline.Lap("host: services configured");
var app = builder.Build();
StartupTimeline.Lap("host: container built");
// Start the tracer and meter providers before anything below runs: the startup model load,
// the prefix-cache warm-up and Studio's job recovery all happen before app.RunAsync, which is
// where the hosting package would otherwise start them. No-op with telemetry off.
app.Services.StartTensorSharpTelemetry();
// The tensorsharp.gpu.memory.* gauges while serving: every load tracks its model, and the
// engine's worker takes the snapshots between steps, on the thread already doing that
// backend's work (video clips also take them at their phase boundaries).
if (telemetryOptions.Enabled && telemetryOptions.Metrics != TelemetrySinks.None)
{
    TensorSharp.Models.Telemetry.GpuMemoryTelemetry.EnsureRegistered();
    TensorSharp.Runtime.Telemetry.TensorSharpMetrics.SetEngineStepObserver(TensorSharp.Models.Telemetry.GpuMemoryTelemetry.Snapshot);
}
// Upload paths, and the code-execution workspaces and artifacts that hold the user's files
// under their own names, are user content: an exported exception message has them replaced.
TensorSharp.Runtime.Telemetry.TensorSharpTelemetry.RegisterSensitivePath(hostingOptions.UploadDirectory);
if (codeExecOptions.Enabled)
{
    TensorSharp.Runtime.Telemetry.TensorSharpTelemetry.RegisterSensitivePath(codeExecOptions.ScratchDirectory);
    TensorSharp.Runtime.Telemetry.TensorSharpTelemetry.RegisterSensitivePath(
        codeExecOptions.ArtifactDirectory ?? Path.Combine(baseDirectory, "code-artifacts"));
}

ILogger startupLogger = app.Services.GetRequiredService<ILoggerFactory>()
    .CreateLogger("TensorSharp.Server.Host.Startup");
startupLogger.LogInformation(LogEventIds.LoggingInitialized,
    "Logging initialized: minimumLevel={MinimumLevel} fileLogging={FileLogging} logDir={LogDir}",
    resolvedLogLevel, hostingOptions.FileLoggingEnabled,
    hostingOptions.FileLoggingEnabled ? hostingOptions.LogDirectory : "(disabled)");
startupLogger.LogInformation(LogEventIds.HostConfiguration, "{Telemetry}", telemetryOptions.Describe());
foreach (string telemetryWarning in telemetryOptions.Warnings)
    startupLogger.LogWarning(LogEventIds.HostConfiguration, "Telemetry: {Warning}", telemetryWarning);

// --code-exec was asked for but the runner would refuse every call (no usable
// sandbox on this host). Said once at startup rather than discovered one request
// at a time: the shell tool is simply never offered to the model, and nothing else in
// any response says why.
if (codeExecOptions.Enabled)
{
    ICodeRunner startupCodeRunner = app.Services.GetRequiredService<ICodeRunner>();
    if (!startupCodeRunner.CanRun)
    {
        startupLogger.LogWarning(LogEventIds.HostConfiguration,
            "--code-exec is set but code execution is unavailable: {Reason}. The shell tool will NOT be offered to the model; " +
            "requests are answered without running code. Install an OS sandbox to enable it " +
            "(Linux: install/update bubblewrap/bwrap 0.12.0 or newer; macOS: sandbox-exec ships with the OS).",
            startupCodeRunner.UnavailableReason);
    }
}

if (prefixCacheIsolation == TensorSharp.Runtime.Scheduling.PrefixCache.IsolationMode.Shared
    && TensorSharp.Runtime.Scheduling.SchedulerConfig.FromEnvironment().EnablePrefixCaching)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Prefix cache: conversations share what they computed, so a document asked about in another one is not computed " +
        "again. How soon an answer starts tells whether its text was sent here before; {Flag} lineage keeps conversations apart.",
        TensorSharp.Runtime.Scheduling.PrefixCache.PrefixCacheIsolationOption.Flag);
}

if (redisFlagsApplied)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Redis configured via --redis-url: the Responses API store uses {ResponsesRedisUrl}.",
        Environment.GetEnvironmentVariable("TS_RESPONSES_STORE_REDIS_URL") ?? "(disabled)");
}

if (specFlagsApplied)
{
    var schedCfg = TensorSharp.Runtime.Scheduling.SchedulerConfig.FromEnvironment();
    string? blockDraft = SpeculativeDraftHeadLoader.ConfiguredDraftHeadPath();
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Speculative decoding configured via CLI: enabled={Enabled} algorithm={Algorithm} maxDraft={MaxDraft} " +
        "pMin={PMin} draftModel={DraftModel} maxRunningSequences={MaxRunningSequences}",
        schedCfg.Speculation.Enabled, schedCfg.Speculation.SpeculatorName, schedCfg.Speculation.MaxDraftTokens,
        schedCfg.Speculation.MinDraftProb.HasValue
            ? schedCfg.Speculation.MinDraftProb.Value.ToString("0.##", System.Globalization.CultureInfo.InvariantCulture)
            : "auto (per algorithm)",
        string.IsNullOrEmpty(blockDraft) ? "(none)" : Path.GetFileName(blockDraft),
        schedCfg.MaxNumRunningSequences);
    // --spec-type / --spec-draft / --spec-pmin only TUNE speculation; they do not turn
    // it on. An operator who wrote `--spec-type ngram` alone asked for something that
    // will never run, and "enabled=False" in the line above is easy to read past. The
    // CLI logs the same warning from the same helper.
    if (TensorSharp.Runtime.Speculative.SpeculativeCliFlags.DescribeInertTuning(specFlagsApplied, schedCfg.Speculation) is { } inertSpeculation)
        startupLogger.LogWarning(LogEventIds.HostConfiguration, "{Warning}", inertSpeculation);
}

if (maxContextFlagApplied)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Context window configured via CLI: {Flag} {Tokens} (published as {Variable}; a hard limit, refused at load when the caches do not fit)",
        TensorSharp.Models.ContextWindowOption.Flag,
        Environment.GetEnvironmentVariable(TensorSharp.Models.ContextWindowOption.EnvironmentVariable),
        TensorSharp.Models.ContextWindowOption.EnvironmentVariable);
}

if (gpuDeviceFlagApplied)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Vulkan GPU device configured via CLI: --gpu-device {DeviceIndex} (applies when the ggml_vulkan backend initializes)",
        Environment.GetEnvironmentVariable(GgmlBasicOps.VulkanDeviceEnvVar));
}

if (TensorSharp.Graph.PromptAttentionConfig.FromEnvironment() is { } configuredAttention)
{
    // An option's name and one of its three fixed values, never request content.
    string attentionSource = promptAttentionFlagApplied
        ? "CLI (" + TensorSharp.Graph.PromptAttentionConfig.Flag + ")" : TensorSharp.Graph.PromptAttentionConfig.EnvironmentVariable;
    string attentionPath = TensorSharp.Graph.PromptAttentionConfig.Name(configuredAttention);
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Prompt attention configured via {Source}: {AttentionPath} (applies to prompt chunks on --backend cuda; the default is " +
        "int8 where it runs, f16 elsewhere)", attentionSource, attentionPath);
}

if (TensorSharp.Graph.DiffusionProductsConfig.FromEnvironment() is { } configuredProducts)
{
    // An option's name and one of its three fixed values, never request content.
    string productsSource = diffusionProductsFlagApplied
        ? "CLI (" + TensorSharp.Graph.DiffusionProductsConfig.Flag + ")" : TensorSharp.Graph.DiffusionProductsConfig.EnvironmentVariable;
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Diffusion products configured via {Source}: {Products} (applies to a diffusion model's wide products on --backend ggml_cuda)",
        productsSource, TensorSharp.Graph.DiffusionProductsConfig.Name(configuredProducts));
    if (TensorSharp.Graph.DiffusionProductsConfig.IgnoredOn(configuredProducts, hostingOptions.DefaultBackend) is { } ignored)
        startupLogger.LogWarning(LogEventIds.HostConfiguration, "{Warning}", ignored);
}

if (tensorParallelFlagsApplied)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Model placement configured via CLI: tensorParallelDegree={TpDegree} layerSplitDegree={LayerSplitDegree} nodeId={TpNodeId} peers={TpPeers}",
        parallelism.Placement.TpDegree,
        parallelism.Placement.LayerSplitDegree,
        parallelism.Placement.DistributedNodeId ?? "(single-node)",
        parallelism.Placement.DistributedPeers ?? "(none)");
}

if (moeCpuOffloadFlagsApplied || TensorSharp.Models.MoeCpuOffloadConfig.IsEnabled)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "MoE CPU offload active: routed experts of {Layers} stay in system RAM and run on the host ({Threads} threads)",
        TensorSharp.Models.MoeCpuOffloadConfig.Describe() ?? "no layers",
        TensorSharp.Models.MoeCpuOffloadConfig.CpuThreads > 0
            ? TensorSharp.Models.MoeCpuOffloadConfig.CpuThreads.ToString(System.Globalization.CultureInfo.InvariantCulture)
            : "auto");
}

if (qwenImageFlagsApplied)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Qwen-Image companions configured via CLI: vae={Vae} vl={Vl} mmproj={Mmproj} variant={Variant}",
        diffusionOptions.QwenImageVae ?? "(scan)",
        diffusionOptions.QwenImageTextEncoder ?? "(scan)",
        diffusionOptions.QwenImageMmproj ?? "(scan)",
        diffusionOptions.QwenImageVariant ?? "(file name)");
    var loras = diffusionOptions.ReadLoras();
    if (loras.Count > 0)
        startupLogger.LogInformation(LogEventIds.HostConfiguration,
            "LoRA plug-ins (Qwen-Image-2.1 / MiniMax-H3): {Loras}", TensorSharp.Runtime.LoraCliFlags.Describe(loras));
}

if (hostingOptions.UploadMaxFileBytes != UploadStoragePolicy.DefaultMaxFileBytes
    || uploadPolicy.QuotaEnabled
    || hostingOptions.UploadTtl.HasValue)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Upload storage limits: maxFileMB={MaxFileMB} uploadRequestLimitMB={UploadRequestLimitMB} otherRequestLimitMB={RequestBodyLimitMB} quotaMB={QuotaMB} ttlHours={TtlHours} usedMB={UsedMB}",
        hostingOptions.UploadMaxFileBytes / (1024 * 1024),
        uploadRequestBodyBytes / (1024 * 1024),
        ServerOptionsBuilder.DefaultMaxRequestBodyBytes / (1024 * 1024),
        uploadPolicy.QuotaEnabled ? (hostingOptions.UploadQuotaBytes / (1024 * 1024)).ToString() : "(off)",
        hostingOptions.UploadTtl.HasValue ? hostingOptions.UploadTtl.Value.TotalHours.ToString("0.##") : "(off)",
        uploadPolicy.UsedBytes / (1024 * 1024));
}

if (hostingOptions.SkillsEnabled && (skillRegistry.Skills.Count > 0 || skillRegistry.Errors.Count > 0))
{
    startupLogger.LogInformation(LogEventIds.SkillsScanned,
        "Agent skills: loaded={SkillCount} errors={ErrorCount} roots={Roots} scripts={AllowScripts} maxRounds={MaxRounds}",
        skillRegistry.Skills.Count,
        skillRegistry.Errors.Count,
        string.Join(", ", skillRegistry.Roots),
        hostingOptions.SkillsAllowScripts,
        // The EFFECTIVE cap, not the configured one. A host that offers code execution
        // raises its own default, and printing 8 while the loop enforces 24 sends an
        // operator reading their own startup log looking for a bug that is not there.
        hostingOptions.SkillsMaxRoundsSpecified
            ? hostingOptions.SkillsMaxRounds
            : Math.Max(hostingOptions.SkillsMaxRounds,
                codeExecOptions.Enabled ? SkillHostOptions.CodeExecutionRounds : 0));
    foreach (var skillError in skillRegistry.Errors)
    {
        startupLogger.LogWarning(LogEventIds.SkillRejected,
            "Agent skill not loaded: {Path} - {Reason}", skillError.Path, skillError.Message);
    }
    if (hostingOptions.SkillsAllowScripts)
    {
        // Whether the flag can actually DO anything here, said at startup rather than
        // only inside a tool result the model may never surface.
        //
        // The startup line above prints scripts=True from the flag alone. On Windows
        // that was a lie in the one direction that costs a session: the default
        // --skills-sandbox required cannot be satisfied by a job object, which confines
        // no file and no socket, so every skills_run refused - and the only place that
        // refusal appeared was the tool result, where a model is free to summarise it
        // as "done". The reported failure did exactly that: four rounds, then "the
        // README has been converted into a slide deck", with nothing on disk.
        //
        // --code-exec already had this line. Skills did not.
        var probe = new SkillScriptRunner(new SkillScriptRunnerOptions
        {
            Sandbox = hostingOptions.SkillsSandbox,
        });
        if (!probe.CanRun)
        {
            startupLogger.LogWarning(LogEventIds.HostConfiguration,
                "--skills-allow-exec is set but skill scripts cannot run on this host: {Reason}",
                probe.UnavailableReason);
        }
        else
        {
            // Worth its own line at Warning: this is the one setting that turns a skill
            // upload into code execution, and an operator who set it by copying a command
            // line should see it said plainly at every start.
            startupLogger.LogWarning(LogEventIds.HostConfiguration,
                "--skills-allow-exec is set: the model may RUN scripts bundled with any installed skill, " +
                "with this process's privileges. Do not leave this on for a server that accepts skill uploads." +
                (probe.Sandbox is { } box && box.Capabilities.Gaps().Count > 0
                    ? " This host's sandbox (" + box.Name + ") does not confine: "
                      + string.Join("; ", box.Capabilities.Gaps()) + "."
                    : string.Empty));
        }
    }
}
else if (!hostingOptions.SkillsEnabled)
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Agent skills disabled (--no-skills / TS_NO_SKILLS): /v1/skills and /api/skills are not mapped");
}

StartupBanner.EmitBackendChoice(startupLogger, configuredBackendInput,
    string.IsNullOrWhiteSpace(configuredBackendInput) ? ServerOptionsBuilder.AutomaticBackendChoice : null);
StartupBanner.EmitBackendFallback(startupLogger, hostingOptions, configuredBackendInput);

// Outermost application middleware, so it handles an escaping exception before
// the framework's Developer Exception Page can answer with the throwing source
// file. Request logging sits just inside it and has already recorded the
// failure in full by the time it rethrows here, so every API surface fails as
// JSON without losing a single log line.
app.UseApiExceptionHandling();
app.UseFrameRefusal();
app.UseTensorSharpRequestLogging();
// Convert a prompt-doesn't-fit-context failure into a 400. After request
// logging so the rejection is still traced; before the endpoints so it covers
// every protocol surface.
app.UsePromptOverflowHandling();
app.UseEmbeddingModelGuard();
app.UseRealtimeWebSockets();
// Serve the bundled static UI. GET / sends index.html too (see
// HealthEndpoints), so a bare http://host:port/ opens the chat UI; the plain
// liveness response moved to GET /health and still answers / on headless
// deployments that ship no wwwroot content. --no-webui skips the wwwroot
// middleware entirely for API-only deployments; /uploads stays served below
// because the image and video APIs return result URLs under it.
if (hostingOptions.WebUiEnabled)
{
    app.UseWebUiStaticFiles(baseDirectory);
}
else
{
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Web UI disabled (--no-webui / TS_NO_WEBUI): wwwroot is not served; API endpoints and /uploads remain available");
}
// /uploads holds user-supplied files, so its content types come from the
// UploadContentPolicy allow-list: media keeps real types, text/code always
// comes back as text/plain (an uploaded .html page must never execute in the
// server's origin), unlisted extensions 404, and every response carries
// X-Content-Type-Options: nosniff.
app.UseStaticFiles(UploadStaticFiles.BuildStaticFileOptions(hostingOptions.UploadDirectory));

app.MapHealthEndpoints(app.Environment, hostingOptions.WebUiEnabled);
app.MapSessionEndpoints();
app.MapUploadEndpoints();
if (!string.IsNullOrWhiteSpace(knowledgeDirectory))
    app.MapKnowledgeEndpoints();
if (hostingOptions.SkillsEnabled)
    app.MapSkillEndpoints();
if (codeExecOptions.Enabled)
    app.MapCodeArtifactEndpoints();
app.MapWebUiEndpoints();
// What a change of the MCP servers must bring. It is printed once, in the terminal: never logged, and in no file or
// variable, all of which the agent could read.
string mcpChangeCode = McpEndpoints.NewChangeCode();
if (!hostingOptions.EmbeddingsEnabled)
    app.MapMcpEndpoints(mcpChangeCode);
app.MapVideoStudio();
// Instantiate the shared owner before chat requests can bind Studio tools.
_ = app.Services.GetRequiredService<TensorSharp.Studio.StudioService>();
app.MapOllamaEndpoints();
app.MapOpenAIEndpoints();
app.MapAnthropicEndpoints();
app.MapAudioEndpoints();
app.MapRealtimeEndpoints();
app.MapLoraEndpoints();

StartupTimeline.Lap("host: endpoints mapped");
try
{
    if (hostingOptions.EmbeddingsEnabled)
    {
        var embeddingModel = app.Services.GetRequiredService<IEmbeddingModel>();
        startupLogger.LogInformation(LogEventIds.ModelLoadCompleted,
            "Embedding model loaded: {Model} architecture={Architecture} dimensions={Dimensions} context={ContextLength} backend={Backend}",
            embeddingModel.ModelName, embeddingModel.Architecture, embeddingModel.Dimensions, embeddingModel.MaxTokens,
            hostingOptions.DefaultBackend);
    }
    else
    {
        // The companions' warm-up encodes run once this host answers (RunDeferredMediaWarmUps, when the port is open):
        // "ready" does not wait for an image encoder's device setup, which no text request needs.
        app.Services.GetRequiredService<ModelService>().DeferStartupMediaWarmUps = true;
        StartupModelLoader.LoadIfConfigured(
            hostingOptions,
            app.Services.GetRequiredService<ModelService>(),
            configuredBackendInput,
            startupLogger);
    }
}
catch (Exception ex) when (ModelLoadRefusal.TryDescribe(ex, out string? loadRefusal))
{
    // A refused load (not enough VRAM, an unsupported KV dtype or --tp layout, a
    // missing file or sidecar) used to leave through an unhandled exception: a stack
    // trace after the refusal, then abort() and exit code 134. It is the operator's to
    // fix, so it gets one line and HostExitCodes.ModelLoadRefused (USAGE.md "Exit
    // codes"). Anything that is not a refusal still propagates with its stack trace.
    Environment.ExitCode = StartupModelLoader.ReportRefusal(ex, loadRefusal, Console.Error, startupLogger, () =>
    {
        // The container owns ModelService (and whatever the refused load left behind)
        // and the logger providers, so disposing it releases the model and flushes the
        // file log; the ggml backend is a process global and goes last.
        ((IDisposable)app).Dispose();
        GgmlShutdown.ShutdownIfLoaded();
    });
    return;
}

StartupTimeline.LapStart();
// Text-LoRA adapters at the top of --loras-dir, loaded after the startup model so each is
// checked against it and its factors are materialized once. One that does not load is
// logged and skipped; it never stops the server.
if (!hostingOptions.EmbeddingsEnabled)
{
    app.Services.GetService<LoraAdapterDirectory>()?.Preload(
        app.Services.GetRequiredService<ModelService>(), startupLogger);
}

// --width / --height are also the Qwen-Image-2.1 default image size, which needs both
// and works on multiples of 32. They are the video size aliases too, so neither case is
// refused; a Qwen-Image server says once what its default size will NOT be instead of
// leaving an operator to wonder why --width 1000 produced 2048x2048 images. Only a
// Qwen-Image server: for a video model these warnings would describe a size nothing uses.
if (!hostingOptions.EmbeddingsEnabled
    && app.Services.GetRequiredService<ModelService>().Model is TensorSharp.Models.QwenImage21.QwenImage21DiffusionModel)
{
    foreach (string sizeWarning in ServerOptionsBuilder.DescribeQwenImageSizeDefaultWarnings(args))
        startupLogger.LogWarning(LogEventIds.HostConfiguration, "{QwenImageSizeDefault}", sizeWarning);
}

// The operator's MCP servers (--mcp, --mcp-config) and the ones the Web UI left on last time
// (~/.tensorsharp/mcp-servers.json): connected before the shared prompt is prepared, because their
// tool declarations are part of it. A server that does not start is a warning and contributes no
// tools; the host still serves. With none configured the host still gets an empty set, which a
// browser on this machine can add servers to from the Web UI.
if (!hostingOptions.EmbeddingsEnabled)
{
    ILogger mcpLogger = app.Services.GetRequiredService<ILoggerFactory>().CreateLogger("TensorSharp.Mcp");
    if (hostingOptions.McpConfigFile?.FilePath is { } mcpFile)
        TensorSharp.AgentHost.Computer.HostPlaces.Own.AddFolder(mcpFile);
    TensorSharp.AgentHost.Mcp.McpToolHost mcpHost = hostingOptions.McpConfig is { Servers.Count: > 0 } mcpConfig
        ? TensorSharp.AgentHost.Mcp.McpToolHost.StartAsync(mcpConfig, mcpLogger).GetAwaiter().GetResult()
        : TensorSharp.AgentHost.Mcp.McpToolHost.CreateEmpty(mcpLogger);
    var userMcp = TensorSharp.AgentHost.Mcp.McpUserServers.Load(TensorSharp.AgentHost.Mcp.McpUserServers.DefaultPath);
    if (userMcp.LoadError != null)
        startupLogger.LogWarning(LogEventIds.HostConfiguration, "mcp.user-servers-unreadable {Reason}", userMcp.LoadError);
    var mcpRegistry = new TensorSharp.AgentHost.Mcp.McpServerRegistry(mcpHost, userMcp, hostingOptions.McpWorkspace,
        configFile: hostingOptions.McpConfigFile, logger: mcpLogger);
    // What the Web UI turns on stays on across restarts, as TensorAgent's MCP sheet does.
    mcpRegistry.Switched += (id, on) =>
    {
        try
        {
            userMcp.SetOn(id, on);
        }
        catch (ArgumentException ex)
        {
            mcpLogger.LogWarning(LogEventIds.HostConfiguration, "mcp.on-state-not-saved name={Server} reason={Reason}", id, ex.Message);
        }
    };
    if (userMcp.On.Count > 0)
        mcpRegistry.StartSavedAsync(userMcp.On).GetAwaiter().GetResult();
    hostingOptions.AttachMcp(mcpRegistry);
    if (mcpHost.Servers.Count > 0)
        startupLogger.LogInformation(LogEventIds.HostConfiguration,
            "MCP servers: {Connected} of {Configured} connected, {Tools} tools offered",
            mcpHost.ToolCounts.Count, mcpHost.Servers.Count, mcpHost.Declarations.Count);

    // Where the host's own tools apply, said once: an API request gets none of them unless it asks
    // (SkillRequestPlan.Create's hostToolsOnRequestOnly), so an operator who turned them on is not left
    // wondering why an OpenAI client never sees a skill.
    if ((hostingOptions.SkillsEnabled && skillRegistry.Skills.Count > 0) || codeExecOptions.Enabled
        || hostingOptions.MultiAgent.Enabled || mcpHost.Servers.Count > 0 || userMcp.On.Count > 0)
        startupLogger.LogInformation(LogEventIds.HostConfiguration,
            "Host tools (skills, code execution, sub-agents, MCP servers): offered to the Web UI's chat; " +
            "requests on /v1/chat/completions, /v1/responses, /v1/messages and /api/chat/ollama get them only when they " +
            "ask (\"skills\", \"skills_discovery\": true, \"multi_agent\": true, \"mcp_servers\")");
}

StartupTimeline.Lap("host: adapters and MCP servers");
// Prepare the prompt Web UI conversations share after the container is live, before
// app.Run binds a socket, so warm-up cannot contend with a real request.
//
// The cost is that the first launch after a prompt, skills, model or DATE change does not
// answer connections until the prefill finishes. That is stated plainly in the log, and it
// is the trade this feature exists to make: one slow startup instead of one slow first
// message. Models with persistent checkpoint support can restore the shared prefix on
// later launches from the store attached above.
// API-only clients provide their own prompts and tools; warming the Web UI's skills
// and tool catalog delays readiness without preparing those requests. Model kernel
// warmup and normal API prefix caching remain enabled independently of this block.
if (hostingOptions.WebUiEnabled && !hostingOptions.EmbeddingsEnabled && hostingOptions.PrefixCacheEnabled
    && TensorSharp.Runtime.Scheduling.SchedulerConfig.FromEnvironment().EnablePrefixCaching
    && !string.IsNullOrWhiteSpace(hostingOptions.StartupModelPath)
    // Image/video diffusion models have no autoregressive chat prefix to prefill.
    // Calling their chat adapter would emit a false startup failure before image serving.
    && app.Services.GetRequiredService<ModelService>().Model is not
        (TensorSharp.Models.QwenImage.IImageGenerationModel or TensorSharp.Models.Video.IVideoGenerationModel)
    // DiffusionGemma keeps nothing across requests either: every turn gets a fresh sequence
    // state whose prompt K/V are recomputed per block, and diffusion turns record no cache
    // scope - yet its one-token warm-up is a full 48-step, 256-token canvas denoise, twice
    // (measured 252.8 s each on the cpu backend) before the port opens. On the CPU backends
    // that buys almost nothing: ggml_cpu runs only the unified forward the load-time
    // WarmUpKernels already ran, and the pure-C# cpu kernels need no more than JIT. The GPU
    // backends keep it: it builds their prefill, fused-decode and lm_head graphs and device
    // buffers before the first real request instead of during it.
    && !(app.Services.GetRequiredService<ModelService>().Model is TensorSharp.Models.DiffusionGemmaModel
        && app.Services.GetRequiredService<ModelService>().LoadedBackend is "cpu" or "ggml_cpu"))
{
    var warmupAdapter = app.Services.GetRequiredService<WebUiAdapter>();
    var warmupSessions = app.Services.GetRequiredService<SessionManager>();
    // A session of its own, never the default one: the default session has no workspace
    // and is therefore offered different tools, which would warm a prompt no real request
    // sends. A dedicated id also keeps the warm-up turn out of any transcript a host keeps.
    ChatSession warmupSession = warmupSessions.CreateSession();
    startupLogger.LogInformation(LogEventIds.HostConfiguration,
        "Preparing the shared prompt before opening the port. The first launch after a prompt, "
        + "skills or model change pays for it here instead of on the first message.");

    // Both thinking modes are reachable and can render different shared prefixes. A
    // client that omits `think` gets false, while the Web UI can send true.
    bool prefixWarmed = true;
    foreach (bool think in new[] { false, true })
    {
        PrefixCacheWarmup.Result warmed = PrefixCacheWarmup
            .RunAsync(warmupAdapter.Chat.ChatStreamAsync, warmupSession.Id, think, startupLogger)
            .GetAwaiter().GetResult();
        startupLogger.LogInformation(LogEventIds.HostConfiguration,
            "Prefix cache (thinking {Think}): {Outcome}", think ? "on" : "off", warmed.ToString());
        prefixWarmed &= warmed.Warmed;
        if (!warmed.Warmed)
            break;
    }
    // The workspace goes with it. A chat session gets one lazily, and the warm-up IS a
    // chat session, so a launch that only removed the session would leave a directory
    // behind every time the server started.
    warmupSessions.TryRemove(warmupSession.Id);
    workspaceManager?.Release(warmupSession.Id);

    // Then four short conversations at once: the steps that serve several requests together and decode past the first
    // token (a drafter's graphs, a batched verify and its recordings, new slots) first run here, not in the first users'
    // requests. Four: the slots a model keeps pooled for the next requests (two left the third and fourth of four
    // Qwen3.8-27B conversations arriving together on an RTX PRO 4000 to make theirs, 18 ms of their first token).
    if (prefixWarmed)
    {
        ChatSession[] decodeSessions = Enumerable.Range(0, 4).Select(_ => warmupSessions.CreateSession()).ToArray();
        PrefixCacheWarmup.Result decoded = PrefixCacheWarmup
            .RunConcurrentDecodeAsync(warmupAdapter.Chat.ChatStreamAsync, decodeSessions.Select(s => s.Id).ToArray(),
                think: false, maxTokens: 8, startupLogger)
            .GetAwaiter().GetResult();
        startupLogger.LogInformation(LogEventIds.HostConfiguration, "Concurrent decode warm-up: {Outcome}", decoded.ToString());
        foreach (ChatSession session in decodeSessions)
        {
            warmupSessions.TryRemove(session.Id);
            workspaceManager?.Release(session.Id);
        }

        // And what voice calls begin with, on a model that holds them.
        long callsBegan = System.Diagnostics.Stopwatch.GetTimestamp();
        try
        {
            if (warmupAdapter.Chat.PrepareCallsAsync(CancellationToken.None).GetAwaiter().GetResult())
                startupLogger.LogInformation(LogEventIds.HostConfiguration, "Voice calls: what they begin with was read in {Seconds:F1} s",
                    System.Diagnostics.Stopwatch.GetElapsedTime(callsBegan).TotalSeconds);
        }
        catch (Exception ex)
        {
            startupLogger.LogWarning(ex, "Voice calls: what they begin with could not be read; the first call reads it");
        }
    }
}

StartupTimeline.Lap("host: shared prompt prepared");
StartupBanner.Emit(startupLogger, hostingOptions, hostingOptions.ListenUrls);
// Where the start went, once the port answers: one block in the log (TS_STARTUP_TIMELINE=0 turns the recording off).
app.Lifetime.ApplicationStarted.Register(() =>
{
    foreach (string address in app.Urls)
        TensorSharp.AgentHost.Computer.HostPlaces.Own.AddPage(address);
    StartupTimeline.Mark("listening");
    if (!hostingOptions.EmbeddingsEnabled
        && McpEndpoints.DescribeAccess(app.Urls, mcpChangeCode, hostingOptions.WebUiEnabled) is { } mcpAccess)
        Console.Out.WriteLine(mcpAccess);
    if (StartupTimeline.Enabled)
        startupLogger.LogInformation(LogEventIds.HostConfiguration,
            "Startup timeline (start and wall time in ms since the process started; cpu = cores the process kept busy; jit = ms the phase's thread spent compiling methods):\n{Timeline}\n  jit profile: {JitProfile}",
            StartupTimeline.Format(),
            StartupJitProfile.Replaying
                ? $"replayed the methods this build's first start with these arguments compiled, ahead of this start ({StartupJitProfile.ProfilePath}; TS_STARTUP_JIT_PROFILE=0 turns it off)"
                : StartupJitProfile.Recording
                    ? $"none yet for this build and these arguments: this start records it and compiles as it goes, the next ones replay it ({StartupJitProfile.ProfilePath})"
                    : $"off ({StartupJitProfile.DisabledReason})");
    // What the startup load left for after "ready": the companions' warm-up encodes, on a thread of their own, between
    // the engine's steps like any request's media preparation.
    if (!hostingOptions.EmbeddingsEnabled)
    {
        ModelService deferred = app.Services.GetRequiredService<ModelService>();
        _ = Task.Run(() => deferred.RunDeferredMediaWarmUps());
    }
    // The record covers the start and the first requests: closed a little after the port opened (a host that stops sooner
    // writes it as it exits), and only then does the background compilation of everything else begin.
    _ = Task.Delay(TimeSpan.FromSeconds(15)).ContinueWith(static _ => StartupJitProfile.Complete(), TaskScheduler.Default);
});

// Tear down the process-global GGML backend after the host stops. On macOS
// the ggml-metal device's C++ static destructor asserts that its resource
// set is empty; if g_backend (and its MTLBuffer wrappers) outlive the .NET
// host the assertion aborts the process during exit. ApplicationStopped is
// too early: DI still owns models whose native draft heads need the backend
// while being disposed. Release the host and its services first. Native shutdown
// is idempotent, but its P/Invoke must not load GGML just for cleanup on a managed
// backend. Also hooked onto ProcessExit as a safety net for non-graceful exits.
AppDomain.CurrentDomain.ProcessExit += static (_, _) => GgmlShutdown.ShutdownIfLoaded();

// Bind the address resolved by ServerOptionsBuilder (--port / --host / --urls,
// then PORT / HOST / ASPNETCORE_URLS, then http://0.0.0.0:5000). Passing it to
// Run() overrides anything the host builder configured, so ASPNETCORE_URLS is
// folded into that resolution rather than being silently discarded here.
try
{
    await app.RunAsync(hostingOptions.ListenUrls);
}
finally
{
    await app.DisposeAsync();
    // The MCP servers' processes end with the host, not after it.
    if (hostingOptions.Mcp is { } mcpHost)
        await mcpHost.DisposeAsync();
    GgmlShutdown.ShutdownIfLoaded();
}
