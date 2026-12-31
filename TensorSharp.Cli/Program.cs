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
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using TensorSharp;
using TensorSharp.Cli.Logging;
using TensorSharp.Cpu;
using TensorSharp.Cuda;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;
using TensorSharp.AgentHost.CodeExec;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime.Scheduling;
using TensorSharp.Runtime.Speculative;
using TensorSharp.Server;
using TensorSharp.Telemetry;

namespace TensorSharp.Cli
{
    partial class Program
    {
        private static readonly IPromptRenderer PromptRenderer = new GgufPromptRenderer();

        /// <summary>
        /// <c>--reasoning-effort</c>: the level every prompt of this run renders and budgets at
        /// (<see cref="ReasoningEffort"/>), or null for the model's default. Naming one turns thinking on.
        /// </summary>
        internal static string CliReasoningEffort;
        private static ILogger _log = NullLogger.Instance;

        static void Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            // TS_DUMP_LOGITS: drop an earlier run's vector before anything can fail, so a run that
            // never reaches its first token leaves no file that looks like its own.
            FirstTokenLogitsDump.ClearStaleOutputs();

            // Merge in options from a --config <file.json> before anything reads
            // argv. File-derived tokens are spliced in ahead of the real command
            // line, and a single-valued option the command line (or a later file)
            // sets is dropped from the earlier file before it is resolved, so the
            // command line wins without the file's download ever running. The LoRA
            // preflight sees the expansion first, so a plug-in the model refuses, or a
            // sampling flag a plug-in's recipe contradicts, stops startup before any of
            // the configuration's files is downloaded.
            try
            {
                args = ConfigFileArgs.Expand(args,
                    preview => TensorSharp.Models.LoraHostPreflight.CheckPreview(preview, TensorSharp.Models.LoraHost.Cli));
                // The switch in MainCore matches the exact lower-case spaced spelling only,
                // while the server, the shared parsers and the --config override all take
                // --flag=value in any case. Normalising here makes every documented option
                // mean the same thing on both hosts, instead of being silently dropped.
                args = CliUsage.NormalizeOptionSpellings(args);
            }
            // IOException covers a referenced file that is missing (FileNotFoundException) and
            // one that could not be downloaded from any of its URLs.
            catch (Exception ex) when (ex is ArgumentException or IOException or NotSupportedException)
            {
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            bool showSarah = Array.Exists(args, a => a == "--xzf");
            ConsoleBanner.Print(showSarah);

            // A bare `TensorSharp.Cli` or `--help` shows the full usage page —
            // every option with its description, default, range, and an example —
            // and exits before any logging/model machinery spins up.
            if (args.Length == 0 || CliUsage.IsHelpRequested(args))
            {
                CliUsage.PrintUsage(Console.Out);
                return;
            }

            // OpenTelemetry, resolved before the logger factory is built so its log exporter is
            // one of the factory's providers. Off unless an OTLP endpoint,
            // APPLICATIONINSIGHTS_CONNECTION_STRING or TENSORSHARP_OTEL=1 asks for it
            // (TelemetryOptions has every rule). --otel-endpoint is read without being removed,
            // the way the --log-* flags are: Consume returns a new array and args is left as it
            // is, and MainCore's switch ignores a flag it has no case for.
            TelemetryOptions telemetryOptions;
            try
            {
                _ = TelemetryCliFlags.Consume(args, out string otelEndpoint);
                TelemetryCliFlags.ApplyToEnvironment(otelEndpoint);
                telemetryOptions = TelemetryOptions.FromEnvironment(TelemetryHost.Cli);
            }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }
            // Null when telemetry is off. Declared before the logger factory, so on a normal
            // exit the factory (and with it the log exporter) is flushed first, then the traces
            // and metrics. The other exits flush it themselves: see RunToExit and the leave
            // callback below.
            using TelemetrySession telemetry = TelemetrySession.Start(telemetryOptions);
            _telemetry = telemetry;

            var loggingOptions = CliLoggingSetup.ParseFromArgs(args);
            using var loggerFactory = CliLoggingSetup.Build(loggingOptions,
                telemetry is null ? null : telemetry.AddLogging);
            _loggerFactory = loggerFactory;
            _log = loggerFactory.CreateLogger("TensorSharp.Cli");
            _log.LogInformation(LogEventIds.CliStarted,
                "tensorsharp-cli started: argv={ArgCount} logLevel={LogLevel} logDir={LogDir} fileLogging={FileLogging} consoleLogging={ConsoleLogging}",
                args.Length, loggingOptions.MinimumLevel, loggingOptions.Directory,
                loggingOptions.FileEnabled, loggingOptions.ConsoleEnabled);
            _log.LogInformation(LogEventIds.HostConfiguration, "{Telemetry}", telemetryOptions.Describe());
            foreach (string telemetryWarning in telemetryOptions.Warnings)
                _log.LogWarning(LogEventIds.HostConfiguration, "Telemetry: {Warning}", telemetryWarning);
            // The tensorsharp.gpu.memory.* gauges. Video clips refresh them as they run, and the
            // engine's worker between steps, on the thread already doing that backend's work.
            if (telemetryOptions.Enabled && telemetryOptions.Metrics != TelemetrySinks.None)
            {
                TensorSharp.Models.Telemetry.GpuMemoryTelemetry.EnsureRegistered();
                TensorSharp.Runtime.Telemetry.TensorSharpMetrics.SetEngineStepObserver(TensorSharp.Models.Telemetry.GpuMemoryTelemetry.Snapshot);
            }

            // The ggml-metal device singleton asserts its residency set is empty
            // when its C++ static destructor runs at process exit; any GGML
            // backend buffer that outlives the run (e.g. the reusable prefill
            // compute buffer) must be freed first. Mirror the server's shutdown
            // wiring so the CLI exits cleanly on the GGML/Metal backend.
            // Only when GGML is in play (ShouldShutdownGgml): the teardown is itself a
            // P/Invoke, so on the pure-C# cpu backend it used to load GgmlOps at exit
            // just to tear down a backend the run never created.
            string selectedBackend = SelectedBackend(args);
            AppDomain.CurrentDomain.ProcessExit += (_, _) => ShutdownGgmlIfUsed(selectedBackend);

            RunToExit(() => MainCore(args), () =>
            {
                ShutdownGgmlIfUsed(selectedBackend);

                // ggml-vulkan on Linux: the NVIDIA driver's worker threads
                // ("[vkrt] Analysis") race the C++ static destructors that tear
                // the Vulkan instance down and intermittently segfault the
                // process AFTER all work — and the ordered Shutdown above —
                // has completed. Nothing is left to clean up (backends, caches
                // and graphs were freed by Shutdown), so skip the destructors:
                // flush what buffers output and leave through _exit.
                if (OperatingSystem.IsLinux() && selectedBackend == "ggml_vulkan")
                {
                    loggerFactory.Dispose();
                    // _exit skips the using disposal above, so the spans and metrics are
                    // exported here or not at all. Disposing twice is harmless.
                    telemetry?.Dispose();
                    Console.Out.Flush();
                    Console.Error.Flush();
                    LibcExit(Environment.ExitCode);
                }
            });
        }

        /// <summary>
        /// Run <paramref name="mainCore"/>, then leave through <paramref name="leave"/> (the
        /// ordered GGML shutdown, and <c>_exit</c> past the C++ static destructors on Linux
        /// ggml-vulkan) on every exit the CLI handles: a normal return, including the refusals
        /// that only set the exit code, and the operator's mistakes reported as one
        /// "Configuration error:" line with exit code 1. Only a normal return used to leave
        /// that way, so a prompt refused for MAX_CONTEXT after a Vulkan run went through the
        /// destructors, and its exit code 1 could become a segfault. An unexpected failure is
        /// rethrown with its stack trace. The code workspace is released before leaving:
        /// <c>_exit</c> skips any finally block still pending. Telemetry is flushed before an
        /// unexpected failure is rethrown, because an unhandled exception ends the process
        /// without running Main's <c>using</c> disposal.
        /// </summary>
        internal static void RunToExit(Action mainCore, Action leave)
        {
            try
            {
                mainCore();
                _log.LogInformation(LogEventIds.CliCompleted, "tensorsharp-cli completed exitCode={ExitCode}", Environment.ExitCode);
            }
            catch (ArgumentException ex)
            {
                // A bad flag or value (including a removed spelling's "use --X
                // instead" pointer) is the operator's to fix; a stack trace
                // buries the one line they need. The full exception still goes
                // to the log for the rare deep ArgumentException.
                _log.LogError(LogEventIds.CliFailed, ex, "cli.invalid-arguments {Error}", ex.Message);
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
            }
            catch (ContextLengthExceededException ex)
            {
                // A prompt that does not fit MAX_CONTEXT is the operator's to fix - a
                // shorter input or a larger window - exactly like a bad flag. It used to
                // end the run as an unhandled exception (a stack trace and SIGABRT, 134)
                // when, for example, a skill file read in one round grew the next round's
                // prompt past the window.
                _log.LogError(LogEventIds.CliFailed, ex, "cli.context-exceeded {Error}", ex.Message);
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
            }
            catch (Exception ex) when (DeviceMemoryRefusal.TryDescribe(ex, out string refusal))
            {
                // The device has no memory for this prompt or its reply, with everything else given back: the operator's to act
                // on (a shorter input, a smaller --max-tokens), as a refused picture is, not a crash with a stack trace.
                _log.LogError(LogEventIds.CliFailed, "Request refused: {Reason}", refusal);
                _log.LogDebug(LogEventIds.CliFailed, ex, "Request refused");
                Console.Error.WriteLine(RequestRefusedException.FormatErrorLine(refusal));
                Environment.ExitCode = HostExitCodes.RequestRefused;
            }
            catch (Exception ex)
            {
                _log.LogCritical(LogEventIds.CliFailed, ex,
                    "tensorsharp-cli aborted with unhandled exception {ExceptionType}", ex.GetType().Name);
                // The failed spans are the trace of the crash; export them before it. The
                // OpenTelemetry log provider belongs to the logger factory, so the factory is
                // disposed first, or the critical line above (and the batch queued before it)
                // would never leave the process. Only with telemetry on: otherwise the run's
                // ending stays exactly as it was.
                if (_telemetry is not null)
                {
                    _loggerFactory?.Dispose();
                    _telemetry.Dispose();
                }
                throw;
            }
            finally
            {
                // The CLI process IS the session, so its execution workspace — the
                // working directory, the packages installed into it — is released when
                // the process leaves, whichever of MainCore's many exits it took. Doing
                // this here rather than at one call site is what keeps the one-shot
                // (--input) path from leaking a directory the interactive path cleans up.
                // Files a program PRODUCED were already copied into the artifact store,
                // which outlives this.
                ReleaseCodeWorkspace();
            }
            leave();
        }

        /// <summary>
        /// This process's telemetry, or null when it is off. Held statically so
        /// <see cref="RunToExit"/> can flush it on the path where Main's <c>using</c> never runs.
        /// </summary>
        private static TelemetrySession _telemetry;

        /// <summary>
        /// Export the metrics and spans collected so far, while the inference engine that is
        /// about to be disposed can still answer its gauges (<see cref="TelemetrySession.Flush"/>).
        /// A no-op with telemetry off.
        /// </summary>
        internal static void FlushTelemetryBeforeEngineDispose() => _telemetry?.Flush();

        /// <summary>
        /// The logger factory Main builds, held for the same reason as <see cref="_telemetry"/>:
        /// it owns the OpenTelemetry log provider, which only its disposal flushes.
        /// </summary>
        private static ILoggerFactory _loggerFactory;

        /// <summary>
        /// This process's code-execution workspace, held statically so
        /// <see cref="RunToExit"/> can release it on every exit path.
        /// </summary>
        private static SessionWorkspaceManager _codeWorkspaces;
        private static SessionWorkspace _codeWorkspace;

        private static void ReleaseCodeWorkspace()
        {
            SessionWorkspaceManager manager = _codeWorkspaces;
            SessionWorkspace workspace = _codeWorkspace;
            _codeWorkspaces = null;
            _codeWorkspace = null;
            if (manager != null && workspace != null)
                manager.Release(workspace.Id);
        }

        /// <summary>The effective --backend value (last one wins, as in MainCore).</summary>
        private static string SelectedBackend(string[] args)
        {
            string backend = null;
            for (int i = 0; i + 1 < args.Length; i++)
            {
                if (args[i] == "--backend")
                    backend = args[i + 1].ToLowerInvariant();
            }
            return backend;
        }

        /// <summary>
        /// Whether the exit path calls <see cref="TensorSharp.GGML.GgmlBasicOps.Shutdown"/>. Always
        /// for a GGML backend - a <c>ggml_*</c> / <c>ggml-*</c> spelling, or no <c>--backend</c> at
        /// all, since the CLI's automatic choice is always a GGML backend (ggml_metal, ggml_cuda or
        /// ggml_cpu: TensorSharp.Models.AutomaticBackend) - so their teardown is exactly what it was. For
        /// <c>cpu</c>, <c>cuda</c> and <c>mlx</c> only when this process already bound the native
        /// library (a host fallback such as the native dequantizer can): the teardown is a
        /// P/Invoke, and on a run that never touched GGML it would load GgmlOps only to find
        /// nothing to free.
        /// </summary>
        internal static bool ShouldShutdownGgml(string selectedBackend, bool nativeLibraryLoaded)
            => nativeLibraryLoaded || selectedBackend == null
                || selectedBackend.StartsWith("ggml_", StringComparison.Ordinal)
                || selectedBackend.StartsWith("ggml-", StringComparison.Ordinal);

        private static void ShutdownGgmlIfUsed(string selectedBackend)
        {
            try
            {
                if (ShouldShutdownGgml(selectedBackend, TensorSharp.GGML.GgmlBasicOps.IsNativeLibraryLoaded))
                    TensorSharp.GGML.GgmlBasicOps.Shutdown();
            }
            catch { /* native lib may be absent on a host without the GGML build */ }
        }

        /// <summary>
        /// Draft path published by <see cref="SpeculativeCliFlags.Apply"/> or by
        /// the process environment. Reading the shared environment contract here
        /// makes both <c>--draft-model PATH</c> and <c>--draft-model=PATH</c> reach
        /// the model factory; the main argument switch only sees the former.
        /// </summary>
        internal static string ResolveConfiguredDraftModelPath()
        {
            string path = Environment.GetEnvironmentVariable(SpeculationEnvVars.DraftModel);
            return string.IsNullOrWhiteSpace(path) ? null : path.Trim();
        }

        [System.Runtime.InteropServices.LibraryImport("libc", EntryPoint = "_exit")]
        private static partial void LibcExit(int status);

        static void MainCore(string[] args)
        {
            // Options whose feature was removed outright (the Qwen-Image-Edit-2511 LoRA
            // and CPU-offload flags) are refused first, by name and with what to do
            // instead: the switch below has no unknown-flag trap, so a retired flag in a
            // script would otherwise be silently dropped. The ArgumentException reaches
            // Main's handler, which prints one "Configuration error:" line and exits 1.
            // Removed environment variables are refused the same way: nothing reads them.
            RemovedCliFlags.RejectRemoved(args);
            RemovedCliFlags.RejectRemovedEnvironment();

            // Parsed BEFORE the switch below and REMOVED from the argument list, the
            // same way the server does it: the code-execution flags are owned by
            // CodeExecOptions rather than by this switch, so consuming them here is
            // what keeps the switch from meeting a flag it has no case for. Running
            // code the MODEL wrote is its own decision, separate from --skills-allow-exec.
            // Retired spellings are refused first, against the ORIGINAL line: Parse
            // consumes what it recognises, and the CLI's own switch has no unknown-flag
            // trap at all, so a retired --code-exec-languages would otherwise be silently
            // dropped and the operator would never learn their setting stopped applying.
            if (CodeExecOptions.RejectRemoved(args) is { } removedCodeExecFlag)
            {
                Console.Error.WriteLine(removedCodeExecFlag);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            CodeExecOptions codeExecOptions;
            List<string> remainingArgs;
            try
            {
                codeExecOptions = CodeExecOptions.Parse(args, out remainingArgs);
            }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine(ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }
            codeExecOptions.ApplyEnvironment();
            args = remainingArgs.ToArray();

            // LoRA plug-ins (--lora, --lora-scale, --lora-config) are consumed here, in
            // order, because a scale or a config binds to the --lora before it; the switch
            // below never sees them. They are resolved (plug-in weights downloaded) only
            // once the model is known to take them, just before it loads.
            List<LoraSpec> loraSpecs;
            try
            {
                var withoutLora = new List<string>();
                loraSpecs = LoraCliFlags.Parse(args, withoutLora);
                args = withoutLora.ToArray();
            }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            // --qwen-image-variant (either spelling, like the server) is consumed here too, so the
            // switch below, which ignores what it does not know, never drops a joined spelling.
            QwenImageVariant? qwenImageVariant;
            try
            {
                var withoutVariant = new List<string>();
                qwenImageVariant = QwenImageVariantFlag.Take(args, withoutVariant);
                args = withoutVariant.ToArray();
            }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            // --chat-template-file, read and parsed before anything loads (as the server does),
            // and taken out of args for the same reason as --qwen-image-variant above.
            ChatTemplateFile chatTemplateFile = null;
            try
            {
                var withoutTemplate = new List<string>();
                string chatTemplatePath = ChatTemplateFile.TakePath(args, withoutTemplate);
                args = withoutTemplate.ToArray();
                if (chatTemplatePath != null)
                    chatTemplateFile = ChatTemplateFile.Load(chatTemplatePath);
            }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            // Pick up the KV cache dtype from the KV_CACHE_DTYPE environment variable
            // before parsing CLI args. The --kv-cache-dtype flag below overrides this.
            KvCacheDtypeConfig.ConfigureFromEnvironment();

            // Same contract for MoE CPU offload: TS_N_CPU_MOE / TS_CPU_MOE seed the
            // default, --n-cpu-moe / --cpu-moe below override it.
            MoeCpuOffloadConfig.ConfigureFromEnvironment();

            // --spec / --spec-draft / --spec-pmin / --draft-model become the
            // shared TS_SPEC_* settings before anything else runs, because the
            // request has to reach
            // the LOADER and not just the decode loop: glm-dsa pages its NextN
            // block into VRAM (a whole extra 256-expert layer) only when TS_SPEC
            // is already set, and sizes its graph cache from TS_SPEC_DRAFT. Parsing
            // these in the switch below would be too late to matter. Shared with
            // the server so the two hosts cannot drift on names or validation.
            bool specFlagsApplied = SpeculativeCliFlags.Apply(args);
            // --spec-type / --spec-draft / --spec-pmin alone tune a speculation nothing turned
            // on. Said once, in the server's words, instead of leaving only the engine's
            // "off (not requested)" plan line, which reads as the opposite of the command.
            if (SpeculativeCliFlags.DescribeInertTuning(
                    specFlagsApplied, SchedulerConfig.FromEnvironment().Speculation) is { } inertSpeculation)
            {
                _log.LogWarning(LogEventIds.HostConfiguration, "{Warning}", inertSpeculation);
            }

            string modelPath = null;
            string inputFile = null;
            string pdfPath = null;
            string outputFile = null;
            string imagePath = null;
            var imagePathList = new List<string>();   // every --image in order (multi-image edit)
            var imageMask = new ImageMaskCliOptions();
            var audioCli = new AudioCliOptions();   // --language, --voice, --lyrics, ... (audio models)
            bool keepSourceSize = false;   // Qwen-Image-2.1 edit: return the first --image's exact size
            int? referenceFloor = null;    // MiniMax-H3-Image edit: --reference-floor (the short side references are scaled up to)
            bool reuseReferenceKv = false; // MiniMax-H3-Image edit: --reuse-reference-kv (approximate, for speed)
            string audioPath = null;
            string videoPath = null;
            string mmProjPath = null;
            // -1: not given. Generation (one-shot, chat, JSONL rows) then runs until it ends or reaches the context window, as
            // the server's requests do; the diagnostic modes (--test, --bench-kvcache, --multi-turn-test, DiffusionGemma's block
            // count) keep their 100.
            int maxTokens = -1;
            bool runTest = false;
            string backendStr = null;   // no --backend: AutomaticBackend decides, after the arguments are read
            string testTemplatesDir = null;
            string inputJsonl = null;
            string multiTurnJsonl = null;
            bool enableThinking = false;
            string toolsFile = null;
            // Agent Skills. Parsed by the shared reader after the switch so this host and
            // the server accept exactly the same spellings; the locals below only exist
            // for the cases the switch itself has to consume.
            var skillsCliArgs = new List<string>();
            bool dumpPrompt = false;
            bool runBenchmark = false;
            int benchmarkPrefill = 32;
            int benchmarkDecode = 64;
            int benchmarkRuns = 1;
            bool benchmarkChunked = false;
            bool benchmarkFixedTokens = false;
            bool benchmarkRandomTokens = false;
            bool runChunkedPrefillCorrectness = false;
            int correctnessPrefill = 1500;
            int correctnessDecode = 8;
            bool runKvCacheBenchmark = false;
            int kvCacheBenchTurns = 4;
            bool runInteractive = false;
            bool noPrefixCache = false;
            // Vulkan GPU selection (multi-GPU hosts, e.g. an integrated Intel GPU
            // next to a discrete NVIDIA one). Plumbed through the env var that
            // GgmlNative reads when the ggml_vulkan backend initializes.
            int? gpuDeviceOverride = null;
            int? maxContextOverride = null;
            bool listGpus = false;
            var parallelismArgs = new List<string>();
            string systemPrompt = null;
            string contextCompactionFlag = null;
            // MCP servers: --mcp names catalog servers (repeatable), --mcp-config a file of them.
            var mcpCatalogFlags = new List<string>();
            string mcpConfigFlag = null;
            bool listMcp = false;
            int warmupInferenceRuns = 0;
            // DiffusionGemma sampler knobs (used only for the diffusion-gemma architecture).
            int diffusionSteps = 48;
            int diffusionSeed = 0;
            int imageWidth = 0, imageHeight = 0;   // explicit image/video output size (0 = the model's automatic size)
            int diffusionBlocks = 0;   // 0 => derive from --max-tokens and canvas_length
            // Image and video generation knobs.
            string editPrompt = null;
            float cfgScale = 0f;               // read only when --cfg is given (cfgScaleSet)
            bool cfgScaleSet = false;          // explicit --cfg (image/video generation passes 0 = auto otherwise)
            bool diffusionStepsSet = false;    // explicit --diffusion-steps (image edit passes 0 = auto otherwise)
            bool diffusionSeedSet = false;     // explicit --diffusion-seed (video draws a random seed otherwise)
            // Qwen-Image-2.1 companion files. The qwen_image DiT GGUF (passed via
            // --model) carries none of these, so the operator can point at them
            // explicitly instead of relying on a same-directory scan / env vars.
            string qwenImageVaePath = null;
            string qwenImageVlPath = null;
            string qwenImageMmprojPath = null;
            // --diffusion-products, the last one given: claimed for the process once the arguments are read.
            TensorSharp.Graph.DiffusionProductsPath? diffusionProductsFlag = null;
            // Wan text-to-video knobs.
            int videoFrames = 0;       // 0 = model default (33)
            int videoFps = 0;          // 0 = model default (16)
            float flowShift = 0f;      // 0 = auto (8.0 for 1.3B video; 3.0/5.0 otherwise)
            string videoSampler = null;   // null = unipc (the official Wan sampler)
            int cfgCacheStride = 0;       // 0/1 = off: every step runs both CFG passes
            string negativePrompt = null;
            string videoVaePath = null;
            string videoTextEncoderPath = null;
            string videoDit2Path = null;
            string videoAudioVaePath = null;
            string videoUpscalerPath = null;
            string videoDiffusionVaePath = null;
            string endImagePath = null;
            string videoMode = null;
            var refImagePaths = new List<string>();
            var refVideoPaths = new List<string>();
            var continuationVideoPaths = new List<string>();
            var refAudioPaths = new List<string>();
            var refVideoAudioPaths = new List<string>();
            bool videoAudioEnabled = true;
            // SpeculativeCliFlags.Apply already ran, so this captures both value
            // spellings as well as an env-only deployment before ModelBase.Create.
            string draftModelPath = ResolveConfiguredDraftModelPath();
            int specDraftMax = 0;
            float specDraftConfMin = -1f;

            var samplingConfig = SamplingConfig.Greedy;
            // Which sampling knobs the operator set explicitly. Model- and
            // mode-derived defaults must never overwrite these.
            var pinnedSampling = SamplingFields.None;

            for (int i = 0; i < args.Length; i++)
            {
                // Only inspect option boundaries: --system/--stop and other
                // value options consume their literal operands in this loop.
                if (TensorSharp.Distributed.ModelParallelismOptions.TryCollect(args, ref i, parallelismArgs))
                    continue;
                switch (args[i])
                {
                    case "--model": modelPath = args[++i]; break;
                    case "--input": inputFile = args[++i]; break;
                    case "--pdf": pdfPath = args[++i]; break;
                    case "--input-jsonl": inputJsonl = args[++i]; break;
                    case "--output": outputFile = args[++i]; break;
                    case "--image": imagePath = args[++i]; imagePathList.Add(imagePath); break;
                    case "--mask":
                    case "--mask-mode":
                    case "--mask-invert":
                    case "--mask-feather":
                    case "--mask-crop":
                    case "--mask-preserve-source-alpha":
                    case "--mask-foreground-matte":
                    case "--mask-crop-padding": imageMask.Read(args, ref i); break;
                    case "--keep-source-size": keepSourceSize = true; break;
                    case "--reference-floor": referenceFloor = ParseReferenceFloor(args[++i]); break;
                    case "--reuse-reference-kv": reuseReferenceKv = true; break;
                    case "--prompt": editPrompt = args[++i]; break;
                    case "--cfg": cfgScale = float.Parse(args[++i]); cfgScaleSet = true; break;
                    case "--qwen-image-vae": qwenImageVaePath = args[++i]; break;
                    case "--qwen-image-vl": qwenImageVlPath = args[++i]; break;
                    case "--qwen-image-mmproj": qwenImageMmprojPath = args[++i]; break;
                    case "--video-frames": videoFrames = int.Parse(args[++i]); break;
                    case "--fps": videoFps = int.Parse(args[++i]); break;
                    case "--flow-shift": flowShift = float.Parse(args[++i], CultureInfo.InvariantCulture); break;
                    case "--sampler": videoSampler = args[++i]; break;
                    case "--cfg-cache-stride": cfgCacheStride = int.Parse(args[++i]); break;
                    case "--negative-prompt": negativePrompt = args[++i]; break;
                    // Companion-network paths. The --wan-* spellings predate the second
                    // video model and stay accepted so existing configs keep working.
                    case "--video-vae": videoVaePath = args[++i]; break;
                    case "--video-text-encoder":
                        videoTextEncoderPath = args[++i]; break;
                    case "--video-dit2": videoDit2Path = args[++i]; break;
                    case "--audio-vae": videoAudioVaePath = args[++i]; break;
                    case "--video-upscaler": videoUpscalerPath = args[++i]; break;
                    case "--video-diffusion-vae": videoDiffusionVaePath = args[++i]; break;
                    case "--end-image": endImagePath = args[++i]; break;
                    case "--video-mode": videoMode = args[++i]; break;
                    case "--ref-image": refImagePaths.Add(args[++i]); break;
                    case "--ref-video": refVideoPaths.Add(args[++i]); break;
                    case "--continue-from-video": continuationVideoPaths.Add(args[++i]); break;
                    case "--ref-audio": refAudioPaths.Add(args[++i]); break;
                    case "--ref-video-audio": refVideoAudioPaths.Add(args[++i]); break;
                    case "--no-audio": videoAudioEnabled = false; break;
                    case "--audio": audioPath = args[++i]; break;
                    case "--language":
                    case "--translate":
                    case "--word-timestamps":
                    case "--voice":
                    case "--speed":
                    case "--lyrics":
                    case "--duration":
                    case "--bpm":
                    case "--key":
                    case "--time-signature":
                    case "--phonemes":
                    case "--no-audio-codes":
                    case "--tts":
                    case "--speech-out":
                    case "--speech-mode":
                    case "--speech-temperature": audioCli.Read(args, ref i); break;
                    case "--video": videoPath = args[++i]; break;
                    case "--mmproj": mmProjPath = args[++i]; break;
                    case "--draft-model": draftModelPath = args[++i]; break;
                    case "--max-tokens": maxTokens = int.Parse(args[++i]); break;
                    case "--test": runTest = true; break;
                    case "--backend": backendStr = args[++i].ToLowerInvariant(); break;
                    case "--gpu-device":
                    {
                        string gpuStr = args[++i];
                        if (!int.TryParse(gpuStr, NumberStyles.Integer, CultureInfo.InvariantCulture, out int gpuIndex) || gpuIndex < 0)
                            throw new ArgumentException($"Invalid value for --gpu-device: '{gpuStr}'. Expected a non-negative Vulkan device index (see --list-gpus).");
                        gpuDeviceOverride = gpuIndex;
                        break;
                    }
                    case "--list-gpus": listGpus = true; break;
                    case "--test-templates": testTemplatesDir = args[++i]; break;
                    case "--think": enableThinking = true; break;
                    case "--reasoning-effort":
                    {
                        string level = i + 1 < args.Length ? args[++i] : null;
                        if (!ReasoningEffort.TryNormalize(level, out string known) || known == null)
                            throw new ArgumentException(
                                $"Invalid value for --reasoning-effort: '{level}'. Expected low, medium, high or xhigh.");
                        CliReasoningEffort = known;
                        enableThinking = true;
                        break;
                    }
                    case "--tools": toolsFile = args[++i]; break;
                    // Agent Skills. The values are collected verbatim and handed to
                    // SkillHostOptions.Parse below, which owns the validation and the
                    // env-var layering for both hosts.
                    case "--skills-dir":
                    case "--skill":
                    case "--skills-max-rounds":
                    case "--skills-sandbox":
                        skillsCliArgs.Add(args[i]);
                        skillsCliArgs.Add(args[++i]);
                        break;
                    case "--list-skills":
                    case "--no-skills":
                    case "--skills-no-discovery":
                    case "--skills-allow-exec":
                    case "--skills-allow-network":
                        skillsCliArgs.Add(args[i]);
                        break;
                    case "--dump-prompt": dumpPrompt = true; break;
                    case "--multi-turn-jsonl": multiTurnJsonl = args[++i]; break;
                    case "--benchmark": runBenchmark = true; break;
                    case "--bench-prefill": benchmarkPrefill = int.Parse(args[++i]); break;
                    case "--bench-decode": benchmarkDecode = int.Parse(args[++i]); break;
                    case "--bench-runs": benchmarkRuns = int.Parse(args[++i]); break;
                    case "--bench-chunked": benchmarkChunked = true; break;
                    case "--bench-fixed-tokens": benchmarkFixedTokens = true; break;
                    case "--bench-random-tokens": benchmarkRandomTokens = true; break;
                    case "--test-chunked-prefill": runChunkedPrefillCorrectness = true; break;
                    case "--correct-prefill": correctnessPrefill = int.Parse(args[++i]); break;
                    case "--correct-decode": correctnessDecode = int.Parse(args[++i]); break;
                    case "--bench-kvcache": runKvCacheBenchmark = true; break;
                    case "--bench-kv-turns": kvCacheBenchTurns = int.Parse(args[++i]); break;
                    case "--continuous-batching":
                        // Paged-attention continuous batching path, gated by
                        // TS_SCHED_DISABLE_BATCHED (the scheduler falls through to
                        // the per-seq KV-swap path when set). On by default; this
                        // flag is idempotent with the default and kept for explicit
                        // operator intent or for overriding a previous
                        // --no-continuous-batching.
                        Environment.SetEnvironmentVariable("TS_SCHED_DISABLE_BATCHED", "0");
                        break;
                    case "--no-continuous-batching":
                        Environment.SetEnvironmentVariable("TS_SCHED_DISABLE_BATCHED", "1");
                        break;
                    case "--no-prefix-cache":
                        // Spelled the same as the server's, because a config file's keys
                        // ARE flags and the same file is expected to drive either host.
                        noPrefixCache = true;
                        Environment.SetEnvironmentVariable("TS_SCHED_PREFIX_CACHE", "0");
                        break;
                    case "--warmup-runs": warmupInferenceRuns = int.Parse(args[++i]); break;
                    case "--diffusion-steps": diffusionSteps = int.Parse(args[++i]); diffusionStepsSet = true; break;
                    case "--diffusion-seed": diffusionSeed = int.Parse(args[++i]); diffusionSeedSet = true; break;
                    case "--width": imageWidth = int.Parse(args[++i]); break;
                    case "--height": imageHeight = int.Parse(args[++i]); break;
                    case "--diffusion-blocks": diffusionBlocks = int.Parse(args[++i]); break;
                    case TensorSharp.Graph.PromptAttentionConfig.Flag:
                        {
                            // Read by the CUDA executor when the model loads, as the server's ApplyPromptAttentionCliFlag.
                            string promptAttentionStr = args[++i];
                            if (!TensorSharp.Graph.PromptAttentionConfig.TryParse(promptAttentionStr, out var promptAttention))
                                throw new ArgumentException(TensorSharp.Graph.PromptAttentionConfig.InvalidValueMessage(
                                    TensorSharp.Graph.PromptAttentionConfig.Flag, promptAttentionStr));
                            Environment.SetEnvironmentVariable(TensorSharp.Graph.PromptAttentionConfig.EnvironmentVariable,
                                TensorSharp.Graph.PromptAttentionConfig.Name(promptAttention));
                            break;
                        }
                    case TensorSharp.Graph.DiffusionProductsConfig.Flag:
                        {
                            // Read by the native CUDA products (getenv), as the server's ApplyDiffusionProductsCliFlag: published
                            // in the C runtime's table too, which Environment.SetEnvironmentVariable does not reach on Unix.
                            string productsStr = args[++i];
                            if (!TensorSharp.Graph.DiffusionProductsConfig.TryParse(productsStr, out var products))
                                throw new ArgumentException(TensorSharp.Graph.DiffusionProductsConfig.InvalidValueMessage(
                                    TensorSharp.Graph.DiffusionProductsConfig.Flag, productsStr));
                            TensorSharp.Runtime.NativeEnvironment.Set(TensorSharp.Graph.DiffusionProductsConfig.EnvironmentVariable,
                                TensorSharp.Graph.DiffusionProductsConfig.Name(products));
                            diffusionProductsFlag = products;
                            break;
                        }
                    case PromptProductsConfig.Flag:
                        {
                            string value = args[++i];
                            if (!PromptProductsConfig.TryParse(value, out PromptProducts products))
                                throw new ArgumentException(PromptProductsConfig.Refusal(value));
                            PromptProductsConfig.Set(products);
                            break;
                        }
                    case Nvfp4PromptActivationsConfig.OptionName:
                        {
                            string value = args[++i];
                            if (!Nvfp4PromptActivationsConfig.TryParse(value, out Nvfp4PromptActivations activations))
                                throw new ArgumentException(Nvfp4PromptActivationsConfig.Refusal(value));
                            Nvfp4PromptActivationsConfig.Set(activations);
                            break;
                        }
                    case TensorSharp.Models.ContextWindowOption.Flag:
                        {
                            // Published as MAX_CONTEXT, the variable every loader reads, once the line is parsed (the
                            // last one wins, a --config file's tokens coming first).
                            string contextStr = args[++i];
                            if (!TensorSharp.Models.ContextWindowOption.TryParse(contextStr, out int contextTokens))
                                throw new ArgumentException(TensorSharp.Models.ContextWindowOption.InvalidValueMessage(contextStr));
                            maxContextOverride = contextTokens;
                            break;
                        }
                    case "--kv-cache-dtype":
                        {
                            string kvDtypeStr = args[++i];
                            if (!KvCacheDtypeConfig.TryParse(kvDtypeStr, out KvCacheDtype kvDtype))
                                throw new ArgumentException($"Unknown --kv-cache-dtype value '{kvDtypeStr}'. Valid: f32, f16, q8_0, q4_0.");
                            KvCacheDtypeConfig.Set(kvDtype);
                            break;
                        }
                    case "-ncmoe":
                    case "--n-cpu-moe":
                        {
                            string ncmoeStr = args[++i];
                            if (!MoeCpuOffloadConfig.TryParse(ncmoeStr, out int ncmoeLayers, out bool ncmoeAll))
                                throw new ArgumentException($"Invalid --n-cpu-moe value '{ncmoeStr}'. Expected a non-negative integer or 'all'.");
                            if (ncmoeAll) MoeCpuOffloadConfig.SetAllLayers();
                            else MoeCpuOffloadConfig.SetLayers(ncmoeLayers);
                            break;
                        }
                    case "-cmoe":
                    case "--cpu-moe":
                        MoeCpuOffloadConfig.SetAllLayers();
                        break;
                    case "--cpu-moe-threads":
                        MoeCpuOffloadConfig.SetCpuThreads(int.Parse(args[++i], CultureInfo.InvariantCulture));
                        break;
                    case "-i":
                    case "--interactive":
                    case "--chat":
                        runInteractive = true;
                        break;
                    case "--system": systemPrompt = args[++i]; break;
                    case TensorSharp.Server.ContextCompactionOptions.Flag: contextCompactionFlag = args[++i]; break;
                    case TensorSharp.AgentHost.Mcp.McpCatalog.Flag: mcpCatalogFlags.Add(args[++i]); break;
                    case TensorSharp.AgentHost.Mcp.McpConfig.Flag: mcpConfigFlag = args[++i]; break;
                    case "--list-mcp": listMcp = true; break;
                    case "--system-file":
                        {
                            string spPath = args[++i];
                            if (!File.Exists(spPath))
                                throw new FileNotFoundException($"System prompt file not found: {spPath}", spPath);
                            systemPrompt = File.ReadAllText(spPath);
                        }
                        break;
                    default:
                        // The sampling flags, spelled as the server spells them (see
                        // TryParseSamplingFlag). Anything else still falls through
                        // unrecognised, as it always has.
                        TryParseSamplingFlag(args, ref i, samplingConfig, ref pinnedSampling);
                        break;
                }
            }

            // No --backend: the server's rule (AutomaticBackend) - ggml_metal on macOS, ggml_cuda where this build has CUDA and
            // the driver reports a usable device, else ggml_cpu. Said through the CLI's log (the console's stderr and the log
            // file), with the warning when a GPU was found but cannot be used, and the hint when a Vulkan device is not chosen
            // automatically.
            if (backendStr == null && !listGpus)
            {
                TensorSharp.Models.AutomaticBackendChoice automatic = TensorSharp.Models.AutomaticBackend.ForThisMachine;
                backendStr = automatic.Backend;
                _log.LogInformation(LogEventIds.HostConfiguration, "Backend: {Backend}", automatic.Describe());
                if (automatic.Warning != null)
                    _log.LogWarning(LogEventIds.HostConfiguration, "{Warning}", automatic.Warning);
                if (automatic.Hint != null)
                    _log.LogInformation(LogEventIds.HostConfiguration, "{Hint}", automatic.Hint);
            }

            // The placement is resolved once (flags, then the environment, then the defaults) and handed to the loader
            // (D04): it is not published into the environment for other modules to read back.
            var parallelism = TensorSharp.Distributed.ModelParallelismOptions.Parse(parallelismArgs.ToArray());
            int tpDegree = parallelism.TpDegree;
            imageMask.Validate(imagePathList.Count);
            ValidateKeepSourceSize(keepSourceSize, imagePathList.Count, imageWidth, imageHeight);
            if (referenceFloor != null && imagePathList.Count == 0)
                throw new ArgumentException("--reference-floor requires --image; it sets the size of the reference pictures' copies.");
            if (reuseReferenceKv && imagePathList.Count == 0)
                throw new ArgumentException("--reuse-reference-kv requires --image; it keeps an edit's reference pictures.");

            // `--mmproj none` is the server's spelling for "no projector", and a config
            // file's keys ARE flags: without this the CLI handed "none" to LoadProjectors
            // as a file name. It also turns off the companion-file lookup below, so a
            // command line can override a config that names a projector.
            bool mmProjDisabled = IsProjectorDisabled(mmProjPath);
            if (mmProjDisabled)
                mmProjPath = null;

            if (listGpus)
            {
                ListVulkanGpus();
                return;
            }

            // What a chat that outgrows the window does (summarize or drop), refused by name before a model loads.
            TensorSharp.Server.ContextCompactionOptions contextCompaction;
            try { contextCompaction = TensorSharp.Server.ContextCompactionOptions.FromEnvironment(contextCompactionFlag); }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            // An unknown TS_PROMPT_ATTENTION (--prompt-attention above sets a known one) is refused before a model loads,
            // as the server refuses it, rather than when the CUDA executor reads it.
            try { TensorSharp.Graph.PromptAttentionConfig.FromEnvironment(); }
            catch (ArgumentException ex)
            {
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }
            // Likewise TS_DIFFUSION_PRODUCTS (--diffusion-products), and an int8 route asked of a backend without one. The
            // flag's choice is the process's (the native products latch it at their first product, D04): claimed here, so a
            // load that finds another value says who chose this one.
            try
            {
                if (diffusionProductsFlag is { } claimedProducts)
                    TensorSharp.Graph.DiffusionProductsConfig.Claim(claimedProducts, "TensorSharp.Cli's " +
                        TensorSharp.Graph.DiffusionProductsConfig.Flag);
                string ignored = TensorSharp.Graph.DiffusionProductsConfig.IgnoredOn(
                    TensorSharp.Graph.DiffusionProductsConfig.FromEnvironment(), backendStr);
                if (ignored != null) Console.Error.WriteLine(ignored);
            }
            catch (Exception ex) when (ex is ArgumentException or ProcessSettingConflictException)
            {
                Console.Error.WriteLine("Configuration error: " + ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            // Agent Skills, resolved before the model is touched so `--list-skills`
            // works with no `--model` at all and a mistyped `--skills-dir` fails here
            // rather than after a multi-gigabyte load.
            SkillHostOptions skillOptions;
            try
            {
                skillOptions = SkillHostOptions.Parse(skillsCliArgs)
                    .ApplyEnvironmentAndDefaults(AppContext.BaseDirectory);
                if (skillOptions.Enabled)
                {
                    bool onlyDefaultRoot = skillOptions.Roots.Count == 1
                        && string.Equals(
                            skillOptions.Roots[0],
                            Path.Combine(AppContext.BaseDirectory, SkillHostOptions.DefaultDirectoryName),
                            StringComparison.Ordinal);
                    skillOptions.ValidateRoots(createDefault: onlyDefaultRoot);
                }
            }
            catch (ArgumentException ex)
            {
                _log.LogError(LogEventIds.CliFailed, "cli.skills.invalid {Error}", ex.Message);
                Console.Error.WriteLine(ex.Message);
                return;
            }

            SkillRegistry skillRegistry = skillOptions.Enabled
                ? new SkillRegistry(skillOptions.ToRegistryOptions(), _log)
                : null;

            if (skillOptions.ListOnly)
            {
                ListSkills(skillRegistry);
                return;
            }

            if (listMcp)
            {
                ListMcpCatalog();
                return;
            }

            // The MCP servers asked for, read and checked before the model loads, so a typo or a
            // missing token stops the run at once rather than after a long load.
            // --mcp names catalog servers and the user's own (~/.tensorsharp/mcp-servers.json, which /mcp add
            // and the server's Web UI write); an edited catalog server starts as edited.
            TensorSharp.AgentHost.Mcp.McpConfig mcpConfig;
            TensorSharp.AgentHost.Mcp.McpConfig mcpConfigFile;
            var mcpUserServers = TensorSharp.AgentHost.Mcp.McpUserServers.Load(TensorSharp.AgentHost.Mcp.McpUserServers.DefaultPath);
            try
            {
                mcpConfigFile = TensorSharp.AgentHost.Mcp.McpConfig.Resolve(mcpConfigFlag,
                    Environment.GetEnvironmentVariable(TensorSharp.AgentHost.Mcp.McpConfig.EnvVar));
                if (mcpConfigFile?.FilePath is { } mcpFile)
                    TensorSharp.AgentHost.Computer.HostPlaces.Own.AddFolder(mcpFile);
                mcpConfig = TensorSharp.AgentHost.Mcp.McpCatalog.Combine(mcpConfigFile,
                    TensorSharp.AgentHost.Mcp.McpServerRegistry.ParseSelection(mcpCatalogFlags.Count > 0
                        ? string.Join(",", mcpCatalogFlags)
                        : Environment.GetEnvironmentVariable(TensorSharp.AgentHost.Mcp.McpCatalog.EnvVar), mcpUserServers),
                    Environment.CurrentDirectory);
            }
            catch (ArgumentException ex)
            {
                _log.LogError(LogEventIds.CliFailed, "cli.mcp.invalid {Error}", ex.Message);
                Console.Error.WriteLine(ex.Message);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            // Code execution (--code-exec). The CLI is ONE session for the life of the
            // process, so it gets exactly one workspace: files a program writes and
            // packages it installs stay available to the next call and to a skill's
            // scripts, and the whole thing is released when the process exits. Orphans
            // from a previous run are swept first — a crashed run leaves a directory
            // nothing can reach again.
            ICodeRunner codeRunner = null;
            SessionWorkspace codeWorkspace = null;
            CodeArtifactStore codeArtifacts = null;
            if (codeExecOptions.Enabled)
            {
                if (codeExecOptions.Unconfined)
                {
                    Console.Error.WriteLine(
                        $"{CodeExecOptions.UnconfinedFlag} is set: model-authored commands may fall back to "
                        + "this process's filesystem and network privileges when confinement is unavailable "
                        + "(every run on Windows). Do not use it for a "
                        + "session or machine you do not trust.");
                }
                if (codeExecOptions.AllowNetwork)
                {
                    Console.Error.WriteLine(
                        $"{CodeExecOptions.AllowNetworkFlag} is set: model-authored commands have "
                        + "unrestricted IP network access, including LAN/loopback services and listening "
                        + "sockets, and can send any data the sandbox lets them read. Package/install-domain "
                        + "allow-lists constrain only the host installer, not direct downloads by a command. "
                        + "On macOS, a deliberately detached child may outlive its request; tool results report that gap.");
                }
                codeExecOptions.ScratchDirectory ??= Path.Combine(AppContext.BaseDirectory, "code-scratch");
                codeArtifacts = new CodeArtifactStore(
                    codeExecOptions.ArtifactDirectory
                        ?? Path.Combine(AppContext.BaseDirectory, "code-artifacts"),
                    new CodeArtifactLimits());
                _codeWorkspaces = new SessionWorkspaceManager(codeExecOptions.ScratchDirectory, _log);
                _codeWorkspaces.SweepOrphans();
                codeWorkspace = _codeWorkspaces.GetOrCreate(
                    "cli-" + Environment.ProcessId.ToString(CultureInfo.InvariantCulture));
                _codeWorkspace = codeWorkspace;

                // ArtifactUriPrefix stays null here on purpose: a server hands back a
                // URL, but there is nothing serving one in a terminal, so the pointer a
                // program's output gets is its absolute path on disk — which is what a
                // CLI user can actually open.
                var runner = new ShellRunner(codeExecOptions, _log, codeArtifacts);
                codeRunner = new CodeRunnerAdapter(runner, codeExecOptions);

                if (!runner.CanRun)
                {
                    Console.Error.WriteLine(
                        SkillToolNames.Shell + " is not available: " + runner.UnavailableReason);
                    codeRunner = null;
                }
                else
                {
                    _log.LogInformation(LogEventIds.HostConfiguration,
                        "cli.codeexec.ready shell={Shell} sandbox={Sandbox} install={AllowInstall} network={AllowNetwork} tools={Tools} workspace={Workspace}",
                        runner.Shell?.Name ?? "none", runner.Sandbox?.Name ?? "none",
                        codeExecOptions.AllowInstall, codeExecOptions.AllowNetwork,
                        string.Join(",", CodeEnvironment.AvailableTools), codeWorkspace.Root);
                }
            }

            List<Skill> selectedSkills = new List<Skill>();
            if (skillRegistry != null && skillOptions.Selected.Count > 0)
            {
                selectedSkills = new List<Skill>(
                    skillRegistry.Resolve(skillOptions.Selected, out var unknownSkills));
                if (unknownSkills.Count > 0)
                {
                    _log.LogError(LogEventIds.CliFailed,
                        "cli.skills.unknown name={SkillName}", unknownSkills[0]);
                    Console.Error.WriteLine(
                        $"No skill called '{unknownSkills[0]}' was found in {string.Join(", ", skillRegistry.Roots)}.");
                    Console.Error.WriteLine("Run with --list-skills to see what is available.");
                    return;
                }
            }

            List<ToolFunction> tools = null;
            if (toolsFile != null)
            {
                if (!File.Exists(toolsFile))
                {
                    _log.LogError(LogEventIds.CliFailed, "Tools file not found: {ToolsFile}", toolsFile);
                    return;
                }
                try
                {
                    tools = ToolFunction.ParseList(File.ReadAllText(toolsFile));
                }
                catch (JsonException ex)
                {
                    _log.LogError(LogEventIds.CliFailed,
                        "Tools file {ToolsFile} is not a usable tool definition list: {Error}", toolsFile, ex.Message);
                    return;
                }
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "Loaded {ToolCount} tool definition(s) from {ToolsFile}", tools.Count, toolsFile);
            }

            // Agent Skills. The plan is finalised here, before the model loads, because
            // that is where the registry already is; the CONTEXT budget it needs is
            // filled in after the load (see skillPlan below), since MaxContextLength is
            // not known until then.
            SkillPlan skillPlan = null;
            SkillToolContext skillToolContext = null;
            bool skillScriptsAllowed = skillOptions.AllowScripts;

            if (testTemplatesDir != null)
            {
                TestChatTemplates(testTemplatesDir);
                return;
            }

            if (modelPath == null)
            {
                string binDir = AppContext.BaseDirectory;
                string[] candidates = {
                    Path.Combine(binDir, "Qwen3.5-9B-Q8_0.gguf"),
                };
                modelPath = candidates.FirstOrDefault(File.Exists);
            }

            if (modelPath == null || (!File.Exists(modelPath) && !Directory.Exists(modelPath)))
            {
                _log.LogError(LogEventIds.CliFailed,
                "Model file not found: {ModelPath}", modelPath ?? "(none)");
                // This used to print usage and exit 0, so a script could not tell a
                // missing model from a finished run.
                Console.Error.WriteLine(ModelLoadRefusal.FormatErrorLine(
                    $"model file not found: {modelPath ?? "(no --model given)"}. " +
                    "Usage: TensorSharp.Cli --model <path> [options]; --help lists every option."));
                Environment.ExitCode = HostExitCodes.ModelLoadRefused;
                return;
            }
            if (Directory.Exists(modelPath))
                modelPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(modelPath));

            BackendType backend = backendStr switch
            {
                "mlx" or "mlx_metal" or "mlx-metal" => BackendType.Mlx,
                "cpu" => BackendType.Cpu,
                "cuda" or "direct_cuda" or "direct-cuda" => BackendType.Cuda,
                "ggml_cpu" => BackendType.GgmlCpu,
                "ggml_metal" => BackendType.GgmlMetal,
                "ggml_cuda" or "ggml-cuda" => BackendType.GgmlCuda,
                "ggml_vulkan" or "ggml-vulkan" => BackendType.GgmlVulkan,
                _ => throw new ArgumentException($"Unknown backend '{backendStr}'. Use: cpu, cuda, mlx, ggml_cpu, ggml_metal, ggml_cuda, ggml_vulkan"),
            };

            // Draft-head compatibility depends on the loaded architecture and weights.
            // The model loader reports its specific limitation; TP alone does not
            // imply that a learned drafter (for example DSpark) is unavailable.

            if (maxContextOverride.HasValue)
            {
                // The flag wins over an inherited MAX_CONTEXT; the loaders read the variable (ContextWindowOption).
                Environment.SetEnvironmentVariable(TensorSharp.Models.ContextWindowOption.EnvironmentVariable,
                    TensorSharp.Models.ContextWindowOption.Format(maxContextOverride.Value));
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "Context window configured via CLI: {Flag} {Tokens}", TensorSharp.Models.ContextWindowOption.Flag,
                    maxContextOverride.Value);
            }

            if (gpuDeviceOverride.HasValue)
            {
                if (backend == BackendType.GgmlVulkan)
                {
                    // GgmlNative reads this env var (managed-side) when the Vulkan
                    // backend initializes and pushes the index down to the native
                    // bridge before ggml_backend_vk_init runs.
                    Environment.SetEnvironmentVariable(
                        TensorSharp.GGML.GgmlBasicOps.VulkanDeviceEnvVar,
                        gpuDeviceOverride.Value.ToString(CultureInfo.InvariantCulture));
                    _log.LogInformation(LogEventIds.HostConfiguration,
                        "Vulkan GPU selected via CLI: --gpu-device {DeviceIndex}", gpuDeviceOverride.Value);
                }
                else
                {
                    _log.LogWarning(LogEventIds.HostConfiguration,
                        "--gpu-device applies to the ggml_vulkan backend only; ignored for backend {Backend}", backend);
                }
            }

            // What a diffusion model is loaded with besides its weights and placement (D04: model-instance scope), resolved
            // once like the placement: each flag, else its variable, else the default. It is handed to the loader, not
            // published into the environment for the model to read back.
            TensorSharp.Models.DiffusionLoadOptions diffusionOptions = TensorSharp.Models.DiffusionLoadOptions.FromEnvironment();
            // Qwen-Image-2.1: the operator can name the companion files that QwenImage21DiffusionModel otherwise resolves
            // from a same-directory scan, validated here so a typo fails fast instead of silently falling back to the scan.
            // Video generation: the same for the video models' companions.
            diffusionOptions = diffusionOptions with
            {
                QwenImageVae = QwenImageCompanionOverride("--qwen-image-vae", qwenImageVaePath) ?? diffusionOptions.QwenImageVae,
                QwenImageTextEncoder = QwenImageCompanionOverride("--qwen-image-vl", qwenImageVlPath) ?? diffusionOptions.QwenImageTextEncoder,
                QwenImageMmproj = QwenImageCompanionOverride("--qwen-image-mmproj", qwenImageMmprojPath) ?? diffusionOptions.QwenImageMmproj,
                VideoVae = VideoCompanionOverride("--video-vae", videoVaePath) ?? diffusionOptions.VideoVae,
                VideoTextEncoder = VideoCompanionOverride("--video-text-encoder", videoTextEncoderPath) ?? diffusionOptions.VideoTextEncoder,
                VideoDit2 = VideoCompanionOverride("--video-dit2", videoDit2Path) ?? diffusionOptions.VideoDit2,
                VideoAudioVae = VideoCompanionOverride("--audio-vae", videoAudioVaePath) ?? diffusionOptions.VideoAudioVae,
                VideoUpscaler = VideoCompanionOverride("--video-upscaler", videoUpscalerPath) ?? diffusionOptions.VideoUpscaler,
                VideoDiffusionVae = VideoCompanionOverride("--video-diffusion-vae", videoDiffusionVaePath) ?? diffusionOptions.VideoDiffusionVae,
            };

            // --qwen-image-variant declares which Qwen-Image-2.1 checkpoint the GGUF holds
            // (Turbo samples its own 8-step schedule); QwenImage21DiffusionModel takes it at load.
            if (qwenImageVariant is { } variant)
            {
                diffusionOptions = diffusionOptions with { QwenImageVariant = QwenImageVariantFlag.Name(variant) };
                _log.LogInformation(LogEventIds.HostConfiguration, "Qwen-Image-2.1 variant declared: {Variant}",
                    QwenImageVariantFlag.Name(variant));
            }

            // LoRA plug-ins apply to the models that take them (Qwen-Image-2.1, MiniMax-H3
            // FL2VA), each only its own family's. The shared preflight probes the file's
            // architecture first, so a text model, a foreign plug-in or a sampling flag a
            // MiniMax-H3 plug-in's recipe contradicts is refused before a plug-in downloads
            // its weights or the model loads, and nothing is applied silently. TS_LORAS counts
            // only when the command line names no plug-in (the load options' list is replaced
            // below); its entries the model will skip are named in a warning. The variant
            // declaration is checked against the same probe: it means nothing to another model.
            string declaredVariant = diffusionOptions.QwenImageVariant;
            string inheritedLoras = Environment.GetEnvironmentVariable(LoraCliFlags.EnvironmentVariable);
            if (loraSpecs.Count > 0 || !string.IsNullOrWhiteSpace(declaredVariant) || !string.IsNullOrWhiteSpace(inheritedLoras))
            {
                TensorSharp.Models.LoraHostVerdict loraVerdict;
                try
                {
                    var envLoraSpecs = loraSpecs.Count == 0 ? LoraCliFlags.FromJson(inheritedLoras) : new List<LoraSpec>();
                    loraVerdict = TensorSharp.Models.LoraHostPreflight.Check(new TensorSharp.Models.LoraHostRequest(
                        TensorSharp.Models.LoraHost.Cli, loraSpecs, envLoraSpecs, modelPath,
                        TensorSharp.Models.LoraHostPreflight.CliSampling(diffusionStepsSet ? diffusionSteps : 0, flowShift,
                            cfgScaleSet ? cfgScale : 0f, videoSampler)));
                }
                catch (Exception ex) when (ex is ArgumentException or IOException)
                {
                    // A plug-in the model does not take, a contradicted recipe, a missing file.
                    Console.Error.WriteLine("Configuration error: " + ex.Message);
                    Environment.ExitCode = HostExitCodes.ConfigurationError;
                    return;
                }
                foreach (string warning in loraVerdict.EnvWarnings)
                    _log.LogWarning(LogEventIds.HostConfiguration, "{Warning}", warning);

                string loraArchitecture = loraVerdict.Architecture?.Id;
                if (loraArchitecture != null && loraArchitecture != "qwen_image")
                {
                    if (qwenImageVariant != null)
                    {
                        Console.Error.WriteLine($"Configuration error: {QwenImageVariantFlag.Flag} applies to Qwen-Image-2.1 models only; " +
                            $"'{Path.GetFileName(modelPath)}' ({loraArchitecture}) is not one.");
                        Environment.ExitCode = HostExitCodes.ConfigurationError;
                        return;
                    }
                    if (!string.IsNullOrWhiteSpace(declaredVariant))
                        _log.LogWarning(LogEventIds.HostConfiguration,
                            "{EnvVar} ({Variant}) declares a Qwen-Image-2.1 checkpoint, but {Model} ({Architecture}) is not one; it ignores it.",
                            QwenImageVariantFlag.EnvironmentVariable, declaredVariant.Trim(), Path.GetFileName(modelPath), loraArchitecture);
                }
                if (loraSpecs.Count > 0)
                {
                    try
                    {
                        loraSpecs = LoraCliFlags.Resolve(loraSpecs);
                    }
                    catch (Exception ex) when (ex is ArgumentException or IOException)
                    {
                        // A missing file, a malformed plug-in, a failed or mismatched download.
                        Console.Error.WriteLine("Configuration error: " + ex.Message);
                        Environment.ExitCode = HostExitCodes.ConfigurationError;
                        return;
                    }
                    diffusionOptions = diffusionOptions.WithLoras(loraSpecs);
                    _log.LogInformation(LogEventIds.HostConfiguration, "LoRA plug-ins: {Loras}", LoraCliFlags.Describe(loraSpecs));
                }
            }

            if (MoeCpuOffloadConfig.IsEnabled)
            {
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "MoE CPU offload active: routed experts of {Layers} stay in system RAM and run on the host ({Threads} threads)",
                    MoeCpuOffloadConfig.Describe(),
                    MoeCpuOffloadConfig.CpuThreads > 0
                        ? MoeCpuOffloadConfig.CpuThreads.ToString(CultureInfo.InvariantCulture)
                        : "auto");
            }

            string requestedDtype = KvCacheDtypeConfig.IsExplicitlySet
                ? KvCacheDtypeConfig.Current.ToShortString()
                : "auto";
            _log.LogInformation(LogEventIds.ModelLoadStarted,
                "Loading model {ModelFile} on backend {Backend} kvCacheDtype={KvCacheDtype} (path={ModelPath})",
                Path.GetFileName(modelPath), backend, requestedDtype, modelPath);
            var modelLoadSw = Stopwatch.StartNew();

            ITensorParallelGroup tpGroup = null;
            ModelBase createdModel;
            try
            {
                if (parallelism.Distributed is { } distributed)
                {
                    if (parallelism.IsDistributedPipeline)
                        ModelBase.ValidateDistributedLayerSplit(modelPath, backend);
                    else
                        ModelBase.ValidateDistributedTensorParallelism(modelPath, backend);
                    if (backend is not (BackendType.Cuda or BackendType.GgmlCuda or BackendType.GgmlVulkan))
                        throw new ArgumentException("Distributed --tp requires cuda, ggml_cuda, or ggml_vulkan.");
                    var peerEndpoints = distributed.PeerEndpoints;
                    int tpNodeId = distributed.NodeId;
                    int localDegree = distributed.LocalDegree;
                    // The on-node group has to match the backend: direct CUDA drives
                    // CudaAllocators, the ggml backends drive per-rank ggml backends.
                    if (parallelism.IsDistributedPipeline)
                    {
                        // This node's --layer-split stages of --tp GPUs each; the nodes exchange shapes and capacities.
                        ITensorParallelGroup local = ModelBase.CreateLocalStageGroup(backend, parallelism.LayerSplitDegree, parallelism.TpDegree);
                        tpGroup = new TensorSharp.Distributed.DistributedLayerSplitGroup(local, tpNodeId, peerEndpoints,
                            parallelism.TpDegree, ModelBase.MeasureStageCapacity(local, backend, parallelism.TpDegree));
                    }
                    else tpGroup = backend is BackendType.GgmlCuda or BackendType.GgmlVulkan
                        ? new TensorSharp.Distributed.DistributedTensorParallelGroup(
                            ModelBase.CreateGgmlLocalTpGroup(backend, localDegree), tpNodeId, peerEndpoints)
                        : new TensorSharp.Distributed.DistributedTensorParallelGroup(localDegree, tpNodeId, peerEndpoints);
                    tpDegree = parallelism.IsDistributedPipeline ? 1 : localDegree;
                }

                // The speculation the engine will run (--spec, --spec-type, --draft-model, then the environment), handed to the
                // loader too: a checkpoint's own drafter (a NextN / MTP block) loads only when it drafts with it (D25).
                createdModel = ModelBase.Create(modelPath, backend,
                    parallelism.Placement with { TpDegree = tpDegree, LayerSplitDegree = parallelism.LayerSplitDegree },
                    tpGroup, draftModelPath, diffusionOptions, SpeculativeDecodingOptions.Resolve(specDraftMax, specDraftConfMin));
            }
            catch (Exception ex) when (ModelLoadRefusal.TryDescribe(ex, out string loadRefusal))
            {
                // A refused load (not enough VRAM, an unsupported KV dtype or --tp layout,
                // a missing or invalid file) is the operator's to fix: one line and
                // HostExitCodes.ModelLoadRefused rather than an unhandled exception and
                // abort(). The stack trace stays available at --log-level debug. Main's
                // normal exit path then shuts the ggml backend down.
                _log.LogError(LogEventIds.ModelLoadFailed,
                    "Model load refused: {ModelFile} on backend {Backend}: {Reason}",
                    Path.GetFileName(modelPath), backend, loadRefusal);
                _log.LogDebug(LogEventIds.ModelLoadFailed, ex, "Model load refused: {ModelFile}", Path.GetFileName(modelPath));
                tpGroup?.Dispose();
                Console.Error.WriteLine(ModelLoadRefusal.FormatErrorLine(loadRefusal));
                Environment.ExitCode = HostExitCodes.ModelLoadRefused;
                return;
            }
            using var model = createdModel;
            if (chatTemplateFile != null)
            {
                string shipped = model.Config.ChatTemplate;
                model.Config.ChatTemplate = chatTemplateFile.Template;
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "Chat template: {TemplateFile} ({TemplateChars} chars) replaces {Shipped}. " +
                    "Output parsing and BOS handling stay the {Architecture} family's.",
                    chatTemplateFile.Path, chatTemplateFile.Template.Length,
                    string.IsNullOrEmpty(shipped) ? "the built-in renderer (the GGUF ships no template)" : $"the GGUF's template ({shipped.Length} chars)",
                    model.Config.Architecture ?? "unknown");
            }
            imageMask.ValidateModel(model is TensorSharp.Models.QwenImage.IImageGenerationModel { SupportsEditMask: true });
            if (keepSourceSize && model is not TensorSharp.Models.QwenImage.IImageGenerationModel { SupportsImageEdit: true })
                throw new ArgumentException("--keep-source-size requires an image model that edits (Qwen-Image-2.1, MiniMax-H3-Image).");
            ValidateReferenceFloor(referenceFloor, model as TensorSharp.Models.QwenImage.IImageGenerationModel);
            ValidateReuseReferenceKv(reuseReferenceKv, model as TensorSharp.Models.QwenImage.IImageGenerationModel);

            // Speculator weights that ship as their own file (Gemma 4's
            // gemma4-assistant draft head, named with --draft-model) attach
            // to the target here, through the same loader the server uses. A
            // drafter is an optimization: failing to attach one warns and falls
            // back to plain decoding rather than failing the run.
            if (!SpeculativeDraftHeadLoader.TryAttachConfiguredDraftHead(model, out string draftHeadError))
            {
                _log.LogWarning(LogEventIds.HostConfiguration,
                    "{Error} Speculative decoding will serve standard decoding instead.", draftHeadError);
            }

            modelLoadSw.Stop();
            _log.LogInformation(LogEventIds.ModelLoadCompleted,
                "Loaded model {ModelFile} architecture={Architecture} contextLength={ContextLength} kvCacheDtype={KvCacheDtype} elapsedMs={ElapsedMs:F1}",
                Path.GetFileName(modelPath), model.Config.Architecture ?? "(unknown)",
                model.MaxContextLength, model.KvCacheDtype.ToShortString(),
                modelLoadSw.Elapsed.TotalMilliseconds);
            // GPU memory gauges (with telemetry on) read the loaded model's allocator; the
            // server does this in ModelLifecycleService. Track never throws.
            TensorSharp.Models.Telemetry.GpuMemoryTelemetry.Track(model);

            // Audio models: Whisper (--audio in, transcript out), Kokoro (--prompt in, speech
            // out) and ACE-Step (--prompt style tags and --lyrics in, a song out).
            // --tts with a chat model that speaks (LFM3-Omni, Sophon-Realtime): its speech decoder comes with the projector,
            // which the chat routes below load; the TTS route returns before them, so it is loaded here.
            if (audioCli.Tts && mmProjPath != null && model is TensorSharp.Models.Audio.ISpeechOutputLoader)
            {
                try
                {
                    model.MultimodalInjector.LoadProjectors(ModelArchitectureRegistry.ResolveProjectorPath(model.Config.Architecture, mmProjPath));
                }
                catch (Exception ex) when (ModelLoadRefusal.TryDescribe(ex, out string projectorRefusal))
                {
                    ReportProjectorRefusal(ex, mmProjPath, projectorRefusal);
                    return;
                }
            }
            if (AudioCli.TryRun(model, audioCli,
                    editPrompt ?? (inputFile != null && File.Exists(inputFile) ? File.ReadAllText(inputFile).Trim() : null),
                    audioPath, outputFile, diffusionStepsSet ? diffusionSteps : 0, diffusionSeedSet ? diffusionSeed : 0,
                    samplingConfig.Seed >= 0 ? (uint)samplingConfig.Seed : null))
                return;
            // A model that cannot speak at all refuses the speech flags before its own routes (image and video
            // generation return before the projector is loaded); a model that speaks is checked once its projector is.
            if (model is not TensorSharp.Models.Audio.ISpeechOutputModel
                && SpeechOutRefusal(model, audioCli, false, false, false) is { } cannotSpeak)
            {
                _log.LogError(LogEventIds.CliFailed, "{Reason}", cannotSpeak);
                Console.Error.WriteLine(cannotSpeak);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }


            // Image models (Qwen-Image-2.1, MiniMax-H3-Image): prompt -> generated image, or
            // prompt + input image(s) -> edited image (no autoregressive path). Repeat --image
            // for multi-image edits (e.g. --image model.png --image dress.png); the first image
            // drives the output geometry, and the prompt names the images the way the model
            // does, in command-line order: <image1>, <image2>, ... for Qwen-Image-2.1,
            // <Picture 1>, <Picture 2>, ... (up to 16) for MiniMax-H3-Image.
            if (model is TensorSharp.Models.QwenImage.IImageGenerationModel imageModel)
            {
                string prompt = editPrompt
                    ?? (inputFile != null && File.Exists(inputFile) ? File.ReadAllText(inputFile).Trim() : "");
                if (imagePathList.Count == 0 && string.IsNullOrWhiteSpace(prompt))
                {
                    Console.Error.WriteLine("Text-to-image generation requires --prompt <description> or --input prompt.txt.");
                    Environment.ExitCode = 1;
                    return;
                }
                if (imagePathList.Count > 0 && !imageModel.SupportsImageEdit)
                {
                    Console.Error.WriteLine($"{imageModel.ImageModelFamily} does not edit images here; drop --image.");
                    Environment.ExitCode = 1;
                    return;
                }
                string outPath = outputFile ?? (imagePathList.Count == 0 ? "generated.png" : "edited.png");
                RunImageEdit(model, imageModel, imagePathList, prompt, outPath, diffusionStepsSet ? diffusionSteps : 0, cfgScaleSet ? cfgScale : 0f, diffusionSeed, imageWidth, imageHeight,
                    negativePrompt, imageMask, keepSourceSize, referenceFloor, reuseReferenceKv);
                return;
            }

            // Video generation: prompt (+ optional conditioning) -> MP4, plus a sidecar WAV
            // on models that generate audio jointly. No autoregressive path.
            if (model is TensorSharp.Models.Video.IVideoGenerationModel videoModel)
            {
                string prompt = editPrompt
                    ?? (inputFile != null && File.Exists(inputFile) ? File.ReadAllText(inputFile).Trim() : null);
                if (string.IsNullOrWhiteSpace(prompt))
                {
                    Console.Error.WriteLine("Video generation requires --prompt \"<description>\" (or --input prompt.txt). " +
                        "Optionally --image first_frame.png, --end-image last_frame.png, " +
                        "--ref-image/--ref-video/--ref-audio (reference-conditioned models), " +
                        "--continue-from-video (start from a clip's last frame; repeat once for an ending frame), " +
                        "--output out.mp4, --width, --height, --video-frames, --fps, --diffusion-steps, " +
                        "--cfg, --flow-shift, --negative-prompt, --diffusion-seed, --cfg-cache-stride, --no-audio.");
                    return;
                }
                RunVideoGeneration(videoModel, prompt, outputFile ?? "video.mp4",
                    imageWidth, imageHeight, videoFrames,
                    diffusionStepsSet ? diffusionSteps : 0, cfgScaleSet ? cfgScale : 0f,
                    diffusionSeedSet ? diffusionSeed : -1, flowShift, videoFps, negativePrompt,
                    videoSampler, imagePath, cfgCacheStride,
                    endImagePath, refImagePaths, refVideoPaths, refAudioPaths, videoAudioEnabled,
                    videoMode, refVideoAudioPaths, continuationVideoPaths);
                return;
            }

            var warmupSw = Stopwatch.StartNew();
            model.WarmUpKernels();
            warmupSw.Stop();
            _log.LogInformation(LogEventIds.HostConfiguration,
                "Kernel warmup completed in {ElapsedMs:F1} ms", warmupSw.Elapsed.TotalMilliseconds);

            // Multi-node tensor parallelism: warmup ran identically (in lockstep)
            // on every node. From here on only the driver (node 0) runs the
            // generation logic and owns sampling/IO; the other nodes become
            // workers that mirror the driver's forward passes so their weight
            // shards contribute to every AllReduce. Worker nodes never reach the
            // interactive/batch code below — they loop until the driver exits.
            if (tpGroup != null && tpGroup.NodeCount > 1)
            {
                if (model.IsDistributedWorker)
                {
                    model.RunDistributedWorkerLoop();
                    return;
                }
                model.BeginDistributedDriver();
            }

            if (mmProjPath != null)
            {
                // Refused like the model itself: this ran outside that handler, so a projector the
                // loader rejected (a directory opened as a GGUF) aborted the process with a core dump.
                try
                {
                    string projector = ModelArchitectureRegistry.ResolveProjectorPath(model.Config.Architecture, mmProjPath);
                    _log.LogInformation(LogEventIds.HostConfiguration,
                        "Loading mmproj projector from {MmProj}", projector);
                    model.MultimodalInjector.LoadProjectors(projector);
                }
                catch (Exception ex) when (ModelLoadRefusal.TryDescribe(ex, out string projectorRefusal))
                {
                    ReportProjectorRefusal(ex, mmProjPath, projectorRefusal);
                    return;
                }
            }
            else if (WantsCompanionProjector(mmProjDisabled, imagePath, audioPath, videoPath,
                         model is IVisionCapableModel, model is IAudioCapableModel))
            {
                // No --mmproj: look for the family's companion projector beside the
                // model. Whether to look at all is a capability question (can this model
                // consume image or audio embeddings?), and WHICH file to look for is the
                // architecture's own business - both answered without naming a single
                // architecture here. A text-only model declares neither capability and
                // falls straight through.
                string autoMmproj = ModelArchitectureRegistry.FindCompanionProjector(
                    model.Config.Architecture, modelPath);
                if (autoMmproj != null)
                {
                    _log.LogInformation(LogEventIds.HostConfiguration,
                        "Auto-loading multimodal encoder: {MmProj}", autoMmproj);
                    // Refused like a named --mmproj: encoders validate their tensors at load
                    // (a partial Nemotron mmproj throws InvalidDataException), which used to
                    // leave this path through an unhandled exception.
                    try
                    {
                        model.MultimodalInjector.LoadProjectors(autoMmproj);
                    }
                    catch (Exception ex) when (ModelLoadRefusal.TryDescribe(ex, out string projectorRefusal))
                    {
                        ReportProjectorRefusal(ex, autoMmproj, projectorRefusal);
                        return;
                    }
                }
            }

            // A spoken chat reply (--speech-out): a single-prompt run of a model that speaks (its projector loaded above).
            // The speech flags do nothing anywhere else, so they are refused there rather than ignored.
            string speechRefusal = SpeechOutRefusal(model, audioCli, runInteractive, inputJsonl != null || multiTurnJsonl != null,
                runTest || runBenchmark || runChunkedPrefillCorrectness || runKvCacheBenchmark);
            if (speechRefusal != null)
            {
                _log.LogError(LogEventIds.CliFailed, "{Reason}", speechRefusal);
                Console.Error.WriteLine(speechRefusal);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            int generationMaxTokens = GenerationMaxTokens(maxTokens);
            int diagnosticMaxTokens = maxTokens >= 0 ? maxTokens : DiagnosticDefaultMaxTokens;
            if (runTest)
            {
                RunTests(model, diagnosticMaxTokens, outputFile);
                return;
            }

            if (runBenchmark)
            {
                RunBenchmark(
                    model, benchmarkPrefill, benchmarkDecode, benchmarkRuns,
                    benchmarkChunked, benchmarkFixedTokens, benchmarkRandomTokens);
                return;
            }

            if (runChunkedPrefillCorrectness)
            {
                RunChunkedPrefillCorrectness(model, correctnessPrefill, correctnessDecode);
                return;
            }

            if (runKvCacheBenchmark)
            {
                RunKvCacheBenchmark(model, kvCacheBenchTurns, diagnosticMaxTokens, samplingConfig, enableThinking);
                return;
            }

            if (multiTurnJsonl != null)
            {
                RunMultiTurnTest(model, multiTurnJsonl, diagnosticMaxTokens, samplingConfig, enableThinking,
                    specDraftMax, specDraftConfMin);
                return;
            }

            if (inputJsonl != null)
            {
                RunJsonlBatch(model, inputJsonl, outputFile, generationMaxTokens, samplingConfig, enableThinking,
                    specDraftMax, specDraftConfMin);
                return;
            }

            // The MCP servers' processes start now, after the model loaded and before the first prompt,
            // whose tool declarations they are part of. A chat gets a host even with none named, so
            // /mcp on can add one; a family that cannot carry tools gets none.
            TensorSharp.AgentHost.Mcp.McpToolHost mcpHost =
                !SkillCapabilities.For(model.Config.Architecture).ToolsRendered
                    ? WarnMcpUnrenderable(mcpConfig, model.Config.Architecture)
                    : mcpConfig is { Servers.Count: > 0 }
                        ? StartMcp(mcpConfig)
                        : runInteractive ? TensorSharp.AgentHost.Mcp.McpToolHost.CreateEmpty(_log) : null;
            // Their processes end with this run, on every way out of it.
            using var mcpLifetime = new McpLifetime(mcpHost);

            if (runInteractive)
            {
                _log.LogInformation(LogEventIds.CliStarted,
                    "Entering interactive chat mode (model={Model}, backend={Backend}, thinking={Thinking})",
                    Path.GetFileName(modelPath), backend, enableThinking);

                // Interactive chat must not decode greedily. An unpenalised argmax
                // over thousands of steps is the textbook neural-text-degeneration
                // setting: locally fluent for a few hundred tokens, then the argmax
                // map reaches a fixed cycle and repeats the same phrase forever.
                // (The 512-token default budget used to hide it; --max-tokens 20000
                // removes that backstop.) Batch / benchmark entry points below keep
                // SamplingConfig.Greedy so they stay bit-reproducible.
                ResolveChatSamplingDefaults(samplingConfig, ref pinnedSampling, model);

                // Apply --system / --system-file by prepending it to the running
                // history before the loop starts; the user can still override
                // it inside the session via the /system command. We forward
                // the model path / backend / mmproj so the session's /info,
                // /model and /backend commands have something concrete to
                // reload against.
                var session = new InteractiveSession(
                    model,
                    modelPath,
                    backend,
                    mmProjPath,
                    PromptRenderer,
                    samplingConfig,
                    tools,
                    enableThinking,
                    maxTokens > 0 ? maxTokens : CliInferenceSession.UnboundedMaxTokens,
                    _log,
                    specDraftMax,
                    specDraftConfMin,
                    skillRegistry,
                    skillOptions,
                    selectedSkills,
                    codeRunner,
                    codeWorkspace)
                {
                    DiffusionOptions = diffusionOptions,
                    ContextCompaction = contextCompaction,
                    Mcp = mcpHost,
                    McpRegistry = mcpHost == null ? null
                        : new TensorSharp.AgentHost.Mcp.McpServerRegistry(mcpHost, mcpUserServers, Environment.CurrentDirectory,
                            configFile: mcpConfigFile, logger: _log),
                };
                if (!string.IsNullOrEmpty(systemPrompt))
                    session.SetInitialSystemPrompt(systemPrompt);
                session.PrefixCacheEnabled = !noPrefixCache;
                session.Run();
                return;
            }

            string rawText;
            // When the user supplies their own prompt via --input, honour it for
            // every modality (text, image, video, audio). Only fall back to a
            // modality-specific default prompt when no input file was given.
            bool hasUserInput = inputFile != null && File.Exists(inputFile);
            if (hasUserInput)
            {
                rawText = File.ReadAllText(inputFile).TrimEnd();
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "Loaded input from {InputFile} ({Chars} chars)", LogContent.Of(inputFile), rawText.Length);
            }
            else
            {
                rawText = "What is 1+1?";
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "No input file specified; using default prompt: \"{Prompt}\"", rawText);
            }

            // PDF document input. A born-digital PDF has a selectable text layer: extract
            // it and inline it into the user message so the model reasons over it through
            // the normal (already optimized) prefill path, preserving every extracted
            // page. A scanned / image-only PDF has NO text layer, so instead we recover
            // its page images and feed them to a vision model (mirroring the video -> frames
            // path); if no vision model is loaded we fail with a clear, actionable message
            // rather than silently sending an empty document. When --input is also given it
            // becomes the instruction over the document; otherwise a default is used.
            List<string> pdfPageImages = null;
            if (pdfPath != null)
            {
                if (!File.Exists(pdfPath))
                {
                    _log.LogError(LogEventIds.CliFailed, "PDF file not found: {PdfPath}", LogContent.Of(pdfPath));
                    return;
                }

                var pdfSw = Stopwatch.StartNew();
                TensorSharp.Models.PdfTextResult pdf;
                try
                {
                    pdf = TensorSharp.Models.PdfTextExtractor.ExtractFromFile(pdfPath, ResolvePdfMaxPages());
                }
                catch (Exception ex)
                {
                    _log.LogError(LogEventIds.CliFailed, ex,
                        "Failed to extract text from PDF {PdfPath}: {Error}", LogContent.Of(pdfPath), LogContent.Of(ex.Message));
                    Console.Error.WriteLine("Could not read the PDF: " + ex.Message);
                    return;
                }
                pdfSw.Stop();
                string pdfName = Path.GetFileName(pdfPath);

                if (!pdf.LooksTextless)
                {
                    // Born-digital PDF: inline the extracted text.
                    string docText = pdf.Text ?? string.Empty;
                    bool allPagesExtracted = pdf.ExtractedPageCount == pdf.PageCount;

                    string instruction = hasUserInput
                        ? rawText
                        : "Please analyze the attached PDF document and summarize its content.";
                    rawText = $"[File: {pdfName}]\n{docText}\n[End of file]\n\n{instruction}";

                    _log.LogInformation(LogEventIds.UploadReceived,
                        "PDF input (untruncated text): {PdfPath} pages={Pages} extractedPages={ExtractedPages} complete={Complete} chars={Chars} extractMs={ExtractMs:F1}",
                        LogContent.Of(pdfPath), pdf.PageCount, pdf.ExtractedPageCount, allPagesExtracted, docText.Length,
                        pdfSw.Elapsed.TotalMilliseconds);
                    if (allPagesExtracted)
                    {
                        Console.WriteLine(
                            $"Loaded PDF in full: {pdfName} ({pdf.ExtractedPageCount}/{pdf.PageCount} pages, {docText.Length} chars)");
                    }
                    else
                    {
                        Console.Error.WriteLine(
                            $"Warning: only {pdf.ExtractedPageCount}/{pdf.PageCount} PDF pages could be read; " +
                            "the extracted pages were preserved without token truncation.");
                    }
                }
                else
                {
                    // Scanned / image-only PDF: needs a vision model to read the page images.
                    bool visionAvailable = mmProjPath != null || model.HasVisionEncoder();
                    if (!visionAvailable)
                    {
                        _log.LogError(LogEventIds.CliFailed,
                            "PDF has no text layer and no vision model is loaded: {PdfPath} pages={Pages}",
                            LogContent.Of(pdfPath), pdf.PageCount);
                        Console.Error.WriteLine(
                            $"PDF \"{pdfName}\" has no selectable text (it appears to be scanned or image-only). " +
                            "Re-run with a vision-capable model and its projector, e.g. --mmproj <projector.gguf|vision.safetensors>, " +
                            "so its pages can be read as images.");
                        return;
                    }

                    string pdfImgDir = Path.Combine(Path.GetTempPath(), $"pdfimg_{Guid.NewGuid():N}");
                    TensorSharp.Models.PdfImageResult imgRes;
                    try
                    {
                        imgRes = TensorSharp.Models.PdfPageImageExtractor.ExtractPageImages(
                            pdfPath, pdfImgDir, ResolvePdfMaxPages(), pdfName);
                    }
                    catch (Exception ex)
                    {
                        _log.LogError(LogEventIds.CliFailed, ex,
                            "Failed to extract page images from PDF {PdfPath}: {Error}", LogContent.Of(pdfPath), LogContent.Of(ex.Message));
                        Console.Error.WriteLine("Could not read the PDF: " + ex.Message);
                        return;
                    }

                    if (imgRes.ImagePaths.Count == 0)
                    {
                        _log.LogError(LogEventIds.CliFailed,
                            "PDF yielded neither text nor images: {PdfPath}", LogContent.Of(pdfPath));
                        Console.Error.WriteLine($"Could not extract any text or images from \"{pdfName}\".");
                        return;
                    }

                    pdfPageImages = new List<string>(imgRes.ImagePaths);
                    if (!hasUserInput)
                        rawText = "Please analyze and interpret the attached document pages.";

                    _log.LogInformation(LogEventIds.UploadReceived,
                        "PDF input (images): {PdfPath} pages={Pages} images={Images} extractMs={ExtractMs:F1}",
                        LogContent.Of(pdfPath), pdf.PageCount, imgRes.ImagePaths.Count, pdfSw.Elapsed.TotalMilliseconds);
                    Console.WriteLine($"Loaded PDF as images: {pdfName} " +
                        $"({imgRes.ExtractedPageCount}/{pdf.PageCount} pages -> {imgRes.ImagePaths.Count} image(s) for the vision model)");
                }
            }

            // DiffusionGemma uses an iterative denoising sampler rather than autoregressive decode.
            if (model is DiffusionGemmaModel diffusionModel)
            {
                // --image used to be dropped on the floor here: RunDiffusion built a
                // text-only message list, so the picture never reached the prompt and
                // the answer was about nothing. Pass it through when a vision tower is
                // loaded, and say so plainly when one is not.
                List<string> diffusionImages = null;
                if (imagePath != null)
                {
                    if (!model.HasVisionEncoder())
                    {
                        _log.LogError(LogEventIds.CliFailed,
                            "Image input requires a vision projector: {ImagePath}", LogContent.Of(imagePath));
                        Console.Error.WriteLine(
                            "This model has no vision encoder loaded, so the image cannot be analyzed. " +
                            "Re-run with --mmproj <projector.gguf|vision.safetensors>.");
                        return;
                    }
                    diffusionImages = imagePathList.Count > 0
                        ? new List<string>(imagePathList)
                        : new List<string> { imagePath };
                    foreach (string p in diffusionImages)
                    {
                        if (File.Exists(p))
                            continue;
                        _log.LogError(LogEventIds.CliFailed, "Image file not found: {ImagePath}", LogContent.Of(p));
                        Console.Error.WriteLine($"Image file not found: {p}");
                        return;
                    }
                }

                RunDiffusion(diffusionModel, rawText, systemPrompt, diagnosticMaxTokens, outputFile,
                    diffusionSteps, diffusionSeed, diffusionBlocks, diffusionImages);
                return;
            }

            List<string> imagePaths = null;
            List<string> audioPaths = null;

            if (videoPath != null)
            {
                if (!File.Exists(videoPath))
                {
                    _log.LogError(LogEventIds.CliFailed, "Video file not found: {VideoPath}", LogContent.Of(videoPath));
                    return;
                }
                _log.LogInformation(LogEventIds.UploadReceived,
                    "Video input: {VideoPath} ({Bytes})",
                    LogContent.Of(videoPath), LoggingExtensions.FormatBytes(new FileInfo(videoPath).Length));
                imagePaths = MediaHelper.ExtractVideoFrames(videoPath);
                _log.LogInformation(LogEventIds.VideoFrameDownsample,
                    "Extracted {FrameCount} frames from video", imagePaths.Count);
                if (!hasUserInput)
                    rawText = "What is happening in this video? Please describe it.";
            }
            else if (imagePath != null)
            {
                if (!File.Exists(imagePath))
                {
                    _log.LogError(LogEventIds.CliFailed, "Image file not found: {ImagePath}", LogContent.Of(imagePath));
                    return;
                }
                // Every --image in order; imagePath alone would keep only the last.
                imagePaths = imagePathList.Count > 0
                    ? new List<string>(imagePathList)
                    : new List<string> { imagePath };
                foreach (string ip in imagePaths)
                {
                    if (!File.Exists(ip))
                    {
                        _log.LogError(LogEventIds.CliFailed, "Image file not found: {ImagePath}", LogContent.Of(ip));
                        return;
                    }
                }
                if (!hasUserInput)
                    rawText = imagePaths.Count > 1
                        ? "What is in these images? Please describe each."
                        : "What is in this image? Please describe it.";
                _log.LogInformation(LogEventIds.UploadReceived,
                    "Image input: {ImagePath} ({Bytes})",
                    LogContent.Of(imagePath), LoggingExtensions.FormatBytes(new FileInfo(imagePath).Length));
            }

            if (audioPath != null)
            {
                if (!File.Exists(audioPath))
                {
                    _log.LogError(LogEventIds.CliFailed, "Audio file not found: {AudioPath}", LogContent.Of(audioPath));
                    return;
                }
                // Same gate as the server's parsers: a family with no audio tower
                // (DeepSeek V4.1, Nemotron-H) is refused here rather than decoding
                // the clip and then generating as if none had been given.
                if (AudioInputSupport.UnsupportedReasonFor(model) is string audioError)
                {
                    _log.LogError(LogEventIds.CliFailed, "--audio rejected: {Reason}", audioError);
                    return;
                }
                audioPaths = new List<string> { audioPath };
                // To a model of spoken conversations (Sophon-Realtime) a clip alone is what the user says.
                if (!hasUserInput)
                    rawText = model is TensorSharp.Models.Audio.ISpokenTurnModel { JudgesSpokenTurns: true }
                        ? string.Empty : "Listen to this audio and describe what you hear.";
                _log.LogInformation(LogEventIds.UploadReceived,
                    "Audio input: {AudioPath} ({Bytes})",
                    LogContent.Of(audioPath), LoggingExtensions.FormatBytes(new FileInfo(audioPath).Length));
            }

            // A scanned / image-only PDF was recovered as page images above; attach them as
            // image inputs so the vision model reads the document. Page images take
            // precedence over any --image/--video (combining those with --pdf is unusual).
            if (pdfPageImages != null && pdfPageImages.Count > 0)
                imagePaths = pdfPageImages;

            // The shared chat pipeline's rule: pictures for a model that can see but has no vision tower
            // loaded (--mmproj none, or no projector beside it) are refused, not answered without them. The
            // CLI used to warn and go on, and a family's expander then refused mid-run (an unhandled
            // exception: LFM3, Qwen-VL) or the pictures were dropped.
            if (imagePaths is { Count: > 0 } && model is IVisionCapableModel && !model.HasVisionEncoder())
            {
                _log.LogError(LogEventIds.CliFailed, "{Flag} rejected: {Reason}",
                    videoPath != null ? "--video" : pdfPageImages != null ? "--pdf" : "--image",
                    "the model has no vision encoder loaded; pass its projector with --mmproj (LFM3-1.7B and other " +
                    "text-only checkpoints have none).");
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }

            bool offersSkills = skillRegistry != null && audioCli.SpeechOut == null
                && (selectedSkills.Count > 0 || (skillOptions.Discovery && skillRegistry.Skills.Count > 0));
            var (ownPrompt, inPlaceOfTools) = string.IsNullOrWhiteSpace(systemPrompt)
                ? OwnPrompt(model, selectedSkills, offersSkills, codeRunner, tools, mcpHost, audioCli.Language) : default;
            systemPrompt = ownPrompt ?? systemPrompt;

            // Now that the model is loaded its context length is known, so the skills
            // block can be budgeted against it rather than against a guess, and the
            // family's ability to carry tool declarations can be consulted: Mistral 3
            // discards them, so there the instructions are written into the
            // prompt up front instead of being fetched on demand.
            // The operator's OWN --tools, before anything of ours is merged in. The loop
            // needs the two apart: a name in neither list belongs to nobody, and telling
            // the model so beats ending its turn on a guess.
            List<ToolFunction> clientTools = tools != null ? new List<ToolFunction>(tools) : null;

            // A spoken reply (--speech-out) is a conversational answer: skills, code execution and tools are not combined
            // with it (as on the server), and discovered skills are not offered to it.
            if (audioCli.SpeechOut != null && (selectedSkills.Count > 0 || codeRunner != null || tools is { Count: > 0 }))
            {
                string refusal = "--speech-out is a spoken reply, which is not combined with selected skills, --code-exec or --tools: run without them.";
                _log.LogError(LogEventIds.CliFailed, "{Reason}", refusal);
                Console.Error.WriteLine(refusal);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }
            if (offersSkills && !inPlaceOfTools)
            {
                var skillCaps = SkillCapabilities.For(model.Config.Architecture);
                var catalogSkills = skillOptions.Discovery
                    ? skillRegistry.Skills
                    : (IReadOnlyList<Skill>)Array.Empty<Skill>();

                skillPlan = SkillPrompt.Plan(selectedSkills, catalogSkills, new SkillPromptOptions
                {
                    ContextTokens = model.MaxContextLength,
                    ToolsAvailable = skillCaps.ToolsRendered,
                });

                if (!skillPlan.IsEmpty)
                {
                    systemPrompt = string.IsNullOrWhiteSpace(systemPrompt)
                        ? skillPlan.Instructions
                        : systemPrompt.TrimEnd() + "\n\n" + skillPlan.Instructions;

                    if (skillCaps.ToolsRendered)
                    {
                        var marketplace = SkillMarketplaceSession.Create(skillRegistry, skillPlan.Reachable, skillOptions.AllowNetwork);
                        tools = SkillTools.Merge(tools, skillScriptsAllowed, out var shadowedTools, marketplace);
                        foreach (string shadowed in shadowedTools)
                        {
                            _log.LogWarning(LogEventIds.HostConfiguration,
                                "cli.skills.tool-shadowed name={ToolName} - your --tools definition wins", shadowed);
                        }
                        if (codeRunner != null)
                            tools = AppendCodeTool(tools, codeRunner, codeWorkspace);

                        // The server's per-read ceiling for this window: a quarter of it, so
                        // one skills_read cannot take the whole context of a small model.
                        skillToolContext = new SkillToolContext(new List<Skill>(skillPlan.Reachable),
                            TensorSharp.Server.Skills.SkillRequestPlan.ReadCapFor(model.MaxContextLength))
                        {
                            Marketplace = marketplace,
                            ScriptRunner = skillScriptsAllowed
                                ? new SkillScriptRunner(ToScriptRunnerOptions(
                                    skillOptions, codeWorkspace, codeRunner), _log)
                                : null,
                            CodeRunner = codeRunner,
                            Workspace = codeWorkspace,
                        };
                    }

                    _log.LogInformation(LogEventIds.SkillSelected,
                        "cli.skills.ready selected={Selected} announced={Announced} inlined={Inlined} catalog={Catalog} tools={ToolsOffered} promptTokens~{PromptTokens}",
                        selectedSkills.Count == 0 ? "(none)" : string.Join(",", selectedSkills.Select(sk => sk.Id)),
                        skillPlan.Deferred.Count, skillPlan.Inlined.Count, skillPlan.Catalog.Count, skillCaps.ToolsRendered,
                        skillPlan.ApproximateTokens);
                }
                else
                {
                    skillPlan = null;
                }
            }

            // Code execution does not require skills: --code-exec with no skill selected
            // (and no registry at all) must still offer the shell tool, the way the server's
            // code-only plan does. Without this the flag looked accepted and did nothing.
            if (codeRunner != null && skillToolContext == null
                && SkillCapabilities.For(model.Config.Architecture).ToolsRendered)
            {
                tools = AppendCodeTool(tools, codeRunner, codeWorkspace);
                skillToolContext = new SkillToolContext(new List<Skill>())
                {
                    CodeRunner = codeRunner,
                    Workspace = codeWorkspace,
                };
            }

            // The MCP servers' tools ride beside the host's own, answered by calling the server.
            using var toolPictures = new ToolPictures(_log);
            if (mcpHost is { HasTools: true })
            {
                tools = MergeMcpTools(tools, mcpHost, _log);
                skillToolContext ??= new SkillToolContext(new List<Skill>(),
                    TensorSharp.Server.Skills.SkillRequestPlan.ReadCapFor(model.MaxContextLength))
                {
                    CodeRunner = codeRunner,
                    Workspace = codeWorkspace,
                };
                skillToolContext.Mcp = mcpHost;
                skillToolContext.KeepPicture = picture => toolPictures.Keep(picture, model, model.MaxContextLength);
            }

            // The editing rules, after every path that may have declared the code tools —
            // with skills and without. They were injected only by the SERVER's plan, so a
            // one-shot CLI run was declared all five code tools and told nothing about
            // which to reach for, which is the exact condition the measurement blamed for
            // models re-typing whole files.
            if (CodeSystemBlock(tools) is { Length: > 0 } editingRules)
            {
                systemPrompt = string.IsNullOrWhiteSpace(systemPrompt)
                    ? editingRules
                    : systemPrompt.TrimEnd() + "\n\n" + editingRules;
            }

            if (dumpPrompt)
            {
                var dumpMessages = new List<ChatMessage>();
                if (!string.IsNullOrWhiteSpace(systemPrompt))
                    dumpMessages.Add(new ChatMessage { Role = "system", Content = systemPrompt });
                dumpMessages.Add(new ChatMessage { Role = "user", Content = rawText });
                string rendered = PromptRenderer.Render(
                    model.Config.ChatTemplate, dumpMessages, addGenerationPrompt: true,
                    architecture: model.Config.Architecture, tools: tools, enableThinking: enableThinking,
                    reasoningEffort: CliReasoningEffort);
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "Dumped rendered prompt ({Chars} chars)", rendered.Length);
                // Prompt dump is a developer tool; emit the rendered text on stdout so
                // it remains easy to pipe/copy regardless of log routing.
                Console.WriteLine("=== Rendered Prompt ===");
                Console.WriteLine(rendered);
                Console.WriteLine($"=== End ({rendered.Length} chars, ends with: {(rendered.Length > 0 ? $"0x{(int)rendered[rendered.Length-1]:X2}" : "empty")}) ===");
                var tokens = model.Tokenizer.Encode(rendered, addSpecial: true);
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "Tokenized prompt: count={TokenCount} first20=[{First20}] last10=[{Last10}]",
                    tokens.Count,
                    // Token ids decode straight back to the prompt's text, so they are content.
                    LogContent.Of(string.Join(", ", tokens.GetRange(0, Math.Min(20, tokens.Count)))),
                    LogContent.Of(string.Join(", ", tokens.GetRange(Math.Max(0, tokens.Count - 10), Math.Min(10, tokens.Count)))));
                Console.WriteLine($"Token count: {tokens.Count}");
                Console.WriteLine($"First 20 tokens: [{string.Join(", ", tokens.GetRange(0, Math.Min(20, tokens.Count)))}]");
                Console.WriteLine($"Last 10 tokens: [{string.Join(", ", tokens.GetRange(Math.Max(0, tokens.Count - 10), Math.Min(10, tokens.Count)))}]");
                return;
            }

            // Per-turn upload manifest: include the path AND saved filename of every
            // attachment for this turn so the CLI inference log carries the same
            // upload audit trail as the server's chat.start line.
            string cliTurnUploads = FormatUploadsForCli(imagePaths, audioPaths, videoPath);

            _log.LogInformation(LogEventIds.ChatStarted,
                "cli.inference.start tokensRequested={MaxTokens} thinking={Thinking} tools={ToolCount} input=\"{Input}\" images={ImageCount} audio={AudioCount} video={Video} uploads={Uploads} warmupRuns={WarmupRuns}",
                generationMaxTokens, enableThinking, tools?.Count ?? 0,
                LogContent.Of(LoggingExtensions.SanitizeForLog(rawText)), imagePaths?.Count ?? 0,
                audioPaths?.Count ?? 0, videoPath != null, LogContent.Of(cliTurnUploads), warmupInferenceRuns);

            // --warmup-runs N : run the full inference path N times silently
            // before the real timed pass.  This forces Metal pipeline JIT
            // (kernel variants for the actual prefill batch size, KV-cache
            // attention shapes, etc.) and allocator pool growth to happen
            // once per shape, so the timed run reflects steady-state speed
            // rather than first-touch compile cost.  Decode tokens are kept
            // small during warmup so the wall cost is bounded.
            using var inference = new CliInferenceSession(model,
                SchedulerConfig.FromEnvironment().WithSpeculation(
                    SpeculativeDecodingOptions.Resolve(specDraftMax, specDraftConfMin)), _log);
            // The clip itself beside its extracted frames (ChatMessage.VideoFilePaths).
            List<string> videoFilePaths = videoPath != null ? new List<string> { videoPath } : null;
            RunWarmupPasses(model, inference, warmupInferenceRuns, generationMaxTokens,
                warmupDecodeTokens => _ = RunInference(model, rawText, imagePaths, warmupDecodeTokens, audioPaths,
                    isVideo: videoPath != null, samplingConfig: samplingConfig,
                    enableThinking: enableThinking, tools: tools, silent: true,
                    preserveAllInput: pdfPath != null,
                    specDraftMax: specDraftMax, specDraftConfMin: specDraftConfMin,
                    systemPrompt: systemPrompt, inference: inference, videoFilePaths: videoFilePaths));

            // With skills in play the model may answer by asking to read one first. Those
            // reads are served here, in process, and the loop re-enters — so a single-shot
            // run still ends in an answer rather than a printed tool call the user would
            // have to service by hand.
            string result;
            if (skillToolContext != null)
            {
                result = RunInferenceWithSkills(
                    model, rawText, imagePaths, generationMaxTokens, audioPaths, videoPath != null,
                    samplingConfig, enableThinking, tools, pdfPath != null,
                    specDraftMax, specDraftConfMin, systemPrompt,
                    skillToolContext, skillOptions.RoundsFor(skillToolContext.CodeRunner is { CanRun: true }, skillToolContext.Mcp is { HasTools: true }),
                    SkillCapabilities.For(model.Config.Architecture).ToolResultsRendered,
                    clientTools, inference, videoFilePaths);
            }
            else
            {
                result = RunInference(model, rawText, imagePaths, generationMaxTokens, audioPaths,
                    isVideo: videoPath != null, samplingConfig: samplingConfig,
                    enableThinking: enableThinking, tools: tools,
                    preserveAllInput: pdfPath != null,
                    specDraftMax: specDraftMax, specDraftConfMin: specDraftConfMin,
                    systemPrompt: systemPrompt, inference: inference, videoFilePaths: videoFilePaths,
                    speech: audioCli.SpeechOut == null ? null : new CliSpeechRequest(audioCli.SpeechOut, new TensorSharp.Models.Audio.SpeechReplyOptions
                    {
                        Mode = audioCli.SpeechMode,
                        Voice = audioCli.Voice,
                        Language = audioCli.Language,
                        Seed = samplingConfig.Seed >= 0 ? (uint)samplingConfig.Seed : null,
                        Temperature = audioCli.SpeechTemperature,
                    }));
            }

            _log.LogInformation(LogEventIds.ChatCompleted,
                "cli.inference.complete chars={Chars} preview=\"{Preview}\"",
                result?.Length ?? 0, LogContent.Of(LoggingExtensions.SanitizeForLog(result ?? string.Empty, maxLength: 480)));

            if (outputFile != null)
            {
                File.WriteAllText(outputFile, result);
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "Output written to {OutputFile} ({Chars} chars)",
                    outputFile, result?.Length ?? 0);
                Console.WriteLine($"Output written to {outputFile}");
            }
            else
            {
                Console.WriteLine("\n=== Generated Output ===");
                Console.WriteLine(result);
            }
        }

        /// <summary>
        /// Simulate multi-turn chat with KV cache reuse, matching the web UI behavior.
        /// Reads a JSONL file where each line is a user turn (just the user message).
        /// Each turn generates a response, uses the output parser to extract content,
        /// then builds the next turn's messages including previous turns.
        /// </summary>
        static void RunMultiTurnTest(ModelBase model, string jsonlPath, int maxTokens,
            SamplingConfig sampling, bool enableThinking,
            int specDraftMax = 0, float specDraftConfMin = -1f)
        {
            if (!File.Exists(jsonlPath))
            {
                _log.LogError(LogEventIds.CliFailed, "Multi-turn jsonl not found: {File}", LogContent.Of(jsonlPath));
                return;
            }

            var specSettings = SpeculativeDecodingOptions.Resolve(specDraftMax, specDraftConfMin);

            using var inference = new CliInferenceSession(model,
                SchedulerConfig.FromEnvironment().WithSpeculation(specSettings), _log);

            string[] lines = File.ReadAllLines(jsonlPath);
            var history = new List<ChatMessage>();
            string arch = model.Config.Architecture;
            int swa = model.Config.SlidingWindow;

            // Preserve raw assistant token splicing while the engine owns KV state.
            var renderer = new KVCachePromptRenderer(PromptRenderer);

            _log.LogInformation(LogEventIds.CliBenchmark,
                "multi-turn test starting: turns={Turns} thinking={Thinking} swa={SWA} arch={Architecture}",
                lines.Length, enableThinking, swa, arch);

            for (int turn = 0; turn < lines.Length; turn++)
            {
                string line = lines[turn].Trim();
                if (string.IsNullOrEmpty(line)) continue;

                string userMsg;
                int turnMaxTokens = maxTokens;
                bool forceReset = false;
                List<string> turnImages = null;
                try
                {
                    var doc = JsonDocument.Parse(line);
                    var root = doc.RootElement;
                    // "content" is the documented key; accept "user" as an alias
                    // because the object shape invites it. Falling through to the
                    // raw line for a well-formed object silently feeds the model
                    // the JSON itself, which reads as a plausible-but-wrong turn
                    // and makes the run look like a model failure.
                    userMsg =
                        root.TryGetProperty("content", out var c) ? c.GetString() :
                        root.TryGetProperty("user", out var u) ? u.GetString() : line;
                    if (root.TryGetProperty("max_tokens", out var mt))
                        turnMaxTokens = mt.GetInt32();
                    if (root.TryGetProperty("force_reset", out var fr))
                        forceReset = fr.GetBoolean();
                    if (root.TryGetProperty("images", out var imgs) && imgs.ValueKind == JsonValueKind.Array)
                    {
                        turnImages = new List<string>();
                        foreach (var im in imgs.EnumerateArray())
                        {
                            string ip = im.GetString();
                            if (!string.IsNullOrEmpty(ip)) turnImages.Add(ip);
                        }
                    }
                }
                catch
                {
                    userMsg = line;
                }

                history.Add(new ChatMessage { Role = "user", Content = userMsg, ImagePaths = turnImages });
                _log.LogInformation(LogEventIds.ChatStarted,
                    "multi-turn turn={Turn}/{TotalTurns} user=\"{User}\"",
                    turn + 1, lines.Length, LogContent.Of(LoggingExtensions.SanitizeForLog(userMsg)));

                if (forceReset)
                {
                    _log.LogInformation(LogEventIds.SessionReset,
                        "multi-turn forcing KV cache reset (per JSONL force_reset flag)");
                    inference.Reset();
                }

                var inputTokens = renderer.RenderToTokens(
                    model.Tokenizer,
                    model.Config.ChatTemplate,
                    history,
                    arch,
                    addGenerationPrompt: true,
                    out _,
                    out string generationPromptTrailingWhitespace,
                    enableThinking: enableThinking, reasoningEffort: CliReasoningEffort);

                string requestId = $"cli-multiturn-{Guid.NewGuid():N}";
                CliInferenceSession.Result result;
                try
                {
                    inputTokens = model.MultimodalInjector.ProcessPromptTokens(history, inputTokens, requestId);
                    result = inference.Generate(inputTokens, turnMaxTokens, sampling ?? SamplingConfig.Greedy,
                        requestId: requestId, mediaSpans: model.MultimodalInjector.GetPreparedMediaSpans(requestId),
                        promptTailCheckpointOptional: !TensorSharp.Server.ChatGenerationPipeline.ReasonsWhetherAsked(arch, enableThinking, model.Config.ChatTemplate));
                }
                finally
                {
                    model.MultimodalInjector.ClearPreparedPromptState(requestId);
                }
                var generatedTokens = result.Tokens;
                double prefillMs = result.PrefillMs;
                double decodeMs = result.DecodeMs;
                _log.LogInformation(LogEventIds.KvCacheReusePlan,
                    "radix prefix reused={ReusedTokens}/{PromptTokens} prefillMs={PrefillMs:F1}",
                    result.Completion.PrefixCacheReusedTokens, inputTokens.Count, prefillMs);
                string rawOutput = model.Tokenizer.DecodeReply(generatedTokens);

                var parser = CliOutputParser.Create(arch, enableThinking, null,
                    CliOutputParser.PromptTail(arch, model.Config.ChatTemplate, model.Tokenizer, inputTokens));
                var parsed = parser.Add(rawOutput, true);
                string content = parsed.Content ?? "";
                string thinking = parsed.Thinking ?? "";

                if (thinking.Length > 0)
                    _log.LogInformation(LogEventIds.ChatCompleted,
                        "multi-turn thinking ({ThinkingChars} chars): {ThinkingPreview}",
                        thinking.Length, LogContent.Of(LoggingExtensions.SanitizeForLog(thinking)));

                _log.LogInformation(LogEventIds.ChatCompleted,
                    "multi-turn content chars={ContentChars} tokens={Tokens} decodeMs={DecodeMs:F0} tokPerSec={TokensPerSec:F1} preview={ContentPreview}",
                    content.Length, generatedTokens.Count, decodeMs,
                    generatedTokens.Count / (decodeMs / 1000.0),
                    LogContent.Of(LoggingExtensions.SanitizeForLog(content, maxLength: 480)));

                bool hasUnused = rawOutput.Contains("<unused");
                if (hasUnused)
                {
                    _log.LogError(LogEventIds.ChatFailed,
                        "multi-turn output contains <unused> tokens; first 500 chars: {RawPreview}",
                        LogContent.Of(rawOutput.Substring(0, Math.Min(500, rawOutput.Length))));
                    break;
                }

                // Append the assistant turn to the history with raw output tokens so the
                // NEXT turn's renderer can splice them in instead of re-tokenizing.
                history.Add(new ChatMessage
                {
                    Role = "assistant",
                    Content = content,
                    Thinking = thinking,
                    RawOutputTokens = generatedTokens,
                    RawGenerationSuffix = CliOutputParser.GenerationSuffix(model, inputTokens, enableThinking),
                    RawPromptTrailingWhitespace = generationPromptTrailingWhitespace,
                });
            }

            _log.LogInformation(LogEventIds.CliCompleted,
                "multi-turn test completed: {Turns} turns", history.Count / 2);
        }

        static void RunJsonlBatch(ModelBase model, string inputJsonlPath, string outputFile, int defaultMaxTokens,
            SamplingConfig defaultSampling, bool enableThinking = false,
            int specDraftMax = 0, float specDraftConfMin = -1f)
        {
            if (!File.Exists(inputJsonlPath))
            {
                _log.LogError(LogEventIds.CliFailed, "JSONL file not found: {File}", LogContent.Of(inputJsonlPath));
                return;
            }

            var specSettings = SpeculativeDecodingOptions.Resolve(specDraftMax, specDraftConfMin);
            using var inference = new CliInferenceSession(model,
                SchedulerConfig.FromEnvironment().WithSpeculation(specSettings), _log);

            string[] lines = File.ReadAllLines(inputJsonlPath);
            var results = new List<string>();
            int total = lines.Length;
            int completed = 0;

            _log.LogInformation(LogEventIds.CliBatchProgress,
                "jsonl batch starting: total={Total} source={Source}",
                total, LogContent.Of(inputJsonlPath));

            var totalSw = Stopwatch.StartNew();

            for (int lineIdx = 0; lineIdx < lines.Length; lineIdx++)
            {
                string line = lines[lineIdx].Trim();
                if (string.IsNullOrEmpty(line)) continue;

                JsonDocument doc;
                try
                {
                    doc = JsonDocument.Parse(line);
                }
                catch (JsonException ex)
                {
                    _log.LogError(LogEventIds.CliFailed,
                        "jsonl batch line {LineNumber} invalid JSON: {Error}", lineIdx + 1, ex.Message);
                    results.Add(JsonSerializer.Serialize(new { line = lineIdx + 1, error = $"Invalid JSON: {ex.Message}" }));
                    continue;
                }

                var root = doc.RootElement;
                string id = root.TryGetProperty("id", out var idProp) ? idProp.GetString() : $"request_{lineIdx + 1}";

                _log.LogInformation(LogEventIds.CliBatchProgress,
                    "jsonl batch [{Index}/{Total}] processing request: {RequestId}",
                    lineIdx + 1, total, id);

                try
                {
                    // Each JSONL line is an independent conversation. Only its
                    // declared system prefix may reuse another line's cache.
                    inference.StartNewConversation();
                    var messages = ParseMessages(root);
                    int maxTokens = root.TryGetProperty("max_tokens", out var mt) ? mt.GetInt32() : defaultMaxTokens;
                    var sampling = ParseSamplingFromJson(root, defaultSampling);

                    var imagePaths = ParseStringList(root, "images");
                    var audioPaths = ParseStringList(root, "audios");
                    bool isVideo = root.TryGetProperty("is_video", out var iv) && iv.GetBoolean();

                    var lastUser = messages.LastOrDefault(m => m.Role == "user");
                    if (lastUser != null)
                    {
                        lastUser.ImagePaths = imagePaths ?? lastUser.ImagePaths;
                        lastUser.AudioPaths = audioPaths ?? lastUser.AudioPaths;
                        lastUser.IsVideo |= isVideo;
                    }

                    bool reqThinking = enableThinking ||
                        (root.TryGetProperty("enable_thinking", out var etProp) && etProp.GetBoolean());

                    string rendered = PromptRenderer.Render(
                        model.Config.ChatTemplate, messages, addGenerationPrompt: true,
                        architecture: model.Config.Architecture, tools: null, enableThinking: reqThinking,
                        reasoningEffort: reqThinking ? CliReasoningEffort : null);

                    _log.LogDebug(LogEventIds.ChatStarted,
                        "jsonl batch [{RequestId}] rendered prompt thinking={Thinking} preview={Preview}",
                        id, reqThinking, LogContent.Of(LoggingExtensions.SanitizeForLog(rendered, maxLength: 320)));

                    var inputTokens = model.Tokenizer.Encode(rendered, addSpecial: true);
                    var sharedPrefix = ComputeSharedPrefix(model, messages, reqThinking);
                    _log.LogDebug(LogEventIds.ChatStarted,
                        "jsonl batch [{RequestId}] inputTokens={TokenCount} first20=[{First20}]",
                        id, inputTokens.Count, LogContent.Of(string.Join(", ", inputTokens.Take(20))));

                    var cfg = sampling ?? SamplingConfig.Greedy;
                    string requestId = $"cli-batch-{Guid.NewGuid():N}";
                    CliInferenceSession.Result result;
                    try
                    {
                        inputTokens = model.MultimodalInjector.ProcessPromptTokens(messages, inputTokens, requestId);
                        var stopSampler = new TokenSampler(cfg);
                        var streamed = new List<int>();
                        result = inference.Generate(inputTokens, maxTokens, cfg, token =>
                        {
                            streamed.Add(token);
                            return cfg.StopSequences == null || cfg.StopSequences.Count == 0
                                || !stopSampler.CheckStopSequences(model.Tokenizer.Decode(streamed)).shouldStop;
                        }, requestId: requestId, mediaSpans: model.MultimodalInjector.GetPreparedMediaSpans(requestId),
                            sharedPrefixTokens: CliSharedPrefix.MatchingLength(sharedPrefix, inputTokens),
                            promptTailCheckpointOptional: !TensorSharp.Server.ChatGenerationPipeline.ReasonsWhetherAsked(model.Config.Architecture, reqThinking, model.Config.ChatTemplate));
                    }
                    finally
                    {
                        model.MultimodalInjector.ClearPreparedPromptState(requestId);
                    }
                    var generatedTokens = result.Tokens;
                    double prefillMs = result.PrefillMs;
                    double totalMs = result.TotalMs;
                    string output = model.Tokenizer.Decode(generatedTokens);
                    if (cfg.StopSequences != null && cfg.StopSequences.Count > 0)
                        (output, _) = new TokenSampler(cfg).CheckStopSequences(output);
                    double tokPerSec = generatedTokens.Count / Math.Max(totalMs / 1000.0, 1e-9);

                    _log.LogInformation(LogEventIds.ChatCompleted,
                        "jsonl batch [{RequestId}] tokens={Tokens} tokPerSec={TokensPerSec:F1} totalMs={TotalMs:F1} output={OutputPreview}",
                        id, generatedTokens.Count, tokPerSec, totalMs,
                        LogContent.Of(LoggingExtensions.SanitizeForLog(output, maxLength: 320)));

                    var resultObj = new Dictionary<string, object>
                    {
                        ["id"] = id,
                        ["output"] = output,
                        ["tokens_generated"] = generatedTokens.Count,
                        ["prefill_ms"] = Math.Round(prefillMs, 2),
                        ["total_ms"] = Math.Round(totalMs, 2),
                        ["tokens_per_second"] = Math.Round(tokPerSec, 2),
                    };
                    results.Add(JsonSerializer.Serialize(resultObj));
                    completed++;
                }
                catch (Exception ex)
                {
                    _log.LogError(LogEventIds.ChatFailed, ex,
                        "jsonl batch line {LineNumber} request {RequestId} failed: {Error}",
                        lineIdx + 1, id, ex.Message);
                    var errorObj = new Dictionary<string, object>
                    {
                        ["id"] = id,
                        ["error"] = ex.Message,
                    };
                    results.Add(JsonSerializer.Serialize(errorObj));
                }
            }

            totalSw.Stop();

            _log.LogInformation(LogEventIds.CliBatchProgress,
                "jsonl batch completed {Completed}/{Total} requests in {ElapsedSec:F1}s",
                completed, total, totalSw.Elapsed.TotalSeconds);

            if (outputFile != null)
            {
                File.WriteAllLines(outputFile, results);
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "Results written to {OutputFile} ({ResultCount} results)", outputFile, results.Count);
            }
            else
            {
                Console.WriteLine("\n=== Results (JSONL) ===");
                foreach (var r in results)
                    Console.WriteLine(r);
            }
        }

        static List<ChatMessage> ParseMessages(JsonElement root)
        {
            var messages = new List<ChatMessage>();

            if (root.TryGetProperty("messages", out var msgsArr) && msgsArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var msg in msgsArr.EnumerateArray())
                {
                    var cm = new ChatMessage
                    {
                        Role = msg.TryGetProperty("role", out var r) ? r.GetString() : "user",
                        Content = msg.TryGetProperty("content", out var c) ? c.GetString() : "",
                    };
                    if (msg.TryGetProperty("images", out var imgs) && imgs.ValueKind == JsonValueKind.Array)
                        cm.ImagePaths = imgs.EnumerateArray().Select(e => e.GetString()).ToList();
                    if (msg.TryGetProperty("audios", out var auds) && auds.ValueKind == JsonValueKind.Array)
                        cm.AudioPaths = auds.EnumerateArray().Select(e => e.GetString()).ToList();
                    if (msg.TryGetProperty("is_video", out var isv))
                        cm.IsVideo = isv.GetBoolean();
                    messages.Add(cm);
                }
            }
            else if (root.TryGetProperty("prompt", out var prompt))
            {
                messages.Add(new ChatMessage { Role = "user", Content = prompt.GetString() });
            }

            return messages;
        }

        static List<string> ParseStringList(JsonElement root, string key)
        {
            if (!root.TryGetProperty(key, out var arr) || arr.ValueKind != JsonValueKind.Array)
                return null;
            var list = arr.EnumerateArray().Select(e => e.GetString()).Where(s => s != null).ToList();
            return list.Count > 0 ? list : null;
        }

        /// <summary>
        /// Optional cap on the number of PDF pages read, from the <c>TS_PDF_MAX_PAGES</c>
        /// environment variable. Returns 0 (all pages) when unset or invalid.
        /// </summary>
        static int ResolvePdfMaxPages()
        {
            string raw = Environment.GetEnvironmentVariable("TS_PDF_MAX_PAGES");
            if (!string.IsNullOrWhiteSpace(raw) && int.TryParse(raw, out int v) && v > 0)
                return v;
            return 0;
        }

        /// <summary>The <c>--mmproj</c> value that loads no projector, as on the server.</summary>
        internal const string NoProjector = "none";

        /// <summary>
        /// True when the <c>--mmproj</c> value is <see cref="NoProjector"/>: no projector is
        /// loaded and none is looked up beside the model. Case-insensitive, exactly like the
        /// server's check, so one config file means the same thing to both hosts.
        /// </summary>
        internal static bool IsProjectorDisabled(string mmProjArg)
            => string.Equals(mmProjArg, NoProjector, StringComparison.OrdinalIgnoreCase);

        /// <summary>
        /// Report a refused projector load the way a refused model load is reported: the
        /// reason on one stderr line and <see cref="HostExitCodes.ModelLoadRefused"/>.
        /// </summary>
        private static void ReportProjectorRefusal(Exception ex, string projectorPath, string reason)
        {
            _log.LogError(LogEventIds.ModelLoadFailed,
                "Projector load refused: {MmProj}: {Reason}", projectorPath, reason);
            _log.LogDebug(LogEventIds.ModelLoadFailed, ex, "Projector load refused: {MmProj}", projectorPath);
            Console.Error.WriteLine(ModelLoadRefusal.FormatErrorLine(reason));
            Environment.ExitCode = HostExitCodes.ModelLoadRefused;
        }

        /// <summary>
        /// Whether to look for the model's companion projector when no <c>--mmproj</c> was
        /// named: never after <c>--mmproj none</c>, and otherwise when an input needs an
        /// encoder the model declares. A video's frames go to the VISION encoder (and its
        /// soundtrack to the audio encoder), so <c>--video</c> asks for vision too - it used
        /// to count only as audio, which left every vision-only family (Qwen 3.5/3.6,
        /// Mistral 3, GLM-5.x, ...) with "No vision encoder loaded" for its frames.
        /// </summary>
        internal static bool WantsCompanionProjector(
            bool projectorDisabled, string imagePath, string audioPath, string videoPath,
            bool visionCapable, bool audioCapable)
        {
            if (projectorDisabled)
                return false;
            bool wantsVision = (imagePath != null || videoPath != null) && visionCapable;
            bool wantsAudio = (audioPath != null || videoPath != null) && audioCapable;
            return wantsVision || wantsAudio;
        }

        /// <summary>
        /// Apply the sampling flag at <c>args[i]</c> to <paramref name="cfg"/>, advancing
        /// <paramref name="i"/> past its value and recording the field in
        /// <paramref name="pinned"/> so chat defaults never overwrite it. Returns false,
        /// leaving everything untouched, for any other token.
        ///
        /// Every name is the server's, and the penalty window is <c>--repeat-last-n</c> like
        /// the <c>repeat_last_n</c> request field and <c>TENSORSHARP_REPEAT_LAST_N</c>: a
        /// config file's keys ARE flags and one file is expected to drive either host, so
        /// the CLI must not be the host that silently drops one. The old CLI-only
        /// <c>--penalty-last-n</c> is refused up front by <see cref="RemovedCliFlags"/>.
        /// </summary>
        internal static bool TryParseSamplingFlag(string[] args, ref int i, SamplingConfig cfg, ref SamplingFields pinned)
        {
            // Spaced and lower-case: CliUsage.NormalizeOptionSpellings has already rewritten
            // --flag=value and any other case to this form before MainCore runs. A missing or
            // unreadable value is a configuration error, not an unhandled exception.
            string flag = args[i];
            switch (flag)
            {
                case "--temperature": cfg.Temperature = ReadFloat(args, ref i, flag); pinned |= SamplingFields.Temperature; return true;
                case "--top-k": cfg.TopK = ReadInt(args, ref i, flag); pinned |= SamplingFields.TopK; return true;
                case "--top-p": cfg.TopP = ReadFloat(args, ref i, flag); pinned |= SamplingFields.TopP; return true;
                case "--min-p": cfg.MinP = ReadFloat(args, ref i, flag); pinned |= SamplingFields.MinP; return true;
                case "--repeat-penalty": cfg.RepetitionPenalty = ReadFloat(args, ref i, flag); pinned |= SamplingFields.RepetitionPenalty; return true;
                case "--repeat-last-n": cfg.PenaltyLastN = ReadInt(args, ref i, flag); pinned |= SamplingFields.PenaltyLastN; return true;
                case "--presence-penalty": cfg.PresencePenalty = ReadFloat(args, ref i, flag); pinned |= SamplingFields.PresencePenalty; return true;
                case "--frequency-penalty": cfg.FrequencyPenalty = ReadFloat(args, ref i, flag); pinned |= SamplingFields.FrequencyPenalty; return true;
                case "--seed": cfg.Seed = ReadInt(args, ref i, flag); return true;
                case "--stop":
                    cfg.StopSequences ??= new List<string>();
                    cfg.StopSequences.Add(ReadValue(args, ref i, flag));
                    return true;
                default:
                    return false;
            }
        }

        private static string ReadValue(string[] args, ref int i, string flag)
        {
            if (i + 1 >= args.Length)
                throw new ArgumentException($"Missing value for option '{flag}'.");
            return args[++i];
        }

        private static float ReadFloat(string[] args, ref int i, string flag)
        {
            string value = ReadValue(args, ref i, flag);
            if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float parsed) || !float.IsFinite(parsed))
                throw new ArgumentException($"Invalid value for {flag}: '{value}'. Expected a number.");
            return parsed;
        }

        private static int ReadInt(string[] args, ref int i, string flag)
        {
            string value = ReadValue(args, ref i, flag);
            if (!int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsed))
                throw new ArgumentException($"Invalid value for {flag}: '{value}'. Expected an integer.");
            return parsed;
        }

        /// <summary>
        /// Resolve the sampling chain an interactive chat turn should use, in the
        /// same precedence order llama.cpp uses (common/common.cpp): built-in chat
        /// defaults, then the model's own <c>general.sampling.*</c> recommendations
        /// from the GGUF, then whatever the operator pinned on the command line.
        ///
        /// The CLI previously handed <see cref="SamplingConfig.Greedy"/> straight to
        /// the chat loop. Greedy decoding with every penalty disabled is why long
        /// answers degenerated into an endless repetition of the same phrase: the
        /// argmax map has fixed cycles, and nothing in the decode loop can leave one.
        /// Passing <c>--temperature 0</c> restores the old behaviour, repetition and
        /// all. Speculative decoding does not need it: the verify draws every row with
        /// the request's own sampler, so a sampled chat speculates as well as a greedy one.
        /// </summary>
        internal static void ResolveChatSamplingDefaults(
            SamplingConfig cfg, ref SamplingFields pinned, IModelArchitecture model)
        {
            if (cfg == null) return;

            // 1. Chat defaults for everything the operator did not pin. These match
            //    llama.cpp's default sampler chain (common/common.h) rather than the
            //    CLI's historical greedy config.
            if (!pinned.HasFlag(SamplingFields.Temperature)) cfg.Temperature = 0.8f;
            if (!pinned.HasFlag(SamplingFields.TopK)) cfg.TopK = 40;
            if (!pinned.HasFlag(SamplingFields.TopP)) cfg.TopP = 0.95f;
            if (!pinned.HasFlag(SamplingFields.MinP)) cfg.MinP = 0.05f;
            if (!pinned.HasFlag(SamplingFields.PenaltyLastN)) cfg.PenaltyLastN = 64;
            // NOTE: RepetitionPenalty is deliberately NOT defaulted here. The chat
            // config is seeded from SamplingConfig.Greedy, which sets it to 1.0
            // (disabled), and PenaltyLastN=64 above therefore penalises nothing -
            // which looks like an oversight but is exactly llama.cpp's default pair
            // (common/common.h: penalty_last_n=64, penalty_repeat=1.0), and matching
            // that chain is this method's stated contract. A 1.1 default was tried
            // while chasing an endless-repetition report on Qwen3.8-Flash-Next; the
            // real cause turned out to be a mid-sequence fused-path fallback that
            // reset the recurrent state (see Qwen4ExpModel.WarnIfQsaBudgetExceeded),
            // and once that was fixed the seed that looped no longer did. Operators
            // who want a penalty pass --repeat-penalty; a GGUF can also ask for one
            // via general.sampling.penalty_repeat, applied just below.

            // 2. The model's own recommendation wins over our generic defaults.
            string fromModel = model?.Config?.RecommendedSampling?.ApplyTo(cfg, pinned) ?? string.Empty;

            string summary =
                $"temp={cfg.Temperature.ToString("0.###", CultureInfo.InvariantCulture)} " +
                $"top_k={cfg.TopK} " +
                $"top_p={cfg.TopP.ToString("0.###", CultureInfo.InvariantCulture)} " +
                $"min_p={cfg.MinP.ToString("0.###", CultureInfo.InvariantCulture)} " +
                $"repeat_penalty={cfg.RepetitionPenalty.ToString("0.###", CultureInfo.InvariantCulture)}";
            Console.WriteLine(fromModel.Length > 0
                ? $"  Chat sampling: {summary} (GGUF general.sampling.*: {fromModel})"
                : $"  Chat sampling: {summary}");
            if (cfg.IsGreedy)
                Console.WriteLine("  NOTE: sampling resolved to greedy; long answers can repeat endlessly.");
        }

        internal static SamplingConfig ParseSamplingFromJson(JsonElement root, SamplingConfig fallback)
        {
            bool hasAny = false;
            var cfg = new SamplingConfig
            {
                Temperature = fallback.Temperature,
                TopK = fallback.TopK,
                TopP = fallback.TopP,
                MinP = fallback.MinP,
                RepetitionPenalty = fallback.RepetitionPenalty,
                // Copied like every other field: left out, a line that set any sampling
                // field silently lost the window --repeat-last-n asked for.
                PenaltyLastN = fallback.PenaltyLastN,
                PresencePenalty = fallback.PresencePenalty,
                FrequencyPenalty = fallback.FrequencyPenalty,
                Seed = fallback.Seed,
                StopSequences = fallback.StopSequences != null ? new List<string>(fallback.StopSequences) : null,
            };

            if (root.TryGetProperty("temperature", out var temp)) { cfg.Temperature = (float)temp.GetDouble(); hasAny = true; }
            if (root.TryGetProperty("top_k", out var tk)) { cfg.TopK = tk.GetInt32(); hasAny = true; }
            if (root.TryGetProperty("top_p", out var tp)) { cfg.TopP = (float)tp.GetDouble(); hasAny = true; }
            if (root.TryGetProperty("min_p", out var mp)) { cfg.MinP = (float)mp.GetDouble(); hasAny = true; }
            if (root.TryGetProperty("repetition_penalty", out var rp)) { cfg.RepetitionPenalty = (float)rp.GetDouble(); hasAny = true; }
            // The field name the server's OpenAI and Ollama request parsers read.
            if (root.TryGetProperty("repeat_last_n", out var rln)) { cfg.PenaltyLastN = rln.GetInt32(); hasAny = true; }
            if (root.TryGetProperty("presence_penalty", out var pp)) { cfg.PresencePenalty = (float)pp.GetDouble(); hasAny = true; }
            if (root.TryGetProperty("frequency_penalty", out var fp)) { cfg.FrequencyPenalty = (float)fp.GetDouble(); hasAny = true; }
            if (root.TryGetProperty("seed", out var sd)) { cfg.Seed = sd.GetInt32(); hasAny = true; }
            if (root.TryGetProperty("stop", out var st) && st.ValueKind == JsonValueKind.Array)
            {
                cfg.StopSequences = st.EnumerateArray().Select(e => e.GetString()).Where(s => s != null).ToList();
                hasAny = true;
            }

            return hasAny ? cfg : fallback;
        }

        /// <summary>--keep-source-size needs an image to keep the size of, and replaces --width/--height
        /// rather than combining with them (the pipeline refuses the pair as well, but only after the
        /// model has loaded).</summary>
        internal static void ValidateKeepSourceSize(bool keepSourceSize, int imageCount, int width, int height)
        {
            if (!keepSourceSize) return;
            if (imageCount == 0)
                throw new ArgumentException("--keep-source-size requires --image; it keeps the first image's width and height.");
            if (width != 0 || height != 0)
                throw new ArgumentException("--keep-source-size cannot be combined with --width/--height; it returns the first image's own size.");
        }

        /// <summary>--reference-floor's value: a whole number of pixels (the model checks its range).</summary>
        internal static int ParseReferenceFloor(string value)
        {
            if (!int.TryParse(value, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int floor))
                throw new ArgumentException($"--reference-floor takes a whole number of pixels (for example 512), not '{value}'.");
            return floor;
        }

        /// <summary>--reference-floor is MiniMax-H3-Image's: a model that does not take one (or one outside its range) is
        /// refused once the model is known, before any picture is read.</summary>
        internal static void ValidateReferenceFloor(int? floor, TensorSharp.Models.QwenImage.IImageGenerationModel model)
        {
            if (floor is not int value) return;
            if (model?.ReferenceFloorRange is not { } range)
                throw new ArgumentException("--reference-floor requires an image model that takes one (MiniMax-H3-Image); " +
                                            $"{model?.ImageModelFamily ?? "this model"} scales its references by its own rules.");
            if (value < range.Min || value > range.Max)
                throw new ArgumentException($"--reference-floor must be between {range.Min} and {range.Max} pixels " +
                                            $"({range.Max} is the model's own); got {value}.");
        }

        /// <summary>--reuse-reference-kv is MiniMax-H3-Image's: a model that does not take it is refused once the model is
        /// known, before any picture is read.</summary>
        internal static void ValidateReuseReferenceKv(bool reuse, TensorSharp.Models.QwenImage.IImageGenerationModel model)
        {
            if (!reuse) return;
            if (model is not { ReusesReferenceKv: true })
                throw new ArgumentException("--reuse-reference-kv requires an image model that takes it (MiniMax-H3-Image); " +
                                            $"{model?.ImageModelFamily ?? "this model"} computes every row every step.");
        }

        static void RunImageEdit(ModelBase model, TensorSharp.Models.QwenImage.IImageGenerationModel imageModel,
            IReadOnlyList<string> imagePaths, string prompt, string outputPath, int steps, float cfgScale, int seed,
            int width = 0, int height = 0, string negativePrompt = null, ImageMaskCliOptions imageMask = null,
            bool keepSourceSize = false, int? referenceFloor = null, bool reuseReferenceKv = false)
        {
            foreach (var path in imagePaths)
            {
                if (!File.Exists(path))
                    throw new ArgumentException($"Input image not found: {path}");
            }
            Console.WriteLine(imageModel is TensorSharp.Models.QwenImage21.QwenImage21DiffusionModel
                ? "=== Qwen-Image-2.1 ===" : $"=== {imageModel.ImageModelFamily} ===");
            for (int i = 0; i < imagePaths.Count; i++)
                Console.WriteLine($"  input{(imagePaths.Count > 1 ? $" {i + 1}" : "  ")}: {imagePaths[i]}");
            Console.WriteLine($"  prompt : {prompt}");
            Console.WriteLine($"  steps={steps} cfg={cfgScale} seed={seed} -> {outputPath}");

            var inputs = new List<TensorSharp.Models.QwenImage.RgbImage>();
            foreach (var path in imagePaths)
                inputs.Add(TensorSharp.Models.QwenImage.ImageIO.Load(path, preserveAlpha: true));
            var p = new TensorSharp.Models.QwenImage.QwenImageParams
            {
                Steps = steps,
                CfgScale = cfgScale,
                Seed = seed,
                Width = width,
                Height = height,
                NegativePrompt = negativePrompt ?? " ",
                KeepSourceSize = keepSourceSize,
                ReferenceFloor = referenceFloor,
                ReuseReferenceKv = reuseReferenceKv,
            };
            imageMask?.Apply(p);
            if (p.Mask != null)
                Console.WriteLine($"  mask   : {imageMask.Path} ({p.MaskMode}, feather={p.MaskFeather}, crop={p.MaskCrop})");
            if (width > 0 && height > 0)
                Console.WriteLine($"  explicit output size {width}x{height}");
            if (keepSourceSize)
                Console.WriteLine($"  keeping the source size {inputs[0].Width}x{inputs[0].Height}");
            if (referenceFloor is int floor)
                Console.WriteLine($"  reference floor {floor}: references keep their own size down to a {floor}-pixel short side");
            if (reuseReferenceKv)
                Console.WriteLine("  reference KV reuse: the steps after the first reuse the reference pictures' keys and values (approximate)");
            // The same generate_image span and duration metric the server records, named after the
            // model file. Nothing is current in the CLI, so the picture is the root of its own trace.
            using var image = TensorSharp.Models.QwenImage.ImageGenerationTelemetry.Start(
                TensorSharp.Runtime.Telemetry.GenAiRequestTelemetry.ModelNameFromPath(
                    model.ModelFilePaths is { Count: > 0 } files ? files[0] : null),
                CliTelemetry.BackendOf(model), generate: inputs.Count == 0);
            image.SetRequest(prompt, p, inputs.Count);
            // Ctrl+C stops the picture at its next phase, step or VAE tile row; a second one quits at once.
            using var interrupt = new CliMediaInterrupt();
            p.CancellationToken = interrupt.Token;
            p.OnStep = (_, total, _) => image.RecordStep(total);
            var sw = Stopwatch.StartNew();
            TensorSharp.Models.QwenImage.RgbImage output;
            try
            {
                output = inputs.Count == 0 ? imageModel.GenerateImage(prompt, p) : imageModel.EditImage(prompt, inputs, p);
                sw.Stop();
                TensorSharp.Models.QwenImage.ImageIO.SavePng(outputPath, output);
            }
            catch (OperationCanceledException) when (interrupt.Interrupted)
            {
                image.MarkCancelled();
                Console.Error.WriteLine($"Cancelled after {sw.Elapsed.TotalSeconds:F1}s; nothing was saved.");
                Environment.ExitCode = HostExitCodes.Interrupted;
                return;
            }
            catch (RequestRefusedException ex)
            {
                // The model declined the request before running it (the device cannot hold its phases): the operator's to
                // act on, like a refused load, so one error line and exit code 2 rather than a stack trace.
                // The stack trace stays available at --log-level debug, as for a refused load.
                image.MarkFailed(ex);
                _log.LogError(LogEventIds.CliFailed, "Request refused: {Reason}", ex.Message);
                _log.LogDebug(LogEventIds.CliFailed, ex, "Request refused");
                Console.Error.WriteLine(RequestRefusedException.FormatErrorLine(ex.Message));
                Environment.ExitCode = HostExitCodes.RequestRefused;
                return;
            }
            catch (Exception ex)
            {
                image.MarkFailed(ex);
                throw;
            }
            image.SetResult(output.Width, output.Height);
            Console.WriteLine($"Saved {output.Width}x{output.Height} image to {outputPath} " +
                $"({sw.Elapsed.TotalSeconds:F1}s)");
        }

        static void RunVideoGeneration(TensorSharp.Models.Video.IVideoGenerationModel model,
            string prompt, string outputPath, int width, int height, int frames,
            int steps, float cfgScale, int seed, float flowShift, int fps, string negativePrompt,
            string sampler = null, string imagePath = null, int cfgCacheStride = 0,
            string endImagePath = null, IList<string> refImages = null, IList<string> refVideos = null,
            IList<string> refAudios = null, bool generateAudio = true, string videoMode = null,
            IList<string> refVideoAudios = null, IList<string> continuationVideos = null)
        {
            // A clip can take minutes; find out now, not after it, that it could not be saved.
            if (VideoOutputError(outputPath) is string outputError)
            {
                _log.LogError(LogEventIds.CliFailed, "cli.video-export-unavailable {Error}", outputError);
                Console.Error.WriteLine("Configuration error: " + outputError);
                Environment.ExitCode = HostExitCodes.ConfigurationError;
                return;
            }
            Console.WriteLine(imagePath != null ? "=== Image-to-Video ===" : "=== Text-to-Video ===");
            Console.WriteLine($"  prompt : {prompt}");
            if (imagePath != null)
            {
                if (!File.Exists(imagePath))
                {
                    Console.Error.WriteLine($"Conditioning image not found: {imagePath}");
                    return;
                }
                Console.WriteLine($"  image  : {imagePath}");
            }
            if (endImagePath != null)
            {
                if (!File.Exists(endImagePath))
                {
                    Console.Error.WriteLine($"End-frame conditioning image not found: {endImagePath}");
                    return;
                }
                Console.WriteLine($"  end    : {endImagePath}");
            }
            foreach (var r in refImages ?? (IList<string>)Array.Empty<string>())
                Console.WriteLine($"  ref-img: {r}");
            foreach (var r in refVideos ?? (IList<string>)Array.Empty<string>())
                Console.WriteLine($"  ref-vid: {r}");
            foreach (var r in refAudios ?? (IList<string>)Array.Empty<string>())
                Console.WriteLine($"  ref-aud: {r}");
            foreach (var r in refVideoAudios ?? (IList<string>)Array.Empty<string>())
                Console.WriteLine($"  ref-vaud: {r}");
            foreach (var r in continuationVideos ?? (IList<string>)Array.Empty<string>())
            {
                if (!File.Exists(r))
                {
                    Console.Error.WriteLine($"Video continuation source not found: {r}");
                    return;
                }
                Console.WriteLine($"  continue: {r}");
            }
            Console.WriteLine($"  -> {outputPath}");

            var p = new TensorSharp.Models.Video.VideoGenerationParams
            {
                Width = width,
                Height = height,
                Frames = frames,
                Steps = steps,
                CfgScale = cfgScale,
                Seed = seed,
                FlowShift = flowShift,
                Fps = fps,
                NegativePrompt = negativePrompt,
                Sampler = sampler,
                ImagePath = imagePath,
                CfgCacheStride = cfgCacheStride,
                EndImagePath = endImagePath,
                ReferenceImagePaths = refImages,
                ReferenceVideoPaths = refVideos,
                ContinuationVideoPaths = continuationVideos,
                ReferenceAudioPaths = refAudios,
                ReferenceVideoAudioPaths = refVideoAudios,
                GenerateAudio = generateAudio,
                Mode = videoMode,
            };
            // The clip's generate_video span and duration metric, recorded as the server records
            // its clips: the phases, stages and denoising steps come from the model's progress
            // reports, and saving is the clip's video.export child. Nothing is current in the
            // CLI, so the clip is the root of its own trace. The helper's one log line per phase
            // is for following a long clip in an exported log; with logs not exported it is left
            // out, so the console reads as it always has.
            // Named after the model file, as the server names its clips and the CLI its chat
            // requests, so a dashboard groups the CLI's and the server's clips of one model.
            using var clip = TensorSharp.Models.Video.VideoClipTelemetry.Start(
                TensorSharp.Runtime.Telemetry.GenAiRequestTelemetry.ModelNameFromPath(
                    model is ModelBase loaded && loaded.ModelFilePaths is { Count: > 0 } files ? files[0] : null),
                CliTelemetry.BackendOf(model), p, prompt);
            // Ctrl+C stops the clip at its next phase or step (LTX 2.5 and MiniMax-H3 take the token; every model's step
            // report checks it); a second one quits at once.
            using var interrupt = new CliMediaInterrupt();
            p.CancellationToken = interrupt.Token;
            p.OnStep = (_, _) => interrupt.Token.ThrowIfCancellationRequested();
            var sw = Stopwatch.StartNew();
            TensorSharp.Models.WanVideo.GeneratedVideo video;
            try
            {
                // The helper records the cancellation on the clip.
                video = TensorSharp.Models.Video.VideoGenerationTelemetry.Generate(model, prompt, p, clip,
                    TensorSharp.Runtime.Telemetry.TensorSharpTelemetry.LogsExported ? _log : null);
            }
            catch (OperationCanceledException) when (interrupt.Interrupted)
            {
                Console.Error.WriteLine($"Cancelled after {sw.Elapsed.TotalSeconds:F1}s; nothing was saved.");
                Environment.ExitCode = HostExitCodes.Interrupted;
                return;
            }
            // The export has no step to stop at: Ctrl+C ends the process during it, as it always did.
            interrupt.Dispose();
            // Ends when this method returns, once the frames and the WAV sidecar are written.
            using var export = CliVideoExport.Start(clip, outputPath, video.Frames?.Length ?? 0);
            sw.Stop();
            try
            {
                export.Saved(SaveGeneratedVideo(video, outputPath, sw.Elapsed));
            }
            catch (Exception ex)
            {
                // A clip that could not be saved did not complete: record it as the server does,
                // then let the failure take its usual course.
                clip.MarkFailed(ex);
                throw;
            }
        }

        /// <summary>Why a clip could not be saved to <paramref name="outputPath"/> on this
        /// machine, or null. Only an MP4 needs an encoder (FFmpeg, or OpenCV, which has no
        /// Windows on Arm build); an output ending in .png is written as PNG files.</summary>
        internal static string VideoOutputError(string outputPath) =>
            !outputPath.EndsWith(".png", StringComparison.OrdinalIgnoreCase)
            && TensorSharp.Models.WanVideo.VideoIO.Mp4ExportUnavailableReason() is string reason
                ? reason + " Or pass --output <name>.png to save the frames as PNG files."
                : null;

        /// <summary>Write a generated clip to <paramref name="outputPath"/>: the soundtrack's WAV
        /// first, so an MP4 export that fails still leaves it, then the frames as an MP4, or as
        /// PNG files when the path ends in .png. Returns the codec written ("png" for PNG files),
        /// which the caller reports on the clip's video.export span.</summary>
        internal static string SaveGeneratedVideo(TensorSharp.Models.WanVideo.GeneratedVideo video, string outputPath, TimeSpan elapsed)
        {
            // Keep the original PCM alongside the encoded MP4, including when
            // the platform's video writer cannot mux the soundtrack.
            if (video.Audio is { ChannelCount: > 0, SampleCount: > 0 })
            {
                string wavPath = Path.ChangeExtension(outputPath, ".wav");
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(wavPath)) ?? ".");
                TensorSharp.Models.Video.WavWriter.Write(wavPath, video.Audio.Channels, video.Audio.SampleRate);
                Console.WriteLine($"Saved {video.Audio.ChannelCount}-channel " +
                    $"{video.Audio.SampleRate} Hz audio ({video.Audio.DurationSeconds:F2}s) to {wavPath}");
            }

            string codec;
            if (outputPath.EndsWith(".png", StringComparison.OrdinalIgnoreCase))
            {
                // Single-frame (text-to-image) convenience: --output out.png writes the
                // first frame as a PNG (additional frames as out_00001.png, ...).
                TensorSharp.Models.QwenImage.ImageIO.SavePng(outputPath, video.Frames[0]);
                for (int i = 1; i < video.Frames.Length; i++)
                    TensorSharp.Models.QwenImage.ImageIO.SavePng(
                        Path.ChangeExtension(outputPath, null) + $"_{i:D5}.png", video.Frames[i]);
                codec = "png";
            }
            else
            {
                codec = TensorSharp.Models.WanVideo.VideoIO.SaveMp4(outputPath, video.Frames, video.Fps, video.Audio, out bool audioMuxed);
                if (audioMuxed) Console.WriteLine("  Generated soundtrack included in the MP4.");
            }
            Console.WriteLine($"Saved {video.Frames[0].Width}x{video.Frames[0].Height} x {video.Frames.Length} frames " +
                $"({codec}, {video.Fps} fps, seed {video.Seed}) to {outputPath} in {elapsed.TotalSeconds:F1}s");
            return codec;
        }

        static void RunDiffusion(DiffusionGemmaModel model, string rawText, string systemPrompt,
            int maxTokens, string outputFile, int steps, int seed, int blocks,
            List<string> imagePaths = null)
        {
            var messages = new List<ChatMessage>();
            if (!string.IsNullOrEmpty(systemPrompt))
                messages.Add(new ChatMessage { Role = "system", Content = systemPrompt });
            messages.Add(new ChatMessage
            {
                Role = "user",
                Content = rawText,
                ImagePaths = imagePaths is { Count: > 0 } ? imagePaths : null,
            });

            string rendered = PromptRenderer.Render(
                model.Config.ChatTemplate, messages, addGenerationPrompt: true,
                architecture: model.Config.Architecture);

            List<int> promptTokenList = new(model.Tokenizer.Encode(rendered, addSpecial: true));
            if (imagePaths is { Count: > 0 })
            {
                // Same two steps the server's diffusion path takes: expand each rendered
                // <|image> into [BOI] + N soft rows + [EOI] (N is the encoder's own row
                // count), then hand the projected rows to the model so the prefill
                // overwrites those placeholder rows. One sequence, no batching, so the
                // queue can be filled immediately before Generate prefills the prompt.
                promptTokenList = model.MultimodalInjector.ProcessPromptTokens(messages, promptTokenList);
                if (!model.MultimodalInjector.QueuePromptEmbeddings(0))
                {
                    Console.Error.WriteLine(
                        "The image produced no vision embeddings; refusing to answer about an image the model never saw.");
                    return;
                }
            }

            var promptTokens = promptTokenList.ToArray();

            int canvas = model.CanvasLength;
            int nBlocks = blocks > 0 ? blocks : Math.Max(1, (Math.Max(1, maxTokens) + canvas - 1) / canvas);

            var p = new DiffusionEbParams
            {
                MaxDenoisingSteps = steps,
                Seed = seed,
                MaxBlocks = nBlocks,
            };

            Console.WriteLine();
            Console.WriteLine("=== DiffusionGemma generation ===");
            Console.WriteLine($"Prompt tokens: {promptTokens.Length}, canvas={canvas}, max_steps={steps}, blocks={nBlocks}, seed={seed}, self_conditioning={model.SelfConditioningEnabled}");

            var sampler = new DiffusionGemmaSampler(model);
            var sw = Stopwatch.StartNew();
            int totalSteps = 0;
            var generated = sampler.Generate(promptTokens, p, (block, step, total, _) =>
            {
                totalSteps++;
                Console.Write($"\rblock {block + 1}/{nBlocks}  step {step + 1}/{total}  (elapsed {sw.Elapsed.TotalSeconds:F1}s)   ");
            });
            sw.Stop();
            Console.WriteLine();

            string output = model.Tokenizer.Decode(generated);
            Console.WriteLine();
            Console.WriteLine("=== Output ===");
            Console.WriteLine(output);
            Console.WriteLine();
            Console.WriteLine("=== Stats ===");
            Console.WriteLine($"Generated {generated.Count} tokens in {totalSteps} forward steps over {nBlocks} block(s).");
            Console.WriteLine($"Total time: {sw.Elapsed.TotalSeconds:F2}s; {sw.Elapsed.TotalMilliseconds / Math.Max(1, totalSteps):F1} ms/step.");
            model.PrintForwardTiming();

            if (outputFile != null)
            {
                File.WriteAllText(outputFile, output);
                Console.WriteLine($"Wrote output to {outputFile}");
            }
        }

        /// <summary>
        /// Run skill/tool rounds on one engine, reusing their shared radix prefix and
        /// splicing assistant token IDs into each subsequent prompt.
        /// </summary>
        static string RunInferenceWithSkills(
            ModelBase model, string rawText, List<string> imagePaths, int maxTokens,
            List<string> audioPaths, bool isVideo, SamplingConfig samplingConfig,
            bool enableThinking, List<ToolFunction> tools, bool preserveAllInput,
            int specDraftMax, float specDraftConfMin, string systemPrompt,
            SkillToolContext skillContext, int maxRounds, bool toolResultsRendered,
            List<ToolFunction> clientTools = null, CliInferenceSession inference = null,
            List<string> videoFilePaths = null)
        {
            var specSettings = SpeculativeDecodingOptions.Resolve(specDraftMax, specDraftConfMin);
            using var ownedInference = inference == null
                ? new CliInferenceSession(model,
                    SchedulerConfig.FromEnvironment().WithSpeculation(specSettings), _log) : null;
            inference ??= ownedInference;
            var priorTurns = new List<ChatMessage>();
            string result = string.Empty;

            int rounds = Math.Max(1, maxRounds);
            for (int round = 1; round <= rounds; round++)
            {
                ParsedOutput parsed = null;
                List<int> rawTokens = null;
                string rawTrailingWhitespace = null;
                result = RunInference(model, rawText, imagePaths, maxTokens, audioPaths,
                    isVideo: isVideo, samplingConfig: samplingConfig,
                    enableThinking: enableThinking, tools: tools,
                    preserveAllInput: preserveAllInput,
                    specDraftMax: specDraftMax, specDraftConfMin: specDraftConfMin,
                    systemPrompt: systemPrompt,
                    priorTurns: priorTurns.Count > 0 ? priorTurns : null,
                    onParsed: p => parsed = p, inference: inference, videoFilePaths: videoFilePaths,
                    onGenerated: (tokens, whitespace) => { rawTokens = tokens; rawTrailingWhitespace = whitespace; });

                // Three ways, so a name nobody declared is answered here rather than
                // dropped: returning at this point handed the operator whatever prose
                // preceded the call, which for a reasoning model is nothing at all.
                // The context, so an MCP server's tool counts as the host's own and is run here;
                // without it every mcp__ call was handed back to the operator unrun.
                SkillTools.Partition(
                    parsed?.ToolCalls, clientTools,
                    out var builtInCalls, out _, out var unknownCalls, skillContext);
                if (builtInCalls.Count == 0 && unknownCalls.Count == 0)
                    return result;

                var calls = parsed.ToolCalls;

                priorTurns.Add(new ChatMessage
                {
                    Role = "assistant",
                    Content = parsed.Content ?? string.Empty,
                    Thinking = string.IsNullOrEmpty(parsed.Thinking) ? null : parsed.Thinking,
                    ToolCalls = new List<ToolCall>(calls),
                    RawOutputTokens = rawTokens,
                    RawPromptTrailingWhitespace = rawTrailingWhitespace,
                });

                var roundResults = new List<(string Content, string Tool, string Picture)>();
                foreach (var call in unknownCalls)
                {
                    _log.LogWarning(LogEventIds.SkillToolInvoked,
                        "cli.skills.tool round={Round} tool={Tool} skill={SkillId} path={Path} ok={Ok} bytes={Bytes}",
                        // A name no tool declares is whatever the model wrote, so it is content.
                        round, LogContent.Of(call.Name ?? "-"), "-", "-", false, 0);
                    Console.Error.WriteLine($"[tool call] {call.Name} (no such tool)");
                    roundResults.Add((
                        SkillTools.DescribeUnknownTool(
                            call.Name,
                            tools,
                            skillContext?.Reachable.Select(skill => skill.Id).ToList()),
                        call.Name, null));
                }

                foreach (var call in builtInCalls)
                {
                    var toolResult = SkillTools.Execute(call, skillContext);
                    _log.LogInformation(LogEventIds.SkillToolInvoked,
                        "cli.skills.tool round={Round} tool={Tool} skill={SkillId} path={Path} ok={Ok} bytes={Bytes}",
                        // The resource path is the model's argument (a file it chose).
                        round, call.Name, toolResult.SkillId ?? "-", LogContent.Of(toolResult.ResourcePath ?? "-"),
                        toolResult.Ok, toolResult.Content?.Length ?? 0);
                    Console.Error.WriteLine(
                        $"[skill] {call.Name} {toolResult.SkillId ?? "?"} {toolResult.ResourcePath ?? string.Empty}"
                        + (toolResult.Ok ? string.Empty : " (failed)"));
                    roundResults.Add((toolResult.Content, call.Name, toolResult.Picture));
                }

                // The last round's results are followed by the note that ends the loop, and
                // are fitted with it: added after the fit, it could push the final prompt
                // past the window.
                AddSkillResultsWithinContext(model, rawText, imagePaths, audioPaths, isVideo, systemPrompt,
                    priorTurns, roundResults, tools, enableThinking, maxTokens, toolResultsRendered, round,
                    SkillRoundTrailingNote(round, rounds, toolResultsRendered), videoFilePaths);
            }

            _log.LogWarning(LogEventIds.SkillLoopCapped,
                "cli.skills.loop.capped rounds={Rounds}", maxRounds);
            return RunInference(model, rawText, imagePaths, maxTokens, audioPaths,
                isVideo: isVideo, samplingConfig: samplingConfig,
                enableThinking: enableThinking, tools: tools,
                preserveAllInput: preserveAllInput,
                specDraftMax: specDraftMax, specDraftConfMin: specDraftConfMin,
                systemPrompt: systemPrompt, priorTurns: priorTurns, inference: inference,
                videoFilePaths: videoFilePaths);
        }

        /// <summary>The note that ends the skills loop, placed after the last round's results
        /// so it is fitted with them; null on every earlier round.</summary>
        internal static ChatMessage SkillRoundTrailingNote(int round, int rounds, bool toolResultsRendered) =>
            round == rounds
                ? BuildSkillResultMessage(toolResultsRendered,
                    "Error: the limit on skill lookups for this turn has been reached. Answer now using what you "
                    + "have already read, and say which part you could not check.", null)
                : null;

        /// <summary>
        /// Append one round's tool results to <paramref name="priorTurns"/>, shortened where
        /// the next round's prompt would otherwise leave less than the reply's share of the
        /// context window (<see cref="TensorSharp.Server.Skills.ToolResultContextBudget"/>).
        /// A 20 KB SKILL.md read by a model with MAX_CONTEXT=4096 made the next prompt 6,418
        /// tokens and aborted the run; each result now keeps what fits and says what was cut.
        /// The limit is <see cref="SkillRoundPromptLimit"/>. <paramref name="trailing"/>, when
        /// set, follows the results and is counted with them.
        /// </summary>
        internal static void AddSkillResultsWithinContext(
            ModelBase model, string rawText, List<string> imagePaths, List<string> audioPaths, bool isVideo,
            string systemPrompt, List<ChatMessage> priorTurns, List<(string Content, string Tool, string Picture)> results,
            List<ToolFunction> tools, bool enableThinking, int maxTokens, bool toolResultsRendered, int round,
            ChatMessage trailing = null, List<string> videoFilePaths = null)
        {
            int firstResult = priorTurns.Count;
            void Place(IReadOnlyList<string> contents)
            {
                priorTurns.RemoveRange(firstResult, priorTurns.Count - firstResult);
                for (int i = 0; i < results.Count; i++)
                    priorTurns.Add(BuildSkillResultMessage(toolResultsRendered, contents[i], results[i].Tool, results[i].Picture));
                if (trailing != null)
                    priorTurns.Add(trailing);
            }

            var contents = results.Select(r => r.Content ?? string.Empty).ToList();
            // In place before the limit is measured: the rows of their pictures count.
            Place(contents);
            int context = model.MaxContextLength;
            if (context <= 1 || results.Count == 0)
                return;

            var renderer = new KVCachePromptRenderer(PromptRenderer);
            List<int> Render(List<ChatMessage> messages) => renderer.RenderToTokens(
                model.Tokenizer, model.Config.ChatTemplate, messages,
                model.Config.Architecture, addGenerationPrompt: true,
                tools: tools, enableThinking: enableThinking, reasoningEffort: CliReasoningEffort);
            List<ChatMessage> NextRound() =>
                BuildInferenceMessages(model, systemPrompt, rawText, imagePaths, audioPaths, isVideo, priorTurns, videoFilePaths);

            int promptLimit = SkillRoundPromptLimit(model, maxTokens, NextRound(), Render);
            IReadOnlyList<string> fitted = TensorSharp.Server.Skills.ToolResultContextBudget.Fit(
                contents, promptLimit, context,
                candidate =>
                {
                    Place(candidate);
                    return Render(NextRound()).Count;
                },
                out bool truncated);
            Place(fitted);
            if (truncated)
            {
                _log.LogWarning(LogEventIds.PromptTruncated,
                    "cli.skills.results.truncated round={Round} results={Results} bytes={Bytes} keptBytes={KeptBytes} promptLimit={PromptLimit} contextLimit={ContextLimit}",
                    round, results.Count, contents.Sum(c => c.Length), fitted.Sum(c => c.Length), promptLimit, context);
                Console.Error.WriteLine(
                    $"[skill] result shortened to fit the {context}-token context window (MAX_CONTEXT)");
            }
        }

        /// <summary>
        /// The longest prompt a skills round's <paramref name="render"/> may produce: the context
        /// window less the reply's share (the server's <c>HistoryCompactionReserve</c>: the
        /// requested reply, at most a quarter of the window) and less the rows the prefill adds
        /// for the media <paramref name="messages"/> carry. The template writes one placeholder
        /// per picture, clip or video frame and the multimodal injector grows each to its
        /// encoder's rows - hundreds for one Qwen-VL photo - so a limit on the rendered prompt
        /// alone let a round with an image fit its results to the window and still be refused.
        /// Measured once per round with a throwaway preparation: the rows do not depend on the
        /// results' text, and an encoded picture is kept for the round's own prefill.
        /// </summary>
        internal static int SkillRoundPromptLimit(ModelBase model, int maxTokens, List<ChatMessage> messages,
            Func<List<ChatMessage>, List<int>> render)
        {
            int context = model.MaxContextLength;
            int limit = context - TensorSharp.Server.ChatGenerationPipeline.HistoryCompactionReserve(
                Math.Max(1, maxTokens), context);
            if (!messages.Any(m => m?.ImagePaths is { Count: > 0 } || m?.AudioPaths is { Count: > 0 }))
                return limit;

            List<int> rendered = render(messages);
            string requestId = $"cli-measure-{Guid.NewGuid():N}";
            try
            {
                int expanded = model.MultimodalInjector.ProcessPromptTokens(
                    messages, new List<int>(rendered), requestId).Count;
                // At least 1: Fit reads zero or less as no limit at all, and media that fill the
                // window on their own still leave the results nothing but their shortest form.
                return Math.Max(1, limit - Math.Max(0, expanded - rendered.Count));
            }
            finally
            {
                model.MultimodalInjector.ClearPreparedPromptState(requestId);
            }
        }

        /// <summary>The prompt that a model made for spoken conversations (Sophon-Realtime) has in a run or a chat without
        /// <c>--system</c>, or null, and whether it takes the place of the skills and tools. One that uses them has only its name
        /// before them. Under the whole prompt another calls none, so none is offered beside it, and a chat that asks for some goes
        /// without it (as in the server's web chat).</summary>
        /// <param name="skills">The skills asked for.</param>
        /// <param name="offersSkills">There are skills to offer unasked.</param>
        internal static (string Prompt, bool InPlaceOfTools) OwnPrompt(ModelBase model, IReadOnlyCollection<Skill> skills, bool offersSkills,
            ICodeRunner codeRunner, List<ToolFunction> tools, TensorSharp.AgentHost.Mcp.McpToolHost mcp, string language)
        {
            if (model is not TensorSharp.Models.Audio.ISpeechOutputModel speaker || speaker.SpokenReplySystemPrompt(language) is not { } prompt)
                return default;
            string assistant = speaker.AssistantSystemPrompt;
            bool asked = skills is { Count: > 0 } || codeRunner != null || tools is { Count: > 0 } || mcp is { HasTools: true };
            return asked || (assistant != null && offersSkills) ? (assistant, false) : (prompt, true);
        }

        /// <summary>The messages one single-shot round renders: the system turn, the user's
        /// request, and the assistant/tool exchanges earlier rounds produced.</summary>
        static List<ChatMessage> BuildInferenceMessages(ModelBase model, string systemPrompt, string rawText,
            List<string> imagePaths, List<string> audioPaths, bool isVideo, List<ChatMessage> priorTurns,
            List<string> videoFilePaths = null)
        {
            var messages = new List<ChatMessage>();
            if (!string.IsNullOrWhiteSpace(systemPrompt))
                messages.Add(new ChatMessage { Role = "system", Content = systemPrompt });
            // --video: imagePaths holds the frames extracted for families that see frames; the clip itself
            // (videoFilePaths) is what a family that samples video itself reads (LFM3-Omni: 2 fps + soundtrack).
            messages.Add(new ChatMessage
            {
                Role = "user", Content = rawText, ImagePaths = imagePaths, AudioPaths = audioPaths, IsVideo = isVideo,
                VideoFilePaths = videoFilePaths,
            });
            if (priorTurns != null)
                messages.AddRange(priorTurns);
            return ToolPictures.Hold(messages, ToolPictures.MostIn(model.MaxContextLength));
        }

        /// <summary>
        /// Wrap a skill tool result in the message shape this family renders. Mistral 3
        /// drops <c>role: "tool"</c> messages outright, so there the result is fed back
        /// as a user turn rather than vanishing from the prompt.
        /// </summary>
        static ChatMessage BuildSkillResultMessage(bool toolResultsRendered, string content, string tool, string picture = null)
        {
            if (toolResultsRendered)
                return new ChatMessage { Role = "tool", Content = content, ImagePaths = picture == null ? null : [picture] };

            string prefix = tool == null
                ? "Result of the skill lookup you requested:"
                : $"Result of your {tool} call:";
            return new ChatMessage { Role = "user", Content = prefix + "\n\n" + content };
        }

        /// <param name="systemPrompt">
        /// Rendered as a leading system turn. Until Agent Skills needed a system channel
        /// here, this path built a ONE-MESSAGE list containing only the user turn, so
        /// <c>--system</c> and <c>--system-file</c> were silently discarded on every
        /// single-shot run and only took effect in interactive chat.
        /// </param>
        /// <param name="priorTurns">
        /// Turns to append after the user message — the assistant/tool exchanges an
        /// Agent Skills lookup has already produced. Null for an ordinary single-shot run.
        /// </param>
        /// <param name="onParsed">
        /// Receives the final parse, so a caller can inspect tool calls without this
        /// method's string return type changing under every existing caller.
        /// </param>
        static string RunInference(ModelBase model, string rawText, List<string> imagePaths, int maxTokens,
            List<string> audioPaths = null, bool isVideo = false, SamplingConfig samplingConfig = null,
            bool enableThinking = false, List<ToolFunction> tools = null, bool silent = false,
            bool preserveAllInput = false, int specDraftMax = 0, float specDraftConfMin = -1f,
            string systemPrompt = null, List<ChatMessage> priorTurns = null,
            Action<ParsedOutput> onParsed = null, CliInferenceSession inference = null,
            Action<List<int>, string> onGenerated = null, List<string> videoFilePaths = null, CliSpeechRequest speech = null)
        {
            // A spoken reply: the system prompt says how (voice, interleaving), as the server's pipeline adds it. A language
            // the model's speech modes do not speak (LFM3-Omni's speak English only) is spoken from the text reply instead,
            // sentence by sentence, by its TTS prompt, and so is every reply of a model whose speech decoder reads text
            // (the server's SpeechReplyPath.Synthesized and Streamed).
            var speaker = speech != null ? (TensorSharp.Models.Audio.ISpeechOutputModel)model : null;
            string speechLanguage = null;
            CliSpeechRequest synthesized = null;
            if (speaker != null && speech.Options.Mode != TensorSharp.Models.Audio.SpeechReplyMode.Text)
            {
                speechLanguage = string.IsNullOrWhiteSpace(speech.Options.Language)
                    ? speaker.SpeechLanguageOf(rawText, null) : speech.Options.Language.Trim();
                if (speaker.SpeechReplyPathFor(speechLanguage) != TensorSharp.Models.Audio.SpeechReplyPath.Direct)
                {
                    synthesized = speech;
                    speech = null;
                    speaker = null;
                }
            }
            if (speaker != null && speaker.SpeechReplyInstruction(speech.Options) is { Length: > 0 } instruction)
                systemPrompt = string.IsNullOrWhiteSpace(systemPrompt) ? instruction : systemPrompt.TrimEnd() + "\n" + instruction;
            var messages = BuildInferenceMessages(model, systemPrompt, rawText, imagePaths, audioPaths, isVideo, priorTurns, videoFilePaths);

            var inputTokens = new KVCachePromptRenderer(PromptRenderer).RenderToTokens(
                model.Tokenizer, model.Config.ChatTemplate, messages, model.Config.Architecture,
                addGenerationPrompt: true, out _, out string trailingWhitespace,
                tools: tools, enableThinking: enableThinking, reasoningEffort: CliReasoningEffort);
            var sharedPrefix = ComputeSharedPrefix(model, messages, enableThinking, tools);
            _log.LogDebug(LogEventIds.ChatStarted,
                "cli.inference prompt tokens={Tokens}", inputTokens.Count);

            string requestId = $"cli-inference-{Guid.NewGuid():N}";
            var settings = SpeculativeDecodingOptions.Resolve(specDraftMax, specDraftConfMin);
            using var ownedInference = inference == null
                ? new CliInferenceSession(model, SchedulerConfig.FromEnvironment().WithSpeculation(settings), _log)
                : null;
            inference ??= ownedInference;
            try
            {
                if (imagePaths is { Count: > 0 } && !model.HasVisionEncoder())
                    _log.LogWarning(LogEventIds.HostConfiguration,
                        "No vision encoder loaded. Use --mmproj <projector.gguf|vision.safetensors> to supply the vision tower.");
                if (audioPaths is { Count: > 0 } && model is not IAudioCapableModel)
                    _log.LogWarning(LogEventIds.HostConfiguration, "This model has no audio path; the audio input will be ignored.");
                inputTokens = model.MultimodalInjector.ProcessPromptTokens(messages, inputTokens, requestId);
                if (preserveAllInput && model.MaxContextLength > 0
                    && (long)inputTokens.Count + (maxTokens >= CliInferenceSession.UnboundedMaxTokens ? 1 : maxTokens) > model.MaxContextLength)
                    throw new ContextLengthExceededException(inputTokens.Count, model.MaxContextLength,
                        $"The complete PDF requires {inputTokens.Count} prompt tokens plus a " +
                        $"{maxTokens}-token generation reserve, but the loaded model supports " +
                        $"{model.MaxContextLength} context tokens. No document content was truncated. " +
                        "Reduce --max-tokens, use a shorter PDF, or choose a model with a larger context window.");

                var cfg = WithReasoningEffortCap(model, samplingConfig ?? SamplingConfig.Greedy, maxTokens,
                    enableThinking, inputTokens);
                var sampler = new TokenSampler(cfg);
                var streamed = new List<int>();
                string trimmedAtStop = null;
                // A spoken reply opens its mode and is driven slot by slot; each frame's speech is taken as its
                // placeholder arrives.
                TensorSharp.Models.Audio.SpeechReplyDriver speechDriver = null;
                var speechPcm = new List<float>();
                if (speaker != null)
                {
                    int opening = speaker.SpeechOpeningToken(speech.Options.Mode);
                    if (opening >= 0) inputTokens = new List<int>(inputTokens) { opening };
                    speechDriver = speaker.CreateSpeechDriver(inputTokens, speech.Options);
                }
                using var ownedDriver = speechDriver;
                var speechClock = Stopwatch.StartNew();
                double firstAudioMs = -1;
                // A family that writes its tool's result itself ends the turn at its call.
                string promptTail = CliOutputParser.PromptTail(model.Config.Architecture, model.Config.ChatTemplate,
                    model.Tokenizer, inputTokens);
                ToolCallTurnEnd toolCallTurnEnd = ToolCallTurnEnd.For(model.Config.Architecture,
                    model.Config.ChatTemplate, enableThinking, tools, promptTail);
                bool Emit(int token)
                {
                    if (speechDriver != null && (token == speechDriver.FrameToken || speechDriver.IsControlToken(token)))
                    {
                        float[] samples = speechDriver.TakeAudio();
                        if (samples.Length > 0 && firstAudioMs < 0) firstAudioMs = speechClock.Elapsed.TotalMilliseconds;
                        speechPcm.AddRange(samples);
                        return true;
                    }
                    streamed.Add(token);
                    if (toolCallTurnEnd != null && toolCallTurnEnd.ObserveToken(model.Tokenizer, token))
                        return false;
                    if (cfg.StopSequences == null || cfg.StopSequences.Count == 0)
                        return true;
                    var (trimmed, shouldStop) = sampler.CheckStopSequences(model.Tokenizer.DecodeReply(streamed));
                    if (shouldStop)
                        trimmedAtStop = trimmed;
                    return !shouldStop;
                }
                var result = inference.Generate(inputTokens, maxTokens, cfg, Emit,
                    requestId: requestId, mediaSpans: model.MultimodalInjector.GetPreparedMediaSpans(requestId),
                    sharedPrefixTokens: CliSharedPrefix.MatchingLength(sharedPrefix, inputTokens),
                    promptTailCheckpointOptional: !TensorSharp.Server.ChatGenerationPipeline.ReasonsWhetherAsked(model.Config.Architecture, enableThinking, model.Config.ChatTemplate),
                    stepDriver: speechDriver);
                if (speechDriver != null)
                {
                    speechDriver.Complete();
                    speechPcm.AddRange(speechDriver.TakeAudio());
                    File.WriteAllBytes(speech.OutputPath, TensorSharp.Models.Lfm3.Lfm3SpeechAudio.Wav(speechPcm.ToArray(), speechDriver.SampleRate));
                    double seconds = speechPcm.Count / (double)speechDriver.SampleRate;
                    _log.LogInformation(LogEventIds.ChatCompleted,
                        "cli.speech wrote {Seconds:F2}s of speech ({Frames} frames, {Mode}) to {Path}; first audio after {FirstAudioMs:F0} ms, " +
                        "{Rtf:F1}x real time", seconds, speechDriver.Frames, speech.Options.Mode, speech.OutputPath, firstAudioMs,
                        seconds / Math.Max(1e-9, speechClock.Elapsed.TotalSeconds));
                    Console.WriteLine($"Wrote {seconds:F2}s of speech to {speech.OutputPath} (first audio after {firstAudioMs:F0} ms, " +
                        $"{seconds / Math.Max(1e-9, speechClock.Elapsed.TotalSeconds):F1}x real time)");
                    // The transcript: the text slots only (frames and control tokens are the schedule).
                    result = result with { Tokens = streamed };
                }
                onGenerated?.Invoke(result.Tokens, trailingWhitespace);
                if (!silent)
                {
                    _log.LogInformation(LogEventIds.CliBenchmark,
                        "cli.inference prefill complete: tokens={Tokens} ms={Ms:F1} radixReused={ReusedTokens}",
                        inputTokens.Count, result.PrefillMs, result.Completion.PrefixCacheReusedTokens);
                    _log.LogInformation(LogEventIds.CliBenchmark,
                        "cli.inference decode complete: tokens={Tokens} ms={Ms:F1} tokensPerSec={Tps:F1}",
                        result.Tokens.Count, result.DecodeMs, result.Tokens.Count / Math.Max(result.DecodeMs / 1000.0, 1e-9));
                    _log.LogInformation(LogEventIds.ChatCompleted,
                        "cli.inference finishReason={FinishReason} tokens={Tokens}",
                        trimmedAtStop != null ? "stop_sequence" : result.Completion.FinishReason, result.Tokens.Count);
                    model.PrintTimingStats();
                }
                string decoded = trimmedAtStop ?? model.Tokenizer.DecodeReply(result.Tokens);
                var parser = CliOutputParser.Create(model.Config.Architecture, enableThinking, tools, promptTail);
                bool parserRequired = OutputParserFactory.IsAlwaysRequired(model.Config.Architecture, model.Config.ChatTemplate);
                bool useParser = enableThinking || (tools != null && tools.Count > 0) || parserRequired;
                var parsed = useParser ? parser.Add(decoded, true) : new ParsedOutput { Content = decoded };
                onParsed?.Invoke(parsed);
                if (synthesized != null)
                    SpeakReply(model, parsed.Content ?? decoded, speechLanguage, synthesized);
                return useParser ? FormatParsedResult(parsed, enableThinking || parserRequired) : decoded;
            }
            finally
            {
                model.MultimodalInjector.ClearPreparedPromptState(requestId);
            }
        }

        /// <summary>
        /// A reply spoken from its text (<see cref="TensorSharp.Models.Audio.SpeechReplyPath.Synthesized"/>): each sentence of
        /// the reply's speakable text (<see cref="TensorSharp.Models.Audio.SpeechTextSegmenter"/>) by the model's TTS prompt, in
        /// the sentence's language, written as one WAV to the request's path. A speech decoder that reads the text itself
        /// (<see cref="TensorSharp.Models.Audio.SpeechReplyPath.Streamed"/>) gets it whole.
        /// </summary>
        static void SpeakReply(ModelBase model, string text, string language, CliSpeechRequest speech)
        {
            var tts = (TensorSharp.Models.Audio.ISpeechSynthesisModel)model;
            var speaker = (TensorSharp.Models.Audio.ISpeechOutputModel)model;
            var pieces = new List<string>();
            if (speaker.SpeechReplyPathFor(language) == TensorSharp.Models.Audio.SpeechReplyPath.Streamed)
            {
                if (!string.IsNullOrWhiteSpace(text)) pieces.Add(text);
            }
            else
            {
                var segmenter = new TensorSharp.Models.Audio.SpeechTextSegmenter();
                pieces.AddRange(segmenter.Append(text ?? string.Empty));
                pieces.AddRange(segmenter.Flush());
            }
            var clock = Stopwatch.StartNew();
            double firstAudioMs = -1;
            var pcm = new List<float>();
            int rate = tts.OutputSampleRate;
            for (int i = 0; i < pieces.Count; i++)
            {
                var audio = tts.SynthesizeStream(pieces[i], new TensorSharp.Models.Audio.SpeechSynthesisOptions
                {
                    Voice = speech.Options.Voice,
                    Language = speaker.SpeechLanguageOf(pieces[i], language),
                    Seed = speech.Options.Seed is uint seed ? unchecked(seed + (uint)i) : null,
                    Temperature = speech.Options.Temperature,
                }, _ =>
                {
                    if (firstAudioMs < 0) firstAudioMs = clock.Elapsed.TotalMilliseconds;
                });
                pcm.AddRange(audio.Channels[0]);
                rate = audio.SampleRate;
            }
            File.WriteAllBytes(speech.OutputPath, TensorSharp.Models.Lfm3.Lfm3SpeechAudio.Wav(pcm.ToArray(), rate));
            double seconds = pcm.Count / (double)rate;
            double rtf = seconds / Math.Max(1e-9, clock.Elapsed.TotalSeconds);
            _log.LogInformation(LogEventIds.ChatCompleted,
                "cli.speech wrote {Seconds:F2}s of speech (from the reply's text in {Pieces} pieces, language {Language}) to {Path}; " +
                "first audio after {FirstAudioMs:F0} ms of synthesis, {Rtf:F1}x real time", seconds, pieces.Count, language, speech.OutputPath,
                firstAudioMs, rtf);
            Console.WriteLine($"Wrote {seconds:F2}s of speech to {speech.OutputPath} ({(language == null ? "spoken from its text" : $"{pieces.Count} sentences spoken in {language}")}; " +
                $"first audio after {firstAudioMs:F0} ms, {rtf:F1}x real time)");
        }

        /// <summary>Why the speech flags cannot apply to this run (null: they can, or none is set): --speech-out needs a
        /// model that speaks with its speech decoder loaded, and a single-prompt run (not the REPL, a JSONL batch or a
        /// benchmark); --speech-mode / --speech-temperature need --speech-out or --tts.</summary>
        internal static string SpeechOutRefusal(ModelBase model, AudioCliOptions audio, bool interactive, bool batch, bool diagnostic)
        {
            if (audio.SpeechOut == null)
            {
                if (!audio.Tts && audio.SpeechTemperature.HasValue)
                    return "--speech-temperature applies to --tts or --speech-out; neither is set.";
                if (!audio.Tts && audio.SpeechMode != TensorSharp.Models.Audio.SpeechReplyMode.Interleaved)
                    return "--speech-mode applies to --speech-out, which is not set.";
                return null;
            }
            if (model is not TensorSharp.Models.Audio.ISpeechOutputModel speaker)
                return $"--speech-out needs a chat model that speaks (LFM3-Omni or Sophon-Realtime with its --mmproj); the loaded model ({model.Config?.Architecture}) does not.";
            if (!speaker.HasSpeechOutput)
                return $"--speech-out: {speaker.SpeechOutputUnavailableReason}";
            if (audio.Voice != null && !speaker.IsSpeechVoice(audio.Voice))
                return $"--voice '{audio.Voice}' is not one of the model's voices ({string.Join(", ", speaker.SpeechVoices)}).";
            if (interactive || batch || diagnostic)
                return "--speech-out speaks a single-prompt reply (--input / the default prompt); the interactive chat, JSONL batches and " +
                       "benchmarks do not write speech.";
            return null;
        }

        /// <summary>
        /// <paramref name="sampling"/> with <c>--reasoning-effort</c>'s cap on the reasoning, on a model whose prompt
        /// does not read the level (<see cref="TensorSharp.Server.ReasoningEffortControl.Budget"/>): low and medium close
        /// the block at <see cref="TensorSharp.Server.ReasoningEffortSupport.LowThinkingTokens"/> /
        /// <see cref="TensorSharp.Server.ReasoningEffortSupport.MediumThinkingTokens"/>
        /// tokens with the family's hand-over, as the server does. A single prompt has no thinking budget otherwise,
        /// so every other run is unchanged.
        /// </summary>
        /// <summary>The diagnostic modes' generation length when --max-tokens is not given (--test, --bench-kvcache,
        /// --multi-turn-test, DiffusionGemma's block count).</summary>
        internal const int DiagnosticDefaultMaxTokens = 100;

        /// <summary>The generation limit of a one-shot run, a chat or a JSONL row when --max-tokens is <paramref name="given"/>
        /// (-1: not given): as given, else none but the context window (<see cref="CliInferenceSession.UnboundedMaxTokens"/>),
        /// as a server request without max_tokens has. It was 100.</summary>
        internal static int GenerationMaxTokens(int given) => given >= 0 ? given : CliInferenceSession.UnboundedMaxTokens;

        internal static SamplingConfig WithReasoningEffortCap(ModelBase model, SamplingConfig sampling, int maxTokens,
            bool enableThinking, IReadOnlyList<int> promptTokens)
        {
            if (!enableThinking || CliReasoningEffort == null)
                return sampling;
            int cap = TensorSharp.Server.ReasoningEffortSupport.ApplyCap(0,
                TensorSharp.Server.ReasoningEffortSupport.For(model).ThinkingCapFor(CliReasoningEffort), maxTokens);
            if (cap <= 0)
                return sampling;
            return TensorSharp.Server.ChatGenerationPipeline.WithThinkingBudget(sampling, model.Tokenizer,
                model.Config.Architecture, cap, out _, enableThinking: true, promptTokens: promptTokens);
        }

        private static List<int> ComputeSharedPrefix(ModelBase model, IReadOnlyList<ChatMessage> messages,
            bool enableThinking, List<ToolFunction> tools = null)
        {
            string system = messages.Count > 0 && messages[0].Role == "system" ? messages[0].Content : null;
            try
            {
                return CliSharedPrefix.Compute(system, tools is { Count: > 0 }, (probe, generationPrompt) =>
                    model.Tokenizer.Encode(PromptRenderer.Render(model.Config.ChatTemplate,
                        new List<ChatMessage>(probe), addGenerationPrompt: generationPrompt,
                        architecture: model.Config.Architecture, tools: tools, enableThinking: enableThinking,
                        reasoningEffort: CliReasoningEffort),
                        addSpecial: true));
            }
            catch (Exception ex)
            {
                _log.LogDebug(LogEventIds.KvCacheReusePlan, ex,
                    "Could not establish a shared system prefix; keeping this request private");
                return new List<int>();
            }
        }

        // Per-turn upload manifest used by cli.inference.start. Each entry records
        // the saved file path, the saved filename (the path's leaf, which is the
        // unique identifier inside the upload directory) and the kind of media. The
        // shape mirrors TensorSharp.Server.ModelService.SerializeUploadsForLog so
        // operators see a uniform format whether they're inspecting CLI or server
        // logs.
        static string FormatUploadsForCli(List<string> imagePaths, List<string> audioPaths, string videoPath)
        {
            var entries = new List<object>();

            // When a video is supplied, imagePaths actually holds the per-frame images
            // extracted from the video. We tag those frames as "video_frame" and add a
            // separate "video" entry pointing at the original media file so the audit
            // trail captures both the source upload and its frame decomposition.
            bool isVideo = !string.IsNullOrEmpty(videoPath);
            if (isVideo)
            {
                entries.Add(new
                {
                    path = videoPath,
                    name = Path.GetFileName(videoPath),
                    mediaType = "video",
                });
            }

            string imageMediaType = isVideo ? "video_frame" : "image";
            AppendCliUploads(entries, imagePaths, imageMediaType);
            AppendCliUploads(entries, audioPaths, "audio");

            return entries.Count == 0
                ? "[]"
                : JsonSerializer.Serialize(entries, _cliUploadJsonOptions);
        }

        private static void AppendCliUploads(List<object> sink, List<string> paths, string mediaType)
        {
            if (paths == null || paths.Count == 0)
                return;

            foreach (var p in paths)
            {
                if (string.IsNullOrEmpty(p))
                    continue;
                sink.Add(new { path = p, name = Path.GetFileName(p), mediaType });
            }
        }

        // Keeps non-ASCII filenames readable in the log instead of expanding to
        // \uXXXX escapes; control characters are still escaped by JsonSerializer.
        private static readonly JsonSerializerOptions _cliUploadJsonOptions = new()
        {
            DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        static string FormatParsedResult(ParsedOutput parsed, bool showThinking)
        {
            var sb = new StringBuilder();
            if (showThinking && !string.IsNullOrEmpty(parsed.Thinking))
            {
                sb.AppendLine("\n--- Thinking ---");
                sb.AppendLine(parsed.Thinking.Trim());
                sb.AppendLine("--- End Thinking ---\n");
            }
            if (!string.IsNullOrEmpty(parsed.Content))
            {
                sb.Append(parsed.Content);
            }
            if (parsed.ToolCalls != null && parsed.ToolCalls.Count > 0)
            {
                sb.AppendLine("\n--- Tool Calls ---");
                foreach (var tc in parsed.ToolCalls)
                {
                    sb.AppendLine($"  Function: {tc.Name}");
                    sb.AppendLine($"  Arguments: {JsonSerializer.Serialize(tc.Arguments, new JsonSerializerOptions { WriteIndented = true })}");
                    sb.AppendLine();
                }
                sb.AppendLine("--- End Tool Calls ---");
            }
            return sb.ToString();
        }

        static void RunTests(ModelBase model, int maxTokens, string outputFile)
        {
            _log.LogInformation(LogEventIds.CliBenchmark, "Running verification tests");
            TestTokenizer(model);
            TestChatTemplate();
            TestInferenceWithOllamaComparison(model, maxTokens, outputFile);
        }

        /// <summary>
        /// Standalone inference benchmark: measures prefill and decode throughput without
        /// prompt rendering or output formatting overhead. The default greedy mode reports
        /// model-forward and host argmax time separately while retaining the end-to-end
        /// decode measurement. Fixed-token mode feeds a predetermined token stream so its
        /// timed decode is directly comparable to inference-only tools such as llama-bench;
        /// an untimed greedy chain still verifies deterministic model output.
        ///
        /// Optionally captures the first decode tokens after each prefill so the same
        /// benchmark can be run twice (e.g. before and after a change) and the outputs
        /// compared.
        /// </summary>
        internal static void RunBenchmark(
            ModelBase model,
            int prefillTokens,
            int decodeTokens,
            int runs,
            bool chunked = false,
            bool fixedTokens = false,
            bool randomTokens = false)
        {
            // Random ids are a fixed-token stream too: decode never samples.
            fixedTokens |= randomTokens;
            if (prefillTokens < 1)
                throw new ArgumentOutOfRangeException(nameof(prefillTokens), "Benchmark prefill tokens must be at least 1.");
            // 0 is legal and means "prefill only" — the llama-bench `pp<N>` shape.
            // TensorSharp.TestMatrix's pp512 / pp2048 cells pass exactly that, and
            // rejecting it made every prefill-only cell in the shipped default
            // feature set abort before the first forward.
            if (decodeTokens < 0)
                throw new ArgumentOutOfRangeException(nameof(decodeTokens), "Benchmark decode tokens cannot be negative.");
            if (runs < 1)
                throw new ArgumentOutOfRangeException(nameof(runs), "Benchmark runs must be at least 1.");

            string decodeMode = randomTokens ? "random-inference" : fixedTokens ? "fixed-inference" : "greedy-e2e";
            _log.LogInformation(LogEventIds.CliBenchmark,
                "inference benchmark starting: prefillTokens={PrefillTokens} decodeTokens={DecodeTokens} runs={Runs} chunked={Chunked} decodeMode={DecodeMode}",
                prefillTokens, decodeTokens, runs, chunked, decodeMode);

            // Build a synthetic prompt of `prefillTokens` tokens by repeating a stable token.
            // We pick a token id that's safely inside the vocab (not BOS/EOS/special).
            int vocab = model.Config.VocabSize;
            int syntheticSpan = Math.Max(1, Math.Min(17, vocab));
            int basisToken = Math.Max(0, Math.Min(100, vocab - syntheticSpan));
            int[] prefillIds = new int[prefillTokens];
            for (int i = 0; i < prefillTokens; i++)
                prefillIds[i] = basisToken + (i % syntheticSpan);

            // llama-bench advances decode with generated random token IDs rather
            // than scanning the vocabulary after every step. This deterministic
            // equivalent keeps token preparation out of the timed model call and
            // makes repeated TensorSharp runs directly comparable.
            int[] fixedDecodeIds = null;
            if (fixedTokens)
            {
                fixedDecodeIds = new int[decodeTokens];
                for (int i = 0; i < decodeTokens; i++)
                    fixedDecodeIds[i] = basisToken + ((prefillTokens + i) % syntheticSpan);
            }

            // --bench-random-tokens: llama-bench's own method, uniform ids over the
            // whole vocabulary, new ones every run. A model that reads per-token
            // tables (n-gram embeddings, routed experts paged in from the SSD) is
            // then measured on rows it has not already cached, which the 17-id
            // cycle above never exercises. Seeded, so a rerun replays the same ids.
            Random randomIds = randomTokens ? new Random(20261001) : null;

            double bestPrefillMs = double.PositiveInfinity;
            double bestDecodeMs = double.PositiveInfinity;
            double bestPrefillTps = 0;
            double bestDecodeTps = 0;
            double bestDecodeModelMs = double.NaN;
            double bestDecodeModelTps = double.NaN;
            double bestDecodeSamplingMs = double.NaN;
            double avgPrefillTps = 0;
            double avgDecodeTps = 0;
            double avgDecodeModelTps = 0;
            int decodeModelTimingRuns = 0;

            int[] firstRunDecodeTokens = null;
            int firstRunPrefillTopToken = -1;

            // Decode kernel selection. The benchmark is greedy by definition
            // (it argmaxes the prefill logits to seed the chain), so when the
            // model exposes the pipelined-greedy device path use it: each
            // decode step queues the next forward's input embedding from a
            // device-side argmax, eliminating the per-token MLX→CPU sync of
            // the full [vocab] logits tensor.
            bool usePipelinedGreedy = model.SupportsPipelinedGreedy;

            for (int run = 0; run < runs; run++)
            {
                model.ResetKVCache();
                if (randomIds != null)
                {
                    for (int i = 0; i < prefillIds.Length; i++)
                        prefillIds[i] = randomIds.Next(vocab);
                    for (int i = 0; i < fixedDecodeIds.Length; i++)
                        fixedDecodeIds[i] = randomIds.Next(vocab);
                }

                // Prefill timing - choose path based on chunked flag.
                // Forward(): one call, used by --benchmark default (over local whole-layer
                // stages the shared decoder still pipelines it in chunks, as a refill).
                // ForwardRefill(): the path the server uses for long prompts; engages
                // the model's internal chunked prefill (with rolling SWA cache, etc.).
                var prefillSw = Stopwatch.StartNew();
                float[] logits = chunked
                    ? model.ForwardRefill(prefillIds)
                    : model.Forward(prefillIds);
                prefillSw.Stop();
                double prefillMs = prefillSw.Elapsed.TotalMilliseconds;
                double prefillTps = prefillTokens / (prefillMs / 1000.0);
                // TS_DUMP_LOGITS: run 1's prompt row, before decode reuses the logits buffer.
                if (run == 0 && FirstTokenLogitsDump.IsArmed)
                    CaptureDirectPrefill(logits, prefillIds, chunked ? "ForwardRefill" : "Forward", "cli-benchmark", vocab,
                        fixedTokens ? "argmax (fixed-token decode feeds its own ids)" : "argmax");

                int next = -1;
                if (!fixedTokens && decodeTokens > 0)
                {
                    // Seed sampling occurs after prefill and before the decode
                    // stopwatch, matching the benchmark's historic behavior.
                    next = SampleGreedyFromLogits(logits, vocab);
                    if (run == 0)
                    {
                        firstRunPrefillTopToken = next;
                        firstRunDecodeTokens = new int[decodeTokens];
                    }
                }

                // The outer stopwatch retains the benchmark's end-to-end metric.
                // Per-operation timestamps expose how much of it is actual model
                // execution versus the managed O(vocab) greedy scan.
                long decodeModelTicks = 0;
                long decodeSamplingTicks = 0;
                bool decodeBreakdownAvailable = fixedTokens || !usePipelinedGreedy;
                int[] decodeInput = new int[1];
                var decodeSw = Stopwatch.StartNew();
                if (decodeTokens == 0)
                {
                    // Prefill-only (pp<N>): nothing to decode. Skipping the whole
                    // block matters beyond saving work — the pipelined branch would
                    // submit a step for the unsampled `next = -1` and then index
                    // firstRunDecodeTokens[-1], which is null here because it is
                    // only allocated when there are tokens to record.
                }
                else if (fixedTokens)
                {
                    for (int i = 0; i < decodeTokens; i++)
                    {
                        decodeInput[0] = fixedDecodeIds[i];
                        long modelStart = Stopwatch.GetTimestamp();
                        logits = model.Forward(decodeInput);
                        decodeModelTicks += Stopwatch.GetTimestamp() - modelStart;
                    }
                }
                else if (usePipelinedGreedy)
                {
                    // Submit decode step N+1 BEFORE host-syncing token N — overlaps
                    // the MLX LM-head sync wait with the next forward's first
                    // kernels. `pending` is a [1] int32 device tensor.
                    Tensor pending = model.SubmitGreedyDecodeStep(next);
                    int step = 1;
                    for (; step < decodeTokens; step++)
                    {
                        Tensor nextDevice = model.SubmitGreedyDecodeStep(null);
                        int tok = pending.GetElementsAsInt(1)[0];
                        pending.Dispose();
                        pending = nextDevice;
                        if (run == 0)
                            firstRunDecodeTokens[step - 1] = tok;
                    }
                    // Drain the last queued forward.
                    int lastTok = pending.GetElementsAsInt(1)[0];
                    pending.Dispose();
                    if (run == 0)
                        firstRunDecodeTokens[decodeTokens - 1] = lastTok;
                    model.ResetPipelinedGreedyState();
                }
                else
                {
                    for (int i = 0; i < decodeTokens; i++)
                    {
                        decodeInput[0] = next;
                        long modelStart = Stopwatch.GetTimestamp();
                        logits = model.Forward(decodeInput);
                        decodeModelTicks += Stopwatch.GetTimestamp() - modelStart;

                        long samplingStart = Stopwatch.GetTimestamp();
                        next = SampleGreedyFromLogits(logits, vocab);
                        decodeSamplingTicks += Stopwatch.GetTimestamp() - samplingStart;
                        if (run == 0)
                            firstRunDecodeTokens[i] = next;
                    }
                }
                decodeSw.Stop();
                double decodeMs = decodeSw.Elapsed.TotalMilliseconds;
                // Prefill-only runs report NaN rather than 0 for the decode metrics:
                // 0 tok/s would read as "measured, and catastrophically slow" in the
                // report, while NaN is unambiguously "not measured here".
                double decodeTps = decodeTokens > 0 ? decodeTokens / (decodeMs / 1000.0) : double.NaN;
                double decodeMsPerTok = decodeTokens > 0 ? decodeMs / decodeTokens : double.NaN;
                double decodeModelMs = decodeModelTicks * 1000.0 / Stopwatch.Frequency;
                double decodeSamplingMs = decodeSamplingTicks * 1000.0 / Stopwatch.Frequency;
                double decodeModelTps = decodeBreakdownAvailable && decodeTokens > 0
                    ? decodeTokens / (decodeModelMs / 1000.0)
                    : double.NaN;

                if (decodeBreakdownAvailable)
                {
                    _log.LogInformation(LogEventIds.CliBenchmark,
                        "benchmark run {Run}/{Runs}: prefillMs={PrefillMs:F0} prefillTps={PrefillTps:F1} decodeMs={DecodeMs:F0} decodeTps={DecodeTps:F1} msPerTok={MsPerTok:F1} decodeModelMs={DecodeModelMs:F0} decodeModelTps={DecodeModelTps:F1} greedySampleMs={GreedySampleMs:F1} decodeMode={DecodeMode}",
                        run + 1, runs, prefillMs, prefillTps, decodeMs, decodeTps,
                        decodeMsPerTok, decodeModelMs, decodeModelTps,
                        decodeSamplingMs, decodeMode);
                }
                else
                {
                    _log.LogInformation(LogEventIds.CliBenchmark,
                        "benchmark run {Run}/{Runs}: prefillMs={PrefillMs:F0} prefillTps={PrefillTps:F1} decodeMs={DecodeMs:F0} decodeTps={DecodeTps:F1} msPerTok={MsPerTok:F1} decodeBreakdown=pipelined-overlap decodeMode={DecodeMode}",
                        run + 1, runs, prefillMs, prefillTps, decodeMs, decodeTps,
                        decodeMsPerTok, decodeMode);
                }

                if (prefillMs < bestPrefillMs)
                {
                    bestPrefillMs = prefillMs;
                    bestPrefillTps = prefillTps;
                }
                if (decodeMs < bestDecodeMs)
                {
                    bestDecodeMs = decodeMs;
                    bestDecodeTps = decodeTps;
                    bestDecodeModelMs = decodeBreakdownAvailable ? decodeModelMs : double.NaN;
                    bestDecodeModelTps = decodeBreakdownAvailable ? decodeModelTps : double.NaN;
                    bestDecodeSamplingMs = decodeBreakdownAvailable ? decodeSamplingMs : double.NaN;
                }
                avgPrefillTps += prefillTps;
                avgDecodeTps += decodeTps;
                if (decodeBreakdownAvailable)
                {
                    avgDecodeModelTps += decodeModelTps;
                    decodeModelTimingRuns++;
                }
            }

            avgPrefillTps /= runs;
            avgDecodeTps /= runs;
            if (decodeModelTimingRuns > 0)
                avgDecodeModelTps /= decodeModelTimingRuns;

            if (decodeModelTimingRuns > 0)
            {
                _log.LogInformation(LogEventIds.CliBenchmark,
                    "benchmark summary: bestPrefillMs={BestPrefillMs:F0} bestPrefillTps={BestPrefillTps:F1} bestDecodeMs={BestDecodeMs:F0} bestDecodeTps={BestDecodeTps:F1} bestDecodeMsPerTok={BestDecodeMsPerTok:F2} bestDecodeModelMs={BestDecodeModelMs:F0} bestDecodeModelTps={BestDecodeModelTps:F1} bestGreedySampleMs={BestGreedySampleMs:F1} avgPrefillTps={AvgPrefillTps:F1} avgDecodeTps={AvgDecodeTps:F1} avgDecodeModelTps={AvgDecodeModelTps:F1} decodeMode={DecodeMode}",
                    bestPrefillMs, bestPrefillTps, bestDecodeMs, bestDecodeTps,
                    decodeTokens > 0 ? bestDecodeMs / decodeTokens : double.NaN, bestDecodeModelMs, bestDecodeModelTps,
                    bestDecodeSamplingMs, avgPrefillTps, avgDecodeTps,
                    avgDecodeModelTps, decodeMode);
            }
            else
            {
                _log.LogInformation(LogEventIds.CliBenchmark,
                    "benchmark summary: bestPrefillMs={BestPrefillMs:F0} bestPrefillTps={BestPrefillTps:F1} bestDecodeMs={BestDecodeMs:F0} bestDecodeTps={BestDecodeTps:F1} bestDecodeMsPerTok={BestDecodeMsPerTok:F2} avgPrefillTps={AvgPrefillTps:F1} avgDecodeTps={AvgDecodeTps:F1} decodeBreakdown=pipelined-overlap decodeMode={DecodeMode}",
                    bestPrefillMs, bestPrefillTps, bestDecodeMs, bestDecodeTps,
                    decodeTokens > 0 ? bestDecodeMs / decodeTokens : double.NaN, avgPrefillTps, avgDecodeTps, decodeMode);
            }

            if (!fixedTokens && firstRunDecodeTokens != null)
            {
                _log.LogInformation(LogEventIds.CliBenchmark,
                    "benchmark sampled tokens (run1): prefillTopToken={Prefill} decode={Decode}",
                    firstRunPrefillTopToken, string.Join(",", firstRunDecodeTokens));
            }
            model.PrintTimingStats();

            if (fixedTokens)
            {
                // Fixed-token timing intentionally does not inspect logits. Run
                // the historic greedy chain once, outside all benchmark
                // stopwatches, so regressions remain visible and comparable.
                model.ResetKVCache();
                float[] correctnessLogits = chunked
                    ? model.ForwardRefill(prefillIds)
                    : model.Forward(prefillIds);
                firstRunPrefillTopToken = SampleGreedyFromLogits(correctnessLogits, vocab);
                firstRunDecodeTokens = RunUntimedGreedyDecode(
                    model, firstRunPrefillTopToken, decodeTokens, vocab, usePipelinedGreedy);

                _log.LogInformation(LogEventIds.CliBenchmark,
                    "benchmark sampled tokens (untimed correctness): prefillTopToken={Prefill} decode={Decode}",
                    firstRunPrefillTopToken, string.Join(",", firstRunDecodeTokens));
            }
        }

        static int[] RunUntimedGreedyDecode(
            ModelBase model,
            int firstToken,
            int decodeTokens,
            int vocab,
            bool usePipelinedGreedy)
        {
            // --bench-decode 0 (the llama-bench pp<N> shape): nothing to sample. The pipelined
            // branch below would submit a step and then write sampledTokens[-1].
            if (decodeTokens <= 0)
                return Array.Empty<int>();
            int[] sampledTokens = new int[decodeTokens];
            if (usePipelinedGreedy)
            {
                Tensor pending = model.SubmitGreedyDecodeStep(firstToken);
                try
                {
                    for (int step = 1; step < decodeTokens; step++)
                    {
                        Tensor nextDevice = model.SubmitGreedyDecodeStep(null);
                        sampledTokens[step - 1] = pending.GetElementsAsInt(1)[0];
                        pending.Dispose();
                        pending = nextDevice;
                    }

                    sampledTokens[decodeTokens - 1] = pending.GetElementsAsInt(1)[0];
                }
                finally
                {
                    pending.Dispose();
                    model.ResetPipelinedGreedyState();
                }
                return sampledTokens;
            }

            int next = firstToken;
            int[] decodeInput = new int[1];
            for (int i = 0; i < decodeTokens; i++)
            {
                decodeInput[0] = next;
                float[] logits = model.Forward(decodeInput);
                next = SampleGreedyFromLogits(logits, vocab);
                sampledTokens[i] = next;
            }
            return sampledTokens;
        }

        /// <summary>
        /// <c>--warmup-runs N</c>: run the full inference path <paramref name="runs"/> times, with at
        /// most 4 decode tokens each, before the timed pass, starting a new conversation and clearing
        /// the forward timing after each. A warm-up run is a real request, so it is submitted inside
        /// <see cref="FirstTokenLogitsDump.Suppress"/>: TS_DUMP_LOGITS must hold the timed run's first
        /// token, not a warm-up's.
        /// </summary>
        internal static void RunWarmupPasses(ModelBase model, CliInferenceSession inference, int runs, int maxTokens,
            Action<int> runOnce)
        {
            for (int w = 0; w < runs; w++)
            {
                int warmupDecodeTokens = Math.Min(maxTokens, 4);
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "cli.inference.warmup run={Run}/{Total} decodeTokens={DecodeTokens}",
                    w + 1, runs, warmupDecodeTokens);
                // Tagged as the host's own warm-up (tensorsharp.origin=warmup), so these passes stay out
                // of a dashboard's latency and token figures, like the prefix-cache warm-up.
                string outerOrigin = TensorSharp.Runtime.Telemetry.TelemetryContext.Origin;
                TensorSharp.Runtime.Telemetry.TelemetryContext.Origin = TensorSharp.Runtime.Telemetry.TelemetryAttributes.OriginWarmup;
                try
                {
                    using (FirstTokenLogitsDump.Suppress())
                        runOnce(warmupDecodeTokens);
                }
                finally
                {
                    TensorSharp.Runtime.Telemetry.TelemetryContext.Origin = outerOrigin;
                }
                inference.StartNewConversation();
                model.ResetForwardTiming();
            }
        }

        /// <summary>TS_DUMP_LOGITS for a CLI loop that runs the prompt itself instead of through the
        /// inference engine: the prompt's last-row logits as the first-token vector, with the greedy
        /// pick those loops take from them.</summary>
        internal static void CaptureDirectPrefill(float[] logits, IReadOnlyList<int> prompt, string path,
            string source, int vocab, string tokenSource = "argmax")
        {
            if (logits == null)
                return;
            var dump = FirstTokenLogitsDump.TryCapture(logits, new FirstTokenLogitsInfo
            {
                Source = source,
                PromptTokens = prompt.Count,
                PromptFingerprint = FirstTokenLogitsDump.Fingerprint(prompt),
                PrefillSteps = new[] { new PrefillStepTrace(path, prompt.Count) },
            });
            dump?.Complete(SampleGreedyFromLogits(logits, vocab), tokenSource);
        }

        static int SampleGreedyFromLogits(float[] logits, int vocab)
        {
            int idx = 0;
            float best = float.NegativeInfinity;
            int n = Math.Min(vocab, logits.Length);
            for (int i = 0; i < n; i++)
            {
                if (logits[i] > best)
                {
                    best = logits[i];
                    idx = i;
                }
            }
            return idx;
        }

        /// <summary>
        /// Correctness check for chunked prefill: prefill the same prompt twice -
        /// once via Forward() (single-pass), once via ForwardRefill() (chunked) -
        /// and compare the next decoded tokens. They must match exactly: any
        /// divergence indicates that chunked prefill (rolling SWA cache, position
        /// handling, sparse window) is not bit-equivalent to non-chunked.
        ///
        /// Useful when iterating on the chunked attention path - quickly catches
        /// regressions like missing previous-window tokens for SWA layers.
        /// </summary>
        static void RunChunkedPrefillCorrectness(ModelBase model, int prefillTokens, int decodeTokens)
        {
            _log.LogInformation(LogEventIds.CliBenchmark,
                "chunked prefill correctness test: prefillTokens={PrefillTokens} decodeTokens={DecodeTokens}",
                prefillTokens, decodeTokens);

            int vocab = model.Config.VocabSize;
            int basisToken = Math.Min(100, vocab - 1);
            int[] prefillIds = new int[prefillTokens];
            for (int i = 0; i < prefillTokens; i++)
                prefillIds[i] = basisToken + (i % 17);

            int[] DecodeWith(System.Func<int[], float[]> prefill, string path)
            {
                model.ResetKVCache();
                var sw = Stopwatch.StartNew();
                float[] logits = prefill(prefillIds);
                sw.Stop();
                if (FirstTokenLogitsDump.IsArmed)
                    CaptureDirectPrefill(logits, prefillIds, path, "cli-chunked-prefill-check", vocab);
                int firstSampled = SampleGreedyFromLogits(logits, vocab);
                var decoded = new int[decodeTokens];
                int next = firstSampled;
                var decodeSw = Stopwatch.StartNew();
                for (int i = 0; i < decodeTokens; i++)
                {
                    decoded[i] = next;
                    logits = model.Forward(new[] { next });
                    next = SampleGreedyFromLogits(logits, vocab);
                }
                decodeSw.Stop();
                _log.LogInformation(LogEventIds.CliBenchmark,
                    "  prefillMs={PrefillMs:F0} decodeMs={DecodeMs:F0} firstSampled={First} decoded=[{Decoded}]",
                    sw.Elapsed.TotalMilliseconds, decodeSw.Elapsed.TotalMilliseconds, firstSampled,
                    string.Join(", ", decoded));
                return decoded;
            }

            _log.LogInformation(LogEventIds.CliBenchmark, "Pass 1: Forward (non-chunked)");
            int[] tokensForward = DecodeWith(t => model.Forward(t), "Forward");

            _log.LogInformation(LogEventIds.CliBenchmark, "Pass 2: ForwardRefill (chunked)");
            int[] tokensRefill = DecodeWith(t => model.ForwardRefill(t), "ForwardRefill");

            int matches = 0;
            for (int i = 0; i < decodeTokens; i++)
                if (tokensForward[i] == tokensRefill[i]) matches++;
                else break;

            bool pass = matches == decodeTokens;
            _log.LogInformation(LogEventIds.CliBenchmark,
                "chunked prefill correctness: matched={Matched}/{Total} {Status} forward=[{F}] refill=[{R}]",
                matches, decodeTokens, pass ? "PASS" : "FAIL",
                string.Join(",", tokensForward), string.Join(",", tokensRefill));
        }

        /// <summary>
        /// Multi-turn first-token-latency benchmark.
        ///
        /// Simulates a conversation of <paramref name="turns"/> user turns. Each turn
        /// generates <paramref name="maxTokens"/> tokens. We measure the prefill time of
        /// each turn under TWO modes back-to-back, on the SAME model and conversation:
        ///
        ///   1. With KV cache reuse (the new behavior): tokens from prior turns are
        ///      kept in the KV cache and only the new (user + generation-prompt + previous
        ///      assistant raw tokens) suffix is forwarded.
        ///   2. Without KV cache reuse: the model's KV cache is fully reset between
        ///      turns and the entire prompt is re-prefilled.
        ///
        /// The interesting metric is the prefill latency PER TURN, since that's what the
        /// user feels as "time to first token". KV cache reuse should bring the per-turn
        /// prefill from O(prompt_so_far) down to O(new_user_message).
        /// </summary>
        static void RunKvCacheBenchmark(ModelBase model, int turns, int maxTokens,
            SamplingConfig sampling, bool enableThinking)
        {
            if (turns < 2)
                turns = 2;

            string arch = model.Config.Architecture;
            _log.LogInformation(LogEventIds.CliBenchmark,
                "kv cache benchmark starting: turns={Turns} decodeBudget={MaxTokens} architecture={Architecture}",
                turns, maxTokens, arch);

            // The user turns are designed so that early turns establish a fairly long
            // running context, then later turns add small follow-up questions. This is
            // the regime where KV cache reuse pays off the most.
            string[] userTurns = new[]
            {
                "Please write a detailed paragraph about the history and evolution of artificial intelligence, covering symbolic AI, expert systems, machine learning and the deep learning revolution.",
                "Could you summarize that into three short bullet points?",
                "Now translate the bullet points into French.",
                "Add one more bullet point about the role of neural networks.",
                "Translate the new bullet point into Spanish.",
                "What was the first bullet point again?",
                "Combine the first two bullet points into one sentence.",
                "Explain what an LLM is in one sentence.",
            };

            int turnLimit = Math.Min(turns, userTurns.Length);

            var samplerCfg = sampling ?? SamplingConfig.Greedy;

            (double[] cached, int[] promptTokensCached) = RunBenchmarkPass(model, arch, userTurns, turnLimit, maxTokens, samplerCfg, enableThinking, useCache: true);
            (double[] noCache, int[] _) = RunBenchmarkPass(model, arch, userTurns, turnLimit, maxTokens, samplerCfg, enableThinking, useCache: false);

            for (int i = 0; i < turnLimit; i++)
            {
                double speedup = cached[i] > 0 ? noCache[i] / cached[i] : 0;
                _log.LogInformation(LogEventIds.CliBenchmark,
                    "kv benchmark turn {Turn}: promptTokens={PromptTokens} withKvMs={WithKvMs:F1} noKvMs={NoKvMs:F1} speedup={Speedup:F2}",
                    i + 1, promptTokensCached[i], cached[i], noCache[i], speedup);
            }

            // Skip turn 1 in the aggregate because both paths do an unavoidable full
            // prefill on the very first turn (no cache to reuse).
            if (turnLimit >= 2)
            {
                double cachedSum = 0;
                double noCacheSum = 0;
                int counted = 0;
                for (int i = 1; i < turnLimit; i++)
                {
                    cachedSum += cached[i];
                    noCacheSum += noCache[i];
                    counted++;
                }
                double avgCached = cachedSum / counted;
                double avgNoCache = noCacheSum / counted;
                double avgSpeedup = avgCached > 0 ? avgNoCache / avgCached : 0;
                _log.LogInformation(LogEventIds.CliBenchmark,
                    "kv benchmark average prefill (turns 2..{TurnLimit}): withKvMs={AvgCached:F1} noKvMs={AvgNoCache:F1} speedup={AvgSpeedup:F2}",
                    turnLimit, avgCached, avgNoCache, avgSpeedup);
            }
        }

        /// <summary>
        /// Run a single benchmark pass through <paramref name="userTurns"/>. Returns the
        /// per-turn prefill latency in milliseconds (one entry per turn) and the per-turn
        /// prompt token counts.
        /// </summary>
        static (double[] prefillMs, int[] promptTokens) RunBenchmarkPass(
            ModelBase model, string arch, string[] userTurns, int turnLimit, int maxTokens,
            SamplingConfig samplerCfg, bool enableThinking, bool useCache)
        {
            _log.LogInformation(LogEventIds.CliBenchmark,
                "benchmark pass: kvCache={KvCacheEnabled}",
                useCache ? "enabled" : "disabled");

            using var inference = new CliInferenceSession(model, SchedulerConfig.FromEnvironment(), _log);
            var renderer = new KVCachePromptRenderer(PromptRenderer);

            var history = new List<ChatMessage>();
            double[] prefillMs = new double[turnLimit];
            int[] promptTokens = new int[turnLimit];

            for (int turn = 0; turn < turnLimit; turn++)
            {
                history.Add(new ChatMessage { Role = "user", Content = userTurns[turn] });

                // Always render with raw token splicing so the cached path can match.
                var inputTokens = renderer.RenderToTokens(
                    model.Tokenizer,
                    model.Config.ChatTemplate,
                    history,
                    arch,
                    addGenerationPrompt: true,
                    out _,
                    out string generationPromptTrailingWhitespace,
                    enableThinking: enableThinking);

                promptTokens[turn] = inputTokens.Count;

                if (!useCache)
                    inference.Reset();
                var result = inference.Generate(inputTokens, maxTokens, samplerCfg, enablePrefixCache: useCache);
                prefillMs[turn] = result.PrefillMs;
                var generatedTokens = result.Tokens;

                _log.LogInformation(LogEventIds.CliBenchmark,
                    "benchmark turn {Turn}: promptTokens={PromptTokens} prefillMs={PrefillMs:F1} decodeTokens={DecodeTokens} radixReused={ReusedTokens}",
                    turn + 1, inputTokens.Count, prefillMs[turn], generatedTokens.Count,
                    result.Completion.PrefixCacheReusedTokens);

                // Append the assistant turn so subsequent renders include it.
                var parser = CliOutputParser.Create(arch, enableThinking, null,
                    CliOutputParser.PromptTail(arch, model.Config.ChatTemplate, model.Tokenizer, inputTokens));
                var parsed = parser.Add(model.Tokenizer.DecodeReply(generatedTokens), true);
                history.Add(new ChatMessage
                {
                    Role = "assistant",
                    Content = parsed.Content ?? "",
                    Thinking = parsed.Thinking ?? "",
                    RawOutputTokens = generatedTokens,
                    RawGenerationSuffix = CliOutputParser.GenerationSuffix(model, inputTokens, enableThinking),
                    RawPromptTrailingWhitespace = generationPromptTrailingWhitespace,
                });
            }

            return (prefillMs, promptTokens);
        }

        /// <summary>
        /// Print the Vulkan devices ggml-vulkan can see (index + adapter name) so the
        /// operator knows what to pass to <c>--gpu-device</c> on multi-GPU hosts.
        /// Enumerating spins up the Vulkan instance but no backend/device state.
        /// </summary>
        /// <summary>
        /// Print the registered skills and exit. Console-only, like
        /// <see cref="ListVulkanGpus"/>, and reached before any model is loaded so it
        /// answers "what do I have?" without a GGUF on disk.
        ///
        /// <para>
        /// The load ERRORS are printed too, and that is the point of the command: a
        /// skill whose SKILL.md will not parse is otherwise simply absent from every
        /// list, which is the hardest kind of problem for its author to diagnose.
        /// </para>
        /// </summary>
        /// <summary>
        /// Splice the code-execution declarations into the tool list. A caller's own tool
        /// of the same name wins: it is theirs and they can service it.
        /// </summary>
        /// <param name="workspace">
        /// The session's workspace, or null when this host keeps nothing between calls.
        /// It is passed rather than assumed: this took the <c>DeclareTools()</c> overload
        /// whose <c>persists</c> defaults to true, so a CLI without a workspace would have
        /// been offered the file tools and the patcher — every call to which refuses,
        /// because all three need a directory that outlives the call.
        /// </param>
        /// <summary>
        /// The six editing rules for the tools that were actually declared, or the empty
        /// string. Read off the finished tool list rather than from the options that
        /// produced it, so the block can never name a tool the model was not given.
        /// </summary>
        internal static string CodeSystemBlock(IReadOnlyList<ToolFunction>? tools)
        {
            if (tools == null)
                return string.Empty;

            bool Declared(string name) =>
                tools.Any(t => string.Equals(t?.Name, name, StringComparison.Ordinal));

            return CodePrompt.Block(
                fileTools: Declared(SkillToolNames.ReadFile) && Declared(SkillToolNames.WriteFile),
                hasPatch: Declared(SkillToolNames.ApplyPatch));
        }

        /// <summary>
        /// <paramref name="tools"/> with the MCP servers' declarations after them. A name already declared
        /// (a --tools definition) keeps that declaration, as on the server.
        /// </summary>
        internal static List<ToolFunction> MergeMcpTools(List<ToolFunction> tools, TensorSharp.AgentHost.Mcp.McpToolHost mcp, ILogger log)
        {
            var merged = tools != null ? new List<ToolFunction>(tools) : new List<ToolFunction>();
            var taken = new HashSet<string>(merged.Select(tool => tool.Name), StringComparer.OrdinalIgnoreCase);
            foreach (ToolFunction declaration in mcp.Declarations)
            {
                if (taken.Add(declaration.Name))
                    merged.Add(declaration);
                else
                    log.LogWarning(LogEventIds.HostConfiguration,
                        "cli.mcp.tool-shadowed name={ToolName} - your --tools definition wins", declaration.Name);
            }
            return merged;
        }

        private sealed class McpLifetime(TensorSharp.AgentHost.Mcp.McpToolHost host) : IDisposable
        {
            public void Dispose() => host?.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }

        private static TensorSharp.AgentHost.Mcp.McpToolHost StartMcp(TensorSharp.AgentHost.Mcp.McpConfig config)
        {
            Console.Error.WriteLine($"Starting {config.Servers.Count} MCP server(s) (the first start can take a minute while npx or uvx fetches them)...");
            var host = TensorSharp.AgentHost.Mcp.McpToolHost.StartAsync(config, _log).GetAwaiter().GetResult();
            foreach (var server in host.Servers.Where(server => !server.Connected))
                Console.Error.WriteLine($"MCP server '{server.Name}' did not start: {server.Error}");
            _log.LogInformation(LogEventIds.HostConfiguration, "MCP servers: {Connected} of {Configured} connected, {Tools} tools offered",
                host.ToolCounts.Count, config.Servers.Count, host.Declarations.Count);
            return host;
        }

        private static TensorSharp.AgentHost.Mcp.McpToolHost WarnMcpUnrenderable(TensorSharp.AgentHost.Mcp.McpConfig config, string architecture)
        {
            if (config is { Servers.Count: > 0 })
                _log.LogWarning(LogEventIds.HostConfiguration,
                    "cli.mcp.unrenderable architecture={Architecture} - this family's chat template carries no tools, so the MCP servers are not started",
                    architecture);
            return null;
        }

        /// <summary>--list-mcp: the catalog and the user's own servers, with what each needs to start here.</summary>
        private static void ListMcpCatalog()
        {
            var store = TensorSharp.AgentHost.Mcp.McpUserServers.Load(TensorSharp.AgentHost.Mcp.McpUserServers.DefaultPath);
            var registry = new TensorSharp.AgentHost.Mcp.McpServerRegistry(
                TensorSharp.AgentHost.Mcp.McpToolHost.CreateEmpty(), store, Environment.CurrentDirectory);
            Console.WriteLine("MCP servers (turn on with --mcp <id>[,<id>...], or /mcp on <id> in a chat):");
            foreach (var row in registry.List())
            {
                string where = row.Remote ? "remote" : row.UsesNetwork ? "local, web" : "local";
                string mark = row.Source == "custom" ? " [yours]" : row.Customized ? " [edited]" : string.Empty;
                Console.WriteLine($"  {row.Id,-20} {row.Category,-9} {where,-10} {row.Description}{mark}");
                if (row.Unavailable != null)
                    Console.WriteLine($"        cannot start here: {row.Unavailable}");
                foreach (var need in row.Requires)
                    Console.WriteLine($"        {(need.Optional ? "optional" : "needs")}: {need.Label}"
                        + (need.EnvVar != null ? $" in {need.EnvVar}" : need.Program != null ? $" ({need.Program})" : string.Empty)
                        + (need.Url != null ? " (" + need.Url + ")" : ""));
            }
            if (registry.Removed.Count > 0)
                Console.WriteLine($"Removed from your list: {string.Join(", ", registry.Removed.Select(entry => entry.Id))} (/mcp restore <id> puts one back).");
            if (store.LoadError != null)
                Console.WriteLine(store.LoadError);
            Console.WriteLine($"Your servers are kept in {store.Path}; add, edit and delete them with /mcp in a chat or in the server's Web UI.");
        }

        internal static List<ToolFunction> AppendCodeTool(
            List<ToolFunction> tools, ICodeRunner runner, SessionWorkspace? workspace = null)
        {
            var merged = tools != null ? new List<ToolFunction>(tools) : new List<ToolFunction>();

            // Shadowing is decided PER NAME. An early return on a clash with one of them
            // would also withhold the other, which a caller never asked for: a client that
            // happens to own a tool called 'shell' must not silently lose apply_patch.
            foreach (ToolFunction declaration in runner.DeclareTools(persists: workspace != null))
            {
                if (!merged.Any(t => string.Equals(t?.Name, declaration.Name, StringComparison.OrdinalIgnoreCase)))
                    merged.Add(declaration);
            }
            return merged;
        }

        /// <summary>
        /// The skill-script runner's options, extended with the session workspace and the
        /// package installer. Both come from code execution: with them a skill's bundled
        /// script runs in the same directory as everything else and gets its missing
        /// dependencies installed automatically; without <c>--code-exec</c> the script
        /// keeps the plain per-call scratch it always had.
        /// </summary>
        internal static SkillScriptRunnerOptions ToScriptRunnerOptions(
            SkillHostOptions skillOptions, SessionWorkspace workspace, ICodeRunner installer)
        {
            SkillScriptRunnerOptions options = skillOptions.ToScriptRunnerOptions();
            if (workspace == null)
                return options;

            return new SkillScriptRunnerOptions
            {
                Sandbox = options.Sandbox,
                AllowNetwork = options.AllowNetwork,
                Workspace = workspace,
                PackageInstaller = installer,
            };
        }

        static void ListSkills(SkillRegistry registry)
        {
            if (registry == null)
            {
                Console.WriteLine("Agent skills are disabled (--no-skills / TS_NO_SKILLS).");
                return;
            }

            Console.WriteLine($"Skill roots: {string.Join(", ", registry.Roots)}");
            Console.WriteLine();

            if (registry.Skills.Count == 0)
            {
                Console.WriteLine("No skills found.");
                Console.WriteLine();
                Console.WriteLine("A skill is a directory containing SKILL.md. Put one under a root above, or");
                Console.WriteLine("point at your own with --skills-dir <path>.");
            }
            else
            {
                Console.WriteLine($"{registry.Skills.Count} skill(s):");
                Console.WriteLine();
                foreach (var skill in registry.Skills)
                {
                    Console.WriteLine($"  {skill.Id}");
                    Console.WriteLine($"      {Wrap(skill.Description, 92, 6)}");
                    int bundled = 0;
                    foreach (var _ in skill.BundledFiles)
                        bundled++;
                    Console.WriteLine(
                        $"      {bundled} bundled file(s), {SkillTextBudget.FormatBytes(skill.TotalBytes)}, "
                        + $"~{skill.Manifest.ApproximateBodyTokens} tokens of instructions");
                    foreach (string warning in skill.Manifest.Warnings)
                        Console.WriteLine($"      warning: {warning}");
                    Console.WriteLine();
                }
            }

            if (registry.Errors.Count > 0)
            {
                Console.WriteLine($"{registry.Errors.Count} directory/directories could not be loaded:");
                foreach (var error in registry.Errors)
                    Console.WriteLine($"  {error.Path}: {error.Message}");
                Console.WriteLine();
            }

            Console.WriteLine("Use one with:  --skill <name>");
        }

        /// <summary>Wrap text to <paramref name="width"/> columns, indenting continuations.</summary>
        static string Wrap(string text, int width, int indent)
        {
            if (string.IsNullOrEmpty(text))
                return string.Empty;

            var sb = new StringBuilder();
            int column = 0;
            string pad = new string(' ', indent);
            foreach (string word in text.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                if (column > 0 && column + 1 + word.Length > width)
                {
                    sb.Append('\n').Append(pad);
                    column = 0;
                }
                else if (column > 0)
                {
                    sb.Append(' ');
                    column++;
                }
                sb.Append(word);
                column += word.Length;
            }
            return sb.ToString();
        }

        static void ListVulkanGpus()
        {
            int count = TensorSharp.GGML.GgmlBasicOps.GetVulkanDeviceCount();
            if (count <= 0)
            {
                Console.WriteLine("No Vulkan devices found. Ensure the native GGML bridge is built with Vulkan support " +
                    "(TensorSharp.GGML.Native/build-windows.ps1 --vulkan) and a Vulkan driver is installed.");
                return;
            }

            Console.WriteLine($"Vulkan devices ({count}):");
            for (int i = 0; i < count; i++)
            {
                Console.WriteLine($"  {i}: {TensorSharp.GGML.GgmlBasicOps.GetVulkanDeviceDescription(i) ?? "(unknown)"}");
            }
            Console.WriteLine("Select one with: --backend ggml_vulkan --gpu-device <index>");
        }

        /// <summary>
        /// The full path a video companion-network flag names (for the load options, <see cref="TensorSharp.Models.DiffusionLoadOptions"/>),
        /// or null when the flag was not given. Validates the path exists so a typo fails fast at startup.
        /// </summary>
        static string VideoCompanionOverride(string flag, string path)
        {
            if (string.IsNullOrWhiteSpace(path))
                return null;
            if (!File.Exists(path))
                throw new FileNotFoundException($"{flag} file not found: {path}", path);
            string full = Path.GetFullPath(path);
            _log.LogInformation(LogEventIds.HostConfiguration,
                "Video companion override {Flag} -> {Path}", flag, full);
            return full;
        }

        /// <summary>
        /// The full path a Qwen-Image-2.1 companion-file flag names (for the load options), or null when the flag was not
        /// given. Validates the path exists so a typo fails fast at startup rather than silently falling back to the
        /// same-directory scan and surfacing as a confusing "companion not found" later.
        /// </summary>
        static string QwenImageCompanionOverride(string flag, string path)
        {
            if (string.IsNullOrWhiteSpace(path))
                return null;
            if (!File.Exists(path))
                throw new FileNotFoundException($"{flag} file not found: {path}", path);
            _log.LogInformation(LogEventIds.HostConfiguration,
                "Qwen-Image companion override {Flag} -> {Path}", flag, Path.GetFullPath(path));
            return Path.GetFullPath(path);
        }

        private static double Median(double[] values)
        {
            if (values == null || values.Length == 0) return 0;
            var copy = (double[])values.Clone();
            Array.Sort(copy);
            int n = copy.Length;
            return n % 2 == 0 ? (copy[n / 2 - 1] + copy[n / 2]) / 2.0 : copy[n / 2];
        }

        static void TestTokenizer(ModelBase model)
        {
            _log.LogInformation(LogEventIds.CliBenchmark, "tokenizer test starting");

            string[] testInputs = new[]
            {
                "Hello, world!",
                "What is 1+1?",
                "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
            };

            foreach (var input in testInputs)
            {
                var tokens = model.Tokenizer.Encode(input, addSpecial: false);
                string decoded = model.Tokenizer.Decode(tokens);
                bool match = decoded == input;
                _log.LogInformation(LogEventIds.CliBenchmark,
                    "tokenizer test input=\"{Input}\" tokens=[{Tokens}] decoded=\"{Decoded}\" roundtripMatch={Match}",
                    LoggingExtensions.SanitizeForLog(input), string.Join(", ", tokens),
                    LoggingExtensions.SanitizeForLog(decoded), match);
            }
        }

        static void TestChatTemplate()
        {
            _log.LogInformation(LogEventIds.CliBenchmark, "chat template test starting");

            var messages = new List<ChatMessage>
            {
                new ChatMessage { Role = "user", Content = "Hello" }
            };

            string rendered = ChatTemplate.RenderChatMl(messages, true);
            string expected = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n";
            _log.LogInformation(LogEventIds.CliBenchmark,
                "chat template test rendered=\"{Rendered}\" expected=\"{Expected}\" match={Match}",
                LoggingExtensions.SanitizeForLog(rendered),
                LoggingExtensions.SanitizeForLog(expected),
                rendered == expected);
        }

        static void TestInferenceWithOllamaComparison(ModelBase model, int maxTokens, string outputFile)
        {
            _log.LogInformation(LogEventIds.CliBenchmark, "inference comparison test starting");
            string testInput = "What is 1+1?";

            var messages = new List<ChatMessage>
            {
                new ChatMessage { Role = "user", Content = testInput }
            };
            string rendered = ChatTemplate.RenderChatMl(messages, true);

            var inputTokens = model.Tokenizer.Encode(rendered, addSpecial: true);
            _log.LogDebug(LogEventIds.CliBenchmark,
                "comparison test inputTokens count={Count} list=[{Tokens}]",
                inputTokens.Count, string.Join(", ", inputTokens));

            model.ResetKVCache();
            float[] logits = model.Forward(inputTokens.ToArray());
            if (FirstTokenLogitsDump.IsArmed)
                CaptureDirectPrefill(logits, inputTokens, "Forward", "cli-test", model.Config.VocabSize);
            var engineTokens = new List<int>();

            for (int step = 0; step < maxTokens; step++)
            {
                int nextToken = model.SampleGreedy(logits);
                if (model.Tokenizer.IsEos(nextToken)) break;
                engineTokens.Add(nextToken);
                logits = model.Forward(new[] { nextToken });
            }

            string engineText = model.Tokenizer.Decode(engineTokens);
            _log.LogInformation(LogEventIds.CliBenchmark,
                "comparison test engine output: tokens={EngineTokens} text=\"{EngineText}\"",
                engineTokens.Count, LoggingExtensions.SanitizeForLog(engineText));

            _log.LogInformation(LogEventIds.CliBenchmark, "querying ollama for comparison");
            string ollamaResponse = QueryOllama(rendered, maxTokens);
            _log.LogInformation(LogEventIds.CliBenchmark,
                "comparison test ollama output: text=\"{OllamaText}\"",
                LoggingExtensions.SanitizeForLog(ollamaResponse));

            var ollamaTokens = model.Tokenizer.Encode(ollamaResponse, addSpecial: false);
            _log.LogDebug(LogEventIds.CliBenchmark,
                "comparison test engineTokens=[{EngineTokens}] ollamaTokens=[{OllamaTokens}]",
                string.Join(", ", engineTokens), string.Join(", ", ollamaTokens));

            int matchCount = 0;
            int compareLen = Math.Min(engineTokens.Count, ollamaTokens.Count);
            for (int i = 0; i < compareLen; i++)
            {
                if (engineTokens[i] == ollamaTokens[i])
                    matchCount++;
                else
                {
                    _log.LogWarning(LogEventIds.CliBenchmark,
                        "comparison test mismatch at position {Position}: engine={EngineToken}({EngineVocab}) ollama={OllamaToken}({OllamaVocab})",
                        i, engineTokens[i], model.Tokenizer.Vocab[engineTokens[i]],
                        ollamaTokens[i], model.Tokenizer.Vocab[ollamaTokens[i]]);
                    break;
                }
            }
            bool match = engineText == ollamaResponse;
            _log.LogInformation(LogEventIds.CliBenchmark,
                "comparison test result: tokenMatch={MatchCount}/{CompareLen} ({MatchPercent:F1}%) textMatch={TextMatch}",
                matchCount, compareLen,
                compareLen > 0 ? 100.0 * matchCount / compareLen : 0,
                match);

            if (outputFile != null)
            {
                File.WriteAllText(outputFile, $"Engine: {engineText}\nOllama: {ollamaResponse}\nMatch: {match}\n");
                _log.LogInformation(LogEventIds.HostConfiguration,
                    "comparison test output written to {OutputFile}", outputFile);
            }
        }

        static string QueryOllama(string rawPrompt, int maxTokens)
        {
            try
            {
                using var client = new System.Net.Http.HttpClient();
                client.Timeout = TimeSpan.FromSeconds(120);
                string json = System.Text.Json.JsonSerializer.Serialize(new
                {
                    model = "tensorsharp-test",
                    prompt = rawPrompt,
                    raw = true,
                    stream = false,
                    options = new
                    {
                        temperature = 0,
                        num_predict = maxTokens,
                        seed = 42
                    }
                });
                var content = new System.Net.Http.StringContent(json, Encoding.UTF8, "application/json");
                var response = client.PostAsync("http://localhost:11434/api/generate", content).Result;
                string body = response.Content.ReadAsStringAsync().Result;
                using var doc = System.Text.Json.JsonDocument.Parse(body);
                return doc.RootElement.GetProperty("response").GetString();
            }
            catch (Exception ex)
            {
                _log.LogError(LogEventIds.CliFailed, ex,
                    "Failed to query ollama: {Error}", ex.Message);
                return "";
            }
        }

        static void TestChatTemplates(string modelDir)
        {
            _log.LogInformation(LogEventIds.CliBenchmark,
                "chat template scan starting: directory={Directory}", modelDir);

            var ggufFiles = Directory.GetFiles(modelDir, "*.gguf")
                .Where(f => !Path.GetFileName(f).Contains("mmproj", StringComparison.OrdinalIgnoreCase))
                .OrderBy(f => f)
                .ToArray();

            if (ggufFiles.Length == 0)
            {
                _log.LogWarning(LogEventIds.CliBenchmark,
                    "chat template scan: no GGUF files found in {Directory}", modelDir);
                return;
            }

            // Test scenarios
            var singleTurn = new List<ChatMessage>
            {
                new ChatMessage { Role = "user", Content = "What is 1+1?" }
            };
            var multiTurn = new List<ChatMessage>
            {
                new ChatMessage { Role = "user", Content = "Hello!" },
                new ChatMessage { Role = "assistant", Content = "Hi there! How can I help?" },
                new ChatMessage { Role = "user", Content = "What is the capital of France?" }
            };
            var withSystem = new List<ChatMessage>
            {
                new ChatMessage { Role = "system", Content = "You are a helpful assistant." },
                new ChatMessage { Role = "user", Content = "Tell me a joke." }
            };

            int passed = 0, failed = 0, skipped = 0;

            foreach (string file in ggufFiles)
            {
                string fileName = Path.GetFileName(file);

                try
                {
                    using var gguf = new GgufFile(file);
                    string arch = gguf.GetString("general.architecture");
                    string template = gguf.GetString("tokenizer.chat_template");

                    _log.LogInformation(LogEventIds.CliBenchmark,
                        "chat template scan {File}: architecture={Architecture} templateChars={TemplateChars}",
                        fileName, arch, template?.Length ?? 0);

                    if (template == null)
                    {
                        _log.LogWarning(LogEventIds.CliBenchmark,
                            "chat template scan {File}: SKIP no chat template in GGUF metadata", fileName);
                        skipped++;
                        continue;
                    }

                    var scenarios = new (string Name, List<ChatMessage> Msgs)[]
                    {
                        ("single-turn", singleTurn),
                        ("multi-turn", multiTurn),
                        ("with-system", withSystem),
                    };

                    bool allPassed = true;
                    foreach (var (name, msgs) in scenarios)
                    {
                        // Render with Jinja2
                        string jinja2Result = null;
                        Exception jinja2Error = null;
                        try
                        {
                            var preprocessed = msgs; // no multimodal in this test
                            var jinja = new Jinja2Template(template);
                            var ctx = BuildTemplateTestContext(preprocessed, true);
                            jinja2Result = jinja.Render(ctx);
                        }
                        catch (Exception ex)
                        {
                            jinja2Error = ex;
                        }

                        // Render with hardcoded fallback
                        string hardcodedResult = ChatTemplate.RenderFromGgufTemplate(
                            null, msgs, addGenerationPrompt: true, architecture: arch);

                        if (jinja2Error != null)
                        {
                            _log.LogError(LogEventIds.CliFailed, jinja2Error,
                                "chat template scan {File} [{Scenario}] FAIL Jinja2 error",
                                fileName, name);
                            allPassed = false;
                            continue;
                        }

                        string j2 = jinja2Result?.Trim() ?? "";
                        string hc = hardcodedResult?.Trim() ?? "";
                        bool match = j2 == hc;

                        if (match)
                        {
                            _log.LogInformation(LogEventIds.CliBenchmark,
                                "chat template scan {File} [{Scenario}] PASS chars={Chars}",
                                fileName, name, j2.Length);
                        }
                        else
                        {
                            _log.LogWarning(LogEventIds.CliBenchmark,
                                "chat template scan {File} [{Scenario}] MISMATCH jinja2Chars={J2Chars} hardcodedChars={HcChars} jinja2Sample={J2Sample} hardcodedSample={HcSample}",
                                fileName, name, j2.Length, hc.Length, Escape(j2), Escape(hc));
                            allPassed = false;
                        }
                    }

                    if (allPassed) passed++; else failed++;
                }
                catch (Exception ex)
                {
                    _log.LogError(LogEventIds.CliFailed, ex,
                        "chat template scan {File} ERROR: {Error}", fileName, ex.Message);
                    failed++;
                }
            }

            _log.LogInformation(LogEventIds.CliBenchmark,
                "chat template scan results: passed={Passed} failed={Failed} skipped={Skipped} total={Total}",
                passed, failed, skipped, ggufFiles.Length);
        }

        static Dictionary<string, object> BuildTemplateTestContext(List<ChatMessage> messages, bool addGenerationPrompt)
        {
            var msgList = new List<object>();
            foreach (var m in messages)
            {
                msgList.Add(new Dictionary<string, object>
                {
                    ["role"] = m.Role,
                    ["content"] = m.Content ?? ""
                });
            }
            return new Dictionary<string, object>
            {
                ["messages"] = msgList,
                ["add_generation_prompt"] = addGenerationPrompt,
                ["bos_token"] = "",
                ["eos_token"] = "",
            };
        }

        static string Escape(string s)
        {
            if (s.Length > 200) s = s.Substring(0, 200) + "...";
            return s.Replace("\n", "\\n").Replace("\r", "\\r").Replace("\t", "\\t");
        }
    }
}
