// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Microsoft.Extensions.Logging;
using TensorSharp.Cli;
using TensorSharp.Cuda;
using TensorSharp.GGML;
using TensorSharp.Models;
using TensorSharp.Runtime;
using TensorSharp.Server;
using TensorSharp.Server.Hosting;
using TensorSharp.Server.Host.Hosting;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// The backend a host runs when none is named (TensorSharp.Models.AutomaticBackend, shared by the server and the CLI). Before
/// it, every Linux and Windows launch without --backend ran on ggml_cpu: on a CUDA box (an RTX A5000, vm8) the server loaded
/// Qwen4-35B-A3B on the CPU. The probes are faked: no GPU, driver or native library is needed.
/// </summary>
public sealed class AutomaticBackendTests
{
    private static AutomaticBackendProbes Probes(bool mac = false, bool cudaBuilt = true, bool vulkanBuilt = false,
        Func<CudaPresence>? cuda = null, IReadOnlyList<string>? vulkan = null)
        => new()
        {
            IsMacOS = () => mac,
            GgmlBackendBuilt = type => type switch
            {
                GgmlBackendType.Cuda => cudaBuilt,
                GgmlBackendType.Vulkan => vulkanBuilt,
                GgmlBackendType.Cpu => true,
                _ => false,
            },
            ProbeCuda = cuda ?? (() => CudaPresence.NoDriver),
            ProbeVulkanDevices = () => vulkan ?? Array.Empty<string>(),
        };

    private static readonly CudaPresence A5000 = new(true, 1, 1, "NVIDIA RTX A5000", null);

    [Fact]
    public void MacOS_IsMetal_WithoutAskingTheCudaDriver()
    {
        bool asked = false;
        AutomaticBackendChoice choice = AutomaticBackend.Choose(Probes(mac: true, cuda: () => { asked = true; return A5000; }));

        Assert.Equal("ggml_metal", choice.Backend);
        Assert.False(asked);
        Assert.Null(choice.Warning);
    }

    [Fact]
    public void ACudaBuildWithAUsableDevice_RunsGgmlCuda_AndSaysWhy()
    {
        AutomaticBackendChoice choice = AutomaticBackend.Choose(Probes(cuda: () => A5000));

        Assert.Equal("ggml_cuda", choice.Backend);
        Assert.Equal(AutomaticBackend.CudaBackend, choice.Backend);
        Assert.Null(choice.Warning);
        Assert.Equal("ggml_cuda (auto: CUDA device found: NVIDIA RTX A5000; --backend overrides)", choice.Describe());
    }

    [Fact]
    public void SeveralUsableDevices_AreCounted()
    {
        AutomaticBackendChoice choice = AutomaticBackend.Choose(Probes(cuda: () => new CudaPresence(true, 4, 4, "NVIDIA A40", null)));

        Assert.Equal("ggml_cuda", choice.Backend);
        Assert.Contains("NVIDIA A40 (and 3 more)", choice.Reason, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false, 0, "no CUDA device")]
    [InlineData(true, 0, "the CUDA driver reports no device")]
    public void NoCudaDevice_IsTheCpu_WithoutAWarning(bool driver, int devices, string reason)
    {
        AutomaticBackendChoice choice = AutomaticBackend.Choose(Probes(cuda: () => new CudaPresence(driver, devices, 0, null, null)));

        Assert.Equal("ggml_cpu", choice.Backend);
        Assert.Equal(reason, choice.Reason);
        Assert.Null(choice.Warning);
        Assert.Contains("auto: " + reason, choice.Describe(), StringComparison.Ordinal);
    }

    [Fact]
    public void ADeviceTheDriverCannotRun_IsAWarning_NamingWhatRunsInstead()
    {
        string why = CudaRequirements.DescribeUnsupportedDriver(12080)!;
        AutomaticBackendChoice choice = AutomaticBackend.Choose(Probes(
            cuda: () => new CudaPresence(true, 1, 0, "NVIDIA GeForce RTX 4080 SUPER", why)));

        Assert.Equal("ggml_cpu", choice.Backend);
        Assert.NotNull(choice.Warning);
        Assert.Contains("NVIDIA GeForce RTX 4080 SUPER", choice.Warning, StringComparison.Ordinal);
        Assert.Contains("CUDA 12.8", choice.Warning, StringComparison.Ordinal);
        Assert.Contains("ggml_cuda is not used and ggml_cpu runs instead", choice.Warning, StringComparison.Ordinal);
    }

    [Fact]
    public void AnOldGpu_IsAWarning()
    {
        string why = CudaRequirements.DescribeUnsupportedDevice(6, 1, "NVIDIA GeForce GTX 1080")!;
        AutomaticBackendChoice choice = AutomaticBackend.Choose(Probes(
            cuda: () => new CudaPresence(true, 1, 0, "NVIDIA GeForce GTX 1080", why)));

        Assert.Equal("ggml_cpu", choice.Backend);
        Assert.Contains("6.1", choice.Warning, StringComparison.Ordinal);
    }

    [Fact]
    public void AFailedProbe_IsAWarning_NotAQuietCpuRun()
    {
        AutomaticBackendChoice choice = AutomaticBackend.Choose(Probes(
            cuda: () => throw new InvalidOperationException("cuInit returned 999")));

        Assert.Equal("ggml_cpu", choice.Backend);
        Assert.Contains("cuInit returned 999", choice.Warning, StringComparison.Ordinal);
        Assert.Contains("--backend ggml_cuda", choice.Warning, StringComparison.Ordinal);
    }

    [Fact]
    public void ACpuOnlyBuildOnACudaBox_IsAWarning()
    {
        AutomaticBackendChoice choice = AutomaticBackend.Choose(Probes(cudaBuilt: false, cuda: () => A5000));

        Assert.Equal("ggml_cpu", choice.Backend);
        Assert.Contains("NVIDIA RTX A5000", choice.Warning, StringComparison.Ordinal);
        Assert.Contains("no CUDA backend", choice.Warning, StringComparison.Ordinal);
    }

    [Fact]
    public void AVulkanDevice_IsAHint_NotAChoice()
    {
        AutomaticBackendChoice withVulkan = AutomaticBackend.Choose(Probes(vulkanBuilt: true, vulkan: new[] { "AMD Radeon RX 7900 XTX" }));
        AutomaticBackendChoice notBuilt = AutomaticBackend.Choose(Probes(vulkanBuilt: false, vulkan: new[] { "AMD Radeon RX 7900 XTX" }));
        AutomaticBackendChoice withCuda = AutomaticBackend.Choose(Probes(vulkanBuilt: true, vulkan: new[] { "NVIDIA RTX A5000" }, cuda: () => A5000));

        Assert.Equal("ggml_cpu", withVulkan.Backend);
        Assert.Null(withVulkan.Warning);
        Assert.Contains("AMD Radeon RX 7900 XTX", withVulkan.Hint, StringComparison.Ordinal);
        Assert.Contains("--backend ggml_vulkan", withVulkan.Hint, StringComparison.Ordinal);
        Assert.Null(notBuilt.Hint);
        Assert.Equal("ggml_cuda", withCuda.Backend);
        Assert.Null(withCuda.Hint);
    }

    [Fact]
    public void TheAutomaticCudaBackend_IsOneTheCatalogKnows()
    {
        Assert.Equal(AutomaticBackend.CudaBackend, BackendCatalog.Canonicalize(AutomaticBackend.CudaBackend));
        Assert.True(BackendCatalog.IsKnownBackend(AutomaticBackend.CudaBackend));
    }

    [Fact]
    public void TheServersPlatformDefault_IsThisMachinesAutomaticChoice()
    {
        // macOS: ggml_metal as before; a CUDA box now ggml_cuda; a box without one ggml_cpu.
        Assert.Equal(AutomaticBackend.ForThisMachine.Backend, ServerOptionsBuilder.PlatformDefaultBackend);
        Assert.Same(AutomaticBackend.ForThisMachine, ServerOptionsBuilder.AutomaticBackendChoice);
        if (OperatingSystem.IsMacOS())
            Assert.Equal("ggml_metal", ServerOptionsBuilder.PlatformDefaultBackend);
    }

    // ---- what the hosts say -----------------------------------------------------------------

    [Fact]
    public void ServerBanner_NamesTheAutomaticChoiceAndWhy()
    {
        var logger = new RecordingLogger();

        StartupBanner.EmitBackendChoice(logger, requestedBackendInput: null,
            AutomaticBackend.Choose(Probes(cuda: () => A5000)));

        RecordingLogger.Entry entry = Assert.Single(logger.Entries);
        Assert.Equal(LogLevel.Information, entry.Level);
        Assert.Equal("Backend: ggml_cuda (auto: CUDA device found: NVIDIA RTX A5000; --backend overrides)", entry.Message);
    }

    [Fact]
    public void ServerBanner_WarnsOnceWhenAGpuIsGivenUp()
    {
        var logger = new RecordingLogger();

        StartupBanner.EmitBackendChoice(logger, requestedBackendInput: null,
            AutomaticBackend.Choose(Probes(cudaBuilt: false, cuda: () => A5000)));

        Assert.Equal(2, logger.Entries.Count);
        Assert.Contains("Backend: ggml_cpu (auto:", logger.Entries[0].Message, StringComparison.Ordinal);
        RecordingLogger.Entry warning = Assert.Single(logger.Entries, e => e.Level == LogLevel.Warning);
        Assert.Contains("ggml_cpu runs instead", warning.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("cuda")]
    [InlineData("ggml_cpu")]
    [InlineData("GGML-CUDA")]
    public void ServerBanner_AnExplicitBackendWins_AndIsNotSecondGuessed(string requested)
    {
        var logger = new RecordingLogger();

        // Even with a machine whose automatic choice would warn, an explicit backend is reported as asked.
        StartupBanner.EmitBackendChoice(logger, requested,
            AutomaticBackend.Choose(Probes(cudaBuilt: false, cuda: () => A5000)));

        RecordingLogger.Entry entry = Assert.Single(logger.Entries);
        Assert.Equal(LogLevel.Information, entry.Level);
        Assert.Equal($"Backend: {BackendCatalog.Canonicalize(requested)} (requested by --backend, BACKEND or a --config file)", entry.Message);
    }

    [Fact]
    public void ServerBuild_AnExplicitBackendIsKept()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-auto-backend-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            ServerHostingOptions options = ServerOptionsBuilder.Build(new[] { "--backend", "cpu", "--no-skills" }, dir);
            Assert.Equal("cpu", options.DefaultBackend);
            Assert.Equal("cpu", ServerOptionsBuilder.ReadConfiguredBackendInput(new[] { "--backend", "cpu" }));
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch { /* best effort */ }
        }
    }

    [Fact]
    public void BothUsagePages_SayTheDefaultIsAutomatic()
    {
        var server = new StringWriter();
        ServerUsage.PrintUsage(server);
        var cli = new StringWriter();
        CliUsage.PrintUsage(cli);

        foreach (string page in new[] { server.ToString(), cli.ToString() })
        {
            string flat = Regex.Replace(page, @"\s+", " ");
            Assert.Contains("Default: auto", flat, StringComparison.Ordinal);
            Assert.Contains("ggml_cuda when this build has CUDA and the driver reports a usable CUDA device", flat, StringComparison.Ordinal);
            Assert.DoesNotContain("ggml_cpu elsewhere", flat, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void TheCliStillTearsGgmlDownWhenNoBackendIsNamed()
    {
        // The automatic choice is always a GGML backend.
        foreach (string backend in new[] { AutomaticBackend.CudaBackend, AutomaticBackend.CpuBackend, AutomaticBackend.MacBackend })
            Assert.StartsWith("ggml_", backend, StringComparison.Ordinal);
        Assert.True(TensorSharp.Cli.Program.ShouldShutdownGgml(null, nativeLibraryLoaded: false));
    }

    private sealed class RecordingLogger : ILogger
    {
        public sealed record Entry(LogLevel Level, string Message);

        public List<Entry> Entries { get; } = new();

        public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception,
            Func<TState, Exception?, string> formatter)
            => Entries.Add(new Entry(logLevel, formatter(state, exception)));
    }
}
