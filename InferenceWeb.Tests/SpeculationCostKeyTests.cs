// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System.Runtime.InteropServices;
using TensorSharp.Models;
using TensorSharp.Runtime.Speculative;

namespace InferenceWeb.Tests;

// What a speculation cost table is kept under (StandardDecoderModel.SpecCosts.cs): the processor and the device it was
// measured on, and not the host's name, which is another one in every container.
public sealed class SpeculationCostKeyTests : IDisposable
{
    private const string Xeon = "X64=Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz x16";
    private readonly string _dir = Directory.CreateTempSubdirectory("ts-spec-key-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    /// <summary>
    /// The table one container left on a volume is found by the next one of the same kind. The key is compared whole:
    /// what it holds is listed here, so a part that differs between two such hosts (their name) fails the test.
    /// </summary>
    [Fact]
    public void ATableIsFoundOnAnotherHostOfTheSameKind_AndNotWithAnotherProcessorOrDevice()
    {
        string model = Path.Combine(_dir, "model.gguf"), costs = Path.Combine(_dir, "costs");
        File.WriteAllBytes(model, new byte[64]);
        string Key(string processor = Xeon, string gpu = "NVIDIA A40", string? visible = null)
            => SpeculationCostTable.IdentityFor([model], "qwen4exp", "block(7)x7", "GgmlCuda",
                StandardDecoderModel.SpecCostDevice(processor, name => name == "CUDA_VISIBLE_DEVICES" ? visible : null,
                    StandardDecoderModel.SpecCostDeviceNames("Cuda", [0], _ => gpu)) + "/x16", "build-a");
        SpeculationCostTable? Find(string key) => SpeculationCostTable.TryLoad(SpeculationCostTable.PathFor(costs, key), key);

        string measured = Key();
        Assert.Equal($"model.gguf|64|qwen4exp|block(7)x7|GgmlCuda|{Xeon}/Cuda:0=NVIDIA A40/x16|build-a", measured);
        var table = new SpeculationCostTable { Identity = measured, PlainMicros = 9_800 };
        table.StepMicros[1] = 9_900;
        Assert.True(table.TrySave(SpeculationCostTable.PathFor(costs, measured)));

        Assert.Equal(9_800, Find(Key())?.PlainMicros);
        Assert.Null(Find(Key(processor: "X64=AMD EPYC 7763 64-Core Processor x16")));
        Assert.Null(Find(Key(processor: Xeon.Replace("x16", "x8"))));
        Assert.Null(Find(Key(gpu: "NVIDIA RTX PRO 4500 Blackwell")));
        Assert.Null(Find(Key(visible: "1")));
    }

    /// <summary>A native library built anew beside the same assemblies (other kernels, another ggml release) is told from the one before by its file:
    /// its length, and what its head holds of its contents. Nothing else of the file counts: a copy of it is the same library.</summary>
    [Fact]
    public void ANativeLibraryIsKnownByItsContents()
    {
        string Library(string name, int length, int at)
        {
            var bytes = new byte[length];
            new Random(1).NextBytes(bytes);
            if (at >= 0) bytes[at] ^= 1;
            string path = Path.Combine(_dir, name);
            File.WriteAllBytes(path, bytes);
            return TensorSharp.GGML.GgmlBasicOps.NativeLibraryIdOf(path);
        }
        string id = Library("a", 40000, -1);
        Assert.Equal(id, Library("b", 40000, -1));
        Assert.NotEqual(id, Library("c", 40000, 700));
        Assert.NotEqual(id, Library("d", 40008, -1));
        Assert.NotEqual("", Library("e", 100, -1));
        Assert.Equal("", TensorSharp.GGML.GgmlBasicOps.NativeLibraryIdOf(Path.Combine(_dir, "missing")));
        Assert.Equal("", TensorSharp.GGML.GgmlBasicOps.NativeLibraryIdOf(null));
    }

    /// <summary>This host's processor is its architecture, its name and its threads, and nothing else.</summary>
    [Fact]
    public void TheProcessorOfThisHostIsItsNameAndItsThreads()
    {
        string? name = OperatingSystem.IsLinux() ? StandardDecoderModel.ProcessorInCpuInfo(File.ReadLines("/proc/cpuinfo"))
            : OperatingSystem.IsWindows() ? Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER")
            : CpuWorkerPool.MacProcessorName();
        if (OperatingSystem.IsMacOS()) Assert.False(string.IsNullOrWhiteSpace(name));
        string named = string.IsNullOrWhiteSpace(name) ? "" : "=" + name.Trim();
        Assert.Equal($"{RuntimeInformation.ProcessArchitecture}{named} x{Environment.ProcessorCount}", StandardDecoderModel.SpecCostProcessor());
    }

    [Theory]
    [InlineData("processor\t: 0\nvendor_id\t: GenuineIntel\nmodel\t\t: 106\nmodel name\t: Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz\nprocessor\t: 1\nmodel name\t: Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz",
        "Intel(R) Xeon(R) Gold 6342 CPU @ 2.80GHz")]
    [InlineData("processor\t: 0\nCPU implementer\t: 0x41\nCPU variant\t: 0x0\nCPU part\t: 0xd87\n\nprocessor\t: 1\nCPU implementer\t: 0x41\nCPU part\t: 0xd85\n\nprocessor\t: 2\nCPU implementer\t: 0x41\nCPU part\t: 0xd87",
        "0x41/0xd85+0x41/0xd87")]
    [InlineData("processor\t: 0\nBogoMIPS\t: 50.00", "")]
    public void TheProcessorIsReadFromCpuInfo(string text, string expected)
        => Assert.Equal(expected, StandardDecoderModel.ProcessorInCpuInfo(text.Split('\n')));
}
