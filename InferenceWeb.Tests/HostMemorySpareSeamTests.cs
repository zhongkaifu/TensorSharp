// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using TensorSharp;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// What a test's prefix cache keeps does not depend on what else the machine runs: the test assembly sets the host's spare
/// memory as not measured for every model (GgmlBackendTestInitializer, once), so a follow-up's reuse no longer fails when
/// other programs hold the Mac's memory ("the machine is 192 MiB short of memory; evicted ..., kept 0 MiB"); a test opts
/// into the pressure path for its own flow or its own model, never another test's.
/// </summary>
public sealed class HostMemorySpareSeamTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"ts-host-spare-{Guid.NewGuid():N}");

    public HostMemorySpareSeamTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    private ModelBase Load()
        => ModelBase.Create(new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }
            .Write(Path.Combine(_dir, "m.gguf")), BackendType.Cpu, ModelPlacementOptions.Default);

    [Fact]
    public void ATestsModelSeesNoHostDeficitWhateverTheMachineRuns()
    {
        Assert.NotNull(ModelBase.HostMemorySpareDefaultForTests);
        using ModelBase model = Load();
        Assert.Equal(0, model.QueryHostMemoryDeficitBytes());
    }

    [Fact]
    public void ATestOptsIntoThePressurePathForItsFlowOrItsModel()
    {
        using ModelBase model = Load();
        Func<long?> previous = ModelBase.HostMemorySpareOnFlowForTests.Value;
        try
        {
            ModelBase.HostMemorySpareOnFlowForTests.Value = () => -(3L << 30);
            Assert.Equal(3L << 30, model.QueryHostMemoryDeficitBytes());
            model.HostMemorySpareForTests = () => -(1L << 30);   // the model's own stand-in wins
            Assert.Equal(1L << 30, model.QueryHostMemoryDeficitBytes());
        }
        finally
        {
            ModelBase.HostMemorySpareOnFlowForTests.Value = previous;
        }
    }

    /// <summary>A Mac short of memory stands part of its reserve gone while conversations take turns; a machine that is not
    /// short, or is not measured, has nothing to stand.</summary>
    [Fact]
    public void AModelStandsHalfTheReserveOfAMachineShortOfMemory()
    {
        using ModelBase model = Load();
        model.HostMemorySpareForTests = () => -1;
        Assert.InRange(model.ToleratedMemoryDeficitBytes(), 3_500_000_000L, long.MaxValue);
        model.HostMemorySpareForTests = () => 1;
        Assert.Equal(0, model.ToleratedMemoryDeficitBytes());
        model.HostMemorySpareForTests = () => null;
        Assert.Equal(0, model.ToleratedMemoryDeficitBytes());
    }

    [Fact]
    public void TheAssemblyDefaultIsSetOnce()
        => Assert.Throws<InvalidOperationException>(() => ModelBase.UseHostMemorySpareDefaultForTests(() => null));
}
