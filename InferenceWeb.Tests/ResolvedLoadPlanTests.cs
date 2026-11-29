// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.Linq;
using TensorSharp;
using TensorSharp.Models;
using TensorSharp.Models.Architecture;
using TensorSharp.Models.MiniMaxH3Image;

namespace InferenceWeb.Tests;

/// <summary>
/// D07: a load is made under one resolved plan (placement, degrees, expert offload) with the evidence each check rested on,
/// kept apart by source. The plan refuses exactly what the separate gates refused, with the same messages.
/// </summary>
public sealed class ResolvedLoadPlanTests
{
    private static readonly BackendType[] Backends = Enum.GetValues<BackendType>();

    private static Exception Catch(Action action)
    {
        try { action(); return null; }
        catch (Exception e) { return e; }
    }

    [Fact]
    public void ThePlanClassifiesEveryFamilyBackendAndDegreeAndRefusesAsTheGateDoes()
    {
        int compared = 0, refused = 0;
        foreach (ModelArchitectureDescriptor architecture in ModelArchitectureRegistry.All)
        foreach (BackendType backend in Backends)
        foreach ((int tp, int split) in new[] { (1, 1), (2, 1), (4, 1), (1, 2), (1, 4), (2, 2) })
        {
            ITensorParallelGroup group = null;
            int gateTp = 0, gateSplit = 0;
            Exception gate = Catch(() => gateTp = ModelBase.ResolveTensorParallelSupport(architecture, backend, tp, ref group, out gateSplit, split));
            ResolvedLoadPlan plan = null;
            Exception planned = Catch(() => plan = ModelBase.ResolveLoadPlan(architecture, backend, tp, null, split, null));
            string where = $"{architecture.Id} on {backend}, tp {tp}, split {split}";
            if (gate != null)
            {
                Assert.True(planned != null, $"{where}: the gate refused ({gate.Message}) but the plan accepted.");
                Assert.Equal(gate.GetType(), planned.GetType());
                Assert.Equal(gate.Message, planned.Message);
                refused++;
                continue;
            }
            Assert.True(planned == null, $"{where}: the plan refused ({planned?.Message}) but the gate accepted.");
            Assert.Equal(gateTp, plan.TpDegree);
            Assert.Equal(gateSplit, plan.LayerSplitDegree);
            Assert.Equal(architecture.Id, plan.Architecture);
            Assert.Equal(ExpertOffloadDecision.Off, plan.ExpertOffload);
            LoadPlacementMode expected = (tp, split) switch
            {
                (1, 1) => LoadPlacementMode.SingleDevice,
                (_, 1) => LoadPlacementMode.TensorParallel,
                (1, _) => LoadPlacementMode.LayerSplit,
                _ => LoadPlacementMode.Hybrid,
            };
            Assert.Equal(expected, plan.Placement);
            Assert.Equal(tp * split, plan.LocalDevices);
            // A multi-device plan rests on the contract's declaration (or its fixture loopback), never on nothing.
            if (expected != LoadPlacementMode.SingleDevice)
                Assert.Contains(plan.Evidence, e => e.Source is LoadEvidenceSource.StaticDeclaration or LoadEvidenceSource.FixtureLoopback);
            else
                Assert.Empty(plan.Evidence);
            Assert.DoesNotContain(plan.Evidence, e => e.Source == LoadEvidenceSource.DeviceAvailability);   // not before devices exist
            compared++;
        }
        Assert.True(compared > 0 && refused > 0, $"compared {compared}, refused {refused}");
    }

    [Fact]
    public void ASingleDeviceLoadKeepsItsPlanOnTheModel()
    {
        string dir = Path.Combine(Path.GetTempPath(), "ts-load-plan-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = new DenseDecoderSyntheticModelBuilder { Architecture = "mistral3", LayerCount = 2 }.Write(Path.Combine(dir, "m.gguf"));
            using ModelBase model = ModelBase.Create(path, BackendType.Cpu, ModelPlacementOptions.Default);
            ResolvedLoadPlan plan = model.LoadPlan;
            Assert.NotNull(plan);
            Assert.Equal(LoadPlacementMode.SingleDevice, plan.Placement);
            Assert.Equal((1, 1, 1), (plan.TpDegree, plan.LayerSplitDegree, plan.LocalDevices));
            Assert.Equal(ExpertOffloadDecision.Off, plan.ExpertOffload);
            Assert.Null(plan.ExpertOffloadNote);
            Assert.Empty(plan.Notes);
            Assert.Empty(plan.Evidence);
            Assert.Contains("SingleDevice", plan.Describe());
        }
        finally
        {
            try { Directory.Delete(dir, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void FixtureLoopbackIsNeverRecordedAsADeclaration()
    {
        foreach (ModelArchitectureDescriptor architecture in ModelArchitectureRegistry.All)
        {
            MechanismSupport tp = architecture.Serving[ServingMechanism.TensorParallel];
            if (tp.LoopbackBackend is not BackendType loopback || !tp.IsLoopback(loopback) || tp.Backends.Contains(loopback))
                continue;
            ResolvedLoadPlan plan = ModelBase.ResolveLoadPlan(architecture, loopback, 2, null, 1, null);
            Assert.All(plan.Evidence, e => Assert.Equal(LoadEvidenceSource.FixtureLoopback, e.Source));
        }
    }

    /// <summary>A safetensors model file (MiniMax-H3-Image's release) is loaded under the same one decision as a GGUF of the
    /// same denoiser: the plan is made and kept on the model, and it is the GGUF's plan, an expert-offload request included
    /// (inert on both, with the same notice).</summary>
    [PinnedGgmlServesFact(MiniMaxH3ImageFamily.ArchitectureId)]
    public void ASafetensorsLoadKeepsThePlanAGgufLoadKeeps()
    {
        using var safetensors = new MiniMaxH3ImageFixture(MiniMaxH3ImageFixture.BF16, safetensors: true);
        using var gguf = new MiniMaxH3ImageFixture(MiniMaxH3ImageFixture.BF16);
        using var vae = new MiniMaxH3ImageVaeFixture(2);
        MiniMaxH3ImageSwitchTests.Companions(safetensors.Dir, vae);
        MiniMaxH3ImageSwitchTests.Companions(gguf.Dir, vae);
        Assert.NotNull(ModelArchitectureRegistry.ResolveSafetensors(safetensors.DitPath));
        Assert.Null(ModelArchitectureRegistry.ResolveSafetensors(gguf.DitPath));
        BackendType backend = TestGates.PinnedGgmlBackend;

        ResolvedLoadPlan Load(string path)
        {
            using ModelBase model = ModelBase.Create(path, backend, ModelPlacementOptions.Default);
            Assert.IsType<MiniMaxH3ImageDiffusionModel>(model);
            return model.LoadPlan;
        }

        foreach (bool cpuMoe in new[] { false, true })
        {
            using IDisposable flow = cpuMoe ? MoeCpuOffloadConfig.AllLayersForCurrentFlowInTests() : null;
            ResolvedLoadPlan fromSafetensors = Load(safetensors.DitPath), fromGguf = Load(gguf.DitPath);
            Assert.NotNull(fromSafetensors);
            Assert.NotNull(fromGguf);
            Assert.Equal(MiniMaxH3ImageFamily.ArchitectureId, fromSafetensors.Architecture);
            Assert.Equal(LoadPlacementMode.SingleDevice, fromSafetensors.Placement);
            Assert.Equal((1, 1), (fromSafetensors.TpDegree, fromSafetensors.LayerSplitDegree));
            Assert.Equal(fromGguf.Describe(), fromSafetensors.Describe());
            Assert.Equal(fromGguf.Notes, fromSafetensors.Notes);
            Assert.Equal(fromGguf.Evidence, fromSafetensors.Evidence);
            Assert.Equal(fromGguf.ExpertOffloadNote, fromSafetensors.ExpertOffloadNote);
            Assert.Equal(cpuMoe ? ExpertOffloadDecision.Inert : ExpertOffloadDecision.Off, fromSafetensors.ExpertOffload);
            if (cpuMoe) Assert.Contains($"has no effect on '{MiniMaxH3ImageFamily.ArchitectureId}'", fromSafetensors.ExpertOffloadNote);
        }
    }

    /// <summary>A placement the plan refuses is refused for the safetensors release exactly as for a GGUF of the same denoiser,
    /// before anything loads (no companions exist: the factory is never reached).</summary>
    [Fact]
    public void ASafetensorsLoadRefusesWhatThePlanRefuses()
    {
        using var safetensors = new MiniMaxH3ImageFixture(MiniMaxH3ImageFixture.BF16, safetensors: true);
        using var gguf = new MiniMaxH3ImageFixture(MiniMaxH3ImageFixture.BF16);
        ModelArchitectureDescriptor architecture = ModelArchitectureRegistry.ResolveSafetensors(safetensors.DitPath);
        Assert.Equal(MiniMaxH3ImageFamily.ArchitectureId, architecture?.Id);
        int refused = 0;
        foreach ((BackendType backend, int tp, int split) in new[]
        {
            (BackendType.GgmlCuda, 2, 1), (BackendType.Cuda, 2, 2), (BackendType.GgmlCpu, 1, 2), (BackendType.GgmlCpu, 2, 1),
            (BackendType.GgmlMetal, 2, 1), (BackendType.GgmlCuda, 2, 2),
        })
        {
            Exception planned = Catch(() => ModelBase.ResolveLoadPlan(architecture, backend, tp, null, split, null));
            Assert.True(planned != null, $"{backend}, tp {tp}, split {split}: the plan accepted");
            var placement = ModelPlacementOptions.Default with { TpDegree = tp, LayerSplitDegree = split };
            foreach (string path in new[] { safetensors.DitPath, gguf.DitPath })
            {
                Exception loaded = Catch(() => ModelBase.Create(path, backend, placement)?.Dispose());
                Assert.True(loaded != null, $"{Path.GetFileName(path)} on {backend}, tp {tp}, split {split}: loaded");
                Assert.Equal(planned.GetType(), loaded.GetType());
                Assert.Equal(planned.Message, loaded.Message);
            }
            refused++;
        }
        Assert.Equal(6, refused);
    }
}
