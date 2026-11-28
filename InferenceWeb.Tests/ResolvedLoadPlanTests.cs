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
}
