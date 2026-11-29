// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>D06: a tensor-parallel load shards exactly what its <see cref="WeightShardPlan"/> describes.</summary>
internal static class WeightShardPlanAssertions
{
    /// <summary>Every described matrix, vector or expert member the checkpoint has is held per rank and no longer whole;
    /// the layers' roles are the ones <paramref name="expectedRoles"/> names.</summary>
    public static void AssertApplied(StandardDecoderModel model, params WeightRole[] expectedRoles)
    {
        WeightShardPlan plan = model.WeightShardPlan;
        Assert.NotNull(plan);
        Assert.NotEmpty(plan.Specs);
        var roles = plan.Specs.Select(s => s.Role).ToHashSet();
        foreach (WeightRole role in expectedRoles)
            Assert.Contains(role, roles);
        int checkedSpecs = 0;
        foreach (WeightShardSpec spec in plan.Specs)
        {
            Assert.InRange(spec.Layer, 0, model.Config.NumLayers - 1);
            Assert.True(spec.SegmentsDivideBy(model.Mesh.TensorParallel), $"{spec} does not divide by the mesh");
            if (spec.IsPattern || spec.Storage is WeightStorage.FamilyOwned or WeightStorage.ExpertStack) continue;
            (bool sharded, bool whole) = model.WeightResidencyForTests(spec.Name);
            if (!sharded && !whole) continue;   // a described weight this checkpoint does not have (a dense layer's gate)
            Assert.True(sharded, $"{spec} was described but stayed whole");
            Assert.False(whole, $"{spec} is held both per rank and whole");
            checkedSpecs++;
        }
        Assert.True(checkedSpecs > 0, "no described weight was found in the checkpoint");
        // Names are unique: one layout per weight.
        var names = plan.Specs.Where(s => !s.IsPattern && s.Storage != WeightStorage.FamilyOwned).Select(s => s.Name).ToList();
        Assert.Equal(names.Count, names.Distinct().Count());
    }
}
