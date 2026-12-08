// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Models.Architecture;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>How a load places the model's layers (D07).</summary>
    public enum LoadPlacementMode
    {
        /// <summary>One device.</summary>
        SingleDevice,

        /// <summary><c>--tp N</c> on this node: every layer split across N devices that reduce.</summary>
        TensorParallel,

        /// <summary><c>--tp</c> across nodes (<c>--tp-node-id</c>/<c>--tp-peers</c>).</summary>
        DistributedTensorParallel,

        /// <summary><c>--layer-split N</c>: contiguous whole layers per device.</summary>
        LayerSplit,

        /// <summary><c>--tp T --layer-split P</c>: P stages, each a T-device tensor-parallel group.</summary>
        Hybrid,

        /// <summary>A layer split across nodes; this node runs some of the stages.</summary>
        DistributedLayerSplit,
    }

    /// <summary>What a load does with a <c>--n-cpu-moe</c> / <c>--cpu-moe</c> request (D07).</summary>
    public enum ExpertOffloadDecision
    {
        /// <summary>Not requested.</summary>
        Off,

        /// <summary>Requested and honoured: routed experts stay in host memory.</summary>
        Active,

        /// <summary>Requested but without effect on this checkpoint (a dense family, no routed experts); a notice says so.</summary>
        Inert,
    }

    /// <summary>Where a piece of a load decision's evidence comes from (D07). The three are kept apart: a family declaring a
    /// mechanism is not proof that the devices exist, and neither is proof that the combination was ever run.</summary>
    public enum LoadEvidenceSource
    {
        /// <summary>The architecture's serving contract declares the mechanism on the backend (static support).</summary>
        StaticDeclaration,

        /// <summary>The contract allows it only as the family's fixture loopback over virtual ranks on one device, which is
        /// never evidence of multi-device execution.</summary>
        FixtureLoopback,

        /// <summary>The backend made the devices the plan needs (device availability), recorded once the backend session
        /// exists.</summary>
        DeviceAvailability,
    }

    /// <summary>One fact a load decision rested on (D07).</summary>
    /// <param name="Mechanism">The serving mechanism the fact is about.</param>
    /// <param name="Backend">The backend.</param>
    /// <param name="Source">Static declaration, fixture loopback or device availability.</param>
    /// <param name="Detail">What was found (the declared backends, the devices made).</param>
    public sealed record LoadEvidence(ServingMechanism Mechanism, BackendType Backend, LoadEvidenceSource Source, string Detail);

    public abstract partial class ModelBase
    {
        /// <summary>Device availability for a multi-device plan (D07): what the backend session actually made, kept apart from
        /// the contract's declaration.</summary>
        private LoadEvidence DeviceEvidence(ResolvedLoadPlan plan)
        {
            ITensorParallelGroup group = (ITensorParallelGroup)LayerSplitGroup ?? _tpGroup;
            ServingMechanism mechanism = plan.Placement switch
            {
                LoadPlacementMode.Hybrid => ServingMechanism.HybridParallel,
                LoadPlacementMode.LayerSplit or LoadPlacementMode.DistributedLayerSplit => ServingMechanism.LayerSplit,
                _ => ServingMechanism.TensorParallel,
            };
            string detail = group == null
                ? $"{plan.LocalDevices} local device(s) planned; the backend session made no device group"
                : $"device group of {group.Degree} local rank(s), {group.NodeCount} node(s), {group.GlobalDegree} rank(s) in all" +
                  (group.IsActive ? "" : " (inactive)");
            return new LoadEvidence(mechanism, plan.Backend, LoadEvidenceSource.DeviceAvailability, detail);
        }
    }

    /// <summary>
    /// The resolved load plan (D07): the one decision a model was loaded under, made by
    /// <see cref="ModelBase.ResolveLoadPlan"/> from the architecture's serving contract before any native setting is applied or
    /// any weight read: the placement mode and degrees, what happens to an expert-offload request, the notes the load printed
    /// and the evidence each check rested on. Validation evidence (which combinations the tests and benchmarks actually ran)
    /// stays in the conformance tests and the validation records, never inferred from this plan.
    /// </summary>
    /// <param name="Architecture">The architecture id.</param>
    /// <param name="Backend">The backend.</param>
    /// <param name="Placement">How the layers are placed.</param>
    /// <param name="TpDegree">Tensor-parallel ranks this process drives (1 without tensor parallelism).</param>
    /// <param name="LayerSplitDegree">Whole-layer stages this process runs (1 without a layer split).</param>
    /// <param name="ExpertOffload">What happens to an expert-offload request.</param>
    /// <param name="ExpertOffloadNote">The notice of an inert request, or null.</param>
    /// <param name="Notes">The placement lines the load prints.</param>
    /// <param name="Evidence">What each check rested on.</param>
    public sealed record ResolvedLoadPlan(string Architecture, BackendType Backend, LoadPlacementMode Placement, int TpDegree,
        int LayerSplitDegree, ExpertOffloadDecision ExpertOffload, string ExpertOffloadNote, IReadOnlyList<string> Notes,
        IReadOnlyList<LoadEvidence> Evidence)
    {
        /// <summary>Devices this process drives under the plan.</summary>
        public int LocalDevices => Placement switch
        {
            LoadPlacementMode.Hybrid => TpDegree * LayerSplitDegree,
            LoadPlacementMode.LayerSplit or LoadPlacementMode.DistributedLayerSplit => LayerSplitDegree,
            _ => TpDegree,
        };

        /// <summary>The plan with one more piece of evidence.</summary>
        public ResolvedLoadPlan WithEvidence(LoadEvidence evidence) => this with { Evidence = Evidence.Append(evidence).ToArray() };

        /// <summary>One line for logs: the placement, its degrees and the expert-offload decision.</summary>
        public string Describe()
        {
            string degrees = Placement switch
            {
                LoadPlacementMode.SingleDevice => "1 device",
                LoadPlacementMode.Hybrid => $"{LayerSplitDegree} stages x tp {TpDegree}",
                LoadPlacementMode.LayerSplit or LoadPlacementMode.DistributedLayerSplit => $"{LayerSplitDegree} stage(s)",
                _ => $"tp {TpDegree}",
            };
            return $"{Architecture} on {BackendNames.OptionName(Backend)}: {Placement} ({degrees}), expert offload {ExpertOffload}";
        }
    }
}
