// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using TensorSharp.GGML;

namespace TensorSharp.Models
{
    /// <summary>
    /// The room a step's work is sized to, with the shared compute arenas a prompt step regrows in place, on every device of the
    /// step (StandardDecoderModel.Slots.cs: PromptRowsWithinRoom, ReleasePromptArenaForDecode, NarrowestGgmlPromptStepBytes, the
    /// learned bytes a prompt row takes). One device: its reading (<see cref="DeviceRoomReading"/>) and the active rank's arenas, as
    /// the sizing was measured. A mesh (tensor-parallel ranks, layer-split stages): each device's own reading
    /// (<see cref="MeshDeviceMemory"/>) and, on a GGML device, its own arenas by rank (TSGgml_SharedArenaBytesOfRank); the step
    /// fits where it fits every device by that device's own bytes a row (PromptRowsThatFit).
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        /// <summary>The GGML rank of mesh device (<paramref name="stage"/>, <paramref name="rank"/>), or -1 (another executor's).</summary>
        private int GgmlRankOf(int stage, int rank) => _mesh.Allocator(stage, rank) is GgmlAllocator ggml ? ggml.DeviceId : -1;

        /// <summary>The shared arenas a prompt step regrows in place (the one-shot graphs' prompt arena and the MoE-stream graphs')
        /// on mesh device (<paramref name="stage"/>, <paramref name="rank"/>): the active rank's on one device.</summary>
        private long StepArenaBytes(int stage, int rank)
        {
            if (_mesh.IsSingleDevice)
            {
                var one = GgmlBasicOps.SharedArenaBytes();
                return one.Prompt + one.MoeStream;
            }
            int ggml = GgmlRankOf(stage, rank);
            if (ggml < 0) return 0;
            var arenas = GgmlBasicOps.SharedArenaBytes(ggml);
            return arenas.Prompt + arenas.MoeStream;
        }

        /// <summary>
        /// The step's room counting the arenas it regrows in place: on its tightest device, the free bytes and that device's arenas,
        /// its total, and the arenas alone (<see cref="NarrowestGgmlPromptStepBytes"/>); null where a device cannot say.
        /// </summary>
        private (long Room, long Total, long Arenas)? StepRoomWithArenas()
        {
            if (_mesh.IsSingleDevice)
            {
                if (DeviceRoomReading() is not { } m) return null;
                long arenas = StepArenaBytes(0, 0);
                return (m.Free + arenas, m.Total, arenas);
            }
            (long Room, long Total, long Arenas)? tightest = null;
            for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                {
                    if (MeshDeviceMemory(stage, rank) is not { } m) return null;
                    long arenas = StepArenaBytes(stage, rank);
                    if (tightest is not { } t || m.Free + arenas < t.Room) tightest = (m.Free + arenas, m.Total, arenas);
                }
            return tightest;
        }

        /// <summary>Each of the step's devices' room counting the arenas it regrows in place, by stage, then rank
        /// (<see cref="StepArenasByDevice"/>'s order); null where a device cannot say.</summary>
        private long[] StepRoomsWithArenas()
        {
            if (_mesh.IsSingleDevice) return StepRoomWithArenas() is { Total: > 0 } one ? [one.Room] : null;
            var rooms = new long[_mesh.Stages * _mesh.TensorParallel];
            for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                {
                    if (MeshDeviceMemory(stage, rank) is not { Total: > 0 } m) return null;
                    rooms[stage * _mesh.TensorParallel + rank] = m.Free + StepArenaBytes(stage, rank);
                }
            return rooms;
        }

        /// <summary>Each of the step's devices' shared arenas, by stage, then rank.</summary>
        private long[] StepArenasByDevice()
        {
            if (_mesh.IsSingleDevice) return [StepArenaBytes(0, 0)];
            var arenas = new long[_mesh.Stages * _mesh.TensorParallel];
            for (int i = 0; i < arenas.Length; i++) arenas[i] = StepArenaBytes(i / _mesh.TensorParallel, i % _mesh.TensorParallel);
            return arenas;
        }

        /// <summary>The largest of the step's devices' arenas (what a prompt step grew them to, on the device it grew most).</summary>
        private long StepArenaBytesMost()
        {
            if (_mesh.IsSingleDevice) return StepArenaBytes(0, 0);
            long most = 0;
            for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                    most = System.Math.Max(most, StepArenaBytes(stage, rank));
            return most;
        }

        /// <summary>Every device's shared arenas, for a log line: prompt + MoE stream, MiB.</summary>
        private string DescribeStepArenas()
        {
            if (_mesh.IsSingleDevice)
            {
                var one = GgmlBasicOps.SharedArenaBytes();
                return $"{one.Prompt >> 20} + {one.MoeStream >> 20} MiB";
            }
            var each = new System.Collections.Generic.List<string>();
            for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                    if (GgmlRankOf(stage, rank) is int ggml and >= 0)
                    {
                        var arenas = GgmlBasicOps.SharedArenaBytes(ggml);
                        each.Add($"device {ggml}: {arenas.Prompt >> 20} + {arenas.MoeStream >> 20} MiB");
                    }
            return string.Join(", ", each);
        }

        /// <summary>The free memory of each of the step's devices and its shared arenas, for a log line.</summary>
        private string DescribeStepRoom()
        {
            var free = new System.Collections.Generic.List<string>();
            if (_mesh.IsSingleDevice) free.Add($"{(DeviceRoomReading()?.Free ?? 0) >> 20}");
            else
                for (int stage = 0; stage < _mesh.Stages; stage++)
                    for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                        free.Add($"{(MeshDeviceMemory(stage, rank)?.Free ?? 0) >> 20}");
            return $"free {string.Join(", ", free)} MiB; arenas, prompt + MoE stream: {DescribeStepArenas()}; reserved {GgmlReservedBytes >> 20} MiB";
        }

        /// <summary>The largest one-shot prompt arena of the step's devices (the active rank's on one device): what
        /// <see cref="ReleaseStepPromptArenas"/> gives back.</summary>
        private long StepPromptArenaBytesMost()
        {
            if (_mesh.IsSingleDevice) return GgmlBasicOps.SharedArenaBytes().Prompt;
            long most = 0;
            for (int stage = 0; stage < _mesh.Stages; stage++)
                for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                    if (GgmlRankOf(stage, rank) is int ggml and >= 0)
                        most = System.Math.Max(most, GgmlBasicOps.SharedArenaBytes(ggml).Prompt);
            return most;
        }

        /// <summary>The prompt arena of every GGML device of the step given back (the active rank's on one device; each mesh
        /// device's under its own rank, the calling thread's rank restored).</summary>
        private void ReleaseStepPromptArenas()
        {
            if (_mesh.IsSingleDevice)
            {
                GgmlBasicOps.ReleaseReuseComputeBuffers();
                return;
            }
            int previous = GgmlBasicOps.GetActiveRank();
            try
            {
                for (int stage = 0; stage < _mesh.Stages; stage++)
                    for (int rank = 0; rank < _mesh.TensorParallel; rank++)
                        if (GgmlRankOf(stage, rank) is int ggml and >= 0)
                        {
                            GgmlBasicOps.SetActiveRank(ggml);
                            GgmlBasicOps.ReleaseReuseComputeBuffers();
                        }
            }
            finally
            {
                GgmlBasicOps.SetActiveRank(previous);
            }
        }
    }
}
