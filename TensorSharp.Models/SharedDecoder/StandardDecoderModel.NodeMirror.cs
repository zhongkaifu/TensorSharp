// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Security.Cryptography;
using System.Text;

using TensorSharp.Runtime.Scheduling.PrefixCache;

namespace TensorSharp.Models
{
    /// <summary>
    /// Serving over the nodes of a multi-node placement as graphs (D12): the slot API the engine drives
    /// (<see cref="TensorSharp.Runtime.IUnifiedBatchModel"/>, the prefix cache's slot operations) runs on every node. The driver
    /// mirrors each operation to the workers (a model control op with its arguments) before it runs it; a worker runs the same
    /// operation (<see cref="HandleSlotControl"/>), so every node keeps the same requests' slots and retained prefixes, of the
    /// same lengths, and steps over them together (the stage hand-offs of a pipeline, the collectives of tensor parallelism).
    /// The driver decides: its results go to the engine, a worker's are dropped. After each operation that adds, drops or
    /// moves a slot, the nodes vote on what they hold (each slot's request and length, each retained prefix's key and length):
    /// a node that differs (an eviction its own memory forced) stops the group rather than serve other rows. Off across the
    /// nodes: greedy ids (the logits come to the driver), row IO (driven requests), idle slices and checkpoint files.
    /// </summary>
    public abstract partial class StandardDecoderModel
    {
        private const int SlotOpEnsure = TpControlModelFirst + 60;            // [vote, reserve, required, id]
        private const int SlotOpForward = TpControlModelFirst + 61;           // [vote, wantLogits, n, (start, id, tokens) x n]
        private const int SlotOpRelease = TpControlModelFirst + 62;           // [vote, id]
        private const int SlotOpRewind = TpControlModelFirst + 63;            // [vote, tokens, id]
        private const int SlotOpRetain = TpControlModelFirst + 64;            // [vote, id, key]
        private const int SlotOpDiscard = TpControlModelFirst + 65;           // [vote, reason, n, keys]
        private const int SlotOpClone = TpControlModelFirst + 66;             // [vote, required, key, id]
        private const int SlotOpRebind = TpControlModelFirst + 67;            // [vote, key, id]
        private const int SlotOpCaptureCopy = TpControlModelFirst + 68;       // [vote, id, key]
        private const int SlotOpCaptureCheckpoint = TpControlModelFirst + 69; // [vote, mayShare, id, key]
        private const int SlotOpCaptureDonate = TpControlModelFirst + 70;     // [vote, length, id, key]
        private const int SlotOpMaterialize = TpControlModelFirst + 71;       // [vote, op, payload, target, tokens, target tokens, required, ends, consumable]
        private const int SlotOpConvertPrimary = TpControlModelFirst + 72;    // [vote, length, key]
        private const int SlotOpMedia = TpControlModelFirst + 73;             // [vote, start, id, tokens]

        /// <summary>Whether the slot API runs over the nodes: a node of a multi-node pipeline as graphs, or of multi-node tensor
        /// parallelism as per-rank graphs.</summary>
        private bool SlotApiAcrossNodes => (IsMultiNodePipeline && RunsNodeGraphs)
            || (LayerSplitGroup == null && _tpGroup?.NodeCount > 1 && _rankGraphs);

        /// <summary>Slot operations nested in the one being mirrored (they are part of it on every node).</summary>
        private int _slotOpDepth;

        /// <summary>
        /// Slot operation <paramref name="op"/>: on the driver of nodes, its arguments (<paramref name="write"/>) go to every worker
        /// first; then <paramref name="body"/> runs; then, where <paramref name="vote"/> (the driver's choice, carried to the
        /// workers), the nodes vote on their slots. A nested operation is part of the outer one.
        /// </summary>
        private T MirrorSlotOp<T>(int op, Action<ControlWriter> write, bool vote, Func<T> body)
        {
            if (!SlotApiAcrossNodes) return body();
            if (_slotOpDepth > 0) return RunSlotOp(false, body, op);
            if (IsDistributedDriver)
            {
                var w = new ControlWriter().Int(vote ? 1 : 0);
                write(w);
                BroadcastModelControl(op, w.ToArray());
            }
            return RunSlotOp(vote, body, op);
        }

        private T RunSlotOp<T>(bool vote, Func<T> body, int op)
        {
            T result;
            _slotOpDepth++;
            try { result = body(); }
            catch (Exception failure)
            {
                if (_slotOpDepth == 1 && SlotApiAcrossNodes) AbortDistributedModelControl(failure);
                throw;
            }
            finally { _slotOpDepth--; }
            if (vote && _slotOpDepth == 0) AgreeOnSlots(op);
            return result;
        }

        /// <summary>The nodes hold the same slots (request, length) and retained prefixes (key, length); otherwise the group stops.</summary>
        private void AgreeOnSlots(int op)
        {
            var text = new StringBuilder();
            void Add(Dictionary<string, Slot> slots)
            {
                if (slots == null) return;
                var keys = new List<string>(slots.Keys);
                keys.Sort(StringComparer.Ordinal);
                foreach (string key in keys) text.Append(key).Append(':').Append(slots[key].Length).Append('|');
            }
            Add(_slots);
            text.Append('#');
            Add(_retainedSlots);
            ITensorParallelGroup group = (ITensorParallelGroup)LayerSplitGroup ?? _tpGroup;
            if (!NodesAgree((INestedTensorParallelGroup)group, group.NodeCount, text.ToString(), withModel: false))
            {
                var failure = new InvalidOperationException($"{Config.Architecture}: the nodes hold different slots after slot operation " +
                    $"{op - TpControlModelFirst} (a node's own memory evicted a slot the others keep); the group stops.");
                AbortDistributedModelControl(failure);
                throw failure;
            }
        }

        /// <summary>A worker's side of the mirrored slot operations.</summary>
        private bool HandleSlotControl(int op, int[] payload)
        {
            if (op < SlotOpEnsure || op > SlotOpMedia) return false;
            var r = new ControlReader(payload);
            bool vote = r.Int() != 0;
            switch (op)
            {
                case SlotOpEnsure:
                {
                    int reserve = r.Int(), required = r.Int();
                    string id = r.Str();
                    RunSlotOp(vote, () => EnsureSequenceSlotHere(id, reserve, required), op);
                    break;
                }
                case SlotOpForward:
                {
                    bool wantLogits = r.Int() != 0;
                    int n = r.Int();
                    var ids = new string[n];
                    var chunks = new int[n][];
                    var starts = new int[n];
                    for (int s = 0; s < n; s++)
                    {
                        starts[s] = r.Int();
                        ids[s] = r.Str();
                        chunks[s] = r.Ints();
                    }
                    RunSlotOp(vote, () =>
                    {
                        bool ran = TryForwardSlots(ids, chunks, starts, new float[n][], null,
                            wantLogits ? null : new SlotRowIO { Logits = false });
                        if (ran) ReplenishSpareSlot(chunks);
                        return ran;
                    }, op);
                    break;
                }
                case SlotOpRelease:
                {
                    string id = r.Str();
                    RunSlotOp(vote, () => { OnSequenceReleasedHere(id); return true; }, op);
                    break;
                }
                case SlotOpRewind:
                {
                    int tokens = r.Int();
                    string id = r.Str();
                    RunSlotOp(vote, () => TryRewindSequenceStateHere(id, tokens), op);
                    break;
                }
                case SlotOpRetain:
                {
                    string id = r.Str(), key = r.Str();
                    RunSlotOp(vote, () => RetainSequenceCacheAsHere(id, key), op);
                    break;
                }
                case SlotOpDiscard:
                {
                    var reason = (ReleaseReason)r.Int();
                    int n = r.Int();
                    var keys = new string[n];
                    for (int i = 0; i < n; i++) keys[i] = r.Str();
                    RunSlotOp(vote, () => { DiscardRetainedCachesHere(keys, reason); return true; }, op);
                    break;
                }
                case SlotOpClone:
                {
                    int required = r.Int();
                    string key = r.Str(), id = r.Str();
                    RunSlotOp(vote, () => TryCloneRetainedCacheHere(key, id, required), op);
                    break;
                }
                case SlotOpRebind:
                {
                    string key = r.Str(), id = r.Str();
                    RunSlotOp(vote, () => TryRebindRetainedCacheHere(key, id), op);
                    break;
                }
                case SlotOpCaptureCopy:
                {
                    string id = r.Str(), key = r.Str();
                    RunSlotOp(vote, () => TryCaptureCopyHere(id, key, out _), op);
                    break;
                }
                case SlotOpCaptureCheckpoint:
                {
                    bool share = r.Int() != 0;
                    string id = r.Str(), key = r.Str();
                    RunSlotOp(vote, () => TryCaptureCheckpointHere(id, key, share, out _), op);
                    break;
                }
                case SlotOpCaptureDonate:
                {
                    int length = r.Int();
                    string id = r.Str(), key = r.Str();
                    RunSlotOp(vote, () => TryCaptureDonateHere(id, key, length, out _), op);
                    break;
                }
                case SlotOpMaterialize:
                {
                    var kind = (MaterializeOp)r.Int();
                    string key = r.Str(), target = r.Str();
                    int tokens = r.Int(), targetTokens = r.Int(), required = r.Int();
                    bool ends = r.Int() != 0;
                    int consumableCount = r.Int();
                    string[] consumable = consumableCount < 0 ? null : new string[consumableCount];
                    for (int i = 0; i < consumableCount; i++) consumable[i] = r.Str();
                    var request = new MaterializeRequest(kind, key, target, tokens, targetTokens, required, consumable, ends);
                    RunSlotOp(vote, () => TryMaterializeHere(request), op);
                    break;
                }
                case SlotOpConvertPrimary:
                {
                    int length = r.Int();
                    string key = r.Str();
                    RunSlotOp(vote, () => TryConvertPrimaryHere(key, length, out _), op);
                    break;
                }
                case SlotOpMedia:
                {
                    int start = r.Int();
                    string id = r.Str();
                    int[] tokens = r.Ints();
                    RunSlotOp(vote, () => ForwardUnifiedMediaHere(id, tokens, start), op);
                    break;
                }
            }
            return true;
        }

        /// <summary>A slot step's arguments for the workers (<see cref="SlotOpForward"/>).</summary>
        private static void WriteSlotStep(ControlWriter w, IReadOnlyList<string> requestIds, IReadOnlyList<int[]> chunks, int[] starts, bool wantLogits)
        {
            w.Int(wantLogits ? 1 : 0).Int(requestIds.Count);
            for (int s = 0; s < requestIds.Count; s++) w.Int(starts[s]).Str(requestIds[s]).Ints(chunks[s] ?? Array.Empty<int>());
        }

        /// <summary>A control op's payload: ints, strings ([length, UTF-16 units]) and int arrays ([length, values]).</summary>
        private sealed class ControlWriter
        {
            private readonly List<int> _values = new();
            public ControlWriter Int(int value) { _values.Add(value); return this; }
            public ControlWriter Str(string value)
            {
                value ??= "";
                _values.Add(value.Length);
                foreach (char c in value) _values.Add(c);
                return this;
            }
            public ControlWriter Ints(int[] values)
            {
                _values.Add(values.Length);
                _values.AddRange(values);
                return this;
            }
            public int[] ToArray() => _values.ToArray();
        }

        private struct ControlReader
        {
            private readonly int[] _payload;
            private int _at;
            public ControlReader(int[] payload) { _payload = payload; _at = 0; }
            public int Int() => _payload[_at++];
            public string Str()
            {
                int n = Int();
                var chars = new char[n];
                for (int i = 0; i < n; i++) chars[i] = (char)_payload[_at++];
                return new string(chars);
            }
            public int[] Ints()
            {
                int n = Int();
                int[] values = _payload.AsSpan(_at, n).ToArray();
                _at += n;
                return values;
            }
        }
    }
}
