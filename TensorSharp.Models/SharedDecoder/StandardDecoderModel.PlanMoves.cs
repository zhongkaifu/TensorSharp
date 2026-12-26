// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System.Collections.Generic;
using System.Linq;
using TensorSharp.Graph;

namespace TensorSharp.Models
{
    // Cached plans that move between requests. A plan binds its request's caches and recurrent states, and a conversation's next
    // turn runs in another slot than its last, or in its own grown to the new reservation: every width of window its drafts reached
    // had been traced again and built. An executor whose plans can move (GraphCapabilities.RelocatesPlans: ggml_metal and ggml_cpu)
    // runs the plan another request left instead, its state leaves bound to the new slot's.
    public abstract partial class StandardDecoderModel
    {
        /// <summary>Steps that ran as another request's plan moved to their states (<see cref="TakeMovedGraph"/>).</summary>
        internal int GraphMoves { get; private set; }

        /// <summary>Tests: every step whose own plan is not cached builds one, and a plan goes with the states it binds.</summary>
        internal bool GraphMovesDisabled { get; set; }

        /// <summary>Tests: the cached graphs that bind a slot's states, not those whose states were freed
        /// (<see cref="TryUnbindGraph"/>).</summary>
        internal int BoundGraphCountForTests => _graphCache.Values.Count(graph => graph.States != null) + _rankGraphCache.Count;

        /// <summary>Tests: the cached graphs that ended requests left.</summary>
        internal int EndedGraphCountForTests => _graphCache.Values.Count(graph => graph.RequestEnded);

        /// <summary>Tests: the plans over a running request's slot go, as when its states lose their device copies.</summary>
        internal void ForgetGraphsOfForTests(string requestId) => ForgetGraphsOf(_slots[requestId]);

        private bool MovesGraphs => !GraphMovesDisabled && GraphExecutor?.Capabilities.RelocatesPlans == true;

        /// <summary>
        /// A cached plan that computes what <paramref name="step"/> does over other states (the same
        /// <see cref="GraphEmitter.StructuralSignature"/>), moved to this step's and kept as its plan from now on; null where none can
        /// move. The one longest unused among those of requests that ended goes; with none, the longest unused of two or more, so
        /// that two requests stepping in turn keep a plan each and more pass theirs on (requests decode in shared steps, which are
        /// one structure whatever their order in it). A step kept to advance on it finds its signature gone. (Two fifths of
        /// the cycles of Qwen4-35B-A3B's agent tasks on an M5 Pro had built their plan, 3 to 4.5 ms each, 6 to 12 with four
        /// agents at once.)
        /// </summary>
        private CachedGraph TakeMovedGraph(GraphStep step)
        {
            if (!MovesGraphs) return null;
            LinkedListNode<(ulong, ulong)> take = null;
            bool ended = false;
            int running = 0;
            for (LinkedListNode<(ulong, ulong)> node = _graphLru.Last; node != null && !ended; node = node.Previous)
            {
                CachedGraph entry = _graphCache[node.Value];
                if (entry.Structure != step.StructuralSignature || entry.Stage != _activeStage || entry.Plan is not IRelocatableGraphPlan) continue;
                ended = entry.RequestEnded;
                if (ended || running++ == 0) take = node;
            }
            if (take == null || (!ended && running < 2)) return null;

            CachedGraph graph = _graphCache[take.Value];
            if (!((IRelocatableGraphPlan)graph.Plan).TryRelocate(step.StateLeaves))
            {
                if (graph.States == null) EvictGraph(take);   // it had no states of its own to go back to
                return null;
            }
            graph.States = step.StateStorages();
            graph.RequestEnded = false;
            Rekey(take, step.Signature);
            _graphLru.Remove(take);
            _graphLru.AddFirst(take);
            GraphMoves++;
            return graph;
        }

        /// <summary>
        /// The states that <paramref name="node"/>'s plan binds are about to be freed (or are): the plan stays to move to another
        /// step's (<see cref="TakeMovedGraph"/>), under a signature that no step has, since a state that only loses its device copy
        /// comes back with its own. False where the executor's plans do not move.
        /// </summary>
        private bool TryUnbindGraph(LinkedListNode<(ulong, ulong)> node)
        {
            CachedGraph graph = _graphCache[node.Value];
            if (!MovesGraphs || graph.Plan is not IRelocatableGraphPlan) return false;
            if (graph.States == null) return true;
            graph.States = null;
            graph.RequestEnded = true;
            Rekey(node, (ulong.MaxValue, _unboundGraphs++));
            return true;
        }

        private ulong _unboundGraphs;

        /// <summary>The plans that ended requests left go, and with each the compute memory it keeps between its runs (158 MB for a
        /// window of 8 rows of Qwen4-35B-A3B on ggml_metal): they only save a later request its builds, and are given back before
        /// any conversation's state is. How many.</summary>
        private int DropEndedGraphs()
        {
            int dropped = 0;
            for (LinkedListNode<(ulong, ulong)> node = _graphLru.First; node != null;)
            {
                LinkedListNode<(ulong, ulong)> next = node.Next;
                if (_graphCache[node.Value].RequestEnded)
                {
                    EvictGraph(node);
                    dropped++;
                }
                node = next;
            }
            return dropped;
        }

        public override void TrimIdleMemory()
        {
            DropEndedGraphs();
            base.TrimIdleMemory();
        }

        private void Rekey(LinkedListNode<(ulong, ulong)> node, (ulong, ulong) signature)
        {
            _graphCache.Remove(node.Value, out CachedGraph graph);
            node.Value = signature;
            _graphCache.Add(signature, graph);
        }

        /// <summary>The slot of these caches and states ends a request: the plans over it are the first to move to another's. They
        /// stay cached under their own signature, which the slot's next request may meet.</summary>
        private void NoteRequestEnded(Tensor[][] k, RecurrentState[][] recurrent)
        {
            if (_graphCache.Count == 0 || !MovesGraphs) return;
            var storages = new HashSet<object>(ReferenceEqualityComparer.Instance);
            foreach (Tensor t in EnumerateWrittenTensors(new Slot { K = k, Recurrent = recurrent })) storages.Add(t.Storage);
            foreach (CachedGraph graph in _graphCache.Values)
                graph.RequestEnded |= graph.States != null && System.Array.Exists(graph.States, storages.Contains);
        }
    }
}
