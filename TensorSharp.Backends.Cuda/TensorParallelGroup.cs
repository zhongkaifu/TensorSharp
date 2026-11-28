using System;
using System.Collections.Generic;
using System.Linq;

namespace TensorSharp.Cuda
{
    /// <summary>
    /// Coordinates tensor-parallel execution across multiple CUDA GPUs within a
    /// single process. Owns one <see cref="CudaAllocator"/> per GPU and a
    /// <see cref="CudaP2PCommunicator"/> for collective operations.
    ///
    /// Usage: create with the desired TP degree (number of GPUs), then use
    /// <see cref="AllReduce"/> at row-parallel boundaries and
    /// <see cref="GetAllocator"/> to place per-rank tensors.
    /// <para>
    /// A pipeline stage of a hybrid placement is a run of this group's ranks, and it reduces through a subgroup split off
    /// this group (<see cref="ISubgroupCapableGroup"/>). The subgroup holds the stage's allocators (the same objects, so the
    /// same contexts and streams) and a communicator over only those devices. That communicator takes its peer-access table
    /// from this group's communicator, which enabled and self-tested every pair once, and it owns its own events and
    /// scratch buffers. A stage's reduction therefore never reads, writes or waits for another stage's devices, and stages
    /// pipelined on different threads reduce independently. A stage whose pairs all have verified peer reads reduces in
    /// device order, without host waits, even when pairs that span stages do not.
    /// </para>
    /// </summary>
    public sealed class TensorParallelGroup : ITensorParallelGroup, ISubgroupCapableGroup, ICollectiveCounterSource
    {
        private readonly CudaAllocator[] _allocators;
        private readonly CudaP2PCommunicator _communicator;
        private bool _disposed;

        // For a split-off group, the group whose allocators it borrows (null for a group that owns its devices). Also the
        // subgroups split off this one that are still alive, which Dispose releases before the devices are released.
        private readonly TensorParallelGroup _parent;
        private readonly List<TensorParallelGroup> _subgroups = new();

        // Diagnostic/fallback: when set, reduce across the local GPUs by staging
        // through host memory (device→host, sum, host→device) instead of the
        // device-to-device P2P path. This mirrors the multi-node AllReduce, which
        // is known-good, and is enabled with TENSORSHARP_TP_HOST_ALLREDUCE=1 to
        // isolate P2P-specific correctness issues.
        private static readonly bool _forceHostAllReduce =
            string.Equals(Environment.GetEnvironmentVariable("TENSORSHARP_TP_HOST_ALLREDUCE"), "1", StringComparison.Ordinal);

        /// <summary>A group of <paramref name="degree"/> ranks on GPUs 0..degree-1.</summary>
        public TensorParallelGroup(int degree)
            : this(degree < 1
                ? throw new ArgumentOutOfRangeException(nameof(degree), "TP degree must be >= 1.")
                : System.Linq.Enumerable.Range(0, degree).ToArray(), allowSharedDevices: false)
        {
        }

        /// <summary>A group whose rank r runs on GPU <paramref name="deviceOrdinals"/>[r] (the placement's <c>--tp</c> device
        /// list); the ordinals must be distinct.</summary>
        public TensorParallelGroup(IReadOnlyList<int> deviceOrdinals)
            : this(deviceOrdinals, allowSharedDevices: false)
        {
        }

        /// <summary>
        /// The group over <paramref name="deviceOrdinals"/>. With <paramref name="allowSharedDevices"/> several ranks may share
        /// a GPU (each its own allocator and stream on the device's primary context): a test's way to run a mesh of more
        /// ranks than the machine has GPUs, so rank and device ordinal differ. Ranks on one GPU reach each other's memory
        /// directly, as peers; that is never evidence of a cross-GPU link.
        /// </summary>
        internal TensorParallelGroup(IReadOnlyList<int> deviceOrdinals, bool allowSharedDevices)
        {
            ArgumentNullException.ThrowIfNull(deviceOrdinals);
            int degree = deviceOrdinals.Count;
            if (degree < 1)
                throw new ArgumentOutOfRangeException(nameof(deviceOrdinals), "TP degree must be >= 1.");

            int deviceCount = CudaDevice.GetDeviceCount();
            for (int r = 0; r < degree; r++)
            {
                int ordinal = deviceOrdinals[r];
                if (ordinal < 0 || ordinal >= deviceCount)
                    throw new InvalidOperationException(deviceCount < degree && !allowSharedDevices
                        ? $"Requested TP degree {degree} but only {deviceCount} CUDA device(s) available."
                        : $"TP rank {r} asks for CUDA device {ordinal}, but only {deviceCount} CUDA device(s) are available.");
                for (int q = 0; q < r && !allowSharedDevices; q++)
                    if (deviceOrdinals[q] == ordinal)
                        throw new ArgumentException($"TP ranks {q} and {r} both list CUDA device {ordinal}.", nameof(deviceOrdinals));
            }

            Degree = degree;
            _allocators = new CudaAllocator[degree];

            try
            {
                for (int i = 0; i < degree; i++)
                    _allocators[i] = new CudaAllocator(deviceOrdinals[i]);

                if (degree > 1)
                    _communicator = new CudaP2PCommunicator(_allocators, Collectives);
            }
            catch
            {
                for (int i = 0; i < degree; i++)
                    _allocators[i]?.Dispose();
                throw;
            }

            Console.WriteLine($"Tensor parallelism: {degree} GPUs " +
                $"({string.Join(", ", System.Linq.Enumerable.Range(0, degree).Select(i => $"{deviceOrdinals[i]}: {CudaDevice.GetDevice(deviceOrdinals[i]).Name}"))})");
        }

        /// <summary>
        /// The subgroup over <paramref name="parent"/>'s ranks [<paramref name="firstRank"/>, <paramref name="firstRank"/> +
        /// <paramref name="degree"/>). It uses the parent's allocators, not new ones, and a communicator over just those
        /// devices (<see cref="CudaP2PCommunicator.CreateSubset"/>). It prints nothing and does not enable peer access again.
        /// </summary>
        private TensorParallelGroup(TensorParallelGroup parent, int firstRank, int degree)
        {
            _parent = parent;
            FirstRank = firstRank;
            Degree = degree;
            _allocators = parent._allocators.AsSpan(firstRank, degree).ToArray();
            if (degree > 1)
                _communicator = parent._communicator.CreateSubset(firstRank, degree, Collectives);
        }

        /// <summary>The group's peer collective (tests; null with one GPU).</summary>
        internal CudaP2PCommunicator Communicator => _communicator;

        /// <summary>The parent group's rank that is this group's rank 0 (0 for a group that owns its devices).</summary>
        public int FirstRank { get; }

        /// <summary>Whether this group was split off another one and borrows its devices.</summary>
        public bool IsSubgroup => _parent != null;

        /// <inheritdoc/>
        public CollectiveCounters Collectives { get; } = new();

        /// <summary>Number of GPUs in this parallel group.</summary>
        public int Degree { get; }

        /// <summary>True when TP is active (degree > 1).</summary>
        public bool IsActive => Degree > 1;

        /// <summary>Single-node: global degree equals local degree.</summary>
        public int GlobalDegree => Degree;

        /// <summary>Single-node: no rank offset.</summary>
        public int GlobalRankOffset => 0;

        /// <summary>Single-node: one node.</summary>
        public int NodeCount => 1;

        public IAllocator GetAllocator(int rank) => GetCudaAllocator(rank);

        /// <summary>Concretely-typed accessor for CUDA-only call sites.</summary>
        public CudaAllocator GetCudaAllocator(int rank)
        {
            if ((uint)rank >= (uint)Degree)
                throw new ArgumentOutOfRangeException(nameof(rank));
            return _allocators[rank];
        }

        /// <summary>
        /// In-place AllReduce (element-wise sum) across all GPUs.
        /// tensors[i] must be a F32 tensor on GPU i, all the same shape.
        /// After this call every tensor holds the global sum.
        /// </summary>
        public void AllReduce(Tensor[] tensors)
        {
            if (!IsActive) return;
            if (_parent != null)
                CheckSubgroupPlacement(tensors);
            if (_forceHostAllReduce)
                HostAllReduce(tensors);
            else
                _communicator.AllReduce(tensors);
        }

        /// <summary>
        /// A subgroup's reduction must stay on its own devices. Its communicator reads and writes raw device pointers through
        /// peer mappings that also reach the other stages' devices, so a partial placed on another stage's device would be
        /// summed over a peer link instead of refused. The check is therefore made here, before anything is enqueued. It
        /// also refuses a reduction after the subgroup was disposed, when its events and scratch buffers are gone.
        /// </summary>
        private void CheckSubgroupPlacement(Tensor[] tensors)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (tensors == null || tensors.Length != Degree)
                throw new ArgumentException($"Expected {Degree} tensors, got {tensors?.Length ?? 0}.", nameof(tensors));
            for (int r = 0; r < Degree; r++)
            {
                if (tensors[r]?.Storage is not CudaStorage storage)
                    throw new ArgumentException($"Rank {r}'s partial is not a CUDA tensor.", nameof(tensors));
                if (storage.DeviceId != _allocators[r].DeviceId)
                    throw new ArgumentException(
                        $"Rank {r}'s partial is on CUDA device {storage.DeviceId}, not on this subgroup's device " +
                        $"{_allocators[r].DeviceId} (ranks [{FirstRank}, {FirstRank + Degree}) of the group).", nameof(tensors));
            }
        }

        /// <summary>
        /// The group of this group's ranks [<paramref name="firstRank"/>, <paramref name="firstRank"/> +
        /// <paramref name="degree"/>), which reduces over just those GPUs (see the class summary). It always succeeds for a
        /// run inside this group. The peer reduction is given the subset's allocators, and inside the subgroup a pair
        /// without verified peer access stages through the host, as it would in this group.
        /// </summary>
        public bool TryCreateSubgroup(int firstRank, int degree, out ITensorParallelGroup subgroup)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (degree < 1 || firstRank < 0 || firstRank > Degree - degree)
                throw new ArgumentOutOfRangeException(nameof(firstRank),
                    $"Ranks [{firstRank}, {firstRank + degree}) are not a non-empty run of this group's {Degree} ranks.");
            var split = new TensorParallelGroup(this, firstRank, degree);
            lock (_subgroups) _subgroups.Add(split);
            subgroup = split;
            return true;
        }

        /// <summary>
        /// Host-staged AllReduce across the local GPUs: read each rank's tensor
        /// to host, sum, write the result back to every rank and force the device
        /// upload. Correctness fallback for the device-to-device P2P path; slower
        /// but matches the multi-node reduce exactly. Gated by
        /// TENSORSHARP_TP_HOST_ALLREDUCE.
        /// </summary>
        private void HostAllReduce(Tensor[] tensors)
        {
            if (tensors == null || tensors.Length != Degree)
                throw new ArgumentException($"Expected {Degree} tensors, got {tensors?.Length ?? 0}.");

            // Make sure every rank's partial is finished before reading it back.
            for (int r = 0; r < Degree; r++)
                _allocators[r].Synchronize();

            int n = (int)tensors[0].Storage.ElementCount;
            float[] acc = tensors[0].GetElementsAsFloat(n);
            for (int r = 1; r < Degree; r++)
            {
                float[] part = tensors[r].GetElementsAsFloat(n);
                for (int i = 0; i < n; i++)
                    acc[i] += part[i];
            }

            for (int r = 0; r < Degree; r++)
            {
                tensors[r].SetElementsAsFloat(acc);
                tensors[r].EnsureDeviceCurrent();
            }

            for (int r = 0; r < Degree; r++)
                _allocators[r].Synchronize();

            // Every partial is read to the host, the sum is written back to every rank, and each device is waited for twice.
            long payload = (long)n * sizeof(float);
            Collectives.RecordThroughHost(payload, 2L * Degree * payload, 2L * Degree);
        }

        /// <summary>Synchronize all GPU streams.</summary>
        public void Synchronize()
        {
            for (int i = 0; i < Degree; i++)
                _allocators[i].Synchronize();
        }

        /// <summary>Single-node: all GPUs share the process, no barrier needed.</summary>
        public void Barrier() { }

        // Single-node group: there are no worker nodes, so the driver/worker
        // control channel is never used. (NodeCount == 1.)
        public void BroadcastControl(int op, int[] payload) =>
            throw new NotSupportedException("Control broadcast is only meaningful for multi-node distributed groups.");

        public (int op, int[] payload) ReceiveControl() =>
            throw new NotSupportedException("Control receive is only meaningful for multi-node distributed groups.");

        /// <summary>
        /// Release the group. The subgroups split off it that are still alive are released first, because their events and
        /// scratch buffers live in this group's contexts. Then the communicator is released, and then the allocators, but
        /// only for a group that owns them. A subgroup releases only its own communicator and drops out of its parent's
        /// list, so the parent and the other stages stay usable.
        /// </summary>
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;

            TensorParallelGroup[] children;
            lock (_subgroups)
            {
                children = _subgroups.ToArray();
                _subgroups.Clear();
            }
            foreach (TensorParallelGroup child in children)
                child.Dispose();

            _communicator?.Dispose();
            if (_parent != null)
            {
                lock (_parent._subgroups) _parent._subgroups.Remove(this);
                return;
            }
            for (int i = 0; i < Degree; i++)
                _allocators[i]?.Dispose();
        }
    }
}
