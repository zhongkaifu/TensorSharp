// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using TensorSharp.Cuda;

namespace InferenceWeb.Tests;

/// <summary>
/// The page-locked upload ring's slot reuse (<see cref="CudaUploadStaging.PendingThrough"/>): a new slot waits for every pending
/// slot it overlaps. No device is needed: the rule is the ring's bookkeeping alone.
/// </summary>
public sealed class CudaUploadStagingTests
{
    private const long Ring = CudaUploadStaging.RingBytes;

    private static (long, long, IntPtr)[] Slots(params (long Start, long Bytes)[] slots)
        => slots.Select(s => (s.Start, s.Bytes, IntPtr.Zero)).ToArray();

    /// <summary>
    /// A slot that wraps to the ring's start while the tail of the lap before still waits: the oldest pending slot (that tail)
    /// lies outside it, but the current lap's slots at the start do not. Checking the oldest alone returned 0 here, and the
    /// new slot overwrote bytes whose copy had not run.
    /// </summary>
    [Fact]
    public void AWrappedSlotWaitsForTheCurrentLapPastTheOldTail()
    {
        long m = Ring / 64;   // the ring in 64 units
        var pending = Slots((56 * m, m), (57 * m, 6 * m), (0, 8 * m), (8 * m, 8 * m), (16 * m, 4 * m), (20 * m, 16 * m), (36 * m, 16 * m));
        // Head at 52: a 16-unit slot does not fit before the end and wraps to [0, 16).
        Assert.Equal(4, CudaUploadStaging.PendingThrough(pending, 0, 16 * m));
    }

    [Fact]
    public void ASlotOverNoPendingBytesWaitsForNothing()
    {
        long m = Ring / 64;
        var pending = Slots((48 * m, 16 * m), (0, 16 * m));
        Assert.Equal(0, CudaUploadStaging.PendingThrough(pending, 16 * m, 32 * m));
        Assert.Equal(0, CudaUploadStaging.PendingThrough(Array.Empty<(long, long, IntPtr)>(), 0, m));
    }

    /// <summary>Random upload sizes through the ring as Reserve takes them: after releasing what PendingThrough names, no
    /// pending slot overlaps the new one.</summary>
    [Fact]
    public void NoReservedSlotOverlapsAPendingOne()
    {
        long[] sizes = { Ring / 4, Ring / 4, Ring / 4 - 4096, Ring / 12, Ring / 17, 65536, Ring / 64, Ring / 8 };
        for (int seed = 0; seed < 200; seed++)
        {
            var random = new Random(seed);
            var pending = new Queue<(long, long, IntPtr)>();
            long head = 0;
            for (int step = 0; step < 2000; step++)
            {
                long n = sizes[random.Next(sizes.Length)];
                if (head + n > Ring) head = 0;
                long start = head, end = start + n;
                int through = CudaUploadStaging.PendingThrough(pending, start, end);
                for (int i = 0; i < through; i++) pending.Dequeue();
                foreach ((long s, long b, _) in pending)
                    Assert.False(s < end && s + b > start, $"seed {seed} step {step}: [{start}, {end}) overlaps pending [{s}, {s + b})");
                head = end;
                pending.Enqueue((start, n, IntPtr.Zero));
            }
        }
    }
}
