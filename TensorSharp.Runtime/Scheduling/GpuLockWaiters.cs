// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// Request threads waiting for a model's GPU compute lock (prompt media preparation),
    /// so the engine worker can let them in between steps.
    ///
    /// <para>
    /// The worker takes the lock for every step and takes it again a few microseconds
    /// after releasing it, and <see cref="Monitor"/> does not hand a released lock to the
    /// longest waiter. A request preparing its images therefore waited through several
    /// steps: with four Qwen3.8 agent lanes, a request whose screenshots were all in the
    /// embedding cache sat 2.4 s behind ~1 s prefill steps before it was even planned,
    /// while another got in at once. The worker now yields to registered waiters before
    /// its next step, so a waiting request is admitted at the next step boundary.
    /// </para>
    /// </summary>
    public static class GpuLockWaiters
    {
        private static readonly ConditionalWeakTable<object, Counts> s_waiters = new();

        private sealed class Counts
        {
            // Threads registered as waiting for the lock.
            public int Waiting;
            // Threads inside YieldToWaiters, holding back for those waiters.
            public int Yielding;
            // The engine worker is on its way to a step (StepDue); when it began the last one (0: none yet), and how long that took.
            public int StepDue;
            public long StepBegunAt;
            public long StepTicks;
            // The same of the last one that computed something.
            public long WorkTicks;
        }

        /// <summary>Registers the calling thread as waiting for <paramref name="gpuLock"/>; pair
        /// with <see cref="Exit"/> once it holds the lock (or gave up).</summary>
        public static void Enter(object gpuLock)
        {
            ArgumentNullException.ThrowIfNull(gpuLock);
            Interlocked.Increment(ref s_waiters.GetValue(gpuLock, _ => new Counts()).Waiting);
        }

        public static void Exit(object gpuLock)
        {
            ArgumentNullException.ThrowIfNull(gpuLock);
            if (s_waiters.TryGetValue(gpuLock, out var counts))
                Interlocked.Decrement(ref counts.Waiting);
        }

        /// <summary>Threads currently registered as waiting for <paramref name="gpuLock"/>.</summary>
        public static int Count(object gpuLock)
            => gpuLock != null && s_waiters.TryGetValue(gpuLock, out var counts) ? Volatile.Read(ref counts.Waiting) : 0;

        /// <summary>Threads currently inside <see cref="YieldToWaiters"/> for <paramref name="gpuLock"/>, holding
        /// back so a registered waiter can take it (tests: such a thread never holds the lock).</summary>
        internal static int YieldingCount(object gpuLock)
            => gpuLock != null && s_waiters.TryGetValue(gpuLock, out var counts) ? Volatile.Read(ref counts.Yielding) : 0;

        /// <summary>
        /// Take <paramref name="gpuLock"/> from a thread that is not the engine worker, as a registered waiter, so the worker
        /// lets it in at its next step boundary (<see cref="YieldToWaiters"/>). A bare <c>lock</c> statement there can wait for
        /// as long as the worker keeps stepping: a released <see cref="Monitor"/> goes to whoever asks next, and the worker asks
        /// again microseconds later. Release it with <see cref="Monitor.Exit(object)"/>.
        /// </summary>
        public static void EnterBetweenSteps(object gpuLock)
        {
            Enter(gpuLock);
            try { Monitor.Enter(gpuLock); }
            finally { Exit(gpuLock); }
        }

        /// <summary>
        /// Take <paramref name="gpuLock"/> for one of a run of rounds: a thread that works beside the engine for as long as
        /// a reply is spoken (a speech decoder's). A step the engine worker is on its way to (<see cref="StepDue"/>) goes
        /// first, so steps and rounds take turns. As a waiter that came straight back (<see cref="EnterBetweenSteps"/>) it
        /// would keep the worker, which holds back while anyone waits, from stepping at all. Release it with
        /// <see cref="Monitor.Exit(object)"/>.
        /// </summary>
        public static void EnterInTurn(object gpuLock)
        {
            ArgumentNullException.ThrowIfNull(gpuLock);
            Counts counts = s_waiters.GetValue(gpuLock, _ => new Counts());
            // Bounded: the worker may be holding back for another waiter, which this thread then queues behind.
            long started = Stopwatch.GetTimestamp();
            var spin = new SpinWait();
            while (Volatile.Read(ref counts.StepDue) != 0 && Stopwatch.GetElapsedTime(started) < s_longestTurnWait)
                spin.SpinOnce(sleep1Threshold: 50);
            EnterBetweenSteps(gpuLock);
        }

        private static readonly TimeSpan s_longestTurnWait = TimeSpan.FromMilliseconds(100);

        /// <summary>The engine worker is on its way to a step, for which it takes <paramref name="gpuLock"/> next
        /// (<see cref="StepBegun"/>).</summary>
        public static void StepDue(object gpuLock) => Volatile.Write(ref s_waiters.GetValue(gpuLock, _ => new Counts()).StepDue, 1);

        /// <summary>The engine worker holds <paramref name="gpuLock"/> for the step it said was due.</summary>
        public static void StepBegun(object gpuLock)
        {
            Counts counts = s_waiters.GetValue(gpuLock, _ => new Counts());
            Volatile.Write(ref counts.StepBegunAt, Stopwatch.GetTimestamp());
            Volatile.Write(ref counts.StepDue, 0);
        }

        /// <summary>The step that the engine worker began (<see cref="StepBegun"/>) has run.</summary>
        public static void StepEnded(object gpuLock)
        {
            Counts counts = s_waiters.GetValue(gpuLock, _ => new Counts());
            long ticks = Stopwatch.GetTimestamp() - Volatile.Read(ref counts.StepBegunAt);
            Volatile.Write(ref counts.StepTicks, ticks);
            // (An answer whose end was known already ends in one that computes nothing.)
            if (Stopwatch.GetElapsedTime(0, ticks) >= s_leastStep) Volatile.Write(ref counts.WorkTicks, ticks);
        }

        private static readonly TimeSpan s_leastStep = TimeSpan.FromMilliseconds(1);

        /// <summary>How long the engine worker's last step on <paramref name="gpuLock"/> that computed something took. A thread with rounds of its own that
        /// takes as long for a turn shares the device evenly with it.</summary>
        public static TimeSpan LastStep(object gpuLock)
            => gpuLock != null && s_waiters.TryGetValue(gpuLock, out var counts)
                ? Stopwatch.GetElapsedTime(0, Volatile.Read(ref counts.WorkTicks)) : TimeSpan.Zero;

        /// <summary>Whether the engine worker is at work on <paramref name="gpuLock"/>: a step is due, or the last one ended less
        /// than <paramref name="within"/> ago. A thread with rounds of its own asks before it does work that can wait.</summary>
        public static bool IsStepping(object gpuLock, TimeSpan within)
        {
            if (gpuLock == null || !s_waiters.TryGetValue(gpuLock, out var counts)) return false;
            long begun = Volatile.Read(ref counts.StepBegunAt);
            return Volatile.Read(ref counts.StepDue) != 0
                || begun != 0 && Stopwatch.GetElapsedTime(begun + Volatile.Read(ref counts.StepTicks)) < within;
        }

        /// <summary>
        /// Called by the engine worker before it takes <paramref name="gpuLock"/> for a step:
        /// while another thread is waiting for the lock, give it the chance to take it, for at
        /// most <paramref name="maxWait"/>. Free when nobody waits, and when the calling thread
        /// holds the lock already: a waiter has to take the lock to stop waiting, so the wait
        /// could only spend <paramref name="maxWait"/> with the waiter shut out. Yield before
        /// the outermost acquisition instead.
        /// </summary>
        public static void YieldToWaiters(object gpuLock, TimeSpan maxWait)
        {
            if (maxWait <= TimeSpan.Zero || Count(gpuLock) == 0 || Monitor.IsEntered(gpuLock))
                return;
            Counts counts = s_waiters.GetValue(gpuLock, _ => new Counts());
            Interlocked.Increment(ref counts.Yielding);
            try
            {
                long started = Stopwatch.GetTimestamp();
                while (Volatile.Read(ref counts.Waiting) > 0 && Stopwatch.GetElapsedTime(started) < maxWait)
                    Thread.Sleep(1);
            }
            finally
            {
                Interlocked.Decrement(ref counts.Yielding);
            }
        }
    }
}
