// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// The reads of a load's companions (a projector file's vision, audio and speech towers) left running while the host does
    /// what is next. A tower's weights are read and converted into host memory by several cores, 0.3-0.5 s for Gemma 4 E4B's
    /// two; the trunk's kernel warm-up that follows keeps the device and one core busy for a second. In a scope opened with
    /// <see cref="Begin"/> a tower is made with its weights' memory allocated and its reads queued here: they run one tower
    /// after another beside the warm-up, and whoever touches a weight's bytes first waits for them
    /// (<see cref="NetworkWeight.Dense"/>). Outside a scope a tower reads its weights as it is made.
    /// </summary>
    /// <remarks>
    /// The host waits for all of them (<see cref="Wait"/>) before it answers, so a projector that cannot be read fails the start
    /// as it did, and no request ever runs without its tower.
    /// </remarks>
    public sealed class CompanionReads : IDisposable
    {
        [ThreadStatic] private static CompanionReads t_current;

        private readonly CompanionReads _outer;
        private readonly object _sync = new();
        private Task _last = Task.CompletedTask;

        private CompanionReads()
        {
            _outer = t_current;
            t_current = this;
        }

        /// <summary>From here to the result's <see cref="Dispose"/>, the towers this thread makes read their weights in the
        /// background.</summary>
        public static CompanionReads Begin() => new();

        /// <summary>Close the scope; what it queued goes on.</summary>
        public void Dispose()
        {
            if (ReferenceEquals(t_current, this)) t_current = _outer;
        }

        /// <summary>Wait for every read queued in the scope; the first that failed throws here.</summary>
        public void Wait()
        {
            Task last;
            lock (_sync) last = _last;
            last.GetAwaiter().GetResult();
        }

        /// <summary>
        /// Run <paramref name="read"/> (given how many workers it may use, 0: its own choice): here and now without a scope,
        /// returning null; in the background in one, after the reads queued before it, returning the task that whoever needs the
        /// bytes waits for. <paramref name="file"/> stays open until it has run. A read must touch nothing the caller goes on
        /// using: the file's mapping and positional reads, and memory nothing else reads before the task is done.
        /// </summary>
        internal static Task Run(GgufFile file, Action<int> read)
        {
            if (t_current is not { } scope)
            {
                read(0);
                return null;
            }
            IDisposable hold = file.Hold();
            // Two cores stay with what runs meanwhile: the warm-up's thread and the runtime's own.
            int workers = Math.Clamp(Environment.ProcessorCount - 2, 1, 8);
            lock (scope._sync)
                return scope._last = Queue(scope._last, hold, () => read(workers));
        }

        private static Task Queue(Task before, IDisposable hold, Action read)
            => before.ContinueWith(done =>
            {
                using (hold)
                {
                    // A read after one that failed does not run: the start is over, and its waiters hear the first failure.
                    done.GetAwaiter().GetResult();
                    using (StartupTimeline.Begin("companion weights read (beside the warm-up)"))
                        read();
                }
            }, CancellationToken.None, TaskContinuationOptions.LongRunning, TaskScheduler.Default);
    }
}
