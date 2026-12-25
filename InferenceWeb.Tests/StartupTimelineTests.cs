// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.Runtime.CompilerServices;
using TensorSharp.Runtime;

namespace InferenceWeb.Tests;

/// <summary>
/// The start-up timeline is one per process and other tests' loads record into it, so every test here names its phases
/// uniquely and reads only those back. None turns the recording off; one starts it afresh to have a first phase of its own
/// (the assembly's tests run one after another).
/// </summary>
public sealed class StartupTimelineTests
{
    private static string Unique(string name) => $"{name} {Guid.NewGuid():N}";

    private static StartupTimeline.Entry Find(string name)
        => StartupTimeline.Snapshot().Single(e => e.Name == name);

    [Fact]
    public void APhaseRecordsItsThreadItsTimeAndItsNote()
    {
        string name = Unique("phase");
        double before = StartupTimeline.NowMs;
        using (StartupTimeline.Scope scope = StartupTimeline.Begin(name))
        {
            Assert.False(Find(name).Ended);
            Thread.Sleep(15);
            scope.Note("3 tensors");
        }
        StartupTimeline.Entry entry = Find(name);

        Assert.True(entry.Ended);
        Assert.Equal(Environment.CurrentManagedThreadId, entry.ThreadId);
        Assert.True(entry.StartMs >= before);
        Assert.InRange(entry.DurationMs, 10, 60_000);
        Assert.Equal("3 tensors", entry.Note);
    }

    [Fact]
    public void APhaseInsideAnotherIsOneLevelDeeper()
    {
        string outer = Unique("outer"), inner = Unique("inner"), after = Unique("after");
        int depth;
        using (StartupTimeline.Begin(outer))
        {
            depth = Find(outer).Depth;
            using (StartupTimeline.Begin(inner)) { }
        }
        using (StartupTimeline.Begin(after)) { }

        Assert.Equal(depth + 1, Find(inner).Depth);
        Assert.Equal(depth, Find(after).Depth);
    }

    [Fact]
    public void LapsCoverStraightLineCodeWithoutGaps()
    {
        string first = Unique("lap one"), second = Unique("lap two");
        var done = new ManualResetEventSlim();
        // On a thread of its own: laps are per thread, and this one must not move the test runner's.
        var thread = new Thread(() =>
        {
            StartupTimeline.LapStart();
            Thread.Sleep(10);
            StartupTimeline.Lap(first);
            Thread.Sleep(10);
            StartupTimeline.Lap(second, "note");
            done.Set();
        });
        thread.Start();
        Assert.True(done.Wait(TimeSpan.FromSeconds(30)));
        thread.Join();

        StartupTimeline.Entry one = Find(first), two = Find(second);
        Assert.True(one.DurationMs >= 5);
        Assert.True(two.DurationMs >= 5);
        Assert.Equal(one.StartMs + one.DurationMs, two.StartMs, 3);
        Assert.Equal("note", two.Note);
    }

    /// <summary>A process that loads models again and again, as this test host does, records past the cap: the newest phases
    /// stay. (Once it was full, nothing more was recorded, and the tests above failed behind some 170 classes in one process.)</summary>
    [Fact]
    public void AFullTimelineKeepsTheNewestPhases()
    {
        string oldest = Unique("oldest"), newest = Unique("newest");
        StartupTimeline.Mark(oldest);
        for (int i = 0; i < StartupTimeline.MaxEntries; i++) StartupTimeline.Mark("filler");
        using (StartupTimeline.Begin(newest)) { }

        Assert.True(Find(newest).Ended);
        Assert.DoesNotContain(StartupTimeline.Snapshot(), e => e.Name == oldest);
        Assert.InRange(StartupTimeline.Snapshot().Count, 1, StartupTimeline.MaxEntries);
    }

    [Fact]
    public void RepeatedWorkIsSummedUnderOneName()
    {
        string name = Unique("sum");
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        StartupTimeline.Add(name, start, bytes: 100);
        StartupTimeline.Add(name, start, bytes: 28);

        var sum = StartupTimeline.Sums().Single(s => s.Name == name);
        Assert.Equal(2, sum.Count);
        Assert.Equal(128, sum.Bytes);
        Assert.True(sum.Ms >= 0);
    }

    /// <summary>The runtime gives an ended thread's number to a later one. A thread with a name of its own is another thread than
    /// the first phase's all the same.</summary>
    [Fact]
    public void AThreadThatTookTheFirstPhasesNumberIsStillNamed()
    {
        StartupTimeline.Reset();
        int first = RecordOn("first loader", Unique("first")), id;
        string later;
        int tries = 0;
        do
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            later = Unique("later");
            id = RecordOn("later loader", later);
        } while (id != first && ++tries < 50);

        Assert.Contains($"{later} [later loader]", StartupTimeline.Format());
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int RecordOn(string threadName, string phase)
    {
        int id = 0;
        var thread = new Thread(() =>
        {
            id = Environment.CurrentManagedThreadId;
            using (StartupTimeline.Begin(phase)) { }
        }) { Name = threadName };
        thread.Start();
        thread.Join();
        return id;
    }

    [Fact]
    public void TheFormattedTimelineListsAPhaseBeforeTheOnesItEnclosesAndNamesOtherThreads()
    {
        string outer = Unique("outer"), inner = Unique("inner"), lap = Unique("lap"), beside = Unique("beside");
        using (StartupTimeline.Begin(outer))
        {
            StartupTimeline.LapStart();
            Thread.Sleep(1);
            using (StartupTimeline.Begin(inner)) { Thread.Sleep(2); }
            // Recorded after the phase that began inside it, listed before it.
            StartupTimeline.Lap(lap);
            var thread = new Thread(() => { using (StartupTimeline.Begin(beside)) { } }) { Name = "companion loader" };
            thread.Start();
            thread.Join();
        }

        string[] lines = StartupTimeline.Format().Split('\n');
        int At(string name) => Array.FindIndex(lines, l => l.Contains(name, StringComparison.Ordinal));
        Assert.True(At(outer) >= 0 && At(inner) > At(outer), "the enclosing phase comes first");
        Assert.True(At(lap) > At(outer) && At(lap) < At(inner), "a lap is listed where it began");
        Assert.Contains("[companion loader]", lines[At(beside)]);
        // One level deeper than the phase around it: two more spaces before its name.
        int Indent(string name) => lines[At(name)].IndexOf(name, StringComparison.Ordinal);
        Assert.Equal(Indent(outer) + 2, Indent(inner));
    }
}
