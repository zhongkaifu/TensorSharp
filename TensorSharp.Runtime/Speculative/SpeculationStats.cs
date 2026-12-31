// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
namespace TensorSharp.Runtime.Speculative
{
    /// <summary>Cumulative speculative-decoding counters for one execution
    /// (one request on the engine path; one Generate call on the standalone
    /// path). The engine logs these when a request finishes, and puts them on the
    /// request's <c>inference.speculation</c> span.</summary>
    public sealed class SpeculationStats
    {
        /// <summary>The algorithm that drafted: its <see cref="ISpeculator.Name"/>
        /// (<see cref="SpeculatorRegistry.DraftHead"/>, <see cref="SpeculatorRegistry.Block"/>,
        /// <see cref="SpeculatorRegistry.NGram"/> or a registered one). Kept by <see cref="Reset"/>.</summary>
        public string? Speculator { get; internal set; }

        /// <summary>The most tokens one verify window drafts
        /// (<see cref="SpeculativeExecution.MaxDraftTokens"/>). Kept by <see cref="Reset"/>.</summary>
        public int DraftWindow { get; internal set; }

        public long TokensDrafted { get; internal set; }
        public long TokensAccepted { get; internal set; }
        public long VerifySteps { get; internal set; }
        public long PlainSteps { get; internal set; }
        public long RollbackSteps { get; internal set; }

        /// <summary>Decode steps forced to plain because the cost governor measured
        /// speculation as a net loss on this model/drafter pair.</summary>
        public long ParkedSteps { get; internal set; }

        /// <summary>Measured ms per emitted token, plain vs speculative. Both
        /// 0 until the governor has enough samples.</summary>
        public double PlainMsPerToken { get; internal set; }
        public double SpecMsPerToken { get; internal set; }

        /// <summary>The cost governor's verdicts during THIS request (the governor
        /// itself is shared by every request an executor runs): rounds and held
        /// wins that ended in a win / a loss, and steps spent parked.</summary>
        public int GovernorWins { get; internal set; }
        public int GovernorLosses { get; internal set; }
        public int GovernorParkedSteps { get; internal set; }

        /// <summary>The request's drafts and verify windows were sized from the trunk's cost table
        /// (<see cref="SpeculationYieldPolicy"/>) rather than by the speculator's own window and gate.</summary>
        public bool SizedFromCostTable { get; internal set; }

        /// <summary>Verify steps whose proposal was a prompt lookup's (<see cref="ContextLookup"/>) rather than the drafter's,
        /// and the tokens accepted from them.</summary>
        public int LookupSteps { get; internal set; }
        public int LookupAccepted { get; internal set; }

        /// <summary>Verify steps whose proposals branched (<see cref="DraftTree"/>): every proposal of the tree counts as drafted, the
        /// ones the reply took as accepted.</summary>
        public int TreeSteps { get; internal set; }

        public double AcceptanceRate => TokensDrafted > 0 ? (double)TokensAccepted / TokensDrafted : 0;

        // Wall-clock phase breakdown (Stopwatch ticks) so a slow speculative
        // request can be attributed. Each phase is counted once:
        //   draft     the drafter proposing (a step whose draft proposed nothing included);
        //   verify    the trunk forward over a window and its readback, and nothing else
        //             (a step that verifies several sequences: this one's share of it);
        //   commit    a verify step's row draws, acceptance and the trunk's commit of the
        //             kept rows (a recurrent trunk's replay of them; shared steps: a share);
        //   snapshot  the recurrent-state snapshot before a solo verify;
        //   rollback  the re-forward of the kept rows where the trunk could not keep the
        //             verify's own;
        //   catch-up  handing a verify step's kept tokens to the drafter;
        //   plain     steps that verified no draft: their forward and catch-up (a shared
        //             step's whole share: its forward, its draws and its catch-up).
        // The shared step's verify had included its draft (counted in draft as well), and no
        // step counted its commit: the issue #376 log read 98.7 ms a verify step.
        internal long DraftTicks;
        internal long VerifyTicks;
        internal long CommitTicks;
        internal long SnapshotTicks;
        internal long RollbackTicks;
        internal long CatchUpTicks;
        internal long PlainTicks;

        public double DraftMs => TicksToMs(DraftTicks);
        public double VerifyMs => TicksToMs(VerifyTicks);
        public double CommitMs => TicksToMs(CommitTicks);
        public double SnapshotMs => TicksToMs(SnapshotTicks);
        public double RollbackMs => TicksToMs(RollbackTicks);
        public double CatchUpMs => TicksToMs(CatchUpTicks);
        public double PlainMs => TicksToMs(PlainTicks);

        /// <summary>A phase's total, in ms, per verify step (0 before the first): what one verify step spent in it.</summary>
        public double PerVerifyStep(double totalMs) => VerifySteps > 0 ? totalMs / VerifySteps : 0;

        private static double TicksToMs(long ticks)
            => ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

        public void Reset()
        {
            TokensDrafted = TokensAccepted = VerifySteps = PlainSteps = RollbackSteps = ParkedSteps = 0;
            PlainMsPerToken = SpecMsPerToken = 0;
            DraftTicks = VerifyTicks = CommitTicks = SnapshotTicks = RollbackTicks = CatchUpTicks = PlainTicks = 0;
        }
    }

    /// <summary>Result of one <see cref="SpeculativeExecution.DecodeStep"/>.</summary>
    public readonly struct SpeculativeStepOutcome
    {
        /// <summary>Drafted tokens accepted by verification (each already
        /// reported through the <c>onDraftAccepted</c> callback, in order).</summary>
        public int AcceptedCount { get; init; }

        /// <summary>The token DRAWN from the first mismatching verify row (or
        /// the bonus row after full acceptance). It is the sequence's next
        /// output token and must be emitted as-is on the caller's next step -
        /// re-drawing from <see cref="NextLogits"/> later would bias the stream
        /// toward the drafts (the classic speculative-sampling pitfall).
        /// -1 when the step degraded to a plain decode (the caller samples
        /// NextLogits), or its row-selection callback stopped the accept loop.</summary>
        public int NextToken { get; init; }

        /// <summary>Caller-owned copy of the logits at the sequence's new last
        /// position (verify row m, or the plain step's logits). Null only after an
        /// explicitly requested greedy verify: consume NextToken as drawn, or stop
        /// when the caller's row-selection callback returned -1.</summary>
        public float[]? NextLogits { get; init; }

        /// <summary>False when the step ran as a plain single-token decode.</summary>
        public bool UsedSpeculation { get; init; }

        /// <summary>The verify forward's tokens on a speculative step, in the shape the trunk verified them: the token the
        /// step started from, then every draft (accepted or not). Null on a plain step. Tests recompute the target's rows over
        /// it.</summary>
        public int[]? VerifiedWindow { get; init; }

        /// <summary>The verify forward's rows on a speculative step, where the trunk returned them: [window rows x vocab]
        /// logits, row r the target's products for the token after window token r. The executor's buffer, valid until its
        /// next step. Null where the trunk drew each row on the device (<see cref="VerifiedDraws"/>) or on a plain step. Tests
        /// read the row that drew a token.</summary>
        public float[]? VerifiedLogits { get; init; }

        /// <summary>The verify forward's per-row argmax, where the trunk drew each row on the device; null otherwise.</summary>
        public int[]? VerifiedDraws { get; init; }
    }
}
