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
using System.Threading;

namespace TensorSharp.AgentHost.CodeExec
{
    /// <summary>
    /// The cancellation of the tool call that this thread executes, for whatever the call launches and waits for.
    ///
    /// <para>
    /// A host tool is one synchronous call, and between the loop that is told to stop and the process at the other end stand
    /// a runner, an installer, a script runner and the retries of each. None of them was handed the token, so a stopped turn
    /// ended at once while its command ran on to its own deadline and held the workspace: the next command of the
    /// conversation waited for a result that nobody would see. So the one place through which every host tool goes
    /// (<see cref="Skills.SkillTools.Execute"/>) states the token here, and the one place that waits for a launch reads it.
    /// A job in the background is not waited for, and goes on.
    /// </para>
    /// </summary>
    internal static class ToolCallCancellation
    {
        [ThreadStatic]
        private static CancellationToken t_token;

        /// <summary>Whether the call of this thread has been stopped.</summary>
        public static bool IsRequested => t_token.IsCancellationRequested;

        /// <summary>State the token of a call. A tool that runs another one without a token leaves it under its own.</summary>
        public static Scope Enter(CancellationToken token)
        {
            var scope = new Scope(t_token);
            if (token.CanBeCanceled)
                t_token = token;
            return scope;
        }

        /// <summary>Nothing more is launched for a call that has been stopped.</summary>
        public static void ThrowIfRequested() => t_token.ThrowIfCancellationRequested();

        /// <summary>Wait for a job of this call, which ends with the call when that is stopped.</summary>
        public static ConfinedResult WaitForExit(IShellJob job, TimeSpan timeout)
        {
            CancellationToken token = t_token;
            using (token.UnsafeRegister(static job => ((IShellJob)job!).Kill(), job))
            {
                ConfinedResult result = job.WaitForExit(timeout);
                token.ThrowIfCancellationRequested();
                return result;
            }
        }

        public readonly struct Scope(CancellationToken outer) : IDisposable
        {
            public void Dispose() => t_token = outer;
        }
    }
}
