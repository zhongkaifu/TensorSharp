// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Runtime.Scheduling
{
    /// <summary>
    /// Tells a request the device has no memory for from a failure of the server's own: one a model declined before running it
    /// (<see cref="RequestRefusedException"/>: an image whose phases do not fit), one whose slot or step finds no memory even
    /// alone, with everything no running request uses given back (<see cref="SequenceRoomExhaustedException"/>,
    /// <see cref="DeviceMemoryExhaustedException"/>). Its message says what was needed and what was free, which the caller can act
    /// on (a shorter prompt, a smaller reply budget), so the hosts answer with it: HTTP 507 on the server, one error line and
    /// <see cref="HostExitCodes.RequestRefused"/> on the CLI. The next request runs as before.
    /// </summary>
    public static class DeviceMemoryRefusal
    {
        /// <summary>Whether <paramref name="ex"/>, or an exception it carries, is such a refusal, and its message.</summary>
        public static bool TryDescribe(Exception? ex, out string reason)
        {
            for (; ex != null; ex = ex.InnerException)
                if (ex is RequestRefusedException or SequenceRoomExhaustedException or DeviceMemoryExhaustedException)
                {
                    reason = ex.Message;
                    return true;
                }
            reason = "";
            return false;
        }
    }
}
