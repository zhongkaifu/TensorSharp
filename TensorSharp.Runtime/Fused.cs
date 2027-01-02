// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// x * y + z for loops over many values: in one rounding where the processor has an instruction for it, else in two.
    /// <para>
    /// Use this, not the runtime's MultiplyAddEstimate, which says the same. What an "Estimate" gives may differ between processors, so the
    /// compiler that runs ahead of time does not compile it, and TensorAgent's app on a Mac, an iPhone or an iPad has no other compiler: there
    /// each call went through an interpreter. The sum over Sophon's 248,320 scores took 62 ms a token instead of 0.2, in every chat with a
    /// top-p and no top-k, and in calls for each word of the user's that is written down (M5 Pro). <c>AheadOfTimeCodeTests</c> looks for them.
    /// </para>
    /// </summary>
    internal static class Fused
    {
        private static bool IsHardware
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => AdvSimd.Arm64.IsSupported || Fma.IsSupported;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector<double> MultiplyAdd(Vector<double> x, Vector<double> y, Vector<double> z)
            => IsHardware ? Vector.FusedMultiplyAdd(x, y, z) : x * y + z;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector128<float> MultiplyAdd(Vector128<float> x, Vector128<float> y, Vector128<float> z)
            => IsHardware ? Vector128.FusedMultiplyAdd(x, y, z) : x * y + z;
    }
}
