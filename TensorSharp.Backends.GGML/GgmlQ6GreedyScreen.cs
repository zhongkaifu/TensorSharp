// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System;
using System.Runtime.InteropServices;

namespace TensorSharp.GGML;

public partial class GgmlBasicOps
{
    public static long Q6GreedyScreenBytes()
    {
        try { return GgmlNative.TSGgml_Q6GreedyScreenBytes(); }
        catch (EntryPointNotFoundException) { return 0; }
    }

    public static bool PackQ6GreedyScreen(IntPtr source, long sourceBytes, IntPtr packed, long packedBytes)
        => GgmlNative.TSGgml_Q6GreedyScreenPack(source, sourceBytes, packed, packedBytes) != 0;
}

internal static partial class GgmlNative
{
    [LibraryImport(DllName)]
    internal static partial long TSGgml_Q6GreedyScreenBytes();

    [LibraryImport(DllName)]
    internal static partial int TSGgml_Q6GreedyScreenPack(IntPtr source, long sourceBytes, IntPtr packed, long packedBytes);
}
