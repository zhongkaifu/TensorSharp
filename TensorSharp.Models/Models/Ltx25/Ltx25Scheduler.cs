// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;

namespace TensorSharp.Models.Ltx25;

/// <summary>LTX flow-matching schedules. The DiT consumes sigma
/// directly; H3's inverted/dual-shift carrier rules do not apply.</summary>
public static class Ltx25Scheduler
{
    public static float[] DistilledSigmas() => [1f, .99375f, .9875f, .98125f, .975f, .909375f, .725f, .421875f, 0f];
    public static float[] RefinementSigmas() => [.909375f, .725f, .421875f, 0f];
}
