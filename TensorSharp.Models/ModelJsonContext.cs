// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace TensorSharp.Models;

internal sealed record DistributedTensorIdentity(string Name, uint Type, ulong[] Shape, ulong Offset);

[JsonSerializable(typeof(MuseSparkPhaseReport))]
[JsonSerializable(typeof(DistributedTensorIdentity))]
[JsonSerializable(typeof(List<int>))]
[JsonSerializable(typeof(IReadOnlyList<int>))]
// The remaining entries describe every scalar and array GgufFile.ReadValue/ReadArray emits.
[JsonSerializable(typeof(byte))]
[JsonSerializable(typeof(byte[]))]
[JsonSerializable(typeof(sbyte))]
[JsonSerializable(typeof(sbyte[]))]
[JsonSerializable(typeof(ushort))]
[JsonSerializable(typeof(ushort[]))]
[JsonSerializable(typeof(short))]
[JsonSerializable(typeof(short[]))]
[JsonSerializable(typeof(uint))]
[JsonSerializable(typeof(uint[]))]
[JsonSerializable(typeof(int))]
[JsonSerializable(typeof(int[]))]
[JsonSerializable(typeof(float))]
[JsonSerializable(typeof(float[]))]
[JsonSerializable(typeof(bool))]
[JsonSerializable(typeof(bool[]))]
[JsonSerializable(typeof(string))]
[JsonSerializable(typeof(string[]))]
[JsonSerializable(typeof(ulong))]
[JsonSerializable(typeof(ulong[]))]
[JsonSerializable(typeof(long))]
[JsonSerializable(typeof(long[]))]
[JsonSerializable(typeof(double))]
[JsonSerializable(typeof(double[]))]
internal partial class ModelJsonContext : JsonSerializerContext { }
