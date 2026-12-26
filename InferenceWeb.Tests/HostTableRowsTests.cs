// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Linq;
using TensorSharp.GGML;
using TensorSharp.Models;

namespace InferenceWeb.Tests;

/// <summary>Rows of a table that stays in its file (TSGgml_HostTableRows: DeepSeek V4.1's Engram tables): each distinct row read
/// once by many readers, in file order, against the rows dequantized one by one.</summary>
public sealed class HostTableRowsTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), "ts-host-table-" + Guid.NewGuid().ToString("N"));

    public void Dispose() => File.Delete(_path);

    /// <summary>A decode step's few rows (one read a task) and a prompt step's thousands (16 a task), unsorted and with repeats,
    /// from a file mapping: the bits of <see cref="NativeDequant"/> on each row.</summary>
    [GgmlTheory(BackendType.GgmlCpu)]
    [InlineData(20, 24)]     // IQ4_NL (the 1214 GSQ-RCO's tables)
    [InlineData(11, 24)]     // Q3_K
    [InlineData(20, 6000)]
    [InlineData(8, 6000)]    // Q8_0
    [InlineData(0, 3000)]    // F32
    public unsafe void EveryRowIsTheTablesOwn(int type, int count)
    {
        const int dim = 256, rows = 5000;
        long rowBytes = NativeDequant.RowSize(type, dim);
        var random = new Random(1214);
        var bytes = new byte[rowBytes * rows];
        if (type == 0)
            System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(bytes.AsSpan()).ForEachIndexed((i, _) => (i % 977) * 0.25f - 100f);
        else random.NextBytes(bytes);
        const int lead = 12_345;   // the table starts inside a page
        using (FileStream f = File.Create(_path)) { f.Write(new byte[lead]); f.Write(bytes); }
        int[] ids = Enumerable.Range(0, count).Select(i => i % 5 == 4 ? 77 : random.Next(rows)).ToArray();
        ids[^1] = rows - 1;
        var got = new float[(long)count * dim];
        using var file = MemoryMappedFile.CreateFromFile(_path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using MemoryMappedViewAccessor view = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* at = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref at);
        try
        {
            GgmlBasicOps.HostTableRows((IntPtr)(at + view.PointerOffset + lead), rowBytes, type, dim, ids, got);
            // Two reads in the background at once, as a decode step begins its Engram layers' rows.
            using var first = new HostTableRead((IntPtr)(at + view.PointerOffset + lead), rowBytes, type, dim, ids);
            using var second = new HostTableRead((IntPtr)(at + view.PointerOffset + lead), rowBytes, type, dim, ids);
            // One behind another, as a prompt's next chunk is read, and the first one gone before it is done.
            var ahead = new HostTableRead((IntPtr)(at + view.PointerOffset + lead), rowBytes, type, dim, ids);
            using var next = new HostTableRead((IntPtr)(at + view.PointerOffset + lead), rowBytes, type, dim, ids, after: ahead);
            ahead.Dispose();
            var behind = new float[got.Length];
            foreach (HostTableRead read in new[] { second, first, next })
            {
                Array.Clear(behind);
                read.CopyTo(behind);
                Assert.True(System.Runtime.InteropServices.MemoryMarshal.AsBytes(got.AsSpan()).SequenceEqual(
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes(behind.AsSpan())), "a background read's rows are not the direct read's");
            }
        }
        finally { view.SafeMemoryMappedViewHandle.ReleasePointer(); }
        var want = new float[dim];
        fixed (byte* table = bytes)
        fixed (float* row = want)
            for (int i = 0; i < count; i++)
            {
                NativeDequant.DequantizeToFloat32Native(type, (IntPtr)(table + ids[i] * rowBytes), (IntPtr)row, dim);
                Assert.True(System.Runtime.InteropServices.MemoryMarshal.AsBytes(want.AsSpan()).SequenceEqual(
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes(got.AsSpan(i * dim, dim))), $"type {type}: entry {i} (row {ids[i]}) is not the table's");
            }
    }

    /// <summary>The rows come from the file, not from page faults on its mapping: found by the mapping's address on Linux, and on
    /// macOS the one registered for explicit reads. The registered path here is another file than the mapped one, so the rows
    /// tell which was read; unregistered, macOS reads the mapping. There the rows last read of a registered file are kept, until
    /// it is unregistered: another file at the same address answers with its own.</summary>
    [GgmlFact(BackendType.GgmlCpu)]
    public unsafe void ARegisteredTableIsReadFromItsFile()
    {
        const int dim = 256, rows = 3000, type = 0;   // F32
        const long rowBytes = dim * sizeof(float);
        string registered = _path + "-registered", another = _path + "-another";
        float[] mappedRows = Enumerable.Range(0, rows * dim).Select(i => (float)i).ToArray(), fileRows = mappedRows.Select(v => -v - 1).ToArray(),
            otherRows = mappedRows.Select(v => v + 0.5f).ToArray();
        File.WriteAllBytes(_path, System.Runtime.InteropServices.MemoryMarshal.AsBytes(mappedRows.AsSpan()).ToArray());
        File.WriteAllBytes(registered, System.Runtime.InteropServices.MemoryMarshal.AsBytes(fileRows.AsSpan()).ToArray());
        File.WriteAllBytes(another, System.Runtime.InteropServices.MemoryMarshal.AsBytes(otherRows.AsSpan()).ToArray());
        int[] ids = Enumerable.Range(0, 2500).Select(i => i * 7 % rows).ToArray();
        using var file = MemoryMappedFile.CreateFromFile(_path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using MemoryMappedViewAccessor view = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        byte* at = null;
        view.SafeMemoryMappedViewHandle.AcquirePointer(ref at);
        var mapping = (IntPtr)(at + view.PointerOffset);
        try
        {
            void Expect(float[] source, string when)
            {
                var got = new float[(long)ids.Length * dim];
                GgmlBasicOps.HostTableRows(mapping, rowBytes, type, dim, ids, got);
                for (int i = 0; i < ids.Length; i++)
                    Assert.True(got.AsSpan(i * dim, dim).SequenceEqual(source.AsSpan(ids[i] * dim, dim)), $"{when}: entry {i} (row {ids[i]})");
            }
            Expect(mappedRows, "unregistered");
            if (OperatingSystem.IsWindows()) return;   // no explicit reads there
            bool explicitly = OperatingSystem.IsMacOS();
            foreach ((string path, float[] source) in new[] { (registered, fileRows), (another, otherRows) })
            {
                Assert.True(GgmlBasicOps.HostExpertIoRegister(mapping, new FileInfo(path).Length, path, experts: path == another), GgmlBasicOps.LastNativeError());
                try
                {
                    (long kept, long read) = GgmlBasicOps.HostTableRowCounters();
                    Expect(explicitly ? source : mappedRows, "registered");
                    Assert.Equal((kept, read + (explicitly ? 2500 : 0)), GgmlBasicOps.HostTableRowCounters());
                    Expect(explicitly ? source : mappedRows, "registered, read before");
                    Assert.Equal((kept + (explicitly ? 2500 : 0), read + (explicitly ? 2500 : 0)), GgmlBasicOps.HostTableRowCounters());
                }
                finally { GgmlBasicOps.HostExpertIoUnregister(mapping); }
                Expect(mappedRows, "unregistered again");
            }
        }
        finally
        {
            view.SafeMemoryMappedViewHandle.ReleasePointer();
            File.Delete(registered);
            File.Delete(another);
        }
    }

    [GgmlFact(BackendType.GgmlCpu)]
    public void AWrongLayoutIsRefused()
        => Assert.Throws<InvalidOperationException>(() => GgmlBasicOps.HostTableRows((IntPtr)1, 100, 20, 256, new[] { 0 }, new float[256]));
}

internal static class SpanFill
{
    public static void ForEachIndexed(this Span<float> span, Func<int, float, float> value)
    {
        for (int i = 0; i < span.Length; i++) span[i] = value(i, span[i]);
    }
}
