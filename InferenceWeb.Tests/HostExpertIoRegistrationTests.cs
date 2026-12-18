// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text;
using TensorSharp.GGML;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// A model file registered for explicit expert reads (TSGgml_HostExpertIoRegister: a tiered Mac load's window misses and
/// host experts are read from it with many preads in flight) stays registered until its owner unregisters it or releases
/// the whole mapping. Releasing what a backend keeps for some bytes inside it (TSGgml_ReleaseHostRanges over a weight's
/// range, TSGgml_InvalidateHostBuffer on a weight's address) leaves the registration: the file is still mapped and its
/// bytes are what the cached experts hold. It had dropped the whole file: GLM-5.3 Flash releases its absorbed MLA rows'
/// device copies at load, after which every window miss of the two shards holding them was copied from the mapping on one
/// thread, page fault by page fault (~345 MB/s on an M5 Pro 48 GB), and UD-IQ1_S decoded 0.67 tok/s where explicit reads
/// gave 7.96.
/// </summary>
// With the MoE offload tests, whose explicit reads it would otherwise race on the process's I/O counters.
[Collection("MoeCpuOffloadConfig")]
public sealed class HostExpertIoRegistrationTests : IDisposable
{
    private const int RowBytes = 4096;
    private const int Rows = 64;
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"ts-expert-io-{Guid.NewGuid():N}.bin");

    public void Dispose()
    {
        try { File.Delete(_path); } catch (IOException) { }
    }

    [Fact]
    public void ReleasingBytesInsideARegisteredFile_KeepsItsExplicitReads()
    {
        // The explicit reads are POSIX preads (ggml_ops_moe_expert_io.cpp); Windows registers nothing.
        if (OperatingSystem.IsWindows()) return;
        var bytes = new byte[Rows * RowBytes];
        for (int i = 0; i < bytes.Length; i++) bytes[i] = (byte)(i * 7 + i / RowBytes);
        File.WriteAllBytes(_path, bytes);
        using var file = MemoryMappedFile.CreateFromFile(_path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        using var view = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        IntPtr mapping = view.SafeMemoryMappedViewHandle.DangerousGetHandle() + (nint)view.PointerOffset;
        long length = bytes.Length;
        int idle = OpenDescriptorsOf(_path);
        try
        {
            Assert.True(GgmlBasicOps.HostExpertIoRegister(mapping, length, _path), GgmlBasicOps.LastNativeError());
            Assert.Equal(idle + 1, OpenDescriptorsOf(_path));
            AssertReadsExplicitly(mapping, bytes, "registered");

            // A weight's range inside the file: its device copies go, the registration stays.
            GgmlBasicOps.ReleaseHostRanges(new[] { (mapping + 3 * RowBytes + 32, (long)RowBytes) }, Array.Empty<IntPtr>());
            AssertReadsExplicitly(mapping, bytes, "after a range inside the file was released");
            GgmlBasicOps.ReleaseHostRanges(new[] { (mapping + 1, length - 1) }, Array.Empty<IntPtr>());
            AssertReadsExplicitly(mapping, bytes, "after all but the mapping's first byte was released");
            // One weight's address inside the file (as a vision tower or a weight's re-upload releases its copy).
            GgmlBasicOps.InvalidateHostBuffer(mapping + 5 * RowBytes);
            AssertReadsExplicitly(mapping, bytes, "after a weight inside the file was invalidated");
            Assert.Equal(idle + 1, OpenDescriptorsOf(_path));

            // The whole mapping released (its owner letting it go): the registration goes with it, its file closed.
            GgmlBasicOps.ReleaseHostRanges(new[] { (mapping, length) }, Array.Empty<IntPtr>());
            AssertNotRegistered(mapping, "after the whole mapping was released");
            Assert.Equal(idle, OpenDescriptorsOf(_path));

            // The mapping itself invalidated by its address: gone too.
            Assert.True(GgmlBasicOps.HostExpertIoRegister(mapping, length, _path), GgmlBasicOps.LastNativeError());
            AssertReadsExplicitly(mapping, bytes, "registered again");
            GgmlBasicOps.InvalidateHostBuffer(mapping);
            AssertNotRegistered(mapping, "after the mapping's own address was invalidated");
            Assert.Equal(idle, OpenDescriptorsOf(_path));

            // Its owner unregisters it (a model's Dispose): gone, nothing left open.
            Assert.True(GgmlBasicOps.HostExpertIoRegister(mapping, length, _path), GgmlBasicOps.LastNativeError());
            GgmlBasicOps.HostExpertIoUnregister(mapping);
            AssertNotRegistered(mapping, "after it was unregistered");
            Assert.Equal(idle, OpenDescriptorsOf(_path));
        }
        finally
        {
            GgmlBasicOps.HostExpertIoUnregister(mapping);
        }
    }

    /// <summary>Rows 0, 7 and the last read with explicit reads (TSGgml_HostReadRows reads nothing for a mapping that is
    /// not registered) and equal to the file's.</summary>
    private static unsafe void AssertReadsExplicitly(IntPtr mapping, byte[] expected, string when)
    {
        int[] rows = { 0, 7, Rows - 1 };
        var got = new byte[rows.Length * RowBytes];
        fixed (byte* dst = got)
            Assert.True(GgmlBasicOps.HostReadRows(mapping, RowBytes, rows, (IntPtr)dst), $"the file is no longer read explicitly {when}");
        for (int i = 0; i < rows.Length; i++)
            Assert.True(got.AsSpan(i * RowBytes, RowBytes).SequenceEqual(expected.AsSpan(rows[i] * RowBytes, RowBytes)),
                $"row {rows[i]} read {when} is not the file's");
    }

    private static unsafe void AssertNotRegistered(IntPtr mapping, string when)
    {
        var got = new byte[RowBytes];
        fixed (byte* dst = got)
            Assert.False(GgmlBasicOps.HostReadRows(mapping, RowBytes, new[] { 0 }, (IntPtr)dst), $"the file is still registered {when}");
    }

    /// <summary>The descriptors this process holds open on <paramref name="path"/> (macOS: proc_pidfdinfo's vnode path;
    /// Linux: /proc/self/fd's links); -1 elsewhere.</summary>
    internal static int OpenDescriptorsOf(string path)
    {
        string full = Path.GetFullPath(path);
        if (OperatingSystem.IsLinux())
        {
            int n = 0;
            foreach (string fd in Directory.GetFileSystemEntries("/proc/self/fd"))
            {
                try { if (new FileInfo(fd).LinkTarget == full) n++; }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            return n;
        }
        if (!OperatingSystem.IsMacOS()) return -1;
        // /private/var/... is how the kernel names the temporary directory's files.
        string resolved = full.StartsWith("/var/", StringComparison.Ordinal) ? "/private" + full : full;
        int pid = Environment.ProcessId, count = 0;
        var info = new byte[VnodeFdInfoWithPathSize];
        foreach (string entry in Directory.GetFileSystemEntries("/dev/fd"))
        {
            if (!int.TryParse(Path.GetFileName(entry), out int fd)) continue;
            if (proc_pidfdinfo(pid, fd, ProcPidFdVnodePathInfo, info, info.Length) != info.Length) continue;
            int end = Array.IndexOf(info, (byte)0, VnodePathOffset);
            string name = Encoding.UTF8.GetString(info, VnodePathOffset, (end < 0 ? info.Length : end) - VnodePathOffset);
            if (name == full || name == resolved) count++;
        }
        return count;
    }

    // <sys/proc_info.h>: PROC_PIDFDVNODEPATHINFO returns a struct vnode_fdinfowithpath (1,200 bytes): proc_fileinfo (24) and
    // vnode_info (152), then the path (MAXPATHLEN).
    private const int ProcPidFdVnodePathInfo = 2;
    private const int VnodeFdInfoWithPathSize = 1200;
    private const int VnodePathOffset = 176;

    [DllImport("libproc", EntryPoint = "proc_pidfdinfo")]
    private static extern int proc_pidfdinfo(int pid, int fd, int flavor, byte[] buffer, int bufferSize);
}
