// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using TensorSharp.GGML;
using TensorSharp.Runtime;

namespace TensorSharp.Models
{
    /// <summary>
    /// The CUDA kernels a start uses, put on the device ahead of the step that launches them. CUDA loads a kernel when something
    /// first asks for it, so a start's first step loaded one after another on the thread that launched them. The first start of
    /// a build with given arguments leaves the list of those it used once it is warm (<see cref="Record"/>), beside its JIT
    /// record (<see cref="StartupJitProfile"/>, whose directory, switch and pruning it shares); every later start loads them on
    /// the thread that opened its device (<see cref="LoadDevices"/>), while the files are read and the weights go up.
    /// </summary>
    /// <remarks>A kernel is named by where it lies in the native library, so a list holds for one library file: its length and
    /// write time stand in the list's first line. Only the time at which kernels are loaded changes; one the list does not have
    /// is loaded when it is launched, as before.</remarks>
    public static class StartupKernels
    {
        private const string LibraryName = "libGgmlOps.so";

        /// <summary>The list's file, or null where this process keeps no start-up records.</summary>
        private static string RecordPath => StartupJitProfile.ProfilePath is { } path ? path + StartupJitProfile.KernelsSuffix : null;

        /// <summary>The start is warm: leave the list of the kernels it used, unless there is one for this library. Never
        /// throws.</summary>
        public static void Record()
        {
            string path = RecordPath, library = LibraryStamp(AppContext.BaseDirectory);
            if (path == null || library == null || Read(path, library) != null) return;
            Write(path, library, GgmlBasicOps.CudaKernelsUsed());
        }

        /// <summary>Load the kernels an earlier start listed on each of <paramref name="devices"/>, on this thread; returns how
        /// many (0 without a list). Never throws.</summary>
        internal static int LoadAhead(ReadOnlySpan<int> devices)
        {
            if (RecordPath is not { } path || LibraryStamp(AppContext.BaseDirectory) is not { } library
                || Read(path, library) is not { Length: > 0 } kernels)
                return 0;
            int loaded = 0;
            using (StartupTimeline.Begin("kernels of earlier starts loaded (beside the load)"))
                foreach (int device in devices) loaded += GgmlBasicOps.LoadCudaKernels(device, kernels);
            return loaded;
        }

        /// <summary>What tells one native library file from another, or null where the host's directory has none (it was loaded
        /// from elsewhere: no list is kept).</summary>
        internal static string LibraryStamp(string directory)
        {
            try
            {
                var file = new FileInfo(Path.Combine(directory, LibraryName));
                return file.Exists ? string.Create(CultureInfo.InvariantCulture, $"{file.Length} {file.LastWriteTimeUtc.Ticks}") : null;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return null; }
        }

        /// <summary>The kernels listed for <paramref name="library"/>, or null: no list, another library's, or not a list.</summary>
        internal static long[] Read(string path, string library)
        {
            try
            {
                if (!File.Exists(path)) return null;
                string[] lines = File.ReadAllLines(path);
                if (lines.Length < 2 || lines[0] != library) return null;
                var kernels = new long[lines.Length - 1];
                for (int i = 0; i < kernels.Length; i++)
                    if (!long.TryParse(lines[i + 1], NumberStyles.HexNumber, CultureInfo.InvariantCulture, out kernels[i])) return null;
                return kernels;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return null; }
        }

        /// <summary>List <paramref name="kernels"/> for <paramref name="library"/>; nothing where there are none.</summary>
        internal static void Write(string path, string library, IReadOnlyList<long> kernels)
        {
            if (kernels.Count == 0) return;
            var lines = new string[kernels.Count + 1];
            lines[0] = library;
            for (int i = 0; i < kernels.Count; i++) lines[i + 1] = kernels[i].ToString("x", CultureInfo.InvariantCulture);
            // Whole or not at all: another start may read it now.
            string partial = path + "." + Environment.ProcessId.ToString(CultureInfo.InvariantCulture);
            try
            {
                File.WriteAllLines(partial, lines);
                File.Move(partial, path, overwrite: true);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                try { File.Delete(partial); }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
            }
        }
    }
}
