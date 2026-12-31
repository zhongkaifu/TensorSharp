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
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using TensorSharp.AgentHost.CodeExec;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>The applications of a Mac: the names a program is known by, which ones there are, and opening one.</summary>
    internal static class MacPrograms
    {
        private const string CF = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";
        private const string Finder = "/System/Library/CoreServices/Finder.app";

        [DllImport("libproc", SetLastError = true)] private static extern int proc_pidpath(int pid, byte[] buffer, uint size);
        [DllImport(CF)] private static extern IntPtr CFURLCreateFromFileSystemRepresentation(IntPtr allocator, byte[] path, nint length, byte isDirectory);
        [DllImport(CF)] private static extern byte CFURLCopyResourcePropertyForKey(IntPtr url, IntPtr key, out IntPtr value, IntPtr error);
        [DllImport(CF)] private static extern IntPtr CFBundleCopyInfoDictionaryForURL(IntPtr url);

        /// <summary>What a bundle's own files say about it.</summary>
        /// <param name="Name">Its name in the user's language, as the Finder shows it.</param>
        /// <param name="Ids">Its identifier, if it has one, then its other names.</param>
        internal sealed record Bundle(string Name, string? Identifier, string[] Ids);

        private static readonly ConcurrentDictionary<string, Bundle> Bundles = new(StringComparer.Ordinal);

        /// <summary>The executable of a process; null when it is gone.</summary>
        public static string? PathOf(int pid)
        {
            var buffer = new byte[4096];
            int length = proc_pidpath(pid, buffer, (uint)buffer.Length);
            return length > 0 ? Encoding.UTF8.GetString(buffer, 0, length) : null;
        }

        /// <summary>The application an executable is in (<c>…/Name.app/Contents/MacOS/Name</c>); null when it is in none.</summary>
        internal static string? BundleOf(string executable)
        {
            for (string? at = Path.GetDirectoryName(executable); at != null; at = Path.GetDirectoryName(at))
                if (at.EndsWith(".app", StringComparison.OrdinalIgnoreCase))
                    return at;
            return null;
        }

        public static unsafe Bundle About(string bundle) => Bundles.GetOrAdd(bundle, static path =>
        {
            byte[] bytes = Encoding.UTF8.GetBytes(path);
            IntPtr url = CFURLCreateFromFileSystemRepresentation(IntPtr.Zero, bytes, bytes.Length, 1);
            string file = Path.GetFileNameWithoutExtension(path);
            if (url == IntPtr.Zero)
                return new Bundle(file, null, [file]);
            try
            {
                IntPtr key = *(IntPtr*)NativeLibrary.GetExport(NativeLibrary.Load(CF), "kCFURLLocalizedNameKey");
                string? shown = CFURLCopyResourcePropertyForKey(url, key, out IntPtr name, IntPtr.Zero) != 0 ? MacNative.Take(name) as string : null;
                if (shown?.EndsWith(".app", StringComparison.OrdinalIgnoreCase) == true)
                    shown = shown[..^4];
                var info = MacNative.Take(CFBundleCopyInfoDictionaryForURL(url)) as Dictionary<string, object?>;
                string? Info(string of) => info?.GetValueOrDefault(of) as string;
                string? identifier = Info("CFBundleIdentifier");
                string[] ids = new[] { identifier, file, Info("CFBundleDisplayName"), Info("CFBundleName"), Info("CFBundleExecutable") }
                    .Where(id => !string.IsNullOrWhiteSpace(id)).Select(id => id!).Distinct().ToArray();
                return new Bundle(string.IsNullOrWhiteSpace(shown) ? file : shown, identifier, ids);
            }
            finally
            {
                MacNative.CFRelease(url);
            }
        });

        /// <summary>The applications in the folders for them, and one level below.</summary>
        public static IReadOnlyList<InstalledApp> Installed()
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            var found = new List<string> { Finder };
            // The browser that comes with the system is in a place of its own.
            foreach (string folder in new[] { "/Applications", "/System/Applications", "/System/Cryptexes/App/System/Applications", Path.Combine(home, "Applications") })
                foreach (string entry in Folders(folder))
                    found.AddRange(IsApplication(entry) ? [entry] : Folders(entry).Where(IsApplication));
            return found.Select(path => (Path: path, About: About(path))).Select(one => new InstalledApp(one.About.Name, one.About.Ids, one.Path)).ToArray();
        }

        private static bool IsApplication(string path) => path.EndsWith(".app", StringComparison.OrdinalIgnoreCase);

        private static string[] Folders(string folder)
        {
            try
            {
                return Directory.GetDirectories(folder);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return [];
            }
        }

        /// <summary>Open an application, or bring it to the front, as a click on it in the Dock does; with a document when there is one.</summary>
        public static void Open(string bundle, string? file, CancellationToken cancellationToken)
        {
            var said = new StringBuilder();
            var request = new SpawnRequest
            {
                FileName = "/usr/bin/open",
                Arguments = file == null ? ["-a", bundle] : ["-a", bundle, file],
                // The application gets it too, so it is not the host's.
                Environment = new[] { "HOME", "USER", "LOGNAME", "LANG", "TMPDIR" }.Where(name => Environment.GetEnvironmentVariable(name) != null)
                    .ToDictionary(name => name, name => Environment.GetEnvironmentVariable(name)!),
                OnStderrLine = line => said.AppendLine(line),
            };
            if (!SpawnedProcess.TryStart(request, out SpawnedProcess? process, out string error))
                throw new ComputerException($"{About(bundle).Name} could not be opened: {error}");
            using (process)
            {
                for (int waited = 0; !process!.WaitForExit(100) && waited < 200; waited++)
                    cancellationToken.ThrowIfCancellationRequested();
                process.WaitForDrain(500);
                if (process.HasExited && process.ExitCode != 0)
                    throw new ComputerException($"{About(bundle).Name} could not be opened: {said.ToString().Trim()}");
            }
        }
    }
}
