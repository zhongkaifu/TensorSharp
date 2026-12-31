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
using System.IO;
using System.Linq;
using TensorSharp.AgentHost.Skills;

namespace TensorSharp.AgentHost
{
    /// <summary>
    /// Folders for files that no command of a chat may read. They are in the user's home, which the sandbox denies to
    /// commands: the system's temporary folder is deliberately open to them on macOS.
    /// </summary>
    public static class PrivateStorage
    {
        private const UnixFileMode OwnerOnly = UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute;

        // How long a host may take between making a folder and signing it.
        private static readonly TimeSpan Unsigned = TimeSpan.FromMinutes(1);

        /// <summary>The folder <paramref name="name"/>, which all hosts of this user share; made when it is not there.</summary>
        /// <exception cref="IOException">There is no home folder, or a link stands on the way.</exception>
        internal static string Shared(string name)
        {
            (string home, string folder) = Locate(name);
            EnsureNoLinks(home, folder);
            Create(folder);
            EnsureNoLinks(home, folder);
            // CreateDirectory's mode applies only to new directories. An existing
            // storage root must also be private before any files are created.
            if (!OperatingSystem.IsWindows())
                File.SetUnixFileMode(folder, OwnerOnly);
            return folder;
        }

        /// <summary>A new folder of this host's own in the folder <paramref name="name"/>. Its name begins with <paramref name="prefix"/>.</summary>
        /// <exception cref="IOException">There is no home folder, or a link stands on the way.</exception>
        public static string CreateOwn(string name, string prefix)
        {
            string own = Path.Combine(Shared(name), prefix + Guid.NewGuid().ToString("N"));
            Create(own);
            WorkspaceOwner.Stamp(own);
            return own;
        }

        /// <summary>Delete what hosts that no longer run have left in the folder <paramref name="name"/>.</summary>
        public static void Sweep(string name)
        {
            try
            {
                (_, string folder) = Locate(name);
                if (!Directory.Exists(folder))
                    return;
                foreach (string own in Directory.GetDirectories(folder)
                    .Where(own => DateTime.UtcNow - Directory.GetLastWriteTimeUtc(own) > Unsigned && !WorkspaceOwner.IsHeldByALiveProcess(own)))
                    Directory.Delete(own, recursive: true);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // The next host tries again.
            }
        }

        private static (string Home, string Folder) Locate(string name)
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (string.IsNullOrWhiteSpace(home) || !Path.IsPathRooted(home))
                throw new IOException("Files that are private to the host need a home folder of its user.");
            home = Path.GetFullPath(home);
            string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string withinHome = string.IsNullOrWhiteSpace(local) ? ".." : Path.GetRelativePath(home, local);
            if (Path.IsPathRooted(withinHome) || withinHome == ".."
                || withinHome.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal))
                local = Path.Combine(home, ".tensorsharp");
            return (home, Path.Combine(local, "TensorSharp", name));
        }

        private static void Create(string folder)
        {
            if (OperatingSystem.IsWindows())
                Directory.CreateDirectory(folder);
            else
                Directory.CreateDirectory(folder, OwnerOnly);
        }

        private static void EnsureNoLinks(string home, string folder)
        {
            string current = home;
            foreach (string segment in Path.GetRelativePath(home, folder).Split(Path.DirectorySeparatorChar))
            {
                current = Path.Combine(current, segment);
                var directory = new DirectoryInfo(current);
                if (directory.LinkTarget != null
                    || (directory.Exists && (directory.Attributes & FileAttributes.ReparsePoint) != 0))
                    throw new IOException("The host's private files cannot be behind a symbolic link.");
            }
        }
    }
}
