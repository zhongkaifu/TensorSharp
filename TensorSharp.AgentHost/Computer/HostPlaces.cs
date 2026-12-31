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
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.NetworkInformation;

namespace TensorSharp.AgentHost.Computer
{
    /// <summary>
    /// What of this machine belongs to the host itself: the addresses its page answers at, and the folders with its
    /// settings. The <c>computer</c> server uses neither, because a model that changed them would decide what it may do.
    /// </summary>
    public sealed class HostPlaces
    {
        private readonly List<Uri> _pages = [];
        private readonly List<(string Folder, string[] Except)> _folders = [];

        /// <summary>The places of this process, to which a host adds its own.</summary>
        public static HostPlaces Own { get; } = Create();

        /// <summary>An address the host answers at, such as <c>http://127.0.0.1:5000</c>.</summary>
        public void AddPage(string address)
        {
            if (Uri.TryCreate(address, UriKind.Absolute, out Uri? page))
                lock (_pages)
                    _pages.Add(page);
        }

        /// <summary>A folder with settings of the host, or one such file.</summary>
        /// <param name="except">Folders in it that are the user's.</param>
        public void AddFolder(string folder, params string[] except)
        {
            lock (_folders)
                _folders.Add((RealPath(folder), except.Select(RealPath).ToArray()));
        }

        /// <summary>Whether a document's address is one of the host's, by whichever name of this machine.</summary>
        public bool IsPage(string? address)
        {
            // The source of a page, and what it made itself, are at the page's address too.
            foreach (string prefix in new[] { "view-source:", "blob:", "filesystem:" })
                if (address?.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) == true)
                    address = address[prefix.Length..];
            if (!Uri.TryCreate(address, UriKind.Absolute, out Uri? page) || page.Scheme is not ("http" or "https"))
                return false;
            Uri[] own;
            lock (_pages)
                own = _pages.Where(one => one.Port == page.Port).ToArray();
            return own.Length > 0 && (own.Any(one => one.Host.Equals(page.Host, StringComparison.OrdinalIgnoreCase)) || IsThisMachine(page.Host));
        }

        /// <summary>
        /// Whether a window's title names one of those addresses. A browser gives it that title for a page that has none, and
        /// for the tools it looks into a page with.
        /// </summary>
        internal bool IsNamedIn(string title) => title.Replace("view-source:", "", StringComparison.OrdinalIgnoreCase)
            .Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Any(word => word.Contains(':') && (IsPage(word) || IsPage("http://" + word)));

        /// <summary>Whether a file or folder is one of the host's own, however its path is written.</summary>
        public bool Holds(string path)
        {
            // macOS also opens files by their number, which does not tell whose they are.
            if (HostOS.IsMacDesktop && path.StartsWith("/.vol/", StringComparison.OrdinalIgnoreCase))
                return true;
            string real = RealPath(path);
            lock (_folders)
                return _folders.Any(own => IsIn(real, own.Folder) && !own.Except.Any(folder => IsIn(real, folder)));
        }

        /// <summary>The path without a link in it.</summary>
        internal static string RealPath(string path)
        {
            // Not GetFullPath: above a link is, for the system, what is above the folder it leads to.
            string full = Path.Combine(Environment.CurrentDirectory, path), real = Path.GetPathRoot(full)!;
            var parts = new Stack<string>();
            Push(full);
            for (int links = 0; parts.TryPop(out string? part);)
            {
                if (part == "..")
                {
                    real = Path.GetDirectoryName(real) ?? real;
                    continue;
                }
                string next = Path.Combine(real, part);
                if (links < 64 && LinkTarget(next) is { } target)
                {
                    links++;
                    if (Path.IsPathRooted(target))
                        real = Path.GetPathRoot(target)!;
                    Push(target);
                }
                else
                    real = next;
            }
            // Another name macOS has for the volume with the users' files.
            const string Data = "/System/Volumes/Data/";
            return HostOS.IsMacDesktop && real.StartsWith(Data, StringComparison.OrdinalIgnoreCase) ? real[(Data.Length - 1)..] : real;

            void Push(string whole)
            {
                foreach (string part in whole[Path.GetPathRoot(whole)!.Length..].Split('/', Path.DirectorySeparatorChar).Reverse())
                    if (part is not ("" or "."))
                        parts.Push(part);
            }
        }

        private static HostPlaces Create()
        {
            var own = new HostPlaces();
            own.AddFolder(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".tensorsharp"));
            return own;
        }

        private static string? LinkTarget(string path)
        {
            try
            {
                return new FileInfo(path).LinkTarget;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        }

        // Case never tells two folders apart here: most file systems of macOS ignore it.
        private static bool IsIn(string path, string folder) =>
            path.StartsWith(folder, StringComparison.OrdinalIgnoreCase) && (path.Length == folder.Length || path[folder.Length] == Path.DirectorySeparatorChar);

        private static bool IsThisMachine(string host)
        {
            host = host.Trim('[', ']').TrimEnd('.');
            if (host.Equals("localhost", StringComparison.OrdinalIgnoreCase) || host.EndsWith(".localhost", StringComparison.OrdinalIgnoreCase))
                return true;
            if (!IPAddress.TryParse(host, out IPAddress? address))
            {
                string name = Environment.MachineName;
                return host.Equals(name, StringComparison.OrdinalIgnoreCase) || host.Equals(name + ".local", StringComparison.OrdinalIgnoreCase);
            }
            if (address.IsIPv4MappedToIPv6)
                address = address.MapToIPv4();
            return IPAddress.IsLoopback(address) || address.Equals(IPAddress.Any) || address.Equals(IPAddress.IPv6Any)
                || NetworkInterface.GetAllNetworkInterfaces().Any(card => card.GetIPProperties().UnicastAddresses.Any(one => one.Address.Equals(address)));
        }
    }
}
