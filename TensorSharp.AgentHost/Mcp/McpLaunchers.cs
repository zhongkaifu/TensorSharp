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

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>
    /// Finds the programs local MCP servers start with (<c>npx</c>, <c>uvx</c>) or need (<c>ffmpeg</c>), on
    /// PATH and in the folders their installers use.
    ///
    /// <para>
    /// A host is often started with a shorter PATH than the user's terminal has: from Finder, a service
    /// manager or an IDE, or from a shell whose profile never adds the folder an installer chose. uv's own
    /// installer puts <c>uvx</c> in <c>~/.local/bin</c> and asks the user to add that to PATH; a user who
    /// skipped that step has a working <c>uvx</c> that no host started outside that one terminal can see,
    /// so every uv server in the catalog was listed as unavailable. The same holds for Homebrew's
    /// <c>/opt/homebrew/bin</c> under launchd and for nvm's and Volta's Node.js. These folders are searched
    /// after PATH, and a server is started with them at the end of its PATH, so <c>npx</c> finds the
    /// <c>node</c> beside it and a server finds the <c>ffmpeg</c> it runs.
    /// </para>
    /// </summary>
    public static class McpLaunchers
    {
        /// <summary>
        /// The folders searched after PATH, in order, that exist on this machine: where uv, Homebrew, MacPorts,
        /// Volta, asdf, mise, nvm, Scoop, Chocolatey, winget and the Node.js installer put their programs.
        /// </summary>
        public static IReadOnlyList<string> WellKnownDirectories(Func<string, string?>? environment = null)
        {
            environment ??= Environment.GetEnvironmentVariable;
            var candidates = new List<string>();
            if (OperatingSystem.IsWindows())
            {
                string? profile = environment("USERPROFILE");
                string? local = environment("LOCALAPPDATA");
                string? roaming = environment("APPDATA");
                string? programs = environment("ProgramFiles");
                string? programData = environment("ProgramData");
                if (profile != null)
                {
                    candidates.Add(Path.Combine(profile, ".local", "bin"));
                    candidates.Add(Path.Combine(profile, ".cargo", "bin"));
                    candidates.Add(Path.Combine(profile, "scoop", "shims"));
                }
                if (local != null)
                {
                    candidates.Add(Path.Combine(local, "Microsoft", "WinGet", "Links"));
                    candidates.Add(Path.Combine(local, "Volta", "bin"));
                    candidates.Add(Path.Combine(local, "Programs", "nodejs"));
                }
                if (programs != null)
                {
                    candidates.Add(Path.Combine(programs, "nodejs"));
                    candidates.Add(Path.Combine(programs, "Volta"));
                }
                if (roaming != null)
                    candidates.Add(Path.Combine(roaming, "npm"));
                if (programData != null)
                    candidates.Add(Path.Combine(programData, "chocolatey", "bin"));
            }
            else
            {
                string? home = environment("HOME");
                if (!string.IsNullOrEmpty(home))
                {
                    candidates.Add(Path.Combine(home, ".local", "bin"));
                    candidates.Add(Path.Combine(home, ".cargo", "bin"));
                }
                candidates.Add("/opt/homebrew/bin");
                candidates.Add("/usr/local/bin");
                candidates.Add("/opt/local/bin");
                candidates.Add("/home/linuxbrew/.linuxbrew/bin");
                if (!string.IsNullOrEmpty(home))
                {
                    candidates.Add(Path.Combine(home, ".volta", "bin"));
                    candidates.Add(Path.Combine(home, ".asdf", "shims"));
                    candidates.Add(Path.Combine(home, ".local", "share", "mise", "shims"));
                    candidates.Add(Path.Combine(home, ".nodenv", "shims"));
                    if (NewestNvmNode(home) is { } nvm)
                        candidates.Add(nvm);
                }
                candidates.Add("/snap/bin");
            }
            return candidates.Where(Directory.Exists).Distinct(PathComparer).ToList();
        }

        /// <summary>
        /// The full path of <paramref name="program"/>: as given when it is a path to a file, else the first
        /// match on <paramref name="path"/> (default: the environment's PATH) and then in
        /// <see cref="WellKnownDirectories"/>; null when it is nowhere. On Windows a bare name is also tried
        /// with <c>.cmd</c>, <c>.exe</c> and <c>.bat</c>, as <c>npx</c> is a <c>.cmd</c> script there.
        /// </summary>
        public static string? Locate(string program, Func<string, string?>? environment = null, string? path = null)
        {
            if (string.IsNullOrWhiteSpace(program))
                return null;
            environment ??= Environment.GetEnvironmentVariable;
            if (Path.IsPathRooted(program) || program.Contains('/') || program.Contains('\\'))
                return File.Exists(program) ? Path.GetFullPath(program) : null;
            path ??= environment("PATH");
            IEnumerable<string> directories = (path ?? string.Empty)
                .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(directory => directory.Trim('"'))
                .Concat(WellKnownDirectories(environment));
            foreach (string directory in directories)
                foreach (string name in Spellings(program, environment))
                {
                    string candidate;
                    try
                    {
                        candidate = Path.Combine(directory, name);
                    }
                    catch (ArgumentException)
                    {
                        continue;
                    }
                    if (IsExecutableFile(candidate))
                        return candidate;
                }
            return null;
        }

        /// <summary>
        /// <paramref name="path"/> with every <see cref="WellKnownDirectories"/> folder it lacks added at its
        /// end: the PATH a local server is started with, so its own children (<c>node</c>, <c>ffmpeg</c>)
        /// are found as its launcher was. The host's own order comes first.
        /// </summary>
        public static string ExtendPath(string? path, Func<string, string?>? environment = null)
        {
            var entries = (path ?? string.Empty)
                .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .ToList();
            var seen = new HashSet<string>(entries, PathComparer);
            foreach (string directory in WellKnownDirectories(environment))
                if (seen.Add(directory))
                    entries.Add(directory);
            return string.Join(Path.PathSeparator, entries);
        }

        private static StringComparer PathComparer =>
            OperatingSystem.IsWindows() || HostOS.IsMacDesktop ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;

        private static IEnumerable<string> Spellings(string program, Func<string, string?> environment)
        {
            if (!OperatingSystem.IsWindows() || Path.HasExtension(program))
            {
                yield return program;
                yield break;
            }
            foreach (string extension in (environment("PATHEXT") ?? ".COM;.EXE;.BAT;.CMD")
                .Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                yield return program + extension.ToLowerInvariant();
            yield return program;
        }

        private static bool IsExecutableFile(string candidate)
        {
            if (!File.Exists(candidate))
                return false;
            if (OperatingSystem.IsWindows())
                return true;
            try
            {
                return (File.GetUnixFileMode(candidate) & (UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute)) != 0;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return false;
            }
        }

        // nvm keeps every installed Node.js under ~/.nvm/versions/node/v<x.y.z>; its shell function, which
        // picks one, does not run outside a shell, so the newest is the one a server can use.
        private static string? NewestNvmNode(string home)
        {
            string root = Path.Combine(home, ".nvm", "versions", "node");
            if (!Directory.Exists(root))
                return null;
            try
            {
                return Directory.GetDirectories(root)
                    .Select(directory => (Directory: directory, Version: Version.TryParse(Path.GetFileName(directory).TrimStart('v'), out Version? v) ? v : null))
                    .Where(item => item.Version != null)
                    .OrderByDescending(item => item.Version)
                    .Select(item => Path.Combine(item.Directory, "bin"))
                    .FirstOrDefault(Directory.Exists);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        }
    }
}
