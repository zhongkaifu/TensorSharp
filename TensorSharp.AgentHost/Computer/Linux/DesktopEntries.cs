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
using System.Text;
using System.Text.RegularExpressions;

namespace TensorSharp.AgentHost.Computer.Linux
{
    /// <summary>A program of the desktop's menu, from its <c>.desktop</c> file.</summary>
    /// <param name="Id">The file's name without <c>.desktop</c>.</param>
    /// <param name="Name">Its name in English.</param>
    /// <param name="Names">Its names in other languages.</param>
    /// <param name="Exec">Its command, already split into arguments, with the entry's field codes (<c>%F</c>).</param>
    /// <param name="WindowClass">The class its windows have, when the file gives it.</param>
    /// <param name="FileManager">Whether it shows folders, and opens a file as a double click on it does.</param>
    internal sealed record DesktopEntry(string Id, string Name, IReadOnlyList<string> Names, IReadOnlyList<string> Exec, string? WindowClass,
        bool Terminal, bool FileManager = false)
    {
        /// <summary>Where in <see cref="Exec"/> the program stands: after <c>env</c> and the variables it sets.</summary>
        public int ProgramIndex
        {
            get
            {
                int at = 0;
                if (Exec.Count > 1 && Path.GetFileName(Exec[0]) == "env")
                    for (at = 1; at < Exec.Count - 1 && Exec[at].Contains('='); at++) { }
                return at;
            }
        }

        public string Program => Path.GetFileName(Exec[ProgramIndex]);

        /// <summary>How many arguments the command has of its own: among the entries of one program, the one that just starts it has the fewest.</summary>
        public int Arguments => Exec.Count(argument => !argument.StartsWith('%'));

        /// <summary>The arguments that open the program, with <paramref name="file"/> where the entry takes one.</summary>
        public List<string> Command(string? file)
        {
            var command = new List<string>();
            bool given = file == null;
            foreach (string argument in Exec)
            {
                if (argument is "%f" or "%F" or "%u" or "%U")
                {
                    if (!given)
                        command.Add(file!);
                    given = true;
                }
                else if (argument is not ("%i" or "%c" or "%k" or "%d" or "%D" or "%n" or "%N" or "%v" or "%m"))
                    command.Add(argument.Replace("%%", "%"));
            }
            if (!given)
                command.Add(file!);
            return command;
        }
    }

    /// <summary>The programs of the desktop's menu (freedesktop.org's Desktop Entry files).</summary>
    internal sealed partial class DesktopEntries
    {
        private string? _state;
        private IReadOnlyList<DesktopEntry> _entries = [];

        private static IEnumerable<string> Directories()
        {
            string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string own = Environment.GetEnvironmentVariable("XDG_DATA_HOME") is { Length: > 0 } data ? data : Path.Combine(home, ".local/share");
            string shared = Environment.GetEnvironmentVariable("XDG_DATA_DIRS") is { Length: > 0 } dirs ? dirs : "/usr/local/share:/usr/share";
            return shared.Split(':', StringSplitOptions.RemoveEmptyEntries).Prepend(own).Select(directory => Path.Combine(directory, "applications"));
        }

        /// <summary>The entries of the menu, read again when a program was installed or removed.</summary>
        public IReadOnlyList<DesktopEntry> All()
        {
            string[] directories = Directories().Where(Directory.Exists).ToArray();
            string state = string.Join('|', directories.Select(directory => directory + Directory.GetLastWriteTimeUtc(directory).Ticks));
            if (state == _state)
                return _entries;
            // The first directory that has an entry decides it: a user's own file replaces the system's, or hides it.
            var found = new Dictionary<string, DesktopEntry?>(StringComparer.Ordinal);
            foreach (string directory in directories)
                foreach (string file in Files(directory))
                {
                    string id = Path.GetRelativePath(directory, file).Replace('/', '-')[..^".desktop".Length];
                    if (!found.ContainsKey(id))
                        found[id] = Read(id, file);
                }
            _state = state;
            return _entries = found.Values.OfType<DesktopEntry>().ToArray();
        }

        private static IEnumerable<string> Files(string directory)
        {
            try
            {
                return Directory.EnumerateFiles(directory, "*.desktop", SearchOption.AllDirectories).ToArray();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return [];
            }
        }

        private static DesktopEntry? Read(string id, string file)
        {
            try
            {
                return Parse(id, File.ReadLines(file), Environment.GetEnvironmentVariable("XDG_CURRENT_DESKTOP") ?? "");
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return null;
            }
        }

        /// <summary>The program an entry describes; null when it is none for the menu of <paramref name="desktop"/>.</summary>
        internal static DesktopEntry? Parse(string id, IEnumerable<string> lines, string desktop)
        {
            var values = new Dictionary<string, string>(StringComparer.Ordinal);
            bool inside = false;
            foreach (string line in lines)
            {
                if (line.StartsWith('['))
                {
                    if (inside)
                        break;  // the entry's own group is the first one; the others are its extra actions
                    inside = line.Trim() == "[Desktop Entry]";
                }
                else if (inside && !line.StartsWith('#') && line.IndexOf('=') is > 0 and var at)
                    values.TryAdd(line[..at].Trim(), Unescaped(line[(at + 1)..].Trim()));
            }
            string? Value(string key) => values.TryGetValue(key, out string? value) && value.Length > 0 ? value : null;
            bool Lists(string key) => desktop.Split(':').Intersect((Value(key) ?? "").Split(';')).Any(name => name.Length > 0);
            if (Value("Type") != "Application" || Value("Name") is not { } name || Value("NoDisplay") == "true" || Value("Hidden") == "true"
                || (Value("OnlyShowIn") != null && !Lists("OnlyShowIn")) || Lists("NotShowIn")
                || (Value("TryExec") is { } needed && Resolve(needed) == null))
                return null;
            List<string> exec = Split(Value("Exec") ?? "");
            if (exec.Count == 0)
                return null;
            return new DesktopEntry(id, name, values.Where(pair => pair.Key.StartsWith("Name[", StringComparison.Ordinal)).Select(pair => pair.Value).Distinct().ToArray(),
                exec, Value("StartupWMClass"), Value("Terminal") == "true",
                (Value("Categories") ?? "").Split(';').Contains("FileManager") || Path.GetFileName(exec[0]) is "exo-open" or "xdg-open" or "gio");
        }

        // What every value may contain; Exec's own quoting comes on top of it.
        private static string Unescaped(string value) => !value.Contains('\\') ? value : Escape().Replace(value, escape => escape.Value[1] switch
        {
            's' => " ", 'n' => "\n", 't' => "\t", 'r' => "\r", _ => "\\",
        });

        [GeneratedRegex(@"\\[sntr\\]")]
        private static partial Regex Escape();

        // Exec's quoting: arguments between double quotes, in which a backslash keeps the character after it.
        private static List<string> Split(string exec)
        {
            var arguments = new List<string>();
            var argument = new StringBuilder();
            bool quoted = false, any = false;
            for (int i = 0; i < exec.Length; i++)
            {
                char c = exec[i];
                if (c == '"')
                    (quoted, any) = (!quoted, true);
                else if (c == '\\' && i + 1 < exec.Length)
                    argument.Append(exec[++i]);
                else if (c == ' ' && !quoted)
                {
                    if (any || argument.Length > 0)
                        arguments.Add(argument.ToString());
                    argument.Clear();
                    any = false;
                }
                else
                    argument.Append(c);
            }
            if (any || argument.Length > 0)
                arguments.Add(argument.ToString());
            return arguments;
        }

        /// <summary>The file a command starts, with every link followed; null when there is none.</summary>
        public static string? Resolve(string program)
        {
            IEnumerable<string> candidates = program.Contains('/')
                ? [program]
                : (Environment.GetEnvironmentVariable("PATH") ?? "").Split(':', StringSplitOptions.RemoveEmptyEntries).Select(directory => Path.Combine(directory, program));
            string? file = candidates.FirstOrDefault(File.Exists);
            try
            {
                return file == null ? null : File.ResolveLinkTarget(file, returnFinalTarget: true)?.FullName ?? file;
            }
            catch (IOException)
            {
                return file;
            }
        }
    }
}
