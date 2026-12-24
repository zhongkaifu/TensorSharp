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
using System.Runtime;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// The methods a start compiles, compiled ahead of it on the later starts: the runtime's multicore JIT
    /// (<see cref="ProfileOptimization"/>). The first start of a build with given arguments records every method it compiles
    /// until the host has warmed up and answered its first requests (<see cref="Complete"/>); every later start replays that
    /// record on a background thread from its first line, so the loading thread finds its methods compiled when it reaches
    /// them.
    /// </summary>
    /// <remarks>
    /// <para>
    /// TensorSharp's methods are compiled fully optimized at their first call (the hosts turn the quick JIT off: a request's
    /// first steps must not run unoptimized code), which makes a start's first use of each method expensive, and a start
    /// uses a few thousand: the header parsers, the loaders, the trace of the first step, the graph executor (1.3 s of a
    /// 5.7 s Gemma 4 E4B start on an A40 host, 2.0 s of a Qwen4 start). A load spends most of its time reading and
    /// uploading weights on one thread while the other cores idle; the replay compiles there.
    /// </para>
    /// <para>
    /// A record is made once and then only read. The runtime records whenever it replays, and the hosts compile the whole
    /// of the runtime in the background while a model loads (<c>ModelLoadJit</c>, so that the first requests find their
    /// code compiled): recorded together, those methods would fill the record in their own order and push the start's
    /// own back in the replay. So the recording start holds that background compilation back until the record is closed
    /// (<see cref="AfterRecording"/>; its first request compiles what it needs itself, once a build), and a replaying
    /// start replays a private copy of the record, which takes whatever it records and is deleted.
    /// </para>
    /// <para>
    /// The records live beside the binary (<c>jit-profiles/</c>), as the host's other caches do, or in
    /// <c>TENSORSHARP_JIT_PROFILE_DIR</c>: one file a host, argument set (the listening address left out) and build (the
    /// TensorSharp assemblies beside the host: a rebuilt or updated host records afresh), the 16 newest kept.
    /// <c>TS_STARTUP_JIT_PROFILE=0</c> turns it off. A directory that cannot be written turns it off too: the start is
    /// then as it was. Nothing but the time at which methods are compiled changes.
    /// </para>
    /// </remarks>
    public static class StartupJitProfile
    {
        private const int KeptProfiles = 16;
        private const string Extension = ".jitprofile";

        /// <summary>What a record's name is followed by in the name of the list of device kernels the same start used
        /// (<c>TensorSharp.Models.StartupKernels</c>); it goes with the record.</summary>
        public const string KernelsSuffix = ".kernels";

        private static readonly object s_gate = new();
        private static int s_started;
        private static int s_completed;
        private static bool s_recordingEnded;
        private static Action? s_afterRecording;
        private static string? s_replayCopy;

        /// <summary>Whether this start makes the record (the first start of this build with these arguments).</summary>
        public static bool Recording { get; private set; }

        /// <summary>Whether a record of an earlier start was found and is being replayed.</summary>
        public static bool Replaying { get; private set; }

        /// <summary>The record's file, or null when the profile is off.</summary>
        public static string? ProfilePath { get; private set; }

        /// <summary>Why the profile is off, or null when it is on.</summary>
        public static string? DisabledReason { get; private set; }

        /// <summary>Whether <c>TS_STARTUP_JIT_PROFILE=0</c> turned the profile off.</summary>
        private static bool Disabled => Environment.GetEnvironmentVariable("TS_STARTUP_JIT_PROFILE") == "0";

        /// <summary>
        /// Start replaying the record, or recording it where there is none yet. Call it first in the host's entry point:
        /// what runs before it is compiled without it. <paramref name="host"/> names the host ("server", "cli");
        /// <paramref name="args"/> are its arguments (a record a distinct set: another model or backend compiles other
        /// methods). Once a process; never throws.
        /// </summary>
        public static void Start(string host, IReadOnlyList<string> args)
        {
            if (Interlocked.Exchange(ref s_started, 1) != 0)
                return;
            if (Disabled)
            {
                DisabledReason = "TS_STARTUP_JIT_PROFILE=0";
                return;
            }
            try
            {
                string directory = Environment.GetEnvironmentVariable("TENSORSHARP_JIT_PROFILE_DIR") is { Length: > 0 } configured
                    ? Path.GetFullPath(configured)
                    : Path.Combine(AppContext.BaseDirectory, "jit-profiles");
                Directory.CreateDirectory(directory);
                string name = ProfileName(host, args, BuildStamp(AppContext.BaseDirectory));
                string path = Path.Combine(directory, name);
                Prune(directory, path);
                ProfileOptimization.SetProfileRoot(directory);
                if (new FileInfo(path) is { Exists: true, Length: > 0 })
                {
                    // Replayed from a copy of this process's: the runtime rewrites the file it replays with what this
                    // start compiles, the background compilation of the whole runtime included.
                    string copy = name + ".replay-" + Environment.ProcessId.ToString(System.Globalization.CultureInfo.InvariantCulture);
                    File.Copy(path, Path.Combine(directory, copy), overwrite: true);
                    s_replayCopy = Path.Combine(directory, copy);
                    ProfileOptimization.StartProfile(copy);
                    Replaying = true;
                }
                else
                {
                    ProfileOptimization.StartProfile(name);
                    Recording = true;
                }
                ProfilePath = path;
                // A host that ends before it calls Complete still leaves its record (and removes its copy).
                AppDomain.CurrentDomain.ProcessExit += static (_, _) => Stop();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException
                                         or System.Security.SecurityException)
            {
                // A read-only install, a path that is not one: the start is as it was without the profile.
                DisabledReason = ex.Message;
                Recording = Replaying = false;
                ProfilePath = null;
            }
        }

        /// <summary>
        /// The start is over (the host is warm and has had time to answer its first requests): close the record where this
        /// start made it, and run what waited for that (<see cref="AfterRecording"/>). Idempotent; never throws.
        /// </summary>
        public static void Complete()
        {
            Stop();
            Action? waiting;
            lock (s_gate)
            {
                s_recordingEnded = true;
                waiting = s_afterRecording;
                s_afterRecording = null;
            }
            waiting?.Invoke();
        }

        /// <summary>
        /// Run <paramref name="work"/> once the record is closed (<see cref="Complete"/>), at once when this start does not
        /// make one: work that compiles methods the start does not use (the hosts' background compilation of everything
        /// else), which would fill the record with them in its own order and push the start's methods back in the replay.
        /// </summary>
        public static void AfterRecording(Action work)
        {
            ArgumentNullException.ThrowIfNull(work);
            lock (s_gate)
            {
                if (Recording && !s_recordingEnded)
                {
                    s_afterRecording += work;
                    return;
                }
            }
            work();
        }

        private static void Stop()
        {
            if ((!Recording && !Replaying) || Interlocked.Exchange(ref s_completed, 1) != 0)
                return;
            try
            {
                // A null profile ends the recording and writes it: the record, or a replaying start's copy, which goes.
                ProfileOptimization.StartProfile(null!);
                if (s_replayCopy != null)
                    File.Delete(s_replayCopy);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException)
            {
                DisabledReason = ex.Message;
            }
        }

        /// <summary>
        /// What tells one build of the host from another: the names, sizes and write times of the TensorSharp assemblies in
        /// <paramref name="directory"/>, hashed. A record made by another build would be replayed without the methods of
        /// the assemblies that changed (the runtime checks each) and never be made again.
        /// </summary>
        internal static string BuildStamp(string directory)
        {
            var stamp = new StringBuilder();
            try
            {
                foreach (FileInfo file in new DirectoryInfo(directory).GetFiles("TensorSharp*.dll").OrderBy(f => f.Name, StringComparer.Ordinal))
                    stamp.Append(file.Name).Append('|').Append(file.Length).Append('|').Append(file.LastWriteTimeUtc.Ticks).Append('\n');
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // No listing: one record whatever the build (the runtime still skips what does not match).
            }
            return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(stamp.ToString())), 0, 4).ToLowerInvariant();
        }

        /// <summary>The record's file name for <paramref name="host"/> started with <paramref name="args"/> on build
        /// <paramref name="buildStamp"/>: the arguments without the listening address (<c>--port</c>, <c>--host</c>,
        /// <c>--urls</c> and their values), hashed.</summary>
        internal static string ProfileName(string host, IReadOnlyList<string> args, string buildStamp = "")
        {
            var kept = new StringBuilder();
            for (int i = 0; i < args.Count; i++)
            {
                string arg = args[i] ?? "";
                if (arg is "--port" or "--host" or "--urls")
                {
                    i++;
                    continue;
                }
                if (arg.StartsWith("--port=", StringComparison.Ordinal) || arg.StartsWith("--host=", StringComparison.Ordinal)
                    || arg.StartsWith("--urls=", StringComparison.Ordinal))
                    continue;
                kept.Append(arg).Append('\n');
            }
            byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(kept.ToString()));
            string safeHost = new string((host ?? "host").Where(c => char.IsAsciiLetterOrDigit(c) || c == '-').ToArray());
            string safeStamp = new string((buildStamp ?? "").Where(char.IsAsciiLetterOrDigit).ToArray());
            return $"{(safeHost.Length == 0 ? "host" : safeHost)}-{Convert.ToHexString(hash, 0, 6).ToLowerInvariant()}"
                + (safeStamp.Length == 0 ? "" : "-" + safeStamp) + Extension;
        }

        /// <summary>Keep the newest records of the directory (this start's among them) and delete the others (every distinct
        /// argument set and build leaves one), and the copies that replaying starts left when they were killed.</summary>
        private static void Prune(string directory, string current)
        {
            try
            {
                var info = new DirectoryInfo(directory);
                var old = info.GetFiles("*" + Extension)
                    .Where(f => !string.Equals(f.FullName, current, StringComparison.Ordinal))
                    .OrderByDescending(f => f.LastWriteTimeUtc).Skip(KeptProfiles - 1).ToList();
                // (A copy younger than a day may be a running host's.)
                old.AddRange(info.GetFiles("*" + Extension + ".replay-*").Where(f => f.LastWriteTimeUtc < DateTime.UtcNow.AddDays(-1)));
                foreach (FileInfo file in old)
                {
                    file.Delete();
                    File.Delete(file.FullName + KernelsSuffix);
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // Another process's record in use, a file that went meanwhile: the next start prunes.
            }
        }
    }
}
