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
using System.Runtime.InteropServices;
using TensorSharp.AgentHost.Mcp;

namespace TensorSharp.AgentHost.Computer.Mac
{
    /// <summary>
    /// What macOS lets this process do with other programs. Its user decides that in the system's settings, for the
    /// program that runs this code, and only <see cref="Ask"/> makes the system ask.
    /// </summary>
    internal static unsafe class MacPermission
    {
        private const string PerProgramPage = "protection-override";

        /// <summary>Whether the system keeps the permission for each program that is used (since macOS 27.3).</summary>
        public static bool IsPerProgram => MacNative.TargetOption != IntPtr.Zero;

        /// <summary>Whether this process may use the program with this bundle identifier; null asks about all programs.</summary>
        public static bool Allows(string? bundleId)
        {
            if (!IsPerProgram)
                return MacNative.AXIsProcessTrusted() != 0;
            IntPtr target = bundleId == null ? MacNative.CFRetain(MacNative.AllTargets) : MacNative.CreateString(bundleId);
            IntPtr options = MacNative.CreateDictionary(MacNative.TargetOption, target);
            bool allowed = MacNative.AXIsProcessTrustedWithOptions(options) != 0;
            MacNative.CFRelease(options);
            MacNative.CFRelease(target);
            return allowed;
        }

        /// <summary>What has to be allowed before anything works; null when nothing is missing.</summary>
        public static McpAccessNotice? Notice => MacNative.AXIsProcessTrusted() != 0 ? null : ControlNotice(ControlPage(), Host.Value);

        /// <summary>As <see cref="Notice"/>, for pictures of the screen.</summary>
        public static McpAccessNotice? PictureNotice => MacNative.CGPreflightScreenCaptureAccess() != 0 ? null
            : PicturesNotice(OperatingSystem.IsMacOSVersionAtLeast(15) || OperatingSystem.IsMacCatalystVersionAtLeast(18) ? "screen-audio-recording" : "screen-recording", Host.Value);

        /// <summary>Why a program cannot be used although others can.</summary>
        public static string Refusal(string program) => $"macOS does not let {Host.Value} use {program}. If a question about that is on the screen, the user has to answer it; "
            + $"otherwise they have to allow {program} for {Host.Value} in {PathOf(ControlPage())}. Tell them, and try again when they have done it.";

        internal static McpAccessNotice ControlNotice(string page, string host) => new(
            $"macOS does not let {host} use other programs yet. The user has to allow it in {PathOf(page)}: add or switch on {host} there"
                + (page == PerProgramPage ? ", for all programs or for the ones to be used" : "") + ". It works as soon as that is done.", page, host);

        internal static McpAccessNotice PicturesNotice(string page, string host) => new(
            $"macOS does not let {host} take pictures of the screen yet. The user has to switch it on in {PathOf(page)}, and may have to start {host} again "
                + "afterwards. All that needs no picture works without it.", page, host);

        // The page for using other programs has had three names.
        private static string ControlPage() => IsPerProgram ? PerProgramPage
            : OperatingSystem.IsMacOSVersionAtLeast(27) || OperatingSystem.IsMacCatalystVersionAtLeast(27) ? "device-control" : "accessibility";

        private static string PathOf(string page) => "System Settings > Privacy & Security > " + page switch
        {
            PerProgramPage => "System & App Protection Override",
            "device-control" => "Device Control and Data Access",
            "accessibility" => "Accessibility",
            "screen-audio-recording" => "Screen & System Audio Recording",
            _ => "Screen Recording",
        };

        /// <summary>Have the system show its questions about what is missing. Only for a person who has just asked for these tools.</summary>
        public static void Ask()
        {
            if (MacNative.AXIsProcessTrusted() == 0)
            {
                IntPtr options = MacNative.CreateDictionary(MacNative.PromptOption, MacNative.True);
                MacNative.AXIsProcessTrustedWithOptions(options);
                MacNative.CFRelease(options);
            }
            if (MacNative.CGPreflightScreenCaptureAccess() == 0)
                MacNative.CGRequestScreenCaptureAccess();
        }

        // The settings name the program that is responsible for this process: the app itself, or the terminal the server was started in.
        private static readonly Lazy<string> Host = new(() =>
        {
            int pid = Environment.ProcessId;
            if (NativeLibrary.TryLoad("/usr/lib/libSystem.B.dylib", out IntPtr system)
                && NativeLibrary.TryGetExport(system, "responsibility_get_pid_responsible_for_pid", out IntPtr responsible))
                pid = ((delegate* unmanaged<int, int>)responsible)(pid) is > 0 and var found ? found : pid;
            string path = MacPrograms.PathOf(pid) ?? Environment.ProcessPath ?? "this program";
            return MacPrograms.BundleOf(path) is { } bundle ? MacPrograms.About(bundle).Name : Path.GetFileName(path);
        });
    }
}
