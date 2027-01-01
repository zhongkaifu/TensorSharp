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
using System.Text.RegularExpressions;

namespace TensorSharp.AgentHost.Computer
{
    /// <summary>
    /// What the computer tools leave alone, whoever asks: the host's own windows (its settings and its questions are
    /// the user's), the system's dialogs for passwords and permissions, password managers, and, for anything but
    /// looking, programs that run commands, since a command typed there would run outside the code sandbox.
    /// </summary>
    internal static partial class ComputerPolicy
    {
        /// <summary>The title of the server host's own page (wwwroot/index.html), in whichever browser shows it.</summary>
        internal const string HostPageTitle = "TensorSharp Chat";

        private static readonly HashSet<string> OwnPrograms = Set("ai.tensorsharp.tensoragent", "TensorAgent");

        private static readonly HashSet<string> SystemDialogs = Set(
            // macOS: the password, permission, Touch ID, "downloaded from the internet" and "wants to control this computer" dialogs.
            "com.apple.SecurityAgent", "com.apple.UserNotificationCenter", "com.apple.tcc.AuthorizationPromptService", "com.apple.universalAccessAuthWarn",
            "com.apple.accessibility.universalAccessAuthWarn", "com.apple.UniversalAccessControl", "com.apple.coreservices.uiagent",
            "com.apple.LocalAuthentication.UIAgent", "com.apple.LocalAuthenticationRemoteService", "com.apple.NetAuthAgent", "com.apple.EscrowSecurityAlert",
            "com.apple.security.Keychain-Circle-Notification", "com.apple.PlatformSSO.PlatformSSOUIAgent", "com.apple.iokit.IOServiceAuthorizeAgent",
            // Linux: polkit agents, keyring and passphrase prompts, permission portals, logins.
            "polkit-gnome-authentication-agent-1", "polkit-kde-authentication-agent-1", "polkit-mate-authentication-agent-1", "lxpolkit",
            "lxqt-policykit-agent", "xfce-polkit", "gcr-prompter", "gnome-keyring-ask", "gnome-keyring-prompt", "kwalletd", "kwalletd5",
            "kwalletd6", "ssh-askpass", "x11-ssh-askpass", "gnome-ssh-askpass", "ksshaskpass", "xdg-desktop-portal-gtk",
            "xdg-desktop-portal-gnome", "xdg-desktop-portal-kde", "lightdm-gtk-greeter", "sddm-greeter", "gnome-shell");

        /// <summary>What locks the screen of Linux: a window of theirs over everything is the lock.</summary>
        private static readonly HashSet<string> Lockers = Set(
            "xscreensaver", "xscreensaver-gfx", "xscreensaver-auth", "i3lock", "slock", "xlock", "xtrlock", "xsecurelock", "light-locker",
            "gnome-screensaver", "cinnamon-screensaver", "mate-screensaver", "xfce4-screensaver", "budgie-screensaver", "ukui-screensaver",
            "dde-lock", "kscreenlocker_greet");

        private static readonly HashSet<string> SecretKeepers = Set(
            // The login of macOS, and what it shows in other programs' windows to sign in, fill in and pay.
            "com.apple.loginwindow", "com.apple.LockScreen", "com.apple.AutoFillPanelService", "com.apple.AuthKitUI.AKAuthorizationRemoteViewService",
            "com.apple.authkit.AuthKitHeadlessUIHelper", "com.apple.AMSUIAuthenticationViewService", "com.apple.PassKit.PaymentAuthorizationUIExtension",
            // Password managers.
            "com.apple.keychainaccess", "com.apple.Passwords", "com.apple.Passwords.MenuBarExtra", "com.apple.Passwords-Settings.extension",
            "seahorse", "org.gnome.seahorse.Application",
            "kwalletmanager5", "kwalletmanager", "KeePassXC", "org.keepassxc.keepassxc", "KeePass2", "KeeWeb", "net.antelle.keeweb",
            "1Password", "com.1password.1password", "com.agilebits.onepassword7", "Bitwarden", "com.bitwarden.desktop",
            "Enpass", "in.sinew.Enpass-Desktop", "Dashlane", "com.dashlane.Dashlane", "com.dashlane.dashlanephonefinal",
            "LastPass", "com.lastpass.LastPass", "com.lastpass.lastpassmacdesktop", "NordPass", "com.nordpass.macos.NordPass",
            "Proton Pass", "proton-pass", "me.proton.pass.electron", "me.proton.pass.catalyst",
            "Keeper Password Manager", "keeperpasswordmanager", "com.callpod.keepermac", "com.keepersecurity.passwordmanager",
            "Strongbox", "com.markmcguill.strongbox", "com.markmcguill.strongbox.mac", "com.markmcguill.strongbox.mac.pro",
            "Secrets", "org.gnome.World.Secrets", "org.gnome.PasswordSafe", "com.outercorner.Secrets");

        /// <summary>macOS's settings grant programs, this one included, access to everything else.</summary>
        private static readonly HashSet<string> Settings = Set("com.apple.systempreferences");

        private static readonly HashSet<string> CommandRunners = Set(
            "xterm", "uxterm", "urxvt", "rxvt", "st", "st-256color", "kitty", "net.kovidgoyal.kitty", "Alacritty", "org.alacritty",
            "wezterm", "wezterm-gui", "org.wezfurlong.wezterm", "com.github.wez.wezterm", "foot", "konsole", "org.kde.konsole", "yakuake",
            "org.kde.yakuake", "gnome-terminal", "gnome-terminal-server", "org.gnome.Terminal", "kgx", "org.gnome.Console", "ptyxis",
            "org.gnome.Ptyxis", "xfce4-terminal", "mate-terminal", "lxterminal", "qterminal", "terminator", "tilix", "com.gexperts.Tilix",
            "tilda", "guake", "terminology", "cool-retro-term", "deepin-terminal", "sakura", "roxterm", "ghostty", "com.mitchellh.ghostty",
            "warp", "warp-terminal", "dev.warp.Warp-Stable", "hyper", "co.zeit.hyper", "tabby", "org.tabby", "rio", "com.raphaelamorim.rio",
            "contour", "com.apple.Terminal", "com.googlecode.iterm2",
            // Not terminals, but they run what is typed into them, or the file they are given. The panels show the run dialog of their desktop.
            "krunner", "gmrun", "xfrun4", "xfce4-appfinder", "rofi", "dmenu", "bemenu", "lxqt-runner", "mate-panel", "lxpanel", "gnome-panel",
            "budgie-run-dialog", "fbrun", "bbrun", "ulauncher", "albert", "kupfer", "synapse",
            "IDLE", "org.python.IDLE", "Python Launcher", "org.python.PythonLauncher", "com.apple.JarLauncher",
            "com.apple.ScriptEditor2", "com.apple.Automator", "com.apple.shortcuts", "com.runningwithcrayons.Alfred", "com.raycast.macos", "at.obdev.LaunchBar", "com.apple.Spotlight",
            // Siri, whose newer app also shows Spotlight's panel since macOS 27.
            "com.apple.Siri", "com.apple.siri.launcher", "com.apple.campo");

        // A program these name is what it opens: a launcher or a program, not a document.
        private static readonly HashSet<string> LauncherFiles = Set(
            ".desktop", ".app", ".command", ".tool", ".terminal", ".workflow", ".action", ".shortcut", ".scpt", ".scptd", ".applescript", ".prefpane",
            ".pkg", ".mpkg", ".fileloc", ".inetloc", ".sh", ".bash", ".zsh", ".ksh", ".csh", ".fish", ".run", ".appimage", ".deb", ".rpm", ".snap",
            ".flatpak", ".flatpakref", ".flatpakrepo", ".jar", ".jnlp", ".exe", ".msi", ".bat", ".cmd", ".ps1", ".vbs", ".scr", ".lnk");

        // These open a file as a double click on it does, in whatever program is meant for it. A program of Linux says itself that it is one.
        private static readonly HashSet<string> FileManagers = Set(
            "com.apple.finder", "ForkLift", "Path Finder", "Commander One", "Nimble Commander", "Marta", "Double Commander", "muCommander", "fman",
            "QSpace", "QSpace Pro");

        private static HashSet<string> Set(params string[] names) => new(names, StringComparer.OrdinalIgnoreCase);

        public static bool RunsCommands(DesktopApp app) => Matches(app, CommandRunners);

        /// <summary>Whether <paramref name="app"/> only shows dialogs that the user has to answer, and takes the keyboard for them.</summary>
        public static bool IsSystemDialog(DesktopApp app) => Matches(app, SystemDialogs) || IsLocker(app);

        public static bool IsLocker(DesktopApp app) => Matches(app, Lockers);

        /// <summary>The system's dialog that may have the keyboard instead of <paramref name="app"/>: one in front of its windows. Behind them such a dialog gets no keys, and may
        /// stand there for hours until the user answers it.</summary>
        /// <param name="windows">Whose windows are on the screen, and in which layer, from front to back. What floats over all programs' windows is not in layer 0.</param>
        /// <param name="program">The program with a process id.</param>
        public static DesktopApp? DialogOver(DesktopApp app, IEnumerable<(int Pid, int Layer)> windows, Func<int, DesktopApp> program) =>
            windows.TakeWhile(window => window.Pid != app.Pid || window.Layer != 0).Select(window => window.Pid).Distinct().Where(pid => pid != app.Pid)
                .Select(program).FirstOrDefault(IsSystemDialog);

        public static string HostPage(string app) =>
            $"That window of {app} shows the page of the program you are part of. It is for the user only: ask them, or use another window.";

        /// <summary>Why the tools must leave a page alone, wherever it is shown; null when they need not.</summary>
        /// <param name="address">Its address; null when that is not known.</param>
        public static string? RefusePage(string app, string? address, HostPlaces own) => own.IsPage(address) ? HostPage(app)
            : address != null && KeepsPasswords().IsMatch(address) ? $"That window of {app} shows the passwords it keeps. It is for the user only: ask them, or use another window." : null;

        /// <summary>The page with the stored passwords in Firefox, Chrome and the browsers made from it.</summary>
        [GeneratedRegex("^(about:logins|(?!https?:)[a-z-]+://(password-manager|settings/(autofill/)?passwords|wallet/passwords))", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        private static partial Regex KeepsPasswords();

        /// <summary>Why the tools must leave this window alone, for looking at it or for anything else; null when they need not.</summary>
        public static string? Refusal(DesktopApp app, DesktopWindow? window, bool looking)
        {
            if (app.Pid == Environment.ProcessId || Matches(app, OwnPrograms))
                return $"{app.Name} is the program you are part of. Its windows, settings and questions are for the user only: ask them.";
            if (window != null && window.Title.StartsWith(HostPageTitle, StringComparison.Ordinal))
                return HostPage(app.Name);
            if (IsSystemDialog(app))
                return $"The system asks for a password or a permission, in a window of {app.Name}. Only the user may answer it: tell them that it is there, and wait.";
            if (Matches(app, SecretKeepers) || app.Ids.Any(id => id.StartsWith("pinentry", StringComparison.OrdinalIgnoreCase)))
                return $"{app.Name} asks for or keeps passwords and permissions. Only the user may use it: ask them to do what it is needed for, and wait.";
            if (looking)
                return null;
            if (Matches(app, Settings))
                return $"{app.Name} decides what programs are allowed to do, so only the user changes anything there: tell them what to change.";
            if (RunsCommands(app))
                return CommandRefusal(app.Name);
            return null;
        }

        /// <summary>Why <paramref name="app"/> is not opened for a tool call; null when it may be.</summary>
        public static string? Refusal(InstalledApp app)
        {
            var running = new DesktopApp(app.Name, 0, app.Ids, Array.Empty<DesktopWindow>());
            return app.Terminal || RunsCommands(running) ? CommandRefusal(app.Name) : Refusal(running, null, looking: true);
        }

        /// <summary>Why <paramref name="file"/>, a full path, is not handed to <paramref name="app"/>; null when it may be.</summary>
        public static string? RefuseFile(string file, InstalledApp app, HostPlaces own)
        {
            file = file.TrimEnd('/');
            // A link has a name of its own, and what opens it may go by either.
            string name = Path.GetFileName(file), real = HostPlaces.RealPath(file);
            if (own.Holds(file))
                return $"'{name}' belongs to the settings of the program you are part of, which are for the user only: ask them.";
            if (LauncherFiles.Contains(Path.GetExtension(file)) || LauncherFiles.Contains(Path.GetExtension(real)) || IsProgram(real))
                return $"'{name}' starts a program instead of being a document, and these tools only open documents.";
            return (app.FileManager || app.Ids.Any(FileManagers.Contains)) && !Directory.Exists(real)
                ? $"{app.Name} hands a file to whatever is meant for it, so it opens only folders here. Name the program that '{name}' should open in."
                : null;
        }

        // The execute bit alone does not tell: on a volume of another system, every file has it.
        private static bool IsProgram(string file)
        {
            const UnixFileMode Execute = UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute;
            try
            {
                if (Directory.Exists(file + "/Contents/MacOS"))
                    return true;  // an application of macOS under another name
                if (OperatingSystem.IsWindows() || new FileInfo(file) is not { Exists: true, Length: > 0 } || (File.GetUnixFileMode(file) & Execute) == 0)
                    return false;
                if (!Path.HasExtension(file))
                    return true;
                Span<byte> start = stackalloc byte[4];
                using FileStream stream = File.OpenRead(file);
                start = start[..stream.ReadAtLeast(start, start.Length, throwOnEndOfStream: false)];
                return start.StartsWith("#!"u8) || start.StartsWith("MZ"u8) || start.StartsWith("\u007FELF"u8)
                    // Mach-O, in both byte orders, and with several architectures.
                    || (start.Length == 4 && BitConverter.ToUInt32(start) is 0xFEEDFACE or 0xFEEDFACF or 0xCEFAEDFE or 0xCFFAEDFE or 0xCAFEBABE or 0xBEBAFECA);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return true;  // one that may be run and not read
            }
        }

        /// <summary>Why a shortcut is not pressed; null when it may be. Its panel would take the keyboard from the program it was pressed in.</summary>
        /// <param name="shortcut">The modifier of the platform's shortcuts.</param>
        public static string? RefuseKey(KeyStroke stroke, KeyModifiers shortcut)
        {
            string? opens = shortcut == KeyModifiers.Command
                ? stroke is { Modifiers: KeyModifiers.Command, Key: NamedKey.Space } ? "Spotlight" : null
                : stroke is { Modifiers: KeyModifiers.Alt, Key: NamedKey.F2 } ? "the dialog that runs commands" : null;
            return opens == null ? null : $"{stroke} opens {opens}, which these tools do not use. open_app opens a program, or a document in it.";
        }

        /// <summary>Why nothing is typed into <paramref name="element"/> of <paramref name="app"/>, nor put there or taken out in another way; null when it may be.</summary>
        public static string? RefuseTyping(DesktopApp app, UiElement? element)
        {
            if (element == null)
                return null;
            if (element.Is(ElementState.Password))
                return "That is a password field. Only the user types passwords: ask them to fill it in, and wait.";
            return element.Is(ElementState.Terminal) ? CommandRefusal($"The terminal in {app.Name}") : null;
        }

        /// <summary>A button or menu entry that puts in what the clipboard holds, by the names it has in the languages of this program's users and others.</summary>
        [GeneratedRegex(@"\bpaste\b|einfügen|\bcoller\b|\bpegar\b|\bincolla\b|\bcolar\b|plakken|klistra in|lim inn|indsæt|\bliitä|wklej|vložit|beillesztés|yapıştır|вставить|вставити|επικόλληση|粘贴|貼上|貼り付け|ペースト|붙여넣기|\bdán\b|चिपका|لصق|הדבק",
            RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
        public static partial Regex Pastes();

        private static string CommandRefusal(string name) =>
            $"{name} runs what is typed into it, outside the sandbox, so these tools only look at it (snapshot, take_screenshot, scroll). "
            + "To run a command, use the shell tool if you have it, or ask the user to run it.";

        private static bool Matches(DesktopApp app, HashSet<string> names) => names.Contains(app.Name) || app.Ids.Any(names.Contains);
    }
}
