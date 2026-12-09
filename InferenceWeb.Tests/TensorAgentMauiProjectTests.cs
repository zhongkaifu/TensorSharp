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
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Xml.Linq;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// Drift guards for the TensorAgent app (TensorAgent/src/TensorAgent.Maui): the iOS
/// head, and the Mac Catalyst and Windows desktop heads built from the same project.
///
/// <para>
/// The heads cannot be referenced from a net11.0 test project (they target
/// net11.0-ios, net11.0-maccatalyst and net11.0-windows and need the MAUI workloads),
/// and the facts that make them work are all declarative: the static NativeReference
/// to the GgmlOps xcframework with the exported_symbol linker flags, the desktop
/// engine library shipped beside the Mac and Windows apps, the Web UI bundled from
/// the app's own wwwroot, the loopback ATS exception, and the device-only memory
/// entitlements. Each of these was hit for real while bringing an app up, and each
/// fails silently when removed - the project still builds, and the app then dies at
/// first P/Invoke or shows a blank WebView. So the tests read the project files as
/// XML and pin them.
/// </para>
/// </summary>
public class TensorAgentMauiProjectTests
{
    private static readonly XNamespace Ns = XNamespace.None;

    private static string RepoRoot
    {
        get
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir != null && !File.Exists(Path.Combine(dir.FullName, "TensorSharp.slnx")))
                dir = dir.Parent;
            Assert.NotNull(dir);
            return dir!.FullName;
        }
    }

    private static string MauiDir => Path.Combine(RepoRoot, "TensorAgent", "src", "TensorAgent.Maui");

    private static string ScriptsDir => Path.Combine(RepoRoot, "TensorAgent", "scripts");

    private static string ShareExtensionDir =>
        Path.Combine(RepoRoot, "TensorAgent", "src", "TensorAgent.ShareExtension");

    private static string SharingDir =>
        Path.Combine(RepoRoot, "TensorAgent", "src", "TensorAgent.Sharing");

    private static XDocument Csproj => XDocument.Load(Path.Combine(MauiDir, "TensorAgent.Maui.csproj"));

    private static XDocument ShareExtensionCsproj =>
        XDocument.Load(Path.Combine(ShareExtensionDir, "TensorAgent.ShareExtension.csproj"));

    private static XDocument SharingCsproj =>
        XDocument.Load(Path.Combine(SharingDir, "TensorAgent.Sharing.csproj"));

    private static string? Property(XDocument doc, string name) =>
        doc.Descendants(Ns + name).Select(e => e.Value.Trim()).FirstOrDefault();

    /// <summary>The condition on an item's own element or on its ItemGroup, whichever it has.</summary>
    private static string ConditionOf(XElement item) =>
        item.Attribute("Condition")?.Value ?? item.Parent?.Attribute("Condition")?.Value ?? string.Empty;

    private static bool IsFor(XElement item, string platform) =>
        ConditionOf(item).Contains($"'$(TensorAgentPlatform)' == '{platform}'", StringComparison.Ordinal);

    [Fact]
    public void Solution_ListsTheMauiHead()
    {
        XDocument slnx = XDocument.Load(Path.Combine(RepoRoot, "TensorAgent", "TensorAgent.slnx"));
        Assert.Contains(
            slnx.Descendants("Project"),
            p => p.Attribute("Path")?.Value.Replace('\\', '/') == "src/TensorAgent.Maui/TensorAgent.Maui.csproj");
    }

    [Fact]
    public void DeviceDeploy_DefaultsToDebugAndInstallsTheConfigurationItBuilds()
    {
        string deploy = File.ReadAllText(Path.Combine(ScriptsDir, "deploy-device.sh"));
        string build = File.ReadAllText(Path.Combine(ScriptsDir, "build-device.sh"));
        const string appPath =
            "APP=\"${REPO_ROOT}/TensorAgent/src/TensorAgent.Maui/bin/${CONFIGURATION}/net11.0-ios/ios-arm64/TensorAgent.Maui.app\"";

        Assert.Contains("CONFIGURATION=\"${CONFIGURATION:-Debug}\"", deploy, StringComparison.Ordinal);
        Assert.Contains("CONFIGURATION=\"${CONFIGURATION:-Debug}\"", build, StringComparison.Ordinal);
        Assert.Contains(appPath, deploy, StringComparison.Ordinal);
        Assert.Contains(appPath, build, StringComparison.Ordinal);
        Assert.DoesNotContain(
            "TensorAgent.Maui/bin/Release/net11.0-ios/ios-arm64/TensorAgent.Maui.app",
            deploy,
            StringComparison.Ordinal);

        // The same validated value must reach build-device.sh; otherwise deploy-device.sh
        // can inspect or install a stale bundle from a different configuration.
        Assert.Contains("Debug|Release) ;;", deploy, StringComparison.Ordinal);
        Assert.Contains("CONFIGURATION=\"${CONFIGURATION}\" \\", deploy, StringComparison.Ordinal);
        Assert.Contains("CLEAN=1 \\", deploy, StringComparison.Ordinal);
        Assert.Contains("bash \"${SCRIPT_DIR}/build-device.sh\"", deploy, StringComparison.Ordinal);
        Assert.Contains("-c \"${CONFIGURATION}\"", build, StringComparison.Ordinal);
        Assert.Contains("if [[ \"${CLEAN:-0}\" == \"1\" ]]; then", build, StringComparison.Ordinal);
        Assert.Contains("dotnet restore \"${REPO_ROOT}/TensorAgent/src/TensorAgent.Maui/TensorAgent.Maui.csproj\"", build,
            StringComparison.Ordinal);
        Assert.Contains("-r ios-arm64", build, StringComparison.Ordinal);
        Assert.True(
            build.IndexOf("dotnet restore \"${REPO_ROOT}/TensorAgent/src/TensorAgent.Maui/TensorAgent.Maui.csproj\"", StringComparison.Ordinal) <
            build.IndexOf("dotnet clean \"${ARGS[@]}\"", StringComparison.Ordinal),
            "The device RID assets must be restored before the targeted clean resolves them.");
        Assert.Contains("-m:1", build, StringComparison.Ordinal);
        Assert.Contains("dotnet clean \"${ARGS[@]}\"", build, StringComparison.Ordinal);
        Assert.True(
            build.IndexOf("dotnet clean \"${ARGS[@]}\"", StringComparison.Ordinal) <
            build.IndexOf("dotnet build \"${ARGS[@]}\"", StringComparison.Ordinal),
            "The targeted device clean must finish before the build starts.");
        Assert.Contains("XamarinRuntime=CoreCLR", build, StringComparison.Ordinal);
        Assert.DoesNotContain("Interpreter=all", build, StringComparison.Ordinal);
        Assert.Contains("Registrar=static", build, StringComparison.Ordinal);
        Assert.Contains("xcrun devicectl --timeout \"${DEVICECTL_TIMEOUT}\" device install app", deploy,
            StringComparison.Ordinal);
        Assert.Contains("--device \"${DEVICE_ID}\" \"${APP}\"", deploy, StringComparison.Ordinal);
    }

    [Fact]
    public void SimulatorBuild_SerializesProjectsThatShareOutputFiles()
    {
        string script = File.ReadAllText(Path.Combine(ScriptsDir, "build-sim.sh"));

        Assert.Contains("-m:1", script, StringComparison.Ordinal);
        Assert.Contains("share one output directory", script, StringComparison.Ordinal);
    }

    [Fact]
    public void Head_TargetsIosAndTheTwoDesktopsWithTheAgreedIdentity()
    {
        XDocument doc = Csproj;
        XElement[] frameworks = doc.Descendants(Ns + "TargetFrameworks").ToArray();
        Assert.Equal(2, frameworks.Length);
        // Every non-Windows host builds the two Apple heads; a Windows host builds the
        // Windows head alone, so neither needs the other's workloads.
        XElement apple = Assert.Single(frameworks, e => e.Value.Trim() == "net11.0-ios;net11.0-maccatalyst");
        Assert.Contains("!$([MSBuild]::IsOSPlatform('windows'))", apple.Attribute("Condition")?.Value ?? string.Empty);
        XElement windows = Assert.Single(frameworks, e => e.Value.Trim() == "net11.0-windows10.0.19041.0");
        Assert.StartsWith("$([MSBuild]::IsOSPlatform('windows'))", windows.Attribute("Condition")?.Value ?? string.Empty);
        Assert.Empty(doc.Descendants(Ns + "TargetFramework"));
        Assert.Equal("$([MSBuild]::GetTargetPlatformIdentifier('$(TargetFramework)'))", Property(doc, "TensorAgentPlatform"));
        Assert.Equal("true", Property(doc, "UseMaui"));
        Assert.Equal("ai.tensorsharp.tensoragent", Property(doc, "ApplicationId"));
        Assert.Equal("TensorAgent", Property(doc, "ApplicationTitle"));
        // Must match build-ios.sh's deployment target or the static archive
        // refuses to link.
        Assert.Equal("17.0", Property(doc, "SupportedOSPlatformVersion"));
        XElement ios = Assert.Single(doc.Descendants(Ns + "SupportedOSPlatformVersion"), e => IsFor(e, "ios"));
        Assert.Equal("17.0", ios.Value.Trim());
        Assert.Equal("partial", Property(doc, "TrimMode"));
        Assert.Equal("true", Property(doc, "JsonSerializerIsReflectionEnabledByDefault"));
        Assert.Equal("true", Property(doc, "TensorSharpSkipGgmlNative"));
        Assert.Equal("true", Property(doc, "TensorSharpSkipMlxNative"));
    }

    [Fact]
    public void Head_LinksGgmlOpsStaticallyAndExportsItsSymbols()
    {
        // The head links more than one framework now (CPython is embedded beside the
        // engine), so this picks out the engine's own reference rather than assuming
        // it is the only one.
        XElement native = Assert.Single(Csproj.Descendants(Ns + "NativeReference"),
            e => e.Attribute("Include")!.Value.Replace('\\', '/').Contains("GgmlOps.xcframework", StringComparison.Ordinal));
        Assert.EndsWith("TensorSharp.GGML.Native/build-ios/GgmlOps.xcframework", native.Attribute("Include")!.Value.Replace('\\', '/'));
        // The xcframework is the phone's alone: the Mac head loads the desktop dylib.
        Assert.True(IsFor(native, "ios"), ConditionOf(native));
        Assert.Equal("Static", native.Attribute("Kind")?.Value);
        Assert.Equal("True", native.Attribute("ForceLoad")?.Value);
        Assert.Equal("True", native.Attribute("IsCxx")?.Value);
        Assert.Equal("False", native.Attribute("SmartLink")?.Value);

        // GgmlNative.ImportResolver resolves DllImport("GgmlOps") to the main
        // program handle on iOS; dlsym only sees symbols the linker exported.
        string flags = native.Attribute("LinkerFlags")?.Value ?? string.Empty;
        Assert.Contains("-Wl,-exported_symbol,_TSGgml_*", flags);
        Assert.Contains("-Wl,-exported_symbol,_ggml_*", flags);
        Assert.Contains("-lc++", flags);

        string frameworks = native.Attribute("Frameworks")?.Value ?? string.Empty;
        foreach (string framework in new[] { "Foundation", "Metal", "MetalKit", "MetalPerformanceShaders", "MetalPerformanceShadersGraph", "Accelerate" })
            Assert.Contains(framework, frameworks.Split(' ', StringSplitOptions.RemoveEmptyEntries));
    }

    [Fact]
    public void Head_RetainsModelNativeEntryPointsInRelease()
    {
        XDocument symbols = XDocument.Load(Path.Combine(MauiDir, "GgmlExportedSymbols.targets"));
        string[] retained = symbols.Descendants(Ns + "ReferenceNativeSymbol")
            .Select(e => e.Attribute("Include")?.Value)
            .OfType<string>()
            .ToArray();

        foreach (string export in new[]
                 {
                     // Bonsai2's PQ2_0/PTQ1_0 transcode and PRISM Hadamard registration,
                     // reached by the app's Bonsai 2 27B catalog entry.
                     "TSGgml_TranscodeBonsaiToQ2_0",
                     "TSGgml_BonsaiRegisterWeight",
                     "TSGgml_BonsaiUnregisterWeight",
                 })
        {
            Assert.Contains(export, retained);
        }

        // The failure is architectural rather than model-specific: an export
        // added to the static archive but omitted here survives Debug/simulator
        // builds and then disappears under the Release device strip step. Keep
        // the manifest identical to the native source exports so the next model
        // kernel cannot repeat that delayed EntryPointNotFound failure.
        // The other direction fails too, and sooner: every listed name is a -u link
        // root, so a test-only export (compiled only when the native test build
        // defines TSG_GGML_TEST_HOOKS or TSG_GGML_TEST_DIAGNOSTICS) that the device
        // archive lacks fails the Release link with "Undefined symbols".
        string nativeDir = Path.Combine(RepoRoot, "TensorSharp.GGML.Native");
        var production = new HashSet<string>(StringComparer.Ordinal);
        var testOnly = new HashSet<string>(StringComparer.Ordinal);
        foreach (string path in Directory.EnumerateFiles(nativeDir, "*.*", SearchOption.TopDirectoryOnly)
                     .Where(path => path.EndsWith(".cpp", StringComparison.Ordinal) ||
                                    path.EndsWith(".c", StringComparison.Ordinal) ||
                                    path.EndsWith(".inc", StringComparison.Ordinal) ||
                                    path.EndsWith(".h", StringComparison.Ordinal)))
        {
            foreach ((string name, bool test) in NativeExports(File.ReadAllLines(path)))
                (test ? testOnly : production).Add(name);
        }
        string[] nativeExports = production.OrderBy(name => name, StringComparer.Ordinal).ToArray();

        Assert.Equal(nativeExports,
            retained.Distinct(StringComparer.Ordinal)
                .OrderBy(name => name, StringComparer.Ordinal)
                .ToArray());
        Assert.Empty(retained.Intersect(testOnly.Except(production), StringComparer.Ordinal));
    }

    [Fact]
    public void ExportScanSeparatesTestOnlyExportsFromProductionOnes()
    {
        string[] source =
        {
            "TSG_EXPORT int TSGgml_Kept(void) {",
            "#if defined(TSG_GGML_TEST_HOOKS)",
            "TSG_EXPORT int TSGgml_HookOnly(void) {",
            "#  if defined(__APPLE__)",
            "TSG_EXPORT int TSGgml_NestedHook(void) {",
            "#  endif",
            "#else",
            "TSG_EXPORT int TSGgml_ElseOfHook(void) {",
            "#endif",
            "#if !defined(TSG_GGML_TEST_DIAGNOSTICS)",
            "TSG_EXPORT int TSGgml_NotDiagnostics(void) {",
            "#else",
            "TSG_EXPORT int TSGgml_DiagnosticsOnly(void) {",
            "#endif",
            "#ifdef TSG_GGML_TEST_DIAGNOSTICS",
            "TSG_EXPORT int TSGgml_IfdefDiagnostics(void) {",
            "#elif defined(TSG_GGML_USE_METAL)",
            "TSG_EXPORT int TSGgml_ElifMetal(void) {",
            "#endif",
        };
        Assert.Equal(
            new[]
            {
                ("TSGgml_Kept", false), ("TSGgml_HookOnly", true), ("TSGgml_NestedHook", true),
                ("TSGgml_ElseOfHook", false), ("TSGgml_NotDiagnostics", false), ("TSGgml_DiagnosticsOnly", true),
                ("TSGgml_IfdefDiagnostics", true), ("TSGgml_ElifMetal", false),
            },
            NativeExports(source).ToArray());
    }

    /// <summary>The TSG_EXPORT names in one native source, each marked test-only when an
    /// enclosing preprocessor branch is taken only with TSG_GGML_TEST_HOOKS or
    /// TSG_GGML_TEST_DIAGNOSTICS defined.</summary>
    private static IEnumerable<(string Name, bool TestOnly)> NativeExports(IEnumerable<string> lines)
    {
        var export = new Regex(@"^\s*TSG_EXPORT[^\r\n]*\b(TSGgml_[A-Za-z0-9_]+)\s*\(", RegexOptions.CultureInvariant);
        var directive = new Regex(@"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", RegexOptions.CultureInvariant);
        var negatedTest = new Regex(@"!\s*defined\s*\(?\s*TSG_GGML_TEST_", RegexOptions.CultureInvariant);
        // One frame per open #if: +1 when its taken branch needs a test macro, -1 when
        // it needs one undefined (so the #else needs it), 0 otherwise.
        var frames = new List<int>();
        int Classify(string keyword, string condition) =>
            !condition.Contains("TSG_GGML_TEST_", StringComparison.Ordinal) ? 0
            : keyword == "ifndef" || negatedTest.IsMatch(condition) ? -1
            : 1;
        foreach (string line in lines)
        {
            Match d = directive.Match(line);
            if (d.Success)
            {
                string keyword = d.Groups[1].Value;
                string condition = d.Groups[2].Value;
                switch (keyword)
                {
                    case "if" or "ifdef" or "ifndef":
                        frames.Add(Classify(keyword, condition));
                        break;
                    case "elif" when frames.Count > 0:
                        frames[^1] = Classify("if", condition);
                        break;
                    case "else" when frames.Count > 0:
                        frames[^1] = -frames[^1];
                        break;
                    case "endif" when frames.Count > 0:
                        frames.RemoveAt(frames.Count - 1);
                        break;
                }
                continue;
            }
            Match e = export.Match(line);
            if (e.Success)
                yield return (e.Groups[1].Value, frames.Any(frame => frame > 0));
        }
    }

    [Fact]
    public void Head_ReferencesAndRootsEveryEngineAssembly()
    {
        XDocument doc = Csproj;
        string[] engine =
        {
            "TensorSharp.Core",
            "TensorSharp.Runtime",
            "TensorSharp.Runtime.Logging",
            "TensorSharp.Models",
            "TensorSharp.Backends.GGML",
            "TensorSharp.AgentHost",
            "TensorSharp.Chat",
            "TensorAgent.Core",
        };

        var references = doc.Descendants(Ns + "ProjectReference")
            .Select(e => Path.GetFileNameWithoutExtension(e.Attribute("Include")!.Value.Replace('\\', '/')))
            .ToList();
        var roots = doc.Descendants(Ns + "TrimmerRootAssembly")
            .Select(e => e.Attribute("Include")!.Value)
            .ToList();

        foreach (string assembly in engine)
        {
            Assert.Contains(assembly, references);
            Assert.Contains(assembly, roots);
        }

        // TensorSharp.Server is ASP.NET Core, which has no iOS runtime pack.
        Assert.DoesNotContain("TensorSharp.Server", references);
    }

    [Fact]
    public void Head_EmbedsTheShareExtensionWithTheSameAppGroupAndASeparateProfileInput()
    {
        XDocument head = Csproj;
        Assert.Equal("true", Property(head, "TensorAgentShareExtension"));

        XElement[] entitlementSelections = head.Descendants(Ns + "CodesignEntitlements").ToArray();
        XElement sharingSelection = Assert.Single(entitlementSelections,
            e => e.Value.Trim() == "Platforms/iOS/Entitlements.Share.plist");
        Assert.Contains("TensorAgentShareExtension", sharingSelection.Attribute("Condition")?.Value ?? string.Empty,
            StringComparison.Ordinal);
        string sharingEntitlementsPath = Path.Combine(MauiDir, sharingSelection.Value.Trim().Replace('/', Path.DirectorySeparatorChar));
        XDocument sharingEntitlements = XDocument.Load(sharingEntitlementsPath);
        XElement groupKey = Assert.Single(sharingEntitlements.Descendants("key"),
            e => e.Value == "com.apple.security.application-groups");
        XElement groupArray = Assert.IsType<XElement>(groupKey.ElementsAfterSelf().First());
        Assert.Equal("array", groupArray.Name.LocalName);
        Assert.Contains(groupArray.Elements("string"),
            e => e.Value == "group.ai.tensorsharp.tensoragent");

        XElement reference = Assert.Single(head.Descendants(Ns + "ProjectReference"),
            e => e.Attribute("Include")?.Value.Replace('\\', '/').EndsWith(
                "TensorAgent.ShareExtension/TensorAgent.ShareExtension.csproj", StringComparison.Ordinal) == true);
        Assert.Equal("true", reference.Element(Ns + "IsAppExtension")?.Value.Trim());
        Assert.Contains("CodesignProvision=$(TensorAgentShareProvision)",
            reference.Element(Ns + "AdditionalProperties")?.Value ?? string.Empty,
            StringComparison.Ordinal);
        Assert.Contains("TensorAgentShareExtension",
            reference.Parent?.Attribute("Condition")?.Value ?? string.Empty,
            StringComparison.Ordinal);

        XElement headGroup = Assert.Single(head.Descendants(Ns + "CustomEntitlements"),
            e => e.Attribute("Include")?.Value == "com.apple.security.application-groups");
        XElement extensionGroup = Assert.Single(ShareExtensionCsproj.Descendants(Ns + "CustomEntitlements"),
            e => e.Attribute("Include")?.Value == "com.apple.security.application-groups");
        Assert.Equal("StringArray", headGroup.Attribute("Type")?.Value);
        Assert.Equal("StringArray", extensionGroup.Attribute("Type")?.Value);
        Assert.Equal("group.ai.tensorsharp.tensoragent", headGroup.Attribute("Value")?.Value);
        Assert.Equal(headGroup.Attribute("Value")?.Value, extensionGroup.Attribute("Value")?.Value);
    }

    [Fact]
    public void SimulatorCoreClrSignsLooseLibrariesBeforeTheSdkSealsTheApp()
    {
        XElement target = Csproj.Descendants("Target")
            .Single(e => (string?)e.Attribute("Name") == "TensorAgentSignSimulatorRuntimeLibraries");
        Assert.Equal("BeforeCodesign", (string?)target.Attribute("BeforeTargets"));
        string condition = target.Attribute("Condition")!.Value;
        Assert.Contains("'$(SdkIsSimulator)' == 'true'", condition, StringComparison.Ordinal);
        Assert.Contains("'$(UseMonoRuntime)' == 'false'", condition, StringComparison.Ordinal);
        Assert.Contains("'$(EnableCodeSigning)' != 'false'", condition, StringComparison.Ordinal);
        Assert.Contains("'$(CodesignKey)' == '-'", condition, StringComparison.Ordinal);
        Assert.Contains("/usr/bin/codesign --verify --strict", target.Descendants("Exec").Single().Attribute("Command")!.Value, StringComparison.Ordinal);
    }

    [Fact]
    public void ShareExtension_MatchesTheContainingAppAndKeepsAMinimalDependencyGraph()
    {
        XDocument head = Csproj;
        XDocument extension = ShareExtensionCsproj;

        Assert.Equal("net11.0-ios", Property(extension, "TargetFramework"));
        Assert.Equal("Library", Property(extension, "OutputType"));
        Assert.Equal("true", Property(extension, "IsAppExtension"));
        Assert.Equal("partial", Property(extension, "TrimMode"));
        // .NET 11 disallows the old Mono workaround. Keep the extension's
        // native static registrar without requesting Mono or its interpreter.
        Assert.Empty(extension.Descendants(Ns + "UseMonoRuntime"));
        Assert.Empty(extension.Descendants(Ns + "UseInterpreter"));
        Assert.Contains("'$(UseMonoRuntime)' == 'true'", head.Descendants("MtouchUseLlvm").Single().Attribute("Condition")!.Value);
        Assert.Equal("static", Property(extension, "Registrar"));
        Assert.Equal(Property(head, "ApplicationDisplayVersion"), Property(extension, "ApplicationDisplayVersion"));
        Assert.Equal(Property(head, "ApplicationVersion"), Property(extension, "ApplicationVersion"));
        Assert.Equal(Property(head, "SupportedOSPlatformVersion"), Property(extension, "SupportedOSPlatformVersion"));

        string appId = Property(head, "ApplicationId")!;
        string extensionId = Property(extension, "ApplicationId")!;
        Assert.StartsWith(appId + ".", extensionId);
        Assert.Equal("ai.tensorsharp.tensoragent.share", extensionId);

        string[] references = extension.Descendants(Ns + "ProjectReference")
            .Select(e => Path.GetFileNameWithoutExtension(e.Attribute("Include")!.Value.Replace('\\', '/')))
            .ToArray();
        Assert.Equal(new[] { "TensorAgent.Sharing" }, references);
        Assert.Empty(extension.Descendants(Ns + "PackageReference"));
        Assert.Contains(extension.Descendants(Ns + "TrimmerRootAssembly"),
            e => e.Attribute("Include")?.Value == "TensorAgent.Sharing");

        XElement preprocessing = Assert.Single(extension.Descendants(Ns + "BundleResource"),
            e => e.Attribute("Include")?.Value == "ExtensionPreprocessing.js");
        Assert.True(File.Exists(Path.Combine(ShareExtensionDir, preprocessing.Attribute("Include")!.Value)));
        XElement privacy = Assert.Single(extension.Descendants(Ns + "BundleResource"),
            e => e.Attribute("LogicalName")?.Value == "PrivacyInfo.xcprivacy");
        Assert.Contains("TensorAgent.Maui/Platforms/iOS/Resources/PrivacyInfo.xcprivacy",
            privacy.Attribute("Include")?.Value.Replace('\\', '/') ?? string.Empty,
            StringComparison.Ordinal);

        // The shared wire-format assembly must stay usable by both processes without
        // pulling the inference engine (or any package) into the extension process.
        XDocument sharing = SharingCsproj;
        Assert.Equal("net11.0", Property(sharing, "TargetFramework"));
        Assert.Empty(sharing.Descendants(Ns + "ProjectReference"));
        Assert.Empty(sharing.Descendants(Ns + "PackageReference"));
        Assert.Contains(head.Descendants(Ns + "ProjectReference"),
            e => Path.GetFileNameWithoutExtension(e.Attribute("Include")?.Value) == "TensorAgent.Sharing");
    }

    [Fact]
    public void ShareExtension_InfoPlistDeclaresTheShareSurfaceAndItsPrincipalClass()
    {
        string plist = File.ReadAllText(Path.Combine(ShareExtensionDir, "Info.plist"));
        Assert.Contains("<string>com.apple.share-services</string>", plist, StringComparison.Ordinal);
        Assert.Contains("<string>ShareViewController</string>", plist, StringComparison.Ordinal);
        Assert.Contains("<string>ExtensionPreprocessing</string>", plist, StringComparison.Ordinal);
        foreach (string key in new[]
                 {
                     "NSExtensionActivationSupportsAttachmentsWithMaxCount",
                     "NSExtensionActivationSupportsFileWithMaxCount",
                     "NSExtensionActivationSupportsImageWithMaxCount",
                     "NSExtensionActivationSupportsMovieWithMaxCount",
                     "NSExtensionActivationSupportsText",
                     "NSExtensionActivationSupportsWebURLWithMaxCount",
                     "NSExtensionActivationSupportsWebPageWithMaxCount",
                 })
        {
            Assert.Contains($"<key>{key}</key>", plist, StringComparison.Ordinal);
        }

        // Identity/version values come from the two csproj files, where the drift test
        // above can compare them. A duplicate here wins the plist merge and can make an
        // otherwise green build uninstallable.
        Assert.DoesNotContain("<key>CFBundleIdentifier</key>", plist, StringComparison.Ordinal);
        Assert.DoesNotContain("<key>CFBundleShortVersionString</key>", plist, StringComparison.Ordinal);
        Assert.DoesNotContain("<key>CFBundleVersion</key>", plist, StringComparison.Ordinal);
        Assert.DoesNotContain("<key>MinimumOSVersion</key>", plist, StringComparison.Ordinal);

        string controller = File.ReadAllText(Path.Combine(ShareExtensionDir, "ShareViewController.cs"));
        Assert.Contains("[Register(\"ShareViewController\")]", controller, StringComparison.Ordinal);
    }

    [Fact]
    public void ShareExtension_BoundsSafariArchivesBeforeAllowListedDecoding()
    {
        string reader = File.ReadAllText(Path.Combine(ShareExtensionDir, "ShareItemReader.cs"));
        string safari = reader[reader.IndexOf("private static Task<ShareItem?> ReadWebPageFileAsync",
            StringComparison.Ordinal)..reader.IndexOf("private static ShareItem? ReadWebPage(NSObject?",
            StringComparison.Ordinal)];
        Assert.Contains("provider.LoadFileRepresentation(PropertyList,", safari, StringComparison.Ordinal);
        int sizeCheck = safari.IndexOf("Length > MaxSafariPropertyListBytes", StringComparison.Ordinal);
        int read = safari.IndexOf("NSData.FromFile(path)", StringComparison.Ordinal);
        Assert.True(sizeCheck >= 0 && read > sizeCheck);
        Assert.Contains("NSKeyedUnarchiver.GetUnarchivedObject(", safari, StringComparison.Ordinal);
        Assert.Contains("typeof(NSDictionary), typeof(NSString), typeof(NSNumber)", safari, StringComparison.Ordinal);
    }

    [Fact]
    public void ShareExtension_PreservesTheNativeFileUrlWhenTypedLoadingCannotResolveIt()
    {
        string reader = File.ReadAllText(Path.Combine(ShareExtensionDir, "ShareItemReader.cs"));
        string files = reader[reader.IndexOf("private static Task<ShareItem?> CopyFileUrlOrRefuseAsync",
            StringComparison.Ordinal)..reader.IndexOf("private static string Concrete", StringComparison.Ordinal)];
        Assert.Contains("provider.LoadObject(new ObjCRuntime.Class(typeof(NSUrl))", files, StringComparison.Ordinal);
        Assert.Contains("provider.LoadItem(FileUrl, null, (item, _) => CopyResolvedUrl(UrlOf(item)))", files,
            StringComparison.Ordinal);
        Assert.Contains("CopyResolvedUrl(url);\n                    else\n                        CopyLegacyProviderUrl();"
            .ReplaceLineEndings(), files.ReplaceLineEndings(), StringComparison.Ordinal);
        Assert.Contains("url.StartAccessingSecurityScopedResource()", files, StringComparison.Ordinal);
        Assert.Contains("coordinator.CoordinateRead(", files, StringComparison.Ordinal);
    }

    [Fact]
    public void ShareExtension_DecodesBinaryPropertyListUrlsBeforeRawUtf8()
    {
        // UIActivityViewController on a physical iOS 26 device can vend an NSURL's
        // public.url file representation as a binary plist containing either one
        // NSString or Foundation's three-part NSURL array.
        // Treating that file as UTF-8 puts the visible `bplist00` header and trailer
        // bytes around an otherwise valid address in the chat composer.
        string reader = File.ReadAllText(Path.Combine(ShareExtensionDir, "ShareItemReader.cs"));
        int begin = reader.IndexOf(
            "private static Task<BoundedLoadedText> LoadUrlBoundedAsync", StringComparison.Ordinal);
        int end = reader.IndexOf(
            "private static Task<BoundedLoadedText> LoadTextBoundedAsync", begin, StringComparison.Ordinal);
        Assert.True(begin >= 0 && end > begin);
        string urlReader = reader[begin..end];

        Assert.Contains("\"bplist00\"u8", urlReader, StringComparison.Ordinal);
        Assert.Contains("DecodeBinaryPropertyListString(path, allowUrl: true)", urlReader,
            StringComparison.Ordinal);
        Assert.Contains("MaxUrlRepresentationBytes", reader, StringComparison.Ordinal);
        Assert.Contains("BoundUrlString(decoded)", urlReader, StringComparison.Ordinal);

        int plistDecode = urlReader.IndexOf(
            "DecodeBinaryPropertyListString(path, allowUrl: true)", StringComparison.Ordinal);
        int rawUtf8Fallback = urlReader.IndexOf("new StreamReader", StringComparison.Ordinal);
        Assert.True(plistDecode >= 0 && rawUtf8Fallback > plistDecode,
            "The bounded plist decoder must run before the raw-UTF-8 URL fallback.");
    }

    [Fact]
    public void ShareExtension_SecurelyDecodesKeyedArchiveTextAndUrlsWithinBounds()
    {
        // UIActivityViewController on physical iOS 26 vends a value-backed NSString
        // as an NSKeyedArchiver binary plist. NSURL can be either that keyed shape or
        // a direct binary-plist NSString. Both must be decoded before any raw UTF-8
        // reader sees the archive header/object table/trailer.
        string reader = File.ReadAllText(Path.Combine(ShareExtensionDir, "ShareItemReader.cs"));
        int helperBegin = reader.IndexOf(
            "private static string? DecodeBinaryPropertyListString", StringComparison.Ordinal);
        int helperEnd = reader.IndexOf(
            "private static BoundedLoadedText BoundUrlString", helperBegin, StringComparison.Ordinal);
        Assert.True(helperBegin >= 0 && helperEnd > helperBegin);
        string helper = reader[helperBegin..helperEnd];

        Assert.Contains("PropertyListWithData", helper, StringComparison.Ordinal);
        Assert.Contains("propertyList is NSArray urlParts", helper, StringComparison.Ordinal);
        Assert.Contains("urlParts.Count == 3", helper, StringComparison.Ordinal);
        Assert.Contains("urlParts.GetItem<NSObject>(0) is NSString relativeString", helper,
            StringComparison.Ordinal);
        Assert.Contains("urlParts.GetItem<NSObject>(1) is NSString baseString", helper,
            StringComparison.Ordinal);
        Assert.Contains("urlParts.GetItem<NSObject>(2) is NSDictionary", helper,
            StringComparison.Ordinal);
        Assert.Contains("archive[\"$archiver\"]", helper, StringComparison.Ordinal);
        Assert.Contains("\"NSKeyedArchiver\"", helper, StringComparison.Ordinal);
        Assert.Contains("NSKeyedUnarchiver.GetUnarchivedObject", helper, StringComparison.Ordinal);
        Assert.Contains("typeof(NSString)", helper, StringComparison.Ordinal);
        Assert.Contains("typeof(NSUrl)", helper, StringComparison.Ordinal);
        Assert.DoesNotContain("NSKeyedUnarchiver.UnarchiveObject(", reader, StringComparison.Ordinal);

        int textBegin = reader.IndexOf(
            "private static Task<BoundedLoadedText> LoadTextBoundedAsync", StringComparison.Ordinal);
        Assert.True(textBegin >= 0);
        string textReader = reader[textBegin..];
        Assert.Contains("MaxArchivedTextRepresentationBytes", reader, StringComparison.Ordinal);
        Assert.Contains("DecodeBinaryPropertyListString(path, allowUrl: false)", textReader,
            StringComparison.Ordinal);
        Assert.Contains("string.Equals(typeIdentifier, Html", textReader, StringComparison.Ordinal);
        Assert.Contains("ShareText.FromHtml(decoded)", textReader, StringComparison.Ordinal);
        Assert.Contains("string.Equals(typeIdentifier, Rtf", textReader, StringComparison.Ordinal);
        Assert.Contains("NSData.FromString(decoded, NSStringEncoding.UTF8)", textReader,
            StringComparison.Ordinal);
        int keyedDecode = textReader.IndexOf(
            "DecodeBinaryPropertyListString(path, allowUrl: false)", StringComparison.Ordinal);
        int rtfDecode = textReader.IndexOf("bool isRtf", StringComparison.Ordinal);
        int rawUtf8 = textReader.IndexOf("new StreamReader", StringComparison.Ordinal);
        Assert.True(keyedDecode >= 0 && rtfDecode > keyedDecode && rawUtf8 > keyedDecode,
            "Keyed plain text must be bounded and decoded before rich/raw text fallbacks.");
    }

    [Fact]
    public void Head_BundlesItsOwnPhoneWwwroot()
    {
        // Several things are bundled now — the skills, the Python standard library —
        // so this is the one that matters: the phone-specific Web UI. It deliberately
        // differs from the desktop Server page while speaking the same loopback API.
        XElement bundle = Assert.Single(Csproj.Descendants(Ns + "BundleResource"),
            e => e.Attribute("Include")?.Value.Replace('\\', '/') == "wwwroot/**/*");
        Assert.StartsWith("webui/", bundle.Attribute("Link")?.Value.Replace('\\', '/'));

        string page = Path.Combine(MauiDir, "wwwroot", "index.html");
        Assert.True(File.Exists(page), "TensorAgent.Maui must carry its phone-specific index.html.");
        Assert.DoesNotContain(
            Csproj.Descendants(Ns + "BundleResource"),
            e => (e.Attribute("Include")?.Value ?? string.Empty).Replace('\\', '/')
                .Contains("TensorSharp.Server/wwwroot", StringComparison.Ordinal));
    }

    [Fact]
    public void Head_BundlesExactlyTheSkillsTheVerifierPassed()
    {
        // TensorAgent/skills is shared with the desktop hosts, so it holds skills the
        // phone cannot run. Playwright and web-artifacts-builder were bundled for a while:
        // their shell scripts run npx, pnpm and npm, the app has no Node package manager,
        // and a skill the model is offered but cannot run fails in front of the user on
        // its first step. The csproj excludes such a skill by name because MSBuild cannot
        // read verdicts.json; this keeps the two equal.
        XElement bundle = Assert.Single(Csproj.Descendants(Ns + "BundleResource"),
            e => e.Attribute("Include")?.Value.Replace('\\', '/') == "../../skills/**/*" && IsFor(e, "ios"));
        Assert.StartsWith("skills/", bundle.Attribute("Link")?.Value.Replace('\\', '/'));

        string[] excludes = (bundle.Attribute("Exclude")?.Value ?? string.Empty)
            .Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(pattern => pattern.Replace('\\', '/'))
            .ToArray();
        Assert.Contains("../../skills/verdicts.json", excludes);
        Assert.Contains("../../skills/**/__pycache__/**/*", excludes);

        var wholeSkill = new Regex(@"^\.\./\.\./skills/([^/*]+)/\*\*/\*$", RegexOptions.CultureInvariant);
        string[] excluded = excludes
            .Select(pattern => wholeSkill.Match(pattern))
            .Where(match => match.Success)
            .Select(match => match.Groups[1].Value)
            .OrderBy(name => name, StringComparer.Ordinal)
            .ToArray();

        string skillsDir = Path.Combine(RepoRoot, "TensorAgent", "skills");
        string[] skills = Directory.EnumerateDirectories(skillsDir)
            .Where(dir => File.Exists(Path.Combine(dir, "SKILL.md")))
            .Select(dir => Path.GetFileName(dir))
            .OrderBy(name => name, StringComparer.Ordinal)
            .ToArray();

        using JsonDocument verdicts = JsonDocument.Parse(File.ReadAllText(Path.Combine(skillsDir, "verdicts.json")));
        string[] passed = verdicts.RootElement.EnumerateArray()
            .Where(verdict => verdict.GetProperty("ok").GetBoolean())
            .Select(verdict => verdict.GetProperty("name").GetString()!)
            .OrderBy(name => name, StringComparer.Ordinal)
            .ToArray();

        Assert.Contains("playwright", skills);
        Assert.Contains("playwright", excluded);
        // The same blind spot let web-artifacts-builder through: its scripts install and run
        // pnpm, npm and parcel, none of which the in-app shell has.
        Assert.Contains("web-artifacts-builder", excluded);

        var isSkill = new HashSet<string>(skills, StringComparer.Ordinal);
        var didPass = new HashSet<string>(passed, StringComparer.Ordinal);
        foreach (string name in excluded)
        {
            Assert.True(isSkill.Contains(name),
                $"The csproj excludes skills/{name}, which is not a skill directory any more; drop the stale exclusion.");
            Assert.False(didPass.Contains(name),
                $"verdicts.json says '{name}' works in the app, but the csproj keeps it out of the bundle.");
        }

        string[] bundled = skills.Except(excluded, StringComparer.Ordinal).ToArray();
        foreach (string name in bundled)
        {
            Assert.True(didPass.Contains(name),
                $"skills/{name} ships in the iOS bundle but verdicts.json has no passing verdict for it. " +
                "Run scripts/verify-skills.py against the staged runtime and record the verdict, or exclude " +
                "the directory in TensorAgent.Maui.csproj if it cannot run on a phone.");
        }

        // And the other direction: a skill the verifier passed must actually ship.
        Assert.Equal(passed, bundled);
    }

    [Fact]
    public void DesktopHeads_BundleEverySkillBecauseTheyRunRealProcesses()
    {
        // The verdicts are about what the phone's in-app interpreters can run. The Mac and
        // Windows apps run skills with real python3, node, npm and browsers, as the desktop
        // hosts do, so the skills the phone excludes are exactly the ones they are for.
        XDocument doc = Csproj;
        XElement mac = Assert.Single(doc.Descendants(Ns + "BundleResource"),
            e => e.Attribute("Include")?.Value.Replace('\\', '/') == "../../skills/**/*" && IsFor(e, "maccatalyst"));
        XElement windows = Assert.Single(doc.Descendants(Ns + "Content"),
            e => e.Attribute("Include")?.Value.Replace('\\', '/') == "../../skills/**/*" && IsFor(e, "windows"));
        Assert.Equal("PreserveNewest", windows.Attribute("CopyToOutputDirectory")?.Value);

        foreach (XElement item in new[] { mac, windows })
        {
            Assert.StartsWith("skills/", item.Attribute("Link")?.Value.Replace('\\', '/'));
            string[] excludes = (item.Attribute("Exclude")?.Value ?? string.Empty)
                .Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(pattern => pattern.Replace('\\', '/'))
                .OrderBy(pattern => pattern, StringComparer.Ordinal)
                .ToArray();
            Assert.Equal(new[]
            {
                "../../skills/**/__pycache__/**/*",
                "../../skills/**/node_modules/**/*",
                "../../skills/verdicts.json",
            }, excludes);
        }

        // And the Web UI beside them, from the same wwwroot.
        Assert.Single(doc.Descendants(Ns + "Content"),
            e => e.Attribute("Include")?.Value.Replace('\\', '/') == "wwwroot/**/*" && IsFor(e, "windows"));
    }

    [Fact]
    public void MacHead_ShipsTheDesktopEngineAndBuildsItBeforeTheApp()
    {
        XDocument doc = Csproj;
        XElement dylib = Assert.Single(doc.Descendants(Ns + "NativeReference"),
            e => e.Attribute("Include")!.Value.Replace('\\', '/').EndsWith("/libGgmlOps.dylib", StringComparison.Ordinal));
        Assert.True(IsFor(dylib, "maccatalyst"), ConditionOf(dylib));
        Assert.Equal("Dynamic", dylib.Attribute("Kind")?.Value);
        Assert.Contains("$(TensorAgentGgmlNativeDir)", dylib.Attribute("Include")!.Value, StringComparison.Ordinal);
        Assert.Contains(doc.Descendants(Ns + "TensorAgentGgmlNativeDir"),
            e => e.Value.Replace('\\', '/').EndsWith("TensorSharp.GGML.Native/build", StringComparison.Ordinal));

        // The referenced projects skip their native builds for every head, so the desktop
        // library is built here, through the backend project's own incremental targets,
        // before anything is compiled against it.
        XElement target = Assert.Single(doc.Descendants(Ns + "Target"),
            e => e.Attribute("Name")?.Value == "TensorAgentBuildDesktopEngine");
        Assert.Equal("BeforeBuild", target.Attribute("BeforeTargets")?.Value);
        string condition = target.Attribute("Condition")?.Value ?? string.Empty;
        Assert.Contains("maccatalyst", condition, StringComparison.Ordinal);
        Assert.Contains("windows", condition, StringComparison.Ordinal);
        XElement build = Assert.Single(target.Elements(Ns + "MSBuild"));
        Assert.EndsWith("TensorSharp.Backends.GGML/TensorSharp.Backends.GGML.csproj",
            build.Attribute("Projects")!.Value.Replace('\\', '/'), StringComparison.Ordinal);
        Assert.Equal("BuildGgmlNativeUnix;BuildGgmlNativeWindows", build.Attribute("Targets")?.Value);
        Assert.Equal("TensorSharpSkipGgmlNative=false", build.Attribute("Properties")?.Value);
        string removed = build.Attribute("RemoveProperties")?.Value ?? string.Empty;
        Assert.Contains("TargetFramework", removed.Split(';'));
        Assert.Contains("RuntimeIdentifier", removed.Split(';'));

        // Same global properties for both Apple heads, so a build of both never asks for
        // one referenced project twice with different sets.
        Assert.Contains("TensorSharpAppleTargets=true", string.Join(";", doc.Descendants(Ns + "TensorSharpNativeSkipProperties").Select(e => e.Value)));

        // The phone's strip list stays the phone's.
        XElement import = Assert.Single(doc.Descendants(Ns + "Import"),
            e => e.Attribute("Project")?.Value == "GgmlExportedSymbols.targets");
        Assert.True(IsFor(import, "ios"), ConditionOf(import));
    }

    [Fact]
    public void MacHead_IgnoresExactlyTheEmbeddedPythonImports()
    {
        // The Apple SDKs hand every __Internal P/Invoke to the native linker as a symbol
        // the executable must define. The phone links Python.framework; the Mac app links
        // no interpreter, so each CPython import is marked Ignore there, and a new one
        // missing from the list fails the Mac link with "Undefined symbols".
        XElement import = Assert.Single(Csproj.Descendants(Ns + "Import"),
            e => e.Attribute("Project")?.Value == "EmbeddedPythonSymbols.targets");
        Assert.True(IsFor(import, "maccatalyst"), ConditionOf(import));

        XDocument symbols = XDocument.Load(Path.Combine(MauiDir, "EmbeddedPythonSymbols.targets"));
        XElement[] items = symbols.Descendants(Ns + "ReferenceNativeSymbol").ToArray();
        Assert.All(items, item =>
        {
            Assert.Equal("Ignore", item.Attribute("SymbolMode")?.Value);
            Assert.Equal("Function", item.Attribute("SymbolType")?.Value);
            Assert.True(IsFor(item, "maccatalyst"), ConditionOf(item));
        });

        string source = File.ReadAllText(Path.Combine(RepoRoot, "TensorAgent", "src", "TensorAgent.Core", "Python", "PythonNative.cs"));
        Assert.Contains("internal const string LibraryName = \"__Internal\";", source, StringComparison.Ordinal);
        var import_ = new Regex(
            @"\[DllImport\(LibraryName[^\]]*\]\s*(?:internal|private|public)\s+static\s+extern\s+[\w<>\*\[\], ]+?\s+(\w+)\s*\(",
            RegexOptions.CultureInvariant);
        string[] imports = import_.Matches(source).Select(m => m.Groups[1].Value)
            .Distinct(StringComparer.Ordinal).OrderBy(n => n, StringComparer.Ordinal).ToArray();
        Assert.NotEmpty(imports);
        Assert.Equal(imports, items.Select(i => i.Attribute("Include")!.Value).OrderBy(n => n, StringComparer.Ordinal).ToArray());
    }

    [Fact]
    public void AppleBundles_ImportTheXcodeRuleFromTheirProjectBody()
    {
        // The SDK checks Xcode for every bundle it makes: the app on both Apple heads and the
        // phone's share extension. The rule runs ahead of that check only because it is
        // defined first, so it is imported from the body of an SDK-style project, whose
        // implicit Sdk.targets import comes after the body.
        XElement app = Assert.Single(Csproj.Root!.Elements(Ns + "Import"),
            e => e.Attribute("Project")?.Value == "XcodeVersion.targets");
        Assert.True(IsFor(app, "ios"), ConditionOf(app));
        Assert.True(IsFor(app, "maccatalyst"), ConditionOf(app));
        XElement extension = Assert.Single(ShareExtensionCsproj.Root!.Elements(Ns + "Import"),
            e => e.Attribute("Project")?.Value == "../TensorAgent.Maui/XcodeVersion.targets");
        Assert.Null(extension.Attribute("Condition"));
        Assert.Equal("Microsoft.NET.Sdk", Csproj.Root.Attribute("Sdk")?.Value);
        Assert.Equal("Microsoft.NET.Sdk", ShareExtensionCsproj.Root.Attribute("Sdk")?.Value);
    }

    [Theory]
    [InlineData("27.1", "27.0", "", true, true)]        // a newer minor: what the rule is for
    [InlineData("27.10", "27.2", "", true, true)]       // minors compare as numbers
    [InlineData("27.0", "27.0", "", true, false)]       // the SDK's own Xcode
    [InlineData("27.0.1", "27.0", "", true, false)]     // the SDK ignores the revision too
    [InlineData("26.6", "27.0", "", false, false)]      // an older Xcode: the SDK's error
    [InlineData("28.0", "27.0", "", false, false)]      // another major: the SDK's error
    [InlineData("27.1", "27.0", "true", false, false)]  // an explicit check keeps the error
    [InlineData("27.1", "27.0", "false", true, false)]  // an explicit opt-out is the builder's own
    public async Task XcodeRule_LetsOnlyANewerMinorPastTheSdkCheck(
        string xcode, string sdkXcode, string validate, bool builds, bool warns)
    {
        // The real file, imported from the project body, against a copy of the SDK's
        // _ValidateXcodeVersion (Xamarin.Shared.Sdk.targets, .NET for iOS 27.0.10722)
        // defined after it, as Sdk.targets is. This runs the ordering the rule relies on:
        // two targets after _DetectSdkLocations, and the check's condition read when the
        // check runs.
        string directory = Path.Combine(RepoRoot, "artifacts", "tests", "TensorAgentXcode", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        string project = Path.Combine(directory, "probe.proj");
        File.WriteAllText(project, $"""
            <Project>
              <PropertyGroup>
                <_CanOutputAppBundle>true</_CanOutputAppBundle>
                <IsMacEnabled>true</IsMacEnabled>
                <_PlatformName>MacCatalyst</_PlatformName>
                <_ShortPackageVersion>27.0.10722</_ShortPackageVersion>
              </PropertyGroup>
              <Import Project="{Path.Combine(MauiDir, "XcodeVersion.targets")}" />
              <Target Name="_DetectSdkLocations">
                <PropertyGroup>
                  <_XcodeVersion>{xcode}</_XcodeVersion>
                  <RecommendedXcodeVersion>{sdkXcode}</RecommendedXcodeVersion>
                </PropertyGroup>
              </Target>
              <Target Name="_ValidateXcodeVersion"
                      AfterTargets="_DetectSdkLocations"
                      Condition="'$(ValidateXcodeVersion)' != 'false' And '$(_CanOutputAppBundle)' == 'true' And '$(IsMacEnabled)' == 'true'">
                <PropertyGroup>
                  <_XcodeVersionMajorMinorOnly>$([System.Version]::Parse('$(_XcodeVersion)').Major).$([System.Version]::Parse('$(_XcodeVersion)').Minor)</_XcodeVersionMajorMinorOnly>
                  <_RecommendedXcodeVersionMajorMinorOnly>$([System.Version]::Parse('$(RecommendedXcodeVersion)').Major).$([System.Version]::Parse('$(RecommendedXcodeVersion)').Minor)</_RecommendedXcodeVersionMajorMinorOnly>
                  <_IsMatchingXcode Condition="'$(_RecommendedXcodeVersionMajorMinorOnly)' == '$(_XcodeVersionMajorMinorOnly)'">true</_IsMatchingXcode>
                </PropertyGroup>
                <Error Condition="'$(_IsMatchingXcode)' != 'true'" Text="SDK Xcode check: requires Xcode $(RecommendedXcodeVersion), found $(_XcodeVersion)" />
              </Target>
              <Target Name="Build" DependsOnTargets="_DetectSdkLocations" />
            </Project>
            """);

        string? dotnet = Environment.GetEnvironmentVariable("DOTNET_HOST_PATH");
        var start = new ProcessStartInfo(string.IsNullOrEmpty(dotnet) ? "dotnet" : dotnet)
        {
            WorkingDirectory = directory,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (string argument in new[] { "msbuild", project, "-t:Build", "-nologo", "-v:minimal", "-tl:off" })
            start.ArgumentList.Add(argument);
        if (validate.Length > 0)
            start.ArgumentList.Add($"-p:ValidateXcodeVersion={validate}");
        using var process = new Process { StartInfo = start };
        process.Start();
        Task<string> stdout = process.StandardOutput.ReadToEndAsync();
        Task<string> stderr = process.StandardError.ReadToEndAsync();
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        try
        {
            await process.WaitForExitAsync(timeout.Token);
        }
        catch (OperationCanceledException)
        {
            process.Kill(entireProcessTree: true);
            Assert.Fail($"The Xcode rule probe did not finish within 30 seconds: {project}");
        }
        string output = await stdout + await stderr;

        Assert.True((process.ExitCode == 0) == builds, output);
        Assert.Equal(!builds, output.Contains("SDK Xcode check:", StringComparison.Ordinal));
        Assert.Equal(warns, output.Contains($"warning : TensorAgent: Xcode {xcode} is newer than the Xcode {sdkXcode}", StringComparison.Ordinal));
        if (!warns)
            Assert.DoesNotContain("warning", output, StringComparison.Ordinal);
    }

    [Fact]
    public void MacHead_AllowsLoopbackHttpAndIsNotAppSandboxed()
    {
        string plist = File.ReadAllText(Path.Combine(MauiDir, "Platforms", "MacCatalyst", "Info.plist"));
        Assert.Contains("<key>NSAllowsLocalNetworking</key>", plist);
        Assert.Contains("<string>SceneDelegate</string>", plist);
        foreach (string key in new[]
                 {
                     "NSCameraUsageDescription",
                     "NSMicrophoneUsageDescription",
                     "NSPhotoLibraryUsageDescription",
                     "NSSpeechRecognitionUsageDescription",
                 })
        {
            Assert.Contains($"<key>{key}</key>", plist);
        }

        // An Entitlements.plist beside it is what MAUI signs the app with, and the App
        // Sandbox there would stop every command: a process inside the App Sandbox
        // cannot apply the Seatbelt profile the desktop backend confines code with.
        // The hardened runtime's own entitlements (JIT for Mono, camera, microphone,
        // photos) are fine there; the App Sandbox is not.
        string entitlements = Path.Combine(MauiDir, "Platforms", "MacCatalyst", "Entitlements.plist");
        if (File.Exists(entitlements))
            Assert.DoesNotContain("com.apple.security.app-sandbox", File.ReadAllText(entitlements));
        Assert.DoesNotContain(Csproj.Descendants(Ns + "CodesignEntitlements"),
            e => e.Value.Contains("MacCatalyst", StringComparison.Ordinal));
        foreach (string file in new[] { "AppDelegate.cs", "Program.cs", "SceneDelegate.cs" })
            Assert.True(File.Exists(Path.Combine(MauiDir, "Platforms", "MacCatalyst", file)), file);
    }

    [Fact]
    public void WindowsHead_IsAnUnpackagedAppThatShipsItsEngine()
    {
        XDocument doc = Csproj;
        XElement packaging = Assert.Single(doc.Descendants(Ns + "WindowsPackageType"));
        Assert.Equal("None", packaging.Value.Trim());
        Assert.True(IsFor(packaging, "windows"));
        Assert.Equal("true", Assert.Single(doc.Descendants(Ns + "WindowsAppSDKSelfContained")).Value.Trim());

        XElement ship = Assert.Single(doc.Descendants(Ns + "Target"),
            e => e.Attribute("Name")?.Value == "TensorAgentShipWindowsEngine");
        Assert.Equal("TensorAgentBuildDesktopEngine", ship.Attribute("AfterTargets")?.Value);
        Assert.Contains(ship.Descendants(Ns + "Content"), e => e.Attribute("Link")?.Value == "GgmlOps.dll");
        Assert.Single(ship.Descendants(Ns + "Error"));

        foreach (string file in new[] { "App.xaml", "App.xaml.cs", "app.manifest", "DeviceState.cs", "FilePresenter.cs", "Dictation.cs" })
            Assert.True(File.Exists(Path.Combine(MauiDir, "Platforms", "Windows", file)), file);
    }

    [Fact]
    public void InfoPlist_AllowsLoopbackHttpAndDeclaresTheUsageStrings()
    {
        string plist = File.ReadAllText(Path.Combine(MauiDir, "Platforms", "iOS", "Info.plist"));
        // WKWebView -> http://127.0.0.1 is blocked by ATS without this.
        Assert.Contains("<key>NSAllowsLocalNetworking</key>", plist);
        foreach (string key in new[]
                 {
                     "NSCameraUsageDescription",
                     "NSMicrophoneUsageDescription",
                     "NSPhotoLibraryUsageDescription",
                     "NSSpeechRecognitionUsageDescription",
                     "UIFileSharingEnabled",
                     "LSSupportsOpeningDocumentsInPlace",
                 })
        {
            Assert.Contains($"<key>{key}</key>", plist);
        }
    }

    [Fact]
    public void Entitlements_AreDeviceOnlyAndRaiseTheMemoryLimit()
    {
        string entitlements = File.ReadAllText(Path.Combine(MauiDir, "Platforms", "iOS", "Entitlements.plist"));
        Assert.Contains("<key>com.apple.developer.kernel.increased-memory-limit</key>", entitlements);
        Assert.Contains("<key>com.apple.developer.kernel.extended-virtual-addressing</key>", entitlements);

        // The simulator has no jetsam limit and CompileEntitlements must not emit
        // codesign entitlements for simulator builds, so the file is wired up
        // for the device RID only.
        XElement[] codesign = Csproj.Descendants(Ns + "CodesignEntitlements").ToArray();
        Assert.Equal(2, codesign.Length);
        Assert.All(codesign, item =>
        {
            Assert.Contains("ios-arm64", item.Attribute("Condition")?.Value);
            Assert.DoesNotContain("simulator", item.Attribute("Condition")?.Value);
        });
    }
}
