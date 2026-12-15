// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Runs TensorSharp.Server.Host (or, with "cli" first, TensorSharp.Cli; with "tool PATH.dll" first, an eng/ tool built from the same
// tree, such as eng/TeacherForcedNll) unchanged, except that a GLM-5.3 Flash (glm5next) GGUF loads as the unified-runtime family
// (Glm5NextRuntimeModel) on every lane, the ones the switch holds on the legacy GlmDsaModel included (GlmDsaArchitecture.LegacyHolds,
// docs/design/glm53flash-unified.md stage S10): a held lane's gates go through the real surfaces and tools. Stage S11 deletes this
// tool, the holds and the seam. See README.md.
using System.Reflection;
using TensorSharp.Models;

string surface = "server";
string? toolPath = null;
if (args.Length > 0 && args[0] is "server" or "cli")
{
    surface = args[0];
    args = args[1..];
}
else if (args.Length > 1 && args[0] == "tool")
{
    // A tool whose loads go through ModelBase (TeacherForcedNll, the probes): loaded into this process beside the hosts' assemblies,
    // so its TensorSharp.Models is the one whose seam is set below (build it from the same tree).
    surface = "tool";
    toolPath = Path.GetFullPath(args[1]);
    args = args[2..];
}

// Before anything loads a model: the descriptor's factory reads it at every load.
GlmDsaArchitecture.FlashDescriptorBuildsTheRuntimeFamily = true;
Console.Error.WriteLine($"[Glm5NextRuntimeHost] {surface}: a GLM-5.3 Flash (glm5next) GGUF loads as the unified-runtime family " +
    "(Glm5NextRuntimeModel) on every lane, the held ones included, not the legacy GlmDsaModel; glm-dsa GGUFs load as before.");

// A memory probe for the validation drivers (stage S9's host-memory breakdown, as DeepSeek's host had): SIGUSR1 prints the managed
// heap and the JIT's totals on one stderr line, beside which a driver classifies /proc/<pid>/smaps (Linux 10, macOS 30; Windows has
// no such signal).
int sigusr1 = OperatingSystem.IsLinux() ? 10 : OperatingSystem.IsMacOS() || OperatingSystem.IsFreeBSD() ? 30 : 0;
// With GLM5NEXT_HOST_ATTRIBUTION=1 (this tool only), the host pools by caller, the composition at the resident peak and the GC's
// allocations by type follow the [gcinfo] line (Attribution.cs; D57's attribution).
if (Environment.GetEnvironmentVariable("GLM5NEXT_HOST_ATTRIBUTION") == "1")
    Attribution.Start();
using System.Runtime.InteropServices.PosixSignalRegistration? memoryProbe = sigusr1 == 0 ? null
    : System.Runtime.InteropServices.PosixSignalRegistration.Create((System.Runtime.InteropServices.PosixSignal)sigusr1, context =>
{
    context.Cancel = true;
    GCMemoryInfo gc = GC.GetGCMemoryInfo();
    Console.Error.WriteLine($"[gcinfo] heap_bytes={gc.HeapSizeBytes} committed_bytes={gc.TotalCommittedBytes} " +
        $"fragmented_bytes={gc.FragmentedBytes} total_memory={GC.GetTotalMemory(false)} " +
        $"jit_il_bytes={System.Runtime.JitInfo.GetCompiledILBytes()} jit_methods={System.Runtime.JitInfo.GetCompiledMethodCount()} " +
        $"jit_ms={System.Runtime.JitInfo.GetCompilationTime().TotalMilliseconds:F0} threads={System.Diagnostics.Process.GetCurrentProcess().Threads.Count} " +
        // The GGML host pools: blocks held for reuse (the CUDA pool's byte-budgeted retention) and blocks handed out.
        $"pool_retained_bytes={TensorSharp.GGML.GgmlBasicOps.HostPoolTotals().RetainedBytes} " +
        $"pool_outstanding_bytes={TensorSharp.GGML.GgmlBasicOps.HostPoolTotals().OutstandingBytes} " +
        $"allocated_bytes={GC.GetTotalAllocatedBytes(false)} gen0={GC.CollectionCount(0)} gen1={GC.CollectionCount(1)} gen2={GC.CollectionCount(2)}");
    if (Attribution.On) Console.Error.WriteLine(Attribution.Report());
});

Assembly host = toolPath != null
    ? Assembly.LoadFrom(toolPath)
    : Assembly.Load(surface == "cli" ? "TensorSharp.Cli" : "TensorSharp.Server.Host");
MethodInfo entry = host.EntryPoint ?? throw new InvalidOperationException($"{host.GetName().Name} has no entry point.");
object?[]? parameters = entry.GetParameters().Length == 0 ? null : new object?[] { args };
object? result = entry.Invoke(null, BindingFlags.DoNotWrapExceptions, binder: null, parameters, culture: null);
switch (result)
{
    case Task<int> withCode:
        return await withCode;
    case Task task:
        await task;
        break;
    case int code:
        return code;
}
return Environment.ExitCode;
