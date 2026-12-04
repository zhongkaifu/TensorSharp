// Runs TensorSharp.Server.Host (or, with "cli" first, TensorSharp.Cli) unchanged, except that a DeepSeek V4 or V4.1 GGUF loads as
// the unified-runtime family (DeepSeek4RuntimeModel / DeepSeek41RuntimeModel) instead of the legacy model: the serving gates of the
// migration (docs/design/deepseek-unified.md stage S4) run through the real surfaces before the descriptors switch (stage S10).
// See README.md.
using System.Reflection;
using System.Runtime.InteropServices;
using TensorSharp.Models;

string surface = "server";
if (args.Length > 0 && args[0] is "server" or "cli")
{
    surface = args[0];
    args = args[1..];
}

// Before anything loads a model: the descriptors' factories read it at every load.
DeepSeek4Architecture.DescriptorBuildsTheRuntimeFamily = true;
Console.Error.WriteLine($"[DeepSeekRuntimeHost] {surface}: a DeepSeek V4 / V4.1 GGUF loads as the unified-runtime family " +
    "(DeepSeek4RuntimeModel / DeepSeek41RuntimeModel), not the legacy model.");

// A memory probe for the validation drivers (stage S9's host-memory breakdown): SIGUSR1 prints the managed heap and the JIT's
// totals on one stderr line, beside which a driver classifies /proc/<pid>/smaps (Linux 10, macOS 30; Windows has no such signal).
int sigusr1 = OperatingSystem.IsLinux() ? 10 : OperatingSystem.IsMacOS() || OperatingSystem.IsFreeBSD() ? 30 : 0;
using PosixSignalRegistration? memoryProbe = sigusr1 == 0 ? null : PosixSignalRegistration.Create((PosixSignal)sigusr1, context =>
{
    context.Cancel = true;
    GCMemoryInfo gc = GC.GetGCMemoryInfo();
    Console.Error.WriteLine($"[gcinfo] heap_bytes={gc.HeapSizeBytes} committed_bytes={gc.TotalCommittedBytes} " +
        $"fragmented_bytes={gc.FragmentedBytes} total_memory={GC.GetTotalMemory(false)} " +
        $"jit_il_bytes={System.Runtime.JitInfo.GetCompiledILBytes()} jit_methods={System.Runtime.JitInfo.GetCompiledMethodCount()} " +
        $"jit_ms={System.Runtime.JitInfo.GetCompilationTime().TotalMilliseconds:F0} threads={System.Diagnostics.Process.GetCurrentProcess().Threads.Count}");
});

Assembly host = Assembly.Load(surface == "cli" ? "TensorSharp.Cli" : "TensorSharp.Server.Host");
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
