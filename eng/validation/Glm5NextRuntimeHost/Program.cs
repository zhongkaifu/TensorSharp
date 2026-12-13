// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
//
// Runs TensorSharp.Server.Host (or, with "cli" first, TensorSharp.Cli) unchanged, except that a GLM-5.3 Flash (glm5next) GGUF
// loads as the unified-runtime family (Glm5NextRuntimeModel) instead of the legacy GlmDsaModel: the serving gates of the migration
// (docs/design/glm53flash-unified.md stage S4, and S3's real-weight runs) go through the real surfaces before the descriptor
// switches (stage S10, which deletes this tool and the seam). See README.md.
using System.Reflection;
using TensorSharp.Models;

string surface = "server";
if (args.Length > 0 && args[0] is "server" or "cli")
{
    surface = args[0];
    args = args[1..];
}

// Before anything loads a model: the descriptor's factory reads it at every load.
GlmDsaArchitecture.FlashDescriptorBuildsTheRuntimeFamily = true;
Console.Error.WriteLine($"[Glm5NextRuntimeHost] {surface}: a GLM-5.3 Flash (glm5next) GGUF loads as the unified-runtime family " +
    "(Glm5NextRuntimeModel), not the legacy GlmDsaModel; glm-dsa GGUFs load as before.");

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
