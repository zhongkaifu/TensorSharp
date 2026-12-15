// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Threading;

namespace TensorSharp.Models
{
    /// <summary>
    /// A host's model load compiles the inference code on a background thread while the weights load: the startup warm-up and the
    /// first request otherwise JIT it on the way (methods are compiled on first call). GLM-5.3 Flash on the shared runtime, direct
    /// CUDA over four A40s: the warm-up spent 781 of its 1,373 ms in the JIT; with the assemblies compiled beside the cold weight load
    /// (30,203 methods in ~12 s of one background core, inside the load's ~25 s) the warm-up took 917-962 ms, the server was ready
    /// 27.3-27.6 s after launch against 27.8-28.6, and the first request's TTFT was 561-634 ms against 848-913 (design §7.9, D70);
    /// Qwen3.5-9B Q8_0 on ggml_metal (M5 Pro, warm loads): ready 1.73-1.75 s against 1.76-1.77, the first request 203 ms against 285.
    /// Methods that are generic, abstract or bodiless are left to the JIT, and so is any whose compilation fails. Once a process;
    /// <c>TS_LOAD_PREJIT=0</c> turns it off.
    /// </summary>
    public static class ModelLoadJit
    {
        private static int s_started;
        private static volatile bool s_stop;

        /// <summary>The load failed or the host is going down: the background compilation stops at the next method.</summary>
        public static void Stop() => s_stop = true;

        /// <summary>Whether <c>TS_LOAD_PREJIT=0</c> turned the background compilation off.</summary>
        private static bool Disabled => Environment.GetEnvironmentVariable("TS_LOAD_PREJIT") == "0";

        /// <summary>Starts compiling the runtime's assemblies (TensorSharp.Core, .Runtime, .Models and the backend's: <paramref name="backend"/>
        /// as the hosts spell it, cuda, ggml_*, mlx) on a below-normal background thread; returns at once. Once a process. Not for
        /// the CPU backends (cpu, ggml_cpu), whose warm-up computes on every core: Qwen3.5-9B Q8_0 on ggml_cpu (M5 Pro) was ready
        /// 12.19 s after launch with it against 11.69 without (median of 3, warm loads; the first request 258 against 340 ms).</summary>
        public static void StartWarmup(string backend)
        {
            if (Disabled || backend is null || backend.Equals("cpu", StringComparison.OrdinalIgnoreCase)
                || backend.Equals("ggml_cpu", StringComparison.OrdinalIgnoreCase))
                return;
            if (Interlocked.Exchange(ref s_started, 1) != 0) return;
            string[] assemblies = new[] { "TensorSharp.Core", "TensorSharp.Runtime", "TensorSharp.Models" }
                .Concat(backend?.ToLowerInvariant() switch
                {
                    "cuda" => new[] { "TensorSharp.Backends.Cuda" },
                    { } b when b.StartsWith("ggml", StringComparison.Ordinal) => new[] { "TensorSharp.Backends.GGML" },
                    "mlx" => new[] { "TensorSharp.Backends.MLX" },
                    _ => Array.Empty<string>(),
                })
                .ToArray();
            // A background thread: it never holds the process open, and stops early on Stop (a failed load, the host's shutdown).
            AppDomain.CurrentDomain.ProcessExit += (_, _) => Stop();
            var thread = new Thread(() => Compile(assemblies)) { IsBackground = true, Priority = ThreadPriority.BelowNormal, Name = "model-load JIT" };
            thread.Start();
        }

        private static void Compile(string[] assemblies)
        {
            const BindingFlags all = BindingFlags.DeclaredOnly | BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
            foreach (string name in assemblies)
            {
                Assembly assembly;
                try { assembly = Assembly.Load(name); }
                catch (Exception) { continue; }
                Type[] types;
                try { types = assembly.GetTypes(); }
                catch (ReflectionTypeLoadException e) { types = e.Types.Where(t => t != null).ToArray(); }
                foreach (Type type in types)
                {
                    if (type.ContainsGenericParameters) continue;
                    MethodBase[] methods;
                    try { methods = type.GetMethods(all).Cast<MethodBase>().Concat(type.GetConstructors(all)).ToArray(); }
                    catch (Exception) { continue; }
                    foreach (MethodBase method in methods)
                    {
                        if (s_stop) return;
                        if (method.IsAbstract || method.ContainsGenericParameters || (method.IsStatic && method.IsConstructor)) continue;
                        try
                        {
                            if (method.GetMethodBody() == null) continue;
                            RuntimeHelpers.PrepareMethod(method.MethodHandle);
                        }
                        catch (Exception) { }
                    }
                }
            }
        }
    }
}
