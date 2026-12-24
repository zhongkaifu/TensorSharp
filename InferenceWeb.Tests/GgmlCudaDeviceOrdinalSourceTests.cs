// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.
using System.Text.RegularExpressions;

namespace InferenceWeb.Tests;

/// <summary>
/// TensorSharp's native CUDA code receives ggml-cuda device indices (a backend context's <c>device</c>), and a ggml index
/// is a CUDA runtime ordinal only while every ggml device is its own GPU: GGML_CUDA_DEVICES=N exposes N devices over the
/// GPUs present. <c>cudaSetDevice(context->device)</c> named no device for an index past the GPUs, and CUDA_CHECK aborted
/// the test host (the DeepSeek tensor-parallel tests under GGML_CUDA_DEVICES=4 on one A40). A ggml index reaches the CUDA
/// runtime through tsg_cuda_device.cuh's mapping; a raw call is listed here with the reason its argument is already an
/// ordinal.
/// </summary>
public sealed class GgmlCudaDeviceOrdinalSourceTests
{
    // (file, argument): raw cudaSetDevice calls whose argument is a CUDA runtime ordinal. "*" matches any file.
    private static readonly (string File, string Argument, string Why)[] RawSetDevice =
    {
        ("*", "previous", "restores what cudaGetDevice returned"),
        ("tsg_cuda_device.cuh", "tsg_cuda_ordinal(device)", "the mapping itself"),
        ("ggml_ops_core.cpp", "ordinal", "resolved from the device's PCI bus id"),
        ("ggml_ops_core.cpp", "attributes.device", "cudaPointerGetAttributes' device"),
        ("ggml_ops_core.cpp", "previous_device", "restores what cudaGetDevice returned (TSGgml_ZeroExistingDeviceCopies)"),
        ("ggml_ops_cuda_vmm_peer_guard.cpp", "device", "mapped by cuda_device_ordinal"),
        ("ggml_ops_tp_probe.cu", "dev_ids[r]", "the probes' GPUs (distinct_gpus)"),
        ("ggml_ops_tp_probe.cu", "dev_ids[i]", "the probes' GPUs (distinct_gpus)"),
        ("ggml_ops_tp_probe.cu", "dev_ids[j]", "the probes' GPUs (distinct_gpus)"),
        ("ggml_ops_tp_probe.cu", "dev_ids[pair.first]", "the probes' GPUs (distinct_gpus)"),
        ("tsg_cuda_contexts.cu", "devices[i]", "CUDA's own numbering by contract (GgmlBasicOps.OpenCudaContexts)"),
        ("tsg_cuda_cudnn_sdpa.cu", "d", "a loop over the GPUs cudaGetDevice indexed its state by"),
        ("tsg_cuda_kernels_ahead.cu", "device", "CUDA's own numbering by contract (GgmlBasicOps.LoadCudaKernels)"),
        ("tsg_cuda_q4k_gemm.cu", "d", "a loop over the GPUs cudaGetDevice indexed its state by"),
        ("tsg_cuda_slice_copies.cu", "device", "cudaPointerGetAttributes' device"),
    };

    private static readonly Regex SetDevice = new(@"\bcudaSetDevice\(", RegexOptions.Compiled);
    private static readonly Regex RuntimeCall = new(@"\bcuda[A-Z]\w*\(", RegexOptions.Compiled);

    [Fact]
    public void ARawCudaSetDeviceTakesARuntimeOrdinal()
    {
        var found = new List<string>();
        foreach ((string name, string source) in NativeSources())
            foreach (Match call in SetDevice.Matches(source))
            {
                string argument = Arguments(source, call.Index + call.Length);
                if (!RawSetDevice.Any(a => (a.File == "*" || a.File == name) && a.Argument == argument))
                    found.Add($"{name}:{Line(source, call.Index)} cudaSetDevice({argument})");
            }
        Assert.True(found.Count == 0,
            "cudaSetDevice with an argument that may be a ggml-cuda device index (use tsg_cuda_set_device, or list the "
            + "ordinal here with its reason):\n" + string.Join("\n", found));
    }

    [Fact]
    public void NoRuntimeCallTakesABackendContextsIndex()
    {
        var found = new List<string>();
        foreach ((string name, string source) in NativeSources())
            foreach (Match call in RuntimeCall.Matches(source))
            {
                string argument = Arguments(source, call.Index + call.Length);
                if (TopLevel(argument).Any(a => a.EndsWith("->device", StringComparison.Ordinal)))
                    found.Add($"{name}:{Line(source, call.Index)} {call.Value}{argument})");
            }
        Assert.True(found.Count == 0,
            "A CUDA runtime call takes a ggml-cuda device index (map it with tsg_cuda_ordinal):\n" + string.Join("\n", found));
    }

    [Fact]
    public void TheScanSeesTheNativeCudaSources()
    {
        var names = NativeSources().Select(s => s.Name).ToHashSet(StringComparer.Ordinal);
        if (names.Count == 0) return;   // running outside a source checkout
        Assert.Contains("tsg_cuda_device.cuh", names);
        Assert.Contains("ggml_ops_dsv4_fused.cu", names);
        Assert.Contains("ggml_ops_tp_probe.cu", names);
    }

    private static IEnumerable<(string Name, string Source)> NativeSources()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !File.Exists(Path.Combine(dir.FullName, "TensorSharp.slnx")))
            dir = dir.Parent;
        if (dir is null) yield break;   // running outside a source checkout
        string native = Path.Combine(dir.FullName, "TensorSharp.GGML.Native");
        foreach (string path in Directory.EnumerateFiles(native).Order(StringComparer.Ordinal))
        {
            string extension = Path.GetExtension(path);
            if (extension is ".cu" or ".cuh" or ".cpp" or ".h")
                yield return (Path.GetFileName(path), WithoutComments(File.ReadAllText(path)));
        }
    }

    // Comments name the calls this test is about; line breaks are kept so line numbers stay right.
    private static string WithoutComments(string source)
        => Regex.Replace(source, @"/\*.*?\*/|//[^\n]*", m => new string('\n', m.Value.Count(c => c == '\n')),
            RegexOptions.Singleline);

    // The text between a call's opening parenthesis (just before `start`) and its matching close.
    private static string Arguments(string source, int start)
    {
        int depth = 1;
        for (int i = start; i < source.Length; i++)
        {
            if (source[i] == '(') depth++;
            else if (source[i] == ')' && --depth == 0) return Regex.Replace(source[start..i], @"\s+", " ").Trim();
        }
        return source[start..];
    }

    // A call's arguments split at its own commas (a nested call's arguments stay with it): context->device passed to
    // tsg_cuda_ordinal or to ggml's context->stream is mapped or ggml's own.
    private static IEnumerable<string> TopLevel(string arguments)
    {
        int depth = 0, start = 0;
        for (int i = 0; i < arguments.Length; i++)
        {
            char c = arguments[i];
            if (c is '(' or '[') depth++;
            else if (c is ')' or ']') depth--;
            else if (c == ',' && depth == 0)
            {
                yield return arguments[start..i].Trim();
                start = i + 1;
            }
        }
        yield return arguments[start..].Trim();
    }

    private static int Line(string source, int index) => source.AsSpan(0, index).Count('\n') + 1;
}
