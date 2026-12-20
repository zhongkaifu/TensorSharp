// Copyright (c) Zhongkai Fu. All rights reserved.
// Licensed under the BSD-3-Clause license in the repository root.

using System.Text.RegularExpressions;
using TensorSharp.Models;
using Xunit;

namespace InferenceWeb.Tests;

/// <summary>
/// The qwen4exp one-row decode layouts on ggml_cuda (<see cref="Qwen4ExpCudaDecodeOptions"/>): each has exactly one row in both
/// environment-variable matrices, giving its default; the native graph builder reads the two it reads through the same reader
/// with the same defaults; and the decode overlay sets only the opt-in one.
/// </summary>
public sealed class Qwen4CudaDecodeOptionsDocsTests
{
    private static readonly string RepoRoot = FindRepoRoot();

    private static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !File.Exists(Path.Combine(dir.FullName, "TensorSharp.slnx")))
            dir = dir.Parent;
        return dir?.FullName;
    }

    private static string Read(params string[] parts) => File.ReadAllText(Path.Combine([RepoRoot, .. parts]));

    private static string Row(string markdown, string variable, string file)
    {
        string[] rows = markdown.Split('\n').Where(line => line.StartsWith($"| `{variable}` |", StringComparison.Ordinal)).ToArray();
        Assert.True(rows.Length == 1, $"{file} must document {variable} in exactly one row; found {rows.Length}.");
        return rows[0];
    }

    [Fact]
    public void DecodeLayoutOptions_CodeDocsAndOverlayAgree()
    {
        if (RepoRoot is null) return;   // running outside a source checkout
        string en = Read("docs", "env_var_feature_matrix.md");
        string zh = Read("docs", "env_var_feature_matrix_zh-cn.md");
        foreach (string name in Qwen4ExpCudaDecodeOptions.All)
        {
            bool on = Qwen4ExpCudaDecodeOptions.IsDefaultOn(name);
            Assert.StartsWith(on ? "On by default; `0` turns it off." : "Off by default; `1` turns it on.",
                Row(en, name, "env_var_feature_matrix.md").Split(" | ")[2]);
            Assert.StartsWith(on ? "默认开启；`0` 关闭。" : "默认关闭；`1` 开启。",
                Row(zh, name, "env_var_feature_matrix_zh-cn.md").Split(" | ")[2]);
        }

        // The native reads go through the shared reader with the managed defaults, never a bare getenv of these names.
        string builder = Read("TensorSharp.GGML.Native", "ggml_ops_graph_builder.cpp");
        foreach (string name in new[] { Qwen4ExpCudaDecodeOptions.GdnQ5Matvec, Qwen4ExpCudaDecodeOptions.GdnC1Batch })
        {
            string fallback = Qwen4ExpCudaDecodeOptions.IsDefaultOn(name) ? "true" : "false";
            Assert.Contains($"qwen4_cuda_decode_option(\"{name}\", {fallback})", builder);
            Assert.DoesNotContain($"getenv(\"{name}\")", builder);
        }

        // Nothing else in the managed code reads them but the shared reader.
        string models = Path.Combine(RepoRoot, "TensorSharp.Models");
        foreach (string file in Directory.EnumerateFiles(models, "*.cs", SearchOption.AllDirectories))
        {
            string text = File.ReadAllText(file);
            foreach (string name in Qwen4ExpCudaDecodeOptions.All)
                Assert.False(Regex.IsMatch(text, $"GetEnvironmentVariable\\(\"{name}\"\\)"),
                    $"{Path.GetFileName(file)} reads {name} itself; use Qwen4ExpCudaDecodeOptions.IsOn.");
        }

        string overlay = Read("config", "local", "qwen4-35b-a3b-cuda-plain-decode.json");
        foreach (string name in Qwen4ExpCudaDecodeOptions.DefaultOn)
            Assert.DoesNotContain($"\"{name}\":", overlay);
        Assert.Contains($"\"{Qwen4ExpCudaDecodeOptions.GdnC1Batch}\": \"1\"", overlay);
    }
}
