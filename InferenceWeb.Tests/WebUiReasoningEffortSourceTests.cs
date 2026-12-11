// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System.IO;
using TensorSharp.Cli;

namespace InferenceWeb.Tests;

/// <summary>
/// The reasoning-effort picker on the Web UI chat page and the CLI's spelling of the same choice.
/// </summary>
public class WebUiReasoningEffortSourceTests
{
    private static string ReadWebUi()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "wwwroot", "index.html");
        Assert.True(File.Exists(path), $"The TensorSharp.Server Web UI was not copied to the test output: {path}");
        return File.ReadAllText(path);
    }

    private static string Between(string source, string startMarker, string endMarker)
    {
        int start = source.IndexOf(startMarker, StringComparison.Ordinal);
        Assert.True(start >= 0, $"Could not find Web UI marker: {startMarker}");
        int end = source.IndexOf(endMarker, start + startMarker.Length, StringComparison.Ordinal);
        Assert.True(end > start, $"Could not find Web UI marker after {startMarker}: {endMarker}");
        return source.Substring(start, end - start);
    }

    [Fact]
    public void ThePickerIsHiddenUntilTheModelOffersTwoLevels()
    {
        string html = ReadWebUi();
        Assert.Contains("<select id=\"effort-select\" class=\"effort-select\" style=\"display:none\" onchange=\"onEffortChange()\"",
            html, StringComparison.Ordinal);
        // The levels come from /api/models and nothing else; one level is no choice.
        Assert.Contains("currentEffortCaps = (data && data.reasoningEffort && Array.isArray(data.reasoningEffort.levels)\n"
            + "      && data.reasoningEffort.levels.length > 1) ? data.reasoningEffort : null;", html, StringComparison.Ordinal);
        string paint = Between(html, "function updateEffortControl()", "function onEffortChange()");
        Assert.Contains("select.style.display = 'none';", paint, StringComparison.Ordinal);
        // Shown only while reasoning is on, and the Reasoning switch repaints it.
        Assert.Contains("select.style.display = reasoningOn ? '' : 'none';", paint, StringComparison.Ordinal);
        Assert.Contains("<input type=\"checkbox\" id=\"reasoning-toggle\" checked onchange=\"updateEffortControl()\">",
            html, StringComparison.Ordinal);
        // A model that picks its own level when none is named offers that choice as "Auto".
        Assert.Contains("auto.textContent = 'Effort: Auto';", paint, StringComparison.Ordinal);
    }

    [Fact]
    public void ATurnNamesALevelOnlyWhenItDiffersFromTheModelsDefault()
    {
        string html = ReadWebUi();
        string request = Between(html, "async function requestAssistantResponse()", "function revertFrom(");
        Assert.Contains("const effort = reasoningOn ? effortRequestField() : null;", request, StringComparison.Ordinal);
        Assert.Contains("if (effort) chatPayload.reasoning_effort = effort;", request, StringComparison.Ordinal);
        // The default level is sent as nothing, so the prompt is byte-for-byte the one a request without a level
        // renders, and the prefix the server warmed still applies.
        string field = Between(html, "function effortRequestField()", "function updateSpeechControl()");
        Assert.Contains("return value && value !== currentEffortCaps.default ? value : null;", field, StringComparison.Ordinal);
    }

    [Fact]
    public void TheCliDocumentsItsEffortFlagAndSlashCommand()
    {
        var sw = new StringWriter();
        CliUsage.PrintUsage(sw);
        string usage = sw.ToString();
        Assert.Contains("--reasoning-effort <level>", usage, StringComparison.Ordinal);
        Assert.Contains("/effort", usage, StringComparison.Ordinal);
        Assert.Contains("--reasoning-effort", CliUsage.DocumentedFlags());
    }
}
