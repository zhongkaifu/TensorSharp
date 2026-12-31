// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

// Turn each catalog MCP server on as the Web UI's switch does (McpCatalog.SwitchAsync into an empty
// host), list its tools, and run the smoke call smoke.json names for it, checking the answer holds the
// expected text. No model is involved: this checks that a server starts here and its tools answer.
//
//   McpCatalogProbe --smoke <smoke.json> --workspace <dir> --state <dir> --out <result.json> [--only a,b] [--parallel n]
//                   [--schemas 1]   (also write every tool's description and input schema)

using System.Diagnostics;
using System.Text.Json;
using System.Text.RegularExpressions;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.Runtime;

string? smokePath = null, workspace = null, state = null, outPath = null, only = null;
int parallel = 4;
bool schemas = false;
for (int i = 0; i < args.Length; i++)
{
    string value = i + 1 < args.Length ? args[i + 1] : throw new ArgumentException($"{args[i]} needs a value");
    switch (args[i])
    {
        case "--smoke": smokePath = value; i++; break;
        case "--workspace": workspace = value; i++; break;
        case "--state": state = value; i++; break;
        case "--out": outPath = value; i++; break;
        case "--only": only = value; i++; break;
        case "--parallel": parallel = int.Parse(value); i++; break;
        case "--schemas": schemas = value == "1"; i++; break;
        default: throw new ArgumentException($"unknown argument {args[i]}");
    }
}
workspace ??= Directory.CreateTempSubdirectory("mcp-probe-ws").FullName;
state ??= Directory.CreateTempSubdirectory("mcp-probe-state").FullName;

var smoke = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
if (smokePath != null)
{
    using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(smokePath),
        new JsonDocumentOptions { CommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true });
    foreach (JsonProperty p in doc.RootElement.EnumerateObject())
        smoke[p.Name] = p.Value.Clone();
}

IReadOnlyList<McpCatalogEntry> entries = only == null
    ? McpCatalog.Entries
    : McpCatalog.ParseSelection(only);

var results = new List<Dictionary<string, object?>>();
var gate = new SemaphoreSlim(Math.Max(1, parallel));
await Task.WhenAll(entries.Select(async entry =>
{
    await gate.WaitAsync();
    try
    {
        var row = await Probe(entry);
        lock (results)
            results.Add(row);
        Console.WriteLine($"{(string)row["verdict"]!,-11} {entry.Id,-22} {row["detail"]}");
    }
    finally
    {
        gate.Release();
    }
}));

results.Sort((a, b) => string.CompareOrdinal((string)a["id"]!, (string)b["id"]!));
if (outPath != null)
    File.WriteAllText(outPath, JsonSerializer.Serialize(results, new JsonSerializerOptions { WriteIndented = true }));
int passed = results.Count(r => (string)r["verdict"]! == "PASS"), unavailable = results.Count(r => (string)r["verdict"]! == "UNAVAILABLE");
Console.WriteLine($"{passed} of {results.Count} passed" + (unavailable > 0 ? $", {unavailable} not available here" : ""));
return passed + unavailable == results.Count ? 0 : 1;

async Task<Dictionary<string, object?>> Probe(McpCatalogEntry entry)
{
    var row = new Dictionary<string, object?> { ["id"] = entry.Id, ["transport"] = entry.Transport };
    if (McpCatalog.Unavailable(entry) is { } unavailable)
    {
        row["verdict"] = "UNAVAILABLE";
        row["detail"] = unavailable;
        return row;
    }
    await using McpToolHost host = McpToolHost.CreateEmpty();
    var clock = Stopwatch.StartNew();
    McpServerStatus? status;
    try
    {
        status = await McpCatalog.SwitchAsync(host, entry.Id, on: true, workspace, stateRoot: state);
    }
    catch (ArgumentException ex)
    {
        row["verdict"] = "FAIL";
        row["detail"] = "switch refused: " + ex.Message;
        return row;
    }
    row["startMs"] = clock.ElapsedMilliseconds;
    row["tools"] = host.Tools.Values.Select(t => t.Tool).OrderBy(t => t, StringComparer.Ordinal).ToArray();
    if (schemas)
        row["schemas"] = host.Tools.Values.ToDictionary(t => t.Tool,
            t => (object?)new { description = t.Declaration.Description, parameters = t.Declaration.ParametersSchemaJson });
    if (status is not { Connected: true })
    {
        row["verdict"] = "FAIL";
        row["detail"] = "did not start: " + status?.Error;
        return row;
    }
    if (!smoke.TryGetValue(entry.Id, out JsonElement test))
    {
        row["verdict"] = "NO-SMOKE";
        row["detail"] = $"{status.Tools} tools, no smoke call in smoke.json";
        return row;
    }

    string tool = test.GetProperty("tool").GetString()!;
    McpTool? target = host.Tools.Values.FirstOrDefault(t => t.Tool == tool);
    if (target == null)
    {
        row["verdict"] = "FAIL";
        row["detail"] = $"{status.Tools} tools, but none is named {tool}";
        return row;
    }
    var call = new ToolCall
    {
        Name = target.Name,
        Arguments = test.TryGetProperty("arguments", out JsonElement arguments)
            ? JsonSerializer.Deserialize<Dictionary<string, object?>>(arguments.GetRawText()
                .Replace("${workspace}", JsonSerializer.Serialize(Path.GetFullPath(workspace))[1..^1], StringComparison.Ordinal))!
            : new Dictionary<string, object?>(),
    };
    clock.Restart();
    var result = await Task.Run(() => host.Execute(call, workspace: null, CancellationToken.None, maxChars: 4000));
    row["callMs"] = clock.ElapsedMilliseconds;
    row["callOk"] = result.Ok;
    row["callHead"] = result.Content.Length > 600 ? result.Content[..600] : result.Content;
    string expect = test.TryGetProperty("expect", out JsonElement e) ? e.GetString() ?? string.Empty : string.Empty;
    bool matched = expect.Length == 0 || Regex.IsMatch(result.Content, expect, RegexOptions.IgnoreCase);
    row["verdict"] = result.Ok && matched ? "PASS" : "FAIL";
    row["detail"] = $"{status.Tools} tools, start {row["startMs"]} ms, {tool} {(result.Ok ? "ok" : "error")} in {row["callMs"]} ms"
        + (matched ? string.Empty : $", answer lacks /{expect}/: {Flatten((string)row["callHead"]!)}")
        + (result.Ok ? string.Empty : $": {Flatten((string)row["callHead"]!)}");
    return row;
}

static string Flatten(string text)
{
    text = text.Replace('\n', ' ').Replace('\r', ' ');
    return text.Length > 220 ? text[..220] + "..." : text;
}
