// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

// Turns the catalog's computer server on as `--mcp computer` does and makes the calls that come on standard
// input, one JSON object a line:
//
//   {"tool": "click", "arguments": {"ref": "e12"}}           ("cancelAfterMs": 500 cancels it then; "chat" names the chat)
//   {"batch": [{"tool": ...}, {"tool": ...}]}                 all at once, as several chats would
//
// Each answer is one line of JSON: ok, text, ms (or canceled). `--list` prints the tools as the model gets them.
// No model is involved. eng/agent-harness/computer/computer_e2e.py uses it on a desktop of its own. --page gives the
// address of a page that is to count as the host's own.
//
//   ComputerProbe [--workspace <dir>] [--state <dir>] [--log <file>] [--page <address>] [--list]

using System.Diagnostics;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Computer;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;

string? workspace = null, state = null, log = null;
bool list = false;
for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--workspace": workspace = args[++i]; break;
        case "--state": state = args[++i]; break;
        case "--log": log = args[++i]; break;
        case "--page": HostPlaces.Own.AddPage(args[++i]); break;
        case "--list": list = true; break;
        default: throw new ArgumentException($"unknown argument {args[i]}");
    }
}
state ??= Directory.CreateTempSubdirectory("computer-probe").FullName;
SessionWorkspace? files = workspace == null ? null : new SessionWorkspaceManager(workspace).GetOrCreate("probe");
var json = new JsonSerializerOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
using ILoggerFactory? logs = log == null ? null : LoggerFactory.Create(builder => builder.AddProvider(new FileLog(log)));

McpCatalogEntry entry = McpCatalog.ParseSelection("computer").Single();
await using McpToolHost host = McpToolHost.CreateEmpty(logs?.CreateLogger("mcp"));
if (McpCatalog.Unavailable(entry) is { } unavailable)
{
    Console.WriteLine(JsonSerializer.Serialize(new { ok = false, text = "unavailable: " + unavailable }, json));
    return 2;
}
McpServerStatus? status = await McpCatalog.SwitchAsync(host, entry.Id, on: true, workspace, stateRoot: state);
if (status is not { Connected: true })
{
    Console.WriteLine(JsonSerializer.Serialize(new { ok = false, text = "did not start: " + status?.Error }, json));
    return 2;
}
if (list)
{
    foreach (McpTool tool in host.Tools.Values)
        Console.WriteLine($"{tool.Name}\n  {tool.Declaration.Description}\n  {tool.Declaration.ParametersSchemaJson}");
    return 0;
}

while (await Console.In.ReadLineAsync() is { } line)
{
    if (string.IsNullOrWhiteSpace(line))
        continue;
    JsonNode request = JsonNode.Parse(line)!;
    JsonNode answer = request["batch"] is JsonArray batch
        ? new JsonArray(await Task.WhenAll(batch.Select(one => Task.Run(() => Call(one!)))))
        : await Task.Run(() => Call(request));
    Console.WriteLine(answer.ToJsonString(json));
}
return 0;

JsonNode Call(JsonNode request)
{
    var call = new ToolCall
    {
        Name = host.Tools.Values.First(tool => tool.Tool == (string)request["tool"]!).Name,
        Arguments = request["arguments"] is { } arguments ? arguments.Deserialize<Dictionary<string, object?>>()! : new Dictionary<string, object?>(),
    };
    using var cancel = new CancellationTokenSource();
    if (request["cancelAfterMs"] is { } after)
        cancel.CancelAfter((int)after);
    var clock = Stopwatch.StartNew();
    try
    {
        var result = host.Execute(call, files, cancel.Token, maxChars: 0, conversation: (string?)request["chat"] ?? "");
        return new JsonObject { ["ok"] = result.Ok, ["text"] = result.Content, ["ms"] = clock.ElapsedMilliseconds };
    }
    catch (OperationCanceledException)
    {
        return new JsonObject { ["canceled"] = true, ["ms"] = clock.ElapsedMilliseconds };
    }
}

// Every log line, to check that none of them holds what was typed.
internal sealed class FileLog(string path) : ILoggerProvider, ILogger
{
    private readonly StreamWriter _file = new(path, append: true) { AutoFlush = true };

    public ILogger CreateLogger(string categoryName) => this;

    public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

    public bool IsEnabled(LogLevel logLevel) => true;

    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        lock (_file)
            _file.WriteLine($"{logLevel} {formatter(state, exception)}");
    }

    public void Dispose() => _file.Dispose();
}
