// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;

namespace InferenceWeb.Tests;

/// <summary>
/// A small MCP server over stdio for <see cref="McpClientTests"/>: <c>dotnet InferenceWeb.Tests.dll mcp-fixture-server</c>.
/// It lists its tools three to a page, writes a line of non-JSON to stdout before its first answer (a real server's
/// stray log), logs to stderr, and has a tool for each thing a client must handle: text, structured content, an error,
/// an image, a slow call, a crash, a request of its own to the client, and a change of its tool list. Names after the verb are
/// more tools: <c>where</c> answers with the directory the server runs in. With <see cref="Stays"/> set to 1 in its environment it does not
/// leave when its stdin closes, and with <see cref="Silent"/> it answers nothing.
/// </summary>
internal static class McpFixtureServer
{
    public const string Verb = "mcp-fixture-server";
    public const string Stays = "TS_MCP_FIXTURE_STAYS", Silent = "TS_MCP_FIXTURE_SILENT";

    private static readonly string[] BaseTools = { "add", "crash", "echo", "fail", "grow", "image", "ping_client", "secret", "slow" };

    // A 1x1 PNG.
    private const string Png =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    public static int Run(string[] args)
    {
        var stdout = new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = true };
        var stdin = new StreamReader(Console.OpenStandardInput(), new UTF8Encoding(false));
        Console.Error.WriteLine("fixture: starting");
        stdout.WriteLine("this line is not JSON");
        var tools = new List<string>(BaseTools.Concat(args));

        void Send(JsonNode message) => stdout.WriteLine(message.ToJsonString());

        while (stdin.ReadLine() is { } line)
        {
            if (string.IsNullOrWhiteSpace(line) || Environment.GetEnvironmentVariable(Silent) == "1")
                continue;
            JsonNode request = JsonNode.Parse(line)!;
            string? method = request["method"]?.GetValue<string>();
            JsonNode? id = request["id"]?.DeepClone();
            if (method == null || id == null)
                continue;   // a notification, or the client's answer to a request of ours

            JsonNode Result(JsonNode result) => new JsonObject { ["jsonrpc"] = "2.0", ["id"] = id.DeepClone(), ["result"] = result };

            switch (method)
            {
                case "initialize":
                    Send(Result(new JsonObject
                    {
                        ["protocolVersion"] = "2025-03-26",
                        ["capabilities"] = new JsonObject { ["tools"] = new JsonObject { ["listChanged"] = true } },
                        ["serverInfo"] = new JsonObject { ["name"] = "fixture", ["version"] = "1.0" },
                    }));
                    break;
                case "tools/list":
                {
                    int start = int.TryParse(request["params"]?["cursor"]?.GetValue<string>(), out int c) ? c : 0;
                    var page = new JsonArray();
                    foreach (string name in tools.Skip(start).Take(3))
                        page.Add(Declare(name));
                    var result = new JsonObject { ["tools"] = page };
                    if (start + 3 < tools.Count)
                        result["nextCursor"] = (start + 3).ToString();
                    Send(Result(result));
                    break;
                }
                case "tools/call":
                {
                    string name = request["params"]?["name"]?.GetValue<string>() ?? "";
                    JsonNode? arguments = request["params"]?["arguments"];
                    switch (name)
                    {
                        case "echo":
                            Send(Result(Text(arguments?["text"]?.GetValue<string>() ?? "")));
                            break;
                        case "where":
                            Send(Result(Text(Environment.CurrentDirectory)));
                            break;
                        case "add":
                        {
                            double sum = arguments!["a"]!.GetValue<double>() + arguments!["b"]!.GetValue<double>();
                            JsonObject result = Text(sum.ToString(System.Globalization.CultureInfo.InvariantCulture));
                            result["structuredContent"] = new JsonObject { ["sum"] = sum };
                            Send(Result(result));
                            break;
                        }
                        case "fail":
                        {
                            JsonObject result = Text("the widget is broken");
                            result["isError"] = true;
                            Send(Result(result));
                            break;
                        }
                        case "image":
                            Send(Result(new JsonObject
                            {
                                ["content"] = new JsonArray(
                                    new JsonObject { ["type"] = "text", ["text"] = "a screenshot" },
                                    new JsonObject { ["type"] = "image", ["data"] = Png, ["mimeType"] = "image/png" }),
                            }));
                            break;
                        case "slow":
                            Thread.Sleep(arguments?["ms"]?.GetValue<int>() ?? 5000);
                            Send(Result(Text("done")));
                            break;
                        case "crash":
                            Console.Error.WriteLine("fixture: crashing on purpose");
                            return 3;
                        case "ping_client":
                        {
                            Send(new JsonObject { ["jsonrpc"] = "2.0", ["id"] = "server-ping", ["method"] = "ping" });
                            string answer = "no answer";
                            while (stdin.ReadLine() is { } reply)
                            {
                                JsonNode? node = JsonNode.Parse(reply);
                                if (node?["id"]?.GetValue<string>() == "server-ping")
                                {
                                    answer = node["result"] != null ? "pong" : "error";
                                    break;
                                }
                            }
                            Send(Result(Text(answer)));
                            break;
                        }
                        case "grow":
                            if (!tools.Contains("late"))
                                tools.Add("late");
                            Send(Result(Text("grown")));
                            Send(new JsonObject { ["jsonrpc"] = "2.0", ["method"] = "notifications/tools/list_changed" });
                            break;
                        case "late":
                            Send(Result(Text("late tool")));
                            break;
                        default:
                            Send(new JsonObject
                            {
                                ["jsonrpc"] = "2.0",
                                ["id"] = id.DeepClone(),
                                ["error"] = new JsonObject { ["code"] = -32602, ["message"] = "Unknown tool: " + name },
                            });
                            break;
                    }
                    break;
                }
                default:
                    Send(new JsonObject
                    {
                        ["jsonrpc"] = "2.0",
                        ["id"] = id.DeepClone(),
                        ["error"] = new JsonObject { ["code"] = -32601, ["message"] = "Method not found" },
                    });
                    break;
            }
        }
        if (Environment.GetEnvironmentVariable(Stays) == "1")
            Thread.Sleep(Timeout.Infinite);
        return 0;
    }

    private static JsonObject Text(string text) => new()
    {
        ["content"] = new JsonArray(new JsonObject { ["type"] = "text", ["text"] = text }),
    };

    private static JsonObject Declare(string name)
    {
        JsonObject properties = name switch
        {
            "echo" => new JsonObject { ["text"] = new JsonObject { ["type"] = "string", ["description"] = "What to echo." } },
            "add" => new JsonObject
            {
                ["a"] = new JsonObject { ["type"] = "number" },
                ["b"] = new JsonObject { ["type"] = "number" },
            },
            "slow" => new JsonObject { ["ms"] = new JsonObject { ["type"] = "integer" } },
            _ => new JsonObject(),
        };
        var schema = new JsonObject { ["type"] = "object", ["properties"] = properties };
        if (name is "echo")
            schema["required"] = new JsonArray("text");
        if (name is "add")
            schema["required"] = new JsonArray("a", "b");
        var tool = new JsonObject
        {
            ["name"] = name,
            ["description"] = name == "late" ? "" : "The fixture's " + name + " tool.",
            ["inputSchema"] = schema,
        };
        if (name == "late")
            tool["title"] = "Late tool";
        return tool;
    }
}
