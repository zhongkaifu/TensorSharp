// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Text.Json;
using TensorAgent.Core.Hosting;
using TensorSharp.AgentHost.Mcp;

namespace TensorAgent.Tests;

/// <summary>
/// The MCP sheet's rows as the loopback server writes them. Its payloads are serialized with .NET's general
/// (PascalCase) names, so the list records reached the page as <c>Id</c>, <c>Name</c>: every row showed no
/// name and its switch asked for a server <c>undefined</c>, so no server could be turned on from the sheet.
/// </summary>
public sealed class McpRouteJsonTests
{
    [Fact]
    public async Task TheSheetsRowsAreWrittenWithThePagesNames()
    {
        await using McpToolHost host = McpToolHost.CreateEmpty();
        var registry = new McpServerRegistry(host, McpUserServers.InMemory(), Path.GetTempPath());
        // The same options the loopback server's JSON responses use.
        byte[] written = JsonSerializer.SerializeToUtf8Bytes(new { servers = WebUiRoutes.McpRows(registry.List()) },
            TensorAgent.Core.Hosting.SseFraming.JsonOptions);
        using JsonDocument doc = JsonDocument.Parse(written);
        JsonElement first = doc.RootElement.GetProperty("servers")[0];
        Assert.Equal("filesystem", first.GetProperty("id").GetString());
        foreach (string key in new[] { "name", "description", "category", "enabled", "connected", "tools", "unavailable",
                     "transport", "remote", "catalog", "source", "customized", "editable", "requires" })
            Assert.True(first.TryGetProperty(key, out _), key);
        Assert.False(first.TryGetProperty("Id", out _));
        JsonElement ffmpeg = doc.RootElement.GetProperty("servers").EnumerateArray()
            .Single(row => row.GetProperty("id").GetString() == "ffmpeg");
        Assert.Equal("ffmpeg", ffmpeg.GetProperty("requires")[0].GetProperty("program").GetString());
    }
}
