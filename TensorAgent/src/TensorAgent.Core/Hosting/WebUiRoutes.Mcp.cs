// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.


using System.Text.Json;
using TensorAgent.Core.Localization;
using TensorSharp.AgentHost.Mcp;

namespace TensorAgent.Core.Hosting;

public static partial class WebUiRoutes
{
    /// <summary>
    /// The page's MCP sheet: every catalog server, what is on, and a switch for each. Turning one on starts
    /// it before the answer comes back, so the sheet shows whether it answered and how many tools it gave;
    /// the choice is saved (<see cref="Settings.AppSettings.McpServers"/>) and restored at the next launch.
    /// </summary>
    public static void MapMcp(this LoopbackServer server, AgentAppHost host)
    {
        ArgumentNullException.ThrowIfNull(server);
        ArgumentNullException.ThrowIfNull(host);

        server.MapGet("/api/agent/mcp", (_, _) => Ok(DescribeMcp(host)));

        server.MapPost("/api/agent/mcp/{id}", async (request, ct) =>
        {
            string id = request.RouteValues["id"];
            if (McpCatalog.Find(id) is null && !host.Mcp.Has(id))
                return LoopbackResponse.Json(new { error = Loc.T("host.mcp.notFound", ("id", id)) }, 404);
            JsonElement body = await request.ReadJsonAsync(ct);
            if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("enabled", out JsonElement enabled)
                || enabled.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
                return LoopbackResponse.Json(new { error = Loc.T("host.mcp.badBody") }, 400);
            try
            {
                await host.SwitchMcpAsync(id, enabled.GetBoolean(), ct);
            }
            catch (ArgumentException ex)
            {
                return LoopbackResponse.Json(new { error = ex.Message }, 400);
            }
            return LoopbackResponse.Json(DescribeMcp(host));
        });
    }

    /// <summary>The MCP sheet's state: the catalog and any other server, each with whether it is on and answered.</summary>
    internal static object DescribeMcp(AgentAppHost host) => new
    {
        canStartLocal = host.CanStartMcpServers,
        workspace = host.McpWorkspace,
        servers = McpCatalog.List(host.Mcp, host.CanStartMcpServers),
    };
}
