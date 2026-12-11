// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.Mcp;
using TensorSharp.AgentHost.Skills;
using TensorSharp.Runtime;
using TensorSharp.Runtime.Logging;

namespace TensorSharp.Cli
{
    internal sealed partial class InteractiveSession
    {
        /// <summary>
        /// The MCP servers of this chat (<c>--mcp</c>, <c>--mcp-config</c>, then <c>/mcp on</c>): their tools
        /// ride beside the host's own, as on the server. Null when the family cannot carry tools.
        /// </summary>
        internal McpToolHost Mcp
        {
            get => _mcp;
            // Set after the constructor built the tools, so build them again with the servers' tools.
            init { _mcp = value; RebuildSkillContext(); }
        }

        private readonly McpToolHost _mcp;

        /// <summary>The directory catalog file servers (filesystem, git) are given: the one the CLI was started in.</summary>
        internal string McpWorkspace { get; init; } = Environment.CurrentDirectory;

        /// <summary>Add the MCP servers' tools to what <see cref="RebuildSkillContext"/> built.</summary>
        private void AddMcpTools()
        {
            if (Mcp is not { HasTools: true } mcp || !SkillCapabilities.For(_model.Config.Architecture).ToolsRendered)
                return;
            _tools = Program.MergeMcpTools(_tools, mcp, _log);
            _skillToolContext ??= new SkillToolContext(new List<Skill>(),
                TensorSharp.Server.Skills.SkillRequestPlan.ReadCapFor(_model.MaxContextLength))
            {
                CodeRunner = _codeRunner,
                Workspace = _codeWorkspace,
            };
            _skillToolContext.Mcp = mcp;
        }

        /// <summary><c>/mcp</c> lists the servers; <c>/mcp on|off &lt;id&gt;</c> turns one on or off for the rest of the chat.</summary>
        private void HandleMcpCommand(string arg)
        {
            if (Mcp == null)
            {
                Console.WriteLine("MCP tools need a model whose chat template carries tools; this one does not.");
                return;
            }
            string[] words = arg.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            if (words.Length == 0 || words[0] is "list" or "ls")
            {
                ListMcpServers();
                return;
            }
            if (words.Length != 2 || words[0] is not ("on" or "off"))
            {
                Console.WriteLine("Usage: /mcp                 list the servers");
                Console.WriteLine("       /mcp on <id>         start a catalog server and offer its tools");
                Console.WriteLine("       /mcp off <id>        stop a server");
                return;
            }
            bool on = words[0] == "on";
            string id = words[1];
            if (!on && !Mcp.Has(id))
            {
                Console.WriteLine($"No MCP server '{id}' is on. Run /mcp to see them.");
                return;
            }
            if (on)
                Console.WriteLine($"Starting MCP server '{id}' (the first start can take a minute while npx or uvx fetches it)...");
            try
            {
                using var cancel = new CancellationTokenSource();
                ConsoleCancelEventHandler stop = (_, e) => { e.Cancel = true; cancel.Cancel(); };
                Console.CancelKeyPress += stop;
                try
                {
                    McpServerStatus status = McpCatalog.SwitchAsync(Mcp, id, on, McpWorkspace, cancellationToken: cancel.Token)
                        .GetAwaiter().GetResult();
                    if (status != null)
                        Console.WriteLine(status.Connected
                            ? $"MCP server '{id}' is on: {status.Tools} tools."
                            : $"MCP server '{id}' did not start: {status.Error}");
                    else
                        Console.WriteLine($"MCP server '{id}' is off.");
                }
                finally
                {
                    Console.CancelKeyPress -= stop;
                }
            }
            catch (OperationCanceledException)
            {
                Console.WriteLine("Cancelled; nothing changed.");
                return;
            }
            catch (ArgumentException ex)
            {
                Console.WriteLine(ex.Message);
                return;
            }
            _log.LogInformation(LogEventIds.HostConfiguration, "cli.mcp.switched name={Server} on={On}", id, on);
            // The tool declarations are part of the prompt: the conversation stays, the cached prefix does not.
            RebuildSkillContext();
            ResetInference();
            _warmPrefixTokens = 0;
            _warmPrefixReported = false;
            WarmSystemPrefix();
        }

        private void ListMcpServers()
        {
            IReadOnlyList<McpListedServer> rows = McpCatalog.List(Mcp);
            Console.WriteLine($"MCP servers ({rows.Count(row => row.Enabled)} on):");
            foreach (McpListedServer row in rows)
            {
                string mark = row.Enabled ? (row.Connected ? "[on] " : "[!!] ") : "[  ] ";
                string where = row.Remote ? "remote" : row.UsesNetwork ? "local, web" : "local";
                Console.WriteLine($"  {mark}{row.Id,-20} {row.Category,-9} {where,-10} {row.Description}");
                if (row.Enabled && !row.Connected && row.Error != null)
                    Console.WriteLine($"        did not start: {row.Error}");
                else if (!row.Enabled && row.Unavailable != null)
                    Console.WriteLine($"        cannot start here: {row.Unavailable}");
            }
            Console.WriteLine();
            Console.WriteLine($"Turn one on or off with /mcp on <id> or /mcp off <id>. File servers work in {McpWorkspace}.");
        }
    }
}
