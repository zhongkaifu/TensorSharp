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
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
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
            _skillToolContext.Conversation = "chat";  // this program has one
            _skillToolContext.KeepPicture = picture => _toolPictures.Keep(picture, _model, _model.MaxContextLength);
        }

        /// <summary>
        /// The catalog, the user's own servers (<c>~/.tensorsharp/mcp-servers.json</c>) and the <c>--mcp-config</c>
        /// file's: what <c>/mcp</c> lists, switches, adds, edits and deletes. Null when the family cannot carry tools.
        /// </summary>
        internal McpServerRegistry McpRegistry { get; init; }

        private McpServerRegistry Registry => McpRegistry ?? new McpServerRegistry(Mcp, null, McpWorkspace);

        private static readonly string[] McpUsage =
        {
            "Usage: /mcp                          list the servers",
            "       /mcp on|off <id>              start or stop one for the rest of this chat",
            "       /mcp add <id> <command> [args...]   add a local server, e.g. /mcp add docs npx -y @acme/docs-mcp@1.2.0",
            "       /mcp add <id> <url>           add a remote (Streamable HTTP) server",
            "       /mcp add <id> {json}          add a server from its mcpServers object",
            "       /mcp edit <id> {json}         replace a server's object (a catalog server: your own copy of it)",
            "       /mcp show <id>                print a server's object, to copy into /mcp edit",
            "       /mcp remove <id>              delete your server, or take a catalog server off the list",
            "       /mcp restore <id>             put a catalog server back as the catalog has it",
            "       /mcp import <file>            add every server of an mcpServers file (Claude Desktop, Cursor)",
        };

        /// <summary><c>/mcp</c>: list, switch, add, edit, show, remove, restore and import MCP servers.</summary>
        private void HandleMcpCommand(string arg)
        {
            if (Mcp == null)
            {
                Console.WriteLine("MCP tools need a model whose chat template carries tools; this one does not.");
                return;
            }
            string trimmed = arg.Trim();
            int space = trimmed.IndexOf(' ');
            string verb = space < 0 ? trimmed : trimmed[..space];
            string rest = space < 0 ? string.Empty : trimmed[(space + 1)..].Trim();
            string[] words = rest.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            switch (verb)
            {
                case "":
                case "list":
                case "ls":
                    ListMcpServers();
                    return;
                case "on":
                case "off":
                    if (words.Length != 1)
                        break;
                    SwitchMcp(words[0], verb == "on");
                    return;
                case "add":
                case "edit":
                    if (words.Length < 2)
                        break;
                    SaveMcp(words[0], rest[words[0].Length..].Trim(), verb == "edit");
                    return;
                case "show":
                    if (words.Length != 1)
                        break;
                    Console.WriteLine(Registry.EditableJson(words[0])
                        ?? (Registry.IsConfigFileServer(words[0])
                            ? $"'{words[0]}' comes from the {McpConfig.Flag} file; see that file."
                            : $"There is no MCP server '{words[0]}'. Run /mcp to see them."));
                    return;
                case "remove":
                case "rm":
                case "delete":
                    if (words.Length != 1)
                        break;
                    Change(words[0], async () => { await Registry.DeleteAsync(words[0]); return (McpServerStatus)null; },
                        McpCatalog.Find(words[0]) != null
                            ? $"MCP server '{words[0]}' taken off the list; /mcp restore {words[0]} puts it back."
                            : $"MCP server '{words[0]}' deleted.");
                    return;
                case "restore":
                    if (words.Length != 1)
                        break;
                    Change(words[0], () => Registry.RestoreAsync(words[0]), $"MCP server '{words[0]}' is back as the catalog has it.");
                    return;
                case "import":
                    if (rest.Length == 0)
                        break;
                    ImportMcp(rest.Trim('"'));
                    return;
            }
            foreach (string line in McpUsage)
                Console.WriteLine(line);
        }

        private void SwitchMcp(string id, bool on)
        {
            if (!on && !Mcp.Has(id))
            {
                Console.WriteLine($"No MCP server '{id}' is on. Run /mcp to see them.");
                return;
            }
            if (on)
                Console.WriteLine($"Starting MCP server '{id}' (the first start can take a minute while npx or uvx fetches it)...");
            McpServerStatus status = null;
            if (!RunCancellable(token => Registry.SwitchAsync(id, on, token), out status))
                return;
            if (status != null)
                Console.WriteLine(status.Connected
                    ? $"MCP server '{id}' is on: {Tools(status.Tools)}."
                    : $"MCP server '{id}' did not start: {status.Error}");
            else
                Console.WriteLine($"MCP server '{id}' is off.");
            if (status?.Notice is { } notice)
                Console.WriteLine(notice.Text);
            _log.LogInformation(LogEventIds.HostConfiguration, "cli.mcp.switched name={Server} on={On}", id, on);
            ToolsChanged();
        }

        // "<command> [args...]", "<url>" or "{json}" into a server object.
        internal static string McpServerJsonFromCommandLine(string text)
        {
            text = text.Trim();
            if (text.StartsWith('{'))
                return text;
            if (Uri.TryCreate(text, UriKind.Absolute, out Uri url) && (url.Scheme == Uri.UriSchemeHttp || url.Scheme == Uri.UriSchemeHttps)
                && !text.Contains(' '))
                return JsonSerializer.Serialize(new { url = text });
            List<string> parts = SplitCommandLine(text);
            if (parts.Count == 0)
                throw new ArgumentException("Give the server's command (npx, uvx, a program), its URL, or its JSON object.");
            return JsonSerializer.Serialize(new { command = parts[0], args = parts.Skip(1).ToArray() });
        }

        // Words separated by spaces; "double" or 'single' quotes keep spaces in one.
        private static List<string> SplitCommandLine(string text)
        {
            var parts = new List<string>();
            var current = new StringBuilder();
            char quote = '\0';
            bool any = false;
            foreach (char c in text)
            {
                if (quote != '\0')
                {
                    if (c == quote)
                        quote = '\0';
                    else
                        current.Append(c);
                }
                else if (c is '"' or '\'')
                {
                    quote = c;
                    any = true;
                }
                else if (char.IsWhiteSpace(c))
                {
                    if (any || current.Length > 0)
                        parts.Add(current.ToString());
                    current.Clear();
                    any = false;
                }
                else
                {
                    current.Append(c);
                }
            }
            if (any || current.Length > 0)
                parts.Add(current.ToString());
            return parts;
        }

        private void SaveMcp(string id, string definition, bool edit)
        {
            string json;
            try
            {
                json = McpServerJsonFromCommandLine(definition);
            }
            catch (ArgumentException ex)
            {
                Console.WriteLine(ex.Message);
                return;
            }
            if (edit && Registry.Find(id) == null)
            {
                Console.WriteLine($"There is no MCP server '{id}' to edit; /mcp add {id} ... adds one.");
                return;
            }
            if (!edit && Registry.Find(id) != null)
            {
                Console.WriteLine($"A server '{id}' exists; /mcp edit {id} {{json}} changes it (/mcp show {id} prints its object).");
                return;
            }
            Console.WriteLine($"Saving MCP server '{id}' and starting it (a first start can take a minute)...");
            if (!RunCancellable(token => Registry.SaveAsync(id, json, cancellationToken: token), out McpSaveResult saved))
                return;
            if (saved.Warnings.Count > 0)
                Console.WriteLine($"Not read by this host: {string.Join(", ", saved.Warnings)}.");
            if (saved.Error != null)
                Console.WriteLine($"Saved, but it did not start: {saved.Error}");
            else if (saved.Status is { } status)
                Console.WriteLine($"MCP server '{id}' saved and on: {Tools(status.Tools)}.");
            else
                Console.WriteLine($"MCP server '{id}' saved (off; /mcp on {id} starts it).");
            Console.WriteLine($"Saved in {Registry.Store?.Path}.");
            ToolsChanged();
        }

        private void ImportMcp(string file)
        {
            string text;
            try
            {
                text = File.ReadAllText(Path.GetFullPath(file));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException)
            {
                Console.WriteLine($"'{file}' could not be read: {ex.Message}");
                return;
            }
            Console.WriteLine("Importing the servers and starting them (a first start can take a minute)...");
            if (!RunCancellable(token => Registry.ImportAsync(text, token), out IReadOnlyList<McpSaveResult> results))
                return;
            foreach (McpSaveResult result in results)
                Console.WriteLine(result.Error != null
                    ? $"  {result.Id}: {result.Error}"
                    : $"  {result.Id}: {(result.Status is { Connected: true } on ? $"on, {Tools(on.Tools)}" : "saved")}");
            ToolsChanged();
        }

        private void Change(string id, Func<Task<McpServerStatus>> action, string done)
        {
            if (!RunCancellable(_ => action(), out McpServerStatus _))
                return;
            Console.WriteLine(done);
            _log.LogInformation(LogEventIds.HostConfiguration, "cli.mcp.changed name={Server}", id);
            ToolsChanged();
        }

        // Run a registry action; Ctrl+C cancels a start. A refusal (an unknown id, a bad object) is printed.
        private static bool RunCancellable<T>(Func<CancellationToken, Task<T>> action, out T result)
        {
            result = default;
            using var cancel = new CancellationTokenSource();
            ConsoleCancelEventHandler stop = (_, e) => { e.Cancel = true; cancel.Cancel(); };
            Console.CancelKeyPress += stop;
            try
            {
                result = action(cancel.Token).GetAwaiter().GetResult();
                return true;
            }
            catch (OperationCanceledException)
            {
                Console.WriteLine("Cancelled; nothing changed.");
                return false;
            }
            catch (ArgumentException ex)
            {
                Console.WriteLine(ex.Message);
                return false;
            }
            finally
            {
                Console.CancelKeyPress -= stop;
            }
        }

        private static string Tools(int count) => count == 1 ? "1 tool" : $"{count} tools";

        // The tool declarations are part of the prompt: the conversation stays, the cached prefix does not.
        private void ToolsChanged()
        {
            RebuildSkillContext();
            ResetInference();
            _warmPrefixTokens = 0;
            _warmPrefixReported = false;
            WarmSystemPrefix();
        }

        private void ListMcpServers()
        {
            IReadOnlyList<McpListedServer> rows = Registry.List();
            Console.WriteLine($"MCP servers ({rows.Count(row => row.Enabled)} on):");
            foreach (McpListedServer row in rows)
            {
                string mark = row.Enabled ? (row.Connected ? "[on] " : "[!!] ") : "[  ] ";
                string where = row.Remote ? "remote" : row.UsesNetwork ? "local, web" : "local";
                string source = row.Source switch { "custom" => " [yours]", "config" => " [--mcp-config]", _ => row.Customized ? " [edited]" : string.Empty };
                Console.WriteLine($"  {mark}{row.Id,-20} {row.Category,-9} {where,-10} {row.Description}{source}");
                if (row.Enabled && !row.Connected && row.Error != null)
                    Console.WriteLine($"        did not start: {row.Error}");
                else if (!row.Enabled && row.Unavailable != null)
                    Console.WriteLine($"        cannot start here: {row.Unavailable}");
                else if (row.Notice is { } notice)
                    Console.WriteLine($"        {notice.Text}");
            }
            if (Registry.Removed.Count > 0)
                Console.WriteLine($"Removed from your list: {string.Join(", ", Registry.Removed.Select(entry => entry.Id))}.");
            Console.WriteLine();
            Console.WriteLine($"/mcp on|off <id> turns one on or off; /mcp add, edit, show, remove, restore and import manage them"
                + (Registry.Store?.Path is { } path ? $" (kept in {path})" : string.Empty) + $". File servers work in {McpWorkspace}.");
        }
    }
}
