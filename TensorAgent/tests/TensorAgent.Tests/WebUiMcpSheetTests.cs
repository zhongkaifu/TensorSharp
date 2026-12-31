// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.

using System.Text.Json;

namespace TensorAgent.Tests;

/// <summary>
/// The MCP sheet's adding, editing, deleting, restoring and importing, run on the real page
/// script against the routes of <c>WebUiRoutes.Mcp</c>: what each control sends, and what
/// the sheet shows of the answer.
/// </summary>
public sealed partial class WebUiPageTests
{
    // A catalog server that is off, the user's own remote server that is on, and a catalog
    // server the user removed. The menu row that opens the sheet is the real kind of button.
    private const string McpRoutes = """
        function mcpRowOf(id, extra) {
          var row = { id: id, name: id, description: '', category: 'custom', maintainer: '', license: '', homepage: '',
            catalog: false, remote: false, usesNetwork: false, usesWorkspace: false, transport: 'stdio', enabled: false,
            connected: false, tools: 0, error: null, unavailable: null, requires: [], source: 'custom', customized: false,
            editable: true };
          Object.keys(extra || {}).forEach(function (k) { row[k] = extra[k]; });
          return row;
        }
        var mcpState = { canStartLocal: true, workspace: '/data/mcp-workspace', storePath: '/data/mcp-servers.json', storeError: null,
          servers: [
            mcpRowOf('fetch', { name: 'Fetch', description: 'Read web pages', catalog: true, usesNetwork: true, source: 'catalog' }),
            mcpRowOf('docs', { name: 'Team docs', description: 'https://docs.example.com/mcp', remote: true, usesNetwork: true,
              transport: 'http', enabled: true, connected: true, tools: 3 })
          ],
          removed: [{ id: 'grep-app', name: 'Grep', description: 'Search public code' }] };
        R['/api/agent/mcp'] = function () { return mcpState; };
        var mcpNav = document.createElement('button');
        mcpNav.className = 'opt';
        mcpNav.setAttribute('data-sheet', 'mcp-sheet');
        document.getElementById('nav-sheet').appendChild(mcpNav);
        function openMcp() { mcpNav.dispatch('click'); return settle(20); }
        function mcpRow(id) {
          return document.getElementById('mcp-list').querySelectorAll('.mcp-row')
            .filter(function (row) { return row.getAttribute('data-mcp') === id; })[0];
        }
        function mcpLabels(row) {
          return row.querySelectorAll('button').map(function (b) { return b.textContent; });
        }
        function mcpCalls(path, method) {
          return __page.requests(path).filter(function (c) { return c.method === method; });
        }
        function field(id, value) { document.getElementById(id).value = value; }
        """;

    [WebJavaScriptFact]
    public void McpSheetAddsAServerFromTheFormAndReturnsToTheList()
    {
        JsonElement result = Run(McpRoutes + """
            R['/api/agent/mcp/servers/everything'] = function (call) {
              if (call.method !== 'PUT') throw new Error('Expected PUT, got ' + call.method);
              mcpState.servers.push(mcpRowOf('everything', { enabled: true, connected: true, tools: 8,
                description: 'npx -y @modelcontextprotocol/server-everything@2.4.1' }));
              return { id: 'everything', warnings: [], error: null, mcp: mcpState };
            };
            """, """
            return openMcp().then(function () {
              var list = {
                manage: __page.byId['mcp-manage'].style.display,
                fetchBadges: mcpRow('fetch').querySelectorAll('.mcp-badge').length,
                docsBadge: mcpRow('docs').querySelector('.mcp-badge').textContent,
                fetchButtons: mcpLabels(mcpRow('fetch')),
                docsButtons: mcpLabels(mcpRow('docs')),
                removedShown: __page.byId['mcp-removed'].style.display,
                removed: __page.byId['mcp-removed-list'].querySelectorAll('.mcp-row').map(function (r) { return r.getAttribute('data-mcp-removed'); }),
                fetchSwitchDisabled: mcpRow('fetch').querySelector('.mcp-toggle').disabled
              };
              __page.byId['mcp-add'].dispatch('click');
              var opened = {
                editor: __page.byId['mcp-edit-sheet'].classList.contains('on'),
                list: __page.byId['mcp-sheet'].classList.contains('on'),
                title: __page.byId['mcp-edit-title'].textContent,
                save: __page.byId['mcp-edit-save'].textContent,
                local: __page.byId['mcp-edit-kind-local'].checked,
                command: __page.byId['mcp-edit-command'].value,
                idDisabled: __page.byId['mcp-edit-id'].disabled
              };
              field('mcp-edit-id', 'bad name');
              __page.byId['mcp-edit-save'].dispatch('click');
              var refused = { error: __page.byId['mcp-edit-error'].textContent, puts: __page.requests('/api/agent/mcp/servers/bad%20name').length };
              field('mcp-edit-id', ' everything ');
              field('mcp-edit-command', 'npx');
              field('mcp-edit-args', '-y\n  @modelcontextprotocol/server-everything@2.4.1\n\n');
              field('mcp-edit-env', 'TOKEN=${env:MY_TOKEN}\nnot a pair');
              field('mcp-edit-enabled-tools', 'echo, add,');
              __page.byId['mcp-edit-save'].dispatch('click');
              return settle(20).then(function () {
                return { list: list, opened: opened, refused: refused,
                  sent: mcpCalls('/api/agent/mcp/servers/everything', 'PUT').map(function (c) { return c.body; }),
                  editorAfter: __page.byId['mcp-edit-sheet'].classList.contains('on'),
                  listAfter: __page.byId['mcp-sheet'].classList.contains('on'),
                  added: !!mcpRow('everything'),
                  addedState: mcpRow('everything').querySelector('.mcp-state').textContent };
              });
            });
            """);

        JsonElement list = result.GetProperty("list");
        Assert.Equal("", list.GetProperty("manage").GetString());
        Assert.Equal(0, list.GetProperty("fetchBadges").GetInt32());
        Assert.Equal("yours", list.GetProperty("docsBadge").GetString());
        Assert.Equal(new[] { "Edit", "Remove" }, list.GetProperty("fetchButtons").EnumerateArray().Select(e => e.GetString()));
        Assert.Equal(new[] { "Edit", "Delete" }, list.GetProperty("docsButtons").EnumerateArray().Select(e => e.GetString()));
        Assert.Equal("", list.GetProperty("removedShown").GetString());
        Assert.Equal(new[] { "grep-app" }, list.GetProperty("removed").EnumerateArray().Select(e => e.GetString()));
        Assert.False(list.GetProperty("fetchSwitchDisabled").GetBoolean());

        JsonElement opened = result.GetProperty("opened");
        Assert.True(opened.GetProperty("editor").GetBoolean());
        Assert.False(opened.GetProperty("list").GetBoolean());
        Assert.Equal("Add an MCP server", opened.GetProperty("title").GetString());
        Assert.Equal("Save and start", opened.GetProperty("save").GetString());
        Assert.True(opened.GetProperty("local").GetBoolean());
        Assert.Equal("npx", opened.GetProperty("command").GetString());
        Assert.False(opened.GetProperty("idDisabled").GetBoolean());

        Assert.StartsWith("Give it a name", result.GetProperty("refused").GetProperty("error").GetString(), StringComparison.Ordinal);
        Assert.Equal(0, result.GetProperty("refused").GetProperty("puts").GetInt32());

        JsonElement sent = Assert.Single(result.GetProperty("sent").EnumerateArray());
        JsonElement server = sent.GetProperty("server");
        Assert.Equal("npx", server.GetProperty("command").GetString());
        Assert.Equal(new[] { "-y", "@modelcontextprotocol/server-everything@2.4.1" },
            server.GetProperty("args").EnumerateArray().Select(e => e.GetString()));
        Assert.Equal("${env:MY_TOKEN}", server.GetProperty("env").GetProperty("TOKEN").GetString());
        Assert.Single(server.GetProperty("env").EnumerateObject());
        Assert.Equal(new[] { "echo", "add" }, server.GetProperty("enabledTools").EnumerateArray().Select(e => e.GetString()));
        Assert.False(server.TryGetProperty("url", out _));
        Assert.Equal(JsonValueKind.Null, sent.GetProperty("name").ValueKind);
        Assert.Equal(JsonValueKind.Null, sent.GetProperty("description").ValueKind);

        Assert.False(result.GetProperty("editorAfter").GetBoolean());
        Assert.True(result.GetProperty("listAfter").GetBoolean());
        Assert.True(result.GetProperty("added").GetBoolean());
        Assert.Equal("On: 8 tools", result.GetProperty("addedState").GetString());
    }

    [WebJavaScriptFact]
    public void McpEditorKeepsKeysTheFormDoesNotShowAndWaitsTheRowWhileSaving()
    {
        JsonElement result = Run(McpRoutes + """
            var finishSave = null;
            R['/api/agent/mcp/servers/docs'] = function (call) {
              if (call.method === 'GET') return { id: 'docs', name: 'Team docs', description: 'https://docs.example.com/mcp',
                source: 'custom', customized: false,
                server: { url: 'https://docs.example.com/mcp', headers: { Authorization: 'Bearer ${env:DOCS_TOKEN}' }, toolTimeoutSec: 90 } };
              if (call.method !== 'PUT') throw new Error('Expected PUT, got ' + call.method);
              return new Promise(function (resolve) { finishSave = function () {
                resolve({ id: 'docs', warnings: ['docs.color'], error: 'HTTP 401 from the server', mcp: mcpState });
              }; });
            };
            """, """
            return openMcp().then(function () {
              mcpRow('docs').querySelector('.mcp-edit').dispatch('click');
              return settle(20);
            }).then(function () {
              var form = {
                title: __page.byId['mcp-edit-title'].textContent,
                id: __page.byId['mcp-edit-id'].value,
                idDisabled: __page.byId['mcp-edit-id'].disabled,
                remote: __page.byId['mcp-edit-kind-remote'].checked,
                url: __page.byId['mcp-edit-url'].value,
                headers: __page.byId['mcp-edit-headers'].value,
                name: __page.byId['mcp-edit-name'].value,
                description: __page.byId['mcp-edit-desc'].value,
                save: __page.byId['mcp-edit-save'].textContent
              };
              // The whole object as text, edited there, and back to the form.
              __page.byId['mcp-edit-json-toggle'].dispatch('click');
              var asJson = JSON.parse(__page.byId['mcp-edit-json'].value);
              var toggleLabel = __page.byId['mcp-edit-json-toggle'].textContent;
              asJson.url = 'https://docs.example.com/v2/mcp';
              __page.byId['mcp-edit-json'].value = JSON.stringify(asJson);
              __page.byId['mcp-edit-json-toggle'].dispatch('click');
              var back = { url: __page.byId['mcp-edit-url'].value, fields: __page.byId['mcp-edit-fields'].style.display };
              field('mcp-edit-disabled-tools', 'delete_page');
              __page.byId['mcp-edit-save'].dispatch('click');
              return settle(10).then(function () {
                var row = mcpRow('docs');
                var waiting = {
                  state: row.querySelector('.mcp-state').textContent,
                  buttons: row.querySelectorAll('button').map(function (b) { return b.disabled; }),
                  toggle: row.querySelector('.mcp-toggle').disabled,
                  save: __page.byId['mcp-edit-save'].disabled,
                  status: __page.byId['mcp-edit-status'].textContent
                };
                finishSave();
                return settle(20).then(function () {
                  return { form: form, asJson: asJson, toggleLabel: toggleLabel, back: back, waiting: waiting,
                    sent: mcpCalls('/api/agent/mcp/servers/docs', 'PUT').map(function (c) { return c.body; }),
                    editorAfter: __page.byId['mcp-edit-sheet'].classList.contains('on'),
                    notes: __page.byId['mcp-edit-error'].textContent,
                    saveAfter: __page.byId['mcp-edit-save'].disabled,
                    rowAfter: mcpRow('docs').querySelectorAll('button').map(function (b) { return b.disabled; }) };
                });
              });
            });
            """);

        JsonElement form = result.GetProperty("form");
        Assert.Equal("Edit Team docs", form.GetProperty("title").GetString());
        Assert.Equal("docs", form.GetProperty("id").GetString());
        Assert.True(form.GetProperty("idDisabled").GetBoolean());
        Assert.True(form.GetProperty("remote").GetBoolean());
        Assert.Equal("https://docs.example.com/mcp", form.GetProperty("url").GetString());
        Assert.Equal("Authorization: Bearer ${env:DOCS_TOKEN}", form.GetProperty("headers").GetString());
        Assert.Equal("Team docs", form.GetProperty("name").GetString());
        // The description is the host's default for it (its URL), so the field stays empty.
        Assert.Equal("", form.GetProperty("description").GetString());
        Assert.Equal("Save and start", form.GetProperty("save").GetString());

        Assert.Equal(90, result.GetProperty("asJson").GetProperty("toolTimeoutSec").GetInt32());
        Assert.Equal("Back to the form", result.GetProperty("toggleLabel").GetString());
        Assert.Equal("https://docs.example.com/v2/mcp", result.GetProperty("back").GetProperty("url").GetString());
        Assert.Equal("", result.GetProperty("back").GetProperty("fields").GetString());

        JsonElement waiting = result.GetProperty("waiting");
        Assert.Equal("Saving…", waiting.GetProperty("state").GetString());
        Assert.All(waiting.GetProperty("buttons").EnumerateArray(), b => Assert.True(b.GetBoolean()));
        Assert.True(waiting.GetProperty("toggle").GetBoolean());
        Assert.True(waiting.GetProperty("save").GetBoolean());
        Assert.StartsWith("Saving and starting", waiting.GetProperty("status").GetString(), StringComparison.Ordinal);

        JsonElement sent = Assert.Single(result.GetProperty("sent").EnumerateArray());
        JsonElement server = sent.GetProperty("server");
        Assert.Equal("https://docs.example.com/v2/mcp", server.GetProperty("url").GetString());
        Assert.Equal("Bearer ${env:DOCS_TOKEN}", server.GetProperty("headers").GetProperty("Authorization").GetString());
        Assert.Equal(90, server.GetProperty("toolTimeoutSec").GetInt32());
        Assert.Equal(new[] { "delete_page" }, server.GetProperty("disabledTools").EnumerateArray().Select(e => e.GetString()));
        Assert.False(server.TryGetProperty("command", out _));
        Assert.Equal("Team docs", sent.GetProperty("name").GetString());
        Assert.Equal(JsonValueKind.Null, sent.GetProperty("description").ValueKind);

        // Saved with notes: the editor stays, says what happened, and the row is usable again.
        Assert.True(result.GetProperty("editorAfter").GetBoolean());
        string notes = result.GetProperty("notes").GetString()!;
        Assert.Contains("Ignored keys: docs.color", notes, StringComparison.Ordinal);
        Assert.Contains("Saved, but it did not start: HTTP 401 from the server", notes, StringComparison.Ordinal);
        Assert.False(result.GetProperty("saveAfter").GetBoolean());
        Assert.All(result.GetProperty("rowAfter").EnumerateArray(), b => Assert.False(b.GetBoolean()));
    }

    [WebJavaScriptFact]
    public void McpDeleteAsksFirstAndARemovedCatalogServerCanBeRestored()
    {
        JsonElement result = Run(McpRoutes + """
            R['/api/agent/mcp/servers/fetch'] = function (call) {
              if (call.method !== 'DELETE') throw new Error('Expected DELETE, got ' + call.method);
              mcpState.servers = mcpState.servers.filter(function (s) { return s.id !== 'fetch'; });
              mcpState.removed.push({ id: 'fetch', name: 'Fetch', description: 'Read web pages' });
              return mcpState;
            };
            R['/api/agent/mcp/servers/fetch/restore'] = function (call) {
              if (call.method !== 'POST') throw new Error('Expected POST, got ' + call.method);
              mcpState.removed = mcpState.removed.filter(function (s) { return s.id !== 'fetch'; });
              mcpState.servers.unshift(mcpRowOf('fetch', { name: 'Fetch', description: 'Read web pages', catalog: true, source: 'catalog' }));
              return mcpState;
            };
            """, """
            return openMcp().then(function () {
              // A custom server is deleted; the question says so.
              mcpRow('docs').querySelector('.mcp-delete').dispatch('click');
              var docsQuestion = mcpRow('docs').querySelector('.mcp-confirm').textContent;
              mcpRow('docs').querySelector('.mcp-no').dispatch('click');
              var docsCancelled = !mcpRow('docs').querySelector('.mcp-confirm');
              // A catalog server only leaves the list.
              mcpRow('fetch').querySelector('.mcp-delete').dispatch('click');
              var fetchQuestion = mcpRow('fetch').querySelector('.mcp-confirm').textContent;
              var beforeConfirm = __page.requests('/api/agent/mcp/servers/fetch').length;
              mcpRow('fetch').querySelector('.mcp-yes').dispatch('click');
              return settle(20).then(function () {
                var removedRows = __page.byId['mcp-removed-list'].querySelectorAll('.mcp-row');
                var restore = removedRows.filter(function (r) { return r.getAttribute('data-mcp-removed') === 'fetch'; })[0];
                var afterDelete = { listed: !!mcpRow('fetch'), removed: removedRows.map(function (r) { return r.getAttribute('data-mcp-removed'); }),
                  restoreLabel: restore.querySelector('.mcp-restore').getAttribute('aria-label') };
                restore.querySelector('.mcp-restore').dispatch('click');
                return settle(20).then(function () {
                  return { docsQuestion: docsQuestion, docsCancelled: docsCancelled, fetchQuestion: fetchQuestion,
                    beforeConfirm: beforeConfirm, deletes: mcpCalls('/api/agent/mcp/servers/fetch', 'DELETE').length,
                    docsDeletes: __page.requests('/api/agent/mcp/servers/docs').length,
                    afterDelete: afterDelete, restores: mcpCalls('/api/agent/mcp/servers/fetch/restore', 'POST').length,
                    listedAgain: !!mcpRow('fetch') };
                });
              });
            });
            """);

        Assert.Equal("Delete Team docs? It stops, and its settings are deleted.", result.GetProperty("docsQuestion").GetString());
        Assert.True(result.GetProperty("docsCancelled").GetBoolean());
        Assert.Equal(0, result.GetProperty("docsDeletes").GetInt32());
        Assert.Equal("Take Fetch off the list? It stops; you can restore it later.", result.GetProperty("fetchQuestion").GetString());
        Assert.Equal(0, result.GetProperty("beforeConfirm").GetInt32());
        Assert.Equal(1, result.GetProperty("deletes").GetInt32());
        JsonElement afterDelete = result.GetProperty("afterDelete");
        Assert.False(afterDelete.GetProperty("listed").GetBoolean());
        Assert.Equal(new[] { "grep-app", "fetch" }, afterDelete.GetProperty("removed").EnumerateArray().Select(e => e.GetString()));
        Assert.Equal("Restore Fetch", afterDelete.GetProperty("restoreLabel").GetString());
        Assert.Equal(1, result.GetProperty("restores").GetInt32());
        Assert.True(result.GetProperty("listedAgain").GetBoolean());
    }

    [WebJavaScriptFact]
    public void McpImportSendsTheDocumentAndShowsWhatDidNotStart()
    {
        JsonElement result = Run(McpRoutes + """
            R['/api/agent/mcp/servers'] = function (call) {
              if (call.method !== 'POST') throw new Error('Expected POST, got ' + call.method);
              mcpState.servers.push(mcpRowOf('memory', { enabled: true, connected: true, tools: 9 }));
              mcpState.servers.push(mcpRowOf('broken', { enabled: true, error: 'command not found' }));
              return { results: [{ id: 'memory', warnings: [], error: null }, { id: 'broken', warnings: [], error: 'command not found' }],
                mcp: mcpState };
            };
            """, """
            return openMcp().then(function () {
              __page.byId['mcp-import'].dispatch('click');
              var opened = { title: __page.byId['mcp-edit-title'].textContent, save: __page.byId['mcp-edit-save'].textContent,
                names: __page.byId['mcp-edit-names'].style.display, json: __page.byId['mcp-edit-json-field'].style.display,
                template: JSON.parse(__page.byId['mcp-edit-json'].value) };
              field('mcp-edit-json', JSON.stringify({ mcpServers: {
                memory: { command: 'npx', args: ['-y', '@modelcontextprotocol/server-memory'] },
                broken: { command: 'no-such-program' } } }));
              __page.byId['mcp-edit-save'].dispatch('click');
              var waiting = mcpRow('docs') && __page.byId['mcp-edit-save'].disabled;
              return settle(20).then(function () {
                return { opened: opened, waiting: waiting,
                  sent: mcpCalls('/api/agent/mcp/servers', 'POST').map(function (c) { return c.body; }),
                  error: __page.byId['mcp-edit-error'].textContent,
                  editor: __page.byId['mcp-edit-sheet'].classList.contains('on'),
                  imported: !!mcpRow('memory') && !!mcpRow('broken') };
              });
            });
            """);

        JsonElement opened = result.GetProperty("opened");
        Assert.Equal("Import MCP servers", opened.GetProperty("title").GetString());
        Assert.Equal("Import", opened.GetProperty("save").GetString());
        Assert.Equal("none", opened.GetProperty("names").GetString());
        Assert.Equal("", opened.GetProperty("json").GetString());
        Assert.Equal(JsonValueKind.Object, opened.GetProperty("template").GetProperty("mcpServers").ValueKind);
        Assert.True(result.GetProperty("waiting").GetBoolean());
        JsonElement sent = Assert.Single(result.GetProperty("sent").EnumerateArray());
        Assert.Equal("npx", sent.GetProperty("mcpServers").GetProperty("memory").GetProperty("command").GetString());
        Assert.Equal("Imported, with problems:\nbroken: command not found", result.GetProperty("error").GetString());
        Assert.True(result.GetProperty("editor").GetBoolean());
        Assert.True(result.GetProperty("imported").GetBoolean());
    }

    [WebJavaScriptFact]
    public void McpSheetOffersOnlyTheSwitchesWhenTheServersFileCannotBeRead()
    {
        JsonElement result = Run(McpRoutes + """
            mcpState.storeError = "'/data/mcp-servers.json' could not be read (bad JSON); fix or delete it to change your MCP servers";
            mcpState.removed = [];
            mcpState.servers.forEach(function (s) { s.editable = false; });
            """, """
            return openMcp().then(function () {
              return { manage: __page.byId['mcp-manage'].style.display,
                stored: __page.byId['mcp-store-error'].textContent, storedShown: __page.byId['mcp-store-error'].style.display,
                actions: document.getElementById('mcp-list').querySelectorAll('.mcp-actions').length,
                switches: document.getElementById('mcp-list').querySelectorAll('.mcp-toggle').length,
                removed: __page.byId['mcp-removed'].style.display };
            });
            """);

        Assert.Equal("none", result.GetProperty("manage").GetString());
        Assert.StartsWith("Adding and changing servers is off: '/data/mcp-servers.json' could not be read",
            result.GetProperty("stored").GetString(), StringComparison.Ordinal);
        Assert.Equal("", result.GetProperty("storedShown").GetString());
        Assert.Equal(0, result.GetProperty("actions").GetInt32());
        Assert.Equal(2, result.GetProperty("switches").GetInt32());
        Assert.Equal("none", result.GetProperty("removed").GetString());
    }

    [WebJavaScriptFact]
    public void McpEditorOnAPhoneStartsWithARemoteServerAndSaysWhyALocalOneWillNotStart()
    {
        JsonElement result = Run(McpRoutes + """
            mcpState.canStartLocal = false;
            """, """
            return openMcp().then(function () {
              __page.byId['mcp-add'].dispatch('click');
              var first = { remote: __page.byId['mcp-edit-kind-remote'].checked,
                note: __page.byId['mcp-edit-phone'].style.display, remoteFields: __page.byId['mcp-edit-remote'].style.display };
              __page.byId['mcp-edit-kind-remote'].checked = false;
              __page.byId['mcp-edit-kind-local'].checked = true;
              __page.byId['mcp-edit-kind-local'].dispatch('change');
              return { first: first, note: __page.byId['mcp-edit-phone'].style.display,
                localFields: __page.byId['mcp-edit-local'].style.display };
            });
            """);

        Assert.True(result.GetProperty("first").GetProperty("remote").GetBoolean());
        Assert.Equal("none", result.GetProperty("first").GetProperty("note").GetString());
        Assert.Equal("", result.GetProperty("first").GetProperty("remoteFields").GetString());
        Assert.Equal("", result.GetProperty("note").GetString());
        Assert.Equal("", result.GetProperty("localFields").GetString());
    }

    // The catalog's server that is part of the app.
    private const string McpComputer = """
        mcpState.servers = [mcpRowOf('computer', { name: 'Computer', catalog: true, source: 'catalog', transport: 'builtin' })];
        """;

    [WebJavaScriptFact]
    public void McpSheetSaysWhatTheUserStillHasToAllowUntilItIsAllowed()
    {
        JsonElement result = Run(McpRoutes + McpComputer + """
            // The page looks again every two seconds; here at once.
            var realTimeout = setTimeout;
            setTimeout = function (f, ms) { return realTimeout(f, ms === 2000 ? 30 : ms); };
            R['/api/agent/mcp/computer'] = function (call) {
              var row = mcpState.servers[0];
              row.enabled = row.connected = call.body.enabled;
              row.tools = 10;
              row.notice = { text: 'In English.', page: 'protection-override', program: 'TensorAgent' };
              return mcpState;
            };
            function notice() {
              var line = mcpRow('computer').querySelector('.mcp-notice');
              return line ? line.textContent : null;
            }
            """, """
            var seen = {};
            return openMcp().then(function () {
              seen.where = mcpRow('computer').querySelector('.mcp-where').textContent;
              seen.off = notice();
              var box = mcpRow('computer').querySelector('.mcp-toggle');
              box.checked = true;
              box.dispatch('change');
              return settle(10);
            }).then(function () {
              seen.state = mcpRow('computer').querySelector('.mcp-state').textContent;
              seen.apps = notice();
              mcpState = JSON.parse(JSON.stringify(mcpState));
              mcpState.servers[0].notice.page = 'screen-audio-recording';
              return settle(60);
            }).then(function () {
              seen.pictures = notice();
              mcpState.servers[0].notice.page = 'a page of a later system';
              return settle(60);
            }).then(function () {
              seen.unknown = notice();
              mcpState.servers[0].notice = null;
              return settle(60);
            }).then(function () {
              seen.allowed = notice();
              var reads = mcpCalls('/api/agent/mcp', 'GET').length;
              return settle(100).then(function () {
                seen.moreReads = mcpCalls('/api/agent/mcp', 'GET').length - reads;
                return seen;
              });
            });
            """);

        Assert.Equal("Part of this app", result.GetProperty("where").GetString());
        Assert.Equal(JsonValueKind.Null, result.GetProperty("off").ValueKind);
        Assert.Equal("On: 10 tools", result.GetProperty("state").GetString());
        Assert.StartsWith("macOS does not let TensorAgent use other apps yet. Allow it in System Settings › Privacy & Security › System & App Protection Override: ",
            result.GetProperty("apps").GetString(), StringComparison.Ordinal);
        Assert.StartsWith("macOS does not let TensorAgent take pictures of the screen yet. Switch it on in System Settings › Privacy & Security › Screen & System Audio Recording; ",
            result.GetProperty("pictures").GetString(), StringComparison.Ordinal);
        Assert.Equal("In English.", result.GetProperty("unknown").GetString());
        Assert.Equal(JsonValueKind.Null, result.GetProperty("allowed").ValueKind);
        Assert.Equal(0, result.GetProperty("moreReads").GetInt32());
    }

    [WebJavaScriptFact]
    public void McpEditorOfTheAppsOwnServerOffersOnlyItsTools()
    {
        JsonElement result = Run(McpRoutes + McpComputer + """
            R['/api/agent/mcp/servers/computer'] = function (call) {
              return call.method === 'GET'
                ? { id: 'computer', name: 'Computer', description: '', source: 'catalog', customized: false, server: { builtin: 'computer' } }
                : { id: 'computer', warnings: [], error: null, mcp: mcpState };
            };
            """, """
            return openMcp().then(function () {
              mcpRow('computer').querySelector('.mcp-edit').dispatch('click');
              return settle(20);
            }).then(function () {
              var shown = ['builtin', 'kinds', 'local', 'remote', 'phone'].map(function (part) {
                return __page.byId['mcp-edit-' + part].style.display;
              });
              field('mcp-edit-disabled-tools', 'type, press_key');
              __page.byId['mcp-edit-save'].dispatch('click');
              return settle(20).then(function () {
                return { shown: shown, sent: mcpCalls('/api/agent/mcp/servers/computer', 'PUT').map(function (c) { return c.body.server; }) };
              });
            });
            """);

        Assert.Equal(new[] { "", "none", "none", "none", "none" }, result.GetProperty("shown").EnumerateArray().Select(e => e.GetString()));
        JsonElement server = Assert.Single(result.GetProperty("sent").EnumerateArray());
        Assert.Equal("{\"builtin\":\"computer\",\"disabledTools\":[\"type\",\"press_key\"]}", server.GetRawText());
    }

    [WebJavaScriptFact]
    public void McpSheetOnAPhoneSaysThatOnlyAComputerLetsAnAppUseOthers()
    {
        JsonElement result = Run(McpRoutes + McpComputer + """
            mcpState.canStartLocal = false;
            mcpState.servers[0].unavailable = 'this device does not let an app use other apps';
            """, """
            return openMcp().then(function () {
              return { state: mcpRow('computer').querySelector('.mcp-state').textContent,
                disabled: mcpRow('computer').querySelector('.mcp-toggle').disabled };
            });
            """);

        Assert.Equal("Only on a computer: here an app cannot use other apps", result.GetProperty("state").GetString());
        Assert.True(result.GetProperty("disabled").GetBoolean());
    }
}
