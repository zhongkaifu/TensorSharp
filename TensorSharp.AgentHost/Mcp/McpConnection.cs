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
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Extensions.Logging;

namespace TensorSharp.AgentHost.Mcp
{
    /// <summary>A JSON-RPC error an MCP server answered, or a failure of the connection to it.</summary>
    public sealed class McpException : Exception
    {
        public McpException(string message, int? code = null, Exception? inner = null)
            : base(message, inner) => Code = code;

        /// <summary>The JSON-RPC error code, when the server sent one.</summary>
        public int? Code { get; }
    }

    /// <summary>
    /// One JSON-RPC 2.0 session with an MCP server. Requests may overlap; each waits for the answer
    /// with its own id. A request the server makes of the client is answered here: <c>ping</c>, and
    /// "method not found" for the rest (this host offers no sampling, roots or elicitation).
    /// </summary>
    internal abstract class McpConnection : IAsyncDisposable
    {
        private long _nextId;

        protected McpConnection(string serverName, ILogger? logger)
        {
            ServerName = serverName;
            Logger = logger;
        }

        protected string ServerName { get; }

        protected ILogger? Logger { get; }

        /// <summary>The protocol version both sides agreed in <c>initialize</c>; null before it.</summary>
        public string? ProtocolVersion { get; set; }

        /// <summary>A notification from the server: its method and its params (undefined when it has none).</summary>
        public event Action<string, JsonElement>? Notified;

        /// <summary>False once the server can no longer be reached (a stdio process that exited).</summary>
        public abstract bool IsAlive { get; }

        /// <summary>
        /// Send a request and return its <c>result</c>. <paramref name="onId"/> learns the request's id
        /// as it is sent, so a caller that gives up can tell the server which request to cancel.
        /// </summary>
        public Task<JsonElement> RequestAsync(
            string method, JsonNode? parameters, CancellationToken cancellationToken, Action<long>? onId = null)
        {
            long id = Interlocked.Increment(ref _nextId);
            onId?.Invoke(id);
            var message = new JsonObject
            {
                ["jsonrpc"] = "2.0",
                ["id"] = id,
                ["method"] = method,
            };
            if (parameters != null)
                message["params"] = parameters;
            return SendRequestAsync(id, message.ToJsonString(), cancellationToken);
        }

        /// <summary>Send a notification, which has no answer.</summary>
        public Task NotifyAsync(string method, JsonNode? parameters, CancellationToken cancellationToken)
        {
            var message = new JsonObject
            {
                ["jsonrpc"] = "2.0",
                ["method"] = method,
            };
            if (parameters != null)
                message["params"] = parameters;
            return SendNotificationAsync(message.ToJsonString(), cancellationToken);
        }

        protected abstract Task<JsonElement> SendRequestAsync(long id, string json, CancellationToken cancellationToken);

        protected abstract Task SendNotificationAsync(string json, CancellationToken cancellationToken);

        public abstract ValueTask DisposeAsync();

        /// <summary>The result of a response message, or the error it carries as an exception.</summary>
        protected static JsonElement ResultOf(JsonElement response)
        {
            if (response.TryGetProperty("error", out JsonElement error) && error.ValueKind == JsonValueKind.Object)
            {
                int? code = error.TryGetProperty("code", out JsonElement c) && c.TryGetInt32(out int parsed) ? parsed : null;
                string text = error.TryGetProperty("message", out JsonElement m) && m.ValueKind == JsonValueKind.String
                    ? m.GetString() ?? "error"
                    : "error";
                throw new McpException(text, code);
            }
            return response.TryGetProperty("result", out JsonElement result) ? result.Clone() : default;
        }

        /// <summary>The numeric id of a response, or null for anything else.</summary>
        protected static long? ResponseId(JsonElement message)
        {
            if (message.ValueKind != JsonValueKind.Object || message.TryGetProperty("method", out _))
                return null;
            if (!message.TryGetProperty("id", out JsonElement id))
                return null;
            if (id.ValueKind == JsonValueKind.Number && id.TryGetInt64(out long number))
                return number;
            if (id.ValueKind == JsonValueKind.String && long.TryParse(id.GetString(), out long text))
                return text;
            return null;
        }

        /// <summary>
        /// The answer to a request the server sent (null for a message that is not one), after raising
        /// <see cref="Notified"/> for a notification.
        /// </summary>
        protected string? HandleServerMessage(JsonElement message)
        {
            if (message.ValueKind != JsonValueKind.Object
                || !message.TryGetProperty("method", out JsonElement methodElement)
                || methodElement.ValueKind != JsonValueKind.String)
                return null;
            string method = methodElement.GetString() ?? string.Empty;
            JsonElement parameters = message.TryGetProperty("params", out JsonElement p) ? p.Clone() : default;
            if (!message.TryGetProperty("id", out JsonElement id))
            {
                try
                {
                    Notified?.Invoke(method, parameters);
                }
                catch (Exception ex)
                {
                    Logger?.LogDebug(ex, "mcp.notification-handler-failed server={Server} method={Method}", ServerName, method);
                }
                return null;
            }

            var answer = new JsonObject { ["jsonrpc"] = "2.0", ["id"] = JsonNode.Parse(id.GetRawText()) };
            if (method == "ping")
                answer["result"] = new JsonObject();
            else
                answer["error"] = new JsonObject
                {
                    ["code"] = -32601,
                    ["message"] = "Method not found: this client does not offer " + method,
                };
            return answer.ToJsonString();
        }
    }

    /// <summary>
    /// MCP's stdio transport: the server is a child process; each message is one line of JSON on its
    /// stdin or stdout, and its stderr is a log.
    /// </summary>
    internal sealed class McpStdioConnection : McpConnection
    {
        private const int StderrLinesKept = 20;

        private readonly Process _process;
        private readonly StreamWriter _stdin;
        private readonly SemaphoreSlim _writeGate = new(1, 1);
        private readonly ConcurrentDictionary<long, TaskCompletionSource<JsonElement>> _pending = new();
        private readonly Queue<string> _stderrTail = new();
        private readonly Task _stdoutReader;
        private readonly Task _stderrReader;
        private volatile bool _closed;

        private McpStdioConnection(string serverName, Process process, ILogger? logger)
            : base(serverName, logger)
        {
            _process = process;
            _stdin = process.StandardInput;
            _stdin.AutoFlush = false;
            // stderr first: the stdout reader waits on it for the tail when the process ends.
            _stderrReader = Task.Run(ReadStderrAsync);
            _stdoutReader = Task.Run(ReadStdoutAsync);
        }

        public override bool IsAlive => !_closed;

        /// <summary>
        /// The host's variables every stdio server inherits: Codex's list (<c>DEFAULT_ENV_VARS</c>; on Windows,
        /// <c>WINDOWS_CORE_ENV_VARS</c>) and the certificate bundles its network proxy passes on
        /// (<c>CUSTOM_CA_ENV_KEYS</c>). Others come only through the config's <c>envVars</c> or <c>env</c>.
        /// </summary>
        public static readonly IReadOnlyList<string> InheritedVariables = (OperatingSystem.IsWindows()
            ? new[]
            {
                "PATH", "PATHEXT", "SHELL", "COMSPEC", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE",
                "USERNAME", "USERDOMAIN", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
                "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "PROGRAMDATA",
                "LOCALAPPDATA", "APPDATA", "TEMP", "TMP", "TMPDIR", "POWERSHELL", "PWSH",
            }
            : new[]
            {
                "HOME", "LOGNAME", "PATH", "SHELL", "USER", "__CF_USER_TEXT_ENCODING", "LANG", "LC_ALL",
                "TERM", "TMPDIR", "TZ",
            })
            .Concat(new[]
            {
                "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS", "GIT_SSL_CAINFO",
                "CARGO_HTTP_CAINFO", "PIP_CERT", "BUNDLE_SSL_CA_CERT", "npm_config_cafile", "NPM_CONFIG_CAFILE",
            })
            .ToArray();

        /// <summary>
        /// A stdio server's environment, Codex's rule: the variables of <paramref name="host"/> a program needs
        /// to run (<see cref="InheritedVariables"/>) and those the config's <c>envVars</c> names, then what its
        /// <c>env</c> sets. Never the rest of the host's environment (HF_TOKEN, API keys).
        /// </summary>
        internal static Dictionary<string, string> ServerEnvironment(IEnumerable<KeyValuePair<string, string?>> host,
            McpServerConfig config)
        {
            StringComparer names = OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;
            var available = new Dictionary<string, string>(names);
            foreach ((string key, string? value) in host)
            {
                if (value != null)
                    available[key] = value;
            }
            var result = new Dictionary<string, string>(names);
            foreach (string name in InheritedVariables.Concat(config.EnvVars))
            {
                if (available.TryGetValue(name, out string? value))
                    result[name] = value;
            }
            foreach ((string key, string value) in config.Env)
                result[key] = value;
            return result;
        }

        /// <summary>Start the server's process.</summary>
        /// <exception cref="McpException">It could not be started.</exception>
        public static McpStdioConnection Start(McpServerConfig config, ILogger? logger)
        {
            var start = new ProcessStartInfo
            {
                FileName = ResolveCommand(config.Command!, config.Env),
                UseShellExecute = false,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = new UTF8Encoding(false),
                StandardErrorEncoding = new UTF8Encoding(false),
                // No byte-order mark: the first line a server reads must be JSON.
                StandardInputEncoding = new UTF8Encoding(false),
                CreateNoWindow = true,
            };
            foreach (string arg in config.Args)
                start.ArgumentList.Add(arg);
            IDictionary<string, string?> environment = start.Environment;
            Dictionary<string, string> server = ServerEnvironment(environment, config);
            environment.Clear();
            foreach ((string key, string value) in server)
                environment[key] = value;
            if (config.Cwd != null)
                start.WorkingDirectory = config.Cwd;

            Process process;
            try
            {
                process = Process.Start(start)
                    ?? throw new McpException($"'{config.Command}' did not start.");
            }
            catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException or IOException)
            {
                throw new McpException($"'{config.Command}' could not be started: {ex.Message}", inner: ex);
            }
            return new McpStdioConnection(config.Name, process, logger);
        }

        /// <summary>
        /// The program to run. On Windows a bare name such as <c>npx</c> is a <c>.cmd</c> script that
        /// <see cref="Process"/> does not find on its own, so the PATH is searched with PATHEXT.
        /// </summary>
        internal static string ResolveCommand(string command, IReadOnlyDictionary<string, string> env)
        {
            if (!OperatingSystem.IsWindows() || Path.IsPathRooted(command) || Path.HasExtension(command)
                || command.Contains(Path.DirectorySeparatorChar) || command.Contains(Path.AltDirectorySeparatorChar))
                return command;
            string? path = env.TryGetValue("PATH", out string? configured) ? configured : Environment.GetEnvironmentVariable("PATH");
            string[] extensions = (Environment.GetEnvironmentVariable("PATHEXT") ?? ".COM;.EXE;.BAT;.CMD")
                .Split(';', StringSplitOptions.RemoveEmptyEntries);
            foreach (string directory in (path ?? string.Empty).Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                foreach (string extension in extensions)
                {
                    string candidate = Path.Combine(directory.Trim('"'), command + extension);
                    if (File.Exists(candidate))
                        return candidate;
                }
            }
            return command;
        }

        /// <summary>The last lines the server wrote to stderr, for an error message.</summary>
        public string StderrTail()
        {
            lock (_stderrTail)
                return string.Join("\n", _stderrTail);
        }

        protected override async Task<JsonElement> SendRequestAsync(long id, string json, CancellationToken cancellationToken)
        {
            var answer = new TaskCompletionSource<JsonElement>(TaskCreationOptions.RunContinuationsAsynchronously);
            _pending[id] = answer;
            try
            {
                if (_closed)
                    throw Closed();
                await WriteLineAsync(json, cancellationToken).ConfigureAwait(false);
                using (cancellationToken.Register(() => answer.TrySetCanceled(cancellationToken)))
                    return ResultOf(await answer.Task.ConfigureAwait(false));
            }
            finally
            {
                _pending.TryRemove(id, out _);
            }
        }

        protected override Task SendNotificationAsync(string json, CancellationToken cancellationToken) =>
            _closed ? Task.FromException(Closed()) : WriteLineAsync(json, cancellationToken);

        private async Task WriteLineAsync(string json, CancellationToken cancellationToken)
        {
            await _writeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                await _stdin.WriteAsync(json.AsMemory(), cancellationToken).ConfigureAwait(false);
                await _stdin.WriteAsync("\n".AsMemory(), cancellationToken).ConfigureAwait(false);
                await _stdin.FlushAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (IOException ex)
            {
                throw new McpException($"the server's stdin is closed: {ex.Message}", inner: ex);
            }
            finally
            {
                _writeGate.Release();
            }
        }

        private McpException Closed()
        {
            string tail = StderrTail();
            string exit = _process.HasExited ? $" (exit code {_process.ExitCode})" : string.Empty;
            return new McpException($"the server process ended{exit}"
                + (tail.Length > 0 ? ". Its last stderr lines:\n" + tail : "."));
        }

        private async Task ReadStdoutAsync()
        {
            try
            {
                while (await _process.StandardOutput.ReadLineAsync().ConfigureAwait(false) is { } line)
                {
                    if (string.IsNullOrWhiteSpace(line))
                        continue;
                    JsonDocument doc;
                    try
                    {
                        doc = JsonDocument.Parse(line);
                    }
                    catch (JsonException)
                    {
                        // A server that logs to stdout breaks the protocol for itself only; keep reading.
                        Logger?.LogDebug("mcp.stdout-not-json server={Server} line={Line}", ServerName, Truncate(line));
                        continue;
                    }
                    using (doc)
                        await DispatchAsync(doc.RootElement).ConfigureAwait(false);
                }
            }
            catch (Exception ex) when (ex is IOException or ObjectDisposedException or InvalidOperationException)
            {
                Logger?.LogDebug(ex, "mcp.stdout-closed server={Server}", ServerName);
            }
            finally
            {
                try
                {
                    await _stderrReader.WaitAsync(TimeSpan.FromSeconds(1)).ConfigureAwait(false);
                }
                catch (Exception)
                {
                    // The tail is best effort.
                }
                _closed = true;
                McpException closed = Closed();
                foreach (TaskCompletionSource<JsonElement> pending in _pending.Values)
                    pending.TrySetException(closed);
            }
        }

        private async Task DispatchAsync(JsonElement message)
        {
            if (message.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement item in message.EnumerateArray())
                    await DispatchAsync(item).ConfigureAwait(false);
                return;
            }
            if (ResponseId(message) is long id)
            {
                if (_pending.TryGetValue(id, out TaskCompletionSource<JsonElement>? answer))
                    answer.TrySetResult(message.Clone());
                return;
            }
            if (HandleServerMessage(message) is { } reply)
            {
                try
                {
                    await WriteLineAsync(reply, CancellationToken.None).ConfigureAwait(false);
                }
                catch (McpException ex)
                {
                    Logger?.LogDebug(ex, "mcp.reply-failed server={Server}", ServerName);
                }
            }
        }

        private async Task ReadStderrAsync()
        {
            try
            {
                while (await _process.StandardError.ReadLineAsync().ConfigureAwait(false) is { } line)
                {
                    lock (_stderrTail)
                    {
                        _stderrTail.Enqueue(Truncate(line));
                        while (_stderrTail.Count > StderrLinesKept)
                            _stderrTail.Dequeue();
                    }
                    Logger?.LogDebug("mcp.stderr server={Server} {Line}", ServerName, line);
                }
            }
            catch (Exception ex) when (ex is IOException or ObjectDisposedException or InvalidOperationException)
            {
                // The process is gone.
            }
        }

        private static string Truncate(string line) => line.Length <= 500 ? line : line[..500] + "…";

        public override async ValueTask DisposeAsync()
        {
            _closed = true;
            try
            {
                _stdin.Close();
            }
            catch (Exception)
            {
                // Already closed.
            }
            try
            {
                using var wait = new CancellationTokenSource(TimeSpan.FromSeconds(2));
                await _process.WaitForExitAsync(wait.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                try
                {
                    _process.Kill(entireProcessTree: true);
                }
                catch (Exception)
                {
                    // It exited meanwhile.
                }
            }
            try
            {
                await _stdoutReader.WaitAsync(TimeSpan.FromSeconds(2)).ConfigureAwait(false);
            }
            catch (Exception)
            {
                // Done with it either way.
            }
            _process.Dispose();
            _writeGate.Dispose();
        }
    }

    /// <summary>
    /// MCP's Streamable HTTP transport: every message is a POST to one endpoint; a request's answer
    /// comes back as JSON or as a server-sent event stream, which may also carry the server's own
    /// requests and notifications. The session id the server assigns in <c>initialize</c> goes with
    /// every later request.
    /// </summary>
    internal sealed class McpHttpConnection : McpConnection
    {
        private readonly HttpClient _http;
        private readonly Uri _endpoint;
        private readonly IReadOnlyDictionary<string, string> _headers;
        private volatile string? _sessionId;
        private volatile bool _closed;

        public McpHttpConnection(McpServerConfig config, ILogger? logger, HttpMessageHandler? handler = null)
            : base(config.Name, logger)
        {
            _endpoint = config.Url!;
            _headers = config.Headers;
            _http = handler == null ? new HttpClient() : new HttpClient(handler, disposeHandler: false);
            _http.Timeout = Timeout.InfiniteTimeSpan;
        }

        public override bool IsAlive => !_closed;

        /// <summary>True when the server answered 404 to a request carrying its session id: start a new session.</summary>
        public bool SessionExpired { get; private set; }

        protected override async Task<JsonElement> SendRequestAsync(long id, string json, CancellationToken cancellationToken)
        {
            using HttpResponseMessage response = await PostAsync(json, cancellationToken).ConfigureAwait(false);
            if (response.Headers.TryGetValues("Mcp-Session-Id", out IEnumerable<string>? session))
                _sessionId = session.FirstOrDefault() ?? _sessionId;

            string? mediaType = response.Content.Headers.ContentType?.MediaType;
            if (string.Equals(mediaType, "text/event-stream", StringComparison.OrdinalIgnoreCase))
                return await ReadEventStreamAsync(response, id, cancellationToken).ConfigureAwait(false);

            string body = await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
            if (string.IsNullOrWhiteSpace(body))
                throw new McpException($"the server answered HTTP {(int)response.StatusCode} with no body.");
            using JsonDocument doc = ParseBody(body);
            foreach (JsonElement message in Messages(doc.RootElement))
            {
                if (ResponseId(message) == id)
                    return ResultOf(message);
                await AnswerAsync(message).ConfigureAwait(false);
            }
            throw new McpException("the server's answer did not contain a response to the request.");
        }

        protected override async Task SendNotificationAsync(string json, CancellationToken cancellationToken)
        {
            using HttpResponseMessage response = await PostAsync(json, cancellationToken).ConfigureAwait(false);
        }

        private async Task<HttpResponseMessage> PostAsync(string json, CancellationToken cancellationToken)
        {
            if (_closed)
                throw new McpException("the connection is closed.");
            using var request = new HttpRequestMessage(HttpMethod.Post, _endpoint)
            {
                Content = new StringContent(json, new UTF8Encoding(false), "application/json"),
            };
            request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));
            request.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
            ApplyHeaders(request);

            HttpResponseMessage response;
            try
            {
                response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken)
                    .ConfigureAwait(false);
            }
            catch (HttpRequestException ex)
            {
                throw new McpException($"{_endpoint} could not be reached: {ex.Message}", inner: ex);
            }

            if (response.IsSuccessStatusCode)
                return response;
            using (response)
            {
                if (response.StatusCode == HttpStatusCode.NotFound && _sessionId != null)
                {
                    SessionExpired = true;
                    throw new McpException("the server no longer knows this session (HTTP 404).");
                }
                string detail = await SafeReadAsync(response, cancellationToken).ConfigureAwait(false);
                throw new McpException($"the server answered HTTP {(int)response.StatusCode} {response.ReasonPhrase}"
                    + (detail.Length > 0 ? ": " + detail : "."));
            }
        }

        private void ApplyHeaders(HttpRequestMessage request)
        {
            foreach ((string key, string value) in _headers)
                request.Headers.TryAddWithoutValidation(key, value);
            if (_sessionId is { } session)
                request.Headers.TryAddWithoutValidation("Mcp-Session-Id", session);
            if (ProtocolVersion is { } version)
                request.Headers.TryAddWithoutValidation("MCP-Protocol-Version", version);
        }

        private static async Task<string> SafeReadAsync(HttpResponseMessage response, CancellationToken cancellationToken)
        {
            try
            {
                string text = (await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false)).Trim();
                return text.Length <= 300 ? text : text[..300] + "…";
            }
            catch (Exception)
            {
                return string.Empty;
            }
        }

        private static JsonDocument ParseBody(string body)
        {
            try
            {
                return JsonDocument.Parse(body);
            }
            catch (JsonException ex)
            {
                throw new McpException($"the server's answer is not JSON: {ex.Message}", inner: ex);
            }
        }

        private static IEnumerable<JsonElement> Messages(JsonElement root) =>
            root.ValueKind == JsonValueKind.Array ? root.EnumerateArray().ToArray() : new[] { root };

        private async Task<JsonElement> ReadEventStreamAsync(HttpResponseMessage response, long id, CancellationToken cancellationToken)
        {
            await using Stream stream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            using var reader = new StreamReader(stream, new UTF8Encoding(false));
            var data = new StringBuilder();
            while (true)
            {
                string? line = await reader.ReadLineAsync(cancellationToken).ConfigureAwait(false);
                if (line == null || line.Length == 0)
                {
                    if (data.Length > 0)
                    {
                        using JsonDocument doc = ParseBody(data.ToString());
                        data.Clear();
                        foreach (JsonElement message in Messages(doc.RootElement))
                        {
                            if (ResponseId(message) == id)
                                return ResultOf(message);
                            await AnswerAsync(message).ConfigureAwait(false);
                        }
                    }
                    if (line == null)
                        throw new McpException("the server's event stream ended before the response.");
                    continue;
                }
                if (line.StartsWith("data:", StringComparison.Ordinal))
                {
                    if (data.Length > 0)
                        data.Append('\n');
                    data.Append(line.AsSpan(5).TrimStart(' '));
                }
                // "event:", "id:", "retry:" and comments carry nothing this client uses.
            }
        }

        private async Task AnswerAsync(JsonElement message)
        {
            if (HandleServerMessage(message) is not { } reply)
                return;
            try
            {
                using HttpResponseMessage _ = await PostAsync(reply, CancellationToken.None).ConfigureAwait(false);
            }
            catch (McpException ex)
            {
                Logger?.LogDebug(ex, "mcp.reply-failed server={Server}", ServerName);
            }
        }

        public override async ValueTask DisposeAsync()
        {
            if (_closed)
                return;
            _closed = true;
            if (_sessionId is { } session)
            {
                // Ending the session is a courtesy; a server that refuses it lets it expire.
                try
                {
                    using var request = new HttpRequestMessage(HttpMethod.Delete, _endpoint);
                    foreach ((string key, string value) in _headers)
                        request.Headers.TryAddWithoutValidation(key, value);
                    request.Headers.TryAddWithoutValidation("Mcp-Session-Id", session);
                    using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(2));
                    using HttpResponseMessage _ = await _http.SendAsync(request, timeout.Token).ConfigureAwait(false);
                }
                catch (Exception)
                {
                    // Best effort.
                }
            }
            _http.Dispose();
        }
    }
}
