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
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading;

using TensorSharp.AgentHost.CodeExec;
using TensorSharp.Runtime;

namespace TensorSharp.AgentHost.Skills
{
    /// <summary>
    /// The tools TensorSharp offers a model so it can pull skill content on demand,
    /// and the code that answers them.
    ///
    /// <para>
    /// These are unlike every other tool in the system: TensorSharp executes them
    /// itself rather than handing them back to the caller. Reads are confined by
    /// <see cref="SkillPathGuard"/> to directories the operator chose to expose;
    /// script execution and marketplace access require separate host permissions.
    /// Marketplace installation additionally requires a writable registry and a
    /// request-local inspection. Host execution is necessary because progressive
    /// disclosure has to work for a client that knows nothing about skills — an
    /// ordinary OpenAI client sends <c>skills: ["pdf"]</c>, and gets back a finished
    /// answer, not a tool call it has no idea how to service.
    /// </para>
    /// <para>
    /// <b>The declarations are deliberately flat.</b> <see cref="ToolParameter"/>
    /// carries only a type name, a description and an enum; <c>items</c>, nested
    /// <c>properties</c> and every other JSON Schema keyword are dropped when a tool
    /// is parsed and cannot be re-emitted, and the Harmony renderer degrades an
    /// <c>array</c> parameter to <c>any[]</c>. Every parameter here is therefore a
    /// string or an integer, and the names use underscores rather than dots because
    /// several families splice a tool's name into their markup unescaped.
    /// </para>
    /// </summary>
    public static class SkillTools
    {
        /// <summary>Lists the skills reachable in this conversation.</summary>
        public const string ListToolName = "skills_list";

        /// <summary>Reads one file out of one skill.</summary>
        public const string ReadToolName = "skills_read";

        /// <summary>Runs one of a skill's bundled scripts. Offered only when the host opts in.</summary>
        public const string RunToolName = "skills_run";

        /// <summary>Default ceiling on how much text one <see cref="ReadToolName"/> call returns.</summary>
        public const int DefaultMaxReadBytes = 48 * 1024;

        /// <summary>True when <paramref name="name"/> is one of the Agent Skills tools.</summary>
        public static bool IsSkillTool(string? name) =>
            string.Equals(name, ListToolName, StringComparison.Ordinal)
            || string.Equals(name, ReadToolName, StringComparison.Ordinal)
            || string.Equals(name, RunToolName, StringComparison.Ordinal)
            || SkillMarketplaceTools.IsTool(name);

        /// <summary>
        /// True when TensorSharp answers <paramref name="name"/> itself rather than
        /// handing it to the caller.
        ///
        /// <para>
        /// This, not <see cref="IsSkillTool"/>, is what a generation loop must partition
        /// on. The two came apart when code execution added a built-in that is not a skill
        /// tool: a loop still asking "is it a skill tool?" would forward <c>shell</c> to
        /// a client that has no implementation for it, which is exactly the stall the
        /// in-process loops exist to remove.
        /// </para>
        /// </summary>
        public static bool IsBuiltInTool(string? name) =>
            IsSkillTool(name) || SkillToolNames.IsCodeTool(name)
            || Knowledge.KnowledgeTools.IsTool(name)
            || Agents.MultiAgentTools.IsTool(name)
            || StudioTools.IsTool(name);

        /// <summary>
        /// Split one round's tool calls three ways: the ones this host answers, the ones
        /// the CLIENT declared and must answer, and the ones NOBODY declared.
        ///
        /// <para>
        /// The third bucket is the one that matters, and it had no name before. A loop
        /// that only asks "is it mine?" hands everything else to the caller, which is
        /// right for a tool the caller actually declared and catastrophic for anything
        /// else: the Web UI registers no client tools at all and has no handler for the
        /// tool-call frame, so an unrecognised name — a built-in the classifier had not
        /// learned, a name the model invented — ended the turn with nothing rendered.
        /// A model that spent its whole reply inside &lt;think&gt; then looks, to the
        /// user, exactly like a hang.
        /// </para>
        /// <para>
        /// Answered in the loop instead, an unknown name costs one round and the model
        /// recovers, which is what already happens for every other bad call.
        /// </para>
        /// </summary>
        /// <param name="calls">The round's parsed calls; nulls are ignored.</param>
        /// <param name="clientTools">
        /// <b>The caller's OWN tools</b>, not the merged roster the model was shown.
        /// The distinction is the whole point: the merged roster contains this host's
        /// declarations too, so keying on it would put a host tool the classifier had
        /// not learned back into the client bucket — reproducing, exactly, the bug this
        /// split exists to end. Only a name the caller supplied can be the caller's to
        /// answer.
        ///
        /// <para>
        /// <b>Null means the caller does not know what it declared</b>, and then nothing
        /// can honestly be called unknown: the split falls back to the two-way one and
        /// <paramref name="unknown"/> comes back empty. That is the CLI's <c>--tools</c>
        /// contract, where a non-built-in call is shown to the operator rather than
        /// answered.
        /// </para>
        /// </param>
        /// <param name="context">
        /// The request's tool context, whose provided tools (<see cref="SkillToolContext.OfferProvidedTools"/>)
        /// are this host's to answer too; null when there is none.
        /// </param>
        public static void Partition(
            IEnumerable<ToolCall?>? calls,
            IReadOnlyCollection<ToolFunction>? clientTools,
            out List<ToolCall> builtIn,
            out List<ToolCall> client,
            out List<ToolCall> unknown,
            SkillToolContext? context = null)
        {
            builtIn = new List<ToolCall>();
            client = new List<ToolCall>();
            unknown = new List<ToolCall>();
            if (calls == null)
                return;

            HashSet<string>? theirs = null;
            if (clientTools != null)
            {
                // Case-insensitive, because Merge resolves a client tool shadowing a
                // built-in that way: a caller's "Run_Code" keeps its declaration, so a
                // call by that spelling is theirs to answer.
                theirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                foreach (ToolFunction tool in clientTools)
                {
                    if (!string.IsNullOrEmpty(tool?.Name))
                        theirs.Add(tool!.Name!);
                }
            }

            foreach (ToolCall? call in calls)
            {
                if (call == null)
                    continue;

                // A call that could not be read is nobody's to run: answered here with why,
                // so the model writes it again, and never forwarded with no arguments.
                if (call.ParseError != null)
                    unknown.Add(call);
                // The client's own declaration wins over ours on a shadowed name, which
                // is how Merge rendered it: the model was shown THEIR tool, so answering
                // it here would be running something else entirely.
                else if (theirs != null && call.Name != null && theirs.Contains(call.Name))
                    client.Add(call);
                else if (IsBuiltInTool(call.Name) || context?.IsProvidedTool(call.Name) == true
                    || context?.IsMcpTool(call.Name) == true)
                    builtIn.Add(call);
                else if (theirs == null)
                    client.Add(call);
                else
                    unknown.Add(call);
            }
        }

        /// <summary>
        /// What to tell the model about a call nobody can answer: that the name does not
        /// exist, and which names do.
        ///
        /// <para>
        /// The list is the useful half. A model that guessed a name is one nudge away
        /// from the right one, and small local models act on tool RESULTS far more
        /// reliably than on declarations they read thousands of tokens ago.
        /// </para>
        /// </summary>
        public static string DescribeUnknownTool(
            string? name,
            IReadOnlyList<ToolFunction>? declaredTools,
            IReadOnlyList<string>? knownSkillIds = null)
        {
            var sb = new StringBuilder();
            sb.Append("Error: there is no tool called '")
              .Append(string.IsNullOrEmpty(name) ? "(unnamed)" : name)
              .Append("', so nothing was run.");

            // The name of a skill it was just shown, called as if it were a tool. This
            // is the most useful thing an unknown name can turn out to be, and the
            // generic answer is actively harmful: told only "there is no tool called
            // 'research'. The tools you have are: …", a model concluded the skill did not
            // exist and answered the question without it. It had chosen correctly and was
            // one call away; what it needed was the calling convention, not the list.
            if (!string.IsNullOrEmpty(name) && knownSkillIds != null)
            {
                foreach (string id in knownSkillIds)
                {
                    if (!string.Equals(id, name, StringComparison.OrdinalIgnoreCase))
                        continue;
                    sb.Append(" '").Append(id).Append("' is a SKILL, not a tool: skills are not called by "
                        + "name. Read it first with ").Append(ReadToolName).Append("(skill: \"").Append(id)
                      .Append("\", path: \"SKILL.md\"), do what it says, and run any script it ships with ")
                      .Append(RunToolName).Append(". It is available — this is the wrong way to reach it, "
                        + "not a missing capability.");
                    return sb.ToString();
                }
            }

            var names = new List<string>();
            if (declaredTools != null)
            {
                foreach (ToolFunction tool in declaredTools)
                {
                    if (!string.IsNullOrEmpty(tool?.Name))
                        names.Add(tool!.Name!);
                }
            }

            if (names.Count > 0)
            {
                names.Sort(StringComparer.Ordinal);
                sb.Append(" The tools you have are: ").Append(string.Join(", ", names)).Append('.');
            }

            // The one wrong guess worth answering specifically. Several skills tell the
            // model to LOOK at what it produced — check the deck, view the gif, inspect
            // the render — and this host cannot show it an image at all. In the measured
            // logs that cost one hallucinated `view` call plus four turns totalling
            // 27,810 tokens whose reasoning is partly spent working out that the tool does
            // not exist. A correct list of the tools that do exist does not answer the
            // question the model was actually asking, which is "how do I check my work".
            if (LooksLikeAnImageTool(name))
            {
                sb.Append(" This host cannot show you an image — there is no tool for it, and there will "
                        + "not be one in this turn. Check the file STRUCTURALLY instead, with a command "
                        + "that reads it and prints what is inside (for a deck: open it with python-pptx "
                        + "and print the slide count and each slide's text). Then say in your answer that "
                        + "you could not look at it.");
                return sb.ToString();
            }

            sb.Append(" Call one of those, or answer the user directly with what you already know.");
            return sb.ToString();
        }

        /// <summary>
        /// Names a model invents when it wants to look at a picture. Matched loosely on
        /// purpose: the point is to answer the QUESTION, and the exact word it chose for a
        /// tool that does not exist carries no information.
        /// </summary>
        private static bool LooksLikeAnImageTool(string? name)
        {
            if (string.IsNullOrEmpty(name))
                return false;
            foreach (string invented in new[]
            {
                "view", "view_image", "open", "open_image", "display", "show", "show_image",
                "read_image", "look", "look_at", "see", "screenshot", "render", "preview",
                "image", "inspect_image",
            })
            {
                if (string.Equals(name, invented, StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            return false;
        }

        // Per-tool aliases for the code tools used to live here. They were a fourth
        // partial copy of the name set — the shape that produced this bug — and had no
        // callers left once classification and dispatch both went through
        // SkillToolNames. Name a code tool as SkillToolNames.X.

        /// <summary>
        /// The tool declarations to offer alongside the caller's own.
        /// </summary>
        /// <param name="allowScripts">
        /// Include <see cref="RunToolName"/>. Off by default and everywhere it is not
        /// explicitly enabled: a skill is untrusted content, and running its scripts is
        /// arbitrary code execution on the host.
        /// </param>
        public static List<ToolFunction> BuiltIn(bool allowScripts = false)
        {
            var tools = new List<ToolFunction>(allowScripts ? 3 : 2)
            {
                new()
                {
                    Name = ListToolName,
                    Description =
                        "List the agent skills available in this conversation, with each skill's name, "
                        + "description and bundled files. Call this when you need a skill that was not "
                        + "already described to you, or to find the exact path of a file inside a skill.",
                    // Listing has no parameters; the empty required list also
                    // remains empty in the rendered tool schema.
                    Parameters = new Dictionary<string, ToolParameter>(),
                    Required = new List<string>(),
                },
                new()
                {
                    Name = ReadToolName,
                    Description =
                        "Read one file from a skill whose description matches the user's current request. "
                        + "Do not read an unrelated skill as a preliminary step. Use path \"SKILL.md\" for the skill's own instructions, "
                        + "or a path relative to the skill directory such as \"references/api.md\" or "
                        + "\"scripts/extract.py\" for a file it bundles. Long files come back in pages: if the "
                        + "result says it was truncated, call again with offset set to the next offset it reports.",
                    Parameters = new Dictionary<string, ToolParameter>
                    {
                        ["skill"] = new()
                        {
                            Type = "string",
                            Description = "The skill's name, exactly as listed.",
                        },
                        ["path"] = new()
                        {
                            Type = "string",
                            Description =
                                "File path relative to the skill's own directory. \"SKILL.md\" is the skill's "
                                + "instructions. Never an absolute path and never outside the skill.",
                        },
                        ["offset"] = new()
                        {
                            Type = "integer",
                            // Two tools with a same-named parameter that means different
                            // things is exactly what this codebase refuses to let drift
                            // silently. read_file's offset is a LINE number, because a
                            // model copying text out of a numbered listing thinks in
                            // lines; this one is a BYTE offset, because it continues a
                            // truncated skill body whose cut point is a byte count.
                            // Neither is going to change, so both say which they are.
                            Description = "Byte offset to start at. Omit for the beginning of the file. "
                                + "(This counts BYTES, unlike " + SkillToolNames.ReadFile
                                + "'s offset, which is a line number.)",
                        },
                    },
                    Required = new List<string> { "skill", "path" },
                },
            };

            if (allowScripts)
            {
                tools.Add(new ToolFunction
                {
                    Name = RunToolName,
                    Description =
                        "Run one of a skill's bundled scripts on this machine and return what it printed. "
                        + "Use only a skill whose description matches the user's current request, after reading "
                        + "its SKILL.md. Use a script path documented there; do not invent a script for an unrelated task. "
                        + "Pass the script's path in 'path' and everything you would have typed after it on "
                        + "the command line in 'args'. Only files inside the skill's own directory can be "
                        + "run. A SKILL.md may show `cd <skill>/scripts` followed by `python3 tool.py ...` as a "
                        + "terminal example; do not call cd or shell and do not include python3 here—make one "
                        + "skills_run call with path=`scripts/tool.py` and only `...` in args. Follow SKILL.md; "
                        + "do not read or copy a bundled script unless a traceback proves that script is broken.",
                    Parameters = new Dictionary<string, ToolParameter>
                    {
                        ["skill"] = new()
                        {
                            Type = "string",
                            Description = "The skill's name, exactly as listed.",
                        },
                        ["path"] = new()
                        {
                            // Spelling out what does NOT belong here, because the natural mistake
                            // is to paste the whole command line: a SKILL.md writes its invocation
                            // as "RUN scripts/budget.py <payload_kg>", and a model that copies that
                            // shape lands the arguments in this parameter. See
                            // SkillScriptRunner.ExplainUnresolvedScript for the other half of this.
                            Type = "string",
                            Description =
                                "The script's file path relative to the skill directory, e.g. "
                                + "\"scripts/extract.py\". The path ONLY - never append arguments to it. "
                                + "Anything that follows the filename on a command line goes in 'args'.",
                        },
                        ["args"] = new()
                        {
                            Type = "string",
                            Description =
                                "Arguments to pass to the script, i.e. everything after the filename on the "
                                + "command line. For \"scripts/budget.py 2400\" this is \"2400\". Either one "
                                + "string quoted the way a shell would be, or a JSON array of strings (also "
                                + "accepted when encoded inside a string). Omit it only when the script takes none. No shell "
                                + "is involved, so pipes, redirection and variable expansion do not work.",
                        },
                    },
                    Required = new List<string> { "skill", "path" },
                });
            }

            return tools;
        }

        /// <summary>
        /// Merge the built-in tools into a caller-supplied list.
        /// </summary>
        /// <remarks>
        /// A client tool that already carries one of these names wins: the client has an
        /// implementation and an expectation, and shadowing it would break a working
        /// integration to add a feature it did not ask for. The collision is reported so
        /// the host can log it.
        /// </remarks>
        public static List<ToolFunction> Merge(
            List<ToolFunction>? clientTools,
            bool allowScripts,
            out IReadOnlyList<string> shadowed,
            SkillMarketplaceSession? marketplace = null)
        {
            var conflicts = new List<string>();
            var merged = clientTools != null ? new List<ToolFunction>(clientTools) : new List<ToolFunction>();
            var existing = new HashSet<string>(
                merged.Select(t => t.Name ?? string.Empty), StringComparer.OrdinalIgnoreCase);

            foreach (ToolFunction tool in BuiltIn(allowScripts).Concat(
                marketplace == null ? Array.Empty<ToolFunction>() : SkillMarketplaceTools.BuiltIn(marketplace.CanInstall)))
            {
                if (existing.Contains(tool.Name))
                {
                    conflicts.Add(tool.Name);
                    continue;
                }
                merged.Add(tool);
            }

            shadowed = conflicts;
            return merged;
        }

        /// <summary>
        /// Answer one skill tool call.
        /// </summary>
        /// <param name="call">The call the model made.</param>
        /// <param name="context">Which skills are reachable and what is permitted.</param>
        /// <returns>
        /// The text to feed back as the tool result. Never throws and never returns
        /// null: an error is part of the conversation, phrased so the model can correct
        /// itself — a thrown exception would abort a request that is still perfectly
        /// answerable.
        /// </returns>
        /// <summary>Answer a code-execution call, or say why this host will not.</summary>
        private static SkillToolResult ExecuteCode(ToolCall call, SkillToolContext context, Action<string>? onOutput)
        {
            // A skill's own `uv run {baseDir}/scripts/x.py` line, typed into the shell: run it
            // as the skill script it is (SkillCommandTranslation says why the shell cannot).
            if (context.ScriptRunner != null
                && string.Equals(SkillToolNames.CanonicalName(call.Name), SkillToolNames.Shell, StringComparison.Ordinal)
                && call.Arguments != null
                && call.Arguments.TryGetValue("command", out object? rawCommand)
                && SkillCommandTranslation.TryTranslate(
                    CodeExec.ShellCommand.ReadCommand(rawCommand), context, out var translated))
            {
                var run = new ToolCall
                {
                    Name = RunToolName,
                    Arguments = new Dictionary<string, object?>
                    {
                        ["skill"] = translated.Skill.Id,
                        ["path"] = translated.Path,
                        ["args"] = translated.Arguments.ToArray(),
                    },
                };
                if (translated.Packages.Count > 0)
                    run.Arguments["packages"] = string.Join(",", translated.Packages);
                SkillToolResult ran = ExecuteRun(run, context, onOutput);
                string how = "Ran this as " + RunToolName + "(skill=\"" + translated.Skill.Id + "\", path=\""
                    + translated.Path + "\"): this host runs a skill's scripts itself, with the dependencies the "
                    + "script declares installed first.\n\n";
                return ran with { Content = (ran.Ok ? how : "Error: " + how) + StripErrorPrefix(ran.Content) };
            }

            if (context.CodeRunner is not { } runner)
            {
                return SkillToolResult.Failure(
                    "running code is not enabled on this host. Answer without it.");
            }

            // The reachable skills' directories go with the call, so a skill's bundled
            // package can be IMPORTED by the program rather than only read. Without this
            // a model wanting slack-gif-creator's core/ module had to copy the package
            // into its workspace file by file.
            var skillDirectories = new List<string>();
            foreach (Skill skill in context.Reachable)
            {
                if (!string.IsNullOrEmpty(skill.RootDirectory))
                    skillDirectories.Add(skill.RootDirectory);
            }

            SkillToolResult shell = runner.Execute(
                call, context.CodeInputFiles, onOutput, context.Workspace, skillDirectories);
            // `python3 research.py …` typed after reading a skill's script: the working
            // directory is not the skill's, so the file is not there. Name the exact call.
            if (SkillCommandTranslation.TryFindMissingSkillScript(ReadString(call, "command"), context, out var missing))
            {
                shell = shell with
                {
                    Content = shell.Content + "\n\n[TensorSharp host] " + missing.Written + " is not in this conversation's working "
                        + "directory: it is the '" + missing.Skill.Id + "' skill's script " + missing.Path + ". Run it with "
                        + RunToolName + "(skill=\"" + missing.Skill.Id + "\", path=\"" + missing.Path + "\", args="
                        + JsonSerializer.Serialize(missing.Arguments, ReadableArguments) + ").",
                };
            }
            // `import research` after reading research/scripts/research.py: the runner installs
            // nothing for a skill's script (ShellRunner), and this names how it does run.
            else if (TensorSharp.AgentHost.CodeExec.CodeDiagnostics.TryFindMissingModule(shell.Content, out _, out string module)
                && ImportedSkillScript(module, context) is { } imported)
            {
                shell = shell with
                {
                    Content = shell.Content + "\n\n[TensorSharp host] " + module + " is the '" + imported.Skill.Id
                        + "' skill's script " + imported.Path + ", not a module to import. Run it with "
                        + RunCallFor(imported.Skill, imported.Path, context) + ".",
                };
            }
            return shell;
        }

        /// <summary>The one reachable skill script named <c>module.py</c>, or null when none or several are.</summary>
        private static (Skill Skill, string Path)? ImportedSkillScript(string module, SkillToolContext context)
        {
            if (module.Length == 0 || module.Contains('.'))
                return null;
            (Skill, string)[] matches = context.Reachable
                .SelectMany(skill => skill.Files
                    .Where(file => file.Kind == SkillFileKind.Script
                        && string.Equals(Path.GetFileName(file.Path), module + ".py", SkillPathGuard.PathComparison))
                    .Select(file => (skill, file.Path)))
                .ToArray();
            return matches.Length == 1 ? matches[0] : null;
        }

        /// <summary>
        /// The call that runs <paramref name="path"/> of <paramref name="skill"/>: the skill's
        /// declared <c>provides-call</c> when it names that script, otherwise the plain
        /// <c>skills_run</c> with the arguments left to fill in.
        /// </summary>
        internal static string RunCallFor(Skill skill, string path, SkillToolContext context)
        {
            if (skill.Manifest.Metadata.TryGetValue("provides-call", out string? declared)
                && declared.Contains("path=\"" + path + "\"", StringComparison.Ordinal))
                return FillCall(declared.Trim(), context);
            return RunToolName + "(skill=\"" + skill.Id + "\", path=\"" + path + "\", args=[\"<arguments>\"])";
        }

        /// <summary>
        /// The filled declared call (<c>provides-call</c>) of the skill <paramref name="skillName"/>
        /// when it names the script <paramref name="path"/>, or null.
        /// </summary>
        private static string? DeclaredCallFor(string? skillName, string? path, SkillToolContext context)
        {
            if (string.IsNullOrWhiteSpace(skillName) || string.IsNullOrWhiteSpace(path)
                || !context.TryResolve(skillName, out Skill? skill, out _) || skill == null)
                return null;
            string relative = StripSkillPrefix(path, skill.Id);
            return skill.Manifest.Metadata.TryGetValue("provides-call", out string? declared)
                && declared.Contains("path=\"" + relative + "\"", StringComparison.Ordinal)
                    ? FillCall(declared.Trim(), context)
                    : null;
        }

        /// <summary>The most characters of the user's request a filled call carries.</summary>
        internal const int MaxFilledRequestChars = 300;

        /// <summary>A placeholder argument of a declared call, such as <c>"&lt;question&gt;"</c>, quotes included.</summary>
        private static readonly System.Text.RegularExpressions.Regex CallPlaceholder = new(
            "\"<[A-Za-z][A-Za-z0-9 _-]{0,40}>\"", System.Text.RegularExpressions.RegexOptions.CultureInvariant);

        /// <summary>
        /// A skill's declared call (<c>provides-call</c>) with its placeholder arguments filled
        /// with the user's latest message, so the call can be copied as it is. A small model
        /// copied <c>args=["&lt;question&gt;", ...]</c> verbatim, and the research script
        /// searched the web for the word "question". Unchanged when the turn's request is
        /// unknown.
        /// </summary>
        internal static string FillCall(string declared, SkillToolContext context)
        {
            if (RequestText(context.UserRequest) is not { } request)
                return declared;
            string json = JsonSerializer.Serialize(request, ReadableArguments);
            return CallPlaceholder.Replace(declared, _ => json);
        }

        /// <summary>The placeholder arguments of a declared call, without their quotes.</summary>
        internal static IReadOnlyList<string> PlaceholdersOf(string declared) =>
            CallPlaceholder.Matches(declared).Select(match => match.Value.Trim('"')).Distinct(StringComparer.Ordinal).ToArray();

        /// <summary>
        /// The user's request as one argument: whitespace collapsed, at most
        /// <see cref="MaxFilledRequestChars"/> characters (cut at a word, never inside a
        /// surrogate pair), or null when there is none.
        /// </summary>
        internal static string? RequestText(string? request)
        {
            if (string.IsNullOrWhiteSpace(request))
                return null;
            string text = string.Join(" ", request.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
            if (text.Length > MaxFilledRequestChars)
            {
                int end = text.LastIndexOf(' ', MaxFilledRequestChars);
                if (end <= 0)
                    end = char.IsHighSurrogate(text[MaxFilledRequestChars - 1]) ? MaxFilledRequestChars - 1 : MaxFilledRequestChars;
                text = text.Substring(0, end);
            }
            return text.Trim();
        }

        /// <summary>Arguments as a model types them: no \u0022 for a quote, no \uXXXX for a non-ASCII letter.</summary>
        private static readonly JsonSerializerOptions ReadableArguments = new()
        {
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        };

        /// <param name="onToolOutput">
        /// Live tap for a tool that runs a process: called per stdout/stderr line while
        /// it executes, so a host can stream what is happening. Null taps nothing, and
        /// tools that produce no live output never call it.
        /// </param>
        /// <param name="cancellationToken">
        /// Stops the call and what it runs: a command or a script is killed, and this throws
        /// <see cref="OperationCanceledException"/>. A command in the background goes on.
        /// </param>
        public static SkillToolResult Execute(
            ToolCall? call, SkillToolContext context, Action<string>? onToolOutput = null,
            CancellationToken cancellationToken = default)
        {
            ArgumentNullException.ThrowIfNull(context);
            cancellationToken.ThrowIfCancellationRequested();
            if (call == null)
                return SkillToolResult.Failure("No tool call was supplied.");

            using ToolCallCancellation.Scope scope = ToolCallCancellation.Enter(cancellationToken);
            try
            {
                // Attachment availability is a property of the whole built-in tool
                // surface, not just shell. In particular, skills_run launches through
                // its own runner and would otherwise bypass CodeRunnerAdapter entirely.
                if (context.Workspace != null && IsBuiltInTool(call.Name))
                    CodeInputFileStager.Stage(context.CodeInputFiles, context.Workspace);

                return call.Name switch
                {
                    ListToolName => ExecuteList(context),
                    _ when StudioTools.IsTool(call.Name) => context.Studio?.Execute(call, cancellationToken)
                        ?? SkillToolResult.Failure("No Video Studio project was explicitly selected for this request."),
                    ReadToolName => ExecuteRead(call, context),
                    RunToolName => ExecuteRun(call, context, onToolOutput),
                    _ when SkillMarketplaceTools.IsTool(call.Name) =>
                        SkillMarketplaceTools.Execute(call, context, cancellationToken),
                    _ when Knowledge.KnowledgeTools.IsTool(call.Name) =>
                        Knowledge.KnowledgeTools.Execute(call, context.Knowledge,
                            context.CodeRunner?.CanRun == true ? context.Workspace : null, cancellationToken, context.KnowledgeRetrieval),

                    // Every code tool goes to the same runner, which dispatches on the
                    // name itself. Listing them one by one here is what let apply_patch
                    // and list_files be declared to the model and then refused as tools
                    // "this host answers"; asking SkillToolNames instead means a new
                    // code tool is one edit, in the place that already holds the names.
                    _ when SkillToolNames.IsCodeTool(call.Name) =>
                        ExecuteCode(call, context, onToolOutput),

                    _ when context.ProvidedToolNamed(call.Name) is { } provided =>
                        provided.Execute(call, context, onToolOutput),

                    // A tool of an MCP server (--mcp, --mcp-config), its result held to the read cap.
                    _ when context.Mcp is { } mcp && mcp.Owns(call.Name) =>
                        mcp.Execute(call, context.Workspace, cancellationToken, context.MaxReadBytes, context.KeepPicture, context.Conversation),

                    _ => SkillToolResult.Failure($"'{call.Name}' is not a tool this host answers."),
                };
            }
            catch (Exception ex) when (ex is not OutOfMemoryException and not StackOverflowException
                && !(ex is OperationCanceledException && ToolCallCancellation.IsRequested))
            {
                // The model is mid-task; an unexpected failure here should cost it one
                // tool call, not the whole answer.
                return SkillToolResult.Failure($"The {call.Name} call failed: {ex.Message}");
            }
        }

        private static SkillToolResult ExecuteList(SkillToolContext context)
        {
            IReadOnlyList<Skill> skills = context.Reachable;
            if (skills.Count == 0)
                return SkillToolResult.Success("No skills are available in this conversation.");

            var sb = new StringBuilder();
            sb.Append(skills.Count.ToString(CultureInfo.InvariantCulture))
              .Append(skills.Count == 1 ? " skill is available.\n" : " skills are available.\n");

            foreach (Skill skill in skills)
            {
                sb.Append('\n').Append(skill.Id).Append('\n');
                sb.Append("  ").Append(skill.Description).Append('\n');
                if (!string.IsNullOrEmpty(skill.Manifest.Compatibility))
                    sb.Append("  requires: ").Append(skill.Manifest.Compatibility).Append('\n');

                List<SkillFile> files = skill.BundledFiles.ToList();
                if (files.Count == 0)
                {
                    sb.Append("  files: SKILL.md only\n");
                    continue;
                }

                sb.Append("  files: SKILL.md");
                foreach (SkillFile file in files.Take(30))
                {
                    sb.Append(", ").Append(file.Path);
                    if (!file.IsText)
                        sb.Append(" [binary]");
                }
                if (files.Count > 30)
                {
                    sb.Append(", and ")
                      .Append((files.Count - 30).ToString(CultureInfo.InvariantCulture))
                      .Append(" more");
                }
                sb.Append('\n');
            }
            return SkillToolResult.Success(sb.ToString());
        }

        /// <summary>
        /// What a <see cref="ReadToolName"/> call reads, as a key: the resolved skill, the path as
        /// <see cref="ExecuteRead"/> resolves it (SKILL.md when none is named, the skill's own prefix
        /// dropped) and the byte offset. Null for any other call, or a read naming no skill this
        /// conversation has. A skill's files do not change while a turn runs, so two calls with
        /// the same key return the same text: the chat loop answers a repeat from the first result
        /// instead of sending the file again (Claude Code's "unchanged since last read").
        /// </summary>
        public static string? RepeatableReadKey(ToolCall? call, SkillToolContext? context)
        {
            if (call == null || context == null || !string.Equals(call.Name, ReadToolName, StringComparison.Ordinal))
                return null;
            string? skillName = ReadString(call, "skill");
            if (string.IsNullOrWhiteSpace(skillName) || !context.TryResolve(skillName, out Skill? skill, out _))
                return null;
            string? path = ReadString(call, "path") ?? ReadString(call, "file") ?? ReadString(call, "resource");
            if (string.IsNullOrWhiteSpace(path))
                path = SkillManifestParser.SkillFileName;
            path = StripSkillPrefix(path!, skill!.Id);
            long offset = ReadInt64(call, "offset") ?? 0;
            return skill.Id + "\n" + path + "\n" + offset.ToString(CultureInfo.InvariantCulture);
        }

        private static SkillToolResult ExecuteRead(ToolCall call, SkillToolContext context)
        {
            string? skillName = ReadString(call, "skill");
            string? path = ReadString(call, "path") ?? ReadString(call, "file") ?? ReadString(call, "resource");
            long offset = ReadInt64(call, "offset") ?? 0;

            if (string.IsNullOrWhiteSpace(skillName))
                return SkillToolResult.Failure($"{ReadToolName} needs a 'skill' argument naming which skill to read.");

            if (!context.TryResolve(skillName, out Skill? skill, out string? resolveError))
                return SkillToolResult.Failure(resolveError!);

            // A model that has just been told a skill exists very often asks for it with
            // no path at all, meaning "give me the instructions". Answering that is
            // better than spending a round-trip teaching it the argument.
            if (string.IsNullOrWhiteSpace(path))
                path = SkillManifestParser.SkillFileName;

            path = StripSkillPrefix(path!, skill!.Id);

            if (!skill.TryReadResource(path, context.MaxReadBytes, offset, out SkillResourceContent content, out string? error))
                return SkillToolResult.Failure($"Cannot read '{path}' from skill '{skill.Id}': {error}");

            var sb = new StringBuilder();
            // A skill's script read in place of running it: a small model asked for the
            // provided call's path with skills_read, got 12 KB of source, and typed the script
            // into the shell. Say first, before the source, how it runs.
            if (content.OffsetBytes == 0 && context.ScriptRunner != null
                && Skill.ClassifyFile(content.Path) == SkillFileKind.Script
                && SkillCompatibility.Assess(skill, SkillHostProfile.From(context)).CanRun)
            {
                sb.Append("[TensorSharp host] ").Append(content.Path).Append(" is the '").Append(skill.Id)
                  .Append("' skill's script, to run, not instructions to read: run it with ")
                  .Append(RunCallFor(skill, content.Path, context)).Append(". Its source follows.\n\n");
            }
            sb.Append("Skill: ").Append(skill.Id).Append('\n');
            sb.Append("File: ").Append(content.Path).Append('\n');
            if (content.Truncated || content.OffsetBytes > 0)
            {
                sb.Append("Bytes ").Append(content.OffsetBytes.ToString(CultureInfo.InvariantCulture))
                  .Append('-').Append(content.NextOffsetBytes.ToString(CultureInfo.InvariantCulture))
                  .Append(" of ").Append(content.TotalBytes.ToString(CultureInfo.InvariantCulture)).Append('\n');
            }
            sb.Append('\n').Append(content.Text);
            if (content.Truncated)
            {
                sb.Append("\n\n[Truncated. Continue with ")
                  .Append(ReadToolName).Append("(skill=\"").Append(skill.Id)
                  .Append("\", path=\"").Append(content.Path)
                  .Append("\", offset=").Append(content.NextOffsetBytes.ToString(CultureInfo.InvariantCulture))
                  .Append(").]");
            }

            // Reading SKILL.md is the moment the skill is activated, and it is the right
            // moment to say what else it ships: the file index is tier-three routing
            // information, useless to a model that has not decided to use the skill and
            // necessary to one that just has. It used to live in the system prompt, paid
            // for on every request whether the skill was touched or not.
            if (!content.Truncated
                && string.Equals(content.Path, SkillManifestParser.SkillFileName, StringComparison.Ordinal))
            {
                AppendBundledFileIndex(sb, skill);
                if (context.ScriptRunner != null)
                    AppendHostExecutionGuidance(sb, skill);
                AppendForeignToolGuidance(sb, skill, context);
                if (CurrentFactsNote(skill, context) is { } facts)
                    sb.Append("\n\n[TensorSharp host note; not part of SKILL.md]\n").Append(facts).Append('\n');
            }

            return SkillToolResult.Success(sb.ToString(), skill.Id, content.Path);
        }

        /// <summary>
        /// Place host-specific execution guidance next to the instructions it adapts.
        /// Portable skills often show another agent's installation home; repeating that
        /// path in a shell cannot locate the registered bundle. Keep this separate from
        /// the verbatim file content and offer an actual registered script path.
        /// </summary>
        private static void AppendHostExecutionGuidance(StringBuilder sb, Skill skill)
        {
            SkillFile? script = skill.BundledFiles
                .Where(file => file.Kind == SkillFileKind.Script && file.IsText)
                .Select(file => (SkillFile?)file)
                .FirstOrDefault();
            if (script == null)
                return;

            sb.Append("\n\n[TensorSharp host execution guidance; not part of SKILL.md]\n")
              .Append("This skill and its bundled scripts are available. Example installation paths and ")
              .Append("agent-home variables in the instructions do not identify their location on this host. ")
              .Append("Run bundled scripts through ").Append(RunToolName)
              .Append("; it resolves the registered skill directory. Do not probe those example home paths, ")
              .Append("copy the wrapper, or report it missing because a shell cannot find that example path.\n")
              .Append("Example tool arguments for ").Append(RunToolName).Append(": ")
              .Append(JsonSerializer.Serialize(new
              {
                  skill = skill.Id,
                  path = script.Value.Path,
                  args = Array.Empty<string>(),
              }))
              .Append("\nChoose the script documented for the task and replace args with its command arguments ")
              .Append("only, without the interpreter or script path. Follow the skill's prerequisite checks ")
              .Append("and workflow using the available host tools.\n");
        }

        /// <summary>
        /// A skill written for another agent names that agent's tools — <c>allowed-tools:
        /// WebSearch, WebFetch, Read, Bash</c> — which do not exist here. Say which of this
        /// host's tools does each job, as a call, so the model does not wait for a tool it was
        /// never given (a hub research skill asking for WebSearch is where a small model
        /// stalled). Only tools this conversation actually has are named.
        /// </summary>
        private static void AppendForeignToolGuidance(StringBuilder sb, Skill skill, SkillToolContext context)
        {
            IReadOnlyList<string> named = skill.Manifest.AllowedTools;
            if (named.Count == 0)
                return;
            bool code = context.CodeRunner?.CanRun == true;
            string? ProvidedBy(string tool) => ProvidedCall(tool, context);
            var lines = new List<string>();
            var unavailable = new List<string>();
            // The specification separates allowed-tools with spaces; authors also use commas.
            foreach (string tool in named.Take(32)
                .SelectMany(raw => raw.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                .Select(raw => raw.Split('(')[0].Trim())
                .Where(raw => raw.Length > 0))
            {
                string? equivalent = tool switch
                {
                    "Bash" or "Shell" or "Glob" or "Grep" or "LS" when code => SkillToolNames.Shell,
                    "Read" when code => SkillToolNames.ReadFile,
                    "Write" when code => SkillToolNames.WriteFile,
                    "Edit" or "MultiEdit" when code => SkillToolNames.EditFile,
                    _ when tool.StartsWith("mcp__", StringComparison.Ordinal)
                        && tool.Contains("web", StringComparison.OrdinalIgnoreCase) => ProvidedBy("WebFetch"),
                    _ => ProvidedBy(tool),
                };
                if (IsHostToolName(tool))
                    continue;
                if (equivalent != null)
                    lines.Add(tool + " -> " + equivalent);
                else
                    unavailable.Add(tool);
            }
            if (lines.Count == 0 && unavailable.Count == 0)
                return;
            sb.Append("\n\n[TensorSharp host tools; not part of SKILL.md]\n")
              .Append("This skill names tools of another agent. Do each of those steps with this host's tool instead:\n");
            foreach (string line in lines.Distinct())
                sb.Append("  ").Append(line).Append('\n');
            if (unavailable.Count > 0)
                sb.Append("  Not available here: ").Append(string.Join(", ", unavailable.Distinct()))
                  .Append(". Do those steps yourself, or skip them, and carry on.\n");
        }

        /// <summary>
        /// The call that stands in for another agent's tool here, or null. A reachable skill
        /// declares it: metadata <c>provides-tools</c> names the tools, <c>provides-call</c> the
        /// exact call (the bundled research skill provides WebSearch and WebFetch). Needs skill
        /// scripts to be runnable, since the call is a skills_run.
        /// </summary>
        internal static string? ProvidedCall(string tool, SkillToolContext context)
        {
            if (context.ScriptRunner == null)
                return null;
            SkillHostProfile? host = null;
            foreach (Skill provider in context.Reachable)
            {
                if (provider.Manifest.Metadata.TryGetValue("provides-tools", out string? tools)
                    && provider.Manifest.Metadata.TryGetValue("provides-call", out string? providedCall)
                    && tools.Split(',').Any(t => string.Equals(t.Trim(), tool, StringComparison.Ordinal)))
                {
                    // Only a provider that can run here: on iOS a call that needs a program
                    // or a compiled package would be advice the model cannot follow.
                    host ??= SkillHostProfile.From(context);
                    if (SkillCompatibility.Assess(provider, host).CanRun)
                        return FillCall(providedCall.Trim(), context);
                }
            }
            return null;
        }

        /// <summary>
        /// For a hub skill that ships no scripts: it is instructions, and instructions hold no
        /// current figures. Says where current ones come from in this conversation — the host's
        /// web search call — or that none can be checked here. A confident answer built on
        /// invented prices is the failure this exists for (an instructions-only stock skill
        /// was followed with figures the model made up while the web search was available).
        /// </summary>
        internal static string? CurrentFactsNote(Skill skill, SkillToolContext context)
        {
            if (skill.Source == null || skill.Files.Any(f => f.Kind == SkillFileKind.Script))
                return null;
            return CurrentFactsNote(context);
        }

        /// <summary>
        /// The same note for a hub package inspected but not installed: its files are listed
        /// by path. A small model inspected an instructions-only stock skill and answered with
        /// prices it made up.
        /// </summary>
        internal static string? CurrentFactsNote(SkillPackageInspection inspection, SkillToolContext context) =>
            inspection.Files.Any(path => Skill.ClassifyFile(path) == SkillFileKind.Script) ? null : CurrentFactsNote(context);

        private static string CurrentFactsNote(SkillToolContext context)
        {
            string? search = ProvidedCall("WebSearch", context);
            return search != null
                ? "This skill ships no scripts and no data source, so it holds no current figures (prices, rates, "
                  + "news, dates). If the request needs any, get them with " + search + " and cite the sources that "
                  + "returns; do not state such figures from memory."
                : "This skill ships no scripts and no data source, and this conversation has no web search tool, so "
                  + "current figures (prices, rates, news, dates) cannot be checked here: if the request needs any, say "
                  + "so instead of stating them.";
        }

        private static bool IsHostToolName(string tool) =>
            IsBuiltInTool(tool) || string.Equals(SkillToolNames.CanonicalName(tool), tool, StringComparison.Ordinal)
                && SkillToolNames.IsCodeTool(tool);

        /// <summary>
        /// The skill's bundled files, appended to a <c>SKILL.md</c> read so the model
        /// knows what it may open without guessing a path. Paths and sizes only — the
        /// contents are the next tier and are fetched on demand.
        /// </summary>
        private static void AppendBundledFileIndex(StringBuilder sb, Skill skill)
        {
            List<SkillFile> files = skill.BundledFiles.ToList();
            if (files.Count == 0)
                return;

            sb.Append("\n\nFiles this skill ships (read with ").Append(ReadToolName)
              .Append("(skill=\"").Append(skill.Id).Append("\", path=\"...\")):\n");
            foreach (SkillFile file in files.Take(MaxIndexedFiles))
            {
                sb.Append("  ").Append(file.Path);
                if (!file.IsText)
                    sb.Append(" [binary]");
                sb.Append(" (").Append(SkillTextBudget.FormatBytes(file.Bytes)).Append(")\n");
            }
            if (files.Count > MaxIndexedFiles)
            {
                sb.Append("  and ")
                  .Append((files.Count - MaxIndexedFiles).ToString(CultureInfo.InvariantCulture))
                  .Append(" more.\n");
            }
        }

        private static string StripErrorPrefix(string? content) =>
            content != null && content.StartsWith("Error: ", StringComparison.Ordinal) ? content.Substring(7) : content ?? string.Empty;

        /// <summary>Most bundled files named in one activation. A long tail helps nobody.</summary>
        private const int MaxIndexedFiles = 40;

        private static SkillToolResult ExecuteRun(ToolCall call, SkillToolContext context, Action<string>? onOutput)
        {
            if (context.ScriptRunner == null)
            {
                return SkillToolResult.Failure(
                    "Running skill scripts is disabled on this host. Read the script with "
                    + ReadToolName + " and carry out its steps yourself, or report what it would do.");
            }

            string? skillName = ReadString(call, "skill");
            string? path = ReadString(call, "path") ?? ReadString(call, "script");
            IReadOnlyList<string>? canonicalArgs;
            IReadOnlyList<string>? aliasedArgs;
            try
            {
                canonicalArgs = ReadRunArgumentList(call, "args", context.CodeInputFiles);
                aliasedArgs = canonicalArgs is { Count: > 0 }
                    ? null
                    : ReadRunArgumentList(call, "arguments", context.CodeInputFiles);
            }
            catch (Exception ex) when (ex is FormatException or ArgumentException
                && DeclaredCallFor(skillName, path, context) is { } wellFormed)
            {
                // Unparseable args (["Nvidia", "--out" "--notes.md"], a missing comma) for a
                // script the skill declares a call for: end with that call, well formed and filled.
                return SkillToolResult.Failure(ex.Message + " For this script: " + wellFormed + ".");
            }
            IReadOnlyList<string> args = canonicalArgs is { Count: > 0 }
                ? canonicalArgs
                : aliasedArgs is { Count: > 0 }
                    ? aliasedArgs
                    : canonicalArgs ?? aliasedArgs ?? Array.Empty<string>();

            if (string.IsNullOrWhiteSpace(skillName) || string.IsNullOrWhiteSpace(path))
                return SkillToolResult.Failure($"{RunToolName} needs both a 'skill' and a 'path' argument.");

            if (!context.TryResolve(skillName!, out Skill? skill, out string? resolveError))
                return SkillToolResult.Failure(resolveError!);

            path = StripSkillPrefix(path!, skill!.Id);
            // A skill with nothing to run: say what it is and what to do instead, rather than
            // "'.md' files cannot be run" (a small model ran SKILL.md itself, twice).
            // Only for a hub skill or a Markdown path: a host's own test or fake runner may
            // run a skill whose script is not on disk.
            if (!skill.Files.Any(f => f.Kind == SkillFileKind.Script)
                && (skill.Source != null || path!.EndsWith(".md", StringComparison.OrdinalIgnoreCase)))
            {
                return SkillToolResult.Failure($"'{skill.Id}' ships no scripts, so there is nothing to run: its SKILL.md is "
                    + "instructions to carry out with this conversation's other tools."
                    + (CurrentFactsNote(skill, context) is { } facts ? " " + facts : string.Empty));
            }
            // A placeholder of the skill's declared call passed as it is ("<question>"): the
            // script would work on that word. Nothing runs; the answer is the call filled in.
            if (skill.Manifest.Metadata.TryGetValue("provides-call", out string? declaredCall)
                && PlaceholdersOf(declaredCall) is { Count: > 0 } placeholders
                && args.FirstOrDefault(argument => placeholders.Contains(argument.Trim(), StringComparer.Ordinal)) is { } left)
            {
                return SkillToolResult.Failure($"'args' still holds the placeholder {left.Trim()} from the call, so nothing was run. "
                    + (RequestText(context.UserRequest) != null
                        ? "Run it with the request itself: " + FillCall(declaredCall.Trim(), context) + "."
                        : "Put the request itself in its place."));
            }
            args = SplitJoinedOptions(args, out IReadOnlyList<string> joined);
            SkillToolResult ran = context.ScriptRunner.Run(skill, path, args, onOutput, ReadPackagesArgument(call));
            if (joined.Count == 0)
                return ran;
            // Said, so the model learns the shape: one array element per argument.
            return ran with
            {
                Content = ran.Content + "\n\n[TensorSharp host] Each of " + string.Join(", ", joined.Select(j => JsonSerializer.Serialize(j, ReadableArguments)))
                    + " was split into an option and its value, two arguments: give each argument its own array element, "
                    + "as in " + JsonSerializer.Serialize(SplitJoinedOptions(new[] { joined[0] }), ReadableArguments) + ".",
            };
        }

        /// <summary>
        /// Read a script argument vector, with one deliberately narrow repair for an
        /// attached filename. A scalar normally has shell-style tokenization, but local
        /// models also emit <c>args="my results.csv"</c> after copying the exact name
        /// from the attachment prompt. When the whole scalar is exactly one known input
        /// name, it is unambiguously one argument even though the model omitted quotes.
        /// </summary>
        /// <remarks>
        /// Do not apply this to an array: its item boundaries are already explicit. Do
        /// not search within a larger command line either; options and ordinary scalar
        /// arguments must retain <see cref="SkillScriptRunner.SplitArguments"/> semantics.
        /// </remarks>
        private static IReadOnlyList<string>? ReadRunArgumentList(
            ToolCall call, string name, IReadOnlyList<CodeInputFile> inputFiles)
        {
            if (call.Arguments == null || !call.Arguments.TryGetValue(name, out object? value) || value == null)
                return null;

            string? scalar = value switch
            {
                string text => text,
                JsonElement { ValueKind: JsonValueKind.String } element => element.GetString(),
                _ => null,
            };

            if (scalar != null && inputFiles != null)
            {
                string candidate = scalar.Trim();
                foreach (CodeInputFile input in inputFiles)
                {
                    string attachedName = Path.GetFileName(input.Name ?? string.Empty);
                    if (attachedName.Length > 0 && string.Equals(candidate, attachedName, StringComparison.Ordinal))
                        return new[] { attachedName };
                }
            }

            return ReadArgumentList(call, name);
        }

        /// <summary>
        /// An option and its value written as one element of an argument array —
        /// <c>args=["Nvidia stock", "--out notes.md"]</c> — split back into the two arguments
        /// a command line would have given. No option name holds whitespace, so such an
        /// element cannot have been meant as one argument; argparse read it as a missing
        /// <c>--out</c>, and a small model repeated the same call until the turn ended.
        /// An element with <c>=</c> in its option part (<c>--title=A B</c>) is left whole.
        /// </summary>
        internal static IReadOnlyList<string> SplitJoinedOptions(IReadOnlyList<string> arguments) =>
            SplitJoinedOptions(arguments, out _);

        /// <param name="arguments">The script's arguments.</param>
        /// <param name="joined">The elements that were split, as they were given.</param>
        internal static IReadOnlyList<string> SplitJoinedOptions(IReadOnlyList<string> arguments, out IReadOnlyList<string> joined)
        {
            List<string>? split = null;
            List<string>? given = null;
            for (int i = 0; i < arguments.Count; i++)
            {
                // Only the first whitespace after a bare option token: the rest stays one value
                // ("--title My Report" -> "--title", "My Report"). A quote or '=' before that
                // whitespace, or no whitespace at all, keeps the element whole.
                System.Text.RegularExpressions.Match option = JoinedOption.Match(arguments[i]);
                if (option.Success)
                {
                    split ??= arguments.Take(i).ToList();
                    (given ??= new List<string>()).Add(arguments[i]);
                    split.Add(option.Groups[1].Value);
                    split.Add(option.Groups[2].Value);
                }
                else
                {
                    split?.Add(arguments[i]);
                }
            }
            joined = (IReadOnlyList<string>?)given ?? Array.Empty<string>();
            return split ?? arguments;
        }

        private static readonly System.Text.RegularExpressions.Regex JoinedOption = new(
            @"^(--?[A-Za-z][\w-]*)\s+(\S.*?)\s*$",
            System.Text.RegularExpressions.RegexOptions.Singleline | System.Text.RegularExpressions.RegexOptions.CultureInvariant);

        /// <summary>
        /// The optional <c>packages</c> argument of <see cref="RunToolName"/>: a
        /// comma-separated string by declaration, an array in practice — the same two
        /// shapes a list-valued argument has to accept.
        /// </summary>
        private static IReadOnlyList<string>? ReadPackagesArgument(ToolCall call)
        {
            IReadOnlyList<string>? raw = ReadArgumentList(call, "packages");
            if (raw == null || raw.Count == 0)
                return null;

            List<string> names = raw
                .SelectMany(item => (item ?? string.Empty).Split(
                    new[] { ',', ';' }, StringSplitOptions.RemoveEmptyEntries))
                .Select(name => name.Trim())
                .Where(name => name.Length > 0)
                .ToList();
            return names.Count > 0 ? names : null;
        }

        /// <summary>
        /// Drop a leading <c>&lt;skill-name&gt;/</c> from a path.
        ///
        /// <para>
        /// Models routinely answer "read pdf's reference.md" with
        /// <c>path="pdf/reference.md"</c>, because that is how the file is spelled
        /// relative to the skills directory rather than relative to the skill. The path
        /// guard would reject it as "does not exist", the model would retry with the
        /// same shape, and the loop would burn its whole iteration budget. Accepting
        /// both spellings costs nothing and cannot widen the sandbox: the result is
        /// still resolved inside the same skill.
        /// </para>
        /// <para>
        /// Only a leading <c>./</c> is stripped alongside it. A <c>..</c> segment is
        /// deliberately left in place so <see cref="SkillPathGuard"/> rejects it with
        /// the message that says what actually happened — quietly rewriting
        /// <c>../other/SKILL.md</c> into a path inside this skill would be safe but
        /// would report "does not exist", teaching the model the file is missing rather
        /// than that it may not look there. Leading dots are otherwise preserved, since
        /// a skill may legitimately ship a dotfile.
        /// </para>
        /// </summary>
        /// <summary>
        /// Placeholders other agents' skills write for "this skill's directory" in a script
        /// path ("uv run {baseDir}/scripts/x.py"). A path inside a skill is already relative
        /// to it here, so the placeholder is dropped.
        /// </summary>
        private static readonly string[] SkillDirectoryPlaceholders =
        {
            "{baseDir}/", "{basedir}/", "{skillDir}/", "${CLAUDE_SKILL_DIR}/", "$CLAUDE_SKILL_DIR/",
            "${SKILL_DIR}/", "$SKILL_DIR/", "${SKILL_ROOT}/", "$SKILL_ROOT/", "{SKILL_DIR}/",
        };

        private static string StripSkillPrefix(string path, string skillId)
        {
            string normalized = path.Replace('\\', '/').Trim();
            foreach (string placeholder in SkillDirectoryPlaceholders)
            {
                if (normalized.StartsWith(placeholder, StringComparison.Ordinal))
                {
                    normalized = normalized.Substring(placeholder.Length);
                    break;
                }
            }
            while (normalized.StartsWith("./", StringComparison.Ordinal))
                normalized = normalized.Substring(2);

            string prefix = skillId + "/";
            return normalized.StartsWith(prefix, StringComparison.OrdinalIgnoreCase)
                ? normalized.Substring(prefix.Length)
                : normalized;
        }

        /// <summary>
        /// Read a string argument. Values arrive as <see cref="JsonElement"/>, boxed
        /// primitives or strings depending on which parser produced them, so every
        /// shape a model's arguments legitimately take is accepted.
        /// </summary>
        internal static string? ReadString(ToolCall call, string name)
        {
            if (call.Arguments == null || !call.Arguments.TryGetValue(name, out object? value) || value == null)
                return null;

            return value switch
            {
                string s => s,
                JsonElement { ValueKind: JsonValueKind.String } e => e.GetString(),
                JsonElement { ValueKind: JsonValueKind.Null } => null,
                JsonElement e => e.ToString(),
                _ => Convert.ToString(value, CultureInfo.InvariantCulture),
            };
        }

        /// <summary>
        /// Read the argument vector for <see cref="RunToolName"/>, accepting the shapes
        /// a model actually produces.
        ///
        /// <para>
        /// The declaration says <c>args</c> is a string, because
        /// <see cref="ToolParameter"/> cannot express an array — and models emit it as
        /// an array anyway, because that is what an argument list looks like. Observed
        /// on Gemma 4: given a string parameter it produced
        /// <c>skills_run{args:["2400"]}</c>, the read returned nothing, and the model
        /// gave up on the tool and did the arithmetic itself — getting a different
        /// answer from the script, which is precisely the failure running the script was
        /// meant to prevent. Both shapes are therefore accepted.
        /// </para>
        /// <para>
        /// An array's elements are used VERBATIM, one argument each: they have already
        /// been separated by the model, so re-splitting them on whitespace would break
        /// any argument containing a space. Qwen's XML parser preserves a parameter
        /// declared as a string even when it contains a JSON array. Decode that vector
        /// before considering shell-style splitting; otherwise brackets and commas
        /// become part of the command's arguments.
        /// </para>
        /// </summary>
        internal static IReadOnlyList<string>? ReadArgumentList(ToolCall call, string name)
        {
            if (call.Arguments == null || !call.Arguments.TryGetValue(name, out object? value) || value == null)
                return null;

            if (value is JsonElement { ValueKind: JsonValueKind.Array } array)
            {
                var items = new List<string>();
                foreach (JsonElement item in array.EnumerateArray())
                {
                    string? text = item.ValueKind switch
                    {
                        JsonValueKind.String => item.GetString(),
                        JsonValueKind.Null => null,
                        _ => item.GetRawText(),
                    };
                    if (text != null)
                        items.Add(text);
                }
                return items;
            }

            if (value is System.Collections.IEnumerable enumerable and not string)
            {
                var items = new List<string>();
                foreach (object? item in enumerable)
                {
                    string? text = item switch
                    {
                        null => null,
                        JsonElement { ValueKind: JsonValueKind.Null } => null,
                        JsonElement { ValueKind: JsonValueKind.String } e => e.GetString(),
                        JsonElement e => e.GetRawText(),
                        _ => Convert.ToString(item, CultureInfo.InvariantCulture),
                    };
                    if (text != null)
                        items.Add(text);
                }
                return items;
            }

            string? single = ReadString(call, name);
            if (string.IsNullOrWhiteSpace(single))
                return Array.Empty<string>();

            if (single.AsSpan().TrimStart().StartsWith("[", StringComparison.Ordinal))
            {
                const string guidance = "must be a valid JSON array of strings, or shell-style arguments "
                    + "with values containing spaces quoted. To pass literal text beginning with '[', quote that argument.";
                try
                {
                    using JsonDocument document = JsonDocument.Parse(single);
                    var items = new List<string>();
                    foreach (JsonElement item in document.RootElement.EnumerateArray())
                    {
                        if (item.ValueKind != JsonValueKind.String)
                            throw new FormatException($"'{name}' {guidance}");
                        items.Add(item.GetString()!);
                    }
                    return items;
                }
                catch (JsonException)
                {
                    throw new FormatException($"'{name}' {guidance}");
                }
            }

            return SkillScriptRunner.SplitArguments(single);
        }

        internal static long? ReadInt64(ToolCall call, string name)
        {
            if (call.Arguments == null || !call.Arguments.TryGetValue(name, out object? value) || value == null)
                return null;

            switch (value)
            {
                case long l: return l;
                case int i: return i;
                case double d: return (long)d;
                case JsonElement { ValueKind: JsonValueKind.Number } e when e.TryGetInt64(out long n): return n;
                case JsonElement { ValueKind: JsonValueKind.String } e
                    when long.TryParse(e.GetString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long p):
                    return p;
                case string s
                    when long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out long p):
                    return p;
                default:
                    return null;
            }
        }
    }

    /// <summary>The outcome of one skill tool call.</summary>
    /// <param name="Ok">False when the model was told what went wrong instead of being given content.</param>
    /// <param name="Content">The text to feed back as the tool result.</param>
    /// <param name="SkillId">Which skill was touched, for logging and for the UI trace. Null when none was.</param>
    /// <param name="ResourcePath">Which file was read or run. Null when none was.</param>
    public readonly record struct SkillToolResult(bool Ok, string Content, string? SkillId, string? ResourcePath)
    {
        /// <summary>
        /// Files the call produced and kept for the user, when it was a <c>shell</c> command.
        /// Carried structurally so a UI can show download links without depending on the
        /// model to repeat them. Empty for every other tool.
        /// </summary>
        public IReadOnlyList<SkillProducedFile> Files { get; init; } = Array.Empty<SkillProducedFile>();

        /// <summary>
        /// The file of a picture that belongs to the result and is shown to the model with <see cref="Content"/>
        /// (<see cref="ChatMessage.ImagePaths"/> of the tool message); null when there is none, or the model cannot
        /// see it (<see cref="SkillToolContext.KeepPicture"/>).
        /// </summary>
        public string? Picture { get; init; }

        internal static SkillToolResult Success(string content, string? skillId = null, string? path = null) =>
            new(true, content, skillId, path);

        internal static SkillToolResult Failure(string message) =>
            new(false, "Error: " + message, null, null);
    }

    /// <summary>
    /// What one conversation's skill tools may reach.
    ///
    /// <para>
    /// Scope is per-request, not global: a request that selected <c>pdf</c> can read
    /// <c>pdf</c> and anything else the host chose to advertise, and nothing else on
    /// the machine. Handing the whole registry to every request would let a prompt
    /// injected into one skill's <c>SKILL.md</c> pull the contents of another the
    /// user never enabled.
    /// </para>
    /// </summary>
    public sealed class SkillToolContext
    {
        /// <summary>Create a context over an explicit set of skills.</summary>
        public SkillToolContext(IReadOnlyList<Skill> reachable, int maxReadBytes = SkillTools.DefaultMaxReadBytes)
        {
            ArgumentNullException.ThrowIfNull(reachable);
            _reachable = reachable.ToArray();
            MaxReadBytes = maxReadBytes > 0 ? maxReadBytes : SkillTools.DefaultMaxReadBytes;
            _byId = new Dictionary<string, Skill>(reachable.Count, StringComparer.OrdinalIgnoreCase);
            foreach (Skill skill in reachable)
                _byId[skill.Id] = skill;
        }

        private readonly Dictionary<string, Skill> _byId;
        private readonly object _scopeGate = new();
        private volatile IReadOnlyList<Skill> _reachable;

        /// <summary>Every skill this conversation may read from, sorted by id.</summary>
        public IReadOnlyList<Skill> Reachable => _reachable;

        /// <summary>Network discovery and installation explicitly enabled for this request.</summary>
        public SkillMarketplaceSession? Marketplace { get; init; }

        /// <summary>
        /// The user's latest message, as written, set by the tool loop when a turn starts. A tool
        /// reads it only to tell what the user asked for by name (an exact hub package), never
        /// to guess intent; null when the host's loop does not set it.
        /// </summary>
        public string? UserRequest { get; set; }

        private IReadOnlyList<ProvidedTool> _provided = Array.Empty<ProvidedTool>();

        /// <summary>
        /// Declare the tools the reachable skills provide (<see cref="ProvidedTool"/>) for this
        /// request, under names none of <paramref name="takenNames"/> has; empty when skill
        /// scripts cannot run here or no reachable skill that runs here declares one.
        /// </summary>
        public IReadOnlyList<ToolFunction> OfferProvidedTools(IEnumerable<string?> takenNames)
        {
            _provided = ProvidedTool.For(this, takenNames.Where(n => !string.IsNullOrEmpty(n)).Select(n => n!));
            return _provided.Select(tool => tool.Declare()).ToArray();
        }

        /// <summary>Whether <paramref name="name"/> is one of this request's provided tools.</summary>
        public bool IsProvidedTool(string? name) => ProvidedToolNamed(name) != null;

        /// <summary>
        /// The operator's MCP servers (<c>--mcp-config</c>) when this request offers their tools;
        /// null when it does not.
        /// </summary>
        public Mcp.McpToolHost? Mcp { get; set; }

        /// <summary>
        /// Takes the bytes of a picture that a tool returned and gives the file to show the model, or null for one it
        /// cannot see. Set by a host whose loaded model sees pictures and whose prompt can hold one in a tool's result;
        /// null otherwise, and the model gets the result's text alone.
        /// </summary>
        public Func<byte[], string?>? KeepPicture { get; set; }

        /// <summary>
        /// The conversation of this request, by any name that all its requests have and no other's: what one has looked
        /// at with a tool is not what another one means. A host that does not set it gives each request its own.
        /// </summary>
        public string Conversation { get; set; } = Guid.NewGuid().ToString("N");

        /// <summary>Whether <paramref name="name"/> is a tool of an MCP server this request offers.</summary>
        public bool IsMcpTool(string? name) => Mcp?.Owns(name) == true;

        internal ProvidedTool? ProvidedToolNamed(string? name) =>
            name == null ? null : _provided.FirstOrDefault(tool => string.Equals(tool.Name, name, StringComparison.Ordinal));

        /// <summary>The latest user message with text in <paramref name="messages"/>, or null.</summary>
        public static string? LatestUserText(IEnumerable<ChatMessage>? messages) =>
            messages?.LastOrDefault(m => m != null && string.Equals(m.Role, "user", StringComparison.OrdinalIgnoreCase)
                && !string.IsNullOrWhiteSpace(m.Content))?.Content;

        /// <summary>Grant only the skill this request installed; never rescan another request's scope.</summary>
        internal void GrantInstalled(Skill skill)
        {
            lock (_scopeGate)
            {
                _byId[skill.Id] = skill;
                _reachable = _byId.Values.OrderBy(s => s.Id, StringComparer.Ordinal).ToArray();
            }
        }

        /// <summary>Ceiling on one read's returned bytes.</summary>
        public int MaxReadBytes { get; }

        /// <summary>Read-only knowledge access restricted to collections explicitly selected for this request.</summary>
        public Knowledge.KnowledgeToolScope? Knowledge { get; set; }
        public StudioToolScope? Studio { get; set; }
        /// <summary>Children share source permissions and provenance, but not the evidence
        /// their own conversation has seen. Null uses the root scope's eager evidence.</summary>
        public Knowledge.KnowledgeRetrievalProgress? KnowledgeRetrieval { get; init; }

        /// <summary>
        /// Set to enable <see cref="SkillTools.RunToolName"/>. Null — the default —
        /// means the tool is not offered and, if a model calls it anyway, it is told the
        /// host does not run scripts.
        /// </summary>
        public ISkillScriptRunner? ScriptRunner { get; init; }

        /// <summary>
        /// Runs code the model wrote, when the host allows it. Null when it does not, and
        /// the model is told so rather than left waiting.
        /// </summary>
        public ICodeRunner? CodeRunner { get; init; }

        /// <summary>
        /// Files the user attached to this conversation, staged into every
        /// working directory so a command can open them by
        /// name instead of re-typing their content into the source.
        /// </summary>
        public IReadOnlyList<CodeInputFile> CodeInputFiles { get; init; } = Array.Empty<CodeInputFile>();

        /// <summary>
        /// The session's persistent workspace, shared by <c>shell</c> and skill
        /// scripts so a pipeline's steps see each other's files. Null on hosts that keep
        /// the original call-scoped scratch.
        /// </summary>
        public SessionWorkspace? Workspace { get; init; }

        /// <summary>Look up a skill by the name the model used, with a message it can act on when there is no match.</summary>
        public bool TryResolve(string name, out Skill? skill, out string? error)
        {
            string key = (name ?? string.Empty).Trim();
            lock (_scopeGate)
            {
                if (_byId.TryGetValue(key, out skill))
                {
                    error = null;
                    return true;
                }
                // A hub package this request installed, named by its selector rather than
                // by the id it was installed as.
                if (Marketplace?.TryInstalledAs(key, out string installedId) == true
                    && _byId.TryGetValue(installedId, out skill))
                {
                    error = null;
                    return true;
                }
            }

            skill = null;
            // A skills_search result is not an installed skill. Say how to install it — the
            // generic "no such skill" answer here is what left a model that had found the
            // right skill with no way to use it.
            if (Marketplace?.FindHit(key) is { } hit)
            {
                error = Marketplace.CanInstall
                    ? $"'{key}' is a skills_search result, not an installed skill. Install it first with "
                      + SkillMarketplaceTools.InstallCall(hit.Package) + "; that returns its instructions."
                    : $"'{key}' is a skills_search result, and this host's skill library is read-only, so it cannot be installed here.";
                return false;
            }
            error = Reachable.Count == 0
                ? $"No skill called '{key}' is available; this conversation has no skills."
                : $"No skill called '{key}' is available. Available skills: "
                  + string.Join(", ", Reachable.Select(s => s.Id)) + ".";
            return false;
        }
    }

    /// <summary>
    /// Runs a skill's bundled script. Implemented by hosts that opt into script
    /// execution; the core never provides a default, so the safe behaviour is what
    /// happens when nobody wires one up.
    /// </summary>
    public interface ISkillScriptRunner
    {
        /// <summary>Whether this runner can preserve confinement in a child workspace.</summary>
        bool CanForkForWorkspace => false;

        /// <summary>Clone the runner with a child workspace and no broader permissions.</summary>
        ISkillScriptRunner? ForkForWorkspace(SessionWorkspace workspace, ICodeRunner? packageInstaller) => null;

        /// <summary>
        /// Run <paramref name="relativePath"/> inside <paramref name="skill"/>.
        /// Implementations must resolve the path through
        /// <see cref="SkillPathGuard"/>, bound the runtime and the captured output, and
        /// return a failure result rather than throwing.
        /// </summary>
        /// <param name="onOutput">
        /// Live tap: called per stdout/stderr line while the script runs, so a host can
        /// stream progress. May be called from other threads; null taps nothing.
        /// </param>
        /// <param name="packages">
        /// Dependencies to set up in the session environment before the script runs, on
        /// hosts that can install. Beyond these, an implementation may auto-install
        /// whatever import the script then still fails on.
        /// </param>
        SkillToolResult Run(
            Skill skill, string relativePath, IReadOnlyList<string> arguments,
            Action<string>? onOutput = null, IReadOnlyList<string>? packages = null);
    }
}
