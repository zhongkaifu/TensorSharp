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
using Microsoft.Extensions.Logging;
using TensorSharp.AgentHost.CodeExec;
using TensorSharp.AgentHost.Agents;
using TensorSharp.AgentHost.Skills;
using TensorSharp.AgentHost.Knowledge;
using TensorSharp.Chat;
using TensorSharp.Server.Hosting;

namespace TensorSharp.Server.Skills
{
    /// <summary>
    /// Everything one chat request needs in order to be answered with skills:
    /// which skills it selected, the text to put in front of the model, the tools to
    /// offer alongside the caller's, and the sandbox those tools run in.
    ///
    /// <para>
    /// One type shared by all four chat surfaces — <c>/v1/chat/completions</c>,
    /// <c>/v1/responses</c>, Ollama's <c>/api/chat</c> and the Web UI's — because the
    /// only thing that differs between them is where the <c>skills</c> array is read
    /// from. Duplicating the resolution, the budget and the capability check per
    /// protocol is exactly how three of the four end up subtly different, and a
    /// mismatch here is invisible: the request still succeeds, the model just never
    /// sees the skill.
    /// </para>
    /// </summary>
    internal sealed class SkillRequestPlan
    {
        private SkillRequestPlan(
            SkillPlan prompt,
            IReadOnlyList<Skill> selected,
            SkillToolContext toolContext,
            List<ToolFunction> tools,
            SkillAgentLoopOptions loopOptions,
            bool toolsOffered,
            IReadOnlyCollection<ToolFunction>? clientTools)
        {
            Prompt = prompt;
            Selected = selected;
            ToolContext = toolContext;
            Tools = tools;
            LoopOptions = loopOptions;
            ToolsOffered = toolsOffered;
            ClientTools = clientTools ?? Array.Empty<ToolFunction>();
        }

        /// <summary>The rendered instruction block and what went into it.</summary>
        public SkillPlan Prompt { get; }

        /// <summary>The skills the request named, resolved and sorted.</summary>
        public IReadOnlyList<Skill> Selected { get; }

        /// <summary>The sandbox the built-in tools resolve paths in.</summary>
        public SkillToolContext ToolContext { get; }

        /// <summary>The caller's tools plus the built-in skill tools, or the caller's alone.</summary>
        public List<ToolFunction> Tools { get; }

        /// <summary>
        /// The caller's OWN tools, kept apart from <see cref="Tools"/>.
        ///
        /// <para>
        /// This is what the loop partitions on, and it must not be the merged list. A
        /// tool THIS host declares but does not recognise has to end up in the loop's
        /// "nobody can answer this" bucket, where the model is told so and gets another
        /// round; matching it against the merged roster would call it the caller's and
        /// hand it to a client with no implementation — which is precisely how
        /// <c>list_files</c> ended turns with nothing rendered at all.
        /// </para>
        /// </summary>
        public IReadOnlyCollection<ToolFunction> ClientTools { get; }

        /// <summary>Bounds for the disclosure loop.</summary>
        public SkillAgentLoopOptions LoopOptions { get; }

        /// <summary>
        /// False when the model's chat format cannot carry tool declarations, so the
        /// skill body was written into the prompt instead and no loop will run.
        /// </summary>
        public bool ToolsOffered { get; }

        /// <summary>
        /// Every skill file the model actually read, appended as the loop runs. The Web
        /// UI drains this to stream a trace; the audit log reports it at the end.
        /// </summary>
        public List<SkillToolInvocation> Invocations { get; } = new();

        /// <summary>
        /// The calls of this turn whose repeat cannot return anything new (<see cref="SkillChatLoop.RepeatKey"/>): the
        /// skill files read, and the coordination calls that failed their checks. A plan lives for one turn; the next
        /// turn's history no longer holds the tool results, so it starts over.
        /// </summary>
        internal Dictionary<string, RepeatedToolCall> TurnCalls { get; } = new(StringComparer.Ordinal);

        /// <summary>How many calls of MCP tools this turn has made. What they change (a file saved in an editor, a download) can lie outside the workspace,
        /// so a command that is run again after one is not a repeat.</summary>
        internal int McpCalls { get; set; }

        /// <summary>The model made such a call again after being told it was a repeat: it is stuck, and the loop stops
        /// answering tools for this turn.</summary>
        internal bool StuckRepeating { get; set; }

        /// <summary>What the user says to this turn while it runs, or null where nobody can.</summary>
        internal TurnAdditions? Additions { get; set; }

        internal MultiAgentOptions? MultiAgent { get; private set; }
        internal MultiAgentSession? Agents { get; set; }

        /// <summary>
        /// Optional, host-owned proof that a routed workflow produced its promised
        /// deliverable. Null for every ordinary skill/code request. Kept on the plan so
        /// the loop that decides whether an answer is final can enforce it before any
        /// unverified success text reaches the client.
        /// </summary>
        internal WorkspaceArtifactCompletionRequirement CompletionRequirement { get; set; }

        /// <summary>Explicit terminal recovery after a knowledge turn exhausted reasoning
        /// without an answer. Only the final answer generation remains; ordinary retrieval
        /// completion does not set this and continues to permit requested code work.</summary>
        internal bool KnowledgeAnswerRecovery { get; set; }

        /// <summary>
        /// Each attachment's upload path to the name the code tools stage it under, set by
        /// the adapter that staged them and named them on their messages
        /// (<c>WebUiChatService</c>); null when nothing named them. Carried to every
        /// generation of the turn (<see cref="ChatTurnContext.StagedAttachmentNames"/>) so a
        /// note that replaces an earlier picture names the same file the message does.
        /// </summary>
        internal IReadOnlyDictionary<string, string>? StagedAttachmentNames { get; set; }

        /// <summary>
        /// True when the client of this turn can take shown answer text back, as the Web UI
        /// pages do with a whole-answer <c>replace</c>. The loop's parsers then stream text
        /// they cannot classify yet at once and retract it if it proves to be reasoning
        /// (<see cref="ChatStreamUpdate.RetractedPiece"/>); otherwise they hold it until it
        /// is decided, which is all an append-only API stream can take.
        /// </summary>
        internal bool ClientRetractsAnswerText { get; set; }

        /// <summary>
        /// True when the client of this turn streams each piece as it arrives and cannot take it
        /// back (an OpenAI, Ollama or Responses stream). The loop's parsers are then told so
        /// (<see cref="IOutputParser.StreamWithoutHolding"/>): a family that streams a reply it
        /// cannot classify yet as it is generated does so for this client too.
        /// </summary>
        internal bool ClientStreamsAppendOnly { get; set; }

        /// <summary>
        /// True when the client of this turn reads the reply only once it is whole (a
        /// non-streaming OpenAI, Ollama or Responses request). A round cut short (max_tokens,
        /// a thinking budget, the repetition guard) then reaches it as the round's API stream
        /// would have (<see cref="IOutputParser.StreamWithoutHolding"/>), as the adapter's own
        /// parse of a whole reply does (<c>ChatStreamCollector.Resolve</c>): for LFM3 the text
        /// before a stray <c>&lt;/think&gt;</c> stays in the content when the answer after it
        /// was cut. Such a round's pieces are held until the round ends, which a client that
        /// waits for the whole reply cannot tell.
        /// </summary>
        internal bool ClientReadsWholeReply { get; set; }

        private int _reasoningTokens;

        /// <summary>The reasoning tokens every generation of this turn has reported so far
        /// (<see cref="ChatStreamUpdate.ReasoningTokens"/>), for the turn's usage.</summary>
        internal int ReasoningTokens => System.Threading.Volatile.Read(ref _reasoningTokens);

        internal void AddReasoningTokens(int count)
        {
            if (count > 0) System.Threading.Interlocked.Add(ref _reasoningTokens, count);
        }

        /// <summary>
        /// The single artifact that passed the routed completion contract. Until this is
        /// set, adapters must not expose files captured by guarded invocations: a partial
        /// ZIP is useful evidence for repair, but it is not a user deliverable.
        /// </summary>
        internal SkillProducedFile? VerifiedArtifact { get; set; }

        /// <summary>
        /// True when this plan changes nothing about the request.
        ///
        /// <para>
        /// No longer the same question as "is the prompt empty". A code-only plan may
        /// carry tools even if a future architecture or host chooses not to render an
        /// instruction block. Reading the prompt alone would then report that plan as
        /// inert and invite a caller to drop it, silently disabling the feature.
        /// </para>
        /// </summary>
        public bool IsEmpty => Prompt.IsEmpty && !ToolsOffered;

        /// <summary>
        /// How much text one <c>skills_read</c> may return, for a model with
        /// <paramref name="contextTokens"/> of context.
        ///
        /// <para>
        /// The flat 48 KB default is a quarter of a 48k-token context and TWICE the
        /// whole context of an 8k one. Observed: a model with an 8,192-token window read
        /// a 17 KB SKILL.md, and the next round threw
        /// <c>PromptContextOverflowException</c> — "the protected prompt requires 10572
        /// tokens" — which ends the turn outright, discarding six rounds of work whose
        /// data was already fetched. The cap is therefore a quarter of the context, the
        /// same share <see cref="SkillPromptOptions.ResolvedBlockTokens"/> gives skill
        /// bodies, converted at the project's four-bytes-per-token approximation; a
        /// truncated read still tells the model how to continue from an offset.
        /// </para>
        /// <para>
        /// A model big enough for the old default keeps it exactly: 48k tokens and up
        /// are unchanged.
        /// </para>
        /// </summary>
        internal static int ReadCapFor(int contextTokens)
        {
            if (contextTokens <= 0)
                return SkillTools.DefaultMaxReadBytes;
            long bytes = (long)(contextTokens / 4) * SkillTextBudget.BytesPerToken;
            return (int)Math.Clamp(bytes, 8 * 1024, SkillTools.DefaultMaxReadBytes);
        }

        /// <summary>
        /// Default rounds for a plan that can also RUN code.
        ///
        /// <para>
        /// Eight was sized for progressive disclosure — read a skill, read two of its
        /// references, page through a long one — and it is generous for that. It is not
        /// the same activity as writing a program, running it, reading the traceback and
        /// fixing it, and the same counter gates both. Measured on the failure that
        /// prompted this: converting one README into an internal-comms document and then
        /// into a slide deck spent three rounds reading skills, two producing the
        /// document, and three on a deck the model was still debugging when the budget
        /// ran out — the very next generation held a correct program that was never run.
        /// </para>
        /// <para>
        /// Still bounded, and still one generation per round. An operator who names a
        /// number keeps it, in both directions.
        /// </para>
        /// </summary>
        private static int RoundsFor(ServerHostingOptions? options, bool offerCode, bool offerMcp = false)
        {
            int configured = options?.SkillsMaxRounds ?? 8;

            // No options at all is a host with no skills configuration — which is a
            // perfectly ordinary --code-exec deployment, and one with no operator
            // preference to respect. Only a number somebody actually set is left alone.
            return options is { SkillsMaxRoundsSpecified: true } ? configured
                : Math.Max(configured, SkillHostOptions.DefaultRoundsFor(offerCode, offerMcp));
        }

        /// <summary>Names the model may reach, for logging.</summary>
        public string DescribeSelection() =>
            Selected.Count == 0 ? "(none)" : string.Join(",", Selected.Select(s => s.Id));

        /// <summary>
        /// True when a request that gets this host's tools only on request asks for skills: it
        /// names skills, or sets <c>skills_discovery: true</c>. The operator's <c>--skill</c>
        /// selection and the discovery default do not count; they are defaults, and the
        /// request did not ask for them.
        /// </summary>
        internal static bool ClientRequestsSkills(IReadOnlyList<string>? requestedSkills, bool? discovery) =>
            requestedSkills is { Count: > 0 } || discovery == true;

        /// <summary>
        /// Build the plan for one request, or null when neither skills nor code execution
        /// changes anything about it.
        /// </summary>
        /// <param name="registry">The server's skills. Null when the feature is off.</param>
        /// <param name="requestedSkills">The request's <c>skills</c> array, or null.</param>
        /// <param name="discovery">
        /// The request's <c>skills_discovery</c> flag. Null follows the server default,
        /// which advertises the rest of the registry so the model can pick up a skill
        /// the caller did not think to name.
        /// </param>
        /// <param name="clientTools">The caller's own tools. Not modified.</param>
        /// <param name="architecture">
        /// The loaded model's <c>general.architecture</c>. Decides whether tools can be
        /// offered at all — Mistral 3 discards tool declarations and tool results.
        /// </param>
        /// <param name="contextTokens">The model's context length, for budgeting. Zero when unknown.</param>
        /// <param name="options">Server configuration.</param>
        /// <param name="allowTools">
        /// False to deliver skills WITHOUT the built-in tools, writing the selected
        /// bodies into the prompt instead.
        ///
        /// <para>
        /// The caller that needs this is a structured-output request. Its grammar
        /// constrains every generated token to the schema, so a round in which the model
        /// wanted to call <c>skills_read</c> could not produce the call, and the loop
        /// would never terminate usefully. Refusing the combination outright would be
        /// the easy answer; delivering the instructions up front instead means
        /// <c>response_format</c> and <c>skills</c> compose, at the cost of progressive
        /// disclosure for that one request.
        /// </para>
        /// </param>
        /// <param name="unknown">Names the registry does not have. A caller should reject the request.</param>
        /// <param name="codeInputFiles">
        /// Files the user attached to the conversation, for the shell tool to stage into
        /// the program's working directory. They are NOT named in any declaration: the
        /// declarations sit inside the prefix every conversation shares, so the names are
        /// carried on the messages that attached them instead
        /// (<c>ChatHistoryPreparer.AnnotateAttachmentNames</c>).
        /// </param>
        /// <param name="workspace">
        /// The request/session workspace, shared by <c>shell</c> and skill scripts. Null
        /// on hosts that keep call-scoped scratch.
        /// </param>
        /// <param name="captureProducedFiles">
        /// How files a skill script produced become user-downloadable. Only used
        /// together with <paramref name="workspace"/>.
        /// </param>
        /// <param name="hostToolsOnRequestOnly">
        /// True for a request that gets this host's own tools only when it asks for them: every
        /// request on the OpenAI-, Anthropic- and Ollama-compatible endpoints, with or without
        /// tools of its own. Such a request gets the skills catalog, the skill tools and the
        /// shell only when it asks for skills (<see cref="ClientRequestsSkills"/>), the sub-agent
        /// tools only with <c>multi_agent: true</c>, and MCP tools only from the servers it names
        /// in a non-empty <c>mcp_servers</c>; the operator's <c>--skill</c> selection is not
        /// inherited unless it asks for skills. Knowledge collections the request names still
        /// apply. The Web UI never sets this: its tools are this host's.
        ///
        /// <para>
        /// Two measurements set the rule. A client that runs its own tool loop (pi, issue #285):
        /// the merged skills catalog and host tools doubled every turn's prompt (3,798 to 6,843
        /// tokens for "hello") and a 4B model asked the host to read a file called
        /// <c>skills_list</c> eight times before answering that it could not see the file. A
        /// plain completion without tools (PC Watch's five-engine comparison, 2026-12-14):
        /// TensorSharp reported about 5,270 prompt tokens for a prompt the other engines counted
        /// at about 1,900: about 3,350 tokens of host instructions and tool declarations the
        /// caller never asked for.
        /// </para>
        /// </param>
        public static SkillRequestPlan Create(
            SkillRegistry registry,
            IReadOnlyList<string>? requestedSkills,
            bool? discovery,
            List<ToolFunction>? clientTools,
            string architecture,
            int contextTokens,
            ServerHostingOptions options,
            out IReadOnlyList<string> unknown,
            bool allowTools = true,
            ICodeRunner? codeRunner = null,
            IReadOnlyList<CodeInputFile>? codeInputFiles = null,
            SessionWorkspace? workspace = null,
            WorkspaceFileCapture? captureProducedFiles = null,
            ILogger? logger = null,
            bool? multiAgent = null,
            KnowledgeToolScope? knowledge = null,
            StudioToolScope? studio = null,
            bool hostToolsOnRequestOnly = false,
            IReadOnlyList<string>? mcpServers = null)
        {
            if (hostToolsOnRequestOnly)
            {
                if (!ClientRequestsSkills(requestedSkills, discovery))
                {
                    // An explicit "none": the operator's --skill selection is not
                    // inherited, nothing is advertised, and no shell rides along.
                    requestedSkills = Array.Empty<string>();
                    codeRunner = null;
                }
                // Named skills are offered; the rest of the catalog only on request.
                discovery ??= false;
                multiAgent = multiAgent == true;
            }

            SkillRequestPlan plan = CreateCore(registry, requestedSkills, discovery, clientTools,
                architecture, contextTokens, options, out unknown, allowTools, codeRunner,
                codeInputFiles, workspace, captureProducedFiles, logger);
            // Retrieval remains available when skills and code execution are disabled.
            // The read-only capability carries only the collections explicitly selected
            // by this request; neither the model nor a child agent can widen it.
            if (unknown.Count == 0 && knowledge != null && allowTools
                && SkillCapabilities.For(architecture).ToolsRendered)
            {
                plan ??= new SkillRequestPlan(SkillPlan.Empty, Array.Empty<Skill>(),
                    new SkillToolContext(Array.Empty<Skill>()) { Workspace = workspace },
                    clientTools?.ToList() ?? new List<ToolFunction>(),
                    new SkillAgentLoopOptions { MaxRounds = RoundsFor(options, false),
                        ToolResultsAreRendered = SkillCapabilities.For(architecture).ToolResultsRendered },
                    toolsOffered: true, clientTools);
                plan.ToolContext.Knowledge = knowledge;
                plan = new SkillRequestPlan(plan.Prompt, plan.Selected, plan.ToolContext,
                    KnowledgeTools.Merge(plan.Tools), plan.LoopOptions, toolsOffered: true, plan.ClientTools);
            }
            if (unknown.Count == 0 && studio != null && allowTools && SkillCapabilities.For(architecture).ToolsRendered)
            {
                plan ??= new SkillRequestPlan(SkillPlan.Empty, Array.Empty<Skill>(),
                    new SkillToolContext(Array.Empty<Skill>()), new List<ToolFunction>(),
                    new SkillAgentLoopOptions { MaxRounds = 8, ToolResultsAreRendered = SkillCapabilities.For(architecture).ToolResultsRendered },
                    toolsOffered: true, clientTools);
                plan.ToolContext.Studio = studio;
                plan = new SkillRequestPlan(plan.Prompt with { Instructions = plan.Prompt.Instructions + StudioTools.WorkflowInstructions }, plan.Selected, plan.ToolContext,
                    StudioTools.Merge(plan.Tools), plan.LoopOptions, toolsOffered: true, plan.ClientTools);
            }
            // The host's MCP servers (--mcp, --mcp-config, the Web UI's list, the ones restored from
            // ~/.tensorsharp/mcp-servers.json): their tools ride beside the host's own, answered by calling
            // the server - every server's, or only those the request names in mcp_servers. Like every host
            // tool they reach a request that gets host tools only on request just from the servers it names.
            if (unknown.Count == 0 && allowTools
                && (!hostToolsOnRequestOnly || mcpServers is { Count: > 0 })
                && options?.Mcp is { } host
                && (mcpServers == null ? host : host.Only(mcpServers)) is { HasTools: true } mcp
                && SkillCapabilities.For(architecture).ToolsRendered)
            {
                plan ??= new SkillRequestPlan(SkillPlan.Empty, Array.Empty<Skill>(),
                    new SkillToolContext(Array.Empty<Skill>(), ReadCapFor(contextTokens))
                    {
                        Workspace = workspace,
                        CodeInputFiles = codeInputFiles ?? Array.Empty<CodeInputFile>(),
                    },
                    clientTools == null ? new List<ToolFunction>() : new List<ToolFunction>(clientTools),
                    new SkillAgentLoopOptions { ToolResultsAreRendered = SkillCapabilities.For(architecture).ToolResultsRendered },
                    toolsOffered: true, clientTools);
                plan.ToolContext.Mcp = mcp;
                plan = new SkillRequestPlan(plan.Prompt, plan.Selected, plan.ToolContext,
                    MergeMcpTools(plan.Tools, mcp, logger),
                    plan.LoopOptions with { MaxRounds = RoundsFor(options, offerCode: false, offerMcp: true) }, toolsOffered: true, plan.ClientTools)
                    { MultiAgent = plan.MultiAgent };
            }
            if (unknown.Count > 0 || !allowTools || multiAgent == false
                || options?.MultiAgent is not { Enabled: true } agents
                || !SkillCapabilities.For(architecture).ToolsRendered)
                return plan;

            // Delegation is independent of the skills catalogue and code execution.
            // It adds no filesystem or network permissions to this request.
            plan ??= new SkillRequestPlan(SkillPlan.Empty, Array.Empty<Skill>(),
                new SkillToolContext(Array.Empty<Skill>())
                {
                    Workspace = workspace,
                    CodeInputFiles = codeInputFiles ?? Array.Empty<CodeInputFile>(),
                },
                clientTools == null ? new List<ToolFunction>() : new List<ToolFunction>(clientTools),
                new SkillAgentLoopOptions { MaxRounds = RoundsFor(options, false),
                    ToolResultsAreRendered = SkillCapabilities.For(architecture).ToolResultsRendered },
                toolsOffered: true, clientTools);
            List<ToolFunction> merged = MultiAgentTools.Merge(plan.Tools);
            plan = new SkillRequestPlan(plan.Prompt, plan.Selected, plan.ToolContext, merged,
                plan.LoopOptions, plan.ToolsOffered, plan.ClientTools) { MultiAgent = agents };
            return plan;
        }

        /// <summary>
        /// <paramref name="tools"/> with the MCP servers' declarations after them. A name the request
        /// already declares keeps that declaration (a client tool wins, as in <see cref="SkillTools.Merge"/>),
        /// and the shadowed MCP tool is reported.
        /// </summary>
        private static List<ToolFunction> MergeMcpTools(
            IReadOnlyList<ToolFunction> tools, TensorSharp.AgentHost.Mcp.McpToolHost mcp, ILogger? logger)
        {
            var merged = new List<ToolFunction>(tools);
            var taken = new HashSet<string>(tools.Select(tool => tool.Name), StringComparer.OrdinalIgnoreCase);
            foreach (ToolFunction declaration in mcp.Declarations)
            {
                if (taken.Add(declaration.Name))
                    merged.Add(declaration);
                else
                    logger?.LogWarning(LogEventIds.HostConfiguration,
                        "mcp.tool-shadowed name={ToolName} - the request's own tool definition wins", declaration.Name);
            }
            return merged;
        }

        private static SkillRequestPlan CreateCore(
            SkillRegistry registry,
            IReadOnlyList<string>? requestedSkills,
            bool? discovery,
            List<ToolFunction>? clientTools,
            string architecture,
            int contextTokens,
            ServerHostingOptions options,
            out IReadOnlyList<string> unknown,
            bool allowTools = true,
            ICodeRunner? codeRunner = null,
            IReadOnlyList<CodeInputFile>? codeInputFiles = null,
            SessionWorkspace? workspace = null,
            WorkspaceFileCapture? captureProducedFiles = null,
            ILogger? logger = null)
        {
            unknown = Array.Empty<string>();

            // Code execution is its own feature and must work with skills switched off
            // entirely, so it is decided before any of the skills gates below.
            bool offerCode = codeRunner is { CanRun: true } && allowTools;

            // The operator enabled --code-exec and this request could use it, but the
            // loaded family cannot carry tool declarations, so the shell tool is quietly not
            // offered. Say so once per family instead of never.
            if (offerCode && !SkillCapabilities.For(architecture).ToolsRendered)
                WarnCodeToolUnrenderable(logger, architecture);

            if (registry == null || options == null || !options.SkillsEnabled)
                return offerCode
                    ? CodeOnly(clientTools, architecture, codeRunner!, options, codeInputFiles, workspace)
                    : null;

            // A request that names no skills inherits the operator's --skill selection.
            // One that names skills REPLACES it rather than adding to it, so a client can
            // always narrow the selection - and an explicit empty array means "none",
            // which is the only way to opt out of an operator default per request.
            if (requestedSkills == null && options.DefaultSkills.Count > 0)
                requestedSkills = options.DefaultSkills;

            bool anythingRequested = requestedSkills != null && requestedSkills.Count > 0;
            // Presence is meaningful even when the list is empty: an explicit [] is
            // the request-level "no skills" switch documented above. Advertising the
            // full catalogue in that case still lets the model list/read/run every
            // skill and defeats the user's deselection. Code execution remains its own
            // capability and can still take the CodeOnly path below.
            bool explicitlyEmpty = requestedSkills is { Count: 0 };
            bool advertise = !explicitlyEmpty && (discovery ?? options.SkillsDiscovery);

            // No selection and nothing to advertise means skills are simply not part of
            // this request: no block, no tools, no behaviour change at all. That matters
            // beyond tidiness — declaring tools flips every adapter's output parser on
            // and is rejected alongside a structured-output format.
            if (!anythingRequested && (!advertise || registry.Skills.Count == 0))
            {
                return offerCode
                    ? CodeOnly(clientTools, architecture, codeRunner!, options, codeInputFiles, workspace)
                    : null;
            }

            IReadOnlyList<Skill> selected = registry.Resolve(requestedSkills, out unknown);
            if (unknown.Count > 0)
                return null;

            IReadOnlyList<Skill> catalog = advertise ? registry.Skills : Array.Empty<Skill>();

            SkillModelCapabilities capabilities = SkillCapabilities.For(architecture);
            bool offerTools = allowTools && capabilities.ToolsRendered;

            SkillPlan prompt = SkillPrompt.Plan(selected, catalog, new SkillPromptOptions
            {
                ContextTokens = contextTokens,
                ToolsAvailable = offerTools,
            });

            if (prompt.IsEmpty && !offerCode)
                return null;

            List<ToolFunction> tools = clientTools;
            var marketplace = offerTools
                ? SkillMarketplaceSession.Create(registry, prompt.Reachable, options.SkillsAllowNetwork)
                : null;
            if (offerTools)
            {
                tools = SkillTools.Merge(clientTools, options.SkillsAllowScripts, out IReadOnlyList<string> shadowed, marketplace);

                // A caller tool that shadows one of ours changes who answers a name the
                // model will use, and discarding this list meant nobody could see it had
                // happened. The CLI has always logged it; the server was silent.
                foreach (string name in shadowed)
                {
                    logger?.LogWarning(LogEventIds.HostConfiguration,
                        "skills.tool-shadowed name={ToolName} - the request's own tool definition wins", name);
                }
            }

            // the shell tool rides alongside the skills tools rather than replacing them: a
            // skill's instructions may well tell the model to compute something, and the
            // two are useful in the same turn.
            if (offerCode && offerTools)
                tools = AppendCodeTool(tools, codeRunner!, workspace, prompt.Reachable.Count());

            if (workspace != null && offerTools)
                DescribeSharedWorkspace(tools, codeRunner);

            var context = new SkillToolContext(prompt.Reachable.ToList(), ReadCapFor(contextTokens))
            {
                Marketplace = marketplace,
                ScriptRunner = options.SkillsAllowScripts && offerTools
                    ? new SkillScriptRunner(new SkillScriptRunnerOptions
                    {
                        Sandbox = options.SkillsSandbox,
                        AllowNetwork = options.SkillsAllowNetwork,
                        Workspace = workspace,
                        CaptureProducedFiles = captureProducedFiles,
                        PackageInstaller = codeRunner,
                        // The SAME thing that runs the model's own programs. Left unset
                        // this falls back to launching a child process, which is a
                        // different interpreter from the one the host staged packages
                        // into — so `skills_run scripts/make_pdf.py` answered
                        // "No module named 'reportlab'" while the shell tool imported it
                        // fine, and on iOS, where nothing can be spawned, no skill script
                        // could run at all. A host that says how it runs code is obeyed.
                        Backend = codeRunner?.Backend,
                    }, logger)
                    : null,
                CodeRunner = offerCode && offerTools ? codeRunner : null,
                CodeInputFiles = codeInputFiles ?? Array.Empty<CodeInputFile>(),
                Workspace = workspace,
            };

            // A tool a reachable skill provides (web_search for the research skill's WebSearch)
            // becomes a real tool with one string parameter, run through skills_run.
            if (offerTools && context.ScriptRunner != null
                && context.OfferProvidedTools(tools.Select(tool => tool.Name)) is { Count: > 0 } provided)
                tools = tools.Concat(provided).ToList();

            var loopOptions = new SkillAgentLoopOptions
            {
                MaxRounds = RoundsFor(options, offerCode),
                ToolResultsAreRendered = capabilities.ToolResultsRendered,
            };

            // The editing rules ride along with the skills block rather than replacing it.
            // A skill's instructions are about a task; these are about how to change a
            // file, and a turn that does both needs both. Appended AFTER the skills block
            // so a skill's own wording is what the model reads first.
            if (offerCode && offerTools && CodePlan(tools).Instructions is { Length: > 0 } editing)
                prompt = prompt with { Instructions = prompt.Instructions + "\n" + editing };

            // Just offerTools: the shell tool rides the same declaration channel as skills_read,
            // so a family that cannot carry declarations carries neither. There is no case
            // where code execution is offered while the skill tools are withheld.
            return new SkillRequestPlan(
                prompt, selected, context, tools, loopOptions, offerTools, clientTools);
        }

        /// <summary>
        /// The plan for a request that has no skills but may run code.
        ///
        /// <para>
        /// Code execution was asked for as its own feature, so it cannot depend on the
        /// skills machinery being configured — a host with <c>--code-exec</c> and no
        /// <c>--skills-dir</c> is a perfectly ordinary deployment.
        /// </para>
        /// <para>
        /// This used to inject NOTHING, on the reasoning that "the tool declaration says
        /// everything the model needs". That was a bet and it lost: with the patch tool
        /// declared and an emphatic prefer-a-patch paragraph in its description, models
        /// used it zero times across the runs where both it and the shell were offered,
        /// and re-typed whole files instead. <see cref="CodePrompt"/> is the experiment
        /// that had never been run — six lines, in the channel both reference
        /// implementations use heavily and this one had left empty.
        /// </para>
        /// </summary>
        private static SkillRequestPlan? CodeOnly(
            List<ToolFunction>? clientTools,
            string architecture,
            ICodeRunner codeRunner,
            ServerHostingOptions? options,
            IReadOnlyList<CodeInputFile>? codeInputFiles = null,
            SessionWorkspace? workspace = null)
        {
            SkillModelCapabilities capabilities = SkillCapabilities.For(architecture);
            if (!capabilities.ToolsRendered)
                return null;                       // nothing could parse the call back out

            List<ToolFunction> tools = AppendCodeTool(
                clientTools != null ? new List<ToolFunction>(clientTools) : new List<ToolFunction>(),
                codeRunner,
                workspace);

            if (workspace != null)
                DescribeSharedWorkspace(tools, codeRunner);

            var context = new SkillToolContext(Array.Empty<Skill>())
            {
                CodeRunner = codeRunner,
                CodeInputFiles = codeInputFiles ?? Array.Empty<CodeInputFile>(),
                Workspace = workspace,
            };

            return new SkillRequestPlan(
                CodePlan(tools),
                Array.Empty<Skill>(),
                context,
                tools,
                new SkillAgentLoopOptions
                {
                    // --skills-max-rounds bounds this too, on a host that may have no
                    // skills at all. One knob for "rounds the server answers itself" is
                    // the right shape; the flag's name is just narrower than its job.
                    MaxRounds = RoundsFor(options, offerCode: true),
                    ToolResultsAreRendered = capabilities.ToolResultsRendered,
                },
                toolsOffered: true,
                clientTools);
        }

        /// <summary>
        /// Tell the model, on the declarations themselves, that this conversation's
        /// tools share one persistent working directory. Without this it re-generates
        /// files it already has and re-installs packages every call.
        /// </summary>
        private static void DescribeSharedWorkspace(List<ToolFunction> tools, ICodeRunner? codeRunner)
        {
            // The shell declaration already states that the directory persists — it is
            // the shell's own central fact and belongs in its own description, not bolted
            // on per request. What still has to be said here is that SKILL SCRIPTS share
            // that directory, which the shell's declaration cannot know.
            ToolFunction scriptTool = tools.FirstOrDefault(t =>
                string.Equals(t?.Name, SkillTools.RunToolName, StringComparison.Ordinal));
            if (scriptTool == null)
                return;

            scriptTool.Description +=
                " Scripts run in this conversation's persistent working directory, the same one the "
                + SkillToolNames.Shell + " tool works in: files produced earlier are available by name.";

            // Dependencies take care of themselves on this host, and the model should
            // know that BEFORE it spends a round installing things by hand.
            if (codeRunner is { CanInstallPackages: true })
            {
                scriptTool.Description +=
                    " A script's missing Python/JavaScript dependencies are installed automatically "
                    + "and the script re-run - just run it. You may also name dependencies up front "
                    + "in 'packages' to skip the first failed attempt.";

                scriptTool.Parameters ??= new Dictionary<string, ToolParameter>();
                if (!scriptTool.Parameters.ContainsKey("packages"))
                {
                    scriptTool.Parameters["packages"] = new ToolParameter
                    {
                        Type = "string",
                        Description =
                            "Optional: packages to install into the session environment before the "
                            + "script runs, separated by commas - for example \"defusedxml, lxml\". "
                            + "Omit it to rely on automatic installation of whatever the script "
                            + "fails to import.",
                    };
                }
            }
        }

        /// <summary>
        /// The editing rules as a plan, derived from what was actually declared.
        ///
        /// <para>
        /// Read off the finished tool list rather than from the options that produced it,
        /// so the block can never name a tool the model was not given — the one failure
        /// worse than saying nothing, because a model cannot tell an inapplicable
        /// instruction from its own misreading of its tool list.
        /// </para>
        /// </summary>
        private static SkillPlan CodePlan(IReadOnlyList<ToolFunction> tools)
        {
            bool Declared(string name) =>
                tools.Any(t => string.Equals(t?.Name, name, StringComparison.Ordinal));

            string block = CodePrompt.Block(
                fileTools: Declared(SkillToolNames.ReadFile) && Declared(SkillToolNames.WriteFile),
                hasPatch: Declared(SkillToolNames.ApplyPatch));

            return block.Length == 0
                ? SkillPlan.Empty
                : SkillPlan.Empty with { Instructions = block, ApproximateTokens = block.Length / 4 };
        }

        private static List<ToolFunction> AppendCodeTool(
            List<ToolFunction>? tools, ICodeRunner runner,
            SessionWorkspace? workspace = null, int reachableSkills = 0)
        {
            var merged = tools != null ? new List<ToolFunction>(tools) : new List<ToolFunction>();
            // Whether anything the model does survives between calls on this request. It
            // decides both how the shell is described and whether apply_patch is offered
            // at all, so it is one value read once.
            bool persists = workspace != null;
            IReadOnlyList<ToolFunction> declarations = runner.DeclareTools(persists);
            if (declarations.Count == 0)
                return merged;

            // BY NAME, never by index. Everything below patches this declaration's
            // description — where attachments are, the skills on the module path — and
            // it was written as declarations[0] back when the shell was the first thing
            // declared. The moment the file tools went in
            // front of it, every attachment note and skill-import note would have landed
            // on read_file's description instead: it compiles, and the only place it
            // shows up is in what the model was told.
            ToolFunction? shell = declarations.FirstOrDefault(
                d => string.Equals(d?.Name, SkillToolNames.Shell, StringComparison.Ordinal));
            if (shell == null)
                return Merge(merged, declarations, persists);

            // Without a request/session workspace each command gets a throwaway directory
            // that is deleted when the call returns. The declaration is written for the
            // persistent case and
            // says so at length, and a model that believes it writes a file in one call and
            // reads it back in the next, finds nothing, and concludes its own program is
            // broken. Say what is actually true here, and do not offer apply_patch at all:
            // it needs a workspace and would refuse every call.
            // The declaration is BUILT for this case rather than edited afterwards — see
            // ShellTools.DeclareShell's `persists` parameter for what patching the prose
            // produced.

            // Where the user's attachments are, said the same way on every request. A
            // model that only saw an attachment's CONTENT inlined into the conversation
            // re-types that content into its program, abridged, so the declaration says
            // the file is there to open. Repeated on the 'command' parameter: that
            // description is what the model is reading while it writes the command, and
            // observed on gemma-4-E4B, a note only at the tail of the tool description
            // was not enough to stop the re-typing.
            //
            // The NAMES are not here. They were, once per request, and the declarations
            // are inside the prefix every conversation shares: on Qwen3.8 27B the
            // warm-up's 7,219-token prompt was matched only up to the shell's
            // description, so an image chat logged "reuse=0" and prefilled 8,345 tokens,
            // and every later attachment re-prefilled the whole chat from there. The
            // names now ride on the message that attached them
            // (ChatHistoryPreparer.AnnotateAttachmentNames), which a later turn
            // re-renders byte for byte.
            shell.Description +=
                " Files the user attaches are copied into this working directory under the names given in "
                + "the conversation; open them there instead of pasting their content.";
            if (shell.Parameters != null
                && shell.Parameters.TryGetValue("command", out ToolParameter commandParameter))
            {
                commandParameter.Description +=
                    " The user's attached files are in the working directory under the names given in the "
                    + "conversation: read them from there instead of pasting their content into a command.";
            }

            // A skill's bundled package is on the module search path, which the model
            // cannot discover by trying: observed spending a thousand seconds copying
            // slack-gif-creator's core/ package into its workspace file by file because
            // nothing said `import core.gif` would simply work.
            // Only when a skill is actually reachable. CodeOnly requests carry an empty
            // skill set, so SkillTools.ExecuteCode passes no skill directories and nothing
            // is on the module path — the promise was false for every code-only request,
            // and it is the kind of promise a model spends a round acting on.
            if (reachableSkills > 0)
            {
                shell.Description +=
                    " The bundled Python modules of the skills available here can be imported directly by "
                    + "a program you write (both a skill's own directory and its scripts/ folder are on "
                    + "the module path), so use them rather than copying their code.";
            }

            // A caller's own tool of the same name wins: it is theirs, they can service it,
            // and quietly shadowing it would break their request in order to add ours.
            // Shadowing is decided PER NAME. An early return on a clash with the first
            // declaration - as this once did - also withheld every other one, none of
            // which the caller had asked for: a client that happened to own a tool called
            // run_code lost four unrelated ones, silently.
            return Merge(merged, declarations, persists);
        }

        /// <summary>
        /// Add each declaration the caller does not already own.
        ///
        /// <para>
        /// The workspace-required tools are no longer filtered here by name. The RUNNER
        /// decides what a non-persistent endpoint gets, because it is the half that knows
        /// which of its tools need a workspace — a name-by-name skip in the caller could
        /// not survive a fourth such tool, and three were about to be added.
        /// </para>
        /// </summary>
        private static List<ToolFunction> Merge(
            List<ToolFunction> merged, IReadOnlyList<ToolFunction> declarations, bool persists)
        {
            foreach (ToolFunction declaration in declarations)
            {
                if (!merged.Any(t => string.Equals(t?.Name, declaration.Name, StringComparison.OrdinalIgnoreCase)))
                    merged.Add(declaration);
            }
            return merged;
        }

        /// <summary>
        /// Families that already got the shell-suppressed warning. Keyed by
        /// architecture so a model switch onto another declaration-less family reports
        /// again, while a busy server says it once rather than per request.
        /// </summary>
        private static readonly HashSet<string> WarnedCodeUnrenderable = new(StringComparer.OrdinalIgnoreCase);

        private static void WarnCodeToolUnrenderable(ILogger? logger, string architecture)
        {
            if (logger == null)
                return;
            lock (WarnedCodeUnrenderable)
            {
                if (!WarnedCodeUnrenderable.Add(architecture ?? string.Empty))
                    return;
            }
            logger.LogWarning(LogEventIds.HostConfiguration,
                "--code-exec is on, but the '{Architecture}' model family cannot carry tool declarations, " +
                "so the shell tool is NOT offered on its requests: the model answers without executing code. " +
                "Load a tool-capable model to use code execution. Reported once.",
                string.IsNullOrEmpty(architecture) ? "(unknown)" : architecture);
        }

        /// <summary>
        /// Put the instruction block in front of <paramref name="messages"/>, returning
        /// a new list. Composes with <see cref="StructuredOutputPrompt.Apply"/>: both
        /// merge into the leading system message, and both leave their input alone.
        /// </summary>
        public List<ChatMessage> Apply(List<ChatMessage> messages) => SkillPrompt.Apply(messages, Prompt);
    }

    /// <summary>A call of this turn whose repeat cannot return anything new, and how often the model asked for it again.</summary>
    internal sealed class RepeatedToolCall
    {
        public string Tool { get; init; }
        public string SkillId { get; init; }
        public string Path { get; init; }
        /// <summary>The error the call returned, or null for a skill file that was read.</summary>
        public string Error { get; init; }
        /// <summary>A call answered from its first result whatever that was (a search, a shell command).</summary>
        public bool AnyResult { get; init; }
        public int AskedAgain { get; set; }
    }
}
