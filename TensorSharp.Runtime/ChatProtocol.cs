// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Text;

namespace TensorSharp.Runtime
{
    /// <summary>Everything a chat renderer is given for one prompt.</summary>
    /// <param name="ReasoningEffort">The request's <c>reasoning_effort</c> level, or null
    /// for the family's default. See <see cref="Runtime.ReasoningEffort"/>.</param>
    /// <param name="GgufTemplate">The chat template embedded in the model file, or null
    /// when there is none (or the caller has none to give). One architecture name can
    /// ship more than one turn format - <c>nemotron_h</c> covers both the ChatML Nemotron 3
    /// Nano/Omni checkpoints and the <c>&lt;SPECIAL_10&gt;</c>/<c>&lt;SPECIAL_11&gt;</c>
    /// Nemotron-H Reasoning-128K ones - so a renderer may need it to pick the format.</param>
    public sealed record ChatRenderRequest(
        List<ChatMessage> Messages,
        bool AddGenerationPrompt,
        string? Architecture,
        List<ToolFunction>? Tools,
        bool EnableThinking,
        string? ReasoningEffort = null,
        string? GgufTemplate = null);

    /// <summary>
    /// Whether a family may reuse a past TOOL-CALLING round's exact generated tokens
    /// instead of asking its chat template to reconstruct that round.
    ///
    /// <para>
    /// Splicing is the only lossless way to reproduce what the live KV cache holds -
    /// reasoning channel, call syntax, whitespace and tokenization all included - but
    /// it costs the structured <see cref="ChatMessage.ToolCalls"/> field, which some
    /// templates read in order to render or address the tool RESULT that follows. The
    /// two effects pull in opposite directions, so each family declares which one it
    /// can afford.
    /// </para>
    /// </summary>
    public enum ToolCallRawSplicing
    {
        /// <summary>
        /// Never splice a tool-calling round. The template reconstructs it; where the
        /// template cannot, that round re-prefills. The safe default.
        /// </summary>
        Never = 0,

        /// <summary>
        /// Always splice. For families whose tool-result framing depends only on the
        /// <c>role: "tool"</c> message itself and never on the preceding assistant's
        /// structured tool calls - Qwen 3.5 / 3.6.
        /// </summary>
        Always,

        /// <summary>
        /// Splice only when the ACTIVE template demonstrably failed to reproduce the
        /// round, AND splicing it does not drop any tool result from the prompt.
        ///
        /// <para>
        /// Gemma 4 needs this because two different chat templates ship under one
        /// architecture name. The canonical (2026-07-09) template re-renders the round's
        /// thinking channel from <c>reasoning</c> and folds the tool result INTO the same
        /// model turn, gated on <c>tool_calls</c> - blanking that field there deletes
        /// every tool result from the prompt. Earlier builds (and the community
        /// fine-tunes carrying their template) have no reasoning branch at all and render
        /// <c>role: "tool"</c> as its own <c>&lt;|turn&gt;tool</c> turn - so there the
        /// round's whole thought channel is lost on re-render and splicing is both safe
        /// and necessary. Which template a GGUF carries is not knowable from the
        /// architecture name, so the renderer decides per prompt.
        /// </para>
        /// </summary>
        WhenTemplateLosesTheRound,
    }

    /// <summary>
    /// One model family's CHAT PROTOCOL: how its prompts are framed, what media
    /// placeholders its template expects, and how its replies are parsed back apart.
    ///
    /// These four questions used to be answered by four separate chains of
    /// architecture-name comparisons spread across <see cref="ChatTemplate"/> and
    /// <see cref="OutputParserFactory"/> - about two dozen sites in all - so adding a
    /// family meant finding every one of them, and forgetting one failed quietly
    /// (an unparsed reply streams its own reasoning tags to the client as if they
    /// were the answer; a missing media placeholder silently discards the image).
    /// One entry per family answers all four together.
    ///
    /// Deliberately separate from <c>ModelArchitectureDescriptor</c>: a chat protocol
    /// is a text format, not a model. Several architectures share one (GLM-DSA and
    /// GLM-5.3-Flash), the same protocol serves names that have no loader at all
    /// (<c>qwen3vl</c>), and this assembly must not depend on TensorSharp.Models.
    /// </summary>
    public sealed class ChatProtocol
    {
        /// <summary>Canonical protocol id, for diagnostics.</summary>
        public required string Id { get; init; }

        /// <summary>Every <c>general.architecture</c> string this protocol serves.</summary>
        public required IReadOnlyList<string> Architectures { get; init; }

        /// <summary>
        /// Purpose-built renderer for this family. Null means the generic ChatML
        /// renderer, which is the fallback for anything unrecognised.
        /// </summary>
        public Func<ChatRenderRequest, string>? Render { get; init; }

        /// <summary>
        /// True when the GGUF-embedded Jinja template must be bypassed in favour of
        /// <see cref="Render"/>. Several families ship templates built on Jinja
        /// features the lightweight engine renders inconsistently (recursive macros,
        /// namespaces, <c>tojson</c>, dict walkers), and their formats are simple
        /// enough to render directly. A predicate rather than a flag because Qwen 3.5
        /// bypasses only when thinking is disabled.
        /// </summary>
        public Func<ChatRenderRequest, bool>? PreferOwnRenderer { get; init; }

        /// <summary>
        /// True when <see cref="Render"/> gives OpenAI's <c>developer</c> role a meaning of
        /// its own (Harmony's developer block, a user turn on GLM and DeepSeek 4, the
        /// leading instructions on Gemma 4 ...). For every other family the purpose-built
        /// renderer receives <c>developer</c> messages as <c>system</c> ones, which is
        /// what a client using that role means; see
        /// <see cref="ChatTemplate.MapDeveloperRoleToSystem"/>.
        /// </summary>
        public bool RendersDeveloperRole { get; init; }

        /// <summary>
        /// The conversation in the order in which the family's format writes it, where that is read off a reply's structured calls (Mistral 5 puts
        /// parallel results in the order of their calls). Settled before cached replies become their tokens
        /// (<see cref="Runtime.ToolCallRawSplicing"/>), which have no such calls. Null: as given.
        /// </summary>
        public Func<List<ChatMessage>, List<ChatMessage>>? OrderHistory { get; init; }

        /// <summary>
        /// Append the media placeholder tokens this family's template expects for one
        /// message, before its text content. Null for text-only protocols.
        ///
        /// Getting this wrong is silent: the encoder runs, and the embeddings are
        /// dropped because no placeholder marks where they go.
        /// </summary>
        public Action<ChatMessage, StringBuilder>? AppendMediaPlaceholders { get; init; }

        /// <summary>
        /// True when this family's GGUF template escapes the control tokens of caller-supplied text (Muse Spark and
        /// Muse-Glimmer 1.5 write <c>&lt;|</c> as <c>&lt; |</c>), so a media placeholder put into the text would be escaped
        /// with it and the image dropped without a word. Media then goes to the template as typed content parts
        /// (<see cref="TypedMediaParts"/>), a past turn's reasoning as <c>reasoning_content</c>, and the renderer looks for
        /// the user's text in its escaped spelling.
        /// </summary>
        public bool TemplateEscapesControlTokens { get; init; }

        /// <summary>
        /// The content-part types (<c>image</c>, <c>video</c>) of one message's media, in prompt order, for a protocol that
        /// passes typed parts (<see cref="TemplateEscapesControlTokens"/>). Null: one <c>video</c> part for a video message,
        /// else one <c>image</c> part an image.
        /// </summary>
        public Func<ChatMessage, IEnumerable<string>>? TypedMediaParts { get; init; }

        /// <summary>
        /// For a family that has the media of a tool's result somewhere else than in front of its text, where
        /// <see cref="AppendMediaPlaceholders"/> puts them: moves them in the prompt that its template rendered.
        /// </summary>
        public Func<string, string>? PlaceToolResultMedia { get; init; }

        /// <summary>Parser that turns this family's raw stream back into content,
        /// reasoning and tool calls. Null means the passthrough parser.</summary>
        public Func<IOutputParser>? CreateOutputParser { get; init; }

        /// <summary>
        /// The reply is unreadable without the parser, so it must run even when the
        /// caller did not ask for reasoning or tool calls - the framing tokens and the
        /// whole chain of thought would otherwise be streamed as the answer.
        /// </summary>
        public bool OutputParserAlwaysRequired { get; init; }

        /// <summary>
        /// The model opens every reply with the header of a message (<c>&lt;|channel|&gt;analysis&lt;|message|&gt;</c>), unless the prompt
        /// already wrote it.
        /// </summary>
        public bool RepliesOpenWithHeader { get; init; }

        /// <summary>
        /// Whether a reply begins with several tokens that no client sees: the header of its first message, or of its reasoning where
        /// the model opens that itself (<see cref="ThinkingBudgetOpenToken"/>). Its first token is then not its first text.
        /// </summary>
        /// <param name="enableThinking">The request reasons.</param>
        /// <param name="generationSuffix">What the prompt wrote of the reply (<see cref="DirectAnswerGenerationSuffix"/>).</param>
        public bool ReplyOpensUnseen(bool enableThinking, string? generationSuffix)
            => string.IsNullOrEmpty(generationSuffix) && (RepliesOpenWithHeader || (enableThinking && ThinkingBudgetOpenToken != null));

        /// <summary>
        /// Use the protocol parser to identify reasoning for the thinking budget.
        /// Routed formats such as Muse-Glimmer have several self, tool, and user
        /// messages in one reply; counting until a generic reasoning-end tag counts
        /// the answer too, because that tag is absent from their format.
        /// </summary>
        public bool ThinkingBudgetUsesOutputParser { get; init; }

        /// <summary>
        /// Text to complete the prompt with after <see cref="TemplateAssistantHeaderAnchor"/>
        /// when generating a direct answer with neither reasoning nor tools enabled: the
        /// answer's routing header, after an empty reasoning message where the family needs one.
        /// Applied only when the rendered generation prompt ends at that bare anchor.
        /// It is recorded from the actual prompt for parsing and raw-token replay;
        /// it must not be assumed for older turns whose model emitted its own header.
        /// </summary>
        public string? DirectAnswerGenerationSuffix { get; init; }

        /// <summary>
        /// Text after which a structured-output grammar may start enforcing, or null
        /// when the model's very first token is already part of the answer.
        ///
        /// GPT-OSS opens every reply with a harmony channel header and reasons in the
        /// <c>analysis</c> channel before answering in <c>final</c>. A grammar armed
        /// from token 0 forbids that header, so the model is pushed straight into a
        /// JSON object having done no reasoning and fills the schema with
        /// placeholders. Arming on the final channel's header instead lets it think
        /// and constrains only the answer. See <c>GrammarConstraint.ActivateAfter</c>.
        /// </summary>
        public string? GrammarActivationTrigger { get; init; }

        /// <summary>
        /// Optional trigger used only when reasoning was enabled for this request.
        /// Families such as DeepSeek V4.1 start directly in JSON when reasoning is
        /// disabled, but must finish their reasoning block before JSON enforcement.
        /// </summary>
        public string? ThinkingGrammarActivationTrigger { get; init; }

        /// <summary>
        /// The control token with which a reply of this family opens its reasoning itself, where it may also leave the reasoning out (the rest of
        /// a begun answer): a grammar that waits for the reasoning's end then holds a reply that begins with anything else from its first token
        /// (<c>GrammarConstraint.ActivateAfter</c>). Null: such a reply is only checked at its end.
        /// </summary>
        public string? GrammarOpeningToken { get; init; }

        /// <summary>
        /// True when this family's prompt carries the request's
        /// <see cref="ChatRenderRequest.ReasoningEffort"/> (Harmony's
        /// <c>Reasoning: low|medium|high</c> system line). Families that do not render
        /// it ignore the value, and it then stays out of the shared-prefix key so an
        /// explicit <c>think:false</c> and an absent one keep sharing one checkpoint.
        /// </summary>
        public bool RendersReasoningEffort { get; init; }

        /// <summary>
        /// The <c>reasoning_effort</c> value this family's template reads, given the request's level
        /// (<see cref="ReasoningEffort"/>, null when it names none), whether it thinks and the GGUF's template; null
        /// leaves the variable undefined so the template applies its own default. Unset: the level as a low / medium /
        /// high template reads it (<see cref="ReasoningEffort.Collapse"/>).
        ///
        /// <para>
        /// Qwen4's template accepts exactly <c>xhigh</c>, <c>high</c>, <c>low</c> and <c>off</c>, raises on any other
        /// value, and raises again when <c>enable_thinking</c> and the level disagree (thinking off with <c>low</c>,
        /// which is what a GPT-OSS-style "think: false" request carries), so its levels are mapped here instead of
        /// failing the render.
        /// </para>
        /// </summary>
        public Func<string?, bool, string?, string?>? TemplateReasoningEffort { get; init; }

        /// <summary>
        /// True when this family's prompt has a level of its own for OpenAI's <c>xhigh</c> (Muse Spark's reasoning
        /// strength 512, Inkling 2's effort map). Every other family without <see cref="TemplateReasoningEffort"/>
        /// renders <c>xhigh</c> as <c>high</c> (<see cref="ReasoningEffort.Collapse"/>), as the request parser read it
        /// before <c>xhigh</c> became a level of its own.
        /// </summary>
        public bool RendersXHighEffort { get; init; }

        /// <summary>
        /// True when this family's template opens every conversation with the same
        /// preamble even without system messages or tools (Muse Spark's system header
        /// with its knowledge cutoff, date and reasoning level). That preamble is then
        /// the shared prefix a new conversation can start from a checkpoint of, instead
        /// of prefilling it again; it holds no request text.
        /// </summary>
        public bool SharesTemplatePreamble { get; init; }

        /// <summary>Trained single token that may close this family's open
        /// reasoning channel at its budget. Null retains the host's hard stop.</summary>
        public string? ThinkingBudgetEndToken { get; init; }

        /// <summary>
        /// Text forced ahead of <see cref="ThinkingBudgetEndToken"/> when the budget closes a
        /// REQUESTED reasoning block, or null for a bare close. Qwen's published
        /// thinking-budget recipe: a bare <c>&lt;/think&gt;</c> leaves the model mid-thought,
        /// and Qwen3.5-9B cut at 450 tokens went on reasoning in its answer.
        /// </summary>
        public string? ThinkingBudgetClosingText { get; init; }
        /// <summary>For message-routed reasoning, trained framing that closes the
        /// reasoning message and opens the answer message within one generation.
        /// The host installs it only after tokenization and EOS validation.</summary>
        public string? ThinkingBudgetTransitionText { get; init; }
        /// <summary>Alternative framing when tools are offered. Leaves recipient
        /// selection to the model so closing reasoning cannot suppress a tool call.</summary>
        public string? ThinkingBudgetToolTransitionText { get; init; }

        /// <summary>
        /// The generation prompt opens the reasoning block whatever the request's thinking
        /// flag says (GLM-5.3-Flash has no thinking-off shape). The thinking budget then
        /// applies with thinking off too: the model reasons either way, and a reply that
        /// spent <c>max_tokens</c> inside the block had an empty answer.
        /// </summary>
        public bool PromptAlwaysOpensThinking { get; init; }

        /// <summary><see cref="PromptAlwaysOpensThinking"/> for a family of which only some checkpoints' templates do, given the
        /// GGUF's (Qwen3's Thinking releases).</summary>
        public Func<string?, bool>? TemplateAlwaysOpensThinking { get; init; }

        /// <summary>Whether a checkpoint with this template reasons in every reply, asked or not.</summary>
        public bool ReasonsUnasked(string? template) => PromptAlwaysOpensThinking || TemplateAlwaysOpensThinking?.Invoke(template) == true;

        /// <summary>
        /// Trained single token with which the MODEL opens its reasoning channel
        /// mid-reply, or null when only the prompt ever opens it. With it declared the
        /// budget counts from the opener instead of from the first generated token, and
        /// it also caps a channel the model opens although the request turned thinking
        /// OFF (see <c>ChatGenerationPipeline.UnrequestedThinkingBudgetFor</c>): that
        /// channel is hidden from the client, and Gemma 4 E4B otherwise spent a whole
        /// 256-token turn in it after a tool result and answered nothing.
        /// </summary>
        public string? ThinkingBudgetOpenToken { get; init; }

        /// <summary>
        /// Prompt tails after which, with thinking off, the
        /// <see cref="ThinkingBudgetEndToken"/> is masked while no channel is open, or
        /// null. Gemma 4's templates continue the model's own turn straight after
        /// <c>&lt;tool_response|&gt;</c>, or after the picture that came with the result,
        /// with no channel framing, and E4B there writes its answer, closes a channel it
        /// never opened and writes the answer again; a stream has already delivered the
        /// first copy by the time the stray close arrives, so the client got both. Scoped
        /// to that boundary because masking costs the device-argmax fast path.
        /// </summary>
        public IReadOnlyList<string>? SuppressUnopenedThinkingEndAfter { get; init; }

        /// <summary>
        /// Text the GENERATION PROMPT appends after the assistant role marker that
        /// re-rendering the same turn as HISTORY does not reproduce - given the
        /// thinking flag the turn ran under. Returns null/empty when the family's
        /// template frames past and current assistant turns identically.
        ///
        /// This is a KV-cache prefix-reuse fact, and getting it wrong is silent and
        /// expensive: the re-rendered prefix diverges at the first assistant boundary,
        /// every block hash misses, and each multi-turn request re-prefills the whole
        /// conversation at full cost while still answering correctly.
        ///
        /// <para>
        /// Nemotron-H 8B Reasoning-128K opens the answer with <c>&lt;think&gt;&lt;/think&gt;</c>
        /// (or <c>&lt;think&gt;\n</c>) but renders a past assistant turn as its bare content.
        /// With no suffix declared, a follow-up's history diverged from the cache six tokens
        /// before the previous prompt ended, and the recurrent state cannot rewind: every
        /// follow-up re-prefilled the whole conversation after the shared system prompt.
        /// </para>
        /// </summary>
        public Func<bool, string?>? AssistantGenerationSuffix { get; init; }

        /// <summary>
        /// The generation prompt ends exactly as the GGUF template renders it: the renderer's trailing-whitespace trim is
        /// skipped when a generation prompt is added. A ChatML template ends it with <c>&lt;|im_start|&gt;assistant\n</c>;
        /// trimmed, the model writes the separator itself, and Qwen3-VL then opened its answers with ": " or a blank line.
        /// </summary>
        public bool KeepsGenerationPromptWhitespace { get; init; }

        /// <summary>
        /// <see cref="AssistantGenerationSuffix"/> for a family whose architecture name
        /// carries more than one turn format, given the GGUF's embedded template (null when
        /// unknown). Takes precedence when set.
        ///
        /// </summary>
        public Func<bool, string?, string?>? AssistantGenerationSuffixForTemplate { get; init; }

        /// <summary>
        /// Text the template writes after a past assistant turn's content that the model
        /// itself writes as the end of its reply, given the GGUF's embedded template. When
        /// a turn's raw tokens already end with it, the template's copy is dropped.
        ///
        /// <para>
        /// Nemotron-H Reasoning-128K closes a turn with <c>\n&lt;SPECIAL_11&gt;</c>, after
        /// the content stripped. The model writes that newline and then the end token
        /// itself ("Paris\n", then <c>&lt;SPECIAL_11&gt;</c>), so a spliced turn rendered
        /// "Paris\n\n&lt;SPECIAL_11&gt;" where the cache held "Paris\n&lt;SPECIAL_11&gt;",
        /// one token short of a follow-up's continuation.
        /// </para>
        /// </summary>
        public Func<string?, string?>? ModelWrittenTurnSeparator { get; init; }

        /// <summary>
        /// Whether cached assistant tokens may replace the template's history.
        /// Disable when the protocol deliberately changes past reasoning or turn
        /// framing; replaying raw tokens would violate the model's input format.
        /// </summary>
        public bool AllowRawAssistantTokenSplicing { get; init; } = true;

        /// <summary>
        /// True when this family's template emits an EMPTY
        /// <c>&lt;think&gt;&lt;/think&gt;</c> block ahead of a past assistant turn to
        /// say that turn's reasoning was dropped. The KV cache holds no such block -
        /// the original turn forwarded a real <c>&lt;think&gt;</c> plus reasoning
        /// tokens - so it must be removed before the suffix above is injected, or four
        /// spurious tokens land right at the first assistant boundary.
        /// </summary>
        public Func<bool, bool>? EmitsEmptyThinkBlockForPastTurns { get; init; }

        /// <summary>
        /// Marker after which the template emits an assistant HEADER that the raw
        /// generated tokens already carry themselves, or null when the template's
        /// assistant framing matches what the model actually produced.
        ///
        /// Muse-Glimmer is the case that needs this. Its generation prompt is bare -
        /// <c>&lt;|start|&gt;assistant</c> and nothing else - so the model itself emits
        /// the routing header and channel framing that follow. Rendering the SAME turn
        /// again as history takes the template's past-assistant branch, which emits
        /// <c>&lt;|start|&gt;assistant to=user&lt;|message|&gt;</c> before the content;
        /// splicing raw tokens after that header prepends three tokens the cache never
        /// saw, and prefix reuse was 0% for every multi-turn Muse-Glimmer conversation.
        /// </summary>
        public string? TemplateAssistantHeaderAnchor { get; init; }

        /// <summary>
        /// True when this family's chat template re-renders an assistant turn's REASONING
        /// from a <c>reasoning</c> / <c>reasoning_content</c> field, so the host should
        /// hand it over instead of dropping it.
        ///
        /// <para>
        /// It is opt-in per family because it changes the rendered prompt, and only a
        /// template that gates the reasoning correctly may have it: Gemma 4's emits the
        /// thinking channel only for an assistant message that comes AFTER the last user
        /// message and carries tool calls - that is, the rounds of the turn in progress -
        /// and strips it from every earlier turn, which is exactly the rule the KV cache
        /// needs. A template that re-emitted reasoning for past turns would change every
        /// multi-turn prompt, so families are enabled here one at a time, after their
        /// template has been read.
        /// </para>
        /// <para>
        /// What it fixes is not cosmetic. Without it the host had no way to reproduce a
        /// tool-calling round it had already generated, so
        /// <see cref="KVCachePromptRenderer"/> substituted the raw generated tokens
        /// instead - and that substitution blanks <c>tool_calls</c>, which Gemma 4's
        /// template requires in order to render the tool RESULT at all. Every tool result
        /// therefore vanished from the prompt from the second round on: the model asked
        /// for a directory listing, was shown nothing, and answered from invention.
        /// </para>
        /// </summary>
        public bool RendersAssistantReasoning { get; init; }

        /// <summary>
        /// With <see cref="RendersAssistantReasoning"/>: the template renders the reasoning of EVERY past assistant turn,
        /// not only of the tool-calling rounds of the turn in progress, so every assistant message's reasoning is handed
        /// over. Qwen4's template keeps all past reasoning by default (<c>preserve_thinking</c> unset is true:
        /// <c>&lt;think&gt;reasoning&lt;/think&gt;answer</c> for each earlier turn), the format the model was trained on; a
        /// client that sends <c>reasoning_content</c> back gets that prompt, as on vLLM and SGLang. Turns replayed from
        /// the cache's raw tokens are unaffected (their reasoning is in the tokens).
        /// </summary>
        public bool RendersReasoningOfEveryTurn { get; init; }

        /// <summary>
        /// Whether this protocol may splice a past assistant tool-call round's exact
        /// <see cref="ChatMessage.RawOutputTokens"/> into the prompt, and under what
        /// condition. Default <see cref="Runtime.ToolCallRawSplicing.Never"/>.
        ///
        /// <para>
        /// This is opt-in because replacing the message with a raw placeholder clears
        /// <see cref="ChatMessage.ToolCalls"/>: the raw tokens already contain the call
        /// syntax, but some templates need the structured field to place or address the
        /// following result. Qwen 3.5 / 3.6 renders <c>role: "tool"</c> independently,
        /// so splicing is safe there and is the only lossless way to reproduce its
        /// thinking-prefixed live KV-cache stream.
        /// </para>
        /// </summary>
        public ToolCallRawSplicing ToolCallRawSplicing { get; init; } = ToolCallRawSplicing.Never;

        /// <summary>
        /// True when this family turns a video into N evenly spaced FRAME images that
        /// each cost a full image's worth of tokens, so a long clip has to be
        /// downsampled to the configured frame cap before it reaches the model.
        /// Families that render a video as a single placeholder token do not.
        /// </summary>
        public bool CapsVideoFrames { get; init; }

        /// <summary>
        /// True when this family's model reads a video FILE itself - its own frame sampling and
        /// the clip's soundtrack (LFM3-Omni, <see cref="Lfm3MediaLayout"/>) - so an OpenAI
        /// <c>video_url</c> or Responses <c>input_video</c> part is saved and named in
        /// <see cref="ChatMessage.VideoFilePaths"/> without the host sampling frames from it:
        /// those frames would be decoded and written only to be ignored. Such a video is not
        /// in <see cref="ChatMessage.ImagePaths"/>, so a message's still images precede it.
        /// </summary>
        public bool ReadsVideoFiles { get; init; }

        /// <summary>
        /// False when this family's renderer never puts TOOL DECLARATIONS in the
        /// prompt, so a tool offered to it can never be called.
        ///
        /// <para>
        /// Mistral 3's <see cref="Render"/> delegate takes only the messages and the
        /// generation flag, and the tool list is discarded before the renderer sees
        /// it. Declaring a tool for it is not an error the
        /// caller can see - the request succeeds and the model simply never calls what
        /// it was never told about.
        /// </para>
        /// <para>
        /// Agent Skills reads this to choose how to deliver a skill: where tools are
        /// rendered the skill body is fetched on demand through <c>skills_read</c>
        /// (progressive disclosure); where they are not, the body has to be written
        /// into the prompt up front instead. Without this flag, skills would appear to
        /// work on every model and silently do nothing on this family.
        /// </para>
        /// </summary>
        public bool RendersToolDeclarations { get; init; } = true;

        /// <summary>
        /// False when this family's renderer DROPS <c>role: "tool"</c> messages.
        ///
        /// <para>
        /// Mistral 3's renderer handles only <c>user</c> and <c>assistant</c>, so a tool
        /// result is not merely framed oddly - it is absent from the prompt entirely.
        /// An agentic loop that feeds a result back that way asks the model to continue
        /// from an answer it cannot see, and the usual outcome is that it calls the same
        /// tool again forever.
        /// </para>
        /// </summary>
        public bool RendersToolResultMessages { get; init; } = true;

        /// <summary>
        /// True when the turn ends once the model has written a complete tool call, given
        /// the GGUF's embedded template (one architecture name can carry two turn formats).
        /// For a family whose model goes on to write the tool's RESULT itself instead of
        /// stopping. Decided by the family's own output parser (<see cref="ToolCallTurnEnd"/>),
        /// so a close tag named in the model's reasoning, or written inside a string
        /// argument, does not end the turn.
        ///
        /// <para>
        /// Nemotron-H 8B Reasoning-128K closed its call and wrote a tool response with an
        /// invented file content, then answered from it ("The file has 3 lines."). The call
        /// still ran, but the reply the user read was made up before the result existed.
        /// It puts all of a turn's calls in one list inside one tag, so ending the turn at
        /// the first complete call loses no call.
        /// </para>
        /// </summary>
        public Func<string?, bool>? ToolCallEndsTurn { get; init; }

        /// <summary>
        /// True when the model may reason although its generation prompt CLOSED the
        /// reasoning block, and then close the block itself before it answers, given the
        /// GGUF's embedded template. The pipeline then tells every parser of the reply what
        /// the prompt ended with (<c>ChatStreamUpdate.RawGenerationSuffix</c>), and the
        /// family's parser holds the opening of such a reply as undecided until the close, a
        /// complete tool call or the end of the reply says what it was. A reply the sampler
        /// shapes from its first token (a thinking-off <c>response_format</c> grammar, see
        /// <c>OutputParserFactory.ConstrainsReplyStart</c>) cannot reason and is exempt.
        ///
        /// <para>
        /// Nemotron-H 8B Reasoning-128K with thinking off ends its prompt with
        /// <c>&lt;think&gt;&lt;/think&gt;</c>, and in tool rounds it still wrote 320-1878
        /// characters of "Okay, the user ..." and a <c>&lt;/think&gt;</c> of its own. Parsed
        /// as an answer, the reasoning and the literal tag were what the user read and what
        /// the transcript kept. Nothing in the text tells that reasoning from an ordinary
        /// answer before the close, so the close is what decides. Nemotron 3 Nano / Omni
        /// (ChatML) have shown no such reply and stream their answers unheld.
        /// </para>
        /// </summary>
        public Func<string?, bool>? ThinkingOffReplyMayReason { get; init; }

        internal void Validate()
        {
            if (string.IsNullOrWhiteSpace(Id))
                throw new InvalidOperationException("Chat protocol has no Id.");
            if (Architectures == null || Architectures.Count == 0)
                throw new InvalidOperationException($"Chat protocol '{Id}' serves no architectures.");
            if (OutputParserAlwaysRequired && CreateOutputParser == null)
            {
                throw new InvalidOperationException(
                    $"Chat protocol '{Id}' says its parser is always required but supplies none.");
            }
            if (ThinkingOffReplyMayReason != null && CreateOutputParser == null)
            {
                throw new InvalidOperationException(
                    $"Chat protocol '{Id}' says a thinking-off reply may reason but supplies no parser to separate it.");
            }
            if ((ThinkingBudgetOpenToken != null || SuppressUnopenedThinkingEndAfter != null) && ThinkingBudgetEndToken == null)
            {
                throw new InvalidOperationException(
                    $"Chat protocol '{Id}' declares a reasoning-channel opener or stray-close policy without the " +
                    "channel's end token.");
            }
        }
    }
}
