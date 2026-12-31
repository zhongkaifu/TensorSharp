// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
using System;
using System.Collections.Generic;
using System.Linq;

namespace TensorSharp.Runtime
{
    /// <summary>
    /// The chat protocols this process knows, keyed by architecture name.
    ///
    /// THIS TABLE IS THE ONLY PLACE A NEW MODEL FAMILY'S TEXT FORMAT IS DECLARED.
    /// Prompt framing, GGUF-template bypass, media placeholders, reply parsing and
    /// grammar arming all read from the same entry, so a family cannot be half-added
    /// the way it could when those five things lived in five separate name chains.
    ///
    /// <see cref="Register"/> is public so a host can add a protocol without forking.
    /// </summary>
    public static class ChatProtocolRegistry
    {
        // Qwen's published thinking-budget recipe: the sentence hands the reasoning over to
        // the answer before </think>. Also used for GLM, whose <think> block works the same way.
        private const string HandOverToAnswer =
            "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";

        // How much of a thinking-off Nemotron-H Reasoning-128K reply may still turn out to
        // be reasoning (ChatProtocol.ThinkingOffReplyMayReason): a `</think>` that starts
        // within this many characters closes stray reasoning, one after it is the answer's
        // own text. 98 stray closes were logged on the 8B Q4_K_M (Metal): tool rounds in
        // TensorAgent and the Web UI, first rounds and long tool loops over the OpenAI API.
        // They came at 320-1878 characters, median 684 and 95th percentile 1601, so all of
        // them fall inside. 1024 covered 79%, and the closes it missed leaked the reasoning
        // and the tag into held streams; the longest came deep in a tool loop, where each
        // round reasons about the rounds before it. Known gap: behind TensorAgent's
        // 12-tool system prompt tool rounds reason longer, and 4 of 39 closes logged there
        // came at 2212-3064 characters, past this window, so they still leak. Clients that
        // cannot take text back (the OpenAI, Ollama, Anthropic and Responses streams, the CLI) wait
        // for a reply that opens like reasoning only (NemotronOutputParser.OpensLikeReasoning): it
        // shows its first character once it is decided, at the latest after this much, about 500
        // tokens or 30 s at the 8B's 16 tok/s and 100 s at 5 tok/s; the streams send keep-alives
        // meanwhile (StreamKeepAlive), or a proxy's idle timeout closes them. Every other reply
        // streams from its first word. Clients that can take text back are not held.
        internal const int NemotronHStrayReasoningWindow = 2048;

        // The same for LFM3 (ChatTemplate.IsLfm3ThinkingOffTemplate). With thinking off,
        // LFM3-1.7B Q4_K_M (greedy, Metal) reasoned and closed the block itself in 52 of 200
        // GSM8K replies and 5 of 33 instruction-following prompts, llama.cpp's replies alike
        // (eng/lfm3/e2e): the answer the client read was "reasoning</think>answer". The 57
        // closes came at 83-3562 characters, median 1983, 95th percentile 3425; 2048 would
        // have caught 32 of them, 4096 catches all. Unlike Nemotron-H, an LFM3 stream that
        // cannot take text back is not held for it (the protocol's parser streams such text as
        // content at once, IOutputParser.StreamWithoutHolding), and a whole API reply cut short
        // reads as that stream did: the window decides the reply for retracting streams and for
        // whole replies the model finished only.
        internal const int Lfm3StrayReasoningWindow = 4096;

        /// <summary>The architecture label of Muse-Glimmer 1.5's protocol. Its GGUFs say <c>muse-glimmer</c>, as 1.0's do;
        /// the model takes this label when its template is 1.5's (<see cref="IsMuseGlimmer15Template"/>).</summary>
        public const string MuseGlimmer15 = "muse-glimmer-1.5";

        /// <summary>
        /// Whether a <c>muse-glimmer</c> GGUF's chat template is Muse-Glimmer 1.5's: it has the <c>xhigh</c> reasoning
        /// strength, names the <c>commentary</c> channel and escapes the control tokens of caller text. 1.0's has none of the
        /// three. The template decides, not the file's name: it is what the protocol has to agree with.
        /// </summary>
        public static bool IsMuseGlimmer15Template(string? template)
            => template != null
               && template.Contains("'xhigh'", StringComparison.Ordinal)
               && template.Contains("commentary", StringComparison.Ordinal)
               && template.Contains("replace('<|', '< |')", StringComparison.Ordinal);

        private static readonly object Gate = new();
        private static readonly Dictionary<string, ChatProtocol> ByArchitecture =
            new(StringComparer.OrdinalIgnoreCase);
        private static readonly List<ChatProtocol> Ordered = new();

        static ChatProtocolRegistry() => RegisterBuiltIns();

        public static void Register(ChatProtocol protocol)
        {
            ArgumentNullException.ThrowIfNull(protocol);
            protocol.Validate();

            lock (Gate)
            {
                foreach (string arch in protocol.Architectures)
                {
                    if (ByArchitecture.TryGetValue(arch, out var existing) && !ReferenceEquals(existing, protocol))
                    {
                        throw new InvalidOperationException(
                            $"Architecture '{arch}' already uses chat protocol '{existing.Id}'; " +
                            $"'{protocol.Id}' cannot claim it too.");
                    }
                }

                if (Ordered.Contains(protocol))
                    return;

                foreach (string arch in protocol.Architectures)
                    ByArchitecture[arch] = protocol;
                Ordered.Add(protocol);
            }
        }

        /// <summary>All registered protocols, in registration order.</summary>
        public static IReadOnlyList<ChatProtocol> All
        {
            get { lock (Gate) return Ordered.ToArray(); }
        }

        /// <summary>The protocol for an architecture, or null when it has none and the
        /// generic ChatML path applies.</summary>
        public static ChatProtocol? For(string? architecture)
        {
            if (string.IsNullOrEmpty(architecture))
                return null;
            lock (Gate)
                return ByArchitecture.TryGetValue(architecture, out var protocol) ? protocol : null;
        }

        private static void RegisterBuiltIns()
        {
            // ---- Gemma ------------------------------------------------------
            Register(new ChatProtocol
            {
                Id = "gemma4",
                Architectures = new[] { "gemma4" },
                RendersDeveloperRole = true,
                Render = r => ChatTemplate.RenderGemma4(r.Messages, r.AddGenerationPrompt, r.Tools, r.EnableThinking),
                AppendMediaPlaceholders = ChatTemplate.AppendGemma4MediaPlaceholders,
                PlaceToolResultMedia = ChatTemplate.PlaceGemma4ToolResultMedia,
                CapsVideoFrames = true,
                CreateOutputParser = () => new Gemma4OutputParser(),
                OutputParserAlwaysRequired = true,
                // The publisher template owns channel priming. Ordinary model turns
                // have no additional suffix; explicitly recorded older suffixes remain
                // authoritative when replaying their raw generated tokens.
                // The template can re-render an in-turn tool round's thinking channel
                // from `reasoning`, and needs `tool_calls` present to render that round's
                // tool RESULT. The KV renderer's canonical-template replay hook keeps
                // `tool_calls` for that result while splicing the exact generated token
                // run; structured reasoning remains the conservative fallback.
                RendersAssistantReasoning = true,
                // ...but only the CANONICAL Gemma 4 template has that reasoning branch.
                // The template shipped in earlier builds - and in the community
                // fine-tunes that inherited it - renders a past model turn as
                // `<|turn>model\n` + tool call, with `strip_thinking` deleting the
                // channel from the content and no `reasoning` field read anywhere. The
                // round's whole thought block (hundreds of tokens) then has no
                // counterpart in the re-render, the prompt diverges from the live cache
                // at the first tool-calling turn, and every following round of an Agent
                // Skills / code-exec turn re-prefills the entire conversation.
                //
                // That template does render `role: "tool"` as its own `<|turn>tool` turn,
                // independent of the assistant's tool_calls, so splicing the round's raw
                // tokens is safe THERE and only there. The renderer decides per prompt by
                // checking what the active template actually produced.
                ToolCallRawSplicing = ToolCallRawSplicing.WhenTemplateLosesTheRound,
                // With thinking on, the reply is `<|channel>thought\n...<channel|>` and
                // then the answer (after a tool result the template primes the opener
                // itself). The channel's own close is where a structured-output grammar
                // may start enforcing; without a trigger response_format + think=true
                // could only be refused.
                ThinkingGrammarActivationTrigger = "<channel|>",
                // The model opens its thought channel itself (only a tool-result
                // continuation with thinking on is primed open), so the budget counts
                // from `<|channel>` and closes with `<channel|>`. With thinking off no
                // Gemma 4 template primes anything after a tool result, and priming a
                // closed `<|channel>thought\n<channel|>` there was measured to make E4B
                // write its reasoning unmarked into the answer - so the prompt stays as
                // the template renders it and the sampler bounds what the model does.
                ThinkingBudgetEndToken = "<channel|>",
                ThinkingBudgetOpenToken = "<|channel>",
                SuppressUnopenedThinkingEndAfter = ["<tool_response|>", "<image|>"],
            });

            // ---- Qwen -------------------------------------------------------
            Register(new ChatProtocol
            {
                Id = "qwen35",
                Architectures = new[] { "qwen35", "qwen35moe", "qwen3next" },
                Render = r => ChatTemplate.RenderQwen35(r.Messages, r.AddGenerationPrompt, r.EnableThinking, r.Tools),
                // The GGUF template is used as shipped in BOTH thinking modes. It used
                // to be replaced by the purpose-built renderer with thinking off,
                // because the Jinja context left `enable_thinking` undefined when false
                // and the template then took its thinking-ON branch. That is fixed at
                // the context (it is always defined now), and the two renderers had
                // drifted apart — pretty-printed versus compact tool JSON — so a chat
                // whose thinking toggle changed between turns re-prefilled everything
                // from the first tool declaration on. One renderer, one prompt.
                AppendMediaPlaceholders = AppendQwen35Placeholders,
                CreateOutputParser = () => new Qwen35OutputParser(),
                // The template frames the generation prompt as `<think>\n` (thinking on)
                // or `<think>\n\n</think>\n\n` (off) after the assistant marker, and does
                // NOT re-emit either for PAST assistant messages before the last user
                // turn. The cache holds whichever one that turn was generated under, so
                // the renderer puts it back in front of the turn's raw tokens — the
                // turn's own recorded suffix when the transcript remembers it, this
                // request's mode otherwise.
                AssistantGenerationSuffix = thinking => thinking ? "<think>\n" : "<think>\n\n</think>\n\n",
                // For the assistant turn AFTER the last user message the template does
                // emit the empty block; it has to go before the recorded suffix is
                // injected, or the cache's `<think>` meets `<think>\n\n</think>\n\n<think>`.
                EmitsEmptyThinkBlockForPastTurns = _ => true,
                // Its tool-result branch depends only on role=tool, never on the
                // preceding assistant's structured tool_calls field. Keep the exact
                // generated reasoning + call tokens so an agent round extends the live
                // cache instead of re-prefilling the conversation.
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                // The thinking-on prompt ends inside the open block, so the answer starts
                // after the model's `</think>` and a structured-output grammar arms there.
                // Armed from the first token, it made the model write its JSON inside the
                // thinking block (with no answer), and the server refused
                // response_format + think=true for this family.
                ThinkingGrammarActivationTrigger = "</think>",
                // `</think>` is one trained token (248069 in the 3.5/3.6/3.8 vocabularies)
                // and the thinking-on prompt opens the block, so the budget closes it and
                // the answer follows inside max_tokens. Without it the host's hard stop
                // ended a turn whose reasoning reached the budget with an EMPTY answer.
                ThinkingBudgetEndToken = "</think>",
                ThinkingBudgetClosingText = HandOverToAnswer,
                // The Qwen3.8-27B GGUF template reads reasoning_effort: with thinking on,
                // xhigh (the default, and high) and low each put a paragraph at the head of
                // the system block, and medium puts none. So the level is part of the prompt,
                // and of the shared prefix a checkpoint is measured against. Templates that
                // do not read it (Qwen 3.5 / 3.6, the Qwen3.8-9B distill) render the same
                // either way.
                RendersReasoningEffort = true,
                // A `video_url` part is sampled into timed frames and rendered as the Qwen3-VL video layout, as for
                // qwen4exp: the 3.5 / 3.6 tower is the same Qwen3-VL tower, temporal patch slices included.
                CapsVideoFrames = true,
            });

            // Qwen3.8 Flash Next and Qwen4 (both GGUF qwen4exp) use ChatML reasoning and the Qwen XML-style
            // function-call body, with Qwen-VL vision placeholders. Their templates frame the reasoning block
            // differently (ChatTemplate.IsQwen4Template): Flash Next's as Qwen 3.5's (`<think>\n`, the closed
            // `<think>\n\n</think>\n\n`), Qwen4's compactly (`<think>`, `<think></think>`, then the answer with no
            // separator), with a `Reasoning effort is set to ...` system turn first and tool results as
            // `<|im_start|>tool` turns.
            Register(new ChatProtocol
            {
                Id = "qwen4exp",
                Architectures = new[] { "qwen4exp" },
                CreateOutputParser = () => new Qwen35OutputParser(),
                // The published templates emit the closed, empty block when enable_thinking=false. Cache replay must
                // restore that exact suffix.
                AssistantGenerationSuffixForTemplate = (thinking, template) => ChatTemplate.IsQwen4Template(template)
                    ? (thinking ? "<think>" : "<think></think>")
                    : (thinking ? "<think>\n" : "<think>\n\n</think>\n\n"),
                EmitsEmptyThinkBlockForPastTurns = _ => true,
                // role=tool renders independently of the assistant tool_calls field.
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                // Both templates render a past turn's reasoning_content by default (preserve_thinking unset is true):
                // the models were trained to see their earlier reasoning, so a client that sends it back gets it rendered.
                RendersAssistantReasoning = true,
                RendersReasoningOfEveryTurn = true,
                ThinkingGrammarActivationTrigger = "</think>",
                // As for qwen35: the budget closes the block instead of ending the turn empty.
                ThinkingBudgetEndToken = "</think>",
                ThinkingBudgetClosingText = HandOverToAnswer,
                // Flash Next's template renders reasoning_effort as Qwen3.8-27B's does (see qwen35); Qwen4's as its own
                // system line.
                RendersReasoningEffort = true,
                TemplateReasoningEffort = ChatTemplate.Qwen4ExpTemplateReasoningEffort,
                AppendMediaPlaceholders = AppendQwenVisionPads,
                // A `video_url` part is sampled into timed frames (fps / max_frames
                // in the part, VIDEO_SAMPLE_FPS / VIDEO_MAX_FRAMES defaults), each a
                // full image's worth of tokens, so long clips are capped like Gemma 4
                // and DeepSeek V4.1. The frames render as the Qwen3-VL video layout
                // (see QwenVideoFrames) and the injector merges them in temporal pairs.
                CapsVideoFrames = true,
            });

            // Qwen3-VL: ChatML, Hermes <tool_call> JSON and the Qwen-VL vision placeholders. Its templates
            // differ from Qwen 3.5's in the reasoning block: an Instruct checkpoint's has none at all (the
            // shipped template renders the generation prompt as a bare `<|im_start|>assistant\n`), and a
            // Thinking checkpoint's opens `<think>\n` there and renders past turns without their
            // reasoning. Qwen 3.5's protocol closes an empty `<think>` block on every thinking-off prompt,
            // which an Instruct checkpoint never saw in training, so the family keeps its own entry.
            Register(new ChatProtocol
            {
                Id = "qwen3vl",
                Architectures = new[] { "qwen3vl", "qwen3vlmoe" },
                Render = r => ChatTemplate.RenderChatMl(r.Messages, r.AddGenerationPrompt, r.Tools, r.EnableThinking),
                AppendMediaPlaceholders = AppendQwenVisionPads,
                CreateOutputParser = () => new Qwen35OutputParser(),
                AssistantGenerationSuffixForTemplate = (_, template) =>
                    template != null && template.Contains("<think>", StringComparison.Ordinal) ? "<think>\n" : null,
                // `<|im_start|>assistant\n` (and a Thinking checkpoint's `<think>\n`) as the template ends it.
                KeepsGenerationPromptWhitespace = true,
                // role=tool renders independently of the assistant tool_calls field.
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                // A `video_url` part is sampled into timed frames and rendered as the Qwen3-VL video layout, as for qwen4exp.
                CapsVideoFrames = true,
            });

            // Qwen3 (dense), and the speech model built on it, Sophon-Realtime: ChatML with Hermes <tool_call> JSON. The
            // GGUF template is used as shipped. Unlike Qwen 3.5's it leaves the generation prompt bare when thinking is on (the
            // MODEL opens `<think>\n`), closes an empty block there when it is off, and renders neither in front of a past turn.
            // A Thinking release's opens the block in every prompt: its replies begin inside it.
            Register(new ChatProtocol
            {
                Id = "qwen3",
                Architectures = new[] { "qwen3" },
                Render = r => ChatTemplate.RenderChatMl(r.Messages, r.AddGenerationPrompt, r.Tools, r.EnableThinking),
                CreateOutputParser = () => new Qwen3OutputParser(),
                AssistantGenerationSuffixForTemplate = ChatTemplate.Qwen3GenerationSuffix,
                TemplateAlwaysOpensThinking = ChatTemplate.AlwaysOpensThinkingBlock,
                ThinkingOffReplyMayReason = ChatTemplate.OpensThinkingBlock,
                KeepsGenerationPromptWhitespace = true,
                // role=tool renders independently of the assistant tool_calls field.
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                ThinkingGrammarActivationTrigger = "</think>",
                ThinkingBudgetOpenToken = "<think>",
                ThinkingBudgetEndToken = "</think>",
                ThinkingBudgetClosingText = HandOverToAnswer,
                // Sophon-Realtime hears a clip where its one `<|audio|>` stands; the expander replaces it with the ear's rows.
                AppendMediaPlaceholders = ChatTemplate.AppendSophonAudioPlaceholders,
            });

            // KRAFTON Raon-1 nano: ChatML with a <think> block on every assistant turn and the Qwen3-Coder XML
            // tool-call body. The GGUF template is used as shipped.
            Register(new ChatProtocol
            {
                Id = "raon1nano",
                Architectures = new[] { "raon1nano" },
                CreateOutputParser = () => new Qwen35OutputParser(),
                // The generation prompt opens `<think>\n` (thinking on) or writes the closed empty block
                // `<think></think>\n\n` (off); cache replay restores that exact suffix.
                AssistantGenerationSuffix = thinking => thinking ? "<think>\n" : "<think></think>\n\n",
                EmitsEmptyThinkBlockForPastTurns = _ => true,
                // role=tool renders independently of the assistant tool_calls field.
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                ThinkingGrammarActivationTrigger = "</think>",
                ThinkingBudgetEndToken = "</think>",
                ThinkingBudgetClosingText = HandOverToAnswer,
            });

            // ---- Liquid LFM3 / LFM3-Omni -----------------------------------
            // One architecture name ("lfm3") for both checkpoints; the GGUF template
            // tells them apart (1.7B reasons by default, Omni does not, and only the
            // Omni template renders audio parts). The GGUF template renders as shipped
            // and matches llama.cpp's renders byte for byte (Lfm3ChatProtocolTests);
            // RenderLfm3 is the fallback for a GGUF without one.
            Register(new ChatProtocol
            {
                Id = "lfm3",
                Architectures = new[] { "lfm3" },
                Render = r => ChatTemplate.RenderLfm3(r.Messages, r.AddGenerationPrompt, r.Tools, r.EnableThinking),
                // `<|vision_start|><|image|><|vision_end|>` per image, one
                // `<|vision_start|><|video|><|vision_end|>` per video and (Omni)
                // `<|vision_start|><|audio|><|vision_end|>` per clip, before the text:
                // the template's own spans. The multimodal expander replaces the inner
                // token with the encoder rows (docs/models/lfm3.md, "Media placeholders").
                AppendMediaPlaceholders = ChatTemplate.AppendLfm3MediaPlaceholders,
                // `video_url` / `input_video` are accepted; the model samples the saved clip
                // itself (2 fps, with its soundtrack), so the host samples no frames from it.
                CapsVideoFrames = true,
                ReadsVideoFiles = true,
                // Reasoning ends at `</think>`, or at a `<tool_call>` written while still
                // reasoning; calls are the Qwen3-Coder XML body. llama.cpp routes this
                // template to its Qwen3-Coder parser with the same end tags.
                CreateOutputParser = () => new Qwen35OutputParser(Lfm3StrayReasoningWindow, holdsAppendOnlyStreams: false),
                // With thinking off (prompt ends `<think></think>`) the 1.7B often reasons
                // anyway and closes the block itself: the reply opens undecided and a close
                // within the window makes it reasoning, for a whole reply (non-streaming
                // responses) and a stream that can take text back (the Web UI, TensorAgent).
                // An append-only stream (the OpenAI, Ollama and Responses streams, the CLI) is
                // not held for it: it streams the reply as content as it is generated, as
                // llama.cpp, vLLM and SGLang return such a reply whole as the answer,
                // `</think>` and all (their parsers do not look for reasoning with thinking
                // off). Holding it cost a short answer its whole stream: nothing arrived
                // before the end of the reply or 4,096 characters. A whole reply cut short
                // (max_tokens) reads as its stream did (ChatStreamCollector.ParseWhole): the
                // answer after the close is incomplete, and the reasoning before it often
                // holds the result (GSM8K on the CPU lanes: 5 and 7 of 200 replies had their
                // answer only there, all cut in the answer that followed). A reply the model
                // finished keeps the reasoning apart, which kept 4-6 of 33 instruction prompts
                // a client reads as content from showing it.
                ThinkingOffReplyMayReason = ChatTemplate.IsLfm3ThinkingOffTemplate,
                // The generation prompt ends `<think>` (on) or `<think></think>` (off), no
                // newline; past turns re-render as `<think></think>` + answer with their
                // reasoning dropped, so the cache's raw turn needs the suffix back and the
                // template's empty block removed.
                AssistantGenerationSuffix = thinking => thinking
                    ? ChatTemplate.Lfm3ThinkOpen : ChatTemplate.Lfm3ThinkOpen + ChatTemplate.Lfm3ThinkClose,
                EmitsEmptyThinkBlockForPastTurns = _ => true,
                // role=tool renders from the tool message alone (render_tool_response),
                // never from the calling turn's structured tool_calls.
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                // The template re-renders `<think>reasoning</think>` only for assistant
                // turns after the last user message (or with preserve_thinking, which the
                // host never sets), the gate this flag requires.
                RendersAssistantReasoning = true,
                ThinkingGrammarActivationTrigger = ChatTemplate.Lfm3ThinkClose,
                // `</think>` is one token (124902): a budget closes the block and the
                // answer follows. No hand-over sentence: none is published for LFM3.
                ThinkingBudgetEndToken = ChatTemplate.Lfm3ThinkClose,
                // `<think>` (124901) is one token too, and with thinking off the 1.7B
                // sometimes writes it itself right after the prompt's `<think></think>` and
                // reasons on (4 of 33 instruction prompts): the client asked for no
                // reasoning and, past max_tokens, got an empty answer. Declaring the opener
                // caps such a block (UnrequestedThinkingBudgetFor, at a line break past a
                // quarter of max_tokens, at most 64 tokens); a requested block opens in the
                // prompt and keeps its ordinary budget.
                ThinkingBudgetOpenToken = ChatTemplate.Lfm3ThinkOpen,
            });

            // ---- GPT-OSS / Harmony -----------------------------------------
            Register(new ChatProtocol
            {
                Id = "harmony",
                Architectures = new[] { "gptoss", "gpt-oss" },
                RendersDeveloperRole = true,
                Render = r => ChatTemplate.RenderHarmony(
                    r.Messages, r.AddGenerationPrompt, r.Tools, r.EnableThinking, r.ReasoningEffort),
                // The embedded template relies on recursive macros, namespace(),
                // strftime_now and list slicing - especially on the tool-rendering path
                // - which the lightweight Jinja engine does not fully support.
                PreferOwnRenderer = _ => true,
                CreateOutputParser = () => new HarmonyOutputParser(),
                OutputParserAlwaysRequired = true,
                RepliesOpenWithHeader = true,
                GrammarActivationTrigger = "final<|message|>",
                // GPT-OSS reasons in the analysis channel first whether or not the
                // request asked for thinking, and the final channel opens with exactly
                // this header either way. With only the unconditional trigger declared,
                // the structured-output check read "no delayed trigger for thinking" and
                // refused every response_format request that also set think=true, though
                // the grammar arms at the very same place in both modes.
                ThinkingGrammarActivationTrigger = "final<|message|>",
                // The system message's `Reasoning: low|medium|high` line is the only
                // lever over how long GPT-OSS reasons (see ReasoningEffort).
                RendersReasoningEffort = true,
            });

            // DiffusionGemma writes Gemma 4's channel syntax: an answer may open with
            // the `<|channel>thought\n` primer, or close a thought block the prompt
            // opened with a bare `<channel|>`, before the reply. It had no protocol
            // entry, so no parser ran over the denoised text and OpenAI answers began
            // with the literal channel marker (38/39 JSON checks failed in the release
            // campaign). The GGUF template keeps rendering the prompt - there is
            // deliberately no Render here - and tool calls are refused at the adapter:
            // a block-diffusion turn has no tool-call loop to feed a result back into.
            Register(new ChatProtocol
            {
                Id = "diffusion-gemma",
                Architectures = new[] { "diffusion-gemma", "diffusion_gemma" },
                CreateOutputParser = () => new Gemma4OutputParser(),
                OutputParserAlwaysRequired = true,
                // The denoising pipeline renders every prompt with tools: null, so a
                // declaration never reaches the model. Gemma4OutputParser CAN read a
                // call back, and without this flag registering it flipped
                // SkillCapabilities.ToolsRendered to true: --code-exec and skills
                // discovery began offering the shell / skills_read tools, leasing a
                // workspace and running the skills loop for every diffusion request.
                RendersToolDeclarations = false,
                // The checkpoint carries Gemma 4's vision vocabulary and the same
                // gemma4v tower, so an image renders exactly as it does for Gemma 4:
                // one <|image> per attachment, which ModelMultimodalInjector later
                // expands into [BOI] + N soft rows + [EOI] with N taken from the
                // encoder's own output row count. With no entry here at all an
                // uploaded image produced ZERO placeholder tokens, so even a loaded
                // tower had nowhere to write its embeddings.
                //
                // Deliberately image-only, unlike AppendGemma4MediaPlaceholders:
                //  - NO <|audio>. This checkpoint has no audio_config and no audio
                //    weights upstream; the inherited <|audio> vocabulary has nothing
                //    behind it. AudioInputSupport refuses audio for this family
                //    instead, so a clip is never silently dropped.
                //  - NO <|video> marker and no frame timestamps. Upstream's
                //    get_video_features raises NotImplementedError and there is no
                //    <|video>/<video|> BOI/EOI pair in the vocabulary, so frames can
                //    only be offered as plain images. CapsVideoFrames stays off.
                AppendMediaPlaceholders = (msg, sb) =>
                {
                    if (msg.ImagePaths != null)
                        foreach (var _ in msg.ImagePaths) sb.Append("<|image>");
                },
            });

            // ---- Inkling 2 ---------------------------------------------------
            // Every turn is a run of <|message_ROLE|>[name]<|content_KIND|>body<|end_message|>
            // messages; the model opens its own reply (no generation prompt) and may reason
            // in a content_thinking message at any effort level, so its replies always need
            // the parser. Its template re-renders a past turn's reasoning, which is what the
            // live cache holds from generation.
            Register(new ChatProtocol
            {
                Id = "inkling2",
                // xhigh is a level of its own here (its effort_map has xhigh (0.99)).
                RendersXHighEffort = true,
                Architectures = new[] { "inkling2", "inkling2_loop" },
                Render = r => ChatTemplate.RenderInkling2(r.Messages, r.Tools, r.ReasoningEffort),
                PreferOwnRenderer = _ => true,
                RendersReasoningEffort = true,
                RendersAssistantReasoning = true,
                CreateOutputParser = () => new Inkling2OutputParser(),
                OutputParserAlwaysRequired = true,
                RepliesOpenWithHeader = true,
                ThinkingBudgetUsesOutputParser = true,
                ThinkingBudgetTransitionText = ChatTemplate.Inkling2EndMessage + ChatTemplate.Inkling2MessageModel + ChatTemplate.Inkling2ContentText,
                ThinkingBudgetToolTransitionText = ChatTemplate.Inkling2EndMessage + ChatTemplate.Inkling2MessageModel,
                // The answer is a content_text message, with or without reasoning before it.
                GrammarActivationTrigger = ChatTemplate.Inkling2ContentText,
                ThinkingGrammarActivationTrigger = ChatTemplate.Inkling2ContentText,
            });

            // ---- Mistral 5 ---------------------------------------------------
            // Tekken's v15 format. The prompt ends with [/INST] and the model opens its reply with [THINK] at every effort level, so its
            // replies always need the parser. Every past turn keeps its reasoning, which is what the live cache holds from generation.
            Register(new ChatProtocol
            {
                Id = "mistral5",
                Architectures = new[] { "nemochonk" },
                Render = r => ChatTemplate.RenderMistral5(r.Messages, r.Tools, r.ReasoningEffort, continues: r.AddGenerationPrompt),
                PreferOwnRenderer = _ => true,
                RendersReasoningEffort = true,
                TemplateReasoningEffort = ChatTemplate.Mistral5TemplateReasoningEffort,
                RendersAssistantReasoning = true,
                RendersReasoningOfEveryTurn = true,
                AppendMediaPlaceholders = (msg, sb) =>
                {
                    if (msg.ImagePaths != null)
                        foreach (var _ in msg.ImagePaths) sb.Append("[IMG]");
                },
                CreateOutputParser = () => new Mistral5OutputParser(),
                OutputParserAlwaysRequired = true,
                // A result is framed by its own message; only the order of parallel results reads the calls.
                OrderHistory = ChatTemplate.ToolResultsInOrderOfCalls,
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                // Thinking off is low effort, not a reply without reasoning: the budget holds there too, or a reply that spent its tokens
                // reasoning would have no answer.
                PromptAlwaysOpensThinking = true,
                ThinkingBudgetOpenToken = ChatTemplate.Mistral5ThinkOpen,
                ThinkingBudgetEndToken = ChatTemplate.Mistral5ThinkClose,
                ThinkingBudgetClosingText = HandOverToAnswer,
                GrammarActivationTrigger = ChatTemplate.Mistral5ThinkClose,
                ThinkingGrammarActivationTrigger = ChatTemplate.Mistral5ThinkClose,
                GrammarOpeningToken = ChatTemplate.Mistral5ThinkOpen,
            });

            // ---- Others -----------------------------------------------------
            Register(new ChatProtocol
            {
                Id = "muse-spark",
                // xhigh is a level of its own here (reasoning strength 512).
                RendersXHighEffort = true,
                Architectures = new[] { "muse-spark", "muse_spark" },
                Render = _ => throw new InvalidOperationException(
                    "Muse Spark requires a compatible embedded GGUF chat template; refusing a generic chat-format fallback."),
                TemplateEscapesControlTokens = true,
                TemplateAssistantHeaderAnchor = "<|start|>assistant",
                RepliesOpenWithHeader = true,
                DirectAnswerGenerationSuffix = " to=user<|message|>",
                ThinkingBudgetUsesOutputParser = true,
                ThinkingBudgetTransitionText = "<|eom|><|start|>assistant to=user<|message|>",
                ThinkingBudgetToolTransitionText = "<|eom|><|start|>assistant",
                RendersReasoningEffort = true,
                SharesTemplatePreamble = true,
                AppendMediaPlaceholders = (msg, sb) =>
                {
                    if (msg.IsVideo && msg.ImagePaths is { Count: > 0 })
                        sb.Append("<|video|>");
                    else if (msg.ImagePaths != null)
                        foreach (var _ in msg.ImagePaths) sb.Append("<|patch|>");
                },
                CreateOutputParser = () => new MuseGlimmerOutputParser(hasCommentaryChannel: true),
                OutputParserAlwaysRequired = true,
                ThinkingGrammarActivationTrigger = "to=user<|message|>",
            });

            Register(new ChatProtocol
            {
                Id = "muse-glimmer",
                Architectures = new[] { "muse-glimmer", "muse_glimmer" },
                TemplateAssistantHeaderAnchor = "<|start|>assistant",
                RepliesOpenWithHeader = true,
                DirectAnswerGenerationSuffix = " to=user<|message|>",
                ThinkingBudgetUsesOutputParser = true,
                ThinkingBudgetTransitionText = "<|eom|><|start|>assistant to=user<|message|>",
                ThinkingBudgetToolTransitionText = "<|eom|><|start|>assistant",
                RendersReasoningEffort = true,
                AppendMediaPlaceholders = (msg, sb) =>
                {
                    // The GGUF Jinja template renders an image content part as a single
                    // <|patch|> and a video part as <|video|>. The host later expands
                    // each <|patch|> into <|image_start|> + N filler rows +
                    // <|image_end|>, matching llama.cpp's mtmd chunking for
                    // PROJECTOR_TYPE_MUSE_GLIMMER.
                    if (msg.IsVideo && msg.ImagePaths != null)
                        sb.Append("<|video|>");
                    else if (msg.ImagePaths != null)
                        foreach (var _ in msg.ImagePaths) sb.Append("<|patch|>");
                },
                CreateOutputParser = () => new MuseGlimmerOutputParser(),
                // Every assistant message is wrapped in <|start|>...<|message|>...
                // <|eom|>/<|eot|> framing and its reasoning arrives on the "to=self"
                // channel, so an unparsed stream shows the raw tags and the whole chain
                // of thought as if it were the answer.
                OutputParserAlwaysRequired = true,
                // With thinking off no trigger: the direct-answer prompt completes the
                // user header, so the grammar constrains the body from token 0. With
                // thinking on the reply is " to=self<|message|>...",
                // then "<|start|>assistant to=user<|message|>" and the answer - every
                // answer header in the 2026-09-16 --thinking run (65/65) had that
                // recipient - so the grammar arms after it. Without a trigger
                // response_format + think=true could only be refused (HTTP 400).
                ThinkingGrammarActivationTrigger = "to=user<|message|>",
            });

            // Muse-Glimmer 1.5 (a "muse-glimmer" GGUF whose template IsMuseGlimmer15Template recognizes: MuseGlimmerRuntimeModel
            // relabels it). The turn framing and the ATEM tool calls are 1.0's; its template is Muse Spark's generation: a
            // commentary channel, reasoning strength 8 / 32 / 256 / 512 for low / medium / high / xhigh (xhigh by default), a
            // system header in every conversation, and caller text whose control tokens it escapes.
            Register(new ChatProtocol
            {
                Id = MuseGlimmer15,
                RendersXHighEffort = true,
                Architectures = new[] { MuseGlimmer15 },
                TemplateEscapesControlTokens = true,
                TypedMediaParts = MuseVideoFrames.TypedParts,
                CapsVideoFrames = true,
                TemplateAssistantHeaderAnchor = "<|start|>assistant",
                RepliesOpenWithHeader = true,
                // A reasoning message, opened and closed, before the answer's header. Opened at the answer alone, the released
                // INT4 checkpoint often repeats one sentence to the end, or only echoes the question, under greedy sampling
                // (5 of 6 essays, in llama.cpp 4 to 5 of 6; also ordinary chat turns). None of these does with this prompt,
                // which is also what llama.cpp writes for a thinking budget of 0.
                DirectAnswerGenerationSuffix = " to=self<|message|><|eom|><|start|>assistant to=user<|message|>",
                ThinkingBudgetUsesOutputParser = true,
                ThinkingBudgetTransitionText = "<|eom|><|start|>assistant to=user<|message|>",
                ThinkingBudgetToolTransitionText = "<|eom|><|start|>assistant",
                RendersReasoningEffort = true,
                SharesTemplatePreamble = true,
                AppendMediaPlaceholders = (msg, sb) =>
                {
                    foreach (string type in MuseVideoFrames.TypedParts(msg))
                        sb.Append(type == "video" ? MuseVideoFrames.VideoPlaceholder : MuseVideoFrames.ImagePlaceholder);
                },
                CreateOutputParser = () => new MuseGlimmerOutputParser(hasCommentaryChannel: true),
                OutputParserAlwaysRequired = true,
                ThinkingGrammarActivationTrigger = "to=user<|message|>",
            });

            Register(new ChatProtocol
            {
                Id = "deepseek41",
                Architectures = new[] { "deepseek41", "deepseek_v41" },
                RendersDeveloperRole = true,
                CapsVideoFrames = true,
                AppendMediaPlaceholders = (msg, sb) =>
                {
                    if (msg.ImagePaths != null)
                        for (int i = 0; i < msg.ImagePaths.Count; i++)
                        {
                            if (msg.ImageTimestamps?.Count == msg.ImagePaths.Count && msg.ImageTimestamps[i] is double time)
                                sb.Append("Frame at ").Append(time.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture))
                                    .Append(" seconds: ");
                            sb.Append(ChatTemplate.DeepSeek41ImagePlaceholder);
                            if (msg.ImageTimestamps?.Count == msg.ImagePaths.Count && msg.ImageTimestamps[i].HasValue)
                                sb.Append('\n');
                        }
                },
                Render = r => ChatTemplate.RenderDeepSeek41(r.Messages, r.AddGenerationPrompt, r.EnableThinking, r.Tools),
                PreferOwnRenderer = _ => true,
                CreateOutputParser = () => new DeepSeek41OutputParser(),
                OutputParserAlwaysRequired = true,
                ThinkingGrammarActivationTrigger = "</think>",
                ThinkingBudgetEndToken = "</think>",
                AllowRawAssistantTokenSplicing = false,
            });

            Register(new ChatProtocol
            {
                Id = "minimax-m3",
                Architectures = new[] { "minimax-m3", "minimax_m3" },
                RendersDeveloperRole = true,
                // The M3.1 template has no thinking switch ("Current thinking mode:
                // adaptive", bare `]~b]ai\n` generation prompt), and TensorSharp's
                // `think` is a boolean whose absence reads as false. So think=false renders
                // the template exactly as shipped - the model decides, as it does under HF
                // and llama.cpp (whose enable_thinking=false leaves this template's prompt
                // unchanged too) - and think=true opens the block for it, the engine
                // convention for the older M3 template's thinking_mode=enabled. The
                // renderer's Disabled mode (a `</mm:think>` prefix, "begin your response
                // directly after the </mm:think> prefix") has no request surface yet.
                Render = r => ChatTemplate.RenderMiniMaxM3(r.Messages, r.AddGenerationPrompt, r.Tools,
                    r.EnableThinking ? MiniMaxM3ThinkingMode.Enabled : MiniMaxM3ThinkingMode.Adaptive,
                    r.ReasoningEffort),
                // Recursive to_xml macro, namespace(), items() and Python json.dumps
                // spacing: the feature set the lightweight Jinja engine renders
                // inconsistently. The renderer is checked byte for byte against HF.
                PreferOwnRenderer = _ => true,
                // One `]<]image[>[` per image; the injector expands it into the
                // start/end-of-image pair around N rows. Sampled video frames go the
                // same way (see AppendMiniMaxM3MediaPlaceholders), one image's worth of
                // rows each, so long clips are capped.
                AppendMediaPlaceholders = ChatTemplate.AppendMiniMaxM3MediaPlaceholders,
                CapsVideoFrames = true,
                // Reasoning, the bare `</mm:think>` prefix and the namespaced XML tool
                // calls all arrive as text (the markers are USER_DEFINED tokens, which
                // detokenize), so an unparsed reply would show all of it as the answer.
                CreateOutputParser = () => new MiniMaxM3OutputParser(),
                OutputParserAlwaysRequired = true,
                // The answer starts after `</mm:think>` in both modes: the end of a
                // reasoning block, or the bare prefix the model writes when it does not
                // think. A response_format grammar armed from token 0 would forbid that
                // prefix and push the model off its trained reply shape. (A reply that
                // skips the prefix entirely is left unconstrained; the reply shape the
                // template trains always has it.)
                GrammarActivationTrigger = ChatTemplate.MiniMaxM3ThinkClose,
                ThinkingGrammarActivationTrigger = ChatTemplate.MiniMaxM3ThinkClose,
                // `<effort>low|medium|high</effort>` in the system block.
                RendersReasoningEffort = true,
                // The system block (identity, thinking instructions, model id) and the
                // default developer turn open every conversation.
                SharesTemplatePreamble = true,
                // Every past assistant turn re-renders its reasoning (all-turn visible)
                // or a bare `</mm:think>`.
                RendersAssistantReasoning = true,
                // History reproduces the model's own `<mm:think>`/`</mm:think>`; only a
                // think=true prompt's opener is not part of the turn's raw tokens.
                AssistantGenerationSuffix = thinking => thinking ? ChatTemplate.MiniMaxM3ThinkOpen : null,
                // The renderer leaves a raw-token turn unframed itself; nothing to strip.
                EmitsEmptyThinkBlockForPastTurns = _ => false,
                // Tool results are framed from role=tool alone (one `]~b]tool` turn per
                // run), never from the preceding assistant's structured calls.
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                // `<mm:think>` (200059) and `</mm:think>` (200060) are single tokens. No
                // ThinkingBudgetOpenToken: the model opens the block itself in adaptive mode
                // (think=false, the template as shipped), and declaring the opener would arm
                // the unrequested-channel cap (UnrequestedThinkingBudgetFor, ~64 tokens) on
                // that normal reasoning, which HF and llama.cpp never truncate. think=true
                // opens the block in the prompt, so its budget needs no opener either.
                ThinkingBudgetEndToken = ChatTemplate.MiniMaxM3ThinkClose,
            });

            Register(new ChatProtocol
            {
                Id = "glm-dsa",
                Architectures = new[] { "glm-dsa", "glm_dsa" },
                RendersDeveloperRole = true,
                Render = r => ChatTemplate.RenderGlmDsa(r.Messages, r.AddGenerationPrompt, r.EnableThinking, r.Tools),
                // The shipped template is built out of macros, namespaces, tojson and a
                // visible_text walker over structured content - the exact feature set
                // the lightweight Jinja engine renders inconsistently.
                PreferOwnRenderer = _ => true,
                CreateOutputParser = () => new GlmDsaOutputParser(),
                OutputParserAlwaysRequired = true,
                // The thinking-on prompt ends `<|assistant|><think>` and `</think>` is one
                // trained token, so the budget closes the block and the answer follows;
                // without it a turn that reached the budget ended with an empty answer.
                ThinkingBudgetEndToken = "</think>",
                ThinkingBudgetClosingText = HandOverToAnswer,
            });

            Register(new ChatProtocol
            {
                Id = "glm5next",
                Architectures = new[] { "glm5next", "glm5-next" },
                RendersDeveloperRole = true,
                // GLM-5.3-Flash ALWAYS opens a <think> block in the generation prompt
                // (its template has no thinking-off shape), with no newline after it.
                // Re-rendered history goes through the template's empty-<think></think>
                // branch; stripping that restores the half the cache actually holds.
                AssistantGenerationSuffix = _ => "<think>",
                EmitsEmptyThinkBlockForPastTurns = _ => true,
                Render = r => ChatTemplate.RenderGlm5Next(r.Messages, r.AddGenerationPrompt, r.EnableThinking, r.Tools, r.ReasoningEffort),
                RendersReasoningEffort = true,
                // Low, High and Max: xhigh is Max (see Glm5NextTemplateReasoningEffort).
                TemplateReasoningEffort = ChatTemplate.Glm5NextTemplateReasoningEffort,
                AppendMediaPlaceholders = (msg, sb) =>
                {
                    // The template's emit_image() macro. The host later expands the
                    // single <|image|> into N placeholder tokens matching the merged
                    // patch count.
                    if (msg.ImagePaths != null)
                        foreach (var _ in msg.ImagePaths)
                            sb.Append("<|begin_of_image|><|image|><|end_of_image|>");
                },
                // The published template opens <think> unconditionally, so the reply
                // is parsed as reasoning first even under think:false.
                CreateOutputParser = () => new GlmDsaOutputParser(promptAlwaysOpensThinking: true),
                OutputParserAlwaysRequired = true,
                // response_format under think:true arms the grammar after the reasoning
                // block closes, as for the other always-reasoning families.
                ThinkingGrammarActivationTrigger = "</think>",
                // `</think>` is token 154842 in GLM-5.3-Flash: the budget closes the block
                // and the answer follows, where the hard stop ended the turn empty. The
                // family declares no open token, so an ordinary family with thinking off
                // would get no budget for a channel the request did not ask for...
                ThinkingBudgetEndToken = "</think>",
                ThinkingBudgetClosingText = HandOverToAnswer,
                // ...except that this template opens the block with thinking off as well.
                PromptAlwaysOpensThinking = true,
            });

            Register(new ChatProtocol
            {
                Id = "nemotron_h",
                Architectures = new[] { "nemotron_h", "nemotron_h_moe", "nemotron_h_omni" },
                // Two turn formats share this architecture name: ChatML (Nemotron 3
                // Nano / Omni) and <SPECIAL_10>System / <SPECIAL_11>User|Assistant
                // (Nemotron-H 8B/47B Reasoning-128K). The embedded template says which
                // one the checkpoint was trained on.
                Render = r => ChatTemplate.IsNemotronHReasoningTemplate(r.GgufTemplate)
                    ? ChatTemplate.RenderNemotronHReasoning(r.Messages, r.AddGenerationPrompt, r.Tools, r.EnableThinking)
                    : ChatTemplate.RenderNemotron(r.Messages, r.AddGenerationPrompt, r.Tools, r.EnableThinking, r.GgufTemplate),
                PreferOwnRenderer = _ => true,
                CreateOutputParser = () => new NemotronOutputParser(NemotronHStrayReasoningWindow),
                // Reasoning-128K writes a made-up tool response after its call. Nemotron 3
                // Nano / Omni write one <tool_call> per parallel call, so they keep going.
                ToolCallEndsTurn = ChatTemplate.IsNemotronHReasoningTemplate,
                // Reasoning-128K reasons past its closed `<think></think>` and closes the
                // block itself, after tool results and on first rounds alike. The parser is
                // told the prompt's tail only for this template, so Nemotron 3 ChatML parses
                // as before.
                ThinkingOffReplyMayReason = ChatTemplate.IsNemotronHReasoningTemplate,
                // Both templates render a tool result from the tool message alone, so a
                // calling round's raw tokens can stand in for it. Re-rendered, the call is
                // not what the model wrote (Reasoning-128K writes Python calls), and the
                // recurrent state cannot rewind: each round re-prefilled the conversation.
                ToolCallRawSplicing = ToolCallRawSplicing.Always,
                // Both generation prompts open the reply, and the cache holds that opening in
                // front of the reply's tokens. A past turn is rendered as bare content
                // (Reasoning-128K) or behind a closed `<think></think>` whatever it was
                // generated under (ChatML), so that block goes and the turn's own opening is
                // put back.
                AssistantGenerationSuffix = ChatTemplate.NemotronHGenerationPromptOpening,
                EmitsEmptyThinkBlockForPastTurns = _ => true,
                ModelWrittenTurnSeparator = template => ChatTemplate.IsNemotronHReasoningTemplate(template) ? "\n" : null,
                // Thinking on primes `<think>\n` after the assistant marker (thinking off
                // renders the closed `<think></think>`), so the answer starts after the
                // model's own `</think>` - the same boundary the Nemotron 3.5 GGUF
                // template uses. The JSON grammar arms there.
                ThinkingGrammarActivationTrigger = "</think>",
                // Nemotron 3.5 / Omni vocabularies carry `</think>` as one token, so the
                // thinking budget closes the block and the answer (and an armed grammar)
                // follows inside max_tokens. The Nemotron-H Reasoning-128K GGUFs spell it
                // in several tokens; WithThinkingBudget then declines and the generic
                // explained stop stays in place.
                ThinkingBudgetEndToken = "</think>",
            });

            Register(new ChatProtocol
            {
                Id = "hunyuan-dense",
                Architectures = new[] { "hunyuan-dense" },
                Render = r => ChatTemplate.RenderHunyuanDense(r.Messages, r.AddGenerationPrompt),
                // Official Hy-MT2 jinja (BOS + add_generation_prompt). The
                // renderer never emits tool declarations or role:"tool" results.
                RendersToolDeclarations = false,
                RendersToolResultMessages = false,
                PreferOwnRenderer = _ => true,
            });

            Register(new ChatProtocol
            {
                Id = "mistral3",
                Architectures = new[] { "mistral3" },
                Render = r => ChatTemplate.RenderMistral3(r.Messages, r.AddGenerationPrompt),
                // Two separate losses, both silent. r.Tools is discarded before the
                // renderer is called, so no tool is ever declared; and the renderer's
                // message loop handles only "user" and "assistant", so a role:"tool"
                // message is written nowhere at all - an agentic loop would feed a
                // result back into a prompt that does not contain it and the model
                // would call the same tool again until its budget ran out.
                RendersToolDeclarations = false,
                RendersToolResultMessages = false,
                PreferOwnRenderer = _ => true,
                AppendMediaPlaceholders = (msg, sb) =>
                {
                    if (msg.ImagePaths != null)
                        foreach (var _ in msg.ImagePaths) sb.Append("[IMG]");
                },
            });
        }

        // One <|vision_start|><|image_pad|><|vision_end|> per still image; sampled
        // video frames (frames with a source time) render as the Qwen3-VL video
        // layout, one <|video_pad|> block per temporal pair. QwenVideoFrames is the
        // single definition of that grouping, shared with the injector.
        private static void AppendQwenVisionPads(ChatMessage msg, System.Text.StringBuilder sb)
            => QwenVideoFrames.AppendPlaceholders(msg, sb);

        /// <summary>Pictures and videos, and the clips that a thinker of Sophon-Realtime v2 hears (any other model of the family refuses them
        /// before its prompt is rendered).</summary>
        private static void AppendQwen35Placeholders(ChatMessage msg, System.Text.StringBuilder sb)
        {
            AppendQwenVisionPads(msg, sb);
            ChatTemplate.AppendSophonAudioPlaceholders(msg, sb);
        }
    }
}
