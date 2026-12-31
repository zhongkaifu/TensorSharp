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
using TensorSharp.Runtime;

namespace TensorSharp.Cli
{
    /// <summary>
    /// The full usage page, shown for a bare <c>TensorSharp.Cli</c> invocation
    /// or <c>--help</c>. Every operator-facing flag is documented with a
    /// description, its default value, the accepted range where one applies,
    /// and a copy-pasteable example, so a new user can learn the tool from the
    /// help text alone. Mirrors the layout of the server's usage page
    /// (<c>ServerUsage</c> in TensorSharp.Server).
    /// </summary>
    internal static class CliUsage
    {
        public static bool IsHelpRequested(string[] args)
        {
            if (args == null)
                return false;
            foreach (string a in args)
            {
                if (string.Equals(a, "--help", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(a, "-h", StringComparison.OrdinalIgnoreCase) ||
                    string.Equals(a, "-?", StringComparison.Ordinal) ||
                    string.Equals(a, "/?", StringComparison.Ordinal))
                {
                    return true;
                }
            }
            return false;
        }

        /// <summary>One option entry on the usage page.</summary>
        private readonly record struct OptionHelp(string Flag, string Description, string Example);

        // Grouped by task. Keep flags in sync with the switch in
        // Program.MainCore (sampling flags: Program.TryParseSamplingFlag; every documented
        // flag reaches it in the one spelling NormalizeOptionSpellings writes),
        // with CliLoggingSetup.ParseFromArgs, and with the
        // shared option parsers that run before the switch: CodeExecOptions.Parse,
        // SkillHostOptions.Parse and SpeculativeCliFlags.Apply. CliUsageTests
        // asserts the constant-table families are all documented here.
        private static readonly (string Section, OptionHelp[] Options)[] Sections =
        {
            ("Model and prompt input", new[]
            {
                new OptionHelp("--model <path>",
                    "GGUF model or a local Qwen4 Hugging Face safetensors snapshot. " +
                    "Required for every mode except --list-gpus and --test-templates. Default: none.",
                    "--model gemma-4-E4B-it-Q8_0.gguf"),
                new OptionHelp("--input <file>",
                    "UTF-8 text file with the prompt. Default: a built-in demo prompt (\"What is 1+1?\"); when an " +
                    "image/audio/video is attached without --input, a matching \"describe this ...\" prompt is used.",
                    "--input prompt.txt"),
                new OptionHelp("--system <text>",
                    "System prompt for the conversation. Default: none (the model's own template default applies).",
                    "--system \"You are a terse assistant.\""),
                new OptionHelp("--system-file <path>",
                    "Read the system prompt from a UTF-8 text file instead of the command line. Default: none.",
                    "--system-file persona.txt"),
                new OptionHelp("--pdf <file>",
                    "PDF document input. A born-digital PDF has its text layer extracted and inlined into the " +
                    "message (no truncation); a scanned/image-only PDF is rendered to page images and needs a " +
                    "vision-capable model (see --mmproj). Combine with --input to ask a question about the " +
                    "document. Default: none.",
                    "--pdf report.pdf --input question.txt"),
                new OptionHelp("--tools <file>",
                    "JSON file with an array of tool/function definitions to expose to the model (function " +
                    "calling). Default: none.",
                    "--tools tools.json"),
                new OptionHelp("--skills-dir <path>",
                    "Directory to scan for Agent Skills (SKILL.md bundles). A root may hold one skill or many, " +
                    "nested up to three levels, so a checkout of a skills repository works as-is. Repeat the " +
                    "flag for several; command-line roots replace all roots from config files. A later config " +
                    "file's roots replace those from earlier files. Earlier roots win a name clash. Default: " +
                    "existing .agents/skills " +
                    "directories from the working directory up to its Git repository root (nearest first), " +
                    "then skills/ next to the binary, created on first run. Outside a repository only the " +
                    "working directory is considered. Explicit roots or path-separated TS_SKILLS_DIR " +
                    "replace these defaults; personal skill directories are not loaded automatically.",
                    "--skills-dir ./skills"),
                new OptionHelp("--skill <name>",
                    "Use this skill for the run: its instructions go into the prompt and the model is told to " +
                    "follow them. Repeat the flag for several. Run --list-skills for the names. Default: none " +
                    "selected (other installed skills are still advertised so the model can pick one up).",
                    "--skill pdf --skill xlsx"),
                new OptionHelp("--list-skills",
                    "Print every installed skill, with the load errors for any directory that failed, and exit. " +
                    "Needs no --model. Default: off.",
                    "--list-skills"),
                new OptionHelp("--no-skills",
                    "Disable Agent Skills entirely for this run. Default: enabled " +
                    "(TS_NO_SKILLS env var overrides).",
                    "--no-skills"),
                new OptionHelp("--skills-no-discovery",
                    "Show the model only the skills named with --skill, instead of also advertising the rest of " +
                    "the registry so it can pick up one you did not think of. Default: discovery on.",
                    "--skills-no-discovery"),
                new OptionHelp("--skills-allow-exec",
                    "Let the model RUN a skill's bundled scripts on this machine, with your privileges. Useful " +
                    "for skills you wrote or trust; it is arbitrary code execution for any skill you did not. " +
                    "Default: off (TS_SKILLS_ALLOW_EXEC env var overrides).",
                    "--skills-allow-exec"),
                new OptionHelp("--skills-sandbox <off|preferred|required>",
                    "How hard to insist on OS isolation for a skill's scripts. required (the default) refuses to " +
                    "run them on a machine with no sandbox rather than running them unconfined; preferred runs " +
                    "them anyway; off applies only the in-process limits. macOS uses sandbox-exec, Linux uses " +
                    "bubblewrap when bwrap 0.12.0 or newer is installed. Default: required " +
                    "(TS_SKILLS_SANDBOX env var overrides).",
                    "--skills-sandbox preferred"),
                new OptionHelp("--skills-allow-network",
                    "Let a sandboxed skill script reach the network. Default: denied " +
                    "(TS_SKILLS_ALLOW_NETWORK env var overrides).",
                    "--skills-allow-network"),
                new OptionHelp("--skills-max-rounds <N>",
                    "How many times the model may fetch skill content - or run, read and fix code - in one " +
                    "turn before it must answer. Range: 1-64. Default: 8, or 24 when --code-exec is on, because " +
                    "writing a file, running it and fixing the traceback takes more steps than reading files. " +
                    "A value set here is used as given, either way (TS_SKILLS_MAX_ROUNDS env var overrides).",
                    "--skills-max-rounds 4"),
                new OptionHelp("--mcp <id[,id...]>",
                    "Start servers from the built-in MCP catalog or your own (run --list-mcp for both) and offer " +
                    "their tools to the model as mcp__<server>__<tool>. Repeatable. Local servers run through npx " +
                    "(Node.js) or uvx (uv), found on PATH or where their installers put them (~/.local/bin, " +
                    "Homebrew); the filesystem and git servers are scoped to the working directory. In chat, " +
                    "/mcp on|off <id> starts and stops one, and /mcp add|edit|show|remove|restore|import manages " +
                    "your own, kept in ~/.tensorsharp/mcp-servers.json. Default: none (TS_MCP env var, " +
                    "comma-separated, when the flag is not given).",
                    "--chat --mcp fetch,time"),
                new OptionHelp("--mcp-config <file>",
                    "Connect to the MCP servers a JSON file lists (the mcpServers shape Claude Desktop and Cursor " +
                    "use; see docs/mcp.md), beside any --mcp servers. Default: none (TS_MCP_CONFIG env var when " +
                    "the flag is not given).",
                    "--chat --mcp-config mcp.json"),
                new OptionHelp("--list-mcp",
                    "Print the built-in MCP catalog and your own servers: each server's id, what it does, who " +
                    "maintains it, what it needs (npx or uvx, a program such as FFmpeg, an optional key) and " +
                    "whether it reaches the network, then exit. Needs no --model. Default: off.",
                    "--list-mcp"),
                new OptionHelp("--code-exec",
                    "Offer the model a 'shell' tool: it types a command, this host runs it in a sandbox, and " +
                    "the model reads back the exit code and everything it printed - how it runs code, searches, " +
                    "installs what it needs and checks its own output. Three file tools come with it, so file " +
                    "contents never have to travel through a shell command: 'read_file' returns a file's current " +
                    "contents with line numbers; 'write_file' creates a NEW file and refuses a path that already " +
                    "exists; 'apply_patch' creates, updates, deletes and renames several files in one " +
                    "all-or-nothing call, so a one-line fix costs one line instead of a whole rewritten file - " +
                    "and the host places the bytes from anchors it either finds or refuses, rather than the " +
                    "model retyping a file it half-remembers. The working directory PERSISTS for the whole " +
                    "session and is shared with any skill scripts, so one step's output is the next step's " +
                    "input, and cd and exported variables survive from call to call (PATH does not, so an " +
                    "activated virtualenv does not stay activated - installed packages are already on the " +
                    "path); the directory is released when the CLI exits. " +
                    "Separate from --skills-allow-exec on purpose: that runs a script already " +
                    "on disk, this runs commands written during the request. Needs a real sandbox (macOS " +
                    "sandbox-exec, Linux bwrap 0.12.0 or newer); without one the tool refuses rather than running unconfined - " +
                    "see --code-exec-unconfined. Commands cannot reach the network by default; " +
                    "--code-exec-allow-network is the separate explicit opt-in. Package installs do not " +
                    "grant that access: the HOST performs them rather than running the model's install " +
                    "command. Default: off " +
                    "(TS_CODE_EXEC env var overrides; any value but 0 turns it on).",
                    "--code-exec"),
                new OptionHelp("--code-exec-allow-install",
                    "Let the model install packages (pip / npm) into an environment this session keeps, so a " +
                    "later command, and a skill's scripts, can import them too. This is the half that " +
                    "touches the network, so it is a separate decision. What makes it safe is that the " +
                    "model's install command is READ, not run: the host takes the tool and the package names " +
                    "out of it, validates the names, and performs the install itself with an argument vector " +
                    "it built - then substitutes the install out of the line, so installing never widens the " +
                    "rest of the command's separately configured network policy. An option that would change " +
                    "where a package comes from (--index-url, " +
                    "-i, --find-links, --registry, a URL requirement) is refused by name, and so is an " +
                    "installer the host cannot perform (gem, cargo); -r requirements.txt is read and each " +
                    "line validated. npm install scripts never run (--ignore-scripts). pip installs prebuilt wheels; " +
                    "only on macOS, where the install's sandbox confines writes and holds the network to the " +
                    "package index, does it also build a pure-Python package that publishes no wheel " +
                    "(--prefer-binary, every compiler variable pointed at `false`); elsewhere --only-binary=:all:. " +
                    "Also what lets a skill script's missing " +
                    "dependency be installed automatically instead of just failing. Requires --code-exec. " +
                    "Default: off (TS_CODE_EXEC_ALLOW_INSTALL env var overrides).",
                    "--code-exec --code-exec-allow-install"),
                new OptionHelp("--code-exec-allow-network",
                    "Give every model-authored command unrestricted IP network access (subject to the host OS " +
                    "and firewall), so generated code can fetch URLs, follow redirects, use DNS and call " +
                    "remote APIs. This is separate " +
                    "from package-install permission and is off by default, following the same default-deny, " +
                    "explicit-opt-in principle as Codex and Claude's sandbox runtime. This mode grants the " +
                    "full host network rather than their optional domain-filtered proxy mode. Write/home-read " +
                    "confinement remains active on macOS and Linux, subject to macOS's shared /private/tmp read/write " +
                    "compatibility exception. Linux also bounds descendants with a PID namespace; macOS Seatbelt is " +
                    "inherited, but a deliberately detached child may outlive the request and every result reports that gap. Network access raises prompt-injection, " +
                    "data-exfiltration, host-local service and untrusted-download risk; credential-free host " +
                    "proxy settings are passed only in this mode. Custom-CA bundles up to 16 MiB are read once, " +
                    "with only validated public certificates copied into a read-only session snapshot; the " +
                    "source path and adjacent data are not exposed. " +
                    "Authenticated proxies need a credential-free host-side forwarder. Enable it only when needed. " +
                    "Package allow-lists and install-domain settings constrain only TensorSharp's recognised " +
                    "host installer; unrestricted generated code can fetch or execute artifacts directly. " +
                    "On Windows, --code-exec-unconfined is still required because a job object cannot " +
                    "confine filesystem access. Default: off (TS_CODE_EXEC_ALLOW_NETWORK env var overrides).",
                    "--code-exec --code-exec-allow-network"),
                new OptionHelp("--code-exec-packages <list>",
                    "Restrict installs to these package names, comma-separated; anything else is refused and " +
                    "the model is told which names are allowed. Matching is on the bare name, so a version the " +
                    "model pins (numpy==2.1.0) still matches the entry 'numpy'. Enforceable because the HOST " +
                    "performs recognised installs: it reads the names out of the model's command and builds " +
                    "the install itself, so the list applies to those requests however they were spelled. " +
                    "With unrestricted command networking this is not a security boundary, because generated " +
                    "code can fetch or execute artifacts directly. Only meaningful with --code-exec-allow-install. " +
                    "Default: empty, meaning any package.",
                    "--code-exec-packages numpy,pandas,reportlab"),
                new OptionHelp("--code-exec-install-index <url>",
                    "Package index installs are pointed at, instead of the tool's default. The host applies it - " +
                    "an --index-url the MODEL writes is still refused, because an argument the model wrote must " +
                    "never choose where a package comes from. This is for a host that cannot reach pypi.org: a " +
                    "corporate proxy, an internal mirror, or a network that filters TLS by SNI, where every " +
                    "install otherwise dies with a bare SSLError and there is no way out. The index's own host " +
                    "is admitted through the egress allowlist automatically; if the mirror serves downloads " +
                    "from a second hostname, name that one in --code-exec-install-domains as well. Default: " +
                    "unset (TS_CODE_EXEC_INSTALL_INDEX env var overrides).",
                    "--code-exec-install-index https://pypi.example.com/simple"),
                new OptionHelp("--code-exec-install-domains <list>",
                    "The hosts a host-performed install may reach, comma-separated; exact names or *.suffix " +
                    "wildcards. A loopback CONNECT proxy holds the list and the installer is pointed at it. " +
                    "On macOS the sandbox admits exactly that one port, so every other destination is " +
                    "unreachable; elsewhere the installer follows the proxy because pip and npm honour " +
                    "HTTPS_PROXY - obedience rather than confinement, with the argument vector still the " +
                    "host's. An EMPTY value disables the pinning entirely. Default: pypi.org," +
                    "files.pythonhosted.org,registry.npmjs.org (TS_CODE_EXEC_INSTALL_DOMAINS env var " +
                    "overrides; a value set with this flag wins over it).",
                    "--code-exec-install-domains pypi.org,files.pythonhosted.org"),
                new OptionHelp("--code-exec-timeout <seconds>",
                    "How long one command may run before it is killed, in seconds. A call may ask for less or " +
                    "more, up to 10 minutes; a command that runs over is stopped and the model still gets " +
                    "everything it printed first. Default: 120.",
                    "--code-exec-timeout 300"),
                new OptionHelp("--code-exec-temperature <number>",
                    "Sampling temperature for a turn in which the model can run code, 0 to 2. The built-in " +
                    "defaults are Ollama's CHAT defaults (temperature 0.8, repeat_penalty 1.1 over a 64-token " +
                    "window), inherited for API compatibility and never chosen for code: a repetition penalty " +
                    "over four lines of Python penalises the indentation, the 'return' and the closing " +
                    "delimiters that carry the code's structure. This setting also turns that penalty off. " +
                    "Only values still at the built-in default are changed, so a temperature you or a client " +
                    "asked for explicitly always wins. Give a negative number to leave sampling alone " +
                    "entirely. No temperature is set by default - neither Codex nor Claude Code sets one for " +
                    "code, so it is offered rather than applied. The repetition penalty IS removed for " +
                    "coding turns either way, because that takes away a chat default neither of them has. " +
                    "Default: not set.",
                    "--code-exec-temperature 0.1"),
                new OptionHelp("--code-exec-shell <path|name>",
                    "Which shell to run commands through, when the host's own choice is wrong or absent. The " +
                    "default is bash (then sh) on macOS and Linux, and PowerShell on Windows - where a bare " +
                    "'bash' on PATH is refused on purpose, because it is the WSL launcher and would run the " +
                    "command inside a VM the sandbox cannot reach. Point this at a real bash (Git Bash, MSYS2) " +
                    "to use one there. Default: chosen by platform.",
                    "--code-exec-shell /opt/homebrew/bin/bash"),
                new OptionHelp("--code-exec-max-output <bytes>",
                    "How much of a command's output is kept. What is dropped comes out of the MIDDLE, so the " +
                    "end of a build or a test run - where the failure is - always survives. Default: 32768.",
                    "--code-exec-max-output 65536"),
                new OptionHelp("--code-exec-unconfined",
                    "Run the model's commands even where the OS cannot confine them. This is the escape hatch " +
                    "for a machine that is yours - on Windows, where a job object bounds CPU and memory but " +
                    "cannot restrict one file or one socket, it is the only way to use the tool at all. It " +
                    "means model-written commands run with your account's access to the filesystem and the " +
                    "network. TensorSharp.Server accepts it too, for the same reason - without it --code-exec " +
                    "is inert on Windows - but there it is a statement about a machine others may reach, so " +
                    "set it only on your own. Default: off.",
                    "--code-exec --code-exec-unconfined"),
                new OptionHelp("--think",
                    "Enable the model's thinking/reasoning mode on architectures that support it (e.g. Qwen 3.5, " +
                    "Gemma 4). Default: off.",
                    "--think"),
                new OptionHelp("--reasoning-effort <level>",
                    "How much the model reasons before it answers: low, medium, high or xhigh; turns thinking on. " +
                    "A model whose chat template reads the level (GPT-OSS, Qwen3.8-27B, Qwen4, GLM-5.3 Flash, " +
                    "Inkling 2, Mistral 5, Muse, MiniMax-M3) renders it; a model that only closes its reasoning with a trained " +
                    "token (Qwen 3.5 / 3.6, Gemma 4, ...) caps the reasoning at 1,024 tokens for low and 4,096 for " +
                    "medium, and high adds no cap. Interactive chat shows the levels the loaded model offers with " +
                    "/effort. Default: the model's own default.",
                    "--reasoning-effort low"),
                new OptionHelp("--max-tokens <N>",
                    "Maximum number of tokens to generate. Range: >= 0; zero prefills without output in " +
                    "non-interactive generation. Interactive chat requires a positive limit. Default: none: generation " +
                    "runs until the model ends it or the context window is full, with no thinking budget (--test, " +
                    "--bench-kvcache, --multi-turn-test and DiffusionGemma's block count use 100).",
                    "--max-tokens 1024"),
                new OptionHelp("--output <file>",
                    "Write the generated text to a file instead of stdout (for Qwen-Image-2.1: the output image, " +
                    "default generated.png, or edited.png when --image is given). Default: print to stdout.",
                    "--output answer.txt"),
            }),
            ("Multimodal input (vision / audio / video models)", new[]
            {
                new OptionHelp("--image <file>",
                    "Image input for a vision model (PNG/JPEG/...). Repeatable: for image editing every --image is a " +
                    "reference picture, in command-line order, and the prompt names the pictures the way the model " +
                    "does: Qwen-Image-2.1 tags them <image1>, <image2>, ... ahead of the prompt; MiniMax-H3-Image (up " +
                    "to 16) calls them <Picture 1>, <Picture 2>, ... Default: none.",
                    "--image photo.jpg"),
                new OptionHelp("--audio <file>",
                    "Audio input for an audio-capable model (Gemma 4, LFM3-Omni, Sophon-Realtime, ...). Without --input " +
                    "the clip is described; Sophon-Realtime answers what is said in it. Default: none.",
                    "--audio speech.wav"),
                new OptionHelp("--video <file>",
                    "Video input: frames are extracted and fed to the vision encoder. Default: none.",
                    "--video clip.mp4"),
                new OptionHelp("--mmproj <path|none>",
                    "Multimodal projector (vision/audio encoder) that pairs with the model: an mmproj GGUF, or " +
                    "- for the Gemma 4 family - a HuggingFace .safetensors shard holding the vision tower, for " +
                    "checkpoints published without an mmproj (diffusiongemma-26B-A4B-it); a shard is never " +
                    "auto-detected, so name it here. Sophon-Realtime's is its ear (ear/ear.safetensors); it speaks " +
                    "with the talker/ folder beside that one and, for the 4B, voices/. 'none' loads no projector and skips " +
                    "the lookup below. " +
                    "Default: when --image, --audio or --video is given, looked up next to the model by the " +
                    "architecture's own file names - Gemma 4: gemma-4-mmproj-F16.gguf; Qwen 3.5 family: " +
                    "Qwen3.5-mmproj-F16.gguf, or for Bonsai2 Ternary-Bonsai-2-27B-mmproj-BF16.gguf or " +
                    "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf; Muse-Glimmer: *mmproj*Muse*Glimmer*.gguf; " +
                    "GLM-5.x, Mistral 5 and Qwen 3.8 Flash Next: " +
                    "*mmproj*.gguf; Mistral 3: mistral3-mmproj.gguf or *mmproj*istral*.gguf; Nemotron-H: " +
                    "*Nemotron*mmproj*.gguf or *mmproj*Nemotron*.gguf; DeepSeek V4.1: deepseek41.vision.gguf; " +
                    "Sophon-Realtime: ear/ear.safetensors. " +
                    "Pass it explicitly for anything else.",
                    "--mmproj mmproj-gemma-4-E4B-it-Q8_0.gguf"),
                new OptionHelp(ChatTemplateFile.Flag + " <path>",
                    "Jinja chat template file that replaces the model's GGUF template (tokenizer.chat_template), as " +
                    "llama.cpp's --chat-template-file does: for a repository's corrected chat_template.jinja, or a GGUF " +
                    "converted without one. Parsed at startup; a file this engine cannot parse is a configuration " +
                    "error. Used even for families TensorSharp normally renders with its own renderer. Only the " +
                    "template text changes: output parsing, tool-call parsing and BOS handling stay the model " +
                    "family's. Default: the GGUF's template.",
                    ChatTemplateFile.Flag + " chat_template.jinja"),
            }),
            ("Speech output (TTS models; LFM3-Omni and Sophon-Realtime with their --mmproj)", new[]
            {
                new OptionHelp("--tts",
                    "Speak --prompt (or --input) with the model's text-to-speech and write the WAV to --output " +
                    "(default speech.wav). A dedicated TTS model (Kokoro) always synthesizes; a chat model that also " +
                    "speaks (LFM3-Omni, Sophon-Realtime) synthesizes only with --tts - without it the prompt is a chat " +
                    "turn. LFM3-Omni renders the GGUF's \"tts\" template (as llama-tts) and speaks 80 ms frames until its " +
                    "end-of-speech frame (at most 512 frames); Sophon-Realtime's talker reads the text itself. Both take " +
                    "--voice, --language, --seed and --speech-temperature. Default: off.",
                    "--tts --prompt \"Hello there.\" --voice male --output hello.wav"),
                new OptionHelp("--speech-out <file>",
                    "A single-prompt chat reply is also spoken (LFM3-Omni, Sophon-Realtime): its speech is written to " +
                    "this WAV file (24 kHz mono 16-bit) and its text - the speech's transcript - printed as usual. " +
                    "Refused for a model without speech output, the interactive chat, JSONL batches, benchmarks, and " +
                    "with selected skills, --code-exec or --tools (discovered skills are not offered to it). Default: none " +
                    "(a text reply).",
                    "--input question.txt --speech-out reply.wav"),
                new OptionHelp("--speech-mode <interleaved|audio>",
                    "How a --speech-out reply speaks: interleaved = text and speech in turns (6 text tokens, then " +
                    "12 frames of 80 ms; the text is the transcript; the system prompt gets \"Respond with " +
                    "interleaved text and audio.\"), audio = speech only (no transcript). LFM3-Omni speaks both in " +
                    "English only: a reply in another language (--language) is its text reply spoken by its TTS. " +
                    "Sophon-Realtime speaks its text as it writes it, whatever the mode. " +
                    "Needs --speech-out. Default: interleaved.",
                    "--speech-out reply.wav --speech-mode audio"),
                new OptionHelp("--speech-temperature <t>",
                    "Temperature of the speech codes of --tts or --speech-out (0 = argmax). The text slots keep " +
                    "--temperature. Range: 0 or more. Default: the model's (LFM3-Omni: 0.4, with repetition penalty " +
                    "1.2 over 64 frames; Sophon-Realtime: 0.7).",
                    "--speech-temperature 0.6"),
                new OptionHelp("--voice <name>",
                    "Voice of the speech: a Kokoro voice (zf_xiaoxiao, af_heart, ...), female / male for LFM3-Omni " +
                    "(the voice is named in the system prompt), or chelsie / brand for Sophon-Realtime-4B-Flash (the files of its " +
                    "voices/ folder) and chelsie for v2. Case does not matter. Default: the model's first (LFM3-Omni: female; " +
                    "Sophon-Realtime: chelsie).",
                    "--voice male"),
                new OptionHelp("--language <code>",
                    "Language of the speech (--tts, --speech-out) or of the audio to transcribe (Whisper). LFM3-Omni " +
                    "speaks ar, da, de, el, en (en-us), en-gb, es, fi, fr, he, it, ja, ko, nl, pl, pt, sv, tr, zh; its " +
                    "interleaved and audio modes speak English only, so a --speech-out reply in another language is " +
                    "generated as text and spoken sentence by sentence by its TTS. Sophon-Realtime speaks zh and en (its " +
                    "voices' languages; the talker also knows de, es, fr, it, ja, ko, pt and ru). Default for both: the " +
                    "language the text is written in (Chinese characters zh, kana ja, Hangul ko, Arabic, Hebrew, Greek; " +
                    "Latin letters en); detected for Whisper.",
                    "--language zh"),
            }),
            ("Compute backend and GPUs", new[]
            {
                new OptionHelp("--backend <type>",
                    "Compute backend: cpu, cuda (direct CUDA), mlx (Apple), ggml_cpu, ggml_metal, ggml_cuda, or " +
                    "ggml_vulkan. Default: auto, as the server: ggml_metal on macOS; elsewhere ggml_cuda when this build " +
                    "has CUDA and the driver reports a usable CUDA device, else ggml_cpu (the startup log names the choice and " +
                    "its reason).",
                    "--backend ggml_cuda"),
                new OptionHelp("--gpu-device <N>",
                    "Vulkan device index for the ggml_vulkan backend on multi-GPU hosts (e.g. an integrated Intel " +
                    "GPU next to a discrete NVIDIA one). Range: >= 0 (see --list-gpus). Default: 0 " +
                    "(TS_GGML_VULKAN_DEVICE env var overrides).",
                    "--backend ggml_vulkan --gpu-device 1"),
                new OptionHelp("--list-gpus",
                    "List the Vulkan devices ggml-vulkan can see (index + adapter name) and exit. No model needed.",
                    "--list-gpus"),
            }),
            ("Model placement (multi-GPU)", new[]
            {
                new OptionHelp("--tp <N>",
                    "Use tensor parallelism across N local GPUs: shard supported weight tensors and combine " +
                    "their results on every token. Applies to supported architectures on cuda, ggml_cuda, and " +
                    "ggml_vulkan. Unsupported architectures/backends are refused; this option never selects a layer split. " +
                    "Use --layer-split for whole-layer placement, or both together for hybrid placement " +
                    "(--layer-split P stages of --tp T GPUs each, T x P GPUs; architectures on the shared decoder runtime). " +
                    "Default: TENSORSHARP_TP_DEGREE or 1; the CLI overrides the environment.",
                    "--backend ggml_cuda --tp 2"),
                new OptionHelp("--layer-split <N>",
                    "Place contiguous runs of whole layers across N local GPUs. This increases capacity; " +
                    "it does not shard weight tensors or promise faster decoding. Requires an architecture with " +
                    "layer placement on the chosen backend (ggml_cuda/ggml_vulkan, or cuda for supported families). Unsupported combinations " +
                    "are refused. Add --tp-node-id/--tp-peers for multiple nodes with a supported stage executor " +
                    "(DeepSeek V4.1 on ggml_cuda, Mistral 3 on ggml_cuda/ggml_vulkan, Qwen 3.5 on cuda/ggml_cuda/ggml_vulkan); " +
                    "--layer-split 1 runs one stage per node. With --tp T above 1 each stage is a T-GPU tensor-parallel group, " +
                    "in one process or on each node. Across nodes on the shared decoder runtime (Qwen 3.5, Mistral 3) every " +
                    "node sets its own --layer-split and --tp, so nodes with different GPU counts form one pipeline, layers " +
                    "split by each node's GPU memory; other executors need the same --layer-split and no --tp on every node. " +
                    "Default: TENSORSHARP_LAYER_SPLIT_DEGREE or 1; the CLI overrides the environment.",
                    "--backend ggml_cuda --layer-split 2"),
                new OptionHelp("--tp-node-id <N>",
                    "This node's 0-based ID for multi-node tensor parallelism or layer splitting over TCP. Node 0 is " +
                    "the driver that owns sampling and prints the output; every other node runs a worker loop that " +
                    "mirrors the driver. Requires --tp-peers. Range: 0 to (number of nodes - 1). Default: none — " +
                    "single-node.",
                    "--tp 2 --tp-node-id 0 --tp-peers 192.168.1.10:9500,192.168.1.11:9500"),
                new OptionHelp("--tp-peers <list>",
                    "Comma-separated host:port (or [IPv6]:port) list of ALL nodes in the cluster, ordered by node " +
                    "ID; every node passes the identical list. Requires --tp-node-id. Default: none.",
                    "--tp-peers 192.168.1.10:9500,192.168.1.11:9500"),
            }),
            ("Sampling (batch runs are greedy; interactive chat samples - see below)", new[]
            {
                new OptionHelp("--temperature <f>",
                    "Sampling temperature: 0 = greedy (always the most probable token), higher = more random. " +
                    "Typical range: 0.0-2.0. Default: 0 for one-shot/batch runs, 0.8 for --interactive " +
                    "(overridden by the model's own general.sampling.temp when the GGUF ships one). " +
                    "Greedy chat degenerates into endless repetition on long answers, which is why " +
                    "--interactive does not default to it.",
                    "--temperature 0.7"),
                new OptionHelp("--top-k <N>",
                    "Keep only the K most probable tokens; 0 disables the filter. Typical range: 20-100. " +
                    "Default: 0 for one-shot/batch runs, 40 for --interactive (or the GGUF's general.sampling.top_k).",
                    "--top-k 40"),
                new OptionHelp("--top-p <f>",
                    "Nucleus sampling: keep the smallest token set whose cumulative probability exceeds P; 1.0 " +
                    "disables. Range: 0.0-1.0. Default: 1.0 for one-shot/batch runs, 0.95 for --interactive " +
                    "(or the GGUF's general.sampling.top_p).",
                    "--top-p 0.9"),
                new OptionHelp("--min-p <f>",
                    "Drop tokens whose probability is below min-p x the top token's probability; 0 disables. " +
                    "Range: 0.0-1.0. Default: 0 for one-shot/batch runs, 0.05 for --interactive.",
                    "--min-p 0.05"),
                new OptionHelp("--repeat-penalty <f>",
                    "Multiplicative penalty on recently generated tokens; 1.0 = none, > 1.0 discourages " +
                    "repetition. Typical range: 1.0-1.5. Default: 1.0.",
                    "--repeat-penalty 1.1"),
                new OptionHelp("--repeat-last-n <N>",
                    "How many of the most recent tokens the repeat/presence/frequency penalties consider; " +
                    "0 disables history penalties, -1 uses the whole history. Spelled as on the server and as " +
                    "the request field repeat_last_n, so one config key drives both hosts. Default: 64.",
                    "--repeat-last-n 128"),
                new OptionHelp("--presence-penalty <f>",
                    "Additive penalty on any token that has already appeared; 0 disables. Typical range: 0.0-2.0. " +
                    "Default: 0.",
                    "--presence-penalty 0.2"),
                new OptionHelp("--frequency-penalty <f>",
                    "Additive penalty proportional to how often a token has appeared; 0 disables. Typical range: " +
                    "0.0-2.0. Default: 0.",
                    "--frequency-penalty 0.3"),
                new OptionHelp("--seed <N>",
                    "Random seed for reproducible sampling; -1 = non-deterministic (time-based). Default: -1.",
                    "--seed 42"),
                new OptionHelp("--stop <text>",
                    "Stop sequence: generation halts when this string is produced (the string itself is not " +
                    "emitted). Repeat the flag for several. Default: none (the model's EOS token always stops).",
                    "--stop \"</s>\" --stop \"<|eot|>\""),
            }),
            ("Speculative decoding (one name per option; the old --mtp-*/--spec-draft-* spellings error with a pointer here)", new[]
            {
                new OptionHelp("--spec | --no-spec",
                    "Enable/disable speculative decoding: a drafter proposes the next few tokens and the trunk " +
                    "verifies batches of predictions. Every emitted token is sampled from a verified trunk row. Needed " +
                    "for a drafter EMBEDDED in the checkpoint (the NextN head of Qwen 3.6, Qwen 3.8 27B, GLM-5.2 " +
                    "and GLM-5.3, Flash included) " +
                    "and for --spec-type ngram. Pass it BEFORE the model loads: selecting an embedded " +
                    "glm-dsa head pages its ~3 GiB NextN layer into VRAM, leaving less context room; " +
                    "ngram needs no draft-head weights. A drafter named on --draft-model engages " +
                    "by itself. Engages on --input, --input-jsonl, --multi-turn-jsonl and --interactive. Not " +
                    "available under --tp N>1 on a checkpoint whose draft block borrows the trunk's LM head, " +
                    "which includes GLM-5.2 and GLM-5.3 non-Flash. GLM-5.3 Flash loads its NextN head only when it drafts " +
                    "with it; on ggml_vulkan, which still runs its previous engine, use " +
                    "--spec --spec-type ngram. Default: off; env TS_SPEC.",
                    "--model GLM-5.2-UD-IQ2_XXS-00001-of-00006.gguf --backend ggml_cuda --spec --chat"),
                new OptionHelp("--spec-type <name>",
                    "Which speculation ALGORITHM to draft with. It only chooses the algorithm - it does not turn " +
                    "speculation on, so pair it with --spec. 'auto' (default) uses whatever drafter the " +
                    "checkpoint carries: a per-token NextN/MTP head (embedded in Qwen 3.6, Qwen 3.8 27B, GLM-5.2 " +
                    "and GLM-5.3; " +
                    "Gemma 4's separate assistant GGUF; Qwen 3.8 Flash Next's shared MTP GGUF) or a " +
                    "block drafter (DeepSeek V4.1 DSpark, DFlash / DFlash2 on Muse-Glimmer and Qwen 3.8). " +
                    "'draft-head' and 'block' pin one of those explicitly. 'ngram' needs NO trained weights at " +
                    "all - it drafts by finding where the last few tokens occurred earlier in the context and " +
                    "proposing what followed, so it is strong on summarizing, editing, translating, repetitive " +
                    "structured output and agentic loops, where the answer quotes the prompt. It still needs a " +
                    "model that can verify a draft window in one pass: the Qwen 3.5 family, Gemma 4, GLM-5.x, " +
                    "Muse-Glimmer, Nemotron-H, DeepSeek V4.1 and Qwen 3.8 Flash Next take it without a drafter (Gemma 4 on the ggml_* " +
                    "and cuda backends, Qwen 3.8 Flash Next on ggml_* only); GPT-OSS, Mistral 3 and " +
                    "Hunyuan Dense have no speculative path - those " +
                    "decode without speculation. Env: TS_SPEC_TYPE.",
                    "--spec --spec-type ngram --spec-draft 8"),
                new OptionHelp("--spec-draft <N>",
                    "Maximum tokens drafted per speculative step; a block drafter additionally clamps it to its " +
                    "trained block size (5 for DSpark). Also sizes the native graph cache at load, so it belongs " +
                    "on the same command line as --spec. Range: 1-64. Default: 8; env TS_SPEC_DRAFT.",
                    "--spec --spec-draft 4"),
                new OptionHelp("--spec-pmin <f>",
                    "Confidence gate below which drafting stops; 0 disables the gate entirely. What the number " +
                    "MEANS is the algorithm's business, so each picks its own default rather than sharing one: " +
                    "0.15 for a per-token head (top-1 probability over its top-10 logits), 0.35 for a block " +
                    "drafter (the CUMULATIVE prefix probability - the product of the confidence head's " +
                    "per-position estimates - so the same number is far stricter), 0 for n-gram (where it scales " +
                    "the required match length instead). Range: 0.0-1.0. Env: TS_SPEC_PMIN.",
                    "--spec --spec-draft 4 --spec-pmin 0.55"),
                new OptionHelp("--draft-model <path>",
                    "A drafter that ships as its own GGUF, whatever its kind: the DFlash / DFlash2 drafters for " +
                    "Muse-Glimmer and Qwen 3.8, Gemma 4's " +
                    "per-token assistant head (gemma4-assistant), or Qwen 3.8 Flash Next's shared MTP head " +
                    "(ggml_* backends only). DeepSeek V4.1 loads a DSpark drafter on every backend, " +
                    "either as deepseek41-dspark or as the dflash file published beside unsloth's " +
                    "V4.1-Flash-1017 GGUFs (beside any V4.1 target; it must match the target's deepseek41.dspark.* metadata where the target has it). Only the " +
                    "dflash Q8_0 drafter has been measured, on ggml_cuda: about 80% acceptance and 1.5x decode on a " +
                    "code prompt; deepseek41-dspark is validated on synthetic fixtures only. " +
                    "The file's own general.architecture decides " +
                    "how it loads (a block drafter is fused before the layer split, a per-token head attaches " +
                    "after) - never its file name, and never a second flag. Naming the file IS the request: " +
                    "speculation turns on with it, no --spec needed, and an explicit --no-spec vetoes it. " +
                    "Qwen 3.6, Qwen 3.8 27B, GLM-5.2 and GLM-5.3 embed their supported NextN drafter in the trunk and use " +
                    "--spec instead. Every " +
                    "emitted token is still drawn from a trunk row - with argmax under a greedy config, with " +
                    "your sampler otherwise - so output is unchanged either way. Default: none; env " +
                    "TS_SPEC_DRAFT_MODEL.",
                    "--draft-model dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --temperature 0"),
            }),
            ("Interactive chat", new[]
            {
                new OptionHelp("-i | --interactive | --chat",
                    "Start an interactive multi-turn chat session in the terminal with KV-cache reuse across " +
                    "turns. Type and submit a new prompt during reasoning or answering to interrupt and steer " +
                    "the reply while keeping partial output in history. /cancel (or bare /stop) stops a reply. " +
                    "Redirected stdin runs complete turns sequentially. In-session commands include " +
                    "/system, /model, /backend, /info, /reset, /exit; /help " +
                    "lists them all. Honors " +
                    "--system, --think, --tools, and the sampling flags. Default: off (single-shot generation).",
                    "--model gemma-4-E4B-it-Q8_0.gguf --backend ggml_cuda --chat"),
                new OptionHelp("--context-compaction <summarize|drop>",
                    "What a chat does when the conversation no longer fits the context window. summarize: the " +
                    "model writes a handoff summary of the oldest turns, which replaces them in the prompt (the " +
                    "newest user requests stay verbatim); the summary is reused by later turns. drop: the oldest " +
                    "complete turns are removed. Either way the system prompt and the latest request are kept. " +
                    "/compact summarizes on demand. Env: TS_CONTEXT_COMPACTION. Default: summarize.",
                    "--chat --context-compaction drop"),
            }),
            ("Batch and scripted runs", new[]
            {
                new OptionHelp("--input-jsonl <file>",
                    "Batch mode: one JSON request per line, e.g. {\"id\": \"r1\", \"prompt\": \"...\", " +
                    "\"max_tokens\": 256} or a full {\"messages\": [...]} chat with optional per-request images, " +
                    "audios, sampling fields, and enable_thinking. Results go to stdout or --output. Default: none.",
                    "--input-jsonl requests.jsonl --output results.jsonl"),
                new OptionHelp("--multi-turn-jsonl <file>",
                    "Multi-turn chat simulation with KV-cache reuse (mirrors the web UI's behavior): each line is " +
                    "one user turn, either plain text or {\"content\": \"...\", \"max_tokens\": N, " +
                    "\"force_reset\": true}. Default: none.",
                    "--multi-turn-jsonl turns.jsonl"),
                new OptionHelp("--dump-prompt",
                    "Render the chat template over the input, print the exact prompt text and token IDs, and exit " +
                    "without running inference. Default: off.",
                    "--input prompt.txt --dump-prompt"),
            }),
            ("Mixture-of-Experts CPU offload", new[]
            {
                new OptionHelp("--n-cpu-moe <N> | -ncmoe <N>",
                    "Keep the routed MoE expert weights of the first N layers in system RAM and multiply them on " +
                    "the CPU; attention, norms, the router and the shared expert stay on the accelerator. This is " +
                    "what makes a 35B-A3B MoE fit beside a long-context KV cache on a 12-16 GB card. Pass 'all' " +
                    "for every layer. Default: 0 (everything on the accelerator) on every architecture " +
                    "(TS_N_CPU_MOE env var overrides).",
                    "--n-cpu-moe 32"),
                new OptionHelp("--cpu-moe | -cmoe",
                    "Shorthand for --n-cpu-moe all: every routed expert stays in system RAM. Default: off " +
                    "(TS_CPU_MOE env var overrides).",
                    "--cpu-moe"),
                new OptionHelp("--cpu-moe-threads <N>",
                    "Worker threads for the host-side expert matmul. Default: sized from the CPUs this process " +
                    "can actually use (hardware threads clamped by the affinity mask and the cgroup CPU quota) - " +
                    "1 with 2 or fewer, all but one with 3 to 8, and half above that, capped at 64, leaving the " +
                    "rest of the process (accelerator submission, the scheduler) room to run; a one-token decode " +
                    "matmul gains nothing past a few dozen workers. GLM-5.x on its " +
                    "native ggml executor (glm-dsa) instead uses every usable CPU once --n-cpu-moe or --cpu-moe is on " +
                    "(and on a GPU-less run), because its offloaded layers read several times more " +
                    "expert bytes per token. Do not set this above the usable " +
                    "CPUs: extra workers only wait at the pool's barriers (TS_CPU_MOE_THREADS env var overrides).",
                    "--cpu-moe-threads 12"),
            }),
            ("Context window", new[]
            {
                new OptionHelp(TensorSharp.Models.ContextWindowOption.Flag + " <N>",
                    "Context window to allocate, in tokens, overriding the length the GGUF advertises (llama.cpp's " +
                    "--ctx-size). Set, it is a hard limit: honoured when the caches plus one prompt step fit, refused at " +
                    "load with the numbers when they do not; a prompt that does not fit it is a configuration error. " +
                    "Default: the advertised length as a ceiling, capped to what the devices hold after the weights " +
                    "load. Wins over the MAX_CONTEXT env var, which means the same.",
                    TensorSharp.Models.ContextWindowOption.Flag + " 32768"),
            }),
            ("KV cache", new[]
            {
                new OptionHelp("--kv-cache-dtype <t>",
                    "KV cache precision: f32, f16, q8_0, or q4_0. Quantized caches trade small numerical drift " +
                    "for a 2-4x smaller cache. Default: auto — the backend/model pick (KV_CACHE_DTYPE env var " +
                    "overrides).",
                    "--kv-cache-dtype q8_0"),
            }),
            ("NVFP4 models", new[]
            {
                new OptionHelp(TensorSharp.Models.Nvfp4PromptActivationsConfig.OptionName + " <a>",
                    "Activations of an NVFP4 model's prompt-row products: fp4 (the default, as llama.cpp: W4A4 on the FP4 " +
                    "tensor cores of CC 12.x GPUs) or q8 (W4A8: 8-bit activations, the default decode precision, with lower perplexity and " +
                    "slower prompts). Takes effect on CC 12.x GPUs with --backend cuda and ggml_cuda (there also on MXFP4 models' " +
                    "products, such as gpt-oss's experts); elsewhere prompt rows use 8-bit activations either way. Default: fp4.",
                    TensorSharp.Models.Nvfp4PromptActivationsConfig.OptionName + " q8"),
            }),
            ("Prompt products (--backend ggml_metal)", new[]
            {
                new OptionHelp(TensorSharp.Models.PromptProductsConfig.Flag + " <p>",
                    "Arithmetic of a prompt's products with quantized weights on --backend ggml_metal: int8 rounds the rows they " +
                    "multiply to 8 bits (a scale for every 32 inputs), which the neural accelerators of an M5-class GPU multiply " +
                    "at twice the rate; f16 keeps them in floating point. Replies, verify windows and drafts never take the " +
                    "rounded rows. Other backends and older GPUs run the same either way. Default: int8 for the model families " +
                    "whose quality was measured with it (Mistral 5, Qwen 4 and Sophon-Realtime v2's thinker), f16 for the others.",
                    TensorSharp.Models.PromptProductsConfig.Flag + " f16"),
            }),
            ("Prompt attention (--backend cuda)", new[]
            {
                new OptionHelp(TensorSharp.Graph.PromptAttentionConfig.Flag + " <p>",
                    "Arithmetic of a prompt chunk's attention on --backend cuda: int8 (the default where it runs: " +
                    "8-bit Q K^T and E4M3 P V for 256-wide heads over an F16 cache, in an sm_120a / sm_121a build; f16 " +
                    "elsewhere), f16 (the 16-bit-run prompt kernels, bit for bit the earlier default) or f32acc (F32 " +
                    "accumulation). int8 moves a few long code windows (issue #376's quality gates); f16 keeps the " +
                    "earlier numbers. Decode, verify and draft rows keep the 16-bit kernels. Sets TS_PROMPT_ATTENTION " +
                    "(an already-set value is used when the flag is absent).",
                    TensorSharp.Graph.PromptAttentionConfig.Flag + " f16"),
            }),
            ("Diffusion products (--backend ggml_cuda, ggml_metal)", new[]
            {
                new OptionHelp(TensorSharp.Graph.DiffusionProductsConfig.Flag + " <p>",
                    "Arithmetic of a diffusion model's wide weight products on --backend ggml_cuda and ggml_metal (an " +
                    "M5-class GPU) (MiniMax-H3-Image, MiniMax-H3 video, Qwen-Image 2.1): bf16 (the default: the " +
                    "products as stored, BF16 and Q4_K on cuBLAS BF16), int8 (the DiT's projections as rotated INT8 products, " +
                    "ConvRot: each weight is rotated by a block Hadamard matrix and rounded to 8 bits once, when the model " +
                    "loads, each token the same way as it is multiplied, on int8 tensor cores or on Metal the M5 GPU's " +
                    "tensor API: faster, and it changes the picture) or int8-all (int8 plus the VAE decoders' F16 projections, ggml_cuda only). Other " +
                    "backends run the products as stored. Config key diffusion-products; sets TS_DIFFUSION_PRODUCTS (an " +
                    "already-set value is used when the flag is absent). Replaces TS_H3_INT8_MATMUL.",
                    TensorSharp.Graph.DiffusionProductsConfig.Flag + " int8"),
            }),
            ("Scheduling", new[]
            {
                new OptionHelp("--no-prefix-cache",
                    "Disable Radix prefix caching and interactive system/tool prompt warm-up. Prefix caching " +
                    "is on by default for single-shot, interactive, JSONL and skill/tool generation; the cache " +
                    "stays in memory across /new and independent JSONL requests while the engine is loaded. " +
                    "Only the shared system/tool prefix crosses conversation scopes; restarting the CLI starts cold. " +
                    "TS_SCHED_PREFIX_CACHE=0 also disables reuse.",
                    "--no-prefix-cache"),
                new OptionHelp("--continuous-batching | --no-continuous-batching",
                    "Paged-attention continuous batching across concurrent requests. Default: on.",
                    "--no-continuous-batching"),
            }),
            ("Benchmarks and diagnostics", new[]
            {
                new OptionHelp("--benchmark",
                    "Measure prefill and decode throughput (tok/s) with synthetic tokens. Decode output reports " +
                    "model-forward and greedy-sampling time separately. Tune with --bench-prefill / " +
                    "--bench-decode / --bench-runs. Default: off.",
                    "--benchmark --bench-prefill 512 --bench-decode 128"),
                new OptionHelp("--bench-prefill <N>",
                    "Prompt length (tokens) for --benchmark. Range: >= 1. Default: 32.",
                    "--bench-prefill 2048"),
                new OptionHelp("--bench-decode <N>",
                    "Number of decode steps for --benchmark. Range: >= 1. Default: 64.",
                    "--bench-decode 256"),
                new OptionHelp("--bench-runs <N>",
                    "Independent benchmark repetitions; the best (minimum-time) run is reported to filter warm-up " +
                    "noise. Range: >= 1. Default: 1.",
                    "--bench-runs 3"),
                new OptionHelp("--bench-chunked",
                    "Use the server-style chunked ForwardRefill path for benchmark prefill. Default: off.",
                    "--benchmark --bench-chunked"),
                new OptionHelp("--bench-fixed-tokens",
                    "Feed a predetermined decode-token stream and time inference without host greedy sampling, " +
                    "for llama-bench-style comparison. An untimed greedy correctness chain is still reported. Default: off.",
                    "--benchmark --bench-fixed-tokens"),
                new OptionHelp("--bench-random-tokens",
                    "Like --bench-fixed-tokens, but the prompt and decode ids are drawn uniformly from the whole " +
                    "vocabulary, new ones every run (seeded), as llama-bench draws them. Use it for models whose " +
                    "per-token tables or experts are read from disk, which a repeating prompt keeps cached. Default: off.",
                    "--benchmark --bench-random-tokens"),
                new OptionHelp("--test",
                    "Run the built-in generation smoke-test prompts against the loaded model. Default: off.",
                    "--test"),
                new OptionHelp("--test-chunked-prefill",
                    "Correctness check: prefill the same prompt single-pass and chunked, then compare the decoded " +
                    "tokens — any divergence is a chunked-prefill bug. Tune with --correct-prefill / " +
                    "--correct-decode. Default: off.",
                    "--test-chunked-prefill"),
                new OptionHelp("--correct-prefill <N>",
                    "Prompt length (tokens) for --test-chunked-prefill. Range: >= 1. Default: 1500.",
                    "--correct-prefill 3000"),
                new OptionHelp("--correct-decode <N>",
                    "Decode steps compared by --test-chunked-prefill. Range: >= 1. Default: 8.",
                    "--correct-decode 16"),
                new OptionHelp("--bench-kvcache",
                    "Benchmark multi-turn chat with the default Radix KV cache vs full re-prefill; reports " +
                    "latency to the first token, including scheduling and sampling. Tune with --bench-kv-turns. Default: off.",
                    "--bench-kvcache --bench-kv-turns 6"),
                new OptionHelp("--bench-kv-turns <N>",
                    "Number of simulated chat turns for --bench-kvcache. Range: >= 1. Default: 4.",
                    "--bench-kv-turns 8"),
                new OptionHelp("--warmup-runs <N>",
                    "Run the full inference path N times silently before the real pass so JIT/pipeline compilation " +
                    "and allocator growth don't skew timings. Retains the shared system/tool prefix for the real pass " +
                    "when prefix caching is enabled. Range: >= 0. Default: 0.",
                    "--warmup-runs 1"),
                new OptionHelp("--test-templates <dir>",
                    "Run chat-template rendering tests against every GGUF in the directory and exit (no inference).",
                    "--test-templates C:\\models"),
            }),
            ("Image generation and editing (DiffusionGemma / Qwen-Image models)", new[]
            {
                new OptionHelp("--prompt <text>",
                    "Image description for Qwen-Image-2.1 or MiniMax-H3-Image; --image selects editing (alternative to " +
                    "--input). Repeat --image for multiple references. Default: empty.",
                    "--prompt \"Make the sky look like sunset\""),
                new OptionHelp("--cfg <f>",
                    "Classifier-free guidance scale. Default: 1.0 for Qwen-Image-2.1 (one prediction per step; " +
                    "a value above 1 adds the negative-prompt pass); the model's own for video.",
                    "--cfg 4"),
                new OptionHelp("--diffusion-steps <N>",
                    "Denoising steps. Range: >= 1. Default: 48 for DiffusionGemma, 40 for Qwen-Image-2.1 (8, the only count it takes, for " +
                    "Qwen-Image-2.1-Turbo; a LoRA plug-in's recipe sets its own), and the video model's own for video: 20 for " +
                    "MiniMax-H3, or exactly the 8 or 4 steps a MiniMax-H3 Turbo plug-in (--lora) was distilled for, which refuses " +
                    "any other count at startup.",
                    "--diffusion-steps 20"),
                new OptionHelp("--diffusion-seed <N>",
                    "Random seed for the diffusion sampler. Default: 0. A Qwen-Image-2.1 edit's noise also depends " +
                    "on its --image pictures, so editing a picture at the seed it was drawn with does not restart " +
                    "from its own noise (TS_QWEN21_EDIT_NOISE=seed draws edits from the seed alone).",
                    "--diffusion-seed 7"),
                new OptionHelp("--diffusion-blocks <N>",
                    "DiffusionGemma only: number of generation blocks. Default: 0 — derived from --max-tokens and " +
                    "the model's canvas length.",
                    "--diffusion-blocks 4"),
                new OptionHelp("--width <px> / --height <px>",
                    "Image output dimensions; set both together. Qwen-Image-2.1 requires multiples of 32. " +
                    "Default: 0 — automatic (native 2048x2048 for Qwen-Image-2.1 text-to-image; 1024x1024 on the cpu " +
                    "backend, where 2048x2048 takes about 5x longer per step). Use 1024x1024 for faster drafts.",
                    "--width 1024 --height 768"),
                new OptionHelp("--qwen-image-vae <path>",
                    "Qwen-Image-2.1 VAE (safetensors, or a converted GGUF). Default: same-directory scan next to the " +
                    "DiT model for qwen_image_2.1_vae*.safetensors.",
                    "--qwen-image-vae qwen_image_2.1_vae_bf16.safetensors"),
                new OptionHelp("--qwen-image-vl <path>",
                    "Qwen3-VL-8B text-encoder GGUF for Qwen-Image-2.1. Default: same-directory scan.",
                    "--qwen-image-vl Qwen3VL-8B-Instruct-Q4_K_M.gguf"),
                new OptionHelp("--qwen-image-mmproj <path>",
                    "Qwen3-VL-8B vision projector GGUF, required for image editing. Default: same-directory scan.",
                    "--qwen-image-mmproj mmproj-Qwen3VL-8B-Instruct-F16.gguf"),
                new OptionHelp("--qwen-image-variant <base|turbo>",
                    "Which Qwen-Image-2.1 checkpoint the DiT GGUF holds: base or turbo. Nothing in the GGUFs tells them apart (Turbo has the " +
                    "base tensors), so a host declares it; turbo samples Qwen-Image-2.1-Turbo's published 8-step schedule at CFG 1 " +
                    "by default, refuses other step counts and refuses step-distillation LoRA plug-ins. Default: none - a file " +
                    "name with the word turbo is assumed to be Turbo (the load says so), any other is base. Refused with " +
                    "another model.",
                    "--qwen-image-variant turbo"),
                new OptionHelp("--mask <file>",
                    "Local edit mask for Qwen-Image-2.1 or MiniMax-H3-Image, matching the first --image's dimensions (MiniMax-H3-Image's " +
                    "<Picture 1>; later images stay references). Unselected pixels keep their exact bytes and the output keeps the " +
                    "first image's size. Default: none.",
                    "--image photo.png --mask selection.png"),
                new OptionHelp("--mask-mode <mode>",
                    "Mask convention: grayscale (default, white edits and black preserves) or alpha (transparent edits and opaque preserves).",
                    "--mask-mode grayscale"),
                new OptionHelp("--mask-invert",
                    "Reverse the mask's editable and protected regions. Requires --mask. Default: off.",
                    "--mask-invert"),
                new OptionHelp("--mask-feather <pixels>",
                    "Soften the selection edge inward without editing unselected pixels, in source pixels (0-1024). Default: 0.",
                    "--mask-feather 8"),
                new OptionHelp("--mask-crop",
                    "Process a crop around the selection and composite it back at the original image size. Requires --mask. Default: off.",
                    "--mask-crop --width 512 --height 512"),
                new OptionHelp("--mask-crop-padding <pixels>",
                    "Context around the selected crop, in source pixels (0-16384). Default: 64.",
                    "--mask-crop-padding 96"),
                new OptionHelp("--mask-preserve-source-alpha",
                    "Keep the first image's alpha exactly while the selection's color is edited (the silhouette does not change). " +
                    "Hidden RGB under fully transparent pixels never reaches the model. Requires --mask; not with " +
                    "--mask-foreground-matte. Default: off.",
                    "--mask edit.png --mask-preserve-source-alpha"),
                new OptionHelp("--mask-foreground-matte <file>",
                    "An opaque grayscale image the first image's size whose gray level becomes the output alpha inside the selection " +
                    "(white opaque, black transparent). Requires --mask; not with --mask-preserve-source-alpha. Default: none.",
                    "--mask edit.png --mask-foreground-matte coverage.png"),
                new OptionHelp("--keep-source-size",
                    "Qwen-Image-2.1 or MiniMax-H3-Image edit: return the first --image's exact width and height, so an edit of an edit keeps " +
                    "its size. Sampling uses about the image's own area at about its aspect ratio (Qwen-Image-2.1: at least " +
                    "1 megapixel and at most the automatic area; MiniMax-H3-Image: at least 2048x2048 and at most 20 " +
                    "megapixels), and the result is resized to the source. Cannot be combined with --width/--height. Masked " +
                    "edits keep the source size without it. Default: off (the automatic size).",
                    "--image photo.png --keep-source-size"),
                new OptionHelp("--reference-floor <pixels>",
                    "MiniMax-H3-Image edit: the short side below which the --image pictures are scaled up before the text encoder " +
                    "and the VAE read them (256-1024). A picture smaller than 1024 then keeps its own size down to this floor, " +
                    "which makes an edit with small reference photos much faster (fewer rows in the text encoder and the " +
                    "denoiser) at some risk to the result: the model was trained on 1024-pixel references. 512 is the tested " +
                    "value. Other models refuse it. Default: unset (1024, MiniMax's own).",
                    "--image room.png --image teapot-448.png --reference-floor 512"),
                new OptionHelp("--reuse-reference-kv",
                    "MiniMax-H3-Image edit, approximate: compute the --image pictures' attention keys and values at the first step " +
                    "only, and have every later step compute only the prompt's and the new picture's rows against them. The first " +
                    "step is unchanged; a later one costs about its share of the rows, at some risk to the result, and the kept " +
                    "keys and values take about 1.4 MB of device memory a reference row (1,024 rows a 1024x1024 picture; declined " +
                    "with a message when they do not fit). ggml_cuda, ggml_metal and ggml_cpu on one device; other models and " +
                    "setups refuse it. Default: off.",
                    "--image room.png --image teapot.png --lora config/lora/minimax-h3-image-pdmd-2step.json --reuse-reference-kv"),
                new OptionHelp("--lora <path>",
                    "LoRA plug-in for Qwen-Image-2.1 or MiniMax-H3 (FL2VA): a TensorSharp plug-in config .json from " +
                    "config/lora/ (downloads its weights on first use and brings its strength and sampling recipe), or for " +
                    "Qwen-Image-2.1 also a LoRA .safetensors (diffusers/PEFT, ComfyUI, kohya, DiffSynth, DoRA or VideoX-Fun PDD " +
                    "format); repeat to stack Qwen-Image-2.1 LoRAs. MiniMax-H3 takes one minimax-h3-lora config only: the " +
                    "LightX2V Turbo step-distillation plug-ins config/lora/minimax-h3-fl2v-turbo-8step.json (8 steps) and " +
                    "config/lora/minimax-h3-fl2v-turbo-4step.json (4 steps), which lock --diffusion-steps, --flow-shift, " +
                    "--sampler and --cfg to their recipe (unset or equal is accepted; anything else is refused) and are refused " +
                    "on the Ref2VA checkpoint. MiniMax-H3-Image takes minimax-h3-image-lora configs and bare LoRA .safetensors " +
                    "(diffusers PEFT, ComfyUI or kohya names), repeatable as style adapters each at its own --lora-scale, plus at " +
                    "most one speed adapter: the pDMD plug-ins config/lora/minimax-h3-image-pdmd-2step.json (2 steps) and " +
                    "config/lora/minimax-h3-image-pdmd-2step-comfy.json (2 steps), which lock --diffusion-steps and --cfg the same " +
                    "way; the style plug-in config/lora/minimax-h3-image-seedreamstyle.json fixes nothing. Applied unmerged on top " +
                    "of the quantized transformer, so small distillation " +
                    "deltas are kept exactly. A plug-in the model does not take is refused at startup, before the plug-in " +
                    "downloads; when a --config still has to download the model, the model's family is checked right after " +
                    "that download (a contradicting sampling flag is refused before it). Default: none.",
                    "--lora config/lora/qwen-image-2.1-viggle-turbo.json"),
                new OptionHelp("--lora-scale <f>",
                    "Strength of the preceding --lora (multiplies alpha / rank). Default: the plug-in config's \"scale\", else 1.0. " +
                    "MiniMax-H3 refuses a negative strength: its Turbo schedule is distilled at 1 (0 keeps the adapter's terms " +
                    "with zero up factors).",
                    "--lora-scale 0.7"),
                new OptionHelp("--lora-config <path>",
                    "Companion config of the preceding --lora: a TensorSharp LoRA config (default strength and the sampling " +
                    "recipe of a step-distilled LoRA; see config/lora/), a PEFT adapter_config.json or a VideoX-Fun " +
                    "pdd_config.json. A Qwen-Image-2.1 recipe supplies steps, sigmas and CFG unless you set them; a MiniMax-H3 " +
                    "plug-in config here must name the preceding --lora's weights file in its \"weights\" entry, and its recipe " +
                    "is locked. Default: none (a PDD bundle's pdd_config.json is found next to its weights).",
                    "--lora-config config/lora/qwen-image-2.1-viggle-turbo.json"),
                new OptionHelp("--video-frames <N>",
                    "Video generation: number of output frames, snapped to the model's temporal grid " +
                    "(4k+1 for Wan, 17k+5 for MiniMax-H3); 1 = a single still image where the model allows it. " +
                    "Default: the model's own (33; 49 for Wan2.2-TI2V).",
                    "--video-frames 81"),
                new OptionHelp("--fps <N>",
                    "Video generation: playback frame rate of the saved MP4. Default: the model's training " +
                    "rate (16, or 24 for Wan2.2-TI2V). Models trained at a fixed rate — MiniMax-H3 at 24 fps — " +
                    "override any other value.",
                    "--fps 24"),
                new OptionHelp("--flow-shift <F>",
                    "FlowMatch timestep shift. Default: 0 — the model's official recipe (5.0 for Wan 2.2, " +
                    "12.0 for A14B T2V; Wan 2.1: 8.0 for the 1.3B model's video runs, else 3.0 at <= 480p, " +
                    "5.0 above; 12.0 for MiniMax-H3, or 6.0 under a MiniMax-H3 Turbo plug-in, which refuses any other " +
                    "value). On models with a joint audio stream this shifts the video stream only.",
                    "--flow-shift 5.0"),
                new OptionHelp("--sampler <name>",
                    "Sampler: unipc (the official Wan sampler; multistep predictor-corrector, better quality " +
                    "at the same step count) or euler. LTX 2.5 samples with euler_ancestral (the publisher's " +
                    "recipe); euler selects deterministic Euler there as a diagnostic. MiniMax-H3 samples with " +
                    "Euler, and under a Turbo plug-in any sampler but euler is refused. Default: the model's own " +
                    "(unipc for Wan, euler_ancestral for LTX 2.5, euler for MiniMax-H3).",
                    "--sampler unipc"),
                new OptionHelp("--negative-prompt <text>",
                    "Image/video negative prompt for classifier-free guidance. Default: empty for Qwen-Image, " +
                    "the model's official negative prompt for video. Unused at --cfg 1.0.",
                    "--negative-prompt \"static, blurry\""),
                new OptionHelp("--cfg-cache-stride <N>",
                    "Guidance cache: run the unconditional CFG pass on one step in N and reuse the cached " +
                    "guidance direction in between (the first three steps and the last always recompute it). " +
                    "At 50 steps, 2 runs 77 of the 100 passes (1.30x faster) and 3 runs 70 (1.43x). This is an " +
                    "approximation — leave it off when matching a reference sample matters, and it has no " +
                    "effect at --cfg 1.0. Default: 0 (off).",
                    "--cfg-cache-stride 2"),
                new OptionHelp("--video-mode <mode>",
                    "How to interpret supplied images, on models with more than one conditioning " +
                    "mode. Default: inferred from what you pass. MiniMax-H3 accepts t2v (text " +
                    "only), i2v (the image IS the first frame and gets animated), fl2v (the last " +
                    "frame, optionally with the first frame), ref (the images are identity/appearance references for a NEW " +
                    "scene, not the first frame). i2v/fl2v need the fl2va checkpoint and ref needs " +
                    "ref2va — they are separate files. On the ref2va checkpoint a plain --image is " +
                    "taken as a reference, so clients that only attach one image work unchanged.",
                    "--video-mode i2v"),
                new OptionHelp("--end-image <file>",
                    "Last-frame conditioning image, on models that accept one (MiniMax-H3 FL2VA, LTX 2.5). " +
                    "Alone it pins only the last frame (the clip ends on it); with --image the clip starts " +
                    "and ends on the two frames. Wan refuses it: Wan pins at most a first frame.",
                    "--end-image last.png"),
                new OptionHelp("--ref-image <file>",
                    "Reference image for reference-conditioned models (MiniMax-H3 Ref2VA): the subject " +
                    "carries over while camera, background and composition come from the prompt. " +
                    "Repeatable up to 9; the prompt refers to them positionally as <Picture 1>, " +
                    "<Picture 2>, ... References are only ever scaled DOWN and keep their own aspect " +
                    "ratio, so the output size still comes from --width/--height.",
                    "--ref-image cat.png"),
                new OptionHelp("--ref-video <path>",
                    "Reference video clip for reference-conditioned models. Repeatable; referred to in the " +
                    "prompt as <Video 1>, <Video 2>, ... Accepts a video FILE or a directory of frames; " +
                    "either way it is resampled onto the model's own 24 fps and its own canvas. Pair a " +
                    "soundtrack with --ref-video-audio.",
                    "--ref-video clip/"),
                new OptionHelp("--continue-from-video <file>",
                    "Continue a new MiniMax-H3 or LTX 2.5 take from the exact last frame of a video. " +
                    "Repeat once to also pin the new take's last frame to a second video's last frame.",
                    "--continue-from-video previous.mp4"),
                new OptionHelp("--ref-video-audio <file>",
                    "Soundtrack for the reference video at the SAME position: the first " +
                    "--ref-video-audio pairs with the first --ref-video, and so on. Separate from " +
                    "--ref-video because a container's audio track is not readable through the " +
                    "frame decoder. Omit it for a silent reference clip. WAV, MP3 or Ogg.",
                    "--ref-video-audio clip.wav"),
                new OptionHelp("--ref-audio <file>",
                    "Reference audio clip for reference-conditioned models. Repeatable; referred to in the " +
                    "prompt as <Audio 1>, <Audio 2>, ... WAV, MP3 or Ogg, resampled to the audio VAE's " +
                    "32 kHz stereo and truncated to the generated clip's duration.",
                    "--ref-audio theme.wav"),
                new OptionHelp("--no-audio",
                    "Skip audio decoding on models that generate an audio track jointly with the video " +
                    "(MiniMax-H3). Saves the audio VAE's time and memory when only the picture is wanted. " +
                    "Ignored by video-only models.",
                    "--no-audio"),
                new OptionHelp("--video-vae <path>",
                    "Video VAE (wan_2.1_vae.safetensors, or Wan2.2_VAE.safetensors for TI2V-5B; " +
                    "minimax_h3_video_vae_fp16.safetensors for MiniMax-H3). Default: same-directory scan next " +
                    "to the DiT model, VAE/ subfolders included (TS_VIDEO_VAE env var also works).",
                    "--video-vae Wan2.2_VAE.safetensors"),
                new OptionHelp("--video-text-encoder <path>",
                    "Text-encoder GGUF for video generation (UMT5-XXL for Wan, Qwen3-VL-32B for MiniMax-H3). " +
                    "Default: same-directory scan (TS_VIDEO_TEXT_ENCODER env var also works).",
                    "--video-text-encoder umt5-xxl-encoder-Q8_0.gguf"),
                new OptionHelp("--video-dit2 <path>",
                    "Second diffusion expert on dual-expert models (Wan 2.2 A14B's high/low-noise pair). " +
                    "Default: auto-resolved by filename next to the first expert (TS_VIDEO_DIT2 env var also " +
                    "works).",
                    "--video-dit2 wan2.2_i2v_low_noise.gguf"),
                new OptionHelp("--audio-vae <path>",
                    "Audio VAE for models that generate an audio track jointly with the video " +
                    "(minimax_h3_audio_vae_fp32.safetensors). Without it such a model still runs and produces " +
                    "video, just no audio (TS_VIDEO_AUDIO_VAE env var also works).",
                    "--audio-vae minimax_h3_audio_vae_fp32.safetensors"),
                new OptionHelp("--video-upscaler <path>",
                    "x2 latent upscaler for two-stage models (LTX 2.5: generate at half size, upscale, refine). " +
                    "Default: latent_upscale_models/ beside the model (TS_VIDEO_UPSCALER env var also works).",
                    "--video-upscaler ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"),
                new OptionHelp("--video-diffusion-vae <path>",
                    "Opt-in LTX 2.5 diffusion video decoder (ltx-2.5-video-vae-bf16.safetensors): cleaner, with less " +
                    "grain and flicker, but softer than the default convolutional --video-vae. MLX and CPU only. " +
                    "Default: off (TS_VIDEO_DIFFUSION_VAE env var also works).",
                    "--video-diffusion-vae ltx-2.5-video-vae-bf16.safetensors"),
            }),
            ("Configuration file", new[]
            {
                new OptionHelp("--config <path>",
                    "Read options from a JSON file whose keys are the same long option names listed here (with or " +
                    "without the leading --). A single-valued option passed on the command line replaces the " +
                    "file's entry, and when the flag is repeated a later file's entry replaces an earlier one's; " +
                    "the replaced entry is never resolved, so its download is skipped. --skills-dir follows " +
                    "the same precedence, replacing the full list of roots while preserving repeated values " +
                    "within the winning source. Other repeatable options " +
                    "(--stop, --skill, --lora, --lora-scale, --lora-config, --image and the --ref-* " +
                    "inputs) add to the file's values instead. String/number values map to " +
                    "'--key value', true maps to the bare '--key' switch, and an array maps to a repeated flag " +
                    "(e.g. \"stop\": [..]). A \"variables\" object lets values share ${name} references; a file " +
                    "option may instead be an object { \"path\": \"...\", \"urls\": [ \"...\" ] } that " +
                    "auto-downloads on first run. See the config/ folder and config/README.md for examples.",
                    "--config run.json --backend ggml_cuda"),
            }),
            ("Logging", new[]
            {
                new OptionHelp("--log-level <level>",
                    "Minimum log level: trace, debug, info, warning, error, critical, or none. Default: info " +
                    "(TENSORSHARP_LOG_LEVEL env var overrides).",
                    "--log-level debug"),
                new OptionHelp("--log-dir <path>",
                    "Directory for the rolling log file. Default: logs/ next to the executable " +
                    "(TENSORSHARP_LOG_DIR env var overrides).",
                    "--log-dir /tmp/ts-logs"),
                new OptionHelp("--log-file <on|off>",
                    "Enable/disable the log file. Default: on (TENSORSHARP_LOG_FILE=0 disables).",
                    "--log-file off"),
                new OptionHelp("--log-console <on|off>",
                    "Enable/disable console log lines (generated text always prints regardless). Default: on.",
                    "--log-console off"),
            }),
            ("Telemetry", new[]
            {
                new OptionHelp("--otel-endpoint <url>",
                    "Export OpenTelemetry traces, metrics and logs over OTLP to this collector (sets " +
                    "OTEL_EXPORTER_OTLP_ENDPOINT; the command line wins over the environment). Every other " +
                    "setting is an environment variable: the standard OTEL_* ones, " +
                    "APPLICATIONINSIGHTS_CONNECTION_STRING for Azure Monitor, TENSORSHARP_OTEL=1 for a local " +
                    "collector. Prompts and output are redacted unless " +
                    "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=true. Default: off.",
                    "--otel-endpoint http://localhost:4317"),
            }),
            ("Help", new[]
            {
                new OptionHelp("--help",
                    "Show this help and exit (also shown when the CLI is started with no arguments; aliases -h, " +
                    "-?, /?).",
                    "--help"),
            }),
        };

        /// <summary>
        /// Every flag token named on the usage page, placeholders stripped.
        /// Mirrors ServerUsage.DocumentedFlags: it exists so a test can assert
        /// the page and the parsers agree — the direction that actually drifted
        /// on the server was accepted-but-undocumented (all six --code-exec*
        /// flags were parsed and working while --help never named them), and
        /// the CLI's switch has no unknown-flag trap at all, so the page is the
        /// only place a user can discover what exists.
        /// </summary>
        internal static IEnumerable<string> DocumentedFlags()
        {
            foreach (var (_, options) in Sections)
            {
                foreach (var opt in options)
                {
                    string flag = opt.Flag;
                    int lt;
                    while ((lt = flag.IndexOf('<')) >= 0)
                    {
                        int gt = flag.IndexOf('>', lt);
                        if (gt < 0) { flag = flag.Substring(0, lt); break; }
                        flag = flag.Remove(lt, gt - lt + 1);
                    }
                    foreach (string part in flag.Split('|'))
                    {
                        string token = part.Trim();
                        if (token.StartsWith("--", StringComparison.Ordinal))
                            yield return token;
                    }
                }
            }
        }

        /// <summary>Every documented long option by name (case-insensitive): its documented
        /// spelling and whether a value follows it. Read off <see cref="Sections"/>, so the
        /// usage page is the table: a <c>&lt;placeholder&gt;</c> after a flag means it takes one.</summary>
        private static readonly Lazy<Dictionary<string, (string Flag, bool TakesValue)>> OptionShapes =
            new(() =>
            {
                var shapes = new Dictionary<string, (string Flag, bool TakesValue)>(StringComparer.OrdinalIgnoreCase);
                foreach (var (_, options) in Sections)
                {
                    foreach (var opt in options)
                    {
                        string[] tokens = opt.Flag.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                        for (int t = 0; t < tokens.Length; t++)
                        {
                            if (!tokens[t].StartsWith("--", StringComparison.Ordinal))
                                continue;
                            bool takesValue = t + 1 < tokens.Length
                                && tokens[t + 1].StartsWith("<", StringComparison.Ordinal);
                            shapes.TryAdd(tokens[t], (tokens[t], takesValue));
                        }
                    }
                }
                return shapes;
            });

        /// <summary>
        /// Rewrite every documented option to the one spelling <c>Program.MainCore</c>'s switch
        /// matches: the documented, lower-case name, with its value as the next token.
        /// <c>--Repeat-Last-N=128</c> becomes <c>--repeat-last-n 128</c>.
        /// </summary>
        /// <remarks>
        /// The switch matches the exact lower-case spaced spelling and has no unknown-flag
        /// trap, while the server, the shared option parsers and the <c>--config</c> override
        /// accept <c>--flag=value</c> in any case. Without this the CLI dropped those spellings
        /// in silence - and a <c>--config</c> entry the command line "overrode" that way was
        /// dropped too, so neither value applied. A value is passed through untouched, even
        /// one that starts with <c>--</c>. Tokens the page does not document are left alone,
        /// as before. Two malformed spellings are refused rather than dropped: a switch given
        /// a value (<c>--think=on</c>) and a value option at the end of the line with none.
        /// </remarks>
        /// <exception cref="ArgumentException">A switch carried a value, or a value option had none.</exception>
        internal static string[] NormalizeOptionSpellings(string[] args)
        {
            if (args == null || args.Length == 0)
                return args;

            var shapes = OptionShapes.Value;
            var result = new List<string>(args.Length + 4);
            for (int i = 0; i < args.Length; i++)
            {
                string arg = args[i];
                if (arg == null || arg.Length <= 2 || !arg.StartsWith("--", StringComparison.Ordinal))
                {
                    result.Add(arg);
                    continue;
                }

                int equals = arg.IndexOf('=');
                string name = equals >= 0 ? arg.Substring(0, equals) : arg;
                if (!shapes.TryGetValue(name, out var shape))
                {
                    result.Add(arg);
                    continue;
                }

                result.Add(shape.Flag);
                if (!shape.TakesValue)
                {
                    if (equals >= 0)
                        throw new ArgumentException(
                            $"Option '{shape.Flag}' is a switch and takes no value; remove '{arg.Substring(equals)}'.");
                    continue;
                }

                if (equals >= 0)
                {
                    result.Add(arg.Substring(equals + 1));
                    continue;
                }
                if (i + 1 >= args.Length)
                    throw new ArgumentException($"Missing value for option '{shape.Flag}'.");
                result.Add(args[++i]);
            }
            return result.ToArray();
        }

        public static void PrintUsage(TextWriter writer)
        {
            writer.WriteLine("Usage: TensorSharp.Cli --model <path> [options]");
            writer.WriteLine();
            writer.WriteLine("Runs local LLM inference from the terminal: single-shot generation, interactive chat,");
            writer.WriteLine("multimodal input (image/audio/video/PDF), JSONL batches, image generation and editing, and benchmarks.");
            writer.WriteLine("Options may also come from a JSON file via --config (command line wins).");

            foreach (var (section, options) in Sections)
            {
                writer.WriteLine();
                writer.WriteLine(section + ":");
                foreach (var option in options)
                {
                    writer.WriteLine($"  {option.Flag}");
                    WriteWrapped(writer, option.Description, indent: "      ");
                    writer.WriteLine($"      Example: {option.Example}");
                }
            }

            // Driven off the shared table the hosts refuse them with, so the page and the
            // error cannot disagree. Deliberately NOT in Sections: DocumentedFlags() is
            // what a live option is, and these only error.
            writer.WriteLine();
            writer.WriteLine("Removed options (refused at startup, also as --config keys):");
            foreach ((string flag, string advice) in RemovedCliFlags.RemovedFlags)
            {
                writer.WriteLine($"  {flag}");
                WriteWrapped(writer, "Removed: " + advice, indent: "      ");
            }

            writer.WriteLine();
            writer.WriteLine("Examples:");
            writer.WriteLine("  TensorSharp.Cli --model gemma-4-E4B-it-Q8_0.gguf --backend ggml_cuda --input prompt.txt --max-tokens 512");
            writer.WriteLine("  TensorSharp.Cli --model gemma-4-E4B-it-Q8_0.gguf --backend ggml_cuda --chat --think");
            writer.WriteLine("  TensorSharp.Cli --model gemma-4-E4B-it-Q8_0.gguf --mmproj mmproj-gemma-4-E4B-it-Q8_0.gguf --image photo.jpg");
            writer.WriteLine("  TensorSharp.Cli --model diffusiongemma-26B-A4B-it-Q4_K_M.gguf --mmproj diffusiongemma-vision/model-00011-of-00011.safetensors --image photo.jpg    (vision tower straight from the HF shard)");
            writer.WriteLine("  TensorSharp.Cli --model Qwen3.5-35B-A3B-Q4_K_M.gguf --backend ggml_cuda --tp 2 --chat    (tensor parallelism across 2 GPUs)");
            writer.WriteLine("  TensorSharp.Cli --model DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS-00001-of-00006.gguf --backend ggml_cuda --layer-split 2 --draft-model dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --temperature 0 --chat    (block speculative decoding)");
            writer.WriteLine("  TensorSharp.Cli --config config/qwen-image-2.1.json --prompt \"A small orange cat beside a blue vase\" --width 1024 --height 1024 --output generated.png");
            writer.WriteLine("  TensorSharp.Cli --config config/qwen-image-2.1.json --image generated.png --prompt \"Change the blue vase to a red vase\" --output edited.png");
            writer.WriteLine("  TensorSharp.Cli --config config/minimax-h3-fl2va.json --lora config/lora/minimax-h3-fl2v-turbo-8step.json --prompt \"A red fox trotting through falling snow\" --output fox.mp4    (MiniMax-H3 Turbo: 8 steps)");
            writer.WriteLine("  TensorSharp.Cli --model LFM3-Omni-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf --backend ggml_metal --tts --prompt \"Hello there.\" --output hello.wav");
            writer.WriteLine("  TensorSharp.Cli --model LFM3-Omni-2B-Q4_K_M.gguf --mmproj mmproj-LFM3-Omni-2B-Q8_0.gguf --backend ggml_metal --input question.txt --speech-out reply.wav    (a spoken reply)");
            writer.WriteLine("  TensorSharp.Cli --model model.gguf --backend ggml_cuda --benchmark --bench-prefill 512 --bench-decode 128");
            writer.WriteLine("  TensorSharp.Cli --config run.json    (read options from a file)");
        }

        private const int WrapColumn = 100;

        private static void WriteWrapped(TextWriter writer, string text, string indent)
        {
            int width = WrapColumn - indent.Length;
            var line = new System.Text.StringBuilder();
            foreach (string word in text.Split(' ', StringSplitOptions.RemoveEmptyEntries))
            {
                if (line.Length > 0 && line.Length + 1 + word.Length > width)
                {
                    writer.WriteLine(indent + line);
                    line.Clear();
                }
                if (line.Length > 0)
                    line.Append(' ');
                line.Append(word);
            }
            if (line.Length > 0)
                writer.WriteLine(indent + line);
        }
    }
}
